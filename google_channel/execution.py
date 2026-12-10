"""Native synchronous image and asynchronous Veo 3.1 video calls with durable intent."""
import base64
from decimal import Decimal
import json
from contextlib import nullcontext
from pathlib import Path
from urllib.parse import urlsplit
from .proxy import ProxyUnavailable

import httpx

from .calls import amount
from .profile import origin
from .store import Conflict, now
from .analysis import Analysis
from .video_pricing import RETIRED_VIDEO_MODELS, OMNI_MODEL, OMNI_MODELS
from .omni import OmniExecution, payload as omni_payload

MODEL = 'gemini-nano-banana-3'
ADVERTISED_IMAGE_MODELS = (
    'gemini-nano-banana-3',
    'gemini-nano-banana-2.1',
    'gemini-3-pro-image',
    'gemini-3.1-flash-image',
    'gemini-3.1-flash-lite-image',
)
IMAGE_MODELS = {
    'gemini-nano-banana-3',
    'gemini-nano-banana-2.1',
    'gemini-3.1-flash-lite-image',
    'gemini-3.1-flash-image',
    'gemini-3.1-flash-image-preview',
    'gemini-3-pro-image-preview',
    'gemini-3-pro-image',
    'gemini-2.5-flash-image',
}
IMAGE_MODEL_ALIASES = {
    'gemini-3.1-flash-image-preview': 'gemini-3.1-flash-image',
    'gemini-3-pro-image-preview': 'gemini-3-pro-image',
}
IMAGE_PREVIEW_FALLBACKS = {
    'gemini-3.1-flash-image': 'gemini-3.1-flash-image-preview',
    'gemini-3-pro-image': 'gemini-3-pro-image-preview',
}
IMAGE_PRICE_TABLE = {
    'gemini-nano-banana-3': {
        'input_per_1m_usd': Decimal('1.50'),
        'text_output_per_1m_usd': Decimal('7.50'),
        'image_output_per_1m_usd': Decimal('30.00'),
        'image_tokens_by_resolution': {'1k': 1120, '2k': 1680, '4k': 3780},
    },
    'gemini-nano-banana-2.1': {
        'input_per_1m_usd': Decimal('1.50'),
        'text_output_per_1m_usd': Decimal('7.50'),
        'image_output_per_1m_usd': Decimal('30.00'),
        'image_tokens_by_resolution': {'1k': 1120, '2k': 1680, '4k': 3780},
    },
    'gemini-3.1-flash-lite-image': {
        'input_per_1m_usd': Decimal('0.25'),
        'text_output_per_1m_usd': Decimal('1.50'),
        'image_output_per_1m_usd': Decimal('30.00'),
        'image_tokens_by_resolution': {'1k': 1120, '2k': 1120, '4k': 1120},
    },
    'gemini-3.1-flash-image': {
        'input_per_1m_usd': Decimal('0.50'),
        'text_output_per_1m_usd': Decimal('3.00'),
        'image_output_per_1m_usd': Decimal('60.00'),
        'image_tokens_by_resolution': {'1k': 1120, '2k': 1680, '4k': 2520},
    },
    'gemini-3-pro-image': {
        'input_per_1m_usd': Decimal('2.00'),
        'text_output_per_1m_usd': Decimal('12.00'),
        'image_output_per_1m_usd': Decimal('120.00'),
        'image_tokens_by_resolution': {'1k': 1120, '2k': 1120, '4k': 2000},
    },
}


def safe_image_usage(usage_metadata):
    if not isinstance(usage_metadata, dict):
        return None
    result = {}
    for key in (
        'promptTokenCount', 'candidatesTokenCount', 'thoughtsTokenCount',
        'cachedContentTokenCount', 'toolUsePromptTokenCount', 'totalTokenCount',
    ):
        number = usage_metadata.get(key)
        if type(number) is int and 0 <= number <= 10**12:
            result[key] = number
    tier = usage_metadata.get('serviceTier')
    if isinstance(tier, str) and 1 <= len(tier) <= 32:
        result['serviceTier'] = tier
    for key in ('promptTokensDetails', 'candidatesTokensDetails'):
        entries = usage_metadata.get(key)
        if not isinstance(entries, list) or not 1 <= len(entries) <= 16:
            continue
        cleaned = []
        valid = True
        for item in entries:
            modality = item.get('modality') if isinstance(item, dict) else None
            count = item.get('tokenCount') if isinstance(item, dict) else None
            if not (isinstance(modality, str) and 1 <= len(modality) <= 32
                    and type(count) is int and 0 <= count <= 10**12):
                valid = False
                break
            cleaned.append({'modality': modality.upper(), 'tokenCount': count})
        if valid and cleaned:
            result[key] = cleaned
    return result or None


def image_settlement_amount(model_id, usage_metadata=None, *, resolution=None):
    canonical = IMAGE_MODEL_ALIASES.get(model_id, model_id)
    pricing = IMAGE_PRICE_TABLE.get(canonical)
    if pricing is None:
        return None
    tokens_by_res = pricing['image_tokens_by_resolution']
    res_key = resolution.strip().lower() if isinstance(resolution, str) else '1k'
    if res_key not in tokens_by_res:
        res_key = '1k'
    clean_usage = safe_image_usage(usage_metadata) or {}
    details = clean_usage.get('candidatesTokensDetails')
    cand_total = clean_usage.get('candidatesTokenCount')
    if isinstance(details, list) and any(
        item['modality'] == 'IMAGE' and item['tokenCount'] > 0 for item in details
    ):
        image_tokens = sum(item['tokenCount'] for item in details if item['modality'] == 'IMAGE')
        text_out_tokens = sum(item['tokenCount'] for item in details if item['modality'] != 'IMAGE')
        if type(cand_total) is int and cand_total > image_tokens + text_out_tokens:
            text_out_tokens += cand_total - (image_tokens + text_out_tokens)
    else:
        known_tiers = set(tokens_by_res.values())
        if type(cand_total) is int and cand_total in known_tiers:
            image_tokens = cand_total
            text_out_tokens = 0
        else:
            image_tokens = tokens_by_res[res_key]
            text_out_tokens = max(0, cand_total - image_tokens) if type(cand_total) is int else 0
    prompt_tokens = clean_usage.get('promptTokenCount', 0) + clean_usage.get('toolUsePromptTokenCount', 0)
    thought_tokens = clean_usage.get('thoughtsTokenCount', 0)
    total = (
        Decimal(prompt_tokens) * pricing['input_per_1m_usd']
        + Decimal(text_out_tokens + thought_tokens) * pricing['text_output_per_1m_usd']
        + Decimal(image_tokens) * pricing['image_output_per_1m_usd']
    ) / Decimal('1000000')
    quantized = total.quantize(Decimal('0.00000001')).normalize()
    return amount(format(quantized, 'f'))
VIDEO_MODELS = {
    *OMNI_MODELS,
    'veo-3.1-lite-generate-preview',
    'veo-3.1-fast-generate-preview',
    'veo-3.1-generate-preview',
}
VIDEO_ASPECTS = {'16:9', '9:16'}
IMAGE_ASPECT_MAP = {
    '1:1': '1:1',
    '3:4': '3:4',
    '4:3': '4:3',
    '9:16': '9:16',
    '16:9': '16:9',
    '2:3': '3:4',
    '3:2': '4:3',
}
IMAGE_ASPECT_PREFIX = {
    '2:3': '[Vertical Portrait 2:3 / 3:4 Aspect Ratio]',
    '3:2': '[Horizontal Landscape 3:2 / 4:3 Aspect Ratio]',
}
IMAGE_RESOLUTION_MAP = {
    '1k': '1K',
    '2k': '2K',
    '4k': '4K',
}
MIMES = {'image/png', 'image/jpeg', 'image/webp'}
MAX_VIDEO_BYTES = 256 * 1024 * 1024


def image(value):
    if not isinstance(value, dict) or set(value) != {'mime_type', 'data'} or value['mime_type'] not in MIMES:
        raise ValueError('invalid_image')
    if not isinstance(value['data'], str) or not 1 <= len(value['data']) <= 32 * 1024 * 1024:
        raise ValueError('invalid_image')
    data = base64.b64decode(value['data'], validate=True)
    matches = {'image/png': data.startswith(b'\x89PNG\r\n\x1a\n'),
               'image/jpeg': data.startswith(b'\xff\xd8\xff'),
               'image/webp': data.startswith(b'RIFF') and data[8:12] == b'WEBP'}
    if not matches[value['mime_type']]:
        raise ValueError('invalid_image')
    return value


def payload(value):
    if not isinstance(value, dict) or set(value) - {'prompt', 'images', 'aspect_ratio', 'resolution'}:
        raise ValueError('invalid_payload')
    prompt = value.get('prompt')
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 32000:
        raise ValueError('invalid_prompt')
    images = value.get('images', [])
    if not isinstance(images, list) or len(images) > 12:
        raise ValueError('invalid_references')
    aspect_ratio = value.get('aspect_ratio')
    out_aspect = None
    if aspect_ratio is not None:
        if not isinstance(aspect_ratio, str) or aspect_ratio.strip() not in IMAGE_ASPECT_MAP:
            raise ValueError('unsupported_parameter')
        ar = aspect_ratio.strip()
        out_aspect = IMAGE_ASPECT_MAP[ar]
        prefix = IMAGE_ASPECT_PREFIX.get(ar)
        if prefix and prefix not in prompt:
            prompt = f'{prefix} {prompt}'
    resolution = value.get('resolution')
    out_resolution = None
    if resolution is not None:
        if not isinstance(resolution, str) or resolution.strip().lower() not in IMAGE_RESOLUTION_MAP:
            raise ValueError('unsupported_parameter')
        out_resolution = resolution.strip().lower()
    result = {'prompt': prompt, 'images': [image(item) for item in images]}
    if out_aspect is not None:
        result['aspect_ratio'] = out_aspect
    if out_resolution is not None:
        result['resolution'] = out_resolution
    return result


def video_payload(value):
    if not isinstance(value, dict) or set(value) - {
        'prompt', 'duration_seconds', 'duration', 'aspect_ratio', 'resolution', 'mode', 'image'
    }:
        raise ValueError('invalid_payload')
    prompt = value.get('prompt')
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 16000:
        raise ValueError('invalid_prompt')
    duration = value.get('duration_seconds', value.get('duration', 6))
    if type(duration) is not int or not 1 <= duration <= 15:
        raise ValueError('unsupported_parameter')
    veo_duration = 4 if duration <= 4 else (6 if duration <= 6 else 8)
    aspect_ratio = value.get('aspect_ratio', '16:9')
    if aspect_ratio not in VIDEO_ASPECTS:
        raise ValueError('unsupported_parameter')
    resolution = value.get('resolution', '720p')
    if resolution not in {'480p', '720p', '1080p', '4k'}:
        raise ValueError('unsupported_parameter')
    veo_resolution = '720p' if resolution == '480p' else resolution
    mode = value.get('mode', 'text_to_video')
    if mode not in {'text_to_video', 'image_to_video'}:
        raise ValueError('unsupported_parameter')
    result = {
        'prompt': prompt.strip(),
        'duration_seconds': veo_duration,
        'aspect_ratio': aspect_ratio,
        'resolution': veo_resolution,
        'mode': mode,
    }
    if value.get('image') is not None:
        result['image'] = image(value['image'])
    return result


class Execution:
    def __init__(self, calls, client, *, transport=None):
        self.calls, self.client = calls, client
        self.transport = transport
        self.video_dir = Path(calls.store.path).parent / 'video_results'
        self.video_dir.mkdir(parents=True, exist_ok=True)
        with calls.store.connect() as db:
            db.execute('''CREATE TABLE IF NOT EXISTS channel_results (
                call_id TEXT PRIMARY KEY, ciphertext BLOB NOT NULL, created_at TEXT NOT NULL)''')
        self.analysis = Analysis(calls, client, transport)
        self.omni = OmniExecution(self)

    def submit(self, organization, caller, operation, task, model, value, account, ceiling, *, capability='image'):
        if capability == 'analysis':
            return self.analysis.submit(organization, caller, operation, task, model, value, account, ceiling)
        if capability == 'video':
            return self.submit_video(organization, caller, operation, task, model, value, account, ceiling)
        if model not in IMAGE_MODELS:
            raise ValueError('capability_not_supported')
        model = IMAGE_MODEL_ALIASES.get(model, model)
        value = payload(value)
        row, fresh = self.calls.reserve(organization, caller, operation, task, model, value, account, ceiling, media='image')
        if not fresh:
            return self.calls.project(row)
        # The persisted route and key version are used, not the account's latest configuration.
        try:
            base = origin(row['api_url'])
        except ValueError:
            self.calls.rejected(row['id'])
            raise
        key = self.calls.credential(row)
        parts = [{'inlineData': {'mimeType': item['mime_type'], 'data': item['data']}} for item in value['images']]
        parts.append({'text': value['prompt']})
        gen_cfg = {'responseModalities': ['IMAGE', 'TEXT']}
        image_cfg = {}
        if value.get('aspect_ratio'):
            image_cfg['aspectRatio'] = value['aspect_ratio']
        effective_resolution = None
        if value.get('resolution') and model != 'gemini-2.5-flash-image':
            effective_resolution = value['resolution']
            image_cfg['imageSize'] = IMAGE_RESOLUTION_MAP[effective_resolution]
        if image_cfg:
            gen_cfg['imageConfig'] = image_cfg
        req_body = {'contents': [{'parts': parts}], 'generationConfig': gen_cfg}
        try:
            if self.transport is None and json.loads(row['proxy_json']) != {'mode': 'direct'}:
                raise ProxyUnavailable()
            with self.transport(organization, json.loads(row['proxy_json'])) if self.transport else nullcontext(self.client) as client:
                active_model = model
                with client.stream('POST', base + '/v1beta/models/' + active_model + ':generateContent',
                    headers={'x-goog-api-key': key}, json=req_body, timeout=180,
                    follow_redirects=False) as result:
                    status = result.status_code
                    content = bytearray()
                    for chunk in result.iter_bytes():
                        content.extend(chunk)
                        if len(content) > 48 * 1024 * 1024:
                            return self.calls.project(row)
                fallback_model = IMAGE_PREVIEW_FALLBACKS.get(model)
                if status == 404 and fallback_model and b'not found' in bytes(content).lower():
                    active_model = fallback_model
                    with client.stream('POST', base + '/v1beta/models/' + active_model + ':generateContent',
                        headers={'x-goog-api-key': key}, json=req_body, timeout=180,
                        follow_redirects=False) as result:
                        status = result.status_code
                        content = bytearray()
                        for chunk in result.iter_bytes():
                            content.extend(chunk)
                            if len(content) > 48 * 1024 * 1024:
                                return self.calls.project(row)
                if status == 400 and 'imageSize' in gen_cfg.get('imageConfig', {}) and b'imagesize' in bytes(content).lower():
                    effective_resolution = None
                    retry_img_cfg = {k: v for k, v in gen_cfg['imageConfig'].items() if k != 'imageSize'}
                    retry_gen_cfg = {**gen_cfg}
                    if retry_img_cfg:
                        retry_gen_cfg['imageConfig'] = retry_img_cfg
                    else:
                        retry_gen_cfg.pop('imageConfig', None)
                    retry_body = {'contents': [{'parts': parts}], 'generationConfig': retry_gen_cfg}
                    with client.stream('POST', base + '/v1beta/models/' + active_model + ':generateContent',
                        headers={'x-goog-api-key': key}, json=retry_body, timeout=180,
                        follow_redirects=False) as result:
                        status = result.status_code
                        content = bytearray()
                        for chunk in result.iter_bytes():
                            content.extend(chunk)
                            if len(content) > 48 * 1024 * 1024:
                                return self.calls.project(row)
        except ProxyUnavailable:
            self.calls.rejected(row['id'])
            raise Conflict('proxy_unavailable') from None
        except httpx.HTTPError:
            return self.calls.project(row)
        if status in {400, 401, 403, 404, 422, 429}:
            self.calls.rejected(row['id'])
        elif 200 <= status < 300:
            try:
                data = json.loads(content)
                if not isinstance(data, dict) or ('candidates' not in data and 'promptFeedback' not in data):
                    raise ValueError('invalid_response')
                candidates = data.get('candidates', [])
                output = None
                failure_reason = None
                if not isinstance(candidates, list):
                    raise ValueError('invalid_response')
                for candidate in candidates:
                    if not isinstance(candidate, dict):
                        raise ValueError('invalid_response')
                    finish_reason = candidate.get('finishReason')
                    if finish_reason in {
                        'SAFETY', 'IMAGE_SAFETY', 'IMAGE_OTHER',
                        'PROHIBITED_CONTENT', 'RECITATION', 'BLOCKLIST', 'SPII',
                    }:
                        failure_reason = failure_reason or str(finish_reason).lower()
                        continue
                    for part in candidate.get('content', {}).get('parts', []):
                        inline = part.get('inlineData')
                        if inline:
                            output = image({'mime_type': inline.get('mimeType'), 'data': inline.get('data')})
                            break
                    if output:
                        break
                    if isinstance(finish_reason, str) and finish_reason.strip():
                        failure_reason = failure_reason or (
                            'no_image_returned' if finish_reason.strip() == 'STOP' else finish_reason.strip().lower()
                        )
                if not output and not failure_reason:
                    pf = data.get('promptFeedback')
                    block_reason = pf.get('blockReason') if isinstance(pf, dict) else None
                    failure_reason = (
                        block_reason.strip().lower()
                        if isinstance(block_reason, str) and block_reason.strip()
                        else 'no_image_returned'
                    )
                remote = data.get('responseId')
                remote = remote if isinstance(remote, str) and len(remote) <= 256 else None
                raw_usage = data.get('usageMetadata')
                clean_usage = safe_image_usage(raw_usage)
                settlement = (
                    image_settlement_amount(model, raw_usage, resolution=effective_resolution)
                    if output else None
                )
                self.finish(
                    row['id'],
                    output,
                    remote,
                    settlement=settlement,
                    usage=clean_usage,
                    reason_code=None if output else failure_reason,
                )
            except (ValueError, TypeError, AttributeError):
                # A malformed response cannot prove that no charge or generation occurred.
                pass
        return self.calls.project(self.calls.get(organization, row['id'], caller))

    def submit_video(self, organization, caller, operation, task, model, value, account, ceiling):
        if model not in VIDEO_MODELS:
            raise ValueError('capability_not_supported')
        if model in OMNI_MODELS:
            if model != OMNI_MODEL:
                try:
                    self.calls.by_operation(organization, caller, operation)
                except KeyError:
                    raise Conflict('model_retired') from None
            return self.omni.submit(organization, caller, operation, task, omni_payload(value, image), account, ceiling, model_id=model)
        if model in RETIRED_VIDEO_MODELS:
            # Existing intent is recoverable even after a provider model closes.
            # New intent must never reserve money or call a retired model.
            try:
                self.calls.by_operation(organization, caller, operation)
            except KeyError:
                raise Conflict('model_retired') from None
            legacy_value = video_payload(value)
            row, _ = self.calls.reserve(organization, caller, operation, task, model,
                                        legacy_value, account, ceiling, media='video')
            return self.calls.project(row)
        value = video_payload(value)
        row, fresh = self.calls.reserve(organization, caller, operation, task, model, value, account, ceiling, media='video')
        if not fresh:
            return self.calls.project(row)
        try:
            base = origin(row['api_url'])
        except ValueError:
            self.calls.rejected(row['id'])
            raise
        key = self.calls.credential(row)
        instance = {'prompt': value['prompt']}
        if value.get('image'):
            instance['image'] = {
                'bytesBase64Encoded': value['image']['data'],
                'mimeType': value['image']['mime_type'],
            }
        parameters = {
            'aspectRatio': value['aspect_ratio'],
            'durationSeconds': value['duration_seconds'],
            'resolution': value['resolution'],
        }
        try:
            if self.transport is None and json.loads(row['proxy_json']) != {'mode': 'direct'}:
                raise ProxyUnavailable()
            with self.transport(organization, json.loads(row['proxy_json'])) if self.transport else nullcontext(self.client) as client:
                with client.stream('POST', f'{base}/v1beta/models/{model}:predictLongRunning',
                                   headers={'x-goog-api-key': key},
                                   json={'instances': [instance], 'parameters': parameters},
                                   timeout=120, follow_redirects=False) as result:
                    status = result.status_code
                    content = bytearray()
                    for chunk in result.iter_bytes():
                        content.extend(chunk)
                        if len(content) > 1024 * 1024:
                            return self.calls.project(row)
        except ProxyUnavailable:
            self.calls.rejected(row['id'])
            raise Conflict('proxy_unavailable') from None
        except httpx.HTTPError:
            return self.calls.project(row)
        if status in {400, 401, 403, 404, 422, 429}:
            self.calls.rejected(row['id'])
        elif 200 <= status < 300:
            try:
                data = json.loads(content)
                op_name = data.get('name')
                if isinstance(op_name, str) and op_name.strip():
                    self.calls.accepted(row['id'], op_name.strip())
                    self.calls.observed(row['id'], 'in_progress')
            except (ValueError, TypeError, AttributeError):
                pass
        return self.calls.project(self.calls.get(organization, row['id'], caller))

    @staticmethod
    def _download_video(client, base, key, url):
        parsed_base = urlsplit(base)
        target = url if not url.startswith('/') else f'{parsed_base.scheme}://{parsed_base.netloc}{url}'
        for _ in range(4):
            parsed = urlsplit(target)
            if parsed.scheme not in {'http', 'https'} or not parsed.hostname:
                raise ValueError('invalid_video_url')
            same_origin = (parsed.scheme == parsed_base.scheme and parsed.netloc == parsed_base.netloc)
            headers = {'x-goog-api-key': key} if same_origin else {}
            with client.stream('GET', target, headers=headers, follow_redirects=False, timeout=180) as res:
                if res.status_code in {301, 302, 303, 307, 308}:
                    location = res.headers.get('location', '')
                    if not location:
                        raise ValueError('redirect_missing_location')
                    target = location if not location.startswith('/') else f'{parsed.scheme}://{parsed.netloc}{location}'
                    continue
                if res.status_code != 200:
                    raise ValueError(f'download_http_{res.status_code}')
                raw = bytearray()
                for chunk in res.iter_bytes():
                    raw.extend(chunk)
                    if len(raw) > MAX_VIDEO_BYTES:
                        raise ValueError('video_size_exceeded')
                if not raw or b'ftyp' not in bytes(raw[:32]):
                    raise ValueError('invalid_video_payload')
                return bytes(raw)
        raise ValueError('too_many_redirects')

    def refresh(self, organization, caller, call_id):
        row = self.calls.get(organization, call_id, caller)
        if row['model_id'] in OMNI_MODELS and row.get('media') == 'video':
            return self.omni.refresh(organization, caller, call_id)
        if row.get('media') == 'analysis':
            self.analysis.cleanup(organization, caller, call_id)
            return self.calls.project(row)
        if (row.get('media') != 'video' or row['state'] in {'completed', 'failed', 'rejected'}
                or not row.get('provider_request_id')):
            return self.calls.project(row)
        try:
            base = origin(row['api_url'])
            key = self.calls.credential(row)
            if self.transport is None and json.loads(row['proxy_json']) != {'mode': 'direct'}:
                raise ProxyUnavailable()
            with self.transport(organization, json.loads(row['proxy_json'])) if self.transport else nullcontext(self.client) as client:
                op_name = row['provider_request_id'].lstrip('/')
                with client.stream('GET', f'{base}/v1beta/{op_name}',
                                   headers={'x-goog-api-key': key},
                                   follow_redirects=False, timeout=60) as result:
                    if result.status_code == 404:
                        self.calls.observed(call_id, 'failed')
                        return self.calls.project(self.calls.get(organization, call_id, caller))
                    if not (200 <= result.status_code < 300):
                        return self.calls.project(row)
                    raw = bytearray()
                    for chunk in result.iter_bytes():
                        raw.extend(chunk)
                        if len(raw) > 2 * 1024 * 1024:
                            raise ValueError('response_too_large')
                data = json.loads(raw)
                if data.get('error'):
                    self.calls.observed(call_id, 'failed')
                elif data.get('done') is True:
                    resp = data.get('response') if isinstance(data.get('response'), dict) else {}
                    gen_resp = resp.get('generateVideoResponse') if isinstance(resp.get('generateVideoResponse'), dict) else resp
                    samples = gen_resp.get('generatedSamples') or gen_resp.get('videos') or []
                    video_uri = None
                    if isinstance(samples, list) and samples:
                        first = samples[0] if isinstance(samples[0], dict) else {}
                        vobj = first.get('video') if isinstance(first.get('video'), dict) else first
                        video_uri = vobj.get('uri') or vobj.get('url')
                    if not isinstance(video_uri, str) or not video_uri.strip():
                        self.calls.observed(call_id, 'failed')
                    else:
                        video_bytes = self._download_video(client, base, key, video_uri.strip())
                        target_path = self.video_dir / f'{call_id}.bin'
                        temp_path = self.video_dir / f'{call_id}.bin.tmp'
                        temp_path.write_bytes(self.calls.store.cipher.encrypt(video_bytes))
                        temp_path.replace(target_path)
                        self.calls.complete_video(call_id)
                else:
                    self.calls.observed(call_id, 'in_progress')
        except ProxyUnavailable:
            raise Conflict('proxy_unavailable') from None
        except (httpx.HTTPError, ValueError, TypeError, KeyError, OSError):
            pass
        return self.calls.project(self.calls.get(organization, call_id, caller))

    def finish(self, call_id, output, provider_id, *, settlement=None, usage=None, reason_code=None):
        timestamp = now()
        usage_json = json.dumps(usage, separators=(',', ':')) if usage is not None else None
        with self.calls.store.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            row = db.execute('SELECT state FROM channel_calls WHERE id=?', (call_id,)).fetchone()
            if row is None or row['state'] != 'acceptance_unknown':
                return
            if output:
                ciphertext = self.calls.store.cipher.encrypt(json.dumps(output).encode())
                db.execute('INSERT INTO channel_results VALUES (?,?,?)', (call_id, ciphertext, timestamp))
            if output and settlement is not None:
                db.execute(
                    "UPDATE channel_calls SET state='completed',accepted=1,provider_request_id=?,"
                    "settlement_amount=?,settlement_source='price_table',usage_json=?,updated_at=?,finished_at=?, "
                    "revision=revision+1 WHERE id=?",
                    (provider_id, amount(settlement), usage_json, timestamp, timestamp, call_id),
                )
            else:
                db.execute('UPDATE channel_calls SET state=?,accepted=1,provider_request_id=?,reason_code=?,usage_json=?,updated_at=?,finished_at=?, '
                           'revision=revision+1 WHERE id=?',
                           ('completed' if output else 'failed', provider_id, None if output else reason_code, usage_json, timestamp, timestamp, call_id))

    def result(self, organization, caller, call_id):
        row = self.calls.get(organization, call_id, caller)
        if row.get('media') == 'analysis':
            return self.analysis.result(organization, caller, call_id)
        with self.calls.store.connect() as db:
            result = db.execute('SELECT ciphertext FROM channel_results WHERE call_id=?', (call_id,)).fetchone()
        if result is None:
            raise Conflict('result_not_available')
        output = json.loads(self.calls.store.cipher.decrypt(result['ciphertext']))
        return {**self.calls.project(row), 'image': output}

    def video_result(self, organization, caller, call_id) -> bytes:
        row = self.calls.get(organization, call_id, caller)
        if row.get('state') != 'completed':
            self.refresh(organization, caller, call_id)
            row = self.calls.get(organization, call_id, caller)
        path = self.video_dir / f'{call_id}.bin'
        if row.get('state') != 'completed' or not path.is_file():
            raise Conflict('result_not_available')
        return self.calls.store.cipher.decrypt(path.read_bytes())
