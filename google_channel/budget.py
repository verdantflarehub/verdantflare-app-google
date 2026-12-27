"""Read-only Google price queries. No client, account, ledger or media access."""
from decimal import Decimal

from .analysis import MODELS as ANALYSIS_MODELS
from .execution import IMAGE_ASPECT_MAP, IMAGE_MODEL_ALIASES, IMAGE_MODELS, IMAGE_PRICE_TABLE
from .store import Conflict
from .video_pricing import OMNI_MODEL, RETIRED_VIDEO_MODELS, estimate


OPERATIONS = {
    'image-mcp': ('image.generate', 'image.edit'),
    'video-mcp': ('video.generate',),
    'world-analysis': ('world.analyze',),
}
CONTROLS = ('budget_limit', 'budget_unit', 'price_ceiling', 'budget_per_call', 'total_budget',
            'points', 'platform_points', 'budget', 'quote_id', 'approval', 'approved',
            'approval_id', 'budget_approved')


def error(code, field=None, status=400):
    detail = {'code': code}
    if field:
        detail['field'] = field
    return {'error': detail}, status


def options(entry, operation):
    """Intersect published options with those understood by this adapter."""
    props = entry.get('parameter_schema', {}).get('properties', {})
    if operation == 'world.analyze':
        return {}
    if operation == 'video.generate':
        limits = dict(duration_seconds=list(range(3, 11)), resolution=['720p'],
                      aspect_ratio=['16:9', '9:16'], mode=['text_to_video', 'image_to_video'],
                      reference_count=[0, 1])
    else:
        images = props.get('images', {})
        maximum = min(12, images.get('maxItems', 6))
        refs = list(range(max(1, images.get('minItems', 1)), maximum + 1)) if operation == 'image.edit' else [0]
        limits = dict(resolution=['1k', '2k', '4k'], aspect_ratio=list(IMAGE_ASPECT_MAP), reference_count=refs)
    for name, values in limits.items():
        rule = props.get(name, {})
        limits[name] = [v for v in values if v in rule.get('enum', values) and
                        (not isinstance(v, int) or rule.get('minimum', v) <= v <= rule.get('maximum', v))]
    return limits


def catalog(entries, operation):
    supported = (ANALYSIS_MODELS if operation == 'world.analyze' else
                 {OMNI_MODEL} if operation == 'video.generate' else IMAGE_MODELS)
    published = 'analysis.analyze' if operation == 'world.analyze' else operation
    rows = {}
    for entry in entries:
        model = entry['model_id']
        if (entry.get('execution_state') != 'enabled' or model not in supported
                or entry.get('operation', published) != published):
            continue
        restrictions = options(entry, operation)
        if all(restrictions.values()):
            rows[model] = dict(model_id=model, operation=operation, unit='USD', **restrictions)
    return rows


def budget(value, caller, entries, accepting):
    action, operation = value.get('action'), value.get('operation')
    spec = value.get('spec')
    for prefix, obj in [('', value), ('spec.', spec)]:
        if isinstance(obj, dict):
            for key in CONTROLS:
                if key in obj:
                    return error('unsupported_parameter', prefix + key, 422)
    if action not in ('list', 'quote'):
        return error('invalid_argument', 'action')
    if not isinstance(operation, str) or not operation:
        return error('invalid_argument', 'operation')
    if operation not in OPERATIONS.get(caller, ()):
        return error('forbidden', status=403)
    rows = catalog(entries, operation) if accepting else {}
    if action == 'list':
        if set(value) != {'action', 'operation'}:
            return error('invalid_argument', 'request')
        return {'source': 'google', 'models': list(rows.values())}, 200

    model, count = value.get('model_id'), value.get('count')
    if not isinstance(model, str) or not model:
        return error('invalid_argument', 'model_id')
    if operation == 'video.generate' and model in RETIRED_VIDEO_MODELS:
        return error('model_retired')
    if model not in rows:
        return error('capability_not_supported')
    if type(count) is not int or not 1 <= count <= 12:
        return error('invalid_argument', 'count')
    if not isinstance(spec, dict):
        return error('invalid_argument', 'spec')
    if set(value) != {'action', 'operation', 'model_id', 'count', 'spec'}:
        return error('invalid_argument', 'request')
    row = rows[model]
    for key, v in spec.items():
        if key not in row or not isinstance(row[key], list):
            return error('invalid_argument', 'spec')
        if type(v) is not type(row[key][0]) or v not in row[key]:
            return error('invalid_argument', 'spec.' + key)

    result = dict(source='google', operation=operation, model_id=model, count=count,
                  status='unknown', amount=None, unit='USD', reason='rate_unknown')
    if operation == 'world.analyze':
        # An analysis call count does not tell us the audio/visual token usage.
        return result, 200
    if operation == 'video.generate':
        if 'duration_seconds' not in spec:
            return error('invalid_argument', 'spec.duration_seconds')
        expected = int(spec.get('mode', 'text_to_video') == 'image_to_video')
        if spec.get('reference_count', 0) != expected:
            return error('invalid_argument', 'spec.reference_count')
        try:
            price = estimate(dict(resolution=spec.get('resolution', '720p'),
                                  duration=str(spec['duration_seconds']) + 's'))
        except Conflict as exc:
            result['reason'] = 'price_table_expired' if str(exc) == 'price_table_expired' else 'price_unknown'
            return result, 200
        subtotal = Decimal(price['known_amount'])
    else:
        if operation == 'image.edit' and 'reference_count' not in spec:
            return error('invalid_argument', 'spec.reference_count')
        if 'resolution' not in spec:
            return error('invalid_argument', 'spec.resolution')
        price = IMAGE_PRICE_TABLE.get(IMAGE_MODEL_ALIASES.get(model, model))
        if not price:
            return result, 200
        tokens = price['image_tokens_by_resolution'].get(spec['resolution'])
        if not tokens:
            return result, 200
        subtotal = tokens * price['image_output_per_1m_usd'] / Decimal(1000000)
    # Input and text usage is only known after execution. Never quote the
    # output component alone as the price of the entire request.
    result.update(status='partial', reason='input_and_text_usage_unknown',
                  items=[dict(unit='USD', amount=format(subtotal * count, 'f'))])
    return result, 200
