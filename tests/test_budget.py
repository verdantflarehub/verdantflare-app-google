from decimal import Decimal
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from starlette.testclient import TestClient

from google_channel.server import create_execution
from google_channel.store import Conflict
from google_channel.video_pricing import OMNI_MODEL


class BudgetTest(TestCase):
    def setUp(self):
        # No store, account or upstream client. A quote must need none of them.
        self.service = SimpleNamespace(accepting=True)
        self.api = TestClient(create_execution(
            self.service, 'e' * 40, analysis_token='a' * 40, analysis_enabled=True,
            video_catalog=[dict(model_id=OMNI_MODEL, operation='video.generate', execution_state='enabled')],
            analysis_catalog=[dict(model_id='gemini-3-flash-preview', execution_state='enabled'),
                              dict(model_id='gemini-2.5-pro', execution_state='disabled')]))
        self.addCleanup(self.api.close)

    def test_analysis_only_listener_lists_and_quotes_without_media_tokens(self):
        model = 'gemini-3-flash-preview'
        with TestClient(create_execution(
                self.service, '', analysis_token='a' * 40, analysis_enabled=True,
                analysis_catalog=[dict(model_id=model, execution_state='enabled')])) as api:
            headers = {'Authorization': 'Bearer ' + 'a' * 40, 'X-Organization-Id': 'org',
                       'X-Caller-Id': 'world-analysis'}
            query = dict(action='list', operation='world.analyze')
            result = api.post('/v1/budget', headers=headers, json=query)
            self.assertEqual(result.status_code, 200)
            self.assertEqual([m['model_id'] for m in result.json()['models']], [model])
            quote = dict(query, action='quote', model_id=model, count=3, spec={})
            result = api.post('/v1/budget', headers=headers, json=quote)
            self.assertEqual(result.status_code, 200)
            self.assertEqual(result.json()['reason'], 'rate_unknown')
            self.assertIsNone(result.json()['amount'])

    def post(self, caller, data, status=200):
        headers = {'Authorization': 'Bearer ' + ('a' if caller == 'world-analysis' else 'e') * 40,
                   'X-Organization-Id': 'org', 'X-Caller-Id': caller}
        r = self.api.post('/v1/budget', headers=headers, json=data)
        self.assertEqual(r.status_code, status, r.text)
        self.assertEqual(r.headers['Cache-Control'], 'no-store')
        return r.json()

    def test_budget_requires_unambiguous_identity(self):
        for caller, operation in [('image-mcp', 'image.generate'), ('video-mcp', 'video.generate'),
                                  ('world-analysis', 'world.analyze')]:
            headers = [('Authorization', 'Bearer ' + ('a' if caller == 'world-analysis' else 'e') * 40),
                       ('X-Organization-Id', 'org'), ('X-Caller-Id', caller)]
            for extra in [('x-organization-id', 'other'), ('x-caller-id', 'other'), headers[-1]]:
                for action in ('list', 'quote'):
                    with self.subTest(caller=caller, action=action, header=extra[0]):
                        r = self.api.post('/v1/budget', headers=headers + [extra],
                                          json=dict(action=action, operation=operation))
                        self.assertEqual(r.status_code, 403)
                        self.assertEqual(r.json(), {'error': 'forbidden', 'code': 'FORBIDDEN'})
                        self.assertEqual(r.headers['Cache-Control'], 'no-store')

    def test_catalog_scope(self):
        for caller, op, expected in [
                ('image-mcp', 'image.generate', 'gemini-nano-banana-3'),
                ('image-mcp', 'image.edit', 'gemini-nano-banana-3'),
                ('video-mcp', 'video.generate', OMNI_MODEL),
                ('world-analysis', 'world.analyze', 'gemini-3-flash-preview')]:
            req = dict(action='list', operation=op)
            rows = self.post(caller, req)['models']
            self.assertIn(expected, [r['model_id'] for r in rows])
            self.assertTrue(all(r['operation'] == op and r['unit'] == 'USD' for r in rows))
            self.assertNotIn('gemini-2.5-pro', [r['model_id'] for r in rows])
            for other in {'image-mcp', 'video-mcp', 'world-analysis'} - {caller}:
                self.assertEqual(self.post(other, req, 403)['error']['code'], 'forbidden')
        self.service.accepting = False
        self.assertEqual(self.post('image-mcp', dict(action='list', operation='image.generate'))['models'], [])

    def test_image_subtotal_and_controls(self):
        req = dict(action='quote', operation='image.generate', model_id='gemini-nano-banana-3',
                   count=2, spec=dict(resolution='1k'))
        r = self.post('image-mcp', req)
        self.assertEqual(r['status'], 'partial')
        self.assertIsNone(r['amount'])
        self.assertEqual(Decimal(r['items'][0]['amount']), Decimal('0.0672'))
        for invalid in [dict(req, count=True), dict(req, count=0), dict(req, spec={}),
                        dict(req, spec={'prompt': 'private'}), dict(req, action='legacy'),
                        dict(req, operation='image.edit'), dict(req, spec=dict(resolution='9k'))]:
            r = self.post('image-mcp', invalid, 400)
            self.assertNotIn('private', str(r))
        for value, field in [(dict(req, points=None), 'points'),
                             (dict(req, spec={'budget_limit': None}), 'spec.budget_limit')]:
            self.assertEqual(self.post('image-mcp', value, 422)['error'],
                             dict(code='unsupported_parameter', field=field))

    def test_video_and_world(self):
        req = dict(action='quote', operation='video.generate', model_id=OMNI_MODEL,
                   count=2, spec=dict(duration_seconds=5, resolution='720p'))
        with patch('google_channel.budget.estimate', side_effect=Conflict('price_table_expired')):
            r = self.post('video-mcp', req)
            self.assertEqual((r['status'], r['reason'], r['amount']), ('unknown', 'price_table_expired', None))
        with patch('google_channel.budget.estimate', return_value={'known_amount': '0.25'}):
            r = self.post('video-mcp', req)
            self.assertEqual(r['items'][0]['amount'], '0.50')
            self.assertIsNone(r['amount'])
        for mode, count in [('text_to_video', 1), ('image_to_video', 0)]:
            spec = dict(req['spec'], mode=mode, reference_count=count)
            self.assertEqual(self.post('video-mcp', dict(req, spec=spec), 400)['error']['field'],
                             'spec.reference_count')
        retired = dict(req, model_id='veo-3.1-lite-generate-preview')
        self.assertEqual(self.post('video-mcp', retired, 400)['error']['code'], 'model_retired')
        world = dict(req, operation='world.analyze', model_id='gemini-3-flash-preview', spec={})
        self.assertEqual(self.post('world-analysis', world)['status'], 'unknown')
        self.assertEqual(self.post('world-analysis', dict(world, model_id='gemini-2.5-pro'), 400)['error']['code'],
                         'capability_not_supported')
