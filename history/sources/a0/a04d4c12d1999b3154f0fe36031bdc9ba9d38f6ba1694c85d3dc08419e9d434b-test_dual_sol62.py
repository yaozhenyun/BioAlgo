"""Exercise the new role model against the actual cache and provider path, offline."""
from copy import deepcopy
import json
from pathlib import Path
import runpy

from bioalgo import provider
from bioalgo import workers

RELEASE = Path(__file__).resolve().parents[1]


def test_sol62_primary_and_existing_effort_policy_with_explicit_cache(tmp_path, monkeypatch):
    monkeypatch.setenv('LLM_MODEL', 'gpt-6.2-sol')
    monkeypatch.setenv('LLM_BASE_URL', 'https://api.openai.com/v1')
    client = provider.Provider(tmp_path / 'ledger.jsonl', prompt_cache=True, reasoning_effort='low', max_retries=0)
    client.role_models = {'primary': 'gpt-6.2-sol', 'secondary': 'gpt-6.2-sol'}
    received = []

    def exchange(payload):
        received.append(deepcopy(payload))
        return {
            'id': 'resp_fixture_' + str(len(received)),
            'status': 'completed',
            'model': payload['model'],
            'output': [{'type': 'message', 'role': 'assistant',
                        'content': [{'type': 'output_text', 'text': 'OK'}]}],
        }

    monkeypatch.setattr(client, '_transport', exchange)
    for role in ('experiment_manager', 'developer', 'researcher'):
        session = provider.PromptCacheSession(client, role)
        options = dict(role=role, instructions='fixed', prompt_cache_session=session,
                       request_tail_instructions='controller')
        with client.role_budget(role, max_requests=3, timeout_seconds=60):
            if role == 'experiment_manager':
                plan = workers.ReaderPacing(role)
                for phase in ('gather', 'submit'):
                    workers._worker_request(client, 'offline task', pace=(plan, phase), **options)
            else:
                monkeypatch.setattr(workers, 'current', lambda: {'efficient_rounds': True})
                workers._worker_request(client, 'offline task', **options)
        assert client.reasoning_effort == 'low'
    assert [(v['model'], v['reasoning']['effort']) for v in received] == [
        ('gpt-6.2-sol', 'low'), ('gpt-6.2-sol', 'high'),
        ('gpt-6.2-sol', 'high'), ('gpt-6.2-sol', 'low'),
    ]
    starts = [r for r in client.records if r.get('event') == 'request_start']
    assert [r['model_tier'] for r in starts] == ['primary', 'primary', 'secondary', 'primary']
    assert all('prompt_cache_breakpoint' in json.dumps(v) for v in received)



def test_model_catalog_has_both_defaults_and_one_selectable_model(monkeypatch):
    api = runpy.run_path(str(RELEASE / 'studio/model_config.py'))
    credentials = api['credentials']
    profiles = api['PROFILES']
    def private(path):
        key = 'openai-relay' if path.name == 'credentials.json' else path.stem
        return {'base_url': profiles[key][1], 'api_key': 'offline-key'}
    monkeypatch.setitem(credentials.__globals__, 'private', private)
    catalog = api['catalog']()
    assert catalog['default']['model'] == catalog['default']['secondary_model'] == 'gpt-6.2-sol'
    assert all(row['models'] == ['gpt-6.2-sol'] for row in catalog['profiles'])
    assert credentials({'model': 'gpt-6.1-sol'}).get('secondary_model') is None
    assert credentials({'model': 'gpt-6.2-sol', 'secondary_model': 'gpt-6.1-terra'})['secondary_model'] == 'gpt-6.1-terra'


def test_identical_models_reuse_primary_capability_check(tmp_path, monkeypatch):
    client = provider.Provider(tmp_path / 'ledger.jsonl', max_retries=0)
    client.role_models = {'primary': 'gpt-6.2-sol', 'secondary': 'gpt-6.2-sol'}
    probes = []

    def probe(role, backend, allow_fallback):
        probes.append(role)
        return {'supported': True, 'backend': backend, 'requests': 1}

    monkeypatch.setattr(client, '_probe_backend', probe)
    report = client.capability_check()
    assert report['supported'] and probes == ['capability_primary']
    assert report['tier_checks']['secondary']['reused_from'] == 'primary'
    assert report['tier_checks']['secondary']['requests'] == 0
