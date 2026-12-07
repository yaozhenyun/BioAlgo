"""Exercise the new role model against the actual cache and provider path, offline."""
from copy import deepcopy
import json
from pathlib import Path

from bioalgo import provider
from bioalgo import workers

RELEASE = Path(__file__).resolve().parents[1]


def test_sol62_primary_and_existing_effort_policy_with_explicit_cache(tmp_path, monkeypatch):
    monkeypatch.setenv('LLM_MODEL', 'gpt-6.2-sol')
    monkeypatch.setenv('LLM_BASE_URL', 'https://api.openai.com/v1')
    client = provider.Provider(tmp_path / 'ledger.jsonl', prompt_cache=True, reasoning_effort='low', max_retries=0)
    client.role_models = {'primary': 'gpt-6.2-sol', 'secondary': 'gpt-6.1-terra'}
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
        ('gpt-6.1-terra', 'high'), ('gpt-6.2-sol', 'low'),
    ]
    assert all('prompt_cache_breakpoint' in json.dumps(v) for v in received)
