"""Simulated gateway faults exercise the real provider, worker graph and stage store."""
import json
from pathlib import Path
from urllib.error import HTTPError

import pytest

from bioalgo.provider import Provider, ProviderError
from bioalgo.state import Store, StateError
from bioalgo.workers import DeepAgentsWorker
from bioalgo.live import planner_prompt


def completed_plan():
    deps = {'research': ['planning'], 'develop-a': ['research'], 'develop-b': ['research'],
            'evaluate': ['develop-a', 'develop-b'], 'critic': ['evaluate']}
    roles = {'research': 'researcher', 'develop-a': 'developer', 'develop-b': 'developer',
             'evaluate': 'deterministic', 'critic': 'critic'}
    tasks = [{'id': k, 'question': 'Explicit offline protocol fixture', 'dependencies': v,
              'executor_role': roles[k], 'output_contract': {'requires_artifacts': True}}
             for k, v in deps.items()]
    return {'status': 'completed', 'output': [{'type': 'function_call', 'name': 'submit_plan',
            'call_id': 'fixture-call', 'arguments': json.dumps({'tasks': tasks})}], 'usage': {'total_tokens': 1}}


def test_two_gateway_failures_then_real_worker_artifact(tmp_path, monkeypatch):
    monkeypatch.setenv('LLM_API_KEY', 'fixture-secret')
    sleeps = []
    monkeypatch.setattr('bioalgo.provider.time.sleep', sleeps.append)
    provider = Provider(tmp_path / 'ledger', request_limit=3, max_retries=2, retry_http_statuses=[502, 503, 504])
    replies = iter([504, 502, completed_plan()])
    def transport(payload):
        reply = next(replies)
        if isinstance(reply, int):
            raise HTTPError('fixture', reply, 'fixture-secret', {}, None)
        return reply
    monkeypatch.setattr(provider, '_transport', transport)
    result = DeepAgentsWorker(provider).run('planner', planner_prompt(), tmp_path / 'workers', required_artifacts=['plan.json'])
    assert Path(result.workspace, 'plan.json').is_file()
    starts = [r for r in provider.records if r['event'] == 'request_start']
    assert len(starts) == 3 and len({r['logical_request_id'] for r in starts}) == 1
    assert [r['attempt'] for r in starts] == [0, 1, 2]
    assert sleeps == [2, 4]
    assert provider.summary()['unknown_completion'] == [r['request_id'] for r in starts[:2]]
    assert 'fixture-secret' not in provider.log_path.read_text()


@pytest.mark.parametrize('status,expected', [(504, 2), (503, 2), (401, 1), (403, 1), (422, 1), (429, 1)])
def test_budget_and_nontransient_failure_boundaries(tmp_path, monkeypatch, status, expected):
    monkeypatch.setenv('LLM_API_KEY', 'fixture-key')
    monkeypatch.setattr('bioalgo.provider.time.sleep', lambda _: None)
    provider = Provider(tmp_path / 'ledger', request_limit=2, max_retries=2, retry_http_statuses=[502, 503, 504])
    def fail(payload):
        raise HTTPError('fixture', status, 'private', {}, None)
    monkeypatch.setattr(provider, '_transport', fail)
    with pytest.raises(ProviderError):
        provider.request('fixture')
    assert provider.request_count == expected
    resumed = Provider(provider.log_path, request_limit=2, max_retries=2, retry_http_statuses=[504])
    assert resumed.request_count == expected
    if status == 504:
        monkeypatch.setattr(resumed, '_transport', lambda _: pytest.fail('Exhausted budget reached transport'))
        with pytest.raises(ProviderError, match='budget'):
            resumed.request('fixture')


def test_explicit_gateway_stage_revision_retains_failure_and_cache(tmp_path):
    with Store(tmp_path / 'state.sqlite') as store:
        store.create_run('r', 'live', {}, 'v1')
        path = tmp_path / 'evidence'
        path.write_text('frozen')
        store.stage('r', 'evidence', {}, lambda: ({'frozen': True}, [path]))
        def fail():
            raise ProviderError('http_error', 'HTTP 504', diagnostic={'http_status': 504})
        with pytest.raises(ProviderError):
            store.stage('r', 'plan', {}, fail)
        before = dict(store.db.execute("SELECT * FROM stages WHERE id='plan'").fetchone())
        with pytest.raises(StateError, match='explicit'):
            store.stage('r', 'plan', {}, fail)
        with pytest.raises(StateError, match='changed'):
            store.stage('r', 'plan', {'changed': True}, fail, retry_failed_gateway=True)
        output = tmp_path / 'plan'
        output.write_text('validated fixture output')
        assert store.stage('r', 'plan', {}, lambda: ({'done': True}, [output]), retry_failed_gateway=True)['done']
        previous = store.db.execute('SELECT snapshot FROM stage_attempt_history').fetchone()[0]
        assert json.loads(previous) == before
        assert store.db.execute("SELECT attempts FROM stages WHERE id='plan'").fetchone()[0] == 2
        assert store.stage('r', 'evidence', {}, lambda: pytest.fail('Repeated completed work')) == {'frozen': True}
        with pytest.raises(StateError, match='changed'):
            store.create_run('r', 'live', {}, 'v2')


@pytest.mark.parametrize('category,status', [('authentication', 401), ('model_output', None), ('timeout', None), ('budget', None), ('protocol', None)])
def test_stage_recovery_rejects_unrelated_failures(tmp_path, category, status):
    with Store(tmp_path / 'db') as store:
        store.create_run('r', 'live', {}, 'v')
        def fail():
            raise ProviderError(category, 'fixture', diagnostic={'http_status': status})
        with pytest.raises(ProviderError):
            store.stage('r', 'plan', {}, fail)
        with pytest.raises(StateError, match='explicit'):
            store.stage('r', 'plan', {}, fail, retry_failed_gateway=True)


def test_interrupted_stage_still_requires_reconciliation(tmp_path):
    with Store(tmp_path / 'db') as store:
        store.create_run('r', 'live', {}, 'v')
        def interrupt():
            raise KeyboardInterrupt()
        with pytest.raises(KeyboardInterrupt):
            store.stage('r', 'plan', {}, interrupt)
        with pytest.raises(StateError, match='unknown completion'):
            store.stage('r', 'plan', {}, interrupt, retry_failed_gateway=True)


def test_explicit_disconnected_stream_stage_recovery(tmp_path):
    with Store(tmp_path / 'db') as store:
        store.create_run('r', 'live', {}, 'v')
        def disconnect():
            raise ProviderError('protocol', 'Stream interrupted', diagnostic={
                'transport_observation': {'stream_failure_kind': 'connection_ended'}})
        with pytest.raises(ProviderError):
            store.stage('r', 'research', {}, disconnect)
        output = tmp_path / 'evidence.md'
        output.write_text('Fixture evidence; not live research')
        assert store.stage('r', 'research', {}, lambda: ('recovered', [output]), retry_failed_gateway=True) == 'recovered'
        assert store.db.execute('SELECT COUNT(*) FROM stage_attempt_history').fetchone()[0] == 1
