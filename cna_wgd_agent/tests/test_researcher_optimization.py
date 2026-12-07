"""Real worker graph with explicitly simulated transport, never live acceptance."""
import io
import json
from pathlib import Path

import pytest

from bioalgo.contracts import Budget
from bioalgo.provider import Provider, ProviderError
from bioalgo.response_stream import StreamDisconnected, StreamProtocolError, read_response_stream
from bioalgo.workers import DeepAgentsWorker, TransportRecoveryAllowance


def envelope(content='Evidence from source S1, locator section 2; limitations remain unresolved.'):
    return {'status': 'completed', 'output': [{'type': 'function_call', 'call_id': 'c1',
            'name': 'submit_evidence', 'arguments': json.dumps({'content': content})}], 'usage': {'total_tokens': 5}}


@pytest.mark.parametrize('backend', ['native', 'json_action'])
def test_researcher_has_only_submission_and_writes_artifact(tmp_path, monkeypatch, backend):
    monkeypatch.setenv('LLM_API_KEY', 'fixture-secret')
    provider = Provider(request_limit=1, max_retries=0)
    def transport(payload):
        assert 'provenance references' in payload['instructions']
        if backend == 'native':
            assert [t['name'] for t in payload['tools']] == ['submit_evidence']
            assert payload['tool_choice']['name'] == 'submit_evidence'
            return envelope()
        return {'status': 'completed', 'output': [{'type': 'message', 'role': 'assistant', 'content': [
            {'type': 'output_text', 'text': json.dumps({'tool': 'submit_evidence', 'arguments': {'content': 'Source S1, section 2; unresolved evidence.'}})}]}]}
    monkeypatch.setattr(provider, '_transport', transport)
    result = DeepAgentsWorker(provider, backend).run('researcher', 'Write evidence.md', tmp_path,
        evidence={'source': 'S1', 'path': '/unavailable/source.pdf'}, required_artifacts=['evidence.md'])
    assert Path(result.workspace, 'evidence.md').stat().st_size > 0
    assert provider.request_count == 1 and result.audit['completion_basis'] == 'evidence_artifact_submission'


def test_completed_prose_is_returned_to_model_for_one_bounded_submission(tmp_path, monkeypatch):
    monkeypatch.setenv('LLM_API_KEY', 'fixture-key')
    provider = Provider(request_limit=4, max_retries=0)
    calls = []
    draft = 'Source S1 section 2: original model-authored draft with unresolved assumptions.'
    def transport(payload):
        calls.append(payload)
        if len(calls) == 1:
            return {'status':'completed','output':[{'type':'message','role':'assistant',
                'content':[{'type':'output_text','text':draft}]}]}
        assert draft in json.dumps(payload['input'])
        assert 'do not restart research' in json.dumps(payload['input'])
        assert payload['tool_choice']['name'] == 'submit_evidence'
        assert not list(tmp_path.rglob('evidence.md'))
        return envelope(draft)
    monkeypatch.setattr(provider, '_transport', transport)
    with provider.role_budget('researcher',max_requests=4,timeout_seconds=300):
        result = DeepAgentsWorker(provider).run('researcher','Write evidence.md',tmp_path/'workers',
            evidence='Source S1 section 2: frozen evidence',required_artifacts=['evidence.md'])
    assert provider.request_count == 2
    assert Path(result.workspace,'evidence.md').read_text() == draft
    assert len(list((tmp_path/'workers').iterdir())) == 1


def test_repeated_research_prose_is_not_accepted_or_retried_forever(tmp_path, monkeypatch):
    monkeypatch.setenv('LLM_API_KEY', 'fixture-key')
    provider = Provider(request_limit=4,max_retries=0)
    monkeypatch.setattr(provider,'_transport',lambda payload:{'status':'completed','output':[
        {'type':'message','role':'assistant','content':[{'type':'output_text','text':'Unsaved draft'}]}]})
    with pytest.raises(ProviderError,match='exactly one complete artifact'):
        DeepAgentsWorker(provider).run('researcher','Write evidence.md',tmp_path/'workers',
            evidence='Source S1',required_artifacts=['evidence.md'])
    assert provider.request_count == 2
    assert not list(tmp_path.rglob('evidence.md'))


def test_oversized_draft_is_compressed_by_model_before_artifact_acceptance(tmp_path, monkeypatch):
    monkeypatch.setenv('LLM_API_KEY','fixture-key')
    provider=Provider(request_limit=3,max_retries=0)
    calls=[]
    draft='Source S1. '+('Repeated text. '*20)+'Limitations remain.'
    final='Source S1: method. Limitations remain.'
    def transport(payload):
        calls.append(payload)
        assert not list(tmp_path.rglob('evidence.md'))
        if len(calls)==1:
            return envelope(draft)
        assert draft in json.dumps(payload['input'])
        assert 'maximum_characters' in json.dumps(payload['input'])
        return envelope(final)
    monkeypatch.setattr(provider,'_transport',transport)
    with provider.role_budget('researcher',max_requests=3,timeout_seconds=300):
        result=DeepAgentsWorker(provider,'native',explicit_submission=True).run(
            'researcher','Write evidence.md',tmp_path/'workers',evidence='Source S1',
            required_artifacts=['evidence.md'],research_character_limit=80)
    assert Path(result.workspace,'evidence.md').read_text()==final
    assert provider.request_count==2
    assert len(list((tmp_path/'workers').iterdir()))==1


def test_rejected_research_cannot_escape_shared_role_request_limit(tmp_path, monkeypatch):
    monkeypatch.setenv('LLM_API_KEY','fixture-key')
    provider=Provider(request_limit=None,max_retries=0)
    monkeypatch.setattr(provider,'_transport',lambda payload:envelope('x'*81))
    with provider.role_budget('researcher',max_requests=2,timeout_seconds=300):
        with pytest.raises(ProviderError) as raised:
            DeepAgentsWorker(provider,'native',explicit_submission=True).run(
                'researcher','Write evidence.md',tmp_path/'workers',evidence='Source S1',
                required_artifacts=['evidence.md'],research_character_limit=80)
    assert raised.value.category=='role_request_limit'
    assert provider.request_count==2 and not list(tmp_path.rglob('evidence.md'))


def test_actual_a5_near_limit_rejection_returns_margin_but_accepts_complete_bounded_revision(tmp_path, monkeypatch):
    monkeypatch.setenv('LLM_API_KEY', 'fixture-key')
    provider = Provider(request_limit=None, max_retries=0)
    draft = 'Source S1. ' + 'x' * 8003  # The last a5 draft was 8014 characters.
    assert len(draft) == 8014
    final = 'Source S1. ' + 'y' * 7969 + ' Limitations remain.'
    assert 6400 < len(final) <= 8000
    calls = []

    def transport(payload):
        calls.append(payload)
        if len(calls) == 1:
            return envelope(draft)
        outputs = [json.loads(item['output']) for item in payload['input']
                   if item.get('type') == 'function_call_output']
        diagnostic = outputs[-1]
        assert diagnostic['accepted'] is False
        assert diagnostic['characters'] == 8014
        assert diagnostic['maximum_characters'] == 8000
        assert diagnostic['over_by_characters'] == 14
        assert diagnostic['recommended_target_characters'] == 6400
        assert diagnostic['reduction_to_target_characters'] == 1614
        assert not list(tmp_path.rglob('evidence.md'))
        return envelope(final)

    monkeypatch.setattr(provider, '_transport', transport)
    with provider.role_budget('researcher', max_requests=6, timeout_seconds=600):
        result = DeepAgentsWorker(provider, 'native', explicit_submission=True).run(
            'researcher', 'Write the complete bounded research document.', tmp_path/'workers',
            evidence='Source S1', required_artifacts=['evidence.md'], research_character_limit=8000)
    assert len(calls) == 2
    assert Path(result.workspace, 'evidence.md').read_text() == final


@pytest.mark.parametrize('use_current_cohort_budget', [False, True])
def test_cohort_budget_covers_three_disconnects_then_model_owned_submission(
        tmp_path, monkeypatch, use_current_cohort_budget):
    """Replay the a1 transport/prose sequence without accepting an unsaved draft."""
    import yaml
    from bioalgo.campaign_limits import campaign_limits

    config = yaml.safe_load((Path(__file__).resolve().parents[1] /
                            'configs/copykat_autonomous.yaml').read_text())
    budget = campaign_limits(config)['role_budgets']['researcher']
    if not use_current_cohort_budget:
        budget = {'max_requests': 4, 'timeout_seconds': 300}
    monkeypatch.setenv('LLM_API_KEY', 'fixture-key')
    monkeypatch.setattr('bioalgo.provider.time.sleep', lambda _: None)
    provider = Provider(tmp_path / 'requests.jsonl', request_limit=None,
                        max_retries=1, retry_stream_disconnects=True)
    allowance = TransportRecoveryAllowance()
    draft = 'Source S1 section 2: complete model-written hypothesis, with limitations.'
    calls = []

    def transport(payload):
        calls.append(payload)
        assert not list(tmp_path.rglob('evidence.md'))
        if len(calls) <= 3:
            return read_response_stream(io.BytesIO(), provider._transport_state.stats)
        if len(calls) == 4:
            return {'status': 'completed', 'output': [{'type': 'message', 'role': 'assistant',
                    'content': [{'type': 'output_text', 'text': draft}]}]}
        assert len(calls) == 5
        assert draft in json.dumps(payload['input'])
        assert {t['name'] for t in payload['tools']} == {'submit_evidence', 'read_rejected_research'}
        assert 'tool_choice' not in payload
        return envelope(draft)

    monkeypatch.setattr(provider, '_transport', transport)
    with provider.role_budget('researcher', **budget):
        def execute():
            return DeepAgentsWorker(provider, 'native', explicit_submission=True).run(
                'researcher', 'Submit evidence.md', tmp_path / 'workers', evidence='Source S1 section 2',
                required_artifacts=['evidence.md'], research_character_limit=1000,
                transport_recovery=allowance)
        if use_current_cohort_budget:
            result = execute()
            assert Path(result.workspace, 'evidence.md').read_text() == draft
            assert provider.request_count == 5 <= budget['max_requests']
        else:
            with pytest.raises(ProviderError) as raised:
                execute()
            assert raised.value.category == 'role_request_limit'
            assert provider.request_count == 4
            assert not list(tmp_path.rglob('evidence.md'))
    assert len(provider.summary()['unknown_completion']) == 3
    assert allowance.used == 1
    assert len(list((tmp_path / 'workers').glob('session_*'))) == 1


def test_disconnect_retries_without_executing_partial_tool(tmp_path, monkeypatch):
    monkeypatch.setenv('LLM_API_KEY', 'fixture-secret')
    monkeypatch.setattr('bioalgo.provider.time.sleep', lambda _: None)
    provider = Provider(tmp_path / 'ledger', request_limit=None, max_retries=2, retry_stream_disconnects=True)
    count = [0]
    def transport(payload):
        count[0] += 1
        if count[0] == 1:
            partial = {'type': 'response.output_item.done', 'item': envelope('DO NOT EXECUTE')['output'][0]}
            return read_response_stream(io.BytesIO(b'data: ' + json.dumps(partial).encode() + b'\n\n'), provider._transport_state.stats)
        assert not list((tmp_path / 'workers').rglob('evidence.md'))
        return envelope()
    monkeypatch.setattr(provider, '_transport', transport)
    result = DeepAgentsWorker(provider).run('researcher', 'Write evidence.md', tmp_path / 'workers',
        evidence='Source S1: inspected method, limited evidence.', required_artifacts=['evidence.md'])
    assert 'DO NOT EXECUTE' not in Path(result.workspace, 'evidence.md').read_text()
    assert provider.request_count == 2 and len(provider.summary()['unknown_completion']) == 1
    assert provider.records[1]['diagnostic']['transport_observation']['stream_failure_kind'] == 'connection_ended'


def test_unlimited_count_still_has_finite_disconnect_retries(tmp_path, monkeypatch):
    monkeypatch.setenv('LLM_API_KEY', 'fixture-key')
    monkeypatch.setattr('bioalgo.provider.time.sleep', lambda _: None)
    provider = Provider(tmp_path / 'ledger', request_limit=None, max_retries=2, retry_stream_disconnects=True)
    monkeypatch.setattr(provider, '_transport', lambda _: read_response_stream(io.BytesIO(), provider._transport_state.stats))
    with pytest.raises(ProviderError):
        provider.request('fixture')
    assert provider.request_count == 3
    assert Provider(provider.log_path, request_limit=None).request_count == 3
    assert Budget(max_model_requests=None).max_model_requests is None
    assert Budget(max_model_requests=0).max_model_requests == 0


def test_unlimited_can_exceed_old_limit_without_resetting_ledger(tmp_path, monkeypatch):
    monkeypatch.setenv('LLM_API_KEY', 'fixture-key')
    provider = Provider(tmp_path / 'ledger', request_limit=None, max_retries=0)
    monkeypatch.setattr(provider, '_transport', lambda _: envelope())
    for _ in range(25):
        provider.request('fixture')
    assert provider.request_count == 25 and provider.summary()['request_limit'] is None
    assert Provider(provider.log_path, request_limit=None).request_count == 25


@pytest.mark.parametrize('wire', [b'data: [DONE]\n\n', b'data: {bad}\n\n', b'data: {"type":"error"}\n\n'])
def test_other_stream_errors_are_not_disconnect_retries(monkeypatch, wire):
    monkeypatch.setenv('LLM_API_KEY', 'fixture-key')
    provider = Provider(request_limit=None, max_retries=2, retry_stream_disconnects=True)
    monkeypatch.setattr(provider, '_transport', lambda _: read_response_stream(io.BytesIO(wire), {}))
    with pytest.raises(ProviderError):
        provider.request('fixture')
    assert provider.request_count == 1


@pytest.mark.parametrize('content', ['', ' ', 'x' * 256001])
def test_invalid_research_artifacts_are_not_success(tmp_path, monkeypatch, content):
    monkeypatch.setenv('LLM_API_KEY', 'fixture-key')
    provider = Provider(request_limit=1, max_retries=0)
    monkeypatch.setattr(provider, '_transport', lambda _: envelope(content))
    with pytest.raises(ProviderError):
        DeepAgentsWorker(provider).run('researcher', 'Write evidence.md', tmp_path,
            evidence='Source S1', required_artifacts=['evidence.md'])
    assert not list(tmp_path.rglob('evidence.md'))
