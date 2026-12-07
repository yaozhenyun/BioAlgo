"""Same-graph recovery with real Provider accounting and fake transport only."""
import io
import json
from pathlib import Path

import pytest

from bioalgo import copykat_campaign as campaign
from bioalgo.provider import ProviderError
from bioalgo.response_stream import read_response_stream, StreamDisconnected
from bioalgo.workers import DeepAgentsWorker, TransportRecoveryAllowance, transient_transport_failure
from test_analysis_submission import provider_for, tool_response, bound_tools
from test_copykat_campaign_flow import framework


SOURCE = 'value = 1\n'
DRAFT = 'value = 2\n'
DESIGN = 'Model-written fixture design with no measured performance claims.'
INITIAL = {'candidate.py': SOURCE, 'experiment.json': '{"parent_id":"immutable-parent"}',
           'parent_feedback.json': '{"identity":"immutable-measurement"}'}


def provider(tmp_path, monkeypatch):
    result = provider_for(tmp_path, monkeypatch)
    result.max_retries = 1
    result.retry_stream_disconnects = True
    result.streaming = True
    monkeypatch.setattr('bioalgo.provider.time.sleep', lambda seconds: None)
    return result


def interrupted_partial_call():
    event = {'type': 'response.output_item.done', 'item': {'type': 'function_call',
             'name': 'write_file', 'call_id': 'NEVER_EXECUTE_PARTIAL',
             'arguments': json.dumps({'file_path': '/forbidden.txt', 'content': 'must not be written'})}}
    # Real SSE decoder must not emit tools without a completed envelope.
    read_response_stream(io.BytesIO(('data: '+json.dumps(event)+'\n\n').encode()), {})


def developer(p, backend, root, allowance, initial=None):
    return DeepAgentsWorker(p, backend, explicit_submission=True).run('developer', 'Edit then submit.', root/'workers',
        required_artifacts=['candidate.py', 'design.md'], initial_files=initial or INITIAL,
        transport_recovery=allowance)


@pytest.mark.parametrize('backend', ['native', 'json_action'])
def test_transport_recovery_preserves_draft_history_and_unknowns_without_tool_replay(tmp_path, monkeypatch, backend):
    p = provider(tmp_path, monkeypatch); calls = []; allowance = TransportRecoveryAllowance()
    def transport(payload):
        calls.append(payload)
        n = len(calls)
        if n == 1:
            return tool_response(backend, 'edit_file', {'file_path': '/candidate.py',
                'old_string': SOURCE.strip(), 'new_string': DRAFT.strip()}, 'edit-once')
        if n == 2:
            return tool_response(backend, 'write_file', {'file_path': '/design.md', 'content': DESIGN}, 'design-once')
        if n in (3, 4):
            interrupted_partial_call()
        assert n == 5
        assert payload['input'] == calls[2]['input'] == calls[3]['input']
        assert 'NEVER_EXECUTE_PARTIAL' not in json.dumps(payload['input'])
        work = next((tmp_path/'workers').glob('session_*'))
        assert (work/'candidate.py').read_text() == DRAFT and (work/'design.md').read_text() == DESIGN
        return tool_response(backend, 'submit_candidate', {}, 'submit')
    monkeypatch.setattr(p, '_transport', transport)
    with p.role_budget('developer', max_requests=9, timeout_seconds=120) as budget:
        result = developer(p, backend, tmp_path, allowance)
        assert budget.requests == 5 and allowance.role_budget_id == budget.id
    work = Path(result.workspace)
    assert len(list((tmp_path/'workers').glob('session_*'))) == 1
    assert allowance.used == 1 and result.audit['transport_recovery']['used'] == 1
    assert result.audit['requests_used'] == 5
    assert all((work/name).read_text() == value for name, value in INITIAL.items() if name != 'candidate.py')
    assert not (work/'forbidden.txt').exists()
    names = [name for entry in result.audit['effective_model_bindings'] for name in entry.get('returned_tools', [])]
    assert names.count('edit_file') == names.count('write_file') == 1
    unknown = [r['request_id'] for r in p.records if r['event']=='request_end' and r['completion']=='unknown']
    assert len(unknown) == 2 and p.summary()['unknown_completion'] == unknown


@pytest.mark.parametrize('backend', ['native', 'json_action'])
def test_second_failure_uses_no_fresh_per_step_recovery_allowance(tmp_path, monkeypatch, backend):
    p = provider(tmp_path, monkeypatch); calls = []; allowance = TransportRecoveryAllowance()
    def transport(payload):
        calls.append(payload)
        if len(calls) in (1, 4):
            return tool_response(backend, 'read_file', {'file_path': '/candidate.py'}, 'read-'+str(len(calls)))
        interrupted_partial_call()
    monkeypatch.setattr(p, '_transport', transport)
    with p.role_budget('developer', max_requests=10, timeout_seconds=120), pytest.raises(ProviderError) as error:
        developer(p, backend, tmp_path, allowance)
    assert error.value.category == 'protocol' and allowance.used == 1
    assert len(calls) == p.request_count == 6 and len(p.summary()['unknown_completion']) == 4
    work = next((tmp_path/'workers').glob('session_*'))
    audit = json.loads((work/'tool_audit.json').read_text())
    assert [r['resumed'] for entry in audit for r in entry.get('transport_recovery', [])] == [True, False]
    assert not (work/'worker_result.json').exists() and not (work/'forbidden.txt').exists()


@pytest.mark.parametrize('backend', ['native', 'json_action'])
@pytest.mark.parametrize('missing_design', [False, True])
def test_recovery_recomputes_final_request_schema_after_physical_retries(tmp_path, monkeypatch, backend, missing_design):
    p = provider(tmp_path, monkeypatch); calls = []
    def transport(payload):
        calls.append(payload)
        if len(calls) < 3:
            interrupted_partial_call()
        assert bound_tools(payload, backend) == {'submit_candidate'}
        assert '1 model request(s)' in payload['instructions']
        assert 'design_content' in payload['instructions']
        return tool_response(backend, 'submit_candidate', {'design_content': DESIGN} if missing_design else {}, 'last-call')
    monkeypatch.setattr(p, '_transport', transport)
    with p.role_budget('developer', max_requests=3, timeout_seconds=120):
        result = developer(p, backend, tmp_path, TransportRecoveryAllowance(),
                           INITIAL if missing_design else {**INITIAL, 'design.md': DESIGN})
    assert result.audit['requests_used'] == 3 and len(p.summary()['unknown_completion']) == 2
    assert (Path(result.workspace)/'design.md').read_text() == DESIGN
    assert (Path(result.workspace)/'candidate.py').read_text() == SOURCE


def test_request_cap_prevents_recovery_start(tmp_path, monkeypatch):
    p = provider(tmp_path, monkeypatch); allowance = TransportRecoveryAllowance()
    monkeypatch.setattr(p, '_transport', lambda _: interrupted_partial_call())
    with p.role_budget('developer', max_requests=2, timeout_seconds=120), pytest.raises(ProviderError):
        developer(p, 'native', tmp_path, allowance)
    assert p.request_count == 2 and allowance.used == 0
    assert len(p.summary()['unknown_completion']) == 2


def test_role_deadline_after_transport_error_is_not_recovered(tmp_path, monkeypatch):
    p = provider(tmp_path, monkeypatch); allowance = TransportRecoveryAllowance()
    def expire(payload):
        p._role_budget.started -= 121
        raise StreamDisconnected('fixture interrupted stream')
    monkeypatch.setattr(p, '_transport', expire)
    with pytest.raises(ProviderError) as error, p.role_budget('developer', max_requests=9, timeout_seconds=120):
        developer(p, 'native', tmp_path, allowance)
    assert error.value.category == 'role_deadline'
    assert p.request_count == 1 and allowance.used == 0


@pytest.mark.parametrize('category,phase,classes,status,expected', [
    ('network','transport',['URLError'],None,True),
    ('http_error','transport',['HTTPError'],503,True),
    ('protocol','transport',['StreamDisconnected','IncompleteRead'],None,True),
    ('protocol','transport',['StreamProtocolError'],None,False),
    ('parsing','transport',['JSONDecodeError'],None,False),
    ('model_output','parse',['JSONDecodeError'],None,False),
    ('network','parse',['URLError'],None,False),
    ('timeout','transport',['StreamGenerationTimeout'],None,False),
    ('role_deadline','transport',['TimeoutError'],None,False),
    ('role_request_limit','transport',[],None,False),
    ('authentication','transport',['HTTPError'],401,False),
    ('quota','transport',['HTTPError'],429,False),
    ('http_error','transport',['HTTPError'],500,False),
])
def test_transport_classifier_is_explicit_and_never_recovers_contracts(category, phase, classes, status, expected):
    error = ProviderError(category, 'fixture', diagnostic={'phase': phase, 'exception_classes': classes, 'http_status': status})
    assert transient_transport_failure(error) is expected


def test_allowance_cannot_move_between_role_budgets(tmp_path, monkeypatch):
    p=provider(tmp_path,monkeypatch); allowance=TransportRecoveryAllowance()
    with p.role_budget('developer',max_requests=4,timeout_seconds=120):
        allowance.bind(p,'developer')
    with p.role_budget('developer',max_requests=4,timeout_seconds=120), pytest.raises(ValueError,match='another role budget'):
        allowance.bind(p,'developer')


@pytest.mark.parametrize('backend', ['native', 'json_action'])
@pytest.mark.parametrize('repeat_timeout', [False, True])
def test_socket_stall_recovers_once_with_draft_and_same_budget(tmp_path, monkeypatch, backend, repeat_timeout):
    p = provider(tmp_path, monkeypatch)
    allowance = TransportRecoveryAllowance()
    calls = []

    def transport(payload):
        calls.append(payload)
        if len(calls) == 1:
            return tool_response(backend, 'edit_file', {'file_path': '/candidate.py',
                'old_string': SOURCE.strip(), 'new_string': DRAFT.strip()}, 'edit-once')
        if len(calls) == 2 or repeat_timeout:
            raise TimeoutError('fixture socket read stalled')
        assert len(calls) == 3
        assert calls[1]['input'] == payload['input']
        work = next((tmp_path/'workers').glob('session_*'))
        assert (work/'candidate.py').read_text() == DRAFT
        return tool_response(backend, 'submit_candidate', {'design_content': DESIGN}, 'submit')

    monkeypatch.setattr(p, '_transport', transport)
    with p.role_budget('developer', max_requests=9, timeout_seconds=120) as budget:
        if repeat_timeout:
            with pytest.raises(ProviderError) as error:
                developer(p, backend, tmp_path, allowance)
            assert error.value.category == 'timeout'
        else:
            result = developer(p, backend, tmp_path, allowance)
            assert result.audit['requests_used'] == 3
        assert budget.requests == 3
    assert allowance.used == 1
    assert len(list((tmp_path/'workers').glob('session_*'))) == 1
    assert len(p.summary()['unknown_completion']) == (2 if repeat_timeout else 1)


@pytest.mark.parametrize('kind,classes,expected', [
    ('socket_or_transport', ['TimeoutError'], True),
    ('generation_deadline', ['StreamGenerationTimeout'], False),
    ('socket_or_transport', ['StreamGenerationTimeout', 'TimeoutError'], False),
    ('role_deadline', ['TimeoutError'], False),
    (None, ['TimeoutError'], False),
])
def test_timeout_recovery_requires_explicit_socket_diagnostic(kind, classes, expected):
    exc = ProviderError('timeout', 'fixture', diagnostic={
        'phase': 'transport', 'exception_classes': classes,
        'transport_observation': {'timeout_kind': kind}})
    assert transient_transport_failure(exc) is expected


@pytest.mark.parametrize('category', ['protocol', 'network', 'timeout', 'parsing'])
def test_controller_never_opens_fresh_session_for_a_transport_failure(framework, monkeypatch, category):
    root,config,_,_=framework; config['max_rounds']=1
    original=campaign.DeepAgentsWorker.run; calls=[]
    def run(self,role,prompt,output,*args,**kwargs):
        if role=='developer':
            calls.append(kwargs['transport_recovery'])
            raise ProviderError(category,'fixture transport failed',diagnostic={
                'phase':'transport','exception_classes':['StreamDisconnected'] if category=='protocol' else []})
        return original(self,role,prompt,output,*args,**kwargs)
    monkeypatch.setattr(campaign.DeepAgentsWorker,'run',run)
    result=campaign.run_campaign(root,config,'transport-no-reset-'+category)
    assert result['status']=='blocked' and result['category']==category
    assert result['measured_candidate_count']==0 and len(calls)==1 and calls[0].limit==1
    folder=root/'runs'/('transport-no-reset-'+category)
    assert not (folder/'stages/round-001-develop-submission-1').exists()
