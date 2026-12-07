"""Actual graph regressions for correctable model actions, with fake transport only."""
import json
from pathlib import Path
import pytest
import sys
sys.path.insert(0, '/opt/bioalgo/cna_wgd_agent/tests')
from bioalgo.workers import DeepAgentsWorker
from bioalgo.provider import ProviderError
from test_analysis_submission import tool_response, text_response, bound_tools
from test_unrestricted_engineering import provider
from test_denovo_campaign import design

@pytest.mark.parametrize('backend',['native','json_action'])
@pytest.mark.parametrize('mistake',['unknown_tool','prose','invalid_path','schema_type','mixed_submit'])
def test_developer_corrects_action_without_losing_workspace(tmp_path,monkeypatch,backend,mistake):
    p=provider(tmp_path,monkeypatch);calls=[]
    def transport(payload):
        calls.append(payload);n=len(calls)
        if n==1:
            return tool_response(backend,'edit_file',{'file_path':'/candidate.py','old_string':'value = 1','new_string':'value = 2'},'edit-once')
        if n==2:
            if mistake=='unknown_tool':
                return tool_response(backend,'invented_tool',{'content':'NEVER_WRITE'},'rejected')
            if mistake=='prose':
                return text_response(json.dumps({'final':'The draft is ready.'}) if backend=='json_action' else 'The draft is ready.')
            if mistake=='invalid_path':
                return tool_response(backend,'read_file',{'file_path':'/../private.txt'},'rejected')
            if mistake=='schema_type':
                return tool_response(backend,'read_json',{'path':'/facts.json','cursor':{'bad':1}},'rejected')
            if backend=='json_action':
                return text_response(json.dumps({'tool':'submit_candidate','arguments':{}}) +
                                     json.dumps({'tool':'write_file','arguments':{'file_path':'/forbidden.txt','content':'NEVER_WRITE'}}))
            result=tool_response(backend,'submit_candidate',{},'rejected')
            result['output']+=tool_response(backend,'write_file',{'file_path':'/forbidden.txt','content':'NEVER_WRITE'},'rejected-write')['output']
            return result
        assert n==3
        work=next((tmp_path/'workers').glob('session_*'))
        assert (work/'candidate.py').read_text()=='value = 2\n'
        assert not (work/'forbidden.txt').exists()
        history=json.dumps(payload['input'])
        assert 'error' in history.lower() or 'not executed' in history.lower()
        return tool_response(backend,'submit_candidate',{},'submit')
    monkeypatch.setattr(p,'_transport',transport)
    with p.role_budget('developer',max_requests=None,timeout_seconds=None,unrestricted=True):
        result=DeepAgentsWorker(p,backend,explicit_submission=True).run('developer','Edit and submit.',tmp_path/'workers',
            required_artifacts=['candidate.py','design.md'],
            initial_files={'candidate.py':'value = 1\n','design.md':'Offline fixture.','facts.json':'{"fact":1}'})
    assert result.audit['completion_basis']=='validated_candidate_submission'
    assert p.request_count==3
    assert len(list((tmp_path/'workers').glob('session_*')))==1
    assert (Path(result.workspace)/'facts.json').read_text()=='{"fact":1}'

@pytest.mark.parametrize('backend',['native','json_action'])
@pytest.mark.parametrize('unknown',['invented_tool','write_file'])
def test_idea_role_corrects_unknown_action_then_reads_and_submits(tmp_path,monkeypatch,backend,unknown):
    p=provider(tmp_path,monkeypatch);calls=[];doc=design()
    def transport(payload):
        calls.append(payload);n=len(calls)
        if n==1:return tool_response(backend,unknown,{'file_path':'/task_contract.md','content':'MUTATED'},'bad')
        if n==2:
            assert 'not executed' in json.dumps(payload['input'])
            if backend=='native':
                assert any(x.get('type')=='function_call_output' and x.get('call_id')=='bad' for x in payload['input'])
            return tool_response(backend,'read_file',{'file_path':'/task_contract.md'},'read')
        assert n==3 and 'FROZEN_CONTRACT' in json.dumps(payload['input'])
        return tool_response(backend,'submit_ideas',{'document':doc} if backend=='json_action' else {'content':json.dumps(doc)},'submit')
    monkeypatch.setattr(p,'_transport',transport)
    with p.role_budget('idea_generator',max_requests=None,timeout_seconds=None,unrestricted=True):
        result=DeepAgentsWorker(p,backend,explicit_submission=True).run('idea_generator','Read and propose.',tmp_path/'workers',
            initial_files={'task_contract.md':'FROZEN_CONTRACT'},required_artifacts=['design-proposal.json'])
    work=Path(result.workspace)
    assert (work/'task_contract.md').read_text()=='FROZEN_CONTRACT'
    assert json.loads((work/'design-proposal.json').read_text())==doc
    assert p.request_count==3

@pytest.mark.parametrize('backend',['native','json_action'])
def test_repeated_unknown_action_history_survives_a_later_tool_turn(tmp_path,monkeypatch,backend):
    p=provider(tmp_path,monkeypatch);calls=[]
    def transport(payload):
        calls.append(payload);n=len(calls)
        if n<=4:
            return tool_response(backend,'invented_tool',{'marker':'REJECTED_'+str(n)},'bad-'+str(n))
        assert all('REJECTED_'+str(i) in json.dumps(payload['input']) for i in range(1,5))
        if n==5:return tool_response(backend,'read_file',{'file_path':'/candidate.py'},'read')
        assert n==6
        return tool_response(backend,'submit_candidate',{},'submit')
    monkeypatch.setattr(p,'_transport',transport)
    with p.role_budget('developer',max_requests=None,timeout_seconds=None,unrestricted=True):
        result=DeepAgentsWorker(p,backend,explicit_submission=True).run('developer','Submit.',tmp_path/'workers',
            required_artifacts=['candidate.py','design.md'],initial_files={'candidate.py':'x = 1\n','design.md':'Offline fixture'})
    corrections=[c for entry in result.audit['effective_model_bindings'] for c in entry.get('action_protocol_corrections',[])]
    assert len(corrections)==4 and all(c['executed'] is False for c in corrections)
    assert len({c['role_budget_id'] for c in corrections})==1
    assert p.request_count==6
    assert not p.summary()['unknown_completion']

@pytest.mark.parametrize('backend',['native','json_action'])
def test_correction_does_not_catch_infrastructure_or_integrity_errors(tmp_path,monkeypatch,backend):
    p=provider(tmp_path,monkeypatch)
    def transport(payload):raise ProviderError('context_integrity','fixture corrupt source binding')
    monkeypatch.setattr(p,'_transport',transport)
    with pytest.raises(ProviderError) as error:
        with p.role_budget('developer',max_requests=None,timeout_seconds=None,unrestricted=True):
            DeepAgentsWorker(p,backend,explicit_submission=True).run('developer','Submit.',tmp_path/'workers',
                required_artifacts=['candidate.py','design.md'],initial_files={'candidate.py':'x = 1\n','design.md':'Offline fixture'})
    assert error.value.category=='context_integrity'
    assert p.request_count==1
    assert not list((tmp_path/'workers').rglob('worker_result.json'))
