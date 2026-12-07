import json,sys
from pathlib import Path
import pytest
sys.path.insert(0,'/opt/bioalgo/cna_wgd_agent/tests')
from test_analysis_submission import tool_response
from bioalgo.workers import DeepAgentsWorker
from bioalgo.provider import Provider,ProviderError

MODE={'mode':'unrestricted','context_target_characters':120000,'context_hard_characters':None}
def provider(tmp_path,monkeypatch):
    monkeypatch.setenv('LLM_API_KEY','fixture-key')
    value=Provider(tmp_path/'requests.jsonl',max_retries=0,unrestricted=True,generation_timeout=None,
        max_output_tokens=None,max_input_characters=None,stream_wire_limit_bytes=None)
    value.engineering_limits=MODE
    return value

REPORT='Observed fixture measurements remain unqualified; this report does not certify performance.'
INITIAL={'candidate.py':'value = 1\n','design.md':'Frozen fixture source.'}

@pytest.mark.parametrize('backend',['native','json_action'])
@pytest.mark.parametrize('bad',[{'content':''},{'content':' \n\t'},{'content':None},{'content':42},{'content':REPORT,'extra':True}])
def test_invalid_analysis_arguments_correct_in_same_role_session(tmp_path,monkeypatch,backend,bad):
    p=provider(tmp_path,monkeypatch);calls=[]
    def transport(payload):
        calls.append(payload)
        assert not list((tmp_path/'workers').rglob('analysis.md'))
        if len(calls)==1:return tool_response(backend,'submit_analysis',bad,'invalid')
        assert len(calls)==2
        assert 'nonempty' in json.dumps(payload['input'])
        return tool_response(backend,'submit_analysis',{'content':REPORT},'valid')
    monkeypatch.setattr(p,'_transport',transport)
    with p.role_budget('performance_analyst',max_requests=None,timeout_seconds=None,unrestricted=True):
        result=DeepAgentsWorker(p,backend,explicit_submission=True).run('performance_analyst','Submit complete findings.',tmp_path/'workers',
            required_artifacts=['analysis.md'],initial_files=INITIAL)
    assert p.request_count==2 and len(list((tmp_path/'workers').iterdir()))==1
    assert result.audit['completion_basis']=='analysis_artifact_submission'
    work=Path(result.workspace)
    assert (work/'analysis.md').read_text()==REPORT
    assert all((work/name).read_text()==text for name,text in INITIAL.items())

@pytest.mark.parametrize('backend',['native','json_action'])
def test_unrestricted_analysis_accepts_complete_content_above_legacy_byte_quota(tmp_path,monkeypatch,backend):
    p=provider(tmp_path,monkeypatch);content='🧬'*64001
    assert len(content.encode())==256004
    monkeypatch.setattr(p,'_transport',lambda _:tool_response(backend,'submit_analysis',{'content':content},'valid-long-report'))
    with p.role_budget('performance_analyst',max_requests=None,timeout_seconds=None,unrestricted=True):
        result=DeepAgentsWorker(p,backend,explicit_submission=True).run('performance_analyst','Submit full report.',tmp_path/'workers',
            required_artifacts=['analysis.md'],initial_files=INITIAL)
    assert p.request_count==1
    assert (Path(result.workspace)/'analysis.md').read_text()==content
    assert result.artifacts[0]['bytes']==256004

from test_analysis_submission import provider_for

@pytest.mark.parametrize('backend',['native','json_action'])
def test_invalid_argument_correction_survives_read_reentry_with_original_history(tmp_path,monkeypatch,backend):
    p=provider(tmp_path,monkeypatch);calls=[];bad={'content':'REJECTED_REPORT_MARKER','extra':True}
    def transport(payload):
        calls.append(payload);step=len(calls)
        if step==1:return tool_response(backend,'submit_analysis',bad,'bad-report')
        assert 'REJECTED_REPORT_MARKER' in json.dumps(payload['input'])
        assert not list((tmp_path/'workers').rglob('analysis.md'))
        if step==2:return tool_response(backend,'read_file',{'file_path':'/candidate.py'},'read-evidence')
        assert step==3 and 'value = 1' in json.dumps(payload['input'])
        return tool_response(backend,'submit_analysis',{'content':REPORT},'good-report')
    monkeypatch.setattr(p,'_transport',transport)
    with p.role_budget('performance_analyst',max_requests=None,timeout_seconds=None,unrestricted=True):
        budget_id=p.role_budget_snapshot()['id']
        result=DeepAgentsWorker(p,backend,explicit_submission=True).run('performance_analyst','Inspect and submit.',tmp_path/'workers',
            required_artifacts=['analysis.md'],initial_files=INITIAL)
        assert p.role_budget_snapshot()['id']==budget_id
    records=[r for entry in result.audit['effective_model_bindings'] for r in entry.get('action_protocol_corrections',[])]
    assert len(records)==1 and records[0]['reason']=='invalid_content_arguments'
    assert records[0]['role_budget_id']==budget_id and not records[0]['executed'] and not records[0]['accepted_artifact']
    assert p.request_count==3 and (Path(result.workspace)/'analysis.md').read_text()==REPORT

@pytest.mark.parametrize('backend',['native','json_action'])
def test_repeated_bad_content_exhausts_original_scoped_budget_without_artifact(tmp_path,monkeypatch,backend):
    p=provider_for(tmp_path,monkeypatch);calls=[]
    def transport(payload):
        calls.append(payload);assert len(calls)<=2
        return tool_response(backend,'submit_analysis',{'content':' '},'invalid-'+str(len(calls)))
    monkeypatch.setattr(p,'_transport',transport)
    with p.role_budget('performance_analyst',max_requests=2,timeout_seconds=60):
        budget_id=p.role_budget_snapshot()['id']
        with pytest.raises(ProviderError) as caught:
            DeepAgentsWorker(p,backend,explicit_submission=True).run('performance_analyst','Submit.',tmp_path/'workers',
                required_artifacts=['analysis.md'],initial_files=INITIAL)
        assert p.role_budget_snapshot()['id']==budget_id
    assert caught.value.category=='role_request_limit'
    assert p.request_count==len(calls)==2
    assert not list((tmp_path/'workers').rglob('analysis.md'))
    assert not list((tmp_path/'workers').rglob('worker_result.json'))

@pytest.mark.parametrize('backend',['native','json_action'])
def test_bounded_content_byte_limit_still_rejects_then_allows_correction(tmp_path,monkeypatch,backend):
    p=provider_for(tmp_path,monkeypatch);p.max_input_characters=2000000
    calls=[];oversize='x'*256001
    def transport(payload):
        calls.append(payload);assert not list((tmp_path/'workers').rglob('analysis.md'))
        if len(calls)==1:return tool_response(backend,'submit_analysis',{'content':oversize},'oversize')
        assert len(calls)==2 and 'at most 256000' in json.dumps(payload['input'])
        return tool_response(backend,'submit_analysis',{'content':REPORT},'within-limit')
    monkeypatch.setattr(p,'_transport',transport)
    with p.role_budget('performance_analyst',max_requests=3,timeout_seconds=60):
        result=DeepAgentsWorker(p,backend,explicit_submission=True).run('performance_analyst','Submit.',tmp_path/'workers',
            required_artifacts=['analysis.md'],initial_files=INITIAL)
    assert p.request_count==2 and (Path(result.workspace)/'analysis.md').read_text()==REPORT

def test_report_storage_failure_after_correction_propagates(tmp_path,monkeypatch):
    p=provider(tmp_path,monkeypatch);calls=[];original=Path.open
    def denied(path,mode='r',*args,**kwargs):
        if path.name=='analysis.md' and mode=='x':raise PermissionError('report storage failure')
        return original(path,mode,*args,**kwargs)
    monkeypatch.setattr(Path,'open',denied)
    def transport(payload):
        calls.append(payload);assert len(calls)<=2
        return tool_response('native','submit_analysis',{'content':'' if len(calls)==1 else REPORT},'call-'+str(len(calls)))
    monkeypatch.setattr(p,'_transport',transport)
    with p.role_budget('performance_analyst',max_requests=None,timeout_seconds=None,unrestricted=True),pytest.raises(PermissionError,match='report storage failure'):
        DeepAgentsWorker(p,'native',explicit_submission=True).run('performance_analyst','Submit.',tmp_path/'workers',
            required_artifacts=['analysis.md'],initial_files=INITIAL)
    assert p.request_count==2 and not list((tmp_path/'workers').rglob('analysis.md'))
