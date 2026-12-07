"""Completed malformed research submissions remain correctable in one role."""
import json,sys
from pathlib import Path
import pytest
sys.path.insert(0,'/opt/bioalgo/cna_wgd_agent/tests')
sys.path.insert(0,'/opt/bioalgo/runtime/releases/cna-wgd-hardening-20261110-r12/tests')
from test_reader_argument_recovery import provider
from test_analysis_submission import tool_response
from bioalgo.workers import DeepAgentsWorker
REPORT='Frozen source S1 describes the method; S2 supplies counterevidence. No algorithm was executed; uncertainty remains.'
BAD=[{}, {'content':''},{'content':' \n\t '},{'content':None},{'content':42},{'content':REPORT,'extra':'REJECTED_ARGUMENT_MARKER'}]
@pytest.mark.parametrize('backend',['native','json_action'])
@pytest.mark.parametrize('character_limit',[None,1000])
@pytest.mark.parametrize('bad',BAD,ids=['missing','empty','whitespace','null','number','extra'])
def test_research_invalid_arguments_correct_in_same_session(tmp_path,monkeypatch,backend,bad,character_limit):
    p=provider(tmp_path,monkeypatch);calls=[]
    def transport(payload):
        calls.append(payload)
        assert not list((tmp_path/'workers').rglob('evidence.md'))
        if len(calls)==1:return tool_response(backend,'submit_evidence',bad,'invalid')
        assert len(calls)==2
        if 'extra' in bad:
            assert 'REJECTED_ARGUMENT_MARKER' in json.dumps(payload['input'])
        return tool_response(backend,'submit_evidence',{'content':REPORT},'valid')
    monkeypatch.setattr(p,'_transport',transport)
    with p.role_budget('researcher',max_requests=None,timeout_seconds=None,unrestricted=True):
        budget=p.role_budget_snapshot()['id']
        result=DeepAgentsWorker(p,backend,explicit_submission=True).run('researcher','Synthesize frozen evidence.',tmp_path/'workers',
            required_artifacts=['evidence.md'],evidence={'S1':'Reported method','S2':'Uncertain comparison'},research_character_limit=character_limit)
        assert p.role_budget_snapshot()['id']==budget
    assert p.request_count==2 and (Path(result.workspace)/'evidence.md').read_text()==REPORT
    assert len(list((tmp_path/'workers').glob('session_*')))==1

@pytest.mark.parametrize('character_limit',[None,1000])
def test_research_multiple_submissions_are_unexecuted_and_corrected(tmp_path,monkeypatch,character_limit):
    p=provider(tmp_path,monkeypatch);calls=[]
    def transport(payload):
        calls.append(payload)
        assert not list((tmp_path/'workers').rglob('evidence.md'))
        if len(calls)==1:
            first=tool_response('native','submit_evidence',{'content':'FIRST_UNSUBMITTED_DRAFT'},'first')
            second=tool_response('native','submit_evidence',{'content':'SECOND_UNSUBMITTED_DRAFT'},'second')
            first['output']+=second['output'];return first
        assert len(calls)==2
        assert all(marker in json.dumps(payload['input']) for marker in ['FIRST_UNSUBMITTED_DRAFT','SECOND_UNSUBMITTED_DRAFT'])
        return tool_response('native','submit_evidence',{'content':REPORT},'single')
    monkeypatch.setattr(p,'_transport',transport)
    with p.role_budget('researcher',max_requests=None,timeout_seconds=None,unrestricted=True):
        result=DeepAgentsWorker(p,'native',explicit_submission=True).run('researcher','Submit a single complete report.',tmp_path/'workers',
            required_artifacts=['evidence.md'],evidence={'S1':'Frozen input'},research_character_limit=character_limit)
    assert p.request_count==2 and (Path(result.workspace)/'evidence.md').read_text()==REPORT


from test_analysis_submission import provider_for,text_response
from bioalgo.provider import ProviderError
from bioalgo import research_submission
import errno
def unicode_response(backend,content):
    arguments={'content':content}
    if backend=='json_action':
        return text_response(json.dumps({'tool':'submit_evidence','arguments':arguments},ensure_ascii=False))
    out=tool_response(backend,'submit_evidence',arguments,'unicode')
    out['output'][0]['arguments']=json.dumps(arguments,ensure_ascii=False)
    return out
def run_report(p,backend,tmp_path):
    return DeepAgentsWorker(p,backend,explicit_submission=True).run('researcher','Synthesize all supplied evidence.',tmp_path/'workers',
        required_artifacts=['evidence.md'],evidence={'S1':'Frozen evidence','S2':'Frozen uncertainty'})

@pytest.mark.parametrize('backend',['native','json_action'])
def test_research_repeated_argument_errors_exhaust_original_role_budget(tmp_path,monkeypatch,backend):
    p=provider_for(tmp_path,monkeypatch)
    monkeypatch.setattr(p,'_transport',lambda _:tool_response(backend,'submit_evidence',{'content':''},'empty'))
    with p.role_budget('researcher',max_requests=4,timeout_seconds=60):
        budget=p.role_budget_snapshot()['id']
        with pytest.raises(ProviderError) as caught:run_report(p,backend,tmp_path)
        assert caught.value.category=='role_request_limit' and p.request_count==4
        assert p.role_budget_snapshot()['id']==budget
    assert not list((tmp_path/'workers').rglob('evidence.md'))

@pytest.mark.parametrize('backend',['native','json_action'])
@pytest.mark.parametrize('unlimited',[False,True])
def test_research_byte_guard_matches_declared_engineering_mode(tmp_path,monkeypatch,backend,unlimited):
    p=provider(tmp_path,monkeypatch) if unlimited else provider_for(tmp_path,monkeypatch)
    content='🧬'*64001;assert len(content.encode())==256004;calls=[]
    def transport(payload):
        calls.append(payload)
        if len(calls)==1:return unicode_response(backend,content)
        assert not unlimited and len(calls)==2
        assert not list((tmp_path/'workers').rglob('evidence.md'))
        return tool_response(backend,'submit_evidence',{'content':REPORT},'valid')
    monkeypatch.setattr(p,'_transport',transport)
    with p.role_budget('researcher',max_requests=None if unlimited else 3,
                       timeout_seconds=None if unlimited else 60,unrestricted=unlimited):
        budget=p.role_budget_snapshot()['id'];result=run_report(p,backend,tmp_path)
        assert p.role_budget_snapshot()['id']==budget
    assert p.request_count==(1 if unlimited else 2)
    assert (Path(result.workspace)/'evidence.md').read_text()==(content if unlimited else REPORT)

@pytest.mark.parametrize('backend',['native','json_action'])
def test_unscoped_legacy_research_failure_behavior_is_preserved(tmp_path,monkeypatch,backend):
    p=provider_for(tmp_path,monkeypatch)
    monkeypatch.setattr(p,'_transport',lambda _:tool_response(backend,'submit_evidence',{'content':''},'empty'))
    with pytest.raises(ProviderError,match='nonempty'):run_report(p,backend,tmp_path)
    assert p.request_count==1 and not list((tmp_path/'workers').rglob('evidence.md'))

@pytest.mark.parametrize('backend',['native','json_action'])
@pytest.mark.parametrize('number',[errno.EACCES,errno.ENOSPC])
def test_research_publication_failures_still_propagate(tmp_path,monkeypatch,backend,number):
    p=provider(tmp_path,monkeypatch);error=OSError(number,'fixture publication failure')
    monkeypatch.setattr(p,'_transport',lambda _:tool_response(backend,'submit_evidence',{'content':REPORT},'valid'))
    def fail(directory,content):
        assert content==REPORT
        raise error
    monkeypatch.setattr(research_submission,'_publish_research_evidence',fail)
    with p.role_budget('researcher',max_requests=None,timeout_seconds=None,unrestricted=True):
        with pytest.raises(OSError) as caught:run_report(p,backend,tmp_path)
    assert caught.value is error and p.request_count==1
    assert not list((tmp_path/'workers').rglob('evidence.md'))

@pytest.mark.parametrize('backend',['native','json_action'])
def test_research_recovery_schema_and_audit_match_actual_rejection(tmp_path,monkeypatch,backend):
    p=provider(tmp_path,monkeypatch);calls=[]
    def transport(payload):
        calls.append(payload)
        if backend=='native':
            schemas=[t.get('function',t) for t in payload['tools']]
        else:
            schemas=[t.get('function',t) for t in json.JSONDecoder().raw_decode(payload['instructions'].split('Available tools:'+chr(10),1)[1].lstrip())[0]]
        schema=next(t for t in schemas if t['name']=='submit_evidence')['parameters']
        assert schema['additionalProperties'] is False
        if len(calls)==1:return tool_response(backend,'submit_evidence',{'content':REPORT,'extra':'UNEXECUTED_MARKER'},'bad')
        assert len(calls)==2 and 'UNEXECUTED_MARKER' in json.dumps(payload['input'])
        return tool_response(backend,'submit_evidence',{'content':REPORT},'valid')
    monkeypatch.setattr(p,'_transport',transport)
    with p.role_budget('researcher',max_requests=None,timeout_seconds=None,unrestricted=True):
        budget=p.role_budget_snapshot()['id'];result=run_report(p,backend,tmp_path)
    corrections=[c for entry in result.audit['effective_model_bindings'] for c in entry.get('action_protocol_corrections',[])]
    assert len(corrections)==1
    assert corrections[0]['reason']=='research_invalid_content_arguments'
    assert corrections[0]['executed'] is False and corrections[0]['accepted_artifact'] is False
    assert corrections[0]['role_budget_id']==budget
    assert p.request_count==2
