"""Planner correction must retain its frozen contract and original role budget."""
import json,sys
from copy import deepcopy
from pathlib import Path
import pytest
sys.path.insert(0,'/opt/bioalgo/cna_wgd_agent/tests')
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_reader_argument_recovery import provider
from test_analysis_submission import tool_response,text_response,provider_for
from test_planner_submission import plan
from bioalgo.live import planner_prompt
from bioalgo.workers import DeepAgentsWorker
from bioalgo.planning import validate_plan_document

def bad_plan(kind):
    doc=plan()
    if kind=='missing':return {}
    if kind=='null':doc['tasks']=None
    if kind=='empty':doc['tasks']=[]
    if kind=='role':doc['tasks'][0]['executor_role']='developer'
    if kind=='extra':doc['extra']='UNEXECUTED_PLAN_MARKER'
    return doc

def run_planner(p,backend,tmp_path):
    return DeepAgentsWorker(p,backend,explicit_submission=True).run('planner',planner_prompt(),tmp_path/'workers',
        required_artifacts=['plan.json'],evidence={'scope':'Frozen fixture evidence only'})

@pytest.mark.parametrize('backend',['native','json_action'])
@pytest.mark.parametrize('kind',['missing','null','empty','role','extra'])
def test_planner_corrects_invalid_arguments_in_actual_graph(tmp_path,monkeypatch,backend,kind):
    p=provider(tmp_path,monkeypatch);calls=[]
    def transport(payload):
        calls.append(payload)
        assert not list((tmp_path/'workers').rglob('plan.json'))
        return tool_response(backend,'submit_plan',bad_plan(kind) if len(calls)==1 else plan(),'plan-'+str(len(calls)))
    monkeypatch.setattr(p,'_transport',transport)
    with p.role_budget('planner',max_requests=None,timeout_seconds=None,unrestricted=True):
        result=run_planner(p,backend,tmp_path)
    saved=json.loads((Path(result.workspace)/'plan.json').read_text())
    assert saved==plan() and p.request_count==2
    validate_plan_document(saved)

@pytest.mark.parametrize('backend',['native','json_action'])
def test_completed_planner_prose_is_not_accepted_and_can_be_corrected(tmp_path,monkeypatch,backend):
    p=provider(tmp_path,monkeypatch);calls=[]
    def transport(payload):
        calls.append(payload)
        assert not list((tmp_path/'workers').rglob('plan.json'))
        if len(calls)==1:return text_response(json.dumps({'final':'UNSUBMITTED_PLAN_PROSE'}) if backend=='json_action' else 'UNSUBMITTED_PLAN_PROSE')
        assert len(calls)==2
        assert 'UNSUBMITTED_PLAN_PROSE' in json.dumps(payload['input'])
        return tool_response(backend,'submit_plan',plan(),'valid')
    monkeypatch.setattr(p,'_transport',transport)
    with p.role_budget('planner',max_requests=None,timeout_seconds=None,unrestricted=True):
        result=run_planner(p,backend,tmp_path)
    assert p.request_count==2 and json.loads((Path(result.workspace)/'plan.json').read_text())==plan()

def test_multiple_planner_calls_are_unexecuted_then_corrected(tmp_path,monkeypatch):
    p=provider(tmp_path,monkeypatch);calls=[]
    def transport(payload):
        calls.append(payload)
        assert not list((tmp_path/'workers').rglob('plan.json'))
        if len(calls)==1:
            a=tool_response('native','submit_plan',plan(),'first')
            a['output']+=tool_response('native','submit_plan',plan(),'second')['output']
            return a
        assert len(calls)==2
        assert all(identity in json.dumps(payload['input']) for identity in ['first','second'])
        return tool_response('native','submit_plan',plan(),'single')
    monkeypatch.setattr(p,'_transport',transport)
    with p.role_budget('planner',max_requests=None,timeout_seconds=None,unrestricted=True):
        result=run_planner(p,'native',tmp_path)
    assert p.request_count==2 and json.loads((Path(result.workspace)/'plan.json').read_text())==plan()

@pytest.mark.parametrize('backend',['native','json_action'])
def test_scoped_planner_can_correct_within_its_actual_budget(tmp_path,monkeypatch,backend):
    p=provider_for(tmp_path,monkeypatch);calls=[]
    def transport(payload):
        calls.append(payload)
        assert not list((tmp_path/'workers').rglob('plan.json'))
        return tool_response(backend,'submit_plan',bad_plan('role') if len(calls)<4 else plan(),'plan-'+str(len(calls)))
    monkeypatch.setattr(p,'_transport',transport)
    with p.role_budget('planner',max_requests=5,timeout_seconds=60):
        budget=p.role_budget_snapshot()['id'];result=run_planner(p,backend,tmp_path)
        assert p.role_budget_snapshot()['id']==budget
    assert p.request_count==4 and json.loads((Path(result.workspace)/'plan.json').read_text())==plan()


from bioalgo.provider import ProviderError
import errno

@pytest.mark.parametrize('backend',['native','json_action'])
@pytest.mark.parametrize('kind',['contract','prose'])
def test_planner_continued_rejection_uses_original_budget_without_artifact(tmp_path,monkeypatch,backend,kind):
    p=provider_for(tmp_path,monkeypatch)
    def transport(payload):
        if kind=='contract':return tool_response(backend,'submit_plan',bad_plan('role'),'invalid')
        return text_response(json.dumps({'final':'REJECTED_PROSE'}) if backend=='json_action' else 'REJECTED_PROSE')
    monkeypatch.setattr(p,'_transport',transport)
    with p.role_budget('planner',max_requests=5,timeout_seconds=60):
        budget=p.role_budget_snapshot()['id']
        with pytest.raises(ProviderError) as caught:run_planner(p,backend,tmp_path)
        assert caught.value.category=='role_request_limit' and p.request_count==5
        assert p.role_budget_snapshot()['id']==budget
    assert not list((tmp_path/'workers').rglob('plan.json'))

@pytest.mark.parametrize('backend',['native','json_action'])
@pytest.mark.parametrize('explicit',[False,True])
def test_unscoped_planner_retains_legacy_contract_correction_limit(tmp_path,monkeypatch,backend,explicit):
    p=provider_for(tmp_path,monkeypatch)
    monkeypatch.setattr(p,'_transport',lambda _:tool_response(backend,'submit_plan',bad_plan('role'),'invalid'))
    with pytest.raises(ProviderError,match='after two corrections'):
        DeepAgentsWorker(p,backend,explicit_submission=explicit).run('planner',planner_prompt(),tmp_path/'workers',
            required_artifacts=['plan.json'])
    assert p.request_count==3 and not list((tmp_path/'workers').rglob('plan.json'))

@pytest.mark.parametrize('backend',['native','json_action'])
@pytest.mark.parametrize('number',[errno.EACCES,errno.ENOSPC])
def test_planner_actual_publication_fault_propagates(tmp_path,monkeypatch,backend,number):
    p=provider(tmp_path,monkeypatch);error=OSError(number,'fixture plan publication failure')
    monkeypatch.setattr(p,'_transport',lambda _:tool_response(backend,'submit_plan',plan(),'valid'))
    original=Path.open
    def open_file(path,*args,**kwargs):
        if path.name=='plan.json':raise error
        return original(path,*args,**kwargs)
    monkeypatch.setattr(Path,'open',open_file)
    with p.role_budget('planner',max_requests=None,timeout_seconds=None,unrestricted=True):
        with pytest.raises(OSError) as caught:run_planner(p,backend,tmp_path)
    assert caught.value is error and p.request_count==1
    assert not list((tmp_path/'workers').rglob('plan.json'))

@pytest.mark.parametrize('backend',['native','json_action'])
def test_planner_protocol_correction_records_unexecuted_original_response(tmp_path,monkeypatch,backend):
    p=provider(tmp_path,monkeypatch);calls=[]
    def transport(payload):
        calls.append(payload)
        if len(calls)==1:return text_response(json.dumps({'final':'PLAN_REJECTED_MARKER'}) if backend=='json_action' else 'PLAN_REJECTED_MARKER')
        assert len(calls)==2 and 'PLAN_REJECTED_MARKER' in json.dumps(payload['input'])
        return tool_response(backend,'submit_plan',plan(),'corrected')
    monkeypatch.setattr(p,'_transport',transport)
    with p.role_budget('planner',max_requests=None,timeout_seconds=None,unrestricted=True):
        budget=p.role_budget_snapshot()['id'];result=run_planner(p,backend,tmp_path)
    records=[c for entry in result.audit['effective_model_bindings'] for c in entry.get('action_protocol_corrections',[])]
    assert len(records)==1 and records[0]['reason']=='planner_missing_single_submission'
    assert records[0]['executed'] is False and records[0]['accepted_artifact'] is False
    assert records[0]['role_budget_id']==budget and p.request_count==2
    assert json.loads((Path(result.workspace)/'plan.json').read_text())==plan()
