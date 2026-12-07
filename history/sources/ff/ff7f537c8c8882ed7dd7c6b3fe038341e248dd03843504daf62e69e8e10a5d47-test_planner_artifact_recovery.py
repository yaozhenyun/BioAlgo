"""Actual graph checks for planner artifact encoding and byte boundary."""
import json,sys
from pathlib import Path
import pytest
sys.path.insert(0,'/opt/bioalgo/cna_wgd_agent/tests')
from test_planner_submission import plan
from test_analysis_submission import tool_response
from bioalgo.provider import Provider,ProviderError
from bioalgo.workers import DeepAgentsWorker
from bioalgo.live import planner_prompt

def provider(tmp_path,monkeypatch,unrestricted):
    monkeypatch.setenv('LLM_API_KEY','fixture-key')
    p=Provider(tmp_path/'requests.jsonl',max_retries=0,max_input_characters=1000000,unrestricted=unrestricted)
    if unrestricted:p.engineering_limits={'mode':'unrestricted','context_target_characters':120000,'context_hard_characters':None}
    return p

def run(p,backend,tmp_path):
    return DeepAgentsWorker(p,backend,explicit_submission=True).run('planner',planner_prompt(),tmp_path/'workers',required_artifacts=['plan.json'])

def proposal(kind):
    document=plan()
    document['tasks'][0]['question']=('ENCODING_MARKER_'+chr(0xd800) if kind=='surrogate' else '\u4e2d'*100000)
    return document

@pytest.mark.parametrize('backend',['native','json_action'])
@pytest.mark.parametrize('unrestricted',[False,True])
@pytest.mark.parametrize('kind',['surrogate','large'])
def test_planner_artifact_boundary_actual_graph(tmp_path,monkeypatch,backend,unrestricted,kind):
    p=provider(tmp_path,monkeypatch,unrestricted);calls=[];document=proposal(kind)
    correct=kind=='surrogate' or not unrestricted
    def transport(payload):
        calls.append(payload)
        assert not list((tmp_path/'workers').rglob('plan.json'))
        assert len(calls)<=2
        if len(calls)==2:
            assert correct
            if backend=='native':assert 'invalid-plan' in json.dumps(payload)
            elif kind=='surrogate':assert 'ENCODING_MARKER_' in json.dumps(payload)
            else:assert '\\u4e2d' in json.dumps(payload)
        return tool_response(backend,'submit_plan',document if len(calls)==1 else plan(),'invalid-plan' if len(calls)==1 else 'valid-plan')
    monkeypatch.setattr(p,'_transport',transport)
    with p.role_budget('planner',max_requests=None if unrestricted else 3,timeout_seconds=None if unrestricted else 60,unrestricted=unrestricted):
        budget=p.role_budget_snapshot()['id']
        result=run(p,backend,tmp_path)
        assert p.role_budget_snapshot()['id']==budget
    saved=json.loads((Path(result.workspace)/'plan.json').read_text())
    assert saved==(plan() if correct else document)
    assert p.request_count==(2 if correct else 1)


from test_analysis_submission import text_response

@pytest.mark.parametrize('unrestricted',[False,True])
@pytest.mark.parametrize('raw',[
    '{"tool":"submit_plan","arguments":',
    '{"tool":"submit_plan","tool":"submit_plan","arguments":{}}',
    '{"tool":"submit_plan","arguments":{"tasks":NaN}}',
    '{"tool":"submit_plan","arguments":[]}',
    '{"unexpected":"MALFORMED_PLANNER_MARKER"}',
    '[{"tool":"submit_plan","arguments":{}}]',
],ids=['truncated','duplicate','nonfinite','wrong-args','wrong-envelope','array'])
def test_planner_strict_json_decode_corrects_full_rejected_response(tmp_path,monkeypatch,unrestricted,raw):
    p=provider(tmp_path,monkeypatch,unrestricted);calls=[]
    def transport(payload):
        calls.append(payload)
        if len(calls)==1:return text_response(raw)
        assert len(calls)==2
        assert any(x.get('role')=='assistant' and x.get('content')==raw for x in payload['input'])
        return tool_response('json_action','submit_plan',plan(),'accepted')
    monkeypatch.setattr(p,'_transport',transport)
    with p.role_budget('planner',max_requests=None if unrestricted else 3,timeout_seconds=None if unrestricted else 60,unrestricted=unrestricted):
        budget=p.role_budget_snapshot()['id'];result=run(p,'json_action',tmp_path)
        assert p.role_budget_snapshot()['id']==budget
    assert json.loads((Path(result.workspace)/'plan.json').read_text())==plan()
    assert p.request_count==2

@pytest.mark.parametrize('backend',['native','json_action'])
@pytest.mark.parametrize('size',[256000,256001])
def test_planner_exact_serialized_utf8_byte_boundary(tmp_path,monkeypatch,backend,size):
    p=provider(tmp_path,monkeypatch,False);document=plan();document['tasks'][0]['question']=''
    base=len(json.dumps(document,ensure_ascii=False,indent=2).encode('utf-8'))
    document['tasks'][0]['question']='x'*(size-base)
    assert len(json.dumps(document,ensure_ascii=False,indent=2).encode('utf-8'))==size
    calls=[]
    def transport(payload):
        calls.append(payload);assert len(calls)<=2
        return tool_response(backend,'submit_plan',document if len(calls)==1 else plan(),'boundary')
    monkeypatch.setattr(p,'_transport',transport)
    with p.role_budget('planner',max_requests=3,timeout_seconds=60):result=run(p,backend,tmp_path)
    expected=document if size==256000 else plan()
    assert json.loads((Path(result.workspace)/'plan.json').read_text())==expected
    assert p.request_count==(1 if size==256000 else 2)

@pytest.mark.parametrize('backend',['native','json_action'])
def test_planner_repeated_artifact_rejection_preserves_original_budget(tmp_path,monkeypatch,backend):
    p=provider(tmp_path,monkeypatch,False);document=plan();document['tasks'][0]['question']='x'*260000
    monkeypatch.setattr(p,'_transport',lambda _:tool_response(backend,'submit_plan',document,'oversize'))
    with p.role_budget('planner',max_requests=3,timeout_seconds=60):
        budget=p.role_budget_snapshot()['id']
        with pytest.raises(ProviderError) as caught:run(p,backend,tmp_path)
        assert caught.value.category=='role_request_limit'
        assert p.role_budget_snapshot()['id']==budget and p.request_count==3
    assert not list((tmp_path/'workers').rglob('plan.json'))

def test_planner_repeated_json_rejection_preserves_original_budget(tmp_path,monkeypatch):
    p=provider(tmp_path,monkeypatch,False)
    monkeypatch.setattr(p,'_transport',lambda _:text_response('{"tool":'))
    with p.role_budget('planner',max_requests=4,timeout_seconds=60):
        budget=p.role_budget_snapshot()['id']
        with pytest.raises(ProviderError) as caught:run(p,'json_action',tmp_path)
        assert caught.value.category=='role_request_limit'
        assert p.role_budget_snapshot()['id']==budget and p.request_count==4
    assert not list((tmp_path/'workers').rglob('plan.json'))

@pytest.mark.parametrize('backend',['native','json_action'])
def test_planner_valid_unicode_and_literal_escape_saved_losslessly(tmp_path,monkeypatch,backend):
    p=provider(tmp_path,monkeypatch,False);document=plan()
    document['tasks'][0]['question']='\u4e2d\u6587 e\u0301 \U0001f9ec literal \\ud800'
    monkeypatch.setattr(p,'_transport',lambda _:tool_response(backend,'submit_plan',document,'valid'))
    with p.role_budget('planner',max_requests=2,timeout_seconds=60):result=run(p,backend,tmp_path)
    assert json.loads((Path(result.workspace)/'plan.json').read_text())==document
    assert p.request_count==1
