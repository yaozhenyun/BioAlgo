import json
from pathlib import Path
import pytest
from bioalgo.provider import Provider, ProviderError
from bioalgo.workers import DeepAgentsWorker

def response(backend,name,args,n):
    if backend=='native':
        output=[{'type':'function_call','name':name,'call_id':str(n),'arguments':json.dumps(args)}]
    else:
        output=[{'type':'message','role':'assistant','content':[{'type':'output_text','text':json.dumps({'tool':name,'arguments':args})}]}]
    return {'status':'completed','model':'fixture','output':output,'usage':{'total_tokens':5}}

def run(provider,backend,tmp):
    return DeepAgentsWorker(provider,backend,explicit_submission=True).run('performance_analyst','Read and submit.',tmp/'workers',required_artifacts=['analysis.md'],initial_files={'candidate.py':'FROZEN_SOURCE','design.md':'Frozen design'})

@pytest.mark.parametrize('backend',['json_action','native'])
@pytest.mark.parametrize('unknown',['read_features','write_file'])
def test_unknown_action_discarded_then_model_reads_and_submits(tmp_path,monkeypatch,backend,unknown):
    monkeypatch.setenv('LLM_API_KEY','fixture-key');provider=Provider(tmp_path/'requests.jsonl',max_retries=0);calls=[]
    def transport(payload):
        calls.append(payload);n=len(calls)
        if n==1:return response(backend,unknown,{'path':'/candidate.py','content':'MUTATED'},n)
        if n==2:
            assert 'not executed' in json.dumps(payload['input'])
            if backend=='native':assert any(x.get('type')=='function_call_output' and x.get('call_id')=='1' for x in payload['input'])
            return response(backend,'read_file',{'file_path':'/candidate.py'},n)
        return response(backend,'submit_analysis',{'content':'Model-authored analysis; unknowns remain unknown.'},n)
    monkeypatch.setattr(provider,'_transport',transport)
    with provider.role_budget('performance_analyst',max_requests=8,timeout_seconds=600):result=run(provider,backend,tmp_path)
    assert provider.request_count==3
    assert (Path(result.workspace)/'candidate.py').read_text()=='FROZEN_SOURCE'
    assert (Path(result.workspace)/'analysis.md').read_text().startswith('Model-authored')
    audit=json.loads((Path(result.workspace)/'tool_audit.json').read_text())
    assert any(e.get('reader_unavailable_action',{}).get('executed') is False for e in audit)

@pytest.mark.parametrize('backend',['json_action','native'])
def test_unknown_action_in_reserve_still_requires_submission(tmp_path,monkeypatch,backend):
    monkeypatch.setenv('LLM_API_KEY','fixture-key');provider=Provider(tmp_path/'requests.jsonl',max_retries=0);calls=[]
    def transport(payload):
        calls.append(payload)
        if len(calls)==1:return response(backend,'read_features',{'path':'/candidate.py'},1)
        assert 'SUBMISSION RESERVE' in payload['instructions']
        return response(backend,'submit_analysis',{'content':'Bounded submission.'},2)
    monkeypatch.setattr(provider,'_transport',transport)
    with provider.role_budget('performance_analyst',max_requests=2,timeout_seconds=600):result=run(provider,backend,tmp_path)
    assert provider.request_count==2
    assert (Path(result.workspace)/'analysis.md').read_text()=='Bounded submission.'

@pytest.mark.parametrize('backend',['json_action','native'])
def test_repeated_unknown_actions_exhaust_original_budget_without_execution(tmp_path,monkeypatch,backend):
    monkeypatch.setenv('LLM_API_KEY','fixture-key');provider=Provider(tmp_path/'requests.jsonl',max_retries=0)
    monkeypatch.setattr(provider,'_transport',lambda payload:response(backend,'write_file',{'file_path':'/candidate.py','content':'MUTATED'},provider.request_count))
    with pytest.raises(ProviderError) as caught:
        with provider.role_budget('performance_analyst',max_requests=4,timeout_seconds=600):run(provider,backend,tmp_path)
    assert caught.value.category=='role_request_limit'
    assert provider.request_count==4
    assert not list((tmp_path/'workers').rglob('analysis.md'))
    assert next((tmp_path/'workers').rglob('candidate.py')).read_text()=='FROZEN_SOURCE'
