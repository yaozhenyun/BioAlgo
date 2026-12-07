import hashlib,json,sys
from pathlib import Path
import pytest
sys.path.insert(0,'/opt/bioalgo/cna_wgd_agent/tests')
from bioalgo import source_probe,autonomous,candidate_submission
from bioalgo.engineering_limits import scope
MODE={'mode':'unrestricted','context_target_characters':120000,'context_hard_characters':None}
DEEP='value = '+'+'.join(['1']*10000)+'\n'
DEEP_PROBE='def probe(module):\n    return {"value": '+'+'.join(['1']*10000)+'}\n'
IMAGE='sha256:'+'a'*64

def test_candidate_compile_depth_is_a_rejection_not_unhandled_error(tmp_path):
    p=tmp_path/'candidate.py';p.write_text(DEEP)
    result=autonomous.check_candidate_code(p)
    assert result['passed'] is False and 'RecursionError' in result['reason']
    assert p.read_text()==DEEP

def test_candidate_submission_depth_keeps_draft_then_accepts_model_repair(tmp_path):
    p=tmp_path/'candidate.py';p.write_text(DEEP)
    (tmp_path/'design.md').write_text('Fixture')
    submitted=[];tool=candidate_submission.make_candidate_submission(tmp_path,submitted)
    response=json.loads(tool.invoke({}))
    assert response['accepted'] is False and 'RecursionError' in response['syntax']['reason']
    assert not submitted and p.read_text()==DEEP
    tool.invoke({'candidate_edits':[{'old_string':DEEP,'new_string':'value = 10000\n'}]})
    assert len(submitted)==1 and p.read_text()=='value = 10000\n'

@pytest.mark.parametrize('target',['probe','source'])
def test_probe_compile_depth_is_rejected_before_any_job(tmp_path,monkeypatch,target):
    source=DEEP if target=='source' else 'value = 1\n'
    code=DEEP_PROBE if target=='probe' else 'def probe(module):\n    return {"value": module.value}\n'
    directory=tmp_path/'session';directory.mkdir();(directory/'candidate.py').write_text(source)
    def forbidden(*args,**kwargs):raise AssertionError('Rejected compile must not create/execute a probe')
    monkeypatch.setattr(source_probe,'run_source_probe',forbidden)
    with scope(MODE):
        tool=source_probe.make_source_probe(directory,{'candidate.py':source},IMAGE)
        response=json.loads(tool.invoke({'source_name':'candidate.py','source_sha256':hashlib.sha256(source.encode()).hexdigest(),'probe_code':code,'expected_fields':['value']}))
    assert response['accepted'] is False
    assert response['category']=='compile_depth_exceeded' and response['compile_target']==target
    assert not (tmp_path/'source-probe-evidence').exists()
    assert (directory/'candidate.py').read_text()==source

from test_analysis_submission import tool_response
from test_unrestricted_engineering import provider
from bioalgo.workers import DeepAgentsWorker

@pytest.mark.parametrize('backend',['native','json_action'])
def test_actual_developer_corrects_compile_depth_in_same_session(tmp_path,monkeypatch,backend):
    p=provider(tmp_path,monkeypatch);calls=[]
    def transport(payload):
        calls.append(payload);step=len(calls)
        if step==1:
            return tool_response(backend,'write_file',{'file_path':'/candidate.py','content':DEEP},'write-draft')
        if step==2:return tool_response(backend,'submit_candidate',{},'rejected-submit')
        assert step==3
        assert 'RecursionError' in json.dumps(payload['input'])
        work=next((tmp_path/'workers').iterdir())
        assert (work/'candidate.py').read_text()==DEEP
        return tool_response(backend,'submit_candidate',{'candidate_edits':[{'old_string':DEEP,'new_string':'value = 10000\n'}]},'model-repair')
    monkeypatch.setattr(p,'_transport',transport)
    with p.role_budget('developer',max_requests=None,timeout_seconds=None,unrestricted=True):
        result=DeepAgentsWorker(p,backend,explicit_submission=True).run('developer','Write, validate and correct the candidate.',tmp_path/'workers',
            required_artifacts=['candidate.py','design.md'],initial_files={'design.md':'Offline fixture.'})
    assert p.request_count==3 and len(list((tmp_path/'workers').iterdir()))==1
    assert (Path(result.workspace)/'candidate.py').read_text()=='value = 10000\n'
    assert result.audit['completion_basis']=='validated_candidate_submission'

@pytest.mark.parametrize('backend',['native','json_action'])
def test_actual_analyst_corrects_rejected_probe_without_spending_job_budget(tmp_path,monkeypatch,backend):
    p=provider(tmp_path,monkeypatch);calls=[];jobs=[]
    source='value = 1\n';corrected='def probe(module):\n    return {"value": module.value}\n'
    def fake_run(source,code,fields,output,*,image):
        assert code==corrected and fields==['value']
        jobs.append(output);output.mkdir(parents=True)
        evidence={'status':'completed','scalars':{'value':1},'limitations':source_probe.LIMITATIONS}
        (output/'evidence.json').write_text(json.dumps(evidence))
        return evidence
    monkeypatch.setattr(source_probe,'run_source_probe',fake_run)
    def transport(payload):
        calls.append(payload);step=len(calls)
        if step==2:
            assert not jobs
            assert 'compile_depth_exceeded' in json.dumps(payload['input'])
        if step<=2:
            return tool_response(backend,'probe_source',{'source_name':'candidate.py','source_sha256':hashlib.sha256(source.encode()).hexdigest(),
                'probe_code':DEEP_PROBE if step==1 else corrected,'expected_fields':['value']},'probe-'+str(step))
        assert step==3 and len(jobs)==1 and jobs[0].name=='probe-001'
        return tool_response(backend,'submit_analysis',{'content':'One finite scripted probe is not benchmark performance.'},'analysis')
    monkeypatch.setattr(p,'_transport',transport)
    with p.role_budget('performance_analyst',max_requests=None,timeout_seconds=None,unrestricted=True):
        result=DeepAgentsWorker(p,backend,explicit_submission=True).run('performance_analyst','Inspect one finite example and report.',tmp_path/'workers',
            required_artifacts=['analysis.md'],initial_files={'candidate.py':source,'feedback.json':'{}'},synthetic_probe_image=IMAGE)
    assert p.request_count==3 and len(list((tmp_path/'workers').iterdir()))==2
    assert (Path(result.workspace)/'candidate.py').read_text()==source
    assert (Path(result.workspace)/'analysis.md').is_file()

def test_unrelated_probe_runner_recursion_is_not_swallowed(tmp_path,monkeypatch):
    source='value = 1\n';directory=tmp_path/'session';directory.mkdir();(directory/'candidate.py').write_text(source)
    def broken_runner(*args,**kwargs):raise RecursionError('infrastructure fixture')
    monkeypatch.setattr(source_probe,'run_source_probe',broken_runner)
    tool=source_probe.make_source_probe(directory,{'candidate.py':source},IMAGE)
    args={'source_name':'candidate.py','source_sha256':hashlib.sha256(source.encode()).hexdigest(),
        'probe_code':'def probe(module):\n    return {"value": module.value}\n','expected_fields':['value']}
    with pytest.raises(RecursionError,match='infrastructure fixture'):tool.invoke(args)
    assert json.loads(tool.invoke(args))['category']=='prior_probe_unresolved'

def test_candidate_file_io_failure_is_not_converted_to_compile_refusal(tmp_path,monkeypatch):
    p=tmp_path/'candidate.py';p.write_text('value = 1\n')
    original=Path.read_text
    def denied(path,*args,**kwargs):
        if path==p:raise PermissionError('storage fixture')
        return original(path,*args,**kwargs)
    monkeypatch.setattr(Path,'read_text',denied)
    with pytest.raises(PermissionError,match='storage fixture'):autonomous.check_candidate_code(p)
