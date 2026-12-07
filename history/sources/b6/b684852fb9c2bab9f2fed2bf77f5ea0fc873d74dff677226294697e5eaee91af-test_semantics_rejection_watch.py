import hashlib
import json
from pathlib import Path
import runpy

import pytest

release=Path(__file__).resolve().parents[1]
watch=runpy.run_path(str(release/'runtime_error_watch.py'))

@pytest.fixture
def case(tmp_path):
    run=tmp_path/'synthetic-parent'
    fixture=run/'stages/round-001-semantics/attempt-000/audit/original'
    workspace=fixture/'workspace'
    workspace.mkdir(parents=True)
    files=[]
    for name,text in [('candidate.py','fixture'),('input.npz','opaque public input')]:
        p=workspace/name
        p.write_text(text)
        files.append({'path':name,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
    job_path=fixture/'jobs/candidate/job.json'
    job_path.parent.mkdir(parents=True)
    log=job_path.parent/'process.log'
    log.write_text('input/output rejected: invalid genomic intervals or bin mapping\n')
    job={'id':'candidate','status':'failed','exit_code':2,'log_path':str(log),
         'spec':{'workspace':str(workspace),'script':'candidate.py','source_files':files,
                 'environment':{'id':'semantics-candidate','kind':'docker'}}}
    job_path.write_text(json.dumps(job))
    receipt={'job':job,'reason':'Candidate execution failed','error_type':'ValueError','truth_used':False,
             'api_calls':0,'status':'failed','candidate_sha256':files[0]['sha256'],'input_sha256':files[1]['sha256']}
    return run,job_path,job,fixture/'case.json',receipt

def test_scoped_rejection_waits_for_host_record_then_keeps_campaign(case):
    run, path, _, target, receipt = case
    pending={}
    assert watch['first_error'](run,set(),pending_pauses=pending,now=20) is None
    seen=set()
    target.write_text(json.dumps(receipt))
    assert watch['first_error'](run,seen,pending_pauses=pending,now=21) is None
    assert str(path) in seen
    assert receipt['status']=='failed'

@pytest.mark.parametrize('invalid', ('no_receipt','wrong_input','sigkill','unrelated_message','source_changed'))
def test_unexplained_or_unbound_failures_trigger(case, invalid):
    run,path,job,target,receipt = case
    pending={}
    if invalid=='no_receipt':
        assert watch['first_error'](run,set(),pending_pauses=pending,now=20) is None
    elif invalid=='wrong_input':
        target.write_text(json.dumps({**receipt,'input_sha256':'0'*64}))
    elif invalid=='sigkill':
        path.write_text(json.dumps({**job,'exit_code':137}))
    elif invalid=='unrelated_message':
        Path(job['log_path']).write_text('unexpected unrelated failure')
    else:
        (target.parent/'workspace/candidate.py').write_text('changed after launch')
    failure=watch['first_error'](run,set(),pending_pauses=pending,now=60)
    assert failure['kind']=='candidate_execution_error'
    assert failure['job_file']==str(path)
