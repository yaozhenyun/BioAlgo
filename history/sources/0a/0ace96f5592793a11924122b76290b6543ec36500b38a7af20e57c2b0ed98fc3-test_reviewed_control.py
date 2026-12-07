from pathlib import Path
from hashlib import sha256
import json
import pytest
from bioalgo import partition_specialist as ps
from bioalgo.partition_pilot import measurement_identity,faithful_control
from bioalgo.autonomous_runtime import Journal
from bioalgo.workers import DeepAgentsWorker
from test_analysis_submission import provider_for, tool_response

RUNS = Path('/opt/bioalgo/external_runs/cna_wgd_agent')
PREFIX = 'studio-20261206T025527Z-57b1976d'
def stages(lane): return RUNS/(PREFIX+'-'+lane)/'stages'
def read(path): return json.loads(path.read_bytes())
def edits(stage):
    return next(stage.glob('attempt-*/workers/session_*/candidate.py'))

def chosen_source(lane):
    st=stages(lane)
    key=read(st/'round-001-partition-module-selected-development-check/complete.json')['result']['source_sha256']
    head=next(s for p in st.glob('round-001-partition-module-*-source/complete.json') if (s:=read(p)['result']).get('source_sha256')==key)
    score=next(s for p in st.glob('round-001-partition-module-*-scores/complete.json') if (s:=read(p)['result']).get('source_sha256')==key)
    return dict(head=head, score=score, measurement_root=score['measurement_root'])

def test_exact_duplicate_review_is_reused_and_real_code_change_stays_distinct(tmp_path):
    st=stages('denovo')
    a=edits(st/'round-001-review-repair-1-submission-0')
    b=edits(st/'round-001-control-repair-2-submission-0')
    ok=edits(st/'round-001-partition-revision-submission-0')
    j=Journal(tmp_path/'stages')
    calls=[]
    def measure(out):
        calls.append(out)
        return {'measured':True}
    def job(p,arm=()):
        return dict(id='round-001',code_sha256=sha256(p.read_bytes()).hexdigest(),code_artifact=str(p),arguments=list(arm))
    first=job(a);second=job(b)
    assert a!=b and first['code_sha256']==second['code_sha256']
    for c in (first,second):
        assert j.stage('review-control',measurement_identity(c),measure)=={'measured':True}
    assert len(calls)==1
    assert measurement_identity(first)!=measurement_identity(job(ok))
    assert measurement_identity(first)!=measurement_identity(job(a,('--partition-alternative',)))
    h=chosen_source('denovo')['head']['source_sha256']
    assert faithful_control(read(st/'round-001-partition-pilot-revision/complete.json')['result'],h)
    assert not faithful_control(read(st/('round-001-partition-pilot-review-control-'+first['code_sha256'])/'complete.json')['result'],h)

@pytest.mark.parametrize('role',['experiment_manager','code_reviewer'])
def test_parent_planning_and_review_receive_identical_runnable_bytes(role):
    chosen=chosen_source('parent')
    _,files=ps.design_study_context('parent',role,'Plan.',{},dict(chosen=chosen))
    info=json.loads(files['current_membership_study.json'])['registered_source']
    assert sha256(files[info['path']].encode()).hexdigest()==info['sha256']==chosen['head']['source_sha256']
    _,fresh=ps.design_study_context('denovo',role,'Plan.',{},dict(chosen=chosen))
    assert not fresh

@pytest.mark.parametrize('backend',['native','json_action'])
def test_parent_planner_reads_the_new_binding_from_real_revised_plan_inputs(tmp_path,monkeypatch,backend):
    st=stages('parent')
    ws=next((st/'round-001-plan-revision-1-submission-0').glob('attempt-*/workers/session_*'))
    outputs={'experiment.json','experiment-evidence.json','tool_audit.json','worker_result.json'}
    files={str(p.relative_to(ws)):p.read_text() for p in ws.rglob('*') if p.is_file()
           and p.name not in outputs and p.relative_to(ws).parts[0] not in ('context-history','diagnostics')}
    chosen=chosen_source('parent')
    _,files=ps.design_study_context('parent','experiment_manager','Plan.',files,dict(chosen=chosen))
    ref=json.loads(files['current_membership_study.json'])['registered_source']
    provider=provider_for(tmp_path,monkeypatch,request_limit=4)
    calls=[]
    class ReadRegisteredSource(BaseException): pass
    def transport(payload):
        calls.append(1)
        if len(calls)==1:return tool_response(backend,'read_file',{'file_path':'/'+ref['path'],'offset':0,'limit':5},'read-source')
        assert 'import numpy' in json.dumps(payload['input'])
        raise ReadRegisteredSource()
    monkeypatch.setattr(provider,'_transport',transport)
    with pytest.raises(ReadRegisteredSource):
        DeepAgentsWorker(provider,backend,explicit_submission=True).run('experiment_manager','Read the control.',tmp_path/'worker',
                required_artifacts=['experiment.json','experiment-evidence.json'],initial_files=files)
    assert len(calls)==2
