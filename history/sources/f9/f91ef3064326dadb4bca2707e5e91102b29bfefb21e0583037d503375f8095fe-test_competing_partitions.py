from pathlib import Path
import ast
import json
from types import SimpleNamespace

from bioalgo import partition_pilot
from bioalgo.workers import dual_development_context

RELEASE=Path(__file__).resolve().parents[1]

def test_actual_pilot_submission_preserves_default_and_executes_a_real_variant(tmp_path):
    campaign=RELEASE/'workflow/copykat_campaign.py'
    function=next(n for n in ast.walk(ast.parse(campaign.read_text()))
                  if isinstance(n,ast.FunctionDef) and n.name=='pilot_submission')
    source=tmp_path/'candidate.py'
    source.write_text("import argparse\np=argparse.ArgumentParser()\np.add_argument('--partition-alternative',action='store_true')\n")
    calls=[]
    def stage(name,request,operation):
        calls.append((name,request['candidate']['arguments']))
        return operation(tmp_path)
    pp=SimpleNamespace(declares_alternative=partition_pilot.declares_alternative,
                       ALTERNATIVE_FLAG=partition_pilot.ALTERNATIVE_FLAG,
                       measure=lambda panel_a,panel_b,candidate,*args:list(candidate['arguments']))
    env=dict(verify_worker_artifact=lambda *a:source,check_candidate_code=lambda p:{'passed':True},
             seed={'arguments':['--preserved']}, tag='round-001', sha256=lambda p:'a'*64,
             resolution={},stage=stage,partition_pilot=pp,wgd_panel={},panel={},image=None,limits=None,
             timeout=30,round_deadline=None,partition_study=None)
    exec(compile(ast.Module(body=[function],type_ignores=[]),str(campaign),'exec'),env)
    probe=env['pilot_submission']
    assert probe({},'initial')==['--preserved']
    assert probe({},'initial',alternative=True)==['--preserved','--partition-alternative']
    assert calls[0][0]!=calls[1][0] and env['seed']['arguments']==['--preserved']
    source.write_text("print('regular cli')")
    assert probe({},'initial',alternative=True) is None and len(calls)==2


def test_transcriptional_only_controls_affect_candidate_selection():
    def measured(n):
        return {'planned':2,'evaluated':2,'called':n}
    positive=dict(planned=4,evaluated=4,matched=8,predicted=10,truth=12)
    packet=dict(supplied=positive,inferred=positive,null=measured(0))
    penalized=dict(packet,transcriptional=measured(2))
    assert partition_pilot.priority(penalized)[0]==0
    assert partition_pilot.priority(packet)[0]>0
    assert partition_pilot.needs_revision(penalized)
    sparse=dict(packet,transcriptional={'planned':2,'evaluated':1,'called':0})
    assert partition_pilot.priority(sparse) is None
    assert partition_pilot.attach_competitor({},sparse)['alternative_execution']['status']=='incomplete'
    assert partition_pilot.attach_competitor({},None)['alternative_execution']['status']=='unavailable'


def test_parent_guidance_uses_the_measured_generated_seed():
    package=json.loads((RELEASE/'evidence/strong-parent.json').read_text())
    evidence=partition_pilot.strong_parent_evidence(package['source_sha256'])
    prompt,files=dual_development_context('parent',1,'developer','implement',{'strong_parent_development.json':evidence})
    assert 'parent_clone_discovery.json' not in files
    assert 'strong_parent_development.json' in prompt
    assert json.loads(evidence)['development']['supplied']['matched']==25
    assert partition_pilot.strong_parent_evidence('unrelated') is None
    prompt,files=dual_development_context('denovo',1,'developer','implement',{})
    assert 'strong_parent_development.json' not in (files or {})
    assert partition_pilot.ALTERNATIVE_FLAG in prompt

def test_failed_native_candidate_reports_source_trace_without_scoring_missing_cases():
    run=RELEASE.parents[2]/'external_runs/cna_wgd_agent/studio-20261205T094201Z-7da3fc36-parent'
    stage=run/'stages/round-001-partition-pilot-initial'
    failed=json.loads(next(stage.glob('attempt-*/negative-0/application.json')).read_text())
    issue=partition_pilot.candidate_exception(failed)
    assert 'hard_pool: ValueError:' in issue and 'broadcast' in issue
    completed=json.loads(next(stage.glob('attempt-*/positive-4/application.json')).read_text())
    assert partition_pilot.candidate_exception(completed) is None
    pilot=json.loads((stage/'complete.json').read_text())['result']
    assert partition_pilot.priority(pilot) is None and not partition_pilot.needs_revision(pilot)
    with_trace=dict(pilot,candidate_exceptions={issue:1})
    assert partition_pilot.needs_revision(with_trace) and partition_pilot.priority(with_trace) is None
    assert partition_pilot.needs_second_edit(pilot, with_trace)
