"""Control-flow fixture only: no model calls and no claim of scientific success."""
from copy import deepcopy
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
import json

import numpy as np
import pytest

from bioalgo import copykat_campaign as campaign
from bioalgo.autonomy_seal import verify_events
from bioalgo.experiment_manager import CandidateArchive
from bioalgo.util import write_json,read_json,sha256
from bioalgo.workers import WorkerResult
from test_copykat_protocol import passing_evidence
from test_experiment_manager import proposal


def refresh_experiment_evidence(result):
    """Model-fixture helper: regenerate the strict sidecar after a mocked proposal change."""
    from bioalgo.planning_evidence import load_evidence_registry, render_experiment_evidence
    folder=Path(result.workspace)
    if not (folder/'evidence_catalog.json').exists():
        return
    files={str(path.relative_to(folder)):path.read_text() for path in folder.rglob('*.json')
           if path.name in ('archive.json','evidence_catalog.json') or path.parent.name=='evidence'}
    registry=load_evidence_registry(files,json.loads(files['archive.json']))
    doc=read_json(folder/'experiment.json'); row=registry[doc['parent_id']]
    targets=row['acceptance']['failed_or_unknown_targets']
    pointer=targets[0]['pointer'] if targets else '/qualified'; value=targets[0]['value'] if targets else True
    ref={'scope':'selected_parent','candidate_id':doc['parent_id'],'code_sha256':row['code_sha256'],
         'pointer':pointer,'claimed_value':value}
    path=write_json(folder/'experiment-evidence.json',render_experiment_evidence(doc,[ref],[ref] if targets else [],registry))
    item=next((a for a in result.artifacts if Path(a['path'])==path),None)
    if item is None:result.artifacts.append({'path':str(path),'sha256':sha256(path)})
    else:item['sha256']=sha256(path)


@pytest.fixture
def framework(tmp_path,monkeypatch):
    root=tmp_path
    (root/'src/bioalgo').mkdir(parents=True); (root/'scripts').mkdir()
    (root/'src/bioalgo/source.py').write_text('# sealed fixture\n')
    seed=root/'seed.py'; seed.write_text('revision=0\n')
    original=write_json(root/'original.json',{'id':'patient'})
    obs=write_json(root/'dense.json',{'source_files':{'autonomous_dense_source_manifest':{'sha256':sha256(original)}}})
    protocol=write_json(root/'protocol.json',{'datasets':[{'observation':str(obs)}]})
    write_json(root/'profile/manifest.json',{})
    panel_path=write_json(root/'panel.json',{})
    domain_path=write_json(root/'domain.json',{})
    panel={'split':'development','seeds':[123],'cases':[{'observation_manifest':str(obs)}]}
    config={'development_panel':'panel.json','real_domain':'domain.json','profile':'profile',
        'real_protocol':'protocol.json','research_package':'research.json','candidate_image':'sha256:'+'a'*64,'max_rounds':2,
        'seed_candidate':{'id':'seed','code_artifact':str(seed),'code_sha256':sha256(seed),
                          'origin':'runtime_api_generated','io_contract':'npz_v1','arguments':[]}}
    monkeypatch.setattr(campaign,'checked_panel',lambda _:panel)
    monkeypatch.setattr(campaign,'load_research',lambda _:({'fixture':True},[]))
    monkeypatch.setattr(campaign,'checked_domain',lambda _: (domain_path,{'observation_sha256':sha256(original)}))
    monkeypatch.setattr(campaign,'validate_candidates',lambda _,items:deepcopy(items))
    monkeypatch.setattr(campaign,'provider_for',lambda *_:SimpleNamespace(configured=True,model='fixture',
        base_url='https://lab.cs.tsinghua.edu.cn/ai-platform/sub2api/v1',
        role_budget=lambda *a,**k:nullcontext(),
        summary=lambda:{'request_count':0},capability_check=lambda:{'supported':True,'backend':'native'}))
    monkeypatch.setattr(campaign,'snapshot_code',lambda *_:None)
    monkeypatch.setattr(campaign,'freeze_evidence',lambda *_: ({'fixture':True},[]))
    monkeypatch.setattr(campaign,'prepare_dense_protocol',lambda *a,**k:{'protocol':str(protocol)})
    monkeypatch.setattr(campaign,'prepare_semantic_view',lambda *a,**k:str(obs))
    monkeypatch.setattr(campaign,'audit_semantics',lambda *a,**k:{'status':'passed','checks':{'fixture':True}})
    monkeypatch.setattr(campaign,'audit_ambiguity',lambda *a,**k:{'status':'passed','checks':{}})
    roles=[]
    class Worker:
        def __init__(self,*a,**k): self.round=0
        def run(self,role,prompt,output,required_artifacts,initial_files=None,**kwargs):
            roles.append(role); output=Path(output); output.mkdir(parents=True)
            for name,text in (initial_files or {}).items():
                path=output/name; path.parent.mkdir(parents=True,exist_ok=True); path.write_text(text)
            if role=='experiment_manager':
                self.round+=1
                doc=proposal(json.loads(initial_files['archive.json'])[-1]['id'])
                contents={'experiment.json':json.dumps(doc)}
            elif role=='developer':
                assert 'parent_summary.json' in initial_files
                contents={'candidate.py':f'revision={self.round}\n','design.md':'Fixture design'}
            elif role=='code_reviewer':
                assert 'parent.py' in initial_files and 'experiment.json' in initial_files
                if 'candidate.py' in initial_files:
                    identity=json.loads(initial_files['candidate_identity.json'])
                    assert identity['parent_id']==json.loads(initial_files['experiment.json'])['parent_id']
                    assert identity['measurement_status']=='not_evaluated_current_submission'
                    import hashlib
                    assert identity['code_sha256']==hashlib.sha256(initial_files['candidate.py'].encode()).hexdigest()
                    assert identity['parent_code_sha256']==hashlib.sha256(initial_files['parent.py'].encode()).hexdigest()
                contents={'review.json':json.dumps({'blockers':[],'recommendations':[]})}
            elif role=='researcher': contents={'evidence.md':'Fixture evidence; no scientific claim'}
            else:
                assert 'archive.json' in initial_files
                contents={'analysis.md':'Fixture feedback; propose another revision'}
            artifacts=[]
            for name in required_artifacts:
                if name=='experiment-evidence.json':continue
                path=output/name; path.write_text(contents[name])
                artifacts.append({'path':str(path),'sha256':sha256(path)})
            result=WorkerResult('fixture',str(output),artifacts,'fixture','fixture',{})
            if role=='experiment_manager':refresh_experiment_evidence(result)
            if kwargs.get('review_history_contract') is not None:
                from bioalgo.review_history import ReviewHistoryContext
                from types import SimpleNamespace
                history=ReviewHistoryContext(initial_files,kwargs['review_history_contract'],output)
                task=history.task(prompt)
                history.before_request([{'role':'user','content':task}])
                history.after_response(SimpleNamespace(response_id='fixture-history'),SimpleNamespace(request_count=1),{})
                result.audit['review_history']=history.summary()
            return result
    monkeypatch.setattr(campaign,'DeepAgentsWorker',Worker)
    def apply(observation,candidate,output,**kwargs):
        if candidate['id'] == 'seed':
            assert candidate.get('output_resolution', 'gene') == 'gene'
        else:
            assert candidate['output_resolution'] == 'bin'
            assert candidate['genes_per_bin'] == config.get('genes_per_bin', 25)
        output=Path(output); output.mkdir(parents=True)
        np.savez(output/'prediction.npz',relative_cna=np.zeros((2,3)),callable_mask=np.ones((2,3),bool))
        prediction=write_json(output/'prediction.json',{'arrays_file':'prediction.npz'})
        return {'status':'completed','prediction':str(prediction),'code_sha256':sha256(candidate['code_artifact'])}
    monkeypatch.setattr(campaign,'apply_candidate',apply)
    def evaluate(root,panel,candidate,output,**kwargs):
        app=apply(obs,candidate,Path(output)/'fixture')
        rows,_=passing_evidence()
        for row in rows:
            row.update(seed=panel['seeds'][0],prediction=app['prediction'],observation_manifest=str(obs))
            if candidate['id']!='round-002': row['candidate']=dict(row['CopyKAT'])
        return {'rows':rows,'seeds':panel['seeds']}
    monkeypatch.setattr(campaign,'evaluate_panel',evaluate)
    def real_score(*args):
        _,real=passing_evidence()
        write_json(Path(args[-1])/'result.json',real)
        return real
    monkeypatch.setattr(campaign,'score_real',real_score)
    monkeypatch.setattr(campaign,'prepare_panel',lambda *a,**k:{'seeds':k['seeds'],'split':'evaluation'})
    monkeypatch.setattr(campaign,'verify_final_evidence',lambda *a,**k:{'status':'verified','gates':{}})
    checked=[]
    def check(app,inputs):
        assert app['code_sha256']==inputs['candidate']['code_sha256']
        checked.append(app)
    monkeypatch.setattr(campaign,'check_application',check)
    return root,config,roles,checked


def test_two_round_loop_uses_measured_feedback_and_keeps_release_ancestry(framework):
    root,config,roles,replays=framework
    result=campaign.run_campaign(root,config,'fixture-campaign')
    assert result['status']=='qualified',result
    assert result['rounds']==2
    assert roles==['researcher','experiment_manager','code_reviewer','developer','code_reviewer','performance_analyst',
                   'experiment_manager','code_reviewer','developer','code_reviewer']
    folder=root/'runs/fixture-campaign'
    records=CandidateArchive(folder/'archive').records()
    assert {r['id'] for r in records}=={'seed','round-001','round-002'}
    winner=next(r for r in records if r['id']=='round-002')
    assert winner['parent_id']=='round-001'
    release=read_json(result['release'])
    assert release['candidate']['output_resolution']=='bin'
    assert release['candidate']['genes_per_bin']==25
    assert sha256(release['generated_artifact'])==release['candidate_sha256']
    assert len(replays)==3
    assert verify_events(folder)[-1]['event']=='qualified'
    from bioalgo.copykat_release import verify_delivery_identity
    _,verified,_=verify_delivery_identity(result['release'])
    assert verified['candidate_sha256']==release['candidate_sha256']
    Path(release['candidate']['code_artifact']).write_text('tampered=1\n')
    with pytest.raises(ValueError,match='Delivery file changed'):
        verify_delivery_identity(result['release'])


def test_round_bound_cannot_release_a_candidate_that_fails_gates(framework):
    root,config,_,replays=framework
    config['max_rounds']=1
    result=campaign.run_campaign(root,config,'fixture-not-qualified')
    assert result['status']=='not_qualified',result
    assert not replays
    assert not list((root/'runs/fixture-not-qualified').glob('*delivery'))


def test_review_blocker_gets_one_model_owned_repair_in_same_round(framework,monkeypatch):
    root,config,roles,_=framework
    config['max_rounds']=1
    original=campaign.DeepAgentsWorker.run
    review_count=[0]
    def review_then_repair(self,role,prompt,*args,**kwargs):
        result=original(self,role,prompt,*args,**kwargs)
        if role=='code_reviewer' and 'candidate.py' in (kwargs.get('initial_files') or {}):
            review_count[0]+=1
            if review_count[0]==1:
                path=Path(result.workspace)/'review.json'
                write_json(path,{'blockers':[{'detail':'Fixture design disagrees with implemented abstention'}],
                                 'recommendations':[]})
                result.artifacts[0]['sha256']=sha256(path)
        if role=='developer' and 'review.json' in (kwargs.get('initial_files') or {}):
            assert 'same experiment.json' in prompt
            assert 'documentation-only' in prompt
        return result
    monkeypatch.setattr(campaign.DeepAgentsWorker,'run',review_then_repair)
    result=campaign.run_campaign(root,config,'fixture-review-repair')
    assert result['status']=='not_qualified'
    assert roles.count('experiment_manager')==1
    assert roles.count('developer')==2
    assert roles.count('code_reviewer')==3  # One proposal review and two implementation reviews.
    events=verify_events(root/'runs/fixture-review-repair')
    assert sum(e['event']=='model_review_repair' for e in events)==1
    feedback=read_json(root/'runs/fixture-review-repair/round-001-feedback.json')
    assert 'development' in feedback


@pytest.mark.parametrize('category', ['role_request_limit', 'development_clarification'])
def test_role_budget_failure_does_not_restart_role_session(framework,monkeypatch,category):
    from bioalgo.provider import ProviderError
    root,config,roles,_=framework
    config['max_rounds']=5
    original=campaign.DeepAgentsWorker.run
    calls=[]
    def exhaust(self,role,*args,**kwargs):
        if role=='developer':
            calls.append(role)
            raise ProviderError(category,'Fixture bounded developer termination',
                diagnostic={'development_blocker':{'required_planner_decision':'Fixture: resolve the cited specification conflict'}})
        if role=='experiment_manager' and calls and category=='development_clarification':
            feedback=json.loads(kwargs['initial_files']['feedback.json'])
            assert feedback['model_generation_failure']['development_blocker']['required_planner_decision'].startswith('Fixture:')
        result=original(self,role,*args,**kwargs)
        if role=='experiment_manager':
            # No failed developer submission entered the archive; select the
            # only real parent so the second round exercises its own budget.
            path=Path(result.workspace)/'experiment.json'
            write_json(path,proposal('seed'))
            result.artifacts[0]['sha256']=sha256(path)
        return result
    monkeypatch.setattr(campaign.DeepAgentsWorker,'run',exhaust)
    result=campaign.run_campaign(root,config,'fixture-role-limit')
    assert result['status']=='not_qualified'
    assert result['rounds']==2
    assert len(calls)==2  # One attempt per round, not fresh scopes for automatic retries.
    if category=='development_clarification':
        assert not list((root/'runs/fixture-role-limit').glob('*delivery'))
    assert not any(e['event']=='automatic_submission_retry'
                   for e in verify_events(root/'runs/fixture-role-limit'))


@pytest.mark.parametrize('limit',[None,0,11,True])
def test_unbounded_or_excessive_campaign_is_rejected(framework,limit):
    root,config,roles,_=framework
    config['max_rounds']=limit
    with pytest.raises(ValueError,match='1..10'):
        campaign.run_campaign(root,config,'fixture-invalid-limit')
    assert roles==[]


@pytest.mark.parametrize('category', ['role_request_limit', 'role_deadline'])
def test_required_review_exhaustion_stops_without_qualification(framework, monkeypatch, category):
    from bioalgo.provider import ProviderError
    root, config, roles, replays = framework
    config['max_rounds'] = 5
    original = campaign.DeepAgentsWorker.run
    calls = []

    def exhaust(self, current_role, *args, **kwargs):
        if current_role == 'code_reviewer' and 'candidate.py' in (kwargs.get('initial_files') or {}):
            calls.append(current_role)
            raise ProviderError(category, 'Fixture exhausted after candidate submission')
        return original(self, current_role, *args, **kwargs)

    monkeypatch.setattr(campaign.DeepAgentsWorker, 'run', exhaust)
    result = campaign.run_campaign(root, config, 'fixture-review-exhaustion')
    assert result['status'] == 'not_qualified'
    assert result['rounds'] == 1
    assert result['category'] == category
    assert result['scientific_qualification'] is False
    assert len(calls) == 1 and not replays
    folder = root / 'runs/fixture-review-exhaustion'
    events = verify_events(folder)
    assert events[-1]['event'] == 'terminal_not_qualified'
    assert events[-1]['payload']['failed_stage'] == result['failed_stage']
    assert list((folder / 'stages/round-001-develop-submission-0').glob('**/candidate.py'))
    assert not any('qualification' in e['payload'].get('name', '') for e in events)
    assert not any(e['event'] == 'automatic_submission_retry' for e in events)
    assert not (folder / 'stages/round-001-development').exists()


def test_failed_fresh_qualification_stops_without_another_round(framework,monkeypatch):
    root,config,roles,_=framework
    config['max_rounds']=5
    evaluate=campaign.evaluate_panel
    def failing_validation(root,panel,*args,**kwargs):
        result=evaluate(root,panel,*args,**kwargs)
        if panel.get('split')=='evaluation':
            for row in result['rows']: row['candidate']=dict(row['CopyKAT'])
        return result
    monkeypatch.setattr(campaign,'evaluate_panel',failing_validation)
    result=campaign.run_campaign(root,config,'fixture-validation-stop')
    assert result['status']=='not_qualified',result
    assert result['rounds']==2
    assert roles.count('experiment_manager')==2
    records=CandidateArchive(root/'runs/fixture-validation-stop/archive').records()
    assert records[-1]['summary']['consumed_validation']['gates']['qualified'] is False


def test_invalid_manager_tool_submission_returns_validation_feedback(framework,monkeypatch):
    from bioalgo.provider import ProviderError
    root,config,_,_=framework
    original=campaign.DeepAgentsWorker.run
    prompts=[]
    def reject_once(self,role,prompt,*args,**kwargs):
        if role=='experiment_manager':
            prompts.append(prompt)
            if len(prompts)==1:
                raise ProviderError('model_output','Repair requires an observed correctness failure')
        return original(self,role,prompt,*args,**kwargs)
    monkeypatch.setattr(campaign.DeepAgentsWorker,'run',reject_once)
    result=campaign.run_campaign(root,config,'fixture-invalid-manager')
    assert result['status']=='qualified',result
    assert 'Previous submission was rejected: model_output: Repair requires an observed correctness failure' in prompts[1]
    assert 'Previous submission was rejected:' not in prompts[2]
    events=verify_events(root/'runs/fixture-invalid-manager')
    assert any(e['event']=='automatic_submission_retry' for e in events)


def test_external_source_change_stops_campaign_without_model_retry(framework,monkeypatch):
    root,config,roles,_=framework
    original=campaign.DeepAgentsWorker.run
    def mutate(self,*args,**kwargs):
        result=original(self,*args,**kwargs)
        (root/'src/bioalgo/source.py').write_text('# changed after launch\n')
        return result
    monkeypatch.setattr(campaign.DeepAgentsWorker,'run',mutate)
    result=campaign.run_campaign(root,config,'fixture-tampered')
    assert result['status']=='blocked'
    assert 'changed after launch' in result['reason']
    assert roles==['researcher']


def test_required_exploration_reaches_manager_validation(framework,monkeypatch):
    """The strict tool must receive the same constraint as final validation."""
    from bioalgo.provider import ProviderError
    root,config,roles,_=framework
    original=campaign.DeepAgentsWorker.run
    constraints=[]
    monkeypatch.setattr(campaign,'exploration_required',lambda *args:True)
    def capture(self,role,*args,**kwargs):
        if role=='experiment_manager':
            constraints.append(kwargs.get('experiment_requires_exploration'))
            raise ProviderError('role_request_limit','Bounded fixture ends after checking tool constraint')
        assert 'experiment_requires_exploration' not in kwargs
        return original(self,role,*args,**kwargs)
    monkeypatch.setattr(campaign.DeepAgentsWorker,'run',capture)
    result=campaign.run_campaign(root,config,'fixture-exploration-constraint')
    assert result['status']=='not_qualified'
    assert constraints==[True,True]
    assert 'developer' not in roles


def test_nondeterministic_delivery_returns_to_feedback_without_release(framework,monkeypatch):
    root,config,roles,_=framework
    def mismatch(*a,**k): raise ValueError('Release verification array mismatch: relative_cna')
    monkeypatch.setattr(campaign,'compare_archives',mismatch)
    result=campaign.run_campaign(root,config,'fixture-replay-failure')
    assert result['status']=='not_qualified',result
    assert roles[-1]=='performance_analyst'
    folder=root/'runs/fixture-replay-failure'
    assert not list(folder.glob('*delivery/release.json'))
    record=next(r for r in CandidateArchive(folder/'archive').records() if r['id']=='round-002')
    assert record['correctness']=='failed'
    assert read_json(folder/'round-002-feedback.json')['delivery_replay_failure']['status']=='failed'
