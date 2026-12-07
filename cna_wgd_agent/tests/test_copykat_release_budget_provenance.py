"""Deadline/provenance regressions using saved fixtures, never live API or Docker."""
from pathlib import Path

import pytest

from bioalgo import copykat_campaign as campaign
from bioalgo import copykat_release as release
from bioalgo.autonomous_runtime import Journal
from bioalgo.autonomy_seal import CampaignSeal, verify_events
from bioalgo.util import read_json, write_json, sha256
from test_copykat_campaign_flow import framework


def test_repaired_model_submission_can_be_verified_as_final_delivery(framework,monkeypatch):
    root,config,_,_=framework
    original=campaign.DeepAgentsWorker.run
    reviews=[]
    def run(self,role,prompt,*args,**kwargs):
        result=original(self,role,prompt,*args,**kwargs)
        if role=='code_reviewer' and self.round==2 and 'candidate.py' in (kwargs.get('initial_files') or {}):
            reviews.append(role)
            if len(reviews)==1:
                path=Path(result.workspace)/'review.json'
                write_json(path,{'blockers':['Fixture documentation error'],'recommendations':[]})
                result.artifacts[0]['sha256']=sha256(path)
        if role=='developer' and 'review.json' in (kwargs.get('initial_files') or {}):
            path=Path(result.workspace)/'design.md'
            path.write_text('Corrected fixture design; no scientific claim')
            next(a for a in result.artifacts if Path(a['path']).name=='design.md')['sha256']=sha256(path)
        return result
    monkeypatch.setattr(campaign.DeepAgentsWorker,'run',run)
    result=campaign.run_campaign(root,config,'fixture-repair-qualified')
    assert result['status']=='qualified',result
    _,document,_=release.verify_delivery_identity(result['release'])
    assert '-review-repair-1-submission-0/' in document['generated_artifact']


def provenance_fixture(tmp_path, *, stage_name='round-001-review-repair-1-submission-0',
                       intent=True, completed=True, outside=False, attempts=2, repairs=1):
    folder=tmp_path/'run'
    config={'model_submission_attempts':attempts,'review_repair_attempts':repairs}
    seal=CampaignSeal(folder)
    seal.create(config,[])
    journal=Journal(folder/'stages')
    def submit(name,source, *, outside=False, completed=True):
        seal.append('stage_started',{'name':name})
        def operation(out):
            work=(folder/'external' if outside else out/'workers'/'session_fixture')
            work.mkdir(parents=True,exist_ok=True)
            code=work/'candidate.py'; design=work/'design.md'
            code.write_text(source); design.write_text('Fixture design')
            return {'workspace':str(work),'artifacts':[{'path':str(p),'sha256':sha256(p)} for p in (code,design)]}
        result=journal.stage(name,{'role':'developer'},operation)
        if completed:
            seal.append('stage_completed',{'name':name,'receipt_sha256':sha256(folder/'stages'/name/'complete.json')})
        return Path(result['workspace'])/'candidate.py'
    initial=submit('round-001-develop-submission-0','revision=1\n')
    if intent:
        seal.append('model_review_repair',{'round':1,'repair':1,'submitted_sha256':sha256(initial)})
    repaired=submit(stage_name,'revision=2\n',outside=outside,completed=completed)
    return folder,config,seal,initial,repaired


def test_repair_requires_recorded_intent_before_its_sealed_stage(tmp_path):
    folder,config,_,_,_=provenance_fixture(tmp_path,intent=False)
    with pytest.raises(ValueError,match='preceding model submission'):
        release.original_model_submissions(folder,'round-001',verify_events(folder),config)


def test_unsealed_repair_completion_cannot_supply_original(tmp_path):
    folder,config,_,initial,repaired=provenance_fixture(tmp_path,completed=False)
    found=release.original_model_submissions(folder,'round-001',verify_events(folder),config)
    assert [item[0] for item in found]==[initial.resolve()]
    assert repaired.resolve() not in [item[0] for item in found]


@pytest.mark.parametrize('name,repairs', [('round-001-review-repair-2-submission-0',1),
                                       ('round-001-review-repair-1-submission-2',1),
                                       ('round-001-review-repair-1-submission-0',0)])
def test_sealed_stage_name_cannot_exceed_frozen_retry_repair_caps(tmp_path,name,repairs):
    folder,config,_,_,_=provenance_fixture(tmp_path,stage_name=name,repairs=repairs)
    with pytest.raises(ValueError,match='exceeds frozen'):
        release.original_model_submissions(folder,'round-001',verify_events(folder),config)


def test_arbitrary_other_stage_cannot_supply_generated_candidate(tmp_path):
    folder,config,_,initial,_=provenance_fixture(tmp_path,stage_name='round-001-untrusted-submission-0')
    assert [item[0] for item in release.original_model_submissions(folder,'round-001',verify_events(folder),config)]==[initial.resolve()]


def test_source_outside_the_completed_stage_is_rejected(tmp_path):
    folder,config,_,_,_=provenance_fixture(tmp_path,outside=True)
    with pytest.raises(ValueError,match='outside its sealed stage'):
        release.original_model_submissions(folder,'round-001',verify_events(folder),config)


def test_receipt_edit_does_not_bypass_event_binding(tmp_path):
    folder,config,_,_,_=provenance_fixture(tmp_path)
    path=folder/'stages/round-001-review-repair-1-submission-0/complete.json'
    document=read_json(path); document['unsealed_edit']=True; write_json(path,document)
    with pytest.raises(ValueError,match='receipt differs from sealed'):
        release.original_model_submissions(folder,'round-001',verify_events(folder),config)


@pytest.mark.parametrize('name', ['real-inputs', 'round-001-development', 'round-001-qualification-panel',
    'round-001-qualification', 'round-001-real', 'round-001-semantics', 'round-001-ambiguity',
    'round-001-replay-empirical_nb', 'round-001-replay-empirical_resample', 'round-001-replay-real'])
def test_every_release_evidence_stage_requires_its_own_event_pair(tmp_path,name):
    from bioalgo.copykat_release_scope import sealed_stage_receipt
    seal=CampaignSeal(tmp_path)
    seal.create({},[])
    Journal(tmp_path/'stages').stage(name,{},lambda _: {'status':'passed'})
    with pytest.raises(ValueError,match='unique ordered sealed stage events'):
        sealed_stage_receipt(tmp_path,name,verify_events(tmp_path))


@pytest.mark.parametrize('order', ['completion_first','duplicate_start','duplicate_completion'])
def test_release_stage_pair_must_be_unique_and_ordered(tmp_path,order):
    from bioalgo.copykat_release_scope import sealed_stage_receipt
    seal=CampaignSeal(tmp_path)
    seal.create({},[])
    Journal(tmp_path/'stages').stage('fixture',{},lambda _: {'status':'passed'})
    completed={'name':'fixture','receipt_sha256':sha256(tmp_path/'stages/fixture/complete.json')}
    if order=='completion_first':
        seal.append('stage_completed',completed)
        seal.append('stage_started',{'name':'fixture'})
    else:
        seal.append('stage_started',{'name':'fixture'})
        seal.append('stage_completed',completed)
        seal.append('stage_started' if order=='duplicate_start' else 'stage_completed',
                    {'name':'fixture'} if order=='duplicate_start' else completed)
    with pytest.raises(ValueError,match='unique ordered sealed stage events'):
        sealed_stage_receipt(tmp_path,'fixture',verify_events(tmp_path))


def test_release_replay_receipt_cannot_change_while_artifact_hashes_still_match(tmp_path):
    from bioalgo.copykat_release_scope import sealed_stage_receipt
    seal=CampaignSeal(tmp_path)
    seal.create({},[])
    name='round-001-replay-real'
    seal.append('stage_started',{'name':name})
    Journal(tmp_path/'stages').stage(name,{},lambda _: {'prediction':'original'})
    path=tmp_path/'stages'/name/'complete.json'
    seal.append('stage_completed',{'name':name,'receipt_sha256':sha256(path)})
    receipt=read_json(path)
    receipt['result']['prediction']='other'
    write_json(path,receipt)
    with pytest.raises(ValueError,match='receipt differs from sealed completion'):
        sealed_stage_receipt(tmp_path,name,verify_events(tmp_path))


def test_shorter_actual_timeout_reaches_original_strict_application_checker(monkeypatch):
    original_inputs={'candidate':{'code_sha256':'fixture'},'image':'sha256:fixture',
                     'execution_limits':{'memory_limit':'6g','cpu_limit':2},'timeout_seconds':600,
                     'observation_manifest':{'sha256':'input'}}
    app={'job':{'spec':{'timeout':39}}}
    seen=[]
    monkeypatch.setattr(release,'check_application',lambda a,i:seen.append((a,i)))
    release.check_bounded_application(app,original_inputs)
    assert seen==[(app,{**original_inputs,'timeout_seconds':39})]
    assert original_inputs['timeout_seconds']==600


@pytest.mark.parametrize('timeout',[None,True,0,-1,601,float('inf'),float('nan')])
def test_invalid_or_expanded_actual_timeout_is_rejected_before_application_check(monkeypatch,timeout):
    monkeypatch.setattr(release,'check_application',lambda *a:pytest.fail('Invalid timeout was delegated'))
    with pytest.raises(ValueError,match='bounded by frozen'):
        release.check_bounded_application({'job':{'spec':{'timeout':timeout}}},{'timeout_seconds':600})


def test_job_fingerprint_failure_is_not_suppressed_for_shortened_timeout(monkeypatch):
    def strict(app,inputs):
        assert inputs['timeout_seconds']==30
        raise ValueError('Release verification job fingerprint mismatch')
    monkeypatch.setattr(release,'check_application',strict)
    with pytest.raises(ValueError,match='fingerprint mismatch'):
        release.check_bounded_application({'job':{'spec':{'timeout':30}}},{'timeout_seconds':600})


def test_actual_array_job_receipts_keep_all_original_identity_checks(tmp_path):
    from test_autonomous_release_verification import observation, application
    from bioalgo.autonomous_release import bound_file
    code=tmp_path/'candidate.py'; code.write_text('# fixture, never executed\n')
    candidate={'id':'fixture','code_artifact':str(code),'code_sha256':sha256(code),
               'origin':'runtime_api_generated','arguments':[],'io_contract':'npz_v1'}
    image='sha256:'+'a'*64
    limits={'cpu_limit':2,'memory_limit':'6g'}
    obs=observation(tmp_path/'observation')
    app=application(obs,candidate,tmp_path/'app',image=image,timeout=30,execution_limits=limits)
    inputs={'candidate':candidate,'image':image,'execution_limits':limits,'timeout_seconds':600,
            'observation_manifest':bound_file(obs)}
    raw=release.check_bounded_application(app,inputs)
    assert raw.is_file()
    # A changed timeout cannot use the relaxed upper-bound check to evade the
    # exact job fingerprint / saved receipt binding in the original validator.
    app['job']['spec']['timeout']=31
    with pytest.raises(ValueError,match='fingerprint mismatch'):
        release.check_bounded_application(app,inputs)
