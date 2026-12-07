"""Controller integration fixtures; no biological, model or Docker execution."""
from copy import deepcopy
from pathlib import Path
import json

import pytest

from bioalgo import copykat_campaign as campaign
from bioalgo.campaign_feedback import decision_summary, parent_decision_summary
from bioalgo.campaign_decision_facts import decision_facts
from bioalgo.planning_evidence import (acceptance_state, planning_evidence_files, load_evidence_registry,
                                      render_experiment_evidence)
from bioalgo.autonomy_seal import verify_events
from bioalgo.copykat_cohort import cohort_policy
from bioalgo.copykat_campaign_runtime import search_merit
from bioalgo.experiment_manager import CandidateArchive
from bioalgo.supplemental_real import SCOPE
from bioalgo.util import read_json, write_json, sha256
from test_copykat_campaign_flow import framework
from test_copykat_multimodal_campaign import multimodal


def public_summary(candidate, *, complete=True):
    return {'status':'completed' if complete else 'partial','scope':SCOPE,
        'prepared_sha256':'f'*64,'candidate_sha256':candidate['code_sha256'],
        'independent_patient_count':1,'planned_regions':2,
        'qualification_policy_changed':False,'held_out_validation':False,
        'regions':[{'dataset_id':name,'patient_id':'FixtureHCC','section_id':name,'partition':'development',
            'status':'completed','scoring_status':'completed' if complete else 'undefined_metrics',
            'metrics':[{'Method':'Candidate','Metric':'PCC','Value':-.25}],
            'callability':{'n_callable':2,'n_entries':100,'performance_comparison_eligible':True},
            'full_input_call_fraction':.02,
            'profile_coverage':{'spots_eligible':1,'genes_total':100,'genes_retained':2,'minimum_call_fraction':1.0},
            'common_bins':1,'truth_bins':12,'common_truth_coverage':1/12,
            'resource_measurement_available':True,
            'spatial_coordinate_audit':{'status':'passed','planned_probes':2,'passed_probes':2}}
            for name in ('L','T')]}


@pytest.fixture
def supplemental(multimodal, monkeypatch):
    f=multimodal
    protocol=write_json(f.root/'supplemental.json',{'fixture':'source protocol remains immutable'})
    truth=write_json(f.root/'HOST_ONLY_DNA.json',{'HOST_ONLY_TRUTH_VALUES':[81,42]})
    f.config['supplemental_real']={'protocol':'supplemental.json','maximum_dense_entries':160_000_000,
        'candidate_execution_limits':{'memory_limit':'16g','cpu_limit':2},'candidate_timeout_seconds':1800}
    f.supplemental_options={'complete':True,'verification':'verified'}
    f.supplemental_calls=[]; f.supplemental_recomputations=[]; f.model_inputs=[]
    def prepare(root, source, output, **kwargs):
        derived=write_json(Path(output)/'derived.json',{'fixture':'all counts; no biological claim'})
        result={'source_protocol':campaign.bound_file(protocol),'prepared_sha256':'f'*64,'scope':SCOPE,
            'maximum_entries':kwargs['maximum_entries'],'limits':kwargs['limits'],'timeout':kwargs['timeout'],
            'image':kwargs['image'],'cases':[{'id':'L'},{'id':'T'}],'independent_patient_count':1,
            'files':{str(p):sha256(p) for p in (protocol,truth,derived)}}
        write_json(Path(output)/'prepared.json',result)
        return result
    def files(prepared):
        for path,digest in prepared['files'].items():
            if sha256(path)!=digest: raise ValueError('Fixture supplemental source changed')
        return prepared['files']
    def evaluate(root, prepared, candidate, output, **kwargs):
        files(prepared)
        assert sha256(candidate['code_artifact'])==candidate['code_sha256']
        f.supplemental_calls.append(deepcopy(candidate))
        summary=public_summary(candidate,complete=f.supplemental_options['complete'])
        result={'status':summary['status'],'summary':summary,'candidate':deepcopy(candidate),
            'prepared_sha256':prepared['prepared_sha256'],
            'HOST_ONLY_PATH':str(truth),'HOST_ONLY_TRUTH_VALUES':[81,42]}
        write_json(Path(output)/'result.json',result)
        return result
    def recompute(root, prepared, candidate, saved, output):
        files(prepared)
        assert saved['candidate']==candidate
        assert saved['prepared_sha256']==prepared['prepared_sha256']
        f.supplemental_recomputations.append(deepcopy(candidate))
        result={'status':f.supplemental_options['verification'],'candidate':deepcopy(candidate),
            'summary':deepcopy(saved['summary']),'fixture':'recomputation mocked; no scientific result'}
        write_json(Path(output)/'result.json',result)
        return result
    monkeypatch.setattr(campaign,'prepare_supplemental_real',prepare)
    monkeypatch.setattr(campaign,'supplemental_files',files)
    monkeypatch.setattr(campaign,'evaluate_supplemental_real',evaluate)
    monkeypatch.setattr(campaign,'recompute_supplemental_real',recompute)
    from bioalgo import supplemental_visualization
    f.supplemental_report_calls=[]
    def report_cases(prepared, measured=None, comparison=None, baseline=None, *, candidate_sha256=None):
        # This controller fixture mocks scientific artifacts; the real adapter is
        # separately tested against hash-bound manifests and metrics.
        f.supplemental_report_calls.append({'measured':deepcopy(measured),
            'comparison':deepcopy(comparison),'baseline':deepcopy(baseline),
            'candidate_sha256':candidate_sha256})
        if measured:
            assert measured['candidate']['code_sha256']==candidate_sha256
        return [{'id':'supplemental-fixture','data_group':'supplemental_real',
                 'measurement_status':'completed' if measured else 'not_measured'}]
    monkeypatch.setattr(supplemental_visualization,'supplemental_report_cases',report_cases)
    original=campaign.DeepAgentsWorker.run
    def worker(self,role,prompt,*args,**kwargs):
        f.model_inputs.append({'role':role,'prompt':prompt,'files':deepcopy(kwargs.get('initial_files') or {})})
        return original(self,role,prompt,*args,**kwargs)
    monkeypatch.setattr(campaign.DeepAgentsWorker,'run',worker)
    return f


@pytest.mark.parametrize('multimodal',['cohort'],indirect=True)
def test_exact_candidate_feedback_archive_and_independent_release(supplemental):
    f=supplemental
    result=campaign.run_campaign(f.root,f.config,'supplemental-complete')
    assert result['status']=='qualified',result
    assert [candidate['id'] for candidate in f.supplemental_calls]==['seed','round-001','round-002']
    assert f.supplemental_recomputations==[f.supplemental_calls[-1]]
    assert len(f.replays)==24  # The fixed original simulation/reference-free/H&E inventory.
    folder=f.root/'runs/supplemental-complete'
    records=CandidateArchive(folder/'archive').records()
    for record in records:
        candidate=next(c for c in f.supplemental_calls if c['id']==record['id'])
        feedback=campaign.archived_measurement_feedback(record)
        assert feedback['supplemental_real_development']==public_summary(candidate)
        assert record['summary']['supplemental_real_development']==public_summary(candidate)
        assert record['summary']['supplemental_complete'] is True
        assert record['code']['sha256']==candidate['code_sha256']
        assert record['summary']['merit']==list(search_merit(feedback['gates']))
        assert feedback['gates']['policy']==cohort_policy()
    for item in f.model_inputs:
        text=json.dumps(item)
        assert 'HOST_ONLY_' not in text
        if item['role'] in {'experiment_manager','developer','performance_analyst'}:
            assert 'supplemental_real_development' in text
    developer=next(item for item in f.model_inputs if item['role']=='developer')
    assert 'Honor spatial_valid_mask' in developer['files']['development_task.md']
    assert 'adds no accuracy or 95-percent coverage threshold' in developer['files']['development_task.md']
    assert developer['files']['parent_feedback.json']
    events=verify_events(folder)
    frozen=next(e['payload'] for e in events if e['event']=='supplemental_real_frozen')
    assert str(f.root/'HOST_ONLY_DNA.json') in frozen['files']
    qualification=read_json(Path(result['release']).parent/'qualification.json')
    assert qualification['supplemental_recomputed_evidence']['status']=='verified'
    assert read_json(result['release'])['policy']==cohort_policy()
    assert f.config['supplemental_real']['maximum_dense_entries']==160_000_000
    assert len(f.supplemental_report_calls)==4
    assert all(call['baseline'] is None for call in f.supplemental_report_calls)
    final_capture=f.supplemental_report_calls[-1]
    assert final_capture['measured']['candidate']==f.supplemental_calls[-1]
    assert final_capture['candidate_sha256']==f.supplemental_calls[-1]['code_sha256']
    supplemental_rows=[row for row in f.render_calls[-1]['real_cases'] if row.get('data_group')=='supplemental_real']
    assert supplemental_rows==[{'id':'supplemental-fixture','data_group':'supplemental_real',
        'measurement_status':'completed','measurement_phase':'development'}]
    assert 'maximum_dense_entries' not in f.config  # Primary still defaults to 80M.


@pytest.mark.parametrize('multimodal',['cohort'],indirect=True)
def test_incomplete_supplemental_prevents_release_without_changing_primary_gates(supplemental):
    f=supplemental; f.supplemental_options['complete']=False
    result=campaign.run_campaign(f.root,f.config,'supplemental-incomplete')
    assert result['status']=='not_qualified',result
    assert not f.replays and not f.supplemental_recomputations
    folder=f.root/'runs/supplemental-incomplete'
    feedback=read_json(folder/'round-002-feedback.json')
    assert feedback['gates']['qualified'] is True  # Prespecified scientific assessment is unchanged.
    assert feedback['supplemental_complete'] is False
    facts=decision_facts(feedback)
    targets=acceptance_state(facts)['failed_or_unknown_targets']
    assert {'pointer':'/supplemental_complete','value':False} in targets
    assert '/checks/supplemental_complete' not in {item['pointer'] for item in targets}
    assert not (folder/'stages/round-002-qualification').exists()
    assert not list(folder.glob('*delivery'))


def test_supplemental_recompute_failure_cannot_release(supplemental):
    f=supplemental; f.supplemental_options['verification']='partial'
    result=campaign.run_campaign(f.root,f.config,'supplemental-recompute-rejected')
    assert result['status']=='not_qualified',result
    assert not f.replays and len(f.supplemental_recomputations)==1
    feedback=read_json(f.root/'runs/supplemental-recompute-rejected/round-002-feedback.json')
    assert feedback['supplemental_release_evidence_rejected']
    assert feedback['consumed_validation']['gates']['qualified'] is False


def test_changed_sealed_supplemental_receipt_is_not_trusted(supplemental):
    f=supplemental
    result=campaign.run_campaign(f.root,f.config,'supplemental-receipt')
    assert result['status']=='qualified',result
    folder=f.root/'runs/supplemental-receipt'
    path=folder/'stages/round-002-supplemental-real/complete.json'
    value=read_json(path); value['result']['summary']['planned_regions']=1; write_json(path,value)
    with pytest.raises(ValueError):
        campaign.verify_supplemental_campaign_evidence(f.root,folder,'round-002',f.supplemental_calls[-1],folder/'new-check')
    assert len(f.supplemental_recomputations)==1


def test_contract_failure_skips_supplemental_as_explicit_unmeasured(supplemental,monkeypatch):
    f=supplemental
    monkeypatch.setattr(campaign,'audit_semantics',lambda *a,**k:{'status':'failed','checks':{'mask':False}})
    result=campaign.run_campaign(f.root,f.config,'supplemental-contract-failure')
    assert result['status']=='not_qualified',result
    assert not f.supplemental_calls
    feedback=read_json(f.root/'runs/supplemental-contract-failure/seed/feedback.json')
    assert feedback['supplemental_real_development']['status']=='not_measured'
    assert feedback['supplemental_complete'] is False
    assert 'supplemental_real_development' in feedback['measurement_scope']['not_measured']


@pytest.mark.parametrize('change',[
    {'research_synthesis':'old-bound-synthesis.json'},
    {'supplemental_real':{'protocol':'supplemental.json','maximum_dense_entries':True}},
    {'supplemental_real':{'protocol':'supplemental.json','maximum_dense_entries':0}},
    {'supplemental_real':{'protocol':'supplemental.json','candidate_timeout_seconds':59}},
    {'supplemental_real':{'protocol':'supplemental.json','unknown_option':1}},
])
def test_new_contract_rejects_stale_research_or_invalid_resources_before_work(supplemental,change):
    f=supplemental; f.config.update(change)
    with pytest.raises(ValueError):
        campaign.run_campaign(f.root,f.config,'supplemental-invalid')
    assert not f.roles and not f.supplemental_calls
    assert not (f.root/'runs/supplemental-invalid').exists()


def test_supplemental_facts_and_previews_preserve_metrics_but_not_host_artifacts():
    candidate={'code_sha256':'a'*64}
    supplemental=public_summary(candidate,complete=False)
    supplemental['HOST_ONLY_PATH']='/private/DNA.json'
    supplemental['regions'][0]['HOST_ONLY_TRUTH']=[17,42]
    feedback={'measurement_identity':{'candidate_id':'seed','parent_id':None,'code_sha256':'a'*64},
        'gates':{'qualified':True,'checks':{'fixed_primary_gate':True}},
        'supplemental_real_development':supplemental,'supplemental_complete':False}
    facts=decision_facts(feedback)
    assert 'HOST_ONLY' not in json.dumps(facts)
    assert facts['supplemental_real_development']['regions'][0]['metrics'][0]['Value']==-.25
    assert facts['supplemental_complete'] is False
    for preview in (decision_summary(feedback),parent_decision_summary(campaign.supplemental_feedback_fields(feedback))):
        assert json.loads(preview)['supplemental_complete'] is False
        assert json.loads(preview)['supplemental_real_development']['regions'][0]['full_input_call_fraction']==.02
    records=[{'id':'seed','parent_id':None,'code':{'sha256':'a'*64},'correctness':'passed'}]
    files=planning_evidence_files(records,lambda _:feedback)
    registry=load_evidence_registry(files,[{'id':'seed','code_sha256':'a'*64}])
    assert registry['seed']['facts']['checks']=={'fixed_primary_gate':True}
    assert {'pointer':'/supplemental_complete','value':False} in registry['seed']['acceptance']['failed_or_unknown_targets']
    ref={'scope':'selected_parent','candidate_id':'seed','code_sha256':'a'*64,
         'pointer':'/supplemental_complete','claimed_value':False}
    metric=dict(ref,pointer='/supplemental_real_development/regions/0/metrics/0/Value',claimed_value=-.25)
    rendered=render_experiment_evidence({'parent_id':'seed'},[metric],[ref],registry)
    assert rendered['evidence_refs'][0]['value']==-.25
    assert rendered['target_checks'][0]['pointer']=='/supplemental_complete'
    with pytest.raises(ValueError,match='requires a failed/unknown target'):
        render_experiment_evidence({'parent_id':'seed'},[metric],[],registry)


def test_larger_prospective_full_matrix_budget_does_not_change_primary_budget():
    config={'maximum_dense_entries':80_000_000,'candidate_execution_limits':{'memory_limit':'6g','cpu_limit':2},
        'supplemental_real':{'protocol':'supplemental.json','maximum_dense_entries':320_000_000,
            'candidate_execution_limits':{'memory_limit':'16g','cpu_limit':2}}}
    before=deepcopy(config)
    resolved=campaign.supplemental_configuration(config,multimodal=True)
    assert resolved['maximum_dense_entries']==320_000_000
    assert resolved['candidate_execution_limits']=={'memory_limit':'16g','cpu_limit':2}
    assert config==before


def test_nine_supplemental_region_preview_retains_four_patient_failed_gate_diagnostics():
    feedback=read_json(Path(__file__).parent/'fixtures/cohort_feedback_four_patient_failures.json')
    supplement=public_summary({'code_sha256':'b'*64})
    supplement['regions']=[dict(deepcopy(supplement['regions'][0]),dataset_id='region-'+str(i)) for i in range(9)]
    supplement['planned_regions']=9; supplement['independent_patient_count']=5
    feedback.update(supplemental_real_development=supplement,supplemental_complete=True)
    before=deepcopy(feedback)
    preview=json.loads(decision_summary(feedback))
    assert preview['gates']['checks']==feedback['gates']['checks']
    from test_campaign_feedback import _restore_preview
    assert _restore_preview(preview, feedback)['supplemental_real_development']==supplement
    parent={'gate_checks':feedback['gates']['checks'],'per_seed':feedback['gates']['per_seed'],
        'real':feedback['real_public_selection'],**campaign.supplemental_feedback_fields(feedback)}
    assert _restore_preview(json.loads(parent_decision_summary(parent)), parent)['supplemental_real_development']==supplement
    assert feedback==before
