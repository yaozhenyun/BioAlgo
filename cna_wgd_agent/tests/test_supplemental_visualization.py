import copy
import json
from pathlib import Path
import pytest
from bioalgo.util import sha256
from bioalgo.supplemental_visualization import supplemental_report_cases

def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return {'path': str(path), 'sha256': sha256(path)}

def fixture(tmp_path):
    # Match the persisted evaluator's actual result shape, including common-domain
    # verification, patient membership and the exact frozen baseline binding.
    prepared = {'prepared_sha256':'prep', 'cases':[{'id':'region','patient_id':'patient','section_id':'region','observation':'observation.json'}]}
    application=save(tmp_path/'application.json', {'status':'completed','candidate_sha256':'code','prediction':'prediction.json'})
    score=save(tmp_path/'score/result.json', {'status':'completed','task':'cna_profile','bin_size':100000})
    (tmp_path/'score/aligned_cn.tsv').write_text('Chromosome\tStart\tEnd\tGT_Score\tCandidate_CN_Score\n1\t0\t10\t2\t0.1\n')
    measured={'status':'completed','prepared_sha256':'prep','candidate':{'id':'seed','code_sha256':'code'},'rows':[{'dataset_id':'region','application':application,'score':score,
        'summary':{'status':'completed','scoring_status':'completed','patient_id':'patient','section_id':'region',
        'full_input_call_fraction':.9,'callability':{'n_entries':100,'n_callable':90},
        'metrics':[{'Method':'Candidate','Metric':'PCC','Value':.123}]}}]}
    region=save(tmp_path/'frozen/region.json', {'dataset_id':'region','patient_id':'patient','section_id':'region',
        'official_raw':{'path':'raw.tsv','sha256':'raw-hash'}})
    manifest=save(tmp_path/'frozen/manifest.json', {'baseline_digest':'fixed','regions':[region]})
    candidate={'PCC':.321,'Gain_AUC':.6,'Loss_AUC':.8,'Macro_AUC':.7}
    fixed={'PCC':.456,'Gain_AUC':.7,'Loss_AUC':.9,'Macro_AUC':.8}
    comparison={'prepared_sha256':'prep','candidate_sha256':'code','baseline_digest':'fixed','baseline_manifest':manifest,
        'regions':[{'dataset_id':'region','patient_id':'patient','section_id':'region','status':'completed',
        'fixed_domain_verified':True,'domain_coverage':1.0,'candidate':copy.deepcopy(candidate),
        'CopyKAT':copy.deepcopy(fixed),'full_coverage':.9}],
        'patient_metrics':[{'patient_id':'patient','regions':['region'],'candidate':copy.deepcopy(candidate),'CopyKAT':copy.deepcopy(fixed)}]}
    return prepared, measured, comparison, {'manifest':manifest,'baseline_digest':'fixed'}

def test_existing_supplemental_evidence_is_wired_without_conflating_domains(tmp_path):
    prepared, measured, comparison, baseline=fixture(tmp_path)
    cases=supplemental_report_cases(prepared, measured, comparison, baseline, candidate_sha256='code')
    region, patient=cases
    assert region['metrics']['candidate']['PCC']==.321
    assert region['profile_metrics']['PCC']==.123
    assert 'differs' in region['dna_domain_description']
    assert 'identical bins' in region['metric_domain_description']
    assert region['baseline_raw']=={'path':'raw.tsv','sha256':'raw-hash'}
    assert region['aligned_cn_binding']['sha256']==sha256(region['aligned_cn_tsv'])
    assert region['metrics']['callability']['n_entries']==100
    assert patient['metrics_only'] and patient['patient_aggregate']
    assert region['status'] == patient['status'] == 'completed'
    assert 'aligned_cn_tsv' not in patient and 'prediction' not in patient

def test_unmeasured_regions_are_explicit_not_zero_scores(tmp_path):
    prepared, _, _, baseline=fixture(tmp_path)
    row=supplemental_report_cases(prepared, baseline=baseline, candidate_sha256='code')[0]
    assert row['status']=='not_measured' and row['prediction'] is None
    assert row['metrics']['candidate']=={} and row['aligned_cn_tsv'] is None

def test_rejects_foreign_candidate_prepared_identity_and_changed_receipt(tmp_path):
    prepared, measured, comparison, baseline=fixture(tmp_path)
    with pytest.raises(ValueError): supplemental_report_cases(prepared, measured, comparison, baseline, candidate_sha256='other')
    with pytest.raises(ValueError): supplemental_report_cases(dict(prepared,prepared_sha256='other'), measured, comparison, baseline, candidate_sha256='code')
    Path(measured['rows'][0]['application']['path']).write_text('{}')
    with pytest.raises(ValueError): supplemental_report_cases(prepared, measured, comparison, baseline, candidate_sha256='code')

def test_changed_frozen_manifest_fails_closed(tmp_path):
    prepared, measured, comparison, baseline=fixture(tmp_path)
    Path(baseline['manifest']['path']).write_text('{}')
    with pytest.raises(ValueError): supplemental_report_cases(prepared, measured, comparison, baseline, candidate_sha256='code')


@pytest.mark.parametrize('fault', ['digest', 'manifest_hash', 'manifest_path', 'absent_binding', 'absent_digest', 'absent_baseline'])
def test_comparison_and_display_must_bind_the_same_baseline(tmp_path, fault):
    prepared, measured, comparison, baseline=fixture(tmp_path)
    comparison=copy.deepcopy(comparison)
    if fault == 'digest': comparison['baseline_digest']='another-baseline'
    elif fault == 'manifest_hash': comparison['baseline_manifest']['sha256']='another-content'
    elif fault == 'manifest_path': comparison['baseline_manifest']['path']=str(tmp_path/'other-manifest.json')
    elif fault == 'absent_binding': del comparison['baseline_manifest']
    elif fault == 'absent_digest': del comparison['baseline_digest']
    else: baseline=None
    with pytest.raises(ValueError, match='comparison and display baseline bindings differ'):
        supplemental_report_cases(prepared, measured, comparison, baseline, candidate_sha256='code')


def test_candidate_only_report_does_not_require_a_copykat_baseline(tmp_path):
    prepared, measured, _, _=fixture(tmp_path)
    row,=supplemental_report_cases(prepared, measured, candidate_sha256='code')
    assert row['status']=='completed' and row['metrics']['candidate']=={'PCC':.123}
    assert row['metrics']['CopyKAT']=={} and row['baseline_raw'] is None
    assert 'no common-domain CopyKAT comparison' in row['metric_domain_description']


def test_failed_common_comparison_keeps_own_domain_evidence_but_marks_failure(tmp_path):
    prepared, measured, comparison, baseline=fixture(tmp_path)
    comparison['regions'][0]={'dataset_id':'region','patient_id':'patient','section_id':'region',
        'status':'failed','error_type':'ValueError','error':'Incomplete supplemental application'}
    for method in ('candidate','CopyKAT'):
        comparison['patient_metrics'][0][method]={key:None for key in ('PCC','Gain_AUC','Loss_AUC','Macro_AUC')}
    original=copy.deepcopy((prepared,measured,comparison,baseline))
    region, patient=supplemental_report_cases(prepared, measured, comparison, baseline, candidate_sha256='code')
    assert region['status']=='failed' and patient['status']=='incomplete'
    assert 'candidate' not in region['metrics'] and 'CopyKAT' not in region['metrics']
    assert region['profile_metrics']=={'PCC':.123} and region['prediction']=='prediction.json'
    assert region['aligned_cn_tsv'] and region['baseline_raw']
    assert 'not verified' in region['metric_domain_description']
    assert 'identical bins.' not in region['metric_domain_description']
    assert all(value is None for value in patient['metrics']['candidate'].values())
    assert 'not imputed' in patient['metric_domain_description']
    assert (prepared,measured,comparison,baseline)==original


def test_absent_common_region_does_not_substitute_own_domain_scores(tmp_path):
    prepared, measured, comparison, baseline=fixture(tmp_path)
    comparison['regions']=[]
    region, patient=supplemental_report_cases(prepared, measured, comparison, baseline, candidate_sha256='code')
    assert region['status']=='not_measured' and patient['status']=='incomplete'
    assert region['metrics']['candidate']=={} and region['metrics']['CopyKAT']=={}
    assert region['profile_metrics']['PCC']==.123
    assert 'not verified' in region['metric_domain_description']
    # Any existing patient numbers remain explicitly incomplete; no rescore.
    assert patient['metrics']['candidate']['PCC']==.321


@pytest.mark.parametrize('fault', ['domain_flag', 'domain_coverage', 'undefined_region_metric',
    'undefined_patient_metric', 'missing_member', 'extra_member', 'duplicate_member', 'missing_expected_region'])
def test_patient_completion_requires_verified_defined_metrics_for_every_expected_region(tmp_path, fault):
    prepared, measured, comparison, baseline=fixture(tmp_path)
    if fault=='domain_flag': comparison['regions'][0]['fixed_domain_verified']=False
    elif fault=='domain_coverage': comparison['regions'][0]['domain_coverage']=.5
    elif fault=='undefined_region_metric': comparison['regions'][0]['candidate']['Loss_AUC']=None
    elif fault=='undefined_patient_metric': comparison['patient_metrics'][0]['CopyKAT']['PCC']=None
    elif fault=='missing_member': comparison['patient_metrics'][0]['regions']=[]
    elif fault=='extra_member': comparison['patient_metrics'][0]['regions'].append('extra')
    elif fault=='duplicate_member': comparison['patient_metrics'][0]['regions'].append('region')
    else: prepared['cases'].append({'id':'second','patient_id':'patient','section_id':'second','observation':'second.json'})
    original=copy.deepcopy((prepared,measured,comparison,baseline))
    cases=supplemental_report_cases(prepared, measured, comparison, baseline, candidate_sha256='code')
    patient=cases[-1]
    assert patient['status']=='incomplete'
    assert patient['metrics']['candidate']==comparison['patient_metrics'][0]['candidate']
    assert patient['metrics']['CopyKAT']==comparison['patient_metrics'][0]['CopyKAT']
    assert (prepared,measured,comparison,baseline)==original
    if fault in ('domain_flag','domain_coverage'):
        assert cases[0]['status']=='incomplete' and 'not verified' in cases[0]['metric_domain_description']
    if fault=='undefined_region_metric':
        assert cases[0]['status']=='incomplete' and 'identical bins' in cases[0]['metric_domain_description']


def test_own_scoring_failure_is_not_reported_as_completed_execution(tmp_path):
    prepared, measured, _, baseline=fixture(tmp_path)
    measured['rows'][0]['summary']['scoring_status']='failed'
    row,=supplemental_report_cases(prepared, measured, baseline=baseline, candidate_sha256='code')
    assert row['status']=='failed'
