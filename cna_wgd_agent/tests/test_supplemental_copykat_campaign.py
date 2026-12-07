"""Supplemental baseline controller contract; mocked jobs, no scientific search."""
from copy import deepcopy
from pathlib import Path
import json
import pytest
from bioalgo import copykat_campaign as campaign
from bioalgo.supplemental_copykat import POLICY
from bioalgo.util import write_json,read_json,sha256
from test_copykat_campaign_flow import framework
from test_copykat_multimodal_campaign import multimodal
from test_supplemental_campaign_flow import supplemental


@pytest.fixture
def baseline(supplemental,monkeypatch):
    f=supplemental
    path=write_json(f.root/'baseline.json',{'fixture':'frozen official reference only'})
    f.config['supplemental_real']['copykat_baseline']='baseline.json'
    f.baseline_options={'passed':True,'change_recompute':False,'invalid':False}
    f.baseline_scores=[];f.baseline_prepared=[]
    def validate(manifest,prepared=None):
        if f.baseline_options['invalid']:raise ValueError('Invalid frozen CopyKAT baseline')
        assert Path(manifest)==path
        return {'baseline_digest':'c'*64},[]
    def prepare(root,prepared,manifest):
        validate(manifest,prepared);f.baseline_prepared.append(deepcopy(prepared))
        return {'manifest':campaign.bound_file(path),'baseline_digest':'c'*64,'policy':deepcopy(POLICY)}
    def score(root,prepared,saved,manifest,output):
        validate(manifest,prepared)
        f.baseline_scores.append({'candidate':deepcopy(saved['candidate']),'output':str(output)})
        changed=f.baseline_options['change_recompute'] and str(output).endswith('/copykat')
        passed=f.baseline_options['passed']
        result={'passed':passed,'checks':{'coverage':True,'mean_noninferiority':passed},
            'patient_metrics':[{'patient_id':'FixtureHCC','delta':{'PCC':.01 if changed else .0}}],
            'mean_deltas':{'PCC':.0,'Macro_AUC':.0},'policy':deepcopy(POLICY),
            'baseline_digest':'c'*64,'HOST_ONLY_BASELINE_PATH':str(path),'regions':[{'HOST_ONLY_DNA':[9,4]}]}
        write_json(Path(output)/'result.json',result);return result
    monkeypatch.setattr(campaign,'validate_supplemental_copykat',validate)
    monkeypatch.setattr(campaign,'prepare_supplemental_copykat',prepare)
    monkeypatch.setattr(campaign,'score_supplemental_copykat',score)
    return f


@pytest.mark.parametrize('multimodal',['cohort'],indirect=True)
def test_baseline_pass_is_gated_and_independently_recomputed(baseline):
    f=baseline;result=campaign.run_campaign(f.root,f.config,'baseline-pass')
    assert result['status']=='qualified',result
    assert len(f.baseline_prepared)==1
    assert [r['candidate']['id'] for r in f.baseline_scores]==['seed','round-001','round-002','round-002']
    folder=f.root/'runs/baseline-pass'
    feedback=read_json(folder/'round-002-feedback.json')
    assert feedback['supplemental_copykat']['passed']
    assert feedback['gates']['checks']['supplemental_copykat_mean_noninferiority']
    for item in f.model_inputs:
        assert 'HOST_ONLY_BASELINE_PATH' not in json.dumps(item)
        assert 'HOST_ONLY_DNA' not in json.dumps(item)
    contract=next(i for i in f.model_inputs if i['role']=='developer')['files']['development_task.md']
    assert 'five equally weighted patient means' in contract
    assert 'adds no accuracy or 95-percent coverage threshold' not in contract
    qualification=read_json(Path(result['release']).parent/'qualification.json')
    assert qualification['supplemental_recomputed_evidence']['supplemental_copykat']['passed']
    final_capture=f.supplemental_report_calls[-1]
    assert final_capture['measured']['candidate']==f.supplemental_calls[-1]
    assert final_capture['comparison']['baseline_digest']==final_capture['baseline']['baseline_digest']
    assert final_capture['comparison']['passed'] is True


@pytest.mark.parametrize('multimodal',['cohort'],indirect=True)
def test_baseline_scientific_failure_blocks_qualification(baseline):
    f=baseline;f.baseline_options['passed']=False
    result=campaign.run_campaign(f.root,f.config,'baseline-fail')
    assert result['status']=='not_qualified',result
    assert not f.replays and not f.supplemental_recomputations
    feedback=read_json(f.root/'runs/baseline-fail/round-002-feedback.json')
    assert not feedback['gates']['qualified']
    assert not feedback['gates']['checks']['supplemental_copykat_mean_noninferiority']
    assert not feedback['supplemental_complete']


def test_baseline_recompute_mismatch_rejects_release(baseline):
    f=baseline;f.baseline_options['change_recompute']=True
    result=campaign.run_campaign(f.root,f.config,'baseline-drift')
    assert result['status']=='blocked',result
    assert 'Supplemental CopyKAT recomputation differs' in json.dumps(result)
    assert not f.replays and f.supplemental_recomputations


def test_bad_baseline_rejected_before_any_model_work(baseline):
    f=baseline;f.baseline_options['invalid']=True
    with pytest.raises(ValueError,match='Invalid frozen CopyKAT'):campaign.run_campaign(f.root,f.config,'baseline-invalid')
    assert not f.roles and not f.baseline_scores
