import json
from pathlib import Path

import numpy as np
import pytest

from bioalgo import clone_split_probe as fixture
from bioalgo import copykat_campaign as campaign
from bioalgo.util import sha256


def test_observation_has_a_reproducible_count_contrast_and_no_labels(tmp_path):
    left = fixture.write_observation(tmp_path/'one')
    right = fixture.write_observation(tmp_path/'two')
    assert left['observation_sha256'] == right['observation_sha256']
    manifest = Path(left['observation_manifest'])
    source = manifest.parent/'observations.npz'
    assert sha256(source) == json.loads(manifest.read_text())['arrays_sha256']
    with np.load(source, allow_pickle=False) as public:
        assert set(public.files) == {'counts','count_mask','chromosomes','starts','ends','spot_ids',
                                      'section_ids','gene_ids','coordinates','reference_mask'}
        chrom = public['chromosomes']
        counts = public['counts']
        ratio = counts[:,np.isin(chrom, ['3','4'])].mean(axis=1) / counts[:,np.isin(chrom, ['5','6'])].mean(axis=1)
        assert np.sum(ratio > 4) == np.sum(ratio < .25) == 36
        assert np.all((ratio[public['reference_mask']] > .8) & (ratio[public['reference_mask']] < 1.2))


def test_outputs_allow_relabeling_but_detect_member_reference_and_score_changes():
    a = dict(clone_labels=[-1,0,0,7], wgd_clone_ids=[0,7], wgd_score=[.3,np.nan], normal_reference_mask=[1,0,0,0])
    b = dict(clone_labels=[-1,10,10,2], wgd_clone_ids=[2,10], wgd_score=[np.nan,.3], normal_reference_mask=[1,0,0,0])
    def evidence(arr):
        return {**fixture.output_signatures(arr), 'input_sha256':'x', 'status':'completed', 'candidate_sha256':'a'}
    before = evidence(a)
    same = fixture.compare_seed(evidence(b), before)
    assert all(same[key] for key in ['partitions_equal_up_to_relabeling','reference_masks_equal','per_member_wgd_equal'])
    changed = fixture.compare_seed(evidence(dict(b,wgd_score=[.55,.3],normal_reference_mask=[0,0,0,0])), before)
    assert changed['partitions_equal_up_to_relabeling']
    assert changed['reference_masks_equal'] is changed['per_member_wgd_equal'] is False
    changed = fixture.compare_seed(evidence(dict(b,clone_labels=[-1,2,10,2])), before)
    assert changed['partitions_equal_up_to_relabeling'] is changed['per_member_wgd_equal'] is False
    assert fixture.compare_seed(dict(before,input_sha256='other'), before)['status'] == 'unpaired'
    partial = fixture.compare_seed(evidence({'clone_labels':[0,0,0,-1]}), before)
    assert partial['reference_masks_equal'] is partial['per_member_wgd_equal'] is None


@pytest.mark.parametrize('crash',[True,False])
def test_traceback_and_low_split_coverage_are_distinct(tmp_path, monkeypatch, crash):
    from contextlib import contextmanager
    from bioalgo import artifact_storage
    def apply(observation, candidate, output, **kwargs):
        out = Path(output)
        out.mkdir()
        (out/'application.json').write_text('{}')
        job = {'status':'failed' if crash else 'completed','exit_code':1 if crash else 0}
        if crash:
            log = out/'process.log'
            log.write_text("Traceback (most recent call last):\nAttributeError: tuple has no attribute extend")
            job['log_path'] = str(log)
        return {'status':job['status'],'job':job,'candidate_sha256':'source',
                'input_sha256':'input','observation_manifest_sha256':sha256(observation),'prediction':'unused'}
    @contextmanager
    def arrays(_):
        yield {}, {'clone_labels':np.zeros(96, int),'normal_reference_mask':np.zeros(96,bool),
                   'wgd_clone_ids':np.asarray([0]),'wgd_score':np.asarray([np.nan])}
    monkeypatch.setattr(campaign, 'apply_candidate', apply)
    monkeypatch.setattr(artifact_storage, 'open_array_manifest', arrays)
    def stage(name,inputs,run):
        out=tmp_path/name
        out.mkdir()
        return run(out)
    out = campaign.split_review_evidence({},stage=stage,name='review',image='image',limits={},timeout=10,round_deadline=None)
    if crash:
        assert out['status']=='failed' and 'AttributeError' in out['candidate_log_excerpt']
        assert 'multiple_groups_emitted' not in out
    else:
        assert out['status']=='completed' and out['return_code']==0 and out['emitted_groups']==1
        assert not out['multiple_groups_emitted'] and 'unverified' in out['development_feedback']
    assert out['truth_mounted'] is False


def test_review_file_is_additive_and_seed_comparison_is_parent_only(tmp_path,monkeypatch):
    class Deadline:
        def remaining(self): return 900
    observation = tmp_path/'manifest.json'
    observation.write_text('{}')
    panel = {'split':'development','cases':[dict(id=mode, seed=1,family='mock',split='development',
        stratum='distributional',wgd_regime='none',reference_mode=mode,pair_group='pair',
        observation_manifest=str(observation),observation_sha256=sha256(observation)) for mode in ['supplied','inferred']]}
    candidate={'io_contract':'npz_multimodal_v2'}
    monkeypatch.setattr(campaign, 'review_development_outputs', lambda candidate:{})
    monkeypatch.setattr(campaign,'review_execution_probe', lambda panel,candidate,out,**kwargs: {'status':'completed'})
    def stage(name,inputs,run):
        out=tmp_path/name
        out.mkdir()
        return run(out)
    def execute(parent_id, enable, name):
        return campaign.collect_review_execution_evidence(panel,candidate,stage=stage,review_name=name,
            image='image',limits={},timeout=10,round_deadline=Deadline(),folder=tmp_path,
            parent={'id':parent_id,'code':{'sha256':'source'}},split_probe=enable,seed_probe={'status':'not_run'})
    basic=execute(None,False,'basic')
    assert set(basic)=={'review_execution.json','review_execution_inferred.json'}
    new=execute(None,True,'fresh')
    assert set(new)==set(basic)|{'review_execution_split.json'}
    assert 'paired_seed' not in json.loads(new['review_execution_split.json'])
    parent=execute('seed',True,'parent')
    assert json.loads(parent['review_execution_split.json'])['paired_seed']=={'status':'unavailable'}


def test_short_deadline_does_not_start_new_job():
    class Deadline:
        def remaining(self): return 45
    r=campaign.split_review_evidence({},stage=None,name='unrun',image='image',limits={},timeout=60,round_deadline=Deadline())
    assert r['status']=='not_run'
