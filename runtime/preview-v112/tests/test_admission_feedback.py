from copy import deepcopy
from pathlib import Path
import json
from types import SimpleNamespace
from bioalgo import partition_specialist as ps

ROOT=Path('/opt/bioalgo/external_runs/cna_wgd_agent/studio-20261206T060822Z-5ddb1b03-denovo/stages')
def result(stage):
    return json.loads((ROOT/stage/'complete.json').read_bytes())['result']

def test_early_author_receives_case_check_on_positive_recovery_with_transcriptional_calls(monkeypatch):
    pilot=result('round-001-partition-module-3-scores')
    assert pilot['results']['supplied']['matched']==6 and pilot['results']['inferred']['matched']==9
    cases=[({'id':'dev'},'supplied')]
    monkeypatch.setattr(ps,'reserved_cases',lambda w,c:cases)
    assert ps.early_development_cases({'score':pilot},{},{},None)==cases
    assert ps.early_development_cases({'score':pilot},{},{},SimpleNamespace(remaining=lambda:0))==[]
    clean=deepcopy(pilot)
    for mode in ('supplied','inferred'):
        clean['results']['transcriptional_'+mode]['called']=0
    assert ps.early_development_cases({'score':clean},{},{},None)==[]

def test_feedback_reports_only_same_mode_complete_counted_losses_and_separate_negative_tissues():
    held=result('round-001-partition-module-selected-development-check')
    detail=ps.admission_feedback(held)
    assert set(detail['by_reference'])=={'supplied'}
    row=detail['by_reference']['supplied']
    loss=row['stage_comparisons']['linked_to_admitted']
    assert (loss['linked']['matched'],loss['admitted']['matched'],row['truth'])==(13,6,24)
    assert (row['transcriptional_false_calls'],row['transcriptional_tissues'])==(2,2)
    assert detail['source']==held['source_sha256']
    partial=deepcopy(held)
    partial['membership_stages']['supplied']['admitted']['cases']-=1
    changes=ps.admission_feedback(partial)['by_reference']['supplied']['stage_comparisons']
    assert 'linked_to_admitted' not in changes
    assert changes['linked_to_confirmed']['linked']['matched']==13
    assert changes['linked_to_confirmed']['confirmed']['matched']==6
    assert ps.admission_feedback(result('round-001-partition-module-3-scores')) is None

def test_exact_clone_transitions_match_archived_native_outputs():
    from collections import Counter
    import numpy as np
    pilot=result('round-001-partition-module-selected-development-check')
    origin=Path(pilot['measurement_root'])
    panel=result('wgd-development-panel')
    bank=Path('/opt/bioalgo/external_runs/cna_wgd_agent/studio-20261202T154610Z-d6d97c17-parent/stages/round-001-development/complete.json')
    negatives=json.loads(bank.read_bytes())['result']
    cases=ps.reserved_cases(panel,{'split':negatives['split'],'cases':negatives['rows']})
    sums=Counter()
    for i,(case,mode) in enumerate(cases):
        if mode!='supplied':
            continue
        row=json.loads((origin/f'receipt-{i}.json').read_bytes())
        assert case['observation_sha256']==row['observation_sha256']
        folder=origin/f'case-{i}'
        app=json.loads((folder/'application.json').read_bytes())
        with np.load(folder/'workspace/input.npz',allow_pickle=False) as obs:
            ids,sections=obs['spot_ids'],obs['section_ids']
        truth=ps.membership_truth(case,ids)
        traced={};matched={}
        ps.stage_measurements(app['job']['output_dir'],len(ids),truth,sections,arrays=traced,matched_by_stage=matched)
        sums.update(ps.paired_stage_changes(matched,traced,truth)['linked_to_admitted'])
    assert sums['cases']==8
    assert sums['lost']==7 and sums['gained']==0 and sums['retained']==6
    assert sums['lost_in_tissues_with_no_groups_after']==6
    assert sums['pure_spots_of_lost_clones']==210 and sums['those_spots_still_assigned']==0
    pilot['paired_stage_changes']={'supplied':{'linked_to_admitted':dict(sums)}}
    assert ps.admission_feedback(pilot)['by_reference']['supplied']['paired_stage_changes']['linked_to_admitted']==sums
    assert ps.paired_stage_changes({}, {}, None)=={}

def test_feedback_uses_actual_reported_stages_if_the_candidate_omits_admission():
    st=ROOT.parent.parent/'studio-20261206T083432Z-9fe69d79-denovo/stages'
    score=json.loads((st/'round-001-partition-module-1-scores/complete.json').read_bytes())['result']
    assert 'admitted' not in score['membership_stages']['supplied']
    detail=ps.admission_feedback(score)['by_reference']['supplied']['stage_comparisons']
    assert detail['linked_to_confirmed']['linked']['matched']==7
    assert detail['linked_to_confirmed']['confirmed']['matched']==6
    assert all('admitted' not in name for name in detail)
