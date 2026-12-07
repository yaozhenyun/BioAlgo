from copy import deepcopy
import json
from pathlib import Path

import pytest

from bioalgo import development_branches, subclone_partition, workers
from bioalgo.developer_handoff import focused_developer_handoff

RELEASE = Path(__file__).resolve().parents[1]
RUN = RELEASE.parents[2] / 'external_runs/cna_wgd_agent/studio-20261204T022011Z-78e56d63-denovo'


def read(path):
    return json.loads(path.read_bytes())


def test_paired_feedback_matches_archived_replay():
    experiment = read(RELEASE / 'evidence/paired-replay.json')
    stages = RUN / 'stages'
    wgd = read(stages / 'round-005-wgd/complete.json')['result']
    batch = read(stages / 'round-005-development/complete.json')['result']
    result = subclone_partition.supplied_partition_feedback(wgd, batch)
    assert result['status'] == 'complete' and not result['unavailable_reasons']
    expected = experiment['totals']
    for name in ('proposed','confirmed','final','manual_on_reported_screen','manual_on_broad_screen'):
        key = {'manual_on_reported_screen':'original/manual','manual_on_broad_screen':'broad/manual'}.get(name,'original/'+name)
        measured, control = result['stages'][name], expected[key]
        assert measured['case_set_sha256'] == experiment['case_set_sha256']
        assert (measured['matched'], measured['predicted']) == (control['matched'], control['predicted'])
        assert [measured[k] for k in ('zero_group_cases','single_group_cases','multiple_group_cases')] == control['zero_one_many']
    diagnostic = result['paired_diagnostics']
    assert diagnostic['screen_capacity']['reachable'] == expected['original/ceiling']['matched']
    assert diagnostic['screen_capacity']['assigned_outside_screen'] == 0
    for name, pair in [
            ('proposed_to_confirmed', 'original/proposed -> original/confirmed'),
            ('confirmed_to_final', 'original/confirmed -> original/final'),
            ('proposed_to_manual_on_reported_screen', 'original/proposed -> original/manual'),
            ('manual_on_reported_screen_to_manual_on_broad_screen', 'original/manual -> broad/manual')]:
        measured = diagnostic[name]
        assert measured['cases'] == experiment['positive_cases']
        assert measured['case_set_sha256'] == experiment['case_set_sha256']
        assert {k:measured[k] for k in ('gained','lost','retained')} == experiment['paired'][pair]
    for stage in ('proposed','confirmed','final'):
        null = result['no_cna_stages'][stage]
        assert null['cases'] == 6
        assert null['cases_with_calls'] == expected['original/'+stage]['negative_cases_with_calls']
        assert null['emitted_groups'] == expected['original/'+stage]['negative_groups']
    assert subclone_partition.supplied_partition_feedback(dict(panel=dict(split='validation')), batch) == {'status':'unavailable'}


def test_equal_numbers_can_hide_turnover():
    assert subclone_partition._match_changes({1,2},{2,3}) == dict(cases=1, gained=1,lost=1,retained=1)


def test_absent_trace_uses_proxy_without_paired_screen_report(tmp_path):
    wgd = read(RUN / 'stages/round-005-wgd/complete.json')['result']
    case = next(c for c in wgd['panel']['cases'] if c['reference_mode']=='supplied' and c['stratum']=='distributional')
    row = next(r for r in wgd['results'] if r['case_id']==case['id'])
    row['application']['job'] = {'log_path':str(tmp_path/'absent')}
    diag = {}
    observed = subclone_partition._supplied_case(case, row, diagnostics=diag)
    assert set(observed) == {'manual_on_final_assigned','final'} and diag == {}


def test_research_tiebreak_requires_matched_cases_and_null_controls():
    f = dict(cases=24,case_set_sha256='same',matched=0,truth=72,predicted=17)
    null = dict(cases=6,case_set_sha256='neg',cases_with_calls=0,emitted_groups=0)
    baseline = dict(status='complete',planned_cases=24, stages=dict(final=f),no_cna=dict(planned=6),
                    no_cna_stages=dict(final=null))
    repair = deepcopy(baseline)
    repair['stages']['confirmed'] = dict(f,matched=1)
    repair['no_cna_stages']['confirmed'] = dict(null)
    repair['paired_diagnostics'] = dict(confirmed_to_final=dict(cases=24,case_set_sha256='same',lost=1,gained=0,retained=0))
    def record(cid, packet):
        sha = ('a' if cid=='initial' else 'b')*64
        prof = dict(candidate_id=cid,code_sha256=sha,domains={'wgd':'dev'},metrics={'wgd.match':dict(value=0)},
                    supplied_partition=packet)
        return dict(id=cid,parent_id=None,code=dict(sha256=sha),correctness='passed',summary=dict(development_profile=prof))
    records = [record('initial',baseline),record('repair',repair)]
    # Test the same parent-selection function that populates the independent research suggestion.
    profiles = {r['id']:r['summary']['development_profile'] for r in records}
    def selection():
        return development_branches.supplied_research_parent(profiles,'initial')['candidate_id']
    assert selection() == 'repair'
    repair['no_cna_stages']['confirmed']['cases_with_calls']=1
    assert selection()=='initial'
    repair['no_cna_stages']['confirmed']['cases_with_calls']=0
    repair['paired_diagnostics']['confirmed_to_final']['case_set_sha256']='partial'
    assert selection()=='initial'
    repair.pop('paired_diagnostics')
    assert selection()=='initial'


@pytest.mark.parametrize('lane',['parent','denovo'])
def test_developer_owns_estimator_and_sees_null_tradeoff(lane):
    prompt, files = workers.dual_development_context(lane,1,'developer','TASK',{})
    _,files,_ = focused_developer_handoff(prompt,files,None)
    output = files['development_task.md']
    assert 'Author the membership rule' in output and 'no-CNA' in output
    assert 'broader eligibility' in output and 'preserving confirmed members' in output
    assert 'manual_on_broad_screen' not in files
