import hashlib
import json
from copy import deepcopy
from pathlib import Path
from runpy import run_path

import pytest
import yaml

from bioalgo import copykat_campaign
from bioalgo.engineering_limits import scope


ROOT = Path('/opt/bioalgo')
RELEASE = Path(__file__).resolve().parents[1]
GUIDANCE = run_path(str(RELEASE/'studio/planning_guidance.py'))


def read(path):
    return json.loads(Path(path).read_bytes())


@pytest.fixture()
def denovo_round_three():
    launch = ROOT/'runtime/launches/dual-analyst-handoff-20261130-r1'
    invocation = read(launch/'launch.json')['invocation']
    run_id, = (name for name in invocation['run_ids'] if name.endswith('-denovo'))
    run = ROOT/'external_runs/cna_wgd_agent'/run_id
    feedback_ref = read(run/'round-decisions/round-003.json')['measurements']['evidence']['feedback']
    feedback_bytes = Path(feedback_ref['path']).read_bytes()
    assert hashlib.sha256(feedback_bytes).hexdigest() == feedback_ref['sha256']
    feedback = json.loads(feedback_bytes)
    audit = read(launch/'heartbeat-audits/round-004-denovo-planning-previous-mechanism-evidence-readback.json')
    actual_initial = Path(audit['bound_evidence']['initial_feedback']['path'])
    assert hashlib.sha256(actual_initial.read_bytes()).hexdigest() == audit['bound_evidence']['initial_feedback']['sha256']
    assert feedback['wgd']['mechanism_observations'] == read(actual_initial)['wgd']['mechanism_observations']
    records = [read(run/'archive'/f'round-{j:03}.json') for j in range(1, 4)]
    return records, read(run/'round-003-comparison.json'), feedback


def test_planner_receives_comparison_and_adoption_counts(denovo_round_three):
    records, comparison, feedback = denovo_round_three
    engineering = yaml.safe_load((RELEASE/'dual.yaml').read_text())['engineering_limits']
    with scope(engineering), GUIDANCE['install'](copykat_campaign):
        archive = copykat_campaign.archive_context(records, records[0])
        measured = GUIDANCE['measured_development_diagnostics'](
            {row['id']: row for row in archive}, comparison, feedback)
        activity = measured['wgd']['candidate_reported_mechanism_activity']
        prompt = copykat_campaign.manager_request_prompt(records[0]['id'], comparison, feedback)
        assert 'Mechanism activity shows development worlds' in prompt
        assert 'distinguish chromosome-average orientation from within-chromosome CNA contrast' in prompt
        assert json.dumps(activity, separators=(',', ':')) in prompt
    for mode, expected in [('supplied', 24), ('inferred', 0)]:
        panel = activity[mode]
        assert panel['worlds'] == 24
        by_id = {(r['stage'], r['mechanism_id']): r for r in panel['records']}
        assert by_id['branch_coverage', 9]['selected'] == expected
        assert by_id['intervention', 9]['selected'] == by_id['intervention', 9]['changed'] == 0


def test_mechanism_diagnostics_require_bound_candidate_and_panel(denovo_round_three):
    _, _, feedback = denovo_round_three
    wgd = deepcopy(feedback['wgd'])
    sha = feedback['measurement_identity']['code_sha256']
    summarize = GUIDANCE['_wgd_mechanism_activity']
    assert not summarize(wgd, 'other-hash')
    wgd['mechanism_observations']['by_reference']['supplied']['completed_applications'] -= 1
    wgd['by_reference']['inferred']['worlds_planned'] += 1
    assert not summarize(wgd, sha)


def test_unknown_mechanism_count_is_not_encoded_as_zero(denovo_round_three):
    _, _, feedback = denovo_round_three
    wgd = deepcopy(feedback['wgd'])
    sha = feedback['measurement_identity']['code_sha256']
    records = wgd['mechanism_observations']['by_reference']['supplied']['records']
    compare, = (row for row in records if row['stage'] == 'branch_coverage' and row['mechanism_id'] == 9)
    adopt, = (row for row in records if row['stage'] == 'intervention' and row['mechanism_id'] == 9)
    compare['worlds_with_record'] -= 1
    records.append(deepcopy(adopt))
    output = GUIDANCE['_wgd_mechanism_activity'](wgd, sha)
    assert all(r['mechanism_id'] != 9 for r in output['supplied']['records'])
    assert any(r['mechanism_id'] == 9 for r in output['inferred']['records'])
