import json
import runpy
import sys
from pathlib import Path

import pytest
from bioalgo.workers import DeepAgentsWorker, SUBCLONE_REFIT, SUBCLONE_ROLE_FOCUS

RELEASE = Path(__file__).resolve().parents[1]
PROJECT = RELEASE.parents[2] / 'cna_wgd_agent'
sys.path.insert(0, str(PROJECT / 'tests'))
from test_analysis_submission import provider_for

class Captured(BaseException):
    pass

@pytest.mark.parametrize('role', sorted(SUBCLONE_ROLE_FOCUS))
@pytest.mark.parametrize('enabled', [True, False])
def test_actual_worker_payload(tmp_path, monkeypatch, role, enabled):
    provider = provider_for(tmp_path, monkeypatch, request_limit=1)
    sent = []
    def intercept(payload):
        sent.append(json.dumps(payload))
        raise Captured()
    monkeypatch.setattr(provider, '_transport', intercept)
    artifacts = {'researcher':['evidence.md'], 'idea_generator':['design-proposal.json'],
                 'experiment_manager':['experiment.json'], 'performance_analyst':['analysis.md']}
    initial = {'experiment_manager':{'archive.json':'[]'},
               'performance_analyst':{'candidate.py':'# fixture','design.md':'fixture',
                                     'feedback.json':'{}','archive.json':'[]'}}
    with pytest.raises(Captured):
        DeepAgentsWorker(provider, 'native', explicit_submission=role == 'idea_generator').run(
            role, 'Inspect the development fixture.', tmp_path/'work',
            required_artifacts=artifacts.get(role, []), initial_files=initial.get(role),
            evidence='Frozen research fixture' if role == 'researcher' else None,
            subclone_refit_guidance=enabled)
    assert len(sent) == 1
    assert (SUBCLONE_REFIT.splitlines()[0] in sent[0]) is enabled
    assert (SUBCLONE_ROLE_FOCUS[role] in sent[0]) is enabled

@pytest.mark.parametrize('lane', ['parent','denovo'])
def test_bound_development_readback(lane):
    previous = RELEASE.parent / 'cna-wgd-horizon-feedback-20261127-r1'
    replay = 'complete-r4-development-replay' + ('-denovo' if lane == 'denovo' else '')
    data = json.loads((previous/'evidence'/replay/'diagnostics.json').read_bytes())
    guide = runpy.run_path(str(RELEASE/'studio/planning_guidance.py'))
    summarize = guide['_wgd_spot_assignment']
    cases = [row for row in data['cases'] if row['domain'] == 'wgd']
    candidate = data['identity']['candidate_sha256']
    report = summarize(data, candidate, len(cases), 0.5)['clone_recovery_by_size']
    assert summarize(data, 'different', len(cases), 0.5) is None
    assert sum(x['truth'] for x in report.values()) == 144
    assert sum(x['predicted'] for x in report.values()) == {'parent':48,'denovo':26}[lane]
    for mode, row in report.items():
        partitions = [c['clone_partition'] for c in cases if c['reference_mode']==mode]
        smallest = []
        for part in partitions:
            clones = part['truth_clones']
            smallest.extend(c for c in clones if c['eligible_pure_spots']==min(t['eligible_pure_spots'] for t in clones))
        assert row['smallest_truth'] == len(smallest) > 0
        assert row['smallest_matched'] == sum(c['one_to_one_match'] is not None for c in smallest)
        assert row['matched'] == sum(len(p['matched_clones']) if isinstance(p['matched_clones'],list) else p['matched_clones'] for p in partitions)
