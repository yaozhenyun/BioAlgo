"""Controller regression fixtures: no external model or candidate execution."""
import json
from pathlib import Path

import pytest

from bioalgo import copykat_campaign as campaign
from bioalgo.autonomy_seal import verify_events
from bioalgo.campaign_feedback import decision_summary
from bioalgo.experiment_manager import CandidateArchive
from bioalgo.util import read_json, sha256, write_json
from test_copykat_campaign_flow import framework, refresh_experiment_evidence
from test_copykat_multimodal_campaign import multimodal


@pytest.mark.parametrize('multimodal', [None, 'cohort'], indirect=True)
@pytest.mark.parametrize('failed_check', ['semantics', 'ambiguity'])
def test_contract_failure_skips_numerics_and_reaches_model_owned_next_round(multimodal, monkeypatch, failed_check):
    fixture = multimodal
    audit_name = 'audit_' + failed_check
    original_audit = getattr(campaign, audit_name)

    def audit(root, *args, **kwargs):
        candidate = args[0] if failed_check == 'semantics' else args[1]
        if candidate['id'] == 'round-001':
            return {'status': 'failed', 'checks': {'fixture_contract': {'status': 'failed'}}}
        return original_audit(root, *args, **kwargs)

    monkeypatch.setattr(campaign, audit_name, audit)
    original_run = campaign.DeepAgentsWorker.run
    handed_off = []

    def model(self, role, *args, **kwargs):
        files = kwargs.get('initial_files') or {}
        if role == 'experiment_manager' and self.round == 1:
            feedback = json.loads(files['feedback.json'])
            handed_off.append(feedback)
        result = original_run(self, role, *args, **kwargs)
        if role == 'experiment_manager' and self.round == 2:
            # The controlled planner chooses repair after reading the failed
            # archived submission. Production parent selection is untouched.
            path = Path(result.workspace) / 'experiment.json'
            doc = read_json(path)
            assert doc['parent_id'] == 'round-001'
            doc['action'] = 'repair'
            write_json(path, doc)
            for artifact in result.artifacts:
                if Path(artifact['path']) == path:
                    artifact['sha256'] = sha256(path)
            refresh_experiment_evidence(result)
        return result

    monkeypatch.setattr(campaign.DeepAgentsWorker, 'run', model)
    result = campaign.run_campaign(fixture.root, fixture.config, 'contract-admission-fixture')
    assert result['status'] == 'qualified', result  # Mocked outcome, no scientific claim.
    assert result['rounds'] == 2
    folder = fixture.root / 'runs/contract-admission-fixture'
    events = verify_events(folder)
    names = [e['payload']['name'] for e in events if e['event'] == 'stage_started']
    for prefix in ('seed', 'round-002'):
        assert names.index(prefix + '-semantics') < names.index(prefix + '-development')
        assert names.index(prefix + '-ambiguity') < names.index(prefix + '-development')
    assert 'round-001-semantics' in names and 'round-001-ambiguity' in names
    for suffix in ('development', 'reference-free', 'real', 'qualification-panel'):
        assert 'round-001-' + suffix not in names
    assert all(c['candidate'] != 'round-001' for c in fixture.reference_calls)
    assert all(c['candidate'] != 'round-001' for c in fixture.all_applications)
    assert len(handed_off) == 1
    feedback = handed_off[0]
    assert feedback['measurement_scope']['status'] == 'stopped_after_input_contract_failure'
    assert feedback['development'] == []
    assert feedback['real_public_selection']['status'] == 'not_measured'
    assert feedback['real_public_selection']['reference_capability']['summary']['measured'] == 0
    assert feedback['gates']['qualified'] is False and feedback['gates']['checks']['semantics'] is False
    assert feedback['comparison_summary']['matched_case_worlds'] == 0
    assert 'measurement_scope' in decision_summary(feedback)
    records = CandidateArchive(folder / 'archive').records()
    failed = next(r for r in records if r['id'] == 'round-001')
    assert failed['correctness'] == 'failed'
    repaired = next(r for r in records if r['id'] == 'round-002')
    assert repaired['proposal']['action'] == 'repair'
    assert repaired['parent_id'] == 'round-001'
    assert len(fixture.replays) == (24 if fixture.config['campaign_version'].endswith('-3') else 12)


def test_failed_seed_contract_never_starts_numerical_measurements(framework, monkeypatch):
    root, config, _, replays = framework
    config['max_rounds'] = 1
    monkeypatch.setattr(campaign, 'audit_semantics', lambda *a, **k: {
        'status': 'failed', 'checks': {'fixture_contract': {'status': 'failed'}}})
    def unexpected(*args, **kwargs):
        pytest.fail('Numerical measurement was started despite a failed input contract')
    monkeypatch.setattr(campaign, 'evaluate_panel', unexpected)
    monkeypatch.setattr(campaign, 'apply_candidate', unexpected)
    result = campaign.run_campaign(root, config, 'failed-seed-admission')
    assert result['status'] == 'not_qualified', result
    feedback = read_json(root / 'runs/failed-seed-admission/seed/feedback.json')
    assert feedback['gates']['qualified'] is False
    assert feedback['measurement_scope']['status'] == 'stopped_after_input_contract_failure'
    assert feedback['real_public_selection']['status'] == 'not_measured'
    assert 'execution_summary' not in feedback['real_public_selection']
    assert not replays
