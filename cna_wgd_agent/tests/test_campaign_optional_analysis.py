"""Advisory failure must preserve bounded search, facts, and required gates.

Offline control-flow fixtures only; all scientific measurements are mocked.
"""
import json
from pathlib import Path

import pytest

from bioalgo import copykat_campaign as campaign
from bioalgo.autonomy_seal import verify_events
from bioalgo.experiment_manager import CandidateArchive
from bioalgo.provider import ProviderError
from bioalgo.util import read_json, sha256, write_json
from test_copykat_campaign_flow import framework, refresh_experiment_evidence


@pytest.mark.parametrize('category', [
    'role_request_limit', 'role_deadline', 'network', 'timeout', 'protocol', 'model_output',
])
def test_unavailable_analysis_keeps_measured_feedback_for_next_round(framework, monkeypatch, category):
    root, config, roles, replays = framework
    original = campaign.DeepAgentsWorker.run
    calls = []
    planning = []

    def run(self, role, *args, **kwargs):
        if role == 'performance_analyst':
            calls.append(role)
            raise ProviderError(category, 'Fixture advisory failure', diagnostic={'phase': 'transport'})
        if role == 'experiment_manager':
            planning.append(kwargs['initial_files'])
        return original(self, role, *args, **kwargs)

    monkeypatch.setattr(campaign.DeepAgentsWorker, 'run', run)
    result = campaign.run_campaign(root, config, 'optional-analysis')
    # The second fixture candidate independently passes all mocked release gates.
    assert result['status'] == 'qualified', result
    assert result['rounds'] == 2 and len(calls) == 1 and len(replays) == 3
    assert roles.count('code_reviewer') == 4
    folder = root / 'runs/optional-analysis'
    records = CandidateArchive(folder / 'archive').records()
    first = next(r for r in records if r['id'] == 'round-001')
    measured = campaign.archived_measurement_feedback(first)
    saved = read_json(folder / 'round-001-analysis-feedback.json')
    interpretation = saved.pop('analyst_interpretation')
    assert saved == measured
    assert measured['gates']['qualified'] is False
    assert interpretation['status'] == 'interpretation_unavailable'
    assert interpretation['category'] == category
    assert interpretation['measurement_status'] == 'no_new_measurements'
    assert 'text' not in interpretation
    assert all(interpretation[k] == measured['measurement_identity'][k]
               for k in ('candidate_id', 'code_sha256', 'parent_id'))
    next_feedback = json.loads(planning[1]['feedback.json'])
    assert next_feedback['analyst_interpretation'] == interpretation
    next_feedback.pop('analyst_interpretation')
    assert next_feedback == measured
    assert json.loads(planning[1]['decision_facts.json'])['identity'] == {
        k: measured['measurement_identity'][k] for k in ('candidate_id', 'code_sha256', 'parent_id')}
    assert next(r for r in records if r['id'] == 'round-002')['parent_id'] == 'round-001'
    events = verify_events(folder)
    unavailable = [e for e in events if e['event'] == 'analyst_interpretation_unavailable']
    assert len(unavailable) == 1
    binding = unavailable[0]['payload']['feedback_artifact']
    assert sha256(binding['path']) == binding['sha256']
    assert (folder / 'stages/round-001-analysis-submission-0/attempt-000/failure.json').is_file()
    assert not (folder / 'stages/round-001-analysis-submission-0/complete.json').exists()
    assert not any(e['event'] == 'automatic_submission_retry' for e in events)


def test_repeated_unavailable_analysis_still_stops_at_five_rounds(framework, monkeypatch):
    root, config, roles, replays = framework
    config['max_rounds'] = 5
    original = campaign.DeepAgentsWorker.run
    evaluate = campaign.evaluate_panel
    calls = []

    def run(self, role, *args, **kwargs):
        if role == 'performance_analyst':
            calls.append(role)
            raise ProviderError('role_deadline', 'Fixture advisory failure')
        result = original(self, role, *args, **kwargs)
        if role == 'experiment_manager' and kwargs.get('experiment_requires_exploration'):
            # The fake manager must obey the unchanged three-refinement rule
            # so this fixture reaches five measured candidates, not plan failures.
            path = Path(result.workspace) / 'experiment.json'
            proposal = read_json(path)
            proposal['action'] = 'explore'
            write_json(path, proposal)
            next(a for a in result.artifacts if Path(a['path']) == path)['sha256'] = sha256(path)
            refresh_experiment_evidence(result)
        return result

    def no_gain(*args, **kwargs):
        result = evaluate(*args, **kwargs)
        for row in result['rows']:
            row['candidate'] = dict(row['CopyKAT'])
        return result

    monkeypatch.setattr(campaign.DeepAgentsWorker, 'run', run)
    monkeypatch.setattr(campaign, 'evaluate_panel', no_gain)
    result = campaign.run_campaign(root, config, 'five-rounds')
    assert result['status'] == 'not_qualified' and result['rounds'] == 5, result
    assert len(calls) == roles.count('experiment_manager') == 5
    assert roles.count('code_reviewer') == 10 and not replays
    folder = root / 'runs/five-rounds'
    events = verify_events(folder)
    assert sum(e['event'] == 'analyst_interpretation_unavailable' for e in events) == 5
    assert events[-1]['event'] == 'terminal_not_qualified'
    assert not list(folder.glob('*delivery'))
    assert not any('qualification' in e['payload'].get('name', '') for e in events)
    assert not any(e['event'] == 'automatic_submission_retry' for e in events)
    records = CandidateArchive(folder / 'archive').records()
    assert len(records) == 6
    assert all(campaign.archived_measurement_feedback(r)['gates']['qualified'] is False for r in records)


@pytest.mark.parametrize('category', ['authentication', 'quota', 'unsupported_capability', 'budget', 'application'])
def test_non_advisory_provider_failures_still_stop(framework, monkeypatch, category):
    root, config, roles, replays = framework
    original = campaign.DeepAgentsWorker.run

    def run(self, role, *args, **kwargs):
        if role == 'performance_analyst':
            raise ProviderError(category, 'Fixture nonrecoverable provider failure')
        return original(self, role, *args, **kwargs)

    monkeypatch.setattr(campaign.DeepAgentsWorker, 'run', run)
    result = campaign.run_campaign(root, config, 'non-advisory')
    assert result['status'] == 'blocked' and result['category'] == category
    assert roles.count('experiment_manager') == 1 and not replays
    assert not any(e['event'] == 'analyst_interpretation_unavailable'
                   for e in verify_events(root / 'runs/non-advisory'))


@pytest.mark.parametrize('target', ['sealed_source', 'archived_feedback'])
def test_advisory_failure_does_not_hide_changed_evidence(framework, monkeypatch, target):
    root, config, roles, replays = framework
    original = campaign.DeepAgentsWorker.run

    def run(self, role, *args, **kwargs):
        if role == 'performance_analyst':
            path = (root / 'src/bioalgo/source.py' if target == 'sealed_source'
                    else root / 'runs/changed-evidence/round-001-feedback.json')
            path.write_text('changed during failed analyst call')
            raise ProviderError('role_deadline', 'Fixture advisory failure')
        return original(self, role, *args, **kwargs)

    monkeypatch.setattr(campaign.DeepAgentsWorker, 'run', run)
    result = campaign.run_campaign(root, config, 'changed-evidence')
    assert result['status'] == 'blocked' and 'changed' in result['reason'], result
    assert roles.count('experiment_manager') == 1 and not replays
    assert not any(e['event'] == 'analyst_interpretation_unavailable'
                   for e in verify_events(root / 'runs/changed-evidence'))


def test_unavailable_analysis_cannot_retry_failed_fresh_qualification(framework, monkeypatch):
    root, config, roles, replays = framework
    config['max_rounds'] = 5
    original = campaign.DeepAgentsWorker.run
    evaluate = campaign.evaluate_panel
    calls = []

    def run(self, role, *args, **kwargs):
        if role == 'performance_analyst':
            calls.append(role)
            raise ProviderError('role_deadline', 'Fixture advisory failure')
        return original(self, role, *args, **kwargs)

    def fail_fresh(root, panel, *args, **kwargs):
        result = evaluate(root, panel, *args, **kwargs)
        if panel.get('split') == 'evaluation':
            for row in result['rows']:
                row['candidate'] = dict(row['CopyKAT'])
        return result

    monkeypatch.setattr(campaign.DeepAgentsWorker, 'run', run)
    monkeypatch.setattr(campaign, 'evaluate_panel', fail_fresh)
    result = campaign.run_campaign(root, config, 'fresh-failure')
    assert result['status'] == 'not_qualified' and result['rounds'] == 2, result
    assert len(calls) == roles.count('experiment_manager') == 2 and not replays
    assert 'Fresh qualification failed' in result['reason']
    folder = root / 'runs/fresh-failure'
    saved = read_json(folder / 'round-002-analysis-feedback.json')
    assert saved['consumed_validation']['gates']['qualified'] is False
    assert saved['analyst_interpretation']['status'] == 'interpretation_unavailable'
    assert not list(folder.glob('*delivery'))
