"""Controller wiring: an inconsistent plan is revised before code is generated."""
import json
from pathlib import Path

import pytest

from bioalgo import copykat_campaign as campaign
from bioalgo.autonomy_seal import verify_events
from bioalgo.experiment_manager import CandidateArchive
from bioalgo.provider import ProviderError
from bioalgo.util import read_json, write_json, sha256
from test_copykat_campaign_flow import framework


@pytest.mark.parametrize('persistent', [False, True])
def test_proposal_review_precedes_implementation_and_is_bounded(framework, monkeypatch, persistent):
    root, config, roles, _ = framework
    config.update(max_rounds=1, proposal_revision_attempts=1)
    original = campaign.DeepAgentsWorker.run
    manager_inputs = []
    proposal_checks = []

    def scripted(self, role, prompt, output, required_artifacts, initial_files=None, **kwargs):
        if role == 'experiment_manager':
            manager_inputs.append(dict(initial_files))
            source_index = json.loads(initial_files['parent_sources.json'])
            assert source_index['parents'][0]['id'] == 'seed'
            assert initial_files['parents/seed.py'] == 'revision=0\n'
            if len(manager_inputs) == 2:
                assert 'proposal_review.json' in initial_files
                assert 'previous_experiment.json' in initial_files
                assert json.loads(initial_files['previous_experiment.json'])['parent_id'] == 'seed'
        if role == 'developer':
            assert len(proposal_checks) == 2
            assert proposal_checks == [False, True]
        result = original(self, role, prompt, output, required_artifacts, initial_files=initial_files, **kwargs)
        if role == 'code_reviewer' and 'candidate.py' not in initial_files:
            if proposal_checks:
                assert kwargs['review_history_contract']['scope'] == 'proposal_review_history'
                assert json.loads(initial_files['previous_review.json'])['blockers']
                history_identity = json.loads(initial_files['review_history_identity.json'])
                assert history_identity['previous']['revision'] == 0
                assert history_identity['current']['revision'] == 1
                assert history_identity['previous']['parent_identity'] == history_identity['current']['parent_identity']
            else:
                assert 'review_history_contract' not in kwargs
                assert 'previous_review.json' not in initial_files
            assert initial_files['parent.py'] == 'revision=0\n'
            assert json.loads(initial_files['parent_identity.json']) == {
                'id': 'seed', 'code_sha256': sha256(root / 'seed.py'), 'correctness': 'passed'}
            summary = json.loads(initial_files['feedback_summary.json'])
            assert 'feedback.json' not in summary['full_evidence_location']
            assert 'decision_facts.json' in summary['full_evidence_location']
            facts = json.loads(initial_files['decision_facts.json'])
            assert facts['identity']['candidate_id'] == 'seed'
            assert facts['identity']['code_sha256'] == sha256(root / 'seed.py')
            assert 'unknown' in summary['full_evidence_location']
            accepted = bool(proposal_checks) and not persistent
            proposal_checks.append(accepted)
            path = Path(result.workspace) / 'review.json'
            write_json(path, {'blockers': [] if accepted else ['Fixture: proposed operation and expected cardinality disagree'],
                              'recommendations': []})
            result.artifacts[0]['sha256'] = sha256(path)
        return result

    monkeypatch.setattr(campaign.DeepAgentsWorker, 'run', scripted)
    result = campaign.run_campaign(root, config, 'fixture-proposal-' + str(persistent).lower())
    assert result['status'] == 'not_qualified'
    assert roles.count('experiment_manager') == 2
    assert len(manager_inputs) == len(proposal_checks) == 2
    folder = root / 'runs' / result['run_id']
    checks = [event['payload'] for event in verify_events(folder) if event['event'] == 'proposal_review']
    assert [event['accepted_for_implementation'] for event in checks] == proposal_checks
    if persistent:
        assert 'developer' not in roles
        assert [row['id'] for row in CandidateArchive(folder / 'archive').records()] == ['seed']
        assert read_json(folder / 'round-001-generation-failed.json')['model_generation_failure']['category'] == 'proposal_review'
        assert len(list(folder.glob('round-001-proposal-rejection-*.json'))) == 2
    else:
        assert roles.count('developer') == 1
        assert (folder / 'round-001-feedback.json').is_file()


def test_rejected_full_review_crosses_rounds_and_clears_after_acceptance(framework, monkeypatch):
    root, config, roles, _ = framework
    config.update(max_rounds=3, proposal_revision_attempts=0)
    original = campaign.DeepAgentsWorker.run
    original_evaluate = campaign.evaluate_panel
    inputs_seen, rejected_review = [], {'blockers': ['Concrete inconsistency: ' + '细节' * 9500],
                                       'recommendations': [{'scope': 'hypothesis', 'detail': 'No measured outcome'}]}
    assert len(json.dumps(rejected_review, ensure_ascii=False).encode()) < 64000

    def no_qualification(*args, **kwargs):
        result = original_evaluate(*args, **kwargs)
        for row in result['rows']:
            row['candidate'] = dict(row['CopyKAT'])
        return result

    def scripted(self, role, prompt, output, required_artifacts, initial_files=None, **kwargs):
        if role == 'experiment_manager':
            inputs_seen.append(dict(initial_files))
            assert len(prompt) < 40000
            if len(inputs_seen) == 2:
                assert 'previous_proposal_failure.json' in prompt
                document = json.loads(initial_files['previous_proposal_failure.json'])
                assert document['review'] == rejected_review
                assert document['attempted_candidate_id'] == 'round-001'
                assert document['measurement_status'] == 'unimplemented_unscored'
                assert document['parent_identity']['id'] == document['proposal']['parent_id'] == 'seed'
                assert json.loads(initial_files['feedback.json'])['measurement_identity']['candidate_id'] == 'seed'
            else:
                assert 'previous_proposal_failure.json' not in initial_files
        if role == 'code_reviewer' and 'candidate.py' not in initial_files:
            if len(inputs_seen) == 2:
                assert json.loads(initial_files['previous_review.json']) == rejected_review
                assert kwargs['review_history_contract']['scope'] == 'proposal_review_history'
                identity = json.loads(initial_files['review_history_identity.json'])
                assert identity['previous']['attempted_candidate_id'] == 'round-001'
                assert identity['current']['attempted_candidate_id'] == 'round-002'
            else:
                assert 'previous_review.json' not in initial_files
                assert 'review_history_contract' not in kwargs
        result = original(self, role, prompt, output, required_artifacts, initial_files=initial_files, **kwargs)
        if role == 'code_reviewer' and 'candidate.py' not in initial_files and len(inputs_seen) == 1:
            path = Path(result.workspace) / 'review.json'
            write_json(path, rejected_review)
            result.artifacts[0]['sha256'] = sha256(path)
        return result

    monkeypatch.setattr(campaign, 'evaluate_panel', no_qualification)
    monkeypatch.setattr(campaign.DeepAgentsWorker, 'run', scripted)
    result = campaign.run_campaign(root, config, 'fixture-rejected-plan-carry')
    assert result['status'] == 'not_qualified'
    assert len(inputs_seen) == 3
    folder = root / 'runs' / result['run_id']
    files = list(folder.glob('*-proposal-rejection-*.json'))
    assert [p.name for p in files] == ['round-001-proposal-rejection-000.json']
    stored = read_json(files[0])
    assert stored['review'] == rejected_review
    assert json.loads(inputs_seen[1]['previous_proposal_failure.json']) == stored
    assert stored['review_artifact']['sha256'] == sha256(stored['review_artifact']['path'])
    events = [e['payload'] for e in verify_events(folder) if e['event'] == 'proposal_review']
    assert events[0]['rejected_proposal']['sha256'] == sha256(files[0])
    assert all(e['rejected_proposal'] is None for e in events[1:])
    # Full rejected review is not silently inserted into measured feedback.
    assert 'review' not in read_json(folder / 'round-002-feedback.json')


def test_next_manager_failure_does_not_create_stale_new_rejection(framework, monkeypatch):
    root, config, roles, _ = framework
    config.update(max_rounds=2, proposal_revision_attempts=0)
    original = campaign.DeepAgentsWorker.run
    manager_calls = []
    blocker = 'The planned estimator and its stated observation disagree.'

    def scripted(self, role, prompt, output, required_artifacts, initial_files=None, **kwargs):
        if role == 'experiment_manager':
            manager_calls.append(initial_files)
            if len(manager_calls) == 2:
                previous = json.loads(initial_files['previous_proposal_failure.json'])
                assert previous['attempted_candidate_id'] == 'round-001'
                assert previous['review']['blockers'] == [blocker]
                raise ProviderError('role_request_limit', 'Fixture manager stopped before a new proposal')
        result = original(self, role, prompt, output, required_artifacts, initial_files=initial_files, **kwargs)
        if role == 'code_reviewer' and 'candidate.py' not in initial_files:
            path = Path(result.workspace) / 'review.json'
            write_json(path, {'blockers': [blocker], 'recommendations': []})
            result.artifacts[0]['sha256'] = sha256(path)
        return result

    monkeypatch.setattr(campaign.DeepAgentsWorker, 'run', scripted)
    result = campaign.run_campaign(root, config, 'fixture-manager-failure-after-rejection')
    assert result['status'] == 'not_qualified'
    folder = root / 'runs' / result['run_id']
    assert len(manager_calls) == 2
    assert [p.name for p in folder.glob('*-proposal-rejection-*.json')] == ['round-001-proposal-rejection-000.json']
    events = [e['payload'] for e in verify_events(folder) if e['event'] == 'proposal_review']
    assert len(events) == 1 and events[0]['round'] == 1
    feedback = read_json(folder / 'round-002-generation-failed.json')
    assert feedback['model_generation_failure']['category'] == 'role_request_limit'
    assert feedback['model_generation_failure']['attempted_candidate_id'] == 'round-002'
    assert feedback['measurement_identity']['candidate_id'] == 'seed'
    assert 'developer' not in roles


@pytest.mark.parametrize('switch', ['within_revision', 'across_rounds'])
def test_changed_parent_omits_previous_rejection_for_both_history_sources(framework, monkeypatch, switch):
    """A permitted manager parent switch cannot turn old-parent judgment into current context."""
    from test_copykat_campaign_flow import refresh_experiment_evidence
    root, config, roles, _ = framework
    config.update(max_rounds=2 if switch == 'within_revision' else 3,
                  proposal_revision_attempts=1 if switch == 'within_revision' else 0)
    original = campaign.DeepAgentsWorker.run
    manager_calls, review_parents = [], []
    def scripted(self, role, prompt, output, required_artifacts, initial_files=None, **kwargs):
        if role == 'experiment_manager':
            manager_calls.append(dict(initial_files))
        if role == 'code_reviewer' and 'candidate.py' not in initial_files:
            parent = json.loads(initial_files['parent_identity.json'])['id']
            review_parents.append(parent)
            if len(review_parents) == 3:
                assert parent == 'seed'
                assert 'review_history_contract' not in kwargs
                assert 'previous_review.json' not in initial_files
                assert 'Previous proposal-review history is not supplied because' in prompt
                assert 'parent identity or task contract differs' in prompt
        result = original(self, role, prompt, output, required_artifacts, initial_files=initial_files, **kwargs)
        if role == 'experiment_manager' and len(manager_calls) == 3:
            path = Path(result.workspace) / 'experiment.json'
            document = read_json(path)
            assert document['parent_id'] == 'round-001'
            document['parent_id'] = 'seed'
            write_json(path, document)
            next(row for row in result.artifacts if Path(row['path']) == path)['sha256'] = sha256(path)
            refresh_experiment_evidence(result)
        if role == 'code_reviewer' and 'candidate.py' not in initial_files and len(review_parents) == 2:
            path = Path(result.workspace) / 'review.json'
            write_json(path, {'blockers': ['Fixture defect specific to the round-001 parent.'], 'recommendations': []})
            next(row for row in result.artifacts if Path(row['path']) == path)['sha256'] = sha256(path)
        return result
    monkeypatch.setattr(campaign.DeepAgentsWorker, 'run', scripted)
    result = campaign.run_campaign(root, config, 'fixture-review-history-parent-switch-' + switch)
    assert result['status'] in {'qualified', 'not_qualified'}
    assert review_parents == ['seed', 'round-001', 'seed']
    assert len(manager_calls) == 3
