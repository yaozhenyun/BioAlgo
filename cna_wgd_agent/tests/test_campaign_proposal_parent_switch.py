"""Offline routing regression: a revised proposal may select another archive parent.

The shared fixture replaces every model and candidate execution. This test checks
controller provenance and control flow, not algorithm quality.
"""
import json
from pathlib import Path

from bioalgo import copykat_campaign as campaign
from bioalgo.autonomy_seal import verify_events
from bioalgo.experiment_manager import CandidateArchive
from bioalgo.util import read_json, sha256, write_json
from test_copykat_campaign_flow import framework, refresh_experiment_evidence
from test_experiment_manager import proposal


def test_proposal_revision_rebinds_review_and_developer_to_selected_seed(framework, monkeypatch):
    root, config, roles, _ = framework
    run_id = 'fixture-proposal-parent-switch'
    config['proposal_revision_attempts'] = 1
    original = campaign.DeepAgentsWorker.run
    calls = []
    blocker = {
        'detail': 'experiment.json proposes removing a smoothing function from round-001, '
                  'but parent.py:1 contains only revision=1 and has no such function.'
    }

    def replace_artifact(result, name, document):
        path = write_json(Path(result.workspace) / name, document)
        artifact = next(item for item in result.artifacts if Path(item['path']) == path)
        artifact['sha256'] = sha256(path)
        if name == 'experiment.json': refresh_experiment_evidence(result)

    def model_with_parent_revision(self, role, prompt, output, *args, **kwargs):
        initial = dict(kwargs.get('initial_files') or {})
        stage = Path(output).parent.parent.name
        calls.append({'role': role, 'stage': stage, 'initial': initial, 'prompt': prompt})
        result = original(self, role, prompt, output, *args, **kwargs)
        if role == 'experiment_manager' and stage.startswith('round-002-plan'):
            if 'previous_experiment.json' in initial:
                document = proposal('seed')
                document['change'] = 'Add a new fixture estimator at seed parent.py:1.'
            else:
                document = proposal('round-001')
                document['change'] = 'Remove the existing smoothing function from round-001.'
            replace_artifact(result, 'experiment.json', document)
        elif (role == 'code_reviewer' and stage.startswith('round-002-proposal-review')
              and '-revision-' not in stage):
            replace_artifact(result, 'review.json', {'blockers': [blocker], 'recommendations': []})
        return result

    monkeypatch.setattr(campaign.DeepAgentsWorker, 'run', model_with_parent_revision)
    result = campaign.run_campaign(root, config, run_id)
    assert result['status'] == 'qualified', result
    assert result['rounds'] == 2
    folder = root / 'runs' / run_id
    records = {record['id']: record for record in CandidateArchive(folder / 'archive').records()}
    assert set(records) == {'seed', 'round-001', 'round-002'}
    seed, first, second = (records[name] for name in ('seed', 'round-001', 'round-002'))
    assert first['correctness'] == 'passed'
    assert first['parent_id'] == 'seed'
    assert first['code']['sha256'] != seed['code']['sha256']
    assert second['parent_id'] == 'seed'

    managers = [call for call in calls if call['role'] == 'experiment_manager']
    assert len(managers) == 3
    initial_second, revised_second = managers[1:]
    # The first round was measured and archived before either round-two plan.
    for call in (initial_second, revised_second):
        view = {item['id']: item for item in json.loads(call['initial']['archive.json'])}
        assert set(view) == {'seed', 'round-001'}
        assert view['round-001']['correctness'] == 'passed'
        assert view['round-001']['code_sha256'] == first['code']['sha256']
    assert 'previous_experiment.json' not in initial_second['initial']
    assert json.loads(revised_second['initial']['previous_experiment.json'])['parent_id'] == 'round-001'
    assert json.loads(revised_second['initial']['proposal_review.json'])['blockers'] == [blocker]
    assert 'revision-1' in revised_second['stage']

    reviews = [call for call in calls
               if call['role'] == 'code_reviewer' and 'candidate.py' not in call['initial']]
    assert len(reviews) == 3
    for call, parent in zip(reviews, (seed, first, seed)):
        initial = call['initial']
        assert json.loads(initial['experiment.json'])['parent_id'] == parent['id']
        assert initial['parent.py'] == Path(parent['code']['path']).read_text()
        assert json.loads(initial['parent_identity.json']) == {
            'id': parent['id'], 'code_sha256': parent['code']['sha256'],
            'correctness': parent['correctness'],
        }
        identity = json.loads(initial['feedback_summary.json'])['measurement_identity']
        assert identity['candidate_id'] == parent['id']
        assert identity['code_sha256'] == parent['code']['sha256']
        assert identity['parent_id'] == parent['parent_id']
    assert 'revision-1' in reviews[-1]['stage']

    developers = [call for call in calls if call['role'] == 'developer']
    assert len(developers) == 2  # No implementation occurs for the blocked proposal.
    assert calls.index(reviews[-1]) < calls.index(developers[-1])
    inputs = developers[-1]['initial']
    assert json.loads(inputs['experiment-evidence.json'])['parent_id'] == 'seed'
    assert json.loads(inputs['proposal_review_notes.json'])['reviewed_identity']['candidate_id'] == 'seed'
    assert json.loads(inputs['experiment.json'])['parent_id'] == 'seed'
    assert inputs['candidate.py'] == Path(seed['code']['path']).read_text()
    assert inputs['candidate.py'] != Path(first['code']['path']).read_text()
    assert json.loads(inputs['parent_summary.json']) == seed['summary']
    seed_feedback = read_json(folder / 'seed' / 'feedback.json')
    assert json.loads(inputs['parent_feedback.json']) == seed_feedback
    parent_identity = json.loads(inputs['parent_feedback.json'])['measurement_identity']
    assert parent_identity['candidate_id'] == 'seed'
    assert parent_identity['code_sha256'] == seed['code']['sha256']
    # Latest experiment evidence deliberately remains the latest measurement;
    # changing the selected parent must not relabel that evidence as seed data.
    latest_identity = json.loads(inputs['feedback.json'])['measurement_identity']
    assert latest_identity['candidate_id'] == 'round-001'
    assert latest_identity['code_sha256'] == first['code']['sha256']
    comparison_identity = json.loads(inputs['comparison.json'])['identity']
    assert comparison_identity['current_id'] == 'round-001'
    assert comparison_identity['current_code_sha256'] == first['code']['sha256']
    assert comparison_identity['parent_id'] == 'seed'
    assert comparison_identity['parent_code_sha256'] == seed['code']['sha256']

    events = verify_events(folder)
    round_two_reviews = [event['payload'] for event in events
                         if event['event'] == 'proposal_review' and event['payload']['round'] == 2]
    assert [(event['revision'], event['parent_id'], event['parent_sha256'],
             event['accepted_for_implementation']) for event in round_two_reviews] == [
        (0, 'round-001', first['code']['sha256'], False),
        (1, 'seed', seed['code']['sha256'], True),
    ]
    selected = [event['payload'] for event in events
                if event['event'] == 'model_parent_selection' and event['payload']['round'] == 2]
    assert len(selected) == 1
    assert selected[0]['proposal']['parent_id'] == 'seed'
    assert selected[0]['parent_sha256'] == seed['code']['sha256']
    assert not any(event['event'] == 'automatic_submission_retry' for event in events)
    assert roles.count('experiment_manager') == 3
    assert roles.count('performance_analyst') == 1
