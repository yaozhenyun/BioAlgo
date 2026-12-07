"""Offline propagation of static opinions, kept separate from measured evidence."""
import hashlib
import json
from pathlib import Path

import pytest

from bioalgo import copykat_campaign as campaign
from bioalgo.autonomy_seal import verify_events
from bioalgo.experiment_manager import CandidateArchive
from bioalgo.util import read_json, sha256, write_json
from bioalgo.workers import DeepAgentsWorker
from test_analysis_submission import provider_for, tool_response, bound_tools
from test_copykat_campaign_flow import framework, refresh_experiment_evidence
from test_experiment_manager import proposal


def replace(result, name, value):
    path = Path(result.workspace) / name
    if isinstance(value, dict):
        write_json(path, value)
    else:
        path.write_text(value)
    next(a for a in result.artifacts if Path(a['path']) == path)['sha256'] = sha256(path)
    if name == 'experiment.json': refresh_experiment_evidence(result)


def test_accepted_notes_reach_analyst_and_next_manager_without_entering_measurements(framework, monkeypatch):
    root, config, _, _ = framework
    original = campaign.DeepAgentsWorker.run
    calls = []
    def run(self, role, prompt, output, *args, **kwargs):
        initial = dict(kwargs.get('initial_files') or {})
        calls.append((role, initial, prompt))
        result = original(self, role, prompt, output, *args, **kwargs)
        if role == 'code_reviewer':
            kind = 'implementation' if 'candidate.py' in initial else 'proposal'
            replace(result, 'review.json', {'blockers': [], 'recommendations': [kind + ' STATIC_LIMITATION']})
        return result
    monkeypatch.setattr(campaign.DeepAgentsWorker, 'run', run)
    result = campaign.run_campaign(root, config, 'notes')
    assert result['status'] == 'qualified', result
    folder = root / 'runs/notes'
    analyst = next(initial for role, initial, _ in calls if role == 'performance_analyst')
    notes = json.loads(analyst['review_notes.json'])
    assert notes['identity']['candidate_id'] == 'round-001'
    assert notes['identity']['parent_id'] == 'seed'
    assert notes['measurement_status'] == 'unverified_static_review'
    assert notes['implementation_review_status'] == 'accepted'
    assert [n['kind'] for n in notes['reviews']] == ['proposal', 'implementation']
    assert [n['review']['recommendations'] for n in notes['reviews']] == [
        ['proposal STATIC_LIMITATION'], ['implementation STATIC_LIMITATION']]
    for note in notes['reviews']:
        assert note['measurement_status'] == 'unverified_static_review'
        assert sha256(note['review_artifact']['path']) == note['review_artifact']['sha256']
        assert sha256(note['proposal_artifact']['path']) == note['proposal_artifact']['sha256']
    assert notes['reviews'][0]['reviewed_identity']['candidate_id'] == 'seed'
    assert notes['reviews'][1]['reviewed_identity']['code_sha256'] == notes['identity']['code_sha256']
    managers = [initial for role, initial, _ in calls if role == 'experiment_manager']
    assert 'review_notes.json' not in managers[0]
    assert json.loads(managers[1]['review_notes.json']) == notes
    assert json.loads(managers[1]['decision_facts.json'])['identity']['candidate_id'] == 'round-001'
    assert json.loads(analyst['decision_facts.json'])['identity']['candidate_id'] == 'round-001'
    assert json.loads(analyst['diagnostic_source_index.json'])['source_sha256'] == notes['identity']['code_sha256']
    accepted_candidate_proposal = next(record['proposal'] for record in CandidateArchive(folder / 'archive').records()
                                      if record['id'] == notes['identity']['candidate_id'])
    assert json.loads(analyst['experiment.json']) == accepted_candidate_proposal
    analyst_prompt = next(prompt for role, _, prompt in calls if role == 'performance_analyst')
    assert 'supported, contradicted or unknown' in analyst_prompt
    assert 'original comparison operators' in analyst_prompt
    for role, initial, prompt in calls:
        if role in {'experiment_manager', 'developer', 'performance_analyst'}:
            # Developer receives the lossless task through the focused handoff.
            full_task = initial['development_task.md'] if role == 'developer' else prompt
            assert 'MECHANISM EVIDENCE:' in full_task
        if role == 'developer':
            assert json.loads(initial['decision_facts.json'])['identity'] == {
                key: json.loads(initial['parent_feedback.json'])['measurement_identity'][key]
                for key in ('candidate_id', 'parent_id', 'code_sha256')}
        if role == 'code_reviewer' and 'candidate.py' in initial:
            assert 'MECHANISM EVIDENCE:' in prompt
            assert json.loads(initial['diagnostic_source_index.json'])['source_sha256'] == hashlib.sha256(
                initial['candidate.py'].encode()).hexdigest()
    for record in CandidateArchive(folder / 'archive').records():
        measured = campaign.archived_measurement_feedback(record)
        assert 'review_notes' not in measured and 'static_review_notes' not in measured
        assert 'STATIC_LIMITATION' not in json.dumps(measured)
    saved = read_json(folder / 'round-001-analysis-feedback.json')['analyst_interpretation']
    assert read_json(saved['static_review_notes']['path']) == notes
    assert sha256(saved['static_review_notes']['path']) == saved['static_review_notes']['sha256']
    assert any(e['event'] == 'static_review_notes' for e in verify_events(folder))


def test_revised_parent_and_repaired_submission_bind_only_the_final_accepted_reviews(framework, monkeypatch):
    root, config, _, _ = framework
    original = campaign.DeepAgentsWorker.run
    calls = []
    def run(self, role, prompt, output, *args, **kwargs):
        initial = dict(kwargs.get('initial_files') or {})
        stage = Path(output).parent.parent.name
        calls.append((stage, role, initial))
        result = original(self, role, prompt, output, *args, **kwargs)
        if stage.startswith('round-002-plan-revision-1'):
            replace(result, 'experiment.json', proposal('seed'))
        elif stage.startswith('round-002-proposal-review-submission'):
            replace(result, 'review.json', {'blockers': ['Revise absent mechanism'], 'recommendations': ['REJECTED_PLAN']})
        elif stage.startswith('round-002-review-submission'):
            replace(result, 'review.json', {'blockers': ['Repair incorrect implementation'], 'recommendations': ['REJECTED_CODE']})
        elif stage.startswith('round-002-review-repair-1'):
            replace(result, 'candidate.py', 'revision=30\n')
        elif stage.startswith('round-002-review-after-repair-1'):
            replace(result, 'review.json', {'blockers': [], 'recommendations': ['FINAL_REPAIRED_LIMITATION']})
        return result
    monkeypatch.setattr(campaign.DeepAgentsWorker, 'run', run)
    result = campaign.run_campaign(root, config, 'notes-repaired-parent')
    assert result['status'] == 'qualified', result
    folder = root / 'runs/notes-repaired-parent'
    notes = read_json(folder / 'interpretations/round-002-review-notes.json')
    assert notes['identity']['parent_id'] == 'seed'
    assert notes['identity']['code_sha256'] == hashlib.sha256(b'revision=30\n').hexdigest()
    plan, implementation = notes['reviews']
    assert plan['reviewed_identity']['candidate_id'] == 'seed'
    assert 'proposal-review-revision-1-submission-0' in plan['review_artifact']['path']
    assert 'plan-revision-1-submission-0' in plan['proposal_artifact']['path']
    assert 'review-after-repair-1-submission-0' in implementation['review_artifact']['path']
    assert implementation['reviewed_identity']['code_sha256'] == notes['identity']['code_sha256']
    assert implementation['review']['recommendations'] == ['FINAL_REPAIRED_LIMITATION']
    assert 'REJECTED_' not in json.dumps(notes)
    second_developer = next(initial for stage, role, initial in calls if stage.startswith('round-002-develop-'))
    assert json.loads(second_developer['decision_facts.json'])['identity']['candidate_id'] == 'seed'
    assert json.loads(second_developer['comparison.json'])['identity']['current_id'] == 'round-001'
    revised_review = next(initial for stage, role, initial in calls
                          if stage.startswith('round-002-proposal-review-revision-1'))
    assert json.loads(revised_review['decision_facts.json'])['identity']['candidate_id'] == 'seed'


@pytest.mark.parametrize('failure', ['syntax', 'review'])
def test_unaccepted_submission_has_no_accepted_implementation_note(framework, monkeypatch, failure):
    root, config, _, _ = framework
    config.update(max_rounds=1, review_repair_attempts=0)
    original = campaign.DeepAgentsWorker.run
    analysts = []
    if failure == 'syntax':
        monkeypatch.setattr(campaign, 'check_candidate_code', lambda _: {'passed': False, 'reason': 'fixture failure'})
    def run(self, role, prompt, output, *args, **kwargs):
        initial = kwargs.get('initial_files') or {}
        if role == 'performance_analyst':
            analysts.append(initial)
        result = original(self, role, prompt, output, *args, **kwargs)
        if failure == 'review' and role == 'code_reviewer' and 'candidate.py' in initial:
            replace(result, 'review.json', {'blockers': ['Unresolved correctness defect'], 'recommendations': ['NOT_ACCEPTED']})
        return result
    monkeypatch.setattr(campaign.DeepAgentsWorker, 'run', run)
    result = campaign.run_campaign(root, config, 'notes-failed-' + failure)
    assert result['status'] == 'not_qualified', result
    notes = json.loads(analysts[0]['review_notes.json'])
    assert notes['implementation_review_status'] == 'not_accepted'
    assert [note['kind'] for note in notes['reviews']] == ['proposal']
    assert notes['identity']['candidate_id'] == 'round-001'
    assert 'NOT_ACCEPTED' not in json.dumps(notes)
    facts = json.loads(analysts[0]['decision_facts.json'])
    assert facts['identity']['candidate_id'] == 'round-001'
    assert facts['cases'] == [] and facts['qualified'] is None


def test_rejected_proposal_preserves_last_measured_review_notes_with_original_identity(framework, monkeypatch):
    root, config, _, _ = framework
    config['max_rounds'] = 3
    original = campaign.DeepAgentsWorker.run
    third_inputs = []
    def run(self, role, prompt, output, *args, **kwargs):
        stage = Path(output).parent.parent.name
        if stage.startswith('round-003-plan-'):
            third_inputs.append(kwargs['initial_files'])
        result = original(self, role, prompt, output, *args, **kwargs)
        if stage.startswith('round-002-proposal-review'):
            replace(result, 'review.json', {'blockers': ['Unimplemented proposal'], 'recommendations': []})
        return result
    monkeypatch.setattr(campaign.DeepAgentsWorker, 'run', run)
    result = campaign.run_campaign(root, config, 'notes-rejected-proposal')
    assert result['status'] == 'not_qualified', result
    assert len(third_inputs) == 1
    assert json.loads(third_inputs[0]['review_notes.json'])['identity']['candidate_id'] == 'round-001'
    assert json.loads(third_inputs[0]['decision_facts.json'])['identity']['candidate_id'] == 'round-001'
    assert not (root / 'runs/notes-rejected-proposal/interpretations/round-002-review-notes.json').exists()


@pytest.mark.parametrize('role', ['experiment_manager', 'performance_analyst'])
@pytest.mark.parametrize('backend', ['native', 'json_action'])
def test_new_interpretation_and_fact_inputs_are_readonly_in_installed_worker_graph(tmp_path, monkeypatch, role, backend):
    names = ['review_notes.json', 'decision_facts.json']
    if role == 'performance_analyst':
        names.extend(['diagnostic_source_index.json', 'experiment.json'])
    provider = provider_for(tmp_path, monkeypatch, request_limit=len(names) + 1)
    initial = {name: json.dumps({'marker': name}) for name in names}
    initial['archive.json'] = json.dumps([{'id': 'base', 'correctness': 'passed'}])
    calls = []
    def transport(payload):
        calls.append(payload)
        submit = 'submit_experiment' if role == 'experiment_manager' else 'submit_analysis'
        assert bound_tools(payload, backend) == {'ls', 'glob', 'grep', 'read_file', 'read_json', submit}
        if len(calls) <= len(names):
            return tool_response(backend, 'read_json', {'path': '/' + names[len(calls)-1], 'pointer': '/marker'}, str(len(calls)))
        for name in names:
            assert name in json.dumps(payload['input'])
        args = proposal() if role == 'experiment_manager' else {'content': 'Static opinions remain unverified; measured facts are separate.'}
        return tool_response(backend, submit, args, 'submit')
    monkeypatch.setattr(provider, '_transport', transport)
    artifact = 'experiment.json' if role == 'experiment_manager' else 'analysis.md'
    result = DeepAgentsWorker(provider, backend, explicit_submission=True).run(
        role, 'Read the supplied immutable evidence and submit.', tmp_path/'workers',
        required_artifacts=[artifact], initial_files=initial)
    assert result.audit['requests_used'] == len(names) + 1
    for name, text in initial.items():
        assert (Path(result.workspace)/name).read_text() == text


@pytest.mark.parametrize('key', ['review_notes', 'static_review_notes'])
def test_measured_parent_loader_rejects_static_interpretation_fields(tmp_path, key):
    code = tmp_path/'candidate.py'; code.write_text('pass\n')
    path = write_json(tmp_path/'round-001-feedback.json', {'measurement_identity': {
        'candidate_id': 'round-001', 'parent_id': 'seed', 'code_sha256': sha256(code)}, key: {}})
    record = {'id': 'round-001', 'parent_id': 'seed', 'code': {'sha256': sha256(code)},
              'evidence': [{'path': str(path), 'sha256': sha256(path)}]}
    with pytest.raises(ValueError, match='not a measured parent artifact'):
        campaign.archived_measurement_feedback(record)
