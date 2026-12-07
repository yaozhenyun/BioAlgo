"""Recovery/context regression tests; all process, container and model calls are fakes."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from bioalgo import execution as ex
from bioalgo import real_execution as rx
from bioalgo.autonomous_context import feedback_for_model, machine_contract, revision_instruction
from bioalgo.autonomous_gates import DEFAULT_SCENARIOS, assess_simulation
from bioalgo.autonomous_runtime import Journal, compact_feedback
from bioalgo.provider import ProviderError
from bioalgo.util import read_json, sha256, write_json


@pytest.mark.parametrize('state', ['queued', 'running', 'pending', 'submitted', 'unknown', 'unknown_after_restart', None])
def test_unresolved_job_never_seals_or_restarts_stage(tmp_path, state):
    journal = Journal(tmp_path)
    calls = []
    def operation(out):
        calls.append(out)
        write_json(out / 'jobs/candidate/job.json', {'status': state})
        return {'status': 'failed', 'reason': 'Poll timeout is not execution failure'}
    with pytest.raises(ex.UnresolvedJobError, match='Unresolved candidate job'):
        journal.stage('stage', {}, operation)
    assert not (tmp_path / 'stage/complete.json').exists()
    with pytest.raises(ex.UnresolvedJobError):
        journal.stage('stage', {}, operation)
    assert len(calls) == 1


def fake_observer(monkeypatch, observations, states, *, live=True):
    runner = object.__new__(ex.JobRunner)
    runner._threads = {}
    calls, snapshots = [], []
    observed, snapshots_iter = iter(observations), iter(states)
    def wait(job_id, timeout):
        calls.append((job_id, timeout))
        value = next(observed)
        if isinstance(value, Exception):
            raise value
        return value
    def snapshot(job_id):
        snapshots.append(job_id)
        return next(snapshots_iter)
    runner.wait, runner.get_job_status = wait, snapshot
    monkeypatch.setattr(ex, '_process_identity', lambda pid: 'same-start' if live else None)
    return runner, calls, snapshots


def test_observation_timeout_continues_same_verified_handle(monkeypatch):
    job = {'id': 'one', 'status': 'running', 'supervisor_pid': 123, 'supervisor_identity': 'same-start',
           'created_at': ex.time.time(), 'spec': {'timeout': 120}}
    done = dict(job, status='completed', exit_code=0)
    runner, calls, snapshots = fake_observer(monkeypatch,
        [TimeoutError('poll1'), TimeoutError('poll2'), done], [dict(job, status='queued'), job])
    assert runner.wait_until_terminal('one', observation_seconds=1) == done
    assert calls == [('one', 1)] * 3 and snapshots == ['one', 'one']


@pytest.mark.parametrize('state', ['queued', 'running', 'unknown_after_restart', 'unknown'])
def test_unverified_job_is_not_interpreted_as_terminal(monkeypatch, state):
    job = {'id': 'one', 'status': state, 'supervisor_pid': 123, 'supervisor_identity': 'same-start'}
    runner, calls, _ = fake_observer(monkeypatch, [TimeoutError('poll')], [job], live=False)
    with pytest.raises(ex.UnresolvedJobError) as error:
        runner.wait_until_terminal('one', observation_seconds=1)
    assert error.value.job == job and len(calls) == 1


def test_real_execution_timeout_is_a_terminal_failure(monkeypatch):
    job = {'id': 'one', 'status': 'timed_out', 'exit_code': 137}
    runner, calls, _ = fake_observer(monkeypatch, [job], [], live=False)
    assert runner.wait_until_terminal('one') == job
    assert len(calls) == 1


def test_dead_local_thread_is_not_masked_by_live_owner_process(monkeypatch):
    job = {'id': 'one', 'status': 'running', 'supervisor_pid': 123, 'supervisor_identity': 'same-start'}
    runner, calls, _ = fake_observer(monkeypatch, [TimeoutError('poll')], [job], live=True)
    runner._threads['one'] = SimpleNamespace(is_alive=lambda: False)
    with pytest.raises(ex.UnresolvedJobError):
        runner.wait_until_terminal('one', observation_seconds=1)
    assert len(calls) == 1


@pytest.mark.parametrize('created', [None, 0])
def test_live_remote_owner_without_current_deadline_is_unresolved(monkeypatch, created):
    job = {'id': 'one', 'status': 'running', 'supervisor_pid': 123, 'supervisor_identity': 'same-start',
           'created_at': created, 'spec': {'timeout': 120}}
    runner, calls, _ = fake_observer(monkeypatch, [TimeoutError('poll')], [job], live=True)
    with pytest.raises(ex.UnresolvedJobError, match='bounded job deadline'):
        runner.wait_until_terminal('one')
    assert len(calls) == 1


def test_immediate_pending_snapshot_does_not_busy_loop(monkeypatch):
    job = {'id': 'one', 'status': 'pending', 'supervisor_pid': 123, 'supervisor_identity': 'same-start'}
    runner, calls, _ = fake_observer(monkeypatch, [job, dict(job, status='completed')], [])
    runner._threads['one'] = SimpleNamespace(is_alive=lambda: True)
    delays = []
    monkeypatch.setattr(ex.time, 'sleep', delays.append)
    assert runner.wait_until_terminal('one')['status'] == 'completed'
    assert delays == [.05] and len(calls) == 2


def test_resumed_attempt_never_overwrites_failure_or_result_evidence(tmp_path):
    journal = Journal(tmp_path)
    def initial(out):
        write_json(out / 'result.json', {'partial': 'first'})
        raise RuntimeError('first failure')
    with pytest.raises(RuntimeError, match='first failure'):
        journal.stage('batch', {}, initial, resume_incomplete=True)
    target = tmp_path / 'batch/attempt-000'
    original = {name: sha256(target / name) for name in ('failure.json', 'result.json')}
    def second(out):
        raise RuntimeError('second failure')
    with pytest.raises(RuntimeError, match='second failure'):
        journal.stage('batch', {}, second, resume_incomplete=True)
    assert read_json(target / 'failure-001.json')['reason'] == 'second failure'
    result = journal.stage('batch', {}, lambda out: {'complete': True}, resume_incomplete=True)
    assert result == read_json(target / 'result-001.json') == {'complete': True}
    assert {name: sha256(target / name) for name in original} == original
    assert journal.stage('batch', {}, lambda out: pytest.fail('rerun'), resume_incomplete=True) == result


def test_application_propagates_unresolved_job_without_false_failure(tmp_path, monkeypatch):
    from bioalgo import live
    obs = write_json(tmp_path / 'obs.json', {'storage_format': 'npz'})
    code = tmp_path / 'candidate.py'
    code.write_text('raise RuntimeError("Not executed")')
    candidate = {'id': 'Candidate', 'code_artifact': str(code), 'code_sha256': sha256(code),
                 'origin': 'build_time_reference', 'io_contract': 'npz_v1', 'arguments': []}
    def export(observation, workspace, *, io_contract):
        assert io_contract == 'npz_v1'
        workspace.mkdir()
        np.savez_compressed(workspace / 'input.npz', counts=np.ones((2, 3), dtype=int))
        return workspace / 'input.npz'
    class FakeRunner:
        def __init__(self, *args):
            pass
        def submit_job(self, *args, **kwargs):
            return {'id': 'candidate', 'status': 'queued'}
        def wait_until_terminal(self, *args, **kwargs):
            raise ex.UnresolvedJobError({'id': 'candidate', 'status': 'unknown_after_restart'}, 'Unresolved fixture')
    monkeypatch.setattr(live, 'export_candidate_inputs', export)
    monkeypatch.setattr(rx, 'JobRunner', FakeRunner)
    with pytest.raises(ex.UnresolvedJobError):
        rx.apply_candidate(obs, candidate, tmp_path / 'application', image='fixture')
    app = read_json(tmp_path / 'application/application.json')
    assert app['status'] == 'unresolved' and app['job']['status'] == 'unknown_after_restart'
    assert 'prediction' not in app


def test_partial_batch_reuses_completed_worlds_and_preserves_old_attempt(tmp_path):
    parent = Journal(tmp_path)
    calls = []
    interrupted = False
    def batch(out):
        child = Journal(out / 'cases')
        rows = []
        for index in range(3):
            def world(target, index=index):
                nonlocal interrupted
                calls.append(index)
                if index == 1 and not interrupted:
                    interrupted = True
                    raise RuntimeError('Synthetic interrupted world, no external job')
                write_json(target / 'prediction.json', {'world': index})
                return {'world': index}
            rows.append(child.stage('world-' + str(index), {'world': index}, world))
        return rows
    with pytest.raises(RuntimeError, match='interrupted world'):
        parent.stage('batch', {'protocol': 'fixed'}, batch, resume_incomplete=True)
    completed = tmp_path / 'batch/attempt-000/cases/world-0/complete.json'
    digest = sha256(completed)
    prior_failure = tmp_path / 'batch/attempt-000/cases/world-1/attempt-000/failure.json'
    failure_digest = sha256(prior_failure)
    result = parent.stage('batch', {'protocol': 'fixed'}, batch, resume_incomplete=True)
    assert result == [{'world': 0}, {'world': 1}, {'world': 2}]
    assert calls == [0, 1, 1, 2]  # The completed world was not rerun.
    assert sha256(completed) == digest and sha256(prior_failure) == failure_digest
    assert len(list((tmp_path / 'batch').glob('attempt-*'))) == 1
    assert len(list((tmp_path / 'batch/attempt-000').glob('resumed-*.json'))) == 1
    assert parent.stage('batch', {'protocol': 'fixed'}, lambda out: pytest.fail('reran'), resume_incomplete=True) == result


def test_incomplete_batch_cannot_resume_with_changed_inputs(tmp_path):
    journal = Journal(tmp_path)
    def stop(out):
        raise RuntimeError('before any external job')
    with pytest.raises(RuntimeError):
        journal.stage('batch', {'hash': 'a'}, stop, resume_incomplete=True)
    with pytest.raises(ValueError, match='Incomplete stage inputs changed'):
        journal.stage('batch', {'hash': 'b'}, lambda out: pytest.fail('changed protocol'), resume_incomplete=True)


@pytest.mark.parametrize('kind', ['model_steps', 'framework_runtime', 'framework_value'])
def test_only_known_worker_step_exhaustion_is_repairable(tmp_path, monkeypatch, kind):
    import deepagents
    from langgraph.errors import GraphRecursionError
    from bioalgo.workers import DeepAgentsWorker
    error = {'model_steps': GraphRecursionError('steps exhausted'),
             'framework_runtime': RuntimeError('framework defect'),
             'framework_value': ValueError('configuration defect')}[kind]
    class Graph:
        nodes = {}
        def invoke(self, *args, **kwargs):
            raise error
    monkeypatch.setattr(deepagents, 'create_deep_agent', lambda **kwargs: Graph())
    provider = SimpleNamespace(configured=True, model='fixture', request_count=0)
    worker = DeepAgentsWorker(provider)
    if kind == 'model_steps':
        with pytest.raises(ProviderError) as raised:
            worker.run('developer', 'Fixture only', tmp_path)
        assert raised.value.category == 'worker_iteration_limit'
        assert raised.value.original_exception is error and raised.value.__cause__ is error
    else:
        with pytest.raises(type(error)) as raised:
            worker.run('developer', 'Fixture only', tmp_path)
        assert raised.value is error


def typical_feedback():
    rows = []
    for method in ('rna-reference', 'pooled-v4-1', 'api-r001'):
        for seed in (95101, 95107):
            for scenario in DEFAULT_SCENARIOS:
                rows.append({'candidate': method, 'seed': seed, 'scenario': scenario, 'failure': None,
                    'E1': {'rmse': .2345678901234567, 'coverage': .9876543209876543,
                           'n_eligible': 81000, 'n_callable': 80000,
                           'gain_f1': .4567890123456789, 'loss_f1': .3456789012345678,
                           'predicted_events': 321.}})
    batch = {'rows': rows, 'scenarios': list(DEFAULT_SCENARIOS)}
    return {'development': compact_feedback(batch),
        'gates': assess_simulation(rows, 'api-r001', [95101, 95107], DEFAULT_SCENARIOS),
        'input_semantics': {'masked_count_invariance': {'status': 'failed', 'max_common_prediction_difference': .4}},
        'review_recommendations': ['Keep the machine contract unchanged'],
        'analysis': 'PRIORITY_ANALYST_FINDING: explain the measured failure. ' + 'Detailed analysis. ' * 300}


def test_structured_feedback_fixes_actual_prefix_truncation(tmp_path):
    feedback = typical_feedback()
    original = json.dumps(feedback, ensure_ascii=False)
    old = original[:16000]
    with pytest.raises(json.JSONDecodeError):
        json.loads(old)
    text = feedback_for_model(feedback)
    result = json.loads(text)
    assert len(text) <= 16000 < len(original)
    assert result['gates']['checks'] == feedback['gates']['checks']
    assert result['input_semantics'] == feedback['input_semantics']
    assert result['analysis'].startswith('PRIORITY_ANALYST_FINDING:')
    assert len(result['development']) == 21
    for old_row, new_row in zip(feedback['development'], result['development']):
        assert all(new_row[key] == old_row[key] for key in ('method', 'scenario', 'planned', 'metrics'))
    write_json(tmp_path / 'length_evidence.json', {'previous_feedback_chars': len(original),
        'summary_chars': len(text), 'previous_prefix_valid_json': False})


def test_feedback_retains_all_failure_denominators_with_long_logs():
    feedback = typical_feedback()
    for row in feedback['development']:
        row['failures'] = ['Synthetic traceback ' + str(i) + '\n' + 'x' * 3000 for i in range(row['planned'])]
    result = json.loads(feedback_for_model(feedback))
    for row in result['development']:
        assert row['planned'] == row['failed'] == 2
        assert row['failure_examples_omitted'] + len(row['failure_examples']) == 2
        assert all(metric['defined'] == 2 for metric in row['metrics'].values())


def test_feedback_preserves_complete_review_when_it_fits():
    feedback = {'code_review': {'blockers': ['Full explanation ' + 'x' * 600 + ' final cause'],
                              'recommendations': ['Keep the precise context']}}
    assert json.loads(feedback_for_model(feedback)) == feedback


def test_compressed_traceback_preserves_terminal_exception():
    feedback = typical_feedback()
    feedback['development'][0]['failures'] = [
        'Traceback (most recent call last):\n' + 'framework detail\n' * 200 +
        'NameError: missing_fixture_symbol']
    compact = json.loads(feedback_for_model(feedback))
    example = compact['development'][0]['failure_examples'][0]
    assert 'Traceback' in example and 'NameError: missing_fixture_symbol' in example
    assert compact['development'][0]['failed'] == 1


def test_model_contract_reports_exact_budgets_and_mask_guarantees():
    data = machine_contract({'candidate_timeout_seconds': 180, 'execution_limits': {'memory_limit': '8g', 'cpu_limit': 1}},
                            {'timeout_seconds': 600})
    assert data['execution_limits'] == {'memory_limit': '8g', 'cpu_limit': 1}
    assert data['simulation_timeout_seconds'] == 180 and data['real_timeout_seconds'] == 600
    assert data['semantics']['memory_limit'] == '1g'
    assert 'True=observed/assayed, False=missing' in data['inputs']['count_mask']
    assert '0-based half-open' in data['inputs']['starts_ends']
    assert 'Reproducible bugs' in data['review_policy']


@pytest.mark.parametrize('feedback', [
    {'code_review': {'blockers': ['A reproducible fixture defect']}},
    {'syntax_or_revision_failure': {'passed': False}},
    {'input_semantics': {'mask': {'status': 'failed'}}, 'gates': {'qualified': False}},
    {'real_execution_failure': 'Fixture execution failed'},
    {'development': [{'failures': ['Synthetic execution exception']}], 'gates': {'qualified': False}},
    {'previous_validation_now_consumed_as_development': [{'failures': ['Execution failed']}]},
    {'gates': {'checks': {'no_execution_failures': False}}},
])
def test_correctness_failure_requests_minimal_model_repair(feedback):
    instruction = revision_instruction(feedback)
    assert 'minimal correctness repair' in instruction
    assert 'Preserve the existing statistical mechanism' in instruction
    assert 'complete repaired candidate yourself' in instruction
    assert 'measured performance improvement' not in instruction


def test_performance_failure_requests_measured_revision():
    instruction = revision_instruction({'gates': {'qualified': False},
        'input_semantics': {'mask': {'status': 'passed'}}})
    assert 'measured performance improvement' in instruction
    assert 'fixed evaluation gates' in instruction


def test_controller_sends_contract_to_reviewer_and_stage_specific_developer_prompts(tmp_path, monkeypatch):
    from test_autonomous_controller import ControllerHarness
    harness = ControllerHarness(tmp_path, monkeypatch, ['syntax', 'coverage', 'good'])
    result = harness.run()
    assert result['status'] == 'qualified'
    developers = [call['prompt'] for call in harness.model_calls if call['role'] == 'developer']
    assert 'minimal correctness repair' in developers[1]
    assert 'measured performance improvement' in developers[2]
    reviewer = next(call['prompt'] for call in harness.model_calls if call['role'] == 'code_reviewer')
    for token in ('True=observed/assayed', '"memory_limit": "8g"',
                  '"simulation_timeout_seconds": 180', '"real_timeout_seconds": 60', '<candidate_contract>'):
        assert token in reviewer
    assert 'Your only output is review.json' in reviewer
