"""Measured execution diagnostics must reach later autonomous decisions."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import pytest

from bioalgo.campaign_evidence import semantics_feedback
from bioalgo.campaign_feedback import decision_summary
from bioalgo.feedback_paging import feedback_initial_files
from bioalgo import copykat_campaign as campaign
from test_copykat_campaign_flow import framework, refresh_experiment_evidence
from bioalgo.util import sha256

FIXTURE = Path(__file__).parent / 'fixtures/c15_semantics_failure.json'


def recorded_semantics(tmp_path):
    data = json.loads(FIXTURE.read_text())
    for name, case in data['cases'].items():
        text = case.pop('log_text')
        assert hashlib.sha256(text.encode()).hexdigest() == case.pop('log_sha256')
        log = tmp_path / (name + '.log')
        log.write_text(text)
        case['job']['log_path'] = str(log)
    return data


def test_actual_c15_twelve_failed_cases_preserve_verdict_and_reveal_location(tmp_path):
    data = recorded_semantics(tmp_path)
    before = deepcopy(data)
    view = semantics_feedback(data)
    assert data == before
    original = deepcopy(view)
    cases = original['execution'].pop('case_diagnostics')
    original['execution'].pop('diagnostic_provenance')
    assert original == data['checks']
    assert set(cases) == set(data['checks']['execution']['failed_cases'])
    assert len(cases) == 12
    for name, row in cases.items():
        assert row['status'] == 'failed' and row['exit_code'] == 1
        assert row['python_exception'] == {'exception_class': 'IndexError', 'candidate_line': 233,
                                          'provenance': 'candidate_writable_python_traceback'}
        assert row['elapsed_seconds'] == data['cases'][name]['job']['elapsed_seconds']
        assert row['oom_confirmed'] is None
    encoded = json.dumps(view)
    for private in ('/work/', str(tmp_path), 'out of bounds', 'reference_count', 'log_path', 'log_text'):
        assert private not in encoded


def test_passed_and_historical_cases_leave_existing_checks_unchanged():
    for value in [
        {'checks': {'execution': {'status': 'passed', 'failed_cases': []}}},
        {'checks': {'execution': {'status': 'passed', 'failed_cases': []}},
         'cases': {'original': {'status': 'completed'}}},
        {'checks': {'execution': {'status': 'failed', 'failed_cases': ['original']}}},
    ]:
        assert semantics_feedback(value) == value['checks']


def test_missing_log_schema_failure_and_exit137_do_not_invent_runtime_cause(tmp_path):
    cases = {
        'missing-log': {'status': 'failed', 'job': {'exit_code': 1, 'log_path': str(tmp_path/'missing')}},
        'invalid-output': {'status': 'failed', 'job': {'status': 'completed', 'exit_code': 0}},
        'killed': {'status': 'failed', 'job': {'exit_code': 137}},
    }
    view = semantics_feedback({'checks': {'execution': {'status': 'failed', 'failed_cases': list(cases)}}, 'cases': cases})
    for row in view['execution']['case_diagnostics'].values():
        assert row['python_exception'] is None and row['oom_confirmed'] is None
    assert view['execution']['case_diagnostics']['invalid-output']['exit_code'] == 0


def test_diagnostics_remain_available_in_complete_feedback_and_bounded_preview(tmp_path):
    data = recorded_semantics(tmp_path)
    feedback = {'measurement_identity': {'candidate_id': 'round-001', 'code_sha256': data['candidate_sha256']},
                'input_semantics': semantics_feedback(data), 'gates': {'qualified': False, 'checks': {'semantics': False}}}
    files = feedback_initial_files(feedback)
    assert json.loads(files['feedback.json'])['input_semantics'] == feedback['input_semantics']
    preview = json.loads(decision_summary(feedback))
    assert preview['input_semantics']['execution']['case_diagnostics']['original']['python_exception']['candidate_line'] == 233
    assert preview['gates']['qualified'] is False


def test_failed_semantics_diagnostics_reach_analyst_planner_and_developer(framework, monkeypatch):
    root, config, roles, replays = framework
    original = campaign.DeepAgentsWorker.run
    fixture = recorded_semantics(root)
    checks_before = deepcopy(fixture['checks'])
    seen = []
    def audit(project, candidate, observation, output, *args, **kwargs):
        result = deepcopy(fixture)
        result.update(status='failed', candidate_sha256=candidate['code_sha256'])
        for case in result['cases'].values():
            case['candidate_sha256'] = candidate['code_sha256']
        return result
    monkeypatch.setattr(campaign, 'audit_semantics', audit)
    def run(self, role, prompt, output, required_artifacts, initial_files=None, **kwargs):
        files = initial_files or {}
        if role in ('experiment_manager', 'developer', 'performance_analyst') and 'feedback.json' in files:
            feedback = json.loads(files['feedback.json'])
            if 'input_semantics' in feedback:
                seen.append(role)
                info = feedback['input_semantics']['execution']
                assert info['status'] == 'failed'
                assert info['failed_cases'] == checks_before['execution']['failed_cases']
                assert info['case_diagnostics']['original']['python_exception']['candidate_line'] == 233
                assert feedback['measurement_scope']['status'] == 'stopped_after_input_contract_failure'
        result = original(self, role, prompt, output, required_artifacts, initial_files=initial_files, **kwargs)
        if role == 'experiment_manager':
            # This fixture's selected parent failed correctness, so use the
            # existing required repair action instead of its default refine.
            path = Path(result.workspace) / 'experiment.json'
            doc = json.loads(path.read_text())
            doc['action'] = 'repair'
            path.write_text(json.dumps(doc))
            next(item for item in result.artifacts if Path(item['path']) == path)['sha256'] = sha256(path)
            refresh_experiment_evidence(result)
        return result
    monkeypatch.setattr(campaign.DeepAgentsWorker, 'run', run)
    result = campaign.run_campaign(root, config, 'failed-semantics-diagnostics')
    assert result['status'] == 'not_qualified', result
    assert set(seen) == {'experiment_manager', 'developer', 'performance_analyst'}
    assert not replays
    assert fixture['checks'] == checks_before
    folder = root / 'runs/failed-semantics-diagnostics'
    assert not list(folder.glob('*delivery'))
    assert not list((folder/'stages').glob('round-*-development'))
