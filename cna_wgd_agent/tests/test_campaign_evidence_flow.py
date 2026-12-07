"""Offline controller integration; no model/candidate evaluation is started."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from bioalgo import copykat_campaign as campaign
from bioalgo.campaign_evidence import paired_comparison, comparison_initial_files
from bioalgo.campaign_feedback import encode_feedback
from bioalgo.experiment_manager import CandidateArchive
from bioalgo.experiment_manager import validate_proposal
from bioalgo.util import read_json, write_json, sha256
from test_copykat_campaign_flow import framework, refresh_experiment_evidence
from test_experiment_manager import proposal


def capture_roles(monkeypatch):
    original = campaign.DeepAgentsWorker.run
    captures = []
    def run(self, role, prompt, output, required_artifacts, initial_files=None, **kwargs):
        captures.append((role, deepcopy(initial_files or {}), prompt))
        return original(self, role, prompt, output, required_artifacts, initial_files=initial_files, **kwargs)
    monkeypatch.setattr(campaign.DeepAgentsWorker, 'run', run)
    return captures


def test_large_feedback_pages_reach_all_campaign_roles(framework, monkeypatch):
    from bioalgo.feedback_paging import feedback_initial_files, restore_feedback
    root, config, _, _ = framework
    captures = capture_roles(monkeypatch)
    originals = []

    def oversized(document, name='feedback.json', **kwargs):
        document = deepcopy(document)
        # Enough exact numeric evidence to exceed the former 220000-char file.
        if isinstance(document, list):
            document[0]['summary']['pagination_regression_evidence'] = list(range(50000))
        else:
            document['pagination_regression_evidence'] = list(range(50000))
        files = feedback_initial_files(document, name, **kwargs)
        originals.append((name, document, files))
        return files

    monkeypatch.setattr(campaign, 'feedback_initial_files', oversized)
    result = campaign.run_campaign(root, config, 'large-feedback-fixture')
    assert result['status'] == 'qualified', result  # Mocked control flow, not scientific qualification.
    assert originals
    for name, original, files in originals:
        assert restore_feedback(files, name) == original
        assert all(len(text.encode('utf-8')) <= 220000 for text in files.values())
    # Ordinary reviewers receive source-bound facts, not the full feedback;
    # repair/developer and decision roles consume the full measured tables.
    for role in ('experiment_manager', 'developer', 'performance_analyst'):
        role_files = [files for actual, files, _ in captures if actual == role]
        assert any(any('.part-' in name and not name.startswith('comparison') for name in files)
                   for files in role_files), role
    assert len([1 for role, _, _ in captures if role == 'experiment_manager']) == 2
    analyst_files = [files for role, files, _ in captures if role == 'performance_analyst']
    assert analyst_files and all(any(name.startswith('archive.part-') for name in files)
                                 for files in analyst_files)
    for files in analyst_files:
        restored = restore_feedback(files, 'archive.json')
        assert restored[0]['summary']['pagination_regression_evidence'] == list(range(50000))


def test_research_brief_reserves_complete_lessons_and_marks_excerpt():
    research, lessons = 'R'*22000, 'L'*7500+'frozen-tail'
    brief = campaign.bounded_research_brief(research, lessons)
    assert len(brief) == 24000
    assert '[Research synthesis excerpt:' in brief
    assert brief.endswith(lessons)
    assert 'Research synthesis excerpt' not in campaign.bounded_research_brief('short research', lessons)
    with pytest.raises(ValueError, match='Complete frozen lessons'):
        campaign.bounded_research_brief('research', 'L'*24000)


def test_controller_passes_nonseed_actual_parent_and_archive_bound_measurements(framework, monkeypatch):
    root, config, _, _ = framework
    captures = capture_roles(monkeypatch)
    result = campaign.run_campaign(root, config, 'evidence-parent-fixture')
    assert result['status'] == 'qualified', result
    developers = [files for role, files, _ in captures if role == 'developer']
    assert json.loads(developers[1]['parent_feedback.json'])['measurement_identity']['candidate_id'] == 'round-001'
    assert json.loads(developers[1]['comparison.json'])['identity']['current_id'] == 'round-001'
    records = CandidateArchive(root/'runs/evidence-parent-fixture/archive').records()
    child = next(r for r in records if r['id'] == 'round-002')
    measured = campaign.archived_measurement_feedback(child)
    assert measured['measurement_identity']['parent_id'] == 'round-001'
    evidence = [Path(e['path']).name for e in child['evidence']]
    assert 'round-002-comparison.json' in evidence and 'round-002-feedback.json' in evidence
    analysts = [files for role, files, _ in captures if role == 'performance_analyst']
    assert analysts[0]['parent.py'] == 'revision=0\n'
    for files in analysts:
        changes = json.loads(files['parent_change_facts.json'])
        measured_current = json.loads(files['feedback.json'])['measurement_identity']
        measured_parent = json.loads(files['parent_feedback.json'])['measurement_identity']
        assert changes['identity']['current_id'] == measured_current['candidate_id']
        assert changes['identity']['selected_parent_id'] == measured_parent['candidate_id']
        assert changes['identity']['selected_parent_code_sha256'] == measured_parent['code_sha256']
        assert changes['checks']['coverage']['current'] is True
    assert 'analyst_interpretation' not in campaign.archived_measurement_feedback(records[0])
    interpretation = read_json(root/'runs/evidence-parent-fixture/round-001-analysis-feedback.json')['analyst_interpretation']
    assert interpretation['candidate_id'] == 'round-001'
    assert interpretation['status'] == 'unverified_hypotheses_not_measurements'
    assert measured['real_public_selection']['execution_summary']['status'] == 'completed'


def test_other_branch_keeps_parent_feedback_distinct_from_latest_comparison(framework, monkeypatch):
    root, config, _, _ = framework
    original = campaign.DeepAgentsWorker.run
    seen = []
    def branch(self, role, prompt, output, required_artifacts, initial_files=None, **kwargs):
        if role == 'developer':
            seen.append(deepcopy(initial_files))
        result = original(self, role, prompt, output, required_artifacts, initial_files=initial_files, **kwargs)
        if role == 'experiment_manager' and self.round == 2:
            path = Path(result.workspace)/'experiment.json'
            proposal = read_json(path); proposal['parent_id'] = 'seed'; write_json(path, proposal)
            for artifact in result.artifacts:
                if Path(artifact['path']) == path:
                    artifact['sha256'] = sha256(path)
            refresh_experiment_evidence(result)
        return result
    monkeypatch.setattr(campaign.DeepAgentsWorker, 'run', branch)
    result = campaign.run_campaign(root, config, 'evidence-branch-fixture')
    assert result['status'] == 'qualified', result
    second = seen[1]
    assert json.loads(second['parent_feedback.json'])['measurement_identity']['candidate_id'] == 'seed'
    assert json.loads(second['comparison.json'])['identity']['current_id'] == 'round-001'
    assert json.loads(second['feedback.json'])['measurement_identity']['candidate_id'] == 'round-001'


@pytest.mark.parametrize('failure', ['syntax', 'review'])
def test_unmeasured_current_candidate_never_inherits_seed_scores(framework, monkeypatch, failure):
    root, config, _, _ = framework
    config.update(max_rounds=1, review_repair_attempts=0)
    original = campaign.DeepAgentsWorker.run
    if failure == 'syntax':
        monkeypatch.setattr(campaign, 'check_candidate_code', lambda _: {'passed': False, 'reason': 'fixture parse error'})
    else:
        def reject(self, role, prompt, output, required_artifacts, initial_files=None, **kwargs):
            result = original(self, role, prompt, output, required_artifacts, initial_files=initial_files, **kwargs)
            if role == 'code_reviewer' and 'candidate.py' in (initial_files or {}):
                path = Path(result.workspace)/'review.json'
                write_json(path, {'blockers': ['fixture inaccurate documentation'], 'recommendations': []})
                for artifact in result.artifacts:
                    if Path(artifact['path']) == path:
                        artifact['sha256'] = sha256(path)
            return result
        monkeypatch.setattr(campaign.DeepAgentsWorker, 'run', reject)
    result = campaign.run_campaign(root, config, 'evidence-unmeasured-'+failure)
    assert result['status'] == 'not_qualified', result
    folder = root/'runs'/('evidence-unmeasured-'+failure)
    measured = read_json(folder/'round-001-feedback.json')
    assert measured['measurement_identity']['candidate_id'] == 'round-001'
    assert 'development_by_seed' not in measured and 'real_public_selection' not in measured
    compared = read_json(folder/'round-001-comparison.json')
    assert compared['summary']['current_cases'] == 0
    assert compared['summary']['matched_case_worlds'] == 0
    assert all(c['status'] == 'current_not_measured' for c in compared['cases'])


def test_bound_parent_loader_rejects_interpretation_identity_and_changed_artifact(tmp_path):
    code = tmp_path/'candidate.py'; code.write_text('pass\n')
    path = write_json(tmp_path/'round-001-feedback.json', {'measurement_identity':
        {'candidate_id': 'round-001', 'parent_id': 'seed', 'code_sha256': sha256(code)}})
    record = {'id': 'round-001', 'parent_id': 'seed', 'code': {'sha256': sha256(code)},
              'evidence': [{'path': str(path), 'sha256': sha256(path)}]}
    assert campaign.archived_measurement_feedback(record)['measurement_identity']['candidate_id'] == 'round-001'
    bad = deepcopy(record); bad['id'] = 'round-002'
    with pytest.raises(ValueError, match='exactly one'):
        campaign.archived_measurement_feedback(bad)
    data = read_json(path); data['analysis'] = 'fake score'; write_json(path, data)
    with pytest.raises(ValueError, match='changed'):
        campaign.archived_measurement_feedback(record)
    record['evidence'][0]['sha256'] = sha256(path)
    with pytest.raises(ValueError, match='Analyst interpretation'):
        campaign.archived_measurement_feedback(record)


@pytest.mark.parametrize('real_status', ['failed', 'rejected_output', 'timeout'])
def test_real_execution_failure_is_engineering_failure_despite_valid_simulation(real_status):
    gate = {'checks': {'no_execution_failures': True, 'real_PCC': False}}
    assert campaign.engineering_correctness({'status': 'passed'}, gate, {'status': real_status}) == 'failed'
    assert campaign.engineering_correctness({'status': 'passed'}, gate, {'status': 'completed'}) == 'passed'


def test_real_failure_archive_enables_correctness_repair_without_changing_gates(framework, monkeypatch):
    root, config, _, _ = framework
    config['max_rounds'] = 1
    original = campaign.apply_candidate
    def fail_real(observation, candidate, *args, **kwargs):
        if candidate['id'] == 'round-001':
            return {'status': 'failed', 'job': {'exit_code': 137, 'elapsed_seconds': 89.52}}
        return original(observation, candidate, *args, **kwargs)
    monkeypatch.setattr(campaign, 'apply_candidate', fail_real)
    result = campaign.run_campaign(root, config, 'evidence-real-failure')
    assert result['status'] == 'not_qualified', result
    records = CandidateArchive(root/'runs/evidence-real-failure/archive').records()
    child = next(r for r in records if r['id'] == 'round-001')
    assert child['correctness'] == 'failed'
    assert child['summary']['gate_checks']['real_execution'] is False
    assert child['summary']['gate_checks']['no_execution_failures'] is True
    assert next(r for r in records if r['id'] == 'seed')['correctness'] == 'passed'
    repair = proposal('round-001'); repair['action'] = 'repair'
    assert validate_proposal(repair, records)['parent_id'] == 'round-001'


def test_comparison_pages_preserve_complete_numeric_cases_and_identity():
    document = {'schema_version': 1, 'identity': {'current_id': 'r3', 'parent_id': 'seed'},
                'summary': {'matched_case_worlds': 120}, 'real': {'status': 'failed'},
                'cases': [{'case_id': str(i), 'seed': i, 'metrics': {'PCC': i/1000}, 'details': 'x'*100}
                          for i in range(120)]}
    files = comparison_initial_files(document, max_bytes=3000)
    manifest = json.loads(files['comparison.json'])
    assert manifest['identity'] == document['identity']
    assert manifest['real'] == document['real']
    cases = []
    for part in manifest['case_pages']:
        page = json.loads(files[part['file']])
        assert page['identity'] == document['identity']
        assert [c['case_id'] for c in page['cases']] == part['case_ids']
        cases.extend(page['cases'])
    assert cases == document['cases']
    assert all(len(text.encode('utf-8')) <= 3000 for text in files.values())


def test_actual_a3_measured_feedback_and_comparison_fit_worker_initialization():
    root = Path(__file__).resolve().parents[1]
    run = root/'runs/autonomous-copykat-bounded-20260926-a3'
    if not run.is_dir():
        pytest.skip('Historical a3 evidence not present in this checkout')
    parent = read_json(run/'archive/seed.json'); feedback = read_json(run/'seed/feedback.json')
    for name in ('round-001', 'round-003'):
        current = read_json(run/(name+'-feedback.json'))
        record = read_json(run/'archive'/(name+'.json'))
        comparison = paired_comparison(parent, feedback, name, current, current_code_sha256=record['code']['sha256'])
        files = comparison_initial_files(comparison)
        assert set(files) == {'comparison.json'}
        assert len(comparison['cases']) == 60
        assert len(files['comparison.json'].encode('utf-8')) < 256000
        encoded_parent = encode_feedback(feedback, 120000)
        assert len(encoded_parent.encode('utf-8')) < 256000
        assert json.loads(encoded_parent)['development_by_seed'] == feedback['development_by_seed']
        assert json.loads(files['comparison.json']) == comparison
