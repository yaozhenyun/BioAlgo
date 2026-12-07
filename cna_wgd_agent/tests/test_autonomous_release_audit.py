"""Exercise release-audit identities with files; no model or candidate execution."""
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil

import numpy as np
import pytest


def load_audit():
    path = Path(__file__).resolve().parents[1] / 'scripts/audit_autonomous_release.py'
    spec = importlib.util.spec_from_file_location('release_audit_identity_test', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')
    return path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def completed_identity_fixture(tmp_path, monkeypatch):
    module = load_audit()
    run = tmp_path / 'runs/fixture'
    release_dir = run / 'release'
    workspace = run / 'workers/developer'
    workspace.mkdir(parents=True)
    release_dir.mkdir()
    code = workspace / 'candidate.py'
    design = workspace / 'design.md'
    code.write_text('# Model fixture candidate\n', encoding='utf-8')
    design.write_text('Fixture design.\n', encoding='utf-8')
    candidate = {'id': 'api-r001', 'origin': 'runtime_api_generated',
                 'io_contract': 'npz_v1', 'code_artifact': str(code),
                 'code_sha256': digest(code), 'arguments': []}
    baseline = {'id': 'pooled-v4-1', 'code_sha256': 'b' * 64}
    policy = module.validate_policy({})
    configuration = {'mode': 'autonomous', 'code_digest': 'fixture-code-digest',
        'policy': policy, 'config': {'candidate_io_contract': 'npz_v1',
        'execution_backend': 'container', 'allow_local_execution': False,
        'baseline': baseline, 'qualification': {}}}
    save(run / 'configuration.json', configuration)
    save(run / 'autonomous_status.json', {'status': 'qualified'})
    frozen = {'protocol': {'image': 'sha256:fixture-image'}}
    freeze = {'candidate': candidate, 'baseline': baseline, 'policy': policy,
              'code_digest': configuration['code_digest'],
              'seeds': [110003 + 37 * i for i in range(10)],
              'real_protocol_sha256': module.stable_hash(frozen),
              'model_generated_sha256': digest(code)}
    freeze_path = save(run / 'freeze/freeze.json', freeze)
    snapshot = save(run / 'snapshot/manifest.json', {'code_digest': configuration['code_digest']})
    review_workspace = run / 'workers/review'
    save(review_workspace / 'review.json', {'blockers': [], 'recommendations': []})
    worker = {'workspace': str(workspace), 'artifacts': [
        {'path': str(path), 'sha256': digest(path)} for path in (code, design)],
        'audit': {'effective_model_bindings': [{'role': 'developer', 'backend': 'native'}]}}
    simulation_gate = {'qualified': True, 'status': 'passed'}
    real_gate = {'qualified': True, 'status': 'passed'}
    semantics = {'status': 'passed'}
    for path in (code, design):
        (release_dir / path.name).write_bytes(path.read_bytes())
    save(release_dir / 'candidate.json', dict(candidate, code_artifact=str(release_dir / 'candidate.py')))
    save(release_dir / 'qualification.json', {'candidate_sha256': digest(code),
        'policy': policy, 'manual_candidate_postprocessing': False,
        'simulation': simulation_gate, 'semantics': semantics, 'real': real_gate})
    (release_dir / 'README.md').write_text('Fixture release instructions.', encoding='utf-8')
    save(release_dir / 'release.json', {'status': 'qualified', 'source_run': run.name,
        'rounds': 1, 'manual_candidate_postprocessing': False,
        'candidate_sha256': digest(code), 'source_workspace': str(workspace),
        'files': {path.name: digest(path) for path in release_dir.iterdir()}})
    stages = {'snapshot': {'manifest': str(snapshot)}, 'baseline-source': baseline,
        'round-001-freeze': {'freeze': str(freeze_path)}, 'round-001-develop': worker,
        'round-001-review': {'workspace': str(review_workspace)}, 'real-protocol': frozen}
    audit = module.Audit(tmp_path, run, tmp_path / 'audit')

    def stage(name, inputs=None):
        started = {'baseline-source': 1, 'round-001-develop': 2, 'round-001-freeze': 3}.get(name, 4)
        audit.stages[name] = {'started': started}
        return stages[name]

    monkeypatch.setattr(audit, 'stage', stage)
    monkeypatch.setattr(audit, 'provenance', lambda *args: None, raising=False)
    monkeypatch.setattr(audit, 'release_verification', lambda *args: None, raising=False)
    monkeypatch.setattr(module, 'code_digest', lambda: configuration['code_digest'])
    monkeypatch.setattr(module, 'verify_frozen', lambda value: None)

    def simulation(*args):
        audit.stages['round-001-validation'] = {'started': 4}
        return simulation_gate

    monkeypatch.setattr(audit, 'simulation', simulation)
    monkeypatch.setattr(audit, 'semantics', lambda *args: semantics)
    tail = run / 'last-verifiable-evidence.json'
    save(tail, {'fixture': 'This digest must never replace the candidate digest.'})

    def real(*args):
        audit.file(tail)
        return real_gate

    monkeypatch.setattr(audit, 'real', real)
    return audit, code, tail


def test_top_level_candidate_identity_survives_final_evidence_rehash(completed_identity_fixture):
    audit, candidate, last_evidence = completed_identity_fixture
    result = audit.execute()
    assert result['status'] == 'verified'
    assert digest(last_evidence) != digest(candidate)
    assert list(audit.files)[-1] == str(last_evidence)
    assert result['candidate_sha256'] == digest(candidate)
    assert result['candidate_sha256'] == result['checks']['identity']['candidate_sha256']


def test_final_evidence_rehash_still_rejects_changed_source(completed_identity_fixture, monkeypatch):
    audit, candidate, last_evidence = completed_identity_fixture
    original_real = audit.real

    def real(*args):
        gate = original_real(*args)
        last_evidence.write_text('changed after registration', encoding='utf-8')
        return gate

    monkeypatch.setattr(audit, 'real', real)
    with pytest.raises(ValueError, match='Run evidence changed during the audit'):
        audit.execute()


def test_pending_run_cannot_reach_qualification(tmp_path):
    module = load_audit()
    run = tmp_path / 'run'
    save(run / 'autonomous_status.json', {'status': 'running'})
    audit = module.Audit(tmp_path, run, tmp_path / 'audit')
    with pytest.raises(ValueError, match='pending/running/partial run cannot qualify'):
        audit.execute()


@pytest.fixture
def model_provenance_fixture(tmp_path, monkeypatch):
    module = load_audit()
    run = tmp_path / 'run'
    baseline_path = run / 'baseline.py'
    baseline_path.parent.mkdir()
    baseline_path.write_text('# Frozen baseline\n')
    baseline = {'id': 'pooled-v4-1', 'code_artifact': str(baseline_path), 'code_sha256': digest(baseline_path)}
    records, stages = [], {}

    def request(identity, role, timestamp, completion='received', category=None, usage=None):
        records.append({'event': 'request_start', 'request_id': identity, 'role': role, 'timestamp': timestamp})
        if completion is not None:
            records.append({'event': 'request_end', 'request_id': identity, 'role': role,
                            'completion': completion, 'category': category, 'usage': usage or {}})

    def stage(name, started, role, requests, source=None):
        directory = run / 'stages' / name / 'attempt-000'
        save(directory / 'started.json', {'started': started})
        if role == 'capability':
            stages[name] = {'supported': True}
        else:
            workspace = directory / 'workers/session_fixture'
            artifact = workspace / ('candidate.py' if role == 'developer' else 'evidence.md')
            artifact.parent.mkdir(parents=True)
            artifact.write_text(source or 'Fixture research.')
            bindings = [{'role': role, 'backend': 'native', 'tools': ['read_file', 'write_file'],
                         'returned_tools': ['write_file']}]
            worker = {'workspace': str(workspace), 'artifacts': [{'path': str(artifact), 'sha256': digest(artifact)}],
                      'audit': {'requests_used': requests, 'effective_model_bindings': bindings}}
            save(workspace / 'worker_result.json', worker)
            save(workspace / 'tool_audit.json', bindings)
            stages[name] = worker
        save(directory.parent / 'complete.json', {'fixture': name})
        return stages[name]

    stage('capability', 1, 'capability', 1)
    request('cap', 'capability_native', 2)
    stage('research', 3, 'researcher', 1)
    request('research', 'researcher', 4, usage={'total_tokens': 5})
    save(run / 'stages/round-001-develop/attempt-000/started.json', {'started': 10})
    save(run / 'stages/round-001-develop/attempt-000/failure.json', {'type': 'ProviderError'})
    request('uncertain', 'developer', 11, completion='unknown', category='timeout')
    feedback = {'requirements': 'Frozen fixture requirements'}
    save(run / 'round-001-feedback.json', feedback)
    save(run / 'round-001-generation-failed.json', {'predecessor': baseline,
        'scientific_feedback': feedback, 'scientific_feedback_sha256': module.stable_hash(feedback),
        'incomplete_worker_artifacts_ignored': True})
    worker = stage('round-002-develop', 20, 'developer', 3, source='# Model-generated fixture revision\n')
    request('retry0', 'developer', 21, completion='unknown', category='network')
    records.append({'event': 'retry_scheduled', 'after_request_id': 'retry0'})
    request('retry1', 'developer', 22, usage={'total_tokens': 7})
    request('final', 'developer', 23, usage={'total_tokens': 3})
    candidate_path = Path(worker['workspace']) / 'candidate.py'
    candidate = {'id': 'api-r002', 'code_artifact': str(candidate_path), 'code_sha256': digest(candidate_path),
                 'origin': 'runtime_api_generated', 'io_contract': 'npz_v1', 'arguments': []}
    save(run / 'round-002-feedback.json', feedback)
    save(run / 'round-002-candidate.json', {'candidate': candidate, 'worker_result': worker,
        'parent_sha256': baseline['code_sha256'], 'syntax': {'passed': True}})
    ledger = run / 'model_requests.jsonl'
    ledger.write_text(''.join(json.dumps(record) + '\n' for record in records))
    summary = {'request_count': 6, 'request_limit': None, 'reported_token_usage': {'total_tokens': 15},
               'unknown_completion': ['uncertain', 'retry0']}
    release = {'rounds': 2, 'provider': summary}
    status = {'provider': summary}
    audit = module.Audit(tmp_path, run, tmp_path / 'audit')
    audit.stages['baseline-source'] = {'started': 0}
    monkeypatch.setattr(audit, 'stage', lambda name: stages[name])
    return audit, release, status, baseline, candidate, records


def test_provenance_preserves_failed_round_and_counts_each_retry(model_provenance_fixture):
    audit, release, status, baseline, candidate, records = model_provenance_fixture
    audit.provenance(release, status, baseline, candidate)
    evidence = audit.checks['provenance']
    assert evidence['requests'] == 6
    assert evidence['unknown_completion'] == ['uncertain', 'retry0']
    assert [entry['status'] for entry in evidence['lineage']] == ['generation_failed', 'model_generated']
    assert evidence['lineage'][-1]['parent_sha256'] == baseline['code_sha256']
    assert evidence['verified_workers'] == 2


@pytest.mark.parametrize('defect', ['parent', 'count', 'role', 'unknown_completion', 'no_write_tool', 'failure_context'])
def test_provenance_rejects_inconsistent_local_evidence(model_provenance_fixture, defect):
    audit, release, status, baseline, candidate, records = model_provenance_fixture
    if defect == 'parent':
        path = audit.run / 'round-002-candidate.json'
        record = json.loads(path.read_text())
        record['parent_sha256'] = 'f' * 64
        save(path, record)
    elif defect == 'count':
        release['provider']['request_count'] -= 1
    elif defect == 'role':
        records[-2]['role'] = 'researcher'
        records[-1]['role'] = 'researcher'
        (audit.run / 'model_requests.jsonl').write_text(''.join(json.dumps(record) + '\n' for record in records))
    elif defect == 'unknown_completion':
        release['provider']['unknown_completion'] = []
    elif defect == 'no_write_tool':
        path = Path(candidate['code_artifact']).parent
        worker = json.loads((path / 'worker_result.json').read_text())
        worker['audit']['effective_model_bindings'][0]['returned_tools'] = ['read_file']
        save(path / 'worker_result.json', worker)
        save(path / 'tool_audit.json', worker['audit']['effective_model_bindings'])
    elif defect == 'failure_context':
        path = audit.run / 'round-001-generation-failed.json'
        failure = json.loads(path.read_text())
        failure['scientific_feedback']['requirements'] = 'Changed requirements'
        save(path, failure)
    with pytest.raises(ValueError):
        audit.provenance(release, status, baseline, candidate)


@pytest.fixture
def package_replay_fixture(tmp_path, monkeypatch):
    from bioalgo import autonomous_release as delivery, real_execution
    from bioalgo.autonomous_runtime import Journal
    from test_autonomous_release_verification import observation, application
    module = load_audit()
    run = tmp_path / 'run'
    candidate_path = run / 'model/candidate.py'
    candidate_path.parent.mkdir(parents=True)
    candidate_path.write_text('# Explicit test source; never executed.\n')
    candidate = {'id': 'api-r001', 'code_artifact': str(candidate_path), 'code_sha256': digest(candidate_path),
                 'origin': 'runtime_api_generated', 'arguments': [], 'io_contract': 'npz_v1'}
    image, limits, timeout = 'sha256:' + 'a' * 64, {'cpu_limit': 1, 'memory_limit': '8g'}, 180
    freeze = {'candidate': candidate, 'model_generated_sha256': candidate['code_sha256'], 'seeds': [10001, 10002]}
    configuration = {'config': {'execution_limits': limits, 'candidate_timeout_seconds': timeout}}
    journal = Journal(run / 'stages')

    def original(out):
        obs = observation(out / 'world')
        app = application(obs, candidate, out / 'original', image=image, timeout=timeout, execution_limits=limits)
        rows = [{'candidate': candidate['id'], 'seed': 10001, 'scenario': 'cna', 'failure': None,
                 'observation_manifest': str(obs), 'prediction': app['prediction'], 'application': app}]
        rows_path = save(out / 'rows.json', rows)
        return {'seeds': freeze['seeds'], 'rows': rows, 'rows_file': str(rows_path)}

    validation = journal.stage('round-001-validation', freeze, original)
    pending = run / 'release-pending-000'
    pending.mkdir()
    shutil.copyfile(candidate_path, pending / 'candidate.py')
    inputs = delivery.prepare_release_inputs(candidate, candidate['code_sha256'], validation,
        run / 'stages/round-001-validation/complete.json', run / 'release', image=image,
        execution_limits=limits, timeout_seconds=timeout)
    monkeypatch.setattr(real_execution, 'apply_candidate', application)
    verification = journal.stage('round-001-release-verification', inputs,
        lambda out: delivery.verify_staged_release(inputs, pending, out))
    pending.rename(run / 'release')
    receipt = run / 'stages/round-001-release-verification/complete.json'
    release = {'verification': {'stage': 'round-001-release-verification', 'receipt': str(receipt), 'sha256': digest(receipt)}}
    audit = module.Audit(tmp_path, run, tmp_path / 'audit')
    return audit, freeze, configuration, release, image, verification


def test_independent_audit_reads_package_replay_raw_arrays_and_receipt(package_replay_fixture):
    audit, freeze, configuration, release, image, verification = package_replay_fixture
    result = audit.release_verification('round-001', freeze, configuration, release, image)
    assert result == verification
    evidence = audit.checks['release_verification']
    assert evidence['candidate_executions_by_this_audit'] == 0
    assert evidence['raw_output_recomputed'] is True
    assert evidence['comparison']['called_entries'] == 5
    assert evidence['comparison']['observed_positive_entries'] == 6
    assert evidence['comparison']['observed_positive_called_entries'] == 5


def reseal_fixture_replay(audit, release, verification):
    """Rehash altered test receipts so raw recomputation, not hashes, finds defects."""
    app = verification['application']
    save(Path(app['job']['output_dir']).parent / 'job.json', app['job'])
    attempt = audit.run / 'stages/round-001-release-verification/attempt-000'
    save(attempt / 'application/application.json', app)
    save(attempt / 'result.json', verification)
    receipt_path = attempt.parent / 'complete.json'
    receipt = json.loads(receipt_path.read_text())
    receipt['result'] = verification
    receipt['files'] = {str(path.relative_to(attempt.parent)): digest(path) for path in attempt.rglob('*') if path.is_file()}
    save(receipt_path, receipt)
    release['verification']['sha256'] = digest(receipt_path)


@pytest.mark.parametrize('defect', ['raw_output', 'optional_output', 'comparison', 'unfinished_job', 'wrong_package'])
def test_verified_flag_cannot_hide_changed_package_replay(package_replay_fixture, defect):
    audit, freeze, configuration, release, image, verification = package_replay_fixture
    app = verification['application']
    if defect in {'raw_output', 'optional_output'}:
        raw = Path(app['job']['output_dir']) / 'predictions.npz'
        with np.load(raw, allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in archive.files}
        if defect == 'raw_output':
            arrays['relative_cna'][0, 0] += .01
        else:
            arrays['clone_labels'][0] += 1
        np.savez(raw, **arrays)
        prediction = Path(app['prediction'])
        metadata = json.loads(prediction.read_text())
        shutil.copyfile(raw, prediction.parent / metadata['arrays_file'])
        app['job']['artifacts'][0]['sha256'] = digest(raw)
    elif defect == 'comparison':
        verification['comparison']['called_entries'] += 1
    elif defect == 'unfinished_job':
        app['job']['status'] = 'running'
    else:
        (audit.run / 'release/candidate.py').write_text('# changed package')
    reseal_fixture_replay(audit, release, verification)
    with pytest.raises(ValueError):
        audit.release_verification('round-001', freeze, configuration, release, image)


@pytest.mark.parametrize('delta,accepted', [(5e-7, True), (2e-6, False)])
def test_replay_uses_frozen_numeric_tolerance_not_new_bit_exact_gate(package_replay_fixture, delta, accepted):
    audit, freeze, configuration, release, image, verification = package_replay_fixture
    app = verification['application']
    raw = Path(app['job']['output_dir']) / 'predictions.npz'
    with np.load(raw, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    arrays['relative_cna'][0, 0] += delta
    np.savez(raw, **arrays)
    prediction = Path(app['prediction'])
    metadata = json.loads(prediction.read_text())
    shutil.copyfile(raw, prediction.parent / metadata['arrays_file'])
    app['job']['artifacts'][0]['sha256'] = digest(raw)
    reseal_fixture_replay(audit, release, verification)
    if accepted:
        audit.release_verification('round-001', freeze, configuration, release, image)
        assert audit.checks['release_verification']['comparison']['absolute_tolerance'] == 1e-6
    else:
        with pytest.raises(ValueError, match='saved values differ'):
            audit.release_verification('round-001', freeze, configuration, release, image)
