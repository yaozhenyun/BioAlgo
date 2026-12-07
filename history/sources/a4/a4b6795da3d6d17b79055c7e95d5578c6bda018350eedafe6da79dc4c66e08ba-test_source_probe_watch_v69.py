from pathlib import Path
import hashlib
import json
import runpy
import shutil

import pytest


RELEASE = Path(__file__).resolve().parents[1]
V68 = RELEASE.with_name('cna-wgd-manager-output-recovery-20261126-r1')
WATCH = runpy.run_path(str(RELEASE / 'runtime_error_watch.py'))
OLD_WATCH = runpy.run_path(str(V68 / 'runtime_error_watch.py'))
INCIDENT = Path('/opt/bioalgo/external_runs/cna_wgd_agent/studio-20261126T042858Z-a84201cc-denovo/stages/round-005-review-submission-0/attempt-000/workers/source-probe-evidence/session_fbcaecbed71348a387d24258c1fd77d7/probe-001/jobs/probe/job.json')
PROBE = INCIDENT.parents[2]


def write(path, data):
    path.write_text(json.dumps(data))


@pytest.fixture
def recorded_probe(tmp_path):
    run = tmp_path / 'test-run'
    path = run.joinpath(*INCIDENT.parts[-10:])
    path.parent.mkdir(parents=True)
    (path.parent / 'output').mkdir()
    output = path.parent / 'output/probe_result.json'
    shutil.copyfile(INCIDENT.parent / 'output/probe_result.json', output)
    job = json.loads(INCIDENT.read_text())
    job['spec']['workspace'] = str(path.parents[2] / 'input')
    job['output_dir'] = str(output.parent)
    job['artifacts'][0]['path'] = str(output)
    write(path, job)
    receipt = path.parents[2] / 'evidence.json'
    shutil.copyfile(PROBE / 'evidence.json', receipt)
    return run, path, receipt


def test_preserved_real_key_error_returns_to_model_review(recorded_probe):
    run, path, receipt = recorded_probe
    assert OLD_WATCH['first_error'](run, set())['kind'] == 'candidate_execution_error'
    seen = set()
    assert WATCH['first_error'](run, seen) is None
    assert seen == {str(path)}
    evidence = json.loads(receipt.read_text())
    assert evidence['status'] == 'failed' and 'scalars' not in evidence


def test_receipt_publish_race_only_gets_bounded_grace(recorded_probe):
    run, path, receipt = recorded_probe
    raw = receipt.read_bytes()
    receipt.unlink()
    pending = {}
    check = WATCH['first_error']
    assert check(run, set(), pending_pauses=pending, now=100) is None
    assert check(run, set(), pending_pauses=pending, now=109) is None
    assert check(run, set(), pending_pauses=pending, now=110)['job_file'] == str(path)
    receipt.write_bytes(raw)
    assert check(run, set(), pending_pauses=pending, now=105) is None


@pytest.mark.parametrize('error', ['bad_receipt', 'bad_digest', 'infra_error', 'timeout', 'different_job'])
def test_only_bound_probe_diagnostic_is_handled(recorded_probe, error):
    run, path, receipt = recorded_probe
    job = json.loads(path.read_text())
    evidence = json.loads(receipt.read_text())
    output = path.parent / 'output/probe_result.json'
    if error == 'bad_receipt':
        evidence['job_fingerprint'] = 'different'
    elif error == 'bad_digest':
        output.write_text('{}')
    elif error == 'infra_error':
        diagnostic = evidence['failure_diagnostic']
        diagnostic['exception_type'] = 'OSError'
        write(output, diagnostic)
        digest = hashlib.sha256(output.read_bytes()).hexdigest()
        job['artifacts'][0].update(sha256=digest, bytes=output.stat().st_size)
        evidence['failure_diagnostic_sha256'] = digest
    elif error == 'timeout':
        job.update(status='timeout', exit_code=124)
    else:
        job['spec']['environment']['id'] = 'candidate-evaluation'
    write(receipt, evidence)
    write(path, job)
    assert WATCH['first_error'](run, set(), pending_pauses={}, now=0)['job_file'] == str(path)


def test_independent_candidate_evaluation_still_stops(recorded_probe):
    run, path, receipt = recorded_probe
    real = run / 'stages/round-005-real/attempt-000/jobs/real/job.json'
    real.parent.mkdir(parents=True)
    write(real, {'status': 'failed', 'exit_code': 1})
    assert WATCH['first_error'](run, set())['job_file'] == str(real)
