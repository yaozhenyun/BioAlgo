"""Exercise the review probe classification against real and isolated receipts."""
import hashlib
import json
from pathlib import Path
import runpy

import pytest

RELEASE = Path(__file__).resolve().parents[1]
RUNTIME = RELEASE.parents[1]
PREVIOUS = RUNTIME / "releases/cna-wgd-developer-output-20261130-r1"
LAUNCH = RUNTIME / "launches/dual-developer-output-20261130-r1"


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def write(file, value):
    file.write_text(json.dumps(value))


@pytest.fixture(scope="module")
def watch():
    return runpy.run_path(str(RELEASE / "runtime_error_watch.py"))


def test_v83_both_observed_probe_failures_reach_review(watch):
    trigger = json.loads((LAUNCH / "error-watch-trigger.json").read_text())["trigger"]
    inferred = Path(trigger["job_file"])
    run = inferred.parents[6]
    prior = runpy.run_path(str(PREVIOUS / "runtime_error_watch.py"))
    assert prior["implementation_probe_failure"](inferred, run, json.loads(inferred.read_text())) is None
    stages = ("round-001-review-application-probe", "round-001-review-inferred-application-probe")
    seen = set()
    for stage in stages:
        path = run / "stages" / stage / "attempt-000/application/jobs/candidate/job.json"
        job = json.loads(path.read_text())
        application, receipt = watch["implementation_probe_failure"](path, run, job)
        assert watch["recorded_implementation_probe_failure"](application, receipt, job)
        seen.add(str(path))
    assert str(inferred) in seen


@pytest.fixture
def isolated_probe(tmp_path):
    def setup(stage, status="failed", exit_code=1, include_receipt=True):
        run = tmp_path / "fixture-denovo"
        folder = run / "stages" / stage / "attempt-000"
        app = folder / "application"
        path = app / "jobs/candidate/job.json"
        path.parent.mkdir(parents=True)
        workspace = app / "workspace"
        workspace.mkdir()
        (workspace / "candidate.py").write_text("pass\n")
        (workspace / "input.npz").write_bytes(b"test fixture")
        candidate = sha(workspace / "candidate.py")
        inputs = sha(workspace / "input.npz")
        log = path.with_name("process.log")
        trace = ('Traceback (most recent call last):\n  File "/work/candidate.py", '
                 'line 3, in main\nValueError: tensor axis mismatch\n')
        log.write_text(trace)
        env = {"id":"real-candidate", "kind":"docker", "image":"sha256:" + "f" * 64}
        job = {"id":"candidate", "status":status, "exit_code":exit_code, "log_path":str(log),
               "spec":{"environment":env, "workspace":str(workspace), "script":"candidate.py",
                       "source_files":[{"path":"candidate.py", "sha256":candidate},
                                       {"path":"input.npz", "sha256":inputs}]}}
        write(path, job)
        observation = "a" * 64
        record = app / "application.json"
        shared = dict(status="failed", observation_manifest_sha256=observation,
                      candidate_sha256=candidate, input_sha256=inputs)
        write(record, dict(shared, job=job, image=env["image"], api_calls=0))
        receipt = folder / "result.json"
        if include_receipt:
            write(receipt, dict(shared, job_status=status, return_code=exit_code, truth_mounted=False,
                                candidate_log_excerpt=trace, application_sha256=sha(record)))
        return run, path, receipt
    return setup


@pytest.mark.parametrize("stage", [
    "round-001-review-application-probe",
    "round-007-review-inferred-application-probe",
    "round-011-review-after-repair-2-inferred-application-probe",
    "round-003-review-development-control-application-probe",
    "round-004-review-after-repair-1-development-control-application-probe",
])
def test_verified_probe_exception_is_evidence_for_review(watch, isolated_probe, stage):
    run, path, _ = isolated_probe(stage)
    seen = set()
    assert watch["first_error"](run, seen, pending_pauses={}, now=20) is None
    assert seen == {str(path)}


@pytest.mark.parametrize("stage,status,exit_code", [
    ("round-001-development", "failed", 1),
    ("round-001-review-made-up-application-probe", "failed", 1),
    ("round-001-review-inferred-application-probe", "timeout", 124),
    ("round-001-review-development-control-application-probe", "failed", 137),
])
def test_other_execution_errors_still_stop(watch, isolated_probe, stage, status, exit_code):
    run, path, _ = isolated_probe(stage, status, exit_code)
    result = watch["first_error"](run, set(), pending_pauses={}, now=20)
    assert (result["kind"], result["job_file"]) == ("candidate_execution_error", str(path))


def test_inferred_probe_missing_receipt_gets_only_bounded_grace(watch, isolated_probe):
    run, path, _ = isolated_probe("round-001-review-inferred-application-probe", include_receipt=False)
    grace = {}
    assert watch["first_error"](run, set(), pending_pauses=grace, now=20) is None
    result = watch["first_error"](run, set(), pending_pauses=grace, now=31)
    assert (result["kind"], result["job_file"]) == ("candidate_execution_error", str(path))


@pytest.mark.parametrize("field,value", [
    ("application_sha256", "f" * 64),
    ("input_sha256", "f" * 64),
    ("truth_mounted", True),
])
def test_unbound_receipt_still_stops(watch, isolated_probe, field, value):
    run, path, receipt = isolated_probe("round-001-review-inferred-application-probe")
    record = json.loads(receipt.read_text())
    record[field] = value
    write(receipt, record)
    result = watch["first_error"](run, set(), pending_pauses={}, now=20)
    assert (result["kind"], result["job_file"]) == ("candidate_execution_error", str(path))
