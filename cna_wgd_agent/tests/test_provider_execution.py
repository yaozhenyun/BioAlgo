"""Protocol mocks are orchestration fixtures, never evidence of live API capability."""
import json
import os
import sys
import time
from pathlib import Path
from urllib.error import HTTPError, URLError

import pytest

from bioalgo.execution import EnvironmentRegistry, EnvironmentSpec, JobRunner, candidate_environment
from bioalgo.provider import Provider, ProviderError, parse_response
from bioalgo.workers import DeepAgentsWorker


def response(text="done", calls=None):
    output = [{"type": "reasoning", "summary": [{"type": "summary_text", "text": "This is not final text"}]}]
    if calls:
        output += [{"type": "function_call", "id": "fc_" + str(i), "call_id": "call_" + str(i), "name": name, "arguments": json.dumps(args)} for i, (name, args) in enumerate(calls)]
    else:
        output += [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": text}]}]
    return {"status": "completed", "id": "fixture_response", "model": "fixture_model", "output": output,
            "usage": {"input_tokens": 3, "output_tokens": 2, "total_tokens": 5}}


@pytest.fixture
def provider(monkeypatch, tmp_path):
    monkeypatch.setenv("LLM_API_KEY", "fixture-secret-never-live")
    return Provider(tmp_path / "requests.jsonl", request_limit=24, timeout=1, max_retries=0)


def test_response_parser_separates_reasoning_and_retains_tool_calls():
    parsed = parse_response(response(calls=[("local_echo", {"value": "hello"})]))
    assert parsed.text == ""
    assert parsed.tool_calls[0]["args"] == {"value": "hello"}
    assert parsed.output[0]["type"] == "reasoning"
    assert parse_response(response("final")).text == "final"
    with pytest.raises(ProviderError, match="model_output"):
        parse_response({"status": "incomplete", "output": []})


def test_actual_native_tool_roundtrip_protocol_fixture(provider, monkeypatch):
    payloads = []
    def transport(payload):
        payloads.append(payload)
        if isinstance(payload["input"], str):
            nonce = payload["input"].split("'")[1]
            return response(calls=[("local_echo", {"value": nonce})])
        return response(payload["input"][-1]["output"])
    monkeypatch.setattr(provider, "_transport", transport)
    result = provider.capability_check()
    assert result["supported"] and result["backend"] == "native"
    assert len(payloads) == provider.request_count == 2
    assert payloads[1]["input"][-1]["type"] == "function_call_output"
    assert provider.summary()["reported_token_usage"]["total_tokens"] == 10
    assert "fixture-secret" not in provider.log_path.read_text()


def test_json_action_fallback_is_explicit_and_exercises_result(provider, monkeypatch):
    def transport(payload):
        if payload.get("tools"):
            raise HTTPError("fixture", 400, "unsupported tools", None, None)
        if isinstance(payload["input"], str):
            nonce = payload["input"].split("'")[1]
            return response(json.dumps({"tool": "local_echo", "arguments": {"value": nonce}}))
        nonce = payload["input"][-1]["content"].split(": ")[1]
        return response(json.dumps({"final": nonce}))
    monkeypatch.setattr(provider, "_transport", transport)
    result = provider.capability_check()
    assert result["supported"] and result["backend"] == "json_action"
    assert result["native_failure"] == "unsupported_capability"
    assert provider.request_count == 3


def test_budgets_persist_and_errors_never_log_secret(provider, monkeypatch):
    provider.request_limit = 1
    monkeypatch.setattr(provider, "_transport", lambda p: response())
    provider.request("fixture")
    with pytest.raises(ProviderError, match="budget"):
        provider.request("fixture")
    resumed = Provider(provider.log_path, request_limit=1)
    assert resumed.request_count == 1
    with pytest.raises(ProviderError, match="budget"):
        resumed.request("fixture")
    assert "fixture-secret-never-live" not in provider.log_path.read_text()


def test_missing_credentials_never_calls_transport(monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    provider = Provider()
    assert provider.capability_check()["category"] == "authentication"
    assert provider.request_count == 0


def test_zero_budget_is_checkpointable_without_a_model_request(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "fixture-secret-never-live")
    provider = Provider(request_limit=0)
    result = provider.capability_check()
    assert not result["supported"] and result["category"] == "budget"
    assert provider.request_count == 0


def test_network_retries_are_bounded_and_accounted(provider, monkeypatch):
    provider.max_retries = 1
    def transport(payload):
        raise URLError("fixture-secret-never-live")
    monkeypatch.setattr(provider, "_transport", transport)
    with pytest.raises(ProviderError, match="network") as error:
        provider.request("fixture")
    assert provider.request_count == 2
    assert "fixture-secret" not in str(error.value)
    assert "fixture-secret" not in provider.log_path.read_text()
    assert provider.records[-1]["completion"] == "unknown"
    assert len(provider.summary()["unknown_completion"]) == 2


@pytest.mark.parametrize("status,category", [(401, "authentication"), (403, "authentication"), (429, "quota"), (422, "unsupported_capability")])
def test_http_failure_categories_do_not_retry_or_leak_bodies(provider, monkeypatch, status, category):
    provider.max_retries = 3
    def transport(payload):
        raise HTTPError("fixture", status, "fixture-secret-never-live", None, None)
    monkeypatch.setattr(provider, "_transport", transport)
    with pytest.raises(ProviderError) as error:
        provider.request("fixture")
    assert error.value.category == category and provider.request_count == 1
    assert "fixture-secret" not in str(error.value)


def test_interrupted_request_ledger_preserves_unknown_budget(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "fixture-secret-never-live")
    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text('{"event":"request_start","request_id":"before-crash","role":"developer"}\n{"event":')
    resumed = Provider(ledger, request_limit=3)
    assert resumed.request_count == 2
    assert len(resumed.summary()["unknown_completion"]) == 2
    monkeypatch.setattr(resumed, "_transport", lambda p: response())
    resumed.request("fixture")
    assert Provider(ledger).request_count == 3


@pytest.mark.parametrize("backend", ["native", "json_action"])
def test_deepagents_actual_write_edit_search_and_tool_audit(provider, monkeypatch, tmp_path, backend):
    actions = iter([
        ("write_file", {"file_path": "/candidate.py", "content": "value = 1\n"}),
        ("edit_file", {"file_path": "/candidate.py", "old_string": "value = 1", "new_string": "value = 2"}),
        ("grep", {"pattern": "value", "path": "/"}),
        None,
    ])
    payloads = []
    def transport(payload):
        payloads.append(payload)
        action = next(actions)
        if backend == "native":
            return response(calls=[action]) if action else response("Implementation saved.")
        return response(json.dumps({"tool": action[0], "arguments": action[1]}) if action else '{"final":"Implementation saved."}')
    monkeypatch.setattr(provider, "_transport", transport)
    result = DeepAgentsWorker(provider, backend=backend).run("developer", "Fixture: edit a file", tmp_path / "worker", required_artifacts=["candidate.py"])
    assert Path(result.workspace, "candidate.py").read_text() == "value = 2\n"
    assert result.backend == backend and provider.request_count == 4
    assert result.artifacts[0]["sha256"]
    bindings = result.audit["effective_model_bindings"]
    assert {"write_file", "edit_file", "grep"} <= set(bindings[0]["tools"])
    assert all("execute" not in binding["tools"] and "task" not in binding["tools"] for binding in bindings)
    assert "fixture-secret-never-live" not in json.dumps(payloads)
    if backend == "native":
        assert any(item.get("type") == "function_call_output" for item in payloads[1]["input"])


def test_worker_final_prose_cannot_mark_missing_artifact_complete(provider, monkeypatch, tmp_path):
    monkeypatch.setattr(provider, "_transport", lambda p: response("I wrote it."))
    with pytest.raises(ProviderError, match="artifact_missing"):
        DeepAgentsWorker(provider).run("developer", "Fixture", tmp_path, required_artifacts=["missing.py"])


@pytest.fixture
def runner(tmp_path):
    registry = EnvironmentRegistry(tmp_path / "environments.json")
    registry.register(EnvironmentSpec(id="test-python", kind="local", interpreter=sys.executable))
    return JobRunner(tmp_path / "jobs", registry, allow_local_execution=True)


def test_process_execution_logs_filtering_artifacts_and_idempotency(runner, monkeypatch, tmp_path):
    monkeypatch.setenv("LLM_API_KEY", "fixture-secret-never-live")
    workspace = tmp_path / "candidate"
    workspace.mkdir()
    (workspace / "main.py").write_text("import os,sys,pathlib,json\nassert 'LLM_API_KEY' not in os.environ\nprint('process-ran')\npathlib.Path(sys.argv[1]).write_text('actual artifact')\n")
    arguments = dict(environment_id="test-python", workspace=workspace, script="main.py", args=["{output}/result.txt"], expected_artifacts=["result.txt"], job_id="fixed_job")
    job = runner.submit_job(**arguments)
    complete = runner.wait(job["id"])
    assert complete["status"] == "completed" and complete["exit_code"] == 0
    assert "process-ran" in runner.read_job_log(job["id"])
    assert len(runner.read_job_log(job["id"], max_bytes=5).encode()) <= 5
    assert "LLM_API_KEY" not in candidate_environment()
    assert runner.submit_job(**arguments)["created_at"] == complete["created_at"]
    Path(complete["artifacts"][0]["path"]).write_text("tampered")
    assert runner.get_job_status(job["id"])["status"] == "artifact_invalid"


def test_local_requires_explicit_opt_in(runner, tmp_path):
    restricted = JobRunner(tmp_path / "restricted", runner.registry)
    with pytest.raises(PermissionError, match="allow-local-execution"):
        restricted.submit_job("test-python", tmp_path, "any.py")


@pytest.mark.skipif(sys.platform != 'linux', reason='GNU time measurement uses Linux')
def test_measured_process_records_actual_perf_and_distinct_fingerprint(runner, tmp_path):
    from bioalgo.paths import resolve_artifact
    workspace = tmp_path / 'measured'
    workspace.mkdir()
    (workspace / 'main.py').write_text('a = bytearray(2 * 1024**2)\nprint(len(a))\n')
    normal = runner.submit_job('test-python', workspace, 'main.py')
    measured = runner.submit_job('test-python', workspace, 'main.py', measure_resources=True)
    assert measured['fingerprint'] != normal['fingerprint']
    done = runner.wait(measured['id'])
    assert done['status'] == 'completed'
    assert done['resource_measurement']['status'] == 'captured'
    content = resolve_artifact(done['resource_measurement']['path']).read_text()
    assert 'Maximum resident set size' in content and 'Exit status: 0' in content
    assert runner.wait(normal['id'])['status'] == 'completed'
    assert runner.submit_job('test-python', workspace, 'main.py', measure_resources=True)['id'] == measured['id']


@pytest.mark.skipif(sys.platform != 'linux', reason='GNU time measurement uses Linux')
def test_measured_timeout_remains_a_timeout(runner, tmp_path):
    workspace = tmp_path / 'measured-timeout'
    workspace.mkdir()
    (workspace / 'main.py').write_text('import time\ntime.sleep(20)\n')
    job = runner.submit_job('test-python', workspace, 'main.py', timeout=.4, measure_resources=True)
    done = runner.wait(job['id'])
    assert done['status'] == 'timed_out'
    assert done['resource_measurement']['status'] in {'captured', 'unavailable'}


def test_docker_unavailable_never_falls_back_to_host(runner, tmp_path, monkeypatch):
    runner.registry.register(EnvironmentSpec("container-test", image="approved-fixture-image"))
    workspace = tmp_path / "candidate"
    workspace.mkdir()
    (workspace / "main.py").write_text("raise RuntimeError('must not execute')")
    monkeypatch.setattr("bioalgo.execution.shutil.which", lambda executable: None)
    with pytest.raises(RuntimeError, match="refusing silent local fallback"):
        runner.submit_job("container-test", workspace, "main.py", job_id="no_docker")
    assert not (runner.root / "no_docker").exists()


@pytest.mark.parametrize("operation", ["timeout", "cancel"])
def test_timeout_cancel_terminate_descendants(runner, tmp_path, operation):
    workspace = tmp_path / "candidate"
    workspace.mkdir()
    marker = tmp_path / "descendant_survived"
    child = f"import time,pathlib; time.sleep(1.5); pathlib.Path({str(marker)!r}).write_text('leaked')"
    (workspace / "sleep.py").write_text("import subprocess,sys,time\nsubprocess.Popen([sys.executable,'-c'," + repr(child) + "])\nprint('started',flush=True)\ntime.sleep(20)\n")
    job = runner.submit_job("test-python", workspace, "sleep.py", timeout=0.4 if operation == "timeout" else 10)
    if operation == "cancel":
        deadline = time.monotonic() + 5
        while "started" not in runner.read_job_log(job["id"]) and time.monotonic() < deadline:
            time.sleep(0.03)
        runner.cancel_job(job["id"])
    result = runner.wait(job["id"])
    assert result["status"] == ("timed_out" if operation == "timeout" else "cancelled")
    time.sleep(1.7)
    assert not marker.exists()


def test_private_truth_workspaces_rejected(runner, tmp_path):
    workspace = tmp_path / "candidate"
    workspace.mkdir()
    (workspace / "main.py").write_text("print('hello')")
    (workspace / "truth").mkdir()
    with pytest.raises(ValueError, match="private evaluation"):
        runner.submit_job("test-python", workspace, "main.py")


def test_restart_does_not_blindly_relaunch_external_job(runner, tmp_path):
    workspace = tmp_path / "candidate"
    workspace.mkdir()
    (workspace / "main.py").write_text("import time;time.sleep(3)")
    job = runner.submit_job("test-python", workspace, "main.py")
    restarted = JobRunner(runner.root, runner.registry, allow_local_execution=True)
    assert restarted.get_job_status(job["id"])["status"] in {"queued", "running"}
    # Simulate unavailable owner identity without ever sending signals to a stale PID.
    with runner._lock:
        persisted = json.loads(runner._path(job["id"]).read_text())
        persisted["supervisor_identity"] = "no-such-owner-identity"
        runner._save(persisted)
    assert restarted.get_job_status(job["id"])["status"] == "unknown_after_restart"
    # Original supervisor still owns process termination; the restarted runner does not guess.
    runner._cancelled.add(job["id"])
    runner._threads[job["id"]].join(timeout=5)


def test_cancellation_from_separate_runner_reaches_live_supervisor(runner, tmp_path):
    workspace = tmp_path / "candidate"
    workspace.mkdir()
    (workspace / "main.py").write_text("import time; print('started',flush=True); time.sleep(20)")
    job = runner.submit_job("test-python", workspace, "main.py")
    external = JobRunner(runner.root, runner.registry)
    assert external.cancel_job(job["id"])["cancellation_requested"]
    assert runner.wait(job["id"])["status"] == "cancelled"
