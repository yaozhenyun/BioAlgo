"""Synthetic launcher/ownership tests. No Docker jobs or model calls are started."""
import hashlib
import json
from pathlib import Path
import signal
from types import SimpleNamespace

import pytest
import yaml

from bioalgo import dual_campaign as dual
from bioalgo.util import read_json, sha256, write_json


def job_fixture(tmp_path, *, status="running"):
    folder = tmp_path / "run-parent"
    path = folder / "stages" / "case" / "jobs" / "candidate" / "job.json"
    path.parent.mkdir(parents=True)
    lane = {"folder":str(folder), "pid":41001, "process_start_ticks":"12345"}
    spec = {"environment":{"kind":"docker"}, "workspace":str(folder / "workspace")}
    fingerprint = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    identity = hashlib.sha256(json.dumps({"job_record_path":str(path),
        "fingerprint":fingerprint}, sort_keys=True).encode()).hexdigest()
    container = {"identity_version":1, "job_record_path":str(path),
        "identity_sha256":identity, "name":"bioalgo-" + identity}
    job = {"id":"candidate", "status":status, "fingerprint":fingerprint, "spec":spec,
        "container":container, "supervisor_pid":41001, "supervisor_identity":"12345",
        "output_dir":str(path.parent / "output"),
        "command":["docker", "run", "--name", container["name"],
            "--label", "bioalgo.job-identity=" + identity]}
    write_json(path, job)
    return path, lane, job


class Process:
    def __init__(self, pid=41001, code=None):
        self.pid, self.returncode, self.signals = pid, code, []
    def poll(self):
        return self.returncode
    def send_signal(self, value):
        self.signals.append(value)
    def terminate(self):
        self.signals.append(signal.SIGTERM)
        self.returncode = -15
    def kill(self):
        self.signals.append(signal.SIGKILL)
        self.returncode = -9
    def wait(self, timeout=None):
        return self.returncode


def fake_docker(monkeypatch, job, *, label=None, unavailable=False):
    calls, state = [], {"present":True}
    cid = "b" * 64
    def run(command, **kwargs):
        calls.append(command)
        if unavailable:
            return SimpleNamespace(returncode=1, stdout="", stderr="daemon unavailable")
        if command[1] == "inspect":
            if state["present"]:
                obj = {"Id":cid, "Config":{"Labels":{"bioalgo.job-identity":
                    job["container"]["identity_sha256"] if label is None else label}}}
                return SimpleNamespace(returncode=0, stdout=json.dumps([obj]), stderr="")
            return SimpleNamespace(returncode=1, stdout="", stderr="No such container")
        if command[1:3] == ["rm", "-f"]:
            assert command[-1] == cid
            state["present"] = False
            return SimpleNamespace(returncode=0, stdout=cid, stderr="")
        assert command[1:3] == ["ps", "-a"]
        assert "--filter" in command
        return SimpleNamespace(returncode=0, stdout=cid if state["present"] else "", stderr="")
    monkeypatch.setattr(dual.subprocess, "run", run)
    monkeypatch.setattr(dual.shutil, "which", lambda command:"/usr/bin/docker")
    monkeypatch.setattr(dual, "_owned_cli_identity", lambda *args:None)
    return calls


def test_deadline_cleanup_cancels_only_owned_container_and_preserves_previous_record(tmp_path, monkeypatch):
    path, lane, job = job_fixture(tmp_path)
    before = sha256(path)
    calls = fake_docker(monkeypatch, job)
    child = Process()
    result = dual._stop_children({"parent":child}, {"parent":lane}, grace_seconds=0)
    assert result["status"] == "confirmed"
    assert read_json(path)["status"] == "cancelled"
    assert sha256(path.with_name("dual-cleanup-before.json")) == before
    assert path.with_name("cancel.requested").is_file()
    assert child.signals == [signal.SIGINT, signal.SIGTERM]
    assert [call[-1] for call in calls if call[1:3] == ["rm", "-f"]] == ["b" * 64]
    assert all("bioalgo-candidate" not in str(call) for call in calls)


@pytest.mark.parametrize("defect", ["supervisor", "copied_record", "foreign_workspace", "live_label"])
def test_foreign_or_unbound_jobs_are_never_removed(tmp_path, monkeypatch, defect):
    path, lane, job = job_fixture(tmp_path)
    calls = fake_docker(monkeypatch, job, label="foreign" if defect == "live_label" else None)
    if defect == "supervisor":
        job["supervisor_pid"] = 999
    elif defect == "copied_record":
        job["container"]["job_record_path"] = str(tmp_path / "unrelated/job.json")
    elif defect == "foreign_workspace":
        job["spec"]["workspace"] = str(tmp_path / "unrelated")
    write_json(path, job)
    result = dual._stop_children({"parent":Process()}, {"parent":lane}, grace_seconds=0)
    assert result["status"] == "unresolved"
    assert read_json(path)["status"] == "running"
    assert not any(call[1:3] == ["rm", "-f"] for call in calls)


def test_daemon_failure_is_unresolved_not_false_terminal(tmp_path, monkeypatch):
    path, lane, job = job_fixture(tmp_path)
    fake_docker(monkeypatch, job, unavailable=True)
    result = dual._stop_children({"parent":Process()}, {"parent":lane}, grace_seconds=0)
    assert result["status"] == "unresolved"
    assert read_json(path)["status"] == "running"
    assert not path.with_name("dual-cleanup-before.json").exists()


def test_terminal_evidence_is_not_rewritten_or_container_inspected(tmp_path, monkeypatch):
    path, lane, job = job_fixture(tmp_path, status="completed")
    before = sha256(path)
    calls = fake_docker(monkeypatch, job)
    result = dual._stop_children({"parent":Process(code=0)}, {"parent":lane}, grace_seconds=0)
    assert result["status"] == "confirmed" and not calls
    assert sha256(path) == before


def launch_fixture(tmp_path, monkeypatch, *, code=0, child_status="qualified", second_launch_error=False,
                   cleanup_status="confirmed"):
    from bioalgo import copykat_panel
    monkeypatch.setattr(copykat_panel, "checked_panel", lambda *args:{"seeds":[1]})
    config = {"development_panel":"fixture.json", "qualification_seeds":{"parent":101, "denovo":102},
        "campaign_output_root":str(tmp_path / "output"),
        "execution_parallelism":{"max_workers":4, "cpu_budget":8, "memory_budget_gib":64},
        "seed_candidate":{"code_artifact":"prior.py"}, "lessons_file":"old.md"}
    processes, cleanups = [], []
    def popen(command, **kwargs):
        if second_launch_error and processes:
            raise OSError("fixture second lane launch failed")
        run_id = command[command.index("--run-id") + 1]
        folder = Path(config["campaign_output_root"]) / run_id
        folder.mkdir(parents=True)
        if child_status == "invalid_json":
            (folder / "status.json").write_text("{")
        else:
            write_json(folder / "status.json", {"status":child_status})
        process = Process(pid=41001 + len(processes), code=code)
        processes.append(process)
        return process
    def stop(children, lanes, **kwargs):
        cleanups.append(sorted(children))
        for process in children.values():
            if process.returncode is None:
                process.returncode = -2
        return {"status":cleanup_status, "jobs":[], "unresolved":[] if cleanup_status=="confirmed" else
                [{"reason":"fixture uncertain Docker state"}]}
    monkeypatch.setattr(dual.subprocess, "Popen", popen)
    monkeypatch.setattr(dual, "_process_identity", lambda pid:"12345")
    monkeypatch.setattr(dual, "_stop_children", stop)
    return config, processes, cleanups


def test_dual_launch_isolates_paths_configs_and_success(tmp_path, monkeypatch):
    config, processes, cleanups = launch_fixture(tmp_path, monkeypatch)
    result = dual.run_dual_campaign(tmp_path, config, "test")
    assert result["status"] == "qualified"
    assert cleanups == [["denovo", "parent"]]
    parent, denovo = result["lanes"]["parent"], result["lanes"]["denovo"]
    assert parent["folder"] != denovo["folder"]
    configs = [yaml.safe_load(Path(lane["config"]).read_text()) for lane in [parent, denovo]]
    assert "seed_candidate" in configs[0] and "seed_candidate" not in configs[1]
    assert configs[0]["qualification_seed"] != configs[1]["qualification_seed"]


def test_dual_deadline_cleans_both_children_and_records_exit_states(tmp_path, monkeypatch):
    config, processes, cleanups = launch_fixture(tmp_path, monkeypatch, code=None, child_status="running")
    monkeypatch.setattr(dual, "campaign_timeout", lambda config:1)
    clock = iter([0, 2])
    monkeypatch.setattr(dual.time, "monotonic", lambda:next(clock))
    result = dual.run_dual_campaign(tmp_path, config, "deadline")
    assert result["status"] == "deadline_exceeded"
    assert cleanups == [["denovo", "parent"]]
    assert all(lane["exit_code"] == -2 and lane["status"] == "blocked" for lane in result["lanes"].values())


def test_startup_failure_cleans_started_lane_and_saves_terminal_manifest(tmp_path, monkeypatch):
    config, processes, cleanups = launch_fixture(tmp_path, monkeypatch, code=None, child_status="running",
                                                second_launch_error=True)
    with pytest.raises(OSError, match="second lane"):
        dual.run_dual_campaign(tmp_path, config, "failed")
    saved = read_json(Path(config["campaign_output_root"]) / "failed/status.json")
    assert saved["status"] == "launcher_failed"
    assert saved["lanes"]["parent"]["exit_code"] == -2
    assert saved["lanes"]["parent"]["status"] == "blocked"
    assert cleanups == [["parent"]]


@pytest.mark.parametrize("code,status", [(1,"qualified"), (0,"invalid_json")])
def test_invalid_child_result_never_qualifies(tmp_path, monkeypatch, code, status):
    config, _, _ = launch_fixture(tmp_path, monkeypatch, code=code, child_status=status)
    result = dual.run_dual_campaign(tmp_path, config, "bad-result")
    assert result["status"] == "not_qualified"
    assert all(lane["status"] == "blocked" for lane in result["lanes"].values())


def test_cleanup_uncertainty_blocks_success_even_if_children_claim_qualified(tmp_path, monkeypatch):
    config, _, _ = launch_fixture(tmp_path, monkeypatch, cleanup_status="unresolved")
    result = dual.run_dual_campaign(tmp_path, config, "uncertain")
    assert result["status"] == "cleanup_unresolved"


def test_unverified_live_launch_client_does_not_become_false_terminal(tmp_path, monkeypatch):
    path, lane, job = job_fixture(tmp_path)
    job['pid'] = 52525
    write_json(path, job)
    calls = fake_docker(monkeypatch, job)
    monkeypatch.setattr(dual, '_process_identity', lambda pid:'unverified-start')
    monkeypatch.setattr(dual.os, 'killpg', lambda *args:pytest.fail('Unverified PID must not be signalled'))
    result = dual._stop_children({'parent':Process()}, {'parent':lane}, grace_seconds=0)
    assert result['status'] == 'unresolved'
    assert read_json(path)['status'] == 'running'
    assert any(call[1:3] == ['rm', '-f'] for call in calls)
    assert 'launch client termination' in result['unresolved'][0]['reason']


def test_verified_launch_client_stops_before_container_absence_check(tmp_path, monkeypatch):
    path, lane, job = job_fixture(tmp_path)
    job['pid'] = 52525
    write_json(path, job)
    events = []
    identity = {'pid':52525, 'start_ticks':'verified-start', 'process_group':52525}
    monkeypatch.setattr(dual.shutil, 'which', lambda command:'/usr/bin/docker')
    monkeypatch.setattr(dual, '_process_identity', lambda pid:'verified-start')
    monkeypatch.setattr(dual.os, 'getpgid', lambda pid:52525)
    monkeypatch.setattr(dual.os, 'killpg', lambda *args:events.append('kill-verified-cli'))
    def inspect(*args, **kwargs):
        events.append('inspect-container')
        return None
    monkeypatch.setattr(dual, '_docker_inspect', inspect)
    assert dual._finish_owned_job(path, lane, cli_identity=identity)['status'] == 'cancelled'
    assert events == ['kill-verified-cli', 'inspect-container']
