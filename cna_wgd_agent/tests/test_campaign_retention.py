"""Real pruning plus unchanged audit/release behavior, with no model or scientific jobs."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import os

import numpy as np
import pytest

from bioalgo import campaign_retention as retention
from bioalgo import copykat_campaign as campaign
from bioalgo.autonomous_runtime import Journal
from bioalgo.autonomy_seal import CampaignSeal, verify_events
from bioalgo.campaign_evidence import paired_comparison
from bioalgo.copykat_release import verify_delivery_identity
from bioalgo.copykat_release_scope import sealed_stage_receipt
from bioalgo.util import write_json, read_json, sha256
from test_copykat_campaign_flow import framework
from test_denovo_campaign import denovo
from test_round_retention import feedback_fixture


def coordinator(folder):
    return retention.CampaignRetention(folder, retention.retention_configuration({
        "artifact_retention": {"enabled": True, "minimum_free_gib": 0, "maximum_run_gib": 60}}),
        supplemental_required=True)


def candidate(folder, identifier="round-001", *, bad=True):
    code = folder / identifier / "candidate.py"
    code.parent.mkdir(parents=True, exist_ok=True)
    code.write_text("value = 1\n")
    code.with_name("design.md").write_text("Retained design")
    feedback, _, _ = feedback_fixture(non_he_failure=bad)
    feedback["measurement_identity"].update(candidate_id=identifier, code_sha256=sha256(code))
    feedback_path = write_json(folder / (identifier + "-feedback.json"), feedback)
    output = folder / "stages" / (identifier + "-development") / "attempt-000"
    output.mkdir(parents=True)
    array = output / "prediction.npy"
    np.save(array, np.zeros(300000, dtype=np.float64))
    metadata = write_json(output / "prediction.json", {"arrays_file": array.name, "count": 300000})
    return {"id": identifier, "code_artifact": str(code), "code_sha256": sha256(code)}, feedback_path, array, metadata


def test_disabled_has_no_filesystem_effect(tmp_path):
    instance = retention.CampaignRetention(tmp_path, retention.retention_configuration({}))
    assert instance.record({}, "absent") is None
    assert instance.sweep(terminal=True) is None
    assert instance.check_space("any-stage") is None
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("config", [None, [], {"enabled": 1}, {"unknown": 1},
    {"minimum_free_gib": float("nan")}, {"maximum_run_gib": 0}, {"maximum_run_gib": True}])
def test_invalid_retention_settings_fail_before_campaign(config):
    with pytest.raises(ValueError):
        retention.retention_configuration({"artifact_retention": config})


def test_incumbent_preserved_until_terminal_then_only_large_derived_deleted(tmp_path):
    instance = coordinator(tmp_path)
    row, feedback, array, metadata = candidate(tmp_path)
    before = {str(p): sha256(p) for p in (Path(row["code_artifact"]), feedback, metadata)}
    instance.record(row, feedback)
    instance.sweep(protected_candidate_ids=[row["id"]])
    assert array.exists()
    assert instance.records[row["id"]]["classification"]["classification"] == "defer_full"
    instance.sweep(protected_candidate_ids=[row["id"]], terminal=True)
    assert not array.exists()
    assert instance.records[row["id"]]["cleanup_status"] == "pruned"
    assert all(sha256(path) == digest for path, digest in before.items())
    receipt = list((tmp_path / "retention").glob("*.intent.json"))
    assert len(receipt) == 1
    saved = read_json(receipt[0])["plan"]
    assert saved["candidate_bindings"]["code"]["sha256"] == row["code_sha256"]
    assert saved["classification"]["scientific_qualified"] is False
    instance.sweep(terminal=True)
    assert len(list((tmp_path / "retention").glob("*.intent.json"))) == 1


@pytest.mark.parametrize("scientific,bad,expected", [
    ("not_qualified", False, "basic_qualified"), ("qualified", True, "scientific_qualified")])
def test_storage_basic_and_scientific_qualified_keep_every_array(tmp_path, scientific, bad, expected):
    instance = coordinator(tmp_path)
    row, feedback, array, _ = candidate(tmp_path, bad=bad)
    instance.record(row, feedback, scientific_status=scientific)
    instance.sweep(terminal=True)
    assert array.exists()
    classification = instance.records[row["id"]]["classification"]
    assert classification["classification"] == expected
    assert classification["scientific_qualified"] == (scientific == "qualified")
    assert not list((tmp_path / "retention").glob("*.intent.json"))


@pytest.mark.parametrize("tamper", ["code", "feedback", "identity"])
def test_changed_bindings_never_authorize_cleanup(tmp_path, tamper):
    instance = coordinator(tmp_path)
    row, feedback, array, _ = candidate(tmp_path)
    if tamper == "identity":
        doc = read_json(feedback); doc["measurement_identity"]["code_sha256"] = "a" * 64
        write_json(feedback, doc)
    instance.record(row, feedback)
    if tamper == "code": Path(row["code_artifact"]).write_text("changed = True")
    if tamper == "feedback": write_json(feedback, {})
    instance.sweep(terminal=True)
    assert array.exists() and instance.summary()["status"] == "cleanup_errors"
    assert not list((tmp_path / "retention").glob("*.intent.json"))


def test_shared_active_and_other_candidate_files_survive_prune(tmp_path):
    instance = coordinator(tmp_path)
    row, feedback, array, _ = candidate(tmp_path)
    other, _, other_array, _ = candidate(tmp_path, "round-002")
    shared = tmp_path / "stages" / "real-inputs" / "prepared.npy"
    shared.parent.mkdir(); np.save(shared, np.zeros(300000))
    # A protected shared link prevents the CAS inode from being reclaimed.
    linked = tmp_path / "stages" / "supplemental-inputs" / "shared.npy"
    linked.parent.mkdir(); os.link(array, linked)
    instance.record(row, feedback)
    instance.sweep(terminal=True)
    assert not array.exists() and linked.exists() and shared.exists() and other_array.exists()
    assert sha256(linked)


def test_free_space_is_fresh_run_walk_throttled_and_hardlinks_deduplicated(tmp_path, monkeypatch):
    instance = coordinator(tmp_path)
    p = tmp_path / "payload"; p.write_bytes(b"a" * 8192); os.link(p, tmp_path / "link")
    assert retention.allocated_run_bytes(tmp_path) == p.stat().st_blocks * 512
    scans, free_calls, now = [], [], [0.]
    monkeypatch.setattr(retention, "allocated_run_bytes", lambda folder: scans.append(folder) or 99)
    monkeypatch.setattr(retention.shutil, "disk_usage", lambda folder: free_calls.append(folder) or SimpleNamespace(free=10**12))
    monkeypatch.setattr(retention.time, "monotonic", lambda: now[0])
    instance.check_space("one"); now[0] = 20.; instance.check_space("two")
    assert len(scans) == 1 and len(free_calls) == 2
    now[0] = 61.; instance.check_space("three")
    assert len(scans) == 2 and len(free_calls) == 3


@pytest.mark.parametrize("kind", ["free", "run"])
def test_space_limits_raise_operational_block_without_deleting_active_files(tmp_path, monkeypatch, kind):
    instance = coordinator(tmp_path)
    row, _, array, _ = candidate(tmp_path)
    instance.configuration["minimum_free_gib"] = 100
    monkeypatch.setattr(retention.shutil, "disk_usage", lambda folder: SimpleNamespace(free=0 if kind == "free" else 200*1024**3))
    monkeypatch.setattr(retention, "allocated_run_bytes", lambda folder: 61*1024**3 if kind == "run" else 0)
    with pytest.raises(retention.RetentionSpaceError) as caught:
        instance.check_space("round-001-development")
    assert caught.value.category == "artifact_space_guard" and array.exists()


def test_pruned_history_keeps_scalar_pairing_and_seal_but_cannot_be_replayed(tmp_path):
    source = tmp_path / "source.py"; source.write_text("frozen=True")
    seal = CampaignSeal(tmp_path); seal.create({}, [source])
    journal = Journal(tmp_path / "stages")
    def run_stage(name):
        seal.append("stage_started", {"name": name})
        def operation(out):
            np.save(out / "large.npy", np.zeros(300000))
            return {"measured": True}
        result = journal.stage(name, {}, operation)
        seal.append("stage_completed", {"name": name, "receipt_sha256": sha256(tmp_path / "stages" / name / "complete.json")})
        return result
    old_name, current_name = "round-001-science", "round-002-science"
    run_stage(old_name); run_stage(current_name)
    row, feedback, _, _ = candidate(tmp_path)
    original_events = sha256(seal.events)
    instance = coordinator(tmp_path); instance.record(row, feedback); instance.sweep(terminal=True)
    seal.verify(); events = verify_events(tmp_path)
    assert sha256(seal.events) == original_events
    assert sealed_stage_receipt(tmp_path, current_name, events)["result"] == {"measured": True}
    with pytest.raises(ValueError): sealed_stage_receipt(tmp_path, old_name, events)
    with pytest.raises(ValueError, match="Stage artifact changed"):
        journal.stage(old_name, {}, lambda _: pytest.fail("must not replay pruned stage"))
    measured = read_json(feedback)
    paired = paired_comparison({"id": row["id"], "code": {"sha256": row["code_sha256"]}},
        measured, "round-002", deepcopy(measured), current_code_sha256=row["code_sha256"])
    assert paired["summary"]["status"] == "measured_comparison"
    assert paired["summary"]["degraded_cells"] == 0


@pytest.mark.parametrize("cleanup_error", [False, True])
def test_controller_retention_preserves_qualified_release_and_old_default(framework, monkeypatch, cleanup_error):
    root, config, _, _ = framework
    config["artifact_retention"] = {"enabled": True, "minimum_free_gib": 0, "maximum_run_gib": 60}
    apply = campaign.apply_candidate
    def large_output(observation, candidate, output, **kwargs):
        result = apply(observation, candidate, output, **kwargs)
        np.save(Path(output) / "large.npy", np.zeros(300000))
        return result
    # evaluate_panel fixture closes over its own apply; add a large derived file to
    # each actual sealed development stage as well as real/replay stages.
    evaluate = campaign.evaluate_panel
    def large_panel(*args, **kwargs):
        result = evaluate(*args, **kwargs)
        np.save(Path(args[3]) / "large.npy", np.zeros(300000))
        return result
    monkeypatch.setattr(campaign, "apply_candidate", large_output)
    monkeypatch.setattr(campaign, "evaluate_panel", large_panel)
    if cleanup_error:
        def fail_pruning(plan):
            raise OSError("fixture unlink unavailable")
        monkeypatch.setattr(retention, "execute_prune_plan", fail_pruning)
    result = campaign.run_campaign(root, config, "retention-controller")
    assert result["status"] == "qualified", result
    folder = root / "runs" / "retention-controller"
    index = read_json(folder / "retention" / "index.json")
    assert set(index["candidates"]) == {"seed", "round-001", "round-002"}
    assert index["candidates"]["round-002"]["classification"]["scientific_qualified"]
    assert bool(index["errors"]) == cleanup_error
    assert index["candidates"]["round-001"]["cleanup_status"] == ("cleanup_error" if cleanup_error else "pruned")
    assert bool(list((folder / "stages" / "round-001-development").rglob("large.npy"))) == cleanup_error
    assert list((folder / "stages" / "round-002-development").rglob("large.npy"))
    assert verify_events(folder)[-1]["event"] == "qualified"
    verify_delivery_identity(result["release"])


def test_controller_space_guard_blocks_before_any_scientific_stage(framework, monkeypatch):
    root, config, _, _ = framework
    config["artifact_retention"] = {"enabled": True, "minimum_free_gib": 100, "maximum_run_gib": 60}
    monkeypatch.setattr(retention.shutil, "disk_usage", lambda folder: SimpleNamespace(free=1))
    result = campaign.run_campaign(root, config, "retention-space")
    assert result["status"] == "blocked" and result["category"] == "artifact_space_guard"
    assert result["failed_stage"] == "real-inputs"
    assert result["measured_candidate_count"] == 0 and not result["scientific_qualification"]
    assert not any(event["event"] == "stage_started" for event in verify_events(root / "runs" / "retention-space"))


def test_coordinator_rejects_symlink_root_and_uses_exclusive_index_temporary(tmp_path):
    actual = tmp_path / "actual"; actual.mkdir()
    alias = tmp_path / "alias"; alias.symlink_to(actual, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        coordinator(alias)
    instance = coordinator(actual)
    directory = actual / "retention"; directory.mkdir()
    outside = tmp_path / "outside"; outside.write_text("must remain unchanged")
    # A predictable tempfile symlink from the former write_json convention must
    # never be opened by the exclusive randomized status writer.
    (directory / "index.pending.json.tmp").symlink_to(outside)
    instance.sweep(terminal=True)
    assert outside.read_text() == "must remain unchanged"
    assert read_json(directory / "index.json")["errors"] == []


def test_controller_disabled_default_writes_no_retention_state(framework):
    root, config, _, _ = framework
    config["max_rounds"] = 1
    result = campaign.run_campaign(root, config, "retention-disabled")
    assert result["status"] == "not_qualified"
    assert "artifact_retention" not in result
    assert not (root / "runs" / "retention-disabled" / "retention").exists()


def test_denovo_retention_records_only_fresh_candidates_and_keeps_release(denovo):
    root, config, _, _, _, _ = denovo
    config["artifact_retention"] = {"enabled": True, "minimum_free_gib": 0, "maximum_run_gib": 60}
    result = campaign.run_campaign(root, config, "retention-denovo")
    assert result["status"] == "qualified", result
    folder = root / "runs" / "retention-denovo"
    index = read_json(folder / "retention" / "index.json")
    assert set(index["candidates"]) == {"round-001", "round-002"}
    assert index["candidates"]["round-002"]["classification"]["scientific_qualified"]
    assert not index["errors"]
    verify_delivery_identity(result["release"])
