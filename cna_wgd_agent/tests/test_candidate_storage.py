"""Complete pre-prune accounting on real temporary files, without scientific jobs."""
from pathlib import Path
import hashlib
import json
import os

import numpy as np
import pytest

from bioalgo import candidate_storage as storage
from bioalgo import campaign_retention as retention
from bioalgo.util import read_json, sha256
from test_campaign_retention import candidate, coordinator


def persisted(binding):
    path = Path(binding["path"])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == binding["sha256"]
    return json.loads(path.read_text())


def write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def observe(folder, identifier="round-001", phase="measured_completion"):
    return storage.capture_candidate_storage(folder, identifier, phase=phase, bindings={})


def test_complete_small_predictions_and_aliases_are_measured_without_loading_arrays(tmp_path, monkeypatch):
    raw = write(tmp_path / "stages/round-001-real/jobs/a/output/predictions.npz", b"not-loaded" * 37)
    canonical = tmp_path / "stages/round-001-real/prediction/predictions.npz"
    canonical.parent.mkdir(parents=True)
    os.link(raw, canonical)
    cache = tmp_path / ".artifact-cache/objects/alias"
    cache.parent.mkdir(parents=True)
    os.link(raw, cache)
    code = write(tmp_path / "round-001/candidate.py", b"generated = True\n")
    axes = write(canonical.with_name("axes.npz"), b"axes" * 13)
    shared = write(tmp_path / "stages/real-inputs/input.npz", b"shared" * 47)
    linked_input = tmp_path / "stages/round-001-real/input.npz"
    os.link(shared, linked_input)
    other = write(tmp_path / "stages/round-002-real/jobs/b/output/predictions.npz", b"other")
    monkeypatch.setattr(np, "load", lambda *args, **kwargs: pytest.fail("No prediction payload reads"))
    report = persisted(observe(tmp_path))
    expected_files = [raw, canonical, cache, code, axes, shared, linked_input, other]
    unique = {p.stat().st_ino: p.stat() for p in expected_files}
    assert report["whole_lane"]["file_path_count"] == 8
    assert report["whole_lane"]["logical_path_bytes"] == sum(p.stat().st_size for p in expected_files)
    assert report["whole_lane"]["unique_inode_count"] == 5
    assert report["whole_lane"]["allocated_bytes"] == sum(s.st_blocks * 512 for s in unique.values())
    predictions = report["candidate"]["predictions"]
    assert predictions["file_path_count"] == 2 and predictions["unique_inode_count"] == 1
    assert predictions["unique_inode_logical_bytes"] == len(b"not-loaded" * 37)
    assert predictions["allocated_bytes"] == raw.stat().st_blocks * 512
    assert report["candidate"]["prediction_result_present"] is True
    assert report["candidate"]["categories"]["prediction_axes"]["unique_inode_logical_bytes"] == 52
    assert report["candidate"]["shared_with_other_scopes"]["allocated_bytes"] == shared.stat().st_blocks * 512
    assert report["allocation_ownership"]["round-001"]["allocated_bytes"] == sum(
        p.stat().st_blocks * 512 for p in (raw, code, axes))
    assert sum(v["allocated_bytes"] for v in report["allocation_ownership"].values()) == report["whole_lane"]["allocated_bytes"]
    assert report["minimum_file_bytes"] == 0 and report["scope_complete"] is True
    assert report["production_peak_observed"] is False and report["snapshot_is_atomic"] is False


def test_external_alias_is_not_claimed_as_reclaimed_storage(tmp_path):
    folder = tmp_path / "run"
    folder.mkdir()
    raw = write(folder / "stages/round-001-test/jobs/a/output/predictions.npz", b"prediction")
    os.link(raw, tmp_path / "outside")
    report = persisted(observe(folder))
    assert report["external_or_excluded_hardlink_inode_count"] == 1
    assert report["candidate"]["predictions"]["allocated_bytes"] == raw.stat().st_blocks * 512
    assert report["production_peak_observed"] is False
    assert "reclaimed_bytes" not in report


def test_no_prediction_is_not_a_zero_size_success(tmp_path):
    write(tmp_path / "round-001/design.md", b"proposal only")
    report = persisted(observe(tmp_path))
    assert report["candidate"]["prediction_file_count"] == 0
    assert report["candidate"]["prediction_result_present"] is False
    assert report["candidate"]["prediction_thresholds"] is None


def test_reports_are_immutable_and_excluded_from_later_inventories(tmp_path):
    write(tmp_path / "round-001/file.txt", b"science")
    first = observe(tmp_path)
    first_bytes = Path(first["path"]).read_bytes()
    second = observe(tmp_path, phase="before_prune")
    assert first["path"] != second["path"] and Path(first["path"]).read_bytes() == first_bytes
    report = persisted(second)
    assert report["whole_lane"]["logical_path_bytes"] == 7
    assert not any("storage-observations" in row["path"] for row in report["file_inventory"])
    assert report["excluded_paths"] == ["retention/storage-observations/"]


@pytest.mark.parametrize("identifier", ["round-001/../seed", "../seed", "round-1", "seed-other", "", None])
def test_invalid_scope_does_not_publish(tmp_path, identifier):
    with pytest.raises(storage.StorageObservationError):
        observe(tmp_path, identifier)
    assert not (tmp_path / "retention").exists()


@pytest.mark.parametrize("kind", ["file", "directory", "output"])
def test_symlinked_inventory_or_output_cannot_authorize_complete_accounting(tmp_path, kind):
    folder = tmp_path / "run"
    folder.mkdir()
    target = write(tmp_path / "outside/file.txt", b"untouched")
    if kind == "file":
        (folder / "link").symlink_to(target)
    elif kind == "directory":
        (folder / "link").symlink_to(target.parent, target_is_directory=True)
    else:
        (folder / "retention").mkdir()
        (folder / "retention/storage-observations").symlink_to(target.parent, target_is_directory=True)
    with pytest.raises(storage.StorageObservationError):
        observe(folder)
    assert target.read_bytes() == b"untouched"
    assert not list(target.parent.glob("*.json"))


@pytest.mark.parametrize("mutation", ["write", "add"])
def test_racing_files_or_directory_membership_refuse_complete_observation(tmp_path, monkeypatch, mutation):
    target = write(tmp_path / "round-001/target", b"before")
    original = Path.lstat
    calls = 0

    def changing(path, *args, **kwargs):
        nonlocal calls
        if path == target:
            calls += 1
            if calls == 2:
                if mutation == "write":
                    target.write_bytes(b"changed-longer")
                else:
                    target.with_name("new-file").write_bytes(b"new")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "lstat", changing)
    with pytest.raises(storage.StorageObservationError):
        observe(tmp_path)
    assert not (tmp_path / "retention").exists()


def test_before_prune_inventory_includes_small_retained_and_large_deleted_predictions(tmp_path, monkeypatch):
    instance = coordinator(tmp_path)
    row, feedback, legacy_array, _ = candidate(tmp_path)
    large = tmp_path / "stages/round-001-development/jobs/a/output/predictions.npz"
    large.parent.mkdir(parents=True)
    np.savez(large, relative_cna=np.arange(300000, dtype=np.float64).reshape(10, 30000),
             callable_mask=np.ones((10, 30000), dtype=bool))
    small = tmp_path / "stages/round-001-semantics/jobs/b/output/predictions.npz"
    small.parent.mkdir(parents=True)
    np.savez(small, relative_cna=np.zeros((1, 1)), callable_mask=np.ones((1, 1), dtype=bool))
    expected = large.stat().st_size + small.stat().st_size
    assert small.stat().st_size < 1024 ** 2 < large.stat().st_size
    assert instance.record(row, feedback) is not None
    first = instance.records[row["id"]]["storage_observations"][0]
    assert persisted(first)["candidate"]["predictions"]["unique_inode_logical_bytes"] == expected
    original = retention.execute_prune_plan
    seen = []

    def inspect_before_deletion(plan):
        entry = instance.records[row["id"]]
        binding = entry["storage_observations"][-1]
        report = persisted(binding)
        assert report["phase"] == "before_prune"
        assert large.exists() and small.exists()
        assert report["candidate"]["predictions"]["unique_inode_logical_bytes"] == expected
        index = read_json(tmp_path / "retention/index.json")
        assert index["candidates"][row["id"]]["storage_observations"][-1]["sha256"] == binding["sha256"]
        seen.append(binding)
        return original(plan)

    monkeypatch.setattr(retention, "execute_prune_plan", inspect_before_deletion)
    instance.sweep(terminal=True)
    assert len(seen) == 1 and not large.exists() and small.exists() and not legacy_array.exists()
    assert persisted(seen[0])["candidate"]["predictions"]["unique_inode_logical_bytes"] == expected
    assert len(instance.records[row["id"]]["storage_observations"]) == 2


def test_observation_failure_prevents_deletion_but_cannot_qualify_candidate(tmp_path, monkeypatch):
    instance = coordinator(tmp_path)
    row, feedback, array, _ = candidate(tmp_path)
    assert instance.record(row, feedback) is not None
    original_feedback = feedback.read_bytes()

    def unavailable(*args, **kwargs):
        raise storage.StorageObservationError("simulated inventory failure")

    monkeypatch.setattr(storage, "capture_candidate_storage", unavailable)
    monkeypatch.setattr(retention, "execute_prune_plan", lambda *args, **kwargs: pytest.fail("Deletion before measurement"))
    instance.sweep(terminal=True)
    assert array.exists() and feedback.read_bytes() == original_feedback
    assert instance.records[row["id"]]["scientific_status"] == "not_qualified"
    assert instance.summary()["status"] == "cleanup_errors"


def test_qualified_candidate_is_measured_without_becoming_prunable(tmp_path):
    instance = coordinator(tmp_path)
    row, feedback, array, _ = candidate(tmp_path, bad=False)
    instance.record(row, feedback, scientific_status="qualified")
    instance.sweep(terminal=True)
    assert array.exists()
    observations = instance.records[row["id"]]["storage_observations"]
    assert len(observations) == 1 and observations[0]["phase"] == "measured_completion"
    assert not list((tmp_path / "retention").glob("*.intent.json"))


def test_disabled_retention_still_has_no_filesystem_effect(tmp_path, monkeypatch):
    instance = retention.CampaignRetention(tmp_path, retention.retention_configuration({}))
    monkeypatch.setattr(storage, "capture_candidate_storage", lambda *args, **kwargs: pytest.fail("Disabled"))
    assert instance.record({}, "missing") is None
    assert instance.sweep(terminal=True) is None
    assert not list(tmp_path.iterdir())

@pytest.mark.parametrize("canonical_directory", ["prediction", "sparse_prediction"])
def test_sparse_prediction_payloads_and_axes_are_counted_and_aliases_deduplicated(tmp_path, monkeypatch, canonical_directory):
    raw = tmp_path / "stages/round-001-real/jobs/a/output"
    canonical = tmp_path / "stages/round-001-real" / canonical_directory
    canonical.mkdir(parents=True)
    signal = write(raw / "relative_cna.bin", np.arange(16, dtype="<f4").tobytes())
    mask = write(raw / "callable_mask.bin", bytes([1] * 16))
    for payload in (signal, mask):
        os.link(payload, canonical / payload.name)
    for name in ("observation_indices.npy", "gene_indices.npy"):
        path = raw / name
        np.save(path, np.arange(4, dtype=np.int64))
        os.link(path, canonical / name)
    write(raw / "prediction.json", b'{"prediction_format":"bioalgo_relative_cna_v1"}')
    write(canonical / "manifest.json", b'{"prediction_format":"bioalgo_relative_cna_v1"}')
    unrelated = write(tmp_path / "stages/round-001-real/workspace/input/relative_cna.bin", b"input")
    monkeypatch.setattr(np, "load", lambda *args, **kwargs: pytest.fail("No prediction payload reads"))
    monkeypatch.setattr(np, "memmap", lambda *args, **kwargs: pytest.fail("No prediction payload mapping"))
    report = persisted(observe(tmp_path))
    prediction = report["candidate"]["predictions"]
    assert prediction["file_path_count"] == 4 and prediction["unique_inode_count"] == 2
    assert prediction["logical_path_bytes"] == 160
    assert prediction["unique_inode_logical_bytes"] == 80
    assert prediction["allocated_bytes"] == signal.stat().st_blocks * 512 + mask.stat().st_blocks * 512
    assert report["candidate"]["prediction_result_present"] is True
    assert report["candidate"]["prediction_thresholds"]["allocated_bytes"]["strictly_below_1GB"] is True
    categories = report["candidate"]["categories"]
    assert categories["raw_prediction"]["file_path_count"] == 2
    assert categories["canonical_prediction"]["file_path_count"] == 2
    assert categories["prediction_axes"]["file_path_count"] == 4
    assert categories["prediction_axes"]["unique_inode_count"] == 2
    row = next(row for row in report["file_inventory"] if row["path"] == str(unrelated.relative_to(tmp_path)))
    assert row["category"] == "exported_inputs"
    assert report["whole_lane"]["file_path_count"] == 11
    assert sum(v["allocated_bytes"] for v in report["allocation_ownership"].values()) == report["whole_lane"]["allocated_bytes"]

@pytest.mark.parametrize("failure_at", ["run_directory", "retention_directory", "report_directory", "index_binding"])
def test_directory_or_index_durability_failure_prevents_pruning(tmp_path, monkeypatch, failure_at):
    instance = coordinator(tmp_path)
    row, feedback, array, _ = candidate(tmp_path)
    assert instance.record(row, feedback) is not None
    original_fsync = os.fsync
    failures = []

    def failing_sync(descriptor):
        path = Path(os.readlink("/proc/self/fd/" + str(descriptor)))
        target = {"run_directory": tmp_path, "retention_directory": tmp_path / "retention",
                  "report_directory": tmp_path / "retention/storage-observations"}.get(failure_at)
        fail = path == target
        if failure_at == "index_binding" and path == tmp_path / "retention":
            index = read_json(tmp_path / "retention/index.json")
            observations = index["candidates"][row["id"]].get("storage_observations", [])
            fail = any(item["phase"] == "before_prune" for item in observations)
        if fail:
            failures.append(path)
            raise OSError("simulated directory durability failure")
        return original_fsync(descriptor)

    monkeypatch.setattr(os, "fsync", failing_sync)
    monkeypatch.setattr(retention, "execute_prune_plan", lambda *args, **kwargs: pytest.fail("Deletion before durable accounting"))
    instance.sweep(terminal=True)
    assert failures and array.exists()
    assert instance.summary()["status"] == "cleanup_errors"
    assert instance.records[row["id"]]["scientific_status"] == "not_qualified"


def test_report_and_index_parent_entries_are_durable_before_prune(tmp_path, monkeypatch):
    instance = coordinator(tmp_path)
    row, feedback, array, _ = candidate(tmp_path)
    assert instance.record(row, feedback) is not None
    original_fsync = os.fsync
    original_replace = os.replace
    original_prune = retention.execute_prune_plan
    events = []

    def observed_sync(descriptor):
        path = Path(os.readlink("/proc/self/fd/" + str(descriptor)))
        original_fsync(descriptor)
        events.append(("fsync", path))

    def observed_replace(source, target, *args, **kwargs):
        original_replace(source, target, *args, **kwargs)
        events.append(("replace", Path(target)))

    def observed_prune(plan):
        binding = instance.records[row["id"]]["storage_observations"][-1]
        assert persisted(binding)["phase"] == "before_prune"
        report = Path(binding["path"])
        assert ("fsync", report) in events
        assert ("fsync", tmp_path) in events
        assert ("fsync", tmp_path / "retention") in events
        assert ("fsync", report.parent) in events
        index_replace = max(i for i, item in enumerate(events) if item == ("replace", tmp_path / "retention/index.json"))
        assert ("fsync", tmp_path / "retention") in events[index_replace + 1:]
        assert events.index(("fsync", report)) < index_replace
        assert events.index(("fsync", report.parent)) < index_replace
        return original_prune(plan)

    monkeypatch.setattr(os, "fsync", observed_sync)
    monkeypatch.setattr(os, "replace", observed_replace)
    monkeypatch.setattr(retention, "execute_prune_plan", observed_prune)
    instance.sweep(terminal=True)
    assert not array.exists() and instance.summary()["status"] == "active"
