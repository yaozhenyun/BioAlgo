"""Complete stat inventories before candidate artifacts can be pruned.

These observations never load prediction arrays, change scientific acceptance, or
claim filesystem reclamation or an atomic/peak measurement.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import uuid

_ROUND = re.compile(r"^(round-\d{3,})(?:-|$)")
_CANDIDATE = re.compile(r"seed|round-[0-9]{3,}")
_PREP = {"real-inputs", "supplemental-real-inputs", "supplemental-copykat-inputs",
         "semantic-input", "capability", "evidence"}
_PREDICTIONS = {"raw_prediction", "canonical_prediction", "other_prediction"}
_OBSERVATIONS = ("retention", "storage-observations")


class StorageObservationError(RuntimeError):
    """A complete, stable stat inventory could not be persisted."""


def _fsync_directory(path):
    if os.name == "posix":
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
                             | getattr(os, "O_NOFOLLOW", 0))
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


def _utc():
    return datetime.now(timezone.utc).isoformat()


def _scope(relative):
    parts = PurePosixPath(relative).parts
    for part in parts:
        match = _ROUND.match(part)
        if match:
            return match.group(1)
    if any(part == "seed" or part.startswith("seed-") for part in parts):
        return "seed"
    if ".artifact-cache" in parts:
        return "cache"
    if (len(parts) > 1 and parts[0] == "stages" and parts[1] in _PREP
            or any(part in {"prepared", "shared-inputs", "prepared-inputs"} for part in parts)):
        return "shared_prepared"
    return "overhead"


def _category(relative, scope):
    path = PurePosixPath(relative)
    parts, name = path.parts, path.name.lower()
    if ".artifact-cache" in parts:
        return "artifact_cache"
    if "retention" in parts:
        return "retention_evidence"
    if "code_snapshot" in parts:
        return "code_snapshot"
    if name == "scoring_input.npz":
        return "legacy_scoring_projection"
    if name == "axes.npz" or (name in {"observation_indices.npy", "gene_indices.npy"}
                                 and ("output" in parts or "prediction" in parts or "sparse_prediction" in parts)):
        return "prediction_axes"
    if name == "predictions.npz":
        if "jobs" in parts and "output" in parts:
            return "raw_prediction"
        return "canonical_prediction" if "prediction" in parts else "other_prediction"
    if name in {"relative_cna.npy", "callable_mask.npy", "relative_cna.bin", "callable_mask.bin"}:
        if "output" in parts:
            return "raw_prediction"
        if "prediction" in parts or "sparse_prediction" in parts:
            return "canonical_prediction"
    if name.endswith((".png", ".jpg", ".jpeg", ".webp", ".svg", ".pdf")) or "figures" in parts:
        return "figures"
    if name.endswith((".log", ".jsonl")) or name in {"stdout", "stderr"}:
        return "model_and_execution_logs"
    if "truth" in name or any(part in {"world", "worlds", "truth"} for part in parts):
        return "simulation_world_truth"
    if name == "input.npz" or any(part in {"input", "inputs"} for part in parts):
        return "exported_inputs"
    if scope == "shared_prepared":
        return "shared_preparation"
    if name.endswith((".npz", ".npy", ".h5", ".h5ad", ".hdf5", ".parquet", ".zarr", ".mtx", ".rds")):
        return "other_arrays"
    if name.endswith((".py", ".yaml", ".yml", ".toml", ".sh", ".md")):
        return "code_and_configuration"
    return "metadata_other"


def _file_state(value):
    return (value.st_dev, value.st_ino, value.st_mode, value.st_size,
            value.st_mtime_ns, value.st_ctime_ns, value.st_nlink,
            getattr(value, "st_blocks", None))


def _directory_state(value):
    return value.st_dev, value.st_ino, value.st_mode, value.st_mtime_ns, value.st_ctime_ns


def _metrics(rows):
    unique = {}
    for row in rows:
        key = row["device"], row["inode"]
        prior = unique.setdefault(key, row)
        if any(prior[field] != row[field] for field in
               ("size", "allocated_bytes", "nlink", "mtime_ns", "ctime_ns")):
            raise StorageObservationError("Hard-link metadata changed during observation")
    available = all(row["allocated_bytes"] is not None for row in unique.values())
    return {"file_path_count": len(rows), "logical_path_bytes": sum(row["size"] for row in rows),
            "unique_inode_count": len(unique),
            "unique_inode_logical_bytes": sum(row["size"] for row in unique.values()),
            "allocated_bytes": sum(row["allocated_bytes"] for row in unique.values()) if available else None,
            "allocated_bytes_available": available}


def _thresholds(values):
    return {key: {"strictly_below_1GB": value < 1_000_000_000 if value is not None else None,
                  "strictly_below_1GiB": value < 1_073_741_824 if value is not None else None}
            for key, value in values.items()
            if key in {"logical_path_bytes", "unique_inode_logical_bytes", "allocated_bytes"}}


def _inventory(folder):
    rows, file_states, directory_states = [], [], []
    for current, dirs, names in os.walk(folder, followlinks=False,
                                       onerror=lambda error: (_ for _ in ()).throw(error)):
        current = Path(current)
        before = current.lstat()
        if not stat.S_ISDIR(before.st_mode) or current.resolve(strict=True) != current:
            raise StorageObservationError("Nonlocal or symlinked inventory directory")
        directory_states.append((current, _directory_state(before), frozenset(dirs + names)))
        for name in list(dirs):
            child = current / name
            rel = child.relative_to(folder).parts
            if rel == _OBSERVATIONS:
                if child.is_symlink() or not child.is_dir():
                    raise StorageObservationError("Observation directory must not be a symlink")
                dirs.remove(name)
            elif child.is_symlink():
                raise StorageObservationError("Cannot certify an inventory containing directory symlinks")
        dirs.sort()
        for name in sorted(names):
            path = current / name
            value = path.lstat()
            if not stat.S_ISREG(value.st_mode):
                raise StorageObservationError("Cannot certify an inventory containing nonregular files")
            relative = path.relative_to(folder).as_posix()
            scope = _scope(relative)
            rows.append({"path": relative, "scope": scope, "category": _category(relative, scope),
                         "device": value.st_dev, "inode": value.st_ino, "size": value.st_size,
                         "allocated_bytes": value.st_blocks * 512 if hasattr(value, "st_blocks") else None,
                         "nlink": value.st_nlink, "mtime_ns": value.st_mtime_ns, "ctime_ns": value.st_ctime_ns})
            file_states.append((path, _file_state(value)))
    # Detect writes, additions, removals and changed aliases during this sequential walk.
    for path, expected in file_states:
        if _file_state(path.lstat()) != expected:
            raise StorageObservationError("File changed during storage observation")
    for path, expected, names in directory_states:
        if (_directory_state(path.lstat()) != expected
                or frozenset(item.name for item in path.iterdir()) != names):
            raise StorageObservationError("Directory changed during storage observation")
    return rows


def capture_candidate_storage(folder, candidate_id, *, phase, bindings):
    """Persist a threshold-free lane inventory and candidate view before cleanup.

    The returned binding is separate from scientific feedback and never changes a
    retention classification. An observation error must not authorize deletion.
    """
    folder = Path(os.path.abspath(os.fspath(folder)))
    if (folder.resolve(strict=True) != folder or not folder.is_dir()
            or not isinstance(candidate_id, str) or not _CANDIDATE.fullmatch(candidate_id)
            or phase not in {"measured_completion", "before_prune"}):
        raise StorageObservationError("Invalid candidate storage observation scope")
    started = _utc()
    try:
        rows = _inventory(folder)
        whole = _metrics(rows)
        local = [row for row in rows if row["scope"] == candidate_id]
        predictions = [row for row in local if row["category"] in _PREDICTIONS]
        by_inode = defaultdict(list)
        for row in rows:
            by_inode[(row["device"], row["inode"])].append(row)
        ownership = defaultdict(list)
        shared_local, external_links = [], 0
        for aliases in by_inode.values():
            scopes = {row["scope"] for row in aliases} - {"cache"}
            owner = next(iter(scopes)) if len(scopes) == 1 else ("shared_between_scopes" if scopes else "cache")
            ownership[owner].append(aliases[0])
            if candidate_id in scopes and len(scopes) > 1:
                shared_local.append(aliases[0])
            if aliases[0]["nlink"] > len(aliases):
                external_links += 1
        categories = {name: _metrics([row for row in local if row["category"] == name])
                      for name in sorted({row["category"] for row in local})}
        local_metrics = _metrics(local)
        prediction_metrics = _metrics(predictions)
        record = {"schema_version": 1, "kind": "candidate_complete_storage_observation",
                  "candidate_id": candidate_id, "phase": phase, "run_root": str(folder),
                  "started_at": started, "finished_at": _utc(), "snapshot_is_atomic": False,
                  "production_peak_observed": False, "minimum_file_bytes": 0,
                  "scope_complete": True, "excluded_paths": ["/".join(_OBSERVATIONS) + "/"],
                  "candidate_bindings": bindings, "whole_lane": whole,
                  "candidate": {"local": local_metrics,
                                "attributed": _metrics(ownership.get(candidate_id, [])),
                                "shared_with_other_scopes": _metrics(shared_local),
                                "predictions": prediction_metrics,
                                "prediction_file_count": len(predictions),
                                "prediction_result_present": bool(predictions),
                                "categories": categories,
                                "thresholds": _thresholds(local_metrics),
                                "prediction_thresholds": _thresholds(prediction_metrics) if predictions else None},
                  "allocation_ownership": {key: _metrics(value) for key, value in sorted(ownership.items())},
                  "external_or_excluded_hardlink_inode_count": external_links,
                  "file_inventory": rows,
                  "interpretation": [
                      "Stat observations include every regular file, including sub-1-MiB predictions, except prior observation reports.",
                      "All observed files and directories were checked for metadata stability before publication; this remains a sequential, non-atomic observation.",
                      "Candidate local scope follows candidate-prefixed paths; unassigned generation setup is lane overhead, not a zero-size measured candidate.",
                      "Shared and cache aliases are inode-deduplicated; local candidate sizes are not additive across candidates.",
                      "Observed allocated bytes are neither reclaimed bytes nor a guaranteed production peak.",
                      "No prediction files means absence of a measured prediction size, not zero-size scientific or storage success."]}
        encoded = (json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n").encode("utf-8")
        directory = folder.joinpath(*_OBSERVATIONS)
        for parent in [folder / "retention", directory]:
            parent.mkdir(exist_ok=True)
            if parent.is_symlink() or parent.resolve(strict=True) != parent:
                raise StorageObservationError("Observation output directory must remain run-local")
            _fsync_directory(parent.parent)
        path = directory / (candidate_id + "-" + phase + "-" + uuid.uuid4().hex + ".json")
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        descriptor = os.open(path, flags, 0o600)
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        _fsync_directory(directory)
        return {"path": str(path), "sha256": hashlib.sha256(encoded).hexdigest(), "bytes": len(encoded),
                "phase": phase, "observed_at": record["finished_at"], "snapshot_is_atomic": False,
                "whole_lane": whole, "candidate": record["candidate"]}
    except (OSError, ValueError, TypeError) as error:
        raise StorageObservationError("Unable to persist complete pre-retention storage observation") from error
