"""Opt-in bounded storage, separate from scientific qualification and sealed evidence."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import shutil
import stat
import tempfile
import time

from .round_retention import classify_round_retention
from .retention_io import build_prune_plan, execute_prune_plan
from .util import read_json, sha256, utcnow

_GIB = 1024 ** 3


class RetentionSpaceError(RuntimeError):
    category = "artifact_space_guard"


def retention_configuration(config):
    value = config.get("artifact_retention", {})
    if not isinstance(value, dict) or set(value) - {"enabled", "minimum_free_gib", "maximum_run_gib"}:
        raise ValueError("Invalid artifact_retention configuration")
    enabled = value.get("enabled", False)
    if type(enabled) is not bool:
        raise ValueError("artifact_retention.enabled must be boolean")
    result = {"enabled": enabled, "minimum_free_gib": value.get("minimum_free_gib", 100),
              "maximum_run_gib": value.get("maximum_run_gib", 60)}
    for key in ("minimum_free_gib", "maximum_run_gib"):
        v = result[key]
        if (type(v) not in (int, float) or not math.isfinite(v)
                or v < 0 or (key == "maximum_run_gib" and v == 0)):
            raise ValueError("artifact_retention." + key + " must be finite and positive (free may be zero)")
    return result


def allocated_run_bytes(folder):
    """Count each physical inode once; do not follow symlinks outside this run."""
    seen, total = set(), 0
    for current, dirs, names in os.walk(folder, followlinks=False, onerror=lambda exc: (_ for _ in ()).throw(exc)):
        dirs[:] = [name for name in dirs if not (Path(current) / name).is_symlink()]
        for name in names:
            p = Path(current) / name
            try:
                s = p.lstat()
            except FileNotFoundError:
                continue
            if not stat.S_ISREG(s.st_mode) or (s.st_dev, s.st_ino) in seen:
                continue
            seen.add((s.st_dev, s.st_ino))
            total += s.st_blocks * 512
    return total


class CampaignRetention:
    def __init__(self, folder, configuration, *, supplemental_required=False):
        self.folder = Path(os.path.abspath(os.fspath(folder)))
        if self.folder != self.folder.resolve(strict=True) or not self.folder.is_dir():
            raise ValueError("Retention run directory must not contain symlinks")
        self.configuration = dict(configuration)
        self.enabled = configuration["enabled"]
        self.supplemental_required = supplemental_required
        self.records = {}
        self.errors = []
        self.last_space = None
        self._scan_at = None
        self._allocated = None

    def _inside_file(self, path):
        original = Path(os.path.abspath(os.fspath(path)))
        resolved = original.resolve(strict=True)
        if (original != resolved or not resolved.is_relative_to(self.folder)
                or not resolved.is_file()):
            raise ValueError("Retention binding must be a regular run-local file without symlinks")
        return resolved

    def _binding(self, path):
        path = self._inside_file(path)
        return {"path": str(path), "sha256": sha256(path)}

    def _check_binding(self, binding):
        path = self._inside_file(binding["path"])
        if sha256(path) != binding["sha256"]:
            raise ValueError("Retention source binding changed: " + str(path.relative_to(self.folder)))
        return path

    def _persist(self):
        from .candidate_storage import _fsync_directory
        directory = self.folder / "retention"
        if directory.exists() and (directory.is_symlink() or directory.resolve() != directory):
            raise ValueError("Retention status directory must not be a symlink")
        directory.mkdir(exist_ok=True)
        _fsync_directory(self.folder)
        value = {"schema_version": 1, "configuration": self.configuration,
            "supplemental_required": self.supplemental_required, "candidates": self.records,
            "errors": self.errors, "latest_space": self.last_space, "updated_at": utcnow()}
        descriptor, temporary = tempfile.mkstemp(prefix=".index-", suffix=".tmp", dir=directory)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                json.dump(value, stream, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, directory / "index.json")
            _fsync_directory(directory)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    def _error(self, operation, exc, candidate_id=None):
        self.errors.append({"operation": operation, "candidate_id": candidate_id,
                            "type": type(exc).__name__, "reason": str(exc), "at": utcnow()})
        try:
            self._persist()
        except Exception:
            pass

    def summary(self):
        return {"enabled": self.enabled, "status": "cleanup_errors" if self.errors else "active",
                "index": str(self.folder / "retention" / "index.json"),
                "candidate_count": len(self.records), "error_count": len(self.errors),
                "latest_space": self.last_space}

    def record(self, candidate, feedback_path, *, scientific_status="not_qualified"):
        if not self.enabled:
            return None
        identifier = candidate.get("id")
        try:
            if not isinstance(identifier, str) or not re.fullmatch(r"seed|round-[0-9]{3,}", identifier):
                raise ValueError("Unsafe retention candidate ID")
            code = self._binding(candidate["code_artifact"])
            if code["sha256"] != candidate["code_sha256"]:
                raise ValueError("Retention candidate code identity mismatch")
            feedback_binding = self._binding(feedback_path)
            feedback = read_json(feedback_binding["path"])
            identity = feedback.get("measurement_identity", {})
            if (identity.get("candidate_id") != identifier
                    or identity.get("code_sha256") != code["sha256"]):
                raise ValueError("Retention feedback candidate identity mismatch")
            bindings = {"code": code, "feedback": feedback_binding}
            design = Path(code["path"]).with_name("design.md")
            if design.exists():
                bindings["design"] = self._binding(design)
            previous = self.records.get(identifier)
            if previous and previous["bindings"] != bindings:
                raise ValueError("Retention candidate already recorded with other evidence")
            self.records[identifier] = {"candidate_id": identifier, "bindings": bindings,
                "scientific_status": scientific_status, "recorded_at": utcnow(), "cleanup_status": "pending"}
            self._persist()
            self.records[identifier]["storage_observations"] = [
                self._observe_storage(identifier, "measured_completion")]
            self._persist()
            return self.records[identifier]
        except Exception as exc:
            self._error("record", exc, identifier)
            return None

    def _observe_storage(self, identifier, phase):
        from .candidate_storage import capture_candidate_storage
        entry = self.records[identifier]
        return capture_candidate_storage(self.folder, identifier, phase=phase,
                                         bindings=entry["bindings"])

    def _artifact_roots(self, identifier):
        stages = self.folder / "stages"
        if not stages.exists():
            return []
        if stages.is_symlink() or stages.resolve() != stages:
            raise ValueError("Retention stages directory must not be a symlink")
        roots = []
        for path in sorted(stages.iterdir()):
            if path.name.startswith(identifier + "-"):
                if path.is_symlink() or not path.is_dir():
                    raise ValueError("Retention stage root must be a real directory")
                roots.append(str(path))
        return roots

    def sweep(self, *, protected_candidate_ids=(), terminal=False):
        if not self.enabled:
            return None
        protected = set() if terminal else set(protected_candidate_ids) - {None}
        for identifier, entry in self.records.items():
            if entry["cleanup_status"] == "pruned":
                continue
            try:
                for binding in entry["bindings"].values():
                    self._check_binding(binding)
                feedback = read_json(entry["bindings"]["feedback"]["path"])
                classification = classify_round_retention(feedback,
                    scientific_status=entry["scientific_status"], terminal=True,
                    protected_reasons=["selected_incumbent"] if identifier in protected else (),
                    supplemental_required=self.supplemental_required)
                entry["classification"] = classification
                entry["cleanup_status"] = classification["retention"]
                if not classification["cleanup_allowed"]:
                    continue
                roots = self._artifact_roots(identifier)
                plan = build_prune_plan(self.folder, candidate_id=identifier,
                    classification=classification,
                    reason="Completed measured candidate failed non-H&E scientific checks; preserve scalar evidence and source",
                    artifact_roots=roots, candidate_bindings=entry["bindings"],
                    gate_summary={"failed_checks": classification["failed_checks"],
                                  "scientific_status": entry["scientific_status"]})
                if plan["files"] or plan["cache_files"]:
                    # Complete accounting must exist before deletion, including
                    # small files outside the prune plan's size threshold.
                    observation = self._observe_storage(identifier, "before_prune")
                    entry.setdefault("storage_observations", []).append(observation)
                    self._persist()
                    result = execute_prune_plan(plan)
                    entry["prune_result"] = result
                    entry["cleanup_status"] = "pruned" if result["status"] == "completed" else "cleanup_error"
                else:
                    entry["cleanup_status"] = "no_large_derived_files"
            except Exception as exc:
                entry["cleanup_status"] = "cleanup_error"
                self._error("sweep", exc, identifier)
        try:
            self._persist()
        except Exception as exc:
            self._error("persist", exc)
        return self.summary()

    def check_space(self, stage_name):
        if not self.enabled:
            return None
        try:
            free = shutil.disk_usage(self.folder).free
            now = time.monotonic()
            if self._scan_at is None or now - self._scan_at >= 60:
                self._allocated = allocated_run_bytes(self.folder)
                self._scan_at = now
            self.last_space = {"stage": stage_name, "free_bytes": free,
                "run_allocated_bytes": self._allocated, "run_scan_age_seconds": max(0, now - self._scan_at),
                "minimum_free_bytes": self.configuration["minimum_free_gib"] * _GIB,
                "maximum_run_bytes": self.configuration["maximum_run_gib"] * _GIB, "checked_at": utcnow()}
            self._persist()
            if free < self.last_space["minimum_free_bytes"]:
                raise RetentionSpaceError("Free storage below artifact_retention minimum before stage " + stage_name)
            if self._allocated > self.last_space["maximum_run_bytes"]:
                raise RetentionSpaceError("Run storage above artifact_retention maximum before stage " + stage_name)
            return self.last_space
        except RetentionSpaceError:
            raise
        except Exception as exc:
            raise RetentionSpaceError("Unable to verify storage guard before stage " + stage_name + ": " + str(exc)) from exc
