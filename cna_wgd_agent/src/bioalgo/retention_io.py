"""Auditable pruning of reviewed, run-local derived artifacts.

Planning does not delete. Immutable intent receipts precede unlink, historical
seals remain untouched, and all file access is anchored to no-follow directory
file descriptors. Callers must protect active/incumbent/release dependencies.
"""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
import fcntl
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import uuid

from .util import stable_hash, utcnow

ARRAY_SUFFIXES = frozenset({".npz", ".npy"})
FIGURE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".webp", ".svg", ".pdf"})
PROTECTED_COMPONENTS = frozenset({"release", "releases", "baseline", "baselines", "frozen",
    "identities", "identity", "source", "sources", "code_snapshot", "retention", "shared"})
STAT_KEYS = ("dev", "ino", "size", "mode", "mtime_ns", "ctime_ns", "nlink")


def _stat(s):
    return {"dev": s.st_dev, "ino": s.st_ino, "size": s.st_size,
            "mode": s.st_mode, "mtime_ns": s.st_mtime_ns, "ctime_ns": s.st_ctime_ns,
            "nlink": s.st_nlink, "allocated_bytes": s.st_blocks * 512}


def _same(a, b, *, content_identity_only=False):
    keys = ("dev", "ino", "size", "mode", "mtime_ns") if content_identity_only else STAT_KEYS
    return all(a[k] == b[k] for k in keys)


def _absolute_directory(path):
    path = Path(os.path.abspath(os.fspath(path)))
    if path != path.resolve(strict=True) or not path.is_dir():
        raise ValueError("Retention directory must be a real directory without symlinks")
    return path


def _relative(root, value):
    path = Path(value)
    if path.is_absolute():
        try:
            path = path.relative_to(root)
        except ValueError as exc:
            raise ValueError("Retention path escapes the run") from exc
    rel = PurePosixPath(path.as_posix())
    if not rel.parts or any(part in ("", ".", "..") for part in rel.parts):
        raise ValueError("Retention path must name a child inside the run")
    return rel.as_posix()


@contextmanager
def _directory_fd(path):
    path = Path(path)
    fd = os.open(path.anchor, os.O_RDONLY | os.O_DIRECTORY)
    try:
        for part in path.parts[1:]:
            new = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            os.close(fd)
            fd = new
        yield fd
    finally:
        os.close(fd)


@contextmanager
def _parent_fd(run_fd, relative):
    parts = PurePosixPath(relative).parts
    fd = os.dup(run_fd)
    try:
        for part in parts[:-1]:
            new = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            os.close(fd)
            fd = new
        yield fd, parts[-1]
    finally:
        os.close(fd)


def _snapshot(run_fd, relative):
    with _parent_fd(run_fd, relative) as (parent_fd, name):
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent_fd)
        try:
            before = _stat(os.fstat(fd))
            if not stat.S_ISREG(before["mode"]):
                raise ValueError("Retention candidate is not a regular file")
            digest = hashlib.sha256()
            while chunk := os.read(fd, 1024 * 1024):
                digest.update(chunk)
            after = _stat(os.fstat(fd))
            named = _stat(os.stat(name, dir_fd=parent_fd, follow_symlinks=False))
            if not _same(before, after) or not _same(after, named):
                raise ValueError("Retention candidate changed while hashing")
            return {"path": relative, "sha256": digest.hexdigest(), "bytes": after["size"],
                    "stat": after}
        finally:
            os.close(fd)


def _protected(relative, paths):
    parts = PurePosixPath(relative).parts
    return (bool(set(parts) & PROTECTED_COMPONENTS)
            or any(relative == p or relative.startswith(p + "/") for p in paths))


def _kind(relative):
    p = PurePosixPath(relative)
    if len(p.parts) < 3 or p.parts[0] != "stages":
        return None
    if p.suffix.lower() in ARRAY_SUFFIXES:
        return "derived_array"
    if p.suffix.lower() in FIGURE_SUFFIXES and ("figures" in p.parts or p.parts[1].endswith("-figures")):
        return "derived_figure"
    return None


def _eligible(classification):
    return (isinstance(classification, dict)
        and classification.get("cleanup_allowed") is True
        and classification.get("classification") == "summary_only_eligible"
        and classification.get("retention") == "summary_only_eligible"
        and not classification.get("protected_reasons")
        and classification.get("scientific_qualified") is not True
        and classification.get("basic_qualified") is not True)


def _inside(relative, roots):
    return any(relative == root or relative.startswith(root + "/") for root in roots)


def _cache_name(relative):
    parts = PurePosixPath(relative).parts
    return (len(parts) == 3 and parts[0] == ".artifact-cache"
            and re.fullmatch(r"[0-9a-f]{64}", parts[2]) is not None and parts[1] == parts[2][:2])


def build_prune_plan(run_dir, *, candidate_id, classification, reason, artifact_roots,
                     gate_summary=None, protected_paths=(), candidate_bindings=None,
                     minimum_bytes=1024 * 1024):
    """Hash only approved stage roots; preserve all metadata and source identity.

    Run-local prepared arrays and finished-job inputs are derived copies and may
    be selected. Original inputs, releases and official baselines are not stage
    roots. Active or keep-full dependencies must be supplied as protected_paths.
    """
    root = _absolute_directory(run_dir)
    if not str(candidate_id).strip() or not str(reason).strip():
        raise ValueError("Retention candidate identity and reason are required")
    if type(minimum_bytes) is not int or minimum_bytes < 1:
        raise ValueError("Retention minimum_bytes must be a positive integer")
    roots = sorted(set(_relative(root, p) for p in artifact_roots))
    if any(PurePosixPath(p).parts[0] != "stages" or len(PurePosixPath(p).parts) < 2 for p in roots):
        raise ValueError("Only explicit candidate stage roots may be pruned")
    protected = sorted(set(_relative(root, p) for p in protected_paths))
    plan = {"schema_version": 1, "run_dir": str(root), "run_identity": _stat(root.stat()),
        "candidate_id": str(candidate_id), "candidate_bindings": deepcopy(candidate_bindings or {}),
        "classification": deepcopy(classification), "reason": str(reason),
        "gate_summary": deepcopy(gate_summary or {}), "artifact_roots": roots,
        "protected_paths": protected, "minimum_bytes": minimum_bytes, "created_at": utcnow(),
        "files": [], "cache_files": [], "skipped_symlinks": []}
    if _eligible(classification):
        seen = set()
        with _directory_fd(root) as run_fd:
            for relative in roots:
                folder = root / relative
                if folder.is_symlink() or folder.resolve(strict=True) != folder or not folder.is_dir():
                    raise ValueError("Artifact roots must be real directories inside the run")
                for current, dirs, names in os.walk(folder, followlinks=False):
                    for name in list(dirs):
                        p = Path(current) / name
                        if p.is_symlink():
                            plan["skipped_symlinks"].append(str(p.relative_to(root)))
                            dirs.remove(name)
                    for name in names:
                        p = Path(current) / name
                        rel = str(p.relative_to(root))
                        if rel in seen:
                            continue
                        seen.add(rel)
                        s = p.lstat()
                        if stat.S_ISLNK(s.st_mode):
                            plan["skipped_symlinks"].append(rel)
                            continue
                        kind = _kind(rel)
                        if (not kind or not stat.S_ISREG(s.st_mode) or s.st_size < minimum_bytes
                                or _protected(rel, protected)):
                            continue
                        row = _snapshot(run_fd, rel)
                        row["kind"] = kind
                        plan["files"].append(row)
            selected = Counter((r["stat"]["dev"], r["stat"]["ino"]) for r in plan["files"])
            cache = root / ".artifact-cache"
            if cache.exists() and not cache.is_symlink():
                for p in sorted(cache.glob("*/*")):
                    rel = str(p.relative_to(root))
                    if not _cache_name(rel) or _protected(rel, protected) or p.is_symlink():
                        continue
                    s = p.lstat()
                    if not stat.S_ISREG(s.st_mode) or s.st_size < minimum_bytes:
                        continue
                    if s.st_nlink != selected[(s.st_dev, s.st_ino)] + 1:
                        continue
                    row = _snapshot(run_fd, rel)
                    if row["sha256"] != p.name:
                        raise ValueError("Artifact cache content does not match its digest")
                    row["kind"] = "orphan_cas_after_prune"
                    plan["cache_files"].append(row)
    plan["files"].sort(key=lambda r: r["path"])
    plan["logical_bytes"] = sum(r["bytes"] for r in plan["files"] + plan["cache_files"])
    counts = Counter((r["stat"]["dev"], r["stat"]["ino"]) for r in plan["files"] + plan["cache_files"])
    unique = {(r["stat"]["dev"], r["stat"]["ino"]): r["stat"] for r in plan["files"] + plan["cache_files"]}
    plan["estimated_reclaimed_bytes"] = sum(s["allocated_bytes"] for key, s in unique.items() if counts[key] == s["nlink"])
    plan["plan_sha256"] = stable_hash(plan)
    return plan


def _persist_new(path, value):
    """Exclusive durable JSON; never overwrite a previous intent receipt."""
    data = json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False).encode()
    with _directory_fd(path.parent) as parent_fd:
        fd = os.open(path.name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=parent_fd)
        try:
            with os.fdopen(fd, "wb", closefd=False) as stream:
                stream.write(data)
                stream.flush()
                os.fsync(fd)
        finally:
            os.close(fd)
        os.fsync(parent_fd)


def _verify_plan(plan):
    unsigned = {k: v for k, v in plan.items() if k != "plan_sha256"}
    if plan.get("schema_version") != 1 or stable_hash(unsigned) != plan.get("plan_sha256"):
        raise ValueError("Retention plan integrity check failed")
    if not _eligible(plan.get("classification")):
        raise ValueError("Retention classification does not authorize cleanup")
    root = _absolute_directory(plan["run_dir"])
    identity = _stat(root.stat())
    if any(identity[k] != plan["run_identity"][k] for k in ("dev", "ino", "mode")):
        raise ValueError("Retention run directory identity changed")
    roots = [_relative(root, p) for p in plan["artifact_roots"]]
    if any(PurePosixPath(p).parts[0] != "stages" or len(PurePosixPath(p).parts) < 2 for p in roots):
        raise ValueError("Retention plan contains an invalid artifact root")
    protected = [_relative(root, p) for p in plan["protected_paths"]]
    seen = set()
    for collection, is_cache in ((plan["files"], False), (plan["cache_files"], True)):
        for row in collection:
            rel = _relative(root, row["path"])
            if rel != row["path"] or rel in seen or _protected(rel, protected):
                raise ValueError("Retention plan contains a duplicate or protected path")
            seen.add(rel)
            if row["bytes"] < plan["minimum_bytes"]:
                raise ValueError("Retention plan contains a small artifact")
            if is_cache:
                if not _cache_name(rel) or PurePosixPath(rel).name != row["sha256"]:
                    raise ValueError("Retention plan contains an invalid CAS entry")
            elif not _inside(rel, roots) or _kind(rel) != row["kind"]:
                raise ValueError("Retention plan contains a non-derived artifact")
    return root


def _assert_run_identity(root, run_fd, expected):
    _absolute_directory(root)
    current = _stat(root.stat())
    opened = _stat(os.fstat(run_fd))
    if any(current[k] != expected[k] or opened[k] != expected[k] for k in ("dev", "ino", "mode")):
        raise ValueError("Retention run directory identity changed")


def _make_receipt_directory(root, relative):
    with _directory_fd(root) as run_fd:
        fd = os.dup(run_fd)
        try:
            for part in PurePosixPath(relative).parts:
                try:
                    os.mkdir(part, 0o700, dir_fd=fd)
                except FileExistsError:
                    pass
                new = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
                os.close(fd)
                fd = new
        finally:
            os.close(fd)


def execute_prune_plan(plan, *, receipt_dir=None):
    """Recheck every byte binding, persist intent, then unlink listed files only.

    Failures leave a receipt and partial result. Re-plan surviving files before
    retrying. CAS entries are removed only after their last visible link is gone.
    """
    root = _verify_plan(plan)
    receipt_dir = root / "retention" if receipt_dir is None else Path(receipt_dir)
    receipt_dir = Path(os.path.abspath(receipt_dir))
    if not receipt_dir.is_relative_to(root) or receipt_dir == root:
        raise ValueError("Retention receipts must stay in a child directory of the run")
    # Refuse an existing symlink before mkdir; openat below protects races.
    if receipt_dir.exists() and receipt_dir != receipt_dir.resolve(strict=True):
        raise ValueError("Retention receipt directory contains a symlink")
    _make_receipt_directory(root, _relative(root, receipt_dir))
    _absolute_directory(receipt_dir)
    receipt_id = plan["plan_sha256"][:16] + "-" + uuid.uuid4().hex
    receipt = receipt_dir / (receipt_id + ".intent.json")
    result_path = receipt_dir / (receipt_id + ".result.json")
    result = {"schema_version": 1, "plan_sha256": plan["plan_sha256"], "status": "started",
        "receipt": str(receipt), "deleted": [], "cache_retained": [], "started_at": utcnow()}
    with _directory_fd(root) as run_fd:
        _assert_run_identity(root, run_fd, plan["run_identity"])
        lock_fd = os.open(".retention.lock", os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW, 0o600, dir_fd=run_fd)
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            # Complete preflight before any deletion or successful intent receipt.
            for row in plan["files"] + plan["cache_files"]:
                current = _snapshot(run_fd, row["path"])
                if current["sha256"] != row["sha256"] or not _same(current["stat"], row["stat"]):
                    raise ValueError("Retention artifact changed since planning: " + row["path"])
            _persist_new(receipt, {"status": "intent_recorded_before_unlink", "plan": plan})
            removed_links = Counter()
            try:
                for row in plan["files"] + plan["cache_files"]:
                    is_cache = row["kind"] == "orphan_cas_after_prune"
                    current = _snapshot(run_fd, row["path"])
                    key = (row["stat"]["dev"], row["stat"]["ino"])
                    if (current["sha256"] != row["sha256"]
                            or not _same(current["stat"], row["stat"], content_identity_only=bool(removed_links[key]))):
                        raise ValueError("Retention artifact changed before unlink: " + row["path"])
                    expected_links = row["stat"]["nlink"] - removed_links[key]
                    if current["stat"]["nlink"] != expected_links:
                        raise ValueError("Retention artifact links changed before unlink: " + row["path"])
                    if is_cache and current["stat"]["nlink"] != 1:
                        result["cache_retained"].append(row["path"])
                        continue
                    # Repeat namespace checks immediately before the descriptor-anchored unlink.
                    _assert_run_identity(root, run_fd, plan["run_identity"])
                    with _parent_fd(run_fd, row["path"]) as (parent_fd, name):
                        named = _stat(os.stat(name, dir_fd=parent_fd, follow_symlinks=False))
                        if not _same(named, current["stat"]):
                            raise ValueError("Retention artifact name changed before unlink")
                        os.unlink(name, dir_fd=parent_fd)
                        os.fsync(parent_fd)
                    removed_links[key] += 1
                    result["deleted"].append({"path": row["path"], "sha256": row["sha256"], "bytes": row["bytes"], "kind": row["kind"]})
                result["status"] = "completed"
            except BaseException as exc:
                result["status"] = "partial_failure"
                result["error_type"] = type(exc).__name__
                result["error"] = str(exc)
                raise
            finally:
                result["finished_at"] = utcnow()
                _persist_new(result_path, result)
        finally:
            os.close(lock_fd)
    result["result_path"] = str(result_path)
    return result
