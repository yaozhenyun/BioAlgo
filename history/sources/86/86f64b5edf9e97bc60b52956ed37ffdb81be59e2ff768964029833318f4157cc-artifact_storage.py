"""Lossless, bounded NPZ transport and shared immutable prediction storage.

Every visible path is a regular file. Hard links save blocks without a lifetime
dependency on the cache or another pathname; unsupported filesystems copy bytes.
Candidate source and raw output bytes are never rewritten.
"""
from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager, ExitStack
import errno
import os
from pathlib import Path
import shutil
import tempfile
import zipfile

import numpy as np

from .paths import resolve_artifact
from .util import read_json, sha256
from .binning import BIN_LAYOUT, BIN_AXIS_KEYS, binning_policy, is_binned_prediction, validate_bin_axes

AXIS_KEYS = frozenset(("spot_ids", "section_ids", "gene_ids", "chromosomes", "starts", "ends"))
OUTPUT_KEYS = frozenset(("relative_cna", "callable_mask", "tumor_score", "clone_labels",
                        "clone_ids", "clone_profiles", "wgd_score", "wgd_section_ids", "wgd_clone_ids", "normal_reference_mask"))
SHARED_LAYOUT = "npz_shared_axes_v1"
COPY_CHUNK_BYTES = 1024 * 1024
MAX_MEMBER_BYTES = 4 * 1024**3
MAX_AXIS_BYTES = 64 * 1024**2


def npz_headers(path, *, max_member_bytes=MAX_MEMBER_BYTES, max_members=64):
    """Read safe numeric NPY headers only, with duplicate and expansion bounds."""
    result = {}
    with zipfile.ZipFile(path) as archive:
        entries = archive.infolist()
        if len(entries) > max_members:
            raise ValueError("NPZ member count exceeds artifact budget")
        for entry in entries:
            name = entry.filename
            if not name.endswith(".npy") or "/" in name or "\\" in name:
                raise ValueError("Unexpected NPZ member name")
            key = name[:-4]
            if not key or key in result:
                raise ValueError("Duplicate NPZ array members")
            with archive.open(entry) as stream:
                version = np.lib.format.read_magic(stream)
                if version == (1, 0):
                    shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
                elif version in {(2, 0), (3, 0)}:
                    shape, fortran, dtype = np.lib.format.read_array_header_2_0(stream)
                else:
                    raise ValueError("Unsupported NPY header")
                header_bytes = stream.tell()
            count = 1
            for length in shape:
                if type(length) is not int or length < 0:
                    raise ValueError("Invalid NPY shape")
                count *= length
            size = count * dtype.itemsize
            if dtype.hasobject:
                raise ValueError("Object arrays are not permitted")
            if size > max_member_bytes or entry.file_size != size + header_bytes:
                raise ValueError("NPY expanded size exceeds budget or differs from header")
            result[key] = {"shape": shape, "dtype": dtype, "fortran": fortran, "nbytes": size}
    return result


def copy_npz_members(source, target, keys, *, extra=None):
    """Recompress selected NPY byte streams in 1 MiB blocks, adding small arrays."""
    keys = tuple(keys)
    headers = npz_headers(source)
    if len(keys) != len(set(keys)) or not set(keys) <= headers.keys():
        raise ValueError("Missing or duplicate requested NPZ members")
    extra = extra or {}
    if set(keys) & set(extra):
        raise ValueError("NPZ overlay overlaps copied members")
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix="." + target.name + "-", dir=target.parent)
    os.close(fd)
    try:
        with zipfile.ZipFile(source) as src, zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED,
                                                          compresslevel=6, allowZip64=True) as dst:
            for key in keys:
                with src.open(key + ".npy") as inp, dst.open(key + ".npy", "w", force_zip64=True) as out:
                    shutil.copyfileobj(inp, out, COPY_CHUNK_BYTES)
            for key, value in extra.items():
                value = np.asarray(value)
                if value.dtype.hasobject:
                    raise ValueError("Object arrays are not permitted")
                with dst.open(key + ".npy", "w", force_zip64=True) as out:
                    np.lib.format.write_array(out, value, allow_pickle=False)
        os.replace(temporary, target)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return target


def link_or_copy(source, target):
    """Create a new regular filename without changing source bytes or permissions."""
    source, target = Path(source), Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError(target)
    try:
        os.link(source, target)
    except OSError as exc:
        if exc.errno not in {errno.EXDEV, errno.EPERM, errno.EOPNOTSUPP, errno.ENOSYS, errno.EMLINK}:
            raise
        shutil.copyfile(source, target)
    return target


def deduplicate_artifact(path, *, minimum_bytes=1024 * 1024):
    """Share identical finished artifacts inside one sealed campaign only.

    This is an optimization: the artifact itself remains self-contained and all
    hashes stay identical. No prior campaign is traversed or modified.
    """
    path = Path(path).resolve()
    if not path.is_file() or path.stat().st_size < minimum_bytes:
        return path
    run = next((parent for parent in path.parents if (parent / "campaign-seal.json").is_file()), None)
    if run is None:
        return path
    digest = sha256(path)
    cache = run / ".artifact-cache" / digest[:2] / digest
    cache.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(path, cache)
    except FileExistsError:
        if sha256(cache) != digest:
            raise ValueError("Shared artifact cache hash mismatch")
        if os.path.samefile(path, cache):
            return path
        temporary = path.with_name("." + path.name + ".link-" + str(os.getpid()))
        try:
            os.link(cache, temporary)
            os.replace(temporary, path)
        finally:
            if temporary.exists():
                temporary.unlink()
    except OSError as exc:
        if exc.errno not in {errno.EXDEV, errno.EPERM, errno.EOPNOTSUPP, errno.ENOSYS, errno.EMLINK}:
            raise
    return path


def _local(manifest, value):
    path = resolve_artifact(value, base=manifest.parent).resolve()
    if not path.is_relative_to(manifest.parent):
        raise ValueError("Artifact path must stay inside its manifest directory")
    if not path.is_file():
        raise ValueError("Required array artifact is missing")
    return path


def array_archive_paths(manifest):
    """Bind the compact sidecar and numeric archive, retaining legacy NPZ support."""
    path = resolve_artifact(manifest).resolve()
    if path.is_dir():
        path /= "manifest.json"
    meta = read_json(path)
    data = _local(path, meta["arrays_file"])
    layout = meta.get("prediction_layout")
    if layout not in (None, SHARED_LAYOUT, BIN_LAYOUT):
        raise ValueError("Unsupported prediction layout")
    binned = is_binned_prediction(meta)
    if layout in {SHARED_LAYOUT, BIN_LAYOUT} and not meta.get("arrays_sha256"):
        raise ValueError("Shared prediction requires a data hash")
    if meta.get("arrays_sha256") and sha256(data) != meta["arrays_sha256"]:
        raise ValueError("Prediction array hash mismatch")
    axes = None
    if layout in {SHARED_LAYOUT, BIN_LAYOUT}:
        if not meta.get("axes_file") or not meta.get("axes_sha256"):
            raise ValueError("Shared prediction requires hash-bound axes")
        axes = _local(path, meta["axes_file"])
        if sha256(axes) != meta["axes_sha256"]:
            raise ValueError("Prediction axes hash mismatch")
        ah = npz_headers(axes, max_member_bytes=MAX_AXIS_BYTES)
        ph = npz_headers(data)
        expected_axes = AXIS_KEYS | BIN_AXIS_KEYS if binned else AXIS_KEYS
        if set(ah) != expected_axes or not set(ph) <= OUTPUT_KEYS:
            raise ValueError("Shared prediction fields differ from fixed contract")
        if not {"relative_cna", "callable_mask"} <= set(ph):
            raise ValueError("Shared prediction missing required output")
        if sum(item["nbytes"] for item in ah.values()) > MAX_AXIS_BYTES:
            raise ValueError("Prediction axes exceed memory budget")
        if binned:
            size = meta.get("genes_per_bin")
            if meta.get("binning_policy") != binning_policy(size):
                raise ValueError("Prediction binning policy differs from host contract")
            with np.load(axes, allow_pickle=False) as contents:
                validate_bin_axes(contents, size)
                shape = (len(contents["spot_ids"]), len(contents["bin_ids"]))
            if any(ph[key]["shape"] != shape for key in ("relative_cna", "callable_mask")):
                raise ValueError("Bin prediction shape differs from host axes")
            if ph["callable_mask"]["dtype"] != np.dtype(bool):
                raise ValueError("Bin prediction callability must be boolean")
            if not np.issubdtype(ph["relative_cna"]["dtype"], np.floating):
                raise ValueError("Bin relative CNA values must have floating-point dtype")
    elif meta.get("axes_file"):
        raise ValueError("Undeclared prediction axes sidecar")
    return meta, data, axes


class _ArrayOverlay(Mapping):
    def __init__(self, data, axes=None):
        self.data, self.axes = data, axes
        self.files = list(data.files) + (list(axes.files) if axes is not None else [])
        if len(self.files) != len(set(self.files)):
            raise ValueError("Duplicate NPZ array members")
    def __getitem__(self, key):
        if self.axes is not None and key in self.axes.files:
            return self.axes[key]
        return self.data[key]
    def __iter__(self):
        return iter(self.files)
    def __len__(self):
        return len(self.files)


@contextmanager
def open_array_manifest(manifest):
    """Lazily access a legacy or shared-axes manifest; callers materialize only needed fields."""
    meta, data_path, axes_path = array_archive_paths(manifest)
    with ExitStack() as stack:
        data = stack.enter_context(np.load(data_path, allow_pickle=False))
        axes = stack.enter_context(np.load(axes_path, allow_pickle=False)) if axes_path else None
        yield meta, _ArrayOverlay(data, axes)
