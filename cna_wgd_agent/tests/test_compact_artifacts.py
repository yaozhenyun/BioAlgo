"""Storage fixtures verify exact scientific arrays, never biological performance."""
import os
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pytest

from bioalgo.artifact_storage import (AXIS_KEYS, SHARED_LAYOUT, copy_npz_members,
    deduplicate_artifact, npz_headers, open_array_manifest)
from bioalgo.autonomous_release import compare_archives
from bioalgo.live import assemble_prediction, export_candidate_inputs
from bioalgo.reference import load_arrays
from bioalgo.simulation import generate_world
from bioalgo.util import read_json, sha256, write_json


def compact_case(tmp_path, **extra):
    world = generate_world(tmp_path / "world", 7, "cna", n_spots=24, n_genes=30)
    _, obs = load_arrays(world["observation_manifest"])
    raw = tmp_path / "raw.npz"
    signal = np.arange(obs["counts"].size, dtype=np.float64).reshape(obs["counts"].shape) / 11
    np.savez_compressed(raw, relative_cna=signal, callable_mask=np.ones(signal.shape, bool), **extra)
    digest = sha256(raw)
    pred = assemble_prediction(world["observation_manifest"], raw, tmp_path / "prediction", "fixture",
                               origin="orchestration_fixture")
    assert sha256(raw) == digest
    return world, obs, raw, pred, signal


def test_compact_archive_reuses_raw_bytes_and_roundtrips_all_axes(tmp_path):
    world, obs, raw, pred, signal = compact_case(tmp_path)
    meta, values = load_arrays(pred)
    assert meta["prediction_layout"] == SHARED_LAYOUT
    payload = Path(pred).parent / meta["arrays_file"]
    assert os.path.samefile(payload, raw)
    np.testing.assert_array_equal(values["relative_cna"], signal)
    assert values["relative_cna"].dtype == signal.dtype
    for key in AXIS_KEYS:
        np.testing.assert_array_equal(values[key], obs[key])
    assert (Path(pred).parent / meta["axes_file"]).stat().st_size < 10_000
    assert set(np.load(payload, allow_pickle=False).files) == {"relative_cna", "callable_mask"}


def test_legacy_and_compact_prediction_replay_are_identical(tmp_path):
    _, _, _, pred, _ = compact_case(tmp_path)
    meta, values = load_arrays(pred)
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    np.savez_compressed(legacy / "predictions.npz", **values)
    old_meta = {key: value for key, value in meta.items()
                if key not in {"prediction_layout", "axes_file", "axes_sha256", "arrays_sha256"}}
    old = write_json(legacy / "manifest.json", old_meta)
    assert set(compare_archives(old, pred)) == set(values)
    compare_archives(pred, old)


@pytest.mark.parametrize("defect", ["missing_axes", "changed_axes", "changed_payload", "missing_payload",
                                   "escape_axes", "absent_hash"])
def test_compact_artifact_tampering_is_rejected(tmp_path, defect):
    _, _, raw, pred, _ = compact_case(tmp_path)
    meta = read_json(pred)
    axes = Path(pred).parent / meta["axes_file"]
    if defect == "missing_axes":
        axes.unlink()
    elif defect == "changed_axes":
        with axes.open("ab") as stream:
            stream.write(b"tampered")
    elif defect == "changed_payload":
        with raw.open("ab") as stream:
            stream.write(b"tampered")
    elif defect == "missing_payload":
        (Path(pred).parent / meta["arrays_file"]).unlink()
    elif defect == "escape_axes":
        moved = tmp_path / "outside.npz"
        shutil.copyfile(axes, moved)
        meta["axes_file"] = str(moved)
        write_json(pred, meta)
    else:
        meta.pop("axes_sha256")
        write_json(pred, meta)
    with pytest.raises(ValueError, match="missing|hash|inside|requires"):
        load_arrays(pred)


def test_unrecognized_raw_fields_remain_in_raw_but_are_not_canonical(tmp_path):
    _, _, raw, pred, _ = compact_case(tmp_path, unused=np.arange(3))
    with np.load(raw) as data:
        assert "unused" in data.files
    _, values = load_arrays(pred)
    assert "unused" not in values
    assert not os.path.samefile(raw, Path(pred).parent / "predictions.npz")


def test_export_streams_counts_without_materializing_them(tmp_path, monkeypatch):
    world = generate_world(tmp_path / "world", 3, "cna", n_spots=24, n_genes=30)
    original = np.lib.npyio.NpzFile.__getitem__
    def guarded(self, key):
        if key in ("counts", "count_mask"):
            pytest.fail("input export must stream large arrays")
        return original(self, key)
    monkeypatch.setattr(np.lib.npyio.NpzFile, "__getitem__", guarded)
    exported = export_candidate_inputs(world["observation_manifest"], tmp_path / "workspace")
    monkeypatch.setattr(np.lib.npyio.NpzFile, "__getitem__", original)
    compare_archives(world["observation_manifest"], exported,
                     {"counts", "count_mask", *AXIS_KEYS, "reference_mask"})


def test_stream_copy_preserves_fortran_dtype_nan_and_has_bounded_member_reads(tmp_path):
    values = np.asfortranarray(np.arange(120, dtype=np.float32).reshape(10, 12))
    values[2, 5] = np.nan
    source, target = tmp_path / "source.npz", tmp_path / "target.npz"
    np.savez_compressed(source, relative_cna=values)
    copy_npz_members(source, target, ["relative_cna"], extra={"callable_mask": np.isfinite(values)})
    with np.load(target) as saved:
        np.testing.assert_array_equal(saved["relative_cna"], values)
        assert saved["relative_cna"].dtype == values.dtype
        assert saved["relative_cna"].flags.f_contiguous


def test_duplicate_and_object_archive_members_are_rejected(tmp_path):
    bad = tmp_path / "object.npz"
    np.savez(bad, bad=np.array([{}], dtype=object))
    with pytest.raises(ValueError, match="Object"):
        npz_headers(bad)
    good = tmp_path / "good.npz"
    np.savez(good, x=np.arange(2))
    with zipfile.ZipFile(good) as source:
        member = source.read("x.npy")
    duplicate = tmp_path / "duplicate.npz"
    with zipfile.ZipFile(duplicate, "w") as dest:
        dest.writestr("x.npy", member)
        with pytest.warns(UserWarning):
            dest.writestr("x.npy", member)
    with pytest.raises(ValueError, match="Duplicate"):
        npz_headers(duplicate)


def test_identical_artifacts_deduplicate_only_within_sealed_run(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    write_json(run / "campaign-seal.json", {"fixture": True})
    a, b = run / "a.npz", run / "b.npz"
    a.write_bytes(b"exact immutable bytes")
    b.write_bytes(a.read_bytes())
    deduplicate_artifact(a, minimum_bytes=0)
    deduplicate_artifact(b, minimum_bytes=0)
    assert os.path.samefile(a, b)
    digest = sha256(b)
    a.unlink()
    assert sha256(b) == digest  # Hard links do not depend on other names staying alive.


def test_compact_figure_selection_is_bounded_and_score_independent():
    from bioalgo.round_visualization import _detail_case_indices
    rows = [("simulation", {"id": str(i), "family": f, "scenario": s, "seed": i})
            for f in ("nb", "resample") for s in ("cna", "negative", "wgd") for i in range(3)]
    rows += [("real", {"id": "patient-" + str(i)}) for i in range(10)]
    first = _detail_case_indices(rows, 12)
    assert len(first) == 12 and sum(rows[i][0] == "real" for i in first) == 6
    assert {rows[i][1]["family"] for i in first if rows[i][0] == "simulation"} == {"nb", "resample"}
    for _, row in rows:
        row.update(candidate={"PCC": -1}, failure="irrelevant to figure identity selection")
    assert first == _detail_case_indices(rows, 12)
    assert len(_detail_case_indices(rows, None)) == len(rows)


def test_dense_conversion_streams_roundtrip_counts_and_missing_mask(tmp_path, monkeypatch):
    from scipy import sparse
    from bioalgo.autonomous_inputs import _stream_dense_archive, _verify_dense_archive
    counts = np.arange(91, dtype=np.int32).reshape(7, 13)
    mask = counts % 3 != 0
    class Reader:
        shape = counts.shape
        def blocks(self, block_rows):
            for start in range(0, self.shape[0], block_rows):
                stop = min(self.shape[0], start + block_rows)
                yield start, stop, sparse.csr_matrix(counts[start:stop])
        def read_mask(self, start, stop):
            return mask[start:stop]
    reader = Reader()
    axes = {"spot_ids": np.array(["s" + str(i) for i in range(7)])}
    path = tmp_path / "dense.npz"
    assert _stream_dense_archive(reader, path, axes, block_rows=2) == int(counts.sum())
    original = np.lib.npyio.NpzFile.__getitem__
    def guarded(self, key):
        if key in ("counts", "count_mask"):
            pytest.fail("verification must stream both large arrays")
        return original(self, key)
    monkeypatch.setattr(np.lib.npyio.NpzFile, "__getitem__", guarded)
    _verify_dense_archive(reader, path, axes, block_rows=3)
    monkeypatch.setattr(np.lib.npyio.NpzFile, "__getitem__", original)
    with np.load(path) as actual:
        np.testing.assert_array_equal(actual["counts"], counts)
        np.testing.assert_array_equal(actual["count_mask"], mask)
        assert actual["counts"].dtype == np.dtype("int64")
