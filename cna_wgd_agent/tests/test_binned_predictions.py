"""Engineering resolution and storage fixtures; no scientific accuracy claims."""
from pathlib import Path
import json
import numpy as np
import pytest

from bioalgo.binning import (BIN_LAYOUT, BIN_AXIS_KEYS, build_gene_bins, validate_bin_axes,
    binning_policy, project_gene_block, bounded_gene_prediction_view)
from bioalgo.artifact_storage import array_archive_paths, open_array_manifest
from bioalgo.contracts import PredictionBundle
from bioalgo.live import export_candidate_inputs, assemble_prediction
from bioalgo.real_execution import validate_candidates
from bioalgo.simulation import generate_world
from bioalgo.util import sha256


def axes_fixture():
    return {"gene_ids": np.asarray(["z", "b", "c", "a", "y", "x", "w"]),
            "chromosomes": np.asarray(["10", "2", "1", "1", "1", "1", "1"]),
            "starts": np.asarray([0, 0, 5, 5, 10, 12, 14]),
            "ends": np.asarray([2, 2, 9, 9, 13, 14, 16])}


def test_fixed_bins_preserve_chromosome_boundaries_tails_and_genes():
    axes = axes_fixture()
    bins = build_gene_bins(axes, 2)
    assert bins["bin_chromosomes"].tolist() == ["1", "1", "1", "2", "10"]
    assert bins["bin_gene_counts"].tolist() == [2, 2, 1, 1, 1]
    assert bins["gene_to_bin"].tolist() == [4, 3, 0, 0, 1, 1, 2]
    assert bins["bin_gene_counts"].sum() == len(axes["gene_ids"])
    assert np.array_equal(validate_bin_axes(dict(axes, **bins), 2), bins["gene_to_bin"])


def test_bins_are_equivariant_to_gene_permutation_with_complete_interval_ties():
    axes = axes_fixture()
    original = build_gene_bins(axes, 1)
    order = np.asarray([6, 3, 1, 5, 0, 2, 4])
    changed = build_gene_bins({key: values[order] for key, values in axes.items()}, 1)
    assert np.array_equal(changed["gene_to_bin"][np.argsort(order)], original["gene_to_bin"])
    for key in BIN_AXIS_KEYS - {"gene_to_bin"}:
        assert np.array_equal(changed[key], original[key])


def test_chromosome_order_uses_natural_numeric_components():
    axes = {"gene_ids": np.asarray(["g1", "g2", "g3", "g4"]),
            "chromosomes": np.asarray(["GL10", "GL2", "chrX", "chr2"]),
            "starts": np.zeros(4, int), "ends": np.ones(4, int)}
    assert build_gene_bins(axes)["bin_chromosomes"].tolist() == ["chr2", "chrX", "GL2", "GL10"]


@pytest.mark.parametrize("size", [0, -1, True, 2.5, "25", None])
def test_bin_size_requires_a_positive_integer(size):
    with pytest.raises(ValueError, match="positive integer"):
        build_gene_bins(axes_fixture(), size)


def test_bin_mapping_tamper_and_missing_gene_ids_rejected():
    axes = axes_fixture()
    bins = build_gene_bins(axes, 2)
    bins["gene_to_bin"][0] = 0
    with pytest.raises(ValueError, match="host genomic policy"):
        validate_bin_axes(dict(axes, **bins), 2)
    axes["gene_ids"][0] = axes["gene_ids"][1]
    with pytest.raises(ValueError, match="unique"):
        build_gene_bins(axes, 2)


def binned_fixture(tmp_path, genes_per_bin=3):
    world = generate_world(tmp_path / "world", 123, "cna", n_spots=24, n_genes=30)
    source = Path(world["observation_manifest"])
    exported = export_candidate_inputs(source, tmp_path / "workspace",
                                       output_resolution="bin", genes_per_bin=genes_per_bin)
    with np.load(exported, allow_pickle=False) as data:
        n, g = data["counts"].shape
        b = len(data["bin_ids"])
        shape = (n, b)
    raw = tmp_path / "raw.npz"
    np.savez_compressed(raw, relative_cna=np.arange(n * b, dtype=np.float32).reshape(shape),
                        callable_mask=np.ones(shape, bool))
    return world, source, exported, raw, n, g, b


def test_compact_prediction_roundtrip_retains_raw_bytes_and_host_axes(tmp_path):
    _, source, exported, raw, n, g, b = binned_fixture(tmp_path)
    digest = sha256(raw)
    manifest = assemble_prediction(source, raw, tmp_path / "prediction", "fixture",
                                   output_resolution="bin", genes_per_bin=3)
    meta, data_file, axes_file = array_archive_paths(manifest)
    assert b < g and meta["prediction_layout"] == BIN_LAYOUT
    assert sha256(data_file) == digest
    assert meta["binning_policy"] == binning_policy(3)
    PredictionBundle.model_validate(meta)
    with np.load(data_file, allow_pickle=False) as raw_values:
        assert set(raw_values.files) == {"relative_cna", "callable_mask"}
        assert raw_values["relative_cna"].shape == (n, b)
        assert raw_values["relative_cna"].nbytes == n * b * 4
    with np.load(exported, allow_pickle=False) as inp, open_array_manifest(manifest) as (_, result):
        assert np.array_equal(result["gene_to_bin"], inp["gene_to_bin"])
        assert np.array_equal(result["gene_ids"], inp["gene_ids"])
        assert result["callable_mask"].shape == (n, b)
    assert axes_file.is_file()


def test_bin_contract_rejects_gene_sized_output_and_candidate_owned_bin_axes(tmp_path):
    _, source, _, raw, n, g, b = binned_fixture(tmp_path)
    np.savez_compressed(raw, relative_cna=np.zeros((n, g), np.float32), callable_mask=np.ones((n, g), bool))
    with pytest.raises(ValueError, match="shape mismatch"):
        assemble_prediction(source, raw, tmp_path / "bad_shape", "fixture", output_resolution="bin", genes_per_bin=3)
    np.savez_compressed(raw, relative_cna=np.zeros((n, b), np.float32), callable_mask=np.ones((n, b), bool),
                        gene_to_bin=np.zeros(g, int))
    with pytest.raises(ValueError, match="host-owned"):
        assemble_prediction(source, raw, tmp_path / "bad_axes", "fixture", output_resolution="bin", genes_per_bin=3)


def test_bounded_projection_removes_missing_calls_without_full_matrix(tmp_path):
    _, source, exported, raw, n, g, b = binned_fixture(tmp_path)
    manifest = assemble_prediction(source, raw, tmp_path / "prediction", "fixture",
                                   output_resolution="bin", genes_per_bin=3)
    with open_array_manifest(manifest) as (meta, pred):
        mask = np.asarray([[True, False, True], [False, True, True]])
        values, calls = project_gene_block(meta, pred, np.asarray([1, 4]), np.asarray([0, 1, 2]), count_mask=mask)
        assert values.shape == calls.shape == (2, 3)
        assert np.array_equal(calls, mask)
        with pytest.raises(ValueError, match="bounded entry budget"):
            project_gene_block(meta, pred, np.arange(n), np.arange(g), max_entries=1)
        with np.load(exported, allow_pickle=False) as obs:
            view = bounded_gene_prediction_view(meta, pred, dict(obs))
            assert view["relative_cna"].shape == (n, g)
            assert np.array_equal(view["callable_mask"], obs["count_mask"])


def test_legacy_gene_assembly_remains_readable(tmp_path):
    world = generate_world(tmp_path / "world", 13, "cna", n_spots=24, n_genes=30)
    source = Path(world["observation_manifest"])
    raw = tmp_path / "raw.npz"
    np.savez_compressed(raw, relative_cna=np.zeros((24, 30), np.float32), callable_mask=np.ones((24, 30), bool))
    manifest = assemble_prediction(source, raw, tmp_path / "prediction", "legacy")
    with open_array_manifest(manifest) as (meta, pred):
        assert meta["prediction_layout"] == "npz_shared_axes_v1"
        assert not (set(pred) & BIN_AXIS_KEYS)
        assert pred["relative_cna"].shape == (24, 30)


def test_candidate_metadata_retains_output_resolution_and_rejects_csr_bins(tmp_path):
    code = tmp_path / "candidate.py"
    code.write_text("pass" + chr(10))
    candidate = {"id": "fixture", "code_artifact": str(code), "code_sha256": sha256(code),
                 "origin": "build_time_reference", "io_contract": "npz_multimodal_v2",
                 "output_resolution": "bin", "genes_per_bin": 25}
    checked = validate_candidates(tmp_path, [candidate])[0]
    assert checked["output_resolution"] == "bin" and checked["genes_per_bin"] == 25
    candidate["io_contract"] = "bioalgo_csr_v1"
    with pytest.raises(ValueError, match="NPZ"):
        validate_candidates(tmp_path, [candidate])


@pytest.mark.parametrize("route", ["live", "autonomous"])
def test_prospective_routes_reject_csr_before_any_run_or_model(tmp_path, monkeypatch, route):
    from bioalgo import live, autonomous
    def no_model(*args, **kwargs):
        pytest.fail("Model construction must not be reached for unsupported bin transport")
    monkeypatch.setattr(live, "Provider", no_model)
    function = live.run_live if route == "live" else autonomous.run_autonomous
    with pytest.raises(ValueError, match="NPZ"):
        function(tmp_path, {"candidate_io_contract": "bioalgo_csr_v1"}, "rejected-bin-transport")
    assert not (tmp_path / "runs").exists()


def test_machine_contract_defaults_to_bins_and_keeps_scoring_threshold():
    from bioalgo.autonomous_context import machine_contract
    contract = machine_contract({}, {"timeout_seconds": 60})
    assert contract["output_resolution"] == "bin" and contract["genes_per_bin"] == 25
    assert "(spots, bins)" in contract["outputs"] and "gene_to_bin" in contract["inputs"]["bins"]
    assert contract["scoring"]["simulation_cna_threshold"] == .25
    assert machine_contract({"genes_per_bin": 50}, {"timeout_seconds": 60})["genes_per_bin"] == 50
    with pytest.raises(ValueError, match="require bin"):
        machine_contract({"output_resolution": "gene"}, {"timeout_seconds": 60})


def test_bin_profile_coverage_preserves_frozen_gene_denominator_and_hash(tmp_path):
    import pandas as pd
    from bioalgo.autonomous import real_domain_evidence
    from bioalgo.util import write_json
    baseline, shared = tmp_path / "base", tmp_path / "joint"
    baseline.mkdir(); shared.mkdir()
    interval = pd.DataFrame({"Chromosome": ["1"], "Start": [0], "End": [100]})
    interval.to_csv(baseline / "aligned_cn.tsv", sep="\t", index=False)
    interval.to_csv(shared / "aligned_cn.tsv", sep="\t", index=False)
    profiles = {}
    for name in ("baseline", "candidate"):
        folder = tmp_path / name
        folder.mkdir()
        path = write_json(folder / "profile.json", {})
        profiles[name] = {"_profile_manifest": str(path), "profile": "profile.tsv", "spots_eligible": 100}
        if name == "baseline":
            pd.DataFrame({"ID": ["g0", "g1"], "N_Called": [100, 100]}).to_csv(folder / "profile.tsv", sep="\t", index=False)
        else:
            pd.DataFrame({"ID": ["bin-000000"], "N_Called": [100]}).to_csv(folder / "profile.tsv", sep="\t", index=False)
            coverage = folder / "gene_coverage.tsv"
            pd.DataFrame({"ID": ["g0", "g1"], "N_Called": [100, 50],
                          "N_Eligible": [100, 100], "BinID": ["bin-000000"] * 2}).to_csv(coverage, sep="\t", index=False)
            profiles[name].update(output_resolution="bin", gene_coverage_file=coverage.name, gene_coverage_sha256=sha256(coverage))
    write_json(shared / "result.json", {"profiles": profiles})
    evidence = real_domain_evidence(baseline, shared, "baseline", "candidate")
    assert evidence["candidate_covers_baseline_domain"]
    assert evidence["candidate_profile_call_coverage"] == .75
    coverage.write_text(coverage.read_text().replace("50", "100"))
    with pytest.raises(ValueError, match="provenance"):
        real_domain_evidence(baseline, shared, "baseline", "candidate")


def test_compact_reporting_labels_and_renders_bin_axes_without_gene_expansion(tmp_path, monkeypatch):
    from matplotlib.axes import Axes
    from bioalgo.reporting import make_figures
    from bioalgo.util import write_json
    from PIL import Image
    world, source, _, raw, _, _, _ = binned_fixture(tmp_path)
    manifest = assemble_prediction(source, raw, tmp_path / "prediction", "fixture",
                                   output_resolution="bin", genes_per_bin=3)
    world["id"] = "fixture"
    write_json(tmp_path / "worlds.json", {"worlds": [world]})
    labels = []
    original = Axes.set_xlabel
    def remember(self, label, *args, **kwargs):
        labels.append(label)
        return original(self, label, *args, **kwargs)
    monkeypatch.setattr(Axes, "set_xlabel", remember)
    figures = make_figures(tmp_path, [{"dataset_id": "fixture", "candidate_id": "fixture",
                           "configuration": {"scenario": "wgd"}, "prediction_artifact": manifest}])
    assert "Genomic bin order (target 3 genes/bin)" in labels
    assert "Genomic gene order" not in labels
    for figure in figures:
        with Image.open(figure["path"]) as image:
            image.verify()

    
def test_dual_lane_split_preserves_explicit_resolution_and_bin_size():
    from bioalgo.dual_campaign import lane_configurations
    config = {"qualification_seeds": {"parent": 11, "denovo": 13},
              "execution_parallelism": {"max_workers": 4, "cpu_budget": 8, "memory_budget_gib": 32},
              "output_resolution": "bin", "genes_per_bin": 50, "seed_candidate": {"id": "legacy"}}
    lanes = lane_configurations(config)
    assert set(lanes) == {"parent", "denovo"}
    for lane in lanes.values():
        assert lane["output_resolution"] == "bin" and lane["genes_per_bin"] == 50
    assert "seed_candidate" in lanes["parent"] and "seed_candidate" not in lanes["denovo"]
