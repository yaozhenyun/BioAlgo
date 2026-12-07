"""Validate emitted metadata schemas; numerical array checks remain in the evaluator."""
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from pydantic import ValidationError
from scipy import io, sparse

from bioalgo.contracts import ObservationManifest, PredictionBundle
from bioalgo.datasets import prepare_dataset
from bioalgo.evaluators import validate_bundle
from bioalgo.live import assemble_prediction
from bioalgo.reference import run_reference
from bioalgo.simulation import generate_world


def load_model(model, path):
    return model.model_validate_json(Path(path).read_text(encoding="utf-8"))


def test_actual_simulator_reference_and_api_assembler_manifest_schemas(tmp_path):
    world = generate_world(tmp_path / "world", 53, "cna", n_spots=24, n_genes=30)
    observation = load_model(ObservationManifest, world["observation_manifest"])
    assert observation.arrays_file == "observations.npz"
    assert observation.genome_build == "synthetic-v1"
    assert observation.morphology_kind == "synthetic_features"
    assert observation.morphology_transform == np.eye(3).tolist()
    prediction_path = run_reference(world["observation_manifest"], tmp_path / "reference", method="rna")
    prediction = load_model(PredictionBundle, prediction_path)
    assert prediction.origin == "build_time_reference"
    assert prediction.signal_units == "log2_relative_expression"
    assert prediction.wgd_status == "unsupported"
    # Exercise live's emitted metadata only. These source predictions are an explicit
    # build-time test fixture, not a model-generated implementation or live validation.
    assembled_path = assemble_prediction(world["observation_manifest"], Path(prediction_path).parent / "predictions.npz",
                                         tmp_path / "assembled_fixture", "fixture-only-candidate")
    assembled = load_model(PredictionBundle, assembled_path)
    assert assembled.arrays_file == "predictions.npz"
    assert assembled.information_tier == "rna_supplied_reference"
    assert "genomic_build" not in assembled.model_dump()
    validate_bundle(world["observation_manifest"], prediction_path, world["truth_manifest"])
    validate_bundle(world["observation_manifest"], assembled_path, world["truth_manifest"])


def test_prediction_assembly_does_not_claim_absent_references(tmp_path):
    world = generate_world(tmp_path / 'world', 71, 'cna', n_spots=24, n_genes=30)
    path = Path(world['observation_manifest'])
    meta = json.loads(path.read_text())
    arrays_path = path.parent / meta['arrays_file']
    with np.load(arrays_path, allow_pickle=False) as src:
        arrays = {key: src[key] for key in src.files}
    arrays['reference_mask'][:] = False
    np.savez_compressed(arrays_path, **arrays)
    prediction = run_reference(path, tmp_path / 'reference', method='rna')
    assembled = assemble_prediction(path, Path(prediction).parent / 'predictions.npz', tmp_path / 'assembled', 'fixture')
    assert load_model(PredictionBundle, assembled).information_tier == 'rna_reference_free'
    frozen = assemble_prediction(path, Path(prediction).parent / 'predictions.npz', tmp_path / 'frozen', 'frozen', origin='build_time_reference')
    assert load_model(PredictionBundle, frozen).origin == 'build_time_reference'


def test_real_adapter_emitted_metadata_with_explicit_small_io_fixture(tmp_path):
    """Synthetic local files test real-adapter IO; they are not real biological data."""
    directory = tmp_path / "data" / "contract_io_fixture"
    directory.mkdir(parents=True)
    counts = np.random.default_rng(17).poisson(20, (12, 8))
    io.mmwrite(directory / "matrix.mtx", sparse.coo_matrix(counts))
    (directory / "features.tsv").write_text("".join(f"g{i}\tG{i}\tGene Expression\n" for i in range(12)))
    (directory / "barcodes.tsv").write_text("".join(f"s{i}\n" for i in range(8)))
    (directory / "annotation.tsv").write_text("gene_id\tchromosome\tstart\tend\n" + "".join(f"g{i}\t1\t{i*100}\t{i*100+80}\n" for i in range(12)))
    (directory / "tissue_positions_list.csv").write_text("".join(f"s{i},1,0,0,{4+i*3},{4+i*3}\n" for i in range(8)))
    (directory / "scalefactors_json.json").write_text('{"tissue_hires_scalef":0.5}')
    Image.new("RGB", (32, 32), "pink").save(directory / "tissue_hires_image.png")
    files = [{"path": file.name} for file in directory.iterdir() if file.is_file()]
    (directory / "acquisition.json").write_text(json.dumps({"status": "completed", "files": files, "label": "explicit IO fixture"}))
    prepared = prepare_dataset(tmp_path, "contract_io_fixture", max_spots=8, max_genes=12)
    assert prepared["status"] == "completed", prepared
    observation = load_model(ObservationManifest, prepared["observation_manifest"])
    assert observation.origin == "real"  # Real-adapter schema, not a data-authenticity claim.
    assert observation.source_count_shape == [8, 12]
    assert observation.coordinate_units == "full_resolution_image_pixel"
    assert observation.coordinate_to_hires_scale == 0.5
    assert observation.image_path and observation.morphology_kind == "actual_he"
    prediction_path = run_reference(prepared["observation_manifest"], tmp_path / "reference_io", method="morphology")
    prediction = load_model(PredictionBundle, prediction_path)
    assert prediction.morphology_kind == "actual_he"
    validate_bundle(prepared["observation_manifest"], prediction_path)


def test_observation_contract_retains_units_and_rejects_private_metadata():
    common = {"id": "obs", "origin": "engineering_fixture", "arrays_file": "observations.npz", "genome_build": "fixture",
              "coordinate_units": "micrometre", "morphology_kind": "absent", "information_tier": "reference_free"}
    assert ObservationManifest(**common).missing_resources == []
    with pytest.raises(ValidationError, match="Extra inputs"):
        ObservationManifest(**common, truth_manifest="private/manifest.json")
    with pytest.raises(ValidationError, match="0-based-half-open"):
        ObservationManifest(**common, interval_convention="1-based-inclusive")
    with pytest.raises(ValidationError, match="finite 3x3"):
        ObservationManifest(**common, morphology_transform=[[1, 0], [0, 1]])
    with pytest.raises(ValidationError, match="image artifact"):
        ObservationManifest(**{**common, "morphology_kind": "actual_he"})


def test_optional_outputs_have_explicit_scale_unit_and_inline_id_checks():
    common = {"id": "prediction", "observation_id": "obs", "arrays_file": "predictions.npz", "genome_build": "fixture",
              "origin": "orchestration_fixture", "information_tier": "rna_reference_free"}
    parsed = PredictionBundle(**common, signal_units="log2_relative_expression", unsupported_fields=["wgd", "allele_copy"])
    assert parsed.wgd_score is None and parsed.allele_copy is None
    with pytest.raises(ValidationError, match="scale"):
        PredictionBundle(**common, signal_units="measured_integer_copy_number")
    with pytest.raises(ValidationError, match="unit"):
        PredictionBundle(**common, wgd_score="wgd.npz")
    with pytest.raises(ValidationError, match="Mixture scale"):
        PredictionBundle(**common, mixtures="weights.npz")
    with pytest.raises(ValidationError, match="sample/section"):
        PredictionBundle(**common, spot_ids=["s1", "s2"], section_ids=["section"])


def test_shared_prediction_contract_requires_hash_bound_sidecar():
    common = {"id": "prediction", "observation_id": "obs", "arrays_file": "predictions.npz",
              "genome_build": "fixture", "origin": "orchestration_fixture",
              "information_tier": "rna_reference_free"}
    shared = {"prediction_layout": "npz_shared_axes_v1", "arrays_sha256": "a" * 64,
              "axes_file": "axes.npz", "axes_sha256": "b" * 64,
              "storage_note": "Shared immutable axis file"}
    assert PredictionBundle(**common, **shared).axes_file == "axes.npz"
    for missing in ("arrays_sha256", "axes_file", "axes_sha256"):
        with pytest.raises(ValidationError, match="hash-bound"):
            PredictionBundle(**common, **{k: v for k, v in shared.items() if k != missing})
    with pytest.raises(ValidationError, match="explicit shared layout"):
        PredictionBundle(**common, axes_file="axes.npz", axes_sha256="b" * 64)
    with pytest.raises(ValidationError):
        PredictionBundle(**common, **{**shared, "axes_sha256": "invalid"})
    with pytest.raises(ValidationError):
        PredictionBundle(**common, **{**shared, "prediction_layout": "unknown"})
