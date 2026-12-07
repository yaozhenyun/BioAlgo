"""Frozen evaluator entry point independent of model provider and worker SDK."""
from __future__ import annotations
import numpy as np
from ..reference import load_arrays
from . import e1, e2, e3, e4, e5
from .common import unsupported
from .e5 import evaluate_wgd_cohort
from ..binning import is_binned_prediction, validate_bin_axes, bounded_gene_prediction_view

EVALUATOR_VERSION = "0.1.0"


def _shared_reference_input(observation_manifest, om, obs, pm):
    """Validate shared references against the exact candidate input view.

    CNA scoring continues to use the original observation and its fixed domain.
    Only a hash-bound, byte-identical view with reference flags withheld may
    supply a different reference mask to the output-contract validator.
    """
    if pm.get("information_tier") != "rna_reference_free":
        return obs
    from pathlib import Path
    from ..util import read_json, sha256
    from ..copykat_capabilities import _checked_npz_path, _equal_npz_members
    source = Path(observation_manifest).resolve()
    declared = pm.get("observation_manifest")
    if not declared:
        raise ValueError("Reference-free output needs its bound input observation")
    view = Path(declared).resolve()
    view_hash = sha256(view)
    if pm.get("observation_manifest_sha256") != view_hash:
        raise ValueError("Reference-free prediction input binding changed")
    if view == source:
        return obs
    vm = read_json(view)
    receipt = read_json(view.parent / "capability-view.json")
    binding = vm.get("source_files", {}).get("capability_source", {})
    source_hash = sha256(source)
    if (vm.get("id") != om.get("id") or vm.get("genome_build") != om.get("genome_build")
            or vm.get("information_tier") != "rna_reference_free"
            or vm.get("reference_ids") != []
            or receipt.get("reference_mode") != "inferred"
            or receipt.get("with_image") is not False
            or receipt.get("truth_used") is not False
            or receipt.get("manifest_sha256") != view_hash
            or receipt.get("source_observation_sha256") != source_hash
            or Path(receipt.get("source_observation", "")).resolve() != source
            or binding.get("sha256") != source_hash
            or Path(binding.get("name", "")).resolve() != source):
        raise ValueError("Unverified reference-free input lineage")
    original_arrays = _checked_npz_path(source)
    input_arrays = _checked_npz_path(view)
    if (receipt.get("source_arrays_sha256") != sha256(original_arrays)
            or receipt.get("arrays_sha256") != sha256(input_arrays)):
        raise ValueError("Reference-free input array binding changed")
    _equal_npz_members(original_arrays, input_arrays, ignored=("reference_mask",))
    with np.load(input_arrays, allow_pickle=False) as arrays:
        refs = arrays["reference_mask"]
        if refs.dtype != np.dtype(bool) or refs.shape != obs["reference_mask"].shape or refs.any():
            raise ValueError("Reference-free input must withhold every reference flag")
        return {"spot_ids": obs["spot_ids"], "reference_mask": refs.copy()}


def validate_bundle(observation_manifest, prediction_manifest, truth_manifest=None):
    om, obs = load_arrays(observation_manifest)
    pm, pred = load_arrays(prediction_manifest)
    if pm.get("observation_id") != om.get("id"):
        raise ValueError("Prediction observation ID mismatch")
    if pm.get("genome_build") != om.get("genome_build"):
        raise ValueError("Prediction genomic build mismatch")
    if pm.get("signal_units") != "log2_relative_expression":
        raise ValueError("Unsupported or undeclared signal units")
    if pm.get("interval_convention") != "0-based-half-open":
        raise ValueError("Unsupported genomic interval convention")
    n, g = obs["counts"].shape
    if not np.all(np.isfinite(obs["counts"])) or np.any(obs["counts"] < 0) or not np.all(obs["counts"] == np.floor(obs["counts"])):
        raise ValueError("Observed counts must be finite nonnegative integers")
    for key in ("spot_ids", "section_ids", "reference_mask"):
        if key in obs and obs[key].shape != (n,):
            raise ValueError(f"Invalid observation {key} shape")
    for key in ("gene_ids", "chromosomes", "starts", "ends"):
        if obs[key].shape != (g,):
            raise ValueError(f"Invalid observation {key} shape")
    if obs.get("count_mask", np.empty((n, g))).shape != (n, g):
        raise ValueError("Invalid count observation mask")
    if "count_mask" in obs and obs["count_mask"].dtype != bool:
        raise ValueError("Count observation mask must be boolean")
    for key in ("spot_ids", "gene_ids"):
        if len(np.unique(obs[key])) != len(obs[key]) or len(np.unique(pred[key])) != len(pred[key]):
            raise ValueError(f"Duplicate {key}")
    for key in ("spot_ids", "section_ids", "gene_ids", "chromosomes", "starts", "ends"):
        if key not in pred or not np.array_equal(obs[key], pred[key]):
            raise ValueError(f"Prediction {key} must exactly align; explicit reindexing required")
    if np.any(obs["starts"] < 0) or np.any(obs["ends"] <= obs["starts"]):
        raise ValueError("Invalid genomic intervals")
    for chrom in np.unique(obs["chromosomes"]):
        ix = np.flatnonzero(obs["chromosomes"] == chrom)
        if np.any(np.diff(obs["starts"][ix]) < 0):
            raise ValueError("Genomic intervals must be ordered within chromosome")
    binned = is_binned_prediction(pm)
    if binned:
        validate_bin_axes(pred, pm.get("genes_per_bin", 25))
    output_width = len(pred["bin_ids"]) if binned else g
    for key in ("relative_cna", "callable_mask"):
        if pred[key].shape != (n, output_width):
            raise ValueError(f"Invalid {key} shape")
    if pred["callable_mask"].dtype != bool:
        raise ValueError("Callability must be boolean")
    if np.any(~np.isfinite(pred["relative_cna"][pred["callable_mask"]])):
        raise ValueError("Called predictions must be finite")
    if binned:
        mapping = pred["gene_to_bin"]
        block_rows = max(1, min(128, 4_000_000 // max(1, g)))
        for start in range(0, n, block_rows):
            stop = min(start + block_rows, n)
            observed = (obs["count_mask"][start:stop] if "count_mask" in obs
                        else np.ones((stop - start, g), bool))
            positive_depth = ((obs["counts"][start:stop] > 0) & observed).any(axis=1)
            assayed_bins = np.zeros((stop - start, output_width), bool)
            np.logical_or.at(assayed_bins.T, mapping, observed.T)
            invalid = ~assayed_bins | ~positive_depth[:, None]
            if np.any(pred["callable_mask"][start:stop] & invalid):
                raise ValueError("Bin calls require an assayed member and positive observed spot depth")
    for key in ("tumor_score", "clone_labels"):
        if key in pred and pred[key].shape != (n,):
            raise ValueError(f"Invalid {key} shape")
    if "tumor_score" in pred and np.any((pred["tumor_score"][np.isfinite(pred["tumor_score"])] < 0) | (pred["tumor_score"][np.isfinite(pred["tumor_score"])] > 1)):
        raise ValueError("Tumor probabilities outside [0,1]")
    if "clone_profiles" in pred:
        if "clone_ids" not in pred or "clone_labels" not in pred:
            raise ValueError("Clone profiles require clone IDs and spot assignments")
        if pred["clone_profiles"].shape != (len(pred["clone_ids"]), output_width) or not np.all(np.isfinite(pred["clone_profiles"])):
            raise ValueError("Invalid clone profiles")
        if not set(pred["clone_labels"].tolist()) <= set(pred["clone_ids"].tolist()) | {-1}:
            raise ValueError("Clone label does not map to profile ID")
    if "wgd_clone_ids" in pred:
        from ..wgd_task import validate_arrays
        validate_arrays(_shared_reference_input(observation_manifest, om, obs, pm), pred, pm)
    tm, truth = None, None
    if truth_manifest is not None:
        tm, truth = load_arrays(truth_manifest)
        if tm.get("observation_id") != om.get("id") or tm.get("genome_build") != om.get("genome_build"):
            raise ValueError("Truth observation identity/build mismatch")
        for key in ("spot_ids", "section_ids", "gene_ids", "chromosomes", "starts", "ends"):
            if not np.array_equal(obs[key], truth[key]):
                raise ValueError(f"Truth {key} alignment mismatch")
    return om, obs, pm, pred, tm, truth


def evaluate_bundle(observation_manifest, truth_manifest, prediction_manifest) -> dict:
    om, obs, pm, pred, tm, truth = validate_bundle(observation_manifest, prediction_manifest, truth_manifest)
    if is_binned_prediction(pm):
        if om.get("real_data") or om.get("origin") != "simulation":
            raise ValueError("Gene-domain scoring projection is restricted to bounded simulations")
        pred = bounded_gene_prediction_view(pm, pred, obs, max_entries=8_000_000)
    callable_spots = pred["callable_mask"].any(axis=1)
    signal = pred["relative_cna"]
    results = {"evaluator_version": EVALUATOR_VERSION,
               "E1": e1.evaluate(truth["relative_signal"], signal, obs["chromosomes"], obs["starts"], obs["ends"],
                                  pred["callable_mask"], threshold=.25, truth_mask=obs.get("count_mask")),
               "E2": e2.evaluate(truth["tumor_label"], pred["tumor_score"], callable_spots, obs.get("reference_mask"),
                                  om.get("information_tier", "reference_free")) if "tumor_score" in pred else unsupported("No tumor output"),
               "E3": e3.evaluate(truth["clone_labels"], pred["clone_labels"], truth["clone_profiles"], pred.get("clone_profiles"),
                                  truth["pure_mask"], callable_spots, truth["clone_ids"], pred.get("clone_ids"), pm.get("known_k", False), tm["pure_threshold"]) if "clone_labels" in pred else unsupported("No clone output"),
               "E4": e4.evaluate(truth["clone_labels"], pred["clone_labels"], obs["section_ids"], np.where(pred["callable_mask"], signal, np.nan), truth["pure_mask"], callable_spots) if "clone_labels" in pred else unsupported("No cross-section clone output")}
    if "wgd_score" in pred:
        if pm.get("wgd_unit") == "clone":
            from ..wgd_task import validate_arrays, match_truth
            validate_arrays(_shared_reference_input(observation_manifest, om, obs, pm), pred, pm)
            matches = match_truth(truth, pred)
            results["E5"] = e5.evaluate(np.array([x["truth"] for x in matches]),
                np.array([np.nan if x["probability"] is None else x["probability"] for x in matches]), unit="clone")
        else:
            if pm.get("wgd_unit") != "section" or not np.array_equal(truth["wgd_section_ids"], pred.get("wgd_section_ids")):
                raise ValueError("WGD unit or section ID mismatch")
            results["E5"] = e5.evaluate(truth["wgd_section"], pred["wgd_score"])
    else:
        results["E5"] = e5.evaluate(truth["wgd_section"])
    if is_binned_prediction(pm):
        results["prediction_resolution"] = {"unit": "bin", "genes_per_bin": pm.get("genes_per_bin", 25),
            "evaluation_domain": "unchanged gene truth support; coarse bin values are mapped only for bounded scoring"}
    return results
