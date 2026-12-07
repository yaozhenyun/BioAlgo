"""Build-time engineering references; no historical WGD inference is claimed."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
from scipy.ndimage import uniform_filter1d
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits

from .simulation import write_json
from .paths import resolve_artifact


def load_arrays(manifest_path: str | Path) -> tuple[dict, dict[str, np.ndarray]]:
    path = resolve_artifact(manifest_path)
    if path.is_dir():
        path = path / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get('storage_format', 'npz') != 'npz':
        raise ValueError('Sparse observations require bioalgo.observations.ObservationReader; this dense consumer is not compatible')
    from .artifact_storage import open_array_manifest
    with open_array_manifest(path) as (_, data):
        arrays = {key: data[key] for key in data.files}
    return manifest, arrays


def infer_relative(counts: np.ndarray, reference_mask: np.ndarray,
                   chromosomes: np.ndarray, window: int = 9) -> np.ndarray:
    counts = np.asarray(counts, float)
    totals = counts.sum(axis=1)
    norm = np.divide(counts, totals[:, None], out=np.zeros_like(counts), where=totals[:, None] > 0) * 10_000
    ref = norm[reference_mask] if np.any(reference_mask) else norm
    center = np.mean(ref, axis=0)
    raw = np.log2((norm + .5) / (center[None, :] + .5))
    signal = np.empty_like(raw)
    for chrom in np.unique(chromosomes):
        ix = np.flatnonzero(chromosomes == chrom)
        signal[:, ix] = uniform_filter1d(raw[:, ix], size=min(window, len(ix)), axis=1, mode="nearest")
    signal -= np.median(signal, axis=1, keepdims=True)
    return signal


def smooth_graph(signal: np.ndarray, coordinates: np.ndarray, section_ids: np.ndarray,
                 features: np.ndarray | None = None, weight: float = .3) -> np.ndarray:
    result = signal.copy()
    for section in np.unique(section_ids):
        ix = np.flatnonzero(section_ids == section)
        if len(ix) < 2:
            continue
        neighbors = NearestNeighbors(n_neighbors=min(5, len(ix))).fit(coordinates[ix]).kneighbors(coordinates[ix], return_distance=False)[:, 1:]
        weights = np.ones(neighbors.shape)
        if features is not None:
            standard = (features[ix] - features[ix].mean(axis=0)) / np.maximum(features[ix].std(axis=0), 1e-6)
            differences = standard[:, None, :] - standard[neighbors]
            weights = np.exp(-np.mean(differences ** 2, axis=2))
        weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-12)
        result[ix] = (1 - weight) * signal[ix] + weight * (signal[ix][neighbors] * weights[:, :, None]).sum(axis=1)
    return result


def run_reference(observation_manifest: str | Path, output_dir: str | Path, method: str = "rna") -> str:
    if method not in {"rna", "spatial", "morphology"}:
        raise ValueError("Method must be rna, spatial or morphology")
    manifest, data = load_arrays(observation_manifest)
    counts = data["counts"]
    if counts.ndim != 2 or np.any(counts < 0) or not np.all(counts == np.floor(counts)):
        raise ValueError("Reference requires nonnegative integer count matrix")
    if method == "morphology" and "morphology_features" not in data:
        raise ValueError("Morphology method requires declared image or synthetic phenotype features")
    reference = data.get("reference_mask", np.zeros(len(counts), bool)).astype(bool)
    signal = infer_relative(counts, reference, data["chromosomes"])
    if method in {"spatial", "morphology"}:
        signal = smooth_graph(signal, data["coordinates"], data["section_ids"],
                              data.get("morphology_features") if method == "morphology" else None)
    burden = np.mean(np.abs(signal), axis=1)
    # Predeclared engineering threshold, never optimized on evaluation truth.
    tumor_score = 1 / (1 + np.exp(-10 * (burden - .20)))
    callable_mask = data.get("count_mask", np.ones_like(counts, bool)) & (counts.sum(axis=1)[:, None] > 0)
    best_score, labels = .15, np.zeros(len(counts), dtype=int)
    # Fixed genomic summaries bound clustering cost on real gene matrices.
    chunks = [chunk for chrom in np.unique(data["chromosomes"])
              for chunk in np.array_split(np.flatnonzero(data["chromosomes"] == chrom),
                  max(1, int(np.sum(data["chromosomes"] == chrom) / max(1, counts.shape[1] / 60)))) if len(chunk)]
    embedding = np.column_stack([signal[:, chunk].mean(axis=1) for chunk in chunks])
    with threadpool_limits(limits=1):
        for k in range(2, min(5, len(counts) - 1) + 1):
            trial = KMeans(n_clusters=k, random_state=0, n_init=5).fit_predict(embedding)
            if len(np.unique(trial)) < 2:
                continue
            score = silhouette_score(embedding, trial, sample_size=min(600, len(counts)), random_state=0)
            if score > best_score:
                best_score, labels = score, trial
    clone_ids = np.unique(labels)
    profiles = np.stack([signal[labels == label].mean(axis=0) for label in clone_ids])
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    arrays = {name: data[name] for name in ("spot_ids", "section_ids", "gene_ids", "chromosomes", "starts", "ends")}
    arrays.update(relative_cna=signal, callable_mask=callable_mask, tumor_score=tumor_score,
                  clone_labels=labels, clone_ids=clone_ids, clone_profiles=profiles)
    np.savez_compressed(output_dir / "predictions.npz", **arrays)
    prediction = {"schema_version": "1.0", "id": "reference_" + method,
                  "observation_id": manifest["id"], "arrays_file": "predictions.npz",
                  "origin": "build_time_reference", "genome_build": manifest["genome_build"],
                  "interval_convention": "0-based-half-open", "signal_units": "log2_relative_expression",
                  "information_tier": manifest.get("information_tier", "reference_free"),
                  "method": method, "known_k": False, "threshold_origin": "predeclared engineering threshold",
                  "cna_threshold": .25, "wgd_unit": "section", "wgd_status": "unsupported",
                  "unsupported_fields": ["absolute_total_copy", "allele_copy", "cell_fractions", "wgd", "tree"],
                  "morphology_kind": manifest.get("morphology_kind", "absent") if method == "morphology" else "unused",
                  "limitations": ["Relative RNA shifts are not measured integer copy states", "Gene-window smoothing, genomic clustering summaries and inferred K are engineering choices"]}
    if method == "morphology":
        prediction["limitations"].append("Synthetic features are not actual H&E" if manifest.get("morphology_kind") == "synthetic_features" else "Image summary features are engineering descriptors, not validated pathology representations")
    write_json(output_dir / "manifest.json", prediction)
    return str(output_dir / "manifest.json")
