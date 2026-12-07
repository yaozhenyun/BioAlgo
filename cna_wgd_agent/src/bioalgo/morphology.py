"""Small module metrics with explicit edge targets and affine registration."""
from __future__ import annotations
import numpy as np
from sklearn.neighbors import NearestNeighbors
from .evaluators.common import binary_metrics


def transform_coordinates(coordinates, affine):
    coordinates, affine = np.asarray(coordinates, float), np.asarray(affine, float)
    if coordinates.ndim != 2 or coordinates.shape[1] != 2 or affine.shape != (3, 3):
        raise ValueError("Expected Nx2 coordinates and 3x3 homogeneous transform")
    transformed = np.c_[coordinates, np.ones(len(coordinates))] @ affine.T
    if np.any(transformed[:, 2] == 0):
        raise ValueError("Transform maps coordinate to infinity")
    return transformed[:, :2] / transformed[:, 2, None]


def patch_alignment_error(coordinates, transformed_truth, affine):
    observed = transform_coordinates(coordinates, affine)
    expected = np.asarray(transformed_truth, float)
    if observed.shape != expected.shape:
        raise ValueError("Corresponding point shapes differ")
    errors = np.linalg.norm(observed - expected, axis=1)
    return {"n_landmarks": len(errors), "mean_error_pixels": float(errors.mean()) if len(errors) else None,
            "maximum_error_pixels": float(errors.max()) if len(errors) else None, "target": "registration_landmarks"}


def evaluate_morphology_edges(coordinates, features, truth_labels=None, truth_signal=None, target="clone_change", k=4):
    coordinates, features = np.asarray(coordinates), np.asarray(features, float)
    if target not in {"clone_change", "cna_profile_discontinuity"}:
        raise ValueError("Histology change requires separately supplied histology truth")
    neighbors = NearestNeighbors(n_neighbors=min(k + 1, len(coordinates))).fit(coordinates).kneighbors(coordinates, return_distance=False)[:, 1:]
    edges = sorted({tuple(sorted((i, int(j)))) for i, row in enumerate(neighbors) for j in row if i != j})
    left, right = np.array(edges).T
    scale = np.maximum(features.std(axis=0), 1e-6)
    distances = np.mean(((features[left] - features[right]) / scale) ** 2, axis=1)
    score = 1 - np.exp(-distances / 2)
    if target == "clone_change":
        if truth_labels is None:
            raise ValueError("Clone-change target needs independent clone labels")
        truth = np.asarray(truth_labels)[left] != np.asarray(truth_labels)[right]
    else:
        if truth_signal is None:
            raise ValueError("CNA discontinuity needs independent CNA profiles")
        truth = np.mean(np.abs(np.asarray(truth_signal)[left] - np.asarray(truth_signal)[right]), axis=1) > .1
    result = binary_metrics(truth, score)
    result.update(target=target, n_edges=len(edges), note="Morphology distances are an engineering proxy; edge metrics alone do not prove downstream benefit")
    return result
