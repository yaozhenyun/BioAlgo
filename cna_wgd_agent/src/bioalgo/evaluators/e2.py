"""E2 independent tumor classification excluding supplied calibration references."""
import numpy as np
from .common import binary_metrics


def evaluate(truth, score, callable_mask=None, calibration_mask=None, condition="reference_free", label_provenance="simulation_history"):
    selected = np.ones(np.shape(truth), bool)
    if calibration_mask is not None:
        selected &= ~np.asarray(calibration_mask, bool)
    scores = np.asarray(score, float).copy()
    if callable_mask is not None:
        scores[~np.asarray(callable_mask, bool)] = np.nan
    result = binary_metrics(truth, scores, selected)
    result.update(status="evaluated", condition=condition, label_provenance=label_provenance,
                  calibration_labels_excluded=int(np.sum(calibration_mask)) if calibration_mask is not None else 0)
    return result
