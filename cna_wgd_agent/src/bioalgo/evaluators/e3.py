"""E3 clustering and one-to-one profile matching on prespecified pure spots."""
from __future__ import annotations
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, v_measure_score
from .common import correlation


def evaluate(truth_labels, predicted_labels, truth_profiles=None, predicted_profiles=None,
             pure_mask=None, callable_mask=None, truth_clone_ids=None, predicted_clone_ids=None,
             known_k=False, pure_threshold=.8) -> dict:
    y, p = np.asarray(truth_labels), np.asarray(predicted_labels)
    if y.shape != p.shape:
        raise ValueError("Clone label shapes differ")
    eligible = np.ones(y.shape, bool) if pure_mask is None else np.asarray(pure_mask, bool)
    valid = eligible & (p != -1)
    if callable_mask is not None:
        valid &= np.asarray(callable_mask, bool)
    result = {"status": "evaluated", "unit": "pure_spot", "pure_threshold": pure_threshold,
              "n_total": int(len(y)), "n_eligible": int(eligible.sum()), "n_callable": int(valid.sum()),
              "coverage": float(valid.sum() / eligible.sum()) if eligible.any() else 0., "known_k_oracle": bool(known_k),
              "ari": float(adjusted_rand_score(y[valid], p[valid])) if valid.any() else None,
              "nmi": float(normalized_mutual_info_score(y[valid], p[valid])) if valid.any() else None,
              "v_measure": float(v_measure_score(y[valid], p[valid])) if valid.any() else None,
              "truth_clones_observed": int(len(np.unique(y[valid]))), "predicted_clones_observed": int(len(np.unique(p[valid])))}
    if truth_profiles is None or predicted_profiles is None:
        result["profile_status"] = "unsupported"
        return result
    a, b = np.asarray(truth_profiles), np.asarray(predicted_profiles)
    costs = np.mean((a[:, None, :] - b[None, :, :]) ** 2, axis=2)
    rows, cols = linear_sum_assignment(costs)
    correlations = [correlation(a[i], b[j]) for i, j in zip(rows, cols)]
    t_ids = np.arange(len(a)) if truth_clone_ids is None else np.asarray(truth_clone_ids)
    p_ids = np.arange(len(b)) if predicted_clone_ids is None else np.asarray(predicted_clone_ids)
    informative = np.ptp(a, axis=0) > .25
    result.update(profile_status="evaluated", matching="one_to_one_minimum_mse",
                  clone_matches=[{"truth": str(t_ids[i]), "prediction": str(p_ids[j])} for i, j in zip(rows, cols)],
                  unmatched_truth_clones=int(len(a) - len(rows)), extra_predicted_clones=int(len(b) - len(cols)),
                  matched_profile_rmse=float(np.sqrt(np.mean(costs[rows, cols]))) if len(rows) else None,
                  matched_profile_pearson=float(np.mean([r for r in correlations if r is not None])) if any(r is not None for r in correlations) else None,
                  best_matching_rmse_diagnostic=float(np.sqrt(costs.min(axis=1).mean())) if costs.size else None,
                  branch_discriminative_intervals=int(informative.sum()),
                  branch_event_rmse=float(np.sqrt(np.mean((a[rows][:, informative] - b[cols][:, informative]) ** 2))) if informative.any() and len(rows) else None)
    return result
