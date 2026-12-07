"""E1 profile fidelity: explicit project metrics and oracle threshold diagnostic."""
from __future__ import annotations
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from .common import correlation


def paper_profile_metrics(gt_events, gt_scores, predicted_scores, frozen_thresholds=None) -> dict:
    """ST-CNABench function-level metric reproduction on already aligned profile bins.

    Source: YangLabHKUST/ST-CNABench, evaluate/utils/metrics.py:49-112 and
    evaluate/tasks/cna_profile/metrics.py. This is not the paper's preprocessing
    or bulk-to-spot ground-truth alignment. Max Macro F1 is an oracle diagnostic.
    """
    y, continuous, p = np.asarray(gt_events), np.asarray(gt_scores, float), np.asarray(predicted_scores, float)
    if y.ndim != 1 or y.shape != p.shape or y.shape != continuous.shape:
        raise ValueError("Paper metrics require matching one-dimensional aligned profiles")
    if not np.all(np.isin(y, [-1, 0, 1])) or not np.all(np.isfinite(p)) or not np.all(np.isfinite(continuous)):
        raise ValueError("Paper profile labels must be -1/0/1 and scores finite")
    if not len(y):
        return {"status": "unsupported", "reason": "No aligned callable bins", "n_callable": 0}
    loss, gain = np.unique(p[p < 0]), np.unique(p[p > 0])
    if len(loss) > 200:
        loss = loss[np.round(np.linspace(0, len(loss) - 1, 200)).astype(int)]
    elif not len(loss):
        loss = np.array([-1.])
    if len(gain) > 200:
        gain = gain[np.round(np.linspace(0, len(gain) - 1, 200)).astype(int)]
    elif not len(gain):
        gain = np.array([1.])
    loss, gain = np.append(loss, 0.), np.insert(gain, 0, 0.)
    if frozen_thresholds is not None:
        if not (frozen_thresholds[0] <= 0 <= frozen_thresholds[1]):
            raise ValueError("Frozen loss/gain thresholds must straddle zero")
        loss, gain = np.array([frozen_thresholds[0]]), np.array([frozen_thresholds[1]])
    loss_calls, gain_calls = p[None, :] < loss[:, None], p[None, :] > gain[:, None]
    l_count, g_count = loss_calls.sum(axis=1)[:, None], gain_calls.sum(axis=1)[None, :]
    shape = (len(loss), len(gain))
    pred_counts = [np.broadcast_to(l_count, shape), len(y) - l_count - g_count, np.broadcast_to(g_count, shape)]
    true_counts = [int(np.sum(y == state)) for state in [-1, 0, 1]]
    tp = [np.broadcast_to((loss_calls & (y == -1)).sum(axis=1)[:, None], shape),
          true_counts[1] - (loss_calls & (y == 0)).sum(axis=1)[:, None] - (gain_calls & (y == 0)).sum(axis=1)[None, :],
          np.broadcast_to((gain_calls & (y == 1)).sum(axis=1)[None, :], shape)]
    f1_sum, labels_present = np.zeros(shape), np.zeros(shape)
    for n_true, n_pred, true_positive in zip(true_counts, pred_counts, tp):
        denominator = n_true + n_pred
        f1_sum += np.divide(2 * true_positive, denominator, out=np.zeros(shape), where=denominator > 0)
        labels_present += denominator > 0
    macro = f1_sum / labels_present
    li, gi = np.unravel_index(np.argmax(macro), shape)
    predicted_gain, predicted_loss = p > gain[gi], p < loss[li]
    gain_tp, loss_tp = np.sum(predicted_gain & (y == 1)), np.sum(predicted_loss & (y == -1))
    return {"status": "evaluated", "metric_mode": "st_cnabench_function_reproduction",
            "scope": "Already aligned profile bins only; dataset harmonization and segmentation are not reproduced",
            "n_callable": len(y), "PCC": correlation(continuous, p), "Spearman_CC": correlation(rankdata(continuous), rankdata(p)),
            "Gain_AUC": float(roc_auc_score(y == 1, p)) if len(np.unique(y == 1)) > 1 else None,
            "Loss_AUC": float(roc_auc_score(y == -1, -p)) if len(np.unique(y == -1)) > 1 else None,
            "Max_Macro_F1" if frozen_thresholds is None else "Frozen_Macro_F1": float(macro[li, gi]),
            "Opt_Loss_Threshold" if frozen_thresholds is None else "Frozen_Loss_Threshold": float(loss[li]),
            "Opt_Gain_Threshold" if frozen_thresholds is None else "Frozen_Gain_Threshold": float(gain[gi]),
            "Gain_Sensitivity": float(gain_tp / true_counts[2]) if true_counts[2] else None,
            "Gain_Precision": float(gain_tp / predicted_gain.sum()) if predicted_gain.any() else None,
            "Loss_Sensitivity": float(loss_tp / true_counts[0]) if true_counts[0] else None,
            "Loss_Precision": float(loss_tp / predicted_loss.sum()) if predicted_loss.any() else None,
            "threshold_status": "oracle evaluation-label sweep" if frozen_thresholds is None else "frozen thresholds supplied externally",
            "source_code_discrepancy": "Published text describes unique thresholds; inspected code caps each sign at 200. This function follows inspected code."}


def _f1(truth, pred):
    tp, fp, fn = np.sum(truth & pred), np.sum(~truth & pred), np.sum(truth & ~pred)
    return float(2 * tp / (2 * tp + fp + fn)) if 2 * tp + fp + fn else None


def segments(values, chromosomes, starts, ends, threshold=.25, mask=None):
    values = np.asarray(values)
    mask = np.ones(values.shape, bool) if mask is None else mask
    categories = np.where(values > threshold, 1, np.where(values < -threshold, -1, 0))
    result = []
    for i, state in enumerate(categories):
        if not mask[i] or not np.isfinite(values[i]) or state == 0:
            continue
        if result and result[-1]["last_index"] == i - 1 and result[-1]["chromosome"] == str(chromosomes[i]) and result[-1]["state"] == int(state):
            # Real genes can overlap or nest. An inner gene cannot shorten the
            # physical span of the already accumulated event.
            result[-1]["end"] = max(result[-1]["end"], int(ends[i]))
            result[-1]["last_index"] = i
        else:
            result.append({"chromosome": str(chromosomes[i]), "start": int(starts[i]), "end": int(ends[i]), "state": int(state), "last_index": i})
    return result


def match_events(truth_events: list[dict], predicted_events: list[dict], reciprocal_overlap=.5) -> dict:
    quality = np.zeros((len(truth_events), len(predicted_events)))
    for i, a in enumerate(truth_events):
        for j, b in enumerate(predicted_events):
            if a["chromosome"] != b["chromosome"] or a["state"] != b["state"]:
                continue
            overlap = max(0, min(a["end"], b["end"]) - max(a["start"], b["start"]))
            reciprocal = min(overlap / (a["end"] - a["start"]), overlap / (b["end"] - b["start"]))
            if reciprocal >= reciprocal_overlap:
                quality[i, j] = reciprocal
    pairs = []
    if quality.size:
        rows, cols = linear_sum_assignment(-quality)
        pairs = [(int(i), int(j)) for i, j in zip(rows, cols) if quality[i, j] > 0]
    errors = [(abs(truth_events[i]["start"] - predicted_events[j]["start"]) + abs(truth_events[i]["end"] - predicted_events[j]["end"])) / 2 for i, j in pairs]
    return {"truth_events": len(truth_events), "predicted_events": len(predicted_events), "matched_events": len(pairs),
            "event_matching_recall": len(pairs) / len(truth_events) if truth_events else None,
            "event_matching_precision": len(pairs) / len(predicted_events) if predicted_events else None,
            "boundary_error_bp": float(np.mean(errors)) if errors else None,
            "boundary_error_sum": float(np.sum(errors)), "reciprocal_overlap_threshold": reciprocal_overlap}


def evaluate(truth, prediction, chromosomes, starts, ends, mask=None, threshold=.25,
             truth_mask=None, mode="project_extension", absolute_truth=None, absolute_prediction=None) -> dict:
    if mode not in {"project_extension", "paper_max_f1_diagnostic"}:
        raise ValueError("Unverified paper definitions are not an implemented reproduction mode")
    truth, prediction = np.asarray(truth, float), np.asarray(prediction, float)
    if truth.shape != prediction.shape or truth.ndim != 2:
        raise ValueError("E1 requires matching spot-by-interval matrices")
    eligible = np.isfinite(truth) if truth_mask is None else np.asarray(truth_mask, bool) & np.isfinite(truth)
    valid = eligible & np.isfinite(prediction)
    if mask is not None:
        valid &= np.asarray(mask, bool)
    y, p = truth[valid], prediction[valid]
    true_altered, pred_altered = np.abs(y) > threshold, np.abs(p) > threshold
    widths = np.broadcast_to(np.asarray(ends) - np.asarray(starts), truth.shape)[valid]
    union = np.sum(widths[true_altered | pred_altered])
    thresholds = np.unique(np.r_[0., np.abs(p)])
    if len(thresholds) > 200:
        thresholds = np.quantile(thresholds, np.linspace(0, 1, 200))
    oracle_scores = [(t, _f1(true_altered, np.abs(p) > t)) for t in thresholds]
    oracle_scores = [(t, score) for t, score in oracle_scores if score is not None]
    best = max(oracle_scores, key=lambda x: x[1]) if oracle_scores else (None, None)
    event_results = []
    for row in range(len(truth)):
        event_results.append(match_events(segments(truth[row], chromosomes, starts, ends, threshold, valid[row]),
                                          segments(prediction[row], chromosomes, starts, ends, threshold, valid[row])))
    n_truth = sum(x["truth_events"] for x in event_results)
    n_pred = sum(x["predicted_events"] for x in event_results)
    n_matched = sum(x["matched_events"] for x in event_results)
    return {"status": "evaluated", "metric_mode": mode, "definition_provenance": "PROJECT_EXTENSION",
            "n_total": int(truth.size), "n_eligible": int(eligible.sum()), "n_callable": int(valid.sum()),
            "coverage": float(valid.sum() / eligible.sum()) if eligible.any() else 0.,
            "outside_common_intersection": int((eligible & ~valid).sum()),
            "pearson": correlation(y, p), "rmse": float(np.sqrt(np.mean((y - p) ** 2))) if len(y) else None,
            "constant_prediction": bool(len(p) and np.ptp(p) == 0), "frozen_threshold": threshold,
            "gain_f1": _f1(y > threshold, p > threshold), "loss_f1": _f1(y < -threshold, p < -threshold),
            "altered_f1": _f1(true_altered, pred_altered),
            "altered_region_iou_bp": float(np.sum(widths[true_altered & pred_altered]) / union) if union else None,
            "oracle_max_f1_diagnostic": best[1], "oracle_threshold": float(best[0]) if best[0] is not None else None,
            "oracle_note": "Optimistic evaluation-label threshold diagnostic; not a held-out operating threshold or source-faithful reproduction",
            "truth_events": n_truth, "predicted_events": n_pred, "matched_events": n_matched,
            "event_matching_recall": n_matched / n_truth if n_truth else None,
            "event_matching_precision": n_matched / n_pred if n_pred else None,
            "boundary_error_bp": sum(x["boundary_error_sum"] for x in event_results) / n_matched if n_matched else None,
            "absolute_copy_mae": float(np.mean(np.abs(np.asarray(absolute_truth)[valid] - np.asarray(absolute_prediction)[valid]))) if absolute_truth is not None and absolute_prediction is not None else None,
            "absolute_copy_status": "evaluated" if absolute_truth is not None and absolute_prediction is not None else "unsupported",
            "cnloh_status": "unsupported: total RNA expression provides no allele-specific output"}
