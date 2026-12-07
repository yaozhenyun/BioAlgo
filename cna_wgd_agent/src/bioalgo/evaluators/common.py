"""Metric primitives with explicit masks and undefined denominators."""
from __future__ import annotations
import numpy as np
from sklearn.metrics import matthews_corrcoef, roc_auc_score


def correlation(a, b) -> float | None:
    a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
    keep = np.isfinite(a) & np.isfinite(b)
    a, b = a[keep], b[keep]
    if len(a) < 2 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def binary_metrics(truth, score, mask=None, threshold=.5, probabilities=True) -> dict:
    truth, score = np.asarray(truth), np.asarray(score, float)
    if truth.shape != score.shape:
        raise ValueError("Truth and score shapes differ")
    if not np.all(np.isin(truth, [0, 1])):
        raise ValueError("Binary truth must contain 0/1")
    selected = np.ones(truth.shape, bool) if mask is None else np.asarray(mask, bool)
    valid = selected & np.isfinite(score)
    y, p = truth[valid].astype(bool), score[valid]
    if probabilities and (np.any(p < 0) or np.any(p > 1)):
        raise ValueError("Probability outside [0,1]")
    pred = p >= threshold
    tp, tn = int(np.sum(pred & y)), int(np.sum(~pred & ~y))
    fp, fn = int(np.sum(pred & ~y)), int(np.sum(~pred & y))
    n = len(y)
    result = {"n_total": int(truth.size), "n_eligible": int(selected.sum()), "n_callable": n,
              "coverage": float(n / selected.sum()) if selected.any() else 0.,
              "tp": tp, "tn": tn, "fp": fp, "fn": fn,
              "f1": float(2 * tp / (2 * tp + fp + fn)) if 2 * tp + fp + fn else None,
              "sensitivity": float(tp / (tp + fn)) if tp + fn else None,
              "specificity": float(tn / (tn + fp)) if tn + fp else None,
              "mcc": float(matthews_corrcoef(y, pred)) if n and len(np.unique(y)) == 2 and len(np.unique(pred)) == 2 else None,
              "auc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None,
              "accuracy_conditional": float((tp + tn) / n) if n else None,
              "failure_aware_accuracy": float((tp + tn) / selected.sum()) if selected.any() else None,
              "threshold": threshold}
    if probabilities:
        result["brier"] = float(np.mean((p - y) ** 2)) if n else None
        ece = 0.
        for lower in np.arange(0, 1, .2):
            ix = (p >= lower) & ((p < lower + .2) if lower < .79 else (p <= 1))
            if ix.any():
                ece += np.sum(ix) / max(n, 1) * abs(float(p[ix].mean() - y[ix].mean()))
        result["ece_5_bins"] = float(ece) if n else None
    return result


def unsupported(reason: str, **extra) -> dict:
    return {"status": "unsupported", "reason": reason, **extra}
