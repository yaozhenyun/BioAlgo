"""E4 cross-section consistency; morphology grades never become tree truth."""
import numpy as np


def evaluate(truth_labels, predicted_labels, section_ids, signal=None, pure_mask=None, callable_mask=None) -> dict:
    truth, pred, section = np.asarray(truth_labels), np.asarray(predicted_labels), np.asarray(section_ids)
    valid = pred != -1
    if pure_mask is not None:
        valid &= np.asarray(pure_mask, bool)
    eligible = np.ones(len(truth), bool) if pure_mask is None else np.asarray(pure_mask, bool)
    if callable_mask is not None:
        valid &= np.asarray(callable_mask, bool)
    valid &= eligible
    rows, cols = np.triu_indices(len(truth), k=1)
    cross = (section[rows] != section[cols]) & valid[rows] & valid[cols]
    rows, cols = rows[cross], cols[cross]
    same, called_same = truth[rows] == truth[cols], pred[rows] == pred[cols]
    profile_errors, profile_interval_counts = [], []
    if signal is not None:
        signal = np.asarray(signal)
        for label in np.unique(truth[valid]):
            profiles = []
            for sec in np.unique(section[valid & (truth == label)]):
                values = signal[valid & (truth == label) & (section == sec)]
                finite = np.isfinite(values)
                profile = np.divide(np.where(finite, values, 0).sum(axis=0), finite.sum(axis=0),
                                    out=np.full(values.shape[1], np.nan), where=finite.sum(axis=0) > 0)
                profiles.append(profile)
            for i in range(len(profiles)):
                for j in range(i + 1, len(profiles)):
                    common = np.isfinite(profiles[i]) & np.isfinite(profiles[j])
                    if common.any():
                        profile_errors.append(float(np.mean((profiles[i][common] - profiles[j][common]) ** 2)))
                        profile_interval_counts.append(int(common.sum()))
    return {"status": "evaluated" if len(np.unique(section)) > 1 else "unsupported",
            "n_sections": int(len(np.unique(section))), "n_total": len(truth), "n_eligible": int(eligible.sum()),
            "n_callable": int(valid.sum()), "coverage": float(valid.sum() / eligible.sum()) if eligible.any() else 0.,
            "n_cross_section_pairs": int(len(rows)), "n_same_clone_pairs": int(same.sum()), "n_different_clone_pairs": int((~same).sum()),
            "same_clone_consistency": float(called_same[same].mean()) if same.any() else None,
            "different_clone_specificity": float((~called_same[~same]).mean()) if (~same).any() else None,
            "cross_section_pair_accuracy": float((same == called_same).mean()) if len(rows) else None,
            "matched_clone_section_profile_rmse": float(np.sqrt(np.mean(profile_errors))) if profile_errors else None,
            "profile_comparison_pairs": len(profile_errors), "profile_common_interval_counts": profile_interval_counts,
            "tree_status": "unsupported: no tree inference; pair consistency is not an evolutionary tree score",
            "uncertainty_note": "Pair observations share spots and sections; pair counts are not independent biological replicates"}
