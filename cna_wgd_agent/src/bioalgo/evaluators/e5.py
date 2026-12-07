"""E5 historical WGD discrimination at declared section/world units."""
from __future__ import annotations
import numpy as np
from .common import binary_metrics, unsupported


def evaluate(truth, score=None, callable_mask=None, unit="section", probabilities=True) -> dict:
    if unit not in {"section", "sample", "clone", "mixed_spot_prevalence"}:
        raise ValueError("Unknown WGD target unit")
    if score is None:
        return unsupported("Candidate supplies no historical WGD prediction", target_unit=unit, n_total=int(len(truth)), n_callable=0, coverage=0.)
    score = np.asarray(score, float).copy()
    if callable_mask is not None:
        score[~np.asarray(callable_mask, bool)] = np.nan
    if unit == "mixed_spot_prevalence":
        truth = np.asarray(truth, float)
        valid = np.isfinite(score)
        return {"status": "evaluated", "target_unit": unit, "n_total": len(truth), "n_callable": int(valid.sum()),
                "coverage": float(valid.mean()) if len(valid) else 0., "prevalence_mae": float(np.mean(np.abs(truth[valid] - score[valid]))) if valid.any() else None}
    result = binary_metrics(truth, score, probabilities=probabilities)
    result.update(status="evaluated", target_unit=unit, label_provenance="historical WGD events, not final ploidy")
    return result


def evaluate_wgd_cohort(worlds: list[dict]) -> dict:
    from ..reference import load_arrays
    labels, scores, depths, strata, sections = [], [], [], [], []
    for world in worlds:
        tm, truth = load_arrays(world["truth_manifest"])
        _, obs = load_arrays(world["observation_manifest"])
        truth_label = bool(np.any(truth["wgd_section"]))
        labels.append(truth_label)
        depths.append(float(obs["counts"].sum(axis=1).mean()))
        strata.append({"scenario": tm["scenario"], "morphology": tm["morphology_assumption"], "split": tm["split"], "seed": tm["seed"],
                       "depth": "low" if tm["scenario"] == "low_depth" else "standard",
                       "mixtures": "mixed" if np.any(truth["cell_fractions"].max(axis=1) < .95) else "pure",
                       "transcriptional_confounding": "present" if tm["scenario"] == "transcriptional" else "background_only",
                       "identifying_information": "exact_observation_equivalence" if tm["scenario"] == "nonidentifiable" else "relative_expression_and_declared_morphology"})
        prediction = None
        if world.get("prediction_manifest"):
            pm, pd = load_arrays(world["prediction_manifest"])
            if "wgd_score" in pd and pm.get("wgd_unit") == "section":
                lookup = dict(zip(pd["wgd_section_ids"].tolist(), pd["wgd_score"].tolist()))
                prediction = np.array([lookup.get(x, np.nan) for x in truth["wgd_section_ids"]])
        scores.append(float(np.max(prediction)) if prediction is not None and np.isfinite(prediction).all() else np.nan)
        sections.append(evaluate(truth["wgd_section"], prediction))
    y, candidate = np.array(labels, bool), np.array(scores)
    # A predeclared, fixed 9000-count center; no labels fit this diagnostic.
    library_score = 1 / (1 + np.exp(-np.clip((np.array(depths) - 9000) / 1000, -50, 50)))
    unique_units = {(x["split"], x["seed"]) for x in strata}
    return {"status": "evaluated", "target_unit": "world_any_section_wgd", "n_worlds": len(worlds),
            "n_independent_seed_units": len(unique_units), "n_sections": sum(x["n_total"] for x in sections),
            "candidate": evaluate(y, candidate, unit="sample") if np.isfinite(candidate).any() else evaluate(y, unit="sample"),
            "constant_probability_baseline": evaluate(y, np.full(len(y), .5), unit="sample"),
            "library_size_only_diagnostic": evaluate(y, library_score, unit="sample"),
            "per_world": [{"truth": bool(y[i]), "candidate_score": float(candidate[i]) if np.isfinite(candidate[i]) else None,
                           "mean_depth": depths[i], "library_score": float(library_score[i]), **strata[i]} for i in range(len(y))],
            "sections": sections, "stratified": {dimension: {value: {"n_worlds": sum(s[dimension] == value for s in strata),
                "library_size_only": evaluate(y[[s[dimension] == value for s in strata]], library_score[[s[dimension] == value for s in strata]], unit="sample"),
                "candidate": evaluate(y[[s[dimension] == value for s in strata]], candidate[[s[dimension] == value for s in strata]], unit="sample")}
                for value in sorted({s[dimension] for s in strata})} for dimension in ("scenario", "depth", "mixtures", "transcriptional_confounding", "morphology", "identifying_information")},
            "independence_note": "Sections are nested within worlds. Matched scenarios reusing a seed share nuisance draws; no spots are counted as independent patients. Different seeds remain one generator family."}
