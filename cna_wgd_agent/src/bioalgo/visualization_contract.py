"""Fixed presentation policy; never changes scientific scoring or qualification."""
from __future__ import annotations
from collections import Counter, defaultdict
import json

CONTRACT_VERSION = "bioalgo-figures-v3"
NARRATIVE_REFERENCE_INSTRUCTIONS = (
    "Use qualitative prose. For numbers insert {{evidence:/measured_summary/real/0/metrics/candidate/PCC}} "
    "using the actual JSON pointer (example syntax only); the controller emits exact value, identity, status and domain. "
    "For IDs use [[case:EXACT_ID]] or [[figure:EXACT_ID]]. Digits outside references are rejected except log2. "
    "Do not spell out, compute, round or relabel numeric claims. Causal and comparative statements remain opinions with limits. "
)
NARRATIVE_SECTIONS = (
    "Simulation heatmaps and metrics", "Real heatmaps and bulk DNA",
    "H&E paired evidence", "Coverage and negative controls", "Missing figures and limits",
)
FIGURE_TITLES = {
    "cna_heatmap": "CNA comparison heatmap", "spatial": "Spatial signal comparison",
    "bulk_dna": "Matched bulk-DNA genomic profile", "he_image": "H&E source and predicted overlays",
    "he_paired": "Measured paired H&E comparison", "accuracy": "Measured accuracy",
    "coverage_negative_controls": "Callability, coverage and negative controls",
}
STYLE = {"colormap": "RdBu_r", "missing_color": "#b8b8b8", "zero_midpoint": 0.,
    "log2_range": [-1., 1.], "copykat_native_range": [-.25, .25],
    "spatial_log2_range": [0., 1.], "spatial_copykat_range": [0., .25],
    "font_family": "DejaVu Sans", "font_size": 9, "dpi": 110,
    "cross_round_scale_policy": "Versioned fixed ranges; out-of-range values clipped for display only with counts recorded. Native CopyKAT is not log2.",
    "panel_order": ["truth_if_simulated", "current", "pre_round_incumbent_if_available", "fixed_CopyKAT"],
    "sampling": "At most 256 spots and 512 genomic reference positions, spots evenly spaced in source order and positions in natural chromosome/start/end/gene-ID order; bins sampled through their reference mapping without gene-level expansion."}

def reference_mode(case):
    return "inferred" if case.get("reference_free_observation") else str(case.get("reference_mode", "supplied"))

def case_key(case):
    return str(case.get("id") or case.get("case_id") or "-".join(str(case.get(k, "unknown")) for k in ("family", "scenario", "seed")))

def selected_cases(inputs):
    """All real domains, one deterministic rotating seed per simulation group."""
    groups = defaultdict(list)
    selected = set()
    for index, (kind, case) in enumerate(inputs):
        if kind == "real":
            selected.add(index)
        else:
            groups[(str(case.get("family", "unknown")), str(case.get("scenario", "unknown")), reference_mode(case))].append(index)
    for ordinal, key in enumerate(sorted(groups)):
        group = sorted(groups[key], key=lambda i: (str(inputs[i][1].get("seed", "unknown")), case_key(inputs[i][1])))
        selected.add(group[ordinal % len(group)])
    return selected

def coverage_summary(cases):
    simulated = [c for c in cases if c["kind"] == "simulation"]
    groups = defaultdict(list)
    for case in simulated:
        groups[(case.get("family"), case.get("scenario"), case.get("reference_mode"))].append(case)
    return {"case_count": len(cases), "simulation_cases": len(simulated), "real_cases": len(cases)-len(simulated),
        "seeds": sorted({str(c.get("seed", "unknown")) for c in simulated}),
        "reference_modes": dict(sorted(Counter(c.get("reference_mode", "unknown") for c in simulated).items())),
        "simulation_groups": [{"family": k[0], "scenario": k[1], "reference_mode": k[2], "cases": len(v),
            "seeds": sorted({str(c.get("seed", "unknown")) for c in v}),
            "selected_cases": [c["id"] for c in v if c.get("detail_selected")]} for k,v in sorted(groups.items())],
        "real_domains": dict(sorted(Counter(c.get("data_group", "main_real") for c in cases if c["kind"] == "real").items())),
        "detail_selection": "All real records; one seed per family/scenario/reference group, rotating sorted seeds by sorted group index; independent of scores. All metric rows retained."}

def _balanced_simulations(rows, limit=6):
    """Deterministic identity diversity; never inspect metric values."""
    dimensions = ("family", "scenario", "seed", "reference_mode")
    remaining = sorted(rows, key=lambda r: tuple(str(r.get(k, "")) for k in (*dimensions, "id")))
    selected, seen = [], {key: Counter() for key in dimensions}
    while remaining and len(selected) < limit:
        def novelty(row):
            return sum((1 if key == "scenario" else 2) for key in dimensions
                       if str(row.get(key, "")) not in seen[key])
        index = max(range(len(remaining)), key=lambda i: (novelty(remaining[i]),
            -sum(seen[key][str(remaining[i].get(key, ""))] for key in dimensions)))
        row = remaining.pop(index)
        selected.append(row)
        for key in dimensions:
            seen[key][str(row.get(key, ""))] += 1
    return selected


def _detail_status(context):
    ledger = context.get("required_figure_status_ledger")
    if ledger is not None:
        rows = [{"case_id": ledger["case_ids"][r[0]], "type": ledger["types"][r[1]],
                 "status": ledger["statuses"][r[2]], "required_for_selected_detail": r[3]}
                for r in ledger["rows"]]
    else:
        rows = context.get("required_figures", [])
    required = [r for r in rows if r.get("required_for_selected_detail")]
    optional = [r for r in rows if not r.get("required_for_selected_detail")]
    return {"required_detail_status_counts": dict(Counter(r["status"] for r in required)),
            "optional_detail_status_counts": dict(Counter(r["status"] for r in optional)),
            "missing_required": [{k:r[k] for k in ("case_id", "type", "status")} for r in required
                                 if r["status"] in {"unavailable", "render_failed"}],
            "scope": "Only required detail affects completeness; optional omissions do not."}


def interpretation_prompt(context_json: str) -> str:
    context = json.loads(context_json)
    measured = context.get("measured_summary", {})
    inventory = context.get("figure_inventory", [])
    by_type = defaultdict(list)
    for figure in inventory:
        by_type[figure["type"]].append(figure["id"])
    metric_columns = ["PCC", "Gain_AUC", "Loss_AUC", "Macro_AUC"]
    def values(row):
        return [row.get(k) for k in metric_columns]
    real_metadata, pair_metadata = [], []
    def metadata_index(catalog, row):
        if row not in catalog:
            catalog.append(row)
        return catalog.index(row)
    domains = sorted({r.get("metric_domain_description", "") for r in measured.get("real", [])}
                     | {r.get("metric_domain_description", "") for r in measured.get("paired_he", [])},
                     key=lambda value: (value is not None, value or ""))
    domains_index = {value:index for index,value in enumerate(domains)}
    # Compact column ledgers keep all current real and paired rows in the task,
    # while the immutable file retains full denominators and provenance.
    real = measured.get("real", [])
    pairs = measured.get("paired_he", [])
    simulations = measured.get("simulation", [])
    sims = _balanced_simulations(simulations)
    simulation_indices = {id(row): index for index, row in enumerate(simulations)}
    real_rows = [[r["id"], metadata_index(real_metadata, [
                  r.get("patient_id"), r.get("data_group"), r.get("paired_mode"),
                  r.get("measurement_status"), r.get("measurement_phase")]),
                  domains_index[r.get("metric_domain_description", "")],
                  values(r.get("metrics", {}).get("candidate", {})),
                  values(r.get("metrics", {}).get("CopyKAT", {})), index] for index, r in enumerate(real)]
    pair_rows = [[r["id"], metadata_index(pair_metadata, [
                  domains_index[r.get("metric_domain_description", "")],
                  r.get("paired_measurement_available"), r.get("pairing_domain_verified"),
                  r.get("unavailable_reason")]), values(r.get("delta", {})), index] for index, r in enumerate(pairs)]
    sim_rows = [[r["id"], r.get("family"), r.get("scenario"), r.get("seed"), r.get("reference_mode"),
                 r.get("measurement_status"), values(r.get("metrics", {}).get("candidate", {})),
                 values(r.get("metrics", {}).get("CopyKAT", {})),
                 [r.get("metrics", {}).get(k) for k in ("full_coverage", "domain_coverage",
                  "negative_rmse", "negative_altered_fraction")], simulation_indices[id(r)]] for r in sims]
    brief = {"contract_version":context.get("figure_contract_version"),
        "candidate_id":context.get("candidate_id"), "pre_round_incumbent_id":context.get("pre_round_incumbent_id"),
        "qualification_status":context.get("qualification_status"), "visualization_status":context.get("visualization_status"),
        "coverage_summary":{k:v for k,v in context.get("coverage_summary", {}).items() if k not in {"simulation_groups", "detail_selection"}},
        "figure_counts":{k:len(v) for k,v in sorted(by_type.items())},
        "figure_ids_by_type":{k:v[:2] for k,v in sorted(by_type.items())},
        "figure_id_scope":"Two IDs per type here; complete figure_inventory and case figure_ids are in report_context.json.",
        "metric_columns":metric_columns, "metric_domain_catalog":domains,
        "source_pointer_rules":{
            "real_measured":"/measured_summary/real/{source_index}",
            "paired_he":"/measured_summary/paired_he/{source_index}",
            "simulation_measured":"/measured_summary/simulation/{source_index}",
            "candidate_metrics":"/metrics/candidate/{metric}",
            "CopyKAT_metrics":"/metrics/CopyKAT/{metric}",
            "delta_metrics_with_minus_without":"/delta/{metric}",
            "coverage_negative":"/metrics/{field}"},
        "real_metadata":{"columns":["patient_id","data_group","paired_mode","status","phase"],"rows":real_metadata},
        "paired_metadata":{"columns":["domain_index","measured","domain_verified","unavailable_reason"],"rows":pair_metadata},
        "real_measured":{"columns":["id","metadata_index","domain_index","candidate_metrics","CopyKAT_metrics","source_index"],
                         "rows":real_rows,"included":len(real),"total":len(real)},
        "paired_he":{"columns":["id","metadata_index","delta_metrics_with_minus_without","source_index"],
                     "rows":pair_rows,"included":len(pairs),"total":len(pairs)},
        "simulation_measured":{"columns":["id","family","scenario","seed","reference_mode","status","candidate_metrics","CopyKAT_metrics","coverage_negative","source_index"],
                     "coverage_negative_columns":["full_coverage","domain_coverage","negative_rmse","negative_altered_fraction"],
                     "rows":sim_rows,"included":len(sims),"total":len(measured.get("simulation", [])),
                     "selection":"Identity-diverse, metric-independent subset; not exhaustive."},
        "coverage_and_negative_controls":{"gate_checks":measured.get("coverage_and_negative_controls", {}).get("gate_checks", {}),
                     "source":"Full denominators in original measured_summary; null is undefined."},
        "figure_status":_detail_status(context),
        "separate_profile_domain_notice":"Original real profile_metrics/dna_domain_description may use a different candidate/DNA intersection from the CopyKAT comparison; keep domains separate."}
    dump = lambda x: json.dumps(x, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    brief_limit = 12000 if context.get("narrative_contract_version") is not None else 14500
    # Keep values beside identities. Deduplicate only non-metric metadata.
    # Optional figure examples yield before any measured row; the full source
    # file and explicit included/total counts remain authoritative on overflow.
    if len(dump(brief)) > brief_limit:
        brief["figure_ids_by_type"] = {}
        brief["figure_id_scope"] = "Complete figure IDs in report_context.json."
    while len(dump(brief)) > brief_limit and brief["simulation_measured"]["rows"]:
        brief["simulation_measured"]["rows"].pop()
        brief["simulation_measured"]["included"] -= 1
    if len(dump(brief)) > brief_limit:
        status = brief["figure_status"]
        status["missing_required_total"] = len(status["missing_required"])
        status["missing_required"] = status["missing_required"][:3]
        status["missing_scope"] = "Full required_figure_status_ledger is in report_context.json."
    for key in ("real_measured", "paired_he"):
        while len(dump(brief)) > brief_limit and brief[key]["rows"]:
            brief[key]["rows"].pop()
            brief[key]["included"] -= 1
    if len(dump(brief)) > brief_limit:
        # Oversized identity/domain metadata must not defeat the hard prompt
        # bound after row trimming. All exact data remain in the immutable file.
        brief = {"brief_status":"oversized_metadata_read_source",
                 "source":"report_context.json; no inline metric rows are included",
                 "real_measured":{"included":0,"total":len(real),"rows":[]},
                 "paired_he":{"included":0,"total":len(pairs),"rows":[]},
                 "simulation_measured":{"included":0,"total":len(measured.get("simulation", [])),"rows":[]}}
    if context.get("narrative_contract_version") is not None:
        from .visualization_submission import visualization_instructions_for_packet
        return (visualization_instructions_for_packet(context_json)
            + " Exact stable IDs and metric vectors below select source rows; ignore source_index/pointer examples "
              "for structured observations. Full domains, denominators and figure status ledger are in report_context.json. "
              "Read omitted rows when included<total; the brief subset cannot establish all-case results. "
              "Direct bounded evidence summary: " + dump(brief))
    rules = NARRATIVE_REFERENCE_INSTRUCTIONS if context.get("figure_contract_version") == CONTRACT_VERSION else ""
    return (rules + "Use report_context.json and submit_visualization. "
        "Full metrics, denominators, domains and H&E provenance remain in that file. "
        "Use metric_columns for vectors. Build pointers from source_pointer_rules and source_index, "
        "never brief positions; metric/field comes from columns. metadata_index selects real_metadata/paired_metadata; "
        "domain_index selects metric_domain_catalog. Use these ## headings once in order: "
        + "; ".join("## "+s for s in NARRATIVE_SECTIONS)
        + ". Cover main/supplemental patients and paired H&E. Read omitted rows when included<total; "
        "a simulation subset cannot establish all-case results. Only measured, domain-verified pairs support H&E gain. "
        "Distinguish required missing figures from optional omitted detail. You receive metadata, not pixels: "
        "do not claim image inspection. RNA log2 is not validated absolute copy number; bulk DNA has no per-spot truth. "
        "Figures and measurements remain authoritative if interpretation fails. Direct bounded evidence summary: " + dump(brief))
