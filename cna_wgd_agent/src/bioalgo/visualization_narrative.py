"""Structured selections rendered from immutable evaluator facts.

Only host-derived observation facts are verified. Model interpretation and
mechanism hypotheses are retained separately and still need scientific review.
"""
from __future__ import annotations
import html
import json
import math
import re
from .visualization_contract import NARRATIVE_SECTIONS

NARRATIVE_CONTRACT_VERSION = "bioalgo-narrative-v1"
METRICS = {"PCC", "Gain_AUC", "Loss_AUC", "Macro_AUC"}
COVERAGE_FIELDS = {
    "full_coverage", "domain_coverage", "negative_rmse", "negative_altered_fraction",
    "fixed_domain_entries", "eligible_entries", "candidate_called_entries",
    "spots_eligible", "spots_retained", "genes_retained", "bins",
}
INSTRUCTIONS = (
    "This packet uses bioalgo-narrative-v1. Prefer submit_visualization(content) with content as a "
    "structured JSON object, not an escaped JSON string or Markdown. The legacy JSON string input "
    "remains accepted. In JSON-action mode use arguments.content as the object itself, without "
    "stringifying it. The object has exactly contract_version and sections. "
    "contract_version is bioalgo-narrative-v1. "
    "sections contains the five packet narrative_sections exactly once in order. Each section has exactly "
    "title, observations, interpretation, hypotheses, limitations. observations is a list; every observation "
    "has a unique id and an op. Use stable case_id from original measured_summary, never row indices. "
    "Allowed operations: compare_methods {id,op,group,case_id,metric,methods:[candidate,CopyKAT]}; "
    "metric {id,op,group,case_id,metric,method:candidate|CopyKAT}; "
    "coverage {id,op,group,case_id,field}; paired_he {id,op,case_id,metric}; "
    "gate {id,op,name}; figure_status {id,op,case_id,figure_type}; report_status {id,op}. "
    "group is simulation or real. Metrics are PCC, Gain_AUC, Loss_AUC, Macro_AUC. "
    "No authored scenario, reference_mode, identity metadata, values, delta, direction, or domain override is allowed. "
    "The host derives identity, exact values and comparison direction from the same row. "
    "Null means undefined/not comparable, never zero, equal, close or unmeasured by itself. "
    "Only common-domain metrics are available here; profile_metrics cannot be compared with CopyKAT. "
    "Incumbent ID alone has no comparable numeric ledger: use report_status to explain unavailable comparison. "
    "Simulation section selects simulation rows; real section real rows; H&E section paired_he; "
    "coverage section coverage/gate; missing-figures section figure_status/report_status. "
    "If a section has no source rows, use report_status and explain the absence. "
    "interpretation is {support:[observation IDs from this section],text:nonempty,limits:nonempty}. "
    "hypotheses is a list of {support:[observation IDs from this section],mechanism:nonempty,test:nonempty,limits:nonempty}; "
    "it may be empty when no supported hypothesis is warranted. limitations is a nonempty string. "
    "These prose fields are UNVERIFIED model interpretation, not measured findings: discuss mechanisms and "
    "testable explanations tied to observations, not new numerical, identity or directional assertions. "
    "All five sections remain required. Mention figure metadata only; you do not see pixels. "
    "Scientific qualification, budgets and deterministic measurements are unchanged."
)

def strict_json(text):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("Duplicate JSON key: " + str(key))
            result[key] = value
        return result
    def invalid(value):
        raise ValueError("Nonfinite JSON number: " + value)
    return json.loads(text, object_pairs_hook=pairs, parse_constant=invalid)

def _exact(value, keys, where):
    if not isinstance(value, dict) or set(value) != set(keys):
        raise ValueError(where + " requires exactly: " + ", ".join(keys))

def _text(value, where, limit=6000):
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise ValueError(where + " must be nonempty bounded text")
    if any(ord(c) < 32 and c not in "\n\r\t" for c in value):
        raise ValueError(where + " contains control characters")
    return value

def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)

def _scalar(value, where):
    if value is not None and type(value) not in (bool, str, int, float):
        raise ValueError(where + " must select one scalar")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(where + " contains a nonfinite number")
    return value

def _row(context, group, identity):
    _text(identity, "case_id", 512)
    rows = context.get("measured_summary", {}).get(group, [])
    matches = [r for r in rows if r.get("id") == identity]
    if len(matches) != 1:
        raise ValueError("case_id must identify exactly one " + group + " measurement row")
    return matches[0]

def _identity(context, row, group):
    fields = ("id", "family", "scenario", "seed", "reference_mode", "patient_id",
              "data_group", "paired_mode", "measurement_status", "measurement_phase",
              "metric_domain_description", "dna_domain_description")
    result = {"candidate_id": context.get("candidate_id"), "group": group}
    result.update({key: row[key] for key in fields if key in row})
    if group == "real":
        cases = [case for case in context.get("cases", [])
                 if case.get("id") == row.get("id") and case.get("kind") == "real"]
        if len(cases) > 1:
            raise ValueError("real reference scope must bind exactly one case identity")
        if cases:
            for key in ("truth_scope", "description"):
                if isinstance(cases[0].get(key), str) and cases[0][key].strip():
                    result[key] = cases[0][key]
    if group != "paired_he":
        result["metric_domain"] = "same-row evaluator common comparison domain"
        result["domain_sha256"] = row.get("metrics", {}).get("domain_sha256")
    return result

def _direction(a, b):
    if not (_finite(a) and _finite(b)):
        return "not_comparable"
    return "higher" if a > b else "lower" if a < b else "equal"

def _report_status(context):
    measured = context.get("measured_summary", {})
    return {
        "candidate_id": context.get("candidate_id"),
        "pre_round_incumbent_id": context.get("pre_round_incumbent_id"),
        "incumbent_comparison": "unavailable: no verified comparable incumbent numeric ledger in this packet",
        "qualification_status": context.get("qualification_status"),
        "visualization_status": context.get("visualization_status"),
        "measured_row_counts": {g: len(measured.get(g, [])) for g in ("simulation", "real", "paired_he")},
        "required_figure_status_counts": context.get("required_figure_status_counts", {}),
        "scope": "Selected observations only; presence, completeness and search rank do not establish qualification.",
    }

def _figure_status(context, identity, figure_type):
    ledger = context.get("required_figure_status_ledger")
    if ledger is not None:
        if ledger.get("columns") != ["case_index", "type_index", "status_index", "required_for_selected_detail"]:
            raise ValueError("Unsupported required-figure ledger columns")
        rows = []
        for entry in ledger["rows"]:
            if not isinstance(entry, list) or len(entry) != 4 or type(entry[3]) is not bool:
                raise ValueError("Invalid required-figure status entry")
            values = []
            for index, catalog in zip(entry[:3], ("case_ids", "types", "statuses")):
                if type(index) is not int or not 0 <= index < len(ledger[catalog]):
                    raise ValueError("Invalid required-figure catalog index")
                values.append(ledger[catalog][index])
            rows.append(dict(zip(("case_id", "type", "status"), values),
                             required_for_selected_detail=entry[3]))
    else:
        rows = context.get("required_figures", [])
    matches = [r for r in rows if r.get("case_id") == identity and r.get("type") == figure_type]
    if len(matches) != 1:
        raise ValueError("figure_status requires an exact unique case_id and figure_type")
    return {key: matches[0].get(key) for key in
            ("case_id", "type", "status", "required_for_selected_detail", "reason")}

def observation_fact(observation, context):
    if not isinstance(observation, dict):
        raise ValueError("Observation must be an object")
    op = observation.get("op")
    schemas = {
        "compare_methods": ("id", "op", "group", "case_id", "metric", "methods"),
        "metric": ("id", "op", "group", "case_id", "metric", "method"),
        "coverage": ("id", "op", "group", "case_id", "field"),
        "paired_he": ("id", "op", "case_id", "metric"),
        "gate": ("id", "op", "name"),
        "figure_status": ("id", "op", "case_id", "figure_type"),
        "report_status": ("id", "op"),
    }
    if not isinstance(op, str) or op not in schemas:
        raise ValueError("Unsupported observation op")
    _exact(observation, schemas[op], "Observation " + str(op))
    identity = _text(observation["id"], "observation id", 64)
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*", identity):
        raise ValueError("Observation id must be an ASCII identifier")
    fact = {"id": identity, "op": op}
    if op == "report_status":
        return {**fact, **_report_status(context)}
    if op == "gate":
        gates = context.get("gates", {})
        name = _text(observation["name"], "gate name", 512)
        if name not in gates:
            raise ValueError("Unknown gate name")
        return {**fact, "name": name, "value": _scalar(gates[name], "Gate"),
                "scope": "This exact check only; does not imply overall qualification."}
    if op == "figure_status":
        return {**fact, **_figure_status(context, observation["case_id"], observation["figure_type"])}
    group = "paired_he" if op == "paired_he" else observation["group"]
    if not isinstance(group, str) or group not in {"simulation", "real", "paired_he"} or (group == "paired_he" and op != "paired_he"):
        raise ValueError("Invalid measurement group")
    row = _row(context, group, observation["case_id"])
    fact["identity"] = _identity(context, row, group)
    if op == "coverage":
        field = observation["field"]
        if not isinstance(field, str) or field not in COVERAGE_FIELDS or field not in row.get("metrics", {}):
            raise ValueError("Unknown coverage/negative-control field")
        return {**fact, "field": field, "value": _scalar(row["metrics"][field], "Coverage"),
                "scope": "Coverage and negative controls are separate from accuracy metrics."}
    metric = observation["metric"]
    if not isinstance(metric, str) or metric not in METRICS:
        raise ValueError("Unsupported common-domain metric")
    fact["metric"] = metric
    if op == "paired_he":
        domains = row.get("pairing_domains", {})
        if (row.get("paired_measurement_available") is not True
                or row.get("pairing_domain_verified") is not True
                or not domains.get("with_he")
                or domains.get("with_he") != domains.get("without_he")):
            return {**fact, "direction": "not_comparable", "delta": None,
                    "reason": row.get("unavailable_reason") or "Verified measured pairing domain unavailable"}
        a, b = row.get("with_he", {}).get(metric), row.get("without_he", {}).get(metric)
        delta = row.get("delta", {}).get(metric)
        direction = _direction(a, b)
        if direction == "not_comparable":
            if delta is not None:
                raise ValueError("Undefined paired metric must not have a delta")
        elif not _finite(delta) or delta != a - b:
            raise ValueError("Paired delta does not match the bound with_he minus without_he values")
        return {**fact, "with_he": a, "without_he": b, "delta": delta,
                "direction": direction, "comparison": "with_he minus without_he",
                "pairing_domain_sha256": domains["with_he"]}
    methods = observation.get("methods") if op == "compare_methods" else [observation["method"]]
    if (op == "compare_methods" and methods != ["candidate", "CopyKAT"]
            or op == "metric" and methods[0] not in ("candidate", "CopyKAT")):
        raise ValueError("Use candidate and CopyKAT in the same common domain; incumbent/profile comparison unavailable")
    values = {}
    for method in methods:
        table = row.get("metrics", {}).get(method, {})
        if metric not in table:
            raise ValueError("Requested metric is absent from the selected method")
        values[method] = _scalar(table[metric], "Metric")
    fact["values"] = values
    if op == "compare_methods":
        fact["direction"] = _direction(values["candidate"], values["CopyKAT"])
        if row.get("measurement_status") not in {"measured", "completed"}:
            fact["direction"] = "not_comparable"
        fact["comparison"] = "candidate relative to CopyKAT"
    fact["scope"] = "Undefined accuracy is not zero and does not make the whole measurement row unmeasured."
    return fact

def _prose(value):
    # Quoted, escaped lines cannot introduce host-fact headings or HTML.
    escaped = html.escape(value, quote=False)
    escaped = re.sub(r"([\\*_\[\]{}])", r"\\\1", escaped).replace(chr(96), "\\" + chr(96))
    return "\n".join("> " + line for line in escaped.splitlines())

def _inline(value):
    value = "undefined / unavailable (null)" if value is None else str(value)
    value = html.escape(value, quote=False).replace("\n", " ").replace("\r", " ")
    return re.sub(r"([\\*_\[\]{}|])", r"\\\1", value).replace(chr(96), "\\" + chr(96))

def _number(value):
    return "undefined / unavailable (null)" if value is None else json.dumps(value, ensure_ascii=False, allow_nan=False)

def _render_fact(fact):
    lines = ["**Observation " + _inline(fact["id"]) + "**"]
    identity = fact.get("identity")
    if identity:
        fields = ("id", "family", "scenario", "seed", "reference_mode", "patient_id",
                  "data_group", "paired_mode", "measurement_status", "measurement_phase")
        lines.append("; ".join(key + ": " + _inline(identity[key]) for key in fields if key in identity) + ".")
        lines.append("Candidate: " + _inline(identity["candidate_id"]) + "; source group: " + identity["group"] + ".")
        description = identity.get("metric_domain_description") or identity.get("metric_domain")
        if description:
            lines.append("Metric domain: " + _inline(description) + ".")
        if identity["group"] == "real":
            lines.append("Reference truth scope: " + _inline(identity.get("truth_scope") or
                         "not supplied in the bound case metadata") + ".")
            if identity.get("description"):
                lines.append("Source reference description: " + _inline(identity["description"]))
        if identity.get("domain_sha256"):
            lines.append("Domain SHA256: " + _inline(identity["domain_sha256"]) + ".")
    op = fact["op"]
    if op in {"metric", "compare_methods"}:
        lines.append("Metric " + fact["metric"] + ": " + "; ".join(
            _inline(method) + " = " + _number(value) for method, value in fact["values"].items()) + ".")
        if op == "compare_methods":
            direction = fact["direction"]
            lines.append("Comparison: " + ("not comparable (undefined metric or unavailable measurement)"
                if direction == "not_comparable" else "candidate " + direction + " relative to CopyKAT") + ".")
        lines.append(fact["scope"])
    elif op == "coverage":
        lines.append(_inline(fact["field"]) + " = " + _number(fact["value"]) + ". " + fact["scope"])
    elif op == "paired_he":
        if fact["direction"] == "not_comparable":
            lines.append("H&E comparison: not comparable. Delta: undefined / unavailable. "
                         + _inline(fact.get("reason", "Metric undefined.")))
        else:
            lines.append("Metric " + fact["metric"] + ": with H&E = " + _number(fact["with_he"])
                         + "; without H&E = " + _number(fact["without_he"])
                         + "; with minus without = " + _number(fact["delta"]) + ".")
            lines.append("With H&E is " + fact["direction"] + " relative to without H&E in the verified paired domain.")
            lines.append("Paired domain SHA256: " + _inline(fact["pairing_domain_sha256"]) + ".")
    elif op == "gate":
        lines.append("Check " + _inline(fact["name"]) + " = " + _number(fact["value"]) + ". " + fact["scope"])
    elif op == "figure_status":
        lines.append("Case " + _inline(fact["case_id"]) + "; figure type: " + _inline(fact["type"])
                     + "; status: " + _inline(fact["status"])
                     + "; required for selected detail: " + _number(fact["required_for_selected_detail"]) + ".")
        if fact.get("reason"):
            lines.append("Recorded reason: " + _inline(fact["reason"]) + ".")
    else:
        lines.append("Candidate: " + _inline(fact["candidate_id"]) + "; pre-round incumbent: "
                     + _inline(fact["pre_round_incumbent_id"]) + ".")
        lines.append("Incumbent comparison: " + fact["incumbent_comparison"] + ".")
        lines.append("Qualification: " + _inline(fact["qualification_status"])
                     + "; visualization completeness: " + _inline(fact["visualization_status"]) + ".")
        lines.append("Measured rows: " + "; ".join(group + " = " + str(count)
                     for group,count in fact["measured_row_counts"].items()) + ".")
        lines.append("Figure ledger statuses (required and optional entries): "
                     + "; ".join(_inline(status) + " = " + str(count)
                     for status,count in fact["required_figure_status_counts"].items()) + ".")
        lines.append(fact["scope"])
    return "\n\n".join(lines)

def render_structured_narrative(content, context):
    document = strict_json(content)
    _exact(document, ("contract_version", "sections"), "Narrative")
    if document["contract_version"] != NARRATIVE_CONTRACT_VERSION:
        raise ValueError("Unsupported structured narrative contract_version")
    sections = document["sections"]
    if not isinstance(sections, list) or len(sections) != len(NARRATIVE_SECTIONS):
        raise ValueError("All five ordered narrative sections are required")
    rendered, facts, used_ids = [], [], set()
    for index, section in enumerate(sections):
        _exact(section, ("title", "observations", "interpretation", "hypotheses", "limitations"), "Section")
        if section["title"] != NARRATIVE_SECTIONS[index]:
            raise ValueError("Required section titles must occur exactly once in packet order")
        observations = section["observations"]
        if not isinstance(observations, list) or not 1 <= len(observations) <= 32:
            raise ValueError("Each section requires between one and 32 observations")
        local = []
        for observation in observations:
            fact = observation_fact(observation, context)
            oid = fact["id"]
            if oid in used_ids:
                raise ValueError("Observation IDs must be unique across all sections")
            used_ids.add(oid)
            op = fact["op"]
            group = fact.get("identity", {}).get("group")
            valid = (
                index == 0 and op in {"metric", "compare_methods"} and group == "simulation"
                or index == 1 and op in {"metric", "compare_methods"} and group == "real"
                or index == 2 and op == "paired_he"
                or index == 3 and op in {"coverage", "gate"}
                or index == 4 and op in {"figure_status", "report_status"}
            )
            if op == "report_status" and index < 3:
                source_group = ("simulation", "real", "paired_he")[index]
                valid = not context.get("measured_summary", {}).get(source_group)
            if op == "report_status" and index == 3:
                valid = not context.get("gates") and not any(
                    key in row.get("metrics", {}) for group_name in ("simulation", "real")
                    for row in context.get("measured_summary", {}).get(group_name, []) for key in COVERAGE_FIELDS)
            if not valid:
                raise ValueError(
                    f"Observation operation/source does not belong to this section: "
                    f"section={section['title']!r}, observation_id={oid!r}, op={op!r}, group={group!r}. "
                    + (
                        f"report_status cannot replace the {len(context.get('measured_summary', {}).get(('simulation', 'real', 'paired_he')[index], []))} "
                        f"available {('simulation', 'real', 'paired_he')[index]} source rows; select an observation from those rows."
                        if op == "report_status" and index < 3 else
                        "Allowed here: " + (
                            "metric/compare_methods with simulation group",
                            "metric/compare_methods with real group",
                            "paired_he", "coverage/gate", "figure_status/report_status"
                        )[index] + "."
                    )
                )
            local.append(fact)
        def support(value):
            if (not isinstance(value, list) or not value or any(not isinstance(item, str) for item in value)
                    or len(value) != len(set(value))):
                raise ValueError("Interpretation/hypothesis support must be a nonempty unique observation-ID list")
            if any(item not in {f["id"] for f in local} for item in value):
                raise ValueError("Support must refer to observations in this section")
        interpretation = section["interpretation"]
        _exact(interpretation, ("support", "text", "limits"), "Interpretation")
        support(interpretation["support"])
        _text(interpretation["text"], "Interpretation text")
        _text(interpretation["limits"], "Interpretation limits")
        hypotheses = section["hypotheses"]
        if not isinstance(hypotheses, list) or len(hypotheses) > 8:
            raise ValueError("Hypotheses must be a list of at most eight")
        for hypothesis in hypotheses:
            _exact(hypothesis, ("support", "mechanism", "test", "limits"), "Hypothesis")
            support(hypothesis["support"])
            for key in ("mechanism", "test", "limits"):
                _text(hypothesis[key], "Hypothesis " + key)
        _text(section["limitations"], "Section limitations")
        rendered.extend(["## " + section["title"], "",
                         "**Host-derived observation facts (selected evidence only)**", ""])
        for fact in local:
            rendered.extend([_render_fact(fact), ""])
        rendered.extend(["**UNVERIFIED model interpretation - scientific review required**",
                         "Support: " + ", ".join(interpretation["support"]),
                         _prose(interpretation["text"]),
                         _prose("Interpretation limits: " + interpretation["limits"]), ""])
        for hypothesis in hypotheses:
            rendered.extend(["**UNVERIFIED mechanism hypothesis**", "Support: " + ", ".join(hypothesis["support"]),
                             _prose("Mechanism: " + hypothesis["mechanism"]),
                             _prose("Proposed test: " + hypothesis["test"]),
                             _prose("Limits: " + hypothesis["limits"]), ""])
        rendered.extend(["**Model-stated limitations (unverified)**", _prose(section["limitations"]), ""])
        facts.extend(local)
    output = "\n".join(rendered)
    if len(output.encode("utf-8")) > 256000:
        raise ValueError("Rendered narrative exceeds 256000 UTF-8 bytes")
    return output, facts
