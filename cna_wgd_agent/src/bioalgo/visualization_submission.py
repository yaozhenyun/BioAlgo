"""Validate report structure and bind v3 numeric references to immutable facts.

This does not certify model-authored qualitative or causal interpretation.
Historical packets retain their original narrative contract.
"""
import hashlib
import json
import math
import re

from .visualization_contract import CONTRACT_VERSION, NARRATIVE_SECTIONS

_REFERENCE = re.compile(r"\{\{evidence:([^{}\r\n]+)\}\}|\[\[(case|figure):([^\]\r\n]+)\]\]")
_ROOTS = {"measured_summary", "coverage_summary", "gates", "required_figure_status_counts"}


def narrative_sections_for_packet(packet):
    context = json.loads(packet)
    from .visualization_narrative import NARRATIVE_CONTRACT_VERSION
    narrative_version = context.get("narrative_contract_version")
    if narrative_version not in {None, NARRATIVE_CONTRACT_VERSION}:
        raise ValueError("Unsupported visualization narrative contract version")
    version = context.get("figure_contract_version")
    if narrative_version is not None and version != CONTRACT_VERSION:
        raise ValueError("Structured narrative requires the current figure contract")
    if version is None:
        return ()
    if version not in {CONTRACT_VERSION, "bioalgo-figures-v2"}:
        raise ValueError("Unsupported visualization figure contract version")
    return NARRATIVE_SECTIONS


def _pointer(context, pointer):
    if not pointer.startswith("/") or len(pointer) > 512:
        raise ValueError("Evidence reference requires a bounded absolute JSON pointer")
    parts = pointer[1:].split("/")
    if parts[0] not in _ROOTS or any(re.search(r"~(?![01])", part) for part in parts):
        raise ValueError("Evidence pointer is outside the measured report facts")
    parts = [part.replace("~1", "/").replace("~0", "~") for part in parts]
    value = context
    try:
        for part in parts:
            if isinstance(value, list):
                if not re.fullmatch(r"0|[1-9][0-9]*", part):
                    raise ValueError("Evidence list index must be a canonical nonnegative integer")
                value = value[int(part)]
            elif isinstance(value, dict):
                value = value[part]
            else:
                raise ValueError("Evidence pointer traverses a scalar")
    except (KeyError, IndexError) as exc:
        raise ValueError("Evidence pointer does not exist in report_context.json") from exc
    if not (value is None or type(value) in {str, bool, int, float}):
        raise ValueError("Evidence reference must select one scalar, not a row or table")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Nonfinite evidence is not a measured number")
    if isinstance(value, str) and len(value) > 2000:
        raise ValueError("Evidence scalar is too long for inline interpretation")
    metadata = {"candidate_id": context.get("candidate_id")}
    if len(parts) >= 3 and parts[:2] in (
            ["measured_summary", "simulation"], ["measured_summary", "real"],
            ["measured_summary", "paired_he"]):
        rows = context["measured_summary"][parts[1]]
        if isinstance(rows, list) and re.fullmatch(r"0|[1-9][0-9]*", parts[2]):
            row = rows[int(parts[2])]
            metadata["group"] = parts[1]
            for key in ("id", "patient_id", "data_group", "paired_mode", "family", "scenario",
                        "seed", "reference_mode", "measurement_status", "measurement_phase",
                        "metric_domain_description", "dna_domain_description",
                        "paired_measurement_available", "pairing_domain_verified", "unavailable_reason"):
                if key in row:
                    metadata[key] = row[key]
            if parts[1] == "paired_he":
                metadata["delta_direction"] = "with_he minus without_he"
    return value, metadata


class VisualizationSubmissionError(ValueError):
    """Bounded, located independent diagnostics; no partial report acceptance."""

    def __init__(self, errors, error_count=None):
        self.errors = errors[:32]
        self.error_count = len(errors) if error_count is None else error_count
        self.omitted_count = max(0, self.error_count - len(self.errors))
        message = '; '.join(
            f"line {e['line']}, column {e['column']}: {e['reason']}" for e in self.errors)
        if self.omitted_count:
            message += f'; {self.omitted_count} additional errors omitted from this bounded diagnostic'
        super().__init__(message)


def _located(content, offset, reason):
    return {"line": content.count("\n", 0, offset) + 1,
            "column": offset - content.rfind("\n", 0, offset),
            "reason": reason}


def bind_visualization_references(content, packet):
    """Return exact labeled values; reject all independent errors together."""
    context = json.loads(packet)
    if context.get("figure_contract_version") != CONTRACT_VERSION:
        return content, []
    case_ids = {str(row["id"]) for row in context.get("cases", []) if "id" in row}
    for group in ("simulation", "real", "paired_he"):
        case_ids.update(str(row["id"]) for row in context.get("measured_summary", {}).get(group, [])
                        if "id" in row)
    figure_ids = {str(row["id"]) for row in context.get("figure_inventory", []) if "id" in row}
    matches = list(_REFERENCE.finditer(content))
    errors, error_count = [], 0
    def reject(offset, reason):
        nonlocal error_count
        error_count += 1
        if len(errors) < 32:
            errors.append(_located(content, offset, reason))
    # Mask, rather than delete, references so diagnostics retain original
    # Unicode character columns and CRLF line locations.
    residual = list(content)
    for match in matches:
        for offset in range(match.start(), match.end()):
            if residual[offset] not in "\r\n":
                residual[offset] = " "
    residual = "".join(residual)
    for match in re.finditer(r"\{\{evidence:|\[\[(?:case|figure):", residual):
        reject(match.start(), "Malformed evidence or identity reference")
    for match in re.finditer(r"\blog2\b", residual):
        residual = residual[:match.start()] + " " * len(match.group()) + residual[match.end():]
    for match in re.finditer(r"\d+", residual):
        reject(match.start(), "Unbound numeric text: use {{evidence:/exact/json/pointer}} for facts "
               "and [[case:EXACT_ID]] / [[figure:EXACT_ID]] for identities; do not type numeric values")
    if len(matches) > 512:
        reject(matches[512].start(), "At most 512 evidence and identity references per interpretation")
    references, replacements = [], []
    for match in matches[:512]:
        pointer, kind, identity = match.groups()
        try:
            if pointer is not None:
                value, metadata = _pointer(context, pointer)
                record = {"kind": "evidence", "pointer": pointer, "value": value, "context": metadata}
                shown = "null (undefined / unavailable)" if value is None else json.dumps(value, ensure_ascii=False, allow_nan=False)
                label = ("[Report evidence: " + json.dumps(metadata, ensure_ascii=False, allow_nan=False)
                         + "; " + pointer + " = " + shown + "]")
            else:
                if identity not in (case_ids if kind == "case" else figure_ids):
                    raise ValueError("Unknown " + kind + " identity; use an exact report_context.json ID")
                record = {"kind": kind, "id": identity}
                label = ("Case " if kind == "case" else "Figure ") + identity
        except ValueError as exc:
            reject(match.start(), str(exc))
            continue
        references.append(record)
        replacements.append((match.start(), match.end(), label))
    if errors:
        raise VisualizationSubmissionError(errors, error_count)
    pieces, previous = [], 0
    for start, end, label in replacements:
        pieces.extend((content[previous:start], label))
        previous = end
    pieces.append(content[previous:])
    rendered = "".join(pieces)
    if len(rendered.encode("utf-8")) > 256000:
        raise ValueError("Expanded interpretation exceeds 256000 UTF-8 bytes; cite fewer facts")
    return rendered, references


def _prepare_content(content, packet):
    sections = narrative_sections_for_packet(packet)
    context = json.loads(packet)
    if context.get("narrative_contract_version") is not None:
        from .visualization_narrative import render_structured_narrative
        return render_structured_narrative(content, context)
    if not sections:
        return content, []
    matches = list(re.finditer(r"^## ([^\r\n]+)\s*$", content, re.MULTILINE))
    required = [(m.group(1).strip(), m) for m in matches if m.group(1).strip() in sections]
    errors = []
    if tuple(name for name, _ in required) != sections:
        errors.append(_located(content, 0,
            "Use each required ## section exactly once, in this order: " + "; ".join(sections)))
    for name, match in required:
        next_heading = next((m.start() for m in matches if m.start() > match.start()), len(content))
        if not content[match.end():next_heading].strip():
            errors.append(_located(content, match.start(),
                "Required narrative section needs evidence or an explicit unavailability explanation: " + name))
    try:
        result = bind_visualization_references(content, packet)
    except VisualizationSubmissionError as exc:
        raise VisualizationSubmissionError(errors + exc.errors, len(errors) + exc.error_count) from exc
    if errors:
        raise VisualizationSubmissionError(errors)
    return result


def validate_visualization_narrative(content, packet):
    _prepare_content(content, packet)


def prepare_visualization_submission(content, packet):
    """Preserve the model template separately from the controller expansion."""
    rendered, references = _prepare_content(content, packet)
    digest = lambda text: hashlib.sha256(text.encode("utf-8")).hexdigest()
    receipt = {"contract_version": json.loads(packet).get("figure_contract_version"),
               "packet_sha256": digest(packet), "template_sha256": digest(content),
               "rendered_sha256": digest(rendered), "references": references,
               "scope": "Exact source/identity/value binding only; qualitative and causal claims remain model opinions"}
    if json.loads(packet).get("narrative_contract_version") is not None:
        receipt.update(narrative_contract_version=json.loads(packet)["narrative_contract_version"],
            verified_scope="Host-derived observation identities, scalar values, same-domain comparisons and figure statuses only",
            model_interpretation_verified=False, model_hypotheses_verified=False,
            scope="Only host-derived facts verified; model interpretations and hypotheses require scientific review")
    return rendered, receipt


def visualization_instructions_for_packet(packet):
    sections = narrative_sections_for_packet(packet)
    context = json.loads(packet)
    if context.get("narrative_contract_version") is not None:
        from .visualization_narrative import INSTRUCTIONS
        return (INSTRUCTIONS + " Use section title values without Markdown prefixes; the host renders these exact headings: "
                + "; ".join("## " + title for title in sections) + ".")
    from .visualization_contract import NARRATIVE_REFERENCE_INSTRUCTIONS
    rules = NARRATIVE_REFERENCE_INSTRUCTIONS if context.get("figure_contract_version") == CONTRACT_VERSION else ""
    if sections:
        rules += (" Use these exact ## headings once in this order, with evidence or explicit missing-data limits under each: "
                  + "; ".join(sections)
                  + ". Read the complete figure inventory and measured summary; do not infer seed, reference mode or missing figures from the first case.")
    return rules


def visualization_content_text(content, packet):
    """Encode a structured object without changing or repairing its contents."""
    if isinstance(content, dict):
        if json.loads(packet).get("narrative_contract_version") is None:
            raise ValueError("Historical visualization packets require a content string")
        return json.dumps(content, ensure_ascii=False, allow_nan=False)
    if not isinstance(content, str):
        raise ValueError("Visualization content must be a structured object or a string")
    return content


def verify_visualization_native_arguments(output):
    """Reject duplicate keys and nonfinite tokens before tool conversion."""
    from .provider import ProviderError, _strict_json_pairs, _strict_json_constant, _strict_json_float
    for item in output:
        if item.get("type") != "function_call" or item.get("name") != "submit_visualization":
            continue
        raw = item.get("arguments")
        try:
            if isinstance(raw, str):
                value = json.loads(raw, object_pairs_hook=_strict_json_pairs,
                                   parse_constant=_strict_json_constant, parse_float=_strict_json_float)
            else:
                json.dumps(raw, allow_nan=False)
                value = raw
            if not isinstance(value, dict):
                raise ValueError("Arguments must be an object")
        except (ValueError, TypeError, RecursionError):
            raise ProviderError("model_output", "Visualization arguments must be one strict JSON object") from None


def make_visualization_submission(directory, packet, submitted, audit):
    """Keep validation failures correctable inside the existing role budget."""
    from pathlib import Path
    from langchain_core.tools import tool
    from pydantic import BaseModel, ConfigDict
    from .submission_diagnostics import retain_rejected_submission
    from .util import safe_path

    directory = Path(directory)

    class Arguments(BaseModel):
        model_config = ConfigDict(extra='forbid', strict=True)
        content: str | dict

    def rejected(content, error):
        record = {'accepted': False, 'reason': str(error),
                  'errors': getattr(error, 'errors', []),
                  'error_count': getattr(error, 'error_count', 1),
                  'omitted_count': getattr(error, 'omitted_count', 0),
                  'packet_sha256': hashlib.sha256(packet.encode('utf-8')).hexdigest()}
        if isinstance(content, str):
            # Store exact bounded body even though no report artifact is accepted.
            # Existing diagnostics policy states any sensitive/oversized omission.
            try:
                record['rejected_template'] = retain_rejected_submission(
                    directory, content, group='rejected-reader')
            except (OSError, ValueError) as exc:
                record['rejected_template'] = {'status': 'not_saved_retention_error',
                    'accepted_artifact': False, 'error_type': type(exc).__name__}
        if audit:
            audit[-1].setdefault('visualization_submission_validation', []).append(record)
        return json.dumps({**record, 'next_action':
            'Correct the complete preceding template and call submit_visualization(content). '
            'Locations are one-based Unicode character positions in that exact template. '
            'Follow narrative_contract_version: structured JSON uses stable case_id and permitted operations; '
            'historical packets use exact original report_context.json paths, not brief-table row positions. '
            'Preserve supported findings and limitations; no report was accepted.'}, ensure_ascii=False)

    @tool(args_schema=Arguments)
    def submit_visualization(content: str | dict):
        """Submit the complete visualization narrative. Rejected templates stay correctable; only full validation saves visualization.md."""
        try:
            content = visualization_content_text(content, packet)
            if not content.strip() or len(content.encode('utf-8')) > 256_000:
                raise ValueError('Visualization interpretation must be nonempty and at most 256000 UTF-8 bytes')
            rendered, receipt = prepare_visualization_submission(content, packet)
        except (ValueError, TypeError) as exc:
            return rejected(content, exc)
        # I/O failures are infrastructure errors, not successful submissions.
        if receipt['contract_version'] == CONTRACT_VERSION:
            with safe_path(directory, 'visualization-template.md').open('x', encoding='utf-8') as stream:
                stream.write(content)
            with safe_path(directory, 'visualization-bindings.json').open('x', encoding='utf-8') as stream:
                json.dump(receipt, stream, ensure_ascii=False, indent=2, allow_nan=False)
        with safe_path(directory, 'visualization.md').open('x', encoding='utf-8') as stream:
            stream.write(rendered)
        if audit:
            audit[-1].setdefault('visualization_submission_validation', []).append({
                'accepted': True, 'template_sha256': receipt['template_sha256'],
                'packet_sha256': receipt['packet_sha256']})
        submitted.append('Visualization interpretation saved; measured figures remain controller-owned.')
        return submitted[-1]

    submit_visualization.handle_validation_error = lambda _: rejected(None,
        ValueError('Use exactly one content argument (structured object or string) with no extra arguments'))
    return submit_visualization
