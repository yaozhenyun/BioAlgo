"""Deterministic prompt navigation backed by immutable, complete evidence.

This module never evaluates or changes acceptance. A routed subtree is explicitly
marked with its exact original JSON pointer, identity, shape and content digest.
"""
from copy import deepcopy
import json

from .util import stable_hash

PREVIEW_LIMIT = 12000
REF_KEY = "_bioalgo_evidence_ref"


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _pointer(path):
    return "".join("/" + str(key).replace("~", "~0").replace("/", "~1") for key in path)


def _reference(value, filename, path):
    result = {"file": filename, "pointer": _pointer(path), "sha256": stable_hash(value),
              "kind": "object" if isinstance(value, dict) else "array" if isinstance(value, list) else "string",
              "items" if isinstance(value, (dict, list)) else "characters": len(value),
              "complete_value_in_preview": False}
    if isinstance(value, dict):
        checks = value.get("checks", value if path and path[-1] in {"checks", "gate_checks"} else None)
        if isinstance(checks, dict):
            result["checks_total"] = len(checks)
            result["failed_check_count"] = sum(v is False for v in checks.values())
            result["unknown_check_count"] = sum(v is not True and v is not False for v in checks.values())
        for key in ("qualified", "status", "candidate_id", "code_sha256", "seed", "family", "scenario"):
            v = value.get(key)
            if v is not None and not isinstance(v, (list, dict)) and len(encode(v)) <= 256:
                result[key] = v
    return {REF_KEY: result}


def bounded_evidence_preview(selected, source, filename, max_chars=PREVIEW_LIMIT):
    """Keep identities and gates first; route overflow to complete evidence.

    Selected must use original source keys/paths. Routed data is never
    relabelled as observed, passing, unknown, or zero. Even the rare all-routed
    case stays valid and points at the original immutable file.
    """
    if type(max_chars) is not int or max_chars < 1000:
        raise ValueError("Evidence preview limit must be an integer of at least 1000")
    preview = deepcopy(selected)
    source_hash = stable_hash(source)
    preview["evidence_navigation"] = {
        "file": filename, "source_sha256": source_hash,
        "hash_encoding": "SHA256 of sorted compact ensure_ascii JSON, not original file bytes",
        "preview_only": True, "read_method": "read_json",
        "instructions": "Follow exact JSON pointers; follow _bioalgo_evidence_page references if encountered. "
                        "All omitted values and failed-check thresholds remain in this immutable complete evidence. "
                        "References are navigation, never measured values. Do not infer passing from omission.",
    }

    def size(value):
        text = encode(value)
        return max(len(text), len(text.encode("utf-8")))

    def priority(path, value):
        if path[-1:] == ("per_seed",) or (isinstance(value, dict) and
                any(key in value for key in ("gates", "checks", "gate_checks"))):
            return 6
        if path in {("gates", "checks"), ("gate_checks",)}:
            return 5
        if path and path[0] in {"measurement_identity", "measurement_scope"}:
            return 4
        if any(key in {"checks", "gate_checks"} for key in path):
            return 3
        if any(key in {"qualified", "model_generation_failure", "syntax_or_revision_failure"} for key in path):
            return 2
        if any(key in {"gates", "per_seed", "consumed_validation"} for key in path):
            return 1
        return 0

    while size(preview) > max_chars:
        choices = []
        def visit(value, path=()):
            if not isinstance(value, (dict, list)) or (isinstance(value, dict) and REF_KEY in value):
                return
            items = value.items() if isinstance(value, dict) else enumerate(value)
            for key, child in items:
                if not path and key == "evidence_navigation":
                    continue
                child_path = path + (key,)
                if isinstance(child, (dict, list, str)) and len(child):
                    if isinstance(child, dict) and REF_KEY in child:
                        continue
                    original = source
                    try:
                        for part in child_path:
                            original = original[part]
                    except (KeyError, IndexError, TypeError):
                        continue
                    reference = _reference(original, filename, child_path)
                    saved = size(child) - size(reference)
                    if saved > 0:
                        choices.append((priority(child_path, child), -saved, _pointer(child_path),
                                        value, key, reference))
                    if isinstance(child, (dict, list)):
                        visit(child, child_path)
        visit(preview)
        if not choices:
            preview = {"evidence_navigation": preview["evidence_navigation"],
                       "complete_evidence": _reference(source, filename, ())}
            if size(preview) > max_chars:
                raise ValueError("Evidence navigation metadata exceeds preview budget")
            break
        _, _, _, container, key, reference = min(choices, key=lambda item: item[:3])
        container[key] = reference
    return encode(preview)
