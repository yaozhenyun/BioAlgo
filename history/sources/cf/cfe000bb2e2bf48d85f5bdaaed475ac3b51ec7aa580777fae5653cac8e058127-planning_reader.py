"""Compact evidence for experiment planners and recovery from malformed read responses."""
import hashlib
import json


def planning_reader_packet(files, source_index):
    """Give the planner locations and actual source from its authorized worker snapshot."""
    if not source_index:
        return ""
    memory = json.loads(files.get("round_memory.json", "{}"))
    parent_id = memory.get("default_parent_id")
    parent = next((p for p in source_index.get("parents", []) if p["id"] == parent_id), None)
    if not parent:
        return ""
    name = parent["path"]
    code = files.get(name)
    if code is None or hashlib.sha256(code.encode()).hexdigest() != parent["code_sha256"]:
        raise ValueError("Planning reader default parent source identity mismatch")
    lines = code.splitlines(keepends=True)
    defs = {item["name"]: item for item in parent["top_level_definitions"]}
    snippets = []
    requests = []
    for fn in ("select", "normal_search", "discover", "choose_event", "finalize", "predict"):
        if fn not in defs:
            continue
        item = defs[fn]
        start, end = item["line_start"], item["line_end"]
        through = min(end, start + 59)
        excerpt = "".join(lines[start-1:through])
        snippets.append({"definition": fn, "line_start": start, "line_end": through,
                         "definition_end": end, "content": excerpt[:3500],
                         "complete_definition": through == end and len(excerpt) <= 3500})
        requests.append({"path": name, "start_line": start, "end_line": end})
        if len(snippets) == 2:
            break
    key = "round_decisions/latest.json"
    latest = json.loads(files.get(key, "{}"))
    if latest:
        requests.append({"path": key, "pointer": "/decision"})
    return json.dumps({"default_parent_id": parent_id, "path": name, "sha256": parent["code_sha256"],
                       "excerpts": snippets, "latest_round": latest.get("round_id"),
                       "last_decision": latest.get("decision", {}).get("action"),
                       "read_example_if_needed": {"tool": "read_batch", "arguments": {"requests": requests}},
                       "instructions": "Cite exact scalar values in controller_planning_navigation. If an excerpt or decision needs more detail, send the example as a single JSON object with no trailing text. Choose the next experiment independently."},
                      ensure_ascii=True, separators=(",", ":"))


def malformed_navigation_history(raw, diagnostic):
    """Represent completed non-JSON noise by its retained audit identity in the next prompt."""
    if len(raw) < 1024 or raw.lstrip().startswith("{"):
        return raw
    record = (diagnostic or {}).get("rejected_response") or {}
    if record.get("status") != "retained_complete" or record.get("accepted_artifact") is not False:
        return raw
    digest = hashlib.sha256(raw.encode()).hexdigest()
    if record.get("sha256") != digest or record.get("path") != "diagnostics/rejected-reader/" + digest + ".txt":
        return raw
    return json.dumps({"rejected_response_sha256": digest, "retained_path": record["path"],
                       "executed": False, "reason": "No JSON action at the start of the completed response."})
