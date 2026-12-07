"""Offline rejected-research transport and graph regressions."""
import copy
import hashlib
import json
from pathlib import Path

import pytest
from bioalgo.provider import Provider, ProviderError
from bioalgo.research_history import RejectedResearchHistory, READ_TOOL
from bioalgo.research_submission import retain_rejected_research_draft
from bioalgo.worker_context import bound_worker_inputs, request_characters
from test_research_submission_budget import worker, response
from test_analysis_submission import tool_response, bound_tools


def reject(history, content):
    validation = {"accepted": False, "characters": len(content), "maximum_characters": 10499,
                  "rejected_draft": retain_rejected_research_draft(history.directory, content)}
    assert history.register(content, validation)
    return validation


def pair(content, validation, native=False, number=0):
    if native:
        return [{"type": "function_call", "name": "submit_evidence", "id": f"id{number}",
                 "call_id": f"call{number}", "arguments": json.dumps({"content": content})},
                {"type": "function_call_output", "call_id": f"call{number}", "output": json.dumps(validation)}]
    return [{"role": "assistant", "content": json.dumps({"tool": "submit_evidence", "arguments": {"content": content}})},
            {"role": "user", "content": "Tool result for submit_evidence:\n" + json.dumps(validation)}]


@pytest.mark.parametrize("native", [False, True])
def test_route_only_old_complete_rejected_payload_and_retrieve_exact_unicode(tmp_path, native):
    history = RejectedResearchHistory(tmp_path)
    old = "old S1 cited \u03b1\n" * 1100
    latest = "latest definitions and limitations S2 \n" * 350
    first, last = reject(history, old), reject(history, latest)
    task = {"role": "user", "content": "Frozen task; S1 and S2 full inspected source text"}
    inputs = [task] + pair(old, first, native, 1) + pair(latest, last, native, 2)
    original = copy.deepcopy(inputs)
    maximum = request_characters(inputs, "instructions") - len(old) // 2
    packed, observation = bound_worker_inputs(inputs, "instructions", None, tmp_path,
        max_characters=maximum, research_history=history)
    assert inputs == original and packed[0] == task and packed[-2:] == inputs[-2:]
    assert packed[2] == inputs[2] and observation["routed_rejected_research"] == 1
    assert observation["input_characters"] <= maximum
    encoded = packed[1]["arguments" if native else "content"]
    assert READ_TOOL in encoded and "read_file" not in encoded
    if native:
        assert all(packed[1][key] == inputs[1][key] for key in ("type", "id", "call_id", "name"))
    digest = first["rejected_draft"]["sha256"]
    pieces = []
    offset = 0
    while True:
        result = json.loads(history.read(digest, offset, 701))
        pieces.append(result["content"])
        offset = result["rejected_research_archive"]["next_offset"]
        if offset is None:
            break
    assert "".join(pieces) == old
    assert hashlib.sha256("".join(pieces).encode()).hexdigest() == digest
    assert not list(tmp_path.rglob("evidence.md"))


@pytest.mark.parametrize("change", ["missing", "tampered", "symlink", "directory_symlink"])
def test_registered_archive_integrity_fails_closed(tmp_path, change):
    history = RejectedResearchHistory(tmp_path)
    record = reject(history, "Original S1 rejection")["rejected_draft"]
    path = tmp_path / record["path"]
    if change == "missing":
        path.unlink()
    elif change == "tampered":
        path.write_text("Changed S1 rejection")
    elif change == "symlink":
        other = tmp_path / "external.txt"; other.write_text("Original S1 rejection")
        path.unlink(); path.symlink_to(other)
    else:
        archived = path.parent.rename(tmp_path / "moved")
        path.parent.symlink_to(archived, target_is_directory=True)
    with pytest.raises(ProviderError) as caught:
        history.read(record["sha256"])
    assert caught.value.category == "context_integrity"


@pytest.mark.parametrize("arguments", [
    {"sha256": "../secret"}, {"sha256": "0" * 64}, {"sha256": "0" * 64, "offset": -1},
    {"sha256": "0" * 64, "offset": True}, {"sha256": "0" * 64, "max_characters": 24001},
])
def test_unregistered_paths_ranges_and_boolean_offsets_are_denied(tmp_path, arguments):
    with pytest.raises(ValueError):
        RejectedResearchHistory(tmp_path).read(**arguments)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("content", ["Authorization: Bearer secret", "x" * 256001, "\ud800"])
def test_sensitive_oversize_invalid_utf8_not_registered(tmp_path, content):
    history = RejectedResearchHistory(tmp_path)
    record = retain_rejected_research_draft(tmp_path, content)
    assert not history.register(content, {"accepted": False, "rejected_draft": record})
    with pytest.raises(ValueError):
        history.read(record["sha256"])


@pytest.mark.parametrize("case", ["large_task", "large_latest", "unregistered_old", "malformed_old"])
def test_unrouteable_context_is_context_budget_not_acceptance(tmp_path, case):
    history = RejectedResearchHistory(tmp_path)
    old, latest = "old" * 5000, "latest" * 1000
    old_validation, latest_validation = reject(history, old), reject(history, latest)
    inputs = [{"role": "user", "content": "source"}] + pair(old, old_validation) + pair(latest, latest_validation)
    if case == "large_task": inputs[0]["content"] = "source" * 5000
    if case == "large_latest": inputs[-2]["content"] = json.dumps({"tool": "submit_evidence", "arguments": {"content": "x" * 20000}})
    if case == "unregistered_old": history._approved.pop(old_validation["rejected_draft"]["sha256"])
    if case == "malformed_old": inputs[1]["content"] += "trailing malformed"
    with pytest.raises(ProviderError) as caught:
        bound_worker_inputs(inputs, "original instructions", None, tmp_path, max_characters=12000, research_history=history)
    assert caught.value.category == "context_budget"
    assert not list(tmp_path.rglob("evidence.md"))


@pytest.mark.parametrize("backend", ["native", "json_action"])
def test_hash_reader_is_reachable_in_actual_graph_without_new_permissions(tmp_path, monkeypatch, backend):
    monkeypatch.setenv("LLM_API_KEY", "fixture-key")
    provider = Provider(tmp_path / "requests.jsonl", request_limit=None, max_retries=0)
    old = "S1 full draft limitations; " * 600
    digest = hashlib.sha256(old.encode()).hexdigest()
    calls = []
    def transport(payload):
        calls.append(copy.deepcopy(payload))
        names = ({item["name"] for item in payload["tools"]} if backend == "native" else
            {item["function"]["name"] for item in json.JSONDecoder().raw_decode(
                payload["instructions"].split("Available tools:\n", 1)[1])[0]})
        assert names == {"submit_evidence", READ_TOOL}
        if backend == "native": assert "tool_choice" not in payload
        if len(calls) == 1: return response(backend, old)
        if len(calls) == 2: return tool_response(backend, READ_TOOL,
            {"sha256": digest, "offset": 0, "max_characters": 24000}, "history")
        assert len(calls) == 3 and old in json.dumps(payload["input"], ensure_ascii=False)
        return response(backend, "S1 complete short synthesis with limitations.")
    monkeypatch.setattr(provider, "_transport", transport)
    with provider.role_budget("researcher", max_requests=12, timeout_seconds=600):
        result = worker(provider, backend, tmp_path / "workers", 10499)
    assert provider.request_count == 3 and len(result.artifacts) == 1
    assert Path(result.workspace, "evidence.md").read_text() == "S1 complete short synthesis with limitations."
    assert not list(Path(result.workspace).rglob("context-history"))


@pytest.mark.parametrize("backend", ["native", "json_action"])
@pytest.mark.parametrize("accept_last", [False, True])
def test_twelve_request_graph_budget_survives_lossless_old_drafts(tmp_path, monkeypatch, backend, accept_last):
    monkeypatch.setenv("LLM_API_KEY", "fixture-key")
    provider = Provider(tmp_path / "requests.jsonl", request_limit=None, max_retries=0)
    calls, drafts = [], []
    source = "Frozen S1 and S2 methods, definitions, limitations.\n" * 450
    def transport(payload):
        calls.append(copy.deepcopy(payload))
        assert len(calls) <= 12
        assert source in json.dumps(payload["input"], ensure_ascii=False).replace("\\n", "\n")
        assert request_characters(payload["input"], payload["instructions"], payload.get("tools")) <= 180000
        if drafts:
            assert drafts[-1] in json.dumps(payload["input"], ensure_ascii=False)
        if len(calls) == 12 and accept_last:
            return response(backend, "S1 S2 complete final synthesis and limitations.")
        drafts.append(f"Draft {len(calls)} S1 limitations " + "x" * 14500)
        return response(backend, drafts[-1])
    monkeypatch.setattr(provider, "_transport", transport)
    with provider.role_budget("researcher", max_requests=12, timeout_seconds=600):
        if accept_last:
            result = worker(provider, backend, tmp_path / "workers", 10499, evidence=source)
            assert len(result.artifacts) == 1
        else:
            with pytest.raises(ProviderError) as caught:
                worker(provider, backend, tmp_path / "workers", 10499, evidence=source)
            assert caught.value.category == "role_request_limit"
    assert provider.request_count == len(calls) == 12
    audit_path, = (tmp_path / "workers").rglob("tool_audit.json")
    records = json.loads(audit_path.read_text())
    assert any(record.get("routed_rejected_research", 0) for entry in records for record in entry.get("context_transport", []))
    if not accept_last: assert not list(tmp_path.rglob("evidence.md"))
    for draft in drafts:
        digest = hashlib.sha256(draft.encode()).hexdigest()
        assert (audit_path.parent / "diagnostics" / "rejected-research" / (digest + ".txt")).read_text() == draft
