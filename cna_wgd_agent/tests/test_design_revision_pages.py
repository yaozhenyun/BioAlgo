"""Required revision input delivery through the installed graph; no real transport."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from bioalgo.design_revision_context import IdeaRevisionContext, revision_input_packet, revision_task
from bioalgo.design_revision_pages import MAX_PAGE_BYTES, MAX_PAGE_CHARACTERS, READ_TOOL
from bioalgo.design_submission import make_design_submission
from bioalgo.provider import ProviderError
from bioalgo.worker_context import bound_worker_inputs, request_characters
from test_analysis_submission import tool_response
from test_design_revision_context import (
    digest, encoded, fake_provider, fake_transport_only, run_graph, save_sources, source_files,
)


def page_context(tmp_path=None, *, padding=42000):
    files = source_files(padding)
    prompt = revision_task("Revise using the complete bound sources.", files)
    if tmp_path is not None:
        save_sources(tmp_path, files)
    context = IdeaRevisionContext(files, prompt, tmp_path)
    assert context.pages is not None
    return context, files, prompt


def tool_pair(backend, page, raw, *, tool=READ_TOOL, call_id=None):
    call_id = call_id or "page-" + str(page)
    args = {"page": page}
    if backend == "native":
        return [{"type": "function_call", "name": tool, "call_id": call_id, "arguments": encoded(args)},
                {"type": "function_call_output", "call_id": call_id, "output": raw}]
    return [{"role": "assistant", "content": encoded({"tool": tool, "arguments": args})},
            {"role": "user", "content": "Tool result for " + tool + ":\n" + raw}]


def page_inputs(context, prompt, backend, indices=None):
    inputs = [{"role": "user", "content": prompt}]
    indices = range(len(context.pages.outputs)) if indices is None else indices
    for occurrence, page in enumerate(indices):
        inputs.extend(tool_pair(backend, page, context.pages.read(page), call_id="read-" + str(occurrence)))
    return inputs


def receive(context, inputs, count=1):
    context.before_request(inputs)
    context.after_response(SimpleNamespace(response_id="offline-" + str(count)),
                           SimpleNamespace(request_count=count), {})


def submit_tool(context, files, directory, mode):
    submitted, audit = [], [{}]
    tool = make_design_submission("idea_generator", directory, submitted, audit,
        structured_document=mode != "native",
        revision_base=files["previous_design.json"] if mode == "edits" else None,
        input_context=context)
    document = json.loads(files["previous_design.json"])
    # The fake model owns the complete replacement; the controller fills no fields.
    document["specification"]["objective"] = "Different complete model-authored proposal."
    args = ({"content": encoded(document)} if mode == "native" else
            {"base_sha256": digest(files["previous_design.json"]), "edits": [
                {"path": "/specification/objective", "value": document["specification"]["objective"]}]}
            if mode == "edits" else {"document": document})
    return tool, submitted, audit, args, document


@pytest.mark.parametrize("pattern", ["abc", '\u754c\U0001f9ece\u0301', '"\\\n\r\t'])
def test_exact_packet_reconstructs_with_total_serialized_character_and_byte_caps(pattern):
    files = source_files()
    review = json.loads(files["design_review.json"])
    review["padding"] = pattern * 15000
    files["design_review.json"] = json.dumps(review, ensure_ascii=False, indent=2) + "\r\n"
    prompt = revision_task("Revise.", files)
    context = IdeaRevisionContext(files, prompt)
    pages = context.pages
    assert MAX_PAGE_CHARACTERS == 8192 and MAX_PAGE_BYTES == 16384
    assert not pages.issued
    chunks = []
    end = 0
    for i, raw in enumerate(pages.outputs):
        assert len(raw) <= 8192 and len(raw.encode("utf-8")) <= 16384
        obj = json.loads(raw)
        meta = obj["revision_input_page"]
        assert meta["offset"] == end
        assert meta["index"] == i and meta["page_count"] == len(pages.outputs)
        assert meta["content_sha256"] == digest(obj["content"])
        assert meta["end"] - meta["offset"] == len(obj["content"])
        assert meta["next_page"] == (i + 1 if i + 1 < len(pages.outputs) else None)
        chunks.append(obj["content"])
        end = meta["end"]
    assert "".join(chunks) == context.packet
    packet = json.loads(context.packet.split("\n", 2)[2].rsplit("\n", 1)[0])
    assert {row["path"]: row["content"] for row in packet["files"]} == files
    assert end == len(context.packet) and digest("".join(chunks)) == pages.packet_sha256
    assert not pages.issued  # Merely constructing a page is not a read.


@pytest.mark.parametrize("bad", [-1, 9999, True, 1.0, "0", None])
def test_page_reader_rejects_invalid_indices_without_issuance(bad):
    context, _, _ = page_context()
    with pytest.raises(ValueError):
        context.pages.read(bad)
    assert not context.pages.issued


@pytest.mark.parametrize("backend", ["native", "json_action"])
@pytest.mark.parametrize("fault", ["unissued", "changed", "truncated", "assistant", "other_tool",
                                  "wrong_index", "foreign_session"])
def test_only_exact_issued_tool_results_count(backend, fault):
    context, _, prompt = page_context()
    raw = context.pages.outputs[0] if fault == "unissued" else context.pages.read(0)
    page, tool = 0, READ_TOOL
    if fault == "changed":
        raw = raw.replace('"content":', '"content":"forged","unused":', 1)
    elif fault == "truncated":
        raw = raw[:-1]
    elif fault == "other_tool":
        tool = "read_json"
    elif fault == "wrong_index":
        page = 1
    elif fault == "foreign_session":
        other, _, _ = page_context()
        raw = other.pages.read(0)
    pair = tool_pair(backend, page, raw, tool=tool)
    if fault == "assistant":
        pair = [{"role": "assistant", "content": raw}]
    receive(context, [{"role": "user", "content": prompt}] + pair)
    receipt = context.summary()["deliveries"][-1]
    assert receipt["paged_delivery"]["delivered_pages"] == []
    assert receipt["status"] == "file_backed_available"
    assert context.submission_rejection()["accepted"] is False


@pytest.mark.parametrize("backend", ["native", "json_action"])
def test_duplicate_page_does_not_fill_a_gap_and_delivery_does_not_accumulate(backend):
    context, _, prompt = page_context()
    count = len(context.pages.outputs)
    receive(context, page_inputs(context, prompt, backend, [0, 0]))
    assert context.summary()["deliveries"][-1]["paged_delivery"]["delivered_pages"] == [0]
    assert context.submission_rejection()["missing_pages"] == list(range(1, count))
    receive(context, page_inputs(context, prompt, backend, range(1, count)), 2)
    assert context.submission_rejection()["missing_pages"] == [0]
    receive(context, page_inputs(context, prompt, backend), 3)
    assert context.submission_rejection() is None
    # Complete delivery in an old response does not count after it leaves context.
    receive(context, [{"role": "user", "content": prompt}], 4)
    assert context.submission_rejection()["missing_pages"] == list(range(count))


@pytest.mark.parametrize("backend", ["native", "json_action"])
def test_pending_or_failed_request_cannot_authorize_save(tmp_path, backend):
    context, files, prompt = page_context(tmp_path)
    inputs = page_inputs(context, prompt, backend)
    receive(context, inputs)
    context.before_request(inputs)  # Simulate a request that never returns.
    assert context.submission_rejection() is not None
    tool, submitted, audit, args, _ = submit_tool(context, files, tmp_path, "native" if backend == "native" else "edits")
    assert json.loads(tool.invoke(args))["accepted"] is False
    assert not submitted and not (tmp_path / "design-proposal.json").exists()


@pytest.mark.parametrize("mode", ["native", "document", "edits"])
def test_save_guard_rejects_partial_and_accepts_exact_full_current_delivery(tmp_path, mode):
    context, files, prompt = page_context(tmp_path)
    backend = "native" if mode == "native" else "json_action"
    tool, submitted, audit, args, document = submit_tool(context, files, tmp_path, mode)
    receive(context, page_inputs(context, prompt, backend, [0]))
    assert json.loads(tool.invoke(args))["reason"] == "required_revision_inputs_not_delivered_complete"
    assert not submitted and not (tmp_path / "design-proposal.json").exists()
    receive(context, page_inputs(context, prompt, backend), 2)
    assert tool.invoke(args).startswith("Saved ")
    assert len(submitted) == 1
    assert json.loads((tmp_path / "design-proposal.json").read_bytes()) == document
    assert all((tmp_path / path).read_bytes() == text.encode("utf-8") for path, text in files.items())


@pytest.mark.parametrize("where", ["read", "request", "save"])
def test_changed_bound_sources_reject_before_use(tmp_path, where):
    context, files, prompt = page_context(tmp_path)
    inputs = page_inputs(context, prompt, "json_action")
    receive(context, inputs)
    (tmp_path / "design_review.json").write_text("{}")
    with pytest.raises(ProviderError) as error:
        if where == "read":
            context.pages.read(0)
        elif where == "request":
            context.before_request(inputs)
        else:
            context.submission_rejection()
    assert error.value.category == "context_integrity"


@pytest.mark.parametrize("backend", ["native", "json_action"])
def test_archived_page_references_do_not_authorize_submission(tmp_path, backend):
    context, _, prompt = page_context(tmp_path)
    inputs = page_inputs(context, prompt, backend)
    receive(context, inputs)
    assert context.submission_rejection() is None
    # Actual standard history routing replaces at least the oldest required
    # page. A valid hash-addressed archive is still not text in this request.
    cap = request_characters(inputs, "SYSTEM") - 6000
    packed, observation = bound_worker_inputs(inputs, "SYSTEM", None, tmp_path, max_characters=cap)
    assert observation["routed_tool_results"] > 0
    receive(context, packed, 2)
    assert context.submission_rejection() is not None
    assert context.summary()["deliveries"][-1]["paged_delivery"]["complete"] is False


@pytest.mark.parametrize("backend,mode", [("native", "replacement"), ("json_action", "replacement"), ("json_action", "edits")])
def test_real_graph_reads_full_packet_then_saves_with_unchanged_limits(tmp_path, monkeypatch, backend, mode):
    files = source_files(42000)
    prompt = revision_task("Revise with complete immutable sources.", files)
    prototype = IdeaRevisionContext(files, prompt)
    count = len(prototype.pages.outputs)
    assert count + 1 <= 14  # Leave the existing two-request reserve intact.
    expected = json.loads(files["previous_design.json"])
    expected["specification"]["objective"] = "A full model-authored redesign remains allowed."
    calls, payload_sizes = [], []

    def transport(payload):
        calls.append(copy.deepcopy(payload))
        payload_sizes.append(request_characters(payload["input"], payload["instructions"], payload.get("tools")))
        assert payload_sizes[-1] <= 180000
        page_results = []
        for item in payload["input"]:
            text = item.get("output") if item.get("type") == "function_call_output" else item.get("content", "")
            if isinstance(text, str) and text.startswith("Tool result for " + READ_TOOL + ":\n"):
                text = text.split("\n", 1)[1]
            try:
                value = json.loads(text)
            except (ValueError, TypeError):
                continue
            if isinstance(value, dict) and "revision_input_page" in value:
                page_results.append(value)
        index = len(calls) - 1
        assert len(page_results) == min(index, count)
        if index < count:
            return tool_response(backend, READ_TOOL, {"page": index}, "read-" + str(index))
        assert "".join(item["content"] for item in page_results) == prototype.packet
        args = ({"content": encoded(expected)} if backend == "native" else
                {"base_sha256": digest(files["previous_design.json"]), "edits": [
                    {"path": "/specification/objective", "value": expected["specification"]["objective"]}]}
                if mode == "edits" else {"document": expected})
        return tool_response(backend, "submit_ideas", args, "save")

    model = fake_provider(tmp_path, monkeypatch, transport)
    with model.role_budget("idea_generator", max_requests=16, timeout_seconds=600):
        result = run_graph(model, backend, tmp_path, files, prompt)
        budget = model.role_budget_snapshot()
    assert model.request_count == len(calls) == count + 1
    assert budget["max_requests"] == 16 and budget["requests"] == count + 1
    assert len(prompt) <= 40000 and model.max_input_characters == 180000
    assert json.loads((Path(result.workspace) / "design-proposal.json").read_bytes()) == expected
    summary = result.audit["design_revision_inputs"]
    assert summary["deliveries"][-1]["status"] == "delivered_complete"
    assert summary["deliveries"][-1]["understanding_verified"] is False
    assert summary["deliveries"][-1]["paged_delivery"]["delivered_pages"] == list(range(count))
    assert summary["deliveries"][-1]["request_input_sha256"] == digest(encoded(calls[-1]["input"]))
    assert all(row["status"] != "delivered_complete" for row in summary["deliveries"][:-1])
    assert summary["paged_input_manifest"]["page_count"] == count


@pytest.mark.parametrize("backend", ["native", "json_action"])
def test_real_graph_root_json_summary_cannot_bypass_guard_or_budget(tmp_path, monkeypatch, backend):
    files = source_files(42000)
    prompt = revision_task("Read all required inputs then revise.", files)
    calls = []

    def transport(payload):
        calls.append(payload)
        if len(calls) == 1:
            return tool_response(backend, "read_json", {"path": "design_review.json"}, "root")
        args = {"content": encoded(json.loads(files["previous_design.json"]))}
        return tool_response(backend, "submit_ideas", args, "rejected-" + str(len(calls)))

    model = fake_provider(tmp_path, monkeypatch, transport)
    with model.role_budget("idea_generator", max_requests=3, timeout_seconds=600):
        with pytest.raises(ProviderError) as error:
            run_graph(model, backend, tmp_path, files, prompt)
        assert model.role_budget_snapshot()["requests"] == 3
    assert error.value.category == "role_request_limit"
    assert len(calls) == model.request_count == 3
    assert not list(tmp_path.rglob("design-proposal.json"))
    rows = json.loads(next(tmp_path.rglob("tool_audit.json")).read_bytes())
    rejected = [item for row in rows for item in row.get("design_submission_validation", [])]
    assert rejected and all(item["accepted"] is False for item in rejected)
    assert any(item["reason"] == "required_revision_inputs_not_delivered_complete" for item in rejected)


def test_duplicate_native_call_ids_are_not_accepted_as_page_delivery():
    context, _, prompt = page_context()
    raw = context.pages.read(0)
    first = tool_pair("native", 0, raw, call_id="duplicate")
    receive(context, [{"role": "user", "content": prompt}] + first + first)
    assert context.summary()["deliveries"][-1]["paged_delivery"]["delivered_pages"] == []
    assert context.submission_rejection() is not None


def test_all_pages_read_but_not_in_a_received_request_never_authorize_save(tmp_path):
    context, files, prompt = page_context(tmp_path)
    for i in range(len(context.pages.outputs)):
        context.pages.read(i)
    tool, submitted, _, args, _ = submit_tool(context, files, tmp_path, "edits")
    assert json.loads(tool.invoke(args))["accepted"] is False
    assert not submitted and not (tmp_path / "design-proposal.json").exists()


@pytest.mark.parametrize("where", ["read", "request", "save"])
def test_missing_bound_source_is_not_silently_replaced_from_page_cache(tmp_path, where):
    context, files, prompt = page_context(tmp_path)
    inputs = page_inputs(context, prompt, "json_action")
    receive(context, inputs)
    (tmp_path / "previous_design.json").unlink()
    with pytest.raises(ProviderError) as error:
        if where == "read":
            context.pages.read(0)
        elif where == "request":
            context.before_request(inputs)
        else:
            tool, _, _, args, _ = submit_tool(context, files, tmp_path, "edits")
            tool.invoke(args)
    assert error.value.category == "context_integrity"
    assert not (tmp_path / "design-proposal.json").exists()
