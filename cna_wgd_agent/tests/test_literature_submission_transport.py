"""Independent real-worker transport fixtures; no model or scientific jobs."""
import copy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import pytest

from bioalgo.denovo_campaign import fresh_initial_design, validate_literature
from bioalgo.provider import ProviderError
from bioalgo.workers import DeepAgentsWorker
from test_analysis_submission import bound_tools, provider_for, text_response, tool_response

ROLE = "literature_researcher"
SUBMIT = "submit_literature"
ARTIFACT = "literature-review.json"
SOURCES = {"PMID:fixture1", "PMID:fixture2", "PMID:fixture3"}
MARKER = "READ_LITERATURE_EVIDENCE"
UNREAD = "RESERVE_BLOCKED_LITERATURE_MUST_NOT_BE_READ"
INITIAL = {
    "sources/index.json": json.dumps({"fixture": MARKER}),
    "sources/reading-packet.md": UNREAD + "\n",
}


def literature_document():
    return {
        "sources": [
            {
                "source_id": source,
                "algorithm": "Transport fixture " + str(index),
                "venue_context": "Fixture only; no claim about a published method.",
                "procedure": ["Read the supplied fixture."],
                "assumptions": ['Unicode 文献; quotes "quoted", slash \\, braces {}, and newline\nremain literal.'],
                "reported_evidence": ["No scientific evidence or measured performance is asserted."],
                "limitations": ["Transport verification only."],
            }
            for index, source in enumerate(sorted(SOURCES), 1)
        ],
        "synthesis": "Independent fixture for lossless literature document transport.",
    }


def action(document):
    return json.dumps({"tool": SUBMIT, "arguments": {"document": document}}, ensure_ascii=False)


def run_worker(provider, tmp_path, backend="json_action", initial=None):
    return DeepAgentsWorker(provider, backend, explicit_submission=True).run(
        ROLE, "Read the supplied frozen sources and submit the complete review.",
        tmp_path / "workers", required_artifacts=[ARTIFACT],
        initial_files=INITIAL if initial is None else initial,
    )


def diagnostics(entries):
    return [record for entry in entries for record in entry.get("reader_response_diagnostics", [])]


def assert_same_budget(provider, expected_requests):
    starts = [row for row in provider.records if row["event"] == "request_start"]
    assert len(starts) == provider.request_count == expected_requests
    assert len({row["role_budget"]["id"] for row in starts}) == 1
    assert all(row["role_budget"]["role"] == ROLE for row in starts)


def assert_saved(result, expected, initial=INITIAL):
    workspace = Path(result.workspace)
    assert json.loads((workspace / ARTIFACT).read_text(encoding="utf-8")) == expected
    assert len(list(workspace.parent.iterdir())) == 1
    assert len(result.artifacts) == 1
    assert result.artifacts[0]["path"] == str(workspace / ARTIFACT)
    assert result.artifacts[0]["sha256"] == hashlib.sha256((workspace / ARTIFACT).read_bytes()).hexdigest()
    for relative, original in initial.items():
        assert (workspace / relative).read_text(encoding="utf-8") == original


def assert_rejected_raw(workspace, diagnostic, raw):
    retained = diagnostic["rejected_response"]
    encoded = raw.encode("utf-8")
    assert retained["status"] == "retained_complete"
    assert retained["accepted_artifact"] is False
    assert retained["sha256"] == hashlib.sha256(encoded).hexdigest()
    assert retained["bytes"] == len(encoded)
    assert retained["characters"] == len(raw)
    assert retained["path"].startswith("diagnostics/rejected-reader/")
    assert (workspace / retained["path"]).read_bytes() == encoded


def submit_parameters(payload, backend):
    tools = payload["tools"] if backend == "native" else json.loads(
        payload["instructions"].split("Available tools:\n", 1)[1])
    tool = next(item.get("function", item) for item in tools
                if item.get("function", item)["name"] == SUBMIT)
    return tool["parameters"]


@pytest.mark.parametrize(("backend", "form"), [
    ("json_action", "document"), ("json_action", "content"), ("native", "content"),
])
def test_literature_submission_roundtrip_and_bound_schemas(tmp_path, monkeypatch, backend, form):
    provider = provider_for(tmp_path, monkeypatch)
    expected = literature_document()
    calls = []

    def transport(payload):
        calls.append(copy.deepcopy(payload))
        assert not list((tmp_path / "workers").rglob(ARTIFACT))
        names = bound_tools(payload, backend)
        assert SUBMIT in names
        assert not ({"write_file", "edit_file", "execute", "execute_code"} & names)
        parameters = submit_parameters(payload, backend)
        assert set(parameters["properties"]) == ({"document", "content"} if backend == "json_action" else {"content"})
        if backend == "json_action":
            assert parameters["oneOf"]
            document_schema = parameters["$defs"]["LiteratureDocument"]
            assert {"sources", "synthesis"} <= set(document_schema["required"])
            assert document_schema["properties"]["sources"]["minItems"] == 3
        value = expected if form == "document" else json.dumps(expected, ensure_ascii=False)
        return tool_response(backend, SUBMIT, {form: value}, "submit")

    monkeypatch.setattr(provider, "_transport", transport)
    with provider.role_budget(ROLE, max_requests=16, timeout_seconds=600):
        result = run_worker(provider, tmp_path, backend)
    assert_saved(result, expected)
    assert validate_literature(expected, SOURCES) == expected
    assert result.audit["requests_used"] == len(calls) == 1
    assert_same_budget(provider, 1)


def test_missing_outer_brace_is_retained_then_model_corrects_in_same_session(tmp_path, monkeypatch):
    provider = provider_for(tmp_path, monkeypatch)
    expected = literature_document()
    malformed = action(expected)[:-1]
    calls = []

    def transport(payload):
        calls.append(copy.deepcopy(payload))
        assert not list((tmp_path / "workers").rglob(ARTIFACT))
        if len(calls) == 1:
            return tool_response("json_action", "read_json",
                                 {"path": "sources/index.json", "pointer": "/fixture"}, "read")
        assert MARKER in json.dumps(payload["input"])
        assert bound_tools(payload, "json_action") == {SUBMIT}
        if len(calls) == 2:
            return text_response(malformed)
        assert len(calls) == 3
        assert malformed in [item.get("content") for item in payload["input"]]
        assert "expected_comma" in json.dumps(payload["input"])
        return text_response(action(expected))

    monkeypatch.setattr(provider, "_transport", transport)
    with provider.role_budget(ROLE, max_requests=3, timeout_seconds=600):
        result = run_worker(provider, tmp_path)
    assert_saved(result, expected)
    assert_same_budget(provider, 3)
    entries = result.audit["effective_model_bindings"]
    records = diagnostics(entries)
    assert [row["accepted"] for row in records] == ["read_tools", False, "submission"]
    assert records[1]["parse_outcome"] == "json_decode_error"
    assert_rejected_raw(Path(result.workspace), records[1], malformed)
    reserve = [row for entry in entries for row in entry.get("submission_reserve", [])]
    assert [row["remaining_requests"] for row in reserve] == [3, 2, 1]
    assert [row["forced_submission"] for row in reserve] == [False, True, True]


STRICT_BAD_ACTIONS = [
    '{"tool":"submit_literature","arguments":{"document":{}}',
    '{"tool":"submit_literature","tool":"submit_literature","arguments":{"document":{}}}',
    '{"tool":"submit_literature","arguments":{"document":{"sources":[{"source_id":"a","source_id":"b"}]}}}',
    *['{"tool":"submit_literature","arguments":{"document":{"value":' + value + '}}}'
      for value in ("NaN", "Infinity", "-Infinity", "1e999")],
    'prose {"tool":"submit_literature","arguments":{"document":{}}}',
]


@pytest.mark.parametrize("raw", STRICT_BAD_ACTIONS, ids=[
    "missing_brace", "duplicate_outer", "duplicate_nested", "nan", "infinity",
    "negative_infinity", "overflow_float", "prose",
])
def test_strict_raw_rejection_never_saves_or_repairs_bad_document(tmp_path, monkeypatch, raw):
    provider = provider_for(tmp_path, monkeypatch)
    calls = []

    def transport(payload):
        calls.append(copy.deepcopy(payload))
        assert len(calls) <= 2
        assert bound_tools(payload, "json_action") == {SUBMIT}
        return text_response(raw)

    monkeypatch.setattr(provider, "_transport", transport)
    with provider.role_budget(ROLE, max_requests=2, timeout_seconds=600):
        with pytest.raises(ProviderError) as caught:
            run_worker(provider, tmp_path)
    assert caught.value.category == "role_request_limit"
    assert_same_budget(provider, 2)
    workspaces = list((tmp_path / "workers").iterdir())
    assert len(workspaces) == 1
    workspace = workspaces[0]
    assert not (workspace / ARTIFACT).exists()
    assert not (workspace / "worker_result.json").exists()
    entries = json.loads((workspace / "tool_audit.json").read_text())
    records = diagnostics(entries)
    assert len(records) == 2
    for record in records:
        assert record["accepted"] is False
        assert record["parse_outcome"] in {"json_decode_error", "strict_json_or_action_rejection"}
        assert_rejected_raw(workspace, record, raw)


@pytest.mark.parametrize("backend", ["json_action", "native"])
def test_last_three_request_reserve_blocks_reads_without_resetting_evidence(tmp_path, monkeypatch, backend):
    provider = provider_for(tmp_path, monkeypatch)
    expected = literature_document()
    calls = []

    def transport(payload):
        calls.append(copy.deepcopy(payload))
        index = len(calls)
        assert not list((tmp_path / "workers").rglob(ARTIFACT))
        if index == 1:
            assert "read_file" in bound_tools(payload, backend)
            return tool_response(backend, "read_file", {"file_path": "/sources/index.json"}, "read-" + str(index))
        assert bound_tools(payload, backend) == {SUBMIT}
        assert "SUBMISSION RESERVE:" in payload["instructions"]
        assert MARKER in json.dumps(payload["input"])
        if backend == "native":
            assert payload["tool_choice"] == {"type": "function", "name": SUBMIT}
        if index in (2, 3):
            return tool_response(backend, "read_file",
                                 {"file_path": "/sources/reading-packet.md"}, "blocked-read")
        assert index == 4
        assert UNREAD not in json.dumps(payload["input"])
        arguments = {"document": expected} if backend == "json_action" else {"content": json.dumps(expected)}
        return tool_response(backend, SUBMIT, arguments, "submit")

    monkeypatch.setattr(provider, "_transport", transport)
    with provider.role_budget(ROLE, max_requests=4, timeout_seconds=600):
        result = run_worker(provider, tmp_path, backend)
    assert_saved(result, expected)
    assert_same_budget(provider, 4)
    entries = result.audit["effective_model_bindings"]
    reserve = [row for entry in entries for row in entry.get("submission_reserve", [])]
    assert [row["remaining_requests"] for row in reserve] == [4, 3, 2, 1]
    assert [row["forced_submission"] for row in reserve] == [False, True, True, True]
    assert sum(entry.get("returned_tools", []).count("read_file") for entry in entries) == 1


def test_unknown_completion_is_not_replayed_or_accepted(tmp_path, monkeypatch):
    provider = provider_for(tmp_path, monkeypatch)
    calls = []

    def transport(payload):
        calls.append(copy.deepcopy(payload))
        raise ProviderError("unknown_completion", "Fixture transport outcome unknown",
                            diagnostic={"phase": "transport"})

    monkeypatch.setattr(provider, "_transport", transport)
    with provider.role_budget(ROLE, max_requests=16, timeout_seconds=600):
        with pytest.raises(ProviderError) as caught:
            run_worker(provider, tmp_path)
    assert caught.value.category == "unknown_completion"
    assert_same_budget(provider, 1)
    assert len(calls) == 1
    assert not list((tmp_path / "workers").rglob(ARTIFACT))
    assert not list((tmp_path / "workers").rglob("worker_result.json"))


def test_fresh_controller_still_rejects_unfrozen_source_before_design(tmp_path, monkeypatch):
    provider = provider_for(tmp_path, monkeypatch)
    expected = literature_document()
    expected["sources"][0]["source_id"] = "UNFROZEN"
    monkeypatch.setattr(provider, "_transport",
                        lambda payload: text_response(action(expected)))
    stages = []
    saved_results = []
    frozen = copy.deepcopy(INITIAL)
    source_ids = set(SOURCES)

    def model_stage(name, role, prompt, artifacts, **kwargs):
        stages.append((name, role))
        assert name == "denovo-literature" and role == ROLE
        assert artifacts == [ARTIFACT]
        assert kwargs["initial"] == frozen
        with provider.role_budget(ROLE, max_requests=16, timeout_seconds=600):
            result = run_worker(provider, tmp_path, initial=kwargs["initial"])
        saved_results.append(result)
        kwargs["validator"](asdict(result))
        pytest.fail("Unfrozen source must fail the actual controller validator.")

    with pytest.raises(ValueError, match="Unknown or duplicate literature source identity"):
        fresh_initial_design(
            model_stage, contract={}, context={}, source_files=frozen,
            source_ids=source_ids, brief="Transport fixture only.",
            validate_review=lambda *args, **kwargs: pytest.fail("Review must not start."),
            review_attempts=1,
        )
    assert stages == [("denovo-literature", ROLE)]
    assert frozen == INITIAL and source_ids == SOURCES
    assert len(saved_results) == 1
    assert_saved(saved_results[0], expected)
    assert_same_budget(provider, 1)

def test_early_bad_read_can_read_required_sources_before_submission_reserve(tmp_path, monkeypatch):
    provider = provider_for(tmp_path, monkeypatch)
    expected = literature_document()
    malformed = '{"tool":"read_json","arguments":{"path":"sources/index.json","pointer":"/fixture"}'
    calls = []

    def transport(payload):
        calls.append(copy.deepcopy(payload))
        assert not list((tmp_path / "workers").rglob(ARTIFACT))
        assert {"read_json", SUBMIT} <= bound_tools(payload, "json_action")
        assert "SUBMISSION RESERVE:" not in payload["instructions"]
        if len(calls) == 1:
            return text_response(malformed)
        if len(calls) == 2:
            assert "Continue reading required frozen evidence" in payload["input"][-1]["content"]
            assert "full actual tool schemas in the current PROTOCOL" in payload["input"][-1]["content"]
            return tool_response("json_action", "read_json",
                                 {"path": "sources/index.json", "pointer": "/fixture"}, "read-after-error")
        assert len(calls) == 3
        assert MARKER in json.dumps(payload["input"])
        return text_response(action(expected))

    monkeypatch.setattr(provider, "_transport", transport)
    with provider.role_budget(ROLE, max_requests=16, timeout_seconds=600):
        result = run_worker(provider, tmp_path)
    assert_saved(result, expected)
    assert_same_budget(provider, 3)
    entries = result.audit["effective_model_bindings"]
    records = diagnostics(entries)
    assert [row["accepted"] for row in records] == [False, "read_tools", "submission"]
    assert_rejected_raw(Path(result.workspace), records[0], malformed)
    assert sum(entry.get("returned_tools", []).count("read_json") for entry in entries) == 1
    assert not any(row["forced_submission"]
                   for entry in entries for row in entry.get("submission_reserve", []))