"""Idea JSON format corrections preserve required reading and the final reserve."""
import copy
import json
from pathlib import Path

import pytest
from bioalgo.provider import Provider, ProviderError
from bioalgo.workers import DeepAgentsWorker
from test_analysis_submission import text_response, tool_response, bound_tools
from test_denovo_campaign import design


def test_bad_read_json_can_read_required_evidence_then_submit_document(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "fixture-key")
    provider = Provider(tmp_path / "requests.jsonl", request_limit=None, max_retries=0)
    calls = []
    expected = design()
    malformed = '{"tool":"read_json","arguments":{"path":"task_contract.json","pointer":"/id"}'
    def transport(payload):
        calls.append(copy.deepcopy(payload))
        assert {"read_json", "submit_ideas"} <= bound_tools(payload, "json_action")
        assert not list(tmp_path.rglob("design-proposal.json"))
        if len(calls) == 1:
            return text_response(malformed)
        if len(calls) == 2:
            correction = payload["input"][-1]["content"]
            assert "expected_comma" in correction and '"position"' in correction
            assert "Continue reading required frozen evidence" in correction
            assert "full actual tool schemas in the current PROTOCOL" in correction
            assert "IdeaDocument" in payload["instructions"]
            assert "alternatives" in payload["instructions"] and "specification" in payload["instructions"]
            return tool_response("json_action", "read_json", {"path": "task_contract.json", "pointer": "/id"}, "contract")
        if len(calls) == 3:
            assert "CONTRACT_ACTUALLY_READ" in json.dumps(payload["input"])
            return tool_response("json_action", "read_json", {"path": "literature-review.json", "pointer": "/id"}, "literature")
        assert len(calls) == 4
        assert "CONTRACT_ACTUALLY_READ" in json.dumps(payload["input"])
        assert "LITERATURE_ACTUALLY_READ" in json.dumps(payload["input"])
        return tool_response("json_action", "submit_ideas", {"document": expected}, "submit")
    monkeypatch.setattr(provider, "_transport", transport)
    with provider.role_budget("idea_generator", max_requests=16, timeout_seconds=600):
        result = DeepAgentsWorker(provider, "json_action", explicit_submission=True).run(
            "idea_generator", "Read both required frozen inputs and submit the complete design.", tmp_path / "workers",
            required_artifacts=["design-proposal.json"], initial_files={
                "task_contract.json": '{"id":"CONTRACT_ACTUALLY_READ"}',
                "literature-review.json": '{"id":"LITERATURE_ACTUALLY_READ"}'})
    assert json.loads(Path(result.workspace, "design-proposal.json").read_text()) == expected
    assert provider.request_count == 4
    entries = result.audit["effective_model_bindings"]
    records = [r for entry in entries for r in entry.get("reader_response_diagnostics", [])]
    assert [r["accepted"] for r in records] == [False, "read_tools", "read_tools", "submission"]
    assert records[0]["parse_outcome"] == "json_decode_error"
    assert all(not r["forced_submission"] for entry in entries for r in entry.get("submission_reserve", []))
    assert len({r["role_budget"]["id"] for r in provider.records if r["event"] == "request_start"}) == 1


@pytest.mark.parametrize("response_kind", ["unknown", "duplicate", "nonfinite"])
def test_strict_bad_output_never_becomes_artifact_or_unbounded_request(tmp_path, monkeypatch, response_kind):
    monkeypatch.setenv("LLM_API_KEY", "fixture-key")
    provider = Provider(tmp_path / "requests.jsonl", request_limit=None, max_retries=0)
    calls = []
    def transport(payload):
        calls.append(copy.deepcopy(payload))
        assert len(calls) <= (1 if response_kind == "unknown" else 2)
        if response_kind == "unknown":
            raise ProviderError("unknown_completion", "Fixture unknown", diagnostic={"phase": "transport"})
        assert bound_tools(payload, "json_action") == {"submit_ideas"}
        if response_kind == "duplicate":
            return text_response('{"tool":"submit_ideas","tool":"submit_ideas","arguments":{"content":"{}"}}')
        return text_response('{"tool":"submit_ideas","arguments":{"document":{"value":NaN}}}')
    monkeypatch.setattr(provider, "_transport", transport)
    with provider.role_budget("idea_generator", max_requests=2, timeout_seconds=60):
        with pytest.raises(ProviderError) as caught:
            DeepAgentsWorker(provider, "json_action", explicit_submission=True).run(
                "idea_generator", "Submit the design", tmp_path / "workers",
                required_artifacts=["design-proposal.json"], initial_files={"task_contract.json": "{}"})
    assert caught.value.category == ("unknown_completion" if response_kind == "unknown" else "role_request_limit")
    assert provider.request_count == (1 if response_kind == "unknown" else 2)
    assert not list(tmp_path.rglob("design-proposal.json"))
