"""Replay only recorded malformed text through fake transport; never call a model."""
import hashlib
import json
from pathlib import Path
import pytest
from bioalgo.provider import ProviderError
from bioalgo.workers import DeepAgentsWorker
from test_analysis_submission import provider_for, text_response, tool_response, bound_tools
from test_literature_submission_transport import literature_document

FIXTURES = Path(__file__).parent / "fixtures/reader_c16"
MARKER = "READ_EVIDENCE_RETAINED"
UNREAD = "FORCED_READ_MUST_NOT_EXECUTE"


@pytest.mark.parametrize(("role", "cap", "label", "submit", "artifact"), [
    ("literature_researcher", 16, "literature", "submit_literature", "literature-review.json"),
    ("performance_analyst", 24, "analyst", "submit_analysis", "analysis.md"),
])
@pytest.mark.parametrize("correct_final", [True, False])
def test_actual_c16_failed_draft_has_one_correction_inside_original_budget(
        tmp_path, monkeypatch, role, cap, label, submit, artifact, correct_final):
    record = json.loads((FIXTURES / "manifest.json").read_text())[label]
    raw = (FIXTURES / record["path"]).read_bytes()
    assert len(raw) == record["bytes"]
    assert hashlib.sha256(raw).hexdigest() == record["sha256"]
    malformed = raw.decode()
    with pytest.raises(json.JSONDecodeError):
        json.loads(malformed)
    provider = provider_for(tmp_path, monkeypatch)
    evidence, unread = (("candidate.py", "design.md") if role == "performance_analyst"
                        else ("evidence.md", "unread.md"))
    initial = {evidence: "# " + MARKER, unread: UNREAD}
    content = ("Fixture analysis: evidence read; no scientific success asserted."
               if role == "performance_analyst" else json.dumps(literature_document()))
    calls = []
    def transport(payload):
        calls.append(payload)
        index = len(calls)
        assert index <= cap
        assert not list((tmp_path / "workers").rglob(artifact))
        if index <= cap - 3:
            assert "read_file" in bound_tools(payload, "json_action")
            return tool_response("json_action", "read_file", {"file_path": "/" + evidence}, "read-" + str(index))
        assert bound_tools(payload, "json_action") == {submit}
        assert "SUBMISSION RESERVE:" in payload["instructions"]
        assert MARKER in json.dumps(payload["input"])
        assert UNREAD not in json.dumps(payload["input"])
        if index == cap - 2:
            return tool_response("json_action", "read_file", {"file_path": "/" + unread}, "blocked-read")
        if index == cap - 1 or not correct_final:
            return text_response(malformed)
        assert index == cap
        # Correction is a separate fake model response, never a parser repair.
        return tool_response("json_action", submit, {"content": content}, "corrected-submit")
    monkeypatch.setattr(provider, "_transport", transport)
    worker = DeepAgentsWorker(provider, "json_action", explicit_submission=True)
    with provider.role_budget(role, max_requests=cap, timeout_seconds=600):
        if correct_final:
            result = worker.run(role, "Read evidence and submit.", tmp_path / "workers",
                                required_artifacts=[artifact], initial_files=initial)
            saved = (Path(result.workspace) / artifact).read_text()
            assert (saved == content if role == "performance_analyst"
                    else json.loads(saved) == json.loads(content))
        else:
            with pytest.raises(ProviderError) as caught:
                worker.run(role, "Read evidence and submit.", tmp_path / "workers",
                           required_artifacts=[artifact], initial_files=initial)
            assert caught.value.category == "role_request_limit"
    assert len(calls) == provider.request_count == cap
    starts = [r for r in provider.records if r["event"] == "request_start"]
    assert len(starts) == cap and len({r["role_budget"]["id"] for r in starts}) == 1
    assert all(r["role_budget"]["max_requests"] == cap and
               r["role_budget"]["timeout_seconds"] == 600 for r in starts)
    workspace, = (tmp_path / "workers").iterdir()
    for name, original in initial.items():
        assert (workspace / name).read_text() == original
    retained = workspace / "diagnostics/rejected-reader" / (record["sha256"] + ".txt")
    assert retained.read_bytes() == raw
    if not correct_final:
        assert not (workspace / artifact).exists()
        assert not (workspace / "worker_result.json").exists()
