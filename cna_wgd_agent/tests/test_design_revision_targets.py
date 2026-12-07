"""Offline revision target selection: numbered labels are not JSON array indices."""
import copy
import hashlib
import json

import pytest

from bioalgo.design_submission import idea_submission_instruction, idea_submission_correction
from test_idea_revision_submission import arguments, design, encoded, revision_tool


def numbered_design():
    base = design()
    base["specification"]["algorithm_steps"] = [
        "1. read supplied data", "2. normalize", "3. aggregate", "4. infer", "5. report"]
    return base


def test_prompt_and_schema_explain_positions_and_optional_old_value(tmp_path):
    tool, _, _, text = revision_tool(tmp_path)
    for prompt in [tool.description, idea_submission_instruction(True, "a" * 64),
                   idea_submission_correction(True, "a" * 64)]:
        assert "zero-based" in prompt
        assert '/items/0 targets "1. first" and /items/1 targets "2. second"' in prompt
        assert "expected_old_value" in prompt
        assert "previews may be truncated" in prompt
        assert "same role budget" in prompt or "original design schema" in prompt
    edit_schema = tool.args_schema.model_json_schema()["$defs"]["RevisionEdit"]
    assert set(edit_schema["required"]) == {"path", "value"}
    assert set(edit_schema["properties"]) == {"path", "value", "expected_old_value"}
    assert "zero-based" in edit_schema["properties"]["path"]["description"]
    assert "omitted" in edit_schema["properties"]["expected_old_value"]["description"].lower()
    assert "expected_old_value" not in idea_submission_instruction(True)
    assert idea_submission_instruction(False, "a" * 64) == idea_submission_instruction(False)


def test_c12_shaped_wrong_numbered_target_is_atomic_then_model_corrects_path(tmp_path):
    base = numbered_design()
    tool, submitted, audit, text = revision_tool(tmp_path, encoded(base))
    edits = [
        {"path": "/selected_id", "value": "2"},
        {"path": "/specification/algorithm_steps/1", "expected_old_value": base["specification"]["algorithm_steps"][0],
         "value": "1. revised read of supplied data"}]
    before_edits = copy.deepcopy(edits)
    result = json.loads(tool.invoke(arguments(text, edits)))
    assert result["accepted"] is False and result["edit_index"] == 1
    assert result["edit_indexing"] == "zero_based"
    assert result["reason"].endswith("expected_old_value_mismatch")
    target = result["target_context"]
    assert target["resolved_target"]["pointer"] == "/specification/algorithm_steps/1"
    assert target["current_value"]["json_preview"] == '\"2. normalize\"'
    assert target["current_value"]["preview_truncated"] is False
    assert not submitted and not (tmp_path / "design-proposal.json").exists()
    assert edits == before_edits and base == numbered_design()
    # Only the model-authored corrected index changes. No controller renumbering.
    edits[1]["path"] = "/specification/algorithm_steps/0"
    tool.invoke(arguments(text, edits))
    saved = json.loads((tmp_path / "design-proposal.json").read_text())
    assert saved["selected_id"] == "2"
    assert saved["specification"]["algorithm_steps"] == [
        "1. revised read of supplied data", *base["specification"]["algorithm_steps"][1:]]
    assert [v["accepted"] for v in audit[-1]["design_submission_validation"]] == [False, True]
    normalized_edits = [{"path": edit["path"], "value": edit["value"],
                         **({"expected_old_value": edit["expected_old_value"]} if "expected_old_value" in edit else {})}
                        for edit in edits]
    assert audit[-1]["design_revision"][0]["edits_sha256"] == hashlib.sha256(encoded(normalized_edits).encode()).hexdigest()


def test_unguarded_revision_never_infers_target_from_printed_label(tmp_path):
    base = numbered_design()
    tool, _, _, text = revision_tool(tmp_path, encoded(base))
    tool.invoke(arguments(text, [{"path": "/specification/algorithm_steps/1", "value": "1. literal model replacement"}]))
    saved = json.loads((tmp_path / "design-proposal.json").read_text())
    assert saved["specification"]["algorithm_steps"][:2] == ["1. read supplied data", "1. literal model replacement"]
    assert saved["specification"]["algorithm_steps"][2:] == base["specification"]["algorithm_steps"][2:]


@pytest.mark.parametrize("index,reason", [("5", "array_index_out_of_range"), ("01", "noncanonical_array_index"),
    ("-", "noncanonical_array_index"), ("999999999999999999999999", "array_index_out_of_range")])
def test_failed_array_pointer_reports_existing_zero_based_range_not_new_value(tmp_path, index, reason):
    tool, submitted, audit, text = revision_tool(tmp_path, encoded(numbered_design()))
    response = tool.invoke(arguments(text, [{"path": "/specification/algorithm_steps/" + index,
        "value": "PRIVATE_REPLACEMENT"}]))
    result = json.loads(response)
    assert result["accepted"] is False and result["reason"].endswith(reason)
    assert result["edit_index"] == 0 and "PRIVATE_REPLACEMENT" not in response
    context = result["target_context"]
    assert context["failed_token_index"] == 2
    assert context["resolved_target"]["pointer"] == "/specification/algorithm_steps"
    assert context["array_length"] == 5 and context["valid_index_min"] == 0 and context["valid_index_max"] == 4
    assert context["existing_targets_omitted"] == 1
    assert [v["pointer"] for v in context["existing_targets"]] == ["/specification/algorithm_steps/" + str(i) for i in range(4)]
    assert context["existing_targets"][0]["json_preview"] == '\"1. read supplied data\"'
    assert audit[-1]["design_submission_validation"][-1] == result
    assert not submitted and not list(tmp_path.iterdir())


@pytest.mark.parametrize("path,reason", [("/extra/PRIVATE_BAD_KEY", "pointer_does_not_exist"),
    ("/selected_id/PRIVATE_BAD_KEY", "pointer_crosses_scalar"), ("/extra/PRIVATE_BAD_KEY~2", "invalid_pointer_escape")])
def test_failure_context_does_not_echo_unknown_path_expected_value_or_replacement(tmp_path, path, reason):
    tool, submitted, _, text = revision_tool(tmp_path)
    response = tool.invoke(arguments(text, [{"path": path, "value": "PRIVATE_REPLACEMENT", "expected_old_value": "PRIVATE_EXPECTED"}]))
    result = json.loads(response)
    assert result["accepted"] is False and result["reason"].endswith(reason)
    assert result["edit_index"] == 0
    for forbidden in ("PRIVATE_BAD_KEY", "PRIVATE_REPLACEMENT", "PRIVATE_EXPECTED"):
        assert forbidden not in response
    assert not submitted and not list(tmp_path.iterdir())


def test_guard_mismatch_with_escaped_pointer_reports_exact_existing_target(tmp_path):
    tool, _, _, text = revision_tool(tmp_path)
    pointer = "/extra/a~1b/~0key"
    response = json.loads(tool.invoke(arguments(text, [{"path": pointer, "value": "changed", "expected_old_value": "wrong"}])))
    identity = response["target_context"]["resolved_target"]
    assert identity == {"pointer": pointer, "pointer_truncated": False,
                        "pointer_sha256": hashlib.sha256(pointer.encode()).hexdigest()}
    assert response["target_context"]["current_value"]["json_preview"] == '\"original\"'


@pytest.mark.parametrize("current,expected,accepted", [
    (None, None, True), ("x", None, False), (True, 1, False), (1, True, False), (1, 1.0, False),
    ([1, {"b": None, "a": "x"}], [1, {"a": "x", "b": None}], True),
    ([1, 2], [2, 1], False), ({"a": 1}, {"a": True}, False),
])
def test_old_value_is_exact_type_sensitive_json_with_unordered_object_keys(tmp_path, current, expected, accepted):
    base = design()
    base["extra"]["nullable"] = current
    tool, submitted, _, text = revision_tool(tmp_path, encoded(base))
    response = tool.invoke(arguments(text, [{"path": "/extra/nullable", "value": "replacement", "expected_old_value": expected}]))
    assert bool(submitted) is accepted
    if accepted:
        assert json.loads((tmp_path / "design-proposal.json").read_text())["extra"]["nullable"] == "replacement"
    else:
        assert json.loads(response)["reason"].endswith("expected_old_value_mismatch")
        assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), (1, 2), {1: "x"}, {"nested": [float("inf")]}])
def test_optional_old_value_is_strict_finite_json(tmp_path, bad):
    tool, submitted, _, text = revision_tool(tmp_path)
    response = json.loads(tool.invoke(arguments(text, [{"path": "/extra/nullable", "value": "new", "expected_old_value": bad}])))
    assert response["accepted"] is False and response["validation_stage"] == "revision_arguments"
    assert any(v["loc"] == ["edits", 0, "expected_old_value"] for v in response["errors"])
    assert not submitted and not list(tmp_path.iterdir())


def test_guard_does_not_bypass_complete_document_schema(tmp_path):
    tool, submitted, _, text = revision_tool(tmp_path)
    response = json.loads(tool.invoke(arguments(text, [{"path": "/selected_id", "value": "absent", "expected_old_value": "1"}])))
    assert response["accepted"] is False
    assert response["validation_stage"] == "materialized_revision_document"
    assert not submitted and not list(tmp_path.iterdir())


def test_diagnostic_bounds_large_base_paths_and_values_without_changing_identity(tmp_path):
    base = design()
    key = "k" * 1000
    base["extra"][key] = ["x" * 2000 for _ in range(5)]
    tool, submitted, _, text = revision_tool(tmp_path, encoded(base))
    pointer = "/extra/" + key
    response = tool.invoke(arguments(text, [{"path": pointer + "/5", "value": "private"}]))
    result = json.loads(response)
    context = result["target_context"]
    assert context["resolved_target"]["pointer"] == pointer[:256]
    assert context["resolved_target"]["pointer_truncated"] is True
    assert context["resolved_target"]["pointer_sha256"] == hashlib.sha256(pointer.encode()).hexdigest()
    assert len(context["existing_targets"]) == 4
    for index, target in enumerate(context["existing_targets"]):
        full_pointer = pointer + "/" + str(index)
        assert len(target["pointer"]) == 256 and target["pointer_truncated"] is True
        assert target["pointer_sha256"] == hashlib.sha256(full_pointer.encode()).hexdigest()
        assert len(target["json_preview"]) == 160 and target["preview_truncated"] is True
    assert len(response) < 4500 and not submitted


def test_empty_array_failure_has_no_valid_index_and_does_not_append(tmp_path):
    base = design()
    base["extra"]["empty"] = []
    tool, submitted, _, text = revision_tool(tmp_path, encoded(base))
    result = json.loads(tool.invoke(arguments(text, [{"path": "/extra/empty/0", "value": "new"}])))
    context = result["target_context"]
    assert context["array_length"] == 0 and context["valid_index_min"] is None and context["valid_index_max"] is None
    assert context["existing_targets"] == [] and context["existing_targets_omitted"] == 0
    assert not submitted and not list(tmp_path.iterdir())


@pytest.mark.parametrize("request_limit", [1, 2])
def test_guard_rejection_uses_existing_role_budget_and_model_must_choose_corrected_path(tmp_path, monkeypatch, request_limit):
    import socket
    from pathlib import Path
    from bioalgo.provider import ProviderError
    from bioalgo.design_revision_context import revision_task
    from test_design_revision_context import source_files, fake_provider, run_graph
    from test_analysis_submission import tool_response

    def forbidden(*args, **kwargs):
        raise AssertionError("No network is allowed in this fake-transport test")
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setenv("LLM_API_KEY", "offline-fixture-key")
    monkeypatch.setenv("LLM_BASE_URL", "https://offline.invalid/v1")
    monkeypatch.setenv("LLM_MODEL", "fixture")
    files = source_files()
    base = numbered_design()
    files["previous_design.json"] = encoded(base)
    original_files = copy.deepcopy(files)
    calls = []

    def transport(payload):
        calls.append(payload)
        assert len(calls) <= request_limit
        if len(calls) == 2:
            assert "expected_old_value_mismatch" in json.dumps(payload)
            assert "2. normalize" in json.dumps(payload)
        edit = {"path": "/specification/algorithm_steps/" + ("1" if len(calls) == 1 else "0"),
                "value": "1. model corrected target", "expected_old_value": base["specification"]["algorithm_steps"][0]}
        return tool_response("json_action", "submit_ideas", arguments(files["previous_design.json"], [edit]))

    provider = fake_provider(tmp_path, monkeypatch, transport)
    with provider.role_budget("idea_generator", max_requests=request_limit, timeout_seconds=60):
        if request_limit == 1:
            with pytest.raises(ProviderError):
                run_graph(provider, "json_action", tmp_path, files, revision_task("Revise the supplied design.", files))
            assert not list(tmp_path.rglob("design-proposal.json"))
        else:
            result = run_graph(provider, "json_action", tmp_path, files, revision_task("Revise the supplied design.", files))
            saved = json.loads((Path(result.workspace) / "design-proposal.json").read_text())
            assert saved["specification"]["algorithm_steps"] == ["1. model corrected target", *base["specification"]["algorithm_steps"][1:]]
            assert result.audit["requests_used"] == request_limit
        assert provider.role_budget_snapshot()["requests"] == request_limit
    assert provider.request_count == len(calls) == request_limit
    assert files == original_files
