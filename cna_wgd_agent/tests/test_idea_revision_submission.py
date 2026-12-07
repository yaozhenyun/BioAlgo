"""Offline exact-base design revisions; no provider or scientific execution."""
import copy
import hashlib
import json

import pytest

from bioalgo.design_submission import (
    MAX_CHARACTERS, idea_submission_instruction, idea_submission_correction,
    make_design_submission, revision_base_sha256,
)
from bioalgo.denovo_campaign import validate_design
from bioalgo.provider import ProviderError, parse_json_action

SOURCES = {"PMID:1", "PMID:2", "PMID:3"}


def design():
    return {
        "alternatives": [
            {"id": str(i), "source_ids": ["PMID:" + str(i)], "method": "method",
             "benefits": "hypothesis", "risks": "unmeasured"}
            for i in (1, 2, 3)
        ],
        "selected_id": "1",
        "specification": {
            "objective": "log2 relative expression, spots by bins",
            "algorithm_steps": ["normalize", "aggregate supplied bins", "infer"],
            "reference_free": "infer reference with limits",
            "image_dataflow": "actual image or RNA-only fallback",
            "uncertainty": "explicit callability", "resources": "bounded chunks",
        },
        "expected_observations": ["falsifiable comparison, no measured claim"],
        "limitations": ["relative evidence only"],
        "extra": {"a/b": {"~key": "original"}, "": "empty-key", "01": "dictionary-key", "nullable": "x"},
    }


def encoded(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def revision_tool(tmp_path, base=None):
    text = encoded(design()) if base is None else base
    submitted, audit = [], [{}]
    tool = make_design_submission("idea_generator", tmp_path, submitted, audit,
        structured_document=True, revision_base=text)
    return tool, submitted, audit, text


def arguments(text, edits):
    return {"base_sha256": revision_base_sha256(text), "edits": edits}


def assert_rejected(tmp_path, tool, submitted, args):
    response = tool.invoke(args)
    assert json.loads(response)["accepted"] is False
    assert "PRIVATE_SENTINEL" not in response
    assert not submitted and not (tmp_path / "design-proposal.json").exists()
    return response


def test_revision_roundtrip_keeps_required_roots_and_explicit_values(tmp_path):
    original = design()
    text = json.dumps(original, indent=2, ensure_ascii=False) + "\n"
    tool, submitted, audit, _ = revision_tool(tmp_path, text)
    replacement = 'Use reference spots; quote " and slash \\ and braces {} and \u6587'
    edits = [{"path": "/specification/algorithm_steps/0", "value": replacement},
             {"path": "/expected_observations/0", "value": "new model-authored falsifiable test"}]
    before_edits = copy.deepcopy(edits)
    action = parse_json_action(json.dumps({"tool": "submit_ideas", "arguments": arguments(text, edits)}), strict_json=True)
    answer = tool.invoke(action["arguments"])
    saved_path = tmp_path / "design-proposal.json"
    saved = json.loads(saved_path.read_text())
    expected = copy.deepcopy(original)
    expected["specification"]["algorithm_steps"][0] = replacement
    expected["expected_observations"][0] = edits[1]["value"]
    assert saved == expected and validate_design(saved, SOURCES) == expected
    assert "expected_observations" not in saved["specification"]
    assert "limitations" not in saved["specification"]
    assert original == design() and edits == before_edits
    assert submitted == [answer] and "controller review" in answer
    provenance = audit[-1]["design_revision"][0]
    assert provenance["base_sha256"] == hashlib.sha256(text.encode()).hexdigest()
    assert provenance["edits_sha256"] == hashlib.sha256(encoded(edits).encode()).hexdigest()
    assert provenance["materialized_sha256"] == hashlib.sha256(saved_path.read_bytes()).hexdigest()
    assert provenance["paths"] == [edit["path"] for edit in edits]
    assert provenance["controller_source_membership_and_review_required"] is True


def test_exact_whitespace_digest_and_captured_text_not_workspace_file(tmp_path):
    text = json.dumps(design(), indent=2) + "\n"
    path = tmp_path / "previous_design.json"
    path.write_text(text)
    tool, submitted, audit, _ = revision_tool(tmp_path, text)
    path.write_text('{"unexpected":"later workspace change"}')
    edit = [{"path": "/limitations/0", "value": "explicit revised limit"}]
    wrong = arguments(encoded(design()), edit)
    assert_rejected(tmp_path, tool, submitted, wrong)
    tool.invoke(arguments(text, edit))
    saved = json.loads((tmp_path / "design-proposal.json").read_text())
    assert saved["alternatives"] == design()["alternatives"]
    assert saved["limitations"] == ["explicit revised limit"]
    assert [v["accepted"] for v in audit[-1]["design_submission_validation"]] == [False, True]


@pytest.mark.parametrize("args", [
    {}, {"base_sha256": "0" * 64}, {"edits": []},
    {"base_sha256": "0" * 64, "edits": None}, {"base_sha256": None, "edits": []},
    {"base_sha256": "0" * 64, "edits": []},
    {"base_sha256": "0" * 64, "edits": [], "document": {}},
    {"base_sha256": "0" * 64, "edits": [], "content": "{}"},
    {"base_sha256": "0" * 64, "edits": [], "unknown": "PRIVATE_SENTINEL"},
    {"document": {}, "content": "{}"}, {"document": None}, {"content": None},
    {"base_sha256": "A" * 64, "edits": [{"path": "/limitations/0", "value": "x"}]},
])
def test_exactly_one_mode_and_nonnull_complete_revision_arguments(tmp_path, args):
    tool, submitted, _, _ = revision_tool(tmp_path)
    assert_rejected(tmp_path, tool, submitted, args)


@pytest.mark.parametrize("edit", [
    {"path": "/limitations/0"}, {"value": "x"},
    {"path": "/limitations/0", "value": "x", "op": "replace"},
    {"path": "/limitations/0", "value": "x", "unknown": "PRIVATE_SENTINEL"},
    {"path": 1, "value": "x"}, {"path": None, "value": "x"},
])
def test_each_edit_requires_only_string_path_and_explicit_value(tmp_path, edit):
    tool, submitted, _, text = revision_tool(tmp_path)
    assert_rejected(tmp_path, tool, submitted, arguments(text, [edit]))


@pytest.mark.parametrize("path", [
    "", "specification/objective", "#/specification/objective", "/unknown",
    "/specification/new_key", "/specification/objective/child",
    "/specification/algorithm_steps/-", "/specification/algorithm_steps/-1",
    "/specification/algorithm_steps/+1", "/specification/algorithm_steps/01",
    "/specification/algorithm_steps/-0", "/specification/algorithm_steps/3",
    "/specification/algorithm_steps/9999999999999999999999999999999999",
    "/extra/a~2b", "/extra/~", "/extra/a~", "/extra/a~01b",
])
def test_only_existing_nonroot_strict_json_pointers_are_accepted(tmp_path, path):
    tool, submitted, _, text = revision_tool(tmp_path)
    assert_rejected(tmp_path, tool, submitted, arguments(text, [{"path": path, "value": "x"}]))


@pytest.mark.parametrize("paths", [
    ["/specification/objective", "/specification/objective"],
    ["/specification", "/specification/objective"],
    ["/specification/objective", "/specification"],
    ["/extra/a~1b", "/extra/a~1b/~0key"],
])
def test_duplicate_or_ancestor_paths_are_not_order_dependent(tmp_path, paths):
    tool, submitted, _, text = revision_tool(tmp_path)
    edits = [{"path": path, "value": "x"} for path in paths]
    assert_rejected(tmp_path, tool, submitted, arguments(text, edits))


def test_pointer_escape_empty_key_dictionary_digit_and_null_values(tmp_path):
    tool, _, _, text = revision_tool(tmp_path)
    edits = [{"path": "/extra/a~1b/~0key", "value": "slash and tilde"},
             {"path": "/extra/", "value": "existing empty key"},
             {"path": "/extra/01", "value": "not an array index"},
             {"path": "/extra/nullable", "value": None}]
    tool.invoke(arguments(text, edits))
    saved = json.loads((tmp_path / "design-proposal.json").read_text())
    assert saved["extra"] == {"a/b": {"~key": "slash and tilde"}, "": "existing empty key",
        "01": "not an array index", "nullable": None}


def test_slash_pointer_can_replace_an_existing_empty_root_key(tmp_path):
    base = design()
    base[""] = "root empty key"
    tool, _, _, text = revision_tool(tmp_path, encoded(base))
    tool.invoke(arguments(text, [{"path": "/", "value": "explicit empty-key value"}]))
    assert json.loads((tmp_path / "design-proposal.json").read_text())[""] == "explicit empty-key value"


@pytest.mark.parametrize("bad", [
    float("nan"), float("inf"), -float("inf"), (1, 2), {1, 2}, b"bytes", {1: "integer key"},
    {"private": "PRIVATE_SENTINEL", "nested": [float("inf")]},
])
def test_replacement_values_are_strict_finite_json_without_coercion(tmp_path, bad):
    tool, submitted, _, text = revision_tool(tmp_path)
    assert_rejected(tmp_path, tool, submitted, arguments(text, [{"path": "/extra/nullable", "value": bad}]))


def test_cyclic_or_too_deep_replacement_rejected_without_artifact(tmp_path):
    tool, submitted, _, text = revision_tool(tmp_path)
    cycle = []
    cycle.append(cycle)
    assert_rejected(tmp_path, tool, submitted, arguments(text, [{"path": "/extra/nullable", "value": cycle}]))
    deep = "leaf"
    for _ in range(1200):
        deep = [deep]
    assert_rejected(tmp_path, tool, submitted, arguments(text, [{"path": "/extra/nullable", "value": deep}]))


def test_invalid_batch_is_atomic_and_retry_uses_original_immutable_base(tmp_path):
    tool, submitted, audit, text = revision_tool(tmp_path)
    edits = [{"path": "/selected_id", "value": "2"}, {"path": "/does_not_exist", "value": "x"}]
    assert_rejected(tmp_path, tool, submitted, arguments(text, edits))
    assert not list(tmp_path.iterdir())
    tool.invoke(arguments(text, [{"path": "/limitations/0", "value": "revised"}]))
    saved = json.loads((tmp_path / "design-proposal.json").read_text())
    assert saved["selected_id"] == "1"
    assert len(audit[-1]["design_revision"]) == 1
    assert [v["accepted"] for v in audit[-1]["design_submission_validation"]] == [False, True]


@pytest.mark.parametrize("path,value", [
    ("/selected_id", "missing-alternative"), ("/selected_id", 1),
    ("/alternatives/1/id", "1"), ("/alternatives", []),
    ("/specification/algorithm_steps", ["one step"]),
    ("/specification/objective", "  "), ("/specification", {}),
    ("/expected_observations", []), ("/limitations", None),
])
def test_complete_existing_design_schema_is_revalidated_after_edits(tmp_path, path, value):
    tool, submitted, _, text = revision_tool(tmp_path)
    assert_rejected(tmp_path, tool, submitted, arguments(text, [{"path": path, "value": value}]))


@pytest.mark.parametrize("length,accepted", [(MAX_CHARACTERS, True), (MAX_CHARACTERS + 1, False)])
def test_materialized_unicode_character_boundary_not_patch_or_utf8_bytes(tmp_path, length, accepted):
    doc = design()
    doc["specification"]["objective"] = "x"
    tool, submitted, _, text = revision_tool(tmp_path, encoded(doc))
    replacement = "\u6587" * (length - (len(encoded(doc)) - 1))
    response = tool.invoke(arguments(text, [{"path": "/specification/objective", "value": replacement}]))
    path = tmp_path / "design-proposal.json"
    assert bool(submitted) is accepted and path.exists() is accepted
    if accepted:
        assert len(path.read_text()) == MAX_CHARACTERS and path.stat().st_size > MAX_CHARACTERS
    else:
        assert json.loads(response)["accepted"] is False


def test_transport_limit_rejects_before_materialization(tmp_path):
    tool, submitted, _, text = revision_tool(tmp_path)
    response = assert_rejected(tmp_path, tool, submitted,
        arguments(text, [{"path": "/extra/nullable", "value": "x" * 256000}]))
    assert "transport_limit" in response


@pytest.mark.parametrize("bad", [
    "not JSON", "{}", "[]", "", None, 3,
    '{"a":1,"a":2}', '{"a":NaN}', '{"a":1e999}',
])
def test_invalid_controller_base_never_exposes_revision_mode(tmp_path, bad):
    if bad is None:
        tool = make_design_submission("idea_generator", tmp_path, [], [{}], structured_document=True, revision_base=bad)
        assert set(tool.args_schema.model_json_schema()["properties"]) == {"document", "content"}
    else:
        with pytest.raises(ValueError):
            make_design_submission("idea_generator", tmp_path, [], [{}], structured_document=True, revision_base=bad)
    assert not list(tmp_path.iterdir())


def test_base_nonfinite_extra_and_missing_root_fields_are_not_repaired(tmp_path):
    doc = design()
    doc["extra"]["value"] = 1
    raw = encoded(doc).replace('"value":1', '"value":1e999')
    with pytest.raises(ValueError):
        revision_tool(tmp_path, raw)
    del doc["extra"]["value"]
    for field in ["expected_observations", "limitations"]:
        doc["specification"][field] = doc.pop(field)
    with pytest.raises(ValueError):
        revision_tool(tmp_path, encoded(doc))
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("role,structured", [("idea_generator", False), ("literature_researcher", False), ("literature_researcher", True)])
def test_revision_base_is_for_structured_idea_role_only(tmp_path, role, structured):
    with pytest.raises(ValueError, match="structured idea-generator"):
        make_design_submission(role, tmp_path, [], [{}], structured_document=structured, revision_base=encoded(design()))
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("mode", ["document", "content"])
def test_full_document_and_legacy_content_still_work_with_revision_base(tmp_path, mode):
    tool, submitted, audit, _ = revision_tool(tmp_path)
    doc = design() if mode == "document" else {"legacy_storage": "controller validates separately"}
    tool.invoke({mode: doc if mode == "document" else encoded(doc)})
    assert json.loads((tmp_path / "design-proposal.json").read_text()) == doc
    assert submitted and "design_revision" not in audit[-1]


def test_source_membership_still_fails_in_controller_after_structural_save(tmp_path):
    tool, submitted, _, text = revision_tool(tmp_path)
    tool.invoke(arguments(text, [{"path": "/alternatives/0/source_ids/0", "value": "UNFROZEN"}]))
    doc = json.loads((tmp_path / "design-proposal.json").read_text())
    assert submitted
    with pytest.raises(ValueError, match="unfrozen source"):
        validate_design(doc, SOURCES)


def test_existing_artifact_never_overwritten_by_revision(tmp_path):
    tool, _, _, text = revision_tool(tmp_path)
    tool.invoke(arguments(text, [{"path": "/limitations/0", "value": "first"}]))
    before = (tmp_path / "design-proposal.json").read_bytes()
    with pytest.raises(FileExistsError):
        tool.invoke(arguments(text, [{"path": "/limitations/0", "value": "second"}]))
    assert (tmp_path / "design-proposal.json").read_bytes() == before


def test_schema_and_prompts_advertise_exact_base_without_changing_initial_modes(tmp_path):
    tool, _, _, text = revision_tool(tmp_path)
    sha = revision_base_sha256(text)
    schema = tool.args_schema.model_json_schema()
    assert set(schema["properties"]) == {"document", "content", "base_sha256", "edits"}
    assert schema["additionalProperties"] is False and len(schema["oneOf"]) == 3
    assert schema["$defs"]["RevisionEdit"]["additionalProperties"] is False
    assert set(schema["$defs"]["RevisionEdit"]["required"]) == {"path", "value"}
    assert sha in tool.description and tool.metadata == {"revision_base_sha256": sha}
    for helper in [idea_submission_instruction, idea_submission_correction]:
        assert sha in helper(True, sha)
        assert "existing non-root JSON Pointer" in helper(True, sha)
        assert "supply exactly one of document or content" not in helper(True, sha)
        assert helper(False, sha) == helper(False)
    for role in ["idea_generator", "literature_researcher"]:
        for structured in [False, True]:
            initial = make_design_submission(role, tmp_path, [], [{}], structured_document=structured)
            assert set(initial.args_schema.model_json_schema()["properties"]) == ({"document", "content"} if structured else {"content"})


@pytest.mark.parametrize("raw", [
    '{"tool":"submit_ideas","arguments":{"base_sha256":"x","edits":[]}',
    '{"tool":"submit_ideas","arguments":{"base_sha256":"x","base_sha256":"y","edits":[]}}',
    '{"tool":"submit_ideas","arguments":{"base_sha256":"x","edits":[{"path":"/x","value":1,"value":2}]}}',
    '{"tool":"submit_ideas","arguments":{"base_sha256":"x","edits":[{"path":"/x","value":NaN}]}}',
])
def test_strict_outer_action_parser_never_repairs_revision_json(raw):
    with pytest.raises(ProviderError, match="Expected one JSON action"):
        parse_json_action(raw, strict_json=True)
