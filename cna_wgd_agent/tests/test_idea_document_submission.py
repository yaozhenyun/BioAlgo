"""Strict idea document transport; no model calls or scientific execution."""
import copy
import json
from pathlib import Path

import pytest

from bioalgo.design_submission import make_design_submission, MAX_CHARACTERS
from bioalgo.denovo_campaign import validate_design
from bioalgo.provider import parse_json_action, ProviderError
from test_denovo_campaign import design

SOURCES = {"PMID:1", "PMID:2", "PMID:3"}


def idea_tool(tmp_path):
    submitted, audit = [], [{}]
    tool = make_design_submission("idea_generator", tmp_path, submitted, audit, structured_document=True)
    return tool, submitted, audit


def action(document):
    return json.dumps({"tool": "submit_ideas", "arguments": {"document": document}}, ensure_ascii=False)


def test_complete_object_schema_and_roundtrip_preserve_actual_design(tmp_path):
    tool, submitted, audit = idea_tool(tmp_path)
    doc = design()
    doc["limitations"].append('Literal quotes " and backslash \\ and braces {} remain text.')
    parsed = parse_json_action(action(doc), strict_json=True)
    result = tool.invoke(parsed["arguments"])
    assert result.startswith("Saved design-proposal.json")
    saved = json.loads((tmp_path/"design-proposal.json").read_text())
    assert saved == doc
    assert validate_design(saved, SOURCES) == doc
    assert submitted and audit[-1]["design_submission_validation"][-1]["accepted"]
    schema = tool.args_schema.model_json_schema()
    assert schema["additionalProperties"] is False
    assert schema["oneOf"]
    assert {"document", "content"} == set(schema["properties"])
    document_schema = schema["$defs"]["IdeaDocument"]
    assert set(document_schema["required"]) == {"alternatives","selected_id","specification","expected_observations","limitations"}
    assert document_schema["properties"]["alternatives"]["minItems"] == 3


@pytest.mark.parametrize("mutation", [
    lambda d: d.update(selected_id="unknown"),
    lambda d: d["alternatives"].pop(),
    lambda d: d["alternatives"][0].update(benefits=["wrong type"]),
    lambda d: d["alternatives"][0].update(id=d["alternatives"][1]["id"]),
    lambda d: d["specification"].update(algorithm_steps=["only one"]),
    lambda d: d["specification"].update(reference_free="  "),
    lambda d: d.update(limitations=[]),
])
def test_structured_design_constraints_match_existing_validator(tmp_path, mutation):
    doc = design(); mutation(doc)
    with pytest.raises(ValueError):
        validate_design(doc, SOURCES)
    tool, submitted, audit = idea_tool(tmp_path)
    answer = json.loads(tool.invoke({"document": doc}))
    assert answer["accepted"] is False and not submitted
    assert not (tmp_path/"design-proposal.json").exists()


@pytest.mark.parametrize("arguments", [
    {}, {"document": None}, {"content": None},
    {"document": {}, "content": "{}"},
    {"document": {}, "content": None}, {"document": {}, "unexpected": 1},
    {"document": "{}"}, {"document": []}, {"content": {}},
])
def test_unknown_both_and_wrong_argument_types_reject(tmp_path, arguments):
    tool, submitted, audit = idea_tool(tmp_path)
    answer = json.loads(tool.invoke(arguments))
    assert answer["accepted"] is False and not submitted
    assert not (tmp_path/"design-proposal.json").exists()


@pytest.mark.parametrize("raw", [
    '{"tool":"submit_ideas","arguments":{"document":{}}',
    '{"tool":"submit_ideas","tool":"submit_ideas","arguments":{"document":{}}}',
    '{"tool":"submit_ideas","arguments":{"document":{"a":1,"a":2}}}',
    '{"tool":"submit_ideas","arguments":{"document":{"x":NaN}}}',
    '{"tool":"submit_ideas","arguments":{"document":{"x":Infinity}}}',
    '{"tool":"submit_ideas","arguments":{"document":{"x":-Infinity}}}',
    '{"tool":"submit_ideas","arguments":{"document":{"x":1e999}}}',
    'prose {"tool":"submit_ideas","arguments":{"document":{}}}',
])
def test_raw_action_strict_decode_never_repairs_or_loses_keys(raw):
    with pytest.raises(ProviderError, match="Expected one JSON action"):
        parse_json_action(raw, strict_json=True)


def test_optional_strict_decoder_does_not_change_legacy_default():
    raw = '{"tool":"old","tool":"last","arguments":{}}'
    assert parse_json_action(raw)["tool"] == "last"
    with pytest.raises(ProviderError):
        parse_json_action(raw, strict_json=True)


def test_legacy_content_finite_unique_and_character_checks_are_preserved(tmp_path):
    tool, submitted, audit = idea_tool(tmp_path)
    for content in ('{"a":1,"a":2}', '{"a":NaN}', '{"a":1e999}', '{bad', ' '*24001):
        answer = json.loads(tool.invoke({"content": content}))
        assert answer["accepted"] is False
        assert not (tmp_path/"design-proposal.json").exists()
    # Legacy arbitrary JSON storage is preserved; full campaign validation
    # still rejects it as a design. This is not a qualified design.
    tool.invoke({"content": '{"selected":"legacy-storage-fixture"}'})
    saved = json.loads((tmp_path/"design-proposal.json").read_text())
    with pytest.raises(ValueError):
        validate_design(saved, SOURCES)


def test_oversized_document_does_not_create_partial_artifact(tmp_path):
    tool, submitted, audit = idea_tool(tmp_path)
    doc = design(); doc["limitations"].append("x"*MAX_CHARACTERS)
    answer = json.loads(tool.invoke({"document": doc}))
    assert answer["accepted"] is False and not submitted
    assert not (tmp_path/"design-proposal.json").exists()


def test_controller_frozen_source_membership_is_still_required(tmp_path):
    tool, submitted, audit = idea_tool(tmp_path)
    doc = design(); doc["alternatives"][0]["source_ids"] = ["UNFROZEN"]
    tool.invoke({"document": doc})
    saved = json.loads((tmp_path/"design-proposal.json").read_text())
    with pytest.raises(ValueError, match="unfrozen source"):
        validate_design(saved, SOURCES)


def test_default_native_legacy_tool_remains_content_only(tmp_path):
    tool = make_design_submission("idea_generator", tmp_path, [], [{}])
    assert set(tool.args_schema.model_json_schema()["properties"]) == {"content"}
    doc = design(); tool.invoke({"content": json.dumps(doc)})
    assert validate_design(json.loads((tmp_path/"design-proposal.json").read_text()), SOURCES) == doc
