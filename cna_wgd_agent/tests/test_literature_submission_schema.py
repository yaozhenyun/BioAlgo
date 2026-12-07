"""Offline literature transport schema tests; no model or candidate execution."""
import copy
import json
from pathlib import Path

import pytest

from bioalgo.design_submission import (
    MAX_CHARACTERS,
    literature_submission_instruction,
    literature_submission_correction,
    make_design_submission,
)
from bioalgo.denovo_campaign import validate_literature
from bioalgo.provider import ProviderError, parse_json_action

SOURCES = {"PMID:1", "PMID:2", "PMID:3"}


def literature():
    return {
        "sources": [
            {
                "source_id": "PMID:" + str(i),
                "algorithm": "method " + str(i),
                "venue_context": "journal metadata only",
                "procedure": ["normalize", "segment"],
                "assumptions": ["RNA informs relative CNA"],
                "reported_evidence": ["reported evidence; not measured here"],
                "limitations": ["no independent patient evidence"],
            }
            for i in (1, 2, 3)
        ],
        "synthesis": "Evidence is uncertain",
    }


def literature_tool(tmp_path, *, structured=True):
    submitted, audit = [], [{}]
    tool = make_design_submission(
        "literature_researcher", tmp_path, submitted, audit,
        structured_document=structured,
    )
    return tool, submitted, audit


def encoded(document):
    return json.dumps(document, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def at_length(size):
    document = literature()
    document["synthesis"] = ""
    overhead = len(encoded(document))
    document["synthesis"] = "\u6587" * (size - overhead)
    assert len(encoded(document)) == size
    return document


def test_document_roundtrip_preserves_unicode_quotes_and_descriptive_fields(tmp_path):
    document = literature()
    document["synthesis"] = '\u6bd4\u8f83: quotes " backslash \\ braces {} and literal \\n.'
    document["scope"] = {"description": "\u4e0d\u662f\u5b9e\u6d4b", "unmeasured": True}
    document["sources"][0]["supporting_detail"] = {"pages": [1, 2], "quote": '"literal"'}
    tool, submitted, audit = literature_tool(tmp_path)
    action = parse_json_action(
        json.dumps({"tool": "submit_literature", "arguments": {"document": document}}, ensure_ascii=False),
        strict_json=True,
    )
    response = tool.invoke(action["arguments"])
    assert response.startswith("Saved literature-review.json")
    saved = json.loads((tmp_path / "literature-review.json").read_text())
    assert saved == document
    assert validate_literature(saved, SOURCES) == document
    assert submitted == [response]
    assert audit[-1]["design_submission_validation"] == [{"accepted": True, "maximum_characters": MAX_CHARACTERS}]


def test_exposed_schema_matches_existing_literature_field_contract(tmp_path):
    tool, _, _ = literature_tool(tmp_path)
    schema = tool.args_schema.model_json_schema()
    assert tool.name == "submit_literature"
    assert schema["additionalProperties"] is False
    assert set(schema["properties"]) == {"document", "content"}
    assert schema["oneOf"] == [
        {"required": ["document"], "not": {"required": ["content"]}},
        {"required": ["content"], "not": {"required": ["document"]}},
    ]
    document = schema["$defs"]["LiteratureDocument"]
    source = schema["$defs"]["LiteratureSource"]
    assert document["additionalProperties"] is True
    assert source["additionalProperties"] is True
    assert set(document["required"]) == {"sources", "synthesis"}
    assert document["properties"]["sources"]["minItems"] == 3
    assert set(source["required"]) == {
        "source_id", "algorithm", "venue_context", "procedure", "assumptions", "reported_evidence", "limitations"
    }
    for key in ("procedure", "assumptions", "reported_evidence", "limitations"):
        assert source["properties"][key]["minItems"] == 1


@pytest.mark.parametrize("field", ["sources", "synthesis"])
def test_missing_top_level_field_rejected_without_artifact(tmp_path, field):
    document = literature()
    del document[field]
    tool, submitted, _ = literature_tool(tmp_path)
    answer = json.loads(tool.invoke({"document": document}))
    assert answer["accepted"] is False and not submitted
    assert not (tmp_path / "literature-review.json").exists()


@pytest.mark.parametrize("field", [
    "source_id", "algorithm", "venue_context", "procedure", "assumptions", "reported_evidence", "limitations"
])
def test_missing_source_field_rejected_without_repair(tmp_path, field):
    document = literature()
    del document["sources"][0][field]
    before = copy.deepcopy(document)
    tool, submitted, _ = literature_tool(tmp_path)
    answer = json.loads(tool.invoke({"document": document}))
    assert answer["accepted"] is False and not submitted
    assert document == before
    assert not (tmp_path / "literature-review.json").exists()


@pytest.mark.parametrize("field", ["source_id", "algorithm", "venue_context"])
@pytest.mark.parametrize("bad", ["", " \n\t", 5, True, ["text"], None])
def test_source_text_is_strict_and_nonblank(tmp_path, field, bad):
    document = literature()
    document["sources"][0][field] = bad
    tool, submitted, _ = literature_tool(tmp_path)
    assert json.loads(tool.invoke({"document": document}))["accepted"] is False
    assert not submitted and not (tmp_path / "literature-review.json").exists()


@pytest.mark.parametrize("field", ["procedure", "assumptions", "reported_evidence", "limitations"])
@pytest.mark.parametrize("bad", [[], "not a list", [" "], [4], None])
def test_source_lists_are_nonempty_strict_string_lists(tmp_path, field, bad):
    document = literature()
    document["sources"][0][field] = bad
    tool, submitted, _ = literature_tool(tmp_path)
    assert json.loads(tool.invoke({"document": document}))["accepted"] is False
    assert not submitted and not (tmp_path / "literature-review.json").exists()


@pytest.mark.parametrize("mutation", [
    lambda d: d["sources"].pop(),
    lambda d: d["sources"][0].update(source_id=d["sources"][1]["source_id"]),
    lambda d: d.update(synthesis=" \n\t "),
    lambda d: d.update(synthesis=5),
])
def test_document_structural_rejection_matches_controller(tmp_path, mutation):
    document = literature()
    mutation(document)
    with pytest.raises(ValueError):
        validate_literature(document, SOURCES)
    tool, submitted, _ = literature_tool(tmp_path)
    assert json.loads(tool.invoke({"document": document}))["accepted"] is False
    assert not submitted and not (tmp_path / "literature-review.json").exists()


@pytest.mark.parametrize("arguments", [
    {}, {"document": None}, {"content": None}, {"document": {}, "content": "{}"},
    {"document": {}, "content": None}, {"document": {}, "unexpected": "PRIVATE_SENTINEL"},
    {"document": "{}"}, {"document": []}, {"content": {}}, {"filename": "literature-review.json"},
])
def test_unknown_extra_both_null_and_wrong_argument_types_reject(tmp_path, arguments):
    tool, submitted, audit = literature_tool(tmp_path)
    response = tool.invoke(arguments)
    answer = json.loads(response)
    assert answer["accepted"] is False and not submitted
    assert "PRIVATE_SENTINEL" not in response
    assert not (tmp_path / "literature-review.json").exists()
    assert audit[-1]["design_submission_validation"][-1] == answer


@pytest.mark.parametrize("structured", [False, True])
@pytest.mark.parametrize("bad", [
    '{"a":1,"a":2}', '{"a":{"b":1,"b":2}}', '{"a":NaN}', '{"a":Infinity}',
    '{"a":-Infinity}', '{"a":1e999}', '{"sources":', '{}', '[]', '  ', '"text"',
])
def test_legacy_finite_unique_complete_nonempty_rejections_unchanged(tmp_path, structured, bad):
    tool, submitted, _ = literature_tool(tmp_path, structured=structured)
    answer = json.loads(tool.invoke({"content": bad}))
    assert answer["accepted"] is False and not submitted
    assert not (tmp_path / "literature-review.json").exists()


@pytest.mark.parametrize("structured", [False, True])
def test_legacy_storage_stays_separate_from_controller_schema(tmp_path, structured):
    tool, submitted, _ = literature_tool(tmp_path, structured=structured)
    doc = {"legacy_fixture": "finite nonempty JSON storage"}
    tool.invoke({"content": json.dumps(doc)})
    saved = json.loads((tmp_path / "literature-review.json").read_text())
    assert saved == doc and submitted
    with pytest.raises(ValueError):
        validate_literature(saved, SOURCES)


@pytest.mark.parametrize("mode", ["document", "structured_content", "native_content"])
@pytest.mark.parametrize("length,accepted", [(MAX_CHARACTERS, True), (MAX_CHARACTERS + 1, False)])
def test_character_boundary_is_exact_and_not_utf8_byte_count(tmp_path, mode, length, accepted):
    doc = at_length(length)
    tool, submitted, _ = literature_tool(tmp_path, structured=mode != "native_content")
    args = {"document": doc} if mode == "document" else {"content": encoded(doc)}
    result = tool.invoke(args)
    path = tmp_path / "literature-review.json"
    assert bool(submitted) is accepted and path.exists() is accepted
    if accepted:
        assert len(path.read_text()) == MAX_CHARACTERS
        assert path.stat().st_size > MAX_CHARACTERS
        assert json.loads(path.read_text()) == doc
    else:
        assert json.loads(result)["accepted"] is False


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_extra_description_rejects_without_echo_or_artifact(tmp_path, bad):
    document = literature()
    document["extra"] = {"private_text": "PRIVATE_SENTINEL", "value": bad}
    tool, submitted, _ = literature_tool(tmp_path)
    response = tool.invoke({"document": document})
    assert json.loads(response)["accepted"] is False
    assert "PRIVATE_SENTINEL" not in response
    assert not submitted and not (tmp_path / "literature-review.json").exists()


@pytest.mark.parametrize("raw", [
    '{"tool":"submit_literature","arguments":{"document":{}}',
    '{"tool":"submit_literature","tool":"submit_literature","arguments":{"document":{}}}',
    '{"tool":"submit_literature","arguments":{"document":{"a":1,"a":2}}}',
    '{"tool":"submit_literature","arguments":{"document":{"a":NaN}}}',
    '{"tool":"submit_literature","arguments":{"document":{"a":Infinity}}}',
    '{"tool":"submit_literature","arguments":{"document":{"a":-Infinity}}}',
    '{"tool":"submit_literature","arguments":{"document":{"a":1e999}}}',
    'prose {"tool":"submit_literature","arguments":{"document":{}}}',
])
def test_raw_action_decode_never_repairs_incomplete_nonfinite_or_duplicate_keys(raw):
    with pytest.raises(ProviderError, match="Expected one JSON action"):
        parse_json_action(raw, strict_json=True)


@pytest.mark.parametrize("structured", [False, True])
def test_controller_source_membership_remains_mandatory(tmp_path, structured):
    document = literature()
    document["sources"][0]["source_id"] = "UNFROZEN"
    tool, submitted, _ = literature_tool(tmp_path, structured=structured)
    args = {"document": document} if structured else {"content": json.dumps(document)}
    tool.invoke(args)
    saved = json.loads((tmp_path / "literature-review.json").read_text())
    assert saved == document and submitted
    with pytest.raises(ValueError, match="Unknown or duplicate literature source"):
        validate_literature(saved, SOURCES)


def test_frozen_catalog_subset_is_valid_not_required_to_include_every_source(tmp_path):
    document = literature()
    tool, _, _ = literature_tool(tmp_path)
    tool.invoke({"document": document})
    saved = json.loads((tmp_path / "literature-review.json").read_text())
    assert validate_literature(saved, SOURCES | {"PMID:4"}) == document


def test_native_schema_is_content_only_and_valid_document_roundtrips(tmp_path):
    tool, _, _ = literature_tool(tmp_path, structured=False)
    assert set(tool.args_schema.model_json_schema()["properties"]) == {"content"}
    document = literature()
    tool.invoke({"content": json.dumps(document)})
    assert json.loads((tmp_path / "literature-review.json").read_text()) == document


def test_rejection_can_be_corrected_without_artifact_repair_or_audit_loss(tmp_path):
    tool, submitted, audit = literature_tool(tmp_path)
    bad = literature()
    del bad["sources"][0]["reported_evidence"]
    assert json.loads(tool.invoke({"document": bad}))["accepted"] is False
    assert not list(tmp_path.iterdir())
    good = literature()
    tool.invoke({"document": good})
    assert json.loads((tmp_path / "literature-review.json").read_text()) == good
    assert len(submitted) == 1
    assert [v["accepted"] for v in audit[-1]["design_submission_validation"]] == [False, True]


def test_existing_artifact_is_not_overwritten(tmp_path):
    tool, _, _ = literature_tool(tmp_path)
    tool.invoke({"document": literature()})
    before = (tmp_path / "literature-review.json").read_bytes()
    revised = literature()
    revised["synthesis"] = "changed"
    with pytest.raises(FileExistsError):
        tool.invoke({"document": revised})
    assert (tmp_path / "literature-review.json").read_bytes() == before


@pytest.mark.parametrize("structured", [False, True])
def test_instruction_and_correction_match_active_schema_and_preserve_budget(structured):
    instruction = literature_submission_instruction(structured)
    correction = literature_submission_correction(structured)
    assert "submit_literature" in instruction and "24000" in instruction
    assert instruction in correction and "no budget is reset" in correction
    if structured:
        assert "document=the complete literature JSON object" in instruction
        assert "exactly one of document or content" in instruction
        assert "source identity" in instruction
        assert "complete valid JSON action" in correction
        assert "outer JSON object" in correction
    else:
        assert "exposes only content" in instruction
        assert "Do not supply document or additional arguments" in instruction
        assert "actual native tool interface with a content string" in correction
        assert "JSON action" not in correction
        assert "outer JSON object" not in correction
