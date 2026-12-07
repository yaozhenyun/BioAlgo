"""Bounded JSON artifact submission for frozen-literature and new-design roles."""
from .engineering_limits import ceiling, maximum, exceeds, unrestricted, text_scope, text_limits
import json
import hashlib
import copy
import math
import re

from .submission_diagnostics import bind_submission_tool, schema_error_diagnostic

ARTIFACTS = {
    "literature_researcher": ("submit_literature", "literature-review.json"),
    "idea_generator": ("submit_ideas", "design-proposal.json"),
}
MAX_CHARACTERS = 24000


def _reject_constant(value):
    raise ValueError("Nonfinite JSON constant")


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate object key")
        result[key] = value
    return result


def make_design_submission(role, directory, submitted, audit, *, structured_document=False, revision_base=None,
                           submission_context=None, input_context=None, validation_contract=None):
    from langchain_core.tools import tool
    if validation_contract is not None:
        if role != 'idea_generator':
            raise ValueError('Only design roles have a design validation contract')
        return _make_correctable_design_submission(directory, submitted, audit, validation_contract,
            structured_document=structured_document, revision_base=revision_base,
            submission_context=submission_context, input_context=input_context)
    if revision_base is not None:
        if role != 'idea_generator' or not structured_document:
            raise ValueError('A revision base requires the structured idea-generator interface')
        return _make_revision_idea_submission(directory, submitted, audit, revision_base, submission_context, input_context)
    if structured_document:
        if role == 'idea_generator':
            return _make_structured_idea_submission(directory, submitted, audit, submission_context, input_context=input_context)
        if role == 'literature_researcher':
            return _make_structured_literature_submission(directory, submitted, audit)
        raise ValueError('Structured design submission requires a literature-researcher or idea-generator role')
    name, artifact = ARTIFACTS[role]

    def submit(content: str) -> str:
        """Submit the complete requested JSON object as content; no markdown fences."""
        if input_context is not None:
            rejection = input_context.submission_rejection()
            if rejection is not None:
                audit[-1].setdefault('design_submission_validation', []).append(rejection)
                return json.dumps(rejection)
        reason = None
        if not isinstance(content, str) or not content.strip() or len(content) > ceiling(MAX_CHARACTERS):
            reason = "content must be nonempty JSON and at most 24000 characters"
        else:
            try:
                document = json.loads(content, parse_constant=_reject_constant, object_pairs_hook=_unique_object)
                if not isinstance(document, dict) or not document:
                    raise ValueError("Expected a nonempty object")
                encoded = json.dumps(document, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
                # Escaped JSON may decode to lone surrogates. Validate before
                # exclusive file creation so refusal leaves no partial artifact.
                encoded.encode('utf-8')
            except (ValueError, TypeError, RecursionError):
                reason = "content must encode a complete finite JSON object with unique keys and valid UTF-8"
        validation = {"accepted": reason is None, "maximum_characters": maximum(MAX_CHARACTERS)}
        if reason is not None:
            validation.update({"reason": reason, "next_action": "Correct the existing draft and resubmit within this role budget. No artifact was saved."})
            audit[-1].setdefault("design_submission_validation", []).append(validation)
            return json.dumps(validation)
        with (directory / artifact).open("x", encoding="utf-8") as stream:
            stream.write(encoded)
        submitted.append("Saved " + artifact + "; claims and design still require controller review.")
        audit[-1].setdefault("design_submission_validation", []).append(validation)
        return submitted[-1]

    return tool(name)(submit)


@text_scope
def idea_submission_instruction(structured_document, revision_base_sha256=None):
    """Match the tool schema; native content-only submission stays unchanged."""
    if structured_document and revision_base_sha256 is not None:
        return (idea_submission_instruction(True).replace(
            'supply exactly one of document or content.', 'choose exactly one submission mode as described below.') +
            ' This revision also permits submit_ideas(base_sha256="' + revision_base_sha256 +
            '", edits=[{"path":"/existing/JSON/Pointer","value":replacement_JSON_value}]). '
            'The base is the controller-frozen previous_design.json, not a path you supply. '
            'Choose exactly one mode: document, content, or the pair base_sha256 and edits. '
            'Each edit replaces an existing non-root JSON Pointer; no add, remove, move, inferred edit, '
            'duplicate or overlapping paths are accepted. Array indices must already exist and are zero-based '
            'positions, not the step numbers printed inside strings. For {"items":["1. first","2. second"]}, '
            '/items/0 targets "1. first" and /items/1 targets "2. second". '
            'Check the exact target and current value in previous_design.json before choosing each path. '
            'An edit may also include expected_old_value copied from that exact target; when supplied, '
            'it must equal the complete current JSON value (including its JSON type, ignoring object key order). '
            'An explicit null checks for null; omission skips this optional check. A mismatch rejects the entire '
            'batch without saving or correcting a path. Diagnostics preview frozen-base values only; previews '
            'may be truncated and must not be copied as complete expected_old_value. '
            'All unchanged values are retained from that exact prior model-authored design. '
            'The complete result must still satisfy the original design schema and 24000-character limit; '
            'source membership and all scientific review requirements remain unchanged.')
    if structured_document:
        return (
            'Submit design-proposal.json with submit_ideas(document=the complete design JSON object). '
            'The document value is an object, not a JSON-encoded string. '
            'Use the full schema: alternatives, selected_id, specification, expected_observations, limitations. '
            'Do not wrap the document under a filename or add another content key. '
            'Legacy content accepts a JSON string instead; supply exactly one of document or content. '
            'The complete design is limited to 24000 characters; no field is supplied or repaired by the controller. '
            'Saving this artifact does not establish scientific validity or qualification.')
    return (
        'Submit design-proposal.json using submit_ideas(content), where content is the complete '
        'design JSON encoded as a string, at most 24000 characters. This backend exposes only content. '
        'Do not supply document or additional arguments. Saving the artifact is not scientific validation.')


def idea_submission_correction(structured_document, revision_base_sha256=None):
    return (
        'Your design has not been saved. Return a complete valid JSON action using the actual tool schema. '
        + idea_submission_instruction(structured_document, revision_base_sha256)
        + ' The outer JSON object and its arguments must be complete, with balanced delimiters. '
        'Do not return final prose, markdown fences, a partial JSON fragment, or instructions to repair it. '
        'Correct the same model-authored draft within the remaining shared role budget; no budget is reset.')


@text_scope
def literature_submission_instruction(structured_document):
    """Describe the active interface without changing literature evidence rules."""
    if structured_document:
        return (
            'Submit literature-review.json with submit_literature(document=the complete literature JSON object). '
            'The document value is an object, not a JSON-encoded string. '
            'Use sources (at least three) and synthesis; each source requires source_id, algorithm, venue_context, '
            'procedure, assumptions, reported_evidence, and limitations. '
            'The four list fields contain nonempty strings; all required text must be nonblank. '
            'Do not wrap the document under a filename or add another content key. '
            'Legacy content accepts a JSON string instead; supply exactly one of document or content. '
            'The complete review is limited to 24000 characters; no field or source identity is supplied or repaired by the controller. '
            'Frozen source membership and evidence quality still require controller review; saving is not scientific validation.')
    return (
        'Submit literature-review.json using submit_literature(content), where content is the complete '
        'literature JSON encoded as a string, at most 24000 characters. This backend exposes only content. '
        'Do not supply document or additional arguments. Saving the artifact is not scientific validation.')


def literature_submission_correction(structured_document):
    if not structured_document:
        return (
            'Your literature review has not been saved. Call submit_literature through the actual native tool interface with a content string. '
            + literature_submission_instruction(False)
            + ' Do not return final prose, markdown fences, a partial draft, or instructions to repair it. '
            'Correct the same model-authored draft within the remaining shared role budget; no budget is reset.')
    return (
        'Your literature review has not been saved. Return a complete valid JSON action using the actual tool schema. '
        + literature_submission_instruction(structured_document)
        + ' The outer JSON object and its arguments must be complete, with balanced delimiters. '
        'Do not return final prose, markdown fences, a partial JSON fragment, or instructions to repair it. '
        'Correct the same model-authored draft within the remaining shared role budget; no budget is reset.')


def _idea_submission_models(*, revision=False, combined=False):
    """Expose existing design field types, without adding scientific criteria."""
    from typing import Annotated, Any
    from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator, field_validator

    Text = Annotated[str, StringConstraints(strict=True, min_length=1, pattern=r'\S')]

    class Alternative(BaseModel):
        # validate_design permits additional descriptive fields; preserve them.
        model_config = ConfigDict(extra='allow', strict=True)
        id: Text
        source_ids: list[Text] = Field(min_length=1)
        method: Text
        benefits: Text
        risks: Text

    class Specification(BaseModel):
        model_config = ConfigDict(extra='allow', strict=True)
        objective: Text
        algorithm_steps: list[Text] = Field(min_length=3)
        reference_free: Text
        image_dataflow: Text
        uncertainty: Text
        resources: Text

    class IdeaDocument(BaseModel):
        model_config = ConfigDict(extra='allow', strict=True)
        alternatives: list[Alternative] = Field(min_length=3)
        selected_id: Text
        specification: Specification
        expected_observations: list[Text] = Field(min_length=1)
        limitations: list[Text] = Field(min_length=1)

        @model_validator(mode='after')
        def selected_alternative(self):
            ids = [row.id for row in self.alternatives]
            if len(ids) != len(set(ids)):
                raise ValueError('Duplicate alternative identity')
            if self.selected_id not in ids:
                raise ValueError('Design must select one of its alternatives')
            return self

    if combined:
        from pydantic import create_model
        from typing import get_args
        LiteratureDocument = get_args(_literature_submission_models().model_fields['document'].annotation)[0]
        IdeaDocument = create_model('CombinedIdeaDocument', __base__=IdeaDocument,
                                    literature_review=(LiteratureDocument, ...))

    class IdeaArguments(BaseModel):
        model_config = ConfigDict(extra='forbid', strict=True,
            json_schema_extra={'oneOf': [
                {'required': ['document'], 'not': {'required': ['content']}},
                {'required': ['content'], 'not': {'required': ['document']}}]})
        document: IdeaDocument | None = None
        content: str | None = None

        @model_validator(mode='before')
        @classmethod
        def exactly_one(cls, value):
            if not isinstance(value, dict) or set(value) not in ({'document'}, {'content'}):
                raise ValueError('Supply exactly one of document object or legacy content string')
            if next(iter(value.values())) is None:
                raise ValueError('Submission argument must not be null')
            return value

    if not revision:
        return IdeaArguments

    class RevisionEdit(BaseModel):
        model_config = ConfigDict(extra='forbid', strict=True)
        path: Text = Field(description='Existing non-root JSON Pointer; replace only. Array indices are zero-based positions, not printed step numbers: /items/0 is the first item, /items/1 the second')
        value: Any = Field(description='Explicit replacement JSON value; no inferred or automatic changes')

        expected_old_value: Any = Field(default=None, description='Optional exact current JSON value at path in the frozen base; mismatch rejects the whole batch. Omitted means no check; explicit null checks for null. No index correction is inferred')

        @field_validator('value', 'expected_old_value', mode='before')
        @classmethod
        def finite_json_value(cls, value):
            try:
                _strict_json_value(value)
            except RecursionError as error:
                raise ValueError('JSON replacement value exceeds the supported nesting depth') from error
            return value

    class IdeaRevisionArguments(BaseModel):
        model_config = ConfigDict(extra='forbid', strict=True,
            json_schema_extra={'oneOf': [
                {'required': ['document'], 'not': {'anyOf': [
                    {'required': ['content']}, {'required': ['base_sha256']}, {'required': ['edits']}]}},
                {'required': ['content'], 'not': {'anyOf': [
                    {'required': ['document']}, {'required': ['base_sha256']}, {'required': ['edits']}]}},
                {'required': ['base_sha256', 'edits'], 'not': {'anyOf': [
                    {'required': ['document']}, {'required': ['content']}]}}]})
        document: IdeaDocument | None = None
        content: str | None = None
        base_sha256: str | None = Field(default=None, min_length=64, max_length=64, pattern='^[0-9a-f]{64}$')
        edits: list[RevisionEdit] | None = Field(default=None, min_length=1)

        @model_validator(mode='before')
        @classmethod
        def exactly_one(cls, value):
            if not isinstance(value, dict) or set(value) not in ({'document'}, {'content'}, {'base_sha256', 'edits'}):
                raise ValueError('Choose document, content, or base_sha256 and edits')
            if any(item is None for item in value.values()):
                raise ValueError('Submission arguments must not be null')
            return value

    return IdeaRevisionArguments


def _literature_submission_models():
    """Mirror existing literature field types; frozen source membership stays external."""
    from typing import Annotated
    from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

    Text = Annotated[str, StringConstraints(strict=True, min_length=1, pattern=r'\S')]

    class LiteratureSource(BaseModel):
        # validate_literature permits descriptive fields; preserve them verbatim.
        model_config = ConfigDict(extra='allow', strict=True)
        source_id: Text
        algorithm: Text
        venue_context: Text
        procedure: list[Text] = Field(min_length=1)
        assumptions: list[Text] = Field(min_length=1)
        reported_evidence: list[Text] = Field(min_length=1)
        limitations: list[Text] = Field(min_length=1)

    class LiteratureDocument(BaseModel):
        model_config = ConfigDict(extra='allow', strict=True)
        sources: list[LiteratureSource] = Field(min_length=3)
        synthesis: Text

        @model_validator(mode='after')
        def distinct_sources(self):
            ids = [row.source_id for row in self.sources]
            if len(ids) != len(set(ids)):
                raise ValueError('Duplicate literature source identity')
            return self

    class LiteratureArguments(BaseModel):
        model_config = ConfigDict(extra='forbid', strict=True,
            json_schema_extra={'oneOf': [
                {'required': ['document'], 'not': {'required': ['content']}},
                {'required': ['content'], 'not': {'required': ['document']}}]})
        document: LiteratureDocument | None = None
        content: str | None = None

        @model_validator(mode='before')
        @classmethod
        def exactly_one(cls, value):
            if not isinstance(value, dict) or set(value) not in ({'document'}, {'content'}):
                raise ValueError('Supply exactly one of document object or legacy content string')
            if next(iter(value.values())) is None:
                raise ValueError('Submission argument must not be null')
            return value

    return LiteratureArguments


def _make_structured_idea_submission(directory, submitted, audit, submission_context=None, *, bind_identity=True, input_context=None):
    return _make_structured_submission('idea_generator', _idea_submission_models(), directory, submitted, audit,
                                      submission_context, bind_identity=bind_identity, input_context=input_context)


def _make_structured_literature_submission(directory, submitted, audit):
    return _make_structured_submission('literature_researcher', _literature_submission_models(), directory, submitted, audit)


def _make_structured_submission(role, Arguments, directory, submitted, audit, submission_context=None, *, bind_identity=True, input_context=None):
    """Share bounded artifact storage; role schemas and controller review remain separate."""
    from langchain_core.tools import tool
    name, artifact = ARTIFACTS[role]
    label = 'design' if role == 'idea_generator' else 'literature review'

    def record(accepted, reason=None, diagnostic=None):
        value = {'accepted': accepted, 'maximum_characters': maximum(MAX_CHARACTERS)}
        if reason is not None:
            value.update({'reason': text_limits(reason),
                'next_action': 'Correct the existing complete ' + label + ' and resubmit through the actual tool schema in this same role budget. No artifact was saved.'})
        if diagnostic is not None:
            value.update(diagnostic)
        if submission_context is not None:
            submission_context.finish(value, audit[-1] if audit else None)
        if audit:
            audit[-1].setdefault('design_submission_validation', []).append(value)
        return value

    def submit(document: dict | None = None, content: str | None = None) -> str:
        """Submit one complete document object or one legacy JSON-encoded content string."""
        if input_context is not None:
            rejection = input_context.submission_rejection()
            if rejection is not None:
                if submission_context is not None:
                    submission_context.finish(rejection, audit[-1] if audit else None)
                if audit:
                    audit[-1].setdefault('design_submission_validation', []).append(rejection)
                return json.dumps(rejection)
        try:
            if (document is None) == (content is None):
                raise ValueError('Supply exactly one of document object or legacy content string')
            if document is not None:
                # LangChain supplies the strict nested model after args validation.
                document = document.model_dump(mode='python') if hasattr(document, 'model_dump') else document
                if not isinstance(document, dict) or not document:
                    raise ValueError('document must be a nonempty JSON object')
                encoded = json.dumps(document, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
                if len(encoded) > ceiling(MAX_CHARACTERS):
                    raise ValueError('document must encode at most 24000 characters')
            else:
                # Preserve original content storage; complete role-specific schema
                # and frozen membership checks still run in the campaign controller.
                if not isinstance(content, str) or not content.strip() or len(content) > ceiling(MAX_CHARACTERS):
                    raise ValueError('content must be nonempty JSON and at most 24000 characters')
                document = json.loads(content, parse_constant=_reject_constant, object_pairs_hook=_unique_object)
                if not isinstance(document, dict) or not document:
                    raise ValueError('Expected a nonempty object')
                encoded = json.dumps(document, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
            # Both object and legacy-content paths must be encodable before open.
            encoded.encode('utf-8')
        except (ValueError, TypeError, RecursionError):
            # Reasons originate in local validation; never expose submitted values.
            reason = ('Submission must be a complete finite JSON object within 24000 characters; '
                      'legacy content must also have unique keys; all text must be valid UTF-8')
            return json.dumps(record(False, reason))
        with (directory / artifact).open('x', encoding='utf-8') as stream:
            stream.write(encoded)
        submitted.append('Saved ' + artifact + '; claims and design still require controller review.')
        record(True)
        return submitted[-1]

    if role == 'idea_generator':
        submit.__doc__ = 'Submit the complete design as a document object. Prefer document over the legacy JSON-encoded content string; supply exactly one, never both. Required fields and types follow the schema. Frozen source membership and scientific review remain mandatory controller checks. No implementation or measured-performance claim is accepted here.'
    else:
        submit.__doc__ = 'Submit the complete literature review as a document object. Prefer document over the legacy JSON-encoded content string; supply exactly one, never both. Required fields and types follow the schema. Frozen source membership and scientific review remain mandatory controller checks. No missing field or source identity is inferred or repaired.'
    submission = bind_submission_tool(name, submit, Arguments, submission_context if bind_identity else None)

    def argument_error(error):
        diagnostic = schema_error_diagnostic(error, Arguments.model_json_schema())
        reason = _schema_reason(diagnostic)
        return json.dumps(record(False, reason, diagnostic))
    submission.handle_validation_error = argument_error
    return submission


def _schema_reason(diagnostic):
    locations = [entry['loc'] for entry in diagnostic['errors']]
    if any(not path for path in locations):
        return 'Submission mode or root arguments do not match the actual tool schema'
    if any(path[0] == 'document' for path in locations):
        return 'Submitted document fields do not match the required schema'
    return 'Submission argument fields do not match the required schema'


class _DesignRevisionError(ValueError):
    """A local rejection; context may preview the already-delivered frozen base."""

    def __init__(self, reason, diagnostic=None):
        super().__init__(reason)
        self.diagnostic = diagnostic


def revision_base_sha256(text):
    """Bind exact controller-supplied text, including its whitespace and newline."""
    if not isinstance(text, str):
        raise ValueError('Revision base must be immutable JSON text')
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def _strict_json_value(value, active=None):
    """Reject Python-only values and cycles instead of letting JSON coerce them."""
    if type(value) in (type(None), bool, str, int):
        return
    if type(value) is float:
        if not math.isfinite(value):
            raise _DesignRevisionError('nonfinite_value')
        return
    if type(value) not in (dict, list):
        raise _DesignRevisionError('non_json_value')
    active = set() if active is None else active
    if id(value) in active:
        raise _DesignRevisionError('cyclic_value')
    active.add(id(value))
    try:
        if type(value) is dict:
            if any(type(key) is not str for key in value):
                raise _DesignRevisionError('non_string_object_key')
            children = value.values()
        else:
            children = value
        for child in children:
            _strict_json_value(child, active)
    finally:
        active.remove(id(value))


def _revision_pointer(path):
    if not isinstance(path, str) or not path.startswith('/'):
        raise _DesignRevisionError('non_root_existing_pointer_required')
    tokens = path[1:].split('/')
    if any(re.search(r'~(?![01])', token) for token in tokens):
        raise _DesignRevisionError('invalid_pointer_escape')
    return tuple(token.replace('~1', '/').replace('~0', '~') for token in tokens)


def _revision_pointer_identity(tokens):
    """Bound displayed paths while retaining identity of the complete base path."""
    pointer = ''.join('/' + token.replace('~', '~0').replace('/', '~1') for token in tokens)
    return {'pointer': pointer[:256], 'pointer_truncated': len(pointer) > 256,
            'pointer_sha256': hashlib.sha256(pointer.encode('utf-8')).hexdigest()}


def _revision_value_preview(value):
    # Only the validated frozen base reaches this helper, never replacement or
    # expected values. JSON text is a preview, not an executable proposed edit.
    encoded = json.dumps(value, ensure_ascii=True, allow_nan=False, separators=(',', ':'))
    return {'json_preview': encoded[:160], 'preview_truncated': len(encoded) > 160,
            'json_type': {dict: 'object', list: 'array', str: 'string', int: 'integer',
                          float: 'number', bool: 'boolean', type(None): 'null'}[type(value)]}


def _revision_target_context(current, resolved_tokens, token_index=None):
    context = {'source': 'controller_frozen_previous_design', 'resolved_target':
               _revision_pointer_identity(resolved_tokens), 'array_indexing': 'zero_based_positions_not_printed_labels'}
    if token_index is not None:
        context['failed_token_index'] = token_index
    if type(current) is list:
        context.update(array_length=len(current), valid_index_min=0 if current else None,
                       valid_index_max=len(current) - 1 if current else None)
        context['existing_targets'] = [
            {**_revision_pointer_identity((*resolved_tokens, str(index))), **_revision_value_preview(value)}
            for index, value in enumerate(current[:4])]
        context['existing_targets_omitted'] = max(0, len(current) - 4)
    else:
        context['current_value'] = _revision_value_preview(current)
    return {'category': 'design_revision_target', 'target_context': context}


def _revision_target(document, tokens):
    current = document
    for index, token in enumerate(tokens):
        reason = None
        if type(current) is dict:
            if token not in current:
                reason = 'pointer_does_not_exist'
            key = token
        elif type(current) is list:
            if not re.fullmatch(r'0|[1-9][0-9]*', token):
                reason = 'noncanonical_array_index'
            # A longer decimal index cannot fit within the existing list.
            elif len(token) > len(str(len(current))):
                reason = 'array_index_out_of_range'
            else:
                key = int(token)
                if key >= len(current):
                    reason = 'array_index_out_of_range'
        else:
            reason = 'pointer_crosses_scalar'
        if reason is not None:
            raise _DesignRevisionError(reason, _revision_target_context(current, tokens[:index], index))
        if index == len(tokens) - 1:
            return current, key
        current = current[key]
    raise _DesignRevisionError('root_replacement_forbidden')


def _revision_values_equal(left, right):
    """Exact JSON types/values; object member order has no semantic significance."""
    if type(left) is not type(right):
        return False
    if type(left) is dict:
        return left.keys() == right.keys() and all(_revision_values_equal(left[key], right[key]) for key in left)
    if type(left) is list:
        return len(left) == len(right) and all(_revision_values_equal(a, b) for a, b in zip(left, right))
    return left == right


def _apply_design_revision(base_document, edits):
    """Validate the entire independent edit batch before mutating a deep copy."""
    if type(edits) is not list or not edits:
        raise _DesignRevisionError('nonempty_edit_list_required')
    normalized = []
    for edit_index, edit in enumerate(edits):
        try:
            if type(edit) is not dict or set(edit) not in ({'path', 'value'}, {'path', 'value', 'expected_old_value'}):
                raise _DesignRevisionError('edit_requires_path_value_and_optional_expected_old_value')
            tokens = _revision_pointer(edit['path'])
            _strict_json_value(edit['value'])
            parent, key = _revision_target(base_document, tokens)
            if 'expected_old_value' in edit:
                _strict_json_value(edit['expected_old_value'])
                if not _revision_values_equal(parent[key], edit['expected_old_value']):
                    raise _DesignRevisionError('expected_old_value_mismatch',
                        _revision_target_context(parent[key], tokens))
            normalized.append((tokens, edit['value']))
        except _DesignRevisionError as error:
            diagnostic = dict(error.diagnostic or {'category': 'design_revision_target'})
            diagnostic['edit_index'] = edit_index
            diagnostic['edit_indexing'] = 'zero_based'
            raise _DesignRevisionError(str(error), diagnostic) from error
    ordered = sorted(tokens for tokens, _ in normalized)
    for previous, current in zip(ordered, ordered[1:]):
        if current[:len(previous)] == previous:
            raise _DesignRevisionError('duplicate_or_overlapping_paths')
    result = copy.deepcopy(base_document)
    for tokens, value in normalized:
        parent, key = _revision_target(result, tokens)
        parent[key] = copy.deepcopy(value)
    return result


def _make_revision_idea_submission(directory, submitted, audit, revision_base, submission_context=None, input_context=None):
    """Offer exact model-authored replacements against a captured valid proposal."""
    from pydantic import ValidationError
    original = _make_structured_idea_submission(directory, submitted, audit, submission_context, bind_identity=False, input_context=input_context)
    try:
        base_digest = revision_base_sha256(revision_base)
        if not revision_base.strip() or len(revision_base) > ceiling(MAX_CHARACTERS):
            raise ValueError('Invalid revision base length')
        base_document = json.loads(revision_base, parse_constant=_reject_constant, object_pairs_hook=_unique_object)
        _strict_json_value(base_document)
        original.args_schema.model_validate({'document': base_document})
    except (ValueError, TypeError, RecursionError) as error:
        raise ValueError('Controller revision base must be a valid complete design within 24000 characters') from error

    def reject(reason, diagnostic=None):
        value = {'accepted': False, 'maximum_characters': maximum(MAX_CHARACTERS),
            'reason': 'Design revision rejected: ' + reason,
            'revision_base_sha256': base_digest,
            'next_action': 'Correct only your explicit edits or submit a complete valid design within the same role budget. No artifact was saved.'}
        if diagnostic is not None:
            value.update(diagnostic)
        if submission_context is not None:
            submission_context.finish(value, audit[-1] if audit else None)
        if audit:
            audit[-1].setdefault('design_submission_validation', []).append(value)
        return json.dumps(value)

    def submit(document: dict | None = None, content: str | None = None,
               base_sha256: str | None = None, edits: list | None = None) -> str:
        """Submit a complete design or explicit replacements on the frozen previous design."""
        if base_sha256 is None and edits is None:
            if document is not None and content is None:
                value = document.model_dump(mode='python') if hasattr(document, 'model_dump') else document
                return original.invoke({'document': value})
            if content is not None and document is None:
                return original.invoke({'content': content})
            return reject('choose_exactly_one_submission_mode')
        try:
            if document is not None or content is not None:
                raise _DesignRevisionError('choose_exactly_one_submission_mode')
            if base_sha256 != base_digest:
                raise _DesignRevisionError('base_sha256_mismatch')
            values = [edit.model_dump(mode='python', exclude_unset=True) if hasattr(edit, 'model_dump') else edit for edit in edits] if isinstance(edits, list) else edits
            _strict_json_value(values)
            edit_json = json.dumps(values, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
            transport_json = json.dumps({'base_sha256': base_sha256, 'edits': values}, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
            if len(transport_json.encode('utf-8')) > ceiling(256000):
                raise _DesignRevisionError('revision_edits_exceed_transport_limit')
            result = _apply_design_revision(base_document, values)
            validated = original.args_schema.model_validate({'document': result})
            materialized = validated.document.model_dump(mode='python')
            encoded = json.dumps(materialized, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
            if len(encoded) > ceiling(MAX_CHARACTERS):
                raise _DesignRevisionError('complete_design_exceeds_24000_characters')
            encoded_bytes = encoded.encode('utf-8')
        except ValidationError as error:
            diagnostic = schema_error_diagnostic(error, original.args_schema.model_json_schema())
            diagnostic['validation_stage'] = 'materialized_revision_document'
            return reject('explicit edits produced a document that fails the existing schema', diagnostic)
        except _DesignRevisionError as error:
            return reject(str(error), error.diagnostic)
        except (ValueError, TypeError, RecursionError):
            return reject('complete_design_must_match_existing_schema_and_finite_json')
        previous_submissions = len(submitted)
        answer = original.invoke({'document': materialized})
        if len(submitted) != previous_submissions + 1:
            return answer
        saved_digest = hashlib.sha256((directory / 'design-proposal.json').read_bytes()).hexdigest()
        if saved_digest != hashlib.sha256(encoded_bytes).hexdigest():
            raise RuntimeError('Saved design differs from the validated revision')
        if audit:
            audit[-1].setdefault('design_revision', []).append({'accepted': True,
                'base_sha256': base_digest,
                'edits_sha256': hashlib.sha256(edit_json.encode('utf-8')).hexdigest(),
                'edit_count': len(values), 'paths': [edit['path'] for edit in values],
                'materialized_sha256': saved_digest,
                'controller_source_membership_and_review_required': True})
        return answer

    submit.__doc__ = idea_submission_instruction(True, base_digest)
    Arguments = _idea_submission_models(revision=True)
    submission = bind_submission_tool('submit_ideas', submit, Arguments, submission_context)
    submission.metadata = {'revision_base_sha256': base_digest}

    def argument_error(error):
        diagnostic = schema_error_diagnostic(error, Arguments.model_json_schema())
        diagnostic['validation_stage'] = 'revision_arguments'
        return reject(_schema_reason(diagnostic), diagnostic)
    submission.handle_validation_error = argument_error
    return submission


def _make_correctable_design_submission(directory, submitted, audit, contract, *, structured_document,
                                        revision_base=None, submission_context=None, input_context=None):
    """Validate before ending the worker; exact model-authored drafts support explicit edits."""
    from langchain_core.tools import tool
    from pydantic import ValidationError
    from .denovo_campaign import validate_design
    from .research_workflow import validate_combined
    if (type(contract) is not dict or set(contract) != {'source_ids', 'combined'}
            or type(contract['combined']) is not bool or type(contract['source_ids']) is not list
            or not contract['source_ids'] or any(type(x) is not str or not x for x in contract['source_ids'])
            or len(set(contract['source_ids'])) != len(contract['source_ids'])):
        raise ValueError('Invalid controller design validation contract')
    source_ids = frozenset(contract['source_ids'])
    validator = validate_combined if contract['combined'] else validate_design
    Arguments = _idea_submission_models(revision=True, combined=contract['combined'])
    complete_schema = _idea_submission_models(combined=contract['combined'])
    bases = {}
    latest = None

    def retain(document):
        nonlocal latest
        encoded = json.dumps(document, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
        raw = encoded.encode('utf-8')
        digest = hashlib.sha256(raw).hexdigest()
        relative = 'rejected-design/' + digest + '.json'
        path = directory / relative
        path.parent.mkdir(exist_ok=True)
        if path.exists():
            if path.read_bytes() != raw:
                raise RuntimeError('Retained design draft integrity failure')
        else:
            with path.open('xb') as stream:
                stream.write(raw)
        bases[digest] = (copy.deepcopy(document), path, raw)
        latest = {'repair_base_sha256': digest, 'rejected_draft_path': relative,
                  'draft_status': 'unaccepted_model_draft'}
        return digest

    # An existing review-revision base keeps its exact published hash/whitespace.
    if revision_base is not None:
        base = json.loads(revision_base, parse_constant=_reject_constant, object_pairs_hook=_unique_object)
        _strict_json_value(base)
        complete_schema.model_validate({'document': base})
        validator(base, source_ids)
        digest = revision_base_sha256(revision_base)
        path = directory / 'previous_design.json'
        if path.read_text(encoding='utf-8') != revision_base:
            raise RuntimeError('Controller revision base identity changed')
        bases[digest] = (copy.deepcopy(base), path, revision_base.encode('utf-8'))
        latest = {'repair_base_sha256': digest, 'rejected_draft_path': 'previous_design.json',
                  'draft_status': 'unimplemented_review_revision_base'}

    def record(accepted, reason=None, diagnostic=None):
        value = {'accepted': accepted, 'maximum_characters': maximum(MAX_CHARACTERS),
                 'controller_design_checks_applied': True}
        if reason is not None:
            value.update(reason=text_limits(reason),
                next_action='Correct the existing model-authored draft in this same session. Use exact-base edits or a complete corrected document; preserve untouched fields. No final artifact was saved.')
            if latest is not None:
                value.update(latest)
        if diagnostic:
            value.update(diagnostic)
        if submission_context is not None:
            submission_context.finish(value, audit[-1] if audit else None)
        if audit:
            audit[-1].setdefault('design_submission_validation', []).append(value)
        return json.dumps(value, ensure_ascii=True)

    def submit(document=None, content=None, base_sha256=None, edits=None):
        if input_context is not None:
            rejection = input_context.submission_rejection()
            if rejection is not None:
                return record(False, 'Mandatory revision input delivery incomplete', rejection)
        try:
            edit_mode = base_sha256 is not None or edits is not None
            if edit_mode:
                if document is not None or content is not None or base_sha256 not in bases:
                    raise _DesignRevisionError('Choose one mode and an exact registered repair_base_sha256')
                base, path, raw = bases[base_sha256]
                if path.read_bytes() != raw:
                    raise RuntimeError('Retained design draft integrity failure')
                values = [e.model_dump(mode='python', exclude_unset=True) if hasattr(e, 'model_dump') else e
                          for e in edits] if isinstance(edits, list) else edits
                document = _apply_design_revision(base, values)
            elif (document is None) == (content is None):
                raise ValueError('Supply exactly one complete document or content')
            elif content is not None:
                if not isinstance(content, str) or not content.strip():
                    raise ValueError('content must be complete JSON')
                document = json.loads(content, parse_constant=_reject_constant, object_pairs_hook=_unique_object)
            elif hasattr(document, 'model_dump'):
                document = document.model_dump(mode='python')
            _strict_json_value(document)
            if type(document) is not dict or not document:
                raise ValueError('Expected a nonempty design object')
            encoded = json.dumps(document, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
            raw = encoded.encode('utf-8')
            if len(encoded) > ceiling(MAX_CHARACTERS) or len(raw) > ceiling(256000):
                raise ValueError('Complete design exceeds the existing artifact transport bound')
        except _DesignRevisionError as error:
            return record(False, str(error), error.diagnostic)
        except (ValueError, TypeError, RecursionError):
            return record(False, 'Submission must be one complete finite JSON document or valid explicit edits within existing limits')

        # Keep the last structurally valid draft on failed edits, so a bad repair
        # cannot erase the earlier synthesis or any other accepted field.
        try:
            complete_schema.model_validate({'document': document})
        except ValidationError as error:
            return record(False, 'Complete design fields fail the required schema',
                          schema_error_diagnostic(error, complete_schema.model_json_schema()))
        try:
            validator(document, source_ids)
        except ValueError as error:
            retain(document)
            return record(False, str(error))
        with (directory / 'design-proposal.json').open('xb') as stream:
            stream.write(raw)
        submitted.append('Saved design-proposal.json after unchanged controller design checks; independent review and measurement remain required.')
        record(True)
        if edit_mode and audit:
            audit[-1].setdefault('design_revision', []).append({
                'accepted': True, 'base_sha256': base_sha256, 'edit_count': len(values),
                'paths': [v['path'] for v in values], 'materialized_sha256': hashlib.sha256(raw).hexdigest(),
                'controller_source_membership_and_review_required': True})
        return submitted[-1]

    if structured_document:
        submit.__doc__ = ('Submit a complete design document, legacy content, or exact-base edits against a registered rejected draft. '
                          'On rejection use repair_base_sha256 returned by this tool. Edits replace existing JSON Pointers only; '
                          'all other fields remain identical. The complete design and integrated literature are validated before saving.')
        submission = bind_submission_tool('submit_ideas', submit, Arguments, submission_context)
        def argument_error(error):
            return record(False, 'Submitted design arguments fail the required schema',
                          schema_error_diagnostic(error, Arguments.model_json_schema()))
        submission.handle_validation_error = argument_error
        return submission

    @tool('submit_ideas')
    def native_submit(content: str) -> str:
        """Submit the complete design JSON content; failed validation keeps this session and its draft."""
        return submit(content=content)
    return native_submit
