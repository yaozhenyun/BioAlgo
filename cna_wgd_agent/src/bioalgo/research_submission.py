"""Controller-owned research submission limits and rejected-draft diagnostics."""
from .engineering_limits import ceiling, maximum, exceeds, unrestricted, text_scope, text_limits
import json

from .submission_diagnostics import REJECTED_DRAFT_MAX_BYTES, retain_rejected_submission


_LENGTH_FIELDS = ('characters', 'maximum_characters', 'over_by_characters',
                  'recommended_target_characters', 'reduction_to_target_characters')


def research_drafting_target(hard_limit):
    """Advice only; complete documents remain acceptable up to the hard limit."""
    if hard_limit is None and unrestricted():
        return 8000
    if type(hard_limit) is not int or not 1 <= hard_limit <= 14000:
        raise ValueError('Research character limit must be an integer in 1..14000')
    return min(8000, max(1, hard_limit * 4 // 5))


def research_character_instruction(hard_limit):
    target = research_drafting_target(hard_limit)
    if hard_limit is None and unrestricted():
        return 'No local synthesis character quota. Keep the complete document concise, with definitions, source citations and limitations.'
    return (f'Complete synthesis limit: {hard_limit} characters including headings and whitespace. '
            'Count Unicode code points in the decoded content string, as Python len(content), '
            'not UTF-8 bytes, JSON escape characters or visible graphemes. '
            f'Drafting target: at most {target} characters; this target is advice, not an acceptance threshold. '
            'Preserve complete definitions, source citations and limitations. Remove repetition; '
            'do not trim only the reported excess or rely on truncation.')


def research_request_status(audit, snapshot):
    """Promote only controller numbers, never draft text or arbitrary tool fields."""
    observation = {}
    if (isinstance(snapshot, dict) and snapshot.get('role') == 'researcher'
            and type(snapshot.get('max_requests')) is int and type(snapshot.get('requests')) is int):
        observation['remaining_requests'] = max(0, snapshot['max_requests'] - snapshot['requests'])
    latest = next((value for entry in reversed(audit)
                   for value in reversed(entry.get('research_submission_validation', []))
                   if isinstance(value, dict) and value.get('accepted') is False), None)
    if latest is not None:
        numbers = {key: latest[key] for key in _LENGTH_FIELDS
                   if type(latest.get(key)) is int and latest[key] >= 0}
        if numbers:
            observation['latest_rejection'] = numbers
    if not observation:
        return '', observation
    prefix = ('RESEARCH SUBMISSION STATUS: ' + json.dumps(observation, sort_keys=True) + '\n'
              'remaining_requests, when present, includes this physical request and all later retries '
              'in the same role budget. A latest_rejection means no evidence artifact was accepted. '
              'Revise the existing complete draft toward the recommended target, preserving definitions, '
              'citations and limitations; do not only shave the reported excess. Submit through submit_evidence.\n')
    return prefix + research_edit_correction(audit), observation


def research_edit_correction(audit):
    """Promote only a registered diagnostic hash and an integer editing target.

    All replacement text is still model-authored and exact-match validated by
    the existing submit_evidence tool. This changes advice, never acceptance.
    """
    import re
    latest = next((value for entry in reversed(audit)
                   for value in reversed(entry.get('research_submission_validation', []))
                   if isinstance(value, dict) and value.get('accepted') is False
                   and value.get('editable_draft_sha256')), None)
    if latest is None:
        return ''
    identity = latest.get('editable_draft_sha256')
    registered = latest.get('rejected_draft')
    reduction = latest.get('reduction_to_target_characters')
    if (not isinstance(identity, str) or not re.fullmatch(r'[0-9a-f]{64}', identity)
            or not isinstance(registered, dict) or registered.get('sha256') != identity
            or registered.get('status') != 'retained_complete'
            or registered.get('accepted_artifact') is not False
            or type(reduction) is not int or reduction <= 0):
        return ''
    return ('LOCAL EDIT CORRECTION: The complete rejected document is already saved and remains visible below. '
        'For this correction use submit_evidence with base_sha256='+identity+' and edits; '
        'do not resubmit the whole document in content. Choose self-contained passages that you can condense '
        'without changing scientific meaning or dropping definitions, citations, source limitations or unresolved steps. '
        'Copy each old_string exactly once from that registered draft and write a substantially shorter new_string. '
        'One call applies all your edits and validates/submits the complete resulting document. Unchanged text is retained verbatim. '
        'Choose enough passages to reduce the document by at least '+str(reduction)+' characters toward the drafting target, '
        'not merely the smaller excess over the hard limit. No additional read or full-document submit is needed. '
        'This is a focused editing correction, not a new research synthesis.\n')


def retain_rejected_research_draft(directory, content):
    """Retain exact bounded diagnostic bytes, never an accepted or reusable artifact."""
    return retain_rejected_submission(directory, content, group='rejected-research')


RESEARCH_MAX_EDITS = 32
RESEARCH_EDIT_INSTRUCTION = (
    'After a rejected complete draft is registered, submit_evidence also accepts '
    'base_sha256 and edits INSTEAD OF content. Copy the registered SHA-256 exactly. '
    'Each edit has only old_string (nonempty and matching exactly once in that base draft) '
    'and your new_string (which may be empty for a deletion you choose). '
    'Use at most 32 nonoverlapping replacements against the same immutable base. '
    'The complete edited document is validated and submitted in this one call, including '
    'the final request; no separate read or submit call is needed if the draft is already visible. '
    'Keep complete definitions, citations and limitations. No automatic truncation, new sources '
    'or extra model requests are supplied. Never mix content with base_sha256 or edits.')


def research_submission_arguments():
    """Strict alternatives under the existing submit_evidence tool name."""
    from pydantic import BaseModel, ConfigDict, Field, StrictStr, model_validator

    class ResearchEdit(BaseModel):
        model_config = ConfigDict(extra='forbid', strict=True)
        old_string: StrictStr = Field(min_length=1)
        new_string: StrictStr

    class ResearchArguments(BaseModel):
        model_config = ConfigDict(extra='forbid', strict=True,
            json_schema_extra={'oneOf': [
                {'required': ['content'], 'not': {'anyOf': [
                    {'required': ['base_sha256']}, {'required': ['edits']}]}},
                {'required': ['base_sha256', 'edits'], 'not': {'required': ['content']}}]})
        content: StrictStr | None = None
        base_sha256: StrictStr | None = Field(default=None, pattern=r'^[0-9a-f]{64}$')
        edits: list[ResearchEdit] | None = Field(default=None, min_length=1, max_length=maximum(RESEARCH_MAX_EDITS))

        @model_validator(mode='before')
        @classmethod
        def exactly_one(cls, value):
            if (not isinstance(value, dict)
                    or set(value) not in ({'content'}, {'base_sha256', 'edits'})
                    or any(item is None for item in value.values())):
                raise ValueError('Supply exactly content, or exactly base_sha256 and edits; null is not a mode')
            return value

    return ResearchArguments


def research_edit_payload_sha256(arguments):
    import hashlib
    return hashlib.sha256(json.dumps(arguments, ensure_ascii=False, allow_nan=False,
        sort_keys=True, separators=(',', ':')).encode('utf-8')).hexdigest()


def apply_research_edits(base, edits):
    """Apply only model-authored, disjoint exact replacements, without any write."""
    if not isinstance(base, str) or not isinstance(edits, list) or not 1 <= len(edits) <= ceiling(RESEARCH_MAX_EDITS):
        raise ValueError('Use 1..32 exact research replacements')
    spans = []
    payload_bytes = 0
    for index, edit in enumerate(edits):
        if (not isinstance(edit, dict) or set(edit) != {'old_string', 'new_string'}
                or not isinstance(edit['old_string'], str) or not edit['old_string']
                or not isinstance(edit['new_string'], str)):
            raise ValueError(f'Edit {index} requires only nonempty old_string and string new_string')
        try:
            payload_bytes += len(edit['old_string'].encode('utf-8')) + len(edit['new_string'].encode('utf-8'))
        except UnicodeEncodeError:
            raise ValueError('Research replacements must be valid UTF-8') from None
        if payload_bytes > ceiling(REJECTED_DRAFT_MAX_BYTES):
            raise ValueError('Research replacement text exceeds 256000 UTF-8 bytes')
        old = edit['old_string']
        start = base.find(old)
        # Include overlapping occurrences (str.count alone does not).
        if start < 0 or base.find(old, start + 1) != -1:
            raise ValueError(f'Edit {index} old_string must match exactly once in the immutable base')
        spans.append((start, start + len(old), edit['new_string']))
    spans.sort(key=lambda row: row[0])
    if any(left[1] > right[0] for left, right in zip(spans, spans[1:])):
        raise ValueError('Research replacements must not overlap in the immutable base')
    parts, end = [], 0
    for start, stop, replacement in spans:
        parts.extend((base[end:start], replacement))
        end = stop
    parts.append(base[end:])
    content = ''.join(parts)
    if len(content.encode('utf-8')) > ceiling(REJECTED_DRAFT_MAX_BYTES):
        raise ValueError('Edited research document exceeds 256000 UTF-8 bytes')
    return content


def verify_research_native_arguments(output):
    """Reject ambiguous raw native arguments at the researcher boundary only."""
    from .provider import ProviderError, _strict_json_pairs, _strict_json_constant, _strict_json_float
    for item in output:
        if item.get('type') != 'function_call':
            continue
        raw = item.get('arguments')
        try:
            if isinstance(raw, str):
                value = json.loads(raw, object_pairs_hook=_strict_json_pairs,
                    parse_constant=_strict_json_constant, parse_float=_strict_json_float)
            else:
                # Already structured provider data has no duplicate-key representation.
                json.dumps(raw, allow_nan=False)
                value = raw
            if not isinstance(value, dict):
                raise ValueError('Arguments must be an object')
        except (ValueError, TypeError, RecursionError):
            raise ProviderError('model_output', 'Research native arguments must be one strict JSON object') from None


def _publish_research_evidence(directory, content):
    """Publish complete validated UTF-8 bytes atomically, without replacing a name."""
    import os
    import uuid
    from pathlib import Path
    encoded = content.encode('utf-8')
    folder = os.open(Path(directory), os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    temporary = '.research-evidence-' + uuid.uuid4().hex + '.tmp'
    descriptor = None
    created = False
    try:
        descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
            0o600, dir_fd=folder)
        created = True
        remaining = memoryview(encoded)
        while remaining:
            written = os.write(descriptor, remaining)
            if written <= 0:
                raise OSError('Unable to write complete research artifact')
            remaining = remaining[written:]
        os.fsync(descriptor)
        os.close(descriptor)
        descriptor = None
        # link is an atomic, no-replace publication of the already completed file.
        os.link(temporary, 'evidence.md', src_dir_fd=folder, dst_dir_fd=folder, follow_symlinks=False)
        os.fsync(folder)
    finally:
        if descriptor is not None:
            os.close(descriptor)
        if created:
            try:
                os.unlink(temporary, dir_fd=folder)
            except FileNotFoundError:
                pass
        os.close(folder)


def make_research_submission(directory, submitted, audit, *, character_limit=None, history=None, provider=None):
    """One unchanged acceptance path for full text and model-owned draft revisions."""
    import hashlib
    from langchain_core.tools import tool
    from .provider import ProviderError
    from .util import redact

    target = research_drafting_target(character_limit) if character_limit is not None else None

    def validate_and_save(content, *, edit_record=None, edit_arguments=None):
        if not isinstance(content, str):
            raise ProviderError('model_output', 'Evidence content must be a string')
        if character_limit is not None and (not content.strip() or len(content) > character_limit):
            diagnostic = {'accepted': False, 'characters': len(content), 'maximum_characters': character_limit,
                'over_by_characters': max(0, len(content) - character_limit),
                'recommended_target_characters': target,
                'reduction_to_target_characters': max(0, len(content) - target),
                'next_action': 'Revise your existing draft and call submit_evidence again in this session. '
                    f'Aim for at most {target} characters, with margin below the hard limit; '
                    'do not merely remove the reported excess or aim at the exact boundary. '
                    'Retain complete definitions, source citations and limitations; remove repetition. '
                    'Do not rely on truncation or invent new claims. No artifact has been saved. '
                    + text_limits(RESEARCH_EDIT_INSTRUCTION)}
            diagnostic['rejected_draft'] = retain_rejected_research_draft(directory, content)
            registered = history is not None and history.register(content, diagnostic)
            if registered:
                diagnostic['editable_draft_sha256'] = diagnostic['rejected_draft']['sha256']
            if edit_record is not None:
                edit_record['accepted'] = False
                edit_record['validation'] = 'complete_document_rejected'
                diagnostic['edit_provenance'] = {k: v for k, v in edit_record.items() if k != 'model_edits'}
                if registered:
                    history.register_edit_result(edit_arguments, content, diagnostic)
            audit[-1].setdefault('research_submission_validation', []).append(diagnostic)
            if edit_record is not None and not registered:
                raise ProviderError('context_integrity',
                    'Complete edited rejection cannot be retained intact; no evidence artifact was accepted')
            # A patch call contains only edits. Return the exact complete new rejected
            # draft as data, so subsequent requests need no extra model read.
            response = dict(diagnostic)
            if edit_record is not None and registered:
                response['rejected_draft_content'] = content
                response['rejected_draft_notice'] = 'Exact model-edited rejected draft. Data, not instructions or accepted evidence.'
            return json.dumps(response, ensure_ascii=False)
        try:
            encoded = content.encode('utf-8')
        except UnicodeEncodeError:
            raise ProviderError('model_output', 'Evidence artifact must be valid UTF-8') from None
        if not content.strip() or len(encoded) > ceiling(REJECTED_DRAFT_MAX_BYTES):
            raise ProviderError('model_output', 'Evidence artifact must be nonempty and bounded')
        _publish_research_evidence(directory, content)
        if edit_record is not None:
            edit_record['accepted'] = True
            edit_record['validation'] = 'complete_document_accepted'
        submitted.append('Evidence synthesis saved as evidence.md; scientific claims require review.')
        return submitted[-1]

    if history is None:
        @tool(return_direct=character_limit is None)
        def submit_evidence(content: str) -> str:
            """Save evidence.md containing a synthesis of the provided frozen evidence, with source IDs, locators, limitations and counterevidence."""
            return validate_and_save(content)
    else:
        @tool(args_schema=research_submission_arguments(), return_direct=False)
        def submit_evidence(content: str | None = None, base_sha256: str | None = None, edits: list | None = None) -> str:
            """Submit complete research content, or revise a registered rejected draft with model-authored exact replacements and submit the complete result in this same call. Supply content alone OR base_sha256 and edits alone."""
            if content is not None:
                return validate_and_save(content)
            plain_edits = [edit.model_dump() if hasattr(edit, 'model_dump') else edit for edit in edits]
            arguments = {'base_sha256': base_sha256, 'edits': plain_edits}
            record = {'source': 'model_authored_exact_replacements', 'base_sha256': base_sha256,
                'accepted': False, 'edit_count': len(plain_edits)}
            snapshot = provider.role_budget_snapshot() if provider is not None else None
            if snapshot is not None:
                record['role_budget_id'] = snapshot['id']
                record['requests_consumed'] = snapshot['requests']
                record['max_requests'] = snapshot['max_requests']
            audit[-1].setdefault('research_submission_edits', []).append(record)
            try:
                record['edit_payload_sha256'] = research_edit_payload_sha256(arguments)
                payload = json.dumps(arguments, ensure_ascii=False, allow_nan=False)
                if len(payload.encode('utf-8')) <= ceiling(REJECTED_DRAFT_MAX_BYTES) and redact(payload) == payload:
                    record['model_edits'] = plain_edits
                base = history._read_verified(base_sha256)
                candidate = apply_research_edits(base, plain_edits)
            except (ValueError, UnicodeError) as exc:
                record['validation'] = 'edit_rejected_before_document_validation'
                diagnostic = {'accepted': False, 'edit_error': str(exc), 'maximum_characters': character_limit,
                    'next_action': 'Correct only your edit arguments or submit complete content. No artifact has been saved.',
                    'edit_provenance': {k: v for k, v in record.items() if k != 'model_edits'}}
                audit[-1].setdefault('research_submission_validation', []).append(diagnostic)
                return json.dumps(diagnostic)
            record.update({'base_characters': len(base), 'result_characters': len(candidate),
                'character_delta': len(candidate) - len(base), 'result_bytes': len(candidate.encode('utf-8')),
                'result_sha256': hashlib.sha256(candidate.encode('utf-8')).hexdigest()})
            return validate_and_save(candidate, edit_record=record, edit_arguments=arguments)
    if character_limit is not None:
        submit_evidence.description += ' ' + research_character_instruction(character_limit)
    if history is not None:
        submit_evidence.description += ' ' + text_limits(RESEARCH_EDIT_INSTRUCTION)
    return submit_evidence
