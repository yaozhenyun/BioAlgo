"""Offline regressions for exact research revisions in the unchanged submit tool."""
import copy
import hashlib
import json
import os
from pathlib import Path

import pytest
from pydantic import ValidationError

from bioalgo.provider import Provider, ProviderError
from bioalgo.research_history import RejectedResearchHistory
from bioalgo.research_submission import apply_research_edits, make_research_submission
from bioalgo.worker_context import request_characters
from test_research_submission_budget import worker
from test_analysis_submission import tool_response


def sha(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def draft():
    core = 'S1 section 2: estimator α; S2 limitations.\r\nDefinitions and counterevidence remain explicit.\n'
    redundant = 'REDUNDANT:' + 'x' * 300
    head = core + 'MARK000\n' + redundant + '\n'
    return head + 'Q' * (8769 - len(head))


def texts(value, depth=0):
    """Inspect actual messages, including native arguments and JSON-action envelopes."""
    if depth > 8:
        return []
    if isinstance(value, dict):
        return [item for part in value.values() for item in texts(part, depth + 1)]
    if isinstance(value, list):
        return [item for part in value for item in texts(part, depth + 1)]
    if not isinstance(value, str):
        return []
    result = [value]
    candidate = value.split('\n', 1)[1] if value.startswith('Tool result for ') else value
    try:
        decoded = json.loads(candidate)
    except (ValueError, TypeError):
        return result
    return result + texts(decoded, depth + 1)


def names_and_schema(payload, backend):
    if backend == 'native':
        tools = payload['tools']
    else:
        tools = json.JSONDecoder().raw_decode(payload['instructions'].split('Available tools:\n', 1)[1])[0]
        tools = [item['function'] for item in tools]
    return {item['name'] for item in tools}, next(item['parameters'] for item in tools if item['name'] == 'submit_evidence')


def graph_provider(tmp_path, monkeypatch, backend, transport):
    monkeypatch.setenv('LLM_API_KEY', 'fixture-key')
    provider = Provider(tmp_path / 'requests.jsonl', request_limit=None, max_retries=0)
    monkeypatch.setattr(provider, '_transport', transport)
    return provider


@pytest.mark.parametrize('backend', ['native', 'json_action'])
def test_same_tool_edits_complete_8769_draft_on_last_request_at_exact_8741_boundary(tmp_path, monkeypatch, backend):
    base = draft()
    old, new = 'REDUNDANT:' + 'x' * 300, 'REDUNDANT:' + 'x' * 272
    expected = base.replace(old, new)
    assert len(base) == 8769 and len(expected) == 8741
    calls = []
    frozen = 'S1 full frozen methods; S2 full frozen limitations; no omitted lessons.'
    def transport(payload):
        calls.append(copy.deepcopy(payload))
        assert any(frozen in item for item in texts(payload['input']))
        names, schema = names_and_schema(payload, backend)
        assert names == {'submit_evidence', 'read_rejected_research'}
        assert schema['additionalProperties'] is False and len(schema['oneOf']) == 2
        if len(calls) == 1:
            return tool_response(backend, 'submit_evidence', {'content': base}, 'initial')
        assert len(calls) == 2 and base in texts(payload['input'])
        assert any(sha(base) in item for item in texts(payload['input']))
        return tool_response(backend, 'submit_evidence',
            {'base_sha256': sha(base), 'edits': [{'old_string': old, 'new_string': new}]}, 'revision')
    provider = graph_provider(tmp_path, monkeypatch, backend, transport)
    with provider.role_budget('researcher', max_requests=2, timeout_seconds=600):
        result = worker(provider, backend, tmp_path / 'workers', 8741, frozen)
    assert provider.request_count == len(calls) == 2
    path = Path(result.workspace)
    assert (path / 'evidence.md').read_bytes() == expected.encode('utf-8')
    assert (path / 'diagnostics/rejected-research' / (sha(base) + '.txt')).read_bytes() == base.encode('utf-8')
    records = json.loads((path / 'tool_audit.json').read_text())
    edits = [item for record in records for item in record.get('research_submission_edits', [])]
    assert len(edits) == 1 and edits[0]['accepted'] is True
    assert edits[0]['base_sha256'] == sha(base) and edits[0]['result_sha256'] == sha(expected)
    assert edits[0]['requests_consumed'] == edits[0]['max_requests'] == 2
    assert not list(path.glob('.research-evidence-*.tmp'))


@pytest.mark.parametrize('backend', ['native', 'json_action'])
@pytest.mark.parametrize('accept_last', [False, True])
def test_twelve_edit_requests_keep_complete_latest_draft_and_same_budget(tmp_path, monkeypatch, backend, accept_last):
    state = {'draft': draft()}
    calls = []
    frozen = 'FULL FROZEN SOURCE S1 and S2 limitations.\n' * 400
    def transport(payload):
        calls.append(copy.deepcopy(payload))
        assert len(calls) <= 12
        assert any(frozen in item for item in texts(payload['input']))
        assert request_characters(payload['input'], payload['instructions'], payload.get('tools')) <= 180000
        if len(calls) == 1:
            return tool_response(backend, 'submit_evidence', {'content': state['draft']}, 'initial')
        previous = state['draft']
        assert previous in texts(payload['input'])
        old = f'MARK{len(calls)-2:03d}'
        new = f'MARK{len(calls)-1:03d}'
        edits = [{'old_string': old, 'new_string': new}]
        if len(calls) == 12 and accept_last:
            edits.append({'old_string': 'REDUNDANT:' + 'x' * 300, 'new_string': 'REDUNDANT:' + 'x' * 240})
        state['draft'] = apply_research_edits(previous, edits)
        return tool_response(backend, 'submit_evidence', {'base_sha256': sha(previous), 'edits': edits}, f'edit{len(calls)}')
    provider = graph_provider(tmp_path, monkeypatch, backend, transport)
    with provider.role_budget('researcher', max_requests=12, timeout_seconds=600):
        if accept_last:
            result = worker(provider, backend, tmp_path / 'workers', 8741, frozen)
            assert Path(result.workspace, 'evidence.md').read_bytes() == state['draft'].encode('utf-8')
        else:
            with pytest.raises(ProviderError) as caught:
                worker(provider, backend, tmp_path / 'workers', 8741, frozen)
            assert caught.value.category == 'role_request_limit'
            assert not list(tmp_path.rglob('evidence.md'))
    assert provider.request_count == len(calls) == 12
    audit_path, = (tmp_path / 'workers').rglob('tool_audit.json')
    records = json.loads(audit_path.read_text())
    edits = [item for record in records for item in record.get('research_submission_edits', [])]
    assert len(edits) == 11 and len({item['role_budget_id'] for item in edits}) == 1
    assert [item['requests_consumed'] for item in edits] == list(range(2, 13))
    if not accept_last:
        assert (audit_path.parent / 'diagnostics/rejected-research' / (sha(state['draft']) + '.txt')).read_text() == state['draft'].replace('\r\n', '\n')


def direct_tool(tmp_path, limit=8741):
    history = RejectedResearchHistory(tmp_path)
    audit, submitted = [{}], []
    tool = make_research_submission(tmp_path, submitted, audit, character_limit=limit, history=history)
    return tool, history, audit, submitted


def test_failed_batch_preserves_original_and_has_no_partial_accepted_artifact(tmp_path):
    tool, history, audit, submitted = direct_tool(tmp_path)
    base = draft()
    tool.invoke({'content': base})
    result = json.loads(tool.invoke({'base_sha256': sha(base), 'edits': [
        {'old_string': 'MARK000', 'new_string': 'MARK001'},
        {'old_string': 'text absent from original', 'new_string': ''}]}))
    assert result['accepted'] is False and 'exactly once' in result['edit_error']
    assert history._read_verified(sha(base)) == base
    assert len(history._approved) == 1 and not submitted and not (tmp_path / 'evidence.md').exists()
    assert audit[-1]['research_submission_edits'][-1]['validation'] == 'edit_rejected_before_document_validation'


@pytest.mark.parametrize('arguments', [
    {}, {'content': None}, {'content': True}, {'content': 123},
    {'base_sha256': '0' * 64}, {'edits': []},
    {'content': 'x', 'base_sha256': '0' * 64, 'edits': []},
    {'content': None, 'base_sha256': '0' * 64, 'edits': [{'old_string': 'a', 'new_string': ''}]},
    {'base_sha256': '../outside', 'edits': [{'old_string': 'a', 'new_string': ''}]},
    {'base_sha256': '0' * 64, 'edits': []},
    {'base_sha256': '0' * 64, 'edits': [{'old_string': '', 'new_string': 'x'}]},
    {'base_sha256': '0' * 64, 'edits': [{'old_string': 'a', 'new_string': 3}]},
    {'base_sha256': '0' * 64, 'edits': [{'old_string': 'a', 'new_string': '', 'path': 'evidence.md'}]},
    {'content': 'x', 'path': '../evidence.md'},
])
def test_argument_union_rejects_mixed_null_coerced_unknown_or_path_fields(tmp_path, arguments):
    tool, _, _, submitted = direct_tool(tmp_path)
    with pytest.raises(ValidationError):
        tool.invoke(arguments)
    assert not submitted and not list(tmp_path.iterdir())


def test_unknown_or_cross_session_hash_cannot_supply_edit_base(tmp_path):
    tool, _, _, submitted = direct_tool(tmp_path)
    result = json.loads(tool.invoke({'base_sha256': '0' * 64, 'edits': [{'old_string': 'x', 'new_string': ''}]}))
    assert result['accepted'] is False
    assert not submitted and not list(tmp_path.iterdir())


@pytest.mark.parametrize('base,edits', [
    ('aaaa', [{'old_string': 'aaa', 'new_string': ''}]),
    ('abcdef', [{'old_string': 'abc', 'new_string': ''}, {'old_string': 'bcd', 'new_string': ''}]),
    ('abcdef', [{'old_string': 'abc', 'new_string': 'NEW'}, {'old_string': 'NEW', 'new_string': ''}]),
    ('abcdef', [{'old_string': 'abc', 'new_string': '\ud800'}]),
    ('abcdef', [{'old_string': 'abc', 'new_string': 'x' * 256001}]),
])
def test_replacements_are_unique_nonoverlapping_utf8_and_bound_to_original(base, edits):
    with pytest.raises(ValueError):
        apply_research_edits(base, edits)


@pytest.mark.parametrize('change', ['tampered', 'symlink', 'missing'])
def test_edit_base_integrity_fails_closed(tmp_path, change):
    tool, _, _, submitted = direct_tool(tmp_path)
    base = draft()
    tool.invoke({'content': base})
    path = tmp_path / 'diagnostics/rejected-research' / (sha(base) + '.txt')
    if change == 'tampered':
        path.write_bytes(b'changed')
    elif change == 'missing':
        path.unlink()
    else:
        other = tmp_path / 'outside.txt'
        other.write_bytes(base.encode())
        path.unlink()
        path.symlink_to(other)
    with pytest.raises(ProviderError) as caught:
        tool.invoke({'base_sha256': sha(base), 'edits': [{'old_string': 'REDUNDANT:' + 'x' * 300, 'new_string': ''}]})
    assert caught.value.category == 'context_integrity'
    assert not submitted and not (tmp_path / 'evidence.md').exists()


def history_pair(arguments, validation, native, number):
    if native:
        return [{'type': 'function_call', 'name': 'submit_evidence', 'call_id': str(number), 'arguments': json.dumps(arguments)},
                {'type': 'function_call_output', 'call_id': str(number), 'output': json.dumps(validation)}]
    return [{'role': 'assistant', 'content': json.dumps({'tool': 'submit_evidence', 'arguments': arguments})},
            {'role': 'user', 'content': 'Tool result for submit_evidence:\n' + json.dumps(validation)}]


@pytest.mark.parametrize('native', [False, True])
def test_superseded_edited_full_draft_can_route_but_latest_stays_exact(tmp_path, native):
    tool, history, _, _ = direct_tool(tmp_path)
    base = draft()
    first = json.loads(tool.invoke({'content': base}))
    arguments = {'base_sha256': sha(base), 'edits': [{'old_string': 'MARK000', 'new_string': 'MARK001'}]}
    second = json.loads(tool.invoke(arguments))
    edited = apply_research_edits(base, arguments['edits'])
    assert second['rejected_draft_content'] == edited and history._read_verified(sha(edited)) == edited
    latest = base.replace('MARK000', 'MARK002')
    third = json.loads(tool.invoke({'content': latest}))
    task = {'role': 'user', 'content': 'FROZEN COMPLETE SOURCE'}
    inputs = [task] + history_pair({'content': base}, first, native, 1) + history_pair(arguments, second, native, 2) + history_pair({'content': latest}, third, native, 3)
    original = copy.deepcopy(inputs)
    maximum = request_characters(inputs) - len(base) - len(edited) // 2
    packed, routed = history.route(inputs, '', None, maximum)
    assert inputs == original and packed[0] == task and packed[-2:] == inputs[-2:]
    assert any(item['kind'] == 'edited_rejected_draft' for item in routed)
    assert request_characters(packed) <= maximum
    assert history._read_verified(sha(base)) == base and history._read_verified(sha(edited)) == edited


@pytest.mark.parametrize('backend', ['native', 'json_action'])
@pytest.mark.parametrize('bad_arguments', [
    '{"content":"first","content":"second"}',
    '{"base_sha256":"' + '0' * 64 + '","edits":[{"old_string":"a","old_string":"b","new_string":""}]}',
    '{"content":NaN}', '{"content":Infinity}', '{"content":1e999}',
])
def test_raw_duplicate_and_nonfinite_research_arguments_never_execute(tmp_path, monkeypatch, backend, bad_arguments):
    calls = []
    def transport(payload):
        calls.append(payload)
        assert len(calls) <= 3
        if backend == 'native':
            output = [{'type': 'function_call', 'call_id': 'invalid', 'name': 'submit_evidence', 'arguments': bad_arguments}]
        else:
            text = '{"tool":"submit_evidence","arguments":' + bad_arguments + '}'
            output = [{'type': 'message', 'role': 'assistant', 'content': [{'type': 'output_text', 'text': text}]}]
        return {'status': 'completed', 'output': output, 'usage': {'total_tokens': 1}}
    provider = graph_provider(tmp_path, monkeypatch, backend, transport)
    with provider.role_budget('researcher', max_requests=3, timeout_seconds=600):
        with pytest.raises(ProviderError):
            worker(provider, backend, tmp_path / 'workers', 8741)
    assert provider.request_count == len(calls) <= 3
    assert not list(tmp_path.rglob('evidence.md'))
    audit_path, = (tmp_path / 'workers').rglob('tool_audit.json')
    records = json.loads(audit_path.read_text())
    assert not any(record.get('research_submission_edits') or record.get('research_submission_validation') for record in records)


@pytest.mark.parametrize('backend', ['native', 'json_action'])
def test_unknown_completion_does_not_execute_edits_or_add_requests(tmp_path, monkeypatch, backend):
    calls = []
    def transport(payload):
        calls.append(payload)
        raise ProviderError('unknown_completion', 'fixture unresolved model request')
    provider = graph_provider(tmp_path, monkeypatch, backend, transport)
    with provider.role_budget('researcher', max_requests=12, timeout_seconds=600):
        with pytest.raises(ProviderError) as caught:
            worker(provider, backend, tmp_path / 'workers', 8741)
    assert caught.value.category == 'unknown_completion' and provider.request_count == len(calls) == 1
    assert not list(tmp_path.rglob('evidence.md'))


def test_partial_write_cannot_publish_accepted_evidence(tmp_path, monkeypatch):
    tool, _, _, submitted = direct_tool(tmp_path)
    monkeypatch.setattr(os, 'write', lambda *args: (_ for _ in ()).throw(OSError('fixture write failure')))
    with pytest.raises(OSError):
        tool.invoke({'content': 'S1 complete report with limitations.'})
    assert not submitted and not (tmp_path / 'evidence.md').exists()
    assert not list(tmp_path.glob('.research-evidence-*.tmp'))


def test_accepted_evidence_name_is_never_overwritten(tmp_path):
    tool, _, _, submitted = direct_tool(tmp_path)
    original = b'Previously accepted immutable evidence.'
    (tmp_path / 'evidence.md').write_bytes(original)
    with pytest.raises(FileExistsError):
        tool.invoke({'content': 'S1 another complete report.'})
    assert (tmp_path / 'evidence.md').read_bytes() == original and not submitted
    assert not list(tmp_path.glob('.research-evidence-*.tmp'))


def test_unretained_edited_rejection_fails_before_incomplete_followup(tmp_path):
    tool, history, _, submitted = direct_tool(tmp_path)
    base = draft()
    tool.invoke({'content': base})
    with pytest.raises(ProviderError) as caught:
        tool.invoke({'base_sha256': sha(base), 'edits': [
            {'old_string': 'MARK000', 'new_string': 'Authorization: Bearer secret'}]})
    assert caught.value.category == 'context_integrity'
    assert history._read_verified(sha(base)) == base and len(history._approved) == 1
    assert not submitted and not (tmp_path / 'evidence.md').exists()


def test_temporary_name_collision_never_removes_existing_file(tmp_path, monkeypatch):
    import uuid
    from types import SimpleNamespace
    tool, _, _, submitted = direct_tool(tmp_path)
    monkeypatch.setattr(uuid, 'uuid4', lambda: SimpleNamespace(hex='fixed'))
    existing = tmp_path / '.research-evidence-fixed.tmp'
    existing.write_bytes(b'Unrelated existing file')
    with pytest.raises(FileExistsError):
        tool.invoke({'content': 'S1 complete research with limitations.'})
    assert existing.read_bytes() == b'Unrelated existing file'
    assert not submitted and not (tmp_path / 'evidence.md').exists()
