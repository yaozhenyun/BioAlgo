"""Strict argument rejection in the same worker/budget; fake providers only.

C10 responses are exact diagnostics, never accepted scientific artifacts. A later
mock response explicitly supplies a corrected envelope; production code never
removes extras, repairs a response, or authors a replacement design.
"""
import copy
import hashlib
import json
import sys
sys.path.insert(0, "/opt/bioalgo/cna_wgd_agent/tests")
from pathlib import Path
import socket

import pytest
from bioalgo.provider import ProviderError
from bioalgo.submission_diagnostics import PendingIdeaSubmission
from test_analysis_submission import text_response, tool_response
from test_idea_revision_submission import design, encoded
from test_idea_revision_transport import base_and_inputs, provider, run_model, tool_schema
from test_literature_submission_transport import literature_document, run_worker
from test_research_edit_submission import texts

FIXTURES = Path('/opt/bioalgo/cna_wgd_agent/tests/fixtures/structured_submission_c10')
MANIFEST = json.loads((FIXTURES / 'manifest.json').read_text())['fixtures']


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def blocked(*args, **kwargs):
        raise AssertionError('Offline submission tests must not open network sockets')
    monkeypatch.setattr(socket.socket, 'connect', blocked)
    monkeypatch.setattr(socket, 'create_connection', blocked)


def action(arguments):
    return json.dumps({'tool': 'submit_ideas', 'arguments': arguments}, ensure_ascii=False)


def audit_for(tmp_path):
    path, = tmp_path.rglob('tool_audit.json')
    audit = json.loads(path.read_text())
    validation = [v for row in audit for v in row.get('design_submission_validation', [])]
    return path.parent, audit, validation


def assert_budget(model, count, maximum):
    starts = [row for row in model.records if row['event'] == 'request_start']
    assert len(starts) == model.request_count == count
    assert len({row['role_budget']['id'] for row in starts}) == 1
    assert all(row['role_budget']['max_requests'] == maximum for row in starts)
    assert all(row['role_budget']['timeout_seconds'] == 600 for row in starts)
    assert len([row for row in model.records if row['event'] == 'role_budget_start']) == 1
    assert model.summary()['unknown_completion'] == []


def feedback(payload, tool='submit_ideas'):
    prefix = 'Tool result for ' + tool + ':\n'
    messages = [row['content'] for row in payload['input']
                if row.get('role') == 'user' and isinstance(row.get('content'), str)
                and row['content'].startswith(prefix)]
    return json.loads(messages[-1][len(prefix):])


def assert_exact_rejection(workspace, validation, raw):
    assert validation['accepted'] is False
    assert validation['category'] == 'submission_schema'
    assert validation['error_count'] >= 1 and validation['errors']
    assert 'same role budget' in validation['next_action']
    record = validation['rejected_response']
    assert record['status'] == 'retained_complete' and record['accepted_artifact'] is False
    assert (workspace / record['path']).read_bytes() == raw.encode('utf-8')
    assert record['sha256'] == hashlib.sha256(raw.encode('utf-8')).hexdigest()
    assert validation['submission_identity']['response_sha256'] == record['sha256']


@pytest.mark.parametrize('fixture', MANIFEST, ids=lambda value: value['stage'])
def test_c10_exact_extra_argument_rejected_then_mock_corrects_within_original_budget(tmp_path, monkeypatch, fixture):
    raw_bytes = (FIXTURES / fixture['file']).read_bytes()
    assert len(raw_bytes) == fixture['bytes']
    assert hashlib.sha256(raw_bytes).hexdigest() == fixture['sha256']
    raw = raw_bytes.decode('utf-8')
    arguments = json.loads(raw)['arguments']
    original_arguments = copy.deepcopy(arguments)
    document = arguments['document']
    initial = {'contract.md': 'FROZEN_READ_MARKER: no scientific acceptance implied.'}
    calls = []
    def transport(payload):
        calls.append(copy.deepcopy(payload))
        assert not list(tmp_path.rglob('design-proposal.json'))
        schema = tool_schema(payload, 'json_action')
        assert schema['additionalProperties'] is False
        assert set(schema['properties']) == {'document', 'content'}
        if len(calls) == 1:
            return tool_response('json_action', 'read_file', {'file_path': '/contract.md'}, 'read')
        assert 'FROZEN_READ_MARKER' in '\n'.join(texts(payload['input']))
        if len(calls) == 2:
            return text_response(raw)
        assert len(calls) == 3 and raw in texts(payload['input'])
        rejected = feedback(payload)
        assert rejected['category'] == 'submission_schema' and rejected['accepted'] is False
        assert rejected['errors'] == [{'loc': [], 'type': 'value_error'}]
        assert 'mode or root' in rejected['reason'] and 'SUBMISSION RESERVE: 1' in payload['instructions']
        # This is a separate simulated MODEL response, not a controller repair.
        return tool_response('json_action', 'submit_ideas', {'document': document}, 'mock-corrected')
    model = provider(tmp_path, monkeypatch, transport)
    with model.role_budget('idea_generator', max_requests=3, timeout_seconds=600):
        result = run_model(model, tmp_path, initial)
    workspace, audit, validations = audit_for(tmp_path)
    assert [v['accepted'] for v in validations] == [False, True]
    assert_exact_rejection(workspace, validations[0], raw)
    assert json.loads((workspace / 'design-proposal.json').read_text()) == document
    assert (workspace / 'contract.md').read_text() == initial['contract.md']
    assert arguments == original_arguments
    assert len(list(workspace.parent.iterdir())) == 1
    assert result.audit['requests_used'] == len(calls) == 3
    assert_budget(model, 3, 3)


@pytest.mark.parametrize('fixture', MANIFEST, ids=lambda value: value['stage'])
def test_c10_rejection_at_request_limit_never_saves_or_requests_again(tmp_path, monkeypatch, fixture):
    raw = (FIXTURES / fixture['file']).read_bytes().decode('utf-8')
    model = provider(tmp_path, monkeypatch, lambda payload: text_response(raw))
    with model.role_budget('idea_generator', max_requests=1, timeout_seconds=600):
        with pytest.raises(ProviderError) as caught:
            run_model(model, tmp_path, {})
    assert caught.value.category == 'role_request_limit'
    workspace, audit, validations = audit_for(tmp_path)
    assert len(validations) == 1
    assert_exact_rejection(workspace, validations[0], raw)
    assert not list(tmp_path.rglob('design-proposal.json'))
    assert_budget(model, 1, 1)


@pytest.mark.parametrize('arguments', [
    {}, {'document': None}, {'document': []}, {'document': 'PRIVATE_SENTINEL'},
    {'content': None}, {'content': []}, {'document': design(), 'content': '{}'},
    {'document': design(), 'PRIVATE_SENTINEL': 'private value'},
    {'base_sha256': '0' * 64, 'edits': []},
    {'document': {'specification': {'resources': 123}}},
])
def test_invalid_modes_and_types_reach_strict_schema_feedback(tmp_path, monkeypatch, arguments):
    raw = action(arguments)
    model = provider(tmp_path, monkeypatch, lambda payload: text_response(raw))
    with model.role_budget('idea_generator', max_requests=1, timeout_seconds=600):
        with pytest.raises(ProviderError) as caught:
            run_model(model, tmp_path, {})
    assert caught.value.category == 'role_request_limit'
    workspace, audit, validations = audit_for(tmp_path)
    assert len(validations) == 1
    assert_exact_rejection(workspace, validations[0], raw)
    assert 'PRIVATE_SENTINEL' not in json.dumps(validations[0])
    assert not list(tmp_path.rglob('design-proposal.json'))
    assert_budget(model, 1, 1)


def test_revision_extra_mode_preserves_strict_revision_schema(tmp_path, monkeypatch):
    base, initial = base_and_inputs()
    raw = action({'base_sha256': hashlib.sha256(base.encode()).hexdigest(),
        'edits': [{'path': '/limitations/0', 'value': 'unmeasured'}], 'document': design()})
    model = provider(tmp_path, monkeypatch, lambda payload: text_response(raw))
    with model.role_budget('idea_generator', max_requests=1, timeout_seconds=600):
        with pytest.raises(ProviderError) as caught:
            run_model(model, tmp_path, initial)
    assert caught.value.category == 'role_request_limit'
    workspace, audit, validations = audit_for(tmp_path)
    assert validations[0]['validation_stage'] == 'revision_arguments'
    assert_exact_rejection(workspace, validations[0], raw)
    assert (workspace / 'previous_design.json').read_text() == base
    assert not list(tmp_path.rglob('design-proposal.json'))
    assert_budget(model, 1, 1)


@pytest.mark.parametrize('form', ['document', 'content', 'extra', 'revision'])
def test_oversize_transport_still_fails_before_tool_validation(tmp_path, monkeypatch, form):
    arguments = {'document': design()}
    initial = {}
    if form == 'document': arguments['document']['padding'] = 'x' * 256001
    if form == 'content': arguments = {'content': '\u6587' * 85334}
    if form == 'extra': arguments['extra'] = 'x' * 256001
    if form == 'revision':
        base, initial = base_and_inputs()
        arguments = {'base_sha256': hashlib.sha256(base.encode()).hexdigest(),
                     'edits': [{'path': '/limitations/0', 'value': 'x' * 256001}]}
    model = provider(tmp_path, monkeypatch, lambda payload: text_response(action(arguments)))
    with model.role_budget('idea_generator', max_requests=2, timeout_seconds=600):
        with pytest.raises(ProviderError) as caught:
            run_model(model, tmp_path, initial)
    assert caught.value.category == 'model_output' and '256000 UTF-8 bytes' in str(caught.value)
    workspace, audit, validations = audit_for(tmp_path)
    assert not validations and not list(tmp_path.rglob('design-proposal.json'))
    assert_budget(model, 1, 2)


@pytest.mark.parametrize('form', ['document', 'content'])
def test_exact_transport_boundary_does_not_relax_24000_character_artifact_limit(tmp_path, monkeypatch, form):
    if form == 'document':
        document = design(); document['padding'] = ''
        document['padding'] = 'x' * (256000 - len(json.dumps(document, ensure_ascii=False).encode('utf-8')))
        assert len(json.dumps(document, ensure_ascii=False).encode('utf-8')) == 256000
        arguments = {'document': document}
    else:
        content = encoded(design())
        content += ' ' * (256000 - len(content.encode('utf-8')))
        assert len(content.encode('utf-8')) == 256000
        arguments = {'content': content}
    model = provider(tmp_path, monkeypatch, lambda payload: text_response(action(arguments)))
    with model.role_budget('idea_generator', max_requests=1, timeout_seconds=600):
        with pytest.raises(ProviderError) as caught:
            run_model(model, tmp_path, {})
    # The complete 256 KB response exceeds the unchanged request-context limit
    # on graph re-entry, before another physical request can be considered.
    assert caught.value.category == 'context_budget'
    workspace, audit, validations = audit_for(tmp_path)
    assert len(validations) == 1 and validations[0]['accepted'] is False
    assert validations[0]['maximum_characters'] == 24000
    assert validations[0]['rejected_response']['status'] == 'not_saved_over_byte_limit'
    assert not list(tmp_path.rglob('design-proposal.json'))
    assert_budget(model, 1, 1)


def test_time_budget_expiring_after_rejection_does_not_start_repair_request(tmp_path, monkeypatch):
    raw = action({'document': design(), 'extra': 'model supplied'})
    model = provider(tmp_path, monkeypatch, lambda payload: text_response(raw))
    original_finish = PendingIdeaSubmission.finish
    def expire_after_validation(self, validation, audit_entry):
        original_finish(self, validation, audit_entry)
        if validation['accepted'] is False:
            model._role_budget.started -= 601
    monkeypatch.setattr(PendingIdeaSubmission, 'finish', expire_after_validation)
    with pytest.raises(ProviderError) as caught:
        with model.role_budget('idea_generator', max_requests=2, timeout_seconds=600):
            run_model(model, tmp_path, {})
    assert caught.value.category == 'role_deadline'
    workspace, audit, validations = audit_for(tmp_path)
    assert len(validations) == 1
    assert_exact_rejection(workspace, validations[0], raw)
    assert not list(tmp_path.rglob('design-proposal.json'))
    assert_budget(model, 1, 2)


def test_literature_uses_own_strict_schema_and_same_budget(tmp_path, monkeypatch):
    document = literature_document()
    raw = json.dumps({'tool': 'submit_literature', 'arguments': {'document': document, 'extra': 'x'}})
    calls = []
    def transport(payload):
        calls.append(payload)
        assert not list(tmp_path.rglob('literature-review.json'))
        if len(calls) == 1: return text_response(raw)
        assert len(calls) == 2 and raw in texts(payload['input'])
        assert feedback(payload, 'submit_literature')['category'] == 'submission_schema'
        return tool_response('json_action', 'submit_literature', {'document': document}, 'corrected')
    model = provider(tmp_path, monkeypatch, transport)
    with model.role_budget('literature_researcher', max_requests=2, timeout_seconds=600):
        result = run_worker(model, tmp_path)
    assert json.loads(Path(result.workspace, 'literature-review.json').read_text()) == document
    assert_budget(model, 2, 2)


def test_native_legacy_argument_contract_is_unchanged(tmp_path, monkeypatch):
    model = provider(tmp_path, monkeypatch, lambda payload: tool_response('native', 'submit_ideas',
        {'content': encoded(design()), 'extra': 'x'}, 'invalid'))
    with model.role_budget('idea_generator', max_requests=1, timeout_seconds=600):
        with pytest.raises(ProviderError) as caught:
            run_model(model, tmp_path, {}, 'native')
    assert caught.value.category == 'role_request_limit'
    assert not list(tmp_path.rglob('design-proposal.json'))
    assert_budget(model, 1, 1)
