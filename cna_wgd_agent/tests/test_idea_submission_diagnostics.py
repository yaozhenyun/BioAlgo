"""Exact completed-response diagnostics, call isolation and last-request rejection."""
import asyncio
import hashlib
import json
from pathlib import Path

import pytest
from bioalgo.design_submission import make_design_submission, revision_base_sha256
from bioalgo.submission_diagnostics import PendingIdeaSubmission, schema_error_diagnostic
from bioalgo.provider import ProviderError
from test_idea_revision_submission import design, encoded
from test_idea_revision_transport import provider, run_model
from test_analysis_submission import text_response


def make_tool(tmp_path, revision=False):
    context = PendingIdeaSubmission(tmp_path)
    submitted, audit, reader = [], [{}], {}
    base = encoded(design()) if revision else None
    tool = make_design_submission('idea_generator', tmp_path, submitted, audit,
        structured_document=True, revision_base=base, submission_context=context)
    return tool, context, submitted, audit, reader, base


def capture(context, args, audit, reader, raw=None, call_id='call-a'):
    raw = (' \r\n' + json.dumps({'tool': 'submit_ideas', 'arguments': args}, ensure_ascii=False, indent=2)
           + ' \r\n') if raw is None else raw
    context.capture(raw, call_id=call_id, tool_name='submit_ideas', audit_entry=audit[-1],
                    reader_diagnostic=reader, provider_response_id='response-a')
    return raw


def invoke(tool, args, call_id='call-a'):
    result = tool.invoke({'type': 'tool_call', 'name': 'submit_ideas', 'id': call_id, 'args': args})
    return result.content


def invalid_document():
    doc = design()
    doc['specification']['resources'] = {'PRIVATE_SENTINEL': 'private payload'}
    return {'document': doc}


def assert_retained(tmp_path, audit, reader, raw):
    validation = audit[-1]['design_submission_validation'][-1]
    record = validation['rejected_response']
    assert record == reader['rejected_response']
    assert record['status'] == 'retained_complete' and record['accepted_artifact'] is False
    assert (tmp_path / record['path']).read_bytes() == raw.encode('utf-8')
    assert record['sha256'] == hashlib.sha256(raw.encode('utf-8')).hexdigest()
    assert validation['submission_identity']['tool_call_id'] == 'call-a'
    assert validation['submission_identity']['response_sha256'] == record['sha256']
    assert reader['submission_capture']['status'] == 'rejected_validation_completed'
    assert not (tmp_path / 'design-proposal.json').exists()
    return validation


def test_nested_field_error_has_location_type_without_values_and_exact_raw(tmp_path):
    tool, context, submitted, audit, reader, _ = make_tool(tmp_path)
    args = invalid_document()
    args['document']['limitations'] = ['Unmeasured \u6587 and whitespace']
    raw = capture(context, args, audit, reader)
    answer = invoke(tool, args)
    validation = assert_retained(tmp_path, audit, reader, raw)
    assert validation['errors'] == [{'loc': ['document', 'specification', 'resources'], 'type': 'string_type'}]
    assert 'document fields' in validation['reason']
    assert 'PRIVATE_SENTINEL' not in answer and 'private payload' not in answer and not submitted


@pytest.mark.parametrize('args', [{'document': {}, 'content': '{}'}, {'content': None}, {}])
def test_root_mode_errors_do_not_claim_document_field_problem(tmp_path, args):
    tool, context, submitted, audit, reader, _ = make_tool(tmp_path)
    raw = capture(context, args, audit, reader)
    answer = json.loads(invoke(tool, args))
    assert 'mode or root' in answer['reason'] and answer['errors'][0]['loc'] == []
    assert_retained(tmp_path, audit, reader, raw)


def test_revision_arguments_and_materialized_schema_have_distinct_stages(tmp_path):
    for number, edits, stage, expected in [
        (0, [{'path': '/specification/resources', 'value': 'valid', 'PRIVATE_SENTINEL': 'x'}], 'revision_arguments', ['edits', 0, '<other>']),
        (1, [{'path': '/specification/resources', 'value': {'PRIVATE_SENTINEL': 'x'}}], 'materialized_revision_document', ['document', 'specification', 'resources']),
    ]:
        folder = tmp_path / str(number); folder.mkdir()
        tool, context, submitted, audit, reader, base = make_tool(folder, True)
        args = {'base_sha256': revision_base_sha256(base), 'edits': edits}
        raw = capture(context, args, audit, reader)
        answer = invoke(tool, args)
        value = assert_retained(folder, audit, reader, raw)
        assert value['validation_stage'] == stage and value['errors'][0]['loc'] == expected
        assert 'PRIVATE_SENTINEL' not in answer


@pytest.mark.parametrize('revision', [False, True])
def test_accepted_full_document_consumes_once_without_rejected_copy(tmp_path, revision):
    tool, context, submitted, audit, reader, base = make_tool(tmp_path, revision)
    args = {'document': design()}
    capture(context, args, audit, reader)
    invoke(tool, args)
    assert len(submitted) == 1 and len(audit[-1]['design_submission_validation']) == 1
    assert reader['submission_capture']['status'] == 'accepted_validation_no_rejected_copy'
    assert not list(tmp_path.glob('diagnostics/rejected-reader/*'))
    assert context._pending is None


@pytest.mark.parametrize('mismatch', ['call', 'audit', 'clear'])
def test_pending_response_cannot_attach_to_later_or_foreign_invocation(tmp_path, mismatch):
    tool, context, submitted, audit, reader, _ = make_tool(tmp_path)
    args = invalid_document(); capture(context, args, audit, reader)
    if mismatch == 'audit': audit.append({})
    if mismatch == 'clear': context.clear('cleared_before_next_model_turn')
    invoke(tool, args, 'call-b' if mismatch == 'call' else 'call-a')
    assert 'rejected_response' not in audit[-1]['design_submission_validation'][-1]
    assert not list(tmp_path.glob('diagnostics/rejected-reader/*')) and context._pending is None


@pytest.mark.parametrize('raw,status', [
    ('x' * 256001, 'not_saved_over_byte_limit'),
    ('\ud800', 'not_saved_invalid_utf8'),
    ('Authorization: Bearer PRIVATE_SENTINEL', 'not_saved_sensitive_content'),
])
def test_explicit_retention_omission_does_not_mask_schema_failure(tmp_path, raw, status):
    tool, context, submitted, audit, reader, _ = make_tool(tmp_path)
    args = invalid_document(); capture(context, args, audit, reader, raw=raw)
    answer = json.loads(invoke(tool, args))
    assert answer['accepted'] is False and answer['rejected_response']['status'] == status
    assert not list(tmp_path.glob('diagnostics/rejected-reader/*')) and context._pending is None


def test_retention_io_failure_does_not_mask_existing_rejection(tmp_path, monkeypatch):
    import bioalgo.submission_diagnostics as diagnostics
    tool, context, submitted, audit, reader, _ = make_tool(tmp_path)
    args = invalid_document(); capture(context, args, audit, reader)
    def denied(*args, **kwargs): raise PermissionError('PRIVATE_SENTINEL')
    monkeypatch.setattr(diagnostics, 'retain_rejected_submission', denied)
    answer = invoke(tool, args)
    assert 'PRIVATE_SENTINEL' not in answer
    assert json.loads(answer)['rejected_response']['status'] == 'not_saved_retention_error'
    assert context._pending is None and not submitted


def test_schema_diagnostic_bounds_arbitrary_keys_and_error_count():
    class Error:
        def errors(self, **kwargs):
            assert kwargs == dict(include_input=False, include_context=False, include_url=False)
            return [{'loc': ('document', 'PRIVATE_SENTINEL') + ('x',) * 30,
                     'type': 'PRIVATE_SENTINEL!!', 'msg': 'PRIVATE_SENTINEL'}] * 41
    value = schema_error_diagnostic(Error(), {'properties': {'document': {}}})
    assert value['error_count'] == 41 and value['errors_truncated'] and len(value['errors']) == 32
    assert len(value['errors'][0]['loc']) == 16 and value['errors'][0]['loc_truncated']
    assert value['errors'][0]['type'] == 'other' and 'PRIVATE_SENTINEL' not in json.dumps(value)


def test_async_tool_call_binds_same_validation_once(tmp_path):
    tool, context, submitted, audit, reader, _ = make_tool(tmp_path)
    args = invalid_document(); raw = capture(context, args, audit, reader)
    result = asyncio.run(tool.ainvoke({'type': 'tool_call', 'name': 'submit_ideas', 'id': 'call-a', 'args': args}))
    assert json.loads(result.content)['accepted'] is False
    assert_retained(tmp_path, audit, reader, raw)


def test_two_worker_contexts_never_share_pending_raw(tmp_path):
    left = tmp_path / 'left'; left.mkdir()
    right = tmp_path / 'right'; right.mkdir()
    a, b = make_tool(left), make_tool(right)
    raw_a = capture(a[1], invalid_document(), a[3], a[4], raw='exact left')
    raw_b = capture(b[1], invalid_document(), b[3], b[4], raw='exact right')
    invoke(b[0], invalid_document()); invoke(a[0], invalid_document())
    assert_retained(left, a[3], a[4], raw_a); assert_retained(right, b[3], b[4], raw_b)


def test_last_request_valid_envelope_invalid_schema_retains_exact_completed_response(tmp_path, monkeypatch):
    args = invalid_document()
    raw = ' \r\n' + json.dumps({'tool': 'submit_ideas', 'arguments': args}, ensure_ascii=False, indent=2) + '\r\n'
    calls = []
    def transport(payload):
        calls.append(payload)
        return text_response(raw)
    model = provider(tmp_path, monkeypatch, transport)
    with model.role_budget('idea_generator', max_requests=1, timeout_seconds=600):
        with pytest.raises(ProviderError) as caught:
            run_model(model, tmp_path, {})
    assert caught.value.category == 'role_request_limit' and model.request_count == len(calls) == 1
    audit_path, = tmp_path.rglob('tool_audit.json')
    audit = json.loads(audit_path.read_text())
    validation, = [v for row in audit for v in row.get('design_submission_validation', [])]
    reader, = [v for row in audit for v in row.get('reader_response_diagnostics', [])]
    assert validation['rejected_response'] == reader['rejected_response']
    assert (audit_path.parent / validation['rejected_response']['path']).read_bytes() == raw.encode()
    assert not list(tmp_path.rglob('design-proposal.json'))
