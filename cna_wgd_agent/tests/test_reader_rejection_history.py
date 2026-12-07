"""Verified rejected-reader history; historical C3 bytes replayed without models."""
import copy
import hashlib
import json
from pathlib import Path

import pytest
from bioalgo.reader_history import RejectedReaderHistory
from bioalgo.submission_diagnostics import json_action_diagnostic, retain_rejected_submission
from bioalgo.worker_context import bound_worker_inputs, request_characters, DEFAULT_INPUT_CHARACTERS
from bioalgo.provider import ProviderError, parse_json_action
from bioalgo.workers import DeepAgentsWorker, ANALYSIS_SUBMISSION_CORRECTION
from test_analysis_submission import provider_for, text_response, tool_response, REFERENCES, REPORT

FIXTURES = Path(__file__).parent / 'fixtures/c3-analyst-rejections'


def register(history, folder, raw, count):
    message = {'role': 'assistant', 'content': raw}
    diagnostic = json_action_diagnostic(raw, 'submit_analysis', {'content'})
    diagnostic['rejection_reason'] = 'missing_single_submission'
    diagnostic['rejected_response'] = retain_rejected_submission(folder, raw, group='rejected-reader')
    history.register(message, diagnostic, request_count=count, response_id='response-' + str(count))
    return message, diagnostic


def test_unicode_repeated_hash_keeps_latest_and_unregistered_messages(tmp_path):
    history = RejectedReaderHistory(tmp_path)
    raw = '{"final":"' + ('\u6587' * 10000) + '"}'
    first, _ = register(history, tmp_path, raw, 1)
    latest, _ = register(history, tmp_path, raw, 2)
    valid = {'role': 'assistant', 'content': json.dumps({'tool': 'read_file', 'arguments': {'file_path': '/design.md'}})}
    unregistered = dict(first)
    inputs = [{'role': 'user', 'content': 'Frozen task'}, first, valid, unregistered, latest,
              {'role': 'user', 'content': 'Latest diagnostic must remain whole'}]
    before = copy.deepcopy(inputs)
    packed, observation = bound_worker_inputs(inputs, 'system', [], tmp_path,
        max_characters=request_characters(inputs, 'system', []) - 5000, reader_history=history)
    assert inputs == before and packed[2:] == inputs[2:]
    reference = json.loads(packed[1]['content'])['_bioalgo_rejected_reader_reference']
    assert reference['provider_request_count'] == 1 and reference['provider_response_id'] == 'response-1'
    assert reference['accepted_artifact'] is False and reference['rejected_action_executed'] is False
    assert reference['read_method'] == 'read_file' and reference['complete_response_in_context'] is False
    assert reference['read_tool_available'] is False and 'only when' in reference['notice']
    assert observation['routed_rejected_reader'] == 1
    assert (tmp_path / reference['path']).read_bytes() == raw.encode('utf-8')


@pytest.mark.parametrize('mode', ['missing', 'changed', 'symlink', 'parent_symlink', 'unreadable', 'message_changed'])
def test_unavailable_or_changed_archive_never_silently_drops_history(tmp_path, monkeypatch, mode):
    import bioalgo.reader_history as module
    history = RejectedReaderHistory(tmp_path)
    first, diagnostic = register(history, tmp_path, 'x' * 12000, 1)
    latest, _ = register(history, tmp_path, 'y' * 12000, 2)
    path = tmp_path / diagnostic['rejected_response']['path']
    if mode == 'missing': path.unlink()
    if mode == 'changed': path.write_text('z' * 12000)
    if mode == 'symlink':
        other = tmp_path / 'other.txt'; other.write_text(first['content']); path.unlink(); path.symlink_to(other)
    if mode == 'parent_symlink':
        parent = path.parent; moved = parent.with_name('moved'); parent.rename(moved); parent.symlink_to(moved, target_is_directory=True)
    if mode == 'unreadable':
        def denied(*args, **kwargs): raise PermissionError('not readable')
        monkeypatch.setattr(module.os, 'open', denied)
    if mode == 'message_changed': first['content'] = 'z' * 12000
    with pytest.raises(ProviderError) as caught:
        bound_worker_inputs([first, latest], '', [], tmp_path, max_characters=20000, reader_history=history)
    assert caught.value.category == 'context_integrity'


def test_nonretained_latest_stays_direct_and_cannot_authorize_other_text(tmp_path):
    history = RejectedReaderHistory(tmp_path)
    first, _ = register(history, tmp_path, 'x' * 12000, 1)
    latest, diagnostic = register(history, tmp_path, 'Authorization: Bearer private', 2)
    assert diagnostic['rejected_response']['status'] == 'not_saved_sensitive_content'
    packed, _ = bound_worker_inputs([first, latest], '', [], tmp_path, max_characters=5000, reader_history=history)
    assert packed[-1] == latest
    copied = dict(first)
    with pytest.raises(ProviderError) as caught:
        bound_worker_inputs([copied, latest], '', [], tmp_path, max_characters=5000, reader_history=history)
    assert caught.value.category == 'context_budget'


def test_current_failure_and_task_overflow_keep_existing_180k_guard(tmp_path):
    history = RejectedReaderHistory(tmp_path)
    first, _ = register(history, tmp_path, 'x' * 10000, 1)
    latest, _ = register(history, tmp_path, 'y' * 179000, 2)
    inputs = [{'role': 'user', 'content': 'p' * 2000}, first, latest]
    with pytest.raises(ProviderError) as caught:
        bound_worker_inputs(inputs, '', [], tmp_path, reader_history=history)
    assert caught.value.category == 'context_budget' and DEFAULT_INPUT_CHARACTERS == 180000
    assert caught.value.diagnostic['routed_rejected_reader'] == 1
    assert latest['content'] == 'y' * 179000


def test_no_context_pressure_does_not_replace_or_read_archive(tmp_path):
    history = RejectedReaderHistory(tmp_path)
    first, diagnostic = register(history, tmp_path, 'x' * 12000, 1)
    latest, _ = register(history, tmp_path, 'y' * 12000, 2)
    (tmp_path / diagnostic['rejected_response']['path']).unlink()
    inputs = [first, latest]
    packed, observation = bound_worker_inputs(inputs, '', [], tmp_path, reader_history=history)
    assert packed is inputs and observation['routed_tool_results'] == 0


def test_controller_analysis_envelope_example_is_valid_and_matches_current_schema():
    example = ANALYSIS_SUBMISSION_CORRECTION.split('return only ', 1)[1].removesuffix('.')
    assert json.loads(example) == {'tool': 'submit_analysis', 'arguments': {'content': 'complete report text'}}
    assert parse_json_action(example) == json.loads(example)
    assert not example.endswith('"}')


@pytest.mark.parametrize('finish', ['budget', 'valid_submission'])
def test_real_c3_16_responses_replay_strictly_under_original_context_cap(tmp_path, monkeypatch, finish):
    manifest = json.loads((FIXTURES / 'manifest.json').read_text())
    raw_sequence = []
    for record in manifest['sequence']:
        raw = (FIXTURES / (record['sha256'] + '.txt')).read_bytes()
        assert len(raw) == record['bytes'] and hashlib.sha256(raw).hexdigest() == record['sha256']
        text = raw.decode('utf-8'); raw_sequence.append(text)
        with pytest.raises(ProviderError): parse_json_action(text)
        diagnostic = json_action_diagnostic(text, 'submit_analysis', {'content'})
        assert diagnostic['decoder_error'] == record['decoder_error']
    assert len(raw_sequence) == 16 and manifest['unique_files'] == 13
    assert [row['prefix_tool'] for row in manifest['sequence']] == ['ls'] + ['submit_analysis'] * 15
    assert all(row['suffix'] == '"}' for row in manifest['sequence'][1:])
    model = provider_for(tmp_path, monkeypatch)
    calls = []
    def transport(payload):
        calls.append(copy.deepcopy(payload))
        assert request_characters(payload['input'], payload['instructions'], payload.get('tools')) <= 180000
        # Provider-visible tool schema is valid JSON; full and forced envelopes are syntactically valid.
        tools, _ = json.JSONDecoder().raw_decode(payload['instructions'].split('Available tools:\n', 1)[1])
        schema = next(item.get('function', item)['parameters'] for item in tools
                      if item.get('function', item)['name'] == 'submit_analysis')
        assert set(schema['properties']) == {'content'} and schema['properties']['content']['type'] == 'string'
        for item in payload['input']:
            if item.get('role') == 'assistant' and '_bioalgo_rejected_reader_reference' in item.get('content', ''):
                reference = json.loads(item['content'])['_bioalgo_rejected_reader_reference']
                assert reference['read_tool_available'] == any(
                    item.get('function', item)['name'] == 'read_file' for item in tools)
        if len(calls) == 1:
            protocol = payload['instructions'].split('\nPROTOCOL:', 1)[1]
            # The explicit-reader protocol now permits tool actions only.
            # Parse its literal example rather than depending on the old
            # tool-or-final wording; retain all budget/schema/history checks.
            example, _ = json.JSONDecoder().raw_decode(protocol[protocol.index('{"tool":'):])
            assert example == {'tool': 'TOOL_NAME', 'arguments': {}}
        if len(calls) > 1:
            assert payload['input'][-2]['content'] == raw_sequence[len(calls)-2]
            diagnostic = payload['input'][-1]['content']
            assert 'Sanitized response diagnostic:' in diagnostic and 'extra_data' in diagnostic
            assert 'position' in diagnostic and 'not executed' in diagnostic
        if len(calls) <= 16: return text_response(raw_sequence[len(calls)-1])
        assert finish == 'valid_submission' and len(calls) == 17
        return tool_response('json_action', 'submit_analysis', {'content': REPORT})
    monkeypatch.setattr(model, '_transport', transport)
    # The task/evidence pressure is explicit fixture data; response bytes are historical.
    with model.role_budget('performance_analyst', max_requests=16 if finish == 'budget' else 17, timeout_seconds=600):
        if finish == 'budget':
            with pytest.raises(ProviderError) as caught:
                DeepAgentsWorker(model, 'json_action', explicit_submission=True).run('performance_analyst',
                    'Inspect frozen fixture references. ' + 'p' * 35000, tmp_path / 'workers',
                    required_artifacts=['analysis.md'], initial_files=REFERENCES, evidence='e' * 20000)
            assert caught.value.category == 'role_request_limit'
        else:
            result = DeepAgentsWorker(model, 'json_action', explicit_submission=True).run('performance_analyst',
                'Inspect frozen fixture references. ' + 'p' * 35000, tmp_path / 'workers',
                required_artifacts=['analysis.md'], initial_files=REFERENCES, evidence='e' * 20000)
            assert Path(result.workspace, 'analysis.md').read_text() == REPORT
    assert len(calls) == model.request_count == (16 if finish == 'budget' else 17)
    audit_path, = tmp_path.rglob('tool_audit.json'); audit = json.loads(audit_path.read_text())
    diagnostics = [row for entry in audit for row in entry.get('reader_response_diagnostics', [])]
    rejections = [row for row in diagnostics if row.get('rejection_reason')]
    assert len(rejections) == 16 and all(row['accepted'] is False for row in rejections)
    assert all(row['rejected_response']['status'] == 'retained_complete' for row in rejections)
    assert sum(row.get('routed_rejected_reader', 0) for entry in audit for row in entry.get('context_transport', [])) > 0
    if finish == 'budget': assert not list(tmp_path.rglob('analysis.md'))
    for name, text in REFERENCES.items(): assert (audit_path.parent / name).read_text() == text


@pytest.mark.parametrize('mode', ['normal', 'changed', 'missing', 'symlink', 'foreign_group', 'copied_message'])
def test_developer_rejection_registry_preserves_integrity_and_latest(tmp_path, mode):
    history = RejectedReaderHistory(tmp_path, group='rejected-developer')
    messages = []
    records = []
    for index, raw in enumerate(['old ' + 'a' * 15000, 'latest ' + 'b' * 15000], 1):
        message = {'role': 'assistant', 'content': raw}
        diagnostic = json_action_diagnostic(raw, 'submit_candidate', set())
        diagnostic['rejection_reason'] = 'json_action_decode'
        group = 'rejected-reader' if mode == 'foreign_group' else 'rejected-developer'
        diagnostic['rejected_response'] = retain_rejected_submission(tmp_path, raw, group=group)
        history.register(message, diagnostic, request_count=index, response_id=str(index))
        messages.append(message)
        records.append(diagnostic['rejected_response'])
    original = copy.deepcopy(messages)
    path = tmp_path / records[0]['path']
    if mode == 'changed':
        path.write_text('changed')
    elif mode == 'missing':
        path.unlink()
    elif mode == 'symlink':
        target = tmp_path / 'other.txt'
        target.write_text(messages[0]['content'])
        path.unlink()
        path.symlink_to(target)
    elif mode == 'copied_message':
        messages[0] = dict(messages[0])
    if mode != 'normal':
        with pytest.raises(ProviderError) as caught:
            bound_worker_inputs(messages, '', [], tmp_path, max_characters=22000,
                                developer_history=history)
        assert caught.value.category == ('context_budget' if mode in
                                        {'foreign_group', 'copied_message'} else 'context_integrity')
    else:
        packed, audit = bound_worker_inputs(messages, '', [], tmp_path, max_characters=22000,
                                           developer_history=history)
        assert packed[-1] == messages[-1]
        assert audit['routed_rejected_developer'] == 1
        assert audit['routed_rejected_reader'] == 0
        reference = json.loads(packed[0]['content'])['_bioalgo_rejected_developer_reference']
        assert reference['path'].startswith('diagnostics/rejected-developer/')
        assert reference['read_tool_available'] is False
        assert path.read_text() == original[0]['content']
    assert messages == original


@pytest.mark.parametrize('role,tool_name,artifact', [
    ('performance_analyst', 'submit_analysis', 'analysis.md'),
    ('visualization_agent', 'submit_visualization', 'visualization.md'),
])
@pytest.mark.parametrize('finish', ['valid', 'budget'])
def test_outer_object_guidance_requires_complete_model_resubmission(
        tmp_path, monkeypatch, role, tool_name, artifact, finish):
    model = provider_for(tmp_path, monkeypatch)
    report = REPORT + '\nLiteral prose braces { } and Unicode 中文 are content.'
    complete = json.dumps({'tool': tool_name, 'arguments': {'content': report}},
                          ensure_ascii=False)
    missing_outer = complete[:-1]
    diagnostic = json_action_diagnostic(missing_outer, tool_name, {'content'})
    assert diagnostic['json_structure']['open_containers'] == [
        {'opening': '{', 'position': 0, 'expected_closing': '}'}]
    inputs = {'report_context.json': '{}'} if role == 'visualization_agent' else REFERENCES
    calls = []
    def transport(payload):
        calls.append(copy.deepcopy(payload))
        assert not list((tmp_path / 'workers').rglob(artifact))
        assert 'do not stop after closing arguments' in payload['instructions']
        if len(calls) == 1:
            return text_response(missing_outer)
        feedback = payload['input'][-1]['content']
        if len(calls) == 2:
            assert 'outer action object opened at character 0 still unclosed' in feedback
            assert 'complete resubmission' in feedback
            assert 'JSON, tool-schema and evidence check' in feedback
            assert payload['input'][-2]['content'] == missing_outer
            # Sending only the suggested delimiter is not a complete action.
            return text_response('}')
        assert len(calls) == 3
        assert 'outer action object opened at character 0 still unclosed' not in feedback
        assert payload['input'][-2]['content'] == '}'
        return text_response(complete if finish == 'valid' else missing_outer)
    monkeypatch.setattr(model, '_transport', transport)
    with model.role_budget(role, max_requests=3, timeout_seconds=180):
        if finish == 'valid':
            result = DeepAgentsWorker(model, 'json_action', explicit_submission=True).run(
                role, 'Use the supplied evidence.', tmp_path / 'workers',
                required_artifacts=[artifact], initial_files=inputs)
            assert Path(result.workspace, artifact).read_text() == report
        else:
            with pytest.raises(ProviderError) as caught:
                DeepAgentsWorker(model, 'json_action', explicit_submission=True).run(
                    role, 'Use the supplied evidence.', tmp_path / 'workers',
                    required_artifacts=[artifact], initial_files=inputs)
            assert caught.value.category == 'role_request_limit'
            assert not list((tmp_path / 'workers').rglob(artifact))
    assert len(calls) == model.request_count == 3
    audit_path, = (tmp_path / 'workers').rglob('tool_audit.json')
    audit = json.loads(audit_path.read_text())
    rejects = [d for e in audit for d in e.get('reader_response_diagnostics', [])
               if d.get('rejection_reason')]
    assert len(rejects) == (2 if finish == 'valid' else 3)
    assert all(d['accepted'] is False for d in rejects)
    assert all(d['rejected_response']['status'] == 'retained_complete' for d in rejects)
    for name, text in inputs.items():
        assert (audit_path.parent / name).read_text() == text
