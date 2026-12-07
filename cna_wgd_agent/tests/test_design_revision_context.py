"""Exact design-revision delivery and guards; fake transports and artifacts only."""
import copy
import hashlib
import json
import socket
from pathlib import Path
from types import SimpleNamespace

import pytest

from bioalgo import worker_context, workers
from bioalgo.denovo_campaign import fresh_initial_design
from bioalgo.design_revision_context import (
    DIRECT_MARKER, FALLBACK_MARKER, REQUIRED_FILES, TASK_CHARACTERS,
    IdeaRevisionContext, revision_input_packet, revision_task,
)
from bioalgo.provider import Provider, ProviderError
from bioalgo.worker_context import bound_worker_inputs, request_characters
from bioalgo.workers import DeepAgentsWorker
from test_analysis_submission import tool_response
from test_idea_revision_submission import SOURCES, design


def digest(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def encoded(document):
    return json.dumps(document, ensure_ascii=False, allow_nan=False, separators=(',', ':'))


def source_files(review_padding=0):
    prior = design()
    prior['specification']['objective'] = 'RNA \u03b1, \u4e2d\u6587, e\u0301, \U0001f9ec; immutable exact text'
    prior['extra']['literal'] = 'quotes " and backslash \\; retain \r\n within string'
    review = {'blockers': ['Define \u03b2 and \u53c2\u7167 precisely; no measured claim.'],
              'recommendations': [], 'padding': 'z' * review_padding}
    return {
        'previous_design.json': json.dumps(prior, ensure_ascii=False, indent=2).replace('\n', '\r\n') + '\r\n',
        'design_review.json': json.dumps(review, ensure_ascii=False, indent=2).replace('\n', '\r\n') + '\r\n',
    }


def block(prompt, marker):
    closing = marker.replace('<', '</', 1)
    return json.loads(prompt.split(marker + '\n', 1)[1].split('\n' + closing, 1)[0])


def save_sources(directory, files):
    directory.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (directory / name).write_bytes(text.encode('utf-8'))


@pytest.fixture(autouse=True)
def fake_transport_only(monkeypatch):
    """Fail closed if a test accidentally reaches a real provider or socket."""
    monkeypatch.setenv('LLM_API_KEY', 'fixture-key')
    monkeypatch.setenv('LLM_BASE_URL', 'https://offline.invalid/v1')
    monkeypatch.setenv('LLM_MODEL', 'fixture')

    def forbidden(*args, **kwargs):
        raise AssertionError('This module permits fake transport only; no network request')

    monkeypatch.setattr(Provider, '_transport', forbidden)
    monkeypatch.setattr(socket, 'create_connection', forbidden)
    monkeypatch.setattr(socket.socket, 'connect', forbidden)


def fake_provider(tmp_path, monkeypatch, transport):
    model = Provider(tmp_path / 'requests.jsonl', request_limit=None, max_retries=0)
    monkeypatch.setattr(model, '_transport', transport)
    return model


def run_graph(model, backend, tmp_path, files, prompt):
    return DeepAgentsWorker(model, backend, explicit_submission=True).run(
        'idea_generator', prompt, tmp_path / 'workers',
        required_artifacts=['design-proposal.json'], initial_files=files)


def test_packet_preserves_exact_unicode_crlf_content_and_hashes():
    files = source_files()
    original = copy.deepcopy(files)
    packet, contract = revision_input_packet(files)
    payload = block(packet, DIRECT_MARKER)
    assert files == original
    assert payload['scope'] == contract['scope'] == 'fresh_design_revision'
    assert [row['path'] for row in payload['files']] == list(REQUIRED_FILES)
    assert contract['packet_sha256'] == digest(packet)
    assert contract['packet_characters'] == len(packet)
    assert contract['revision_base_sha256'] == digest(files['previous_design.json'])
    for supplied, entry in zip(payload['files'], contract['files']):
        text = files[entry['path']]
        assert supplied['content'].encode('utf-8') == text.encode('utf-8')
        assert '\r\n' in text and digest(text) != digest(text.replace('\r\n', '\n'))
        assert supplied['sha256'] == entry['sha256'] == digest(text)
        assert supplied['bytes'] == entry['bytes'] == len(text.encode('utf-8'))
        assert supplied['characters'] == entry['characters'] == len(text)
        assert entry['line_count'] == len(text.splitlines())
    assert len(files['previous_design.json'].encode('utf-8')) > len(files['previous_design.json'])
    assert 'understanding_verified' not in contract


@pytest.mark.parametrize('bad', [None, '', 'not JSON', '[]', '{"bad":"\ud800"}'])
def test_incomplete_nonobject_or_non_utf8_source_is_rejected(bad):
    files = source_files()
    files['design_review.json'] = bad
    with pytest.raises(ProviderError) as error:
        revision_input_packet(files)
    assert error.value.category == 'context_integrity'


@pytest.mark.parametrize('offset', [-1, 0, 1])
def test_exact_40000_character_boundary_changes_only_delivery_mode(offset):
    files = source_files()
    packet, contract = revision_input_packet(files)
    base = revision_task('', files)
    prefix = '\u754c' * (40000 - len(base) + offset)
    task = revision_task(prefix, files)
    assert TASK_CHARACTERS == 40000
    assert len(task) <= 40000
    if offset <= 0:
        assert len(task) == 40000 + offset
        assert packet in task and FALLBACK_MARKER not in task
        assert len(task.encode('utf-8')) > 40000
    else:
        assert DIRECT_MARKER not in task and packet not in task
        assert 'file_backed_fallback; direct_delivery=false' in task
        manifest = block(task, FALLBACK_MARKER)
        assert manifest['direct_delivery'] is False
        assert manifest['files'] == contract['files']
        assert manifest['revision_base_sha256'] == contract['revision_base_sha256']
        assert 'full contents are not included' in task and 'No document was truncated.' in task


def test_task_and_manifest_over_existing_limit_fail_without_truncation():
    files = source_files()
    original = copy.deepcopy(files)
    with pytest.raises(ProviderError) as error:
        revision_task('x' * 40000, files)
    assert error.value.category == 'context_budget'
    assert files == original


@pytest.mark.parametrize('where', ['missing', 'assistant', 'tool_result', 'changed'])
def test_actual_request_must_contain_exact_packet_as_user_task(where):
    files = source_files()
    prompt = revision_task('Revise.', files)
    packet, _ = revision_input_packet(files)
    context = IdeaRevisionContext(files, prompt)
    context.before_request([{'role': 'user', 'content': prompt}])
    bad = {
        'missing': [],
        'assistant': [{'role': 'assistant', 'content': prompt}],
        'tool_result': [{'role': 'user', 'content': 'Tool result for read_file:\n' + prompt}],
        'changed': [{'role': 'user', 'content': prompt.replace(packet, packet[:-1], 1)}],
    }[where]
    with pytest.raises(ProviderError) as error:
        context.before_request(bad)
    assert error.value.category == 'context_integrity'
    with pytest.raises(ProviderError, match='no verified request input'):
        context.after_response(SimpleNamespace(response_id='fake'), SimpleNamespace(request_count=1), {})
    assert context.summary()['deliveries'] == []


def test_receipts_record_delivery_only_and_are_detached_from_external_mutation():
    files = source_files()
    prompt = revision_task('Revise.', files)
    context = IdeaRevisionContext(files, prompt)
    audit = {}
    with pytest.raises(ProviderError, match='no verified request input'):
        context.after_response(SimpleNamespace(response_id='fake'), SimpleNamespace(request_count=1), audit)
    context.before_request([{'role': 'user', 'content': prompt}])
    context.after_response(SimpleNamespace(response_id='fake-response'), SimpleNamespace(request_count=1), audit)
    receipt, = context.summary()['deliveries']
    assert receipt['status'] == 'delivered_complete'
    assert receipt['understanding_verified'] is False
    assert receipt['provider_response_id'] == 'fake-response'
    assert receipt['provider_request_count'] == 1
    receipt['files'][0]['sha256'] = 'changed'
    audit['design_revision_input_delivery'][0]['files'][0]['sha256'] = 'also changed'
    assert context.summary()['deliveries'][0]['files'][0]['sha256'] == digest(files['previous_design.json'])
    with pytest.raises(ProviderError, match='no verified request input'):
        context.after_response(SimpleNamespace(response_id='duplicate'), SimpleNamespace(request_count=1), audit)


@pytest.mark.parametrize('backend', ['json_action', 'native'])
@pytest.mark.parametrize('mode', ['direct', 'legacy_files'])
def test_real_graph_records_exact_delivery_or_honest_file_availability(tmp_path, monkeypatch, backend, mode):
    files = source_files(review_padding=42000 if mode == 'explicit_fallback' else 0)
    original = copy.deepcopy(files)
    prompt = 'Legacy revision task: inspect the supplied files.' if mode == 'legacy_files' else revision_task('Revise.', files)
    packet, contract = revision_input_packet(files)
    expected = json.loads(files['previous_design.json'])
    expected['specification']['objective'] = 'Model-owned revised objective; no scientific success claim.'
    calls = []
    response_id = 'fixture-' + backend + '-' + mode

    def transport(payload):
        calls.append(copy.deepcopy(payload))
        assert len(calls) == 1
        user_tasks = [item['content'] for item in payload['input']
                      if item.get('role') == 'user' and isinstance(item.get('content'), str)]
        assert any(prompt in item for item in user_tasks)
        assert any(packet in item for item in user_tasks) is (mode == 'direct')
        if mode == 'explicit_fallback':
            assert any(FALLBACK_MARKER in item for item in user_tasks)
        arguments = ({'base_sha256': digest(files['previous_design.json']), 'edits': [
            {'path': '/specification/objective', 'value': expected['specification']['objective']} ]}
            if backend == 'json_action' else {'content': encoded(expected)})
        response = tool_response(backend, 'submit_ideas', arguments)
        response['id'] = response_id
        return response

    model = fake_provider(tmp_path, monkeypatch, transport)
    with model.role_budget('idea_generator', max_requests=1, timeout_seconds=60):
        result = run_graph(model, backend, tmp_path, files, prompt)
    assert model.request_count == len(calls) == result.audit['requests_used'] == 1
    assert files == original
    folder = Path(result.workspace)
    assert json.loads((folder / 'design-proposal.json').read_bytes()) == expected
    for name, text in files.items():
        assert (folder / name).read_bytes() == text.encode('utf-8')
    summary = result.audit['design_revision_inputs']
    assert summary['input_contract'] == contract
    assert summary['direct_delivery'] is (mode == 'direct')
    receipt, = summary['deliveries']
    assert receipt['status'] == ('delivered_complete' if mode == 'direct' else 'file_backed_available')
    assert receipt['direct_delivery'] is (mode == 'direct')
    assert receipt['understanding_verified'] is False
    assert receipt['provider_response_id'] == response_id
    assert receipt['provider_request_count'] == 1
    assert receipt['revision_base_sha256'] == digest(files['previous_design.json'])
    assert receipt['files'] == contract['files']
    assert receipt['packet_sha256'] == (digest(packet) if mode == 'direct' else None)
    assert receipt['packet_characters'] == (len(packet) if mode == 'direct' else 0)
    rows = json.loads((folder / 'tool_audit.json').read_bytes())
    assert [item for row in rows for item in row.get('design_revision_input_delivery', [])] == [receipt]


@pytest.mark.parametrize('backend', ['json_action', 'native'])
@pytest.mark.parametrize('missing', REQUIRED_FILES)
def test_promised_packet_with_missing_source_stops_before_provider(tmp_path, monkeypatch, backend, missing):
    files = source_files()
    prompt = revision_task('Revise.', files)
    files.pop(missing)
    calls = []
    model = fake_provider(tmp_path, monkeypatch, lambda payload: calls.append(payload))
    with model.role_budget('idea_generator', max_requests=1, timeout_seconds=60):
        with pytest.raises(ProviderError) as error:
            run_graph(model, backend, tmp_path, files, prompt)
        assert model.role_budget_snapshot()['requests'] == 0
    assert error.value.category == 'context_integrity'
    assert calls == [] and model.request_count == 0
    assert not list(tmp_path.rglob('design-proposal.json'))


@pytest.mark.parametrize('backend', ['json_action', 'native'])
@pytest.mark.parametrize('fault', ['packet_missing', 'packet_changed', 'previous_missing', 'previous_changed',
                                  'review_missing', 'review_changed'])
def test_final_request_and_workspace_integrity_fail_before_provider(tmp_path, monkeypatch, backend, fault):
    files = source_files()
    prompt = revision_task('Revise.', files)
    packet, _ = revision_input_packet(files)
    actual_bound = worker_context.bound_worker_inputs
    checked = []

    def damage(inputs, instructions, tools, directory, **kwargs):
        packed, observation = actual_bound(inputs, instructions, tools, directory, **kwargs)
        checked.append(True)
        if fault.startswith('packet_'):
            packed = copy.deepcopy(packed)
            targets = [item for item in packed if item.get('role') == 'user'
                       and isinstance(item.get('content'), str) and packet in item['content']]
            assert len(targets) == 1
            replacement = '' if fault == 'packet_missing' else packet[:-1]
            targets[0]['content'] = targets[0]['content'].replace(packet, replacement, 1)
        else:
            name = 'previous_design.json' if fault.startswith('previous_') else 'design_review.json'
            path = Path(directory) / name
            if fault.endswith('_missing'):
                path.unlink()
            else:
                path.write_bytes(path.read_bytes().replace(b'\r\n', b'\n'))
        return packed, observation

    monkeypatch.setattr(worker_context, 'bound_worker_inputs', damage)
    calls = []
    model = fake_provider(tmp_path, monkeypatch, lambda payload: calls.append(payload))
    with model.role_budget('idea_generator', max_requests=1, timeout_seconds=60):
        with pytest.raises(ProviderError) as error:
            run_graph(model, backend, tmp_path, files, prompt)
        assert model.role_budget_snapshot()['requests'] == 0
    assert error.value.category == 'context_integrity'
    assert checked == [True] and calls == [] and model.request_count == 0
    assert not list(tmp_path.rglob('design-proposal.json'))
    for path in tmp_path.rglob('tool_audit.json'):
        assert not [item for row in json.loads(path.read_bytes()) for item in row.get('design_revision_input_delivery', [])]


@pytest.mark.parametrize('backend', ['json_action', 'native'])
def test_lossless_old_tool_routing_preserves_packet_and_default_180000_guard(tmp_path, monkeypatch, backend):
    files = source_files()
    prompt = revision_task('Revise.', files)
    packet, _ = revision_input_packet(files)
    folder = tmp_path / 'workspace'
    save_sources(folder, files)
    context = IdeaRevisionContext(files, prompt, folder)
    old = 'Historical \u03b1 \u4e2d\u6587\r\n' * 18000
    latest = 'Latest rejected claim remains unverified; do not relax gates.'
    first = {'role': 'user', 'content': prompt}
    if backend == 'native':
        inputs = [first, {'type': 'function_call', 'name': 'read_json', 'call_id': 'old', 'arguments': '{}'},
                  {'type': 'function_call_output', 'call_id': 'old', 'output': old},
                  {'type': 'function_call', 'name': 'read_json', 'call_id': 'latest', 'arguments': '{}'},
                  {'type': 'function_call_output', 'call_id': 'latest', 'output': latest}]
        field = 'output'
    else:
        old = 'Tool result for read_json:\n' + old
        inputs = [first, {'role': 'assistant', 'content': '{"tool":"read_json","arguments":{}}'},
                  {'role': 'user', 'content': old},
                  {'role': 'assistant', 'content': '{"tool":"read_json","arguments":{}}'},
                  {'role': 'user', 'content': 'Tool result for read_json:\n' + latest}]
        field = 'content'
    frozen_inputs = copy.deepcopy(inputs)
    assert request_characters(inputs, 'SYSTEM', []) > 180000
    packed, observation = bound_worker_inputs(inputs, 'SYSTEM', [], folder)
    assert inputs == frozen_inputs
    assert packed[0] == first and packet in packed[0]['content']
    assert packed[1] == inputs[1] and packed[-2:] == inputs[-2:]
    assert observation['max_characters'] == 180000 and observation['routed_tool_results'] == 1
    assert request_characters(packed, 'SYSTEM', []) <= 180000
    reference = json.loads(packed[2][field])['_bioalgo_history_reference']
    restored = b''.join((folder / name).read_bytes() for name in reference['parts'])
    assert restored == old.encode('utf-8')
    assert hashlib.sha256(restored).hexdigest() == reference['sha256'] == digest(old)
    calls = []

    def transport(payload):
        calls.append(payload)
        assert payload['input'] == packed and packet in payload['input'][0]['content']
        assert request_characters(payload['input'], payload['instructions'], payload.get('tools')) <= 180000
        return {'id': 'routed-fake', 'status': 'completed', 'output': [
            {'type': 'message', 'role': 'assistant', 'content': [
                {'type': 'output_text', 'text': 'Fixture response; delivery only.'}]}], 'usage': {}}

    model = fake_provider(tmp_path, monkeypatch, transport)
    assert model.max_input_characters == 180000
    with model.role_budget('idea_generator', max_requests=1, timeout_seconds=60):
        context.before_request(packed)
        response = model.request(packed, instructions='SYSTEM', role='idea_generator')
        context.after_response(response, model, {})
    assert len(calls) == model.request_count == 1
    assert context.summary()['deliveries'][0]['understanding_verified'] is False


@pytest.mark.parametrize('backend', ['json_action', 'native'])
def test_graph_never_sends_unroutable_request_over_180000(tmp_path, monkeypatch, backend):
    files = source_files()
    prompt = revision_task('Revise.', files)
    monkeypatch.setitem(workers.ROLE_PROMPTS, 'idea_generator', workers.ROLE_PROMPTS['idea_generator'] + 'x' * 180000)
    calls = []
    model = fake_provider(tmp_path, monkeypatch, lambda payload: calls.append(payload))
    assert model.max_input_characters == 180000
    with model.role_budget('idea_generator', max_requests=1, timeout_seconds=60):
        with pytest.raises(ProviderError) as error:
            run_graph(model, backend, tmp_path, files, prompt)
        assert model.role_budget_snapshot()['requests'] == 0
    assert error.value.category == 'context_budget'
    assert error.value.diagnostic['maximum_characters'] == 180000
    assert error.value.diagnostic['scientific_measurement'] is False
    assert calls == [] and model.request_count == 0
    assert not list(tmp_path.rglob('design-proposal.json'))


@pytest.mark.parametrize('review_padding', [0, 42000])
def test_denovo_controller_delivers_sealed_prior_bytes_without_new_stage_or_budget(tmp_path, review_padding):
    files = source_files(review_padding)
    prior_raw = files['previous_design.json']
    # This controller path now derives citations from a validated typed review.
    # Keep exact CRLF/Unicode bytes and the original direct-vs-file-backed cases.
    findings = []
    count = 4 if review_padding else 1
    for index in range(count):
        findings.append({'id': 'fixture_' + str(index), 'kind': 'missing_scientific_definition',
            'claim': 'Define \u03b2 and \u53c2\u7167 precisely; no measured claim.',
            'reason': 'Fixture reason. ' + 'z' * (review_padding // count),
            'limits': 'Transport fixture only.',
            'citations': [{'path': 'experiment.json', 'sha256': digest(prior_raw),
                           'json_pointer': '/specification/objective'}]})
    review_raw = json.dumps({'blockers': findings, 'recommendations': []}, ensure_ascii=False, indent=2).replace('\n', '\r\n') + '\r\n'
    files['design_review.json'] = review_raw
    calls = []
    literature = {'sources': [
        {'source_id': source, 'algorithm': 'fixture method', 'procedure': ['fixture step'],
         'assumptions': ['unverified'], 'reported_evidence': ['fixture only'], 'limitations': ['not measured'],
         'venue_context': 'metadata only'} for source in sorted(SOURCES)], 'synthesis': 'No scientific claim.'}

    def stage(name, role, prompt, required_artifacts, **kwargs):
        initial = kwargs.get('initial', {})
        calls.append((name, role, prompt, copy.deepcopy(initial)))
        if name == 'denovo-literature':
            content = {'literature-review.json': encoded(literature)}
        elif name == 'denovo-ideas-0':
            assert DIRECT_MARKER not in prompt and not set(REQUIRED_FILES) & set(initial)
            content = {'design-proposal.json': prior_raw}
        elif name == 'denovo-design-review-0':
            content = {'review.json': review_raw}
        elif name == 'denovo-ideas-1':
            assert initial['previous_design.json'].encode('utf-8') == prior_raw.encode('utf-8')
            assert initial['design_review.json'].encode('utf-8') == review_raw.encode('utf-8')
            required = {'previous_design.json', 'design_review.json', 'task_contract.md',
                        'design_review_citations.json'}
            assert required <= set(initial)
            assert set(initial) - required == {'sources/index.json', 'literature-review.json'}
            packet, contract = revision_input_packet(initial)
            assert contract['version'] == 2
            assert all(row['sha256'] == digest(initial[row['path']]) for row in contract['files'])
            if review_padding:
                assert packet not in prompt and DIRECT_MARKER not in prompt
                assert block(prompt, FALLBACK_MARKER)['files'] == contract['files']
            else:
                assert packet in prompt
                assert {row['path']: row['content'] for row in block(prompt, DIRECT_MARKER)['files']} == {name: initial[name] for name in required}
            content = {'design-proposal.json': encoded(design())}
        elif name == 'denovo-design-review-1':
            assert initial['previous_review_proposal.json'].encode('utf-8') == prior_raw.encode('utf-8')
            assert initial['previous_review.json'].encode('utf-8') == review_raw.encode('utf-8')
            history = kwargs['review_history_contract']
            assert history['scope'] == 'proposal_review_history'
            assert history['current_proposal_sha256'] == digest(initial['experiment.json'])
            identity = json.loads(initial['review_history_identity.json'])
            assert identity['previous']['revision'] == 0 and identity['current']['revision'] == 1
            assert identity['previous']['parent_identity'] is None
            assert kwargs['review_scope'] == 'fresh_design'
            content = {'review.json': encoded({'blockers': [], 'recommendations': []})}
        elif name == 'round-001-develop':
            assert initial['candidate.py'] == ''
            content = {'candidate.py': '# fake stage artifact only\n', 'design.md': 'No execution or scientific claim.'}
        else:
            raise AssertionError('Unexpected additional model stage: ' + name)
        directory = tmp_path / name
        directory.mkdir()
        for filename, value in content.items():
            (directory / filename).write_bytes(value.encode('utf-8'))
        result = {'workspace': str(directory), 'artifacts': [
            {'path': str(directory / filename), 'sha256': digest(content[filename])} for filename in required_artifacts]}
        if kwargs.get('validator') is not None:
            kwargs['validator'](result)
        return result

    result = fresh_initial_design(stage, contract='Frozen fixture contract; unchanged gates.', context={},
        source_files={'sources/index.json': encoded(sorted(SOURCES))}, source_ids=SOURCES,
        brief='Fixture evidence only.', validate_review=lambda result: None, review_attempts=1)
    assert [name for name, _, _, _ in calls] == [
        'denovo-literature', 'denovo-ideas-0', 'denovo-design-review-0',
        'denovo-ideas-1', 'denovo-design-review-1', 'round-001-develop']
    assert result['proposal']['action'] == 'denovo' and result['proposal']['parent_id'] is None
    assert (tmp_path / 'denovo-ideas-0/design-proposal.json').read_bytes() == prior_raw.encode('utf-8')
    assert (tmp_path / 'denovo-design-review-0/review.json').read_bytes() == review_raw.encode('utf-8')
