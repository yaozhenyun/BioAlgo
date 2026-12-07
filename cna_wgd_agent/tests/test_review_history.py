"""Prior-review context transport only: mock providers, exact C9 fixtures, no science/model jobs."""
import copy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import socket
from types import SimpleNamespace

import pytest

from bioalgo import worker_context
from bioalgo.autonomous_release import bound_file
from bioalgo.design_review import design_review_packet, validate_design_review, validate_design_review_result
from bioalgo.provider import Provider, ProviderError
from bioalgo.review_history import (DIRECT_MARKER, FALLBACK_MARKER, HISTORY_INSTRUCTIONS, REQUIRED_FILES,
    ReviewHistoryContext, attach_review_history, review_history_packet, snapshot_review, validate_review_history_result)
from bioalgo.workers import DeepAgentsWorker
from test_analysis_submission import tool_response, bound_tools

SUFFIX = '\nPreserve evidence snapshot IDs, information tiers, evaluator versions, unsuccessful cases and metric denominators in your output.'
FRESH_PROMPT = ('Review this fresh initial algorithm before implementation. There is no selected parent, source code or measured '
    'performance. Inspect experiment.json and task_contract.md for mathematical completeness, units, axes, '
    'reference-free/H&E dataflow, memory and inference leakage. Cite a concrete contradiction or missing '
    'scientific definition for each blocker; do not assert predicted superiority as fact. Submit review.json.')
FIXTURES = Path(__file__).parent / 'fixtures/review_history_c9'


def digest(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':'))


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    monkeypatch.setenv('LLM_API_KEY', 'fixture-key')
    monkeypatch.setenv('LLM_BASE_URL', 'https://offline.invalid/v1')
    monkeypatch.setenv('LLM_MODEL', 'fixture')
    def forbidden(*args, **kwargs):
        raise AssertionError('Offline engineering test forbids network and actual model requests')
    monkeypatch.setattr(Provider, '_transport', forbidden)
    monkeypatch.setattr(socket, 'create_connection', forbidden)
    monkeypatch.setattr(socket.socket, 'connect', forbidden)


def make_inputs(tmp_path, padding=0, route='fresh_design'):
    folder = tmp_path / 'originals'
    folder.mkdir()
    old = '{\r\n "specification": {"rule":"RNA \u03b1 \u4e2d\u6587"}\r\n}\r\n'
    review = json.dumps({'blockers': ['Prior judgment, not scientific evidence.'],
                        'recommendations': ['Optional earlier advice. ' + 'z' * padding]}, indent=2).replace('\n', '\r\n') + '\r\n'
    (folder / 'proposal.json').write_bytes(old.encode('utf-8'))
    (folder / 'review.json').write_bytes(review.encode('utf-8'))
    contract = 'Frozen CURRENT contract. No new gates or scientific choices.\n'
    parent = None if route == 'fresh_design' else {'id': 'seed', 'code_sha256': 'a' * 64, 'correctness': 'passed'}
    snapshot = snapshot_review(bound_file(folder / 'proposal.json'), bound_file(folder / 'review.json'),
        route=route, attempted_candidate_id='round-001', revision=0, parent_identity=parent, contract=contract)
    initial = {'experiment.json': '{"specification":{"rule":"current exact rule"}}', 'task_contract.md': contract}
    if route == 'parent_proposal':
        initial.update({'parent.py': '# Reader fixture only; never executed.\n', 'parent_identity.json': encode(parent)})
    files, binding = attach_review_history(initial, snapshot, contract=contract,
        current_identity={'attempted_candidate_id': 'round-001', 'revision': 1, 'parent_identity': parent})
    return files, binding, snapshot


def provider(tmp_path, monkeypatch, transport):
    model = Provider(tmp_path / 'requests.jsonl', request_limit=None, max_retries=0)
    monkeypatch.setattr(model, '_transport', transport)
    return model


def run_graph(model, backend, tmp_path, files, binding, route='fresh_design', base='Review current proposal.'):
    kwargs = {}
    if route == 'fresh_design':
        packet, contract = design_review_packet(files)
        base += packet
        kwargs.update(review_scope='fresh_design', review_input_contract=contract)
    return DeepAgentsWorker(model, backend, explicit_submission=True).run(
        'code_reviewer', base, tmp_path / 'workers', initial_files=files,
        required_artifacts=['review.json'], review_history_contract=binding, **kwargs)


def test_exact_unicode_crlf_packet_and_detached_bindings(tmp_path):
    files, binding, snapshot = make_inputs(tmp_path)
    frozen = copy.deepcopy(files)
    packet, expected = review_history_packet(files, snapshot['sources'])
    payload = json.loads(packet.split('\n', 2)[2].rsplit('\n', 1)[0])
    assert expected == binding
    assert [row['path'] for row in payload['files']] == list(REQUIRED_FILES)
    for row in payload['files']:
        assert row['content'].encode('utf-8') == files[row['path']].encode('utf-8')
        assert row['sha256'] == digest(row['content'])
        assert row['bytes'] == len(row['content'].encode('utf-8'))
    assert '\r\n' in files[REQUIRED_FILES[0]]
    assert digest(files[REQUIRED_FILES[0]]) != digest(files[REQUIRED_FILES[0]].replace('\r\n', '\n'))
    context = ReviewHistoryContext(files, binding)
    task = context.task('Review.')
    context.before_request([{'role': 'user', 'content': task}])
    audit = {}
    context.after_response(SimpleNamespace(response_id='fixture'), SimpleNamespace(request_count=1), audit)
    summary = context.summary()
    summary['deliveries'][0]['files'][0]['sha256'] = 'changed'
    audit['review_history_delivery'][0]['files'][0]['sha256'] = 'changed'
    assert context.summary()['deliveries'][0]['files'] == binding['files']
    assert files == frozen


@pytest.mark.parametrize('offset', [-1, 0, 1])
def test_exact_task_boundary_after_all_suffixes_and_retry_text(tmp_path, offset):
    files, binding, _ = make_inputs(tmp_path)
    context = ReviewHistoryContext(files, binding)
    base = context.task('')
    prefix = 'x' * (40000 - len(base) - len(SUFFIX) - len('\nPrevious submission rejected: fixture correction') + offset)
    original = prefix + SUFFIX + '\nPrevious submission rejected: fixture correction'
    task = context.task(original)
    assert original in task and len(task) <= 40000
    assert context.direct is (offset <= 0)
    if offset <= 0:
        assert len(task) == 40000 + offset and context.packet in task
    else:
        assert FALLBACK_MARKER in task and context.packet not in task
        assert 'direct_delivery=false' in task and 'neither reading nor understanding' in task
    with pytest.raises(ProviderError, match='context_budget'):
        context.task('x' * 40000 + SUFFIX)


@pytest.mark.parametrize('backend', ['native', 'json_action'])
@pytest.mark.parametrize('route', ['fresh_design', 'parent_proposal'])
@pytest.mark.parametrize('padding', [0, 42000])
def test_real_graph_both_routes_direct_or_honest_file_fallback(tmp_path, monkeypatch, backend, route, padding):
    files, binding, _ = make_inputs(tmp_path, padding, route)
    original = copy.deepcopy(files)
    calls = []
    packet, _ = review_history_packet(files, binding['source_bindings'])
    def transport(payload):
        calls.append(copy.deepcopy(payload))
        tasks = [item['content'] for item in payload['input'] if item.get('role') == 'user' and isinstance(item.get('content'), str)]
        assert len(calls) == 1
        assert any(packet in text for text in tasks) is (padding == 0)
        assert any(FALLBACK_MARKER in text for text in tasks) is (padding != 0)
        assert any(SUFFIX in text and HISTORY_INSTRUCTIONS in text for text in tasks)
        assert not bound_tools(payload, backend) & {'execute', 'task', 'write_file', 'edit_file'}
        if route == 'fresh_design':
            current_packet, _ = design_review_packet(files)
            assert any(current_packet in text for text in tasks)
        response = tool_response(backend, 'submit_review', {'document': {'blockers': [], 'recommendations': []}})
        response['id'] = 'fixture-history-response'
        return response
    model = provider(tmp_path, monkeypatch, transport)
    with model.role_budget('code_reviewer', max_requests=1, timeout_seconds=60):
        result = run_graph(model, backend, tmp_path, files, binding, route)
    assert result.audit['requests_used'] == model.request_count == len(calls) == 1
    summary = validate_review_history_result(asdict(result), binding, files)
    receipt, = summary['deliveries']
    assert receipt['direct_delivery'] is (padding == 0)
    assert receipt['status'] == ('delivered_complete' if padding == 0 else 'file_backed_available')
    assert receipt['packet_sha256'] == (binding['packet_sha256'] if padding == 0 else None)
    assert receipt['understanding_verified'] is False
    assert receipt['provider_response_id'] == 'fixture-history-response'
    assert receipt['provider_request_count'] == 1
    if route == 'fresh_design':
        _, current_contract = design_review_packet(files)
        validate_design_review_result(asdict(result), current_contract, files)
    assert files == original
    for name, text in files.items():
        assert (Path(result.workspace) / name).read_bytes() == text.encode('utf-8')
    audit = json.loads((Path(result.workspace) / 'tool_audit.json').read_text())
    assert [row for entry in audit for row in entry.get('review_history_delivery', [])] == [receipt]


@pytest.mark.parametrize('backend', ['native', 'json_action'])
@pytest.mark.parametrize('fault', ['request_missing', 'request_changed', 'request_tool_result', 'request_assistant',
    'workspace_changed', 'workspace_missing', 'original_changed', 'original_missing', 'current_changed'])
def test_integrity_rejected_before_any_provider_request(tmp_path, monkeypatch, backend, fault):
    files, binding, _ = make_inputs(tmp_path, route='parent_proposal')
    actual_bound = worker_context.bound_worker_inputs
    def damage(inputs, instructions, tools, directory, **kwargs):
        packed, observation = actual_bound(inputs, instructions, tools, directory, **kwargs)
        packed = copy.deepcopy(packed)
        if fault.startswith('request_'):
            item = next(item for item in packed if item.get('role') == 'user' and DIRECT_MARKER in item.get('content', ''))
            if fault == 'request_missing': item['content'] = 'History omitted'
            elif fault == 'request_changed': item['content'] = item['content'].replace('ordinary implementation detail', 'FORGED', 1)
            elif fault == 'request_tool_result': item['content'] = 'Tool result for read_file:\n' + item['content']
            else: item['role'] = 'assistant'
        else:
            path = (Path(binding['source_bindings'][REQUIRED_FILES[0]]['path']) if fault.startswith('original_') else
                    Path(directory) / ('experiment.json' if fault == 'current_changed' else REQUIRED_FILES[0]))
            if fault.endswith('missing'): path.unlink()
            else: path.write_bytes(path.read_bytes() + b' ')
        return packed, observation
    monkeypatch.setattr(worker_context, 'bound_worker_inputs', damage)
    calls = []
    model = provider(tmp_path, monkeypatch, lambda payload: calls.append(payload))
    with model.role_budget('code_reviewer', max_requests=1, timeout_seconds=60):
        with pytest.raises(ProviderError) as caught:
            run_graph(model, backend, tmp_path, files, binding, route='parent_proposal')
        assert model.role_budget_snapshot()['requests'] == 0
    assert caught.value.category == 'context_integrity'
    assert calls == [] and model.request_count == 0
    assert not list(tmp_path.rglob('workers/**/review.json'))


@pytest.mark.parametrize('fault', ['source_sha', 'packet_sha', 'current_proposal', 'current_contract', 'missing_history', 'unbound'])
def test_forged_contract_or_missing_source_stops_pre_request(tmp_path, monkeypatch, fault):
    files, binding, _ = make_inputs(tmp_path)
    if fault == 'source_sha': binding['source_bindings'][REQUIRED_FILES[0]]['sha256'] = '0' * 64
    elif fault == 'packet_sha': binding['packet_sha256'] = '0' * 64
    elif fault == 'current_proposal': files['experiment.json'] += ' '
    elif fault == 'current_contract': files['task_contract.md'] += ' '
    elif fault == 'missing_history': files.pop(REQUIRED_FILES[1])
    else: binding = None
    calls = []
    model = provider(tmp_path, monkeypatch, lambda payload: calls.append(payload))
    with pytest.raises(ProviderError) as caught:
        run_graph(model, 'native', tmp_path, files, binding, 'parent_proposal')
    assert caught.value.category == 'context_integrity'
    assert calls == [] and model.request_count == 0


@pytest.mark.parametrize('where', ['empty', 'assistant', 'tool_result'])
def test_no_receipt_for_unverified_request_or_uncompleted_response(tmp_path, where):
    files, binding, _ = make_inputs(tmp_path)
    context = ReviewHistoryContext(files, binding)
    task = context.task('Review.')
    context.before_request([{'role': 'user', 'content': task}])
    bad = [] if where == 'empty' else [{'role': 'assistant' if where == 'assistant' else 'user',
                                      'content': task if where == 'assistant' else 'Tool result for read_file:\n' + task}]
    with pytest.raises(ProviderError): context.before_request(bad)
    with pytest.raises(ProviderError):
        context.after_response(SimpleNamespace(response_id='forged'), SimpleNamespace(request_count=1), {})
    assert context.summary()['deliveries'] == []


@pytest.mark.parametrize('fault', ['missing_summary', 'no_receipts', 'false_full_delivery', 'false_understanding',
                                   'changed_source', 'changed_snapshot', 'changed_contract'])
def test_result_validation_fails_before_review_is_consumed(tmp_path, fault):
    files, binding, _ = make_inputs(tmp_path, padding=42000)
    folder = tmp_path / 'worker'; folder.mkdir()
    for name, text in files.items(): (folder / name).write_bytes(text.encode())
    context = ReviewHistoryContext(files, binding, folder)
    task = context.task('Review.')
    context.before_request([{'role': 'user', 'content': task}])
    context.after_response(SimpleNamespace(response_id='fixture'), SimpleNamespace(request_count=1), {})
    summary = context.summary()
    result = {'workspace': str(folder), 'audit': {'review_history': summary}}
    assert validate_review_history_result(result, binding, files)['direct_delivery'] is False
    if fault == 'missing_summary': result['audit'] = {}
    elif fault == 'no_receipts': summary['deliveries'] = []
    elif fault == 'false_full_delivery': summary['deliveries'][0]['status'] = 'delivered_complete'
    elif fault == 'false_understanding': summary['deliveries'][0]['understanding_verified'] = True
    elif fault == 'changed_source': Path(binding['source_bindings'][REQUIRED_FILES[1]]['path']).write_text('{}')
    elif fault == 'changed_snapshot': (folder / REQUIRED_FILES[1]).write_text('{}')
    else: summary['input_contract']['packet_sha256'] = 'f' * 64
    with pytest.raises(ProviderError): validate_review_history_result(result, binding, files)


def load_fixture(label):
    manifest = json.loads((FIXTURES / 'manifest.json').read_text())
    entry = manifest['files'][label]
    path = FIXTURES / entry['file']
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == entry['sha256']
    assert len(raw) == entry['bytes']
    return raw.decode('utf-8'), bound_file(path)


@pytest.mark.parametrize('backend', ['native', 'json_action'])
@pytest.mark.parametrize('route', ['fresh_design', 'parent_revision', 'parent_next_round'])
def test_actual_c9_contexts_reach_both_backends_unchanged(tmp_path, monkeypatch, backend, route):
    if route == 'fresh_design':
        proposal, old_binding = load_fixture('denovo_previous_proposal')
        review, review_binding = load_fixture('denovo_previous_review')
        current, _ = load_fixture('denovo_experiment.json')
        contract, _ = load_fixture('denovo_task_contract.md')
        old_identity, current_identity = None, None
        old_round = current_round = 'round-001'
        previous_revision, revision = 0, 1
    else:
        old_label = 'parent_round2_initial' if route == 'parent_revision' else 'parent_round1_final'
        current_label = 'parent_round2_final' if route == 'parent_revision' else 'parent_round2_initial'
        proposal, old_binding = load_fixture(old_label + '_experiment.json')
        review, review_binding = load_fixture(old_label + '_review.json')
        current, _ = load_fixture(current_label + '_experiment.json')
        contract, _ = load_fixture('parent_task_contract.md')
        old_identity = json.loads(load_fixture(old_label + '_parent_identity.json')[0])
        current_identity = json.loads(load_fixture(current_label + '_parent_identity.json')[0])
        old_round, current_round = ('round-002' if route == 'parent_revision' else 'round-001'), 'round-002'
        previous_revision, revision = (0, 1) if route == 'parent_revision' else (1, 0)
        assert old_identity == current_identity
    scope = 'fresh_design' if route == 'fresh_design' else 'parent_proposal'
    snapshot = snapshot_review(old_binding, review_binding, route=scope, attempted_candidate_id=old_round,
                               revision=previous_revision, parent_identity=old_identity, contract=contract)
    files, binding = attach_review_history({'experiment.json': current, 'task_contract.md': contract}, snapshot,
        contract=contract, current_identity={'attempted_candidate_id': current_round, 'revision': revision, 'parent_identity': current_identity})
    prompt = FRESH_PROMPT if route == 'fresh_design' else 'Review current proposal under this CURRENT contract:\n' + contract
    seen = []
    def transport(payload):
        tasks = [item['content'] for item in payload['input'] if item.get('role') == 'user' and isinstance(item.get('content'), str)]
        task = next(text for text in tasks if HISTORY_INSTRUCTIONS in text)
        seen.append(task)
        assert len(task) <= 40000
        if route == 'fresh_design':
            packet, _ = design_review_packet(files)
            assert packet in task and FALLBACK_MARKER in task
            body = json.loads(packet.split('\n', 2)[2].rsplit('\n', 1)[0])
            numbered = next(row['line_numbered_content'] for row in body['files'] if row['path'] == 'task_contract.md')
            assert ''.join(line.split('\t', 1)[1] for line in numbered.splitlines(keepends=True)) == files['task_contract.md']
        response = tool_response(backend, 'submit_review', {'document': {'blockers': [], 'recommendations': []}})
        response['id'] = 'fixture-c9-context-only'
        return response
    model = provider(tmp_path, monkeypatch, transport)
    with model.role_budget('code_reviewer', max_requests=1, timeout_seconds=60):
        result = run_graph(model, backend, tmp_path, files, binding, scope, prompt)
    assert len(seen) == model.request_count == 1
    summary = validate_review_history_result(asdict(result), binding, files)
    assert summary['deliveries'][0]['understanding_verified'] is False
    assert (Path(result.workspace) / REQUIRED_FILES[0]).read_bytes() == proposal.encode()
    assert (Path(result.workspace) / REQUIRED_FILES[1]).read_bytes() == review.encode()
    if route == 'fresh_design':
        assert summary['deliveries'][0]['status'] == 'file_backed_available'
        with pytest.raises(ProviderError, match='context_budget'):
            ReviewHistoryContext(files, binding).task(FRESH_PROMPT + design_review_packet(files)[0] + SUFFIX + '\nPrevious submission rejected: ' + 'x' * 3000)


def test_history_cannot_be_cited_as_current_fresh_design_evidence(tmp_path):
    files, binding, _ = make_inputs(tmp_path)
    finding = {'id': 'old-opinion', 'kind': 'missing_scientific_definition', 'claim': 'Prior reviewer said so',
        'reason': 'Historical judgment only', 'limits': 'No current evidence',
        'citations': [{'path': REQUIRED_FILES[0], 'sha256': digest(files[REQUIRED_FILES[0]]), 'json_pointer': ''}]}
    with pytest.raises(ValueError, match='current required'):
        validate_design_review({'blockers': [finding], 'recommendations': []}, files)
    assert validate_design_review({'blockers': [], 'recommendations': []}, files) == {'blockers': [], 'recommendations': []}


def test_snapshot_mismatched_contract_fails_without_mutating_current_inputs(tmp_path):
    files, binding, snapshot = make_inputs(tmp_path)
    initial = {'experiment.json': '{}'}
    with pytest.raises(ProviderError, match='different task contract'):
        attach_review_history(initial, snapshot, contract='Changed contract', current_identity={})
    assert initial == {'experiment.json': '{}'}
