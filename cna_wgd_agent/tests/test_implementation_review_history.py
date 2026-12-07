"""Offline engineering checks for bound repair continuity; never run candidate code."""
import copy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import socket
from types import SimpleNamespace

import pytest

from bioalgo.autonomous_release import bound_file
from bioalgo.implementation_review_history import (SCOPE, IDENTITY_FILE, REQUIRED_FILES,
    HISTORY_INSTRUCTIONS, snapshot_implementation_review, attach_implementation_review_history)
from bioalgo.provider import Provider, ProviderError
from bioalgo.review_history import (ReviewHistoryContext, validate_review_history_result,
    DIRECT_MARKER, FALLBACK_MARKER)
from bioalgo.workers import DeepAgentsWorker
from test_analysis_submission import tool_response, bound_tools


def digest(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv('LLM_API_KEY', 'fixture-key')
    monkeypatch.setenv('LLM_BASE_URL', 'https://offline.invalid/v1')
    monkeypatch.setenv('LLM_MODEL', 'fixture')
    def forbidden(*args, **kwargs):
        raise AssertionError('No real network, model requests or scientific execution')
    monkeypatch.setattr(Provider, '_transport', forbidden)
    monkeypatch.setattr(socket, 'create_connection', forbidden)
    monkeypatch.setattr(socket.socket, 'connect', forbidden)


def make_inputs(tmp_path, *, large_source=False, large_review=False, probe=True):
    originals = tmp_path / 'originals'
    originals.mkdir()
    old = '# Prior source only; must never execute. \u4e2d\u6587\r\ndef f():\r\n    return 1\r\n'
    if large_source:
        old = '# source context ' + 'x' * 120000 + '\n' + old
    new = old.replace('return 1', 'return 2')
    texts = {'old.py': old, 'design.md': '# Exact old design\r\nRNA \u03b1\r\n',
        'review.json': json.dumps({'blockers': [{'id': 'Previous-claim', 'claim': 'Untrusted old judgment ' + ('z' * 42000 if large_review else '')}],
            'recommendations': []}, indent=2).replace('\n', '\r\n') + '\r\n'}
    for name, text in texts.items():
        (originals / name).write_bytes(text.encode('utf-8'))
    identity = {'candidate_id': 'round-001', 'parent_id': 'seed', 'code_sha256': digest(old), 'repair_index': 0}
    receipts = []
    if probe:
        observation = {'status': 'completed', 'job_status': 'completed', 'exit_code': 0,
            'source_sha256': digest(old), 'scalars': {'returned': 1.0}}
        (originals / 'evidence.json').write_text(json.dumps(observation), encoding='utf-8')
        receipts = [{**observation, 'accepted': True, 'evidence_path': str(originals / 'evidence.json'),
            'evidence_sha256': bound_file(originals / 'evidence.json')['sha256']}]
    snapshot = snapshot_implementation_review(bound_file(originals / 'old.py'),
        bound_file(originals / 'design.md'), bound_file(originals / 'review.json'),
        identity=identity, contract='Frozen contract.', probe_receipts=receipts + receipts)
    initial = {'candidate.py': new, 'design.md': '# Current repaired design.\n',
        'experiment.json': '{"scientific_change":"same experiment"}'}
    files, contract = attach_implementation_review_history(initial, snapshot,
        contract='Frozen contract.', current_identity={**identity, 'code_sha256': digest(new), 'repair_index': 1})
    return files, contract, snapshot, initial, receipts


def test_exact_prior_bytes_distinct_scope_and_small_direct_packet(tmp_path):
    files, contract, snapshot, initial, receipts = make_inputs(tmp_path, large_source=True)
    assert files['candidate.py'] == initial['candidate.py']
    assert files[REQUIRED_FILES[0]].encode() == Path(snapshot['sources'][REQUIRED_FILES[0]]['path']).read_bytes()
    assert files[REQUIRED_FILES[2]].encode() == Path(snapshot['sources'][REQUIRED_FILES[2]]['path']).read_bytes()
    assert contract['scope'] == SCOPE
    assert 'x' * 10000 not in ReviewHistoryContext(files, contract).packet
    assert REQUIRED_FILES[0] in contract['file_backed_paths']
    assert REQUIRED_FILES[0].endswith('.txt')
    context = ReviewHistoryContext(files, contract)
    prompt = context.task('Review current implementation.')
    assert context.direct is True and len(prompt) <= 40000
    assert HISTORY_INSTRUCTIONS in prompt
    assert 'return 2' in context.packet and 'return 1' in context.packet
    assert len(json.loads(files['historical_source_probe_receipts.json'])['receipts']) == 1
    identity = json.loads(files[IDENTITY_FILE])
    assert identity['previous']['code_sha256'] != identity['current']['code_sha256']
    assert identity['historical_probe_evidence_is_current'] is False
    assert initial.keys() == {'candidate.py', 'design.md', 'experiment.json'}


@pytest.mark.parametrize('backend', ['native', 'json_action'])
@pytest.mark.parametrize('large_review', [False, True])
def test_real_worker_delivery_with_mock_provider_and_no_probe_grant(tmp_path, monkeypatch, backend, large_review):
    files, contract, _, _, _ = make_inputs(tmp_path, large_source=True, large_review=large_review)
    calls = []
    model = Provider(tmp_path / 'requests.jsonl', request_limit=None, max_retries=0)
    def transport(payload):
        calls.append(copy.deepcopy(payload))
        assert not bound_tools(payload, backend) & {'execute', 'task', 'write_file', 'edit_file'}
        tasks = [x.get('content', '') for x in payload['input'] if x.get('role') == 'user']
        assert any(SCOPE in x and HISTORY_INSTRUCTIONS in x for x in tasks)
        assert any(FALLBACK_MARKER in x for x in tasks) is large_review
        assert all('x' * 10000 not in x for x in tasks)
        response = tool_response(backend, 'submit_review', {'document': {'blockers': [], 'recommendations': []}})
        response['id'] = 'mock-history-response'
        return response
    monkeypatch.setattr(model, '_transport', transport)
    with model.role_budget('code_reviewer', max_requests=1, timeout_seconds=60):
        result = DeepAgentsWorker(model, backend, explicit_submission=True).run('code_reviewer',
            'Review the current candidate.', tmp_path / 'workers', initial_files=files,
            required_artifacts=['review.json'], review_history_contract=contract)
    summary = validate_review_history_result(asdict(result), contract, files)
    receipt, = summary['deliveries']
    assert summary['scope'] == SCOPE and receipt['scope'] == SCOPE
    assert receipt['direct_delivery'] is (not large_review)
    assert receipt['status'] == ('file_backed_available' if large_review else 'delivered_context_with_file_backed_history')
    assert receipt['understanding_verified'] is False
    assert model.request_count == len(calls) == 1
    for name in files:
        assert (Path(result.workspace) / name).read_bytes() == files[name].encode('utf-8')


@pytest.mark.parametrize('fault', ['old_source', 'old_design', 'old_review', 'old_receipt',
    'current_source', 'current_design', 'current_experiment', 'contract', 'identity', 'diff', 'forged_probe'])
def test_tamper_rejected_without_model_call(tmp_path, fault):
    files, contract, snapshot, _, _ = make_inputs(tmp_path)
    if fault.startswith('old_'):
        key = {'old_source': REQUIRED_FILES[0], 'old_design': REQUIRED_FILES[1],
            'old_review': REQUIRED_FILES[2], 'old_receipt': 'historical-probes/receipt-000.json'}[fault]
        Path(snapshot['sources'][key]['path']).write_text('changed', encoding='utf-8')
    elif fault == 'identity':
        value = json.loads(files[IDENTITY_FILE]);value['current']['code_sha256'] = 'f' * 64
        files[IDENTITY_FILE] = json.dumps(value)
    elif fault == 'forged_probe':
        value = json.loads(files['historical_source_probe_receipts.json']);value['current_source_evidence'] = True
        files['historical_source_probe_receipts.json'] = json.dumps(value)
    elif fault == 'diff':
        name = next(name for name in files if name.startswith('repair-changes/'))
        files[name] += 'forged diff'
    else:
        key = {'current_source': 'candidate.py', 'current_design': 'design.md',
            'current_experiment': 'experiment.json', 'contract': 'task_contract.md'}[fault]
        files[key] += ' changed'
    with pytest.raises(ProviderError):
        ReviewHistoryContext(files, contract)


@pytest.mark.parametrize('where', ['original', 'workspace'])
def test_mutation_between_request_and_response_fails(tmp_path, where):
    files, contract, snapshot, _, _ = make_inputs(tmp_path)
    directory = tmp_path / 'workspace';directory.mkdir()
    for name, text in files.items():
        path = directory / name;path.parent.mkdir(parents=True, exist_ok=True);path.write_bytes(text.encode())
    context = ReviewHistoryContext(files, contract, directory)
    prompt = context.task('Review.')
    context.before_request([{'role': 'user', 'content': prompt}])
    path = (Path(snapshot['sources'][REQUIRED_FILES[0]]['path']) if where == 'original'
        else directory / 'candidate.py')
    path.write_text('changed', encoding='utf-8')
    with pytest.raises(ProviderError):
        context.after_response(SimpleNamespace(response_id='x'), SimpleNamespace(request_count=1), {})


def test_snapshot_wrong_identity_and_probe_source_rejected(tmp_path):
    files, _, snapshot, _, receipts = make_inputs(tmp_path)
    args = [snapshot['sources'][key] for key in REQUIRED_FILES[:3]]
    with pytest.raises(ProviderError):
        snapshot_implementation_review(*args, identity={'code_sha256': 'f' * 64}, contract='Frozen contract.')
    receipts[0]['source_sha256'] = 'f' * 64
    with pytest.raises(ProviderError):
        snapshot_implementation_review(*args, identity=snapshot['identity'], contract='Frozen contract.', probe_receipts=receipts)


def test_changed_contract_collision_and_snapshot_mutation_fail(tmp_path):
    _, _, snapshot, initial, _ = make_inputs(tmp_path)
    current = {'candidate_id': 'round-001', 'code_sha256': digest(initial['candidate.py'])}
    with pytest.raises(ProviderError):
        attach_implementation_review_history(initial, snapshot, contract='Changed contract.', current_identity=current)
    with pytest.raises(ProviderError):
        attach_implementation_review_history({**initial, IDENTITY_FILE: '{}'}, snapshot,
            contract='Frozen contract.', current_identity=current)
    snapshot['files'][REQUIRED_FILES[0]] += '# forged'
    with pytest.raises(ProviderError):
        attach_implementation_review_history(initial, snapshot, contract='Frozen contract.', current_identity=current)


def test_unchanged_source_no_diff_and_no_evidence_invention(tmp_path):
    _, _, snapshot, initial, _ = make_inputs(tmp_path, probe=False)
    initial['candidate.py'] = snapshot['files'][REQUIRED_FILES[0]]
    files, binding = attach_implementation_review_history(initial, snapshot, contract='Frozen contract.',
        current_identity={'candidate_id': 'round-001', 'parent_id': 'seed', 'repair_index': 1, 'code_sha256': digest(initial['candidate.py'])})
    assert json.loads(files[IDENTITY_FILE])['repair_diff_files'] == {}
    assert json.loads(files['historical_source_probe_receipts.json'])['receipts'] == []
    assert binding['scope'] == SCOPE


def test_oversized_original_and_missing_review_fail(tmp_path):
    _, _, snapshot, _, _ = make_inputs(tmp_path)
    original = Path(snapshot['sources'][REQUIRED_FILES[0]]['path']);original.write_text('x' * 256001)
    args = [snapshot['sources'][key] for key in REQUIRED_FILES[:3]]
    args[0] = bound_file(original)
    with pytest.raises(ProviderError):
        snapshot_implementation_review(*args, identity={'code_sha256': args[0]['sha256']}, contract='Frozen contract.')


from test_copykat_campaign_flow import framework


@pytest.mark.parametrize('retain_new_blocker', [False, True])
def test_campaign_repair_review_receives_bound_history_and_keeps_budgets(framework, monkeypatch, retain_new_blocker):
    from contextlib import nullcontext
    from bioalgo import copykat_campaign as campaign
    from bioalgo.util import write_json, read_json, sha256
    root, config, roles, _ = framework
    config['max_rounds'] = 1
    provider = campaign.provider_for(root, config)
    budgets = []
    def budget(role, **kwargs):
        budgets.append((role, dict(kwargs)))
        return nullcontext()
    provider.role_budget = budget
    monkeypatch.setattr(campaign, 'provider_for', lambda *args: provider)
    original = campaign.DeepAgentsWorker.run
    reviews = []
    old = {}
    def worker(self, role, prompt, *args, **kwargs):
        initial = kwargs.get('initial_files') or {}
        implementation = role == 'code_reviewer' and 'candidate.py' in initial
        if implementation and reviews:
            binding = kwargs['review_history_contract']
            assert binding['scope'] == SCOPE
            identity = json.loads(initial[IDENTITY_FILE])
            assert identity['previous']['repair_index'] == 0 and identity['current']['repair_index'] == 1
            assert identity['previous']['code_sha256'] == old['code_sha']
            assert identity['current']['code_sha256'] != old['code_sha']
            assert initial[REQUIRED_FILES[0]].encode() == old['code']
            assert initial[REQUIRED_FILES[2]].encode() == old['review']
            assert '+repair=True' in ''.join(text for name, text in initial.items() if name.startswith('repair-changes/'))
            receipts = json.loads(initial['historical_source_probe_receipts.json'])
            assert receipts['current_source_evidence'] is False and len(receipts['receipts']) == 1
            assert receipts['receipts'][0]['historical_source_sha256'] == old['code_sha']
        result = original(self, role, prompt, *args, **kwargs)
        folder = Path(result.workspace)
        if role == 'developer' and 'review.json' in initial:
            candidate = folder / 'candidate.py'
            candidate.write_text('revision=1\nrepair=True\n', encoding='utf-8')
            next(a for a in result.artifacts if Path(a['path']).name == 'candidate.py')['sha256'] = sha256(candidate)
        if implementation:
            reviews.append(result)
            if len(reviews) == 1:
                assert kwargs.get('review_history_contract') is None
                old['code'] = initial['candidate.py'].encode()
                old['code_sha'] = digest(initial['candidate.py'])
                review = write_json(folder / 'review.json', {'blockers': [{'detail': 'Fixture concrete repair'}], 'recommendations': []})
                result.artifacts[0]['sha256'] = sha256(review)
                old['review'] = review.read_bytes()
                observed = {'status': 'completed', 'job_status': 'completed', 'exit_code': 0,
                    'source_sha256': old['code_sha'], 'scalars': {'fixture': 1.0}}
                receipt = write_json(folder / 'mock-completed-probe.json', observed)
                row = {**observed, 'accepted': True, 'evidence_path': str(receipt), 'evidence_sha256': sha256(receipt)}
                result.audit['effective_model_bindings'] = [{'source_probes': [row]}, {'source_probes': [row]}]
            elif retain_new_blocker:
                review = write_json(folder / 'review.json', {'blockers': [{'detail': 'New legitimate fixture defect'}], 'recommendations': []})
                result.artifacts[0]['sha256'] = sha256(review)
        return result
    monkeypatch.setattr(campaign.DeepAgentsWorker, 'run', worker)
    result = campaign.run_campaign(root, config, 'fixture-implementation-history')
    assert result['status'] == 'not_qualified'
    assert len(reviews) == 2
    assert roles.count('developer') == 2 and roles.count('code_reviewer') == 3
    review_budgets = [value for role, value in budgets if role == 'code_reviewer']
    developer_budgets = [value for role, value in budgets if role == 'developer']
    assert len(review_budgets) == 3 and review_budgets[0] == review_budgets[1] == review_budgets[2]
    assert len(developer_budgets) == 2 and developer_budgets[0] == developer_budgets[1]
    feedback = read_json(root / 'runs/fixture-implementation-history/round-001-feedback.json')
    assert ('development' in feedback) is (not retain_new_blocker)
    if retain_new_blocker:
        assert feedback['code_review']['blockers'][0]['detail'] == 'New legitimate fixture defect'


@pytest.mark.parametrize('name', [IDENTITY_FILE, REQUIRED_FILES[0], 'historical-probes/receipt-000.json', 'repair-changes/part-0000.diff'])
def test_worker_rejects_unbound_implementation_history_before_provider(tmp_path, name):
    model = Provider(tmp_path / 'requests.jsonl', request_limit=None, max_retries=0)
    with pytest.raises(ProviderError, match='controller binding'):
        DeepAgentsWorker(model, 'json_action', explicit_submission=True).run('code_reviewer', 'Review.',
            tmp_path / 'workers', initial_files={name: '{}'}, required_artifacts=['review.json'])
    assert model.request_count == 0


@pytest.mark.parametrize('change', [{'candidate_id': 'other'}, {'parent_id': 'other'}, {'repair_index': 2}, {'repair_index': True}])
def test_repair_identity_cannot_cross_candidates_or_skip_revision(tmp_path, change):
    _, _, snapshot, initial, _ = make_inputs(tmp_path)
    current = {'candidate_id': 'round-001', 'parent_id': 'seed', 'repair_index': 1,
        'code_sha256': digest(initial['candidate.py']), **change}
    with pytest.raises(ProviderError):
        attach_implementation_review_history(initial, snapshot, contract='Frozen contract.', current_identity=current)
