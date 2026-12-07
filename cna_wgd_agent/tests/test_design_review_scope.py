"""Offline fresh-design binding and reviewer correction regressions; no science runs."""
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import pytest

from bioalgo.candidate_submission import make_review_submission
from bioalgo.design_review import (DesignReviewContext, design_review_packet, validate_design_review,
                                   validate_design_review_result)
from bioalgo.provider import ProviderError
from bioalgo.workers import DeepAgentsWorker
from test_analysis_submission import provider_for, text_response, tool_response, bound_tools

FILES = {'experiment.json': '{\n "specification": {"uncertainty": {}, "a/b": {"~key": [1, 2]}}\n}\n',
         'task_contract.md': 'Use only observed inputs.\nDefine units and abstention.\n',
         'literature-review.json': '{"id":"OPTIONAL_REFERENCE_ACTUALLY_READ"}'}


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def finding(files=FILES):
    return {'id': 'missing_abstention', 'kind': 'missing_scientific_definition',
        'claim': 'The abstention rule is not defined.',
        'reason': 'An empty uncertainty object cannot identify which outputs remain callable.',
        'limits': 'A static design observation; no implementation or performance has been tested.',
        'citations': [{'path': 'experiment.json', 'sha256': digest(files['experiment.json']),
                       'json_pointer': '/specification/uncertainty'}]}


def review(files=FILES):
    return {'blockers': [finding(files)], 'recommendations': []}


def run_fresh(provider, backend, folder, files=FILES):
    packet, contract = design_review_packet(files)
    return DeepAgentsWorker(provider, backend, explicit_submission=True).run(
        'code_reviewer', 'Inspect the supplied complete design.' + packet, folder,
        required_artifacts=['review.json'], initial_files=files,
        review_scope='fresh_design', review_input_contract=contract)


def test_packet_preserves_raw_whitespace_and_current_file_hashes():
    packet, contract = design_review_packet(FILES)
    body = json.loads(packet.split('\n', 2)[2].rsplit('\n', 1)[0])
    supplied = {row['path']: row.get('content', row.get('line_numbered_content')) for row in body['files']}
    assert supplied['experiment.json'] == FILES['experiment.json']
    assert ''.join(line.split('\t', 1)[1] for line in supplied['task_contract.md'].splitlines(keepends=True)) == FILES['task_contract.md']
    assert contract['packet_sha256'] == digest(packet)
    assert all(row['sha256'] == digest(FILES[row['path']]) for row in contract['files'])
    assert 'literature-review.json' not in packet


@pytest.mark.parametrize('pointer', ['', '/specification/uncertainty', '/specification/a~1b/~0key/0'])
def test_citation_root_empty_object_and_escaped_pointer_are_valid(pointer):
    document = review()
    document['blockers'][0]['citations'][0]['json_pointer'] = pointer
    assert validate_design_review(document, FILES) is document


@pytest.mark.parametrize('change', ['missing_pointer', 'bad_escape', 'bad_array_index', 'wrong_sha',
    'wrong_file', 'line_zero', 'line_past_end', 'line_boolean', 'mixed_locator',
    'empty_citations', 'missing_limits', 'extra_identity', 'wrong_kind', 'self_delivery'])
def test_invalid_citations_and_finding_contract_do_not_write_artifact(tmp_path, change):
    packet, contract = design_review_packet(FILES)
    context = DesignReviewContext(FILES, contract, packet)
    context.deliveries.append({'fixture': 'unit validator only'})
    doc = review()
    item, citation = doc['blockers'][0], doc['blockers'][0]['citations'][0]
    if change == 'missing_pointer': citation['json_pointer'] = '/missing'
    elif change == 'bad_escape': citation['json_pointer'] = '/specification/a~2b'
    elif change == 'bad_array_index': citation['json_pointer'] = '/specification/a~1b/~0key/01'
    elif change == 'wrong_sha': citation['sha256'] = '0' * 64
    elif change == 'wrong_file': citation['path'] = 'previous_design.json'
    elif change.startswith('line_'):
        citation.pop('json_pointer')
        citation.update(path='task_contract.md', sha256=digest(FILES['task_contract.md']),
                        line_start=1, line_end=2)
        if change == 'line_zero': citation['line_start'] = 0
        elif change == 'line_past_end': citation['line_end'] = 3
        else: citation['line_start'] = True
    elif change == 'mixed_locator': citation.update(line_start=1, line_end=1)
    elif change == 'empty_citations': item['citations'] = []
    elif change == 'missing_limits': item.pop('limits')
    elif change == 'extra_identity': item['candidate_identity'] = 'invented'
    elif change == 'wrong_kind': item['kind'] = 'missing_controller_identity'
    else: doc['delivered_complete'] = True
    submitted, audit = [], [{}]
    tool = make_review_submission(tmp_path, submitted, audit=audit, design_context=context)
    result = json.loads(tool.invoke({'document': doc}))
    assert result['accepted'] is False
    assert not submitted and not (tmp_path/'review.json').exists()


def test_line_citation_accepts_exact_contract_span():
    doc = review()
    doc['blockers'][0]['citations'] = [{'path': 'task_contract.md', 'sha256': digest(FILES['task_contract.md']),
                                      'line_start': 1, 'line_end': 2}]
    assert validate_design_review(doc, FILES) == doc


def test_even_empty_review_requires_controller_delivery(tmp_path):
    packet, contract = design_review_packet(FILES)
    context = DesignReviewContext(FILES, contract, packet)
    tool = make_review_submission(tmp_path, [], audit=[{}], design_context=context)
    with pytest.raises(ProviderError) as caught:
        tool.invoke({'document': {'blockers': [], 'recommendations': []}})
    assert caught.value.category == 'review_incomplete'
    assert not (tmp_path/'review.json').exists()


@pytest.mark.parametrize('backend', ['native', 'json_action'])
@pytest.mark.parametrize('first_output', ['prose', 'malformed_read'])
def test_fresh_review_can_read_after_format_error_and_correct_findings_in_same_budget(
        tmp_path, monkeypatch, backend, first_output):
    provider = provider_for(tmp_path, monkeypatch)
    packet, contract = design_review_packet(FILES)
    calls = []
    expected = review()
    def transport(payload):
        calls.append(deepcopy(payload))
        assert packet in payload['input'][0]['content']
        assert {'read_json', 'submit_review'} <= bound_tools(payload, backend)
        assert not bound_tools(payload, backend) & {'execute', 'task', 'write_file', 'edit_file', 'probe_source'}
        assert 'algorithm source for concrete correctness' not in payload['instructions']
        assert 'design_contradiction' in json.dumps(payload)
        assert not list(tmp_path.rglob('review.json'))
        if len(calls) == 1:
            return text_response('I will inspect files.' if first_output == 'prose' else
                                 '{"tool":"read_json","arguments":{"path":"experiment.json"')
        if len(calls) == 2:
            assert 'Continue reading required frozen evidence' in payload['input'][-1]['content']
            return tool_response(backend, 'read_json', {'path': 'literature-review.json', 'pointer': '/id'}, 'read')
        if len(calls) == 3:
            assert 'OPTIONAL_REFERENCE_ACTUALLY_READ' in json.dumps(payload['input'])
            bad = deepcopy(expected)
            bad['blockers'][0]['citations'][0]['sha256'] = '0' * 64
            return tool_response(backend, 'submit_review', {'document': bad}, 'bad')
        assert len(calls) == 4
        assert 'SHA256 does not match' in json.dumps(payload['input'])
        assert 'source_violation claims' not in payload['instructions']
        return tool_response(backend, 'submit_review', {'document': expected}, 'submit')
    monkeypatch.setattr(provider, '_transport', transport)
    with provider.role_budget('code_reviewer', max_requests=24, timeout_seconds=600):
        result = run_fresh(provider, backend, tmp_path/'workers')
    assert provider.request_count == 4 and len(list((tmp_path/'workers').glob('session_*'))) == 1
    assert json.loads(Path(result.workspace, 'review.json').read_text()) == expected
    summary = result.audit['design_review']
    assert summary['input_contract'] == contract and len(summary['deliveries']) == 4
    assert all(row['status'] == 'delivered_complete' and row['understanding_verified'] is False
               for row in summary['deliveries'])
    entries = result.audit['effective_model_bindings']
    assert [v['accepted'] for e in entries for v in e.get('review_submission_validation', [])] == [False, True]
    assert [v['accepted'] for e in entries for v in e.get('reader_response_diagnostics', [])] == [
        False, 'read_tools', 'submission', 'submission']
    assert len({row['role_budget']['id'] for row in provider.records if row['event'] == 'request_start'}) == 1
    validate_design_review_result(asdict(result), contract, FILES)
    missing = asdict(result)
    missing['audit']['design_review']['deliveries'] = []
    with pytest.raises(ProviderError, match='complete current design delivery'):
        validate_design_review_result(missing, contract, FILES)


@pytest.mark.parametrize('backend', ['native', 'json_action'])
def test_source_probe_reviewer_reads_after_format_error_without_waiving_schema(tmp_path, monkeypatch, backend):
    provider = provider_for(tmp_path, monkeypatch)
    source = 'def infer(value):\n    return value + 1\n'
    row = {'id': 'S1', 'kind': 'source_violation', 'claim': 'Fixture source claim.',
        'source': {'name': 'parent.py', 'sha256': digest(source), 'start': 1, 'end': 2},
        'reason': 'The supplied source adds one.', 'limits': 'No performance or execution evidence.'}
    calls = []
    def transport(payload):
        calls.append(payload)
        assert {'read_file', 'probe_source', 'submit_review'} <= bound_tools(payload, backend)
        assert 'behavioral_counterexample' in json.dumps(payload)
        if len(calls) == 1: return text_response('I will read the parent source.')
        if len(calls) == 2:
            return tool_response(backend, 'read_file', {'file_path': '/parent.py'}, 'read')
        item = deepcopy(row)
        if len(calls) == 3: item['source']['sha256'] = '0' * 64
        else:
            assert len(calls) == 4 and 'SHA differs' in json.dumps(payload['input'])
        return tool_response(backend, 'submit_review', {'document': {'blockers': [item], 'recommendations': []}}, str(len(calls)))
    monkeypatch.setattr(provider, '_transport', transport)
    with provider.role_budget('code_reviewer', max_requests=24, timeout_seconds=600):
        result = DeepAgentsWorker(provider, backend, explicit_submission=True).run(
            'code_reviewer', 'Review the parent source.', tmp_path/'workers', required_artifacts=['review.json'],
            initial_files={'parent.py': source}, synthetic_probe_image='sha256:'+'a'*64)
    assert provider.request_count == 4 and 'design_review' not in result.audit
    assert json.loads(Path(result.workspace, 'review.json').read_text())['blockers'] == [row]
    assert [v['accepted'] for e in result.audit['effective_model_bindings']
            for v in e.get('review_submission_validation', [])] == [False, True]


@pytest.mark.parametrize('backend', ['native', 'json_action'])
@pytest.mark.parametrize('scope', ['fresh', 'legacy', 'probe'])
def test_reviewer_final_reserve_remains_two_or_three_and_never_executes_read(tmp_path, monkeypatch, backend, scope):
    provider = provider_for(tmp_path, monkeypatch)
    calls = []
    reserve = 3 if scope == 'probe' else 2
    def transport(payload):
        calls.append(payload)
        if len(calls) <= 2:
            assert 'read_file' in bound_tools(payload, backend)
            return text_response('Unsubmitted draft.')
        assert bound_tools(payload, backend) == {'submit_review'}
        if len(calls) == 3:
            return tool_response(backend, 'read_file', {'file_path': '/task_contract.md'}, 'forbidden')
        assert 'Tool result for read_file' not in json.dumps(payload['input'])
        return tool_response(backend, 'submit_review', {'document': {'blockers': [], 'recommendations': []}}, 'submit')
    monkeypatch.setattr(provider, '_transport', transport)
    with provider.role_budget('code_reviewer', max_requests=reserve+2, timeout_seconds=600):
        if scope == 'fresh':
            result = run_fresh(provider, backend, tmp_path/'workers')
        else:
            result = DeepAgentsWorker(provider, backend, explicit_submission=True).run(
                'code_reviewer', 'Review the files.', tmp_path/'workers', required_artifacts=['review.json'],
                initial_files={'parent.py': 'value = 1\n'},
                **({'synthetic_probe_image':'sha256:'+'a'*64} if scope == 'probe' else {}))
    entries = result.audit['effective_model_bindings']
    assert [v['forced_submission'] for e in entries for v in e.get('submission_reserve', [])] == [False, False, True, True]
    assert not any(e['tool_results'] for e in entries)
    assert provider.request_count == 4


@pytest.mark.parametrize('backend', ['native', 'json_action'])
def test_unknown_completion_has_no_delivery_receipt_or_review(tmp_path, monkeypatch, backend):
    provider = provider_for(tmp_path, monkeypatch)
    def fail(_):
        raise ProviderError('unknown_completion', 'Fixture unknown', diagnostic={'phase': 'transport'})
    monkeypatch.setattr(provider, '_transport', fail)
    with provider.role_budget('code_reviewer', max_requests=24, timeout_seconds=600):
        with pytest.raises(ProviderError) as caught:
            run_fresh(provider, backend, tmp_path/'workers')
    assert caught.value.category == 'unknown_completion' and provider.request_count == 1
    audit, = (tmp_path/'workers').rglob('tool_audit.json')
    assert all(not entry.get('design_input_delivery') for entry in json.loads(audit.read_text()))
    assert not list(tmp_path.rglob('review.json'))


@pytest.mark.parametrize('backend', ['native', 'json_action'])
def test_context_packet_loss_fails_before_provider_and_is_operational(tmp_path, monkeypatch, backend):
    from bioalgo.copykat_campaign import OPERATIONAL_PROVIDER_FAILURES
    import bioalgo.worker_context as worker_context
    provider = provider_for(tmp_path, monkeypatch)
    original = worker_context.bound_worker_inputs
    def omit_packet(*args, **kwargs):
        _, observation = original(*args, **kwargs)
        return [{'role': 'user', 'content': 'reference-only wrapper'}], observation
    monkeypatch.setattr(worker_context, 'bound_worker_inputs', omit_packet)
    monkeypatch.setattr(provider, '_transport', lambda _: pytest.fail('No request may be sent without the packet'))
    with provider.role_budget('code_reviewer', max_requests=24, timeout_seconds=600):
        with pytest.raises(ProviderError) as caught:
            run_fresh(provider, backend, tmp_path/'workers')
    assert caught.value.category == 'review_incomplete'
    assert caught.value.category in OPERATIONAL_PROVIDER_FAILURES and provider.request_count == 0
    audit, = (tmp_path/'workers').rglob('tool_audit.json')
    assert all(not entry.get('design_input_delivery') for entry in json.loads(audit.read_text()))
    assert not list(tmp_path.rglob('review.json'))


def test_oversized_design_fails_existing_context_bound_without_truncation(tmp_path, monkeypatch):
    provider = provider_for(tmp_path, monkeypatch)
    files = dict(FILES, **{'experiment.json': json.dumps({'body': 'x'*40001})})
    with pytest.raises(ProviderError) as caught:
        run_fresh(provider, 'json_action', tmp_path/'workers', files)
    assert caught.value.category == 'context_budget' and provider.request_count == 0
    assert not list(tmp_path.rglob('review.json'))


@pytest.mark.parametrize('backend', ['native', 'json_action'])
def test_repeated_fresh_prose_cannot_exceed_original_24_requests(tmp_path, monkeypatch, backend):
    provider = provider_for(tmp_path, monkeypatch)
    calls = []
    def transport(payload):
        calls.append(payload)
        assert len(calls) <= 24
        expected = {'submit_review'} if len(calls) >= 23 else None
        if expected is not None: assert bound_tools(payload, backend) == expected
        else: assert 'read_file' in bound_tools(payload, backend)
        return text_response('Still a draft.')
    monkeypatch.setattr(provider, '_transport', transport)
    with provider.role_budget('code_reviewer', max_requests=24, timeout_seconds=600):
        with pytest.raises(ProviderError) as caught:
            run_fresh(provider, backend, tmp_path/'workers')
    assert caught.value.category == 'role_request_limit'
    assert provider.request_count == len(calls) == 24
    assert len(list((tmp_path/'workers').glob('session_*'))) == 1
    assert not list(tmp_path.rglob('review.json'))


def test_native_mixed_submission_and_read_are_not_executed(tmp_path, monkeypatch):
    provider = provider_for(tmp_path, monkeypatch)
    calls = []
    def transport(payload):
        calls.append(payload)
        if len(calls) == 1:
            response = tool_response('native', 'submit_review', {'document': review()}, 'submit-ignored')
            response['output'] += tool_response('native', 'read_json',
                {'path':'literature-review.json','pointer':'/id'}, 'read-ignored')['output']
            return response
        assert len(calls) == 2 and not list(tmp_path.rglob('review.json'))
        assert 'submit_review must be called alone' in payload['input'][-1]['content']
        return tool_response('native', 'submit_review', {'document': review()}, 'submit')
    monkeypatch.setattr(provider, '_transport', transport)
    with provider.role_budget('code_reviewer', max_requests=24, timeout_seconds=600):
        result = run_fresh(provider, 'native', tmp_path/'workers')
    assert provider.request_count == 2
    assert all(not e['tool_results'] for e in result.audit['effective_model_bindings'])


@pytest.mark.parametrize('scope', [None, 'parent_source', 'fresh_design'])
def test_scope_contract_cannot_be_partially_or_incorrectly_bound(tmp_path, monkeypatch, scope):
    provider = provider_for(tmp_path, monkeypatch)
    packet, contract = design_review_packet(FILES)
    with pytest.raises((ValueError, ProviderError)):
        DeepAgentsWorker(provider, 'native', explicit_submission=True).run(
            'code_reviewer', 'Packet intentionally missing', tmp_path/'workers',
            required_artifacts=['review.json'], initial_files=FILES,
            review_scope=scope, review_input_contract=contract)
    assert provider.request_count == 0
