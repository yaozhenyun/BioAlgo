"""Offline forced-reader diagnostics; exact C4 bytes and mocked provider only."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import socket

import pytest

from bioalgo.provider import ProviderError
from bioalgo.submission_diagnostics import json_action_diagnostic
from bioalgo.workers import DeepAgentsWorker
from test_analysis_submission import bound_tools, provider_for, text_response, tool_response
from test_experiment_manager import proposal
from test_idea_revision_submission import design
from test_literature_submission_transport import literature_document
from test_manager_read_correction import run_manager
from test_planning_evidence import evidence, arguments


ROLES = ('experiment_manager', 'code_reviewer', 'performance_analyst',
         'visualization_agent', 'literature_researcher', 'idea_generator')
C4_HASHES = (
    'f5cde31d7be688fce876b9e5ed24e4bb8fe2a0f3ff410035ac023f46eefc64ef',
    'f7891dbe4d393fb9d74b000a25ad03d358d4dc9d2102e0f3363e81f58c6a9135',
    '04d763c445619b3cf7fa3ea3b0eed013bf14443f43a1f6c8ff796314625553e6',
)
DIAGNOSTIC_MARKER = 'Sanitized response diagnostic: '


@pytest.fixture(autouse=True)
def forbid_network(monkeypatch):
    def prohibited(*args, **kwargs):
        pytest.fail('No network is allowed in these offline transport tests')
    monkeypatch.setattr(socket.socket, 'connect', prohibited)
    monkeypatch.setattr(socket, 'create_connection', prohibited)


def c4_text(digest):
    data = (Path(__file__).parent/'fixtures/c4-manager-rejections'/f'{digest}.txt').read_bytes()
    assert hashlib.sha256(data).hexdigest() == digest
    return data.decode('utf-8')


def correction_diagnostic(payload):
    text = payload['input'][-1]['content']
    assert text.count(DIAGNOSTIC_MARKER) == 1
    value, _ = json.JSONDecoder().raw_decode(text.split(DIAGNOSTIC_MARKER, 1)[1])
    assert len(json.dumps(value)) < 4096
    return value


def assert_root_open(structure, length):
    assert structure['scan_status'] == 'complete'
    assert structure['scanned_characters'] == length
    assert structure['open_container_count'] == 1
    assert structure['open_containers'] == [{'opening': '{', 'position': 0, 'expected_closing': '}'}]
    assert structure['in_string'] is False


@pytest.mark.parametrize('digest', C4_HASHES)
def test_exact_c4_submissions_are_strictly_rejected_with_outer_brace_location(digest):
    raw = c4_text(digest)
    with pytest.raises(json.JSONDecodeError):
        json.loads(raw)
    diagnostic = json_action_diagnostic(raw, 'submit_experiment', set())
    assert diagnostic['parse_outcome'] == 'json_decode_error'
    assert diagnostic['decoder_error']['position'] == len(raw)
    assert_root_open(diagnostic['json_structure'], len(raw))
    # A structural hint is not an accepted action or an amended model draft.
    assert set(diagnostic) <= {'text_characters', 'text_sha256', 'starts_with_markdown_fence',
        'ends_with_markdown_fence', 'parse_outcome', 'decoder_error', 'json_structure'}


@pytest.mark.parametrize('value', [
    'quoted " } ] { [ text',
    'backslash before quote \\" and trailing slash \\',
    {'deep': [{'literal': '{[}]} " \\ \\"'}]},
    '\u6587\u732e and newline\n followed by brackets {[}]',
])
def test_strings_escapes_and_nested_arrays_do_not_add_false_open_containers(value):
    raw = json.dumps({'private_key': value}, ensure_ascii=False)[:-1]
    diagnostic = json_action_diagnostic(raw, 'submit_analysis', {'content'})
    assert_root_open(diagnostic['json_structure'], len(raw))
    assert 'private_key' not in json.dumps(diagnostic)


@pytest.mark.parametrize('raw', ['{"private_key":[1,]}', '{"private_key":"]}"} trailing',
                               '{"private_key":"\\q"}'])
def test_balanced_delimiters_do_not_claim_validity_or_a_missing_closer(raw):
    diagnostic = json_action_diagnostic(raw, 'submit_analysis', {'content'})
    assert diagnostic['parse_outcome'] == 'json_decode_error'
    assert diagnostic['json_structure']['open_container_count'] == 0
    assert diagnostic['json_structure']['open_containers'] == []
    assert 'private_key' not in json.dumps(diagnostic)


def test_unterminated_escaped_string_reports_state_not_a_repair():
    raw = '{"private_key":"literal } ] \\'
    diagnostic = json_action_diagnostic(raw, 'submit_analysis', {'content'})
    structure = diagnostic['json_structure']
    assert structure['in_string'] is True and structure['escape_pending'] is True
    assert structure['string_open_position'] == raw.index('"literal')
    assert structure['open_container_count'] == 1
    assert 'literal' not in json.dumps(diagnostic) and 'private_key' not in json.dumps(diagnostic)


def test_mismatched_closer_has_only_delimiter_types_and_positions():
    raw = '{"private_key":[1}}'
    structure = json_action_diagnostic(raw, 'submit_analysis', {'content'})['json_structure']
    assert structure['scan_status'] == 'mismatched_closer'
    assert structure['mismatched_closer'] == {
        'position': raw.index('}'), 'found': '}', 'expected': ']'}
    assert 'private_key' not in json.dumps(structure)


@pytest.mark.parametrize('raw, status, maximum', [
    ('{"x":"' + 'x'*300000, 'character_limit', 256000),
    ('['*200 + '0', 'depth_limit', 128),
])
def test_structure_scan_and_payload_are_bounded(raw, status, maximum):
    structure = json_action_diagnostic(raw, 'submit_analysis', {'content'})['json_structure']
    assert structure['scan_status'] == status
    assert structure['scanned_characters'] <= maximum
    assert len(structure['open_containers']) <= 8
    assert len(json.dumps(structure)) < 2048


def role_contract(role):
    if role == 'experiment_manager':
        return ('submit_experiment', 'experiment.json', proposal(),
                {'archive.json': json.dumps([{'id':'base', 'correctness':'passed'}])})
    if role == 'code_reviewer':
        return ('submit_review', 'review.json', {'document': {
            'blockers':[], 'recommendations':[], 'unverified_opinions':[]}},
            {'candidate.py':'# immutable source\n', 'design.md':'Frozen fixture.'})
    if role == 'performance_analyst':
        return ('submit_analysis', 'analysis.md', {'content':'Fixture only; no measured performance claim.'},
                {'candidate.py':'# immutable source\n', 'feedback.json':'{}'})
    if role == 'visualization_agent':
        return ('submit_visualization', 'visualization.md', {'content':'Fixture only; no qualification claim.'},
                {'report_context.json':'{}'})
    if role == 'literature_researcher':
        return ('submit_literature', 'literature-review.json', {'document':literature_document()},
                {'sources/index.json':'{"source":"frozen fixture"}'})
    return ('submit_ideas', 'design-proposal.json', {'document':design()},
            {'sources/index.json':'{"source":"frozen fixture"}'})


def run_role(provider, folder, role):
    _, artifact, _, initial = role_contract(role)
    return DeepAgentsWorker(provider, 'json_action', explicit_submission=True).run(
        role, 'Submit the complete frozen fixture without new research or execution.', folder,
        required_artifacts=[artifact], initial_files=initial)


@pytest.mark.parametrize('role', ROLES)
def test_forced_reader_next_payload_contains_structure_once_then_model_submits(tmp_path, monkeypatch, role):
    provider = provider_for(tmp_path, monkeypatch)
    submit, artifact, args, initial = role_contract(role)
    raw = json.dumps({'tool':submit, 'arguments':args}, ensure_ascii=False)[:-1]
    calls = []
    def transport(payload):
        calls.append(deepcopy(payload))
        assert bound_tools(payload, 'json_action') == {submit}
        assert 'SUBMISSION RESERVE:' in payload['instructions']
        assert not list((tmp_path/'workers').rglob(artifact))
        if len(calls) == 1:
            return text_response(raw)
        assert len(calls) == 2
        diagnostic = correction_diagnostic(payload)
        assert diagnostic['decoder_error']['position'] == len(raw)
        assert_root_open(diagnostic['json_structure'], len(raw))
        assert 'controller does not repair JSON' in payload['input'][-1]['content']
        return tool_response('json_action', submit, args)
    monkeypatch.setattr(provider, '_transport', transport)
    with provider.role_budget(role, max_requests=2, timeout_seconds=120):
        result = run_role(provider, tmp_path/'workers', role)
    assert provider.request_count == 2
    assert (Path(result.workspace)/artifact).is_file()
    assert len(list((tmp_path/'workers').glob('session_*'))) == 1
    entries = result.audit['effective_model_bindings']
    records = [v for row in entries for v in row.get('reader_response_diagnostics', [])]
    assert [v['accepted'] for v in records] == [False, 'submission']
    rejected = records[0]['rejected_response']
    assert rejected['accepted_artifact'] is False
    assert (Path(result.workspace)/rejected['path']).read_text() == raw
    for name, content in initial.items():
        assert (Path(result.workspace)/name).read_text() == content


@pytest.mark.parametrize('role', ROLES)
def test_final_malformed_response_never_gets_an_extra_request_or_auto_repair(tmp_path, monkeypatch, role):
    provider = provider_for(tmp_path, monkeypatch)
    submit, artifact, args, _ = role_contract(role)
    raw = json.dumps({'tool':submit, 'arguments':args})[:-1]
    calls = []
    def transport(payload):
        calls.append(payload)
        assert len(calls) == 1 and bound_tools(payload, 'json_action') == {submit}
        return text_response(raw)
    monkeypatch.setattr(provider, '_transport', transport)
    with provider.role_budget(role, max_requests=1, timeout_seconds=120):
        with pytest.raises(ProviderError) as error:
            run_role(provider, tmp_path/'workers', role)
    assert error.value.category == 'role_request_limit'
    assert provider.request_count == 1
    assert not list((tmp_path/'workers').rglob(artifact))


@pytest.mark.parametrize('role', ROLES)
def test_format_feedback_does_not_reenable_reads_inside_reserve(tmp_path, monkeypatch, role):
    provider = provider_for(tmp_path, monkeypatch)
    submit, artifact, args, initial = role_contract(role)
    raw = json.dumps({'tool':submit, 'arguments':args})[:-1]
    calls = []
    def transport(payload):
        calls.append(payload)
        assert bound_tools(payload, 'json_action') == {submit}
        if len(calls) == 1:
            return text_response(raw)
        assert len(calls) == 2
        assert correction_diagnostic(payload)['parse_outcome'] == 'json_decode_error'
        return tool_response('json_action', 'read_file', {'file_path':'/'+next(iter(initial))})
    monkeypatch.setattr(provider, '_transport', transport)
    with provider.role_budget(role, max_requests=2, timeout_seconds=120):
        with pytest.raises(ProviderError) as error:
            run_role(provider, tmp_path/'workers', role)
    assert error.value.category == 'role_request_limit'
    assert provider.request_count == 2 and not list((tmp_path/'workers').rglob(artifact))
    entries = json.loads(next((tmp_path/'workers').rglob('tool_audit.json')).read_text())
    assert not any(row.get('tool_results') for row in entries)


def test_exact_three_c4_rejections_use_existing_last_three_requests_without_acceptance(tmp_path, monkeypatch):
    provider = provider_for(tmp_path, monkeypatch)
    calls = []
    def transport(payload):
        calls.append(deepcopy(payload))
        if len(calls) == 1:
            return tool_response('json_action', 'read_json', {'path':'archive.json'})
        assert bound_tools(payload, 'json_action') == {'submit_experiment'}
        if len(calls) > 2:
            previous = c4_text(C4_HASHES[len(calls)-3])
            assert_root_open(correction_diagnostic(payload)['json_structure'], len(previous))
        assert len(calls) <= 4
        return text_response(c4_text(C4_HASHES[len(calls)-2]))
    monkeypatch.setattr(provider, '_transport', transport)
    with provider.role_budget('experiment_manager', max_requests=4, timeout_seconds=120):
        with pytest.raises(ProviderError) as error:
            run_role(provider, tmp_path/'workers', 'experiment_manager')
    assert error.value.category == 'role_request_limit' and provider.request_count == 4
    entries = json.loads(next((tmp_path/'workers').rglob('tool_audit.json')).read_text())
    assert not any(row.get('experiment_submission_validation') for row in entries)
    assert not list((tmp_path/'workers').rglob('experiment.json'))
    records = [v for row in entries for v in row.get('reader_response_diagnostics', [])]
    assert [v['text_sha256'] for v in records[-3:]] == list(C4_HASHES)


def test_forced_syntax_error_and_reference_rejection_remain_distinct(tmp_path, monkeypatch, evidence):
    provider = provider_for(tmp_path, monkeypatch)
    expected = arguments(evidence[2])
    wrong = deepcopy(expected)
    wrong['evidence_refs'][0]['code_sha256'] = '0'*64
    malformed = json.dumps({'tool':'submit_experiment', 'arguments':wrong})[:-1]
    calls = []
    def transport(payload):
        calls.append(deepcopy(payload))
        assert not list((tmp_path/'workers').rglob('experiment.json'))
        if len(calls) == 1:
            return tool_response('json_action', 'read_json', {'path':'archive.json'})
        assert bound_tools(payload, 'json_action') == {'submit_experiment'}
        if len(calls) == 2:
            return text_response(malformed)
        if len(calls) == 3:
            diagnostic = correction_diagnostic(payload)
            assert diagnostic['parse_outcome'] == 'json_decode_error'
            assert 'proposal_contract' not in payload['input'][-1]['content']
            return tool_response('json_action', 'submit_experiment', wrong)
        assert len(calls) == 4
        feedback = payload['input'][-1]['content']
        assert 'proposal_contract' in feedback and 'json_structure' not in feedback
        return tool_response('json_action', 'submit_experiment', expected)
    monkeypatch.setattr(provider, '_transport', transport)
    with provider.role_budget('experiment_manager', max_requests=4, timeout_seconds=120):
        result = run_manager(provider, 'json_action', tmp_path/'workers', evidence)
    assert provider.request_count == 4
    entries = result.audit['effective_model_bindings']
    validations = [v for row in entries for v in row.get('experiment_submission_validation', [])]
    assert [v['accepted'] for v in validations] == [False, True]
    assert validations[0]['category'] == 'proposal_contract'
    starts = [v for v in provider.records if v['event'] == 'request_start']
    assert len({v['role_budget']['id'] for v in starts}) == 1
    assert all(v['role_budget']['max_requests'] == 4 for v in starts)
