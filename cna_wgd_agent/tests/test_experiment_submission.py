"""Strict manager submissions in the installed graph; fake transport only."""
import json
from pathlib import Path

import pytest

from bioalgo.experiment_manager import PROPOSAL_KEYS
from bioalgo.provider import ProviderError
from bioalgo.workers import DeepAgentsWorker
from test_analysis_submission import provider_for, tool_response, bound_tools, text_response
from test_experiment_manager import proposal


ARCHIVE = [{'id': 'base', 'correctness': 'passed'}]
TOOLS = {'ls', 'read_file', 'glob', 'grep', 'read_json', 'submit_experiment'}


@pytest.mark.parametrize('backend', ['native', 'json_action'])
def test_strict_manager_reads_actual_parent_index_and_source_before_proposal(tmp_path, monkeypatch, backend):
    provider = provider_for(tmp_path, monkeypatch)
    calls = []
    source = 'def actual_parent_mechanism():\n    return 1\n'
    initial = {'archive.json': json.dumps(ARCHIVE),
               'parent_sources.json': json.dumps({'base': {'path': 'parents/base.py', 'functions': ['actual_parent_mechanism']}}),
               'parents/base.py': source, 'proposal_review.json': '{"blockers":[]}',
               'previous_experiment.json': json.dumps(proposal()),
               'previous_proposal_failure.json': json.dumps({'status': 'rejected', 'measured': False})}
    def transport(payload):
        calls.append(payload)
        assert bound_tools(payload, backend) == TOOLS
        assert 'Do not assume CopyKAT steps' in payload['instructions']
        assert 'previous_proposal_failure.json' in payload['instructions']
        if len(calls) == 1:
            return tool_response(backend, 'read_json', {'path': '/parent_sources.json', 'pointer': '/base'}, 'index')
        if len(calls) == 2:
            assert 'actual_parent_mechanism' in json.dumps(payload['input'])
            return tool_response(backend, 'read_file', {'file_path': '/parents/base.py'}, 'source')
        assert 'def actual_parent_mechanism' in json.dumps(payload['input'])
        return tool_response(backend, 'submit_experiment', proposal(), 'submit')
    monkeypatch.setattr(provider, '_transport', transport)
    with provider.role_budget('experiment_manager', max_requests=8, timeout_seconds=120):
        result = DeepAgentsWorker(provider, backend, explicit_submission=True).run(
            'experiment_manager', 'Inspect the actual parent, then submit.', tmp_path / 'workers',
            required_artifacts=['experiment.json'], initial_files=initial)
    for name, content in initial.items():
        assert (Path(result.workspace) / name).read_text() == content
    assert provider.request_count == 3


@pytest.mark.parametrize('strict,name', [(False, 'parents/base.py'), (False, 'parent_sources.json'),
    (False, 'proposal_review.json'), (False, 'previous_experiment.json'), (False, 'previous_proposal_failure.json'),
    (True, 'parents/nested/base.py'), (True, 'parents/base.txt'), (True, 'parents/base space.py'),
    (True, 'parents/' + 'a' * 81 + '.py'), (True, 'parent.py')])
def test_manager_new_reference_allowlist_is_strict_and_legacy_unchanged(tmp_path, monkeypatch, strict, name):
    provider = provider_for(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match='read-only archive'):
        DeepAgentsWorker(provider, 'native', explicit_submission=strict).run(
            'experiment_manager', 'Inspect and submit.', tmp_path / 'workers',
            required_artifacts=['experiment.json'], initial_files={'archive.json': json.dumps(ARCHIVE), name: '{}'})
    assert provider.request_count == 0


def run_manager(provider, backend, tmp_path):
    return DeepAgentsWorker(provider, backend, explicit_submission=True).run(
        'experiment_manager', 'Read the archive and submit one falsifiable experiment.',
        tmp_path / 'workers', required_artifacts=['experiment.json'],
        initial_files={'archive.json': json.dumps(ARCHIVE)})


def schema_from(payload, backend):
    tools = payload['tools'] if backend == 'native' else json.loads(payload['instructions'].split('Available tools:\n', 1)[1])
    return next(tool.get('function', tool)['parameters'] for tool in tools
                if tool.get('function', tool)['name'] == 'submit_experiment')


def output_from(payload, backend):
    if backend == 'native':
        return [item['output'] for item in payload['input'] if item.get('type') == 'function_call_output']
    return [item['content'].split(':\n', 1)[1] for item in payload['input']
            if item.get('role') == 'user' and item['content'].startswith('Tool result for ')]


def invalid_proposal(kind):
    document = proposal()
    if kind == 'missing':
        del document['failure_risk']
    elif kind == 'extra':
        document['threshold'] = 0.1
    elif kind == 'wrapped':
        document = {'content': json.dumps(document)}
    elif kind == 'unknown_action':
        document['action'] = 'replace_evaluator'
    elif kind == 'unknown_parent':
        document['parent_id'] = 'unrecorded-parent'
    elif kind == 'invalid_repair':
        document['action'] = 'repair'
    elif kind == 'invalid_type':
        document['hypothesis'] = ['PRIVATE_RATIONALE_MUST_NOT_APPEAR_IN_AUDIT']
    elif kind == 'oversized':
        document['change'] = 'PRIVATE_RATIONALE_MUST_NOT_APPEAR_IN_AUDIT ' * 200
    return document


@pytest.mark.parametrize('backend', ['native', 'json_action'])
@pytest.mark.parametrize('kind', ['missing', 'extra', 'wrapped', 'unknown_action', 'unknown_parent',
                                 'invalid_repair', 'invalid_type', 'oversized'])
def test_read_reject_and_correct_in_same_manager_session(tmp_path, monkeypatch, backend, kind):
    provider = provider_for(tmp_path, monkeypatch, request_limit=3)
    calls = []

    def transport(payload):
        calls.append(payload)
        assert bound_tools(payload, backend) == TOOLS
        schema = schema_from(payload, backend)
        assert set(schema['properties']) == set(schema['required']) == PROPOSAL_KEYS
        assert schema['additionalProperties'] is False
        assert set(schema['properties']['action']['enum']) == {'explore', 'refine', 'repair'}
        assert not list((tmp_path / 'workers').rglob('experiment.json'))
        if len(calls) == 1:
            return tool_response(backend, 'read_json', {'path': '/archive.json', 'pointer': '/0'}, 'read')
        if len(calls) == 2:
            assert json.loads(output_from(payload, backend)[-1])['ok'] is True
            return tool_response(backend, 'submit_experiment', invalid_proposal(kind), 'bad')
        feedback = json.loads(output_from(payload, backend)[-1])
        assert feedback['accepted'] is False
        assert 'Do not restart research' in feedback['next_action']
        if kind == 'missing':
            assert feedback['missing_fields'] == ['failure_risk']
        elif kind == 'extra':
            assert feedback['extra_fields'] == ['threshold']
        elif kind == 'wrapped':
            assert set(feedback['missing_fields']) == PROPOSAL_KEYS
            assert feedback['extra_fields'] == ['content']
        elif kind in {'unknown_parent', 'invalid_repair'}:
            assert feedback['category'] == 'proposal_contract'
        else:
            assert feedback['invalid_fields']
        assert 'PRIVATE_RATIONALE_MUST_NOT_APPEAR_IN_AUDIT' not in json.dumps(feedback)
        return tool_response(backend, 'submit_experiment', proposal(), 'good')

    monkeypatch.setattr(provider, '_transport', transport)
    result = run_manager(provider, backend, tmp_path)
    assert len(calls) == provider.request_count == result.audit['requests_used'] == 3
    assert len(list((tmp_path / 'workers').iterdir())) == 1
    workspace = Path(result.workspace)
    assert json.loads((workspace / 'experiment.json').read_text()) == proposal()
    assert json.loads((workspace / 'archive.json').read_text()) == ARCHIVE
    assert result.audit['completion_basis'] == 'validated_experiment_submission'
    audit = json.loads((workspace / 'tool_audit.json').read_text())
    assert audit[1]['experiment_submission_validation'][0]['accepted'] is False
    assert audit[2]['experiment_submission_validation'] == [{'accepted': True}]
    shape = audit[1]['experiment_submission_shapes'][0]
    assert shape['field_count'] == len(invalid_proposal(kind))
    assert set(shape['provided_fields']) == set(invalid_proposal(kind))
    assert len(shape['arguments_sha256']) == 64
    assert 'PRIVATE_RATIONALE_MUST_NOT_APPEAR_IN_AUDIT' not in json.dumps(audit)


@pytest.mark.parametrize('backend', ['native', 'json_action'])
@pytest.mark.parametrize('last_two_behavior', ['bad_then_fix', 'read_then_submit'])
def test_last_three_physical_requests_are_reserved_for_submit_and_fix(tmp_path, monkeypatch, backend, last_two_behavior):
    provider = provider_for(tmp_path, monkeypatch)
    calls = []

    def transport(payload):
        calls.append(payload)
        index = len(calls)
        if index <= 5:
            assert 'SUBMISSION RESERVE:' not in payload['instructions']
            assert payload.get('tool_choice') is None
            return tool_response(backend, 'read_json', {'path': '/archive.json', 'pointer': '/0'}, f'read{index}')
        assert 'SUBMISSION RESERVE:' in payload['instructions']
        if backend == 'native':
            assert payload['tool_choice'] == {'type': 'function', 'name': 'submit_experiment'}
        assert f'{9-index} model request(s) remain' in payload['instructions']
        if index in (6, 7):
            return tool_response(backend, 'submit_experiment', invalid_proposal('missing'), f'bad{index}') if last_two_behavior == 'bad_then_fix' else \
                tool_response(backend, 'read_json', {'path': '/archive.json', 'pointer': '/0'}, f'ignored_read{index}')
        assert index == 8
        return tool_response(backend, 'submit_experiment', proposal(), 'good')

    monkeypatch.setattr(provider, '_transport', transport)
    with provider.role_budget('experiment_manager', max_requests=8, timeout_seconds=120):
        result = run_manager(provider, backend, tmp_path)
    assert provider.request_count == len(calls) == 8
    assert len(list((tmp_path / 'workers').iterdir())) == 1
    assert json.loads((Path(result.workspace) / 'experiment.json').read_text()) == proposal()
    audits = result.audit['effective_model_bindings']
    reserves = [item for audit in audits for item in audit.get('submission_reserve', [])]
    assert [item['remaining_requests'] for item in reserves] == list(range(8, 0, -1))
    assert [item['forced_submission'] for item in reserves] == [False] * 5 + [True] * 3
    if last_two_behavior == 'read_then_submit':
        assert len(audits) == 6  # Both forbidden reads were corrected before any tool node ran them.


@pytest.mark.parametrize('backend', ['native', 'json_action'])
def test_invalid_final_submissions_do_not_refill_budget_or_register_an_experiment(tmp_path, monkeypatch, backend):
    provider = provider_for(tmp_path, monkeypatch)
    calls = []

    def transport(payload):
        calls.append(payload)
        if len(calls) <= 6:
            return tool_response(backend, 'read_json', {'path': '/archive.json', 'pointer': '/0'}, f'read{len(calls)}')
        return tool_response(backend, 'submit_experiment', invalid_proposal('unknown_parent'), f'bad{len(calls)}')

    monkeypatch.setattr(provider, '_transport', transport)
    with pytest.raises(ProviderError) as caught:
        with provider.role_budget('experiment_manager', max_requests=8, timeout_seconds=120):
            run_manager(provider, backend, tmp_path)
    assert caught.value.category == 'role_request_limit'
    assert provider.request_count == len(calls) == 8
    assert not list((tmp_path / 'workers').rglob('experiment.json'))
    assert len(list((tmp_path / 'workers').iterdir())) == 1
    audit = json.loads(next((tmp_path / 'workers').rglob('tool_audit.json')).read_text())
    assert sum(bool(item.get('experiment_submission_validation')) for item in audit) == 2


@pytest.mark.parametrize('backend', ['native', 'json_action'])
def test_final_prose_correction_names_six_arguments_not_content(tmp_path, monkeypatch, backend):
    provider = provider_for(tmp_path, monkeypatch, request_limit=2)
    calls = []

    def transport(payload):
        calls.append(payload)
        if len(calls) == 1:
            return text_response(json.dumps({'final': 'Proposed but not submitted'}) if backend == 'json_action' else 'Proposed but not submitted')
        content = json.dumps(payload['input'])
        assert 'six top-level' in content and 'Do not wrap them in content' in content
        if backend == 'native':
            assert payload['tool_choice'] == {'type': 'function', 'name': 'submit_experiment'}
        return tool_response(backend, 'submit_experiment', proposal(), 'good')

    monkeypatch.setattr(provider, '_transport', transport)
    result = run_manager(provider, backend, tmp_path)
    assert provider.request_count == result.audit['requests_used'] == 2


@pytest.mark.parametrize('backend', ['native', 'json_action'])
def test_required_exploration_rejects_refine_then_accepts_explore_in_same_session(tmp_path, monkeypatch, backend):
    provider = provider_for(tmp_path, monkeypatch, request_limit=2)
    calls = []

    def transport(payload):
        calls.append(payload)
        assert 'controller requires exploration' in payload['instructions']
        assert not list((tmp_path / 'workers').rglob('experiment.json'))
        if len(calls) == 1:
            return tool_response(backend, 'submit_experiment', proposal(action='refine'), 'refine')
        rejection = json.loads(output_from(payload, backend)[-1])
        assert rejection['accepted'] is False and rejection['category'] == 'proposal_contract'
        assert 'propose exploration' in rejection['reason']
        return tool_response(backend, 'submit_experiment', proposal(action='explore'), 'explore')

    monkeypatch.setattr(provider, '_transport', transport)
    result = DeepAgentsWorker(provider, backend, explicit_submission=True).run(
        'experiment_manager', 'Choose an experiment.', tmp_path / 'workers',
        required_artifacts=['experiment.json'], initial_files={'archive.json': json.dumps(ARCHIVE)},
        experiment_requires_exploration=True)
    assert json.loads((Path(result.workspace) / 'experiment.json').read_text()) == proposal(action='explore')
    assert provider.request_count == result.audit['requests_used'] == 2
    assert len(list((tmp_path / 'workers').iterdir())) == 1


@pytest.mark.parametrize('role,strict,flag', [('experiment_manager', False, True),
                                            ('developer', True, True), ('experiment_manager', True, 'true')])
def test_exploration_flag_is_explicit_and_only_allowed_for_strict_manager(tmp_path, monkeypatch, role, strict, flag):
    provider = provider_for(tmp_path, monkeypatch)
    monkeypatch.setattr(provider, '_transport', lambda payload: pytest.fail('Invalid controller flag reached the model'))
    with pytest.raises(ValueError, match='strict-manager-only'):
        DeepAgentsWorker(provider, explicit_submission=strict).run(
            role, 'Fixture.', tmp_path / 'workers', experiment_requires_exploration=flag)
    assert provider.request_count == 0 and not (tmp_path / 'workers').exists()
