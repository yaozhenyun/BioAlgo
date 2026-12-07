"""Installed graph closure at the unchanged 24-call cap, with fake transport only."""
import json
from pathlib import Path

import pytest

from bioalgo.candidate_submission import make_candidate_repair, make_candidate_submission
from bioalgo.provider import ProviderError
from bioalgo.workers import DeepAgentsWorker
from test_analysis_submission import provider_for, tool_response, bound_tools, text_response


MARKER = 'EARLY_SOURCE_CONTEXT_RETAINED'
BAD_SOURCE = '# ' + MARKER + '\nvalue = )\n'
GOOD_SOURCE = '# ' + MARKER + '\nvalue = 1\n'
DESIGN = 'Model fixture design; no numerical or scientific claims.'


def run_developer(provider, backend, tmp_path, initial):
    return DeepAgentsWorker(provider, backend, explicit_submission=True, max_steps=64).run(
        'developer', 'Read the draft, make a focused change and submit both files.',
        tmp_path / 'workers', required_artifacts=['candidate.py', 'design.md'], initial_files=initial)


@pytest.mark.parametrize('backend', ['native', 'json_action'])
@pytest.mark.parametrize('failure', ['syntax', 'missing_design', 'both'])
def test_twenty_one_reads_then_precheck_repair_submit_share_one_graph_and_24_calls(
        tmp_path, monkeypatch, backend, failure):
    provider = provider_for(tmp_path, monkeypatch)
    calls = []
    initial = {'candidate.py': BAD_SOURCE if failure != 'missing_design' else GOOD_SOURCE}
    if failure == 'syntax':
        initial['design.md'] = DESIGN

    def transport(payload):
        calls.append(payload)
        index = len(calls)
        if index in {22, 24}:
            assert bound_tools(payload, backend) == {'submit_candidate'}
        else:
            assert {'submit_candidate', 'repair_candidate_files'} <= bound_tools(payload, backend)
        assert not bound_tools(payload, backend) & {'execute', 'task'}
        if index <= 21:
            assert payload.get('tool_choice') is None
            if index >= 19:
                assert 'SUBMISSION RESERVE:' in payload['instructions']
            return tool_response(backend, 'read_file', {'file_path': '/candidate.py'}, f'read-{index}')
        assert MARKER in json.dumps(payload['input'])
        assert 'SUBMISSION RESERVE:' in payload['instructions']
        if index in {22, 24}:
            if backend == 'native':
                assert payload['tool_choice'] == {'type': 'function', 'name': 'submit_candidate'}
            return tool_response(backend, 'submit_candidate', {}, f'submit-{index}')
        assert index == 23
        assert payload.get('tool_choice') is None  # The middle request permits model-owned edits.
        evidence = json.dumps(payload['input'])
        if failure != 'missing_design':
            assert 'SyntaxError' in evidence
        if failure != 'syntax':
            assert 'design.md must contain' in evidence
        return tool_response(backend, 'repair_candidate_files', {
            'candidate_edits': [] if failure == 'missing_design' else [
                {'old_string': 'value = )', 'new_string': 'value = 1'}],
            'design_content': DESIGN}, 'repair')

    monkeypatch.setattr(provider, '_transport', transport)
    with provider.role_budget('developer', max_requests=24, timeout_seconds=120):
        result = run_developer(provider, backend, tmp_path, initial)
        assert provider.role_budget_snapshot()['requests'] == 24
    assert len(calls) == provider.request_count == result.audit['requests_used'] == 24
    assert result.audit['graph_recursion_limit'] == 112
    assert len(list((tmp_path / 'workers').iterdir())) == 1
    assert (Path(result.workspace) / 'candidate.py').read_text() == GOOD_SOURCE
    assert (Path(result.workspace) / 'design.md').read_text() == DESIGN
    audits = result.audit['effective_model_bindings']
    assert audits[21]['candidate_submission_validation'][0]['accepted'] is False
    assert audits[23]['candidate_submission_validation'] == [{'accepted': True, 'errors': []}]
    reserves = [entry for audit in audits for entry in audit['submission_reserve']]
    assert [entry['remaining_requests'] for entry in reserves] == list(range(24, 0, -1))
    assert [entry['developer_phase'] for entry in reserves[-6:]] == ['close'] * 3 + ['submit', 'repair', 'submit']


@pytest.mark.parametrize('backend', ['native', 'json_action'])
def test_inline_design_survives_failed_precheck_and_code_only_repair_at_24_call_cap(
        tmp_path, monkeypatch, backend):
    provider = provider_for(tmp_path, monkeypatch)
    calls = []

    def transport(payload):
        calls.append(payload)
        index = len(calls)
        if index <= 21:
            return tool_response(backend, 'read_file', {'file_path': '/candidate.py'}, f'read-{index}')
        if index == 22:
            assert bound_tools(payload, backend) == {'submit_candidate'}
            return tool_response(backend, 'submit_candidate', {'design_content': DESIGN}, 'precheck')
        if index == 23:
            evidence = json.dumps(payload['input'])
            assert 'retained_in_session' in evidence and 'SyntaxError' in evidence
            assert not next((tmp_path / 'workers').iterdir()).joinpath('design.md').exists()
            return tool_response(backend, 'repair_candidate_files', {
                'candidate_edits': [{'old_string': 'value = )', 'new_string': 'value = 1'}]}, 'code-only-repair')
        assert index == 24
        assert bound_tools(payload, backend) == {'submit_candidate'}
        return tool_response(backend, 'submit_candidate', {}, 'final-submit')

    monkeypatch.setattr(provider, '_transport', transport)
    with provider.role_budget('developer', max_requests=24, timeout_seconds=120):
        result = run_developer(provider, backend, tmp_path, {'candidate.py': BAD_SOURCE})
    assert len(calls) == provider.request_count == result.audit['requests_used'] == 24
    assert len(list((tmp_path / 'workers').iterdir())) == 1
    assert (Path(result.workspace) / 'candidate.py').read_text() == GOOD_SOURCE
    assert (Path(result.workspace) / 'design.md').read_text() == DESIGN
    draft_events = [event for binding in result.audit['effective_model_bindings']
                    for event in binding.get('candidate_design_drafts', [])]
    assert [event['status'] for event in draft_events] == ['retained_in_session', 'committed']
    assert [event['reused'] for event in draft_events] == [False, True]
    assert draft_events[0]['sha256'] == draft_events[1]['sha256']


@pytest.mark.parametrize('backend', ['native', 'json_action'])
def test_combined_repair_is_the_only_edit_tool_in_middle_request(tmp_path, monkeypatch, backend):
    provider = provider_for(tmp_path, monkeypatch)
    calls = []
    def transport(payload):
        calls.append(payload)
        if len(calls) != 2:
            return tool_response(backend, 'submit_candidate', {}, 'submit-' + str(len(calls)))
        assert bound_tools(payload, backend) == {'repair_candidate_files', 'submit_candidate'}
        return tool_response(backend, 'repair_candidate_files', {
            'candidate_edits': [{'old_string': 'value = )', 'new_string': 'value = 1'}],
            'design_content': DESIGN}, 'repair')
    monkeypatch.setattr(provider, '_transport', transport)
    with provider.role_budget('developer', max_requests=3, timeout_seconds=120):
        result = run_developer(provider, backend, tmp_path, {'candidate.py': BAD_SOURCE})
    assert provider.request_count == 3
    assert (Path(result.workspace) / 'candidate.py').read_text() == GOOD_SOURCE
    assert (Path(result.workspace) / 'design.md').read_text() == DESIGN


@pytest.mark.parametrize('backend', ['native', 'json_action'])
@pytest.mark.parametrize('behavior', ['read', 'prose'])
def test_reserved_reads_or_prose_do_not_execute_or_lose_context(tmp_path, monkeypatch, backend, behavior):
    provider = provider_for(tmp_path, monkeypatch)
    calls = []
    unread = 'FORBIDDEN_READ_MUST_NOT_EXECUTE'
    def transport(payload):
        calls.append(payload)
        index = len(calls)
        if index == 1:
            return tool_response(backend, 'read_file', {'file_path': '/candidate.py'}, 'read')
        assert MARKER in json.dumps(payload['input'])
        assert unread not in json.dumps(payload['input'])
        if index < 4:
            if behavior == 'read':
                return tool_response(backend, 'read_file', {'file_path': '/design.md'}, f'ignored-{index}')
            return text_response(json.dumps({'final': 'Unsaved prose'}) if backend == 'json_action' else 'Unsaved prose')
        return tool_response(backend, 'submit_candidate', {}, 'done')
    monkeypatch.setattr(provider, '_transport', transport)
    with provider.role_budget('developer', max_requests=4, timeout_seconds=120):
        result = run_developer(provider, backend, tmp_path, {'candidate.py': GOOD_SOURCE, 'design.md': unread})
    assert provider.request_count == 4
    assert len(result.audit['effective_model_bindings']) == 2
    assert len(list((tmp_path / 'workers').iterdir())) == 1


@pytest.mark.parametrize('backend', ['native', 'json_action'])
def test_unrepaired_draft_stops_at_24_physical_requests_without_refill(tmp_path, monkeypatch, backend):
    provider = provider_for(tmp_path, monkeypatch)
    calls = []
    def transport(payload):
        calls.append(payload)
        if len(calls) <= 21:
            return tool_response(backend, 'read_file', {'file_path': '/candidate.py'}, f'read-{len(calls)}')
        return tool_response(backend, 'submit_candidate', {}, f'invalid-{len(calls)}')
    monkeypatch.setattr(provider, '_transport', transport)
    with pytest.raises(ProviderError) as caught:
        with provider.role_budget('developer', max_requests=24, timeout_seconds=120):
            run_developer(provider, backend, tmp_path, {'candidate.py': BAD_SOURCE})
    assert caught.value.category == 'role_request_limit'
    assert provider.request_count == len(calls) == 24
    assert not list((tmp_path / 'workers').rglob('worker_result.json'))
    assert len(list((tmp_path / 'workers').iterdir())) == 1
    assert next((tmp_path / 'workers').rglob('candidate.py')).read_text() == BAD_SOURCE


@pytest.mark.parametrize('arguments', [
    {'candidate_edits': [{'old_string': 'absent', 'new_string': 'value = 1'}], 'design_content': DESIGN},
    {'candidate_edits': [{'old_string': 'value = )', 'new_string': 'value = 1'},
                         {'old_string': 'absent', 'new_string': 'fail'}], 'design_content': DESIGN},
    {'candidate_edits': [{'old_string': 'value = )', 'new_string': 'x' * 256001}], 'design_content': DESIGN},
    {'candidate_edits': [{'old_string': 'value = )', 'new_string': 'value = 1'}], 'design_content': '\u4e2d' * 90000},
    {'candidate_edits': [{'old_string': 'value = )', 'new_string': 'value = 1', 'path': '../elsewhere'}], 'design_content': DESIGN},
    {'candidate_edits': [], 'design_content': DESIGN, 'file_path': '../elsewhere'},
    {'candidate_edits': [], 'design_content': 123},
    {'design_content': DESIGN},
    {'candidate_edits': []},
])
def test_invalid_combined_repair_never_writes_either_file(tmp_path, arguments):
    (tmp_path / 'candidate.py').write_text(BAD_SOURCE)
    (tmp_path / 'design.md').write_text('original design')
    result = json.loads(make_candidate_repair(tmp_path).invoke(arguments))
    assert result['accepted'] is False
    assert (tmp_path / 'candidate.py').read_text() == BAD_SOURCE
    assert (tmp_path / 'design.md').read_text() == 'original design'
    assert 'no files were changed' in result['next_action']


def test_precheck_reports_syntax_and_missing_design_together_without_executing_code(tmp_path):
    (tmp_path / 'candidate.py').write_text('raise AssertionError("must not execute")\nvalue = )\n')
    submitted = []
    audit = [{}]
    result = json.loads(make_candidate_submission(tmp_path, submitted, audit).invoke({}))
    assert result['accepted'] is False
    assert {item['file'] for item in result['errors']} == {'candidate.py', 'design.md'}
    assert 'SyntaxError' in result['syntax']['reason']
    assert not submitted
    assert audit[0]['candidate_submission_validation'][0]['accepted'] is False


def test_repair_requires_unique_match_and_rejects_symlink(tmp_path):
    (tmp_path / 'candidate.py').write_text('value = )\nvalue = )\n')
    tool = make_candidate_repair(tmp_path)
    result = json.loads(tool.invoke({'candidate_edits': [{'old_string': 'value = )', 'new_string': 'value = 1'}],
                                    'design_content': DESIGN}))
    assert result['accepted'] is False
    assert not (tmp_path / 'design.md').exists()
    (tmp_path / 'candidate.py').unlink()
    outside = tmp_path.parent / (tmp_path.name + '-outside.py')
    outside.write_text(BAD_SOURCE)
    (tmp_path / 'candidate.py').symlink_to(outside)
    result = json.loads(tool.invoke({'candidate_edits': [{'old_string': 'value = )', 'new_string': 'value = 1'}],
                                    'design_content': DESIGN}))
    assert result['accepted'] is False
    assert outside.read_text() == BAD_SOURCE
    assert not (tmp_path / 'design.md').exists()


def test_repair_cannot_redirect_design_to_another_initial_reference(tmp_path):
    (tmp_path / 'candidate.py').write_text(BAD_SOURCE)
    (tmp_path / 'parent.py').write_text('immutable parent')
    (tmp_path / 'design.md').symlink_to(tmp_path / 'parent.py')
    result = json.loads(make_candidate_repair(tmp_path).invoke({
        'candidate_edits': [{'old_string': 'value = )', 'new_string': 'value = 1'}],
        'design_content': DESIGN}))
    assert result['accepted'] is False
    assert (tmp_path / 'candidate.py').read_text() == BAD_SOURCE
    assert (tmp_path / 'parent.py').read_text() == 'immutable parent'
