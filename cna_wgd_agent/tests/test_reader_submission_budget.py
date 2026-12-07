"""Installed reader-role graphs with fake responses; no model/candidate execution."""
import json
from pathlib import Path

import pytest

from bioalgo.provider import ProviderError
from bioalgo.workers import DeepAgentsWorker
from test_analysis_submission import provider_for, tool_response, text_response, bound_tools


ROLES = ('code_reviewer', 'performance_analyst')
MARKER = 'EARLIER_EVIDENCE_MUST_SURVIVE_CORRECTION'
UNREAD = 'RESERVE_BLOCKED_READ_MUST_NOT_EXECUTE'
REPORT = 'Fixture report: observed evidence retained; causal claims remain unverified.'


def contract(role):
    if role == 'code_reviewer':
        return 'submit_review', 'review.json', json.dumps({'blockers': [], 'recommendations': [REPORT]})
    return 'submit_analysis', 'analysis.md', REPORT


def references(role):
    initial = {'candidate.py': '# ' + MARKER + '\n', 'design.md': UNREAD + '\n'}
    if role == 'code_reviewer':
        initial.update({'parent.py': '# Frozen parent\n', 'experiment.json': '{}'})
    else:
        initial.update({'baseline.py': '# Frozen baseline\n', 'feedback.json': '{}'})
    return initial


def run_reader(provider, backend, role, tmp_path, *, strict=True):
    return DeepAgentsWorker(provider, backend, explicit_submission=strict).run(
        role, 'Inspect the supplied files and submit the requested report.', tmp_path / 'workers',
        required_artifacts=[contract(role)[1]], initial_files=references(role))


def assert_same_session(result, role, tmp_path, requests):
    _, artifact, content = contract(role)
    workspace = Path(result.workspace)
    assert len(list((tmp_path / 'workers').iterdir())) == 1
    assert result.audit['requests_used'] == requests
    if role == 'code_reviewer':
        assert json.loads((workspace / artifact).read_text()) == json.loads(content)
    else:
        assert (workspace / artifact).read_text() == content
    for name, original in references(role).items():
        assert (workspace / name).read_text() == original


@pytest.mark.parametrize('backend', ['native', 'json_action'])
@pytest.mark.parametrize('role', ROLES)
@pytest.mark.parametrize('last_two_behavior', ['read_then_submit', 'prose_then_submit'])
def test_strict_reader_reserves_submission_corrections_and_preserves_session_evidence(
        tmp_path, monkeypatch, backend, role, last_two_behavior):
    provider = provider_for(tmp_path, monkeypatch)
    submit, artifact, content = contract(role)
    calls = []
    reads = 9 if role == "performance_analyst" else 10

    def transport(payload):
        calls.append(payload)
        index = len(calls)
        assert bound_tools(payload, backend) == ({'ls', 'read_file', 'glob', 'grep', 'read_json', submit}
                                                if index <= reads else {submit})
        assert not list((tmp_path / 'workers').rglob(artifact))
        if index <= reads:
            assert 'SUBMISSION RESERVE:' not in payload['instructions']
            assert payload.get('tool_choice') is None
            return tool_response(backend, 'read_file', {'file_path': '/candidate.py'}, f'read-{index}')
        assert 'SUBMISSION RESERVE:' in payload['instructions']
        assert submit in payload['instructions']
        assert 'six top-level' not in payload['instructions']  # Manager schema must not bleed into reader roles.
        if backend == 'native':
            assert payload['tool_choice'] == {'type': 'function', 'name': submit}
        assert MARKER in json.dumps(payload['input'])
        if index < 12:
            if last_two_behavior == 'read_then_submit':
                return tool_response(backend, 'read_file', {'file_path': '/design.md'}, 'forbidden-read')
            return text_response(json.dumps({'final': 'UNSAVED_PROSE'}) if backend == 'json_action' else 'UNSAVED_PROSE')
        assert index == 12
        assert UNREAD not in json.dumps(payload['input'])
        assert submit in payload['input'][-1]['content']
        if last_two_behavior == 'prose_then_submit':
            assert 'UNSAVED_PROSE' in json.dumps(payload['input'])
        return tool_response(backend, submit, {'content': content}, 'accepted-submit')

    monkeypatch.setattr(provider, '_transport', transport)
    with provider.role_budget(role, max_requests=12, timeout_seconds=120):
        result = run_reader(provider, backend, role, tmp_path)
    assert provider.request_count == len(calls) == 12
    assert_same_session(result, role, tmp_path, 12)
    audits = result.audit['effective_model_bindings']
    reserves = [item for audit in audits for item in audit.get('submission_reserve', [])]
    assert [item['remaining_requests'] for item in reserves] == list(range(12, 0, -1))
    assert [item['forced_submission'] for item in reserves] == [False] * reads + [True] * (12 - reads)
    assert len(audits) == reads + 1  # Last corrective request happens before any forbidden read/tool execution.


@pytest.mark.parametrize('backend', ['native', 'json_action'])
def test_reviewer_invalid_json_is_repaired_with_last_request_without_rereading(tmp_path, monkeypatch, backend):
    provider = provider_for(tmp_path, monkeypatch)
    submit, artifact, content = contract('code_reviewer')
    calls = []

    def transport(payload):
        calls.append(payload)
        index = len(calls)
        assert not list((tmp_path / 'workers').rglob(artifact))
        if index == 1:
            return tool_response(backend, 'read_file', {'file_path': '/candidate.py'}, 'read')
        assert 'SUBMISSION RESERVE:' in payload['instructions']
        assert MARKER in json.dumps(payload['input'])
        if backend == 'native':
            assert payload['tool_choice'] == {'type': 'function', 'name': submit}
        if index == 2:
            return tool_response(backend, submit, {'content': '{invalid JSON'}, 'bad-submit')
        assert index == 3
        assert 'accepted' in json.dumps(payload['input']) and 'false' in json.dumps(payload['input'])
        return tool_response(backend, submit, {'content': content}, 'good-submit')

    monkeypatch.setattr(provider, '_transport', transport)
    with provider.role_budget('code_reviewer', max_requests=3, timeout_seconds=120):
        result = run_reader(provider, backend, 'code_reviewer', tmp_path)
    assert provider.request_count == len(calls) == 3
    assert_same_session(result, 'code_reviewer', tmp_path, 3)
    assert sum(a.get('returned_tools', []).count('read_file') for a in result.audit['effective_model_bindings']) == 1


@pytest.mark.parametrize('backend', ['native', 'json_action'])
@pytest.mark.parametrize('role', ROLES)
def test_reader_ignoring_reserve_cannot_refill_or_exceed_physical_budget(tmp_path, monkeypatch, backend, role):
    provider = provider_for(tmp_path, monkeypatch)
    calls = []
    def transport(payload):
        calls.append(payload)
        return tool_response(backend, 'read_file', {'file_path': '/candidate.py'}, f'read-{len(calls)}')
    monkeypatch.setattr(provider, '_transport', transport)
    with pytest.raises(ProviderError) as caught:
        with provider.role_budget(role, max_requests=4, timeout_seconds=120):
            run_reader(provider, backend, role, tmp_path)
    assert caught.value.category == 'role_request_limit'
    assert provider.request_count == len(calls) == 4
    assert len(list((tmp_path / 'workers').iterdir())) == 1
    assert not list((tmp_path / 'workers').rglob(contract(role)[1]))
    assert not list((tmp_path / 'workers').rglob('worker_result.json'))


@pytest.mark.parametrize('backend', ['native', 'json_action'])
@pytest.mark.parametrize('role', ROLES)
@pytest.mark.parametrize('arguments', [{}, {'content': ''}, {'content': 'valid text', 'extra': True}, {'content': []}])
def test_reader_argument_schema_rejection_keeps_existing_strict_contract(tmp_path, monkeypatch, backend, role, arguments):
    provider = provider_for(tmp_path, monkeypatch)
    submit, artifact, _ = contract(role)
    monkeypatch.setattr(provider, '_transport', lambda payload: tool_response(backend, submit, arguments))
    with pytest.raises(ProviderError) as caught:
        with provider.role_budget(role, max_requests=2, timeout_seconds=120):
            run_reader(provider, backend, role, tmp_path)
    # Reviewer argument failures are now correctable tool results in the same
    # session. Repeating the same invalid draft still cannot produce a review.
    assert caught.value.category == ('role_request_limit' if role == 'code_reviewer' else 'model_output')
    assert provider.request_count == (2 if role == 'code_reviewer' else 1)
    if role == 'code_reviewer':
        audit = json.loads(next((tmp_path / 'workers').rglob('tool_audit.json')).read_text())
        checks = [v for entry in audit for v in entry.get('review_submission_validation', [])]
        assert len(checks) == 2 and all(v['accepted'] is False for v in checks)
    assert not list((tmp_path / 'workers').rglob(artifact))
    assert not list((tmp_path / 'workers').rglob('worker_result.json'))


@pytest.mark.parametrize('backend', ['native', 'json_action'])
@pytest.mark.parametrize('role', ROLES)
def test_legacy_reader_behavior_is_not_changed_by_strict_submission_reserve(tmp_path, monkeypatch, backend, role):
    provider = provider_for(tmp_path, monkeypatch)
    submit, artifact, content = contract(role)
    calls = []
    def transport(payload):
        calls.append(payload)
        index = len(calls)
        assert 'SUBMISSION RESERVE:' not in payload['instructions']
        assert payload.get('tool_choice') is None
        if index <= 2:
            return tool_response(backend, 'read_file', {'file_path': '/candidate.py'}, f'read-{index}')
        if role == 'performance_analyst':
            assert index == 3
            return tool_response(backend, submit, {'content': content}, 'submit')
        if index == 3:
            return tool_response(backend, 'write_file', {'file_path': '/review.json', 'content': content}, 'write')
        assert index == 4
        return text_response(json.dumps({'final': 'Fixture review saved'}) if backend == 'json_action' else 'Fixture review saved')
    monkeypatch.setattr(provider, '_transport', transport)
    with provider.role_budget(role, max_requests=4, timeout_seconds=120):
        result = run_reader(provider, backend, role, tmp_path, strict=False)
    assert_same_session(result, role, tmp_path, 3 if role == 'performance_analyst' else 4)
    assert not any(a.get('submission_reserve') for a in result.audit['effective_model_bindings'])


@pytest.mark.parametrize('backend', ['native', 'json_action'])
@pytest.mark.parametrize('malformation', ['prose', 'flat_action'])
def test_budgeted_analyst_can_read_after_format_rejection_before_reserve(
        tmp_path, monkeypatch, backend, malformation):
    """A rejected transport turn must not force an uninformed analysis."""
    provider = provider_for(tmp_path, monkeypatch)
    calls = []
    submit, artifact, content = contract('performance_analyst')

    def transport(payload):
        calls.append(payload)
        index = len(calls)
        assert bound_tools(payload, backend) == {
            'ls', 'read_file', 'glob', 'grep', 'read_json', submit}
        assert payload.get('tool_choice') is None
        assert 'SUBMISSION RESERVE:' not in payload['instructions']
        assert not list((tmp_path / 'workers').rglob(artifact))
        if index == 1:
            bad = ('Need to read the evidence before analysis.'
                   if malformation == 'prose' else
                   json.dumps({'tool': 'read_file', 'file_path': '/candidate.py'}))
            return text_response(bad)
        if index == 2:
            correction = payload['input'][-1]['content']
            assert 'Continue reading required frozen evidence' in correction
            assert MARKER not in json.dumps(payload['input'])
            return tool_response(backend, 'read_file',
                                 {'file_path': '/candidate.py'}, 'recovery-read')
        assert index == 3
        assert MARKER in json.dumps(payload['input'])
        return tool_response(backend, submit, {'content': content}, 'submit')

    monkeypatch.setattr(provider, '_transport', transport)
    with provider.role_budget('performance_analyst', max_requests=6, timeout_seconds=120):
        result = run_reader(provider, backend, 'performance_analyst', tmp_path)
    assert provider.request_count == len(calls) == 3
    assert_same_session(result, 'performance_analyst', tmp_path, 3)
    assert sum(a.get('returned_tools', []).count('read_file')
               for a in result.audit['effective_model_bindings']) == 1


@pytest.mark.parametrize('backend', ['native', 'json_action'])
@pytest.mark.parametrize('role', ROLES)
def test_slow_reader_reserves_time_for_submission_and_repair_before_request_limit(
        tmp_path, monkeypatch, backend, role):
    from types import SimpleNamespace
    import bioalgo.role_budget as clock_module
    now = [0.0]
    monkeypatch.setattr(clock_module, 'time', SimpleNamespace(monotonic=lambda: now[0]))
    provider = provider_for(tmp_path, monkeypatch)
    submit, artifact, content = contract(role)
    calls = []

    def transport(payload):
        calls.append(payload)
        index = len(calls)
        if index == 1:
            assert 'SUBMISSION RESERVE:' not in payload['instructions']
            now[0] = 480.0
            return tool_response(backend, 'read_file', {'file_path': '/candidate.py'}, 'slow-read')
        assert bound_tools(payload, backend) == {submit}
        assert 'SUBMISSION RESERVE:' in payload['instructions']
        assert 'unchanged role deadline' in payload['instructions']
        assert MARKER in json.dumps(payload['input'])
        assert not list((tmp_path / 'workers').rglob(artifact))
        if index == 2:
            now[0] = 510.0
            return tool_response(backend, 'read_file', {'file_path': '/design.md'}, 'forbidden-read')
        assert index == 3
        assert UNREAD not in json.dumps(payload['input'])
        now[0] = 550.0
        return tool_response(backend, submit, {'content': content}, 'saved-before-deadline')

    monkeypatch.setattr(provider, '_transport', transport)
    with provider.role_budget(role, max_requests=24, timeout_seconds=600):
        result = run_reader(provider, backend, role, tmp_path)
        snapshot = provider.role_budget_snapshot()
        assert snapshot['max_requests'] == 24 and snapshot['timeout_seconds'] == 600
        assert snapshot['requests'] == 3 and snapshot['remaining_seconds'] == 50
    assert_same_session(result, role, tmp_path, 3)
    reserves = [v for e in result.audit['effective_model_bindings'] for v in e['submission_reserve']]
    assert [v['time_reserve_active'] for v in reserves] == [False, True, True]
    assert [v['remaining_requests'] for v in reserves] == [24, 23, 22]


@pytest.mark.parametrize('backend', ['native', 'json_action'])
def test_time_reserve_does_not_accept_a_late_review_or_extend_deadline(tmp_path, monkeypatch, backend):
    from types import SimpleNamespace
    import bioalgo.role_budget as clock_module
    now = [0.0]
    monkeypatch.setattr(clock_module, 'time', SimpleNamespace(monotonic=lambda: now[0]))
    provider = provider_for(tmp_path, monkeypatch)
    submit, artifact, content = contract('code_reviewer')
    calls = []

    def transport(payload):
        calls.append(payload)
        if len(calls) == 1:
            now[0] = 480.0
            return tool_response(backend, 'read_file', {'file_path': '/candidate.py'}, 'slow-read')
        assert bound_tools(payload, backend) == {submit}
        now[0] = 601.0
        return tool_response(backend, submit, {'content': content}, 'late-review')

    monkeypatch.setattr(provider, '_transport', transport)
    with pytest.raises(ProviderError) as caught:
        with provider.role_budget('code_reviewer', max_requests=24, timeout_seconds=600):
            run_reader(provider, backend, 'code_reviewer', tmp_path)
    assert caught.value.category == 'role_deadline'
    assert len(calls) == provider.request_count == 2
    assert not list((tmp_path / 'workers').rglob(artifact))
