"""Model-owned final repairs under physical retry accounting; no live model/jobs."""
import hashlib
import json
from pathlib import Path
from urllib.error import HTTPError

import pytest

from bioalgo.candidate_submission import make_candidate_submission
from bioalgo.provider import ProviderError
from bioalgo.workers import DeepAgentsWorker
from test_analysis_submission import provider_for, tool_response, bound_tools


BAD = 'raise AssertionError("candidate must never execute in submission")\nvalue = )\n'
GOOD = BAD.replace('value = )', 'value = 1')
EDIT = {'old_string': 'value = )', 'new_string': 'value = 1'}
DESIGN = 'Model-authored fixture design. Scientific performance remains untested.'


@pytest.mark.parametrize('backend', ['native', 'json_action'])
@pytest.mark.parametrize('repair', [True, False], ids=['model-repairs', 'unrepaired-fails-closed'])
def test_http_retry_skips_precheck_reserve_but_last_request_can_repair_and_submit(
        tmp_path, monkeypatch, backend, repair):
    provider = provider_for(tmp_path, monkeypatch)
    provider.max_retries = 1
    provider.retry_http_statuses = (504,)
    monkeypatch.setattr('bioalgo.provider.time.sleep', lambda _: None)
    calls = []

    def transport(payload):
        calls.append(payload)
        number = len(calls)
        if number <= 20:
            return tool_response(backend, 'read_file', {'file_path': '/candidate.py'}, f'read-{number}')
        if number == 21:
            assert '4 model request(s)' in payload['instructions']
            raise HTTPError('https://fixture.invalid/v1/responses', 504, 'fixture timeout', {}, None)
        if number == 22:
            assert calls[20]['input'] == payload['input']
            return tool_response(backend, 'write_file', {'file_path': '/design.md', 'content': DESIGN}, 'design')
        if number == 23:
            assert '2 model request(s)' in payload['instructions']
            return tool_response(backend, 'submit_candidate', {}, 'late-precheck')
        assert number == 24
        assert bound_tools(payload, backend) == {'submit_candidate'}
        assert '1 model request(s)' in payload['instructions']
        assert 'candidate_edits' in payload['instructions']
        assert 'source_context' in json.dumps(payload['input'])
        assert hashlib.sha256(BAD.encode()).hexdigest() in json.dumps(payload['input'])
        return tool_response(backend, 'submit_candidate', {'candidate_edits': [EDIT]} if repair else {}, 'final')

    monkeypatch.setattr(provider, '_transport', transport)
    with provider.role_budget('developer', max_requests=24, timeout_seconds=120):
        if repair:
            result = DeepAgentsWorker(provider, backend, explicit_submission=True, max_steps=64).run(
                'developer', 'Repair the fixture draft and submit.', tmp_path / 'workers',
                required_artifacts=['candidate.py', 'design.md'], initial_files={'candidate.py': BAD})
        else:
            with pytest.raises(ProviderError) as caught:
                DeepAgentsWorker(provider, backend, explicit_submission=True, max_steps=64).run(
                    'developer', 'Repair the fixture draft and submit.', tmp_path / 'workers',
                    required_artifacts=['candidate.py', 'design.md'], initial_files={'candidate.py': BAD})
            assert caught.value.category == 'role_request_limit'
        assert provider.role_budget_snapshot()['requests'] == 24
    assert provider.request_count == len(calls) == 24
    assert len(provider.summary()['unknown_completion']) == 1
    workspaces = list((tmp_path / 'workers').iterdir())
    assert len(workspaces) == 1
    workspace = workspaces[0]
    assert (workspace / 'candidate.py').read_bytes() == (GOOD if repair else BAD).encode()
    assert (workspace / 'design.md').read_text() == DESIGN
    audit = json.loads((workspace / 'tool_audit.json').read_text())
    remaining = [entry['remaining_requests'] for binding in audit for entry in binding['submission_reserve']]
    assert remaining[:20] == list(range(24, 4, -1))
    assert remaining[20:23] == [4, 2, 1]  # The HTTP retry consumed the three-request precheck slot.
    validations = [v for binding in audit for v in binding.get('candidate_submission_validation', [])]
    assert [v['accepted'] for v in validations] == [False, repair]
    edits = [v for binding in audit for v in binding.get('candidate_submission_edits', [])]
    assert len(edits) == int(repair)
    if repair:
        assert result.audit['completion_basis'] == 'validated_candidate_submission'
        assert result.audit['requests_used'] == 24
        assert edits[0]['source'] == 'model_tool_arguments'
        assert edits[0]['before_sha256'] == hashlib.sha256(BAD.encode()).hexdigest()
        assert edits[0]['after_sha256'] == hashlib.sha256(GOOD.encode()).hexdigest()
    else:
        assert not (workspace / 'worker_result.json').exists()


def test_final_combined_submission_preserves_untouched_bytes_and_pending_design(tmp_path):
    original = ('# untouched Unicode 中文\r\n' + BAD.replace('\n', '\r\n')).encode('utf-8')
    expected = original.replace(b'value = )', b'value = 1')
    (tmp_path / 'candidate.py').write_bytes(original)
    submitted, audit = [], [{}]
    tool = make_candidate_submission(tmp_path, submitted, audit)
    failed = json.loads(tool.invoke({'design_content': DESIGN}))
    assert failed['accepted'] is False
    assert failed['design_draft']['status'] == 'retained_in_session'
    assert failed['source_context']['sha256'] == hashlib.sha256(original).hexdigest()
    assert not (tmp_path / 'design.md').exists()
    tool.invoke({'candidate_edits': [EDIT]})
    assert len(submitted) == 1
    assert (tmp_path / 'candidate.py').read_bytes() == expected
    assert (tmp_path / 'design.md').read_text() == DESIGN
    assert [entry['status'] for entry in audit[0]['candidate_design_drafts']] == ['retained_in_session', 'committed']


@pytest.mark.parametrize('arguments', [
    {'candidate_edits': [{'old_string': 'absent', 'new_string': 'value = 1'}]},
    {'candidate_edits': [EDIT, {'old_string': 'absent', 'new_string': 'value = 2'}]},
    {'candidate_edits': [{'old_string': '', 'new_string': 'value = 1'}]},
    {'candidate_edits': [{'old_string': 'value = )', 'new_string': 1}]},
    {'candidate_edits': [{**EDIT, 'file_path': '../outside.py'}]},
    {'candidate_edits': [EDIT] * 33},
    {'candidate_edits': [{'old_string': 'value = )', 'new_string': '中' * 90_000}]},
    {'candidate_edits': [EDIT], 'design_content': '   '},
    {'candidate_edits': [EDIT], 'design_content': '中' * 90_000},
    {'candidate_edits': 'value = 1'},
    {'candidate_edits': [EDIT], 'candidate_code': 'value = 999'},
])
def test_invalid_final_repair_never_changes_code_or_design(tmp_path, arguments):
    (tmp_path / 'candidate.py').write_text(BAD)
    (tmp_path / 'design.md').write_text(DESIGN)
    submitted, audit = [], [{}]
    result = json.loads(make_candidate_submission(tmp_path, submitted, audit).invoke(arguments))
    assert result['accepted'] is False
    assert not submitted
    assert (tmp_path / 'candidate.py').read_text() == BAD
    assert (tmp_path / 'design.md').read_text() == DESIGN
    assert not audit[0].get('candidate_submission_edits')


@pytest.mark.parametrize('name', ['candidate.py', 'design.md'])
def test_final_repair_rejects_symlinks_without_writing_any_file(tmp_path, name):
    target = tmp_path / 'parent.py'
    target.write_text(BAD)
    for candidate_name, content in [('candidate.py', BAD), ('design.md', DESIGN)]:
        path = tmp_path / candidate_name
        if candidate_name == name:
            path.symlink_to(target)
        else:
            path.write_text(content)
    submitted = []
    result = json.loads(make_candidate_submission(tmp_path, submitted).invoke({
        'candidate_edits': [EDIT], 'design_content': DESIGN}))
    assert result['accepted'] is False and not submitted
    assert target.read_text() == BAD
    assert (tmp_path / 'candidate.py').read_text() == BAD


def test_ambiguous_final_repair_is_rejected(tmp_path):
    (tmp_path / 'candidate.py').write_text(BAD + BAD)
    (tmp_path / 'design.md').write_text(DESIGN)
    result = json.loads(make_candidate_submission(tmp_path, []).invoke({'candidate_edits': [EDIT]}))
    assert result['accepted'] is False
    assert 'exactly once' in result['errors'][0]['reason']
    assert (tmp_path / 'candidate.py').read_text() == BAD + BAD


@pytest.mark.parametrize('replacement', ['value = (', 'import socket\nvalue = 1'])
def test_invalid_model_patch_stays_unsubmitted_and_does_not_commit_design(tmp_path, replacement):
    (tmp_path / 'candidate.py').write_text(BAD)
    submitted = []
    result = json.loads(make_candidate_submission(tmp_path, submitted).invoke({
        'candidate_edits': [{'old_string': 'value = )', 'new_string': replacement}],
        'design_content': DESIGN}))
    assert result['accepted'] is False and not submitted
    assert (tmp_path / 'candidate.py').read_text() == BAD.replace('value = )', replacement)
    assert not (tmp_path / 'design.md').exists()


def test_syntax_context_is_local_bounded_and_preserves_raw_identity(tmp_path):
    source = '\n'.join(['# earlier ' + '中' * 900] * 10 + ['value = )'] + ['# later ' + '中' * 900] * 10)
    (tmp_path / 'candidate.py').write_text(source)
    (tmp_path / 'design.md').write_text(DESIGN)
    submitted = []
    result = json.loads(make_candidate_submission(tmp_path, submitted).invoke({}))
    context = result['source_context']
    assert context['line'] == 11 and len(context['source_lines']) == 7
    assert [row['line'] for row in context['source_lines']] == list(range(8, 15))
    assert any(row['text'] == 'value = )' for row in context['source_lines'])
    assert all(len(row['text'].encode('utf-8')) <= 400 for row in context['source_lines'])
    assert context['sha256'] == hashlib.sha256(source.encode()).hexdigest()
    assert len(json.dumps(context, ensure_ascii=False).encode()) < 4000
    assert not submitted and (tmp_path / 'candidate.py').read_text() == source
