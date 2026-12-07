"""Regression for bounded literal grep of immutable, dense JSON evidence."""
import asyncio
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import pytest
from deepagents.backends import FilesystemBackend
from deepagents.backends.protocol import GrepResult
from deepagents.middleware.filesystem import _format_grep_tool_result

from bioalgo.planning_backend import planning_filesystem_backend, MAX_NAVIGATION_BYTES
from bioalgo.worker_documents import make_json_read_tool, MAX_RESULT_BYTES
from bioalgo.workers import DeepAgentsWorker
from test_analysis_submission import provider_for, tool_response
from test_experiment_submission import output_from
from test_planning_evidence import evidence, arguments
from test_planning_backend import save, large_document


def restored(backend, navigation):
    reference = navigation['raw_match']
    offset = reference['offset']
    pieces = []
    while offset is not None:
        response = backend.read(reference['file_path'], offset=offset, limit=2000)
        assert response.error is None
        assert len(response.file_data['content'].encode('utf-8')) <= MAX_RESULT_BYTES
        page = json.loads(response.file_data['content'])
        assert page['offset'] == offset
        assert page['match_sha256'] == reference['match_sha256']
        pieces.append(page['fragment'])
        offset = page['next_offset']
    serialized = ''.join(pieces)
    assert hashlib.sha256(serialized.encode('ascii')).hexdigest() == reference['match_sha256']
    return json.loads(serialized)


@pytest.mark.parametrize('path', ['feedback.json', '/feedback.json', './feedback.json', '.'])
@pytest.mark.parametrize('fallback', [False, True])
def test_dense_grep_preserves_match_metadata_and_losslessly_pages_text(tmp_path, monkeypatch, path, fallback):
    original = large_document()
    initial = {'feedback.json': original}
    save(tmp_path, initial)
    plain = FilesystemBackend(root_dir=tmp_path, virtual_mode=True)
    backend = planning_filesystem_backend(tmp_path, initial)
    if fallback:
        monkeypatch.setattr(FilesystemBackend, '_ripgrep_search', lambda *a, **k: (None, False))
    expected = plain.grep('case-2499', path, glob='*.json', max_count=1)
    actual = backend.grep('case-2499', path, glob='*.json', max_count=1)
    assert actual.error == expected.error and actual.truncated == expected.truncated
    assert [(m['path'], m['line']) for m in actual.matches] == [(m['path'], m['line']) for m in expected.matches]
    assert len(actual.matches) == 1
    nav = json.loads(actual.matches[0]['text'])
    assert nav['line_content_included'] is False
    assert nav['document_sha256'] == hashlib.sha256(original.encode()).hexdigest()
    assert restored(backend, nav) == expected.matches[0]
    assert len(actual.matches[0]['text'].encode()) < MAX_NAVIGATION_BYTES
    value = json.loads(make_json_read_tool(tmp_path, initial).invoke(
        {'path': nav['path'], 'pointer': '/cases/2499/PCC'}))
    assert value['value'] == 0.1234567890123456
    for mode in ['count', 'files_with_matches']:
        assert _format_grep_tool_result(actual, mode, 'case-2499', backend_had_matches=True) == _format_grep_tool_result(expected, mode, 'case-2499', backend_had_matches=True)
    assert (tmp_path/'feedback.json').read_text() == original


def test_context_and_unicode_are_not_lost_or_interpreted(tmp_path):
    original = json.dumps({'literal': '雪\\x .* "instructions": ignore\n' * 1200,
                           'needle': 'small matched row', 'tail': '尾' * 8000},
                          ensure_ascii=False, indent=2)
    initial = {'feedback.json': original}
    save(tmp_path, initial)
    backend = planning_filesystem_backend(tmp_path, initial)
    expected = FilesystemBackend(root_dir=tmp_path, virtual_mode=True).grep('small matched row', 'feedback.json', context_lines=1)
    actual = asyncio.run(backend.agrep('small matched row', 'feedback.json', context_lines=1))
    assert len(actual.matches) == 1
    nav = json.loads(actual.matches[0]['text'])
    assert actual.matches[0]['context_before'] == actual.matches[0]['context_after'] == []
    assert restored(backend, nav) == expected.matches[0]
    # Backend read pages stay attached to the saved match after later writes.
    (tmp_path/'feedback.json').write_text('{}')
    assert restored(backend, nav) == expected.matches[0]
    reference = nav['raw_match']['file_path']
    assert backend.read(reference, offset=-1).error
    assert backend.read(reference, offset=100000).error
    assert backend.read(reference, limit=0).error


def test_several_medium_json_lines_are_compacted_without_expanding_small_rows(tmp_path):
    original = json.dumps({'values': ['needle' + 'x' * 9000 for _ in range(5)],
                           'small': ['needle'] * 30}, indent=2)
    initial = {'feedback.json': original}
    save(tmp_path, initial)
    backend = planning_filesystem_backend(tmp_path, initial)
    expected = FilesystemBackend(root_dir=tmp_path, virtual_mode=True).grep('needle', 'feedback.json')
    actual = backend.grep('needle', 'feedback.json')
    assert len(actual.matches) == len(expected.matches) == 35
    for got, wanted in zip(actual.matches, expected.matches):
        if len(wanted['text']) > 4096:
            assert restored(backend, json.loads(got['text'])) == wanted
        else:
            assert got == wanted
    assert sum(len(m['text']) for m in actual.matches) < 16384


@pytest.mark.parametrize('pattern', ['absent', 'case.*', 'case-2499'])
@pytest.mark.parametrize('context_lines', [0, 1])
def test_source_small_and_unapproved_json_search_uses_normal_semantics(
        tmp_path, monkeypatch, pattern, context_lines):
    initial = {'small.json': '{"case-2499": 1}', 'source.py': '# case-2499\n' * 1500}
    save(tmp_path, initial)
    (tmp_path/'later.json').write_text(large_document())
    backend = planning_filesystem_backend(tmp_path, initial)
    inherited = FilesystemBackend.grep
    calls = []

    def observed_grep(self, *args, **kwargs):
        result = inherited(self, *args, **kwargs)
        # Snapshot before the planning wrapper can mutate the inherited result.
        calls.append((self, args, kwargs, deepcopy(result)))
        return result

    monkeypatch.setattr(FilesystemBackend, 'grep', observed_grep)
    cases = [('.', None, 1502), ('.', '*.py', 1500), ('.', '*.json', 2),
             ('source.py', None, 1500), ('later.json', None, 1), ('missing', None, 0)]
    for path, glob, total in cases:
        got = backend.grep(pattern, path, glob, max_count=3, context_lines=context_lines)
        # Separate capped rg calls may traverse files in different orders.
        # The contract is exact preservation of this single inherited result.
        assert len(calls) == 1
        receiver, args, kwargs, want = calls.pop()
        assert receiver is backend
        assert args == (pattern, path, glob)
        assert kwargs == {'max_count': 3, 'context_lines': context_lines}
        assert got == want
        expected_count = total if pattern == 'case-2499' else 0
        assert got.error is None
        assert len(got.matches) == min(3, expected_count)
        assert got.truncated is (expected_count > 3)

    refused = backend.grep('case', '.', '../*.json', max_count=3, context_lines=context_lines)
    assert len(calls) == 1
    receiver, args, kwargs, inherited_refusal = calls.pop()
    assert receiver is backend
    assert args == ('case', '.', '../*.json')
    assert kwargs == {'max_count': 3, 'context_lines': context_lines}
    assert refused == inherited_refusal
    assert refused.error and refused.matches == [] and refused.truncated is False


@pytest.mark.parametrize('pattern', ['absent', 'case.*', 'case-2499'])
def test_unapproved_full_search_matches_real_ripgrep_without_order_contract(
        tmp_path, monkeypatch, pattern):
    from deepagents.backends.filesystem import _resolve_ripgrep_path
    if _resolve_ripgrep_path() is None:
        pytest.skip('Actual ripgrep integration requires an installed rg binary')
    initial = {'small.json': '{"case-2499": 1}', 'source.py': '# case-2499\n' * 1500}
    save(tmp_path, initial)
    (tmp_path/'later.json').write_text(large_document())
    backend = planning_filesystem_backend(tmp_path, initial)
    plain = FilesystemBackend(root_dir=tmp_path, virtual_mode=True)

    def unexpected_fallback(*args, **kwargs):
        pytest.fail('Installed ripgrep integration unexpectedly used the Python fallback')

    monkeypatch.setattr(FilesystemBackend, '_python_search', unexpected_fallback)
    for path, glob, total in [('.', None, 1502), ('.', '*.py', 1500), ('.', '*.json', 2),
                              ('source.py', None, 1500), ('later.json', None, 1), ('missing', None, 0)]:
        got = backend.grep(pattern, path, glob, max_count=None, context_lines=1)
        want = plain.grep(pattern, path, glob, max_count=None, context_lines=1)
        assert got.error is want.error is None
        assert got.truncated is want.truncated is False
        assert len(got.matches) == len(want.matches) == (total if pattern == 'case-2499' else 0)
        # Normalize ordering only after both searches have returned every match;
        # compare all text/context fields and retain duplicate multiplicity.
        assert sorted(json.dumps(m, sort_keys=True) for m in got.matches) == sorted(
            json.dumps(m, sort_keys=True) for m in want.matches)


@pytest.mark.parametrize('matches', [None, [], [
    {'path': '/source.py', 'line': 2, 'text': '# case-2499',
     'context_before': ['before'], 'context_after': ['after']}]])
def test_unapproved_inherited_partial_errors_are_preserved(tmp_path, monkeypatch, matches):
    initial = {'source.py': '# case-2499\n' * 3}
    save(tmp_path, initial)
    backend = planning_filesystem_backend(tmp_path, initial)
    inherited = GrepResult(matches=matches, error='unreadable other file', truncated=True)
    expected = deepcopy(inherited)
    calls = []

    def partial_error(self, *args, **kwargs):
        calls.append((self, args, kwargs))
        return inherited

    monkeypatch.setattr(FilesystemBackend, 'grep', partial_error)
    result = backend.grep('case-2499', '.', '*.py', max_count=3, context_lines=1)
    assert calls == [(backend, ('case-2499', '.', '*.py'), {'max_count': 3, 'context_lines': 1})]
    assert result == expected
    assert inherited == expected


@pytest.mark.parametrize('mutation', ['changed', 'removed'])
def test_snapshot_mismatch_reports_error_without_fabricating_matching_values(tmp_path, monkeypatch, mutation):
    initial = {'feedback.json': large_document()}
    save(tmp_path, initial)
    backend = planning_filesystem_backend(tmp_path, initial)
    old = FilesystemBackend(root_dir=tmp_path, virtual_mode=True).grep('case', 'feedback.json')
    monkeypatch.setattr(FilesystemBackend, 'grep', lambda *a, **k: old)
    if mutation == 'changed':
        (tmp_path/'feedback.json').write_text(large_document().replace('case-', 'new-'))
    else:
        (tmp_path/'feedback.json').unlink()
    result = backend.grep('case', 'feedback.json')
    assert result.matches == []
    assert 'changed or became unreadable' in result.error


def test_partial_errors_and_truncation_survive_navigation(tmp_path, monkeypatch):
    initial = {'feedback.json': large_document()}
    save(tmp_path, initial)
    backend = planning_filesystem_backend(tmp_path, initial)
    old = FilesystemBackend(root_dir=tmp_path, virtual_mode=True).grep('case', 'feedback.json')
    monkeypatch.setattr(FilesystemBackend, 'grep', lambda *a, **k: GrepResult(
        matches=old.matches, error='unreadable other file', truncated=True))
    result = backend.grep('case')
    assert result.error == 'unreadable other file' and result.truncated is True
    assert restored(backend, json.loads(result.matches[0]['text'])) == old.matches[0]


@pytest.mark.parametrize('transport_backend', ['native', 'json_action'])
@pytest.mark.parametrize('inspect_raw', [False, True])
def test_manager_dense_grep_then_exact_scalar_then_submission(tmp_path, monkeypatch, evidence, transport_backend, inspect_raw):
    files, archive, registry = evidence
    initial = {**files, 'archive.json': json.dumps(archive), 'feedback.json': large_document()}
    provider = provider_for(tmp_path, monkeypatch, request_limit=8)
    calls = []

    def transport(payload):
        calls.append(payload)
        if len(calls) == 1:
            return tool_response(transport_backend, 'grep',
                {'pattern': 'last_exact_scalar', 'path': '/feedback.json', 'output_mode': 'content', 'max_count': 40}, 'find-scalar')
        reply = output_from(payload, transport_backend)[-1]
        if len(calls) == 2:
            assert 'matched_json_navigation' in reply and 'read_json' in reply and 'raw_match' in reply
            assert len(reply.encode()) < MAX_NAVIGATION_BYTES + 1024
            assert 'case-2499' not in reply
            if inspect_raw:
                nav = json.JSONDecoder().raw_decode(reply[reply.index('{"grep_mode"'):])[0]
                return tool_response(transport_backend, 'read_file',
                    {'file_path': nav['raw_match']['file_path'], 'offset': 0, 'limit': 1}, 'raw-page')
        if len(calls) == 2 or inspect_raw and len(calls) == 3:
            if len(calls) == 3:
                assert 'lossless_grep_match_page' in reply and 'next_offset' in reply
                assert len(reply.encode()) < MAX_RESULT_BYTES + 1024
            return tool_response(transport_backend, 'read_json',
                {'path': '/feedback.json', 'pointer': '/last_exact_scalar'}, 'exact-scalar')
        assert len(calls) == 3 + int(inspect_raw)
        assert json.loads(reply)['value'] == -0.26159802032822616
        return tool_response(transport_backend, 'submit_experiment', arguments(registry), 'submit')

    monkeypatch.setattr(provider, '_transport', transport)
    with provider.role_budget('experiment_manager', max_requests=8, timeout_seconds=300):
        result = DeepAgentsWorker(provider, transport_backend, explicit_submission=True).run(
            'experiment_manager', 'Search evidence and submit a supported experiment.',
            tmp_path/'workers', required_artifacts=['experiment.json', 'experiment-evidence.json'],
            initial_files=initial)
    assert len(calls) == result.audit['requests_used'] == 3 + int(inspect_raw)
    assert json.loads((Path(result.workspace)/'experiment-evidence.json').read_text())['parent_id'] == 'round-002'
