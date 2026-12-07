"""Replay a missing knowledge document through the actual developer graph."""

import json
from pathlib import Path
import sys

import pytest

from bioalgo import knowledge_store
from bioalgo.workers import DeepAgentsWorker

RELEASES = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RELEASES / 'knowledge-v2-20261106/evidence'))
from test_knowledge import store
from test_analysis_submission import bound_tools, provider_for, tool_response


@pytest.mark.parametrize('backend', ['native', 'json_action'])
def test_missing_document_returns_tool_error_and_preserves_developer_session(
        tmp_path, monkeypatch, backend, store):
    provider = provider_for(tmp_path, monkeypatch, request_limit=4)
    calls = []

    def transport(payload):
        calls.append(payload)
        names = bound_tools(payload, backend)
        assert {'knowledge_read', 'knowledge_search', 'submit_candidate'} <= names
        evidence = json.dumps(payload['input'])
        if len(calls) == 1:
            return tool_response(backend, 'knowledge_read', {'document_id': 'demo/missing'}, 'missing')
        if len(calls) == 2:
            assert 'unknown_document_id' in evidence
            assert 'exact document_id' in evidence
            assert 'SOURCE_MARKER' not in evidence
            return tool_response(backend, 'knowledge_search', {'query': 'Poisson'}, 'search')
        if len(calls) == 3:
            assert 'demo/model' in evidence
            return tool_response(backend, 'knowledge_read', {'document_id': 'demo/model', 'max_chars': 500}, 'found')
        assert len(calls) == 4 and 'SOURCE_MARKER' in evidence
        return tool_response(backend, 'submit_candidate', {}, 'submit')

    monkeypatch.setattr(provider, '_transport', transport)
    worker = DeepAgentsWorker(provider, backend, explicit_submission=True)
    worker.knowledge_store = store
    initial = {'candidate.py': 'value = 1\n', 'design.md': 'Offline fixture draft.'}
    result = worker.run(
        'developer', 'Check the existing draft against the pinned knowledge and submit it.',
        tmp_path / 'workers', required_artifacts=list(initial), initial_files=initial,
    )
    assert result.audit['completion_basis'] == 'validated_candidate_submission'
    assert provider.request_count == 4
    assert len(list((tmp_path / 'workers').iterdir())) == 1
    assert (Path(result.workspace) / 'candidate.py').read_text() == initial['candidate.py']
    trace = json.loads((Path(result.workspace) / 'tool_audit.json').read_text())
    results = trace[-1]['tool_results']
    assert [row['status'] for row in results if row['name'] == 'knowledge_read'] == ['error', 'success']


@pytest.mark.parametrize('name,args,expected', [
    ('knowledge_read', {'document_id': 'demo/model', 'offset': 100000}, 'offset_out_of_bounds'),
    ('knowledge_search', {'query': 'Poisson', 'limit': 11}, 'invalid_limit'),
])
def test_correctable_request_remains_a_tool_error(store, name, args, expected):
    tools = {tool.name: tool for tool in knowledge_store.make_tools(store)}
    result = tools[name].invoke({'type': 'tool_call', 'name': name, 'id': 'fixture', 'args': args})
    assert result.status == 'error'
    payload = json.loads(result.content)
    assert payload['code'] == expected
    assert payload['snapshot_sha256'] == store.manifest_sha
    assert 'content' not in payload


def test_document_digest_failure_is_not_caught_as_a_query_error(store, monkeypatch):
    read = knowledge_store.make_tools(store)[1]
    monkeypatch.setattr(knowledge_store, 'sha', lambda data: '0' * 64)
    with pytest.raises(ValueError, match='Document digest differs'):
        read.invoke({'document_id': 'demo/model'})
