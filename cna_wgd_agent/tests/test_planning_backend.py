"""Bounded manager evidence reads through the installed graph, fake API only."""
import asyncio
import hashlib
import json
from pathlib import Path

import pytest

from bioalgo.planning_backend import planning_filesystem_backend, MAX_NAVIGATION_BYTES
from bioalgo.worker_documents import make_json_read_tool
from bioalgo.workers import DeepAgentsWorker
from test_analysis_submission import provider_for, tool_response
from test_experiment_submission import output_from
from test_planning_evidence import evidence, arguments


def large_document():
    return json.dumps({'cases': [{'case_id': f'case-{i}', 'PCC': 0.1234567890123456}
                               for i in range(2500)], 'last_exact_scalar': -0.26159802032822616},
                      separators=(',', ':'))


def save(directory, initial):
    for name, content in initial.items():
        path = directory/name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding='utf-8')


@pytest.mark.parametrize('path', ['feedback.json', '/feedback.json', './feedback.json'])
def test_large_json_line_reads_return_bounded_snapshot_navigation(tmp_path, path):
    original = large_document()
    initial = {'feedback.json': original}
    save(tmp_path, initial)
    backend = planning_filesystem_backend(tmp_path, initial)
    reply = backend.read(path, offset=50, limit=5000).file_data['content']
    assert len(reply.encode()) <= MAX_NAVIGATION_BYTES
    document = json.loads(reply)
    assert document['read_file_mode'] == 'structured_json_navigation'
    assert document['next_tool'] == 'read_json'
    assert document['snapshot']['document_sha256'] == hashlib.sha256(original.encode()).hexdigest()
    assert document['snapshot']['complete'] is False
    cases = next(item for item in document['snapshot']['items'] if item['key'] == 'cases')
    assert cases['pointer'] == '/cases' and cases['value_complete'] is False
    reader = make_json_read_tool(tmp_path, initial)
    scalar = json.loads(reader.invoke({'path': '/feedback.json', 'pointer': '/cases/2499/PCC'}))
    assert scalar['value'] == 0.1234567890123456
    assert (tmp_path/'feedback.json').read_text() == original


def test_normal_source_and_small_json_reads_are_preserved(tmp_path):
    source = 'def source_only():\n    return 7\n' * 1000
    initial = {'archive.json': '[{"id":"seed"}]', 'parents/seed.py': source}
    save(tmp_path, initial)
    backend = planning_filesystem_backend(tmp_path, initial)
    assert backend.read('/archive.json').file_data['content'] == initial['archive.json']
    assert backend.read('/parents/seed.py', offset=0, limit=2).file_data['content'] == source.splitlines(True)[0] + source.splitlines(True)[1]
    with pytest.raises(ValueError, match='traversal'):
        backend.read('../outside.json')


def test_async_and_later_file_changes_cannot_replace_navigation_snapshot(tmp_path):
    initial = {'feedback.json': large_document()}
    save(tmp_path, initial)
    backend = planning_filesystem_backend(tmp_path, initial)
    before = backend.read('/feedback.json').file_data['content']
    (tmp_path/'feedback.json').write_text('{"replaced":true}')
    after = asyncio.run(backend.aread('/feedback.json')).file_data['content']
    assert after == before
    assert json.loads(after)['snapshot']['document_sha256'] == hashlib.sha256(initial['feedback.json'].encode()).hexdigest()


@pytest.mark.parametrize('transport_backend', ['native', 'json_action'])
def test_manager_graph_uses_structured_read_then_validates_exact_evidence(
        tmp_path, monkeypatch, evidence, transport_backend):
    files, archive, registry = evidence
    original = large_document()
    initial = {**files, 'archive.json': json.dumps(archive), 'feedback.json': original}
    provider = provider_for(tmp_path, monkeypatch, request_limit=8)
    calls = []

    def transport(payload):
        calls.append(payload)
        if len(calls) == 1:
            return tool_response(transport_backend, 'read_file', {'file_path': '/feedback.json'}, 'whole-json')
        reply = output_from(payload, transport_backend)[-1]
        if len(calls) == 2:
            assert 'structured_json_navigation' in reply and 'value_complete' in reply
            assert len(reply.encode()) <= MAX_NAVIGATION_BYTES + 1024
            assert 'case-2499' not in reply
            return tool_response(transport_backend, 'read_json',
                                 {'path': '/feedback.json', 'pointer': '/last_exact_scalar'}, 'exact-scalar')
        assert len(calls) == 3
        value = json.loads(reply)
        assert value['value'] == -0.26159802032822616 and value['complete'] is True
        return tool_response(transport_backend, 'submit_experiment', arguments(registry), 'submit')

    monkeypatch.setattr(provider, '_transport', transport)
    with provider.role_budget('experiment_manager', max_requests=8, timeout_seconds=300):
        result = DeepAgentsWorker(provider, transport_backend, explicit_submission=True).run(
            'experiment_manager', 'Inspect supplied facts and submit an evidenced experiment.',
            tmp_path/'workers', required_artifacts=['experiment.json', 'experiment-evidence.json'],
            initial_files=initial)
    assert len(calls) == result.audit['requests_used'] == 3
    for name, original_text in initial.items():
        assert (Path(result.workspace)/name).read_text() == original_text
    sidecar = json.loads((Path(result.workspace)/'experiment-evidence.json').read_text())
    assert sidecar['parent_id'] == 'round-002' and sidecar['target_checks'][0]['value'] is False
