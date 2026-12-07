import json
from pathlib import Path
import pytest
from bioalgo.feedback_paging import feedback_initial_files, restore_feedback, MARKER


@pytest.mark.parametrize('document', [
    {'gates': {'passed': False}, 'rows': list(range(20000))},
    {'nested': [{'a/b~c': '诊断🙂' * 30000, 'empty': [], 'nil': None}]},
    {'large': [{'PCC': i / 30000, 'unknown': None, 'failed': False} for i in range(5000)]},
    {'small': [0, None, True, {}, [], '']},
])
def test_lossless_bounded_pages(document):
    files = feedback_initial_files(document, max_bytes=3000)
    assert all(len(text.encode('utf-8')) <= 3000 for text in files.values())
    assert restore_feedback(files) == document
    assert files == feedback_initial_files(document, max_bytes=3000)


def test_tampered_page_rejected():
    files = feedback_initial_files({'rows': list(range(10000))}, max_bytes=3000)
    page = next(name for name in files if '.part-' in name)
    files[page] += ' '
    with pytest.raises(ValueError, match='hash mismatch'):
        restore_feedback(files)


def test_reserved_marker_rejected():
    with pytest.raises(ValueError, match='Reserved'):
        feedback_initial_files({'nested': {MARKER: {}}})


@pytest.mark.parametrize('backend', ['native', 'json_action'])
@pytest.mark.parametrize('name', ['feedback.json', 'parent_feedback.json', 'archive.json'])
def test_analyst_can_follow_pages_with_real_read_tool(tmp_path, monkeypatch, backend, name):
    from bioalgo.workers import DeepAgentsWorker
    from test_analysis_submission import provider_for, tool_response
    provider = provider_for(tmp_path, monkeypatch)
    marker = 'MEASURED_PAGE_VALUE_731'
    document = {'payload': {'sentinel': marker, 'rows': list(range(3000))}}
    files = feedback_initial_files(document, name, max_bytes=3000)
    root = json.loads(files[name])
    page = root['payload'][MARKER]['file']
    calls = []

    def transport(payload):
        calls.append(payload)
        if len(calls) == 1:
            return tool_response(backend, 'read_json', {'path': name, 'pointer': '/payload'}, 'root')
        if len(calls) == 2:
            assert page in json.dumps(payload['input'])
            return tool_response(backend, 'read_json', {'path': page, 'pointer': '/sentinel'}, 'page')
        assert marker in json.dumps(payload['input'])
        return tool_response(backend, 'submit_analysis', {'content': 'Observed ' + marker}, 'submit')

    monkeypatch.setattr(provider, '_transport', transport)
    with provider.role_budget('performance_analyst', max_requests=5, timeout_seconds=120):
        result = DeepAgentsWorker(provider, backend, explicit_submission=True).run(
            'performance_analyst', 'Read the supplied evidence pages and submit analysis.', tmp_path / 'worker',
            required_artifacts=['analysis.md'], initial_files=files)
    assert len(calls) == 3
    assert (Path(result.workspace) / 'analysis.md').read_text() == 'Observed ' + marker
    assert restore_feedback({path: (Path(result.workspace) / path).read_text() for path in files}, name) == document


def test_oversized_archive_list_keeps_every_candidate_and_measurement():
    document = [
        {'id': f'round-{i:03d}', 'parent_id': 'seed', 'correctness': 'failed',
         'summary': {'failed_gate': False, 'observations': ['准确性🙂', None, i] * 15000}}
        for i in range(5)
    ]
    files = feedback_initial_files(document, 'archive.json')
    assert len(files) > 1
    assert all(len(text.encode('utf-8')) <= 220000 for text in files.values())
    assert restore_feedback(files, 'archive.json') == document

