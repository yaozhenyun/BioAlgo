import hashlib
import json
from pathlib import Path

import pytest

from bioalgo.developer_start import developer_start_packet
from bioalgo.workers import DeepAgentsWorker
from test_analysis_submission import provider_for, tool_response


def test_index_never_executes_source_and_retains_exact_identity_and_ranges():
    source = 'raise RuntimeError("must not execute")\n\nasync def infer(x):\n    return x\n'
    packet = json.loads(developer_start_packet(source))
    assert packet['initial_sha256'] == hashlib.sha256(source.encode()).hexdigest()
    assert packet['definitions'] == [{'name': 'infer', 'kind': 'AsyncFunctionDef', 'line_start': 3, 'line_end': 4}]


def test_invalid_source_and_large_unicode_index_remain_bounded_without_fake_definitions():
    invalid = json.loads(developer_start_packet('def broken(:\n'))
    assert invalid['syntax_error']['line'] == 1 and invalid['definitions'] == []
    text = developer_start_packet('\n'.join(f'def 函数{i}(): pass' for i in range(400)), max_bytes=1500)
    assert len(text.encode()) <= 1500
    packet = json.loads(text)
    assert packet['definitions_count'] == 400
    assert 'definitions' not in packet


@pytest.mark.parametrize('backend', ['native', 'json_action'])
def test_real_worker_exposes_initial_navigation_without_extra_read_or_source_edit(tmp_path, monkeypatch, backend):
    source = 'def infer(x):\n    return x\n'
    p = provider_for(tmp_path, monkeypatch)
    calls = []
    def transport(payload):
        calls.append(payload)
        text = json.dumps(payload['input'])
        assert 'controller_developer_navigation' in text
        assert hashlib.sha256(source.encode()).hexdigest() in text
        return tool_response(backend, 'submit_candidate', {'design_content': 'Fixture preserves source; no performance claim.'}, 'submit')
    monkeypatch.setattr(p, '_transport', transport)
    with p.role_budget('developer', max_requests=4, timeout_seconds=120):
        result = DeepAgentsWorker(p, backend, explicit_submission=True).run(
            'developer', 'Submit the source fixture.', tmp_path/'workers',
            required_artifacts=['candidate.py', 'design.md'], initial_files={'candidate.py': source})
    assert len(calls) == 1
    assert (Path(result.workspace)/'candidate.py').read_text() == source
