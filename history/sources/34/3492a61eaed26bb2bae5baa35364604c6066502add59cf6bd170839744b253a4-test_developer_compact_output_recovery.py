"""Replay the captured developer output limit through the provider and observer."""
import hashlib
import io
import json
from pathlib import Path
import runpy

import pytest

from bioalgo import provider as provider_module
from bioalgo.provider import Provider, ProviderError
from bioalgo.response_stream import read_response_stream


RELEASE = Path(__file__).resolve().parents[1]


@pytest.fixture(scope='module')
def original():
    index = json.loads((RELEASE/'evidence/developer-output-source.json').read_text())
    receipt_path = Path(index['incident_receipt'])
    receipt = json.loads(receipt_path.read_text())
    response = (receipt_path.parent/'original.response.sse').read_bytes()
    assert len(response) == receipt['bytes'] == 9308301
    assert hashlib.sha256(response).hexdigest() == receipt['sha256']
    return response


def completed_action():
    return {'status': 'completed', 'model': 'fixture', 'usage': {'total_tokens': 5},
            'output': [{'type': 'message', 'role': 'assistant', 'content': [
                {'type': 'output_text', 'text': '{"tool":"edit_file","arguments":{"file_path":"/candidate.py","old_string":"x = 0","new_string":"x = 1"}}'}
            ]}]}


def upstream(monkeypatch, tmp_path, original, *, repeat=False, cap=32768, quota=False):
    monkeypatch.setenv('LLM_BASE_URL', 'http://127.0.0.1:18765/v1')
    monkeypatch.setenv('LLM_API_KEY', 'test-only')
    monkeypatch.setattr(provider_module.time, 'sleep', lambda _: None)
    p = Provider(tmp_path/'model_requests.jsonl', request_limit=None, max_retries=1,
                 max_output_tokens=cap, streaming=True, unrestricted=True)
    payloads = []

    def send(payload):
        payloads.append(payload)
        if len(payloads) == 2 and not repeat:
            return completed_action()
        stats = p._transport_state.stats
        result = read_response_stream(io.BytesIO(original), stats, seconds=60,
                                      limit=16 * 1024 * 1024, event_limit=None)
        if quota:
            stats['api_quota_exhausted'] = True
        return result

    monkeypatch.setattr(p, '_transport', send)
    return p, payloads


def test_developer_output_limit_retries_same_logical_request_with_focused_edit(monkeypatch, tmp_path, original):
    p, payloads = upstream(monkeypatch, tmp_path, original)
    with p.role_budget('developer', max_requests=3, timeout_seconds=120):
        result = p.request('Existing workspace: /candidate.py contains x = 0', role='developer',
                           instructions='Preserve scientific controls')
    assert json.loads(result.text)['tool'] == 'edit_file'
    first, corrected = payloads
    assert corrected['input'] == first['input']
    assert corrected['max_output_tokens'] == first['max_output_tokens'] == 32768
    assert 'Preserve scientific controls' in corrected['instructions']
    assert 'Do not replace an entire file' in corrected['instructions']
    starts = [row for row in p.records if row['event'] == 'request_start']
    initial, followup = starts
    assert initial['logical_request_id'] == followup['logical_request_id']
    assert initial['role_budget']['id'] == followup['role_budget']['id']
    assert initial['role_budget']['requests'] == 1 and followup['role_budget']['requests'] == 2
    end = next(row for row in p.records if row['event'] == 'request_end')
    assert end['completion'] == 'received' and end['diagnostic']['one_time_developer_output_retry_cap'] == 32768
    confirmed = runpy.run_path(str(RELEASE/'runtime_error_watch.py'))['first_error']
    assert confirmed(tmp_path, set(), pending_pauses={}) is None


def test_observer_stops_only_after_compact_developer_retry_fails(monkeypatch, tmp_path, original):
    p, payloads = upstream(monkeypatch, tmp_path, original, repeat=True)
    with p.role_budget('developer', max_requests=3, timeout_seconds=120):
        with pytest.raises(ProviderError, match='model request failed|Model request failed'):
            p.request('fixture', role='developer')
    assert len(payloads) == 2
    watcher = runpy.run_path(str(RELEASE/'runtime_error_watch.py'))['first_error']
    rows = p.records
    ends = [row for row in rows if row['event'] == 'request_end']
    assert len(ends) == 2
    trigger = watcher(tmp_path, set(), pending_pauses={})
    assert trigger['request_id'] == ends[-1]['request_id']
    assert trigger['category'] == 'model_output' and trigger['completion'] == 'received'
    log = tmp_path/'model_requests.jsonl'
    index = rows.index(ends[0])
    log.write_text('\n'.join(json.dumps(row) for row in rows[:index + 1]) + '\n')
    pending = {}
    assert watcher(tmp_path, set(), pending_pauses=pending, now=10) is None
    assert watcher(tmp_path, set(), pending_pauses=pending, now=21)['request_id'] == ends[0]['request_id']


@pytest.mark.parametrize('cap,requests,quota', [(32768, 1, False), (24576, 3, False), (32768, 3, True)])
def test_developer_recovery_does_not_extend_other_caps_or_quota(monkeypatch, tmp_path, original, cap, requests, quota):
    p, payloads = upstream(monkeypatch, tmp_path, original, cap=cap, quota=quota)
    with p.role_budget('developer', max_requests=requests, timeout_seconds=120):
        with pytest.raises(ProviderError):
            p.request('fixture', role='developer')
    assert len(payloads) == 1
    assert not any(row.get('explicit_developer_output_retry') for row in p.records)
