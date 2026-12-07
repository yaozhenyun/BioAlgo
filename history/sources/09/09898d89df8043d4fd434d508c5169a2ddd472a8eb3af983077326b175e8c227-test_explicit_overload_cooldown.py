"""Exercise the controller-bound provider with the incident's completed SSE files."""
import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from bioalgo import provider as provider_module
from bioalgo.provider import Provider, ProviderError
from bioalgo.response_stream import read_response_stream


EVIDENCE = Path(__file__).resolve().parents[1] / 'evidence'
RELAY = 'http://127.0.0.1:18765/v1'
ELSEWHERE = 'http://127.0.0.1:1/v1'


def archived(label):
    source = json.loads((EVIDENCE / 'upstream-cooldown-source.json').read_text())
    index = Path(source['source_receipt'])
    data = (index.parent / (label + '.response.sse')).read_bytes()
    assert hashlib.sha256(data).hexdigest() == json.loads(index.read_text())['requests'][label]['sha256']
    return data


def completed():
    return {'status': 'completed', 'model': 'fixture', 'usage': {'total_tokens': 5},
            'output': [{'type': 'message', 'role': 'assistant',
                        'content': [{'type': 'output_text', 'text': 'available again'}]}]}


@pytest.fixture
def clock(monkeypatch):
    elapsed = SimpleNamespace(time=0.0)
    monkeypatch.setattr(provider_module.time, 'monotonic', lambda: elapsed.time)
    monkeypatch.setattr(provider_module.time, 'sleep', lambda delay: setattr(elapsed, 'time', elapsed.time + delay))
    monkeypatch.setattr(provider_module.random, 'random', lambda: 0.5)
    return elapsed


def fixture_provider(monkeypatch, tmp_path, replies, *, endpoint=RELAY, retry_after=None):
    monkeypatch.setenv('LLM_BASE_URL', endpoint)
    monkeypatch.setenv('LLM_API_KEY', 'test-only-fixture')
    p = Provider(tmp_path / 'requests.jsonl', request_limit=None, max_retries=1,
                 streaming=True, unrestricted=True)
    replies = iter(replies)

    def transport(_):
        response = next(replies)
        if isinstance(response, bytes):
            stats = p._transport_state.stats
            if retry_after is not None:
                stats['retry_after_seconds'] = retry_after
            return read_response_stream(io.BytesIO(response), stats, seconds=60, limit=2 * 1024 * 1024)
        if response.get('status') == 'failed':
            p._transport_state.stats['last_event'] = 'response.failed'
        return response

    monkeypatch.setattr(p, '_transport', transport)
    return p


@pytest.mark.parametrize('endpoint, hint, expected', [(RELAY, None, 47.5), (RELAY, 90, 90), (ELSEWHERE, None, 2.5)])
def test_retry_waits_for_recorded_terminal_overload(monkeypatch, tmp_path, clock, endpoint, hint, expected):
    p = fixture_provider(monkeypatch, tmp_path, [archived('initial'), completed()], endpoint=endpoint, retry_after=hint)
    with p.role_budget('code_reviewer', max_requests=5, timeout_seconds=120):
        assert p.request('fixture', role='code_reviewer').text == 'available again'
    assert clock.time == expected
    starts = [x for x in p.records if x['event'] == 'request_start']
    assert len(starts) == 2 and starts[0]['logical_request_id'] == starts[1]['logical_request_id']
    retry, = (x for x in p.records if x['event'] == 'retry_scheduled')
    assert retry['explicit_terminal_overload_retry'] is True and retry['delay_seconds'] == expected


def test_two_recorded_terminal_overloads_still_stop_after_one_retry(monkeypatch, tmp_path, clock):
    p = fixture_provider(monkeypatch, tmp_path, [archived('initial'), archived('retry')])
    with p.role_budget('code_reviewer', max_requests=5, timeout_seconds=120):
        with pytest.raises(ProviderError) as caught:
            p.request('fixture', role='code_reviewer')
    assert caught.value.category == 'upstream_response_failed'
    assert p.request_count == 2
    assert clock.time == 47.5
    assert [r['completion'] for r in p.records if r['event'] == 'request_end'] == ['received', 'received']


@pytest.mark.parametrize('timeout, hint, category', [(40, None, 'upstream_response_failed'), (120, 121, 'upstream_response_failed'), (120, None, 'quota')])
def test_cooldown_never_retries_past_budget_or_for_quota(monkeypatch, tmp_path, clock, timeout, hint, category):
    failure = archived('initial')
    if category == 'quota':
        failure = {'status': 'failed', 'error': {'code': 'credit_balance_exhausted',
                                                 'type': 'insufficient_quota'}}
    p = fixture_provider(monkeypatch, tmp_path, [failure], retry_after=hint)
    with p.role_budget('code_reviewer', max_requests=5, timeout_seconds=timeout):
        with pytest.raises(ProviderError) as caught:
            p.request('fixture', role='code_reviewer')
    assert caught.value.category == category
    assert p.request_count == 1 and clock.time == 0
