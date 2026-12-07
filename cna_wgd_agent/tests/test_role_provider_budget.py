"""No credentials/network: test cumulative stage limits across actual provider calls."""
import io
import json
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from urllib.error import URLError

import pytest

from bioalgo.provider import Provider, ProviderError, classify_error
from bioalgo.response_stream import read_response_stream, StreamGenerationTimeout


def completed(text='ok'):
    return {'status': 'completed', 'model': 'fixture', 'usage': {'total_tokens': 5},
            'output': [{'type': 'message', 'role': 'assistant',
                        'content': [{'type': 'output_text', 'text': text}]}]}


@pytest.fixture
def clock(monkeypatch):
    import time
    now = [0.0]
    monkeypatch.setattr(time, 'monotonic', lambda: now[0])
    monkeypatch.setattr(time, 'sleep', lambda seconds: now.__setitem__(0, now[0] + seconds))
    return now


@pytest.fixture
def provider(monkeypatch, tmp_path):
    monkeypatch.setenv('LLM_API_KEY', 'fixture-not-a-real-key')
    return Provider(tmp_path / 'requests.jsonl', request_limit=None, max_retries=3,
                    streaming=True, timeout=120)


def test_role_snapshot_is_detached_read_only_observation_across_threads(provider, monkeypatch, clock):
    assert provider.role_budget_snapshot() is None
    assert provider.records == []
    monkeypatch.setattr(provider, '_transport', lambda _: completed())
    with provider.role_budget('experiment_manager', max_requests=8, timeout_seconds=60):
        provider.request('fixture')
        before=list(provider.records)
        with ThreadPoolExecutor(max_workers=2) as executor:
            snapshots=list(executor.map(lambda _:provider.role_budget_snapshot(),range(2)))
        assert all(s['requests']==1 and s['max_requests']==8 for s in snapshots)
        assert all(s['role']=='experiment_manager' and s['remaining_seconds']==60 for s in snapshots)
        snapshots[0]['requests']=999
        snapshots[0]['max_requests']=999
        assert snapshots[1]['requests']==provider.role_budget_snapshot()['requests']==1
        assert provider.role_budget_snapshot()['max_requests']==8
        assert provider.records == before
    assert provider.role_budget_snapshot() is None
    assert provider.request_count == 1


def test_snapshot_of_exhausted_requests_neither_raises_nor_replenishes_budget(provider, monkeypatch):
    monkeypatch.setattr(provider, '_transport', lambda _: completed())
    with provider.role_budget('experiment_manager', max_requests=1, timeout_seconds=60):
        provider.request('last permitted request')
        before=list(provider.records)
        snapshot=provider.role_budget_snapshot()
        assert snapshot['max_requests']-snapshot['requests']==0
        assert provider.records == before
        with pytest.raises(ProviderError,match='role_request_limit'):
            provider.request('still forbidden')
    assert provider.request_count == 1


def test_expired_time_budget_remains_inspectable_and_exit_still_enforces_it(provider, clock):
    with pytest.raises(ProviderError,match='role_deadline'):
        with provider.role_budget('experiment_manager', max_requests=8, timeout_seconds=60):
            clock[0]+=61
            before=list(provider.records)
            snapshot=provider.role_budget_snapshot()
            assert snapshot['remaining_seconds']==0 and snapshot['elapsed_seconds']==61
            assert snapshot['requests']==0
            assert provider.records == before
    assert provider.role_budget_snapshot() is None
    assert provider.request_count == 0


def test_role_attempt_count_survives_outer_session_retries_and_scope_reset(provider, monkeypatch):
    monkeypatch.setattr(provider, '_transport', lambda payload: {'status': 'incomplete'})
    with provider.role_budget('developer', max_requests=2, timeout_seconds=60) as budget:
        for _ in range(2):
            with pytest.raises(ProviderError) as failure:
                provider.request('fresh outer session', role='developer')
            assert failure.value.category == 'model_output'
        with pytest.raises(ProviderError) as failure:
            provider.request('third session must not send', role='developer')
        assert failure.value.category == 'role_request_limit'
        assert budget.requests == provider.request_count == 2
    monkeypatch.setattr(provider, '_transport', lambda payload: completed())
    with provider.role_budget('reviewer', max_requests=1, timeout_seconds=60):
        assert provider.request('next role').text == 'ok'
    assert provider.request_limit is None and provider.request_count == 3
    assert provider.summary()['unknown_completion'] == []
    assert provider.summary()['reported_token_usage'] == {'total_tokens': 5}


def test_failed_physical_attempts_use_role_allowance_and_preserve_unknowns(provider, monkeypatch, clock):
    def fail(payload):
        raise URLError('never log this remote detail')
    monkeypatch.setattr(provider, '_transport', fail)
    with pytest.raises(ProviderError) as failure:
        with provider.role_budget('developer', max_requests=2, timeout_seconds=60):
            provider.request('network retry')
    assert failure.value.category == 'role_request_limit'
    assert provider.request_count == 2
    assert len(provider.summary()['unknown_completion']) == 2
    assert len([r for r in provider.records if r['event'] == 'retry_scheduled']) == 1
    restarted = Provider(provider.log_path, request_limit=None)
    assert restarted.request_count == 2
    assert restarted.summary()['unknown_completion'] == provider.summary()['unknown_completion']
    assert 'never log this remote detail' not in provider.log_path.read_text()


def test_no_request_starts_after_time_spent_in_prior_tools(provider, monkeypatch, clock):
    monkeypatch.setattr(provider, '_transport', lambda payload: completed())
    with pytest.raises(ProviderError) as failure:
        with provider.role_budget('developer', max_requests=5, timeout_seconds=10):
            provider.request('first')
            clock[0] += 10
            provider.request('would exceed deadline')
    assert failure.value.category == 'role_deadline'
    assert provider.request_count == 1
    assert provider.summary()['unknown_completion'] == []


def test_role_context_checks_tools_time_even_without_another_model_call(provider, clock):
    with pytest.raises(ProviderError) as failure:
        with provider.role_budget('developer', max_requests=5, timeout_seconds=10):
            clock[0] += 11
    assert failure.value.category == 'role_deadline'
    assert provider.request_count == 0
    assert provider.records[-1]['outcome'] == 'role_deadline'
    assert provider._role_budget is None


def test_late_received_response_is_not_executable_but_usage_is_retained(provider, monkeypatch, clock):
    def slow(payload):
        clock[0] += 11
        return completed()
    monkeypatch.setattr(provider, '_transport', slow)
    with pytest.raises(ProviderError) as failure:
        with provider.role_budget('developer', max_requests=5, timeout_seconds=10):
            provider.request('slow completed response')
    assert failure.value.category == 'role_deadline'
    ends = [r for r in provider.records if r['event'] == 'request_end']
    assert len(ends) == 1 and ends[0]['completion'] == 'received'
    assert provider.summary()['reported_token_usage'] == {'total_tokens': 5}
    assert provider.summary()['unknown_completion'] == []


def test_retry_backoff_does_not_exceed_remaining_role_budget(provider, monkeypatch, clock):
    def fail(payload):
        raise URLError('fixture')
    monkeypatch.setattr(provider, '_transport', fail)
    with pytest.raises(ProviderError) as failure:
        with provider.role_budget('developer', max_requests=5, timeout_seconds=0.1):
            provider.request('failed')
    assert failure.value.category == 'role_deadline'
    assert provider.request_count == 1 and clock[0] == 0
    assert not any(r['event'] == 'retry_scheduled' for r in provider.records)
    assert len(provider.summary()['unknown_completion']) == 1


def test_graph_threads_share_one_scope_without_threadlocal_allowance(provider, monkeypatch):
    monkeypatch.setattr(provider, '_transport', lambda payload: completed())
    with provider.role_budget('developer', max_requests=2, timeout_seconds=60):
        with ThreadPoolExecutor(max_workers=2) as executor:
            assert [f.result().text for f in [executor.submit(provider.request, str(i)) for i in range(2)]] == ['ok', 'ok']
        with pytest.raises(ProviderError, match='role_request_limit'):
            provider.request('not allowed')
        with pytest.raises(ValueError, match='active role budget'):
            with provider.role_budget('another scope', max_requests=20, timeout_seconds=60):
                pass
    assert provider.request_count == 2


def test_actual_deepagents_graph_propagates_budget_and_does_not_submit_partial_work(provider, monkeypatch, tmp_path):
    from bioalgo.workers import DeepAgentsWorker
    calls = iter([
        ('write_file', {'file_path': '/candidate.py', 'content': 'value = 1\n'}),
        ('read_file', {'file_path': '/candidate.py'}),
    ])
    def transport(payload):
        name, arguments = next(calls)
        return {'status': 'completed', 'output': [{'type': 'function_call', 'name': name,
                'call_id': 'call-' + name, 'arguments': json.dumps(arguments)}]}
    monkeypatch.setattr(provider, '_transport', transport)
    with pytest.raises(ProviderError) as failure:
        with provider.role_budget('developer', max_requests=2, timeout_seconds=60):
            DeepAgentsWorker(provider, backend='native').run('developer', 'Protocol fixture',
                tmp_path / 'worker', required_artifacts=['candidate.py'])
    assert failure.value.category == 'role_request_limit'
    assert provider.request_count == 2
    assert provider.records[-1]['outcome'] == 'role_request_limit'


def test_existing_campaign_limit_still_applies_inside_role_scope(provider, monkeypatch):
    provider.request_limit = 0
    monkeypatch.setattr(provider, '_transport', lambda _: pytest.fail('No request authorized'))
    with provider.role_budget('developer', max_requests=2, timeout_seconds=60) as budget:
        with pytest.raises(ProviderError) as failure:
            provider.request('fixture')
        assert failure.value.category == 'budget'
        assert budget.requests == provider.request_count == 0


@pytest.mark.parametrize('max_requests,seconds', [(0, 60), (True, 60), (None, 60),
                                                 (3, 0), (3, True), (3, float('inf')), (3, float('nan'))])
def test_invalid_role_limits_rejected_without_requests(provider, max_requests, seconds):
    with pytest.raises(ValueError):
        with provider.role_budget('developer', max_requests=max_requests, timeout_seconds=seconds):
            pass
    assert provider.request_count == 0


def test_role_deadline_category_survives_original_timeout_chain():
    failure = ProviderError('role_deadline', 'fixture', original_exception=TimeoutError())
    assert classify_error(failure, 'transport') == 'role_deadline'
    assert classify_error(ProviderError('network', 'fixture', original_exception=TimeoutError()), 'transport') == 'timeout'


def test_real_transport_applies_remaining_timeout_to_connect_and_body(provider, monkeypatch, clock):
    observed = {'open': [], 'read': []}
    wire = b'data: ' + json.dumps({'type': 'response.completed', 'response': completed()}).encode() + b'\n\n'
    class Stream(io.BytesIO):
        def read1(self, size=-1):
            clock[0] += 1
            return super().read1(min(11, size))
    def open_response(request, timeout):
        observed['open'].append(timeout)
        clock[0] += 2
        stream = Stream(wire)
        stream.headers = {'Content-Type': 'text/event-stream'}
        stream.fp = SimpleNamespace(raw=SimpleNamespace(_sock=SimpleNamespace(settimeout=observed['read'].append)))
        return stream
    monkeypatch.setattr(provider._opener, 'open', open_response)
    with provider.role_budget('developer', max_requests=1, timeout_seconds=60):
        assert provider.request('chunked fixture').text == 'ok'
    assert observed['open'] == [60]
    assert observed['read'][0] == 58
    assert observed['read'][-1] < observed['read'][0]
    end = next(r for r in provider.records if r['event'] == 'request_end')
    assert end['diagnostic']['transport_observation']['read_socket_timeout_applied'] is True


def test_stream_socket_expiry_is_role_deadline_without_retry(provider, monkeypatch, clock):
    timeouts = []
    class Stream(io.BytesIO):
        def read1(self, size=-1):
            clock[0] += timeouts[-1]
            raise TimeoutError('fixture')
    def open_response(request, timeout):
        clock[0] += 2
        stream = Stream()
        stream.headers = {'Content-Type': 'text/event-stream'}
        stream.fp = SimpleNamespace(raw=SimpleNamespace(_sock=SimpleNamespace(settimeout=timeouts.append)))
        return stream
    monkeypatch.setattr(provider._opener, 'open', open_response)
    with pytest.raises(ProviderError) as failure:
        with provider.role_budget('developer', max_requests=5, timeout_seconds=5):
            provider.request('fixture')
    assert failure.value.category == 'role_deadline'
    assert timeouts == [3]
    assert provider.request_count == 1
    assert len(provider.summary()['unknown_completion']) == 1
    assert not any(r['event'] == 'retry_scheduled' for r in provider.records)


def test_newline_free_sse_is_checked_between_chunks(clock):
    class Dribble:
        calls = 0
        def read1(self, size):
            assert size <= 65536
            self.calls += 1
            clock[0] += 2
            return b'data: ' if self.calls == 1 else b'x'
        def readline(self, size):
            raise AssertionError('Buffered readline must not be used')
    stream = Dribble()
    stats = {}
    with pytest.raises(StreamGenerationTimeout):
        read_response_stream(stream, stats, seconds=3)
    assert stream.calls == 2
    assert stats['timeout_kind'] == 'generation_deadline'


def test_multiline_sse_utf8_and_blank_boundaries_survive_single_byte_chunks():
    raw = json.dumps({'type': 'response.completed', 'response': completed('中文')}, ensure_ascii=False)
    wire = b': heartbeat\r\n\r\n' + ('data: ' + raw[:1] + '\r\ndata: ' + raw[1:] + '\r\n\r\n').encode()
    class TinyStream(io.BytesIO):
        def read1(self, size=-1):
            return super().read1(min(1, size))
    stats = {}
    assert read_response_stream(TinyStream(wire), stats) == completed('中文')
    assert stats['stream_events'] == 1


def test_nonstream_body_reads_are_also_limited_by_role_clock(provider, monkeypatch, clock):
    provider.streaming = False
    timeouts = []
    class Stream(io.BytesIO):
        def read1(self, size=-1):
            clock[0] += timeouts[-1]
            raise TimeoutError('fixture')
    def open_response(request, timeout):
        stream = Stream()
        stream.headers = {'Content-Type': 'application/json'}
        stream.fp = SimpleNamespace(raw=SimpleNamespace(_sock=SimpleNamespace(settimeout=timeouts.append)))
        return stream
    monkeypatch.setattr(provider._opener, 'open', open_response)
    with pytest.raises(ProviderError) as failure:
        with provider.role_budget('developer', max_requests=5, timeout_seconds=5):
            provider.request('fixture')
    assert failure.value.category == 'role_deadline'
    assert timeouts == [5]
    assert len(provider.summary()['unknown_completion']) == 1
