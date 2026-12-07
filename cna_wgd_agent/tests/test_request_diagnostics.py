"""Offline transport faults, never live API success evidence."""
import errno
import http.client
import io
import json
import ssl
import traceback
from urllib.error import HTTPError, URLError

import pytest
from bioalgo.provider import Provider, ProviderError
from bioalgo.workers import DeepAgentsWorker


@pytest.fixture
def provider(tmp_path, monkeypatch):
    monkeypatch.setenv('LLM_API_KEY', 'private-test-key')
    monkeypatch.setenv('LLM_BASE_URL', 'https:' + '//user:password@example.org/v1?token=query-secret')
    monkeypatch.setenv('https_proxy', 'http:' + '//proxy-user:proxy-password@proxy.example:8080')
    monkeypatch.delenv('no_proxy', raising=False)
    monkeypatch.delenv('NO_PROXY', raising=False)
    return Provider(tmp_path / 'requests.jsonl', timeout=120, max_retries=0, request_limit=4)


@pytest.mark.parametrize('error,category', [
    (HTTPError('https:' + '//user:password@example.org/?q=secret', 504, 'private-test-key', {}, io.BytesIO(b'patient-secret')), 'http_error'),
    (URLError(TimeoutError(errno.ETIMEDOUT, 'private-test-key')), 'timeout'),
    (URLError(ConnectionRefusedError(errno.ECONNREFUSED, 'private-test-key')), 'network'),
    (http.client.RemoteDisconnected('private-test-key'), 'protocol'),
    (http.client.IncompleteRead(b'patient-secret', 100), 'protocol'),
    (ssl.SSLError('private-test-key'), 'tls'),
    (json.JSONDecodeError('private-test-key', 'patient-secret', 0), 'parsing'),
    (TypeError('private-test-key'), 'application'),
])
def test_distinct_safe_failures(provider, monkeypatch, error, category):
    def transport(payload):
        raise error
    monkeypatch.setattr(provider, '_transport', transport)
    inputs = [{'role': 'user', 'content': 'patient-secret'}]
    with pytest.raises(ProviderError) as caught:
        provider.request(inputs, role='planner', tools=[{'name': 'tool'}])
    failure = caught.value
    assert failure.category == category and failure.original_exception is error
    assert provider.request_count == 1
    record = provider.records[-1]['diagnostic']
    assert record['task'] == 'planning' and record['stage'] == 'plan'
    assert record['exception_classes'][0] == type(error).__name__
    assert record['request_bytes'] > 0 and record['message_count'] == record['tool_count'] == 1
    assert record['timeouts']['socket_seconds'] == 120 and not record['streaming']
    assert record['endpoint']['hostname'] == 'example.org' and record['endpoint']['path'] == '/v1'
    assert record['proxy']['selected']['hostname'] == 'proxy.example'
    safe = provider.log_path.read_text() + ''.join(traceback.format_exception(failure))
    for secret in ['private-test-key', 'patient-secret', 'password', 'query-secret', 'proxy-user']:
        assert secret not in safe
    if category == 'timeout':
        assert record['exception_classes'] == ['URLError', 'TimeoutError']
        assert errno.ETIMEDOUT in record['os_error_numbers']


def test_http_504_not_retried_and_still_unknown(provider, monkeypatch):
    provider.max_retries = 3
    def transport(payload):
        raise HTTPError('fixture', 504, 'hidden', {}, None)
    monkeypatch.setattr(provider, '_transport', transport)
    with pytest.raises(ProviderError, match='HTTP 504'):
        provider.request('fixture')
    assert provider.request_count == 1 and len(provider.summary()['unknown_completion']) == 1


def test_socket_timeout_is_propagated_to_actual_opener(provider, monkeypatch):
    observed = {}
    def open_request(request, timeout):
        observed.update(timeout=timeout, payload=json.loads(request.data))
        return io.BytesIO(json.dumps({'status': 'completed', 'output': [
            {'type': 'message', 'role': 'assistant', 'content': [{'type': 'output_text', 'text': 'done'}]}]}).encode())
    monkeypatch.setattr(provider._opener, 'open', open_request)
    assert provider.request('fixture').text == 'done'
    assert observed['timeout'] == 120 and observed['payload']['stream'] is False
    assert observed['payload']['store'] is False


def test_retry_has_one_logical_id_and_distinct_attempt_ids(provider, monkeypatch):
    provider.max_retries = 1
    def transport(payload):
        raise URLError('hidden')
    monkeypatch.setattr(provider, '_transport', transport)
    with pytest.raises(ProviderError):
        provider.request('fixture')
    starts = [r for r in provider.records if r['event'] == 'request_start']
    assert [r['attempt'] for r in starts] == [0, 1]
    assert starts[0]['logical_request_id'] == starts[1]['logical_request_id']
    assert starts[0]['request_id'] != starts[1]['request_id']


def test_worker_and_probe_do_not_hide_http_errors_with_extra_requests(provider, monkeypatch, tmp_path):
    def transport(payload):
        raise HTTPError('fixture', 504, 'hidden', {}, None)
    monkeypatch.setattr(provider, '_transport', transport)
    assert provider.capability_check()['category'] == 'http_error'
    assert provider.request_count == 1
    with pytest.raises(ProviderError, match='HTTP 504'):
        DeepAgentsWorker(provider).run('planner', 'Write plan.json', tmp_path / 'worker', required_artifacts=['plan.json'])
    assert provider.request_count == 2


def test_shared_four_request_cap(provider, monkeypatch):
    monkeypatch.setattr(provider, '_transport', lambda payload: {'status': 'completed', 'output': [
        {'type': 'function_call', 'name': 'write_file', 'call_id': 'a', 'arguments': '{}'}]})
    for _ in range(4):
        provider.request('fixture')
    with pytest.raises(ProviderError, match='budget'):
        provider.request('fixture')
    assert provider.request_count == 4
