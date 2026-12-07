"""Regression for the observed SSE quota rejection; all transports are offline fixtures."""
import importlib.util
import io
import json
from pathlib import Path

import pytest

from bioalgo.provider import Provider, ProviderError
from bioalgo.response_stream import read_response_stream, StreamProtocolError

R = Path(__file__).resolve().parents[1]
E = R / 'evidence'
OBSERVED = json.loads((E / 'observed-api-credit-failure.json').read_text())
LIVE_ERROR = OBSERVED['outcome']['error_events'][0]
QUOTA = {'type': 'insufficient_quota', 'code': 'credit_balance_exhausted',
         'message': 'secret-remote-message', 'param': 'secret-remote-param'}


def event(obj):
    return b'data: ' + json.dumps(obj).encode() + b'\n\n'


def failed(error=QUOTA):
    result = {'status': 'failed', 'model': 'fixture', 'output': [],
              'error': error, 'usage': None}
    return {'type': 'response.failed', 'response': result}


def stream(error=LIVE_ERROR, terminal=None):
    return (event({'type': 'response.created', 'response': {'status': 'in_progress'}})
            + event({'type': 'response.in_progress'})
            + event(error) + event(failed() if terminal is None else terminal))


def provider(tmp_path, monkeypatch, wire, *, retries=3, streaming=True):
    monkeypatch.setenv('LLM_API_KEY', 'secret-api-key')
    p = Provider(tmp_path / 'ledger.jsonl', request_limit=20, max_retries=retries,
                 streaming=streaming, retry_stream_disconnects=True)
    calls = []

    def open_fixture(request, timeout):
        calls.append(request)
        body = io.BytesIO(wire)
        body.headers = {'Content-Type': 'text/event-stream' if streaming else 'application/json',
                        'x-request-id': 'req-fixture'}
        return body

    monkeypatch.setattr(p._opener, 'open', open_fixture)
    return p, calls


def test_exact_observed_error_is_followed_through_to_failed_terminal():
    assert LIVE_ERROR['error']['code'] == 'credit_balance_exhausted'
    assert OBSERVED['outcome']['diagnostic']['transport_observation']['last_event'] == 'response.failed'
    stats = {}
    result = read_response_stream(io.BytesIO(stream()), stats)
    assert result['status'] == 'failed'
    assert stats['stream_events'] == 4
    assert stats['terminal_response_status'] == 'failed'
    assert stats['remote_api_error']['code'] == 'credit_balance_exhausted'
    assert stats['api_quota_exhausted'] is True
    assert 'secret-' not in json.dumps(stats)


def test_old_decoder_counterfactual_aborts_before_terminal():
    old = OBSERVED['source']
    source_record = json.loads((Path(old) / 'preparation.json').read_text())
    assert source_record['original_invocation'] == OBSERVED['original_invocation']
    old_path = R.parent / 'cna-wgd-budgets-20261109-r1/transport/response_stream.py'
    spec = importlib.util.spec_from_file_location('historical_stream_fixture', old_path)
    previous = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(previous)
    stats = {}
    with pytest.raises(previous.StreamProtocolError, match='Remote stream error'):
        previous.read_response_stream(io.BytesIO(stream()), stats)
    assert stats['last_event'] == 'error' and stats['stream_events'] == 3
    assert 'credit_balance_exhausted' not in json.dumps(stats)


@pytest.mark.parametrize('error', [
    LIVE_ERROR,
    {'type': 'error', 'code': 'credit_balance_exhausted', 'message': 'secret-message', 'param': None},
    {'type': 'error', 'error': {'type': 'insufficient_quota', 'code': None, 'message': 'secret-message'}},
    {'type': 'error', 'error': {'code': 'insufficient_quota'}},
])
def test_failed_quota_is_received_once_and_does_not_retry(tmp_path, monkeypatch, error):
    p, calls = provider(tmp_path, monkeypatch, stream(error, failed(None)))
    with pytest.raises(ProviderError) as caught:
        p.request('fixture', role='code_reviewer')
    assert caught.value.category == 'quota'
    assert 'restore API availability' in str(caught.value)
    assert len(calls) == p.request_count == 1
    assert p.summary()['unknown_completion'] == []
    end = [r for r in p.records if r['event'] == 'request_end'][0]
    assert end['completion'] == 'received'
    assert end['diagnostic']['transport_observation']['terminal_response_status'] == 'failed'
    assert not [r for r in p.records if r['event'] == 'retry_scheduled']
    assert 'secret-' not in p.log_path.read_text()


@pytest.mark.parametrize('streaming', [True, False])
def test_failed_terminal_alone_recognizes_quota(tmp_path, monkeypatch, streaming):
    value = failed()
    wire = event(value) if streaming else json.dumps(value['response']).encode()
    p, calls = provider(tmp_path, monkeypatch, wire, streaming=streaming)
    with pytest.raises(ProviderError) as caught:
        p.request('fixture')
    assert caught.value.category == 'quota'
    assert p.summary()['unknown_completion'] == [] and len(calls) == 1
    assert 'credit_balance_exhausted' in p.log_path.read_text()
    assert 'secret-' not in p.log_path.read_text()


@pytest.mark.parametrize('ending', [b'', b'data: [DONE]\n\n',
    event({'type': 'response.failed', 'response': {'status': 'in_progress'}})])
def test_quota_without_valid_terminal_stays_unknown_and_never_retries(tmp_path, monkeypatch, ending):
    p, calls = provider(tmp_path, monkeypatch, event(LIVE_ERROR) + ending)
    with pytest.raises(ProviderError):
        p.request('fixture')
    assert len(calls) == p.request_count == 1
    assert len(p.summary()['unknown_completion']) == 1
    assert not [r for r in p.records if r['event'] == 'retry_scheduled']
    assert 'credit_balance_exhausted' in p.log_path.read_text()


def test_quota_read_timeout_stays_unknown_without_retry(tmp_path, monkeypatch):
    p, calls = provider(tmp_path, monkeypatch, b'')
    class TimeoutAfterError(io.BytesIO):
        def read1(self, size=-1):
            raw = super().read1(size)
            if not raw:
                raise TimeoutError('secret-timeout-detail')
            return raw
    def open_fixture(request, timeout):
        calls.append(request)
        body = TimeoutAfterError(event(LIVE_ERROR))
        body.headers = {'Content-Type': 'text/event-stream'}
        return body
    monkeypatch.setattr(p._opener, 'open', open_fixture)
    with pytest.raises(ProviderError) as caught:
        p.request('fixture')
    assert caught.value.category == 'timeout'
    assert len(calls) == 1 and len(p.summary()['unknown_completion']) == 1
    assert 'secret-' not in p.log_path.read_text()


@pytest.mark.parametrize('error', [None, [], 'secret-string',
    {'code': ['secret-list'], 'type': {'secret-key': 'value'}, 'message': ['secret-list']},
    {'code': 'secret-code', 'type': 'secret-type', 'message': 'secret-message', 'param': 'secret-param'}])
def test_unknown_error_shape_is_not_promoted_to_quota(tmp_path, monkeypatch, error):
    p, calls = provider(tmp_path, monkeypatch, event(failed(error)))
    with pytest.raises(ProviderError) as caught:
        p.request('fixture')
    assert caught.value.category == 'upstream_response_failed'
    assert len(calls) == 1 and p.summary()['unknown_completion'] == []
    assert 'secret-' not in p.log_path.read_text()


@pytest.mark.parametrize('status', ['completed', 'incomplete'])
def test_error_then_nonfailed_terminal_never_executes_output(tmp_path, monkeypatch, status):
    terminal = {'type': 'response.' + status, 'response': {'status': status, 'output': [
        {'type': 'function_call', 'name': 'write_file', 'call_id': 'bad',
         'arguments': '{"file_path":"/candidate.py","content":"secret-output"}'}]}}
    p, calls = provider(tmp_path, monkeypatch, stream(LIVE_ERROR, terminal))
    with pytest.raises(ProviderError) as caught:
        p.request('fixture')
    assert len(calls) == 1 and caught.value.category == ('protocol' if status == 'completed' else 'model_output')
    assert 'secret-' not in p.log_path.read_text()


def test_success_without_error_keeps_exact_completed_actions(tmp_path, monkeypatch):
    terminal = {'type': 'response.completed', 'response': {'status': 'completed',
        'model': 'fixture', 'output': [{'type': 'function_call', 'name': 'read_file',
        'call_id': 'call1', 'arguments': '{"file_path":"/candidate.py"}'}]}}
    p, calls = provider(tmp_path, monkeypatch, event(terminal))
    result = p.request('fixture')
    assert result.tool_calls[0]['args'] == {'file_path': '/candidate.py'}
    assert p.summary()['unknown_completion'] == [] and len(calls) == 1


def test_previous_unknown_completions_are_never_reclassified(tmp_path, monkeypatch):
    historical = [
        {'event': 'request_start', 'request_id': 'historical1', 'role': 'code_reviewer'},
        {'event': 'request_end', 'request_id': 'historical1', 'completion': 'unknown'},
        {'event': 'request_start', 'request_id': 'historical2', 'role': 'code_reviewer'},
        {'event': 'request_end', 'request_id': 'historical2', 'completion': 'unknown'},
    ]
    original = ''.join(json.dumps(row) + '\n' for row in historical)
    (tmp_path / 'ledger.jsonl').write_text(original)
    p, calls = provider(tmp_path, monkeypatch, stream())
    with pytest.raises(ProviderError) as caught:
        p.request('fixture')
    assert caught.value.category == 'quota'
    assert p.summary()['unknown_completion'] == ['historical1', 'historical2']
    assert p.log_path.read_text().startswith(original) and len(calls) == 1


@pytest.mark.parametrize('backend', ['native', 'json_action'])
def test_real_reviewer_worker_stops_without_tool_execution(tmp_path, monkeypatch, backend):
    from bioalgo.workers import DeepAgentsWorker
    p, calls = provider(tmp_path, monkeypatch, stream())
    worker = DeepAgentsWorker(p, backend, explicit_submission=True)
    with pytest.raises(ProviderError) as caught:
        worker.run('code_reviewer', 'Review the retained untested candidate.', tmp_path/'work',
                   required_artifacts=['review.json'],
                   initial_files={'candidate.py': 'import numpy as np\n', 'design.md': 'Fixture only.',
                                  'experiment.json': '{}'})
    assert caught.value.category == 'quota'
    assert len(calls) == 1 and p.summary()['unknown_completion'] == []
    assert not list((tmp_path/'work').rglob('review.json'))
    for pth in (tmp_path/'work').rglob('candidate.py'):
        assert pth.read_text() == 'import numpy as np\n'


def test_nonquota_error_disconnect_never_retries(tmp_path, monkeypatch):
    wire = event({'type': 'error', 'message': 'secret-detail'})
    p, calls = provider(tmp_path, monkeypatch, wire, retries=3)
    with pytest.raises(ProviderError) as caught:
        p.request('fixture')
    assert caught.value.category == 'protocol' and len(calls) == 1
    assert len(p.summary()['unknown_completion']) == 1
    assert 'secret-' not in p.log_path.read_text()

@pytest.mark.parametrize('reset', [ConnectionResetError(), __import__('http.client', fromlist=['IncompleteRead']).IncompleteRead(b''),
                                  __import__('http.client', fromlist=['RemoteDisconnected']).RemoteDisconnected()])
def test_nonquota_error_then_connection_reset_never_retries(tmp_path, monkeypatch, reset):
    p, calls = provider(tmp_path, monkeypatch, b'')
    class ResetAfterError(io.BytesIO):
        def read1(self, size=-1):
            raw = super().read1(size)
            if not raw:
                raise reset
            return raw
    def open_fixture(request, timeout):
        calls.append(request)
        body = ResetAfterError(event({'type': 'error', 'message': 'secret-detail'}))
        body.headers = {'Content-Type': 'text/event-stream'}
        return body
    monkeypatch.setattr(p._opener, 'open', open_fixture)
    with pytest.raises(ProviderError) as caught:
        p.request('fixture')
    assert caught.value.category == 'protocol' and len(calls) == 1
    assert len(p.summary()['unknown_completion']) == 1
    assert 'secret-' not in p.log_path.read_text()
