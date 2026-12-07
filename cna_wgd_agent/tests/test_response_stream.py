import io
import json
from pathlib import Path

import pytest
from bioalgo.provider import Provider, ProviderError, parse_response
from bioalgo.response_stream import read_response_stream, StreamProtocolError


def event(value):
    return b'data: ' + json.dumps(value).encode() + b'\r\n\r\n'


def completed():
    return {'status': 'completed', 'model': 'fixture', 'usage': {'total_tokens': 5}, 'output': [
        {'type': 'reasoning', 'id': 'reasoning', 'summary': []},
        {'type': 'function_call', 'name': 'write_file', 'call_id': 'call1',
         'arguments': json.dumps({'file_path': '/plan.json', 'content': '{}'})}]}


def test_terminal_response_retains_reasoning_tool_arguments_and_usage():
    stats = {}
    wire = b': heartbeat\r\n\r\n' + event({'type': 'response.created'})
    wire += event({'type': 'response.function_call_arguments.delta', 'delta': 'incomplete secret'})
    wire += event({'type': 'response.completed', 'response': completed()})
    response = read_response_stream(io.BytesIO(wire), stats)
    parsed = parse_response(response)
    assert parsed.output[0]['type'] == 'reasoning' and parsed.tool_calls[0]['id'] == 'call1'
    assert parsed.tool_calls[0]['args']['file_path'] == '/plan.json' and parsed.usage['total_tokens'] == 5
    assert stats['stream_events'] == 3 and 'secret' not in json.dumps(stats)


@pytest.mark.parametrize('wire', [b'', b'data: [DONE]\n\n', event({'type': 'error', 'message': 'secret'}),
                                 event({'type': 'response.completed', 'response': {'status': 'in_progress'}})])
def test_incomplete_stream_never_becomes_success(wire):
    with pytest.raises(StreamProtocolError):
        read_response_stream(io.BytesIO(wire), {})


def test_response_size_and_duration_are_bounded():
    with pytest.raises(StreamProtocolError, match='byte limit'):
        read_response_stream(io.BytesIO(b'x' * 100), {}, limit=10)
    with pytest.raises(TimeoutError):
        read_response_stream(io.BytesIO(b': ping\n\n'), {}, seconds=-1)


def test_active_generation_can_complete_after_120_seconds(monkeypatch):
    from bioalgo import response_stream
    clock = [0.0]
    monkeypatch.setattr(response_stream.time, 'monotonic', lambda: clock[0])
    class SlowStream(io.BytesIO):
        def read1(self, size=-1):
            clock[0] += 40
            # One line per network chunk; exercise the real read1 boundary.
            return super().readline(size)
    wire = event({'type': 'response.in_progress'}) + event({'type': 'response.completed', 'response': completed()})
    assert read_response_stream(SlowStream(wire), {}, seconds=300)['status'] == 'completed'
    assert clock[0] > 120
    clock[0] = 0
    stats = {}
    from bioalgo.response_stream import StreamGenerationTimeout
    with pytest.raises(StreamGenerationTimeout):
        read_response_stream(SlowStream(wire), stats, seconds=120)
    assert stats['timeout_kind'] == 'generation_deadline'


def test_generation_timeout_reaches_decoder_independently(tmp_path, monkeypatch):
    import bioalgo.provider as module
    monkeypatch.setenv('LLM_API_KEY', 'fixture-key')
    provider = Provider(timeout=120, generation_timeout=300, streaming=True)
    seen = {}
    def transport(request, timeout):
        seen['socket'] = timeout
        wire = io.BytesIO(b'')
        wire.headers = {'Content-Type': 'text/event-stream'}
        return wire
    def decode(response, stats, *, seconds, before_read, limit):
        assert limit == provider.stream_wire_limit_bytes
        seen['generation'] = seconds
        assert callable(before_read)
        return completed()
    monkeypatch.setattr(provider._opener, 'open', transport)
    monkeypatch.setattr(module, 'read_response_stream', decode)
    provider.request('fixture')
    assert seen == {'socket': 120, 'generation': 300}
    for invalid in (None, 0, -1, float('inf'), float('nan'), 601):
        with pytest.raises(ValueError):
            Provider(generation_timeout=invalid)


def test_malformed_stream_keeps_remote_completion_unknown(tmp_path, monkeypatch):
    monkeypatch.setenv('LLM_API_KEY', 'fixture-key')
    provider = Provider(tmp_path / 'ledger.jsonl', max_retries=0, streaming=True)
    def transport(request, timeout):
        wire = io.BytesIO(b'data: {malformed\n\n')
        wire.headers = {'Content-Type': 'text/event-stream'}
        return wire
    monkeypatch.setattr(provider._opener, 'open', transport)
    with pytest.raises(ProviderError) as error:
        provider.request('task')
    assert error.value.category == 'parsing'
    assert len(provider.summary()['unknown_completion']) == 1


def test_stream_provider_actual_wire_flag_and_504_headers(tmp_path, monkeypatch):
    from urllib.error import HTTPError
    monkeypatch.setenv('LLM_API_KEY', 'fixture-secret')
    provider = Provider(tmp_path / 'ledger.jsonl', max_retries=0, streaming=True)
    payloads = []
    def transport(request, timeout):
        payloads.append(json.loads(request.data))
        wire = io.BytesIO(event({'type': 'response.completed', 'response': completed()}))
        wire.headers = {'Content-Type': 'text/event-stream'}
        return wire
    monkeypatch.setattr(provider._opener, 'open', transport)
    assert provider.request('task', role='planner').tool_calls[0]['name'] == 'write_file'
    assert payloads[0]['stream'] is True
    def failure(request, timeout):
        raise HTTPError('fixture', 504, 'secret', {'x-request-id': 'req-123', 'authorization': 'fixture-secret',
                                               'server': 'nginx', 'request-id': 'fixture-secret'}, None)
    monkeypatch.setattr(provider._opener, 'open', failure)
    with pytest.raises(ProviderError) as error:
        provider.request('task')
    headers = error.value.diagnostic['transport_observation']['response_headers']
    assert headers == {'x-request-id': 'req-123', 'server': 'nginx'}
    assert 'fixture-secret' not in provider.log_path.read_text()


@pytest.mark.parametrize('additional_budget,use_remaining,reasoning_low', [(0, False, False), (4, False, False), (0, True, False), (0, False, True)])
def test_continuation_retains_prior_budget_and_stops_at_four(tmp_path, monkeypatch, additional_budget, use_remaining, reasoning_low):
    scripts = Path(__file__).resolve().parents[1] / 'scripts'
    monkeypatch.syspath_prepend(str(scripts))
    import continue_model_diagnostic as diagnostic
    from bioalgo.util import stable_hash
    monkeypatch.setenv('LLM_API_KEY', 'fixture-key')
    output = tmp_path / 'diagnostic'
    output.mkdir()
    folder = tmp_path / 'parent'
    folder.mkdir()
    provider = Provider(request_limit=0)
    config = {'budgets': {'wall_seconds': 120}}
    stages = [{'id': 'capability', 'fingerprint': stable_hash({'model': provider.model, 'endpoint': provider.base_url})}]
    monkeypatch.setattr(diagnostic, 'context', lambda: (folder, config, {}, stages, []))
    (output / 'result.json').write_text(json.dumps({'diagnostic': {'http_status': 504}}))
    (output / 'link.json').write_text(json.dumps({'parent_run': diagnostic.PARENT, 'parent_file_hashes': {}}))
    prior_count = 8 if reasoning_low else 7 if use_remaining else 4 if additional_budget else 1
    if use_remaining:
        approved = output / 'generation-timeout-300'
        approved.mkdir()
        (approved / 'link.json').write_text(json.dumps({'parent_run': diagnostic.PARENT,
            'explicit_additional_budget': 4, 'cumulative_request_limit': 8}))
    original = ''.join(json.dumps({'event': 'request_start', 'request_id': f'old-{i}', 'role': 'planner'}) + '\n'
                       for i in range(prior_count))
    (output / 'model_requests.jsonl').write_text(original)
    class FixtureWorker:
        def __init__(self, provider, *args, **kwargs):
            self.provider = provider
        def run(self, *args, **kwargs):
            for _ in range(5):
                self.provider.request('fixture')
    monkeypatch.setattr(diagnostic, 'DeepAgentsWorker', FixtureWorker)
    monkeypatch.setattr(Provider, '_transport', lambda self, payload: completed())
    assert diagnostic.continue_once(output, additional_budget, use_remaining, reasoning_low) == 2
    attempt = 'reasoning-low' if reasoning_low else 'plan-submission' if use_remaining else 'generation-timeout-300' if additional_budget else 'streaming-comparison'
    result = json.loads((output / attempt / 'result.json').read_text())
    limit = 12 if reasoning_low else 8 if use_remaining else 4 + additional_budget
    assert result['new_requests'] == limit - prior_count and result['provider']['request_count'] == limit
    assert result['provider']['unknown_completion'] == [f'old-{i}' for i in range(prior_count)]
    assert result['original_ledger_prefix_preserved'] and result['prior_diagnostic_files_unchanged']
    assert diagnostic.continue_once(output, additional_budget, use_remaining, reasoning_low) == 2
    assert len([r for r in (output / 'model_requests.jsonl').read_text().splitlines() if json.loads(r)['event'] == 'request_start']) == limit


@pytest.mark.parametrize('envelope', [
    {}, {'response': None}, {'response': 'secret-remote-body'},
    {'response': {}}, {'response': {'status': 'secret-remote-status', 'id': 'secret-id',
                                  'output': [{'text': 'secret-output'}]}},
    {'response': {'status': ['secret-status'], 'output': 'secret-output'}},
    {'response': {'status': 'in_progress', 'output': []}},
])
def test_invalid_terminal_shape_is_safe_and_never_replayed(tmp_path, monkeypatch, envelope):
    monkeypatch.setenv('LLM_API_KEY', 'fixture-key')
    provider = Provider(tmp_path / 'ledger.jsonl', max_retries=2, streaming=True)
    calls = []
    def transport(request, timeout):
        calls.append(request)
        wire = io.BytesIO(event({'type': 'response.completed', **envelope}))
        wire.headers = {'Content-Type': 'text/event-stream'}
        return wire
    monkeypatch.setattr(provider._opener, 'open', transport)
    with pytest.raises(ProviderError) as error:
        provider.request('task')
    assert error.value.category == 'protocol'
    assert len(calls) == 1 and len(provider.summary()['unknown_completion']) == 1
    records = provider.log_path.read_text()
    assert 'secret-' not in records and 'fixture-key' not in records
    assert 'terminal_envelope' in records
    stats = {}
    with pytest.raises(StreamProtocolError, match='Invalid terminal response envelope'):
        read_response_stream(io.BytesIO(event({'type': 'response.completed', **envelope})), stats)
    detail = stats['terminal_envelope_shape']
    assert detail['expected_status'] == 'completed'
    assert detail['response_present'] == ('response' in envelope)
    assert 'secret-' not in json.dumps(stats)
    if isinstance(envelope.get('response'), dict):
        assert detail['output_items'] == (len(envelope['response']['output'])
            if isinstance(envelope['response'].get('output'), list) else None)
