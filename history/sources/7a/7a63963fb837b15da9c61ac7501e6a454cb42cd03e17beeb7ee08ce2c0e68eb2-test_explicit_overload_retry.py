"""Bounded retry for the production v60 model-overload stream shape."""
import io
import json
from pathlib import Path
import runpy

import pytest

from bioalgo import provider as provider_module
from bioalgo.provider import Provider, ProviderError, retry_after_seconds

RELEASE = Path(__file__).resolve().parents[1]
OVERLOAD = {'type': 'service_unavailable_error', 'code': 'server_is_overloaded',
            'message': 'secret-fixture-message'}
REJECTED = {'type': 'invalid_request_error', 'code': 'invalid_prompt'}
QUOTA = {'type': 'insufficient_quota', 'code': 'credit_balance_exhausted'}


def event(value):
    return b'data: ' + json.dumps(value).encode() + b'\n\n'


def failure(error=OVERLOAD, *, notice=OVERLOAD):
    return (event({'type': 'response.created'})
            + event({'type': 'response.in_progress'})
            + event({'type': 'error', 'error': notice})
            + event({'type': 'response.failed', 'response': {
                'status': 'failed', 'model': 'fixture', 'error': error,
                'output': [{'type': 'function_call', 'name': 'must_not_execute', 'call_id': 'partial',
                            'arguments': '{"text":"secret-failed-response"}'}]}}))


SUCCESS = event({'type': 'response.completed', 'response': {
    'status': 'completed', 'model': 'fixture', 'output': [{'type': 'message', 'role': 'assistant',
        'content': [{'type': 'output_text', 'text': 'complete'}]}]}})


def setup_fixture(monkeypatch, path, frames, *, request_limit=20, max_retries=3, on_delay=None):
    monkeypatch.setenv('LLM_API_KEY', 'fixture-key')
    p = Provider(path/'model_requests.jsonl', request_limit=request_limit, max_retries=max_retries,
                 streaming=True, retry_stream_disconnects=False)
    pending = iter(frames)
    calls = []
    delays = []

    def open_fixture(request, timeout):
        calls.append(request.data)
        wire, hint = next(pending)
        body = io.BytesIO(wire)
        body.headers = {'Content-Type': 'text/event-stream', 'x-request-id': 'req-fixture'}
        if hint is not None:
            body.headers['Retry-After'] = hint
        return body

    def delay(seconds):
        delays.append(seconds)
        if on_delay:
            on_delay(seconds)

    monkeypatch.setattr(p._opener, 'open', open_fixture)
    monkeypatch.setattr(provider_module.random, 'random', lambda: .5)
    monkeypatch.setattr(provider_module.time, 'sleep', delay)
    return p, calls, delays


@pytest.mark.parametrize('hint, expected', [(None, 2.5), ('9', 9.), ('120', 120.)])
def test_terminal_overload_retries_once_with_original_context(tmp_path, monkeypatch, hint, expected):
    watch = runpy.run_path(str(RELEASE/'runtime_error_watch.py'))['first_error']
    seen = {}
    def during_scheduled_delay(seconds):
        assert watch(tmp_path, set(), pending_pauses=seen, now=10.) is None
        assert watch(tmp_path, set(), pending_pauses=seen, now=10. + seconds) is None
    p, calls, delays = setup_fixture(monkeypatch, tmp_path, [(failure(), hint), (SUCCESS, None)],
                                     on_delay=during_scheduled_delay)
    returned = p.request('fixture', role='code_reviewer')
    assert returned.text == 'complete' and not returned.tool_calls
    assert len(calls) == p.request_count == 2 and calls[0] == calls[1]
    assert delays == [expected]
    starts = [x for x in p.records if x['event']=='request_start']
    ends = [x for x in p.records if x['event']=='request_end']
    retry, = [x for x in p.records if x['event']=='retry_scheduled']
    assert starts[0]['logical_request_id'] == starts[1]['logical_request_id'] == retry['logical_request_id']
    assert retry['after_request_id'] == starts[0]['request_id'] != starts[1]['request_id']
    assert ends[0]['completion'] == 'received' and ends[0]['category'] == 'upstream_response_failed'
    assert ends[1]['completion'] == 'received' and ends[1]['category'] is None
    assert retry['explicit_terminal_overload_retry'] and retry['next_attempt'] == 1
    assert 'secret-' not in p.log_path.read_text()
    assert watch(tmp_path, set(), pending_pauses=seen, now=1000.) is None


def test_second_terminal_overload_is_returned_to_watcher(tmp_path, monkeypatch):
    p, calls, waits = setup_fixture(monkeypatch, tmp_path, [(failure(), None), (failure(), None)])
    with pytest.raises(ProviderError) as exc:
        p.request('fixture')
    assert exc.value.category == 'upstream_response_failed'
    assert len(calls) == 2 and len(waits) == 1
    watch = runpy.run_path(str(RELEASE/'runtime_error_watch.py'))['first_error']
    result = watch(tmp_path, set(), pending_pauses={})
    starts = [x for x in p.records if x['event']=='request_start']
    assert result['request_id'] == starts[-1]['request_id']
    assert result['category'] == 'upstream_response_failed'


@pytest.mark.parametrize('wire, hint, max_retries, limit', [
    (failure(REJECTED), None, 3, 20),
    (failure(QUOTA), None, 3, 20),
    (failure(OVERLOAD, notice=QUOTA), None, 3, 20),
    (event({'type': 'error', 'error': OVERLOAD}), None, 3, 20),
    (failure(), '121', 3, 20),
    (failure(), None, 0, 20),
    (failure(), None, 3, 1),
])
def test_denial_unknown_or_exhaustion_do_not_enter_overload_retry(tmp_path, monkeypatch,
                                                                wire, hint, max_retries, limit):
    p, calls, delays = setup_fixture(monkeypatch, tmp_path, [(wire, hint)],
                                     request_limit=limit, max_retries=max_retries)
    with pytest.raises(ProviderError):
        p.request('fixture')
    assert len(calls) == p.request_count == 1 and not delays
    assert not [x for x in p.records if x['event']=='retry_scheduled']
    assert 'one_time_overload_retry_delay_seconds' not in p.log_path.read_text()


def test_watcher_expires_an_unstarted_retry(tmp_path, monkeypatch):
    p, calls, delays = setup_fixture(monkeypatch, tmp_path, [(failure(), '9'), (SUCCESS, None)])
    p.request('fixture')
    logs = p.log_path.read_text().splitlines(keepends=True)
    before_resume = logs[:next(i for i, row in enumerate(logs)
                              if json.loads(row).get('event') == 'retry_scheduled')+1]
    p.log_path.write_text(''.join(before_resume))
    check = runpy.run_path(str(RELEASE/'runtime_error_watch.py'))['first_error']
    pending = {}
    assert check(tmp_path, set(), pending_pauses=pending, now=10.) is None
    assert check(tmp_path, set(), pending_pauses=pending, now=28.99) is None
    first = check(tmp_path, set(), pending_pauses=pending, now=29.)
    assert first['kind']=='model_error' and first['completion']=='received'
    assert first['category']=='upstream_response_failed'


def test_retry_after_parses_both_formats():
    assert retry_after_seconds(' 7 ') == 7
    assert retry_after_seconds('Mon, 23 Nov 2020 22:00:00 GMT') == 0
    assert retry_after_seconds('malformed') is None
    assert retry_after_seconds('-2') is None


def test_measured_feedback_stays_inside_development_scope():
    from bioalgo import copykat_campaign
    from bioalgo.copykat_cohort import RELATIVE_COPYKAT, cohort_policy
    guidance = runpy.run_path(str(RELEASE/'studio/planning_guidance.py'))
    source = json.loads((RELEASE/'evidence/development-negative-controls-source.json').read_text())
    assert source['morphology_kinds'] == ['synthetic_features']
    assert all(x['n'] == x['failed'] == 6 for x in source['negative_controls_by_scenario'].values())
    brief = guidance['V60_CNA_DEVELOPMENT_BRIEF']
    assert all(f"{v['max_altered_fraction']:.2%}" in brief for v in source['negative_controls_by_scenario'].values())
    with guidance['install'](copykat_campaign):
        contract = copykat_campaign.campaign_candidate_contract(cohort_policy(RELATIVE_COPYKAT), 600)
        assert contract.count(brief) == 1
        assert all(words in contract for words in ('supplied-normal-reference', 'ResNet-18/50',
                    '10% above', 'one positive-signal or callability check'))
