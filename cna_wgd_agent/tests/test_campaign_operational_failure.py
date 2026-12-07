"""Operational failure is not a measured candidate or another research budget.

Offline controller fixtures and bounded synthetic SSE only; no network/Docker.
"""
import io
import json

import pytest

from bioalgo import copykat_campaign as campaign
from bioalgo.autonomy_seal import verify_events
from bioalgo.experiment_manager import CandidateArchive
from bioalgo.provider import Provider, ProviderError
from bioalgo.util import read_json
from test_copykat_campaign_flow import framework


@pytest.mark.parametrize('maximum', [1, 2])
@pytest.mark.parametrize('category', [
    'authentication', 'quota', 'unsupported_capability', 'network', 'timeout',
    'protocol', 'tls', 'http_error', 'parsing',
])
def test_required_transport_failure_blocks_without_consuming_another_round(
        framework, monkeypatch, maximum, category):
    root, config, roles, replays = framework
    config['max_rounds'] = maximum
    original = campaign.DeepAgentsWorker.run
    calls = []

    def run(self, role, *args, **kwargs):
        if role == 'developer':
            calls.append(kwargs['transport_recovery'])
            raise ProviderError(category, 'Fixture provider failure', diagnostic={
                'phase': 'transport',
                'transport_observation': {'stream_failure_kind': 'wire_byte_limit'}})
        return original(self, role, *args, **kwargs)

    monkeypatch.setattr(campaign.DeepAgentsWorker, 'run', run)
    result = campaign.run_campaign(root, config, 'provider-blocked')
    assert result['status'] == 'blocked' and result['category'] == category
    assert result['failed_stage'] == 'round-001-develop-submission-0'
    assert result['attempted_rounds'] == 1
    assert result['measured_candidate_count'] == 0
    assert result['scientific_qualification'] is False
    assert len(calls) == 1 and roles.count('experiment_manager') == 1
    assert not replays
    folder = root / 'runs/provider-blocked'
    assert read_json(folder / 'status.json') == result
    assert (folder / 'seed/feedback.json').is_file()
    assert {record['id'] for record in CandidateArchive(folder / 'archive').records()} == {'seed'}
    assert (folder / 'stages/round-001-develop-submission-0/attempt-000/failure.json').is_file()
    assert not (folder / 'stages/round-001-develop-submission-0/complete.json').exists()
    assert not (folder / 'stages/round-001-develop-submission-1').exists()
    assert not (folder / 'round-001-generation-failed.json').exists()
    assert not (folder / 'round-001-feedback.json').exists()
    assert not list((folder / 'stages').glob('round-002*'))
    assert not list(folder.glob('*delivery'))
    events = verify_events(folder)
    assert events[-1]['event'] == 'terminal_failure'
    assert events[-1]['payload']['failed_stage'] == result['failed_stage']
    assert events[-1]['payload']['measured_candidate_count'] == 0
    assert not any(event['event'] == 'automatic_submission_retry' for event in events)


def test_failure_after_one_measured_revision_retains_exact_count_and_archive(framework, monkeypatch):
    root, config, roles, replays = framework
    original = campaign.DeepAgentsWorker.run
    calls = []

    def run(self, role, *args, **kwargs):
        if role == 'developer':
            calls.append(role)
            if len(calls) == 2:
                raise ProviderError('protocol', 'Fixture interrupted second candidate',
                                    diagnostic={'phase': 'transport'})
        return original(self, role, *args, **kwargs)

    monkeypatch.setattr(campaign.DeepAgentsWorker, 'run', run)
    result = campaign.run_campaign(root, config, 'second-blocked')
    assert result['status'] == 'blocked'
    assert result['failed_stage'] == 'round-002-develop-submission-0'
    assert result['attempted_rounds'] == 2 and result['measured_candidate_count'] == 1
    folder = root / 'runs/second-blocked'
    assert {record['id'] for record in CandidateArchive(folder / 'archive').records()} == {'seed', 'round-001'}
    assert read_json(folder / 'round-001-feedback.json')['measurement_identity']['candidate_id'] == 'round-001'
    assert not (folder / 'round-002-feedback.json').exists() and not replays


def test_completed_unqualified_measurement_is_distinct_from_operational_block(framework):
    root, config, _, replays = framework
    config['max_rounds'] = 1
    result = campaign.run_campaign(root, config, 'measured-unqualified')
    assert result['status'] == 'not_qualified'
    assert result['attempted_rounds'] == result['rounds'] == result['measured_candidate_count'] == 1
    assert not replays
    assert verify_events(root / 'runs/measured-unqualified')[-1]['event'] == 'terminal_not_qualified'


def test_failed_mandatory_input_checks_are_not_counted_as_numerical_measurement(framework, monkeypatch):
    root, config, _, replays = framework
    config['max_rounds'] = 1

    def semantics(root, candidate, *args, **kwargs):
        return {'status': 'passed' if candidate['id'] == 'seed' else 'failed',
                'checks': {'fixture': candidate['id'] == 'seed'}}

    monkeypatch.setattr(campaign, 'audit_semantics', semantics)
    result = campaign.run_campaign(root, config, 'input-check-failed')
    assert result['status'] == 'not_qualified'
    assert result['attempted_rounds'] == 1 and result['measured_candidate_count'] == 0
    feedback = read_json(root / 'runs/input-check-failed/round-001-feedback.json')
    assert feedback['measurement_scope']['status'] == 'stopped_after_input_contract_failure'
    assert not replays


def test_larger_bounded_wire_budget_accepts_complete_response_without_partial_tools(tmp_path, monkeypatch):
    monkeypatch.setenv('LLM_API_KEY', 'fixture-secret-not-a-key')
    delta = b'data: ' + json.dumps({
        'type': 'response.reasoning_summary_text.delta', 'delta': 'fixture ' * 16,
    }).encode() + b'\n\n'
    partial = b'data: ' + json.dumps({
        'type': 'response.output_item.done', 'item': {
            'type': 'function_call', 'name': 'NEVER_EXECUTE_PARTIAL',
            'call_id': 'partial', 'arguments': '{}'},
    }).encode() + b'\n\n'
    terminal = b'data: ' + json.dumps({
        'type': 'response.completed', 'response': {
            'status': 'completed', 'model': 'fixture', 'usage': {'total_tokens': 3},
            'output': [{'type': 'message', 'role': 'assistant',
                        'content': [{'type': 'output_text', 'text': 'complete fixture'}]}]},
    }).encode() + b'\n\n'
    wire = partial + delta * ((8 * 1024 * 1024) // len(delta) + 3) + terminal
    assert 8 * 1024 * 1024 < len(wire) < 16 * 1024 * 1024

    def response(request, timeout):
        stream = io.BytesIO(wire)
        stream.headers = {'Content-Type': 'text/event-stream'}
        return stream

    small = Provider(tmp_path / 'small.jsonl', streaming=True, max_retries=1,
                     retry_stream_disconnects=True, generation_timeout=600)
    monkeypatch.setattr(small._opener, 'open', response)
    with pytest.raises(ProviderError) as failure:
        small.request('offline framing fixture', role='developer')
    assert failure.value.category == 'protocol'
    observed = failure.value.diagnostic['transport_observation']
    assert observed['stream_failure_kind'] == 'wire_byte_limit'
    assert observed['response_bytes'] == 8 * 1024 * 1024 + 1
    assert small.request_count == 1 and len(small.summary()['unknown_completion']) == 1
    assert not any(record['event'] == 'retry_scheduled' for record in small.records)

    large = Provider(tmp_path / 'large.jsonl', streaming=True, max_retries=1,
                     generation_timeout=600, stream_wire_limit_bytes=16 * 1024 * 1024)
    monkeypatch.setattr(large._opener, 'open', response)
    result = large.request('offline framing fixture', role='developer')
    assert result.text == 'complete fixture' and not result.tool_calls
    assert large.request_count == 1 and not large.summary()['unknown_completion']
    assert large.request_metadata({'input': []})['stream_event_limit_bytes'] == 8 * 1024 * 1024
    assert 'fixture-secret-not-a-key' not in (tmp_path / 'large.jsonl').read_text()
