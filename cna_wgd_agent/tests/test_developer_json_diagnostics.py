"""Without a matching role budget, developer JSON failures remain terminal diagnostics."""
import hashlib
import json
from pathlib import Path

import pytest

from bioalgo.provider import ProviderError
from bioalgo.workers import TransportRecoveryAllowance
from test_analysis_submission import provider_for, text_response, tool_response
from test_developer_submission_budget import run_developer, GOOD_SOURCE, DESIGN


def records(folder):
    path, = folder.rglob('tool_audit.json')
    return path, [record for entry in json.loads(path.read_text())
                  for record in entry.get('developer_json_response_diagnostics', [])]


def rejected(provider, tmp_path):
    # No active role budget: do not open an unbounded format-correction loop.
    with pytest.raises(ProviderError, match='Expected one JSON action or final object') as caught:
        run_developer(provider, 'json_action', tmp_path,
                      {'candidate.py': GOOD_SOURCE, 'design.md': DESIGN})
    assert caught.value.category == 'model_output'
    assert provider.request_count == 1
    assert not list(tmp_path.rglob('worker_result.json'))
    assert next(tmp_path.rglob('candidate.py')).read_text() == GOOD_SOURCE
    assert next(tmp_path.rglob('design.md')).read_text() == DESIGN
    return records(tmp_path)


@pytest.mark.parametrize('raw,outcome', [
    ('Unwrapped completed text', 'json_decode_error'),
    ('{"tool":"edit_file","arguments":[]}', 'invalid_action_shape'),
])
def test_completed_invalid_output_remains_terminal_and_raw_is_diagnostic_only(tmp_path, monkeypatch, raw, outcome):
    provider = provider_for(tmp_path, monkeypatch)
    monkeypatch.setattr(provider, '_transport', lambda _: text_response(raw))
    path, diagnostics = rejected(provider, tmp_path)
    record, = diagnostics
    assert record['parse_outcome'] == outcome
    assert record['model_completion'] == 'completed'
    assert record['developer_phase'] is None
    assert record['rejection_reason'] == 'json_action_decode'
    retained = record['rejected_response']
    assert retained['status'] == 'retained_complete' and retained['accepted_artifact'] is False
    assert retained['path'].startswith('diagnostics/rejected-developer/')
    assert (path.parent / retained['path']).read_text() == raw
    assert retained['sha256'] == record['text_sha256'] == hashlib.sha256(raw.encode()).hexdigest()
    request_end, = [row for row in provider.records if row['event'] == 'request_end']
    assert request_end['completion'] == 'received' and request_end['category'] is None
    assert provider.summary()['unknown_completion'] == []


@pytest.mark.parametrize('kind,status', [
    ('sensitive', 'not_saved_sensitive_content'),
    ('over_limit', 'not_saved_over_byte_limit'),
    ('invalid_utf8', 'not_saved_invalid_utf8'),
])
def test_unsafe_or_oversized_rejections_are_hash_only(tmp_path, monkeypatch, kind, status):
    provider = provider_for(tmp_path, monkeypatch)
    raw = {'sensitive': 'Authorization: Bearer fixture-private-token',
           'over_limit': 'x' * 256001, 'invalid_utf8': 'invalid \ud800 draft'}[kind]
    monkeypatch.setattr(provider, '_transport', lambda _: text_response(raw))
    path, diagnostics = rejected(provider, tmp_path)
    record, = diagnostics
    assert record['rejected_response']['status'] == status
    assert record['rejected_response']['accepted_artifact'] is False
    assert not list(path.parent.rglob('*.txt'))
    assert raw not in path.read_text()


@pytest.mark.parametrize('failure', [OSError, ValueError])
def test_diagnostic_storage_error_does_not_replace_original_parse_error(tmp_path, monkeypatch, failure):
    provider = provider_for(tmp_path, monkeypatch)
    monkeypatch.setattr(provider, '_transport', lambda _: text_response('unwrapped draft'))
    def fail(*args, **kwargs):
        raise failure('unsafe diagnostic details must not be recorded')
    monkeypatch.setattr('bioalgo.workers.retain_rejected_submission', fail)
    path, diagnostics = rejected(provider, tmp_path)
    record, = diagnostics
    assert record['rejected_response'] == {
        'status': 'not_saved_retention_error', 'accepted_artifact': False, 'error_type': failure.__name__}
    assert 'unsafe diagnostic details' not in path.read_text()


def test_reserve_phase_keeps_existing_correction_and_submission_behavior(tmp_path, monkeypatch):
    provider = provider_for(tmp_path, monkeypatch)
    calls = []
    def transport(payload):
        calls.append(payload)
        if len(calls) == 1:
            return text_response('unwrapped draft in precheck')
        assert len(calls) == 2
        return tool_response('json_action', 'submit_candidate', {}, 'submit')
    monkeypatch.setattr(provider, '_transport', transport)
    with provider.role_budget('developer', max_requests=3, timeout_seconds=60):
        result = run_developer(provider, 'json_action', tmp_path,
                              {'candidate.py': GOOD_SOURCE, 'design.md': DESIGN})
    assert provider.request_count == len(calls) == 2
    assert len(result.artifacts) == 2 and all('/diagnostics/' not in x['path'] for x in result.artifacts)
    _, diagnostics = records(tmp_path)
    record, = diagnostics
    assert record['developer_phase'] == 'submit' and record['attempt'] == 0


def test_valid_action_has_no_rejection_record_or_extra_request(tmp_path, monkeypatch):
    provider = provider_for(tmp_path, monkeypatch)
    monkeypatch.setattr(provider, '_transport', lambda _: tool_response('json_action', 'submit_candidate', {}, 'submit'))
    with provider.role_budget('developer', max_requests=48, timeout_seconds=60):
        result = run_developer(provider, 'json_action', tmp_path,
                              {'candidate.py': GOOD_SOURCE, 'design.md': DESIGN})
    assert provider.request_count == 1 and len(result.artifacts) == 2
    assert records(tmp_path)[1] == [] and not list(tmp_path.rglob('diagnostics'))


@pytest.mark.parametrize('failure', ['unknown_completion', 'not_completed'])
def test_provider_failure_never_enters_completed_json_diagnostics(tmp_path, monkeypatch, failure):
    provider = provider_for(tmp_path, monkeypatch)
    allowance = TransportRecoveryAllowance()
    def transport(payload):
        if failure == 'unknown_completion':
            raise ProviderError('unknown_completion', 'Fixture unknown completion', diagnostic={'phase': 'transport'})
        response = text_response('not completed')
        response['status'] = 'incomplete'
        return response
    monkeypatch.setattr(provider, '_transport', transport)
    from bioalgo.workers import DeepAgentsWorker
    with provider.role_budget('developer', max_requests=48, timeout_seconds=60):
        with pytest.raises(ProviderError) as caught:
            DeepAgentsWorker(provider, 'json_action', explicit_submission=True).run(
                'developer', 'Submit both files', tmp_path/'workers',
                required_artifacts=['candidate.py', 'design.md'],
                initial_files={'candidate.py': GOOD_SOURCE, 'design.md': DESIGN},
                transport_recovery=allowance)
    assert caught.value.category == ('unknown_completion' if failure == 'unknown_completion' else 'model_output')
    assert provider.request_count == 1 and allowance.used == 0
    assert records(tmp_path)[1] == [] and not list(tmp_path.rglob('diagnostics'))
    assert not list(tmp_path.rglob('worker_result.json'))
