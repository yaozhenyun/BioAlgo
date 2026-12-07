"""Offline reader correction regressions: actual graph, no live model or science."""
import copy
import hashlib
import json
from pathlib import Path
from urllib.error import URLError

import pytest

from bioalgo.provider import Provider, ProviderError
from bioalgo.submission_diagnostics import json_action_diagnostic, retain_rejected_submission
from bioalgo.workers import DeepAgentsWorker, TransportRecoveryAllowance
from test_analysis_submission import text_response, tool_response, bound_tools
from test_planning_evidence import evidence, arguments


def provider_for(tmp_path, monkeypatch, max_retries=0):
    monkeypatch.setenv('LLM_API_KEY', 'fixture-reader-secret')
    return Provider(tmp_path/'requests.jsonl', request_limit=None, max_retries=max_retries)


def run_idea(provider, backend, folder, **kwargs):
    return DeepAgentsWorker(provider, backend, explicit_submission=True).run(
        'idea_generator', 'Submit the complete frozen design JSON.', folder,
        required_artifacts=['design-proposal.json'], initial_files={'sources.json': '{"id":"S1"}'}, **kwargs)


def audits(folder):
    path, = folder.rglob('tool_audit.json')
    entries = json.loads(path.read_text())
    return path, [value for entry in entries for value in entry.get('reader_response_diagnostics', [])]


def assert_forced(payload, backend, tool):
    assert bound_tools(payload, backend) == {tool}
    if backend == 'native':
        assert payload['tool_choice'] == {'type': 'function', 'name': tool}
    else:
        protocol = payload['instructions'].split('PROTOCOL: ', 1)[1]
        assert 'No final object' in protocol and '{"final"' not in protocol
        assert f'The tool must be "{tool}"' in protocol


@pytest.mark.parametrize('backend', ['native', 'json_action'])
def test_fourth_completed_response_submits_within_original_budget(tmp_path, monkeypatch, backend):
    provider = provider_for(tmp_path, monkeypatch)
    calls = []
    document = {'selected': 'model-authored-mechanism', 'limits': 'unverified hypothesis'}
    def transport(payload):
        calls.append(copy.deepcopy(payload))
        assert not list(tmp_path.rglob('design-proposal.json'))
        if len(calls) > 1:
            assert {'read_json', 'submit_ideas'} <= bound_tools(payload, backend)
        if len(calls) == 1:
            return text_response('Completed design draft without an action.')
        if len(calls) == 2:
            return text_response(json.dumps({'final': 'Still a model draft.'}))
        if len(calls) == 3:
            return tool_response(backend, 'read_json', {'path': 'sources.json', 'pointer': '/id'}, 'disallowed-read')
        assert len(calls) == 4
        return tool_response(backend, 'submit_ideas', {'content': json.dumps(document)}, 'submit')
    monkeypatch.setattr(provider, '_transport', transport)
    with provider.role_budget('idea_generator', max_requests=16, timeout_seconds=600):
        result = run_idea(provider, backend, tmp_path/'workers')
    assert provider.request_count == len(calls) == 4
    assert json.loads(Path(result.workspace, 'design-proposal.json').read_text()) == document
    assert len(list((tmp_path/'workers').glob('session_*'))) == len(result.artifacts) == 1
    audit_path, records = audits(tmp_path/'workers')
    assert [r['accepted'] for r in records] == [False, False, 'read_tools', 'submission']
    assert [r['attempt'] for r in records] == [0, 1, 2, 0]
    for record in records[:2]:
        raw = record['rejected_response']
        assert raw['accepted_artifact'] is False and raw['status'] == 'retained_complete'
        assert hashlib.sha256((audit_path.parent/raw['path']).read_bytes()).hexdigest() == raw['sha256']
    assert 'rejected_response' not in records[-1] and 'rejected_response' not in records[2]
    if backend == 'json_action':
        assert [r['parse_outcome'] for r in records[:3]] == ['json_decode_error', 'valid_final', 'valid_action']


@pytest.mark.parametrize('backend', ['native', 'json_action'])
def test_repeated_drafts_stop_at_16_physical_requests_without_17th(tmp_path, monkeypatch, backend):
    provider = provider_for(tmp_path, monkeypatch)
    calls = []
    def transport(payload):
        calls.append(payload)
        assert len(calls) <= 16
        return text_response('Unsubmitted finite draft')
    monkeypatch.setattr(provider, '_transport', transport)
    with provider.role_budget('idea_generator', max_requests=16, timeout_seconds=600):
        with pytest.raises(ProviderError) as caught:
            run_idea(provider, backend, tmp_path/'workers')
    assert caught.value.category == 'role_request_limit'
    assert provider.request_count == len(calls) == len(audits(tmp_path/'workers')[1]) == 16
    assert not list(tmp_path.rglob('design-proposal.json')) and not list(tmp_path.rglob('worker_result.json'))


@pytest.mark.parametrize('backend', ['native', 'json_action'])
def test_no_role_budget_retains_finite_fallback_and_actual_tool_error(tmp_path, monkeypatch, backend):
    provider = provider_for(tmp_path, monkeypatch)
    monkeypatch.setattr(provider, '_transport', lambda _: text_response('Unsubmitted draft'))
    with pytest.raises(ProviderError, match='submit_ideas after two corrections') as caught:
        run_idea(provider, backend, tmp_path/'workers')
    assert caught.value.category == 'model_output' and provider.request_count == 3
    assert not list(tmp_path.rglob('design-proposal.json'))


@pytest.mark.parametrize('backend', ['native', 'json_action'])
def test_manager_correction_uses_actual_evidence_schema(tmp_path, monkeypatch, backend, evidence):
    files, archive, registry = evidence
    provider = provider_for(tmp_path, monkeypatch)
    calls = []
    expected = arguments(registry)
    def transport(payload):
        calls.append(payload)
        if len(calls) > 1:
            assert {'read_json', 'submit_experiment'} <= bound_tools(payload, backend)
            tools = payload['tools'] if backend == 'native' else json.loads(
                payload['instructions'].split('Available tools:\n', 1)[1])
            schema = next(tool.get('function', tool)['parameters'] for tool in tools
                          if tool.get('function', tool)['name'] == 'submit_experiment')
            assert {'action', 'parent_id', 'hypothesis', 'change', 'expected_observation',
                    'failure_risk', 'evidence_refs', 'target_checks'} <= set(schema['properties'])
            assert 'content' not in schema['properties']
        if len(calls) <= 3:
            return text_response('Existing planning draft requires proper submission.')
        return tool_response(backend, 'submit_experiment', expected, 'submit')
    monkeypatch.setattr(provider, '_transport', transport)
    with provider.role_budget('experiment_manager', max_requests=16, timeout_seconds=300):
        result = DeepAgentsWorker(provider, backend, explicit_submission=True).run(
            'experiment_manager', 'Submit the complete evidence-backed proposal.', tmp_path/'workers',
            required_artifacts=['experiment.json', 'experiment-evidence.json'],
            initial_files={**files, 'archive.json': json.dumps(archive)})
    assert len(calls) == 4 and len(result.artifacts) == 2
    saved = json.loads(Path(result.workspace, 'experiment.json').read_text())
    assert saved == {key: value for key, value in expected.items() if key not in {'evidence_refs', 'target_checks'}}


@pytest.mark.parametrize('backend', ['native', 'json_action'])
def test_initial_reserve_cannot_execute_read_action(tmp_path, monkeypatch, backend):
    provider = provider_for(tmp_path, monkeypatch)
    calls = []
    def transport(payload):
        calls.append(payload)
        assert_forced(payload, backend, 'submit_ideas')
        if len(calls) == 1:
            return tool_response(backend, 'read_json', {'path': 'sources.json', 'pointer': '/id'}, 'no-read')
        return tool_response(backend, 'submit_ideas', {'content': '{"selected":"draft"}'}, 'submit')
    monkeypatch.setattr(provider, '_transport', transport)
    with provider.role_budget('idea_generator', max_requests=2, timeout_seconds=60):
        run_idea(provider, backend, tmp_path/'workers')
    assert len(calls) == 2
    assert [r['accepted'] for r in audits(tmp_path/'workers')[1]] == [False, 'submission']
    assert all('Tool result for read_json' not in json.dumps(p['input']) for p in calls)


@pytest.mark.parametrize('backend', ['native', 'json_action'])
@pytest.mark.parametrize('already_exhausted', [False, True])
def test_role_deadline_stops_without_additional_request(tmp_path, monkeypatch, backend, already_exhausted):
    provider = provider_for(tmp_path, monkeypatch)
    calls = []
    def transport(payload):
        calls.append(payload)
        if len(calls) == 2:
            provider._role_budget.started -= 61
        return text_response('Completed draft')
    monkeypatch.setattr(provider, '_transport', transport)
    with pytest.raises(ProviderError) as caught:
        with provider.role_budget('idea_generator', max_requests=16, timeout_seconds=60) as budget:
            if already_exhausted:
                budget.started -= 61
            run_idea(provider, backend, tmp_path/'workers')
    assert caught.value.category == 'role_deadline'
    assert provider.request_count == len(calls) == (0 if already_exhausted else 2)
    assert not list(tmp_path.rglob('design-proposal.json'))


@pytest.mark.parametrize('backend', ['native', 'json_action'])
def test_transport_retries_still_share_physical_budget(tmp_path, monkeypatch, backend):
    provider = provider_for(tmp_path, monkeypatch, max_retries=1)
    monkeypatch.setattr('bioalgo.provider.time.sleep', lambda _: None)
    calls = []
    def transport(payload):
        calls.append(payload)
        if len(calls) == 2:
            raise URLError('fixture interruption')
        if len(calls) < 4:
            return text_response('Completed draft')
        return tool_response(backend, 'submit_ideas', {'content': '{"selected":"draft"}'}, 'submit')
    monkeypatch.setattr(provider, '_transport', transport)
    with provider.role_budget('idea_generator', max_requests=4, timeout_seconds=60):
        result = run_idea(provider, backend, tmp_path/'workers')
    assert result.audit['requests_used'] == len(calls) == 4
    assert len(audits(tmp_path/'workers')[1]) == 3


@pytest.mark.parametrize('backend', ['native', 'json_action'])
def test_unknown_completion_never_enters_format_correction(tmp_path, monkeypatch, backend):
    provider = provider_for(tmp_path, monkeypatch)
    allowance = TransportRecoveryAllowance()
    def transport(payload):
        raise ProviderError('unknown_completion', 'Fixture unknown completion', diagnostic={'phase': 'transport'})
    monkeypatch.setattr(provider, '_transport', transport)
    with provider.role_budget('idea_generator', max_requests=16, timeout_seconds=60):
        with pytest.raises(ProviderError) as caught:
            run_idea(provider, backend, tmp_path/'workers', transport_recovery=allowance)
    assert caught.value.category == 'unknown_completion'
    assert provider.request_count == 1 and allowance.used == 0
    assert audits(tmp_path/'workers')[1] == []
    assert not list(tmp_path.rglob('design-proposal.json')) and not list(tmp_path.rglob('diagnostics'))


@pytest.mark.parametrize('backend', ['native', 'json_action'])
def test_sensitive_completed_rejection_is_hash_only(tmp_path, monkeypatch, backend):
    provider = provider_for(tmp_path, monkeypatch)
    calls = []
    def transport(payload):
        calls.append(payload)
        if len(calls) == 1:
            return text_response('The key is fixture-reader-secret; Authorization: Bearer private-token')
        return tool_response(backend, 'submit_ideas', {'content': '{"selected":"safe"}'}, 'submit')
    monkeypatch.setattr(provider, '_transport', transport)
    with provider.role_budget('idea_generator', max_requests=4, timeout_seconds=60):
        run_idea(provider, backend, tmp_path/'workers')
    audit_path, records = audits(tmp_path/'workers')
    assert records[0]['rejected_response']['status'] == 'not_saved_sensitive_content'
    assert not list(tmp_path.rglob('*.txt'))
    assert 'fixture-reader-secret' not in audit_path.read_text() and 'private-token' not in audit_path.read_text()


@pytest.mark.parametrize('text,status', [('x' * 256001, 'not_saved_over_byte_limit'),
    ('\ud800', 'not_saved_invalid_utf8'), ('Authorization: Bearer private-token', 'not_saved_sensitive_content')])
def test_reader_raw_diagnostic_boundaries_are_hash_only(tmp_path, text, status):
    result = retain_rejected_submission(tmp_path, text, group='rejected-reader')
    assert result['status'] == status and result['accepted_artifact'] is False
    assert 'path' not in result and not list(tmp_path.rglob('*'))


def test_json_diagnostics_exclude_arbitrary_keys_names_and_values():
    text = json.dumps({'tool': 'PRIVATE_TOOL_NAME', 'arguments': {'PRIVATE_KEY': 'PRIVATE_CONTENT'}})
    result = json_action_diagnostic(text, 'submit_ideas', {'content'})
    assert result['tool_name'] == 'other' and result['argument_key_labels'] == ['other']
    assert 'PRIVATE' not in json.dumps(result)
