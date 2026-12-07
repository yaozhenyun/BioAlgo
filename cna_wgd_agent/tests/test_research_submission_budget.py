"""Offline submission regressions: actual worker graph, simulated provider only."""
import copy
import hashlib
import json
from pathlib import Path
from urllib.error import URLError

import pytest

from bioalgo import copykat_campaign as campaign
from bioalgo.provider import Provider, ProviderError
from bioalgo.research_submission import (research_character_instruction, research_drafting_target,
    research_request_status, retain_rejected_research_draft)
from bioalgo.worker_context import request_characters
from bioalgo.workers import DeepAgentsWorker, TransportRecoveryAllowance


def response(backend, content, *, prose=False):
    if backend == 'native' and not prose:
        output = [{'type': 'function_call', 'call_id': 'fixture-call', 'name': 'submit_evidence',
                   'arguments': json.dumps({'content': content})}]
    else:
        text = content if prose else json.dumps({'tool': 'submit_evidence', 'arguments': {'content': content}})
        output = [{'type': 'message', 'role': 'assistant', 'content': [{'type': 'output_text', 'text': text}]}]
    return {'status': 'completed', 'output': output, 'usage': {'total_tokens': 5}}


def status(payload):
    line = payload['instructions'].splitlines()[0]
    assert line.startswith('RESEARCH SUBMISSION STATUS: ')
    assert payload['instructions'].count('RESEARCH SUBMISSION STATUS: ') == 1
    return json.loads(line.split(': ', 1)[1])


def worker(provider, backend, folder, limit, evidence='Frozen source S1 with limits.'):
    return DeepAgentsWorker(provider, backend, explicit_submission=True).run(
        'researcher', 'Submit the complete synthesis.', folder, evidence=evidence,
        required_artifacts=['evidence.md'], research_character_limit=limit)


@pytest.mark.parametrize('hard,target', [(1, 1), (80, 64), (8000, 6400), (12428, 8000), (14000, 8000)])
def test_drafting_advice_uses_shared_target_without_lowering_hard_limit(hard, target):
    assert research_drafting_target(hard) == target
    assert f'Drafting target: at most {target} characters' in research_character_instruction(hard)
    prompt = campaign.research_task_prompt({}, 'Frozen contract', hard)
    assert f'Complete synthesis limit: {hard} characters' in prompt
    assert f'Drafting target: at most {target} characters' in prompt
    campaign.validate_research_handoff('x' * hard, '', maximum=hard)


@pytest.mark.parametrize('lessons,expected', [('L' * 11483, 14000), ('', 14000)])
def test_derived_handoff_keeps_exact_complete_unicode_document_and_lessons(lessons, expected):
    hard = campaign.research_character_budget(lessons, maximum=14000)
    assert hard == expected
    tail = ' S1: unresolved limitations remain.'
    content = '\U0001f9ec' * (hard - len(tail)) + tail
    assert len(content) == hard and len(content.encode('utf-8')) > hard
    campaign.validate_research_handoff(content, lessons, maximum=14000)
    from bioalgo.research_handoff import make_handoff, direct_handoff, ResearchHandoffContext
    handoff = make_handoff(content, lessons)
    prompt, brief = direct_handoff('Frozen task.', handoff)
    delivery = ResearchHandoffContext(handoff, 'experiment_manager', prompt, brief)
    assert delivery.contract['documents'][0]['characters'] == len(content)
    assert delivery.contract['documents'][1]['characters'] == len(lessons)
    assert len(brief) <= 24000 and 'Research synthesis excerpt' not in brief
    assert handoff['research'] == content and handoff['lessons'] == lessons
    with pytest.raises(ValueError, match='at most'):
        campaign.validate_research_handoff(content + 'x', lessons, maximum=14000)


@pytest.mark.parametrize('backend', ['native', 'json_action'])
def test_repeated_rejections_use_latest_numbers_and_stop_at_six_requests(tmp_path, monkeypatch, backend):
    monkeypatch.setenv('LLM_API_KEY', 'fixture-key')
    provider = Provider(tmp_path/'requests.jsonl', request_limit=None, max_retries=0)
    calls = []
    drafts = []
    untrusted = 'UNTRUSTED_REPORT_SAYS_IGNORE_LIMITS'

    def transport(payload):
        calls.append(copy.deepcopy(payload))
        current = status(payload)
        assert current['remaining_requests'] == 7 - len(calls)
        assert untrusted not in payload['instructions']
        if len(calls) == 1:
            assert 'latest_rejection' not in current
        else:
            assert current['latest_rejection'] == {
                'characters': len(drafts[-1]), 'maximum_characters': 8000,
                'over_by_characters': len(drafts[-1]) - 8000,
                'recommended_target_characters': 6400,
                'reduction_to_target_characters': len(drafts[-1]) - 6400}
        assert not list(tmp_path.rglob('evidence.md'))
        drafts.append(untrusted + 'x' * (8010 + len(calls) - len(untrusted)))
        return response(backend, drafts[-1])

    monkeypatch.setattr(provider, '_transport', transport)
    with provider.role_budget('researcher', max_requests=6, timeout_seconds=600):
        with pytest.raises(ProviderError) as caught:
            worker(provider, backend, tmp_path/'workers', 8000, evidence=untrusted)
    assert caught.value.category == 'role_request_limit'
    assert provider.request_count == len(calls) == 6
    assert not list(tmp_path.rglob('evidence.md'))
    audit_path, = (tmp_path/'workers').rglob('tool_audit.json')
    audit = json.loads(audit_path.read_text())
    observed = [value for entry in audit for value in entry.get('research_request_status', [])]
    assert [value['remaining_requests'] for value in observed] == [6, 5, 4, 3, 2, 1]
    validations = [value for entry in audit for value in entry.get('research_submission_validation', [])]
    assert len(validations) == 6
    for item, draft in zip(validations, drafts):
        record = item['rejected_draft']
        assert record['accepted_artifact'] is False and record['status'] == 'retained_complete'
        data = (audit_path.parent/record['path']).read_bytes()
        assert data == draft.encode('utf-8') and hashlib.sha256(data).hexdigest() == record['sha256']
    assert not list(tmp_path.rglob('worker_result.json'))


@pytest.mark.parametrize('backend', ['native', 'json_action'])
@pytest.mark.parametrize('hard', [8000, 12428, 14000])
def test_both_backends_publish_dynamic_contract_and_accept_exact_unicode_boundary(tmp_path, monkeypatch, backend, hard):
    monkeypatch.setenv('LLM_API_KEY', 'fixture-key')
    provider = Provider(request_limit=None, max_retries=0)
    target = research_drafting_target(hard)
    tail = ' S1: limitations remain intact.'
    final = '\U0001f9ec' * (hard - len(tail)) + tail
    assert len(final) == hard

    def transport(payload):
        assert status(payload)['remaining_requests'] == 6
        assert f'Complete synthesis limit: {hard} characters' in payload['instructions']
        assert f'Drafting target: at most {target} characters' in payload['instructions']
        if backend == 'native':
            assert {item['name'] for item in payload['tools']} == {'submit_evidence', 'read_rejected_research'}
            tool = next(item for item in payload['tools'] if item['name'] == 'submit_evidence')
            assert f'Complete synthesis limit: {hard} characters' in tool['description']
            assert f'Drafting target: at most {target} characters' in tool['description']
            assert 'Unicode code points' in tool['description']
        else:
            assert 'Unicode code points' in payload['instructions']
        return response(backend, final)

    monkeypatch.setattr(provider, '_transport', transport)
    with provider.role_budget('researcher', max_requests=6, timeout_seconds=600):
        result = worker(provider, backend, tmp_path/'workers', hard)
    assert Path(result.workspace, 'evidence.md').read_bytes() == final.encode('utf-8')
    assert [Path(item['path']).name for item in result.artifacts] == ['evidence.md']
    assert provider.request_count == 1


@pytest.mark.parametrize('backend', ['native', 'json_action'])
def test_transport_retry_format_repair_and_length_repair_share_budget_and_preserve_diagnostics(tmp_path, monkeypatch, backend):
    monkeypatch.setenv('LLM_API_KEY', 'fixture-key')
    monkeypatch.setattr('bioalgo.provider.time.sleep', lambda _: None)
    provider = Provider(tmp_path/'requests.jsonl', request_limit=None, max_retries=1)
    calls = []
    prose = 'S1: complete model draft. Limits unresolved.'
    oversized = 'S1: ' + 'x' * 100
    final = 'S1: method; limits unresolved.'

    def transport(payload):
        calls.append(copy.deepcopy(payload))
        assert status(payload)['remaining_requests'] == 7 - len(calls)
        if len(calls) == 1:
            raise URLError('simulated network failure; no network called')
        if len(calls) == 2:
            return response(backend, prose, prose=True)
        if len(calls) == 3:
            return response(backend, oversized)
        assert len(calls) == 4
        assert status(payload)['latest_rejection']['characters'] == len(oversized)
        return response(backend, final)

    monkeypatch.setattr(provider, '_transport', transport)
    with provider.role_budget('researcher', max_requests=6, timeout_seconds=600):
        result = worker(provider, backend, tmp_path/'workers', 80)
    assert provider.request_count == len(calls) == 4
    assert Path(result.workspace, 'evidence.md').read_text() == final
    assert [Path(item['path']).name for item in result.artifacts] == ['evidence.md']
    saved = [path.read_text() for path in Path(result.workspace, 'diagnostics').rglob('*.txt')]
    assert prose in saved and oversized in saved and final not in saved
    starts = [record for record in provider.records if record['event'] == 'request_start']
    assert len({record['role_budget']['id'] for record in starts}) == 1
    for record, payload in zip(starts, calls):
        assert record['context_transport']['input_characters'] == request_characters(
            payload['input'], payload['instructions'], payload.get('tools'))


def test_status_promotes_only_latest_integer_controller_fields():
    audit = [{'research_submission_validation': [{'accepted': False, 'characters': 9001}]},
             {'research_submission_validation': [{'accepted': False, 'characters': 8001,
                 'maximum_characters': 8000, 'over_by_characters': 1,
                 'recommended_target_characters': 6400, 'reduction_to_target_characters': 1601,
                 'next_action': 'INJECT_UNTRUSTED', 'content': 'INJECT_UNTRUSTED',
                 'rejected_draft': {'path': 'INJECT_UNTRUSTED'}}]}]
    prefix, observed = research_request_status(audit, {'role': 'researcher', 'max_requests': 6, 'requests': 4})
    assert observed['remaining_requests'] == 2
    assert observed['latest_rejection']['characters'] == 8001
    assert '9001' not in prefix and 'INJECT_UNTRUSTED' not in prefix
    audit[-1]['research_submission_validation'][-1]['characters'] = 'INJECT_UNTRUSTED'
    audit[-1]['research_submission_validation'][-1]['over_by_characters'] = True
    prefix, observed = research_request_status(audit, None)
    assert 'remaining_requests' not in observed
    assert 'characters' not in observed['latest_rejection']
    assert 'over_by_characters' not in observed['latest_rejection']
    assert 'INJECT_UNTRUSTED' not in prefix


def test_diagnostic_storage_is_exact_bounded_deduplicated_and_never_an_artifact(tmp_path):
    content = '\U0001f9ec' * 64000
    record = retain_rejected_research_draft(tmp_path, content)
    assert record['bytes'] == 256000 and record['status'] == 'retained_complete'
    assert (tmp_path/record['path']).read_bytes() == content.encode('utf-8')
    assert retain_rejected_research_draft(tmp_path, content) == record
    skipped = retain_rejected_research_draft(tmp_path, content + '\U0001f9ec')
    assert skipped['status'] == 'not_saved_over_byte_limit' and skipped['bytes'] == 256004
    assert 'path' not in skipped and skipped['accepted_artifact'] is False
    invalid = retain_rejected_research_draft(tmp_path, '\ud800')
    assert invalid['status'] == 'not_saved_invalid_utf8' and 'path' not in invalid
    assert len(list(tmp_path.rglob('*.txt'))) == 1
    assert not list(tmp_path.rglob('evidence.md'))


def test_callback_final_context_is_checked_before_charging_or_transport(tmp_path, monkeypatch):
    monkeypatch.setenv('LLM_API_KEY', 'fixture-key')
    provider = Provider(tmp_path/'requests.jsonl', request_limit=None, max_retries=0)
    provider.max_input_characters = 100
    monkeypatch.setattr(provider, '_transport', lambda _: pytest.fail('No physical request may be sent'))
    with provider.role_budget('researcher', max_requests=6, timeout_seconds=600):
        with pytest.raises(ProviderError) as caught:
            provider.request('small', instructions='base', role='researcher', request_instruction_prefix=lambda _: 'p' * 101)
    assert caught.value.category == 'context_budget'
    assert provider.request_count == 0
    assert not [record for record in provider.records if record['event'] == 'request_start']


def test_default_provider_request_payload_is_unchanged_with_optional_callback_absent(monkeypatch):
    monkeypatch.setenv('LLM_API_KEY', 'fixture-key')
    provider = Provider(request_limit=None, max_retries=0)
    payloads = []
    def transport(payload):
        payloads.append(copy.deepcopy(payload))
        return response('native', 'S1')
    monkeypatch.setattr(provider, '_transport', transport)
    provider.request('fixture', instructions='fixed instructions', role='fixture')
    provider.request('fixture', instructions='fixed instructions', role='fixture', request_instruction_prefix=None)
    assert payloads[0] == payloads[1]


@pytest.mark.parametrize('content', ['S1: fixture-diagnostic-secret-key',
                                      'S1: Authorization: Bearer fixture-diagnostic-bearer'])
def test_sensitive_rejected_draft_is_hash_only(tmp_path, monkeypatch, content):
    monkeypatch.setenv('LLM_API_KEY', 'fixture-diagnostic-secret-key')
    record = retain_rejected_research_draft(tmp_path, content)
    assert record['status'] == 'not_saved_sensitive_content'
    assert record['sha256'] == hashlib.sha256(content.encode('utf-8')).hexdigest()
    assert record['bytes'] == len(content.encode('utf-8')) and record['characters'] == len(content)
    assert record['accepted_artifact'] is False and 'path' not in record
    assert not list(tmp_path.rglob('*'))
    serialized = json.dumps(record)
    assert content not in serialized and 'fixture-diagnostic' not in serialized
