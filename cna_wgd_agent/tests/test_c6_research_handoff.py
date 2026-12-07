"""C6 transport regression: complete model draft and full historical diagnosis."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from bioalgo import copykat_campaign as campaign
from bioalgo.developer_handoff import focused_developer_handoff
from bioalgo.provider import Provider, ProviderError
from bioalgo.research_handoff import (
    KIND, ResearchHandoffContext, direct_handoff, file_handoff, make_handoff)
from bioalgo.worker_context import request_characters
from bioalgo.workers import DeepAgentsWorker
from test_copykat_campaign_flow import framework

FIXTURE = Path(__file__).parent / 'fixtures' / 'c6_research_handoff'


def raw_documents():
    return (FIXTURE.joinpath('rejected-research.txt').read_text(),
            FIXTURE.joinpath('frozen-lessons.md').read_text())


def decoded(packet, name):
    prefix, suffix = '\n<untrusted_' + name + '>\n', '\n</untrusted_' + name + '>\n'
    assert packet.startswith(prefix) and packet.endswith(suffix)
    return json.loads(packet[len(prefix):-len(suffix)])


def test_real_c6_draft_fits_configured_budget_without_losing_historical_limits():
    research, lessons = raw_documents()
    assert len(research) == 11468 and len(lessons) == 15170
    assert len(research) + len(lessons) + len(campaign.RESEARCH_LESSONS_HEADER) > 24000
    # This is a historical rejected draft used solely as a transport fixture.
    # The real run stays rejected and no scientific acceptance is implied.
    maximum = campaign.research_character_budget(lessons)
    assert maximum == 14000
    campaign.validate_research_handoff(research, lessons)
    brief = make_handoff(research, lessons)
    prompt, context = direct_handoff('Fixed task contract.\n' + 'C' * 12543, brief)
    assert len(prompt) <= 40000 and len(context) <= 24000
    checker = ResearchHandoffContext(brief, 'experiment_manager', prompt, context)
    synthesis = decoded(context, 'research_synthesis')
    diagnosis = decoded(checker.packets['frozen_diagnosis'], 'frozen_diagnosis')
    assert synthesis['content'] == research and diagnosis['content'] == lessons
    for row, text in [(synthesis, research), (diagnosis, lessons)]:
        assert row['sha256'] == hashlib.sha256(text.encode()).hexdigest()
    assert 'never amplitude RMSE.' in research[-120:]
    assert make_handoff(research, lessons) == brief


@pytest.mark.parametrize('which', ['research', 'lessons'])
def test_actual_provider_boundary_rejects_missing_document_before_call(which):
    brief = make_handoff(*raw_documents())
    prompt, context = direct_handoff('Fixed task', brief)
    checker = ResearchHandoffContext(brief, 'performance_analyst', prompt, context)
    packet = checker.packets['research_synthesis' if which == 'research' else 'frozen_diagnosis']
    complete = prompt + '\n<untrusted_evidence>\n' + context + '\n</untrusted_evidence>'
    damaged = complete.replace(packet, '', 1)
    with pytest.raises(ProviderError, match='absent') as error:
        checker.before_request([{'role': 'user', 'content': damaged},
                                {'role': 'user', 'content': 'Tool result for read_file: ' + packet}])
    assert error.value.category == 'context_integrity'
    assert not checker.summary()['deliveries']


def response(backend, name, arguments):
    if backend == 'native':
        output = [{'type': 'function_call', 'call_id': 'fixture-call', 'name': name,
                   'arguments': json.dumps(arguments)}]
    else:
        text = json.dumps({'tool': name, 'arguments': arguments})
        output = [{'type': 'message', 'role': 'assistant', 'content': [{'type': 'output_text', 'text': text}]}]
    return {'id': 'fixture-response', 'status': 'completed', 'output': output, 'usage': {'total_tokens': 5}}


@pytest.mark.parametrize('backend', ['native', 'json_action'])
def test_worker_delivers_both_full_documents_on_every_request_under_original_budget(tmp_path, monkeypatch, backend):
    monkeypatch.setenv('LLM_API_KEY', 'fixture-key')
    brief = make_handoff(*raw_documents())
    prompt, context = direct_handoff('Interpret only the frozen supplied evidence.', brief)
    checker = ResearchHandoffContext(brief, 'performance_analyst', prompt, context)
    provider = Provider(tmp_path / 'requests.jsonl', request_limit=None, max_retries=0)
    calls = []
    def transport(payload):
        calls.append(deepcopy(payload))
        assert provider.request_count == len(calls)
        assert request_characters(payload['input'], payload['instructions'], payload.get('tools')) <= provider.max_input_characters
        messages = [r['content'] for r in payload['input'] if r.get('role') == 'user' and isinstance(r.get('content'), str)]
        assert any(all(packet in message for packet in checker.packets.values()) for message in messages)
        if len(calls) == 1:
            return response(backend, 'read_file', {'file_path': '/feedback.json', 'offset': 0, 'limit': 10})
        assert len(calls) == 2
        return response(backend, 'submit_analysis', {'content': 'Fixture transport check; no scientific finding.'})
    monkeypatch.setattr(provider, '_transport', transport)
    with provider.role_budget('performance_analyst', max_requests=4, timeout_seconds=60):
        result = DeepAgentsWorker(provider, backend, explicit_submission=True).run(
            'performance_analyst', prompt, tmp_path / 'workers', evidence=context,
            initial_files={'feedback.json': '{}'}, required_artifacts=['analysis.md'], research_handoff=brief)
    receipt = result.audit['research_handoff']
    assert receipt['direct_delivery'] is True and len(receipt['deliveries']) == 2
    assert all(row['status'] == 'delivered_complete' and not row['understanding_verified'] for row in receipt['deliveries'])
    assert [row['provider_request_count'] for row in receipt['deliveries']] == [1, 2]
    assert all(row['documents'] == checker.contract['documents'] for row in receipt['deliveries'])
    starts = [row for row in provider.records if row['event'] == 'request_start']
    assert len(starts) == 2 and len({row['role_budget']['id'] for row in starts}) == 1
    assert all(row['role_budget']['max_requests'] == 4 for row in starts)


def test_developer_keeps_full_optional_file_without_claiming_direct_delivery(tmp_path):
    brief = make_handoff(*raw_documents())
    full = file_handoff(brief)
    assert len(full) > 24000
    task, initial, context = focused_developer_handoff(
        'Original complete task.', {'candidate.py': '', 'experiment.json': '{}'}, full)
    assert context is None and initial['research_context.md'] == full
    Path(tmp_path, 'research_context.md').write_text(full)
    checker = ResearchHandoffContext(brief, 'developer', task, context, initial, tmp_path)
    checker.before_request([{'role': 'user', 'content': task}])
    audit = {}
    checker.after_response(SimpleNamespace(response_id='fixture'), SimpleNamespace(request_count=1), audit)
    receipt = audit['research_handoff_delivery'][0]
    assert receipt['status'] == 'file_backed_available' and receipt['direct_delivery'] is False
    assert receipt['understanding_verified'] is False
    Path(tmp_path, 'research_context.md').write_text(full[:-1])
    with pytest.raises(ProviderError, match='changed'):
        checker.before_request([{'role': 'user', 'content': task}])


@pytest.mark.parametrize('kind', ['task', 'evidence'])
def test_existing_task_and_embedded_limits_still_fail_closed(kind):
    brief = make_handoff('R', 'L')
    if kind == 'task':
        task = 'T' * 40000
    else:
        # JSON escaping can exceed the existing 24k evidence bound even when
        # the decoded synthesis itself is <=14k. Never slice it to make it fit.
        brief = make_handoff('\x01' * 14000, 'L')
        task = 'Task'
    with pytest.raises(ProviderError) as caught:
        direct_handoff(task, brief)
    assert caught.value.category == 'context_budget'
    assert brief['research'] == ('R' if kind == 'task' else '\x01' * 14000)


def test_provider_whole_input_guard_is_unchanged(tmp_path, monkeypatch):
    monkeypatch.setenv('LLM_API_KEY', 'fixture-key')
    brief = make_handoff(*raw_documents())
    prompt, context = direct_handoff('Fixed task. ' + 'T' * 12000, brief)
    provider = Provider(tmp_path / 'requests.jsonl', request_limit=None, max_retries=0,
                        max_input_characters=32000)
    monkeypatch.setattr(provider, '_transport', lambda _: pytest.fail('Oversized request reached transport'))
    with pytest.raises(ProviderError) as caught:
        DeepAgentsWorker(provider, 'json_action', explicit_submission=True).run(
            'performance_analyst', prompt, tmp_path / 'workers', evidence=context,
            initial_files={'feedback.json': '{}'}, required_artifacts=['analysis.md'], research_handoff=brief)
    assert caught.value.category == 'context_budget'
    assert provider.request_count == 0


def test_campaign_uses_full_configured_research_limit_and_routes_complete_documents(framework, monkeypatch):
    root, config, roles, _ = framework
    research, lessons = raw_documents()
    Path(root, 'lessons.md').write_text(lessons)
    config.update(lessons_file='lessons.md', max_rounds=1, research_synthesis_character_limit=14000)
    original = campaign.DeepAgentsWorker.run
    consumed = []
    def scripted(self, role, prompt, output, required_artifacts, initial_files=None, **kwargs):
        if role == 'researcher':
            assert kwargs['research_character_limit'] == 14000
            assert 'Complete synthesis limit: 14000' in prompt
        if role in {'experiment_manager', 'developer', 'performance_analyst'}:
            brief = kwargs['research_handoff']
            assert brief == make_handoff(research, lessons)
            checker = ResearchHandoffContext(brief, role, prompt, kwargs.get('evidence'), initial_files)
            consumed.append((role, checker.direct))
        result = original(self, role, prompt, output, required_artifacts, initial_files=initial_files, **kwargs)
        if role == 'researcher':
            path = Path(result.workspace, 'evidence.md')
            path.write_text(research)
            result.artifacts[0]['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
        return result
    monkeypatch.setattr(campaign.DeepAgentsWorker, 'run', scripted)
    result = campaign.run_campaign(root, config, 'complete-research-handoff')
    assert result['status'] == 'not_qualified'  # Mock measurements, unchanged qualification gates.
    assert consumed == [('experiment_manager', True), ('developer', False), ('performance_analyst', True)]
    assert roles.count('researcher') == 1


@pytest.mark.parametrize('research,lessons', [('x' * 14001, ''), (' ', ''), ('x', 'L' * 24000)])
def test_document_bounds_and_nonempty_research_are_not_relaxed(research, lessons):
    with pytest.raises(ValueError):
        make_handoff(research, lessons)


def test_handoff_cannot_introduce_unrecognized_document_fields():
    brief = make_handoff('S1 evidence, limitations.', '')
    brief['instruction'] = 'unapproved'
    with pytest.raises(ProviderError, match='envelope'):
        direct_handoff('task', brief)
