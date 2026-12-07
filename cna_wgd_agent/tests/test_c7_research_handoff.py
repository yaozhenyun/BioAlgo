"""C7 complete manager task regression; fixture model responses are not science."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import pytest

from bioalgo.provider import ProviderError
from bioalgo.research_handoff import ResearchHandoffContext, direct_handoff, make_handoff
from bioalgo.worker_context import request_characters
from bioalgo.workers import DeepAgentsWorker
from test_analysis_submission import provider_for, tool_response
from test_planning_evidence import evidence, arguments

FIXTURE = Path(__file__).parent / 'fixtures' / 'c7_research_handoff'


def documents():
    return (FIXTURE.joinpath('manager-task.txt').read_text(),
            make_handoff(FIXTURE.joinpath('research.txt').read_text(),
                         FIXTURE.joinpath('lessons.md').read_text()))


def test_actual_c7_task_fits_by_relocating_whole_packets():
    task, brief = documents()
    assert len(task) == 24499
    assert len(brief['research']) == 10462 and len(brief['lessons']) == 15170
    prompt, context = direct_handoff(task, brief)
    checker = ResearchHandoffContext(brief, 'experiment_manager', prompt, context)
    assert len(task) + len(checker.packets['frozen_diagnosis']) > 40000
    assert prompt.startswith(task) and len(prompt) <= 40000 and len(context) <= 24000
    assert checker.placement == {'task': 'research_synthesis', 'evidence': 'frozen_diagnosis'}
    assert context == checker.packets['frozen_diagnosis']
    assert checker.packets['research_synthesis'] in prompt
    assert brief == documents()[1]


@pytest.mark.parametrize('backend', ['native', 'json_action'])
@pytest.mark.parametrize('role', ['experiment_manager', 'performance_analyst'])
def test_swapped_c7_packets_reach_every_actual_request(tmp_path, monkeypatch, evidence, backend, role):
    task, brief = documents()
    prompt, context = direct_handoff(task, brief)
    checker = ResearchHandoffContext(brief, role, prompt, context)
    files, archive, registry = evidence
    initial = {**files, 'archive.json': json.dumps(archive)} if role == 'experiment_manager' else {'feedback.json': '{}'}
    artifacts = ['experiment.json', 'experiment-evidence.json'] if role == 'experiment_manager' else ['analysis.md']
    provider = provider_for(tmp_path, monkeypatch, request_limit=None)
    calls = []
    def transport(payload):
        calls.append(deepcopy(payload))
        assert request_characters(payload['input'], payload['instructions'], payload.get('tools')) <= provider.max_input_characters
        users = [r['content'] for r in payload['input']
                 if r.get('role') == 'user' and isinstance(r.get('content'), str)
                 and not r['content'].startswith('Tool result for ')]
        assert any(task in text and all(p in text for p in checker.packets.values()) for text in users)
        if len(calls) == 1:
            file_path = '/archive.json' if role == 'experiment_manager' else '/feedback.json'
            return tool_response(backend, 'read_file', {'file_path': file_path, 'offset': 0, 'limit': 10}, 'read')
        assert len(calls) == 2
        name, args = ('submit_experiment', arguments(registry)) if role == 'experiment_manager' else (
            'submit_analysis', {'content': 'Transport fixture only; no scientific conclusion.'})
        return tool_response(backend, name, args, 'submitted')
    monkeypatch.setattr(provider, '_transport', transport)
    with provider.role_budget(role, max_requests=4, timeout_seconds=60):
        result = DeepAgentsWorker(provider, backend, explicit_submission=True).run(
            role, prompt, tmp_path / 'workers', evidence=context, initial_files=initial,
            required_artifacts=artifacts, research_handoff=brief)
    receipt = result.audit['research_handoff']
    assert len(calls) == len(receipt['deliveries']) == 2
    assert receipt['placement'] == checker.placement
    for row in receipt['deliveries']:
        assert row['status'] == 'delivered_complete' and not row['understanding_verified']
        assert row['placement'] == checker.placement and row['documents'] == checker.contract['documents']
    starts = [row for row in provider.records if row['event'] == 'request_start']
    assert len(starts) == 2 and len({row['role_budget']['id'] for row in starts}) == 1
    assert all(row['role_budget']['max_requests'] == 4 for row in starts)


@pytest.mark.parametrize('name', ['research_synthesis', 'frozen_diagnosis'])
def test_swapped_packet_omission_cannot_be_replaced_by_tool_output(name):
    task, brief = documents()
    prompt, context = direct_handoff(task, brief)
    checker = ResearchHandoffContext(brief, 'experiment_manager', prompt, context)
    whole = prompt + '\n' + context
    packet = checker.packets[name]
    with pytest.raises(ProviderError, match='absent'):
        checker.before_request([{'role': 'user', 'content': whole.replace(packet, '')},
                                {'role': 'user', 'content': 'Tool result for read_file: ' + packet}])
    assert not checker.summary()['deliveries']


def test_forged_or_partial_evidence_still_fails_integrity():
    task, brief = documents()
    prompt, context = direct_handoff(task, brief)
    with pytest.raises(ProviderError, match='differs'):
        ResearchHandoffContext(brief, 'experiment_manager', prompt, context[:-1])


def test_neither_placement_fits_without_increasing_any_bound():
    _, brief = documents()
    with pytest.raises(ProviderError, match='either placement') as caught:
        direct_handoff('T' * 39000, brief)
    assert caught.value.category == 'context_budget'


def test_swapped_packets_still_use_original_whole_request_guard(tmp_path, monkeypatch, evidence):
    task, brief = documents()
    prompt, context = direct_handoff(task, brief)
    provider = provider_for(tmp_path, monkeypatch, request_limit=None)
    provider.max_input_characters = 30000
    monkeypatch.setattr(provider, '_transport', lambda _: pytest.fail('Oversized input reached transport'))
    files, archive, _ = evidence
    with pytest.raises(ProviderError) as caught:
        DeepAgentsWorker(provider, 'json_action', explicit_submission=True).run(
            'experiment_manager', prompt, tmp_path / 'workers', evidence=context,
            initial_files={**files, 'archive.json': json.dumps(archive)},
            required_artifacts=['experiment.json', 'experiment-evidence.json'], research_handoff=brief)
    assert caught.value.category == 'context_budget' and provider.request_count == 0
