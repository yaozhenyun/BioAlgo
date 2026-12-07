"""C10 lossless framing relocation; mock transport, no scientific execution."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import socket

import pytest
from bioalgo.campaign_planning import proposal_revision_prompt
from bioalgo.provider import ProviderError
from bioalgo.research_handoff import DIRECT_FRAMING, ResearchHandoffContext, _parts, direct_handoff, make_handoff
from bioalgo.worker_context import request_characters
from bioalgo.workers import DeepAgentsWorker
from test_analysis_submission import provider_for, tool_response
from test_planning_evidence import evidence, arguments

FIXTURE = Path(__file__).parent / 'fixtures' / 'research_handoff_c10'
MANIFEST = json.loads((FIXTURE / 'manifest.json').read_text())


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def blocked(*args, **kwargs):
        raise AssertionError('Offline handoff tests must not open network sockets')
    monkeypatch.setattr(socket.socket, 'connect', blocked)
    monkeypatch.setattr(socket, 'create_connection', blocked)


def text(name):
    binding = MANIFEST['files'][name]
    raw = (FIXTURE / binding['file']).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == binding['sha256']
    assert len(raw) == binding['bytes']
    value = raw.decode('utf-8')
    assert len(value) == binding['characters']
    return value


def documents():
    base = text('manager_base_prompt')
    revision = proposal_revision_prompt(base, json.loads(text('review')))
    return base, revision, make_handoff(text('research'), text('lessons'))


def whole(prompt, evidence):
    return prompt + '\n<untrusted_evidence>\n' + evidence + '\n</untrusted_evidence>'


def test_actual_c10_revision_fits_by_moving_only_complete_framing():
    base, revision, brief = documents()
    original = deepcopy(brief)
    packets, _ = _parts(brief)
    assert (len(base), len(revision), len(DIRECT_FRAMING)) == (24499, 27116, 269)
    assert len(packets['research_synthesis']) == 12712 and len(packets['frozen_diagnosis']) == 15598
    assert len(revision + DIRECT_FRAMING + packets['frozen_diagnosis']) == 42983
    assert len(revision + DIRECT_FRAMING + packets['research_synthesis']) == 40097
    prompt, context = direct_handoff(revision, brief)
    assert prompt == revision + packets['research_synthesis']
    assert context == DIRECT_FRAMING + packets['frozen_diagnosis']
    assert (len(prompt), len(context)) == (39828, 15867)
    checker = ResearchHandoffContext(brief, 'experiment_manager', prompt, context)
    assert checker.framing_location == 'evidence'
    assert checker.placement == {'task': 'research_synthesis', 'evidence': 'frozen_diagnosis'}
    checker.before_request([{'role': 'user', 'content': whole(prompt, context)}])
    assert brief == original and checker.summary()['deliveries'] == []


@pytest.mark.parametrize('base_kind,task_packet', [('short', 'frozen_diagnosis'), ('actual', 'research_synthesis')])
def test_both_original_placements_remain_byte_exact_and_preferred(base_kind, task_packet):
    base, _, brief = documents()
    base = 'Fixed task.' if base_kind == 'short' else base
    packets, _ = _parts(brief)
    other = 'research_synthesis' if task_packet == 'frozen_diagnosis' else 'frozen_diagnosis'
    prompt, context = direct_handoff(base, brief)
    assert prompt == base + DIRECT_FRAMING + packets[task_packet]
    assert context == packets[other]
    checker = ResearchHandoffContext(brief, 'experiment_manager', prompt, context)
    assert checker.framing_location == 'task'
    assert checker.placement == {'task': task_packet, 'evidence': other}


@pytest.mark.parametrize('backend', ['native', 'json_action'])
@pytest.mark.parametrize('role', ['experiment_manager', 'performance_analyst'])
def test_complete_c10_revision_reaches_every_actual_worker_request(tmp_path, monkeypatch, evidence, backend, role):
    _, revision, brief = documents()
    prompt, context = direct_handoff(revision, brief)
    checker = ResearchHandoffContext(brief, role, prompt, context)
    files, archive, registry = evidence
    initial = ({**files, 'archive.json': json.dumps(archive),
                'proposal_review.json': text('review'), 'previous_experiment.json': text('previous_experiment')}
               if role == 'experiment_manager' else {'feedback.json': '{}'})
    artifacts = ['experiment.json', 'experiment-evidence.json'] if role == 'experiment_manager' else ['analysis.md']
    provider = provider_for(tmp_path, monkeypatch, request_limit=None)
    provider.max_input_characters = 180000
    calls = []
    def transport(payload):
        calls.append(deepcopy(payload))
        total = request_characters(payload['input'], payload['instructions'], payload.get('tools'))
        assert total <= 180000
        users = [row['content'] for row in payload['input']
                 if row.get('role') == 'user' and isinstance(row.get('content'), str)
                 and not row['content'].startswith('Tool result for ')]
        delivered = [message for message in users if prompt in message and context in message]
        assert len(delivered) == 1
        assert all(delivered[0].count(packet) == 1 for packet in checker.packets.values())
        assert delivered[0].count(DIRECT_FRAMING) == 1
        # 40k bounds the unchanged prompt entry, not the final combined user message.
        assert len(prompt) == 39828 and len(delivered[0]) > 40000
        if len(calls) == 1:
            path = '/archive.json' if role == 'experiment_manager' else '/feedback.json'
            return tool_response(backend, 'read_file', {'file_path': path, 'offset': 0, 'limit': 10}, 'read')
        assert len(calls) == 2
        name, args = ('submit_experiment', arguments(registry)) if role == 'experiment_manager' else (
            'submit_analysis', {'content': 'Mock transport check only, no scientific finding.'})
        return tool_response(backend, name, args, 'submitted')
    monkeypatch.setattr(provider, '_transport', transport)
    with provider.role_budget(role, max_requests=4, timeout_seconds=60):
        result = DeepAgentsWorker(provider, backend, explicit_submission=True).run(
            role, prompt, tmp_path / 'workers', evidence=context, initial_files=initial,
            required_artifacts=artifacts, research_handoff=brief)
    receipt = result.audit['research_handoff']
    assert len(calls) == len(receipt['deliveries']) == 2
    assert receipt['framing_location'] == 'evidence' and receipt['placement'] == checker.placement
    for delivery in receipt['deliveries']:
        assert delivery['status'] == 'delivered_complete' and delivery['understanding_verified'] is False
        assert delivery['framing_location'] == 'evidence'
        assert delivery['documents'] == checker.contract['documents']
    starts = [row for row in provider.records if row['event'] == 'request_start']
    assert len(starts) == 2 and len({row['role_budget']['id'] for row in starts}) == 1
    assert all(row['role_budget']['max_requests'] == 4 for row in starts)
    for name, content in initial.items():
        assert Path(result.workspace, name).read_bytes() == content.encode('utf-8')


@pytest.mark.parametrize('damage', ['missing_framing', 'changed_framing', 'moved_framing', 'task_packet', 'evidence_packet'])
def test_constructor_rejects_wrong_framing_location_and_partial_packets(damage):
    _, revision, brief = documents()
    prompt, context = direct_handoff(revision, brief)
    if damage == 'missing_framing': context = context[len(DIRECT_FRAMING):]
    elif damage == 'changed_framing': context = context.replace('untrusted evidence', 'trusted evidence')
    elif damage == 'moved_framing':
        prompt += DIRECT_FRAMING
        context = context[len(DIRECT_FRAMING):]
    elif damage == 'task_packet': prompt = prompt[:-1]
    else: context = context[:-1]
    with pytest.raises(ProviderError, match='differs') as caught:
        ResearchHandoffContext(brief, 'experiment_manager', prompt, context)
    assert caught.value.category == 'context_integrity'


@pytest.mark.parametrize('part', ['framing', 'research_synthesis', 'frozen_diagnosis', 'base_prompt'])
def test_actual_request_cannot_omit_or_replace_complete_inputs_with_tool_output(part):
    _, revision, brief = documents()
    prompt, context = direct_handoff(revision, brief)
    checker = ResearchHandoffContext(brief, 'experiment_manager', prompt, context)
    removed = DIRECT_FRAMING if part == 'framing' else revision if part == 'base_prompt' else checker.packets[part]
    message = whole(prompt, context)
    with pytest.raises(ProviderError, match='absent'):
        checker.before_request([{'role': 'user', 'content': message.replace(removed, '', 1)},
            {'role': 'user', 'content': 'Tool result for read_file: ' + removed}])
    assert not checker.summary()['deliveries']


def test_complete_inputs_must_reach_the_same_original_user_message():
    _, revision, brief = documents()
    prompt, context = direct_handoff(revision, brief)
    checker = ResearchHandoffContext(brief, 'experiment_manager', prompt, context)
    with pytest.raises(ProviderError, match='absent'):
        checker.before_request([{'role': 'user', 'content': prompt}, {'role': 'user', 'content': context}])


def test_fallback_task_boundary_and_one_character_overflow():
    _, revision, brief = documents()
    padded = revision + ' ' * 172
    prompt, context = direct_handoff(padded, brief)
    assert len(prompt) == 40000 and len(context) == 15867
    # C13 can distribute complete documents across bounded direct segments.
    task, evidence = direct_handoff(padded + ' ', brief)
    assert len(task) <= 40000 and len(evidence) <= 24000
    assert ResearchHandoffContext(brief, 'experiment_manager', task, evidence).segment_manifest is not None


def brief_with_diagnosis_packet_length(length):
    n = length - 200
    for _ in range(3):
        brief = make_handoff('R' * 100, 'L' * n)
        packets, _ = _parts(brief)
        n += length - len(packets['frozen_diagnosis'])
    assert len(packets['frozen_diagnosis']) == length
    return brief, packets


def test_fallback_evidence_boundary_is_enforced_independently_of_total_capacity():
    brief, packets = brief_with_diagnosis_packet_length(24000 - len(DIRECT_FRAMING))
    base = 'T' * (40000 - len(packets['research_synthesis']))
    prompt, context = direct_handoff(base, brief)
    assert (len(prompt), len(context)) == (40000, 24000)
    larger = make_handoff(brief['research'], brief['lessons'] + 'L')
    larger_packets, _ = _parts(larger)
    total = len(base[:-200]) + len(DIRECT_FRAMING) + sum(map(len, larger_packets.values()))
    assert total < 64000
    with pytest.raises(ProviderError, match='either placement'):
        direct_handoff(base[:-200], larger)
    assert len(base) + len(DIRECT_FRAMING) + sum(map(len, larger_packets.values())) > 64000
    with pytest.raises(ProviderError, match='either placement'):
        direct_handoff(base, larger)


def test_fallback_keeps_original_provider_whole_request_guard(tmp_path, monkeypatch, evidence):
    _, revision, brief = documents()
    prompt, context = direct_handoff(revision, brief)
    provider = provider_for(tmp_path, monkeypatch, request_limit=None)
    provider.max_input_characters = 50000
    monkeypatch.setattr(provider, '_transport', lambda _: pytest.fail('Oversized request reached transport'))
    files, archive, _ = evidence
    with pytest.raises(ProviderError) as caught:
        DeepAgentsWorker(provider, 'json_action', explicit_submission=True).run(
            'experiment_manager', prompt, tmp_path / 'workers', evidence=context,
            initial_files={**files, 'archive.json': json.dumps(archive)},
            required_artifacts=['experiment.json', 'experiment-evidence.json'], research_handoff=brief)
    assert caught.value.category == 'context_budget' and provider.request_count == 0


def controller_retry_suffix(error):
    from bioalgo.util import redact
    # Exact outer-submission suffix from copykat_campaign.model_stage.
    return '\nPrevious submission was rejected: ' + redact(error)[:3000] + (
        '\nCorrect the submission using the same supplied evidence and contract. '
        'Do not change the evaluator, archive or acceptance criteria.')


@pytest.mark.parametrize('backend', ['native', 'json_action'])
@pytest.mark.parametrize('layout', ['original_first', 'original_second', 'framing_fallback'])
def test_controller_outer_submission_suffix_keeps_complete_inputs_and_same_budget(tmp_path, monkeypatch, evidence, backend, layout):
    base, _, brief = documents()
    packets, _ = _parts(brief)
    if layout == 'original_first': base = 'Fixed task.'
    if layout == 'framing_fallback':
        # A transport-only capacity fixture leaves 250 characters for the real
        # controller suffix while still requiring relocation of 269 framing chars.
        base = 'T' * (39750 - len(packets['research_synthesis']))
    prompt, context = direct_handoff(base, brief)
    expected_framing = 'evidence' if layout == 'framing_fallback' else 'task'
    assert ResearchHandoffContext(brief, 'experiment_manager', prompt, context).framing_location == expected_framing
    suffix = controller_retry_suffix(ProviderError('model_output', 'x'))
    assert len(suffix) == 181 and len(prompt + suffix) <= 40000
    files, archive, registry = evidence
    initial = {**files, 'archive.json': json.dumps(archive)}
    provider = provider_for(tmp_path, monkeypatch, request_limit=None)
    calls = []
    def transport(payload):
        calls.append(deepcopy(payload))
        expected = prompt if len(calls) == 1 else prompt + suffix
        messages = [item['content'] for item in payload['input'] if item.get('role') == 'user'
                    and isinstance(item.get('content'), str) and not item['content'].startswith('Tool result for ')]
        assert any(expected in item and context in item for item in messages)
        assert all(any(packet in item for item in messages) for packet in packets.values())
        return tool_response(backend, 'submit_experiment', arguments(registry), 'mock-model-submission')
    monkeypatch.setattr(provider, '_transport', transport)
    worker = DeepAgentsWorker(provider, backend, explicit_submission=True)
    results = []
    with provider.role_budget('experiment_manager', max_requests=4, timeout_seconds=60):
        # Simulate the controller rejecting its first artifact after local tool
        # validation. It creates the bounded next worker using the exact suffix.
        for attempt in range(2):
            results.append(worker.run('experiment_manager', prompt if attempt == 0 else prompt + suffix,
                tmp_path / 'workers', evidence=context, initial_files=initial,
                required_artifacts=['experiment.json', 'experiment-evidence.json'], research_handoff=brief))
    assert len(calls) == provider.request_count == 2
    assert results[0].session_id != results[1].session_id
    for result in results:
        receipt = result.audit['research_handoff']
        assert receipt['framing_location'] == expected_framing and len(receipt['deliveries']) == 1
        assert receipt['deliveries'][0]['understanding_verified'] is False
    starts = [row for row in provider.records if row['event'] == 'request_start']
    assert len({row['role_budget']['id'] for row in starts}) == 1
    assert all(row['role_budget']['max_requests'] == 4 for row in starts)


@pytest.mark.parametrize('backend', ['native', 'json_action'])
def test_actual_c10_outer_suffix_still_obeys_prompt_entry_limit(tmp_path, monkeypatch, evidence, backend):
    _, revision, brief = documents()
    prompt, context = direct_handoff(revision, brief)
    suffix = controller_retry_suffix(ProviderError('model_output', 'x'))
    assert len(prompt + suffix) == 40009
    provider = provider_for(tmp_path, monkeypatch, request_limit=None)
    monkeypatch.setattr(provider, '_transport', lambda _: pytest.fail('Oversized task reached transport'))
    files, archive, _ = evidence
    with pytest.raises(ProviderError) as caught:
        DeepAgentsWorker(provider, backend, explicit_submission=True).run(
            'experiment_manager', prompt + suffix, tmp_path / 'workers', evidence=context,
            initial_files={**files, 'archive.json': json.dumps(archive)},
            required_artifacts=['experiment.json', 'experiment-evidence.json'], research_handoff=brief)
    assert caught.value.category == 'context_budget' and provider.request_count == 0
