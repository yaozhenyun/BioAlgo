"""Actual bound worker graphs and shared-round accounting with scripted model replies."""
import hashlib
import json
from pathlib import Path
import sys
from urllib.error import URLError

import pytest

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, '/opt/bioalgo/cna_wgd_agent/tests')

from bioalgo import copykat_campaign as campaign
from bioalgo.campaign_limits import campaign_limits, RoundModelBudget
from bioalgo.engineering_limits import scope
from bioalgo.provider import ProviderError
from bioalgo.worker_documents import WorkerEvidence
from bioalgo.workers import DeepAgentsWorker
from test_analysis_submission import provider_for, tool_response, text_response, bound_tools
from test_planning_pacing import PACED, specimen
from test_copykat_campaign_flow import framework
from test_experiment_manager import proposal

EFFICIENT = {**PACED, 'efficient_rounds': True}


def efficient_provider(path, monkeypatch):
    provider = provider_for(path, monkeypatch)
    provider.engineering_limits = EFFICIENT
    provider.unrestricted = True
    provider.reasoning_effort = 'max'
    provider.max_output_tokens = None
    provider.generation_timeout = None
    provider.max_input_characters = None
    return provider


def inputs_for(role):
    if role == 'performance_analyst':
        return ('submit_analysis', ['analysis.md'], {'content': 'Fixture evidence remains unqualified.'},
                {'candidate.py': 'value = 1\n', 'design.md': 'Fixture design.'}, 'Interpret only fixture evidence.')
    if role == 'developer':
        return ('submit_candidate', ['candidate.py', 'design.md'],
                {'candidate_edits': [{'old_string': 'value = 0', 'new_string': 'value = 1'}],
                 'design_content': 'Complete model-authored fixture design.'},
                {'candidate.py': 'value = 0\n'}, 'Implement and submit the approved fixture change.')
    tool, artifact, args, initial, prompt = specimen(role)
    return tool, [artifact], args, initial, prompt


@pytest.mark.parametrize('backend', ['native', 'json_action'])
@pytest.mark.parametrize('role', ['idea_generator', 'experiment_manager', 'code_reviewer', 'developer', 'performance_analyst'])
def test_complete_first_response_uses_one_request_and_contains_exact_initial_evidence(tmp_path, monkeypatch, backend, role):
    provider = efficient_provider(tmp_path, monkeypatch)
    tool, artifacts, args, initial, prompt = inputs_for(role)
    calls = []

    def transport(payload):
        calls.append(payload)
        names = bound_tools(payload, backend)
        assert tool in names and 'read_batch' in names and 'ready_for_submission' not in names
        from bioalgo.workers import DEVELOPER_OUTPUT_TOKENS, MANAGER_OUTPUT_TOKENS, REVIEW_NAVIGATION_OUTPUT_TOKENS
        expected = {'experiment_manager': MANAGER_OUTPUT_TOKENS, 'code_reviewer': REVIEW_NAVIGATION_OUTPUT_TOKENS,
                    'developer': DEVELOPER_OUTPUT_TOKENS}.get(role)
        assert provider.reasoning_effort == 'high' and provider.max_output_tokens == expected
        assert payload.get('max_output_tokens') == expected
        serialized = json.dumps(payload['input'])
        assert 'controller_initial_evidence_packet_v1' in serialized
        for text in initial.values():
            assert hashlib.sha256(text.encode()).hexdigest() in serialized
        return tool_response(backend, tool, args, 'complete')

    monkeypatch.setattr(provider, '_transport', transport)
    budgets = campaign_limits({'engineering_limits': EFFICIENT})['role_budgets']
    with provider.role_budget(role, **budgets[role]):
        result = DeepAgentsWorker(provider, backend, explicit_submission=True).run(
            role, prompt, tmp_path / 'workspace', required_artifacts=artifacts, initial_files=initial)
    assert len(calls) == provider.request_count == 1
    assert all((Path(result.workspace) / name).is_file() for name in artifacts)
    assert provider.reasoning_effort == 'max' and provider.generation_timeout is None


@pytest.mark.parametrize('backend', ['native', 'json_action'])
def test_independent_source_and_numeric_reads_complete_in_one_batch_then_submit(tmp_path, monkeypatch, backend):
    provider = efficient_provider(tmp_path, monkeypatch)
    initial = {'candidate.py': 'value = 1\n', 'design.md': 'Bound fixture design',
               'feedback.json': '{"identity":{"candidate_id":"exact"},"score":0.3123456789012345}'}
    calls = []

    def transport(payload):
        calls.append(payload)
        if len(calls) == 1:
            return tool_response(backend, 'read_batch', {'requests': [
                {'path': 'candidate.py', 'start_line': 1, 'end_line': 1},
                {'path': 'feedback.json', 'pointer': '/score'},
            ]}, 'batch')
        assert '0.3123456789012345' in json.dumps(payload['input'])
        assert 'initial_reference_batch_v1' in json.dumps(payload['input'])
        return tool_response(backend, 'submit_analysis', {'content': 'Fixture score remains an exact observation.'}, 'submit')

    monkeypatch.setattr(provider, '_transport', transport)
    with provider.role_budget('performance_analyst', **campaign_limits({'engineering_limits': EFFICIENT})['role_budgets']['performance_analyst']):
        result = DeepAgentsWorker(provider, backend, explicit_submission=True).run(
            'performance_analyst', 'Interpret exact supplied facts.', tmp_path / 'workspace',
            required_artifacts=['analysis.md'], initial_files=initial)
    assert provider.request_count == 2 and (Path(result.workspace) / 'analysis.md').is_file()


@pytest.mark.parametrize('backend', ['native', 'json_action'])
def test_repeated_reads_force_artifact_submission_without_another_navigation_loop(tmp_path, monkeypatch, backend):
    provider = efficient_provider(tmp_path, monkeypatch)
    tool, artifacts, args, initial, prompt = inputs_for('experiment_manager')
    calls = []

    def transport(payload):
        names = bound_tools(payload, backend)
        calls.append(names)
        if len(calls) <= 2:
            return tool_response(backend, 'read_batch', {'requests': [{'path': 'archive.json'}]}, str(len(calls)))
        assert {tool, 'read_file', 'read_json', 'read_batch'} <= names
        assert not {'ls', 'glob', 'grep', 'knowledge_search', 'probe_source'} & names
        return tool_response(backend, tool, args, 'complete')

    monkeypatch.setattr(provider, '_transport', transport)
    with provider.role_budget('experiment_manager', **campaign_limits({'engineering_limits': EFFICIENT})['role_budgets']['experiment_manager']):
        result = DeepAgentsWorker(provider, backend, explicit_submission=True).run(
            'experiment_manager', prompt, tmp_path / 'workspace', required_artifacts=artifacts, initial_files=initial)
    assert provider.request_count == 3
    assert result.audit['effective_model_bindings'][-1]['efficient_rounds']['repeated_read'] is True


def test_batch_reads_preserve_snapshots_and_reject_unapproved_paths(tmp_path):
    initial = {'candidate.py': 'value = 1\n', 'feedback.json': '{"x":4.25}'}
    for name, text in initial.items():
        (tmp_path / name).write_text(text)
    with scope(EFFICIENT):
        packet = WorkerEvidence(tmp_path, initial)
    (tmp_path / 'candidate.py').write_text('value = 999\n')
    (tmp_path / 'feedback.json').write_text('{"x":999}')
    result = json.loads(packet.read_batch([
        {'path': 'candidate.py'}, {'path': 'feedback.json', 'pointer': '/x'},
        {'path': '../outside'}, {'path': '/etc/passwd'},
    ]))['results']
    assert result[0]['content'] == 'value = 1\n'
    assert result[1]['value'] == 4.25
    assert result[2]['accepted'] is result[3]['accepted'] is False
    assert result[0]['sha256'] == hashlib.sha256(initial['candidate.py'].encode()).hexdigest()


def test_shared_round_budget_counts_transport_retries_and_preserves_remaining_across_roles(tmp_path, monkeypatch):
    provider = efficient_provider(tmp_path, monkeypatch)
    provider.max_retries = 1
    budget = RoundModelBudget(provider, 'round-001')
    budget.max_requests = 3
    calls = []

    def transport(payload):
        calls.append(payload)
        if len(calls) == 1:
            raise URLError('offline transient fixture')
        return text_response('Completed fixture response.')

    monkeypatch.setattr(provider, '_transport', transport)
    requested = {'max_requests': 6, 'timeout_seconds': 1800, 'unrestricted': True}
    with provider.role_budget('experiment_manager', **budget.stage_budget(requested)):
        provider.request('fixture', role='experiment_manager')
    assert budget.snapshot()['physical_requests'] == 2
    assert budget.stage_budget(requested)['max_requests'] == 1
    with provider.role_budget('developer', **budget.stage_budget(requested)):
        provider.request('fixture', role='developer')
    with pytest.raises(ProviderError) as error:
        budget.stage_budget(requested)
    assert error.value.category == 'role_request_limit'
    assert len(calls) == 3 and budget.snapshot()['by_role'] == {'experiment_manager': 2, 'developer': 1}
    fresh = RoundModelBudget(provider, 'round-002', fresh_design=True)
    assert fresh.snapshot()['physical_requests'] == 0 and fresh.max_requests == 36


def test_round_model_time_does_not_count_numerical_work_between_stages(tmp_path, monkeypatch):
    provider = efficient_provider(tmp_path, monkeypatch)
    budget = RoundModelBudget(provider, 'round-001')
    provider.records.extend([
        {'event': 'request_start', 'request_id': 'one', 'role': 'developer'},
        {'event': 'request_end', 'request_id': 'one', 'completion': 'received', 'latency_seconds': 120.0},
    ])
    state = budget.snapshot()
    assert state['model_seconds'] == 120 and state['remaining_model_seconds'] == 1680
    assert budget.stage_budget({'max_requests': 8, 'timeout_seconds': 1800, 'unrestricted': True})['timeout_seconds'] == 1680


@pytest.mark.parametrize('backend', ['native', 'json_action'])
def test_developer_corrects_rejected_source_in_same_session_and_keeps_design(tmp_path, monkeypatch, backend):
    provider = efficient_provider(tmp_path, monkeypatch)
    calls = []

    def transport(payload):
        calls.append(payload)
        if len(calls) == 1:
            return tool_response(backend, 'submit_candidate', {'design_content': 'Retained complete fixture design.'}, 'precheck')
        assert 'SyntaxError' in json.dumps(payload['input'])
        return tool_response(backend, 'submit_candidate', {
            'candidate_edits': [{'old_string': 'value = )', 'new_string': 'value = 1'}],
        }, 'repair')

    monkeypatch.setattr(provider, '_transport', transport)
    with provider.role_budget('developer', **campaign_limits({'engineering_limits': EFFICIENT})['role_budgets']['developer']):
        result = DeepAgentsWorker(provider, backend, explicit_submission=True).run(
            'developer', 'Implement and validate the fixture.', tmp_path / 'workspace',
            required_artifacts=['candidate.py', 'design.md'], initial_files={'candidate.py': 'value = )\n'})
    assert provider.request_count == 2
    assert (Path(result.workspace) / 'design.md').read_text() == 'Retained complete fixture design.'
    assert (Path(result.workspace) / 'candidate.py').read_text() == 'value = 1\n'
    assert len(list((tmp_path / 'workspace').glob('session_*'))) == 1


def packet_files(payload):
    for message in payload['input']:
        content = message.get('content')
        if isinstance(content, str) and '<controller_initial_evidence>\n' in content:
            raw = content.split('<controller_initial_evidence>\n', 1)[1].split('\n</controller_initial_evidence>', 1)[0]
            packet = json.loads(raw)
            return {row['path']: row['content'] for row in packet['references'] if row['delivery'] == 'complete'}
    return {}


@pytest.mark.parametrize('backend', ['native', 'json_action'])
def test_five_full_campaign_rounds_use_actual_workers_and_keep_all_measurement_gates(framework, monkeypatch, backend):
    from bioalgo.planning_evidence import load_evidence_registry
    from bioalgo.autonomy_seal import verify_events
    from bioalgo.experiment_manager import CandidateArchive
    root, config, _, replays = framework
    config['max_rounds'] = 5
    config['engineering_limits'] = EFFICIENT
    provider = efficient_provider(root, monkeypatch)
    provider.model = 'fixture'
    from bioalgo.model_selection import API_DESTINATIONS
    provider.base_url = API_DESTINATIONS['tsinghua']
    provider.capability_check = lambda: {'supported': True, 'backend': backend}
    monkeypatch.setattr(campaign, 'provider_for', lambda *_: provider)
    monkeypatch.setattr(campaign, 'DeepAgentsWorker', DeepAgentsWorker)
    evaluate = campaign.evaluate_panel

    def no_gain(*args, **kwargs):
        result = evaluate(*args, **kwargs)
        for row in result['rows']:
            row['candidate'] = dict(row['CopyKAT'])
        return result

    monkeypatch.setattr(campaign, 'evaluate_panel', no_gain)
    calls = []

    def transport(payload):
        role = provider.role_budget_snapshot()['role']
        calls.append(role)
        if role == 'researcher':
            return tool_response(backend, 'submit_evidence', {'content': 'Frozen fixture evidence with no scientific qualification claim.'}, 'research')
        names = bound_tools(payload, backend)
        files = packet_files(payload)
        if role == 'experiment_manager':
            archive = json.loads(files['archive.json'])
            selected = archive[-1]['id']
            task = next(message['content'] for message in payload['input']
                        if isinstance(message.get('content'), str)
                        and '<controller_planning_navigation>\n' in message['content'])
            navigation = json.loads(task.split('<controller_planning_navigation>\n', 1)[1]
                                    .split('\n</controller_planning_navigation>', 1)[0])
            source = next(row for row in navigation['candidates'] if row['candidate_id'] == selected)
            targets = source['failed_or_unknown_targets']
            target = targets[0] if targets else {'pointer': '/qualified', 'value': True}
            ref = {'scope': 'selected_parent', 'candidate_id': selected,
                   'code_sha256': source['code_sha256'], 'pointer': target['pointer'],
                   'claimed_value': target['value']}
            action = 'explore' if 'the action must be explore' in json.dumps(payload) else 'refine'
            args = {**proposal(selected, action), 'evidence_refs': [ref], 'target_checks': [ref] if targets else []}
            return tool_response(backend, 'submit_experiment', args, 'plan')
        if role == 'code_reviewer':
            return tool_response(backend, 'submit_review', {'document': {'blockers': [], 'recommendations': []}}, 'review')
        if role == 'developer':
            original = files['candidate.py']
            revision = int(original.strip().split('=')[1]) + 1
            return tool_response(backend, 'submit_candidate', {
                'candidate_edits': [{'old_string': original.strip(), 'new_string': 'revision=' + str(revision)}],
                'design_content': 'Complete fixture implementation of the accepted proposal.',
            }, 'code')
        assert role == 'performance_analyst' and 'submit_analysis' in names
        return tool_response(backend, 'submit_analysis', {'content': 'Fixture measurements remain unqualified; no gain was measured.'}, 'analysis')

    monkeypatch.setattr(provider, '_transport', transport)
    result = campaign.run_campaign(root, config, 'efficient-five-rounds')
    assert result['status'] == 'not_qualified' and result['rounds'] == result['measured_candidate_count'] == 5, result
    folder = root / 'runs/efficient-five-rounds'
    for number in range(1, 6):
        usage = json.loads((folder / f'round-{number:03d}-model-usage.json').read_text())
        assert usage['physical_requests'] == 5
        assert usage['by_role'] == {'experiment_manager': 1, 'code_reviewer': 2, 'developer': 1, 'performance_analyst': 1}
    assert calls.count('performance_analyst') == calls.count('developer') == 5
    assert provider.request_count == 26
    assert len(CandidateArchive(folder / 'archive').records()) == 6
    assert not replays and not list(folder.glob('*delivery'))
    events = verify_events(folder)
    assert sum(row['event'] == 'model_stage_usage' for row in events) == 25
    assert events[-1]['event'] == 'terminal_not_qualified'


@pytest.mark.parametrize('lane', ['parent', 'denovo'])
def test_historical_large_initial_references_are_preloaded_with_exact_source_bindings(tmp_path, lane):
    fixture = json.loads((Path(__file__).parents[1] / 'evidence/historical-worker-inputs.json').read_text())[lane]
    files = fixture['files']
    for name, text in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    with scope(EFFICIENT):
        evidence = WorkerEvidence(tmp_path, files)
        raw = evidence.packet('Prepare a complete scientific proposal from the approved evidence.')
    packet = json.loads(raw)
    assert len(raw) < 105000
    assert {row['path'] for row in packet['references']} == set(files)
    for row in packet['references']:
        original = files[row['path']]
        assert row['sha256'] == hashlib.sha256(original.encode()).hexdigest()
        if row['delivery'] == 'complete':
            assert row['content'] == original
        for segment in row.get('segments', []):
            assert segment['content'] == ''.join(original.splitlines(keepends=True)[segment['line_start']-1:segment['line_end']])
    assert any(row['delivery'] == 'complete' for row in packet['references'])
    if lane == 'parent':
        assert any(row['delivery'] == 'source_excerpts' for row in packet['references'])
    else:
        reading = next(row for row in packet['references'] if row['path'] == 'sources/reading-packet.md')
        assert reading['delivery'] == 'complete'


@pytest.mark.parametrize('backend', ['native', 'json_action'])
def test_direct_review_preserves_the_complete_large_mandatory_design(tmp_path, monkeypatch, backend):
    from dataclasses import asdict
    from bioalgo.design_review import design_review_packet, validate_design_review_result
    from test_large_json_snapshot import FILES, content, run_fresh
    provider = efficient_provider(tmp_path, monkeypatch)
    files = dict(FILES, **{'experiment.json': content()})
    packet, contract = design_review_packet(files)
    assert len(packet) > 64000
    calls = []

    def transport(payload):
        calls.append(payload)
        assert any(packet in item.get('content', '') for item in payload['input']
                   if isinstance(item.get('content'), str))
        return tool_response(backend, 'submit_review', {'document': {'blockers': [], 'recommendations': []}}, 'complete')

    monkeypatch.setattr(provider, '_transport', transport)
    with provider.role_budget('code_reviewer', **campaign_limits({'engineering_limits': EFFICIENT})['role_budgets']['code_reviewer']):
        result = run_fresh(provider, backend, tmp_path / 'workspace', files=files)
    with scope(EFFICIENT):
        assert validate_design_review_result(asdict(result), contract, files) == {'blockers': [], 'recommendations': []}
    assert len(calls) == len(result.audit['design_review']['deliveries']) == 1
