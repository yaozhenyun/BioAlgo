
"""Run the bound worker graphs with scripted responses and exact tool evidence."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, '/opt/bioalgo/cna_wgd_agent/tests')

from bioalgo import wgd_task, workers
from bioalgo.campaign_limits import campaign_limits
from bioalgo.provider import ProviderError
from bioalgo.workers import DeepAgentsWorker
from test_analysis_submission import bound_tools, provider_for, tool_response
from test_campaign_optional_analysis import test_repeated_unavailable_analysis_still_stops_at_five_rounds as five_round_fixture
from test_copykat_campaign_flow import framework
from test_denovo_campaign import design
from test_experiment_manager import proposal

UNRESTRICTED = {'mode': 'unrestricted', 'context_target_characters': 120000, 'context_hard_characters': None}
PACED = {**UNRESTRICTED, 'planning_pacing': True}


def provider_fixture(path, monkeypatch, paced=True):
    provider = provider_for(path, monkeypatch)
    provider.engineering_limits = PACED if paced else UNRESTRICTED
    provider.unrestricted = True
    provider.reasoning_effort = 'max'
    provider.max_output_tokens = None
    provider.generation_timeout = None
    provider.max_input_characters = None
    return provider


def specimen(role):
    if role == 'idea_generator':
        sources = {'sources': [{'source_id': x} for x in ('PMID:1', 'PMID:2', 'PMID:3')]}
        return ('submit_ideas', 'design-proposal.json', {'content': json.dumps(design())},
                {'task_contract.md': wgd_task.CONTRACT, 'sources/index.json': json.dumps(sources)},
                wgd_task.worker_prompt(role, 'Create a complete test design.'))
    if role == 'experiment_manager':
        return ('submit_experiment', 'experiment.json', proposal(),
                {'archive.json': json.dumps([{'id': 'base', 'correctness': 'passed'}])}, 'Choose one experiment.')
    return ('submit_review', 'review.json', {'content': json.dumps({'blockers': [], 'recommendations': []})},
            {'design.md': 'Offline review fixture.'}, 'Review the proposed evidence and report findings.')


def worker_run(provider, backend, role, base):
    _, artifact, _, initial, prompt = specimen(role)
    worker = DeepAgentsWorker(provider, backend, explicit_submission=True)
    return worker.run(role, prompt, base, required_artifacts=[artifact], initial_files=initial)


@pytest.mark.parametrize('backend', ['native', 'json_action'])
@pytest.mark.parametrize('role, cap', [('idea_generator', 8), ('experiment_manager', 8), ('code_reviewer', 12)])
def test_paced_stage_forces_full_valid_submission_under_both_backends(tmp_path, monkeypatch, backend, role, cap):
    provider = provider_fixture(tmp_path, monkeypatch)
    tool, artifact, args, initial, _ = specimen(role)
    path = '/' + next(iter(initial))
    calls = []

    def transport(payload):
        names = bound_tools(payload, backend)
        calls.append(names)
        if len(calls) <= cap:
            assert 'read_file' in names
            assert provider.reasoning_effort == 'low' and provider.generation_timeout == 180
            assert provider.max_output_tokens == 4096
            return tool_response(backend, 'read_file', {'file_path': path}, 'read-' + str(len(calls)))
        assert len(calls) == cap + 1 and names == {tool}
        assert provider.reasoning_effort == 'high' and provider.generation_timeout == 2400
        assert provider.max_output_tokens is None
        return tool_response(backend, tool, args, 'accepted')

    monkeypatch.setattr(provider, '_transport', transport)
    result = worker_run(provider, backend, role, tmp_path / 'workspace')
    assert (Path(result.workspace) / artifact).is_file()
    assert len(calls) == cap + 1
    assert (provider.reasoning_effort, provider.generation_timeout, provider.max_output_tokens) == ('max', None, None)


@pytest.mark.parametrize('backend', ['native', 'json_action'])
def test_verified_rejection_allows_one_targeted_read_before_resubmission(tmp_path, monkeypatch, backend):
    provider = provider_fixture(tmp_path, monkeypatch)
    tool, artifact, args, _, _ = specimen('experiment_manager')
    calls = []

    def transport(payload):
        names = bound_tools(payload, backend)
        calls.append(names)
        n = len(calls)
        if n <= 8:
            assert 'read_file' in names
            return tool_response(backend, 'read_file', {'file_path': '/archive.json'}, 'gather-' + str(n))
        if n == 9:
            assert names == {tool}
            return tool_response(backend, tool, proposal('unknown-parent'), 'rejected-parent')
        if n == 10:
            assert 'read_file' in names and tool not in names and 'ls' not in names
            assert provider.reasoning_effort == 'low'
            assert 'unknown-parent' in json.dumps(payload['input'])
            return tool_response(backend, 'read_file', {'file_path': '/archive.json'}, 'targeted-read')
        assert n == 11 and names == {tool}
        return tool_response(backend, tool, args, 'accepted')

    monkeypatch.setattr(provider, '_transport', transport)
    result = worker_run(provider, backend, 'experiment_manager', tmp_path / 'workspace')
    assert json.loads((Path(result.workspace) / artifact).read_text())['parent_id'] == 'base'
    assert len(calls) == 11 and len(list((tmp_path / 'workspace').glob('session_*'))) == 1


def test_active_investigation_time_independently_opens_submission(tmp_path, monkeypatch):
    provider = provider_fixture(tmp_path, monkeypatch)
    now = [10.0]
    monkeypatch.setattr(workers, 'time', SimpleNamespace(monotonic=lambda: now[0]))
    calls = []
    tool, artifact, args, _, _ = specimen('experiment_manager')

    def transport(payload):
        names = bound_tools(payload, 'json_action')
        calls.append(names)
        if len(calls) <= 3:
            assert 'read_file' in names
            now[0] += 161.0
            return tool_response('json_action', 'read_file', {'file_path': '/archive.json'}, str(len(calls)))
        assert len(calls) == 4 and names == {tool}
        return tool_response('json_action', tool, args, 'complete')

    monkeypatch.setattr(provider, '_transport', transport)
    result = worker_run(provider, 'json_action', 'experiment_manager', tmp_path / 'workspace')
    assert (Path(result.workspace) / artifact).is_file() and len(calls) == 4


def test_submission_exhaustion_does_not_create_a_proposal(tmp_path, monkeypatch):
    provider = provider_fixture(tmp_path, monkeypatch)
    calls = []

    def transport(payload):
        names = bound_tools(payload, 'json_action')
        calls.append(names)
        if len(calls) <= 8:
            return tool_response('json_action', 'read_file', {'file_path': '/archive.json'}, str(len(calls)))
        assert names == {'submit_experiment'}
        return tool_response('json_action', 'read_file', {'file_path': '/archive.json'}, str(len(calls)))

    monkeypatch.setattr(provider, '_transport', transport)
    with pytest.raises(ProviderError, match='three submission calls') as captured:
        worker_run(provider, 'json_action', 'experiment_manager', tmp_path / 'workspace')
    assert captured.value.category == 'role_request_limit'
    assert len(calls) == 11 and not list((tmp_path / 'workspace').rglob('experiment.json'))


def test_five_planning_cycles_use_fewer_requests_with_identical_scripted_responses(tmp_path, monkeypatch):
    results = {}
    for paced in (False, True):
        total = 0
        for cycle in range(5):
            for role in ('idea_generator', 'experiment_manager'):
                path = tmp_path / str(paced) / str(cycle) / role
                path.mkdir(parents=True)
                provider = provider_fixture(path, monkeypatch, paced=paced)
                tool, artifact, args, initial, _ = specimen(role)
                calls = []

                def transport(payload):
                    names = bound_tools(payload, 'json_action')
                    calls.append(names)
                    if len(calls) <= 20 and 'read_file' in names:
                        return tool_response('json_action', 'read_file', {'file_path': '/' + next(iter(initial))},
                                             'read-' + str(len(calls)))
                    assert tool in names
                    return tool_response('json_action', tool, args, 'complete')

                monkeypatch.setattr(provider, '_transport', transport)
                result = worker_run(provider, 'json_action', role, path / 'workspace')
                assert (Path(result.workspace) / artifact).is_file()
                total += len(calls)
        results[paced] = total
    assert results == {False: 210, True: 90}


def test_paced_campaign_keeps_five_evaluated_rounds(framework, monkeypatch):
    framework[1]['engineering_limits'] = PACED
    five_round_fixture(framework, monkeypatch)


def test_pacing_only_limits_repeat_loops_in_explicit_configuration():
    previous = campaign_limits({'engineering_limits': UNRESTRICTED})
    current = campaign_limits({'engineering_limits': PACED})
    assert {k: v for k, v in current.items() if previous[k] != v} == {
        'model_submission_attempts': 2, 'proposal_revision_attempts': 2, 'review_repair_attempts': 2,
    }


@pytest.mark.parametrize('backend', ['native', 'json_action'])
def test_paced_forced_review_still_receives_full_large_packet(tmp_path, monkeypatch, backend):
    from dataclasses import asdict
    from bioalgo.design_review import design_review_packet, validate_design_review_result
    from bioalgo.engineering_limits import scope
    from test_large_json_snapshot import FILES, LARGE, content, run_fresh

    provider = provider_fixture(tmp_path, monkeypatch)
    files = dict(FILES, **{'experiment.json': content()})
    packet, contract = design_review_packet(files)
    assert len(packet) > 64000
    monkeypatch.setitem(workers.ReaderPacing.roles, 'code_reviewer', 1)
    calls = []

    def transport(payload):
        names = bound_tools(payload, backend)
        calls.append(names)
        assert any(packet in row.get('content', '') for row in payload['input'] if isinstance(row.get('content'), str))
        if len(calls) == 1:
            return tool_response(backend, 'read_json', {'path': 'experiment.json', 'pointer': '/tail/measurement'}, 'read')
        assert len(calls) == 2 and names == {'submit_review'}
        assert str(LARGE['tail']['measurement']) in json.dumps(payload['input'])
        return tool_response(backend, 'submit_review', {'document': {'blockers': [], 'recommendations': []}}, 'review')

    monkeypatch.setattr(provider, '_transport', transport)
    with provider.role_budget('code_reviewer', max_requests=None, timeout_seconds=None, unrestricted=True):
        result = run_fresh(provider, backend, tmp_path / 'workspace', files=files)
    with scope(PACED):
        assert validate_design_review_result(asdict(result), contract, files) == {'blockers': [], 'recommendations': []}
    assert len(calls) == len(result.audit['design_review']['deliveries']) == 2


@pytest.mark.parametrize('backend', ['native', 'json_action'])
def test_early_readiness_enters_protected_submission_without_spending_remaining_reads(tmp_path, monkeypatch, backend):
    provider = provider_fixture(tmp_path, monkeypatch)
    tool, artifact, args, _, _ = specimen('idea_generator')
    calls = []

    def transport(payload):
        names = bound_tools(payload, backend)
        calls.append(names)
        if len(calls) == 1:
            assert 'ready_for_submission' in names and tool not in names
            assert provider.max_output_tokens == 4096
            return tool_response(backend, 'ready_for_submission', {}, 'ready')
        assert len(calls) == 2 and names == {tool}
        assert provider.reasoning_effort == 'high' and provider.generation_timeout == 2400
        assert provider.max_output_tokens is None
        return tool_response(backend, tool, args, 'complete')

    monkeypatch.setattr(provider, '_transport', transport)
    result = worker_run(provider, backend, 'idea_generator', tmp_path / 'workspace')
    assert (Path(result.workspace) / artifact).is_file() and len(calls) == 2
