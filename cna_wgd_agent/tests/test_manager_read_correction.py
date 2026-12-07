"""Manager format repair retains reads without changing strict evidence acceptance."""
from copy import deepcopy
from contextlib import nullcontext
import json
from pathlib import Path

import pytest

from bioalgo.provider import ProviderError
from bioalgo.workers import DeepAgentsWorker
from test_analysis_submission import provider_for, text_response, tool_response, bound_tools
from test_planning_evidence import evidence, arguments


def run_manager(provider, backend, folder, evidence):
    files, archive, _ = evidence
    return DeepAgentsWorker(provider, backend, explicit_submission=True).run(
        'experiment_manager', 'Inspect frozen evidence and submit the complete proposal.', folder,
        required_artifacts=['experiment.json', 'experiment-evidence.json'],
        initial_files={**files, 'archive.json': json.dumps(archive)})


@pytest.mark.parametrize('backend', ['native', 'json_action'])
@pytest.mark.parametrize('first_output', ['prose', 'malformed_read'])
def test_manager_reads_after_format_error_and_rejects_wrong_scalar_identity(
        tmp_path, monkeypatch, evidence, backend, first_output):
    files, archive, registry = evidence
    provider = provider_for(tmp_path, monkeypatch)
    calls = []
    expected = arguments(registry)
    def transport(payload):
        calls.append(deepcopy(payload))
        assert {'read_json', 'submit_experiment'} <= bound_tools(payload, backend)
        assert not bound_tools(payload, backend) & {'execute', 'task', 'write_file', 'edit_file'}
        assert 'evidence_refs' in json.dumps(payload) and 'target_checks' in json.dumps(payload)
        assert not list((tmp_path/'workers').rglob('experiment.json'))
        if len(calls) == 1:
            return text_response('I will read the frozen evidence.' if first_output == 'prose' else
                '{"tool":"read_json","arguments":{"path":"evidence/round-002.json"')
        if len(calls) in (2, 4):
            if len(calls) == 2:
                assert 'Continue reading required frozen evidence' in payload['input'][-1]['content']
                correction = payload['input'][-1]['content']
                assert 'six top-level rationale arguments' in correction
                assert 'Do not wrap them in content or experiment' in correction
                assert 'exact scalar values/types' in correction
                assert 'evidence_refs and target_checks' in correction
                assert 'selected-parent failed/unknown acceptance checks' in correction
            return tool_response(backend, 'read_json', {'path':'evidence/round-002.json',
                'pointer':'/checks/real_Macro_AUC'}, 'read-'+str(len(calls)))
        proposed = deepcopy(expected)
        if len(calls) == 3:
            proposed['evidence_refs'][0]['code_sha256'] = '0'*64
        else:
            assert len(calls) == 5
        return tool_response(backend, 'submit_experiment', proposed, 'submit-'+str(len(calls)))
    monkeypatch.setattr(provider, '_transport', transport)
    with provider.role_budget('experiment_manager', max_requests=16, timeout_seconds=300):
        result = run_manager(provider, backend, tmp_path/'workers', evidence)
    assert provider.request_count == 5 and len(list((tmp_path/'workers').glob('session_*'))) == 1
    doc = json.loads(Path(result.workspace,'experiment.json').read_text())
    assert doc == {k:v for k,v in expected.items() if k not in {'evidence_refs','target_checks'}}
    entries = result.audit['effective_model_bindings']
    assert any(any(v['name'] == 'read_json' and v['status'] == 'success' for v in e['tool_results']) for e in entries)
    assert not any(v['forced_submission'] for e in entries for v in e.get('submission_reserve', []))
    assert len({row['role_budget']['id'] for row in provider.records if row['event'] == 'request_start'}) == 1
    assert 'design_review' not in result.audit


@pytest.mark.parametrize('backend', ['native', 'json_action'])
def test_manager_last_three_requests_still_forbid_reads(tmp_path, monkeypatch, evidence, backend):
    provider = provider_for(tmp_path, monkeypatch)
    calls = []
    def transport(payload):
        calls.append(payload)
        if len(calls) <= 2:
            assert 'read_json' in bound_tools(payload, backend)
            return text_response('Unsubmitted draft.')
        assert bound_tools(payload, backend) == {'submit_experiment'}
        if len(calls) == 3:
            return tool_response(backend, 'read_json', {'path':'evidence/round-002.json',
                'pointer':'/checks/real_Macro_AUC'}, 'ignored')
        return tool_response(backend, 'submit_experiment', arguments(evidence[2]), 'submit')
    monkeypatch.setattr(provider, '_transport', transport)
    with provider.role_budget('experiment_manager', max_requests=5, timeout_seconds=300):
        result = run_manager(provider, backend, tmp_path/'workers', evidence)
    assert provider.request_count == 4
    entries = result.audit['effective_model_bindings']
    assert [v['forced_submission'] for e in entries for v in e.get('submission_reserve',[])] == [False,False,True,True]
    assert not any(e['tool_results'] for e in entries)


@pytest.mark.parametrize('backend', ['native', 'json_action'])
def test_manager_format_loop_does_not_replenish_16_request_budget(tmp_path, monkeypatch, evidence, backend):
    provider = provider_for(tmp_path, monkeypatch)
    calls = []
    def transport(payload):
        calls.append(payload)
        assert len(calls) <= 16
        if len(calls) >= 14: assert bound_tools(payload, backend) == {'submit_experiment'}
        else: assert 'read_json' in bound_tools(payload, backend)
        return text_response('Unsubmitted draft.')
    monkeypatch.setattr(provider, '_transport', transport)
    with provider.role_budget('experiment_manager', max_requests=16, timeout_seconds=300):
        with pytest.raises(ProviderError) as caught:
            run_manager(provider, backend, tmp_path/'workers', evidence)
    assert caught.value.category == 'role_request_limit'
    assert provider.request_count == 16 and len(list((tmp_path/'workers').glob('session_*'))) == 1
    assert not list((tmp_path/'workers').rglob('experiment.json'))


@pytest.mark.parametrize('backend', ['native', 'json_action'])
@pytest.mark.parametrize('role', ['experiment_manager', 'code_reviewer'])
@pytest.mark.parametrize('budget_role', [None, 'performance_analyst'])
def test_reader_recovery_requires_matching_role_budget(tmp_path, monkeypatch, backend, role, budget_role):
    """A global or unrelated role allowance must not enable the new read recovery."""
    from test_experiment_manager import proposal
    provider = provider_for(tmp_path, monkeypatch, request_limit=3)
    calls = []
    is_manager = role == 'experiment_manager'
    submit = 'submit_experiment' if is_manager else 'submit_review'
    artifact = 'experiment.json' if is_manager else 'review.json'
    initial = {'archive.json': json.dumps([{'id': 'base', 'correctness': 'passed'}])} if is_manager else {
        'candidate.py': '# Frozen source fixture\n'}
    def transport(payload):
        calls.append(deepcopy(payload))
        if len(calls) == 1:
            assert ('read_json' if is_manager else 'read_file') in bound_tools(payload, backend)
            return text_response('Completed but unsubmitted draft.')
        assert bound_tools(payload, backend) == {submit}
        if backend == 'native':
            assert payload['tool_choice'] == {'type': 'function', 'name': submit}
        correction = payload['input'][-1]['content']
        assert 'Continue reading required frozen evidence' not in correction
        if is_manager:
            assert 'six top-level' in correction and 'Do not wrap them in content' in correction
        if len(calls) == 2:
            # The controller must reject this requested read even if the model ignores tool_choice.
            return tool_response(backend, 'read_json' if is_manager else 'read_file',
                {'path': 'archive.json', 'pointer': '/0'} if is_manager else {'file_path': 'candidate.py'}, 'forbidden')
        assert len(calls) == 3
        arguments = proposal() if is_manager else {'document': {
            'blockers': [], 'recommendations': [], 'unverified_opinions': []}}
        return tool_response(backend, submit, arguments, 'submit')
    monkeypatch.setattr(provider, '_transport', transport)
    budget = provider.role_budget(budget_role, max_requests=12, timeout_seconds=60) if budget_role else nullcontext()
    with budget:
        result = DeepAgentsWorker(provider, backend, explicit_submission=True).run(
            role, 'Inspect references and submit.', tmp_path/'workers',
            required_artifacts=[artifact], initial_files=initial)
    assert provider.request_count == result.audit['requests_used'] == 3
    assert len(list((tmp_path/'workers').glob('session_*'))) == 1
    assert (Path(result.workspace)/artifact).is_file()
    entries = result.audit['effective_model_bindings']
    assert not any(row['name'] in {'read_json', 'read_file'} and row['status'] == 'success'
                   for entry in entries for row in entry['tool_results'])
    diagnostics = [row for entry in entries for row in entry.get('reader_response_diagnostics', [])]
    assert [row['accepted'] for row in diagnostics] == [False, False, 'submission']


@pytest.mark.parametrize('backend', ['native', 'json_action'])
def test_matching_manager_budget_keeps_reads_and_six_field_guidance(tmp_path, monkeypatch, backend):
    from test_experiment_manager import proposal
    provider = provider_for(tmp_path, monkeypatch)
    calls = []
    def transport(payload):
        calls.append(deepcopy(payload))
        assert {'read_json', 'submit_experiment'} <= bound_tools(payload, backend)
        if len(calls) == 1:
            return text_response('Completed but unsubmitted proposal.')
        if len(calls) == 2:
            correction = payload['input'][-1]['content']
            assert 'Continue reading required frozen evidence' in correction
            assert 'six top-level rationale arguments' in correction
            assert 'Do not wrap them in content or experiment' in correction
            assert 'evidence_refs and target_checks' not in correction
            return tool_response(backend, 'read_json', {'path': 'archive.json', 'pointer': '/0'}, 'read')
        assert len(calls) == 3
        return tool_response(backend, 'submit_experiment', proposal(), 'submit')
    monkeypatch.setattr(provider, '_transport', transport)
    with provider.role_budget('experiment_manager', max_requests=8, timeout_seconds=120):
        result = DeepAgentsWorker(provider, backend, explicit_submission=True).run(
            'experiment_manager', 'Inspect the archive before proposing.', tmp_path/'workers',
            required_artifacts=['experiment.json'],
            initial_files={'archive.json': json.dumps([{'id': 'base', 'correctness': 'passed'}])})
    assert provider.request_count == 3
    assert any(row['name'] == 'read_json' and row['status'] == 'success'
               for entry in result.audit['effective_model_bindings'] for row in entry['tool_results'])
