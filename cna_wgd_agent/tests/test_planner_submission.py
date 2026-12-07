"""Exercise the installed Deep Agents graph; transport is explicitly a fixture."""
import json
from pathlib import Path

import pytest

from bioalgo.live import planner_prompt
from bioalgo.planning import validate_plan_document
from bioalgo.provider import Provider, ProviderError
from bioalgo.workers import DeepAgentsWorker


def plan():
    dependencies = {'research': ['planning'], 'develop-a': ['research'], 'develop-b': ['research'],
                    'evaluate': ['develop-a', 'develop-b'], 'critic': ['evaluate']}
    roles = {'research': 'researcher', 'develop-a': 'developer', 'develop-b': 'developer',
             'evaluate': 'deterministic', 'critic': 'critic'}
    return {'tasks': [{'id': name, 'question': 'Protocol fixture only', 'dependencies': deps,
                       'executor_role': roles[name], 'output_contract': {'requires_artifacts': True},
                       'evaluation_ids': [], 'allowed_information_tier': 'rna_supplied_reference'}
                      for name, deps in dependencies.items()]}


@pytest.mark.parametrize('backend', ['native', 'json_action'])
@pytest.mark.parametrize('invalid', [False, True])
def test_planner_submission_one_request_with_real_graph(tmp_path, monkeypatch, backend, invalid):
    monkeypatch.setenv('LLM_API_KEY', 'fixture-key')
    provider = Provider(tmp_path / 'requests.jsonl', request_limit=1, max_retries=0)
    document = plan()
    if invalid:
        document['tasks'].append(document['tasks'][0])
    calls = []
    def transport(payload):
        calls.append(payload)
        if backend == 'native':
            assert [t['name'] for t in payload['tools']] == ['submit_plan']
            assert payload['tool_choice'] == {'type': 'function', 'name': 'submit_plan'}
            output = [{'type': 'function_call', 'name': 'submit_plan', 'call_id': 'call1',
                       'arguments': json.dumps(document)}]
        else:
            output = [{'type': 'message', 'role': 'assistant', 'content': [
                {'type': 'output_text', 'text': json.dumps({'tool': 'submit_plan', 'arguments': document})}]}]
        return {'status': 'completed', 'model': 'fixture', 'output': output, 'usage': {'total_tokens': 5}}
    monkeypatch.setattr(provider, '_transport', transport)
    worker = DeepAgentsWorker(provider, backend)
    if invalid:
        with pytest.raises((ValueError, ProviderError)):
            worker.run('planner', planner_prompt(), tmp_path / 'workers', required_artifacts=['plan.json'])
        assert not list((tmp_path / 'workers').rglob('plan.json'))
    else:
        result = worker.run('planner', planner_prompt(), tmp_path / 'workers',
                            evidence={'path': '/unavailable/provenance'}, required_artifacts=['plan.json'])
        assert json.loads(Path(result.workspace, 'plan.json').read_text()) == document
        assert result.audit['completion_basis'] == 'validated_plan_submission'
        assert result.artifacts[0]['sha256']
    assert len(calls) == provider.request_count == 1


@pytest.mark.parametrize('field,value', [('executor_role', 'developer'), ('dependencies', []),
    ('execution_status', 'completed'), ('scientific_outcome', 'supported'),
    ('output_contract', {}), ('input_artifacts', ['/outside'])])
def test_submission_preserves_frozen_contract(field, value):
    document = plan()
    document['tasks'][0][field] = value
    with pytest.raises(ValueError):
        validate_plan_document(document)


def test_planner_prose_cannot_substitute_artifact(tmp_path, monkeypatch):
    monkeypatch.setenv('LLM_API_KEY', 'fixture-key')
    provider = Provider(request_limit=1, max_retries=0)
    monkeypatch.setattr(provider, '_transport', lambda payload: {
        'status': 'completed', 'output': [{'type': 'message', 'content': [{'type': 'output_text', 'text': 'Done'}]}]})
    with pytest.raises(ProviderError, match='model_output'):
        DeepAgentsWorker(provider).run('planner', planner_prompt(), tmp_path, required_artifacts=['plan.json'])
    assert not list(tmp_path.rglob('plan.json'))


@pytest.mark.parametrize('backend', ['native', 'json_action'])
@pytest.mark.parametrize('recovers', [True, False])
def test_invalid_plan_correction_is_bounded_and_accounted(tmp_path, monkeypatch, backend, recovers):
    monkeypatch.setenv('LLM_API_KEY', 'fixture-key')
    provider = Provider(tmp_path / 'requests.jsonl', request_limit=None, max_retries=0)
    calls = []

    def transport(payload):
        assert not list(tmp_path.rglob('plan.json'))
        calls.append(payload)
        document = plan()
        if len(calls) == 1 or not recovers:
            document['tasks'].pop(0)
            document['tasks'][0]['output_contract'] = {}
        if backend == 'native':
            schema = payload['tools'][0]['parameters']
            assert schema['properties']['tasks']['minItems'] == 5
            assert schema['properties']['tasks']['items']['properties']['output_contract']['additionalProperties'] is False
            output = [{'type': 'function_call', 'name': 'submit_plan', 'call_id': 'call' + str(len(calls)),
                       'arguments': json.dumps(document)}]
            if len(calls) > 1:
                assert payload['input'][-1]['type'] == 'function_call_output'
                assert payload['input'][-1]['call_id'] == 'call' + str(len(calls) - 1)
        else:
            output = [{'type': 'message', 'role': 'assistant', 'content': [{'type': 'output_text',
                       'text': json.dumps({'tool': 'submit_plan', 'arguments': document})}]}]
        return {'status': 'completed', 'output': output, 'usage': {'total_tokens': 5}}

    monkeypatch.setattr(provider, '_transport', transport)
    worker = DeepAgentsWorker(provider, backend)
    if recovers:
        result = worker.run('planner', planner_prompt(), tmp_path / 'workers', required_artifacts=['plan.json'])
        assert json.loads(Path(result.workspace, 'plan.json').read_text()) == plan()
        expected = 2
    else:
        with pytest.raises(ProviderError, match='after two corrections'):
            worker.run('planner', planner_prompt(), tmp_path / 'workers', required_artifacts=['plan.json'])
        assert not list(tmp_path.rglob('plan.json'))
        expected = 3
    assert provider.request_count == len(calls) == expected
    assert provider.summary()['reported_token_usage']['total_tokens'] == expected * 5
