"""Installed role graphs with a fake probe runner: no Docker or candidate execution."""
import hashlib
import json
from pathlib import Path

import pytest

from bioalgo import source_probe
from bioalgo.execution import UnresolvedJobError
from bioalgo.util import write_json
from bioalgo.workers import DeepAgentsWorker
from test_analysis_submission import provider_for, tool_response, bound_tools
from test_planning_evidence import evidence, arguments


IMAGE = 'sha256:' + 'a'*64
SOURCE = 'def transform(value):\n    return value + 1\n'
PROBE = 'def probe(module):\n    return {"offset": module.transform(2) - 2}\n'


def setup_role(role, evidence):
    files, archive, registry = evidence
    if role == 'experiment_manager':
        return ({**files, 'archive.json': json.dumps(archive), 'parents/round-002.py': SOURCE},
                ['experiment.json','experiment-evidence.json'], 'parents/round-002.py',
                'submit_experiment', arguments(registry))
    if role == 'code_reviewer':
        return ({'candidate.py': SOURCE, 'parent.py': SOURCE, 'experiment.json': '{}'},
                ['review.json'], 'candidate.py', 'submit_review',
                {'content': json.dumps({'blockers': [], 'recommendations': []})})
    return ({'candidate.py': SOURCE, 'feedback.json': '{}'}, ['analysis.md'], 'candidate.py',
            'submit_analysis', {'content': 'A finite synthetic example is not benchmark performance or a general proof.'})


def probe_args(name):
    return {'source_name': name, 'source_sha256': hashlib.sha256(SOURCE.encode()).hexdigest(),
            'probe_code': PROBE, 'expected_fields': ['offset']}


@pytest.mark.parametrize('role', ['experiment_manager','code_reviewer','performance_analyst'])
@pytest.mark.parametrize('backend', ['native','json_action'])
def test_strict_role_can_probe_bound_source_and_submit_without_generic_execution(tmp_path, monkeypatch, evidence, role, backend):
    initial, artifacts, name, submit, submission = setup_role(role, evidence)
    provider = provider_for(tmp_path, monkeypatch, request_limit=3)
    requests, jobs = [], []
    def fake_run(source, code, fields, output, *, image):
        assert source == SOURCE and code == PROBE and image == IMAGE
        jobs.append(output)
        output.mkdir(parents=True)
        result = {'status': 'completed', 'scalars': {'offset': 1}, 'limitations': source_probe.LIMITATIONS}
        write_json(output/'evidence.json', result)
        return result
    monkeypatch.setattr(source_probe, 'run_source_probe', fake_run)
    def transport(payload):
        requests.append(payload)
        assert bound_tools(payload,backend) == ({'ls','read_file','glob','grep','read_json','probe_source',submit}
                                               if len(requests) == 1 else {submit})
        if len(requests) == 1:
            return tool_response(backend,'probe_source',probe_args(name),'probe')
        assert 'finite' in json.dumps(payload['input']).lower() and 'remaining_probes' in json.dumps(payload['input'])
        return tool_response(backend,submit,submission,'submit')
    monkeypatch.setattr(provider,'_transport',transport)
    with provider.role_budget(role,max_requests=3,timeout_seconds=60):
        result = DeepAgentsWorker(provider,backend,explicit_submission=True).run(role,'Check one finite example then submit.',
            tmp_path/'workers',required_artifacts=artifacts,initial_files=initial,synthetic_probe_image=IMAGE)
    assert len(requests)==2 and len(jobs)==1 and result.audit['synthetic_source_probe']
    assert all((Path(result.workspace)/name).read_text()==value for name,value in initial.items())
    assert not jobs[0].is_relative_to(Path(result.workspace))


@pytest.mark.parametrize('role', ['experiment_manager','code_reviewer','performance_analyst'])
@pytest.mark.parametrize('backend', ['native','json_action'])
def test_unresolved_probe_propagates_and_stops_before_any_later_model_request(tmp_path, monkeypatch, evidence, role, backend):
    initial, artifacts, name, _, _ = setup_role(role,evidence)
    provider=provider_for(tmp_path,monkeypatch,request_limit=4); requests=[]
    def unresolved(*args,**kwargs):
        raise UnresolvedJobError({'id':'fixture-probe','status':'unknown'},'Fixture job has no terminal receipt')
    monkeypatch.setattr(source_probe,'run_source_probe',unresolved)
    def transport(payload):
        requests.append(payload)
        assert len(requests)==1, 'An unresolved probe must stop the model graph'
        return tool_response(backend,'probe_source',probe_args(name),'probe')
    monkeypatch.setattr(provider,'_transport',transport)
    with provider.role_budget(role,max_requests=4,timeout_seconds=60), pytest.raises(UnresolvedJobError):
        DeepAgentsWorker(provider,backend,explicit_submission=True).run(role,'Check one finite source example.',
            tmp_path/'workers',required_artifacts=artifacts,initial_files=initial,synthetic_probe_image=IMAGE)
    assert len(requests)==1
    workspace=next((tmp_path/'workers').glob('session_*'))
    assert all(not (workspace/name).exists() for name in artifacts)


@pytest.mark.parametrize('backend',['native','json_action'])
def test_final_two_requests_cannot_start_source_probe(tmp_path,monkeypatch,evidence,backend):
    role='performance_analyst'; initial,artifacts,name,submit,submission=setup_role(role,evidence)
    provider=provider_for(tmp_path,monkeypatch,request_limit=2); requests=[]
    def forbidden(*args,**kwargs):raise AssertionError('Probe must not execute in submission reserve')
    monkeypatch.setattr(source_probe,'run_source_probe',forbidden)
    def transport(payload):
        requests.append(payload)
        if len(requests)==1:return tool_response(backend,'probe_source',probe_args(name),'not-executed')
        return tool_response(backend,submit,submission,'submit')
    monkeypatch.setattr(provider,'_transport',transport)
    with provider.role_budget(role,max_requests=2,timeout_seconds=60):
        result=DeepAgentsWorker(provider,backend,explicit_submission=True).run(role,'Submit a bounded report.',
            tmp_path/'workers',required_artifacts=artifacts,initial_files=initial,synthetic_probe_image=IMAGE)
    assert result.audit['requests_used']==2
    assert not any(entry.get('source_probes') for entry in result.audit['effective_model_bindings'])


@pytest.mark.parametrize('role,strict,image', [('developer',True,IMAGE),('performance_analyst',False,IMAGE),
                                            ('code_reviewer',True,'image:latest')])
def test_probe_opt_in_rejects_unsupported_role_or_unpinned_image(tmp_path,monkeypatch,role,strict,image):
    provider=provider_for(tmp_path,monkeypatch)
    with pytest.raises(ValueError,match='Synthetic source probes require'):
        DeepAgentsWorker(provider,'native',explicit_submission=strict).run(role,'No job should start.',
            tmp_path/'workers',synthetic_probe_image=image)
    assert provider.request_count==0
