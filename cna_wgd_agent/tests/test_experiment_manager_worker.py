import json
from pathlib import Path

import pytest
from bioalgo.workers import DeepAgentsWorker
from bioalgo.provider import ProviderError
from test_analysis_submission import provider_for, tool_response, bound_tools
from test_experiment_manager import proposal


@pytest.mark.parametrize('backend',['native','json_action'])
def test_manager_uses_real_graph_and_only_readonly_tools(tmp_path,monkeypatch,backend):
    provider=provider_for(tmp_path,monkeypatch,request_limit=2)
    archive=[{'id':'base','correctness':'passed'}]
    calls=[]
    def transport(payload):
        calls.append(payload)
        assert bound_tools(payload,backend)=={'ls','read_file','glob','grep','submit_experiment'}
        if len(calls)==1:
            return tool_response(backend,'read_file',{'file_path':'/archive.json'})
        return tool_response(backend,'submit_experiment',{'content':json.dumps(proposal())},'submit')
    monkeypatch.setattr(provider,'_transport',transport)
    result=DeepAgentsWorker(provider,backend).run('experiment_manager','Choose an experiment.',
        tmp_path/'workers',required_artifacts=['experiment.json'],initial_files={'archive.json':json.dumps(archive)})
    workspace=Path(result.workspace)
    assert json.loads((workspace/'experiment.json').read_text())==proposal()
    assert json.loads((workspace/'archive.json').read_text())==archive
    assert result.audit['completion_basis']=='validated_experiment_submission'
    assert result.audit['requests_used']==2
    assert not (workspace/'candidate.py').exists()


@pytest.mark.parametrize('backend',['native','json_action'])
def test_invalid_repair_is_retryable_and_never_written(tmp_path,monkeypatch,backend):
    provider=provider_for(tmp_path,monkeypatch,request_limit=2)
    monkeypatch.setattr(provider,'_transport',lambda payload:tool_response(
        backend,'submit_experiment',{'content':json.dumps(proposal(action='repair'))}))
    with pytest.raises(ProviderError,match='Repair requires an observed correctness failure') as error:
        DeepAgentsWorker(provider,backend).run('experiment_manager','Choose an experiment.',
            tmp_path/'workers',required_artifacts=['experiment.json'],
            initial_files={'archive.json':json.dumps([{'id':'base','correctness':'passed'}])})
    assert error.value.category=='model_output'
    assert not list((tmp_path/'workers').rglob('experiment.json'))
