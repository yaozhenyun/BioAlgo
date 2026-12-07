"""Actual worker graph with synthetic responses; no model or candidate execution."""
import json
from pathlib import Path

import pytest

from bioalgo.provider import ProviderError
from bioalgo.workers import DeepAgentsWorker
from test_analysis_submission import provider_for, tool_response, text_response, bound_tools


@pytest.mark.parametrize('backend', ['native','json_action'])
def test_invalid_candidate_is_corrected_by_model_in_same_session(tmp_path, monkeypatch, backend):
    provider=provider_for(tmp_path,monkeypatch,request_limit=3)
    calls=[]
    def transport(payload):
        calls.append(payload)
        tools=bound_tools(payload,backend)
        assert 'submit_candidate' in tools
        assert not tools & {'execute','task'}
        if len(calls)==2:
            assert 'SyntaxError' in json.dumps(payload['input'])
            return tool_response(backend,'edit_file',{'file_path':'/candidate.py',
                'old_string':'value = )','new_string':'value = 1'},'edit')
        return tool_response(backend,'submit_candidate',{},'submit'+str(len(calls)))
    monkeypatch.setattr(provider,'_transport',transport)
    result=DeepAgentsWorker(provider,backend,explicit_submission=True).run(
        'developer','Correct the draft and submit it.',tmp_path/'workers',
        required_artifacts=['candidate.py','design.md'],
        initial_files={'candidate.py':'value = )\n','design.md':'Fixture, not a scientific result.'})
    assert provider.request_count==3
    assert (Path(result.workspace)/'candidate.py').read_text()=='value = 1\n'
    assert result.audit['completion_basis']=='validated_candidate_submission'
    assert len(list((tmp_path/'workers').iterdir()))==1


@pytest.mark.parametrize('backend', ['native','json_action'])
def test_review_validation_can_be_corrected_without_writing_references(tmp_path,monkeypatch,backend):
    provider=provider_for(tmp_path,monkeypatch,request_limit=2)
    calls=[]
    initial={'candidate.py':'value=1\n','design.md':'Fixture design',
             'experiment.json':json.dumps({'parent_id':'parent-actual'})}
    def transport(payload):
        calls.append(payload)
        tools=bound_tools(payload,backend)
        assert tools=={'ls','read_file','glob','grep','read_json','submit_review'}
        if len(calls)==1:
            content={'blockers':'invalid','recommendations':[]}
        else:
            assert 'requires blockers' in json.dumps(payload['input'])
            content={'blockers':[],'recommendations':['Fixture observation only']}
        return tool_response(backend,'submit_review',{'content':json.dumps(content)},'review'+str(len(calls)))
    monkeypatch.setattr(provider,'_transport',transport)
    result=DeepAgentsWorker(provider,backend,explicit_submission=True).run(
        'code_reviewer','Inspect and submit review.',tmp_path/'workers',
        required_artifacts=['review.json'],initial_files=initial)
    assert provider.request_count==2
    assert result.audit['completion_basis']=='review_artifact_submission'
    for name,content in initial.items():
        assert (Path(result.workspace)/name).read_text()==content
    assert json.loads((Path(result.workspace)/'review.json').read_text())['blockers']==[]


def test_final_prose_cannot_register_unsubmitted_developer_files(tmp_path,monkeypatch):
    provider=provider_for(tmp_path,monkeypatch,request_limit=1)
    monkeypatch.setattr(provider,'_transport',lambda payload:text_response('Done without submission'))
    with pytest.raises(ProviderError,match='explicit artifact submission'):
        DeepAgentsWorker(provider,'native',explicit_submission=True).run(
            'developer','Submit.',tmp_path/'workers',required_artifacts=['candidate.py','design.md'],
            initial_files={'candidate.py':'value=1\n','design.md':'Not submitted'})
    assert not list((tmp_path/'workers').rglob('worker_result.json'))


@pytest.mark.parametrize('invalid_number',['NaN','Infinity','-Infinity','1e999'])
def test_nonfinite_review_leaves_no_file_and_can_be_resubmitted(tmp_path,invalid_number):
    from bioalgo.candidate_submission import make_review_submission
    submitted=[]
    tool=make_review_submission(tmp_path,submitted)
    response=tool.invoke({'content':'{"blockers":[],"recommendations":['+invalid_number+']}'})
    assert json.loads(response)['accepted'] is False
    assert not (tmp_path/'review.json').exists()
    assert not submitted
    tool.invoke({'content':'{"blockers":[],"recommendations":[]}'})
    assert json.loads((tmp_path/'review.json').read_text())=={'blockers':[],'recommendations':[]}
    assert len(submitted)==1
