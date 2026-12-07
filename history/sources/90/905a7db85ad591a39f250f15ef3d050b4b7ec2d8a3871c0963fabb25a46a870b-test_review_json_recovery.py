"""Legacy review JSON must fail before artifact creation and remain correctable."""
import json,sys
from copy import deepcopy
from pathlib import Path
import pytest
sys.path.insert(0,'/opt/bioalgo/cna_wgd_agent/tests')
sys.path.insert(0,'/opt/bioalgo/runtime/releases/cna-wgd-hardening-20261110-r10/tests')
from test_reader_argument_recovery import provider,MODE
from test_analysis_submission import tool_response
from test_review_evidence import SOURCE,IMAGE,item,document
from test_design_review_scope import review,run_fresh
from bioalgo.workers import DeepAgentsWorker
from bioalgo.candidate_submission import make_review_submission
from bioalgo.engineering_limits import scope
KINDS=['depth','duplicate_root','duplicate_nested','surrogate_value','surrogate_key']
def bad_json(good,kind):
    encoded=json.dumps(good)
    if kind=='depth':
        return encoded[:-1]+',"padding":'+('['*20000)+'0'+(']'*20000)+'}'
    if kind=='duplicate_root':
        return encoded[:-1]+',"blockers":[]}'
    if kind=='duplicate_nested':
        assert '"claim":' in encoded
        return encoded.replace('"claim":','"claim":"DISCARDED_FINDING","claim":',1)
    if kind=='surrogate_value':
        doc=deepcopy(good);doc['blockers'][0]['claim']='invalid'+chr(0xd800)
        return json.dumps(doc)
    if kind=='surrogate_key':
        return encoded[:-1]+','+json.dumps(chr(0xd800))+':1}'
    raise AssertionError(kind)

@pytest.mark.parametrize('mode',[None,MODE])
@pytest.mark.parametrize('kind',KINDS)
def test_invalid_legacy_review_rejected_before_any_artifact(tmp_path,mode,kind):
    good={'blockers':[{'claim':'Valid fixture text.'}],'recommendations':[]}
    proposed=bad_json(good,kind);submitted=[];audit=[{}]
    with scope(mode):
        tool=make_review_submission(tmp_path,submitted,audit=audit)
        result=json.loads(tool.invoke({'content':proposed}))
        assert result['accepted'] is False and not submitted
        assert not (tmp_path/'review.json').exists()
        assert audit[-1]['review_submission_validation'][-1]['accepted'] is False
        tool.invoke({'document':good})
    assert submitted and json.loads((tmp_path/'review.json').read_text())==good

@pytest.mark.parametrize('backend',['native','json_action'])
@pytest.mark.parametrize('route',['source','fresh'])
@pytest.mark.parametrize('kind',KINDS)
def test_actual_reviewer_corrects_legacy_json_in_original_session(tmp_path,monkeypatch,backend,route,kind):
    p=provider(tmp_path,monkeypatch);good=document(item()) if route=='source' else review()
    proposed=bad_json(good,kind);calls=[]
    def transport(payload):
        calls.append(payload)
        assert not list((tmp_path/'workers').rglob('review.json'))
        if len(calls)==1:return tool_response(backend,'submit_review',{'content':proposed},'invalid-review')
        assert len(calls)==2 and 'Correct the complete review' in json.dumps(payload['input'])
        return tool_response(backend,'submit_review',{'document':good},'corrected-review')
    monkeypatch.setattr(p,'_transport',transport)
    with p.role_budget('code_reviewer',max_requests=None,timeout_seconds=None,unrestricted=True):
        budget=p.role_budget_snapshot()['id']
        if route=='fresh':result=run_fresh(p,backend,tmp_path/'workers')
        else:
            result=DeepAgentsWorker(p,backend,explicit_submission=True).run('code_reviewer','Review source and submit.',tmp_path/'workers',
                required_artifacts=['review.json'],initial_files={'parent.py':SOURCE},synthetic_probe_image=IMAGE)
        assert p.role_budget_snapshot()['id']==budget
    assert p.request_count==2 and len(list((tmp_path/'workers').glob('session_*')))==1
    saved=json.loads((Path(result.workspace)/'review.json').read_text())
    assert saved['blockers']==good['blockers']
    records=[record for entry in result.audit['effective_model_bindings'] for record in entry.get('review_submission_validation',[])]
    assert any(record['accepted'] is False for record in records)


from bioalgo.candidate_submission import _review_json_dumps
from bioalgo.provider import ProviderError
from test_analysis_submission import provider_for
import errno
from types import SimpleNamespace

@pytest.mark.parametrize('indent',[None,2])
def test_real_serializer_depth_refusal_has_correctable_classification(indent):
    nested=0
    for _ in range(20000):nested=[nested]
    with pytest.raises(ValueError,match='serializer capability'):
        _review_json_dumps({'nested':nested},indent=indent)

@pytest.mark.parametrize('mode',[None,MODE])
@pytest.mark.parametrize('argument',['content','document'])
def test_valid_unicode_and_literal_escape_content_is_saved_losslessly(tmp_path,mode,argument):
    good={'blockers':[{'claim':'Unicode 🧬 文本 with literal '+chr(92)+'ud800 text'}],'recommendations':[]}
    proposed=good if argument=='document' else json.dumps(good)
    with scope(mode):make_review_submission(tmp_path,[]).invoke({argument:proposed})
    assert json.loads((tmp_path/'review.json').read_text())==good

@pytest.mark.parametrize('token',['NaN','1e9999'])
def test_nonfinite_legacy_review_rejected_before_file_creation(tmp_path,token):
    proposed='{"blockers":[],"recommendations":[],"numeric":'+token+'}'
    submitted=[]
    result=json.loads(make_review_submission(tmp_path,submitted).invoke({'content':proposed}))
    assert not result['accepted'] and not submitted and not (tmp_path/'review.json').exists()

@pytest.mark.parametrize('failure',['validator_recursion','permission','storage','existing'])
def test_infrastructure_or_existing_artifact_failures_are_not_reclassified(tmp_path,monkeypatch,failure):
    good={'blockers':[],'recommendations':[]};submitted=[]
    if failure=='validator_recursion':
        error=RecursionError('fixture validator infrastructure failure')
        def validate(document):raise error
        context=SimpleNamespace(validate=validate,contract={'files':[]})
        tool=make_review_submission(tmp_path,submitted,design_context=context)
    else:
        tool=make_review_submission(tmp_path,submitted)
        target=tmp_path/'review.json'
        if failure=='existing':
            target.write_text('preserve existing artifact')
            error=None
        else:
            error=PermissionError(errno.EACCES,'fixture permission') if failure=='permission' else OSError(errno.ENOSPC,'fixture disk full')
            original=Path.open
            def open_file(path,*args,**kwargs):
                if path==target:raise error
                return original(path,*args,**kwargs)
            monkeypatch.setattr(Path,'open',open_file)
    expected=FileExistsError if failure=='existing' else type(error)
    with pytest.raises(expected) as caught:tool.invoke({'document':good})
    if error is not None:assert caught.value is error
    assert not submitted
    if failure=='existing':assert (tmp_path/'review.json').read_text()=='preserve existing artifact'

@pytest.mark.parametrize('backend',['native','json_action'])
@pytest.mark.parametrize('repeat',[False,True])
def test_bounded_reviewer_json_correction_preserves_budget(tmp_path,monkeypatch,backend,repeat):
    p=provider_for(tmp_path,monkeypatch);good=document(item());calls=[]
    def transport(payload):
        calls.append(payload)
        assert not list((tmp_path/'workers').rglob('review.json'))
        if len(calls)==1 or repeat:
            return tool_response(backend,'submit_review',{'content':bad_json(good,'duplicate_root')},'bad-'+str(len(calls)))
        return tool_response(backend,'submit_review',{'document':good},'good')
    monkeypatch.setattr(p,'_transport',transport)
    def run():
        return DeepAgentsWorker(p,backend,explicit_submission=True).run('code_reviewer','Review source.',tmp_path/'workers',
            required_artifacts=['review.json'],initial_files={'parent.py':SOURCE},synthetic_probe_image=IMAGE)
    with p.role_budget('code_reviewer',max_requests=3,timeout_seconds=60):
        budget=p.role_budget_snapshot()['id']
        if repeat:
            with pytest.raises(ProviderError) as caught:run()
            assert caught.value.category=='role_request_limit' and p.request_count==3
            assert not list((tmp_path/'workers').rglob('review.json'))
        else:
            result=run();assert p.request_count==2
            assert json.loads((Path(result.workspace)/'review.json').read_text())['blockers']==good['blockers']
        assert p.role_budget_snapshot()['id']==budget

@pytest.mark.parametrize('backend',['native','json_action'])
def test_rejected_review_and_full_evidence_survive_read_reentry(tmp_path,monkeypatch,backend):
    p=provider(tmp_path,monkeypatch);good=document(item());calls=[]
    def transport(payload):
        calls.append(payload);step=len(calls)
        assert not list((tmp_path/'workers').rglob('review.json'))
        if step==1:return tool_response(backend,'submit_review',{'content':bad_json(good,'duplicate_nested')},'bad')
        assert 'DISCARDED_FINDING' in json.dumps(payload['input'])
        if step==2:return tool_response(backend,'read_file',{'file_path':'/parent.py'},'reread')
        assert step==3
        return tool_response(backend,'submit_review',{'document':good},'valid')
    monkeypatch.setattr(p,'_transport',transport)
    with p.role_budget('code_reviewer',max_requests=None,timeout_seconds=None,unrestricted=True):
        result=DeepAgentsWorker(p,backend,explicit_submission=True).run('code_reviewer','Review source with full evidence.',tmp_path/'workers',
            required_artifacts=['review.json'],initial_files={'parent.py':SOURCE},synthetic_probe_image=IMAGE)
    assert p.request_count==3
    assert (Path(result.workspace)/'parent.py').read_text()==SOURCE
    assert json.loads((Path(result.workspace)/'review.json').read_text())['blockers']==good['blockers']
