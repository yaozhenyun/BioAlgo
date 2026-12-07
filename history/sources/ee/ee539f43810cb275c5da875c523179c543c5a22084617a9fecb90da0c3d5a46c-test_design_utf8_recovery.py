"""Escaped invalid Unicode must be refused before design/literature artifact creation."""
import json,sys
from pathlib import Path
from copy import deepcopy
import pytest
sys.path.insert(0,'/opt/bioalgo/cna_wgd_agent/tests')
sys.path.insert(0,'/opt/bioalgo/runtime/releases/cna-wgd-hardening-20261110-r11/tests')
from test_reader_argument_recovery import provider,MODE
from test_analysis_submission import tool_response
from test_denovo_campaign import design,literature
from bioalgo.design_submission import ARTIFACTS,make_design_submission
from bioalgo.denovo_campaign import validate_design,validate_literature
from bioalgo.engineering_limits import scope
from bioalgo.workers import DeepAgentsWorker
SOURCES={'PMID:1','PMID:2','PMID:3'}
def good_document(role):return design() if role=='idea_generator' else literature()
def bad_document(role,kind):
    doc=good_document(role)
    if kind=='key':doc[chr(0xd800)]='invalid key fixture'
    elif role=='idea_generator':doc['limitations'].append('invalid '+chr(0xd800))
    else:doc['synthesis']+='invalid '+chr(0xd800)
    return doc
def check_saved(role,doc):
    if role=='idea_generator':assert validate_design(doc,SOURCES)==doc
    else:assert validate_literature(doc,SOURCES)==doc

@pytest.mark.parametrize('role',list(ARTIFACTS))
@pytest.mark.parametrize('structured',[False,True])
@pytest.mark.parametrize('kind',['value','key'])
def test_escaped_surrogate_refused_without_partial_design_artifact(tmp_path,role,structured,kind):
    submitted=[];audit=[{}];artifact=ARTIFACTS[role][1]
    with scope(MODE):
        tool=make_design_submission(role,tmp_path,submitted,audit,structured_document=structured)
        bad=json.dumps(bad_document(role,kind))
        response=json.loads(tool.invoke({'content':bad}))
        assert response['accepted'] is False and not submitted and not (tmp_path/artifact).exists()
        assert audit[-1]['design_submission_validation'][-1]['accepted'] is False
        tool.invoke({'content':json.dumps(good_document(role))})
    saved=json.loads((tmp_path/artifact).read_text())
    assert saved==good_document(role);check_saved(role,saved)

@pytest.mark.parametrize('kind',['value','key'])
def test_revision_full_content_mode_refuses_invalid_utf8_then_accepts_correction(tmp_path,kind):
    submitted=[];audit=[{}];base=json.dumps(design())
    with scope(MODE):
        tool=make_design_submission('idea_generator',tmp_path,submitted,audit,structured_document=True,revision_base=base)
        response=json.loads(tool.invoke({'content':json.dumps(bad_document('idea_generator',kind))}))
        assert response['accepted'] is False and not submitted and not (tmp_path/'design-proposal.json').exists()
        tool.invoke({'content':base})
    assert json.loads((tmp_path/'design-proposal.json').read_text())==design()

@pytest.mark.parametrize('role',list(ARTIFACTS))
@pytest.mark.parametrize('backend',['native','json_action'])
@pytest.mark.parametrize('kind',['value','key'])
def test_actual_design_roles_correct_encoding_failure_in_same_session(tmp_path,monkeypatch,role,backend,kind):
    p=provider(tmp_path,monkeypatch);calls=[];name,artifact=ARTIFACTS[role]
    initial={'sources/index.json':json.dumps({'sources':sorted(SOURCES)})}
    if role=='idea_generator':initial['literature-review.json']=json.dumps(literature())
    def transport(payload):
        calls.append(payload)
        assert not list((tmp_path/'workers').rglob(artifact))
        if len(calls)==1:return tool_response(backend,name,{'content':json.dumps(bad_document(role,kind))},'bad')
        assert len(calls)==2 and 'No artifact was saved' in json.dumps(payload['input'])
        return tool_response(backend,name,{'content':json.dumps(good_document(role))},'corrected')
    monkeypatch.setattr(p,'_transport',transport)
    with p.role_budget(role,max_requests=None,timeout_seconds=None,unrestricted=True):
        budget=p.role_budget_snapshot()['id']
        result=DeepAgentsWorker(p,backend,explicit_submission=True).run(role,'Use frozen evidence and submit complete findings.',tmp_path/'workers',
            required_artifacts=[artifact],initial_files=initial)
        assert p.role_budget_snapshot()['id']==budget
    assert p.request_count==2 and len(list((tmp_path/'workers').glob('session_*')))==1
    saved=json.loads((Path(result.workspace)/artifact).read_text())
    assert saved==good_document(role);check_saved(role,saved)
    assert all((Path(result.workspace)/name).read_text()==text for name,text in initial.items())


from test_analysis_submission import provider_for
from bioalgo.provider import ProviderError
import errno

@pytest.mark.parametrize('role',list(ARTIFACTS))
@pytest.mark.parametrize('kind',['value','key'])
def test_structured_object_refuses_invalid_utf8_before_creation(tmp_path,role,kind):
    submitted=[];audit=[{}];artifact=ARTIFACTS[role][1]
    tool=make_design_submission(role,tmp_path,submitted,audit,structured_document=True)
    answer=json.loads(tool.invoke({'document':bad_document(role,kind)}))
    assert answer['accepted'] is False and not submitted and not (tmp_path/artifact).exists()
    tool.invoke({'document':good_document(role)})
    assert json.loads((tmp_path/artifact).read_text())==good_document(role)

@pytest.mark.parametrize('role',list(ARTIFACTS))
@pytest.mark.parametrize('structured,argument',[(False,'content'),(True,'content'),(True,'document')])
def test_valid_unicode_and_literal_escapes_remain_lossless(tmp_path,role,structured,argument):
    doc=good_document(role)
    text='🧬 中文 literal '+chr(92)+'ud800 and escaped surrogate pair represented as valid emoji'
    if role=='idea_generator':doc['limitations'].append(text)
    else:doc['synthesis']+=text
    tool=make_design_submission(role,tmp_path,[],[{}],structured_document=structured)
    tool.invoke({argument:doc if argument=='document' else json.dumps(doc)})
    saved=json.loads((tmp_path/ARTIFACTS[role][1]).read_text())
    assert saved==doc;check_saved(role,saved)

@pytest.mark.parametrize('role',list(ARTIFACTS))
@pytest.mark.parametrize('structured',[False,True])
@pytest.mark.parametrize('failure',['permission','storage','existing'])
def test_real_design_storage_failures_remain_fatal(tmp_path,monkeypatch,role,structured,failure):
    submitted=[];tool=make_design_submission(role,tmp_path,submitted,[{}],structured_document=structured)
    target=tmp_path/ARTIFACTS[role][1];error=None
    if failure=='existing':target.write_text('preserve existing artifact')
    else:
        error=PermissionError(errno.EACCES,'fixture permissions') if failure=='permission' else OSError(errno.ENOSPC,'fixture disk full')
        original=Path.open
        def open_file(path,*args,**kwargs):
            if path==target:raise error
            return original(path,*args,**kwargs)
        monkeypatch.setattr(Path,'open',open_file)
    with pytest.raises(FileExistsError if failure=='existing' else type(error)) as caught:
        tool.invoke({'content':json.dumps(good_document(role))})
    if error is not None:assert caught.value is error
    assert not submitted
    if failure=='existing':assert target.read_text()=='preserve existing artifact'

@pytest.mark.parametrize('role',list(ARTIFACTS))
@pytest.mark.parametrize('backend',['native','json_action'])
def test_repeated_encoding_rejection_exhausts_original_budget_without_artifact(tmp_path,monkeypatch,role,backend):
    p=provider_for(tmp_path,monkeypatch);name,artifact=ARTIFACTS[role]
    monkeypatch.setattr(p,'_transport',lambda _:tool_response(backend,name,{'content':json.dumps(bad_document(role,'value'))},'bad'))
    with p.role_budget(role,max_requests=3,timeout_seconds=60):
        budget=p.role_budget_snapshot()['id']
        with pytest.raises(ProviderError) as caught:
            DeepAgentsWorker(p,backend,explicit_submission=True).run(role,'Submit findings.',tmp_path/'workers',
                required_artifacts=[artifact],initial_files={'sources/index.json':json.dumps({'sources':sorted(SOURCES)})})
        assert caught.value.category=='role_request_limit' and p.request_count==3
        assert p.role_budget_snapshot()['id']==budget
    assert not list((tmp_path/'workers').rglob(artifact))

@pytest.mark.parametrize('role',list(ARTIFACTS))
@pytest.mark.parametrize('backend',['native','json_action'])
def test_design_rejection_survives_evidence_read_in_original_session(tmp_path,monkeypatch,role,backend):
    p=provider(tmp_path,monkeypatch);name,artifact=ARTIFACTS[role];calls=[]
    bad=bad_document(role,'value')
    bad['REJECTED_DRAFT_MARKER']='retain original rejected document'
    initial={'sources/index.json':json.dumps({'sources':sorted(SOURCES)})}
    def transport(payload):
        calls.append(payload);step=len(calls)
        assert not list((tmp_path/'workers').rglob(artifact))
        if step==1:return tool_response(backend,name,{'content':json.dumps(bad)},'invalid')
        assert 'REJECTED_DRAFT_MARKER' in json.dumps(payload['input'])
        if step==2:return tool_response(backend,'read_file',{'file_path':'/sources/index.json'},'read-evidence')
        assert step==3 and 'PMID:1' in json.dumps(payload['input'])
        return tool_response(backend,name,{'content':json.dumps(good_document(role))},'valid')
    monkeypatch.setattr(p,'_transport',transport)
    with p.role_budget(role,max_requests=None,timeout_seconds=None,unrestricted=True):
        result=DeepAgentsWorker(p,backend,explicit_submission=True).run(role,'Inspect frozen source facts and submit.',tmp_path/'workers',
            required_artifacts=[artifact],initial_files=initial)
    assert p.request_count==3
    assert json.loads((Path(result.workspace)/artifact).read_text())==good_document(role)
    assert (Path(result.workspace)/'sources/index.json').read_text()==initial['sources/index.json']
