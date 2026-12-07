import errno,json,os,sys
from pathlib import Path
import pytest
sys.path.insert(0,'/opt/bioalgo/cna_wgd_agent/tests')
from test_analysis_submission import tool_response
from test_unrestricted_engineering import provider
from bioalgo.candidate_submission import make_candidate_repair
from bioalgo.workers import DeepAgentsWorker

EDITS=[{'old_string':'a = 1','new_string':'a = 2'}]

@pytest.mark.parametrize('kind',['directory','fifo'])
def test_nonregular_design_rejected_before_candidate_changes(tmp_path,kind):
    candidate=tmp_path/'candidate.py'
    candidate.write_text('a = 1\n')
    target=tmp_path/'design.md'
    if kind=='directory':target.mkdir()
    else:os.mkfifo(target)
    response=make_candidate_repair(tmp_path).invoke({'candidate_edits':EDITS,'design_content':'Model design.'})
    value=json.loads(response)
    assert value['accepted'] is False and 'regular file' in value['reason']
    assert candidate.read_text()=='a = 1\n'
    assert target.is_dir() if kind=='directory' else target.is_fifo()

def test_design_path_not_written_does_not_prevent_candidate_only_repair(tmp_path):
    (tmp_path/'candidate.py').write_text('a = 1\n')
    (tmp_path/'design.md').mkdir()
    result=json.loads(make_candidate_repair(tmp_path).invoke({'candidate_edits':EDITS}))
    assert result['accepted'] and result['changed']==['candidate.py']
    assert (tmp_path/'candidate.py').read_text()=='a = 2\n'
    assert (tmp_path/'design.md').is_dir()

@pytest.mark.parametrize('existing',[False,True])
def test_valid_design_and_candidate_changes_still_commit(tmp_path,existing):
    (tmp_path/'candidate.py').write_text('a = 1\n')
    if existing:(tmp_path/'design.md').write_text('Old model draft')
    result=json.loads(make_candidate_repair(tmp_path).invoke({'candidate_edits':EDITS,'design_content':'Revised model draft'}))
    assert result['accepted'] and result['changed']==['candidate.py','design.md']
    assert (tmp_path/'candidate.py').read_text()=='a = 2\n'
    assert (tmp_path/'design.md').read_text()=='Revised model draft'

def test_real_io_error_propagates_instead_of_false_validation_success(tmp_path,monkeypatch):
    candidate=tmp_path/'candidate.py';candidate.write_text('a = 1\n')
    original=Path.write_bytes
    def disk_failure(path,data):
        if path==candidate:raise OSError(errno.ENOSPC,'No space left on device')
        return original(path,data)
    monkeypatch.setattr(Path,'write_bytes',disk_failure)
    with pytest.raises(OSError) as error:
        make_candidate_repair(tmp_path).invoke({'candidate_edits':EDITS,'design_content':'Model design.'})
    assert error.value.errno==errno.ENOSPC
    assert candidate.read_text()=='a = 1\n' and not (tmp_path/'design.md').exists()

@pytest.mark.parametrize('backend',['native','json_action'])
def test_actual_worker_corrects_nonregular_design_path_in_same_session(tmp_path,monkeypatch,backend):
    p=provider(tmp_path,monkeypatch);calls=[]
    def transport(payload):
        calls.append(payload);step=len(calls)
        folders=list((tmp_path/'workers').iterdir());assert len(folders)==1
        directory=folders[0]
        if step==1:
            return tool_response(backend,'write_file',{'file_path':'/design.md/note.txt','content':'Mistaken path, model draft.'},'make-directory')
        if step in (2,4):
            return tool_response(backend,'repair_candidate_files',{'candidate_edits':EDITS,'design_content':'Corrected model design.'},'repair-'+str(step))
        if step==3:
            assert 'regular file' in json.dumps(payload['input'])
            assert (directory/'candidate.py').read_text()=='a = 1\n'
            assert (directory/'design.md/note.txt').read_text()=='Mistaken path, model draft.'
            return tool_response(backend,'delete',{'file_path':'/design.md'},'remove-wrong-directory')
        assert step==5
        return tool_response(backend,'submit_candidate',{},'submit')
    monkeypatch.setattr(p,'_transport',transport)
    with p.role_budget('developer',max_requests=None,timeout_seconds=None,unrestricted=True):
        result=DeepAgentsWorker(p,backend,explicit_submission=True).run('developer','Repair and submit the candidate and its design.',
            tmp_path/'workers',required_artifacts=['candidate.py','design.md'],initial_files={'candidate.py':'a = 1\n'})
    assert p.request_count==5
    assert len(list((tmp_path/'workers').iterdir()))==1
    assert (Path(result.workspace)/'candidate.py').read_text()=='a = 2\n'
    assert (Path(result.workspace)/'design.md').read_text()=='Corrected model design.'
    assert result.audit['completion_basis']=='validated_candidate_submission'
