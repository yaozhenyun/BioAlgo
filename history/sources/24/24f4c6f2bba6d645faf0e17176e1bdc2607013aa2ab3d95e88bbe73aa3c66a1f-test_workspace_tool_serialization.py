import json,sys,threading
from pathlib import Path
import pytest
sys.path.insert(0,'/opt/bioalgo/cna_wgd_agent/tests')
from test_analysis_submission import tool_response
from test_unrestricted_engineering import provider
from bioalgo.workers import DeepAgentsWorker

@pytest.mark.parametrize('second_tool',['edit_file','repair_candidate_files'])
def test_two_native_edits_do_not_silently_lose_a_successful_change(tmp_path,monkeypatch,second_tool):
    import deepagents.backends.filesystem as filesystem
    original=filesystem.perform_string_replacement;barrier=threading.Barrier(2)
    def synchronized(content,old,new,replace_all):
        if old in ('a = 1','b = 1'):
            try:barrier.wait(timeout=0.25)
            except threading.BrokenBarrierError:pass
        return original(content,old,new,replace_all)
    monkeypatch.setattr(filesystem,'perform_string_replacement',synchronized)
    from bioalgo import candidate_submission
    original_repair=candidate_submission._edited_candidate
    def synchronized_repair(path,edits):
        result=original_repair(path,edits)
        if edits:
            try:barrier.wait(timeout=0.25)
            except threading.BrokenBarrierError:pass
        return result
    monkeypatch.setattr(candidate_submission,'_edited_candidate',synchronized_repair)
    p=provider(tmp_path,monkeypatch);calls=[]
    def transport(payload):
        calls.append(payload)
        if len(calls)==1:
            first=tool_response('native','edit_file',{'file_path':'/candidate.py','old_string':'a = 1','new_string':'a = 2'},'edit-a')
            args=({'file_path':'/candidate.py','old_string':'b = 1','new_string':'b = 2'} if second_tool=='edit_file' else
                  {'candidate_edits':[{'old_string':'b = 1','new_string':'b = 2'}]})
            first['output']+=tool_response('native',second_tool,args,'edit-b')['output']
            return first
        assert len(calls)==2
        return tool_response('native','submit_candidate',{},'submit')
    monkeypatch.setattr(p,'_transport',transport)
    with p.role_budget('developer',max_requests=None,timeout_seconds=None,unrestricted=True):
        result=DeepAgentsWorker(p,'native',explicit_submission=True).run('developer','Change both variables, then submit.',
            tmp_path/'workers',required_artifacts=['candidate.py','design.md'],
            initial_files={'candidate.py':'a = 1\nb = 1\n','design.md':'Offline fixture.'})
    work=Path(result.workspace)
    tool_results=[m for row in result.audit['effective_model_bindings'] for m in row.get('tool_results',[]) if m['name'] in {'edit_file','repair_candidate_files'}]
    assert len(tool_results)==2 and all(m['status']=='success' for m in tool_results)
    assert (work/'candidate.py').read_text()=='a = 2\nb = 2\n'

    assert p.request_count==2
