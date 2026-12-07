"""Loss-of-observation recovery must never launch duplicate official jobs."""
import importlib.util
import json
from pathlib import Path
import subprocess
import pytest
from bioalgo.util import write_json,sha256


@pytest.fixture
def launch(tmp_path,monkeypatch):
    path=Path(__file__).resolve().parents[1]/'scripts/run_supplemental_copykat.py'
    spec=importlib.util.spec_from_file_location('supplemental_copykat_launch_test',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    run=tmp_path/'region';(run/'input').mkdir(parents=True);(run/'output').mkdir()
    source=run/'input/counts.mtx';source.write_text('TEST COUNTS ONLY\n')
    write_json(run/'protocol.json',{'input_files':{'counts.mtx':sha256(source)}})
    (run/'container-id.txt').write_text('existing-container\n')
    (run/'output/inference_completed.txt').write_text('completed\n')
    commands=[]
    terminal=[{'Id':'existing-container','Name':'/bioalgo-hcc-copykat-v1-fixture','Image':'pinned',
        'State':{'Status':'exited','Running':False,'ExitCode':0,'OOMKilled':False,'Pid':0}}]
    def inspect(argv,**kwargs):
        commands.append(argv)
        assert argv==['docker','inspect','existing-container']
        return json.dumps(terminal)
    def command(argv,**kwargs):
        commands.append(argv)
        assert argv==['docker','logs','existing-container']
        return subprocess.CompletedProcess(argv,0)
    monkeypatch.setattr(module.subprocess,'check_output',inspect)
    monkeypatch.setattr(module.subprocess,'run',command)
    monkeypatch.setattr(module,'checked_terminal_image',lambda *a,**k:None)
    monkeypatch.setattr(module.time,'sleep',lambda _:None)
    return module,run,commands,terminal


def test_resume_attaches_same_container_and_reuses_terminal(launch):
    module,run,commands,_=launch
    result=module.execute({'id':'Fixture','run':str(run)})
    assert result['status']=='completed'
    assert result['container_id']=='existing-container'
    assert json.loads((run/'observer-resume.json').read_text())['restarted'] is False
    assert all(command[1] not in {'create','start','restart','run'} for command in commands)


def test_partial_existing_job_never_relaunched(launch):
    module,run,commands,_=launch
    (run/'container-id.txt').unlink()
    with pytest.raises(FileExistsError,match='manual inspection'):module.execute({'id':'Fixture','run':str(run)})
    assert commands==[]


def test_foreign_container_identity_cannot_be_adopted(launch):
    module,run,commands,terminal=launch
    terminal[0]['Name']='/another-project'
    with pytest.raises(ValueError,match='identity mismatch'):module.execute({'id':'Fixture','run':str(run)})
    assert len(commands)==1


def test_observation_loss_keeps_id_and_refuses_relaunch(launch,monkeypatch):
    module,run,commands,terminal=launch
    terminal[0]['State'].update(Status='running',Running=True,Pid=42)
    original=module.subprocess.check_output;calls=0
    def lost(argv,**kwargs):
        nonlocal calls
        calls+=1
        if calls==1:return original(argv,**kwargs)
        commands.append(argv)
        raise subprocess.TimeoutExpired(argv,30)
    monkeypatch.setattr(module.subprocess,'check_output',lost)
    with pytest.raises(RuntimeError,match='observation lost'):module.execute({'id':'Fixture','run':str(run)})
    error=json.loads((run/'observation-error.json').read_text())
    assert error['container_id']=='existing-container' and error['relaunch'] is False
    assert not (run/'execution.json').exists()
    assert all(command[1]=='inspect' for command in commands)
