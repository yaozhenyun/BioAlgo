from pathlib import Path
import importlib.util,json,uuid
from types import SimpleNamespace
import pytest

def load_engine():
 p=Path(__file__).parents[1]/'studio/engine.py'
 spec=importlib.util.spec_from_file_location('deadline_engine',p);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

@pytest.mark.parametrize('paused',[False,True])
def test_deadline_reaps_both_owned_routes_even_if_paused(tmp_path,monkeypatch,paused):
 e=load_engine();ident=str(uuid.uuid4());state=tmp_path/'state';folder=state/'invocations'/ident;folder.mkdir(parents=True)
 (folder/'manifest.json').write_text(json.dumps({'route':'dual','run_prefix':'fixture'}))
 (folder/'session-deadline.json').write_text(json.dumps({'epoch':10,'source':'explicit_user_session_deadline'}))
 (folder/'desired.json').write_text(json.dumps({'mode':'pause' if paused else 'run'}))
 monkeypatch.setattr(e,'STATE',state);monkeypatch.setattr(e,'RUNS',tmp_path/'runs')
 children=[]
 class Child:
  def __init__(self,*a,**kw):self.pid=100+len(children);self.returncode=None;children.append(self)
  def poll(self):return self.returncode
 monkeypatch.setattr(e.subprocess,'Popen',Child)
 monkeypatch.setattr(e,'identity',lambda pid:{'pid':pid,'start_ticks':'123','uid':1000})
 monkeypatch.setattr(e,'wait_lane_identity',lambda child:e.identity(child.pid))
 monkeypatch.setattr(e.time,'time',lambda:11)
 stopped=[]
 def stop(processes,lanes,**kwargs):
  assert set(processes)==set(lanes) and len(processes)==1
  for route,child in processes.items():
   assert lanes[route]['process_start_ticks']=='123'
   assert lanes[route]['folder']==str(tmp_path/'runs'/('fixture-'+route))
   if child.returncode is None:stopped.append(route);child.returncode=-15
  return {'status':'confirmed','remaining_processes':[],'remaining_containers':[]}
 monkeypatch.setattr('bioalgo.dual_campaign._stop_children',stop)
 assert e.supervise(ident,[])==0
 assert sorted(stopped)==['denovo','parent']
 record=json.loads((folder/'deadline-stop.json').read_text());assert not record['automatic_next_batch']
 terminal=json.loads((folder/'terminal.json').read_text());assert terminal['state']=='failed';assert all(x==-15 for x in terminal['exit_codes'].values())
