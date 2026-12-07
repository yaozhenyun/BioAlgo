from pathlib import Path
import importlib.util,json,hashlib,uuid
import pytest
R=Path(__file__).parents[1]

def module():
 spec=importlib.util.spec_from_file_location('dispatch_v2',R/'studio_dispatch_v2.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def config(tmp_path):
 releases={}
 for name in ['legacy','relay_pause','joint_r2']:
  directory=tmp_path/name;directory.mkdir();controller=directory/'control.py';controller.write_text('# fixture')
  state=directory/'state';state.mkdir();(state/'invocations').mkdir();(state/'requests').mkdir();(state/'tombstones').mkdir()
  releases[name]={'controller':str(controller),'controller_sha256':hashlib.sha256(controller.read_bytes()).hexdigest(),'state_root':str(state)}
 dispatch=tmp_path/'dispatch';dispatch.mkdir()
 return {'schema_version':2,'active_release':'joint_r2','dispatch_state':str(dispatch),'releases':releases}

def test_registry_validates_distinct_bound_versions(tmp_path,monkeypatch):
 m=module();cfg=config(tmp_path);p=tmp_path/'registry.json';p.write_text(json.dumps(cfg));monkeypatch.setattr(m,'ROOT',tmp_path);monkeypatch.setattr(m,'CONFIG',p)
 assert m.load_config()==cfg
 cfg['releases']['joint_r2']['state_root']=cfg['releases']['relay_pause']['state_root'];p.write_text(json.dumps(cfg))
 with pytest.raises(ValueError):m.load_config()

def test_active_start_and_old_command_owners_preserved(tmp_path):
 m=module();cfg=config(tmp_path);calls=[]
 def caller(label,request):
  calls.append((label,request['action']))
  if request['action']=='status':return {'status':'succeeded','capabilities':{'start':True},'invocations':[],'external_active':[]}
  return {'status':'succeeded','release':label}
 d=m.Dispatcher(cfg,caller);rid=str(uuid.uuid4());assert d.handle({'action':'start','request_id':rid})['release']=='joint_r2'
 cfg['active_release']='relay_pause';assert d.handle({'action':'command_status','request_id':rid})['release']=='joint_r2'
 old_id=str(uuid.uuid4());(Path(cfg['releases']['relay_pause']['state_root'])/'invocations'/old_id).mkdir()
 assert d.handle({'action':'stop','request_id':str(uuid.uuid4()),'invocation_id':old_id})['release']=='relay_pause'

def test_only_read_busy_status_is_retried(tmp_path,monkeypatch):
 m=module();cfg=config(tmp_path);calls=[];seen={};monkeypatch.setattr(m.time,'sleep',lambda seconds:None)
 def caller(label,request):
  calls.append((label,request['action']));seen[label]=seen.get(label,0)+1
  if label=='legacy' and seen[label]==1:return {'status':'rejected','error':{'code':'controller_busy'}}
  if request['action']=='status':return {'status':'succeeded','capabilities':{'start':True},'invocations':[],'external_active':[]}
  return {'status':'unknown','error':{'code':'outcome_unknown'}}
 d=m.Dispatcher(cfg,caller);result=d.handle({'action':'start','request_id':str(uuid.uuid4())});assert result['status']=='unknown'
 assert calls.count(('legacy','status'))==2;assert sum(action=='start' for _,action in calls)==1

def test_old_live_invocation_blocks_new_release(tmp_path):
 m=module();cfg=config(tmp_path);calls=[]
 def caller(label,request):
  calls.append(request['action']);return {'status':'succeeded','capabilities':{'start':True},'invocations':[{'invocation_id':'old','state':'running'}] if label=='relay_pause' else [],'external_active':[]}
 result=m.Dispatcher(cfg,caller).handle({'action':'start','request_id':str(uuid.uuid4())});assert result['error']['code']=='invocation_exists';assert 'start' not in calls
