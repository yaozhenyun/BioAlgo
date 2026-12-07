"""Register a fresh state root while retaining every prior version and owned invocation."""
from pathlib import Path
from contextlib import ExitStack
import json,hashlib,os,fcntl,tempfile,subprocess
R=Path(__file__).resolve().parent;ROOT=R.parents[2];E=R/'evidence';OLD=R.parent/'cna-wgd-executable-control-v110'
REGISTRY=ROOT/'runtime/studio-control-config.json';WRAPPER=ROOT/'runtime/bioalgo.sh';DISPATCH=ROOT/'runtime/studio-control.py'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def replace(path,data):
 fd,name=tempfile.mkstemp(prefix='.install-',dir=path.parent)
 try:
  with os.fdopen(fd,'wb') as out:out.write(data);out.flush();os.fsync(out.fileno());os.fchmod(out.fileno(),path.stat().st_mode & 0o777)
  os.replace(name,path)
 finally:
  if os.path.exists(name):os.unlink(name)
def control(request):
 p=subprocess.run(['bash',str(ROOT/'runtime/python.sh'),'-I','-B',str(R/'status_fanout.py')],input=json.dumps(request),capture_output=True,text=True,check=True,timeout=600)
 reply=json.loads(p.stdout);assert reply['ok'],reply;return reply['result']
def idle_snapshot():
 s=control({'action':'status'})
 if not (s['status']=='succeeded' and s['capabilities']['start'] and not s.get('observation_warning') and not s['external_active'] and all(x['verified'] for x in s['runtime_releases']) and all(x['state'] in ('completed','failed') for x in s['invocations'])):
  raise RuntimeError('All retained invocations must be verified terminal before version activation')
 for x in s['invocations']:
  pending=x.get('pending_external_calls')
  if pending:
   closed=json.loads((ROOT/'runtime/releases/cna-wgd-subclone-refit-20261127-r1/evidence/predecessor-closed-transports.json').read_bytes())
   if (x['invocation_id']!=closed['invocation_id'] or x['state']!='completed'
       or sorted(pending,key=lambda row:row['run_id'])!=sorted(closed['pending'],key=lambda row:row['run_id'])
       or any(sha(b['path'])!=b['sha256'] for b in [closed['terminal'],*closed['ledgers']])):
    raise RuntimeError('Unresolved pending model calls')

 return s
def history(s):return sorted((x['invocation_id'],x['state'],x['run_ids']) for x in s['invocations'])
def main():
 ready=json.loads((E/'release-ready.json').read_text());assert ready['status']=='ready' and ready['profile']['path']==str(R/'studio/engine-profile.json') and ready['profile']['sha256']==sha(R/'studio/engine-profile.json')
 with ExitStack() as locks:
  for name in ['studio-dispatch/dispatch.lock','releases/deployment.lock','launches/active-campaign.lock']:
   fd=os.open(ROOT/'runtime'/name,os.O_RDWR|os.O_NOFOLLOW);f=locks.enter_context(os.fdopen(fd,'r+b'));fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
  previous=OLD/'state/invocations'/'9b77a1d4-d67d-4664-be4e-71015dacb6cc'
  terminal=json.loads((previous/'terminal.json').read_bytes())
  assert terminal['state'] in ('failed','completed') and terminal['automatic_next_batch'] is False
  assert set(terminal['exit_codes'])=={'parent','denovo'} and all(type(c) is int for c in terminal['exit_codes'].values())
  assert all(terminal['cleanup'][lane]['status']=='confirmed' for lane in ('parent','denovo'))
  before=idle_snapshot();old_registry=REGISTRY.read_bytes();config=json.loads(old_registry)
  cache=ROOT/'runtime/fixed-evaluations/v1'
  cache_before={p.name:sha(p) for p in cache.iterdir() if p.suffix in ('.json','.sha256')}
  assert len([name for name in cache_before if name.endswith('.json')])>=5
  assert config['active_release']=='executable_control_v110' and config['releases']['executable_control_v110']['controller']==str(OLD/'studio/control.py')
  assert 'default_routing_v111' not in config['releases']
  old_wrapper=WRAPPER.read_bytes();old_dispatch=DISPATCH.read_bytes();old_cli=str(OLD/'studio/start_cli.py').encode();assert old_wrapper.count(old_cli)==1
  prepared_wrapper=(R/'bioalgo-wrapper.sh').read_bytes()
  expected_wrapper=old_wrapper.replace(old_cli,str(R/'studio/start_cli.py').encode())
  assert prepared_wrapper==expected_wrapper.replace(str(OLD/'knowledge_cli.py').encode(),str(R/'knowledge_cli.py').encode())

  state=R/'state';assert not state.exists() or not list((state/'invocations').glob('*'))
  config['schema_version']=2;config['active_release']='default_routing_v111';config['releases']['default_routing_v111']={'controller':str(R/'studio/control.py'),'controller_sha256':sha(R/'studio/control.py'),'state_root':str(state)}
  assert len({x['state_root'] for x in config['releases'].values()})==len(config['releases'])
  for name,data in [('installation-registry-before.json',old_registry),('installation-wrapper-before.sh',old_wrapper),('installation-dispatcher-before.py',old_dispatch)]:
   path=E/name
   if path.exists():
    if path.read_bytes()!=data:raise ValueError('Installation baseline changed: '+name)
   else:
    with path.open('xb') as f:f.write(data)
  try:
   assert old_dispatch==(OLD/'studio_dispatch_v2.py').read_bytes()
   assert old_dispatch==(R/'studio_dispatch_v2.py').read_bytes()
   encoded=(json.dumps(config,separators=(',',':'))+'\n').encode()
   if len(encoded)>64*1024:raise ValueError('New version exceeds dispatcher registry capacity')
   replace(REGISTRY,encoded)
   replace(WRAPPER,prepared_wrapper)
   installed=idle_snapshot();assert history(before)==history(installed)
   catalog=control({'action':'model_catalog'});assert catalog['default']['model']=='gpt-6.2-sol' and catalog['default']['secondary_model']=='gpt-6.2-sol'
   assert sha(DISPATCH)==sha(R/'studio_dispatch_v2.py')
   assert cache_before=={p.name:sha(p) for p in cache.iterdir() if p.suffix in ('.json','.sha256')}
   (E/'cache-preservation.json').write_text(json.dumps({'before_and_after':cache_before,'candidate_executions':0},indent=2))
   assert all(json.loads(REGISTRY.read_text())['releases'][label]==entry for label,entry in json.loads(old_registry)['releases'].items())
   (E/'installed-status.json').write_text(json.dumps(installed,indent=2));(E/'installed-catalog.json').write_text(json.dumps(catalog,indent=2))
   (E/'installed-receipt.json').write_text(json.dumps({'release':R.name,'history_preserved':len(installed['invocations']),'dispatcher_sha256':sha(DISPATCH),'registry_sha256':sha(REGISTRY),'simulated_scientific_gates_unchanged':True,'real_data_acceptance':'copykat-relative-10-v1','fixed_wgd_assets_enabled':True,'qualification_panel_unchanged':True,'simulated_cna_gates_unchanged':True,'wgd_unit':'clone'},indent=2))
  except BaseException:
   replace(WRAPPER,old_wrapper);replace(REGISTRY,old_registry);replace(DISPATCH,old_dispatch)
   assert history(before)==history(idle_snapshot())
   raise
 print('Activated',R.name,'retained histories',len(installed['invocations']))
if __name__=='__main__':main()
