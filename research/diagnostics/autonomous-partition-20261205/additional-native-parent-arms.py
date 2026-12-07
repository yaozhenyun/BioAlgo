from pathlib import Path
import sys,json,runpy
from datetime import datetime
from zoneinfo import ZoneInfo
sys.dont_write_bytecode=True
B=Path('/opt/bioalgo'); R=B/'runtime'; N=R/'releases/cna-wgd-seg-pilot-20261205-r1'; P=B/'external_runs/cna_wgd_agent'
def read(p):return json.loads(p.read_text())
I='00c3e89a-3bc3-4f6f-ab21-e97e5f500251'
m=read(N/'state/invocations'/I/'manifest.json')

import shutil,hashlib
T=R/'releases/cna-wgd-partition-evidence-20261205-r2'

import subprocess,numpy as np,hashlib,os
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
paths=read(T/'studio/runtime-paths.json')
for k,z in [('transport_overrides','transport'),('workflow_sources','workflow')]:
 runpy.run_path(str(T/'studio'/(z+'_bootstrap.py')))['install'](B/'cna_wgd_agent',paths[k])
from bioalgo.subclone_partition import _align,_partition_counts
from bioalgo.artifact_storage import open_array_manifest
hist=P/'studio-20261202T154610Z-d6d97c17-parent';hrec=read(hist/'archive/round-001.json')

source=Path(hrec['code']['path'])
sources={'native':(source,hrec['code']['sha256'])}
arms={'native':{'ward':['--partition','ward'],'refit_matched':['--partition','refit-matched'],'spatial_graph':['--mode','space']}}
assert sources['native'][1]=='a6b7ab309fbc9eca5b5117e975875762c1feadcb51b58ffb56786c5de67fa1f3'
w=read(hist/'stages/round-001-wgd/complete.json')['result']
assert w['panel']['split']==w['panel']['frozen_asset']['key']=='development'
entries={v['case_id']:v for v in w['results']};jobs=[]
for c in w['panel']['cases']:
 if c['stratum']=='distributional':
  row=entries[c['id']]
  jobs.append((c['id'],c['reference_mode'],c['truth_manifest'],c['observation_manifest'],row['application'],row['score']['matched_clones']))
for phase,mode in [('development','supplied'),('reference-free','inferred')]:
 bank=read(hist/'stages'/('round-001-'+phase)/'complete.json')['result']
 if phase=='development':assert bank['split']=='development'
 for r in bank['rows']:
  if r['scenario'] in ('no_cna','transcriptional'):
   obs=r['observation_manifest'] if mode=='supplied' else r['reference_free_observation']
   jobs.append((str(r['seed'])+'-'+r['family']+'-'+r['scenario']+'-'+mode,r['scenario']+'_'+mode,None,obs,r['application'],None))
assert len(jobs)==72
hook="""import sys,json
sys.path.insert(0,'/model')
import candidate as c
f=c.predict
def capture(*args,**kwargs):
 r=f(*args,**kwargs);print('@@labels '+json.dumps(r['clone_labels'].tolist()));return r
c.predict=capture
sys.argv=['candidate.py','--input','/work/input.npz','--output','/dev/null']+sys.argv[1:]
c.main()
"""
def digest(f):
 return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def work(it):
 id,sc,tp,op,app,oldscore=it;cmd=app['job']['command'];wd=Path(app['job']['cwd'])
 assert digest(op)==app['observation_manifest_sha256'] and digest(wd/'input.npz')==app['input_sha256']
 head=cmd[:cmd.index('--mount')]
 del head[head.index('--name'):head.index('--name')+4]
 assert head[head.index('--network')+1]=='none' and '--read-only' in head
 image=next(x for x in cmd if x.startswith('sha256:'))
 out={}
 with np.load(wd/'input.npz',allow_pickle=False) as ar, (open_array_manifest(tp) if tp else nullcontext((None,None))) as (_,truth),open_array_manifest(app['prediction']) as (_,arch):
  expected=_align(arch['spot_ids'],arch['clone_labels'],ar['spot_ids'])
  ref=ar['reference_mask']
  assert ref.any() == (sc in ('supplied','no_cna_supplied','transcriptional_supplied'))
  if truth is not None:
   tt={k:truth[k] for k in ('clone_ids','wgd_clone')}
   for k in ('pure_mask','clone_labels'):tt[k]=_align(truth['spot_ids'],truth[k],ar['spot_ids'])
  out['native/default'] = dict(groups=int(len(np.unique(expected[expected>=0]))), matches=int(_partition_counts(tt,expected,ref)['matched']) if tp else 0)
  if tp: assert out['native/default']['matches']==oldscore
  for name,(source,sha) in sources.items():
   assert digest(source)==sha
   for arm,argv in arms[name].items():
    proc=subprocess.run(head+['--mount',f'type=bind,source={wd},target=/work,readonly','--mount',f'type=bind,source={source},target=/model/candidate.py,readonly','--workdir','/work',image,'python','-B','-c',hook,*argv],capture_output=True,text=True,timeout=180)
    if proc.returncode:raise RuntimeError((id,name,arm,proc.stderr[-700:]))
    ll=[s for s in proc.stdout.splitlines() if s.startswith('@@labels ')];assert len(ll)==1
    lab=np.array(json.loads(ll[0][9:]),int)
    v=dict(groups=len(np.unique(lab[lab>=0])),matches=0)
    if tp:v['matches']=_partition_counts(tt,lab,ref)['matched']
    if name=='historic' and arm=='default':
     assert np.array_equal(lab,expected) and (not tp or v['matches']==oldscore)
    out[name+'/'+arm]=v
 return dict(id=id,scenario=sc,arms=out)

folder=R/'diagnostics/autonomous-partition-20261205'
dest=folder/'additional-native-parent-arms.json'
if dest.exists():raise RuntimeError('completed output already exists')
with ThreadPoolExecutor(2) as pool:rows=list(pool.map(work,jobs))
summary={}
for sc in sorted({r['scenario'] for r in rows}):
 rr=[r['arms'] for r in rows if r['scenario']==sc]
 summary[sc]={k:dict(cases=len(rr),called=sum(r[k]['groups']>0 for r in rr),groups=sum(r[k]['groups'] for r in rr),matched=sum(r[k]['matches'] for r in rr)) for k in rr[0]}
with dest.open('x') as f:json.dump(dict(scope='Source-locked native CLI settings on frozen development only. Outside official deployment.',source=sources['native'][1],arms=arms,summary=summary,rows=rows),f,indent=2)
print(json.dumps(summary),flush=True)
