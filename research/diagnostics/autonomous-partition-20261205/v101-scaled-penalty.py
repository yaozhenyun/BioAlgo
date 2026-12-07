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

U=R/'releases/cna-wgd-competitive-partitions-20261205-r3'

V=R/'releases/cna-wgd-partition-handoff-20261205-r4'
L=R/'launches/partition-handoff-20261205-r4'

W=R/'releases/cna-wgd-executable-trials-20261205-r5'
M=R/'launches/dual-executable-trials-20261205-r5'

import subprocess,tempfile,json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import numpy as np
paths=read(W/'studio/runtime-paths.json')
for n,k in [('transport','transport_overrides'),('workflow','workflow_sources')]:runpy.run_path(str(W/'studio'/(n+'_bootstrap.py')))['install'](B/'cna_wgd_agent',paths[k])
from bioalgo.subclone_partition import _align,_partition_counts
from bioalgo.artifact_storage import open_array_manifest
d=P/'studio-20261205T112549Z-186601e4-denovo'
src=Path(read(d/'stages/round-001-partition-revision-submission-0/complete.json')['result']['workspace'])/'candidate.py'
code=hashlib.sha256(src.read_bytes()).hexdigest();assert code.startswith('b597872dc893') and read(d/'stages/round-001-partition-pilot-revision/complete.json')['result']['candidate_sha256']==code
base=P/'studio-20261202T154610Z-d6d97c17-parent'
panel=read(base/'stages/round-001-wgd/complete.json')['result']
assert panel['panel']['split']==panel['panel']['frozen_asset']['key']=='development'
jobs=[];indexed={r['case_id']:r['application'] for r in panel['results']}
for case in panel['panel']['cases']:
 if case['stratum']=='distributional':
  jobs.append((case['id'],case['reference_mode'],case['truth_manifest'],case['observation_manifest'],indexed[case['id']]))
for en,st in [('supplied','development'),('inferred','reference-free')]:
 rows=read(base/'stages'/('round-001-'+st)/'complete.json')['result']['rows']
 for row in rows:
  if row['scenario'] in ('no_cna','transcriptional'):
   obs=row['observation_manifest'] if en=='supplied' else row['reference_free_observation']
   jobs.append((row['family']+'-'+str(row['seed'])+'-'+row['scenario']+'-'+en,row['scenario']+'_'+en,None,obs,row['application']))
assert len(jobs)==72
hook="""import sys,json,importlib.util
for name in ('unchanged','scaled'):
 spec=importlib.util.spec_from_file_location(name,'/'+name+'/candidate.py');mod=importlib.util.module_from_spec(spec);sys.modules[name]=mod;spec.loader.exec_module(mod)
 def trace(o,stage,labels):
  if stage in ('proposed','confirmed'):print('@@ '+json.dumps([name,stage,labels.tolist()]))
 mod.partition_trace=trace
 original=mod.run
 def observe(*args,**kwargs):
  result=original(*args,**kwargs);print('@@ '+json.dumps([name,'final',result['clone_labels'].tolist()]));return result
 mod.run=observe;sys.argv=['candidate.py','--input','/work/input.npz','--output','/dev/null'];mod.main()
"""
s=src.read_text()
assert s.count('best_cost = residual.mean()')==1 and s.count('cost = residual.mean() + 0.025 * (k - 1)')==1
modified=s.replace('best_cost = residual.mean()','initial_residual = residual.mean()\n        best_cost = initial_residual').replace('cost = residual.mean() + 0.025 * (k - 1)','cost = residual.mean() + 0.025 * initial_residual * (k - 1)')
def run(job,modfile):
 name,mode,tp,op,app=job;cmd=app['job']['command'];wd=Path(app['job']['cwd'])
 assert hashlib.sha256(Path(op).read_bytes()).hexdigest()==app['observation_manifest_sha256'] and hashlib.sha256((wd/'input.npz').read_bytes()).hexdigest()==app['input_sha256']
 hd=cmd[:cmd.index('--mount')];del hd[hd.index('--name'):hd.index('--name')+4]
 assert '--read-only' in hd and hd[hd.index('--network')+1]=='none'
 proc=subprocess.run(hd+['--mount',f'type=bind,source={wd},target=/work,readonly','--mount',f'type=bind,source={src},target=/unchanged/candidate.py,readonly','--mount',f'type=bind,source={modfile},target=/scaled/candidate.py,readonly','--workdir','/work',app['image'],'python','-B','-c',hook],capture_output=True,text=True,timeout=250)
 if proc.returncode:raise RuntimeError((name,proc.stderr[-600:]))
 pred=[json.loads(l[3:]) for l in proc.stdout.splitlines() if l.startswith('@@ ')]
 assert len(pred)==6
 with np.load(wd/'input.npz',allow_pickle=False) as ar:
  ref=ar['reference_mask']
  truth=None
  if tp is not None:
   with open_array_manifest(tp) as (_,t):
    truth={k:t[k] for k in ('clone_ids','wgd_clone')}
    for k in ('pure_mask','clone_labels'):truth[k]=_align(t['spot_ids'],t[k],ar['spot_ids'])
  vals={}
  for arm,stage,labels in pred:
   q=np.array(labels);entry=dict(groups=int(len(np.unique(q[q>=0]))),matched=0,truth=0)
   if truth is not None:
    sc=_partition_counts(truth,q,ref);entry.update(matched=int(sc['matched']),truth=int(sc['truth']))
   vals[arm+'/'+stage]=entry
 return dict(id=name,mode=mode,values=vals)
with tempfile.TemporaryDirectory(prefix='bioalgo-scaled-penalty-',dir=R/'tmp') as td:
 changed=Path(td)/'candidate.py';changed.write_text(modified)
 with ThreadPoolExecutor(2) as pool:records=list(pool.map(lambda job:run(job,changed),jobs))
stats=defaultdict(lambda:defaultdict(lambda:dict(cases=0,matched=0,groups=0,called=0,truth=0)))
for r in records:
 for k,v in r['values'].items():
  a=stats[r['mode']][k];a['cases']+=1;a['called']+=int(v['groups']>0)
  for m in ('matched','groups','truth'):a[m]+=v[m]
out=R/'diagnostics/autonomous-partition-20261205/v101-scaled-penalty.json'
with out.open('x') as f:json.dump(dict(source=code,intervention_sha=hashlib.sha256(modified.encode()).hexdigest(),scope='Isolated causal contrast; only automatic complexity penalty measured in units of observed one-group error. No deployment or qualification.',rows=records,summary=stats),f,indent=2)
for mode,values in stats.items():print(mode,{k:(v['matched'],v['groups'],v['called']) for k,v in values.items()})
