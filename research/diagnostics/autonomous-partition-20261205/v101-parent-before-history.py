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
d=P/'studio-20261205T112549Z-186601e4-parent'
src=Path(read(d/'stages/round-001-develop-submission-0/complete.json')['result']['workspace'])/'candidate.py'
code=hashlib.sha256(src.read_bytes()).hexdigest();assert code=='04966ac9951486f94211a3bedb470f2ae20539aa76da711ee142f6a3c8ec6c24' and read(d/'stages/round-001-partition-pilot-initial/complete.json')['result']['candidate_sha256']==code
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
hook="import sys,json,importlib.util,numpy as np\nspec=importlib.util.spec_from_file_location('parentcode','/observed/candidate.py');mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod)\ndef observe(stage,labels):print('@@ '+json.dumps([stage,labels.tolist()]))\nmod.pp_trace=observe\nclass Reached(Exception):pass\ndef read_before_history(p,rows,label,k,ref,options):\n with np.load('/work/input.npz',allow_pickle=False) as a:n=len(a['spot_ids'])\n pred=np.full(n,-1,dtype=int);pred[rows]=label;observe('before_history',pred)\n raise Reached\nmod.pp_history=read_before_history\nsys.argv=['candidate.py','--input','/work/input.npz','--output','/dev/null']\ntry:mod.main()\nexcept Reached:pass\nelse:raise RuntimeError('Did not observe the history boundary')\n"
def run(job):
 name,mode,tp,op,app=job;cmd=app['job']['command'];wd=Path(app['job']['cwd'])
 assert hashlib.sha256(Path(op).read_bytes()).hexdigest()==app['observation_manifest_sha256'] and hashlib.sha256((wd/'input.npz').read_bytes()).hexdigest()==app['input_sha256']
 hd=cmd[:cmd.index('--mount')];del hd[hd.index('--name'):hd.index('--name')+4]
 assert '--read-only' in hd and hd[hd.index('--network')+1]=='none'
 proc=subprocess.run(hd+['--mount',f'type=bind,source={wd},target=/work,readonly','--mount',f'type=bind,source={src},target=/observed/candidate.py,readonly','--workdir','/work',app['image'],'python','-B','-c',hook],capture_output=True,text=True,timeout=250)
 if proc.returncode:raise RuntimeError((name,proc.stderr[-600:]))
 pred=[json.loads(l[3:]) for l in proc.stdout.splitlines() if l.startswith('@@ ')]
 assert sum(k=='before_history' for k,_ in pred)==1
 with np.load(wd/'input.npz',allow_pickle=False) as ar:
  ref=ar['reference_mask'];truth=None
  if tp is not None:
   with open_array_manifest(tp) as (_,t):
    truth={k:t[k] for k in ('clone_ids','wgd_clone')}
    for k in ('pure_mask','clone_labels'):truth[k]=_align(t['spot_ids'],t[k],ar['spot_ids'])
  vals={}
  for stage,labels in pred:
   q=np.array(labels);entry=dict(groups=int(len(np.unique(q[q>=0]))),matched=0,truth=0)
   if truth is not None:
    sc=_partition_counts(truth,q,ref);entry.update(matched=int(sc['matched']),truth=int(sc['truth']))
   vals[stage]=entry
 return dict(id=name,mode=mode,values=vals)
with ThreadPoolExecutor(2) as pool: records=list(pool.map(run,jobs))
stats=defaultdict(lambda:defaultdict(lambda:dict(cases=0,matched=0,groups=0,called=0,truth=0)))
for r in records:
 for k,v in r['values'].items():
  a=stats[r['mode']][k];a['cases']+=1;a['called']+=int(v['groups']>0)
  for m in ('matched','groups','truth'):a[m]+=v[m]
out=R/'diagnostics/autonomous-partition-20261205/v101-parent-before-history.json'
with out.open('x') as f:json.dump(dict(source=code,scope='Read-only native partition observation strictly before downstream history call. No WGD emitted and no candidate qualification.',rows=records,summary=stats),f,indent=2)
for mode,values in stats.items():print(mode,{k:(v['matched'],v['groups'],v['called']) for k,v in values.items()})
