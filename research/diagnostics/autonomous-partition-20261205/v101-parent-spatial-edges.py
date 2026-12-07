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
src=Path(read(d/'stages/round-001-partition-revision-submission-0/complete.json')['result']['workspace'])/'candidate.py'
code=hashlib.sha256(src.read_bytes()).hexdigest();assert code=='b659ba4942b8b76bd1e5341a5b53443427d3d3b42dd9bd928882f81abd24dfa9' and read(d/'stages/round-001-partition-pilot-revision/complete.json')['result']['candidate_sha256']==code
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
hook="import sys,json,numpy as np,importlib.util\nfor arm in ('original','distance2d'):\n sp=importlib.util.spec_from_file_location(arm,'/'+arm+'/candidate.py');m=importlib.util.module_from_spec(sp);sys.modules[arm]=m;sp.loader.exec_module(m)\n edges={'fit':[0,0,0],'projection':[0,0,0]}\n def observe_graph(orig):\n  def wrapped(*args,**kw):\n   graph=orig(*args,**kw)\n   if graph is not None:\n    rows,donors=args[1:3];key='fit' if np.array_equal(rows,donors) else 'projection';w=graph[1]>0\n    edges[key][0]+=len(w);edges[key][1]+=int(w.any(axis=1).sum());edges[key][2]+=int(w.sum())\n   return graph\n  return wrapped\n m.pp_graph=observe_graph(m.pp_graph)\n def trace(stage,labels):\n  if stage in ('proposed','confirmed'):print('@@ '+json.dumps([arm,stage,labels.tolist()]))\n m.pp_trace=trace\n with np.load('/work/input.npz',allow_pickle=False) as a:\n  import argparse\n  options=argparse.Namespace(mode='aligned',partition='refit',wgd_split='local',partition_alternative=False,no_shrinkage=False,collapsed_history=False)\n  pred=m.predict(a,options)\n print('@@ '+json.dumps([arm,'final',pred['clone_labels'].tolist()]))\n print('## '+json.dumps([arm,edges]))\n"
old='spacing = max(1e-8, float(np.median(pos)) if pos else 1.)'
new="""from scipy.spatial import cKDTree
        nearest = cKDTree(xy).query(xy, k=2)[0][:, 1] if len(xy)>1 else np.array([])
        distances = nearest[np.isfinite(nearest) & (nearest > 0)]
        spacing = max(1e-8, float(np.median(distances)) if distances.size else 1.)"""
s=src.read_text();assert s.count(old)==1
modified=s.replace(old,new)
def run(job,variant):
 name,mode,tp,op,app=job;cmd=app['job']['command'];wd=Path(app['job']['cwd'])
 assert hashlib.sha256(Path(op).read_bytes()).hexdigest()==app['observation_manifest_sha256'] and hashlib.sha256((wd/'input.npz').read_bytes()).hexdigest()==app['input_sha256']
 hd=cmd[:cmd.index('--mount')];del hd[hd.index('--name'):hd.index('--name')+4]
 assert '--read-only' in hd and hd[hd.index('--network')+1]=='none'
 proc=subprocess.run(hd+['--mount',f'type=bind,source={wd},target=/work,readonly','--mount',f'type=bind,source={src},target=/original/candidate.py,readonly','--mount',f'type=bind,source={variant},target=/distance2d/candidate.py,readonly','--workdir','/work',app['image'],'python','-B','-c',hook],capture_output=True,text=True,timeout=300)
 if proc.returncode:raise RuntimeError((name,proc.stderr[-650:]))
 pred=[json.loads(l[3:]) for l in proc.stdout.splitlines() if l.startswith('@@ ')]
 edges=dict(json.loads(l[3:]) for l in proc.stdout.splitlines() if l.startswith('## '))
 assert sum(k=='final' for _,k,_ in pred)==2 and len(edges)==2
 with np.load(wd/'input.npz',allow_pickle=False) as ar:
  ref=ar['reference_mask'];truth=None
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
 return dict(id=name,mode=mode,values=vals,edge_counts=edges)
with tempfile.TemporaryDirectory(prefix='native-graph-spacing-',dir=R/'tmp') as td:
 changed=Path(td)/'candidate.py';changed.write_text(modified)
 with ThreadPoolExecutor(2) as pool:records=list(pool.map(lambda job:run(job,changed),jobs))
stats=defaultdict(lambda:defaultdict(lambda:dict(cases=0,matched=0,groups=0,called=0,truth=0)))
graph=defaultdict(lambda:defaultdict(lambda:np.zeros(3,dtype=int)))
for row in records:
 for k,v in row['values'].items():
  a=stats[row['mode']][k];a['cases']+=1;a['called']+=int(v['groups']>0)
  for m in ('matched','groups','truth'):a[m]+=v[m]
 for arm,part in row['edge_counts'].items():
  for stage,counts in part.items():graph[row['mode']][arm+'/'+stage]+=counts
graph={k:{j:a.tolist() for j,a in b.items()} for k,b in graph.items()}
out=R/'diagnostics/autonomous-partition-20261205/v101-parent-spatial-edges.json'
with out.open('x') as f:json.dump(dict(source=code,intervention_sha=hashlib.sha256(modified.encode()).hexdigest(),scope='Single factor graph length scale in a separate copy, native prediction and membership scoring. Aggregated edge counts are row exposures across calls, not unique spots.',rows=records,summary=stats,graph=graph),f,indent=2)
for mode in stats:print(mode,{k:(v['matched'],v['groups'],v['called']) for k,v in stats[mode].items()},graph.get(mode,{}))
