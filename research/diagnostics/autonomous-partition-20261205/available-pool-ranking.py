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
src_v=Path(read(P/(m['run_prefix']+'-parent')/'stages/round-001-develop-submission-0/complete.json')['result']['workspace'])/'candidate.py'
assert hashlib.sha256(src_v.read_bytes()).hexdigest().startswith('4cb6abede6')
sources={'historic':(Path(hrec['code']['path']),hrec['code']['sha256']),'v97':(src_v,hashlib.sha256(src_v.read_bytes()).hexdigest())}
arms={'historic':{'default':[],'geometry':['--wgd-split','geometry'],'rna':['--wgd-split','rna']},
      'v97':{'default':[],'geometry':['--mode','geometry-only'],'rna_proposals':['--molecular-proposals-only']}}
w=read(hist/'stages/round-001-wgd/complete.json')['result']; batch=read(hist/'stages/round-001-development/complete.json')['result']
assert w['panel']['split']==w['panel']['frozen_asset']['key']==batch['split']=='development'
wi={r['case_id']:r for r in w['results']};jobs=[]
for c in w['panel']['cases']:
 if c['stratum']=='distributional' and c['reference_mode']=='supplied':
  row=wi[c['id']];jobs.append((c['id'],'positive',c['truth_manifest'],c['observation_manifest'],row['application'],row['score']['matched_clones']))
for row in batch['rows']:
 if row['scenario'] in ('no_cna','transcriptional'):
  jobs.append((row['family']+'/'+str(row['seed'])+'/'+row['scenario'],row['scenario'],None,row['observation_manifest'],row['application'],None))
assert len(jobs)==36

from scipy.spatial.distance import cdist
from sklearn.metrics import silhouette_score
from threadpoolctl import threadpool_limits
hook="""import sys,json,numpy as np
sys.path.insert(0,'/model')
import candidate as c
original=c.fit_whole_partition
def capture(*args,**kw):
    q=original(*args,**kw)
    if q is not None and q.labels is not None:
        print('@@proposal '+json.dumps(q.labels.tolist()))
    return q
c.fit_whole_partition=capture
sys.argv=['candidate.py','--input','/work/input.npz','--output','/dev/null']
c.main()
"""
def rank_input(ar):
 c=np.where(ar['count_mask'], ar['counts'], 0)
 gb=ar['gene_to_bin'];bc=ar['bin_chromosomes'];mapped=(gb>=0)&(gb<len(bc))
 cuts=np.r_[0,1+np.flatnonzero(bc[1:]!=bc[:-1]),len(bc)]
 starts=np.concatenate([np.arange(lo,hi,6) for lo,hi in zip(cuts,cuts[1:])])
 ix=np.searchsorted(starts,gb,side='right')-1
 chrom=ar['chromosomes'];pos=ar['starts'];first=np.zeros(c.shape[1],bool)
 for k in np.unique(chrom):
  j=np.flatnonzero(chrom==k);j=j[np.argsort(pos[j],kind='stable')];first[j[::2]]=True
 blocks=[]
 for keep in (first&mapped,~first&mapped):
  arr=np.array([np.bincount(ix[keep],row[keep],minlength=len(starts)) for row in c],float)
  arr/=np.maximum(arr.sum(1,keepdims=True),1)
  blocks.append(arr)
 ref=ar['reference_mask']
 profiles=[np.log2((q+.0003)/(q[ref].mean(0)+.0003)) for q in blocks]
 feat=.5*(profiles[0]+profiles[1]);feat-=np.median(feat,axis=1)[:,None]
 return ar['coordinates'],ar['spatial_valid_mask'],ar['section_ids'],feat,blocks,ref
def observable(labels,xy,ok,sections,feat,blocks,ref):
 sel=labels>=0; ids=np.unique(labels[sel])
 scores=np.zeros(3);total=0
 for sec in np.unique(sections):
  j=sel & ok & (sections==sec) & np.isfinite(xy).all(1);n=j.sum()
  if n<3:continue
  total+=n
  levels=len(np.unique(labels[j]))
  if levels<2 or n<=levels:continue
  points=xy[j];pts=(points-points.mean(0))/np.maximum(points.std(0),1e-8)
  raw=[cdist(pts,pts,'sqeuclidean'),cdist(feat[j],feat[j],'sqeuclidean')]
  gd,md=[x/max(x.mean(),1e-12) for x in raw]
  for i,dist in enumerate((gd,md,(gd+md)/2)):
   scores[i]+=n*silhouette_score(np.sqrt(dist),labels[j],metric='precomputed')
 scores/=max(1,len(labels)-int(ref.sum()))
 amp={}
 for k in ids:
  a,b=[np.log2((q[labels==k].mean(0)+.0003)/(q[ref].mean(0)+.0003)) for q in blocks]
  a-=np.median(a);b-=np.median(b)
  amp[int(k)]=float(np.quantile(np.minimum(abs(a),abs(b))*(np.sign(a)==np.sign(b)),.90))
 return scores.tolist(),amp
def work(it):
 id,sc,tp,op,app,unused=it
 cmd=app['job']['command'];wd=Path(app['job']['cwd']); head=cmd[:cmd.index('--mount')]
 del head[head.index('--name'):head.index('--name')+4]
 assert head[head.index('--network')+1]=='none' and '--read-only' in head
 assert hashlib.sha256(Path(op).read_bytes()).hexdigest()==app['observation_manifest_sha256']
 assert hashlib.sha256((wd/'input.npz').read_bytes()).hexdigest()==app['input_sha256']
 image=next(x for x in cmd if x.startswith('sha256:'))
 proc=subprocess.run(head+['--mount',f'type=bind,source={wd},target=/work,readonly','--mount',f'type=bind,source={src_v},target=/model/candidate.py,readonly','--workdir','/work',image,'python','-B','-c',hook],capture_output=True,text=True,timeout=180)
 if proc.returncode:raise RuntimeError((id,proc.stderr[-600:]))
 pool=[np.array(json.loads(l[len('@@proposal '):]),int) for l in proc.stdout.splitlines() if l.startswith('@@proposal ')]
 stages=[json.loads(l.split('] ',1)[1]) for l in proc.stdout.splitlines() if l.startswith('[bioalgo-partition] ')]
 with np.load(wd/'input.npz',allow_pickle=False) as ar:
  src=rank_input(ar);ref=src[-1]
  picked=np.array(next((s['labels'] for s in stages if s['stage']=='proposed'), np.full(len(ref),-1)),int)
  if not pool:pool=[picked]
  assert any(np.array_equal(q,picked) for q in pool)
  for q in pool:assert len(q)==len(ref)
  scored=[observable(q,*src) for q in pool]
  ii=[next(i for i,q in enumerate(pool) if np.array_equal(q,picked))]+[max(range(len(pool)),key=lambda i:scored[i][0][d]) for d in range(3)]
  choices={k:(pool[i],scored[i][1]) for k,i in zip(('native','geometry','expression','joint'),ii)}
  truth=None
  if tp:
   with open_array_manifest(tp) as (_,t):
    truth={k:t[k] for k in ('clone_ids','wgd_clone')}
    for k in ('pure_mask','clone_labels'):truth[k]=_align(t['spot_ids'],t[k],ar['spot_ids'])
  oracle=max(_partition_counts(truth,q,ref)['matched'] for q in pool) if truth is not None else 0
 family=next(c['family'] for c in w['panel']['cases'] if c['id']==id) if tp else id.split('/')[0]
 return id,family,sc,choices,ref,truth,oracle
with threadpool_limits(limits=1),ThreadPoolExecutor(2) as threads:
 rows=list(threads.map(work,jobs))
acc=defaultdict(lambda:dict(cases=0,called=0,groups=0,matched=0))
for id,family,sc,choices,ref,truth,oracle in rows:
 for name,(lab,amps) in choices.items():
  other=[v for _,ff,ss,opts,_,_,_ in rows if ff!=family and ss!='positive' for v in opts[name][1].values()]
  threshold=max(other) if other else float('inf')
  for branch,q in [('unfiltered',lab),('null_filtered',np.where(np.isin(lab,[k for k,v in amps.items() if v>threshold]),lab,-1))]:
   a=acc[sc+'/'+name+'/'+branch];a['cases']+=1;a['called']+=int((q>=0).any());a['groups']+=len(np.unique(q[q>=0]))
   if truth is not None:a['matched']+=_partition_counts(truth,q,ref)['matched']
report=dict(scope='v97 parent proposed memberships only, retrospective development',source=sources['v97'][1],oracle=sum(x[-1] for x in rows),summary=dict(acc))
target=R/'diagnostics/autonomous-partition-20261205/available-pool-ranking.json'
with target.open('x') as f:json.dump(report,f,indent=2)
print('oracle',report['oracle']);print(json.dumps(dict(acc)))
