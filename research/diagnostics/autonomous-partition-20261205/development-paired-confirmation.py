from pathlib import Path
import sys,json,runpy
from datetime import datetime
from zoneinfo import ZoneInfo
sys.dont_write_bytecode=True
B=Path('/opt/bioalgo'); R=B/'runtime'; N=R/'releases/cna-wgd-seg-pilot-20261205-r1'; P=B/'external_runs/cna_wgd_agent'
def read(p):return json.loads(p.read_text())

import numpy as np
from contextlib import ExitStack
from threadpoolctl import threadpool_limits
from collections import defaultdict
paths=read(N/'studio/runtime-paths.json')
for k,file in [('transport_overrides','transport_bootstrap.py'),('workflow_sources','workflow_bootstrap.py')]:
 runpy.run_path(str(N/'studio'/file))['install'](B/'cna_wgd_agent',paths[k])
from bioalgo.subclone_partition import _manual_partition,_align,_partition_counts
from bioalgo.artifact_storage import open_array_manifest
d=P/read(R/'launches/dual-supplied-partition-20261204-r1/launch.json')['invocation']['run_ids'][-1]
b=read(d/'stages/round-005-development/complete.json')['result']
assert b['split']=='development'
w=read(d/'stages/round-005-wgd/complete.json')['result']
assert w['panel']['split']=='development' and w['panel']['frozen_asset']['key']=='development'
index={r['case_id']:r['application'] for r in w['results']}
rows=[dict(scenario='wgd_positive',family=c['family'],application=index[c['id']],truth=c['truth_manifest']) for c in w['panel']['cases'] if c['stratum']=='distributional' and c['reference_mode']=='supplied']
rows += [r for r in b['rows'] if r['scenario'] in ('no_cna','transcriptional')]
assert len(rows)==36
data=[]
def pooled(ar,ix,rr,seg,mask):
 g=np.where(mask)[0]
 Y=np.where(ar['count_mask'][:,g],ar['counts'][:,g],0).astype(float)
 # Use equal spot weight, avoiding excess influence of high-depth cells.
 depth=Y.sum(1)
 Y/=np.maximum(1,depth)[:,None]
 nseg=seg.max()+1
 sample=lambda idx: np.bincount(seg[g],Y[idx].mean(0),minlength=nseg)
 a,z=sample(ix),sample(rr)
 h=np.log2((a+.0003)/(z+.0003))
 return h-np.median(h)
with threadpool_limits(limits=1):
 for r in rows:
  with np.load(Path(r['application']['job']['cwd'])/'input.npz',allow_pickle=False) as ar:
   a={k:ar[k] for k in ('counts','count_mask','coordinates','spatial_valid_mask','reference_mask','gene_to_bin','bin_chromosomes','section_ids','starts','chromosomes','spot_ids')}
  refs=a['reference_mask']
  gb,bc=a['gene_to_bin'],a['bin_chromosomes']
  ranks=np.zeros(len(gb),int)
  for chrom in np.unique(a['chromosomes']):
   j=np.flatnonzero(a['chromosomes']==chrom);j=j[np.argsort(a['starts'][j],kind='stable')];ranks[j]=np.arange(len(j))
  first=ranks%2==0
  mapped=(gb>=0)&(gb<len(bc)); first &= mapped; second=~first & mapped
  design={**a,'counts':a['counts'][:,first],'count_mask':a['count_mask'][:,first]}
  labels=_manual_partition(design,gb[first],bc,~refs)
  bounds=np.r_[0,1+np.flatnonzero(bc[1:]!=bc[:-1]),len(bc)]
  bins=np.concatenate([np.arange(l,h,6) for l,h in zip(bounds,bounds[1:])])
  seg=np.searchsorted(bins, np.maximum(gb,0),side='right')-1
  scores=[]
  for i in np.unique(labels[labels>=0]):
   g=labels==i
   f=pooled(a,g,refs,seg,first);t=pooled(a,g,refs,seg,second)
   scores.append([np.quantile(abs(t),.90),np.corrcoef(f,t)[0,1],np.quantile(np.minimum(np.abs(f),np.abs(t))*(np.sign(f)==np.sign(t)),.90)])

  truth=None
  if 'truth' in r:
   with open_array_manifest(r['truth']) as (_,t):
    truth={k:t[k] for k in ('clone_ids','wgd_clone')}
    for k in ('pure_mask','clone_labels'):
     truth[k]=_align(t['spot_ids'],t[k],a['spot_ids'])
  data.append((r['family'],r['scenario'],labels,[(i,v[-1]) for i,v in zip(np.unique(labels[labels>=0]),scores)],refs,truth))
acc=defaultdict(lambda:defaultdict(int))
for fam,sc,labels,scores,refs,truth in data:
 other=[v for f,z,_,ss,_,_ in data if f!=fam and z!='wgd_positive' for _,v in ss]
 cutoff=max(other)
 keep=np.array([i for i,v in scores if v>cutoff],dtype=int)
 filt=np.where(np.isin(labels,keep),labels,-1)
 for method,cl in [('initial_partition',labels),('replicated_signal',filt)]:
  q=acc[(sc,method)]
  q['cases']+=1;q['called_cases']+=int(np.any(cl>=0));q['groups']+=len(np.unique(cl[cl>=0]))
  if truth is not None:
   v=_partition_counts(truth,cl,refs)
   for k in ('truth','matched'):q[k]+=v[k]
for k,v in acc.items():print(k,dict(v))
