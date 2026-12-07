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

from bioalgo.partition_pilot import examples
d=P/'studio-20261205T094201Z-7da3fc36-denovo';actual=read(d/'stages/round-001-partition-pilot-revision/complete.json')['result']
src=Path(read(d/'stages/round-001-partition-revision-submission-0/complete.json')['result']['workspace'])/'candidate.py'
assert hashlib.sha256(src.read_bytes()).hexdigest()==actual['candidate_sha256']
pos,_=examples(w['panel'],{'split':'development','cases':[]}); ids={c['id'] for c in pos if c['reference_mode']=='supplied'}
chosen=[j for j in jobs if j[0] in ids]
for scenario in ('no_cna','transcriptional'):
 for fam in sorted({r['family'] for r in batch['rows']}):
  chosen.append(next(j for j in jobs if j[1]==scenario and j[0].startswith(fam+'/')))
assert len(chosen)==8
hook="""import sys,numpy as np,json
sys.path.insert(0,'/model')
import candidate as c
scale=int(sys.argv.pop())
orig=c.add_coordinates
def adjust(distance,*a):
    before=distance.copy()
    mask=orig(distance,*a)
    if scale!=1:distance[:]=before+scale*(distance-before)
    return mask
c.add_coordinates=adjust
choose=c.choose_partition
def trace(*a,**kw):
    y,n=choose(*a,**kw);print('@@final '+json.dumps(y.tolist()));return y,n
c.choose_partition=trace
sys.argv=['candidate.py','--input','/work/input.npz','--output','/dev/null']
c.main()
"""
def trial(it):
 case,scale=it;id,sc,tp,op,app,_=case;wd=Path(app['job']['cwd']);cmd=app['job']['command'];head=cmd[:cmd.index('--mount')];del head[head.index('--name'):head.index('--name')+4]
 assert '--read-only' in head and head[head.index('--network')+1]=='none'
 assert hashlib.sha256((wd/'input.npz').read_bytes()).hexdigest()==app['input_sha256']
 image=next(x for x in cmd if x.startswith('sha256:'));p=subprocess.run(head+['--mount',f'type=bind,source={wd},target=/work,readonly','--mount',f'type=bind,source={src},target=/model/candidate.py,readonly','--workdir','/work',image,'python','-B','-c',hook,str(scale)],capture_output=True,text=True,timeout=180)
 if p.returncode:raise RuntimeError((id,p.stderr[-650:]))
 labels=dict(final=np.asarray(json.loads(next(l for l in p.stdout.splitlines() if l.startswith('@@final '))[8:])))
 for l in p.stdout.splitlines():
  if l.startswith('[bioalgo-partition] '):
   z=json.loads(l.split('] ',1)[1])
   if z['stage'] in ('confirmed','proposed'):labels[z['stage']]=np.asarray(z['labels'])
 stats={}
 with np.load(wd/'input.npz',allow_pickle=False) as ar, (open_array_manifest(tp) if tp else nullcontext((None,None))) as (_,truth):
  if tp:
   tt={k:truth[k] for k in ('clone_ids','wgd_clone')}
   for k in ('pure_mask','clone_labels'):tt[k]=_align(truth['spot_ids'],truth[k],ar['spot_ids'])
  for k,q in labels.items():
   stats[k]=(len(np.unique(q[q>=0])),_partition_counts(tt,q,ar['reference_mask'])['matched'] if tp else 0)
 return id,sc,scale,stats
with ThreadPoolExecutor(2) as workers: res=list(workers.map(trial,((j,f) for j in chosen for f in (0,1,4,16))))
summary={}
for sc in ('positive','no_cna','transcriptional'):
 for f in (0,1,4,16):
  q=[o for _,c,n,o in res if c==sc and n==f];summary[sc+'/'+str(f)]={k:dict(groups=sum(o[k][0] for o in q),matches=sum(o[k][1] for o in q),called=sum(o[k][0]>0 for o in q)) for k in ('proposed','confirmed','final')}
assert summary['positive/1']['final']['matches']==actual['supplied']['matched'] and summary['positive/1']['final']['groups']==actual['supplied']['predicted']
dst=R/'diagnostics/autonomous-partition-20261205/coordinate-sensitivity-v98.json'
with dst.open('x') as out:json.dump(dict(source=actual['candidate_sha256'],scope='diagnostic interventions only; source unchanged; four supplied pilot cases',summary=summary,rows=res),out,indent=2)
print(json.dumps(summary))
