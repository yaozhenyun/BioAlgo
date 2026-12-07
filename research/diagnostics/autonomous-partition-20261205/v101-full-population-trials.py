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

import ast, subprocess,numpy as np
from concurrent.futures import ThreadPoolExecutor
h=P/'studio-20261205T112549Z-186601e4-denovo'
ws=Path(read(h/'stages/round-001-partition-revision-submission-0/complete.json')['result']['workspace']);src=ws/'candidate.py';code=hashlib.sha256(src.read_bytes()).hexdigest()
stage=h/'stages/round-001-partition-pilot-revision'
pilot=read(stage/'complete.json')['result']
assert code==pilot['candidate_sha256'] and code.startswith('b597872dc893')
paths=read(W/'studio/runtime-paths.json')
for n,k in [('transport','transport_overrides'),('workflow','workflow_sources')]:runpy.run_path(str(W/'studio'/(n+'_bootstrap.py')))['install'](B/'cna_wgd_agent',paths[k])
from bioalgo.artifact_storage import open_array_manifest
from bioalgo.subclone_partition import _align,_partition_counts
panel=read(h/'stages/wgd-development-panel/complete.json')['result'];assert panel['split']==panel['frozen_asset']['key']=='development'
cc={hashlib.sha256(Path(c['observation_manifest']).read_bytes()).hexdigest():c for c in panel['cases'] if c['stratum']=='distributional' and c['reference_mode']=='supplied'}
jobs=[]
for f in sorted(stage.glob('attempt-*/positive-*/application.json')):
 ap=read(f)
 if ap['observation_manifest_sha256'] in cc:jobs.append((cc[ap['observation_manifest_sha256']],ap))
assert len(jobs)==4
s=src.read_text().splitlines()
line=next(i+1 for i,l in enumerate(s) if 'if cost < best_cost:' in l and 605<i<670)
base=next(i+1 for i,l in enumerate(s) if 'starts = feasible = best_k = 1' in l and 605<i<670)
hook="""import sys,json,numpy as np
sys.path.insert(0,'/model');import candidate as c
seen=[]
def capture(frame,event,arg):
 if frame.f_code is not c.partition_population.__code__:return
 if event=='line' and frame.f_lineno in (LINE,BASE):
  q=frame.f_locals
  first=frame.f_lineno==BASE
  lab=q['best'] if first else q['lab']
  cost=float(q['best_cost'] if first else q['cost'])
  label=np.full(len(q['answer']),-1,int);label[q['rows']]=lab
  seen.append([1 if first else int(q['k']),cost,float(q['residual'].mean()),label.tolist()])
 return capture
def global_capture(frame,event,arg):
 return capture if frame.f_code is c.partition_population.__code__ else None
sys.settrace(global_capture)
sys.argv=['candidate.py','--input','/work/input.npz','--output','/dev/null']
c.main();sys.settrace(None);print('@@trials '+json.dumps(seen))
""".replace('LINE',str(line)).replace('BASE',str(base))
def calc(it):
 c,ap=it;cmd=ap['job']['command'];wd=Path(ap['job']['cwd'])
 assert ap['candidate_sha256']==code and not ap['candidate_arguments'] and hashlib.sha256((wd/'input.npz').read_bytes()).hexdigest()==ap['input_sha256']
 head=cmd[:cmd.index('--mount')];del head[head.index('--name'):head.index('--name')+4]
 assert head[head.index('--network')+1]=='none' and '--read-only' in head
 p=subprocess.run(head+['--mount',f'type=bind,source={wd},target=/work,readonly','--mount',f'type=bind,source={src},target=/model/candidate.py,readonly','--workdir','/work',ap['image'],'python','-B','-c',hook],capture_output=True,text=True,timeout=150)
 if p.returncode:raise RuntimeError(p.stderr[-500:])
 trials=next(json.loads(l[len('@@trials '):]) for l in p.stdout.splitlines() if l.startswith('@@trials '))
 proposal=next(np.array(x['labels']) for x in (json.loads(l.partition('] ')[2]) for l in p.stdout.splitlines() if l.startswith('[bioalgo-partition] ')) if x['stage']=='proposed')
 with np.load(wd/'input.npz',allow_pickle=False) as a,open_array_manifest(c['truth_manifest']) as (_,t):
  truth={k:t[k] for k in ('clone_ids','wgd_clone')}
  for k in ('pure_mask','clone_labels'):truth[k]=_align(t['spot_ids'],t[k],a['spot_ids'])
  values=[(k,cost,raw,_partition_counts(truth,np.array(labels),a['reference_mask'])['matched']) for k,cost,raw,labels in trials]
  received=_partition_counts(truth,proposal,a['reference_mask'])['matched']
  chosen=min(values,key=lambda q:q[1])
  assert chosen[0]==len(np.unique(proposal[proposal>=0])) and chosen[-1]==received
 return dict(id=c['id'],chosen=chosen[0],native_matches=received,oracle=max(z[3] for z in values),values=values)
with ThreadPoolExecutor(2) as pool:rows=list(pool.map(calc,jobs))
out=R/'diagnostics/autonomous-partition-20261205/v101-full-population-trials.json'
with out.open('x') as f:json.dump(dict(source=code,scope='All actual feasible full-population candidate memberships before model selection on four supplied development examples; oracle is evaluator-only.',rows=rows),f,indent=2)
for x in rows:print(x['id'],x['chosen'],x['native_matches'],x['oracle'],[(k,round(cost,3),round(raw,3),match) for k,cost,raw,match in x['values'] if k<=4])
