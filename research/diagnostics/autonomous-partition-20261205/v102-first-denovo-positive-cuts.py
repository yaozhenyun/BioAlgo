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

X=R/'preparation-releases/partition-specialist-20261205'

Y=R/'releases/cna-wgd-membership-workshop-20261205-r6'
Q=R/'launches/dual-membership-workshop-20261205-r6'

hook="from collections import Counter\nimport sys,numpy as np,json\nsys.path.insert(0,'/work')\nfrom partition_head import partition\nrows=[];checks=Counter();distinct=Counter();result={}\ndef trace(frame,event,arg):\n if frame.f_code.co_filename!='/work/partition_head.py':return None\n name=frame.f_code.co_name\n if event=='call':\n  frame.f_trace_lines=False\n  return trace if name in ('partition','propose','corroborate','distinct','supported') else None\n if event=='return':\n  loc=frame.f_locals\n  if name=='propose':\n   viable=loc.get('viable',[]);rows.append(dict(size=int(loc['i'].size),candidates=len(loc.get('candidates',{})),viable=len(viable),passed=arg is not None))\n  if name=='corroborate':\n   checks[(int(loc['level']), bool(arg and arg>0))]+=1\n  if name=='distinct':distinct[bool(arg)]+=1\n  if name=='partition':\n   result.update(nodes=len(loc.get('nodes',[])),reference_candidates=len(loc.get('leaves',[])),marked=bool(loc.get('marked',False)),normal=int(arg[1].sum()),groups=len(np.unique(arg[0][arg[0]>=0])))\n return trace\nwith np.load('/work/input.npz',allow_pickle=False) as ar:obs={k:ar[k] for k in ar.files}\nsys.settrace(trace)\nlabels,mask=partition(obs)\nsys.settrace(None)\nprint(json.dumps(dict(rows=rows,checks={str(k):v for k,v in checks.items()},distinct=dict(distinct),result=result,labels=labels.tolist(),mask=mask.tolist())))\n"
import subprocess
import numpy as np
from concurrent.futures import ThreadPoolExecutor
rr=P/'studio-20261205T122703Z-1da79067-denovo'
stage=rr/'stages/round-001-partition-module-1-scores'
scores=read(stage/'complete.json')['result'];head=scores['source_sha256'];assert head=='3380a600412de55be3babd0b70be8ce48f2b51da77964e3ffc75403428f02b1c'
root=Path(scores['measurement_root']);assert root.parent==stage
def run(i):
 case=root/f'case-{i}';original=read(root/f'receipt-{i}.json');app=read(case/'application.json');wd=Path(app['job']['cwd'])
 assert original['status']=='scored' and app['candidate_sha256']==head==hashlib.sha256((wd/'partition_head.py').read_bytes()).hexdigest() and original['input_sha256']==hashlib.sha256((wd/'input.npz').read_bytes()).hexdigest()
 cmd=app['job']['command'];cut=cmd.index('--mount');hd=cmd[:cut];ix=hd.index('--name');del hd[ix:ix+4];assert '--read-only' in hd and hd[hd.index('--network')+1]=='none'
 proc=subprocess.run(hd+cmd[cut:cut+2]+['--workdir','/work',app['image'],'python','-B','-c',hook],capture_output=True,text=True,timeout=150)
 if proc.returncode:raise RuntimeError((i,proc.stderr[-800:]))
 row=json.loads(proc.stdout)
 with np.load(Path(app['job']['output_dir'])/'labels.npz',allow_pickle=False) as ar:
  assert np.array_equal(row.pop('labels'),ar['clone_labels']) and np.array_equal(row.pop('mask'),ar['normal_reference_mask'])
 row.update(case=i,truth=original['truth'],matched=original['matched'],input=original['input_sha256'])
 return row
with ThreadPoolExecutor(2) as pool:rows=list(pool.map(run,range(8)))
out=R/'diagnostics/autonomous-partition-20261205/v102-first-denovo-positive-cuts.json'
with out.open('x') as f:json.dump(dict(source=head,scope='Eight positive cases only; read-only tracking; all partition and reference labels equal their saved native outputs.',rows=rows),f,indent=2)
for r in rows[:8]:print(r['case'],r['result'], [(n['candidates'],n['viable'],n['passed']) for n in r['rows']][:4],r['checks'])
