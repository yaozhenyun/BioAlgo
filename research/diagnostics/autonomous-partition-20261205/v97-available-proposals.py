from pathlib import Path
import sys,json,runpy
from datetime import datetime
from zoneinfo import ZoneInfo
sys.dont_write_bytecode=True
B=Path('/opt/bioalgo'); R=B/'runtime'; N=R/'releases/cna-wgd-seg-pilot-20261205-r1'; P=B/'external_runs/cna_wgd_agent'
def read(p):return json.loads(p.read_text())
I='00c3e89a-3bc3-4f6f-ab21-e97e5f500251'
m=read(N/'state/invocations'/I/'manifest.json')

import numpy as np,subprocess,hashlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
paths=read(N/'studio/runtime-paths.json')
for k,z in [('transport_overrides','transport'),('workflow_sources','workflow')]:runpy.run_path(str(N/'studio'/(z+'_bootstrap.py')))['install'](B/'cna_wgd_agent',paths[k])
from bioalgo.subclone_partition import _align,_partition_counts
from bioalgo.artifact_storage import open_array_manifest
from bioalgo.partition_pilot import examples
hook="import sys,json,numpy as np\nsys.path.insert(0,'/work')\nimport candidate as c\ndef emit(labels):\n    if labels is not None: print('@@partition '+json.dumps(np.asarray(labels,dtype=int).tolist()))\nif hasattr(c,'fit_whole_partition'):\n    orig=c.fit_whole_partition\n    def record(*args,**kwargs):\n        result=orig(*args,**kwargs)\n        if result is not None:emit(result.labels)\n        return result\n    c.fit_whole_partition=record\nelse:\n    orig=c.propose\n    def record(g,m,raw,fit,*other):\n        cluster=c.lloyd\n        def attempt(*args,**kwargs):\n            labels=cluster(*args,**kwargs)\n            if labels is not None:\n                full=np.full(len(g),-1,dtype=int);full[fit]=labels;emit(full)\n            return labels\n        c.lloyd=attempt\n        try:return orig(g,m,raw,fit,*other)\n        finally:c.lloyd=cluster\n    c.propose=record\nsys.argv=['candidate.py','--input','/work/input.npz','--output','/dev/null']\nc.main()\n"
def check(item):
 lane,ix,c,dd=item
 folder=dd/('positive-'+str(ix));app=read(folder/'application.json'); job=app['job'];wd=Path(job['cwd']);cmd=job['command']
 assert hashlib.sha256((wd/'candidate.py').read_bytes()).hexdigest()==app['candidate_sha256']
 head=cmd[:cmd.index('--mount')]; del head[head.index('--name'):head.index('--name')+4];assert '--read-only' in head and head[head.index('--network')+1]=='none'
 image=next(x for x in cmd if x.startswith('sha256:'))
 result=subprocess.run(head+['--mount',f'type=bind,source={wd},target=/work,readonly','--workdir','/work',image,'python','-B','-c',hook],capture_output=True,text=True,timeout=180)
 if result.returncode: raise RuntimeError((lane,ix,result.stderr[-700:]))
 attempts=[json.loads(line[12:]) for line in result.stdout.splitlines() if line.startswith('@@partition ')]
 traced=[json.loads(line.split('] ',1)[1]) for line in result.stdout.splitlines() if line.startswith('[bioalgo-partition] ')]
 proposed=next(x['labels'] for x in traced if x['stage']=='proposed')
 with np.load(wd/'input.npz',allow_pickle=False) as ar,open_array_manifest(c['truth_manifest']) as (_,t):
  truth={k:t[k] for k in ('clone_ids','wgd_clone')}
  for k in ('pure_mask','clone_labels'):truth[k]=_align(t['spot_ids'],t[k],ar['spot_ids'])
  def score(x):return _partition_counts(truth,np.asarray(x),ar['reference_mask'])['matched']
  vals=[score(x) for x in attempts];chosen=score(proposed)
  assert any(np.array_equal(x,proposed) for x in attempts)
  return lane,ix,len(attempts),chosen,max(vals)
jobs=[]
for lane in ['parent','denovo']:
 d=P/(m['run_prefix']+'-'+lane);w=read(d/'stages/wgd-development-panel/complete.json')['result']
 cs,_=examples(w,{'split':'development','cases':[]});dd=next((d/'stages/round-001-partition-pilot-initial').glob('attempt-*'))
 jobs.extend((lane,i,c,dd) for i,c in enumerate(cs) if c['reference_mode']=='supplied')
with ThreadPoolExecutor(2) as pool:r=list(pool.map(check,jobs))
for lane in ('parent','denovo'):
 rows=[x for x in r if x[0]==lane];print(lane,rows,'total reported/best available',sum(x[-2] for x in rows),sum(x[-1] for x in rows))
