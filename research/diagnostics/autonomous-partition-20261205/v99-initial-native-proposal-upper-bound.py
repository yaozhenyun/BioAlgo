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

import tempfile,subprocess,numpy as np
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
h=P/'studio-20261205T103909Z-c02d2ea8-denovo'
stage=h/'stages/round-001-partition-pilot-initial'
pilot=read(stage/'complete.json')['result']
src=Path(read(h/'stages/round-001-develop-submission-0/complete.json')['result']['workspace'])/'candidate.py'
sha=hashlib.sha256(src.read_bytes()).hexdigest()
assert sha==pilot['candidate_sha256']=='2fa091b826aa0ef7a170b3acfc3863a0e1e3220568899242cb73a778af2be96b'
paths=read(U/'studio/runtime-paths.json')
for n,k in [('transport','transport_overrides'),('workflow','workflow_sources')]:runpy.run_path(str(U/'studio'/(n+'_bootstrap.py')))['install'](B/'cna_wgd_agent',paths[k])
from bioalgo.artifact_storage import open_array_manifest
from bioalgo.subclone_partition import _align,_partition_counts
panel=read(h/'stages/wgd-development-panel/complete.json')['result'];assert panel['split']==panel['frozen_asset']['key']=='development'
cases={hashlib.sha256(Path(c['observation_manifest']).read_bytes()).hexdigest():c for c in panel['cases'] if c['stratum']=='distributional' and c['reference_mode']=='supplied'}
jobs=[]
for path in sorted(stage.glob('attempt-*/positive-*/application.json')):
 a=read(path)
 if a['observation_manifest_sha256'] in cases:jobs.append((cases[a['observation_manifest_sha256']],a))
assert len(jobs)==4
hook="""import sys, json, numpy as np
sys.path.insert(0,'/model')
import candidate as c
original=c.confirm_bank
arms=[]
force=None
def capture(data,C,bank,*args,**kwargs):
    options=list(bank)
    arms[:]=[(float(s),int(k)) for _,s,k in options]
    p,q=original(data,C,iter(options),*args,**kwargs)
    return (p if force is None else options[force][0].copy()),q
c.confirm_bank=capture
sys.argv=['candidate.py','--input','/work/input.npz','--output','/dev/null']
c.main()
print('@@arms '+json.dumps(arms))
for j in range(len(arms)):
    force=j
    c.main()
"""
def measure(job):
 c,ap=job;cmd=ap['job']['command']; wd=Path(ap['job']['cwd'])
 assert ap['candidate_sha256']==sha and not ap['candidate_arguments'] and hashlib.sha256((wd/'input.npz').read_bytes()).hexdigest()==ap['input_sha256']
 head=cmd[:cmd.index('--mount')];del head[head.index('--name'):head.index('--name')+4]
 assert head[head.index('--network')+1]=='none' and '--read-only' in head
 image=ap['image']
 r=subprocess.run(head+['--mount',f'type=bind,source={wd},target=/work,readonly','--mount',f'type=bind,source={src},target=/model/candidate.py,readonly','--workdir','/work',image,'python','-B','-c',hook],capture_output=True,text=True,timeout=240)
 if r.returncode:raise ValueError((c['id'],r.stderr[-500:]))
 lines=r.stdout.splitlines()
 arm=next(json.loads(l[7:]) for l in lines if l.startswith('@@arms '))
 parts=[json.loads(l.partition('] ')[2]) for l in lines if l.startswith('[bioalgo-partition] ')]
 pp=[np.array(l['labels']) for l in parts if l['stage']=='proposed']
 assert len(pp)==len(arm)+1 and any(np.array_equal(pp[0],q) for q in pp[1:])
 with np.load(wd/'input.npz',allow_pickle=False) as a,open_array_manifest(c['truth_manifest']) as (_,t):
    truth={k:t[k] for k in ('clone_ids','wgd_clone')}
    for k in ('pure_mask','clone_labels'):truth[k]=_align(t['spot_ids'],t[k],a['spot_ids'])
    ref=a['reference_mask']
    scores=[_partition_counts(truth,q,ref) for q in pp]
 return dict(case=c['id'],default=scores[0]['matched'],default_groups=scores[0]['predicted'],best=max(z['matched'] for z in scores[1:]),tested=len(arm),best_groups=sorted({z['predicted'] for z in scores[1:] if z['matched']==max(v['matched'] for v in scores[1:])}),groups_tried=sorted({z['predicted'] for z in scores[1:]}))
with ThreadPoolExecutor(2) as pool:rows=list(pool.map(measure,jobs))
assert sum(r['default'] for r in rows)==pilot['stages']['proposed']['matched']
print(json.dumps(dict(scope='Retrospective upper bound on the original source proposal pool, using full memberships and the native projection to other spots. Truth only on host.',candidate=sha,rows=rows)),flush=True)
