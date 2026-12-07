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

import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import hashlib, subprocess, numpy as np
paths=read(U/'studio/runtime-paths.json')
for n,k in [('transport','transport_overrides'),('workflow','workflow_sources')]:runpy.run_path(str(U/'studio'/(n+'_bootstrap.py')))['install'](B/'cna_wgd_agent',paths[k])
from bioalgo.artifact_storage import open_array_manifest
from bioalgo.subclone_partition import _align,_partition_counts
hist=P/'studio-20261202T154610Z-d6d97c17-parent'
w=read(hist/'stages/round-001-wgd/complete.json')['result']
source=Path(read(hist/'archive/round-001.json')['code']['path'])
code=hashlib.sha256(source.read_bytes()).hexdigest()
assert code==w['candidate_sha256'] and w['panel']['frozen_asset']['key']==w['panel']['split']=='development'
by={x['case_id']:x for x in w['results']}
jobs=[(c['id'],'positive',c['truth_manifest'],by[c['id']]['application'],by[c['id']]['score']['matched_clones']) for c in w['panel']['cases'] if c['stratum']=='distributional' and c['reference_mode']=='inferred']
neg=read(hist/'stages/round-001-reference-free/complete.json')['result']['rows']
for row in neg:
 if row['scenario'] in ('no_cna','transcriptional'):
    ap=row['application']
    assert row['view_manifest_sha256']==ap['observation_manifest_sha256']==hashlib.sha256(Path(row['reference_free_observation']).read_bytes()).hexdigest()
    jobs.append((row['id'],row['scenario'],None,ap,None))
assert len(jobs)==36
hook="""import sys,json
sys.path.insert(0,'/model')
import candidate as c
prior=c.predict
def capture(*args,**kwargs):
    result=prior(*args,**kwargs)
    print('@@labels '+json.dumps(result['clone_labels'].tolist()))
    return result
c.predict=capture
sys.argv=['candidate.py','--input','/work/input.npz','--output','/dev/null']
c.main()
"""
def apply(it):
 key,scenario,tp,ap,expected=it
 cmd=ap['job']['command'];head=cmd[:cmd.index('--mount')]
 del head[head.index('--name'):head.index('--name')+4]
 assert ap['candidate_sha256']==code and not ap['candidate_arguments']
 assert head[head.index('--network')+1]=='none' and '--read-only' in head
 image=next(x for x in cmd if x.startswith('sha256:'))
 inp=Path(ap['job']['cwd'])/'input.npz';assert hashlib.sha256(inp.read_bytes()).hexdigest()==ap['input_sha256']
 with np.load(inp,allow_pickle=False) as ar,open_array_manifest(ap['prediction']) as (_,pred):
    obs={k:ar[k] for k in ar.files}
    assert not obs['reference_mask'].any()
    spot=obs['spot_ids'];orig=_align(pred['spot_ids'],pred['clone_labels'],spot)
    rr=_align(pred['spot_ids'],pred['normal_reference_mask'],spot).astype(bool)
    obs['reference_mask']=rr
 with tempfile.TemporaryDirectory(prefix='bioalgo-mask-replay-',dir=R/'tmp') as td:
    work=Path(td);np.savez(work/'input.npz',**obs)
    proc=subprocess.run(head+['--mount',f'type=bind,source={work},target=/work,readonly','--mount',f'type=bind,source={source},target=/model/candidate.py,readonly','--workdir','/work',image,'python','-B','-c',hook],capture_output=True,text=True,timeout=240)
    if proc.returncode:raise ValueError((key,proc.stderr[-500:]))
    outputs=[json.loads(l[len('@@labels '):]) for l in proc.stdout.splitlines() if l.startswith('@@labels ')]
    assert len(outputs)==1
    attempted=next(json.loads(l.partition('] ')[2])['eligible'] for l in proc.stdout.splitlines() if l.startswith('[bioalgo-diagnostic] ') and json.loads(l.partition('] ')[2]).get('mechanism_id')==22)
    replay=np.array(outputs[0]);assert len(replay)==len(orig)
 vals=dict(case=key,scenario=scenario,native_groups=int(len(np.unique(orig[orig>=0]))),replay_groups=int(len(np.unique(replay[replay>=0]))),attempted=int(attempted),native_matched=0,replay_matched=0)
 if tp is not None:
    with open_array_manifest(tp) as (_,t):
        truth={k:t[k] for k in ('clone_ids','wgd_clone')}
        for k in ('pure_mask','clone_labels'):truth[k]=_align(t['spot_ids'],t[k],spot)
        for name,labels in [('native',orig),('replay',replay)]:vals[name+'_matched']=int(_partition_counts(truth,labels,rr)['matched'])
        assert vals['native_matched']==expected
 return vals
with ThreadPoolExecutor(2) as pool:rows=list(pool.map(apply,jobs))
summary={}
for scenario in ('positive','no_cna','transcriptional'):
 mm=[x for x in rows if x['scenario']==scenario]
 summary[scenario]=dict(cases=len(mm),opened_discovery=sum(x['attempted']>0 for x in mm))
 for arm in ('native','replay'):
    for measure in ('groups','matched'):summary[scenario][arm+'_'+measure]=sum(x[arm+'_'+measure] for x in mm)
    summary[scenario][arm+'_called']=sum(x[arm+'_groups']>0 for x in mm)
print(json.dumps(dict(scope='Development intervention: unmodified generated source receives its own estimated normal spots as supplied input. Includes any changes in recalibration and mode-dependent grouping; outside native deployment.',code=code,summary=summary)),flush=True)
