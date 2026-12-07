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

Z=R/'releases/cna-wgd-isolated-membership-20261205-r7';J=R/'launches/dual-isolated-membership-20261205-r7';S=Q/'repair-negative-pair-isolation'

hook="import importlib.util,sys,json,numpy as np\nout={}\nwith np.load('/work/input.npz',allow_pickle=False) as a:obs={k:a[k] for k in a.files}\nfor arm in ('original','deferred'):\n path='/work/partition_head.py' if arm=='original' else '/alternative.py'\n spec=importlib.util.spec_from_file_location(arm,path);mod=importlib.util.module_from_spec(spec);sys.modules[arm]=mod;spec.loader.exec_module(mod)\n before=[]\n def trace(frame,event,arg):\n  if frame.f_code is not mod.partition.__code__:return None\n  if event=='call':\n   frame.f_trace_lines=False\n   return trace\n  if event=='return':\n   v=frame.f_locals\n   prop=np.full(len(obs['spot_ids']),-1,dtype=int)\n   for k,i in enumerate([rows for rows,children in zip(v.get('nodes',[]),v.get('children',[])) if children is None]):prop[i]=k\n   before.append(prop.tolist())\n  return trace\n sys.settrace(trace);labels,normal=mod.partition(obs);sys.settrace(None);assert len(before)==1\n out[arm]=dict(proposed=before[0],final=labels.tolist(),normal=normal.tolist())\nprint(json.dumps(out))\n"
import concurrent.futures, tempfile, subprocess
import numpy as np
paths=read(Z/'studio/runtime-paths.json')
for n,k in [('transport','transport_overrides'),('workflow','workflow_sources')]:runpy.run_path(str(Z/'studio'/(n+'_bootstrap.py')))['install'](B/'cna_wgd_agent',paths[k])
from bioalgo.partition_pilot import examples
from bioalgo.subclone_partition import _align,_partition_counts
from bioalgo.artifact_storage import open_array_manifest
rr=P/'studio-20261205T122703Z-1da79067-denovo';ss=read(rr/'stages/round-001-partition-module-1-scores/complete.json')['result'];root=Path(ss['measurement_root']);head=read(rr/'stages/round-001-partition-module-1-source/complete.json')['result']
src=Path(head['source_path']);sha=hashlib.sha256(src.read_bytes()).hexdigest();assert sha==head['source_sha256']==ss['source_sha256'] and sha.startswith('3380a600412d')
wp=read(rr/'stages/wgd-development-panel/complete.json')['result']
cases,neg=examples(wp,{'split':'development','cases':[]})
assert len(cases)==8
text=src.read_text();original='if corroborate(contrast(j, k), 0) > 0:';assert text.count(original)==1
variant=text.replace(original,'if True:  # isolated test: defer molecular confirmation to the downstream filter')
def score(item):
 i,c=item;mode=c['reference_mode'];native=read(root/f'receipt-{i}.json');app=read(root/f'case-{i}/application.json');assert native['observation_sha256']==hashlib.sha256(Path(c['observation_manifest']).read_bytes()).hexdigest()
 wd=Path(app['job']['cwd']);assert hashlib.sha256((wd/'input.npz').read_bytes()).hexdigest()==native['input_sha256'] and hashlib.sha256((wd/'partition_head.py').read_bytes()).hexdigest()==sha
 cmd=app['job']['command'];j=cmd.index('--mount');hd=cmd[:j];ix=hd.index('--name');del hd[ix:ix+4];assert '--read-only' in hd and hd[hd.index('--network')+1]=='none'
 proc=subprocess.run(hd+cmd[j:j+2]+['--mount',f'type=bind,source={change},target=/alternative.py,readonly','--workdir','/work',app['image'],'python','-B','-c',hook],capture_output=True,text=True,timeout=180)
 if proc.returncode:raise RuntimeError((i,proc.stderr[-500:]))
 result=json.loads(proc.stdout)
 with np.load(Path(app['job']['output_dir'])/'labels.npz',allow_pickle=False) as o:assert np.array_equal(o['clone_labels'],result['original']['final']) and np.array_equal(o['normal_reference_mask'],result['original']['normal'])
 with np.load(wd/'input.npz',allow_pickle=False) as x,open_array_manifest(c['truth_manifest']) as (_,t):
  truth={k:t[k] for k in ('clone_ids','wgd_clone')}
  for k in ('pure_mask','clone_labels'):truth[k]=_align(t['spot_ids'],t[k],x['spot_ids'])
  row={}
  for arm,data in result.items():
   for stage in ('proposed','final'):
    y=np.array(data[stage]);ref=np.asarray(x['reference_mask'],dtype=bool) if stage=='proposed' else np.asarray(data['normal'],dtype=bool)
    q=_partition_counts(truth,y,ref);row[arm+'/'+stage]=dict(groups=int(len(np.unique(y[y>=0]))),matched=int(q['matched']),truth=int(q['truth']))
  return dict(case=c['id'],mode=mode,measurements=row)
with tempfile.TemporaryDirectory(dir=R/'tmp',prefix='partition-veto-contrast-') as d:
 change=Path(d)/'alternative.py';change.write_text(variant);change.chmod(0o644)
 with concurrent.futures.ThreadPoolExecutor(2) as ex:rows=list(ex.map(score,enumerate(cases)))
out=R/'diagnostics/autonomous-partition-20261205/v102-defer-first-veto-pilot.json'
summary={}
for mode in ('supplied','inferred'):
 group=[r for r in rows if r['mode']==mode];summary[mode]={k:{m:sum(r['measurements'][k][m] for r in group) for m in ('groups','matched','truth')} for k in group[0]['measurements']}
with out.open('x') as f:json.dump(dict(source=sha, intervention_sha256=hashlib.sha256(variant.encode()).hexdigest(),scope='Isolated single veto on eight intact positive pilot observations. Scientifically unqualified; no negative controls in this explanatory contrast.',rows=rows,summary=summary),f,indent=2)
print(summary)