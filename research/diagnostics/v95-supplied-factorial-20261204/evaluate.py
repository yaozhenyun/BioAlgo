
import json,runpy,sys
from pathlib import Path
sys.dont_write_bytecode=True
B=Path('/opt/bioalgo');U=B/'runtime/releases/cna-wgd-supplied-partition-20261204-r1';I='4142573d-b087-4604-a6af-821466e9b3a4';d=U/'state/invocations'/I
def read(p):
 return json.loads(p.read_text())

import ast,collections
P=B/'external_runs/cna_wgd_agent'
la=read(B/'runtime/launches/dual-supplied-partition-20261204-r1/launch.json')['invocation']['run_ids']
a,b=[P/r for r in la]
def archive(run,n):return read(run/'archive'/f'round-{n:03d}.json')
def code(run,n):return Path(archive(run,n)['code']['path'])
def funs(p):
 return {v.name:(v.lineno,v.end_lineno) for v in ast.walk(ast.parse(p.read_text())) if isinstance(v,ast.FunctionDef)}
def show(p,keys):
 ls=p.read_text().splitlines()
 for k in keys:
  l,r=funs(p)[k];print('\n'.join(f'{i+1} {x}' for i,x in enumerate(ls[l-1:r],l-1)))

import runpy,numpy as np
project=B/'cna_wgd_agent';paths=read(U/'studio/runtime-paths.json')
runpy.run_path(str(U/'studio/transport_bootstrap.py'))['install'](project,paths['transport_overrides'])
runpy.run_path(str(U/'studio/workflow_bootstrap.py'))['install'](project,paths['workflow_sources'])
from bioalgo.subclone_partition import _stage_labels,_align,_partition_counts
from bioalgo.wgd_task import match_truth, POLICY
from bioalgo.artifact_storage import open_array_manifest
from contextlib import ExitStack

from bioalgo.subclone_partition import _manual_partition
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import subprocess, hashlib, os, itertools, datetime
ROOT=Path(__file__).resolve().parent
_,b=[P/r for r in la]
w=read(b/'stages/round-005-wgd/complete.json')['result']
assert w['panel']['split']=='development' and w['panel']['frozen_asset']['key']=='development'
rs={r['case_id']:r for r in w['results']}
rows=[(c['id'],False,c['truth_manifest'],rs[c['id']]['application'])
      for c in w['panel']['cases'] if c['stratum']=='distributional' and c['reference_mode']=='supplied']
batch=read(b/'stages/round-005-development/complete.json')['result']
assert batch['split']=='development'
rows.extend((str(r['seed'])+'-'+r['family'],True,None,r['application'])
            for r in batch['rows'] if r['scenario']=='no_cna')
assert len(rows)==30 and len({r[0] for r in rows})==30
def filehash(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
code_sha=archive(b,5)['code']['sha256']
def evaluate(row):
    case,negative,truth_path,app=row
    job=app['job']; workspace=Path(job['cwd']); cmd=job['command']
    assert filehash(workspace/'candidate.py')==code_sha==app['candidate_sha256']
    assert filehash(workspace/'input.npz')==app['input_sha256']
    # Retain the archived image, uid, resource bounds, read-only filesystem and network isolation.
    head=cmd[:cmd.index('--mount')]; del head[head.index('--name'):head.index('--name')+4]
    assert '--read-only' in head and head[head.index('--network')+1]=='none'
    image=next(x for x in cmd if x.startswith('sha256:'))
    result=subprocess.run(head+['--mount',f'type=bind,source={workspace},target=/work,readonly',
            '--mount',f'type=bind,source={ROOT/"replay.py"},target=/replay.py,readonly',
            '--workdir','/work',image,'python','-B','/replay.py'],
            check=True,capture_output=True,text=True,timeout=300)
    trials={x['arm']:x['stages'] for x in map(json.loads,result.stdout.splitlines())}
    out={}
    with ExitStack() as stack:
        obs=stack.enter_context(np.load(workspace/'input.npz',allow_pickle=False))
        _,p=stack.enter_context(open_array_manifest(app['prediction']))
        ids=obs['spot_ids'].astype(str);ref=obs['reference_mask'].astype(bool)
        assert ref.any()
        archived=_stage_labels(job['log_path'],len(ids))
        archived['final']=_align(p['spot_ids'],p['clone_labels'],ids)
        assert all(np.array_equal(trials['original'][k],archived[k]) for k in ('screen','proposed','confirmed','final')),case
        if not negative:
            _,t=stack.enter_context(open_array_manifest(truth_path))
            truth={k:t[k] for k in ('clone_ids','wgd_clone')}
            for k in ('pure_mask','clone_labels'):truth[k]=_align(t['spot_ids'],t[k],ids)
        for arm,data in trials.items():
            vectors={k:np.asarray(v,dtype=int) for k,v in data.items()}
            screen=vectors.pop('screen').astype(bool)
            vectors['manual']=_manual_partition(obs,obs['gene_to_bin'],obs['bin_chromosomes'],screen)
            if not negative:
                # Diagnostic ceiling only, never shown to the candidate.
                y=truth['clone_labels'];pure=truth['pure_mask'].astype(bool)
                vectors['ceiling']=np.where(screen & pure & (y!=0),y,-1)
            for stage,labels in vectors.items():
                groups=np.unique(labels[labels>=0])
                token=arm+'/'+stage
                if negative:
                    out[token]=dict(groups=len(groups),assigned=int(np.sum(labels>=0)))
                else:
                    assignments=match_truth(truth,dict(clone_labels=labels,wgd_clone_ids=groups,wgd_score=np.full(len(groups),np.nan)))
                    matched=[int(z['truth_clone_id']) for z in assignments if z['predicted_clone_id'] is not None]
                    out[token]=dict(groups=len(groups),matched=matched,truth=len(assignments),cases=1,
                        assigned=int(np.sum(pure&(y!=0)&(labels>=0))), normal=int(np.sum(pure&(y==0)&~ref&(labels>=0))))
    return case,negative,out
with ThreadPoolExecutor(max_workers=3) as workers:
    cases=list(workers.map(evaluate,rows))
positives=[(c,o) for c,n,o in cases if not n]
negatives=[o for c,n,o in cases if n]
totals={};matches={}
for label in positives[0][1]:
    matched={(c,i) for c,case in positives for i in case[label]['matched']}
    matches[label]=matched
    totals[label]=dict(matched=len(matched),truth=sum(o[label]['truth'] for _,o in positives),
        predicted=sum(o[label]['groups'] for _,o in positives),assigned_pure_tumor=sum(o[label]['assigned'] for _,o in positives),
        assigned_other_pure_normal=sum(o[label]['normal'] for _,o in positives),zero_one_many=[sum(test(o[label]['groups']) for _,o in positives) for test in (lambda v:v==0, lambda v:v==1, lambda v:v>=2)])
    if label in negatives[0]:
        totals[label].update(negative_cases_with_calls=sum(o[label]['groups']>0 for o in negatives),negative_groups=sum(o[label]['groups'] for o in negatives))
contrasts={}
for x,y in itertools.combinations(matches,2):
    old,new=matches[x],matches[y]
    contrasts[x+' -> '+y]=dict(gained=len(new-old),lost=len(old-new),retained=len(old&new))
result=dict(candidate_sha256=code_sha,release=U.name,round=5,positive_cases=len(positives),no_cna_cases=len(negatives),
    strict_reproduced=len(cases),clone_match_iou=POLICY['clone_match_iou_min'],totals=totals,paired=contrasts,
    case_set_sha256=hashlib.sha256(json.dumps(sorted(c for c,_ in positives)).encode()).hexdigest())
out=ROOT/'summary.json'
temp=ROOT/'summary.partial'
temp.write_text(json.dumps(result,indent=2)+'\n');os.replace(temp,out)
print('verified', len(cases),'case replays',flush=True)
