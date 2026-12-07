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

import tempfile
import subprocess
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import yaml
d=R/'diagnostics/autonomous-partition-20261205'
srcroot=P/'studio-20261205T122703Z-1da79067-denovo'
head=read(srcroot/'stages/round-001-partition-module-1-source/complete.json')['result']
assert head['source_sha256']=='3380a600412de55be3babd0b70be8ce48f2b51da77964e3ffc75403428f02b1c'
s=Path(head['source_path']).read_text()
assert hashlib.sha256(s.encode()).hexdigest()==head['source_sha256']
veto="if corroborate(contrast(j, k), 0) > 0:"
assert s.count(veto)==1
s=s.replace(veto,'if True:  # isolated, previously tested single-factor intervention')
needle="    if not marked:\n        leaves = "
assert s.count(needle)==1
s=s.replace(needle,"""    raw_partition = np.full(n,-1,dtype=np.int64)
    for index, members in enumerate(rows for rows, child in zip(nodes,children) if child is None):
        raw_partition[members] = index
    report_membership('proposed', raw_partition)
"""+needle)
s=s.replace('def partition(obs):','def _deferred(obs):',1)
s+="""
def report_membership(name,labels):pass
def partition(obs):
    proposed=[]
    publish=globals()['report_membership']
    def capture(name, values):
        proposed.append(np.asarray(values).copy())
        publish(name, values)
    globals()['report_membership']=capture
    try:
        final,normal=_deferred(obs)
    finally:
        globals()['report_membership']=publish
    if proposed:
        retain=proposed[0].copy()
        if np.any(final>=0):
            retain[normal]=-1
        else:
            retain[:]=-1
        publish('confirmed',retain)
    return final,normal
"""
paths=read(Z/'studio/runtime-paths.json')
for name,kind in [('transport','transport_overrides'),('workflow','workflow_sources')]:
    runpy.run_path(str(Z/'studio'/(name+'_bootstrap.py')))['install'](B/'cna_wgd_agent',paths[kind])
from bioalgo import partition_specialist as ps
wp=read(srcroot/'stages/wgd-development-panel/complete.json')['result']
bank=read(P/'studio-20261202T154610Z-d6d97c17-parent/stages/round-001-development/complete.json')['result']
assert wp['split']==bank['split']=='development'
cases=[(c['id'],c['reference_mode'],c) for c in wp['cases'] if c['stratum']=='distributional']
cases += [(str(c['seed'])+'-'+c['family']+'-'+c['scenario']+'-'+m,c['scenario']+'_'+m,c) for c in bank['rows'] if c['scenario'] in ('no_cna','transcriptional') for m in ('supplied','inferred')]
assert len(cases)==len(set(k for k,m,c in cases))==72
settings=read(Path(read(srcroot/'stages/round-001-partition-module-1-scores/complete.json')['result']['measurement_root'])/'case-0/application.json')
cfg=yaml.safe_load((Z/'dual.yaml').read_text());source=s.encode()
def run(item):
    from bioalgo.artifact_storage import open_array_manifest
    from bioalgo.subclone_partition import _align
    from bioalgo.wgd_task import match_truth
    import numpy as np
    key,mode,c=item
    with tempfile.TemporaryDirectory(dir=R/'tmp',prefix='veto-membership-audit-') as td:
        where=Path(td)/'case';row=ps.run_case(c,mode,source,where,settings['image'],cfg['candidate_execution_limits'],120)
        assert row['status']=='scored' and row['membership_stages']['proposed']['truth']==3
        job=read(where/'application.json')['job'];out=Path(job['output_dir'])
        with np.load(where/'workspace/input.npz',allow_pickle=False) as obs,open_array_manifest(c['truth_manifest']) as (_,t):
            truth={k:t[k] for k in ('clone_ids','wgd_clone')}
            for k in ('clone_labels','pure_mask'):truth[k]=_align(t['spot_ids'],t[k],obs['spot_ids'])
            supplied=obs['reference_mask'].astype(bool)
        lab,_=ps.read_output(out/'trace-proposed.npz',len(supplied))
        _,ref=ps.read_output(out/'labels.npz',len(supplied))
    ids=np.unique(lab[lab>=0]);pred=dict(clone_labels=lab,wgd_clone_ids=ids,wgd_score=np.full(len(ids),np.nan))
    matches=match_truth(truth,pred);correct={x['predicted_clone_id'] for x in matches if x['predicted_clone_id'] is not None}
    pure=truth['pure_mask'].astype(bool);true=truth['clone_labels']
    groups=[]
    for g in ids:
        cells=(lab==g)&pure;tot=int(cells.sum());norm=int(np.sum(cells&(true==0)))
        groups.append(dict(id=int(g),matched=int(g) in correct,pure=tot,normal=norm,tumour=tot-norm,
                           background_majority=(2*norm>tot),background_80pc=(tot>0 and 5*norm>=4*tot),
                           background_fraction=norm/tot if tot else None,reference_members=int(np.sum((lab==g)&ref))))
    conservative=lab.copy()
    for g in groups:
        if g['background_majority']:conservative[lab==g['id']]=-1
    remaining=np.unique(conservative[conservative>=0]);match2=match_truth(truth,dict(clone_labels=conservative,wgd_clone_ids=remaining,wgd_score=np.full(len(remaining),np.nan)))
    return dict(key=key,mode=mode,groups=groups,pure_ref_normal=int((pure&ref&(true==0)).sum()),pure_ref_tumour=int((pure&ref&(true!=0)).sum()),
                retained=len(remaining),matched_kept=sum(x['predicted_clone_id'] is not None for x in match2))
cases=[item for item in cases if item[1] in ('supplied','inferred')]
with ThreadPoolExecutor(2) as pool:rows=list(pool.map(run,cases))
summary={}
for mode in ('supplied','inferred'):
    part=[r for r in rows if r['mode']==mode];groups=[g for r in part for g in r['groups']];miss=[g for g in groups if not g['matched']]
    summary[mode]=dict(cases=len(part),unmatched=len(miss),unmatched_majority_background=sum(g['background_majority'] for g in miss),
                       unmatched_80pc_background=sum(g['background_80pc'] for g in miss),
                       correct_majority_background=sum(g['background_majority'] and g['matched'] for g in groups),
                       oracle_groups=sum(r['retained'] for r in part),oracle_matches=sum(r['matched_kept'] for r in part),
                       native_ref_pure_normal=sum(r['pure_ref_normal'] for r in part),native_ref_pure_tumour=sum(r['pure_ref_tumour'] for r in part),
                       native_ref_empty_cases=sum(r['pure_ref_normal']+r['pure_ref_tumour']==0 for r in part))
out=d/'v102-deferred-tree-background-audit.json'
with out.open('x') as f:json.dump(dict(source=head['source_sha256'],intervention=hashlib.sha256(source).hexdigest(),scope='Frozen positive-case diagnosis only. Pure reference counts use the returned reference mask. The oracle discards majority-normal groups using truth solely for attribution, never deployment.',rows=rows,summary=summary),f,indent=2)
print(summary)
