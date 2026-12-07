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

import numpy as np
from collections import defaultdict
from itertools import permutations,product
from threadpoolctl import threadpool_limits
paths=read(W/'studio/runtime-paths.json')
for name,key in [('transport','transport_overrides'),('workflow','workflow_sources')]:
 runpy.run_path(str(W/'studio'/(name+'_bootstrap.py')))['install'](B/'cna_wgd_agent',paths[key])
from bioalgo.artifact_storage import open_array_manifest
from bioalgo.subclone_partition import _align,_partition_counts
h=P/'studio-20261202T154610Z-d6d97c17-parent'
wf=read(h/'stages/round-001-wgd/complete.json')['result'];source=wf['candidate_sha256']
assert source=='a6b7ab309fbc9eca5b5117e975875762c1feadcb51b58ffb56786c5de67fa1f3' and wf['panel']['split']==wf['panel']['frozen_asset']['key']=='development'
by={r['case_id']:r for r in wf['results']}
def pair_counts(t,y,sec,within):
 i,j=np.triu_indices(len(y),1)
 same_sec=sec[i]==sec[j]
 both=(y[i]>=0)&(y[j]>=0)&(same_sec if within else ~same_sec)
 positive=t[i]==t[j];called=y[i]==y[j]
 return {'paired_true':int(np.count_nonzero(both&positive)), 'paired_called':int(np.count_nonzero(both&called)), 'paired_correct':int(np.count_nonzero(both&called&positive))}
def best_section_relabel(truth,lab,sec,ref):
    # Fix one section's spelling; any global one-to-one alignment of the second
    # is equivalent up to relabelling. Extra IDs allow genuinely different groups.
    sec_ids=np.unique(sec);assert len(sec_ids)==2
    first,second=(sec==s for s in sec_ids)
    a=np.unique(lab[first & (lab>=0)]);b=np.unique(lab[second & (lab>=0)])
    assert max(len(a),len(b))<=5
    best=0
    # An injective remap cannot split or merge groups within a section. Labels
    # unmatched to rows in the first section can each use a fresh unique ID.
    free=1+int(max(lab.max(),0))
    def recurse(i,used,work):
        nonlocal best
        if i==len(b):
            val=_partition_counts(truth,work,ref)['matched']
            best=max(best,int(val));return
        for target in [*a,free+i]:
            if target in used:continue
            copy=work.copy();copy[second & (lab==b[i])]=target
            recurse(i+1,used|{target},copy)
    recurse(0,set(),lab.copy());return best
summary=defaultdict(lambda:defaultdict(int))
with threadpool_limits(limits=1):
 for c in wf['panel']['cases']:
    if c['stratum']!='distributional':continue
    mode=c['reference_mode'];rec=by[c['id']];ap=rec['application'];assert ap['candidate_sha256']==source
    with np.load(Path(ap['job']['cwd'])/'input.npz',allow_pickle=False) as a,open_array_manifest(c['truth_manifest']) as (_,t),open_array_manifest(ap['prediction']) as (_,pred):
        spot=a['spot_ids'];ref=a['reference_mask'];sec=a['section_ids']
        truth={k:t[k] for k in ('clone_ids','wgd_clone')}
        for k in ('pure_mask','clone_labels'):truth[k]=_align(t['spot_ids'],t[k],spot)
        lab=_align(pred['spot_ids'],pred['clone_labels'],spot)
        sc=_partition_counts(truth,lab,ref)
        assert sc['matched']==rec['score']['matched_clones']
        z=summary[mode];z['cases']+=1;z['matched']+=int(sc['matched']);z['possible_by_section_relabelling']+=best_section_relabel(truth,lab,sec,ref)
        tt=truth['clone_labels'];pure=truth['pure_mask'].astype(bool);tumor=pure&(tt!=0);norm=pure&(tt==0)
        z['true_tumor_spots']+=int(tumor.sum());z['assigned_tumor']+=int((tumor&(lab>=0)).sum());z['assigned_pure_normal']+=int((norm&(lab>=0)).sum())
        # Distinct meaningful failure classes. Within each true group count
        # threshold-satisfying best overlap or loss to insufficient assignment.
        for cl in np.unique(tt[tumor]):
            member=tumor&(tt==cl);total=int(member.sum())
            if 2*int((member&(lab>=0)).sum())<total:z['too_few_tumor_assigned']+=1
            else:
                intersections=[int((member&(lab==i)).sum()) for i in np.unique(lab[lab>=0])]
                if max(intersections,default=0)*2<total:z['split_below_half']+=1
                elif max((int((member&(lab==i)).sum())/int((pure&(member|(lab==i))).sum()) for i in np.unique(lab[lab>=0])),default=0)<.5:
                    z['overlap_diluted_by_other_spots']+=1
                else:z['individually_reachable']+=1
        for within,k in [(True,'within'),(False,'across')]:
            for nm,v in pair_counts(tt[tumor],lab[tumor],sec[tumor],within).items():z[k+'_'+nm]+=v
assert set(summary)=={'supplied','inferred'}
print(json.dumps(dict(scope='Historical generated default CLI. Pure-spot classifications and retrospective optimal relabelling between two sections, without changing local memberships. Diagnostic oracle only.',candidate=source,summary=dict(summary))),flush=True)
