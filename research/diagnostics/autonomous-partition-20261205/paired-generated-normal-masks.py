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

from collections import defaultdict
import numpy as np
from threadpoolctl import threadpool_limits
paths=read(U/'studio/runtime-paths.json')
for n,k in [('transport','transport_overrides'),('workflow','workflow_sources')]:runpy.run_path(str(U/'studio'/(n+'_bootstrap.py')))['install'](B/'cna_wgd_agent',paths[k])
from bioalgo.artifact_storage import open_array_manifest
from bioalgo.subclone_partition import _align,_partition_counts,_manual_partition
h=P/'studio-20261202T154610Z-d6d97c17-parent'; wf=read(h/'stages/round-001-wgd/complete.json')['result']
source='a6b7ab309fbc9eca5b5117e975875762c1feadcb51b58ffb56786c5de67fa1f3'
assert wf['candidate_sha256']==source and wf['panel']['frozen_asset']['key']==wf['panel']['split']=='development'
by_id={r['case_id']:r for r in wf['results']}
pairs={}
for c in wf['panel']['cases']:
 if c['stratum']=='distributional':pairs.setdefault(c['pair_group'],{})[c['reference_mode']]=c
assert len(pairs)==24
summary=defaultdict(lambda:defaultdict(int))
with threadpool_limits(limits=1):
 for paired in pairs.values():
    obs=[]; ref_mode={}
    for m in ('supplied','inferred'):
        c=paired[m]; rec=by_id[c['id']];app=rec['application'];assert app['candidate_sha256']==source
        with np.load(Path(app['job']['cwd'])/'input.npz',allow_pickle=False) as a:
            view={k:a[k] for k in ('counts','count_mask','coordinates','spatial_valid_mask','reference_mask','gene_to_bin','bin_chromosomes','section_ids','spot_ids')}
        obs.append(view)
        with open_array_manifest(app['prediction']) as (_,pred):
            mask=_align(pred['spot_ids'],pred['normal_reference_mask'],view['spot_ids']).astype(bool)
        ref_mode[m]=mask
        if m=='supplied':assert np.array_equal(mask,view['reference_mask'])
        if m=='inferred':assert not view['reference_mask'].any()
    a,b=obs
    for key in a:
        if key=='reference_mask':continue
        if a[key].dtype.kind in ('f','c'):assert np.array_equal(a[key],b[key],equal_nan=True),key
        else:assert np.array_equal(a[key],b[key]),key
    with open_array_manifest(paired['inferred']['truth_manifest']) as (_,t):
        truth={k:t[k] for k in ('clone_ids','wgd_clone')}
        for k in ('pure_mask','clone_labels'):truth[k]=_align(t['spot_ids'],t[k],a['spot_ids'])
    for m,rr in ref_mode.items():
        view={**a,'reference_mask':rr}
        lab=_manual_partition(view,a['gene_to_bin'],a['bin_chromosomes'],~rr)
        score=_partition_counts(truth,lab,rr)
        z=summary[m];z['cases']+=1;z['empty_reference']+=int(not rr.any());z['selected_reference_spots']+=int(rr.sum())
        pure=truth['pure_mask'].astype(bool)
        z['selected_pure_tumor']+=int((rr & pure & (truth['clone_labels']!=0)).sum())
        z['selected_pure_normal']+=int((rr & pure & (truth['clone_labels']==0)).sum())
        for k in ('truth','matched','predicted','assigned_tumor','pure_tumor'):z[k]+=int(score[k])
        z['native_matched']+=int(by_id[paired[m]['id']]['score']['matched_clones'])
out=dict(scope='Paired retrospective comparator; only donor mask and corresponding exclusions change; evaluator-only scoring.',generated_source_of_donor_masks=source,scores=dict(summary))
print(json.dumps(out),flush=True)
