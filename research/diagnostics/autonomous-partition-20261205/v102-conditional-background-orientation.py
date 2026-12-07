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
s=s.replace(needle,"    leaves_now = [pop for pop,child in zip(nodes,children) if child is None]\n    partition_now = np.full(n,-1,dtype=np.int64)\n    anchors=[];size_scores=[];spatial_scores=[]\n    donors=np.flatnonzero(normal & usable) if marked else None\n    for g,pop in enumerate(leaves_now):\n        partition_now[pop]=g\n        size_scores.append(float(pop.size))\n        outer=(peripheral[pop].sum()+1.)/(loc[pop].sum()+4.)\n        spatial_scores.append(np.log(pop.size/nw)+2.*(outer-.25))\n        other=donors if marked else np.setdiff1d(work,pop,assume_unique=True)\n        dd,ee,okk=contrast(pop,other)\n        common=okk.all(axis=0)\n        anchors.append(float(np.mean(np.abs(dd[:,common]))) if common.any() else np.inf)\n    def omit(g):\n        kept=partition_now.copy()\n        kept[kept==g]=-1\n        return kept\n    report_membership('proposed',omit(int(np.argmax(size_scores))))\n    report_membership('confirmed',omit(int(np.argmax(spatial_scores))))\n    return omit(int(np.argmin(anchors))),normal\n"+needle)
s+='\n\ndef report_membership(name,labels):pass\n'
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
import numpy as np
from bioalgo.artifact_storage import open_array_manifest
from bioalgo.subclone_partition import _align
old=read(d/'v102-deferred-tree-background-audit.json')
historical={(r['key'],r['mode']):r for r in old['rows']}
def run(item):
    key,mode,c=item
    prior=historical[key,mode]
    with tempfile.TemporaryDirectory(dir=R/'tmp',prefix='orientation-contrast-') as td:
        where=Path(td)/'case';row=ps.run_case(c,mode,source,where,settings['image'],cfg['candidate_execution_limits'],120)
        assert row['status']=='scored',row
        output=Path(read(where/'application.json')['job']['output_dir'])
        with np.load(where/'workspace/input.npz',allow_pickle=False) as obs,open_array_manifest(c['truth_manifest']) as (_,t):
            pure=_align(t['spot_ids'],t['pure_mask'],obs['spot_ids']).astype(bool)
            truth=_align(t['spot_ids'],t['clone_labels'],obs['spot_ids'])
        result={}
        for method,file,metrics in [('largest','trace-proposed.npz',row['membership_stages']['proposed']),('size_edge','trace-confirmed.npz',row['membership_stages']['confirmed']),('molecular','labels.npz',row)]:
            y,_=ps.read_output(output/file,len(pure));ids=set(np.unique(y[y>=0]));missing=[g for g in prior['groups'] if g['id'] not in ids]
            assert len(missing)==1
            for group in prior['groups']:
                if group['id'] in ids:
                    ix=(y==group['id'])&pure
                    assert int((ix&(truth==0)).sum())==group['normal'] and int((ix&(truth!=0)).sum())==group['tumour']
            result[method]=dict(removed_80pc_background=missing[0]['background_80pc'],matched=metrics['matched'],groups=metrics['groups'],truth=metrics['truth'])
    return dict(id=key,mode=mode,results=result)
cases=[r for r in cases if r[1] in ('supplied','inferred')]
with ThreadPoolExecutor(2) as pool:rows=list(pool.map(run,cases))
summary={}
for mode in ('supplied','inferred'):
    q=[r for r in rows if r['mode']==mode]
    summary[mode]={a:{k:sum(r['results'][a][k] for r in q) for k in ('removed_80pc_background','matched','groups','truth')} for a in ('largest','size_edge','molecular')}
out=d/'v102-conditional-background-orientation.json'
with out.open('x') as f:json.dump(dict(scope='Only an attribution on known positive tissues: exclude exactly one region from an intact model-generated provisional tree. All choices use observations only. This does not test tissue screening, zero-reference or multi-background cases and is not a candidate.',origin=head['source_sha256'],diagnostic_source=hashlib.sha256(source).hexdigest(),rows=rows,summary=summary),f,indent=2)
print(summary)
