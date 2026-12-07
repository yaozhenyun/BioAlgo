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
    key,mode,c=item
    with tempfile.TemporaryDirectory(dir=R/'tmp',prefix='isolated-native-veto-') as td:
        row=ps.run_case(c,mode,source,Path(td)/'case',settings['image'],cfg['candidate_execution_limits'],120)
    assert row['status']=='scored',(key,row)
    assert 'proposed' in row['membership_stages'] and 'confirmed' in row['membership_stages'],key
    return dict(key=key,mode=mode,obs=row['input_sha256'],stages=row['membership_stages'],final={k:row[k] for k in ('matched','truth','groups')})
with ThreadPoolExecutor(2) as pool:rows=list(pool.map(run,cases))
summary=defaultdict(lambda:defaultdict(lambda:dict(scored=0,called=0,groups=0,matched=0,truth=0)))
for row in rows:
    for name,measure in {**row['stages'],'final':row['final']}.items():
        totals=summary[row['mode']][name]
        totals['scored']+=1;totals['called']+=int(measure['groups']>0)
        for k in ('groups','matched','truth'):totals[k]+=measure.get(k,0)
out=d/'v102-native-veto-development.json'
with out.open('x') as f:json.dump(dict(source=head['source_sha256'],intervention=hashlib.sha256(source).hexdigest(),scope='Diagnostic only. Proposed is the deferred model tree; confirmed here denotes retaining those leaves only if its native final makes a tissue call, with its own normal mask removed; final is unchanged downstream voting after deferral. Not an autonomous submitted policy.',rows=rows,summary=summary),f,indent=2)
print(json.dumps(summary))
