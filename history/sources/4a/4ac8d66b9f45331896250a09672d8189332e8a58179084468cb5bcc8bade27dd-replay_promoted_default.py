from pathlib import Path
import json,runpy,hashlib
RELEASE=Path(__file__).resolve().parents[1]
job=runpy.run_path(str(RELEASE/'tests/replay_archived_full_cli.py'))
ROOT,ST,OUT,read,save,sha=(job[k] for k in ('ROOT','ST','OUT','read','save','sha'))
paths=read(RELEASE/'studio/runtime-paths.json')
for name,key in [('transport','transport_overrides'),('workflow','workflow_sources')]:
    runpy.run_path(str(RELEASE/'studio'/(name+'_bootstrap.py')))['install'](ROOT/'cna_wgd_agent',paths[key])
from bioalgo import partition_pilot
module=read(OUT/'plan.json')['module']
ordinary=read(OUT/'ordinary/summary.json')
alternative=read(OUT/'control/summary.json')
assert partition_pilot.faithful_control(alternative,module) and partition_pilot.should_promote_control(ordinary,alternative)
dest=OUT/'promoted';dest.mkdir(exist_ok=False)
code=dest/'candidate.py'
code.write_text(job['replace_once']((OUT/'candidate.py').read_text(),"cli.add_argument('--partition-alternative',action='store_true')","cli.add_argument('--partition-alternative',action='store_false',default=True)"))
head=next(r for f in ST.glob('round-001-partition-module-*-source/complete.json') if (r:=read(f)['result'])['source_sha256']==module)
scored=next(r for f in ST.glob('round-001-partition-module-*-scores/complete.json') if (r:=read(f)['result']).get('source_sha256')==module and r.get('measurement_root'))
wgd=read(ST/'wgd-development-panel/complete.json')['result']
hist=read(ST/'round-001-development/complete.json')['result']
cna=dict(split=hist['split'],cases=hist['rows'])
app=read(OUT/'control/positive-0/application.json')
c={k:app[k] for k in ('io_contract','output_resolution','observation_conversion','genes_per_bin')}
c.update(id='registered-replay-promoted',origin='build_time_reference',code_artifact=str(code),code_sha256=sha(code),arguments=[])
summary=partition_pilot.measure(wgd,cna,c,dest,app['image'],app['execution_limits'],300,None,partition_module=dict(head=head,score=scored,measurement_root=scored['measurement_root']))
save(dest/'summary.json',summary)
assert partition_pilot.faithful_control(summary,module)
for case,digest in read(OUT/'plan.json')['observations'].items():
    r=read(dest/case/'application.json')
    assert r['candidate_arguments']==[] and r['status']=='completed' and r['observation_manifest_sha256']==digest
save(dest/'verified.json',dict(candidate=sha(code),mode='ordinary CLI',source=module,comparison=summary['module_comparison'],negatives=[summary[k] for k in ('null','transcriptional')]))
