from pathlib import Path
import hashlib,json,runpy,sys,textwrap
from datetime import datetime,timezone
ROOT=Path('/opt/bioalgo')
RELEASE=Path(__file__).resolve().parents[1]
OUT=RELEASE/'evidence/paired-cli'
OLD=ROOT/'external_runs/cna_wgd_agent/studio-20261205T193624Z-b5948bde-denovo'
ST=OLD/'stages'
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,obj):p.write_text(json.dumps(obj,indent=2)+'\n')
def replace_once(s,old,new):
    if s.count(old)!=1: raise ValueError('Archive source no longer matches its replay adapter')
    return s.replace(old,new)

def build(archived, head):
    from bioalgo.candidate_submission import _include_selected_partition
    code=archived.read_text()
    code=replace_once(code,"REQUIRED = ('counts'","REQUIRED = ('spot_ids','counts'")
    code=replace_once(code,'    ref,q,support,supplied = reference(obs,genome,dd,train,mem,reference_arm=arm)', '''    if args.partition_alternative:
        if args.holdout_fold is not None:
            raise ValueError('This historical replay adapter is scoped to complete tissue inputs')
        labels,ref = partition(obs)
        q = np.ones(g,np.float64)
        support = np.zeros(g,np.int64)
    else:
        ref,q,support,supplied = reference(obs,genome,dd,train,mem,reference_arm=arm)''')
    start=code.index('    screen = mem.new(n,bool)',code.index('def run(obs,'))
    end=code.index('    dh = depth_view(',start)
    native=code[start:end]
    code=code[:start]+'''    if args.partition_alternative:
        rr = ordered(mem,mem.indices(n,lambda sl:ref[sl]),(section,morton))
        images = patch_features(obs,mem,train,args.image_mode)
        active, ids = np.unique(labels[labels>=0],return_inverse=True)
        labels = labels.copy()
        labels[labels>=0] = ids
        k = len(active)
        del gd,d
    else:
'''+textwrap.indent(native,'    ')+code[end:]
    marker='# bioalgo-include-partition '+head['source_sha256']
    # These optional callbacks collect stage diagnostics in the standalone runner.
    # Its returned memberships and reference are the authoritative output.
    snippet='def report_membership(stage, labels):\n    pass\n\ndef report_fitted_reference(mask):\n    pass\n\n'+marker+'\n\n'
    code=replace_once(code,'def run(obs, mem, args):',snippet+'def run(obs, mem, args):')
    selected=Path(head['source_path'])
    assert sha(selected)==head['source_sha256']
    data,h=_include_selected_partition(code.encode(),selected.read_text())
    assert h==head['source_sha256'] and selected.read_bytes().rstrip() in data
    path=OUT/'candidate.py';path.write_bytes(data);return path

def main():
    OUT.mkdir(exist_ok=False)
    paths=read(RELEASE/'studio/runtime-paths.json')
    for n,k in [('transport','transport_overrides'),('workflow','workflow_sources')]:
        runpy.run_path(str(RELEASE/'studio'/(n+'_bootstrap.py')))['install'](ROOT/'cna_wgd_agent',paths[k])
    from bioalgo import partition_pilot
    archive=read(OLD/'archive/round-001.json')['code']
    base=Path(archive['path']);assert sha(base)==archive['sha256']
    trial=read(ST/'round-001-partition-pilot-revision-2/complete.json')['result']
    key=trial['module_comparison']['module']
    modules=[read(p)['result'] for p in ST.glob('round-001-partition-module-*-source/complete.json')]
    head=next(m for m in modules if m['source_sha256']==key)
    scores=[read(p)['result'] for p in ST.glob('round-001-partition-module-*-scores/complete.json')]
    scored=next(s for s in scores if s.get('source_sha256')==key and s.get('measurement_root'))
    chosen=dict(head=head,score=scored,measurement_root=scored['measurement_root'])
    code=build(base,head)
    old=ST/'round-001-partition-pilot-revision-2/attempt-000'
    app=read(old/'positive-0/application.json')
    c={k:app[k] for k in ('io_contract','output_resolution','genes_per_bin','observation_conversion')}
    c.update(id='registered-control-replay',origin='build_time_reference',code_artifact=str(code),code_sha256=sha(code))
    wgd=read(ST/'wgd-development-panel/complete.json')['result']
    historical=read(ST/'round-001-development/complete.json')['result']
    cna=dict(split=historical['split'],cases=historical['rows'])
    pos,neg=partition_pilot.examples(wgd,cna)
    bindings={}
    for kind,cases in [('positive',pos),('negative',neg)]:
        for i,case in enumerate(cases):
            name=f'{kind}-{i}'
            ref=read(old/name/'application.json')
            assert sha(Path(case['observation_manifest']))==ref['observation_manifest_sha256']
            bindings[name]=ref['observation_manifest_sha256']
    save(OUT/'plan.json',dict(module=key,archive=archive['sha256'],adapted=sha(code),source_files=paths['workflow_sources'],
         observations=bindings,scope='Engineering replay of two archived model-authored components; default unchanged grouping, opt-in registered module feeding original CNA and WGD; no search or qualification'))
    results={}
    for arm,args in [('control',['--partition-alternative']),('ordinary',[])]:
        folder=OUT/arm;folder.mkdir()
        result=partition_pilot.measure(wgd,cna,dict(c,arguments=args),folder,app['image'],app['execution_limits'],300,None,partition_module=chosen)
        for name,h in bindings.items():
            job=read(folder/name/'application.json')
            assert job['observation_manifest_sha256']==h and job['candidate_sha256']==sha(code)
        save(folder/'summary.json',result)
        results[arm]=dict(exact=partition_pilot.faithful_control(result,key),score={m:result[m] for m in ('supplied','inferred','null','transcriptional')},membership=result['module_comparison'],errors=result['candidate_exceptions'])
    save(OUT/'verified.json',dict(results=results,verified_at=datetime.now(timezone.utc).isoformat()))
    if not results['control']['exact']:raise RuntimeError('Paired replay failed; inspect recorded runtime evidence')
if __name__=='__main__':main()
