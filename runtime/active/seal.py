from pathlib import Path
from hashlib import sha256
from collections import Counter
import json, yaml, xml.etree.ElementTree as ET
HERE=Path(__file__).resolve().parent
SERVER=HERE.parents[2]
PREV=HERE.parent/'cna-wgd-executable-control-v110'
E=HERE/'evidence'
def read(p):return json.loads(Path(p).read_bytes())
def bind(p):return dict(path=str(p),sha256=sha256(p.read_bytes()).hexdigest())
def publish(p,data):
    body=(json.dumps(data,indent=2)+'\n').encode()
    if p.exists():assert p.read_bytes()==body
    else:
        with p.open('xb') as f:f.write(body)
def main():
    old=read(PREV/'evidence/release-ready.json');assert bind(PREV/'studio/engine-profile.json')==old['profile']
    cfg=read(HERE/'studio/runtime-paths.json');base=read(PREV/'studio/runtime-paths.json')
    assert cfg==dict(base,state_root=str(HERE/'state'),base_config=str(HERE/'dual.yaml'),
                    workflow_sources={**base['workflow_sources'],**{'bioalgo.'+p.stem:bind(p) for p in (HERE/'workflow').glob('*.py')}})
    previous_configuration=yaml.safe_load((PREV/'dual.yaml').read_bytes())
    configuration=yaml.safe_load((HERE/'dual.yaml').read_bytes())
    parent_catalog=configuration.pop('parent_literature_catalog')
    assert configuration==previous_configuration and bind(Path(parent_catalog['path']))==parent_catalog
    import sys
    sys.path.insert(0,str(SERVER/'cna_wgd_agent/src'))
    from bioalgo.literature_catalog import load_literature_catalog
    parent_context,_=load_literature_catalog(parent_catalog['path'])
    assert parent_context['identity_verified'] and parent_context['catalog_manifest_sha256']==parent_catalog['sha256']
    assert all(bind(Path(b['path']))==b for b in (*cfg['workflow_sources'].values(),*cfg['transport_overrides'].values()))
    preparation=SERVER/'runtime/preparation-releases/route-catalog-preflight-v110'
    for p in (PREV/'studio').glob('*.py'):
        expected=preparation/'mixed-lane-recovery/engine.py' if p.name=='engine.py' else p
        assert (HERE/'studio'/p.name).read_bytes()==expected.read_bytes()
    for p in (HERE/'workflow').glob('*.py'):
        assert p.read_bytes()==(preparation/'workflow'/p.name).read_bytes()
    for name in ('model-generated-parent.py','parent-membership-seed.py'):
        assert (E/name).read_bytes()==(PREV/'evidence'/name).read_bytes()
    seed=read(E/'parent-membership-seed.json');previous_seed=read(PREV/'evidence/parent-membership-seed.json')
    assert seed['source']==previous_seed['source']==bind(E/'parent-membership-seed.py')['sha256']
    assert seed['results']==previous_seed['results']
    assert seed['development_output_index_sha256']==bind(E/'parent-development-output-index.json')['sha256']
    assert all(bind(Path(b['path']))==b for b in seed['development_receipts'].values())
    rr=read(E/'final/receipt.json');assert rr['exit_code']==0 and rr['workflow_sources']['modules']==cfg['workflow_sources']
    suite=list(ET.parse(E/'final/results.xml').iter('testcase'))
    assert all(not any(n.find(t) is not None for t in ('failure','error','skipped')) for n in suite)
    prev=Counter(n.get('name') for n in ET.parse(old['focused']['path']).iter('testcase'))
    assert not prev-Counter(n.get('name') for n in suite)
    witness=read(E/'scientific-routing-pair.json')
    for key in ('ordinary','registered','selected'):assert bind(Path(witness[key]['path']))==witness[key]
    defaults=read(witness['ordinary']['path'])['result'];control=read(witness['registered']['path'])
    assert defaults['candidate_sha256']==control['candidate_sha256']
    assert defaults['arguments']==[] and control['arguments']==['--partition-control']
    assert [defaults[m]['matched'] for m in ('supplied','inferred')]==[0,0]
    assert [control[m]['matched'] for m in ('supplied','inferred')]==[6,9]
    assert control['transcriptional']['called']==2 and defaults['transcriptional']['called']==0
    assert all(row['identical_partitions']==row['planned']==4 and row['reference_masks_changed']==0
               for row in control['module_comparison']['by_reference'].values())
    doc=read(PREV/'studio/engine-profile.json')
    doc['engine_sha256']=bind(HERE/'studio/engine.py')['sha256']
    doc['effective_workflow_sources']['modules']=cfg['workflow_sources']
    doc['validation_scope']='Paired development checks of regular and registered CLI routes, frozen parent literature and attested preflight failures. Scientific qualification uses the existing benchmark.'
    doc['v111_validation']=dict(predecessor=old['profile'],passed=len(suite),engineering=bind(E/'final/results.xml'),stage_replay=bind(E/'scientific-routing-pair.json'),qualification='not_claimed')
    files=[*HERE.glob('*.py'),*HERE.glob('*.sh'),HERE/'dual.yaml',*HERE.glob('studio/*.py'),HERE/'studio/runtime-paths.json',*HERE.glob('workflow/*.py'),*HERE.glob('tests/*.py'),E/'final/results.xml',E/'final/receipt.json',E/'scientific-routing-pair.json']
    files+=[E/x for x in ['objective-scale-development.json','parent-membership-seed.py','parent-membership-seed.json','parent-development-output-index.json','parent-clone-discovery.json','partition-background-development.json','strong-parent.json','model-generated-parent.py']]
    files += [E/name for name in ('registered-cli-routing-verification.json','catalog-preflight-verification.json',
                                      'failed-peer-verification.json','resume-protocol-replay.json')]
    for p in files:doc['source_bindings'][str(p.relative_to(SERVER))]=bind(p)['sha256']
    profile=HERE/'studio/engine-profile.json'
    assert len(json.dumps(doc,indent=2).encode())<2*1024**2
    publish(profile,doc)
    publish(E/'release-ready.json',dict(status='ready',profile=bind(profile),focused=bind(E/'final/results.xml'),passed=len(suite),qualification='not_claimed'))
if __name__=='__main__':main()
