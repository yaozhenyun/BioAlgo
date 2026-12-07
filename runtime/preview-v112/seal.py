from pathlib import Path
from hashlib import sha256
from collections import Counter
import json, yaml, xml.etree.ElementTree as ET
HERE=Path(__file__).resolve().parent
SERVER=HERE.parents[2]
PREV=HERE.parent/'cna-wgd-default-routing-v111'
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
    assert (HERE/'dual.yaml').read_bytes()==(PREV/'dual.yaml').read_bytes()
    assert all(bind(Path(b['path']))==b for b in (*cfg['workflow_sources'].values(),*cfg['transport_overrides'].values()))
    preparation=SERVER/'runtime/preparation-releases/partition-admission-feedback-v111'
    for p in (PREV/'studio').glob('*.py'):
        assert (HERE/'studio'/p.name).read_bytes()==p.read_bytes()
    assert (HERE/'tests/test_admission_feedback.py').read_bytes()==(preparation/'tests/test_admission_feedback.py').read_bytes()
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
    assert len(suite)==324
    witness=read(E/'development-witness.json')
    assert all(bind(Path(item['path']))==item for item in witness.values())
    pairs,decisions,expanded,replay=(read(witness[k]['path']) for k in ('pairs','decisions','expanded','replay'))
    assert pairs['source']==decisions['source']==expanded['arm_hashes']['original']
    assert expanded['unique_observations']==36
    arms=('original','relax_tissue','disable_exception')
    summary=expanded['summary']['all']
    for cond, key, expected in (('supplied','matched',[31,39,28]),('supplied','groups',[104,154,100]),
                               ('supplied','truth',[72]*3),('no_cna_supplied','called',[0]*3),
                               ('transcriptional_supplied','called',[6,6,0])):
        assert [summary[cond][a][key] for a in arms]==expected
    for mode, tissue, local in (('supplied',6,1),('inferred',5,3)):
        losses=Counter(c['reason'] for r in decisions['cases'] if r['condition']==mode for c in r['lost'])
        assert losses['whole_tissue_gate_failed']==tissue and sum(losses.values())==local+tissue
        assert pairs['summary'][mode]['states']['lost']==sum(losses.values())
    assert replay['same_partitions_and_normal_masks']==16
    assert replay['study_sha256']==bind(HERE/'workflow/partition_specialist.py')['sha256']
    assert replay['source']==replay['author_feedback']['source']
    changes=replay['author_feedback']['by_reference']['supplied']['paired_stage_changes']
    assert list(changes)==['linked_to_confirmed'] and changes['linked_to_confirmed']['lost']==1
    doc=read(PREV/'studio/engine-profile.json')
    doc['engine_sha256']=bind(HERE/'studio/engine.py')['sha256']
    doc['effective_workflow_sources']['modules']=cfg['workflow_sources']
    doc['validation_scope']='Per-clone admission losses, negative calls, expanded paired development interventions, and a normal-path replay of author feedback. Scientific qualification uses the existing benchmark.'
    doc['v112_validation']=dict(predecessor=old['profile'],passed=len(suite),engineering=bind(E/'final/results.xml'),development=bind(E/'development-witness.json'),qualification='not_claimed')
    files=[*HERE.glob('*.py'),*HERE.glob('*.sh'),HERE/'dual.yaml',*HERE.glob('studio/*.py'),HERE/'studio/runtime-paths.json',*HERE.glob('workflow/*.py'),*HERE.glob('tests/*.py'),E/'final/results.xml',E/'final/receipt.json',E/'development-witness.json']
    files+=[E/x for x in ['objective-scale-development.json','parent-membership-seed.py','parent-membership-seed.json','parent-development-output-index.json','parent-clone-discovery.json','partition-background-development.json','strong-parent.json','model-generated-parent.py']]
    for p in files:doc['source_bindings'][str(p.relative_to(SERVER))]=bind(p)['sha256']
    profile=HERE/'studio/engine-profile.json'
    assert len(json.dumps(doc,indent=2).encode())<2*1024**2
    publish(profile,doc)
    publish(E/'release-ready.json',dict(status='ready',profile=bind(profile),focused=bind(E/'final/results.xml'),passed=len(suite),qualification='not_claimed'))
if __name__=='__main__':main()
