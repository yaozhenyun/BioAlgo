"""Run real Docker semantic probes on the unchanged seed before formal launch."""
from pathlib import Path
import argparse,json,sys
import yaml
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from bioalgo.autonomous_release import check_stage_receipt
from bioalgo.autonomous_semantics import audit_semantics
from bioalgo.copykat_semantics import prepare_semantic_view
from bioalgo.copykat_ambiguity import audit_ambiguity
from bioalgo.real_execution import validate_candidates
from bioalgo.util import write_json

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--case-receipt',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True); args=parser.parse_args()
    if args.output.exists(): raise FileExistsError('Fresh preflight directory required')
    config=yaml.safe_load((ROOT/'configs/copykat_autonomous.yaml').read_text())
    source=check_stage_receipt(args.case_receipt)['result']['observation_manifest']
    candidate=validate_candidates(ROOT,[config['seed_candidate']])[0]
    obs=prepare_semantic_view(source,args.output/'view')
    semantics=audit_semantics(ROOT,candidate,obs,args.output/'semantics',image=config['candidate_image'],timeout=600)
    print(json.dumps({'semantics':semantics['status'],'checks':semantics['checks']}),flush=True)
    ambiguity=audit_ambiguity(ROOT,ROOT/config['profile'],candidate,args.output/'ambiguity',
        image=config['candidate_image'],limits={'memory_limit':'6g','cpu_limit':2},timeout=600)
    result={'semantics':semantics,'ambiguity':ambiguity,'model_requests':0,
            'scope':'Prelaunch framework execution against unchanged seed; not an improved algorithm'}
    write_json(args.output/'result.json',result)
    print(json.dumps({'semantics':semantics['status'],'ambiguity':ambiguity['status'],'output':str(args.output)}))
