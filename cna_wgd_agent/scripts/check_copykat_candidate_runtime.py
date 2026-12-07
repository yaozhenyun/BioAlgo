"""Prelaunch Docker/provenance check using the unchanged historical seed."""
from pathlib import Path
import argparse
import json
import sys
import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from bioalgo.autonomous_release import bound_file,check_application,check_stage_receipt
from bioalgo.real_execution import validate_candidates,apply_candidate
from bioalgo.util import write_json

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--case-receipt',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists(): raise FileExistsError('Use a fresh runtime check directory')
    config=yaml.safe_load((ROOT/'configs/copykat_autonomous.yaml').read_text())
    case=check_stage_receipt(args.case_receipt)['result']
    candidate=validate_candidates(ROOT,[config['seed_candidate']])[0]
    limits={'memory_limit':'6g','cpu_limit':2}; timeout=config['candidate_timeout_seconds']
    inputs={'candidate':candidate,'image':config['candidate_image'],'execution_limits':limits,
            'timeout_seconds':timeout,'observation_manifest':bound_file(case['observation_manifest'])}
    app=apply_candidate(case['observation_manifest'],candidate,args.output/'application',
        image=inputs['image'],execution_limits=limits,timeout=timeout)
    raw=check_application(app,inputs)
    result={'status':'verified','inputs':inputs,'application':app,'verified_raw_output':str(raw),
            'scope':'Docker execution and output provenance only; no superiority or independent-development claim'}
    write_json(args.output/'result.json',result)
    print(json.dumps({'status':result['status'],'scope':result['scope'],'output':str(args.output)}))
