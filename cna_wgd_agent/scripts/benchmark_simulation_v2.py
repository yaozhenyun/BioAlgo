"""Evaluate NPZ/CSR candidates with existing Docker execution and v2 worlds.

This is a simulation research batch, not the legacy autonomous release gate.
CopyKAT native outputs have their own compatibility runner and are not mislabeled
as log2-relative-expression predictions by this adapter.
"""
import argparse
import json
from pathlib import Path
import sys

import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from bioalgo.autonomous_runtime import run_simulation_batch, compact_feedback
from bioalgo.real_execution import validate_candidates
from bioalgo.util import write_json


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--profile',type=Path,default=ROOT/'data/simulation_reference_kidney/profile-v2')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--candidate-manifest',type=Path,help='Optional single candidate descriptor with code SHA256')
    p.add_argument('--family',choices=['empirical_nb','empirical_resample'],default='empirical_nb')
    p.add_argument('--scenarios',nargs='+',default=['no_cna','cna','mixed','transcriptional'])
    p.add_argument('--seeds',nargs='+',type=int,default=[20260927,20260929])
    p.add_argument('--split',choices=['development','evaluation'],default='development')
    p.add_argument('--spots',type=int,default=400)
    a=p.parse_args()
    config=yaml.safe_load((ROOT/'configs/autonomous_qualified.yaml').read_text())
    candidates=[config['baseline']]
    if a.candidate_manifest: candidates.append(json.loads(a.candidate_manifest.read_text()))
    candidates=validate_candidates(ROOT,candidates)
    image=json.loads((ROOT/config['real_benchmark_protocol']).read_text())['image']
    a.output.mkdir(parents=True,exist_ok=False)
    result=run_simulation_batch(ROOT,candidates,a.output,seeds=a.seeds,scenarios=a.scenarios,split=a.split,
        image=image,timeout=300,execution_limits={'memory_limit':'6g','cpu_limit':2},spots=a.spots,
        simulation_profile=a.profile,simulation_family=a.family)
    write_json(a.output/'result.json',result)
    write_json(a.output/'feedback.json',compact_feedback(result))
    print(json.dumps({'status':'completed','result':str(a.output/'result.json'),
                      'failures':sum(bool(row['failure']) for row in result['rows'])}))


if __name__=='__main__': main()
