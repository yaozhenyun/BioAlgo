"""WSL entry point for the empirical simulator, with immutable run directories."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))

def main():
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest='command',required=True)
    fit=sub.add_parser('fit')
    fit.add_argument('--counts',type=Path,required=True)
    fit.add_argument('--annotation',type=Path,required=True)
    fit.add_argument('--output',type=Path,required=True)
    fit.add_argument('--source-url',required=True)
    gen=sub.add_parser('generate')
    gen.add_argument('--profile',type=Path,required=True)
    gen.add_argument('--output',type=Path,required=True)
    gen.add_argument('--seed',type=int,default=20260925)
    gen.add_argument('--scenario',default='mixed')
    gen.add_argument('--family',choices=['empirical_nb','empirical_resample'],default='empirical_nb')
    gen.add_argument('--spots',type=int,default=400)
    gen.add_argument('--sections',type=int,default=2)
    gen.add_argument('--split',default='development')
    gen.add_argument('--reference-free',action='store_true')
    gen.add_argument('--morphology',choices=['unrelated','informative','misregistered'],default='unrelated')
    a=p.parse_args()
    if a.command=='fit':
        from bioalgo.simulation_reference import fit_reference
        result=fit_reference(a.counts,a.annotation,a.output,source_url=a.source_url)
    else:
        from bioalgo.simulation_human import generate_human_world
        result=generate_human_world(a.output,a.profile,seed=a.seed,scenario=a.scenario,family=a.family,
                 n_spots=a.spots,n_sections=a.sections,split=a.split,supplied_reference=not a.reference_free,
                 morphology=a.morphology)
    print(json.dumps(result,ensure_ascii=False))

if __name__=='__main__': main()
