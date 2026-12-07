"""Prepare a reusable frozen P6/CopyKAT comparator before model development."""
from pathlib import Path
import sys
import argparse
import json
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from bioalgo.copykat_native import freeze_native
from bioalgo.copykat_real import freeze_real_domain

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--output',type=Path,required=True)
    a=p.parse_args(); a.output.mkdir(parents=True,exist_ok=False)
    run=ROOT/'runs/copykat-p6-20260925-a3'
    obs=ROOT/'data/st_cnabench/observations/P6_vis_rep1_full/manifest.json'
    baseline=freeze_native(run,obs,a.output/'native',gene_mapping=run/'input/gene_mapping.tsv')
    result=freeze_real_domain(ROOT,obs,baseline,ROOT/'data/st_cnabench/truth/P6_facets/P6_vis_rep1_full.truth.json',a.output/'domain')
    print(json.dumps({'status':'completed','domain':result}))
