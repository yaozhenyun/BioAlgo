"""Prelaunch full baseline preparation; no model requests or candidate selection."""
import argparse
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from bioalgo.copykat_panel import prepare_panel

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--profile',type=Path,default=ROOT/'data/simulation_reference_kidney/profile-v2')
    p.add_argument('--seeds',type=int,nargs='+',required=True)
    p.add_argument('--split',choices=['development','evaluation'],required=True)
    a=p.parse_args()
    result=prepare_panel(ROOT,a.profile,a.output,seeds=a.seeds,split=a.split)
    print('Completed fixed CopyKAT panel:',len(result['cases']),flush=True)
