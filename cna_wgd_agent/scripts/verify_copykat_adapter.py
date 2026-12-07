"""Prelaunch integration check, not model-development or success evidence."""
from pathlib import Path
import sys
import json
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from bioalgo.copykat_native import score_simulation
from bioalgo.reference import run_reference
from bioalgo.util import write_json

if __name__=='__main__':
    output=ROOT/'runs/copykat-autonomy-preflight-20260925'
    world=ROOT/'runs/simulator-v2-20260925/cna'
    obs=world/'observations/manifest.json'
    prediction=run_reference(obs,output/'reference-check','rna')
    result=score_simulation(obs,world/'evaluator_only/manifest.json',prediction,output/'native-cna/manifest.json')
    write_json(output/'adapter-check.json',result)
    print(json.dumps(result))
