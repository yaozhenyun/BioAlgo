"""Prelaunch scorer check using an existing prediction, without model requests."""
from pathlib import Path
import argparse
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from bioalgo.copykat_real import score_real

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--domain',type=Path,required=True)
    parser.add_argument('--application-receipt',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    from bioalgo.autonomous_release import check_stage_receipt
    app=check_stage_receipt(args.application_receipt)['result']
    if app['status']!='completed': raise ValueError('Completed saved application required')
    result=score_real(ROOT,args.domain,app['prediction'],args.output)
    print(json.dumps(result,ensure_ascii=False))
