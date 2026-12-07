"""Verify a terminal campaign without invoking a model or modifying candidates."""
from pathlib import Path
import argparse,json,sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from bioalgo.copykat_release import verify_delivery

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--release',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True); args=parser.parse_args()
    result=verify_delivery(ROOT,args.release,args.output)
    print(json.dumps(result,ensure_ascii=False))
