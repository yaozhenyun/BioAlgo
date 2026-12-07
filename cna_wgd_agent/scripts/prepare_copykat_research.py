from pathlib import Path
import argparse
import json
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from bioalgo.copykat_research import prepare_research

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--method-cards',type=Path)
    args=parser.parse_args()
    print(json.dumps({'research_manifest':prepare_research(ROOT,args.output,args.method_cards)}))
