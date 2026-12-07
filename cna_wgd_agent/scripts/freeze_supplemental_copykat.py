"""Freeze completed official HRA000437 baseline evidence; no model execution."""
import argparse
import json
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from bioalgo.supplemental_copykat import freeze_supplemental_baseline
from bioalgo.util import read_json,write_json
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--run-root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--wait',action='store_true')
    parser.add_argument('--source-approval',type=Path)
    args=parser.parse_args()
    try:
        if args.wait:
            started=time.monotonic();previous=None
            while True:
                status_path=args.run_root/'execution.json'
                state=read_json(status_path) if status_path.exists() else {'status':'waiting','results':[]}
                signature=(state['status'],len(state.get('results',[])))
                if signature!=previous:print(json.dumps({'queue_status':signature[0],'finished_regions':signature[1]}),flush=True);previous=signature
                if state['status']=='completed':break
                if state['status']=='partial':raise RuntimeError('At least one official job failed; no baseline was frozen')
                if time.monotonic()-started>24*3600:raise TimeoutError('Official baseline queue observation exceeded 24 hours')
                time.sleep(30)
        manifest=freeze_supplemental_baseline(ROOT,args.run_root,args.output,source_approval=args.source_approval)
        write_json(args.run_root/'freeze-status.json',{'status':'frozen','manifest':manifest})
        print(manifest,flush=True)
    except Exception as exc:
        write_json(args.run_root/'freeze-status.json',{'status':'failed','error_type':type(exc).__name__,'error':str(exc)})
        raise
