"""Explicit prelaunch transport/tool check; never a scientific campaign."""
from pathlib import Path
import argparse
import json
import os
import re
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from bioalgo.provider import Provider
from bioalgo.workers import DeepAgentsWorker
from bioalgo.util import write_json,redact

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    key=sys.stdin.read().strip()
    if not re.fullmatch(r'sk-[A-Za-z0-9_-]+',key): raise ValueError('Expected the authorized credential on stdin')
    os.environ['LLM_API_KEY']=key
    os.environ['LLM_BASE_URL']='https://lab.cs.tsinghua.edu.cn/ai-platform/sub2api/v1'
    del key
    args.output.mkdir(parents=True,exist_ok=False)
    provider=Provider(args.output/'model_requests.jsonl',request_limit=4,max_retries=0,timeout=120,
                      streaming=True,generation_timeout=120,reasoning_effort='low',max_output_tokens=2048)
    try:
        capability=provider.capability_check()
        if not capability.get('supported'): raise ValueError('Tool capability not supported')
        worker=DeepAgentsWorker(provider,capability['backend'],max_steps=8)
        result=worker.run('experiment_manager',
            'This is an API/tool preflight fixture, not scientific development. Read archive.json and submit '
            'one valid refine proposal for base. Describe a generic hypothesis and expected test; do not claim numerical results.',
            args.output/'worker',required_artifacts=['experiment.json'],
            initial_files={'archive.json':json.dumps([{'id':'base','correctness':'passed','summary':{'fixture':True}}])})
        outcome={'status':'passed','model':provider.model,'backend':capability['backend'],
                 'completion_basis':result.audit['completion_basis'],'provider':provider.summary(),
                 'scope':'Transport and structured manager submission only; no algorithm or scientific qualification'}
    except Exception as exc:
        outcome={'status':'failed','category':getattr(exc,'category',type(exc).__name__),'reason':redact(exc),
                 'provider':provider.summary()}
    write_json(args.output/'result.json',outcome)
    print(json.dumps(outcome,ensure_ascii=False))
    sys.exit(0 if outcome['status']=='passed' else 1)
