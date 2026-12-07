"""Start a bounded invocation through the same controller as BioAlgo Studio."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import uuid

RUNTIME = Path('/opt/bioalgo/runtime')

def control(request):
    process = subprocess.run(['bash', str(RUNTIME/'python.sh'), '-I', '-B', str(RUNTIME/'studio-control.py')],
                             input=json.dumps(request), capture_output=True, text=True, check=True)
    reply = json.loads(process.stdout)
    if not reply.get('ok'):
        raise SystemExit(reply.get('error', 'Studio controller failed'))
    return reply['result']

def main():
    parser = argparse.ArgumentParser(prog='bioalgo studio-start')
    parser.add_argument('--primary-model', help='Model for ideas, research, planning and review (role-specific reasoning)')
    parser.add_argument('--secondary-model', help='Model for implementation and routine calls (role-specific reasoning)')
    parser.add_argument('--api-profile', choices=['openai-relay','openai','tsinghua'])
    parser.add_argument('--route', choices=['dual','parent','denovo'], default='dual')
    parser.add_argument('--max-rounds', type=int, choices=range(1,6), default=5)
    parser.add_argument('--label', default='')
    args = parser.parse_args()
    options = dict(route=args.route, max_rounds=args.max_rounds, label=args.label)
    if any(value is not None for value in (args.primary_model,args.secondary_model,args.api_profile)):
        catalog = control({'action':'model_catalog'})
        defaults = catalog['default']
        options.update(api_profile=args.api_profile or defaults['api_profile'],
                       model=defaults['model'] if args.primary_model is None else args.primary_model,
                       secondary_model=defaults['secondary_model'] if args.secondary_model is None else args.secondary_model)
    result = control({'action':'start','request_id':str(uuid.uuid4()),'options':options})
    print(json.dumps(result,ensure_ascii=False,indent=2))
    return 0 if result.get('status')=='succeeded' else 1

if __name__=='__main__':
    sys.exit(main())
