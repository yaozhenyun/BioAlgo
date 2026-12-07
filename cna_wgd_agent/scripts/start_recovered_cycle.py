"""Start one linked corrected cycle without resetting the approved aggregate budget."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import yaml

from bioalgo.live import run_live
from bioalgo.orchestrator import code_digest

ROOT = Path(__file__).resolve().parents[1]
PARENT = 'live-wsl-20260922-151732'
CHILD = 'live-wsl-gateway-recovery-20260922-151732'


def prepare(optimized=False):
    parent_id = CHILD if optimized else PARENT
    child_id = 'live-wsl-optimized-evidence-20260922' if optimized else CHILD
    parent = ROOT / 'runs' / parent_id
    status = json.loads((parent / 'live_status.json').read_text())
    if status.get('status') != 'blocked' or status.get('category') not in ({'protocol'} if optimized else {'http_error'}):
        raise ValueError('Expected the historical blocked gateway run')
    ledger = (parent / 'model_requests.jsonl').read_bytes()
    rows = [json.loads(line) for line in ledger.splitlines() if line.strip()]
    used = sum(row['event'] == 'request_start' for row in rows)
    original = json.loads((parent / 'configuration.json').read_text())['config']
    config = yaml.safe_load((ROOT / 'configs/first_cycle.yaml').read_text())
    def scientific_settings(value):
        result = {k: v for k, v in value.items() if k != 'provider'}
        if optimized:
            result['budgets'] = {k: v for k, v in value['budgets'].items() if k != 'max_model_requests'}
        return result
    if scientific_settings(config) != scientific_settings(original):
        raise ValueError('Scientific configuration changed; this launcher only revises provider recovery')
    previous_limit = original['budgets']['max_model_requests']
    remaining = None if optimized else previous_limit - used
    if optimized and config['budgets']['max_model_requests'] is not None:
        raise ValueError('Optimized launch expects the explicitly authorized unlimited request setting')
    if remaining is not None and remaining <= 0:
        raise ValueError('Original aggregate model request budget exhausted')
    config['budgets']['max_model_requests'] = remaining
    return config, {'parent_run': parent_id, 'run_id': child_id, 'code_digest': code_digest(),
                    'parent_ledger_sha256': hashlib.sha256(ledger).hexdigest(),
                    'parent_requests_used': used, 'new_run_request_limit': remaining,
                    'aggregate_request_limit': None if optimized else previous_limit,
                    'unlimited_requests_authorized': optimized,
                    'reason': 'New code revision with bounded transient gateway recovery'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inspect-only', action='store_true')
    parser.add_argument('--optimized', action='store_true', help='New researcher/stream-recovery revision with user-authorized unlimited requests')
    args = parser.parse_args()
    config, link = prepare(args.optimized)
    if args.inspect_only:
        print(json.dumps({**link, 'key_present': bool(os.environ.get('LLM_API_KEY'))}, indent=2))
        return 0
    if not os.environ.get('LLM_API_KEY'):
        print('No request attempted: LLM_API_KEY must be inherited from the launching shell.')
        return 2
    folder = ROOT / 'runs' / link['run_id']
    try:
        folder.mkdir(exist_ok=False)
    except FileExistsError:
        print('Linked cycle already exists; refusing to reset its budget. Use explicit resume for eligible gateway failures.')
        return 2
    (folder / 'continuation_link.json').write_text(json.dumps(link, indent=2))
    result = run_live(ROOT, config, link['run_id'])
    print(json.dumps(result, indent=2))
    return 0 if result['status'] in {'completed', 'completed_with_failures'} else 2


if __name__ == '__main__':
    sys.exit(main())
