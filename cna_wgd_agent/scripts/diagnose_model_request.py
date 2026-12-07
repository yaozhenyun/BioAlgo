"""One linked Planner reproduction; no probe, candidates, database writes or retries."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import sys

from bioalgo.planning import validate_plan_document
from bioalgo.live import planner_prompt
from bioalgo.orchestrator import code_digest
from bioalgo.provider import Provider, ProviderError, exception_chain
from bioalgo.workers import DeepAgentsWorker
from bioalgo.util import stable_hash

ROOT = Path(__file__).resolve().parents[1]
PARENT = 'live-wsl-20260922-090019'


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def context():
    folder = ROOT / 'runs' / PARENT
    with sqlite3.connect((ROOT / 'runs/state.sqlite').as_uri() + '?mode=ro', uri=True) as db:
        db.row_factory = sqlite3.Row
        stages = [dict(row) for row in db.execute('SELECT * FROM stages WHERE run_id=? ORDER BY started_at', (PARENT,))]
        events = [dict(row) for row in db.execute('SELECT seq,kind,payload FROM events WHERE run_id=? ORDER BY seq', (PARENT,))]
    by_id = {row['id']: row for row in stages}
    assert by_id['capability']['status'] == 'completed' and by_id['plan']['status'] == 'failed'
    assert json.loads(by_id['capability']['result'])['backend'] == 'native'
    config = json.loads((folder / 'configuration.json').read_text())['config']
    # Safely compare only the four literal prompt assignments; never execute a snapshot.
    tree = ast.parse((folder / 'code_snapshot/bioalgo/live.py').read_text())
    plan = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == 'plan_stage')
    pieces = [ast.literal_eval(n.value) for n in plan.body if
              (isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'prompt' for t in n.targets)) or
              (isinstance(n, ast.AugAssign) and isinstance(n.target, ast.Name) and n.target.id == 'prompt')]
    assert planner_prompt() == ''.join(pieces)
    return folder, config, json.loads(by_id['evidence']['result']), stages, events


def validate_plan(path):
    return validate_plan_document(json.loads(path.read_text()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inspect-only', action='store_true')
    args = parser.parse_args()
    folder, config, evidence, stages, events = context()
    inspection_provider = Provider(request_limit=0, timeout=min(120, config['budgets']['wall_seconds']), max_retries=0)
    capability = next(s for s in stages if s['id'] == 'capability')
    endpoint_matches = capability['fingerprint'] == stable_hash({'model': inspection_provider.model, 'endpoint': inspection_provider.base_url})
    if args.inspect_only:
        result = {'parent_run': PARENT, 'linux_key_present': bool(os.environ.get('LLM_API_KEY')),
                  'stages': [{k: r[k] for k in ('id', 'status', 'attempts')} for r in stages],
                  'events': [{'seq': r['seq'], 'kind': r['kind']} for r in events],
                  'original_planner_prompt_verified': True, 'model_endpoint_match_frozen_probe': endpoint_matches,
                  'current_transport': inspection_provider.request_metadata({'input': ''})}
        output = ROOT / 'runs/model-request-fix-20260922'
        output.mkdir(exist_ok=True)
        (output / 'inspection.json').write_text(json.dumps(result, indent=2))
        print(json.dumps(result, indent=2))
        return 0
    if not os.environ.get('LLM_API_KEY'):
        print('No request attempted: run this script in the existing key-bearing WSL terminal.')
        return 2
    if not endpoint_matches:
        print('No request attempted: current model/endpoint differs from the frozen successful probe.')
        return 2
    # Fixed ID and exclusive creation prevent resetting/repeating the four-request budget.
    output = ROOT / 'runs' / ('diagnostic-' + PARENT)
    if output.exists():
        print('Diagnostic directory already exists; refusing a second diagnostic budget.')
        return 2
    before = {p.relative_to(folder).as_posix(): digest(p) for p in folder.rglob('*') if p.is_file()}
    output.mkdir()
    provider = Provider(output / 'model_requests.jsonl', request_limit=4,
                        timeout=min(120, config['budgets']['wall_seconds']), max_retries=0)
    link = {'parent_run': PARENT, 'task': 'planning', 'stage': 'plan', 'role': 'planner',
            'code_digest': code_digest(), 'parent_file_hashes': before,
            'evidence_sha256': digest(folder / 'evidence/snapshot.json'),
            'request_limit': 4, 'automatic_retries': 0, 'probe_requests': 0}
    (output / 'link.json').write_text(json.dumps(link, indent=2))
    flags = config.get('harness', {})
    worker = DeepAgentsWorker(provider, 'native', evidence_context=flags.get('evidence_context', True),
                              artifact_completion=flags.get('artifact_completion', True))
    result = {'parent_run': PARENT, 'representative_role_succeeded': False}
    try:
        answer = worker.run('planner', planner_prompt(), output / 'workers', evidence=evidence, required_artifacts=['plan.json'])
        validate_plan(Path(answer.workspace) / 'plan.json')
        result.update(status='completed', representative_role_succeeded=True, plan=str(Path(answer.workspace) / 'plan.json'))
    except Exception as exc:
        # Class/location metadata only; original exception chain remains in memory.
        result.update(status='blocked', category=exc.category if isinstance(exc, ProviderError) else 'application',
                      exception_classes=[type(e).__name__ for e in exception_chain(exc)],
                      diagnostic=getattr(exc, 'diagnostic', None))
    finally:
        result['provider'] = provider.summary()
        result['parent_files_unchanged'] = all((folder / p).is_file() and digest(folder / p) == sha for p, sha in before.items())
        (output / 'result.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return 0 if result.get('representative_role_succeeded') and result['parent_files_unchanged'] else 2


if __name__ == '__main__':
    sys.exit(main())
