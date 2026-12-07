"""Linked diagnostic comparisons with a persistent, explicitly approved request budget."""
import fcntl
import argparse
import json
import os
from pathlib import Path
import sys

from diagnose_model_request import ROOT, PARENT, context, digest, validate_plan
from bioalgo.live import planner_prompt
from bioalgo.orchestrator import code_digest
from bioalgo.provider import Provider, ProviderError, exception_chain
from bioalgo.util import stable_hash
from bioalgo.workers import DeepAgentsWorker


def continue_once(output, additional_budget=0, use_remaining_budget=False, reasoning_low=False, reasoning_validation=False):
    if additional_budget not in (0, 4):
        raise ValueError('Only an explicit additional four-request approval is supported')
    folder, config, evidence, stages, _ = context()
    ledger = output / 'model_requests.jsonl'
    # Reject damaged ledgers instead of invoking the provider's recovery rewrite.
    original_ledger = ledger.read_bytes()
    rows = [json.loads(line) for line in original_ledger.decode('utf-8').splitlines() if line.strip()]
    used = sum(row['event'] == 'request_start' for row in rows)
    limit = 4 + additional_budget
    if reasoning_low or reasoning_validation:
        if additional_budget or use_remaining_budget or used != (9 if reasoning_validation else 8):
            print('Reasoning comparison requires exactly eight historical requests; no budget reset.')
            return 2
        # User explicitly authorized further model calls during direct WSL debugging.
        # Bound this investigation to four additional calls, never an unlimited budget.
        limit = 12
        if reasoning_validation:
            authorization = json.loads((output / 'reasoning-low/link.json').read_text())
            if authorization.get('cumulative_request_limit') != 12 or not authorization.get('direct_debug_authorization'):
                raise ValueError('Prior direct-debug authorization is required')
    if use_remaining_budget:
        approval_path = output / 'generation-timeout-300/link.json'
        if additional_budget or not approval_path.is_file():
            print('No request attempted: prior additional-budget approval is required.')
            return 2
        approval = json.loads(approval_path.read_text())
        if (approval.get('explicit_additional_budget') != 4 or approval.get('cumulative_request_limit') != 8
                or approval.get('parent_run') != PARENT or used != 7):
            print('No request attempted: expected seven consumed requests and prior approval for eight.')
            return 2
        limit = 8
    if additional_budget and used != 4:
        print('Additional approval requires exactly four prior diagnostic requests; refusing budget reset.')
        return 2
    if used >= limit:
        print('No request attempted: the shared four-request diagnostic budget is exhausted.')
        return 2
    previous = json.loads((output / 'result.json').read_text())
    link = json.loads((output / 'link.json').read_text())
    if previous.get('diagnostic', {}).get('http_status') != 504 or link['parent_run'] != PARENT:
        raise ValueError('Expected original linked HTTP 504 diagnostic')
    provider = Provider(ledger, request_limit=limit, max_retries=0,
                        timeout=min(120, config['budgets']['wall_seconds']), streaming=True, generation_timeout=300,
                        reasoning_effort='low' if reasoning_low or reasoning_validation else None,
                        max_output_tokens=4096 if reasoning_low or reasoning_validation else None)
    capability = next(s for s in stages if s['id'] == 'capability')
    if capability['fingerprint'] != stable_hash({'model': provider.model, 'endpoint': provider.base_url}):
        print('No request attempted: model/endpoint differs from the original probe.')
        return 2
    before = link['parent_file_hashes']
    if not all((folder / name).is_file() and digest(folder / name) == value for name, value in before.items()):
        raise ValueError('Parent artifacts changed; refusing reproduction')
    attempt = output / ('reasoning-validation' if reasoning_validation else 'reasoning-low' if reasoning_low else 'plan-submission' if use_remaining_budget else
                        'generation-timeout-300' if additional_budget else 'streaming-comparison')
    if attempt.exists():
        print('Streaming comparison already exists; refusing an automatic repeat or budget reset.')
        return 2
    preserved = {path.relative_to(output).as_posix(): digest(path) for path in output.rglob('*')
                 if path.is_file() and path != ledger and path.name != 'continuation.lock'}
    attempt.mkdir()
    details = {'parent_run': PARENT, 'parent_diagnostic': output.name, 'code_digest': code_digest(),
               'changed_request_field': {'stream': True, 'reasoning_effort': provider.reasoning_effort,
                                         'max_output_tokens': provider.max_output_tokens}, 'shared_ledger': str(ledger),
               'requests_before': used, 'requests_remaining_at_start': limit - used,
               'explicit_additional_budget': additional_budget, 'cumulative_request_limit': limit,
               'direct_debug_authorization': 'User authorized additional calls and direct WSL operation' if reasoning_low or reasoning_validation else None,
               'uses_previously_approved_remaining_request': use_remaining_budget,
               'planner_protocol': 'validated submit_plan tool; one model response; no filesystem exploration',
               'generation_timeout_seconds': 300,
               'transport': provider.request_metadata({'input': ''}), 'automatic_retries': 0}
    (attempt / 'link.json').write_text(json.dumps(details, indent=2))
    flags = config.get('harness', {})
    worker = DeepAgentsWorker(provider, 'native', evidence_context=flags.get('evidence_context', True),
                              artifact_completion=flags.get('artifact_completion', True))
    result = {'representative_role_succeeded': False, 'parent_run': PARENT}
    try:
        answer = worker.run('planner', planner_prompt(), attempt / 'workers', evidence=evidence, required_artifacts=['plan.json'])
        validate_plan(Path(answer.workspace) / 'plan.json')
        result.update(status='completed', representative_role_succeeded=True, plan=str(Path(answer.workspace) / 'plan.json'))
    except Exception as exc:
        result.update(status='blocked', category=exc.category if isinstance(exc, ProviderError) else 'application',
                      exception_classes=[type(e).__name__ for e in exception_chain(exc)],
                      diagnostic=getattr(exc, 'diagnostic', None))
    finally:
        result['provider'] = provider.summary()
        result['new_requests'] = provider.request_count - used
        result['original_ledger_prefix_preserved'] = ledger.read_bytes().startswith(original_ledger)
        result['prior_diagnostic_files_unchanged'] = all(digest(output / name) == value for name, value in preserved.items())
        result['parent_files_unchanged'] = all(digest(folder / name) == value for name, value in before.items())
        (attempt / 'result.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    preserved_all = all(result[key] for key in ('original_ledger_prefix_preserved', 'prior_diagnostic_files_unchanged', 'parent_files_unchanged'))
    return 0 if result['representative_role_succeeded'] and preserved_all else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--additional-request-budget', type=int, choices=[4], default=0,
                        help='Explicit approval for four ADDITIONAL requests; cumulative limit eight, no resets')
    group.add_argument('--use-remaining-budget', action='store_true',
                       help='Use the last of eight previously approved requests; does not increase the limit')
    group.add_argument('--reasoning-low', action='store_true',
                       help='Authorized direct-debug comparison: low reasoning, 4096 output tokens, cumulative limit twelve')
    group.add_argument('--reasoning-validation', action='store_true',
                       help='Inspect contract rejection within the existing twelve-request limit')
    args = parser.parse_args()
    if not os.environ.get('LLM_API_KEY'):
        print('No request attempted: use the existing key-bearing WSL terminal. No key files are read.')
        return 2
    output = ROOT / 'runs' / ('diagnostic-' + PARENT)
    if not output.is_dir():
        print('Existing diagnostic directory is required; no new budget will be created.')
        return 2
    with (output / 'continuation.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print('Another diagnostic continuation holds the budget lock.')
            return 2
        return continue_once(output, args.additional_request_budget, args.use_remaining_budget, args.reasoning_low, args.reasoning_validation)


if __name__ == '__main__':
    sys.exit(main())
