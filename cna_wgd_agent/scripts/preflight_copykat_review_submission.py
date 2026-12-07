"""Replay terminal review inputs with current harness; never benchmark candidates."""
from dataclasses import asdict
import argparse
import json
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from bioalgo.autonomous import provider_for, verify_worker_artifact
from bioalgo.autonomy_seal import verify_events
from bioalgo.campaign_limits import campaign_limits
from bioalgo.copykat_campaign import campaign_candidate_contract, implementation_review_prompt, validate_review_artifact
from bioalgo.copykat_protocol import frozen_policy
from bioalgo.util import read_json, write_json, sha256, stable_hash, redact
from bioalgo.workers import DeepAgentsWorker


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign', required=True)
    parser.add_argument('--stage', default='round-001-review-submission-0')
    parser.add_argument('--output', required=True)
    parser.add_argument('--credential-stdin', action='store_true')
    args = parser.parse_args()
    campaign, output = (ROOT / args.campaign).resolve(), (ROOT / args.output).resolve()
    if campaign.parent != ROOT / 'runs' or output.parent != ROOT / 'runs' or output.exists():
        raise ValueError('Use an existing campaign and fresh direct child of runs')
    if not re.fullmatch(r'round-[0-9]+-review(?:-after-repair-[0-9]+)?-submission-[0-9]+', args.stage):
        raise ValueError('Expected implementation review stage')
    events = verify_events(campaign)
    if (read_json(campaign / 'status.json')['status'] not in {'blocked', 'not_qualified'}
            or events[-1]['event'] not in {'terminal_failure', 'terminal_not_qualified'}):
        raise ValueError('Read only terminated unsuccessful campaigns')
    workers = list((campaign / 'stages' / args.stage / 'attempt-000/workers').glob('session_*'))
    if len(workers) != 1:
        raise ValueError('Expected exactly one archived reviewer workspace')
    names = ('candidate.py', 'design.md', 'candidate_identity.json', 'parent.py', 'changes.diff',
             'diagnostic_source_index.json', 'decision_facts.json', 'proposal_review_notes.json',
             'experiment-evidence.json', 'experiment.json')
    files = [workers[0] / name for name in names]
    initial = {path.name: path.read_text(encoding='utf-8') for path in files}
    # No feedback matrices, model credentials, or DNA truth are in these inputs.
    config = read_json(campaign / 'campaign-seal.json')['configuration']
    prompt = implementation_review_prompt(campaign_candidate_contract(
        frozen_policy(), config.get('candidate_timeout_seconds', 600)))
    started = campaign / 'stages' / args.stage / 'attempt-000/started.json'
    task = {'role': 'code_reviewer', 'prompt': prompt, 'initial': initial, 'context': None}
    if stable_hash(task) != read_json(started)['inputs_sha256']:
        raise ValueError('Reconstructed review differs from historical input; do not replay a substitute task')
    limits = campaign_limits(config)['role_budgets']['code_reviewer']
    backend = read_json(campaign / 'stages/capability/complete.json')['result']['backend']
    bindings = {str(p): sha256(p) for p in files + [campaign / 'status.json',
                campaign / 'campaign-events.jsonl', campaign / 'campaign-seal.json', started]}
    framework = {str(p): sha256(p) for p in (ROOT / 'src/bioalgo').glob('*.py')}
    framework[str(Path(__file__).resolve())] = sha256(__file__)
    if args.credential_stdin:
        key = sys.stdin.read().strip()
        if not re.fullmatch(r'sk-[A-Za-z0-9_-]+', key):
            raise ValueError('Expected credential on stdin')
        os.environ['LLM_API_KEY'] = key
        os.environ['LLM_BASE_URL'] = 'https://lab.cs.tsinghua.edu.cn/ai-platform/sub2api/v1'
        del key
    output.mkdir(exist_ok=False)
    write_json(output / 'inputs.json', {'scope': 'Review submission interface only; output not imported into campaigns',
        'historical_files': bindings, 'framework_files': framework, 'limits': limits,
        'candidate_image': config['candidate_image'], 'backend': backend})
    provider = None
    result = {'status': 'failed', 'scientific_qualification': False}
    try:
        provider = provider_for(output, config)
        provider.request_limit = limits['max_requests']
        if (not provider.configured or provider.model != config['resolved_model']
                or provider.base_url != 'https://lab.cs.tsinghua.edu.cn/ai-platform/sub2api/v1'):
            raise ValueError('Use the authorized endpoint and archived model')
        prompt = implementation_review_prompt(campaign_candidate_contract(
            frozen_policy(), config.get('candidate_timeout_seconds', 600)))
        worker = DeepAgentsWorker(provider, backend, max_steps=64, explicit_submission=True)
        with provider.role_budget('code_reviewer', **limits):
            generated = worker.run('code_reviewer', prompt, output / 'workers',
                initial_files=initial, required_artifacts=['review.json'],
                synthetic_probe_image=config['candidate_image'])
        item = asdict(generated)
        write_json(output / 'worker.json', item)
        verify_worker_artifact(item, 'review.json')
        validate_review_artifact(item)
        validations = [v for entry in generated.audit['effective_model_bindings']
                       for v in entry.get('review_submission_validation', [])]
        result.update(status='passed', workspace=generated.workspace,
                      submission_attempts=len(validations),
                      rejection_reasons=[v['reason'] for v in validations if not v['accepted']])
    except Exception as exc:
        result.update(category=getattr(exc, 'category', type(exc).__name__), reason=redact(exc))
    finally:
        result['historical_files_unchanged'] = all(sha256(p) == digest for p, digest in bindings.items())
        result['framework_unchanged'] = all(sha256(p) == digest for p, digest in framework.items())
        if not result['historical_files_unchanged'] or not result['framework_unchanged']:
            result['status'] = 'failed'
        result['provider'] = provider.summary() if provider else {'request_count': 0}
        write_json(output / 'result.json', result)
        print(json.dumps(result, ensure_ascii=False), flush=True)
    return 0 if result['status'] == 'passed' else 2


if __name__ == '__main__':
    raise SystemExit(main())
