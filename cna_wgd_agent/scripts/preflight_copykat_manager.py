"""Replay archived aggregate manager inputs against the current worker interface.

This is a standalone interface preflight, not a research round. Its proposal is
never imported into a formal campaign. It neither executes candidates nor reads
expression matrices, DNA arrays or native CopyKAT outputs. Run in WSL Conda.
"""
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
from bioalgo.campaign_limits import campaign_limits
from bioalgo.copykat_campaign import bounded_research_brief, manager_request_prompt, validate_review_artifact
from bioalgo.experiment_manager import validate_proposal
from bioalgo.util import read_json, write_json, sha256, stable_hash, redact
from bioalgo.workers import DeepAgentsWorker


def archived_inputs(campaign):
    """Reconstruct and hash-check exactly the first seed-based manager task."""
    campaign = Path(campaign).resolve()
    if read_json(campaign / 'status.json')['status'] not in {'not_qualified', 'qualified', 'failed'}:
        raise ValueError('Only a terminated campaign can supply preflight evidence')
    seal = read_json(campaign / 'campaign-seal.json')
    config = seal['configuration']
    source = campaign / 'stages/round-001-plan-submission-0/attempt-000'
    sessions = list((source / 'workers').glob('session_*'))
    if len(sessions) != 1:
        raise ValueError('Expected one original manager workspace')
    initial_paths = {name: sessions[0] / name for name in ('archive.json', 'feedback.json', 'comparison.json')}
    initial_paths.update({p.name: p for p in sessions[0].glob('comparison.part-*.json')})
    initial = {name: path.read_text(encoding='utf-8') for name, path in initial_paths.items()}
    if any(len(value.encode('utf-8')) > 256000 for value in initial.values()):
        raise ValueError('Archived manager document exceeds current input limit')
    archive = json.loads(initial['archive.json'])
    feedback = json.loads(initial['feedback.json'])
    comparison = json.loads(initial['comparison.json'])
    if [row['id'] for row in archive] != ['seed'] or feedback['measurement_identity']['candidate_id'] != 'seed':
        raise ValueError('This preflight expects the original seed-only planning task')
    research_receipts = sorted((campaign / 'stages').glob('research-submission-*/complete.json'))
    if len(research_receipts) != 1:
        raise ValueError('Expected one accepted research stage')
    research = verify_worker_artifact(read_json(research_receipts[0])['result'], 'evidence.md')
    lessons = ROOT / config['lessons_file']
    if seal['files'].get(str(lessons.resolve())) != sha256(lessons):
        raise ValueError('Frozen lessons changed since this campaign')
    context = bounded_research_brief(research.read_text(encoding='utf-8'), lessons.read_text(encoding='utf-8'))
    task = {'role': 'experiment_manager', 'prompt': manager_request_prompt('seed', comparison, feedback),
            'initial': initial, 'context': context}
    # This protects against accidentally testing a simpler task than the failure.
    if stable_hash(task) != read_json(source / 'started.json')['inputs_sha256']:
        raise ValueError('Reconstructed task differs from original manager stage')
    paths = [*initial_paths.values(), research, lessons, research_receipts[0],
             source / 'started.json', campaign / 'status.json', campaign / 'campaign-seal.json']
    return task, config, {str(path): sha256(path) for path in paths}


def main(prepare_inputs=archived_inputs):
    parser = argparse.ArgumentParser(description=prepare_inputs.__doc__)
    parser.add_argument('--campaign', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--credential-stdin', action='store_true')
    args = parser.parse_args()
    campaign = (ROOT / args.campaign).resolve()
    output = (ROOT / args.output).resolve()
    runs = ROOT / 'runs'
    if not campaign.is_relative_to(runs) or output.parent != runs:
        raise ValueError('Use a fresh direct child of project runs for preflight output')
    if output.exists():
        raise FileExistsError('Preflight requires a fresh output directory')
    task, config, sources = prepare_inputs(campaign)
    role = task['role']
    if role not in {'experiment_manager', 'code_reviewer'}:
        raise ValueError('This interface preflight supports manager and reviewer only')
    artifacts = ['experiment.json'] if role == 'experiment_manager' else ['review.json']
    role_limits = campaign_limits(config)['role_budgets'][role]
    if args.credential_stdin:
        key = sys.stdin.read().strip()
        if not re.fullmatch(r'sk-[A-Za-z0-9_-]+', key):
            raise ValueError('Expected authorized credential on stdin')
        os.environ['LLM_API_KEY'] = key
        del key
        os.environ['LLM_BASE_URL'] = 'https://lab.cs.tsinghua.edu.cn/ai-platform/sub2api/v1'
    if args.prepare_only:
        provider = None
    else:
        provider = provider_for(output, config)
        provider.request_limit = role_limits['max_requests']
        if not provider.configured:
            raise ValueError('Preflight credential unavailable')
        if provider.base_url != 'https://lab.cs.tsinghua.edu.cn/ai-platform/sub2api/v1':
            raise ValueError('Unexpected provider destination')
        if provider.model != config['resolved_model']:
            raise ValueError('Use the same model as the archived campaign')
    backend = read_json(campaign / 'stages/capability/complete.json')['result']['backend']
    if backend not in {'native', 'json_action'}:
        raise ValueError('Unsupported archived backend')
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / 'inputs.json', {'scope': role+' interface only; no candidate execution or scientific qualification',
        'campaign': str(campaign), 'task_sha256': stable_hash(task), 'sources': sources,
        'role_limits': role_limits, 'backend': backend,
        'source_code': {str(p.relative_to(ROOT)): sha256(p) for p in sorted((ROOT / 'src/bioalgo').rglob('*.py'))}})
    result = {'status': 'prepared', 'role': role, 'scientific_qualification': False}
    try:
        if provider is not None:
            worker = DeepAgentsWorker(provider, backend, max_steps=64, explicit_submission=True)
            with provider.role_budget(role, **role_limits):
                generated = worker.run(role, task['prompt'], output / 'workers',
                    evidence=task['context'], required_artifacts=artifacts, initial_files=task['initial'])
            write_json(output / 'worker.json', asdict(generated))
            verify_worker_artifact(asdict(generated), artifacts[0])
            if role == 'experiment_manager':
                validate_proposal(read_json(Path(generated.workspace) / 'experiment.json'),
                                  json.loads(task['initial']['archive.json']))
            else:
                validate_review_artifact(asdict(generated))
            result.update(status='passed', workspace=generated.workspace,
                          completion_basis=generated.audit['completion_basis'])
    except Exception as exc:
        result.update(status='failed', category=getattr(exc, 'category', type(exc).__name__), reason=redact(exc))
    finally:
        result['source_files_unchanged'] = all(sha256(path) == digest for path, digest in sources.items())
        if not result['source_files_unchanged']:
            result['status'] = 'failed'
        result['provider'] = provider.summary() if provider is not None else {'request_count': 0}
        write_json(output / 'result.json', result)
        print(json.dumps(result, ensure_ascii=False), flush=True)
    return 0 if result['status'] in {'passed', 'prepared'} else 2


if __name__ == '__main__':
    raise SystemExit(main())
