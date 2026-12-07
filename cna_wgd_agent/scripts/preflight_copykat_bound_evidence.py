"""Bounded live interface check using terminal aggregate evidence and source.

The output is never imported into a research campaign. No patient arrays, DNA
arrays, baseline predictions or candidate benchmark execution are available.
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
from bioalgo.autonomy_seal import verify_events
from bioalgo.campaign_decision_facts import decision_facts
from bioalgo.campaign_evidence import comparison_initial_files
from bioalgo.campaign_feedback import encode_feedback
from bioalgo.campaign_limits import campaign_limits
from bioalgo.campaign_planning import parent_source_files
from bioalgo.copykat_campaign import archive_context, archived_measurement_feedback, manager_request_prompt, validate_review_artifact
from bioalgo.copykat_campaign_runtime import search_merit
from bioalgo.experiment_manager import validate_proposal
from bioalgo.execution import UnresolvedJobError
from bioalgo.planning_evidence import acceptance_state, planning_evidence_files, load_evidence_registry, verify_experiment_evidence
from bioalgo.util import read_json, write_json, sha256, redact, stable_hash
from bioalgo.workers import DeepAgentsWorker


def prepare(campaign):
    if read_json(campaign / 'status.json')['status'] != 'not_qualified':
        raise ValueError('Preflight requires a terminated, unqualified campaign')
    if verify_events(campaign)[-1]['event'] != 'terminal_not_qualified':
        raise ValueError('No terminal event')
    config = read_json(campaign / 'campaign-seal.json')['configuration']
    records = sorted((read_json(p) for p in (campaign / 'archive').glob('*.json')), key=lambda r: r['sequence'])
    incumbent = max((r for r in records if r['correctness'] == 'passed'),
                    key=lambda r: search_merit(archived_measurement_feedback(r)['gates']))['id']
    view = archive_context(records, incumbent)
    feedback = archived_measurement_feedback(records[-1])
    comparison_path = campaign / (records[-1]['id'] + '-comparison.json')
    comparison = read_json(comparison_path)
    facts = decision_facts(feedback, comparison)
    initial = {'archive.json': json.dumps([{k: r[k] for k in ('id','parent_id','correctness','code_sha256')} for r in view]),
               'feedback.json': encode_feedback(feedback, 220000),
               'decision_facts.json': json.dumps(facts, ensure_ascii=False, allow_nan=False),
               'acceptance_state.json': json.dumps(acceptance_state(facts), ensure_ascii=False, allow_nan=False),
               **comparison_initial_files(comparison), **parent_source_files(records, view),
               **planning_evidence_files(records, archived_measurement_feedback)}
    prompt = manager_request_prompt(incumbent, comparison, feedback)
    prompt += ('\nThis is an isolated interface preflight, not a formal research round. '
               'Read parent_sources.json and relevant actual source. '
               'Submit the normal eight-field experiment with evidence_refs and target_checks. '
               'Your output will not be imported into a future campaign.')
    inputs = [campaign / 'status.json', campaign / 'campaign-seal.json', campaign / 'campaign-events.jsonl', comparison_path]
    inputs += list((campaign / 'archive').glob('*.json'))
    inputs += [Path(r['code']['path']) for r in records]
    inputs += [Path(e['path']) for r in records for e in r['evidence']]
    return config, view, initial, prompt, {str(p): sha256(p) for p in inputs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--credential-stdin', action='store_true')
    parser.add_argument('--mode', choices=['manager', 'source-review'], default='manager')
    args = parser.parse_args()
    campaign, output = (ROOT / args.campaign).resolve(), (ROOT / args.output).resolve()
    if not campaign.is_relative_to(ROOT / 'runs') or output.parent != ROOT / 'runs':
        raise ValueError('Use project campaign and fresh direct child of runs')
    if output.exists():
        raise FileExistsError(output)
    config, archive, initial, prompt, sources = prepare(campaign)
    role = 'experiment_manager'
    if args.mode == 'source-review':
        row = next(r for r in archive if r['id'] == 'round-003')
        source = initial['parents/round-003.py']
        initial = {'parent.py': source, 'parent_identity.json': json.dumps(
            {key: row[key] for key in ('id', 'parent_id', 'code_sha256', 'correctness')})}
        prompt = ('Audit this exact mathematical assertion about parent.py: '
                  'the difference _vst(x)-_vst(y) is exactly invariant when both strictly positive '
                  'arguments are multiplied by the same positive scale. Inspect the implemented '
                  '_vst function near line752. Use probe_source with small synthetic controls to '
                  'check the assertion, then submit_review with blockers and recommendations. '
                  'Record an applicable observed counterexample as a behavioral_counterexample '
                  'item with its exact current-session probe reference and returned scalars. '
                  'An unused probe followed by an uncited opinion does not complete this interface check. '
                  'Distinguish exact identities from approximations and finite checks from proofs. '
                  'This is a review-of-a-claim interface preflight, not a new algorithm proposal or '
                  'scientific performance assessment. No output will be imported into a campaign.')
        role = 'code_reviewer'
    # This preflight imports no mutable candidate or patient data. Bind the
    # worker/tool/controller interfaces exercised here, in addition to inputs.
    for name in ('workers.py', 'candidate_submission.py', 'review_evidence.py', 'experiment_manager.py', 'planning_evidence.py',
                 'source_probe.py', 'execution.py', 'provider.py', 'campaign_planning.py',
                 'copykat_campaign.py', 'campaign_feedback.py', 'campaign_decision_facts.py',
                 'planning_history.py', 'planning_start.py', 'developer_start.py'):
        path = ROOT / 'src/bioalgo' / name
        sources[str(path)] = sha256(path)
    sources[str(Path(__file__).resolve())] = sha256(__file__)
    registry = load_evidence_registry(initial, archive) if role == 'experiment_manager' else None
    limits = campaign_limits(config)['role_budgets'][role]
    if role == 'code_reviewer':
        limits = {'max_requests': 6, 'timeout_seconds': 180}
    artifacts = ['experiment.json', 'experiment-evidence.json'] if registry is not None else ['review.json']
    if args.credential_stdin:
        key = sys.stdin.read().strip()
        if not re.fullmatch(r'sk-[A-Za-z0-9_-]+', key):
            raise ValueError('Expected credential on stdin')
        os.environ['LLM_API_KEY'] = key
        os.environ['LLM_BASE_URL'] = 'https://lab.cs.tsinghua.edu.cn/ai-platform/sub2api/v1'
        del key
    backend = read_json(campaign / 'stages/capability/complete.json')['result']['backend']
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / 'inputs.json', {'scope': 'Interface preflight only, not scientific qualification',
        'sources': sources, 'initial_files': {name: stable_hash(text) for name,text in initial.items()},
        'limits': limits, 'candidate_image': config['candidate_image'], 'backend': backend})
    provider = None
    result = {'status': 'prepared', 'role': role, 'scientific_qualification': False}
    try:
        if not args.prepare_only:
            provider = provider_for(output, config)
            provider.request_limit = limits['max_requests']
            if not provider.configured or provider.base_url != 'https://lab.cs.tsinghua.edu.cn/ai-platform/sub2api/v1':
                raise ValueError('Authorized provider credentials unavailable')
            if provider.model != config['resolved_model']:
                raise ValueError('Use archived campaign model for this interface check')
            worker = DeepAgentsWorker(provider, backend, max_steps=64, explicit_submission=True)
            with provider.role_budget(role, **limits):
                generated = worker.run(role, prompt, output / 'workers', initial_files=initial,
                    required_artifacts=artifacts,
                    synthetic_probe_image=config['candidate_image'])
            item = asdict(generated)
            write_json(output / 'worker.json', item)
            probes = [p for a in generated.audit['effective_model_bindings'] for p in a.get('source_probes', [])]
            if role == 'experiment_manager':
                proposal = read_json(verify_worker_artifact(item, 'experiment.json'))
                sidecar = read_json(verify_worker_artifact(item, 'experiment-evidence.json'))
                validate_proposal(proposal, archive)
                verify_experiment_evidence(proposal, sidecar, registry)
                result.update(parent_id=proposal['parent_id'], evidence_refs=len(sidecar['evidence_refs']),
                              target_checks=len(sidecar['target_checks']))
            else:
                review_path = verify_worker_artifact(item, 'review.json')
                validate_review_artifact(item)
                if not any(p['status'] == 'completed' for p in probes):
                    raise ValueError('No completed source probe; interface not established')
                review = read_json(review_path)
                bound = review.get('controller_evidence', {})
                items = review['blockers'] + review['recommendations']
                if (bound.get('schema_version') != 1 or not any(
                        claim.get('kind') == 'behavioral_counterexample' and
                        bound.get('items', {}).get(claim['id'], {}).get('basis') == 'executed_finite_probe_not_causal_proof'
                        for claim in items)):
                    raise ValueError('No source-bound behavioral review item; strict interface not established')
                result['review_evidence_schema'] = bound['schema_version']
            result.update(status='passed', source_probes=len(probes), workspace=generated.workspace)
    except UnresolvedJobError as exc:
        result.update(status='blocked', category='unresolved_job', reason=redact(exc),
                      job_identity={key: exc.job.get(key) for key in ('id', 'fingerprint', 'status', 'container')})
    except Exception as exc:
        result.update(status='failed', category=getattr(exc, 'category', type(exc).__name__), reason=redact(exc))
    finally:
        result['original_files_unchanged'] = all(sha256(p) == digest for p,digest in sources.items())
        if not result['original_files_unchanged']:
            result['status'] = 'failed'
        result['provider'] = provider.summary() if provider else {'request_count': 0}
        write_json(output / 'result.json', result)
        print(json.dumps(result, ensure_ascii=False), flush=True)
    return 0 if result['status'] in {'prepared','passed'} else 2


if __name__ == '__main__':
    raise SystemExit(main())
