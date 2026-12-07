"""Generate a new API candidate using only explicitly marked development feedback."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import yaml

from bioalgo.live import CANDIDATE_CONTRACT
from bioalgo.provider import Provider, ProviderError
from bioalgo.util import redact, sha256, write_json
from bioalgo.workers import DeepAgentsWorker


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--feedback-dir', type=Path, required=True)
    parser.add_argument('--predecessor', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--input-audit-dir', type=Path)
    parser.add_argument('--strategy', choices=['repair', 'pooled-counts'], default='repair')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    feedback_dir = args.feedback_dir.resolve(strict=True)
    manifest = json.loads((feedback_dir / 'manifest.json').read_text())
    if manifest['split'] != 'development':
        raise ValueError('Only development feedback is allowed for candidate revision')
    rows = json.loads((feedback_dir / 'results.json').read_text())
    expected = len(manifest['seeds']) * len(manifest['scenarios']) * (len(manifest['candidates']) + 1)
    if len(rows) != expected or not (feedback_dir / 'summary.json').is_file():
        raise ValueError('Development batch must be complete, including recorded failures')
    source = args.predecessor.resolve(strict=True)
    previous = source.read_text()
    if len(previous) > 16000:
        raise ValueError('Predecessor exceeds bounded source context')
    matching = [c for c in manifest['candidates'] if c['code_sha256'] == sha256(source)]
    if not matching:
        raise ValueError('Predecessor must be one of the audited frozen implementations')
    input_feedback = {}
    if args.input_audit_dir:
        audit_manifest = json.loads((args.input_audit_dir / 'manifest.json').read_text())
        if audit_manifest['candidate_sha256'] != sha256(source) or audit_manifest['truth_used'] is not False:
            raise ValueError('Input-semantics audit must concern this predecessor and use no truth')
        input_feedback = json.loads((args.input_audit_dir / 'result.json').read_text())
    comparisons = []
    for name in ['rna-reference', matching[0]['id']]:
        for scenario in manifest['scenarios']:
            selected = [r for r in rows if r['candidate'] == name and r['scenario'] == scenario]
            result = {'candidate': name, 'scenario': scenario, 'planned': len(selected),
                      'failures': sum(r['failure'] is not None for r in selected)}
            for metric in ['rmse', 'coverage', 'gain_f1', 'loss_f1']:
                defined = [r['E1'][metric] for r in selected if r['E1'].get(metric) is not None]
                result[metric] = {'mean': float(np.mean(defined)) if defined else None, 'defined': len(defined)}
            comparisons.append(result)
    output = args.output.resolve()
    config = yaml.safe_load((root / 'configs/first_cycle.yaml').read_text())
    pc = config['provider']
    provider = Provider(output / 'model_requests.jsonl', request_limit=config['budgets']['max_model_requests'],
                        timeout=pc['socket_timeout_seconds'], max_retries=pc['max_retries'],
                        streaming=pc['streaming'], generation_timeout=pc['generation_timeout_seconds'],
                        reasoning_effort=pc['reasoning_effort'], max_output_tokens=pc['max_output_tokens'],
                        retry_http_statuses=pc['retry_http_statuses'], retry_stream_disconnects=pc['retry_stream_disconnects'])
    if not provider.configured:
        raise ProviderError('authentication', 'LLM_API_KEY is required')
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / 'lineage.json', {'origin': 'runtime_api_generated_revision',
        'predecessor': str(source), 'predecessor_sha256': sha256(source),
        'development_manifest_sha256': sha256(feedback_dir / 'manifest.json'),
        'development_results_sha256': sha256(feedback_dir / 'results.json'),
        'input_semantics_feedback': input_feedback,
        'strategy': args.strategy,
        'script_sha256': sha256(Path(__file__)), 'configuration': config,
        'acceptance': 'New code requires Docker execution and fresh evaluation; generation is not acceptance'})
    prompt = CANDIDATE_CONTRACT + (
        '\nImprove the previous algorithm using the complete development comparison below. '
        'Use count-aware shrinkage or pseudocounts instead of log2 of near-zero counts, and exploit '
        'chromosome-local order for noise reduction without smoothing across chromosomes. '
        'Estimate uncertainty from observed references and avoid removing real broad CNA merely '
        'because it looks like a low-rank factor. Avoid fixed minimum reference counts such as 8; '
        'small valid supplied-reference sets must remain usable with appropriate uncertainty. '
        'A meaningful method must reduce false signal AND retain gain/loss sensitivity; an all-zero '
        'or all-abstaining method is not an improvement. No WGD inference from global expression shifts. '
        'Respect masks and zero-depth rows. Keep the implementation concise, preferably under 180 lines, '
        'with no long tutorial comments. Write candidate.py first, then design.md; do not explore files. '
        'The predecessor is embedded below and available as candidate.py for replacement. '
        'No evaluation-split feedback is available. Do not hardcode seeds, dimensions or scenarios.\n'
        'Additional interface tests: zero-depth means counts summed over observed entries equals zero, '
        'not the number of true mask entries. Genomic smoothing must explicitly sort each chromosome '
        'by starts/ends, then restore the original column order. Genomic column permutations with '
        'matching coordinate metadata must give the same restored predictions and masks. '
        'Exclude masked entries from baseline estimates and smoothing denominators. '
        'If the current RMSE is improved but gain/loss F1 drops, address signal attenuation from '
        'overly large pseudocounts; preserve real dosage amplitudes while controlling noise.\n'
        + json.dumps(input_feedback) + '\n'
        + json.dumps(comparisons) + '\n<predecessor_code>\n' + previous + '\n</predecessor_code>')
    write_json(output / 'development_feedback.json', comparisons)
    if args.strategy == 'pooled-counts':
        prompt += (
            '\nNEW MECHANISM REQUEST: The prior log-gene/PCA/median pipeline is not competitive. '
            'Replace it with a simpler chromosome-local pooled-count estimator. Normalize observed '
            'counts by each spot library depth; estimate a masked mean reference expression profile '
            'from supplied references, without using pseudo-reference tumor labels. Within each '
            'chromosome sorted by genomic coordinates, pool observed normalized counts and expected '
            'reference counts over a centered window of about 15 genes; compute log2 of their ratio '
            'AFTER pooling. This reduces low-count log bias while retaining dosage amplitude. '
            'Use a small count-scale pseudocount, not gene MAD as a pseudocount. Mask both numerator '
            'and denominator identically, prevent empty pools, and keep zero-depth rows uncallable. '
            'Account for reference uncertainty without projecting out PCA factors or shrinking every '
            'CNA signal toward zero. Robustness may use bounded gene contribution or reference '
            'aggregation, but do not add elaborate unsupported inference. Preserve relative scale, '
            'chromosome boundaries, original gene order and truthful masks. Explain smoothing '
            'resolution and transcriptional confounding limitations. This is an engineering '
            'hypothesis to test, not a source-proven mechanism or a WGD estimator.')
    try:
        capability = provider.capability_check()
        write_json(output / 'capability.json', capability)
        if not capability.get('supported'):
            raise ProviderError(capability.get('category', 'unsupported_capability'), 'Capability check failed')
        result = DeepAgentsWorker(provider, capability['backend']).run(
            'developer', prompt, output / 'workers', required_artifacts=['candidate.py', 'design.md'],
            initial_files={'candidate.py': previous})
        write_json(output / 'candidate_result.json', asdict(result))
        status = {'status': 'generated_not_evaluated', 'workspace': result.workspace, 'provider': provider.summary()}
    except (ProviderError, ValueError, RuntimeError, OSError) as exc:
        status = {'status': 'blocked', 'reason': redact(exc), 'provider': provider.summary()}
    write_json(output / 'status.json', status)
    print(json.dumps(status, indent=2))
    return 0 if status['status'] == 'generated_not_evaluated' else 2


if __name__ == '__main__':
    raise SystemExit(main())
