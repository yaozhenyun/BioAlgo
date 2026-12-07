"""Compare frozen candidates with the RNA reference on an explicit fresh batch.

This deterministic audit never calls a model or changes a candidate. Development
results can inform new revisions; evaluation results cannot be used as repairs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from bioalgo.evaluators import evaluate_bundle
from bioalgo.execution import EnvironmentRegistry, JobRunner
from bioalgo.live import _run_candidate
from bioalgo.orchestrator import code_digest, evaluator_digest
from bioalgo.reference import run_reference
from bioalgo.simulation import generate_world
from bioalgo.util import sha256, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--candidate', action='append', required=True, help='NAME=CODE_PATH')
    parser.add_argument('--split', choices=['development', 'evaluation'], required=True)
    parser.add_argument('--seeds', type=int, nargs='+', required=True)
    parser.add_argument('--spots', type=int, default=96)
    parser.add_argument('--genes', type=int, default=600)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = args.output.resolve()
    candidates = []
    for entry in args.candidate:
        name, source = entry.split('=', 1)
        if not name.replace('-', '').isalnum() or name == 'rna-reference':
            parser.error('Candidate names must be alphanumeric with optional hyphens')
        source = Path(source).resolve(strict=True)
        candidates.append({'id': name, 'code_artifact': str(source), 'code_sha256': sha256(source)})
    if len({c['id'] for c in candidates}) != len(candidates):
        parser.error('Candidate names must be distinct')
    output.mkdir(parents=True, exist_ok=False)
    scenarios = ['no_cna', 'cna', 'wgd', 'low_depth', 'mixed', 'transcriptional', 'reference_contamination']
    manifest = {'split': args.split, 'seeds': args.seeds, 'spots': args.spots, 'genes': args.genes,
                'scenarios': scenarios, 'candidates': candidates, 'code_digest': code_digest(),
                'evaluator_digest': evaluator_digest(), 'script_sha256': sha256(Path(__file__)),
                'baseline': 'unchanged project RNA reference', 'information_tier': 'rna_supplied_reference',
                'threshold': .25, 'historical_wgd': 'unsupported',
                'warning': 'Within-generator engineering comparison; not biological validation. '
                'Paired scenarios are not independent seed replicates.'}
    write_json(output / 'manifest.json', manifest)
    runner = JobRunner(output / 'jobs', EnvironmentRegistry(root / 'configs/environments.json'))
    rows = []
    for index, (seed, scenario) in enumerate((s, c) for s in args.seeds for c in scenarios):
        world = generate_world(output / 'worlds' / f'case-{index:03d}', seed, scenario,
                               split=args.split, n_spots=args.spots, n_genes=args.genes)
        baseline = run_reference(world['observation_manifest'], output / 'baseline' / f'case-{index:03d}', 'rna')
        bm = evaluate_bundle(world['observation_manifest'], world['truth_manifest'], baseline)
        rows.append({'candidate': 'rna-reference', 'seed': seed, 'scenario': scenario, 'failure': None, 'E1': bm['E1']})
        for candidate in candidates:
            if sha256(candidate['code_artifact']) != candidate['code_sha256']:
                raise RuntimeError('Candidate changed during frozen audit')
            prediction, metrics, failure = _run_candidate(
                runner, 'candidate-numpy', candidate, world,
                output / 'results' / f"case-{index:03d}-{candidate['id']}",
                f"audit-{index:03d}-{candidate['id']}", 120)
            rows.append({'candidate': candidate['id'], 'seed': seed, 'scenario': scenario,
                         'prediction': prediction, 'failure': failure, 'E1': metrics.get('E1', {})})
        write_json(output / 'results.json', rows)
        print(json.dumps({'finished_world': index + 1, 'planned_worlds': len(args.seeds)*len(scenarios)}), flush=True)
    summary = []
    for name in ['rna-reference', *[c['id'] for c in candidates]]:
        selected = [r for r in rows if r['candidate'] == name]
        item = {'candidate': name, 'planned': len(selected), 'failed': sum(r['failure'] is not None for r in selected)}
        for metric in ['rmse', 'coverage', 'gain_f1', 'loss_f1', 'altered_f1']:
            values = [r['E1'].get(metric) for r in selected]
            defined = [v for v in values if v is not None and np.isfinite(v)]
            item[metric] = {'mean': float(np.mean(defined)) if defined else None, 'defined_worlds': len(defined)}
        summary.append(item)
    write_json(output / 'summary.json', summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
