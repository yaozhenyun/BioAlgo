"""Assess a completed frozen evaluation against its preregistered engineering gates."""
import argparse
import json
from pathlib import Path

import numpy as np

from bioalgo.util import sha256, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch', type=Path, required=True)
    parser.add_argument('--freeze', type=Path, required=True)
    parser.add_argument('--input-audit', type=Path, required=True)
    parser.add_argument('--candidate', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    batch = args.batch.resolve(strict=True)
    freeze = args.freeze.resolve(strict=True)
    plan = json.loads((freeze / 'acceptance_plan.json').read_text(encoding='utf-8-sig'))
    frozen = json.loads((freeze / 'freeze.json').read_text(encoding='utf-8-sig'))
    manifest = json.loads((batch / 'manifest.json').read_text())
    rows = json.loads((batch / 'results.json').read_text())
    audits = json.loads((args.input_audit / 'result.json').read_text())
    audit_manifest = json.loads((args.input_audit / 'manifest.json').read_text())
    if sha256(freeze / 'acceptance_plan.json') != frozen['acceptance_plan_sha256']:
        raise ValueError('Acceptance plan changed after freeze')
    if sha256(freeze / 'candidate.py') != frozen['candidate_sha256']:
        raise ValueError('Frozen candidate changed')
    if audit_manifest['candidate_sha256'] != frozen['candidate_sha256']:
        raise ValueError('Input audit concerns a different code version')
    candidates = {c['id']: c for c in manifest['candidates']}
    if candidates[args.candidate]['code_sha256'] != frozen['candidate_sha256']:
        raise ValueError('Evaluation concerns a different code version')
    evaluation = plan['independent_evaluation']
    for field in ['split', 'seeds', 'spots', 'genes', 'scenarios']:
        if manifest[field] != evaluation[field]:
            raise ValueError('Evaluation batch differs from plan: ' + field)
    expected = {(c, s, q) for c in ['rna-reference', args.candidate]
                for s in evaluation['seeds'] for q in evaluation['scenarios']}
    keys = [(r['candidate'], r['seed'], r['scenario']) for r in rows]
    if len(keys) != len(set(keys)) or set(keys) != expected:
        raise ValueError('Missing, duplicate or unexpected evaluation rows')
    if not (batch / 'summary.json').is_file():
        raise ValueError('Evaluation is not complete')
    limits = plan['requirements']
    cname = args.candidate
    selected = [r for r in rows if r['candidate'] == cname]
    baseline = [r for r in rows if r['candidate'] == 'rna-reference']
    altered = {'cna', 'wgd', 'low_depth', 'mixed', 'reference_contamination'}

    def mean(items, metric):
        values = [r['E1'].get(metric) for r in items]
        if not values or any(v is None or not np.isfinite(v) for v in values):
            return None
        return float(np.mean(values))

    rmse, brmse = mean(selected, 'rmse'), mean(baseline, 'rmse')
    coverage = mean(selected, 'coverage')
    coverages = [r['E1'].get('coverage') for r in selected]
    min_coverage = min(coverages) if all(v is not None for v in coverages) else None
    cm = [r for r in selected if r['scenario'] in altered]
    bm = [r for r in baseline if r['scenario'] in altered]
    gain, bgain = mean(cm, 'gain_f1'), mean(bm, 'gain_f1')
    loss, bloss = mean(cm, 'loss_f1'), mean(bm, 'loss_f1')
    checks = {
        'no_execution_failures': all(r['failure'] is None for r in rows),
        'mean_coverage': coverage is not None and coverage >= limits['mean_callable_coverage_minimum'],
        'minimum_world_coverage': min_coverage is not None and min_coverage >= limits['each_world_callable_coverage_minimum'],
        'rmse_improvement': rmse is not None and brmse is not None and rmse <= limits['mean_world_rmse_ratio_maximum'] * brmse,
        'gain_f1': gain is not None and bgain is not None and gain >= bgain,
        'loss_f1': loss is not None and bloss is not None and loss >= bloss,
        'input_semantics': audits['execution_failures'] == 0 and all(audits.get(k) is True for k in [
            'zero_depth_abstention', 'gene_permutation_equivariance', 'masked_count_invariance',
            'masked_entries_uncallable', 'all_zero_input_abstention'])}
    paired = []
    for seed in evaluation['seeds']:
        a = mean([r for r in selected if r['seed'] == seed], 'rmse')
        b = mean([r for r in baseline if r['seed'] == seed], 'rmse')
        paired.append({'seed': seed, 'candidate_rmse': a, 'baseline_rmse': b,
                       'difference': a - b if a is not None and b is not None else None})
    interval = None
    if all(r['difference'] is not None for r in paired):
        delta = np.array([r['difference'] for r in paired])
        rng = np.random.default_rng(20260922)
        bootstrap = delta[rng.integers(0, len(delta), size=(20000, len(delta)))].mean(axis=1)
        interval = np.quantile(bootstrap, [.025, .975]).tolist()
    by_scenario = []
    for scenario in evaluation['scenarios']:
        for name in ['rna-reference', cname]:
            items = [r for r in rows if r['candidate'] == name and r['scenario'] == scenario]
            by_scenario.append({'scenario': scenario, 'candidate': name, 'worlds': len(items),
                                **{k: mean(items, k) for k in ['rmse', 'coverage', 'gain_f1', 'loss_f1', 'predicted_events']}})
    result = {'status': 'qualified_engineering_benchmark' if all(checks.values()) else 'not_qualified',
              'checks': checks, 'candidate_sha256': frozen['candidate_sha256'],
              'evaluation_manifest_sha256': sha256(batch / 'manifest.json'),
              'evaluation_results_sha256': sha256(batch / 'results.json'),
              'acceptance_plan_sha256': frozen['acceptance_plan_sha256'],
              'worlds_per_method': len(selected), 'independent_seeds': len(paired),
              'rmse': rmse, 'baseline_rmse': brmse, 'mean_coverage': coverage,
              'minimum_world_coverage': min_coverage, 'gain_f1': gain, 'baseline_gain_f1': bgain,
              'loss_f1': loss, 'baseline_loss_f1': bloss,
              'paired_seed_rmse_difference_95pct_bootstrap': interval,
              'paired_seeds': paired, 'scenarios': by_scenario,
              'scope': plan['scope'], 'limitations': plan['limits']}
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / 'assessment.json', result)
    lines = ['# Frozen relative CNA candidate assessment', '', '**' + result['status'] + '**', '',
             f"Worlds per method: {len(selected)}; independent seeds: {len(paired)}.", '',
             '| Metric | Candidate | RNA reference |', '|---|---:|---:|']
    for title, a, b in [('RMSE', rmse, brmse), ('Gain F1 (CNA scenarios)', gain, bgain), ('Loss F1 (CNA scenarios)', loss, bloss)]:
        lines.append(f'| {title} | {a} | {b} |')
    lines += ['', f'Mean coverage: {coverage}; minimum world coverage: {min_coverage}.',
              f'Paired seed RMSE difference bootstrap 95% interval: {interval}.', '',
              'Negative differences favor the candidate. Scenarios sharing a seed are paired, not independent samples.', '',
              '## Checks', '', *[f'- {k}: {v}' for k, v in checks.items()], '',
              '## Scope and limitations', '', plan['scope'], '', *['- ' + text for text in plan['limits']]]
    (output / 'assessment.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k not in ['scenarios', 'paired_seeds']}, indent=2))


if __name__ == '__main__':
    main()
