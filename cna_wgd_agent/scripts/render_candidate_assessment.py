"""Render the measured frozen assessment as a standalone scientific report."""
import argparse
import base64
import html
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assessment', type=Path, required=True)
    args = parser.parse_args()
    folder = args.assessment.resolve()
    data = json.loads((folder / 'assessment.json').read_text())
    scenarios = list(dict.fromkeys(r['scenario'] for r in data['scenarios']))
    labels = [s.replace('_', '\n') for s in scenarios]
    baseline = [next(r['rmse'] for r in data['scenarios'] if r['scenario'] == s and r['candidate'] == 'rna-reference') for s in scenarios]
    candidate = [next(r['rmse'] for r in data['scenarios'] if r['scenario'] == s and r['candidate'] != 'rna-reference') for s in scenarios]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={'width_ratios': [2.2, 1]})
    x = np.arange(len(scenarios))
    axes[0].bar(x-.19, baseline, .38, color='#9ca3af', label='RNA reference')
    axes[0].bar(x+.19, candidate, .38, color='#087e8b', label='Pooled relative CNA')
    axes[0].set_xticks(x, labels, fontsize=8)
    axes[0].set_ylabel('Mean world RMSE (lower is better)')
    axes[0].set_title('Independent evaluation: 10 seeds, 70 worlds')
    axes[0].legend(frameon=False, fontsize=8)
    bx = np.arange(2)
    axes[1].bar(bx-.19, [data['baseline_gain_f1'], data['baseline_loss_f1']], .38, color='#9ca3af')
    axes[1].bar(bx+.19, [data['gain_f1'], data['loss_f1']], .38, color='#087e8b')
    axes[1].set_xticks(bx, ['Gain F1', 'Loss F1'])
    axes[1].set_ylim(0, 1)
    axes[1].set_title('50 CNA-containing worlds')
    for ax in axes:
        ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    chart = folder / 'independent_evaluation.png'
    fig.savefig(chart, dpi=180)
    plt.close(fig)
    image = base64.b64encode(chart.read_bytes()).decode()
    rows = ''.join('<tr>' + ''.join('<td>' + html.escape(str(r[k]) if not isinstance(r[k], float) else f'{r[k]:.4f}') + '</td>'
                     for k in ['scenario', 'candidate', 'rmse', 'coverage', 'gain_f1', 'loss_f1', 'predicted_events']) + '</tr>'
                   for r in data['scenarios'])
    checks = ''.join(f'<li>{html.escape(k)}: {v}</li>' for k, v in data['checks'].items())
    interval = data['paired_seed_rmse_difference_95pct_bootstrap']
    report = f'''<!doctype html><meta charset="utf-8"><title>Pooled relative CNA: independent assessment</title>
<style>body{{font:16px system-ui;max-width:1100px;margin:40px auto;padding:0 24px;color:#18313b}}h1{{font-size:30px}}img{{width:100%}}table{{border-collapse:collapse;font-size:13px;width:100%}}td,th{{padding:8px;border-bottom:1px solid #ddd;text-align:left}}.scope{{background:#eef6f7;padding:16px}}code{{overflow-wrap:anywhere}}</style>
<h1>Pooled relative RNA CNA: independent assessment</h1>
<p><strong>{html.escape(data['status'])}</strong> — {data['worlds_per_method']} worlds per method, {data['independent_seeds']} independent seeds.</p>
<p class="scope">{html.escape(data['scope'])}</p>
<img alt="Scenario RMSE and CNA gain/loss F1 comparison" src="data:image/png;base64,{image}">
<p>Mean coverage: {data['mean_coverage']:.2%}; minimum world coverage: {data['minimum_world_coverage']:.2%}.
Paired seed-bootstrap RMSE difference 95% interval: [{interval[0]:.4f}, {interval[1]:.4f}]. Negative differences favor the candidate.</p>
<p>Scenarios sharing a seed are paired. This is one synthetic generator family, not independent biological validation or a comparison with published state-of-the-art methods.</p>
<h2>Preregistered checks</h2><ul>{checks}</ul>
<h2>Scenario results</h2><p>F1 is zero for the no-CNA cases and is not a specificity measure. Their RMSE and predicted event counts show residual false signals. Transcriptional confounding remains substantial.</p>
<table><tr><th>Scenario</th><th>Method</th><th>RMSE</th><th>Coverage</th><th>Gain F1</th><th>Loss F1</th><th>Predicted events</th></tr>{rows}</table>
<h2>Reproducibility</h2><p>Frozen candidate SHA256: <code>{data['candidate_sha256']}</code></p>
<p>Acceptance plan SHA256: <code>{data['acceptance_plan_sha256']}</code></p>
<p>Full machine-readable checks, per-seed differences and scenario summaries are in assessment.json beside this report.</p>'''
    (folder / 'report.html').write_text(report)
    print(json.dumps({'report': str(folder / 'report.html'), 'chart': str(chart)}))


if __name__ == '__main__':
    main()
