"""Compare saved patient-matched scores on original and shared genomic domains."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.metrics import roc_auc_score
from bioalgo.util import sha256, write_json
from audit_p6_dna_mapping import rank_auc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    out = parser.parse_args().output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    p6 = ROOT / 'runs/copykat-p6-20260925-a3/comparison-02'
    p2 = ROOT / 'runs/copykat-p2-20261007-a4/dna-scoring-20261007-a1'
    saved6 = json.loads((p6 / 'result.json').read_text())
    saved2 = json.loads((p2 / 'result.json').read_text())
    hashes2 = json.loads((p2 / 'artifact-hashes.json').read_text())
    write_json(out / 'plan.json', {
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'purpose': 'Descriptive P2/P6 comparison plus genomic coverage sensitivity, not controlled causal comparison',
        'primary': 'Previously reported population and domain for each section',
        'secondary': 'Intersection of BinID across P6 rep1 and P2 rep1/2/3, without score-based selection',
        'truth': 'Each sample retains its own patient-matched FACETS reference',
        'preserved': 'Original gene means, RNA reference strategy, native units, DNA conversion, no imputation',
        'metrics': ['PCC', 'Gain_AUC', 'Loss_AUC'],
        'timing': 'Exploratory comparison after original scores known; no tuning or inference',
        'script_sha256': sha256(Path(__file__)),
        'p6_result_sha256': sha256(p6 / 'result.json'), 'p2_result_sha256': sha256(p2 / 'result.json')})
    tables, evidence = {}, {}
    sources = [('P6_rep1', p6 / 'aligned_cn.tsv', 'CopyKAT_CN_Score')]
    sources += [(f'P2_rep{n}', p2 / f'rep{n}/aligned_cn.tsv', 'AllTissue_CN_Score') for n in (1, 2, 3)]
    for sid, path, column in sources:
        if sid.startswith('P2'):
            assert sha256(path) == hashes2[str(path.relative_to(p2))]
        frame = pd.read_csv(path, sep='\t', dtype={'Chromosome': str}, float_precision='round_trip')
        frame = frame[['Chromosome', 'Start', 'End', 'BinID', 'GT_Score', 'GT_Event', column]].rename(columns={column: 'Prediction'})
        assert frame.BinID.is_unique and np.isfinite(frame[['Prediction', 'GT_Score', 'GT_Event']]).all().all()
        tables[sid] = frame
        evidence[sid] = {'path': str(path), 'sha256': sha256(path)}
    common = set.intersection(*(set(t.BinID) for t in tables.values()))
    anchor = tables['P6_rep1'].set_index('BinID').loc[sorted(common), ['Chromosome', 'Start', 'End']]
    for frame in tables.values():
        assert frame.set_index('BinID').loc[sorted(common), ['Chromosome', 'Start', 'End']].equals(anchor)
    anchor.to_csv(out / 'common_bins.tsv', sep='\t')
    records, max_error = [], 0
    for sid, frame in tables.items():
        for domain, t in [('original', frame), ('shared_genomic_bins', frame.loc[frame.BinID.isin(common)])]:
            x, y, event = t.Prediction.to_numpy(), t.GT_Score.to_numpy(), t.GT_Event.to_numpy()
            values = {'PCC': float(pearsonr(x, y).statistic),
                      'Gain_AUC': float(roc_auc_score(event == 1, x)),
                      'Loss_AUC': float(roc_auc_score(event == -1, -x))}
            independent = {'PCC': float(np.corrcoef(x, y)[0, 1]),
                           'Gain_AUC': rank_auc(event == 1, x), 'Loss_AUC': rank_auc(event == -1, -x)}
            error = max(abs(values[k] - independent[k]) for k in values)
            assert error < 1e-10
            max_error = max(error, max_error)
            if domain == 'original':
                if sid == 'P6_rep1':
                    expected = {r['Metric']: r['Value'] for r in saved6['scores'] if r['Method'] == 'CopyKAT'}
                else:
                    expected = next(r for r in saved2['scores'] if r['section_id'] == sid.replace('P2_', 'P2_ST_') and r['population'] == 'AllTissue' and r['domain'] == 'section_retained_domain')
                assert max(abs(values[k] - expected[k]) for k in values) < 1e-9
            else:
                t.to_csv(out / f'{sid}.shared_aligned.tsv', sep='\t', index=False)
            records.append({'section': sid, 'domain': domain, 'bins': len(t),
                            'gain_bins': int((event == 1).sum()), 'loss_bins': int((event == -1).sum()),
                            'neutral_bins': int((event == 0).sum()), **values})
    scores = pd.DataFrame(records)
    scores.to_csv(out / 'scores.tsv', sep='\t', index=False)
    dna = {}
    for patient in ('P2', 'P6'):
        path = ROOT / f'data/st_cnabench/truth/{patient}_facets/{patient}_tumor_vs_{patient}_normal.vcf'
        header, segments = {}, []
        for line in path.read_text().splitlines():
            if line.startswith('##') and '=' in line:
                key, value = line[2:].split('=', 1)
                if key in ('purity', 'ploidy', 'dipLogR', 'emflags'):
                    header[key] = value
            elif line and not line.startswith('#'):
                f = line.split('\t')
                info = dict(x.split('=', 1) for x in f[7].split(';') if '=' in x)
                segments.append(int(info['TCN_EM']))
        dna[patient] = {'vcf_sha256': sha256(path), 'header': header, 'segments': len(segments),
                        'zero_copy_segments': segments.count(0)}
    result = {'status': 'completed', 'scores': records, 'shared_bins': len(common), 'sources': evidence,
              'DNA_reference': dna, 'original_scores_reproduced': True,
              'independent_metric_check_max_error': max_error, 'inference_reruns': 0,
              'limitations': ['Shared bins do not harmonize within-bin genes, populations, platform, normal reference or DNA reliability.',
                             'P6 rep1 only; P2 three sections are one patient, not three independent patients.',
                             'AUC is ranking performance against estimated DNA states, not accuracy percent.']}
    write_json(out / 'result.json', result)
    (out / 'compare_copykat_p2_p6.used.py').write_bytes(Path(__file__).read_bytes())
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.5), layout='constrained')
    for ax, metric in zip(axes, ['PCC', 'Gain_AUC', 'Loss_AUC']):
        for i, (domain, color, marker) in enumerate([('original', '#2166ac', 'o'), ('shared_genomic_bins', '#d6604d', 'D')]):
            subset = scores.loc[scores.domain == domain]
            ax.plot(np.arange(4) + (i - .5) * .16, subset[metric], linestyle='', marker=marker,
                    color=color, label='Original domain' if i == 0 else f'Shared {len(common):,} bins')
        ax.axhline(0 if metric == 'PCC' else .5, color='gray', linestyle='--', linewidth=1)
        ax.set_xticks(range(4), ['P6 r1', 'P2 r1', 'P2 r2', 'P2 r3'])
        ax.set_ylim(-.45 if metric == 'PCC' else 0, 1)
        ax.set_title(metric.replace('_', ' '))
        ax.spines[['top', 'right']].set_visible(False)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='outside lower center', ncol=2, frameon=False)
    fig.suptitle('CopyKAT: P6 vs P2\nEach patient compared with its own FACETS reference', fontsize=13)
    fig.savefig(out / 'comparison.png', dpi=180)
    fig.savefig(out / 'comparison.pdf')
    print(scores.to_string(index=False))
    print(json.dumps({'shared_bins': len(common), 'DNA': dna, 'audit_max_error': max_error}))


if __name__ == '__main__':
    main()
