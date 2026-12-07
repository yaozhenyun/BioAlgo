"""Independent overlap arithmetic for acquired P6 DNA and frozen RNA profiles."""
import argparse
import importlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from bioalgo.util import read_json, sha256, write_json
from bioalgo.real_benchmark import upstream


def overlap_map(source, bins, value, *, dominant=False):
    result = np.full(len(bins), np.nan)
    for chrom, target in bins.groupby('Chromosome', sort=False):
        records = source[source.Chromosome == chrom]
        for start in range(0, len(target), 128):
            chunk = target.iloc[start:start + 128]
            overlaps = np.maximum(0, np.minimum(chunk.End.to_numpy()[:, None], records.End.to_numpy()) -
                                  np.maximum(chunk.Start.to_numpy()[:, None], records.Start.to_numpy()))
            observed = overlaps > 0
            if not observed.any(axis=1).all():
                raise ValueError('Claimed common bin lacks source overlap')
            values = records[value].to_numpy(float)
            mapped = values[overlaps.argmax(axis=1)] if dominant else (observed @ values) / observed.sum(axis=1)
            result[chunk.index] = mapped
    return result


def rank_auc(labels, values):
    positives = int(labels.sum())
    negatives = len(labels) - positives
    if not positives or not negatives:
        return None
    ranks = pd.Series(values).rank(method='average').to_numpy()
    return float((ranks[labels].sum() - positives * (positives + 1) / 2) / (positives * negatives))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run, output = args.evaluation.resolve(), args.output.resolve()
    if output.exists():
        raise FileExistsError('Fresh audit directory required')
    report_path = run / 'suite/p6-cna-profile/result.json'
    report = read_json(report_path)
    spec = read_json(run / 'suite.json')
    cna = next(item for item in spec['evaluations'] if item['task'] == 'cna_profile')
    truth_path = Path(cna['truth'])
    truth = read_json(truth_path)
    vcf = truth_path.parent / truth['facets_vcf']
    if sha256(vcf) != truth['sha256']:
        raise ValueError('DNA source changed')
    rows, truth_bins = [], set()
    for line in vcf.read_text().splitlines():
        if not line or line.startswith('#'):
            continue
        f = line.split('\t')
        info = dict(item.split('=', 1) for item in f[7].split(';') if '=' in item)
        chrom, start, end, total = f[0].removeprefix('chr'), int(f[1]), int(info['END']), int(info['TCN_EM'])
        rows.append((chrom, start, end, np.log2(max(total, .1) / 2), int(np.sign(total - 2))))
        truth_bins.update((chrom, i) for i in range(start // report['bin_size'], (end - 1) // report['bin_size'] + 1))
    dna = pd.DataFrame(rows, columns=['Chromosome', 'Start', 'End', 'score', 'event'])
    # Share only the pinned reference domain, not the native mapping algorithm.
    # The native hg38 scoring grid includes autosomes only; FACETS also has X.
    upstream(Path(__file__).resolve().parents[1])
    sizes = importlib.import_module('st_cnabench.evaluate.utils.constants').CHR_SIZES_HG38
    domain = {(str(chrom), i) for chrom, length in sizes.items()
              for i in range((length + report['bin_size'] - 1) // report['bin_size'])}
    excluded_bins = truth_bins - domain
    truth_bins &= domain
    bins = pd.read_csv(report_path.parent / 'aligned_cn.tsv', sep='\t', dtype={'Chromosome': str}, float_precision='round_trip')
    expected_gt = overlap_map(dna, bins, 'score')
    expected_event = overlap_map(dna, bins, 'event', dominant=True)
    errors = {'GT_Score': float(np.max(np.abs(expected_gt - bins.GT_Score))),
              'GT_Event': float(np.max(np.abs(expected_event - bins.GT_Event)))}
    if len(truth_bins) != report['truth_bins'] or len(bins) != report['common_bins']:
        raise ValueError(f'Truth/shared coverage count differs: independent {len(truth_bins)}/{len(bins)}, '
                         f'reported {report["truth_bins"]}/{report["common_bins"]}')
    values, profiles = [], {}
    for method, path in cna['inputs'].items():
        path = Path(path)
        meta = read_json(path)
        table = path.parent / meta['profile']
        if sha256(table) != meta['sha256']:
            raise ValueError('Frozen RNA profile changed')
        frame = pd.read_csv(table, sep='\t', dtype={'Chromosome': str}, float_precision='round_trip')
        pred = overlap_map(frame, bins, 'CN_Score')
        errors[method] = float(np.max(np.abs(pred - bins[method + '_CN_Score'])))
        independent = {'PCC': float(np.corrcoef(expected_gt, pred)[0, 1]),
            'Spearman_CC': float(np.corrcoef(pd.Series(expected_gt).rank(), pd.Series(pred).rank())[0, 1]),
            'Gain_AUC': rank_auc(expected_event == 1, pred), 'Loss_AUC': rank_auc(expected_event == -1, -pred)}
        profiles[method] = {'profile_sha256': sha256(table), 'metrics': independent}
        for metric, value in independent.items():
            recorded = next(r['Value'] for r in report['metrics'] if r['Method'] == method and r['Metric'] == metric)
            error = abs(recorded - value)
            if error > 1e-9:
                raise ValueError('Independent statistic differs from saved native result')
            values.append({'method': method, 'metric': metric, 'recorded': recorded, 'independent': value, 'absolute_error': error})
    if max(errors.values()) > 1e-12:
        raise ValueError('Independent interval mapping differs')
    output.mkdir(parents=True)
    pd.DataFrame(values).to_csv(output / 'comparison.tsv', sep='\t', index=False)
    result = {'status': 'verified', 'native_report_sha256': sha256(report_path), 'source_vcf_sha256': sha256(vcf),
        'truth_bins': len(truth_bins), 'common_bins': len(bins), 'mapping_max_absolute_errors': errors,
        'reference_chromosomes': list(sizes),
        'source_bins_outside_reference': {chrom: sum(c == chrom for c, _ in excluded_bins)
                                          for chrom in sorted({c for c, _ in excluded_bins})},
        'metrics_checked': len(values), 'max_metric_error': max(v['absolute_error'] for v in values),
        'profiles': profiles, 'scope': 'Independent direct interval overlap, correlation and rank-AUC arithmetic; not a reproduction of the oracle F1 sweep or focal subset metrics',
        'coordinate_policy': 'Audits the pinned native CNA POS-as-start convention; no boundary correction'}
    write_json(output / 'result.json', result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
