"""Audit every planned SPATCH application and RNA-proxy score in a terminal batch."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import pandas as pd

from audit_p6_dna_mapping import overlap_map, rank_auc
from bioalgo.benchmark_rna_proxy import checked_spatch_pairing
from bioalgo.util import read_json, sha256, stable_hash, write_json


def checked(path, digest):
    path = Path(path)
    if sha256(path) != digest:
        raise ValueError('Artifact changed: ' + str(path))
    return read_json(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    source, out = args.run.resolve(), args.output.resolve()
    if out.exists():
        raise FileExistsError('Fresh summary directory required')
    result = read_json(source / 'result.json')
    frozen, panel = read_json(source / 'protocol.json'), read_json(source / 'candidates.json')
    if result['status'] == 'running' or len(result['applications']) != result['planned_pairs']:
        raise ValueError('Only a terminal fully accounted batch can be summarized')
    if stable_hash(frozen) != result['protocol_sha256'] or stable_hash(panel) != result['candidate_panel_sha256']:
        raise ValueError('Frozen panel hash mismatch')
    cases = {r['id']: r for r in frozen['protocol']['datasets']}
    methods = [r['id'] for r in panel]
    if set(cases) != {r['id'] for r in result['datasets']}:
        raise ValueError('Planned dataset disappeared')
    if Counter((r['dataset'], r['method']) for r in result['applications']) != Counter((d, m) for d in cases for m in methods):
        raise ValueError('Method/input denominator changed')
    applications, tasks, values, resources, audit = [], [], [], [], []
    for row in result['applications']:
        app = checked(row['application'], row['application_sha256'])
        record = {key: row[key] for key in ('dataset', 'method', 'status')}
        record.update(candidate_sha256=app['candidate_sha256'], origin=app['candidate_origin'],
                      reason=row.get('reason'), api_calls=app['api_calls'])
        if row['profile_available']:
            path = Path(row['application']).parent / 'profile/profile.json'
            meta = read_json(path)
            if sha256(path.parent / meta['profile']) != meta['sha256']:
                raise ValueError('Profile table changed')
            pairing = checked_spatch_pairing(root, meta)
            record.update(platform=pairing['platform'], resolution=pairing['resolution'],
                          input_observations=meta['retention_gate']['input_observations'],
                          retained_observations=meta['retention_gate']['retained_observations'],
                          input_genes=meta['genes_total'], exported_genes=meta['genes_retained'],
                          observation_sha256=pairing['observation_manifest_sha256'])
        applications.append(record)
    for case in result['datasets']:
        path = Path(case['suite'])
        suite = checked(path, case['suite_sha256'])
        if sorted(r['task'] for r in suite['evaluations']) != sorted(frozen['protocol']['required_tasks']):
            raise ValueError('Task denominator changed')
        for row in suite['evaluations']:
            tasks.append({'dataset': case['id'], 'task': row['task'], 'status': row['status'], 'reason': row.get('reason')})
            if not row.get('result'):
                continue
            report_path = path.parent / row['result']
            report = checked(report_path, row['result_sha256'])
            if row['task'] == 'computational_efficiency':
                resources.extend(dict(v, dataset=case['id']) for v in report['measurements'])
            if row['task'] != 'rna_proxy_profile' or report['status'] != 'completed':
                continue
            aligned = pd.read_csv(report_path.parent / 'aligned_rna_consensus.tsv', sep='\t',
                                  dtype={'Chromosome': str}, float_precision='round_trip')
            ref_path = Path(next(v['truth'] for v in cases[case['id']]['evaluations'] if v['task'] == 'rna_proxy_profile'))
            ref = checked(ref_path, report['reference_manifest_sha256'])
            table = ref_path.parent / ref['reference']
            if sha256(table) != ref['sha256']:
                raise ValueError('RNA reference changed')
            consensus = pd.read_csv(table, sep='\t', dtype={'Chromosome': str})
            joined = aligned[['Chromosome', 'Start', 'End']].merge(consensus, on=['Chromosome', 'Start', 'End'],
                                                                how='left', validate='one_to_one')
            gt = joined.Consensus_Call.to_numpy(float)
            if not np.isfinite(gt).all() or not np.array_equal(gt, aligned.GT_Score) or not np.array_equal(gt, aligned.GT_Event):
                raise ValueError('RNA reference alignment changed')
            if len(aligned) != report['common_bins'] or len(consensus) != report['reference_bins']:
                raise ValueError('RNA reference coverage count differs')
            for method, meta in report['profiles'].items():
                profile = source / case['id'] / method / 'profile/profile.tsv'
                if sha256(profile) != meta['sha256']:
                    raise ValueError('Scored profile differs from recorded profile')
                frame = pd.read_csv(profile, sep='\t', dtype={'Chromosome': str}, float_precision='round_trip')
                pred = overlap_map(frame, aligned, 'CN_Score')
                mapping_error = float(np.max(np.abs(pred - aligned[method + '_CN_Score'])))
                if mapping_error > 1e-12:
                    raise ValueError('Independent prediction interval mapping differs')
                recomputed = {'PCC': float(np.corrcoef(gt, pred)[0, 1]),
                    'Spearman_CC': float(np.corrcoef(pd.Series(gt).rank(), pd.Series(pred).rank())[0, 1]),
                    'Gain_AUC': rank_auc(gt == 1, pred), 'Loss_AUC': rank_auc(gt == -1, -pred)}
                selected = {v['Metric']: v['Value'] for v in report['metrics'] if v['Method'] == method}
                for metric, value in recomputed.items():
                    if value is None or not np.isfinite(value) or abs(value - selected[metric]) > 1e-9:
                        raise ValueError('Independent RNA statistic differs or is undefined')
                    audit.append({'dataset': case['id'], 'method': method, 'metric': metric,
                                  'independent': value, 'recorded': selected[metric],
                                  'absolute_error': abs(value - selected[metric]), 'mapping_error': mapping_error})
                values.append({'dataset': case['id'], 'method': method, 'common_bins': report['common_bins'],
                               'reference_bins': report['reference_bins'], 'coverage': report['common_reference_coverage'],
                               **{k: selected[k] for k in ('PCC', 'Spearman_CC', 'Gain_AUC', 'Loss_AUC', 'Max_Macro_F1')}})
    out.mkdir(parents=True)
    for name, rows in [('applications', applications), ('task_coverage', tasks), ('metrics', values),
                       ('resources', resources), ('independent_checks', audit)]:
        pd.DataFrame(rows).to_csv(out / (name + '.tsv'), sep='\t', index=False)
    summary = {'status': result['status'], 'source_result_sha256': sha256(source / 'result.json'),
               'datasets': len(cases), 'planned_pairs': result['planned_pairs'],
               'application_states': dict(Counter(r['status'] for r in applications)),
               'task_states': dict(Counter(r['status'] for r in tasks)), 'declared_tasks': len(tasks),
               'independent_statistic_checks': len(audit),
               'max_statistic_error': max((v['absolute_error'] for v in audit), default=None),
               'max_mapping_error': max((v['mapping_error'] for v in audit), default=None),
               'api_calls': result['api_calls'], 'independent_dna_accuracy_established': False,
               'scope': 'Complete declared batch only; RNA-consensus comparison of engineering baselines, not locally executed published callers or newly generated algorithms',
               'limitations': ['Exact paper ROI membership is unavailable; these are full-tissue views.',
                              'Independent audit checks reference alignment, interval mapping, correlations and AUC, not oracle F1 or focal subsets.',
                              'Different technologies have different assayed genes and common intervals; no overall technology/algorithm rank is inferred.',
                              'Single-run resource values include filesystem I/O; storage policy is recorded in the source scope, and no robust timing superiority is claimed.',
                              'Other resolutions remain in the full parent protocol; this batch does not replace them.']}
    write_json(out / 'result.json', summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
