"""Replay frozen P2 section scores against the earlier measured report; no inference."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np
import pandas as pd
from bioalgo.copykat_real import checked_domain
from bioalgo.copykat_real_suite import load_real_suite, real_suite_readiness
from bioalgo.util import sha256, write_json


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', default='configs/real_benchmark_p2_p6_suite.json')
    parser.add_argument('--historical-scores', default='runs/copykat-p2-20261007-a4/dna-scoring-20261007-a1/scores.tsv')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    spec = load_real_suite(ROOT, args.suite)
    historical = ROOT / args.historical_scores
    scores = pd.read_csv(historical, sep='\t', float_precision='round_trip')
    comparisons = []
    for section in spec['sections']:
        if section['patient_id'] != 'P2':
            continue
        selected = scores.loc[(scores.section_id == section['id']) & (scores.population == 'AllTissue') &
                              (scores.domain == 'section_retained_domain')]
        if len(selected) != 1:
            raise ValueError('Missing historical section primary score')
        _, domain = checked_domain(section['domain'])
        old = selected.iloc[0]
        if old.bins != domain['bins']:
            raise ValueError('Historical P2 scored bins changed')
        errors = {metric: abs(float(old[metric]) - domain['CopyKAT'][metric]) for metric in ('PCC', 'Gain_AUC', 'Loss_AUC')}
        if not all(np.isfinite(x) and x < 1e-12 for x in errors.values()):
            raise ValueError('Historical P2 measured CopyKAT score changed')
        comparisons.append({'section_id': section['id'], 'bins': domain['bins'], 'metric_absolute_errors': errors})
    if len(comparisons) != 3:
        raise ValueError('Expected all three P2 historical sections')
    result = {'status': 'verified', 'inference_reruns': 0, 'historical_report_sha256': sha256(historical),
              'suite_sha256': sha256(ROOT / args.suite), 'comparisons': comparisons,
              'readiness': real_suite_readiness(ROOT, args.suite)}
    output = ROOT / args.output
    if output.exists():
        raise FileExistsError('Audit destination already exists')
    write_json(output, result)
    print(json.dumps(result, indent=2))
