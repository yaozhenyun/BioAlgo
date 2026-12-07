#!/usr/bin/env python3
"""Plot existing frozen P2/P6 baselines and DNA references; never run inference."""
import argparse
from pathlib import Path

from bioalgo.copykat_real import checked_domain
from bioalgo.copykat_real_suite import load_real_suite
from bioalgo.round_visualization import render_round_report
from bioalgo.util import read_json, write_json, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path, help='Fresh report directory')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    suite = load_real_suite(root, 'configs/real_benchmark_p2_p6_suite.json')
    patients = {row['id']: row for row in suite['patients']}
    cases = []
    for section in suite['sections']:
        domain_path, domain = checked_domain(section['domain'])
        cases.append({'id': section['id'] + '-fixed-CopyKAT', 'status': 'baseline_only_no_candidate',
            'observation_manifest': section['observation'], 'baseline': domain['baseline_manifest'],
            'aligned_cn_tsv': str(domain_path.parent / 'baseline_bins.tsv'), 'metrics': domain,
            'description': 'Existing frozen official CopyKAT output. ' + patients[section['patient_id']]['scope'] +
                ' The H&E is acquisition context; this report does not claim that CopyKAT used the image.'})
    for patient in suite['patients']:
        path = Path(patient['frozen_manifest'])
        metadata = read_json(path)
        cases.append({'id': patient['id'] + '-patient-fixed-CopyKAT', 'status': 'baseline_only_no_candidate',
            'patient_aggregate': True, 'aligned_cn_tsv': str(path.parent / 'baseline_bins.tsv'),
            'metrics': metadata, 'description': metadata['scope']})
    report = render_round_report(args.output, candidate_id='FROZEN-COPYKAT-BASELINES-ONLY-NO-NEW-ALGORITHM',
        real_cases=cases, qualification_status='existing_baseline_overview_only_no_candidate_run')
    write_json(args.output.parent / (args.output.name + '-provenance.json'), {
        'report': report['index_html'], 'manifest_sha256': report['manifest_sha256'],
        'suite_manifest_sha256': sha256(suite['manifest']), 'inference_runs': 0,
        'scope': 'Read-only rendering of the already-frozen official CopyKAT matrices and bulk DNA references. '
                 'P2 three sections are one patient; P2 bulk FACETS remains provisional.'})
    print(report['index_html'])


if __name__ == '__main__':
    main()
