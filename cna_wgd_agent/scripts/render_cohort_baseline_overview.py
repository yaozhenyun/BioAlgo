"""Render frozen real CopyKAT evidence, without executing any candidate or LLM."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from bioalgo.copykat_real import checked_domain
from bioalgo.copykat_real_suite import load_real_suite
from bioalgo.round_visualization import render_round_report
from bioalgo.util import read_json, sha256, write_json


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', default='configs/real_benchmark_p2_p5_p6_p9_suite.json')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError('Fresh overview destination required')
    suite = load_real_suite(ROOT, args.suite)
    cases = []
    patients = {p['id']: p for p in suite['patients']}
    for section in suite['sections']:
        _, domain = checked_domain(section['domain'])
        patient = patients[section['patient_id']]
        description = patient['scientific_status'] + '. ' + patient['scope']
        cases.append(dict(id=section['id'], patient_id=section['patient_id'],
            observation_manifest=section['observation'], baseline=domain['baseline_manifest'],
            aligned_cn_tsv=str(Path(section['domain']).parent / 'baseline_bins.tsv'),
            metrics=domain, status='baseline_only_no_candidate', description=description))
    for patient in suite['patients']:
        frozen = Path(patient['frozen_manifest'])
        cases.append(dict(id=patient['id']+'-patient-aggregate', patient_id=patient['id'],
            patient_aggregate=True, aligned_cn_tsv=str(frozen.parent / 'baseline_bins.tsv'),
            metrics=read_json(frozen), status='baseline_only_no_candidate',
            description=patient['scientific_status'] + '. ' + patient['scope']))
    report = render_round_report(output, candidate_id='Frozen-CopyKAT-four-patient-baseline-only',
        real_cases=cases, qualification_status='baseline_only_no_candidate')
    write_json(output / 'provenance.json', dict(suite_sha256=sha256(suite['manifest']),
        inference_launched=False, model_calls=0, case_count=len(cases), report=report))
    print(report['index_html'], flush=True)
