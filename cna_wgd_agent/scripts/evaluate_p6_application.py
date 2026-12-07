"""Connect a measured real P6 application to an explicit task-complete suite plan."""
import argparse
import json
from pathlib import Path
import shutil

from bioalgo.benchmark_suite import run_suite
from bioalgo.datasets import BENCH_COMMIT
from bioalgo.real_benchmark import export_profile, file_hash
from bioalgo.util import write_json

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--application', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    application = args.application.resolve()
    run = json.loads((application / 'application.json').read_text())
    observation = ROOT / 'data/P6_vis_rep1/prepared/manifest.json'
    if run['status'] != 'completed' or file_hash(observation) != run['observation_manifest_sha256']:
        raise ValueError('Completed application with exact P6 observation provenance required')
    measurement = application / 'measurement/measurement.json'
    if not measurement.exists() or json.loads(measurement.read_text())['dataset_id'] != 'P6_vis_rep1':
        raise ValueError('Missing matching P6 resource measurement')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    profile = export_profile(observation, application / 'prediction/manifest.json', output / 'profile',
                             patient_id='P6', section_id='P6_vis_rep1')
    truth_root = ROOT / 'data/st_cnabench/P6_complete'
    vcf_relative = 'P6_vis/GT/WES_CNV_FACETS/P6_tumor_vs_P6_normal.vcf'
    acquisition = json.loads((truth_root / 'acquisition.json').read_text())
    acquired = acquisition.get('files', {}).get(vcf_relative)
    cna = {'id': 'p6-cna-profile', 'task': 'cna_profile',
           'unavailable_reason': 'Official paired P6 FACETS VCF has not been acquired; relative RNA profile is exported but cannot be DNA-scored.'}
    if acquired:
        vcf = truth_root / 'raw' / vcf_relative
        if file_hash(vcf) != acquired['sha256']:
            raise ValueError('P6 truth acquisition hash mismatch')
        folder = output / 'truth'
        folder.mkdir()
        shutil.copyfile(vcf, folder / vcf.name)
        config = ROOT / 'external' / ('ST-CNABench-' + BENCH_COMMIT) / 'configs/examples/cscc_demo/data.yaml'
        upstream = json.loads((ROOT / 'data/st_cnabench/upstream.json').read_text())
        config_sha = next(x['sha256'] for x in upstream['files'] if x['path'] == 'configs/examples/cscc_demo/data.yaml')
        if file_hash(config) != config_sha:
            raise ValueError('Pinned pairing configuration changed')
        write_json(folder / 'truth.json', {'kind': 'matched_bulk_dna', 'dataset_id': 'P6_vis_rep1',
            'patient_id': 'P6', 'genome_build': 'GRCh38', 'interval_convention': '1-based-inclusive',
            'facets_vcf': vcf.name, 'sha256': acquired['sha256'],
            'pairing_source': f'Pinned ST-CNABench {BENCH_COMMIT} configs/examples/cscc_demo/data.yaml cna_gt',
            'pairing_configuration_sha256': config_sha})
        cna = {'id': 'p6-cna-profile', 'task': 'cna_profile', 'inputs': {'FrozenCandidate': 'profile/profile.json'}, 'truth': 'truth/truth.json'}
    entries = [cna, {'id': 'p6-efficiency', 'task': 'computational_efficiency',
                      'inputs': {'FrozenCandidate': str(measurement)}}]
    missing = {
        'cn_loh': 'Frozen relative-RNA candidate supplies no allele-aware CN-LOH predictions.',
        'tumor_normal': 'No independent tumor-normal truth acquired; marker/SPACET reference labels cannot serve as truth.',
        'subclone_detection_in_slice': 'No independent spot clone truth and no candidate clone assignments.',
        'subclone_genomic_profile': 'Candidate supplies no clone CNA profiles; matched bulk DNA is not independent clone-resolved truth.',
        'segmentation_accuracy': 'Candidate supplies per-gene relative signals without called segments; matched FACETS truth is also not yet acquired.',
        'subclone_detection_organ': 'Single section application; no cross-section clone assignments or independent matching truth.',
        'clonal_evolution': 'Candidate supplies no clone CNA profiles; no evolutionary tree can be inferred.',
        'cna_resolution': 'Candidate supplies per-gene relative signal, not called event boundaries; genes are not substituted for segments.'}
    for task, reason in missing.items():
        entries.append({'id': 'p6-' + task.replace('_', '-'), 'task': task,
                        'unavailable_kind': 'blocked' if task == 'tumor_normal' else 'unsupported', 'unavailable_reason': reason})
    plan = output / 'suite.json'
    write_json(plan, {'schema_version': '1.0', 'required_tasks': [entry['task'] for entry in entries], 'evaluations': entries})
    result = run_suite(ROOT, plan, output / 'suite')
    print(json.dumps({'status': result['status'], 'counts': result['counts'],
                      'profile_genes': profile['genes_retained'], 'profile_spots': profile['spots_eligible'],
                      'report': str(output / 'suite/result.json')}))
    return 0 if result['status'] == 'completed' else 2


if __name__ == '__main__':
    raise SystemExit(main())
