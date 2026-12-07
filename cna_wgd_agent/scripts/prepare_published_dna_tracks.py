"""Preserve six published DNA-reference tracks and imported method figure signals."""
import importlib
import json
from pathlib import Path
import re

from bioalgo.benchmark_published_dna import ARCHIVE_SHA, CASES, published_table, source_profiles
from bioalgo.real_benchmark import upstream
from bioalgo.util import sha256, write_json

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data/st_cnabench/references/published_dna_figures'


def main():
    upstream(ROOT)
    bins = importlib.import_module('st_cnabench.evaluate.utils.genomics').generate_ref_bins(bin_size=100000)
    bins['Chromosome'] = bins['Chromosome'].astype(str)
    OUT.mkdir(parents=True, exist_ok=False)
    cases = []
    for dataset, (filename, patient, normal) in CASES.items():
        raw, record = published_table(ROOT, filename)
        if normal and set(raw['dataset']) != {dataset}:
            raise ValueError('Normal figure sample identity changed')
        frames = source_profiles(raw, bins)
        gt = frames.pop('GT')
        if normal and not (gt['Signal'] == 0).all():
            raise ValueError('Published normal DNA reference contains nonzero signal')
        folder = OUT / dataset
        folder.mkdir()
        gt.to_csv(folder / 'reference.tsv', sep='\t', index=False)
        meta = {'dataset_id': dataset, 'patient_id': patient,
            'kind': 'published_normal_tissue_reference' if normal else 'published_bulk_dna_zscore',
            'genome_build': 'GRCh38', 'interval_convention': '0-based-half-open', 'bin_size': 100000,
            'reference': 'reference.tsv', 'sha256': sha256(folder / 'reference.tsv'),
            'source_table': filename, 'source_table_sha256': record['sha256'], 'source_archive_sha256': ARCHIVE_SHA,
            'paper_doi': '10.1038/s41467-026-77500-5', 'source_track': 'GT, CNA',
            'n_bins': len(gt), 'reference_units': 'published_zscore',
            'reference_derivation': 'Author-reported matched bulk-WES CNA signal transformed for the figure',
            'is_original_facets': False, 'spot_level_truth': False, 'wgd_truth_available': False,
            'scope': 'Published subset of shared genomic bins; not a full raw DNA reconstruction',
            'permitted_task': 'normal_diploid_rmse' if normal else 'published_dna_correlation',
            'limitations': ['Copy-state integers and event labels cannot be reconstructed from standardized signals.',
                'These reference bins are already selected by the published method comparison.',
                'No expression input, spot-level label or candidate execution is supplied by this figure table.']}
        if normal:
            meta.update(expected_log2_baseline=0.0,
                normal_evidence='Paper Methods false-positive CNA evaluation: no detectable orthogonal DNA CNA events; pathologically normal section',
                rmse_input_requirement='Unstandardized log2 candidate signal; the imported figure method tracks are ineligible')
        write_json(folder / 'reference.json', meta)
        methods = {}
        for display, frame in frames.items():
            method = re.sub(r'[^A-Za-z0-9]+', '_', display).strip('_')
            if method in methods:
                raise ValueError('Ambiguous method ID normalization')
            dest = folder / method
            dest.mkdir()
            frame.rename(columns={'Signal': 'CN_Score'}).to_csv(dest / 'profile.tsv', sep='\t', index=False)
            profile = {'dataset_id': dataset, 'patient_id': patient, 'section_id': dataset,
                'genome_build': 'GRCh38', 'interval_convention': '0-based-half-open',
                'profile': 'profile.tsv', 'sha256': sha256(dest / 'profile.tsv'),
                'signal_units': 'zscore_of_log2_relative_expression', 'prediction_origin': 'published_figure_zscore',
                'source_method_display': display, 'reported_method_display': display.replace(' (cna)', ' (cnv)'),
                'source_table': filename, 'source_table_sha256': record['sha256'],
                'locally_executed': False, 'n_bins': len(frame)}
            write_json(dest / 'profile.json', profile)
            methods[method] = str((dest / 'profile.json').relative_to(ROOT))
        cases.append({'dataset_id': dataset, 'normal': normal, 'reference': str((folder / 'reference.json').relative_to(ROOT)),
                      'reference_sha256': sha256(folder / 'reference.json'), 'n_bins': len(gt), 'published_profiles': methods})
        print(json.dumps({'dataset': dataset, 'bins': len(gt), 'imported_methods': len(methods), 'normal': normal}), flush=True)
    write_json(OUT / 'catalog.json', {'status': 'verified', 'cases': cases,
        'source_archive_sha256': ARCHIVE_SHA, 'scope': 'Published reference and prediction tracks only; no method was executed locally'})


if __name__ == '__main__':
    main()
