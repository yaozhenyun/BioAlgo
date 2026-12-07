"""Prepare small mm10 clone plot references without inventing raw copy ratios."""
import json
from pathlib import Path

from bioalgo.benchmark_clone_profiles import _read_profile
from bioalgo.benchmark_genomes import reference_bins
from bioalgo.benchmark_published_dna import ARCHIVE_SHA
from bioalgo.benchmark_published_mouse import DATASET, SUBJECT, TABLES, mouse_source_profiles
from bioalgo.real_benchmark import upstream
from bioalgo.util import sha256, write_json

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data/st_cnabench/references/published_mouse_clones'


def main():
    upstream(ROOT)
    bins, genome = reference_bins(ROOT, 'GRCm38')
    frames, sources = mouse_source_profiles(ROOT, bins)
    OUT.mkdir(parents=True, exist_ok=False)
    methods, truth = {}, None
    for name, frame in frames.items():
        method = name.replace('_', '-')
        folder = OUT / method
        folder.mkdir()
        frame.to_csv(folder / 'profile.tsv', sep='\t', index=False)
        meta = {'schema_version': '1.0', 'dataset_id': DATASET, 'patient_id': SUBJECT,
            'genome_build': 'GRCm38', 'interval_convention': '0-based-half-open',
            'clone_profiles': 'profile.tsv', 'sha256': sha256(folder / 'profile.tsv'),
            'clone_definition': 'Published Supplementary Figure 20 clone IDs; no original-bead or animal-ID remapping',
            'binning_provenance': 'Exact published coordinates joined to UCSC mm10 100kb bins',
            'signal_units': 'zscore_of_clone_cna_signal', 'source_method_display': name,
            'source_archive_sha256': ARCHIVE_SHA, 'paper_doi': '10.1038/s41467-026-77500-5',
            'source_tables': TABLES, 'genome_reference': genome, **sources[name],
            'normal_clone_ids': [], 'n_bins': int(frame.BinID.nunique()), 'n_clones': int(frame.Clone_ID.nunique()),
            'locally_executed': False, 'spatially_registered': False, 'wgd_truth_available': False,
            'limitations': ['Standardized figure signal does not recover raw log2 copy-ratio amplitude.',
                'Subject ID identifies the published case, not a reconstructed deposited animal identifier.',
                'No transferred spot-level ground truth for unregistered adjacent sections.']}
        if name == 'GT':
            meta.update(truth_kind='published_spatial_dna_clone_zscore', dna_assay='Slide-DNA-seq',
                pairing_source='Paper Methods auxiliary mouse liver metastasis; unregistered adjacent Slide-DNA-seq and Slide-seq v2 sections')
        else:
            meta.update(prediction_origin='published_mouse_clone_plot')
        path = write_json(folder / 'profile.json', meta)
        _read_profile(path, correlation_only=True)
        if name == 'GT':
            truth = path
        else:
            methods[method] = str(path.relative_to(ROOT))
    case = {'dataset_id': DATASET, 'reference': str(truth.relative_to(ROOT)), 'reference_sha256': sha256(truth),
        'task': 'published_mouse_clone_correlation', 'n_bins': 4842, 'n_truth_clones': 2, 'published_profiles': methods}
    write_json(OUT / 'catalog.json', {'status': 'verified', 'source_archive_sha256': ARCHIVE_SHA,
        'genome_reference': genome, 'cases': [case], 'scope': 'Standardized published clone profiles; no caller executed'})
    write_json(OUT / 'suite.json', {'schema_version': '1.0', 'required_tasks': [case['task']],
        'evaluations': [{'id': 'mouse-clone-correlation', 'task': case['task'], 'truth': str(truth),
            'inputs': {m: str(ROOT / p) for m, p in methods.items()}, 'parameters': {'minimum_coverage': 1.0}}]})
    print(json.dumps({'status': 'verified', 'reference_bins': 4842, 'truth_clones': 2, 'imported_methods': len(methods)}), flush=True)


if __name__ == '__main__':
    main()
