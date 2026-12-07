"""Small, verified DNA references from publisher Source Data; no raw downloads."""
import argparse
import importlib
import json
from pathlib import Path
import re

from bioalgo.benchmark_published_clones import DATASET, PATIENT, HASHES, published_clone_profiles
from bioalgo.benchmark_published_dna import ARCHIVE_SHA
from bioalgo.benchmark_published_loh import CASES, TABLE, TABLE_SHA, published_loh_profiles
from bioalgo.benchmark_clone_profiles import _read_profile
from bioalgo.real_benchmark import upstream
from bioalgo.util import sha256, write_json

ROOT = Path(__file__).resolve().parents[1]


def save(folder, frame, meta, artifact):
    folder.mkdir(parents=True, exist_ok=False)
    frame.to_csv(folder / 'profile.tsv', sep='\t', index=False)
    meta.update({artifact: 'profile.tsv', 'sha256': sha256(folder / 'profile.tsv')})
    write_json(folder / 'profile.json', meta)
    return str((folder / 'profile.json').relative_to(ROOT))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=ROOT / 'data/st_cnabench/references/published_clone_loh_figures_v2')
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    upstream(ROOT)
    bins = importlib.import_module('st_cnabench.evaluate.utils.genomics').generate_ref_bins(bin_size=100000)
    bins['Chromosome'] = bins.Chromosome.astype(str)
    common = {'genome_build': 'GRCh38', 'interval_convention': '0-based-half-open',
        'paper_doi': '10.1038/s41467-026-77500-5', 'source_archive_sha256': ARCHIVE_SHA,
        'bin_size': 100000, 'locally_executed': False, 'spot_level_truth': False, 'wgd_truth_available': False}
    cases = []
    for dataset, patient in CASES.items():
        profiles = published_loh_profiles(ROOT, dataset, bins)
        methods = {}
        truth = None
        for method, frame in profiles.items():
            name = re.sub('[^A-Za-z0-9]+', '-', method).strip('-')
            meta = dict(common, dataset_id=dataset, patient_id=patient, section_id=dataset,
                event_definition='TCN=2 and LCN=0', source_table=TABLE, source_table_sha256=TABLE_SHA,
                n_bins=len(frame), source_method_display=method,
                signal_units='cn_loh_probability_or_fraction',
                scope='Published genomic-bin subset; no original VCF or per-spot truth reconstructed')
            if method == 'GT':
                meta.update(truth_kind='published_dna_cn_loh_bins', dna_assay='Matched bulk WES',
                    reference_derivation='Paper Supplementary Figure 6b: DNA FACETS TCN=2 and LCN=0')
            else:
                meta.update(prediction_origin='published_figure_cn_loh',
                    allele_evidence='Author-reported allele-aware method output in Supplementary Figure 6b; raw allele reads unavailable here')
            path = save(out / dataset / name, frame, meta, 'loh_profile')
            if method == 'GT':
                truth = path
            else:
                methods[name] = path
        cases.append({'dataset_id': dataset, 'task': 'published_cn_loh', 'reference': truth,
            'reference_sha256': sha256(ROOT / truth), 'published_profiles': methods,
            'n_bins': len(profiles['GT'])})
    profiles, crosscheck = published_clone_profiles(ROOT, bins)
    methods = {}
    truth = None
    for method, frame in profiles.items():
        name = re.sub('[^A-Za-z0-9]+', '-', method).strip('-')
        meta = dict(common, dataset_id=DATASET, patient_id=PATIENT,
            clone_definition='Published Figure 4a clone IDs; GT_2 = Clone A, GT_3 = Clone B in Figure 4b',
            binning_provenance='Exact Figure 4a coordinates matched to pinned hg38 100kb bins; GT crosschecked against Figure 4b segments',
            source_tables=HASHES, source_method_display=method,
            n_bins=int(frame.BinID.nunique()), n_clones=int(frame.Clone_ID.nunique()),
            signal_units='log2_copy_ratio' if method == 'GT' else 'paper_harmonized_cna_signal',
            scope='Published comparison subset, not original unfiltered RNA beads',
            original_bead_label_mapping_available=False,
            limitations=['Patient ID is scoped to this published case; original deposited bead labels are not equated to figure clone IDs.',
                'No RNA counts or spot assignments are supplied by these genomic profiles.'])
        if method == 'GT':
            meta.update(truth_kind='independent_dna_clone_profiles', dna_assay='Slide-DNA-seq',
                pairing_source='Paper Methods CRC paired adjacent sections; Figure 4a and 4b independent source table crosscheck',
                copy_ratio_baseline='Normal Slide-DNA cluster as diploid reference; RPM-normalized log ratio and HMM segment means',
                normal_clone_ids=[], published_reference_type='crc_figure_4a')
        else:
            meta.update(prediction_origin='published_figure_clonal_profile',
                signal_definition='Author-harmonized centered CNA outputs; depending on caller these represent log2 signals or discrete CNA events, not uniformly RNA log ratios')
        path = save(out / DATASET / name, frame, meta, 'clone_profiles')
        _read_profile(ROOT / path, truth=method == 'GT')
        if method == 'GT':
            truth = path
        else:
            methods[name] = path
    cases.append({'dataset_id': DATASET, 'task': 'subclone_genomic_profile', 'reference': truth,
        'reference_sha256': sha256(ROOT / truth), 'published_profiles': methods, 'n_bins': 10213, 'n_truth_clones': 2})
    write_json(out / 'crc_crosscheck.json', {'status': 'verified', 'source_tables': HASHES,
        'checks': crosscheck, 'tolerance': 1e-12, 'missing_bin_imputation': False})
    catalog = {'status': 'verified', 'source_archive_sha256': ARCHIVE_SHA, 'cases': cases,
        'crc_crosscheck_sha256': sha256(out / 'crc_crosscheck.json'),
        'scope': 'Published reference and prediction tracks only; no caller executed locally'}
    write_json(out / 'catalog.json', catalog)
    print(json.dumps({'status': 'verified', 'cases': len(cases), 'crosscheck': crosscheck}), flush=True)


if __name__ == '__main__':
    main()
