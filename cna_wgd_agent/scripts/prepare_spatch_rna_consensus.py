"""Preserve the published scRNA consensus as an RNA proxy, never DNA truth."""
import importlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from bioalgo.real_benchmark import upstream
from bioalgo.util import sha256, write_json

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'data/st_cnabench/paper_assets/source_tables'
OUT = ROOT / 'data/st_cnabench/references/SPATCH_COAD_published_scrna_consensus'
MAIN = 'Supplementary_Figure_11e_scRNA_consensus_gt_components.tsv'
DISPLAY = 'Supplementary_Figure_12d_VisiumHD_bin16_bin32_methodpaired_karyogram.tsv'
LABELS = {-1: 'loss', 0: 'neutral_or_uncertain', 1: 'gain'}


def consensus_table(frame, bins):
    selected = frame.loc[frame['component'] == 'consensus_gt_z1p0'].copy()
    if selected.empty:
        raise ValueError('Published consensus component is absent')
    selected = selected.rename(columns={'bin_id': 'BinID', 'chromosome': 'Chromosome',
        'start': 'Start', 'end': 'End', 'consensus_call': 'Consensus_Call', 'consensus_label': 'Consensus_Label'})
    selected = selected[['Chromosome', 'Start', 'End', 'BinID', 'Consensus_Call', 'Consensus_Label']]
    selected['Chromosome'] = selected['Chromosome'].astype(str)
    for field in ('Start', 'End', 'Consensus_Call'):
        numeric = pd.to_numeric(selected[field], errors='raise')
        if not np.isfinite(numeric).all() or not np.equal(numeric, np.floor(numeric)).all():
            raise ValueError('Noninteger or nonfinite published consensus value')
        selected[field] = numeric.astype(np.int64)
    if selected['BinID'].duplicated().any() or not selected['Consensus_Call'].isin(LABELS).all():
        raise ValueError('Duplicate bins or unsupported consensus states')
    if not (selected['Consensus_Call'].map(LABELS) == selected['Consensus_Label']).all():
        raise ValueError('Published consensus state/label disagreement')
    joined = selected.merge(bins, on='BinID', how='left', suffixes=('', '_reference'), validate='one_to_one')
    for field in ('Chromosome', 'Start', 'End'):
        if not (joined[field] == joined[field + '_reference']).all():
            raise ValueError('Consensus coordinates do not match pinned hg38 bins')
    return selected.reset_index(drop=True)


def verify_display(reference, display):
    shown = display.loc[display['component'] == 'consensus_gt'].copy()
    if shown.empty or shown['bin_id'].duplicated().any():
        raise ValueError('Nonempty unique display consensus required')
    joined = shown.merge(reference, left_on='bin_id', right_on='BinID', how='left', validate='one_to_one')
    for source, canonical in [('chromosome', 'Chromosome'), ('start', 'Start'), ('end', 'End')]:
        left = joined[source].astype(str) if source == 'chromosome' else pd.to_numeric(joined[source])
        if not (left == joined[canonical]).all():
            raise ValueError('Display/reference coordinate disagreement')
    if not np.array_equal(pd.to_numeric(joined['value']), joined['Consensus_Call'] * 4):
        raise ValueError('Display colors disagree with published consensus')
    return len(shown)


def main():
    catalog = json.loads((BASE / 'catalog.json').read_text())
    records = {r['file']: r for r in catalog['files']}
    for name in (MAIN, DISPLAY):
        if sha256(BASE / name) != records[name]['sha256']:
            raise ValueError('Verified publisher source table changed')
    upstream(ROOT)
    bins = importlib.import_module('st_cnabench.evaluate.utils.genomics').generate_ref_bins(bin_size=100000)
    bins['Chromosome'] = bins['Chromosome'].astype(str)
    raw = pd.read_csv(BASE / MAIN, sep='\t', dtype=str, keep_default_na=False)
    frame = consensus_table(raw, bins)
    display = pd.read_csv(BASE / DISPLAY, sep='\t', dtype=str, keep_default_na=False)
    n_display = verify_display(frame, display)
    OUT.mkdir(parents=True, exist_ok=False)
    path = OUT / 'consensus.tsv'
    frame.to_csv(path, sep='\t', index=False)
    result = {'kind': 'published_scrna_consensus', 'status': 'verified', 'reference': path.name,
        'sha256': sha256(path), 'source_case': 'SPATCH_COAD', 'paper_doi': '10.1038/s41467-026-77500-5',
        'source_archive_sha256': catalog['archive_sha256'], 'source_url': catalog['source_url'],
        'source_tables': {name: records[name]['sha256'] for name in (MAIN, DISPLAY)},
        'genome_build': 'GRCh38', 'interval_convention': '0-based-half-open', 'bin_size': 100000,
        'coordinate_provenance': 'Exact BinID/chromosome/start/end equality with pinned ST-CNABench hg38 reference bins; paper Methods unified GRCh38 annotation',
        'n_bins': len(frame), 'state_counts': {str(k): int(v) for k, v in frame['Consensus_Call'].value_counts().sort_index().items()},
        'state_labels': LABELS, 'neutral_or_uncertain_is_confirmed_diploid': False,
        'independent_dna_truth': False, 'wgd_truth_available': False,
        'source_component': 'consensus_gt_z1p0', 'signal_units': 'published_ternary_consensus_call',
        'display_crosscheck': {'bins': n_display, 'policy': 'Figure 12d display values equal 4 * Figure 11e calls on its subset; no missing bins imputed'},
        'limitations': ['RNA-derived method consensus can share errors with evaluated RNA methods.',
            'Code 0 explicitly combines neutral and uncertain; it is not confirmed diploid truth.',
            'No allele-specific, per-cell DNA or historical WGD truth is supplied.',
            'Reference applies to the source-study COAD case; unrelated patients must not be matched by ID renaming.',
            'Existing full-tissue extension differs from paper ROIs; results must disclose this scope.',
            'Exact voting implementation was not reconstructed; published consensus calls are used unchanged.']}
    write_json(OUT / 'reference.json', result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
