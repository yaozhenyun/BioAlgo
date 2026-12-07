"""Normalize original human colon RNA beads' provided DNA-cluster assignments.

No expression-derived Seurat/watershed labels are used as truth. This retains
original adjacent-section registration limitations and does not reconstruct a
missing transformation or pretend the original hg19 data use GRCh38.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from bioalgo.real_benchmark import file_hash
from bioalgo.util import write_json

ROOT = Path(__file__).resolve().parents[1]


def native_rna_coordinates(beads, labels):
    """Use the measured RNA tissue coordinate system, not a guessed registration scale."""
    if beads.barcode.isna().any() or beads.barcode.duplicated().any():
        raise ValueError('Original RNA bead IDs must be unique')
    if not set(labels.Barcodes) <= set(beads.barcode):
        raise ValueError('Truth barcode absent from original RNA beads')
    values = beads.set_index('barcode').loc[labels.Barcodes, ['xcoord', 'ycoord']].to_numpy(float) * .65
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite original RNA coordinates')
    return pd.DataFrame({'Barcodes': labels.Barcodes.to_numpy(), 'x': values[:, 0], 'y': values[:, 1]})


def dna_tumor_labels(labels):
    """Original DNA analysis names cluster 1 normal, clusters 2 and 3 subclones."""
    if not set(labels.Label) <= {1, 2, 3}:
        raise ValueError('Unknown DNA cluster; cannot infer tumor state')
    return labels.assign(Label=labels.Label.map({1: 0, 2: 1, 3: 1}))


def align_truth(beads, selected, mask, registered):
    if len(selected) != len(beads) or not np.isin(selected, [0, 1]).all():
        raise ValueError('Selection mask must have one binary entry per original bead')
    if beads.barcode.isna().any() or beads.barcode.duplicated().any():
        raise ValueError('Original bead barcodes are not unique')
    chosen = beads.loc[selected.astype(bool)].reset_index(drop=True)
    original_um = chosen[['xcoord', 'ycoord']].to_numpy(float) * .65
    if len(mask) != len(chosen) or registered.shape != (len(chosen), 2):
        raise ValueError('Registered coordinates/DNA assignment lengths differ from selected beads')
    if not np.allclose(original_um, mask[['xcoord', 'ycoord']].to_numpy(float), atol=1e-6, rtol=0):
        raise ValueError('DNA assignment coordinates do not match original RNA bead order')
    if not np.isfinite(registered).all():
        raise ValueError('Nonfinite registered coordinates')
    labels = mask.dna_cluster.to_numpy(float)
    if not np.isfinite(labels).all() or not np.equal(labels, np.floor(labels)).all():
        raise ValueError('DNA clone assignments must be finite integers')
    eligible = labels > 0
    if not eligible.any():
        raise ValueError('No beads with DNA assignments')
    truth = pd.DataFrame({'Barcodes': chosen.barcode[eligible].to_numpy(), 'Label': labels[eligible].astype(int)})
    coords = pd.DataFrame({'Barcodes': truth.Barcodes, 'x': registered[eligible, 0], 'y': registered[eligible, 1]})
    return truth, coords, {'original_beads': len(beads), 'in_puck_beads': len(chosen),
                          'dna_assigned_beads': len(truth), 'unassigned_in_puck': int((~eligible).sum())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--coordinate-space', choices=['registered', 'native-rna'], default='registered')
    args = parser.parse_args()
    base = ROOT / 'data/st_cnabench/paired_spatial_original'
    acquisition = json.loads((base / 'acquisition.json').read_text())
    index = {entry['path']: entry['sha256'] for entry in acquisition['files']}
    sample = 'human_colon_cancer_4_rna_200102_06'
    expt = 'human_colon_cancer_4_rna'
    names = {'beads': f'data/{expt}/{sample}.bead_locations.csv',
             'selected': f'data/{expt}/{sample}.sel_beads.txt',
             'mask': f'processed/{expt}/{sample}.subclone_mask.txt',
             'registered': f'processed/{expt}/{sample}.reg_beads.txt',
             'analysis': f'scripts/analysis/analyze_{expt}.m',
             'dna_analysis': 'scripts/analysis/analyze_human_colon_cancer_4_dna.m'}
    paths = {key: base / 'source' / name for key, name in names.items()}
    for key, path in paths.items():
        if file_hash(path) != index[names[key]]:
            raise ValueError('Original source changed: ' + str(path))
    beads = pd.read_csv(paths['beads'])
    labels, coords, counts = align_truth(beads, np.loadtxt(paths['selected']),
                                        pd.read_csv(paths['mask']), np.loadtxt(paths['registered'], delimiter=','))
    native = args.coordinate_space == 'native-rna'
    destination = ROOT / 'data/st_cnabench/truth' / ('colon4-original-rna-space' if native else 'colon4-original-registration')
    if native:
        coords = native_rna_coordinates(beads, labels)
        tumor = dna_tumor_labels(labels)
    destination.mkdir(parents=True, exist_ok=False)
    labels.to_csv(destination / 'labels.tsv', sep='\t', index=False)
    coords.to_csv(destination / 'coordinates.tsv', sep='\t', index=False)
    metadata = {'task': 'subclone_detection_in_slice', 'truth_kind': 'registered_spatial_dna',
                'dataset_id': sample, 'patient_id': 'human_colon_cancer_4', 'genome_build': 'GRCh37',
                'labels': 'labels.tsv', 'sha256': file_hash(destination / 'labels.tsv'),
                'coordinates': 'coordinates.tsv', 'coordinates_sha256': file_hash(destination / 'coordinates.tsv'),
                'coordinate_units': 'original_registered_coordinate_units',
                'pairing_source': 'Original study repository human_colon_cancer_4_rna subclone_mask dna_cluster column; analysis script lines 48-76',
                'registration_provenance': 'Original deposited reg_beads.txt and DNA-cluster mask; RNA bead coordinates checked against selected bead order after documented 0.65 conversion.',
                'source_paper': '10.1038/s41586-021-04217-4', 'source_commit': acquisition['commit'],
                'source_hashes': {name: index[name] for name in names.values()}, 'counts': counts,
                'limitations': ['Adjacent-section transferred DNA clone annotation, not same-cell DNA measurement.',
                               'Registration transform and per-bead uncertainty were not reconstructed; original assignments retained.',
                               'RNA count matrix is not yet acquired; the original >100-count filter is not applied here.',
                               'Original registered coordinate scale requires further methods verification before spatial-distance scoring.',
                               'This is the original-study bead-level truth, not a reproduction of ST-CNABench bin10 aggregation.']}
    if not native:
        write_json(destination / 'truth.json', metadata)
    if native:
        metadata.update(coordinate_units='micrometers', coordinate_space='original_RNA_tissue',
                        coordinate_conversion='Original RNA bead xcoord/ycoord multiplied by 65/100, as in the pinned RNA analysis script.',
                        spatial_threshold_policy='Predeclare distance threshold in micrometers; do not reuse an array-index threshold.',
                        label_counts={str(k): int(v) for k, v in labels.Label.value_counts().sort_index().items()})
        metadata['limitations'] = [item for item in metadata['limitations'] if not item.startswith('Original registered coordinate scale')]
        metadata['limitations'].append('Spatial coherence uses original RNA physical coordinates; this does not validate registration accuracy.')
        write_json(destination / 'truth.json', metadata)
        tumor.to_csv(destination / 'tumor_normal.labels.tsv', sep='\t', index=False)
        tumor_meta = {**metadata, 'task': 'tumor_normal', 'labels': 'tumor_normal.labels.tsv',
                      'sha256': file_hash(destination / 'tumor_normal.labels.tsv'),
                      'label_mapping': {'1': 'normal=0', '2': 'tumor=1', '3': 'tumor=1'},
                      'label_mapping_source': 'Pinned original DNA analysis: normal_cluster=1, subclone_1_cluster=2, subclone_2_cluster=3.',
                      'label_counts': {str(k): int(v) for k, v in tumor.Label.value_counts().sort_index().items()}}
        write_json(destination / 'tumor_normal.truth.json', tumor_meta)
        if not np.array_equal(coords.Barcodes, labels.Barcodes) or not np.array_equal(tumor.Barcodes, labels.Barcodes):
            raise ValueError('Prepared coordinates and truth IDs differ')
        print(json.dumps({'tumor_normal_truth': str(destination / 'tumor_normal.truth.json'),
                          'label_counts': tumor_meta['label_counts'], 'coordinate_units': 'micrometers'}))
    print(json.dumps({'status': 'normalized', 'truth': str(destination / 'truth.json'), **counts}))


if __name__ == '__main__':
    main()
