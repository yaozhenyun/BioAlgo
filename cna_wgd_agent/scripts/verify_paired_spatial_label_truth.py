"""Verify deposited colon RNA labels against original masks and physical coordinates."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from bioalgo.real_benchmark import checked_artifact, file_hash
from bioalgo.util import write_json

ROOT = Path(__file__).resolve().parents[1]


def main():
    folder = ROOT / 'data/st_cnabench/truth/colon4-original-rna-space'
    source = ROOT / 'data/st_cnabench/paired_spatial_original/source'
    clone_meta, clone_path = checked_artifact(folder / 'truth.json', 'labels')
    tumor_meta, tumor_path = checked_artifact(folder / 'tumor_normal.truth.json', 'labels')
    for relative, expected in clone_meta['source_hashes'].items():
        if file_hash(source / relative) != expected:
            raise ValueError('Source hash mismatch: ' + relative)
    clone = pd.read_csv(clone_path, sep='\t')
    tumor = pd.read_csv(tumor_path, sep='\t')
    coords = pd.read_csv(folder / 'coordinates.tsv', sep='\t')
    coordinate_hash = file_hash(folder / 'coordinates.tsv')
    if any(meta['coordinates_sha256'] != coordinate_hash or meta['coordinate_units'] != 'micrometers'
           for meta in (clone_meta, tumor_meta)):
        raise ValueError('Coordinate hash/units mismatch')
    expt = 'human_colon_cancer_4_rna'
    sample = expt + '_200102_06'
    beads = pd.read_csv(source / f'data/{expt}/{sample}.bead_locations.csv')
    selected = np.loadtxt(source / f'data/{expt}/{sample}.sel_beads.txt')
    mask = pd.read_csv(source / f'processed/{expt}/{sample}.subclone_mask.txt')
    if not np.isin(selected, [0, 1]).all() or len(selected) != len(beads):
        raise ValueError('Original selection invalid')
    chosen = beads.loc[selected.astype(bool)].reset_index(drop=True)
    assigned = mask.dna_cluster > 0
    expected = chosen.loc[assigned]
    for frame in (clone, tumor, coords):
        if frame.Barcodes.duplicated().any() or frame.Barcodes.tolist() != expected.barcode.tolist():
            raise ValueError('Output/source barcode mismatch')
    np.testing.assert_array_equal(clone.Label, mask.loc[assigned, 'dna_cluster'])
    if not set(clone.Label) <= {1, 2, 3}:
        raise ValueError('Unknown original DNA clone')
    np.testing.assert_array_equal(tumor.Label, clone.Label.map({1: 0, 2: 1, 3: 1}))
    np.testing.assert_allclose(coords[['x', 'y']], expected[['xcoord', 'ycoord']].to_numpy() * .65, atol=1e-6, rtol=0)
    record = {'status': 'verified', 'n_dna_assigned_rna_beads': len(clone),
              'clone_counts': {str(k): int(v) for k, v in clone.Label.value_counts().sort_index().items()},
              'tumor_normal_counts': {str(k): int(v) for k, v in tumor.Label.value_counts().sort_index().items()},
              'coordinate_units': 'micrometers',
              'artifacts': {name: file_hash(folder / name) for name in
                            ('truth.json', 'tumor_normal.truth.json', 'labels.tsv', 'tumor_normal.labels.tsv', 'coordinates.tsv')},
              'scope': 'Deposited adjacent-section DNA assignments at original RNA coordinates; no algorithm accuracy result.'}
    write_json(folder / 'verification.json', record)
    print(json.dumps(record))


if __name__ == '__main__':
    main()
