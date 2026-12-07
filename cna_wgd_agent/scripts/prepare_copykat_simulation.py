"""Prepare official CopyKAT input from public observations only, never truth."""
import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np
from scipy import io, sparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from bioalgo.observations import ObservationReader
from bioalgo.util import sha256, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--observations', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    # Validate the public contract before exporting the exact observed counts.
    with ObservationReader(args.observations):
        pass
    manifest = json.loads(args.observations.read_text())
    with np.load(args.observations.parent / manifest['arrays_file'], allow_pickle=False) as data:
        counts = data['counts']
        genes, spots = data['gene_ids'], data['spot_ids']
        refs = spots[data['reference_mask']]
    if len(refs) < 5:
        raise ValueError('This supplied-reference protocol needs at least five declared normal spots')
    folder = args.output.resolve()
    folder.mkdir(parents=True, exist_ok=False)
    target = folder / 'input'
    target.mkdir()
    io.mmwrite(target / 'counts.mtx', sparse.csc_matrix(counts.T), field='integer')
    for name, values in [('genes', genes), ('spots', spots), ('normal_spots', refs)]:
        (target / (name + '.txt')).write_text('\n'.join(values) + '\n')
    shutil.copyfile(ROOT / 'scripts/run_copykat_simulation.R', target / 'run.R')
    write_json(folder / 'protocol.json', {
        'purpose': 'Official CopyKAT compatibility execution on synthetic public RNA observations',
        'observations_sha256': sha256(args.observations),
        'counts_sha256': manifest['arrays_sha256'], 'shape_spots_genes': list(counts.shape),
        'normal_spots': len(refs), 'truth_exposed_to_predictor': False,
        'image': 'sha256:0003b986883391da657fcfebc5f6163cf7261226b626f01c6cfc15125f60a85f',
        'copykat_version': '1.2.5', 'upstream_commit': '01924c0999bb660064da8d3e1561615ac6efb76f',
        'parameters': {'id.type': 'E', 'ngene.chr': 5, 'min.gene.per.cell': 200,
                       'LOW.DR': .05, 'UP.DR': .1, 'win.size': 25, 'KS.cut': .1,
                       'distance': 'euclidean', 'genome': 'hg20', 'n.cores': 2},
        'input_files': {p.name: sha256(p) for p in sorted(target.iterdir())}})
    print(json.dumps({'status': 'prepared', 'folder': str(folder), 'shape': list(counts.shape)}))


if __name__ == '__main__':
    main()
