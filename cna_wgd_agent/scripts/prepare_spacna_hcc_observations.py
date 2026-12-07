"""Prepare complete verified HCC-1L and HCC-1T+N observations on GRCh37."""
import argparse
import json
from pathlib import Path

from bioalgo.spacna_hcc_observations import prepare_hcc

if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=root / 'data/spacna_hcc/source')
    parser.add_argument('--output', type=Path, default=root / 'data/spacna_hcc/observations')
    parser.add_argument('--gtf', type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare_hcc(root, args.source, args.output, args.gtf), indent=2))
