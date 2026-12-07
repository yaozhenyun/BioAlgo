"""Validate the new hg19 computation and register matched HCC-1 bulk DNA."""
import argparse
import json
from pathlib import Path

from bioalgo.spacna_hcc_truth import prepare_hcc_truth


if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=root / 'data/spacna_hcc/source')
    parser.add_argument('--observations', type=Path, default=root / 'data/spacna_hcc/observations')
    parser.add_argument('--pairing', type=Path, default=root / 'data/spacna_hcc/pairing.json')
    parser.add_argument('--output', type=Path, default=root / 'data/spacna_hcc/truth')
    args = parser.parse_args()
    print(json.dumps(prepare_hcc_truth(root, args.source, args.observations, args.pairing, args.output), indent=2))
