"""Bind prepared HCC-1 observations to pinned official GSA sample records."""
import argparse
import json
from pathlib import Path

from bioalgo.gsa_hcc_identity import prepare_hcc_identities


if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--observations', type=Path, default=root / 'data/spacna_hcc/observations')
    parser.add_argument('--output', type=Path, default=root / 'data/spacna_hcc/identities')
    args = parser.parse_args()
    print(json.dumps(prepare_hcc_identities(root, args.observations, args.output), indent=2), flush=True)
