"""Prepare uncapped P6 input without downloading or overwriting the legacy demo."""
import argparse
import json
from pathlib import Path
from bioalgo.p6_observations import prepare_full_p6

if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=root / 'data/st_cnabench/observations/P6_vis_rep1_full')
    args = parser.parse_args()
    print(json.dumps(prepare_full_p6(root, args.output), indent=2), flush=True)
