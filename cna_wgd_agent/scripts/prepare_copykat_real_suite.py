"""Freeze existing completed P2/P6 evidence or check readiness; no inference."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from bioalgo.copykat_real_suite import freeze_real_suite, real_suite_readiness


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Read-only verify the already frozen suite')
    parser.add_argument('--plan', default='configs/real_benchmark_p2_p6_plan.json')
    parser.add_argument('--suite', default='configs/real_benchmark_p2_p6_suite.json')
    parser.add_argument('--assets', default='baselines/copykat/p2_p6-v1')
    args = parser.parse_args()
    result = real_suite_readiness(ROOT, args.suite) if args.check else freeze_real_suite(ROOT, args.plan, args.suite, args.assets)
    print(json.dumps(result, indent=2))
    if args.check and not result['ready']:
        sys.exit(1)
