#!/usr/bin/env python3
"""Capture pretest source hashes, then finalize the explicit frozen-reader receipt.

Run on the server through runtime/python.sh. Full regression must run between
capture and finalize. This command never changes the baseline or launches R.
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from bioalgo.supplemental_copykat_compat import capture_source_attestation, build_compatibility_receipt

parser = argparse.ArgumentParser(description=__doc__)
sub = parser.add_subparsers(dest='mode', required=True)
capture = sub.add_parser('capture')
capture.add_argument('--output', required=True)
finalize = sub.add_parser('finalize')
for name in ('baseline-manifest', 'before-inventory', 'legacy-root', 'source-attestation', 'junit-report', 'output'):
    finalize.add_argument('--' + name, required=True)
args = parser.parse_args()
if args.mode == 'capture':
    result = capture_source_attestation(ROOT, args.output)
else:
    result = build_compatibility_receipt(args.baseline_manifest, args.before_inventory,
        args.legacy_root, ROOT, args.source_attestation, args.junit_report, args.output)
print(json.dumps(result, indent=2))
