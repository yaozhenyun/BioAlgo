"""Inspect actual H&E alignment without launching inference or densifying RNA."""
import argparse
import json
from pathlib import Path
from bioalgo.copykat_capabilities import inspect_image_alignment
from bioalgo.util import write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path)
    parser.add_argument('observations', nargs='+', type=Path)
    args = parser.parse_args()
    rows = []
    for path in args.observations:
        try:
            result = inspect_image_alignment(path)
        except (ValueError, KeyError, FileNotFoundError) as exc:
            result = {'status': 'blocked', 'reason': str(exc)}
        rows.append({'observation_manifest': str(path.resolve()), **result})
    result = {'status': 'verified' if all(r['status'] == 'verified' for r in rows) else 'blocked',
              'scope': 'Source image and coordinate alignment only; no inference or image-gain claim', 'observations': rows}
    if args.output:
        if args.output.exists():
            raise FileExistsError('Fresh output required')
        write_json(args.output, result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
