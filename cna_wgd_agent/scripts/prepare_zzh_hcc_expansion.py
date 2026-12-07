"""Explicit stages for immutable additional-HCC acquisition preparation."""
import argparse
import json
from pathlib import Path
import sys

# This preparation script belongs to the isolated checkout. A Conda environment
# may still have the original project installed editable; never import that copy.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from bioalgo.util import write_json
from bioalgo.zzh_hcc_expansion import (facets_plan, run_facets_plan,
    export_normal_counts, prepare_all, prepare_observations, prepare_truth, prepare_identities_and_protocol)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['plan-facets', 'run-facets', 'export-normal', 'prepare-observations',
        'prepare-truth', 'prepare-protocol', 'prepare'])
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--source', type=Path)
    parser.add_argument('--source-manifest', type=Path)
    parser.add_argument('--rscript', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--normal-exports', type=Path)
    parser.add_argument('--facets-reruns', type=Path)
    parser.add_argument('--image')
    parser.add_argument('--observations', type=Path)
    parser.add_argument('--truth', type=Path)
    parser.add_argument('--hcc1-protocol', type=Path,
        help='Prospective HCC-1 protocol using source-preserving migrated identity paths')
    args = parser.parse_args()
    if args.action == 'run-facets':
        if not args.plan:
            parser.error('--plan is required')
        result = run_facets_plan(args.root, args.plan)
    elif args.action == 'prepare-protocol':
        if not all((args.observations, args.truth, args.output, args.image)):
            parser.error('--observations, --truth, --output and --image are required')
        result = prepare_identities_and_protocol(args.root, args.observations, args.truth, args.output,
            image=args.image, hcc1_protocol=args.hcc1_protocol)
    else:
        if not all((args.source, args.source_manifest, args.output)):
            parser.error('--source, --source-manifest and --output are required')
        if args.action == 'plan-facets':
            if not args.rscript or not args.plan or args.plan.exists():
                parser.error('--rscript and a fresh --plan file are required')
            result = facets_plan(args.root, args.source, args.source_manifest, args.rscript, args.output)
            write_json(args.plan, result)
        elif args.action == 'export-normal':
            if not args.rscript:
                parser.error('--rscript is required')
            result = {'catalog': str(export_normal_counts(args.root, args.source, args.source_manifest, args.rscript, args.output))}
        elif args.action == 'prepare-observations':
            if not args.normal_exports:
                parser.error('--normal-exports is required')
            result = prepare_observations(args.root, args.source, args.source_manifest, args.normal_exports, args.output)
        elif args.action == 'prepare-truth':
            if not all((args.facets_reruns, args.observations)):
                parser.error('--facets-reruns and --observations are required')
            result = prepare_truth(args.root, args.source, args.source_manifest, args.facets_reruns,
                args.observations, args.output)
        else:
            if not all((args.normal_exports, args.facets_reruns, args.image)):
                parser.error('--normal-exports, --facets-reruns and --image are required')
            result = prepare_all(args.root, args.source, args.source_manifest, args.normal_exports,
                args.facets_reruns, args.output, image=args.image, hcc1_protocol=args.hcc1_protocol)
    print(json.dumps({'action': args.action, 'status': result.get('status', 'prepared'),
                      'output': str(args.output or args.plan)}, indent=2))


if __name__ == '__main__':
    main()
