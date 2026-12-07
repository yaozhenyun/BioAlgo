"""One-time, additive export of the current frozen CopyKAT dependencies.

Run in the project WSL Conda environment. Never edits or deletes source runs.
Large immutable files are hard-linked on the same filesystem; fallback is copy.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from bioalgo.frozen_assets import ASSET_KIND
from bioalgo.util import sha256, write_json

PANELS = (
    ('runs/copykat-autonomy-preparation-20260925/development',
     'benchmarks/copykat/panels/development-206003'),
    ('runs/autonomous-copykat-20260926-a1/stages/round-028-qualification-panel/attempt-000/panel',
     'benchmarks/copykat/panels/regression-306007'),
    ('runs/autonomous-copykat-20260926-a1/stages/round-035-qualification-panel/attempt-000/panel',
     'benchmarks/copykat/panels/regression-306108'),
)
P6 = 'runs/copykat-autonomy-preflight-20260925/real-comparator'
RESEARCH = 'runs/copykat-research-20260927-a9'
SEED = ('runs/autonomous-copykat-bounded-20260927-a2/stages/round-002-develop-submission-0/'
        'attempt-000/workers/session_90b90b65aa5f454d81ae2a31273ae6c5')
BEST = ('runs/autonomous-copykat-bounded-20260928-a17/stages/round-002-develop-submission-0/'
        'attempt-000/workers/session_9b37ffb75b974a088d7fb14a78206acf')


def transfer(source, destination, stats):
    if source.is_symlink() or not source.is_file():
        raise ValueError('Only regular frozen files may be exported: ' + str(source))
    destination.parent.mkdir(parents=True, exist_ok=True)
    size = source.stat().st_size
    if size >= 1024 * 1024 and source.suffix not in {'.json', '.py', '.yaml', '.yml'}:
        try:
            os.link(source, destination)
            stats['linked_bytes'] += size
            stats['linked_files'] += 1
            return
        except OSError:
            pass
    shutil.copy2(source, destination)
    if sha256(source) != sha256(destination):
        raise ValueError('Copied asset differs: ' + str(source))
    stats['copied_bytes'] += size
    stats['copied_files'] += 1


def export_tree(source, destination, asset_type, relocations, stats):
    source, destination = ROOT / source, ROOT / destination
    if destination.exists():
        raise FileExistsError('Fresh asset directory required: ' + str(destination))
    stage = destination.with_name(destination.name + '.preparing')
    stage.mkdir(parents=True, exist_ok=False)
    digest = sha256(source / 'manifest.json')
    for entry in sorted(source.rglob('*')):
        if entry.is_symlink():
            raise ValueError('Symlink in frozen input: ' + str(entry))
        if entry.is_file():
            relative = entry.relative_to(source)
            if relative == Path('manifest.json') and asset_type:
                relative = Path('source-manifest.json')
            transfer(entry, stage / relative, stats)
    if asset_type:
        write_json(stage / 'manifest.json', {
            'kind': ASSET_KIND, 'asset_type': asset_type,
            'source_manifest_sha256': digest, 'relocations': relocations,
            'policy': 'Immutable input. Preserve original evidence bytes; resolve declared paths at read time.'})
    if sha256(source / 'manifest.json') != digest:
        raise ValueError('Source manifest changed during export')
    stage.rename(destination)
    print('Exported ' + str(destination.relative_to(ROOT)), flush=True)
    return {'source': str(source.relative_to(ROOT)), 'destination': str(destination.relative_to(ROOT)),
            'source_manifest_sha256': digest}


def export_candidate(source, destination, digest, stats):
    source, destination = ROOT / source, ROOT / destination
    if sha256(source / 'candidate.py') != digest:
        raise ValueError('Candidate differs from selected historical version')
    destination.mkdir(parents=True, exist_ok=False)
    for name in ('candidate.py', 'design.md'):
        if (source / name).is_file():
            transfer(source / name, destination / name, stats)
    write_json(destination / 'provenance.json', {
        'source': str(source.relative_to(ROOT)), 'code_sha256': digest,
        'origin': 'runtime_api_generated', 'qualification': 'not_qualified_against_CopyKAT',
        'note': 'Path is provenance only; runtime uses the adjacent candidate.py. No claim of superiority.'})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply', action='store_true', help='Export assets; otherwise print the plan')
    args = parser.parse_args()
    if not args.apply:
        print(json.dumps({'panels': PANELS, 'p6': 'baselines/copykat/p6',
                          'research': 'sources/research/copykat-20260927-a9',
                          'candidates': ['algorithms/seeds/20260927-a2-round002',
                                         'algorithms/candidates/20260928-a17-round002']}, indent=2))
        return
    stats = {'linked_bytes': 0, 'linked_files': 0, 'copied_bytes': 0, 'copied_files': 0}
    exports = []
    for old, new in PANELS:
        exports.append(export_tree(old, new, 'panel', {str(ROOT / old): new, str(ROOT): '.'}, stats))
    exports.append(export_tree(P6 + '/native', 'baselines/copykat/p6/native', None, {}, stats))
    exports.append(export_tree(P6 + '/domain', 'baselines/copykat/p6/domain', 'real_domain',
        {str(ROOT / P6 / 'native'): 'baselines/copykat/p6/native', str(ROOT): '.'}, stats))
    exports.append(export_tree(RESEARCH, 'sources/research/copykat-20260927-a9', 'research',
        {str(ROOT / RESEARCH): 'sources/research/copykat-20260927-a9', str(ROOT): '.'}, stats))
    export_candidate(SEED, 'algorithms/seeds/20260927-a2-round002',
                     '5783358adeb2375ed4ae5c82b16f52ce6597c6052afcb1f7addb1e0d22061aa9', stats)
    export_candidate(BEST, 'algorithms/candidates/20260928-a17-round002',
                     'cc81e2174a278d9818934ffce2de293e8b93d1f3e8318c9eee6fa8f9b2372d7d', stats)
    report = {'status': 'exported_not_yet_runtime_verified', 'exports': exports,
              'storage': stats, 'source_runs_modified': False,
              'model_requests': 0, 'baseline_reruns': 0}
    write_json(ROOT / 'docs/FROZEN_ASSET_EXPORT_20260930.json', report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
