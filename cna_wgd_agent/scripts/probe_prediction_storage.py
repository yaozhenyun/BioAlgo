"""Copy a frozen prediction and verify its complete bytes and ordinary reader.

The destination may use transparent filesystem compression. Never hard-link or
change a historical source. Filesystem allocation is measured separately by the
host, since apparent file length is not physical storage usage.
"""
import argparse
import json
from pathlib import Path
import shutil

from bioalgo.observations import ObservationReader
from bioalgo.sparse_predictions import BlockPredictionReader, FILES
from bioalgo.util import read_json, sha256, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--observation', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    if output.exists():
        raise FileExistsError('Fresh storage probe destination required')
    before = sha256(source)
    meta = read_json(source)
    with ObservationReader(args.observation) as obs:
        with BlockPredictionReader(source, obs):
            pass
        output.mkdir(parents=True)
        shutil.copyfile(source, output / 'manifest.json')
        for name in FILES:
            shutil.copyfile(source.parent / name, output / name)
            if (source.parent / name).samefile(output / name):
                raise ValueError('Historical predictions must not be hard-linked to compression probes')
        called, entries = 0, 0
        with BlockPredictionReader(output / 'manifest.json', obs) as pred:
            for _, values, mask in pred.blocks():
                called += int(mask.sum())
                entries += int(mask.size)
        unchanged = (before == sha256(source)
                     and all(sha256(source.parent / name) == meta['files'][name]['sha256'] for name in FILES))
        if not unchanged:
            raise ValueError('Historical source changed during probe')
    result = {'status': 'verified_copy', 'source': str(source), 'source_manifest_sha256': before,
              'source_unchanged': unchanged, 'observation': str(args.observation.resolve()),
              'copied_bytes': sum((output / name).stat().st_size for name in FILES),
              'entries_read': entries, 'called_entries': called,
              'sha256': {name: sha256(output / name) for name in FILES},
              'scope': 'All copied bytes and normal block-reader validation; physical compression is host filesystem evidence, not inferred from logical file length.'}
    write_json(output / 'probe.json', result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
