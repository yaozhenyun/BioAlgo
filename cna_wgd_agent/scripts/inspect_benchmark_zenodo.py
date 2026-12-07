"""Inspect the small official archive for data mirrors without executing code."""
import hashlib
import json
from pathlib import Path
import zipfile

import requests

from bioalgo.real_benchmark import file_hash
from bioalgo.util import write_json

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'data/st_cnabench/zenodo'


def main():
    metadata = json.loads((ROOT / 'data/st_cnabench/discovery/benchmark-zenodo.txt').read_text())
    asset = metadata['files'][0]
    if asset['size'] > 100 * 1024**2 or Path(asset['key']).name != asset['key']:
        raise ValueError('Unexpected archive size/name')
    DEST.mkdir(exist_ok=True)
    path = DEST / asset['key']
    if not path.exists():
        part = path.with_suffix('.part')
        with requests.get(asset['links']['self'], stream=True, timeout=(15, 45)) as response:
            response.raise_for_status()
            written = 0
            with part.open('wb') as stream:
                for block in response.iter_content(1024**2):
                    written += len(block)
                    if written > asset['size']:
                        raise ValueError('Archive exceeds official size')
                    stream.write(block)
        if written != asset['size']:
            raise ValueError('Archive truncated')
        if 'md5:' + hashlib.md5(part.read_bytes()).hexdigest() != asset['checksum']:
            raise ValueError('Official MD5 mismatch')
        part.replace(path)
    if 'md5:' + hashlib.md5(path.read_bytes()).hexdigest() != asset['checksum']:
        raise ValueError('Existing archive changed')
    with zipfile.ZipFile(path) as archive:
        if archive.testzip():
            raise ValueError('ZIP CRC mismatch')
        members = [{'name': m.filename, 'bytes': m.file_size} for m in archive.infolist() if not m.is_dir()]
    candidates = [m for m in members if any(x in m['name'].lower() for x in ('.vcf', '.bedg', 'facets', '/gt/'))]
    record = {'doi': metadata['doi'], 'source': asset['links']['self'], 'sha256': file_hash(path),
              'official_checksum': asset['checksum'], 'members': members, 'possible_truth_members': candidates,
              'status': 'verified', 'executed_code': False}
    write_json(DEST / 'inventory.json', record)
    print(json.dumps({'members': len(members), 'possible_truth_members': candidates}))


if __name__ == '__main__':
    main()
