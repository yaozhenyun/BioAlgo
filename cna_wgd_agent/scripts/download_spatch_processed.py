"""Download small public COAD processed assets, retaining no temporary share tokens."""
import json
from pathlib import Path

import requests

from inspect_spatch_small_shares import OUT, public_items
from bioalgo.real_benchmark import file_hash
from bioalgo.util import write_json

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'data/st_cnabench/public/SPATCH_COAD'
LIMIT = 2 * 1024**3


def main():
    inventory = json.loads((OUT / 'spatch-coad-share-inventory.json').read_text())
    DEST.mkdir(parents=True, exist_ok=True)
    for candidate in inventory['candidates']:
        share = candidate['share_id']
        folder = DEST / share
        folder.mkdir(exist_ok=True)
        with requests.Session() as session:
            for item in public_items(session, share):
                name, size = item['name'], item['size']
                if Path(name).name != name or '/' in name or '\\' in name:
                    raise ValueError('Unsafe source filename')
                if item['type'] != 'file' or size > LIMIT:
                    raise ValueError('Asset outside small-file scope')
                target = folder / name
                manifest = folder / (name + '.download.json')
                if target.exists() and manifest.exists():
                    old = json.loads(manifest.read_text())
                    if target.stat().st_size == size and file_hash(target) == old['sha256']:
                        print(json.dumps({'share': share, 'status': 'verified_existing'}), flush=True)
                        continue
                    raise ValueError('Existing file changed')
                part = folder / (name + '.part')
                # Signed URLs live only in memory and are not recorded in logs.
                try:
                    with session.get(item['download_url'], stream=True, timeout=(15, 90)) as response:
                        response.raise_for_status()
                        written = 0
                        with part.open('wb') as stream:
                            for block in response.iter_content(1024**2):
                                written += len(block)
                                if written > size:
                                    raise ValueError('Response exceeded declared size')
                                stream.write(block)
                    if written != size:
                        raise ValueError('Truncated processed asset')
                except requests.RequestException as exc:
                    raise RuntimeError(f'Transfer failed for public share {share}: {type(exc).__name__}') from None
                digest = file_hash(part)
                part.replace(target)
                write_json(manifest, {'platform': candidate['platform'], 'category': candidate['category'],
                    'share_id': share, 'source': 'https://spatch.pku-genomics.org/#/download',
                    'bytes': size, 'sha256': digest, 'status': 'completed',
                    'truth_status': 'RNA observations/reference; not independent DNA truth',
                    'sample_match': 'COAD source-study data; benchmark-paper correspondence pending'})
                print(json.dumps({'share': share, 'status': 'completed', 'bytes': size}), flush=True)


if __name__ == '__main__':
    main()
