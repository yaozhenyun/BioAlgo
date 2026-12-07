"""Acquire bounded original-source documentation and inspect coordinate metadata.

Downloaded analysis code is inspection material only; it is never executed.
"""
import argparse
import concurrent.futures
from html.parser import HTMLParser
import json
from pathlib import Path

import anndata as ad
import numpy as np
import requests

from bioalgo.real_benchmark import file_hash
from bioalgo.util import jsonable, write_json

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'data/st_cnabench/discovery/spatch-coordinate-provenance'


def fetch(url, limit=2 * 1024**2):
    with requests.get(url, stream=True, timeout=(15, 45)) as response:
        response.raise_for_status()
        chunks, size = [], 0
        for block in response.iter_content(65536):
            size += len(block)
            if size > limit:
                raise ValueError('Documentation exceeds bounded download size')
            chunks.append(block)
        return b''.join(chunks)


def documentation(full=False):
    class Text(HTMLParser):
        def __init__(self):
            super().__init__()
            self.ignored = 0
            self.parts = []

        def handle_starttag(self, tag, attrs):
            if tag in {'script', 'style'}:
                self.ignored += 1

        def handle_endtag(self, tag):
            if tag in {'script', 'style'}:
                self.ignored = max(0, self.ignored - 1)

        def handle_data(self, data):
            if not self.ignored and data.strip():
                self.parts.append(data.strip())

    url = 'https://spatch.pku-genomics.org/html/WebDocumentation.html'
    try:
        # Notebook HTML embeds large images. Only inspect its text-bearing
        # prefix; do not download the full media payload to read data fields.
        parts, size, limit, truncated = [], 0, (32 * 1024**2 if full else 512 * 1024), False
        with requests.get(url, stream=True, timeout=(15, 45)) as response:
            response.raise_for_status()
            for block in response.iter_content(65536):
                parts.append(block[:limit - size])
                size += len(parts[-1])
                if size >= limit:
                    truncated = True
                    break
        content = b''.join(parts)
        if full and truncated:
            raise ValueError('Full documentation exceeds 32 MiB cap')
        stem = 'WebDocumentation' if full else 'WebDocumentation.prefix'
        path = BASE / (stem + '.html')
        path.write_bytes(content)
        parser = Text()
        parser.feed(content.decode('utf-8'))
        text_path = BASE / (stem + '.txt')
        text_path.write_text('\n'.join(parser.parts), encoding='utf-8')
        record = {'url': url, 'sha256': file_hash(path), 'bytes': len(content),
                  'text_sha256': file_hash(text_path), 'truncated_prefix': truncated}
    except (requests.RequestException, ValueError) as exc:
        record = {'status': 'unavailable', 'error_type': type(exc).__name__}
    write_json(BASE / 'documentation.json', record)
    print(json.dumps({'documentation': record}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--documentation-only', action='store_true')
    parser.add_argument('--full-documentation', action='store_true', help='Read full notebook HTML up to 32 MiB after source size review')
    args = parser.parse_args()
    BASE.mkdir(parents=True, exist_ok=True)
    if args.documentation_only:
        documentation(full=args.full_documentation)
        return
    repo = 'https://api.github.com/repos/zenglab-pku/SPATCH'
    commit = json.loads(fetch(repo + '/commits/main'))['sha']
    tree = json.loads(fetch(repo + '/git/trees/' + commit + '?recursive=1'))
    if tree.get('truncated'):
        raise ValueError('Incomplete original code inventory')
    entries = [e for e in tree['tree'] if e['type'] == 'blob' and
               (e['path'] == 'README.md' or e['path'].startswith('analysis/')) and
               Path(e['path']).suffix.lower() in {'.py', '.r', '.md'}]
    if sum(e['size'] for e in entries) > 10 * 1024**2:
        raise ValueError('Original analysis text exceeds download cap')

    def save(entry):
        path = BASE / 'source' / entry['path']
        if not path.resolve().is_relative_to((BASE / 'source').resolve()):
            raise ValueError('Unsafe source path')
        url = f'https://raw.githubusercontent.com/zenglab-pku/SPATCH/{commit}/{entry["path"]}'
        content = fetch(url)
        if len(content) != entry['size']:
            raise ValueError('Source size differs from pinned tree')
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        return {'path': entry['path'], 'url': url, 'bytes': len(content), 'sha256': file_hash(path)}

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        files = list(pool.map(save, entries))
    write_json(BASE / 'source.json', {'commit': commit, 'files': files,
                                    'scope': 'Original SPATCH analysis code for provenance review; not executed'})
    print(json.dumps({'source_commit': commit, 'text_files': len(files)}), flush=True)
    documentation()
    catalog = json.loads((ROOT / 'data/st_cnabench/public/SPATCH_COAD/prepared_catalog.json').read_text())
    rows = []
    for entry in catalog['datasets']:
        data = ad.read_h5ad(ROOT / entry['path'], backed='r')
        try:
            row = {'platform': entry['platform'], 'share_id': entry['share_id'], 'path': entry['path'],
                   'uns': jsonable(dict(data.uns)), 'coordinates': {}}
            for name in data.obsm:
                if 'spatial' in str(name).lower():
                    coords = np.asarray(data.obsm[name])
                    row['coordinates'][name] = {'shape': list(coords.shape), 'min': coords.min(axis=0).tolist(),
                                                'max': coords.max(axis=0).tolist(), 'first_rows': coords[:3].tolist()}
            rows.append(row)
            print(json.dumps(row), flush=True)
        finally:
            data.file.close()
    write_json(BASE / 'coordinate_metadata.json', {'datasets': rows, 'coordinate_units_status': 'Requires source documentation review; numeric ranges alone do not establish units'})


if __name__ == '__main__':
    main()
