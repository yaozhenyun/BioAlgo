"""Acquire original paired spatial-study processed artifacts at a pinned commit."""
import json
from pathlib import Path
import shutil
import tarfile

import requests

from bioalgo.datasets import safe_member
from bioalgo.real_benchmark import file_hash
from bioalgo.util import write_json

ROOT = Path(__file__).resolve().parents[1]


def main():
    tree = json.loads((ROOT / 'data/st_cnabench/discovery/slide-dna-tree.json').read_text())
    commit = tree['sha']
    expected = {item['path']: item for item in tree['tree'] if item['type'] == 'blob'}
    base = ROOT / 'data/st_cnabench/paired_spatial_original'
    base.mkdir(parents=True, exist_ok=True)
    archive = base / (commit + '.tar.gz')
    url = f'https://codeload.github.com/buenrostrolab/slide_dna_seq_analysis/tar.gz/{commit}'
    if not archive.exists():
        with requests.get(url, stream=True, timeout=(20, 90)) as response:
            response.raise_for_status()
            temporary = archive.with_suffix('.part')
            with temporary.open('wb') as out:
                for block in response.iter_content(1024**2):
                    out.write(block)
            temporary.replace(archive)
    files = []
    with tarfile.open(archive, 'r:gz') as stream:
        for member in stream:
            path = safe_member(member.name)
            if member.isdir():
                continue
            name = '/'.join(path.parts[1:])
            if not member.isfile() or name not in expected or member.size != expected[name]['size']:
                raise ValueError('Unexpected member in pinned repository archive: ' + name)
            target = base / 'source' / Path(*path.parts[1:])
            target.parent.mkdir(parents=True, exist_ok=True)
            with stream.extractfile(member) as inp, target.open('wb') as out:
                shutil.copyfileobj(inp, out)
            files.append({'path': name, 'bytes': member.size, 'sha256': file_hash(target),
                          'git_blob_sha': expected[name]['sha']})
    if len(files) != len(expected):
        raise ValueError('Repository archive is incomplete')
    result = {'status': 'downloaded', 'commit': commit, 'url': url, 'archive_sha256': file_hash(archive),
              'files': files, 'source_paper': '10.1038/s41586-021-04217-4',
              'limitations': ['Processed labels and registered bead coordinates require interpretation of original scripts.',
                             'Do not assume RNA-derived clone labels are independent DNA ground truth.',
                             'Original human reference is hg19; do not label it GRCh38.']}
    write_json(base / 'acquisition.json', result)
    print(json.dumps({'status': 'downloaded', 'commit': commit, 'files': len(files)}))


if __name__ == '__main__':
    main()
