"""Extract only verified publisher TSV source tables, preserving per-file hashes."""
import json
from pathlib import Path, PurePosixPath
import shutil
import zipfile

from bioalgo.util import sha256, write_json

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'data/st_cnabench/paper_assets'
ARCHIVE = BASE / '41467_2026_77500_MOESM4_ESM.zip'
OUT = BASE / 'source_tables'


def main():
    receipt = json.loads(ARCHIVE.with_suffix('.zip.source.json').read_text())
    if receipt['status'] != 'verified' or sha256(ARCHIVE) != receipt['sha256']:
        raise ValueError('Publisher archive changed')
    inspection = json.loads((BASE / 'source_data_inspection.json').read_text())
    if inspection['source_sha256'] != receipt['sha256']:
        raise ValueError('Inspection identifies a different archive')
    inspected = {r['name']: r for r in inspection['files']}
    OUT.mkdir(exist_ok=False)
    records = []
    with zipfile.ZipFile(ARCHIVE) as archive:
        members = [m for m in archive.infolist() if m.filename.startswith('Source Data/') and m.filename.endswith('.tsv')]
        names = [PurePosixPath(m.filename).name for m in members]
        if len(names) != len(set(names)) or sum(m.file_size for m in members) > 1024**3:
            raise ValueError('Ambiguous or oversized source table inventory')
        for member, name in zip(members, names):
            dest = OUT / name
            if member.file_size > 64 * 1024**2:
                raise ValueError('Individual source table exceeds extraction limit')
            with archive.open(member) as source, dest.open('xb') as target:
                shutil.copyfileobj(source, target, length=1024**2)
            if dest.stat().st_size != member.file_size:
                raise ValueError('Truncated source table')
            records.append({'file': name, 'archive_member': member.filename, 'bytes': member.file_size,
                            'sha256': sha256(dest), 'rows_including_header': inspected[member.filename]['rows_including_header'],
                            'columns': inspected[member.filename]['preview'][0]})
    result = {'status': 'verified', 'archive_sha256': receipt['sha256'], 'source_url': receipt['source_url'],
              'files': records, 'n_tables': len(records), 'total_bytes': sum(r['bytes'] for r in records),
              'scope': 'Published figure source data; reference/prediction/metric roles require explicit per-table interpretation'}
    write_json(OUT / 'catalog.json', result)
    print(json.dumps({k: v for k, v in result.items() if k != 'files'}), flush=True)


if __name__ == '__main__':
    main()
