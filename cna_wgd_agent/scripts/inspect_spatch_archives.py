"""Verify small downloaded archives and record their matrix/coordinate members."""
import json
from pathlib import Path
import zipfile

import h5py

from bioalgo.real_benchmark import file_hash
from bioalgo.util import write_json

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'data/st_cnabench/public/SPATCH_COAD'


def main():
    records = []
    for manifest in sorted(BASE.glob('*/*.download.json')):
        record = json.loads(manifest.read_text())
        path = manifest.with_name(manifest.name.removesuffix('.download.json'))
        if file_hash(path) != record['sha256']:
            raise ValueError('Downloaded file checksum changed')
        if path.suffix == '.zip':
            with zipfile.ZipFile(path) as archive:
                bad = archive.testzip()
                if bad:
                    raise ValueError('Archive CRC mismatch: ' + bad)
                record['members'] = [{'name': m.filename, 'bytes': m.file_size} for m in archive.infolist() if not m.is_dir()]
                record['uncompressed_bytes'] = sum(m['bytes'] for m in record['members'])
                record['archive_crc_verified'] = True
        elif path.suffix == '.h5ad':
            with h5py.File(path) as data:
                record['h5ad_groups'] = list(data.keys())
                record['matrix_shape'] = list(map(int, data['X'].attrs.get('shape', data['X'].shape if isinstance(data['X'], h5py.Dataset) else [])))
        records.append(record)
        print(json.dumps({'platform': record['platform'], 'members': len(record.get('members', [])),
                          'matrix_shape': record.get('matrix_shape')}), flush=True)
    write_json(BASE / 'verified_catalog.json', {'datasets': records})


if __name__ == '__main__':
    main()
