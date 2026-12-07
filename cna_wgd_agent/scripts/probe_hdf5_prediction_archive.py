"""Measure a lossless chunked prediction archive without replacing any artifact."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import time

import h5py
import numpy as np

from bioalgo.util import read_json, sha256, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    if output.exists():
        raise FileExistsError('Fresh archive probe directory required')
    original_hash = sha256(source)
    meta = read_json(source)
    if meta.get('prediction_format') != 'bioalgo_relative_cna_v1':
        raise ValueError('Explicit binary relative prediction required')
    n, g = meta['shape']
    if not n or not g:
        raise ValueError('Nonempty source required for this probe')
    for name, record in meta['files'].items():
        path = source.parent / name
        if path.stat().st_size != record['bytes'] or sha256(path) != record['sha256']:
            raise ValueError('Source prediction changed')
    output.mkdir(parents=True)
    started = time.monotonic()
    archive = output / 'prediction.h5'
    checks = {}
    # Explicit little-endian float32 and raw uint8: no quantization, rounding,
    # downsampling, sparsification or omitted rows/columns.
    with h5py.File(archive, 'x') as handle:
        for name, dataset, dtype in [('relative_cna.bin', 'signal', '<f4'), ('callable_mask.bin', 'mask', 'u1')]:
            if meta['files'][name]['bytes'] != n * g * np.dtype(dtype).itemsize:
                raise ValueError('Source byte length differs from shape')
            values = np.memmap(source.parent / name, mode='r', dtype=dtype, shape=(n, g))
            target = handle.create_dataset(dataset, shape=(n, g), dtype=dtype,
                chunks=(min(128, n), min(512, g)), compression='gzip', compression_opts=1,
                shuffle=True, fletcher32=True)
            logical_hash = hashlib.sha256()
            try:
                for start in range(0, n, 128):
                    block = values[start:start + 128]
                    target[start:start + len(block)] = block
                    logical_hash.update(block.tobytes(order='C'))
            finally:
                values._mmap.close()
            if logical_hash.hexdigest() != meta['files'][name]['sha256']:
                raise ValueError('Source changed during archive write')
            checks[dataset] = {'logical_file': name, 'dtype': dtype, 'sha256': logical_hash.hexdigest()}
    packed_seconds = time.monotonic() - started
    verify_started = time.monotonic()
    with h5py.File(archive, 'r') as handle:
        for dataset, record in checks.items():
            digest = hashlib.sha256()
            for start in range(0, n, 128):
                digest.update(np.ascontiguousarray(handle[dataset][start:start + 128], dtype=record['dtype']).tobytes())
            if digest.hexdigest() != record['sha256']:
                raise ValueError('Decoded archive differs at byte level')
    for name in ('observation_indices.npy', 'gene_indices.npy'):
        shutil.copyfile(source.parent / name, output / name)
        if sha256(output / name) != meta['files'][name]['sha256']:
            raise ValueError('Archive index differs')
    if sha256(source) != original_hash:
        raise ValueError('Source manifest changed')
    payload = meta['files']['relative_cna.bin']['bytes'] + meta['files']['callable_mask.bin']['bytes']
    result = {'status': 'verified_lossless_probe', 'source': str(source),
        'source_manifest_sha256': original_hash, 'shape': [n, g], 'checks': checks,
        'archive_sha256': sha256(archive), 'logical_matrix_bytes': payload,
        'archive_file_bytes': archive.stat().st_size, 'archive_to_logical_ratio': archive.stat().st_size / payload,
        'pack_seconds': packed_seconds, 'decode_verify_seconds': time.monotonic() - verify_started,
        'source_files_retained': True, 'integrated_with_harness': False,
        'policy': 'Byte-exact gzip level 1 + shuffle + Fletcher32 chunks; all float32 payload bits and mask bytes verified against original file SHA256. Source files are retained and ordinary candidate outputs are unchanged.',
        'limitations': ['One prediction is not a compression guarantee for all data.',
                        'Prototype only: this archive is not accepted by the current prediction reader or substituted into historical runs.']}
    write_json(output / 'result.json', result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
