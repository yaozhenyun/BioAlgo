"""Standalone container input probe; deliberately does not infer CNA or accuracy."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import sparse


def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    meta = json.loads(args.input.read_text())
    if meta['input_format'] != 'bioalgo_csr_v1' or meta['count_mask_kind'] != 'all_assayed':
        raise ValueError('Unsupported input contract')
    for name, info in meta['files'].items():
        path = args.input.parent / name
        if path.stat().st_size != info['bytes'] or digest(path) != info['sha256']:
            raise ValueError('Export hash mismatch')
    n, g = meta['shape']
    def mapped(name, dtype):
        return np.memmap(args.input.parent / name, mode='r', dtype=dtype) if meta['nnz'] else np.empty(0, dtype=dtype)
    values = mapped(meta['data_file'], meta['data_dtype'])
    indices = mapped(meta['indices_file'], meta['indices_dtype'])
    ptr = np.load(args.input.parent / meta['indptr_file'], mmap_mode='r', allow_pickle=False)
    with np.load(args.input.parent / meta['axes_file'], allow_pickle=False) as data:
        if set(data.files) != {'chromosomes', 'starts', 'ends', 'spot_ids', 'section_ids', 'gene_ids', 'reference_mask'}:
            raise ValueError('Unexpected or leaked candidate input field')
        if len(data['gene_ids']) != g or len(data['spot_ids']) != n:
            raise ValueError('Input axes mismatch')
    if len(ptr) != n + 1 or ptr[0] != 0 or ptr[-1] != meta['nnz'] or (np.diff(ptr) < 0).any():
        raise ValueError('Invalid exported pointers')
    totals = np.zeros(g, dtype=np.int64)
    zeros = 0
    for start in range(0, n, 256):
        stop = min(start + 256, n)
        lo, hi = int(ptr[start]), int(ptr[stop])
        block = sparse.csr_matrix((values[lo:hi], indices[lo:hi], ptr[start:stop + 1] - lo), shape=(stop - start, g))
        if (block.data < 0).any():
            raise ValueError('Negative exported counts')
        totals += np.asarray(block.sum(axis=0)).ravel()
        zeros += int((np.diff(block.indptr) == 0).sum())
    args.output.mkdir(parents=True, exist_ok=True)
    np.save(args.output / 'gene_totals.npy', totals, allow_pickle=False)
    result = {'status': 'completed', 'shape': [n, g], 'nnz': meta['nnz'], 'zero_count_rows': zeros,
              'total_counts': int(totals.sum()), 'claim': 'Input transport verification only; no algorithm accuracy'}
    (args.output / 'counts_summary.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
