"""Blockwise port of bioalgo.reference.infer_relative, an engineering baseline.

Uses all observations as an RNA centering population when references are absent.
That population is not claimed to be normal or diploid. No CNA integer states,
tumor labels, independent DNA accuracy, or WGD are inferred here.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.ndimage import uniform_filter1d


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(part)
    return value.hexdigest()


class Input:
    def __init__(self, path):
        self.path = Path(path)
        self.meta = json.loads(self.path.read_text())
        m = self.meta
        if (m['input_format'] != 'bioalgo_csr_v1' or m['count_mask_kind'] != 'all_assayed'
                or m['data_dtype'] != '<i8' or m['indices_dtype'] != '<i4'):
            raise ValueError('Explicit portable CSR counts required')
        for name, record in m['files'].items():
            p = self.path.parent / name
            if p.stat().st_size != record['bytes'] or digest(p) != record['sha256']:
                raise ValueError('Input artifact hash mismatch')
        self.shape = tuple(m['shape'])
        def mapped(name, dtype):
            return np.memmap(self.path.parent / name, mode='r', dtype=dtype) if m['nnz'] else np.empty(0, dtype=dtype)
        self.data = mapped(m['data_file'], '<i8')
        self.indices = mapped(m['indices_file'], '<i4')
        self.ptr = np.load(self.path.parent / m['indptr_file'], allow_pickle=False, mmap_mode='r')
        with np.load(self.path.parent / m['axes_file'], allow_pickle=False) as axes:
            self.axes = {k: axes[k] for k in axes.files}
        if len(self.ptr) != self.shape[0] + 1 or self.ptr[0] != 0 or self.ptr[-1] != m['nnz'] or (np.diff(self.ptr) < 0).any():
            raise ValueError('Invalid sparse pointers')

    def blocks(self):
        for start in range(0, self.shape[0], 128):
            stop = min(start + 128, self.shape[0])
            lo, hi = int(self.ptr[start]), int(self.ptr[stop])
            block = sparse.csr_matrix((self.data[lo:hi], self.indices[lo:hi], self.ptr[start:stop + 1] - lo),
                                      shape=(stop - start, self.shape[1]))
            if (block.data < 0).any():
                raise ValueError('Nonnegative counts required')
            yield start, stop, block


def center_input(source):
    n, g = source.shape
    reference = source.axes['reference_mask']
    if reference.shape != (n,) or reference.dtype != bool:
        raise ValueError('Invalid reference mask')
    chosen = reference if reference.any() else np.ones(n, bool)
    summed = np.zeros(g, dtype=np.float64)
    depths = np.zeros(n, dtype=np.int64)
    for start, stop, counts in source.blocks():
        depth = np.asarray(counts.sum(axis=1)).ravel()
        depths[start:stop] = depth
        norm = counts.multiply((10000. / np.maximum(depth, 1))[:, None]).tocsr()
        summed += np.asarray(norm[chosen[start:stop]].sum(axis=0)).ravel()
    return summed / chosen.sum(), depths


def transform_block(counts, center, chromosomes, window):
    counts = counts.toarray().astype(np.float64)
    depth = counts.sum(axis=1)
    normalized = counts / np.maximum(depth[:, None], 1) * 10000.
    raw = np.log2((normalized + .5) / (center[None, :] + .5))
    signal = np.empty_like(raw)
    for chromosome in np.unique(chromosomes):
        columns = np.flatnonzero(chromosomes == chromosome)
        signal[:, columns] = uniform_filter1d(raw[:, columns], size=min(window, len(columns)), axis=1, mode='nearest')
    signal -= np.median(signal, axis=1, keepdims=True)
    return signal.astype('<f4')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--window', type=int, choices=[1, 9], default=9)
    args = parser.parse_args()
    source = Input(args.input)
    center, depths = center_input(source)
    rows = np.flatnonzero(depths > 0)
    genes = np.arange(source.shape[1], dtype=np.int64)
    args.output.mkdir(parents=True, exist_ok=True)
    np.save(args.output / 'observation_indices.npy', rows, allow_pickle=False)
    np.save(args.output / 'gene_indices.npy', genes, allow_pickle=False)
    with (args.output / 'relative_cna.bin').open('wb') as values, (args.output / 'callable_mask.bin').open('wb') as masks:
        for start, stop, counts in source.blocks():
            retained = depths[start:stop] > 0
            if retained.any():
                signal = transform_block(counts[retained], center, source.axes['chromosomes'], args.window)
                if not np.isfinite(signal).all():
                    raise ValueError('Nonfinite baseline output')
                values.write(signal.tobytes())
                masks.write(np.ones(signal.shape, dtype='u1').tobytes())
    names = ('relative_cna.bin', 'callable_mask.bin', 'observation_indices.npy', 'gene_indices.npy')
    files = {name: {'bytes': (args.output / name).stat().st_size, 'sha256': digest(args.output / name)} for name in names}
    record = {'prediction_format': 'bioalgo_relative_cna_v1', 'shape': [len(rows), len(genes)],
              'input_sha256': digest(args.input), 'signal_units': 'log2_relative_expression', 'files': files,
              'method': {'name': 'streaming_rna_reference_v1', 'origin': 'engineering port of bioalgo.reference.infer_relative',
                         'window_genes': args.window, 'normalization': 'counts per 10000', 'pseudocount': .5,
                         'centering': 'mean supplied-reference normalized expression' if source.axes['reference_mask'].any() else 'mean all-input normalized expression, not a known normal baseline',
                         'row_centering': 'median log2 relative signal after chromosome-local smoothing',
                         'observation_filter': 'nonzero total counts only', 'gene_filter': 'none',
                         'limitations': ['Shared clonal changes can be removed by all-input centering.',
                                         'Transcriptional differences can resemble relative CNA.',
                                         'No absolute copy, tumor labels, clone labels or WGD inference.']}}
    (args.output / 'prediction.json').write_text(json.dumps(record, indent=2))
    print(json.dumps({'status': 'completed', 'shape': record['shape'], 'window': args.window}), flush=True)


if __name__ == '__main__':
    main()
