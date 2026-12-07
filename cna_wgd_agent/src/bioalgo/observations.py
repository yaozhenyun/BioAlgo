"""Block access to canonical observations; never implicitly densify sparse counts."""
from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
from scipy import sparse

from .contracts import ObservationManifest
from .paths import resolve_artifact
from .util import sha256, write_json


def local_file(directory, name):
    path = resolve_artifact(name, base=directory).resolve()
    if not path.is_relative_to(directory.resolve()):
        raise ValueError('Observation artifact must remain inside its manifest directory')
    return path


class ObservationReader:
    """Context-managed observation axes and counts, bounded by requested rows.

    H5AD views select frozen source rows and gene columns. Zero is an observed
    count, not missingness. Source annotations are never returned in ``axes``.
    Legacy NPZ remains eager because its compressed storage is not row-seekable.
    """

    def __init__(self, manifest_path, *, verify_hashes=True):
        self.path = resolve_artifact(manifest_path)
        if self.path.is_dir():
            self.path /= 'manifest.json'
        self.path = self.path.resolve()
        self.manifest = json.loads(self.path.read_text())
        ObservationManifest.model_validate(self.manifest)
        self.storage = self.manifest.get('storage_format', 'npz')
        axes_path = local_file(self.path.parent, self.manifest['arrays_file'])
        if verify_hashes and self.manifest.get('arrays_sha256') and sha256(axes_path) != self.manifest['arrays_sha256']:
            raise ValueError('Observation axes hash mismatch')
        with np.load(axes_path, allow_pickle=False) as data:
            self.axes = {k: data[k] for k in data.files}
        self.h5 = None
        try:
            if self.storage == 'h5ad_csr_view':
                counts_path = local_file(self.path.parent, self.manifest['counts_file'])
                if verify_hashes and sha256(counts_path) != self.manifest['counts_sha256']:
                    raise ValueError('Observation counts hash mismatch')
                self.h5 = h5py.File(counts_path, 'r')
                self.x = self.h5['X']
                if self.x.attrs.get('encoding-type') != 'csr_matrix':
                    raise ValueError('CSR H5AD counts required')
                source_shape = tuple(self.x.attrs['shape'])
                self.rows = self.axes.pop('source_row_indices')
                self.cols = self.axes.pop('source_gene_indices')
                for name, indices, bound in [('row', self.rows, source_shape[0]), ('gene', self.cols, source_shape[1])]:
                    if (indices.ndim != 1 or not np.issubdtype(indices.dtype, np.integer) or not len(indices)
                            or (indices < 0).any() or (indices >= bound).any() or len(np.unique(indices)) != len(indices)):
                        raise ValueError('Invalid source ' + name + ' selection')
                if (np.diff(self.rows) <= 0).any():
                    raise ValueError('Source rows must be strictly increasing')
                self.ptr = self.x['indptr'][:]
                if (self.ptr.shape != (source_shape[0] + 1,) or self.ptr[0] != 0 or (np.diff(self.ptr) < 0).any()
                        or self.ptr[-1] != len(self.x['data']) or len(self.x['indices']) != len(self.x['data'])):
                    raise ValueError('Invalid CSR row pointers')
                self.source_n_genes = source_shape[1]
                self.shape = (len(self.rows), len(self.cols))
                if 'counts' in self.axes or 'count_mask' in self.axes:
                    raise ValueError('Sparse view metadata must not contain dense counts or mask')
            else:
                self.shape = self.axes['counts'].shape
            self._validate_axes()
        except BaseException:
            self.close()
            raise

    def _validate_axes(self):
        if len(self.shape) != 2 or min(self.shape) <= 0:
            raise ValueError('Nonempty two-dimensional observation matrix required')
        n, g = self.shape
        for key in ('spot_ids', 'section_ids', 'reference_mask'):
            if self.axes[key].shape != (n,):
                raise ValueError('Invalid observation axis: ' + key)
        for key in ('gene_ids', 'chromosomes', 'starts', 'ends'):
            if self.axes[key].shape != (g,):
                raise ValueError('Invalid gene axis: ' + key)
        for key in ('spot_ids', 'gene_ids'):
            if len(np.unique(self.axes[key])) != len(self.axes[key]):
                raise ValueError('Duplicate ' + key)
        if self.axes['reference_mask'].dtype != bool:
            raise ValueError('Reference mask must be boolean')
        if self.axes['coordinates'].shape != (n, 2) or not np.isfinite(self.axes['coordinates']).all():
            raise ValueError('Finite spatial coordinates required')
        starts, ends = self.axes['starts'], self.axes['ends']
        if not np.issubdtype(starts.dtype, np.integer) or not np.issubdtype(ends.dtype, np.integer) or (starts < 0).any() or (ends <= starts).any():
            raise ValueError('Invalid gene intervals')
        for chrom in np.unique(self.axes['chromosomes']):
            if (np.diff(starts[self.axes['chromosomes'] == chrom]) < 0).any():
                raise ValueError('Gene intervals not ordered within chromosome')
        if 'count_mask' in self.axes and (self.axes['count_mask'].shape != self.shape or self.axes['count_mask'].dtype != bool):
            raise ValueError('Invalid count mask')
        if self.manifest.get('prepared_shape') and list(self.shape) != self.manifest['prepared_shape']:
            raise ValueError('Declared observation shape differs from stored axes')

    def read_counts(self, start, stop):
        if not 0 <= start < stop <= self.shape[0]:
            raise ValueError('Invalid observation row range')
        if self.h5 is None:
            block = sparse.csr_matrix(self.axes['counts'][start:stop])
        else:
            selected = self.rows[start:stop]
            # Bound source reads even for selections separated by very large gaps.
            pieces, offset = [], 0
            while offset < len(selected):
                first = int(selected[offset])
                limit = int(np.searchsorted(selected, first + 4096, side='left'))
                last = int(selected[limit - 1]) + 1
                lo, hi = int(self.ptr[first]), int(self.ptr[last])
                indices = self.x['indices'][lo:hi]
                if (indices < 0).any() or (indices >= self.source_n_genes).any():
                    raise ValueError('Invalid CSR column indices')
                source = sparse.csr_matrix((self.x['data'][lo:hi], indices, self.ptr[first:last + 1] - lo),
                                          shape=(last - first, self.source_n_genes))
                pieces.append(source[selected[offset:limit] - first][:, self.cols])
                offset = limit
            block = sparse.vstack(pieces, format='csr')
        values = block.data
        if not np.isfinite(values).all() or (values < 0).any() or not np.equal(values, np.floor(values)).all():
            raise ValueError('Finite nonnegative integer counts required')
        if values.size and values.max() >= 2**63:
            raise ValueError('Counts exceed int64 range')
        # Promote before duplicate summation to avoid narrow-integer overflow.
        block = block.astype(np.int64)
        block.sum_duplicates()
        block.eliminate_zeros()
        block.sort_indices()
        if (block.data < 0).any():
            raise ValueError('Count overflow during duplicate summation')
        return block

    def read_mask(self, start, stop):
        if not 0 <= start < stop <= self.shape[0]:
            raise ValueError('Invalid observation row range')
        if self.manifest.get('count_mask_kind') == 'all_assayed':
            return np.ones((stop - start, self.shape[1]), dtype=bool)
        return self.axes['count_mask'][start:stop]

    def blocks(self, block_rows=256):
        if not isinstance(block_rows, int) or block_rows <= 0:
            raise ValueError('Positive integer block size required')
        for start in range(0, self.shape[0], block_rows):
            stop = min(start + block_rows, self.shape[0])
            yield start, stop, self.read_counts(start, stop)

    def close(self):
        if self.h5 is not None:
            self.h5.close()
            self.h5 = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def inspect_observations(manifest_path, output, *, block_rows=256):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    with ObservationReader(manifest_path) as reader:
        totals = np.zeros(reader.shape[1], dtype=np.int64)
        nnz, zeros, maximum = 0, 0, 0
        for _, _, block in reader.blocks(block_rows):
            totals += np.asarray(block.sum(axis=0)).ravel()
            nnz += block.nnz
            zeros += int((np.diff(block.indptr) == 0).sum())
            maximum = max(maximum, int(block.data.max(initial=0)))
        np.save(output / 'gene_totals.npy', totals, allow_pickle=False)
        result = {'status': 'completed', 'dataset_id': reader.manifest['id'], 'storage_format': reader.storage,
                  'shape': list(reader.shape), 'nnz': nnz, 'zero_count_rows': zeros, 'max_count': maximum,
                  'total_counts': int(totals.sum()), 'manifest_sha256': sha256(reader.path),
                  'gene_totals_sha256': sha256(output / 'gene_totals.npy'), 'block_rows': block_rows,
                  'scope': 'Full observation input verification; not algorithm or biological accuracy evaluation'}
        write_json(output / 'result.json', result)
        return result
