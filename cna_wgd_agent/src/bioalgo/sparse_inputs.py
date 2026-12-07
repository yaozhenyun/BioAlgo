"""Portable, whitelisted sparse inputs for isolated candidate processes."""
import numpy as np
from pathlib import Path

from .observations import ObservationReader
from .util import sha256, write_json

AXES = ('chromosomes', 'starts', 'ends', 'spot_ids', 'section_ids', 'gene_ids', 'reference_mask')


def export_sparse_candidate_inputs(observation_manifest, workspace, *, block_rows=256):
    """Export RNA-only inputs, without source H5AD annotations or source paths.

    Standalone readers need only numpy/scipy. Flat little-endian CSR buffers can
    be memory-mapped, so input size need not equal process resident memory.
    This is an explicit new contract, not an implicit change to legacy input.npz.
    """
    workspace = Path(workspace)
    with ObservationReader(observation_manifest) as reader:
        if reader.manifest.get('information_tier') not in {'rna_reference_free', 'reference_free', 'rna_supplied_reference', 'supplied_reference'}:
            raise ValueError('Explicit RNA-only information tier required')
        if reader.shape[1] > np.iinfo(np.int32).max:
            raise ValueError('Gene axis exceeds portable int32 index format')
        if reader.manifest.get('count_mask_kind') != 'all_assayed' and not reader.axes['count_mask'].all():
            raise ValueError('Portable CSR contract currently requires all-assayed counts; missingness cannot become zero')
        workspace.mkdir(parents=True, exist_ok=False)
        np.savez_compressed(workspace / 'axes.npz', **{k: reader.axes[k] for k in AXES})
        indptr = np.zeros(reader.shape[0] + 1, dtype='<i8')
        nnz = 0
        with (workspace / 'counts_data.bin').open('wb') as values, (workspace / 'counts_indices.bin').open('wb') as indices:
            for start, stop, block in reader.blocks(block_rows):
                values.write(block.data.astype('<i8', copy=False).tobytes())
                indices.write(block.indices.astype('<i4', copy=False).tobytes())
                indptr[start + 1:stop + 1] = block.indptr[1:] + nnz
                nnz += block.nnz
        np.save(workspace / 'counts_indptr.npy', indptr, allow_pickle=False)
        files = {name: {'sha256': sha256(workspace / name), 'bytes': (workspace / name).stat().st_size}
                 for name in ('axes.npz', 'counts_data.bin', 'counts_indices.bin', 'counts_indptr.npy')}
        target = workspace / 'input.json'
        write_json(target, {'schema_version': '1.0', 'input_format': 'bioalgo_csr_v1', 'shape': list(reader.shape),
            'nnz': nnz, 'data_dtype': '<i8', 'indices_dtype': '<i4', 'files': files,
            'axes_file': 'axes.npz', 'data_file': 'counts_data.bin', 'indices_file': 'counts_indices.bin',
            'indptr_file': 'counts_indptr.npy', 'count_mask_kind': 'all_assayed',
            'counts_units': 'integer_gene_counts', 'genome_build': reader.manifest['genome_build'],
            'interval_convention': '0-based-half-open',
            'information_tier': reader.manifest['information_tier'],
            'approved_inputs': 'RNA counts, genomic axes and supplied reference mask only'})
        return target
