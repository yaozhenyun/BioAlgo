"""Explicit portable candidate contract and bounded simulation scoring bridge."""
from pathlib import Path

import numpy as np

from .observations import ObservationReader
from .sparse_predictions import BlockPredictionReader
from .util import read_json, sha256, write_json


SPARSE_CANDIDATE_CONTRACT = """Write candidate.py and design.md. This is an engineering candidate, not a scientific discovery claim.
Implement a standalone Python CLI: candidate.py --input INPUT_JSON --output OUTPUT_DIRECTORY.
Only numpy, scipy, scikit-learn and Python standard library are installed. No package installation or network.
Use only integer RNA counts, genomic axes and reference_mask. No coordinates/images/alleles/DNA/private truth.
Input is bioalgo_csr_v1: JSON has shape [n_spots,n_genes], nnz, data_dtype '<i8', indices_dtype '<i4',
data_file, indices_file, indptr_file, axes_file and files mapping filenames to {sha256,bytes}.
Resolve these files relative to INPUT_JSON.parent and verify hashes/sizes by streaming reads.
counts_data.bin is little-endian int64 nonnegative values; counts_indices.bin is little-endian int32 columns;
counts_indptr.npy is int64 CSR row pointers (length n_spots+1). Use numpy.memmap for nonempty binary buffers;
handle nnz=0 using empty arrays. Load NPY/NPZ with allow_pickle=False.
axes.npz contains chromosomes, starts, ends, spot_ids, section_ids, gene_ids and boolean reference_mask.
Genomic coordinates may tie: genes can share a start or an entire interval with distinct opaque gene_ids.
Reordering counts and every gene axis together must preserve predictions and callability after inverse reindexing, including tied coordinates.
Gene IDs identify columns; they are not biological labels or encoded genomic positions.
count_mask_kind=all_assayed: zero counts are observed zeros, not missing values.
Construct scipy.sparse.csr_matrix row blocks using data[ptr[start]:ptr[stop]], matching indices,
and ptr[start:stop+1]-ptr[start]. Never densify the whole counts or predictions matrix.
The real input may have hundreds of thousands of spots and tens of thousands of genes under 1 GiB RAM.
Use bounded row blocks (e.g. 64), streaming accumulators and on-disk output. Do not subsample to fit RAM.
Supplied references may be contaminated; when none exist use a documented RNA-only baseline assumption,
without treating every spot as normal. Develop robust relative CNA estimation under transcriptional confounding.
Output directory may already exist. Emit these four files:
  observation_indices.npy: sorted unique zero-based int64 retained input row indices;
  gene_indices.npy: sorted unique zero-based int64 retained input gene indices;
  relative_cna.bin: C-order little-endian float32 [n_retained_rows,n_retained_genes], log2_relative_expression;
  callable_mask.bin: same shape, uint8 bytes 0 or 1. Called values must be finite.
Write binary values in bounded row blocks, matching retained index order. Uncalled values may be NaN.
Also write prediction.json with prediction_format='bioalgo_relative_cna_v1', shape=[n_retained_rows,n_retained_genes],
input_sha256=SHA256 of the INPUT_JSON file bytes, signal_units='log2_relative_expression',
files mapping exactly the four output filenames to {sha256,bytes}, and optional method metadata.
Compute file hashes in chunks, not read_bytes on large files. Filtering/abstention stays in evaluation denominators;
real retention below 10% of input observations cannot support a performance comparison.
No integer copy-state, historical WGD or library-depth WGD proxy is justified. No hardcoded IDs/dimensions/predictions.
Do not import bioalgo/evaluator code or infer scenarios from filenames. Read the actual input at runtime.
The same code is first tested on small simulated CSR inputs and then on frozen real inputs, without real-result repairs.
The simulation check scores relative CNA only; optional real task outputs follow a separate contract when provided.
design.md must explain mechanism, baseline assumptions, filtering/callability, memory complexity and limitations.
"""


def simulation_prediction_view(observation_manifest, sparse_manifest, output, candidate_id):
    """Restore full simulated axes for the unchanged E1 evaluator, never real data.

    Dropped rows/genes remain uncalled, not neutral or removed from the denominator.
    The small host-side dense view is scoring-only and is not sent to candidates.
    """
    from .live import assemble_prediction

    meta = read_json(observation_manifest)
    if meta.get('origin') != 'simulation' or meta.get('real_data') or meta.get('storage_format', 'npz') != 'npz':
        raise ValueError('Dense scoring bridge is restricted to small NPZ simulations')
    with ObservationReader(observation_manifest) as obs:
        if obs.shape[0] * obs.shape[1] > 1_000_000:
            raise ValueError('Simulation scoring bridge exceeds one million entries')
        with BlockPredictionReader(sparse_manifest, obs) as pred:
            signal = np.full(obs.shape, np.nan, dtype=np.float32)
            mask = np.zeros(obs.shape, dtype=bool)
            for rows, values, calls in pred.blocks(64):
                signal[np.ix_(rows, pred.genes)] = values
                mask[np.ix_(rows, pred.genes)] = calls
        output = Path(output)
        output.mkdir(parents=True, exist_ok=False)
        raw = output / 'scoring_input.npz'
        np.savez_compressed(raw, relative_cna=signal, callable_mask=mask)
        origin = read_json(sparse_manifest)['origin']
        manifest = assemble_prediction(observation_manifest, raw, output, candidate_id, origin=origin)
        value = read_json(manifest)
        value['sparse_prediction_sha256'] = sha256(Path(sparse_manifest))
        value['scoring_bridge'] = 'Bounded simulation-only view; filtered entries remain uncalled on full input axes'
        write_json(manifest, value)
        return manifest
