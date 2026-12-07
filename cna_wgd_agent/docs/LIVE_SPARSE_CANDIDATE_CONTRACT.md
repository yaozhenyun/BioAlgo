# Sparse candidate development and evaluation

The portable input contract is `bioalgo_csr_v1`; the output contract is
`bioalgo_relative_cna_v1`. The exact model-facing specification is
`src/bioalgo/live_sparse.py::SPARSE_CANDIDATE_CONTRACT`. The selectable live
configuration is `configs/live_sparse_benchmark.yaml`.

1. `live.run_live` freezes the real protocol and chooses the configured I/O
   contract before requesting the plan, research or candidate implementations.
2. The developer writes its own standalone `candidate.py` and `design.md`.
   The harness supplies a format specification, never replacement inference code.
3. `live._run_candidate` exports whitelisted simulation observations as CSR,
   executes the candidate in the registered environment, and validates its binary
   predictions. Small simulation predictions receive an explicit host scoring
   view so existing E1 definitions and all original axes remain unchanged.
4. Development-only failures can trigger bounded repairs. Candidate source
   hashes, I/O contract and explicit NPZ-to-CSR conversion are recorded together.
5. Selected implementations run unchanged on the sealed simulation panel and
   then the frozen real panel. `real_execution.run_real_panel` consumes their
   recorded CSR contract, exports profiles/optional outputs and runs the suite.
6. Only the final critic sees real results. There is no real-result repair loop.

Input files are `input.json`, `axes.npz`, `counts_data.bin`,
`counts_indices.bin` and `counts_indptr.npy`. They contain RNA counts, genomic
axes, IDs and a supplied reference mask only. All-assayed sparse zeros mean
observed zero counts. Spatial coordinates, source H5AD annotations, truth,
model credentials and evaluator code are not candidate inputs.

Candidate output consists of `prediction.json`, `relative_cna.bin`,
`callable_mask.bin`, `observation_indices.npy` and `gene_indices.npy`.
Hashes, dimensions, ordering, unique retained indices, input identity, finite
called values and mask bytes are checked. Filtering and abstention do not
remove entries from the original evaluation denominator. Real feasibility's
10% observation retention rule remains separate from callability and accuracy.

The dense scoring bridge cannot accept real observations, sparse H5AD views or
simulations exceeding one million entries. It exists only to keep the current
small simulation evaluator unchanged. Large real evaluation stays blockwise.

An independent runnable integration check is
`scripts/verify_live_sparse_bridge.py --output NEW_DIRECTORY`, run using the
dedicated WSL Conda environment. It deliberately uses the existing unchanged
engineering reference and never calls the model. Successful execution of that
script is evidence of Docker I/O and evaluation connectivity, not evidence that
the model generated a new algorithm or achieved independent DNA accuracy.

The completed check at `runs/verify-live-sparse-bridge-20260924/result.json`
verified 5,760 callable simulated entries and one real application on all
49,822 Xenium observations by 4,774 genes. Its real suite remains partial:
two tasks completed, seven lack matched evidence and four are unsupported.
All 49 selected interface/orchestration tests passed. There were zero project
model calls and no new downloads. An actual model-generated CSR cycle remains
unverified because the current ordinary and interactive WSL processes have no
model key loaded; the check did not fabricate an API response or replace a
generated candidate with the engineering reference.
