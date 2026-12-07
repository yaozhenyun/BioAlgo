# Sparse high-resolution observation inputs

Full SPATCH observations use an explicit `h5ad_csr_view` observation contract.
The eight aggregated matrices and four source-QC native matrices can be read
without materializing an observations-by-genes dense array. Existing dense NPZ
inputs retain their previous contract. Dense-only candidates are not automatically
compatible with this new format.

Each canonical directory contains:

- `manifest.json`: genome, coordinate units, information tier, provenance and hashes.
- `axes.npz`: selected source row/gene indices, canonical genomic axes, IDs,
  coordinates and the explicitly supplied reference mask.
- `counts.h5ad`: immutable hard link to verified source counts. It must never be
  opened for mutation; changing it also changes the linked source file.
- `verification/`: full-count block-read verification and per-gene totals.

Source H5AD files may contain annotations. They are trusted preprocessing inputs,
and must not be mounted directly into an algorithm workspace. Use the whitelisted
export below. No independent normal labels have been supplied for this panel, so
its reference masks are entirely false. RNA annotations are not DNA truth.

## Block access in bioalgo

```python
from bioalgo.observations import ObservationReader

with ObservationReader("/absolute/path/manifest.json") as observation:
    for start, stop, counts in observation.blocks(block_rows=256):
        # counts is an int64 scipy CSR matrix; axes share its canonical order.
        gene_ids = observation.axes["gene_ids"]
        spot_ids = observation.axes["spot_ids"][start:stop]
        # Process this block. Do not call toarray() on the full dataset.
```

Files are hash-checked by default. Row membership, gene membership, genomic order,
counts and axes are validated. All-assayed semantics apply only to the source's
measured mapped genes. A count of zero is observed; a gene absent from a targeted
panel is absent from the gene axis, not filled with zeros. Spatial coordinates use
micrometers. Aggregated coordinates are the centers of the fixed 16/32 um grids.

Full read-only verification is exposed through the CLI:

```bash
bash scripts/bioalgo.sh benchmark inspect-observations \
  --observation /absolute/path/manifest.json --output /absolute/path/new-verification
```

This verifies data transport and counts, not biological correctness or accuracy.

## Standalone candidate input

```bash
bash scripts/bioalgo.sh benchmark export-sparse-input \
  --observation /absolute/path/manifest.json --workspace /absolute/path/new-workspace
```

The workspace contains `input.json`, `axes.npz`, `counts_data.bin`,
`counts_indices.bin` and `counts_indptr.npy`. Format `bioalgo_csr_v1` uses
little-endian int64 counts, little-endian int32 CSR gene indices and an int64
row-pointer NPY array. The JSON records shape, nonzero count, dtypes and hashes.
Only RNA counts, genomic axes, spot/section IDs and the reference mask are exported.
Coordinates, morphology, source annotations, source paths and truth are excluded
from this RNA-only information tier.

An algorithm can memory-map the buffers using numpy and construct scipy CSR row
blocks. It needs no bioalgo or AnnData dependency. Empty matrices have zero-byte
data/index buffers; readers must handle this case without memory-mapping an empty
file. Inputs containing missing count entries are rejected by this export version,
because treating missing entries as assayed zeros would change their meaning.

`scripts/sparse_input_probe.py` demonstrates standalone input consumption and
computes full per-gene totals. `scripts/verify_spatch_sparse_export.py` executes it
with `JobRunner` in Docker and compares totals against canonical verification.
It is an input transport diagnostic, **not a CNA algorithm or accuracy baseline**.
The old `candidate.py --input input.npz` live-development contract still applies to
old candidates; new candidates must explicitly implement `bioalgo_csr_v1`.

Canonical dataset membership is recorded under
`data/st_cnabench/observations/SPATCH_COAD/catalog.json`. Per-resolution count
conservation is independently cross-checked by
`scripts/verify_spatch_sparse_catalog.py`. Source data and older reports are
preserved. No subsampling is used to make high-resolution inputs fit memory.
`bash scripts/bioalgo.sh data list` discovers these manifests and their verification
receipts. It does not reread every count on each listing; use the inspection command
above when fresh full-file verification is needed.

## Block prediction output and retention gate

Sparse-compatible candidates write `prediction.json` plus four files:
`relative_cna.bin` (little-endian float32, row-major), `callable_mask.bin`
(one uint8 byte per entry, strictly 0 or 1), `observation_indices.npy` and
`gene_indices.npy`. Format `bioalgo_relative_cna_v1` declares shape, hashes,
sizes, `signal_units: log2_relative_expression`, and the SHA256 of `input.json`.
Index arrays are unique, increasing subsets of the full input axes. Outputs may
filter observations or genes but must expose which ones were retained. Finite
signals are required wherever the callability mask is true. Empty outputs are
valid representations of a failed/uncallable result, not successful evaluation.

`scripts/apply_sparse_candidate.py` runs a supplied implementation with
`candidate.py --input input.json --output OUTPUT_DIRECTORY` in Docker. The wrapper
validates provenance, hashes, every output block and all retained indices. It
records preprocessing observation/gene retention separately from prediction
callability. For the high-resolution panel, fewer than 10% of the input
observations retained after preprocessing fails the paper's feasibility gate;
exactly 10% passes this gate. Passing is not evidence of CNA accuracy. A run that
retains observations but calls no entries is not eligible for performance
comparison. Resource usage measures the candidate Python process including input
verification and output serialization, excluding host export/container startup.

`bioalgo benchmark export-profile` recognizes canonical sparse observations and
uses blockwise predictions. Its coverage denominator remains the full eligible
input population, including filtered/uncalled observations and excluding supplied
calibration references. A method cannot improve coverage by dropping difficult
rows. Relative per-gene means have the same existing ST-CNABench profile interface;
DNA accuracy remains gated on independent truth and verified sample pairing.

`algorithms/streaming_rna_reference_v1/candidate.py` is an explicitly supplied
engineering port of the project's existing `reference.infer_relative`, with
fixed windows of either 1 or 9 genes. It is not a new autonomous agent-generated
method or an implementation of a published CNA caller. It normalizes to counts
per 10,000, uses the mean supplied-reference profile (or mean all-input profile
when no references exist), computes a log2 ratio with 0.5 pseudocount, applies
chromosome-local smoothing, and median-centers each row. It filters zero-depth
observations only. All-input centering can remove shared clonal changes and
transcriptional differences can resemble CNA. It makes no absolute-copy, tumor
classification, clone, or WGD claim. Small fixtures verify numerical agreement
with the old dense reference for both windows and centering modes.

## QC100 inputs and published RNA consensus

The complete revised panel is under
`data/st_cnabench/observations/SPATCH_COAD_QC100/catalog.json` (12 inputs).
It retains source `high_quality==1` observations with at least 100 detected
original gene-expression features before aggregation. Original source-QC-only
inputs and results are preserved. `bioalgo data list` exposes both variants and
prefers the complete `paper_qc100` variant. This is a full-tissue extension; paper
ROI coordinates remain unavailable. The separate cross-resolution report verifies
identical mapped per-gene totals at native, 16 um and 32 um resolutions.

The official figure Source Data supplies a patient-matched scRNA consensus:
`data/st_cnabench/references/SPATCH_COAD_published_scrna_consensus/reference.json`.
Its 7,391 hg38 100 kb bins encode loss (-1), neutral **or uncertain** (0), and gain
(+1). Zero must not be treated as confirmed diploid. This is not independent DNA,
allele-specific or WGD truth. The following command consumes exported profiles:

```bash
bash scripts/bioalgo.sh benchmark rna-proxy \
  --profile MethodA=/absolute/path/to/profile.json \
  --reference data/st_cnabench/references/SPATCH_COAD_published_scrna_consensus/reference.json \
  --output runs/new-rna-proxy-evaluation
```

The adapter traces input fingerprints to registered SPATCH observations, requires
methods to use the same input, rechecks the reference against the publisher table,
then invokes pinned ST-CNABench mapping and metrics on shared bins. It reports
reference coverage and preserves the uncertain-zero semantics. Maximum F1 is an
evaluation oracle; correlation is against ordinal RNA consensus, not DNA copy
ratio. In suite JSON, use task `rna_proxy_profile`, a method-to-profile `inputs`
map, and the RNA reference manifest in `truth`. Keep `cna_profile` as a separate
DNA task with an explicit missing-data reason when appropriate. RNA concordance
does not satisfy the DNA accuracy requirement.
