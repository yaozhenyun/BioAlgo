# Full P6 Visium rep1 input

`data/st_cnabench/observations/P6_vis_rep1_full/` replaces size truncation with
an explicit sparse view of all locally acquired P6 rep1 counts. It is the same
physical section as `data/P6_vis_rep1/prepared/`, which remains unchanged for
historical reproducibility. It is not another patient or a new biological replicate.

| Item | Prepared coverage |
|---|---:|
| Source tissue spots | 3,712 of 3,712 |
| Original source features preserved | 38,606 |
| Expressed uniquely mapped autosomal genes in the view | 19,755 |
| Counts in the prepared view | 10,400,295 |
| Supplied RNA-derived calibration references | 1,234 |
| Newly downloaded bytes | 0 |

The preparation verifies every acquired file against the existing archive receipt
and checks the pinned ST-CNABench annotation hash. Barcodes join counts, original
pixel coordinates and calibration metadata by ID; unrelated row ordering cannot
be treated as alignment. All observed count barcodes are in tissue. No additional
size-based spot or gene sampling occurs.

The original count matrix remains complete in `source_counts.h5ad` as integer
CSR. `axes.npz` defines the ordered gene/row view without embedding dense counts.
Every prepared count block was compared with the corresponding source slice,
then reread through the standard observation verifier. `gene_selection.tsv`
documents 6,161 unmapped stable IDs, 1,146 non-autosomal features and 11,544 genes
unexpressed in retained tissue. Low but nonzero expression is not removed by an
arbitrary count threshold. Annotation starts are converted from 1-based to
zero-based half-open, with the upstream's unspecified annotation release retained
as a limitation. This is an explicit input preparation, not a claim to reproduce
every published caller's preprocessing.

The source marker/SPACET `normal` annotations form `reference_mask` only. They
are not independent tumor-normal ground truth and are not scored as such. The
1,234 calibration spots remain part of inference input; sample-profile export
uses the 2,478 non-calibration spots. No per-spot DNA labels, clone assignments
or historical WGD truth are manufactured. The official FACETS VCF and paired
WES count tables have now been acquired through Windows networking and independently
validated. Use `configs/real_benchmark_p6_full_dna.json` for new evaluations with
the bulk DNA reference; see `P6_DNA_REFERENCE.md`. The older protocol/report below
preserves the earlier state before that reference was available.

To apply a frozen CSR candidate panel in WSL:

```bash
bash scripts/bioalgo.sh benchmark run-candidates \
  --protocol configs/real_benchmark_p6_full.json \
  --candidates configs/candidates_streaming_reference.json \
  --output runs/NEW-P6-FULL-RUN
```

The supplied panel is an existing engineering reference, not a published caller
or a newly model-generated algorithm. The protocol explicitly includes all 15
current task identifiers, with unavailable evidence and inapplicable tasks stated
separately. Real-input execution and resource measurements do not establish DNA
accuracy. `bioalgo data list` exposes the full view as P6's preferred local input.
The original NPZ live configuration still selects its historical capped view;
CSR live development can select this full protocol with
`candidate_io_contract: bioalgo_csr_v1` and
`real_benchmark_protocol: configs/real_benchmark_p6_full.json`.

Preparation is reproducible using `scripts/prepare_p6_full_observations.py
--output NEW_DIRECTORY` in the dedicated WSL Conda environment. Existing output
directories are rejected. Count/source verification is recorded in
`preparation.json` and `verification/result.json`; input discovery is recorded in
`runs/verify-p6-full-intake-20260924/receipt.json`.

## Executed verification

The prepared files total **18,546,784 bytes** (about 17.7 MiB). Thirty-eight
selected preparation, sparse-input and acquisition tests passed. The actual
Docker panel at `runs/benchmark-p6-full-20260924/` completed both engineering
configurations. Each retained/called all 73,330,560 entries, and exported all
19,755 genes over the 2,478 non-calibration spots. Candidate code was unchanged.

All 15 declared tasks remain in the final denominator: one resource task
completed, eight tasks lack matched evidence, and six are unsupported. The
suite's `partial` status and nonzero CLI exit indicate incomplete biological
coverage, not failed candidate execution. There is no DNA-accuracy score.
The result SHA256 is
`36cfa5af522170207c4be16c8fc6a7bbbffccd0cebc90ff859e78fdee598b123`.
There were zero project model API calls and zero new downloads. Single-run
resource captures are retained for reproducibility, not a robust speed ranking.
