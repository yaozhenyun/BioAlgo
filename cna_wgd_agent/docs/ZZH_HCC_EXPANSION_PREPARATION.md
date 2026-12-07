# Additional HCC preparation

This implements fresh preparation of CHC-1L/T, HCC-3L/T, HCC-4L/T, and ICC-1L
from the reviewed 84-file source transfer. They are four independent development
patients. Existing HCC-1 remains unchanged and is added to the final supplemental
protocol, yielding five patients and nine scored regions. No primary campaign
qualification gate is changed.

The source transfer manifest must retain its original bytes, SHA256
`0629b636665a506099c76daf11690532629be2a58968b76668ce99ac16916f8d`.
It maps to `source/spatial/...` and `source/wes/result_hg19/...` exactly. The
preparer rejects modified source manifests, source hashes, conflicting gene
axes, cross-patient references and unsuccessful or altered FACETS reruns.

## Runtime stages

Use the server's packed BioAlgo Python wrapper and an isolated copied FACETS R
runtime wrapper. Its interpreter and producer must be inside the BioAlgo root.
The producer remains the unchanged, already preserved
`data/spacna_hcc/source/metadata/cnv_facets.R`. Never invoke the original zzh
runtime wrapper or write into the original FACETS installation/results.

The entry point is `scripts/prepare_zzh_hcc_expansion.py`:

1. `plan-facets --source SOURCE --source-manifest MANIFEST --rscript COPIED_RSCRIPT --output FRESH_RERUN_DIR --plan FRESH_PLAN_JSON`
2. `run-facets --plan PLAN_JSON`
3. `export-normal --source SOURCE --source-manifest MANIFEST --rscript COPIED_RSCRIPT --output FRESH_NORMAL_EXPORT_DIR`
4. `prepare --source SOURCE --source-manifest MANIFEST --normal-exports NORMAL_EXPORT_DIR --facets-reruns RERUN_DIR --output FRESH_PREPARED_DIR --image CONTENT_ADDRESSED_CANDIDATE_IMAGE --hcc1-protocol MIGRATED_HCC1_PROTOCOL`

The source manifest must be an identical-byte copy **inside the project root**;
the runtime import's external manifest path is not an admitted artifact path.
For parallel preparation while FACETS fits run, use `prepare-observations`
with source/manifest/normal-exports/output, then `prepare-truth` with
source/manifest/facets-reruns/observations/output, and finally `prepare-protocol`
with observations/truth/output/image and optional hcc1-protocol. Every stage
uses its own fresh output directory. The observation catalog records exact
`dense_entries` per complete prepared case for the supplemental memory budget.

`--hcc1-protocol` selects a prospective protocol with source-preserving migrated
identity paths; the default remains the original HCC-1 protocol. Existing HCC-1
observations/truth remain unchanged. The selected protocol is hash-bound, and
must contain exactly HCC-1L/T from one development patient.

All stages accept `--root PROJECT_ROOT`; the default is the script's project.
The first stage only creates a prospective plan. No stage is an implicit resume
or overwrite. Preserve failed partial evidence and choose a fresh output path.

The seven FACETS jobs use hg19, depth 25/4000 and cval 25/150. Their integer SNP
neighborhoods are CHC-1=231, HCC-3=172, HCC-4=172 and ICC-1=163, verified from
the original VCF insert-size headers and producer's integer truncation. The
seed is the literal original normal BAM path plus one space plus the literal
original tumor BAM path. The BAMs are not read or copied because the input is
the matching preserved pileup. New fits, hashes, logs and timestamps are bound
into evaluator-only truth and identity receipts.

## Complete available counts and reference semantics

Normal CHC-1N, HCC-3N and HCC-4N raw transcript counts are exported from explicit
raw counts S4 slots. A live read-only 2026-10-14 source inspection confirmed all
three use **Spatial@counts** and also contain SCT corrected counts. The helper
requires exactly one RNA or Spatial raw assay, rejects ambiguity and never
selects SCT. It reads attributes without loading Seurat methods,
uses Matrix only, and exports every available count, feature and barcode. It
never selects normalized data. Every written matrix entry and both complete
axes are read back and checked against the RDS raw slot. Source RDS and every
export file are hashed.

| Normal section | Raw genes | Raw spots, all nonempty | Legacy T normal indices | Omitted legacy tail rows |
|---|---:|---:|---:|---:|
| CHC-1N | 33,538 | 2,207 | 4,779–6,984 | 1 |
| HCC-3N | 33,538 | 4,289 | 4,456–8,743 | 1 |
| HCC-4N | 33,538 | 4,397 | 4,162–8,556 | 2 |

The pinned GSA `sampleTitle` and `sampleDesc` explicitly identify each N source
as the same patient's normal section. Therefore prospective T calibration
uses every available eligible N row. Original `normal.csv` remains immutable;
its coverage mismatch, exact additional barcodes/indices and official normal
record are written to a hash-bound provenance file. Index values outside the
same-patient N axis, duplicate indices or noninteger indices fail admission.
This does not label individual N spots as independently verified diploid cells.
L references use only the intersection of barcode normal annotations and
zero-based source normal indices. Live source inspection found CHC-1L has 1,753
concordant rows plus 114 annotation-only normal rows; HCC-3L has 1,743 concordant
rows, 77 index-only and 1,514 annotation-only normal rows. HCC-4L and ICC-1L agree
exactly at 1,703 and 2,348 references. Every disagreement is recorded with its
original barcode/index and both labels, and every eligible observation row and
all raw counts are retained. Disagreement rows remain uncertain calibration;
non-calibration rows are not independently verified tumor cells. Neither is independent
tumor-normal truth. Regions of one donor all remain development data.

Normal feature names join only by exact Ensembl ID or a unique exact symbol.
The complete source feature union and all counts are preserved. Candidate
calibration uses only explicit common assayed feature axes, so genes absent
from a filtered RDS axis are not silently turned into measured zeros. Every
gene and spot inclusion decision is recorded, with no size subsampling.

## Spatial validity and integration requirement

CHC-1L/ICC-1L have identical cross-patient H&E/coordinate/scale files. The
preparer preserves those sources but declares morphology absent and spatial
validity false. Missing normal coordinates are recovered from the actual RDS
image coordinate slot when available; otherwise validity remains false.
Unavailable coordinates use explicit neutral placeholders and are never called
measured coordinates. `spatial_valid_mask` is carried in the observation axes.

**The supplemental candidate interface must retain and honor this mask before
these RNA-only observations can be run.** A generic spatial candidate that
ignores the mask must not be treated as valid RNA-only evaluation. This is an
integration prerequisite, not an excuse to silently exclude these patients or
pretend duplicated coordinates are trustworthy.

`sample_identity.checked_identity` dispatches `identity_kind ==
'zzh_hcc_expansion_v1'` before the existing HRA000437 handler, to
`zzh_hcc_expansion.checked_expansion_identity`. The protocol freezer also binds
the case's CNA truth to this identity's `truth_manifest_path` and
`truth_manifest_sha256`; a same-byte alternate truth path is rejected.

The complete HCC-3T+N and HCC-4T+N matrices may exceed 160 million dense entries.
Set explicit sufficient memory/entry budgets for the supplemental adapter; do
not downsample to satisfy the previous HCC-1 resource limit.
Before autosomal/common-axis selection, complete T+N shapes are 6,986 x 33,538,
8,745 x 33,538 and 8,559 x 33,538. Use the actual observation catalog's prepared
dimensions for the explicit entry cap, never an arbitrary subset. The identity
gate independently re-derives complete row/feature axes and checks all archival
counts against source, including source features excluded from scoring.

## Validation

`tests/test_zzh_hcc_expansion.py` exercises all seven official source identity
joins, cross-donor rejection, integer raw-count validation, ambiguous feature
joins, complete sparse feature unions, untrusted-coordinate handling, preserved
per-patient FACETS settings, and real RDS extraction without Seurat installed.
The expanded tests include RNA/Spatial raw-slot selection with SCT present,
ambiguous raw-assay rejection, full export round-trip, exact legacy index
discrepancies, count changes outside the scored feature domain, and row-dropping
rejection. Actual source RDS
export and the seven scientific fits still require execution in the copied
server runtime; unit tests do not claim those steps have completed.
