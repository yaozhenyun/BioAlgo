# Real-data ST-CNABench integration: implementation record

Current acceptance snapshot (2026-09-24): see `BENCHMARK_ACCEPTANCE.md` and
`runs/benchmark-readiness-20260924/acceptance.json`. This file is a chronological
implementation log; earlier pending/acquisition-failure entries are historical.
The smaller-data scope and callable evaluation mechanism are delivered; missing
scientific truth and differences from exact paper reproduction remain explicit.

## Objective and completion requirements

Implement the paper's appropriate staged real-data evaluation strategy, acquire
all accessible study data including ground truth locally, and expose complete
ST-CNABench evaluation to bioalgo. A demo-only adapter or simulator-only passing
result does not satisfy this objective.

Paper: `10.1038/s41467-026-77500-5`, local reference PDF, especially Methods and
Data/Code availability (PDF page 21). Official source is pinned at
`e0112d1a67572c95ecc1b227c72de7fef575c070`, acquired under `external/` with an
archive checksum and per-file hashes in `data/st_cnabench/upstream.json`.
This directory is inspection material; downloading code does not execute it.

## Staged evaluation contract to implement

1. Acquire and verify files; preserve source accessions, patient/section mapping,
   assembly, coordinate convention, acquisition URLs and hashes. Separate
   controlled-access barriers from transient network failures.
2. Prepare complete observations and independently protected truth. Remove
   patient leakage between development and evaluation; freeze candidate code
   before held-out evaluations. Calibration labels are not independent truth.
3. Run each candidate with declared inputs in Docker; record versions, resources,
   failures and call coverage. No truth files or acquisition credentials mounted.
4. Evaluate eligible biological tasks with pinned upstream extraction, alignment
   and scoring. Implement a bioalgo prediction loader, not a fake existing-method
   identity. Record per-task reasons for unavailable truth/unsupported outputs.
5. Report dataset-level results and study-balanced, task-specific comparisons.
   Preserve paper oracle maximum-F1 separately from thresholds frozen on
   development data. Record common-bin denominators and missing-output coverage;
   never silently drop failed methods to improve apparent performance.

The pinned public software registers `cna_profile`, `tumor_normal`,
`subclone_detection_in_slice`, `subclone_detection_organ`, `clonal_evolution`,
`cna_resolution`, and `efficiency`. CNA profile has distinct CN and LOH tracks.
`cna_resolution` is not itself a truth-based segmentation accuracy test;
clonal-evolution plots do not validate an inferred tree. Paper/code coverage
differences must be audited before claiming the complete paper mechanism.
Historical WGD has no independent truth in the currently registered cohorts;
do not invent a WGD accuracy score.

## Source and truth matrix

| Cohort | Official accession/source | Required interpretation |
|---|---|---|
| cSCC | GSE144240; official P6 demo | P6 FACETS VCF and matched tumor/normal WES counts are in the demo TAR. Patient-level DNA cannot be assigned as independent truth to every spot. |
| Paired spatial DNA/RNA, CRC and auxiliary mouse | PRJNA768453 | ENA run manifest includes FASTQs and MD5s; raw data are not processed paired clone truth. Reconstruct and verify sample correspondence, registration and clone profiles. |
| PRAD | EGAS00001006124 | Controlled EGA; pathology grading is a soft reference, not a true evolutionary tree. |
| HCC | HRA000437 | Controlled NGDC; verify which samples have WES, including stated HCC-5 exception. |
| ccRCC | EGAD00001008781 and EGAD00001008029 | Controlled EGA ST and matched WES; verify sample pairing. |
| OV | GSE288483 | Public ST; WES requires the original authors' approved access. Public ST alone cannot establish CNA accuracy. |
| High-resolution exploratory panel | HRA011129 | Public availability stated in paper; inspect downloadable assets. Matched scRNA-derived CNA is a proxy, not DNA truth. |

## Current progress (2026-09-23)

- Complete pinned source archive obtained: 181 files, hashes persisted.
- Official GEO supplementary listings and SOFT metadata discovered.
- ENA inventory obtained: 18 runs, approximately 178.79 GiB compressed FASTQ.
- Acquisition scripts added, using the project WSL Conda environment:
  `scripts/discover_benchmark_assets.py`, `scripts/download_public_benchmark.py`,
  `scripts/acquire_st_cnabench.py --include-raw`.
- GEO/ENA download manifests live under `data/st_cnabench/public/`; inspect each
  `.download.json` and verify checksum rather than assuming completion.
- P6 Google endpoint timed out on the first WSL connection. Its acquisition is
  failed/retryable, not completed and not classified as controlled data.
- NGDC pages returned disconnected connections; further discovery is required.
- EGA metadata pages acquired; this does not grant controlled file access.

Still required: complete downloads and accessible-source discovery, extraction
and truth normalization, all task adapters, isolated upstream runtime, baseline
execution, CLI integration, leakage/coordinate/metric tests, and real end-to-end
evaluation. No complete-benchmark or real-accuracy claim is made at this stage.

## Implemented CNA-profile bridge (2026-09-23, subsequent increment)

`bioalgo benchmark export-profile` now validates a saved observation/prediction
bundle and exports one section's non-calibration mean log2 profile. Exported
metadata includes call denominators, the predeclared per-gene minimum call
fraction, patient/section identifiers and input hashes. The selected population
is non-calibration spots, not independently identified malignant cells.

`bioalgo benchmark cna-profile` accepts multiple `--profile Name=profile.json`
arguments and a `--truth truth.json` provenance manifest. It verifies matching
dataset/patient/build, file hashes and complete FACETS copy states, then runs
the actual pinned GTLoader, common-bin mapping and upstream metrics. It writes
aligned bins, upstream long-format metrics and explicit coverage denominators.
Missing copy states fail rather than silently using upstream diploid defaults.
The pinned upstream coordinate handling is recorded without claiming corrected
fine-boundary accuracy. LOH and other tasks are not yet implemented by this
adapter; this is one stage toward the complete objective, not completion.

The truth manifest requires `kind: matched_bulk_dna`, `dataset_id`, `patient_id`,
`genome_build: GRCh38`, `interval_convention: 1-based-inclusive`, a documented
`pairing_source`, relative `facets_vcf`, and `sha256`. Merely inventing these
fields does not establish patient correspondence; source review remains required.

Verified in WSL Conda: six new real-benchmark engineering tests plus four existing
manifest-contract tests pass (10 total). Fixtures explicitly do not establish
real accuracy. The actual saved P6 candidate exported successfully to
`runs/benchmark-export-p6-20260923/`, covering 5,490 of 6,000 genes in 1,327
non-calibration spots. P6 DNA scoring remains pending acquisition of the VCF.

Official GEO archives now pass local SHA checks and official member name/size
checks: GSE144240 has 36 supplementary files (SOFT describes 105 samples, not all
with a file in this package); GSE288483 has 72 supplementary files and 8 samples.
`sample_catalog.json` retains each sample's metadata and exact local file mapping.
The ENA transfer suffered repeated stream disconnects. The old process was
explicitly terminated and verified exited; replacement uses bounded 32 MiB
ranges and resumes existing partial files, with official MD5 at completion.

Evaluation extras are declared in `pyproject.toml`; the project environment's
pre-existing versions were constrained during installation. A full resolved
snapshot is saved in `data/st_cnabench/environment-evaluation.txt`.

### Revised acquisition scope (2026-09-23)

The user explicitly requested smaller data only. The ~179 GiB PRJNA768453
raw FASTQ transfer was terminated and its process confirmed exited. Partial
files are retained but will not resume. HRA011129's ~2.02 TiB raw inventory is
excluded. The default downloader now inventories excluded ENA files separately,
rejects raw FASTQ/BAM/CRAM assets, and caps each asset at 2 GiB as a conservative
implementation default. P6 BAM acquisition is disabled even with --include-raw.
This size cap is not a request to fill the remaining disk: acquisition should
prioritize relevant processed matrices, DNA truth, clone labels and registration
metadata. Existing verified GEO packages and original paired-spatial annotations
remain usable. Missing or inaccessible truth must remain explicitly unscored.

### Small processed SPATCH acquisition

The official public download table was retrieved from its spatial and pairedRna
pageInfo endpoints (15 spatial rows and 3 paired scRNA rows). Public COAD shares
were resolved using the download page's own share-token/file-list flow, without
persisting temporary tokens or signed URLs. Six processed files completed:
Xenium 5K (271,823,191 bytes), CosMx 6K (500,651,292), Visium HD FFPE
(491,791,033), Stereo-seq v1.3 (417,208,460), Visium HD FF (289,710,636),
and paired scRNA-seq (159,652,464). Each has a local SHA256 acquisition manifest
under `data/st_cnabench/public/SPATCH_COAD/`. These are source-study COAD
observations/reference data; exact correspondence to the benchmark paper's
selected platforms/samples remains to be checked. scRNA is not DNA truth.
`inspect_spatch_archives.py` additionally checks ZIP CRC and inventories members.

The SCP1278 documented file_info endpoint returned HTTP 401 without credentials;
this is recorded in discovery metadata, not treated as an empty dataset.
Label evaluation now rejects unverified coordinate units before spatial scoring.
Seven label adapter tests pass in WSL Conda, including two coordinate-unit guards;
these are engineering checks, not evidence of real biological accuracy.

### Prepared source matrices and expression QC

`prepare_spatch_sources.py` safely extracts the single H5AD member from each
verified ZIP, checks source and extracted hashes, and inventories backed matrices.
The resulting shapes are CosMx 292,371 x 6,175; Xenium 405,927 x 5,001;
Visium HD FF 640,666 x 18,085; Visium HD FFPE 650,432 x 18,085;
Stereo-seq 361,260 x 31,718; paired scRNA 8,288 x 23,246.
These include pre-QC units and must not be confused with the portal's displayed
post-filter counts. Visium HD FF is auxiliary source data, outside the four
platforms listed for the benchmark paper's high-resolution panel.

`qc_spatch_sources.py` scans X in bounded row blocks for nonnegative finite
values, integer-valued expression, detected-gene distributions, empty units,
source high_quality counts and spatial-coordinate finiteness. Five dense/sparse
and invalid-value unit tests pass. Reports describe all source units before
filtering. Annotation columns remain source-derived annotations, not independent
tumor/normal or clone truth. Integer-valued X alone does not establish raw-count
semantics; coordinate units and genome annotations also require source review.
The prepared H5ADs are source intake artifacts, not yet standardized bioalgo
observation bundles. QC/aggregation choices must be frozen before comparison.

### Additional callable task adapters

`bioalgo benchmark resolution` now validates called-event intervals and invokes
the pinned native resolution plot, preserving no-event units and explicitly
withholding accuracy/ranking claims. `bioalgo benchmark efficiency` validates
GNU time provenance, uses the native parser/plot, and retains unsuccessful runs
outside success comparisons. Eight combined adapter tests pass in WSL Conda.
Contracts and commands are in `docs/BENCHMARK_TASK_INPUTS.md`. Automatic candidate
event export and in-container peak-RSS capture are still pending, as are remaining
tasks and real end-to-end benchmark validation. Passing fixtures do not complete
the overall benchmark objective.

### Measured execution integration

JobRunner now accepts opt-in `measure_resources=True`. GNU time runs inside the
container around Python (or inside the approved Linux Conda command in explicit
host mode). Measurement opt-in participates in the fingerprint; defaults preserve
existing identities. Timeout/cancellation still terminate the process group, and
missing/incomplete measurements remain unavailable rather than fabricated.
The existing execution and WSL suites plus two new measurement tests pass:
34 tests total. A separate image `bioalgo-candidate:py312-measured-20260923` was
built by adding GNU time to the existing candidate image.

`scripts/verify_measured_container.py` ran a real isolated container and generated
the native efficiency report at
`runs/benchmark-container-measurement-a2f4054556/efficiency/`.
The engineering smoke script measured 1.98 seconds and 18,560 KiB maximum RSS;
these numbers describe the smoke script, not a CNA algorithm. The environment
registry records the immutable image ID, and job evidence hashes the original
GNU time output. Production-run measurement manifests still need automatic
sample/hardware provenance integration. Candidate-writable performance logs are
not tamper-proof evidence against an adversarial candidate.

### GSE288483 canonical observations

`scripts/prepare_geo_observations.py` converted all eight source samples to
bioalgo observation bundles under `data/st_cnabench/observations/GSE288483/`.
The prepared spot counts are 1,534; 1,131; 2,002; 1,393; 1,833; 2,026; 2,119;
and 3,284 (15,322 total). Every bundle contains 17,216 uniquely mapped autosomal
genes in genomic order. Selection retains all in-tissue nonempty source spots;
there is no size-driven spot/gene subsampling. Original accession/sample IDs
are preserved; patient correspondence must not be inferred from file prefixes.

Inputs are hash-checked against the GEO extraction catalog; annotations are
hash-checked against the pinned ST-CNABench repository. Integer counts, genomic
coordinates, pixel coordinates, masks and identifiers are written to the same
NPZ contract consumed by bioalgo. Preparation metadata records source files,
hashes and selection. `scripts/verify_geo_observations.py` checks every bundle's
canonical schema and array alignment. No normal labels or independent DNA truth
are invented: all reference masks are false, and applicability is descriptive
until matched truth is acquired. The prediction assembler now correctly labels
reference-free input instead of always claiming supplied normal references.
Five manifest/assembler tests pass; an existing SciPy default-change warning
in the older P6 reader does not affect these prepared bundles.

### Clonal evolution adapter and truth acquisition retry

`bioalgo benchmark evolution` now supports pinned native parsimony and subset
inference. Complete finite clone-by-bin values are mandatory; neutral imputation
of missing clone profiles is explicitly rejected. The adapter verifies graph
structure and retained observed clones, saves graph nodes/edges and provenance,
and emits no tree-accuracy claim. Three evolution tests plus 20 source-intake
tests pass (23 combined). RangeReader now rejects a truncated payload or a
Content-Range end that differs from the requested member.

The P6-only bounded acquisition retry again ended with Google connection timeout;
no FACETS VCF was acquired and no real DNA accuracy was calculated. The new
`--p6-only` switch avoids re-acquiring upstream sources on future attempts and
retains the small-data exclusions.

The official Zenodo record 21263938 archive (37,180,856 bytes) was downloaded
and verified against its published MD5 and ZIP CRC. Its 181 files contain no
VCF/bedGraph/FACETS/GT-path member; it does not supply the missing P6 truth via
an alternate archive. The member inventory and SHA256 are retained in
`data/st_cnabench/zenodo/inventory.json`. No downloaded archive code was run.

### Copy-neutral LOH adapter

`bioalgo benchmark cn-loh` adds the pinned upstream CNA profile's allele-aware
track. Its positive class is specifically TCN=2 and LCN=0, not all LOH. Inputs
require matching sample/build provenance, declared allele evidence, finite
probability/fraction values and nonoverlapping intervals. The adapter explicitly
renames native FACETS `LOH_Status` to the mapping layer's `GT_LOH_Status` before
common-bin alignment. It reports method/truth coverage and rejects zero overlap.
Shared FACETS validation now rejects empty/malformed records, invalid intervals,
missing or impossible copy states. Native maximum F1 is labeled an oracle.

Four CN-LOH tests and six existing total-copy bridge tests pass (10 combined),
including a fixture proving deletion-associated LOH is not labeled CN-LOH.
The launcher exposes the command. No current relative-RNA candidate is claimed
to provide allele-aware predictions, and no real LOH accuracy was computed.

### Batch suite and measured real P6 application

`bioalgo benchmark suite` runs a declared set of tasks with per-task reports,
hashes, required-task coverage and explicit blocked/unsupported/failed outcomes.
It continues other tasks after a failure and returns nonzero for incomplete
suites. No cross-task overall accuracy is invented. Suite and manifest tests
pass together (9 tests).

The frozen engineered v4.1 candidate was applied in a new measured container run:
`runs/benchmark-p6-measured-v4-1-20260923/`. This uses the existing bounded P6
observation (2,000 spots x 6,000 genes), not the entire assay. Container algorithm
process wall time was 5.28 s and GNU time maximum RSS 1,044,060 KiB; acquisition,
host preparation and container startup are outside that timing scope. The
prediction callability fraction was 0.915, not an accuracy result. No API call
was made and no candidate code was generated in this application; provenance
identifies the frozen candidate file and hash.

`scripts/evaluate_p6_application.py` exported 5,490 genes across 1,327
non-calibration spots and ran the suite at
`runs/benchmark-p6-suite-v4-1-20260923/suite/result.json`: one completed resource
evaluation, two blocked evaluations, and five unsupported candidate/task pairs.
P6 DNA scoring remains blocked on the missing official FACETS file, and
independent tumor-normal labels are missing. Per-gene RNA values are not
reinterpreted as event boundaries, allele states, clone labels or trees. A future
verified FACETS acquisition can enable the CNA entry when the script is rerun
to a fresh output directory. The current suite reports partial, not success.

### GSE144240 canonical observations

`scripts/prepare_cscc_observations.py` converted the 12 locally available
processed ST-array sections to canonical bundles under
`data/st_cnabench/observations/GSE144240/`. All 8,671 selected, nonempty positions
are retained, with 14,153 to 16,426 uniquely mapped autosomal genes per section.
These sections are distinct from the P6 Visium demonstration. The broader GEO
accession's sample count does not describe the locally prepared spatial subset.

Preparation verifies source and pinned annotation hashes. Expression rows are
aligned to selected positions by exact source grid identifiers, not row order;
original pixel coordinates are retained. Ambiguous or missing gene mappings,
nonautosomal genes and duplicate Ensembl mappings are excluded and recorded.
No image registration, normal-reference labels or independent DNA truth is
inferred. Reference masks are false, so candidates requiring normal references
must declare that requirement instead of silently treating these inputs as
reference-backed data.

Three preparation tests cover shuffled/unmatched positions, duplicate grids and
ambiguous gene symbols. `scripts/verify_geo_observations.py --accession GSE144240`
completed successfully for all 12 bundles, checking schema, hashes, identifiers,
counts, coordinates and genomic ordering. The verification record is
`data/st_cnabench/observations/GSE144240/verification.json`. Along with the eight
GSE288483 bundles, 20 sections and 23,993 positions are now standardized; this is
input-readiness evidence, not independent CNA accuracy validation. Large raw
sequencing downloads remain excluded under the user's smaller-data constraint.

### In-slice subclone genomic view

`bioalgo benchmark clone-profiles` now calls the pinned native clone binning and
Max PCC / Max F1 procedure. The suite exposes this view separately as
`subclone_genomic_profile`, alongside cellular/spatial label evaluation. Inputs
require paired independent DNA clone profiles, explicit log2 baseline and normal
clone exclusions. Missing clone/bin values, sample mismatches, invalid intervals
and RNA-derived truth proxies are rejected. All included clone profiles determine
the common genomic bins; retained coverage is exported for each clone.

The report preserves pairwise matrices and per-truth-clone best matches. Native
matching allows repeated use of a predicted clone and F1 thresholds are selected
against evaluation truth; these are not one-to-one clone recovery or deployment
threshold scores. Undefined correlation from constant profiles remains null and
causes a partial result, with denominator counts retained. Seven new tests plus
the existing label and suite tests pass (18 combined). The expected native
constant-input warning is covered by the undefined-correlation test.

P6's suite generator explicitly includes this track as unsupported because the
frozen candidate has no clone profile output. These interface tests establish
implementation behavior; no new real-data clone accuracy claim is made.

The revised P6 plan was actually executed against the preserved measured
application. Its fresh report is
`runs/benchmark-p6-suite-v4-1-clone-view-20260923/suite/result.json`: one completed
resource evaluation, two blocked truth-dependent entries and six unsupported
candidate/task pairs. Overall status is partial and the command intentionally
returns nonzero for that incomplete suite. No candidate rerun or model API
request was involved, and the earlier report was preserved.

### Paired colon DNA labels in verified RNA physical coordinates

The pinned original colon DNA analysis declares DNA cluster 1 normal and clusters
2/3 tumor subclones. Its RNA analysis explicitly converts bead coordinates to
micrometers by multiplying by 65/100. These source files and deposited mask were
hash-verified before preparing new manifests under
`data/st_cnabench/truth/colon4-original-rna-space/`; the earlier registered-space
artifacts remain unchanged. Original RNA coordinates avoid assigning an invented
scale to `reg_beads.txt`. DNA assignments themselves remain the authors'
adjacent-section transferred labels, not reconstructed same-cell measurements.

There are 26,474 labeled RNA barcodes: DNA clusters 1/2/3 contain respectively
10,208 / 12,771 / 3,495 beads. `tumor_normal.truth.json` therefore represents
10,208 normal and 16,266 tumor labels. `truth.json` retains all three clone
labels. Unknown cluster IDs are rejected, not automatically called tumor.
`scripts/verify_paired_spatial_label_truth.py` verified every written barcode,
label, coordinate, source hash and artifact hash against original files; its
record is `verification.json` beside the manifests.

The label evaluator now requires an explicit spatial distance threshold for
micrometer/pixel coordinates. The default 2.1 remains only for array indices;
an unconverted array distance must not silently control a physical-space graph.
Preparation, label and suite tests pass together (16 tests).

Original DNA/RNA count matrices are not in the downloaded analysis repository;
the publication directs users to Single Cell Portal SCP1278. RNA expression is
still missing locally, so the >100-count selection and a real candidate run
cannot yet be completed. This bead-level truth is not the paper's bin10
reconstruction and does not supply a CNA clone profile or WGD ground truth.

### Study-balanced task ranking

The local paper text's Methods, "Method overall ranking" (lines 2604-2639 in
`sources/cache/benchmark.txt`), specifies dataset-level metric ranks, within-study
averages, equal-study averages, re-ranking, normalization by
`1-(rank-1)/(N-1)`, and equal-metric task averages. `bioalgo benchmark rank`
now implements these stages with auditable intermediate values. Average-rank
tie handling is an explicit implementation choice; no cross-task total is made.

Ranking uses hash-verified reports from the pinned adapters and checks dataset
identity. Method panels, dataset panels and study membership are declared in a
specification. Every metric/method within one task uses the same complete sample
subset. Missing outputs remain in the audit with reasons; conditional subsets
are marked partial. A study with no comparable data, or a single-method panel,
prevents ranking. Cost direction is fixed; descriptive segment lengths cannot
be ranked as accuracy. Resource-only ranking is explicitly not the paper's
full practical composite, since usability is absent.

Ten ranking tests and four existing suite tests pass (14 total), covering unequal
study sizes, ties, failure coverage, missing entire studies, single-method
normalization, cost direction, report tampering/sample mismatch, metric-scale
differences and CLI status. The formal launcher was run on the preserved real
P6 report using `configs/benchmarks/p6-frozen-v4-1-ranking.json`; output is
`runs/benchmark-p6-ranking-20260923/`. It retains the measured 5.28 seconds and
1,044,060 KiB RSS in `dataset_values.tsv`, leaves DNA metrics unavailable, and
correctly emits blocked ranking/no scores for the single frozen candidate.
No algorithm or model request was rerun.

### Paper-derived segmentation accuracy

Paper page 19 was visually checked against the supplied PDF, including equations
1-2. The pinned source has descriptive event-length plots but no implementation
of these segmentation scores. `bioalgo benchmark segmentation` is therefore
explicitly identified as a paper-derived extension, with implementation and
source PDF hashes in each result, rather than presented as native upstream code.

Matched bulk FACETS truth is converted from inclusive POS/END to half-open
`[POS-1, END)`. Called prediction segments retain their original boundaries.
Scoring computes altered-region IoU, GT-centered recovery at at least 50%
reciprocal overlap, and normalized boundary error conditional on successful
matches. The denominator in the boundary formula is twice truth segment length.
All truth events remain in the recovery denominator. Unmatched events do not
receive zero error. Predictions outside DNA coverage are accounted for separately;
IoU uses assayed intervals and matching never clips predictions to create matches.

When multiple predictions qualify, the explicit implementation policy selects
highest pair IoU, then lowest boundary error, then ascending coordinates; the
paper does not specify this tie/selection policy. All eligible pairs remain in
the output. Prediction reuse is allowed in GT-centered recovery. Copy-neutral
LOH is not a total-copy altered segment, gain/loss direction is not scored here,
and bulk truth cannot validate individual spots or historical WGD.

The new task `segmentation_accuracy` is wired into CLI, suite and study-balanced
ranking. Tests cover exact inclusive-to-half-open conversion, the 50% boundary,
perfect region overlap with overfragmentation, prediction reuse, unmatched
denominators, coverage gaps, empty results, overlapping inputs, sample-level
truth restrictions and downstream suite/ranking. The combined segmentation,
ranking and suite run passed 24 tests; a subsequent focused multi-match test
checks deterministic selection while preserving both eligible pairs.

The revised real P6 suite was executed to a fresh directory:
`runs/benchmark-p6-suite-v4-1-segmentation-20260923/suite/result.json`.
It records one completed resource evaluation, two blocked truth-dependent
entries and seven unsupported candidate/task pairs. Segmentation remains
unsupported for the frozen per-gene relative-RNA candidate; no gene interval
was substituted for a called CNA segment. No real segmentation accuracy score
has been computed and no historical report was overwritten.

### High-resolution coordinate provenance and frozen grid membership

Original SPATCH analysis source was acquired for inspection at commit
`c20108f60660b86bc2740607d84fd825beaaceca` (13 text files; none executed).
The author's WebDocumentation notebook was inspected in full after confirming
its size (26,310,933 bytes). Its transcriptome `adata.h5ad` section explicitly
defines `obsm['spatial']` in micrometers and `high_quality=1` as passing source
QC. This matters because the source's intermediate registration function returns
CODEX pixels; its scale must not be applied a second time to the public H5AD.
Documentation, source hashes and observed metadata are preserved under
`data/st_cnabench/discovery/spatch-coordinate-provenance/`.

`scripts/plan_spatch_grids.py` hash-verified the complete four spatial H5AD files
and froze 16/32-micrometer membership using original physical coordinates and
source QC only. No tumor, clone or scRNA annotation controls membership. The
origin `(0,0)` and floor-based assignment are explicit implementation choices;
the benchmark's exact unpublished grid origin/additional QC are not claimed to
be reproduced. Three tests passed for boundary placement, QC, fixed origin and
membership/count conservation.

| Platform | Source-QC positions | 16 um grids | 32 um grids |
|---|---:|---:|---:|
| CosMx 6K | 263,197 | 153,167 | 49,450 |
| Xenium 5K | 365,416 | 169,576 | 50,527 |
| Visium HD FFPE | 520,424 | 140,856 | 37,746 |
| Stereo-seq v1.3 | 325,258 | 163,630 | 48,032 |

The complete mapping catalog is
`data/st_cnabench/aggregated/SPATCH_COAD/grid_plan/catalog.json`. Every retained
source ID and source row index is stored with its grid assignments. This stage
has not summed expression or emitted canonical bioalgo bundles. Dense int32
counts alone would require approximately 3.8/3.4/10.2/20.8 GB at 16 um, or
1.2/1.0/2.7/6.1 GB at 32 um respectively. Source matrices are CSR, including
uint16 Stereo counts; aggregation must promote integer dtype before summation
and preserve sparse storage to avoid memory expansion or integer overflow.
Native source matrices are retained, and Visium HD FF remains explicitly
auxiliary rather than being silently added to the paper's four-platform panel.

### Complete sparse expression aggregation and audited gene mappings

`scripts/aggregate_spatch_grids.py` executed successfully in the dedicated WSL
environment. All eight native-feature CSR H5AD outputs (four platforms at
16/32 um) are verified under
`data/st_cnabench/aggregated/SPATCH_COAD/expression/catalog.json`. Every
source-QC position is assigned once. Counts are promoted to int64 before
summation, and the resulting expression stays sparse throughout processing.
Each output was reopened from disk in blocks and checked against independently
selected source-QC per-gene totals. Grid centers, gene order and integer dtype
were also checked. Both resolutions conserve exactly the following totals:

| Platform | Total counts in retained source observations |
|---|---:|
| CosMx 6K | 372,756,597 |
| Xenium 5K | 237,465,646 |
| Visium HD FFPE | 272,089,288 |
| Stereo-seq v1.3 | 307,399,294 |

No size subsampling, additional tumor-label selection, normalization or missing
gene imputation is applied. Each manifest retains source, grid-membership and
output hashes. Ten focused grid/aggregation tests passed, including uint16
overflow prevention, integer float input, excluded source rows, empty grids,
and independent persisted count conservation.

`scripts/plan_spatch_gene_mapping.py` separately verified the source H5AD hashes
and pinned upstream GRCh38 annotation. It emits original-feature audits and
genomically sorted source-column mappings, without rewriting expression:
`data/st_cnabench/aggregated/SPATCH_COAD/gene_mapping/catalog.json`.
Declared Ensembl identifiers take precedence; exact gene symbols are used
when Ensembl IDs are absent. Ambiguous mappings, duplicate target genes,
non-gene-expression features and unmapped/nonautosomal features are excluded.
Three tests passed for identifier precedence, ambiguity/duplicates and
inclusive-to-half-open coordinate conversion with numeric chromosome order.

| Source | Unambiguous autosomal genes | Shared with paired scRNA |
|---|---:|---:|
| CosMx 6K | 5,896 | 5,632 |
| Xenium 5K | 4,774 | 4,316 |
| Visium HD FFPE | 17,310 | 14,760 |
| Stereo-seq v1.3 | 30,591 | 20,551 |
| scRNA-seq | 20,608 | — |

All five sources share 2,275 mapped genes. This intersection is recorded as
coverage information, not forced as the only valid evaluation gene universe.
The original larger feature sets are retained. The annotation release is
unspecified upstream; starts are interpreted as 1-based and converted.

At the aggregation stage these were verified sources plus feature-mapping plans;
canonical integration is recorded in the next section. Paired scRNA is an RNA-derived comparison
proxy and cannot substitute for independent DNA CNA, LOH or WGD truth. No new
model requests or large raw-data downloads were used for this preparation.

### Canonical sparse observations and isolated input transport

All four source-QC native datasets and all eight 16/32 um aggregates have now
been prepared and fully read through `bioalgo.observations.ObservationReader`.
The complete twelve-input panel is recorded in
`data/st_cnabench/observations/SPATCH_COAD/catalog.json`. The explicit
`h5ad_csr_view` contract keeps count storage sparse, selects frozen source rows
and mapped genes, and returns bounded int64 CSR blocks. Source H5AD files are
immutable hard links rather than additional large copies. Old dense NPZ inputs
retain their format; dense-only consumers reject the new format explicitly.

`scripts/verify_spatch_sparse_catalog.py` verified exact per-gene conservation
between native, 16 um and 32 um canonical inputs for every platform. Totals are
lower than the pre-annotation totals above because only uniquely mapped
autosomal genes are exposed, with no imputation or observation subsampling:
CosMx 343,309,570; Xenium 229,063,562; Visium HD FFPE 255,807,048; Stereo-seq
288,080,481. The independent cross-resolution receipt is
`data/st_cnabench/observations/SPATCH_COAD/cross_resolution_verification.json`.

`bioalgo data list` was actually invoked and now discovers the twelve inputs,
including manifest paths, shapes, resolutions and completed verification
receipts. Listing verifies small manifests/receipts; a fresh complete count
check is available via `bioalgo benchmark inspect-observations`.

`bioalgo benchmark export-sparse-input` emits the RNA-only `bioalgo_csr_v1`
standalone contract. It exports only expression buffers, genomic axes, spot and
section IDs, and the supplied reference mask. Source H5AD annotations, morphology,
coordinates and truth are not copied into the algorithm workspace. All-assayed
semantics concern measured mapped genes only; missing panel genes are absent
from the axis. Explicit missing count masks are rejected by this export version.

A real full-size Xenium native input (365,416 observations, 4,774 genes,
145,796,708 nonzero entries) was exported and consumed by a standalone diagnostic
in the existing immutable Docker image with network disabled, read-only root
and the normal 1 GiB memory limit. Every gene total and the complete shape,
nonzero count and zero-row count matched canonical verification. Receipt:
`runs/benchmark-spatch-sparse-input-20260923/result.json`. GNU time reports
28.27 s and 1,036,564 KiB maximum RSS for hash checking plus input consumption.
These are transport diagnostic resources, not CNA algorithm runtime/accuracy.

Focused sparse/manifest tests passed, as did legacy candidate input and numerical
metric regression checks and data-discovery/source tests. Tests include reordered
gene axes, filtered source rows, integer counts, zero/missing distinction, hash
and path validation, standalone buffer roundtrip, whitelist enforcement and
discovery receipt tampering. Full real-data verification is separate from these
engineering fixtures.

Interface documentation is `docs/SPARSE_OBSERVATION_INPUTS.md`. Prediction-output
integration and initial real runs are recorded in the next section. An explicitly
labeled RNA-proxy evaluation track and published multi-method comparisons remain
unfinished. The existing live dense candidate generation contract
has not been silently replaced. These input results do not complete the full
benchmark or supply missing independent DNA/WGD truth.

### Block predictions, paper retention gate and first real algorithm applications

`bioalgo.sparse_predictions` implements the explicit `bioalgo_relative_cna_v1`
output contract with float32 row-major signals, uint8 callability, retained
observation/gene indices and artifact hashes. The wrapper validates input and
observation identity, retained subset order, every called finite value and mask
bytes. It reports preprocessing retention separately from prediction call rate.
The paper's high-resolution failure criterion is implemented exactly as fewer
than 10% of input observations retained; exactly 10% passes this feasibility gate.
An entirely uncallable output never becomes eligible simply by retaining rows.

The existing `benchmark export-profile` command now consumes these block outputs.
It excludes supplied calibration references but keeps all other original input
observations in gene-coverage denominators, including filtered/uncalled rows.
It refuses failed-retention runs and genes below the predeclared coverage gate.
Thirteen focused tests passed for gate boundaries, zero retained rows, invalid
or tampered predictions, original denominators and block/dense equivalence.
The six existing real-benchmark tests also passed during integration.

`algorithms/streaming_rna_reference_v1/candidate.py` is a locally engineered
streaming port of `reference.infer_relative`, not a new agent-generated method
or a published caller. It was checked against the existing dense implementation
for both supplied-reference and reference-free centering, multiple chromosomes
and windows 1/9. With no references it uses all-input mean normalized expression,
which is not an independently established normal or diploid baseline.
The frozen v4.1 reference-requiring algorithm remains unchanged; no artificial
normal labels were supplied to make it run on SPATCH.

Both predeclared configurations were actually applied to all 50,527 Xenium
32 um observations and 4,774 mapped genes in Docker. They used the identical
exported input SHA256 `c25cc775e50267229919017fbc1e381419d35f8d91621c120ff1ebee69bd8e69`
and candidate SHA256 `ffe6bee2d7c456385d79773efd017ae9621596c14b50ba0201126860296fbba3`.
Both retained/called all input observations and genes. No size subsampling or
model API request was used. Individual evidence directories:

- `runs/benchmark-spatch-xenium32-reference-w1-20260924`
- `runs/benchmark-spatch-xenium32-reference-w9-20260924`

`scripts/evaluate_sparse_applications.py` consumed the completed applications,
exported both profiles, and called the pinned ST-CNABench computational-efficiency
adapter through the staged suite. The two initial runs preceded automatic host
snapshot capture, so the report explicitly records caller attestation that both
were executed on this same WSL submission host in the current session. Future
applications capture host metadata before execution. No earlier application
records were overwritten.

| Engineering configuration | Single-run Python wall time | Maximum RSS (KiB) |
|---|---:|---:|
| RNAWindow1 | 38.53 s | 940,020 |
| RNAWindow9 | 37.19 s | 942,184 |

These times include input hashing, inference and prediction serialization, and
exclude host input export and container startup. They are single local runs under
the same 1 CPU/1 GiB sandbox; small timing differences are not a robust speed
ranking. The native plot's GB label corresponds to its rounded GiB calculation;
the report retains exact KiB and unrounded GiB. Its visual output was inspected.

The full declared suite receipt is
`runs/benchmark-spatch-xenium32-staged-20260924/suite/result.json`: **one completed
resource task, one blocked DNA-profile accuracy task, and eight unsupported
candidate/task pairs**, with overall status partial and no overall accuracy score.
The partial CLI exit is intentional. The current applications are two settings
of one engineering baseline, not two independent published CNA methods. The
local `SPATCH_COAD_source_case` profile identifier is a source-case label supplied
by the caller, not independently verified clinical/DNA pairing evidence.
Missing independent DNA, clone/allele/segment/tree outputs and RNA-proxy scoring
are retained as explicit limitations; none were replaced with invented labels.

### Publisher supplement audit and separate QC100 variant (2026-09-24)

The official Supplementary Information PDF is now verified locally at
`data/st_cnabench/paper_assets/41467_2026_77500_MOESM1_ESM.pdf` (SHA256
`ffdd4b0859e6d9951143dd11a6ee24ae1be1b1f9e0391c83d751803b79260c40`).
Supplementary Table 5 identifies the high-resolution CNA reference as a paired
scRNA-seq-derived consensus, not matched DNA. Supplementary Figure 11 (PDF page
22, visually inspected; caption continues on page 23) shows selected tissue ROIs
and majority voting over method-specific scRNA profiles. The figure includes
InferCNV, CopyKAT, SCEVAN, Numbat, XClone and Clonalscope; some methods have
separate expression and CNA rows. The exact voting inputs, thresholds and genomic
axes must be obtained from source data/code rather than inferred from the image.
Its scRNA annotations comprise 979 tumor candidates, 6,448 immune cells and 861
stromal cells (8,288 total). These annotations are not DNA truth.

Our existing source-QC inputs cover full sections, whereas the paper figure shows
selected ROIs. Therefore the completed full-section runs are an extension panel,
not an exact reproduction of the paper's high-resolution inputs. Do not recover
ROI coordinates or CNA states by digitizing the figure and promote them to truth.

`scripts/inspect_spatch_paper_qc.py` audited the main paper's general >=100
detected-gene filter before autosomal feature mapping. The complete receipt is
`data/st_cnabench/aggregated/SPATCH_COAD/paper_qc100_audit/catalog.json`.

| Platform | Source-QC observations | Source QC AND >=100 genes | Additional exclusions |
|---|---:|---:|---:|
| CosMx 6K | 263,197 | 263,195 | 2 |
| Xenium 5K | 365,416 | 341,569 | 23,847 |
| Visium HD FFPE | 520,424 | 517,292 | 3,132 |
| Stereo-seq v1.3 | 325,258 | 325,244 | 14 |

`scripts/plan_spatch_grids.py --qc-audit ... --output ...` supports a separate
QC100 grid plan. It checks source hashes, audited array hashes, barcode order,
original quality flags and the recomputed threshold mask. Six focused tests pass,
including the 99/100-gene boundary and rejection of reordered or altered masks.
Applying this filter before aggregation and retaining full tissue are explicit
choices, not claims about the paper's unpublished exact preprocessing. The new
plan alone does not replace any expression aggregate, canonical input or run.
Historical source-QC-only results remain unchanged and retain their original scope.

The QC100 membership plan has now completed for all four platforms at
`data/st_cnabench/aggregated/SPATCH_COAD/paper_qc100/grid_plan/catalog.json`.
Xenium's separate expression aggregates have also completed at
`data/st_cnabench/aggregated/SPATCH_COAD/paper_qc100/expression/Pdrp2CtWvxT/`:
163,923 grids at 16 um and 49,822 at 32 um, each with all 5,001 original features.
Both independently reopened outputs preserve every selected source gene's count
total (235,263,520 counts overall), have no empty grids, and retain int64 CSR
storage. Seven aggregation tests pass. The expression catalog remains partial
(2 of 8 outputs); revised canonical bundles and revised candidate runs have not
yet been generated. Do not attach prior source-QC-only predictions to these axes.

### Complete QC100 inputs and verified publisher Source Data (2026-09-24)

The subsequent full run completed all eight QC100 expression aggregates and all
12 canonical observations at `data/st_cnabench/observations/SPATCH_COAD_QC100/`.
The initial canonical attempt exposed three missing metadata schema fields; these
were added explicitly (`source_quality_policy`, `grid_plan_sha256`, `panel_scope`).
Its incomplete output was preserved in `SPATCH_COAD_QC100-schema-incomplete-20260924`.
The successful complete catalog SHA256 is
`918f27709661f2c9d877dc1a99e54f72f0d4ccd07e94ae52f84bae395c37efcf`.
Cross-resolution verification independently confirms every mapped gene's count
total is unchanged by aggregation:

| Platform | Native rows | 16 um grids | 32 um grids | Mapped genes | Total mapped counts |
|---|---:|---:|---:|---:|---:|
| CosMx 6K | 263,195 | 153,166 | 49,450 | 5,896 | 343,309,148 |
| Xenium 5K | 341,569 | 163,923 | 49,822 | 4,774 | 226,951,545 |
| Visium HD FFPE | 517,292 | 140,377 | 37,679 | 17,310 | 255,095,549 |
| Stereo-seq v1.3 | 325,244 | 163,630 | 48,032 | 30,591 | 288,077,731 |

The actual `bioalgo data list` command now reports two input variants and prefers
the complete QC100 panel. No candidate predictions have been reused across these
changed axes. Six panel-provenance tests reject mixed plans/sources and duplicate
resolutions; nine sparse input/discovery tests passed.

The official Source Data archive downloaded completely: 21,495,219 bytes, SHA256
`d59ba91bc90cd3ee7559eaf7efb3f74bedc812475a14e10ae7f8f80ddd42e849`.
All 63 TSV tables (185,794,553 uncompressed bytes) were safely extracted under
`data/st_cnabench/paper_assets/source_tables/`, with individual hashes and table
headers in `catalog.json`. Finder metadata was not extracted. The separate
transparent peer-review PDF download ended with an incomplete transfer; its
partial file remains unverified and is not used as evidence.

Supplementary Figure 11e's source table contains 7,391 published consensus bins:
633 loss, 617 gain and 6,141 `neutral_or_uncertain`. The reference at
`data/st_cnabench/references/SPATCH_COAD_published_scrna_consensus/reference.json`
preserves these states unchanged. Every interval matches the pinned hg38 100 kb
bin coordinates, and all 4,780 Figure 12d consensus display bins equal four times
the Figure 11e calls. This is a cross-table consistency check, not an independent
validation of biological truth. The source also includes standardized example
DNA-derived tracks and published metrics; these are now available for further
reference adapters, but have not been silently substituted for FACETS copy states.
No machine-readable high-resolution ROI membership is supplied by Figure 11c's
gene-count scatter table (it contains point indices rather than source barcodes).

`bioalgo benchmark rna-proxy` and suite task `rna_proxy_profile` now use pinned
ST-CNABench common-bin mapping and metrics, separately from DNA accuracy. They
verify published reference states and input provenance, report shared-bin coverage,
and retain zero's uncertain meaning. Five reference preparation tests and six RNA
adapter tests passed; suite and manifest regression tests also passed (15 tests
in the combined adapter/suite/manifest invocation). No scoring rule was tuned to
make the engineering baseline appear successful.

An actual run is recorded at
`runs/benchmark-spatch-xenium32-rna-consensus-20260924/result.json`. It compares the
previous source-QC-only full-tissue Xenium 32 um engineering applications with the
published RNA reference, covering 3,554/7,391 bins (48.09%):

| Engineering configuration | PCC against ordinal consensus | Oracle maximum macro F1 |
|---|---:|---:|
| RNAWindow1 | 0.0100579584 | 0.3595155292 |
| RNAWindow9 | -0.0104208985 | 0.3503735362 |

These near-zero correlations do not support effective recovery of the published
CNA pattern by this engineering baseline. They are not measurements of an
autonomously developed bioalgo candidate, independent DNA accuracy, exact paper
ROI reproduction, or performance on the newly prepared QC100 input variant.
The aligned table reports 340 loss, 286 gain and 2,928 neutral-or-uncertain bins.
The maximum-F1 thresholds remain evaluation oracles, not deployment parameters.

The actual combined suite at
`runs/benchmark-spatch-xenium32-with-rna-20260924/suite/result.json` declares all
10 prior tasks plus the separate RNA-proxy task. It completed resource measurement
and RNA consensus concordance, retained one blocked independent-DNA task and eight
unsupported candidate/task pairs, and returned partial with no overall score.
Its nonzero exit is intentional. This verifies real CLI/suite execution without
silently allowing RNA-derived references to satisfy a DNA-truth requirement.
The new RNA result does not finish the full benchmark goal: exact ROI membership,
published-method local runs, remaining small reference adapters and several
scientific evaluation extensions still require work.

### Published DNA-reference correlation and normal RMSE (2026-09-24)

Six additional processed DNA-reference tracks are now available in
`data/st_cnabench/references/published_dna_figures/catalog.json`: HCC-2T (9,077 bins),
HCC-4L (8,428), cHC-1L (10,081), cHC-1N (7,487), HCC-3N (7,871), and HCC-4N (2,044).
All source hashes, exact hg38 bin coordinates and GT values are checked. Seventy-seven
published method profiles are preserved as imported, standardized figure results,
not local executions. None are promoted to raw FACETS states or per-spot truth.

`benchmark published-dna-correlation` evaluates PCC/Spearman only. `benchmark
normal-rmse` implements the paper's zero-baseline RMSE for unstandardized log2
predictions and rejects standardized figure tracks, empty outputs and insufficient
coverage. Suite and task-specific ranking support both, with RMSE lower-is-better.
RNA, processed DNA and FACETS task ranks cannot be collapsed into one score.
Twenty-four focused tests passed across the adapter/suite and ranking invocations.

The actual six-section suite at
`runs/benchmark-published-dna-reproduction-20260924/suite/result.json` completed
three correlation evaluations and kept three raw-RMSE reproductions unavailable.
Comparison with the published Figure 2b summary matched 63/78 correlation values
within the predeclared absolute tolerance of 1e-8; 15 differ, with maximum absolute
difference 0.0234463954. A separate direct-source audit (156 calculations using two
float parsers) matches our adapter within 4.07e-11 and still finds the same 15
source-summary discrepancies. This is evidence against claiming exact paper
reproduction; no values or tolerances were tuned to force agreement.

Normal figure tracks have lost their original scale through standardization:
29/38 naive z-score RMSE values differ from the published raw-scale values.
The remaining zero coincidences do not reconstruct original amplitudes. These
limitations and runnable commands are documented in
`docs/PUBLISHED_REFERENCE_EVALUATION.md`.

Prior integration audit (superseded by the harness integration below): the autonomous live-development loop still invoked
the simulation `evaluate_bundle` path. Real-data suites are callable through the
explicit bioalgo benchmark CLI and deterministic scripts; attaching a configured
real benchmark stage to the autonomous candidate workflow remains unfinished.
This was part of the overall goal, not satisfied by standalone CLI checks alone.

## Frozen candidate execution stage (2026-09-24)

`real_execution.py` now freezes a configured real-data protocol before model
development and runs the selected candidate hashes after simulation evaluation,
before the final critic. `first_cycle.yaml` enables the existing capped P6 input
for its NPZ candidates. Missing independent DNA truth is explicitly blocked.
The public benchmark is not claimed to be unseen independent validation.

The same implementation is exposed as `bioalgo benchmark run-candidates` for
explicit frozen candidate panels. Both existing dense NPZ and portable CSR
contracts are supported on their native observation types. An incompatible
candidate/input pair is recorded without densification or substitution.
The configured Docker image is pinned by digest; only whitelisted observations
and candidate.py enter its mount. Real references remain in host-side scoring.

Reports retain all planned methods, including failed/incompatible candidates,
and per-task submitted/excluded method lists. They contain no overall accuracy
score. Live Store checkpoints now include real TSV scores, resource captures
and binary outputs, not just the legacy simulation artifact suffixes.
The critic gets a bounded separate real-result summary after candidate freezing;
there is no same-cycle repair based on real results.

See `docs/REAL_BENCHMARK_HARNESS.md` for protocol, CLI, scope and remaining
limitations. In particular, automatic exports for clone labels, allele calls,
segments and trees are still absent; their existing task adapters require
explicitly supplied task-specific manifests. The live developer contract is
still NPZ, so autonomous CSR algorithm development is not established by these
changes.

Actual harness verification: the QC100 Xenium 32 µm engineering-reference panel
completed two Docker applications in
`runs/benchmark-harness-spatch-qc100-20260924/`, with 49,822 grids × 4,774 genes
retained/called in each. RNA consensus and resource tasks completed; the full
13-task report remains partial (3 blocked, 8 unsupported). On 3,554 common bins
(48.09% reference coverage), PCC is 0.0053066895 / -0.0118216007 for windows 1 / 9.
These weak engineering-reference scores are not bioalgo-generated method scores.
The source-matching receipt and final tests are described in the harness guide.

## Optional task outputs and partial label truth (2026-09-24)

The previous absence of automatic task exporters is now partially resolved:
`benchmark_outputs.py` accepts a candidate-owned `benchmark_outputs.json` plus
four strict TSV families (tumor labels, clone labels, called segments, clone
profiles). Host-owned provenance and reference exclusions are attached after
isolated execution. These supply seven tasks: tumor/normal, in-slice and organ
clone labels, segmentation accuracy, descriptive resolution, clone genomic
profiles and exploratory evolution. The live developer receives the optional
contract when a real benchmark protocol is configured. Unsupported outputs must
not be invented; CN-LOH still lacks allele-aware observations in this input tier.

The suite now retains per-method export errors/absence. Scoring a valid subset
does not hide excluded planned methods or mark the task fully completed.
The P6/SPATCH templates attempt resolution/evolution when outputs exist, and
continue to block tasks missing independent matched truth. Existing candidates
are not changed and historical reports are not rewritten.

Label scoring now distinguishes uncalled truth-eligible spots from coordinate-
registered spots without independent labels. The latter are counted separately
and excluded from the truth denominator; unknown coordinate IDs remain errors.
This supports the common situation where registered DNA covers only part of a
tissue. No missing DNA label is manufactured or filled as normal.

An actual Docker transport check also exposed Linux output ownership: with all
capabilities dropped, image-root cannot write user-owned 0755 directories.
Linux Docker jobs now use the submitting UID/GID, recorded in the specification
and fingerprint. Read-only source/root, no network, resource limits, dropped
capabilities and no-new-privileges remain in the command. This requires fresh
jobs rather than changing historical job specifications.

The format is documented in `docs/CANDIDATE_BENCHMARK_OUTPUTS.md`. Synthetic
fixtures verify schemas, provenance, task routing and Docker file transport;
they do not establish new biological accuracy or independent real-data truth.

## Published clone DNA and CN-LOH evidence added (2026-09-24)

Added `benchmark_published_clones.py`, `benchmark_published_loh.py` and two
preparation/audit scripts. The new `_v2` catalog preserves two CRC clone DNA
profiles crosschecked against segment-level Source Data and two binary CN-LOH
references. It totals about 11.47 MiB and was prepared entirely from already
downloaded official Source Data. No new raw downloads or model requests occurred.

The suite/CLI/ranking expose `published_cn_loh` separately from original FACETS
VCF evaluation. CRC uses the existing clone-profile evaluator with additional
source-table verification. Dataset discovery lists processed references without
claiming their raw RNA inputs are available. RNA-only candidate execution still
cannot claim CN-LOH applicability. See `docs/PUBLISHED_REFERENCE_EVALUATION.md`
for actual comparisons, the small retained numerical discrepancy, and explicit
limits of the selected method/metric audit.

The final real-data intake verification is
`runs/verify-published-reference-intake-20260924/receipt.json`: both CN-LOH
evaluations complete with exact source validation, and dataset discovery finds
nine published reference cases in total. It records source-code, catalog and
registry hashes. The selected CRC native evaluation and its DNA crosscheck
remain in their separately hashed reports; no raw counts are invented for these
published cases.

## Complete prepared GEO input panel and identity gates (2026-09-24)

All 20 prepared GEO observations now have an explicit runnable protocol in
`configs/real_benchmark_geo_complete.json` and identities under
`data/st_cnabench/identities/GEO/`. Official acquired SOFT metadata, its download
receipt, source sample supplementary filenames and observation manifest hashes
are checked before freezing. GSE144240 contributes four patients with three
ST-array replicates each. GSE288483 contributes eight patients; its Pt1/Pt2 file
prefixes must not be interpreted as two patient IDs. Source-verified identity
is mandatory for explicit development/evaluation partitions, and splitting one
patient between those partitions is rejected. Public exposure remains explicit.

The first full-panel attempt was safely rejected because the existing candidate
contract allowed sparse inputs only for CSR callers. An explicit
`observation_conversion: npz_to_csr` option was then added. The exporter preserves
integer counts and all sample/gene/genomic axes and still rejects missing-count
masks. The engineering GEO panel declares this option in
`configs/candidates_streaming_reference_geo.json`; algorithm code and hashes
remain unchanged. Undeclared mismatches stay unsupported.

Actual execution exposed an additional bridge defect: profile export selected
the reader by observation storage, although a CSR caller can emit binary
predictions for an NPZ source. The exporter now selects the binary reader by
the prediction's declared format. Five already computed real outputs were
re-exported successfully without rerunning inference, recorded under
`runs/verify-geo-binary-export-20260924/`. The interrupted batch is preserved with
a separate `termination.json`; its stale running result is not a live process.
The corrected complete batch uses the fresh run directory
`runs/benchmark-geo-complete-csr-v2-20260924/`.

Patient identity, partition leakage, count-preserving conversion, binary export,
legacy export and integration checks passed (54 distinct selected tests). The
full input/truth coverage and remaining access limits are documented in
`docs/REAL_BENCHMARK_DATA_STATUS.md`. These engineering checks and executions
do not establish DNA accuracy for cohorts without matched truth.

The corrected GEO batch has now finished: **40/40 applications completed** on
all 20 sections, with no observation/gene retention mismatch in their exported
profiles. Its result hash is
`818c14ae683cc4d80fc7b78abba8534910c3f4bec56f0849dba47ce3afaa577f`.
`runs/benchmark-geo-complete-summary-20260924/` contains hash-checked application,
task-coverage and resource TSVs plus the study-balanced resource comparison.
All 280 declared dataset/task entries remain: 20 completed resource evaluations,
160 blocked by missing matched references, and 100 unsupported for these inputs
or emitted outputs. Whole-panel status is intentionally `partial`, despite zero
execution failures. Project model API calls are zero.

RNAWindow1 measured 1.38–9.18 seconds per candidate process, with maximum RSS
389,052 KiB; RNAWindow9 measured 1.36–9.72 seconds, maximum RSS 372,264 KiB.
These exclude host export/container startup and are one measurement per pair,
not robust speed estimates. Both configurations are the unchanged build-time
engineering reference, not published callers or newly developed bioalgo methods.

## Explicit mouse reference and published clone evaluation (2026-09-24)

Added `benchmark_genomes.py` with a hash-verified GRCm38/mm10 chromosome-size
reference and an explicit bin mapper using the pinned upstream interval mapping
and intersection functions. The upstream generator remains unchanged and human
evaluation retains its existing native path. The additional reference download
was only 1,405 bytes. Canonical chromosomes, clipped terminal bins, build identity
and interval boundaries are validated.

Added `benchmark_published_mouse.py` and preparation/audit scripts. The new
`references/published_mouse_clones/` catalog has 18 files totaling 5,578,688 bytes,
derived from already acquired Supplementary Figure 20 tables. It holds two DNA
clone tracks and seven imported method outputs on 4,842 shared intervals.
The DNA figure values are standardized, so a separate
`published_mouse_clone_correlation` task provides PCC/Spearman and mean best PCC.
It cannot substitute for raw-copy-ratio F1 truth. CLI, suite, ranking and data
discovery expose the new task; the global task registry now has 15 identifiers,
without rewriting the existing 14-task human protocols.

Actual suite evidence is `runs/benchmark-published-mouse-20260924/`; full
reference coverage was retained. Its partial status reflects two undefined
InferCNV clone-pair correlations caused by a constant predicted clone, not an
execution crash. The independent coordinate-join audit at
`runs/audit-published-mouse-scores-20260924/` checked 68 entries, matched all 64
finite values within 1.95e-15 and preserved four undefined entries. It also
refreshed discovery to ten published reference cases. No caller was rerun and
no project model API request was made.

Selected mm10, clone-profile, published LOH, suite and ranking tests passed:
46 tests, with the expected constant-input correlation warning. Raw-log2 mm10
truth support has fixture validation only; no such independent raw mouse truth
is claimed acquired. Unregistered mouse sections still provide no spot-label
truth, and missing cohorts/ROI definitions/WGD history remain explicit.

## CSR interface throughout automatic development (2026-09-24)

The earlier NPZ-only live-development limitation is now addressed in code by an
explicit `candidate_io_contract: bioalgo_csr_v1` option. Candidate records retain
the chosen contract and declared NPZ-to-CSR conversion. Model-facing instructions
describe streaming inputs and binary outputs without supplying inference code.
The default NPZ route remains available; `configs/live_sparse_benchmark.yaml`
selects CSR development followed by the existing full QC100 Xenium 32um protocol.

`live._run_candidate` now uses the same sparse I/O contract for small simulated
development/evaluation worlds. A bounded host-only scoring view restores the
full simulated axes and leaves omitted entries uncalled. It refuses real inputs
and simulations above one million entries, preserving the existing simulation
metric definitions without densifying high-resolution real observations.
The exporter accepts the simulator's existing `supplied_reference` alias while
continuing to reject unassayed masks rather than treating missingness as zero.

Binary predictions and NPY index maps now join the live stage artifact hashes.
The selected implementations retain their source hash and CSR contract when
passed to `run_real_panel`. No real-result repair is introduced. Tests cover
both I/O modes, simulated filtering denominators, source whitelisting, missing
count masks, gateway interruption/resume, real-stage ordering and binary-result
tampering: **49 selected tests passed** in the dedicated WSL Conda environment.

The actual Docker check is `scripts/verify_live_sparse_bridge.py`, with a fresh
run at `runs/verify-live-sparse-bridge-20260924/`. It explicitly uses the unchanged
build-time streaming reference, not a newly generated algorithm. The current
ordinary and interactive WSL processes have no `LLM_API_KEY`; therefore these
checks do not establish a successful live model-generated CSR cycle. See
`docs/LIVE_SPARSE_CANDIDATE_CONTRACT.md` for the complete interface and evidence
boundary. No new sequencing data download or project model request was made.

That Docker check finished successfully: the same source hash
`ffe6bee2d7c456385d79773efd017ae9621596c14b50ba0201126860296fbba3`
produced 5,760/5,760 callable simulated entries, then completed one planned real
application with all 49,822 observations and 4,774 genes retained/called. Profile
export and scoring completed. The real report hash is
`ee74735a8f1c4811f59846a720bf3ffc108087c844dab8a7524abbf3d7b7716c`.
Of its 13 declared tasks, two completed (RNA consensus and resources), seven
remain blocked by missing matched evidence and four are unsupported. The real
benchmark therefore remains `partial` even though the I/O integration check is
verified. RNA-consensus PCC is -0.0118216007 over 3,554/7,391 reference intervals;
this is not evidence of useful independent CNA recovery. Timing was collected
during engineering validation and is not a controlled comparative speed study.

## Full P6 section from existing small source files (2026-09-24)

Added `p6_observations.py` and `scripts/prepare_p6_full_observations.py` to prepare
the entire locally acquired P6 rep1 matrix without rewriting the legacy capped
demo. All acquired member hashes and the pinned annotation are checked. Strict
barcode joins align counts, tissue coordinates and RNA calibration metadata;
source row order is never assumed. The original 3,712-by-38,606 integer CSR
matrix remains complete in H5AD. The view retains all 3,712 nonempty tissue spots
and 19,755 expressed uniquely mapped autosomal genes, with no size cap. Full
source-slice equality and standard block-reader verification both passed.

The view excludes 6,161 unmapped features, 1,146 non-autosomal features and
11,544 zero-expression genes, all listed individually in `gene_selection.tsv`.
Its 1,234 marker/SPACET normal annotations are calibration references only;
they do not become independent tumor labels. Complete source features remain
available even when ineligible for the genomic view. Prepared files total
18,546,784 bytes, with zero new downloads. Dataset discovery now prefers this
local P6 view while identifying it as the same sample as the old one.

`configs/real_benchmark_p6_full.json` explicitly accounts for all 15 current
task identifiers. Actual Docker execution at `runs/benchmark-p6-full-20260924/`
completed 2/2 unchanged engineering configurations, each retaining/calling all
73,330,560 input entries. Both exported all 19,755 genes over 2,478 eligible
non-calibration spots. The suite reports one completed resource task, eight
blocked by missing matched evidence and six unsupported. Its partial status is
correct and is not an execution failure or evidence of independent DNA accuracy.
Result hash: `36cfa5af522170207c4be16c8fc6a7bbbffccd0cebc90ff859e78fdee598b123`.

Thirty-eight selected preparation, sparse reader and data acquisition tests
passed. The acquisition/discovery receipt is
`runs/verify-p6-full-intake-20260924/receipt.json`. No project model request was
made. The small P6 FACETS VCF remains unavailable through the previously tested
endpoint; original patient access and independent WGD truth gaps remain unchanged.

## P6 small DNA acquisition and actual scoring (2026-09-24)

The earlier P6 network limitation was subsequently resolved through Windows
.NET HttpClient against the same official archive URL. Six bounded HTTP 206
ranges transferred 7,205,464 bytes, including TAR headers; no whole archive,
BAM/BAI or raw sequencing download was performed. WSL verified TAR headers,
member names/sizes, exact ranges and hashes. Together with eight reused members,
`data/st_cnabench/P6_small_complete_20260924/acquisition.json` now accounts for
all 14 non-BAM/BAI regular files in the inspected demo archive.

The matched FACETS VCF contains 36 known total-copy segments and two unknown
minor-copy states. `p6_truth.py` verifies the upstream sample pairing and the
full/legacy observation correspondence. CNA and segmentation accept known TCN
without inventing LCN; the CNA output drops the native loader's ancillary LOH
column. CN-LOH retains its complete-state gate. Forty distinct selected tests
passed for acquisition, truth validation, total-copy/LOH separation, segmentation
and full P6 preparation; one expected upstream SciPy deprecation warning occurred.

The fresh protocol is `configs/real_benchmark_p6_full_dna.json`. The actual run
`runs/benchmark-p6-full-dna-20260924/` reuses byte-identical frozen predictions,
without inference reruns, model requests or historical report modifications.
Two tasks completed, six lack matched evidence and seven are unsupported;
segmentation is unsupported because these engineering candidates emit no segments.
DNA PCC is 0.0118054978/-0.0333318312 on 17,659/27,883 native reference bins.
These results do not demonstrate useful independent CNA recovery.

`runs/audit-p6-full-dna-20260924/` verifies direct overlap mapping and eight
correlation/AUC statistics independently (maximum metric error 2.32e-11).
Its initial denominator discrepancy came from including 1,529 X bins outside
the native autosomal grid; respecting the pinned reference domain resolves it.
No evaluator or saved score was changed to obtain agreement. F1/focal metrics
were not independently audited by this script. See `docs/P6_DNA_REFERENCE.md`.

## Unified prepared-input protocol and actual preflight (2026-09-24)

Added `configs/real_benchmark_public_complete.json` with all 33 current prepared
input views: 20 GEO sections, full DNA-paired P6 and all 12 QC100 SPATCH views.
All 15 task identifiers are declared per view (495 declarations), including
explicit unavailable states. Historical capped/non-QC100 views remain preserved
but are not counted again. Published-reference-only cases keep separate scoring
entry points because their paired executable RNA inputs are not available here.
`configs/live_public_benchmark.yaml` opts into this panel with the CSR contract;
the automatic development path declares NPZ-to-CSR conversion for legacy inputs.

`benchmark plan` freezes and verifies file hashes, Docker image and actual input
axes; shares contract compatibility checks with `apply_candidate`; records all
method/input pairs and task declarations, repeated section views and explicit
full-retention prediction payload estimates. It does not execute inference or
make model calls. The estimate is a single float32 signal plus uint8 mask, not
a bound on total scratch space or an execution admission gate. Prepared section
grouping is not presented as independent biological identity validation.

Actual CLI verification at `runs/benchmark-public-plan-20260924/` found all 66
engineering pairs compatible, 25 declared section groups and four groups of
three resolution views. Of 495 task declarations, 113 are configured, 250 lack
matched evidence and 132 are unsupported. Twenty-three selected planning and
real-execution tests passed, covering preservation of missing denominators,
contract failures, repeated views, altered files, CLI dispatch and no inference
during planning. No full 66-pair execution or new model-generated algorithm is
claimed. The full-retention payload alone is 343,299,189,660 bytes (319.72 GiB),
above the observed 254,914,572,288 bytes (237.41 GiB) free space. Actual full-panel
execution therefore still needs storage-aware batching/archival; the plan does
not silently remove native inputs to fit. See `docs/PUBLIC_BENCHMARK.md`.

## Four-technology execution and smaller-data entrypoint (2026-09-24)

The separate 32um batch has now completed all eight engineering applications
(four platforms, two unchanged candidate configurations). Every prepared input
observation and gene was retained. The frozen source evaluator was unchanged
during execution. The result SHA256 is
`f78008104fc9f90c990f5a226d46aeef0ccdb75ddc8cd3ffe757ce6c231982fa`.
The source run is under
`D:/BioAlgo/benchmark_storage_20260924/spatch-32um-four-platforms/`.

`scripts/summarize_spatch_panel.py` checked all application/report hashes, the
complete method and task denominators, reference coordinates and interval
mapping, then independently recomputed 32 correlation/AUC values. Maximum
metric error was 4.7796322455440077e-11 and mapping error 4.440892098500626e-16.
Audit evidence is in `runs/audit-spatch-four-platforms-20260924/`. F1 threshold
scans were not independently audited. All 60 tasks remain visible: 8 completed,
28 blocked, 24 unsupported. Aggregate `partial` caused CLI exit 1 despite all
candidate processes succeeding. No model requests occurred. Poor RNA consensus
correlations do not establish useful CNA recovery or independent DNA accuracy.

Added `configs/live_small_benchmark.yaml` as an explicit daily-development
entrypoint using full P6 with paired bulk DNA, retaining existing model/provider
and CSR isolation settings. The full 33-view option is preserved. The actual
small-panel preflight at `runs/benchmark-small-entrypoint-plan-20260924/` verified
both engineering configurations and all 15 task declarations; predicted matrix
payloads total 733,305,600 bytes, excluding temporary/copied data. This preflight
did not run a model or repeat inference. Configuration provenance is recorded
in `data/st_cnabench/small_benchmark_entrypoint_20260924.json`.

Native/16um protocols remain prepared but unexecuted optional extensions. The
small-data entrypoint does not launch them. Large raw downloads remain excluded
under the user's smaller-data instruction. See `docs/SMALL_BENCHMARK_START.md`
for the distinction between the runnable harness and unavailable scientific truth.

## Practical-applicability completion gap (2026-09-24)

Re-reading paper Methods identified a genuine missing interface: resource ranks
alone omitted the usability component of practical applicability. Resource groups
in `benchmark rank` can now declare a local usability review or its explicit
unavailability. The review binds the comparison protocol, exact candidate code,
arguments and execution environment, scoring rubric, reviewer and hashed evidence.
Published author scores cannot be relabelled as local reviews. Missing review,
missing resource study or N=1 cannot produce a composite score. Usability enters
once globally alongside the two study-balanced resource metrics, with equal
metric weights and explicit average-rank ties. See `BENCHMARK_USABILITY.md`.

Twenty-four usability/ranking tests passed in WSL. The actual four-platform
resource reports were exercised through `configs/benchmarks/spatch-32um-practicality.json`
and `runs/benchmark-spatch-practicality-20260924/`. All four resource datasets are
available; absence of a candidate usability review correctly leaves the practical
composite blocked, with the underlying measurements and ranks intact. No actual
candidate was assigned a subjective score to make this check pass.

`scripts/audit_published_usability.py` separately checked hash-verified Source
Data. All eight component totals and within-category ranks agree. Thirteen
Figure 6 rows have comparable usability values; three differ from normalization
using each category's own N (CalicoST and two Xclone variants). Those differences
and the unscored SlideCNA row remain explicit in
`runs/audit-published-usability-20260924/`. No source values were corrected and
no claim of exact published normalization reproduction is made. The source's
Efficiency component is retained with its possible overlap with runtime/memory
disclosed. No download, model request or candidate inference occurred in this step.

## Focal event semantics and explicit recovery extension (2026-09-24)

Inspection of the pinned implementation confirmed that Focal_T1/T2 sensitivity
counts aligned bins, whereas paper Methods describes event-level sensitivity
and event-count-weighted aggregation. New CNA reports disclose the native bin
scope. The original upstream code and historical results are unchanged.

`scripts/audit_published_focal.py` checks the two downloaded Figure 8 source
tables, explicitly maps their different scale labels and joins all 1,326
sensitivity rows to 168 count rows (28 datasets, 13 method configurations).
There are 620 sensitivity*count products incompatible with an integer recovered
event count at 1e-6 tolerance. No products were rounded into invented events.
The script also saves 78 count-weighted published-sensitivity summaries on a
fixed common panel, retaining 19 excluded positive-count dataset/scale/panel
combinations. This is not an exact event-level reproduction. Evidence is in
`runs/audit-published-focal-20260924/`.

`benchmark_segmentation.py` now adds a separately named event recovery track
using its existing explicit reciprocal-overlap matching. Each original truth
event counts once; focal thresholds are strict. Type 2 uses the pinned HG38
midpoint arm convention and reports unknown classification. This is a local,
direction-agnostic interval-recovery extension, not signed gain/loss correctness
or a silent replacement for native focal bin metrics. `benchmark focal-summary`
pools integer event counts over a fixed common candidate panel, rejects repeated
DNA references and inconsistent subset counts, and keeps missing evidence visible.

Thirty-six distinct related tests passed, including an actual segmentation
report passed directly into the focal summary adapter. Actual P6 truth inventory
found 9 altered events among 36 assayed segments, with 2 Type 1 and 3 Type 2
events. Both frozen engineering applications explicitly lack segment outputs,
as verified in the hashed source run receipt. Therefore the real CLI invocation
using `configs/benchmarks/p6-focal-recovery.json` remains blocked and emits no
candidate recall; this is recorded in `runs/benchmark-p6-focal-capability-20260924/`.
The evaluator did not derive or optimize calls to make the benchmark pass.
See `docs/BENCHMARK_FOCAL.md` for exact units and limitations.

## Pathology soft references and publisher acquisition closure (2026-09-24)

Paper Methods uses pathology grades as a soft reference for organ-wide clone
structure. The label adapter now explicitly accepts
`truth_kind: pathology_grade_soft_reference` only for `subclone_detection_organ`,
requiring the grading system, annotation provenance and the concordance role.
Reports disclose pathology concordance rather than independent clone or tree
accuracy. Ranking rejects mixing this role with independent clone labels.
Calibration exclusion, missing calls and sample pairing remain enforced.
The prior combined label/ranking/suite check passed 31 tests; three additional
ranking-role cases passed in the completed full regression.

Actual observation metadata from all four paper SPATCH technologies was reread,
with complete source-documentation hashes verified. The four columns describe
cell type, spatial cluster, shared CODEX region and QC, not direct tumor/normal
labels. The audit therefore created no malignancy truth. Evidence is in
`runs/audit-spatch-label-sources-20260924/`; count matrices were not reread by this
metadata-only audit. See `docs/BENCHMARK_LABEL_REFERENCES.md`.

The interrupted MOESM3 publisher PDF was retrieved in a fresh bounded request:
28,163,720 bytes, 55 parseable pages, SHA256
`6b9b8132b71c2ec71be0463b0fde568da3b8ac51a521eddb1a476a40c9a59c2c`.
Its old partial and failed catalog entry remain preserved. Page 34's annotation
source table was rendered with bundled Poppler and visually inspected.
`data/st_cnabench/paper_assets/current_acquisition_20260924.json` rechecks all
four publisher attachments and all 63 extracted Source Data tables by bytes
and hashes. This closes the publisher-attachment gap, not controlled cohort
access or missing barcode-level annotations.

A complete WSL pytest run finished with 447 passed, 1 skipped and no failures
in 910.66 seconds. Evidence is `runs/benchmark-readiness-20260924/tests.xml`.
The sole skip is the opt-in Docker test described below; matching its testcase
identity across both JUnit files establishes passing evidence for 448 distinct
test items. These tests establish engineering behavior, not biological accuracy.
The normally opt-in real Docker optional-output transport test was also run
against the pinned candidate image and passed (1 test, 3.51 seconds), with
JUnit evidence at `runs/benchmark-readiness-20260924/docker-outputs.xml`.
That test validates sandbox mounts, isolation and actual label/segment/clone
profile transport using synthetic data; it is not biological performance.

The final source inventory independently rehashed 615 acquired files totaling
3,832,171,383 bytes against their acquisition receipts, with no mismatch.
`runs/benchmark-readiness-20260924/small_data_inventory.json` records every path,
size and SHA256. This total includes source archives, extracted source members,
publisher files and pinned code; it is not total workspace disk usage and does
not include all prepared views or prediction outputs. No download, model request
or inference was performed by this final check.
