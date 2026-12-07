# Additional ST-CNABench task inputs

These commands use the pinned upstream implementation. Files are hash-checked;
metadata must come from the real run and source review, not invented values.
Output directories must be new. These tasks require no model API requests.

## Batch suite

```bash
bash scripts/bioalgo.sh benchmark suite --spec suite.json --output new-report
```

`suite.json` declares `schema_version: "1.0"`, a nonempty `required_tasks` list,
and `evaluations`. Each evaluation has a unique filesystem-safe `id`, a `task`,
`inputs` mapping method names to manifest paths, a `truth` path when required,
and optional task-specific `parameters`. Relative paths resolve against the
suite specification directory. Task identifiers are `cna_profile`, `cn_loh`,
`tumor_normal`, `subclone_detection_in_slice`, `subclone_detection_organ`,
`subclone_genomic_profile`, `segmentation_accuracy`, `clonal_evolution`, `cna_resolution`, `computational_efficiency`,
`rna_proxy_profile`, `published_dna_correlation`, `normal_diploid_rmse`, and
`published_cn_loh`, and `published_mouse_clone_correlation`. The last five retain distinct reference semantics; see
`PUBLISHED_REFERENCE_EVALUATION.md` rather than treating every reference as DNA
copy-state truth.

When a task cannot run, use an explicit `unavailable_reason` and optional
`unavailable_kind` (`blocked` for missing evidence, `unsupported` for an
inapplicable task or unsupported output). Required tasks cannot disappear from
the plan. The suite invokes only fixed adapters; no arbitrary commands from
the specification are executed. One failed task does not prevent later tasks.
Results retain input-plan hashes, per-task report hashes and all failure reasons.
There is no cross-task accuracy total. A partly evaluated suite returns nonzero
exit status; unsupported/missing-truth tasks never count as passed evaluations.

`scripts/apply_relative_candidate.py --measure-resources --image IMAGE` applies
a frozen candidate in Docker with resource capture and writes a measurement
manifest automatically. Use an image containing GNU time. The default origin
for this explicit application is `build_time_reference`, describing a frozen
supplied implementation; it does not claim that this application generated new
algorithm code. `scripts/evaluate_p6_application.py` connects a measured P6 run
to profile export and a complete, explicitly gated task plan. Its current
partial status is expected until missing truth and candidate outputs exist.

## Study-balanced task ranking

```bash
bash scripts/bioalgo.sh benchmark rank \
  --spec configs/benchmarks/p6-frozen-v4-1-ranking.json \
  --output /absolute/path/new-ranking-report
```

The supplied P6 example contains only one frozen method and no DNA accuracy
report; its expected result is blocked, with raw resource values preserved in
`dataset_values.tsv`. It demonstrates input wiring, not a biological ranking.

Ranking specifications declare `schema_version: "1.0"`, a fixed list of method
names, a `comparison_protocol`, and `groups`. Freeze candidate versions, input
information tiers, held-out samples, calibration rules and study membership in
the protocol before evaluation. Each group declares `id`, `metrics` (objects
with `task` and `metric`), and the complete `datasets` panel. Each dataset needs
`dataset_id`, `study_id`, and `reports` keyed by adapter task. Each report entry
contains `path` (relative to the specification) and `sha256`, or an explicit
terminal `status` plus `unavailable_reason`. Dataset IDs must match report
provenance; report hashes and pinned upstream versions are verified.

Supported representative metrics are PCC/Max_Macro_F1 for CNA, LOH_ROC_AUC /
LOH_PR_AUC for CN-LOH, MCC/F1_Score/Call_Rate for tumor classification, ARI for
clone labels, native_mean_best_max_f1 / native_mean_best_pcc for clone genomic
profiles, and runtime_sec/peak_rss_kib for resources. Native LOH_PR_AUC is average
precision. Use both clone-label and clone-genomic entries in the same in-slice
group when reproducing the paper's ARI/maximum-F1 combination. Other distinct
biological tasks cannot be collapsed into one group. Descriptive event length
and exploratory trees are not accepted as accuracy metrics.

The implementation follows Methods, "Method overall ranking": rank methods
within each dataset/metric, average ranks within each study, average studies
equally, re-rank, normalize as `1-(rank-1)/(N-1)`, then average metric scores
equally within the task. Average ranks resolve ties (an explicit implementation
choice). No cross-task overall score is emitted. Resource-only ranking omits
usability and is not the full practical-applicability composite.
Resource groups can now add a hash-bound local `usability` review for the
three-metric composite; see `BENCHMARK_USABILITY.md`. Missing review evidence
blocks that composite while preserving the resource measurements.

All selected metrics and methods use the same complete dataset subset within a
group. Missing/nonfinite metrics never receive zero or a best rank. Excluded
datasets and reasons remain visible; conditional subset results are marked
partial. If any declared study has no complete comparable dataset, ranking is
blocked. With one method, normalization is undefined and no rank is emitted.
Incomplete results return a nonzero CLI exit status. Raw data, per-dataset
ranks, per-study ranks, balanced means and normalized scores remain auditable.

## Labels and spatial coordinates

Organ-level pathology grade concordance has an explicit soft-reference mode,
separate from independent clone-label accuracy. See `BENCHMARK_LABEL_REFERENCES.md`
for the required provenance and ranking separation. No tumor labels are inferred
merely from SPATCH epithelial cell-type annotations.

`benchmark labels --task tumor_normal` and `--task subclone_detection_in_slice`
require independent labels and verified coordinate units. For physical or pixel
coordinates, supply `--spatial-threshold` explicitly in the declared units.
Only `array_indices` retains the historical default of 2.1. A micrometer or pixel
threshold is not interchangeable with the same number of array steps. Freeze
this choice before comparing methods; do not tune it on evaluation scores.

The original paired colon DNA/RNA study's transferred labels can be prepared
using `scripts/prepare_paired_spatial_truth.py --coordinate-space native-rna`.
This preserves deposited DNA assignments while placing each label at its exact
RNA barcode's original tissue coordinates, converted by the source's 0.65
micrometers per coordinate unit. Outputs under
`data/st_cnabench/truth/colon4-original-rna-space/` contain `truth.json` for clone
labels and `tumor_normal.truth.json` for DNA-derived normal/tumor labels. The
source DNA analysis defines cluster 1 as normal and 2/3 as tumor subclones.

These are annotations transferred between adjacent sections, with registration
uncertainty; they are not same-cell DNA measurements. Without the RNA matrix,
the source's >100-count filter cannot yet be applied. The benchmark-paper bin10
aggregation is not reconstructed by these bead-level manifests. Full CNA clone
profiles require additional source matrices and cannot be inferred from labels.

## Segmentation accuracy (paper-derived extension)

```bash
bash scripts/bioalgo.sh benchmark segmentation \
  --prediction MethodA=/absolute/path/segments.json \
  --truth /absolute/path/facets_truth.json --output /absolute/path/new-segment-report
```

This supplements the pinned native code with equations 1-2 from paper page 19;
the native `resolution` task only describes lengths. A suite uses task
`segmentation_accuracy`. Ranking accepts `matching_rate` (higher is better),
`mean_boundary_error` (lower is better) and `altered_region_iou` (higher is better).
The paper's representative segmentation ranking uses matching rate and boundary
error together. Undefined boundary error blocks a complete two-metric ranking.

Predictions use the `segments` manifest and `Unit/Chromosome/Start/End` TSV
contract documented below, but `analysis_unit` must be `sample` or `section`
and `eligible_units` must contain exactly the matched truth's dataset ID.
Each row is a called altered segment, not a gene or neutral bin. All methods
must use the same sample, patient and GRCh38 build. Empty calls are valid;
overlapping predicted segments are rejected as ambiguous event boundaries.

Truth uses the independently paired bulk FACETS VCF contract of `cna-profile`.
For this boundary-sensitive task, inclusive VCF POS/END becomes half-open
`[POS-1, END)`. This differs explicitly from the pinned native CNA profile
loader's legacy POS handling. Every non-diploid total-copy segment is an altered
truth event; copy-neutral LOH is outside this track. Caller boundaries are
retained without silently merging adjacent events. Bulk DNA cannot be used as
independent truth for every spot.

A truth segment is recovered if at least one prediction overlaps at least 50%
of both its length and the prediction's length. Predictions may be reused for
multiple truth events, as this is a GT-centered recovery rate. Among qualifying
pairs, select highest IoU, then lowest normalized boundary error, then ascending
coordinates. This deterministic choice is explicit because the paper does not
specify how to choose between multiple matches; all qualifying pairs are saved.

For a matched half-open pair, error is
`(abs(pred_start-gt_start)+abs(pred_end-gt_end))/(2*(gt_end-gt_start))`.
Unmatched truth events remain in the matching-rate denominator. Mean boundary
error uses only recovered truth events; no matches means null, never zero.
Altered-region IoU measures base pairs in the union of DNA-assayed intervals;
predicted base pairs outside this coverage are reported separately. Matching
always uses original, unclipped prediction boundaries and lengths. With no
truth or predicted altered regions, IoU is undefined, not a perfect score.

## CNA resolution (descriptive)

The segmentation adapter also exports an explicitly separate focal event-recovery
track. `benchmark focal-summary` pools its event counts across a fixed dataset
panel; native Focal_T1/T2 bin sensitivities cannot substitute for these counts.
See `BENCHMARK_FOCAL.md` for definitions, source-table discrepancies and limits.

```bash
bash scripts/bioalgo.sh benchmark resolution \
  --prediction MethodA=/absolute/path/segments.json \
  --output /absolute/path/new-resolution-report
```

Repeat `--prediction` for another method. `segments.json` contains:

```json
{
  "segments": "events.tsv",
  "sha256": "SHA256 of events.tsv",
  "dataset_id": "verified section ID",
  "patient_id": "verified patient ID",
  "genome_build": "GRCh38",
  "analysis_unit": "section",
  "eligible_units": ["section ID"],
  "interval_convention": "0-based-half-open",
  "segment_kind": "called_cna_events",
  "event_definition": "Record frozen calling threshold, segmentation procedure and calibration exclusion"
}
```

The TSV columns are `Unit`, `Chromosome`, `Start`, `End`. Supply called CNA
events, not every measured gene, every bin or neutral segments. A header-only
TSV is valid when no events are called; eligible units are still retained.
Overlaps within one unit/chromosome are rejected. Methods must share sample,
build and eligible units. Event definitions remain visible in the report.

The output contains events, event-length summaries and the native resolution
plot. Shorter events are not evidence of better accuracy; this output supplies
neither an accuracy score nor a ranking. Upstream plots only the 10 kb–1 Gb
range; TSV and summary statistics retain events outside this range.

## Computational efficiency

```bash
bash scripts/bioalgo.sh benchmark efficiency \
  --measurement MethodA=/absolute/path/measurement.json \
  --output /absolute/path/new-efficiency-report
```

The manifest contains relative `perf`, its `sha256`, `dataset_id`,
`input_sha256`, `hardware` (CPU, memory allocation, thread count and relevant
accelerator details), `execution_environment` (pinned image/environment),
`measurement_scope` (such as fit-and-predict, specifying whether preprocessing
is included), `measurement_tool: "GNU time -v"`,
`memory_scope: "algorithm_process_tree"`, and terminal `status`.

Capture GNU time **inside the execution environment around the algorithm**.
Timing the host Docker client does not measure container memory. Use English
GNU time output (`LC_ALL=C`) containing wall time, maximum RSS, CPU percentage
and exit status. `JobRunner.submit_job(..., measure_resources=True)` now captures
`resource_usage.perf` around the algorithm inside Docker, or around the Python
interpreter in explicitly enabled Linux host mode. This opt-in changes the job
fingerprint; default/old runs are unchanged and cannot be retroactively assigned
peak RSS. Killed jobs can have missing/incomplete logs, recorded as such.
The container must contain `/usr/bin/time`; `container/Dockerfile.resources`
extends an existing candidate image without reinstalling scientific packages.
Pin the resulting immutable image ID in the environment registry.

All compared runs must have identical inputs, hardware, environment and timing
scope. Failed, timed-out, cancelled and missing-artifact runs appear in the
table, but not in successful-run comparison plots. Incomplete GNU time logs
are rejected rather than silently filled with zeros. Upstream memory values
are rounded GiB despite its GB axis label; exact KiB are also retained.
GNU time maximum RSS is not summed simultaneous memory of all child workers.

## Current integration limits

These are callable adapters with engineering-fixture tests, not evidence that
real algorithms have been evaluated on every dataset. Automatic candidate event
export and production-run measurements are now connected by `real_execution.py`
and `benchmark_outputs.py`; missing candidate sidecars remain unsupported rather
than being inferred by the evaluator. See `CANDIDATE_BENCHMARK_OUTPUTS.md`.
The real-data standardization and independent-truth gates still apply.

## Clonal evolution (exploratory inference)

```bash
bash scripts/bioalgo.sh benchmark evolution \
  --profile MethodA=/absolute/path/clone_profiles.json \
  --mode parsimony --output /absolute/path/new-tree-report
```

Use `--mode subset --subset-tolerance 0.05` for the alternative native procedure.
The manifest contains relative `clone_profiles`, its `sha256`, `dataset_id`,
`patient_id`, `clone_definition`, `binning_provenance`, `genome_build: GRCh38`,
`interval_convention: 0-based-half-open`, and
`signal_units: log2_relative_expression`. The TSV columns are `BinID`,
`Clone_ID`, `Chromosome`, `Start`, `End`, `CN_Score`.

Profiles must cover every clone/bin combination with finite observed values.
Missing values are rejected before upstream can fill them as neutral. Bin
coordinates must be consistent, nonoverlapping and unique; at least two clones
are required. Results include node/edge data from the pinned tree implementation,
input provenance, mode and limitations. Native discretization/rooting are
assumptions. No tree accuracy, historical WGD or temporal claim is produced.

## Copy-neutral LOH

```bash
bash scripts/bioalgo.sh benchmark cn-loh \
  --prediction MethodA=/absolute/path/loh_profile.json \
  --truth /absolute/path/truth.json --bin-size 100000 \
  --output /absolute/path/new-loh-report
```

The prediction manifest contains relative `loh_profile`, its `sha256`, matching
`dataset_id`, `patient_id`, `genome_build: GRCh38`,
`interval_convention: 0-based-half-open`,
`event_definition: "TCN=2 and LCN=0"`,
`signal_units: cn_loh_probability_or_fraction`, and documented `allele_evidence`.
The TSV columns are `Chromosome`, `Start`, `End`, `LOH_Status`; scores must be
finite values between zero and one. Use sample-level nonoverlapping segments.
Do not relabel a relative RNA profile or all-LOH score as copy-neutral LOH.

The truth uses the same matched bulk FACETS VCF manifest as `cna-profile`.
Missing total/minor copy states are rejected, not imputed. The wrapper renames
the native loader's `LOH_Status` to the mapper's required `GT_LOH_Status`, then
uses native common-bin intersection and metrics. Method coverage, truth
coverage and the shared-bin denominator are saved. Zero overlap produces no
score. The positive truth class is exactly TCN=2/LCN=0; deletion-associated
LOH is outside this class. Native maximum F1 is an evaluation oracle, not a
threshold selected for future predictions. Bulk truth does not validate
per-spot alleles or historical WGD.

This strict total-plus-minor requirement applies to CN-LOH. Total-copy CNA and
total-copy segmentation require known TCN but can use a segment whose minor
state is unknown. Their reports do not emit default-imputed LOH labels. The
acquired P6 VCF demonstrates this distinction: 36 total-copy segments, of which
two lack minor-copy states. Its unfiltered VCF remains ineligible for the strict
CN-LOH path while supporting matched bulk total-copy comparison.

## Subclone genomic profile matching

```bash
bash scripts/bioalgo.sh benchmark clone-profiles \
  --profile MethodA=/absolute/path/predicted_clones.json \
  --truth /absolute/path/dna_clones.json --bin-size 100000 \
  --gt-log2-threshold 0.09 --output /absolute/path/new-clone-report
```

This is the genomic view of the native in-slice subclone task. Cellular/spatial
label scores remain under `benchmark labels`; neither track substitutes for the
other. A batch suite can request it using task `subclone_genomic_profile`,
`inputs`, `truth`, and optional `bin_size` / `gt_log2_threshold` parameters.

Both manifests contain relative `clone_profiles`, its `sha256`, `dataset_id`,
`patient_id`, `clone_definition`, `binning_provenance`, `genome_build: GRCh38` or `GRCm38`,
and `interval_convention: 0-based-half-open`. TSV columns are `BinID`, `Clone_ID`,
`Chromosome`, `Start`, `End`, `CN_Score`. Intervals must be nonoverlapping and
within the reference; every supplied clone/bin combination must have a finite
value. Missing values are never interpreted as normal copy number. Different
methods may cover different intervals; the native global intersection determines
the common reference bins, with per-clone retained coverage recorded.

Predictions declare `signal_units: log2_relative_expression` or `log2_copy_ratio`.
Truth requires `truth_kind: independent_dna_clone_profiles`, `dna_assay`,
`pairing_source`, `signal_units: log2_copy_ratio`, and `copy_ratio_baseline`.
Normal clone exclusions must be explicit in `normal_clone_ids` (including `[]`);
this list must match the pinned implementation's rule that a normal clone's name
contains `normal`, case-insensitively. Metadata is a provenance declaration,
not an automatic proof that an assay or clone assignment is independent.
Bulk pseudobulk DNA does not establish distinct clone profiles.

GRCm38 uses the separately verified UCSC mm10 chromosome-size reference through
`benchmark_genomes.py`, retaining the pinned native interval mapping and metrics.
Human and mouse manifests cannot be mixed. Mouse raw-log2 DNA truth is not yet
available locally; that raw-truth path has engineering-fixture validation only.
The acquired mouse figure DNA is standardized and is accepted only by the
separate `published_mouse_clone_correlation` task, never as raw-log2 F1 truth.
That task ranks `mean_best_pcc` and also reports per-pair Spearman correlation.

Outputs contain native PCC and maximum-F1 matching matrices, best matches for
each truth clone, native mean best scores, aligned profiles and coverage.
Matching is not one-to-one: multiple DNA clones may select the same prediction.
Maximum F1 is truth-optimized and is not a threshold for future deployment.
Constant profiles yield undefined correlations, saved as null and reported as
partial evaluation; the native mean skips these undefined pairs. Normal-named
truth clones are excluded from score rows by the upstream procedure. These
scores do not assess spatial assignment, abundance, tree accuracy or WGD.
