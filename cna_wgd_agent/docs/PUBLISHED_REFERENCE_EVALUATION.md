# Evaluating against published processed DNA references

These adapters use small official Source Data tables from
https://www.nature.com/articles/s41467-026-77500-5 . They complement the existing
FACETS-based evaluation; they do not reconstruct unavailable raw copy states.

## Available references

### Additional clone DNA and CN-LOH references (2026-09-24)

The current small-file catalog is
`data/st_cnabench/references/published_clone_loh_figures_v2/catalog.json`
(32 files, 12,027,886 bytes). It contains:

| Published case | DNA reference | Scope |
|---|---|---|
| SlideRNAseq_human_colon | Two clones, 10,213 bins each | Clone profile PCC and maximum F1 |
| cHC-1L | 13,598 binary CN-LOH bins | ROC AUC, average precision, maximum F1, PCC, Spearman |
| ccRCC_PD43824_g | 9,027 binary CN-LOH bins | Same CN-LOH metrics |

CRC Figure 4a DNA values were checked against Figure 4b's independently
tabulated 26/27 segments and four repeated panels. Coordinate matching, rather
than source bin-ID string equality, gives a maximum absolute difference of
4.17e-17. The source uses a normal DNA cluster as its diploid baseline. The
published comparison subset does not supply raw RNA counts, spot assignments,
or a mapping to original deposited bead cluster IDs. Imported predictions use
`paper_harmonized_cna_signal`, since the paper harmonizes continuous log signals
and discrete CNA events. They are not all RNA log ratios. The unversioned first
preparation is retained for provenance but superseded by `_v2`; do not use its
generic prediction-unit labels.

CN-LOH positives are TCN=2 and LCN=0. `published_cn_loh` remains separate from
the original-VCF `cn_loh` task. It requires exact hg38 100kb bin coordinates,
declared allele evidence, matched sample identity and an explicit shared-bin
coverage gate. It refuses missing-bin zero filling. Published references and
imported predictions are checked against the source tables at evaluation time.
An RNA-count-only candidate still has no valid allele input for this task.

```bash
bash scripts/bioalgo.sh benchmark published-cn-loh \
  --profile Candidate=/absolute/path/to/loh_profile.json \
  --truth data/st_cnabench/references/published_clone_loh_figures_v2/cHC-1L/GT/profile.json \
  --minimum-coverage 0.5 --output runs/new-published-loh
```

The suite accepts task `published_cn_loh`; CRC uses the existing
`subclone_genomic_profile` task and `benchmark clone-profiles` entry point.
`bioalgo data list` discovers all ten published reference cases, including the mouse case below, separately
from candidate count inputs. These references do not change the availability
of controlled raw cohorts or supply WGD truth.

Actual native evaluations are recorded in
`runs/benchmark-published-clone-loh-20260924/suite/`. The corrected summary audit
is `runs/benchmark-published-clone-loh-audit-v2-20260924/result.json`.
It checked 30 LOH metrics, 12 CRC PCC entries across six imported methods, and
four native CRC maximum-F1 values for Clonalscope WGS/NoWGS. Of 44 finite
comparisons, 43 agree within 1e-8. Xclone cHC-1L Spearman differs by 3.29141e-8;
the difference is retained, not hidden by increasing tolerance. Two CalicoST
CRC PCC values are undefined for constant predictions, as in the published
summary. The other four callers' CRC maximum F1 has not been recomputed here.
These are imported-output audits, not local executions of those callers or a
new bioalgo algorithm performance claim.

Supplementary Figure 17 contains four further CRC caller tracks (InferCNV,
SCEVAN, Xclone and Numbat). Its GT values are per-clone sample-standardized
z-scores, **not** the raw log2 DNA values in Figure 4a. Exact coordinate matching
shows z-score reconstruction errors below 9e-16, while naive raw-value
differences exceed 2.3. `runs/audit-crc-supplementary-scale-20260924/result.json`
records this check and eight additional best-clone PCC comparisons, all matching
the paper within 1e-8. Together with the earlier six-method audit, all ten
methods' CRC PCC entries have been checked (CalicoST's two entries remain
undefined). The extra z-scored tracks are not fed to the raw-copy-ratio F1
adapter. The repeatable audit is `scripts/audit_crc_supplementary_scale.py` with
an explicit fresh `--output` directory.

The verified catalog is
`data/st_cnabench/references/published_dna_figures/catalog.json`.

| Section | Reference bins | Supported evaluation |
|---|---:|---|
| HCC-2T | 9,077 | PCC and Spearman correlation |
| HCC-4L | 8,428 | PCC and Spearman correlation |
| cHC-1L | 10,081 | PCC and Spearman correlation |
| cHC-1N | 7,487 | Normal-tissue RMSE, requiring raw log2 candidate predictions |
| HCC-3N | 7,871 | Normal-tissue RMSE, requiring raw log2 candidate predictions |
| HCC-4N | 2,044 | Normal-tissue RMSE, requiring raw log2 candidate predictions |

Every reference interval is checked against the pinned hg38 100 kb bins and the
verified source-table GT rows. These are published comparison subsets, not full
genome coverage or spot-level truth. No WGD labels are available. The catalog also
preserves 77 published method tracks with `prediction_origin=published_figure_zscore`
and `locally_executed=false`; importing them does not execute the methods.

## Bioalgo entry points

### Mouse clone correlations (GRCm38/mm10)

`data/st_cnabench/references/published_mouse_clones/catalog.json` contains two
published DNA clone profiles and seven imported method outputs from Supplementary
Figure 20a-c. The prepared files total 5,578,688 bytes and reuse the acquired
Source Data. The only additional download was UCSC's 1,405-byte
[mm10 chromosome-size reference](https://hgdownload.soe.ucsc.edu/goldenPath/mm10/bigZips/mm10.chrom.sizes).
Its receipt and SHA256 are checked at evaluation time. The explicit GRCm38
mapping extension uses canonical chromosomes and the pinned native interval
mapper; the upstream hg38 generator is neither modified nor used for mouse.

```bash
bash scripts/bioalgo.sh benchmark published-mouse-clones \
  --profile Candidate=/absolute/path/to/clone_profiles.json \
  --truth data/st_cnabench/references/published_mouse_clones/GT/profile.json \
  --minimum-coverage 0.5 --output runs/new-mouse-correlation
```

The suite task is `published_mouse_clone_correlation`. Both DNA clone tracks
are sample-standardized z-scores, verified against repeated GT rows in all
three source tables. Therefore evaluation provides clone-pair PCC/Spearman and
mean best PCC, without copy-state F1, segment boundaries, WGD or spot-label
accuracy. Best matching may reuse a predicted clone. There is no missing-bin
zero fill; sample identity, genome build and shared coverage are checked.
The adjacent mouse sections have no verified spatial registration.

The actual seven-method imported-output evaluation is
`runs/benchmark-published-mouse-20260924/mouse-clone-correlation/result.json`.
All 4,842 reference intervals were retained. One InferCNV clone is constant,
leaving two undefined clone pairs; the report correctly remains `partial`.
`runs/audit-published-mouse-scores-20260924/result.json` independently joined
original source coordinates and recomputed 68 correlation entries: 64 finite
values matched (maximum absolute error 1.95e-15), and four undefined values
remained undefined. This checks arithmetic against source tracks, not an
unavailable published score summary or local execution of the seven callers.
The repeatable audit is `scripts/audit_published_mouse_scores.py`.

Export a candidate's sample-level profile with the existing `benchmark export-profile`
command. Its sample/build provenance must match the reference; multiple methods
must have matching observation fingerprints when supplied.

```bash
bash scripts/bioalgo.sh benchmark published-dna-correlation \
  --profile Candidate=/absolute/path/to/profile.json \
  --truth data/st_cnabench/references/published_dna_figures/HCC-2T/reference.json \
  --minimum-coverage 0.5 --output runs/new-dna-correlation

bash scripts/bioalgo.sh benchmark normal-rmse \
  --profile Candidate=/absolute/path/to/raw-log2-profile.json \
  --truth data/st_cnabench/references/published_dna_figures/HCC-3N/reference.json \
  --minimum-coverage 0.5 --output runs/new-normal-rmse
```

The corresponding suite tasks are `published_dna_correlation` and
`normal_diploid_rmse`, with `inputs`, `truth`, and optional `minimum_coverage` in
`parameters`. Ranking supports the former's correlations as higher-is-better and
`Normal_RMSE` as lower-is-better. RNA-proxy, processed-DNA correlation, normal RMSE
and full FACETS-based CNA accuracy remain separate task groups.

Correlation uses pinned ST-CNABench common-bin mapping and the same scipy
correlation definitions. It accepts raw log2 or explicitly standardized RNA
signals. It does not infer gain/loss classes from the signs of z-scores.

Normal RMSE is a paper-derived extension: `sqrt(mean(signal**2))` on shared bins,
with the paper-documented expected neutral log2 baseline of zero. It never centers
or standardizes predictions. Empty outputs and insufficient coverage are rejected,
not assigned RMSE zero. Published figure z-scores are rejected even when someone
changes their declared units to raw log2: their original amplitude is unavailable.

## Actual verification and unresolved source differences

`scripts/recompute_published_dna_benchmark.py` ran the suite for the six reference
sections. The three tumor-section correlation evaluations completed; the three
normal RMSE reproductions remain unavailable because raw method signal amplitudes
were not supplied by these figures.

The run at `runs/benchmark-published-dna-reproduction-20260924/` compared 78 values
(13 methods x 3 sections x 2 correlations) against Figure 2b. At a predeclared
absolute tolerance of `1e-8`, 63 agree and 15 differ; maximum discrepancy is
0.0234463954. This is not an exact numerical reproduction of the paper summary.

`scripts/audit_published_dna_discrepancies.py` computed all correlations directly
from the source figures with both default and round-trip float parsing. These
156 calculations agree with the adapter within `4.07e-11`, while both parser modes
retain the same 15 discrepancies against the summary. The discrepancy's source
is unresolved without original pre-figure outputs/export procedures. Neither
reference values nor tolerances were changed to force a match.

For 29 of 38 normal figure tracks, naive RMSE on the standardized values differs
from the published raw-scale RMSE; nonconstant standardized profiles naturally
have RMSE near one. The remaining numeric coincidences do not recover the missing
original scale. See `normal_scale_audit.tsv` and `source_consistency_audit.json`.

These checks validate the processing and disclose limitations. They are not
local executions of the 13 published methods or tests of a new bioalgo candidate.
