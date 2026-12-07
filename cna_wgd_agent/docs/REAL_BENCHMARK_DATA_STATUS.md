# Data coverage and remaining acquisition limits

For routine smaller-data development, start with `docs/SMALL_BENCHMARK_START.md`
and `configs/live_small_benchmark.yaml` (full P6, matched bulk DNA). The 33-view
protocol remains an optional comprehensive catalog, not the default workload.

Current scope follows the user's smaller-data instruction: retain processed
observations, images, annotations and truth; skip large raw sequencing archives.
The approximately 2.02 TiB HRA011129 archive and approximately 179 GiB paired
study FASTQ transfer are excluded. Partially acquired historical files are not
accepted as completed datasets. No uncontrolled raw downloader is needed to
execute the available panels below.

The current publisher-asset receipt is
`data/st_cnabench/paper_assets/current_acquisition_20260924.json`: all four
publisher-listed supplementary/source-data attachments and all 63 extracted
Source Data tables were rechecked by byte count and SHA256. The formerly
interrupted MOESM3 peer-review file is now complete (28,163,720 bytes, 55 pages)
under `paper_assets/retry_moesm3_20260924/`; its old partial file and failed receipt
remain preserved. This resolves that small-attachment gap, not external cohort
access restrictions.

## Locally usable observations and references

| Paper cohort | Observation coverage | Independent or surrogate reference |
|---|---|---|
| cSCC, GSE144240 | 12 complete prepared ST-array sections, four patients; 8,671 retained spots | Matched raw DNA-derived copy truth not prepared |
| cSCC P6 Visium | Full local rep1 view: 3,712 spots, 19,755 expressed uniquely mapped autosomal genes; original 38,606-feature matrix preserved | Official matched WES/FACETS VCF: 36 known total-copy segments; two unknown minor-copy states. Also paired tumor/normal 100kb WES counts. The 1,234 RNA calibration labels remain separate from independent truth |
| OV, GSE288483 | Eight complete prepared sections, eight patients; 15,322 retained spots | Matched WES requires author-approved access |
| Paired spatial CRC | Original deposited registered coordinates/labels and published two-clone DNA profiles | Adjacent-section DNA label transfer; published 10,213-bin clone DNA comparison subset. RNA expression requires unavailable Single Cell Portal access |
| Auxiliary mouse liver metastasis | Supplementary Figure 20: seven imported method outputs and two DNA clone tracks, 4,842 common intervals | Verified mm10/GRCm38 mapping extension; standardized DNA clone correlations only. Unregistered adjacent sections, no transferred spot truth or raw-copy-state F1 |
| HCC | Raw ST/WES controlled; three published tumor and three normal reference tracks available | Processed DNA correlation/normal references; one published CN-LOH reference. Not original FACETS or per-spot truth |
| ccRCC | Raw ST/WES controlled | One published binary CN-LOH reference, 9,027 bins |
| PRAD | Raw cohort controlled | No verified tumor-clone/tree truth locally available |
| High-resolution SPATCH COAD | Four technologies with QC100 native/16um/32um inputs (12 variants) | Patient-matched RNA consensus only; exact paper ROI IDs not recovered |

The current SPATCH source metadata was re-inspected in
`runs/audit-spatch-label-sources-20260924/`: source-defined cell types, spatial
clusters, shared CODEX regions and QC flags are present, but no direct tumor/normal
label column. Epithelial identity is not relabelled as malignant. This checks
existing observation metadata and complete source documentation, not all possible
unacquired assets. See `BENCHMARK_LABEL_REFERENCES.md` for label provenance and the
separate organ-level pathology-grade soft-reference interface.

The GEO patient count follows source metadata. The OV filenames containing
`Pt1-*` or `Pt2-*` are not a two-patient grouping. The eight GEO titles specify
eight different patients. Source-verified mappings and hashes are in
`data/st_cnabench/identities/GEO/catalog.json`; `bioalgo data list` exposes these
20 local inputs along with SPATCH variants and ten published DNA/LOH/mouse reference
cases. Paper reference-table cases are not extra patients or extra raw RNA
observations merely because they have separate catalog entries.

## Runnable panels

- `configs/real_benchmark_public_complete.json`: unified 33-view protocol covering
  all 20 prepared GEO sections, full P6 with matched DNA and all 12 QC100 SPATCH
  views; 15 tasks declared for each view. These are 25 declared section groups,
  not 33 independent biological replicates. Run `benchmark plan` before inference
  to check interfaces, task availability and output payload space. See
  `PUBLIC_BENCHMARK.md` for the staged workflow and evidence boundaries.
- `configs/real_benchmark_spatch_qc100_{32um,16um,native}_all.json`: complete
  four-technology resolution batches derived from that parent. The 32um batch
  completed all eight engineering applications under
  `D:/BioAlgo/benchmark_storage_20260924/spatch-32um-four-platforms/`; the other
  two are prepared only, with all eight remaining views and 120 task declarations
  preserved. Their predeclared candidate timeout is 3600 seconds for larger
  matrix serialization/validation; memory and CPU limits are unchanged.

The four-technology 32um audit is in `runs/audit-spatch-four-platforms-20260924/`:
all 8 applications retained every prepared observation and gene. All 60 task
declarations are accounted for: 8 completed, 28 blocked, 24 unsupported. Thirty-two
independently recomputed correlation/AUC statistics agree within 4.78e-11; interval
mapping differs by at most 4.45e-16. No model calls occurred. The RNA-consensus PCC
values range from -0.0898721015 to 0.0053066895; successful execution does not
establish useful CNA recovery or independent DNA accuracy. CLI exit 1 reflects
the aggregate `partial` status, not a failed candidate process.

- `configs/real_benchmark_geo_complete.json`: all 20 prepared GEO sections,
  each declaring the 14 task identifiers available when that protocol was frozen. Resources can be
  measured; descriptive clone/event tasks require corresponding candidate
  outputs. Missing independent truth remains blocked.
- `configs/real_benchmark_spatch_qc100.json`: complete QC100 Xenium 32um input,
  with RNA-consensus concordance separate from independent DNA evaluation.
- `configs/real_benchmark_p6.json`: legacy bounded demo, not whole-cohort coverage.
- `configs/real_benchmark_p6_full.json`: full local P6 rep1 sparse input, with
  all 15 current task identifiers explicitly accounted for. Same physical section
  as the legacy demo; do not count the two views as independent samples.
- `configs/real_benchmark_p6_full_dna.json`: newer P6 protocol with the acquired
  paired bulk DNA reference for CNA profiles and candidate-provided segments.
- `data/st_cnabench/references/published_mouse_clones/suite.json`: mouse clone
  correlation task, added separately from the existing human protocols.
- Published-output adapters and full task-specific input formats are documented
  in `PUBLISHED_REFERENCE_EVALUATION.md` and `BENCHMARK_TASK_INPUTS.md`.

Every candidate application is frozen and isolated in Docker. These public
panels do not establish unseen validation, and engineering reference outputs do
not count as locally executed published methods or newly generated algorithms.

The GEO panel has been executed in
`runs/benchmark-geo-complete-csr-v2-20260924/`: all 40 applications (20 sections ×
two engineering configurations) completed with full prepared observation/gene
retention. `runs/benchmark-geo-complete-summary-20260924/` verifies all 280 task
entries: 20 resource evaluations completed, 160 lack matched references, and
100 are unsupported for the supplied inputs/outputs. The total remains
`partial`; this is not a DNA-accuracy result. Use `applications.tsv`,
`task_coverage.tsv` and `resources.tsv` in that summary for explicit denominators.

The full P6 rep1 input was prepared from already acquired small files, totaling
18,546,784 bytes locally, with no new download. Its original 3,712-by-38,606
matrix is retained intact; the prepared view includes all 3,712 tissue spots and
19,755 expressed uniquely mapped autosomal genes. Both engineering applications
in `runs/benchmark-p6-full-20260924/` completed without observation/gene loss.
Of 15 declared tasks, one completed, eight lack matched evidence and six are
unsupported. See `P6_FULL_INPUT.md`; this remains the same physical P6 sample
as the earlier capped view and does not increase the patient count.

## P6 access resolution

`data/st_cnabench/P6_facets_small_probe_20260924/receipt.json` records a request
limited to a known 512-byte TAR header and 11,386-byte VCF. It failed with a
15-second connection timeout on 2026-09-24; zero payload bytes were transferred.
There was no whole-archive fallback or repeated retry loop. This is a network
access failure, not controlled-access classification and not acquired truth.

A later Windows .NET request to the **same official URL** returned the exact
HTTP 206 range. All six previously missing small members were then acquired,
including the VCF and paired WES count tables: 7,205,464 transferred range bytes
(7,202,392 payload bytes). Headers, file names/sizes, range offsets and hashes
were validated in WSL. The new `P6_small_complete_20260924/acquisition.json`
receipt accounts for all 14 non-BAM/BAI members of the inspected P6 demo archive,
reusing the eight previously verified files. No whole archive or BAM was fetched.
Earlier failed receipts remain historical evidence, not current P6 availability.
See `P6_DNA_REFERENCE.md` for matching provenance and minor-copy missingness.

The later `runs/benchmark-p6-full-dna-20260924/` scores the same frozen full-P6
predictions, with no inference rerun. Two tasks completed, six remain blocked,
and seven are unsupported for the supplied candidates. DNA PCC is 0.01180550
and -0.03333183 for the two engineering configurations, on 17,659/27,883 native
autosomal bins. Independent overlap/correlation/AUC verification passed in
`runs/audit-p6-full-dna-20260924/`; this does not establish useful CNA recovery.

## Remaining limits on biological coverage

Original FACETS/copy-state truth is not available for several RNA cohorts;
published binned references cannot restore missing integer states or exact
segment boundaries. RNA-only candidate inputs cannot establish allele-aware
CN-LOH capability. The CRC original bead labels are not silently mapped to the
paper's clone/bin IDs. The high-resolution full-tissue extension is not exact
paper ROI reproduction. No cohort supplies independent historical WGD truth.
The auxiliary mouse cohort now has a verified mm10 mapping path, but its
standardized figure values do not recover raw DNA copy ratios or spot assignments.
These gaps remain explicit and prevent a claim of complete biological benchmark
coverage even when all available execution jobs finish.
