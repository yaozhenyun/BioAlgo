# P6 matched bulk DNA reference

The official P6 demo archive's small processed members are now complete locally:
`data/st_cnabench/P6_small_complete_20260924/acquisition.json` records 14 files.
Eight were reused from the original verified acquisition. Six newly downloaded
members include the FACETS VCF, tumor/normal 100 kb WES count tables, spatial
enrichment table and two tissue/fiducial images. New transfer was 7,205,464 bytes,
including six 512-byte TAR headers; raw BAM/BAI were excluded. The multi-GB TAR
was not downloaded as a whole.

The earlier WSL connection timeouts did not establish that the files were private.
Windows .NET HttpClient, using system network defaults, returned the requested
HTTP 206 ranges from the same official URL. Every request had a 20-second timeout,
no retry/full-archive fallback, exact Content-Range checks and a bounded read.
WSL then validated each TAR checksum/header, regular-file type, expected member
name/size, received byte count and recorded SHA256. This is per-member validation,
not a whole-archive checksum claim. Scripts are
`scripts/fetch_p6_facets_windows.ps1` and `scripts/prepare_p6_small_truth.py`.

The VCF is 11,386 bytes and its SHA256 is
`50fecc0aef1b4e2535ccac17596de6f09a98fbd4c46e25b69616e43259b2397a`.
It declares hg38. The pinned upstream `configs/examples/cscc_demo/data.yaml`
explicitly pairs this VCF with P6 Visium rep1, and its hash was checked. The
full prepared input is linked to the acquired RNA count matrix hash; the legacy
view was also verified as an exact barcode/gene/count/calibration subset of
the full input. Matching is not established merely by renaming dataset IDs.

`data/st_cnabench/truth/P6_facets/catalog.json` contains manifests for the full
and historical capped views of this **one** section. These are not two patients.
The DNA reference has 36 total-copy segments: 27 with TCN 2, two with TCN 1,
five with TCN 3, one with TCN 4 and one with TCN 0. Two segments have unknown
minor-copy states. The original VCF is preserved; missing minor values are not
filled or converted into confirmed normal alleles.

Total-copy CNA and segmentation can use all 36 known total-copy states. Their
validation requires TCN; the CNA report discards the native loader's ancillary
LOH column so default-filled minor-copy assumptions do not become reported truth.
The CN-LOH path still requires complete total/minor states and rejects this
unfiltered VCF. An RNA-only candidate also lacks the allele evidence needed for
that task. The native total-copy conversion and 0.1 floor for homozygous deletion
remain unchanged; native CNA POS handling and explicit half-open segmentation
handling remain separately documented.

The new runnable protocol is `configs/real_benchmark_p6_full_dna.json`.
It enables matched bulk CNA profile scoring and segmentation when a candidate
actually emits called segments. Other unavailable/inapplicable tasks remain
explicit. This reference does not supply independent spot tumor labels, clone
assignments, same-cell DNA measurements or historical WGD truth. FACETS copy
states are bulk DNA-derived estimates, not error-free absolute truth.

`scripts/evaluate_p6_full_dna.py --output NEW_DIRECTORY` reuses the existing
full-P6 engineering predictions after checking original inputs, code/application
hashes and binary artifacts. It re-exports profiles and requires their bytes to
match the original sample profiles before evaluating newly acquired DNA. It
does not rerun inference, request a model response, revise algorithms or rewrite
historical reports. The full `benchmark run-candidates` command supports future
algorithms through the new protocol, including task-specific optional outputs.

## Recorded evaluation and independent audit

The completed replay is `runs/benchmark-p6-full-dna-20260924/`. Both original
engineering profiles matched byte-for-byte, with zero inference reruns and zero
model requests. Of 15 declared tasks, two completed (CNA profile and recorded
resources), six lack matched evidence and seven are unsupported for the current
inputs/outputs. Segmentation truth is now available, but these two candidates
do not emit called segments. Overall status remains `partial`.

| Engineering configuration | DNA PCC | Gain AUC | Loss AUC | Oracle maximum macro F1 |
|---|---:|---:|---:|---:|
| RNAWindow1 | 0.01180550 | 0.50116762 | 0.49454597 | 0.35034956 |
| RNAWindow9 | -0.03333183 | 0.47617625 | 0.47361211 | 0.32696262 |

The comparison includes 17,659 common 100 kb intervals out of 27,883 DNA-covered
reference intervals (63.3325%). The pinned native hg38 scoring grid includes
chromosomes 1–22 only. The acquired VCF also covers 1,529 X-chromosome bins;
these are preserved in the source but outside this native scoring domain.
Near-zero correlations do not establish useful CNA recovery. These configurations
are engineering baselines, not newly generated algorithms or rerun published
callers. Maximum F1 uses truth-selected thresholds and is not a deployable score.

`scripts/audit_p6_dna_mapping.py` independently computed direct interval overlaps,
Pearson/Spearman correlation and rank-based AUC. It uses only the pinned chromosome
sizes as shared metadata, not native mapping/metric routines. All eight statistics
matched the saved report within 2.32e-11; maximum mapping error was 4.45e-16.
The first audit counted X in its denominator; restricting it to the documented
native reference domain resolved that discrepancy without changing evaluator,
predictions or saved results. Evidence: `runs/audit-p6-full-dna-20260924/`.
This audit does not independently reproduce the F1 sweep or focal subset metrics.
