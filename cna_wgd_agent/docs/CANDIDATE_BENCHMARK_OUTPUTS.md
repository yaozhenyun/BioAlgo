# Optional candidate outputs for staged real benchmarks

The dense NPZ and portable CSR candidates may additionally write
`benchmark_outputs.json` into their job output directory. This is optional:
absence means **unsupported**, not failure or success. A malformed declared
output fails its affected tasks without hiding another valid output family.

The host reads this file only after Docker execution has ended. It never copies
evaluation truth into the candidate directory. The new `benchmark_outputs.py`
exporter attaches dataset/patient/build, input hashes, candidate origin and code
hash, and calibration IDs from the trusted host observation. Candidate-provided
sample identity, calibration exclusions, truth or allele-evidence declarations
are rejected. The existing live developer receives this optional contract when
a real protocol is configured; it is not required to invent additional outputs.

## Declaration and tables

All paths below are relative to the job output directory. TSV files must remain
inside it, be at most 64 MiB each, and match the supplied SHA256. A declaration
may contain any subset of these four output kinds:

```json
{
  "schema_version": "1.0",
  "outputs": {
    "tumor_labels": {
      "file": "tumor.tsv",
      "sha256": "SHA256_OF_TSV",
      "label_definition": "Describe the algorithm's frozen classification rule"
    },
    "clone_labels": {
      "file": "clones.tsv",
      "sha256": "SHA256_OF_TSV",
      "label_definition": "Describe how clone IDs are assigned and shared across sections"
    },
    "segments": {
      "file": "events.tsv",
      "sha256": "SHA256_OF_TSV",
      "analysis_unit": "sample",
      "event_definition": "Describe the actual algorithmic CNA event-calling rule"
    },
    "clone_profiles": {
      "file": "clone_profiles.tsv",
      "sha256": "SHA256_OF_TSV",
      "clone_definition": "Describe the inferred clones",
      "binning_provenance": "Describe genomic binning and score aggregation",
      "signal_units": "log2_relative_expression"
    }
  }
}
```

| Kind | Exact TSV columns | Available tasks |
| --- | --- | --- |
| tumor_labels | Barcodes, Label | tumor_normal |
| clone_labels | Barcodes, Label | subclone_detection_in_slice; subclone_detection_organ |
| segments | Unit, Chromosome, Start, End | segmentation_accuracy; cna_resolution |
| clone_profiles | BinID, Clone_ID, Chromosome, Start, End, CN_Score | subclone_genomic_profile; clonal_evolution |

Labels must use actual input spot IDs, with no duplicate IDs. Tumor labels are
0/1. Omitted rows and explicit uncalled labels (-1, unknown, Unassigned, empty)
remain outside the called numerator, not outside the eligible denominator.
In-slice export selects the configured section. Organ export uses all sections
and requires at least two input sections; a single slice is not an organ panel.
Supplied calibration IDs are always excluded from independent label assessment.

For segments, `analysis_unit` is sample, section or spot. Use `__sample__` for a
sample-level Unit, actual input section_ids for section-level Unit, or actual
spot_ids for spot-level Unit. The host selects the requested section where
applicable and maps sample/section Units to its dataset ID. Intervals are
0-based half-open, finite integer coordinates, and nonoverlapping within each
unit/chromosome. The table contains **called CNA events**, not every gene or
smoothing window. An empty table with the correct header means zero called
events; no event is added. Spot segments can supply descriptive resolution,
but cannot be scored against sample-level bulk DNA as spot-specific accuracy.

Clone profiles require complete clone-by-bin coverage and nonoverlapping bins.
Missing entries are rejected rather than filled as neutral. RNA-only candidates
must declare log2 relative expression, not absolute copy ratios. The pinned
clone-profile and evolution adapters currently require GRCh38. Inferred trees
remain exploratory; there is no validated tree-history or WGD accuracy claim.

## Protocol routing and partial evidence

For a task with available matched evidence, its dataset protocol entry names
`task`, `truth` and allowed `parameters`. Label truth also freezes its coordinate
file hash. For descriptive resolution or exploratory evolution, no truth path
is supplied. The harness routes valid optional exports to the corresponding
existing task adapters and keeps every planned method in `method_coverage`.
Per-method export states are also attached to the suite task result. A valid
subset may be scored, but omitted/invalid methods make that task partial.

Labels on registered coordinates without independent labels are reported as
`n_predictions_without_truth`; they are not scored as wrong and do not increase
the truth denominator. IDs outside the declared coordinate universe are still
rejected. Missing predictions at eligible, truth-labeled spots remain uncalled.

The P6 and SPATCH example protocols now attempt descriptive resolution and
exploratory evolution if the candidate emits appropriate outputs. Tasks still
missing independent matched truth remain explicitly blocked. Neither a new
exporter nor published RNA annotations can create independent DNA/pathology
truth. CN-LOH remains unavailable for these RNA-count-only inputs: allowing a
candidate to write an `allele_evidence` string would not supply allele evidence.

This addition does not make the existing streaming references output labels,
events or clone profiles, nor does it establish biological accuracy of such
outputs. Synthetic validation fixtures and the opt-in Docker transport test are
engineering checks only. Direct task CLI entry points continue to accept
independently prepared, provenance-checked prediction manifests.

## Verification record (2026-09-24)

Fifty interface, label, suite, real-execution and live-orchestration checks passed
in the main batch. A further 26 execution/provider checks passed with the actual
Docker transport test enabled. These are 76 distinct tests across the batches;
the Docker test was skipped, not counted as passed, in the first batch.
The transport test exercises all four TSV families with synthetic fixtures,
including host UID/GID, read-only root, no network and dropped capabilities.

Actual preflight of the updated example protocols verified the existing P6
2,000 × 6,000 and Xenium QC100 49,822 × 4,774 observations. The receipt is
`runs/benchmark-output-exporters-preflight-20260924/receipt.json`.
This verifies input/protocol compatibility, not new biological scores.
No model API calls or new data downloads were made for this addition.
