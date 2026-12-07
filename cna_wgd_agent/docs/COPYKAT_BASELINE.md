# CopyKAT baseline selection and source lock

User selected the official CopyKAT R implementation on 2026-09-25.

- Source: https://github.com/navinlabcode/copykat.git
- Package version: 1.2.5, checked from DESCRIPTION.
- Commit: `01924c0999bb660064da8d3e1561615ac6efb76f`.
- Checkout: `external/copykat`, detached at the recorded commit, upstream files unchanged.
- File hashes: `external/copykat-source-lock.json`.

## Current status

Source acquisition and Docker runtime preparation are complete. The official
302-cell example completed successfully in 2.39 minutes, producing 12,167 CNA
rows with finite values for all 302 cells. Full P6 input/output adaptation,
official execution and native-score comparison completed in `runs/copykat-p6-20260925-a3`.
Synthetic compatibility and autonomous baseline replacement remain unresolved. Existing
autonomous configurations still use pooled-v4-1; this document does not assert
that the baseline has already been replaced or that the a7 candidate beats CopyKAT.

Runtime: `bioalgo-copykat:1.2.5`, R 4.5.0, CopyKAT 1.2.5. Immutable image ID:
`sha256:0003b986883391da657fcfebc5f6163cf7261226b626f01c6cfc15125f60a85f`.
Build recipe: `container/Dockerfile.copykat`, build context `external/`.
Build logs, installed package versions, image inspection and example outputs:
`runs/copykat-environment-20260925/`. The successful example is `official-example-02/`;
the first attempt stopped at an overly strict matrix-type assertion before inference.
The WSL system R installation and the original candidate Docker image are unchanged.

Re-run the environment verification using a new output directory:

```bash
bash scripts/verify_copykat_environment.sh runs/NEW-COPYKAT-ENV-CHECK
```

The launcher uses no network, a read-only root filesystem, the ordinary user's
UID, two CPUs, 6 GiB memory and a one-hour execution deadline. This is an
environment check, not a P6 scientific benchmark or a new baseline score.

## Required integration contract

Use the same RNA counts and supplied reference spots as the candidate; P6 DNA
stays evaluator-only. CopyKAT accepts a genes-by-cells count matrix and the
`norm.cell.names` reference argument. Use authentic source gene identifiers,
not the opaque IDs exported to generated candidates. Preserve a reversible
gene/spot mapping and report all upstream filtering and resulting coverage.

Run the unchanged official R implementation in a version-pinned Docker runtime.
Prepare R dependencies from this version's DESCRIPTION (including transport,
which is absent from the older bundled ST-CNABench Dockerfile). Do not assume
that the old CopyKAT 1.1.0 image matches this source version.

Before changing any active baseline configuration:
1. Verify the packaged example and input/output adapter without patient DNA.
2. Execute full P6 with the same reference information; record resource needs.
3. Verify the genome coordinate convention and numerical units of the selected
   CNA output before converting it for the existing evaluator. Do not interpret
   upstream `genome="hg20"` as a verified assembly name without inspecting its data.
4. Freeze parameters, output choice and common scoring domain before inspecting
   DNA scores. Do not fill filtered genes/spots with zero to manufacture coverage.
5. Address the synthetic simulator's artificial genes/coordinates explicitly.
   Its current 600-gene six-chromosome inputs are not a valid drop-in human
   annotation panel for CopyKAT. Do not disguise them by arbitrary gene renaming.
6. Use a new versioned protocol and run ID, preserving all prior evaluations.

The current project-generated simulator and old baseline historical conclusions
remain unchanged. Selecting this source does not establish reference-free,
absolute-copy-number or historical-WGD accuracy of the generated algorithm.

## Full P6 adapter and comparison

`scripts/prepare_copykat_p6.py` exports the complete 3,712-spot by 19,755-gene
count matrix, verifies an exact MatrixMarket round trip, restores real Ensembl
IDs through the source index, and exports all 1,234 supplied reference spots.
It freezes the input hashes, source commit, image, defaults and selected output
before inference. DNA files are not mounted in the inference container.

`scripts/launch_copykat_p6.sh` runs unchanged CopyKAT with two CPUs, 6 GiB RAM,
8 GiB RAM-plus-swap, conservative R heap growth (`R_GC_MEM_GROW=0`) and a
two-hour deadline. The wrapper does not retain a global dense input matrix
throughout inference. It stays attached to Docker to keep the WSL invocation
alive. Attempt `copykat-p6-20260925-a1` exited 255 without an R exception or Docker
OOM flag, coincident with WSL shutdown/remount evidence; its logs are preserved.
`copykat-p6-20260925-a2` reached final classification but was OOM-killed at its
6 GiB cgroup limit (exit 137, kernel and Docker evidence saved). It used one CPU
and disabled swap. `copykat-p6-20260925-a3` uses the runtime adjustments above;
all exported data hashes match a2, and no DNA scores were inspected before the
runtime change. Its terminal status and scoring output determine completion.

The preselected output is the official `raw_results_gene_by_cell.txt`, which
upstream recommends for downstream analysis with supplied references. Values
are centered, smoothed and segmented log Freeman-Tukey expression signals;
they are **not log2 relative expression**. Thus the adapter uses a separate
native-score comparison and does not invent a log2 prediction manifest.

`scripts/score_copykat_p6.py` verifies input and historical prediction hashes,
then reaggregates saved a7 and pooled predictions on exactly the CopyKAT-retained
non-reference spots and genes. It uses the pinned ST-CNABench mapping and metrics
on shared 100 kb bins and reports PCC, gain AUC, loss AUC and coverage. Filtered
spots/genes are missing, not zero. At least half of the original 2,478 eligible
spots must remain for this comparison to proceed. Threshold-swept upstream
secondary metrics are exploratory; they are not frozen-threshold acceptance
criteria. No RMSE, fixed-amplitude F1, speed ranking or WGD claim is made.

Commands (run in WSL, use a fresh run directory and container name):

```bash
/home/researcher/miniconda3/bin/conda run --no-capture-output -n cna_wgd_agent -- python scripts/prepare_copykat_p6.py --output runs/NEW-COPYKAT-P6
/home/researcher/miniconda3/bin/conda run --no-capture-output -n cna_wgd_agent -- python scripts/freeze_copykat_scoring.py runs/NEW-COPYKAT-P6
bash scripts/launch_copykat_p6.sh runs/NEW-COPYKAT-P6 NEW-COPYKAT-P6
/home/researcher/miniconda3/bin/conda run --no-capture-output -n cna_wgd_agent -- python scripts/score_copykat_p6.py --run runs/NEW-COPYKAT-P6
```

Six focused adapter tests check matched population aggregation, swapped gene
or spot axes, duplicate/unknown spots, uncalled/nonfinite predictions and
exclusion of unselected genes from callability checks. All six passed.

## Completed P6 result

The a3 official run finished normally (exit 0, OOMKilled false), with about
30 minutes in the R algorithm. Comparison outputs are in
`runs/copykat-p6-20260925-a3/comparison-02/`; the readable report is
`runs/copykat-p6-20260925-a3/REPORT.md`.

| Method | PCC | Gain AUC | Loss AUC |
| --- | ---: | ---: | ---: |
| CopyKAT | 0.130675 | 0.696266 | 0.709264 |
| Bioalgo-a7 | 0.116454 | 0.597609 | 0.665781 |
| Pooled-v4-1 | 0.091731 | 0.580238 | 0.632580 |

CopyKAT is better on all three primary metrics **on this matched domain**.
The current a7 candidate therefore does not beat the selected CopyKAT baseline.
The shared domain is 2,169/2,478 eligible spots, 4,560/19,755 input genes and
5,338 100 kb bins. These bins cover 30.2% of the 17,659 bins covered by the
original input genes that overlap DNA truth. This denominator is not the
historical a7 scoring domain; old full-domain scores are not directly comparable.
All selected spot-gene pairs are callable for all three methods.

The first scoring attempt stopped before DNA loading because it checked
callability on excluded genes. The fix and new script hash were recorded in
`scoring-plan-v2.json` before any DNA scores were produced; selected genes,
spots, output choice and metrics stayed unchanged. Failed outputs are preserved.

This is a single previously used public patient, not independent generalization
or WGD validation. Active autonomous configurations still use pooled-v4-1;
historical qualifications are preserved, not relabeled as CopyKAT qualification.
