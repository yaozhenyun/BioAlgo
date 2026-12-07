# Pooled relative RNA CNA estimator

This is a supplied-reference, chromosome-local relative RNA CNA estimator.
It estimates log2 expression-composition changes consistent with CNA; it does
not identify absolute copy number, copy-neutral LOH or historical WGD.

The implementation began as an actual GLM API-generated candidate. Explicit
engineering repairs removed malformed trailing code, corrected mask handling,
removed pseudo-reference fallback and omitted uncalibrated tumor probabilities.
`lineage.json` records its origin and hashes. `original_design.md` preserves the
model's original description; this README describes the repaired implementation.

## Mechanism

1. Ignore masked counts and calculate observed library depth for each spot.
2. Normalize to the median positive library depth and estimate reference gene
   expression using the supplied reference spots. A bounded outlier-removal
   rule removes references with extreme coherent log-ratio offsets while
   retaining at least two when cleaning is possible.
3. Sort genes within each chromosome by genomic start, use centered windows of
   at most 15 genes, and sum normalized observed and expected reference counts
   over the same available genes. Take the log2 ratio **after** pooling.
4. Add a small data-scaled pseudocount (2% of the median positive pooled
   expected count plus 1e-6), clip numerical extremes to [-8, 8], and restore
   original column order. Return explicit callability alongside the signal.

Masked targets, zero-depth spots and genes without positive reference
expression are uncallable. If no nonzero supplied reference spot is available,
the estimator abstains; it does not silently label tumor spots as normal.

## Run in the existing WSL environment

From `/mnt/d/BioAlgo/cna_wgd_agent`:

```bash
conda run --no-capture-output -n cna_wgd_agent -- python scripts/apply_relative_candidate.py \
  --candidate algorithms/pooled_relative_cna_v4_1/candidate.py \
  --observations data/P6_vis_rep1/prepared/manifest.json \
  --output runs/my-pooled-cna-application
```

Use a new output directory. The wrapper exports approved counts/genomic
metadata only, executes the candidate in the registered Docker image with no
network or model credentials, and validates the resulting prediction bundle.
No API request is required to apply the saved algorithm.

The standalone candidate interface is `candidate.py --input INPUT.npz --output
OUTPUT.npz`. It requires NumPy and the Python standard library. The NPZ input
contains counts[spots,genes], count_mask of the same shape, reference_mask[spots],
chromosomes[genes], starts[genes] and ends[genes]. The project exporter supplies
the associated opaque IDs. Output contains `relative_cna` and `callable_mask`
with the input matrix shape; values are finite wherever callable.

## Evidence and limitations

The 14-world development comparison used two seeds and seven scenarios at 96
spots by 600 genes. Mean RMSE was 0.252492 versus 0.414688 for the unchanged RNA
reference, with mean coverage 0.995 and no execution failures. Mean gain/loss
F1 across all scenarios was 0.404773/0.392361 versus 0.311044/0.277334. These are
development results, not independent validation. The candidate was frozen
before the separately preregistered 70-world evaluation.

The independent evaluation subsequently passed every preregistered engineering
gate: 70 worlds from 10 new seeds, zero execution failures, mean coverage
99.6643% (minimum world 96.3333%), mean RMSE 0.254062 versus 0.419107.
On the 50 CNA-containing worlds, gain F1 was 0.608011 versus 0.460882 and loss
F1 was 0.542908 versus 0.386996. The paired seed-block bootstrap 95% interval
for the RMSE difference was [-0.166683, -0.163288]. Scenarios sharing a seed
are paired, not independent samples. See
`runs/pooled-v4-1-assessment-20260922/assessment.json` for all checks and
scenario-specific results, and `runs/pooled-v4-1-freeze-20260922` for the
unchanged code and preregistration hashes.

Zero-depth abstention, gene-permutation equivariance, masked-count invariance,
masked-entry abstention and all-zero input abstention passed real Docker tests.
The prepared public P6 dataset (2000 spots, 6000 genes) executed with 91.5%
callable entries and finite values. No patient counts were sent to a model.
P6 reference labels are calibration-only; this application establishes no
independent genomic accuracy or WGD accuracy.

Window pooling blurs focal events and boundaries. Its resolution depends on
gene density. Broad transcriptional shifts can mimic CNA, and contaminated
references remain a risk. Synthetic performance from one generator family is
not evidence of biological validity or superiority over published methods.
