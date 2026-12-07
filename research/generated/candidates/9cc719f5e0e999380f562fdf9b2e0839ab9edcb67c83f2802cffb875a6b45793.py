#!/usr/bin/env python3
"""Equal-weight pooled relative CNA estimator with arm-cleaned references
(engineering candidate, rev 14 / round-029 repair of round-027 rev 13).

REPAIR (entry-path correctness only, parent controller-ID round-001 /
code_sha256 6de51a6067560269e24e3590975039df89de216db83d5953251d8256f34dfce0,
which failed EVERY input case with exit 1 in ~0.53 s at ~13 MiB max RSS --
a compile-time failure signature, before numpy's import footprint): a
duplicated fragment of main()'s tail was appended AFTER the legitimate
`if __name__ == "__main__": sys.exit(main())` block, at module level and
beginning with a mis-indented comment line. Python raises
IndentationError while compiling the file, so no case -- original,
zero-depth, permuted, tied-starts, tied-intervals, masked-zero,
masked-large, all-zero, no-reference, single-reference -- could ever
reach main(). The orphan fragment is deleted verbatim; NO estimator
statistic, threshold, constant (including the round-001 ramp constants
DEPTH_STEEP_GAMMA / DEPTH_STEEP_CAP_MAX), gate, mask semantics, coverage
rule, abstention path or diagnostic changed. After this deletion the
file compiles and the already-implemented regimes execute: no-reference
-> explicit abstention; single-reference -> valid inference with default
noise scale; all-zero / zero-depth rows -> abstention with uncallable
entries; malformed masks -> valid all-False abstention npz + exit 2.


REPAIR (round-029, parent round-028 review of round-027 rev 13 /
code_sha256 0f81dff4f478b85e1b4cdd754a36eb5f63de738ad676a301e2103832e16e4d2b;
input-validation and diagnostics only, NO estimator statistic, threshold,
constant, gate, mask semantics or coverage rule changed):
  1. (round-028 blocker B1) `counts` is now validated for finiteness and
     non-negativity immediately after the 2-D check in
     estimate_relative_cna(), BEFORE any statistic is computed. A NaN/inf
     or negative count previously propagated into norm/num and was then
     silently imputed to 0.0 by `rel = np.where(np.isfinite(rel), rel,
     0.0)` while remaining callable -- a fabricated finite log2 estimate
     from a non-numeric datum, exactly the failure mode the round-027 mask
     hardening rejects. Such input now raises ValueError and routes
     through the existing _abstain_and_fail path (valid all-False
     callable_mask npz, shapes equal to counts.shape, exit 2, stderr
     diagnostic). Contract-valid inputs produce bit-identical
     relative_cna/callable_mask to rev 13.
  2. (round-028 recommendation R4) main()'s final output invariants are
     explicit if-checks (asserts vanish under `python -O`) routing to the
     same abstention path.
  3. (round-028 recommendation R1) _chrom_groups() now emits a stderr
     diagnostic when the chromosomes array is wrongly sized and falls
     back to a single all-gene ordering group (previously silent).
  4. (round-028 recommendation R2) design.md section 5's coverage claim
     is restated precisely: >= 95% of entries that are assayed, in
     positive-depth rows, with usable reference support.

REPAIR (round-027, parent round-026 rev 12 / code_sha256
0f81dff4f478b85e1b4cdd754a36eb5f63de738ad676a301e2103832e16e4d2b;
NO estimator statistic, threshold, constant or coverage rule changed):
  1. (round-026 blocker B1) The round-024/025/026 headers claimed a
     regression fixture (test_loo_fixture.py) that never shipped. That
     false provenance claim is RETRACTED: no regression fixture ships in
     this artifact set. The >= 2-reference LOO path, tied-coordinate
     ordering, gene-permutation equivariance and malformed-gene_id
     behavior are design-verified by code inspection of the canonical
     ordering machinery (_chrom_groups / _id_rank) only; they are NOT
     verified by any shipped executable test. See design.md (which makes
     the same statement).
  2. (round-026 blocker B2) The count_mask shape-mismatch branch in
     main() previously returned exit 2 with NO output file, contradicting
     the documented rejection behavior. Every rejection branch that
     already knows counts.shape (count_mask unreadable or mis-shaped,
     estimate_relative_cna failure) now writes the valid all-False
     abstention npz (relative_cna float32, callable_mask bool, shapes
     equal to counts) before returning 2. Only the branches that cannot
     determine a shape at all (missing required keys, counts itself
     unreadable under allow_pickle=False, counts not 2-D) exit nonzero
     without an output file, as documented in design.md.
  3. (round-026 recommendation R2, same defect class as B2) ALL npz key
     accesses -- chromosomes, starts, ends, gene_ids and reference_mask
     -- now happen inside the protected path, so an object-dtype entry
     (np.load(..., allow_pickle=False) raises on access) yields the
     abstention npz plus a stderr diagnostic instead of an uncaught
     traceback with no output.
  4. (round-026 recommendation R4, input validation only) Float-dtype
     reference_mask / count_mask arrays containing non-finite values or
     values other than exact 0.0/1.0 are now rejected: astype(bool)
     maps NaN to True, which would fabricate reference or observed
     labels from malformed input. Boolean and exact-0/1 float/integer
     masks behave exactly as before; no estimator numerics changed.

REPAIR (round-026, parent round-025 / code review blocker B1 + R2 + R4;
NO statistical machinery, threshold, constant or coverage rule changed):
  1. (B1) _chrom_groups() now detects per-chromosome coordinate ties
     (duplicate (start, end) pairs, including fully tied intervals)
     BEFORE the coordinate-only ordering fallback can engage. When ties
     exist and no usable gene_id tie-break is available, or the gene_id
     ranks collide inside a tied-coordinate group (duplicate ids), a
     ValueError is raised: the canonical order would be input-order
     dependent, so the run fails fast instead of silently emitting
     permutation-dependent predictions. Tie-free inputs may still use the
     exact coordinate-only order (with a stderr diagnostic).
  2. (B1) _id_rank() is dtype-agnostic: object arrays (heterogeneous ids)
     are converted to strings before np.unique; absent / wrongly sized /
     unorderable ids still return None, but the tie detection in (1) now
     governs the outcome instead of a silent fallback.
  3. (R2) main() writes a valid all-False abstention npz (shapes equal to
     counts) plus a stderr diagnostic and a nonzero exit code whenever
     estimate_relative_cna() rejects the input (previously: exit 2 with no
     output file at all). The except clause also catches TypeError from
     exotic dtype coercions (e.g. string-array -> bool).
  4. (R4) [RETRACTED in round-027] This item claimed that a regression
     fixture "now actually ships as test_loo_fixture.py" exercising the
     >= 2-reference LOO path, tied start/end coordinate groups and
     gene-permutation equivariance. No such fixture ever shipped
     (round-024 R4 -> round-025 -> round-026 blocker B1). No fixture
     ships with this candidate either; those properties are unverified
     by shipped tests. See the round-027 repair block above.

CHANGE (round-025 refine, parent round-024 / code_sha256 f2d044bb...,
experiment H1 from the round-024 aggregate analysis):
I. LOO-calibrated null shrinkage toward copy-neutral. Every CALLABLE
   entry's final log2 estimate is shrunk toward 0 with the one-parameter
   weight
       w = NSHRINK_TAU^2 / (NSHRINK_TAU^2 + s^2),
       s^2 = band_g^2 * clip(D_REF / d_eff, 1, NSHRINK_RATIO_CAP),
   where band_g is the round-023 LOO null-quantile band (per gene,
   [LOO_BAND_MIN, LOO_BAND_MAX]-clipped; DEFAULT_BAND when the LOO is
   disabled), d_eff = windowed pooled expected count + pseudocount (the
   entry's effective depth) and D_REF is the median windowed depth over
   the cleaned reference rows (the depth at which the band was measured).
   The single parameter NSHRINK_TAU reuses the pre-existing SMOOTH_TAU
   scale 0.12 (a signal-prior scale, not an evaluation threshold); no new
   evaluation-facing constant is introduced. Strength increases in the
   LOO-estimated null scale and decreases in effective depth exactly as
   the round-025 hypothesis requires: low-depth entries (d_eff << D_REF)
   shrink hard, high-depth entries keep amplitude, and the shrinkage is
   applied identically to gains and losses (sign-symmetric). Both signal
   and noise at an entry are scaled by the same w, so Pearson structure
   is approximately preserved while null-world amplitude (RMSE, altered
   fraction) is suppressed. Applied AFTER all existing stages, chunked in
   ROW_CHUNK row blocks (no extra full float64 (S,G) temporaries).
II. Effective-depth / reference-support information gate. Entries whose
   windowed effective depth falls below GATE_FLOOR_FRAC times the
   per-gene GATE_DEPTH_Q quantile of the cleaned-reference windowed
   depth (genes with no positive reference depth are never gated) are
   set UNCALLABLE, mirroring the already-passing explicit-abstention
   semantics. A hard cap GATE_MAX_FRAC bounds the gated fraction of
   otherwise-callable entries (most extreme by effective depth, ties
   broken by canonical gene order) so full coverage stays >= 0.95 by
   construction. Rationale: the round-024 negative-control breaches were
   concentrated at low effective information; those entries are now
   rejected rather than called near the noise floor.
III. (R2, non-behavioral) The silent reference_mask size coercion
   (zeros fallback) is now a hard ValueError; reference_mask is a
   contract-fixed per-spot calibration input and a size mismatch is a
   malformed input, never a zero-reference world. Zero/one-reference
   regimes are still expressed by correctly-sized all-False / single-
   True masks and keep their previous behavior (explicit abstention /
   valid inference with default noise scale).

All other mechanics (canonical ordering, VST statistic, LOO null
calibration, depth shrinkage, gene-covariate adjustment, smoothing,
soft thresholds, coverage rules, abstention regimes, IO schema) are
UNCHANGED from round-024. No integer copy-state, absolute copy number or
historical-WGD claim is made or used.

--- prior revision notes (round-024 repair of round-023) -----------------

REPAIR (round-024, parent round-023 / code review blocker B1):
  1. The stale `del row` statement in _loo_null_calibration -- cleanup
     code for a fold variable renamed to `r` during the round-023 edit --
     raised NameError on EVERY run with >= 2 cleaned positive-depth
     references (the primary regime for both the real 3712 x 19755 and
     synthetic 400 x 17275 inputs), because main() catches ValueError
     only. The statement is deleted; the round-023 LOO calibration
     (offset subtraction, band, lam_null, protect exemption, sig floor,
     nanquantile, bool->float protect indexing in _smooth_profile) now
     executes. No calibration constant or formula changed.
  2. (R3) The never-read `arm_of` (G,) array in _loo_null_calibration is
     removed; per-gene band assignment already uses direct arm-index
     scatter.
  3. (R1) Peak-memory derisking on the real input, numerically identical
     (bit-exact element-wise arithmetic, only temporaries bounded):
     the fallback-VST statistic is computed in ROW_CHUNK row blocks
     instead of a full (S, G) rel_fb plus its VST temporaries; the
     cleaned-reference LOO snapshot holds ONE (nref, G) copy (fancy
     indexing already copies) instead of two; the float64 counts copy is
     released as soon as `obs` exists.
  4. (R6) [Claim RETRACTED in round-027; no fixture ever shipped] This
     item claimed a regression fixture "ships as test_loo_fixture.py"
     exercising the previously crashing >= 2 reference LOO path, tied
     start/end coordinate groups and gene-permutation equivariance. No
     such file existed in the artifact set (round-024 R4 -> round-025 ->
     round-026 blocker B1). No fixture ships with this candidate; those
     properties remain unverified by shipped tests.

All estimation mechanics, policy constants, the frozen 0.25 threshold,
IO schema, abstention regimes and coverage rules are UNCHANGED from
round-023.

CHANGE (round-023 refine, parent round-022 / code_sha256
baa23ea437ed0cd87fe32e83c2228856c2d07ce7b0d10ff899da276dd857e9ce):
H. The in-sample cleaned-reference residual structure used for
   re-centering and dispersion floors is replaced by OUT-OF-SAMPLE
   leave-one-reference-out (LOO) residuals. For each (capped,
   MAX_LOO_FOLDS=400) cleaned reference row, the reference expectation is
   rebuilt excluding that row (exact LOO of the nanmean profile via the
   sum-minus-row identity), the same windowed VST statistic and per-spot
   median centering are applied, and the fold residual profile is stored.
   From these folds:
     (a) the per-gene LOO residual median, blended 50/50 with its
         chromosome-arm median, is subtracted from every row
         (out-of-sample re-centering; the row's own noise can no longer
         bias the offset toward zero, addressing the systematic negative
         bias in the reference denominator that suppressed gain scores);
     (b) the per-gene NULL_Q=0.95 quantile of |residual|, aggregated to a
         per-arm median and clipped to [LOO_BAND_MIN, LOO_BAND_MAX] =
         [0.03, 0.12], forms a data-derived null band; the per-arm lam
         floor is LOO_LAM_FRAC*band capped at LOO_LAM_CAP=0.08, applied
         only INSIDE the band, and entries OUTSIDE the band are exempt
         from the run-mean smoothing shrinkage (band protection). The
         band and exemption are symmetric in sign: no gain/loss
         asymmetry is introduced, and the effective noise floor is
         derived from the reference null distribution itself rather
         than any metric-directed fixed band.
   The LOO scale also enters the smoothing noise as a floor
   (LOO_SIG_BLEND=0.5 on sig_ref). Runtime is bounded: <= 400 folds, each
   O(G) windowed cumsums, and NO per-fold refit of the PC basis (the
   round-019 LOO timeout cause). All fold statistics are per-column
   (medians/quantiles across folds are order-independent) and computed in
   the canonical (chrom, start, end, gene_id-rank) column order, so
   gene-permutation equivariance -- including tied coordinates -- and
   masked-count invariance remain bit-exact. Estimates inside
   pooling/smoothing windows DO depend on neighboring observed entries;
   that dependence is the estimation mechanism, not an invariance claim.
   All policy constants, the frozen 0.25 threshold, IO schema,
   abstention regimes and coverage rules are unchanged.

CHANGE (round-016 refine, parent round-015 / code_sha256
b228d404a98db1cc1e01a931a26fb95948b53410d697fb768418086852017053):
F. The raw log2((windowed counts + p)/(windowed mu + p)) entry statistic
   is replaced by a depth-adaptive variance-stabilized (VST) version.
   The inspected CopyKAT variance-stabilizing transform
   log(sqrt(x)+sqrt(x+1)) (copykat.R#L80-L162, excerpt revision
   01924c0999bb660064da8d3e1561615ac6efb76f, source_sha256
   f55d24258ad7d6fc1ee576ea1d1e316e48d73e7c7fcd4cbf0410964ff93f18fa)
   is applied to BOTH the windowed tumor numerator (counts + p) and the
   windowed reference-derived expectation (mu + p) before the ratio:

       rel = VST_SCALE * ( vst(num+p) - vst(den+p) ) / ln(2),
       vst(x) = log(sqrt(x) + sqrt(x+1)),  VST_SCALE = 2.

   Because vst(x) ~ log(2) + ln(x)/2 at large x, VST_SCALE=2 recovers the
   log2-ratio scale (log2_relative_expression semantics preserved:
   single-copy gain still maps near +0.58, heterozygous loss near -1) while
   the delta-method variance of the statistic becomes
   Var[num] / (ln2^2 * (den+p) * (den+p+1)) instead of
   Var[num] / (ln2^2 * (den+p)^2): the variance reduction factor
   (den+p)/(den+p+1) is ~1 at high depth and ~p/(p+1) (severe) for
   near-zero expected window counts. This is exactly the depth-adaptive
   stabilization targeted at the measured deficits: heavy-tailed
   empirical_resample nulls (altered fractions 0.1413-0.1667 vs <=0.1,
   transcriptional rmse 0.2204 vs <=0.2) and the low_depth scenario where
   the candidate trails CopyKAT on every metric. The plug-in noise scale
   sig_pois is updated consistently to the VST delta-method form
   (f'(x) = 1/(2*sqrt(x*(x+1)))), so the smoothing weight, the soft
   threshold lambda and the new depth shrinkage all inherit the
   stabilized, depth-adaptive variance. The single-gene full-domain
   fallback statistic log2((norm+p)/(mu_eff+p+p)) receives the identical
   VST treatment for scale consistency between the two paths.
G. A depth-dependent shrinkage stage is inserted AFTER the per-spot
   unbounded centering and BEFORE the round-015 gene-covariate
   adjustment: every callable entry is pulled toward its spot's
   chromosome-arm median (over that arm's callable entries) with weight
   w = DEPTH_TAU^2/(DEPTH_TAU^2 + sig_pois^2), floored at
   1-DEPTH_CAP = 0.5 so at most 50% of any entry is ever removed
   (recall protection; the cap mirrors the LAMBDA_CAP philosophy).
   sig_pois is the depth-dependent sampling noise only (reference noise
   sig_ref is deliberately excluded: it is not depth-driven and is
   already handled by the round-012 variance-adaptive smoothing). Low
   expected depth -> large sig_pois -> strong pull toward the arm level;
   high depth -> w->1, entry keeps its own value. Arm-level gains and
   losses are preserved by construction (the arm median moves with the
   arm); only within-arm noise excursions and sub-arm focal events at
   low depth are attenuated, and never by more than DEPTH_CAP.
   Pre-shrinking before the gene-covariate SVD also reduces the noisy
   low-depth reference-row structure entering the PC basis.
   All other round-015 mechanics are frozen: canonical
   (chrom, start, end, gene_id-rank) ordering, 31-gene windowed pooling,
   per-arm contamination cleaning, per-spot unbounded centering,
   gene-covariate adjustment constants, smoothing constants
   (no change to any gain/loss asymmetry -- none exists and none is
   added), capped soft threshold, coverage rules, abstention regimes,
   output schema and the disclosed 0.25 policy constant.

CHANGE (round-015 refine, parent round-013 / code_sha256
1562b3794196435c87e3064cdc066d0cc3712e8ffa0bc9ab5e60fb2b49f7a936):
E. One new stage is inserted AFTER the per-spot unbounded centering and
   BEFORE the variance-adaptive smoothing: a partial principal-component
   regression of each spot's centered log2 profile against the per-gene
   deviation structure estimated from the CLEANED reference spots only.
   The basis is (i) the shared per-gene reference deviation profile
   (reference-column log2 deviation mean, de-medianed) plus (ii) up to
   PC_K=5 leading gene-space principal directions of the reference
   deviation matrix (cleaned-reference rows minus per-gene mean; PCs only
   when >= MIN_REF_PC=3 cleaned references exist). Projection
   coefficients are computed per spot over its CALLABLE retained-gene
   entries and the reconstruction is subtracted with a shrinkage factor
   GENE_SHRINK=0.75 (partial regression, protecting true CNA signal that
   loads on the same gene-covariance directions). The basis is computed
   in canonical (chrom, start, end, gene_id-rank) column order so the
   SVD input is bit-identical under any gene permutation including tied
   coordinates; masked entries are imputed at the gene mean (zero
   deviation) and excluded from the per-spot dot products, preserving
   masked-count invariance. All other round-013 mechanics (centering,
   windows, pseudocount, smoothing constants, soft-threshold, coverage
   rules, abstention regimes, CLI/npz schema) are unchanged.

Revision vs the parent (rev 4 / api-r004), implementing the proposed
experiment round-002 ("refine", parent_id round-001). The parent failed
the negative-control gates in the aggregate feedback (null-world log2 RMSE
0.9603-1.0071 vs the 0.2 limit; altered fraction 0.9997-0.99999 vs the
0.1 limit) and trailed CopyKAT-1.2.5 on every PCC/Macro_AUC gate, the
signature of a ~1 log2 genome-wide scale offset surviving the capped
per-spot centering (CENTER_CLIP = 0.05). Official CopyKAT re-centers each
cell with the unbounded x - mean(x) (copykat.R#L185-L243, source_sha256
f55d24258ab7d6fc1ee576ea1d1e316e48d73e7c7fcd4cbf0410964ff93f18fa), so
its relative profile carries no residual library/depth offset.

  CHANGE (the only inference change class):
  A. The clipped per-spot centering is replaced by FULL UNBOUNDED
     per-spot centering of the relative log2 profile. The per-spot
     median (robust variant of CopyKAT's mean convention, stable when
     <50% of the genome is altered) is computed on the preferred
     (windowed, usable-gene) basis exactly as before -- so every
     equivariance/invariance property the parent had is preserved, the
     subtraction constant is simply no longer clipped -- and is
     subtracted from every entry of the row. Because the arm-median
     fallback entries are patched in BEFORE this point, the fallback
     inherits the same unbounded shift and retains no residual offset
     (the fallback's positive-count median baseline is itself offset
     prone; this is where the ~1 log2 null-world bias lived).
  B. Depth/library-size alignment: rows are already normalized to a
     common count scale (`scale` = median positive depth) before the
     reference profile is built, so candidate counts and the reference
     profile live on the same grid upstream of the log2 ratio; the
     unbounded centering now completes that alignment in log domain
     where the cap previously reintroduced up to |m| - 0.05 of residual
     offset per spot.
  C. A stderr diagnostic reports the per-spot PRE-centering median
     distribution (median, mean, MAD, min, max, fraction |m| > 0.25) so
     the offset magnitude is directly measurable per run; in null worlds
     it should read ~1 log2 if the offset hypothesis holds, and ~0 with
     persistent null RMSE would falsify it (redirecting the next
     experiment to smoothing calibration).

  CHANGE (round-012 refine, parent round-006 / code_sha256
  994c12e60dc3926580702337a12ffbc0578161bb18c7ceeb834f5b8bb2d2f76d):
  D. A single per-chromosome ordered smoothing pass is inserted AFTER the
     per-spot unbounded centering and BEFORE the capped soft-threshold
     shrinkage. Every callable entry of the centered relative log2 profile
     is shrunk toward the centered run mean of the callable entries within
     +/-SMOOTH_HALF genes along canonical (chrom, start, end, gene_id
     rank) order, with weight w = SMOOTH_TAU^2/(SMOOTH_TAU^2+sig_eff^2).
     sig_eff is the already-computed plug-in noise sd, so windows with
     higher estimated variance are shrunk harder toward the local run
     mean. This is the Python-side analogue of CopyKAT's dlm smoothing
     (dlmModPoly(order=1, dV=0.16, dW=0.001), copykat.R#L80-L162,
     source_sha256 f55d24258ab7d6fc1ee576ea1d1e316e48d73e7c7fcd4cbf0410964ff93f18fa)
     and targets the parent's failing negative controls (null-world log2
     RMSE 0.7174-1.0011 vs 0.2 ceiling; altered fraction 0.4516-0.5581 vs
     0.1 ceiling) without erasing piecewise-constant CNA signal in
     segment interiors.

Everything else is inherited unchanged from the parent: equal-weight pooled
point estimate log2((sum x + p)/(sum mu + p)) at count scale; NB plug-in
noise (Var = mu + 0.1 mu^2, SpaCNA code convention) used only for the
shrinkage denominator; 31-gene centered windows; chromosome-arm reference
contamination cleaning on top of the baseline genome-wide offset cleaning;
full genomic ordering key (start, end, opaque gene_id rank) for exact
permutation equivariance under tied coordinates; strict count_mask
validation with contract-fixed polarity; maximal contract-legal
callability (assayed entries in positive-depth rows) with the
deterministic gene-level fallback for entries the preferred path drops.

Abstention regimes (unchanged): zero supplied references -> explicit
abstention (all-False callable_mask, no fabricated normal labels); one
reference -> valid inference with default noise scale; zero-depth rows and
all-zero input -> abstention; missing (unassayed) entries are excluded
from every estimate and are never callable. An observed zero count is
valid data everywhere.

CLI: candidate.py --input OBSERVATIONS_NPZ --output PREDICTIONS_NPZ
Outputs: relative_cna (float32, log2 relative expression, finite wherever
callable) and callable_mask (bool), both shaped like counts. No integer
copy-state, absolute copy-number or historical-WGD claim is made; this is
a relative-dosage estimator only.
"""
import argparse
import sys
import warnings

import numpy as np

WINDOW = 31                 # genes per centered pooling window (baseline: 15)
DISP = 0.1                  # NB inverse-dispersion convention: Var = mu + d*mu^2
LAMBDA_FACTOR = 0.5         # soft-threshold scale multiplier
LAMBDA_CAP = 0.05           # never shrink more than this (recall protection)
# CENTER_CLIP removed (round-002): per-spot centering is now unbounded,
# matching CopyKAT's x - mean(x) relative convention (median variant).
CONTAM_THRESH = 0.30        # arm-median deviation cutoff for references
DEFAULT_SIGMA_REF = 0.15    # fallback between-reference noise (nref < 3)
PSEUDO_FRAC = 0.02          # pseudocount as fraction of median window pool
# --- round-012 smoothing constants -----------------------------------------
SMOOTH_HALF = 50            # centered run-mean half-width (<=101 genes)
SMOOTH_TAU = 0.12           # signal prior scale (log2) for shrinkage weight
LN2 = float(np.log(2.0))

# --- round-015 gene-level covariate constants (the only new mechanism) -----
PC_K = 5                    # max principal directions regressed out (k <= 5)
MIN_REF_PC = 3              # min cleaned references before PCs are added
GENE_SHRINK = 0.75          # shrinkage on projection coefficients
ROW_CHUNK = 512             # row block size (memory: one (chunk x n) block)
TRIM_COL_CHUNK = 512        # column block for the retained-row baseline
                            # recompute (memory: one (S x chunk) block)

# --- round-016 VST / depth-shrinkage constants -----------------------------
VST_SCALE = 2.0             # recovers log2-ratio scale (vst ~ ln2/2 + ln(x)/2)
DEPTH_TAU = 0.15            # depth-shrinkage prior scale (log2) on sig_pois
DEPTH_CAP = 0.5             # max fraction pulled toward the arm median

# --- experiment (parent_id seed, code_sha256 3ae1d61...): continuous -----
# --- low-depth steepening of the depth-shrinkage weight schedule ---------
# The parent already applies depth-dependent shrinkage UNCONDITIONALLY via
# the continuous weight w = tau^2/(tau^2+sig_pois^2) floored at 1-CAP.
# This experiment steepens that continuous schedule for the lowest-depth
# portion of each dataset only: per row (spot), a ramp in [0,1] rises with
# the row's mean sig_pois (its effective-depth proxy) from the dataset's
# median row noise to its 75th-percentile row noise (rows below the 25th
# percentile of within-dataset effective depth reach the full ramp), and
#   sig_pois -> (1 + GAMMA * ramp) * sig_pois   (slope steepening)
#   cap      -> CAP + (CAP_MAX - CAP) * ramp    (floor easing)
# Rows with ramp == 0 (at or above the median effective depth) receive
# bit-identical weights to the parent. No new conditional branch on a
# depth threshold gate, no threshold-coupled offset, no change to tau,
# abstention, equivariance, coverage or any other stage.
# round-001 refine: steeper schedule. For ramp==1 (lowest effective
# depth) rows, sig_pois is scaled by up to 2x (GAMMA=1.0) and the
# per-row shrinkage cap is eased to 0.85, i.e. the maximum pull toward
# the arm median reaches 85 percent of the entry's deviation (focal
# sub-arm events at lowest depth may be attenuated by up to that much;
# arm-level gains/losses remain intact because the arm median moves
# with the arm).
DEPTH_STEEP_GAMMA = 1.0     # max multiplicative rise of sig_pois (slope)
DEPTH_STEEP_CAP_MAX = 0.85  # per-row cap ceiling for lowest-depth rows

# --- EXPERIMENT (parent_id seed, code_sha256 8f187e74...): depth-anchored
# absolute-count sampling noise + noise-standardized smoothing-protection
# gate (registered experiment.json, action "refine").
# A[r,g] = den_all[r,g] * depth[r] / scale converts the windowed
# shared-profile expectation from normalized units (rows of `norm` sum to
# `scale`) into row r's ABSOLUTE expected window count. The absolute-count
# NB variance A*(1+DISP*A) must be converted BACK to normalized units
# before the delta method on the normalized statistic, i.e. multiplied by
# (scale/depth)^2 (unit-conversion factor; without it the term would fall
# with dilution, the opposite of the intended direction -- see design.md):
#   sig_abs = VST_SCALE * sqrt((scale/depth)^2 * A * (1+DISP*A))
#             * _vst_deriv(den_all+p) / LN2
# Counterfactuals (masks and shared profile fixed): scaling one
# non-reference row's counts by c scales A by c and (scale/depth)^2 by
# 1/c^2, so the variance term rises as c falls; uniformly diluting all
# rows (incl. references) scales A and den_all by c while scale/depth is
# unchanged, and f'(den_all+p)^2 scales by 1/c^2, so sig_abs rises as
# 1/sqrt(c). sig_pois_eff = max(sig_pois, sig_abs) therefore only ever
# RAISES noise, concentrated where absolute depth is low; rows with
# depth >= scale are essentially unchanged. The smoothing band-exemption
# additionally requires |rel| > Z_GATE * sig_pois_eff, so magnitude
# excursions within sampling noise of their own depth are smoothed
# instead of protected.
Z_GATE = 2.0                # noise-standardized protection threshold (sd)
ABS_CHUNK = 128             # row block for the depth-anchored noise pass
Z_CAP = 2000000             # cap on collected z-scores (diagnostic memory)

# --- round-023 LOO null-calibration constants -------------------------------
MAX_LOO_FOLDS = 400         # hard cap on leave-one-out folds (runtime bound)
NULL_Q = 0.95               # upper quantile of |LOO residual| = null band
LOO_BAND_MIN = 0.03         # band floor (log2): never tighter than this
LOO_BAND_MAX = 0.12         # band ceiling (log2): noise floor must sit
                            # clearly below the frozen 0.25 altered threshold
LOO_LAM_FRAC = 0.5          # per-arm soft-threshold floor = frac * band
LOO_LAM_CAP = 0.08          # cap on the extra null-band soft threshold
LOO_SIG_BLEND = 0.5         # weight of the LOO null scale in the sig floor
DEFAULT_BAND = 0.08         # band for genes outside any usable arm

# --- round-025 null-shrinkage / information-gate constants -----------------
# Single calibration parameter: reuses the pre-existing signal-prior scale
# (SMOOTH_TAU = 0.12) as the shrinkage prior; NOT an evaluation threshold.
NSHRINK_TAU = 0.12          # log2 signal-prior scale of the null shrinkage
NSHRINK_RATIO_CAP = 100.0   # cap on D_REF/d_eff (bounds s^2 for near-zero d)
GATE_DEPTH_Q = 0.10         # per-gene reference windowed-depth quantile
GATE_FLOOR_FRAC = 0.05      # information floor: frac of that quantile
GATE_MAX_FRAC = 0.02        # hard cap on gated fraction of callable entries

# --- experiment round-001: bin-resolution state (mandatory contract) -------
BIN_GENES = 25              # genes per bin (fallback construction only; the
                            # host-supplied gene_to_bin is used whenever
                            # present and is never overridden)
BIN_EPS = 1e-4              # proportion-space pseudocount for log2 ratios
BIN_MAX_ITER = 10           # consensus-baseline iteration cap
BIN_CONSENSUS_FACTOR = 1.5  # retain spots with d_i <= factor * median(d_i)
BIN_FLOOR_MIN = 10          # retained-set floor: max(10, 2% of spots)
BIN_FLOOR_FRAC = 0.02
SMOOTH_HALF_BINS = 2        # bin half-window (~5 bins ~= 125 genes,
                            # scale-matched to the parent's 101-gene window)


def _coord_array(a, G):
    """Coerce a genomic coordinate array to finite floats of length G, or None."""
    if a is None:
        return None
    try:
        v = np.asarray(a, dtype=float).ravel()
    except Exception:
        return None
    if v.size != G:
        return None
    return np.where(np.isfinite(v), v, 0.0)


def _id_rank(gene_ids, G):
    """Canonical rank of each gene id (sorted unique order), or None.

    Round-026 repair (blocker B1): this function is dtype-agnostic. Object
    arrays (heterogeneous ID types) and bytes/unicode arrays are converted
    to strings before np.unique, so the canonical id rank is available for
    every loadable gene_id representation. Returns None only when gene_ids
    is absent, wrongly sized, or genuinely unorderable (np.unique raises);
    in those cases the coordinate-tie check in _chrom_groups decides
    between an exact coordinate-only ordering (no ties) and a hard
    ValueError (ties present: the prediction would be input-order
    dependent, so the run fails fast instead of answering silently).
    Duplicate gene_id values map to tied ranks; that is legal and is
    resolved deterministically whenever the coordinates disambiguate --
    only a duplicate id INSIDE a tied-coordinate group is rejected (see
    _chrom_groups).
    """
    if gene_ids is None:
        return None
    try:
        ids = np.asarray(gene_ids).ravel()
    except Exception:
        return None
    if ids.size != G or G == 0:
        return None
    if ids.dtype.kind not in ("U", "S", "i", "u", "f", "b", "O"):
        return None
    if ids.dtype.kind == "O":
        # dtype-agnostic string conversion (round-026 B1 item 2): object
        # arrays carry heterogeneous ID types; str() gives a total order.
        try:
            ids = np.asarray([str(x) for x in ids.tolist()], dtype=object)
        except Exception:
            return None
    try:
        _, inv = np.unique(ids, return_inverse=True)
    except TypeError:
        return None
    return np.asarray(inv, dtype=np.int64).ravel()


def _chrom_groups(chroms, starts, ends, G, id_rank):
    """Per-chromosome column index lists in canonical (start, end, id) order.

    The gene_id tie-break makes the order a pure function of gene content,
    which is required for permutation equivariance when genomic coordinates
    tie (shared starts or identical intervals).

    Round-026 repair (blocker B1): before the coordinate-only fallback can
    engage, per-chromosome coordinate ties (duplicate (start, end) pairs,
    including fully tied start/end intervals) are detected explicitly. If
    ties exist and id_rank is None, or the tie-break itself collides
    (duplicate gene_id ranks inside a tied-coordinate group), a ValueError
    is raised: a coordinate-only (or rank-collided) ordering is input-order
    dependent there, so the run fails fast rather than emitting
    permutation-dependent predictions. When NO coordinate ties exist, the
    coordinate-only ordering is exact (permutation-independent) and may
    continue, with a stderr diagnostic.
    """
    s = _coord_array(starts, G)
    e = _coord_array(ends, G)
    if s is None and e is None:
        pos_s = np.arange(G, dtype=float)
        pos_e = pos_s
    else:
        if s is None:
            s = e
        if e is None:
            e = s
        pos_s, pos_e = s, e

    def order_of(idx):
        idx = np.asarray(idx, dtype=np.int64)
        if id_rank is not None:
            return np.lexsort((id_rank[idx], pos_e[idx], pos_s[idx]))
        return np.lexsort((pos_e[idx], pos_s[idx]))

    def check_coord_ties(idx):
        """Round-026 B1: reject rather than silently mis-order tied coords.

        Returns True iff the group contains duplicate (start, end) pairs.
        Raises ValueError when such ties exist and the id tie-break is
        unavailable (id_rank None) or itself collides within a tied group.
        """
        if idx.size < 2:
            return False
        # coordinate-only adjacency (ties present?)
        oc = np.lexsort((pos_e[idx], pos_s[idx]))
        src = idx[oc]
        tied = (np.diff(pos_s[src]) == 0) & (np.diff(pos_e[src]) == 0)
        if not tied.any():
            return False
        if id_rank is None:
            raise ValueError(
                "genomic coordinates tie within a chromosome but no usable "
                "gene_id tie-break is available; ordering would be "
                "input-order dependent, refusing to produce "
                "permutation-dependent predictions")
        # full-key adjacency: equal (start, end, id_rank) triples mean the
        # canonical order itself is underdetermined -> fail fast.
        of = np.lexsort((id_rank[idx], pos_e[idx], pos_s[idx]))
        srf = idx[of]
        full = ((np.diff(pos_s[srf]) == 0) & (np.diff(pos_e[srf]) == 0)
                & (np.diff(id_rank[srf]) == 0))
        if full.any():
            raise ValueError(
                "genomic coordinates tie within a chromosome and the "
                "gene_id tie-break collides (duplicate gene_ids inside a "
                "tied-coordinate group); ordering would be input-order "
                "dependent, refusing to produce permutation-dependent "
                "predictions")
        return True

    any_ties = False
    if chroms is None:
        idx = np.arange(G)
        any_ties = check_coord_ties(idx)
        return {0: idx[order_of(idx)]}
    ch = np.asarray(chroms).ravel()
    try:
        ch = ch.astype(str)
    except Exception:
        ch = np.asarray([str(x) for x in ch])
    if ch.size != G:
        # Round-029 repair (round-028 recommendation R1): malformed
        # chromosomes array (contract supplies one per gene). The fallback
        # ordering is still content-deterministic, so predictions remain
        # well-defined, but the silent cross-chromosome merge is now
        # announced on stderr like the sibling fallbacks.
        print("[candidate] warning: chromosomes size != number of genes; "
              "falling back to a single all-gene ordering group "
              "(chromosome boundaries merged)", file=sys.stderr)
        idx = np.arange(G)
        any_ties = check_coord_ties(idx)
        return {0: idx[order_of(idx)]}
    groups = {}
    for c in np.unique(ch):
        idx = np.where(ch == c)[0]
        any_ties |= check_coord_ties(idx)
        groups[c] = idx[order_of(idx)]
    if any_ties and id_rank is not None:
        print("[candidate] note: tied genomic coordinates present; "
              "gene_id rank tie-break engaged (deterministic ordering)",
              file=sys.stderr)
    elif id_rank is None:
        print("[candidate] note: no usable gene_id tie-break; coordinates "
              "are tie-free so the coordinate-only canonical order is "
              "exact (permutation-independent)", file=sys.stderr)
    return groups


def _window_cumsum(mat, half):
    """Centered running sums along axis=1 (window length <= 2*half+1)."""
    c = np.cumsum(mat, dtype=np.float64, axis=1)
    c = np.concatenate([np.zeros((c.shape[0], 1), dtype=np.float64), c], axis=1)
    n = mat.shape[1]
    ar = np.arange(n)
    lo = np.maximum(0, ar - half)
    hi = np.minimum(n, ar + half + 1)
    return c[:, hi] - c[:, lo]


def _smooth_profile(rel, call, sig_eff, groups, half, tau, protect=None):
    """Round-012 refine: variance-adaptive per-chromosome smoothing pass.

    Round-023 addition (optional `protect`, S x G bool): entries flagged
    True are guaranteed to keep weight >= their variance-adaptive weight
    is raised to 1.0 on their own value, i.e. they are exempt from the
    run-mean shrinkage. The band exemption is SYMMETRIC in sign (|rel|
    outside the null-quantile band), so no gain/loss asymmetry is
    introduced; its purpose is to stop the smoothing from compressing
    entries that the reference null distribution already declares
    inconsistent with noise. Estimates inside the pooling/smoothing
    windows do depend on neighboring observed entries -- that dependence
    is the mechanism, not an invariance claim.

    For each chromosome group (columns already in canonical
    (start, end, gene_id-rank) order from _chrom_groups) and each spot row,
    every entry of the centered relative log2 profile is shrunk toward the
    centered run mean of the callable entries in its genomic neighborhood:

        r~_i = w_i * r_i + (1 - w_i) * m_i,
        w_i  = tau^2 / (tau^2 + s_i^2),   s_i = sig_eff (plug-in noise sd)

    so windows with higher plug-in variance receive stronger shrinkage
    toward the local run mean. The run mean uses ONLY callable entries
    (masked/unassayed entries are excluded), and entries whose window is
    empty keep their original value. Because the pass is defined purely on
    the canonical per-chromosome order and processes each row
    independently, gene-permutation equivariance (including tied
    coordinates) and the parent's masking invariances are preserved
    bit-for-bit: identical arithmetic on identical values in identical
    order regardless of input column permutation.
    """
    t2 = float(tau) * float(tau)
    wsum = 0.0
    ksum = []
    for _, idx in groups.items():
        idx = np.asarray(idx, dtype=np.int64)
        sub = rel[:, idx]                       # copy (S x n)
        ok = call[:, idx]
        vals = np.where(ok, sub, 0.0)
        cs = np.cumsum(vals, dtype=np.float64, axis=1)
        cs = np.concatenate([np.zeros((cs.shape[0], 1)), cs], axis=1)
        cnt = np.cumsum(ok.astype(np.float64), axis=1)
        cnt = np.concatenate([np.zeros((cnt.shape[0], 1)), cnt], axis=1)
        n = sub.shape[1]
        ar = np.arange(n)
        lo = np.maximum(0, ar - half)
        hi = np.minimum(n, ar + half + 1)
        s = cs[:, hi] - cs[:, lo]
        k = cnt[:, hi] - cnt[:, lo]
        with np.errstate(divide="ignore", invalid="ignore"):
            m = np.where(k > 0, s / np.where(k > 0, k, 1.0), np.nan)
        s2 = sig_eff[:, idx].astype(np.float64) ** 2
        w = t2 / (t2 + s2)
        if protect is not None:
            # round-023 band exemption: outside-band entries keep their
            # own value (symmetric in sign; no gain/loss asymmetry).
            w = np.maximum(w, protect[:, idx].astype(np.float64))
        sm = w * sub + (1.0 - w) * np.where(np.isfinite(m), m, sub)
        rel[:, idx] = sm
        wsum += float(w[ok].sum()) if ok.any() else 0.0
        ksum.append(k[ok] if ok.any() else np.empty(0))
        del sub, ok, vals, cs, cnt, s, k, m, s2, w, sm
    kk = np.concatenate(ksum) if ksum else np.empty(0)
    return rel, wsum, kk


def _vst(x):
    """CopyKAT-style variance-stabilizing transform log(sqrt(x)+sqrt(x+1)).

    Applied to non-negative arguments only (windowed count sums and
    reference expectations plus pseudocount). x >= 0 always here, so the
    transform is finite and monotone; vst(x) ~ log(2) + ln(x)/2 at large x.
    """
    x = np.asarray(x, dtype=np.float64)
    return np.log(np.sqrt(x) + np.sqrt(x + 1.0))


def _vst_deriv(x):
    """Derivative of _vst: 1 / (2*sqrt(x)*sqrt(x+1)) (x > 0)."""
    x = np.asarray(x, dtype=np.float64)
    return 1.0 / (2.0 * np.sqrt(x) * np.sqrt(x + 1.0))


def _depth_shrink(rel, call, sig_pois, groups, tau=DEPTH_TAU, cap=DEPTH_CAP,
                  steep_gamma=DEPTH_STEEP_GAMMA,
                  steep_cap_max=DEPTH_STEEP_CAP_MAX):
    """Round-016 refine: depth-dependent shrinkage toward the arm median.

    For each chromosome-arm block (canonical order from _arm_index_lists)
    and each spot row, every CALLABLE entry r_i is replaced by

        r~_i = w_i * r_i + (1 - w_i) * m_arm,
        w_i  = max( tau^2/(tau^2 + s_i^2), 1 - cap ),   s_i = sig_pois_i

    where m_arm is the spot's median over that arm's callable entries and
    sig_pois is the depth-dependent sampling noise of the VST statistic
    (reference noise deliberately excluded; it is not depth-driven and the
    round-012 smoothing already handles it). Low expected window depth ->
    large sig_pois -> strong pull toward the arm level; high depth -> w->1.
    The base weight floor 1-cap bounds the maximum pull at 50%, but the
    ramp-eased per-row cap ceiling (DEPTH_STEEP_CAP_MAX) allows the pull to
    reach up to 85% of an entry's deviation for the lowest-effective-depth
    rows: focal sub-arm events in those rows can be attenuated by nearly
    that much (known risk), while arm-level gains and losses survive by
    construction because the arm median moves with the arm; only within-arm
    noise excursions (and, at low depth, sub-arm focal events by at most
    the eased cap) are attenuated.

    Equivariance/invariance: arms are fixed index sets derived from the
    canonical (chrom, start, end, gene_id-rank) grouping, medians are
    order-independent, and only callable entries are read or written, so
    gene-permutation equivariance (including tied coordinates) and
    masked-count invariance are preserved exactly. Rows with no callable
    entry in an arm (median non-finite) keep their values.

    EXPERIMENT (round-001 refine): steeper low-depth weight schedule.
    The ramp definition is unchanged from the parent: for each row,
    ramp(row) in [0,1] grows linearly with the row's mean sig_pois over
    callable entries (an effective-depth proxy: lower depth -> larger
    sampling noise) from the dataset median row-noise (ramp 0,
    parent-identical) to the dataset 75th-percentile row-noise (ramp 1,
    i.e. rows below the 25th percentile of effective depth). The schedule
        w = max( tau^2 / (tau^2 + ((1+GAMMA*ramp)*s)^2), 1 - (CAP + (CAP_MAX-CAP)*ramp) )
    now uses DEPTH_STEEP_GAMMA=1.0 (sig_pois scaled by up to 2x at
    ramp==1, vs 1.5x in the parent) and DEPTH_STEEP_CAP_MAX=0.85 (per-row
    cap ceiling 85%, vs 75% in the parent), so the curve is strictly
    steeper for noisy rows only; rows at or above the median effective
    depth are unchanged bit-for-bit, and datasets with pos.size<8 or a
    degenerate q75-q50 spread keep ramp==0 everywhere (parent-identical).
    The ramp, alpha and per-row cap are row (spot)-axis statistics only,
    so gene permutation equivariance is untouched. Diagnostics report,
    versus the parent schedule, the fraction of rows whose weight changes
    by >1e-3 and the mean weight delta for rows below vs above the median
    effective depth.
    """
    t2 = float(tau) * float(tau)
    floor = 1.0 - float(cap)
    S = rel.shape[0]

    # --- per-row effective-depth proxy: mean sig_pois over callable entries.
    # Row-chunked: bounded (ROW_CHUNK, G) temporaries, no full-size copies.
    nrow = np.zeros(S, dtype=np.float64)
    for r0 in range(0, S, ROW_CHUNK):
        r1 = min(r0 + ROW_CHUNK, S)
        c = call[r0:r1]
        sblk = sig_pois[r0:r1]
        d = c.sum(axis=1)
        num = np.where(c, sblk, 0.0).sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            nrow[r0:r1] = np.where(d > 0, num / np.maximum(d, 1.0), 0.0)
        del c, sblk, d, num
    pos = nrow[np.isfinite(nrow) & (nrow > 0)]
    ramp = np.zeros(S, dtype=np.float64)
    q50 = float(np.median(pos)) if pos.size else 0.0
    if pos.size >= 8:
        q50 = float(np.quantile(pos, 0.50))
        q75 = float(np.quantile(pos, 0.75))
        spread = q75 - q50
        if spread > 1e-12:
            ramp = np.clip((nrow - q50) / spread, 0.0, 1.0)
    alpha = 1.0 + float(steep_gamma) * ramp
    cap_row = float(cap) + (float(steep_cap_max) - float(cap)) * ramp
    floor_row = 1.0 - cap_row
    sel = ramp > 0.0

    tot = 0
    wsum = 0.0
    pulled = 0
    sel_wsum = 0.0
    sel_cnt = 0
    dw_sum = np.zeros(S, dtype=np.float64)
    dw_cnt = np.zeros(S, dtype=np.int64)
    dw_row = np.zeros(S, dtype=bool)
    for aidx in _arm_index_lists(groups):
        aidx = np.asarray(aidx, dtype=np.int64)
        for r0 in range(0, S, ROW_CHUNK):
            r1 = min(r0 + ROW_CHUNK, S)
            sub = rel[r0:r1, aidx]
            ok = call[r0:r1, aidx]
            vals = np.where(ok, sub, np.nan)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                med = np.nanmedian(vals, axis=1)
            has = np.isfinite(med)
            # steepened schedule (this experiment)
            sig = sig_pois[r0:r1, aidx].astype(np.float64) \
                * alpha[r0:r1, None]
            s2 = sig * sig
            w = np.maximum(t2 / (t2 + s2), floor_row[r0:r1, None])
            # parent schedule (diagnostic comparison only)
            s2p = sig_pois[r0:r1, aidx].astype(np.float64) ** 2
            wp = np.maximum(t2 / (t2 + s2p), floor)
            m = np.where(has, med, 0.0)[:, None]
            new = w * sub + (1.0 - w) * np.where(has[:, None], m, sub)
            rel[r0:r1, aidx] = np.where(ok, new, sub)
            if ok.any():
                tot += int(ok.sum())
                wsum += float(w[ok].sum())
                pulled += int((w[ok] < 1.0 - 1e-12).sum())
                dw = np.abs(w - wp) * ok
                dw_row[r0:r1] |= (dw > 1e-3).any(axis=1)
                dw_sum[r0:r1] += dw.sum(axis=1)
                dw_cnt[r0:r1] += ok.sum(axis=1)
                selm = sel[r0:r1]
                if selm.any():
                    sel_wsum += float(w[ok & selm[:, None]].sum())
                    sel_cnt += int((ok & selm[:, None]).sum())
            del sub, ok, vals, med, has, sig, s2, w, s2p, wp, m, new, dw

    # mean weight delta vs the parent schedule, split by effective depth
    below = nrow > q50            # rows below the median effective depth
    with np.errstate(divide="ignore", invalid="ignore"):
        per_row = np.where(dw_cnt > 0, dw_sum / np.maximum(dw_cnt, 1), 0.0)
    mean_below = float(per_row[below & (dw_cnt > 0)].mean()) \
        if np.any(below & (dw_cnt > 0)) else 0.0
    mean_above = float(per_row[~below & (dw_cnt > 0)].mean()) \
        if np.any(~below & (dw_cnt > 0)) else 0.0
    diag = {"entries": tot, "mean_own_weight": (wsum / tot) if tot else 1.0,
            "entries_pulled": pulled,
            "rows_total": int(S),
            "rows_selected": int(sel.sum()),
            "rows_weight_changed_gt_1e-3": int(dw_row.sum()),
            "mean_dw_below_median_depth": mean_below,
            "mean_dw_above_median_depth": mean_above,
            "ramp_mean_selected": float(ramp[sel].mean()) if sel.any() else 0.0,
            "cap_mean_selected": float(cap_row[sel].mean()) if sel.any() else float(cap),
            "cap_min_selected": float(cap_row[sel].min()) if sel.any() else float(cap),
            "alpha_mean_selected": float(alpha[sel].mean()) if sel.any() else 1.0,
            "sel_mean_own_weight": (sel_wsum / sel_cnt) if sel_cnt else 1.0,
            "sel_entries": int(sel_cnt)}
    return rel, diag


def _gene_covariate_adjust(rel, call, ref_rows, groups, usable,
                           k_max=PC_K, min_ref_pc=MIN_REF_PC,
                           shrink=GENE_SHRINK, row_chunk=ROW_CHUNK):
    """Round-015 refine: gene-level covariate (PC) regression of the log2
    profile against the reference per-gene deviation structure.

    Mechanism (experiment round-015, parent round-013 / code_sha256
    1562b3794196435c87e3064cdc066d0cc3712e8ffa0bc9ab5e60fb2b49f7a936):
    the parent's null-control breach (negative log2 RMSE ~0.50-0.68 vs the
    0.2 ceiling; altered fraction ~0.47-0.57 vs the 0.1 ceiling) is
    hypothesized to be driven by gene-correlated residual structure --
    shared per-gene reference-deviation / expression covariance -- that
    survives per-spot centering and per-entry variance modeling. This
    stage estimates that structure from the CLEANED REFERENCE spots only
    and partially regresses it out of every spot's centered log2 profile:

      (1) per-gene deviation profile: the mean (over cleaned reference
          rows, callable entries only) of the already per-spot-centered
          log2 profile, de-medianed across retained genes -> v0;
      (2) up to k_max additional gene-space principal directions of the
          reference deviation matrix D (cleaned-reference rows minus the
          per-gene mean, non-callable entries imputed at the mean so they
          contribute zero deviation), via SVD;
      (3) each spot's profile is projected onto each direction over that
          spot's CALLABLE retained-gene entries only, and the
          reconstruction is subtracted with a shrinkage factor on the
          projection coefficient (partial regression, not full removal),
          limiting CNA-signal damage when a direction loads on real
          arm-level signal.

    Equivariance: the basis is computed on the submatrix taken in
    CANONICAL (chrom, start, end, gene_id-rank) column order (the
    concatenation of _chrom_groups' per-chromosome orders), so the SVD
    input is bit-identical under any gene-column permutation including
    tied coordinates; reconstruction and scatter-back are pure index maps.
    Masked entries never enter any mean or coefficient (they are imputed
    at the gene mean in D, i.e. zero deviation, and excluded from the
    per-spot projection dot products), so masked-count invariance is
    preserved. Rows are processed independently, so row-level masking
    probes are unaffected.
    """
    diag = {}
    if groups:
        canon = np.concatenate([np.asarray(idx, dtype=np.int64)
                                for _, idx in groups.items()])
    else:
        canon = np.arange(rel.shape[1], dtype=np.int64)
    keep = np.asarray(usable, dtype=bool)[canon]
    cols = canon[keep]
    n = int(cols.size)
    ref_rows = np.asarray(ref_rows, dtype=np.int64)
    if n < 20 or ref_rows.size == 0:
        diag["directions"] = 0
        return rel, diag

    R = rel[np.ix_(ref_rows, cols)]
    ok = call[np.ix_(ref_rows, cols)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        gmean = np.nanmean(np.where(ok, R, np.nan), axis=0)
    gmean = np.where(np.isfinite(gmean), gmean, 0.0)

    basis = []

    def _add(v):
        nv = float(np.linalg.norm(v))
        if np.isfinite(nv) and nv > 1e-12:
            basis.append(np.asarray(v, dtype=np.float64) / nv)

    # (1) shared per-gene reference deviation profile
    _add(gmean - np.median(gmean))

    # (2) principal directions of the reference deviation covariance
    if ref_rows.size >= min_ref_pc:
        D = np.where(ok, R - gmean[None, :], 0.0)
        try:
            _, s, Vt = np.linalg.svd(D, full_matrices=False)
            top = float(s[0]) if s.size else 0.0
            rank = int(np.sum(s > 1e-8 * top)) if top > 0 else 0
            for j in range(min(k_max, rank)):
                _add(Vt[j])
        except np.linalg.LinAlgError:
            pass
        del D
    K = len(basis)
    diag["directions"] = K
    diag["genes"] = n
    if K == 0:
        return rel, diag

    B = np.asarray(basis, dtype=np.float64)          # (K, n)
    sub = rel[:, cols]                               # (S, n) copy
    okr = call[:, cols]
    sqB = B * B                                      # (K, n)
    removed = 0.0
    cnt = 0
    for r0 in range(0, sub.shape[0], row_chunk):
        r1 = min(r0 + row_chunk, sub.shape[0])
        blk = sub[r0:r1].copy()
        m = okr[r0:r1]
        v = np.where(m, blk, 0.0)
        for j in range(K):
            bj = B[j]
            num = v @ bj
            den = np.where(m, sqB[j][None, :], 0.0).sum(axis=1)
            c = np.where(den > 1e-12, num / np.where(den > 1e-12, den, 1.0), 0.0)
            delta = (shrink * c)[:, None] * bj[None, :]
            blk = blk - delta
            removed += float(np.abs(np.where(m, delta, 0.0)).sum())
            cnt += int(m.sum())
        sub[r0:r1] = blk
    rel[:, cols] = sub
    diag["mean_abs_removed"] = removed / cnt if cnt else 0.0
    return rel, diag


def _loo_null_calibration(norm_ref, call_ref, groups, usable, mu, p, half):
    """Round-023 refine: leave-one-reference-out null calibration.

    Two coupled products are derived from OUT-OF-SAMPLE reference
    residuals (per the round-023 proposal on parent round-022 /
    code_sha256 baa23ea437ed0cd87fe32e83c2228856c2d07ce7b0d10ff899da276dd857e9ce):

    (1) per-gene/per-arm offset: for each cleaned reference row r, the
        reference expectation is rebuilt EXCLUDING r (exact
        leave-one-out of the nanmean profile via the sum-minus-row
        identity; an explicitly documented approximation to the
        median-based pooled profile), the same windowed VST statistic
        and per-spot median centering as the main path are applied, and
        the fold's residual profile is stored. The per-gene median over
        folds, blended 50/50 with its chromosome-arm median, is the
        systematic offset subtracted from every row. Unlike in-sample
        cleaned-reference residuals, these residuals cannot absorb the
        row's own noise, so the offset is not biased toward zero.

    (2) null band / per-arm lam floor: per gene, the NULL_Q quantile of
        |residual| across folds; the per-arm median of that gives a
        stable per-arm null scale, clipped to [LOO_BAND_MIN,
        LOO_BAND_MAX] so the effective noise floor sits below the frozen
        0.25 calling threshold. Entries inside the band are treated as
        null-like (extra symmetric soft threshold LOO_LAM_FRAC*band,
        capped at LOO_LAM_CAP, plus a LOO_SIG_BLEND-scaled floor on the
        smoothing noise scale); entries OUTSIDE the band are protected
        from additional shrinkage in the smoothing pass (band-exemption,
        applied symmetrically in sign -- no gain/loss asymmetry is
        introduced). This replaces any metric-derived fixed gain band
        with a data-derived null-quantile band.

    Runtime bound: at most MAX_LOO_FOLDS folds (evenly spaced,
    deterministic); each fold costs O(G) windowed cumsums, no per-fold
    SVD/refit of the PC basis is performed (the round-019 timeout cause).
    Equivariance/invariance: every quantity is a per-column statistic of
    per-column fold residuals (medians/quantiles across folds are
    order-independent); arm assignment is a fixed index set from the
    canonical grouping; windowed statistics are computed in the same
    canonical group order as the main path, so gene-permutation
    equivariance (including tied coordinates) is bit-exact and masked
    entries never enter any statistic.

    Returns (offset (G,), band (G,) or None, lam_null (G,) or None,
    sig_floor (G,), diag). Disabled (nref < 2) returns zero offset,
    None bands and a zero sig floor: caller keeps prior behavior.
    """
    diag = {"folds": 0, "arms": 0, "defaulted_genes": 0}
    G = norm_ref.shape[1]
    n = norm_ref.shape[0]
    zero = np.zeros(G, dtype=np.float64)
    if n < 2 or G == 0:
        diag["reason"] = "insufficient references for LOO"
        return zero, None, None, zero, diag

    folds = np.arange(n, dtype=np.int64)
    if n > MAX_LOO_FOLDS:
        folds = np.unique(np.linspace(0, n - 1, MAX_LOO_FOLDS).astype(np.int64))
    nf = int(folds.size)
    diag["folds"] = nf

    # LOO mean profiles: sum-minus-row identity (exact for nanmean).
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        ssum = np.nansum(np.where(call_ref, norm_ref, np.nan), axis=0)
    cnt = call_ref.astype(np.float64).sum(axis=0)

    R = np.full((nf, G), np.nan, dtype=np.float64)
    for fi in range(nf):
        r = int(folds[fi])
        cr = call_ref[r].astype(np.float64)
        c = cnt - cr
        srow = ssum - np.where(call_ref[r], norm_ref[r], 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            mu_r = np.where(c > 0, srow / np.where(c > 0, c, 1.0), np.nan)
        # fall back to the pooled profile where the LOO mean is unusable
        mu_r = np.where(np.isfinite(mu_r) & (mu_r > 0) & usable, mu_r,
                        np.where(usable, mu, np.nan))
        relr = np.zeros(G, dtype=np.float64)
        denr = np.zeros(G, dtype=np.float64)
        okr = np.zeros(G, dtype=bool)
        for _, idx in groups.items():
            idx = np.asarray(idx, dtype=np.int64)
            M = call_ref[r][idx] & usable[idx]
            x = np.where(M, norm_ref[r][idx], 0.0)
            mq = np.where(M, mu_r[idx], 0.0)
            num = _window_cumsum(x[None, :], half)[0]
            den = _window_cumsum(mq[None, :], half)[0]
            ho = _window_cumsum(M.astype(np.float64)[None, :], half)[0] > 0
            relr[idx] = num
            denr[idx] = den
            okr[idx] = ho & (den > 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            rr = VST_SCALE * (_vst(relr + p) - _vst(denr + p)) / LN2
        rr = np.where(okr & np.isfinite(rr), rr, np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mrow = np.nanmedian(rr)
        R[fi] = rr - mrow if np.isfinite(mrow) else rr
    # (round-024 repair, blocker B1: a stale `del row` cleanup statement --
    #  the fold variable was renamed to `r` in the round-023 edit -- lived
    #  here and raised NameError on every run with >= 2 cleaned references.
    #  Removed; no behavioral change to the calibration math.)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        o = np.nanmedian(R, axis=0)
        q = np.nanquantile(np.abs(R), NULL_Q, axis=0)
    o = np.where(np.isfinite(o), o, 0.0)
    q = np.where(np.isfinite(q) & (q > 0), q, np.nan)

    # arm aggregates via direct per-arm scatter (round-024 repair, R3: the
    # previously built `arm_of` (G,) array was never read and is removed).
    arms = _arm_index_lists(groups)
    diag["arms"] = len(arms)

    off_arm = np.zeros(G, dtype=np.float64)
    sig_null = np.full(G, np.nan, dtype=np.float64)
    arm_bands = []
    for ai, aidx in enumerate(arms):
        aidx = np.asarray(aidx, dtype=np.int64)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            off_arm[aidx] = np.median(o[aidx])
        vals = q[aidx]
        vals = vals[np.isfinite(vals)]
        s_arm = float(np.median(vals)) if vals.size else np.nan
        sig_null[aidx] = s_arm
        arm_bands.append(s_arm)
    fin_bands = [b for b in arm_bands if np.isfinite(b)]
    gdef = float(np.median(fin_bands)) if fin_bands else DEFAULT_BAND
    band = np.where(np.isfinite(sig_null), sig_null, gdef)
    diag["defaulted_genes"] = int(np.sum(~np.isfinite(sig_null)))
    band = np.clip(band, LOO_BAND_MIN, LOO_BAND_MAX)
    lam_null = np.clip(LOO_LAM_FRAC * band, 0.0, LOO_LAM_CAP)
    sig_floor = LOO_SIG_BLEND * band
    # per-gene offset: blend the gene median with its arm median
    off = np.where(np.isfinite(q) | (o != 0.0), 0.5 * (o + off_arm), off_arm)
    diag["offset_median"] = float(np.median(off))
    diag["band_median"] = float(np.median(band))
    diag["lam_median"] = float(np.median(lam_null))
    return off, band, lam_null, sig_floor, diag


def _nanmedian_cols(a):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(a, axis=0)


def _nanmean_cols(a):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(a, axis=0)


def _offset_clean(norm, count_mask, ref_idx):
    """Baseline genome-wide-offset iterative reference cleaning (z > 4).

    Identical to the frozen baseline's cleaning so that any gene the
    baseline deems usable is also usable here (callability superset).
    """
    refm = np.where(count_mask[ref_idx], norm[ref_idx], np.nan)
    prof = _nanmean_cols(refm)
    usable = np.isfinite(prof) & (prof > 0)
    if not np.any(usable):
        usable = np.ones(prof.shape, dtype=bool)
    keep = np.arange(len(ref_idx))
    while len(keep) > 2:
        sub = np.where(count_mask[ref_idx[keep]], norm[ref_idx[keep]], np.nan)[:, usable]
        if sub.size == 0 or sub.shape[1] == 0:
            break
        with np.errstate(divide="ignore", invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med_col = np.nanmedian(sub, axis=0)
            lr = np.log2((sub + 1.0) / (med_col[None, :] + 1.0))
            sc = np.nanmedian(lr, axis=1)
        if not np.all(np.isfinite(sc)):
            break
        med = np.median(sc)
        mad = 1.4826 * np.median(np.abs(sc - med)) + 1e-6
        z = np.abs(sc - med) / mad
        w = int(np.argmax(z))
        if z[w] <= 4.0:
            break
        keep = np.delete(keep, w)
    return ref_idx[keep]


def _arm_index_lists(groups):
    """Chromosome-arm column blocks (two halves per chromosome in genomic order)."""
    arms = []
    for _, idx in groups.items():
        n = len(idx)
        h = n // 2
        if h >= 5 and n - h >= 5:
            arms.append(idx[:h])
            arms.append(idx[h:])
        elif n >= 5:
            arms.append(idx)
    return arms


def _contam_clean(norm, count_mask, keep_idx, prof, groups):
    """Drop reference spots with coherent chromosome-arm-scale deviations.

    Contaminated (tumor) references typically show one or more arms with a
    median log-ratio offset against the (offset-cleaned) reference profile;
    benign technical offsets are genome-wide and were already handled by
    _offset_clean. Deviations are computed once against the fixed profile
    and references exceeding CONTAM_THRESH are dropped; at least 3
    references are always retained. Skipped when <= 3 references exist.
    """
    keep = np.array(keep_idx, dtype=np.int64)
    if len(keep) <= 3:
        return keep
    arms = _arm_index_lists(groups)
    if not arms:
        return keep
    m_all = np.isfinite(prof) & (prof > 0)
    devs = np.zeros(len(keep), dtype=np.float64)
    for aidx in arms:
        m = count_mask[np.ix_(keep, aidx)] & m_all[aidx][None, :]
        with np.errstate(divide="ignore", invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            lr = np.log2((norm[np.ix_(keep, aidx)] + 1.0)
                         / (prof[aidx][None, :] + 1.0))
            lr = np.where(m, lr, np.nan)
            med = np.nanmedian(lr, axis=1)
        cnt = m.sum(axis=1)
        d = np.abs(np.where(np.isfinite(med), med, 0.0))
        d = np.where(cnt >= 5, d, 0.0)
        devs = np.maximum(devs, d)
    drop = np.where(devs > CONTAM_THRESH)[0]
    drop = drop[np.argsort(-devs[drop], kind="stable")]
    # keep at least 3 references regardless of contamination severity
    max_drop = max(0, len(keep) - 3)
    if len(drop) > max_drop:
        drop = drop[:max_drop]
    if len(drop):
        keep = np.delete(keep, drop)
    return keep


def _as_bool_mask(m, name):
    """Validate a contract mask without ever fabricating labels.

    Round-027 hardening (round-026 recommendation R4): float-dtype masks
    containing non-finite values, or values other than exact 0.0/1.0, are
    rejected -- astype(bool) maps NaN to True, which would fabricate
    reference or observed labels from malformed input. Boolean masks and
    exact-0/1 float masks behave exactly as before; integer masks follow
    the unambiguous nonzero-is-True convention. Input validation only; no
    estimator numerics are involved.
    """
    m = np.asarray(m)
    if m.dtype.kind not in ("b", "i", "u", "f"):
        raise ValueError(f"{name} must be a boolean-valued array")
    if m.dtype.kind == "f":
        v = m.astype(np.float64, copy=False).ravel()
        if v.size and (not np.all(np.isfinite(v))
                       or not np.all((v == 0.0) | (v == 1.0))):
            raise ValueError(
                f"{name} is float-dtype but not an exact 0/1 finite mask; "
                f"coercion would fabricate labels (NaN -> True)")
    return m.astype(bool)


def estimate_relative_cna(counts, reference_mask, count_mask, chroms,
                          starts, ends, gene_ids=None, gene_to_bin=None):
    """Bin-resolution robust relative-CNA estimator (round-001 experiment).

    Mandatory bin-contract migration (output and all inference state on
    (spots, B) bins defined by the host-supplied gene_to_bin; fallback:
    25 consecutive canonical-order genes per chromosome) plus the approved
    scientific mechanism: an iterative robust consensus diploid baseline
    on bin proportions for the inferred-reference path. Full migration
    map, assumptions and limitations are documented in design.md.
    """
    counts = np.asarray(counts)
    if counts.ndim != 2:
        raise ValueError("counts must be 2-D")
    counts = counts.astype(np.float64, copy=False)
    if not np.all(np.isfinite(counts)) or np.any(counts < 0):
        raise ValueError(
            "counts must be finite, non-negative integer-valued counts")
    S, G = counts.shape
    reference_mask = _as_bool_mask(reference_mask, "reference_mask").ravel()
    if reference_mask.size != S:
        raise ValueError("reference_mask must have one entry per spot")
    if count_mask.shape != counts.shape:
        raise ValueError("count_mask shape must equal counts shape")
    count_mask = _as_bool_mask(count_mask, "count_mask")

    id_rank = _id_rank(gene_ids, G)
    groups = _chrom_groups(chroms, starts, ends, G, id_rank)

    # ---- bin axis (host-supplied; deterministic 25-gene fallback) --------
    if gene_to_bin is None:
        g2b = np.zeros(G, dtype=np.int64)
        nb = 0
        for _, idx in groups.items():
            idx = np.asarray(idx, dtype=np.int64)
            for s0 in range(0, idx.size, BIN_GENES):
                g2b[idx[s0:s0 + BIN_GENES]] = nb
                nb += 1
        B = nb
    else:
        g2b = np.asarray(gene_to_bin).ravel()
        if g2b.size != G:
            raise ValueError("gene_to_bin must have one entry per gene")
        g2b = g2b.astype(np.int64)
        if G and int(g2b.min()) < 0:
            raise ValueError("gene_to_bin entries must be >= 0")
        B = int(g2b.max()) + 1 if G else 0
    if B <= 0:
        return (np.zeros((S, 0), dtype=np.float32),
                np.zeros((S, 0), dtype=bool))

    # canonical per-chromosome bin order: first appearance along the
    # canonical gene order -> permutation equivariance incl. tied coords
    bin_groups = {}
    for key, idx in groups.items():
        idx = np.asarray(idx, dtype=np.int64)
        if idx.size == 0:
            continue
        bseq = g2b[idx].tolist()
        firstpos = {}
        for pos, b in enumerate(bseq):
            if b not in firstpos:
                firstpos[b] = pos
        ordered = sorted(firstpos.keys(), key=lambda b: firstpos[b])
        bin_groups[key] = np.asarray(ordered, dtype=np.int64)
    if not bin_groups:
        bin_groups = {"": np.arange(B, dtype=np.int64)}

    # ---- bounded gene normalization + single early aggregation ----------
    # L_i = per-spot assayed total; q_ib = sum of p_ij over ASSAYED member
    # genes (observed zeros are valid data and contribute 0).
    ordg = np.argsort(g2b, kind="stable")
    g2b_s = g2b[ordg]
    uniq, first = np.unique(g2b_s, return_index=True)

    q = np.zeros((S, B), dtype=np.float64)      # summed proportions
    nassay = np.zeros((S, B), dtype=np.int32)   # assayed member genes
    depth = np.zeros(S, dtype=np.float64)       # per-spot assayed total L_i
    for r0 in range(0, S, ROW_CHUNK):
        r1 = min(r0 + ROW_CHUNK, S)
        X = np.where(count_mask[r0:r1], counts[r0:r1], 0.0)
        L = X.sum(axis=1)
        depth[r0:r1] = L
        with np.errstate(divide="ignore", invalid="ignore"):
            t = X / np.where(L > 0, L, 1.0)[:, None]
        t = np.where(np.isfinite(t), t, 0.0)
        qb = np.add.reduceat(t[:, ordg], first, axis=1)
        q[r0:r1][:, uniq] = qb
        ab = np.add.reduceat(
            count_mask[r0:r1][:, ordg].astype(np.float64), first, axis=1)
        nassay[r0:r1][:, uniq] = ab.astype(np.int32)
        del X, L, t, qb, ab
    del ordg, g2b_s
    zero_row = depth <= 0.0
    qn = np.where(nassay > 0, q, np.nan)

    pos_idx = np.where(~zero_row)[0]
    ref_idx = np.where(reference_mask & ~zero_row)[0]
    inferred = len(ref_idx) == 0

    def _d_scores(rr):
        """d_i = median over valid bins of |log2((q+eps)/(r+eps))| (log2)."""
        with np.errstate(divide="ignore", invalid="ignore"):
            lg = np.abs(np.log2((q + BIN_EPS) / (rr[None, :] + BIN_EPS)))
        valid = (nassay > 0) & (rr[None, :] > 0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmedian(np.where(valid, lg, np.nan), axis=1)

    # ---- baseline r_b ------------------------------------------------------
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        rv0 = (np.nanmedian(qn[pos_idx], axis=0) if pos_idx.size
               else np.zeros(B))
    r_init = np.where(np.isfinite(rv0) & (rv0 > 0), rv0, 0.0)
    r = r_init
    thr_final = 0.0
    if inferred:
        # iterative robust consensus (approved mechanism): non-circular
        # initialization r^(0) = median of q over positive-depth spots,
        # then d_i-threshold retention; ties and the retained-set floor
        # are resolved by ascending row index (lexsort), and non-finite
        # d_i rows (zero-depth / wholly unassayed) are never retained.
        keep = np.zeros(S, dtype=bool)
        keep[pos_idx] = True
        if pos_idx.size >= 4:
            for _ in range(BIN_MAX_ITER):
                d = _d_scores(r)
                fin = np.isfinite(d)
                if not np.any(fin):
                    break
                fi = np.where(fin)[0]
                thr = BIN_CONSENSUS_FACTOR * float(np.median(d[fi]))
                cand = np.zeros(S, dtype=bool)
                cand[fi[d[fi] <= thr]] = True
                floor_n = min(int(fi.size),
                              max(BIN_FLOOR_MIN,
                                  int(np.ceil(BIN_FLOOR_FRAC * S))))
                if int(cand.sum()) < floor_n:
                    order = np.lexsort((fi, d[fi]))
                    cand = np.zeros(S, dtype=bool)
                    cand[fi[order[:floor_n]]] = True
                thr_final = thr
                if np.array_equal(cand, keep):
                    break
                keep = cand
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    rv = np.nanmedian(qn[keep], axis=0)
                r = np.where(np.isfinite(rv) & (rv > 0), rv, 0.0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            rv = np.nanmedian(qn[keep], axis=0)
        r = np.where(np.isfinite(rv) & (rv > 0), rv, 0.0)
        retained = np.where(keep)[0]
    else:
        # supplied-reference path: MIGRATION ONLY (review recommendation
        # R-supplied-path-trim-added): no additional contamination trim is
        # added this round; the retained set is exactly the supplied
        # positive-depth reference spots and r_b is their per-bin median.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            rv = np.nanmedian(qn[ref_idx], axis=0)
        r = np.where(np.isfinite(rv) & (rv > 0), rv, 0.0)
        retained = ref_idx

    nret = int(retained.size)

    # ---- entry statistic: log2 proportion ratio ---------------------------
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = np.log2((q + BIN_EPS) / (r[None, :] + BIN_EPS))
    call = (nassay > 0) & (r[None, :] > 0) & (~zero_row)[:, None]
    rel = np.where(np.isfinite(rel), rel, 0.0)
    call = call & np.isfinite(rel)

    # ---- diagnostics: consensus intervention coverage ---------------------
    d_diag = _d_scores(r)
    df = d_diag[np.isfinite(d_diag)]
    if inferred:
        d_med = float(np.median(df)) if df.size else 0.0
        d_mad = (1.4826 * float(np.median(np.abs(df - d_med)))
                 if df.size else 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            blt = np.log2((r + BIN_EPS) / (r_init + BIN_EPS))
        both = (r > 0) & (r_init > 0)
        mac_bl = (float(np.mean(np.abs(blt[both])))
                  if np.any(both) else 0.0)
        print("[candidate] inferred consensus baseline (bin state): "
              f"spots_retained={nret}/{int(pos_idx.size)} "
              f"iterations<={BIN_MAX_ITER} bins_with_r="
              f"{int((r > 0).sum())}/{B} d_median={d_med:.4f} "
              f"threshold={thr_final:.4f}", file=sys.stderr)
        print('[bioalgo-diagnostic] {"stage":"baseline","mechanism_id":4,'
              f'"reference_count":{nret},"genes":{int((r > 0).sum())},'
              f'"median":{d_med:.5f},"mad":{d_mad:.5f},'
              f'"zero_genes":{int((r <= 0).sum())}}}', file=sys.stderr)
        print('[bioalgo-diagnostic] {"stage":"intervention",'
              '"mechanism_id":4,'
              f'"selected":{nret},"eligible":{int(pos_idx.size)},'
              f'"changed":{int(pos_idx.size) - nret},'
              f'"statistic_min":{float(df.min()) if df.size else 0.0:.5f},'
              f'"statistic_median":{d_med:.5f},'
              f'"statistic_max":{float(df.max()) if df.size else 0.0:.5f},'
              f'"threshold":{float(thr_final):.5f},'
              f'"mean_absolute_change":{mac_bl:.5f}}}', file=sys.stderr)
        del d_med, d_mad, mac_bl, blt, both
    else:
        print("[candidate] supplied-reference baseline (bin state, "
              f"migration-only): refs={nret} bins_with_r="
              f"{int((r > 0).sum())}/{B}", file=sys.stderr)
    del d_diag, df

    # ---- per-spot unbounded centering (median over callable bins) ---------
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        spot_med = np.nanmedian(np.where(call, rel, np.nan), axis=1)
    spot_med = np.where(np.isfinite(spot_med), spot_med, 0.0)
    rel = rel - spot_med[:, None]
    del spot_med

    # ---- between-reference noise (bin state) ------------------------------
    if nret >= 3:
        rr = np.where(call[retained], rel[retained], np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(rr, axis=0)
            mad = np.nanmedian(np.abs(rr - med[None, :]), axis=0)
        sig_ref = 1.4826 * mad
        sig_ref = np.where(np.isfinite(sig_ref) & (sig_ref > 0.02),
                           sig_ref, DEFAULT_SIGMA_REF)
        del rr, med, mad
    else:
        sig_ref = np.full(B, DEFAULT_SIGMA_REF)

    # ---- sampling noise (bin state, depth-anchored by construction) -------
    # Expected member count m = L_i * q_ib; NB count variance
    # Var(m) = m + DISP*m^2; Var(q) = Var(m)/L_i^2 = q/L_i + DISP*q^2.
    # Delta method on f(q) = log2(q+eps), f'(q) = 1/(ln2*(q+eps)):
    #   sig_pois = sqrt(q/L_i + DISP*q^2) / (ln2 * (q + eps)).
    # Counterfactuals (masks and r fixed): scaling one row's counts by c
    # leaves q and r unchanged and scales L_i by c, so q/L_i rises as c
    # falls -> sig_pois rises (per-row depth sensitivity). Uniform
    # dilution of all counts by c leaves q and r unchanged and scales
    # every L_i by c, so sig_pois rises as 1/sqrt(c) (global low-depth
    # sensitivity). Equal masks/depth: sig_pois is per-bin constant.
    sig_pois = np.zeros((S, B), dtype=np.float64)
    for r0 in range(0, S, ROW_CHUNK):
        r1 = min(r0 + ROW_CHUNK, S)
        Lc = depth[r0:r1]
        with np.errstate(divide="ignore", invalid="ignore"):
            var_q = (q[r0:r1] / np.where(Lc > 0, Lc, 1.0)[:, None]
                     + DISP * q[r0:r1] ** 2)
            sp = np.sqrt(var_q) / (LN2 * (q[r0:r1] + BIN_EPS))
        sig_pois[r0:r1] = np.where(np.isfinite(sp) & (sp > 0), sp, 0.0)
        del Lc, var_q, sp

    # ---- LOO null calibration (bin state) ---------------------------------
    if nret >= 2:
        if nret > MAX_LOO_FOLDS:
            folds = retained[np.unique(np.linspace(
                0, nret - 1, MAX_LOO_FOLDS).astype(np.int64))]
        else:
            folds = retained
        E = np.full((folds.size, B), np.nan)
        for k in range(folds.size):
            i = int(folds[k])
            others = retained[retained != i]
            if others.size == 0:
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                rk = np.nanmedian(qn[others], axis=0)
            rk = np.where(np.isfinite(rk) & (rk > 0), rk, np.nan)
            with np.errstate(divide="ignore", invalid="ignore"):
                ek = np.log2((q[i] + BIN_EPS) / (rk + BIN_EPS))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                em = np.nanmedian(np.where(np.isfinite(ek), ek, np.nan))
            E[k] = np.where(np.isfinite(em), ek - em, ek)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            off = np.nanmedian(E, axis=0)
            band = np.nanquantile(np.abs(E), NULL_Q, axis=0)
            sig_floor = 1.4826 * np.nanmedian(
                np.abs(E - off[None, :]), axis=0)
        defaulted = int(np.sum(~np.isfinite(band)))
        band = np.where(np.isfinite(band),
                        np.clip(band, LOO_BAND_MIN, LOO_BAND_MAX),
                        DEFAULT_BAND)
        off = np.where(np.isfinite(off), off, 0.0)
        sig_floor = np.where(np.isfinite(sig_floor), sig_floor, 0.0)
        lam_null = np.clip(LOO_LAM_FRAC * band, 0.0, LOO_LAM_CAP)
        loo_folds = int(folds.size)
        del E
    else:
        off = np.zeros(B)
        band = np.full(B, DEFAULT_BAND)
        lam_null = np.zeros(B)
        sig_floor = np.zeros(B)
        defaulted = int(B)
        loo_folds = 0
    rel = rel - off[None, :]
    sig_eff = np.sqrt(np.maximum(sig_ref, sig_floor)[None, :] ** 2
                      + sig_pois ** 2)
    print("[candidate] LOO null calibration (bins): folds="
          f"{loo_folds} chrom_groups={len(bin_groups)} "
          f"offset_median={float(np.median(off)):+.5f} "
          f"band_median={float(np.median(band)):.4f} "
          f"lam_median={float(np.median(lam_null)):.4f} "
          f"defaulted_bins={defaulted}", file=sys.stderr)
    print('[bioalgo-diagnostic] {"stage":"null_calibration",'
          f'"folds":{loo_folds},"arms":{len(bin_groups)},'
          f'"offset_median":{float(np.median(off)):.5f},'
          f'"band_median":{float(np.median(band)):.5f},'
          f'"lambda_median":{float(np.median(lam_null)):.5f},'
          f'"defaulted_genes":{defaulted}}}', file=sys.stderr)

    # ---- depth shrinkage toward the per-chromosome median (bin state) -----
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        row_noise = np.nanmean(np.where(call, sig_pois, np.nan), axis=1)
    finr = np.isfinite(row_noise) & (~zero_row)
    ramp = np.zeros(S, dtype=np.float64)
    if np.any(finr):
        nmed = float(np.median(row_noise[finr]))
        p75 = float(np.percentile(row_noise[finr], 75))
        if p75 > nmed:
            ramp = np.clip((row_noise - nmed) / (p75 - nmed), 0.0, 1.0)
        ramp = np.where(finr, ramp, 0.0)
        del nmed, p75
    cap_row = DEPTH_CAP + (DEPTH_STEEP_CAP_MAX - DEPTH_CAP) * ramp
    sp_eff = (1.0 + DEPTH_STEEP_GAMMA * ramp)[:, None] * sig_pois
    target = np.zeros((S, B), dtype=np.float64)
    for _, bidx in bin_groups.items():
        m = call[:, bidx]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            tm = np.nanmedian(np.where(m, rel[:, bidx], np.nan), axis=1)
        tm = np.where(np.isfinite(tm), tm, 0.0)
        target[:, bidx] = np.where(m, tm[:, None], 0.0)
        del m, tm
    t2d = float(DEPTH_TAU) ** 2
    wsh = t2d / (t2d + sp_eff ** 2)
    wsh = np.maximum(wsh, (1.0 - cap_row)[:, None])
    wsh = np.minimum(wsh, 1.0)
    rel = np.where(call, wsh * rel + (1.0 - wsh) * target, rel)
    sel = ramp > 0
    entries = int(call.sum())
    pulled = int((call & (wsh < 1.0 - 1e-12)).sum())
    mean_w = float(wsh[call].mean()) if entries else 1.0
    print("[candidate] depth shrinkage (bins): callable_entries="
          f"{entries} mean_own_weight={mean_w:.4f} entries_pulled="
          f"{pulled} (tau={DEPTH_TAU}, cap={DEPTH_CAP})", file=sys.stderr)
    print('[bioalgo-diagnostic] {"stage":"shrinkage",'
          f'"entries":{entries},"entries_pulled":{pulled},'
          f'"mean_own_weight":{mean_w:.5f},'
          f'"tau":{DEPTH_TAU},"cap":{DEPTH_CAP}}}', file=sys.stderr)
    print('[bioalgo-diagnostic] {"stage":"branch_coverage",'
          f'"selected":{int(sel.sum())},"eligible":{int(finr.sum())},'
          f'"reference_depth":'
          f'{float(ramp[sel].mean()) if np.any(sel) else 0.0:.5f},'
          f'"depth_fraction":'
          f'{(float(sel.sum()) / float(finr.sum())) if np.any(finr) else 0.0:.5f}'
          '}', file=sys.stderr)
    print('[bioalgo-diagnostic] {"stage":"branch_applied",'
          f'"selected":{int(sel.sum())},'
          f'"entries":{int((call & sel[:, None]).sum())},'
          f'"mean_own_weight":'
          f'{float(wsh[call & sel[:, None]].mean()) if np.any(call & sel[:, None]) else 1.0:.5f},'
          f'"scale_mean":'
          f'{float(cap_row[sel].mean()) if np.any(sel) else float(DEPTH_CAP):.5f},'
          f'"scale_min":{float(cap_row.min()):.5f}}}', file=sys.stderr)
    del target, wsh, row_noise, finr

    # ---- noise-standardized smoothing-protection gate (bin state) ---------
    if band is not None:
        a = np.abs(rel)
        old = call & (a > band[None, :])
        with np.errstate(divide="ignore", invalid="ignore"):
            z = a / np.maximum(sp_eff, 1e-12)
        new = old & (z > Z_GATE)
        protect = new
        zo = z[old]
        if zo.size > Z_CAP:
            zo = zo[:Z_CAP]
        if zo.size:
            zmin = float(zo.min())
            zmed = float(np.median(zo))
            zmax = float(zo.max())
        else:
            zmin = zmed = zmax = 0.0
        flip = old & ~new
        t2s = float(SMOOTH_TAU) ** 2
        if np.any(flip):
            wf = t2s / (t2s + sig_eff[flip] ** 2)
            mac = float(np.mean(1.0 - wf))
            del wf
        else:
            mac = 0.0
        print("[candidate] protection gate (bins): band_passing="
              f"{int(old.sum())} still_protected={int(new.sum())} "
              f"protection_removed={int(flip.sum())} "
              f"z min/med/max={zmin:.3f}/{zmed:.3f}/{zmax:.3f} "
              f"mean_own_weight_drop_removed={mac:.4f} "
              f"(Z_GATE={Z_GATE})", file=sys.stderr)
        print('[bioalgo-diagnostic] {"stage":"intervention",'
              '"mechanism_id":6,'
              f'"selected":{int(new.sum())},'
              f'"eligible":{int(old.sum())},"changed":{int(flip.sum())},'
              f'"statistic_min":{zmin:.5f},'
              f'"statistic_median":{zmed:.5f},'
              f'"statistic_max":{zmax:.5f},'
              f'"threshold":{float(Z_GATE)},'
              f'"mean_absolute_change":{mac:.5f}}}', file=sys.stderr)
        del a, old, new, z, flip
    else:
        protect = None

    # ---- variance-adaptive per-chromosome smoothing (bin state) -----------
    half = SMOOTH_HALF_BINS
    t2s = float(SMOOTH_TAU) ** 2
    wsm = t2s / (t2s + sig_eff ** 2)
    kn_parts = []
    wsum_sm = 0.0
    wcnt_sm = 0
    for _, bidx in bin_groups.items():
        nb = int(bidx.size)
        if nb == 0:
            continue
        m = call[:, bidx]
        v = np.where(m, rel[:, bidx], 0.0)
        c = m.astype(np.float64)
        cv = np.cumsum(v, axis=1)
        cc = np.cumsum(c, axis=1)
        cvi = np.concatenate([np.zeros((S, 1)), cv], axis=1)
        cci = np.concatenate([np.zeros((S, 1)), cc], axis=1)
        del cv, cc
        pos = np.arange(nb)
        lo = np.clip(pos - half, 0, nb)
        hi = np.clip(pos + half + 1, 0, nb)
        snum = cvi[:, hi] - cvi[:, lo]
        sden = cci[:, hi] - cci[:, lo]
        del cvi, cci
        with np.errstate(divide="ignore", invalid="ignore"):
            run = snum / np.where(sden > 0, sden, 1.0)
        ww = wsm[:, bidx]
        prot = (protect[:, bidx] if protect is not None
                else np.zeros_like(m))
        out = np.where(prot, rel[:, bidx],
                       ww * rel[:, bidx] + (1.0 - ww) * run)
        out = np.where(m & (sden > 0), out, rel[:, bidx])
        rel[:, bidx] = out
        if m.any():
            mk = m & ~prot & (sden > 0)
            wsum_sm += float(ww[mk].sum())
            wcnt_sm += int(mk.sum())
            if sum(p.size for p in kn_parts) < Z_CAP:
                kn_parts.append(sden[m])
        del m, v, c, snum, sden, run, ww, prot, out
    del wsm
    if kn_parts:
        kn = np.concatenate(kn_parts)
        kn_med = float(np.median(kn))
        del kn
    else:
        kn_med = 0.0
    del kn_parts
    mw = (wsum_sm / wcnt_sm) if wcnt_sm else 1.0
    print("[candidate] smoothing (bins): smoothed_entries="
          f"{wcnt_sm} mean_weight_on_own_value={mw:.4f} "
          f"median_callable_neighbors={kn_med:.1f} "
          f"(half={SMOOTH_HALF_BINS}, tau={SMOOTH_TAU})", file=sys.stderr)
    print('[bioalgo-diagnostic] {"stage":"smoothing",'
          f'"entries":{wcnt_sm},"mean_own_weight":{mw:.5f},'
          f'"median_neighbors":{kn_med:.5f},'
          f'"half_window":{SMOOTH_HALF_BINS},"tau":{SMOOTH_TAU}}}',
          file=sys.stderr)

    # ---- capped soft-threshold shrinkage ----------------------------------
    lam = np.clip(LAMBDA_FACTOR * sig_eff, 0.0, LAMBDA_CAP)
    rel = np.sign(rel) * np.maximum(np.abs(rel) - lam, 0.0)
    del lam

    # ---- null-band soft threshold (inside band only) ----------------------
    a = np.abs(rel)
    inb = a < band[None, :]
    l = np.minimum(lam_null[None, :], a)
    rel = np.where(inb, np.sign(rel) * (a - l), rel)
    del a, inb, l

    # ---- effective-depth information gate + null shrinkage (bin state) ----
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        dmed = np.nanmedian(np.where(call, depth[:, None] * q, np.nan))
    p_bin = (float(PSEUDO_FRAC * dmed) + 1e-6
             if np.isfinite(dmed) else 1e-6)
    del dmed
    D_REF = 0.0
    if nret:
        vals = (depth[retained, None] * q[retained])[call[retained]]
        D_REF = float(np.median(vals)) if vals.size else 0.0
        del vals
    gated = 0
    if nret and D_REF > 0:
        if nret > MAX_LOO_FOLDS:
            grows = np.unique(np.linspace(
                0, nret - 1, MAX_LOO_FOLDS).astype(np.int64))
        else:
            grows = np.arange(nret, dtype=np.int64)
        gref = retained[grows]
        dmat = depth[gref, None] * q[gref]
        mref = call[gref] & (dmat > 0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            d_rq = np.nanquantile(np.where(mref, dmat, np.nan),
                                  GATE_DEPTH_Q, axis=0)
        del dmat, mref, gref, grows
        if np.any(np.isfinite(d_rq) & (np.nan_to_num(d_rq) > 0)):
            floor = np.where(np.isfinite(d_rq) & (d_rq > 0),
                             GATE_FLOOR_FRAC * np.nan_to_num(
                                 d_rq, nan=0.0, posinf=0.0),
                             np.inf)
            below = call & ((depth[:, None] * q + p_bin)
                            < floor[None, :])
            n_below = int(below.sum())
            max_gate = int(np.floor(GATE_MAX_FRAC * float(call.sum())))
            if n_below > max_gate and n_below > 0:
                canon = np.concatenate(
                    [np.asarray(i, dtype=np.int64)
                     for _, i in bin_groups.items()])
                rest = np.setdiff1d(np.arange(B, dtype=np.int64), canon)
                if rest.size:
                    canon = np.concatenate([canon, rest])
                canon_rank = np.empty(B, dtype=np.int64)
                canon_rank[canon] = np.arange(B)
                bi = np.where(below)
                dv = depth[bi[0]] * q[bi[0], bi[1]] + p_bin
                order = np.lexsort((canon_rank[bi[1]], dv))
                selg = order[:max(0, max_gate)]
                new_below = np.zeros_like(below)
                new_below[bi[0][selg], bi[1][selg]] = True
                below = new_below
                n_below = int(below.sum())
                del bi, dv, order, selg, canon_rank, canon, rest
            call = call & ~below
            gated = n_below
        del d_rq, floor, below
    w_mean = 1.0
    if D_REF > 0:
        t2n = float(NSHRINK_TAU) ** 2
        wsn = 0.0
        wcn = 0
        for r0 in range(0, S, ROW_CHUNK):
            r1 = min(r0 + ROW_CHUNK, S)
            with np.errstate(divide="ignore", invalid="ignore"):
                d = depth[r0:r1, None] * q[r0:r1] + p_bin
                ratio = np.where(
                    d > 0,
                    np.clip(D_REF / np.where(d > 0, d, 1.0), 1.0,
                            NSHRINK_RATIO_CAP),
                    NSHRINK_RATIO_CAP)
                s2 = (band[None, :] ** 2) * ratio
                w = t2n / (t2n + s2)
            m = call[r0:r1]
            rel[r0:r1] = np.where(m, w * rel[r0:r1], rel[r0:r1])
            if m.any():
                wsn += float(w[m].sum())
                wcn += int(m.sum())
            del d, ratio, s2, w, m
        w_mean = (wsn / wcn) if wcn else 1.0
    print("[candidate] round-025 gate+shrink (bins): gated_entries="
          f"{gated} (cap {GATE_MAX_FRAC:.0%} of callable) "
          f"null-shrink mean_weight_on_own_value={w_mean:.4f} "
          f"(tau={NSHRINK_TAU}, D_REF={D_REF:.4g}, p_bin={p_bin:.4g})",
          file=sys.stderr)
    del q, qn, nassay, sig_pois, sp_eff, sig_eff

    call = call & np.isfinite(rel)
    rel = np.where(call, np.clip(rel, -8.0, 8.0), 0.0)
    return rel.astype(np.float32), call


def _legacy_estimate_relative_cna(counts, reference_mask, count_mask, chroms,
                          starts, ends, gene_ids=None):
    counts = np.asarray(counts, dtype=np.float64)
    if counts.ndim != 2:
        raise ValueError("counts must be 2-D")
    # Round-029 repair (round-028 blocker B1, input-validation only): the
    # contract states integer counts. A NaN/+inf count would propagate into
    # norm/num, make the windowed statistic non-finite and then be silently
    # imputed to 0.0 while remaining callable; a negative count similarly
    # flows to finite callable estimates (and can flip a row depth to <= 0).
    # Both are rejected here -- BEFORE any statistic is computed -- so the
    # caller's _abstain_and_fail path writes the valid all-False
    # callable_mask npz (shapes equal to counts.shape) and exits 2 with a
    # stderr diagnostic. No estimator numerics change; contract-valid
    # inputs (finite, non-negative integer counts) are bit-identical to
    # round-027 rev 13.
    if not np.all(np.isfinite(counts)) or np.any(counts < 0):
        raise ValueError(
            "counts must be finite, non-negative integer-valued counts")
    S, G = counts.shape
    # Round-026 (R2 hardening) + round-027 (R4 hardening): reject
    # string/exotic dtypes BEFORE the bool coercion -- non-empty strings
    # silently coerce to True -- and reject non-finite / non-0/1 float
    # masks whose NaN->True coercion would fabricate reference labels or
    # observed entries.
    reference_mask = _as_bool_mask(reference_mask, "reference_mask").ravel()
    if reference_mask.size != S:
        # round-025 (R2 cleanup): reference_mask is a contract-fixed,
        # one-entry-per-spot calibration input. The previous silent
        # zeros() coercion could silently convert a malformed mask into a
        # zero-reference world; a size mismatch is now a hard error.
        raise ValueError("reference_mask must have one entry per spot")
    if count_mask.shape != counts.shape:
        # Polarity-relevant input: never silently coerce or default.
        raise ValueError("count_mask shape must equal counts shape")
    count_mask = _as_bool_mask(count_mask, "count_mask")

    # positive-count indicator among assayed entries; used later by the
    # fallback baseline median. Computed before counts are overwritten.
    pos_count = (counts > 0) & count_mask

    obs = np.where(count_mask, counts, 0.0)
    # round-024 repair (R1, minor): release the float64 view/copy of the
    # raw counts as early as possible; only `obs` is used downstream.
    del counts
    depth = obs.sum(axis=1)
    zero_row = depth <= 0.0
    abstain = (np.zeros((S, G), dtype=np.float32),
               np.zeros((S, G), dtype=bool))

    if not np.any(depth > 0):
        return abstain[0], abstain[1]  # all-zero input: abstain

    scale = float(np.median(depth[depth > 0]))
    norm = obs / np.where(depth > 0, depth, 1.0)[:, None] * scale
    del obs

    # Round-031 repair (experiment.json, parent seed 5783358a...): mu_fb is
    # hoisted above the reference branch so the empty-reference path can
    # reuse it as the self-baseline seed (mu_self0 = mu_fb). Its inputs
    # (pos_count, zero_row, norm) are all defined above the edit site and
    # `p` is NOT among them (p is derived later from windowed denominators
    # that depend on mu), so the hoist preserves its value bit-exactly.
    # Name discipline: this is the SINGLE computation site of mu_fb; the
    # full-domain fallback below consumes this same name and must never
    # recompute or mutate it (the trim writes mu_self/mu_self0, new names).
    # The (S,G) NaN-sentinel temporary is the same one the parent already
    # allocates at this statistic; it is released immediately.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        vals = np.where(pos_count & (~zero_row)[:, None], norm, np.nan)
        mu_fb = np.nanmedian(vals, axis=0)
    del vals
    mu_fb = np.where(np.isfinite(mu_fb) & (mu_fb > 0), mu_fb, 0.0)

    ref_idx = np.where(reference_mask & ~zero_row)[0]
    id_rank = _id_rank(gene_ids, G)
    groups = _chrom_groups(chroms, starts, ends, G, id_rank)

    if len(ref_idx) == 0:
        # --- EXPERIMENT round-031: inferred diploid self-baseline ---------
        # Replaces the parent's unconditional abstention when no
        # positive-depth supplied reference row exists. Mechanism: the
        # per-gene median of depth-normalized counts over positive-depth
        # rows (the hoisted mu_fb statistic, identical expression),
        # followed by ONE 25% contamination trim by row-median
        # |log2((norm+1)/(mu_self0+1))| distance and a recompute of the
        # median over retained rows. Identifiability limit (documented,
        # not resolved): if a coherent majority of rows shares one CNA
        # profile, mu_self tracks that profile and relative_cna flips
        # sign for the true diploid minority; the trim only breaks
        # contamination below ~25% of rows, not below the ~50%
        # mixture-identifiability limit. This is a correctness repair of
        # execution/coverage, not a statistical-improvement claim.
        mu_self0 = mu_fb
        usable0 = np.isfinite(mu_self0) & (mu_self0 > 0)

        # Trim score per row: median over usable genes (mu_self0 > 0,
        # restricted to pos_count & ~zero_row entries) of
        # |log2((norm+1)/(mu_self0+1))| -- plain log2 ratio with +1
        # floor, the _offset_clean convention, NOT the VST statistic
        # (which would be circular: p is defined only after mu).
        # ROW_CHUNK-bounded temporaries. Units: log2 of normalized
        # count ratio (both operands on the depth-normalized scale).
        scores = np.full(S, np.nan, dtype=np.float64)
        for r0 in range(0, S, ROW_CHUNK):
            r1 = min(r0 + ROW_CHUNK, S)
            m = pos_count[r0:r1] & usable0[None, :]
            with np.errstate(divide="ignore", invalid="ignore"):
                lg = np.abs(np.log2(
                    (norm[r0:r1] + 1.0) / (mu_self0[None, :] + 1.0)))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                sc = np.nanmedian(np.where(m, lg, np.nan), axis=1)
            scores[r0:r1] = sc
            del m, lg, sc

        # Drop rule: drop the top 25% of rows by finite score (rows with
        # score >= the 75th-percentile level); ties at the cut are broken
        # by ascending row index (stable argsort over the ascending-index
        # finite subset keeps the lower-indexed tied row). Guard: fewer
        # than 4 positive-depth scored rows (or S < 4) skips the trim.
        fin_idx = np.where(np.isfinite(scores))[0]
        keep = np.isfinite(scores)
        if S >= 4 and fin_idx.size >= 4:
            fv = scores[fin_idx]
            order = np.argsort(fv, kind="stable")
            k = int(np.floor(0.75 * fv.size))
            keep[fin_idx[order[k:]]] = False
            del fv, order
        del fin_idx

        # Diagnostic scalars captured BEFORE the masks/scores are
        # released: retained-row count and finite trim-score median/MAD.
        n_kept = int(keep.sum())
        sf = scores[np.isfinite(scores)]
        s_med = float(np.median(sf)) if sf.size else 0.0
        s_mad = (1.4826 * float(np.median(np.abs(sf - s_med)))
                 if sf.size else 0.0)
        del sf

        # Recompute mu_self once from the retained rows with the SAME
        # NaN-sentinel median expression and the SAME pos_count &
        # ~zero_row entry mask, restricted to retained rows. Column-
        # chunked so the temporary is bounded at (S, TRIM_COL_CHUNK),
        # not (retained_rows, G).
        sub = keep & ~zero_row
        mu_self = np.zeros(G, dtype=np.float64)
        for c0 in range(0, G, TRIM_COL_CHUNK):
            c1 = min(c0 + TRIM_COL_CHUNK, G)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                v = np.where(pos_count[:, c0:c1] & sub[:, None],
                             norm[:, c0:c1], np.nan)
                mu_self[c0:c1] = np.nanmedian(v, axis=0)
            del v
        del sub, keep, scores
        mu_self = np.where(np.isfinite(mu_self) & (mu_self > 0),
                           mu_self, 0.0)

        mu = mu_self
        usable = np.isfinite(mu) & (mu > 0)
        mu = np.where(usable, mu, 0.0)
        # Every downstream-consumed reference variable is defined on this
        # branch (empty by construction): the `if len(clean_m):` fallback
        # takes its coded else branch (norm_ref (0,G), call_ref (0,G)
        # bool); the noise model takes nref = 0 < 3 -> DEFAULT_SIGMA_REF;
        # _loo_null_calibration takes its documented n < 2 disabled path;
        # _gene_covariate_adjust takes its empty-ref early return. If the
        # retained set yields all-zero mu_self, the existing
        # den_pos.size == 0 abstention below fires (explicit abstention,
        # not a crash).
        clean_b = np.empty(0, dtype=np.int64)
        clean_m = np.empty(0, dtype=np.int64)

        # Diagnostic: intervention coverage of the inferred-baseline
        # branch (self-reported, NOT a qualification metric). Mechanism
        # id 3 = inferred diploid self-baseline with one 25% trim.
        # reference_count = rows retained for mu_self; genes = genes with
        # mu_self > 0; median/mad = median/MAD of the finite per-row
        # trim scores (log2 units); zero_genes = genes with mu_self == 0.
        print("[candidate] inferred self-baseline (no supplied "
              "references): rows_retained="
              f"{n_kept}/{S} genes_with_mu_self="
              f"{int(usable.sum())}/{G} trim_score_median={s_med:.4f} "
              f"trim_score_mad={s_mad:.4f}", file=sys.stderr)
        print('[bioalgo-diagnostic] {"stage":"baseline","mechanism_id":3,'
              f'"reference_count":{n_kept},'
              f'"genes":{int(usable.sum())},'
              f'"median":{s_med:.5f},"mad":{s_mad:.5f},'
              f'"zero_genes":{int(G - usable.sum())}}}', file=sys.stderr)
        del n_kept, s_med, s_mad

    else:
        # --- reference profiles (supplied-reference path, unchanged) ----
        clean_b = _offset_clean(norm, count_mask, ref_idx)   # baseline cleaning
        prof_b = _nanmean_cols(np.where(count_mask[clean_b], norm[clean_b], np.nan))
        prof_b = np.where(np.isfinite(prof_b), prof_b, 0.0)
        prof_all = _nanmean_cols(np.where(count_mask[ref_idx], norm[ref_idx], np.nan))
        prof_all = np.where(np.isfinite(prof_all), prof_all, 0.0)

        clean_m = _contam_clean(norm, count_mask, clean_b, prof_b, groups)
        if len(clean_m) >= 2:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                prof_m = np.nanmedian(
                    np.where(count_mask[clean_m], norm[clean_m], np.nan), axis=0)
            prof_m = np.where(np.isfinite(prof_m), prof_m, 0.0)
            prof_m2 = _nanmean_cols(np.where(count_mask[clean_m], norm[clean_m], np.nan))
            prof_m = np.where(prof_m > 0, prof_m,
                              np.where(np.isfinite(prof_m2) & (prof_m2 > 0), prof_m2, 0.0))
        else:
            prof_m = prof_b

        # mu: first positive candidate among arm-cleaned, baseline, all-refs.
        mu = np.where(prof_m > 0, prof_m,
                      np.where(prof_b > 0, prof_b,
                               np.where(prof_all > 0, prof_all, 0.0)))
        usable = np.isfinite(mu) & (mu > 0)
        mu = np.where(usable, mu, 0.0)

    half = WINDOW // 2
    rel = np.zeros((S, G), dtype=np.float64)
    var_num = np.zeros((S, G), dtype=np.float32)   # noise model only
    den_all = np.zeros((S, G), dtype=np.float32)
    nonempty = np.zeros((S, G), dtype=bool)

    for _, idx in groups.items():
        M = count_mask[:, idx] & usable[idx][None, :]
        x = np.where(M, norm[:, idx], 0.0)
        muq = mu[idx]
        # equal-weight pooled numerator/denominator at count scale
        num = _window_cumsum(x, half)
        den = _window_cumsum(np.where(M, muq[None, :], 0.0), half)
        # plug-in NB variance of the pooled numerator (Var[x] = x + d x^2,
        # SpaCNA code convention); used only for the noise model below.
        vn = _window_cumsum(np.where(M, x + DISP * x * x, 0.0), half)
        ho = _window_cumsum(M.astype(np.float64), half) > 0
        rel[:, idx] = num
        var_num[:, idx] = vn
        den_all[:, idx] = den
        nonempty[:, idx] = ho
        del M, x, num, den, vn, ho

    den_pos = den_all[den_all > 0]
    if den_pos.size == 0:
        return abstain[0], abstain[1]
    p = float(np.median(den_pos)) * PSEUDO_FRAC + 1e-6

    # Round-016 refine: depth-adaptive VST entry statistic. The transform is
    # applied to numerator and denominator separately before the ratio;
    # VST_SCALE=2 recovers the log2-ratio scale at high depth (vst(x) ~
    # log(2) + ln(x)/2), so the output stays log2 relative expression
    # while the delta-method variance gains the stabilizing factor
    # (den+p)/(den+p+1) that is strongest where expected depth is small.
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = VST_SCALE * (_vst(rel + p) - _vst(den_all + p)) / LN2
    rel = np.where(np.isfinite(rel), rel, 0.0)

    cand = nonempty & (den_all > 0)
    cand &= ~zero_row[:, None]
    cand &= count_mask & usable[None, :]

    # --- full-domain fallback (api-r004 coverage repair) ---------------------
    # Contract-legal maximal domain: every assayed entry in a positive-depth
    # row. Entries the preferred path drops receive the gene-level relative
    # expression against mu_eff (reference profile where positive, else the
    # per-gene median normalized expression over assayed, POSITIVE-count,
    # positive-depth spots). Observed zeros are excluded from that median so
    # masking an observed zero cannot perturb any estimate, while remaining
    # callable data themselves.
    call = count_mask & (~zero_row)[:, None]

    # mu_fb was hoisted above the reference branch (round-031 repair) so
    # the empty-reference self-baseline can reuse it; this is its only
    # consumer on the fallback path. It is NOT recomputed here: the name
    # discipline keeps the supplied-reference fallback bit-identical to
    # the parent (same inputs pos_count/zero_row/norm, single site).
    mu_eff = np.where(usable, mu, mu_fb)
    den_fb = np.maximum(mu_eff, p) + p
    # round-024 repair (R1): keep the cleaned-reference rows for the LOO
    # calibration as a SINGLE copy (fancy indexing already copies; the
    # previous np.array(..., copy=True) briefly held two full (nref, G)
    # float64 blocks).
    if len(clean_m):
        norm_ref = norm[clean_m]
        call_ref = count_mask[clean_m]
    else:
        norm_ref = np.zeros((0, G), dtype=np.float64)
        call_ref = np.zeros((0, G), dtype=bool)
    # Centering/noise medians use the PREFERRED (parent) basis `cand`, not
    # the expanded call set: this keeps them bit-identical to the parent
    # under any masking probe the parent was invariant to, while the output
    # domain still expands to the full assayed grid.
    need_fb = call & ~cand
    # round-024 repair (R1): the fallback statistic is computed in ROW
    # CHUNKS instead of materializing a full (S, G) float64 rel_fb plus its
    # ~S x G VST temporaries. The arithmetic per entry is element-wise and
    # identical to the previous whole-array expression
    #   rel_fb = VST_SCALE * (_vst(norm + p) - _vst(den_fb[None, :])) / LN2
    # followed by finite-zeroing, so the result is bit-identical; only the
    # temporaries are bounded at (ROW_CHUNK, G).
    for r0 in range(0, S, ROW_CHUNK):
        r1 = min(r0 + ROW_CHUNK, S)
        with np.errstate(divide="ignore", invalid="ignore"):
            # Round-016 refine: the fallback statistic receives the
            # identical VST treatment so both paths share one scale.
            blk = VST_SCALE * (_vst(norm[r0:r1] + p)
                               - _vst(den_fb[None, :])) / LN2
        blk = np.where(np.isfinite(blk), blk, 0.0)
        m = need_fb[r0:r1]
        if m.any():
            view = rel[r0:r1]           # basic slicing -> view
            view[m] = blk[m]
        del blk, m
    del norm, mu_fb, mu_eff, den_fb, need_fb

    # --- noise model ---------------------------------------------------------
    nref = len(clean_m)
    if nref >= 3:
        rr = np.where(cand[clean_m], rel[clean_m], np.nan)
        med = _nanmedian_cols(rr)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mad = np.nanmedian(np.abs(rr - med[None, :]), axis=0)
        sig_ref = 1.4826 * mad
        sig_ref = np.where(np.isfinite(sig_ref) & (sig_ref > 0.02), sig_ref,
                           DEFAULT_SIGMA_REF)
    else:
        sig_ref = np.full(G, DEFAULT_SIGMA_REF)

    # Plug-in Poisson/NB sampling noise of the VST windowed pooled estimator
    # (round-016 refine): delta method on vst, whose derivative is
    # f'(x) = 1/(2*sqrt(x)*sqrt(x+1)):
    #   sig_pois = VST_SCALE * sqrt(Var[num]) * f'(den+p) / ln2
    #            = sqrt(Var[num]) / (ln2 * sqrt((den+p)*(den+p+1))).
    # Relative to the raw-statistic noise sqrt(Var)/(ln2*(den+p)) this
    # multiplies by (den+p)/(den+p+1) <= 1: unchanged at high depth,
    # strongly reduced for near-zero expected window counts. Fallback
    # entries whose window was empty (var_num == 0) keep sig_pois = 0 (and
    # sig_ref via sig_eff below).
    with np.errstate(divide="ignore", invalid="ignore"):
        sig_pois = VST_SCALE * np.sqrt(
            np.maximum(var_num, 0.0).astype(np.float64)) \
            * _vst_deriv(den_all + p) / LN2
    sig_pois = np.where(np.isfinite(sig_pois) & (sig_pois > 0), sig_pois, 0.0)
    del var_num
    # round-025: den_all (windowed pooled expected count, the entry's
    # effective depth) is retained for the null shrinkage / gate below.
    sig_eff = np.sqrt(sig_ref[None, :] ** 2 + sig_pois ** 2)

    # --- per-spot UNBOUNDED centering (round-002 refine) --------------------
    # Full log-domain alignment of each spot's effective depth/scale factor
    # against the reference profile (CopyKAT's x - mean(x) convention;
    # median variant for robustness when <50% of the genome is altered).
    # The median is computed on the preferred (windowed, usable-gene) basis
    # `cand` exactly as in the parent, so every invariance property the
    # parent had is preserved; only the subtraction is no longer clipped.
    # The arm-median fallback entries were patched in before this point and
    # inherit the same unbounded shift, so no residual genome-wide offset
    # survives on either path.
    masked = np.where(cand, rel, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        spot_med = np.nanmedian(masked, axis=1)
    spot_med = np.where(np.isfinite(spot_med), spot_med, 0.0)
    del masked, cand, nonempty

    # Diagnostic (experiment round-002): pre-centering per-spot median
    # distribution, so the genome-wide offset magnitude is directly
    # measurable from stderr. ~1 log2 in null worlds supports the offset
    # hypothesis; ~0 with persistent null RMSE falsifies it.
    fin = spot_med[np.isfinite(spot_med)]
    if fin.size:
        med_fin = float(np.median(fin))
        print("[candidate] pre-centering per-spot median: "
              f"n={int(fin.size)} median={med_fin:+.4f} "
              f"mean={float(fin.mean()):+.4f} "
              f"mad={1.4826 * float(np.median(np.abs(fin - med_fin))):.4f} "
              f"min={float(fin.min()):+.4f} max={float(fin.max()):+.4f} "
              f"frac_abs_gt_0.25="
              f"{float(np.mean(np.abs(fin) > 0.25)):.4f}",
              file=sys.stderr)
    rel = rel - spot_med[:, None]

    # --- round-023: leave-one-reference-out null calibration ---------------
    # (1) out-of-sample LOO residual-median offset replaces the in-sample
    #     cleaned-reference residual structure for per-gene/per-arm
    #     re-centering (removes the systematic negative bias in the
    #     reference denominator that suppresses gain-side scores);
    # (2) null-quantile band + per-arm lam floors replace any fixed
    #     metric-derived band, so on null-like dispersion the effective
    #     noise floor sits below the frozen 0.25 calling threshold.
    # Bounded: <= MAX_LOO_FOLDS folds, no per-fold PC refits (the
    # round-019 timeout cause); canonical-order scatter keeps gene
    # permutation equivariance bit-exact.
    off, band, lam_null, sig_floor, ldiag = _loo_null_calibration(
        norm_ref, call_ref, groups, usable, mu, p, half)
    del norm_ref, call_ref
    rel = rel - off[None, :]
    # LOO null scale as a floor on the between-reference noise used by
    # the variance-adaptive smoothing weight (partial blend).
    sig_eff = np.sqrt(np.maximum(sig_ref[None, :], sig_floor[None, :]) ** 2
                      + sig_pois ** 2)
    print("[candidate] LOO null calibration: folds="
          f"{ldiag.get('folds', 0)} arms={ldiag.get('arms', 0)} "
          f"offset_median={ldiag.get('offset_median', 0.0):+.5f} "
          f"band_median={ldiag.get('band_median', 0.0):.4f} "
          f"lam_median={ldiag.get('lam_median', 0.0):.4f} "
          f"defaulted_genes={ldiag.get('defaulted_genes', 0)}"
          + (f" ({ldiag['reason']})" if "reason" in ldiag else ""),
          file=sys.stderr)

    # --- EXPERIMENT (parent seed 8f187e74): depth-anchored noise ----------
    # den_all[r,g] is the windowed shared-profile expectation in
    # normalized units (each row of `norm` sums to ~scale); A[r,g] =
    # den_all[r,g] * depth[r] / scale is the same expectation in row r's
    # ABSOLUTE expected window count. The parent's sig_pois is built from
    # var_num (plug-in windowed variance of depth-NORMALIZED values) and
    # den_all, both of which are invariant to per-row library depth, so
    # the prior ramp steepenings never delivered a depth-targeted
    # intervention. Hand-worked counterfactuals (masks and the shared
    # reference profile held fixed):
    #   (1) scale ONE non-reference row's observed counts by c:
    #       depth[r] -> c*depth[r]; x = obs/depth*scale is unchanged, so
    #       var_num, den_all and sig_pois are unchanged; A scales by c and
    #       the unit-conversion factor (scale/depth)^2 scales by 1/c^2, so
    #       var_abs = (scale/depth)^2 * A * (1+DISP*A) rises as c falls
    #       -> sig_abs rises -> sig_pois_eff rises.
    #   (2) uniformly dilute ALL observed counts (incl. references) by c:
    #       scale -> c*scale, depth -> c*depth (scale/depth unchanged),
    #       den_all and p scale by c, A scales by c; var_abs scales by c
    #       while f'(den_all+p)^2 scales by 1/c^2, so sig_abs rises as
    #       1/sqrt(c) -> global low-depth inputs are also detected.
    #   (3) equal masks and equal depth across rows: A is constant in r,
    #       sig_abs is a per-gene constant; max() with sig_pois is then a
    #       uniform floor and no per-row differentiation is invented.
    # Rows with depth >= scale have (scale/depth)^2*A*(1+DISP*A) ~
    # den_all*(1+...) <= var_num's plug-in scale, so sig_pois_eff equals
    # sig_pois there (raise-only semantics). sig_pois is OVERWRITTEN in
    # place by sig_pois_eff = max(sig_pois, sig_abs) (row-chunked; no new
    # full-size float array), so exactly the two registered consumers see
    # the raised noise: the _depth_shrink weights/ramp below and the
    # smoothing protection gate. sig_eff (smoothing weight, soft
    # thresholds) keeps the parent's sig_pois contribution, leaving the
    # negative-control amplitude paths untouched.
    dpos = depth[depth > 0]
    d_med = float(np.median(dpos)) if dpos.size else 0.0
    low_row = (depth > 0) & (depth < d_med)
    depth_ratio = np.where(depth > 0, depth / scale, 0.0)       # depth/scale
    sod = np.where(depth > 0, scale / np.where(depth > 0, depth, 1.0), 0.0)
    anc = {"entries": 0, "raised": 0,
           "ratio_low_sum": 0.0, "ratio_low_n": 0,
           "ratio_high_sum": 0.0, "ratio_high_n": 0}
    with np.errstate(divide="ignore", invalid="ignore"):
        for r0 in range(0, S, ABS_CHUNK):
            r1 = min(r0 + ABS_CHUNK, S)
            dn = den_all[r0:r1]
            A = dn.astype(np.float64) * depth_ratio[r0:r1, None]
            var_abs = (sod[r0:r1] ** 2)[:, None] * A * (1.0 + DISP * A)
            sa = VST_SCALE * np.sqrt(np.maximum(var_abs, 0.0)) \
                * _vst_deriv(dn + p) / LN2
            sa = np.where(np.isfinite(sa) & (sa > 0), sa, 0.0)
            del A, var_abs, dn
            blk = sig_pois[r0:r1]                 # view (basic slicing)
            m = call[r0:r1] & (blk > 0)
            if m.any():
                anc["entries"] += int(m.sum())
                anc["raised"] += int((m & (sa > blk)).sum())
                rr = np.where(blk > 0,
                              np.maximum(blk, sa)
                              / np.where(blk > 0, blk, 1.0), 1.0)
                lo = m & low_row[r0:r1, None]
                hi = m & ~low_row[r0:r1, None]
                anc["ratio_low_sum"] += float(rr[lo].sum())
                anc["ratio_low_n"] += int(lo.sum())
                anc["ratio_high_sum"] += float(rr[hi].sum())
                anc["ratio_high_n"] += int(hi.sum())
                del rr, lo, hi
            np.maximum(blk, sa, out=blk)          # sig_pois := sig_pois_eff
            del blk, sa, m
    rlo = (anc["ratio_low_sum"] / anc["ratio_low_n"]) \
        if anc["ratio_low_n"] else 1.0
    rhi = (anc["ratio_high_sum"] / anc["ratio_high_n"]) \
        if anc["ratio_high_n"] else 1.0
    print("[candidate] depth-anchored noise (sig_pois_eff): callable="
          f"{anc['entries']} raised={anc['raised']} "
          f"mean_eff/orig_below_median_depth={rlo:.4f} "
          f"mean_eff/orig_above_median_depth={rhi:.4f} "
          f"(A=den_all*depth/scale, NB var converted by (scale/depth)^2, "
          f"Z_GATE={Z_GATE})", file=sys.stderr)

    # --- depth-dependent shrinkage toward the arm median (round-016) -------
    # Low expected window depth -> large sig_pois -> the entry is pulled
    # toward its spot's chromosome-arm median (base weight floor
    # 1-DEPTH_CAP = 50%). With the round-001 refine, the ramp-eased
    # per-row cap ceiling reaches 0.85, so for the lowest-effective-depth
    # rows the pull may reach 85 percent of an entry's deviation:
    # sub-arm focal events in those rows can be attenuated by nearly that
    # much (focal attenuation risk), while arm-level CNA is preserved by
    # construction (the arm median moves with the arm). Placed BEFORE the
    # gene-covariate adjustment so the noisy low-depth reference-row
    # structure is dampened before entering the PC basis.
    rel, ddiag = _depth_shrink(rel, call, sig_pois, groups)
    print("[candidate] depth shrinkage: callable_entries="
          f"{ddiag['entries']} mean_own_weight="
          f"{ddiag['mean_own_weight']:.4f} entries_pulled="
          f"{ddiag['entries_pulled']} (tau={DEPTH_TAU}, cap={DEPTH_CAP})",
          file=sys.stderr)
    # Structured diagnostic for the shrinkage stage as actually executed
    # (now on the depth-anchored sig_pois_eff; self-reported, NOT a
    # qualification metric).
    print('[bioalgo-diagnostic] {"stage":"shrinkage","entries":'
          f'{ddiag["entries"]},"entries_pulled":{ddiag["entries_pulled"]},'
          f'"mean_own_weight":{ddiag["mean_own_weight"]:.5f},'
          f'"tau":{DEPTH_TAU},"cap":{DEPTH_CAP}}}', file=sys.stderr)
    # Experiment diagnostics (self-reported; NOT qualification metrics):
    # intervention coverage of the continuous low-depth steepening and the
    # per-row weight deltas versus the parent schedule, split by effective
    # depth. branch_coverage: rows entering the steepened part of the
    # schedule (ramp > 0) / eligible rows with a finite row-noise estimate.
    print("[candidate] depth-steepening: rows_selected="
          f"{ddiag['rows_selected']}/{ddiag['rows_total']} "
          f"rows_weight_changed_gt_1e-3={ddiag['rows_weight_changed_gt_1e-3']}"
          f" mean_dw_below_median_depth="
          f"{ddiag['mean_dw_below_median_depth']:.5f} "
          f"mean_dw_above_median_depth="
          f"{ddiag['mean_dw_above_median_depth']:.5f} "
          f"(gamma={DEPTH_STEEP_GAMMA}, cap_max={DEPTH_STEEP_CAP_MAX})",
          file=sys.stderr)
    print('[bioalgo-diagnostic] {"stage":"branch_coverage","selected":'
          f'{ddiag["rows_selected"]},"eligible":{ddiag["rows_total"]},'
          f'"reference_depth":{ddiag["ramp_mean_selected"]:.5f},'
          f'"depth_fraction":'
          f'{(ddiag["rows_selected"] / ddiag["rows_total"]) if ddiag["rows_total"] else 0.0:.5f}'
          '}', file=sys.stderr)
    print('[bioalgo-diagnostic] {"stage":"branch_applied","selected":'
          f'{ddiag["rows_selected"]},"entries":{ddiag["sel_entries"]},'
          f'"mean_own_weight":{ddiag["sel_mean_own_weight"]:.5f},'
          f'"scale_mean":{ddiag["cap_mean_selected"]:.5f},'
          f'"scale_min":{min(float(DEPTH_CAP), ddiag["cap_mean_selected"]):.5f}'
          '}', file=sys.stderr)

    # --- gene-level covariate adjustment (round-015 refine) ------------------
    # Partial PC regression of the centered log2 profile on the reference
    # per-gene deviation structure, BEFORE smoothing. Targets the
    # negative-control breach (gene-correlated residual structure) while
    # leaving every other round-013 mechanic untouched. Canonical column
    # order is used internally, so gene/tied-coordinate permutation
    # equivariance is bit-exact.
    rel, gdiag = _gene_covariate_adjust(rel, call, clean_m, groups, usable)
    print("[candidate] gene-covariate adjustment: directions="
          f"{gdiag.get('directions', 0)} retained_genes="
          f"{gdiag.get('genes', 0)} mean_abs_removed="
          f"{gdiag.get('mean_abs_removed', 0.0):.5f} "
          f"(k_max={PC_K}, shrink={GENE_SHRINK}, "
          f"min_ref_pc={MIN_REF_PC})", file=sys.stderr)

    # --- variance-adaptive per-chromosome smoothing (round-012 refine) ------
    # Mechanism: CopyKAT's advantage in the parent's failing negative
    # controls is attributed (inspected copykat.R#L80-L162, source_sha256
    # f55d24258ab7d6fc1ee576ea1d1e316e48d73e7c7fcd4cbf0410964ff93f18fa)
    # to its dlm smoothing; the parent emits an unsmoothed per-bin log2
    # ratio whose Var ~ 1/den blows the null-world ceilings (measured RMSE
    # 0.7174-1.0011 vs 0.2; altered fraction 0.4516-0.5581 vs 0.1). Each
    # callable entry is shrunk toward the run mean of its callable genomic
    # neighborhood with weight tau^2/(tau^2+sig_eff^2): high-variance
    # (low-depth) windows are pulled harder toward the local run mean,
    # while low-noise windows keep more of their own value. Piecewise-
    # constant CNA signal is preserved in segment interiors; only
    # boundaries are smeared. Pseudocount constants are untouched.
    # Round-023 band exemption (symmetric in sign): entries already
    # outside the null-quantile band are protected from the run-mean
    # shrinkage so their amplitude -- gain or loss alike -- is preserved.
    # --- EXPERIMENT (parent seed 8f187e74): noise-standardized gate -------
    # Parent gate: protect = |rel| > band (magnitude-only). New gate: an
    # entry keeps its smoothing exemption only if the excursion ALSO
    # exceeds Z_GATE sampling standard deviations of the depth-anchored
    # noise sig_pois_eff, so magnitude excursions that are within sampling
    # noise of their own absolute depth are smoothed (denoised) instead of
    # protected, while true alterations (large |rel| relative to their own
    # sampling noise) keep their amplitude.
    if band is not None:
        protect = np.zeros((S, G), dtype=bool)
        t2s = float(SMOOTH_TAU) * float(SMOOTH_TAU)
        z_parts = []               # z-scores of band-passing entries (capped)
        n_elig = 0                 # entries passing the parent magnitude gate
        n_kept = 0                 # still protected under the new gate
        dw_sum = 0.0
        dw_n = 0
        with np.errstate(divide="ignore", invalid="ignore"):
            for r0 in range(0, S, ABS_CHUNK):
                r1 = min(r0 + ABS_CHUNK, S)
                a = np.abs(rel[r0:r1])
                old = call[r0:r1] & (a > band[None, :])
                z = a / np.maximum(sig_pois[r0:r1], 1e-12)
                new = old & (z > Z_GATE)
                protect[r0:r1] = new
                flip = old & ~new
                if old.any():
                    if sum(zp.size for zp in z_parts) < Z_CAP:
                        z_parts.append(z[old])
                    n_elig += int(old.sum())
                    n_kept += int(new.sum())
                    if flip.any():
                        s2 = sig_eff[r0:r1].astype(np.float64) ** 2
                        w = t2s / (t2s + s2)
                        dw_sum += float((1.0 - w[flip]).sum())
                        dw_n += int(flip.sum())
                        del s2, w
                del a, old, z, new, flip
        if z_parts:
            za = np.concatenate(z_parts)
            zmin = float(np.min(za))
            zmed = float(np.median(za))
            zmax = float(np.max(za))
            del za
        else:
            zmin = zmed = zmax = 0.0
        del z_parts
        mac = (dw_sum / dw_n) if dw_n else 0.0
        print("[candidate] protection gate: band_passing="
              f"{n_elig} still_protected={n_kept} protection_removed="
              f"{n_elig - n_kept} z(|rel|/sig_pois_eff) min/med/max="
              f"{zmin:.3f}/{zmed:.3f}/{zmax:.3f} "
              f"mean_own_weight_drop_removed={mac:.4f} (Z_GATE={Z_GATE})",
              file=sys.stderr)
        print('[bioalgo-diagnostic] {"stage":"intervention","selected":'
              f'{n_kept},"eligible":{n_elig},"changed":{n_elig - n_kept},'
              f'"statistic_min":{zmin:.5f},"statistic_median":{zmed:.5f},'
              f'"statistic_max":{zmax:.5f},"threshold":{float(Z_GATE)},'
              f'"mean_absolute_change":{mac:.5f}}}', file=sys.stderr)
    else:
        protect = None
    rel, wsum, kk = _smooth_profile(rel, call, sig_eff, groups,
                                     SMOOTH_HALF, SMOOTH_TAU, protect)
    if kk.size:
        print("[candidate] smoothing: callable_entries="
              f"{int(kk.size)} mean_weight_on_own_value="
              f"{wsum / kk.size:.4f} median_callable_neighbors="
              f"{float(np.median(kk)):.1f} (half={SMOOTH_HALF}, "
              f"tau={SMOOTH_TAU})", file=sys.stderr)

    # --- capped soft-threshold shrinkage -------------------------------------
    lam = np.clip(LAMBDA_FACTOR * sig_eff, 0.0, LAMBDA_CAP)
    del sig_eff
    rel = np.sign(rel) * np.maximum(np.abs(rel) - lam, 0.0)
    del lam

    # --- round-023 null-band soft threshold (symmetric, data-derived) ------
    # Extra per-gene (arm-median) soft threshold applied ONLY inside the
    # null-quantile band; entries outside the band keep their value so
    # true alterations above the noise floor are not compressed. The band
    # and the lam floor are upper quantiles of the LOO reference null
    # distribution, not the metric-directed fixed band of round-022.
    if band is not None:
        a = np.abs(rel)
        inb = a < band[None, :]
        l = np.minimum(lam_null[None, :], a)
        rel = np.where(inb, np.sign(rel) * (a - l), rel)
        del a, inb, l

    # --- round-025: LOO-calibrated null shrinkage + information gate --------
    # (1) Effective-depth / reference-support gate (rejection before calling):
    #     an entry is uncallable when its windowed effective depth (den + p)
    #     falls below GATE_FLOOR_FRAC times the per-gene GATE_DEPTH_Q
    #     quantile of the cleaned-reference windowed depth. Genes with no
    #     positive reference depth are never gated. A hard cap
    #     GATE_MAX_FRAC bounds the gated fraction of otherwise-callable
    #     entries (most extreme by effective depth; ties broken by
    #     canonical gene order, so permutation equivariance is exact), so
    #     full coverage stays >= 1 - GATE_MAX_FRAC >= 0.95 by construction.
    # (2) One-parameter null shrinkage toward copy-neutral (0 after
    #     centering): every remaining callable entry is scaled by
    #         w = NSHRINK_TAU^2 / (NSHRINK_TAU^2 + s^2),
    #         s^2 = band_g^2 * clip(D_REF / (den + p), 1, RATIO_CAP),
    #     where band_g is the round-023 LOO null-quantile band (per gene;
    #     DEFAULT_BAND when the LOO is disabled) and D_REF is the median
    #     windowed depth over the cleaned reference rows -- the depth at
    #     which that band was measured. Strength therefore INCREASES in
    #     the LOO-estimated null scale and DECREASES in effective depth,
    #     exactly as the round-025 hypothesis requires, with a single
    #     calibration parameter NSHRINK_TAU reusing the pre-existing
    #     SMOOTH_TAU signal-prior scale (no new evaluation-facing
    #     constant). The shrinkage is sign-symmetric (gains and losses
    #     treated identically) and applies the SAME w to signal and noise
    #     at an entry, so rank/Pearson structure is approximately
    #     preserved while null-world amplitude (RMSE, altered fraction)
    #     is suppressed. Both stages are computed in ROW_CHUNK row blocks
    #     (no extra full float64 (S, G) temporaries) and use only
    #     per-column statistics (medians/quantiles, order-independent),
    #     so gene-permutation equivariance (including tied coordinates)
    #     and masked-count invariance remain exact.
    if band is not None:
        band_g = np.asarray(band, dtype=np.float64)
    else:
        band_g = np.full(G, DEFAULT_BAND, dtype=np.float64)

    # Reference depth scale and per-gene reference depth quantile.
    if nref:
        # bound the (rows, G) temporaries exactly like the LOO fold cap
        if nref > MAX_LOO_FOLDS:
            grows = np.unique(np.linspace(0, nref - 1,
                                          MAX_LOO_FOLDS).astype(np.int64))
        else:
            grows = np.arange(nref, dtype=np.int64)
        gref = clean_m[grows]
        dref_mat = den_all[gref]                     # (<=400, G) copy
        mref = count_mask[gref] & (dref_mat > 0)
        vals = dref_mat[mref]
        D_REF = float(np.median(vals)) if vals.size else 0.0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            d_rq = np.nanquantile(np.where(mref, dref_mat, np.nan),
                                  GATE_DEPTH_Q, axis=0)
        del dref_mat, mref, vals
    else:
        D_REF = 0.0
        d_rq = np.full(G, np.nan)
    if not (D_REF > 0):
        D_REF = float(np.median(den_pos)) if den_pos.size else 0.0

    gated = 0
    if np.any(np.isfinite(d_rq) & (np.nan_to_num(d_rq) > 0)):
        floor = np.where(np.isfinite(d_rq) & (d_rq > 0),
                         GATE_FLOOR_FRAC * np.nan_to_num(d_rq,
                                                         nan=0.0,
                                                         posinf=0.0),
                         np.inf)
        below = call & ((den_all + np.float32(p)) < floor[None, :])
        n_below = int(below.sum())
        max_gate = int(np.floor(GATE_MAX_FRAC * float(call.sum())))
        if n_below > max_gate and n_below > 0:
            # Keep only the max_gate most information-poor entries; ties
            # broken by canonical gene order (permutation-equivariant).
            if groups:
                canon = np.concatenate([np.asarray(i, dtype=np.int64)
                                        for _, i in groups.items()])
            else:
                canon = np.arange(G, dtype=np.int64)
            canon_rank = np.empty(G, dtype=np.int64)
            canon_rank[canon] = np.arange(G)
            bi = np.where(below)
            dv = den_all[bi].astype(np.float64)
            order = np.lexsort((canon_rank[bi[1]], dv))
            sel = order[:max(0, max_gate)]
            new_below = np.zeros_like(below)
            new_below[bi[0][sel], bi[1][sel]] = True
            below = new_below
            n_below = int(below.sum())
        call = call & ~below
        gated = n_below
    del d_rq

    # Null shrinkage toward copy-neutral, chunked over rows.
    w_mean = 1.0
    if D_REF > 0:
        t2 = float(NSHRINK_TAU) * float(NSHRINK_TAU)
        wsum = 0.0
        wcnt = 0
        for r0 in range(0, S, ROW_CHUNK):
            r1 = min(r0 + ROW_CHUNK, S)
            with np.errstate(divide="ignore", invalid="ignore"):
                d = den_all[r0:r1].astype(np.float64) + p
                ratio = D_REF / np.where(d > 0, d, 1.0)
                ratio = np.where(d > 0, np.clip(ratio, 1.0,
                                                NSHRINK_RATIO_CAP),
                                 NSHRINK_RATIO_CAP)
                s2 = (band_g[None, :] ** 2) * ratio
                w = t2 / (t2 + s2)
            m = call[r0:r1]
            rel[r0:r1] = np.where(m, w * rel[r0:r1], rel[r0:r1])
            if m.any():
                wsum += float(w[m].sum())
                wcnt += int(m.sum())
            del d, ratio, s2, w, m
        w_mean = (wsum / wcnt) if wcnt else 1.0
    del den_all, den_pos
    print("[candidate] round-025 gate+shrink: gated_entries="
          f"{gated} (cap {GATE_MAX_FRAC:.0%} of callable, floor="
          f"{GATE_FLOOR_FRAC} x q{GATE_DEPTH_Q} ref windowed depth) "
          f"null-shrink mean_weight_on_own_value={w_mean:.4f} "
          f"(tau={NSHRINK_TAU}, D_REF={D_REF:.4g})", file=sys.stderr)

    call = call & np.isfinite(rel)
    rel = np.where(call, np.clip(rel, -8.0, 8.0), 0.0)
    return rel.astype(np.float32), call


def _write_abstention(path, shape):
    """Write the valid all-False abstention npz (shapes equal to `shape`)."""
    np.savez_compressed(
        path,
        relative_cna=np.zeros(shape, dtype=np.float32),
        callable_mask=np.zeros(shape, dtype=bool))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args(argv)
    d = np.load(args.input, allow_pickle=False)
    for k in ("counts", "reference_mask", "count_mask"):
        if k not in d.files:
            print(f"missing {k}", file=sys.stderr)
            return 2
    try:
        counts = np.asarray(d["counts"])
    except Exception as ex:
        # counts itself unreadable (e.g. object dtype under
        # allow_pickle=False): no shape is determinable, so no valid
        # abstention npz can be written (documented in design.md).
        print(f"input rejected: counts unreadable under allow_pickle=False: "
              f"{ex}", file=sys.stderr)
        return 2
    if counts.ndim != 2:
        # Shape undeterminable as a 2-D (spots, genes) grid: no valid
        # abstention npz can be written (documented in design.md).
        print("counts must be 2-D", file=sys.stderr)
        return 2

    # Bin-axis resolution (mandatory bin output contract): the host
    # supplies gene_to_bin / bin_ids derived only from genomic coordinates
    # and opaque unique IDs. The abstention shape is (spots, B) whenever B
    # is resolvable from the input; otherwise the gene grid is used and the
    # limitation is diagnosed (no bin axis can be fabricated).
    out_shape = counts.shape
    # Round-030 repair (blocker B-gene-to-bin-nameerror): the nested
    # _abstain_and_fail definition previously sat BELOW the gene_to_bin
    # / B_axis checks, so those early rejection paths raised NameError
    # before the function existed (no output file at all). The helper is
    # now defined before its first call; the (mutable) abstention shape
    # is carried in a holder because out_shape is only resolved later.
    shape_holder = [out_shape]

    def _abstain_and_fail(msg):
        # Round-027 repair (blockers B2 + R2 defect class): every
        # rejection from here on knows counts.shape, so it writes the
        # valid all-False abstention npz (relative_cna float32,
        # callable_mask bool, shapes equal to the resolved bin grid)
        # before returning nonzero -- never exit-with-no-output.
        print(msg, file=sys.stderr)
        try:
            shp = shape_holder[0]
            _write_abstention(args.output, shp)
            print(f"wrote abstention {args.output}: callable 0/"
                  f"{int(np.prod(shp))}", file=sys.stderr)
        except Exception as wex:
            print(f"could not write abstention output: {wex}",
                  file=sys.stderr)
        return 2

    try:
        gene_to_bin = (np.asarray(d["gene_to_bin"]).ravel()
                       if "gene_to_bin" in d.files else None)
        B_axes = 0
        if "bin_ids" in d.files:
            B_axes = int(np.asarray(d["bin_ids"]).ravel().size)
        if gene_to_bin is not None:
            if gene_to_bin.size != counts.shape[1]:
                return _abstain_and_fail(
                    "input rejected: gene_to_bin length must equal genes")
            if gene_to_bin.size:
                B_axes = max(B_axes, int(gene_to_bin.max()) + 1)
        if B_axes > 0:
            out_shape = (counts.shape[0], B_axes)
            shape_holder[0] = out_shape
    except (ValueError, TypeError) as ex:
        return _abstain_and_fail(
            f"input rejected: bin axes unreadable: {ex}")

    try:
        cm = np.asarray(d["count_mask"])
    except Exception as ex:
        return _abstain_and_fail(
            f"input rejected: count_mask unreadable under "
            f"allow_pickle=False: {ex}")
    if cm.shape != counts.shape:
        # count_mask polarity is contract-fixed; a shape mismatch is a hard
        # error, never a silent all-True fallback. Round-027 repair (B2):
        # the abstention npz IS written before the nonzero exit.
        return _abstain_and_fail(
            "input rejected: count_mask shape must equal counts shape")
    # Round-027 repair (R2): ALL remaining npz key accesses happen inside
    # this try block, so an object-dtype entry (np.load with
    # allow_pickle=False raises on access) yields the abstention npz plus
    # a stderr diagnostic instead of an uncaught traceback with no output.
    try:
        chroms = d["chromosomes"] if "chromosomes" in d.files else None
        starts = d["starts"] if "starts" in d.files else None
        ends = d["ends"] if "ends" in d.files else None
        gene_ids = d["gene_ids"] if "gene_ids" in d.files else None
        reference_mask = d["reference_mask"]
        rel, call = estimate_relative_cna(
            counts, reference_mask, cm,
            chroms, starts, ends, gene_ids,
            gene_to_bin)
    except (ValueError, TypeError) as ex:
        # Round-026 repair (R2): a rejected input still yields a VALID
        # all-False abstention output file (shapes equal to counts), plus
        # a stderr diagnostic and a nonzero exit code -- never exit 2
        # with no output at all. TypeError is also caught (exotic dtype
        # coercions, e.g. string arrays coerced to bool).
        return _abstain_and_fail(f"input rejected: {ex}")
    # Round-029 repair (round-028 recommendation R4): output invariants
    # enforced by explicit if-checks (asserts vanish under `python -O`);
    # a violation routes to the abstention path instead of silently
    # writing a malformed npz.
    # Round-030 repair (recommendation R-binids-without-mapping): when
    # gene_to_bin is ABSENT, the estimator builds its own deterministic
    # 25-gene-per-chromosome fallback axis whose bin count generally
    # differs from a bin_ids-only B_axes. Rejecting that output against
    # the bin_ids shape caused total abstention on well-formed input;
    # the estimator's own resolved axis is authoritative in that case,
    # and a stderr diagnostic is emitted instead. Pre-estimator
    # rejections in that case abstain on the gene grid (documented
    # limitation: no host mapping exists to resolve B earlier).
    if gene_to_bin is None:
        print("[candidate] gene_to_bin absent: using estimator fallback "
              "bin axis of shape " + str(rel.shape), file=sys.stderr)
        out_shape = rel.shape
        shape_holder[0] = out_shape
    if rel.shape != out_shape or call.shape != out_shape:
        return _abstain_and_fail(
            "internal error: output shapes do not equal the bin grid shape")
    if not np.all(np.isfinite(rel)):
        return _abstain_and_fail(
            "internal error: non-finite relative_cna entries")
    payload = {"relative_cna": rel.astype(np.float32),
               "callable_mask": call.astype(bool)}
    np.savez_compressed(args.output, **payload)
    print(f"wrote {args.output}: callable {int(call.sum())}/{call.size}",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
