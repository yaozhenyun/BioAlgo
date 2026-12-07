# round-002: chromosome-arm segment-consistency blend

## Identity / context
- Parent: `round-001` (controller SHA256
  `6aeeec5fddf3617d65a8d08dfc890e24f03d3e75835568393afe422de3b572dd`), measured
  real Gain_AUC 0.6394403701763576 / Loss_AUC 0.6994055679890522 /
  Macro_AUC 0.6694229690827049 / PCC 0.22636254598489686 vs CopyKAT
  Macro_AUC 0.7027628722908039; its row-scale mechanism was a measured real-AUC
  no-op (paired deltas < 0.001 in magnitude), motivating a segment-level
  (estimator) mechanism instead of another scalar tune.
- This candidate implements exactly the approved `experiment.json` refine
  action: one new mechanism, inserted before the final isfinite+clip gate.

## Mechanism (what changed, where)
Single edit site in `estimate_relative_cna` in `candidate.py`, immediately
before the final gate `call = call & np.isfinite(rel); rel = np.where(call,
np.clip(rel, -8.0, 8.0), 0.0)` (parent lines 2043-2046; review R1's corrected
citations are adopted — the proposal's "1807 / 1943-1949 / ~2047" were offset).

Operands at the edit site (all pre-existing, defined earlier in the function):
- `rel`: (S, G) float64 smoothed, centered, soft-thresholded (parent lines
  1921-1927), round-025 null-shrunk, round-026 row-scaled log2-relative
  statistic. Rows = spots, columns = genes (verified against `call` and the
  per-gene `band_g` construction).
- `call`: (S, G) bool callability mask; False for count_mask-missing entries
  and gated entries.
- `band_g`: (G,) per-gene LOO null band (log2 units; DEFAULT_BAND fallback),
  single definition site at the round-026 snapshot (parent ~1820).
- `groups`: chromosome -> canonically ordered gene index array; arms come from
  the existing `_arm_index_lists` (two halves per chromosome, min size 5).

New per-(row, arm) statistics, pooled over the arm's **called and finite**
entries only (axis = genes):
- `m_a(r)` = mean of `rel[r, arm]` over called finite arm entries (log2 units);
  0 with the blend skipped if the arm has zero such entries (empty-denominator
  fallback per the plan).
- `f_a(r)` = fraction of called finite arm entries with `|rel| > band_g`
  (dimensionless). **R2 resolution**: the denominator is CALLED arm entries,
  not all arm entries; NaN / uncalled / count_mask-missing entries are excluded
  from numerator and denominator. This matches the `m_a` denominator and is the
  stronger-blend variant; it is stated here as the binding specification.
- `w = 1 / (1 + f_a)` in (0.5, 1]; per-entry output

      out = w * rel + (1 - w) * sign(m_a) * min(|m_a|, 8)

  `w` multiplies the entry's own calibrated value; `(1 - w) = f_a/(1+f_a)`
  multiplies the arm-mean direction-matched value, so increasing `f_a`
  increases pull toward the arm consensus. Called entries with non-finite
  `rel` are excluded from the arm statistics and keep their value (they are
  zeroed by the final gate regardless), so no NaN spreads within an arm and
  coverage cannot regress from this stage.

Untouched (per the plan): `_smooth_profile`, `_depth_shrink`,
`_gene_covariate_adjust`, `_loo_null_calibration`, the round-026/round-001
row-scale stage (left active, unchanged — not a co-intervention), both soft
thresholds, callability construction, and the final clip/zero gate.

## Contract behavior
- Output remains `np.savez_compressed(output, relative_cna=(S,G) float,
  callable_mask=(S,G) bool)`, log2-relative-expression scale, finite wherever
  callable. Zero/one reference, all-zero and zero-depth regimes keep the
  parent's existing abstention paths (the blend is downstream of them and
  emits an explicit zero-count diagnostic when not reached).
- Gene-permutation equivariance (incl. tied starts/intervals) and
  masked-count invariance are preserved: arms partition genes in canonical
  group order; `m_a`/`f_a` are per-row functions of called entries only, and
  the blend is an entrywise function of `rel` and arm membership, so inverse
  reindexing reproduces identical predictions and callable_mask.
- Memory: computed in (ROW_CHUNK=512, |arm|) blocks per arm; no new (S, G)
  temporaries; the collected `f_a` vector is at most S x #arms floats.

## Diagnostics (self-reported, not gates)
One `[bioalgo-diagnostic]` record, stage `intervention`, `mechanism_id: 2`
(mechanism 0/absent = the pre-existing round-023 protection gate intervention
record; mechanism 1 = round-026 row-scale shrinkage, stage `shrinkage`):
- `selected` = called entries in blended (row, arm) blocks; `eligible` =
  called entries at the insertion point; `changed` = called entries with
  `|out - rel| > 1e-12`.
- `statistic_min/median/max` = per-(row, arm) `f_a` distribution
  (dimensionless in-band-exceedance fraction; denominator = called finite arm
  entries; comparison target = the per-gene LOO null band `band_g`).
- `threshold` = 0.05, the plan's mean-`f_a` coverage-diagnostic requirement —
  a self-report threshold, NOT an inference gate.
- `mean_absolute_change` = mean `|out - rel|` in log2 units over called finite
  entries. Blend coverage (`selected/eligible`) is also printed to stderr.
The plan's requested stage label `arm_segment_blend` is not in the permitted
diagnostic-stage vocabulary, so the mechanism is identified by
`mechanism_id: 2` within the `intervention` stage; one record per
(stage, mechanism_id) identity.

## Reviewer-item reconciliation
- **R1 (citations)**: adopted; correct parent lines used above.
- **R2 (f_a denominator)**: resolved as called-entries denominator (see
  Mechanism).
- **R3 (m_a attenuation, unverified opinion)**: `m_a` is intentionally
  computed over all called finite arm entries as the plan specifies; it is
  indeed a doubly-shrunk, in-band-diluted arm average, so the pull magnitude
  `(1-w)*|m_a|` is bounded by `f_a/(1+f_a) * |m_a|` and may be well below the
  unshrunk arm shift. This attenuation is documented as a known limitation;
  the evaluator's real-AUC measurement is the arbiter (plan branch (ii)).
- **R4 (near-noop bound)**: accepted as a static bound; per-entry change is at
  most roughly `f_a*(|rel| + |m_a|)`. If mean_absolute_change < 1e-4 or blend
  coverage < 0.5, the outcome is inconclusive about segment consistency
  (insufficient intervention strength), not evidence against it.
- **U1 (uniform-dilution invariance)**: agreed — `rel` is a per-row-normalized
  log2 ratio against a shared reference, so a uniform multiplicative dilution
  largely cancels in obs/depth and leaves `rel`/`band_g` (and hence `f_a`)
  approximately invariant apart from pseudocount effects. The claim that
  `f_a` is depth-responsive under global dilution is therefore only
  conditional on pseudocount-dominated low-depth regimes; per-row (single
  low-depth row) sensitivity — where the reference profile and `band_g` are
  fixed and shared — is the well-founded sensitivity argument.
- **U2 (sign-flip risk)**: sign flips are reachable when `m_a` opposes `rel`
  and `|m_a| > (1-w)/w * |rel|` (w >= 0.5 bounds this to `|m_a| > |rel|`).
  No prediction is made; the evaluator's negative_controls and per-seed
  simulation gates (tightest: 306108 empirical_nb_Macro_AUC, margin
  0.002763001545485434 above the required 0.005 delta) measure this.

## Assumptions, rejection/callability, limitations
- The blend assumes real bulk-DNA-selected alterations have arm-scale
  consistency in the parent's calibrated statistic; if the real signal is
  sub-arm, `m_a` dilutes it and AUCs stay flat (plan branch (ii): abandon this
  mechanism class, next explore a distinct calibration axis).
- Callability is unchanged by this stage: only called entries are modified,
  non-called entries keep their value and are zeroed by the final gate as
  before; the earlier abstention/gating paths are untouched.
- No integer copy-state or WGD claim is made; output remains log2-relative
  expression. This subtask feeds downstream CNA/WGD inference (segment-level
  evidence in `relative_cna`), which is why contiguous-region structure is
  the target.
- Falsification criterion (plan): real Gain_AUC must rise by at least +0.01
  from 0.6394403701763576 with Loss_AUC within 0.005 of 0.6994055679890522 and
  PCC within 0.02 of 0.22636254598489686, while all 12 per-seed simulation
  PCC/Macro_AUC checks, negative_controls and semantics checks remain true.
  Blend coverage >= 0.9 and mean f_a > 0.05 are required for the result to be
  interpretable; coverage < 0.5 or mean |out-rel| < 1e-4 means the mechanism
  did not intervene (implementation defect / inconclusive).
- Scientific uncertainty documented rather than resolved: actual `f_a`
  magnitudes on the real P6 input are unknown; interaction with the retained
  round-001 row-scale stage may require a later ablation to attribute effects.
