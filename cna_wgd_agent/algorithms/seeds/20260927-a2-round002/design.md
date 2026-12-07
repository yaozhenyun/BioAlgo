# design.md — entry-path correctness repair of round-001 (copykat-autonomy-1)

## 1. Identity and change class

- **Parent (controller identity):** `round-001`, code_sha256
  `6de51a6067560269e24e3590975039df89de216db83d5953251d8256f34dfce0`
  (per `decision_facts.json` / `experiment.json`; the comparison identity
  lists `parent_code_sha256 8f187e7...` for the seed — controller IDs are
  authoritative, code-comment round labels are not experiment identities).
- **Experiment action:** `repair` — restore execution semantics; **no
  statistical retune**. Every estimator constant (including the round-001
  ramp constants `DEPTH_STEEP_GAMMA=1.0`, `DEPTH_STEEP_CAP_MAX=0.85`), gate,
  threshold, mask polarity rule, coverage rule, abstention path and
  diagnostic is preserved bit-for-bit from the parent.
- **Diagnosis (source-grounded, from decision_facts.json):** the parent
  failed **all 12** semantics cases (original, zero-depth, permuted,
  tied-starts, tied-intervals, tied-*-permuted, masked-zero, masked-large,
  all-zero, no-reference, single-reference) and the real P6 run with
  exit_code 1 in **0.534 s** at **max_rss 13372 KiB (~13 MiB)**, uniform
  across shapes. ~13 MiB is below numpy's import footprint, and 0.53 s is
  below any plausible data-processing time for a 3712x19755 input: the
  process died **before the estimator body ran at all** — an
  immediate-entry defect, exactly the hypothesis registered in
  experiment.json.

## 2. The defect (minimal before/after)

Static inspection of the parent `candidate.py` (2074 lines) found it:

- **Before:** after the legitimate module tail

  ```python
  if __name__ == "__main__":
      sys.exit(main())
  ```

  a **duplicated fragment of main()'s final ~40 lines** (the npz-key
  access try/except, the output-invariant checks, the savez, and a second
  `if __name__` block) was appended at module level, beginning with a
  mis-indented comment line `   # this try block, ...`. Python compiles the
  whole file before executing anything; the first mis-indented line raises
  `IndentationError`, so `main()` was unreachable for **every** input —
  matching the uniform exit-1/0.53 s/13 MiB signature with no OOM signal
  (`oom_confirmed: null`).

- **After (this candidate):** the orphan fragment is deleted verbatim; a
  20-line provenance note is prepended to the module docstring. Nothing
  else in the 2055-line file changed. The file now compiles; the parent's
  already-implemented regimes execute as written.

**Falsification criterion:** if any of the 12 semantics cases or the real
P6 run still exits nonzero (execution_or_schema_failure), the hypothesis
that the failure was a compile-time entry defect is falsified and the next
experiment must target a defect inside the estimator body. Conversely,
restored execution does **not** claim any statistical improvement; the
paired PCC/Macro_AUC cells versus seed become *defined* and may still
regress (the parent's r1 statistical changes are preserved deliberately so
the comparison stays attributable).

## 3. Mechanism of the estimator (inherited, unchanged)

Robust relative CNA estimation under transcriptional confounding, using
only `counts`, genomic order, `reference_mask`, `count_mask`:

1. **Validation/normalization:** finite non-negative counts; masks are
   strict 0/1 (NaN-float masks rejected, never coerced); rows normalized
   to the median positive depth; observed zeros are valid data; missing
   (`count_mask=False`) entries are excluded from every statistic and are
   never callable.
2. **Canonical ordering:** per-chromosome groups sorted by
   (start, end, gene_id-rank); tied coordinates are broken by opaque
   gene_id rank (never treated as biological labels or encoded
   positions); genuinely ambiguous orderings (duplicate ids inside a tied
   interval) fail fast rather than emit permutation-dependent output.
3. **Reference profile:** genome-wide offset cleaning (z>4) then
   chromosome-arm contamination cleaning (arm-median deviation,
   CONTAM_THRESH=0.30, >=3 references always retained).
4. **Statistic:** 31-gene windowed pooled counts vs the windowed shared
   reference profile through the CopyKAT-style VST
   `2*(vst(num+p)-vst(den+p))/ln2` (log2_relative_expression scale;
   single-copy gain ~ +0.58, heterozygous loss ~ -1 at high depth).
5. **Depth-anchored noise (the parent's registered statistical mechanism,
   preserved):** `sig_pois_eff = max(sig_pois, sig_abs)` with
   `A = den_all*depth/scale`, `sig_abs = 2*sqrt((scale/depth)^2 * A *
   (1+DISP*A)) * vst'(den_all+p) / ln2`, consumed only by the depth
   shrinkage and the Z_GATE=2 protection gate.
6. Depth shrinkage toward arm medians (ramp-steepened schedule,
   constants unchanged), LOO leave-one-reference-out null calibration
   (<=400 folds), partial gene-covariate PC regression (k<=5, shrink 0.75),
   variance-adaptive smoothing (half=50, tau=0.12), capped soft
   thresholds, LOO-calibrated null shrinkage and the <=2% information
   gate. Output clipped to [-8, 8], finite wherever callable.

### Source-grounded depth sensitivity (hand-worked counterfactuals)

- **One non-reference row's counts scaled by c (masks and shared profile
  fixed):** `norm` is unchanged (`obs/depth*scale` cancels), so
  `var_num`, `den_all`, `sig_pois` are invariant; `A` scales by c and
  `(scale/depth)^2` scales by 1/c^2, so `sig_abs` rises as c falls — the
  shrinkage weight and Z gate respond to a *single* low-depth row.
- **Uniform dilution of all observed counts by c (including references):**
  `scale -> c*scale`, `depth -> c*depth` (ratio unchanged), `den_all`,
  `p` scale by c, `A` scales by c; `var_abs` scales by c while
  `vst'(den_all+p)^2` scales by 1/c^2, so `sig_abs` rises as 1/sqrt(c) —
  a *global* low-depth input is also detected. The two interventions are
  distinct and both traced; they are not conflated.
- **Equal masks/depth across rows:** `A` is constant in r, `sig_abs` is a
  per-gene constant; the `max()` acts as a uniform floor and invents no
  per-row differentiation. Rows with `depth >= scale` are essentially
  unchanged (raise-only semantics).

## 4. Regime assumptions and rejection/callability behavior

- **Zero references (`reference_mask` all-False):** reference-free
  diploid baselines are not identifiable from tumor-dominated mixtures;
  explicit abstention — valid npz with `relative_cna` zeros (float32) and
  an all-False `callable_mask`, shapes equal to `counts`. No normal labels
  fabricated; no accuracy claim.
- **Exactly one reference:** valid inference proceeds with the default
  between-reference noise scale (`DEFAULT_SIGMA_REF=0.15`); the LOO
  calibration is disabled (`nref < 2`) and keeps prior behavior.
- **All-zero input / zero-depth rows:** abstention for the whole input /
  those rows; entries in zero-depth rows are never callable.
- **Missing entries:** `count_mask=False` (contract-fixed polarity, never
  auto-reversed) — excluded from every estimate, never callable.
- **Malformed inputs** (missing keys, unreadable counts, non-2-D counts,
  shape-mismatched or non-0/1 masks, non-finite/negative counts, ambiguous
  tied ids): rejection with a valid all-False abstention npz where
  `counts.shape` is known, exit 2, stderr diagnostic; never a silent
  coercion.
- **Coverage:** callable = assayed entries in positive-depth rows with
  usable reference support, minus the <=2% (GATE_MAX_FRAC) information
  gate — >= 95% by construction, covering every CopyKAT-called entry on
  the eligible domain.

## 5. Equivariance

Reordering gene columns together with `chromosomes/starts/ends/gene_ids`
is undone by the canonical (chrom, start, end, gene_id-rank) order; all
per-column statistics are order-independent (medians/quantiles), windows
and arms are canonical index sets, and the SVD input is built in
canonical order — predictions and `callable_mask` are invariant under
inverse reindexing, including tied starts and fully tied intervals.
Masked-count invariance: masked entries never enter any statistic.

## 6. Diagnostics (self-reported, not qualification metrics)

Per-stage `[bioalgo-diagnostic]` lines (branch_coverage, shrinkage,
baseline, null_calibration, branch_applied, smoothing, intervention)
report finite scalar coverage statistics only. This repair adds **no new
mechanism** and therefore adds no new intervention diagnostic; the
existing stages fire exactly as in the parent once execution is restored.
Branch coverage/execution success is engineering evidence, not statistical
proof of benefit.

## 7. Limitations and downstream connection

- This candidate is a relative log2-expression estimator only. **No
  integer copy-state, absolute copy number or historical-WGD claim is
  made or used.** Downstream CNA/WGD inference (segmentation, clone
  calling, WGD detection) would consume `relative_cna` plus
  `callable_mask`; the abstention regimes guarantee downstream stages
  never see fabricated entries.
- Reference contamination in `reference_mask` biases the shared profile;
  arm-level cleaning mitigates but cannot remove it. `reference_mask` is
  supplied calibration, never treated as tumor truth.
- Restoring execution does not repair the parent's known statistical
  deficits (e.g. seed-relative low_depth PCC, the 206003 NB Macro_AUC
  gate); those are attributed to the preserved r1 constants and are the
  subject of future, separately registered experiments.
- Measured evidence in this round is: the failed execution record
  (decision_facts.json: exit 1, 0.534 s, 13372 KiB, all 12 cases failing,
  zero defined metric cells). No candidate execution, metric value or
  superiority claim is available for the repaired code; the expected
  observation is registered in experiment.json, not asserted here.
