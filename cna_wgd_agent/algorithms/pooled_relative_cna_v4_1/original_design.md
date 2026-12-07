# Design: chromosome-local pooled-count relative CNA estimator

## Scope
Engineering candidate for the first tractable subtask: robust **relative** CNA
estimation (log2 relative expression) under transcriptional confounding, using
only `counts`, genomic gene order (`chromosomes`/`starts`/`ends`),
`reference_mask`, and `count_mask`. No integer copy-state, WGD, or historical
whole-genome-duplication claim is made; no DNA, allele, image, or truth input
is used.

## Mechanism
1. **Masked library-depth normalization.** Observed counts are `count_mask`
   times counts; each spot is scaled to counts-per-median-depth so ratios are
   depth-comparable. Zero-depth rows (masked counts summing to zero) are
   entirely uncallable.
2. **Reference profile.** A masked mean expression profile is estimated from
   the supplied calibration references only (no pseudo-reference tumor
   labels). A light iterative robustness step drops reference spots whose
   genome-wide log2 offset exceeds 4 MAD (minimum 2 kept), so contaminated
   references are down-weighted but small valid reference sets remain usable.
3. **Chromosome-local pooling.** Within each chromosome, genes are sorted by
   `starts` (falling back to `ends`, then input order); a centered window of
   ~15 genes is pooled. **Numerator** = sum of the spot's normalized observed
   counts over window genes; **denominator** = sum of the reference profile
   over the *identical* gene set (masked identically per spot). The log2 ratio
   is taken **after** pooling, which removes the low-count log bias that
   plagued the predecessor's per-gene log2 of near-zero counts while
   preserving dosage amplitude.
4. **Pseudocount.** A small count-scale pseudocount `p = 0.02 * median
   (positive pooled denominators)` is added to both pools. It is proportional
   to the data's own count scale (not a gene MAD), so it stabilizes empty-ish
   pools without attenuating real gain/loss amplitude. Pools that are empty on
   either side are uncallable, never logged.
5. **Original gene order restored** after per-chromosome smoothing, so genomic
   column permutations with matching coordinates yield identical restored
   predictions and masks (equivariance).

## Assumptions
- Supplied references approximate the normal expression profile up to
  contamination that is detectable as a coherent genome-wide offset.
- CNA signal is broader than ~15 genes; expression-driven gene-level noise is
  largely independent across neighboring genes, so pooling suppresses it.
- Windows never cross chromosome boundaries.

## Rejection / callability
A (spot, gene) entry is callable iff: its count entry is observed
(`count_mask`), the gene is expressed in the reference aggregate, both pools
are nonempty, and the spot has nonzero depth. Values are clipped to
[-8, 8] log2 and are finite wherever callable. The method deliberately keeps
coverage high: it reduces false signal via pooling rather than abstention.

## Optional outputs
`tumor_score` is emitted only when >= 3 usable references exist: the fraction
of callable genes deviating > 3 replicate-derived MADs (inflated for small
reference sets), normalized against the reference spots' own deviation rate.
No clone labels/profiles are claimed.

## Limitations
- **Transcriptional confounding:** a coherent ~15-gene expression program
  within a chromosome is indistinguishable from CNA at this resolution; the
  earlier PCA/gene-MAD machinery removed real broad signal and was dropped.
- **Resolution:** aberrations shorter than the window are damped; boundaries
  are blurred by roughly half a window.
- Reference contamination that is *not* a global offset (e.g., shared focal
  artifacts) is not removed.
- Low-depth spots get noisier but still-callable estimates (pseudocount is
  scale-adaptive, not depth-gated).

## Connection to downstream inference
`relative_cna` on a log2 relative-expression scale, with truthful
`callable_mask`, is the input for downstream segmentation, integer copy-state
calling, and (only with DNA/allele or model evidence) WGD inference. Global
per-spot shifts here carry no ploidy information and are deliberately not
interpreted.

## Evidence snapshot
Predecessor evidence (candidate "v3", evaluator comparison; 2 runs/scenario,
0 failures, metric denominators as reported):
no_cna RMSE 0.348, F1 0/0; cna RMSE 0.349, F1 0.443/0.432; wgd RMSE 0.357,
F1 0.405/0.307; low_depth RMSE 0.602, coverage 0.918, F1 0.254/0.219; mixed
RMSE 0.357, F1 0.355/0.387; transcriptional RMSE 0.518, F1 0/0 (unsuccessful
case); reference_contamination RMSE 0.363, F1 0.307/0.379.
Predecessor interface tests: zero_depth_abstention true,
gene_permutation_equivariance true, max_common_prediction_difference 0.0,
execution_failures 0. No evaluation-split feedback was available for this
revision; the pooled-count mechanism replaces the log-gene/PCA/median pipeline
as an engineering hypothesis to be tested, not a proven improvement.
