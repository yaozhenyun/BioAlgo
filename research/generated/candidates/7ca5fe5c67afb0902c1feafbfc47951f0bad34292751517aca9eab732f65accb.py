#!/usr/bin/env python3
"""Bin-resolution robust relative CNA estimator.

Round-005 experiment (explore; parent seed 41a764cf..., parent_id 'seed'):
mandatory bin migration + deterministic normal-core baseline replacing the
gene-indexed seed stack (see experiment.json change field).

Contract: candidate.py --input OBSERVATIONS_NPZ --output PREDICTIONS_NPZ.
Output: np.savez_compressed(output, relative_cna=(S,B) float32 log2
relative expression, callable_mask=(S,B) bool). The bin axis is the
host-supplied gene_to_bin map (25 genes per bin within each chromosome by
construction); membership is never derived from expression, labels or
predictions, and the axis is consumed exactly as supplied.

Pipeline (all persistent state is bin-indexed):
  1. validate counts / masks (finite, non-negative integer counts; exact
     0/1 float masks only) -- unchanged from the seed's rules;
  2. chunked gene-axis aggregation: pooled assayed integer counts Y_sb,
     assayed-gene counts n_sb, assayed depth L_s (exact float64 integer
     sums -> bit-identical under gene-column permutation);
  3. q_sb = (Y_sb + 1) / (L_s * n_sb + 1), log2: dimensionless pooled
     count ratio; exposure = library size times bin assayed-gene count;
  4. baseline: supplied references (>= 2 positive-depth rows) or a
     deterministic 2-component normal-core split on the permutation-
     invariant per-row features [median_b log2 q, MAD_b log2 q];
  5. m_b = median over core rows of log2 q; residual r_sb = log2 q - m_b;
  6. one within-chromosome running median of 3 bins (single pass);
  7. per-row recentering to median 0 over callable bins; clip [-8, 8].

Removed relative to the seed (per the approved change field): mu_fb /
mu_self 25%-trim baseline, _offset_clean/_contam_clean reference profile
path, _loo_null_calibration, sig_ref/sig_pois/sig_eff, depth-anchored
noise ramp, _depth_shrink, _gene_covariate_adjust, Z_GATE protection
gate and the variance-adaptive smoothing stack; replaced by the bin-level
sigma_b and the 3-bin running median above. sigma_b is reported via the
stderr diagnostics (baseline record 'mad' field).
"""

import argparse
import contextlib
import sys
import warnings

import numpy as np

MAD_SCALE = 1.4826
DEFAULT_SIGMA = 0.25          # log2 units, per-bin sigma fallback
CORE_SCALE_EPS = 0.05         # log2 units; cluster-scale fallback bound
CLIP_ABS = 8.0                # log2 units
CHUNK_ENTRIES = 4_000_000     # max float64 entries in one row chunk


@contextlib.contextmanager
def _muted():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        yield


def _as_bool_mask(m, name):
    """Validate a contract mask without ever fabricating labels.

    Boolean masks, integer masks (nonzero is True) and exact 0/1 finite
    float masks are accepted; anything else raises ValueError so the
    caller routes to the abstention path.
    """
    m = np.asarray(m)
    if m.dtype.kind not in ("b", "i", "u", "f"):
        raise ValueError(f"{name} must be a boolean-valued array")
    if m.dtype.kind == "f":
        v = m.astype(np.float64, copy=False).ravel()
        if v.size and (not np.all(np.isfinite(v))
                       or not np.all((v == 0.0) | (v == 1.0))):
            raise ValueError(
                f"{name} is float-dtype but not an exact 0/1 finite mask")
    return m.astype(bool)


def _bin_chrom_labels(chroms, gene_to_bin, B):
    """Per-bin chromosome labels or None when unavailable.

    Preferred source is a supplied bin_chromosomes array (checked by the
caller). Fallback: the chromosome of the first member gene of each bin in
gene_to_bin order (bins are host-derived within chromosomes, so member
genes of one bin share a chromosome). Never invented from expression or
labels. If chromosomes are absent entirely, returns None; the 3-bin
smoother then treats the whole bin axis as one group (documented
limitation for degenerate inputs).
    """
    if chroms is None:
        return None
    chroms = np.asarray(chroms)
    if chroms.shape[0] != gene_to_bin.shape[0]:
        return None
    labels = np.empty(B, dtype=object)
    for b in range(B):
        members = np.where(gene_to_bin == b)[0]
        labels[b] = chroms[members[0]] if members.size else ""
    return labels


def _aggregate_to_bins(counts, count_mask, gene_to_bin, B, row_chunk):
    """Pooled assayed counts Y_sb, assayed-gene counts n_sb, depth L_s.

    Rows are processed in chunks bounded at CHUNK_ENTRIES float64 entries.
    Per bin, Y_sb is the sum of observed integer counts over the bin's
    member genes; float64 sums of integer values within exact-integer
    range are order-independent, so gene-column permutation gives
    bit-identical aggregation (bins are fixed by gene_to_bin).
    """
    S, G = counts.shape
    order = np.argsort(gene_to_bin, kind="stable")
    counts_o = counts[:, order]
    mask_o = count_mask[:, order]
    g2b_o = gene_to_bin[order]
    edges = np.searchsorted(g2b_o, np.arange(B + 1))

    Y = np.zeros((S, B), dtype=np.float64)
    n = np.zeros((S, B), dtype=np.int64)
    depth = np.zeros(S, dtype=np.float64)
    for r0 in range(0, S, row_chunk):
        r1 = min(r0 + row_chunk, S)
        obs = np.where(mask_o[r0:r1], counts_o[r0:r1], 0.0)
        msk = mask_o[r0:r1]
        for b in range(B):
            a, e = int(edges[b]), int(edges[b + 1])
            if e > a:
                Y[r0:r1, b] = obs[:, a:e].sum(axis=1)
                n[r0:r1, b] = msk[:, a:e].sum(axis=1)
        depth[r0:r1] = obs.sum(axis=1)
        del obs, msk
    del counts_o, mask_o
    return Y, n, depth


def _row_features(logq, callable_bin):
    """Per-row [median_b log2 q, MAD_b log2 q], log2 units, (S, 2)."""
    with _muted():
        v = np.where(callable_bin, logq, np.nan)
        med = np.nanmedian(v, axis=1)
        mad = MAD_SCALE * np.nanmedian(np.abs(v - med[:, None]), axis=1)
    med = np.where(np.isfinite(med), med, 0.0)
    mad = np.where(np.isfinite(mad), mad, 0.0)
    return np.column_stack([med, mad])


def _select_core(features, eligible_idx):
    """Deterministic 2-component normal-core selection.

    Rows are sorted lexicographically by (median feature, MAD feature,
    original row index) before fitting, so KMeans(n_init=10,
    random_state=0) -- a FIXED library seed, never derived from gene_ids
    or input order -- receives a canonical input. The cluster whose
    median feature has the smaller absolute value is the normal core.
    Fallback (H3): if the two cluster scales (median MAD feature within
    each cluster, log2 units) differ by < CORE_SCALE_EPS, or the eligible
    set is degenerate, the core is ALL eligible positive-depth rows (the
    global robust core).

    Returns (core_idx sorted ascending, diagnostics dict).
    """
    diag = {"mode": "fallback", "scale1": 0.0, "scale2": 0.0,
            "scale_diff": 0.0}
    n = int(eligible_idx.size)
    if n < 4:
        return eligible_idx.copy(), diag
    feats = features[eligible_idx]
    if not np.all(np.isfinite(feats)) or np.allclose(feats, feats[0]):
        return eligible_idx.copy(), diag
    order = np.lexsort((eligible_idx, feats[:, 1], feats[:, 0]))
    feats_sorted = feats[order]
    try:
        from sklearn.cluster import KMeans
        km = KMeans(n_clusters=2, n_init=10, random_state=0)
        lab_sorted = km.fit_predict(feats_sorted)
    except Exception:
        return eligible_idx.copy(), diag
    lab = np.empty(n, dtype=np.int64)
    lab[order] = lab_sorted
    c0 = eligible_idx[lab == 0]
    c1 = eligible_idx[lab == 1]
    if c0.size == 0 or c1.size == 0:
        return eligible_idx.copy(), diag
    m0 = float(np.median(features[c0, 0]))
    m1 = float(np.median(features[c1, 0]))
    s0 = float(np.median(features[c0, 1]))
    s1 = float(np.median(features[c1, 1]))
    diag.update({"scale1": s0, "scale2": s1, "scale_diff": abs(s0 - s1)})
    if abs(s0 - s1) < CORE_SCALE_EPS:
        return eligible_idx.copy(), diag
    core = c0 if abs(m0) <= abs(m1) else c1
    diag["mode"] = "kmeans"
    return np.sort(core), diag


def _median3_within_chrom(r, bin_chrom):
    """One-pass running median over bins b-1, b, b+1 within each
    chromosome. A missing neighbor (axis edge or different chromosome) is
    substituted by the entry's own value, which equals the median of the
    available neighbors. Single pass, no double smoothing."""
    left = np.empty_like(r)
    right = np.empty_like(r)
    left[:, 0] = r[:, 0]
    left[:, 1:] = r[:, :-1]
    right[:, -1] = r[:, -1]
    right[:, :-1] = r[:, 1:]
    if bin_chrom is not None:
        same_left = np.zeros(r.shape[1], dtype=bool)
        same_right = np.zeros(r.shape[1], dtype=bool)
        same_left[1:] = bin_chrom[1:] == bin_chrom[:-1]
        same_right[:-1] = bin_chrom[:-1] == bin_chrom[1:]
        left = np.where(same_left[None, :], left, r)
        right = np.where(same_right[None, :], right, r)
    med = np.median(np.stack([r, left, right]), axis=0)
    del left, right
    return med


def estimate_relative_cna(counts, reference_mask, count_mask, gene_to_bin,
                          B, bin_chrom=None):
    counts = np.asarray(counts, dtype=np.float64)
    if counts.ndim != 2:
        raise ValueError("counts must be 2-D")
    if not np.all(np.isfinite(counts)) or np.any(counts < 0):
        raise ValueError(
            "counts must be finite, non-negative integer-valued counts")
    if not np.all(counts == np.floor(counts)):
        raise ValueError("counts must be integer-valued")
    S, G = counts.shape
    g2b = np.asarray(gene_to_bin)
    if g2b.ndim != 1 or g2b.shape[0] != G:
        raise ValueError("gene_to_bin must be a (genes,) array")
    if g2b.dtype.kind not in ("i", "u"):
        raise ValueError("gene_to_bin must be integer-valued")
    g2b = g2b.astype(np.int64)
    if g2b.size and (int(g2b.min()) < 0 or int(g2b.max()) >= B):
        raise ValueError("gene_to_bin entries outside [0, B)")

    reference_mask = _as_bool_mask(reference_mask, "reference_mask").ravel()
    if reference_mask.size != S:
        raise ValueError("reference_mask must have one entry per spot")
    count_mask = np.asarray(count_mask)
    if count_mask.shape != counts.shape:
        raise ValueError("count_mask shape must equal counts shape")
    count_mask = _as_bool_mask(count_mask, "count_mask")

    row_chunk = max(1, CHUNK_ENTRIES // max(G, 1))
    Y, n, depth = _aggregate_to_bins(counts, count_mask, g2b, B, row_chunk)
    del counts

    abstain = (np.zeros((S, B), dtype=np.float32),
               np.zeros((S, B), dtype=bool))
    callable_bin = (n > 0) & (depth > 0)[:, None]
    if not np.any(depth > 0):
        return abstain[0], abstain[1]

    with np.errstate(divide="ignore", invalid="ignore"):
        logq = np.log2((Y + 1.0) / (depth[:, None] * n + 1.0))
    logq = np.where(np.isfinite(logq), logq, np.nan)

    eligible = np.where(depth > 0)[0]
    ref_usable = np.where(reference_mask & (depth > 0))[0]
    features = _row_features(logq, callable_bin)

    if ref_usable.size >= 2:
        core = ref_usable
        mode = "supplied"
        core_diag = {"mode": "supplied", "scale1": 0.0, "scale2": 0.0,
                     "scale_diff": 0.0}
    else:
        # Scarce supplied references (nonempty reference_mask with 0 or 1
        # positive-depth rows) fall back to the reference-free inferred
        # core: the contract requires useful predictions without usable
        # references and this keeps coverage; abstention is reserved for
        # inputs where even the global core is empty (all-zero depth).
        core, core_diag = _select_core(features, eligible)
        mode = core_diag["mode"]

    # p_b core vs global pooled proportions (intervention diagnostic).
    p_div = 0.0
    p_changed = 0
    p_min = p_med = p_mean = 0.0
    denom_core = float(depth[core].sum())
    denom_glob = float(depth[eligible].sum())
    if denom_core > 0 and denom_glob > 0:
        with np.errstate(invalid="ignore"):
            p_core = Y[core].sum(axis=0) / denom_core
            p_glob = Y[eligible].sum(axis=0) / denom_glob
        diff = np.abs(p_core - p_glob)
        if np.all(np.isfinite(diff)):
            p_div = float(np.max(diff))
            p_changed = int((diff > 0.02).sum())
            p_min = float(np.min(diff))
            p_med = float(np.median(diff))
            p_mean = float(np.mean(diff))

    with _muted():
        m_b = np.nanmedian(np.where(callable_bin[core], logq[core], np.nan),
                           axis=0)
    usable_b = np.isfinite(m_b)
    if not np.any(usable_b):
        return abstain[0], abstain[1]

    with np.errstate(invalid="ignore"):
        r = logq - np.where(usable_b, m_b, 0.0)[None, :]
    call = callable_bin & usable_b[None, :]
    r = np.where(call & np.isfinite(r), r, np.nan)

    # sigma_b: per-bin robust scale over finite rows (log2 units).
    with _muted():
        med_r = np.nanmedian(r, axis=0)
        sigma_b = MAD_SCALE * np.nanmedian(np.abs(r - med_r[None, :]), axis=0)
    sigma_b = np.where(np.isfinite(sigma_b) & (sigma_b > 0), sigma_b,
                       DEFAULT_SIGMA)

    # Single-pass within-chromosome running median of 3 bins.
    r_med = _median3_within_chrom(np.where(np.isfinite(r), r, 0.0),
                                  bin_chrom)
    r_med = np.where(call, r_med, np.nan)

    # Per-row recentering to median 0 over callable bins.
    with _muted():
        row_med = np.nanmedian(r_med, axis=1)
    row_med = np.where(np.isfinite(row_med), row_med, 0.0)
    out = r_med - row_med[:, None]

    call = call & np.isfinite(out)
    out = np.where(call, np.clip(np.nan_to_num(out), -CLIP_ABS, CLIP_ABS),
                   0.0)

    # ---- diagnostics (self-reported, NOT qualification metrics) ---------
    # mechanism_id 4 = supplied-reference pooled-bin baseline;
    # mechanism_id 5 = deterministic inferred normal-core baseline.
    # baseline.median/mad: median over usable bins of m_b / sigma_b
    # (log2 units); baseline.genes = usable bins; reference_count = rows
    # in the core; zero_genes = unusable bins.
    mech = 4 if mode == "supplied" else 5
    sd = core_diag["scale_diff"]
    print("[candidate] baseline mode=" + mode
          + f" core_rows={int(core.size)}/{int(eligible.size)}"
          + f" usable_bins={int(usable_b.sum())}/{B}"
          + f" p_divergence={p_div:.5f} scale_diff={sd:.5f}",
          file=sys.stderr)
    _bdiag = ('[bioalgo-diagnostic] {"stage":"baseline","mechanism_id":'
              + str(mech) + ',"reference_count":' + str(int(core.size))
              + ',"genes":' + str(int(usable_b.sum()))
              + ',"median":'
              + format(float(np.nanmedian(m_b[usable_b])), '.5f')
              + ',"mad":' + format(float(np.nanmedian(sigma_b)), '.5f')
              + ',"zero_genes":' + str(int(B - usable_b.sum())) + '}')
    print(_bdiag, file=sys.stderr)
    _bc = ('[bioalgo-diagnostic] {"stage":"branch_coverage","selected":'
           + str(int(core.size)) + ',"eligible":'
           + str(int(eligible.size)) + '}')
    print(_bc, file=sys.stderr)
    _sm = ('[bioalgo-diagnostic] {"stage":"smoothing","entries":'
           + str(int(call.sum()))
           + ',"median_neighbors":2.0,"half_window":1}')
    print(_sm, file=sys.stderr)
    # Intervention coverage of the core selection itself: statistic units
    # are absolute bin-proportion differences |p_b(core) - p_b(global)|,
    # threshold 0.02 (the plan's divergence marker).
    _iv = ('[bioalgo-diagnostic] {"stage":"intervention","selected":'
           + str(int(core.size)) + ',"eligible":'
           + str(int(eligible.size)) + ',"changed":' + str(p_changed)
           + ',"statistic_min":' + format(p_min, '.5f')
           + ',"statistic_median":' + format(p_med, '.5f')
           + ',"statistic_max":' + format(p_div, '.5f')
           + ',"threshold":0.02,'
           + '"mean_absolute_change":' + format(p_mean, '.5f') + '}')
    print(_iv, file=sys.stderr)

    return out.astype(np.float32), call


def _write_abstention(path, shape):
    """Write the valid all-False abstention npz (shapes equal to shape)."""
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
        print(f"input rejected: counts unreadable under allow_pickle=False: "
              f"{ex}", file=sys.stderr)
        return 2
    if counts.ndim != 2:
        print("counts must be 2-D", file=sys.stderr)
        return 2
    S, G = counts.shape

    # The bin axis is host-supplied and immutable; if it is absent or
    # unreadable no valid (S, B) output shape can be determined, so no
    # output file is written (never invent unavailable bin axes).
    if "gene_to_bin" not in d.files:
        print("input rejected: gene_to_bin missing; bin axis unavailable",
              file=sys.stderr)
        return 2
    try:
        g2b = np.asarray(d["gene_to_bin"])
        bin_ids = (np.asarray(d["bin_ids"])
                   if "bin_ids" in d.files else None)
    except Exception as ex:
        print(f"input rejected: bin axis unreadable: {ex}", file=sys.stderr)
        return 2
    if g2b.ndim != 1 or g2b.shape[0] != G \
            or g2b.dtype.kind not in ("i", "u"):
        print("input rejected: gene_to_bin must be integer (genes,)",
              file=sys.stderr)
        return 2
    if bin_ids is not None and bin_ids.ndim == 1 and bin_ids.size:
        B = int(bin_ids.shape[0])
    else:
        B = int(g2b.max()) + 1 if g2b.size else 0
    if B <= 0 or (g2b.size and (int(g2b.min()) < 0
                                or int(g2b.max()) >= B)):
        print("input rejected: inconsistent bin axis", file=sys.stderr)
        return 2

    def _abstain_and_fail(msg):
        print(msg, file=sys.stderr)
        try:
            _write_abstention(args.output, (S, B))
            print(f"wrote abstention {args.output}: callable 0/{S * B}",
                  file=sys.stderr)
        except Exception as wex:
            print(f"could not write abstention output: {wex}",
                  file=sys.stderr)
        return 2

    try:
        cm = np.asarray(d["count_mask"])
    except Exception as ex:
        return _abstain_and_fail(
            f"input rejected: count_mask unreadable: {ex}")
    if cm.shape != counts.shape:
        return _abstain_and_fail(
            "input rejected: count_mask shape must equal counts shape")
    try:
        chroms = d["chromosomes"] if "chromosomes" in d.files else None
        bin_chrom = (np.asarray(d["bin_chromosomes"])
                     if "bin_chromosomes" in d.files else None)
        reference_mask = d["reference_mask"]
        if bin_chrom is None or bin_chrom.shape != (B,):
            bin_chrom = _bin_chrom_labels(chroms, g2b.astype(np.int64), B)
        rel, call = estimate_relative_cna(
            counts, reference_mask, cm, g2b, B, bin_chrom)
    except (ValueError, TypeError) as ex:
        return _abstain_and_fail(f"input rejected: {ex}")
    if rel.shape != (S, B) or call.shape != (S, B):
        return _abstain_and_fail(
            "internal error: output shapes do not equal (spots, bins)")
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
