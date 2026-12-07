#!/usr/bin/env python3
"""Bin-axis relative CNA estimator (round-003 refine of parent seed,
code_sha256 41a764cfef97ed82451908a536716fb846d874b7b7b1cb6442ef79be0f6132ba).

Registered experiment.json (action "refine") implements two coordinated
edits on the archive-bound parent:

B1. MANDATORY BIN MIGRATION MAP. The host supplies gene_to_bin (G,) and
    bin_ids / bin_chromosomes / bin_starts / bin_ends / bin_gene_counts
    (B,) with B <= G. All CNA state is (S, B):
      - per-gene depth normalization is retained at (S, G), chunked;
      - x_sb = masked MEAN of normalized expression over a bin's assayed
        member genes (np.add.reduceat over a permutation-fixed member
        order: canonical gene order (chrom, start, end, gene_id rank)
        restricted to each bin); denominator = per-bin count of assayed
        member genes, 0 => uncallable bin for that spot;
      - the baseline (self or supplied-reference), row scores, windowed
        smoothing, per-spot centering, LOO calibration, noise model,
        information gate and null shrinkage all consume x_sb / mu_b in
        log2 units on the bin axis; _chrom_groups is re-derived on
        bin_chromosomes / bin_starts (tiebreak: supplied bin axis order
        via bin_id rank; never re-sorted by coordinates alone);
      - outputs are relative_cna / callable_mask shaped (S, B), and
        main()'s abstention + shape checks use (S, B). When gene_to_bin
        is absent, each gene is its own bin (B = G), which preserves the
        legacy output contract; an unreadable/garbled bin axis yields
        the valid all-False abstention npz shaped like counts.

B2. ITERATED ROBUST EMPTY-REFERENCE BASELINE (fully specified):
    initialize mu_b = per-bin median of x_sb over positive-depth rows;
    up to 10 iterations: r_s = median over callable bins of
    |x_sb - mu_b|; retain rows with r_s <= s_med + 3*s_mad (s_med/s_mad
    = median/MAD of the finite r_s); the comparison is <= with exact
    float equality; when s_mad == 0 the cut retains all rows tied at
    s_med; the 4-row floor (4 lowest-score rows) applies only when the
    MAD cut would retain fewer than 4 rows; early stop on an unchanged
    retained set; mu_b recomputed as the per-bin median over retained
    rows. Supplied-reference baseline: per-bin median over cleaned
    reference rows (offset-cleaned then arm-contamination-cleaned,
    redefined on bins), mechanism unchanged.

    PER-CHROMOSOME RECENTERING (single GLOBAL per-chromosome offset, not
    per-spot): off_c = median over rows s and bins b in chromosome c of
    (x_sb - mu_b); mu_b[b] += off_c for b in c, applied immediately
    after the final mu_b, BEFORE per-spot centering and before LOO /
    noise / gate stages, so every downstream consumer receives the
    corrected shared baseline. A global offset cannot cancel a per-spot
    constant-chromosome signal, so whole-chromosome gain/loss survives.

Units: x_sb and mu_b are depth-normalized expression (rows normalized to
the median positive depth); rel_sb = log2((x_sb + p)/(mu_b + p)) is log2
relative expression; the noise model, LOO band, thresholds and shrinkage
weights are all in log2 units (the bin-level noise is redefined
consistently in log2 units rather than carrying the count-scale VST
formulas over).

Counterfactuals (per the registered plan): scaling one row's counts
cancels in obs/depth so its r_s is row-depth invariant; uniform dilution
of all rows leaves norm unchanged; with 40% coherent aberrant rows the
iterated MAD trim with recompute moves mu_b toward the least-deviating
(diploid-like) rows where a fixed 25% trim retained aberrant rows.

CLI: candidate.py --input OBSERVATIONS_NPZ --output PREDICTIONS_NPZ
Outputs: relative_cna (float32, log2 relative expression, finite
wherever callable) and callable_mask (bool), both (S, B). No integer
copy-state, absolute copy-number or historical-WGD claim is made.
"""
import argparse
import sys
import warnings

import numpy as np

DISP = 0.1                  # NB convention: Var = mu + d*mu^2
LAMBDA_FACTOR = 0.5         # soft-threshold scale multiplier
LAMBDA_CAP = 0.05           # never shrink more than this
CONTAM_THRESH = 0.30        # arm-median deviation cutoff for references
DEFAULT_SIGMA_REF = 0.15    # fallback between-reference noise (nref < 3)
PSEUDO_FRAC = 0.02          # pseudocount as fraction of median level
SMOOTH_HALF = 50           # centered run-mean half-width (bins)
SMOOTH_TAU = 0.12           # signal prior scale (log2)
LN2 = float(np.log(2.0))

PC_K = 5                    # max principal directions regressed out
MIN_REF_PC = 3              # min cleaned references before PCs are added
GENE_SHRINK = 0.75          # shrinkage on projection coefficients
ROW_CHUNK = 512             # row block size
TRIM_COL_CHUNK = 512        # column block for baseline recomputes

DEPTH_TAU = 0.15            # depth-shrinkage prior scale (log2)
DEPTH_CAP = 0.5             # max fraction pulled toward the arm median

# --- B2 constants (registered plan values) ---------------------------------
MAD_TRIM_MAX_ITER = 10      # iteration cap for the empty-reference baseline
MAD_TRIM_K = 3.0            # retain r_s <= s_med + K * s_mad
MAD_TRIM_FLOOR = 4          # minimum retained rows per iteration

# --- LOO null calibration ---------------------------------------------------
MAX_LOO_FOLDS = 400
NULL_Q = 0.95
LOO_BAND_MIN = 0.03
LOO_BAND_MAX = 0.12
LOO_LAM_FRAC = 0.5
LOO_LAM_CAP = 0.08
LOO_SIG_BLEND = 0.5
DEFAULT_BAND = 0.08

# --- null shrinkage / information gate --------------------------------------
NSHRINK_TAU = 0.12
NSHRINK_RATIO_CAP = 100.0
GATE_DEPTH_Q = 0.10
GATE_FLOOR_FRAC = 0.05
GATE_MAX_FRAC = 0.02

# --- noise-standardized smoothing-protection gate ---------------------------
Z_GATE = 2.0
ABS_CHUNK = 128


def _coord_array(a, n):
    """Coerce a coordinate array to finite floats of length n, or None."""
    if a is None:
        return None
    try:
        v = np.asarray(a, dtype=float).ravel()
    except Exception:
        return None
    if v.size != n:
        return None
    return np.where(np.isfinite(v), v, 0.0)


def _id_rank(ids, n):
    """Canonical rank of each id (sorted unique order), or None."""
    if ids is None:
        return None
    try:
        a = np.asarray(ids).ravel()
    except Exception:
        return None
    if a.size != n or n == 0:
        return None
    if a.dtype.kind not in ("U", "S", "i", "u", "f", "b", "O"):
        return None
    if a.dtype.kind == "O":
        try:
            a = np.asarray([str(x) for x in a.tolist()], dtype=object)
        except Exception:
            return None
    try:
        _, inv = np.unique(a, return_inverse=True)
    except TypeError:
        return None
    return np.asarray(inv, dtype=np.int64).ravel()


def _chrom_groups(chroms, starts, ends, n, id_rank):
    """Per-group column index lists in canonical (start, end, id) order.

    Tied coordinates without a usable id tie-break (or with colliding ids
    inside a tied group) raise ValueError: the order would be input-order
    dependent. On the bin axis the caller additionally provides a stable
    fallback to supplied axis order for tie groups (see _bin_groups).
    """
    s = _coord_array(starts, n)
    e = _coord_array(ends, n)
    if s is None and e is None:
        pos_s = np.arange(n, dtype=float)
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
        if idx.size < 2:
            return False
        oc = np.lexsort((pos_e[idx], pos_s[idx]))
        src = idx[oc]
        tied = (np.diff(pos_s[src]) == 0) & (np.diff(pos_e[src]) == 0)
        if not tied.any():
            return False
        if id_rank is None:
            raise ValueError(
                "coordinates tie within a group but no usable id "
                "tie-break is available; ordering would be input-order "
                "dependent, refusing permutation-dependent predictions")
        of = np.lexsort((id_rank[idx], pos_e[idx], pos_s[idx]))
        srf = idx[of]
        full = ((np.diff(pos_s[srf]) == 0) & (np.diff(pos_e[srf]) == 0)
                & (np.diff(id_rank[srf]) == 0))
        if full.any():
            raise ValueError(
                "coordinates tie and the id tie-break collides; ordering "
                "would be input-order dependent, refusing "
                "permutation-dependent predictions")
        return True

    any_ties = False
    if chroms is None:
        idx = np.arange(n)
        any_ties = check_coord_ties(idx)
        return {0: idx[order_of(idx)]}
    ch = np.asarray(chroms).ravel()
    try:
        ch = ch.astype(str)
    except Exception:
        ch = np.asarray([str(x) for x in ch])
    if ch.size != n:
        print("[candidate] warning: chromosomes size != number of columns; "
              "falling back to a single ordering group", file=sys.stderr)
        idx = np.arange(n)
        any_ties = check_coord_ties(idx)
        return {0: idx[order_of(idx)]}
    groups = {}
    for c in np.unique(ch):
        idx = np.where(ch == c)[0]
        any_ties |= check_coord_ties(idx)
        groups[c] = idx[order_of(idx)]
    if any_ties and id_rank is not None:
        print("[candidate] note: tied coordinates present; id rank "
              "tie-break engaged (deterministic ordering)", file=sys.stderr)
    return groups


def _bin_groups(bin_chroms, bin_starts, bin_ends, B, bin_ids):
    """Canonical per-chromosome bin groups.

    Per the registered migration map: derived on bin_chromosomes /
    bin_starts with a tiebreak by the SUPPLIED bin axis order (bin id
    rank), never re-sorted by coordinates alone. Fully tied bins with
    colliding ids fall back to supplied axis order deterministically
    (documented deviation from the gene-axis hard failure: the bin axis
    is host supplied and itself the canonical object).
    """
    rank = _id_rank(bin_ids, B)
    try:
        return _chrom_groups(bin_chroms, bin_starts, bin_ends, B, rank)
    except ValueError:
        s = _coord_array(bin_starts, B)
        if s is None:
            s = np.arange(B, dtype=float)
        groups = {}
        if bin_chroms is None:
            return {0: np.argsort(s, kind="stable")}
        ch = np.asarray(bin_chroms).ravel().astype(str)
        for c in np.unique(ch):
            idx = np.where(ch == c)[0]
            groups[c] = idx[np.argsort(s[idx], kind="stable")]
        return groups


def _arm_index_lists(groups):
    """Arm column blocks (two halves per chromosome in genomic order)."""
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


def _as_bool_mask(m, name):
    """Validate a contract mask without ever fabricating labels."""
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


def _nanmedian_cols(a):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(a, axis=0)


def _nanmean_cols(a):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(a, axis=0)


def _agg_bins(norm, count_mask, gene_members, bin_offsets, bin_map,
              row_chunk=ROW_CHUNK):
    """Aggregate normalized gene expression to bins.

    x_sb = masked mean of norm_sg over a bin's assayed member genes.
    gene_members is the permutation-fixed concatenation of each bin's
    member gene indices (canonical gene order within the bin);
    np.add.reduceat accumulates numerators and assayed-gene counts in
    that fixed order, so a gene-column permutation that carries
    gene_to_bin with it leaves the sums bit-identical. Bins with no
    assayed member gene (den == 0) are uncallable for that spot.
    Returns (x (S,B) float64, den (S,B) float64 member-gene counts).
    """
    S = norm.shape[0]
    B = bin_map.size
    x = np.zeros((S, B), dtype=np.float64)
    den = np.zeros((S, B), dtype=np.float64)
    for r0 in range(0, S, row_chunk):
        r1 = min(r0 + row_chunk, S)
        m = count_mask[r0:r1][:, gene_members]
        v = np.where(m, norm[r0:r1][:, gene_members], 0.0)
        num = np.add.reduceat(v, bin_offsets, axis=1)
        cnt = np.add.reduceat(m.astype(np.float64), bin_offsets, axis=1)
        x[np.arange(r0, r1)[:, None], bin_map[None, :]] = num
        den[np.arange(r0, r1)[:, None], bin_map[None, :]] = cnt
        del m, v, num, cnt
    with np.errstate(divide="ignore", invalid="ignore"):
        x = np.where(den > 0, x / np.where(den > 0, den, 1.0), 0.0)
    return x, den


def _col_median_rows(mat, call, col_chunk=TRIM_COL_CHUNK):
    """Per-column median over rows where call is True (NaN sentinel)."""
    n = mat.shape[1]
    out = np.zeros(n, dtype=np.float64)
    for c0 in range(0, n, col_chunk):
        c1 = min(c0 + col_chunk, n)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            v = np.where(call[:, c0:c1], mat[:, c0:c1], np.nan)
            out[c0:c1] = np.nanmedian(v, axis=0)
        del v
    return out


def _offset_clean_bins(x, call, ref_idx):
    """Baseline genome-wide-offset iterative reference cleaning (z > 4),
    redefined on the bin axis: per-bin median profile, then iteratively
    drop the reference row with the largest median |log2 ratio| score
    until z <= 4 or 2 remain."""
    refm = np.where(call[ref_idx], x[ref_idx], np.nan)
    prof = _nanmedian_cols(refm)
    del refm
    usable = np.isfinite(prof) & (prof > 0)
    if not np.any(usable):
        usable = np.ones(prof.shape, dtype=bool)
    pc = np.where(usable, PSEUDO_FRAC * np.abs(prof) + 1e-9, 1e-9)
    keep = np.arange(len(ref_idx))
    while len(keep) > 2:
        sub = np.where(call[ref_idx[keep]], x[ref_idx[keep]], np.nan)[:, usable]
        if sub.size == 0 or sub.shape[1] == 0:
            break
        with np.errstate(divide="ignore", invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med_col = np.nanmedian(sub, axis=0)
            lr = np.log2((sub + pc[usable][None, :])
                         / (med_col[None, :] + pc[usable][None, :]))
            sc = np.nanmedian(np.abs(lr), axis=1)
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


def _contam_clean_bins(x, call, keep_idx, prof, groups):
    """Drop reference spots with coherent arm-scale deviations (bin axis)."""
    keep = np.array(keep_idx, dtype=np.int64)
    if len(keep) <= 3:
        return keep
    arms = _arm_index_lists(groups)
    if not arms:
        return keep
    m_all = np.isfinite(prof) & (prof > 0)
    pc = np.where(m_all, PSEUDO_FRAC * np.abs(prof) + 1e-9, 1e-9)
    devs = np.zeros(len(keep), dtype=np.float64)
    for aidx in arms:
        aidx = np.asarray(aidx, dtype=np.int64)
        m = call[np.ix_(keep, aidx)] & m_all[aidx][None, :]
        with np.errstate(divide="ignore", invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            lr = np.log2((x[np.ix_(keep, aidx)] + pc[aidx][None, :])
                         / (prof[aidx][None, :] + pc[aidx][None, :]))
            lr = np.where(m, lr, np.nan)
            med = np.nanmedian(lr, axis=1)
        cnt = m.sum(axis=1)
        d = np.abs(np.where(np.isfinite(med), med, 0.0))
        d = np.where(cnt >= 5, d, 0.0)
        devs = np.maximum(devs, d)
    drop = np.where(devs > CONTAM_THRESH)[0]
    drop = drop[np.argsort(-devs[drop], kind="stable")]
    max_drop = max(0, len(keep) - 3)
    if len(drop) > max_drop:
        drop = drop[:max_drop]
    if len(drop):
        keep = np.delete(keep, drop)
    return keep


def _smooth_profile(rel, call, sig_eff, groups, half, tau, protect=None):
    """Variance-adaptive per-chromosome smoothing pass on the bin axis."""
    t2 = float(tau) * float(tau)
    wsum = 0.0
    ksum = []
    for _, idx in groups.items():
        idx = np.asarray(idx, dtype=np.int64)
        sub = rel[:, idx]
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
            w = np.maximum(w, protect[:, idx].astype(np.float64))
        sm = w * sub + (1.0 - w) * np.where(np.isfinite(m), m, sub)
        rel[:, idx] = sm
        wsum += float(w[ok].sum()) if ok.any() else 0.0
        ksum.append(k[ok] if ok.any() else np.empty(0))
        del sub, ok, vals, cs, cnt, s, k, m, s2, w, sm
    kk = np.concatenate(ksum) if ksum else np.empty(0)
    return rel, wsum, kk


def _depth_shrink(rel, call, sig_pois, groups, tau=DEPTH_TAU, cap=DEPTH_CAP):
    """Depth-dependent shrinkage toward the arm median (bin axis)."""
    t2 = float(tau) * float(tau)
    floor = 1.0 - float(cap)
    S = rel.shape[0]
    tot = 0
    wsum = 0.0
    pulled = 0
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
            s2 = sig_pois[r0:r1, aidx].astype(np.float64) ** 2
            w = np.maximum(t2 / (t2 + s2), floor)
            m = np.where(has, med, 0.0)[:, None]
            new = w * sub + (1.0 - w) * np.where(has[:, None], m, sub)
            rel[r0:r1, aidx] = np.where(ok, new, sub)
            if ok.any():
                tot += int(ok.sum())
                wsum += float(w[ok].sum())
                pulled += int((w[ok] < 1.0 - 1e-12).sum())
            del sub, ok, vals, med, has, s2, w, m, new
    diag = {"entries": tot, "mean_own_weight": (wsum / tot) if tot else 1.0,
            "entries_pulled": pulled}
    return rel, diag


def _bin_covariate_adjust(rel, call, ref_rows, groups, usable,
                          k_max=PC_K, min_ref_pc=MIN_REF_PC,
                          shrink=GENE_SHRINK, row_chunk=ROW_CHUNK):
    """Partial PC regression against the reference per-bin deviation
    structure (bin axis; mechanism unchanged from the gene-axis stage)."""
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

    _add(gmean - np.median(gmean))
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

    Bm = np.asarray(basis, dtype=np.float64)
    sub = rel[:, cols]
    okr = call[:, cols]
    sqB = Bm * Bm
    removed = 0.0
    cnt = 0
    for r0 in range(0, sub.shape[0], row_chunk):
        r1 = min(r0 + row_chunk, sub.shape[0])
        blk = sub[r0:r1].copy()
        m = okr[r0:r1]
        v = np.where(m, blk, 0.0)
        for j in range(K):
            bj = Bm[j]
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


def _loo_null_calibration_bins(x_ref, call_ref, groups, usable, mu, p,
                               ref_rows):
    """Leave-one-reference-out null calibration on the bin axis.

    For each (capped) cleaned reference row r, the reference baseline is
    rebuilt EXCLUDING r (exact LOO of the per-bin mean via the
    sum-minus-row identity; documented approximation to the median
    baseline), the same log2((x+p)/(mu_loo+p)) statistic and per-row
    median centering are applied, and the fold residual profile is
    stored. Products (all log2 units): per-bin offset (median over
    folds, blended 50/50 with its arm median), per-arm null band (NULL_Q
    quantile of |residual|, arm median, clipped to [LOO_BAND_MIN,
    LOO_BAND_MAX]), per-arm lam floor and the LOO sig floor.
    Disabled (nref < 2) returns zero offset / None band.
    """
    diag = {"folds": 0, "arms": 0, "defaulted_genes": 0,
            "offset_median": 0.0, "band_median": 0.0, "lam_median": 0.0}
    B = mu.size
    n = ref_rows.size
    zero = np.zeros(B, dtype=np.float64)
    if n < 2 or B == 0:
        diag["reason"] = "insufficient references for LOO"
        return zero, None, None, zero, diag

    folds = np.arange(n, dtype=np.int64)
    if n > MAX_LOO_FOLDS:
        folds = np.unique(np.linspace(0, n - 1, MAX_LOO_FOLDS).astype(np.int64))
    nf = int(folds.size)
    diag["folds"] = nf

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        ssum = np.nansum(np.where(call_ref, x_ref, np.nan), axis=0)
    cnt = call_ref.astype(np.float64).sum(axis=0)

    R = np.full((nf, B), np.nan, dtype=np.float64)
    for fi in range(nf):
        r = int(folds[fi])
        c = cnt - call_ref[r].astype(np.float64)
        srow = ssum - np.where(call_ref[r], x_ref[r], 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            mu_r = np.where(c > 0, srow / np.where(c > 0, c, 1.0), np.nan)
        mu_r = np.where(np.isfinite(mu_r) & (mu_r > 0) & usable, mu_r,
                        np.where(usable, mu, np.nan))
        with np.errstate(divide="ignore", invalid="ignore"):
            rr = np.log2((x_ref[r] + p) / (mu_r + p))
        rr = np.where(call_ref[r] & usable & np.isfinite(rr), rr, np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mrow = np.nanmedian(rr)
        R[fi] = rr - mrow if np.isfinite(mrow) else rr

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        o = np.nanmedian(R, axis=0)
        q = np.nanquantile(np.abs(R), NULL_Q, axis=0)
    o = np.where(np.isfinite(o), o, 0.0)
    q = np.where(np.isfinite(q) & (q > 0), q, np.nan)
    del R

    arms = _arm_index_lists(groups)
    diag["arms"] = len(arms)
    off_arm = np.zeros(B, dtype=np.float64)
    sig_null = np.full(B, np.nan, dtype=np.float64)
    arm_bands = []
    for aidx in arms:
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
    off = np.where(np.isfinite(q) | (o != 0.0), 0.5 * (o + off_arm), off_arm)
    diag["offset_median"] = float(np.median(off))
    diag["band_median"] = float(np.median(band))
    diag["lam_median"] = float(np.median(lam_null))
    return off, band, lam_null, sig_floor, diag


def _ref_snapshot(clean_m, call_b, cand, rel, usable, mu, p, spot_med):
    """Reference-row x snapshot for the LOO calibration.

    The LOO rebuild needs raw x_sb values of the cleaned reference rows.
    They are recovered exactly from rel, spot_med and mu: rel was built
    as log2((x+p)/(mu_eff+p)) with mu_eff = mu where usable, THEN
    per-spot median-centered (rel -= spot_med[r], unbounded median over
    callable+usable bins). Invert both steps in reverse order:
    x = (mu + p) * 2**(rel + spot_med[r]) - p on cand entries.
    Rows are restricted to the cleaned references, bounding memory at
    (nref, B).
    """
    rows = np.asarray(clean_m, dtype=np.int64)
    sm = np.asarray(spot_med, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        xs = (mu[None, :] + p) * np.power(2.0, rel[rows] + sm[rows][:, None]) - p
    xs = np.where(cand[rows] & usable[None, :], xs, 0.0)
    return xs


def estimate_relative_cna(counts, reference_mask, count_mask, chroms,
                          starts, ends, gene_ids=None, gene_to_bin=None,
                          bin_ids=None, bin_chroms=None, bin_starts=None,
                          bin_ends=None):
    counts = np.asarray(counts, dtype=np.float64)
    if counts.ndim != 2:
        raise ValueError("counts must be 2-D")
    if not np.all(np.isfinite(counts)) or np.any(counts < 0):
        raise ValueError(
            "counts must be finite, non-negative integer-valued counts")
    S, G = counts.shape
    reference_mask = _as_bool_mask(reference_mask, "reference_mask").ravel()
    if reference_mask.size != S:
        raise ValueError("reference_mask must have one entry per spot")
    count_mask = _as_bool_mask(count_mask, "count_mask")
    if count_mask.shape != counts.shape:
        raise ValueError("count_mask shape must equal counts shape")

    # --- bin axis (B1) -------------------------------------------------------
    if gene_to_bin is not None:
        g2b = np.asarray(gene_to_bin).ravel()
        if g2b.size != G:
            raise ValueError("gene_to_bin must have one entry per gene")
        try:
            g2b = g2b.astype(np.int64)
        except Exception:
            raise ValueError("gene_to_bin must be integer-valued")
        if g2b.size and (g2b.min() < 0):
            raise ValueError("gene_to_bin entries must be non-negative")
        B = int(g2b.max()) + 1 if g2b.size else 0
        if B == 0 or B > G:
            raise ValueError("bin count must satisfy 1 <= B <= G")
    else:
        # No host bin axis supplied: each gene is its own bin (B = G),
        # preserving the legacy output contract.
        g2b = np.arange(G, dtype=np.int64)
        B = G

    obs = np.where(count_mask, counts, 0.0)
    del counts
    depth = obs.sum(axis=1)
    zero_row = depth <= 0.0
    abstain = (np.zeros((S, B), dtype=np.float32),
               np.zeros((S, B), dtype=bool))
    if not np.any(depth > 0) or B == 0:
        return abstain[0], abstain[1]

    scale = float(np.median(depth[depth > 0]))
    norm = obs / np.where(depth > 0, depth, 1.0)[:, None] * scale
    del obs

    # canonical gene order (permutation-fixed member order inside bins).
    # Tied gene coordinates without a usable gene_id tie-break no longer
    # refuse the whole input (contract permits tied coordinates): fall back
    # to the SUPPLIED gene axis order, mirroring the documented bin-axis
    # fallback. The member order only fixes reduceat summation order inside
    # each bin, so the host-supplied column order is a valid canonical
    # object when coordinates alone cannot order genes.
    gene_rank = _id_rank(gene_ids, G)
    try:
        gene_groups = _chrom_groups(chroms, starts, ends, G, gene_rank)
    except ValueError as tie_ex:
        print("[candidate] warning: gene coordinates tie with no usable "
              f"id tie-break ({tie_ex}); falling back to supplied gene "
              "axis order for in-bin member ordering", file=sys.stderr)
        gene_groups = {0: np.arange(G, dtype=np.int64)}
    canon_genes = np.concatenate([np.asarray(i, dtype=np.int64)
                                  for _, i in gene_groups.items()])
    # per-bin member lists in canonical gene order
    order_rank = np.empty(G, dtype=np.int64)
    order_rank[canon_genes] = np.arange(G)
    member_lists = [[] for _ in range(B)]
    for g in np.argsort(order_rank, kind="stable"):
        member_lists[int(g2b[g])].append(int(g))
    nonempty_b = [b for b in range(B) if member_lists[b]]
    if not nonempty_b:
        return abstain[0], abstain[1]
    gene_members = np.asarray([g for b in nonempty_b for g in member_lists[b]],
                              dtype=np.int64)
    sizes = np.asarray([len(member_lists[b]) for b in nonempty_b],
                       dtype=np.int64)
    bin_offsets = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int64)
    bin_map = np.asarray(nonempty_b, dtype=np.int64)
    Bn = int(bin_map.size)

    x, den_mem = _agg_bins(norm, count_mask, gene_members, bin_offsets,
                           bin_map)
    del norm
    call_b = (den_mem > 0) & (~zero_row)[:, None]
    if not call_b.any():
        return abstain[0], abstain[1]

    # bin axis metadata restricted to nonempty bins
    def _pick(a):
        if a is None:
            return None
        a = np.asarray(a).ravel()
        if a.size != B:
            return None
        return a[bin_map]

    b_ids = _pick(bin_ids)
    b_chroms = _pick(bin_chroms)
    if b_chroms is None and chroms is not None:
        ch = np.asarray(chroms).ravel()
        try:
            ch = ch.astype(str)
            if ch.size == G:
                # chromosome of each bin's LAST member gene (canonical)
                last = gene_members[np.cumsum(sizes) - 1]
                b_chroms = ch[last]
        except Exception:
            b_chroms = None
    b_starts = _pick(bin_starts)
    b_ends = _pick(bin_ends)
    groups = _bin_groups(b_chroms, b_starts, b_ends, Bn, b_ids)

    # --- baselines (B2) ------------------------------------------------------
    ref_idx = np.where(reference_mask & ~zero_row)[0]
    iter_count = 0
    if len(ref_idx) == 0:
        # iterated robust self-baseline (registered B2 specification)
        mu = _col_median_rows(x, call_b)
        mu = np.where(np.isfinite(mu) & (mu > 0), mu, 0.0)
        usable = mu > 0
        prev = None
        keep = np.zeros(S, dtype=bool)
        for _ in range(MAD_TRIM_MAX_ITER):
            iter_count += 1
            # r_s = median over callable, usable bins of |log2 ratio|
            mfloor = np.where(usable, mu, 1.0)
            scores = np.full(S, np.nan)
            for r0 in range(0, S, ROW_CHUNK):
                r1 = min(r0 + ROW_CHUNK, S)
                mm = call_b[r0:r1]
                with np.errstate(divide="ignore", invalid="ignore"):
                    lg = np.abs(np.log2(
                        (x[r0:r1] + PSEUDO_FRAC * mfloor[None, :] + 1e-9)
                        / (mfloor[None, :] * (1.0 + PSEUDO_FRAC) + 1e-9)))
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    sc = np.nanmedian(
                        np.where(mm & usable[None, :], lg, np.nan), axis=1)
                scores[r0:r1] = sc
                del mm, lg, sc
            fin = scores[np.isfinite(scores)]
            if fin.size == 0:
                break
            s_med = float(np.median(fin))
            s_mad = 1.4826 * float(np.median(np.abs(fin - s_med)))
            cut = s_med + MAD_TRIM_K * s_mad
            new_keep = np.isfinite(scores) & (scores <= cut)
            if s_mad == 0.0:
                # zero-MAD tie guard: retain all rows tied at s_med
                new_keep = np.isfinite(scores) & (scores <= s_med)
            if int(new_keep.sum()) < MAD_TRIM_FLOOR:
                # 4-row floor: the 4 lowest-score rows (stable by index)
                fin_idx = np.where(np.isfinite(scores))[0]
                order = np.argsort(scores[fin_idx], kind="stable")
                new_keep = np.zeros(S, dtype=bool)
                new_keep[fin_idx[order[:MAD_TRIM_FLOOR]]] = True
            if prev is not None and np.array_equal(prev, new_keep):
                keep = new_keep
                break
            prev = new_keep
            keep = new_keep
            mu = _col_median_rows(x, call_b & keep[:, None])
            mu = np.where(np.isfinite(mu) & (mu > 0), mu, 0.0)
            usable = mu > 0
        n_kept = int(keep.sum())
        # final trim-score diagnostic (log2 magnitude units)
        mfloor = np.where(usable, mu, 1.0)
        sf = np.full(S, np.nan)
        for r0 in range(0, S, ROW_CHUNK):
            r1 = min(r0 + ROW_CHUNK, S)
            with np.errstate(divide="ignore", invalid="ignore"):
                lg = np.abs(np.log2(
                    (x[r0:r1] + PSEUDO_FRAC * mfloor[None, :] + 1e-9)
                    / (mfloor[None, :] * (1.0 + PSEUDO_FRAC) + 1e-9)))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                sf[r0:r1] = np.nanmedian(
                    np.where(call_b[r0:r1] & usable[None, :], lg, np.nan),
                    axis=1)
            del lg
        sfd = sf[np.isfinite(sf)]
        s_med = float(np.median(sfd)) if sfd.size else 0.0
        s_mad = (1.4826 * float(np.median(np.abs(sfd - s_med)))
                 if sfd.size else 0.0)
        del sf, sfd
        print("[candidate] inferred self-baseline (no supplied refs): "
              f"rows_retained={n_kept}/{S} iterations={iter_count} "
              f"bins_with_mu={int(usable.sum())}/{Bn}", file=sys.stderr)
        # mechanism_id 5 = iterated MAD-trimmed empty-reference baseline.
        # median/mad: per-row trim score median/MAD (log2 magnitude);
        # reference_count: retained rows; genes: bins with mu_b > 0.
        print('[bioalgo-diagnostic] {"stage":"baseline","mechanism_id":5,'
              f'"reference_count":{n_kept},'
              f'"genes":{int(usable.sum())},'
              f'"median":{s_med:.5f},"mad":{s_mad:.5f},'
              f'"zero_genes":{int(Bn - usable.sum())}}}', file=sys.stderr)
        clean_m = np.empty(0, dtype=np.int64)
        mu_fb = _col_median_rows(x, call_b)
        mu_fb = np.where(np.isfinite(mu_fb) & (mu_fb > 0), mu_fb, 0.0)
    else:
        clean_b = _offset_clean_bins(x, call_b, ref_idx)
        prof_b = _nanmedian_cols(np.where(call_b[clean_b], x[clean_b], np.nan))
        prof_b = np.where(np.isfinite(prof_b), prof_b, 0.0)
        prof_all = _nanmedian_cols(np.where(call_b[ref_idx], x[ref_idx], np.nan))
        prof_all = np.where(np.isfinite(prof_all), prof_all, 0.0)
        clean_m = _contam_clean_bins(x, call_b, clean_b, prof_b, groups)
        if len(clean_m) >= 2:
            prof_m = _nanmedian_cols(
                np.where(call_b[clean_m], x[clean_m], np.nan))
            prof_m = np.where(np.isfinite(prof_m), prof_m, 0.0)
            prof_m2 = _nanmean_cols(
                np.where(call_b[clean_m], x[clean_m], np.nan))
            prof_m2 = np.where(np.isfinite(prof_m2), prof_m2, 0.0)
            prof_m = np.where(prof_m > 0, prof_m, prof_m2)
        else:
            prof_m = prof_b
        mu = np.where(prof_m > 0, prof_m,
                      np.where(prof_b > 0, prof_b,
                               np.where(prof_all > 0, prof_all, 0.0)))
        mu = np.where(np.isfinite(mu), mu, 0.0)
        usable = mu > 0
        mu_fb = _col_median_rows(x, call_b)
        mu_fb = np.where(np.isfinite(mu_fb) & (mu_fb > 0), mu_fb, 0.0)
        n_kept = int(len(clean_m))
        print("[candidate] supplied-reference baseline: cleaned_refs="
              f"{n_kept}/{len(ref_idx)} bins_with_mu={int(usable.sum())}/{Bn}",
              file=sys.stderr)
        # mechanism_id 6 = supplied-reference per-bin median baseline.
        print('[bioalgo-diagnostic] {"stage":"baseline","mechanism_id":6,'
              f'"reference_count":{n_kept},'
              f'"genes":{int(usable.sum())},'
              f'"median":0.0,"mad":0.0,'
              f'"zero_genes":{int(Bn - usable.sum())}}}', file=sys.stderr)

    # --- per-chromosome GLOBAL recentering offset (B2) ----------------------
    # off_c = median over rows and bins in chromosome c of (x_sb - mu_b);
    # mu_b[b in c] += off_c, applied BEFORE per-spot centering and before
    # LOO / noise / gate stages, so every downstream consumer receives
    # the corrected shared baseline. A single global per-chromosome
    # offset cannot cancel a per-spot constant-chromosome signal.
    if usable.any():
        for _, idx in groups.items():
            idx = np.asarray(idx, dtype=np.int64)
            mm = call_b[:, idx] & usable[idx][None, :]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                d = np.where(mm, x[:, idx] - mu[idx][None, :], np.nan)
                off_c = np.nanmedian(d)
            if np.isfinite(off_c) and off_c != 0.0:
                mu[idx] = mu[idx] + off_c
            del mm, d

    mu_pos = mu[mu > 0]
    p = float(np.median(mu_pos)) * PSEUDO_FRAC + 1e-9 if mu_pos.size else 1e-9
    del mu_pos

    # --- entry statistic: log2((x_sb + p)/(mu_b + p)) -----------------------
    mu_eff = np.where(usable, mu, np.maximum(mu_fb, p))
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = np.log2((x + p) / (mu_eff[None, :] + p))
    rel = np.where(np.isfinite(rel), rel, 0.0)
    cand = call_b & usable[None, :]
    call = call_b.copy()

    # --- noise model (log2 units) -------------------------------------------
    nref = int(len(clean_m))
    if nref >= 3:
        rr = np.where(cand[clean_m], rel[clean_m], np.nan)
        med = _nanmedian_cols(rr)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mad = np.nanmedian(np.abs(rr - med[None, :]), axis=0)
        sig_ref = 1.4826 * mad
        sig_ref = np.where(np.isfinite(sig_ref) & (sig_ref > 0.02), sig_ref,
                           DEFAULT_SIGMA_REF)
        del rr, med, mad
    else:
        sig_ref = np.full(Bn, DEFAULT_SIGMA_REF, dtype=np.float64)

    # Depth-anchored sampling noise in log2 units: A_sb = expected absolute
    # bin expression = mu_b * member-gene count * depth/scale; delta method
    # on log2 gives sd ~ sqrt(A(1+DISP*A))/((A+p_abs)*ln2).
    n_mem = np.zeros(Bn, dtype=np.float64)
    n_mem = sizes.astype(np.float64)          # nonempty bins only
    with np.errstate(divide="ignore", invalid="ignore"):
        A = np.where(usable, mu, 0.0)[None, :] * n_mem[None, :] \
            * (depth / scale)[:, None]
    Apos = A[A > 0]
    p_abs = float(np.median(Apos)) * PSEUDO_FRAC + 1e-9 if Apos.size else 1e-9
    del Apos
    with np.errstate(divide="ignore", invalid="ignore"):
        sig_pois = np.sqrt(np.maximum(A, 0.0)
                           * (1.0 + DISP * np.maximum(A, 0.0))) \
            / ((A + p_abs) * LN2)
    sig_pois = np.where(cand & np.isfinite(sig_pois) & (sig_pois > 0),
                        sig_pois, 0.0)
    sig_eff = np.sqrt(sig_ref[None, :] ** 2 + sig_pois ** 2)

    # --- per-spot UNBOUNDED centering (median over callable bins) -----------
    masked = np.where(cand, rel, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        spot_med = np.nanmedian(masked, axis=1)
    spot_med = np.where(np.isfinite(spot_med), spot_med, 0.0)
    del masked
    fin = spot_med[np.isfinite(spot_med)]
    if fin.size:
        med_fin = float(np.median(fin))
        print("[candidate] pre-centering per-spot median: "
              f"n={int(fin.size)} median={med_fin:+.4f} "
              f"mad={1.4826 * float(np.median(np.abs(fin - med_fin))):.4f}",
              file=sys.stderr)
    rel = rel - spot_med[:, None]
    del fin

    # --- LOO null calibration (bin axis) ------------------------------------
    if nref:
        x_ref = _ref_snapshot(clean_m, call_b, cand, rel, usable, mu, p,
                              spot_med)
        call_ref = call_b[clean_m]
        off, band, lam_null, sig_floor, ldiag = _loo_null_calibration_bins(
            x_ref, call_ref, groups, usable, mu, p, clean_m)
        del x_ref, call_ref
    else:
        off, band, lam_null, sig_floor, ldiag = _loo_null_calibration_bins(
            None, None, groups, usable, mu, p,
            np.empty(0, dtype=np.int64))
    rel = rel - off[None, :]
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
    print('[bioalgo-diagnostic] {"stage":"null_calibration",'
          f'"folds":{ldiag.get("folds", 0)},'
          f'"arms":{ldiag.get("arms", 0)},'
          f'"offset_median":{ldiag.get("offset_median", 0.0):.5f},'
          f'"band_median":{ldiag.get("band_median", 0.0):.5f},'
          f'"lam_median":{ldiag.get("lam_median", 0.0):.5f},'
          f'"defaulted_genes":{ldiag.get("defaulted_genes", 0)}}}',
          file=sys.stderr)

    # --- depth-dependent shrinkage toward the arm median ---------------------
    rel, ddiag = _depth_shrink(rel, call, sig_pois, groups)
    print("[candidate] depth shrinkage: callable_entries="
          f"{ddiag['entries']} mean_own_weight="
          f"{ddiag['mean_own_weight']:.4f} entries_pulled="
          f"{ddiag['entries_pulled']} (tau={DEPTH_TAU}, cap={DEPTH_CAP})",
          file=sys.stderr)
    print('[bioalgo-diagnostic] {"stage":"shrinkage",'
          f'"entries":{ddiag["entries"]},'
          f'"entries_pulled":{ddiag["entries_pulled"]},'
          f'"mean_own_weight":{ddiag["mean_own_weight"]:.5f},'
          f'"tau":{DEPTH_TAU},"cap":{DEPTH_CAP}}}', file=sys.stderr)

    # --- bin-level covariate adjustment --------------------------------------
    rel, gdiag = _bin_covariate_adjust(rel, call, clean_m, groups, usable)
    print("[candidate] bin-covariate adjustment: directions="
          f"{gdiag.get('directions', 0)} retained_bins="
          f"{gdiag.get('genes', 0)} mean_abs_removed="
          f"{gdiag.get('mean_abs_removed', 0.0):.5f}", file=sys.stderr)

    # --- noise-standardized protection gate + smoothing ---------------------
    if band is not None:
        protect = np.zeros((S, Bn), dtype=bool)
        n_elig = 0
        n_kept = 0
        zmin = zmed = zmax = 0.0
        z_parts = []
        with np.errstate(divide="ignore", invalid="ignore"):
            for r0 in range(0, S, ABS_CHUNK):
                r1 = min(r0 + ABS_CHUNK, S)
                a = np.abs(rel[r0:r1])
                old = call[r0:r1] & (a > band[None, :])
                z = a / np.maximum(sig_pois[r0:r1], 1e-12)
                new = old & (z > Z_GATE)
                protect[r0:r1] = new
                if old.any():
                    z_parts.append(z[old])
                    n_elig += int(old.sum())
                    n_kept += int(new.sum())
                del a, old, z, new
        if z_parts:
            za = np.concatenate(z_parts)
            zmin = float(np.min(za))
            zmed = float(np.median(za))
            zmax = float(np.max(za))
            del za
        del z_parts
        print("[candidate] protection gate: band_passing="
              f"{n_elig} still_protected={n_kept} "
              f"z(|rel|/sig_pois) min/med/max="
              f"{zmin:.3f}/{zmed:.3f}/{zmax:.3f} (Z_GATE={Z_GATE})",
              file=sys.stderr)
        # mechanism_id 7 = bin-axis noise-standardized protection gate;
        # statistic = z = |rel|/sig_pois (dimensionless), threshold Z_GATE.
        print('[bioalgo-diagnostic] {"stage":"intervention",'
              '"mechanism_id":7,'
              f'"selected":{n_kept},"eligible":{n_elig},'
              f'"changed":{n_elig - n_kept},'
              f'"statistic_min":{zmin:.5f},'
              f'"statistic_median":{zmed:.5f},'
              f'"statistic_max":{zmax:.5f},'
              f'"threshold":{float(Z_GATE)},'
              '"mean_absolute_change":0.0}', file=sys.stderr)
    else:
        protect = None
    rel, wsum, kk = _smooth_profile(rel, call, sig_eff, groups,
                                     SMOOTH_HALF, SMOOTH_TAU, protect)
    del sig_eff
    if kk.size:
        print('[bioalgo-diagnostic] {"stage":"smoothing",'
              f'"entries":{int(kk.size)},'
              f'"mean_own_weight":{wsum / kk.size:.5f},'
              f'"median_neighbors":{float(np.median(kk)):.1f},'
              f'"half_window":{SMOOTH_HALF},'
              f'"tau":{SMOOTH_TAU}}}', file=sys.stderr)

    # --- capped soft-threshold shrinkage -------------------------------------
    lam = np.clip(LAMBDA_FACTOR * sig_pois, 0.0, LAMBDA_CAP)
    rel = np.sign(rel) * np.maximum(np.abs(rel) - lam, 0.0)
    del lam

    # --- null-band soft threshold (inside band only, sign-symmetric) --------
    if band is not None:
        a = np.abs(rel)
        inb = a < band[None, :]
        l = np.minimum(lam_null[None, :], a)
        rel = np.where(inb, np.sign(rel) * (a - l), rel)
        del a, inb, l

    # --- information gate + LOO null shrinkage -------------------------------
    if band is not None:
        band_g = np.asarray(band, dtype=np.float64)
    else:
        band_g = np.full(Bn, DEFAULT_BAND, dtype=np.float64)

    gated = 0
    D_REF = 0.0
    gate_src = "none"
    d_rq = np.full(Bn, np.nan)
    # Depth-gate anchor population: cleaned reference rows when supplied;
    # otherwise the B2 iterated-MAD-retained self-baseline rows (the best
    # available diploid-like row set), so the gate also fires on the
    # reference-free path instead of being structurally disabled there.
    if nref:
        gate_rows = np.asarray(clean_m, dtype=np.int64)
        gate_src = "supplied_refs"
    else:
        gate_rows = (np.where(keep)[0] if keep is not None
                     else np.empty(0, dtype=np.int64))
        gate_src = "inferred_baseline_rows"
    if gate_rows.size:
        if gate_rows.size > MAX_LOO_FOLDS:
            grows = np.unique(np.linspace(0, gate_rows.size - 1,
                                          MAX_LOO_FOLDS).astype(np.int64))
        else:
            grows = np.arange(gate_rows.size, dtype=np.int64)
        gref = gate_rows[grows]
        dref_mat = A[gref]                       # (<=400, Bn) copy
        mref = call_b[gref] & (dref_mat > 0)
        vals = dref_mat[mref]
        D_REF = float(np.median(vals)) if vals.size else 0.0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            d_rq = np.nanquantile(np.where(mref, dref_mat, np.nan),
                                  GATE_DEPTH_Q, axis=0)
        del dref_mat, mref, vals
    if not (D_REF > 0):
        avals = A[A > 0]
        D_REF = float(np.median(avals)) if avals.size else 0.0
        del avals

    if np.any(np.isfinite(d_rq) & (np.nan_to_num(d_rq) > 0)):
        floor = np.where(np.isfinite(d_rq) & (d_rq > 0),
                         GATE_FLOOR_FRAC * np.nan_to_num(d_rq, nan=0.0,
                                                         posinf=0.0),
                         np.inf)
        below = call & (A < floor[None, :])
        n_below = int(below.sum())
        max_gate = int(np.floor(GATE_MAX_FRAC * float(call.sum())))
        if n_below > max_gate and n_below > 0:
            if groups:
                canon = np.concatenate([np.asarray(i, dtype=np.int64)
                                        for _, i in groups.items()])
            else:
                canon = np.arange(Bn, dtype=np.int64)
            canon_rank = np.empty(Bn, dtype=np.int64)
            canon_rank[canon] = np.arange(Bn)
            bi = np.where(below)
            dv = A[bi]
            order = np.lexsort((canon_rank[bi[1]], dv))
            sel = order[:max(0, max_gate)]
            new_below = np.zeros_like(below)
            new_below[bi[0][sel], bi[1][sel]] = True
            below = new_below
            n_below = int(below.sum())
        call = call & ~below
        gated = n_below
    del d_rq

    w_mean = 1.0
    if D_REF > 0:
        t2 = float(NSHRINK_TAU) * float(NSHRINK_TAU)
        wsum2 = 0.0
        wcnt = 0
        for r0 in range(0, S, ROW_CHUNK):
            r1 = min(r0 + ROW_CHUNK, S)
            with np.errstate(divide="ignore", invalid="ignore"):
                d = A[r0:r1]
                ratio = D_REF / np.where(d > 0, d, 1.0)
                ratio = np.where(d > 0, np.clip(ratio, 1.0,
                                                NSHRINK_RATIO_CAP),
                                 NSHRINK_RATIO_CAP)
                s2 = (band_g[None, :] ** 2) * ratio
                w = t2 / (t2 + s2)
            m = call[r0:r1]
            rel[r0:r1] = np.where(m, w * rel[r0:r1], rel[r0:r1])
            if m.any():
                wsum2 += float(w[m].sum())
                wcnt += int(m.sum())
            del d, ratio, s2, w, m
        w_mean = (wsum2 / wcnt) if wcnt else 1.0
    del A, x, den_mem, mu_eff
    print("[candidate] gate+shrink: gated_entries="
          f"{gated} null-shrink mean_weight_on_own_value={w_mean:.4f} "
          f"(tau={NSHRINK_TAU}, D_REF={D_REF:.4g}, gate_anchor="
          f"{gate_src}, anchor_rows={int(gate_rows.size)})", file=sys.stderr)

    call = call & np.isfinite(rel)
    rel = np.where(call, np.clip(rel, -8.0, 8.0), 0.0)
    if Bn < B:
        # host bins with no member gene: emit as uncallable zero columns so
        # the output shape is exactly (S, B) over the SUPPLIED bin axis
        rel_full = np.zeros((S, B), dtype=np.float64)
        call_full = np.zeros((S, B), dtype=bool)
        rel_full[:, bin_map] = rel
        call_full[:, bin_map] = call
        return rel_full.astype(np.float32), call_full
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
        print(f"input rejected: counts unreadable under allow_pickle=False: "
              f"{ex}", file=sys.stderr)
        return 2
    if counts.ndim != 2:
        print("counts must be 2-D", file=sys.stderr)
        return 2

    def _abstain_and_fail(msg, shape=None):
        print(msg, file=sys.stderr)
        try:
            sh = shape if shape is not None else counts.shape
            _write_abstention(args.output, sh)
            print(f"wrote abstention {args.output}: callable 0/"
                  f"{int(np.prod(sh))}", file=sys.stderr)
        except Exception as wex:
            print(f"could not write abstention output: {wex}",
                  file=sys.stderr)
        return 2

    try:
        cm = np.asarray(d["count_mask"])
    except Exception as ex:
        return _abstain_and_fail(
            f"input rejected: count_mask unreadable under "
            f"allow_pickle=False: {ex}")
    if cm.shape != counts.shape:
        return _abstain_and_fail(
            "input rejected: count_mask shape must equal counts shape")

    g2b = None
    try:
        chroms = d["chromosomes"] if "chromosomes" in d.files else None
        starts = d["starts"] if "starts" in d.files else None
        ends = d["ends"] if "ends" in d.files else None
        gene_ids = d["gene_ids"] if "gene_ids" in d.files else None
        reference_mask = d["reference_mask"]
        b_ids = b_chroms = b_starts = b_ends = None
        if "gene_to_bin" in d.files:
            g2b = np.asarray(d["gene_to_bin"])
            b_ids = d["bin_ids"] if "bin_ids" in d.files else None
            b_chroms = d["bin_chromosomes"] \
                if "bin_chromosomes" in d.files else None
            b_starts = d["bin_starts"] if "bin_starts" in d.files else None
            b_ends = d["bin_ends"] if "bin_ends" in d.files else None
        rel, call = estimate_relative_cna(
            counts, reference_mask, cm,
            chroms, starts, ends, gene_ids, gene_to_bin=g2b,
            bin_ids=b_ids, bin_chroms=b_chroms, bin_starts=b_starts,
            bin_ends=b_ends)
    except (ValueError, TypeError) as ex:
        return _abstain_and_fail(f"input rejected: {ex}")

    S = counts.shape[0]
    if g2b is not None:
        try:
            gg = np.asarray(g2b).ravel().astype(np.int64)
            Bexp = int(gg.max()) + 1 if gg.size else 0
        except Exception:
            Bexp = counts.shape[1]
    else:
        Bexp = counts.shape[1]
    expected = (S, Bexp)
    if rel.shape != expected or call.shape != expected:
        return _abstain_and_fail(
            "internal error: output shapes do not equal (spots, bins)",
            shape=expected)
    if not np.all(np.isfinite(rel)):
        return _abstain_and_fail(
            "internal error: non-finite relative_cna entries", shape=expected)
    payload = {"relative_cna": rel.astype(np.float32),
               "callable_mask": call.astype(bool)}
    np.savez_compressed(args.output, **payload)
    print(f"wrote {args.output}: callable {int(call.sum())}/{call.size} "
          f"shape={expected}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
