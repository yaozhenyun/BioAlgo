#!/usr/bin/env python3
"""Robust median-based bin-level relative CNA estimator (alt-C-robustbin-morph).

CLI: candidate.py --input OBSERVATIONS_NPZ --output PREDICTIONS_NPZ
Accepted design: per-spot assayed-total size factors, robust reference gene
profile (supplied with contamination trimming, or iteratively trimmed inferred
median), early aggregation onto host bins, per-spot median recentering, exact
within-chromosome running-median smoothing (window 3), and a strictly additive
10% H&E morphology shrink when an aligned image is available. Outputs
relative_cna (S,B) log2_relative_expression, callable_mask (S,B) and a
tumor_score heuristic.
"""

import argparse
import json

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree

CHUNK_GENES = 2000
SHRINK = 0.1
HE_RADIUS_PX = 150.0
HE_MIN_NEIGHBORS = 3
TRIM_KEEP = 0.9
INFER_KEEP = 0.6
INFER_ITERS = 3


def _diag(stage, **fields):
    rec = {"stage": stage}
    rec.update(fields)
    print("[bioalgo-diagnostic] " + json.dumps(rec, sort_keys=True))


def _get(d, key, default=None):
    v = d.get(key, None)
    return default if v is None else v


def _as_counts(counts):
    if not np.issubdtype(counts.dtype, np.integer):
        raise ValueError("counts must be integer")
    if counts.size and int(counts.max()) <= np.iinfo(np.int32).max:
        return counts.astype(np.int32)
    return counts.astype(np.int64)


def _gene_profile(counts, count_mask, rows, m_gene, bin_bounds, n_bins):
    """m_g (bin-sorted order) = median over `rows` of c_jg/s_j for assayed
    entries; genes with no assayed row or zero median get m_g_eff: the median
    of data-positive m in the same host bin (data medians fixed first, no
    feedback; else 1.0)."""
    G = m_gene.size
    ms = np.full(G, np.nan)
    srows = m_gene[rows].astype(np.float64)
    for start in range(0, G, CHUNK_GENES):
        end = min(start + CHUNK_GENES, G)
        sub = counts[np.ix_(rows, range(start, end))].astype(np.float64)
        msk = count_mask[np.ix_(rows, range(start, end))]
        den = (msk * srows[:, None]).astype(np.float64)
        vals = np.divide(sub, np.where(den > 0, den, 1.0),
                         out=np.zeros_like(sub), where=den > 0)
        with np.errstate(invalid="ignore"):
            mg = np.nanmedian(np.where(den > 0, vals, np.nan), axis=0)
        mg = np.where(np.isfinite(mg), mg, np.nan)
        mg[mg == 0] = np.nan
        ms[start:end] = mg
        del sub, msk, den, vals
    for b in range(n_bins):
        a, e = bin_bounds[b]
        if e <= a:
            continue
        seg = ms[a:e]
        good = seg[np.isfinite(seg)]
        fill = float(np.median(good)) if good.size else 1.0
        seg[~np.isfinite(seg)] = fill
        ms[a:e] = seg
    return ms


def _aggregate(counts, count_mask, s, ms, bin_bounds, S, n_bins):
    """y_ib = mean over eligible genes of log2((c+1)/(s_i*(m_g+1))); n_ib =
    count of eligible genes. Gene chunks <= CHUNK_GENES; no full S x G float
    matrix is materialized."""
    G = ms.size
    y = np.zeros((S, n_bins), dtype=np.float64)
    n = np.zeros((S, n_bins), dtype=np.int32)
    si = s.astype(np.float64)[:, None]
    for start in range(0, G, CHUNK_GENES):
        end = min(start + CHUNK_GENES, G)
        sub = counts[:, start:end].astype(np.float64)
        msk = count_mask[:, start:end]
        denom = si * (ms[start:end][None, :] + 1.0)
        x = np.log2((sub + 1.0) / np.where(denom > 0, denom, 1.0)) * msk
        lo = int(np.searchsorted([a for a, _ in bin_bounds], start, side="right")) - 1
        for b in range(max(lo, 0), n_bins):
            a, e = bin_bounds[b]
            if a >= end:
                break
            seg = slice(a - start, min(e, end) - start)
            if seg.stop <= seg.start:
                continue
            xseg = x[:, seg]
            # canonical, permutation-invariant summation order: sort each
            # row's multiset of masked log2 values ascending and sum left to
            # right (identical multisets are identical summand sequences, so
            # the float64 partial-sum order is identical regardless of
            # within-bin gene-column permutation or tied coordinates)
            y[:, b] += np.sort(xseg, axis=1).sum(axis=1)
            n[:, b] += msk[:, seg].sum(axis=1)
        del sub, msk, denom, x
    pos = n > 0
    y[pos] /= n[pos]
    return y, n


def _smooth(y, n, bin_chromosomes):
    """Per-spot median recentering over callable bins, then exact
    within-chromosome running median (window 3, uncallable members dropped,
    no cross-chromosome borrowing, no zero filling, no outward propagation)."""
    valid = n > 0
    with np.errstate(invalid="ignore"):
        r = np.nanmedian(np.where(valid, y, np.nan), axis=1)
    r = np.where(np.isfinite(r), r, 0.0)
    yc = y - r[:, None]
    B = y.shape[1]
    same_prev = np.zeros(B, dtype=bool)
    same_prev[1:] = bin_chromosomes[1:] == bin_chromosomes[:-1]
    v = np.where(valid, yc, np.nan)
    v0 = np.full_like(yc, np.nan)
    v2 = np.full_like(yc, np.nan)
    v0[:, 1:] = np.where(same_prev[1:] & valid[:, :-1], yc[:, :-1], np.nan)
    v2[:, :-1] = np.where(same_prev[:-1] & valid[:, 1:], yc[:, 1:], np.nan)
    with np.errstate(invalid="ignore"):
        zm = np.nanmedian(np.stack([v0, v, v2], axis=0), axis=0)
    z = np.where(valid, zm, np.nan)
    return z, r


def _depths(counts, count_mask, rows, s, ms):
    """D_j = median over assayed genes of |log2((c+1)/(s*(m+1)))|."""
    G = ms.size
    si = s.astype(np.float64)[:, None]
    pieces = []
    for start in range(0, G, CHUNK_GENES):
        end = min(start + CHUNK_GENES, G)
        sub = counts[:, start:end].astype(np.float64)
        msk = count_mask[:, start:end]
        denom = si * (ms[start:end][None, :] + 1.0)
        x = np.log2((sub + 1.0) / np.where(denom > 0, denom, 1.0))
        pieces.append(np.abs(np.where(msk, x, np.nan)))
        del sub, msk, denom, x
    with np.errstate(invalid="ignore"):
        D = np.nanmedian(np.concatenate(pieces, axis=1), axis=1)
    return np.where(np.isfinite(D), D, 0.0)


def _trim(D, rows, keep_frac):
    """Value-threshold cut: retain every row with D <= the k-th smallest D
    value (k = max(1, floor(keep_frac*N))). The k-th order statistic of the
    D multiset is invariant to spot ordering, so the retained set is a
    deterministic function of the D values only; ties at the boundary
    retain all tied rows."""
    if rows.size == 0:
        return rows
    k = max(1, int(np.floor(keep_frac * rows.size)))
    dvals = D[rows]
    thresh = np.partition(dvals, k - 1)[k - 1]
    return rows[dvals <= thresh]


def _reference(counts, count_mask, s, eligible, reference_mask, ms_order,
               bin_bounds, n_bins, bin_chromosomes, S):
    rows = np.array([], dtype=int)
    if reference_mask is not None and reference_mask.any():
        rows = np.where(reference_mask & eligible)[0]
    if rows.size:
        ms = _gene_profile(counts, count_mask, rows, s, bin_bounds, n_bins)
        if rows.size >= 20:
            D = _depths(counts, count_mask, rows, s, ms)
            keep = _trim(D, rows, TRIM_KEEP)
            ms = _gene_profile(counts, count_mask, keep, s, bin_bounds, n_bins)
        return ms, "supplied"
    E = np.where(eligible)[0]
    ms = _gene_profile(counts, count_mask, E, s, bin_bounds, n_bins)
    if E.size >= 4:
        for _ in range(INFER_ITERS):
            y, n = _aggregate(counts, count_mask, s, ms, bin_bounds, S, n_bins)
            z, _ = _smooth(y, n, bin_chromosomes)
            with np.errstate(invalid="ignore"):
                D = np.nanmedian(np.where(n > 0, np.abs(z), np.nan), axis=1)
            D = np.where(np.isfinite(D), D, 0.0)
            H = _trim(D, E, INFER_KEEP)
            ms = _gene_profile(counts, count_mask, H, s, bin_bounds, n_bins)
    return ms, "inferred"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    d = np.load(args.input, allow_pickle=False)
    counts = _as_counts(d["counts"])
    count_mask = d["count_mask"].astype(bool)
    S, G = counts.shape
    if count_mask.shape != (S, G):
        raise ValueError("count_mask shape mismatch")
    gene_to_bin = d["gene_to_bin"].astype(np.int64).ravel()
    if gene_to_bin.shape != (G,):
        raise ValueError("gene_to_bin shape mismatch")
    bin_ids = d["bin_ids"]
    n_bins = int(bin_ids.shape[0])
    bin_chromosomes = np.asarray(d["bin_chromosomes"])
    if gene_to_bin.size and (gene_to_bin.min() < 0 or gene_to_bin.max() >= n_bins):
        raise ValueError("gene_to_bin out of range")
    reference_mask = _get(d, "reference_mask")
    if reference_mask is not None:
        reference_mask = reference_mask.astype(bool).ravel()
    spatial_valid = _get(d, "spatial_valid_mask")
    spatial_valid = (np.ones(S, dtype=bool) if spatial_valid is None
                     else spatial_valid.astype(bool).ravel())
    image_available = bool(_get(d, "image_available", False))
    image_mask = _get(d, "image_mask")
    image_mask = (np.zeros(S, dtype=bool) if image_mask is None
                  else image_mask.astype(bool).ravel())
    image_coordinates = _get(d, "image_coordinates")

    # work in bin-sorted gene order so each bin's genes are contiguous
    order = np.argsort(gene_to_bin, kind="stable")
    counts = np.ascontiguousarray(counts[:, order])
    count_mask = np.ascontiguousarray(count_mask[:, order])
    st = np.searchsorted(gene_to_bin[order], np.arange(n_bins), side="left")
    en = np.searchsorted(gene_to_bin[order], np.arange(n_bins), side="right")
    bin_bounds = list(zip(st.tolist(), en.tolist()))

    # size factor: total ASSAYED count per spot; exact int64 sum is
    # invariant to gene-column permutation, cast to float64 afterwards
    s = (counts.astype(np.int64) * count_mask).sum(axis=1).astype(np.float64)
    eligible = s > 0

    ms, refpath = _reference(counts, count_mask, s, eligible, reference_mask,
                             order, bin_bounds, n_bins, bin_chromosomes, S)
    y, n = _aggregate(counts, count_mask, s, ms, bin_bounds, S, n_bins)
    z, _ = _smooth(y, n, bin_chromosomes)
    callable_mask = eligible[:, None] & (n > 0)
    final = np.where(callable_mask, z, 0.0)

    _diag("smoothing", mechanism_id=0, entries=int(callable_mask.sum()),
          half_window=1)

    # H&E morphology shrink: strictly additive; RNA-only when image absent
    he_elig = image_available & image_mask & spatial_valid
    he_sel = 0
    he_changed = 0
    stats = [0.0, 0.0, 0.0]
    mean_abs = 0.0
    if image_available and he_elig.any():
        idx = np.where(he_elig)[0]
        tree = cKDTree(np.asarray(image_coordinates, dtype=np.float64)[idx])
        pairs = tree.query_pairs(HE_RADIUS_PX, output_type="ndarray")
        if pairs.size:
            E = idx.size
            ri = np.concatenate([pairs[:, 0], pairs[:, 1]])
            cj = np.concatenate([pairs[:, 1], pairs[:, 0]])
            Nmat = sparse.csr_matrix((np.ones(ri.size), (ri, cj)),
                                     shape=(E, E))
            nb = np.asarray(Nmat.sum(axis=1)).ravel()
            act = nb >= HE_MIN_NEIGHBORS
            he_sel = int(act.sum())
            Z = np.where(callable_mask[idx], final[idx], 0.0)
            V = callable_mask[idx].astype(np.float64)
            sums = np.asarray(Nmat @ Z)
            cnts = np.asarray(Nmat @ V)
            safe = cnts > 0
            nmean = np.divide(sums, np.where(safe, cnts, 1.0),
                              out=np.zeros_like(sums), where=safe)
            delta = SHRINK * (nmean - final[idx])
            apply = act[:, None] & safe
            newv = np.where(apply, final[idx] + delta, final[idx])
            changed = apply & (np.abs(delta) > 0)
            he_changed = int(changed.sum())
            if he_changed:
                ad = np.abs(delta[changed])
                stats = [float(ad.min()), float(np.median(ad)), float(ad.max())]
                mean_abs = float(ad.mean())
            final[idx] = np.where(callable_mask[idx], newv, 0.0)
    _diag("intervention", mechanism_id=1, selected=he_sel,
          eligible=int(he_elig.sum()), changed=he_changed,
          statistic_min=stats[0], statistic_median=stats[1],
          statistic_max=stats[2], threshold=HE_MIN_NEIGHBORS,
          mean_absolute_change=mean_abs)

    with np.errstate(invalid="ignore"):
        t = np.nanmean(np.where(callable_mask, np.abs(final), np.nan), axis=1)
    t = np.where(np.isfinite(t), t, 0.0)
    tumor_score = t / (t + 0.25)

    final = np.asarray(final, dtype=np.float64)
    final[~callable_mask] = 0.0
    if not np.all(np.isfinite(final[callable_mask])):
        raise RuntimeError("non-finite value in callable region")

    np.savez_compressed(args.output, relative_cna=final,
                        callable_mask=callable_mask.astype(bool),
                        tumor_score=tumor_score.astype(np.float64))


if __name__ == "__main__":
    main()
