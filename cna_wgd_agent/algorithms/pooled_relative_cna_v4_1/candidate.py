#!/usr/bin/env python3
"""Chromosome-local pooled-count relative CNA estimator (engineering candidate).

CLI: candidate.py --input OBSERVATIONS_NPZ --output PREDICTIONS_NPZ
Uses counts, genomic gene order (chromosomes/starts/ends), reference_mask,
count_mask. Output: relative_cna (log2 pooled observed / pooled reference),
callable_mask. No WGD or integer copy-state claim is made.
"""
import argparse
import sys

import numpy as np

WINDOW = 15  # genes per centered pooling window


def _chrom_groups(chroms, starts, ends, G):
    """Per-chromosome column indices, each sorted by genomic position."""
    if chroms is None:
        return {0: np.arange(G)}
    chroms = np.asarray(chroms).astype(str).ravel()
    if len(chroms) != G:
        return {0: np.arange(G)}
    s = np.asarray(starts, dtype=float).ravel() if starts is not None and len(np.asarray(starts).ravel()) == G else np.arange(G, dtype=float)
    e = np.asarray(ends, dtype=float).ravel() if ends is not None and len(np.asarray(ends).ravel()) == G else s
    pos = np.where(np.isfinite(s), s, np.where(np.isfinite(e), e, np.arange(G, dtype=float)))
    groups = {}
    for c in np.unique(chroms):
        idx = np.where(chroms == c)[0]
        groups[c] = idx[np.argsort(pos[idx], kind="stable")]
    return groups


def _pooled(num, den, p):
    """log2 ratio of pooled counts AFTER pooling, with count-scale pseudocount."""
    return np.log2((num + p) / (den + p))


def _window_cumsum(mat, half):
    """Centered running sums along axis=1 via cumulative sums (window <= 2*half+1)."""
    c = np.cumsum(mat, axis=1)
    c = np.concatenate([np.zeros((c.shape[0], 1), dtype=c.dtype), c], axis=1)
    n = mat.shape[1]
    lo = np.maximum(0, np.arange(n) - half)
    hi = np.minimum(n, np.arange(n) + half + 1)
    return c[:, hi] - c[:, lo]


def estimate_relative_cna(counts, reference_mask, count_mask, chroms, starts, ends):
    counts = np.asarray(counts, dtype=np.float64)
    S, G = counts.shape
    reference_mask = np.asarray(reference_mask, dtype=bool).ravel()
    count_mask = np.asarray(count_mask, dtype=bool)
    if count_mask.shape != counts.shape:
        count_mask = (count_mask.reshape(counts.shape)
                      if count_mask.size == counts.size else np.ones_like(counts, bool))
    obs = np.where(count_mask, counts, 0.0)
    depth = obs.sum(axis=1)
    zero_row = depth <= 0

    # depth normalization to a common scale (counts-per-median-depth)
    scale = np.median(depth[depth > 0]) if np.any(depth > 0) else 1.0
    norm = obs / np.where(depth > 0, depth, 1.0)[:, None] * scale

    ref_idx = np.where(reference_mask & ~zero_row)[0]
    if len(ref_idx) == 0:
        return np.zeros((S, G)), np.zeros((S, G), bool), None

    # usable genes: expressed above noise in the reference aggregate
    ref_mat = np.where(count_mask[ref_idx], norm[ref_idx], np.nan)
    ref_prof = np.nanmean(ref_mat, axis=0)
    usable = np.isfinite(ref_prof) & (ref_prof > 0)

    # light robustness: drop reference spots with coherent genome-wide offset
    keep = np.arange(len(ref_idx))
    while len(keep) > 2:
        sub = np.where(count_mask[ref_idx[keep]], norm[ref_idx[keep]], np.nan)[:, usable]
        with np.errstate(divide="ignore", invalid="ignore"):
            lr = np.log2((sub + 1.0) / (np.nanmedian(sub, axis=0)[None, :] + 1.0))
        sc = np.nanmedian(lr, axis=1)
        med, mad = np.median(sc), 1.4826 * np.median(np.abs(sc - np.median(sc))) + 1e-6
        z = np.abs(sc - med) / mad
        w = int(np.argmax(z))
        if z[w] <= 4.0:
            break
        keep = np.delete(keep, w)
    clean = ref_idx[keep]
    ref_mat = np.where(count_mask[clean], norm[clean], np.nan)
    ref_prof = np.nanmean(ref_mat, axis=0)
    usable = np.isfinite(ref_prof) & (ref_prof > 0)

    groups = _chrom_groups(chroms, starts, ends, G)
    half = WINDOW // 2
    rel = np.zeros((S, G))
    call = np.zeros((S, G), bool)
    pooled_den_all = []
    pooled_num_all = []

    # first pass: pooled sums per (spot, window) to set a data-scale pseudocount
    chrom_slices = {}
    for c, idx in groups.items():
        M = count_mask[:, idx] & usable[idx][None, :]
        num = _window_cumsum(np.where(M, norm[:, idx], 0.0), half)
        den = _window_cumsum(np.where(M, ref_prof[idx][None, :], 0.0), half)
        chrom_slices[c] = (idx, M, num, den)
        pooled_num_all.append(num)
        pooled_den_all.append(den)
    num_all = np.concatenate(pooled_num_all, axis=1)
    den_all = np.concatenate(pooled_den_all, axis=1)
    pos = den_all[den_all > 0]
    p = float(np.median(pos)) * 0.02 + 1e-6 if pos.size else 1.0

    rel_flat = np.zeros((S, 0))
    den_flat = np.zeros((S, 0))
    for c, (idx, M, num, den) in chrom_slices.items():
        # numerator/denominator masked identically: same gene set per spot-window
        nonempty = (den > 0) & (_window_cumsum(M.astype(float), half) > 0)
        r = _pooled(num, den, p)
        r = np.where(nonempty, r, 0.0)
        rel[:, idx] = r
        call[:, idx] = nonempty & M & (~zero_row)[:, None]
        den_flat = np.concatenate([den_flat, den], axis=1) if den_flat.shape[1] else den
    rel = np.where(call, np.clip(rel, -8.0, 8.0), 0.0)

    # uncertainty from observed references (replicate spread of pooled ratios)
    nref = max(len(clean), 1)
    if nref >= 3:
        rr = rel[clean]
        sd = 1.4826 * np.median(np.abs(rr - np.median(rr, axis=0))[None, :], axis=0) \
            if False else 1.4826 * np.median(np.abs(rr - np.median(rr, axis=0)), axis=0)
        sd = np.where(np.isfinite(sd) & (sd > 1e-3), sd, 0.25) * np.sqrt(max(1.0, 4.0 / nref))
        tumor = np.mean(np.abs(rel) > 3.0 * sd[None, :], axis=1)
        base = float(np.median(tumor[clean]))
        tscore = np.clip((tumor - base) / max(1e-6, 1.0 - base), 0.0, 1.0)
    else:
        tscore = None
    return rel, call, tscore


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
    counts = np.asarray(d["counts"])
    if counts.ndim != 2:
        return 2
    chroms = d["chromosomes"] if "chromosomes" in d.files else None
    starts = d["starts"] if "starts" in d.files else None
    ends = d["ends"] if "ends" in d.files else None
    rel, call, ts = estimate_relative_cna(
        counts, d["reference_mask"], d["count_mask"], chroms, starts, ends)
    assert rel.shape == counts.shape and call.shape == counts.shape
    assert np.all(np.isfinite(rel))
    payload = {"relative_cna": rel.astype(np.float32), "callable_mask": call.astype(bool)}
    np.savez_compressed(args.output, **payload)
    print(f"wrote {args.output}: callable {int(call.sum())}/{call.size}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
