#!/usr/bin/env python3
"""candidate.py -- robust median log2 relative CNA with optional H&E-gated smoothing.

Implements experiment C-robust-median-log2-fused exactly as specified in
experiment.json /specification/algorithm_steps (steps 1-11). Standalone CLI:
    candidate.py --input OBSERVATIONS_NPZ --output PREDICTIONS_NPZ
Outputs (spots, B) relative_cna (log2 relative expression) and callable_mask,
plus optional tumor_score (spots,) in [0,1]. No truth, patient, filename or
scenario information enters inference.
"""

import argparse
import sys

import numpy as np
from scipy.special import erf
from scipy.spatial import cKDTree

GENE_CHUNK = 2048
BIN_CHUNK = 4096
HALF_WINDOW = 2          # W = 5 consecutive bins (step 7)
K_NEIGHBORS = 6          # step 8
COS_GATE = 0.5           # step 8 cosine gate threshold
PATCH_HALF = 16          # 32x32 truncated patch (step 8)
MIN_PATCH_PIXELS = 16    # >=16 valid pixels else RNA-only path
MECH_SMOOTHING = 0
MECH_HE_GATE = 1


def _mad(v):
    """1.4826 * median(|v - median(v)|) over finite values; NaN if <2 values."""
    v = v[np.isfinite(v)]
    if v.size < 2:
        return float('nan')
    return float(1.4826 * np.median(np.abs(v - np.median(v))))


def _trimmed_median(vals, n):
    """10%-trimmed median: trim k = floor(0.1*n) extremes per side if n >= 10,
    else plain median (review R1: floor rounding)."""
    k = int(0.1 * n) if n >= 10 else 0
    if 2 * k >= n:
        return float(np.median(vals))
    s = np.sort(vals)
    return float(np.median(s[k:n - k]))


def _diag(stage, mech, **fields):
    rec = {'stage': stage}
    if mech is not None:
        rec['mechanism_id'] = mech
    rec.update({k: v for k, v in fields.items() if v is not None})
    sys.stdout.write('[bioalgo-diagnostic] ' + str(rec) + '\n')
    sys.stdout.flush()


def load_input(path):
    with np.load(path, allow_pickle=False) as z:
        arr = {k: z[k] for k in z.files}
    counts = np.ascontiguousarray(arr['counts'])
    S, G = counts.shape
    count_mask = np.ascontiguousarray(arr['count_mask'].astype(bool))
    reference_mask = arr.get('reference_mask')
    reference_mask = (np.zeros(S, dtype=bool) if reference_mask is None
                      else reference_mask.astype(bool).ravel())
    gene_to_bin = arr['gene_to_bin'].astype(np.int64).ravel()
    B = int(arr['bin_ids'].shape[0])
    bin_chroms = arr['bin_chromosomes']
    image_available = bool(np.asarray(arr.get('image_available', False)).reshape(-1)[0])
    img = None
    if image_available:
        image_rgb = arr.get('image_rgb')
        if image_rgb is not None and image_rgb.size > 0 and image_rgb.shape[0] > 0:
            img = image_rgb
        else:
            image_available = False
    image_mask = (np.zeros(S, dtype=bool) if arr.get('image_mask') is None
                  else arr['image_mask'].astype(bool).ravel())
    image_coordinates = arr.get('image_coordinates')
    coordinates = arr.get('coordinates')
    spatial_valid = arr.get('spatial_valid_mask')
    spatial_valid = (np.ones(S, dtype=bool) if spatial_valid is None
                     else np.asarray(spatial_valid).astype(bool).ravel())
    return dict(counts=counts, count_mask=count_mask,
                reference_mask=reference_mask, gene_to_bin=gene_to_bin, B=B,
                bin_chroms=bin_chroms, S=S, G=G,
                image_available=image_available, image_rgb=img,
                image_mask=image_mask,
                image_coordinates=(None if image_coordinates is None
                                   else np.asarray(image_coordinates, dtype=float)),
                coordinates=(None if coordinates is None
                             else np.asarray(coordinates, dtype=float)),
                spatial_valid=spatial_valid)


def aggregate_to_bins(data):
    """Steps 2-3: chunked gene pass for per-spot totals T(s) and bin aggregates
d (S,B) int64 depth and a (S,B) int32 assayed-gene counts. No (S,G) float temp."""
    counts, count_mask = data['counts'], data['count_mask']
    S, G = counts.shape
    gene_to_bin, B = data['gene_to_bin'], data['B']
    T = np.zeros(S, dtype=np.int64)
    d = np.zeros((S, B), dtype=np.int64)
    a = np.zeros((S, B), dtype=np.int32)
    spot_idx = np.arange(S)
    for g0 in range(0, G, GENE_CHUNK):
        g1 = min(G, g0 + GENE_CHUNK)
        cm = count_mask[:, g0:g1]
        cc = counts[:, g0:g1]
        T += (cc * cm).sum(axis=1, dtype=np.int64)
        bins = gene_to_bin[g0:g1]
        flat = (spot_idx[:, None] * B + bins[None, :]).ravel()
        np.add.at(d.ravel(), flat, (cc * cm).ravel())
        np.add.at(a.ravel(), flat, cm.astype(np.int32).ravel())
        del cm, cc, flat
    data['T'], data['d'], data['a'] = T, d, a
    data['positive'] = T > 0


def normalize_bins(data):
    """Step 4: x(s,b) = (d+1)/(T+A) on assayed bins of positive-depth rows;
NaN elsewhere."""
    S, B = data['S'], data['B']
    T, a, d = data['T'], data['a'], data['d']
    pos = data['positive']
    x = np.full((S, B), np.nan, dtype=np.float64)
    denom = (T + a.sum(axis=1, dtype=np.int64)).astype(np.float64)
    for b0 in range(0, B, BIN_CHUNK):
        b1 = min(B, b0 + BIN_CHUNK)
        val = (d[:, b0:b1] + 1).astype(np.float64) / denom[:, None]
        val[~pos, :] = np.nan
        val[a[:, b0:b1] < 1] = np.nan
        x[:, b0:b1] = val
        del val
    data['x'] = x


def reference_profile(data):
    """Step 5: robust R(b) with contamination guard. Returns (R, mode_str)."""
    x, pos = data['x'], data['positive']
    B = x.shape[1]
    ref = data['reference_mask'] & pos
    n_r = int(ref.sum())
    ref_R = None
    if n_r >= 3:
        xr = x[ref, :]
        ref_R = np.full(B, np.nan)
        guard_A, guard_B, counted = [], [], []
        for b in range(B):
            col = xr[:, b]
            fin = col[np.isfinite(col)]
            if fin.size >= 1:
                ref_R[b] = _trimmed_median(fin, fin.size)
            coh = x[pos, b]
            coh = coh[np.isfinite(coh)]
            if fin.size >= 2 and coh.size >= 2:
                counted.append(b)
                guard_A.append(_mad(fin))
                guard_B.append(_mad(coh))
        use_ref = True
        if counted:
            A = np.asarray(guard_A)
            Bm = np.asarray(guard_B)
            if (A > 3.0 * Bm).mean() > 0.5:
                use_ref = False
        if use_ref:
            with np.errstate(invalid='ignore'):
                cohR = np.nanmedian(x[pos, :], axis=0)
            noinfo = ~np.isfinite(ref_R)
            ref_R[noinfo] = cohR[noinfo]
            if np.isfinite(ref_R).any():
                return ref_R, 'supplied'
    # inferred cohort reference (also the n_r in {0,1,2} fallback)
    with np.errstate(invalid='ignore'):
        R = np.nanmedian(x[pos, :] if pos.any() else x, axis=0)
    if not np.isfinite(R).any():
        return R, 'empty'
    if not pos.sum() >= 3:
        # per-bin median over assayed spots, fallback to global median
        g = float(np.nanmedian(x[np.isfinite(x)])) if np.isfinite(x).any() else float('nan')
        with np.errstate(invalid='ignore'):
            R = np.where(np.isfinite(R), R, g)
    return R, 'inferred'


def chrom_segments(bin_chroms):
    """Contiguous (start, end) bin index ranges per chromosome."""
    segs = []
    start = 0
    n = len(bin_chroms)
    for i in range(1, n + 1):
        if i == n or bin_chroms[i] != bin_chroms[start]:
            segs.append((start, i))
            start = i
    return segs


def log2_ratios(data, R):
    """Step 6: r(s,b) = log2(x/R) on assayed bins of positive-depth spots."""
    S, B = data['S'], data['B']
    r = np.full((S, B), np.nan, dtype=np.float64)
    with np.errstate(invalid='ignore', divide='ignore'):
        for b0 in range(0, B, BIN_CHUNK):
            b1 = min(B, b0 + BIN_CHUNK)
            r[:, b0:b1] = np.log2(data['x'][:, b0:b1] / R[None, b0:b1])
    return r


def smooth_genomic(r, segs):
    """Step 7: per-spot running median over up to W=5 same-chromosome bins,
restricted to finite r; NaN center bins stay NaN. Exact, chunked over bins."""
    S, B = r.shape
    y = np.full((S, B), np.nan, dtype=np.float64)
    Wd = 2 * HALF_WINDOW + 1
    for (s0, e0) in segs:
        L = e0 - s0
        st = np.full((Wd, S, L), np.nan)
        for k, off in enumerate(range(-HALF_WINDOW, HALF_WINDOW + 1)):
            a0 = max(0, -off)
            a1 = min(L, L - off)
            if a1 <= a0:
                continue
            st[k, :, a0:a1] = r[:, s0 + a0 + off:s0 + a1 + off]
        y[:, s0:e0] = np.nanmedian(st, axis=0)
        del st
    return y


def patch_features(rgb, coords):
    """Step 8: 11-dim per-spot patch feature (8-bin hue histogram + mean RGB).
NaN in slot 0 marks a feature with insufficient patch content."""
    H, W = rgb.shape[0], rgb.shape[1]
    feats = np.zeros((coords.shape[0], 11), dtype=np.float64)
    for i in range(coords.shape[0]):
        cx = int(np.round(coords[i, 0]))
        cy = int(np.round(coords[i, 1]))
        patch = rgb[max(0, cy - PATCH_HALF):min(H, cy + PATCH_HALF),
                    max(0, cx - PATCH_HALF):min(W, cx + PATCH_HALF), :]
        npx = patch.shape[0] * patch.shape[1]
        if npx < MIN_PATCH_PIXELS:
            feats[i, 0] = np.nan
            continue
        pf = patch.astype(np.float64) / 255.0
        rr, gg, bb = pf[..., 0], pf[..., 1], pf[..., 2]
        maxc = pf.max(axis=2)
        minc = pf.min(axis=2)
        delta = maxc - minc
        hue = np.zeros_like(maxc)
        nz = delta > 0
        cr = (maxc == rr) & nz
        cg = (maxc == gg) & nz
        cb = (maxc == bb) & nz
        hue[cr] = (((gg - bb) / delta)[cr]) % 6.0
        hue[cg] = (((bb - rr) / delta)[cg]) + 2.0
        hue[cb] = (((rr - gg) / delta)[cb]) + 4.0
        hue = (hue * 60.0) % 360.0
        idx = np.minimum((hue // 45.0).astype(np.int64), 7)
        hist = np.bincount(idx.ravel(), minlength=8)[:8].astype(np.float64) / npx
        feats[i, :8] = hist
        feats[i, 8:] = pf.reshape(-1, 3).mean(axis=0)
    return feats


def he_fused(y, data):
    """Step 8: H&E-gated spatial median fusion -> z (self always included)."""
    S, B = y.shape
    z = y.copy()
    elig = (data['image_mask'] & data['spatial_valid']).copy()
    ic = data['image_coordinates']
    rgb = data['image_rgb']
    if ic is None or rgb is None or not data['image_available']:
        _diag('intervention', MECH_HE_GATE, selected=0,
              eligible=int(np.count_nonzero(data['image_mask'] & data['spatial_valid'])),
              changed=0, statistic_min=0.0, statistic_median=0.0,
              statistic_max=0.0, threshold=float(COS_GATE))
        return z
    H, W = rgb.shape[0], rgb.shape[1]
    inb = ((ic[:, 0] >= 0) & (ic[:, 0] < W)
           & (ic[:, 1] >= 0) & (ic[:, 1] < H))
    elig &= inb
    idx = np.nonzero(elig)[0]
    if idx.size >= 3:
        feats = patch_features(rgb, ic[idx])
        ok = np.isfinite(feats).all(axis=1)
        idx = idx[ok]
        feats = feats[ok]
    changed = 0
    diff_vals = []
    if idx.size >= 3:
        norms = np.linalg.norm(feats, axis=1)
        norms[norms == 0] = 1.0
        fn = feats / norms[:, None]
        coords = data['coordinates'] if data['coordinates'] is not None else ic
        tree = cKDTree(coords[idx])
        kq = min(K_NEIGHBORS + 4, idx.size)
        dist, nbr = tree.query(coords[idx], k=kq)
        if nbr.ndim == 1:
            nbr = nbr[:, None]
            dist = dist[:, None]
        for j in range(idx.size):
            s = idx[j]
            order = np.lexsort((idx[nbr[j]], np.maximum(dist[j], 0.0)))
            cand = nbr[j][order][:K_NEIGHBORS]
            cand_g = idx[cand]
            sims = fn[j] @ fn[cand].T
            keep = cand_g[sims >= COS_GATE]
            if keep.size < 2:
                keep = cand_g  # per-spot un-gated fallback (review R5)
            keep = np.unique(np.concatenate((np.array([s]), keep)))
            for b0 in range(0, B, BIN_CHUNK):
                b1 = min(B, b0 + BIN_CHUNK)
                vals = y[keep, b0:b1]
                with np.errstate(invalid='ignore'):
                    z[s, b0:b1] = np.nanmedian(vals, axis=0)
            row = z[s] - y[s]
            m = np.isfinite(row)
            changed += int(np.count_nonzero(m & (row != 0.0)))
            if m.any():
                diff_vals.append(np.abs(row[m]))
    if diff_vals:
        dv = np.concatenate(diff_vals)
        _diag('intervention', MECH_HE_GATE, selected=int(idx.size),
              eligible=int(np.count_nonzero(data['image_mask'] & data['spatial_valid'])),
              changed=int(changed), statistic_min=float(dv.min()),
              statistic_median=float(np.median(dv)), statistic_max=float(dv.max()),
              threshold=float(COS_GATE))
    else:
        _diag('intervention', MECH_HE_GATE, selected=int(idx.size),
              eligible=int(np.count_nonzero(data['image_mask'] & data['spatial_valid'])),
              changed=0, statistic_min=0.0, statistic_median=0.0,
              statistic_max=0.0, threshold=float(COS_GATE))
    return z


def uncertainty(z, callable_mask, positive):
    """Step 9: sigma(s) robust MAD scale and tumor_score (Gaussian-null
heuristic; 0.5 for zero-total rows is an uninformative abstention midpoint)."""
    S = z.shape[0]
    sigma = np.ones(S, dtype=np.float64)
    tumor = np.full(S, 0.5, dtype=np.float64)
    pooled = []

    def score(t, sg):
        return float(np.clip(
            2.0 * (1.0 - 0.5 * (1.0 + erf(t / (sg * np.sqrt(2.0))))),
            0.0, 1.0))

    for s in range(S):
        if not positive[s]:
            continue
        vals = z[s][callable_mask[s]]
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            continue
        m = float(np.median(vals))
        dev = np.abs(vals - m)
        sg = 1.4826 * float(np.median(dev))
        pooled.append(sg)
        if sg > 0:
            sigma[s] = sg
            tumor[s] = score(float(dev.max()), sg)
    if pooled:
        pm = float(np.median(pooled))
        if pm > 0:
            for s in range(S):
                if positive[s] and sigma[s] == 1.0:
                    vals = z[s][callable_mask[s]]
                    vals = vals[np.isfinite(vals)]
                    if vals.size > 0:
                        m = float(np.median(vals))
                        sigma[s] = pm
                        tumor[s] = score(float(np.abs(vals - m).max()), pm)
    return sigma, tumor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', required=True)
    ap.add_argument('--output', required=True)
    args = ap.parse_args()

    data = load_input(args.input)
    aggregate_to_bins(data)
    normalize_bins(data)
    R, mode = reference_profile(data)
    S, B = data['S'], data['B']
    a, pos = data['a'], data['positive']

    if mode == 'empty' or not np.isfinite(R).any():
        rel = np.zeros((S, B), dtype=np.float64)
        call = np.zeros((S, B), dtype=bool)
        np.savez_compressed(args.output, relative_cna=rel,
                            callable_mask=call,
                            tumor_score=np.full(S, 0.5, dtype=np.float64))
        return

    r = log2_ratios(data, R)
    data['x'] = None  # release (S,B) x before smoothing allocates y
    y = smooth_genomic(r, chrom_segments(data['bin_chroms']))
    r = None
    _diag('smoothing', MECH_SMOOTHING, entries=int(S * B),
          median_neighbors=float(2 * HALF_WINDOW + 1),
          half_window=float(HALF_WINDOW),
          tau=float(np.median(np.abs(y[np.isfinite(y)])))
          if np.isfinite(y).any() else 0.0)

    z = he_fused(y, data) if data['image_available'] else y
    y = None

    call = pos[:, None] & (a >= 1) & np.isfinite(z)
    rel = np.where(call, z, 0.0).astype(np.float64)
    _, tumor = uncertainty(z, call, pos)
    tumor = tumor.astype(np.float64)
    z = None
    np.savez_compressed(args.output, relative_cna=rel, callable_mask=call,
                        tumor_score=tumor)


if __name__ == '__main__':
    main()
