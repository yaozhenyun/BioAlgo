#!/usr/bin/env python3
"""Bin-level RNA CNA, clone consensus and model-conditional WGD histories."""
import argparse
import json
import sys
import warnings
from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp
from scipy.spatial import cKDTree

warnings.filterwarnings('ignore', message='All-NaN slice encountered')
EPS = 1e-8
LOG2 = np.log(2.0)


def diagnostic(stage, mechanism, **values):
    values = {k: (int(v) if isinstance(v, (int, np.integer, bool, np.bool_)) else float(v))
              for k, v in values.items()}
    values.update(stage=stage, mechanism_id=mechanism)
    print('[bioalgo-diagnostic] ' + json.dumps(values, allow_nan=False, separators=(',', ':')), file=sys.stderr)


def mask_array(x, shape, name):
    a = np.asarray(x)
    if a.shape != shape or a.dtype.kind != 'b':
        raise ValueError(name + ' must be a boolean array of the specified shape')
    return a


def axis(d, name, length):
    if name not in d.files:
        raise ValueError('missing ' + name)
    a = np.asarray(d[name])
    if a.ndim != 1 or len(a) != length:
        raise ValueError('invalid axis ' + name)
    return a


def validate_axes(d, s, g):
    if 'bin_ids' not in d.files:
        raise ValueError('missing bin_ids')
    bid = np.asarray(d['bin_ids'])
    if bid.ndim != 1 or bid.size == 0 or np.unique(bid).size != bid.size:
        raise ValueError('invalid bin_ids')
    b = len(bid)
    gb = axis(d, 'gene_to_bin', g)
    if gb.dtype.kind not in 'iu' or np.any(gb < 0) or np.any(gb >= b):
        raise ValueError('invalid gene_to_bin')
    gc = axis(d, 'chromosomes', g)
    gs = axis(d, 'starts', g)
    ge = axis(d, 'ends', g)
    ids = axis(d, 'gene_ids', g)
    if np.unique(ids).size != g:
        raise ValueError('gene_ids must be unique')
    bc = axis(d, 'bin_chromosomes', b)
    bs = axis(d, 'bin_starts', b)
    be = axis(d, 'bin_ends', b)
    bn = axis(d, 'bin_gene_counts', b)
    if bn.dtype.kind not in 'iu' or np.any(bn <= 0) or np.any(bn > 25):
        raise ValueError('invalid bin_gene_counts')
    try:
        gs = gs.astype(np.float64); ge = ge.astype(np.float64)
        bs = bs.astype(np.float64); be = be.astype(np.float64)
    except (ValueError, TypeError):
        raise ValueError('invalid coordinates')
    if not (np.all(np.isfinite(gs)) and np.all(np.isfinite(ge)) and
            np.all(np.isfinite(bs)) and np.all(np.isfinite(be))):
        raise ValueError('nonfinite genomic coordinates')
    if np.any(gs > ge) or np.any(bs > be):
        raise ValueError('reversed genomic interval')
    if not np.array_equal(np.bincount(gb.astype(np.int64), minlength=b), bn):
        raise ValueError('bin membership counts disagree')
    if np.any(gc != bc[gb]) or np.any(gs < bs[gb]) or np.any(ge > be[gb]):
        raise ValueError('gene interval inconsistent with bin')
    # Bin membership is host-owned; IDs only establish a stable accumulation order.
    order = np.lexsort((ids, gb))
    cuts = np.r_[0, np.cumsum(bn.astype(np.int64))]
    members = [order[cuts[j]:cuts[j + 1]] for j in range(b)]
    chromosomes = []
    for name in np.unique(bc):
        ix = np.flatnonzero(bc == name)
        ix = ix[np.lexsort((bid[ix], be[ix], bs[ix]))]
        chromosomes.append(ix)
    return b, members, chromosomes


def chunks(g, s, budget=4 * 1024 * 1024):
    width = max(1, min(g, budget // max(8 * s, 1)))
    for lo in range(0, g, width):
        yield slice(lo, min(g, lo + width))


def row_depth_and_q(counts, mask):
    s, g = counts.shape
    depth = np.zeros(s, dtype=np.float64)
    for sl in chunks(g, s):
        c = counts[:, sl]
        if np.any(c < 0):
            raise ValueError('negative counts')
        depth += np.einsum('ij,ij->i', c, mask[:, sl], dtype=np.float64)
    pos = depth > 0
    q = np.zeros(g, dtype=np.float64)
    safe = np.where(pos, depth, 1.0)
    for sl in chunks(g, s):
        x = counts[:, sl].astype(np.float64)
        x /= safe[:, None]
        x[~(mask[:, sl] & pos[:, None])] = np.nan
        z = np.nanmedian(x, axis=0)
        q[sl] = np.where(np.isfinite(z), z, 0.0)
    if q.sum() > 0:
        q /= q.sum()
    else:
        q.fill(1.0 / g)
    q = 0.99 * q + 0.01 / g
    mass = np.zeros(s, dtype=np.float64)
    for sl in chunks(g, s):
        mass += mask[:, sl] @ q[sl]
    scale = np.ones(s, dtype=np.float64)
    scale[pos] = depth[pos] / mass[pos]
    return depth, pos, q, scale


def aggregate_counts(counts, mask, members, positive, scale):
    s = counts.shape[0]; b = len(members)
    a = np.zeros((s, b), np.float32)
    call = np.zeros((s, b), bool)
    # Row blocking keeps advanced-indexing copies bounded even for extreme S.
    for j, idx in enumerate(members):
        block = max(1, (4 * 1024 * 1024) // max(16 * len(idx), 1))
        for lo in range(0, s, block):
            hi = min(s, lo + block)
            m = mask[lo:hi, idx]
            c = counts[lo:hi, idx]
            n = m.sum(axis=1)
            total = np.einsum('ij,ij->i', c, m, dtype=np.float64)
            good = (n > 0) & positive[lo:hi]
            call[lo:hi, j] = good
            a[lo:hi, j] = np.divide(total, scale[lo:hi] * np.maximum(n, 1),
                                     out=np.zeros(hi - lo), where=good)
    return a, call


def broad_features(y, call, chromosomes):
    """Five-bin contiguous means, excluding unsupported emissions."""
    s, b = y.shape
    columns = []
    for ix in chromosomes:
        for k in range(0, len(ix), 5):
            jj = ix[k:k + 5]
            m = call[:, jj]
            n = m.sum(axis=1)
            v = (y[:, jj] * m).sum(axis=1) / np.maximum(n, 1)
            columns.append(np.where(n > 0, v, np.nan))
    if not columns:
        return np.zeros((s, 0), dtype=np.float32)
    return np.asarray(columns, dtype=np.float32).T


def provisional_reference(a, call, pos, supplied, chromosomes):
    s, b = a.shape
    # A provisional per-bin pooled median is used solely for selection.
    base = np.zeros(b, dtype=np.float64)
    for j in range(b):
        z = a[call[:, j], j]
        base[j] = np.median(z) if z.size else 0.0
    p = np.zeros_like(a)
    for j in range(b):
        p[:, j] = np.log2((a[:, j] + EPS) / (base[j] + EPS))
    for i in np.flatnonzero(pos):
        m = call[i]
        if np.any(m):
            p[i, m] -= np.median(p[i, m])
        p[i, ~m] = 0
    f = broad_features(p, call, chromosomes)
    eligible = supplied & pos
    used = np.zeros(s, dtype=bool)
    spread = np.zeros(s, dtype=np.float64)
    noise = np.zeros(s, dtype=np.float64)
    for i in np.flatnonzero(pos):
        z = f[i, np.isfinite(f[i])]
        spread[i] = np.median(np.abs(z)) if z.size else 0.0
        diffs = []
        for ix in chromosomes:
            ok = call[i, ix[1:]] & call[i, ix[:-1]]
            if np.any(ok):
                diffs.extend(np.abs(np.diff(p[i, ix])[ok]).tolist())
        noise[i] = max(0.08, (np.median(diffs) / 0.954) if diffs else 0.15)
    separation = 0.0
    if np.any(supplied):
        ix = np.flatnonzero(eligible)
        if ix.size == 1:
            # Compare a singleton to the provisional pooled profile; an isolated
            # obvious broad deviation has no independent corroborating reference.
            i = ix[0]
            if spread[i] <= max(0.25, 3.0 * noise[i] / np.sqrt(5.0)):
                used[i] = True
        elif ix.size:
            center = np.nanmedian(f[ix], axis=0)
            distances = np.zeros(ix.size)
            for k, i in enumerate(ix):
                valid = np.isfinite(f[i]) & np.isfinite(center)
                distances[k] = np.median(np.abs(f[i, valid] - center[valid])) if valid.any() else np.inf
            med = float(np.median(distances))
            mad = float(np.median(np.abs(distances - med)))
            threshold = max(0.25, med + 4.0 * max(1.4826 * mad, 0.03))
            coherence = max(0.25, 3.0 * float(np.median(noise[ix])) / np.sqrt(5.0))
            if med <= coherence:
                used[ix[distances <= threshold]] = True
            separation = threshold
    else:
        ix = np.flatnonzero(pos & (call.sum(axis=1) >= min(5, b)))
        if ix.size >= 3:
            best = float(np.min(spread[ix])); tail = float(np.percentile(spread[ix], 80))
            sigma = float(np.median(noise[ix])) / np.sqrt(5.0)
            threshold = max(0.12, best + 2.0 * sigma)
            flat = ix[spread[ix] <= threshold]
            separation = tail - best
            if flat.size >= 2 and best <= max(0.15, 2.0 * sigma) and separation > max(0.20, 3.0 * sigma):
                used[flat] = True
    diagnostic('intervention', 1, eligible=int((eligible if np.any(supplied) else pos).sum()),
               selected=int(used.sum()), changed=int(((eligible & ~used).sum()) if np.any(supplied) else used.sum()),
               statistic_min=float(np.min(spread[pos])) if pos.any() else 0.0,
               statistic_median=float(np.median(spread[pos])) if pos.any() else 0.0,
               statistic_max=float(np.max(spread[pos])) if pos.any() else 0.0,
               threshold=float(separation), mean_absolute_change=0.0)
    return used, noise, separation


@dataclass(frozen=True)
class Calibration:
    mask: np.ndarray
    q: np.ndarray
    r: np.ndarray
    rvar: np.ndarray
    supported: np.ndarray
    null_sigma: float


def fit_calibration(counts, mask, scale, q, used, noise):
    s, g = counts.shape
    r = q.copy()
    rv = 4.0 * q * q
    supported = np.zeros(g, bool)
    rows = np.flatnonzero(used)
    if rows.size:
        width = max(1, min(g, (4 * 1024 * 1024) // max(8 * rows.size, 1)))
        for lo in range(0, g, width):
            hi = min(g, lo + width)
            c = counts[rows, lo:hi].astype(np.float64)
            m = mask[rows, lo:hi]
            x = c / scale[rows, None]
            x[~m] = np.nan
            n = m.sum(axis=0)
            med = np.nanmedian(x, axis=0)
            mad = np.nanmedian(np.abs(x - med), axis=0)
            sample = np.where(m, c / (scale[rows, None] ** 2), 0.0).sum(axis=0)
            ok = n > 0
            supported[lo:hi] = ok
            r[lo:hi] = np.where(ok, np.nan_to_num(med, nan=0.0), q[lo:hi])
            # Sampling variance is explicit even for one observed reference.
            v = (np.pi / 2.0) * sample / np.maximum(n, 1) ** 2
            v += np.where(n > 1, (1.4826 * np.nan_to_num(mad, nan=0.0)) ** 2 / np.maximum(n, 1), 0.0)
            rv[lo:hi] = np.where(ok, v, 4.0 * q[lo:hi] ** 2)
    sig = max(0.08, float(np.median(noise[used])) if rows.size else
              (float(np.median(noise)) if noise.size else 0.15))
    for x in (used, q, r, rv, supported):
        x.setflags(write=False)
    diagnostic('baseline', 0, reference_count=int(rows.size), genes=g,
               median=float(np.median(r)) if g else 0.0,
               mad=float(np.median(np.abs(r - np.median(r)))) if g else 0.0,
               zero_genes=int((~supported).sum()))
    return Calibration(used, q, r, rv, supported, sig)


def calibrated_profiles(a, call, counts, mask, members, scale, calibration):
    s, b = a.shape
    y = np.zeros((s, b), np.float32)
    v = np.zeros((s, b), np.float32)
    for j, idx in enumerate(members):
        block = max(1, (4 * 1024 * 1024) // max(16 * len(idx), 1))
        for lo in range(0, s, block):
            hi = min(s, lo + block)
            m = mask[lo:hi, idx]
            n = m.sum(axis=1)
            den = np.maximum(n, 1)
            e = (m @ calibration.r[idx]) / den
            ev = (m @ calibration.rvar[idx]) / (den * den)
            obs = a[lo:hi, j].astype(np.float64)
            sample = obs / (scale[lo:hi] * den)
            yy = np.log2((obs + EPS) / (e + EPS))
            vv = (sample / (obs + EPS) ** 2 + ev / (e + EPS) ** 2) / (LOG2 * LOG2)
            # Null overdispersion and an explicit conservative scarce-reference floor.
            vv += calibration.null_sigma ** 2
            vv = np.clip(vv, 0.08 ** 2, 100.0)
            good = call[lo:hi, j]
            y[lo:hi, j] = np.where(good, yy, 0.0)
            v[lo:hi, j] = np.where(good, vv, 100.0)
    for i in range(s):
        good = call[i]
        if good.any():
            y[i, good] -= np.median(y[i, good])
    return y, v


def fused_profiles(y, v, call, chromosomes, sigma):
    """Batched Huber-IRLS/ADMM fused fit; no emission at missing bins."""
    s = y.shape[0]
    lam = 0.7 / max(sigma, 0.08)
    rho = 1.0 / max(sigma * sigma, 0.0064)
    for ix in chromosomes:
        n = len(ix)
        if n <= 1:
            continue
        block = max(1, min(s, (2 * 1024 * 1024) // max(n * 8, 1)))
        for lo in range(0, s, block):
            hi = min(s, lo + block)
            obs = y[lo:hi, ix].astype(np.float64)
            vv = v[lo:hi, ix].astype(np.float64)
            present = call[lo:hi, ix]
            x = obs.copy()
            z = np.diff(x, axis=1)
            u = np.zeros_like(z)
            for it in range(12):
                resid = np.abs(x - obs)
                robust = np.minimum(1.0, 2.5 * np.sqrt(vv) / np.maximum(resid, 1e-12))
                w = present * robust / vv
                diag = w + 2.0 * rho + 1e-8
                diag[:, 0] -= rho; diag[:, -1] -= rho
                zu = z - u
                rhs = w * obs
                rhs[:, :-1] -= rho * zu
                rhs[:, 1:] += rho * zu
                # Thomas solver for each independent row, vectorized across rows.
                cp = np.empty((hi - lo, n - 1), dtype=np.float64)
                dp = np.empty_like(rhs)
                cp[:, 0] = -rho / diag[:, 0]
                dp[:, 0] = rhs[:, 0] / diag[:, 0]
                for k in range(1, n):
                    denom = diag[:, k] + rho * cp[:, k - 1]
                    if k < n - 1:
                        cp[:, k] = -rho / denom
                    dp[:, k] = (rhs[:, k] + rho * dp[:, k - 1]) / denom
                x[:, -1] = dp[:, -1]
                for k in range(n - 2, -1, -1):
                    x[:, k] = dp[:, k] - cp[:, k] * x[:, k + 1]
                dx = np.diff(x, axis=1)
                t = dx + u
                z = np.sign(t) * np.maximum(np.abs(t) - lam / rho, 0.0)
                u += dx - z
            y[lo:hi, ix] = np.where(present, x, 0.0).astype(np.float32)
    return y


def feature_windows(chromosomes, b):
    width = max(1, int(np.ceil(b / 32.0)))
    while True:
        windows = [ix[k:k + width] for ix in chromosomes for k in range(0, len(ix), width)]
        if len(windows) <= 32 or width >= b:
            break
        width += 1
    if len(windows) > 32:
        # More than 32 chromosomes: group adjacent chromosome windows rather
        # than discarding any, only for projection, never for smoothing.
        windows = [np.concatenate([windows[i] for i in part])
                   for part in np.array_split(np.arange(len(windows)), 32) if len(part)]
    return windows


def make_features(y, v, call, windows):
    s = y.shape[0]
    f = np.zeros((s, len(windows)), np.float32)
    fv = np.full_like(f, np.inf)
    for k, ix in enumerate(windows):
        block = max(1, (2 * 1024 * 1024) // max(16 * len(ix), 1))
        for lo in range(0, s, block):
            hi = min(s, lo + block)
            m = call[lo:hi, ix]
            w = m / np.maximum(v[lo:hi, ix], 0.0064)
            sw = w.sum(axis=1)
            f[lo:hi, k] = np.divide((w * y[lo:hi, ix]).sum(axis=1), sw,
                                    out=np.zeros(hi - lo), where=sw > 0)
            fv[lo:hi, k] = np.divide(1.0, sw, out=np.full(hi - lo, np.inf), where=sw > 0)
    return f, fv


def cluster_profiles(f, fv, positive, used, sigma):
    s, nf = f.shape
    labels = np.full(s, -1, dtype=np.int32)
    if nf == 0:
        diagnostic('branch_coverage', 4, selected=0, eligible=0)
        return labels
    valid = np.isfinite(fv)
    burden = np.sqrt(np.sum(np.where(valid, f * f, 0.0), axis=1) / np.maximum(valid.sum(axis=1), 1))
    threshold = max(0.12, sigma / np.sqrt(5.0))
    eligible = positive & ~used & (valid.sum(axis=1) > 0) & (burden > threshold)
    rows = np.flatnonzero(eligible)
    diagnostic('branch_coverage', 4, selected=int(np.sum(eligible & ~np.all(valid, axis=1))), eligible=int(rows.size))
    if not rows.size:
        return labels

    def center(ix):
        m = valid[ix]
        n = m.sum(axis=0)
        total = np.where(m, f[ix], 0.0).sum(axis=0, dtype=np.float64)
        return np.divide(total, n, out=np.zeros(nf, dtype=float), where=n > 0), n > 0

    def distances(x, observed, centers, support):
        # Compare all competing centroids on the same jointly observed windows.
        common = observed & np.all(support, axis=0)
        n = common.sum(axis=1)
        enough = (n > 0) & (n * 2 >= observed.sum(axis=1))
        result = np.full((x.shape[0], len(centers)), np.inf, dtype=np.float32)
        for k in range(len(centers)):
            ss = np.where(common, (x - centers[k]) ** 2, 0.0).sum(axis=1)
            np.divide(ss, n, out=result[:, k], where=enough)
        return result

    groups = [rows]
    # Seed and fit splits using only observed windows, with incomparable rows unresolved.
    while len(groups) < min(12, rows.size):
        best = None
        for gi, ix in enumerate(groups):
            if ix.size < 4:
                continue
            x = f[ix]
            m = valid[ix]
            n = m.sum(axis=0)
            mu = np.divide(np.where(m, x, 0.0).sum(axis=0, dtype=np.float64), n,
                           out=np.zeros(nf, dtype=float), where=n > 0)
            var = np.divide(np.where(m, (x - mu) ** 2, 0.0).sum(axis=0), n,
                            out=np.zeros(nf, dtype=float), where=n >= 2)
            k = int(np.argmax(var))
            if n[k] < 2 or var[k] <= 0:
                continue
            available = np.flatnonzero(m[:, k])
            i0 = available[np.argmin(x[available, k])]
            i1 = available[np.argmax(x[available, k])]
            centers = np.asarray([x[i0], x[i1]], dtype=float)
            support = np.asarray([m[i0], m[i1]])
            assign = np.full(ix.size, -1, dtype=np.int32)
            for _ in range(8):
                dist = distances(x, m, centers, support)
                comparable = np.isfinite(dist[:, 0])
                assign = np.where(comparable, np.argmin(dist, axis=1), -1)
                if np.sum(assign == 0) < 2 or np.sum(assign == 1) < 2:
                    break
                c0, s0 = center(ix[assign == 0])
                c1, s1 = center(ix[assign == 1])
                centers = np.asarray([c0, c1]); support = np.asarray([s0, s1])
            if np.sum(assign == 0) < 2 or np.sum(assign == 1) < 2:
                continue
            shared = support[0] & support[1]
            if not np.any(shared) or 2 * shared.sum() < max(support[0].sum(), support[1].sum()):
                continue
            separation = float(np.sqrt(np.mean((centers[0, shared] - centers[1, shared]) ** 2)))
            penalty = max(0.16, 2.5 * sigma / np.sqrt(5.0),
                          2.0 * float(np.sqrt(np.median(np.minimum(fv[ix][m], 1.0)))))
            merit = separation - penalty
            if merit > 0 and (best is None or merit > best[0]):
                best = (merit, gi, ix[assign == 0], ix[assign == 1])
        if best is None:
            break
        _, gi, g0, g1 = best
        groups[gi] = g0; groups.append(g1)
    for k, ix in enumerate(groups):
        labels[ix] = k
    # Four global updates; incomparable or weakly separated rows remain unresolved.
    for _ in range(4):
        cs = [center(np.flatnonzero(labels == k) if np.any(labels == k) else groups[k])
              for k in range(len(groups))]
        centers = np.asarray([item[0] for item in cs])
        support = np.asarray([item[1] for item in cs])
        dist = np.empty((rows.size, len(groups)), dtype=np.float32)
        block = max(1, (2 * 1024 * 1024) // max(8 * nf, 1))
        for lo in range(0, rows.size, block):
            hi = min(rows.size, lo + block)
            idx = rows[lo:hi]
            dist[lo:hi] = distances(f[idx], valid[idx], centers, support)
        nearest = np.argmin(dist, axis=1)
        comparable = np.isfinite(dist[:, 0])
        ambiguous = ~comparable
        if len(groups) > 1:
            sorted_d = np.sort(dist[comparable], axis=1)
            ambiguous[comparable] = ((sorted_d[:, 1] - sorted_d[:, 0]) <
                                     (0.25 * sorted_d[:, 1]))
        labels[rows] = np.where(ambiguous, -1, nearest)
    ids = np.unique(labels[labels >= 0])
    for new, old in enumerate(ids):
        labels[labels == old] = new
    return labels


def morphology_factors(d, f, fv, labels):
    s = labels.size
    factor = np.ones(s, np.float32)
    eligible_count = active = possible = 0
    if 'image_available' not in d.files or not bool(np.asarray(d['image_available']).item()):
        return factor, eligible_count, active, possible
    for key in ('image_rgb', 'image_coordinates', 'image_mask', 'section_ids'):
        if key not in d.files:
            return factor, eligible_count, active, possible
    img = np.asarray(d['image_rgb']); xy = np.asarray(d['image_coordinates'], dtype=float)
    im = mask_array(d['image_mask'], (s,), 'image_mask')
    spatial = (mask_array(d['spatial_valid_mask'], (s,), 'spatial_valid_mask')
               if 'spatial_valid_mask' in d.files else np.ones(s, dtype=bool))
    section = axis(d, 'section_ids', s)
    if img.ndim != 3 or img.shape[2] != 3 or img.dtype != np.uint8 or xy.shape != (s, 2):
        raise ValueError('invalid image arrays')
    h, w = img.shape[:2]
    ok = im & spatial & np.all(np.isfinite(xy), axis=1) & (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
    eligible_count = int(ok.sum())
    texture = np.zeros((s, 6), np.float32)
    for i in np.flatnonzero(ok):
        x, y = np.floor(xy[i]).astype(int)
        patch = img[max(y - 3, 0):min(y + 4, h), max(x - 3, 0):min(x + 4, w)].astype(np.float32)
        od = -np.log((patch + 1.0) / 256.0)
        texture[i, :3] = od.mean(axis=(0, 1))
        texture[i, 3:] = od.std(axis=(0, 1))
    for sec in np.unique(section[ok]):
        ix = np.flatnonzero(ok & (section == sec))
        if ix.size < 2:
            continue
        tree = cKDTree(xy[ix])
        _, near = tree.query(xy[ix], k=min(9, ix.size))
        if near.ndim == 1:
            near = near[:, None]
        for p, i in enumerate(ix):
            sims = []
            for q in np.atleast_1d(near[p])[1:]:
                j = ix[int(q)]
                if labels[i] < 0 or labels[j] != labels[i]:
                    continue
                joint = np.isfinite(fv[i]) & np.isfinite(fv[j])
                needed = max(int(np.isfinite(fv[i]).sum()), int(np.isfinite(fv[j]).sum()))
                if not joint.any() or 2 * int(joint.sum()) < needed:
                    continue
                compatible = np.mean((f[i, joint] - f[j, joint]) ** 2) <= max(0.04, float(np.mean(np.minimum(fv[i, joint] + fv[j, joint], 1.0))) * 4.0)
                if not compatible:
                    continue
                possible += 1
                delta = float(np.mean((texture[i] - texture[j]) ** 2))
                sim = float(np.exp(-delta / 0.15))
                sims.append(sim)
                active += int(sim < 0.999999)
            if sims:
                factor[i] = 0.5 + 0.5 * float(np.mean(sims))
    del img
    return factor, eligible_count, active, possible


def consensus_and_pool(y, v, call, labels, factor):
    ids = np.unique(labels[labels >= 0]).astype(np.int32)
    b = y.shape[1]
    profiles = np.zeros((len(ids), b), np.float32)
    pv = np.full((len(ids), b), 100.0, np.float32)
    for k, cid in enumerate(ids):
        rows = np.flatnonzero(labels == cid)
        for j in range(b):
            rr = rows[call[rows, j]]
            if not rr.size:
                continue
            vals = y[rr, j].astype(np.float64)
            var = v[rr, j].astype(np.float64)
            center = np.median(vals)
            scale = max(0.1, 1.4826 * float(np.median(np.abs(vals - center))))
            weight = np.minimum(1.0, 2.5 * scale / np.maximum(np.abs(vals - center), 1e-12)) / var
            profiles[k, j] = np.sum(weight * vals) / np.sum(weight)
            pv[k, j] = max(1.0 / np.sum(weight), 0.0064 / rr.size)
    eligible = int(call.sum()); selected = changed = 0; change_sum = 0.0; own_sum = 0.0
    for k, cid in enumerate(ids):
        for i in np.flatnonzero(labels == cid):
            m = call[i] & (pv[k] < 99)
            n = int(m.sum())
            if not n:
                continue
            own = np.clip(pv[k, m] / (v[i, m] + pv[k, m]), 0.35, 1.0)
            own = 1.0 - factor[i] * (1.0 - own)
            old = y[i, m].copy()
            y[i, m] = own * old + (1.0 - own) * profiles[k, m]
            dif = np.abs(y[i, m] - old)
            selected += n; changed += int(np.count_nonzero(dif)); change_sum += float(dif.sum()); own_sum += float(own.sum())
    diagnostic('intervention', 0, eligible=eligible, selected=selected, changed=changed,
               statistic_min=0.35, statistic_median=float(own_sum / selected) if selected else 0.0,
               statistic_max=1.0, threshold=0.35,
               mean_absolute_change=float(change_sum / selected) if selected else 0.0)
    return ids, profiles, pv, changed, eligible


def shared_segments(profiles, chromosomes, b):
    mandatory = set()
    order = np.concatenate(chromosomes) if chromosomes else np.empty(0, int)
    offset = 0
    for ix in chromosomes:
        if offset:
            mandatory.add(offset)
        offset += len(ix)
    if len(mandatory) >= 128:
        raise ValueError('too many chromosomes for 128-segment model')
    scores = np.zeros(max(b - 1, 0), dtype=float)
    if profiles.shape[0] and b > 1:
        scores = np.max(np.abs(np.diff(profiles[:, order], axis=1)), axis=0)
    candidates = [k for k in range(1, b) if k not in mandatory]
    candidates.sort(key=lambda k: (-scores[k - 1], k))
    # Limit segment count and avoid treating noise-only boundaries as events.
    add = [k for k in candidates if scores[k - 1] > 0.08][:max(0, 127 - len(mandatory))]
    cuts = [0] + sorted(mandatory.union(add)) + [b]
    return [order[cuts[k]:cuts[k + 1]] for k in range(len(cuts) - 1)]


def history_probability(profile, variance, segments, chromosomes):
    obs = []; var = []; lengths = []; chrom = []
    chrom_of = np.empty(len(profile), dtype=np.int32)
    for k, ix in enumerate(chromosomes):
        chrom_of[ix] = k
    for ix in segments:
        ok = variance[ix] < 99
        if not ok.any():
            continue
        w = 1.0 / np.maximum(variance[ix][ok], 0.0064)
        obs.append(float(np.sum(w * profile[ix][ok]) / w.sum()))
        var.append(float(1.0 / w.sum() + 0.02 ** 2))
        lengths.append(int(len(ix)))
        chrom.append(int(chrom_of[ix[0]]))
    if not obs:
        return np.nan, False
    obs = np.asarray(obs); var = np.asarray(var); lengths = np.asarray(lengths)
    states = np.arange(9, dtype=float)
    state_log = np.log2(np.maximum(states, 0.25) / 2.0)
    offsets = np.linspace(-1.0, 1.0, 17)
    emit = -0.5 * ((obs[:, None, None] - state_log[None, None, :] - offsets[None, :, None]) ** 2 / var[:, None, None] + np.log(2.0 * np.pi * var[:, None, None]))
    results = []; best_scores = []
    # States are shared but event costs are conditional on the root history.
    for root in (2.0, 4.0):
        trans_cost = 0.35 * np.abs(states[:, None] - states[None, :])
        trans = -trans_cost - logsumexp(-trans_cost, axis=1)[:, None]
        initial = -0.6 * np.abs(states - root)
        initial -= logsumexp(initial)
        forward = emit[0] + initial[None, :] - 0.15 * np.abs(states - root)[None, :] * np.sqrt(lengths[0])
        vmax = forward.copy()
        observation_path = emit[0].copy()
        for j in range(1, len(obs)):
            event = 0.15 * np.abs(states - root) * np.sqrt(lengths[j])
            if chrom[j] != chrom[j - 1]:
                previous = np.argmax(vmax, axis=1)
                observation_path = np.take_along_axis(observation_path, previous[:, None], axis=1) + emit[j]
                vmax = np.max(vmax, axis=1)[:, None] + initial[None, :] + emit[j] - event[None, :]
                forward = logsumexp(forward, axis=1)[:, None] + initial[None, :] + emit[j] - event[None, :]
            else:
                choices = vmax[:, :, None] + trans[None, :, :]
                previous = np.argmax(choices, axis=1)
                observation_path = np.take_along_axis(observation_path, previous, axis=1) + emit[j]
                vmax = np.max(choices, axis=1) + emit[j] - event[None, :]
                forward = logsumexp(forward[:, :, None] + trans[None, :, :], axis=1) + emit[j] - event[None, :]
        results.append(float(logsumexp(forward) - np.log(17.0)))
        best_scores.append(float(observation_path.ravel()[np.argmax(vmax)]))
    delta = (results[1] - results[0] - 1.5) / 2.0
    prob = float(1.0 / (1.0 + np.exp(-np.clip(delta, -40, 40))))
    equivalent = abs(best_scores[1] - best_scores[0]) <= 2.0
    if equivalent:
        prob = float(np.clip(prob, 0.35, 0.65))
    # Unexplained observations beyond the integer-state/grid range dilute confidence.
    residual = np.min(np.abs(obs[:, None, None] - state_log[None, None, :] - offsets[None, :, None]), axis=(1, 2))
    overflow = float(np.max(residual / np.sqrt(var)))
    if overflow > 2.0:
        prob = 0.5 + (prob - 0.5) / (1.0 + overflow - 2.0)
    return prob, equivalent


def estimate(d, counts, mask, supplied, members, chromosomes):
    s, g = counts.shape; b = len(members)
    depth, positive, q, scale = row_depth_and_q(counts, mask)
    a, call = aggregate_counts(counts, mask, members, positive, scale)
    used, noise, separation = provisional_reference(a, call, positive, supplied, chromosomes)
    cal = fit_calibration(counts, mask, scale, q, used, noise)
    y, v = calibrated_profiles(a, call, counts, mask, members, scale, cal)
    del a
    y = fused_profiles(y, v, call, chromosomes, cal.null_sigma)
    windows = feature_windows(chromosomes, b)
    f, fv = make_features(y, v, call, windows)
    labels = cluster_profiles(f, fv, positive, cal.mask, cal.null_sigma)
    factor, image_rows, image_active, image_edges = morphology_factors(d, f, fv, labels)
    image_changed = int(np.count_nonzero(factor != 1.0))
    diagnostic('intervention', 2, eligible=image_rows, selected=image_changed, changed=image_changed,
               statistic_min=float(np.min(factor)) if factor.size else 1.0,
               statistic_median=float(np.median(factor)) if factor.size else 1.0,
               statistic_max=float(np.max(factor)) if factor.size else 1.0, threshold=1.0,
               mean_absolute_change=float(np.mean(1.0 - factor)) if factor.size else 0.0)
    ids, profiles, pv, changed, callable_n = consensus_and_pool(y, v, call, labels, factor)
    segments = shared_segments(profiles, chromosomes, b)
    scores = np.full(len(ids), np.nan, dtype=np.float64)
    pre_history = np.full(len(ids), 0.5, dtype=np.float64)
    equiv = 0
    if cal.mask.any():
        for k in range(len(ids)):
            scores[k], is_equiv = history_probability(profiles[k], pv[k], segments, chromosomes)
            equiv += int(is_equiv and np.isfinite(scores[k]))
    finite = int(np.isfinite(scores).sum())
    diagnostic('intervention', 3, eligible=len(ids), selected=finite,
               changed=int(np.count_nonzero(np.isfinite(scores) & (scores != pre_history))),
               statistic_min=0.0, statistic_median=float(np.median(scores[np.isfinite(scores)])) if finite else 0.0,
               statistic_max=1.0, threshold=2.0, mean_absolute_change=0.0)
    sizes = np.asarray([int((labels == i).sum()) for i in ids])
    print('summary refs=%d/%d supplied_removed=%d/%d eligible=%d/%d assigned=%d/%d K=%d size_min=%d size_median=%.3f size_max=%d flat_separation=%.6g scored=%d/%d equivalent=%d/%d image_rows=%d/%d active_edges=%d/%d changed_bins=%d/%d' %
          (int(cal.mask.sum()), s, int((supplied & ~cal.mask).sum()), int(supplied.sum()), int(positive.sum()), s,
           int((labels >= 0).sum()), int(positive.sum()), len(ids), int(np.min(sizes)) if sizes.size else 0,
           float(np.median(sizes)) if sizes.size else 0.0, int(np.max(sizes)) if sizes.size else 0,
           separation, finite, len(ids), equiv, finite, image_rows, s, image_active, image_edges, changed, callable_n), file=sys.stderr)
    return y, call, labels, ids, scores, cal.mask


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args(argv)
    known_shape = None
    try:
        with np.load(args.input, allow_pickle=False) as d:
            for key in ('counts', 'count_mask', 'reference_mask'):
                if key not in d.files:
                    raise ValueError('missing ' + key)
            counts = np.asarray(d['counts'])
            if counts.ndim != 2 or counts.dtype.kind not in 'iu' or 0 in counts.shape:
                raise ValueError('counts must be a nonempty 2-D integer matrix')
            s, g = counts.shape
            b, members, chromosomes = validate_axes(d, s, g)
            known_shape = (s, b)
            mask = mask_array(d['count_mask'], (s, g), 'count_mask')
            supplied = mask_array(d['reference_mask'], (s,), 'reference_mask')
            y, call, labels, ids, scores, used = estimate(d, counts, mask, supplied, members, chromosomes)
            if y.shape != known_shape or call.shape != known_shape:
                raise ValueError('invalid output shape')
            for lo in range(0, s, max(1, (4 * 1024 * 1024) // max(b, 1))):
                if not np.all(np.isfinite(y[lo:lo + max(1, (4 * 1024 * 1024) // max(b, 1))])):
                    raise ValueError('invalid output values')
            np.savez_compressed(args.output, relative_cna=y, callable_mask=call,
                                clone_labels=labels, wgd_clone_ids=ids,
                                wgd_score=scores, normal_reference_mask=used)
        return 0
    except (ValueError, TypeError, KeyError, OSError, OverflowError) as exc:
        print('input or computation rejected: ' + str(exc), file=sys.stderr)
        if known_shape is not None:
            try:
                s, b = known_shape
                np.savez_compressed(args.output, relative_cna=np.zeros((s, b), np.float32),
                                    callable_mask=np.zeros((s, b), bool),
                                    clone_labels=np.full(s, -1, np.int32),
                                    wgd_clone_ids=np.empty(0, np.int32),
                                    wgd_score=np.empty(0, float), normal_reference_mask=np.zeros(s, bool))
            except (OSError, ValueError, MemoryError):
                pass
        return 2


if __name__ == '__main__':
    sys.exit(main())
