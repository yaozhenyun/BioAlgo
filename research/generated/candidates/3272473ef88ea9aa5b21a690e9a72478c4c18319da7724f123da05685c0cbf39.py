#!/usr/bin/env python3
"""Host-bin relative CNA, replicated RNA grouping, and dosage history evidence."""
import argparse
import json
import os
import sys
import warnings
from dataclasses import dataclass

for _k in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[_k] = '2'
import numpy as np
from scipy.spatial import cKDTree
from scipy.special import logsumexp

TILE = 8 * 1024 * 1024
FLOOR = 0.045 ** 2
COUNT_K = 0.32
DEFAULT_SIGMA = 0.22
PSEUDO_FRAC = 0.02
VST_SCALE = 2 / np.log(2.)


def diagnostic(stage, mechanism_id, **data):
    print('[bioalgo-diagnostic] ' + json.dumps(dict(stage=stage, mechanism_id=mechanism_id, **data), allow_nan=False))


def median(a, axis=None):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmedian(a, axis=axis)


def vst(x):
    return VST_SCALE * np.arcsinh(np.sqrt(x))


def shape(a, expected, name, kind=None):
    a = np.asarray(a)
    if a.shape != expected or (kind is not None and a.dtype.kind not in kind):
        raise ValueError('invalid ' + name)
    return a


def stable(a, name, unique=False):
    if a.dtype.kind not in 'SUbiuf' or (a.dtype.kind == 'f' and not np.all(np.isfinite(a))):
        raise ValueError('invalid ' + name)
    if unique and np.unique(a).size != a.size:
        raise ValueError('ambiguous ' + name)
    return a


@dataclass
class Axes:
    genes: np.ndarray
    edges: np.ndarray
    chrom: list

    def members(self, b):
        return self.genes[self.edges[b]:self.edges[b+1]]


def make_axes(gene_ids, bin_ids, bchr, start, end, mapping):
    g, b = gene_ids.size, bin_ids.size
    stable(gene_ids, 'gene_ids', True)
    stable(bin_ids, 'bin_ids', True)
    stable(bchr, 'bin_chromosomes')
    if (not np.all(np.isfinite(start)) or not np.all(np.isfinite(end)) or
            np.any(start > end) or np.any(mapping < 0) or np.any(mapping >= b)):
        raise ValueError('invalid host bin metadata')
    gene_order = np.lexsort((gene_ids, mapping))
    edges = np.empty(b+1, dtype=np.int64)
    edges[0] = 0
    np.cumsum(np.bincount(mapping.astype(np.intp, copy=False), minlength=b), out=edges[1:])
    order = np.lexsort((bin_ids, end, start, bchr))
    groups = np.split(order, np.flatnonzero(bchr[order][1:] != bchr[order][:-1])+1) if b else []
    return Axes(gene_order, edges, groups)


def depth_vector(c, mask):
    s, g = c.shape
    depth = np.zeros(s, dtype=np.float64)
    assay = np.zeros(s, dtype=np.int64)
    step = max(1, TILE // max(1, 9*g))
    for lo in range(0, s, step):
        block = c[lo:lo+step]
        if block.dtype.kind == 'i' and np.any(block < 0):
            raise ValueError('counts must be nonnegative')
        m = mask[lo:lo+step]
        depth[lo:lo+step] = np.sum(block, where=m, axis=1, dtype=np.float64)
        assay[lo:lo+step] = m.sum(axis=1)
    return depth, assay


def gene_medians(c, mask, rows, factor, positive=False):
    g = c.shape[1]
    measured = np.full(g, np.nan, dtype=np.float64)
    fb = np.full(g, np.nan, dtype=np.float64) if positive else None
    if not rows.size:
        return measured, fb
    step = max(1, TILE // (16 * len(rows)))
    # Row batches also bound extraction for an unusually tall single-column tile.
    for lo in range(0, g, step):
        hi = min(g, lo+step)
        a = np.empty((len(rows), hi-lo), dtype=np.float64)
        batch = max(1, TILE // (16*(hi-lo)))
        for u in range(0, rows.size, batch):
            rr = rows[u:u+batch]
            v = a[u:u+batch]
            v[:] = c[rr, lo:hi]
            v *= factor[rr, None]
            v[~mask[rr, lo:hi]] = np.nan
        measured[lo:hi] = median(a, axis=0)
        if positive:
            a[a == 0] = np.nan
            fb[lo:hi] = median(a, axis=0)
    return measured, fb


def fitted(measured, fallback):
    direct = np.isfinite(measured)
    return np.where(direct, measured, fallback), direct


def one_bin(c, mask, rows, gg, mu, direct, factor, depth, library):
    """Matched-member means, total count exposure and direct-support bits."""
    n = np.zeros(rows.size, dtype=np.int32)
    x = np.zeros(rows.size)
    m = np.zeros(rows.size)
    d = np.zeros(rows.size)
    # Both loops respect the stable member order, including very wide bins.
    step_g = min(64, max(1, gg.size))
    step_s = max(1, TILE // (32*step_g))
    for u in range(0, rows.size, step_s):
        rr = rows[u:u+step_s]
        sl = slice(u, u+rr.size)
        for j in range(0, gg.size, step_g):
            idx = gg[j:j+step_g]
            obs = mask[np.ix_(rr, idx)]
            raw = c[np.ix_(rr, idx)]
            n[sl] += obs.sum(axis=1, dtype=np.int32)
            x[sl] += np.sum(raw, axis=1, where=obs, dtype=np.float64)
            m[sl] += np.sum(np.where(obs, mu[idx], 0.), axis=1)
            if np.any(direct[idx]):
                d[sl] += np.sum(np.where(obs, mu[idx]*direct[idx], 0.), axis=1)
    call = n > 0  # rows has already been restricted to positive depth
    exposure = m * (depth[rows]/library)
    direct_e = d * (depth[rows]/library)
    strong = call & (direct_e >= 1.) & (d >= 0.5*m)
    den = np.maximum(n, 1)
    return x*factor[rows]/den, m/den, exposure, strong, call


def positive_median(a):
    # Exact median on positive float32 M without materializing M[M>0] over SB.
    hist = np.zeros(65536, dtype=np.int64)
    for col in a:
        v = col[col > 0].view(np.uint32)
        hist += np.bincount(v >> 16, minlength=hist.size)
    run = np.cumsum(hist)
    n = int(run[-1])
    if not n:
        return 0.
    ranks = [(n-1)//2, n//2]
    upper = [int(np.searchsorted(run, r, side='right')) for r in ranks]
    lows = {j: np.zeros(65536, dtype=np.int64) for j in upper}
    for col in a:
        v = col[col > 0].view(np.uint32)
        high = v >> 16
        for j, h in lows.items():
            matched = v[high == j] & 65535
            if matched.size:
                h += np.bincount(matched, minlength=h.size)
    vals = []
    for r, j in zip(ranks, upper):
        l = np.searchsorted(np.cumsum(lows[j]), r - (run[j-1] if j else 0), side='right')
        vals.append(np.asarray((j << 16) | int(l), np.uint32).view(np.float32).item())
    return (vals[0]+vals[1])*0.5


def accumulate(c, mask, rows, axes, mu, direct, factor, depth, library, size, local=False):
    # Bin-major, in host order; write temporary X into the eventual residual.
    b = len(axes.edges)-1
    z = np.zeros((b, size), np.float32)
    m = np.zeros_like(z)
    v = np.zeros_like(z)
    strong = np.zeros((b, size), bool)
    call = np.zeros_like(strong)
    for j in range(b):
        xj, mj, ej, sj, cj = one_bin(c, mask, rows, axes.members(j), mu, direct, factor, depth, library)
        cols = slice(None) if local else rows
        z[j, cols], m[j, cols], v[j, cols] = xj, mj, ej
        strong[j, cols], call[j, cols] = sj, cj
    return z, m, v, strong, call


def finish_residual(z, m, v, call, p, offset, sigma):
    for b in range(len(z)):
        z[b] = vst(z[b].astype(float)+p) - vst(m[b].astype(float)+p) - offset[b]
        z[b, ~call[b]] = 0.
        v[b] = sigma[b]**2 + FLOOR + COUNT_K/(1.+v[b])


@dataclass
class Reference:
    used: np.ndarray
    mu: np.ndarray
    direct: np.ndarray
    offset: np.ndarray
    sigma: np.ndarray
    p: float
    virtual_rows: int = 0
    old_virtual_mu: np.ndarray | None = None


def empty_result(s, b):
    return dict(relative_cna=np.zeros((s,b), np.float32), callable_mask=np.zeros((s,b), bool),
                clone_labels=np.full(s, -1, np.int32), wgd_clone_ids=np.empty(0, np.int32),
                wgd_score=np.empty(0, np.float64), normal_reference_mask=np.zeros(s, bool))


def genomic_blocks(chrom, limit, min_bins=1):
    parts = [a for a in chrom if len(a) >= min_bins]
    # Never bridge chromosomes. If chromosome count exceeds the budget, choose
    # larger chromosomes, breaking ties by the canonical chromosome order.
    ids = sorted(sorted(range(len(parts)), key=lambda i: (-len(parts[i]), i))[:limit])
    parts = [parts[i] for i in ids]
    sizes = [1]*len(parts)
    for _ in range(limit-len(parts)):
        options = [i for i, a in enumerate(parts) if (sizes[i]+1)*min_bins <= len(a)]
        if not options:
            break
        i = max(options, key=lambda j: (len(parts[j])/sizes[j], -j))
        sizes[i] += 1
    return [(a, k == 0) for part, n in zip(parts, sizes)
            for k, a in enumerate(np.array_split(part, n))]


def contiguous(z, v, strong, chrom):
    # Adjacent canonical bins are in opposite views. Keep the largest same-sign
    # minimum of the two absolute effects that also clear their error bars.
    peak = np.zeros(z.shape[1], np.float32)
    for a in chrom:
        for u, b in zip(a[:-1], a[1:]):
            q = np.minimum(np.abs(z[u]), np.abs(z[b]))
            ok = (strong[u] & strong[b] & (z[u]*z[b] > 0) &
                  (np.abs(z[u]) >= 0.8*np.sqrt(v[u])) & (np.abs(z[b]) >= 0.8*np.sqrt(v[b])))
            np.maximum(peak, np.where(ok, q, 0.), out=peak)
    return peak


def sketches(z, v, strong, chrom, rows):
    blocks = genomic_blocks(chrom, 24, 2)
    feat = np.zeros((2, rows.size, len(blocks)))
    weight = np.zeros_like(feat)
    parity = np.zeros(len(z), dtype=bool)
    for a in chrom:
        parity[a[1::2]] = True
    for j, (bins, _) in enumerate(blocks):
        for b in bins:
            side = int(parity[b])
            w = strong[b, rows]/v[b, rows].astype(float)
            feat[side, :, j] += w*z[b, rows]
            weight[side, :, j] += w
    np.divide(feat, weight, out=feat, where=weight > 0)
    return feat, weight


def strata(depth, assay):
    def rank3(x):
        return np.searchsorted(np.quantile(x, [1/3, 2/3]), x, side='left')
    return 3*rank3(depth) + rank3(assay)


def permutations(group, n, seed):
    rng = np.random.default_rng(seed)
    identity = np.arange(group.size)
    parts = [np.flatnonzero(group == j) for j in np.unique(group)]
    for _ in range(n):
        perm = identity.copy()
        for ix in parts:
            perm[ix] = rng.permutation(ix)
        yield perm


def infer_normal(z, v, strong, axes, rows, depth, assay):
    peak = contiguous(z, v, strong, axes.chrom)
    f, w = sketches(z, v, strong, axes.chrom, rows)
    enough = ((w > 0).sum(axis=2) >= min(3, f.shape[2])) & (f.shape[2] >= 2)
    cnt = (w > 0).sum(axis=2)
    energy = np.sqrt(np.sum(f*f, axis=2)/np.maximum(cnt, 1))
    paired = np.all(enough, axis=0)
    pool = np.flatnonzero(paired)
    k = len(pool)//3
    if pool.size < 12:
        return rows[:0], rows[:0]
    lo = [np.sort(pool[np.argsort(e[pool], kind='stable')[:k]]) for e in energy]
    joint = np.intersect1d(*lo)
    trimmed = rows[pool[np.all(energy[:, pool] <= np.quantile(energy[:, pool], .70, axis=1)[:, None], axis=0)]]
    if trimmed.size < max(4, pool.size//4):
        trimmed = rows[:0]
    def gap(a, held):
        mask = np.isin(pool, a)
        return float(np.mean(held[pool[~mask]]) - np.mean(held[pool[mask]]))
    observed = min(gap(lo[0], energy[1]), gap(lo[1], energy[0]))
    if (joint.size < max(4, int(np.ceil(.7*k))) or observed < .065 or
            np.max(np.median(energy[:, joint], axis=1)) > .17 or
            np.mean(peak[rows[joint]] >= .20) > .20):
        return rows[:0], trimmed
    g = strata(depth[rows[pool]], assay[rows[pool]])
    local = [np.isin(pool, a) for a in lo]
    exceed = 0
    for p in permutations(g, 31, 319):
        null = min(gap(pool[local[0][p]], energy[1]), gap(pool[local[1][p]], energy[0]))
        exceed += null >= observed
    return (rows[joint] if exceed <= 1 else rows[:0]), trimmed


def pseudobulk_totals(c, mask, rows, exposure, genes):
    """Gene-wise raw counts and exposure on the same observed entries."""
    num = np.zeros(genes.size, dtype=np.float64)
    den = np.zeros_like(num)
    for lo in range(0, genes.size, 256):
        sl = slice(lo, lo+256)
        gg = genes[sl]
        batch = max(1, TILE // (24*gg.size))
        for u in range(0, rows.size, batch):
            rr = rows[u:u+batch]
            idx = np.ix_(rr, gg)
            obs = mask[idx]
            num[sl] += np.sum(c[idx], axis=0, where=obs, dtype=np.float64)
            e = np.broadcast_to(exposure[rr, None], obs.shape)
            den[sl] += np.sum(e, axis=0, where=obs, dtype=np.float64)
    return num, den


def virtual_reference(c, mask, rows, trimmed, depth, library):
    primary = trimmed if trimmed.size else rows
    exposure = depth/library
    order = primary[np.argsort(depth[primary], kind='stable')]
    k = min(5, order.size)
    genes = np.arange(c.shape[1], dtype=np.intp)
    num = np.empty((k, genes.size), dtype=np.float64)
    den = np.empty_like(num)
    for j in range(k):
        num[j], den[j] = pseudobulk_totals(c, mask, order[j::k], exposure, genes)
    total = den.sum(axis=0)
    direct = total > 0
    mu = np.divide(num.sum(axis=0), total, out=np.zeros_like(total), where=direct)
    robust = (den > 0).sum(axis=0) >= 3
    if robust.any():
        n, d = num[:, robust], den[:, robust]
        rates = np.divide(n, d, out=np.full_like(n, np.nan), where=d > 0)
        mu[robust] = median(rates, axis=0)
    if trimmed.size and not direct.all():
        missing = np.flatnonzero(~direct)
        n, d = pseudobulk_totals(c, mask, rows, exposure, missing)
        mu[missing] = np.divide(n, d, out=np.zeros_like(n), where=d > 0)
    return mu, direct, int(primary.size)


def reference_fit(c, mask, supplied, rows, axes, depth, assay, factor, library):
    s = len(depth)
    pooled, backstop = gene_medians(c, mask, rows, factor, positive=True)
    fallback = np.where(np.isfinite(pooled), pooled, np.where(np.isfinite(backstop), backstop, 0.))
    b = len(axes.edges)-1
    off = np.zeros(b)
    default = np.full(b, DEFAULT_SIGMA)
    used = rows[supplied[rows]]
    trimmed = rows[:0]
    removed = 0
    if used.size >= 4:
        drop = np.zeros(used.size, bool)
        for fold in range(2):
            train, test = used[1-fold::2], used[fold::2]
            mf, df = fitted(gene_medians(c, mask, train, factor)[0], fallback)
            zr, mr, vr, sr, cr = accumulate(c, mask, test, axes, mf, df, factor, depth, library, test.size, local=True)
            # Held-out arrays use local row columns (see accumulate).
            finish_residual(zr, mr, vr, cr, PSEUDO_FRAC*positive_median(mr)+1e-4, off, default)
            peak = contiguous(zr, vr, sr, axes.chrom)
            center = float(np.median(peak))
            scale = 1.4826*float(np.median(np.abs(peak-center)))
            drop[fold::2] = peak > max(.38, center + 3*max(.04, scale))
            del zr, mr, vr, sr, cr
        if int(drop.sum()) <= used.size//3:
            removed = int(drop.sum())
            used = used[~drop]
    elif not np.any(supplied):
        zr, mr, vr, sr, cr = accumulate(c, mask, rows, axes, fallback, np.isfinite(pooled), factor, depth, library, s)
        finish_residual(zr, mr, vr, cr, PSEUDO_FRAC*positive_median(mr)+1e-4, off, default)
        used, trimmed = infer_normal(zr, vr, sr, axes, rows, depth, assay)
        del zr, mr, vr, sr, cr
    selected = used if used.size else trimmed
    if selected.size:
        mu, direct = fitted(gene_medians(c, mask, selected, factor)[0], fallback)
    else:
        mu, direct = fallback, np.isfinite(pooled)
    # Virtual calibration support can screen RNA groups, never anchor history.
    used_mask = np.zeros(s, dtype=bool)
    used_mask[used] = True
    ref = Reference(used_mask, mu, direct, off, default, 1e-4)
    if not used.size and not np.any(supplied):
        ref.old_virtual_mu = mu  # exact parent fit, for coverage only
        ref.mu, ref.direct, ref.virtual_rows = virtual_reference(c, mask, rows, trimmed, depth, library)
    return ref, used, fallback, removed


def report_virtual_intervention(mask, rows, axes, ref, m, call):
    diagnostic('branch_coverage', 8, selected=ref.virtual_rows, eligible=int(rows.size))
    eligible = int(np.count_nonzero(call))
    old_mu = ref.old_virtual_mu
    if old_mu is None:
        diagnostic('intervention', 8, selected=0, eligible=eligible, changed=0)
        return
    changed = 0
    for j in range(len(m)):
        gg = axes.members(j)
        step_g = min(64, max(1, gg.size))
        step_s = max(1, TILE // (32*step_g))
        for u in range(0, rows.size, step_s):
            rr = rows[u:u+step_s]
            rr = rr[call[j, rr]]
            if not rr.size:
                continue
            # Replay only the old matched-member expectation from one_bin.
            n = np.zeros(rr.size, dtype=np.int32)
            old = np.zeros(rr.size, dtype=np.float64)
            for v in range(0, gg.size, step_g):
                idx = gg[v:v+step_g]
                obs = mask[np.ix_(rr, idx)]
                n += obs.sum(axis=1, dtype=np.int32)
                old += np.sum(np.where(obs, old_mu[idx], 0.), axis=1)
            old = (old/np.maximum(n, 1)).astype(m.dtype).astype(np.float64)
            new = m[j, rr].astype(np.float64)
            tol = 1e-7 + 1e-6*np.maximum(np.abs(new), np.abs(old))
            changed += int(np.count_nonzero(np.abs(new-old) > tol))
    diagnostic('intervention', 8, selected=eligible, eligible=eligible, changed=changed)


def null_calibration(c, mask, used, axes, ref, fallback, factor, depth, library):
    b = len(ref.offset)
    if used.size < 2:
        diagnostic('null_calibration', 4, folds=0, arms=b, defaulted_genes=b,
                   offset_median=0., band_median=DEFAULT_SIGMA)
        return
    trained = [fitted(gene_medians(c, mask, used[1-f::2], factor)[0], fallback) for f in range(2)]
    dispersions = np.full(b, np.nan)
    enough = np.zeros(b, bool)
    for j in range(b):
        r = np.full(used.size, np.nan)
        for f, (mu, direct) in enumerate(trained):
            x, m, _, strong, _ = one_bin(c, mask, used[f::2], axes.members(j), mu, direct, factor, depth, library)
            r[f::2] = np.where(strong, vst(x+ref.p)-vst(m+ref.p), np.nan)
        n = np.count_nonzero(np.isfinite(r))
        if n >= 2:
            center = float(median(r))
            dispersions[j] = 1.4826*median(np.abs(r-center))
            if n >= 3:
                ref.offset[j] = center*n/(n+4.)
                enough[j] = n >= 5
    good = np.isfinite(dispersions)
    if good.any():
        pooled = max(.07, float(np.median(dispersions[good])))
        ref.sigma[:] = np.maximum(.07, np.where(enough, dispersions, pooled))
    diagnostic('null_calibration', 4, folds=2, arms=b, defaulted_genes=int((~enough).sum()),
               offset_median=float(np.median(ref.offset)) if b else 0.,
               band_median=float(np.median(ref.sigma)) if b else DEFAULT_SIGMA)


def fit_split(x, w):
    n, d = x.shape
    if d == 0 or n < 8:
        return None
    total = w.sum(axis=0)
    center = (w*x).sum(axis=0)/np.maximum(total, 1e-30)
    def distance(a):
        return (w*(x-a)**2).sum(axis=1)/np.maximum(w.sum(axis=1), 1e-30)
    coverage = np.count_nonzero(w, axis=1)
    extremes = coverage >= max(2, int(np.median(coverage)))
    if not extremes.any():
        return None
    ia = np.argmax(np.where(extremes,distance(center),-1.))
    a = np.where(w[ia]>0,x[ia],center)
    idx = np.argmax(np.where(extremes,distance(a),-1.))
    cb = np.stack((a,np.where(w[idx]>0,x[idx],center)))
    label = None
    for _ in range(6):
        nxt = (distance(cb[1]) < distance(cb[0])).astype(np.int8)
        if np.array_equal(nxt, label):
            break
        label = nxt
        if min(np.bincount(label, minlength=2)) < 4:
            return None
        for q in (0, 1):
            ww = w[label == q]
            sums = ww.sum(axis=0)
            cb[q] = np.divide((ww*x[label == q]).sum(axis=0), sums, out=center.copy(), where=sums > 0)
    return label


def heldout(x, w, labels, frozen=None):
    wx = w*x
    wt = np.stack([w[labels == j].sum(axis=0) for j in (0, 1)])
    sx = np.stack([wx[labels == j].sum(axis=0) for j in (0, 1)])
    # Evaluate each row on exactly the same features for both cluster centroids
    # and the unsplit centroid, removing that row from each applicable sum.
    w0 = wt[0] - w*(labels[:, None] == 0)
    w1 = wt[1] - w*(labels[:, None] == 1)
    good = (w0 > 1e-8) & (w1 > 1e-8) & (w > 0)
    support = good if frozen is None else frozen
    w_eval = np.where(support, w, 0.)
    total = w_eval.sum(axis=1)
    valid = (np.count_nonzero(support,axis=1) >= 2) & np.all(~support | good,axis=1)
    m0 = (sx[0] - wx*(labels[:, None] == 0))/np.maximum(w0, 1e-8)
    m1 = (sx[1] - wx*(labels[:, None] == 1))/np.maximum(w1, 1e-8)
    mp = (sx.sum(axis=0)-wx)/np.maximum(w0+w1, 1e-8)
    def loss(m):
        return (w_eval*(x-m)**2).sum(axis=1)/np.maximum(total, 1e-8)
    a, b, p = loss(m0), loss(m1), loss(mp)
    assigned = np.where(labels == 0, a, b)
    win = np.where(labels == 0, b-a, a-b)
    return valid, p-assigned, win, support


def partition(z, v, strong, axes, ids, depth, assay, split):
    labels = np.full(depth.size, -1, dtype=np.int32)
    peak = contiguous(z, v, strong, axes.chrom)
    screened = ids[peak[ids] >= .19]
    entered = np.zeros(screened.size, bool)
    jointly = np.zeros_like(entered)
    accepted = np.zeros_like(entered)
    leaves = []
    if screened.size:
        f, w = sketches(z, v, strong, axes.chrom, screened)
        def recurse(ix, level):
            if ix.size == 0:
                return
            if not split or level == 3 or ix.size < 8 or f.shape[2] < 2:
                leaves.append(ix)
                return
            usable = np.all(np.count_nonzero(w[:, ix], axis=2) >= 2, axis=0)
            test = ix[usable]
            if test.size < 8:
                leaves.append(ix)
                return
            entered[test] = True
            x, u = f[:, test], w[:, test]
            la, lb = fit_split(x[0], u[0]), fit_split(x[1], u[1])
            if la is None or lb is None:
                leaves.append(ix)
                return
            if np.mean(la == lb) < .5:
                lb = 1-lb
            oa = heldout(x[1], u[1], la)
            ob = heldout(x[0], u[0], lb)
            both = oa[0] & ob[0]
            jointly[test[both]] = True
            if both.sum() < max(8, .55*test.size):
                leaves.append(ix)
                return
            stable_fit = both & (la == lb) & (oa[2] > .003) & (ob[2] > .003)
            standardized = (min(float(np.mean(oa[1][both])), float(np.mean(ob[1][both]))))
            if (standardized <= .004 or stable_fit.sum() < .65*both.sum() or
                    min(np.bincount(la[stable_fit], minlength=2)) < 4):
                leaves.append(ix)
                return
            g = strata(depth[screened[test]], assay[screened[test]])
            exceed = 0
            for perm in permutations(g, 31, 481+level):
                na = heldout(x[1], u[1], la[perm], frozen=oa[3])
                nb = heldout(x[0], u[0], lb[perm], frozen=ob[3])
                # A null without all observed eligible rows cannot be declared
                # smaller; this is conservative for changes of mask geometry.
                if not np.all(na[0][both] & nb[0][both]):
                    exceed += 1
                else:
                    exceed += min(np.mean(na[1][both]), np.mean(nb[1][both])) >= standardized
            if exceed > 1:
                leaves.append(ix)
                return
            accepted[test[stable_fit]] = True
            for q in (0,1):
                recurse(test[stable_fit & (la == q)], level+1)
        recurse(np.arange(screened.size), 0)
    for j, leaf in enumerate(leaves):
        labels[screened[leaf]] = j
    # Best-overlap descendant keeps the unsplit identity; compare membership
    # up to arbitrary renaming, including rows subsequently dropped.
    kept = np.sum(labels >= 0)
    largest = max((len(x) for x in leaves), default=0)
    changed = int(screened.size-largest) if split else 0
    diagnostic('branch_coverage',7,selected=int(entered.sum()),eligible=int(screened.size))
    diagnostic('intervention', 0, eligible=int(ids.size), selected=int(jointly.sum()), changed=changed)
    diagnostic('branch_coverage', 0, selected=int(screened.size), eligible=int(ids.size))
    diagnostic('branch_applied', 0, selected=int(accepted.sum()), entries=int(kept))
    return labels

def segment_evidence(z, v, m, strong, segments, labels, ids, ref):
    # Bounded deterministic quadrature: log1p(M) knots with linear mass splitting.
    # The identical weight supports observed Z, mean offset, and each forward fit.
    centers = np.linspace(-.5, .5, 9)
    ratio = (2.**centers[None, :, None] * np.arange(1, 8)[None, None, :] /
             np.array([2., 4.])[:, None, None])
    max_m = float(m.max(initial=0.))
    h = max(np.log1p(max_m)/255., 1e-10)
    knots = np.expm1(h*np.arange(256))
    pred = vst(knots[:, None, None, None] * ratio[None] + ref.p) - vst(knots[:, None, None, None]+ref.p)
    # Audit interpolation against exact forward prediction at deterministic
    # within-interval fixtures spanning the entire observed baseline range.
    probe_t = (np.arange(255)[:, None] + np.array([.125, .25, .5, .75, .875]))*h
    probe = np.expm1(probe_t).reshape(-1)
    lo = np.repeat(np.arange(255), 5)
    frac = np.tile(np.array([.125,.25,.5,.75,.875]), 255)[:, None, None, None]
    exact = vst(probe[:, None, None, None]*ratio[None]+ref.p)-vst(probe[:, None, None, None]+ref.p)
    interpolated = (1.-frac)*pred[lo]+frac*pred[lo+1]
    fixture_w = np.arange(1,len(probe)+1,dtype=float)
    pooled_error = np.max(np.abs(np.average(exact,axis=0,weights=fixture_w)-np.average(interpolated,axis=0,weights=fixture_w)))
    qerr = float(max(pooled_error,np.max(np.abs(exact-interpolated))))
    k, t = len(ids), len(segments)
    mu_z = np.zeros((k,t))
    err2 = np.zeros((k,t))
    expected = np.zeros((k,t,2,9,7))
    supported = np.zeros((k,t), bool)
    row_groups = [np.flatnonzero(labels == j) for j in ids]
    for j, rows in enumerate(row_groups):
        for l, (bins, _) in enumerate(segments):
            hist = np.zeros(256)
            total = zo = ao = 0.
            used = np.zeros(rows.size, bool)
            bin_count = 0
            for b in bins:
                ok = strong[b, rows]
                if not np.any(ok):
                    continue
                rr = rows[ok]
                w = 1./v[b,rr].astype(float)
                tpos = np.clip(np.log1p(m[b,rr].astype(float))/h, 0., 255.)
                left = np.minimum(tpos.astype(int),254)
                alpha = tpos-left
                hist += np.bincount(left, w*(1.-alpha), minlength=256)
                hist += np.bincount(left+1, w*alpha, minlength=256)
                ws = float(w.sum())
                total += ws
                zo += float(w @ z[b,rr].astype(float))
                ao += ws*ref.offset[b]
                used |= ok
                bin_count += 1
            if used.sum() >= 3 and bin_count >= min(2, len(bins)) and total > 0:
                supported[j,l] = True
                mu_z[j,l] = zo/total
                err2[j,l] = 1./total + .075**2 + qerr**2
                expected[j,l] = (hist @ pred.reshape(256, -1)).reshape(2,9,7)/total - ao/total
    return mu_z, err2, expected, supported


def paths(obs, error, expected, breaks):
    # State-local quadratic loss and Potts breakpoint penalty, same for q=2,4.
    # Last axes are center and state. There is no transition across gaps.
    em = .5*(obs[:,None,None,None]-expected)**2 / error[:,None,None,None]
    n = len(obs)
    prev = np.zeros((n,2,9,7), np.int8)
    last = np.zeros((n,2,9), np.int8)
    end_cost = np.zeros((2,9))
    cost = em[0].copy()
    penalty = 1.35 * (1.-np.eye(7))
    for t in range(1,n):
        if breaks[t]:
            last[t-1] = np.argmin(cost, axis=-1)
            end_cost += cost.min(axis=-1)
            cost = em[t].copy()
        else:
            transition = cost[..., :,None] + penalty
            prev[t] = np.argmin(transition, axis=-2)
            cost = em[t] + transition.min(axis=-2)
    last[-1] = np.argmin(cost, axis=-1)
    end_cost += cost.min(axis=-1)
    state = np.zeros_like(last)
    state[-1] = last[-1]
    for t in range(n-2,-1,-1):
        state[t] = last[t] if breaks[t+1] else np.take_along_axis(prev[t+1],state[t+1][...,None],axis=-1)[...,0]
    fitted = np.take_along_axis(expected,state[...,None],axis=-1)[...,0]
    data_cost = np.take_along_axis(em,state[...,None],axis=-1)[...,0].sum(axis=0)
    return end_cost, fitted, data_cost, state


def history(z, v, m, strong, axes, labels, ids, ref, single=False):
    scores = np.full(len(ids), np.nan)
    eligible = fitted_entries = attempted = 0
    margins = []
    if len(ids) and ref.used.any():
        segments = genomic_blocks(axes.chrom, 64)
        y, err, pred, support = segment_evidence(z,v,m,strong,segments,labels,ids,ref)
        eligible = int(support.sum())
        candidates = np.flatnonzero(support.sum(axis=1) >= 3)
        if candidates.size:
            common = np.all(support[candidates], axis=0)
            if single or int(common.sum()) < 3:
                # One-supported-clone comparison, not a partly scored joint fit.
                best = candidates[np.argmax(support[candidates].sum(axis=1))]
                candidates = np.array([best])
                common = support[best]
            selected = np.flatnonzero(common)
            breaks = np.array([t == 0 or j != selected[t-1]+1 or segments[j][1]
                               for t,j in enumerate(selected)])
            fitted_entries = int(candidates.size*selected.size)
            attempted = int(candidates.size)
            classes = ((np.arange(1 << attempted)[:,None] >> np.arange(attempted)) & 1)
            costs = np.zeros((classes.shape[0],9))
            cache = []
            for u,j in enumerate(candidates):
                res = paths(y[j,common],err[j,common],pred[j,common],breaks)
                cache.append(res)
                costs += res[0][classes[:,u]]
            # Equal class mass and equal center mass; integrate after joint sum.
            log_w = -costs/2.0
            prob = np.exp(log_w-logsumexp(log_w))
            for u,j in enumerate(candidates):
                mask = classes[:,u] != 0
                q = float(np.clip(prob[mask].sum(),0.,1.))
                best = [int(np.argmin(np.where((classes[:,u,None] == status),costs,np.inf))) % 9
                        for status in (0,1)]
                _, prediction, data, states = cache[u]
                p0,p1 = prediction[:,0,best[0]], prediction[:,1,best[1]]
                sep = float(np.sqrt(np.mean((p0-p1)**2/err[j,common])))
                preferred = int(q >= .5)
                margin = float(data[1-preferred,best[1-preferred]] - data[preferred,best[preferred]])
                margins.append(margin)
                proportional = (preferred == 0 and np.all(states[:,0,best[0]] <= 2)) or (preferred == 1 and np.all(states[:,1,best[1]] % 2 == 1))
                # A proportional alternate at the preferred center dominates any
                # centering/regularization artifact. Edge optima are unresolved.
                if proportional or sep <= 1. or margin <= 1. or best[preferred] in (0,8):
                    q = .5
                scores[j] = q
    diagnostic('branch_coverage', 3, selected=fitted_entries, eligible=eligible)
    fields = dict(selected=attempted, eligible=int(len(ids)), changed=int(np.sum(np.isfinite(scores) & (scores != .5))))
    if margins:
        fields.update(statistic_min=float(min(margins)), statistic_median=float(np.median(margins)),
                      statistic_max=float(max(margins)), threshold=1.)
    diagnostic('intervention', 3, **fields)
    return scores

def local_cna(z, v, call, axes):
    out = np.zeros_like(z)
    s = z.shape[1]
    wp = 0.
    used = pulled = 0
    for a in axes.chrom:
        halves = [a[:(len(a)+1)//2], a[(len(a)+1)//2:]]
        loc = {int(b): i for i,b in enumerate(a)}
        step = max(1,TILE//(24*max(1,len(a))))
        for start in range(0,s,step):
            sl = slice(start,start+step)
            for half in halves:
                if not len(half):
                    continue
                belongs = call[half,sl]
                h = median(np.where(belongs,z[half,sl],np.nan),axis=0)
                hn = belongs.sum(axis=0)
                for b in half:
                    i = loc[int(b)]
                    ix = a[max(0,i-1):i+2]
                    valid = call[b,sl]
                    nearby = call[ix,sl]
                    y = median(np.where(nearby,z[ix,sl],np.nan),axis=0)
                    y = np.where(valid,y,0.)
                    can_pull = valid & (hn >= 2) & (nearby.sum(axis=0) >= 2)
                    wt = np.where(can_pull,.30**2/(.30**2+v[b,sl]),1.)
                    q = y+(1.-wt)*np.where(can_pull,h-y,0.)
                    q = np.sign(q)*np.maximum(np.abs(q)-.85*np.sqrt(v[b,sl]),0.)
                    out[b,sl] = np.where(valid,q,0.)
                    wp += float(wt[valid].sum(dtype=float))
                    used += int(valid.sum())
                    pulled += int(can_pull.sum())
    diagnostic('shrinkage',5,entries=used,entries_pulled=pulled,mean_own_weight=wp/max(1,used),tau=.30)
    return out


def patch_features(rgb,pixels,available,image_mask):
    s = len(image_mask)
    if not available or not min(rgb.shape[:2]) or not image_mask.any():
        return np.empty((s,0),np.float32),np.zeros(s,bool)
    h,w = rgb.shape[:2]
    features = np.zeros((s,12),np.float32)
    good = image_mask & np.all(np.isfinite(pixels),axis=1)
    good &= (pixels[:,0] >= 0) & (pixels[:,0] < w) & (pixels[:,1] >= 0) & (pixels[:,1] < h)
    for i in np.flatnonzero(good):
        x,y = np.floor(pixels[i]).astype(int)
        for k,r in enumerate((6,16)):
            patch = rgb[max(0,y-r):min(h,y+r+1),max(0,x-r):min(w,x+r+1)]
            if patch.shape[0] < r+1 or patch.shape[1] < r+1:
                good[i] = False
                break
            od = -np.log((patch.astype(np.float32)+1.)/256.)
            stain = od @ np.array([.65,.70,.29],np.float32)
            features[i,6*k:6*k+6] = [*od.mean(axis=(0,1)),float(stain.std()),
                float(np.abs(np.diff(stain,axis=0)).mean()),float(np.abs(np.diff(stain,axis=1)).mean())]
    if good.any():
        mid = np.median(features[good],axis=0)
        sig = 1.4826*np.median(np.abs(features[good]-mid),axis=0)
        features[good] = np.clip((features[good]-mid)/np.maximum(sig,.07),-4.,4.)
    return features,good


def graph(coords,tissue,section,spot,cap=6):
    n = len(tissue)
    nbr = np.broadcast_to(np.arange(n)[:,None],(n,cap)).copy()
    weight = np.zeros((n,cap),np.float32)
    rows = np.flatnonzero(tissue & np.all(np.isfinite(coords),axis=1))
    rows = rows[np.lexsort((spot[rows],section[rows]))]
    parts = np.split(rows,np.flatnonzero(section[rows][1:] != section[rows][:-1])+1)
    for rr in parts:
        if rr.size < 2:
            continue
        # Center and scale within section before tree distances, preserving ties.
        q = coords[rr] / max(1.,float(np.max(np.abs(coords[rr]))))
        xy, inv = np.unique(q,axis=0,return_inverse=True)
        inv = inv.reshape(-1)
        local = np.argsort(inv,kind='stable')
        edges = np.r_[0,np.cumsum(np.bincount(inv,minlength=len(xy)))]
        members = [local[edges[g]:min(edges[g+1],edges[g]+cap+1)] for g in range(len(xy))]
        if len(xy) > 1:
            tree = cKDTree(xy)
            spacing = np.empty(len(xy))
            for j in range(0,len(xy),512):
                spacing[j:j+512] = tree.query(xy[j:j+512],k=2)[0][:,1]
            scale = max(float(np.median(spacing)),np.finfo(float).tiny)
        else:
            scale = 1.
        for g, point in enumerate(xy):
            own = members[g]
            degrees = min(cap+1,len(xy))
            if len(xy) > 1 and len(own) <= cap:
                ds = tree.query(point,k=degrees)[0]
                rad = min(2.5*scale,float(ds[-1]))
                grp = tree.query_ball_point(point,np.nextafter(rad,np.inf))
                cand = np.concatenate([members[i] for i in grp]) if grp else own
                dist = np.linalg.norm(q[cand]-point,axis=1)
                order = np.lexsort((cand,dist))[:cap+1]
                cand,dist = cand[order],dist[order]
            else:
                cand,dist = own,np.zeros(len(own))
            for j in local[edges[g]:edges[g+1]]:
                keep = np.flatnonzero(cand != j)[:cap]
                row = rr[j]
                nbr[row,:len(keep)] = rr[cand[keep]]
                weight[row,:len(keep)] = np.exp(-.5*(dist[keep]/scale)**2)
    return nbr,weight


def spatial(out,call,coords,tissue,section,spot,pixels,rgb,available,image_mask,image_mode):
    nbr,g = graph(coords,tissue,section,spot)
    f,good = patch_features(rgb,pixels,available,image_mask)
    s = len(good)
    identity = np.arange(s)
    shuffled = identity.copy()
    rr = np.flatnonzero(good)
    rr = rr[np.lexsort((spot[rr],section[rr]))]
    rng = np.random.default_rng(5521)
    for block in np.split(rr,np.flatnonzero(section[rr][1:] != section[rr][:-1])+1):
        shuffled[block] = rng.permutation(block)
    ga,gs = np.ones_like(g),np.ones_like(g)
    for j in range(0,s,512):
        sl = slice(j,j+512)
        edges = (g[sl] > 0) & good[sl,None] & good[nbr[sl]]
        if np.any(edges):
            for dest,mapping in ((ga,identity),(gs,shuffled)):
                d2 = np.mean((f[mapping[sl],None,:]-f[mapping[nbr[sl]]])**2,axis=-1)
                dest[sl] = np.where(edges,.2+.8*np.exp(-.5*d2),1.)
    graph_rows = (g > 0).any(axis=1)
    eligible = np.zeros(s,bool)
    update = np.zeros_like(eligible)
    patch_edge = np.zeros_like(g,dtype=bool)
    shift_edge = np.zeros_like(patch_edge)
    he_rows = np.zeros_like(eligible)
    sh_rows = np.zeros_like(eligible)
    for b in range(len(out)):
        src = out[b].copy()
        for j in range(0,s,2048):
            sl = slice(j,j+2048)
            if not graph_rows[sl].any():
                continue
            nn = nbr[sl]
            delta = src[nn]-src[sl,None]
            base = (call[b,sl,None] & call[b,nn])*g[sl]*np.exp(-.5*(delta/.33)**2)
            norm = np.maximum(1.,base.sum(axis=1))
            u = .22*base/norm[:,None]
            plain = src[sl]+(u*delta).sum(axis=1)
            aligned_u = u*ga[sl]
            perm_u = u*gs[sl]
            aligned = src[sl]+(aligned_u*delta).sum(axis=1)
            perm = src[sl]+(perm_u*delta).sum(axis=1)
            eligible[sl] |= (base > 0).any(axis=1)
            update[sl] |= plain != src[sl]
            patch_edge[sl] |= aligned_u != u
            shift_edge[sl] |= perm_u != u
            he_rows[sl] |= aligned != plain
            sh_rows[sl] |= perm != plain
            out[b,sl] = (plain,aligned,perm)[image_mode]
    diagnostic('intervention',1,selected=int(eligible.sum()),eligible=s,changed=int(update.sum()))
    for ident,ed,changed in ((2,patch_edge,he_rows),(6,shift_edge,sh_rows)):
        diagnostic('branch_coverage',ident,selected=int(good.sum()),eligible=s)
        diagnostic('branch_applied',ident,selected=int(np.any(ed,axis=1).sum()),entries=int(ed.sum()))
        diagnostic('intervention',ident,selected=int((eligible & np.any(ed,axis=1)).sum()),
                   eligible=int(eligible.sum()),changed=int(changed.sum()))
    return out


def estimate_relative_cna(counts,count_mask,reference_mask,gene_ids,bin_ids,bin_chromosomes,
                          bin_starts,bin_ends,gene_to_bin,spot_ids,section_ids,coordinates,
                          spatial_valid_mask,image_coordinates,image_rgb,image_available,image_mask,
                          *,split=True,image_mode=1,single_history=False):
    s,g = counts.shape
    b = bin_ids.size
    axes = make_axes(gene_ids,bin_ids,bin_chromosomes,bin_starts,bin_ends,gene_to_bin)
    depth,assay = depth_vector(counts,count_mask)
    rows = np.flatnonzero(depth > 0)
    rows = rows[np.lexsort((spot_ids[rows],section_ids[rows]))]
    if not rows.size:
        diagnostic('branch_coverage',8,selected=0,eligible=0)
        diagnostic('intervention',8,eligible=0,selected=0,changed=0)
        diagnostic('intervention',0,eligible=0,selected=0,changed=0)
        diagnostic('branch_coverage',7,selected=0,eligible=0)
        diagnostic('shrinkage',5,entries=0,entries_pulled=0)
        diagnostic('intervention',3,eligible=0,selected=0,changed=0)
        diagnostic('branch_coverage',3,eligible=0,selected=0)
        for ident in (1,2,4,6):
            diagnostic('intervention',ident,eligible=0,selected=0,changed=0)
        diagnostic('intervention', 9, eligible=0, selected=0, changed=0)
        return empty_result(s, b)
    library = float(np.median(depth[rows]))
    factor = np.divide(library,depth,out=np.zeros(s),where=depth>0)
    ref,used,fallback,removed = reference_fit(counts,count_mask,reference_mask,rows,axes,depth,assay,factor,library)
    diagnostic('baseline',4,reference_count=int(used.size),genes=g,
               median=float(np.median(ref.mu)) if g else 0.,zero_genes=int(np.sum(ref.mu == 0.)))
    diagnostic('intervention',4,selected=removed,changed=removed,eligible=int(reference_mask[rows].sum()))
    z,m,v,strong,call = accumulate(counts,count_mask,rows,axes,ref.mu,ref.direct,factor,depth,library,s)
    report_virtual_intervention(count_mask,rows,axes,ref,m,call)
    ref.old_virtual_mu = None
    ref.p = PSEUDO_FRAC*positive_median(m)+1e-4
    null_calibration(counts,count_mask,used,axes,ref,fallback,factor,depth,library)
    del fallback
    finish_residual(z,m,v,call,ref.p,ref.offset,ref.sigma)
    labels = partition(z,v,strong,axes,rows[~ref.used[rows]],depth,assay,split)
    ids = np.unique(labels[labels >= 0])
    scores = history(z,v,m,strong,axes,labels,ids,ref,single_history)
    del strong
    out = local_cna(z,v,call,axes)
    del z,v
    spatial(out,call,coordinates,spatial_valid_mask,section_ids,spot_ids,image_coordinates,
            image_rgb,image_available,image_mask,image_mode)
    # Invert the smoothed VST fit at its matched-member reference.
    floor = vst(ref.p)
    offsets = np.asarray(ref.offset).reshape(-1)
    entries = changed = 0
    step = max(1, TILE // 64)
    for j in range(b):
        for start in range(0, s, step):
            sl = slice(start, start+step)
            keep = call[j, sl]
            n = int(np.count_nonzero(keep))
            if not n:
                continue
            dst = out[j, sl]
            before = dst[keep]
            center = vst(m[j, sl][keep].astype(np.float64) + ref.p) + offsets[j]
            reference = np.maximum(center, floor)
            fitted_signal = np.maximum(center + before, floor)
            # F^-1(t) = sinh(t/VST_SCALE)**2. Difference the base-2 logs.
            dst[keep] = 2.0 * (np.log2(np.sinh(fitted_signal / VST_SCALE))
                               - np.log2(np.sinh(reference / VST_SCALE)))
            entries += n
            changed += int(np.count_nonzero(dst[keep] != before))
    del m
    diagnostic('intervention', 9, eligible=entries, selected=entries, changed=changed)
    return dict(relative_cna=out.transpose(),callable_mask=call.T,clone_labels=labels,wgd_clone_ids=ids,
                wgd_score=scores,normal_reference_mask=ref.used)


def load_data(d):
    counts = d['counts']
    if counts.ndim != 2 or counts.dtype.kind not in 'iu':
        raise ValueError('counts must be an integer matrix')
    s,g = counts.shape
    bid = d['bin_ids']
    if bid.ndim != 1:
        raise ValueError('bin_ids must be a vector')
    b = bid.size
    get = lambda name,dims,kind=None: shape(d[name],dims,name,kind)
    for k in ('chromosomes','starts','ends'):
        get(k,(g,))
    sid = stable(get('spot_ids',(s,)),'spot_ids')
    sec = stable(get('section_ids',(s,)),'section_ids')
    if s:
        order = np.lexsort((sid,sec))
        if np.any((sid[order][1:] == sid[order][:-1]) & (sec[order][1:] == sec[order][:-1])):
            raise ValueError('ambiguous row identity within section')
    rgb = d['image_rgb']
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError('invalid image_rgb')
    return dict(counts=counts,count_mask=get('count_mask',(s,g),'b'),reference_mask=get('reference_mask',(s,),'b'),
                gene_ids=get('gene_ids',(g,)),bin_ids=bid,bin_chromosomes=get('bin_chromosomes',(b,)),
                bin_starts=get('bin_starts',(b,),'iuf'),bin_ends=get('bin_ends',(b,),'iuf'),
                gene_to_bin=get('gene_to_bin',(g,),'iu'),spot_ids=sid,section_ids=sec,
                coordinates=get('coordinates',(s,2),'iuf').astype(float,copy=False),
                spatial_valid_mask=(get('spatial_valid_mask',(s,),'b') if 'spatial_valid_mask' in d.files else np.ones(s,bool)),
                image_coordinates=get('image_coordinates',(s,2),'iuf').astype(float,copy=False),
                image_rgb=rgb,image_available=bool(get('image_available',(),'b').item()),image_mask=get('image_mask',(s,),'b'))


def validate_output(p,s,b):
    out,call = p['relative_cna'],p['callable_mask']
    cl,ref = p['clone_labels'],p['normal_reference_mask']
    ids,score = p['wgd_clone_ids'],p['wgd_score']
    if (out.shape != (s,b) or out.dtype != np.float32 or call.shape != (s,b) or call.dtype != bool or
        cl.shape != (s,) or cl.dtype.kind != 'i' or ref.shape != (s,) or ref.dtype != bool or
        np.any(cl < -1) or np.any(ref & (cl >= 0)) or ids.ndim != 1 or ids.dtype.kind not in 'iu' or
        not np.array_equal(ids,np.unique(cl[cl >= 0])) or score.shape != ids.shape or
        score.dtype.kind != 'f' or np.any(~(np.isnan(score) | ((score >= 0) & (score <= 1))))):
        raise ValueError('invalid output contract')
    for col in out.T:
        if not np.all(np.isfinite(col)):
            raise ValueError('nonfinite relative CNA')


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--input',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--unsplit',action='store_true')
    parser.add_argument('--image-mode',choices=('aligned','withheld','shuffled'),default='aligned')
    parser.add_argument('--single-history',action='store_true')
    args = parser.parse_args(argv)
    try:
        with np.load(args.input,allow_pickle=False) as d:
            data = load_data(d)
        p = estimate_relative_cna(**data,split=not args.unsplit,
                                  image_mode=('withheld','aligned','shuffled').index(args.image_mode),
                                  single_history=args.single_history)
        validate_output(p,data['counts'].shape[0],data['bin_ids'].size)
        del data
        np.savez_compressed(args.output,**p)
    except (ValueError,TypeError,KeyError,OSError) as exc:
        print('CNA input/output rejected: '+str(exc),file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())

