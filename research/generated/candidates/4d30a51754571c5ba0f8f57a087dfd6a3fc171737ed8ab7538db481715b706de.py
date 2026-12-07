#!/usr/bin/env python3
"""Host-bin RNA CNA, corroborated clones and explicit relative-RNA histories."""
import argparse
import json
import sys
import warnings

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import logsumexp

LN2 = np.log(2.0)
TILE = 2048
PHI = 0.025
PART_CAP = 48
HISTORY_CAP = 48
OFFSETS = np.array([-0.4, 0., 0.45, 0.90, 1.35])
STATES = np.arange(1, 9)


def _report(stage, mechanism_id, **kw):
    data = {k: (int(v) if isinstance(v, (int, np.integer)) else float(v))
            for k, v in kw.items()}
    print('[bioalgo-diagnostic] ' + json.dumps(dict(stage=stage, mechanism_id=mechanism_id, **data), allow_nan=False), file=sys.stderr)


def _tiles(n, size=TILE):
    for lo in range(0, n, size):
        yield slice(lo, min(n, lo + size))


def _median(x, axis=None, destroy=False):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmedian(x, axis=axis, overwrite_input=destroy)


def _axis(data, key, shape, kinds=None):
    v = data[key]
    if v.shape != shape or (kinds is not None and v.dtype.kind not in kinds):
        raise ValueError('invalid shape or dtype: ' + key)
    return v


def _load(data):
    c = data['counts']
    if c.ndim != 2 or c.dtype.kind not in 'iu':
        raise ValueError('counts must be an integer S by G matrix')
    s, g = c.shape
    mask = _axis(data, 'count_mask', (s, g), 'b')
    refs = _axis(data, 'reference_mask', (s,), 'b')
    ids = _axis(data, 'gene_ids', (g,), 'SUiu')
    if np.unique(ids).size != g:
        raise ValueError('opaque gene IDs must be unique')
    bc_id = data['bin_ids']
    if bc_id.ndim != 1 or np.unique(bc_id).size != bc_id.size:
        raise ValueError('invalid bin IDs')
    b = bc_id.size
    idx = _axis(data, 'gene_to_bin', (g,), 'iu')
    if b > g or np.any(idx < 0) or np.any(idx >= b):
        raise ValueError('gene_to_bin outside supplied host axes')
    idx = idx.astype(np.intp, copy=False)
    chrom = _axis(data, 'bin_chromosomes', (b,))
    gene_chrom = _axis(data, 'chromosomes', (g,))
    start = _axis(data, 'bin_starts', (b,), 'iuf')
    end = _axis(data, 'bin_ends', (b,), 'iuf')
    gs = _axis(data, 'starts', (g,), 'iuf')
    ge = _axis(data, 'ends', (g,), 'iuf')
    n = _axis(data, 'bin_gene_counts', (b,), 'iu')
    if (np.any(n <= 0) or np.any(n > 25) or np.any(n != np.bincount(idx, minlength=b))
            or np.any(gene_chrom != chrom[idx]) or not all(np.isfinite(z).all() for z in (start, end, gs, ge))
            or np.any(end < start) or np.any(ge < gs)):
        raise ValueError('inconsistent host bin metadata')
    order = np.lexsort((ids, idx))
    limits = np.r_[0, np.cumsum(n, dtype=np.intp)]
    sections = _axis(data, 'section_ids', (s,))
    _axis(data, 'spot_ids', (s,))
    xy = _axis(data, 'coordinates', (s, 2), 'iuf')
    valid = (_axis(data, 'spatial_valid_mask', (s,), 'b') if 'spatial_valid_mask' in data.files
             else np.ones(s, bool))
    if not np.isfinite(xy[valid]).all():
        raise ValueError('nonfinite available coordinate')
    available = bool(_axis(data, 'image_available', (), 'b'))
    imask = _axis(data, 'image_mask', (s,), 'b')
    ixy = _axis(data, 'image_coordinates', (s, 2), 'iuf')
    rgb = data['image_rgb']
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError('image must be H by W RGB uint8')
    return c, mask, refs, order, limits, chrom, start, sections, xy, valid, (available, imask, ixy, rgb)


def _scales(c, mask, order):
    s, g = c.shape
    d = np.zeros(s, np.float64)
    for sl in _tiles(s):
        l = np.zeros(d[sl].shape, np.float64)
        n = np.zeros(l.shape, np.int64)
        for cols in _tiles(g, 64):
            genes = order[cols]
            raw, m = c[sl, genes], mask[sl, genes]
            if np.any((raw < 0) & m):
                raise ValueError('negative assayed count')
            l += np.sum(raw, axis=1, where=m, dtype=np.float64)
            n += np.sum(m, axis=1)
        np.divide(l, n, out=d[sl], where=n > 0)
    pos = d > 0
    if np.any(pos):
        d[pos] = np.median(d[pos]) / d[pos]
    return d


def _profile(c, mask, a, rows, order, mode):
    mu = np.zeros(c.shape[1], dtype=np.float64)
    if not rows.size:
        return mu
    width = max(1, min(32, 262144 // rows.size))
    for sl in _tiles(order.size, width):
        gg = order[sl]
        m = mask[np.ix_(rows, gg)]
        x = c[np.ix_(rows, gg)].astype(np.float64)
        x *= a[rows, None]
        if mode == 'mean' or mode == 'actual':
            nn = m.sum(axis=0)
            avg = np.divide(np.sum(x, axis=0, where=m), nn,
                            out=np.zeros(gg.size), where=nn > 0)
        if mode == 'mean':
            mu[gg] = avg
        else:
            if mode == 'virtual':
                m &= x > 0
            x[~m] = np.nan
            med = _median(x, axis=0, destroy=True)
            mu[gg] = np.where(np.isfinite(med) & (med > 0), med, avg if mode == 'actual' else 0.)
    return mu


def _pool(c, mask, a, mu, order, limits, rows=None):
    # Noncallable entries: zero residual, infinite variance, False mask.
    b = limits.size - 1
    s = c.shape[0] if rows is None else rows.size
    r = np.zeros((s, b), np.float32)
    v = np.full((s, b), np.inf, np.float32)
    call = np.zeros((s, b), bool)
    for j in range(b):
        gg = order[limits[j]:limits[j + 1]]
        gg = gg[np.isfinite(mu[gg]) & (mu[gg] > 0)]
        if not gg.size:
            continue
        for sl in _tiles(s):
            rr = sl if rows is None else rows[sl, None]
            ab = a[rr].reshape(-1)
            m = mask[rr, gg]
            raw = c[rr, gg]
            x = np.where(m, raw, 0).astype(np.float64)
            x *= ab[:, None]
            num = x.sum(axis=1)
            den = np.sum(m * mu[gg], axis=1)
            ok = (ab > 0) & (den > 0)
            if not np.any(ok):
                continue
            n, aa, dd = num[ok], ab[ok], den[ok]
            size = m.sum(axis=1)[ok]
            # Half a raw count changes zero contrasts only; it is not a pseudocount for D.
            rat = np.log2(np.where(n > 0, n, aa / 2)) - np.log2(dd)
            square = np.einsum('ij,ij->i', x, x)[ok]
            vv = (np.maximum(aa * n, aa * aa / 2) + PHI * square) / (LN2 * np.maximum(n, aa / 2))**2
            vv = np.maximum(vv, np.where(n > 0, 0.06**2 + 0.30**2 / size, 1.75**2))
            good = np.isfinite(rat) & np.isfinite(vv)
            ii = np.flatnonzero(ok)[good]
            r[sl, j][ii] = rat[good]
            v[sl, j][ii] = vv[good]
            call[sl, j][ii] = True
    return r, v, call


def _runs(chrom):
    bd = np.r_[0, np.flatnonzero(chrom[1:] != chrom[:-1]) + 1, chrom.size]
    return [(int(i), int(j)) for i, j in zip(bd[:-1], bd[1:]) if j > i]


def _blocks(runs):
    return [np.arange(i, min(i + 4, hi)) for lo, hi in runs for i in range(lo, hi, 4)]


def _supplied_screen(r, v, call, runs):
    n, b = r.shape
    support = np.sum(call, axis=1)
    ok = support > 0
    if np.count_nonzero(ok) <= 2:
        return ok
    offset = np.full(n, np.nan)
    noise = np.full(n, np.nan)
    for sl in _tiles(n, max(1, min(512, 262144 // max(b, 1)))):
        offset[sl] = _median(np.where(call[sl], r[sl], np.nan), axis=1, destroy=True)
        noise[sl] = _median(np.where(call[sl], v[sl], np.nan), axis=1, destroy=True)
    med = _median(offset)
    limit = max(0.22, 3.5 * 1.4826 * _median(np.abs(offset - med)))
    ok &= np.abs(offset - med) <= limit + np.sqrt(noise) / np.sqrt(np.maximum(support, 1))
    nhalf = np.zeros(n, int)
    unusual = np.zeros(n, int)
    for lo, hi in runs:
        mid = (lo + hi + 1) // 2
        for l, h in ((lo, mid), (mid, hi)):
            if h <= l:
                continue
            val = np.full(n, np.nan)
            ns = call[:, l:h].sum(axis=1)
            for sl in _tiles(n, max(1, min(512, 262144 // (h-l)))):
                val[sl] = _median(np.where(call[sl, l:h], r[sl, l:h], np.nan), axis=1, destroy=True) - offset[sl]
            good = np.isfinite(val) & (ns >= min(2, h - l))
            if np.sum(good) < 3:
                continue
            loc = _median(val[good])
            spread = max(0.24, 3.5 * 1.4826 * _median(np.abs(val[good] - loc)))
            unusual += good & (np.abs(val - loc) > spread + np.sqrt(noise) / np.sqrt(np.maximum(ns, 1)))
            nhalf += good
    return ok & (unusual <= np.floor(0.2 * nhalf))


def _row_block(r, v, sl, cols):
    x, vv = r[sl, cols], v[sl, cols]
    w = 1. / vv
    total = w.sum(axis=1)
    ns = (w > 0).sum(axis=1)
    y = np.divide((w * x).sum(axis=1), total, out=np.zeros_like(total), where=total > 0)
    # Intrablock design effect: exchangeable correlation of 0.45.
    u = np.divide(1. + 0.45 * np.maximum(ns - 1, 0), total,
                  out=np.full_like(total, np.inf), where=total > 0)
    return y, u


def _features(r, v, blocks):
    ix = [k for k, bb in enumerate(blocks) if bb.size >= 2 and np.any(np.isfinite(v[:, bb[::2]]).any(axis=1)) and np.any(np.isfinite(v[:, bb[1::2]]).any(axis=1))]
    if len(ix) > PART_CAP:
        ix = [ix[k] for k in np.linspace(0, len(ix)-1, PART_CAP, dtype=int)]
    s, m = r.shape[0], len(ix)
    views = []
    for parity in (0, 1):
        y = np.zeros((s, m), np.float32)
        w = np.zeros_like(y)
        for j, k in enumerate(ix):
            for sl in _tiles(s):
                val, u = _row_block(r, v, sl, blocks[k][parity::2])
                y[sl, j] = val
                w[sl, j] = 1. / (u + 0.12**2)
        views.append((y, w))
    return views


def _group(y, w, rows):
    m = y.shape[1]
    a = np.zeros(m)
    b = np.zeros(m)
    q = np.zeros(m)
    nn = np.zeros(m)
    for sl in _tiles(rows.size):
        x, ww = y[rows[sl]], w[rows[sl]]
        a += (ww * x).sum(axis=0, dtype=np.float64)
        b += ww.sum(axis=0, dtype=np.float64)
        q += (ww * x * x).sum(axis=0, dtype=np.float64)
        nn += (ww > 0).sum(axis=0)
    mean = np.divide(a, b, out=np.zeros(m), where=b > 0)
    spread = np.maximum(0, np.divide(q, b, out=np.zeros(m), where=b > 0) - mean**2)
    good = nn >= max(2, int(np.ceil(0.40 * rows.size)))
    var = np.full(m, np.inf)
    var[good] = (1. + 0.08 * (nn[good] - 1.)) / b[good] + spread[good] / np.minimum(nn[good], 10.) + 0.055**2
    return mean, var


def _dist(y, w, rows, model):
    p, u = model
    d = np.full(rows.size, np.inf)
    required = max(2, int(np.ceil(0.25 * y.shape[1])))
    for sl in _tiles(rows.size):
        x, ww = y[rows[sl]], w[rows[sl]]
        ok = (ww > 0) & np.isfinite(u)
        nt = ok.sum(axis=1)
        # Mean standardized residual on common support, not a zero imputation.
        z = np.where(ok, ww / (1. + ww * np.where(np.isfinite(u), u, 0.)), 0.)
        val = (z * (x - p)**2).sum(axis=1)
        np.divide(val, nt, out=d[sl], where=nt >= required)
    return d


def _replicate(left, right):
    # Signed contrast replicated across the two complementary views of each block.
    a, b = left
    c, d = right
    s1 = a[0]-c[0]
    s2 = b[0]-d[0]
    se1 = np.sqrt(a[1]+c[1])
    se2 = np.sqrt(b[1]+d[1])
    ok = np.isfinite(se1) & np.isfinite(se2)
    evidence = ok & (s1*s2 > 0) & (np.abs(s1) >= np.maximum(0.13, se1)) & (np.abs(s2) >= np.maximum(0.13, se2))
    opposite = ok & (s1*s2 < 0) & (np.abs(s1) >= se1) & (np.abs(s2) >= se2)
    return np.count_nonzero(evidence) >= max(2, int(np.ceil(0.12 * np.count_nonzero(ok)))) and np.sum(evidence) > np.sum(opposite)


def _models(views, rows):
    return tuple(_group(y, w, rows) for y, w in views)


def _tight(d, e):
    # A missing competing distance is not evidence for the proposed group.
    out = np.zeros(d.shape, dtype=bool)
    both = np.isfinite(d) & np.isfinite(e)
    out[both] = (d[both] < 3.) & (e[both] - d[both] >= 0.12 + 0.12*d[both])
    return out


def _bisect(views, rows, min_group, iters):
    y, w = views[0]
    base = _group(y, w, rows)
    dist = _dist(y, w, rows, base)
    finite = np.flatnonzero(np.isfinite(dist))
    if finite.size < 2 * min_group:
        return None
    # Seed opposite tails of the most overdispersed supported discovery feature.
    total = np.zeros(y.shape[1]); scatter = np.zeros_like(total)
    for sl in _tiles(rows.size):
        xx, ww = y[rows[sl]], w[rows[sl]]
        total += ww.sum(axis=0)
        scatter += (ww * (xx - base[0])**2).sum(axis=0)
    quality = np.where(np.isfinite(base[1]), scatter / np.maximum(total, 1e-12), -1.)
    j = int(np.argmax(quality))
    good = rows[finite][w[rows[finite], j] > 0]
    if good.size < 2 * min_group:
        return None
    q = np.quantile(y[good, j], [0.25, 0.75])
    left, right = good[y[good, j] <= q[0]], good[y[good, j] >= q[1]]
    if q[0] >= q[1]:
        return None
    for _ in range(iters):
        if min(left.size, right.size) < min_group:
            return None
        da, db = (_dist(y, w, rows, _group(y, w, gg)) for gg in (left, right))
        left = rows[np.isfinite(da) & (da <= db)]
        right = rows[np.isfinite(db) & (db < da)]
    if min(left.size, right.size) < min_group:
        return None
    la, rb = _models(views, left), _models(views, right)
    if not _replicate(la, rb):
        return None
    accept_a = np.ones(rows.size, bool)
    accept_b = np.ones(rows.size, bool)
    for h, (yy, ww) in enumerate(views):
        da, db = _dist(yy, ww, rows, la[h]), _dist(yy, ww, rows, rb[h])
        accept_a &= _tight(da, db)
        accept_b &= _tight(db, da)
    left, right = rows[accept_a], rows[accept_b]
    if min(left.size, right.size) < min_group:
        return None
    la, rb = _models(views, left), _models(views, right)
    return (left, right, la, rb) if _replicate(la, rb) else None


def _zero_model(m):
    return ((np.zeros(m), np.full(m, 0.10**2)),) * 2


def _normal_component(r, v, blocks, rows):
    views = _features(r, v, blocks)
    m = views[0][0].shape[1]
    if m < 2:
        return np.empty(0, np.intp)
    min_group = max(3, int(np.ceil(0.06 * rows.size)))
    found = _bisect(views, rows, min_group, 3)
    if found is None:
        return np.empty(0, np.intp)
    for low_rows, low, other in ((found[0], found[2], found[3]), (found[1], found[3], found[2])):
        def flatter(lo, hi):
            ok = np.isfinite(lo[1]) & np.isfinite(hi[1])
            if np.count_nonzero(ok) < 2:
                return False
            lb = np.median(np.maximum(0., np.abs(lo[0][ok]) - np.sqrt(lo[1][ok])))
            hb = np.median(np.maximum(0., np.abs(hi[0][ok]) - np.sqrt(hi[1][ok])))
            return np.median(np.abs(lo[0][ok])) <= 0.18 and hb - lb >= 0.075
        if (all(flatter(lo, hi) for lo, hi in zip(low, other))
                and _replicate(other, _zero_model(m))):
            return low_rows
    return np.empty(0, np.intp)


def _reference(c, mask, a, refs, order, limits, runs, blocks):
    rows = np.flatnonzero(a > 0)
    supplied = np.flatnonzero(refs & (a > 0))
    if supplied.size:
        mu = _profile(c, mask, a, supplied, order, 'mean')
        r, v, call = _pool(c, mask, a, mu, order, limits, supplied)
        keep = supplied[_supplied_screen(r, v, call, runs)]
        del r, v, call
        if keep.size:
            return _profile(c, mask, a, keep, order, 'actual'), keep
    mu = _profile(c, mask, a, rows, order, 'virtual')
    if not rows.size:
        return mu, rows
    r, v, call = _pool(c, mask, a, mu, order, limits)
    burden = np.full(rows.size, np.nan)
    for sl in _tiles(rows.size, max(1, min(512, 262144 // max(1, r.shape[1])))):
        ii = rows[sl]
        burden[sl] = _median(np.where(call[ii], np.abs(r[ii]), np.nan), axis=1, destroy=True)
    del r, v, call
    good = np.isfinite(burden)
    if np.any(good):
        low = rows[good & (burden <= np.quantile(burden[good], 0.75))]
        mu = _profile(c, mask, a, low, order, 'virtual')
    # An unusable supplied set follows this virtual-only fallback.
    if np.any(refs) or not np.any(mu > 0):
        return mu, np.empty(0, np.intp)
    r, v, call = _pool(c, mask, a, mu, order, limits)
    del call
    keep = _normal_component(r, v, blocks, rows)
    del r, v
    if keep.size:
        return _profile(c, mask, a, keep, order, 'actual'), keep
    return mu, keep


def _calibrate(r, v, call, keep):
    b = r.shape[1]
    center = np.zeros(b)
    sd = np.full(b, np.nan)
    nn = np.zeros(b, dtype=int)
    for j in range(b):
        k = keep[call[keep, j]]
        nn[j] = k.size
        if k.size >= 3:
            x = r[k, j]
            center[j] = np.median(x)
            sd[j] = 1.4826 * np.median(np.abs(x - center[j]))
    good = np.isfinite(sd)
    fallback = max(0.20, float(np.median(sd[good]))) if np.any(good) else 0.20
    floor = np.where(good, np.maximum(0.10, sd), fallback)
    center_error = np.where(good, (1.253 * floor)**2 / np.maximum(nn, 1), fallback**2)
    for sl in _tiles(r.shape[0], max(1, min(TILE, 262144 // max(1, b)))):
        r[sl] -= center * call[sl]
        v[sl] += floor**2 + center_error


def _part_assign(view, rows, center, supported, need):
    """Compare every contender on the identical observed coordinates of a row."""
    y, w = view
    winner = np.full(rows.size, -1, np.int32)
    best = np.full(rows.size, np.inf)
    shared = np.flatnonzero(supported.all(axis=0))
    if shared.size < need:
        return winner, best
    for sl in _tiles(rows.size):
        ix = np.ix_(rows[sl], shared)
        x, ww = y[ix], w[ix]
        n = np.count_nonzero(ww, axis=1)
        loss = np.empty((n.size, center.shape[0]), np.float64)
        for j, p in enumerate(center[:, shared]):
            loss[:, j] = np.sum(ww * (x - p)**2, axis=1)
        first = np.argmin(loss, axis=1)
        lowest = loss[np.arange(n.size), first]
        ok = n >= need
        np.divide(lowest, n, out=best[sl], where=ok)
        if center.shape[0] > 1:
            loss[np.arange(n.size), first] = np.inf
            ok &= (loss.min(axis=1) - lowest) > 1.e-10 * n
        winner[sl] = np.where(ok, first, -1)
    return winner, best


def _part_centers(view, rows, membership, k):
    y, w = view
    m = y.shape[1]
    center = np.zeros((k + 1, m), np.float64)
    supported = np.ones((k + 1, m), bool)
    for j in range(1, k + 1):
        group = rows[membership == j]
        num, den = np.zeros(m), np.zeros(m)
        donors = np.zeros(m, dtype=np.int64)
        for sl in _tiles(group.size):
            ix = group[sl]
            x, ww = y[ix], w[ix].astype(np.float64)
            num += (ww * x).sum(axis=0)
            den += ww.sum(axis=0)
            donors += np.count_nonzero(ww, axis=0)
        supported[j] = (donors >= 2) & (den > 0)
        np.divide(num, den, out=center[j], where=supported[j])
    return center, supported


def _part_fit(view, rows, k, need, min_group):
    """Zero-anchored weighted Lloyd fit in one view; no held-out inputs."""
    y, w = view
    center = np.zeros((k + 1, y.shape[1]), np.float64)
    supported = np.ones(center.shape, bool)
    rng = np.random.default_rng(24301)
    for j in range(1, k + 1):
        _, best = _part_assign(view, rows, center[:j], supported[:j], need)
        # Deterministic distance-weighted draws from the current common support.
        cumulative = np.cumsum(np.where(np.isfinite(best), best, 0.))
        total = cumulative[-1]
        if total <= 0:
            return None
        draw = min(rng.random() * total, np.nextafter(total, 0.))
        seed = rows[np.searchsorted(cumulative, draw, side='right')]
        center[j] = y[seed]
        supported[j] = w[seed] > 0
    previous = None
    for _ in range(6):
        membership, _ = _part_assign(view, rows, center, supported, need)
        sizes = np.bincount(membership[membership > 0], minlength=k + 1)[1:]
        if np.any(sizes == 0):
            return None
        if previous is not None and np.array_equal(previous, membership):
            break
        center, supported = _part_centers(view, rows, membership, k)
        previous = membership
    if np.any(sizes < min_group) or np.count_nonzero(supported.all(axis=0)) < need:
        return None
    return center, supported, membership


def _part_domain(views, train, held, need):
    """Freeze a model-size-independent, fold-specific scoring domain."""
    coords = []
    scored = np.ones(held.size, bool)
    for _, w in views:
        donors = np.zeros(w.shape[1], dtype=np.int64)
        for sl in _tiles(train.size):
            donors += np.count_nonzero(w[train[sl]], axis=0)
        cols = np.flatnonzero(donors >= 2)
        coords.append(cols)
        for sl in _tiles(held.size):
            scored[sl] &= np.count_nonzero(w[np.ix_(held[sl], cols)], axis=1) >= need
    test = held[scored]
    null = 0.
    for (y, w), cols in zip(views, coords):
        for sl in _tiles(test.size):
            ix = np.ix_(test[sl], cols)
            x = y[ix].astype(np.float64)
            ww = w[ix]
            null += np.sum(np.sum(ww * x**2, axis=1) / np.count_nonzero(ww, axis=1))
    return test, coords, float(null)


def _part_gain(view, rows, coords, winner, center, supported):
    """Total null minus predictive loss; unresolved rows contribute zero gain."""
    y, w = view
    gain = 0.
    resolved = np.flatnonzero(winner > 0)
    for sl in _tiles(resolved.size):
        idx = resolved[sl]
        ix = np.ix_(rows[idx], coords)
        x, ww = y[ix], w[ix]
        models = np.ix_(winner[idx], coords)
        p = center[models]
        observed = ww > 0
        complete = np.all(~observed | supported[models], axis=1)
        delta = np.sum(ww * p * (2. * x - p), axis=1) / observed.sum(axis=1)
        gain += np.sum(delta[complete])
    return float(gain)


def _partition(r, v, blocks, pool):
    labels = np.full(r.shape[0], -1, dtype=np.int32)
    # Stats: candidate sizes possible and fully assessed, selected K, final
    # scoreable rows, replicated winners before the size floor, penalized gain.
    min_group = max(3, int(np.ceil(0.025 * pool.size)))
    cap = min(6, (pool.size // 2) // min_group)
    if cap == 0:
        return labels, (0, 0, 0, 0, 0, None)
    views = _features(r, v, blocks)
    m = views[0][0].shape[1]
    need = max(2, int(np.ceil(0.25 * m)))
    if m < need:
        return labels, (0, 0, 0, 0, 0, None)
    shuffled = np.random.default_rng(90413).permutation(pool)
    folds = [np.sort(shuffled[::2]), np.sort(shuffled[1::2])]
    domains = [_part_domain(views, folds[f], folds[1-f], need) for f in range(2)]
    null = sum(d[2] for d in domains)
    if null <= 0. or any(d[0].size == 0 for d in domains):
        return labels, (0, 0, 0, 0, 0, None)

    assessed = selected = 0
    best = 0.
    for k in range(1, cap + 1):
        gain = 0.
        fits = 0
        for train, (test, coords, _) in zip(folds, domains):
            for h in (0, 1):
                fit = _part_fit(views[h], train, k, need, min_group)
                if fit is None:
                    continue
                source, source_ok, membership = fit
                target, target_ok = _part_centers(views[1-h], train, membership, k)
                if np.any(np.count_nonzero(target_ok[1:, coords[1-h]], axis=1) < need):
                    continue
                fits += 1
                choice, _ = _part_assign(views[h], test, source, source_ok, need)
                gain += _part_gain(views[1-h], test, coords[1-h], choice, target, target_ok)
        if fits == 4:
            assessed += 1
            objective = gain / null - 0.01 * k
            if objective > best + 1.e-12:
                best, selected = objective, k
    if selected == 0:
        return labels, (cap, assessed, 0, 0, 0, None)

    # One full refit, anchored in even bins. Its training memberships give
    # the odd-bin centroids the same identity without using held-out labels.
    fit = _part_fit(views[0], pool, selected, need, min_group)
    if fit is None:
        return labels, (cap, assessed, selected, 0, 0, best)
    even, even_ok, membership = fit
    odd, odd_ok = _part_centers(views[1], pool, membership, selected)
    a, da = _part_assign(views[0], pool, even, even_ok, need)
    b, db = _part_assign(views[1], pool, odd, odd_ok, need)
    scoreable = np.isfinite(da) & np.isfinite(db)
    agree = scoreable & (a > 0) & (a == b)
    # Do not redistribute the members of a discarded agreement group.
    for j in range(1, selected + 1):
        members = agree & (a == j)
        if np.count_nonzero(members) >= min_group:
            labels[pool[members]] = j - 1
    return labels, (cap, assessed, selected, int(scoreable.sum()), int(agree.sum()), best)


def _clone_profiles(r, v, blocks, labels, ids):
    means = np.zeros((ids.size, len(blocks)))
    vari = np.full_like(means, np.inf)
    for i, cid in enumerate(ids):
        rows = np.flatnonzero(labels == cid)
        for j, cols in enumerate(blocks):
            total = total_x = total_xx = 0.
            ns = 0
            for sl in _tiles(rows.size):
                rr = rows[sl, None]
                x, u = _row_block(r, v, rr, cols)
                w = 1. / (u + 0.10**2)
                total += np.sum(w, dtype=float)
                total_x += np.dot(w.astype(float), x.astype(float))
                total_xx += np.sum(w*x*x, dtype=float)
                ns += np.count_nonzero(w)
            if ns >= max(3, int(np.ceil(rows.size / 2))) and total > 0:
                avg = total_x / total
                means[i, j] = avg
                hetero = max(0., total_xx/total - avg**2)
                vari[i, j] = (1. + 0.08*(ns-1)) / total + hetero / min(ns, 10) + 0.055**2
    return means, vari


def _transitions(doubles):
    ok = STATES <= (4 if any(doubles) else 8)
    t = STATES[ok]
    root = -0.85 * np.abs(t - 2)
    root -= logsumexp(root)
    arms = []
    for doubled in doubles:
        source = t * (2 if doubled else 1)
        w = -0.85 * np.abs(source[:, None] - STATES)
        arms.append(w - logsumexp(w, axis=1, keepdims=True))
    return root, arms


def _history(y, u):
    k, b = y.shape
    expectation = np.log2(STATES / 2.)[None, :] - OFFSETS[:, None]
    emit = -0.5 * (y[:, :, None, None] - expectation)**2 / (u[:, :, None, None] + 0.15**2)
    histories = ((False,), (True,)) if k == 1 else ((False, False), (True, True), (True, False), (False, True))
    evidence = []
    for model in histories:
        root, arms = _transitions(model)
        terminal = [logsumexp(e[:, :, None, :] + a[None, None, :, :], axis=-1)
                    for e, a in zip(emit, arms)]
        joint = terminal[0] if k == 1 else terminal[0][:, :, None, :] + terminal[1][:, None, :, :]
        block = logsumexp(joint + root, axis=-1)
        # The offset is clone-wide: product across blocks precedes grid marginalization.
        evidence.append(logsumexp(0.65 * block.sum(axis=0)) - k*np.log(OFFSETS.size))
    ev = np.asarray(evidence)
    posterior = np.exp(ev - logsumexp(ev))
    return np.asarray(histories, float).T @ posterior


def _top(eligible, weight):
    ix = np.flatnonzero(eligible)
    return np.sort(ix[np.lexsort((ix, -weight[ix]))[:HISTORY_CAP]])


def _scores(means, vari, has_ref, mode):
    k, b = means.shape
    final = np.full(k, np.nan)
    control = np.full(k, np.nan)
    precision = np.where(np.isfinite(vari), 1. / (vari + 0.15**2), 0.)
    fit = np.zeros(k, dtype=int)
    paired = np.zeros(k, bool)
    partner_row = np.full(k, -1, dtype=int)
    weights = np.zeros(k)
    denom = precision.sum(axis=1)
    margins = []
    deltas = []
    pair_attempts = fallback = 0
    eligible_pairs = 0
    candidates = []
    def adequacy(j, ix):
        return ix.size >= 3 and denom[j] > 0 and precision[j, ix].sum() / denom[j] >= 0.30
    def report_fit(j, ix, p):
        fit[j] = ix.size
        weights[j] = precision[j, ix].sum()
        pc = np.clip(p, 1e-12, 1-1e-12)
        margins.append(abs(np.log(pc/(1-pc))))
    def shrink(j, ix, p):
        portion = precision[j, ix].sum() / denom[j]
        reliability = portion * min(1., ix.size / 8.) * abs(2*p-1)
        return 0.5 + reliability*(p-0.5)
    if has_ref:
        for i in range(k):
            for j in range(i+1, k):
                common = (precision[i] > 0) & (precision[j] > 0)
                w = np.minimum(precision[i], precision[j])
                ix = _top(common, w)
                if adequacy(i, ix) and adequacy(j, ix):
                    distance = np.average((means[i, ix]-means[j, ix])**2, weights=w[ix])
                    candidates.append((float(distance), i, j, ix))
        eligible_pairs = len(candidates)
        for _, i, j, ix in sorted(candidates, key=lambda item: item[:3]):
            if paired[i] or paired[j]:
                continue
            pair_attempts += 1
            jj = [i, j]
            pp = _history(means[np.ix_(jj, ix)], vari[np.ix_(jj, ix)])
            for h, a in enumerate(jj):
                p0 = _history(means[a:a+1, ix], vari[a:a+1, ix])[0]
                control[a] = shrink(a, ix, p0)
                estimate = shrink(a, ix, pp[h])
                deltas.append(abs(estimate-control[a]))
                final[a] = control[a] if mode == 'singleton' else estimate
                report_fit(a, ix, p0 if mode == 'singleton' else pp[h])
                paired[a] = True
            # Commit the relation only after the joint and both matched controls finish.
            partner_row[i] = j
            partner_row[j] = i
        for j in np.flatnonzero(~paired):
            ix = _top(precision[j] > 0, precision[j])
            if adequacy(j, ix):
                fallback += 1
                p = _history(means[j:j+1, ix], vari[j:j+1, ix])[0]
                final[j] = shrink(j, ix, p)
                report_fit(j, ix, p)
    # Per-clone quantities stay in the in-process audit; CLI emits only population summaries.
    audit = dict(eligible_blocks=(precision > 0).sum(axis=1), fitted_blocks=fit,
                 eligible_precision=denom, fitted_precision=weights, omitted_precision=np.maximum(0., denom-weights),
                 intersection_singleton=control, paired=paired, partner_row=partner_row)
    fractions = np.divide(weights, denom, out=np.zeros_like(weights), where=denom > 0)
    stats = dict(selected=int(paired.sum()), eligible=k, changed=int(np.count_nonzero(deltas)) if mode == 'paired' else 0,
                 mean_absolute_change=float(np.mean(deltas)) if deltas and mode == 'paired' else 0.)
    if margins:
        stats.update(statistic_min=min(margins), statistic_median=np.median(margins), statistic_max=max(margins))
    _report('intervention', 4, **stats)
    _report('branch_coverage', 4, selected=pair_attempts, eligible=eligible_pairs)
    _report('branch_coverage', 5, selected=fallback, eligible=k-int(paired.sum()))
    _report('branch_applied', 4, selected=int(np.count_nonzero(fit)), entries=int(fit.sum()),
            mean_own_weight=float(np.mean(fractions)) if k else 0., scale_mean=float(denom.sum()), scale_min=float(weights.sum()))
    _report('branch_applied', 5, selected=k, entries=int(audit['eligible_blocks'].sum()),
            scale_mean=float(audit['omitted_precision'].sum()))
    return final, audit


def _genomic(r, v, call, chrom, bin_starts):
    # Host ordering is authoritative; coordinates validate it but never redefine bin membership.
    out = np.zeros_like(r)
    if not chrom.size:
        return out
    adj = chrom[1:] == chrom[:-1]
    # An out-of-order host pair is not considered a forward adjacency.
    adj &= bin_starts[1:] >= bin_starts[:-1]
    for sl in _tiles(r.shape[0], max(1, min(TILE, 262144 // chrom.size))):
        x, u, ok = r[sl], v[sl], call[sl]
        w = 1. / u
        mass = w.copy()
        num = w*x
        err = w.copy()
        if chrom.size > 1:
            gap = np.abs(x[:, 1:] - x[:, :-1])
            gate = adj & ok[:, 1:] & ok[:, :-1] & (gap <= 2.25*np.sqrt(u[:, 1:] + u[:, :-1]))
            weight = 0.50 * gate
            wl = weight*w[:, :-1]
            wr = weight*w[:, 1:]
            mass[:, 1:] += wl
            mass[:, :-1] += wr
            num[:, 1:] += wl*x[:, :-1]
            num[:, :-1] += wr*x[:, 1:]
            err[:, 1:] += weight*wl
            err[:, :-1] += weight*wr
        m = np.divide(num, mass, out=np.zeros_like(num), where=ok)
        sd = np.divide(np.sqrt(err), mass, out=np.zeros_like(num), where=ok)
        out[sl] = np.where(ok, np.sign(m)*np.maximum(0., np.abs(m)-0.85*sd), 0.)
    return out


def _patches(img, rows, sections, mode):
    available, image_mask, xy, rgb = img
    if not available or mode == 'withheld' or not rows.size:
        return None, None
    eligible = rows[image_mask[rows]]
    if not eligible.size:
        return None, None
    feat = np.zeros((rows.size, 20), dtype=np.float32)
    valid = np.zeros(rows.size, bool)
    h, w = rgb.shape[:2]
    for spot in eligible:
        x, y = xy[spot]
        if not (np.isfinite(x) and np.isfinite(y) and 0 <= x < w and 0 <= y < h):
            continue
        x, y = int(np.rint(x)), int(np.rint(y))
        if not (x >= 16 and x+16 < w and y >= 16 and y+16 < h):
            continue
        out = []
        for rad in (6, 16):
            od = -np.log((rgb[y-rad:y+rad+1, x-rad:x+rad+1].astype(np.float32) + 1.) / 256.)
            hematox = np.maximum(0., od @ np.array([0.65, 0.70, 0.29], np.float32))
            stain = od[..., 1] - od[..., 2]
            dx = np.abs(np.diff(hematox, axis=1))
            dy = np.abs(np.diff(hematox, axis=0))
            out.extend([*od.mean(axis=(0, 1)), hematox.std(), stain.mean(), stain.std(),
                        np.quantile(hematox, 0.85), dx.mean(), dy.mean(), np.mean(hematox > 0.65)])
        i = np.searchsorted(rows, spot)
        feat[i] = out
        valid[i] = True
    if np.any(valid):
        sample = feat[np.flatnonzero(valid)[::max(1, np.count_nonzero(valid)//4096)]]
        med = np.median(sample, axis=0)
        sd = np.maximum(0.04, 1.4826*np.median(np.abs(sample-med), axis=0))
        feat[valid] = np.clip((feat[valid] - med) / sd, -5., 5.)
        if mode == 'shuffled':
            for section in np.unique(sections[rows[valid]]):
                ii = np.flatnonzero(valid & (sections[rows] == section))
                if ii.size > 1:
                    feat[ii] = feat[np.roll(ii, ii.size//2)]
    return feat, valid


def _spatial(source, dst, v, call, sections, xy, valid, img, mode):
    dst[:] = source
    rows = np.flatnonzero(valid & call.any(axis=1))
    feat, patch_ok = _patches(img, rows, sections, mode)
    valid_patches = int(np.sum(patch_ok)) if patch_ok is not None else 0
    geom_edges = rna_edges = morph_edges = changed_edges = changed_rows = updated_rows = 0
    change = 0.
    if rows.size:
        sec = sections[rows]
        sort = np.argsort(sec, kind='stable')
        bounds = np.r_[0, np.flatnonzero(sec[sort][1:] != sec[sort][:-1])+1, sort.size]
        for l, h in zip(bounds[:-1], bounds[1:]):
            ii = sort[l:h]
            rr = rows[ii]
            if rr.size < 2:
                continue
            points, inverse = np.unique(xy[rr], axis=0, return_inverse=True)
            by_point = np.argsort(inverse, kind='stable')
            lim = np.r_[0, np.cumsum(np.bincount(inverse))]
            tree = cKDTree(points)
            cap = 12
            size = min(cap+2, points.shape[0])
            if points.shape[0] >= 2:
                ds, _ = tree.query(points[::max(1, points.shape[0]//4096)], k=2)
                radius = 3.0 * np.median(ds[:, 1])
            else:
                radius = 0.
            for sl in _tiles(points.shape[0], 256):
                dd, pp = tree.query(points[sl], k=list(range(1, size+1)))
                for at, (dist, ps) in enumerate(zip(dd, pp), sl.start):
                    if size == cap+2 and dist[-1] == dist[-2] and dist[-1] <= radius:
                        # Expand only boundary ties of distinct coordinates; each duplicate bucket is capped.
                        ps = np.asarray(tree.query_ball_point(points[at], np.nextafter(dist[-1], np.inf)), dtype=int)
                        dist = np.linalg.norm(points[ps]-points[at], axis=1)
                    take = dist <= radius
                    ps, dist = ps[take], dist[take]
                    if not ps.size:
                        continue
                    neighbor_local = np.concatenate([by_point[lim[p]:min(lim[p+1], lim[p]+cap+1)] for p in ps])
                    distance = np.repeat(dist, np.minimum(lim[ps+1]-lim[ps], cap+1))
                    rank = np.lexsort((rr[neighbor_local], distance))[:cap+1]
                    neighbor_local, distance = neighbor_local[rank], distance[rank]
                    for local in by_point[lim[at]:lim[at+1]]:
                        nonself = np.flatnonzero(neighbor_local != local)[:cap]
                        nbrs = neighbor_local[nonself]
                        if not nbrs.size:
                            continue
                        spot = rr[local]
                        own = source[spot]
                        own_call = call[spot]
                        w0 = np.zeros_like(own); w1 = np.zeros_like(own)
                        sum0 = np.zeros_like(own); sum1 = np.zeros_like(own)
                        geom_edges += nbrs.size
                        for q, dr in zip(nbrs, distance[nonself]):
                            j = rr[q]
                            both = own_call & call[j]
                            if np.sum(both) < max(1, min(4, int(np.sum(own_call)*0.15))):
                                continue
                            d = np.mean((own[both]-source[j, both])**2 / (v[spot, both]+v[j, both]+0.10**2))
                            if d > 2.25:
                                continue
                            sim = float(np.exp(-d - dr/max(radius, 1e-12)))
                            mult = 1.
                            rna_edges += 1
                            if feat is not None and patch_ok[ii[local]] and patch_ok[ii[q]]:
                                morph_edges += 1
                                fd = np.mean((feat[ii[local]]-feat[ii[q]])**2)
                                mult = float(0.15 + 0.85*np.exp(-0.5*fd))
                                changed_edges += int(mult < 1.)
                            delta = source[j, both] - own[both]
                            w0[both] += sim
                            sum0[both] += sim*delta
                            w1[both] += sim*mult
                            sum1[both] += sim*mult*delta
                        scale = 0.15 / np.maximum(w0, 1.)
                        spatial = own + scale*sum1
                        rn_only = own + scale*sum0
                        # h_RNA=min(0.15,0.15*w0); h=h_RNA*w1/w0, without division at 0.
                        dst[spot] = spatial
                        changed_rows += int(np.any(spatial != rn_only))
                        updated_rows += int(np.any(spatial != own))
                        change += float(np.abs(spatial-rn_only).sum(dtype=float))
    _report('branch_coverage', 2, selected=valid_patches, eligible=rows.size)
    _report('branch_applied', 2, selected=changed_edges, entries=morph_edges)
    _report('intervention', 2, selected=valid_patches, eligible=rows.size, changed=changed_rows,
            mean_absolute_change=change/max(1, int(np.count_nonzero(call)))) if changed_rows <= valid_patches else _report('intervention', 2, selected=rows.size, eligible=rows.size, changed=changed_rows, mean_absolute_change=change/max(1, int(np.count_nonzero(call))))
    _report('branch_coverage', 6, selected=rna_edges, eligible=geom_edges)
    _report('intervention', 6, selected=rows.size, eligible=rows.size, changed=updated_rows)


def estimate_relative_cna(c, mask, refs, order, limits, chrom, starts, sections, xy, valid, image,
                          history_mode='paired', image_mode='registered', *, return_history_audit=False):
    """Return predictions, or (predictions, per-clone fit audit) for in-process evaluation."""
    runs = _runs(chrom)
    blocks = _blocks(runs)
    a = _scales(c, mask, order)
    mu, keep = _reference(c, mask, a, refs, order, limits, runs, blocks)
    used = np.zeros(c.shape[0], bool)
    used[keep] = True
    r, v, call = _pool(c, mask, a, mu, order, limits)
    used &= call.any(axis=1)
    keep = np.flatnonzero(used)
    _calibrate(r, v, call, keep)
    _report('baseline', 0, reference_count=keep.size, genes=mu.size, zero_genes=int(np.count_nonzero(mu == 0)))
    _report('intervention', 0, selected=keep.size, eligible=int(np.count_nonzero(a)), changed=keep.size)
    pool = np.flatnonzero((~used) & call.any(axis=1))
    labels, (cap, assessed, k, both_scored, replicated, margin) = _partition(r, v, blocks, pool)
    ids = np.unique(labels[labels >= 0])
    assigned = int(np.count_nonzero(labels >= 0))
    _report('branch_coverage', 17, selected=assessed, eligible=cap)
    _report('branch_applied', 17, selected=k, entries=both_scored)
    selection_stat = {} if margin is None else dict(statistic_max=margin, threshold=1.e-12)
    _report('intervention', 17, selected=replicated, eligible=pool.size,
            changed=assigned, **selection_stat)
    if ids.size and keep.size:
        means, vari = _clone_profiles(r, v, blocks, labels, ids)
    else:
        means = np.zeros((ids.size, 0))
        vari = np.empty_like(means)
    scores, history_audit = _scores(means, vari, bool(keep.size), history_mode)
    baseline = _genomic(r, v, call, chrom, starts)
    _spatial(baseline, r, v, call, sections, xy, valid, image, image_mode)
    result = dict(relative_cna=r, callable_mask=call, clone_labels=labels, wgd_clone_ids=ids,
                  wgd_score=scores, normal_reference_mask=used)
    if return_history_audit:
        partner_clone_id = history_audit.pop('partner_row')
        linked = partner_clone_id >= 0
        partner_clone_id[linked] = ids[partner_clone_id[linked]]
        history_audit['partner_clone_id'] = partner_clone_id
        return result, history_audit
    return result


def _check(out, s, b):
    r, call = out['relative_cna'], out['callable_mask']
    labels, used = out['clone_labels'], out['normal_reference_mask']
    ids, scores = out['wgd_clone_ids'], out['wgd_score']
    if (r.shape != (s,b) or call.shape != (s,b) or labels.shape != (s,) or used.shape != (s,)
            or scores.shape != ids.shape or np.any(labels[used] != -1)
            or not np.array_equal(ids, np.unique(labels[labels >= 0]))
            or np.any(np.isinf(scores)) or np.any((scores < 0)|(scores > 1))):
        raise ValueError('internal host-axis or WGD contract violation')
    for sl in _tiles(s, max(1, min(TILE, 262144 // max(b, 1)))):
        if not np.isfinite(r[sl]).all() or np.any(r[sl][~call[sl]] != 0):
            raise ValueError('internal CNA storage violation')


def main(argv=None):
    par = argparse.ArgumentParser()
    par.add_argument('--input', required=True)
    par.add_argument('--output', required=True)
    par.add_argument('--history-mode', choices=('paired','singleton'), default='paired')
    par.add_argument('--image-mode', choices=('registered','withheld','shuffled'), default='registered')
    args = par.parse_args(argv)
    try:
        with np.load(args.input, allow_pickle=False) as data:
            tensors = _load(data)
        result = estimate_relative_cna(*tensors, history_mode=args.history_mode, image_mode=args.image_mode)
        _check(result, tensors[0].shape[0], tensors[5].size)
        del tensors
        with open(args.output, 'wb') as fh:
            np.savez_compressed(fh, **result)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        print('candidate failed: ' + str(exc), file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
