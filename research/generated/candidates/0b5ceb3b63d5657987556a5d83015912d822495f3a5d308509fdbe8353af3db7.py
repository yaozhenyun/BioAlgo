#!/usr/bin/env python3
"""Masked bin CNA, cross-fitted genomic partitions, and conditional history."""
import argparse
import json
import sys
from itertools import combinations
import warnings

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import logsumexp
from scipy.spatial import cKDTree

LN2 = np.log(2.0)
PSEUDO_FRAC = 0.05
TILE = 1_000_000
MAD = 1.4826
DISPLAY_FLOOR = 0.12 ** 2
HISTORY_FLOOR = 0.10 ** 2
PRIVATE_LIMIT = 0.25


def diagnostic(stage, mechanism_id, **fields):
    print('[bioalgo-diagnostic] ' + json.dumps(dict(stage=stage, mechanism_id=mechanism_id, **fields), allow_nan=False), file=sys.stderr)


def nm(x, axis=None):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmedian(x, axis=axis)


def slices(n, width):
    width = max(1, int(width))
    for i in range(0, n, width):
        yield slice(i, min(n, i + width))


def mask(a, shape, name):
    if a.shape != shape or a.dtype.kind != 'b':
        raise ValueError(name + ' must be boolean with the declared axes')
    return a


def axis(a, n, name, numeric=False):
    if a.shape != (n,) or (numeric and (a.dtype.kind not in 'iuf' or not np.isfinite(a).all())):
        raise ValueError('invalid ' + name + ' axis')
    return a if numeric else a.astype(str)


def boundaries(x):
    return np.r_[0, np.flatnonzero(x[1:] != x[:-1]) + 1, len(x)] if len(x) else np.array([0])


class Observations:
    def __init__(self, d):
        self.c = d['counts']
        if self.c.ndim != 2 or self.c.dtype.kind not in 'iu':
            raise ValueError('counts must be an integer spot by gene matrix')
        self.S, self.G = self.c.shape
        S, G = self.c.shape
        self.m = mask(d['count_mask'], (S, G), 'count_mask')
        self.ref = mask(d['reference_mask'], (S,), 'reference_mask')
        gc = axis(d['chromosomes'], G, 'chromosomes')
        gs = axis(d['starts'], G, 'starts', True)
        ge = axis(d['ends'], G, 'ends', True)
        gi = axis(d['gene_ids'], G, 'gene_ids')
        bi = d['bin_ids']
        if bi.ndim != 1:
            raise ValueError('bin_ids must be one-dimensional')
        B = self.B = len(bi)
        bi = axis(bi, B, 'bin_ids')
        bc = axis(d['bin_chromosomes'], B, 'bin_chromosomes')
        bs = axis(d['bin_starts'], B, 'bin_starts', True)
        be = axis(d['bin_ends'], B, 'bin_ends', True)
        size = d['bin_gene_counts']
        gb = d['gene_to_bin']
        if (gb.shape != (G,) or gb.dtype.kind not in 'iu' or np.any(gb < 0) or np.any(gb >= B)
                or size.shape != (B,) or size.dtype.kind not in 'iu' or np.any(size < 1) or np.any(size > 25)
                or np.any(gs > ge) or np.any(bs > be) or len(np.unique(gi)) != G or len(np.unique(bi)) != B):
            raise ValueError('invalid host gene/bin axes')
        gb = gb.astype(np.intp, copy=False)
        if not np.array_equal(np.bincount(gb, minlength=B), size) or np.any(gc != bc[gb]):
            raise ValueError('inconsistent gene_to_bin membership')
        self.bo = np.lexsort((bi, be, bs, bc))
        self.restore = np.argsort(self.bo)
        self.go = np.lexsort((gi, ge, gs, self.restore[gb]))
        self.cut = np.r_[0, np.cumsum(size[self.bo], dtype=np.intp)]
        cb = boundaries(bc[self.bo])
        self.chrom = [slice(a, b) for a, b in zip(cb[:-1], cb[1:])]
        self.halves = []
        self.blocks = [[], []]
        parity = 0
        for cs in self.chrom:
            a, b = cs.start, cs.stop
            mid = a + (b - a + 1) // 2
            self.halves.append(slice(a, mid))
            if mid < b:
                self.halves.append(slice(mid, b))
            width = min(6, max(1, (b - a) // 2))
            for j in range(a, b, width):
                self.blocks[parity].append(slice(j, min(b, j + width)))
                parity ^= 1
        self.sec = axis(d['section_ids'], S, 'section_ids')
        sid = axis(d['spot_ids'], S, 'spot_ids')
        rank = np.argsort(np.lexsort((sid, self.sec)))
        key = (rank.astype(np.uint64) + 1) * np.uint64(0x9E3779B97F4A7C15)
        key ^= key >> np.uint64(33)
        self.order = np.argsort(key, kind='stable')
        self.rank = np.argsort(self.order)
        self.split = (self.rank % 2).astype(bool)
        self.xy = self.xy_axis(d['coordinates'], 'coordinates') if 'coordinates' in d else None
        self.svalid = mask(d['spatial_valid_mask'], (S,), 'spatial_valid_mask') if 'spatial_valid_mask' in d else np.ones(S, bool)
        if self.xy is None:
            if 'spatial_valid_mask' in d and self.svalid.any():
                raise ValueError('valid spatial coordinates have no coordinate array')
            self.svalid[:] = False
        else:
            self.svalid = self.svalid & np.isfinite(self.xy).all(axis=1)
        self.rgb = None
        if 'image_available' in d:
            available = mask(d['image_available'], (), 'image_available').item()
            rgb = d['image_rgb']
            im = mask(d['image_mask'], (S,), 'image_mask')
            self.ixy = self.xy_axis(d['image_coordinates'], 'image_coordinates')
            if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
                raise ValueError('invalid image_rgb')
            if available:
                if min(rgb.shape[:2]) == 0:
                    raise ValueError('available image is empty')
                self.rgb, self.imask = rgb, im
            elif rgb.shape[:2] != (0, 0) or im.any():
                raise ValueError('inconsistent unavailable image')
        elif any(k in d for k in ('image_rgb', 'image_mask', 'image_coordinates')):
            raise ValueError('missing image_available')
        self.depth = np.zeros(S, dtype=np.float64)
        for rr in slices(S, 2048):
            for gg in slices(G, 384):
                x = self.c[rr, gg]
                if self.c.dtype.kind == 'i' and np.any(x < 0):
                    raise ValueError('negative counts')
                self.depth[rr] += np.sum(x, where=self.m[rr, gg], axis=1, dtype=np.float64)
        self.pos = self.depth > 0
        self.scale = float(np.median(self.depth[self.pos])) if self.pos.any() else 1.0
        self.factor = np.divide(self.scale, self.depth, out=np.zeros(S), where=self.pos)
        self.exposure = self.depth / self.scale

    def xy_axis(self, a, name):
        if a.shape != (self.S, 2) or a.dtype.kind not in 'iuf':
            raise ValueError('invalid ' + name)
        return a

    def profile(self, used, positive_only):
        rows = np.flatnonzero(used & self.pos)
        mu = np.zeros(self.G, dtype=np.float64)
        if not len(rows):
            return mu
        for gg in slices(self.G, min(256, TILE // len(rows))):
            ix = self.go[gg]
            raw = self.c[np.ix_(rows, ix)]
            ok = self.m[np.ix_(rows, ix)]
            if positive_only:
                ok &= raw > 0
            x = raw * self.factor[rows, None]
            del raw
            if positive_only:
                x[~ok] = np.nan
                mu[gg] = np.nan_to_num(nm(x, axis=0), nan=0.0)
            else:
                n = ok.sum(axis=0)
                mu[gg] = np.divide(x.sum(axis=0, where=ok), n, out=np.zeros(len(ix)), where=n > 0)
        return mu

    def bin_tiles(self):
        return slices(self.B, min(128, max(1, TILE // (25 * max(1, min(self.S, 512))))))

    def pool(self, mu, rr, bb, want_raw=True, want_assay=False):
        a, b = self.cut[bb.start], self.cut[bb.stop]
        where = self.cut[bb.start:bb.stop] - a
        ix = self.go[a:b]
        v = mu[a:b]
        mm = self.m[rr, :][:, ix]
        mm &= self.pos[rr, None]
        assay = np.add.reduceat(mm, where, axis=1, dtype=np.uint8) if want_assay else None
        mm &= v[None, :] > 0
        support = np.add.reduceat(mm, where, axis=1, dtype=np.uint8)
        expected = np.add.reduceat(mm * v[None, :], where, axis=1)
        raw = None
        if want_raw:
            tile = self.c[rr, :][:, ix].copy() if isinstance(rr, slice) else self.c[np.ix_(rr, ix)]
            tile[~mm] = 0
            raw = np.add.reduceat(tile, where, axis=1, dtype=np.float64)
        return raw, expected, support, assay


def pseudocount(o, mu):
    if not np.any(mu > 0):
        return None
    # One disposable denominator grid; compact in place before the median.
    dst = np.empty((o.S, o.B), np.float32)
    for bb in o.bin_tiles():
        for rr in slices(o.S, 512):
            _, e, _, _ = o.pool(mu, rr, bb, want_raw=False)
            dst[rr, bb] = e
    flat = dst.ravel()
    n = 0
    for sl in slices(flat.size, TILE):
        part = flat[sl]
        positive = part[part > 0]
        flat[n:n + positive.size] = positive
        n += positive.size
    return float(np.median(flat[:n], overwrite_input=True)) * PSEUDO_FRAC + 1.e-6 if n else None


def vst_contrast(raw, expected, factor, p):
    return (2 / LN2) * (np.arcsinh(np.sqrt(raw * factor[:, None] + p)) - np.arcsinh(np.sqrt(expected + p)))


def pooled_state(o, mu, fallback=None, call=None):
    p = pseudocount(o, mu)
    if p is None and fallback is not None:
        p = pseudocount(o, fallback)
    if p is None:
        p = 1.e-6
    t = np.empty((o.S, o.B), np.float32)
    v = np.empty_like(t)
    support = np.empty(t.shape, dtype=np.uint8)
    for bb in o.bin_tiles():
        for rr in slices(o.S, 512):
            r, e, h, m = o.pool(mu, rr, bb, want_assay=call is not None)
            z = vst_contrast(r, e, o.factor[rr], p)
            shot = (1 / (r + 1) + 1 / (e * o.exposure[rr, None] + 1)) / LN2 ** 2
            z[h == 0] = 0
            if call is not None:
                call[rr, bb] = m > 0
                missing = (h == 0) & (m > 0)
                if fallback is not None and missing.any():
                    rf, ef, hf, _ = o.pool(fallback, rr, bb)
                    use = missing & (hf > 0)
                    f = vst_contrast(rf, ef, o.factor[rr], p)
                    z[use] = f[use]
                    shot[use] = np.maximum(0.5 ** 2, ((1 / (rf + 1) + 1 / (ef * o.exposure[rr, None] + 1)) / LN2 ** 2)[use])
            t[rr, bb], v[rr, bb], support[rr, bb] = z, shot, h
    return t, v, support


def center_and_floor(o, t, v, h, used):
    centers = np.zeros(o.B, dtype=np.float64)
    floor = np.full(o.B, np.nan, dtype=np.float64)
    rows = np.flatnonzero(used)
    for bb in slices(o.B, min(64, TILE // max(1, len(rows)))):
        if not len(rows):
            break
        z = t[rows, bb].copy()
        ok = h[rows, bb] > 0
        z[~ok] = np.nan
        med = nm(z, axis=0)
        centers[bb] = np.nan_to_num(med, nan=0.0)
        z -= med
        scatter = (MAD * nm(np.abs(z), axis=0)) ** 2
        shots = v[rows, bb].copy()
        shots[~ok] = np.nan
        floor[bb] = np.where(ok.sum(axis=0) >= 3, np.maximum(0, scatter - nm(shots, axis=0)), np.nan)
    for cs in o.chrom:
        a = floor[cs]
        good = np.isfinite(a)
        a[~good] = max(DISPLAY_FLOOR, float(np.median(a[good]))) if good.any() else DISPLAY_FLOOR
    for rr in slices(o.S, TILE // max(1, o.B)):
        use = h[rr] > 0
        np.subtract(t[rr], centers, out=t[rr], where=use)
        np.add(v[rr], floor, out=v[rr], where=use)
    return floor


def row_median_score(t, h, rows, absolute):
    out = np.full(len(rows), np.inf)
    for rr in slices(len(rows), TILE // max(1, t.shape[1])):
        r = rows[rr]
        z = t[r].copy()
        z[h[r] == 0] = np.nan
        if absolute:
            np.abs(z, out=z)
        out[rr] = np.nan_to_num(nm(z, axis=1), nan=np.inf)
    return out


def trim_reference(o, offered, t, h):
    rows = np.flatnonzero(offered)
    if len(rows) < 2:
        return offered.copy()
    shift = row_median_score(t, h, rows, False)
    estimable = np.isfinite(shift)
    broad = np.zeros(len(rows))
    for cs in o.halves:
        for rr in slices(len(rows), TILE // (cs.stop - cs.start)):
            ok = h[rows[rr], cs] > 0
            z = t[rows[rr], cs]
            denom = ok.sum(axis=1)
            mean = np.divide(np.sum(z, where=ok, axis=1), denom, out=np.zeros(len(z)), where=denom > 0)
            delta = np.zeros(len(z))
            valid = (denom > 0) & estimable[rr]
            delta[valid] = np.abs(mean[valid] - shift[rr][valid])
            broad[rr] = np.maximum(broad[rr], delta)
    outlying = np.zeros(len(rows))
    bad = np.zeros(len(rows), bool)
    for stat in (shift, broad):
        good = estimable & np.isfinite(stat)
        if not good.any():
            continue
        dev = np.abs(stat[good] - np.median(stat[good]))
        mid = np.median(dev)
        spread = MAD * np.median(np.abs(dev - mid))
        if spread > 1.e-7:
            outlying[good] += dev / spread
            bad[good] |= dev > mid + 3 * spread
    minimum = (len(rows) + 1) // 2
    if (~bad).sum() < minimum:
        take = np.lexsort((o.rank[rows], outlying, ~estimable))[:minimum]
    else:
        take = np.flatnonzero(~bad)
    result = np.zeros(o.S, bool)
    result[rows[take]] = True
    return result


def block_summary(t, v, h, cs, rows=None):
    n = len(t) if rows is None else len(rows)
    x = np.zeros(n, np.float32)
    p = np.zeros(n, np.float32)
    width = cs.stop - cs.start
    for rr in slices(n, TILE // width):
        ids = rr if rows is None else rows[rr]
        ok = h[ids, cs] > 0
        w = np.divide(1., np.maximum(v[ids, cs], 1.e-6), where=ok, out=np.zeros(ok.shape, np.float32))
        s = w.sum(axis=1)
        supported = ok.sum(axis=1) >= min(2, width)
        p[rr] = np.where(supported, s / max(1, width / 2), 0)
        x[rr] = np.divide((t[ids, cs] * w).sum(axis=1), s, out=np.zeros_like(s), where=supported & (s > 0))
    return x, p


def fold_support(blocks, t, v, h, eligible):
    full = np.zeros(len(t), np.int32)
    signal = np.zeros(len(t), bool)
    for cs in blocks:
        x, p = block_summary(t, v, h, cs)
        ok = eligible & (p > 0)
        full += ok
        signal |= ok & (np.abs(x) > 0.10 + 1.45 / np.sqrt(np.maximum(p, 1.e-6)))
    return full, signal


def fold_features(blocks, t, v, h, train_rows, eval_rows):
    best = []
    for j, cs in enumerate(blocks):
        x, p = block_summary(t, v, h, cs, rows=train_rows)
        ok = p > 0
        if ok.sum() < 4:
            continue
        a, b = np.quantile(x[ok], [0.1, 0.9])
        noise = np.median(1 / p[ok])
        excess = ((b - a) / 2.563) ** 2 - noise
        if excess > 0:
            best.append((float(excess), -j, max(0.08, 0.35 * (b - a)) ** 2))
    best.sort(reverse=True)
    keep = sorted((-j, scale) for _, j, scale in best[:32])
    chosen = np.asarray([j for j, _ in keep], dtype=np.intp)
    scales = np.asarray([scale for _, scale in keep], dtype=np.float32)
    x = np.empty((len(eval_rows), len(chosen)), np.float32)
    p = np.empty_like(x)
    for k, j in enumerate(chosen):
        x[:, k], p[:, k] = block_summary(t, v, h, blocks[j], rows=eval_rows)
    return x, p, scales, chosen


def distances(x, p, scales, centers):
    out = np.full((len(x), len(centers)), np.inf, np.float32)
    for rr in slices(len(x), 4096):
        for k, c in enumerate(centers):
            ok = (p[rr] > 0) & np.isfinite(c)[None, :]
            d = x[rr] - np.nan_to_num(c, nan=0.)
            w = np.divide(p[rr], 1 + p[rr] * scales, out=np.zeros_like(p[rr]), where=ok)
            count = ok.sum(axis=1)
            np.divide(np.sum(d * d * w, axis=1), count, out=out[rr, k], where=count >= 2)
    return out


def refit_centers(x, p, labels, centers):
    ans = centers.copy()
    for k in range(len(centers)):
        use = labels == k
        if use.any():
            w = p[use]
            sw = w.sum(axis=0)
            ans[k] = np.divide((w * x[use]).sum(axis=0), sw, out=np.full(x.shape[1], np.nan, np.float32), where=sw > 0)
    return ans


def held_fit(x, p, scales, train, test, rank, provisional):
    tx, tp = x[train], p[train]
    vx, vp = x[test], p[test]
    weight = tp.sum(axis=0)
    c = np.divide((tp * tx).sum(axis=0), weight, out=np.full((1, x.shape[1]), np.nan, np.float32), where=weight > 0)
    tr = distances(tx, tp, scales, c)
    d = distances(vx, vp, scales, c)
    visited = tested = 0
    for k in range(2, 7):
        if len(train) < 3 * k or len(test) < 2 * k:
            break
        member = np.argmin(tr, axis=1)
        loss = tr.min(axis=1)
        # Split the largest residual cluster, seeding with its deviant row.
        costs = np.bincount(member, weights=np.where(np.isfinite(loss), loss, 0), minlength=k - 1)
        parent = int(np.argmax(costs))
        pool = np.flatnonzero((member == parent) & np.isfinite(loss))
        if len(pool) < 6:
            break
        far = pool[np.lexsort((rank[train[pool]], -loss[pool]))[0]]
        trial = np.vstack((c, np.where(tp[far] > 0, tx[far], c[parent])))
        visited += 1
        last = None
        for _ in range(8):
            dt = distances(tx, tp, scales, trial)
            assign = np.where(np.isfinite(dt.min(axis=1)), dt.argmin(axis=1), -1)
            if last is not None and np.array_equal(assign, last):
                break
            trial = refit_centers(tx, tp, assign, trial)
            last = assign
        dt = distances(tx, tp, scales, trial)
        dv = distances(vx, vp, scales, trial)
        old, new = d.min(axis=1), dv.min(axis=1)
        common = np.isfinite(old) & np.isfinite(new)
        tested += int(common.sum())
        if not common.any():
            break
        vt = np.bincount(dv[common].argmin(axis=1), minlength=k)
        tt = np.bincount(dt[np.isfinite(dt.min(axis=1))].argmin(axis=1), minlength=k)
        base_loss = float(old[common].mean())
        gain = float((old[common] - new[common]).mean())
        if vt.min() < 2 or tt.min() < 3 or gain <= max(0.08 * base_loss, 0.12):
            break
        c, tr, d = trial, dt, dv
    nearest = d.argmin(axis=1)
    first = d.min(axis=1)
    if len(c) == 1 and provisional:
        # Nomination only: independent virtual/refit neutral corroboration follows.
        scored = np.isfinite(first)
        separated = scored
    else:
        if len(c) > 1:
            competitor = np.partition(d, 1, axis=1)[:, 1]
        else:
            neutral_center = np.where(np.isfinite(c), 0., np.nan)
            competitor = distances(vx, vp, scales, neutral_center)[:, 0]
        scored = np.isfinite(first) & np.isfinite(competitor)
        margin = np.subtract(competitor, first, out=np.zeros_like(first), where=scored)
        separated = scored & (margin > 0.30)
    return c, np.where(separated & (first < 5.), nearest, -1), visited, tested, scored


def fold_assign(blocks, t, v, h, eligible, split, rank, provisional):
    out = np.full(len(t), -1, np.int32)
    admitted = np.zeros(len(t), bool)
    scored = np.zeros(len(t), bool)
    rows = np.flatnonzero(eligible)
    side = split[rows]
    ranks = rank[rows]
    fits = []
    attempts = comparisons = 0
    for half in (False, True):
        x, p, scales, chosen = fold_features(blocks, t, v, h, rows[side == half], rows)
        supported = np.count_nonzero(p > 0, axis=1) >= 2
        train = np.flatnonzero(supported & (side == half))
        test = np.flatnonzero(supported & (side != half))
        if min(len(train), len(test)) >= 4:
            centers, labels, a, q, evaluated = held_fit(x, p, scales, train, test, ranks, provisional)
            val_rows = rows[test]
            admitted[val_rows] = True
            scored[val_rows] = evaluated
            fits.append((centers, labels, val_rows, chosen, scales))
            attempts += a
            comparisons += q
        del x, p
    if len(fits) == 2:
        c0, y1, rows1, id0, scale0 = fits[0]
        c1, y0, rows0, id1, scale1 = fits[1]
        _, j0, j1 = np.intersect1d(id0, id1, assume_unique=True, return_indices=True)
        # Alignment is downstream of each direction's gain; compare common block IDs only.
        comparison_scale = 0.5 * (scale0[j0] + scale1[j1])
        cmp = np.full((len(c0), len(c1)), 1.e6)
        for i, a in enumerate(c0[:, j0]):
            for j, b in enumerate(c1[:, j1]):
                good = np.isfinite(a) & np.isfinite(b)
                if good.sum() >= 2:
                    cmp[i, j] = np.mean((a[good] - b[good]) ** 2 / comparison_scale[good])
        for a, b in zip(*linear_sum_assignment(cmp)):
            if cmp[a, b] <= 2.0:
                out[rows1[y1 == a]] = a
                out[rows0[y0 == b]] = a
    return out, attempts, comparisons, admitted, scored


def replicated(o, t, v, h, base, provisional=False, pooled=False):
    (full0, signal0), (full1, signal1) = [fold_support(blocks, t, v, h, base) for blocks in o.blocks]
    enough = base & (full0 > 0) & (full1 > 0)
    if not provisional:
        enough &= signal0 | signal1
    del full0, full1, signal0, signal1
    label = np.full(o.S, -1, np.int32)
    if pooled:
        label[enough] = 0
        diagnostic('branch_coverage', 11, selected=0, eligible=int(enough.sum()))
        return label, enough, 0, 0, 0
    a, a0, t0, h0, s0 = fold_assign(o.blocks[0], t, v, h, enough, o.split, o.rank, provisional)
    b, a1, t1, h1, s1 = fold_assign(o.blocks[1], t, v, h, enough, o.split, o.rank, provisional)
    if not provisional:
        diagnostic('branch_coverage', 11, selected=int(np.count_nonzero(h0 & h1)), eligible=int(enough.sum()))
    mutual = (a >= 0) & (b >= 0)
    if mutual.any():
        tab = np.zeros((6, 6), np.int64)
        np.add.at(tab, (a[mutual], b[mutual]), 1)
        na = np.bincount(a[a >= 0], minlength=6)
        nb = np.bincount(b[b >= 0], minlength=6)
        k = 0
        for i, j in zip(*linear_sum_assignment(-tab)):
            take = (a == i) & (b == j)
            if tab[i, j] < max(4, 0.60 * max(na[i], nb[j])) or len(np.unique(o.split[take])) != 2:
                continue
            label[take] = k
            k += 1
    # No reciprocal core: abstain, rather than bypass a missing comparative margin.
    return label, enough, a0 + a1, t0 + t1, int(np.count_nonzero(s0 & s1))


def compare_component(o, t, v, h, group):
    """Out-of-band contiguous effects must replicate in both spot halves."""
    neutral = []
    altered = []
    half_rows = [np.flatnonzero(group & (o.split == k)) for k in (False, True)]
    for blocks in o.blocks:
        eligible, nonneutral, concordant = 0, 0, 0
        for cs in blocks:
            signals = []
            for rr in half_rows:
                x, p = block_summary(t, v, h, cs, rr)
                good = p > 0
                if good.sum() < 2:
                    break
                x, p = x[good], p[good]
                value = np.sum(x * p) / np.sum(p)
                band = 0.12 + 2.5 * np.sqrt(1 / p.sum() + (MAD * np.median(np.abs(x - np.median(x)))) ** 2 / len(x))
                signals.append(np.sign(value) if abs(value) > band else 0.)
            if len(signals) == 2:
                eligible += 1
                nonneutral += int(any(signals))
                concordant += int(signals[0] == signals[1] != 0)
        neutral.append(eligible >= 2 and nonneutral == 0)
        altered.append(eligible >= 2 and concordant >= 1)
    return all(neutral), all(altered)


def single_core(o, t, v, h, eligible):
    label = np.full(o.S, -1, np.int32)
    if eligible.sum() >= 4 and compare_component(o, t, v, h, eligible)[1]:
        label[eligible] = 0
    return label


def calibration(o):
    fb = o.profile(o.pos, True)
    offered = o.ref & o.pos
    if offered.any():
        mu = o.profile(offered, False)
        if offered.sum() == 1:
            return mu, fb, offered
        t, v, h = pooled_state(o, mu)
        used = trim_reference(o, offered, t, h)
        del t, v, h
        return o.profile(used, False), fb, used
    used = np.zeros(o.S, bool)
    t, v, h = pooled_state(o, fb)
    rows = np.flatnonzero(o.pos)
    dev = row_median_score(t, h, rows, True)
    order = np.lexsort((o.rank[rows], dev))
    pilot_rows = used.copy()
    pilot_rows[rows[order[:(3 * len(rows) + 3) // 4]]] = True
    del t, v, h
    pilot = o.profile(pilot_rows, True)
    if o.ref.any() or len(rows) < 8:
        return pilot, fb, used
    t, v, h = pooled_state(o, pilot)
    v += np.float32(DISPLAY_FLOOR)
    labels, _, _, _, _ = replicated(o, t, v, h, o.pos, provisional=True)
    groups = [labels == k for k in np.unique(labels[labels >= 0])]
    verdict = [compare_component(o, t, v, h, group) for group in groups]
    del t, v, h
    neutral = [i for i, (n, _) in enumerate(verdict) if n]
    if len(neutral) == 1 and any(a for _, a in verdict):
        idx = neutral[0]
        proposed = groups[idx]
        refit = o.profile(proposed, False)
        t, v, h = pooled_state(o, refit)
        v += np.float32(DISPLAY_FLOOR)
        # Corroborate on uncentered contrasts; a fitted center cannot certify itself.
        good = compare_component(o, t, v, h, proposed)[0]
        alt = any(verdict[i][1] and compare_component(o, t, v, h, g)[1] for i, g in enumerate(groups) if i != idx)
        if good and alt:
            return refit, fb, proposed
    return pilot, fb, used


def log_ratio(u, v):
    return (np.log1p(u) - np.log1p(v)) / LN2


def history_moments(o, mu, used, labels, k):
    u = np.zeros((k, 2, o.B))
    q = np.zeros_like(u)
    r0 = np.zeros(o.B)
    q0 = np.zeros(o.B)
    floor = np.full(o.B, HISTORY_FLOOR)
    # Repartition each clone deterministically into balanced member halves.
    half = np.zeros(o.S, np.intp)
    for a in range(k):
        rows = o.order[labels[o.order] == a]
        half[rows] = np.arange(len(rows)) % 2
    normal_rows = np.flatnonzero(used)
    member_rows = np.flatnonzero(labels >= 0)
    for bb in o.bin_tiles():
        for ss in slices(len(normal_rows), 512):
            rr = normal_rows[ss]
            r, e, _, _ = o.pool(mu, rr, bb)
            r0[bb] += r.sum(axis=0)
            q0[bb] += (e * o.exposure[rr, None]).sum(axis=0)
        for ss in slices(len(member_rows), 512):
            rr = member_rows[ss]
            r, e, _, _ = o.pool(mu, rr, bb)
            np.add.at(u[:, :, bb], (labels[rr], half[rr]), r)
            np.add.at(q[:, :, bb], (labels[rr], half[rr]), e * o.exposure[rr, None])
    supported = q0 > 0
    g = np.divide(r0 + 1, q0 + 1, where=supported, out=np.zeros(o.B))
    q *= g
    # Bound residual median/MAD storage even when many normals are used.
    if len(normal_rows) >= 3:
        for bb in slices(o.B, min(64, max(1, TILE // len(normal_rows)))):
            z = np.full((len(normal_rows), bb.stop - bb.start), np.nan)
            for ss in slices(len(normal_rows), 512):
                rr = normal_rows[ss]
                r, e, _, _ = o.pool(mu, rr, bb)
                vv = e * o.exposure[rr, None] * g[bb]
                zz = log_ratio(r, vv)
                zz[vv <= 0] = np.nan
                z[ss] = zz
            med = nm(z, axis=0)
            n = np.isfinite(z).sum(axis=0)
            scatter = (MAD * nm(np.abs(z - med), axis=0)) ** 2
            floor[bb] = np.where(n >= 3, np.maximum(HISTORY_FLOOR, scatter), HISTORY_FLOOR)
    u[:, :, ~supported] = 0
    return u, q, floor


def support_segments(o, u, v, floor):
    """Inputs are restricted to one singleton or two partners, by half and bin."""
    V, U = v.sum(axis=1), u.sum(axis=1)
    use = (V > 0) & np.isfinite(V)
    evidence = np.where(use, log_ratio(U, V) ** 2 / ((1 / (U + 1) + 1 / (V + 1)) / LN2 ** 2 + floor), 0)
    full = evidence.sum(axis=1)
    y = log_ratio(u, v)
    se = np.sqrt((1 / (u + 1) + 1 / (v + 1)) / LN2 ** 2 + floor)
    confident = (np.abs(y) >= 1.35 * se) & (v > 0)
    sign = np.sign(y).astype(np.int8)
    conflict = (confident[:, 0] & confident[:, 1] & (sign[:, 0] != sign[:, 1])).any(axis=0)
    shared = np.all((v > 0) & np.isfinite(v), axis=(0, 1)) & ~conflict
    z = log_ratio(U, V)
    profile = np.where(confident[:, 0] & confident[:, 1] & (sign[:, 0] == sign[:, 1]), sign[:, 0], 0)
    segments = []
    for cs in o.chrom:
        j = cs.start
        while j < cs.stop:
            if not shared[j]:
                j += 1
                continue
            start = j
            j += 1
            while j < cs.stop and shared[j] and j - start < 12 and np.all(profile[:, j] == profile[:, start]) and np.max(np.abs(z[:, j] - z[:, start])) <= 0.40:
                j += 1
            seg = slice(start, j)
            us = u[:, :, seg].sum(axis=2)
            vs = v[:, :, seg].sum(axis=2)
            dispersion = float(floor[seg].max())
            yy = log_ratio(us, vs)
            sigma = np.sqrt((1 / (us + 1) + 1 / (vs + 1)) / LN2 ** 2 + dispersion)
            if np.any((np.abs(yy) > 1.35 * sigma).all(axis=1) & (yy[:, 0] * yy[:, 1] < 0)):
                continue
            is_neutral = bool(np.all(np.abs(yy) <= 1.35 * sigma) and np.min(vs) >= 12)
            segments.append((seg, float(evidence[:, seg].sum()), is_neutral, us, vs, dispersion))
    selected = set(sorted((i for i, s in enumerate(segments) if s[2]), key=lambda i: (-float(segments[i][4].min()), i))[:8])
    for i in sorted(range(len(segments)), key=lambda i: (-segments[i][1], i)):
        if len(selected) == 48:
            break
        selected.add(i)
    actual = [segments[i] for i in sorted(selected)]
    retained = np.zeros(len(u))
    for seg, *_ in actual:
        retained += evidence[:, seg].sum(axis=1)
    omitted = np.divide(np.maximum(full - retained, 0), full, out=np.full(len(full), np.nan), where=full > 0)
    return actual, omitted


STATES = np.arange(9)
OFFSETS = np.linspace(-0.75, 1.25, 9)


def emission(u, v, floor):
    # Fixed observed precision; forward mean must see raw expected exposure.
    r = (STATES[None, :] + 0.5) / 2.5 * np.exp2(-OFFSETS[:, None])
    m = log_ratio(v[:, None, None] * r[None, :, :], v[:, None, None])
    y = log_ratio(u, v)
    var = (1 / (u + 1) + 1 / (v + 1)) / LN2 ** 2 + floor
    return -0.5 * (y[:, None, None] - m) ** 2 / var[:, None, None]


def kernel(doubled, cost):
    # Desired targets above eight remain above eight in the distance, not clipped.
    a = -cost * np.abs(STATES[None, :] - (1 + doubled) * STATES[:, None])
    return a - logsumexp(a, axis=1, keepdims=True)


def history_messages(e, cost):
    none, double = kernel(False, cost), kernel(True, cost)
    if len(e) == 1:
        return np.array([logsumexp(e[0] + edge[2], axis=-1).sum(axis=0) for edge in (none, double)])
    leaf = [[logsumexp(x[:, :, None, :] + edge[None, None, :, :], axis=-1) for edge in (none, double)] for x in e]
    grid = []
    for ancestral, left, right in ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)):
        trunk = (none, double)[ancestral][2]
        acc = np.zeros((len(OFFSETS), len(OFFSETS)))
        for j in range(len(e[0])):
            val = leaf[0][left][j, :, None, :] + leaf[1][right][j, None, :, :] + trunk
            acc += logsumexp(val, axis=-1)
        grid.append(acc)
    return np.stack(grid)


def posterior(grid):
    axes = tuple(range(1, grid.ndim))
    z = logsumexp(grid, axis=axes)
    prob = np.exp(z - logsumexp(z))
    partners = ((1,),) if grid.ndim == 2 else ((1, 2), (1, 3))
    marginal = np.exp(logsumexp(grid, axis=0) - logsumexp(grid))
    conditional = np.exp(grid - logsumexp(grid, axis=0, keepdims=True))
    val = np.array([prob[list(idx)].sum() for idx in partners])
    spread = np.array([np.sqrt(np.sum(marginal * (conditional[list(ix)].sum(axis=0) - p) ** 2)) for ix, p in zip(partners, val)])
    return val, spread


def history_fit(segments):
    u = np.stack([s[3] for s in segments], axis=-1)
    v = np.stack([s[4] for s in segments], axis=-1)
    f = np.array([s[5] for s in segments])
    e = [emission(a, b, f) for a, b in zip(u.sum(axis=1), v.sum(axis=1))]
    p, dispersion = posterior(history_messages(e, 0.9))
    weak, _ = posterior(history_messages(e, 0.45))
    halves = []
    for h in range(2):
        eh = [emission(a, b, f) for a, b in zip(u[:, h], v[:, h])]
        halves.append(posterior(history_messages(eh, 0.9))[0])
    instability = np.maximum(np.abs(halves[0] - halves[1]), np.maximum(np.abs(halves[0] - p), np.abs(halves[1] - p)))
    # Shrink when the path penalty, nuisance offsets, or member halves drive the answer.
    penalty = np.clip(1 - 2 * np.maximum.reduce([instability, np.abs(p - weak), dispersion]), 0, 1)
    return 0.5 + (p - 0.5) * penalty


def history(o, mu, used, labels, ids):
    scores = np.full(len(ids), np.nan, dtype=np.float32)
    counts = [[], []]
    omitted_all = [[], []]
    attempts = [0, 0]
    private = set()
    k = len(ids)
    if k and used.any():
        u, v, floor = history_moments(o, mu, used, labels, k)
        partners = [[] for _ in ids]
        for a, b in combinations(range(k), 2):
            ix = [a, b]
            seg, lost = support_segments(o, u[ix], v[ix], floor)
            attempts[1] += 1
            omitted_all[1].extend(lost[np.isfinite(lost)].tolist())
            if np.any(lost > PRIVATE_LIMIT):
                private.update(i for i, f in zip(ix, lost) if f > PRIVATE_LIMIT)
                continue
            if len(seg) < 2 or any(not np.isfinite(f) for f in lost):
                continue
            p = history_fit(seg)
            counts[1].append((len(seg), sum(z[0].stop - z[0].start for z in seg)))
            for i, val in zip(ix, p):
                partners[i].append(float(val))
        for i in range(k):
            values = partners[i]
            if values and i not in private:
                mean = float(np.mean(values))
                scores[i] = 0.5 + (mean - 0.5) * max(0., 1 - 2 * (max(values) - min(values)))
                continue
            seg, lost = support_segments(o, u[i:i + 1], v[i:i + 1], floor)
            attempts[0] += 1
            omitted_all[0].extend(lost[np.isfinite(lost)].tolist())
            if len(seg) >= 2 and np.isfinite(lost[0]) and lost[0] <= PRIVATE_LIMIT:
                scores[i] = history_fit(seg)[0]
                counts[0].append((len(seg), sum(z[0].stop - z[0].start for z in seg)))
    for j, eligible in enumerate((k, k * (k - 1) // 2)):
        diagnostic('intervention', 5 + j, selected=int(len(counts[j])), eligible=int(eligible), changed=0)
        m = omitted_all[j]
        fields = dict(selected=int(attempts[j]), eligible=int(eligible), changed=0, threshold=PRIVATE_LIMIT)
        if m:
            fields.update(statistic_min=float(min(m)), statistic_median=float(np.median(m)), statistic_max=float(max(m)))
        diagnostic('intervention', 7 + j, **fields)
        diagnostic('branch_applied', 5 + j, selected=int(len(counts[j])), entries=int(sum(a for a, _ in counts[j])))
        diagnostic('branch_applied', 7 + j, selected=int(len(counts[j])), entries=int(sum(b for _, b in counts[j])))
    return scores


def display(o, t, v, h, floor, has_norm):
    tau = 0.24
    retained_sum = n_blend = n_pull = n = 0
    delta_sum = delta_shrink = 0.
    for rr in slices(o.S, TILE // max(1, o.B)):
        own = t[rr]
        var = v[rr]
        good = h[rr] > 0
        precision = np.divide(1., np.maximum(var, 1.e-6), out=np.zeros_like(var), where=good)
        num = precision * own
        local_num = np.zeros_like(num)
        local_den = np.zeros_like(num)
        for cs in o.chrom:
            a, b = cs.start, cs.stop
            local_num[:, a + 1:b] += num[:, a:b - 1]
            local_num[:, a:b - 1] += num[:, a + 1:b]
            local_den[:, a + 1:b] += precision[:, a:b - 1]
            local_den[:, a:b - 1] += precision[:, a + 1:b]
        for cs in o.halves:
            pn = precision[:, cs].sum(axis=1)
            nn = num[:, cs].sum(axis=1)
            a, b = cs.start, cs.stop
            mid = (a + b) // 2
            if mid == a:
                continue
            # Require directionally concordant disjoint subranges of the half.
            wl = precision[:, a:mid].sum(axis=1)
            wr = precision[:, mid:b].sum(axis=1)
            zl = num[:, a:mid].sum(axis=1)
            zr = num[:, mid:b].sum(axis=1)
            bar = np.divide(nn, pn, out=np.zeros_like(nn), where=pn > 0)
            use = (zl * zr > 0) & (np.abs(zl) > np.sqrt(wl)) & (np.abs(zr) > np.sqrt(wr)) & (np.abs(bar) > 0.06 + 1.5 / np.sqrt(np.maximum(pn, 1.e-6)))
            w = np.where(use, 0.5 * pn / (b - a), 0.)[:, None]
            local_num[:, cs] += w * bar[:, None]
            local_den[:, cs] += w
        blend = good & (local_den > 0)
        target = np.divide(local_num, local_den, where=blend, out=np.zeros_like(num))
        weight = tau ** 2 / (tau ** 2 + var)
        adjustment = np.where(blend, (1 - weight) * (target - own), 0)
        before = own.copy()
        own += adjustment
        n_blend += int(np.count_nonzero(own != before))
        delta_sum += float(np.abs(own - before).sum(dtype=np.float64))
        retained_sum += float(weight[blend].sum(dtype=np.float64))
        n += int(blend.sum())
        # Near-zero shrinkage uses the normal-null variance including shot proxy.
        band = np.minimum(0.20, 0.55 * np.sqrt(np.maximum(var, floor[None, :])))
        reduced = np.sign(own) * np.maximum(np.abs(own) - band, 0)
        n_pull += int(np.count_nonzero(reduced != own))
        delta_shrink += float(np.abs(reduced - own).sum(dtype=np.float64))
        own[:] = reduced
    eligible = int(np.count_nonzero(h))
    diagnostic('smoothing', 2, entries=n, mean_own_weight=retained_sum / n if n else 0., tau=tau)
    diagnostic('intervention', 2, selected=n, changed=n_blend, eligible=eligible, mean_absolute_change=delta_sum / n if n else 0.)
    return n_pull, delta_shrink


def morphology(o, shuffle):
    f = np.zeros((o.S, 8), np.float32)
    good = np.zeros(o.S, bool)
    if o.rgb is None:
        return f, good
    height, width = o.rgb.shape[:2]
    for i in np.flatnonzero(o.imask & np.isfinite(o.ixy).all(axis=1)):
        xx, yy = o.ixy[i]
        if not (11 <= xx < width - 11.5 and 11 <= yy < height - 11.5):
            continue
        x, y = int(np.rint(xx)), int(np.rint(yy))
        od = -np.log((1. + o.rgb[y - 11:y + 12, x - 11:x + 12].astype(np.float32)) / 256.)
        density = od.mean(axis=2)
        tissue = (density > 0.11) & (density < 3.8)
        core = np.zeros_like(tissue)
        core[6:-6, 6:-6] = True
        a, b = tissue & core, tissue & ~core
        if a.sum() < 25 or b.sum() < 50:
            continue
        nuclear = od[:, :, 0] * 0.63 + od[:, :, 1] * 0.70 + od[:, :, 2] * 0.29 - density * 1.20
        dy, dx = np.gradient(nuclear)
        grad = np.hypot(dy, dx)
        f[i] = [density[a].mean(), density[b].mean(), density[a].mean() - density[b].mean(), nuclear[a].std(), nuclear[b].std(), grad[a].mean(), grad[b].mean(), tissue.mean()]
        good[i] = True
    for section in np.unique(o.sec[good]):
        ix = o.order[good[o.order] & (o.sec[o.order] == section)]
        if len(ix) < 3:
            good[ix] = False
            continue
        x = f[ix]
        med = np.median(x, axis=0)
        f[ix] = np.clip((x - med) / np.maximum(0.025, MAD * np.median(np.abs(x - med), axis=0)), -4, 4)
        if shuffle:
            f[ix] = f[np.roll(ix, max(1, len(ix) // 3))]
    return f, good


def spatial(o, t, call, shuffle=False):
    f, okf = morphology(o, shuffle)
    ids = np.zeros((o.S, 6), dtype=np.intp)
    base = np.zeros((o.S, 6), dtype=np.float32)
    morph = np.ones_like(base)
    probe = np.unique(np.linspace(0, max(0, o.B - 1), min(24, o.B), dtype=int))
    valid = o.svalid & o.pos
    for sec in np.unique(o.sec[valid]):
        rr = o.order[valid[o.order] & (o.sec[o.order] == sec)]
        if len(rr) <= 1:
            continue
        xy = o.xy[rr]
        tree = cKDTree(xy)
        raw_d, raw_j = tree.query(xy, k=min(len(rr), 8))
        spacing_d = raw_d[:, :7]
        nearest = np.min(np.where(spacing_d > 0, spacing_d, np.inf), axis=1)
        nearest = nearest[np.isfinite(nearest)]
        spacing = float(np.median(nearest)) if len(nearest) else 0.
        row_id = np.arange(len(rr))
        nonself_d = np.where(raw_j == row_id[:, None], np.inf, raw_d)
        order = np.lexsort((raw_j, nonself_d), axis=1)
        cap = min(6, len(rr) - 1)
        d = np.take_along_axis(nonself_d, order[:, :cap], axis=1)
        j = np.take_along_axis(raw_j, order[:, :cap], axis=1)
        if len(rr) > 7:
            next_d = np.take_along_axis(nonself_d, order[:, 6:7], axis=1)[:, 0]
            ties = np.flatnonzero((d[:, -1] == next_d) & (next_d <= 2.5 * spacing))
            cache = {}
            for i in ties:
                key = tuple(xy[i])
                if key not in cache:
                    radius = np.nextafter(next_d[i], np.inf)
                    ids = np.asarray(tree.query_ball_point(xy[i], radius), dtype=np.intp)
                    delta = xy[ids] - xy[i]
                    dist = np.sqrt(np.sum(delta * delta, axis=1))
                    first = np.lexsort((ids, dist))[:7]
                    cache[key] = (ids[first], dist[first])
                ids, dist = cache[key]
                keep = np.flatnonzero(ids != i)[:6]
                if len(keep) == 6:
                    j[i], d[i] = ids[keep], dist[keep]
        # Preserve the six output slots used by the weighting loop below.
        d = np.column_stack((np.zeros(len(rr)), d))
        j = np.column_stack((row_id, j))
        for k in range(1, j.shape[1]):
            other = rr[j[:, k]]
            use = (other != rr) & (d[:, k] <= 2.5 * spacing)
            ids[rr, k - 1] = other
            for rs in slices(len(rr), 8192):
                src, dst = rr[rs], other[rs]
                avail = call[np.ix_(src, probe)] & call[np.ix_(dst, probe)]
                diff = t[np.ix_(src, probe)] - t[np.ix_(dst, probe)]
                n = avail.sum(axis=1)
                err = np.divide((diff ** 2 * avail).sum(axis=1), n, out=np.zeros(len(src)), where=n > 0)
                base[src, k - 1] = use[rs] * np.exp(-0.5 * (d[rs, k] / max(spacing, 1.e-9)) ** 2 - err / 0.18)
                diff_f = ((f[src] - f[dst]) ** 2).mean(axis=1)
                morph[src, k - 1] = np.where(okf[src] & okf[dst], 0.25 + 0.75 * np.exp(-0.5 * diff_f), 1.)
    active = base.any(axis=1)
    eligible = changed = image_selected = image_changed = selected = 0
    amount = image_amount = 0.
    for bb in slices(o.B, min(64, TILE // max(1, o.S))):
        a = t[:, bb]
        own = call[:, bb]
        eligible += int(own.sum())
        if not active.any():
            continue
        den = np.zeros_like(a)
        num = np.zeros_like(a)
        den0 = np.zeros_like(a)
        num0 = np.zeros_like(a)
        edited = np.zeros(a.shape, bool)
        for k in range(6):
            ix = ids[:, k]
            w0 = base[:, k, None] * call[ix, bb]
            w = w0 * morph[:, k, None]
            xx = a[ix]
            num += w * xx
            den += w
            num0 += w0 * xx
            den0 += w0
            edited |= (w0 > 0) & (morph[:, k, None] != 1)
        use = own & (den > 0)
        value = np.divide(num, den, out=a.copy(), where=use)
        rna = np.divide(num0, den0, out=a.copy(), where=use)
        b = np.where(use, 0.85 * a + 0.15 * value, a)
        base_b = np.where(use, 0.85 * a + 0.15 * rna, a)
        selected += int(use.sum())
        changed += int(np.count_nonzero(b != a))
        amount += float(np.abs(b - a).sum(dtype=np.float64))
        diff = np.abs(b - base_b)
        iu = use & edited
        image_selected += int(iu.sum())
        image_changed += int(np.count_nonzero(iu & (diff > 1.e-7)))
        image_amount += float(diff[iu].sum(dtype=np.float64))
        a[:] = b
    diagnostic('intervention', 3, selected=selected, eligible=eligible, changed=changed, mean_absolute_change=amount / selected if selected else 0.)
    diagnostic('intervention', 4, selected=image_selected, eligible=eligible, changed=image_changed, mean_absolute_change=image_amount / image_selected if image_selected else 0.)
    diagnostic('branch_coverage', 4, selected=int(okf.sum()), eligible=int(o.imask.sum()) if o.rgb is not None else 0)


def estimate_relative_cna(o, pooled=False, shuffle_image=False):
    call = np.zeros((o.S, o.B), bool)
    if o.pos.any():
        mu, fb, used = calibration(o)
        t, v, h = pooled_state(o, mu, fallback=fb, call=call)
        floor = center_and_floor(o, t, v, h, used)
        labels, eligible, fits, compared, scored = replicated(o, t, v, h, o.pos & ~used, pooled=pooled)
        ids = np.unique(labels[labels >= 0]).astype(np.int32, copy=False)
        scores = history(o, mu, used, labels, ids)
        n_pull, shrink = display(o, t, v, h, floor, bool(used.any()))
        del v, h
    else:
        mu = np.zeros(o.G)
        used = np.zeros(o.S, bool)
        t = np.zeros(call.shape, np.float32)
        labels = np.full(o.S, -1, np.int32)
        ids = np.empty(0, np.int32)
        eligible = np.zeros(o.S, bool)
        fits = compared = scored = n_pull = 0
        shrink = 0.
        scores = history(o, mu, used, labels, ids)
        diagnostic('smoothing', 2, entries=0, mean_own_weight=0., tau=0.24)
        diagnostic('intervention', 2, selected=0, changed=0, eligible=0, mean_absolute_change=0.)
    diagnostic('baseline', 0, reference_count=int(used.sum()), genes=int(o.G), median=float(np.median(mu)) if mu.size else 0., zero_genes=int(np.count_nonzero(mu == 0)))
    diagnostic('intervention', 0, eligible=int(o.pos.sum()), selected=int(used.sum()), changed=int(used.sum()))
    diagnostic('branch_coverage', 1, selected=int(scored), eligible=int(eligible.sum()))
    diagnostic('branch_applied', 1, selected=int(fits), entries=int(compared))
    diagnostic('intervention', 1, selected=int(np.count_nonzero(labels >= 0)), eligible=int(eligible.sum()), changed=int(np.count_nonzero(labels >= 0)))
    diagnostic('shrinkage', 10, entries=int(call.sum()), entries_pulled=n_pull)
    diagnostic('intervention', 10, eligible=int(call.sum()), selected=n_pull, changed=n_pull, mean_absolute_change=shrink / n_pull if n_pull else 0.)
    spatial(o, t, call, shuffle_image)
    if not np.array_equal(o.bo, np.arange(o.B)):
        t = np.ascontiguousarray(t[:, o.restore].T).T
        call = np.ascontiguousarray(call[:, o.restore].T).T
    return dict(relative_cna=t, callable_mask=call, normal_reference_mask=used,
                clone_labels=labels, wgd_clone_ids=ids, wgd_score=scores)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--pooled', action='store_true', help='same-calibration single-group ablation')
    parser.add_argument('--shuffle-image', action='store_true', help='permute descriptors within section for development control')
    a = parser.parse_args(argv)
    try:
        with np.load(a.input, allow_pickle=False) as d:
            o = Observations(d)
        out = estimate_relative_cna(o, a.pooled, a.shuffle_image)
        del o
        with open(a.output, 'wb') as stream:
            np.savez_compressed(stream, **out)
    except (ValueError, TypeError, KeyError, OSError, OverflowError) as ex:
        print('input/output rejected: ' + str(ex), file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
