"""Reference-locked RNA CNA, morphology-selected donors, and clone history."""
import argparse
import json
import math
import os
from dataclasses import dataclass

for _name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[_name] = '2'

import numpy as np
from scipy.special import expit, logsumexp


TILE = 262144


def diagnostic(stage, mechanism_id, **fields):
    print('[bioalgo-diagnostic] ' + json.dumps(dict(stage=stage, mechanism_id=mechanism_id, **fields), allow_nan=False), flush=True)


def intervention(mechanism, eligible, selected, changed, **fields):
    diagnostic('intervention', mechanism, eligible=int(eligible), selected=int(selected), changed=int(changed), **fields)


def gene_tiles(rows, width):
    stride = max(1, min(256, TILE // width))
    for start in range(0, rows.size, stride):
        yield rows[start:start + stride]


def depth_and_size(counts, mask, order):
    rows = np.arange(counts.shape[0])
    depth = np.zeros(rows.size, np.float64)
    assayed = np.zeros(rows.size, np.int64)
    for start in range(0, order.size, 1024):
        genes = order[start:start + 1024]
        for rr in gene_tiles(rows, genes.size):
            ix = np.ix_(rr, genes)
            obs = mask[ix]
            depth[rr] += np.sum(counts[ix], where=obs, axis=1, dtype=np.float64)
            assayed[rr] += np.sum(obs, axis=1, dtype=np.int64)
    return depth, np.divide(depth, assayed, out=np.zeros_like(depth), where=assayed > 0)


def rate(counts, mask, rows, depth_mean, fallback):
    g = counts.shape[1]
    p = np.empty(g, dtype=np.float64)
    support = np.zeros(g, dtype=np.int64)
    for start in range(0, g, 1024):
        end = min(g, start + 1024)
        sl = slice(start, end)
        n = support[sl]
        summary = np.zeros(end - start, dtype=np.float64)
        for rr in gene_tiles(rows, end - start):
            obs = mask[rr, sl]
            t = np.zeros(obs.shape, dtype=np.float64)
            np.divide(counts[rr, sl], depth_mean[rr, None], out=t, where=obs)
            np.minimum(t, 1000., out=t)
            summary += t.sum(axis=0, dtype=np.float64)
            n += obs.sum(axis=0, dtype=np.int64)
        cutoff = 4. * ((0.1 + summary) / (n + 0.1)) + 1.
        summary.fill(0.)
        for rr in gene_tiles(rows, end - start):
            obs = mask[rr, sl]
            t = np.zeros(obs.shape, dtype=np.float64)
            np.divide(counts[rr, sl], depth_mean[rr, None], out=t, where=obs)
            np.minimum(t, cutoff, out=t)
            summary += t.sum(axis=0, dtype=np.float64)
        back = 1. if fallback is None else fallback[sl]
        p[sl] = np.where(n > 0, (0.1 + summary) / (n + 0.1), back)
    return p, support


def make_panels(order, sizes):
    edges = np.r_[0, np.cumsum(sizes, dtype=np.int64)]
    b = 0
    while b < sizes.size:
        left = int(edges[b])
        stop = int(np.searchsorted(edges, left + 1024, side='right') - 1)
        yield slice(b, stop), order[left:edges[stop]], edges[b:stop] - left
        b = stop


def contrasts(counts, mask, rows, depth, panels, sizes, p):
    shape = (counts.shape[0], sizes.size)
    x = np.full(shape, np.nan, dtype=np.float32)
    w = np.zeros(shape, dtype=np.float32)
    c = np.zeros(shape, dtype=bool)
    center_ok = np.zeros(shape, dtype=bool)
    total = np.zeros(shape[0], dtype=np.float64)
    for _, genes, _ in panels:
        pg = p[genes]
        for rr in gene_tiles(rows, genes.size):
            obs = mask[np.ix_(rr, genes)]
            total[rr] += np.sum(np.where(obs, pg, 0.), axis=1, dtype=np.float64)
    for sl, genes, first in panels:
        pg = p[genes]
        for rr in gene_tiles(rows, genes.size):
            ix = np.ix_(rr, genes)
            obs = mask[ix]
            n = np.add.reduceat(obs, first, axis=1, dtype=np.int32)
            y = np.add.reduceat(np.where(obs, counts[ix], 0), first, axis=1, dtype=np.float64)
            e = np.add.reduceat(np.where(obs, pg, 0.), first, axis=1, dtype=np.float64)
            e *= (depth[rr] / total[rr])[:, None]
            called = n > 0
            c[rr, sl] = called
            center_ok[rr, sl] = e >= 3.
            w[rr, sl] = (n / sizes[sl]) * (e / (e + 4.))
            z = np.clip(np.log2((y + 0.5) / (e + 0.5)), -2., 2.)
            x[rr, sl] = np.where(called, z, np.nan)
    for i in rows:
        ok = center_ok[i] & (w[i] > 0.)
        if ok.any():
            z = x[i, ok]
            idx = np.argsort(z, kind='stable')
            acc = np.cumsum(w[i, ok][idx], dtype=np.float64)
            mid = z[idx[np.searchsorted(acc, 0.5 * acc[-1], side='left')]]
            np.subtract(x[i], mid, out=x[i])
            np.clip(x[i], -2., 2., out=x[i])
    return x, w, c


def genomic(x, w, c, same, rows):
    u = np.full(x.shape, np.nan, dtype=np.float32)
    b = x.shape[1]
    for i in rows:
        v = x[i].astype(np.float64)
        own = w[i].astype(np.float64)
        ci = c[i]
        numer = np.where(ci, own * v, 0.)
        denom = own.copy()
        for d in (1, 2):
            if b <= d:
                continue
            connected = ci[:-d] & ci[d:] & same[:b-d]
            if d == 2:
                connected &= ci[1:-1] & same[1:]
            lo = np.flatnonzero(connected)
            hi = lo + d
            factor = np.where(np.abs(v[lo] - v[hi]) <= 0.50, 1., 0.25) / (1 + d)
            right = factor * own[hi]
            left = factor * own[lo]
            numer[lo] += right * v[hi]
            denom[lo] += right
            numer[hi] += left * v[lo]
            denom[hi] += left
        u[i, ci] = numer[ci] / denom[ci]
    return u


def row_summary(u, c, same, rows):
    n = c.sum(axis=1, dtype=np.int64)
    burden = np.full(n.size, np.nan)
    altered = np.full(n.size, np.nan)
    coherent = np.zeros(n.size, dtype=bool)
    for i in rows:
        a = u[i]
        v = np.abs(a[c[i]])
        if v.size:
            burden[i] = np.mean(np.minimum(v, 1.), dtype=np.float64)
            altered[i] = np.count_nonzero(v >= 0.25) / v.size
            up = a >= 0.20
            dn = a <= -0.20
            coherent[i] = np.any(same & ((up[:-1] & up[1:]) | (dn[:-1] & dn[1:])))
    return n, burden, altered, coherent


def lock_reference(supplied, depth, n, burden, altered, coherent, b, screen=True):
    if supplied.any():
        ref = supplied & (depth > 0.)
        eligible = int(ref.sum()) if ref.sum() >= 4 and screen else 0
        removed = 0
        if eligible:
            med = np.median(burden[ref])
            mad = np.median(np.abs(burden[ref] - med))
            reject = ref & coherent & (burden > med + max(0.10, 3. * 1.4826 * mad))
            removed = int(reject.sum())
            ref[reject] = False
        intervention(0, eligible, removed, removed)
        intervention(1, 0, 0, 0)
        return ref
    adequate = (depth > 0.) & (n >= (3 * b + 4) // 5)
    ref = adequate & (altered <= 0.15) & (burden <= 0.15) & ~coherent
    if ref.sum() < 3 or np.count_nonzero(adequate & ~ref & coherent & (burden >= np.median(burden[ref]) + 0.10)) < 3:
        ref[:] = False
    intervention(0, 0, 0, 0)
    intervention(1, adequate.sum(), ref.sum(), ref.sum())
    return ref


@dataclass
class Calibration:
    ref: np.ndarray
    p: np.ndarray
    bias: np.ndarray
    w: np.ndarray
    c: np.ndarray
    anchored: np.ndarray


def fit_calibration(counts, mask, rows, depth, depth_mean, order, sizes, same, supplied, screen=True):
    panels = list(make_panels(order, sizes))
    virtual, _ = rate(counts, mask, rows, depth_mean, None)
    x, w, c = contrasts(counts, mask, rows, depth, panels, sizes, virtual)
    scout = genomic(x, w, c, same, rows)
    ref = lock_reference(supplied, depth, *row_summary(scout, c, same, rows), sizes.size, screen=screen)
    del scout, x, w, c
    rr = np.flatnonzero(ref)
    if rr.size:
        p, support = rate(counts, mask, rr, depth_mean, virtual)
    else:
        p, support = virtual, np.zeros(order.size, dtype=np.int64)
    x, w, c = contrasts(counts, mask, rows, depth, panels, sizes, p)
    bias = np.zeros(sizes.size, dtype=np.float64)
    anchored = np.zeros(sizes.size, dtype=bool)
    # Rate mass is over all host genes, not just positive counts or called bins.
    for sl, genes, first in panels:
        pg = p[genes]
        backed = np.add.reduceat(np.where(support[genes] >= 2, pg, 0.), first)
        total = np.add.reduceat(pg, first)
        anchored[sl] = backed >= 0.80 * total
    for b in range(sizes.size):
        rb = rr[c[rr, b]]
        anchored[b] &= rb.size >= 3
        if rb.size:
            bias[b] = float(np.median(x[rb, b].astype(np.float64))) * rb.size / (rb.size + 3.)
    for i in rows:
        x[i] = np.clip(x[i].astype(np.float64) - bias, -2., 2.)
    u = genomic(x, w, c, same, rows)
    return u, Calibration(ref, p, bias, w, c, anchored)


def sketch(u, c, ref):
    nr = np.flatnonzero(~ref)
    features = []
    for b in range(u.shape[1]):
        rr = nr[c[nr, b]]
        if rr.size >= 3:
            lo, hi = np.quantile(u[rr, b], [0.25, 0.75], method='linear')
            features.append((float(lo - hi), b))
    columns = [b for _, b in sorted(features)[:96]]
    a = np.empty((u.shape[0], len(columns)), dtype=np.float32)
    for j, b in enumerate(columns):
        a[:, j] = u[:, b]
    return a


def overlap_floor(p):
    return min(p, max(3, (p + 3) // 4))


def distance(a, rows, center, min_overlap):
    out = np.full(rows.size, np.inf)
    for pos in range(0, rows.size, 1024):
        rr = rows[pos:pos + 1024]
        tile = a[rr].astype(np.float64)
        ov = np.isfinite(tile) & np.isfinite(center)
        support = ov.sum(axis=1)
        tile[~ov] = 0.
        v = np.where(ov, center, 0.)
        norm = np.sum(v * v, axis=1)
        h = np.divide(np.sum(tile * v, axis=1), norm, out=np.ones(rr.size), where=norm > 0.)
        np.clip(h, 0.65, 1.25, out=h)
        resid = tile - h[:, None] * v
        d = np.sum(resid * resid, axis=1)
        good = support >= min_overlap
        out[pos:pos + rr.size][good] = np.sqrt(d[good] / support[good])
    return out


def assign(a, rows, centers, min_overlap):
    d1 = np.full(rows.size, np.inf)
    d2 = np.full(rows.size, np.inf)
    choice = np.full(rows.size, -1, dtype=np.int32)
    for k, center in enumerate(centers):
        d = distance(a, rows, center, min_overlap)
        better = d < d1
        d2 = np.where(better, d1, np.minimum(d2, d))
        d1[better] = d[better]
        choice[better] = k
    choice[~((d1 <= 0.16) & (d2 >= d1 + 0.04))] = -1
    return choice


def discover(u, cal, same, rows, a):
    labels = np.full(u.shape[0], -1, dtype=np.int32)
    n, burden, _, coherent = row_summary(u, cal.c, same, rows)
    eligible = np.flatnonzero((n >= (7 * u.shape[1] + 19) // 20) & coherent & ~cal.ref)
    p = a.shape[1]
    if not p or eligible.size < 3:
        intervention(2, eligible.size, 0, 0)
        return labels, 0
    limit = overlap_floor(p)
    pending = eligible[np.lexsort((eligible, -burden[eligible]))]
    centers = []
    for _ in range(24):
        if pending.size == 0 or len(centers) == 12:
            break
        d = distance(a, pending, a[pending[0]], limit)
        joined = d <= 0.16
        if joined.sum() < 3:
            pending = pending[1:]
            continue
        members = pending[joined]
        pending = pending[~joined]
        center = np.full(p, np.nan, dtype=np.float64)
        for j in range(p):
            vals = a[members, j]
            vals = vals[np.isfinite(vals)]
            if vals.size >= 2:
                center[j] = np.median(vals.astype(np.float64))
        centers.append(center)
    first = assign(a, eligible, centers, limit)
    ns = np.bincount(first[first >= 0], minlength=len(centers))
    survivors = [ctr for ctr, count in zip(centers, ns) if count >= 3]
    second = assign(a, eligible, survivors, limit)
    ns = np.bincount(second[second >= 0], minlength=len(survivors))
    k = 0
    for j, count in enumerate(ns):
        if count >= 3:
            labels[eligible[second == j]] = k
            k += 1
    assigned = np.count_nonzero(labels >= 0)
    intervention(2, eligible.size, assigned, assigned)
    return labels, k


def segments(u, c, anchored, same, chrom, members):
    left, right = members[::2], members[1::2]
    halves = np.full((2, u.shape[1]), np.nan)
    for b in np.flatnonzero(anchored):
        ll, rr = left[c[left, b]], right[c[right, b]]
        if ll.size >= 2 and rr.size >= 2:
            halves[0, b] = np.median(u[ll, b].astype(np.float64))
            halves[1, b] = np.median(u[rr, b].astype(np.float64))
    m = halves.mean(axis=0)
    retained = []
    start = None

    def save(end):
        if end - start >= 2:
            x1, x2 = halves[:, start:end].mean(axis=1)
            delta = abs(x1 - x2)
            if delta <= 0.22:
                retained.append((start - end, start, chrom[start], float(m[start:end].mean()), 0.12 + 0.5 * delta))

    for b, value in enumerate(m):
        if not np.isfinite(value):
            if start is not None:
                save(b)
                start = None
            continue
        if start is None or not same[b-1] or abs(value - m[b-1]) > 0.18 or max(hi, value) - min(lo, value) > 0.30:
            if start is not None:
                save(b)
            start = b
            lo = hi = value
        else:
            lo, hi = min(lo, value), max(hi, value)
    if start is not None:
        save(m.size)
    return sorted(retained)[:48]


def library(history):
    weights = np.zeros(10, dtype=np.float64)
    for a, wa in enumerate((0.12, 0.66, 0.18, 0.04), 1):
        for e, we in zip((-1, 0, 1), (0.15, 0.70, 0.15)):
            c = (1 + history) * a + e
            if c >= 1:
                weights[c] += wa * we
    cs = np.flatnonzero(weights)
    f = np.repeat([.55, .70, .80, .90, 1.], 5)[:, None]
    o = np.tile([-.24, -.12, 0., .12, .24], 5)[:, None]
    mu = o + np.log2((2. * (1. - f) + f * cs) / (2. * (1. - f) + f * 2. * (1 + history)))
    return mu, np.log(weights[cs] / weights.sum())


def event_fit(x, sigma, model):
    mu, log_weight = model
    sq = ((x[:, None, None] - mu[None, :, :]) / sigma[:, None, None]) ** 2
    z = 0.5 * math.log(2. * math.pi)
    narrow = logsumexp(log_weight - 0.5 * sq, axis=2) - np.log(sigma[:, None]) - z
    broad = -0.5 * x[:, None] ** 2 - z
    log_mixture = np.logaddexp(math.log(0.9) + narrow, math.log(0.1) + broad)
    ell = logsumexp(0.5 * log_mixture.sum(axis=0)) - math.log(25.)
    fit = sq.min(axis=2).mean(axis=0).min()
    return float(ell), float(fit)


def history_scores(u, cal, same, chrom, labels, k, pooling=True, same_library=False):
    score = np.full(k, np.nan, dtype=np.float64)
    informative, gaps = [], []
    supported = 0
    if k and cal.ref.sum() >= 3:
        models = (library(0), library(0 if same_library else 1))
        for j in range(k):
            rows = np.flatnonzero(labels == j)
            if rows.size < 6:
                continue
            seg = segments(u, cal.c, cal.anchored, same, chrom, rows)
            if len(seg) < 4 or len({s[2] for s in seg}) < 2 or sum(abs(s[3]) >= 0.18 for s in seg) < 2:
                continue
            score[j] = 0.50
            supported += 1
            x, sigma = np.array([(s[3], s[4]) for s in seg], dtype=np.float64).T
            ell0, f0 = event_fit(x, sigma, models[0])
            ell1, f1 = event_fit(x, sigma, models[1])
            gap, fit_gap = ell1 - ell0, f0 - f1
            dual_fit = f0 <= 1. and f1 <= 1.
            if not dual_fit and min(f0, f1) <= 1. and abs(fit_gap) >= 0.35 and abs(gap) >= 0.7 and gap * fit_gap > 0.:
                informative.append(j)
                gaps.append(gap)
    j = len(informative)
    changed_pool = 0
    magnitude = 0.
    if j:
        b = np.clip(gaps, -6., 6.) / math.sqrt(j)
        independent = expit(b)
        score[informative] = 0.10 + 0.80 * independent
        if pooling and j > 1:
            log_family = np.array([0., b.sum(), np.sum(np.logaddexp(0., b) - math.log(2.))])
            mass = np.exp(log_family - logsumexp(log_family))
            pooled = 0.10 + 0.80 * (mass[1] + mass[2] * independent)
            diff = np.abs(pooled - score[informative])
            changed_pool = int(np.count_nonzero(diff > 1.e-12))
            magnitude = float(diff.mean())
            score[informative] = pooled
    intervention(3, supported, j, j, threshold=0.7)
    intervention(4, j, j if pooling and j > 1 else 0, changed_pool, mean_absolute_change=magnitude)
    return score


def descriptors(image, pixels, mask, mode):
    h, w = image.shape[:2]
    d = np.full((mask.size, 9 if mode == 'rgb' else 12), np.nan, dtype=np.float32)
    od = -np.log((np.arange(256, dtype=np.float64) + 1.) / 256.) / np.log(256.)
    for i in np.flatnonzero(mask):
        x, y = pixels[i]
        if not (np.isfinite(x) and np.isfinite(y) and 0 <= x < w and 0 <= y < h):
            continue
        px, py = math.floor(x + 0.5), math.floor(y + 0.5)
        if px >= w or py >= h:
            continue
        feat = []
        for r in (4, 8, 16):
            patch = image[max(0, py-r):min(h, py+r+1), max(0, px-r):min(w, px+r+1)]
            ny, nx = patch.shape[:2]
            if min(nx, ny) < 2 or 2 * nx * ny < (2*r + 1)**2:
                break
            if mode == 'rgb':
                feat.extend(patch.mean(axis=(0, 1), dtype=np.float64) / 255.)
            else:
                blue = od[patch[:, :, 2]]
                green = od[patch[:, :, 1]]
                texture = (np.abs(np.diff(blue, axis=0)).sum() + np.abs(np.diff(blue, axis=1)).sum()) / ((ny-1)*nx + ny*(nx-1))
                feat.extend((blue.mean(), green.mean(), np.mean(blue >= 0.30), texture))
        else:
            d[i] = feat
    return d


def groups_by_section(rows, section):
    groups = {}
    for i in rows:
        groups.setdefault(section[i], []).append(int(i))
    return groups.values()


def coord_shortlists(rows, section, xy):
    for group in groups_by_section(rows, section):
        pts = xy[group].astype(np.longdouble)
        pts -= pts.min(axis=0)
        span = pts.max()
        width = span / max(1, math.ceil(math.sqrt(len(group) / 8.))) if span > 0. else 1.
        pts = np.asarray(pts / width, dtype=np.float64)
        cells = np.floor(pts).astype(np.int64)
        reps = {}
        for j, (cx, cy) in enumerate(cells):
            r = reps.setdefault((cx, cy), [])
            if len(r) < 16:
                r.append(j)
        for ii, (cx, cy) in enumerate(cells):
            pool = []
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for jj in reps.get((cx + dx, cy + dy), ()):
                        if jj != ii:
                            dl = pts[ii] - pts[jj]
                            pool.append((float(dl[0]**2 + dl[1]**2), group[jj]))
            yield group[ii], sorted(pool)[:16]


def pooled_row(i, donors, u, cal):
    v = u[i].astype(np.float64)
    c = cal.c[i]
    den = 2. * cal.w[i].astype(np.float64)
    # Accumulate the algebraically equivalent increment over self; without a
    # contributing donor it is exactly zero, with the original positive self weight.
    num_delta = np.zeros(v.size, dtype=np.float64)
    contributed = False
    for j in donors:
        if cal.ref[i] != cal.ref[j]:
            continue
        delta = u[j].astype(np.float64) - v
        take = c & cal.c[j] & (np.abs(delta) <= 0.60)
        if take.any():
            w = cal.w[j, take].astype(np.float64)
            num_delta[take] += w * delta[take]
            den[take] += w
            contributed = True
    v[c] += num_delta[c] / den[c]
    return v.astype(np.float32), contributed


def donor_synthesis(u, cal, a, depth, archive, image_mode='od'):
    s, _ = u.shape
    xy = archive['coordinates']
    section = archive['section_ids']
    valid = archive['spatial_valid_mask'] if 'spatial_valid_mask' in archive else np.ones(s, dtype=bool)
    coord = np.flatnonzero((depth > 0.) & valid & np.isfinite(xy).all(axis=1))
    d = None
    have = np.zeros(s, dtype=bool)
    if image_mode != 'off' and bool(archive['image_available'].item()):
        d = descriptors(archive['image_rgb'], archive['image_coordinates'], archive['image_mask'], image_mode)
        have = np.isfinite(d[:, 0])
        if image_mode == 'shuffled':
            rng = np.random.default_rng(0)
            for group in groups_by_section(np.flatnonzero(have), section):
                d[group] = d[rng.permutation(group)]
    diagnostic('branch_coverage', 5, selected=int(have.sum()), eligible=s)
    out = u.copy()
    eligible = swapped = changed = 0
    coord_compatible = rna_selected = rna_changed = 0
    abs_diff, n_calls = 0., 0
    if a.shape[1]:
        min_overlap = overlap_floor(a.shape[1])
        for i, pool in coord_shortlists(coord, section, xy):
            base_rank, image_rank = [], []
            for sq, j in pool:
                overlap = np.isfinite(a[i]) & np.isfinite(a[j])
                if overlap.sum() < min_overlap:
                    continue
                dr = float(np.mean(np.abs(a[i, overlap].astype(np.float64) - a[j, overlap])))
                if dr > 0.50:
                    continue
                raw_rank = min(1., math.sqrt(sq) / 2.) + 2. * dr
                di = float(np.mean(np.abs(d[i].astype(np.float64) - d[j]))) if have[i] and have[j] else 0.
                base_rank.append((raw_rank, j))
                image_rank.append((raw_rank + 1.5 * di, j))
            if not base_rank:
                continue
            coord_compatible += 1
            off = sorted(j for _, j in sorted(base_rank)[:6])
            base, contributes = pooled_row(i, off, u, cal)
            witness = cal.c[i]
            rna_selected += contributes
            rna_changed += bool(np.any(np.abs(base[witness] - u[i, witness]) > 1.e-6))
            out[i] = base
            if have[i]:
                eligible += 1
                on = sorted(j for _, j in sorted(image_rank)[:6])
                if on != off:
                    swapped += 1
                    out[i], _ = pooled_row(i, on, u, cal)
                    diff = np.abs(out[i, witness].astype(np.float64) - base[witness])
                    changed += bool(np.any(diff > 1.e-6))
                    abs_diff += float(diff.sum())
                n_calls += int(witness.sum())
    intervention(6, coord_compatible, rna_selected, rna_changed, threshold=1.e-6)
    intervention(5, eligible, swapped, changed, threshold=1.e-6, mean_absolute_change=abs_diff / n_calls if n_calls else 0.)
    return out


def predict(archive, image_mode='od', screen=True, pooling=True, same_library=False):
    counts = archive['counts']
    mask = archive['count_mask']
    s = counts.shape[0]
    chrom = archive['bin_chromosomes']
    b = archive['bin_ids'].size
    sizes = archive['bin_gene_counts']
    same = chrom[:-1] == chrom[1:]
    order = np.lexsort((archive['gene_ids'], archive['gene_to_bin']))
    supplied = archive['reference_mask'] if 'reference_mask' in archive else np.zeros(s, dtype=bool)
    depth, depth_mean = depth_and_size(counts, mask, order)
    positive = np.flatnonzero(depth > 0.)
    if positive.size:
        u, cal = fit_calibration(counts, mask, positive, depth, depth_mean, order, sizes, same, supplied, screen=screen)
        del counts, mask
        a = sketch(u, cal.c, cal.ref)
        labels, k = discover(u, cal, same, positive, a)
        scores = history_scores(u, cal, same, chrom, labels, k, pooling=pooling, same_library=same_library)
        output = donor_synthesis(u, cal, a, depth, archive, image_mode=image_mode)
        c, r = cal.c, cal.ref
    else:
        del counts, mask
        output = np.full((s, b), np.nan, dtype=np.float32)
        c = np.zeros((s, b), dtype=bool)
        r = np.zeros(s, dtype=bool)
        labels = np.full(s, -1, dtype=np.int32)
        k = 0
        scores = np.empty(0, dtype=np.float64)
        for mechanism in range(7):
            if mechanism in (4, 5):
                intervention(mechanism, 0, 0, 0, mean_absolute_change=0.)
            else:
                intervention(mechanism, 0, 0, 0)
        # Patch support concerns all input spots, even those with unusable RNA.
        have = 0
        if image_mode != 'off' and bool(archive['image_available'].item()):
            d = descriptors(archive['image_rgb'], archive['image_coordinates'], archive['image_mask'], image_mode)
            have = int(np.count_nonzero(np.isfinite(d[:, 0])))
        diagnostic('branch_coverage', 5, selected=have, eligible=s)
    return dict(relative_cna=output, callable_mask=c, clone_labels=labels,
                wgd_clone_ids=np.arange(k, dtype=np.int32), wgd_score=scores,
                normal_reference_mask=r)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    cmd = parser.parse_args()
    with np.load(cmd.input, allow_pickle=False) as observations:
        prediction = predict(observations)
    # Pass a binary stream so NumPy writes exactly the requested path.
    with open(cmd.output, 'wb') as out:
        np.savez_compressed(out, **prediction)


if __name__ == '__main__':
    main()
