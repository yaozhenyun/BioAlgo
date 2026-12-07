#!/usr/bin/env python3
"""Frozen-reference bin CNA, replicated signed clone fitting, and clone history."""
import argparse
import json
import sys
import warnings
from collections import defaultdict, deque

import numpy as np
from scipy.special import expit, logsumexp

LN2 = np.log(2.)
FLOOR = .065
ROW = 4096
TILE = 262144


def tiles(n, width):
    for i in range(0, n, width):
        yield slice(i, min(n, i + width))


def med(x, axis=None):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmedian(x, axis=axis)


def diag(stage, mechanism_id, **fields):
    d = {'stage': stage, 'mechanism_id': mechanism_id}
    for k, v in fields.items():
        v = int(v) if isinstance(v, (int, np.integer)) else float(v)
        if not np.isfinite(v):
            raise ValueError('nonfinite diagnostic')
        d[k] = v
    print('[bioalgo-diagnostic] ' + json.dumps(d, allow_nan=False), file=sys.stderr)


def positive_median(n, getter):
    # Bounded exact median selection for unusually tall inputs. Positive finite
    # float64 bit patterns have the same order as their numeric values.
    if n <= TILE:
        v = getter(slice(0, n))
        v = v[v > 0]
        return float(np.median(v)) if v.size else 0.
    total = sum(int(np.count_nonzero(getter(sl) > 0)) for sl in tiles(n, ROW))
    if not total:
        return 0.

    def kth(k):
        prefix = 0
        for shift in range(56, -1, -8):
            h = np.zeros(256, np.int64)
            for sl in tiles(n, ROW):
                v = np.asarray(getter(sl), dtype=np.float64)
                u = v[v > 0].view(np.uint64)
                if shift < 56:
                    u = u[(u >> np.uint64(shift + 8)) == np.uint64(prefix)]
                key = ((u >> np.uint64(shift)) & np.uint64(255)).astype(np.intp)
                h += np.bincount(key, minlength=256)
            c = np.cumsum(h)
            j = int(np.searchsorted(c, k, side='right'))
            k -= int(c[j - 1]) if j else 0
            prefix = (prefix << 8) + j
        return np.asarray(prefix, dtype=np.uint64).view(np.float64).item()

    lo, hi = (total - 1) // 2, total // 2
    a = kth(lo)
    return a if lo == hi else .5 * a + .5 * kth(hi)


def vector(z, key, n, kinds):
    a = z[key]
    if a.shape != (n,) or a.dtype.kind not in kinds:
        raise ValueError('invalid ' + key)
    return a


def genomic_axis(z, g):
    ids = z['bin_ids']
    if ids.ndim != 1 or ids.size == 0 or ids.dtype.kind not in 'SUiu':
        raise ValueError('invalid bin IDs')
    b = ids.size
    if b > g:
        raise ValueError('invalid bin axis length')
    bc = vector(z, 'bin_chromosomes', b, 'SUiu')
    bs = vector(z, 'bin_starts', b, 'iuf')
    be = vector(z, 'bin_ends', b, 'iuf')
    n = vector(z, 'bin_gene_counts', b, 'iu')
    gm = vector(z, 'gene_to_bin', g, 'iu')
    if gm.max() >= b or gm.min() < 0:
        raise ValueError('bin membership out of range')
    gm = gm.astype(np.intp, copy=False)
    if np.any(n < 1) or np.any(n > 25) or not np.array_equal(n, np.bincount(gm, minlength=b)):
        raise ValueError('inconsistent host membership')
    order = np.lexsort((ids, be, bs, bc))
    gi = vector(z, 'gene_ids', g, 'SUiu')
    gc = vector(z, 'chromosomes', g, 'SUiu')
    gs = vector(z, 'starts', g, 'iuf')
    ge = vector(z, 'ends', g, 'iuf')
    for sl in tiles(b, ROW):
        if not (np.isfinite(bs[sl]).all() and np.isfinite(be[sl]).all()) or np.any(bs[sl] > be[sl]):
            raise ValueError('invalid bin interval')
    for sl in tiles(g, ROW):
        if not (np.isfinite(gs[sl]).all() and np.isfinite(ge[sl]).all()) or np.any(gs[sl] > ge[sl]):
            raise ValueError('invalid gene interval')
        if np.any(gc[sl] != bc[gm[sl]]):
            raise ValueError('bin crosses a chromosome')
    for axis in (ids, gi):
        iso = np.argsort(axis, kind='stable')
        for sl in tiles(max(0, iso.size - 1), ROW):
            if np.any(axis[iso[sl.start:sl.stop]] == axis[iso[sl.start + 1:sl.stop + 1]]):
                raise ValueError('duplicate genomic ID')
        del iso
    inv = np.empty(b, np.intp)
    inv[order] = np.arange(b)
    genes = np.lexsort((gi, inv[gm]))
    ends = np.empty(b + 1, np.intp)
    ends[0] = 0
    np.cumsum(n[order], dtype=np.intp, out=ends[1:])
    chrom = bc[order]
    cuts = np.r_[0, 1 + np.flatnonzero(chrom[:-1] != chrom[1:]), b]
    return order, genes, ends, cuts


def depths(counts, mask, genes):
    d = np.zeros(counts.shape[0], np.float64)
    for sl in tiles(d.size, ROW):
        for cg in tiles(genes.size, 64):
            ii = genes[cg]
            obs = mask[sl, ii]
            raw = counts[sl, ii]
            if counts.dtype.kind == 'i' and np.any((raw < 0) & obs):
                raise ValueError('negative assayed count')
            d[sl] += np.sum(raw, where=obs, axis=1, dtype=np.float64)
    return d


def cohort_pilot(counts, mask, factor):
    s, g = counts.shape
    pilot = np.zeros(g, np.float64)
    if s > TILE:
        for j in range(g):
            def get(sl):
                return np.where(mask[sl, j], counts[sl, j] * factor[sl], 0.)
            pilot[j] = positive_median(s, get)
    else:
        for cg in tiles(g, max(1, TILE // s)):
            raw = counts[:, cg]
            x = np.multiply(raw, factor[:, None], dtype=np.float64)
            x[(~mask[:, cg]) | (x <= 0)] = np.nan
            p = med(x, axis=0)
            pilot[cg] = np.where(np.isfinite(p), p, 0.)
    return pilot


def fit_mu(counts, mask, factor, rows, fallback):
    mu = fallback.copy()
    anchored = np.zeros(mu.size, bool)
    for cg in tiles(mu.size, min(256, max(1, TILE // min(ROW, max(1, rows.size))))):
        ng = cg.stop - cg.start
        numerator = np.zeros(ng, np.float64)
        den = np.zeros(ng, np.int64)
        for sl in tiles(rows.size, min(ROW, TILE // ng)):
            rr = rows[sl]
            m = mask[rr, cg]
            x = counts[rr, cg] * factor[rr, None]
            numerator += np.sum(x, axis=0, where=m)
            den += m.sum(axis=0)
        np.divide(numerator, den, out=mu[cg], where=den > 0)
        anchored[cg] = den > 0
    return mu, anchored


def bin_evidence(counts, mask, factor, rows, genes, ends, mu, anchored=None):
    b = ends.size - 1
    y = np.empty((rows.size, b), np.float32)
    v = np.empty_like(y)
    full = np.empty(y.shape, bool) if anchored is not None else None
    for j, (lo, hi) in enumerate(zip(ends[:-1], ends[1:])):
        gg = genes[lo:hi]
        for sl in tiles(rows.size, ROW):
            rr = rows[sl]
            mm = mask[rr[:, None], gg]
            c = np.sum(counts[rr[:, None], gg], axis=1, where=mm, dtype=np.float64)
            x = factor[rr] * c
            m = mm.sum(axis=1)
            expected = np.sum(np.broadcast_to(mu[gg], mm.shape), axis=1, where=mm)
            good = (m > 0) & (factor[rr] > 0)
            y[sl, j] = np.where(good, (np.log1p(x) - np.log1p(expected)) / LN2, np.nan)
            v[sl, j] = np.where(good, (factor[rr] / ((x + 1.) * LN2)) ** 2 * (c + 1.), np.nan)
            if full is not None:
                fraction = np.sum(mm & anchored[gg], axis=1) / np.maximum(m, 1)
                full[sl, j] = good & (fraction == 1.)
    return y, v, full


def arm_ranges(cuts):
    for a, b in zip(cuts[:-1], cuts[1:]):
        mid = (a + b) // 2
        if mid - a >= 2 and b - mid >= 2:
            yield a, mid
            yield mid, b
        elif b - a >= 2:
            yield a, b


def select_reference(p, pv, cuts, rows, supplied):
    n, b = p.shape
    if n == 0 or (supplied and n == 1):
        return rows
    calln = np.zeros(n, np.int32)
    offsets = np.empty(n, np.float32)
    mad0 = np.empty(n, np.float32)
    noise = np.empty(n, np.float32)
    dev = np.full(n, np.nan, np.float32)
    arms = list(arm_ranges(cuts))
    for sl in tiles(n, max(1, TILE // b)):
        q = p[sl]
        calln[sl] = np.isfinite(q).sum(axis=1)
        offsets[sl] = med(q, axis=1)
        mad0[sl] = med(abs(q), axis=1)
        noise[sl] = np.sqrt(med(pv[sl], axis=1))
        for a, c in arms:
            broad = med(q[:, a:c], axis=1) - offsets[sl]
            np.fmax(dev[sl], abs(broad), out=dev[sl])
    if supplied:
        oc = med(offsets)
        scale = max(.07, float(1.4826 * med(abs(offsets - oc))))
        dc = float(med(dev)) if np.any(np.isfinite(dev)) else 0.
        spread = float(1.4826 * med(abs(dev - dc))) if np.any(np.isfinite(dev)) else 0.
        keep = (abs(offsets - oc) <= 3.5 * scale + noise) & (np.nan_to_num(dev) <= dc + max(.18, 3.5 * spread) + noise)
        if not np.any(keep):
            return rows[np.argsort(mad0, kind='stable')[:1]]
        return rows[keep]
    valid = np.flatnonzero(calln >= min(b, max(3, (b + 3) // 4)))
    if valid.size < 5 or len(arms) < 2:
        return rows[:0]
    trim = valid[np.argsort(mad0[valid], kind='stable')[:(3 * valid.size + 3) // 4]]
    checked = 0
    for a, c in arms:
        broad = np.full(trim.size, np.nan, np.float32)
        no = np.full(trim.size, np.nan, np.float32)
        for sl in tiles(trim.size, max(1, TILE // (c - a))):
            rr = trim[sl]
            q = p[rr, a:c]
            broad[sl] = med(q, axis=1) - offsets[rr]
            broad[sl][np.isfinite(q).sum(axis=1) < max(2, (c - a + 1) // 2)] = np.nan
            no[sl] = np.sqrt(med(pv[rr, a:c], axis=1)) / np.sqrt(max(1., (c - a) / 3.))
        ok = np.isfinite(broad) & np.isfinite(no)
        if int(ok.sum()) * 2 < trim.size:
            continue
        checked += 1
        v = broad[ok]
        dist = abs(v - np.median(v))
        arm_noise = float(np.median(no[ok]))
        spread = float(1.4826 * np.median(dist))
        tail = float(np.quantile(dist, .85))
        if spread > max(.13, 2. * arm_noise) or tail > max(.23, 3. * arm_noise):
            return rows[:0]
    return rows[trim] if checked >= 2 else rows[:0]


def calibrate(y, var, full, used, positive):
    b = y.shape[1]
    center = np.zeros(b, np.float32)
    resid = np.full(b, np.nan, np.float32)
    count = np.zeros(b, np.int64)
    rr = np.flatnonzero(used) if used.any() else positive
    # For exceptionally tall cohorts use deterministically spaced rows for
    # residual calibration only, never for fitting the reference gene means.
    if rr.size > TILE:
        rr = rr[(np.arange(TILE, dtype=np.int64) * rr.size) // TILE]
    for sl in tiles(b, max(1, TILE // max(1, rr.size))):
        q = y[rr, sl]
        if used.any():
            q[~full[rr, sl]] = np.nan
        cnt = np.isfinite(q).sum(axis=0)
        c = med(q, axis=0)
        if used.any():
            center[sl] = np.where(cnt > 0, c, 0.)
        r = 1.4826 * med(abs(q - c), axis=0)
        resid[sl] = np.where(cnt >= 3, r, np.nan)
        count[sl] = cnt
    pool = med(resid)
    pool = max(FLOOR, float(pool)) if np.isfinite(pool) else FLOOR
    if used.any():
        floor = np.maximum(FLOOR, np.where(np.isfinite(resid) & (count >= max(3, (rr.size + 3) // 4)), resid, pool))
    else:
        floor = np.full(b, pool, np.float32)
    for sl in tiles(y.shape[0], max(1, TILE // b)):
        y[sl] -= center
        np.maximum(var[sl], np.where(full[sl], floor, np.maximum(floor, pool)) ** 2, out=var[sl])
    diag('baseline', 0, reference_count=int(used.sum()), genes=b, median=np.median(center), mad=pool)
    return floor


def soft(x, delta):
    return np.sign(x) * np.maximum(abs(x) - delta, 0.)


def rna_output(y, v, floor, order, cuts):
    s, b = y.shape
    out = np.zeros(y.shape, np.float32)
    call = np.zeros(y.shape, bool)
    connected = np.ones(max(0, b - 1), bool)
    connected[cuts[1:-1] - 1] = False
    for sl in tiles(s, max(1, TILE // b)):
        q = y[sl]
        ok = np.isfinite(q)
        safe = np.where(ok, q, 0.)
        w = np.where(ok, np.clip(1. / v[sl], .01, 200.), 0.)
        u = safe * w
        num, den, nw = u.copy(), w.copy(), ok.astype(np.float32)
        for a, c in zip(cuts[:-1], cuts[1:]):
            if c - a >= 2:
                num[:, a+1:c] += u[:, a:c-1]
                num[:, a:c-1] += u[:, a+1:c]
                den[:, a+1:c] += w[:, a:c-1]
                den[:, a:c-1] += w[:, a+1:c]
                nw[:, a+1:c] += ok[:, a:c-1]
                nw[:, a:c-1] += ok[:, a+1:c]
        sm = num / np.maximum(den, .01)
        se = np.maximum(floor, np.sqrt(np.maximum(1., .5 * nw) / np.maximum(den, .01)))
        est = soft(sm, .85 * se)
        # Contiguous same-sign, similar-height runs of the short sequence.
        if b >= 3:
            link = (ok[:, :-1] & ok[:, 1:] & connected &
                    (sm[:, :-1] * sm[:, 1:] > 0) &
                    (abs(sm[:, 1:] - sm[:, :-1]) <= .16 + .5 * (se[:, :-1] + se[:, 1:])))
            start = np.ones(ok.shape, bool)
            start[:, 1:] = ~link
            rid = np.cumsum(start.ravel(), dtype=np.intp) - 1
            size = np.bincount(rid)[rid].reshape(ok.shape)
            sw = np.bincount(rid, weights=w.ravel())[rid].reshape(ok.shape)
            sx = np.bincount(rid, weights=u.ravel())[rid].reshape(ok.shape)
            seg = soft(sx / np.maximum(sw, .01), .85 * np.maximum(floor, np.sqrt(np.maximum(1., size / 3.) / np.maximum(sw, .01))))
            est = np.where(size >= 3, .60 * est + .40 * seg, est)
        ok &= np.isfinite(est)
        out[sl, order] = np.where(ok, est, 0.)
        call[sl, order] = ok
    return out, call


def eligible_rows(y, v, floor, used, boundary):
    s, b = y.shape
    selected = np.zeros(s, bool)
    for sl in tiles(s, max(1, TILE // b)):
        q = y[sl]
        good = np.isfinite(q)
        strong = np.maximum(.12, np.maximum(1.8 * floor, 1.25 * np.sqrt(v[sl])))
        single = abs(q) >= strong
        if b >= 2:
            pair = (boundary & good[:, :-1] & good[:, 1:] & (q[:, :-1] * q[:, 1:] > 0) &
                    (abs(q[:, :-1] + q[:, 1:]) >= strong[:, :-1] + strong[:, 1:]) &
                    (np.minimum(abs(q[:, :-1]), abs(q[:, 1:])) >= .08))
            active = pair.sum(axis=1) >= max(1, min(4, b // 80))
        else:
            active = single[:, 0] & (abs(q[:, 0]) >= .32)
        selected[sl] = active & (good.sum(axis=1) >= min(b, max(3, (b + 9) // 10))) & ~used[sl]
    return np.flatnonzero(selected)


# Partition-only model constants; all features are on the log2 RNA scale.
PROTOTYPE_CLIP = 1.5
PARTITION_MARGIN = .0005


def replicated_features(y, v, floor, pool, ends, cuts):
    # Chromosome-local disjoint blocks in canonical bin order.
    spans = [(l, min(l + 4, b)) for a, b in zip(cuts[:-1], cuts[1:])
             for l in range(a, b, 4) if min(l + 4, b) - l >= 2
             and ends[min(l + 4, b)] - ends[l] >= 25]
    width = len(spans)
    q = tuple(np.zeros((pool.size, width), np.float32) for _ in range(2))
    w = tuple(np.zeros_like(item) for item in q)
    noise = np.array([max(.08, float(floor[a:b].max())) for a, b in spans], np.float32)
    keep = np.zeros(pool.size, bool)
    if width < 2:
        return q, w, noise, keep
    lo, hi = np.asarray(spans, dtype=np.intp).T
    offsets = [(lo + offset, np.flatnonzero(lo + offset < hi)) for offset in range(4)]
    for sl in tiles(pool.size, max(1, TILE // width)):
        rr = pool[sl, None]
        for offset, (bins, blocks) in enumerate(offsets):
            h = offset % 2
            if not blocks.size:
                continue
            j = bins[blocks]
            obs = y[rr, j]
            va = v[rr, j] + floor[j] ** 2
            ok = np.isfinite(obs) & np.isfinite(va)
            pr = np.where(ok, np.clip(1. / np.maximum(va, .005), .001, 200.), 0.)
            q[h][sl, blocks] += np.where(ok, obs, 0.) * pr
            w[h][sl, blocks] += pr
        both = (w[0][sl] > 0) & (w[1][sl] > 0)
        keep[sl] = both.sum(axis=1) >= 2
        for h in range(2):
            qq, ww = q[h][sl], w[h][sl]
            np.divide(qq, ww, out=qq, where=both)
            qq[~both] = 0.
            ww[~both] = 0.
            np.clip(qq, -PROTOTYPE_CLIP, PROTOTYPE_CLIP, out=qq)
    return q, w, noise, keep


def profile_costs(x, w, centers):
    # Each column uses exactly the same observed blocks and denominator,
    # including the fixed zero model and zero-prior unsupported predictions.
    den = w.sum(axis=1, dtype=np.float64)
    result = np.empty((x.shape[0], len(centers)), np.float64)
    for j, c in enumerate(centers):
        delta = x - c
        np.square(delta, out=delta)
        delta *= w
        result[:, j] = delta.sum(axis=1, dtype=np.float64) / den
    return result


def view_profiles(x, w, rows, assigned, count, min_members):
    width = x.shape[1]
    center = np.zeros((count, width), np.float32)
    support = np.zeros_like(center, dtype=bool)
    support[0] = True  # fixed zero hypothesis, not a fit from these rows
    for j in range(1, count):
        group = rows[assigned == j]
        if group.size < min_members:
            continue
        sw = np.zeros(width, np.float64)
        sx = np.zeros_like(sw)
        n = np.zeros(width, np.int64)
        for sl in tiles(group.size, max(1, TILE // width)):
            rr = group[sl]
            reliability = w[rr]
            n += (reliability > 0).sum(axis=0)
            sw += reliability.sum(axis=0, dtype=np.float64)
            sx += (reliability * x[rr]).sum(axis=0, dtype=np.float64)
        support[j] = n >= max(2, (group.size + 3) // 4)
        np.divide(sx, sw, out=center[j], where=support[j])
    return center, support


def residual_seed(q, w, rows, center, noise):
    winner, best = -1, 0.
    width = noise.size
    for sl in tiles(rows.size, max(1, TILE // width)):
        rr = rows[sl]
        x0, x1, w0, w1 = q[0][rr], q[1][rr], w[0][rr], w[1][rr]
        d = profile_costs(x0, w0, center[0]) + profile_costs(x1, w1, center[1])
        base = d.argmin(axis=1)
        r0, r1 = x0 - center[0][base], x1 - center[1][base]
        rw = np.minimum(w0, w1)
        sign_ok = (rw > 0) & (r0 * r1 > 0) & (np.minimum(abs(r0), abs(r1)) >= .5 * noise)
        strength = np.minimum(r0 * r0, r1 * r1)
        rank = (rw * np.where(sign_ok, strength, 0.)).sum(axis=1) / rw.sum(axis=1)
        rank[sign_ok.sum(axis=1) < 2] = 0.
        j = int(rank.argmax())
        if rank[j] > best:
            winner, best = int(rr[j]), float(rank[j])
    return winner


def train_prototypes(q, w, rows, center):
    count, width = center[0].shape
    for _ in range(2):
        assigned = np.empty(rows.size, np.int8)
        for sl in tiles(rows.size, max(1, TILE // width)):
            rr = rows[sl]
            d = profile_costs(q[0][rr], w[0][rr], center[0])
            d += profile_costs(q[1][rr], w[1][rr], center[1])
            assigned[sl] = d.argmin(axis=1)
        if np.any(np.bincount(assigned, minlength=count)[1:] < 4):
            return None
        fitted = [view_profiles(q[h], w[h], rows, assigned, count, 4) for h in range(2)]
        center = tuple(p[0] for p in fitted)
    return center, tuple(p[1] for p in fitted)


def cross_validate(q, w, rows, center):
    count, width = center[0].shape
    assigned = np.empty((2, rows.size), np.int8)
    loss, zero = np.zeros(2), np.zeros(2)
    for sl in tiles(rows.size, max(1, TILE // width)):
        rr = rows[sl]
        d = [profile_costs(q[h][rr], w[h][rr], center[h]) for h in range(2)]
        for h in range(2):
            chosen = d[h].argmin(axis=1)
            assigned[h, sl] = chosen
            loss[h] += d[1 - h][np.arange(rr.size), chosen].sum()
            zero[h] += d[1 - h][:, 0].sum()
    # These means only test sign replication, never predict validation rows.
    agree = assigned[0] == assigned[1]
    confirmed = np.bincount(assigned[0, agree], minlength=count)
    observed = None
    if np.all(confirmed[1:] >= 3):
        observed = [view_profiles(q[h], w[h], rows, assigned[1 - h], count, 3) for h in range(2)]
    return loss / rows.size, zero / rows.size, observed


def replicated_contrasts(center, support, observed, noise):
    for j in range(1, len(center[0])):
        for k in range(j):
            d0, d1 = center[0][j] - center[0][k], center[1][j] - center[1][k]
            ok = (support[0][j] & support[0][k] & support[1][j] & support[1][k] &
                  (d0 * d1 > 0) & (np.minimum(abs(d0), abs(d1)) >= noise))
            for h, delta in enumerate((d0, d1)):
                mean, supported = observed[h]
                d = mean[j] - mean[k]
                ok &= supported[j] & supported[k] & (d * delta > 0) & (abs(d) >= .5 * noise)
            if np.count_nonzero(ok) < 2:
                return False
    return True


def replicated_labels(q, w, rows, center, support):
    count, width = center[0].shape
    label = np.full(rows.size, -1, np.int32)
    for sl in tiles(rows.size, max(1, TILE // width)):
        rr = rows[sl]
        best, ok = [], np.ones(rr.size, bool)
        for h in range(2):
            x, rel = q[h][rr], w[h][rr]
            d = profile_costs(x, rel, center[h])
            i = np.arange(rr.size)
            j = d.argmin(axis=1)
            win = d[i, j].copy()
            d[i, j] = np.inf
            next_loss = d.min(axis=1)  # includes zero for any nonzero winner
            ok &= (j > 0) & (next_loss - win > np.maximum(PARTITION_MARGIN, .05 * next_loss))
            best.append(j)
        ok &= best[0] == best[1]
        common_support = support[0][best[0]] & support[1][best[0]]
        ok &= ((w[0][rr] > 0) & common_support).sum(axis=1) >= 2
        label[sl] = np.where(ok, best[0] - 1, -1)
    sizes = np.bincount(label[label >= 0], minlength=count - 1)
    assigned = label >= 0
    label[assigned & (sizes[np.maximum(label, 0)] < 8)] = -1
    return label, np.flatnonzero(sizes >= 8).astype(np.int32)


def partition_diagnostics(pool, eligible, tested, assigned, old_rejects, rescued,
                          accepted=0, last_gain=None, retained_gain=None):
    def stats(gain):
        if gain is None:
            return {}
        return dict(statistic_min=gain.min(), statistic_median=np.median(gain),
                    statistic_max=gain.max())
    diag('intervention', 4, eligible=pool, selected=tested, changed=0,
         threshold=PARTITION_MARGIN, **stats(last_gain))
    diag('intervention', 5, eligible=eligible, selected=assigned, changed=assigned)
    diag('intervention', 6, eligible=old_rejects, selected=rescued, changed=rescued)
    diag('intervention', 7, eligible=8, selected=accepted, changed=accepted, **stats(retained_gain))


def partition(y, v, floor, used, cuts, positive, ends):
    labels = np.full(y.shape[0], -1, np.int32)
    ids = np.zeros(0, np.int32)
    pool = positive[~used[positive]]
    boundary = np.ones(y.shape[1] - 1, bool)
    boundary[cuts[1:-1] - 1] = False
    old = np.zeros(y.shape[0], bool)
    old[eligible_rows(y, v, floor, used, boundary)] = True
    rejects = pool[~old[pool]]
    q, w, noise, keep = replicated_features(y, v, floor, pool, ends, cuts)
    rows = np.flatnonzero(keep)
    key = pool[rows].astype(np.uint64) + np.uint64(0x9E3779B97F4A7C15)
    key = (key ^ (key >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
    key = (key ^ (key >> 27)) * np.uint64(0x94D049BB133111EB)
    validation = ((key ^ (key >> 31)) & 1) != 0
    train, test = rows[~validation], rows[validation]
    tested = 0
    last_gain = retained_gain = previous = None
    center = tuple(np.zeros((1, noise.size), np.float32) for _ in range(2))
    support = None
    if rows.size >= 16 and train.size >= 8 and test.size >= 4:
        for k in range(1, min(8, train.size // 4, test.size // 3) + 1):
            seed = residual_seed(q, w, train, center, noise)
            if seed < 0:
                break
            initial = tuple(np.vstack((center[h], q[h][seed])) for h in range(2))
            fit = train_prototypes(q, w, train, initial)
            if fit is None:
                break
            proposed, supported = fit
            loss, zero, observed = cross_validate(q, w, test, proposed)
            tested = test.size
            incumbent = zero if previous is None else previous
            last_gain = incumbent - loss
            if (observed is None or np.any(last_gain <= np.maximum(PARTITION_MARGIN, .05 * incumbent)) or
                    np.any(zero - loss <= np.maximum(PARTITION_MARGIN, .05 * zero)) or
                    not replicated_contrasts(proposed, supported, observed, noise)):
                break
            center, support, previous = proposed, supported, loss
            retained_gain = zero - loss
    if support is not None:
        labels[pool[rows]], ids = replicated_labels(q, w, rows, center, support)
    partition_diagnostics(pool.size, rows.size, tested, np.count_nonzero(labels >= 0),
                          rejects.size, np.count_nonzero(labels[rejects] >= 0),
                          len(center[0]) - 1, last_gain, retained_gain)
    return labels, ids


# Inert archive of the replaced path (no runtime partition or diagnostics).
'''def partition(y, v, floor, used, cuts, n_positive):
    s, b = y.shape
    boundary = np.ones(b - 1, bool)
    boundary[cuts[1:-1] - 1] = False
    assign_bins = np.arange(b) % 2 == 0
    rows = eligible_rows(y, v, floor, used, boundary)
    capacity = min(8, rows.size // 16)
    labels = np.full(s, -1, np.int32)
    if capacity == 0:
        diag('intervention', 1, eligible=n_positive - int(used.sum()), selected=0, changed=0)
        diag('intervention', 2, eligible=int(rows.size), selected=0, changed=0)
        return labels, np.zeros(0, np.int32)
    root = profile(y, v, rows)
    todo = deque([rows])
    leaves = []
    attempts = accepted = validated = 0
    gain = one = two = 0.
    split_rows = 0
    while todo:
        r = todo.popleft()
        if len(leaves) + len(todo) + 1 >= capacity or attempts >= 7 or r.size < 32:
            leaves.append(r)
            continue
        attempts += 1
        result = split_attempt(y, v, r, floor, boundary, assign_bins)
        if result is None:
            leaves.append(r)
            continue
        parts, n, l0, l1 = result
        if not accepted:
            split_rows = int(sum(p.size for p in parts))
        accepted += 1
        validated += n
        one += l0
        two += l1
        gain += l0 - l1
        todo.extend(parts)
    cent = [profile(y, v, r) for r in leaves]
    minbin = min(b, max(2, min(10, (b + 19) // 20)))
    zeros = np.zeros(b, np.float32)
    common_rows = compared = 0
    loss_one = loss_retained = 0.
    changed = 0
    for sl in tiles(rows.size, max(1, TILE // b)):
        rr = rows[sl]
        q, vv = y[rr], v[rr]
        admissible = []
        for c in cent:
            (d, normal), n = distances(q, vv, [c, zeros], np.isfinite(c))
            admissible.append(np.where((n >= minbin) & (d + .0025 < .80 * normal), d, np.inf))
        costs = np.stack(admissible, axis=1)
        best = costs.argmin(axis=1)
        ok = np.isfinite(costs[np.arange(best.size), best])
        (droot, nr), nn = distances(q, vv, [root, zeros], np.isfinite(root))
        old = (nn >= minbin) & (droot + .0025 < .80 * nr)
        for j, c in enumerate(cent):
            ix = np.flatnonzero((best == j) & ok)
            if not ix.size:
                continue
            for k, other in enumerate(cent):
                if k == j:
                    continue
                sup = np.isfinite(c) & np.isfinite(other)
                (dj, dk), n = distances(q[ix], vv[ix], [c, other], sup)
                # Do not force a margin against an unassayable competitor;
                # if both can be assayed but not compared, leave unresolved.
                n_other = (np.isfinite(q[ix]) & np.isfinite(other)).sum(axis=1)
                unresolved = (n_other >= minbin) & ((n < minbin) | (dj + .0016 >= .88 * dk))
                ok[ix[unresolved]] = False
            ix = ix[ok[ix]]
            if ix.size:
                if 'assignment_profiles' not in locals():
                    assignment_profiles = {}
                assignment_profiles[int(best[ix[0]])] = c
        labels[rr] = np.where(ok, best, -1)
    ids, counts = np.unique(labels[labels >= 0], return_counts=True)
    for j in ids[counts < 16]:
        remove = labels == j
        labels[remove] = -1
    ids = ids[counts >= 16]
    # Compare the finalized partition and its size-matched one-group comparator.
    one_assigned = np.zeros(rows.size, dtype=bool)
    for sl in tiles(rows.size, max(1, TILE // b)):
        rr = rows[sl]
        (droot, nr), nn = distances(y[rr], v[rr], [root, zeros], np.isfinite(root))
        one_assigned[sl] = (nn >= minbin) & (droot + .0025 < .80 * nr)
    if np.count_nonzero(one_assigned) < 16:
        one_assigned.fill(False)
    retained_labels = labels[rows]
    retained_assigned = retained_labels >= 0
    shared = one_assigned & retained_assigned
    coverage_changed = int(np.count_nonzero(one_assigned != retained_assigned))
    # On shared assigned rows, match the sole root group to the largest
    # overlap, independently of the numerical ID of that retained group.
    largest_overlap = max((int(np.count_nonzero(shared & (retained_labels == j)))
                           for j in ids), default=0)
    partition_changed = int(np.count_nonzero(shared)) - largest_overlap
    diag('intervention', 1, eligible=n_positive - int(used.sum()), selected=split_rows,
         changed=coverage_changed + partition_changed,
         mean_absolute_change=gain / max(1, validated), threshold=.10)

    eligible_entries = represented_entries = represented_rows = 0
    eligible_energy = represented_energy = 0.
    loss_root = loss_final = 0.
    root_finite = np.isfinite(root)
    for sl in tiles(rows.size, max(1, TILE // b)):
        rr = rows[sl]
        q, vv = y[rr], v[rr]
        observed = np.isfinite(q)
        eligible_entries += int(observed.sum())
        z = np.where(observed, q, 0.)
        eligible_energy += float(np.einsum('ij,ij->', z, z, dtype=np.float64))
        lab = retained_labels[sl]
        for j in ids:
            ix = np.flatnonzero(lab == j)
            if not ix.size:
                continue
            c = assignment_profiles[int(j)]
            support = root_finite & np.isfinite(c)
            (dr, df), nc = distances(q[ix], vv[ix], [root, c], support)
            good = nc >= minbin
            represented_rows += int(good.sum())
            represented_entries += int(nc[good].sum())
            loss_root += float(dr[good].sum(dtype=np.float64))
            loss_final += float(df[good].sum(dtype=np.float64))
            matched = ix[good]
            z = np.where(observed[matched] & support, q[matched], 0.)
            represented_energy += float(np.einsum('ij,ij->', z, z, dtype=np.float64))
    diag('intervention', 2, eligible=rows.size, selected=represented_rows,
         changed=coverage_changed + partition_changed,
         statistic_min=min(loss_root, loss_final), statistic_max=max(loss_root, loss_final))
    # The paired support ledger is distinct from the intervention schema.
    print('[candidate-comparison-support] ' + json.dumps({
        'eligible_rows': int(rows.size), 'represented_rows': represented_rows,
        'omitted_rows': int(rows.size) - represented_rows,
        'eligible_entries': eligible_entries, 'represented_entries': represented_entries,
        'omitted_entries': eligible_entries - represented_entries,
        'eligible_squared_log2_signal': eligible_energy,
        'represented_squared_log2_signal': represented_energy,
        'omitted_squared_log2_signal': max(0., eligible_energy - represented_energy),
        'one_group_loss_sum': loss_root, 'retained_loss_sum': loss_final,
        'one_group_assigned': int(one_assigned.sum()),
        'retained_assigned': int(retained_assigned.sum()), 'shared_assigned': int(shared.sum()),
        'assignment_coverage_changed': coverage_changed,
        'shared_partition_changed': partition_changed,
    }, allow_nan=False), file=sys.stderr)
    return labels, ids
    # Common-support losses, not a second history model. Losses are ordered as
    # min/max across the two models; signed gain is in statistic_median only
    # for ID 1's held-out comparison, not inferred from these ordered values.
    diag('intervention', 2, eligible=int(rows.size), selected=common_rows, changed=0,
         statistic_min=min(loss_one, loss_retained) / max(1, common_rows),
         statistic_median=.5 * (loss_one + loss_retained) / max(1, common_rows),
         statistic_max=max(loss_one, loss_retained) / max(1, common_rows),
         mean_absolute_change=abs(loss_one - loss_retained) / max(1, common_rows))
    return labels, ids.astype(np.int32, copy=False)


'''


YEDGES = np.linspace(-5., 3., 65)
YLEVELS = (YEDGES[1:] + YEDGES[:-1]) * .5
SLEVELS = np.geomspace(FLOOR, 1.3, 8)
STATES = np.arange(13, dtype=float)
SCALES = 2. ** np.linspace(-.5, .5, 5)


def history_runs(y, full, floor, rows, cuts, ledger=None):
    b = y.shape[1]
    mean = np.full(b, np.nan, np.float32)
    se = np.full(b, np.nan, np.float32)
    en = np.zeros(b, np.float64)
    n_all = np.zeros(b, np.int64)
    n_used = np.zeros(b, np.int64)
    tall = rows.size > TILE
    if tall:
        # Preserve the existing deterministic positional sample for the fit.
        rr_fit = rows[(np.arange(TILE - 1, dtype=np.int64) * rows.size) // (TILE - 1)]
    else:
        rr_fit = rows
    # Optional audit counts the entries removed by the sampling mask from
    # otherwise fully anchored support, on the same summarized bins.
    n_before_sample = np.zeros(b, np.int64) if tall and ledger is not None else None
    nh = max(3, (rr_fit.size + 7) // 8)
    # Each half must also support each bin independently.
    for sl in tiles(b, max(1, min(32, TILE // max(1, rows.size)))):
        q = y[rr_fit, sl]
        keep = full[rr_fit, sl] & np.isfinite(q)
        n_used[sl] = keep.sum(axis=0)
        q[~keep] = np.nan
        m = med(q, axis=0)
        h0, h1 = med(q[::2], axis=0), med(q[1::2], axis=0)
        dev = abs(h0 - h1)
        ok = (keep[::2].sum(axis=0) >= nh) & (keep[1::2].sum(axis=0) >= nh) & (dev <= np.maximum(.22, 2.5 * floor[sl]))
        mean[sl] = np.where(ok, m, np.nan)
        se[sl] = np.sqrt(floor[sl] ** 2 + (.5 * dev) ** 2)
        for cs in tiles(rows.size, max(1, TILE // (sl.stop - sl.start))):
            row = rows[cs]
            x = y[row, sl]
            finite = np.isfinite(x)
            n_all[sl] += finite.sum(axis=0)
            if n_before_sample is not None:
                n_before_sample[sl] += (finite & full[row, sl]).sum(axis=0)
            en[sl] += np.sum(np.square(np.where(finite, x, 0.), dtype=np.float64), axis=0)
    hist = np.zeros((64, 8), np.int64)
    represented = np.zeros(b, bool)
    saturated = False
    for a, c in zip(cuts[:-1], cuts[1:]):
        i = a
        while i < c:
            if not np.isfinite(mean[i]):
                i += 1
                continue
            j = i + 1
            while j < c and np.isfinite(mean[j]) and abs(mean[j] - mean[j-1]) <= max(.14, .55 * (se[j] + se[j-1])):
                j += 1
            # A one-bin spike is not a supported contiguous run.
            if j - i >= 2:
                block = mean[i:j]
                mid = np.median(block)
                z = float(np.mean(np.clip(block, mid - .22, mid + .22), dtype=np.float64))
                sd = float(np.sqrt(np.median(se[i:j]) ** 2 + (1.4826 * np.median(abs(block - mid))) ** 2))
                saturated |= z <= YEDGES[0] or z >= YEDGES[-1] or sd > SLEVELS[-1] or sd < SLEVELS[0] - 1e-6
                iz = int(np.clip(np.searchsorted(YEDGES, z, side='right') - 1, 0, 63))
                iu = int(np.argmin(abs(np.log(SLEVELS) - np.log(max(FLOOR, sd)))))
                hist[iz, iu] += 1
                represented[i:j] = True
            i = j
    used_energy = 0.
    picked = np.flatnonzero(represented)
    for cs in tiles(picked.size, 32):
        col = picked[cs]
        for sl in tiles(rr_fit.size, max(1, TILE // col.size)):
            ii = rr_fit[sl, None]
            x = y[ii, col]
            use = full[ii, col] & np.isfinite(x)
            used_energy += float(np.square(np.where(use, x, 0.), dtype=np.float64).sum())
    rep = int(n_used[represented].sum())
    if ledger is not None:
        ledger['sampled_members'] = int(rr_fit.size)
        ledger['sampling_delta'] = (int(n_before_sample[represented].sum()) - rep
                                    if n_before_sample is not None else 0)
    return hist, saturated, int(n_all.sum()), rep, float(en.sum()), used_energy


def history_probability(hist, saturated, audit=None):
    if hist.sum() < 3:
        return np.nan
    if saturated:
        return .5
    z = YLEVELS[:, None, None]
    sd = SLEVELS[None, :, None]
    score = []
    error = []
    edge = []
    is_ceiling = []
    alias_error = None
    for ancestor in (2., 4.):
        # Paired pseudocopy floors make the doubled alias exact, also at zero.
        epsilon = .05 * ancestor
        logprior = -.8 * abs(STATES - ancestor)
        logprior -= logsumexp(logprior)
        marg, sq, ceiling, alias = [], [], [], []
        for a in ancestor * SCALES:
            mu = np.log2((STATES + epsilon) / a)
            ss = ((z - mu) / sd) ** 2
            cell = logsumexp(-.5 * ss + logprior, axis=-1) - np.log(SLEVELS)[None, :] - .5 * np.log(2. * np.pi)
            marg.append(float((hist * cell).sum()))
            state = ss.argmin(axis=-1)
            sq.append(float((hist * ss.min(axis=-1)).sum()))
            ceiling.append(bool(np.any((state == 12) & (hist > 0))))
            if ancestor == 2.:
                doubled = np.log2((2. * STATES + 2. * epsilon) / (2. * a))
                ar = ((z[..., 0] - doubled[state]) / sd[..., 0]) ** 2
                alias.append(float((hist * ar).sum()))
        best = int(np.argmin(sq))
        score.append(float(logsumexp(marg) - np.log(5.)))
        error.append(float(np.sqrt(sq[best])))
        edge.append(best in (0, 4) or int(np.argmax(marg)) in (0, 4))
        is_ceiling.append(ceiling[best] or ceiling[int(np.argmax(marg))])
        if ancestor == 2.:
            alias_error = float(np.sqrt(min(alias)))
    if audit is not None:
        audit['alias_tested'] = 1
    qerr = .5 * (YEDGES[1] - YEDGES[0]) * np.sqrt(np.sum(hist / SLEVELS[None, :] ** 2))
    sigma_round = float(np.sqrt(SLEVELS[1] / SLEVELS[0]))
    tol = 2. * qerr + sigma_round
    if abs(error[0] - error[1]) <= tol:
        return .5
    win = int(error[1] < error[0])
    if any(edge) or any(is_ceiling):
        return .5
    if audit is not None:
        audit['alias_guard_reached'] = int(win == 0)
    guard = win == 0 and alias_error <= error[0] + tol
    if guard and audit is None:
        return .5
    # Evaluate the remaining unchanged checks for the local pre-guard audit.
    if (score[1] > score[0]) != bool(win) or error[win] > 2.5 * sigma_round * np.sqrt(hist.sum()):
        before_guard = .5
    else:
        before_guard = float(expit(score[1] - score[0]))
    if guard:
        audit['alias_change'] = abs(before_guard - .5)
        return .5
    return before_guard


def history_diagnostics(admitted, tested, reaches, changes, total_entries, summarized, sampling_delta):
    diag('branch_coverage', 16, eligible=admitted, selected=tested)
    diag('intervention', 16, eligible=admitted, selected=reaches,
         changed=sum(v > 0. for v in changes),
         mean_absolute_change=sum(changes) / max(1, reaches))
    diag('intervention', 17, eligible=total_entries, selected=summarized, changed=sampling_delta)


def histories(y, full, floor, labels, ids, used, cuts, audit=None):
    scores = np.full(ids.size, np.nan, np.float32)
    has_ref = bool(used.any())
    fitted = admitted = tested = reaches = total_entries = summarized = sampling_delta = 0
    changes = []
    for k, j in enumerate(ids):
        rows = np.flatnonzero(labels == j)
        ledger = {}
        hist, sat, total, rep, energy, re = history_runs(y, full, floor, rows, cuts, ledger)
        runs = int(hist.sum())
        in_fit = has_ref and runs >= 3 and not sat
        if has_ref:
            scores[k] = history_probability(hist, sat, ledger)
        finite_score = bool(np.isfinite(scores[k]))
        fitted += int(finite_score)
        admitted += int(in_fit)
        tested += ledger.get('alias_tested', 0)
        reaches += ledger.get('alias_guard_reached', 0)
        changes.append(ledger.get('alias_change', 0.))
        total_entries += total
        summarized += rep
        sampling_delta += ledger['sampling_delta']
        # Saturated fits can return finite .5 without admitting evidence.
        admitted_entries, admitted_energy = (rep, re) if in_fit else (0, 0.)
        if audit is not None:
            audit.append(dict(ledger, assigned_members=int(rows.size),
                              eligible_entries=total, eligible_energy=energy,
                              summarized_runs=runs, summarized_entries=rep, summarized_energy=re,
                              admitted=int(in_fit), admitted_entries=admitted_entries,
                              admitted_energy=admitted_energy, finite_score=int(finite_score),
                              finite_scored_entries=admitted_entries if finite_score else 0,
                              finite_scored_energy=admitted_energy if finite_score else 0.))
        diag('intervention', 8 + k, eligible=total, selected=admitted_entries, changed=0,
             statistic_min=admitted_energy, statistic_max=energy)
    diag('intervention', 3, eligible=int(ids.size), selected=fitted, changed=0)
    history_diagnostics(admitted, tested, reaches, changes, total_entries, summarized, sampling_delta)
    return scores


def morphology(z, s, out, call):
    av = z['image_available']
    if av.shape != () or av.dtype.kind != 'b':
        raise ValueError('invalid image availability')
    xy = z['coordinates']
    px = z['image_coordinates']
    imask = vector(z, 'image_mask', s, 'b')
    spatial = vector(z, 'spatial_valid_mask', s, 'b') if 'spatial_valid_mask' in z.files else None
    sections = vector(z, 'section_ids', s, 'SUiu')
    im = z['image_rgb']
    if (xy.shape != (s, 2) or px.shape != (s, 2) or xy.dtype.kind not in 'iuf' or px.dtype.kind not in 'iuf' or
            im.ndim != 3 or im.shape[2] != 3 or im.dtype != np.uint8):
        raise ValueError('invalid spatial or RGB arrays')
    changed = selected = eligible = 0
    amount = 0.
    if bool(av) and im.shape[0] and im.shape[1]:
        span_groups = defaultdict(list)
        for sl in tiles(s, ROW):
            p, x = px[sl], xy[sl]
            ok = (imask[sl] & np.isfinite(p).all(axis=1) & np.isfinite(x).all(axis=1) &
                  (p[:, 0] >= 0) & (p[:, 0] < im.shape[1]) & (p[:, 1] >= 0) & (p[:, 1] < im.shape[0]))
            if spatial is not None:
                ok &= spatial[sl]
            for r in np.flatnonzero(ok) + sl.start:
                span_groups[sections[r].item()].append(int(r))
        for members in span_groups.values():
            if len(members) < 4:
                continue
            members = np.asarray(members, np.intp)
            points = xy[members]
            lo, hi = np.percentile(points, [10, 90], axis=0)
            side = float(np.max(hi - lo)) / max(1., np.sqrt(members.size) / 2.)
            if not np.isfinite(side) or side <= 0.:
                continue
            grid = defaultdict(list)
            for r in members:
                x, yy = (int(t) for t in px[r])
                patch = im[max(0, yy-3):yy+4, max(0, x-3):x+4].astype(np.float32) / 255.
                color = patch.mean(axis=(0, 1))
                fg = float(color.mean())
                texture = float(np.std(patch.mean(axis=2)))
                if fg > .94 or fg < .04:
                    continue
                cell = (xy[r] - lo) / side
                if not np.isfinite(cell).all():
                    continue
                key = (int(np.floor(cell[0])), int(np.floor(cell[1])), int(fg / .13),
                       int((float(color[0] - color[1]) + 1.) / .12),
                       int((float(color[2] - color[1]) + 1.) / .12), int(texture / .07))
                grid[key].append(int(r))
            del points
            if not grid:
                continue
            b = out.shape[1]
            # Read all source values on a column tile before writing anything
            # on it; no image-updated value becomes a donor.
            keys = list(grid)
            lookup = {key: i for i, key in enumerate(keys)}
            for bs in tiles(b, max(1, min(64, TILE // len(keys)))):
                nb = bs.stop - bs.start
                sums = np.zeros((len(keys), nb), np.float64)
                nums = np.zeros((len(keys), nb), np.int32)
                for i, key in enumerate(keys):
                    rr = grid[key]
                    for sl in tiles(len(rr), max(1, TILE // nb)):
                        r = np.asarray(rr[sl], np.intp)
                        m = call[r, bs]
                        sums[i] += np.sum(out[r, bs], where=m, axis=0, dtype=np.float64)
                        nums[i] += m.sum(axis=0, dtype=np.int32)
                for key in keys:
                    x, yy, *feat = key
                    nearby = [lookup[(x + dx, yy + dy, *feat)] for dx in (-1, 0, 1) for dy in (-1, 0, 1)
                              if (x + dx, yy + dy, *feat) in lookup]
                    sx = sums[nearby].sum(axis=0)
                    nn = nums[nearby].sum(axis=0, dtype=np.int64)
                    rr = grid[key]
                    for sl in tiles(len(rr), max(1, TILE // nb)):
                        r = np.asarray(rr[sl], np.intp)
                        own = out[r, bs]
                        m = call[r, bs]
                        n = nn - m
                        target = (sx - np.where(m, own, 0.)) / np.maximum(n, 1)
                        agree = (abs(own - target) <= .22) & ~((own * target < 0) & (np.minimum(abs(own), abs(target)) > .07))
                        take = m & (n >= 3) & agree
                        wgt = np.where(take, .15 * n / (n + 5.), 0.)
                        new = ((1. - wgt) * own + wgt * target).astype(np.float32)
                        eligible += int(m.sum())
                        selected += int(take.sum())
                        changed += int(np.count_nonzero(own != new))
                        amount += float(abs(own - new).sum(dtype=np.float64))
                        out[r, bs] = new
    diag('intervention', 4, eligible=eligible, selected=selected, changed=changed,
         threshold=.22, mean_absolute_change=amount / max(1, changed))


def estimate(z, counts, mask, reference, axes):
    order, genes, ends, cuts = axes
    s = reference.size
    b = order.size
    d = depths(counts, mask, genes)
    library = positive_median(s, lambda sl: d[sl])
    used = np.zeros(s, bool)
    if library == 0.:
        partition_diagnostics(0, 0, 0, 0, 0, 0)
        diag('intervention', 3, eligible=0, selected=0, changed=0)
        history_diagnostics(0, 0, 0, [], 0, 0, 0)
        out = np.zeros((s, b), np.float32)
        call = np.zeros((s, b), bool)
        return out, call, np.full(s, -1, np.int32), np.zeros(0, np.int32), np.zeros(0, np.float32), used
    positive = np.flatnonzero(d > 0)
    factor = np.divide(library, d, out=np.zeros_like(d), where=d > 0)
    supplied = bool(reference.any())
    rows = np.flatnonzero(reference & (d > 0)) if supplied else positive
    del d
    pilot = cohort_pilot(counts, mask, factor)
    if rows.size:
        p_mu = fit_mu(counts, mask, factor, rows, pilot)[0] if supplied else pilot
        p, pv, _ = bin_evidence(counts, mask, factor, rows, genes, ends, p_mu)
        used[select_reference(p, pv, cuts, rows, supplied)] = True
        del p, pv, p_mu
    # Single frozen used-mask and corresponding shared normalized-count model.
    used.flags.writeable = False
    mu, anchored = fit_mu(counts, mask, factor, np.flatnonzero(used), pilot)
    y, var, full = bin_evidence(counts, mask, factor, np.arange(s), genes, ends, mu, anchored)
    del factor, mu, anchored, pilot
    floor = calibrate(y, var, full, used, positive)
    out, call = rna_output(y, var, floor, order, cuts)
    labels, ids = partition(y, var, floor, used, cuts, positive, ends)
    del var
    score = histories(y, full, floor, labels, ids, used, cuts)
    return out, call, labels, ids, score, used


def write_predictions(path, prediction, s, b, supplied):
    rel, call, lab, ids, score, used = prediction
    if (rel.shape != (s, b) or call.shape != (s, b) or rel.dtype.kind != 'f' or call.dtype.kind != 'b' or
            lab.shape != (s,) or lab.dtype.kind not in 'iu' or used.shape != (s,) or used.dtype.kind != 'b' or
            ids.ndim != 1 or ids.dtype.kind not in 'iu' or score.shape != ids.shape or score.dtype.kind != 'f'):
        raise ValueError('invalid output axes or dtypes')
    if np.any(np.isinf(score)) or np.any((score < 0) | (score > 1)) or (not used.any() and np.any(np.isfinite(score))):
        raise ValueError('invalid historical probability')
    n = np.zeros(ids.size, np.int64)
    for sl in tiles(s, max(1, TILE // b)):
        if np.any(call[sl] & ~np.isfinite(rel[sl])) or np.any(lab[sl] < -1) or np.any(used[sl] & (lab[sl] != -1)):
            raise ValueError('invalid CNA or clone output')
        if supplied is not None and np.any(used[sl] & ~supplied[sl]):
            raise ValueError('invalid supplied calibration output')
        found = lab[sl][lab[sl] >= 0]
        if found.size:
            ix = np.searchsorted(ids, found)
            if np.any(ix >= ids.size) or np.any(ids[ix] != found):
                raise ValueError('unmatched clone label')
            n += np.bincount(ix, minlength=ids.size)
    if np.any(n == 0) or np.any(ids < 0) or np.any(ids[1:] <= ids[:-1]):
        raise ValueError('invalid clone ID table')
    with open(path, 'wb') as f:
        np.savez_compressed(f, relative_cna=rel, callable_mask=call, clone_labels=lab,
                            wgd_clone_ids=ids, wgd_score=score, normal_reference_mask=used)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', required=True)
    ap.add_argument('--output', required=True)
    a = ap.parse_args(argv)
    try:
        with np.load(a.input, allow_pickle=False) as z:
            counts = z['counts']
            mask = z['count_mask']
            if (counts.ndim != 2 or min(counts.shape) < 1 or counts.dtype.kind not in 'iu' or
                    mask.shape != counts.shape or mask.dtype.kind != 'b'):
                raise ValueError('invalid RNA input axes or dtypes')
            s, g = counts.shape
            reference = vector(z, 'reference_mask', s, 'b')
            vector(z, 'spot_ids', s, 'SUiu')
            axes = genomic_axis(z, g)
            b = axes[0].size
            pred = estimate(z, counts, mask, reference, axes)
            del counts, mask, axes
            morphology(z, s, pred[0], pred[1])
        write_predictions(a.output, pred, s, b, reference if reference.any() else None)
    except (ValueError, TypeError, KeyError, OSError, AttributeError) as ex:
        print('candidate rejected input or output: ' + str(ex), file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
