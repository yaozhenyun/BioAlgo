#!/usr/bin/env python3
"""Reference-relative, host-bin CNA and conditional clone history inference."""
import argparse
import hashlib
import json
import sys
import warnings

import numpy as np
from scipy.spatial import cKDTree

LN2 = np.log(2.0)
TAU = 0.32
STATE = np.arange(9)
EMIT = np.log2(np.maximum(STATE, 0.25))
GRID = np.array([2., 4., 1., 1.5, 3., 6., 8.])
PENALTY = 1.0


def report(stage, mechanism, **fields):
    payload = dict(stage=stage, mechanism_id=mechanism, **fields)
    print('[bioalgo-diagnostic] ' + json.dumps(payload, allow_nan=False), file=sys.stderr)


def median(x, axis):
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='All-NaN slice encountered')
        return np.nanmedian(x, axis=axis)


def axis(d, key, length, kinds):
    a = d[key]
    if a.shape != (length,) or a.dtype.kind not in kinds:
        raise ValueError('invalid ' + key)
    if a.dtype.kind == 'f' and not np.isfinite(a).all():
        raise ValueError('nonfinite ' + key)
    return a


def unique_ids(d, key, size):
    a = axis(d, key, size, 'USiu')
    if np.unique(a).size != size or (a.dtype.kind in 'US' and np.any(np.char.str_len(a) == 0)):
        raise ValueError('invalid identifiers: ' + key)
    return a


def scope(chrom_lists, members):
    bins = np.concatenate(chrom_lists) if chrom_lists else np.empty(0, dtype=np.intp)
    spans, groups, segments, seg_chrom = [], [], [], []
    left = 0
    for ci, ix in enumerate(chrom_lists):
        right = left + ix.size
        groups.append(slice(left, right))
        for j in range(left, right, 4):
            segments.append(slice(j, min(j + 4, right)))
            seg_chrom.append(ci)
        left = right
    for b in bins:
        spans.append(members[b])
    return bins, spans, groups, segments, np.asarray(seg_chrom, dtype=np.intp)


def host(d, s, g):
    bi = d['bin_ids']
    if bi.ndim != 1:
        raise ValueError('bin_ids must be a vector')
    b = bi.size
    unique_ids(d, 'bin_ids', b)
    gi = unique_ids(d, 'gene_ids', g)
    si = unique_ids(d, 'spot_ids', s)
    sec = axis(d, 'section_ids', s, 'USiu')
    co = axis(d, 'chromosomes', g, 'USiu').astype(str)
    bc = axis(d, 'bin_chromosomes', b, 'USiu').astype(str)
    gs, ge = [axis(d, k, g, 'iuf') for k in ('starts', 'ends')]
    bs, be = [axis(d, k, b, 'iuf') for k in ('bin_starts', 'bin_ends')]
    idx = axis(d, 'gene_to_bin', g, 'iu')
    size = axis(d, 'bin_gene_counts', b, 'iu')
    if (np.any(idx < 0) or np.any(idx >= b) or np.any(gs > ge) or np.any(bs > be)
            or np.any(size < 1) or np.any(size > 25)):
        raise ValueError('invalid genomic intervals, bin size or membership')
    idx = idx.astype(np.intp, copy=False)
    obs_size = np.bincount(idx, minlength=b)
    if not np.array_equal(obs_size, size) or not np.array_equal(co, bc[idx]):
        raise ValueError('bin membership disagrees with host axes')
    order = np.lexsort((gi, idx))
    offsets = np.r_[0, np.cumsum(obs_size)]
    members = [order[offsets[j]:offsets[j+1]] for j in range(b)]
    if np.any(gs < bs[idx]) or np.any(ge > be[idx]):
        raise ValueError('gene interval lies outside its host bin')
    # First genomic member resolves tied bin intervals; ID is only a tie key.
    genomic = np.lexsort((gi, ge, gs, idx))
    head = genomic[offsets[:-1]]
    bo = np.lexsort((bi, gi[head], ge[head], gs[head], bs, bc))
    chrom_lists = []
    if b:
        chrom_lists = np.split(bo, np.flatnonzero(bc[bo][1:] != bc[bo][:-1]) + 1)
    return si, sec, scope(chrom_lists, members), scope(chrom_lists[::2], members), scope(chrom_lists[1::2], members)


def tiles(n, width):
    step = max(1, min(n, 262144 // max(1, width)))
    for i in range(0, n, step):
        yield slice(i, min(i + step, n))


def exposure(c, mask, sc, train):
    s, g = c.shape
    depth = np.zeros(s)
    if not sc[1]:
        return depth, 0., depth.copy()
    genes = np.concatenate(sc[1])
    for r in tiles(s, min(128, genes.size)):
        for j in range(0, genes.size, 128):
            col = genes[j:j+128]
            v = c[r, col]
            a = mask[r, col]
            if np.any(v < 0, where=a):
                raise ValueError('negative assayed count')
            depth[r] += np.sum(v, where=a, axis=1, dtype=np.float64)
    good = depth[train] > 0
    scale = float(np.median(depth[train][good])) if np.any(good) else 0.
    mult = np.divide(scale, depth, out=np.zeros_like(depth), where=depth > 0)
    return depth, scale, mult


def profile(c, mask, sc, exp, rows, fallback):
    depth, _, mult = exp
    rows = rows[depth[rows] > 0]
    fallback = fallback[depth[fallback] > 0]
    g = c.shape[1]
    mu = np.zeros(g)
    assayed = np.zeros(g, bool)
    backed = np.zeros(g, bool)
    if not sc[1]:
        return mu, assayed, backed
    genes = np.concatenate(sc[1])
    width = max(1, min(64, 262144 // max(1, rows.size, fallback.size)))
    for j in range(0, genes.size, width):
        col = genes[j:j+width]
        if rows.size:
            ok = mask[np.ix_(rows, col)]
            values = c[np.ix_(rows, col)] * mult[rows, None]
            values[~ok] = np.nan
            n = ok.sum(axis=0)
            fit = median(values, 0)
            mean = np.divide(np.nansum(values, axis=0), n, out=np.zeros(n.size), where=n > 0)
            fit = np.where(fit > 0, fit, mean)
            mu[col], assayed[col], backed[col] = fit, n > 0, fit > 0
        missing = col[~backed[col]]
        if missing.size and fallback.size:
            ok = mask[np.ix_(fallback, missing)]
            n = ok.sum(axis=0)
            total = np.sum(c[np.ix_(fallback, missing)] * mult[fallback, None], axis=0, where=ok)
            mu[missing] = np.divide(total, n, out=np.zeros(n.size), where=n > 0)
    return mu, assayed, backed


def project(c, mask, sc, exp, mu, backed, mode):
    depth, _, mult = exp
    s = c.shape[0]
    shape = (s, len(sc[1]))
    x = np.full(shape, np.nan, np.float32)
    shot = np.full(shape, -1. if mode == 'log' else 4., np.float32) if mode != 'rank' else None
    expected = np.zeros(shape, np.float32) if mode == 'cna' else None
    callable_ = np.zeros(shape, bool) if mode == 'cna' else None
    for j, col0 in enumerate(sc[1]):
        col = col0[backed[col0]] if mode == 'log' else col0
        if not col.size:
            continue
        for r in tiles(s, col.size):
            ok = mask[r, col]
            n = ok.sum(axis=1)
            if callable_ is not None:
                callable_[r, j] = (n > 0) & (depth[r] > 0)
            e = ok @ mu[col]
            a = np.sum(c[r, col], axis=1, where=ok, dtype=np.float64) * mult[r]
            keep = (mult[r] > 0) & (e > 0)
            if mode == 'cna':
                signal = 2. * (np.arcsinh(np.sqrt(a)) - np.arcsinh(np.sqrt(e))) / LN2
                pv = mult[r] / (LN2**2 * (e + 1.))
                expected[r, j] = np.where(keep, e, 0.)
            else:
                signal = np.log2((a + 1.) / (e + 1.))
                pv = mult[r] * e / (LN2**2 * (e + 1.)**2)
            if mode == 'log':
                # A single matched support mask governs the log center and fit.
                raw = np.divide(e, mult[r], out=np.zeros_like(e), where=mult[r] > 0)
                min_backed_members = min(3, col0.size)
                keep &= (raw >= 8.) & (n >= min_backed_members)
            x[r, j] = np.where(keep, signal, np.nan)
            if shot is not None:
                shot[r, j] = np.where(keep, pv, -1. if mode == 'log' else 4.)
    if shape[1]:
        for r in tiles(s, shape[1]):
            center = median(x[r], 1)
            x[r] -= np.where(np.isfinite(center), center, 0.)[:, None]
    return x, shot, expected, callable_


def dispersion(x, rows, base, shot=None):
    result = np.full(x.shape[1], np.nan)
    width = max(1, min(64, 262144 // max(1, rows.size)))
    for j in range(0, result.size, width):
        col = np.arange(j, min(j + width, result.size))
        if rows.size:
            idx = np.ix_(rows, col)
            a = x[idx]
            if shot is not None:
                a[shot[idx] < 0] = np.nan
            q = median(a, 0)
            sd = 1.4826 * median(np.abs(a - q), 0)
            result[col] = np.where(np.isfinite(a).sum(axis=0) >= 3, sd, np.nan)
    available = result[np.isfinite(result) & (result > 0)]
    pool = max(base, float(np.median(available))) if available.size else base
    return np.where(np.isfinite(result), np.maximum(base, result), pool)**2


def ranks(x, rows):
    score = np.full(rows.size, np.inf)
    if x.shape[1]:
        step = max(1, 262144 // x.shape[1])
        for i in range(0, rows.size, step):
            v = x[rows[i:i+step]]
            m = median(np.abs(v), 1)
            score[i:i+v.shape[0]] = np.where(np.isfinite(m), m, np.inf)
    return score


def pool_rank(c, mask, sc, exp, train, refs, supplied):
    positive = train[exp[0][train] > 0]
    if supplied:
        rr = positive[refs[positive]]
        if not rr.size:
            return rr, rr
        if rr.size < 4:
            return rr, rr[:0]
    else:
        rr = positive
    if not rr.size:
        return rr, rr
    mu, _, b = profile(c, mask, sc, exp, rr, positive)
    x, _, _, _ = project(c, mask, sc, exp, mu, b, 'rank')
    score = ranks(x, rr)
    order = np.argsort(score, kind='stable')
    if supplied:
        finite = score[np.isfinite(score)]
        if finite.size < 4:
            return rr, rr[:0]
        med = np.median(finite)
        limit = med + max(0.15, 3.5 * 1.4826 * np.median(np.abs(finite-med)))
        n_drop = min(rr.size//4, int((score > limit).sum()))
        return (rr[order[:-n_drop]], rr[order[-n_drop:]]) if n_drop else (rr, rr[:0])
    order = order[np.isfinite(score[order])]
    n = (3*order.size + 3)//4
    return rr[order[:n]], rr[order[n:]]


def segment(x, shot, var, sc):
    s = x.shape[0]
    z = np.zeros((s, len(sc[3])), np.float32)
    w = np.zeros_like(z)
    for j, block in enumerate(sc[3]):
        for r in tiles(s, block.stop-block.start):
            a = x[r, block]
            pv = shot[r, block]
            ok = np.isfinite(a) & (pv >= 0)
            weight = np.where(ok, 1./np.maximum(pv + var[block], 0.01), 0.)
            total = weight.sum(axis=1)
            num = np.sum(np.where(ok, a, 0.) * weight, axis=1)
            z[r, j] = np.divide(num, total, out=np.zeros_like(num), where=total > 0)
            # Adjacent bins need not be independent: mean precision, not sum.
            w[r, j] = total / (block.stop-block.start)
    return z, w


def log_segments(c, mask, sc, exp, calibration, train):
    mu, _, backed = profile(c, mask, sc, exp, calibration, train)
    x, pv, _, _ = project(c, mask, sc, exp, mu, backed, 'log')
    return segment(x, pv, dispersion(x, calibration, 0.10, pv), sc)


def template(z, w, rows, minimum):
    m = z.shape[1]
    sw, sz, num = np.zeros(m), np.zeros(m), np.zeros(m, np.int64)
    for part in tiles(rows.size, m):
        ids = rows[part]
        ww = w[ids]
        sw += ww.sum(axis=0, dtype=float)
        sz += np.sum(ww * z[ids], axis=0, dtype=float)
        num += (ww > 0).sum(axis=0)
    sw[num < minimum] = 0
    return np.divide(sz, sw, out=np.zeros_like(sz), where=sw > 0), sw


def subset_rows(z, w, rows):
    n = 0
    for part in tiles(rows.size, z.shape[1]):
        n += int(np.sum(np.any(w[rows[part]] > 0, axis=1)))
    return n


def corroborate_normal(c, mask, sc, exp, pool, alt, train):
    if pool.size < 3 or alt.size < 3 or exp[1] == 0.:
        return False
    z, w = log_segments(c, mask, sc, exp, pool, train)
    p, pw = template(z, w, pool, 3)
    a, aw = template(z, w, alt, 3)
    use = (pw > 0) & (aw > 0)
    if use.sum() < 2 or subset_rows(z, w, pool) < 3 or subset_rows(z, w, alt) < 3:
        return False
    delta = (a[use]-p[use])**2
    info = 1./(1./pw[use] + 1./aw[use])
    if np.mean(delta) < 0.14**2 or np.mean(delta * info) < 4.:
        return False
    # Check coherence in both fixed groups on shared segments, against the contrast.
    def residual(rows, t):
        num = den = 0.
        for part in tiles(rows.size, z.shape[1]):
            rr = rows[part]
            zz, ww = z[rr][:, use], w[rr][:, use]
            num += float(np.sum(ww * (zz-t[use])**2))
            den += float(ww.sum())
        return num / max(den, 1e-12)
    return max(residual(pool, p), residual(alt, a)) < float(np.mean(delta))


def select(c, mask, scopes, refs):
    full, ds, vs = scopes
    train = np.arange(c.shape[0])
    if np.any(refs):
        exp = exposure(c, mask, full, train)
        used, _ = pool_rank(c, mask, full, exp, train, refs, True)
        return exp, used, used if used.size else train
    de = exposure(c, mask, ds, train)
    pool, alt = pool_rank(c, mask, ds, de, train, refs, False)
    resolved = corroborate_normal(c, mask, ds, de, pool, alt, train)
    if resolved:
        ve = exposure(c, mask, vs, train)
        resolved = corroborate_normal(c, mask, vs, ve, pool, alt, train)
    exp = exposure(c, mask, full, train)
    if pool.size:
        pmu, _, pb = profile(c, mask, full, exp, pool, train)
        if not np.any(pb):
            pool = train[:0]
            resolved = False
        del pmu, pb
    return exp, pool if resolved else train[:0], pool if pool.size else train


def cna_migrate(c, mask, sc, exp, mu, backed, calibration):
    x, pv, expected, call = project(c, mask, sc, exp, mu, backed, 'cna')
    floor = dispersion(x, calibration, 0.08)
    support = expected > 0
    entries, own_sum = int(support.sum()), 0.
    for r in tiles(x.shape[0], x.shape[1]):
        v = pv[r]
        v += floor
        own = TAU**2/(TAU**2 + v)
        own_sum += float(np.sum(own, where=support[r]))
        np.multiply(x[r], own, out=x[r])
    del pv
    report('shrinkage', 0, entries=entries, entries_pulled=entries,
           mean_own_weight=own_sum/max(1, entries), tau=TAU)
    changed = 0
    delta = 0.
    for chrom in sc[2]:
        lo, hi = chrom.start, chrom.stop
        for r in tiles(x.shape[0], hi-lo):
            old = x[r, chrom].copy()
            valid = support[r, chrom]
            aim = np.where(valid, old, 0.)
            coeff = valid.astype(np.float32)
            for a, b in ((slice(1, None), slice(None, -1)), (slice(None, -1), slice(1, None))):
                available = valid[:, a] & valid[:, b]
                ww = np.where(available, 0.5 * np.exp(-np.abs(old[:, a]-old[:, b])/0.24), 0.)
                aim[:, a] += ww * np.where(available, old[:, b], 0.)
                coeff[:, a] += ww
            sm = np.divide(aim, coeff, out=np.zeros_like(aim), where=coeff > 0)
            mid = (hi-lo+1)//2
            for h in (slice(0, mid), slice(mid, hi-lo)):
                if h.stop-h.start < 2:
                    continue
                half = np.where(valid[:, h], sm[:, h], np.nan)
                target = median(half, 1)
                gap = target[:, None] - sm[:, h]
                pull = np.where(np.isfinite(gap) & valid[:, h] & (valid[:, h].sum(1)[:, None] >= 2),
                                0.25*np.exp(-np.abs(gap)/0.18), 0.)
                sm[:, h] += pull * np.where(np.isfinite(gap), gap, 0.)
            diff = np.where(valid, np.abs(sm-old), 0.)
            changed += int(np.count_nonzero(diff))
            delta += float(np.sum(diff, dtype=float))
            x[r, chrom] = sm
    report('intervention', 0, selected=entries, eligible=entries, changed=changed,
           mean_absolute_change=delta/max(entries, 1))
    for r in tiles(x.shape[0], x.shape[1]):
        e = expected[r].astype(np.float64)
        ok = support[r]
        t = np.maximum(np.arcsinh(np.sqrt(e)) + 0.5*LN2*x[r], 0.)
        f = np.minimum(0.25, e)
        fitted = np.maximum(np.sinh(t)**2, f)
        x[r] = np.log2(np.divide(fitted, e, out=np.ones_like(e), where=ok))
    del expected
    return x, call, support


def patch_features(d, s):
    available = d['image_available'] if 'image_available' in d.files else np.array(False)
    if available.shape != () or available.dtype != bool:
        raise ValueError('invalid image_available')
    feat = np.zeros((s, 12), np.float32)
    valid = np.zeros(s, bool)
    if not bool(available):
        return feat, valid
    im, xy = d['image_rgb'], d['image_coordinates']
    use = axis(d, 'image_mask', s, 'b')
    if im.ndim != 3 or im.shape[2] != 3 or im.dtype != np.uint8 or xy.shape != (s, 2) or xy.dtype.kind not in 'fiu':
        raise ValueError('invalid registered image arrays')
    h, w = im.shape[:2]
    for i in np.flatnonzero(use & np.all(np.isfinite(xy), axis=1)):
        px, py = xy[i]
        if not (0 <= px < w and 0 <= py < h):
            continue
        x, y = min(w-1, int(np.floor(px+0.5))), min(h-1, int(np.floor(py+0.5)))
        for k, rad in enumerate((4, 12)):
            patch = im[max(0,y-rad):y+rad+1, max(0,x-rad):x+rad+1]
            od = -np.log((1. + patch.astype(float))/256.)
            od = np.minimum(od, 3.) / 3.
            gray = od.mean(axis=2)
            gx = np.abs(np.diff(gray, axis=1))
            gy = np.abs(np.diff(gray, axis=0))
            feat[i, 6*k:6*k+6] = (*od.mean(axis=(0,1)), gray.std(),
                                         gx.mean() if gx.size else 0., gy.mean() if gy.size else 0.)
        valid[i] = True
    return feat, valid


def neighbors(xy, sec, valid):
    s = len(sec)
    table = np.full((s, 6), -1, np.intp)
    rows = np.flatnonzero(valid)
    if not rows.size:
        return table
    order = rows[np.argsort(sec[rows], kind='stable')]
    groups = np.split(order, np.flatnonzero(sec[order][1:] != sec[order][:-1])+1)
    for rr in groups:
        if rr.size < 2:
            continue
        coords = xy[rr].astype(float)
        points, inv = np.unique(coords, axis=0, return_inverse=True)
        order = np.argsort(inv, kind='stable')
        off = np.r_[0, np.cumsum(np.bincount(inv, minlength=len(points)))]
        tree = cKDTree(points)
        k = min(7, len(points))
        ds, ix = tree.query(points, k=np.arange(1, k+1))
        for a in range(len(points)):
            own = order[off[a]:off[a+1]]
            if own.size > 6:
                for i in own:
                    local = own[:7]
                    table[rr[i], :] = rr[local[local != i][:6]]
                continue
            hits = ix[a]
            if k < len(points):
                cutoff = np.nextafter(ds[a, -1], np.inf)
                hits = np.asarray(tree.query_ball_point(points[a], cutoff), dtype=np.intp)
            parts = [order[off[j]:min(off[j+1],off[j]+7)] for j in hits]
            hits_rows = np.concatenate(parts)
            diff = coords[hits_rows]-points[a]
            dd = np.einsum('ij,ij->i', diff, diff)
            hits_rows = hits_rows[np.lexsort((rr[hits_rows], dd))][:7]
            for i in own:
                local = hits_rows[hits_rows != i][:6]
                table[rr[i], :local.size] = rr[local]
    return table


def spatial(d, x, support, sec):
    s, b = x.shape
    if 'coordinates' in d.files:
        xy = d['coordinates']
        if xy.shape != (s, 2) or xy.dtype.kind not in 'fiu':
            raise ValueError('invalid coordinates')
        valid = axis(d, 'spatial_valid_mask', s, 'b') if 'spatial_valid_mask' in d.files else np.ones(s, bool)
        valid = valid & np.isfinite(xy).all(axis=1)
    else:
        xy = np.zeros((s, 2))
        valid = np.zeros(s, bool)
    tab = neighbors(xy, sec, valid)
    feat, patch = patch_features(d, s)
    report('branch_coverage', 1, selected=int(patch.sum()), eligible=s)
    out = x.copy()
    eligible = selected = changed = all_rows = all_changed = 0
    delta = all_delta = 0.
    for i in np.flatnonzero(tab[:, 0] >= 0):
        total, effect, rna_effect = np.zeros(b), np.zeros(b), np.zeros(b)
        n_edges = n_image = 0
        for j in tab[i]:
            if j < 0:
                continue
            ok = support[i] & support[j]
            if not np.any(ok):
                continue
            dd = x[j,ok].astype(float)-x[i,ok]
            rms = np.sqrt(np.mean(dd**2))
            if rms > 0.65:
                continue
            ww = np.exp(-(rms/0.35)**2)
            h = 1.
            if patch[i] and patch[j]:
                dist = np.mean((feat[i]-feat[j])**2)
                h = 0.25 + 0.75*np.exp(-dist/0.005)
            q = ww*h
            n_edges += 1
            n_image += int(q != ww)
            total[ok] += q
            effect[ok] += q*dd
            rna_effect[ok] += ww*dd
        # Algebraically own + pull*(target-own); weights <= 1 and degree <= 6.
        out[i] = x[i] + (0.15/6.)*effect
        rna = (x[i] + (0.15/6.)*rna_effect).astype(np.float32)
        actual = np.abs(out[i]-rna)
        overall = np.abs(out[i]-x[i])
        eligible += n_edges
        selected += n_image
        changed += int(np.any(actual > 0))
        delta += float(actual.sum(dtype=float))
        all_rows += int(n_edges > 0)
        all_changed += int(np.any(overall > 0))
        all_delta += float(overall.sum(dtype=float))
    report('branch_applied', 1, selected=selected, entries=eligible)
    report('intervention', 1, eligible=s, selected=min(int(patch.sum()), s), changed=changed,
           mean_absolute_change=delta/max(1, s*b))
    report('intervention', 2, eligible=s, selected=all_rows, changed=all_changed,
           mean_absolute_change=all_delta/max(1, s*b))
    return out


def features(z, w):
    s, m = z.shape
    if m <= 64:
        return z, w
    f, p = np.zeros((s, 64), np.float32), np.zeros((s, 64), np.float32)
    # Even coverage rather than selecting columns using held-out spots.
    edges = np.arange(65)*m//64
    for j in range(64):
        lo, hi = edges[j:j+2]
        for r in tiles(s, hi-lo):
            a, ww = z[r,lo:hi], w[r,lo:hi]
            sw = ww.sum(axis=1)
            f[r,j] = np.divide(np.sum(a*ww, axis=1), sw, out=np.zeros_like(sw), where=sw > 0)
            p[r,j] = sw/(hi-lo)
    return f, p


def pair_loss(z, w, ids, a, b, common):
    la, lb = np.full(ids.size, np.inf), np.full(ids.size, np.inf)
    for r in tiles(ids.size, z.shape[1]):
        zz, ww = z[ids[r]][:,common], w[ids[r]][:,common]
        den = ww.sum(axis=1)
        ok = ((ww > 0).sum(axis=1) >= 2) & (den > 0)
        aa = np.sum(ww*(zz-a[common])**2, axis=1)
        bb = np.sum(ww*(zz-b[common])**2, axis=1)
        la[r] = np.divide(aa, den, out=np.full_like(aa, np.inf), where=ok)
        lb[r] = np.divide(bb, den, out=np.full_like(bb, np.inf), where=ok)
    return la, lb


def train_split(z, w, tr, parent, pw):
    base, _ = pair_loss(z, w, tr, parent, parent, pw > 0)
    finite = np.flatnonzero(np.isfinite(base))
    if finite.size < 6:
        return None
    a = z[tr[finite[np.argmax(base[finite])]]].copy()
    wa = w[tr[finite[np.argmax(base[finite])]]]
    da, _ = pair_loss(z, w, tr, a, a, (wa > 0) & (pw > 0))
    options = np.flatnonzero(np.isfinite(da))
    if not options.size:
        return None
    j = tr[options[np.argmax(da[options])]]
    b, wb = z[j].copy(), w[j]
    old = None
    for _ in range(20):
        common = (wa > 0) & (wb > 0) & (pw > 0)
        la, lb = pair_loss(z, w, tr, a, b, common)
        label = np.where(np.isfinite(np.minimum(la,lb)), (lb < la).astype(int), -1)
        if old is not None and np.array_equal(label, old):
            break
        old = label
        if min(np.sum(label == 0), np.sum(label == 1)) < 3:
            return None
        a, wa = template(z,w,tr[label == 0],2)
        b, wb = template(z,w,tr[label == 1],2)
    return label, a, b, (wa > 0) & (wb > 0) & (pw > 0)


def confident(a, b):
    lo = np.minimum(a,b)
    gap = np.zeros_like(lo)
    both = np.isfinite(a) & np.isfinite(b)
    np.subtract(np.maximum(a,b), lo, out=gap, where=both)
    return both & (lo < 0.30**2) & (gap > np.maximum(0.0025, 0.18*lo))


def validate_split(z,w,tr,te,predicted,frozen):
    p, pw = template(z,w,tr[frozen >= 0],2)
    a, aw = template(z,w,tr[frozen == 0],2)
    b, bw = template(z,w,tr[frozen == 1],2)
    shared = (pw > 0) & (aw > 0) & (bw > 0)
    if shared.sum() < 2:
        return False, None
    info = 1./(1./aw[shared]+1./bw[shared])
    dd = (a[shared]-b[shared])**2
    if np.mean(dd*info) < 3. or np.mean(dd) < 0.09**2:
        return False, None
    gains = []
    for k, t in enumerate((a,b)):
        rows = te[predicted == k]
        la, lp = pair_loss(z,w,rows,t,p,shared)
        ok = np.isfinite(la) & np.isfinite(lp)
        if ok.sum() < 2:
            return False, None
        gains.append(float(np.mean(lp[ok]-la[ok])))
    gain = min(gains)
    return gain > 0.0015, gain


def round001_partition_control(c, mask, scopes, refs, used, ids, supported):
    s = c.shape[0]
    ds, vs = scopes[1:]
    labels = np.full(s, -1, np.int64)
    stats = [0, 0, []]
    if not used.size or s < 3 or not ds[1]:
        return labels, stats
    # Fixed observation-independent split of the opaque spot axis.
    key = [hashlib.blake2b(str(x).encode(), digest_size=8).digest() for x in ids]
    order = np.asarray(sorted(range(s), key=key.__getitem__), dtype=np.intp)
    te0, tr0 = np.sort(order[::3]), np.sort(np.concatenate((order[1::3], order[2::3])))
    de = exposure(c, mask, ds, tr0)
    cal, _ = pool_rank(c, mask, ds, de, tr0, refs, bool(refs.any()))
    if not cal.size:
        return labels, stats
    zd, wd = log_segments(c, mask, ds, de, cal, tr0)
    z, w = features(zd, wd)
    del zd, wd
    ve = exposure(c, mask, vs, tr0)
    vz, vw = log_segments(c, mask, vs, ve, cal, tr0)
    # In supplied mode declared calibration rows are not candidate daughters.
    # In withheld mode exclude only the provisional training pool here.
    allowed = (~refs if refs.any() else np.ones(s, bool)).copy()
    if not refs.any():
        allowed[cal] = False
    tr, te = tr0[allowed[tr0]], te0[allowed[te0]]
    # Keep only discovery-supported non-neutral profiles; held-out rows do not define criteria.
    def active(rows):
        ans = np.zeros(rows.size, bool)
        for r in tiles(rows.size, z.shape[1]):
            zz, ww = z[rows[r]], w[rows[r]]
            den = ww.sum(axis=1)
            e = np.sum(ww*zz**2, axis=1)
            ans[r] = ((ww > 0).sum(1) >= 2) & (e > 0.10**2 * den) & (e > 1.6*(ww > 0).sum(1))
        return rows[ans]
    tr, te = active(tr), active(te)
    if tr.size < 2 or tr.size+te.size < 3:
        return labels, stats
    queue, leaves = [(tr,te,tr,te)], []
    while queue:
        tr, te, final_tr, final_te = queue.pop(0)
        if len(leaves)+len(queue) >= 5 or tr.size < 6 or te.size < 4 or stats[0] >= 11:
            leaves.append(np.r_[final_tr,final_te])
            continue
        stats[0] += 1
        p,pw = template(z,w,tr,2)
        model = train_split(z,w,tr,p,pw)
        if model is None:
            leaves.append(np.r_[final_tr,final_te])
            continue
        frozen,a,b,common = model
        ta,tb = pair_loss(z,w,te,a,b,common)
        pred = np.where(confident(ta,tb),(tb<ta).astype(int),-1)
        accepted, gain = validate_split(vz,vw,tr,te,pred,frozen)
        if gain is not None:
            stats[2].append(gain)
        if not accepted:
            leaves.append(np.r_[final_tr,final_te])
            continue
        aa,bb = pair_loss(z,w,tr,a,b,common)
        keep_tr = confident(aa,bb) & np.isin(tr,final_tr)
        keep_te = np.isin(te,final_te)
        stats[1] += 1
        for k in (0,1):
            queue.append((tr[frozen==k],te[pred==k],tr[(frozen==k)&keep_tr],te[(pred==k)&keep_te]))
    final = supported.copy()
    final[used] = False
    k = 0
    for rows in leaves:
        rows = rows[final[rows]]
        if rows.size >= 3:
            labels[rows] = k
            k += 1
    return labels, stats


def pooled_blocks(c, mask, sc, full_exp, mu, backed, used):
    groups = sc[2]
    widths = np.array([a.stop-a.start for a in groups], dtype=np.intp)
    parts = np.zeros_like(widths)
    priority = np.argsort(-widths, kind='stable')[:64]
    parts[priority] = 1
    limit = min(64, int(widths.sum()))
    for j in priority:
        if parts.sum() == limit:
            break
        if widths[j] >= 2:
            parts[j] += 1
    for _ in range(limit-int(parts.sum())):
        gain = np.divide(widths, parts, out=np.zeros(parts.size), where=(parts>0)&(parts<widths))
        parts[np.argmax(gain)] += 1
    blocks, chrom = [], []
    for j, n in enumerate(parts):
        if n:
            cuts = groups[j].start + np.arange(n+1)*widths[j]//n
            blocks.extend(slice(a,b) for a,b in zip(cuts[:-1],cuts[1:]))
            chrom.extend([j]*n)
    depth, _, _ = exposure(c, mask, sc, used)
    ref = used[(depth[used]>0) & (full_exp[0][used]>0)]
    frac = float(np.median(depth[ref]/full_exp[0][ref])) if ref.size else 0.
    scale = full_exp[1]*frac
    mult = np.divide(scale, depth, out=np.zeros_like(depth), where=depth>0)
    x, pv, _, _ = project(c, mask, sc, (depth,scale,mult), mu, backed, 'log')
    block_scope = (None,None,None,blocks)
    z,w = segment(x, pv, dispersion(x, ref, 0.10, pv), block_scope)
    return z,w,np.asarray(chrom,dtype=np.intp)


def pooled_assign(z,w,rows,centers,common,margin=None):
    labels = np.full(rows.size,-1,np.intp)
    if np.count_nonzero(common)<2:
        return labels
    for r in tiles(rows.size,z.shape[1]):
        a = z[rows[r]].astype(float)
        q = w[rows[r]] * common
        n = (q>0).sum(axis=1)
        loss = np.stack([np.sum(q*(a-t)**2,axis=1) for t in centers],axis=1)
        loss /= np.maximum(n,1)[:,None]
        k = np.argmin(loss,axis=1)
        ok = (n>=2) & np.isfinite(loss[np.arange(k.size),k])
        if margin is not None:
            ordered = np.partition(loss,1,axis=1)
            ok &= ordered[:,1]-ordered[:,0]>margin
        labels[r] = np.where(ok,k,-1)
    return labels


def pooled_center(z,w,rows,common):
    # WLS centroid for average per-row standardized loss on common blocks.
    num, den = np.zeros(z.shape[1]), np.zeros(z.shape[1])
    count = np.zeros(z.shape[1],np.intp)
    for r in tiles(rows.size,z.shape[1]):
        q = w[rows[r]].astype(float)
        n = ((q>0)&common).sum(axis=1)
        q *= np.divide(1.,n,out=np.zeros(n.size),where=n>=2)[:,None]
        num += (q*z[rows[r]]).sum(axis=0)
        den += q.sum(axis=0)
        count += (q>0).sum(axis=0)
    good = common & (count>=3)
    return np.divide(num,den,out=np.zeros_like(num),where=good), good


def pooled_fit(z,w,tr,seeds,common):
    centers = [np.zeros(z.shape[1]), *seeds]
    prior = None
    for _ in range(8):
        lab = pooled_assign(z,w,tr,centers,common)
        fitted = [pooled_center(z,w,tr[lab==j],common) for j in range(1,len(centers))]
        support = common.copy()
        for _, seen in fitted:
            support &= seen
        if support.sum()<2:
            return None
        centers = [centers[0], *(a for a,_ in fitted)]
        if prior is not None and np.array_equal(prior,lab) and np.array_equal(support,common):
            break
        prior, common = lab, support
    return centers,common


def pooled_seed(z,w,rows,center,common):
    # Initialize with pooled row halves, not an individual extreme spot.
    m = z.shape[1]
    energy, n = np.zeros(m), np.zeros(m,np.intp)
    for r in tiles(rows.size,m):
        a,q = z[rows[r]].astype(float),w[rows[r]]
        energy += (q*(a-center)**2).sum(axis=0)
        n += (q>0).sum(axis=0)
    var = np.divide(energy,n,out=np.full(m,-1.),where=common & (n>=6))
    j = int(np.argmax(var))
    if var[j]<=0:
        return None
    ix = rows[w[rows,j]>0]
    ix = ix[np.argsort(z[ix,j],kind='stable')]
    halves = np.split(ix,[ix.size//2])
    fitted = [pooled_center(z,w,h,common) for h in halves]
    matched = fitted[0][1] & fitted[1][1]
    if matched.sum()<2:
        return None
    return [a for a,_ in fitted], matched


def pooled_validate(z,w,chrom,tr,te,parent):
    child, support = template(z,w,tr,3)
    if parent is None:
        collapsed = np.zeros_like(child)
        common = support>0
    else:
        collapsed, pw = template(z,w,parent,3)
        common = (support>0) & (pw>0)
    sums = np.zeros(2)
    held_sum,held_w,held_n = np.zeros_like(child),np.zeros_like(child),np.zeros(child.size,np.intp)
    scored = 0
    for r in tiles(te.size,child.size):
        yy = z[te[r]].astype(float)
        ww = w[te[r]] * common
        count = (ww>0).sum(axis=1)
        keep = count>=2
        scored += int(keep.sum())
        ww,yy = ww[keep],yy[keep]
        err = (yy-child)**2
        for j,t in enumerate((0.,collapsed)):
            sums[j] += np.sum(np.sum(ww*((yy-t)**2-err),axis=1)/count[keep])
        held_sum += (ww*yy).sum(axis=0)
        held_w += ww.sum(axis=0)
        held_n += (ww>0).sum(axis=0)
    if scored<2:
        return False,None
    held = np.divide(held_sum,held_w,out=np.zeros_like(held_sum),where=held_w>0)
    sign = np.sign(child)
    replicated = common & (held_n>=2) & (sign*held>0) & (np.abs(child)*np.sqrt(support)>=1.) & (np.abs(held)*np.sqrt(held_w)>=1.)
    run = replicated[:-1] & replicated[1:] & (sign[:-1]==sign[1:]) & (chrom[:-1]==chrom[1:])
    gain = float(min(sums)/scored)
    return bool(np.any(run) and gain>0.), gain


def partition(c,mask,scopes,refs,used,ids,supported,exp,mu,backed):
    s = c.shape[0]
    ds, vs = scopes[1:]
    labels = np.full(s,-1,np.int64)
    collapsed = labels.copy()
    # Base eligibility, discovery-scored rows, provisional root rows,
    # validation attempts, retained leaves, available validation margins.
    stats = [0,0,0,0,0,[]]
    if not used.size:
        return labels,collapsed,stats
    allowed = supported & ~refs & (exp[0]>0)
    allowed[used] = False
    stats[0] = int(allowed.sum())
    if not stats[0] or not ds[1]:
        return labels,collapsed,stats
    key = [hashlib.blake2b(str(x).encode(),digest_size=8).digest() for x in ids]
    order = np.asarray(sorted(range(s),key=key.__getitem__),dtype=np.intp)
    te0,tr0 = np.sort(order[::3]),np.sort(np.r_[order[1::3],order[2::3]])
    z,w,_ = pooled_blocks(c,mask,ds,exp,mu,backed,used)
    rr = np.flatnonzero(allowed)
    allowed[rr] = pooled_assign(z,w,rr,[np.zeros(z.shape[1])],np.ones(z.shape[1],bool))==0
    tr,te = tr0[allowed[tr0]],te0[allowed[te0]]
    stats[1] = int(tr.size+te.size)
    if tr.size<6 or te.size<2 or not vs[1]:
        return labels,collapsed,stats
    p,pw = template(z,w,tr,3)
    common = pw>0
    seed = pooled_seed(z,w,tr,np.zeros_like(p),common) if common.any() else None
    if seed is not None:
        halves,both = seed
        j = int(np.argmax([np.sum(pw[both]*h[both]**2) for h in halves]))
        start,common = halves[j],both
    else:
        start = p
    root = pooled_fit(z,w,tr,[start],common)
    if root is None:
        return labels,collapsed,stats
    centers,common = root
    gap = 0.05
    rt = tr[pooled_assign(z,w,tr,centers,common,gap)==1]
    re = te[pooled_assign(z,w,te,centers,common,gap)==1]
    stats[2] = int(rt.size+re.size)
    if rt.size<3 or re.size<2:
        return labels,collapsed,stats
    vz,vw,chrom = pooled_blocks(c,mask,vs,exp,mu,backed,used)

    def check(a,b,parent):
        if a.size<3 or b.size<2:
            return False
        stats[3] += 1
        ok,gain = pooled_validate(vz,vw,chrom,a,b,parent)
        if gain is not None:
            stats[5].append(gain)
        return ok

    if not check(rt,re,None):
        return labels,collapsed,stats
    collapsed[rt] = collapsed[re] = 0
    leaves = [(rt,re)]
    tried = set()
    for _ in range(5):
        available = [j for j,(a,b) in enumerate(leaves) if j not in tried and a.size>=6 and b.size>=4]
        if not available:
            break
        j = max(available,key=lambda k: leaves[k][0].size)
        a,b = leaves[j]
        parent,weight = template(z,w,a,3)
        seed = pooled_seed(z,w,a,parent,weight>0) if np.count_nonzero(weight)>=2 else None
        if seed is None:
            tried.add(j)
            continue
        model = pooled_fit(z,w,a,*seed)
        if model is None:
            tried.add(j)
            continue
        centers,support = model
        aa = pooled_assign(z,w,a,centers,support,gap)
        bb = pooled_assign(z,w,b,centers,support,gap)
        children = [(a[aa==k],b[bb==k]) for k in (1,2)]
        verified = [check(t,e,a) for t,e in children]
        if all(verified):
            leaves[j] = children[0]
            leaves.append(children[1])
        else:
            tried.add(j)
    for j,(a,b) in enumerate(leaves):
        labels[a] = labels[b] = j
    stats[4] = len(leaves)
    return labels,collapsed,stats


def edge(cost, multiplier):
    # min_c cost(c) + lambda * |c - m*t|, exact for all trunk states t.
    ramp = PENALTY*STATE
    left = np.minimum.accumulate(cost-ramp, axis=1)+ramp
    right = np.minimum.accumulate((cost+ramp)[:,::-1], axis=1)[:,::-1]-ramp
    both = np.minimum(left,right)
    target = multiplier*STATE
    return both[:,np.minimum(target,8)] + PENALTY*np.maximum(target-8,0)


def histories(k):
    if k == 1:
        return [(1, (1,)), (2, (1,))]
    return [(1, (1,)*k), (2, (1,)*k)] + [(1, tuple(2 if j == h else 1 for j in range(k))) for h in range(k)]


def scales(y, w):
    # Seven independent emission-only grid choices, then common competitors.
    k = len(y)
    choices = np.zeros((len(GRID), k))
    for j, a in enumerate(GRID):
        for i in range(k):
            err = (y[i,:,None]-(EMIT-np.log2(a)))**2
            choices[j,i] = np.dot(w[i],err.min(axis=1))
    a = GRID[np.argmin(choices, axis=0)]
    return [a,a*0.5,a*2.,np.full(k,2.),np.full(k,4.)]


def fit_histories(y,w,vectors):
    k,m = y.shape
    hh = histories(k)
    best = np.full(len(hh),np.inf)
    chosen = np.zeros(len(hh), np.intp)
    for vi, a in enumerate(vectors):
        fits = []
        leaves = []
        for i in range(k):
            f = w[i,:,None]*(y[i,:,None]-(EMIT-np.log2(a[i])))**2
            fits.append(f)
            if k > 1:
                leaves.append((edge(f,1),edge(f,2)))
        if k > 1:
            common = np.zeros((m,9))
            for pair in leaves:
                common += pair[0]
        for hi,(root,branches) in enumerate(hh):
            cost = PENALTY*np.abs(STATE-2*root)
            if k == 1:
                t = fits[0]+cost
            else:
                t = common+cost
                if hi >= 2:
                    change = hi-2
                    t += leaves[change][1]-leaves[change][0]
            value = float(t.min(axis=1).sum())
            if value < best[hi]:
                best[hi], chosen[hi] = value, vi
    return best, chosen


def penalized_solution(y, w, a, history):
    k,m = y.shape
    root,branches = history
    base = PENALTY*np.abs(STATE-2*root)
    total = np.broadcast_to(base,(m,9)).copy()
    local = []
    for i in range(k):
        f = w[i,:,None]*(y[i,:,None]-(EMIT-np.log2(a[i])))**2
        local.append(f)
        total += f if k==1 else edge(f,branches[i])
    t = total.argmin(1)
    ss = np.empty((k,m), np.intp)
    for i in range(k):
        ss[i] = t if k==1 else np.argmin(local[i]+PENALTY*np.abs(STATE[None,:]-branches[i]*t[:,None]),axis=1)
    return EMIT[ss]-np.log2(a)[:,None], ss


def compare(y,w,vectors):
    k,m = y.shape
    hh = histories(k)
    cost, choice = fit_histories(y,w,vectors)
    margins = np.zeros(k)
    emission = np.zeros(k)
    decisive = np.zeros(k,bool)
    for i in range(k):
        yes = [j for j,(r,bb) in enumerate(hh) if r == 2 or bb[i] == 2]
        no = [j for j in range(len(hh)) if j not in yes]
        h0 = min(no,key=lambda j:cost[j])
        h1 = min(yes,key=lambda j:cost[j])
        margins[i] = (cost[h0]-cost[h1])/max(1,k*m)
        a0,a1 = vectors[choice[h0]],vectors[choice[h1]]
        f0,s0 = penalized_solution(y,w,a0,hh[h0])
        f1,s1 = penalized_solution(y,w,a1,hh[h1])
        interior = (s0[i]>0)&(s1[i]>0)&(s0[i]<8)&(s1[i]<8)
        if interior.sum() >= 2:
            g0,g1,obs = f0[i,interior],f1[i,interior],y[i,interior]
            ww = w[i,interior]
            # A constant offset is scale-equivalent. Require variation and
            # emission gain away from the cap and zero convention.
            dif = g0-g1
            spread = np.average((dif-np.average(dif,weights=ww))**2,weights=ww)
            emission[i] = np.average((obs-g0)**2-(obs-g1)**2,weights=ww)
            decisive[i] = spread > 0.025**2 and abs(emission[i]) > 0.0005 and margins[i]*emission[i] > 0
    return margins, decisive


def score_history(z,w,labels,chrom):
    assigned = labels >= 0
    ids = np.unique(labels[assigned])
    score = np.full(ids.size,np.nan)
    k,m = ids.size,z.shape[1]
    y = np.zeros((k,m))
    pw = np.zeros_like(y)
    for i,h in enumerate(ids):
        rows = np.flatnonzero(labels == h)
        a, weight = template(z,w,rows,3)
        y[i],pw[i] = a,np.minimum(weight,100.)
    energy = pw*y**2
    eligible = pw > 0
    usable = np.flatnonzero(eligible.sum(axis=1) >= 2)
    used = np.zeros_like(eligible)
    fitted = 0
    margins_out = []
    if usable.size:
        shared = np.all(eligible[usable],axis=0)
        if shared.sum() >= 2:
            u = y[usable][:,shared]
            q = pw[usable][:,shared]
            used[np.ix_(usable,np.flatnonzero(shared))] = True
            h = chrom[shared]
            margins, ok = compare(u,q,scales(u,q))
            fitted = int(usable.size)
            margins_out = [float(a) for a in margins]
            stable = ok.copy()
            for parity in (0,1):
                test = h % 2 == parity
                if min(test.sum(),(~test).sum()) < 2:
                    stable[:] = False
                    break
                ms, ds = compare(u[:,test],q[:,test],scales(u[:,~test],q[:,~test]))
                stable &= ds & (ms*margins > 0)
            fraction = q.sum(axis=1)/pw[usable].sum(axis=1)
            score[usable] = 0.5 + np.where(stable,0.42*fraction*np.tanh(margins/0.75),0.)
    totals = (pw.sum(1),energy.sum(1),(pw*used).sum(1),(energy*used).sum(1))
    return ids, score, fitted, int(eligible.sum()), int(used.sum()), totals, margins_out


def history_diagnostic(h, ident):
    ids,score,k,eligible,selected,totals,margins = h
    vals = dict(selected=k, eligible=int(ids.size), changed=int(np.sum(np.isfinite(score)&(score!=0.5))))
    if margins:
        vals.update(statistic_min=min(margins), statistic_median=float(np.median(margins)), statistic_max=max(margins),
                    mean_absolute_change=float(np.abs(score[np.isfinite(score)]-0.5).sum()/max(1,ids.size)))
    report('intervention',ident,**vals)
    ew,ee,fw,fe = totals
    weight_fraction = np.divide(fw,ew,out=np.zeros_like(fw),where=ew>0)
    report('branch_applied',ident,selected=selected,entries=eligible,
           mean_own_weight=float(fw.sum()/max(1e-12,ew.sum())),
           scale_mean=float(fe.sum()/max(1e-12,ee.sum())),
           scale_min=float(weight_fraction.min()) if weight_fraction.size else 0.)


def estimate_relative_cna(d):
    c,mask = d['counts'],d['count_mask']
    if c.ndim != 2 or c.dtype.kind not in 'iu' or mask.shape != c.shape or mask.dtype != bool:
        raise ValueError('counts and assayed mask axes/dtypes disagree')
    s,g = c.shape
    ids,sec,full,ds,vs = host(d,s,g)
    scopes = full,ds,vs
    b = len(full[0])
    refs = axis(d,'reference_mask',s,'b')
    exp,used,cal = select(c,mask,scopes,refs)
    normals = np.zeros(s,bool)
    normals[used] = True
    mu,assayed,backed = profile(c,mask,full,exp,cal,np.arange(s))
    report('branch_coverage',3,selected=int(used.size),eligible=s)
    report('baseline',3,reference_count=int(used.size),genes=g,median=float(np.median(mu)) if g else 0.,
           zero_genes=int(np.count_nonzero(mu==0)))
    assert np.all(~backed | assayed)
    x,call,support = cna_migrate(c,mask,full,exp,mu,backed,cal)
    cx = spatial(d,x,support,sec)
    del x,support
    labels = np.full(s,-1,np.int64)
    collapsed = labels.copy()
    stats = [0,0,0,0,0,[]]
    if used.size:
        l,pv,_,_ = project(c,mask,full,exp,mu,backed,'log')
        z,w = segment(l,pv,dispersion(l,used,0.10,pv),full)
        del l,pv
        supported = np.zeros(s,bool)
        for r in tiles(s,w.shape[1]):
            supported[r] = (w[r]>0).sum(axis=1) >= 2
        # Release the full segment grid while simultaneously building two local folds.
        del z,w
        labels,collapsed,stats = partition(c,mask,scopes,refs,used,ids,supported,exp,mu,backed)
        if np.any(labels >= 0) or np.any(collapsed >= 0):
            l,pv,_,_ = project(c,mask,full,exp,mu,backed,'log')
            z,w = segment(l,pv,dispersion(l,used,0.10,pv),full)
            del l,pv
        else:
            z=w=np.zeros((s,0),dtype=np.float32)
    else:
        z=w=np.zeros((s,0),dtype=np.float32)
    assigned = int(np.sum(labels >= 0))
    gains = {}
    if stats[5]:
        gains = dict(statistic_min=min(stats[5]),statistic_median=float(np.median(stats[5])),statistic_max=max(stats[5]),threshold=0.)
    report('branch_coverage',4,selected=stats[1],eligible=stats[0])
    report('intervention',4,selected=stats[2],eligible=stats[1],changed=assigned,**gains)
    report('branch_applied',4,selected=stats[4],entries=stats[3])
    split = score_history(z,w,labels,full[4])
    collapse = score_history(z,w,collapsed,full[4])
    del z,w
    history_diagnostic(split,5)
    history_diagnostic(collapse,6)
    clone_ids,scores = split[:2]
    rel = np.empty((s,b),np.float32)
    callable_ = np.empty((s,b),bool)
    for j,original in enumerate(full[0]):
        rel[:,original] = cx[:,j]
        callable_[:,original] = call[:,j]
    return rel,callable_,normals,labels,clone_ids,scores


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--input',required=True)
    parser.add_argument('--output',required=True)
    args = parser.parse_args(argv)
    try:
        with np.load(args.input,allow_pickle=False) as d:
            rel,call,normals,labels,clone_ids,score = estimate_relative_cna(d)
        for r in tiles(rel.shape[0], rel.shape[1]):
            if not np.isfinite(rel[r]).all():
                raise ValueError('nonfinite CNA output')
        if (call.shape != rel.shape or normals.shape != labels.shape or labels.size != rel.shape[0]
                or np.any(labels[normals] != -1) or clone_ids.shape != score.shape
                or not np.array_equal(clone_ids,np.unique(labels[labels>=0]))
                or np.any(np.isinf(score) | (score<0) | (score>1))):
            raise ValueError('invalid output axes or values')
        np.savez_compressed(args.output,relative_cna=rel,callable_mask=call,normal_reference_mask=normals,
                            clone_labels=labels,wgd_clone_ids=clone_ids,wgd_score=score)
    except (ValueError,KeyError,TypeError,OSError) as exc:
        print(f'candidate rejected input or output: {exc}',file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
