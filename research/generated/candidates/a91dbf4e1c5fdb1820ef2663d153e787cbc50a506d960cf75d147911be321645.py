#!/usr/bin/env python3
"""Host-bin RNA CNA, replicated CNA partitions, and relative history fits."""
import argparse
import json
import sys
import warnings

import numpy as np
from scipy.spatial import cKDTree

P = 0.5
TAU = 0.32
FLOOR = 0.08
MAX_GROUPS = 8
MIN_ROWS = 6


def report(stage, ident, **fields):
    obj = {'stage': stage, 'mechanism_id': ident}
    obj.update({k: int(v) if isinstance(v, (int, np.integer)) else float(v)
                for k, v in fields.items() if v is not None and np.isfinite(v)})
    print('[bioalgo-diagnostic] ' + json.dumps(obj, allow_nan=False))


def median(x, axis=None):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmedian(x, axis=axis)


def require(ok, why):
    if not ok:
        raise ValueError(why)


def vector(x, n, kinds, name):
    require(x.shape == (n,) and x.dtype.kind in kinds, name)
    return x


def spans(a):
    cut = np.r_[0, np.flatnonzero(a[1:] != a[:-1]) + 1, a.size]
    return [(int(l), int(r)) for l, r in zip(cut[:-1], cut[1:]) if l < r]


def load_axes(d, s, g):
    bid = d['bin_ids']
    b = bid.size
    vector(bid, b, 'iUSu', 'bin_ids')
    gid = vector(d['gene_ids'], g, 'iUSu', 'gene_ids')
    require(np.unique(bid).size == b and np.unique(gid).size == g, 'duplicate IDs')
    mapping = vector(d['gene_to_bin'], g, 'iu', 'gene_to_bin')
    require(np.all(mapping >= 0) and np.all(mapping < b), 'gene_to_bin bounds')
    mapping = mapping.astype(np.intp, copy=False)
    bc = vector(d['bin_chromosomes'], b, 'iUSu', 'bin_chromosomes').astype(str)
    gc = vector(d['chromosomes'], g, 'iUSu', 'chromosomes').astype(str)
    require(np.array_equal(bc[mapping], gc), 'chromosome membership mismatch')
    ng = vector(d['bin_gene_counts'], b, 'iu', 'bin_gene_counts')
    require(np.array_equal(np.bincount(mapping, minlength=b), ng) and
            np.all(ng > 0) and np.all(ng <= 25), 'bin member counts')
    bl = vector(d['bin_starts'], b, 'fiu', 'bin_starts')
    br = vector(d['bin_ends'], b, 'fiu', 'bin_ends')
    gl = vector(d['starts'], g, 'fiu', 'starts')
    gr = vector(d['ends'], g, 'fiu', 'ends')
    for l, r in ((bl, br), (gl, gr)):
        require(np.isfinite(l).all() and np.isfinite(r).all() and np.all(l <= r), 'genomic intervals')
    require(np.all(bl[mapping] <= gl) and np.all(gr <= br[mapping]), 'bin interval containment')
    chrom = spans(bc)
    require(len(chrom) == np.unique(bc).size and all(
        np.all(bl[l+1:r] >= bl[l:r-1]) for l, r in chrom), 'bin axis order')
    sid = vector(d['spot_ids'], s, 'iUSu', 'spot_ids')
    sec = vector(d['section_ids'], s, 'iUSu', 'section_ids')
    order = np.lexsort((gid, mapping))
    edges = np.r_[0, np.cumsum(ng, dtype=np.intp)]
    return b, chrom, order, edges, sid, sec


def depth_mean(c, m, order):
    s, g = c.shape
    dep = np.zeros(s, dtype=np.float64)
    for i in range(0, s, 128):
        cc, mm = c[i:i+128], m[i:i+128]
        total = np.zeros(len(cc), dtype=np.float64)
        n = np.zeros(len(cc), dtype=np.int64)
        for j in range(0, g, 256):
            col = order[j:j+256]
            x, a = cc[:, col], mm[:, col]
            require(np.all(x >= 0), 'counts must be nonnegative')
            total += np.sum(x, axis=1, where=a, dtype=np.float64)
            n += a.sum(axis=1)
        dep[i:i+len(cc)] = total / np.maximum(n, 1)
    return dep


def gene_profile(c, m, rows, scale, fallback=None):
    g = c.shape[1]
    mu = np.zeros(g, dtype=np.float64)
    sup = np.zeros(g, dtype=bool)
    if rows.size:
        # At most about 2^18 entries per median block (or one gene).
        width = max(1, min(128, 262144 // rows.size))
        for l in range(0, g, width):
            rr = min(g, l + width)
            x = c[rows, l:rr].astype(np.float64)
            x *= scale[rows, None]
            a = m[rows, l:rr]
            x[~a] = np.nan
            sup[l:rr] = a.any(axis=0)
            z = median(x, axis=0)
            fill = 0.0 if fallback is None else fallback[l:rr]
            mu[l:rr] = np.where(sup[l:rr], z, fill)
    elif fallback is not None:
        mu[:] = fallback
    return mu, sup


def aggregate(c, m, rows, scale, mu, sup, order, edges, r, variance=None, fit=None):
    b = edges.size - 1
    for i in range(0, rows.size, 128):
        ix = rows[i:i+128]
        f = scale[ix, None]
        for l in range(0, b, 64):
            h = min(l + 64, b)
            col = order[edges[l]:edges[h]]
            start = edges[l:h] - edges[l]
            mask = m[np.ix_(ix, col)]
            x = c[np.ix_(ix, col)].astype(np.float64)
            x[~mask] = 0.0
            n = np.add.reduceat(mask, start, axis=1, dtype=np.int32)
            X = np.add.reduceat(x, start, axis=1) * f
            M = np.add.reduceat(mask * mu[col], start, axis=1)
            p = P * n
            ratio = np.log2((X+p+ (n == 0)) / (M+p+ (n == 0)))
            ratio[n == 0] = np.nan
            r[ix, l:h] = ratio
            if variance is not None:
                E = M / f
                variance[ix, l:h] = np.clip(1.0 / (np.log(2.0)**2 * (E+1.0)), 0.0025, 0.64)
            if fit is not None:
                fit[ix, l:h] = (n > 0) & ~np.logical_or.reduceat(mask & ~sup[col], start, axis=1)


def center_rows(r, rows, fit=None):
    for i in range(0, rows.size, 32):
        ix = rows[i:i+32]
        x = r[ix]
        if fit is not None:
            z = median(np.where(fit[ix], x, np.nan), axis=1)
        else:
            z = median(x, axis=1)
        r[ix] = x - np.where(np.isfinite(z), z, 0.0)[:, None]


def halves(chrom):
    return [(a, b) for l, r in chrom for a, b in
            ((l, (l+r)//2), ((l+r)//2, r)) if b > a]


def robust_half(x, m):
    z = median(np.where(m, x, np.nan), axis=1)
    d = np.clip(x - z[:, None], -0.45, 0.45)
    return z + np.sum(np.where(m, d, 0.0), axis=1) / np.maximum(m.sum(axis=1), 1)


def supplied_screen(r, indices, chrom):
    if indices.size < 4:
        return indices
    bad = np.zeros(indices.size, dtype=bool)
    for l, h in halves(chrom):
        v = []
        for p in (0, 1):
            a = np.full(indices.size, np.nan)
            for i in range(0, indices.size, 128):
                x = r[indices[i:i+128], l+p:h:2]
                if x.shape[1] < 2:
                    continue
                m = np.isfinite(x)
                z = robust_half(x, m)
                a[i:i+len(x)] = np.where(m.sum(axis=1) >= 2, z, np.nan)
            e = a - median(a)
            scale = 1.4826 * median(abs(e))
            # A small calibration set must not learn its own outlier as a new center.
            v.append(np.where(abs(e) > max(0.23, 3.5*scale), np.sign(e), 0.0))
        bad |= (v[0] != 0) & (v[0] == v[1])
    keep = indices[~bad]
    return keep if keep.size >= (indices.size+1)//2 else indices


def sketch(r, chrom, fit=None, var=None):
    s, b = r.shape
    blocks = [(l, min(l+8, h)) for a, h in chrom for l in range(a, h, 8)
              if min(l+8, h)-l >= 4]
    quality = np.zeros(len(blocks))
    chosen = []
    cap = max(1, min(64, 1048576 // max(s, 1)))

    def feature(l, h, p):
        z = np.zeros(s, np.float32)
        w = np.zeros(s, np.float32)
        for i in range(0, s, 256):
            x = r[i:i+256, l+p:h:2]
            ok = np.isfinite(x) if fit is None else fit[i:i+256, l+p:h:2] & np.isfinite(x)
            v = 0.09 if var is None else var[i:i+256, l+p:h:2]
            ww = np.where(ok, 1.0 / (v+0.04), 0.0)
            t = ww.sum(axis=1)
            z[i:i+len(x)] = np.sum(np.where(ok, x, 0.0)*ww, axis=1) / np.maximum(t, 1e-6)
            w[i:i+len(x)] = np.where(ok.sum(axis=1) >= 2, np.minimum(t / x.shape[1], 12.0), 0.0)
        return z, w

    for j, (l, h) in enumerate(blocks):
        x, wx = feature(l, h, 0)
        y, wy = feature(l, h, 1)
        ok = (wx > 0) & (wy > 0)
        if ok.sum() >= MIN_ROWS:
            u, v = np.clip(x[ok], -1.5, 1.5), np.clip(y[ok], -1.5, 1.5)
            cov = np.mean((u-np.median(u))*(v-np.median(v)))
            quality[j] = (max(0.0, cov) + 0.25*abs(np.median(u)*np.median(v)) + 0.001) * np.sqrt(ok.sum()/s)
    ranked = np.argsort(-quality, kind='stable')
    chosen = sorted(int(j) for j in ranked[:cap] if quality[j] > 0)
    X = [np.zeros((s, len(chosen)), np.float32) for _ in range(2)]
    W = [np.zeros_like(x) for x in X]
    for j, k in enumerate(chosen):
        for p in (0, 1):
            X[p][:, j], W[p][:, j] = feature(*blocks[k], p)
    return X, W


def centroid(x, w, ix):
    # Clip broad RNA excursions only for centroids, not for history levels.
    a, t = np.zeros(x.shape[1]), np.zeros(x.shape[1])
    k = np.zeros(x.shape[1], dtype=np.int64)
    for i in range(0, ix.size, 512):
        j = ix[i:i+512]
        q = w[j]
        a += np.sum(np.clip(x[j], -1.5, 1.5)*q, axis=0)
        t += q.sum(axis=0)
        k += (q > 0).sum(axis=0)
    return a / np.maximum(t, 1e-8), k >= max(2, int(np.ceil(0.25*ix.size)))


def distances(x, w, ix, models):
    # Every competitor, including origin, sees the same observed features.
    a = np.asarray([j[0] for j in models])
    use = np.logical_and.reduce([j[1] for j in models])
    out = np.full((ix.size, len(models)), np.inf)
    mass = np.zeros(ix.size, dtype=np.float32)
    need = min(3, max(1, x.shape[1]//3))
    for i in range(0, ix.size, 512):
        j = ix[i:i+512]
        wj = w[j] * use
        xx = x[j]
        tot = wj.sum(axis=1)
        ok = (wj > 0).sum(axis=1) >= need
        mass[i:i+len(j)] = np.where(ok, tot, 0.0)
        for k, v in enumerate(a):
            q = ((xx-v)**2 * wj).sum(axis=1) / np.maximum(tot, 1e-8)
            out[i:i+len(j), k] = np.where(ok, q, np.inf)
    return out, mass


def proposals(x, w, ix):
    p, support = centroid(x, w, ix)
    if not support.any():
        return None
    power = np.zeros_like(p)
    for i in range(0, ix.size, 512):
        j = ix[i:i+512]
        power += np.sum(w[j]*np.minimum((x[j]-p)**2, 1.0), axis=0)
    f = int(np.argmax(np.where(support, power, -1.0)))
    lab = x[ix, f] > p[f]
    for _ in range(4):
        if min(lab.sum(), (~lab).sum()) < MIN_ROWS:
            return None
        models = [centroid(x, w, ix[lab == k]) for k in (False, True)]
        d, mass = distances(x, w, ix, models)
        lab = np.where(mass > 0, d[:, 1] < d[:, 0], lab)
    return lab


def replicated(c0, c1, threshold):
    a, sa = c0
    b, sb = c1
    return bool(np.any(sa & sb & (a*b > 0) & (np.minimum(abs(a), abs(b)) > threshold)))


def split(X, W, ix):
    if ix.size < 2*MIN_ROWS or not X[0].shape[1]:
        return None
    labs = [proposals(X[p], W[p], ix) for p in (0, 1)]
    if any(lab is None for lab in labs):
        return None
    if np.mean(labs[0] == labs[1]) < 0.5:
        labs[1] = ~labs[1]
    for p in (0, 1):
        x, w, lab = X[p], W[p], labs[1-p]
        if min(lab.sum(), (~lab).sum()) < MIN_ROWS:
            return None
        model = [centroid(x, w, ix[lab == k]) for k in (False, True)]
        d, mass = distances(x, w, ix, model + [centroid(x, w, ix)])
        ok = mass > 0
        if ok.sum() < max(2*MIN_ROWS, 0.55*ix.size):
            return None
        ch = d[np.arange(ix.size), lab.astype(np.intp)]
        gain = np.mean(d[ok, 2]-ch[ok])
        if gain <= max(0.0016, 0.075*np.mean(d[ok, 2])):
            return None
        if np.mean(labs[0][ok] == labs[1][ok]) < 0.70:
            return None
    # Keep stable anchors only. Both halves must supply the candidate feature.
    children = [ix[(labs[0] == k) & (labs[1] == k)] for k in (False, True)]
    if min(j.size for j in children) < MIN_ROWS:
        return None
    models = [[centroid(X[p], W[p], j) for j in children] for p in (0, 1)]
    dif = [(m[0][0]-m[1][0], m[0][1] & m[1][1]) for m in models]
    if not replicated(*dif, 0.105):
        return None
    return children


def choose_reference(r, rows, supplied, chrom, sid):
    used = np.zeros(r.shape[0], dtype=bool)
    rank = np.zeros(rows.size)
    for i in range(0, rows.size, 32):
        rank[i:i+32] = median(abs(r[rows[i:i+32]]), axis=1)
    keep = rows[np.lexsort((sid[rows], rank))[:max(1, (3*rows.size+3)//4)]]
    if supplied.any():
        idx = supplied_screen(r, rows[supplied[rows]], chrom)
    else:
        idx = rows[:0]
        X, W = sketch(r, chrom)
        parts = split(X, W, rows)
        if parts is not None:
            v = [[centroid(X[p], W[p], j) for j in parts] for p in (0, 1)]
            near = []
            for a, b in v:
                m = a[1] & b[1]
                if not m.any():
                    break
                u, t = np.mean(np.minimum(a[0][m]**2, .5)), np.mean(np.minimum(b[0][m]**2, .5))
                if min(u, t) > 0.032 or abs(u-t) < max(0.0025, 0.30*max(u, t)):
                    break
                near.append(int(t < u))
            if len(near) == 2 and near[0] == near[1]:
                idx = parts[near[0]]
    used[idx] = True
    return used, idx if idx.size else keep


def null_calibration(c, m, rr, fit, rows, refs, scale, order, edges, b):
    offset = np.zeros(b)
    for l in range(0, b, 32):
        if refs.size:
            y = rr[refs, l:l+32]
            t = median(np.where(fit[refs, l:l+32], y, np.nan), axis=0)
            offset[l:l+len(t)] = np.nan_to_num(t)
    sigma = np.full(b, np.nan)
    folds = 0
    if refs.size >= 6:
        held = np.full((refs.size, b), np.nan, np.float32)
        ok = np.zeros((refs.size, b), bool)
        for p in (0, 1):
            tr, te = refs[1-p::2], np.arange(p, refs.size, 2)
            mu, sup = gene_profile(c, m, tr, scale)
            # Subselect only bounded row batches from the original gene arrays.
            for i in range(0, te.size, 64):
                ix = te[i:i+64]
                source = refs[ix]
                fold_aggregate(c, m, source, ix, scale, mu, sup, order, edges, held, ok)
            folds += 1
        center_rows(held, np.arange(refs.size), ok)
        for l in range(0, b, 32):
            y = np.where(ok[:, l:l+32], held[:, l:l+32], np.nan)
            sd = 1.4826*median(abs(y-median(y, axis=0)), axis=0)
            sigma[l:l+len(sd)] = np.where(np.isfinite(y).sum(axis=0) >= 4, sd, np.nan)
        del held, ok
    good = np.isfinite(sigma)
    pool = float(np.clip(median(sigma[good]), FLOOR, 0.35)) if good.any() else 0.16
    sigma = np.sqrt(0.65*np.where(good, sigma, pool)**2 + 0.35*pool**2)
    sigma = np.clip(sigma, FLOOR, 0.45)
    report('null_calibration', 1, folds=folds, arms=0, offset_median=median(offset),
           band_median=median(sigma), defaulted_genes=int((~good).sum()))
    return offset, sigma


def fold_aggregate(c, m, source, target, scale, mu, sup, order, edges, held, ok):
    # Use the normal aggregator on bounded gene subsets, remapping destination rows.
    for l in range(0, edges.size-1, 64):
        h = min(l+64, edges.size-1)
        col = order[edges[l]:edges[h]]
        x, mask = c[np.ix_(source, col)], m[np.ix_(source, col)]
        y = np.empty((source.size, h-l), dtype=np.float32)
        f = np.empty_like(y, dtype=bool)
        aggregate(x, mask, np.arange(source.size), scale[source], mu[col], sup[col],
                  np.arange(col.size), edges[l:h+1]-edges[l], y, fit=f)
        held[target, l:h] = y
        ok[target, l:h] = f


def groups_from_rna(r, var, fit, rows, chrom):
    X, W = sketch(r, chrom, fit, var)
    groups = [rows] if rows.size >= MIN_ROWS and X[0].shape[1] else []
    done = []
    attempts = kept = 0
    while groups and attempts < MAX_GROUPS-1:
        j = max(range(len(groups)), key=lambda i: groups[i].size)
        ix = groups.pop(j)
        if ix.size < 2*MIN_ROWS:
            done.append(ix)
            continue
        attempts += 1
        ch = split(X, W, ix)
        if ch is not None:
            models = [[centroid(X[p], W[p], g) for g in ch] for p in (0, 1)]
            if all(replicated(models[0][k], models[1][k], 0.105) for k in (0, 1)):
                groups.extend(ch)
                kept += 1
                continue
        done.append(ix)
    groups = [g for g in done+groups if replicated(
        centroid(X[0], W[0], g), centroid(X[1], W[1], g), 0.105)]
    labels = np.full(r.shape[0], -1, dtype=np.int32)
    report('intervention', 2, selected=kept, eligible=attempts, changed=kept)
    while groups:
        pair = []
        for p in (0, 1):
            x, w = X[p], W[p]
            models = [centroid(x, w, g) for g in groups]
            d, mass = distances(x, w, rows, models + [(np.zeros(x.shape[1]), np.ones(x.shape[1], bool))])
            best = np.argmin(d[:, :-1], axis=1)
            base = d[np.arange(rows.size), best].copy()
            d[np.arange(rows.size), best] = np.inf
            second = np.min(d, axis=1)
            confident = (mass > 0) & (base + 0.0025 < 0.92*second)
            pair.append(np.where(confident, best, -1))
        pred = np.where(pair[0] == pair[1], pair[0], -1)
        valid = []
        for k in range(len(groups)):
            ids = rows[pred == k]
            valid.append(ids.size >= MIN_ROWS and replicated(centroid(X[0], W[0], ids),
                         centroid(X[1], W[1], ids), 0.105))
        if all(valid):
            labels[rows] = pred
            break
        groups = [g for g, ok in zip(groups, valid) if ok]
    n = int(np.count_nonzero(labels >= 0))
    report('intervention', 3, selected=n, changed=n, eligible=rows.size)
    return labels


def profiles(r, var, fit, labels, ids, sid):
    k, b = ids.size, r.shape[1]
    level = np.zeros((k, b))
    se = np.full((k, b), np.inf)
    rep = np.full((k, 2, b), np.nan)
    eligible = np.zeros((k, b), bool)
    direct = np.zeros_like(eligible)
    for j, label in enumerate(ids):
        ix = np.flatnonzero(labels == label)
        ix = ix[np.argsort(sid[ix], kind='stable')]
        for l in range(0, b, 24):
            sl = slice(l, l+24)
            x = r[ix, sl]
            m = np.isfinite(x)
            count = m.sum(axis=0)
            need = max(4, int(np.ceil(0.4*ix.size)))
            eligible[j, sl] = count >= need
            raw = median(x, axis=0)
            raw_se = np.maximum(0.10, 1.4826*median(abs(x-raw), axis=0)) / np.sqrt(np.maximum(count, 1))
            level[j, sl] = np.nan_to_num(raw)
            se[j, sl] = np.nan_to_num(raw_se, nan=np.inf)
            f = fit[ix, sl] & m
            direct[j, sl] = (f.sum(axis=0) == count) & (count >= need)
            for p in (0, 1):
                z = x[p::2]
                a = np.isfinite(z).sum(axis=0)
                rep[j, p, sl] = np.where(a >= 2, median(z, axis=0), np.nan)
    energy = np.where(eligible, level**2/(se**2+0.11**2), 0.0)
    return level, se, rep, direct, energy, eligible


def change_runs(rep, chrom):
    cuts = []
    for l, h in chrom:
        choices = []
        for pos in range(l+2, h-1):
            before = median(rep[:, :, max(l, pos-3):pos], axis=2)
            after = median(rep[:, :, pos:min(h, pos+3)], axis=2)
            d = after-before
            evidence = np.where(d[:, 0]*d[:, 1] > 0, np.minimum(abs(d[:, 0]), abs(d[:, 1])), 0.0)
            strength = float(np.nanmax(np.r_[0.0, evidence]))
            if strength > 0.17:
                choices.append((-strength, pos))
        chosen = {l, h}
        for _, pos in sorted(choices):
            if all(j not in chosen for j in range(pos-2, pos+3)):
                chosen.add(pos)
        z = sorted(chosen)
        cuts.extend(zip(z[:-1], z[1:]))
    return cuts


def history_tables(y, se):
    # Grid axis is clone-local; middle axis is the represented run.
    g = np.array([(a, d) for a in (0.5, 0.75, 1.0) for d in np.linspace(-0.48, 0.48, 13)])
    copies = np.arange(1, 9)
    emission, penalized = [], []
    for d in (2, 4):
        pred = g[:, 0, None]*np.log2(copies[None, :]/d) + g[:, 1, None]
        loss = 0.5*((y[None, :, None]-pred[:, None, :]) / np.sqrt(se**2+0.11**2)[None, :, None])**2
        edits = 0.18*np.abs(copies-d) + (0.12*(copies % 2) if d == 4 else 0.0)
        emission.append(float(loss.min(axis=2).sum(axis=1).min()))
        penalized.append(float((loss+edits).min(axis=2).sum(axis=1).min()))
    return emission, penalized


def select_history_intervals(shared, runs, fit_energy):
    # Intersect calibration-supported bins first. Split missing support, not CNA boundaries.
    segments = []
    for l, h in runs:
        for lo, hi in spans(shared[l:h]):
            if shared[l+lo] and hi-lo >= 2:
                seg = slice(l+lo, l+hi)
                segments.append((-float(fit_energy[:, seg].sum()), l+lo, l+hi))
    return tuple(sorted(sorted(segments)[:128], key=lambda x: x[1]))


def fit_history(js, support_spec, runs, level, se, rep, energy):
    # A frozen interval tuple bypasses selection; an assay mask is for independent fits.
    chosen = (support_spec if isinstance(support_spec, tuple)
              else select_history_intervals(support_spec, runs, energy[js]))
    den = energy[js].sum(axis=1)
    numerator = np.zeros(len(js))
    support = np.zeros(level.shape[1], bool)
    for _, lo, hi in chosen:
        support[lo:hi] = True
        numerator += energy[js, lo:hi].sum(axis=1)
    fractions = numerator / np.maximum(den, 1e-12)
    # Each clone independently needs replicated altered RNA on this support.
    altered = rep[js, 0] * rep[js, 1] > 0
    strong = (np.minimum(abs(rep[js, 0]), abs(rep[js, 1])) > 0.12) & altered
    ok = (len(chosen) >= 4 and support.sum() >= 10 and
          np.all(fractions >= 0.55) and np.all((strong & support).sum(axis=1) >= 3))
    if not ok:
        return False, np.full(len(js), np.nan), 0, np.zeros(len(js))
    table0, table1 = [], []
    for j in js:
        y, err = [], []
        for _, l, h in chosen:
            v = level[j, l:h]
            mid = np.median(v)
            q = 1/(se[j, l:h]**2+0.11**2)
            y.append(np.average(np.clip(v, mid-0.24, mid+0.24), weights=q))
            err.append(max(0.04, float(np.sqrt(np.mean(se[j, l:h]**2) / min(h-l, 4)))))
        e, p = history_tables(np.asarray(y), np.asarray(err))
        table0.append(e)
        table1.append(p)
    k = len(js)
    states = np.array([[0]*k, [1]*k] + (np.eye(k, dtype=int).tolist() if k > 1 else []))
    e = np.asarray(table0)[np.arange(k), states].sum(axis=1)
    p = np.asarray(table1)[np.arange(k), states].sum(axis=1) + (states.any(axis=1)*0.8)
    scores = np.full(k, np.nan)
    for j in range(k):
        if min(table0[j]) / len(chosen) > 2.0:
            continue
        on = states[:, j] == 1
        em = e[~on].min()-e[on].min()
        pe = p[~on].min()-p[on].min()
        local = table0[j][0]-table0[j][1]
        evidence = min(abs(em), abs(local))
        agreement = em*local > 0 and em*pe > 0
        confidence = 0.0 if not agreement else (1-np.exp(-max(0.0, evidence-0.25)/1.6))
        scores[j] = 0.5 + fractions[j]*confidence*0.5*np.tanh(pe/4.0)
    return True, scores, int(support.sum()), fractions


def score_history(r, v, fit, labels, ids, refs, chrom, sid):
    if not ids.size:
        report('intervention', 4, selected=0, eligible=0, changed=0)
        return np.empty(0, dtype=np.float64)
    level, se, rep, direct, energy, eligible = profiles(r, v, fit, labels, ids, sid)
    runs = change_runs(rep, chrom)
    k = ids.size
    shared = direct.all(axis=0)
    ok = False
    paired = np.full(k, np.nan)
    n = 0
    frac = np.zeros(k)
    if refs.any() and k > 1:
        ok, paired, n, frac = fit_history(np.arange(k), (joint_intervals := select_history_intervals(shared, runs, energy)),
                       runs, level, se, rep, energy)
    scores = np.full(k, np.nan)
    for j in range(k):
        nj, fj = 0, 0.0
        if refs.any():
            _, one, nj, f = fit_history(np.array([j]), joint_intervals if ok else direct[j], runs,
                                        level, se, rep, energy)
            fj = f[0]
            if ok and np.isfinite(one[0]) and np.isfinite(paired[j]):
                x, y = one[0]-0.5, paired[j]-0.5
                scores[j] = 0.5 + (np.sign(x)*min(abs(x), abs(y)) if x*y > 0 else 0.0)
            elif not ok:
                scores[j] = one[0]
        total = int(eligible[j].sum())
        report('intervention', 8+j, selected=nj, eligible=total, changed=nj, statistic_median=fj)
        report('intervention', 16+j, selected=n, eligible=total, changed=n, statistic_median=frac[j])
    report('intervention', 4, selected=int(np.isfinite(scores).sum()), eligible=k,
           changed=int(np.isfinite(scores).sum()))
    return scores


def smooth_and_shrink(r, v, rows, chrom):
    s, b = r.shape
    call = np.zeros((s, b), dtype=bool)
    out = np.zeros((s, b), dtype=np.float32)
    live = pulled = 0
    own_total = 0.0
    for i in range(0, rows.size, 32):
        ix = rows[i:i+32]
        for l, h in chrom:
            xx = r[ix, l:h]
            ok = np.isfinite(xx)
            x = np.where(ok, xx, 0.0)
            vc = v[ix, l:h]
            numer, denom = x.copy(), ok.astype(np.float32)
            for shift, w in ((1, 0.70), (2, 0.45), (3, 0.22)):
                if h-l > shift:
                    numer[:, shift:] += w*x[:, :-shift]
                    numer[:, :-shift] += w*x[:, shift:]
                    denom[:, shift:] += w*ok[:, :-shift]
                    denom[:, :-shift] += w*ok[:, shift:]
            own = TAU**2/(TAU**2+vc)
            smooth = numer / np.maximum(denom, 1e-6)
            for a, z in halves([(0, h-l)]):
                if z-a >= 4:
                    arm = robust_half(x[:, a:z], ok[:, a:z])
                    diff = np.nan_to_num(arm, nan=0.0)[:, None] - smooth[:, a:z]
                    smooth[:, a:z] += 0.15*np.clip(diff, -0.15, 0.15)
            # Contrast preservation is local: no replacing measured focal residuals with an arm constant.
            pre = 0.22*x + 0.78*smooth
            post = np.where(ok, pre*own, 0.0)
            out[ix, l:h] = post
            call[ix, l:h] = ok
            live += int(ok.sum())
            pulled += int(np.count_nonzero(ok & (post != pre)))
            own_total += float(own[ok].sum(dtype=np.float64))
    report('shrinkage', 5, entries=live, entries_pulled=pulled, tau=TAU,
           mean_own_weight=own_total/max(live, 1))
    return out, call


def morphology(d, s):
    image = d['image_rgb']
    av = d['image_available']
    xy = d['image_coordinates']
    mask = vector(d['image_mask'], s, 'b', 'image_mask')
    require(av.shape == () and av.dtype.kind == 'b', 'image_available')
    require(image.ndim == 3 and image.shape[2] == 3 and image.dtype == np.uint8, 'image_rgb')
    require(xy.shape == (s, 2) and xy.dtype.kind in 'fiu', 'image_coordinates')
    desc = np.zeros((s, 12), dtype=np.float32)
    valid = np.zeros(s, bool)
    if av.item():
        h, w = image.shape[:2]
        for i in np.flatnonzero(mask & np.isfinite(xy).all(axis=1)):
            x, y = xy[i]
            if not (0 <= x <= w-1 and 0 <= y <= h-1):
                continue
            x, y = int(np.rint(x)), int(np.rint(y))
            features = []
            for radius in (5, 13):
                patch = image[max(0, y-radius):y+radius+1, max(0, x-radius):x+radius+1]
                if min(patch.shape[:2]) < 4:
                    break
                od = -np.log((patch.astype(np.float32)+1.0)/256.0)
                stain = np.maximum(od[:, :, 2] - 0.45*od[:, :, 0], 0.0)
                features.extend([*od.mean(axis=(0, 1)), float(stain.mean()),
                                 float(stain.std()), float(np.abs(np.diff(stain, axis=0)).mean())])
            if len(features) == 12:
                desc[i] = features
                valid[i] = True
    return desc, valid


def graph(xy, valid, sections):
    s = valid.size
    dest = np.full((s, 6), -1, dtype=np.intp)
    geom = np.zeros((s, 6), np.float32)
    rows = np.flatnonzero(valid)
    rows = rows[np.argsort(sections[rows], kind='stable')]
    for l, h in spans(sections[rows]):
        ix = rows[l:h]
        if ix.size < 2:
            continue
        points, inv = np.unique(xy[ix], axis=0, return_inverse=True)
        inv = inv.ravel()
        first = np.full((len(points), 7), -1, dtype=np.intp)
        sizes = np.zeros(len(points), dtype=np.intp)
        for i, a in zip(ix, inv):
            if sizes[a] < 7:
                first[a, sizes[a]] = i
                sizes[a] += 1
        if len(points) == 1:
            keys = np.zeros((1, 1), dtype=np.intp)
            dist = np.zeros((1, 1))
        else:
            dist, keys = cKDTree(points).query(points, k=min(7, len(points)))
        positive = dist[:, 1] if dist.shape[1] > 1 else np.ones(len(points))
        dist_scale = max(float(np.median(positive)), 1e-9)
        for i, a in zip(ix, inv):
            take = []
            z = np.lexsort((keys[a], dist[a]))
            for j in z:
                q, dd = keys[a, j], dist[a, j]
                for n in first[q, :sizes[q]]:
                    if n != i:
                        take.append((n, dd))
                    if len(take) == 6:
                        break
                if len(take) == 6:
                    break
            for k, (j, dd) in enumerate(take):
                dest[i, k] = j
                geom[i, k] = 1.0/(1.0+min(dd/dist_scale, 8.0)**2)
    return dest, geom


def spatial(out, call, xy, geom_ok, sections, desc, image_ok):
    dest, geo = graph(xy, geom_ok, sections)
    s, b = out.shape
    result = out.copy()
    common_edges = changed_edges = changed_rows = eligible_rows = 0
    total_diff = 0.0
    for i in np.flatnonzero((dest >= 0).any(axis=1)):
        acc = np.zeros(b, np.float32)
        base = np.zeros(b, np.float32)
        used = False
        for j, w in zip(dest[i], geo[i]):
            if j < 0:
                continue
            ok = call[i] & call[j]
            if not ok.any():
                continue
            used = True
            common_edges += 1
            diff = out[j, ok]-out[i, ok]
            sim = 1/(1+float(np.mean(np.minimum(diff**2, 1.0)))/0.12**2)
            weight = 0.24/6*float(w)*sim
            factor = 1.0
            if image_ok[i] and image_ok[j]:
                gap = float(np.sqrt(np.mean((desc[i]-desc[j])**2)))
                factor = 1.0/(1.0+(gap/0.18)**2)
            v0 = np.float32(weight)
            v1 = np.float32(weight*factor)
            changed_edges += int(v0 != v1)
            base[ok] += v0*diff
            acc[ok] += v1*diff
        eligible_rows += int(used)
        result[i] += acc
        delta = abs(result[i] - (out[i]+base))
        changed_rows += int(np.any(delta > 0))
        total_diff += float(delta.sum(dtype=np.float64))
    report('intervention', 6, eligible=common_edges, selected=changed_edges, changed=changed_edges,
           statistic_median=float(image_ok.mean()) if s else 0.0)
    report('intervention', 7, eligible=eligible_rows, selected=changed_rows, changed=changed_rows,
           mean_absolute_change=total_diff/max(1, s*b))
    return result


def estimate_relative_cna(c, cm, supplied, axes):
    b, chrom, order, edges, sid, _ = axes
    s = c.shape[0]
    depth = depth_mean(c, cm, order)
    rows = np.flatnonzero(depth > 0)
    labels = np.full(s, -1, dtype=np.int32)
    used = np.zeros(s, bool)
    if not rows.size:
        for i in (0, 2, 3, 4):
            report('intervention', i, selected=0, eligible=0, changed=0)
        return (np.zeros((s, b), np.float32), np.zeros((s, b), bool), labels,
                np.empty(0, np.int32), np.empty(0, np.float64), used)
    scale = np.divide(np.median(depth[rows]), depth, out=np.zeros_like(depth), where=depth > 0)
    pilot, sup = gene_profile(c, cm, rows, scale)
    r = np.full((s, b), np.nan, np.float32)
    aggregate(c, cm, rows, scale, pilot, sup, order, edges, r)
    # Pilot trim uses original ratios; the more stringent grouping uses centered shapes.
    used, refs = choose_reference(r, rows, supplied, chrom, sid)
    used_idx = np.flatnonzero(used)
    used_idx = used_idx[np.argsort(sid[used_idx], kind='stable')]
    report('intervention', 0, selected=used_idx.size, changed=used_idx.size, eligible=int(supplied[rows].sum()) if supplied.any() else rows.size)
    mu, sup = gene_profile(c, cm, refs, scale, pilot)
    v = np.full((s, b), 0.64, np.float32)
    fit = np.zeros((s, b), bool)
    aggregate(c, cm, rows, scale, mu, sup, order, edges, r, variance=v, fit=fit)
    center_rows(r, rows)
    offset, sig = null_calibration(c, cm, r, fit, rows, used_idx, scale, order, edges, b)
    for i in range(0, s, 32):
        r[i:i+32] -= offset.astype(np.float32)
        v[i:i+32] += (sig**2).astype(np.float32)
    labels = groups_from_rna(r, v, fit, rows[~used[rows]], chrom)
    ids = np.unique(labels[labels >= 0])
    score = score_history(r, v, fit, labels, ids, used, chrom, sid)
    del fit
    out, call = smooth_and_shrink(r, v, rows, chrom)
    return out, call, labels, ids, score, used


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--input', required=True)
    p.add_argument('--output', required=True)
    args = p.parse_args(argv)
    try:
        with np.load(args.input, allow_pickle=False) as d:
            c = d['counts']
            require(c.ndim == 2 and c.dtype.kind in 'iu', 'counts shape/type')
            s, g = c.shape
            m = d['count_mask']
            require(m.shape == c.shape and m.dtype.kind == 'b', 'count_mask shape/type')
            supplied = vector(d['reference_mask'], s, 'b', 'reference_mask')
            axes = load_axes(d, s, g)
            xy = d['coordinates']
            require(xy.shape == (s, 2) and xy.dtype.kind in 'fiu', 'coordinates')
            geom_ok = vector(d['spatial_valid_mask'], s, 'b', 'spatial_valid_mask') if 'spatial_valid_mask' in d.files else np.ones(s, bool)
            geom_ok = geom_ok & np.isfinite(xy).all(axis=1)
            desc, image_ok = morphology(d, s)
        out, call, labels, ids, score, used = estimate_relative_cna(c, m, supplied, axes)
        del c, m
        out = spatial(out, call, xy, geom_ok & call.any(axis=1), axes[-1], desc, image_ok)
        np.savez_compressed(args.output, relative_cna=out, callable_mask=call,
                            clone_labels=labels, wgd_clone_ids=ids, wgd_score=score,
                            normal_reference_mask=used)
        return 0
    except (ValueError, TypeError, KeyError, OSError) as exc:
        print('candidate input/output error:', exc, file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
