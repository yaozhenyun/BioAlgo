#!/usr/bin/env python3
"""Bin-relative RNA CNA, masked lineage proposals and conditional event histories."""
import argparse
import json
import sys
import warnings
from dataclasses import dataclass

import numpy as np

LN2 = np.log(2.)
PSEUDO_FRAC = .05
VST_SCALE = 2.
TILE = 262144
NULL = .08
TAU = .25
MIN_GROUP = 8


def diag(stage, mechanism_id, **kw):
    payload = dict(stage=stage, mechanism_id=mechanism_id)
    for key, val in kw.items():
        if isinstance(val, (int, np.integer)):
            payload[key] = int(val)
        elif np.isfinite(val):
            payload[key] = float(val)
    print('[bioalgo-diagnostic] ' + json.dumps(payload, allow_nan=False), file=sys.stderr)


def tiles(n, step):
    for i in range(0, n, step):
        yield slice(i, min(n, i + step))


def mask(a, shape, name):
    if a.shape != shape or a.dtype.kind != 'b':
        raise ValueError(name + ': expected boolean array on the declared axes')
    return a


def axis(d, g):
    ids = d['bin_ids']
    if ids.ndim != 1:
        raise ValueError('bin_ids must be a vector')
    b = ids.size
    ch, lo, hi, sizes = (d[k] for k in ('bin_chromosomes', 'bin_starts', 'bin_ends', 'bin_gene_counts'))
    if any(a.shape != (b,) for a in (ch, lo, hi, sizes)):
        raise ValueError('unaligned bin metadata')
    if lo.dtype.kind not in 'iuf' or hi.dtype.kind not in 'iuf' or not np.all(np.isfinite(lo)) or not np.all(np.isfinite(hi)) or np.any(hi < lo):
        raise ValueError('invalid bin intervals')
    mp, genes = d['gene_to_bin'], d['gene_ids']
    if mp.shape != (g,) or mp.dtype.kind not in 'iu' or np.any(mp < 0) or np.any(mp >= b):
        raise ValueError('invalid gene_to_bin')
    if genes.shape != (g,) or genes.dtype.kind not in 'iufSU' or (genes.dtype.kind == 'f' and not np.all(np.isfinite(genes))):
        raise ValueError('invalid gene identifiers')
    if ids.dtype.kind not in 'iufSU' or ch.dtype.kind not in 'iufSU' or any(a.dtype.kind == 'f' and not np.all(np.isfinite(a)) for a in (ids, ch)):
        raise ValueError('invalid bin identifiers or chromosomes')
    if np.unique(ids).size != b or np.unique(genes).size != g:
        raise ValueError('identifiers must be unique on each axis')
    if sizes.dtype.kind not in 'iu' or np.any(sizes <= 0) or not np.array_equal(np.bincount(mp.astype(np.intp, copy=False), minlength=b), sizes):
        raise ValueError('bin_gene_counts disagrees with membership')
    order = np.lexsort((ids, hi, lo, ch))
    inverse = np.empty(b, dtype=np.intp)
    inverse[order] = np.arange(b)
    gg = np.lexsort((genes, mp))
    ends = np.r_[0, np.cumsum(sizes, dtype=np.intp)]
    starts = np.flatnonzero(np.r_[True, ch[order[1:]] != ch[order[:-1]]]) if b else np.empty(0, int)
    return inverse, gg, ends, np.r_[starts, b]


def vst(x):
    return np.log(np.sqrt(x) + np.sqrt(x + 1.))


def nanmed(a, axis=0):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmedian(a, axis=axis)


def depth_and_scale(x, obs, canonical):
    dep = np.zeros(x.shape[0], dtype=np.float64)
    gw = min(128, max(1, x.shape[1]))
    for rr in tiles(x.shape[0], max(1, TILE // gw)):
        for cc in tiles(x.shape[1], gw):
            ix = canonical[cc]
            z = x[rr, ix]
            m = obs[rr, ix]
            if z.dtype.kind == 'i' and np.any(z < 0):
                raise ValueError('counts must be nonnegative integers')
            dep[rr] += np.sum(z, where=m, axis=1, dtype=np.float64)
    return dep, float(np.median(dep[dep > 0])) if np.any(dep > 0) else 0.


def radix_median(chunks, n, kind):
    """Exact ranks of positive, finite IEEE values without an axis-sized gather."""
    if not n:
        return 0.
    dt = np.dtype(kind)
    ud = np.dtype('u' + str(dt.itemsize))
    ans = []
    for rank in ((n - 1)//2, n//2):
        prefix = 0
        for shift in range(8 * dt.itemsize - 16, -1, -16):
            hist = np.zeros(65536, np.int64)
            for a in chunks():
                bits = np.ascontiguousarray(a, dtype=dt).view(ud)
                if shift + 16 < 8 * dt.itemsize:
                    bits = bits[(bits >> (shift + 16)) == prefix]
                digit = ((bits >> shift) & 65535).astype(np.intp)
                hist += np.bincount(digit, minlength=65536)
            accum = np.cumsum(hist)
            digit = int(np.searchsorted(accum, rank, side='right'))
            if digit > 0:
                rank -= int(accum[digit - 1])
            prefix = (prefix << 16) | digit
        ans.append(float(np.array(prefix, dtype=ud).view(dt)))
    return .5 * ans[0] + .5 * ans[1]


def profile(x, obs, factor, subset, pilot=False):
    s, g = x.shape
    mu = np.zeros(g, np.float64)
    support = np.zeros(g, bool)
    nrows = int(subset.sum())
    if not nrows:
        return mu, support
    if nrows <= TILE:
        idx = np.flatnonzero(subset)
        for cc in tiles(g, max(1, TILE // nrows)):
            xx = x[idx, cc]
            m = obs[idx, cc]
            if pilot:
                m &= xx > 0
            z = xx * factor[idx, None]
            z[~m] = np.nan
            nn = m.sum(0)
            med = nanmed(z)
            mean = np.nansum(z, axis=0) / np.maximum(nn, 1)
            mu[cc] = np.where((nn > 0) & (med > 0), med, mean)
            support[cc] = nn > 0
        return mu, support
    for j in range(g):
        def values():
            for rr in tiles(s, TILE):
                z = x[rr, j]
                take = subset[rr] & obs[rr, j]
                if pilot:
                    take &= z > 0
                yield z[take] * factor[rr][take]
        total, nn = 0., 0
        for val in values():
            total += np.sum(val, dtype=np.float64)
            nn += val.size
        if nn:
            med = radix_median(values, nn, 'f8') if total else 0.
            mu[j] = med if med > 0 else total / nn
            support[j] = True
    return mu, support


def pool(x, obs, fac, mu, gs, inv, genes, ends):
    s, b = x.shape[0], inv.size
    n = np.zeros((s, b), np.float32)
    d = np.zeros_like(n)
    call = np.zeros((s, b), bool)
    for host in range(b):
        cols = genes[ends[host]:ends[host+1]]
        j = inv[host]
        chosen = cols[gs[cols]]
        for rr in tiles(s, max(1, TILE // max(1, cols.size))):
            call[rr, j] = (fac[rr] > 0) & obs[rr, cols].any(1)
            if chosen.size:
                m = obs[rr, chosen]
                n[rr, j] = fac[rr] * np.sum(x[rr, chosen], where=m, dtype=np.float64, axis=1)
                d[rr, j] = np.sum(np.where(m, mu[chosen], 0.), axis=1, dtype=np.float64) * (fac[rr] > 0)
    return n, d, call


def transform(n, d, fac, noise):
    # Recycle N to contrast, D to the counting component, both bin-shaped.
    def positives():
        for rr in tiles(d.shape[0], max(1, TILE // max(1, d.shape[1]))):
            for cc in tiles(d.shape[1], TILE):
                z = d[rr, cc]
                yield z[z > 0]
    size = sum(q.size for q in positives())
    if size <= TILE:
        med = float(np.median(np.concatenate(list(positives())))) if size else 0.
    else:
        med = radix_median(positives, size, 'f4')
    p = PSEUDO_FRAC * med + 1e-6
    for cc in tiles(d.shape[1], 1024):
        for rr in tiles(d.shape[0], max(1, TILE // 1024)):
            ns = n[rr, cc].astype(np.float64) + p
            ds = d[rr, cc].astype(np.float64)
            m = ds > 0
            n[rr, cc] = np.where(m, (VST_SCALE/LN2)*(vst(ns)-vst(ds+p)), 0.)
            if noise:
                f = fac[rr, None]
                e = np.divide(ds, f, out=np.zeros_like(ds), where=f > 0)
                v = ((VST_SCALE/(2*LN2))**2 * f*f * np.maximum(e, 1.))/(ns*(ns+1.))
                d[rr, cc] = np.where(m, np.minimum(v, 1.e30), 0.)
            else:
                d[rr, cc] = m
    return p


def row_burdens(c, d, cuts, kind):
    s, b = c.shape
    width = b if kind == 'bins' else max(1, 2*(len(cuts)-1))
    stride = max(1, TILE // max(width, 1))
    out = np.full((s, 2 if kind == 'split' else 1), np.inf, np.float32)
    for rr in tiles(s, stride):
        if kind == 'bins':
            z = np.where(d[rr] > 0, np.abs(c[rr]), np.nan)
            val = nanmed(z, 1)
            out[rr, 0] = np.where(np.isfinite(val), val, np.inf)
            continue
        planes = [[], []]
        for k, (a, z) in enumerate(zip(cuts[:-1], cuts[1:])):
            mid = a + (z-a+1)//2
            for l, h in ((a, mid), (mid, z)):
                if h <= l:
                    continue
                nn = np.zeros(rr.stop-rr.start, np.int64)
                tot = np.zeros(nn.shape, np.float64)
                for cc in tiles(h-l, max(1, TILE//max(1, nn.size))):
                    jj = slice(l+cc.start, l+cc.stop)
                    m = d[rr, jj] > 0
                    nn += m.sum(1)
                    tot += np.sum(c[rr, jj], where=m, axis=1, dtype=np.float64)
                need = 1 if kind == 'halves' else max(2, (h-l+3)//4)
                planes[k % 2 if kind == 'split' else 0].append(np.where(nn >= need, np.abs(tot/np.maximum(nn, 1)), np.nan))
        for k, block in enumerate(planes[:out.shape[1]]):
            if block:
                val = nanmed(np.column_stack(block), 1)
                out[rr, k] = np.where(np.isfinite(val), val, np.inf)
    return out


@dataclass
class Calibration:
    used: np.ndarray
    mu: np.ndarray
    gene_support: np.ndarray
    scale: float
    pseudo: float
    offset: np.ndarray
    sigma: np.ndarray
    floor: float


def calibrate(x, obs, supplied, fac, scale, inv, genes, ends, cuts):
    pos = fac > 0
    r = supplied & pos
    eligible = int(r.sum()) if supplied.any() else int(pos.sum())
    used = np.zeros_like(pos)
    if r.any():
        mu, gs = profile(x, obs, fac, r)
        c, d, call = pool(x, obs, fac, mu, gs, inv, genes, ends)
        transform(c, d, fac, False)
        burden = row_burdens(c, d, cuts, 'halves')[:, 0]
        del c, d, call
        ok = r & np.isfinite(burden)
        if r.sum() == 1:
            used = r
        elif ok.any():
            v = burden[ok]
            center = float(np.median(v))
            spr = max(NULL, 1.4826 * float(np.median(np.abs(v-center))))
            used = ok & (burden <= center + 3*spr)
    if not used.any():
        mu, gs = profile(x, obs, fac, pos, pilot=True)
        c, d, call = pool(x, obs, fac, mu, gs, inv, genes, ends)
        transform(c, d, fac, False)
        pilot_b = row_burdens(c, d, cuts, 'bins')[:, 0]
        del c, d, call
        ok = pos & np.isfinite(pilot_b)
        if ok.any():
            v = pilot_b[ok]
            h = max(0, (3*v.size+3)//4-1)
            cut = np.partition(v, h)[h]
            central = ok & (pilot_b <= cut)
        else:
            central = pos
        mu, gs = profile(x, obs, fac, central)
        if not supplied.any() and len(cuts) >= 3:
            c, d, call = pool(x, obs, fac, mu, gs, inv, genes, ends)
            transform(c, d, fac, False)
            burden = row_burdens(c, d, cuts, 'split')
            del c, d, call
            usable = central & np.isfinite(burden).all(1)
            if int(usable.sum()) >= MIN_GROUP:
                v = burden[usable]
                med = np.median(v, axis=0)
                noise = np.maximum(NULL, 1.4826*np.median(np.abs(v-med), axis=0))
                near = pos & (burden <= noise).all(1)
                far = pos & np.isfinite(burden).all(1) & (burden > 3*noise).all(1)
                if near.sum() >= MIN_GROUP and far.sum() >= MIN_GROUP:
                    used = near
    if used.any():
        mu, gs = profile(x, obs, fac, used)
    diag('intervention', 1, eligible=eligible, selected=used.sum(), changed=used.sum(), threshold=3.)
    c, v, call = pool(x, obs, fac, mu, gs, inv, genes, ends)
    p = transform(c, v, fac, True)
    m = np.empty(c.shape, bool)
    # Counting components are strictly positive on the D>0 positive-depth domain.
    np.greater(v, 0, out=m)
    offset, sigma, floor = null_calibration(c, v, m, used)
    diag('baseline', 1, reference_count=used.sum(), genes=mu.size, zero_genes=np.count_nonzero(gs & (mu == 0)))
    return Calibration(used, mu, gs, scale, p, offset, sigma, floor), c, v, m, call


def null_calibration(c, v, m, used):
    b = c.shape[1]
    offset = np.zeros(b, np.float32)
    spread = np.zeros(b, np.float32)
    idx = np.flatnonzero(used)
    for j in range(b):
        z = np.sort(c[idx[m[idx, j]], j].astype(np.float64))
        k = z.size
        if k < 3:
            continue
        offset[j] = np.median(z)
        ii = np.arange(k)
        a, e = (k-2)//2, (k-1)//2
        residual = z - .5*(z[a+(ii <= a)]+z[e+(ii <= e)])
        spread[j] = 1.4826*np.median(np.abs(residual-np.median(residual)))
    positive = spread[spread > 0]
    floor = max(NULL, float(np.median(positive))) if positive.size else NULL
    sigma = np.maximum(spread, floor)
    for cc in tiles(b, 1024):
        for rr in tiles(c.shape[0], max(1, TILE//1024)):
            np.subtract(c[rr, cc], offset[cc], out=c[rr, cc], where=m[rr, cc])
            np.add(v[rr, cc], sigma[cc]**2, out=v[rr, cc], where=m[rr, cc])
    diag('null_calibration', 1, folds=idx.size, offset_median=float(np.median(offset)) if b else 0., band_median=float(np.median(sigma)) if b else floor, defaulted_genes=np.count_nonzero(spread <= 0))
    return offset, sigma, floor


def blocks_for_split(b, cuts):
    # Fixed alternating four-bin genomic blocks; thinning never shrinks holdout.
    candidates = [(i, min(i+4, z)) for a, z in zip(cuts[:-1], cuts[1:]) for i in range(a, z, 8) if min(i+4, z)-i >= 2]
    limit = min(96, b//8, len(candidates))
    if not limit:
        return [], np.ones(b, bool), []
    choice = [candidates[(k*len(candidates))//limit] for k in range(limit)]
    hold = np.ones(b, bool)
    for a, z in choice:
        hold[a:z] = False
    blocks = []
    for a, z in zip(cuts[:-1], cuts[1:]):
        for i in range(a, z, 4):
            j = min(i+4, z)
            if j-i >= 2 and np.all(hold[i:j]):
                blocks.append((i, j))
    return choice, hold, blocks


def summarize(c, v, blocks):
    y = np.zeros((c.shape[0], len(blocks)), np.float32)
    w = np.zeros_like(y)
    for k, (a, z) in enumerate(blocks):
        for rr in tiles(c.shape[0], max(1, TILE//(z-a))):
            vv = v[rr, a:z]
            ww = np.divide(1., vv, out=np.zeros_like(vv), where=vv>0)
            mass = ww.sum(1)
            nn = np.count_nonzero(ww, axis=1)
            good = (nn >= 2) & (2*nn >= z-a)
            w[rr, k] = np.where(good, mass/np.maximum(nn, 1), 0.)
            y[rr, k] = np.divide((ww*c[rr, a:z]).sum(1), mass, out=np.zeros_like(mass), where=good)
    return y, w


def proposal_pass(y, w, eligible, centers):
    labels = np.full(y.shape[0], -1, np.int32)
    residual = np.full(y.shape[0], -1., np.float32)
    k = len(centers)
    sy = np.zeros((k, y.shape[1]), np.float64)
    sw = np.zeros_like(sy)
    for rr in tiles(y.shape[0], max(1, TILE//max(1, y.shape[1]))):
        a, ww = y[rr], w[rr]
        best = np.full(a.shape[0], np.inf, np.float32)
        dst = labels[rr]
        for j, center in enumerate(centers):
            ok = np.isfinite(center)
            wt = ww[:, ok]
            score = np.sum(wt*(a[:, ok]-center[ok])**2, axis=1)/np.maximum(1, np.count_nonzero(wt, axis=1))
            neutral = np.sum(wt*a[:, ok]**2, axis=1)/np.maximum(1, np.count_nonzero(wt, axis=1))
            good = eligible[rr] & (np.count_nonzero(wt, axis=1) >= 2) & (score < best)
            best[good] = score[good]
            dst[good] = np.where((score[good] < .85*neutral[good]) & (score[good] < 9.), j, -1)
        residual[rr] = np.where(eligible[rr] & np.isfinite(best), best, -1.)
        for j in range(k):
            take = dst == j
            if take.any():
                sy[j] += np.sum(ww[take]*a[take], axis=0, dtype=np.float64)
                sw[j] += np.sum(ww[take], axis=0, dtype=np.float64)
    return labels, residual, np.divide(sy, sw, out=np.full_like(sy, np.nan), where=sw>0).astype(np.float32)


def centroids(c, m, labels, k, columns, floor):
    b = c.shape[1]
    yy = np.full((k, b), np.nan, np.float32)
    se = np.full_like(yy, np.nan)
    for j in range(k):
        idx = np.flatnonzero(labels == j)
        if idx.size < MIN_GROUP:
            continue
        need = max(4, (idx.size+3)//4)
        width = max(1, TILE//idx.size)
        for cc in tiles(columns.size, width):
            js = columns[cc]
            z = c[np.ix_(idx, js)]
            good = m[np.ix_(idx, js)]
            n = good.sum(0)
            z[~good] = np.nan
            center = nanmed(z)
            mad = 1.4826*nanmed(np.abs(z-center))
            clip = np.maximum(2.5*mad, floor)
            est = np.nansum(np.clip(z, center-clip, center+clip), axis=0, dtype=np.float64)/np.maximum(n, 1)
            yy[j, js] = np.where(n >= need, est, np.nan)
            se[j, js] = np.where(n >= need, np.sqrt(floor**2+mad**2/np.maximum(n,1)), np.nan)
    return yy, se


def signs(a, threshold):
    return np.where(a > threshold, 1, np.where(a < -threshold, -1, 0))


def coherent(delta, error, blocks):
    count = 0
    for a, z in blocks:
        d = delta[a:z]
        t = np.maximum(.10, 1.15*error[a:z])
        sign = signs(d, t)
        if max(np.count_nonzero(sign==1), np.count_nonzero(sign==-1)) >= max(2, (z-a+1)//2):
            count += 1
    return count >= 2


def stable_assign(c, v, orig, yy, columns, require_holdout):
    # Paired distances for the original label versus each alternative on their intersection.
    out = orig.copy()
    k = yy.shape[0]
    need = max(2, (columns.size+7)//8)
    for j in range(k):
        idx = np.flatnonzero(orig == j)
        if not idx.size:
            continue
        keep = np.ones(idx.size, bool)
        for alt in range(-1, k):
            if alt == j:
                continue
            both = np.isfinite(yy[j, columns])
            if alt >= 0:
                both &= np.isfinite(yy[alt, columns])
            cols = columns[both]
            if cols.size < need:
                keep[:] = False
                break
            ai = yy[j, cols]
            bi = yy[alt, cols] if alt >= 0 else 0.
            for rr in tiles(idx.size, max(1, TILE//max(1, cols.size))):
                nn = np.zeros(rr.stop-rr.start, np.int64)
                own = np.zeros(nn.size, np.float64)
                other = np.zeros_like(own)
                for cc in tiles(cols.size, max(1, TILE//max(1, nn.size))):
                    js = cols[cc]
                    v0 = v[np.ix_(idx[rr], js)]
                    cc0 = c[np.ix_(idx[rr], js)]
                    wt = np.divide(1., v0, out=np.zeros_like(v0), where=v0>0)
                    nn += np.count_nonzero(wt, axis=1)
                    own += np.sum(wt*(cc0-ai[cc])**2, axis=1, dtype=np.float64)
                    other += np.sum(wt*(cc0-(bi[cc] if alt>=0 else 0.))**2, axis=1, dtype=np.float64)
                margin = .06 if require_holdout else .10
                keep[rr] &= (nn>=need) & (own < 6.*nn) & (own+margin*nn < other)
        out[idx[~keep]] = -1
    return out


def fit_partition(c, v, m, positive, cal, cuts, max_k=8):
    s, b = c.shape
    nonnormal = positive & ~cal.used
    choice, hold, held_blocks = blocks_for_split(b, cuts)
    allcols = np.arange(b)
    all_blocks = [(i, min(i+4,z)) for a,z in zip(cuts[:-1],cuts[1:]) for i in range(a,z,4) if min(i+4,z)-i >= 2]
    empty = np.full(s, -1, np.int32)
    y, w = summarize(c, v, choice)
    eligible = np.zeros(s, bool)
    power = np.zeros(s, np.float32)
    for rr in tiles(s, max(1, TILE//max(1, len(choice)))):
        num = np.count_nonzero(w[rr], axis=1)
        power[rr] = np.sum(w[rr]*y[rr]**2, axis=1)/np.maximum(num,1)
        eligible[rr] = nonnormal[rr] & (num >= 2) & (power[rr] > .36)
    best = empty
    reached = 0
    pooled = 0
    cap = min(max_k, int(eligible.sum())//MIN_GROUP)
    if cap:
        ei = np.flatnonzero(eligible)
        rank = int(.85*(ei.size-1))
        pivot = np.partition(power[ei], rank)[rank]
        first = ei[np.argmax(power[ei] >= pivot)]
        center = np.where(w[first]>0, y[first], np.nan)[None, :]
        hc = np.flatnonzero(hold)
        residual = power
        for k in range(1, cap+1):
            if k > 1:
                seed = int(np.argmax(np.where(eligible, residual, -1.)))
                center = np.vstack((center, np.where(w[seed]>0, y[seed], np.nan)))
            for sweep in range(4):
                lab, residual, updated = proposal_pass(y, w, eligible, center)
                if sweep < 3:
                    any_support = np.isfinite(updated).any(1)
                    center[any_support] = updated[any_support]
            counts = np.bincount(lab[lab>=0], minlength=k)
            if np.any(counts < MIN_GROUP):
                if k == 1:
                    continue
                break
            if k > 1:
                reached = int(eligible.sum())
                hy, he = centroids(c,m,lab,k,hc,cal.floor)
                separates = all(coherent(hy[j]-hy[i], np.hypot(he[j],he[i]), held_blocks) for j in range(k) for i in range(j))
                if not separates:
                    break
                lab = stable_assign(c,v,lab,hy,hc,True)
                del hy, he
                if np.any(np.bincount(lab[lab>=0], minlength=k)<MIN_GROUP):
                    break
            fy, fe = centroids(c,m,lab,k,allcols,cal.floor)
            if not all(coherent(fy[j], fe[j], all_blocks) for j in range(k)):
                if k == 1:
                    continue
                break
            test = stable_assign(c,v,lab,fy,allcols,False)
            del fy, fe
            if np.any(np.bincount(test[test>=0], minlength=k)<MIN_GROUP):
                if k == 1:
                    continue
                break
            best = test
            if k == 1:
                pooled = int(np.count_nonzero(best>=0))
    elif b >= 4 and nonnormal.sum() >= MIN_GROUP:
        # No legal split summaries: pooled candidate still requires two full-axis departures.
        test = np.where(nonnormal, 0, -1).astype(np.int32)
        fy, fe = centroids(c,m,test,1,allcols,cal.floor)
        if coherent(fy[0],fe[0],all_blocks):
            test = stable_assign(c,v,test,fy,allcols,False)
            if np.count_nonzero(test>=0)>=MIN_GROUP:
                best = test
                pooled = np.count_nonzero(best>=0)
    denom = int(nonnormal.sum())
    final = int(np.count_nonzero(best>=0))
    diag('branch_coverage', 2, selected=reached, eligible=denom)
    diag('intervention', 2, selected=int(eligible.sum()), eligible=denom, changed=final if cap else 0, threshold=.36)
    diag('intervention', 5, selected=final, eligible=denom, changed=final)
    diag('intervention', 6, selected=pooled, eligible=denom, changed=pooled)
    return best


def get_runs(y, e, chr_start, joint=None, breaks=None):
    support = np.isfinite(y) & np.isfinite(e)
    if joint is not None:
        support &= joint
    new = chr_start.copy()
    new[1:] |= ~support[:-1] | (np.abs(y[1:]-y[:-1]) > .16) | (signs(y[1:],.12)!=signs(y[:-1],.12))
    if breaks is not None:
        new |= breaks
    ix = np.flatnonzero(support)
    if not ix.size:
        return np.empty((0, 3), np.float64), new
    flag = new[ix]
    flag[0] = True
    starts = np.flatnonzero(flag)
    lengths = np.diff(np.r_[starts, ix.size])
    v = np.maximum(e[ix].astype(np.float64), .10)**2
    w = 1./v
    sw = np.add.reduceat(w, starts)
    means = np.add.reduceat(w*y[ix], starts)/sw
    se = np.sqrt(lengths/sw)
    return np.column_stack((means,se,lengths)), new


def root_grid(runs):
    costs = np.zeros((2,5), np.float64)
    fits = np.zeros_like(costs)
    for rr in tiles(len(runs), 2048):
        y,e,length = runs[rr].T
        wt = np.sqrt(np.minimum(length, 8))
        for i, root in enumerate((2,4)):
            copy = np.arange(9)
            mean = np.log2(np.maximum(copy,.25)/root)
            edit = .18*np.abs(copy-root)
            for j,a in enumerate((0.,-.2,.2,-.4,.4)):
                d = np.abs((y[:,None]-mean[None,:]+a)/e[:,None])
                err = np.where(d<=1.5,.5*d*d,1.5*(d-.75))
                costs[i,j] += np.dot(wt, np.min(err+edit, axis=1))
                fits[i,j] += np.dot(wt, np.min(err, axis=1))
    costs += .4*(np.array([0.,-.2,.2,-.4,.4])/.4)**2
    win = costs.argmin(1)
    best = costs[np.arange(2), win]
    return best[0]-best[1], win, float(abs(fits[0].min()-fits[1].min()))


def history_contrast(runs, domain):
    if len(runs)<4 or runs[:,2].sum()<max(8,(domain+4)//5):
        return 0., False, False
    d, win, fit_gap = root_grid(runs)
    l, _, _ = root_grid(runs[::2])
    r, _, _ = root_grid(runs[1::2])
    same = abs(d) >= .25 and np.sign(l)==np.sign(r)==np.sign(d) and min(abs(l),abs(r))>=.08
    resolved = bool(same and win[int(d>0)]<3 and fit_gap>=.20)
    return d, True, resolved


def report_history_support(*, k, b, finite_scores,
                           singleton_bins, singleton_fits, singleton_runs, terminal_changed,
                           shared_bins, shared_fits, shared_runs, common_selected, common_changed,
                           terminal_min=None, terminal_median=None, terminal_max=None,
                           common_median=None):
    """Emit the seven history records shared by fitted and no-attempt paths."""
    terminal_margin = {}
    if terminal_min is not None:
        terminal_margin = dict(statistic_min=terminal_min, statistic_median=terminal_median,
                               statistic_max=terminal_max)
    common_margin = {} if common_median is None else dict(statistic_median=common_median)
    diag('branch_coverage', 3, selected=finite_scores, eligible=k)
    diag('branch_coverage', 9, selected=singleton_bins, eligible=k*b)
    diag('branch_applied', 9, selected=singleton_fits, entries=singleton_runs)
    diag('intervention', 9, selected=singleton_fits, eligible=k, changed=terminal_changed,
         threshold=0., **terminal_margin)
    diag('branch_coverage', 10, selected=shared_bins, eligible=k*b)
    diag('branch_applied', 10, selected=shared_fits, entries=shared_runs)
    diag('intervention', 10, selected=common_selected, eligible=int(k>1), changed=common_changed,
         threshold=0., **common_margin)


def histories(c, m, labels, cal, cuts):
    k = int(labels.max(initial=-1))+1
    scores = np.full(k, np.nan, np.float32)
    valid = np.zeros(k, bool)
    resolved = np.zeros(k, bool)
    contrast = np.zeros(k)
    common = False
    b = c.shape[1]
    # Count each clone's represented bins once per comparison, not once per root or fold.
    singleton_runs = singleton_bins = shared_runs = shared_bins = shared_adequate = 0
    terminal_changed = common_changed = 0
    terminal_margin = {}
    common_margin = {}
    if k and cal.used.any():
        yy, se = centroids(c,m,labels,k,np.arange(b),cal.floor)
        chr_start = np.zeros(b,bool)
        chr_start[cuts[:-1]] = True
        shared = np.isfinite(yy).all(0)
        breaks = np.zeros(b,bool)
        for j in range(k):
            runs, flags = get_runs(yy[j],se[j],chr_start)
            singleton_runs += len(runs)
            singleton_bins += int(runs[:,2].sum())
            contrast[j], valid[j], resolved[j] = history_contrast(runs,b)
            breaks |= flags
        if k>1 and resolved.all():
            common = True
            for j in range(k):
                runs, _ = get_runs(yy[j],se[j],chr_start,shared,breaks)
                shared_runs += len(runs)
                shared_bins += int(runs[:,2].sum())
                d, has, rep = history_contrast(runs,b)
                shared_adequate += int(has)
                common &= bool(has and rep and np.sign(d)==np.sign(contrast[j]))
        signed = np.where(resolved, np.clip(contrast/2.,-12.,12.), 0.)
        terminal_changed = np.count_nonzero(signed)
        if k==1:
            # One event hypothesis: common and terminal are observationally identical.
            logits = np.log([.65,.35]) + np.r_[0., signed]
            terminal_vs_none = logits[1:] - logits[0]
            p = np.exp(logits-logits.max()); p /= p.sum()
            scores[valid] = p[1]
        else:
            logits = np.log(np.r_[.65,.15,np.full(k,.20/k)])
            logits[2:] += signed
            # Without replicated intersection use no additive common evidence.
            common_prior_logit = logits[1]
            logits[1] += signed.sum() if common else 0.
            common_changed = int(logits[1] != common_prior_logit)
            common_margin = dict(statistic_median=logits[1]-logits[0])
            terminal_vs_none = logits[2:] - logits[0]
            p = np.exp(logits-logits.max()); p /= p.sum()
            marg = p[1] + p[2:]
            if not common:
                # If singletons favor an event in multiple branches but do not
                # identify a shared history, attenuate ancestry marginals.
                uncertainty = .5 if np.count_nonzero(signed>0)>1 else min(.25, float(p[1]))
                marg = (1.-uncertainty)*marg + uncertainty*.5
            scores[valid] = marg[valid]
        scores[valid & ~resolved] = .5
        terminal_margin = dict(statistic_min=terminal_vs_none.min(),
                               statistic_median=np.median(terminal_vs_none),
                               statistic_max=terminal_vs_none.max())
    vals = contrast[valid]
    diag('intervention', 3, selected=valid.sum(), eligible=k, changed=np.count_nonzero(np.isfinite(scores)&(scores!=.5)), threshold=.25, statistic_min=vals.min() if vals.size else 0., statistic_median=np.median(vals) if vals.size else 0., statistic_max=vals.max() if vals.size else 0.)
    report_history_support(
        k=k, b=b, finite_scores=np.count_nonzero(np.isfinite(scores)),
        singleton_bins=singleton_bins, singleton_fits=valid.sum(), singleton_runs=singleton_runs,
        terminal_changed=terminal_changed, shared_bins=shared_bins, shared_fits=shared_adequate,
        shared_runs=shared_runs, common_selected=int(common), common_changed=common_changed,
        terminal_min=terminal_margin.get('statistic_min'),
        terminal_median=terminal_margin.get('statistic_median'),
        terminal_max=terminal_margin.get('statistic_max'),
        common_median=common_margin.get('statistic_median'),
    )
    return np.arange(k,dtype=np.int32),scores


def genomic(c, v, m, cuts):
    # Overwrite the uncertainty plane only after clones and histories are frozen.
    s = c.shape[0]
    n = 0
    pulled = 0
    mass = 0.
    for a,z in zip(cuts[:-1],cuts[1:]):
        mid = a+(z-a+1)//2
        for rr in tiles(s, max(1,TILE//max(1,z-a))):
            for l,h in ((a,mid),(mid,z)):
                if h<=l:
                    continue
                num = np.zeros(rr.stop-rr.start,np.float64)
                den = np.zeros_like(num)
                for cc in tiles(h-l,max(1,TILE//max(1,num.size))):
                    jj = slice(l+cc.start,l+cc.stop)
                    vv = v[rr,jj]
                    w = np.divide(1.,vv,out=np.zeros_like(vv),where=m[rr,jj])
                    num += np.sum(w*c[rr,jj],axis=1,dtype=np.float64)
                    den += np.sum(w,axis=1,dtype=np.float64)
                half = np.divide(num,den,out=np.zeros_like(num),where=den>0)[:,None]
                # For cross-tile windows preserve the original left neighbor variance.
                left = None if l==a else boundary
                for cc in tiles(h-l,max(1,TILE//max(1,num.size))):
                    i,j = l+cc.start,l+cc.stop
                    vv = v[rr,i:j]
                    ok = m[rr,i:j]
                    w = np.divide(1.,vv,out=np.zeros_like(vv),where=ok)
                    yc = c[rr,i:j]
                    n0 = w*yc
                    n1, d1 = n0.copy(), w.copy()
                    n1[:,1:] += n0[:,:-1]; d1[:,1:] += w[:,:-1]
                    n1[:,:-1] += n0[:,1:]; d1[:,:-1] += w[:,1:]
                    if left is not None:
                        n1[:,0] += left*c[rr,i-1]; d1[:,0] += left
                    if j<z:
                        wr = np.divide(1.,v[rr,j],out=np.zeros(num.size,np.float32),where=m[rr,j])
                        n1[:,-1] += wr*c[rr,j]; d1[:,-1] += wr
                    left = w[:,-1].copy()
                    local = np.divide(n1,d1,out=np.zeros_like(n1),where=d1>0)
                    blend = (local*half>=0) & ((np.abs(local)<.25)|(np.abs(half)>=.7*np.abs(local))) & (den[:,None]>0)
                    sm = np.where(blend,.75*local+.25*half,local)
                    retain = TAU**2/(TAU**2+vv)
                    n += int(ok.sum()); mass += float(np.sum(retain,where=ok,dtype=np.float64))
                    val = np.where(ok,retain*sm,0.)
                    pulled += int(np.count_nonzero(ok & (val!=sm)))
                    vv[:] = val
                boundary = left
    diag('shrinkage', 1, entries=n, entries_pulled=pulled, mean_own_weight=mass/max(1,n), tau=TAU)
    return v


def patch(rgb, xy):
    if not np.isfinite(xy).all():
        return None
    x,y = xy
    if not (0<=x<rgb.shape[1] and 0<=y<rgb.shape[0]):
        return None
    x,y = int(np.floor(x+.5)),int(np.floor(y+.5))
    pieces = []
    for r in (4,9):
        if x-r<0 or y-r<0 or x+r>=rgb.shape[1] or y+r>=rgb.shape[0]:
            return None
        p = rgb[y-r:y+r+1,x-r:x+r+1]
        od = -np.log((p.astype(np.float32)+1.)/256.)
        keep = (od.mean(2)>.10)&(od.max(2)<4.8)
        if keep.mean()<.22:
            return None
        he = od @ np.array([[.65,.07],[.70,.99],[.29,.11]],np.float32)
        a = he[keep]
        gh = np.abs(np.diff(he[:,:,0],axis=0))[keep[1:] & keep[:-1]]
        gw = np.abs(np.diff(he[:,:,0],axis=1))[keep[:,1:] & keep[:,:-1]]
        if not gh.size or not gw.size:
            return None
        pieces.extend([*a.mean(0),*a.std(0),gh.mean(),gw.mean(),keep.mean()])
    return np.array(pieces,np.float32)


def micrograph(xy, c, m, ids, embedding, width):
    n = len(ids)
    delta = xy[:,None]-xy[None,:]
    near = np.hypot(delta[:,:,0],delta[:,:,1])
    score = np.full((n,n),np.inf)
    for i in range(n):
        pool = np.argsort(near[i],kind='stable')
        for j in [j for j in pool if j!=i][:10]:
            if near[i,j]>1.5*width:
                continue
            count, err = 0, 0.
            for cc in tiles(c.shape[1],TILE):
                ok = m[ids[i],cc]&m[ids[j],cc]
                a = c[ids[i],cc][ok]-c[ids[j],cc][ok]
                count += a.size
                err += float(np.dot(a,a))
            if count>=max(1,(c.shape[1]+9)//10) and err/count<.35**2:
                score[i,j] = near[i,j]/width + np.sqrt(err/count)/.35
    score = np.where(np.isfinite(score)&np.isfinite(score.T),(score+score.T)*.5,np.inf)
    def select(a):
        # Greedy undirected b-matching on the same bounded candidate edges.
        i,j = np.triu_indices(n,1)
        g = np.zeros((n,n),bool)
        deg = np.zeros(n,np.int32)
        for k in np.argsort(a[i,j],kind='stable'):
            u,w = i[k],j[k]
            if not np.isfinite(a[u,w]):
                break
            if deg[u]<3 and deg[w]<3:
                g[u,w]=g[w,u]=True
                deg[u]+=1; deg[w]+=1
        return g
    base = select(score)
    if embedding is None:
        return base,base
    for i in range(n):
        if embedding[i] is None:
            continue
        for j in range(i+1,n):
            if embedding[j] is not None and np.isfinite(score[i,j]):
                t = .65*min(3.,float(np.sqrt(np.mean((embedding[i]-embedding[j])**2))))
                score[i,j] += t
                score[j,i] += t
    return base,select(score)


def spatial(cna,c,m,positive,coord,section,spatial_valid,rgb,xy,img_mask,image_on):
    eligible = spatial_valid & positive & np.isfinite(coord).all(1)
    idx = np.flatnonzero(eligible)
    order = idx[np.argsort(section[idx],kind='stable')]
    breaks = np.flatnonzero(section[order[1:]]!=section[order[:-1]])+1
    nv=edges=diff_edge=changed=diff_img=0
    amt=img_amt=0.
    for ss in np.split(order,breaks):
        if not ss.size:
            continue
        points = coord[ss].astype(np.float64)
        sample = np.arange(0,ss.size,max(1,(ss.size+511)//512))[:512]
        oq = np.quantile(points[sample],[.05,.95],axis=0)
        width = max(1e-8, 4.*float(np.linalg.norm(oq[1]-oq[0]))/max(4.,np.sqrt(ss.size)))
        loc = np.floor((points-oq[0])/width)
        sort = np.lexsort((points[:,1],points[:,0],loc[:,1],loc[:,0]))
        center=spread=None
        if image_on:
            fs = [patch(rgb,xy[ss[j]]) for j in sample if img_mask[ss[j]]]
            fs = [f for f in fs if f is not None]
            if len(fs)>=4:
                f=np.stack(fs)
                center=np.median(f,axis=0)
                spread=np.maximum(.04,1.4826*np.median(np.abs(f-center),axis=0))
        a=0
        while a<ss.size:
            z=a+1
            while z<ss.size and z-a<32 and np.array_equal(loc[sort[a]],loc[sort[z]]):
                z+=1
            q=sort[a:z]; ids=ss[q]; a=z
            embedding=None
            if image_on:
                fs=[patch(rgb,xy[i]) if img_mask[i] else None for i in ids]
                nv+=sum(f is not None for f in fs)
                if center is not None:
                    embedding=[None if f is None else np.clip((f-center)/spread,-5.,5.) for f in fs]
            if len(ids)<2:
                continue
            base,use=micrograph(points[q],c,m,ids,embedding,width)
            edge_diff=np.any(base!=use,axis=1)
            edges+=int(np.count_nonzero(use.any(1)))
            diff_edge+=int(edge_diff.sum())
            if not use.any() and not base.any():
                continue
            row_changed=np.zeros(len(ids),bool)
            image_changed=np.zeros(len(ids),bool)
            for cc in tiles(c.shape[1],max(1,TILE//len(ids))):
                z0=cna[ids,cc]
                ok=m[ids,cc]
                for i in range(len(ids)):
                    def update(adj):
                        neigh=ok[adj[i]]
                        nn=neigh.sum(0)
                        sm=np.sum(z0[adj[i]],axis=0,where=neigh,dtype=np.float64)
                        step=np.divide(sm,nn,out=np.zeros_like(sm),where=nn>0)-z0[i]
                        return np.asarray(z0[i]+np.where(ok[i]&(nn>0),.15*step,0.),np.float32)
                    val=update(use)
                    old=z0[i]
                    row_changed[i] |= np.any(val!=old)
                    amt+=float(np.abs(val-old).sum(dtype=np.float64))
                    if edge_diff[i]:
                        base_val=update(base)
                        image_changed[i] |= np.any(val!=base_val)
                        img_amt+=float(np.abs(val-base_val).sum(dtype=np.float64))
                    cna[ids[i],cc]=val
            changed+=int(row_changed.sum()); diff_img+=int(image_changed.sum())
    diag('intervention', 4, selected=edges, eligible=idx.size, changed=changed, threshold=.35, mean_absolute_change=amt/max(1,idx.size*cna.shape[1]))
    diag('branch_coverage', 7, selected=nv, eligible=idx.size)
    diag('branch_coverage', 8, selected=diff_edge, eligible=idx.size)
    diag('intervention', 7, selected=diff_edge, eligible=idx.size, changed=diff_img, mean_absolute_change=img_amt/max(1,idx.size*cna.shape[1]))


def estimate(d, max_k=8):
    x=d['counts']
    if x.ndim!=2 or x.dtype.kind not in 'iu':
        raise ValueError('counts must be integer (spots,genes)')
    s,g=x.shape
    obs=mask(d['count_mask'],x.shape,'count_mask')
    supplied=mask(d['reference_mask'],(s,),'reference_mask') if 'reference_mask' in d else np.zeros(s,bool)
    inv,genes,ends,cuts=axis(d,g)
    b=inv.size
    coord,section=d['coordinates'],d['section_ids']
    if coord.shape!=(s,2) or coord.dtype.kind not in 'iuf' or section.shape!=(s,) or section.dtype.kind not in 'SUifu':
        raise ValueError('invalid spatial axes')
    spatial_valid=mask(d['spatial_valid_mask'],(s,),'spatial_valid_mask') if 'spatial_valid_mask' in d else np.ones(s,bool)
    rgb=d['image_rgb']; xy=d['image_coordinates']; avail=d['image_available']
    im=mask(d['image_mask'],(s,),'image_mask')
    if rgb.ndim!=3 or rgb.shape[2]!=3 or rgb.dtype!=np.uint8 or xy.shape!=(s,2) or xy.dtype.kind not in 'iuf' or avail.shape!=() or avail.dtype.kind!='b':
        raise ValueError('invalid image arrays')
    dep,scale=depth_and_scale(x,obs,genes)
    positive=dep>0
    labels=np.full(s,-1,np.int32)
    ids=np.empty(0,np.int32); scores=np.empty(0,np.float32)
    if not positive.any():
        cna=np.zeros((s,b),np.float32); call=np.zeros((s,b),bool); used=np.zeros(s,bool)
        for k in (1,2,3,4,5,6,7):
            diag('intervention',k,selected=0,eligible=0,changed=0)
        report_history_support(
            k=0, b=b, finite_scores=0,
            singleton_bins=0, singleton_fits=0, singleton_runs=0, terminal_changed=0,
            shared_bins=0, shared_fits=0, shared_runs=0, common_selected=0, common_changed=0,
        )
    else:
        fac=np.divide(scale,dep,out=np.zeros_like(dep),where=positive)
        del dep
        cal,c,v,m,call=calibrate(x,obs,supplied,fac,scale,inv,genes,ends,cuts)
        del x,obs,fac,genes,ends
        labels=fit_partition(c,v,m,positive,cal,cuts,max_k=max_k)
        ids,scores=histories(c,m,labels,cal,cuts)
        used=cal.used
        del cal
        cna=genomic(c,v,m,cuts)
        spatial(cna,c,m,positive,coord,section,spatial_valid,rgb,xy,im,bool(avail))
        del c,m,v
        if not np.array_equal(inv,np.arange(b)):
            cna=cna[:,inv].copy(order='C')
            call=call[:,inv].copy(order='C')
    return dict(relative_cna=cna,callable_mask=call,clone_labels=labels,wgd_clone_ids=ids,wgd_score=scores,normal_reference_mask=used)


def main(argv=None):
    p=argparse.ArgumentParser()
    p.add_argument('--input',required=True)
    p.add_argument('--output',required=True)
    args=p.parse_args(argv)
    try:
        with np.load(args.input,allow_pickle=False) as d:
            out=estimate(d)
        for rr in tiles(out['relative_cna'].shape[0],max(1,TILE//max(1,out['relative_cna'].shape[1]))):
            if not np.isfinite(out['relative_cna'][rr]).all():
                raise ValueError('nonfinite CNA')
        if (np.isinf(out['wgd_score']).any() or np.any(out['normal_reference_mask'] & (out['clone_labels']>=0)) or not np.array_equal(np.unique(out['clone_labels'][out['clone_labels']>=0]),out['wgd_clone_ids'])):
            raise ValueError('invalid clone axis')
        with open(args.output,'wb') as save:
            np.savez_compressed(save,**out)
        return 0
    except (TypeError,ValueError,KeyError,OSError) as exc:
        print('candidate input/output error: '+str(exc),file=sys.stderr)
        return 2


if __name__=='__main__':
    sys.exit(main())
