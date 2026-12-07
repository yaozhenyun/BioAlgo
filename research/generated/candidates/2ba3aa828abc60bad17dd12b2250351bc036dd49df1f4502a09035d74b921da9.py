#!/usr/bin/env python3
"""Host-bin RNA CNA and a matched soft-assignment/refit experiment."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '2'
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['MKL_NUM_THREADS'] = '2'
import argparse
import json
import sys
import warnings
import numpy as np
from scipy.special import logsumexp, expit, gammaln, xlogy
from scipy.spatial import cKDTree

F = np.array([.35, .55, .75, .95])
THETA = np.arange(-20, 15, dtype=float) / 8
THETA = THETA[THETA != 0]
RAT = 1 + F[:, None] * np.expm1(np.log(2.) * THETA)[None, :]
PSEUDO_FRAC = .035
LOG2 = np.log(2.)
G_TILE = 512


def med(x, axis=None):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmedian(x, axis=axis)


def spans(chrom):
    p = np.r_[0, np.flatnonzero(chrom[1:] != chrom[:-1])+1, len(chrom)]
    return list(zip(p[:-1], p[1:])) if len(chrom) else []


def batches(rows, width):
    n = max(1, min(128, 350000 // max(1, width)))
    for j in range(0, len(rows), n):
        yield rows[j:j+n]


def vec(x, n, kinds, name):
    if x.shape != (n,) or x.dtype.kind not in kinds:
        raise ValueError('invalid axis or dtype: ' + name)
    return x


class Input:
    def __init__(self, f):
        self.y, self.m = f['counts'], f['count_mask']
        if self.y.ndim != 2 or self.y.dtype.kind not in 'iu' or self.m.dtype.kind != 'b' or self.m.shape != self.y.shape:
            raise ValueError('invalid counts or count_mask')
        self.s, self.g = self.y.shape
        self.ref = vec(f['reference_mask'], self.s, 'b', 'reference_mask')
        self.sid = vec(f['spot_ids'], self.s, 'USiu', 'spot_ids')
        self.sec = vec(f['section_ids'], self.s, 'USiu', 'section_ids')
        ids = vec(f['gene_ids'], self.g, 'USiu', 'gene_ids')
        vec(f['chromosomes'], self.g, 'USiu', 'chromosomes')
        gs = vec(f['starts'], self.g, 'iuf', 'starts')
        ge = vec(f['ends'], self.g, 'iuf', 'ends')
        bid = f['bin_ids']
        if bid.ndim != 1:
            raise ValueError('invalid bin_ids')
        self.b = len(bid)
        vec(bid, self.b, 'USiu', 'bin_ids')
        self.chrom = vec(f['bin_chromosomes'], self.b, 'USiu', 'bin_chromosomes')
        start = vec(f['bin_starts'], self.b, 'iuf', 'bin_starts')
        end = vec(f['bin_ends'], self.b, 'iuf', 'bin_ends')
        bc = vec(f['bin_gene_counts'], self.b, 'iu', 'bin_gene_counts')
        gb = vec(f['gene_to_bin'], self.g, 'iu', 'gene_to_bin')
        if np.any(gb < 0) or np.any(gb >= self.b):
            raise ValueError('gene_to_bin out of bounds')
        if np.any(bc <= 0) or not np.array_equal(np.bincount(gb.astype(np.intp), minlength=self.b), bc):
            raise ValueError('host gene/bin membership does not match bin_gene_counts')
        if (not all(np.isfinite(v).all() for v in (gs, ge, start, end)) or np.any(ge < gs)
                or np.any(end < start) or len(np.unique(bid)) != self.b or len(np.unique(ids)) != self.g):
            raise ValueError('invalid genomic intervals or duplicate IDs')
        self.ch = spans(self.chrom)
        if len(self.ch) != len(np.unique(self.chrom)):
            raise ValueError('chromosome appears in multiple host runs')
        for l, h in self.ch:
            if np.any(start[l+1:h] < start[l:h-1]):
                raise ValueError('bin starts are not ordered within chromosome')
        # Bounding intervals may overlap. Neither interval ends nor gene coordinates determine adjacency.
        order = np.lexsort((ids, gb))
        self.tiles = []
        for j in range(0, self.g, G_TILE):
            ix = order[j:j+G_TILE]
            groups = gb[ix].astype(np.intp)
            cuts = np.r_[0, np.flatnonzero(np.diff(groups))+1]
            self.tiles.append((ix, cuts, groups[cuts]))
        self.rows = np.lexsort((self.sid, self.sec))
        self.d = np.zeros(self.s)
        for rr in batches(self.rows, G_TILE):
            for j in range(0, self.g, G_TILE):
                y = self.y[rr, j:j+G_TILE]
                m = self.m[rr, j:j+G_TILE]
                if np.any(y < 0):
                    raise ValueError('negative count')
                self.d[rr] += np.sum(y, where=m, axis=1, dtype=np.float64)
        self.coords = self.xy(f, 'coordinates')
        self.spatial = vec(f.get('spatial_valid_mask', np.ones(self.s, bool)), self.s, 'b', 'spatial_valid_mask')
        self.ixy = self.xy(f, 'image_coordinates')
        self.imask = vec(f.get('image_mask', np.zeros(self.s, bool)), self.s, 'b', 'image_mask')
        av = f.get('image_available', np.array(False))
        if av.shape != () or av.dtype.kind != 'b':
            raise ValueError('invalid image_available')
        self.image = f.get('image_rgb', np.empty((0, 0, 3), np.uint8))
        if self.image.ndim != 3 or self.image.shape[2] != 3 or self.image.dtype != np.uint8:
            raise ValueError('invalid image_rgb')
        if bool(av) != (min(self.image.shape[:2]) > 0) or (not bool(av) and self.imask.any()):
            raise ValueError('inconsistent image availability')
        self.av = bool(av)

    def xy(self, f, name):
        x = f.get(name, np.full((self.s, 2), np.nan))
        if x.shape != (self.s, 2) or x.dtype.kind not in 'iuf':
            raise ValueError('invalid ' + name)
        return x

    def mean(self, rows, L, pilot=False):
        rows = rows[self.d[rows] > 0]
        out = np.full(self.g, np.nan)
        pos = np.zeros(self.g) if pilot else None
        for ix, _, _ in self.tiles:
            den, num = np.zeros(len(ix)), np.zeros(len(ix))
            if pilot:
                pd, pn = np.zeros(len(ix)), np.zeros(len(ix))
            for rr in batches(rows, G_TILE):
                m = self.m[np.ix_(rr, ix)]
                y = self.y[np.ix_(rr, ix)]
                x = np.where(m, y, 0) * (L / self.d[rr, None])
                num += x.sum(axis=0)
                den += m.sum(axis=0)
                if pilot:
                    pd += (x > 0).sum(axis=0)
                    pn += x.sum(axis=0)
            out[ix] = np.divide(num, den, out=np.full(len(ix), np.nan), where=den > 0)
            if pilot:
                pos[ix] = pn / np.maximum(pd, 1)
        return out, pos

    def pair(self, rr, mu, fallback=None):
        # R and T always have the same gene intersection. Measured zero is not missing.
        r = np.zeros((len(rr), self.b))
        t = np.zeros_like(r)
        assayed = np.zeros(r.shape, bool) if fallback is not None else None
        for ix, cuts, groups in self.tiles:
            m = self.m[np.ix_(rr, ix)]
            y = self.y[np.ix_(rr, ix)]
            v = mu[ix]
            g = np.isfinite(v)
            if fallback is None:
                m &= g[None, :]
                v = np.where(g, v, 0.)
            else:
                v = np.where(g, v, fallback[ix])
                assayed[:, groups] |= np.logical_or.reduceat(m, cuts, axis=1)
            r[:, groups] += np.add.reduceat(np.where(m, y, 0), cuts, axis=1, dtype=np.float64)
            t[:, groups] += np.add.reduceat(m * v, cuts, axis=1)
        return r, t, assayed


def bounded_sample(rows, limit):
    if len(rows) <= limit:
        return rows
    return rows[np.linspace(0, len(rows)-1, limit, dtype=int)]


def pseudo(d, rows, mu):
    rows = bounded_sample(rows, min(128, max(1, 900000 // max(d.b, 1))))
    if not len(rows):
        return 1.e-5
    _, t, _ = d.pair(rows, mu)
    return PSEUDO_FRAC * (float(np.median(t[t > 0])) if np.any(t > 0) else 0.) + 1.e-5


def provisional(d, rows, mu, L):
    p = pseudo(d, rows, mu)
    arms = [(a, b, j) for j, (l, h) in enumerate(d.ch)
            for a, b in ((l, (l+h+1)//2), ((l+h+1)//2, h)) if b > a]
    burden = np.full(len(rows), np.inf)
    # Keep arm summaries bounded by row tiles as well as feature axis. A human genome has few arms.
    sa = np.full((len(rows), len(arms)), np.nan, np.float32)
    sb = np.full_like(sa, np.nan)
    i = 0
    for rr in batches(rows, d.b):
        r, t, _ = d.pair(rr, mu)
        a = d.d[rr] / L
        z = np.log2((r/a[:, None] + p)/(t+p))
        z[t <= 0] = np.nan
        burden[i:i+len(rr)] = np.nan_to_num(med(abs(z), 1), nan=np.inf)
        for k, (l, h, _) in enumerate(arms):
            for dest, cols in ((sa, slice(l, h, 2)), (sb, slice(l+1, h, 2))):
                if cols.start >= h:
                    continue
                x, e = r[:, cols], t[:, cols]
                x = np.sum(x, axis=1, where=e > 0)
                e = np.sum(e, axis=1) * a
                log = np.log2((x+1)/(e+1))
                # Subtract a conservative shot-noise allowance only for the orientation screen.
                signed = np.sign(log) * np.maximum(abs(log) - .6/(LOG2*np.sqrt(e+1)), 0.)
                dest[i:i+len(rr), k] = np.where(e >= 8., signed, np.nan)
        i += len(rr)
    return burden, sa, sb, np.asarray([j for _, _, j in arms], int)


def lower_event_set(a, b, folds):
    n = len(a)
    if n < 16 or len(np.unique(folds)) < 4:
        return np.zeros(n, bool)
    features = []
    for x in (a, b):
        for parity in (0, 1):
            v = x[:, folds % 2 == parity]
            ok = np.isfinite(v)
            value = np.sqrt(np.sum(np.where(ok, np.minimum(v*v, 1.), 0.), axis=1) / np.maximum(1, ok.sum(axis=1)))
            enough = ok.sum(axis=1) >= 2
            if enough.sum() < max(12, n//2):
                return np.zeros(n, bool)
            features.append(np.where(enough, value, np.inf))
    support = np.isfinite(features).all(axis=0)
    if support.sum() < 12:
        return np.zeros(n, bool)
    low = [support & (v <= np.quantile(v[support], .50)) for v in features]
    keep = np.logical_and.reduce(low)
    rest = support & ~keep
    if min(keep.sum(), rest.sum()) < max(4, n//12):
        return np.zeros(n, bool)
    for v in features:
        if np.median(v[keep]) > .16 or np.median(v[rest])-np.median(v[keep]) < .045:
            return np.zeros(n, bool)
        # Check that the separation in this summary replicates across independent spot subsets.
        for p in (0, 1):
            j = np.arange(n) % 2 == p
            if not np.any(j & keep) or not np.any(j & rest) or np.median(v[j & rest])-np.median(v[j & keep]) < .025:
                return np.zeros(n, bool)
    return keep


def calibration(d, rows, with_stats):
    rows = rows[d.d[rows] > 0]
    L = float(np.median(d.d[rows])) if len(rows) else 1.
    all_mu, pilot = d.mean(rows, L, True)
    given = rows[d.ref[rows]]
    used = np.zeros(d.s, bool)
    if len(given):
        kept = given
        if len(given) >= 5:
            base, _ = d.mean(given, L)
            _, a, b, _ = provisional(d, given, base, L)
            v = np.where(np.isfinite(a) & np.isfinite(b), .5*(a+b), np.where(np.isfinite(a), a, b))
            loc = med(v, 0)
            err = abs(v-loc)
            threshold = np.maximum(.26, 4.5*1.4826*med(err, 0))
            bad = ((err > threshold).sum(axis=1) >= np.maximum(1, np.ceil(.10*np.isfinite(v).sum(axis=1))))
            if (~bad).sum() >= max(2, len(given)//2):
                kept = given[~bad]
        used[kept] = True
        mu, _ = d.mean(kept, L)
    else:
        if len(rows):
            u, _, _, _ = provisional(d, rows, all_mu, L)
            kept = rows[np.argsort(u, kind='stable')[:max(1, (3*len(rows)+3)//4)]]
        else:
            kept = rows
        mu, _ = d.mean(kept, L)
        if not d.ref.any() and len(rows) >= 16:
            _, a, b, folds = provisional(d, rows, mu, L)
            normal = lower_event_set(a, b, folds)
            if np.any(normal):
                kept = rows[normal]
                used[kept] = True
                mu, _ = d.mean(kept, L)
    offset, phi, basevar = np.zeros(d.b), np.full(d.b, .035), np.full(d.b, .08)
    p = pseudo(d, kept, mu)
    folds_done = 0
    if with_stats and len(kept) >= 4 and d.b:
        # Opposite reference folds predict each row; fitted-reference uncertainty remains separate.
        halves = [kept[j::2] for j in range(2)]
        zlist, plist, dlist = [], [], []
        for j in range(2):
            other, _ = d.mean(halves[1-j], L)
            rr = bounded_sample(halves[j], min(80, max(1, 600000//d.b)))
            r, t, _ = d.pair(rr, other)
            a = d.d[rr, None]/L
            e = a*t
            z = np.log2((r/a+p)/(t+p))
            z[e <= 0] = np.nan
            w = t/(LOG2*(t+p))
            po = np.divide(w*w, e, out=np.full_like(e, np.nan), where=e > 0)
            zlist.append(z)
            plist.append(po)
            dlist.append(w*w)
            folds_done += 1
        z, po, w2 = map(np.vstack, (zlist, plist, dlist))
        center = med(z, 0)
        n = np.isfinite(z).sum(axis=0)
        mad = 1.4826*med(abs(z-center), 0)
        est = (mad*mad-med(po, 0))/np.maximum(med(w2, 0), .05)
        good = (n >= 4) & np.isfinite(est)
        pooled = np.clip(np.median(est[good]), .012, .35) if np.any(good) else .035
        phi[:] = pooled
        phi[good] = np.clip((n[good]*np.maximum(0, est[good])+8*pooled)/(n[good]+8), .008, .5)
        offset[good] = np.clip(center[good], -.45, .45)
        basevar[good] = np.clip((mad[good]**2 + np.nan_to_num(med(po[:, good], 0), nan=.08))/(1+np.minimum(n[good], len(kept))), .001, .20)
    return mu, pilot, L, p, offset, phi, basevar, used, int(len(kept)), folds_done


def relative(d, cal):
    mu, pilot, L, p, oz, phi, bv, _, _, _ = cal
    out = np.zeros((d.s, d.b), dtype=np.float32)
    call = np.zeros_like(out, dtype=bool)
    supported = np.zeros_like(call)
    # Transport private render support to spatial_image without changing the
    # output callability mask or retaining a count/exposure matrix.
    d._cna_spatial_support = supported
    eligible = selected = changed = 0
    absolute_change = 0.
    for rr in batches(d.rows[d.d[d.rows] > 0], d.b):
        r, t, seen = d.pair(rr, mu, pilot)
        a = d.d[rr, None]/L
        e = a*t
        support = t > 0
        z = np.where(support, np.log2((r/a+p)/(t+p))-oz, 0.)
        obs_var = (e+phi*e*e)/(a*(t+p)*LOG2)**2
        v = np.clip(obs_var+bv, .0025, 30.)  # archived weights, not the propagated variance
        ref_sd = np.sqrt(bv)
        prec = np.where(support, 1./v, 0.)
        weight, pooled = np.zeros_like(z), np.zeros_like(z)
        obs_sum, ref_sum = np.zeros_like(z), np.zeros_like(z)
        for l, h in d.ch:
            for delta in (1, 2):
                if h-l <= delta:
                    continue
                x, y = slice(l, h-delta), slice(l+delta, h)
                conn = support[:, x] & support[:, y]
                if delta == 2:
                    conn &= support[:, l+1:h-1]
                w1 = np.where(conn, prec[:, x]/delta, 0.)
                w2 = np.where(conn, prec[:, y]/delta, 0.)
                weight[:, x] += w2
                weight[:, y] += w1
                pooled[:, x] += w2*z[:, y]
                pooled[:, y] += w1*z[:, x]
                obs_sum[:, x] += w2*w2*obs_var[:, y]
                obs_sum[:, y] += w1*w1*obs_var[:, x]
                ref_sum[:, x] += w2*ref_sd[y]
                ref_sum[:, y] += w1*ref_sd[x]
        alpha = .62 * weight/np.maximum(weight+prec, 1.e-30)
        denom = np.maximum(weight, 1.e-30)
        beta = alpha/denom
        own = 1-alpha
        z = own*z + alpha*pooled/denom
        vv = own**2*obs_var + beta**2*obs_sum + (own*ref_sd + beta*ref_sum)**2
        new = np.where(support, z*.09/(.09+vv), 0.).astype(np.float32)
        old_vv = own**2*v + alpha*alpha/denom + bv
        old = np.where(support, z*.09/(.09+old_vv), 0.).astype(np.float32)
        eligible += int(support.sum())
        selected += int(support.sum())
        changed += int(np.count_nonzero(new != old))
        absolute_change += float(np.abs(new-old).sum(dtype=np.float64))
        out[rr] = new
        call[rr] = seen
        supported[rr] = seen & support
    diagnostic(2, dict(selected=selected, eligible=eligible, changed=changed,
                       mean_absolute_change=absolute_change/max(1, eligible)))
    return out, call


def count_pair(d, rows, cal):
    r = np.empty((len(rows), d.b), np.float32)
    e = np.empty_like(r)
    j = 0
    for rr in batches(rows, d.b):
        n, t, _ = d.pair(rr, cal[0])
        ee = t*(d.d[rr, None]/cal[2])
        e[j:j+len(rr)] = ee
        r[j:j+len(rr)] = np.where(e[j:j+len(rr)] > 0, n, 0.)
        j += len(rr)
    return r, e


def fit_counts(d, rows, cal):
    rows = rows[(d.d[rows] > 0) & ~cal[7][rows]]
    offered = len(rows)
    r, e = count_pair(d, rows, cal)
    keep = e.sum(axis=1, dtype=float) > 0.
    if not keep.all():
        r, e, rows = r[keep], e[keep], rows[keep]
    return rows, r, e, offered


def prefix(x):
    p = np.empty((x.shape[0], x.shape[1]+1), float)
    p[:, 0] = 0
    np.cumsum(x, axis=1, dtype=np.float64, out=p[:, 1:])
    return p


def lr_from_prefix(rp, ep, templates):
    out = np.zeros((len(rp), 1+len(F)*len(templates)))
    for k, seg in enumerate(templates):
        v = out[:, 1+k*len(F):1+(k+1)*len(F)]
        for l, h, theta, _ in seg:
            mult = 1+F*np.expm1(LOG2*theta)
            v += (rp[:, h]-rp[:, l])[:, None]*np.log(mult) - (ep[:, h]-ep[:, l])[:, None]*(mult-1)
    return out


def posterior(r, e, model, supported=None):
    templates, prior, _ = model
    if supported is None:
        supported = e.sum(axis=1, dtype=float) > 0.
    ans = np.zeros((len(r), len(prior)))
    obj = 0.
    for ix in batches(np.flatnonzero(supported), r.shape[1]):
        a = lr_from_prefix(prefix(r[ix]), prefix(e[ix]), templates)+np.log(prior)
        z = logsumexp(a, axis=1)
        ans[ix] = np.exp(a-z[:, None])
        obj += z.sum()
    cost = sum(seg[3] for t in templates for seg in t)
    return ans, float(obj-cost)


def pool(r, e, w):
    n, b = r.shape
    nr, ne = np.zeros((w.shape[1], b)), np.zeros((w.shape[1], b))
    for sl in range(0, n, max(1, min(512, 500000//max(1, b)))):
        h = sl+max(1, min(512, 500000//max(1, b)))
        nr += w[sl:h].T @ r[sl:h].astype(float)
        ne += w[sl:h].T @ e[sl:h].astype(float)
    return nr, ne


def segments(r, e, chrom, penalty):
    # Finite-state Poisson gain on a bounded dictionary of intervals, then exact capped scheduling.
    b = r.shape[1]
    present = e.sum(axis=0) >= 2.
    rp, ep = prefix(r), prefix(e)
    win = (1, 2, 3, 4, 6, 9, 13, 19, 28, 42, 64, 96, 144, 216, 324)
    edges = [[] for _ in range(b+1)]
    for l, h in chrom:
        p = np.r_[l, np.flatnonzero(present[l:h][1:] != present[l:h][:-1])+l+1, h]
        for a, z in zip(p[:-1], p[1:]):
            if not present[a]:
                continue
            for n in sorted(set(win+(int(z-a),))):
                if n > z-a:
                    break
                starts = np.arange(a, z-n+1)
                ends = starts+n
                pe = ep[:, ends]-ep[:, starts]
                pr = rp[:, ends]-rp[:, starts]
                charge = 6.5 + penalty*(1. + (n == 1)*1.5) + .9*abs(THETA)
                gain = pr.T@np.log(RAT) - pe.T@(RAT-1.) - charge
                # A minimum effect is a modeling prior, not an output/callability threshold.
                gain[:, abs(THETA) < (.24 if n > 1 else .49)] = -np.inf
                ii = np.argmax(gain, axis=1)
                gg = gain[np.arange(len(ii)), ii]
                for j in np.flatnonzero(gg > 0.):
                    edges[ends[j]].append((starts[j], float(gg[j]), float(THETA[ii[j]]), float(charge[ii[j]])))
    dp = np.zeros((b+1, 33))
    chose = np.full((b+1, 33), -1, np.int32)
    for h in range(1, b+1):
        dp[h] = dp[h-1]
        for i, (l, val, _, _) in enumerate(edges[h]):
            cand = dp[l, :-1]+val
            take = cand > dp[h, 1:]+1.e-10
            dp[h, 1:][take] = cand[take]
            chose[h, 1:][take] = i
    h, k = b, 32
    ans = []
    while h > 0 and k > 0:
        i = chose[h, k]
        if i < 0:
            h -= 1
            continue
        l, _, t, cost = edges[h][i]
        ans.append((int(l), h, t, cost))
        h, k = int(l), k-1
    return tuple(reversed(ans))


def template_matrix(templates, b):
    v = np.zeros((len(templates), b))
    for i, s in enumerate(templates):
        for l, h, t, _ in s:
            v[i, l:h] = t
    return v


def acceptable(model, w, row_exposure, b):
    k = len(model[0])
    if not k:
        return True
    if not all(model[0]):
        return False
    supported = row_exposure > 0.
    if not supported.any():
        return False
    z = w[supported, 1:].reshape(int(supported.sum()), k, len(F)).sum(axis=2)
    if np.any(z.sum(axis=0) < max(3., .025*len(z))) or np.any(z.T@row_exposure[supported] < 35.):
        return False
    x = template_matrix(model[0], b)
    for i in range(k):
        for j in range(i):
            diff = abs(x[i]-x[j])
            if np.count_nonzero(diff >= .249) < min(b, 2) or np.max(diff) < .249:
                return False
    return True


def update(r, e, chrom, starter, refit, penalty, exposure):
    m = starter
    supported = exposure > 0.
    w, obj = posterior(r, e, m, supported)
    for _ in range(3):
        if refit and m[0]:
            nr, ne = pool(r, e, w[:, 1:])
            new = tuple(segments(nr[i:i+len(F)], ne[i:i+len(F)], chrom, penalty)
                        for i in range(0, len(nr), len(F)))
        else:
            new = m[0]
        mass = w.sum(axis=0)+.5
        mass /= mass.sum()
        cand = (new, mass, 0.)
        nw, no = posterior(r, e, cand, supported)
        if no < obj-1.e-7 or not acceptable(cand, nw, exposure, r.shape[1]):
            break
        stable = no-obj < 1.e-5 and new == m[0]
        m, w, obj = cand, nw, no
        if stable:
            break
    return (m[0], m[1], obj), w


def local_starts(r, e, chrom, membership):
    # Local signed contrast spread, ranked on a deterministic subsample; no morphology.
    ss = bounded_sample(np.flatnonzero(membership > 0.), 224)
    rp, ep = prefix(r[ss]), prefix(e[ss])
    choices = []
    for l, h in chrom:
        n = min(h-l, 4)
        lo = np.arange(l, h-n+1, max(1, n//2))
        hi = lo+n
        x, a = rp[:, hi]-rp[:, lo], ep[:, hi]-ep[:, lo]
        z = np.clip(np.log2((x+2)/(a+2)), -2., 2.)
        w = membership[ss, None]*(a >= 5.)
        den = np.maximum(1., w.sum(axis=0))
        mean = (z*w).sum(axis=0)/den
        spread = (w*(z-mean)**2).sum(axis=0)/den - .85*(w/(a+2)).sum(axis=0)/(den*LOG2**2)
        val = np.where(den >= 3., spread, -np.inf)
        for j in np.argsort(-val, kind='stable')[:2]:
            if np.isfinite(val[j]):
                choices.append((float(val[j]), int(lo[j]), int(hi[j]), float(mean[j])))
    choices.sort(key=lambda x: (-x[0], x[1]))
    ans = []
    for v, l, h, center in choices:
        if ans and all(min(h, a[2])-max(l, a[1]) > 0 for a in ans):
            continue
        z = np.log2((r[:, l:h].sum(axis=1, dtype=float)+2)/(e[:, l:h].sum(axis=1, dtype=float)+2))
        score = np.where(e[:, l:h].sum(axis=1) >= 5, expit((z-center)/.16), .5)
        ans.append((v, l, h, score, center))
        if len(ans) == 2:
            break
    return ans


def initial(r, e, chrom, weights, penalty, previous=(), split=None):
    k = weights.shape[1]
    w = (weights[:, :, None] * np.array([.15, .30, .35, .20])[None, None, :]).reshape(len(r), k*len(F))
    nr, ne = pool(r, e, w)
    templates = []
    for i in range(k):
        if i < len(previous) and i != split:
            templates.append(previous[i])
        else:
            templates.append(segments(nr[i*len(F):(i+1)*len(F)], ne[i*len(F):(i+1)*len(F)], chrom, penalty))
    prior = np.r_[np.maximum(0., 1.-weights.sum(axis=1)).sum()+1, w.sum(axis=0)+.5]
    return tuple(templates), prior/prior.sum(), 0.


def split_seed_support(exposure):
    # Necessary mass before any proposed two-way start or model acceptance.
    return len(exposure) >= 6 and np.count_nonzero(exposure >= 12.) >= 2*max(3., .025*len(exposure))


def search(r, e, ch, max_k=4):
    null = ((), np.ones(1), 0.)
    pairs = [(null, null)]
    ex = e.sum(axis=1, dtype=float)
    supported = ex > 0.
    if not supported.all():
        r, e, ex = r[supported], e[supported], ex[supported]
    if len(r) < 6 or not e.shape[1] or max_k == 0:
        return pairs
    penalty = float(3. + min(14., .5*np.sqrt(np.median(ex))))
    eligible = (ex >= 12.).astype(float)
    for k in range(1, max_k+1):
        if k == 1:
            starts = [initial(r, e, ch, (.80*eligible)[:, None], penalty)]
            z = local_starts(r, e, ch, eligible)
            if z:
                level, _, _, v, center = z[0]
                v = v if center >= 0 else 1-v
                if abs(center) < .06:
                    v = np.maximum(v, 1-v)
                starts.append(initial(r, e, ch, (eligible*(.08+.88*v))[:, None], penalty))
        else:
            if not split_seed_support(ex):
                break
            prev, w = guide
            soft = w[:, 1:].reshape(len(r), k-1, len(F)).sum(axis=2)
            proposals = []
            for j in range(k-1):
                for value, lo, _, v, _ in local_starts(r, e, ch, soft[:, j]*eligible):
                    proposals.append((value, lo, j, v))
            proposals.sort(key=lambda z: (-z[0], z[1], z[2]))
            starts = []
            for _, _, j, v in proposals[:2]:
                mass = soft[:, j]*eligible
                if min(mass@v, mass@(1-v)) < max(3., .025*len(r)):
                    continue
                a = np.c_[soft*eligible[:, None], mass*v]
                a[:, j] = mass*(1-v)
                starts.append(initial(r, e, ch, a, penalty, prev[0], j))
        win = None
        for st in starts:
            fixed, wf = update(r, e, ch, st, False, penalty, ex)
            if not acceptable(fixed, wf, ex, r.shape[1]):
                continue
            joint, wj = update(r, e, ch, st, True, penalty, ex)
            if not acceptable(joint, wj, ex, r.shape[1]):
                continue
            if min(fixed[2], joint[2]) <= 2.*k:
                continue
            pairs.append((fixed, joint))
            value = .5*(fixed[2]+joint[2])
            if win is None or value > win:
                win, guide = value, (fixed, wf)
        if win is None:
            break  # Unsupported daughters merge back into the previous supported level.
    return pairs


def blocks(ch, b):
    flag = np.zeros(b, bool)
    if len(ch) == 1:
        flag[:b//2] = True
    else:
        for l, h in ch[::2]:
            flag[l:h] = True
    return flag


def held_inputs(r, t, assignment):
    m = t > 0
    j = m & assignment
    score = m & ~assignment
    ae = np.sum(t, axis=1, where=j)
    ar = np.sum(r, axis=1, where=j)
    a = np.divide(ar, ae, out=np.zeros_like(ae), where=ae > 0)
    ok = (j.sum(axis=1) >= 2) & (score.sum(axis=1) >= 2) & (a > 0)
    return a, ok, j, score


def held_post(r, e, assign, model):
    x = lr_from_prefix(prefix(np.where(assign, r, 0.)), prefix(np.where(assign, e, 0.)), model[0]) + np.log(model[1])
    return x-logsumexp(x, axis=1, keepdims=True)


def factors(templates, b):
    t = template_matrix(templates, b)
    r = (1 + F[None, :, None]*np.expm1(LOG2*t[:, None, :])).reshape(len(templates)*len(F), b)
    return np.vstack((np.ones((1, b)), r))


def predictive(r, e, score, logpost, fac):
    ii, jj = np.nonzero(score)
    total = 0.
    for q in range(0, len(ii), 16384):
        i, j = ii[q:q+16384], jj[q:q+16384]
        means = e[i, j, None]*fac[:, j].T
        raw = r[i, j, None]
        terms = xlogy(raw, means)-means-gammaln(raw+1.)
        total += logsumexp(logpost[i]+terms, axis=1).sum()
    return float(total)


def held_scores_base(d, rows, cal, pairs):
    fs = [[factors(m[0], d.b) for m in pair] for pair in pairs]
    sums = np.zeros((len(pairs), 2))
    scored = spots = supported_spots = 0
    flag = blocks(d.ch, d.b)
    rows = rows[~(d.ref[rows] | cal[7][rows])]
    used_folds = [False, False]
    for rr in batches(rows, d.b):
        r, t, _ = d.pair(rr, cal[0])  # No held-row depth, centering, or observed scoring-count gate.
        supported = np.zeros(len(rr), bool)
        for j, assign in enumerate((flag, ~flag)):
            a, ok, aa, ss = held_inputs(r, t, assign)
            supported |= ok
            if not np.any(ok):
                continue
            used_folds[j] = True
            spots += int(ok.sum())
            r0, e, aa, ss = r[ok], a[ok, None]*t[ok], aa[ok], ss[ok]
            scored += int(ss.sum())
            for i, pair in enumerate(pairs):
                for k, m in enumerate(pair):
                    lp = held_post(r0, e, aa, m)
                    sums[i, k] += predictive(r0, e, ss, lp, fs[i][k])
        supported_spots += int(supported.sum())
    folds = int(sum(used_folds))
    return (sums/scored if scored else None), scored, folds, spots, supported_spots


def perturbation_check():
    t = np.array([[2., 2., 3., 3.]])
    r = np.array([[2., 2., 0., 1.]])
    v = r.copy()
    v[:, 2:] += 7
    flag = np.array([True, True, False, False])
    m = ((((0, 4, .5, 0.),),), np.r_[.4, np.full(4, .15)], 0.)
    a, ok, j, sc = held_inputs(r, t, flag)
    b, ko, k, cs = held_inputs(v, t, flag)
    e, ee = a[:, None]*t, b[:, None]*t
    p, q = held_post(r, e, j, m), held_post(v, ee, k, m)
    f = factors(m[0], 4)
    if (not all(np.array_equal(i, l) for i, l in ((a, b), (ok, ko), (j, k), (sc, cs), (p, q), (e, ee)))
            or not bool(ok[0]) or predictive(r, e, sc, p, f) == predictive(v, ee, cs, q, f)):
        raise RuntimeError('held-out scoring-only separation check failed')


def split_spots_base(d):
    # Canonical order only; strata prevent avoidable loss of supplied training calibration.
    train, select, audit = [], [], []
    for isref in (False, True):
        rr = d.rows[d.ref[d.rows] == isref]
        for j, row in enumerate(rr):
            dest = select if j % 5 == 2 else audit if j % 5 == 4 else train
            dest.append(row)
    rank = np.empty(d.s, int)
    rank[d.rows] = np.arange(d.s)
    return tuple(np.array(sorted(x, key=lambda i: rank[i]), dtype=int) for x in (train, select, audit))


def comparison_record(invocations):
    return dict(comparison_invocations=invocations, training_spots=0, training_fit_spots=0,
                training_normal=0, training_split_seed_spots=0, selection_spots=0,
                selection_supported_spots=0, selection_scored_entries=0, audit_spots=0,
                audit_supported_spots=0, training_split_candidates=0, split_eligible=False,
                attempted=False, comparisons_performed=0, distinct_templates=False,
                distinct_template_pairs=0, accepted_changes=0, selected_clones=0,
                audit_folds=0, audit_spot_folds=0, audit_scored_entries=0, audit_support_entries=0)


def comparison(d):
    rec = comparison_record(1)
    train, select, audit = split_spots(d)
    cal = calibration(d, train, False)
    tr, r, e, _ = fit_counts(d, train, cal)
    ex = e.sum(axis=1, dtype=float)
    train_support = split_seed_support(ex)
    pairs = search(r, e, d.ch)
    del r, e
    sz = np.asarray([len(p[0][0]) for p in pairs])
    val, nsel, _, _, ssel = held_scores(d, select, cal, pairs)
    if val is not None:
        pick = int(np.argmax(val.mean(axis=1)-.002*sz))
    else:
        one = np.flatnonzero(sz == 1)
        pick = int(one[np.argmax([pairs[i][1][2] for i in one])]) if len(one) else 0
    fixed, joint = pairs[pick]
    # Score only the selection-frozen pair. Separately keep the available split support denominator.
    scores, n, nf, ns, nas = held_scores(d, audit, cal, [(fixed, joint)])
    eligible = bool(train_support and nsel > 0 and n > 0)
    margin = float(scores[0, 1]-scores[0, 0]) if eligible and sz[pick] >= 2 and scores is not None else None
    attempt = margin is not None and bool(np.isfinite(margin))
    distinct = attempt and different_templates(fixed, joint, d.b)
    accepted = sum(different_templates(a, b, d.b) for (a, b), order in zip(pairs, sz) if order >= 2)
    rec.update(training_spots=len(train), training_fit_spots=len(tr), training_normal=int(cal[7].sum()),
               training_split_seed_spots=int(np.count_nonzero(ex >= 12.)), selection_spots=len(select),
               selection_supported_spots=ssel, selection_scored_entries=nsel, audit_spots=len(audit),
               audit_supported_spots=nas, training_split_candidates=int(np.sum(sz >= 2)), split_eligible=eligible,
               attempted=attempt, comparisons_performed=int(attempt), distinct_templates=distinct,
               distinct_template_pairs=int(distinct), accepted_changes=accepted,
               selected_clones=int(sz[pick]), audit_folds=nf, audit_spot_folds=ns, audit_scored_entries=n if attempt else 0,
               audit_support_entries=n)
    if attempt:
        rec['refit_minus_fixed_log_score_per_entry'] = margin
    return int(sz[pick]), rec


def different_templates(fixed, joint, b):
    return bool(np.any(np.abs(template_matrix(joint[0], b)-template_matrix(fixed[0], b)) > 1.e-8))


def production_pair(d, r, e, target, no_selection):
    if no_selection:
        target = 4
    pairs = search(r, e, d.ch, target)
    k = max(len(p[0][0]) for p in pairs)
    if no_selection:
        win = max(pairs, key=lambda p: p[1][2]-6*len(p[1][0]))
    else:
        win = max((p for p in pairs if len(p[0][0]) == k), key=lambda p: .5*(p[0][2]+p[1][2]))
    fixed, joint = win
    diff = abs(template_matrix(joint[0], d.b)-template_matrix(fixed[0], d.b))
    per_clone = diff.mean(axis=1) if diff.size else np.zeros(len(joint[0]))
    changed = int(np.count_nonzero(per_clone > 1.e-8))
    stat = dict(selected=int(len(joint[0])), eligible=int(len(joint[0])), changed=changed, threshold=1.e-8,
                statistic_min=float(np.min(per_clone)) if len(per_clone) else 0.,
                statistic_median=float(np.median(per_clone)) if len(per_clone) else 0.,
                statistic_max=float(np.max(per_clone)) if len(per_clone) else 0.,
                mean_absolute_change=float(diff.mean()) if diff.size else 0.)
    return fixed, joint, stat


def labels_and_model(d, rows, r, e, model):
    labels = np.full(d.s, -1, dtype=np.int32)
    w, _ = posterior(r, e, model)
    if model[0]:
        ww = w[:, 1:].reshape(len(r), len(model[0]), len(F)).sum(axis=2)
        best = np.argmax(ww, axis=1)
        own = ww[np.arange(len(r)), best]
        second = np.sort(np.c_[w[:, 0], ww], axis=1)[:, -2]
        good = (own >= .64) & (own-second >= .17) & (e.sum(axis=1, dtype=float) >= 12.)
        labels[rows[good]] = best[good]
    return labels, w


def history_runs(ch, represented, template):
    out = []
    for l, h in ch:
        ok = represented[l:h]
        if not len(ok):
            continue
        change = np.any(template[:, l+1:h] != template[:, l:h-1], axis=0)
        cuts = np.r_[l, np.flatnonzero(change | (ok[1:] != ok[:-1]))+l+1, h]
        prev = -1
        for a, b in zip(cuts[:-1], cuts[1:]):
            if represented[a]:
                out.append((int(a), int(b), prev != a))
                prev = b
    return out


def history_fit(rr, ee, nodes, uncertainty, starts, local_signal):
    # Ordered segments: common ancestor c evolves along each chromosome, then conditional terminal copies.
    # Emissions are cached for every clone/segment/scale/status/state, with identical nuisance grids.
    k, b = rr.shape
    states = np.arange(9)
    ancestors = np.arange(5)
    scales = np.array([.88, .94, 1., 1.06, 1.12])
    em = np.empty((k, len(scales), 2, b, len(states)))
    for i, scale in enumerate(scales):
        for j in (0, 1):
            copies = scale*states/(2+2*j)
            pred = ee[:, :, None]*(1-nodes[:, :, None]+nodes[:, :, None]*copies)
            gain = xlogy(rr[:, :, None], pred/ee[:, :, None])-(pred-ee[:, :, None])
            em[:, i, j] = gain/uncertainty[:, :, None]
    alternatives = [np.zeros(k, int), np.ones(k, int)]
    if k > 1:
        alternatives.extend(np.eye(k, dtype=int))
    fit, loc, boundary = [], [], []
    root_to_pre = .65*abs(ancestors-2)
    for hi, hist in enumerate(alternatives):
        shared_event = k > 1 and hi == 1
        common_states = states if shared_event else ancestors
        along = .5*abs(common_states[:, None]-common_states[None, :])
        if shared_event:
            # Double once on the incoming lineage, then charge any
            # pre-divergence copy change once, not once per descendant.
            post_step = .85*abs(2*ancestors[:, None]-common_states[None, :])
            root = np.min(root_to_pre[:, None]+post_step, axis=0)
        else:
            root = root_to_pre
        these, own = [], []
        for i in range(len(scales)):
            x = em[np.arange(k), i, hist]
            own.append(x.max(axis=-1).sum(axis=1))
            fac = np.zeros((b, len(common_states)))
            for g in range(k):
                terminal = common_states if shared_event else common_states*(1+hist[g])
                charge = .85*abs(terminal[:, None]-states[None, :])
                fac += (x[g, :, None, :]-charge[None, :, :]).max(axis=-1)
            total = 0.
            dyn = np.zeros(len(common_states))
            for j in range(b):
                if starts[j]:
                    total += float(dyn.max())
                    dyn = fac[j]-root
                else:
                    dyn = fac[j]-root+np.max(dyn[:, None]-along, axis=0)
            these.append(total+dyn.max()-.16*(i-2)**2)
        these = np.array(these)
        fit.append(float(logsumexp(these)-np.log(len(scales))))
        loc.append(np.max(own, axis=0))
        boundary.append(int(np.argmax(these)) in (0, len(scales)-1))
    h = np.asarray(alternatives, bool)
    fit = np.asarray(fit)
    loc = np.asarray(loc)
    p = np.full(k, np.nan)
    for i in range(k):
        if not local_signal[i]:
            continue
        w = h[:, i]
        # Balance ancestry classes, then attenuate contrast unsupported by clone-local emissions.
        lo = logsumexp(fit[w])-np.log(w.sum())-logsumexp(fit[~w])+np.log((~w).sum())
        local = loc[w, i].max()-loc[~w, i].max()
        weight = np.clip((abs(local)-.65)/4., 0., 1.) if np.sign(lo) == np.sign(local) else 0.
        if boundary[int(np.argmax(fit))]:
            weight = min(weight, .26)
        p[i] = .5+weight*(expit(lo/1.8)-.5)
    return p


def history(d, rows, r, e, labels, model, w, cal):
    ids = np.unique(labels[labels >= 0])
    ans = np.full(len(ids), np.nan)
    diag = dict(realized_clones=int(len(ids)), eligible_clones=int(len(ids)), offered_bin_clone_entries=0,
                common_support_bin_clone_entries=0, represented_bin_clone_entries=0, omitted_bin_clone_entries=0,
                local_history_signal_clones=0, finite_scores=0)
    if not len(ids):
        return ids, ans, diag
    p = np.zeros((len(rows), len(ids)*len(F)))
    for k, cid in enumerate(ids):
        sel = labels[rows] == cid
        wc = w[sel, 1+cid*len(F):1+(cid+1)*len(F)]
        p[sel, k*len(F):(k+1)*len(F)] = wc / np.maximum(wc.sum(axis=1, keepdims=True), 1.e-30)
    nr, ne = pool(r, e, p)
    rr = nr.reshape(len(ids), len(F), d.b).sum(axis=1)
    en = ne.reshape(len(ids), len(F), d.b)
    ee = en.sum(axis=1)
    common = (ee >= 5.).all(axis=0)
    diag['common_support_bin_clone_entries'] = len(ids)*int(common.sum())
    diag['offered_bin_clone_entries'] = int((ee > 0).sum())
    diag['omitted_bin_clone_entries'] = diag['offered_bin_clone_entries']
    if not cal[7].any():
        return ids, ans, diag
    tx = template_matrix(model[0], d.b)[ids]
    runs = history_runs(d.ch, common, tx)
    if len(runs) < 2:
        return ids, ans, diag
    l, h, starts = np.asarray(runs).T
    pr = prefix(rr)
    R = pr[:, h]-pr[:, l]
    pn = prefix(en.reshape(len(ids)*len(F), d.b))
    exposure = (pn[:, h]-pn[:, l]).reshape(len(ids), len(F), len(runs))
    E = exposure.sum(axis=1)
    f = (exposure * F[None, :, None]).sum(axis=1)/E
    vd = (exposure*(F[None, :, None]-f[:, None, :])**2).sum(axis=1)/E
    pv = np.r_[0., np.cumsum(cal[5]+cal[6]*LOG2**2)]
    u = 1.+E*((pv[h]-pv[l])/(h-l)+.2*vd)
    # Require local nonneutral evidence. The other clone cannot confer history support.
    gain = (xlogy(R, np.maximum(R/E, 1.e-30))-(R-E))/u
    signal = (E.sum(axis=1) >= 45.) & (gain.sum(axis=1) >= 2.) & np.any((abs(tx[:, l]) >= .249) & (gain >= .65), axis=1)
    diag['local_history_signal_clones'] = int(signal.sum())
    if not signal.any():
        return ids, ans, diag
    ans = history_fit(R, E, f, u, starts, signal)
    # Each disjoint fitted run contributes only its actual bin-by-clone slices.
    represented = sum(int(np.count_nonzero(ee[:, a:b] > 0.)) for a, b, _ in runs)
    diag['represented_bin_clone_entries'] = represented
    diag['omitted_bin_clone_entries'] -= represented
    diag['finite_scores'] = int(np.isfinite(ans).sum())
    return ids, ans, diag


def features(d):
    feat = np.full((d.s, 16), np.nan, np.float32)
    if not d.av:
        return feat
    hi, wi = d.image.shape[:2]
    uv = d.ixy
    ok = d.imask & np.isfinite(uv).all(axis=1) & (uv[:, 0] >= 0) & (uv[:, 1] >= 0) & (uv[:, 0] < wi) & (uv[:, 1] < hi)
    for i in d.rows[ok[d.rows]]:
        x, y = uv[i]
        p = []
        for radius in (7, 19):
            yy = np.rint(np.linspace(y-radius, y+radius, 9)).astype(int)
            xx = np.rint(np.linspace(x-radius, x+radius, 9)).astype(int)
            yy, xx = yy[(yy >= 0) & (yy < hi)], xx[(xx >= 0) & (xx < wi)]
            if min(len(yy), len(xx)) < 4:
                break
            rgb = (d.image[np.ix_(yy, xx)].astype(float)+1.)/256.
            od = -np.log(rgb)
            gray = od.mean(axis=2)
            if np.mean(gray > .12) < .25:
                break
            p.extend(od.mean(axis=(0, 1)))
            p.extend(od.std(axis=(0, 1)))
            p.extend([np.mean(abs(np.diff(gray, axis=1))), np.mean(abs(np.diff(gray, axis=0)))])
        if len(p) == 16:
            feat[i] = p
    j = np.isfinite(feat[:, 0])
    if np.any(j):
        a = np.median(feat[j], axis=0)
        m = np.maximum(.045, 1.4826*np.median(abs(feat[j]-a), axis=0))
        feat[j] = np.clip((feat[j]-a)/m, -5., 5.)
    return feat


def spatial_image(d, rel, call):
    supported = d._cna_spatial_support
    feat = features(d)
    valid = np.isfinite(feat[:, 0])
    coords = d.spatial & np.isfinite(d.coords).all(axis=1)
    out = rel.copy() if np.any(coords) else rel
    eligible = selected = changed = effective = 0
    values = []
    mean_sum = 0.
    for sec in np.unique(d.sec[coords]):
        ix = d.rows[(coords & (d.sec == sec))[d.rows]]
        if len(ix) < 2:
            continue
        pts = d.coords[ix]
        tree = cKDTree(pts)
        width = min(10, len(ix))
        nd, ni = tree.query(pts, k=width, workers=1)
        pos = nd[:, 1]
        pos = pos[(pos > 0) & np.isfinite(pos)]
        scale = float(np.median(pos)) if len(pos) else 1.
        coincident = None
        for h, i in enumerate(ix):
            keep = (ni[h] != h) & (ni[h] < len(ix))
            ds, js = nd[h, keep], ni[h, keep]
            if (len(ix) > width and len(ds) >= 8 and np.isfinite(ds[7])
                    and ds[7] == nd[h, -1]):
                tied_js = js[ds == ds[7]]
                if ds[7] == 0. and np.all(pts[tied_js] == pts[h]):
                    if coincident is None:
                        coincident = {}
                        for q, point in enumerate(pts):
                            group = coincident.setdefault(tuple(point), [])
                            if len(group) < 9:
                                group.append(q)
                    js = np.asarray(coincident[tuple(pts[h])], dtype=np.intp)
                    ds = np.zeros(len(js))
                else:
                    radius = np.nextafter(ds[7], np.inf)
                    js = np.asarray(tree.query_ball_point(pts[h], radius), dtype=np.intp)
                    delta = pts[js]-pts[h]
                    ds = np.hypot(delta[:, 0], delta[:, 1])
            keep = js != h
            ds, js = ds[keep], js[keep]
            nearest = np.lexsort((js, ds))[:8]
            num, den = np.zeros(d.b), np.zeros(d.b)
            atten = np.zeros(d.b)
            for dist, j in zip(ds[nearest], ix[js[nearest]]):
                if dist > 3*scale:
                    continue
                common = supported[i] & supported[j]
                if not np.any(common):
                    continue
                err = rel[i, common]-rel[j, common]
                w = np.exp(-.5*(dist/scale)**2-np.mean(np.minimum(err*err, 1.))/(2*.19**2))
                if w < .01:
                    continue
                damp = 1.
                if valid[i] and valid[j]:
                    dis = float(np.mean((feat[i]-feat[j])**2))
                    damp = .28+.72*np.exp(-.5*dis)
                    effective += int(w*(1-damp) > 1.e-7)
                den[common] += w
                atten[common] += w*damp
                num[common] += w*rel[j, common]
            take = den > 0.
            if not np.any(take):
                continue
            eligible += 1
            own = rel[i, take]
            delta = num[take]/den[take]-own
            alpha0 = .24*den[take]/(1.+den[take])
            alpha = alpha0*atten[take]/den[take]
            a = (own+alpha*delta).astype(np.float32)
            b = (own+alpha0*delta).astype(np.float32)
            out[i, take] = a
            shift = float(np.mean(abs(alpha-alpha0)))
            values.append(shift)
            selected += int(shift > 1.e-7)
            changed += int(np.any(a != b))
            mean_sum += float(np.mean(abs(a-b)))
    diag = dict(selected=selected, eligible=eligible, changed=changed, threshold=1.e-7,
                statistic_min=float(min(values)) if values else 0., statistic_median=float(np.median(values)) if values else 0.,
                statistic_max=float(max(values)) if values else 0., mean_absolute_change=mean_sum/max(1, eligible))
    return out, diag, int(valid.sum()), effective


def mutual_six(xy, section, nodes, rank):
    """Return section-local mutual neighbors in input posterior-row coordinates."""
    nn = np.full((len(xy), 6), -1, dtype=np.intp)
    active = np.flatnonzero(nodes)
    if len(active) < 2:
        return nn
    active = active[np.argsort(section[active], kind='stable')]
    for lo, hi in spans(section[active]):
        ids = active[lo:hi]
        if len(ids) < 2:
            continue
        ids = ids[np.argsort(rank[ids], kind='stable')]
        points, inv = np.unique(xy[ids], axis=0, return_inverse=True)
        inv = inv.ravel()
        order = np.argsort(inv, kind='stable')
        start = np.searchsorted(inv[order], np.arange(len(points)+1))
        # Only the first seven ranked members of any position can be needed,
        # including self. Never expand an entire coincident group at a cutoff.
        representatives = [ids[order[a:min(b, a+7)]] for a, b in zip(start[:-1], start[1:])]
        scale = float(np.max(np.abs(points)))
        if scale > 1e100 or 0 < scale < 1e-100:
            _, exponent = np.frexp(scale)
            points = np.ldexp(points, -int(exponent))
        tree = cKDTree(points)
        take = min(8, len(points))
        dist, nearest = tree.query(points, k=np.arange(1, take+1))
        for g in range(len(points)):
            if start[g+1]-start[g] >= 7:
                chosen = representatives[g]
            else:
                groups = nearest[g]
                cand = np.concatenate([representatives[j] for j in groups])
                radii = np.repeat(dist[g], [len(representatives[j]) for j in groups])
                chosen = cand[np.lexsort((rank[cand], radii))[:7]]
                if take < len(points) and radii[np.lexsort((rank[cand], radii))[6]] >= dist[g, -1]:
                    # One distinct-site tie buffer at a time. Distances and
                    # row ranks, not the tree's tie ordering, choose the seven.
                    radius = np.nextafter(dist[g, -1], np.inf)
                    groups = tree.query_ball_point(points[g], radius)
                    dr = np.sqrt(np.sum((points[groups]-points[g])**2, axis=1))
                    first = np.array([representatives[j][0] for j in groups], dtype=np.intp)
                    order_groups = np.lexsort((rank[first], dr))[:7]
                    cand = np.concatenate([representatives[groups[j]] for j in order_groups])
                    radii = np.repeat(dr[order_groups], [len(representatives[groups[j]]) for j in order_groups])
                    chosen = cand[np.lexsort((rank[cand], radii))[:7]]
            for i in ids[order[start[g]:start[g+1]]]:
                nbr = chosen[chosen != i][:6]
                nn[i, :len(nbr)] = nbr
    # Read the whole frozen directed graph while removing non-mutual edges.
    for i in active:
        for slot, j in enumerate(nn[i]):
            if j >= 0 and not np.any(nn[j] == i):
                nn[i, slot] = -1
    return nn


def clone_state_view(w):
    if w.ndim == 3:
        return w, None
    if w.ndim == 2 and w.shape[1] % len(F) == 1:
        return w[:, 1:].reshape(len(w), (w.shape[1]-1)//len(F), len(F)), w[:, 0]
    if w.ndim == 2 and w.shape[1] % len(F) == 0:
        return w.reshape(len(w), w.shape[1]//len(F), len(F)), None
    raise ValueError('unexpected clone posterior axes')


def clone_readout(w):
    states, explicit_null = clone_state_view(w)
    p = states.sum(axis=2)
    label = np.full(len(w), -1, dtype=np.int32)
    if not p.shape[1]:
        return label
    best = p.argmax(axis=1)
    top = p[np.arange(len(w)), best]
    runner = 1-p.sum(axis=1) if explicit_null is None else explicit_null
    if p.shape[1] > 1:
        runner = np.maximum(runner, np.partition(p, -2, axis=1)[:, -2])
    confident = (top >= .64) & (top-runner >= .17)
    label[confident] = best[confident]
    return label


def graph_vote(w, exposure, axes, rows, permitted=None, shuffle=False):
    states, _ = clone_state_view(w)
    n, k = states.shape[:2]
    nn = np.full((n, 6), -1, dtype=np.intp)
    voted = np.zeros(n, bool)
    delta = np.zeros(n, dtype=float)
    donors = np.zeros(n, bool)
    valid_competing = np.zeros(n, bool)
    supported = np.zeros(n, bool)
    if k < 2:
        return w, nn, supported, valid_competing, donors, voted, delta
    permitted = np.ones(n, bool) if permitted is None else permitted
    supported = permitted & np.isfinite(exposure) & (exposure >= 12.)
    if axes is None or not supported.any():
        return w, nn, supported, valid_competing, donors, voted, delta
    xy_all, sec_all, valid_all, rank_all = axes
    xy, sec = xy_all[rows], sec_all[rows]
    nodes = permitted & valid_all[rows] & np.isfinite(xy).all(axis=1)
    if shuffle:
        rng = np.random.default_rng(4804)
        for section in np.unique(sec[nodes]):
            ix = np.flatnonzero(nodes & (sec == section))
            ix = ix[np.argsort(rank_all[rows[ix]], kind='stable')]
            xy[ix] = xy[rng.permutation(ix)]
    nn = mutual_six(xy, sec, nodes, rank_all[rows])
    donors = nodes & supported & (clone_readout(w) >= 0)
    p = states.sum(axis=2)
    t = p.sum(axis=1)
    q = np.divide(p, t[:, None], out=np.zeros_like(p), where=t[:, None] > 0)
    valid_competing = nodes & supported & (t > 0) & ((p > 0).sum(axis=1) >= 2)
    changed_w = w
    out_states = states
    for i in np.flatnonzero(valid_competing):
        j = nn[i, nn[i] >= 0]
        j = j[donors[j]]
        if not len(j):
            continue
        voted[i] = True
        h = q[j].mean(axis=0)
        have = p[i] > 0
        if np.ptp(h[have]) == 0:
            continue
        factor = np.exp(h)
        denom = float(q[i] @ factor)
        if not np.isfinite(denom) or denom <= 0:
            continue
        if changed_w is w:
            changed_w = w.copy()
            out_states, _ = clone_state_view(changed_w)
        out_states[i] = states[i] * (factor/denom)[:, None]
        new_q = out_states[i].sum(axis=1)/t[i]
        delta[i] = np.max(np.abs(new_q-q[i]))
    return changed_w, nn, supported, valid_competing, donors, voted, delta


def membership_axes(d, f):
    xy = np.asarray(f['coordinates'], dtype=float)
    sec = np.asarray(f['section_ids'])
    valid = np.asarray(f.get('spatial_valid_mask', np.ones(d.s, bool)), dtype=bool)
    rank = np.empty(d.s, dtype=np.intp)
    rank[d.rows] = np.arange(d.s)
    return xy, sec, valid, rank


def split_spots(d, *args, **kwargs):
    result = split_spots_base(d, *args, **kwargs)
    if getattr(d, 'graph_audit', None) is not None:
        d.graph_audit_rows = np.asarray(result[-1])
    return result


def held_scores(d, rows, ref, *models, **kwargs):
    original = held_scores_base(d, rows, ref, *models, **kwargs)
    audit = getattr(d, 'graph_audit', None)
    if audit is None or not np.array_equal(rows, d.graph_audit_rows):
        return original
    arms = models[0] if len(models) == 1 else models
    joint = arms[-1]
    audit.update(graph_audit_scores(d, rows, ref, joint))
    return original


def audit_expected(r, mass, assignment_flag):
    scale, ok, assignment_mask, scoring_mask = held_inputs(r, mass, assignment_flag)
    return scale[:, None] * mass, ok, assignment_mask, scoring_mask


def audit_vote_from_log(logpost, exposure, axes, rows, **kwargs):
    frozen_probabilities = np.exp(logpost)
    return graph_vote(frozen_probabilities, exposure, axes, rows, **kwargs)


def audit_predictive(r, e, score, post, fac, bins):
    # The retained audit passes either the RNA log weights or the graph masses.
    if np.any(post > 0):
        logpost = np.full_like(post, -np.inf)
        np.log(post, out=logpost, where=post > 0)
    else:
        logpost = post
    if r.shape[1] != bins:
        # A score-only tile is indexed on the full frozen bin axis by the parent scorer.
        raw, expected = np.zeros((len(r), bins)), np.zeros((len(r), bins))
        raw[:, score], expected[:, score] = r, e
        r, e = raw, expected
    return predictive(r, e, score, logpost, fac)


def graph_audit_scores(d, rows, ref, joint):
    """Freeze the already-selected training model; no audit result can select it."""
    out = dict(graph_audit_attempted_directions=0, graph_audit_scored_entries=0,
               graph_audit_aligned_supported=0, graph_audit_shuffled_supported=0,
               graph_audit_aligned_voted=0, graph_audit_shuffled_voted=0,
               graph_audit_aligned_changed=0, graph_audit_shuffled_changed=0,
               graph_audit_topology_changed=0, graph_audit_donor_checks=0,
               graph_audit_recipient_checks=0, graph_audit_aligned_margin=None,
               graph_audit_shuffled_margin=None)
    directions = ()
    margins = np.zeros(2, dtype=float)
    totals = np.zeros(2, dtype=np.int64)
    if joint is not None and len(rows):
        # Match the population of held_scores_base before forming any graph nodes.
        rows = rows[~(d.ref[rows] | ref[7][rows])]
        if len(rows):
            ref = ref[0]
            flag = blocks(d.ch, d.b)
            directions = (flag, ~flag)
    if directions:
        frozen_factors = factors(joint[0], d.b)

    # Both the perturbation replays and the two primary votes consume log
    # assignment posteriors here, converted to probability only at the graph boundary.
    graph_vote = audit_vote_from_log

    def held_inputs(r, mass, assign, score):
        expected, ok, _, _ = audit_expected(r, mass, assign)
        return expected, ok

    def predictive(r, e, post, fac):
        return audit_predictive(r, e, score, post, frozen_factors, d.b)

    # Collect assignment posteriors across the audit fold before either vote.
    for flag in directions:
        elig_rows, posts, depths = [], [], []
        for ix in batches(rows, 64):
            r, mass, _ = d.pair(ix, ref)
            e, ok, assign, score = audit_expected(r, mass, flag)
            if np.any(ok):
                elig_rows.append(ix[ok])
                posts.append(held_post(r[ok], e[ok], assign, joint))
                depths.append(e[ok][:, assign].sum(axis=1))
        if not posts:
            continue
        audit_rows = np.concatenate(elig_rows)
        w = np.concatenate(posts)
        exposure = np.concatenate(depths)
        fac = frozen_factors
        aligned = graph_vote(w, exposure, d.graph_axes, audit_rows)
        shuffled = graph_vote(w, exposure, d.graph_axes, audit_rows, shuffle=True)
        out['graph_audit_topology_changed'] += int(np.count_nonzero(
            np.any(np.sort(aligned[1], axis=1) != np.sort(shuffled[1], axis=1), axis=1)))
        for result, tag in ((aligned, 'aligned'), (shuffled, 'shuffled')):
            out['graph_audit_'+tag+'_supported'] += int(result[2].sum())
            out['graph_audit_'+tag+'_voted'] += int(result[5].sum())
            out['graph_audit_'+tag+'_changed'] += int(np.count_nonzero(result[6]))
        changed = np.array([np.any(aligned[6] > 0), np.any(shuffled[6] > 0)])
        if not changed.any():
            continue
        for result, is_shuffle in ((aligned, False), (shuffled, True)):
            if not np.any(result[6] > 0):
                continue
            i = int(np.flatnonzero(result[6] > 0)[0])
            j = int(next(j for j in result[1][i] if j >= 0 and result[4][j]))
            for p, tag in ((j, 'donor'), (i, 'recipient')):
                raw, mass, _ = d.pair(audit_rows[p:p+1], ref)
                ex, ok = held_inputs(raw, mass, assign, score)
                raw[:, score] += (mass[:, score] > 0)
                test_ex, test_ok = held_inputs(raw, mass, assign, score)
                if not (np.array_equal(ok, test_ok) and np.array_equal(ex, test_ex)):
                    raise ValueError('audit normalization changed under scoring-count perturbation')
                test_w = held_post(raw, test_ex, assign, joint)
                base_w = held_post(d.pair(audit_rows[p:p+1], ref)[0], ex, assign, joint)
                if not np.array_equal(test_w, base_w):
                    raise ValueError('audit posterior changed under scoring-count perturbation')
                out['graph_audit_'+tag+'_checks'] += 1
        den = 0
        for ix in batches(np.arange(len(audit_rows)), 64):
            r, mass, _ = d.pair(audit_rows[ix], ref)
            e, ok = held_inputs(r, mass, assign, score)
            if not ok.all():
                raise ValueError('audit scoring support changed')
            entries = int(np.count_nonzero(e[:, score] > 0))
            if not entries:
                continue
            off = predictive(r[:, score], e[:, score], w[ix], fac[:, score])
            for l, result in enumerate((aligned, shuffled)):
                if changed[l]:
                    on = predictive(r[:, score], e[:, score], result[0][ix], fac[:, score])
                    margins[l] += on-off
                    totals[l] += entries
            den += entries
        if den:
            out['graph_audit_attempted_directions'] += 1
            out['graph_audit_scored_entries'] += den
    for l, tag in enumerate(('aligned', 'shuffled')):
        out['graph_audit_'+tag+'_scored_entries'] = int(totals[l])
        if totals[l]:
            out['graph_audit_'+tag+'_margin'] = float(margins[l]/totals[l])
    return out


def diagnostic(mid, data):
    print('[bioalgo-diagnostic] '+json.dumps(dict(stage='intervention', mechanism_id=mid, **data), allow_nan=False))


def readout(d, rows, r, e, model, cal, fitted=None):
    labels, w = labels_and_model(d, rows, r, e, model) if fitted is None else fitted
    ids, score, hist = history(d, rows, r, e, labels, model, w, cal)
    return dict(clone_labels=labels, wgd_clone_ids=ids, wgd_score=score), hist


def voted_labels(labels, rows, w, result):
    if result[0] is w:
        return labels
    new = labels.copy()
    active = result[6] > 0
    new[rows[active]] = clone_readout(result[0])[active]
    return new


def production_graph(d, rows, r, e, model, cal, fitted, development):
    labels, w = fitted
    axes = getattr(d, 'graph_axes', None)
    exposure = e.sum(axis=1)
    permitted = ~cal[7][rows]
    aligned = graph_vote(w, exposure, axes, rows, permitted)
    new_labels = voted_labels(labels, rows, w, aligned)
    calls, hist = readout(d, rows, r, e, model, cal, (new_labels, aligned[0]))
    den = int(aligned[2].sum())
    votes = int(aligned[5].sum())
    changed = int(np.count_nonzero(aligned[6] > 1e-8))
    hard = int(np.count_nonzero(labels != new_labels))
    diag = dict(eligible=den, selected=votes, changed=changed, threshold=1e-8)
    if den:
        values = aligned[6][aligned[2]]
        diag.update(statistic_min=float(values.min()), statistic_median=float(np.median(values)),
                    statistic_max=float(values.max()), mean_absolute_change=float(values.mean()))
    diagnostic(6, diag)
    stats = dict(graph_multiclone_exposure_rows=den,
                 graph_coordinate_competing_rows=int(aligned[3].sum()), graph_voted_rows=votes,
                 graph_probability_changed_rows=changed, graph_label_changed_rows=hard,
                 graph_probability_changed_fraction=changed/den if den else None,
                 graph_label_changed_fraction=hard/den if den else None,
                 graph_voting_worlds=int(votes > 0), graph_label_changed_worlds=int(hard > 0))
    if development:
        shuffled = graph_vote(w, exposure, axes, rows, permitted, shuffle=True)
        sl = voted_labels(labels, rows, w, shuffled)
        stats.update(graph_shuffled_topology_changed_rows=int(np.count_nonzero(np.any(
                         np.sort(aligned[1], axis=1) != np.sort(shuffled[1], axis=1), axis=1))),
                     graph_shuffled_label_changed_rows=int(np.count_nonzero(sl != labels)),
                     graph_shuffled_voted_rows=int(shuffled[5].sum()),
                     graph_shuffled_probability_changed_rows=int(np.count_nonzero(shuffled[6] > 1e-8)))
        shuffle_calls, _ = readout(d, rows, r, e, model, cal, (sl, shuffled[0]))
    else:
        shuffle_calls = None
    return calls, hist, stats, shuffle_calls


def compute(d, paired=False, graph_control=False, shuffled_control=False):
    perturbation_check()
    dev_graph = graph_control or shuffled_control
    d.graph_audit = {} if dev_graph else None
    d.graph_audit_rows = np.empty(0, dtype=np.intp)
    if not np.any(d.d > 0):
        k, compare = 0, comparison_record(0)
        if dev_graph:
            d.graph_audit = graph_audit_scores(d, d.graph_audit_rows, None, None)
    else:
        k, compare = comparison(d)
    cal = calibration(d, d.rows, True)
    used = cal[7]
    rr, r, e, offered = fit_counts(d, d.rows, cal)
    fixed, joint, intervention = production_pair(
        d, r, e, k, compare['selection_scored_entries'] == 0 and len(rr) >= 6)
    fitted = labels_and_model(d, rr, r, e, joint)
    calls, hist, graph_stats, shuffled_calls = production_graph(
        d, rr, r, e, joint, cal, fitted, dev_graph)
    graph_off = readout(d, rr, r, e, joint, cal, fitted)[0] if graph_control else None
    fixed_calls = readout(d, rr, r, e, fixed, cal)[0] if paired else None
    del r, e
    cna, call = relative(d, cal)
    cna, image, patches, edges = spatial_image(d, cna, call)
    diagnostic(0, intervention)
    diagnostic(1, image)
    removed = offered-len(rr)
    diagnostic(3, dict(eligible=offered, selected=removed, changed=removed))
    split_diag = dict(eligible=int(compare['split_eligible']), selected=compare['comparisons_performed'],
                      changed=compare['distinct_template_pairs'])
    if compare['attempted']:
        margin = compare['refit_minus_fixed_log_score_per_entry']
        split_diag.update(statistic_min=margin, statistic_median=margin, statistic_max=margin)
    diagnostic(4, split_diag)
    common = hist['common_support_bin_clone_entries'] if used.any() else 0
    diagnostic(5, dict(eligible=hist['offered_bin_clone_entries'], selected=common,
                       changed=common-hist['represented_bin_clone_entries']))
    summary = dict(worlds=1, spots=int(d.s), callable_bins=int(call.sum()), positive_depth=int(np.count_nonzero(d.d)),
                   reference_count=int(used.sum()), virtual_calibration_rows=0 if used.any() else int(cal[8]),
                   split_reference_folds=int(cal[9]), assigned_spots=int(np.count_nonzero(calls['clone_labels'] >= 0)),
                   fit_spots=int(len(rr)), valid_patches=int(patches), effective_directed_image_edges=int(edges), **compare, **hist)
    summary.update(graph_stats)
    if dev_graph:
        audit = d.graph_audit
        summary.update(audit)
        for mid, tag in ((7, 'aligned'), (8, 'shuffled')):
            diagnostic(mid, dict(eligible=audit.get('graph_audit_'+tag+'_supported', 0),
                                 selected=audit.get('graph_audit_'+tag+'_voted', 0),
                                 changed=audit.get('graph_audit_'+tag+'_changed', 0)))
    print('[cna-wgd-summary] '+json.dumps(summary, allow_nan=False))
    common_output = dict(relative_cna=cna, callable_mask=call, normal_reference_mask=used)
    out = dict(**common_output, **calls)
    if dev_graph:
        return (out, dict(**common_output, **fixed_calls) if fixed_calls is not None else None,
                dict(**common_output, **graph_off) if graph_off is not None else None,
                dict(**common_output, **shuffled_calls) if shuffled_control else None)
    return (out, dict(**common_output, **fixed_calls)) if paired else out


def write_prediction(path, out, shape):
    if (out['relative_cna'].shape != shape or out['callable_mask'].shape != shape
            or not np.isfinite(out['relative_cna']).all() or np.any(np.isinf(out['wgd_score']))):
        raise ValueError('invalid output invariants')
    with open(path, 'wb') as fd:
        np.savez_compressed(fd, **out)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--input', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--development-fixed-output',
                   help='development only: also write the same-start frozen arm to a separate standard archive')
    p.add_argument('--development-graph-off-output', help='separate exact-joint RNA-only membership archive')
    p.add_argument('--development-graph-shuffled-output', help='separate joint shuffled-coordinate control archive')
    args = p.parse_args(argv)
    try:
        with np.load(args.input, allow_pickle=False) as f:
            d = Input(f)
            d.graph_axes = membership_axes(d, f)
        fixed_path = args.development_fixed_output
        off_path = args.development_graph_off_output
        shuf_path = args.development_graph_shuffled_output
        dest = [os.path.realpath(x) for x in (args.input, args.output, fixed_path, off_path, shuf_path) if x is not None]
        if len(set(dest)) != len(dest):
            raise ValueError('input and all output paths must be separate')
        paired, off, shuf = fixed_path is not None, off_path is not None, shuf_path is not None
        result = compute(d, paired=paired, graph_control=off, shuffled_control=shuf)
        shape = (d.s, d.b)
        del d
        if off or shuf:
            for path, pred in zip((args.output, fixed_path, off_path, shuf_path), result):
                if path is not None:
                    write_prediction(path, pred, shape)
        elif paired:
            out, fixed = result
            write_prediction(args.output, out, shape)
            write_prediction(fixed_path, fixed, shape)
        else:
            write_prediction(args.output, result, shape)
    except (ValueError, TypeError, OSError, KeyError, OverflowError) as ex:
        print('input or output rejected: '+str(ex), file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
