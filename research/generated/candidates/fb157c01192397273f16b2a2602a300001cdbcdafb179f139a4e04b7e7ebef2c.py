#!/usr/bin/env python3
"""Host-bin RNA CNA, alternating subclone templates and clone history comparison."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '2'
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['MKL_NUM_THREADS'] = '2'
import argparse
import json
import sys
import warnings
from dataclasses import dataclass
import numpy as np
from scipy.spatial import cKDTree
from scipy.special import logsumexp, expit
from scipy.optimize import linear_sum_assignment

F = np.array([.45, .72, 1.])
Q = 2. ** np.array([-1.25, -.85, -.50, -.24, 0., .24, .50, .85, 1.25])
CHANGE = 4.0


def median(x, axis=None):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmedian(x, axis=axis)


def chunks(n, width, cells=262144):
    step = max(1, min(512, cells // max(1, width)))
    for i in range(0, n, step):
        yield slice(i, min(n, i + step))


def diagnostic(stage, mechanism_id, **stats):
    print('[bioalgo-diagnostic] ' + json.dumps(dict(stage=stage, mechanism_id=mechanism_id, **stats), allow_nan=False), file=sys.stderr)


class Input:
    def __init__(self, a):
        self.c = a['counts']
        self.m = a['count_mask']
        if self.c.ndim != 2 or self.c.dtype.kind not in 'iu' or self.m.shape != self.c.shape or self.m.dtype.kind != 'b':
            raise ValueError('invalid counts or assay mask')
        self.s, self.g = self.c.shape

        def axis(key, size, kinds):
            x = a[key]
            if x.shape != (size,) or x.dtype.kind not in kinds or (x.dtype.kind == 'f' and not np.isfinite(x).all()):
                raise ValueError('invalid axis: ' + key)
            return x

        self.sup = axis('reference_mask', self.s, 'b')
        self.sections = axis('section_ids', self.s, 'USiuf')
        axis('spot_ids', self.s, 'USiuf')
        chrom = axis('chromosomes', self.g, 'USiuf')
        st = axis('starts', self.g, 'iuf')
        en = axis('ends', self.g, 'iuf')
        ids = axis('gene_ids', self.g, 'USiuf')
        bchr = a['bin_chromosomes']
        if bchr.ndim != 1 or bchr.dtype.kind not in 'USiuf' or (bchr.dtype.kind == 'f' and not np.isfinite(bchr).all()):
            raise ValueError('invalid bin chromosome axis')
        self.b = bchr.size
        bst = axis('bin_starts', self.b, 'iuf')
        ben = axis('bin_ends', self.b, 'iuf')
        mapping = axis('gene_to_bin', self.g, 'iu')
        self.breaks = np.r_[True, bchr[1:] != bchr[:-1]] if self.b else np.zeros(0, bool)
        if (np.any(en < st) or np.any(ben <= bst) or np.any(bst[1:][~self.breaks[1:]] < ben[:-1][~self.breaks[1:]])
                or np.unique(bchr).size != int(self.breaks.sum()) or np.any(mapping < 0) or np.any(mapping >= self.b)):
            raise ValueError('invalid genomic intervals or bin mapping')
        if np.any(chrom.astype(str) != bchr[mapping].astype(str)):
            raise ValueError('chromosome mismatch in gene_to_bin')
        self.order = np.lexsort((ids, en, st, mapping))
        self.mapping = mapping
        o = self.order
        if np.any((mapping[o][1:] == mapping[o][:-1]) & (st[o][1:] == st[o][:-1]) & (en[o][1:] == en[o][:-1]) & (ids[o][1:] == ids[o][:-1])):
            raise ValueError('ambiguous tied gene columns')
        if self.g:
            _, first = np.unique(mapping[o], return_index=True)
            self.half = np.zeros(self.g, bool)
            self.half[o] = (np.arange(self.g) - np.repeat(first, np.diff(np.r_[first, self.g]))) % 2 == 1
        else:
            self.half = np.zeros(0, bool)
        self.depth = np.zeros(self.s, np.float64)
        for sl in chunks(self.s, self.g):
            if (self.c[sl] < 0).any():
                raise ValueError('negative count')
            self.depth[sl] = np.sum(self.c[sl], axis=1, where=self.m[sl], dtype=np.float64)
        self.coords = a.get('coordinates', np.full((self.s, 2), np.nan))
        self.spatial = a.get('spatial_valid_mask', np.ones(self.s, bool))
        if self.coords.shape != (self.s, 2) or self.coords.dtype.kind not in 'iuf' or self.spatial.shape != (self.s,) or self.spatial.dtype.kind != 'b':
            raise ValueError('invalid spatial axes')

    def aggregate(self, rows, rate, genes=None, need_call=False):
        """Matching assayed reductions; a supplied genes mask restricts BOTH sums."""
        order = self.order if genes is None else self.order[genes[self.order]]
        shape = (len(rows), self.b)
        y, r = np.zeros(shape, np.float32), np.zeros(shape, np.float32)
        call = np.zeros(shape, bool) if need_call else None
        if not order.size:
            return y, r, call
        bins, first = np.unique(self.mapping[order], return_index=True)
        rates = rate[order]
        for sl in chunks(len(rows), max(self.b, order.size)):
            ix = np.ix_(rows[sl], order)
            obs = self.m[ix]
            y[sl, bins] = np.add.reduceat(np.where(obs, self.c[ix], 0), first, axis=1, dtype=np.float64)
            r[sl, bins] = np.add.reduceat(np.multiply(obs, rates), first, axis=1, dtype=np.float64)
            if need_call:
                call[sl, bins] = np.logical_or.reduceat(obs, first, axis=1)
        return y, r, call

    def rates(self, rows, scale, positive=False):
        out = np.zeros(self.g, np.float64)
        support = np.zeros(self.g, bool)
        if not rows.size:
            return out, support
        weights = scale / self.depth[rows]
        # Tile genes, not just spots, for exact column medians.
        width = max(1, min(128, 262144 // rows.size))
        for lo in range(0, self.g, width):
            sl = slice(lo, min(self.g, lo + width))
            obs = self.m[rows, sl]
            n = self.c[rows, sl]
            if positive:
                obs &= n > 0
            x = n * weights[:, None]
            x[~obs] = np.nan
            support[sl] = obs.any(axis=0)
            out[sl] = np.nan_to_num(median(x, axis=0))
        return out, support


def ratio(y, r, call, multiplier, p):
    for sl in chunks(y.shape[0], y.shape[1]):
        z = np.log2((y[sl] * multiplier[sl, None] + p) / (r[sl] + p))
        med = median(np.where(call[sl], z, np.nan), axis=1)
        z -= np.nan_to_num(med)[:, None]
        y[sl] = np.where(call[sl], z, 0.)
    return y


def pseudocount(r, call):
    # r is scratch in callers; zeros/uncallable bins do not set p.
    values = []
    for sl in chunks(r.shape[0], r.shape[1]):
        x = r[sl][call[sl] & (r[sl] > 0)]
        if x.size:
            values.append(x)
    return .1 + .05 * float(np.median(np.concatenate(values), overwrite_input=True) if values else 0.)


def ratios_for(d, rows, rate, scale, p=None):
    y, r, c = d.aggregate(rows, rate, need_call=True)
    dep = d.depth[rows]
    c &= dep[:, None] > 0
    p = pseudocount(r, c) if p is None else p
    mul = np.divide(scale, dep, out=np.zeros_like(dep), where=dep > 0)
    return ratio(y, r, c, mul, p), c, p


def burden(z, call, cols=None):
    out = np.full(z.shape[0], np.inf)
    for sl in chunks(z.shape[0], z.shape[1]):
        v = z[sl] if cols is None else z[sl][:, cols]
        ok = call[sl] if cols is None else call[sl][:, cols]
        if v.shape[1]:
            out[sl] = np.nan_to_num(median(np.where(ok, np.abs(v), np.nan), axis=1), nan=np.inf)
    return out


def corroborate(d, rows, z, call, low, rate, scale):
    # Arm-independent chromosome-block replication. Tests compare a low-burden
    # cohort selected on the other block against a signed local RNA event here.
    group = (np.cumsum(d.breaks) - 1) % 2
    if rows.size < 9 or np.unique(group).size < 2:
        return np.zeros(0, dtype=int)
    stable = np.zeros((2, rows.size), bool)
    for k in range(2):
        v = burden(z, call, group == k)
        supported = call.sum(axis=1) >= max(2, int(.45 * d.b))
        order = np.argsort(np.where(supported, v, np.inf), kind='stable')[:max(3, rows.size // 3)]
        stable[k, order[np.isfinite(v[order]) & supported[order]]] = True
    # Genuine observations for the pilot, not imputed counts.
    y, r, _ = d.aggregate(rows, rate)
    for k in range(2):
        inside = stable[1-k]
        outside = ~inside
        if inside.sum() < 3 or outside.sum() < 3:
            return np.zeros(0, dtype=int)
        merit = np.zeros(d.b)
        for j in np.flatnonzero((group == k) & ~d.breaks):
            a = z[:, j-1:j+1].mean(axis=1)
            valid = call[:, j-1] & call[:, j] & (r[:, j-1] > 0) & (r[:, j] > 0)
            ni, no = inside & valid, outside & valid
            if ni.sum() < 3 or no.sum() < 3:
                continue
            i0 = float(np.median(a[ni]))
            b = a[no]
            delta = b - i0
            # A signed tail must recur, rather than being one low-count outlier.
            signal = max(float(np.quantile(delta, .8)), float(-np.quantile(delta, .2)))
            noise = float(np.median(1. / np.sqrt(1. + y[valid, j-1] + y[valid, j]))) / np.log(2.)
            spread = 1.4826 * float(np.median(np.abs(a[ni] - i0)))
            if abs(i0) < .22:
                merit[j] = signal - max(.26, 2. * spread + 1.5 * noise)
        if not np.any(merit > 0):
            return np.zeros(0, dtype=int)
    good = np.intersect1d(low, np.flatnonzero(stable[0] & stable[1]), assume_unique=True)
    return rows[good] if good.size >= 3 else np.zeros(0, dtype=int)


@dataclass
class Calibration:
    scale: float
    used: np.ndarray
    rate: np.ndarray
    support: np.ndarray
    p: float
    offset: np.ndarray
    tau: np.ndarray
    weight: np.ndarray


def calibrate(d, rows):
    live = rows[d.depth[rows] > 0]
    scale = float(np.median(d.depth[live])) if live.size else 1.
    fallback, _ = d.rates(live, scale, positive=True)
    supplied = bool(d.sup.any())
    candidate = live[d.sup[live]] if supplied else live
    seed, seed_support = d.rates(candidate, scale) if supplied else (fallback, fallback > 0)
    seed = np.where(seed_support, seed, fallback)
    normals = candidate[:0]
    retained = normals
    if candidate.size:
        z, call, _ = ratios_for(d, candidate, seed, scale)
        score = burden(z, call)
        rank = np.argsort(score, kind='stable')
        if supplied:
            mid = float(np.median(score))
            mad = float(np.median(np.abs(score-mid)))
            keep = score <= mid + max(.075, 2.5 * 1.4826 * mad)
            retained = candidate[keep]
            normals = retained
        else:
            low = np.sort(rank[:max(1, candidate.size // 3)])
            normals = corroborate(d, candidate, z, call, low, seed, scale)
            retained = normals if normals.size else candidate[low]
        del z, call
    base, assayed = d.rates(retained, scale)
    rate = np.where(assayed, base, fallback)
    used = np.zeros(d.s, bool)
    used[normals] = True
    support = assayed if normals.size else np.zeros(d.g, bool)
    # One stabilized-ratio pseudocount from callable bins of the fitting rows.
    _, r, c = d.aggregate(live, rate, need_call=True)
    p = pseudocount(r, c)
    del _, r, c
    offset = np.zeros(d.b)
    tau = np.full(d.b, .19 if not normals.size else .13)
    weight = np.full(d.b, .45)
    if normals.size >= 2:
        folds = np.array_split(normals, min(4, normals.size))
        null = np.full((normals.size, d.b), np.nan, np.float32)
        at = 0
        for test in folds:
            fit = np.setdiff1d(normals, test, assume_unique=True)
            rr, ss = d.rates(fit, scale)
            z, ok, _ = ratios_for(d, test, rr, scale, p=p)
            _, genuine, _ = d.aggregate(test, ss.astype(float))
            ok &= genuine > 0
            null[at:at+test.size] = np.where(ok, z, np.nan)
            at += test.size
        for lo in range(0, d.b, 48):
            sl = slice(lo, min(d.b, lo+48))
            t = null[:, sl]
            off = np.nan_to_num(median(t, axis=0))
            n = np.isfinite(t).sum(axis=0)
            offset[sl] = off * n / (n + 3.)
            sig = 1.4826 * median(np.abs(t - off), axis=0)
            tau[sl] = np.where(n >= 4, sig, np.nan)
        global_noise = float(median(tau))
        if not np.isfinite(global_noise):
            global_noise = .16
        starts = np.flatnonzero(d.breaks)
        for l, h in zip(starts, np.r_[starts[1:], d.b]):
            local = float(median(tau[l:h]))
            if not np.isfinite(local):
                local = global_noise
            tau[l:h] = np.clip(.65 * np.where(np.isfinite(tau[l:h]), tau[l:h], local) + .35 * global_noise, .075, .55)
        del null, z, ok, genuine
        ny, nr, _ = d.aggregate(normals, rate, support)
        for sl in chunks(normals.size, d.b):
            nr[sl] *= (d.depth[normals[sl]] / scale)[:, None]
            e = nr[sl]
            ny[sl] = np.where(e > 0, np.minimum(40., (ny[sl]-e)**2 / np.maximum(e, 1.)), np.nan)
        for lo in range(0, d.b, 48):
            sl = slice(lo, min(d.b, lo+48))
            v = np.nan_to_num(median(ny[:, sl], axis=0), nan=2.)
            weight[sl] = 1. / np.clip(1. + v, 2., 12.)
    return Calibration(scale, used, rate, support, p, offset, tau, weight)


def regularize(d, cal, z, call):
    for sl in chunks(z.shape[0], z.shape[1]):
        x = z[sl] - cal.offset
        x -= np.nan_to_num(median(np.where(call[sl], x, np.nan), axis=1))[:, None]
        x = np.where(call[sl], np.sign(x) * np.maximum(np.abs(x)-cal.tau, 0.), 0.)
        # Adjacent bins only. Both endpoints must be callable; missing runs break the path.
        nbr = (call[sl, :-1] & call[sl, 1:]) & ~d.breaks[1:]
        out = x.copy()
        ws = .24 * nbr
        out[:, :-1] += ws * (x[:, 1:] - x[:, :-1])
        out[:, 1:] += ws * (x[:, :-1] - x[:, 1:])
        z[sl] = out
    return z


def cna(d, cal, rows):
    z, ok, _ = ratios_for(d, rows, cal.rate, cal.scale, cal.p)
    return regularize(d, cal, z, ok), ok


def exposure(d, cal, rows, genes=None):
    use = cal.support if genes is None else cal.support & genes
    y, r, _ = d.aggregate(rows, cal.rate, use)
    return y, r


def fixed_dist(z, call, centers):
    n = z.shape[0]
    dist = np.empty((n, len(centers)), np.float64)
    for sl in chunks(n, z.shape[1]):
        for j, ctr in enumerate(centers):
            sq = (z[sl] - ctr)**2
            dist[sl, j] = np.sum(sq, axis=1, where=call[sl]) / np.maximum(1, call[sl].sum(axis=1))
    return dist


def centroid(z, call, valid):
    hit = np.zeros(z.shape[1])
    total = np.zeros_like(hit)
    for sl in chunks(z.shape[0], z.shape[1]):
        h = call[sl] & valid[sl, None]
        hit += h.sum(axis=0)
        total += np.sum(z[sl], axis=0, where=h, dtype=np.float64)
    return total / np.maximum(hit, 1)


def signed_split(z, call, valid, center, breaks):
    if valid.sum() < 6 or z.shape[1] == 0:
        return None
    best, threshold = None, .10
    for j in range(z.shape[1]):
        join = j > 0 and not breaks[j]
        ok = valid & call[:, j]
        v = z[:, j] - center[j]
        if join:
            ok &= call[:, j-1]
            v = (v + z[:, j-1] - center[j-1]) * .5
        if ok.sum() < max(6, valid.sum() // 3):
            continue
        a, b = np.quantile(v[ok], [.18, .82])
        if b - a > threshold:
            threshold = b - a
            best = (ok & (v <= a), ok & (v >= b))
    return best


def fixed_centers(z, call, valid, breaks):
    power = fixed_dist(z, call, np.zeros((1, z.shape[1])))[:, 0]
    signal = valid & (power > .012**2)
    if not np.any(signal):
        return np.empty((0, z.shape[1]))
    active = valid & (power >= max(.028**2, .4*float(np.median(power[signal]))))
    if not active.any():
        return np.empty((0, z.shape[1]))
    centers = np.array([centroid(z, call, active)])
    while len(centers) < 4:
        dist = fixed_dist(z, call, centers)
        owner = dist.argmin(axis=1)
        err = dist.min(axis=1)
        targets = sorted(range(len(centers)), key=lambda k: -float(err[active & (owner == k)].sum()))
        proposal = None
        for k in targets:
            tails = signed_split(z, call, active & (owner == k), centers[k], breaks)
            if tails is not None:
                proposal = np.vstack((np.delete(centers, k, axis=0), [centroid(z, call, t) for t in tails]))
                break
        if proposal is None:
            break
        for _ in range(5):
            new_owner = fixed_dist(z, call, proposal).argmin(axis=1)
            groups = [active & (new_owner == j) for j in range(len(proposal))]
            if any(g.sum() < max(2, int(.025*active.sum())) for g in groups):
                proposal = None
                break
            proposal = np.array([centroid(z, call, g) for g in groups])
        if proposal is None:
            break
        new_err = fixed_dist(z, call, proposal).min(axis=1)
        if (err[active]-new_err[active]).mean() <= max(.0012, .10*err[active].mean()):
            break
        centers = proposal
    return centers


def fixed_prior(z, call, centers, valid):
    # Include a zero-CNA center as the fixed geometric null.
    ds = fixed_dist(z, call, np.vstack((np.zeros((1, z.shape[1])), centers)))
    score = (ds[:, :1] - ds[:, 1:]) / .006 - .35
    prob = np.exp(score - logsumexp(np.c_[np.zeros(len(z)), score], axis=1)[:, None])
    prob[~valid] = 0.
    return prob


def pool(y, e, joint, weight):
    n, b = y.shape
    k = joint.shape[1]
    yc = np.zeros((k, 3, b))
    ec = np.zeros_like(yc)
    for sl in chunks(n, b, 1048576):
        a = joint[sl].reshape(-1, k*3).astype(np.float32, copy=False).T
        # Restrict Y at the same positive-E entries that define the fit.
        yc += (a @ np.where(e[sl] > 0, y[sl], 0.)).reshape(k, 3, b)
        ec += (a @ e[sl]).reshape(k, 3, b)
    yc *= weight
    ec *= weight
    return yc, ec * (1.-F)[None, :, None], ec * F[None, :, None]


@dataclass
class Template:
    q: np.ndarray
    fit: np.ndarray
    paths: list
    changes: int


def template(yc, u, v, breaks):
    k, _, b = yc.shape
    q = np.ones((k, b))
    fit = (u+v).sum(axis=1) >= .25
    costs = np.zeros((k, b, len(Q)))
    for h, value in enumerate(Q):
        mul = 1. - F + F * value
        # Weighted Poisson log likelihood relative to q=1. Factors independent of q cancel.
        costs[:, :, h] = (v*(value-1.) - yc*np.log(mul)[None, :, None]).sum(axis=1) + .18*abs(np.log2(value))
    for j in range(k):
        ok = fit[j]
        starts = np.flatnonzero(ok & (breaks | ~np.r_[False, ok[:-1]]))
        stops = np.flatnonzero(ok & (np.r_[breaks[1:], True] | ~np.r_[ok[1:], False]))+1
        for lo, hi in zip(starts, stops):
            dp = costs[j, lo].copy()
            back = np.empty((hi-lo, len(Q)), np.int8)
            levels = np.arange(len(Q))
            for ix in range(lo+1, hi):
                best = int(dp.argmin())
                stay = dp <= dp[best] + CHANGE
                back[ix-lo] = np.where(stay, levels, best)
                dp = costs[j, ix] + np.minimum(dp, dp[best]+CHANGE)
            state = int(dp.argmin())
            for ix in range(hi-1, lo-1, -1):
                q[j, ix] = Q[state]
                if ix > lo:
                    state = int(back[ix-lo, state])
    paths = []
    changes = 0
    for j in range(k):
        switches = np.r_[True, (np.diff(q[j]) != 0) | (fit[j, 1:] != fit[j, :-1])] if b else np.zeros(0, bool)
        starts = np.flatnonzero(breaks | switches)
        paths.append(starts)
        changes += int(np.count_nonzero(switches[1:] & ~breaks[1:] & fit[j, 1:] & fit[j, :-1]))
    return Template(q, fit, paths, changes)


def evidence(y, e, model, weight):
    n, b = y.shape
    k = len(model.q)
    scores = np.zeros((n, k, 3))
    for sl in chunks(n, b):
        yw = np.where(e[sl] > 0, y[sl]*weight, 0.)
        ew = e[sl]*weight
        for j, starts in enumerate(model.paths):
            q = model.q[j, starts]
            if not np.any(q != 1.):
                continue
            ys = np.add.reduceat(yw, starts, axis=1)
            es = np.add.reduceat(ew, starts, axis=1)
            delta = (q[:, None] - 1.) * F
            scores[sl, j] = ys @ np.log1p(delta) - es @ delta
    return scores


def assign(y, e, model, weight, valid, geometric=None):
    k = len(model.q)
    if not k:
        return np.zeros((len(y), 0, 3)), 0.
    l = evidence(y, e, model, weight)
    if geometric is not None:
        # Fixed memberships are determined by RNA-CNA geometry only;
        # count evidence can choose dilution conditional on membership.
        return geometric[:, :, None]*np.exp(l-logsumexp(l, axis=2, keepdims=True)), 0.
    usable = np.any(model.fit & (model.q != 1.), axis=1)
    l[:, ~usable] = -np.inf
    scaled = (l - np.log(3*k)).reshape(len(y), 3*k)
    norm = logsumexp(np.c_[np.zeros(len(y)), scaled], axis=1)
    w = np.exp(scaled - norm[:, None]).reshape(len(y), k, 3)
    w[~valid] = 0.
    # Log mixture predictive gain over the all-neutral alternative, less complexity.
    score = float(np.sum(norm[valid] - np.log(2.)) - CHANGE*model.changes - 5*k)
    return w, score


def support_rows(e):
    return e.sum(axis=1, dtype=np.float64) > 0


def fit_models(d, cal, z, call, y, e, eligible):
    valid = eligible & support_rows(e)
    initial = fixed_centers(z, call, valid, d.breaks)
    empty = template(np.zeros((0, 3, d.b)), np.zeros((0, 3, d.b)), np.zeros((0, 3, d.b)), d.breaks)
    nil = (empty, np.zeros((len(y), 0, 3)), initial[:0])
    if not len(initial):
        return nil, nil
    p = fixed_prior(z, call, initial, valid)
    w = np.zeros((len(y), len(initial), 3))
    w[:, :, -1] = p
    fixed = template(*pool(y, e, w, cal.weight), d.breaks)
    wf, _ = assign(y, e, fixed, cal.weight, valid, p)
    starts = [initial]
    single = centroid(z, call, valid & (p.sum(axis=1) > .48))
    tails = signed_split(z, call, valid, single, d.breaks)
    if tails is not None:
        starts.append(np.array([centroid(z, call, g) for g in tails]))
    if len(starts) == 1 or len(initial) > 1:
        starts.append(single[None, :])
    best_score = 0.
    best = nil
    for center in starts[:3]:
        joint = np.zeros((len(y), len(center), 3))
        joint[:, :, -1] = fixed_prior(z, call, center, valid)
        last = -np.inf
        for _ in range(6):
            model = template(*pool(y, e, joint, cal.weight), d.breaks)
            upd, score = assign(y, e, model, cal.weight, valid)
            mass = upd.sum(axis=(0, 2))
            keep = (mass >= min(1.15, .55*valid.sum())) & np.any(model.q != 1., axis=1)
            # Merge indistinguishable templates; seed the merged update with both soft masses.
            for j in range(len(keep)):
                if not keep[j]:
                    continue
                for h in range(j):
                    both = model.fit[j] & model.fit[h]
                    if keep[h] and both.any() and np.mean(np.abs(np.log2(model.q[j, both]/model.q[h, both]))) < .07:
                        upd[:, h] += upd[:, j]
                        keep[j] = False
                        break
            if not keep.any():
                break
            if not keep.all():
                joint = upd[:, keep].copy()
                continue
            if score < last - 1.e-5:
                break
            if score > best_score:
                best_score, best = score, (model, upd, center)
            if score - last < .005 or np.max(np.abs(upd-joint), initial=0.) < .002:
                break
            joint, last = upd, score
    return (fixed, wf, initial), best


def hard(joint):
    out = np.full(len(joint), -1, np.int32)
    if joint.shape[1]:
        p = joint.sum(axis=2)
        owner = p.argmax(axis=1)
        yes = p.max(axis=1) >= .55
        out[yes] = owner[yes]
    return out


def history(d, cal, model, joint, labels, y, e, eligible, call):
    ids = np.unique(labels[labels >= 0])
    scores = np.full(len(ids), np.nan)
    assigned = (labels >= 0) & eligible
    domain = 0
    for sl in chunks(len(y), d.b):
        domain += int(np.count_nonzero(call[sl] & assigned[sl, None]))
    omitted = domain
    if not len(ids) or not cal.used.any():
        return ids, scores, domain, omitted
    for i, k in enumerate(ids):
        rows = labels == k
        j = joint[:, k:k+1].copy()
        j[~rows] = 0.
        counts, u, v = pool(y, e, j, cal.weight)
        base = u[0] + v[0]
        fit = model.fit[k] & (base.sum(axis=0) >= .25)
        path = model.paths[k]
        use = fit & eligible.any()
        if np.count_nonzero(use) < 2 or not np.any(use & (model.q[k] != 1.)):
            continue
        yy = np.add.reduceat(counts[0]*use, path, axis=1)
        ee = np.add.reduceat(base*use, path, axis=1)
        useful = ee.sum(axis=0) >= .25
        yy, ee = yy[:, useful], ee[:, useful]
        if ee.shape[1] < 2 or ee.sum() < 8.:
            continue
        # The same observations, segments and support are used for both histories.
        evidence_by_history, ml = [], []
        states = np.arange(9)
        for initial in (2, 4):
            prior = -.85*np.abs(states-initial)
            prior -= logsumexp(prior)
            marginal, maximum = [], []
            for scale in np.exp(np.linspace(-.32, .32, 7)):
                q = scale*states/initial
                for shift in (-1, 0, 1):
                    dilution = F[np.clip(np.arange(3)+shift, 0, 2)]
                    mul = np.maximum(1.e-4, 1. + dilution[:, None]*(q-1.))
                    ll = yy.T @ np.log(mul) - ee.T @ (mul-1.)
                    marginal.append(float(logsumexp(ll+prior, axis=1).sum()) + np.log(.6 if shift == 0 else .2))
                    maximum.append(float(ll.max(axis=1).sum()))
            evidence_by_history.append(float(logsumexp(marginal)-np.log(7)))
            ml.append(max(maximum))
        # Credit only bins in segments that entered both history likelihoods.
        actual = use.copy()
        actual[:path[0]] = False
        actual[path[0]:] &= np.repeat(useful, np.diff(path, append=d.b))
        for sl in chunks(len(y), d.b):
            orig = call[sl] & (rows[sl] & eligible[sl])[:, None]
            omitted -= int(np.count_nonzero(orig & actual & (e[sl] > 0)))
        if abs(ml[1]-ml[0]) <= .10:
            scores[i] = .5
        else:
            scores[i] = expit(np.clip((evidence_by_history[1]-evidence_by_history[0]) / (1.+np.sqrt(ee.shape[1])), -8., 8.))
    return ids, scores, domain, omitted


def original_call(d, rows):
    ok = np.zeros((len(rows), d.b), bool)
    if not d.g:
        return ok
    order = d.order
    bins, first = np.unique(d.mapping[order], return_index=True)
    for sl in chunks(len(rows), d.g):
        obs = d.m[np.ix_(rows[sl], order)]
        ok[sl, bins] = np.logical_or.reduceat(obs, first, axis=1) & (d.depth[rows[sl], None] > 0)
    return ok


def compare_direction(d, cal, test, models, genes, neutral):
    ya, ra = exposure(d, cal, test, genes)
    sumr = ra.sum(axis=1, dtype=np.float64)
    sumy = np.sum(ya, axis=1, dtype=np.float64, where=ra > 0)
    valid = (sumr > 0) & (sumy > 0)
    lam = np.divide(sumy, sumr, out=np.full_like(sumr, neutral), where=valid)
    za = np.zeros_like(ya)
    ok = (ra > 0) & valid[:, None]
    for sl in chunks(len(test), d.b):
        za[sl] = ya[sl]
        ra[sl] *= valid[sl, None]
    ratio(za, ra, ok, 1./lam, cal.p)
    regularize(d, cal, za, ok)
    for sl in chunks(len(test), d.b):
        ra[sl] *= lam[sl, None]
    fits = []
    for index, (tpl, _, centers) in enumerate(models):
        geom = fixed_prior(za, ok, centers, valid) if index == 0 and len(centers) else None
        w, _ = assign(ya, ra, tpl, cal.weight, valid, geom)
        fits.append((tpl, w))
    del ya, ra, za, ok
    yb, eb = exposure(d, cal, test, ~genes)
    original = original_call(d, test)
    denom, common, avail = int(original.sum()), 0, 0
    eligible_rows = int(np.count_nonzero(original.any(axis=1)))
    refit, refit_mass = fits[1]
    refit_scored_rows = refit_event_scored_rows = 0
    diff = 0.
    for sl in chunks(len(test), d.b):
        e = eb[sl]*lam[sl, None]
        y = yb[sl]
        ok = original[sl] & (e > 0)
        avail += int(ok.sum())
        nonnull = refit_mass[sl].sum(axis=2) > 0
        refit_scored_rows += int(np.count_nonzero(ok.any(axis=1) & nonnull.any(axis=1)))
        event_rows = np.zeros(len(e), dtype=bool)
        for k, q in enumerate(refit.q):
            event_rows |= nonnull[:, k] & (ok & refit.fit[k] & (q != 1.)).any(axis=1)
        refit_event_scored_rows += int(np.count_nonzero(event_rows))
        if len(fits[0][0].q) and len(fits[1][0].q):
            a = np.any((fits[0][1][sl].sum(axis=2) > .05)[:, :, None] & fits[0][0].fit, axis=1)
            b = np.any((fits[1][1][sl].sum(axis=2) > .05)[:, :, None] & fits[1][0].fit, axis=1)
            common += int((ok & a & b).sum())
        values = []
        for tpl, w in fits:
            j = w[sl]
            base = np.maximum(1.-j.sum(axis=(1, 2)), 1.e-15)
            acc = np.broadcast_to(np.log(base)[:, None], e.shape).copy()
            for k, q in enumerate(tpl.q):
                for h, f in enumerate(F):
                    delta = f*(q-1.)
                    p = j[:, k, h]
                    lp = np.full(p.shape, -np.inf)
                    np.log(p, out=lp, where=p > 0)
                    np.logaddexp(acc, lp[:, None]+y*np.log1p(delta)-e*delta, out=acc)
            values.append(acc)
        diff += float(np.sum(values[1]-values[0], where=ok))
    return dict(eligible_bins=denom, scored_bins=avail, common_fit_bins=common,
                unavailable_bins=denom-avail, assignment_rows=int(valid.sum()),
                eligible_rows=eligible_rows, refit_scored_rows=refit_scored_rows,
                refit_event_scored_rows=refit_event_scored_rows,
                margin_per_eligible_bin=diff/denom if denom and avail else None)


def fit_held_out_pair(d):
    # Deterministic spot split independent of counts, stratified on the supplied mask.
    test = np.concatenate([np.flatnonzero(~d.sup)[4::5], np.flatnonzero(d.sup)[4::5]])
    test.sort()
    train = np.setdiff1d(np.arange(d.s), test, assume_unique=True)
    test = test[~d.sup[test]]
    vacant = dict(eligible_bins=0, scored_bins=0, common_fit_bins=0, unavailable_bins=0,
                  assignment_rows=0, margin_per_eligible_bin=None)
    if not len(test) or not len(train) or not d.g:
        return dict(attempted=False, a_to_b=vacant, b_to_a=vacant)
    cal = calibrate(d, train)
    if not cal.used.any() or not (cal.rate[cal.support] > 0).any():
        original = original_call(d, test)
        bins = int(original.sum())
        unavailable = dict(vacant, eligible_bins=bins, unavailable_bins=bins,
                           eligible_rows=int(np.count_nonzero(original.any(axis=1))))
        return dict(attempted=False, a_to_b=unavailable, b_to_a=unavailable)
    z, c = cna(d, cal, train)
    y, e = exposure(d, cal, train)
    sy = np.sum(y, axis=1, where=e>0, dtype=np.float64)
    sr = e.sum(axis=1, dtype=np.float64)
    neutral = float(np.median(sy[(sy>0)&(sr>0)]/sr[(sy>0)&(sr>0)])) if ((sy>0)&(sr>0)).any() else 1.
    for sl in chunks(len(train), d.b):
        e[sl] *= (d.depth[train[sl]]/cal.scale)[:, None]
    models = fit_models(d, cal, z, c, y, e, ~cal.used[train])
    del z, c, y, e
    a = compare_direction(d, cal, test, models, ~d.half, neutral)
    b = compare_direction(d, cal, test, models, d.half, neutral)
    attempted = a['scored_bins'] > 0 and b['scored_bins'] > 0
    return dict(scheduled=True, attempted=attempted, a_to_b=a, b_to_a=b)


def held_out(d):
    result = fit_held_out_pair(d)
    result.setdefault('scheduled', False)
    for direction in ('a_to_b', 'b_to_a'):
        side = result[direction]
        side.setdefault('eligible_rows', 0)
        side.setdefault('refit_scored_rows', 0)
        side.setdefault('refit_event_scored_rows', 0)
    return result


def descriptors(d, archive, mode):
    valid = np.zeros(d.s, bool)
    x = np.zeros((d.s, 18), np.float32)
    # Withholding acts only through patch descriptors.
    flag = archive.get('image_available', np.array(False))
    if flag.shape not in [(), (1,)] or flag.dtype.kind != 'b':
        raise ValueError('invalid image_available')
    if not bool(flag.item()) or mode == 'withheld':
        return x, valid
    rgb = archive['image_rgb']
    xy = archive['image_coordinates']
    mask = archive['image_mask']
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8 or xy.shape != (d.s, 2) or xy.dtype.kind not in 'iuf' or mask.shape != (d.s,) or mask.dtype.kind != 'b':
        raise ValueError('invalid image axes')
    height, width = rgb.shape[:2]
    within = (xy[:, 0]>=0) & (xy[:, 0]<width) & (xy[:, 1]>=0) & (xy[:, 1]<height)
    for i in np.flatnonzero(mask & within & np.isfinite(xy).all(axis=1)):
        xx, yy = np.rint(xy[i]).astype(int)
        pieces = []
        for radius in (5, 13):
            patch = rgb[max(0, yy-radius):min(height, yy+radius+1), max(0, xx-radius):min(width, xx+radius+1)]
            if min(patch.shape[:2]) < radius:
                break
            od = -np.log((patch.astype(np.float32)+1.)/256.)
            if np.mean(od.mean(axis=2) > .12) < .25:
                break
            grad = .5*(np.abs(np.diff(od, axis=0)).mean(axis=(0, 1)) + np.abs(np.diff(od, axis=1)).mean(axis=(0, 1)))
            pieces.extend([od.mean(axis=(0, 1)), od.std(axis=(0, 1)), grad])
        if len(pieces) == 6:
            x[i] = np.concatenate(pieces)
            valid[i] = True
    for sec in np.unique(d.sections[valid]):
        rows = np.flatnonzero(valid & (d.sections == sec))
        z = x[rows]
        med = np.median(z, axis=0)
        x[rows] = np.clip((z-med)/np.maximum(.035, 1.4826*np.median(np.abs(z-med), axis=0)), -4., 4.)
        if mode == 'shuffled' and rows.size > 1:
            x[rows] = np.roll(x[rows], max(1, rows.size//3), axis=0)
    return x, valid


def spatial(d, z, call, archive, mode):
    x, patch = descriptors(d, archive, mode)
    ok = d.spatial & np.isfinite(d.coords).all(axis=1) & call.any(axis=1)
    out = z.copy()
    edges = rows_changed = image_rows = changed_edges = pairs = 0
    abs_space = abs_image = 0.
    for sec in np.unique(d.sections[ok]):
        rows = np.flatnonzero(ok & (d.sections == sec))
        n = rows.size
        if n < 2:
            continue
        coords, inverse = np.unique(d.coords[rows], axis=0, return_inverse=True)
        inverse = inverse.ravel()
        idx = np.argsort(inverse, kind='stable')
        edges_by_coord = np.searchsorted(inverse[idx], np.arange(len(coords)+1))
        tree = cKDTree(coords)
        size = min(10, len(coords))
        dist, near = tree.query(coords, k=list(range(1, size+1)))
        positive = dist[:, 1] if size > 1 else np.zeros(0)
        unit = float(np.median(positive)) if positive.size else 1.
        for u in range(len(coords)):
            cutoff = min(float(dist[u, -1]), 2.75*unit)
            g = near[u, dist[u] <= cutoff]
            if size < len(coords) and dist[u, -1] <= cutoff:
                g = np.array(tree.query_ball_point(coords[u], np.nextafter(cutoff, np.inf)), dtype=int)
            delta = np.linalg.norm(coords[g]-coords[u], axis=1)
            cand = []
            for j in np.lexsort((g, delta))[:10]:
                members = idx[edges_by_coord[g[j]]:edges_by_coord[g[j]+1]][:9]
                cand.extend((float(delta[j]), int(rows[a])) for a in members)
            cand.sort()
            for a in idx[edges_by_coord[u]:edges_by_coord[u+1]]:
                i = rows[a]
                neighbors = [(dis, j) for dis, j in cand if j != i][:8]
                w0, w1, jj, masks = [], [], [], []
                for dis, j in neighbors:
                    both = call[i] & call[j]
                    if both.sum() < min(d.b, 3) or not both.any():
                        continue
                    err = float(np.mean(np.abs(z[i, both]-z[j, both])))
                    if err > .30:
                        continue
                    w = np.exp(-dis/max(unit, 1.e-8)-err/.14)
                    mod = 1.
                    if patch[i] and patch[j]:
                        pairs += 1
                        mod = max(.22, float(np.exp(-np.mean((x[i]-x[j])**2)/2.)))
                    w0.append(w)
                    w1.append(w*mod)
                    jj.append(j)
                    masks.append(both)
                if not jj:
                    continue
                w0, w1 = np.asarray(w0), np.asarray(w1)
                m = np.asarray(masks)
                # Effective coefficient on each callable neighbor. Row sum a <= .24.
                base = w0[:, None]*m
                img = w1[:, None]*m
                base *= .24/(1.+base.sum(axis=0))
                img *= .24/(1.+img.sum(axis=0))
                delta = z[jj]-z[i]
                aa = np.sum(base*delta, axis=0)
                bb = np.sum(img*delta, axis=0)
                out[i] = z[i] + bb
                edges += len(jj)
                changed_edges += int(np.count_nonzero(np.any(np.abs(base-img)>1.e-8, axis=1)))
                rows_changed += int(np.any(np.abs(out[i]-z[i])>1.e-7))
                image_rows += int(np.any(np.abs(aa-bb)>1.e-7))
                abs_space += float(np.sum(np.abs(bb)))
                abs_image += float(np.sum(np.abs(aa-bb)))
    eligible = int(ok.sum())
    return out, dict(valid_patches=int(patch.sum()), eligible_spatial_rows=eligible, rna_edges=edges,
                     patch_pairs=pairs, changed_effective_edges=changed_edges, changed_cna_rows=rows_changed,
                     image_changed_cna_rows=image_rows, mean_abs_space=abs_space/max(1, int(call.sum())),
                     mean_abs_image=abs_image/max(1, int(call.sum())))


def partition_changed(a, b):
    ka, kb = np.unique(a[a >= 0]), np.unique(b[b >= 0])
    matches = int(np.count_nonzero((a < 0) & (b < 0)))
    if ka.size and kb.size:
        counts = np.array([[np.count_nonzero((a==j) & (b==k)) for k in kb] for j in ka])
        x, y = linear_sum_assignment(-counts)
        matches += int(counts[x, y].sum())
    return len(a)-matches


def run(d, archive, membership, patches):
    held = held_out(d)
    rows = np.arange(d.s)
    cal = calibrate(d, rows)
    z, call = cna(d, cal, rows)
    eligible = ~cal.used & (d.depth > 0) & call.any(axis=1)
    if cal.support.any() and eligible.any():
        y, e = exposure(d, cal, rows)
        for sl in chunks(d.s, d.b):
            e[sl] *= (d.depth[sl]/cal.scale)[:, None]
        models = fit_models(d, cal, z, call, y, e, eligible)
        labels_fixed = hard(models[0][1])
        labels_refit = hard(models[1][1])
        index = int(membership == 'refit')
        tpl, joint, _ = models[index]
        labels = labels_refit if index else labels_fixed
        ids, scores, domain, omitted = history(d, cal, tpl, joint, labels, y, e, eligible, call)
        del models, tpl, joint, y, e
    else:
        labels = labels_fixed = labels_refit = np.full(d.s, -1, np.int32)
        ids = np.zeros(0, np.int32)
        scores = np.zeros(0)
        domain = omitted = 0
    rel, image = spatial(d, z, call, archive, patches)
    n = int(eligible.sum())
    assigned = int(np.count_nonzero(labels >= 0))
    diagnostic('intervention', 0, eligible=n, selected=assigned,
               changed=partition_changed(labels_fixed, labels) if membership == 'refit' else 0)
    diagnostic('intervention', 1, eligible=image['eligible_spatial_rows'], selected=image['changed_cna_rows'],
               changed=image['changed_cna_rows'], mean_absolute_change=image['mean_abs_space'])
    diagnostic('intervention', 2, eligible=image['eligible_spatial_rows'], selected=image['image_changed_cna_rows'],
               changed=image['image_changed_cna_rows'], mean_absolute_change=image['mean_abs_image'])
    summary = dict(held_out=held, imaging=image, reference_mode='supplied' if d.sup.any() else 'inferred',
                   supplied_rows=int(d.sup.sum()), normal_rows=int(cal.used.sum()),
                   genuine_genes=int(cal.support.sum()), callable_entries=int(call.sum()),
                   eligible_rows=n, assigned_rows=assigned, finite_history_rows=int(np.isfinite(scores).sum()),
                   history_domain_entries=domain, history_omitted_entries=omitted,
                   history_fitted_entries=domain-omitted)
    print('[candidate-comparison] ' + json.dumps(summary, allow_nan=False), file=sys.stderr)
    return dict(relative_cna=rel, callable_mask=call, normal_reference_mask=cal.used,
                clone_labels=labels, wgd_clone_ids=ids, wgd_score=scores)


def main(argv=None):
    cli = argparse.ArgumentParser()
    cli.add_argument('--input', required=True)
    cli.add_argument('--output', required=True)
    cli.add_argument('--membership', choices=['fixed', 'refit'], default='refit')
    cli.add_argument('--patches', choices=['aligned', 'withheld', 'shuffled'], default='aligned')
    args = cli.parse_args(argv)
    try:
        with np.load(args.input, allow_pickle=False) as archive:
            data = Input(archive)
            payload = run(data, archive, args.membership, args.patches)
        np.savez_compressed(args.output, **payload)
    except (ValueError, TypeError, IndexError, KeyError, OSError) as exc:
        print(f'input/output rejected: {exc}', file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
