"""Host-bin recurrent event pooling; no evaluator imports or calibration files."""
import os
for _key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[_key] = '2'

import argparse
from dataclasses import dataclass
import heapq
import json
import tempfile
import warnings
from pathlib import Path

import numpy as np
from scipy.special import logsumexp
from scipy.stats import binom

TILE = 262144
F_GRID = np.array([.25, .50, .75, 1.])
LN2 = np.log(2.)


def diag(stage, mid, **kw):
    print('[bioalgo-diagnostic] ' + json.dumps(dict(stage=stage, mechanism_id=mid, **kw), allow_nan=False), flush=True)


def blocks(rows, width, budget=TILE):
    step = max(1, budget // max(1, width))
    for i in range(0, len(rows), step):
        yield rows[i:i+step]


def mix64(x):
    x = np.asarray(x, dtype=np.uint64)
    with np.errstate(over='ignore'):
        z = x + np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> 27)) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> 31)


class Scratch:
    def __init__(self, path):
        self.path = Path(path)
        self.serial = 0

    def array(self, shape, dtype):
        if np.prod(shape, dtype=np.int64) * np.dtype(dtype).itemsize < (32 << 20):
            return np.empty(shape, dtype=dtype)
        self.serial += 1
        return np.memmap(self.path / str(self.serial), mode='w+', shape=shape, dtype=dtype)

    def discard(self, a):
        if isinstance(a, np.memmap):
            name = a.filename
            a._mmap.close()
            os.unlink(name)


class Data:
    def __init__(self, archive, scratch):
        self.scratch = scratch
        self.x = archive['counts']
        self.m = archive['count_mask']
        self.S, self.G = self.x.shape
        self.B = len(archive['bin_ids'])
        self.chrom = archive['bin_chromosomes']
        self.join = self.chrom[1:] == self.chrom[:-1]
        self.run = np.r_[0, np.cumsum(~self.join)] if self.B else np.empty(0, int)
        # Host bin order is authoritative: enclosing intervals may overlap.
        mapping = archive['gene_to_bin']
        self.order = np.lexsort((archive['gene_ids'], mapping))
        ordered = mapping[self.order]
        self.tiles = []
        for j in range(0, self.G, 4096):
            b = ordered[j:j+4096]
            cuts = np.r_[0, np.flatnonzero(b[1:] != b[:-1]) + 1]
            self.tiles.append((j, self.order[j:j+len(b)], cuts, b[cuts]))
        self.supplied = archive['reference_mask'] if 'reference_mask' in archive else np.zeros(self.S, bool)
        self.hidden = not bool(np.any(self.supplied))
        self.row = np.arange(self.S)
        self.hash = mix64(self.row)
        self.fold = self.hash % 10
        self.y = scratch.array((self.S, self.B), np.float64)
        self.c = scratch.array((self.S, self.B), np.bool_)
        self.depth = np.zeros(self.S)
        self.assayed = np.zeros(self.S, dtype=np.int64)
        # First aggregate raw observations and the assay support, independently of p.
        for rr in blocks(self.row, self.B):
            self.y[rr] = 0.
            self.c[rr] = False
        for _, cols, cuts, bins in self.tiles:
            for rr in blocks(self.row, len(cols)):
                ix = np.ix_(rr, cols)
                mask = self.m[ix]
                val = self.x[ix]
                val[~mask] = 0
                self.assayed[rr] += mask.sum(axis=1)
                dst = np.ix_(rr, bins)
                self.y[dst] += np.add.reduceat(val, cuts, axis=1, dtype=np.float64)
                self.c[dst] |= np.logical_or.reduceat(mask, cuts, axis=1)
        for rr in blocks(self.row, self.B):
            self.depth[rr] = self.y[rr].sum(axis=1)
            self.c[rr] &= self.depth[rr, None] > 0
        self.positive = np.flatnonzero(self.depth > 0)
        self.inv = np.zeros(self.S)
        if self.G:
            self.inv[self.positive] = self.assayed[self.positive] / (self.G * self.depth[self.positive])

    def mass(self, rows, prior):
        out = np.empty(self.G)
        for _, cols, _, _ in self.tiles:
            numer = 2. * prior[cols]
            denom = np.full(len(cols), 2.)
            for rr in blocks(rows, len(cols)):
                ix = np.ix_(rr, cols)
                mask = self.m[ix]
                val = self.x[ix].astype(np.float64)
                val[~mask] = 0.
                val *= self.inv[rr, None]
                numer += val.sum(axis=0)
                denom += mask.sum(axis=0)
            out[cols] = numer / denom
        return out / out[self.order].sum()

    def tile_mass(self, rows, p):
        a = np.zeros((len(rows), self.B), dtype=np.float32)
        for _, cols, cuts, bins in self.tiles:
            pp = p[cols]
            for i in range(0, len(rows), max(1, TILE // len(cols))):
                j = min(len(rows), i + max(1, TILE // len(cols)))
                mask = self.m[np.ix_(rows[i:j], cols)]
                # Read archive rows, but accumulate into their positions in this result.
                a[i:j, bins] += np.add.reduceat(mask * pp, cuts, axis=1)
        return a

    def fill_a(self, a, p):
        for rr in blocks(self.row, self.B):
            a[rr] = self.tile_mass(rr, p)


def exposure(a, depth):
    den = a.sum(axis=1, dtype=np.float64)
    scale = np.divide(depth, den, out=np.zeros(len(depth)), where=den > 0)
    return a * scale[:, None]


def windows(y, e, c, join):
    yw, ew = y.copy(), e.copy()
    if c.shape[1] > 1:
        edge = c[:, :-1] & c[:, 1:] & join
        yw[:, 1:] += y[:, :-1] * edge
        yw[:, :-1] += y[:, 1:] * edge
        ew[:, 1:] += e[:, :-1] * edge
        ew[:, :-1] += e[:, 1:] * edge
        if c.shape[1] > 2:
            edge2 = edge[:, :-1] & edge[:, 1:]
            yw[:, 2:] += y[:, :-2] * edge2
            yw[:, :-2] += y[:, 2:] * edge2
            ew[:, 2:] += e[:, :-2] * edge2
            ew[:, :-2] += e[:, 2:] * edge2
    return np.clip(np.log2((yw + 8.) / (ew + 8.)), -2., 2.), ew


def quiet(data, rows, p, minimum):
    scores = np.full(len(rows), np.nan)
    offset = 0
    for rr in blocks(rows, data.B, TILE // 2):
        c = data.c[rr]
        e = exposure(data.tile_mass(rr, p), data.depth[rr])
        z, ew = windows(data.y[rr], e, c, data.join)
        valid = c & (ew >= 8.)
        n = valid.sum(axis=1)
        np.divide((np.abs(z) * valid).sum(axis=1), n,
                  where=n >= minimum, out=scores[offset:offset+len(rr)])
        offset += len(rr)
    return scores


@dataclass
class Calibration:
    p: np.ndarray
    used: np.ndarray
    alternatives: tuple


# Inferred-endpoint fitting uses a separate masked compositional likelihood.
_EP_F = np.array([1./3., 2./3., 1.])
_EP_SELECTION = .0005
_EP_AUDIT = .0003


def _ep_coeff(k):
    h = np.zeros((1 + k*len(_EP_F), k+1))
    h[0, 0] = 1.
    for j in range(k):
        sl = slice(1 + j*len(_EP_F), 1 + (j+1)*len(_EP_F))
        h[sl, 0] = 1. - _EP_F
        h[sl, j+1] = _EP_F
    return h


def _ep_prior(h):
    p = np.full(len(h), .8 / (len(h)-1))
    p[0] = .2
    return np.log(p)


def _ep_binmass(data, p):
    m = np.zeros(data.B)
    for _, cols, cuts, bins in data.tiles:
        m[bins] += np.add.reduceat(p[cols], cuts)
    return m / m.sum()


def _ep_runs(join, good):
    starts = np.flatnonzero(good & np.r_[True, ~(join & good[:-1])])
    ends = 1 + np.flatnonzero(good & np.r_[~(join & good[1:]), True])
    return list(zip(starts.tolist(), ends.tolist()))


def _ep_partition(u, v, good, join):
    # Fit-start segmentation only; during EM the resulting segment coefficient
    # is refit with normalized masked count evidence, not with this seed ratio.
    ids = np.full(len(u), -1, dtype=int)
    pu, pv = np.r_[0., np.cumsum(u)], np.r_[0., np.cumsum(v)]

    def value(x, e):
        return x * np.log(np.maximum(x, 1e-12) / np.maximum(e, 1e-12))

    serial = 0
    for lo, hi in _ep_runs(join, good):
        leaves = [(lo, hi)]
        for _ in range(5):
            best = (12., -1, -1)
            for l, r in leaves:
                t = np.arange(l+2, r-1)
                if not len(t):
                    continue
                xl, xr = pu[t]-pu[l], pu[r]-pu[t]
                el, er = pv[t]-pv[l], pv[r]-pv[t]
                gain = value(xl, el) + value(xr, er) - value(pu[r]-pu[l], pv[r]-pv[l])
                j = int(np.argmax(gain))
                if gain[j] > best[0]:
                    best = (float(gain[j]), l, int(t[j]))
            if best[1] < 0:
                break
            j = next(i for i, (l, _) in enumerate(leaves) if l == best[1])
            l, r = leaves[j]
            leaves[j:j+1] = [(l, best[2]), (best[2], r)]
        for l, r in leaves:
            ids[l:r] = serial
            serial += 1
    return ids


def _ep_coef_update(u, v, m, ids):
    # Maximize U log(r) - V r under sum(m*r)=1, r in [.15,5].
    # Unsupported bins remain at one and use their own full-assay mass.
    active = ids >= 0
    out = np.ones(len(ids))
    if not active.any():
        return out
    g = ids[active]
    x = np.bincount(g, weights=u[active])
    e = np.bincount(g, weights=v[active])
    w = np.bincount(g, weights=m[active])
    goal = w.sum()
    lo, hi = .15, 5.
    rate = x/w
    pivot = -e/w
    empty = x == 0.

    def heights(price):
        den = price - pivot
        return np.clip(np.divide(rate, den, out=np.full_like(rate, hi), where=den > 0.), lo, hi)

    left = np.min(pivot + rate/hi)
    right = np.max(pivot + rate/lo)
    h_left = np.full_like(rate, hi)
    h_right = np.full_like(rate, lo)
    # At a zero-count breakpoint, the minimizer of the linear cost can
    # use any height. Locate a jump containing the target before bisecting
    # a continuous interval. Positive-count segment heights stay fixed.
    jumps = np.unique(pivot[empty])
    first, last = 0, len(jumps)
    while first < last:
        j = (first + last)//2
        price = jumps[j]
        h_hi = heights(price)
        flat = empty & (pivot == price)
        h_lo = h_hi.copy()
        h_lo[flat] = lo
        low_mass = w @ h_lo
        if low_mass > goal:
            left, h_left = price, h_lo
            first = j + 1
        elif w @ h_hi < goal:
            right, h_right = price, h_hi
            last = j
        else:
            h_lo[flat] = np.clip(lo + (goal - low_mass)/w[flat].sum(), lo, hi)
            out[active] = h_lo[g]
            return out

    for _ in range(60):
        mid = left + .5*(right-left)
        if not left < mid < right:
            break
        h = heights(mid)
        if w @ h > goal:
            left, h_left = mid, h
        else:
            right, h_right = mid, h
    # Close the numerical mass residual inside the box, between the
    # bracketing heights; never globally rescale a clipped profile.
    cap = w @ (h_left - h_right)
    blend = np.clip((goal - w @ h_right)/cap, 0., 1.) if cap > 0. else 0.
    out[active] = np.clip(h_right + blend*(h_left - h_right), lo, hi)[g]
    return out


def _ep_scores(a, y, d, r):
    den = a @ r.T
    s = y @ np.log(r).T - d[:, None]*np.log(np.maximum(den, 1e-300))
    return s, den


def _ep_train_pass(data, rows, p, r, h, stats):
    route = h @ r
    lp = _ep_prior(h)
    u, v = np.zeros_like(route), np.zeros_like(route)
    members = np.zeros(len(r), dtype=int)
    endpoint = []
    objective, depth = 0., 0.
    for rr in blocks(rows, max(data.B, len(h)), TILE//2):
        a = data.tile_mass(rr, p).astype(np.float64)
        y, d = data.y[rr], data.depth[rr]
        s, den = _ep_scores(a, y, d, route)
        if np.any(den <= 0.):
            return None
        s += lp
        z = logsumexp(s, axis=1)
        q = np.exp(s - z[:, None])
        objective += z.sum()
        depth += d.sum()
        groups = np.column_stack((q[:, 0], q[:, 1:].reshape(len(rr), len(r)-1, len(_EP_F)).sum(axis=2)))
        members += (groups >= .75).sum(axis=0)
        if stats:
            u += q.T @ y
            v += (q*(d[:, None]/den)).T @ a
        else:
            endpoint.append(rr[q[:, 0] >= .75])
    return objective/max(1., depth), members, (h.T @ (u/route))*r, h.T @ v, endpoint


def _ep_train(data, rows, p, masses, u, v, good):
    parts = [_ep_partition(x, e, good, data.join) for x, e in zip(u, v)]
    r = np.stack([_ep_coef_update(x, e, masses, ids) for x, e, ids in zip(u, v, parts)])
    h = _ep_coeff(len(r)-1)
    old, before, obj = None, None, -np.inf
    for step in range(9):
        result = _ep_train_pass(data, rows, p, r, h, True)
        if result is None:
            return None
        now, _, x, e, _ = result
        if not np.isfinite(now) or now + 2e-8 < obj:
            return None
        if step and now - obj <= 2e-7 and np.max(np.abs(r-old)) < .01:
            break
        if before is not None and np.max(np.abs(r-before)) < .001 and np.max(np.abs(r-old)) > .01:
            return None
        if step == 8:
            break
        before, old, obj = old, r, now
        r = np.stack([_ep_coef_update(xx, ee, masses, ids) for xx, ee, ids in zip(x, e, parts)])
    result = _ep_train_pass(data, rows, p, r, h, False)
    if result is None or np.min(result[1]) < 3:
        return None
    return r, np.concatenate(result[4])


def _ep_initial(data, rows, p):
    # Two 1-D RNA starts selected from depth-normalized contiguous coarse windows.
    boundary = np.flatnonzero(~data.join) + 1
    step = max(3, (data.B+95)//96)
    cuts = np.union1d(np.arange(0, data.B, step), boundary)

    def features(rr):
        e = exposure(data.tile_mass(rr, p), data.depth[rr])
        yy = np.add.reduceat(data.y[rr], cuts, axis=1)
        ee = np.add.reduceat(e, cuts, axis=1)
        return np.clip(np.log((yy+8.)/(ee+8.)), -2., 2.)

    s = np.zeros(len(cuts))
    ss = np.zeros(len(cuts))
    for rr in blocks(rows, data.B):
        z = features(rr)
        s += z.sum(axis=0)
        ss += (z*z).sum(axis=0)
    rank = np.argsort(-(ss - s*s/len(rows)), kind='stable')
    first = rank[0]
    different = rank[data.run[cuts[rank]] != data.run[cuts[first]]]
    axes = [first] + ([different[0]] if len(different) else list(rank[1:2]))
    scores = np.empty((len(rows), len(axes)))
    pos = 0
    for rr in blocks(rows, data.B):
        scores[pos:pos+len(rr)] = features(rr)[:, axes]
        pos += len(rr)
    for score in scores.T:
        center = np.quantile(score, [.08, .50, .92])
        for _ in range(10):
            group = np.argmin(np.abs(score[:, None]-center), axis=1)
            if np.min(np.bincount(group, minlength=3)) < 3:
                break
            update = np.array([score[group == j].mean() for j in range(3)])
            if np.max(np.abs(update-center)) < 1e-5:
                break
            center = update
        if np.min(np.bincount(group, minlength=3)) < 3:
            continue
        y, e = np.zeros((3, data.B)), np.zeros((3, data.B))
        support = np.zeros(data.B, dtype=int)
        pos = 0
        for rr in blocks(rows, data.B):
            a = data.tile_mass(rr, p)
            w = (group[pos:pos+len(rr), None] == np.arange(3)).astype(float)
            y += w.T @ data.y[rr]
            e += w.T @ exposure(a, data.depth[rr])
            support += data.c[rr].sum(axis=0)
            pos += len(rr)
        yield y, e, (support >= 3) & (e.sum(axis=0) > 0.)


def _ep_direction(r, good, join, m):
    contrast = np.log2(r[1]/r[2])
    intervals = []
    for sign in (1., -1.):
        for l, hi in _ep_runs(join, good & (sign*contrast >= .16)):
            if hi-l >= 2:
                intervals.append((float(m[l:hi] @ np.abs(contrast[l:hi])), -l, hi, sign))
    if not intervals:
        return None
    _, nl, hi, sign = max(intervals)
    return -nl, hi, sign


def _ep_check(data, rows, prior, p, r, direction, seed):
    # All alternatives in a partition see the identical deterministic count split.
    rng = np.random.default_rng(seed)
    h = _ep_coeff(len(r)-1)
    route, lp = h @ r, _ep_prior(h)
    l, hi, sign = direction
    moments = np.zeros((3, 3))
    gain, depth = 0., 0.
    for rr in blocks(rows, max(data.B, len(h)), TILE//2):
        y = data.y[rr]
        if np.max(y, initial=0.) >= 2.**62:
            return False, 0.
        n = y.astype(np.int64)
        left = rng.binomial(n, .5) + (y-n)*(rng.random(y.shape) < .5)
        right = y-left
        dl, dr = left.sum(axis=1), right.sum(axis=1)
        a = data.tile_mass(rr, p).astype(np.float64)
        an = data.tile_mass(rr, prior).astype(np.float64)
        sn, d0 = _ep_scores(an, right, dr, np.ones((1, data.B)))
        sl, da = _ep_scores(a, left, dl, route)
        sr, _ = _ep_scores(a, right, dr, route)
        common = (dl > 0.) & (dr > 0.) & (d0[:, 0] > 0.) & (da > 0.).all(axis=1)
        common &= ~np.any((y > 0.) & ((a <= 0.) | (an <= 0.)), axis=1)
        sl = sl[common]+lp
        logq = sl-logsumexp(sl, axis=1, keepdims=True)
        q = np.exp(logq)
        yy = right[common]
        aa, dd = a[common], dr[common]
        log_ratio = np.log(np.maximum(aa, 1e-300))-np.log(np.maximum(an[common], 1e-300))
        gain += np.sum(logsumexp(sr[common]+logq, axis=1)-sn[common, 0] + (yy*log_ratio).sum(axis=1))
        depth += dd.sum()
        mom0 = q[:, 0] >= .75
        moments[0, 0] += mom0.sum()
        expected = dd * aa[:, l:hi].sum(axis=1)/aa.sum(axis=1)
        ev = np.clip(np.log2((yy[:, l:hi].sum(axis=1)+2.)/(expected+2.)), -2., 2.)
        for j in (0, 1):
            col = 1+j*len(_EP_F)
            high = (q[:, col:col+len(_EP_F)].sum(axis=1) >= .75) & (q[:, col+1:col+len(_EP_F)].sum(axis=1) >= .60)
            v = ev[high & (expected >= 2.)]
            moments[j+1] += (len(v), v.sum(), v @ v)
    delta = float(gain/max(1., depth))
    if not np.isfinite(delta):
        return False, 0.
    if np.min(moments[:, 0]) < 3 or depth <= 0.:
        return False, delta
    n, sums, ss = moments[1:].T
    mu = sums/n
    se = np.sqrt(np.sum(np.maximum(0., ss - n*mu**2)/(n*(n-1.))))
    return bool(sign*(mu[0]-mu[1]) > max(.05, se)), delta


def _ep_explain(r, good, join, m):
    # Broad departures cost bin mass; fragmentation costs separate signed events.
    cost = 0.
    for profile in r[1:]:
        lg = np.log2(profile)
        for sign in (1., -1.):
            active = good & (sign*lg >= .15)
            cost += float(m[active].sum()) + .01*len(_ep_runs(join, active))
    return cost


def _endpoint_or_parent(data, rows, base, full_scope):
    if not data.hidden:
        return base
    attr = '_endpoint_final' if full_scope else '_endpoint_discovery'
    setattr(data, attr, (1, 0, 0, 0, None))
    salt = np.uint64(0xE7037ED1A0B428DB)
    bucket = mix64(rows.astype(np.uint64) ^ salt) % 10
    train, select, audit = rows[bucket < 6], rows[(bucket >= 6) & (bucket < 8)], rows[bucket >= 8]
    if min(len(train), len(select), len(audit)) < 9 or data.B < 2:
        return base
    setattr(data, attr, (1, 1, 0, 0, None))
    prior = data.mass(train, np.full(data.G, 1./data.G))
    m = _ep_binmass(data, prior)
    choices = []
    for u, v, good in _ep_initial(data, train, prior):
        for i in range(3):
            order = np.r_[i, np.flatnonzero(np.arange(3) != i)]
            fit = _ep_train(data, train, prior, m, u[order], v[order], good)
            if fit is None:
                continue
            profiles, endpoint = fit
            p = data.mass(endpoint, prior)
            mass = _ep_binmass(data, p)
            r = profiles/profiles[:1]
            r /= (r @ mass)[:, None]
            event = _ep_direction(r, good, data.join, mass)
            if event is None:
                continue
            recurs, delta = _ep_check(data, select, prior, p, r, event, 0x3382)
            if recurs and delta >= _EP_SELECTION:
                choices.append((_ep_explain(r, good, data.join, mass), delta, endpoint, p, r, event))
    if not choices:
        return base
    choices.sort(key=lambda t: (-t[1], t[0]))
    best_gain = choices[0][1]
    plausible = [t for t in choices if t[1] >= best_gain-max(.0005, .15*best_gain)]
    plausible.sort(key=lambda t: (t[0], -t[1]))
    cost, _, endpoint, p, r, event = plausible[0]
    for rival_cost, _, other, _, _, _ in plausible[1:]:
        intersection = np.intersect1d(endpoint, other, assume_unique=True).size
        same_endpoint = intersection >= .60*(len(endpoint)+len(other)-intersection)
        if not same_endpoint and rival_cost-cost <= .035:
            return base
    # Freeze selection AND the gene-level reference before reading any audit counts.
    recurs, delta = _ep_check(data, audit, prior, p, r, event, 0xB877)
    if not recurs or delta < _EP_AUDIT:
        setattr(data, attr, (1, 1, 0, 0, delta))
        return base
    used = np.zeros(data.S, dtype=bool)
    used[endpoint] = True
    changed = bool(np.any(used != base.used) or np.any(p != base.p))
    setattr(data, attr, (1, 1, 1, int(changed), delta))
    return Calibration(p, used, base.alternatives)


def _ep_diagnostics(data):
    for attr, mid in (('_endpoint_discovery', 11), ('_endpoint_final', 12)):
        eligible, attempted, accepted, changed, gain = getattr(data, attr, (0, 0, 0, 0, None))
        diag('branch_coverage', mid, eligible=eligible, selected=attempted)
        detail = {} if gain is None else dict(statistic_median=gain, threshold=_EP_AUDIT)
        diag('intervention', mid, eligible=eligible, selected=accepted, changed=changed, **detail)


def calibrate(data, rows, full_scope=False):
    cal = _calibrate_scope(data, rows, full_scope=full_scope)
    if not full_scope:
        data._discovery_reference_p = cal.p
    return cal


def _calibrate_scope(data, rows, *, full_scope=False):
    used = np.zeros(data.S, dtype=bool)
    all_p = data.mass(rows, np.full(data.G, 1. / data.G))
    # Discovery sees only fitting-row flags. The final fit must honor any
    # supplied flag in the archive, even if its row has no observed depth.
    supplied_mode = (not data.hidden) if full_scope else bool(np.any(data.supplied[rows]))
    if supplied_mode:
        pool = rows[data.supplied[rows]]
        z = quiet(data, pool, all_p if not len(pool) else data.mass(pool, all_p), 1)
        defined = np.isfinite(z)
        if defined.sum() >= 5:
            med = np.median(z[defined])
            mad = np.median(np.abs(z[defined] - med))
            pool = pool[~defined | (z <= med + max(.15, 3. * 1.4826 * mad))]
        used[pool] = True
        return Calibration(data.mass(pool, all_p) if len(pool) else all_p, used, ())
    pool = rows[data.depth[rows] >= 200.]
    z = quiet(data, pool, all_p, 10)
    good = np.isfinite(z)
    pool, z = pool[good], z[good]
    ranked = pool[np.lexsort((pool, z))]
    anchors = []
    # Use a separately salted parity, not the parity of the fold residue.
    parity = mix64(ranked.astype(np.uint64) ^ np.uint64(0xA0761D6478BD642F)) & 1
    for parity_id in (0, 1):
        side = ranked[parity == parity_id]
        anchors.append(np.sort(side[:min(128, (len(side)+4)//5)]))
    if min(map(len, anchors)) < 3:
        return _endpoint_or_parent(data, rows, Calibration(all_p, used, (all_p,)), full_scope)
    pa, pb = [data.mass(v, all_p) for v in anchors]
    za, zb = quiet(data, pool, pa, 10), quiet(data, pool, pb, 10)
    take = (za <= .16) & (zb <= .16)
    if take.sum() >= 6 and ((za >= .28) & (zb >= .28)).sum() >= 6:
        used[pool[take]] = True
    if not used.any():
        return _endpoint_or_parent(data, rows, Calibration(all_p, used, (pa, pb, all_p)), full_scope)
    return Calibration(data.mass(np.flatnonzero(used), all_p), used, (pa, pb, all_p))


@dataclass
class Profile:
    r: np.ndarray
    u: np.ndarray
    v: np.ndarray
    seg: tuple
    cuts: int


def prefix(x):
    p = np.empty(x.shape[:-1] + (x.shape[-1]+1,), dtype=np.float64)
    p[..., 0] = 0.
    np.cumsum(x, axis=-1, dtype=np.float64, out=p[..., 1:])
    return p


def segmented(u, v, member, join):
    support = (v >= 1.) & (member >= 3.)
    left = np.flatnonzero(support & ~np.r_[False, support[:-1] & join])
    right = np.flatnonzero(support & ~np.r_[support[1:] & join, False]) + 1
    pu, pv = prefix(u), prefix(v)

    def interval(a, b):
        uu, vv = pu[b] - pu[a] + 2.*(b-a), pv[b] - pv[a] + 2.*(b-a)
        r = np.clip(uu / vv, .25, 4.)
        return r, uu * np.log(r) - vv * (r - 1.)

    active = set(zip(left.tolist(), right.tolist()))
    queue = []

    def enqueue(a, b):
        if b - a >= 4:
            cand = np.arange(a+2, b-1)
            gain = interval(a, cand)[1] + interval(cand, b)[1] - interval(a, b)[1]
            i = int(np.argmax(gain))
            if gain[i] > 6.:
                heapq.heappush(queue, (-float(gain[i]), int(cand[i]), a, b))

    for a, b in sorted(active):
        enqueue(a, b)
    ncuts = 0
    while queue and ncuts < 8:
        _, c, a, b = heapq.heappop(queue)
        active.remove((a, b))
        active.update(((a, c), (c, b)))
        enqueue(a, c)
        enqueue(c, b)
        ncuts += 1
    seg = tuple(sorted(active))
    r = np.ones(len(u))
    for a, b in seg:
        r[a:b] = interval(a, b)[0]
    return Profile(r, u, v, seg, ncuts)


class Kernel:
    def __init__(self, profiles, f, bins):
        self.p, self.f = profiles, f
        self.k, self.nf = len(profiles), len(f)
        self.r = np.stack([p.r for p in profiles]) if profiles else np.empty((0, bins))
        self.support = np.zeros(self.r.shape, dtype=bool)
        self.lo, self.hi, self.owner, seg_r = [], [], [], []
        for k, p in enumerate(profiles):
            for a, b in p.seg:
                self.support[k, a:b] = True
                self.lo.append(a)
                self.hi.append(b)
                self.owner.append(k)
                seg_r.append(p.r[a])
        self.lo = np.asarray(self.lo, dtype=np.intp)
        self.hi = np.asarray(self.hi, dtype=np.intp)
        self.owner = np.asarray(self.owner, dtype=np.intp)
        self.slices = np.r_[0, np.cumsum([len(p.seg) for p in profiles], dtype=np.intp)]
        sr = np.asarray(seg_r)[:, None]
        self.seg_delta = (sr-1.) * f
        self.seg_ln = np.log1p(self.seg_delta)
        self.h_delta = (self.r[:, None, :] - 1.) * f[None, :, None]
        self.alloc = f[None, :, None] * self.r[:, None, :] / (1. + self.h_delta)
        self.logprior = (np.r_[np.log(.25), np.full(self.k*self.nf, np.log(.75/(self.k*self.nf)))]
                         if self.k else np.zeros(1))
        self.penalty = sum(2. * np.sum(np.log(p.r) - (p.r-1.)) - 6.*p.cuts for p in profiles)

    def post(self, y, e, c, d, refs, support=None):
        n = len(d)
        if not self.k:
            return np.ones((n, 1)), np.empty((n, 0)), np.zeros(n), np.ones(n)
        # Caller sends positive-depth rows only, using depths of the supplied count half.
        tau = 1. / (1. + d / (25. * c.sum(axis=1)))
        l = np.zeros((n, self.k, self.nf))
        if len(self.lo):
            py, pe = prefix(y), prefix(e)
            for k in range(self.k):
                for i in range(self.slices[k], self.slices[k+1], max(1, TILE // max(1, n))):
                    j = min(self.slices[k+1], i + max(1, TILE // max(1, n)))
                    sl = slice(i, j)
                    dy = py[:, self.hi[sl]] - py[:, self.lo[sl]]
                    de = pe[:, self.hi[sl]] - pe[:, self.lo[sl]]
                    l[:, k, :] += dy @ self.seg_ln[sl] - de @ self.seg_delta[sl]
        l *= tau[:, None, None]
        raw = logsumexp(l, axis=2) - np.log(self.nf)
        ll = np.c_[np.zeros(n), l.reshape(n, self.k * self.nf)]
        if support is None:
            prior = self.logprior
        else:
            prior = self.logprior + np.c_[support[:, 0], np.repeat(support[:, 1:], self.nf, axis=1)]
            prior -= logsumexp(prior, axis=1, keepdims=True)
        h = ll + prior
        obj = logsumexp(h, axis=1)
        q = np.exp(h - obj[:, None])
        q[refs] = 0.
        q[refs, 0] = 1.
        obj[refs] = 0.
        return q, raw, obj, tau

    def group(self, q):
        return np.c_[q[:, 0], q[:, 1:].reshape(len(q), self.k, self.nf).sum(axis=2)]

    def decisions(self, q):
        p = self.group(q)
        win = np.argmax(p, axis=1)
        chosen = p[np.arange(len(q)), win]
        purity = np.zeros(len(q))
        take = np.flatnonzero(win > 0)
        if len(take):
            qf = q[:, 1:].reshape(len(q), self.k, self.nf)
            purity[take] = (qf[take, win[take]-1] @ self.f) / chosen[take]
        return win, chosen, purity

    def predict(self, q, bins):
        if not self.k:
            return np.ones((len(q), bins))
        return np.clip(1. + q[:, 1:] @ self.h_delta.reshape(self.k*self.nf, bins), .25, 4.)


class Pool:
    def __init__(self, old_r, f):
        self.f = f
        self.k, self.b = old_r.shape
        h = 1. + (old_r[:, None, :] - 1.) * f[None, :, None]
        self.alloc = old_r[:, None, :] * f[None, :, None] / h
        self.u = np.zeros((self.k, self.b))
        self.v = np.zeros_like(self.u)
        self.n = np.zeros_like(self.u)

    def add(self, y, e, c, tau, qf):
        n = len(y)
        if not self.k or not n:
            return
        w = qf * tau[:, None, None]
        counts = (w.reshape(n, -1).T @ y).reshape(self.alloc.shape)
        self.u += np.sum(counts * self.alloc, axis=1)
        self.v += (w @ self.f).T @ e
        self.n += qf.sum(axis=2).T @ c

    def profiles(self, join):
        return tuple(segmented(u, v, n, join) for u, v, n in zip(self.u, self.v, self.n))


class Train:
    def __init__(self, data, a, cal, rows, f):
        self.data, self.rows, self.f = data, rows, f
        self.provisional_entered = 0
        self.provisional_completed = 0
        self.provisional_changed = 0
        self.y = data.y[rows]
        self.c = data.c[rows]
        self.d = data.depth[rows]
        self.e = exposure(a[rows], self.d)
        self.refs = cal.used[rows]
        z, ew = windows(self.y, self.e, self.c, data.join)
        self.z = np.where(self.c & (ew >= 8.), z, np.nan)
        self.ward_z = np.where(self.c, z, 0.)
        self.tau = 1. / (1. + self.d / (25. * self.c.sum(axis=1)))

    def seed(self, old, qf):
        pool = Pool(old, self.f)
        pool.add(self.y, self.e, self.c, self.tau, qf)
        return pool.profiles(self.data.join)

    def hard_seed(self, rows, old):
        qf = np.zeros((len(self.rows), 1, len(self.f)))
        qf[rows, 0, int(np.argmin(np.abs(self.f-.75)))] = 1.
        return self.seed(old[None, :], qf)[0]

    def fit(self, first, steps, provisional=False):
        profile = first
        seen = set()
        best = None
        prev = None
        if provisional:
            self.provisional_entered += 1
        for t in range(steps):
            if t > 0:
                qf = q[:, 1:].reshape(len(q), kernel.k, kernel.nf)
                profile = self.seed(kernel.r, qf)
                del qf
            kernel = Kernel(profile, self.f, self.data.B)
            q, _, obj, _ = kernel.post(self.y, self.e, self.c, self.d, self.refs)
            if provisional and t == 0:
                # Assign globally from the seed but do not evaluate it as a fit.
                continue
            if provisional and t == 1:
                # A completed cycle does not imply support or selection.
                self.provisional_completed += 1
                self.provisional_changed += int(any(
                    initial.seg != updated.seg or not np.array_equal(initial.r, updated.r)
                    for initial, updated in zip(first, profile)))
            p = kernel.group(q)
            if np.any(p[:, 1:].sum(axis=0) < 6.):
                return None
            value = float(obj.sum() + kernel.penalty)
            if best is None or value > best.value:
                best = Fit(profile, q, p, value)
            sig = tuple(v.seg for v in profile)
            log_r = np.log2(kernel.r)
            state = (sig, np.rint(log_r * 100.).astype(np.int16).tobytes())
            if state in seen or (prev is not None and prev[0] == sig and np.max(np.abs(prev[1] - log_r)) < .01):
                break
            seen.add(state)
            prev = (sig, log_r)
        return best


@dataclass
class Fit:
    profiles: tuple
    q: np.ndarray
    p: np.ndarray
    value: float


@dataclass
class Event:
    a: int
    b: int
    effect: float
    standard: float


def event_standard(effect, u, v=None):
    variance = 1. / (1. + u)
    if v is not None:
        variance += 1. / (1. + v)
    return abs(effect) / np.sqrt(.05**2 + variance / LN2**2)


def events(profiles, left, right):
    l = profiles[left]
    r = None if right is None else profiles[right]
    intervals = []
    if r is None:
        intervals = l.seg
    else:
        i = j = 0
        while i < len(l.seg) and j < len(r.seg):
            x, y = l.seg[i], r.seg[j]
            intervals.append((max(x[0], y[0]), min(x[1], y[1])))
            i += x[1] <= y[1]
            j += y[1] <= x[1]
    out = []
    for a, b in intervals:
        if b-a < 2:
            continue
        effect = np.log2(l.r[a] / (1. if r is None else r.r[a]))
        sd = event_standard(effect, l.u[a:b].sum(), None if r is None else r.u[a:b].sum())
        out.append(Event(a, b, float(effect), float(sd)))
    return tuple(sorted(out, key=lambda ev: (-ev.standard, ev.a))[:2])


@dataclass
class Trial:
    passed: bool
    gain: float
    reason: str
    evidence: tuple


class Validation:
    def __init__(self, data, a, cal, rows, f):
        self.data, self.a, self.cal, self.f = data, a, cal, f
        # A supplied flag is excluded in both tests; no held-out hidden normals are inferred.
        self.rows = rows[~data.supplied[rows] & ~cal.used[rows]]
        self.ya = data.scratch.array((len(self.rows), data.B), np.float64)
        idx = np.arange(data.B, dtype=np.uint64)
        offset = 0
        for rr in blocks(self.rows, data.B):
            y = data.y[rr]
            counter = rr.astype(np.uint64)[:, None] * np.uint64(data.B) + idx
            bits = mix64(counter ^ np.uint64(0xE7037ED1A0B428DB)) >> np.uint64(12)
            u = (bits.astype(np.float64) + .5) * 2.**-52
            small = y == 1.
            large = y > 1.
            half = np.zeros_like(y)
            half[small] = u[small] > .5
            half[large] = binom.ppf(u[large], y[large], .5)
            self.ya[offset:offset+len(rr)] = half
            offset += len(rr)

    def close(self):
        self.data.scratch.discard(self.ya)

    def compare(self, old, new, move, groups):
        data = self.data
        merge = move == 'merge'
        reference = old if merge else new
        left, right = groups
        ev = events(reference, left, right)
        if not merge and not ev:
            return Trial(False, 0., 'no_training_interval', ())
        union = np.zeros(data.B, bool)
        for item in ev:
            union[item.a:item.b] = True
        alts = self.cal.alternatives if right is not None else ()
        ne = len(ev)
        sums_y = np.zeros((ne, 2))
        sums_e = np.zeros((ne, 2))
        alternative_e = np.zeros((ne, 2, len(alts)))
        side_n = np.zeros((ne, 2), dtype=np.int64)
        paired_n = 0
        gain = local_gain = 0.
        k0, k1 = Kernel(old, self.f, data.B), Kernel(new, self.f, data.B)
        offset = 0
        for rr0 in blocks(self.rows, data.B, TILE // 2):
            ya0 = self.ya[offset:offset+len(rr0)]
            offset += len(rr0)
            d0 = ya0.sum(axis=1)
            c0 = data.c[rr0]
            positive = d0 > 0
            use = positive & (True if merge else np.any(c0[:, union], axis=1))
            if not use.any():
                continue
            rows, ya, c, d = rr0[use], ya0[use], c0[use], d0[use]
            e = exposure(self.a[rows], d)
            ys = data.y[rows] - ya
            ref = np.zeros(len(rows), bool)
            q0 = k0.post(ya, e, c, d, ref)[0]
            q1 = k1.post(ya, e, c, d, ref)[0]
            h0, h1 = k0.predict(q0, data.B), k1.predict(q1, data.B)
            delta = ys * np.log(h1 / h0) - e * (h1 - h0)
            paired_n += len(rows)
            gain += delta.sum()
            if not merge:
                local_gain += delta[:, union].sum()
            kernel, q = (k0, q0) if merge else (k1, q1)
            win, prob, purity = kernel.decisions(q)
            confident = (prob >= .70) & (purity >= .50)
            # Same assignment-side rows across alternate p; score counts never determine a membership.
            for side, g in enumerate((left, right)):
                if g is None or not ev:
                    continue
                eligible = np.flatnonzero(confident & (win == g+1))
                if not len(eligible):
                    continue
                fixed = []
                for j, item in enumerate(ev):
                    a, b = item.a, item.b
                    er = e[eligible, a:b].sum(axis=1)
                    incl = er > 0.
                    idx = eligible[incl]
                    fixed.append(idx)
                    side_n[j, side] += len(idx)
                    sums_e[j, side] += er[incl].sum()
                    sums_y[j, side] += ys[idx, a:b].sum()
                for h, p in enumerate(alts):
                    alt = exposure(data.tile_mass(rows[eligible], p), d[eligible])
                    for j, item in enumerate(ev):
                        at = np.searchsorted(eligible, fixed[j])
                        alternative_e[j, side, h] += alt[at, item.a:item.b].sum()
        strong = weak = 0
        evidence = []
        for j, item in enumerate(ev):
            nleft, nright = map(int, side_n[j])
            yleft, yright = sums_y[j]
            el, er = sums_e[j]
            value = np.log2((1. + yleft) / (1. + el))
            if right is not None:
                value -= np.log2((1. + yright) / (1. + er))
            sd = event_standard(value, yleft, None if right is None else yright)
            sign = np.sign(item.effect)
            admissible = nleft >= 6 and (right is None or nright >= 6) and sign * value > 0.
            if alts:
                il = np.log2((1.+yleft) / (1.+alternative_e[j, 0]))
                ir = np.log2((1.+yright) / (1.+alternative_e[j, 1]))
                admissible &= bool(np.all(sign * (il-ir) >= .10))
            train_exposure = (float(reference[left].v[item.a:item.b].sum()),
                              None if right is None else float(reference[right].v[item.a:item.b].sum()))
            evidence.append((item, nleft, nright, float(value), float(sd), train_exposure))
            if admissible:
                strong += abs(item.effect) >= .25 and item.standard >= 2.5 and abs(value) >= .15 and sd >= 1.5
                weak += abs(item.effect) >= .15 and item.standard >= 1.5 and abs(value) >= .10 and sd >= 1.2
        recurs = strong > 0 or weak >= 2
        mean_gain = float(gain / paired_n) if paired_n else 0.
        if not paired_n:
            reason = 'no_score_rows'
        elif recurs == merge:
            reason = 'retained_pair_recurs' if merge else 'no_recurrence'
        elif (merge and gain < 0.) or (not merge and (gain <= 0. or local_gain <= 0.)):
            reason = 'paired_prediction'
        else:
            return Trial(True, mean_gain, 'passed', tuple(evidence))
        return Trial(False, mean_gain, reason, tuple(evidence))


def variance_bins(train, idx, minimum, limit):
    z = train.z[idx]
    eligible = np.isfinite(z)
    n = eligible.sum(axis=0)
    x = np.where(eligible, z, 0.)
    den = np.maximum(n, 1)
    v = (x*x).sum(axis=0) / den - (x.sum(axis=0)/den)**2
    valid = np.flatnonzero(n >= minimum)
    ordered = valid[np.lexsort((valid, -v[valid]))]
    take = []
    for b in ordered:
        if all(train.data.run[b] != train.data.run[a] or abs(b-a) >= 4 for a in take):
            take.append(b)
            if len(take) == limit:
                break
    return take


def tails(train, idx, b, divisor):
    z = train.z[idx, b]
    good = np.isfinite(z)
    rr, zz = idx[good], z[good]
    ordered = rr[np.lexsort((train.rows[rr], zz))]
    n = max(1, len(ordered)//divisor)
    return ordered[:n], ordered[-n:]


def inherit(child, parent):
    r = child.r.copy()
    missing = np.ones(len(r), bool)
    for a, b in child.seg:
        missing[a:b] = False
    extra = []
    for a, b in parent.seg:
        support = np.r_[False, missing[a:b], False].astype(np.int8)
        edges = np.diff(support)
        for i, j in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
            extra.append((a+i, a+j))
            r[a+i:a+j] = parent.r[a+i:a+j]
    return Profile(r, child.u, child.v, tuple(sorted(child.seg + tuple(extra))), child.cuts)


@dataclass
class Move:
    kind: str
    groups: tuple
    fit: Fit
    result: Trial


def normal_search(train, select, control, track):
    b = train.data.B
    nonref = np.flatnonzero(~train.refs)
    best = None
    path = []
    steps = 1 if control == 'one-shot' else 4

    def consider(old, move, groups, attempt, current):
        track[move][0] += 1
        if attempt is None:
            return current
        track[move][1] += 1
        t = select.compare(old, attempt.profiles, move, groups)
        rank = (t.gain, -len(attempt.profiles))
        if t.passed and (current is None or rank > (current.result.gain, -len(current.fit.profiles))):
            return Move(move, groups, attempt, t)
        return current

    bins = variance_bins(train, nonref, 8, 1)
    starts = tails(train, nonref, bins[0], 4) if bins else (nonref,)
    for seed in starts:
        first = train.hard_seed(seed, np.ones(b))
        best = consider((), 'birth', (0, None), train.fit((first,), steps), best)
    if best is None:
        return path
    path.append(best)
    if control == 'one-clone':
        return path
    for _ in range(2):
        current = path[-1].fit
        old = current.profiles
        k = len(old)
        best = None
        mass = current.p[:, 1:].sum(axis=0)
        win = np.argmax(current.p, axis=1)
        if k < 6:
            for parent in np.argsort(-mass, kind='stable')[:3]:
                group = np.flatnonzero((win == parent+1) & (current.p[:, parent+1] >= .50))
                for loc in variance_bins(train, group, 6, 2):
                    low, high = tails(train, group, loc, 3)
                    c0 = train.hard_seed(low, old[parent].r)
                    c1 = train.hard_seed(high, old[parent].r)
                    if steps > 1:
                        c0, c1 = inherit(c0, old[parent]), inherit(c1, old[parent])
                    first = tuple(c0 if j == parent else p for j, p in enumerate(old)) + (c1,)
                    fitted = train.fit(first, steps, provisional=steps > 1)
                    best = consider(old, 'split', (int(parent), k), fitted, best)
        kernel = Kernel(old, train.f, b)
        pairs = []
        for i in range(k):
            for j in range(i+1, k):
                both = kernel.support[i] & kernel.support[j]
                if both.any():
                    diff = np.log2(old[i].r[both] / old[j].r[both])
                    pairs.append((float(np.mean(diff*diff)), i, j))
        for _, i, j in sorted(pairs)[:2]:
            ci, cj = kernel.support[[i, j]]
            shared = ci & cj
            old_r = np.where(ci, old[i].r, np.where(cj, old[j].r, 1.))
            vi, vj = old[i].v[shared], old[j].v[shared]
            old_r[shared] = (vi*old[i].r[shared] + vj*old[j].r[shared]) / (vi+vj)
            qf = current.q[:, 1:].reshape(len(win), k, len(train.f))
            merged = train.seed(old_r[None, :], qf[:, [i]] + qf[:, [j]])[0]
            first = tuple(merged if h == i else p for h, p in enumerate(old) if h != j)
            fitted = train.fit(first, steps)
            best = consider(old, 'merge', (i, j), fitted, best)
        if best is None:
            break
        path.append(best)
    return path


def ward_search(train, select, track):
    from scipy.cluster.hierarchy import linkage, cut_tree
    idx = np.flatnonzero(~train.refs)
    if not len(idx):
        return []
    cap = min(3, len(idx))
    if cap > 1:
        cuts = cut_tree(linkage(train.ward_z[idx], method='ward'), n_clusters=np.arange(1, cap+1))
    else:
        cuts = np.zeros((len(idx), 1), int)
    path, old = [], ()
    for k in range(1, cap+1):
        cut = cuts[:, k-1]
        seed = [idx[cut == j] for j in range(k)]
        if any(not len(x) for x in seed):
            break
        first = tuple(train.hard_seed(s, np.ones(train.data.B)) for s in seed)
        fitted = train.fit(first, 1)
        kind = 'birth' if k == 1 else 'split'
        track[kind][0] += 1
        if fitted is None:
            break
        track[kind][1] += 1
        if k == 1:
            groups = (0, None)
        else:
            before = cuts[:, k-2]
            parent = [int(before[np.flatnonzero(cut == j)[0]]) for j in range(k)]
            children = [j for j in range(k) if parent.count(parent[j]) > 1]
            if len(children) != 2:
                break
            groups = tuple(children)
        trial = select.compare(old, fitted.profiles, kind, groups)
        if not trial.passed:
            break
        path.append(Move(kind, groups, fitted, trial))
        old = fitted.profiles
    return path


def discover(data, a, control, f):
    track = {key: [0, 0, 0, 0] for key in ('birth', 'split', 'merge')}
    train_rows = data.positive[data.fold[data.positive] < 6]
    profiles = ()
    train = None
    if len(train_rows) and data.B >= 2:
        cal = calibrate(data, train_rows)
        pool = train_rows[~cal.used[train_rows]]
        cap = min(768, max(1, 400000//data.B))
        rows = np.sort(pool[np.argsort(data.hash[pool], kind='stable')[:cap]])
        choose = data.positive[(data.fold[data.positive] >= 6) & (data.fold[data.positive] < 8)]
        audit = data.positive[data.fold[data.positive] >= 8]
        if len(rows) >= 6 and len(choose) and len(audit):
            data.fill_a(a, cal.p)
            train = Train(data, a, cal, rows, f)
            select = Validation(data, a, cal, choose, f)
            path = ward_search(train, select, track) if control == 'ward' else normal_search(train, select, control, track)
            select.close()
            for move in path:
                track[move.kind][2] += 1
            if path:
                locked = Validation(data, a, cal, audit, f)
                for move in path:
                    trial = locked.compare(profiles, move.fit.profiles, move.kind, move.groups)
                    if not trial.passed:
                        break
                    profiles = move.fit.profiles
                    track[move.kind][3] += 1
                locked.close()
    for mid, kind in enumerate(('birth', 'split', 'merge'), 2):
        tries, valid, selected, adopted = track[kind]
        diag('intervention', mid, eligible=tries, selected=selected, changed=adopted)
        diag('branch_coverage', mid, eligible=tries, selected=valid)
    entered = completed = changed = 0
    if train is not None:
        entered = train.provisional_entered
        completed = train.provisional_completed
        changed = train.provisional_changed
    diag('intervention', 10, eligible=entered, selected=completed, changed=changed)
    return profiles


def descriptor(rgb, x, y, radius):
    height, width = rgb.shape[:2]
    lx, ly, hx, hy = x-radius, y-radius, x+radius+1, y+radius+1
    a, b, c, d = max(0, lx), max(0, ly), min(width, hx), min(height, hy)
    if (c-a)*(d-b) * 2 < (2*radius+1)**2:
        return None
    pixels = rgb[b + ((b-ly) % 2):d:2, a + ((a-lx) % 2):c:2]
    od = -np.log((pixels.astype(np.float64) + 1.) / 256.)
    tissue = od.sum(axis=2) >= .30
    vals = od[tissue]
    if len(vals) < 16:
        return None
    med = np.median(vals, axis=0)
    mad = np.median(np.abs(vals - med), axis=0)
    h = np.maximum(0., od @ np.array([.65, .70, .29]))
    out = [med, mad]
    for axis in (1, 0):
        pairs = tissue[:, :-1] & tissue[:, 1:] if axis == 1 else tissue[:-1] & tissue[1:]
        ds = np.abs(np.diff(h, axis=axis))[pairs]
        if len(ds) < 4:
            return None
        out.append(np.quantile(ds, [.5, .9]))
    return np.concatenate(out)


def round_down_tie(x):
    i = int(np.floor(x))
    return i + int(x-i > .5)


class Graph:
    def __init__(self, archive, data, control, build):
        self.scratch = data.scratch
        self.s = data.S
        _, self.section = np.unique(archive['section_ids'], return_inverse=True)
        self.coords = None
        self.features = None
        self.usable = np.zeros(self.s, dtype=bool)
        mask = archive['image_mask']
        self.masked = int(np.count_nonzero(mask))
        self.edge_union = self.replaced = self.total_edges = 0
        self.patch_count = 0
        if control != 'geometry' and mask.any():
            self.make_features(archive, data, control, mask)
        if not build:
            return
        self.coords = archive['coordinates'].astype(np.float64, copy=False)
        sv = archive['spatial_valid_mask'] if 'spatial_valid_mask' in archive else np.ones(data.S, bool)
        self.eligible = np.flatnonzero(sv & (data.depth > 0) & np.all(np.isfinite(self.coords), axis=1))
        rr = self.eligible
        x, y = self.coords[rr].T
        sec = self.section[rr]
        self.orders = (rr[np.lexsort((rr, y, x, sec))], rr[np.lexsort((rr, x, y, sec))])
        self.pos = np.full((2, self.s), -1, dtype=np.intp)
        for j, order in enumerate(self.orders):
            self.pos[j, order] = np.arange(len(order))

    def make_features(self, archive, data, control, mask):
        xy = archive['image_coordinates']
        rgb = archive['image_rgb']
        height, width = rgb.shape[:2]
        ok = (mask & np.all(np.isfinite(xy), axis=1) & (xy[:, 0] >= 0.) & (xy[:, 0] < width)
              & (xy[:, 1] >= 0.) & (xy[:, 1] < height))
        self.features = self.scratch.array((self.s, 20), np.float32)
        for i in np.flatnonzero(ok):
            x, y = map(round_down_tie, xy[i])
            if x >= width or y >= height:
                continue
            a = descriptor(rgb, x, y, 12)
            if a is None:
                continue
            b = descriptor(rgb, x, y, 30)
            if b is not None:
                self.usable[i] = True
                self.features[i] = np.r_[a, b]
        self.patch_count = int(self.usable.sum())
        idx = np.flatnonzero(self.usable)
        ordered = idx[np.argsort(self.section[idx], kind='stable')]
        by_section = np.split(ordered, np.flatnonzero(np.diff(self.section[ordered])) + 1)
        for group in by_section:
            if len(group) < 3:
                self.usable[group] = False
                continue
            # Column-wise median/MAD keeps section temporary storage linear in rows, not features.
            for col in range(20):
                val = self.features[group, col]
                med = np.median(val)
                scale = max(.05, 1.4826 * np.median(np.abs(val-med)))
                self.features[group, col] = np.clip((val-med)/scale, -3., 3.)
            if control == 'shuffled':
                order = mix64(group.astype(np.uint64) ^ np.uint64(0x589965CC75374CC3))
                perm = group[np.argsort(order, kind='stable')]
                for col in range(20):
                    self.features[group, col] = self.features[perm, col]
        self.stain = control == 'stain'

    def neighbors(self, i, audit):
        if self.pos[0, i] < 0:
            return None, None
        pools = []
        for k, order in enumerate(self.orders):
            j = self.pos[k, i]
            pools.extend((order[max(0, j-12):j], order[j+1:j+13]))
        pool = np.unique(np.concatenate(pools))
        pool = pool[self.section[pool] == self.section[i]]
        if not len(pool):
            return None, None
        displacement = self.coords[pool] - self.coords[i]
        d = np.hypot(displacement[:, 0], displacement[:, 1])
        if not np.all(np.isfinite(d)):
            displacement = self.coords[pool].astype(np.longdouble) - self.coords[i].astype(np.longdouble)
            d = np.hypot(displacement[:, 0], displacement[:, 1])
        scale = np.median(d[d > 0]) if np.any(d > 0) else 1.
        geo = np.lexsort((pool, d))[:6]
        final = geo.copy()
        if self.usable[i]:
            comparable = np.flatnonzero(self.usable[pool])
            slots = np.flatnonzero(self.usable[pool[geo]])
            if len(slots):
                diff = self.features[pool[comparable]] - self.features[i]
                if self.stain:
                    diff = diff[:, [0, 1, 2, 3, 4, 5, 10, 11, 12, 13, 14, 15]]
                rank = d[comparable] / (d[comparable] + scale) + .8 * np.sum(diff*diff, axis=1) / (36*diff.shape[1])
                final[slots] = comparable[np.lexsort((pool[comparable], rank))[:len(slots)]]
            if audit:
                common = len(np.intersect1d(geo, final, assume_unique=True))
                self.edge_union += 2*len(geo) - common
                self.replaced += 2*(len(geo) - common)
                self.total_edges += len(geo)
        w = 1. / (1. + d[final]/scale)
        return pool[final], np.asarray(w / w.sum(), dtype=np.float64)

    def messages(self, data, a, cal, kernel, audit=False):
        # Frozen RNA snapshot, then exactly one simultaneous update.
        rna = self.scratch.array((self.s, kernel.k+1), np.float32)
        for rr in blocks(data.positive, data.B, TILE // 2):
            d = data.depth[rr]
            q = kernel.post(data.y[rr], exposure(a[rr], d), data.c[rr], d, cal.used[rr])[0]
            rna[rr] = kernel.group(q)
        support = self.scratch.array(rna.shape, np.float32)
        for rr in blocks(data.row, kernel.k+1):
            support[rr] = 0.
        for i in self.eligible:
            nb, w = self.neighbors(i, audit)
            if nb is not None:
                support[i] = .8 * (w @ rna[nb])
        self.scratch.discard(rna)
        return support

    def close(self):
        self.scratch.discard(self.features)


def full_refit(data, a, cal, kernel, support, refit):
    if not kernel.k or not refit:
        return kernel, False
    pool = Pool(kernel.r, kernel.f)
    start_obj = kernel.penalty
    for rr in blocks(data.positive, data.B, TILE // 2):
        d, c, y = data.depth[rr], data.c[rr], data.y[rr]
        e = exposure(a[rr], d)
        q, _, obj, tau = kernel.post(y, e, c, d, cal.used[rr], None if support is None else support[rr])
        pool.add(y, e, c, tau, q[:, 1:].reshape(len(rr), kernel.k, kernel.nf))
        start_obj += obj.sum()
    updated = Kernel(pool.profiles(data.join), kernel.f, data.B)
    new_obj = updated.penalty
    for rr in blocks(data.positive, data.B, TILE // 2):
        d = data.depth[rr]
        obj = updated.post(data.y[rr], exposure(a[rr], d), data.c[rr], d, cal.used[rr],
                           None if support is None else support[rr])[2]
        new_obj += obj.sum()
    return (updated, True) if new_obj >= start_obj else (kernel, False)


def readout(data, a, cal, kernel, support, label, out=None, collect_u=False, graph_stats=False):
    counts = np.zeros(kernel.k, np.int64)
    first = np.full(kernel.k, data.S, dtype=np.int64)
    pool = Pool(kernel.r, kernel.f) if collect_u and kernel.k else None
    selected = changed = 0
    total_change = 0.
    for rr in blocks(data.positive, data.B, TILE // 2):
        d, c, y = data.depth[rr], data.c[rr], data.y[rr]
        e = exposure(a[rr], d)
        if kernel.k:
            q0, raw, _, tau = kernel.post(y, e, c, d, cal.used[rr])
            q = q0 if support is None else kernel.post(y, e, c, d, cal.used[rr], support[rr])[0]
            if pool is not None:
                pool.add(y, e, c, tau, q0[:, 1:].reshape(len(rr), kernel.k, kernel.nf))
            if graph_stats and support is not None:
                susceptible = np.any(support[rr] > 0., axis=1) & ~cal.used[rr]
                selected += int(susceptible.sum())
                delta = .5 * np.abs(kernel.group(q)-kernel.group(q0)).sum(axis=1)
                changed += int(np.count_nonzero(susceptible & (delta > 1.e-6)))
                total_change += delta[susceptible].sum()
            if out is None:
                win, prob, purity = kernel.decisions(q)
                taken = (win > 0) & (prob >= .70) & (purity >= .50) & ~cal.used[rr]
                taken &= raw[np.arange(len(rr)), np.maximum(0, win-1)] > 0.
                label[rr] = np.where(taken, win-1, -1)
                for j in range(kernel.k):
                    hit = np.flatnonzero(taken & (win == j+1))
                    counts[j] += len(hit)
                    if len(hit):
                        first[j] = min(first[j], rr[hit[0]])
            else:
                r = kernel.predict(q, data.B)
                qb = np.clip(kernel.group(q)[:, 1:] @ kernel.support, 0., 1.)
        elif out is not None:
            r, qb = 1., 0.
        if out is not None:
            z, ew = windows(y, e, c, data.join)
            lam = (1. - .45 * qb) * ew / (ew + 8.)
            out[rr] = np.where(c, (1. - lam) * np.log2(r) + lam * z, np.nan)
    return counts, first, pool, (selected, changed, total_change)


def doses():
    aw = np.array([.12, .55, .14, .075, .05, .03, .02, .015])
    dw = np.array([.08, .16, .52, .16, .08])
    c = np.maximum(1, 2 * np.arange(1, 9)[:, None] + np.arange(-2, 3))
    w1 = np.bincount(c.ravel(), weights=(aw[:, None] * dw).ravel())
    alive = np.flatnonzero(w1)
    return ((np.log2(np.arange(1, 9)/2.), aw), (np.log2(alive/4.), w1[alive]))


def historical(data, cal, kernel, label, order, accepted, pool, null_history):
    k = kernel.k
    result = np.full(k, np.nan, dtype=np.float32)
    used = np.flatnonzero(cal.used)
    ll = np.zeros((k, 2))
    weight = np.full(k, np.nan)
    if k and len(used) >= 3:
        normal = np.zeros(data.B, dtype=np.int64)
        for rr in blocks(used, data.B):
            normal += data.c[rr].sum(axis=0)
        spec = doses()
        ugrid = np.arange(-10, 11) / 10.
        for clone, profile in enumerate(kernel.p):
            rows = np.flatnonzero(label == clone)
            eligible = [(a, b) for a, b in profile.seg if b-a >= 2 and 2*np.count_nonzero(normal[a:b] >= 3) >= b-a]
            support = np.zeros(len(eligible), dtype=np.int64)
            for rr in blocks(rows, data.B):
                c = data.c[rr]
                for i, (a, b) in enumerate(eligible):
                    support[i] += np.count_nonzero(c[:, a:b].any(axis=1))
            retained = sorted((i for i in range(len(eligible)) if support[i] >= 6),
                              key=lambda i: (-support[i], eligible[i][0]))[:12]
            seg = [eligible[i] for i in retained]
            if len(seg) < 4 or len({data.chrom[a] for a, _ in seg}) < 2:
                continue
            z = np.array([np.log2(profile.r[a]) for a, _ in seg])
            counts = profile.u if accepted else pool.u[clone]
            sig = np.sqrt(.15**2 + 1. / (LN2**2 * (1. + np.array([counts[a:b].sum() for a, b in seg]))))
            if not accepted:
                sig = np.maximum(.30, sig)
            d = []
            for h, (mu, mass) in enumerate(spec):
                sq = ((z[None, :, None] - ugrid[:, None, None] - mu[None, None, :]) / sig[None, :, None])**2
                norm = logsumexp(np.log(mass)[None, None, :] - .5 * sq, axis=2)
                norm -= np.log(sig * np.sqrt(2.*np.pi))[None, :]
                density = np.logaddexp(np.log(.95) + norm, np.log(.05/6.))
                ll[clone, h] = logsumexp(density.sum(axis=1)) - np.log(len(ugrid))
                d.append(np.min(np.mean(np.min(sq, axis=2), axis=1)))
            weight[clone] = np.clip((abs(d[0]-d[1]) - .10) / .40, 0., 1.)
    finite = np.isfinite(weight)
    eligible = int(finite.sum())
    changed = 0
    magnitude = 0.
    if eligible:
        if null_history:
            ll[:] = 0.
        idx = np.arange(2**k)
        states = (idx[:, None] >> np.arange(k)) & 1
        prior = np.full(len(idx), 1. / (3*(len(idx)-2))) if k > 1 else np.full(2, .5)
        if k > 1:
            prior[[0, -1]] = 1./3.
        ll_states = np.log(prior) + ll[np.arange(k), states].sum(axis=1)
        probs = np.exp(ll_states - logsumexp(ll_states)) @ states
        lower = .5 + weight[finite] * (probs[finite] - .5)
        absolute = np.abs(lower - probs[finite])
        changed = int(np.count_nonzero(absolute > 1e-12))
        magnitude = float(absolute.mean())
        result[finite] = np.clip(lower, 0., 1.)
    diag('intervention', 8, eligible=eligible, selected=int(np.count_nonzero(finite & (weight < 1.))),
         changed=changed, mean_absolute_change=magnitude)
    return result[order]


def _endpoint_handoff(data, a, cal, chosen):
    k = len(chosen)
    if not k:
        diag('intervention', 13, eligible=0, selected=0, changed=0)
        return chosen
    # Extract only signed structure. No discovery amplitude becomes a production
    # amplitude, even if the downstream full-reference refit rejects its update.
    lg = np.stack([np.log2(p.r) for p in chosen])
    structure = np.where(np.abs(lg) >= .10, np.sign(lg), 0.)
    r = np.vstack((np.ones(data.B), np.exp2(.30*structure)))
    h = _ep_coeff(k)
    route, lp = h @ r, _ep_prior(h)
    u, v, n = (np.zeros((k, data.B)) for _ in range(3))
    sizes = np.zeros(k)
    keep_rows = data.positive[~cal.used[data.positive]]
    for rr in blocks(keep_rows, max(data.B, len(h)), TILE//2):
        aa, y, d = a[rr].astype(np.float64), data.y[rr], data.depth[rr]
        s, den = _ep_scores(aa, y, d, route)
        ok = (den > 0.).all(axis=1)
        s = s[ok] + lp
        q = np.exp(s-logsumexp(s, axis=1, keepdims=True))
        pure = q[:, len(_EP_F)::len(_EP_F)]
        sizes += pure.sum(axis=0)
        u += pure.T @ y[ok]
        v += pure.T @ exposure(aa[ok], d[ok])
        n += pure.T @ data.c[rr[ok]]
    profiles = []
    changed = 0
    for i, p in enumerate(chosen):
        if sizes[i] >= 3. and np.any((v[i] > 0.) & (n[i] >= 3.)):
            new = segmented(u[i], v[i], n[i], data.join)
            if np.any(np.abs(new.r-1.) > 1e-8):
                profiles.append(new)
                changed += int(new.seg != p.seg or np.any(new.r != p.r))
                continue
        changed += 1
    diag('intervention', 13, eligible=k, selected=len(profiles), changed=changed)
    return tuple(profiles)


def predict(archive, scratch, control='production'):
    data = Data(archive, scratch)
    out = scratch.array((data.S, data.B), np.float32)
    for rr in blocks(data.row, data.B):
        out[rr] = np.nan
    label = np.full(data.S, -1, dtype=np.int32)
    ref = np.zeros(data.S, bool)
    wgd = np.empty(0, np.float32)
    if data.G and data.B and len(data.positive):
        f = np.array([1.]) if control == 'fixed-f' else F_GRID
        a = scratch.array((data.S, data.B), np.float32)
        chosen = discover(data, a, control, f)
        cal = calibrate(data, data.positive, full_scope=True)
        ref = cal.used
        diag('baseline', 1, reference_count=int(ref.sum()), genes=data.G)
        data.fill_a(a, cal.p)
        # The counts and gene masks are no longer used after the full shared A is built.
        del data.x, data.m
        endpoint_adopted = (getattr(data, '_endpoint_discovery', (0, 0, 0))[2] or
                            getattr(data, '_endpoint_final', (0, 0, 0))[2])
        discovery_p = data.__dict__.pop('_discovery_reference_p', None)
        same_reference = discovery_p is not None and np.array_equal(discovery_p, cal.p)
        del discovery_p
        # The final refit may decline (or be disabled for Ward); its input
        # kernel must already be calibrated to the final reference.
        if endpoint_adopted or (chosen and not same_reference):
            chosen = _endpoint_handoff(data, a, cal, chosen)
        else:
            diag('intervention', 13, eligible=0, selected=0, changed=0)
        kernel = Kernel(chosen, f, data.B)
        image_on = bool(archive['image_available'].item())
        graph = Graph(archive, data, control, build=bool(kernel.k)) if image_on else None
        support = graph.messages(data, a, cal, kernel, audit=True) if graph is not None and kernel.k else None
        trial_possible = kernel.k > 0 and control != 'ward'
        kernel, accepted = full_refit(data, a, cal, kernel, support, trial_possible)
        refit_changed = accepted and any(p.seg != q.seg or np.any(p.r != q.r) for p, q in zip(chosen, kernel.p))
        diag('intervention', 7, eligible=int(trial_possible), selected=int(accepted), changed=int(refit_changed))
        if graph is not None:
            diag('branch_coverage', 6, eligible=data.S, selected=int(graph.usable.sum()))
            diag('intervention', 6, eligible=graph.edge_union, selected=graph.replaced, changed=graph.replaced)
        scratch.discard(support)
        support = None
        order = np.empty(0, int)
        initially = kernel.k
        while kernel.k:
            support = graph.messages(data, a, cal, kernel) if graph is not None else None
            n, first, _, _ = readout(data, a, cal, kernel, support, label)
            keep = n >= 6
            if keep.all():
                order = np.argsort(first, kind='stable')
                break
            scratch.discard(support)
            support = None
            kernel = Kernel(tuple(p for p, yes in zip(kernel.p, keep) if yes), f, data.B)
            label.fill(-1)
        diag('intervention', 9, eligible=initially, selected=initially-kernel.k, changed=initially-kernel.k)
        _, _, pool, gstats = readout(data, a, cal, kernel, support, label, out,
                                    collect_u=not accepted and ref.sum() >= 3, graph_stats=graph is not None)
        scratch.discard(support)
        if graph is not None:
            sel, chg, magnitude = gstats
            diag('intervention', 5, eligible=int(len(data.positive)-ref.sum()), selected=sel, changed=chg,
                 threshold=1e-6, mean_absolute_change=float(magnitude/sel) if sel else 0.)
            graph.close()
        wgd = historical(data, cal, kernel, label, order, accepted, pool, control == 'history-null')
        if len(order):
            relabel = np.empty(len(order), dtype=np.int32)
            relabel[order] = np.arange(len(order), dtype=np.int32)
            hit = label >= 0
            label[hit] = relabel[label[hit]]
        scratch.discard(a)
    else:
        diag('baseline', 1, reference_count=0, genes=data.G)
        for mid in (2, 3, 4):
            diag('branch_coverage', mid, eligible=0, selected=0)
        for mid in (2, 3, 4, 7, 8, 9, 10):
            diag('intervention', mid, eligible=0, selected=0, changed=0)
        if bool(archive['image_available'].item()):
            # Patch eligibility is independent of RNA; no spatial update is possible here.
            graph = Graph(archive, data, control, build=False)
            diag('branch_coverage', 6, eligible=data.S, selected=int(graph.usable.sum()))
            diag('intervention', 6, eligible=0, selected=0, changed=0)
            diag('intervention', 5, eligible=0, selected=0, changed=0)
            graph.close()
    _ep_diagnostics(data)
    if not (data.G and data.B and len(data.positive)):
        diag('intervention', 13, eligible=0, selected=0, changed=0)
    scratch.discard(data.y)
    return dict(relative_cna=out, callable_mask=data.c, clone_labels=label, normal_reference_mask=ref,
                wgd_clone_ids=np.arange(len(wgd), dtype=np.int32), wgd_score=wgd)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--control', default='production', choices=('production', 'ward', 'one-shot', 'one-clone',
                        'fixed-f', 'geometry', 'shuffled', 'stain', 'history-null'))
    args = parser.parse_args()
    parent = Path(args.output).resolve().parent
    with tempfile.TemporaryDirectory(prefix='.rna-pooling-', dir=parent) as path:
        scratch = Scratch(path)
        with np.load(args.input, allow_pickle=False) as archive:
            predictions = predict(archive, scratch, args.control)
        with open(args.output, 'wb') as out:
            np.savez_compressed(out, **predictions)
        for a in predictions.values():
            scratch.discard(a)


if __name__ == '__main__':
    main()
