"""Count-only event refit, relative RNA-CNA, and post-fit clone history."""
import argparse
import itertools
import json
import math
import os
import sys
from dataclasses import dataclass

for _key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[_key] = '2'

import numpy as np
from scipy.special import expit, logsumexp, xlogy

F = np.array([.25, .5, .75, 1.], dtype=np.float64)
ROW, GENE, BLOCK = 32, 4096, 128
LENGTHS = (1, 2, 4, 8, 16, 32, 64)


def record(stage, mechanism, **fields):
    print('[bioalgo-diagnostic] ' + json.dumps(dict(stage=stage, mechanism_id=mechanism, **fields), allow_nan=False))


def summary(values):
    if len(values) == 0:
        return {}
    return dict(statistic_min=float(np.min(values)), statistic_median=float(np.median(values)), statistic_max=float(np.max(values)))


class Audit:
    def __init__(self):
        self.attempts = self.viable = self.updates = 0
        self.split = self.selected = self.confirmed = 0
        self.gains, self.signed_events, self.soft_sizes, self.recurrences = [], [], [], []
        self.image_eligible = self.described = self.edges = self.image_edges = self.edge_changes = 0
        self.edge_change_sum = 0.
        self.shuffle_eligible = self.shuffle_selected = self.shuffle_changed = 0
        self.full_attempts = self.full_viable = self.full_updates = 0

    def emit(self, calibration, labels, k, scores, fractions, history_counts):
        t = calibration.t
        center = float(np.median(t)) if t.size else 0.
        record('baseline', 0, reference_count=int(calibration.used.sum()), genes=int(calibration.q.size), median=center,
               mad=float(np.median(np.abs(t-center))) if t.size else 0., zero_genes=int(np.sum(calibration.q == 0)))
        record('branch_coverage', 1, selected=self.described, eligible=self.image_eligible)
        record('intervention', 1, eligible=self.edges, selected=self.image_edges, changed=self.edge_changes,
               mean_absolute_change=self.edge_change_sum / self.edges if self.edges else 0.)
        record('intervention', 2, eligible=self.attempts, selected=self.viable, changed=self.updates)
        record('intervention', 3, eligible=self.split, selected=self.selected, changed=self.selected,
               threshold=.01, **summary(self.gains))
        record('intervention', 4, eligible=len(self.recurrences), selected=self.confirmed, changed=self.confirmed,
               threshold=.05, **summary(self.recurrences))
        record('intervention', 5, eligible=self.full_attempts, selected=self.full_viable, changed=self.full_updates)
        size = int(scores.size)
        record('intervention', 6, eligible=int(k), selected=size, changed=size)
        finite = scores[np.isfinite(scores)]
        record('intervention', 7, eligible=size, selected=int(finite.size), changed=int(np.count_nonzero(finite != .5)),
               mean_absolute_change=float(np.mean(np.abs(finite-.5))) if finite.size else 0., **summary(fractions))
        record('branch_coverage', 7, selected=int(history_counts[0]), eligible=int(history_counts[1]))
        record('intervention', 8, eligible=self.split, selected=len(self.signed_events), changed=0, **summary(self.signed_events))
        record('intervention', 9, eligible=self.split, selected=len(self.soft_sizes), changed=0, **summary(self.soft_sizes))
        record('intervention', 10, eligible=self.shuffle_eligible, selected=self.shuffle_selected,
               changed=self.shuffle_changed)


class Data:
    def __init__(self, archive):
        self.y = archive['counts']
        self.mask = archive['count_mask']
        self.s, self.g = self.y.shape
        self.b = archive['bin_ids'].size
        self.chrom = archive['bin_chromosomes']
        self.link = self.chrom[:-1] == self.chrom[1:]
        self.sections = archive['section_ids']
        self.xy = archive['coordinates']
        self.spatial = archive.get('spatial_valid_mask', np.ones(self.s, dtype=bool)) & np.isfinite(self.xy).all(axis=1)
        self.supplied = archive['reference_mask']
        self.order = np.argsort(archive['spot_ids'], kind='stable')
        chrom, start, end, gene_id = (archive[k] for k in ('chromosomes', 'starts', 'ends', 'gene_ids'))
        self.canonical = np.lexsort((gene_id, end, start, chrom))
        mapping = archive['gene_to_bin']
        ordered = self.canonical[np.argsort(mapping[self.canonical], kind='stable')]
        bins = mapping[ordered]
        if self.g:
            boundary = np.r_[True, bins[1:] != bins[:-1]]
            pos = np.arange(self.g)
            local = pos - np.maximum.accumulate(np.where(boundary, pos, 0))
        else:
            local = np.empty(0, dtype=np.intp)
        self.tiles = {}
        for panel in ('all', 'A', 'V'):
            choose = np.ones(self.g, dtype=bool) if panel == 'all' else local % 2 == int(panel == 'V')
            idx, bi = ordered[choose], bins[choose]
            pieces = []
            for left in range(0, idx.size, GENE):
                col, target = idx[left:left+GENE], bi[left:left+GENE]
                starts = np.r_[0, np.flatnonzero(target[1:] != target[:-1])+1]
                pieces.append((col, target[starts], starts))
            self.tiles[panel] = pieces
        self.depth = np.zeros(self.s, np.float64)
        for rows in chunks(self.order, ROW):
            for col in chunks(self.canonical, GENE):
                ix = np.ix_(rows, col)
                self.depth[rows] += np.sum(self.y[ix], where=self.mask[ix], axis=1, dtype=np.float64)


def chunks(a, size):
    for left in range(0, len(a), size):
        yield a[left:left+size]


def runs(support, link):
    if not len(support):
        return zip((), ())
    connects = support[:-1] & support[1:] & link
    lo = np.flatnonzero(support & ~np.r_[False, connects])
    hi = np.flatnonzero(support & ~np.r_[connects, False])+1
    return zip(lo, hi)


def fit_q(data, rows, prior):
    if not rows.size:
        return prior.copy()
    q = prior.copy()
    weights = np.minimum(1., np.median(data.depth[rows]) / data.depth[rows])
    for _ in range(2):
        obs = 50. * prior
        exp = np.full(data.g, 50., dtype=np.float64)
        for l in range(0, rows.size, ROW):
            rr = rows[l:l+ROW]
            w = weights[l:l+ROW]
            mass = np.zeros(rr.size, dtype=np.float64)
            for ci in chunks(data.canonical, GENE):
                mm = data.mask[np.ix_(rr, ci)]
                mass += np.sum(mm * q[ci], axis=1, dtype=np.float64)
            wd = w * (data.depth[rr] / mass)
            for ci in chunks(data.canonical, GENE):
                ix = np.ix_(rr, ci)
                mm = data.mask[ix]
                yy = np.where(mm, data.y[ix], 0)
                obs[ci] += np.sum(w[:, None] * yy, axis=0, dtype=np.float64)
                exp[ci] += np.sum(wd[:, None] * mm, axis=0, dtype=np.float64)
        q = obs / exp
        q /= np.sum(q, dtype=np.float64)
    return q


def aggregate(data, rows, q, panel):
    y = np.zeros((len(rows), data.b), dtype=np.float64)
    a = np.zeros_like(y)
    for col, bins, cuts in data.tiles[panel]:
        ix = np.ix_(rows, col)
        assayed = data.mask[ix]
        y[:, bins] += np.add.reduceat(np.where(assayed, data.y[ix], 0).astype(np.float64), cuts, axis=1)
        a[:, bins] += np.add.reduceat(assayed * q[col], cuts, axis=1)
    return y, a


def factor(depth, mass):
    shape = np.broadcast_shapes(np.shape(depth), np.shape(mass))
    return np.divide(depth, mass, out=np.zeros(shape, dtype=np.float64), where=mass > 0)


def screen(data, rows, q):
    windows = [(l, min(l+4, h)) for a, h in runs(np.ones(data.b, bool), data.link)
               for l in range(a, h, 4) if h-l >= 2]
    w = len(windows)
    z = [np.full((rows.size, w), np.nan, dtype=np.float32) for _ in range(2)]
    burden = np.full((rows.size, 2), np.nan)
    if not w or not rows.size:
        return burden, z
    starts = np.array([l for l, _ in windows], dtype=np.intp)
    stops = np.array([h for _, h in windows], dtype=np.intp)
    wc = data.chrom[starts]
    new_chrom = np.r_[0, np.flatnonzero(wc[1:] != wc[:-1])+1]

    def window_sum(arr):
        p = np.concatenate((np.zeros((arr.shape[0], 1), np.float64), np.cumsum(arr, axis=1, dtype=np.float64)), axis=1)
        return p[:, stops] - p[:, starts]

    for l in range(0, rows.size, ROW):
        rr = rows[l:l+ROW]
        parts = []
        for panel in ('A', 'V'):
            y, a = aggregate(data, rr, q, panel)
            d = np.sum(y, axis=1, dtype=np.float64)
            e = a * factor(d, a.sum(axis=1, dtype=np.float64))[:, None]
            es = window_sum(e)
            good = (es >= 4.) & (window_sum(a > 0) == stops-starts)
            ratio = np.log2((window_sum(y)+4.) / (es+4.))
            parts.append((good, ratio, es))
        joint = parts[0][0] & parts[1][0]
        nw = joint.sum(axis=1)
        rankable = (nw >= 3) & (np.logical_or.reduceat(joint, new_chrom, axis=1).sum(axis=1) >= 2)
        for j, (_, ratio, es) in enumerate(parts):
            z[j][l:l+rr.size] = np.where(joint, ratio, np.nan)
            cost = np.where(joint, np.maximum(0., np.abs(ratio)-1./np.sqrt(np.maximum(es, 4.))-.10)**2, 0.)
            burden[l:l+rr.size, j] = np.divide(cost.sum(axis=1), nw, out=np.full(rr.size, np.nan), where=rankable)
    return burden, z


@dataclass
class Calibration:
    used: np.ndarray
    q: np.ndarray
    t: np.ndarray


def calibrate(data, train, no_shrinkage):
    used = np.zeros(data.s, dtype=bool)
    if not data.g:
        return Calibration(used, np.empty(0, dtype=np.float64), np.full(data.b, 2.))
    positive = train[data.depth[train] > 0]
    qv = fit_q(data, positive, np.full(data.g, 1./data.g))
    # Select the mode from this training fold, not the archive.
    if np.any(data.supplied[train]):
        supplied = positive[data.supplied[positive]]
        pilot = fit_q(data, supplied, qv)
        burden, z_panels = screen(data, supplied, pilot)
        del z_panels
        worst = np.max(burden, axis=1)
        ok = np.isfinite(worst)
        used[supplied] = True
        if ok.sum() >= 4:
            median = np.median(worst[ok])
            mad = np.median(np.abs(worst[ok]-median))
            used[supplied[ok & (worst > median + 3.*max(mad, .05))]] = False
    else:
        burden, zz = screen(data, positive, qv)
        rankable = np.flatnonzero(np.isfinite(burden).all(axis=1))
        n = rankable.size
        if n >= 6:
            low = []
            for j in range(2):
                winners = rankable[np.argsort(burden[rankable, j], kind='stable')[:(n+2)//3]]
                low.append(winners)
            inside = np.intersect1d(low[0], low[1])
            outside = np.setdiff1d(rankable, inside, assume_unique=True)
            if inside.size >= 3 and outside.size >= 3 and np.all(np.median(burden[inside], axis=0) < np.median(burden[outside], axis=0)):
                counts_in = np.isfinite(zz[0][inside]).sum(axis=0)
                counts_out = np.isfinite(zz[0][outside]).sum(axis=0)
                w_ok = (counts_in >= 3) & (counts_out >= 3)
                if w_ok.any():
                    cols = np.flatnonzero(w_ok)
                    diff = [np.nansum(z[np.ix_(outside, cols)], axis=0, dtype=np.float64)/counts_out[cols]
                            - np.nansum(z[np.ix_(inside, cols)], axis=0, dtype=np.float64)/counts_in[cols] for z in zz]
                    if np.any(((diff[0] > .10) & (diff[1] > .10)) | ((diff[0] < -.10) & (diff[1] < -.10))):
                        used[positive[inside]] = True
        del zz
    refs = positive[used[positive]]
    q = fit_q(data, refs, qv) if refs.size else qv
    t = np.full(data.b, 1. if no_shrinkage else 2.)
    if refs.size >= 3 and not no_shrinkage:
        resid = np.empty((refs.size, data.b), np.float32)
        for l in range(0, refs.size, ROW):
            rr = refs[l:l+ROW]
            y, a = aggregate(data, rr, q, 'all')
            e = a * factor(data.depth[rr], a.sum(axis=1, dtype=np.float64))[:, None]
            resid[l:l+rr.size] = np.divide((y-e)**2, e+.05*e**2, out=np.full_like(e, np.nan), where=e > 0)
        for b in range(data.b):
            rb = resid[:, b]
            rb = rb[np.isfinite(rb)]
            if rb.size >= 3:
                t[b] = np.clip(np.median(rb)/.455, 1., 9.)
    return Calibration(used, q, t)


def statistics(y, e, t):
    # W E = 1/[3 t (1+.05 E)]; the support guard still applies.
    we = np.divide(1., 3.*t*(1.+.05*e), out=np.zeros_like(e), where=e > 0)
    return we*(y-e), we*e


@dataclass
class Stats:
    x: np.ndarray
    v: np.ndarray


def _proposal_capture(kind):
    # Only active inside the bounded discovery probe. Normal seed calls are unchanged.
    from functools import wraps
    def decorate(fn):
        @wraps(fn)
        def wrapped(*args, **kwargs):
            probe = _DISCOVERY.get()
            if probe is not None and kind == 'score':
                for value in itertools.chain(args, kwargs.values()):
                    if isinstance(value, Fit) and value.template.delta.shape == (1, probe.b):
                        probe.root = np.array(value.template.delta, dtype=np.float64, copy=True)
                        if not probe.trace_only:
                            raise _DiscoveryReady
                        break
            result = fn(*args, **kwargs)
            if probe is not None:
                if kind == 'full' and isinstance(result, Stats) and result.x.shape[0] == probe.n:
                    probe.st = result
                elif kind == 'panels' and isinstance(result, Validation):
                    probe.valid = result
                elif kind == 'screen':
                    v = np.asarray(result)
                    if v.ndim == 1 and v.dtype == bool and v.size == probe.n:
                        probe.screen = v.copy()
                    elif v.ndim == 1 and v.dtype.kind in 'iu' and np.all((v >= 0) & (v < probe.n)):
                        probe.screen = np.zeros(probe.n, bool)
                        probe.screen[v] = True
            return result
        return wrapped
    return decorate


from contextvars import ContextVar
_DISCOVERY = ContextVar('residual_discovery', default=None)


class _DiscoveryReady(Exception):
    pass


class _Discovery:
    def __init__(self, n, b, trace_only=False):
        self.n, self.b, self.trace_only = n, b, trace_only
        self.root = self.st = self.valid = self.screen = None


@_proposal_capture('full')
def full_stats(data, rows, cal):
    x = np.empty((rows.size, data.b), np.float32)
    v = np.empty_like(x)
    for l in range(0, rows.size, ROW):
        rr = rows[l:l+ROW]
        y, a = aggregate(data, rr, cal.q, 'all')
        e = a * factor(data.depth[rr], a.sum(axis=1, dtype=np.float64))[:, None]
        x[l:l+rr.size], v[l:l+rr.size] = statistics(y, e, cal.t)
    return Stats(x, v)


@dataclass
class Validation:
    a: Stats
    v: Stats
    ea: np.ndarray
    ev: np.ndarray
    yv: np.ndarray
    eligible: np.ndarray


@_proposal_capture('panels')
def validation_stats(data, rows, cal):
    xa, va, xv, vv, ea, ev, yv = [np.empty((rows.size, data.b), np.float32) for _ in range(7)]
    eligible = np.zeros(rows.size, bool)
    for l in range(0, rows.size, ROW):
        rr = rows[l:l+ROW]
        sl = slice(l, l+rr.size)
        ya, aa = aggregate(data, rr, cal.q, 'A')
        y, av = aggregate(data, rr, cal.q, 'V')
        dep = ya.sum(axis=1, dtype=np.float64)
        ma, mv = aa.sum(axis=1, dtype=np.float64), av.sum(axis=1, dtype=np.float64)
        mul = factor(dep, ma)[:, None]
        e1, e2 = aa*mul, av*mul
        xa[sl], va[sl] = statistics(ya, e1, cal.t)
        xv[sl], vv[sl] = statistics(y, e2, cal.t)
        ea[sl], ev[sl], yv[sl] = e1, e2, y
        eligible[sl] = (dep > 0) & (ma > 0) & (mv > 0)
    return Validation(Stats(xa, va), Stats(xv, vv), ea, ev, yv, eligible)


def readout(st, link, delta=None, g1=None, no_shrinkage=False):
    s, b = st.x.shape
    effect = np.empty((s, b), dtype=np.float32)
    for l in range(0, s, BLOCK):
        sl = slice(l, min(l+BLOCK, s))
        x, v = st.x[sl].astype(np.float64), st.v[sl].astype(np.float64)
        mask = v > 0
        signal = g1[sl].astype(np.float64) @ delta if delta is not None else 0.
        resid = x-v*signal
        u, j = resid.copy(), v.copy()
        for d in (1, 2):
            if b <= d:
                continue
            good = mask[:, :-d] & mask[:, d:]
            if d == 1:
                good &= link
            else:
                good &= mask[:, 1:-1] & link[:-1] & link[1:]
            u[:, :-d] += good * resid[:, d:]
            u[:, d:] += good * resid[:, :-d]
            j[:, :-d] += good * v[:, d:]
            j[:, d:] += good * v[:, :-d]
        cutoff = 0. if no_shrinkage else 1.5 * np.sqrt(j)
        adjust = np.sign(u)*np.maximum(np.abs(u)-cutoff, 0.)/(j+12.)
        ratio = np.clip(1.+signal+adjust, .25, 4.)
        effect[sl] = np.where(mask, np.log2(ratio), np.nan)
    return effect


def chromosome_departure(out, resid, v, mask, signal, u, j, lo, hi, no_shrinkage):
    """Update one chromosome of a row tile; out already holds the local-only CNA."""
    cm = mask[:, lo:hi]
    if hi-lo < 8 or not cm.any():
        return 0, 0, 0
    cr = np.where(cm, resid[:, lo:hi], 0.)
    cv = np.where(cm, v[:, lo:hi], 0.)
    U = cr.sum(axis=1, keepdims=True, dtype=np.float64) - cr
    H = cv.sum(axis=1, keepdims=True, dtype=np.float64) - cv
    outside = np.count_nonzero(cm, axis=1)[:, None] - cm
    # This exclusion is by index, not by the spot's local connectivity.
    for d in (1, 2):
        U[:, :-d] -= cr[:, d:]
        U[:, d:] -= cr[:, :-d]
        H[:, :-d] -= cv[:, d:]
        H[:, d:] -= cv[:, :-d]
        outside[:, :-d] -= cm[:, d:]
        outside[:, d:] -= cm[:, :-d]
    eligible = cm & (outside >= 5) & (H > 0.)
    n_eligible = int(np.count_nonzero(eligible))
    if not n_eligible:
        return 0, 0, 0
    ur, hv = U[eligible], H[eligible]
    broad_cutoff = 0. if no_shrinkage else 1.5 * np.sqrt(5. * hv)
    a = np.sign(ur)*np.maximum(np.abs(ur)-broad_cutoff, 0.)/(hv+12.)
    nonzero = a != 0.
    n_active = int(np.count_nonzero(nonzero))
    if not n_active:
        return n_eligible, 0, 0
    rr, cc = np.nonzero(eligible)
    rr, cc, a = rr[nonzero], cc[nonzero]+lo, a[nonzero]
    focal_v = j[rr, cc]
    innovation = u[rr, cc] - focal_v*a
    local_cutoff = 0. if no_shrinkage else 1.5 * np.sqrt(focal_v)
    departure = np.sign(innovation)*np.maximum(np.abs(innovation)-local_cutoff, 0.)/(focal_v+12.)
    fitted = signal[rr, cc] if isinstance(signal, np.ndarray) else signal
    refined = np.log2(np.clip(1.+fitted+a+departure, .25, 4.)).astype(np.float32)
    n_changed = int(np.count_nonzero(refined != out[rr, cc]))
    out[rr, cc] = refined
    return n_eligible, n_active, n_changed


def final_cna_readout(st, link, delta=None, g1=None, no_shrinkage=False):
    s, b = st.x.shape
    out = np.empty((s, b), dtype=np.float32)
    chromosome_runs = tuple(runs(np.ones(b, dtype=bool), link))
    rows_per_tile = max(1, min(BLOCK, 131072 // max(1, b)))
    n_callable = n_eligible = n_active = n_changed = 0
    for left in range(0, s, rows_per_tile):
        sl = slice(left, min(left+rows_per_tile, s))
        x, v = st.x[sl].astype(np.float64), st.v[sl].astype(np.float64)
        mask = v > 0
        n_callable += int(np.count_nonzero(mask))
        tile = out[sl]
        if not mask.any():
            tile.fill(np.nan)
            continue
        signal = g1[sl].astype(np.float64) @ delta if delta is not None else 0.
        resid = x-v*signal
        # Keep the seed's arithmetic and order for the link-connected local term.
        u, j = resid.copy(), v.copy()
        for d in (1, 2):
            if b <= d:
                continue
            good = mask[:, :-d] & mask[:, d:]
            if d == 1:
                good &= link
            else:
                good &= mask[:, 1:-1] & link[:-1] & link[1:]
            u[:, :-d] += good * resid[:, d:]
            u[:, d:] += good * resid[:, :-d]
            j[:, :-d] += good * v[:, d:]
            j[:, d:] += good * v[:, :-d]
        cutoff = 0. if no_shrinkage else 1.5 * np.sqrt(j)
        adjust = np.sign(u)*np.maximum(np.abs(u)-cutoff, 0.)/(j+12.)
        ratio = np.clip(1.+signal+adjust, .25, 4.)
        tile[:] = np.where(mask, np.log2(ratio), np.nan)
        for lo, hi in chromosome_runs:
            elig, active, changed = chromosome_departure(tile, resid, v, mask, signal, u, j, lo, hi, no_shrinkage)
            n_eligible += elig
            n_active += active
            n_changed += changed
    record('branch_coverage', 11, eligible=n_callable, selected=n_eligible)
    record('intervention', 11, eligible=n_eligible, selected=n_active, changed=n_changed)
    return out


@_proposal_capture('screen')
def eligible_seeds(data, rows, features, used):
    seed = np.zeros(rows.size, bool)
    for l in range(0, rows.size, BLOCK):
        cut = features[l:l+BLOCK]
        seed[l:l+len(cut)] = np.any(np.isfinite(cut[:, :-1]) & np.isfinite(cut[:, 1:]) & data.link, axis=1)
    return np.flatnonzero(seed & ~used[rows] & (data.depth[rows] > 0))


def filled(features, rows):
    return np.nan_to_num(features[rows], nan=0.).astype(np.float64)


def seed_sequences(features, indices, cap):
    norm = np.empty(indices.size, np.float64)
    for l in range(0, indices.size, BLOCK):
        a = filled(features, indices[l:l+BLOCK])
        norm[l:l+len(a)] = np.einsum('ij,ij->i', a, a)
    first = int(np.argmax(norm))
    if indices.size > 1:
        sim = np.empty_like(norm)
        query = filled(features, indices[first])
        for l in range(0, indices.size, BLOCK):
            a = filled(features, indices[l:l+BLOCK])
            sim[l:l+len(a)] = a @ query
        sim[first] = np.inf
        starts = (first, int(np.argmin(sim)))
    else:
        starts = (first,)
    ans = []
    for start in starts:
        seq = [start]
        minimum = np.full(indices.size, np.inf)
        while len(seq) < cap:
            query = filled(features, indices[seq[-1]])
            for l in range(0, indices.size, BLOCK):
                a = filled(features, indices[l:l+BLOCK])-query
                sl = slice(l, l+len(a))
                minimum[sl] = np.minimum(minimum[sl], np.einsum('ij,ij->i', a, a))
            minimum[seq[-1]] = -np.inf
            seq.append(int(np.argmax(minimum)))
        ans.append(indices[seq])
    return ans


def stain_patch(rgb, center, stride):
    cx, cy = center
    y = cy + np.arange(-4, 5)*stride
    x = cx + np.arange(-4, 5)*stride
    y, x = y[(y >= 0) & (y < rgb.shape[0])], x[(x >= 0) & (x < rgb.shape[1])]
    if y.size*x.size < 41:
        return None
    od = np.log(256./(rgb[np.ix_(y, x)].astype(np.float64)+1.))/np.log(256.)
    od_m = od.mean(axis=2)
    tissue = od_m > .08
    if 4*np.count_nonzero(tissue) < tissue.size:
        return None
    colors = od[tissue]
    dh = np.diff(od_m, axis=1)[tissue[:, 1:] & tissue[:, :-1]]
    dv = np.diff(od_m, axis=0)[tissue[1:] & tissue[:-1]]
    dif = np.concatenate((dh, dv))
    texture = (np.mean(np.abs(dif)), np.mean(dif**2)) if dif.size else (0., 0.)
    return np.r_[colors.mean(axis=0), np.sqrt(np.mean(colors**2, axis=0)), texture]


def encoder_desc(rgb, centers, rows, size):
    # Approved offline dependency, only on the explicitly requested ablation.
    sys.path.insert(0, '/opt/bioalgo-vision/site')
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession('/opt/bioalgo-vision/resnet18-v1-7-pooled.onnx', sess_options=options, providers=['CPUExecutionProvider'])
    name = session.get_inputs()[0].name
    result = np.full((size, 2, 512), np.nan, np.float32)
    mean = np.array([.485, .456, .406], np.float32)[None, :, None, None]
    std = np.array([.229, .224, .225], np.float32)[None, :, None, None]
    for j, radius in enumerate((8, 24)):
        offsets = np.ceil(np.linspace(-radius, radius, 96)-.5).astype(int)
        for rr in chunks(rows, 16):
            xx = np.clip(centers[rr, 0, None]+offsets, 0, rgb.shape[1]-1)
            yy = np.clip(centers[rr, 1, None]+offsets, 0, rgb.shape[0]-1)
            batch = rgb[yy[:, :, None], xx[:, None, :]].transpose(0, 3, 1, 2).astype(np.float32)
            vec = session.run(None, {name: (batch/255.-mean)/std})[0].reshape(len(rr), 512)
            norm = np.linalg.norm(vec, axis=1, keepdims=True)
            result[rr, j] = vec/np.where(norm > 0, norm, 1.)
    return result


def descriptors(archive, data, mode, audit):
    if not bool(archive['image_available']):
        return None
    rgb = archive['image_rgb']
    if not rgb.size:
        return None
    ic = archive['image_coordinates']
    good = archive['image_mask'] & np.isfinite(ic).all(axis=1) & (ic[:, 0] >= 0) & (ic[:, 1] >= 0) & (ic[:, 0] < rgb.shape[1]) & (ic[:, 1] < rgb.shape[0])
    rows = data.order[good[data.order]]
    audit.image_eligible = int(rows.size)
    centers = np.zeros((data.s, 2), dtype=np.intp)
    centers[rows] = np.ceil(ic[rows]-.5).astype(np.intp)
    desc = np.full((data.s, 16), np.nan, dtype=np.float32)
    for i in rows:
        a = stain_patch(rgb, centers[i], 2)
        b = stain_patch(rgb, centers[i], 6)
        if a is not None and b is not None:
            desc[i] = np.r_[a, b]
    valid = rows[np.isfinite(desc[rows, 0])]
    audit.described = int(valid.size)
    if mode in ('rna', 'space', 'no-rna-logits', 'geometry-only'):
        return None
    if mode in ('encoder', 'encoder-shuffle') and valid.size:
        desc = encoder_desc(rgb, centers, valid, data.s)
    return desc


def shuffle_donors(data, desc, mode, audit, *scopes):
    if desc is None or mode not in ('shuffle', 'encoder-shuffle'):
        return None
    valid = np.isfinite(desc[:, 0, 0] if desc.ndim == 3 else desc[:, 0])
    donors = np.arange(data.s, dtype=np.intp)
    for scope in scopes:
        sections = {}
        for row in scope[valid[scope]]:
            sections.setdefault(data.sections[row], []).append(row)
        for rows in sections.values():
            audit.shuffle_eligible += len(rows)
            if len(rows) < 2:
                continue
            rotated = np.roll(rows, 1)
            donors[rows] = rotated
            audit.shuffle_selected += len(rows)
            audit.shuffle_changed += sum(not np.array_equal(desc[row], desc[donor], equal_nan=True)
                                         for row, donor in zip(rows, rotated))
    return donors


@dataclass
class Graph:
    idx: np.ndarray
    weights: np.ndarray

    def logits(self, membership):
        return .75*np.sum(self.weights[:, :, None]*(membership[self.idx]-1./membership.shape[1]), axis=1, dtype=np.float64)


def spatial_graph(data, anchors, af, queries, qf, desc, mode, audit, donors=None):
    if mode == 'rna' or not anchors.size or not queries.size:
        return None
    ag = np.zeros(anchors.size, bool)
    qg = np.zeros(queries.size, bool)
    for offset in range(0, anchors.size, BLOCK):
        ag[offset:offset+BLOCK] = np.isfinite(af[offset:offset+BLOCK]).any(axis=1)
    for offset in range(0, queries.size, BLOCK):
        qg[offset:offset+BLOCK] = np.isfinite(qf[offset:offset+BLOCK]).any(axis=1)
    ag &= data.spatial[anchors] & (data.depth[anchors] > 0)
    qg &= data.spatial[queries] & (data.depth[queries] > 0)
    idx = np.zeros((queries.size, 6), np.int32)
    weights = np.zeros((queries.size, 6), np.float32)
    # Build sections in one pass so singleton sections do not induce S^2 scans.
    aa, qq = {}, {}
    for i in np.flatnonzero(ag):
        aa.setdefault(data.sections[anchors[i]], []).append(i)
    for i in np.flatnonzero(qg):
        qq.setdefault(data.sections[queries[i]], []).append(i)
    descriptor_ok = np.isfinite(desc.reshape(data.s, -1)[:, 0]) if desc is not None and data.s else None
    for sec, ids in aa.items():
        if sec not in qq:
            continue
        ar = np.asarray(ids, dtype=np.intp)
        qr = np.asarray(qq[sec], dtype=np.intp)
        xy = data.xy[anchors[ar]].astype(np.float64)
        low, high = xy.min(axis=0), xy.max(axis=0)
        span = high-low
        ax = factor(xy-low, np.broadcast_to(span, xy.shape))
        qc = data.xy[queries[qr]].astype(np.float64)-low
        qx = factor(qc, np.broadcast_to(span, qc.shape))
        grid = max(1, math.ceil(math.sqrt(ar.size/8)))
        ac = np.floor(np.clip(ax, 0., 1.)*grid).astype(np.intp).clip(0, grid-1)
        qc = np.floor(np.clip(qx, 0., 1.)*grid).astype(np.intp).clip(0, grid-1)
        cells = {}
        for j, (x, y) in enumerate(ac):
            cell = cells.setdefault((x, y), [])
            if len(cell) < 4:
                cell.append(j)
        for j, (x, y) in enumerate(qc):
            i = qr[j]
            candidates = [c for dx in (-1, 0, 1) for dy in (-1, 0, 1) for c in cells.get((x+dx, y+dy), ()) if anchors[ar[c]] != queries[i]]
            if not candidates:
                continue
            c = np.asarray(candidates)
            with np.errstate(over='ignore', invalid='ignore'):
                ds = np.sum((ax[c]-qx[j])**2, axis=1)
            ds = np.where(np.isfinite(ds), ds, np.inf)
            pick = np.lexsort((ar[c], ds))[:6]
            neigh = ar[c[pick]]
            idx[i, :len(neigh)] = neigh
            denom = 0.
            for z, n in enumerate(neigh):
                a, b = af[n], qf[i]
                joint = np.isfinite(a) & np.isfinite(b)
                if not joint.any():
                    continue
                dr = 0. if mode == 'geometry-only' else float(np.mean(np.abs(a[joint]-b[joint]), dtype=np.float64))/2.
                w = math.exp(-min(16., grid*grid*float(ds[pick[z]])))/(1.+4.*dr)
                h = 1.
                ri, rj = queries[i], anchors[n]
                audit.edges += 1
                if descriptor_ok is not None and descriptor_ok[ri] and descriptor_ok[rj]:
                    audit.image_edges += 1
                    if donors is not None:
                        ri, rj = donors[ri], donors[rj]
                    if desc.ndim == 3:
                        # Distance is the mean half-cosine distance across both scales.
                        di = np.clip(.5*(1.-np.sum(desc[ri]*desc[rj], axis=1, dtype=np.float64).mean()), 0., 1.)
                    else:
                        di = np.mean(np.abs(desc[ri]-desc[rj]), dtype=np.float64)
                    h = 1.-.8*min(1., float(di)/.25)
                    if h != 1.:
                        audit.edge_changes += 1
                        audit.edge_change_sum += 1.-h
                denom += w
                weights[i, z] = w*h
            if denom > 0.:
                weights[i] /= denom
    return Graph(idx, weights)


def priors(k):
    out = np.full(1+4*k, math.log(.5/(max(1, k)*4)), dtype=np.float64)
    out[0] = math.log(.5)
    return out


def moments(gamma):
    states = gamma[:, 1:].reshape(gamma.shape[0], (gamma.shape[1]-1)//4, 4)
    p = states.sum(axis=2, dtype=np.float64)
    membership = np.column_stack((gamma[:, 0], p)).astype(np.float32)
    g1 = (states @ F).astype(np.float32)
    g2 = (states @ (F*F)).astype(np.float32)
    return membership, g1, g2


def posterior(logit, fixed):
    logit -= logsumexp(logit, axis=1, keepdims=True)
    np.exp(logit, out=logit)
    logit[fixed] = 0.
    logit[fixed, 0] = 1.
    return logit.astype(np.float32)


def active_rows(st):
    out = np.empty(st.v.shape[0], bool)
    for l in range(0, len(out), BLOCK):
        out[l:l+BLOCK] = (st.v[l:l+BLOCK] > 0).any(axis=1)
    return out


def assign(st, delta, fixed, graph=None, field=None, disable_rna=False):
    k, _ = delta.shape
    logit = np.broadcast_to(priors(k), (st.x.shape[0], 1+4*k)).copy()
    tum = logit[:, 1:].reshape(-1, k, 4)
    if not disable_rna:
        square = delta**2
        for l in range(0, st.x.shape[0], BLOCK):
            sl = slice(l, l+BLOCK)
            u = st.x[sl].astype(np.float64) @ delta.T
            j = st.v[sl].astype(np.float64) @ square.T
            tum[sl] += u[:, :, None]*F - .5*j[:, :, None]*(F**2)
    if graph is not None and field is not None:
        msg = graph.logits(field)
        logit[:, 0] += msg[:, 0]
        tum += msg[:, 1:, None]
    return posterior(logit, fixed)


def pool(st, g1, g2, select=None):
    k = g1.shape[1]
    u = np.zeros((k, st.x.shape[1]), np.float64)
    j = np.zeros_like(u)
    n = st.x.shape[0] if select is None else len(select)
    for l in range(0, n, BLOCK):
        sl = slice(l, l+BLOCK) if select is None else select[l:l+BLOCK]
        u += g1[sl].astype(np.float64).T @ st.x[sl].astype(np.float64)
        j += g2[sl].astype(np.float64).T @ st.v[sl].astype(np.float64)
    return u, j


@dataclass
class Template:
    delta: np.ndarray
    j: np.ndarray
    parts: list


def segment(u, j, link):
    template = np.zeros_like(u)
    partitions = []
    penalty = 0.
    for k in range(u.shape[0]):
        parts = []
        for lo, hi in runs(j[k] > 0, link):
            n = hi-lo
            up = np.r_[0., np.cumsum(u[k, lo:hi], dtype=np.float64)]
            jp = np.r_[0., np.cumsum(j[k, lo:hi], dtype=np.float64)]
            best = [0.] + [-math.inf]*n
            number = [0]*(n+1)
            pred = [0]*(n+1)
            level = [0.]*(n+1)
            up, jp = up.tolist(), jp.tolist()
            for b in range(1, n+1):
                lengths = tuple(length for length in LENGTHS if length <= b)
                if b == n and n not in LENGTHS:
                    lengths += (n,)
                for length in lengths:
                    a = b-length
                    y, prec = up[b]-up[a], jp[b]-jp[a]+8.
                    d = min(3., max(-.75, y/prec))
                    score = best[a] + y*d - .5*prec*d*d - 6.
                    count = number[a]+1
                    if score > best[b] or (score == best[b] and (count, a) < (number[b], pred[b])):
                        best[b], number[b], pred[b], level[b] = score, count, a, d
            b = n
            run_parts = []
            while b:
                a, d = pred[b], level[b]
                template[k, lo+a:lo+b] = d
                penalty += 6.+4.*d*d
                run_parts.append((int(lo+a), int(lo+b)))
                b = a
            parts.extend(reversed(run_parts))
        partitions.append(parts)
    return Template(template, j, partitions), penalty


@dataclass
class Fit:
    template: Template
    gamma: np.ndarray
    score: float


def fit_start(st, delta, seed_rows, fixed, supported, graph, link, disable_rna):
    keep = None
    gamma = None
    field = None
    altered = False
    lp = priors(delta.shape[0])
    for _ in range(5):
        new = assign(st, delta, fixed, graph, field, disable_rna)
        if gamma is not None:
            new += gamma
            new *= .5
        gamma = new
        field, g1, g2 = moments(gamma)
        u, j = pool(st, g1, g2)
        tpl, penalty = segment(u, j, link)
        altered |= bool(np.any(delta != tpl.delta))
        if not np.any(field[seed_rows, 1:].sum(axis=0, dtype=np.float64) < 3.):
            score = float(np.sum(u*tpl.delta-.5*j*tpl.delta**2) - penalty)
            for l in range(0, gamma.shape[0], BLOCK):
                gp = gamma[l:l+BLOCK][supported[l:l+BLOCK]].astype(np.float64)
                score += float(np.sum(gp*lp-xlogy(gp, gp)))
            if keep is None or score > keep.score:
                keep = Fit(tpl, gamma, score)
        delta = tpl.delta
    if keep is not None:
        field = moments(keep.gamma)[0]
        keep.gamma = assign(st, keep.template.delta, fixed, graph, field, disable_rna)
    return keep, altered


def ward_tree(features, discovery):
    from scipy.cluster.hierarchy import linkage
    return linkage(filled(features, discovery), method='ward')


def ward_fit(z, k, features, discovery, seeds, st, fixed, graph, link, disable_rna):
    from scipy.cluster.hierarchy import cut_tree
    lab = cut_tree(z, n_clusters=[k])[:, 0]
    if np.unique(lab).size != k:
        return None, False
    centroid = np.stack([filled(features, discovery[lab == c]).mean(axis=0) for c in range(k)])
    state = np.zeros((st.x.shape[0], 1+4*k), dtype=np.float32)
    for rr in chunks(np.arange(st.x.shape[0]), BLOCK):
        a = filled(features, rr)
        closest = np.argmin(np.stack([np.sum((a-row)**2, axis=1) for row in centroid], axis=1), axis=1)
        state[rr, 4*closest+4] = 1.
    state[discovery] = 0.
    state[discovery, 4*lab+4] = 1.
    state[fixed] = 0.
    state[fixed, 0] = 1.
    field, g1, g2 = moments(state)
    if np.any(field[seeds, 1:].sum(axis=0) < 3):
        return None, False
    u, j = pool(st, g1, g2)
    tpl, _ = segment(u, j, link)
    gamma = assign(st, tpl.delta, fixed, graph, field, disable_rna)
    return Fit(tpl, gamma, 0.), bool(np.any(tpl.delta))


def panel_logits(st, delta, fbar):
    n, k = fbar.shape
    out = np.zeros((n, 1+4*k), np.float64)
    square = delta**2
    for l in range(0, n, BLOCK):
        sl = slice(l, l+BLOCK)
        x, v = st.x[sl].astype(np.float64), st.v[sl].astype(np.float64)
        mu = fbar[sl]
        scale = F[None, None, :]/(1.+mu[:, :, None]*F)
        u = x @ delta.T - x.sum(axis=1)[:, None]*mu
        j = v @ square.T - 2.*mu*(v @ delta.T) + mu**2*v.sum(axis=1)[:, None]
        out[sl, 1:] = (u[:, :, None]*scale-.5*np.maximum(j[:, :, None], 0.)*scale**2).reshape(x.shape[0], 4*k)
    return out


@_proposal_capture('score')
def validation_score(val, fit, graph, disable_rna):
    delta = fit.template.delta
    k = len(delta)
    fbar = np.zeros((val.ea.shape[0], k), np.float64)
    for l in range(0, len(fbar), BLOCK):
        sl = slice(l, l+BLOCK)
        aa = val.ea[sl].astype(np.float64)
        fbar[sl] = factor(aa @ delta.T, aa.sum(axis=1)[:, None])
    loga = np.zeros((len(fbar), 1+4*k), np.float64) if disable_rna else panel_logits(val.a, delta, fbar)
    loga += priors(k)
    if graph is not None:
        field = moments(fit.gamma)[0]
        msg = graph.logits(field)
        loga[:, 0] += msg[:, 0]
        loga[:, 1:].reshape(-1, k, 4)[:] += msg[:, 1:, None]
    loga -= logsumexp(loga, axis=1, keepdims=True)
    logv = panel_logits(val.v, delta, fbar)
    predict = logsumexp(loga + logv, axis=1)
    p = moments(np.exp(loga).astype(np.float32))[0]
    score = float(np.mean(predict[val.eligible])) if val.eligible.any() else None
    return score, p


def distance(tpl1, i, tpl2, j):
    good = (tpl1.j[i] > 0) & (tpl2.j[j] > 0)
    if not good.any():
        return math.inf
    return float(np.mean((np.log2(1.+tpl1.delta[i, good])-np.log2(1.+tpl2.delta[j, good]))**2))


def joint_intervals(a, b):
    i = j = 0
    while i < len(a) and j < len(b):
        lo, hi = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if lo < hi:
            yield lo, hi
        end_a, end_b = a[i][1], b[j][1]
        i += end_a <= end_b
        j += end_b <= end_a


def choose_event(current, previous):
    k = len(current.delta)
    if k == 1:
        extra, other = 0, None
        spans = current.parts[0]
    else:
        if previous is None:
            return None
        dist = [[distance(previous, a, current, b) for b in range(k)] for a in range(k-1)]
        cost, pairing = min((sum(dist[i][j] for i, j in enumerate(perm)), perm) for perm in itertools.permutations(range(k), k-1))
        if not math.isfinite(cost):
            return None
        extra = next(i for i in range(k) if i not in pairing)
        close, other = min((distance(current, extra, current, j), j) for j in pairing)
        if not math.isfinite(close):
            return None
        spans = joint_intervals(current.parts[extra], current.parts[other])
    best, value = None, -1.
    for lo, hi in spans:
        if hi-lo < 2:
            continue
        j = float(current.j[extra, lo:hi].sum())
        log_fc = float(np.log2(1.+current.delta[extra, lo]))
        if other is not None:
            j = min(j, float(current.j[other, lo:hi].sum()))
            log_fc -= float(np.log2(1.+current.delta[other, lo]))
        strength = abs(log_fc)*math.sqrt(j)
        if strength > value:
            best, value = (extra, other, lo, hi, log_fc), strength
    return best


def recurrent(val, post, event):
    if event is None:
        return None
    extra, other, l, h, direction = event
    winner = np.argmax(post, axis=1)
    arms = [extra+1] if other is None else [extra+1, other+1]
    carriers = [np.flatnonzero(val.eligible & (winner == g) & (post[:, g] >= .5)) for g in arms]
    bins = np.ones(h-l, bool)
    for rows in carriers:
        counts = np.zeros(h-l, np.int64)
        for rr in chunks(rows, BLOCK):
            counts += np.count_nonzero(val.ev[rr, l:h] > 0, axis=0)
        bins &= counts >= 3
    cols = np.flatnonzero(bins)+l
    if 2*cols.size < h-l:
        return None
    means = []
    for rows in carriers:
        n = 0
        total = 0.
        for rr in chunks(rows, BLOCK):
            ix = np.ix_(rr, cols)
            es = val.ev[ix]
            present = es > 0
            keep = 2*present.sum(axis=1) >= cols.size
            y = np.sum(val.yv[ix], where=present, axis=1, dtype=np.float64)
            e = es.sum(axis=1, dtype=np.float64)
            total += float(np.sum(np.log2((y[keep]+.5)/(e[keep]+.5))))
            n += int(keep.sum())
        if n < 3:
            return None
        means.append(total/n)
    contrast = means[0] - (means[1] if other is not None else 0.)
    return float(np.sign(direction)*contrast)


def _spectral_tiles(st, data, sample):
    tiles = [(l, min(l+4, hi), lo, hi)
             for lo, hi in runs(np.ones(data.b, bool), data.link)
             for l in range(lo, hi, 4)]
    exposure = np.zeros(data.b)
    for rr in chunks(sample, BLOCK):
        exposure += st.v[rr].sum(axis=0, dtype=np.float64)
    ranked = sorted(tiles, key=lambda t: (-exposure[t[0]:t[1]].sum(), t[0]))[:64]
    return sorted(t for t in ranked if exposure[t[0]:t[1]].sum() > 0.)


def _tile_residual(st, idx, delta, tiles):
    x, v = st.x[idx].astype(np.float64), st.v[idx].astype(np.float64)
    d2 = delta*delta
    tot_u, tot_j = x @ delta, v @ d2
    z = np.zeros((len(idx), len(tiles)), np.float64)
    h = np.zeros_like(z)
    off = {}
    for t, (lo, hi, a, b) in enumerate(tiles):
        if a not in off:
            j = tot_j - v[:, a:b] @ d2[a:b]
            u = tot_u - x[:, a:b] @ delta[a:b]
            good = j > 1e-12*np.maximum(1., tot_j)
            off[a] = (np.clip(np.divide(u, j, out=np.zeros_like(u), where=good), 0., 1.), good)
        f, good = off[a]
        w = v[:, lo:hi].sum(axis=1)
        den = w + 1.0
        h[:, t] = np.where(good, w/den, 0.)
        z[:, t] = np.where(h[:, t] > 0., (x[:, lo:hi].sum(axis=1) - f*(v[:, lo:hi] @ delta[lo:hi]))/den, 0.)
    return z, h


def _spectral_basis(z, h, p):
    w = h*p[:, None]
    mass = w.sum(axis=0)
    center = np.divide((z*w).sum(axis=0), mass, out=np.zeros_like(mass), where=mass > 0.)
    reliability = np.sqrt(w)
    zz = (z-center)*reliability
    both = reliability.T @ reliability
    n = (h > 0.).astype(np.float64)
    good = (n.T @ n >= 3.) & (both > 0.)
    cov = np.divide(zz.T @ zz, both, out=np.zeros_like(both), where=good)
    np.fill_diagonal(cov, 0.)
    eigen, vectors = np.linalg.eigh((cov+cov.T)*.5)
    take = np.flatnonzero(eigen > max(1e-12, 1e-8*max(0., eigen[-1])))[-3:][::-1]
    basis = vectors[:, take]
    for col in basis.T:
        if col[np.argmax(np.abs(col))] < 0.:
            col *= -1.
    return center, basis


def _section_geometry(data, train, rows, kind):
    from scipy.spatial import cKDTree
    idx = train[rows]
    xy = data.xy[idx].astype(np.float64)
    ok = data.spatial[idx]
    sections = data.sections[idx]
    result = np.zeros((len(rows), 2), np.float64)
    trees = []
    rng = np.random.default_rng(41239)
    for sec in np.unique(sections[ok]):
        pos = np.flatnonzero(ok & (sections == sec))
        loc = xy[pos]
        if kind == 'coordinate-shuffle':
            loc = loc[rng.permutation(len(pos))]
        scale = np.sqrt(np.mean(np.sum((loc-loc.mean(axis=0))**2, axis=1)))
        result[pos] = (loc-loc.mean(axis=0))/max(scale, 1e-12)
        if kind == 'neighbor' and len(pos) > 1:
            trees.append((pos, loc, cKDTree(loc)))
    return result, ok, trees


def _spectral_projection(st, data, train, rows, sample, delta, tiles, p, kind):
    zs, hs = zip(*[_tile_residual(st, rr, delta, tiles) for rr in chunks(rows[sample], BLOCK//4)])
    z0, h0 = np.vstack(zs), np.vstack(hs)
    if kind in ('coordinate', 'coordinate-shuffle', 'neighbor'):
        coords, spatial, trees = _section_geometry(data, train, rows, kind)
    if kind in ('coordinate', 'coordinate-shuffle'):
        support = np.zeros(len(rows), bool)
        for left in range(0, len(rows), BLOCK):
            _, h = _tile_residual(st, rows[left:left+BLOCK], delta, tiles)
            support[left:left+len(h)] = (h > 0.).sum(axis=1) >= 2
        # Invalid coordinates provide no geometry and are not clustered.
        return coords, spatial & support
    if kind == 'neighbor':
        near = np.full((len(rows), 4), -1, np.intp)
        for pos, loc, tree in trees:
            kquery = min(9, len(pos))
            coincident = {}
            for left in range(0, len(pos), BLOCK):
                q = pos[left:left+BLOCK]
                query = loc[left:left+BLOCK]
                dist, ii = tree.query(query, k=kquery)
                if len(pos) > kquery:
                    # Four nonself neighbors need at most the first five hits.
                    # Only a tree cutoff at that distance can hide a needed tie.
                    for r in np.flatnonzero(dist[:, 4] == dist[:, -1]):
                        cutoff = dist[r, -1]
                        key = tuple(query[r]) if cutoff == 0. else None
                        ranked = coincident.get(key) if key is not None else None
                        if ranked is None:
                            hits = np.asarray(tree.query_ball_point(query[r], np.nextafter(cutoff, np.inf)), dtype=np.intp)
                            diff = loc[hits] - query[r]
                            exact_dist = np.sqrt(np.sum(diff * diff, axis=1))
                            take = np.lexsort((pos[hits], exact_dist))[:kquery]
                            ranked = (exact_dist[take], hits[take])
                            if key is not None:
                                coincident[key] = ranked
                        dist[r], ii[r] = ranked
                for i, dd, jj in zip(q, dist, pos[ii]):
                    order = np.lexsort((jj, dd))
                    found = jj[order][jj[order] != i][:4]
                    near[i, :len(found)] = found
        variance = np.sum(h0*z0*z0)/max(1., h0.sum())

    def features(pos):
        z, h = _tile_residual(st, rows[pos], delta, tiles)
        if kind == 'neighbor':
            num, den = np.zeros_like(z), np.zeros_like(h)
            for nn in near[pos].T:
                s = np.flatnonzero(nn >= 0)
                if not len(s):
                    continue
                zn, hn = _tile_residual(st, rows[nn[s]], delta, tiles)
                common = np.minimum(h[s], hn)
                dis = np.sum(common*(z[s]-zn)**2, axis=1)/np.maximum(1e-12, common.sum(axis=1))
                compatible = ((common > 0.).sum(axis=1) >= 2) & (dis <= max(1e-8, 2.*variance))
                weight = common*compatible[:, None]
                num[s] += weight*zn
                den[s] += weight
            z = np.where(den > 0., .75*z+.25*num/np.maximum(1e-12, den), z)
        return z, h

    z0, h0 = zip(*[features(pos) for pos in chunks(sample, BLOCK//4)])
    center, basis = _spectral_basis(np.vstack(z0), np.vstack(h0), p[sample])
    out = np.empty((len(rows), basis.shape[1]), np.float32)
    good = np.zeros(len(rows), bool)
    for pos in chunks(np.arange(len(rows)), BLOCK//4):
        z, h = features(pos)
        out[pos] = ((z-center)*np.sqrt(h)) @ basis
        good[pos] = (h > 0.).sum(axis=1) >= 2
    return out, good


def _centroid_labels(features, weights, sample, k):
    x = features[sample].astype(np.float64)
    w = weights[sample]
    centers = [x[np.argmax(np.sum((x-np.average(x, axis=0, weights=w))**2, axis=1))]]
    d = np.full(len(x), np.inf)
    while len(centers) < k:
        d = np.minimum(d, np.sum((x-centers[-1])**2, axis=1))
        i = np.argmax(d)
        if d[i] <= 1e-14:
            return None
        centers.append(x[i])
    centers = np.array(centers)
    old = None
    for _ in range(12):
        label = np.argmin(np.sum((x[:, None, :]-centers)**2, axis=2), axis=1)
        if old is not None and np.array_equal(label, old):
            break
        for j in range(k):
            use = label == j
            if not np.any(use):
                return None
            centers[j] = np.average(x[use], axis=0, weights=w[use])
        old = label
    all_labels = np.empty(len(features), np.intp)
    for left in range(0, len(features), BLOCK):
        y = features[left:left+BLOCK]
        all_labels[left:left+len(y)] = np.argmin(np.sum((y[:, None, :]-centers)**2, axis=2), axis=1)
    return all_labels


def _panel_mean(e, delta):
    s = e.sum(axis=1, dtype=np.float64)
    return (e @ delta.T)/np.maximum(s[:, None], 1e-20)


def _hard_state(gamma, support):
    p = moments(gamma)[0]
    j = np.argmax(p, axis=1)
    top = p[np.arange(len(j)), j]
    return np.where(support & (top > .5), j-1, -1)


def _project_panel(valid, delta, fixed):
    av = _panel_mean(valid.ea, delta)
    g = posterior(panel_logits(valid.a, delta, av)+priors(len(delta)), fixed)
    use = ~fixed & active_rows(valid.a)
    label = _hard_state(g, use)
    mv = _panel_mean(valid.ev, delta)
    w = (g[:, 1:].reshape(len(g), len(delta), 4)*(F/(1.+mv[:, :, None]*F))).sum(axis=2)
    return label, mv, w


def _sibling_events(template, link, a_label, valid):
    result = []
    k, b = template.delta.shape
    for a in range(k):
        for c in range(a+1, k):
            da, dc = template.delta[a], template.delta[c]
            ja, jc = template.j[a], template.j[c]
            join = link & (da[:-1] == da[1:]) & (dc[:-1] == dc[1:])
            events = []
            for l, r in runs((ja > 0.) & (jc > 0.) & (np.abs(da-dc) >= .10), join):
                info = np.sum(np.minimum(ja[l:r], jc[l:r]))
                events.append((abs(da[l]-dc[l])*math.sqrt(info), l, r, float(np.sign(da[l]-dc[l]))))
            found = None
            for _, l, r, sign in sorted(events, key=lambda e: (-e[0], e[1], e[2]))[:8]:
                # Bounded scan, using only exposure, never V counts.
                arm_rows = []
                support = []
                for group in (a, c):
                    ii = np.flatnonzero((a_label == group) & valid.eligible)
                    hits = np.zeros(r-l, np.int64)
                    for rr in chunks(ii, BLOCK):
                        hits += ((valid.ea[rr, l:r] > 0.) & (valid.ev[rr, l:r] > 0.)).sum(axis=0)
                    support.append(hits >= 2)
                    arm_rows.append(ii)
                common = support[0] & support[1]
                if common.any():
                    found = (a, c, l, r, sign, common, arm_rows)
                    break
            if found is None:
                return None
            result.append(found)
    return result


def _predictive_gain(valid, delta, mu, weight, domain):
    val, info = 0., 0.
    for rr in chunks(domain, BLOCK):
        use = (valid.ea[rr] > 0.) & (valid.ev[rr] > 0.)
        pred = weight[rr] @ delta - np.sum(weight[rr]*mu[rr], axis=1)[:, None]
        v = valid.v.v[rr]
        val += np.sum(pred*valid.v.x[rr] - .5*v*pred*pred, where=use, dtype=np.float64)
        info += np.sum(v, where=use, dtype=np.float64)
    return val/info if info > 0. else None


def _signed_recurrence(valid, mv, w, events):
    contrasts = []
    for a, c, l, r, sign, common, arm_rows in events:
        est, precision = [], []
        for group, ii in zip((a, c), arm_rows):
            u, j = np.zeros(r-l), np.zeros(r-l)
            for rr in chunks(ii, BLOCK):
                use = common & (valid.ea[rr, l:r] > 0.) & (valid.ev[rr, l:r] > 0.)
                f = w[rr, group, None]
                v = valid.v.v[rr, l:r]
                u += np.sum(f*(valid.v.x[rr, l:r]+v*f*mv[rr, group, None]), axis=0, where=use)
                j += np.sum(v*f*f, axis=0, where=use)
            est.append(np.divide(u, j, out=np.zeros_like(u), where=j > 0.))
            precision.append(j)
        both = np.minimum(*precision)
        contrasts.append(sign*float((both*(est[0]-est[1])).sum())/max(1e-20, both.sum()))
    return min(contrasts, default=0.)


def _selection_trace(data, train, test, screen, proposed, confirmed, fallback, kind):
    if data.s > 1024 or not np.any(data.supplied):
        return
    for stage, (a, b) in (('screen', screen), ('proposed', proposed), ('confirmed', confirmed)):
        out = np.full(data.s, 0 if stage == 'screen' else -1, np.int64)
        if a is not None:
            out[train] = a
        if b is not None:
            out[test] = b
        print('[bioalgo-partition] ' + json.dumps(dict(stage=stage, labels=out.tolist()), allow_nan=False))
    print('[bioalgo-partition-route] ' + json.dumps(dict(proposal=kind, seed_fallback=bool(fallback)), allow_nan=False))


def _spectral_route(data, train, test, cal, probe, kind, allow_fallback=True):
    empty = (None, None)
    screen = (None if probe.screen is None else probe.screen.astype(np.int64), None)
    proposed = confirmed = empty
    eligible = attempts = viable = comparisons = accepts = changed = changed_domain = 0
    margins = []
    winner = None
    if probe.root is not None and probe.screen is not None and probe.st is not None:
        st = probe.st
        valid = probe.valid if probe.valid is not None else validation_stats(data, test, cal)
        fixed = cal.used[train] | ~active_rows(st)
        afixed = cal.used[test] | ~active_rows(valid.a)
        delta = probe.root
        root_train = assign(st, delta, fixed)
        pm, f1, f2 = moments(root_train)
        _, root_mu, root_w = _project_panel(valid, delta, afixed)
        screen = (probe.screen, ~afixed)
        rows = np.flatnonzero(probe.screen & ~fixed & (pm[:, 1] > .5))
        if kind in ('molecular-matched', 'coordinate', 'coordinate-shuffle') and len(rows):
            # Match the carrier population before the capped sample and tile selection.
            _, spatial_ok, _ = _section_geometry(data, train, rows, 'coordinate')
            rows = rows[spatial_ok]
        domain = []
        for rr in chunks(np.flatnonzero(valid.eligible & ~afixed), BLOCK):
            both = ((valid.ea[rr] > 0.) & (valid.ev[rr] > 0.)).any(axis=1)
            domain.extend(rr[both])
        domain = np.asarray(domain, dtype=np.intp)
        if len(rows) >= 6 and len(domain) >= 4:
            sample = np.linspace(0, len(rows)-1, min(2048, len(rows)), dtype=np.intp)
            tiles = _spectral_tiles(st, data, rows[sample])
            if len(tiles) >= 2:
                features, good = _spectral_projection(st, data, train, rows, sample, delta[0], tiles, pm[rows, 1], kind)
                sample = sample[good[sample]]
                fits = []
                eligible = max(0, min(4, min(len(sample), np.count_nonzero(good))//3)-1)
                for k in range(2, 2+eligible):
                    if not features.shape[1]:
                        continue
                    attempts += 1
                    hard = _centroid_labels(features, pm[rows, 1], sample, k)
                    if hard is None or np.any(np.bincount(hard[good], minlength=k) < 3):
                        continue
                    rr, jj = rows[good], hard[good]
                    g1 = np.zeros((len(train), k), np.float32)
                    g2 = np.zeros_like(g1)
                    g1[rr, jj], g2[rr, jj] = f1[rr, 0], f2[rr, 0]
                    u, j = pool(st, g1, g2, rr)
                    fitted = segment(u, j, data.link)
                    tpl = fitted[0] if isinstance(fitted, tuple) else fitted
                    if not np.all(np.any(tpl.j > 0., axis=1)):
                        continue
                    train_gamma = assign(st, tpl.delta, fixed)
                    train_label = _hard_state(train_gamma, ~fixed)
                    if np.any(np.bincount(train_label[train_label >= 0], minlength=k) < 2):
                        continue
                    # Rank across K by discovery mixture likelihood, per identical train domain.
                    d = tpl.delta
                    train_score = 0.
                    for ii in chunks(np.flatnonzero(~fixed), BLOCK):
                        logits = np.broadcast_to(priors(k), (len(ii), 1+4*k)).copy()
                        u1, j1 = st.x[ii].astype(np.float64) @ d.T, st.v[ii].astype(np.float64) @ (d*d).T
                        logits[:, 1:] += (u1[:, :, None]*F-.5*j1[:, :, None]*F**2).reshape(len(ii), -1)
                        train_score += logsumexp(logits, axis=1).sum()
                    if isinstance(fitted, tuple):
                        train_score -= fitted[1]
                    aa, mu, w = _project_panel(valid, tpl.delta, afixed)
                    events = _sibling_events(tpl, data.link, aa, valid)
                    diff = int(np.count_nonzero(train_label[rr] != jj))
                    fits.append((float(train_score), k, tpl, train_label, aa, mu, w, events, len(rr), diff))
                viable = len(fits)
                if fits:
                    first = max(fits, key=lambda f: (f[0], -f[1]))
                    proposed = first[3:5]
                pending = [f for f in fits if f[7] is not None]
                # The complete candidate bank, event directions, A predictions and common
                # scoring domain are now frozen.  Only here consume held-out V evidence.
                if pending:
                    root_score = _predictive_gain(valid, delta, root_mu, root_w, domain)
                    best = -np.inf
                    for _, k, tpl, tl, al, mu, w, events, size, diff in pending:
                        score = _predictive_gain(valid, tpl.delta, mu, w, domain)
                        if score is None or root_score is None:
                            continue
                        comparisons += 1
                        margin = min(score, score-root_score)
                        margins.append(float(margin))
                        recurrence = _signed_recurrence(valid, mu, w, events)
                        if margin > 1e-12 and recurrence > .05:
                            accepts += 1
                            if margin > best + 1e-12:
                                best, winner, confirmed = margin, tpl, (tl, al)
                                changed_domain, changed = size, diff
    record('branch_coverage', 11, eligible=int(eligible > 0), selected=int(attempts > 0))
    record('intervention', 11, eligible=eligible, selected=attempts, changed=0)
    record('intervention', 12, eligible=attempts, selected=viable, changed=0)
    record('intervention', 13, eligible=viable, selected=comparisons, changed=0, threshold=0., **summary(margins))
    record('intervention', 14, eligible=comparisons, selected=accepts, changed=0)
    record('intervention', 15, eligible=changed_domain, selected=changed_domain, changed=changed)
    record('branch_coverage', 16, eligible=int(allow_fallback), selected=int(allow_fallback and winner is None))
    return winner, screen, proposed, confirmed


def select(data, train, test, cal, desc, options, audit):
    kind = getattr(options, 'proposal', 'molecular')
    supplied = bool(np.any(data.supplied))
    empty = (None, None)
    screen = proposed = confirmed = empty
    if supplied and kind != 'seed':
        probe = _Discovery(len(train), data.b)
        if np.any(cal.used & data.supplied) and len(train) >= 6 and len(test) >= 4 and data.b >= 2:
            token = _DISCOVERY.set(probe)
            try:
                seed_select(data, train, test, cal, desc, options, audit)
            except _DiscoveryReady:
                pass
            finally:
                _DISCOVERY.reset(token)
        winner, screen, proposed, confirmed = _spectral_route(data, train, test, cal, probe, kind)
        del probe
        if winner is not None:
            _selection_trace(data, train, test, screen, proposed, confirmed, False, kind)
            return winner
        # Discard only provisional selection diagnostics before exact fallback.
        for name in ('attempts', 'viable', 'updates', 'split', 'selected', 'confirmed'):
            setattr(audit, name, 0)
        for name in ('gains', 'signed_events', 'soft_sizes', 'recurrences'):
            getattr(audit, name).clear()
    if not supplied or data.s > 1024:
        return seed_select(data, train, test, cal, desc, options, audit)
    probe = _Discovery(len(train), data.b, trace_only=True)
    token = _DISCOVERY.set(probe)
    try:
        result = seed_select(data, train, test, cal, desc, options, audit)
    finally:
        _DISCOVERY.reset(token)
    tt = probe.screen if screen[0] is None else screen[0]
    aa = screen[1]
    if aa is None and probe.valid is not None:
        aa = ~cal.used[test] & active_rows(probe.valid.a)
    if kind == 'seed' and probe.st is not None and probe.valid is not None:
        st, valid = probe.st, probe.valid
        fixed = cal.used[train] | ~active_rows(st)
        fixed_a = ~aa
        if probe.root is not None:
            al, _, _ = _project_panel(valid, probe.root, fixed_a)
            proposed = (_hard_state(assign(st, probe.root, fixed), ~fixed), al)
        if result is not None:
            al, _, _ = _project_panel(valid, result.delta, fixed_a)
            confirmed = (_hard_state(assign(st, result.delta, fixed), ~fixed), al)
    # On fallback keep the spectral stages, not the seed winner's partition.
    # Only the shared pre-selection screen may come from the exact seed run.
    _selection_trace(data, train, test, (tt, aa), proposed, confirmed, kind != 'seed', kind)
    return result


def seed_select(data, train, test, cal, desc, options, audit):
    st = full_stats(data, train, cal)
    feat = readout(st, data.link, no_shrinkage=options.no_shrinkage)
    seeds = eligible_seeds(data, train, feat, cal.used)
    discovery = seeds[:2048] if options.partition != 'refit' else seeds
    cap = min(4, data.b//4, seeds.size//3)
    if not cap or not test.size:
        return None
    val = validation_stats(data, test, cal)
    if not val.eligible.any():
        return None
    vfeat = readout(val.a, data.link, no_shrinkage=options.no_shrinkage)
    vfeat[~val.eligible] = np.nan
    donors = shuffle_donors(data, desc, options.mode, audit, train, test)
    graph = spatial_graph(data, train, feat, train, feat, desc, options.mode, audit, donors)
    vgraph = spatial_graph(data, train, feat, test, vfeat, desc, options.mode, audit, donors)
    del donors
    disable_rna = options.mode in ('no-rna-logits', 'geometry-only')
    supported = active_rows(st)
    fixed = ~supported | cal.used[train]
    use_ward = options.partition == 'ward'
    if use_ward:
        z = ward_tree(feat, discovery)
    else:
        sequences = seed_sequences(feat, discovery, cap)
    del vfeat
    accepted = previous = None
    best_prediction = 0.
    for k in range(1, cap+1):
        best = None
        if use_ward:
            best, changed = ward_fit(z, k, feat, discovery, seeds, st, fixed, graph, data.link, disable_rna)
            audit.attempts += 1
            audit.viable += int(best is not None)
            audit.updates += int(changed)
        else:
            for seq in sequences:
                delta = np.exp2(filled(feat, seq[:k]))-1.
                fit, changed = fit_start(st, delta, seeds, fixed, supported, graph, data.link, disable_rna)
                audit.attempts += 1
                audit.viable += int(fit is not None)
                audit.updates += int(changed)
                if fit is not None and (best is None or fit.score > best.score):
                    best = fit
        if best is None:
            break
        audit.split += 1
        score, p = validation_score(val, best, vgraph, disable_rna)
        event = choose_event(best.template, previous.template if previous is not None else None)
        signed = recurrent(val, p, event)
        gain = score-best_prediction if score is not None else None
        if gain is not None:
            audit.gains.append(gain)
        if event is not None:
            extra, other, _, _, contrast = event
            soft = moments(best.gamma)[0][:, 1:].sum(axis=0, dtype=np.float64)
            audit.signed_events.append(contrast)
            audit.soft_sizes.append(float(soft[extra] if other is None else min(soft[extra], soft[other])))
        if signed is not None:
            audit.recurrences.append(signed)
        confirm = signed is not None and signed > .05
        audit.confirmed += int(confirm)
        previous = best
        if confirm and gain is not None and gain > .01:
            accepted, best_prediction = best, score
            audit.selected += 1
        elif k >= 2:
            break
    return accepted.template if accepted is not None else None


def terminal_log_priors():
    pre = 3.**(-np.abs(np.arange(9, dtype=np.float64)-2.))
    pre /= pre.sum()
    c, a = np.arange(17), np.arange(9)
    post = 3.**(-np.abs(c[None, None, :]-(1+np.arange(2))[:, None, None]*a[None, :, None]))
    post /= post.sum(axis=2, keepdims=True)
    return np.log(np.sum(post*pre[None, :, None], axis=1))


def history_probability(segments, fraction, collapse):
    _, inv, cnt = np.unique([s[0] for s in segments], return_inverse=True, return_counts=True)
    log_prior = terminal_log_priors()
    if collapse:
        log_prior[1] = log_prior[0]
    means = np.log2(np.maximum(.05, np.arange(17)[None, :]/np.exp2(np.arange(25)[:, None]/8.)))
    acc = np.zeros((2, 2, 25), np.float64)
    for i, (_, ell, variance) in enumerate(segments):
        error = (ell-means)**2
        for n, nu in enumerate((.12, .25)):
            a = log_prior[:, None, :] - error[None, :, :]/(2.*(variance+nu**2))
            acc[n] += logsumexp(a, axis=2)/cnt[inv[i]]
    likelihood = logsumexp(acc, axis=2)-math.log(25.)
    return float(.5 + fraction*(np.mean(expit(likelihood[:, 1]-likelihood[:, 0]))-.5))


def history(data, cal, rows, st, tpl, group, assigned, g1, g2, collapse):
    members = np.flatnonzero(assigned)
    den = np.zeros(data.b, bool)
    for rr in chunks(members, BLOCK):
        den |= (st.v[rr] > 0).any(axis=0)
    denominator = int(den.sum())
    refs = np.flatnonzero(cal.used[rows] & (data.depth[rows] > 0))
    if not denominator or refs.size < 2:
        return math.nan, (0. if denominator else None), 0, denominator
    ref_count = np.zeros(data.b, dtype=np.int64)
    for rr in chunks(refs, BLOCK):
        ref_count += np.count_nonzero(st.v[rr] > 0, axis=0)
    u, j = pool(st, g1[:, group:group+1], g2[:, group:group+1], members)
    u, j = u[0], j[0]
    valid = den & (j > 0) & (ref_count >= 2)
    evidence = []
    altered = set()
    numerator = 0
    for l, h in tpl.parts[group]:
        for a, b in runs(valid[l:h], data.link[l:h-1]):
            lo, hi = a+l, b+l
            prec = float(j[lo:hi].sum())
            if prec < 4.:
                continue
            raw = 1.+float(u[lo:hi].sum())/prec
            if not .25 <= raw <= 4.:
                continue
            ell = math.log2(raw)
            variance = 1./(prec*(raw*math.log(2.))**2)
            chrom = data.chrom[lo]
            evidence.append((chrom, ell, variance))
            numerator += int(hi-lo)
            if abs(ell) > max(.15, 1.5*math.sqrt(variance)):
                altered.add(chrom)
    f = numerator/denominator
    if len(evidence) < 3 or len({e[0] for e in evidence}) < 2:
        p = math.nan
    elif len(altered) < 2:
        p = .5
    else:
        p = history_probability(evidence, f, collapse)
    return p, f, numerator, denominator


def finalize(data, cal, template, desc, options, audit):
    rows = data.order
    st = full_stats(data, rows, cal)
    k = 0 if template is None else len(template.delta)
    lab = np.full(data.s, -1, np.int32)
    scores, fractions = [], []
    count = [0, 0]
    if k:
        feat = readout(st, data.link, no_shrinkage=options.no_shrinkage)
        disable_rna = options.mode in ('no-rna-logits', 'geometry-only')
        supported = active_rows(st)
        fixed = ~supported | cal.used[rows]
        if options.partition != 'ward':
            donors = shuffle_donors(data, desc, options.mode, audit, rows)
            graph = spatial_graph(data, rows, feat, rows, feat, desc, options.mode, audit, donors)
            del donors
            seeds = eligible_seeds(data, rows, feat, cal.used)
            audit.full_attempts = 1
            fit, changed = fit_start(st, template.delta, seeds, fixed, supported, graph, data.link, disable_rna)
            audit.full_updates = int(changed)
        else:
            fit = None
        del feat
        if fit is None:
            gamma = assign(st, template.delta, fixed, disable_rna=disable_rna)
        else:
            audit.full_viable = 1
            template, gamma = fit.template, fit.gamma
        p, g1, g2 = moments(gamma)
        del gamma
        winner = np.argmax(p, axis=1)
        win_p = p[np.arange(data.s), winner]
        runner = np.partition(p, -2, axis=1)[:, -2]
        fit_fraction = factor(g1[np.arange(data.s), np.maximum(winner-1, 0)].astype(np.float64), win_p.astype(np.float64))
        can_label = (winner > 0) & (win_p >= .55) & (win_p-runner >= .10) & (fit_fraction >= .50) & ~fixed
        groups = list(dict.fromkeys((winner[can_label]-1).tolist()))
        for cid, group in enumerate(groups):
            taken = can_label & (winner == group+1)
            lab[rows[taken]] = cid
            prob, frac, num, den = history(data, cal, rows, st, template, group, taken, g1, g2, options.collapsed_history)
            scores.append(prob)
            if frac is not None:
                fractions.append(frac)
            count[0] += num
            count[1] += den
        cna = final_cna_readout(st, data.link, template.delta, g1, options.no_shrinkage)
    else:
        cna = final_cna_readout(st, data.link, no_shrinkage=options.no_shrinkage)
    del st
    identity = np.array_equal(rows, np.arange(data.s))
    if not identity:
        restored = np.empty_like(cna)
        restored[rows] = cna
        cna = restored
    call = np.isfinite(cna)
    scores = np.array(scores, dtype=np.float64)
    audit.emit(cal, lab, k, scores, fractions, count)
    # Export policy only: do not feed archive-wide flag availability into fitting.
    reported_refs = (cal.used & data.supplied) if np.any(data.supplied) else cal.used
    return dict(relative_cna=cna, callable_mask=call, clone_labels=lab, wgd_clone_ids=np.arange(scores.size, dtype=np.int32),
                wgd_score=scores, normal_reference_mask=reported_refs)


def predict(archive, options):
    data = Data(archive)
    audit = Audit()
    hold = np.zeros(data.s, bool)
    hold[data.order[2::3]] = True
    hold[data.supplied] = False
    train, test = data.order[~hold[data.order]], data.order[hold[data.order]]
    disable_split = not np.any(data.depth[train] > 0)
    if disable_split:
        train = data.order
    cal = calibrate(data, train, options.no_shrinkage)
    desc = descriptors(archive, data, options.mode, audit)
    if disable_split and np.any(data.supplied):
        kind = getattr(options, 'proposal', 'molecular')
        if kind != 'seed':
            _spectral_route(data, train, test, cal, _Discovery(len(train), data.b), kind, allow_fallback=False)
        _selection_trace(data, train, test, (None, None), (None, None), (None, None), False, kind)
    template = None if disable_split else select(data, train, test, cal, desc, options, audit)
    return finalize(data, cal, template, desc, options, audit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--mode', choices=('aligned', 'rna', 'space', 'shuffle', 'encoder', 'encoder-shuffle', 'no-rna-logits', 'geometry-only'), default='aligned')
    parser.add_argument('--partition', choices=('refit', 'refit-matched', 'ward'), default='refit')
    parser.add_argument('--proposal', choices=('molecular', 'molecular-matched', 'neighbor', 'coordinate', 'coordinate-shuffle', 'seed'), default='molecular')
    parser.add_argument('--no-shrinkage', action='store_true')
    parser.add_argument('--collapsed-history', action='store_true')
    options = parser.parse_args()
    with np.load(options.input, allow_pickle=False) as archive:
        outputs = predict(archive, options)
    with open(options.output, 'wb') as stream:
        np.savez_compressed(stream, **outputs)


if __name__ == '__main__':
    main()
