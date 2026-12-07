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
        # Panel selectors are keys on the canonical host-bin tile mapping.
        self.a, self.v = 'A', 'V'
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


def select(data, train, test, cal, desc, options, audit):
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


def finalize(data, cal, template, desc, options, audit, component_labels=None):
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
            if component_labels is not None:
                component_labels[group] = cid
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


# Discovery-only sibling selector. All indices below are canonical host bins.
@dataclass
class SplitWindow:
    parent: int
    lo: int
    hi: int
    contrast: np.ndarray
    left: float
    right: float


@dataclass
class SplitLook:
    window: SplitWindow
    template: Template
    route0: np.ndarray
    route1: np.ndarray
    a_ok: np.ndarray


def discovery_a(data, rows, cal, keep_panels=False):
    n = len(rows)
    x = np.empty((n, data.b), np.float32)
    v = np.empty_like(x)
    counts = np.empty((n, data.b), np.float32) if keep_panels else None
    mass = np.empty_like(counts) if keep_panels else None
    exposure = np.empty_like(x)
    for start in range(0, n, ROW):
        sl = slice(start, start+ROW)
        y, m = aggregate(data, rows[sl], cal.q, data.a)
        e = factor(y.sum(axis=1, dtype=np.float64), m.sum(axis=1, dtype=np.float64))[:, None]*m
        x[sl], v[sl] = statistics(y, e, cal.t)
        exposure[sl] = e
        if keep_panels:
            counts[sl], mass[sl] = y, m
    return Stats(x, v), exposure, counts, mass


def split_prefix(a):
    out = np.zeros((a.shape[0], a.shape[1]+1), np.float64)
    np.cumsum(a, axis=1, dtype=np.float64, out=out[:, 1:])
    return out


def split_contrasts(pref, lo, hi):
    obs, mass, weighted, score, info = pref
    def span(z, l, h):
        return z[:, h]-z[:, l]
    l, h = lo-1, hi+1
    j = info[:, -1, None]-span(info, l, h)
    u = score[:, -1, None]-span(score, l, h)
    f = np.clip(np.divide(u, j, out=np.zeros_like(u), where=j > 1.e-8), 0., 1.)
    c, n = span(obs, lo, hi), span(obs, l, h)
    a = span(mass, lo, hi)+f*span(weighted, lo, hi)
    b = span(mass, l, h)+f*span(weighted, l, h)
    p = np.divide(a, b, out=np.zeros_like(a), where=b > 0.)
    ok = ((j > 1.e-8) & (n > 0) & (p > 1.e-6) & (p < 1.-1.e-6)
          & (span(mass, lo, hi) > 0) & (span(mass, l, lo) > 0) & (span(mass, hi, h) > 0))
    z = np.full_like(p, np.nan)
    np.divide(c-n*p, np.sqrt(np.maximum(n*p*(1.-p), 0.)), out=z, where=ok)
    return z


def split_windows(link, b, width):
    # Use edges between successive bins, never interval intersection of genomic bounds.
    edge = np.asarray(link, dtype=bool)
    if edge.size == b:
        edge = edge[1:]
    left = np.arange(1, b-width, dtype=int)
    broken = np.r_[0, np.cumsum(~edge, dtype=np.int64)]
    return left[(broken[left+width]-broken[left-1]) == 0]


def nominate_siblings(st, counts, mass, fit, fixed, link):
    prob = moments(fit.gamma)[0]
    winner = np.argmax(prob, axis=1)
    b = st.x.shape[1]
    windows = [(w, split_windows(link, b, w)) for w in (2, 4, 8, 16)]
    best, rank = None, 0.
    for parent, d in enumerate(fit.template.delta):
        rows = np.flatnonzero(~fixed & (winner == parent+1) & (prob[:, parent+1] >= .5))
        if rows.size < 6:
            continue
        tables = [np.zeros((6, len(los)), np.float64) for _, los in windows]
        def prefix(rr):
            return (split_prefix(counts[rr]), split_prefix(mass[rr]), split_prefix(mass[rr]*d),
                    split_prefix(st.x[rr]*d), split_prefix(st.v[rr]*d*d))
        for rr in chunks(rows, BLOCK):
            pref = prefix(rr)
            weight = prob[rr, parent+1, None]
            for (width, los), table in zip(windows, tables):
                for k in range(0, len(los), BLOCK):
                    sl = slice(k, k+BLOCK)
                    z = split_contrasts(pref, los[sl], los[sl]+width)
                    for i, hit in enumerate((z <= -.67, z >= .67)):
                        table[3*i, sl] += hit.sum(axis=0)
                        table[3*i+1, sl] += np.sum(weight*hit, axis=0)
                        table[3*i+2, sl] += np.sum(weight*np.where(hit, np.clip(z, -8., 8.), 0.), axis=0)
        for (width, los), table in zip(windows, tables):
            nl, wl, zl, nh, wh, zh = table
            left = zl/np.maximum(wl, 1.e-12)
            right = zh/np.maximum(wh, 1.e-12)
            value = (right-left)*np.sqrt(np.minimum(wl, wh)/prob[rows, parent+1].sum())
            value[(nl < 3) | (nh < 3)] = 0.
            if value.size and (m := int(np.argmax(value))) >= 0 and value[m] > rank:
                rank = float(value[m])
                best = (parent, int(los[m]), int(los[m]+width), float(left[m]), float(right[m]))
    if best is None:
        return None
    parent, lo, hi, left, right = best
    d = fit.template.delta[parent]
    z = np.full(len(fixed), np.nan, np.float64)
    rows = np.flatnonzero(~fixed & (winner == parent+1) & (prob[:, parent+1] >= .5))
    for rr in chunks(rows, BLOCK):
        pref = (split_prefix(counts[rr]), split_prefix(mass[rr]), split_prefix(mass[rr]*d),
                split_prefix(st.x[rr]*d), split_prefix(st.v[rr]*d*d))
        z[rr] = split_contrasts(pref, np.array([lo]), np.array([hi]))[:, 0]
    return SplitWindow(parent, lo, hi, z, left, right)


def split_graph_edges(graph):
    # Graph is a dataclass with integer donor slots and floating edge weights.
    arrays = tuple(v for v in vars(graph).values() if isinstance(v, np.ndarray) and v.ndim == 2)
    ids = next(v for v in arrays if np.issubdtype(v.dtype, np.integer))
    weights = next(v for v in arrays if np.issubdtype(v.dtype, np.floating) and v.shape == ids.shape)
    return ids, weights


def split_weights(win, graph):
    z = win.contrast
    eligible = np.isfinite(z)
    smooth = z.copy()
    if graph is not None and eligible.any():
        ids, weights = split_graph_edges(graph)
        ids = np.maximum(ids, 0)
        support = eligible[ids]
        w = weights*support
        denom = w.sum(axis=1)
        weighted = np.sum(w*np.where(support, z[ids], 0.), axis=1)
        ok = eligible & (denom > 0.)
        smooth[ok] = .75*z[ok]+.25*weighted[ok]/denom[ok]
    mid = .5*(win.left+win.right)
    scale = max(.75, .5*(win.right-win.left))
    w = np.full(z.shape, .5, np.float64)
    w[eligible] = expit(np.clip((smooth[eligible]-mid)/scale, -12., 12.))
    return w


def coordinate_split_weights(data, rows, eligible):
    # Molecular nomination supplies only the matched boolean eligibility mask.
    weights = np.full(len(rows), .5, np.float64)
    valid = eligible & data.spatial[rows]
    section = data.sections[rows]
    selected = 0
    for sec in np.unique(section[valid]):
        idx = np.flatnonzero(valid & (section == sec))
        if idx.size < 2:
            continue
        xy = data.xy[rows[idx]]
        qu = np.quantile(xy, [.25, .5, .75], axis=0)
        span = qu[2]-qu[0]
        axis = int(np.argmax(span))
        if span[axis] <= 0.:
            continue
        z = (xy[:, axis]-qu[1, axis])/span[axis]
        weights[idx] = expit(np.clip(2.*z, -12., 12.))
        selected += int(idx.size)
    return weights, selected


def split_post(st, ea, template, graph, donors, fixed=None):
    delta = template.delta
    k = len(delta)
    center = np.empty((len(st.x), k), np.float64)
    for l in range(0, len(center), BLOCK):
        sl = slice(l, l+BLOCK)
        e = ea[sl].astype(np.float64)
        center[sl] = factor(e @ delta.T, e.sum(axis=1)[:, None])
    logits = panel_logits(st, delta, center)+priors(k)
    if graph is not None:
        message = graph.logits(moments(donors)[0])
        logits[:, 0] += message[:, 0]
        logits[:, 1:].reshape(-1, k, 4)[:] += message[:, 1:, None]
    gamma = np.exp(logits-logsumexp(logits, axis=1, keepdims=True)).astype(np.float32)
    if fixed is not None:
        gamma[fixed] = 0.
        gamma[fixed, 0] = 1.
    return gamma


def fit_siblings(st, ea, fit, win, w, fixed, graph, link):
    n, states = fit.gamma.shape
    p = 1+4*win.parent
    gamma = np.empty((n, states+4), np.float32)
    gamma[:, :states] = fit.gamma
    gamma[:, p:p+4] = fit.gamma[:, p:p+4]*(1.-w[:, None])
    gamma[:, states:] = fit.gamma[:, p:p+4]*w[:, None]
    _, f1, f2 = moments(gamma)
    u, j = pool(st, f1, f2)
    tpl, _ = segment(u, j, link)
    if tpl is None:
        return None
    paired = split_post(st, ea, tpl, graph, gamma, fixed)
    if not np.all(np.sum(moments(paired)[0][:, [win.parent+1, len(tpl.delta)]], axis=0) >= 3.):
        return None
    return Fit(tpl, paired, 0.)


def sibling_routes(query, qe, fixed, graph, before, after, win):
    parent = win.parent
    lo, hi = win.lo, win.hi
    g0 = split_post(query, qe, before.template, graph, before.gamma, fixed)
    g1 = split_post(query, qe, after.template, graph, after.gamma, fixed)
    p0 = moments(g0)[0]
    ok = (~fixed & (np.argmax(p0, axis=1) == parent+1) & (p0[:, parent+1] >= .5)
          & (qe[:, lo:hi].sum(axis=1) > 0) & (qe[:, lo-1] > 0) & (qe[:, hi] > 0))
    return SplitLook(win, after.template, g0[:, 1+4*parent:5+4*parent].copy(),
                     np.column_stack((g1[:, 1+4*parent:5+4*parent], g1[:, -4:])), ok)


def sibling_logscore(y, n, m, delta, route, width):
    # m spans left flank, interval, right flank; delta has matching host bins.
    base = m.sum(axis=1)
    ev = m[:, 1:1+width].sum(axis=1)
    union = m @ delta.T
    interval = m[:, 1:1+width] @ delta[:, 1:1+width].T
    p = ((ev[:, None, None]+interval[:, :, None]*F) /
         (base[:, None, None]+union[:, :, None]*F))
    p = np.clip(p.reshape(len(y), -1), 1.e-12, 1.-1.e-12)
    lw = np.full_like(route, -np.inf, dtype=np.float64)
    np.log(route, out=lw, where=route > 0.)
    lw -= logsumexp(lw, axis=1, keepdims=True)
    return logsumexp(lw + xlogy(y[:, None], p) + xlogy((n-y)[:, None], 1.-p), axis=1)


def sibling_blocks(data, rows):
    # Compact rectangular blocks within section; unknown-coordinate rows share a block.
    section = data.sections[rows]
    xy = data.xy[rows]
    valid = data.spatial[rows]
    block = np.zeros(len(rows), np.int64)
    for i, name in enumerate(np.unique(section)):
        here = np.flatnonzero(section == name)
        r = here[valid[here]]
        block[here] = 17*i+16
        if r.size:
            xy0 = xy[r]
            q = np.quantile(xy0, [.25, .5, .75], axis=0)
            a = np.searchsorted(q[:, 0], xy0[:, 0], side='right')
            b = np.searchsorted(q[:, 1], xy0[:, 1], side='right')
            block[r] = 17*i+4*a+b
    return block


def score_sibling_looks(data, rows, cal, predecessor, looks, report):
    from scipy.stats import t as student_t
    block = sibling_blocks(data, rows)
    totals = [np.zeros((2, block.max()+1), np.float64) for _ in looks]
    siblings = np.zeros((len(looks), 2), int)
    scored = np.zeros(len(looks), int)
    for start in range(0, len(rows), ROW):
        sl = slice(start, start+ROW)
        yv, mv = aggregate(data, rows[sl], cal.q, data.v)
        before = predecessor
        for i, look in enumerate(looks):
            w = look.window
            lo, hi, p = w.lo, w.hi, w.parent
            m = mv[:, lo-1:hi+1]
            ym = yv[:, lo-1:hi+1]
            ok = (look.a_ok[sl] & (m[:, 0] > 0.) & (m[:, -1] > 0.) & (m[:, 1:-1].sum(axis=1) > 0.)
                  & (look.route1[sl].sum(axis=1) > 0.))
            report['common'] += int(ok.sum())
            n = ym.sum(axis=1, dtype=np.float64)
            ix = np.flatnonzero(ok & (n > 0))
            before_delta = before.delta[p:p+1, lo-1:hi+1]
            before = look.template
            if not ix.size:
                continue
            y = ym[ix, 1:-1].sum(axis=1, dtype=np.float64)
            r0, r1 = look.route0[sl][ix], look.route1[sl][ix]
            d = look.template.delta[[p, len(look.template.delta)-1], lo-1:hi+1]
            gain = sibling_logscore(y, n[ix], m[ix], d, r1, hi-lo)-sibling_logscore(y, n[ix], m[ix], before_delta, r0, hi-lo)
            alpha = r1[:, :4].sum(axis=1)/r1.sum(axis=1)
            siblings[i] += [np.count_nonzero(alpha >= .6), np.count_nonzero(alpha <= .4)]
            scored[i] += len(ix)
            totals[i][0] += np.bincount(block[sl][ix], weights=gain, minlength=totals[i].shape[1])
            totals[i][1] += np.bincount(block[sl][ix], minlength=totals[i].shape[1])
    selected = predecessor
    prefix = True
    for i, look in enumerate(looks):
        n = int(scored[i])
        report['scored'] += n
        report['evidence_siblings'] += int(np.count_nonzero(siblings[i] >= 3))
        if n == 0:
            prefix = False
            continue
        report['comparisons'] += 1
        gain, size = totals[i][:, totals[i][1] > 0]
        avg = float(gain.sum()/n)
        report['margins'].append(avg)
        report['positive'] += int(avg > 0.)
        g = len(gain)
        se = (math.sqrt(g/(g-1)*float(np.sum((gain-avg*size)**2)))/n if g >= 4 else math.inf)
        passed = (np.all(siblings[i] >= 3) and avg > 0. and g >= 4
                  and avg > float(student_t.ppf(1.-.05/3., g-1))*se)
        prefix = prefix and passed
        if prefix:
            selected = look.template
            report['increments'] += 1
    return selected


def section_discovery(data, train):
    inner = np.zeros(len(train), bool)
    section = data.sections[train]
    for key in np.unique(section):
        rr = np.flatnonzero((section == key) & ~data.supplied[train])
        inner[rr[2::3]] = True
    return train[~inner], train[inner]


def select_siblings(data, discovery, inner, outer, cal, desc, options, audit, report):
    if not np.any(data.depth[discovery] > 0) or not inner.size:
        return None
    st, ea, ca, ma = discovery_a(data, discovery, cal, keep_panels=True)
    feat = readout(st, data.link, no_shrinkage=options.no_shrinkage)
    seeds = eligible_seeds(data, discovery, feat, cal.used)
    if seeds.size < 3 or data.b < 4:
        return None
    supported = active_rows(st)
    fixed = ~supported | cal.used[discovery]
    graph = spatial_graph(data, discovery, feat, discovery, feat, desc, 'aligned', audit, None)
    best = None
    for seq in itertools.islice(seed_sequences(feat, seeds, 1), 8):
        d = np.exp2(filled(feat, seq[:1]))-1.
        fit, changed = fit_start(st, d, seeds, fixed, supported, graph, data.link, False)
        audit.attempts += 1
        audit.viable += int(fit is not None)
        audit.updates += int(changed)
        if fit is not None and (best is None or fit.score > best.score):
            best = fit
    if best is None:
        return None
    val = validation_stats(data, inner, cal)
    vf = readout(val.a, data.link, no_shrinkage=options.no_shrinkage)
    vf[~val.eligible] = np.nan
    igraph = spatial_graph(data, discovery, feat, inner, vf, desc, 'aligned', audit, None)
    score, prob = validation_score(val, best, igraph, False)
    signed = recurrent(val, prob, choose_event(best.template, None))
    del val, vf, igraph, prob
    if score is None or signed is None or score <= .01 or signed <= .05:
        return None
    report['inner'] = 1
    predecessor = best.template
    if options.split_arm == 'unsplit' or not outer.size:
        return predecessor
    qa, qe, _, _ = discovery_a(data, outer, cal)
    qfixed = ~active_rows(qa) | cal.used[outer]
    qf = readout(qa, data.link, no_shrinkage=options.no_shrinkage)
    qf[qfixed] = np.nan
    qgraph = spatial_graph(data, discovery, feat, outer, qf, desc, 'aligned', audit, None)
    del qf
    looks = []
    for rung in range(1, 4):
        nom = nominate_siblings(st, ca, ma, best, fixed, data.link)
        if nom is None:
            break
        report['nominated'] += 1
        arm = options.split_arm if rung == options.control_rung else 'aligned'
        good = np.isfinite(nom.contrast)
        if arm == 'coordinate':
            w, selected = coordinate_split_weights(data, discovery, good)
            diff = np.abs(w-.5)
            report['coordinate_eligible'] += int(good.sum())
            report['coordinate_selected'] += selected
            report['coordinate_changed'] += int(np.count_nonzero(diff > 1.e-10))
            report['coordinate_abs_change'] += float(diff.sum())
        else:
            branch = graph
            if arm == 'molecular':
                branch = None
            elif arm in ('withheld', 'shuffled-coordinate'):
                from copy import copy
                src = data
                if arm == 'shuffled-coordinate':
                    src = copy(data)
                    src.xy = data.xy.copy()
                    rng = np.random.default_rng(2281)
                    for sec in np.unique(data.sections[discovery]):
                        rr = discovery[(data.sections[discovery] == sec) & data.spatial[discovery]]
                        src.xy[rr] = data.xy[rng.permutation(rr)]
                # Shuffle geometry without detaching H&E descriptors from RNA rows.
                split_desc = desc if arm == 'shuffled-coordinate' else None
                branch = spatial_graph(src, discovery, feat, discovery, feat, split_desc,
                                       'aligned', audit, None)
            w = split_weights(nom, branch)
            own = split_weights(nom, None)
            diff = np.abs(w-own)
            report['weighted_rows'] += int(good.sum())
            report['changed_rows'] += int(np.count_nonzero(good & (diff > 1.e-10)))
            report['abs_weight_change'] += float(diff.sum())
        if arm == 'withheld':
            report['image_rows'] += int(good.sum())
            report['image_changed'] += int(np.count_nonzero(good & (np.abs(w-split_weights(nom, graph)) > 1.e-10)))
        report['attempted'] += 1
        nxt = fit_siblings(st, ea, best, nom, w, fixed, graph, data.link)
        if nxt is not None:
            # The original child keeps the parent slot; its sibling is appended.
            report['provisional_pairs'].append((nom.parent, len(nxt.template.delta)-1))
        if nxt is None:
            break
        look = sibling_routes(qa, qe, qfixed, qgraph, best, nxt, nom)
        report['a_support'] += int(look.a_ok.sum())
        # Avoid retaining the rowwise discovery contrast past nomination and splitting.
        nom.contrast = np.empty(0, dtype=np.float64)
        looks.append(look)
        best = nxt
        if arm != 'aligned':
            break
    del st, ea, ca, ma, qa, qe, feat, best, graph, qgraph
    if not looks:
        return predecessor
    return score_sibling_looks(data, outer, cal, predecessor, looks, report)


def experimental_prediction(archive, data, options, audit, train, outer):
    discovery, inner = section_discovery(data, train)
    cal = calibrate(data, discovery, options.no_shrinkage)
    desc = descriptors(archive, data, options.mode, audit)
    report = {key: 0 for key in ('inner', 'nominated', 'attempted', 'a_support', 'common', 'scored',
                                    'comparisons', 'positive', 'increments', 'evidence_siblings',
                                    'weighted_rows', 'changed_rows', 'abs_weight_change', 'image_rows', 'image_changed')}
    report['margins'] = []
    report['provisional_pairs'] = []
    report.update(coordinate_eligible=0, coordinate_selected=0, coordinate_changed=0, coordinate_abs_change=0.)
    tpl = select_siblings(data, discovery, inner, outer, cal, desc, options, audit, report)
    pairs = report.pop('provisional_pairs')
    accepted_pairs = pairs[:report['increments']]
    component_labels = {}
    outputs = finalize(data, cal, tpl, desc, options, audit, component_labels=component_labels)
    assigned = {int(cid) for cid in np.unique(outputs['clone_labels']) if cid >= 0}
    surviving = sum(component_labels.get(a) in assigned and component_labels.get(b) in assigned
                    for a, b in accepted_pairs)
    report['final_both_siblings'] = int(surviving)
    record('intervention', 24, eligible=len(accepted_pairs), selected=int(surviving), changed=0)
    if options.split_arm == 'coordinate':
        nc = report['coordinate_eligible']
        record('intervention', 23, eligible=nc, selected=report['coordinate_selected'],
               changed=report['coordinate_changed'],
               mean_absolute_change=report['coordinate_abs_change']/nc if nc else 0.)
    n = report['weighted_rows']
    record('intervention', 20, eligible=n, selected=n, changed=report['changed_rows'],
           mean_absolute_change=report['abs_weight_change']/n if n else 0.)
    record('intervention', 21, eligible=report['common'], selected=report['scored'], changed=0,
           **summary(report.pop('margins')))
    if options.split_arm == 'withheld':
        record('intervention', 22, eligible=report['image_rows'], selected=report['image_rows'], changed=report['image_changed'])
    print('[sibling-selection] '+json.dumps(report, allow_nan=False))
    return outputs


def predict(archive, options):
    data = Data(archive)
    audit = Audit()
    hold = np.zeros(data.s, bool)
    hold[data.order[2::3]] = True
    hold[data.supplied] = False
    train, test = data.order[~hold[data.order]], data.order[hold[data.order]]
    if getattr(options, 'selector', 'sibling') == 'sibling' and options.partition == 'refit':
        return experimental_prediction(archive, data, options, audit, train, test)
    disable_split = not np.any(data.depth[train] > 0)
    if disable_split:
        train = data.order
    cal = calibrate(data, train, options.no_shrinkage)
    desc = descriptors(archive, data, options.mode, audit)
    template = None if disable_split else select(data, train, test, cal, desc, options, audit)
    return finalize(data, cal, template, desc, options, audit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--mode', choices=('aligned', 'rna', 'space', 'shuffle', 'encoder', 'encoder-shuffle', 'no-rna-logits', 'geometry-only'), default='aligned')
    parser.add_argument('--partition', choices=('refit', 'refit-matched', 'ward'), default='refit')
    parser.add_argument('--selector', choices=('sibling', 'legacy'), default='sibling')
    parser.add_argument('--split-arm', choices=('aligned', 'unsplit', 'molecular', 'coordinate', 'shuffled-coordinate', 'withheld'), default='aligned')
    parser.add_argument('--control-rung', type=int, choices=(1, 2, 3), default=1)
    parser.add_argument('--no-shrinkage', action='store_true')
    parser.add_argument('--collapsed-history', action='store_true')
    options = parser.parse_args()
    with np.load(options.input, allow_pickle=False) as archive:
        outputs = predict(archive, options)
    with open(options.output, 'wb') as stream:
        np.savez_compressed(stream, **outputs)


if __name__ == '__main__':
    main()
