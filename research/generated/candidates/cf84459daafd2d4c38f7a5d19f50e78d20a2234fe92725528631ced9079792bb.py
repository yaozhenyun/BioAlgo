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


EVENT_ARMS = ('fused', 'rna', 'coordinate', 'shuffle')
# Parent segment precision ridge and fractional-rate limits (not its fixed segment charge).
EVENT_RIDGE = 8.
EVENT_BOUNDS = (-.75, 3.)


def event_geometry(data):
    # Use the decoded RNA-coordinate validity; H&E has a separate mask.
    valid = data.spatial & np.isfinite(data.xy).all(axis=1)
    return data.xy, data.sections, valid


def event_fold(data, geo):
    train, test, scope = event_partition(data, geo)
    # Support can reject the frozen partition, never select another partition.
    if test.size and not np.any(data.supplied[train] & (data.depth[train] > 0)):
        return train, test[:0], 0
    return train, test, scope


def event_partition(data, geo):
    xy, sec, valid = geo
    order = data.order
    # In whole-section ranking this mask denotes row availability, not references.
    supply = np.ones(data.s, dtype=bool)
    target = max(2, order.size // 3)
    possible = []
    for s in np.unique(sec):
        inside = sec[order] == s
        if inside.sum() >= 2 and not inside.all() and np.any(supply[order[~inside]]):
            possible.append((abs(int(inside.sum()) - target), int(np.flatnonzero(inside)[0]), inside))
    if possible:
        hold = min(possible, key=lambda z: z[:2])[2]
        return order[~hold], order[hold], 3
    best = None
    best_rows = None
    for s in np.unique(sec[valid]):
        ii = np.flatnonzero(valid[order] & (sec[order] == s))
        if ii.size < 4:
            continue
        xx = xy[order[ii]]
        local_target = min(target, max(2, ii.size // 3))
        for axis_rank, dim in enumerate(np.argsort(-np.ptp(xx, axis=0), kind='stable')):
            pos = np.sort(xx[:, dim])
            cuts = np.flatnonzero(pos[:-1] < pos[1:]) + 1
            cuts = cuts[(cuts >= 2) & (cuts <= ii.size - 2)]
            if not cuts.size:
                continue
            cut = int(cuts[np.argmin(np.abs(cuts - local_target))])
            key = (abs(cut - target), int(ii[0]), axis_rank)
            if best is None or key < best:
                best = key
                best_rows = ii[xx[:, dim] < pos[cut]]
    if best_rows is not None:
        hold = np.zeros(order.size, bool)
        hold[best_rows] = True
        return order[~hold], order[hold], 2
    if valid.any():
        # Do not turn an infeasible spatial comparison into a row-level comparison.
        return order, order[:0], 0
    for phase in (2, 1, 0):
        hold = np.arange(order.size) % 3 == phase
        if hold.sum() >= 2:
            return order[~hold], order[hold], 1
    return order, order[:0], 0


def event_neighbors(rows, geo, usable):
    from scipy.spatial import cKDTree
    xy, sec, valid = geo
    s = sec[rows]
    good = valid[rows] & usable
    nn = np.full((rows.size, 6), -1, np.int64)
    donor = np.arange(rows.size)
    rng = np.random.default_rng(314159)
    for section in np.unique(s[good]):
        ii = np.flatnonzero(good & (s == section))
        if ii.size < 2:
            continue
        donor[ii] = rng.permutation(ii)
        pts = xy[rows[ii]]
        tree = cKDTree(pts)
        distances, ids = tree.query(pts, k=min(8, ii.size))
        for j, rid in enumerate(ii):
            other = ids[j] != j
            hits, dist = ids[j, other], distances[j, other]
            if hits.size > 6 and dist[5] == dist[6]:
                # Include all tied endpoints before capping the degree.
                radius = np.nextafter(dist[5], np.inf)
                hits = np.asarray(tree.query_ball_point(pts[j], radius), dtype=np.intp)
                hits = hits[hits != j]
                diff = pts[hits] - pts[j]
                dist = np.hypot(diff[:, 0], diff[:, 1])
            hits = hits[np.lexsort((ii[hits], dist))][:6]
            nn[rid, :hits.size] = ii[hits]
    return nn, donor


def event_sum(st, d, lo, hi):
    x, v = st.x[:, lo:hi], st.v[:, lo:hi]
    w = d[lo:hi]
    return (x.sum(axis=1, dtype=np.float64), v @ w, v.sum(axis=1, dtype=np.float64),
            x @ w, v @ (w*w))


def event_tails(z, good):
    left = z[good & (z < 0.)]
    right = z[good & (z > 0.)]
    n = int(good.sum())
    m = max(2, int(np.ceil(.10*n)))
    if left.size < m or right.size < m:
        return None
    low = -float(np.partition(left, m-1)[m-1])
    high = float(np.partition(right, right.size-m)[-m])
    return min(low, high)


def event_windows(st, d, active, link, nn, donor):
    # Mixed positive/negative tails use the working precision, not a depth quantile.
    ok = np.zeros(st.v.shape[1], bool)
    for rr in chunks(np.flatnonzero(active), BLOCK):
        ok |= (st.v[rr] > 0).any(axis=0)
    total_x, total_v = st.x @ d, st.v @ (d*d)
    valid_edge = nn >= 0
    idx = np.maximum(nn, 0)
    arms = [[] for _ in EVENT_ARMS]
    coverage = {}
    if valid_edge.any():
        # Geometry-only nomination statistic: fraction of kNN edges remaining
        # on the same side of the section's local left/right spatial ordering.
        connectivity = valid_edge.sum(axis=1)
    else:
        connectivity = np.zeros(active.size, int)
    for l, h in runs(ok, link):
        for width in (2, 4, 8, 16):
            for lo in range(l, h-width+1):
                hi = lo + width
                u, c, j, bx, bv = event_sum(st, d, lo, hi)
                good = active & (j > 0)
                if good.sum() < 4:
                    continue
                coverage[lo, hi] = (int(good.sum()), float(j[good].sum()))
                logits = ((total_x-bx)[:, None]*F - .5*(total_v-bv)[:, None]*F**2)
                f = np.exp(logits - logsumexp(logits, axis=1, keepdims=True)) @ F
                z = (u-f*c)/np.sqrt(np.maximum(j, 1e-30))
                for arm, edges in ((0, idx), (3, donor[idx])):
                    if not valid_edge.any():
                        if arm == 0:
                            score = event_tails(z, good)
                            if score is not None:
                                arms[arm].append((score, lo, hi))
                        continue
                    w = valid_edge * good[edges] * (edges != np.arange(z.size)[:, None])
                    w = w * np.exp(-.5*np.minimum(np.abs(z[:, None]-z[edges]), 12.)**2)
                    den = w.sum(axis=1)
                    borrowed = np.divide((w*z[edges]).sum(axis=1), den, out=z.copy(), where=den > 0)
                    score = event_tails(.75*z + .25*borrowed, good)
                    if score is not None:
                        arms[arm].append((score, lo, hi))
                score = event_tails(z, good)
                if score is not None:
                    arms[1].append((score, lo, hi))
                if valid_edge.any():
                    # This control ranks windows by covered geometric edges only;
                    # its molecular initialization and testing are matched below.
                    edges = valid_edge & good[:, None] & good[idx]
                    if edges.any():
                        arms[2].append((float(edges.sum())/max(1, int(connectivity.sum())), lo, hi))
    selected = []
    for bank in arms:
        keep = []
        for _, lo, hi in sorted(bank, key=lambda z: (-z[0], z[2]-z[1], z[1])):
            if any(max(lo, a) < min(hi, b) for a,b in keep):
                continue
            keep.append((lo, hi))
            if len(keep) == 3:
                break
        selected.append(keep)
    return selected, coverage


def event_logstates(base, u, c, j, offset):
    a = offset[None, :, None]
    ff = F[None, None, :]
    tumor = base[:, None, 1:] - np.log(offset.size)
    tumor = tumor + ff*a*u[:, None, None] - ff**2*(a*c[:, None, None] + .5*a*a*j[:, None, None])
    return np.concatenate((base[:, :1], tumor.reshape(base.shape[0], offset.size*F.size)), axis=1)


def event_fit(base, reductions, bounds, keep, initial):
    u, c, j = reductions[:3]
    a = np.clip(np.asarray(initial, dtype=np.float64), *bounds)
    for sweep in range(6):
        logits = event_logstates(base, u, c, j, a)
        gamma = np.exp(logits - logsumexp(logits, axis=1, keepdims=True))
        if sweep == 5:
            break
        _, m1, m2 = moments(gamma)
        w1 = m1[keep]
        w2 = m2[keep]
        a = np.clip((u[keep] @ w1 - c[keep] @ w2)/(EVENT_RIDGE + j[keep] @ w2), *bounds)
    return a, gamma


def event_bounds(d, lo, hi):
    return EVENT_BOUNDS[0]-float(np.min(d[lo:hi])), EVENT_BOUNDS[1]-float(np.max(d[lo:hi]))


def event_supported(gamma, keep):
    p, _, _ = moments(gamma)
    win = np.argmax(p, axis=1)
    return all(np.count_nonzero(keep & (win == k)) >= 2 for k in (1, 2))


def event_initial(base, reductions, keep):
    u, c, j = reductions[:3]
    states = np.exp(base[:, 1:] - logsumexp(base[:, 1:], axis=1, keepdims=True))
    f = states @ F
    z = (u-f*c)/np.sqrt(np.maximum(j, 1e-30))
    starts = []
    for sign in (-1., 1.):
        tail = keep & (sign*z > 0)
        if tail.sum() < 2:
            return None
        starts.append(float(np.dot(f[tail], u[tail]-f[tail]*c[tail])/(EVENT_RIDGE + np.dot(f[tail]**2, j[tail]))))
    return starts


def event_design(d, window, offsets):
    delta = np.repeat(d[None, :], len(offsets), axis=0)
    lo, hi = window
    delta[:, lo:hi] += np.asarray(offsets)[:, None]
    return delta


def event_logits_panel(st, delta, fbar, interval=None):
    d = delta if interval is None else delta[:, interval[0]:interval[1]]
    x = st.x if interval is None else st.x[:, interval[0]:interval[1]]
    v = st.v if interval is None else st.v[:, interval[0]:interval[1]]
    linear = x @ d.T - x.sum(axis=1)[:, None]*fbar
    quad = v @ (d*d).T - 2*fbar*(v @ d.T) + v.sum(axis=1)[:, None]*fbar**2
    f = F/(1.+fbar[:, :, None]*F)
    signal = f*linear[:, :, None] - .5*f*f*np.maximum(quad[:, :, None], 0.)
    return np.column_stack((np.zeros(x.shape[0]), signal.reshape(x.shape[0], delta.shape[0]*F.size)))


def event_panel(val, delta, interval, logprior):
    mass = val.ea.sum(axis=1, dtype=np.float64)
    fbar = (val.ea @ delta.T)/np.maximum(mass[:, None], 1e-30)
    la = event_logits_panel(val.a, delta, fbar) + logprior
    logp = la - logsumexp(la, axis=1, keepdims=True)
    local = logsumexp(logp + event_logits_panel(val.v, delta, fbar, interval), axis=1)
    whole = logsumexp(logp + event_logits_panel(val.v, delta, fbar), axis=1)
    return logp, local, whole, fbar


@dataclass
class EventTest:
    window: tuple
    offsets: np.ndarray
    delta: np.ndarray
    null: np.ndarray
    relocation: object
    relocated_delta: object
    n: int = 0
    local: float = 0.
    whole: float = 0.
    contrast: object = None
    contrast_num: object = None
    contrast_den: object = None
    support: object = None
    relocated_n: int = 0
    relocated_margin: float = 0.


def event_assay(val, rr, data, model, prior1, prior2):
    lo, hi = model.window
    av = val.a.v[:, lo:hi].sum(axis=1, dtype=np.float64)
    vv = val.v.v[:, lo:hi].sum(axis=1, dtype=np.float64)
    keep = val.eligible & ~data.supplied[rr] & (av > 0) & (vv > 0)
    if not keep.any():
        return
    post, ls, gs, fbar = event_panel(val, model.delta, model.window, prior2)
    _, ln, gn, _ = event_panel(val, model.null, model.window, prior1)
    model.n += int(keep.sum())
    model.local += float(np.sum((ls-ln)[keep]))
    model.whole += float(np.sum((gs-gn)[keep]))
    p = np.exp(post)
    prob, _, _ = moments(p)
    win = np.argmax(prob, axis=1)
    f = F/(1.+fbar[:, :, None]*F)
    weighted = p[:, 1:].reshape(rr.size, 2, F.size)
    m1 = np.sum(weighted*f, axis=2)
    m2 = np.sum(weighted*f*f, axis=2)
    # Estimate V residual offset about the common null rate with A-frozen
    # composition centering and effective dilution; V never assigns members.
    x = val.v.x[:, lo:hi].sum(axis=1, dtype=np.float64)
    c = val.v.v[:, lo:hi] @ model.null[0, lo:hi]
    for child in range(2):
        ii = keep & (win == child+1)
        model.support[child] += int(ii.sum())
        model.contrast_num[child] += np.sum((m1[:, child]*x-m2[:, child]*(c-fbar[:, child]*vv))[ii])
        model.contrast_den[child] += np.sum((m2[:, child]*vv)[ii])
    if model.relocated_delta is not None:
        a, b = model.relocation
        paired = keep & (val.a.v[:, a:b].sum(axis=1) > 0) & (val.v.v[:, a:b].sum(axis=1) > 0)
        if paired.any():
            _, lm, _, _ = event_panel(val, model.relocated_delta, (a,b), prior2)
            _, lr, _, _ = event_panel(val, model.null, (a,b), prior1)
            model.relocated_n += int(paired.sum())
            model.relocated_margin += float(np.sum((lm-lr)[paired]))


def event_discover(data, options):
    ledger = [dict(scanned=0, nominated=0, reject=0, scored=0, confirmed=0) for _ in EVENT_ARMS]
    if not np.any(data.supplied & (data.depth > 0)):
        return None, ledger, 0, 0
    geo = event_geometry(data)
    train, test, scope = event_fold(data, geo)
    if not test.size:
        return None, ledger, scope, 0
    cal = calibrate(data, train, options.no_shrinkage)
    if not np.any(cal.used[train] & data.supplied[train] & (data.depth[train] > 0)):
        return None, ledger, scope, 0
    st = full_stats(data, train, cal)
    feat = readout(st, data.link, no_shrinkage=options.no_shrinkage)
    seeds = eligible_seeds(data, train, feat, cal.used)
    del feat
    supported = active_rows(st)
    fixed = ~supported | cal.used[train]
    active = ~fixed
    if seeds.size < 4:
        return None, ledger, scope, 0
    u, j = np.zeros(data.b), np.zeros(data.b)
    for rr in chunks(seeds, BLOCK):
        u += st.x[rr].sum(axis=0, dtype=np.float64)
        j += st.v[rr].sum(axis=0, dtype=np.float64)
    # Preserve the provisional K=1 seed heuristic; event penalties govern the offset fits.
    start = np.clip(u/(j+6.), -.8, 2.)[None, :]
    fit, _ = fit_start(st, start, seeds, fixed, supported, None, data.link, False)
    if fit is None:
        return None, ledger, scope, 0
    d = np.asarray(fit.template.delta[0], dtype=st.x.dtype)
    del fit
    gamma = assign(st, d[None, :], fixed)
    base = np.log(np.maximum(gamma.astype(np.float64), 1e-100))
    del gamma
    nn, donor = event_neighbors(train, geo, active)
    nominees, coverage = event_windows(st, d, active, data.link, nn, donor)
    models = [None]*len(EVENT_ARMS)
    for arm, windows in enumerate(nominees):
        dd = ledger[arm]
        dd['scanned'], dd['nominated'] = len(coverage), len(windows)
        for lo, hi in windows:
            r = event_sum(st, d, lo, hi)
            keep = active & (r[2] > 0)
            initial = event_initial(base, r, keep)
            limits = event_bounds(d, lo, hi)
            if initial is None or limits[0] >= limits[1]:
                dd['reject'] += 1
                continue
            alternative, gamma = event_fit(base, r, limits, keep, initial)
            if alternative[1]-alternative[0] < 1e-4 or not event_supported(gamma, keep):
                dd['reject'] += 1
                continue
            null, _ = event_fit(base, r, limits, keep, [0.])
            window = (lo, hi)
            null_d = event_design(d, window, null)
            dis = alternative-null[0]
            n, precision = coverage[window]
            relocation = []
            for (a,b), (nc, jc) in coverage.items():
                if hi-lo != b-a or not (b <= lo or a >= hi):
                    continue
                if not data.link[min(lo,a):max(hi,b)-1].all():
                    continue
                error = abs(np.log(nc/n)) + abs(np.log(jc/precision))
                lower, upper = event_bounds(d, a, b)
                if error <= .50 and lower <= dis.min() and dis.max() <= upper:
                    relocation.append((error, a, b))
            other, relocated = None, None
            if relocation:
                _, a, b = min(relocation)
                other = (a,b)
                relocated = event_design(null_d[0], other, dis)
            models[arm] = EventTest(window, alternative, event_design(d, window, alternative), null_d,
                                    other, relocated, contrast_num=np.zeros(2), contrast_den=np.zeros(2),
                                    support=np.zeros(2, dtype=np.int64))
            # Freeze the first viable interval based only on discovery ranking.
            break
    del st, base
    if not any(model is not None for model in models):
        return None, ledger, scope, 1
    # Obtain the parent's exact normal and dilution prior via zero RNA evidence.
    empty = Stats(np.zeros((1, 1), np.float32), np.zeros((1, 1), np.float32))
    prior1 = np.log(assign(empty, np.zeros((1,1)), np.zeros(1, bool))[0])
    prior2 = np.concatenate((prior1[:1], np.tile(prior1[1:]-np.log(2.), 2)))
    for rr in chunks(test, ROW):
        val = validation_stats(data, rr, cal)
        for model in models:
            if model is not None:
                event_assay(val, rr, data, model, prior1, prior2)
        del val
    result = None
    for arm, model in enumerate(models):
        if model is None:
            continue
        dd = ledger[arm]
        dd['rows'] = model.n
        if model.relocated_n:
            dd['relocation'] = model.relocated_margin/model.relocated_n
        if not model.n:
            continue
        dd['scored'] = 1
        dd['local'], dd['whole'] = model.local/model.n, model.whole/model.n
        if (model.support < 2).any() or (model.contrast_den <= 0).any():
            continue
        rates = model.contrast_num/model.contrast_den
        dd['signed'] = float(rates[1]-rates[0])
        dd['confirmed'] = int(dd['local'] > 0 and dd['whole'] >= 0 and dd['signed'] > 0)
        if EVENT_ARMS[arm] == getattr(options, 'event_arm', 'fused') and dd['confirmed']:
            result = (model.window, model.offsets)
    return result, ledger, scope, 1


def event_report(ledger, scope, eligible):
    record('intervention', 10, eligible=1, selected=eligible, changed=0, threshold=scope)
    for arm, dd in enumerate(ledger):
        record('intervention', 11+arm, eligible=dd['scanned'], selected=dd['nominated'], changed=0)
        record('intervention', 15+arm, eligible=dd['nominated'], selected=dd['scored'], changed=0,
               **summary([dd['local']] if 'local' in dd else []))
        record('intervention', 19+arm, eligible=dd['scored'], selected=dd['confirmed'], changed=0,
               **summary([dd['signed']] if 'signed' in dd else []))
        record('intervention', 23+arm, eligible=int('relocation' in dd), selected=int('relocation' in dd), changed=0,
               **summary([dd['relocation']] if 'relocation' in dd else []))
        record('intervention', 27+arm, eligible=dd['scored'], selected=dd['scored'], changed=0,
               **summary([dd['whole']] if 'whole' in dd else []))


def event_hard(p, g1, fixed):
    winner = np.argmax(p, axis=1)
    ix = np.arange(p.shape[0])
    win_p = p[ix, winner]
    runner = np.partition(p, -2, axis=1)[:, -2]
    fraction = factor(g1[ix, np.maximum(winner-1, 0)].astype(np.float64), win_p.astype(np.float64))
    label = (winner > 0) & (win_p >= .55) & (win_p-runner >= .10) & (fraction >= .50) & ~fixed
    return winner, label


def event_deploy(data, st, template, fixed, event):
    from dataclasses import replace
    (lo, hi), initial = event
    d = template.delta[0].astype(st.x.dtype, copy=False)
    support = np.zeros(hi-lo, bool)
    for rr in chunks(np.flatnonzero(~fixed), BLOCK):
        support |= (st.v[rr, lo:hi] > 0).any(axis=0)
    if not support.all():
        return None
    bounds = event_bounds(d, lo, hi)
    if bounds[0] >= bounds[1]:
        return None
    base = np.log(np.maximum(assign(st, d[None, :], fixed).astype(np.float64), 1e-100))
    r = event_sum(st, d, lo, hi)
    keep = ~fixed & (r[2] > 0)
    offsets, gamma = event_fit(base, r, bounds, keep, initial)
    if offsets[1]-offsets[0] < 1e-4 or not event_supported(gamma, keep):
        return None
    p, g1, g2 = moments(gamma)
    winner, can_label = event_hard(p, g1, fixed)
    if not all(np.any(can_label & (winner == child)) for child in (1, 2)):
        return None
    parts = []
    for a,b in template.parts[0]:
        cuts = sorted({a, b} | {c for c in (lo, hi) if a < c < b})
        parts.extend(zip(cuts, cuts[1:]))
    delta = event_design(d, (lo, hi), offsets)
    return replace(template, delta=delta, parts=[parts, list(parts)]), g1, g2, winner, can_label


def finalize(data, cal, template, desc, options, audit, event=None):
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
        cna = final_cna_readout(st, data.link, template.delta, g1, options.no_shrinkage)
        deployable = int(event is not None and k == 1 and np.any(cal.used & data.supplied))
        changed = 0
        deployed = None
        if deployable:
            original_label = can_label.copy()
            deployed = event_deploy(data, st, template, fixed, event)
            if deployed is not None:
                template, g1, g2, winner, can_label = deployed
                anchor = max((1, 2), key=lambda child: int(np.sum(original_label & can_label & (winner == child))))
                changed = int(np.count_nonzero((can_label & (winner != anchor)) |
                                               (original_label != (can_label & (winner == anchor)))))
                k = 2
        record('intervention', 31, eligible=int(event is not None), selected=deployable, changed=0,
               **summary([int(deployed is not None)] if deployable else []))
        record('intervention', 9, eligible=int((~fixed).sum()), selected=int(can_label.sum()) if deployed is not None else 0,
               changed=changed)
        groups = list(dict.fromkeys((winner[can_label]-1).tolist()))
        if deployed is not None:
            groups = [anchor-1, 2-anchor+1 if anchor == 1 else 0]
        for cid, group in enumerate(groups):
            taken = can_label & (winner == group+1)
            lab[rows[taken]] = cid
            prob, frac, num, den = history(data, cal, rows, st, template, group, taken, g1, g2, options.collapsed_history)
            scores.append(prob)
            if frac is not None:
                fractions.append(frac)
            count[0] += num
            count[1] += den
    else:
        record('intervention', 31, eligible=int(event is not None), selected=0, changed=0)
        record('intervention', 9, eligible=0, selected=0, changed=0)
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
    if getattr(options, 'event_arm', 'fused') != 'parent':
        event, ledger, scope, eligible = event_discover(data, options)
        event_report(ledger, scope, eligible)
    else:
        event = None
    hold = np.zeros(data.s, bool)
    hold[data.order[2::3]] = True
    hold[data.supplied] = False
    train, test = data.order[~hold[data.order]], data.order[hold[data.order]]
    disable_split = not np.any(data.depth[train] > 0)
    if disable_split:
        train = data.order
    cal = calibrate(data, train, options.no_shrinkage)
    desc = descriptors(archive, data, options.mode, audit)
    template = None if disable_split else select(data, train, test, cal, desc, options, audit)
    return finalize(data, cal, template, desc, options, audit, event)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--mode', choices=('aligned', 'rna', 'space', 'shuffle', 'encoder', 'encoder-shuffle', 'no-rna-logits', 'geometry-only'), default='aligned')
    parser.add_argument('--partition', choices=('refit', 'refit-matched', 'ward'), default='refit')
    parser.add_argument('--no-shrinkage', action='store_true')
    parser.add_argument('--collapsed-history', action='store_true')
    parser.add_argument('--event-arm', choices=(*EVENT_ARMS, 'parent'), default='fused')
    options = parser.parse_args()
    with np.load(options.input, allow_pickle=False) as archive:
        outputs = predict(archive, options)
    with open(options.output, 'wb') as stream:
        np.savez_compressed(stream, **outputs)


if __name__ == '__main__':
    main()
