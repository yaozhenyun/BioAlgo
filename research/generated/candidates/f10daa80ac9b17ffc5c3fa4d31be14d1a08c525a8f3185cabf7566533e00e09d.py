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
from scipy.spatial import cKDTree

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
                # A and V can observe different rows at the same host bin.
                counts_in = np.stack([np.isfinite(z[inside]).sum(axis=0) for z in zz])
                counts_out = np.stack([np.isfinite(z[outside]).sum(axis=0) for z in zz])
                w_ok = np.all((counts_in >= 3) & (counts_out >= 3), axis=0)
                if w_ok.any():
                    cols = np.flatnonzero(w_ok)
                    diff = [np.nansum(z[np.ix_(outside, cols)], axis=0, dtype=np.float64)/counts_out[p, cols]
                            - np.nansum(z[np.ix_(inside, cols)], axis=0, dtype=np.float64)/counts_in[p, cols]
                            for p, z in enumerate(zz)]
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


def finalize(data, cal, template, desc, options, audit, lab):
    rows = data.order
    st = full_stats(data, rows, cal)
    k = 0 if template is None else len(template.delta)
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
        _, g1, _ = moments(gamma)
        del gamma, fit
        cna = final_cna_readout(st, data.link, template.delta, g1, options.no_shrinkage)
        del g1
    else:
        cna = final_cna_readout(st, data.link, no_shrinkage=options.no_shrinkage)
    ordered_lab = lab[rows]
    for cid in range(int(ordered_lab.max(initial=-1)) + 1):
        taken = ordered_lab == cid
        prob, frac, num, den = partition_history(data, cal, rows, st, taken, options.collapsed_history)
        scores.append(prob)
        if frac is not None:
            fractions.append(frac)
        count[0] += num
        count[1] += den
    del st
    identity = np.array_equal(rows, np.arange(data.s))
    if not identity:
        restored = np.empty_like(cna)
        restored[rows] = cna
        cna = restored
    call = np.isfinite(cna)
    scores = np.array(scores, dtype=np.float64)
    audit.emit(cal, lab, k, scores, fractions, count)
    reported_refs = cal.used
    return dict(relative_cna=cna, callable_mask=call, clone_labels=lab, wgd_clone_ids=np.arange(scores.size, dtype=np.int32),
                wgd_score=scores, normal_reference_mask=reported_refs)


# Supplied-reference WGD partition test. None of this state is used for CNA.
def wd_fold(data, meta, local):
    section, xy, valid, _ = meta
    rows = data.order
    positive = data.depth[rows] > 0
    supplied = data.supplied[rows] & positive
    targets = positive & ~supplied
    section_values, si = np.unique(section[rows], return_inverse=True)
    nt = np.bincount(si, weights=targets, minlength=len(section_values))
    ns = np.bincount(si, weights=supplied, minlength=len(section_values))
    total = int(targets.sum())
    if not local:
        possible = np.flatnonzero((nt >= 4) & (total-nt >= 10) & (supplied.sum()-ns >= 2))
        if not len(possible):
            return None
        pick = possible[np.argmin(np.abs(nt[possible]-total/3))]
        hold = si == pick
        return rows[~hold], rows[hold]

    # A local question is scoped to one section, regardless of off-section target availability.
    possible = np.flatnonzero(nt >= 14)
    for pick in possible[np.argsort(-nt[possible], kind='stable')]:
        sec = np.flatnonzero(si == pick)
        rr = rows[sec]
        good = valid[rr]
        if np.any(good):
            axis = int(np.argmax(np.ptp(xy[rr[good]], axis=0)))
            key = np.where(good, xy[rr, axis], np.inf)
            sec = sec[np.argsort(key, kind='stable')]
        pos = np.flatnonzero(targets[sec])
        width = max(4, len(pos)//3)
        for take in (sec[pos[-width]:], sec[:pos[width-1]+1]):
            if np.count_nonzero(supplied)-np.count_nonzero(supplied[take]) < 2:
                continue
            in_train = (si == pick) | supplied
            in_train[take] = False
            test = np.zeros(len(rows), bool)
            test[take] = True
            return rows[in_train], rows[test]
    return None


def wd_runs(chrom):
    edge = np.r_[0, np.flatnonzero(chrom[1:] != chrom[:-1])+1, len(chrom)]
    return zip(edge[:-1], edge[1:])


def wd_hard(gamma):
    p, g1, g2 = moments(gamma)
    idx = np.arange(len(p))
    win = np.argmax(p, axis=1)
    wp = p[idx, win]
    run = np.partition(p, -2, axis=1)[:, -2]
    frac = factor(g1[idx, np.maximum(win-1, 0)].astype(np.float64), wp.astype(np.float64))
    return win, (win > 0) & (wp >= .55) & (wp-run >= .10) & (frac >= .50), g1, g2


def wd_features(cna, good, chrom, shuffle):
    win = [(j, min(j+4, b)) for a, b in wd_runs(chrom) for j in range(a, b, 4)]
    order = np.arange(len(chrom))
    if shuffle:
        rng = np.random.default_rng(617)
        for a, b in wd_runs(chrom):
            order[a:b] = rng.permutation(order[a:b])
    feat = np.zeros((len(good), len(win)), np.float32)
    supported = np.zeros(feat.shape, bool)
    for h, (a, b) in enumerate(win):
        vals = cna[good[:, None], order[None, a:b]]
        mask = np.isfinite(vals)
        n = mask.sum(1)
        has = n > 0
        supported[:, h] = has
        if np.any(has):
            val = np.where(mask, vals, 0).sum(1)[has]/n[has]
            feat[has, h] = val-np.median(val)
    for j in range(feat.shape[1]):
        f = feat[:, j]
        d = np.abs(f[supported[:, j]])
        if len(d):
            cap = np.quantile(d, .94)
            f[:] = np.clip(f, -cap, cap)/np.sqrt(max(.02, np.median(d)))
    return feat, supported


def wd_ward(feat, has, rr, meta, control):
    from scipy.cluster.hierarchy import cut_tree, linkage
    section, xy, valid, _ = meta
    xy, sec, valid = xy[rr], section[rr], valid[rr]
    n = len(rr)
    # Even ranks after a deterministic section/space sort; same representatives for all cuts.
    ordering = np.lexsort((np.arange(n), np.where(valid, xy[:, 1], np.inf),
                           np.where(valid, xy[:, 0], np.inf), sec))
    rep = np.sort(ordering[np.arange(min(n, 1024))*n//min(n, 1024)])
    field = feat
    if control == 'geometry':
        field = np.zeros((n, 2), np.float32)
        for s in np.unique(sec[valid]):
            m = valid & (sec == s)
            med = np.median(xy[m], axis=0)
            field[m] = (xy[m]-med)/np.maximum(np.median(np.abs(xy[m]-med), axis=0), 1e-6)
    elif control != 'rna':
        field = feat.copy()
        for s in np.unique(sec[valid]):
            targets = np.flatnonzero(valid & (sec == s))
            donors = rep[valid[rep] & (sec[rep] == s)]
            if not len(donors):
                continue
            for i in targets:
                cand = donors[donors != i]
                dist = np.hypot(*(xy[cand]-xy[i]).T)
                nb = cand[np.argsort(dist, kind='stable')[:6]]
                if not len(nb):
                    continue
                joint = has[nb] & has[i]
                size = joint.sum(1)
                d2 = ((feat[nb]-feat[i])**2*joint).sum(1)/np.maximum(size, 1)
                w = (size > 0)/(1+d2)
                denom = w @ has[nb]
                avg = np.divide(w @ feat[nb], denom, out=feat[i].copy(), where=denom > 0)
                field[i] = .55*feat[i]+.45*avg

    def binary(sample, domain):
        if len(sample) < 4 or not np.any(np.ptp(field[sample], axis=0) > 1e-7):
            return None
        tree = linkage(field[sample], method='ward')
        y = cut_tree(tree, n_clusters=[2]).ravel()
        del tree
        if min(np.bincount(y, minlength=2)) < 2:
            return None
        med = np.stack([field[sample[y == j]].mean(0) for j in range(2)])
        ans = np.empty(len(domain), np.int32)
        for a in range(0, len(domain), BLOCK):
            sl = slice(a, a+BLOCK)
            v = field[domain[sl]]
            ans[sl] = ((v-med[1])**2).sum(1) < ((v-med[0])**2).sum(1)
        ans[np.searchsorted(domain, sample)] = y
        return ans

    root = binary(rep, np.arange(n))
    if root is None:
        return []
    out = [(root, (0, 1))]
    for j in (0, 1):
        dom = np.flatnonzero(root == j)
        sub = binary(rep[root[rep] == j], dom)
        if sub is not None:
            z = root.copy()
            z[dom[sub == 1]] = 2
            out.append((z, (j, 2)))
    return out


def wd_prefix(x):
    return np.pad(np.cumsum(x, axis=-1, dtype=np.float64), ((0, 0), (1, 0)))


def wd_events(x, v, z, a1, a2, chrom, primary):
    k = int(z.max())+1
    if min(np.bincount(z, minlength=k)) < 2:
        return [], None
    member = z[:, None] == np.arange(k)[None, :]
    u = (member*a1[:, None]).astype(np.float32).T @ x
    j = (member*a2[:, None]).astype(np.float32).T @ v
    pu, pj = wd_prefix(u), wd_prefix(j)
    miss = wd_prefix(j <= 0)
    candidates = []
    lengths = (1, 2, 4, 8, 16, 32, 64)
    for a, b in wd_runs(chrom):
        for w in lengths:
            if b-a < w:
                continue
            lo = np.arange(a, b-w+1, max(1, w//2))
            hi = lo+w
            uu, jj = pu[:, hi]-pu[:, lo], pj[:, hi]-pj[:, lo]
            ok = (miss[:, hi]-miss[:, lo] == 0).all(0) & (jj >= 2).all(0)
            for i, h in itertools.combinations(range(k), 2):
                contrast = uu[h]/np.maximum(jj[h], 1e-12)-uu[i]/np.maximum(jj[i], 1e-12)
                test = np.abs(contrast)/np.sqrt(1/np.maximum(jj[h], 1e-12)+1/np.maximum(jj[i], 1e-12))
                eligible = np.flatnonzero(ok & (np.abs(contrast) >= .06))
                # Retain a bounded shortlist per scale/run/pair before the global disjoint scan.
                ids = eligible[np.argsort(-test[eligible], kind='stable')[:16]]
                candidates.extend((float(test[t]), int(lo[t]), int(hi[t]), i, h, int(np.sign(contrast[t]))) for t in ids)
    if not candidates:
        return [], None
    candidates.sort(key=lambda r: ((r[3], r[4]) != primary, -r[0], r[1], r[2], r[3], r[4]))
    selected = []
    cover = np.zeros(v.shape[1], bool)
    for _, a, b, i, h, sign in candidates:
        if np.any(cover[a:b]):
            continue
        has = np.any(v[:, a:b] > 0, axis=1)
        if np.min(np.bincount(z[has], minlength=k)) < 2:
            continue
        selected.append((a, b, i, h, sign))
        cover[a:b] = True
        if len(selected) == 16:
            break
    if not selected or not any((r[2], r[3]) == primary for r in selected):
        return [], None
    # Top common exposure on a disjoint up-to-four-bin window, preferring flat pooled rate.
    background = []
    total_v = j.sum(0)
    common_rate = u.sum(0)/np.maximum(total_v, 1e-12)
    for a, b in wd_runs(chrom):
        for lo in range(a, b, 4):
            hi = min(lo+4, b)
            if not np.any(cover[lo:hi]) and np.all(j[:, lo:hi] > 0):
                value = total_v[lo:hi].sum()/(1+np.mean(np.abs(common_rate[lo:hi])))
                background.append((float(value), -int(lo), int(hi)))
    if not background:
        return [], None
    _, lo, hi = max(background)
    return selected, (-lo, hi)


def wd_logits(tx, tv):
    # tx and tv are S by K. A normal state and four dilution states per tumor clone.
    n, k = tx.shape
    weighted = tx[:, :, None]*F[None, None, :]-tv[:, :, None]*(.5*F**2)[None, None, :]
    return np.column_stack((np.full(n, np.log(.35)), (weighted+np.log(.65/(k*len(F)))).reshape(n, -1)))


def wd_cached_refit(x, v, delta, z, g1, g2, events):
    k = int(z.max())+1
    ex = np.column_stack([x[:, a:b].sum(1) for a, b, *_ in events])
    ev = np.column_stack([v[:, a:b].sum(1) for a, b, *_ in events])
    outside = delta.astype(np.float32).copy()
    for a, b, *_ in events:
        outside[a:b] = 0
    x0, v0 = x @ outside, v @ (outside**2)
    joint = z[:, None] == np.arange(k)[None, :]
    a1, a2 = (joint*g1[:, None]).astype(np.float32), (joint*g2[:, None]).astype(np.float32)
    anchor = np.array([np.average(delta[a:b], weights=np.maximum(ev[:, j].sum(), 1)*np.ones(b-a))
                       for j, (a, b, *_) in enumerate(events)], dtype=np.float32)
    prev, last, before, best = -np.inf, None, None, None
    for _ in range(3):
        ju = a1.T @ ex
        jj = a2.T @ ev
        if np.any(jj < 2):
            break
        rate = np.clip((ju+2*anchor)/(jj+2), -.9, 2).astype(np.float32)
        logits = wd_logits(x0[:, None]+ex @ rate.T, v0[:, None]+ev @ (rate**2).T)
        norm = logsumexp(logits, axis=1)
        objective = float(norm.sum())
        win, hard, n1, n2 = wd_hard(np.exp(logits-norm[:, None]))
        if not np.isfinite(objective) or objective < prev-1e-5 or np.any(np.bincount(win[hard], minlength=k+1)[1:] < 2):
            break
        if before is not None and np.array_equal(win, before) and not np.array_equal(win, last):
            break
        best = rate
        if last is not None and np.array_equal(win, last) and abs(objective-prev) < 1e-4:
            break
        prev, before, last = objective, last, win
        a1, a2 = n1.astype(np.float32), n2.astype(np.float32)
    if best is None:
        return None
    out = np.broadcast_to(delta, (k, len(delta))).astype(np.float32, copy=True)
    for h, (a, b, *_) in enumerate(events):
        out[:, a:b] = best[:, h, None]
    return out


def wd_panel(val, side, measure):
    # Access the parent's panel object; names describe observed count, exposure, or quadratic stats.
    long = {'a': ('assign', 'assignment', 'train'), 'v': ('valid', 'validation', 'score', 'test')}[side]
    identity = {'y': ('y', 'count', 'counts', 'observed'), 'e': ('e', 'expected', 'exposure'),
                'x': ('x',), 'w': ('v', 'w', 'information', 'precision')}[measure]
    src = vars(val)
    for p in (side,)+long:
        for q in identity:
            for name in (p+q, q+p, p+'_'+q, q+'_'+p):
                value = src.get(name)
                if isinstance(value, np.ndarray) and value.ndim == 2:
                    return value
            sub = src.get(p)
            if sub is not None:
                value = getattr(sub, q, None)
                if isinstance(value, np.ndarray) and value.ndim == 2:
                    return value
    return None


def wd_validation(data, rows, cal):
    val = validation_stats(data, rows, cal)
    ya, ea = wd_panel(val, 'a', 'y'), wd_panel(val, 'a', 'e')
    yv, ev = wd_panel(val, 'v', 'y'), wd_panel(val, 'v', 'e')
    x, v = wd_panel(val, 'a', 'x'), wd_panel(val, 'a', 'w')
    if yv is None or ev is None:
        return None
    if x is None or v is None:
        if ya is None or ea is None:
            return None
        x, v = statistics(ya, ea, cal.t)
    return x, v, yv, ev


def wd_panel_moments(x, v, delta):
    d = delta.astype(np.float32, copy=False)
    logits = wd_logits(x @ d.T, v @ (d**2).T)
    return wd_hard(np.exp(logits-logsumexp(logits, axis=1)[:, None]))


def wd_compare(val, base, delta, events, bg, primary, usable, pooled):
    x, v, y, e = val
    win, hard, mg, _ = wd_panel_moments(x, v, delta)
    hard &= usable
    n = len(y)
    a, b = bg
    exp_prop = np.empty((2, n, len(events)+1), np.float64)
    obs = np.empty((n, len(events)+1), np.float64)
    common = np.zeros(n, bool)
    loss, total = 0., 0.
    for start in range(0, n, BLOCK):
        sl = slice(start, start+BLOCK)
        yy, ee = y[sl], e[sl]
        u = usable[sl]
        r0 = 1+pooled[sl] @ base
        r1 = 1+mg[sl] @ delta
        # Only V-assayed bins have positive exposure. Use the same mask for both models.
        mask = (ee > 0) & (r0 > 0) & (r1 > 0) & u[:, None]
        y0 = np.where(mask, yy, 0)
        e0 = np.where(mask, ee, 0)
        p0, p1 = e0*r0, e0*r1
        c = y0.sum(1, dtype=np.float64)
        s0, s1 = p0.sum(1, dtype=np.float64), p1.sum(1, dtype=np.float64)
        has = (c > 0) & (s0 > 0) & (s1 > 0)
        common[sl] = has
        if np.any(has):
            diff = (y0[has]*np.log(r1[has]/r0[has])).sum(1, dtype=np.float64)-c[has]*np.log(s1[has]/s0[has])
            loss += float(diff.sum())
            total += float(c[has].sum())
        for j, (lo, hi) in enumerate([(a, b)]+[r[:2] for r in events]):
            exp_prop[0, sl, j] = p0[:, lo:hi].sum(1)
            exp_prop[1, sl, j] = p1[:, lo:hi].sum(1)
            obs[sl, j] = y0[:, lo:hi].sum(1)
    kept, gains, tested = [], [], np.zeros(n, bool)
    for j, event in enumerate(events, 1):
        lo, hi, i, h, sign = event
        if sign*float(np.mean(delta[h, lo:hi]-delta[i, lo:hi])) <= .04:
            continue
        ns = obs[:, j]+obs[:, 0]
        ok = common & (ns > 0) & (exp_prop[:, :, j] > 0).all(0) & (exp_prop[:, :, 0] > 0).all(0)
        left, right = ok & hard & (win == i+1), ok & hard & (win == h+1)
        if min(int(left.sum()), int(right.sum())) < 2:
            continue
        tested |= ok
        e0, e1 = exp_prop[:, ok, j], exp_prop[:, ok, 0]
        share = np.clip(e0/(e0+e1), 1e-8, 1-1e-8)
        amount = obs[ok, j]
        gain = float(np.sum(amount*np.log(share[1]/share[0])+(ns[ok]-amount)*np.log((1-share[1])/(1-share[0])))/ns[ok].sum())

        def offset(sel):
            return (np.log((obs[sel, j].sum()+.5)/(obs[sel, 0].sum()+.5))
                    -np.log(exp_prop[0, sel, j].sum()/exp_prop[0, sel, 0].sum()))

        contrast = offset(right)-offset(left)
        if gain > 0 and sign*contrast > 0:
            kept.append(event)
            gains.append(gain)
    coverage = {p for event in kept for p in event[2:4]}
    valid = bool(total > 0 and loss/total >= -.002 and len(coverage) == len(delta)
                 and any(r[2:4] == primary for r in kept))
    return tested, gains, (max(gains), kept, primary) if valid else None


def wd_discovery(data, st, cal, options, desc, track):
    meta = data.wd_meta
    control = getattr(options, 'wgd_split', 'local')
    if (control == 'parent' or options.partition != 'refit' or options.mode in ('no-rna-logits', 'geometry-only')
            or np.count_nonzero(cal.used & data.supplied & (data.depth > 0)) < 2):
        return None
    whole = wd_fold(data, meta, local=False)
    local = wd_fold(data, meta, local=True)
    best = None
    if whole is not None:
        best = wd_discovery_fold(data, options, desc, track, whole, 1 if local is not None else 3)
    if local is not None:
        before_held, before_scored = track['held'], track['scored']
        remaining = 3 - track['nominations']
        candidate = wd_discovery_fold(data, options, desc, track, local, remaining)
        track['local_held'] = track['held'] - before_held
        track['local_scored'] = track['scored'] - before_scored
        if candidate is not None and (best is None or candidate[0] > best[0]):
            best = candidate
    return best


def wd_discovery_fold(data, options, desc, track, fold, limit):
    meta = data.wd_meta
    control = getattr(options, 'wgd_split', 'local')
    train, test = fold
    chrom = meta[3]
    dc = calibrate(data, train, options.no_shrinkage)
    if np.count_nonzero(dc.used[train] & data.supplied[train] & (data.depth[train] > 0)) < 2:
        return None
    ds = full_stats(data, train, dc)
    sup = active_rows(ds)
    fixed = ~sup | dc.used[train] | data.supplied[train]
    available = int(np.count_nonzero(~fixed))
    track['available'] += available
    if available < 10:
        return None
    feat = readout(ds, data.link, no_shrinkage=options.no_shrinkage)
    seeds = eligible_seeds(data, train, feat, dc.used)
    graph = spatial_graph(data, train, feat, train, feat, desc, 'rna', Audit(), None)
    u = (~fixed).astype(np.float32) @ ds.x
    j = (~fixed).astype(np.float32) @ ds.v
    init = np.zeros((1, len(chrom)), np.float32)
    for a, b in wd_runs(chrom):
        for lo in range(a, b, 8):
            sl = slice(lo, min(lo+8, b))
            init[0, sl] = np.where(j[sl] > 0, np.clip(u[sl].sum()/(j[sl].sum()+2), -.9, 2), 0)
    parent, _ = fit_start(ds, init, seeds, fixed, sup, graph, data.link, False)
    del feat, graph, init
    if parent is None:
        return None
    _, ok, g1, g2 = wd_hard(parent.gamma)
    base = parent.template.delta.astype(np.float32, copy=True)
    cna = final_cna_readout(ds, data.link, base, g1, options.no_shrinkage)
    good = np.flatnonzero(ok & ~fixed & np.isfinite(cna).any(axis=1))
    track['eligible'] += int(len(good))
    if len(good) < 10:
        return None
    proj, has = wd_features(cna, good, chrom, control == 'shuffle')
    del cna, parent
    nominations = wd_ward(proj, has, train[good], meta, 'rna' if control == 'rna' or options.mode == 'rna' else control)
    del proj, has
    nominations = nominations[:limit]
    track['nominations'] += len(nominations)
    if not nominations:
        return None
    x, v = ds.x[good].astype(np.float32, copy=False), ds.v[good].astype(np.float32, copy=False)
    del ds
    g1, g2 = g1[good, 0], g2[good, 0]
    models = []
    for z, primary in nominations:
        ev, bg = wd_events(x, v, z, g1, g2, chrom, primary)
        if ev:
            delta = wd_cached_refit(x, v, base[0], z, g1, g2, ev)
            if delta is not None:
                models.append((delta, ev, bg, primary))
    del x, v, nominations
    track['fits'] += len(models)
    if not models:
        return None
    val = wd_validation(data, test, dc)
    if val is None:
        return None
    ax, av, _, _ = val
    use = (av > 0).any(1) & ~data.supplied[test] & ~dc.used[test]
    track['held'] += int(use.sum())
    _, _, pm, _ = wd_panel_moments(ax, av, base)
    ever = np.zeros(len(test), bool)
    best = None
    for delta, ev, bg, primary in models:
        tested, gains, accepted = wd_compare(val, base, delta, ev, bg, primary, use, pm)
        ever |= tested
        track['comparisons'] += int(np.any(tested))
        track['margins'].extend(gains)
        if accepted is not None and (best is None or accepted[0] > best[0]):
            best = accepted[0], delta, accepted[1], accepted[2]
    track['scored'] += int(ever.sum())
    return best


def wd_deploy(data, cal, rows, st, cna, desc, options, can_label, track):
    if np.count_nonzero(can_label) < 10:
        return None
    choice = wd_discovery(data, st, cal, options, desc, track)
    if choice is None:
        return None
    _, delta, events, sibling = choice
    k = len(delta)
    track['chosen'] = k
    supported = active_rows(st)
    fixed = ~can_label | ~supported | cal.used[rows]
    graph = spatial_graph(data, rows, cna, rows, cna, desc, 'rna', Audit(), None)
    seeds = np.flatnonzero(~fixed)
    fit, _ = fit_start(st, delta, seeds, fixed, supported, graph, data.link, False)
    if fit is None:
        return None
    win, ok, g1, g2 = wd_hard(fit.gamma)
    ok &= ~fixed
    if np.any(np.bincount(win[ok], minlength=k+1)[1:] < 2):
        return None
    kept = []
    for a, b, i, h, sign in events:
        weight = np.zeros(b-a, np.float64)
        for q0 in range(0, len(rows), BLOCK):
            sl = slice(q0, q0+BLOCK)
            use = ok[sl] & (win[sl] == i+1)
            use2 = ok[sl] & (win[sl] == h+1)
            # Accumulate sibling-specific supporting information before taking common support.
            if q0 == 0:
                e0, e1 = weight.copy(), weight.copy()
            e0 += (g2[sl, i]*use) @ st.v[sl, a:b]
            e1 += (g2[sl, h]*use2) @ st.v[sl, a:b]
        weight = np.minimum(e0, e1)
        if np.all(weight > 0) and weight.sum() >= 2:
            contrast = np.average(fit.template.delta[h, a:b]-fit.template.delta[i, a:b], weights=weight)
            if sign*contrast > .04:
                kept.append((i, h))
    if sibling not in kept or len({p for pair in kept for p in pair}) != k:
        return None
    track['retained'] = k
    return fit.template, win, ok, g1, g2


def wd_emit(track):
    record('intervention', 20, eligible=track['available'], selected=track['eligible'], changed=0)
    record('intervention', 21, eligible=track['held'], selected=track['scored'], changed=0)
    record('intervention', 22, eligible=track['nominations'], selected=track['fits'], changed=track['comparisons'],
           **summary(track['margins']))
    record('intervention', 23, eligible=track['chosen'], selected=track['retained'], changed=0)
    record('intervention', 24, eligible=track['domain'], selected=track['deployed'], changed=track['changed'])
    record('intervention', 25, eligible=track.get('local_held', 0), selected=track.get('local_scored', 0), changed=0)


def partition_history(data, cal, rows, st, taken, collapse):
    members = np.flatnonzero(taken)
    hard = taken.astype(np.float32)[:, None]
    u, j = pool(st, hard, hard, members)
    tpl, _penalty = segment(u, j, data.link)
    g1, g2 = np.zeros_like(hard), np.zeros_like(hard)
    for rr in chunks(members, BLOCK):
        sub = Stats(st.x[rr], st.v[rr])
        gamma = assign(sub, tpl.delta, np.zeros(len(rr), bool))
        _, g1[rr], g2[rr] = moments(gamma)
    return history(data, cal, rows, st, tpl, 0, taken, g1, g2, collapse)


def part_windows(data):
    windows = []
    for lo, hi in runs(np.ones(data.b, bool), data.link):
        for scale in (2, 4, 8, 16):
            for left in range(lo, hi, scale):
                right = min(hi, left + scale)
                if right - left >= 2:
                    windows.append((left, right, scale))
    return np.asarray(windows, dtype=np.intp).reshape(-1, 3)


def part_quant(data, rows, q, panel, windows, packed):
    left, right = windows[:, 0], windows[:, 1]
    y, a = aggregate(data, rows, q, panel)
    depth = np.sum(y, axis=1)
    mass = np.sum(a, axis=1)

    def interval_sum(x):
        p = np.concatenate((np.zeros((len(rows), 1), dtype=x.dtype), np.cumsum(x, axis=1)), axis=1)
        return p[:, right] - p[:, left]

    hits = interval_sum((a > 0).astype(np.int32))
    fraction = interval_sum(a) * factor(np.ones_like(mass), mass)[:, None]
    e = depth[:, None] * fraction
    ok = (hits >= 2) & (e > 0)
    z = np.log2(np.clip((interval_sum(y) + .5) / (e + .5), .25, 4.))
    z[~ok] = np.nan
    bits = None
    if packed:
        bits = np.zeros(z.shape, np.uint16)
        for step in range(int((right-left).max(initial=0))):
            present = (left+step < right) & (a[:, np.minimum(left+step, right-1)] > 0)
            bits |= present.astype(np.uint16) << step
        bits[~ok] = 0
    return z, bits, depth, fraction


def part_compact(data, rows, cal, panel, windows):
    z = np.empty((len(rows), len(windows)), np.float32)
    bits = np.empty_like(z, dtype=np.uint16)
    depth = np.empty(len(rows))
    frac = np.empty_like(z, dtype=np.float64)
    for rr in chunks(np.arange(len(rows)), ROW):
        z[rr], bits[rr], depth[rr], frac[rr] = part_quant(data, rows[rr], cal.q, panel, windows, True)
    return z, bits, depth, frac


def part_screen(data, cal, train, windows):
    discovery = np.zeros(data.s, bool)
    discovery[train] = True
    rows = data.order[(data.depth[data.order] > 0) & ~cal.used[data.order]]
    eligible = np.zeros(data.s, bool)
    n = np.zeros(len(windows), np.int64)
    u, j = np.zeros(len(windows)), np.zeros(len(windows))
    if len(windows):
        for rr in chunks(rows, ROW):
            z, _, _, _ = part_quant(data, rr, cal.q, 'A', windows, False)
            eligible[rr] = np.isfinite(z).any(axis=1)
            z = z[discovery[rr]]
            n += np.isfinite(z).sum(axis=0)
            z = np.nan_to_num(z)
            u += z.sum(axis=0)
            j += (z*z).sum(axis=0)
    merit = np.maximum(0., j - u*u/np.maximum(1, n))
    merit[n < 3] = -1.
    _, chrom = np.unique(data.chrom[windows[:, 0]], return_inverse=True)
    by_chrom = np.zeros(int(chrom.max(initial=-1))+1, int)
    by_scale = np.zeros(17, int)
    keep = []
    for _ in range(min(16, len(windows))):
        rank = merit / (1 + by_chrom[chrom]) / np.sqrt(1 + by_scale[windows[:, 2]])
        i = int(np.argmax(rank))
        if rank[i] < 0:
            break
        keep.append(i)
        merit[i] = -1.
        by_chrom[chrom[i]] += 1
        by_scale[windows[i, 2]] += 1
    return data.order[eligible[data.order]], windows[np.asarray(keep, int)]


def part_spatial(data, rows, discovery, z, bits, use_smoothing):
    _, sec = np.unique(data.sections[rows], return_inverse=True)
    blocks = np.argsort(sec, kind='stable')
    blocks = np.split(blocks, np.flatnonzero(np.diff(sec[blocks]))+1)
    geo = np.full((len(rows), 4), np.nan)
    smoothed = z.copy()
    entries = neighbors = 0
    for idx in blocks:
        good = idx[data.spatial[rows[idx]]]
        don = good[discovery[good]]
        if not don.size:
            continue
        coords = data.xy[rows[don]].astype(np.float64)
        origin = coords[0]
        coords = coords-origin
        xy = data.xy[rows[good]].astype(np.float64)-origin
        tree = cKDTree(coords)
        k = min(len(don), 9)
        d0, _ = tree.query(coords, k=np.arange(1, k+1))
        nearest = np.min(np.where(d0 > 0., d0, np.inf), axis=1)
        nearest = nearest[np.isfinite(nearest)]
        unit = float(np.median(nearest)) if nearest.size else 1.
        unit = max(unit, 1e-12)
        anchors = [0]
        radius = np.full(len(don), np.inf)
        for _ in range(3):
            radius = np.minimum(radius, np.linalg.norm(coords - coords[anchors[-1]], axis=1))
            anchors.append(int(np.argmax(radius)))
        if np.any(coords != coords[0]):
            for col, anchor in enumerate(anchors):
                geo[good, col] = np.log1p(np.linalg.norm(xy-coords[anchor], axis=1)/unit)
        if not use_smoothing:
            continue
        d, ind = tree.query(xy, k=np.arange(1, k+1), distance_upper_bound=3.*unit)
        for r, ds, ii in zip(good, d, ind):
            near = don[ii[np.isfinite(ds)]]
            near = near[near != r][:8]
            if not len(near):
                continue
            ok = (bits[r] > 0) & (bits[near] == bits[r])
            count = np.sum(ok, axis=0)
            use = count > 0
            smoothed[r, use] = .5*z[r, use] + .5*np.where(ok, z[near], 0.).sum(axis=0)[use]/count[use]
            entries += int(use.sum())
            neighbors += int(count.sum())
    return smoothed, geo, sec, entries, neighbors


def part_baseline(z, geo, sec, train, alternative):
    rng = np.random.default_rng(907)
    pair = train[rng.integers(len(train), size=(min(2048, 8*len(train)), 2))]
    a, b = pair.T

    def typical(x, y, cross):
        diff = np.abs(x-y)
        if not alternative:
            diff *= diff
        mask = np.isfinite(diff) & cross[:, None]
        n = mask.sum(axis=1)
        v = np.where(mask, diff, 0.).sum(axis=1)/np.maximum(1, n)
        good = (n > 0) & (v > 0)
        return max(.04, float(np.median(v[good]))) if good.any() else 1.

    return typical(z[a], z[b], a != b), typical(geo[a], geo[b], (a != b) & (sec[a] == sec[b]))


def part_center(z, geo, sec, idx, alternative, single=False):
    rna = np.full(z.shape[1], np.nan)
    d = np.full((int(sec.max(initial=-1))+1, geo.shape[1]), np.nan)
    need = 1 if single else 2
    for j, col in enumerate(z[idx].T):
        val = col[np.isfinite(col)]
        if len(val) >= need:
            rna[j] = np.median(val) if alternative else np.mean(val)
    if not alternative:
        for jj in chunks(idx, BLOCK):
            if np.isfinite(geo[jj]).any():
                break
        else:
            return rna, d
        use = idx[np.isfinite(geo[idx]).all(axis=1)]
        if len(use):
            sums = np.zeros_like(d)
            np.add.at(sums, sec[use], geo[use])
            n = np.bincount(sec[use], minlength=len(d))
            d[n > 0] = sums[n > 0]/n[n > 0, None]
    return rna, d


def part_dist(z, geo, sec, idx, center, scale, alternative, geometry_only=False):
    rna, geometry = center
    r = np.abs(z[idx]-rna)
    if not alternative:
        np.square(r, out=r)
    ok = np.isfinite(r)
    n = ok.sum(axis=1)
    cost = np.where(ok, r, 0.).sum(axis=1) / np.maximum(1, n) / scale[0]
    if not alternative:
        g = np.mean((geo[idx]-geometry[sec[idx]])**2, axis=1)/scale[1]
        if geometry_only:
            return np.where((n > 0) & np.isfinite(g), g, np.inf)
        cost += .30*np.minimum(1., np.where(np.isfinite(g), g, 0.))
    cost[n == 0] = np.inf
    return cost


def part_predict(z, geo, sec, idx, centers, scale, alt, control):
    d = np.stack([part_dist(z, geo, sec, idx, c, scale, alt, control) for c in centers], axis=1)
    winner = np.argmin(d, axis=1).astype(np.int32)
    score = d[np.arange(len(idx)), winner]
    winner[~np.isfinite(score)] = -1
    return winner, score, d


def part_lloyd(z, geo, sec, idx, centers, scale, alt, control, passes):
    for step in range(passes):
        lab, loss, _ = part_predict(z, geo, sec, idx, centers, scale, alt, control)
        members = [idx[lab == g] for g in range(len(centers))]
        if min(map(len, members)) < 3:
            return None
        if step + 1 < passes:
            centers = [part_center(z, geo, sec, rr, alt) for rr in members]
    return centers, lab, float(np.sum(np.where(np.isfinite(loss), loss, 3.)))


def part_ladder(z, geo, sec, idx, scale, alt, control):
    cap = min(6, len(idx)//3)
    starts = viable = split_tries = 0
    full = []
    if not alt:
        seeds = []
        nearest = np.full(len(idx), np.inf)
        seed = 0
        for k in range(1, cap+1):
            if k == 1:
                init = [part_center(z, geo, sec, idx, False)]
            else:
                init = seeds.copy()
            if k < cap:
                while len(seeds) < k + 1:
                    c = part_center(z, geo, sec, idx[[seed]], False, single=True)
                    seeds.append(c)
                    nearest = np.minimum(nearest, part_dist(z, geo, sec, idx, c, scale, False, control))
                    nearest[seed] = -np.inf
                    seed = int(np.argmax(nearest))
            starts += 1
            split_tries += int(k > 1)
            result = part_lloyd(z, geo, sec, idx, init, scale, False, control, 6)
            if result is not None:
                full.append(result)
                viable += 1
    else:
        # Each leaf's split search is done once; accepted rungs reuse all other leaves.
        starts += 1
        root = part_lloyd(z, geo, sec, idx, [part_center(z, geo, sec, idx, True)], scale, True, False, 1)
        if root is not None:
            viable += 1
            full.append(root)
            centers, lab, loss = root
            cached = [False]
            for _ in range(1, cap):
                for group, c in enumerate(centers):
                    if cached[group] is not False:
                        continue
                    rr = idx[lab == group]
                    best = None
                    if len(rr) >= 6:
                        old = part_dist(z, geo, sec, rr, c, scale, True)
                        old = float(np.where(np.isfinite(old), old, 3.).sum())
                        spans = []
                        for j, x in enumerate(z[rr].T):
                            v = x[np.isfinite(x)]
                            if len(v) >= 6:
                                q = np.quantile(v, [.2, .8])
                                spans.append((float(q[1]-q[0]), j))
                        for span, j in sorted(spans, key=lambda a: (-a[0], a[1]))[:4]:
                            if span <= 0.:
                                continue
                            v = rr[np.isfinite(z[rr, j])]
                            v = v[np.argsort(z[v, j], kind='stable')]
                            tail = max(3, len(v)//5)
                            init = [part_center(z, geo, sec, tail_rows, True) for tail_rows in (v[:tail], v[-tail:])]
                            starts += 1
                            split_tries += 1
                            fit = part_lloyd(z, geo, sec, rr, init, scale, True, False, 4)
                            if fit is not None:
                                viable += 1
                                gain = old - fit[2]
                                if best is None or gain > best[0]:
                                    best = (gain, fit[0])
                    cached[group] = best
                candidates = [(choice[0], -g) for g, choice in enumerate(cached) if choice is not None]
                if not candidates:
                    break
                _, g = max(candidates)
                proposed = centers.copy()
                proposed[g:g+1] = cached[g][1]
                # A dispersed member may choose any current leaf, not only its ancestor.
                lab2, loss2, _ = part_predict(z, geo, sec, idx, proposed, scale, True, False)
                if min(np.count_nonzero(lab2 == j) for j in range(len(proposed))) < 3:
                    cached[g] = None
                    continue
                total = float(np.where(np.isfinite(loss2), loss2, 3.).sum())
                # Reuse a cached search only when its member set is unchanged.
                new_cache = []
                for j in range(len(proposed)):
                    parent = j if j < g else j-1
                    stable = j not in (g, g+1) and np.array_equal(lab2 == j, lab == parent)
                    new_cache.append(cached[parent] if stable else False)
                centers, lab, loss, cached = proposed, lab2, total, new_cache
                full.append((centers, lab, loss))
    best = min(full, key=lambda f: f[2]/len(idx) + .075*(len(f[0])-1)) if full else None
    return best, starts, viable, split_tries


def part_strata(block):
    z, bits, depth, fraction = block
    out = []
    for j in range(z.shape[1]):
        key_to_rows = {}
        obs = np.flatnonzero(bits[:, j])
        d = np.floor(np.log2(depth[obs])).astype(int)
        f = np.floor(np.log2(fraction[obs, j])).astype(int)
        for r, dd, ff in zip(obs, d, f):
            key_to_rows.setdefault((int(bits[r, j]), int(dd), int(ff)), []).append(int(r))
        out.append([np.asarray(rr, dtype=np.intp) for rr in key_to_rows.values()])
    return out


def part_contrast(values, strata, lab, left, right, has_ref, sign=0):
    tilt = np.array([.5, 1., 2., 4., 8., 16., 32., 64.])
    log_mgf = np.zeros_like(tilt)
    numerator = weight = 0.
    n_left = n_right = 0
    for rr in strata:
        a = values[rr[lab[rr] == left]].astype(np.float64)
        b = values[rr[lab[rr] == right]].astype(np.float64)
        if not a.size or not b.size:
            continue
        if has_ref:
            donors = values[rr[lab[rr] == -2]].astype(np.float64)
            if len(donors) < 2:
                continue
        else:
            donors = np.concatenate((a, b))
        w = float(len(a)) if right == -2 else float(min(len(a), len(b)))
        numerator += w*(a.mean()-b.mean())
        weight += w
        n_left += len(a)
        n_right += len(b)
        if sign:
            centered = sign*(donors-donors.mean())
            for size, coeff in ((len(a), w), (len(b), -w)):
                log_mgf += size*(logsumexp((coeff/size)*tilt[:, None]*centered, axis=1)-math.log(len(donors)))
    if n_left < 2 or n_right < 2:
        return None
    bound = float(np.min(log_mgf - tilt*sign*numerator)) if sign else 0.
    return float(numerator/weight), bound


def part_emit(data, stage, labels):
    if data.s <= 1024 and np.any(data.supplied):
        print('[bioalgo-partition] ' + json.dumps(dict(stage=stage, labels=labels.tolist()), allow_nan=False))


def partition_labels(data, cal, train, test, options):
    alt = bool(getattr(options, 'partition_alternative', False))
    control = getattr(options, 'partition_control', 'none') == 'geometry-only' and not alt
    proposed = np.full(data.s, -1, np.int32)
    confirmed = proposed.copy()
    final = proposed.copy()
    rows, windows = part_screen(data, cal, train, part_windows(data))
    screen_lab = np.zeros(data.s, dtype=np.int32)
    screen_lab[rows] = 1
    part_emit(data, 'screen', screen_lab)
    starts = viable = tried = chosen = nominated = supported = smooth_n = smooth_neighbors = 0
    selected = changed = 0
    margins = np.empty(0)
    discovery = np.isin(rows, train)
    held = np.isin(rows, test)
    if len(windows) and discovery.sum() >= 3 and len(test):
        ref = data.order[cal.used[data.order] & (data.depth[data.order] > 0)]
        has_ref = len(ref) >= 2
        a = part_compact(data, np.r_[rows, ref], cal, 'A', windows)
        raw = a[0][:len(rows)]
        z = raw
        geo = np.empty((len(rows), 0))
        sec = np.zeros(len(rows), np.intp)
        if not alt:
            z, geo, sec, smooth_n, smooth_neighbors = part_spatial(data, rows, discovery, raw, a[1][:len(rows)], not control)
        keep = np.flatnonzero(discovery & np.isfinite(z).any(axis=1))
        if control:
            keep = keep[np.isfinite(geo[keep]).all(axis=1)]
        if len(keep) >= 3:
            scale = part_baseline(z, geo, sec, keep, alt)
            fit, starts, viable, tried = part_ladder(z, geo, sec, keep, scale, alt, control)
            if fit is not None:
                centers, train_lab, _ = fit
                k = len(centers)
                chosen = k-1
                idx = np.arange(len(rows))
                p, _, _ = part_predict(z, geo, sec, idx, centers, scale, alt, control)
                p[keep] = train_lab
                proposed[rows] = p
                # Validation rows are scored on V only after freezing their A assignments.
                val = np.flatnonzero(held & (p >= 0))
                va = part_compact(data, np.r_[rows[val], ref], cal, 'V', windows)
                vl = np.r_[p[val], np.full(len(ref), -2, np.int32)]
                da = tuple(block[np.r_[keep, len(rows)+np.arange(len(ref))]] for block in a)
                dl = np.r_[train_lab, np.full(len(ref), -2, np.int32)]
                dst, vst = part_strata(da), part_strata(va)
                pairs = list(itertools.combinations(range(k), 2))
                tests = ([(g, -2) for g in range(k)] if has_ref else []) + pairs
                limit = math.log(.05 / max(1, len(tests)*len(windows)))
                exists = np.zeros(k, bool) if has_ref else np.ones(k, bool)
                separated = np.eye(k, dtype=bool)
                for g, h in tests:
                    calls = []
                    for j in range(len(windows)):
                        x = part_contrast(da[0][:, j], dst[j], dl, g, h, has_ref)
                        if x is not None and abs(x[0]) >= .14:
                            calls.append((abs(x[0]), j, 1 if x[0] > 0. else -1))
                    passed = False
                    for _, j, sign in sorted(calls, key=lambda x: (-x[0], x[1]))[:3]:
                        nominated += 1
                        v = part_contrast(va[0][:, j], vst[j], vl, g, h, has_ref, sign)
                        if v is not None:
                            supported += 1
                            passed |= sign*v[0] >= .16 and v[1] <= limit
                    if h == -2:
                        exists[g] = passed
                    else:
                        separated[g, h] = separated[h, g] = passed
                root = np.arange(k)
                for g, h in pairs:
                    if exists[g] and exists[h] and not separated[g, h]:
                        rg, rh = root[g], root[h]
                        root[root == rh] = rg
                retained = np.unique(root[exists])
                if len(retained) and (has_ref or len(retained) > 1):
                    mapping = np.full(k+1, -1, np.int32)
                    joined = []
                    for cid, g in enumerate(retained):
                        members = np.flatnonzero(exists & (root == g))
                        mapping[members] = cid
                        original = keep[np.isin(train_lab, members)]
                        joined.append(part_center(z, geo, sec, original, alt))
                    confirmed[rows] = mapping[p]
                    ties, loss, distances = part_predict(z, geo, sec, idx, joined, scale, alt, control)
                    admissible = np.isfinite(loss)
                    rival = np.full(len(rows), np.inf)
                    if len(joined) > 1:
                        rival = np.partition(distances, 1, axis=1)[:, 1]
                    if has_ref and not control:
                        bg_z = a[0][len(rows):]
                        bg = part_center(bg_z, np.empty((len(ref), 0)), np.zeros(len(ref), np.intp), np.arange(len(ref)), True)[0]
                        bg_cost = part_dist(z, geo, sec, idx, (bg, np.full((int(sec.max(initial=-1))+1, geo.shape[1]), np.nan)), scale, alt)
                        rival = np.minimum(rival, bg_cost)
                        admissible &= np.isfinite(bg_cost)
                    compare = np.isfinite(rival) & np.isfinite(loss)
                    margins = rival[compare]-loss[compare]
                    admissible[compare] &= margins >= .12
                    # Distance to discovery training members guards the no-rival case too.
                    for cid in range(len(joined)):
                        tr = keep[confirmed[rows[keep]] == cid]
                        ds = distances[tr, cid]
                        ds = ds[np.isfinite(ds)]
                        radius = max(.40, float(np.quantile(ds, .90))+.12) if ds.size else .40
                        admissible[(ties == cid) & (loss > radius)] = False
                    reassign = np.where(admissible, ties, -1)
                    changed = int(np.count_nonzero(reassign != confirmed[rows]))
                    selected = int(admissible.sum())
                    used = list(dict.fromkeys(reassign[admissible].tolist()))
                    for final_id, old in enumerate(used):
                        final[rows[reassign == old]] = final_id
    part_emit(data, 'proposed', proposed)
    part_emit(data, 'confirmed', confirmed)
    route = 27 if alt else 21
    record('intervention', route, selected=selected, eligible=int(len(rows)), changed=changed, threshold=.12, **summary(margins))
    record('branch_applied', route, selected=int(viable), entries=int(starts))
    record('branch_coverage', route+1, selected=int(chosen), eligible=int(tried))
    record('branch_coverage', route+2, selected=int(supported), eligible=int(nominated))
    if not alt and not control:
        record('smoothing', route, entries=smooth_n, mean_own_weight=.5 if smooth_n else 0.)
    return final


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
        test = test[:0]
    cal = calibrate(data, train, options.no_shrinkage)
    desc = descriptors(archive, data, options.mode, audit)
    template = None if disable_split else select(data, train, test, cal, desc, options, audit)
    lab = partition_labels(data, cal, train, test, options)
    del train, test
    return finalize(data, cal, template, desc, options, audit, lab)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--mode', choices=('aligned', 'rna', 'space', 'shuffle', 'encoder', 'encoder-shuffle', 'no-rna-logits', 'geometry-only'), default='aligned')
    parser.add_argument('--partition', choices=('refit', 'refit-matched', 'ward'), default='refit')
    parser.add_argument('--wgd-split', choices=('local', 'parent', 'rna', 'geometry', 'shuffle'), default='local')
    parser.add_argument('--partition-alternative', action='store_true')
    parser.add_argument('--partition-control', choices=('none', 'geometry-only'), default='none')
    parser.add_argument('--no-shrinkage', action='store_true')
    parser.add_argument('--collapsed-history', action='store_true')
    options = parser.parse_args()
    with np.load(options.input, allow_pickle=False) as archive:
        outputs = predict(archive, options)
    with open(options.output, 'wb') as stream:
        np.savez_compressed(stream, **outputs)


if __name__ == '__main__':
    main()
