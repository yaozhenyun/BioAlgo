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


def finalize(data, cal, template, desc, options, audit, discovery, test, split_valid):
    rows = data.order
    st = full_stats(data, rows, cal)
    k = 0 if template is None else len(template.delta)
    lab = np.full(data.s, -1, np.int32)
    scores, fractions = [], []
    count = [0, 0]
    track = dict(available=0, eligible=0, held=0, scored=0, nominations=0, fits=0, comparisons=0,
                 margins=[], chosen=0, retained=0, domain=0, deployed=0, changed=0)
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
        groups = list(dict.fromkeys((winner[can_label]-1).tolist()))
        read_template, read_winner, read_ok, read_g1, read_g2 = template, winner, can_label, g1, g2
        track['domain'] = int(can_label.sum())
        meta = getattr(data, 'wd_meta', None)
        if meta is not None and len(meta[3]) == cna.shape[1]:
            alternate = wd_deploy(data, cal, rows, st, cna, desc, options, can_label, track)
            if alternate is not None:
                read_template, read_winner, read_ok, read_g1, read_g2 = alternate
                old = np.full(data.s, -1, np.int32)
                for cid, group in enumerate(groups):
                    old[can_label & (winner == group+1)] = cid
                groups = list(dict.fromkeys((read_winner[read_ok]-1).tolist()))
                new = np.full(data.s, -1, np.int32)
                for cid, group in enumerate(groups):
                    new[read_ok & (read_winner == group+1)] = cid
                track['deployed'] = int(read_ok.sum())
                track['changed'] = int(np.count_nonzero(old != new))
        for cid, group in enumerate(groups):
            taken = read_ok & (read_winner == group+1)
            lab[rows[taken]] = cid
            prob, frac, num, den = history(data, cal, rows, st, read_template, group, taken, read_g1, read_g2, options.collapsed_history)
            scores.append(prob)
            if frac is not None:
                fractions.append(frac)
            count[0] += num
            count[1] += den
    else:
        cna = final_cna_readout(st, data.link, no_shrinkage=options.no_shrinkage)
    stages = None
    if not np.any(data.supplied) and options.mode not in ('no-rna-logits', 'geometry-only') and options.partition != 'ward':
        arm = getattr(options, 'inferred_refit', 'soft')
        if arm != 'parent':
            answer, stages = ir_experiment(data, cal, st, discovery, test, split_valid, lab, options, arm)
            if answer is not None:
                lab, scores, fractions, count, k = answer
            ir_emit(stages)
    del st
    identity = np.array_equal(rows, np.arange(data.s))
    if not identity:
        restored = np.empty_like(cna)
        restored[rows] = cna
        cna = restored
    call = np.isfinite(cna)
    scores = np.array(scores, dtype=np.float64)
    audit.emit(cal, lab, k, scores, fractions, count)
    if stages is None:
        wd_emit(track)
    # Export policy only: do not feed archive-wide flag availability into fitting.
    reported_refs = (cal.used & data.supplied) if np.any(data.supplied) else cal.used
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


# Inferred-reference clone-output experiment. All row indices into Stats are local;
# all row IDs passed to Data, Calibration and archive metadata are original indices.
@dataclass
class IRStages:
    eligible: int = 0
    starts: int = 0
    viable: int = 0
    nominations: int = 0
    attempts: int = 0
    compared: int = 0
    held_unassigned: int = 0
    compared_unassigned: int = 0
    accepted: int = 0
    survivors: int = 0
    new_labels: int = 0
    changed: int = 0
    row_bins: int = 0
    row_event_bins: int = 0
    row_event_supported: int = 0
    transfer_possible: int = 0
    transfer_attempted: int = 0
    transfer_compared: int = 0
    transfer_confirmed: int = 0
    transfer_bins: int = 0
    transfer_event_bins: int = 0
    transfer_event_supported: int = 0
    blocked_comparison: int = 0
    label_domain: int = 0
    row_gain: tuple = ()
    row_recurrence: tuple = ()
    transfer_gain: tuple = ()
    transfer_recurrence: tuple = ()


def ir_emit(a):
    # Roster eligibility and scored primary counts are reported separately below and by ID 30.
    record('intervention', 18, eligible=a.held_unassigned, selected=a.compared_unassigned, changed=0)
    record('intervention', 19, eligible=a.label_domain, selected=a.new_labels, changed=a.changed)
    record('intervention', 12, eligible=a.starts, selected=a.viable, changed=0)
    record('intervention', 13, eligible=a.nominations, selected=a.attempts, changed=0)
    record('intervention', 14, eligible=a.row_bins, selected=a.row_event_supported, changed=0,
           threshold=.001, **summary(a.row_gain))
    record('intervention', 15, eligible=a.row_event_bins, selected=a.row_event_supported, changed=0,
           threshold=0., **summary(a.row_recurrence))
    record('intervention', 16, eligible=a.transfer_possible, selected=a.transfer_attempted, changed=0)
    record('intervention', 27, eligible=a.transfer_bins, selected=a.transfer_event_supported, changed=0,
           threshold=.001, **summary(a.transfer_gain))
    record('intervention', 26, eligible=a.transfer_event_bins, selected=a.transfer_event_supported, changed=0,
           threshold=0., **summary(a.transfer_recurrence))
    record('branch_coverage', 26, eligible=1, selected=a.eligible)
    record('branch_coverage', 27, eligible=a.compared, selected=a.blocked_comparison)
    # ID 29 carries primary acceptance; intervention ID 30 carries the scored denominator.
    record('branch_coverage', 29, eligible=a.accepted, selected=a.survivors)
    record('branch_coverage', 30, eligible=a.transfer_attempted, selected=a.transfer_compared)
    record('branch_coverage', 31, eligible=a.transfer_compared, selected=a.transfer_confirmed)


def ir_log_fit(st, delta, gamma, fixed):
    k = len(delta)
    _, g1, g2 = moments(gamma)
    u, j = pool(st, g1, g2)
    p = gamma[~fixed].astype(np.float64)
    return float(np.sum(u*delta - .5*j*delta**2) + np.sum(p*priors(k) - xlogy(p, p)))


def ir_fit(st, seed, fixed, link, updates):
    best = None
    for _ in range(updates):
        _, g1, g2 = moments(seed)
        u, j = pool(st, g1, g2)
        tpl, penalty = segment(u, j, link)
        next_gamma = assign(st, tpl.delta, fixed)
        value = ir_log_fit(st, tpl.delta, next_gamma, fixed) - penalty
        if not math.isfinite(value):
            break
        if best is not None and value <= best.score + 1e-7:
            break
        best = Fit(tpl, next_gamma, value)
        if np.max(np.abs(next_gamma-seed), initial=0.) < .002:
            break
        seed = next_gamma
    return best


def ir_init(fixed):
    p = np.broadcast_to(np.exp(priors(1)), (len(fixed), 5)).astype(np.float32).copy()
    p[fixed] = (1., 0., 0., 0., 0.)
    return p


def ir_members(p, g1, fixed, deployment):
    win = np.argmax(p, axis=1)
    largest = p[np.arange(len(p)), win]
    runner = np.partition(p, -2, axis=1)[:, -2]
    frac = factor(g1[np.arange(len(p)), np.maximum(win-1, 0)], largest)
    ok = ~fixed & (win > 0) & (largest >= .55) & (largest-runner >= .10)
    if deployment:
        ok &= frac >= .50
    return win, ok


def ir_panel_bins(data):
    present = []
    for panel in ('A', 'V'):
        b = np.zeros(data.b, bool)
        for _, target, _ in data.tiles[panel]:
            b[target] = True
        present.append(b)
    return present[0] & present[1]


def ir_seed_split(st, one, fixed, link, dual):
    # Two training-only nominations: strongest broad run and strongest fine window.
    _, g1, _ = moments(one.gamma)
    u, j = pool(st, g1, g1)
    support = dual & (j[0] > 0)
    broad, fine = [], []
    for l, h in runs(support, link):
        broad.append((l, h))
        for width in (2, 4, 8):
            if width < h-l:
                step = max(1, width//2)
                fine.extend((k, k+width) for k in range(l, h-width+1, step))
    best = []
    for windows in (broad, fine):
        top = None
        for lo in range(0, len(windows), 48):
            tile = np.asarray(windows[lo:lo+48], dtype=np.intp)
            l, h = tile.T
            a = np.zeros(len(tile))
            b = np.zeros_like(a)
            c = np.zeros_like(a)
            n = np.zeros_like(a)
            for r in range(0, len(fixed), BLOCK):
                sl = slice(r, r+BLOCK)
                weight = one.gamma[sl, 1:].sum(axis=1, dtype=np.float64)[:, None]
                v = st.v[sl].astype(np.float64)
                x = st.x[sl] - v*g1[sl]*one.template.delta[0]
                x[:, ~support] = 0.
                xp = np.cumsum(x, axis=1, dtype=np.float64)
                vp = np.cumsum(v, axis=1, dtype=np.float64)
                xp = np.column_stack((np.zeros(len(x)), xp))
                vp = np.column_stack((np.zeros(len(v)), vp))
                jj = vp[:, h]-vp[:, l]
                rr = factor(xp[:, h]-xp[:, l], np.sqrt(1.+jj))
                exposed = (jj > 0) & ~fixed[sl, None]
                w = weight*exposed
                a += (w*rr).sum(axis=0)
                b += (w*rr**2).sum(axis=0)
                c += w.sum(axis=0)
                n += np.count_nonzero(w > 0., axis=0)
            rank = np.where((c >= 4.) & (n >= 8), factor(b-factor(a*a, c), c), -np.inf)
            i = int(np.argmax(rank))
            if np.isfinite(rank[i]) and (top is None or rank[i] > top[0]):
                top = float(rank[i]), int(l[i]), int(h[i]), float(a[i]/c[i])
        if top is not None and top[0] > 1e-8:
            best.append(top)
    if not best:
        return None, 0
    variance, l, h, center = max(best, key=lambda z: z[0])
    z = np.zeros(len(fixed))
    for r in range(0, len(fixed), BLOCK):
        sl = slice(r, r+BLOCK)
        v = st.v[sl, l:h].astype(np.float64)
        u = st.x[sl, l:h].sum(axis=1, dtype=np.float64) - g1[sl, 0]*(v @ one.template.delta[0, l:h])
        z[sl] = u / np.sqrt(1.+v.sum(axis=1))
    s = np.clip(expit(2.*(z-center)/max(.25, math.sqrt(variance))), .05, .95)
    g = one.gamma
    return np.column_stack((g[:, 0], g[:, 1:]*(1.-s[:, None]), g[:, 1:]*s[:, None])).astype(np.float32), len(best)


def ir_event(tpl, link, dual):
    both = dual & np.all(tpl.j > 0, axis=0)
    edges = np.zeros(len(both)+1, bool)
    for pieces in tpl.parts:
        for l, h in pieces:
            edges[l] = edges[h] = True
    best = None
    for l, h in runs(both, link & ~edges[1:-1]):
        j = tpl.j[:, l:h].sum(axis=1)
        d = float(tpl.delta[1, l]-tpl.delta[0, l])
        z = abs(d)/math.sqrt(float((1./j).sum()))
        if abs(d) >= .08 and z >= 1.75 and (best is None or z > best[0]):
            best = (z, l, h, 1 if d > 0 else -1)
    return None if best is None else best[1:]


def ir_ward_labels(field):
    # Exact Ward on <=96 training representatives, linear distance workspace.
    n = len(field)
    if n < 6 or not np.any(np.ptp(field, axis=0) > 1e-7):
        return None
    center = np.empty((2*n-1, field.shape[1]), dtype=np.float64)
    center[:n] = field
    size = np.ones(2*n-1, dtype=np.intp)
    active = np.zeros(2*n-1, bool)
    active[:n] = True
    chain, merges = [], []
    for new in range(n, 2*n-1):
        if not chain:
            chain.append(int(np.argmax(active)))
        while True:
            i = chain[-1]
            ids = np.flatnonzero(active)
            ids = ids[ids != i]
            dv = center[ids]-center[i]
            distance = np.einsum('ij,ij->i', dv, dv)*size[i]*size[ids]/(size[i]+size[ids])
            best = int(np.argmin(distance))
            j = int(ids[best])
            if len(chain) > 1:
                prev = chain[-2]
                ip = int(np.searchsorted(ids, prev))
                if distance[ip] <= distance[best]:
                    j, best = prev, ip
                if j == prev:
                    del chain[-2:]
                    break
            chain.append(j)
        merges.append((float(distance[best]), i, j, new))
        size[new] = size[i]+size[j]
        center[new] = (size[i]*center[i]+size[j]*center[j])/size[new]
        active[i] = active[j] = False
        active[new] = True
    # Replay in increasing Ward cost; independently constructed branches can interleave.
    parent = np.arange(2*n-1)
    for _, i, j, new in sorted(merges, key=lambda z: (z[0], z[3]))[:n-2]:
        parent[i] = parent[j] = new
    labels = np.empty(n, np.intp)
    ids = {}
    for i in range(n):
        root = i
        while parent[root] != root:
            root = parent[root]
        labels[i] = ids.setdefault(root, len(ids))
    if len(ids) != 2 or min(np.bincount(labels, minlength=2)) < 2:
        return None
    return labels


@dataclass
class IRControl:
    center: np.ndarray
    fill: np.ndarray
    scale: np.ndarray
    origin: np.ndarray
    geometry: bool


def ir_geom(data, rows):
    return np.asarray(data.xy[rows], dtype=np.float64)


def ir_profile(st, link, no_shrinkage):
    return readout(st, link, no_shrinkage=no_shrinkage)


def ir_control_score(data, rows, st, control, fixed, no_shrinkage):
    if control.geometry:
        feature = ir_geom(data, rows)
        feature[~data.spatial[rows]] = control.origin
        feature = (feature-control.origin)/control.scale
    else:
        feature = ir_profile(st, data.link, no_shrinkage)
    out = np.zeros(len(rows), np.float64)
    for i in range(0, len(rows), BLOCK):
        sl = slice(i, i+BLOCK)
        f = feature[sl].astype(np.float64)
        f = np.where(np.isfinite(f), f, control.fill)
        dif = control.center[1]-control.center[0]
        out[sl] = (f-.5*control.center.sum(axis=0)) @ dif / max(1e-12, float(dif@dif))
    out[fixed] = 0.
    return out


def ir_control_train(data, rows, st, fixed, arm, options):
    geom = arm == 'geometry'
    dom = np.flatnonzero(~fixed)
    if len(dom) < 8:
        return None
    rep = dom[np.arange(min(len(dom), 96))*len(dom)//min(len(dom), 96)]
    if geom:
        field = ir_geom(data, rows[rep])
        origin = np.median(field, axis=0)
        scale = np.maximum(np.median(np.abs(field-origin), axis=0), 1e-6)
        field = (field-origin)/scale
        fill = np.zeros(2)
    else:
        # Representative profiles use the same unsupervised readout and callable bins.
        field = ir_profile(Stats(st.x[rep], st.v[rep]), data.link, options.no_shrinkage)
        valid = np.isfinite(field)
        fill = factor(np.where(valid, field, 0.).sum(axis=0, dtype=np.float64), valid.sum(axis=0))
        field = np.where(valid, field, fill)
        origin = np.zeros(0)
        scale = np.ones(0)
    labels = ir_ward_labels(field)
    if labels is None:
        return None
    center = np.stack([field[labels == j].mean(axis=0, dtype=np.float64) for j in (0, 1)])
    return IRControl(center, fill, scale, origin, geom)


def ir_control_gamma(data, rows, st, ctrl, k, fixed, no_shrinkage):
    if ctrl.geometry:
        fixed = fixed | ~data.spatial[rows]
    if k == 1:
        p = np.broadcast_to([.35, .05, .15, .30, .15], (len(rows), 5)).astype(np.float32).copy()
    else:
        z = ir_control_score(data, rows, st, ctrl, fixed, no_shrinkage)
        s = expit(10.*z)
        w = np.array([.05, .15, .30, .15])
        p = np.column_stack((np.full(len(rows), .35), (1.-s[:, None])*w, s[:, None]*w)).astype(np.float32)
    p[fixed] = 0.
    p[fixed, 0] = 1.
    return p


def ir_freeze(data, rows, cal, dual, options, arm, a, section=False):
    if len(rows) < 8:
        return None
    st = full_stats(data, rows, cal)
    fixed = cal.used[rows] | (data.depth[rows] <= 0) | ~active_rows(st)
    if arm == 'geometry':
        fixed |= ~data.spatial[rows]
    if np.count_nonzero(~fixed) < 8:
        return None
    if not section:
        a.eligible = 1
    a.starts += 1
    ctrl = None
    if arm == 'soft':
        one = ir_fit(st, ir_init(fixed), fixed, data.link, 2 if section else 4)
        if one is None:
            return None
        a.viable += 1
        seed, nominations = ir_seed_split(st, one, fixed, data.link, dual)
        if seed is None:
            return None
        a.starts += 1
        a.nominations += nominations
        a.attempts += 1
        two = ir_fit(st, seed, fixed, data.link, 2 if section else 4)
        if two is None:
            return None
        a.viable += 1
    else:
        ctrl = ir_control_train(data, rows, st, fixed, arm, options)
        if ctrl is None:
            return None
        candidates = []
        for k in (1, 2):
            gamma = ir_control_gamma(data, rows, st, ctrl, k, fixed, options.no_shrinkage)
            _, g1, g2 = moments(gamma)
            tpl, penalty = segment(*pool(st, g1, g2), data.link)
            candidates.append(Fit(tpl, gamma, ir_log_fit(st, tpl.delta, gamma, fixed)-penalty))
        one, two = candidates
        a.viable += 1
        a.nominations += 1
        a.attempts += 1
    evt = ir_event(two.template, data.link, dual)
    if evt is None:
        return None
    p, g1, _ = moments(two.gamma)
    win, ok = ir_members(p, g1, fixed, False)
    lo, hi, _ = evt
    hits = np.zeros(len(rows), bool)
    for i in range(0, len(rows), BLOCK):
        sl = slice(i, i+BLOCK)
        hits[sl] = (st.v[sl, lo:hi] > 0).any(axis=1)
    good = ok & hits
    if min(np.bincount(win[good], minlength=3)[1:]) < 3:
        return None
    overlap = 0
    for s in np.unique(data.sections[rows[good]]):
        num = np.bincount(win[good & (data.sections[rows] == s)], minlength=3)
        overlap += int(min(num[1:]) >= 3)
    return one.template, two.template, evt, overlap >= 2, ctrl


def ir_logscore(st, gamma, tpl):
    _, a, b = moments(gamma)
    u, j = pool(st, a, b)
    return float(np.sum(u*tpl.delta - .5*j*tpl.delta**2))


def ir_recurrence(data, evt, u, j, pair, scalars):
    l, h, sign = evt
    width = h-l
    common = np.all(pair >= 2, axis=0) & np.all(j > 0, axis=0)
    c = np.r_[0, np.cumsum(common, dtype=np.int64)]
    sup = np.r_[0, np.cumsum(np.minimum(pair[0], pair[1]), dtype=np.int64)]
    up = np.column_stack((np.zeros(2), np.cumsum(u*common, axis=1)))
    jp = np.column_stack((np.zeros(2), np.cumsum(j*common, axis=1)))

    def signed(a, b):
        w = jp[:, b]-jp[:, a]
        if np.any(w <= 0):
            return None
        return sign*float(np.diff((up[:, b]-up[:, a])/w)[0])/math.sqrt(float((1./w).sum()))

    has = int(c[h]-c[l])
    z = signed(l, h)
    if z is None or has*2 < width:
        return None
    shuffles = []
    for a0, b0 in runs(np.ones(data.b, bool), data.link):
        if not a0 <= l < h <= b0:
            continue
        for a in range(a0, b0-width+1):
            b = a+width
            if a < h and b > l:
                continue
            if int(c[b]-c[a]) != has or abs(int(sup[b]-sup[a]-sup[h]+sup[l])) > max(2, int(.25*(sup[h]-sup[l]))):
                continue
            zz = signed(a, b)
            if zz is not None:
                shuffles.append(abs(zz))
        break
    if len(shuffles) < 9:
        # Degenerate spatial shuffle (e.g. whole chromosome): same interval, permute
        # joint moments in rank strata of independently estimated A-panel exposure.
        mx, mv, av, g1, g2 = scalars
        if len(av) >= 8:
            strata = np.array_split(np.argsort(av, kind='stable'), max(1, len(av)//8))
            rng = np.random.default_rng(312)
            for _ in range(31):
                idx = np.arange(len(av))
                for s in strata:
                    idx[s] = rng.permutation(s)
                w = g2[idx].T @ mv
                if np.all(w > 0):
                    v = (g1[idx].T @ mx)/w
                    shuffles.append(abs(float(v[1]-v[0]))/math.sqrt(float((1./w).sum())))
    if not shuffles:
        return None
    threshold = max(1.645, float(np.quantile(shuffles, .90)))
    return z-threshold


def ir_compare(data, cal, test, fit, dual, options, old, a, transfer=False):
    one, two, evt, _, ctrl = fit
    l, h, _ = evt
    u, j = np.zeros((2, data.b)), np.zeros((2, data.b))
    pair = np.zeros((2, data.b), np.int64)
    nrows = nbins = previously = candidate_event = event_supported = 0
    side = np.zeros(3, dtype=np.int64)
    bank = [[] for _ in range(5)]
    ll0 = ll1 = 0.
    for rr in chunks(test, ROW):
        ya, aa = aggregate(data, rr, cal.q, 'A')
        ma = aa.sum(axis=1, dtype=np.float64)
        dep = ya.sum(axis=1, dtype=np.float64)
        mul = factor(dep, ma)
        ea = aa*mul[:, None]
        xa, va = statistics(ya, ea, cal.t)
        sta = Stats(xa, va)
        fixed = (dep <= 0) | (ma <= 0) | cal.used[rr]
        if ctrl is None:
            g_one = assign(sta, one.delta, fixed)
            g_two = assign(sta, two.delta, fixed)
        else:
            g_one = ir_control_gamma(data, rr, sta, ctrl, 1, fixed, options.no_shrinkage)
            g_two = ir_control_gamma(data, rr, sta, ctrl, 2, fixed, options.no_shrinkage)
        yv, av = aggregate(data, rr, cal.q, 'V')
        ev = av*mul[:, None]
        domain = (ev > 0) & dual & ~fixed[:, None]
        xv, vv = statistics(yv, np.where(domain, ev, 0.), cal.t)
        sv = Stats(xv, vv)
        common_rows = domain.any(axis=1)
        nrows += int(common_rows.sum())
        nbins += int(domain.sum())
        if not transfer:
            previously += int(np.count_nonzero(common_rows & (old[rr] < 0)))
        ll0 += ir_logscore(sv, g_one, one)
        ll1 += ir_logscore(sv, g_two, two)
        p, g1, g2 = moments(g_two)
        win, ok = ir_members(p, g1, fixed, False)
        eligible_event = domain[:, l:h].any(axis=1) & (ea[:, l:h] > 0).any(axis=1)
        good = ok & eligible_event
        candidate_event += int(domain[:, l:h].sum())
        event_supported += int(domain[good, l:h].sum())
        side += np.bincount(win[good], minlength=3)
        # Scoring contrast uses frozen soft membership/dilution, with a common row
        # eligibility mask defined from assignment evidence and assay exposure.
        observed_rows = np.flatnonzero(good)
        bank_rows = observed_rows
        fu, fj = pool(sv, g1, g2, observed_rows)
        u += fu
        j += fj
        for k in (0, 1):
            pair[k] += domain[observed_rows[win[observed_rows] == k+1]].sum(axis=0)
        # statistics() zeros both moments off the V domain. The event slice of
        # the same moments and same rows goes into the paired shuffle bank.
        for store, value in zip(bank, (xv[bank_rows, l:h].sum(axis=1), vv[bank_rows, l:h].sum(axis=1),
                                       ea[bank_rows, l:h].sum(axis=1), g1[bank_rows], g2[bank_rows])):
            store.append(value)
        if hasattr(a, 'recurrence_domains'):
            keep_before = ok & common_rows
            obs_mask = np.zeros(len(rr), bool)
            null_mask = np.zeros(len(rr), bool)
            obs_mask[observed_rows] = True
            null_mask[bank_rows] = True
            a.recurrence_domains[0] += int(domain[keep_before | obs_mask | null_mask, l:h].sum())
            a.recurrence_domains[1] += int(domain[obs_mask & null_mask, l:h].sum())
            a.recurrence_domains[2] += int(domain[keep_before ^ obs_mask, l:h].sum())
            a.recurrence_domains[3] += int(domain[obs_mask ^ null_mask, l:h].sum())
    if not nbins or nrows < 6:
        return False
    margin = (ll1-max(0., ll0))/nbins
    rec = None
    if min(side[1:]) >= 3:
        # The null's row sufficient statistics must use exactly the same jointly
        # supported bins as the observed contrast. Reaggregate only if needed.
        common = np.all(pair >= 2, axis=0) & np.all(j > 0, axis=0)
        scalars = tuple(np.concatenate(s, axis=0) for s in bank)
        if not common[l:h].all():
            # Distinct interval shuffles remain valid; no incompatible row-shuffle.
            scalars = (np.empty(0),)*5
        rec = ir_recurrence(data, evt, u, j, pair, scalars)
    passed = margin > .001 and rec is not None and rec > 0.
    if transfer:
        a.transfer_compared = 1
        a.transfer_bins, a.transfer_event_bins, a.transfer_event_supported = nbins, candidate_event, event_supported
        a.transfer_gain = (margin,)
        a.transfer_recurrence = () if rec is None else (rec,)
        a.transfer_confirmed = int(passed)
    else:
        a.compared = 1
        a.compared_unassigned = previously
        a.row_bins, a.row_event_bins, a.row_event_supported = nbins, candidate_event, event_supported
        a.row_gain = (margin,)
        a.row_recurrence = () if rec is None else (rec,)
    return passed


def ir_folds(data, discovery, test):
    # Commit to blocks and a single receiver using observations available before
    # count fitting: section roster, coordinate validity and ordered positions.
    n = data.s
    block = np.zeros(n, bool)
    receiving = None
    options = []
    for sec in np.unique(data.sections):
        positions = np.flatnonzero(data.sections[data.order] == sec)
        rr = data.order[positions]
        if len(rr) >= 12 and n-len(rr) >= 18:
            options.append((len(rr), int(positions[0]), sec))
        valid = rr[data.spatial[rr]]
        if len(valid) >= 18:
            xy = data.xy[valid]
            j = int(np.argmax(np.ptp(xy, axis=0)))
            order = np.argsort(xy[:, j], kind='stable')
            block[valid[order[-max(6, len(valid)//3):]]] = True
    if options:
        receiving = max(options, key=lambda z: (z[0], -z[1]))[2]
    blocked = np.count_nonzero(~block[discovery]) >= 16 and np.count_nonzero(block[test]) >= 8
    if blocked:
        return discovery[~block[discovery]], test[block[test]], receiving, True
    return discovery, test, receiving, False


def ir_deploy(data, cal, st, fit, options, old, a):
    rows = data.order
    _, two, evt, _, ctrl = fit
    l, h, sign = evt
    fixed = cal.used[rows] | (data.depth[rows] <= 0) | ~active_rows(st)
    if ctrl is not None and ctrl.geometry:
        fixed |= ~data.spatial[rows]
    if ctrl is None:
        gamma = assign(st, two.delta, fixed)
    else:
        gamma = ir_control_gamma(data, rows, st, ctrl, 2, fixed, options.no_shrinkage)
    _, g1, g2 = moments(gamma)
    tpl, _ = segment(*pool(st, g1, g2), data.link)
    if ctrl is None:
        gamma = assign(st, tpl.delta, fixed)
    p, g1, g2 = moments(gamma)
    w, ok = ir_members(p, g1, fixed, True)
    supported = np.zeros(len(rows), bool)
    event_count = np.zeros((2, h-l), np.int64)
    for i in range(0, len(rows), BLOCK):
        sl = slice(i, i+BLOCK)
        x = st.v[sl, l:h] > 0
        supported[sl] = x.any(axis=1)
        for k in (0, 1):
            event_count[k] += x[ok[sl] & (w[sl] == k+1)].sum(axis=0)
    chosen = ok & supported
    if min(np.bincount(w[chosen], minlength=3)[1:]) < 3:
        return None
    valid = np.all(event_count >= 2, axis=0) & np.all(tpl.j[:, l:h] > 0, axis=0)
    if 2*int(valid.sum()) < h-l:
        return None
    contrast = sign*(tpl.delta[1, l:h]-tpl.delta[0, l:h])
    if float(np.mean(contrast[valid])) < .08:
        return None
    labels = np.full(data.s, -1, dtype=np.int32)
    scores, fractions, counts = [], [], [0, 0]
    groups = list(dict.fromkeys((w[ok]-1).tolist()))
    for cid, group in enumerate(groups):
        take = ok & (w == group+1)
        labels[rows[take]] = cid
        prob, frac, num, den = history(data, cal, rows, st, tpl, group, take, g1, g2, options.collapsed_history)
        scores.append(prob)
        if frac is not None:
            fractions.append(frac)
        counts[0] += num
        counts[1] += den
    a.survivors = 1
    a.new_labels = int(np.count_nonzero((old < 0) & (labels >= 0)))
    # Count partition changes after best two-group label alignment; ID renames alone
    # are not changed assignments. Parent IDs, if any, are capped at four.
    from scipy.optimize import linear_sum_assignment
    shared = (old >= 0) & (labels >= 0)
    overlap = np.zeros((max(1, int(old.max(initial=-1))+1), len(groups)), np.int64)
    np.add.at(overlap, (old[shared], labels[shared]), 1)
    x, y = linear_sum_assignment(-overlap)
    a.changed = int(np.count_nonzero((old >= 0) | (labels >= 0))-overlap[x, y].sum())
    return labels, scores, fractions, counts, len(groups)


def ir_section_transfer(data, receiver, dual, options, arm, a):
    if receiver is None:
        return False, None
    outside = data.sections[data.order] != receiver
    src, dst = data.order[outside], data.order[~outside]
    if len(dst) < 12:
        return False, None
    a.transfer_possible = 1
    if np.count_nonzero(data.depth[src] > 0) < 12:
        return False, None
    tcal = calibrate(data, src, options.no_shrinkage)
    transfer = ir_freeze(data, src, tcal, dual, options, arm, a, section=True)
    if transfer is None:
        return False, None
    a.transfer_attempted = 1
    confirmed = ir_compare(data, tcal, dst, transfer, dual, options, None, a, transfer=True)
    return confirmed, transfer[2]


def ir_experiment(data, cal, st, discovery, test, split_valid, old, options, arm):
    a = IRStages()
    a.recurrence_domains = [0, 0, 0, 0]
    a.transfer_compatible = 0
    a.transfer_compatibility_checked = 0
    result = ir_run_experiment(data, cal, st, discovery, test, split_valid, old, options, arm, a)
    eligible, shared, changed, mismatch = a.recurrence_domains
    record('intervention', 28, eligible=eligible, selected=shared, changed=changed,
           statistic_max=mismatch)
    record('branch_coverage', 25, selected=a.transfer_compatible,
           eligible=a.transfer_compatibility_checked)
    adopted = int(result is not None)
    # Only a scored primary comparison creates an adoption decision.
    record('intervention', 30, eligible=a.compared, selected=adopted, changed=adopted)
    return result, a


def ir_run_experiment(data, cal, st, discovery, test, split_valid, old, options, arm, a):
    dual = ir_panel_bins(data)
    if not dual.any():
        return None
    train, held, receiver, blocked = ir_folds(data, discovery, test)
    # Finish the source-only comparison before fitting any primary model. The
    # small event tuple is the only part of the transfer fit kept for deployment.
    transferred, transfer_event = ir_section_transfer(data, receiver, dual, options, arm, a)
    if not split_valid or len(discovery) < 8 or len(test) < 6 or np.intersect1d(discovery, test).size:
        return None
    a.label_domain = int(data.s)
    fold = calibrate(data, train, options.no_shrinkage) if blocked else cal
    # Count originally unassigned spots with independent assay support even if
    # all starts fail. This support count never ranks fits or chooses folds.
    for rr in chunks(held, ROW):
        ya, aa = aggregate(data, rr, fold.q, 'A')
        _, av = aggregate(data, rr, fold.q, 'V')
        available = (ya.sum(axis=1) > 0) & (aa.sum(axis=1) > 0) & ((av > 0) & dual).any(axis=1)
        a.held_unassigned += int(np.count_nonzero(available & ~fold.used[rr] & (old[rr] < 0)))
    fit = ir_freeze(data, train, fold, dual, options, arm, a)
    if fit is None:
        return None
    passed = ir_compare(data, fold, held, fit, dual, options, old, a)
    a.blocked_comparison = int(blocked and a.compared)
    if fit[3]:
        if transfer_event is not None:
            a.transfer_compatibility_checked = 1
            first, second = fit[2], transfer_event
            lo, hi = max(first[0], second[0]), min(first[1], second[1])
            a.transfer_compatible = int(2*(hi-lo) >= min(first[1]-first[0], second[1]-second[0]))
        passed = passed and transferred and bool(a.transfer_compatible)
    if not passed:
        return None
    a.accepted = 1
    return ir_deploy(data, cal, st, fit, options, old, a)


def predict(archive, options):
    data = Data(archive)
    if np.any(data.supplied) and options.partition == 'refit' and getattr(options, 'wgd_split', 'local') != 'parent':
        xy = np.asarray(archive['coordinates'], dtype=np.float64)
        valid = np.asarray(archive.get('spatial_valid_mask', np.ones(data.s, bool)), dtype=bool) & np.isfinite(xy).all(axis=1)
        b = np.asarray(archive['gene_to_bin'], dtype=np.intp)
        chrom = np.asarray(archive['chromosomes']).astype(str)
        bc = np.full(len(archive['bin_starts']), '', dtype=chrom.dtype) if 'bin_starts' in archive else np.full(int(b.max())+1 if len(b) else 0, '', dtype=chrom.dtype)
        mapped = (b >= 0) & (b < len(bc))
        bc[b[mapped]] = chrom[mapped]
        data.wd_meta = np.asarray(archive['section_ids']), xy, valid, bc
    audit = Audit()
    hold = np.zeros(data.s, bool)
    hold[data.order[2::3]] = True
    hold[data.supplied] = False
    train, test = data.order[~hold[data.order]], data.order[hold[data.order]]
    discovery = train
    disable_split = not np.any(data.depth[train] > 0)
    if disable_split:
        train = data.order
    cal = calibrate(data, train, options.no_shrinkage)
    desc = descriptors(archive, data, options.mode, audit)
    template = None if disable_split else select(data, train, test, cal, desc, options, audit)
    return finalize(data, cal, template, desc, options, audit, discovery, test, not disable_split)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--mode', choices=('aligned', 'rna', 'space', 'shuffle', 'encoder', 'encoder-shuffle', 'no-rna-logits', 'geometry-only'), default='aligned')
    parser.add_argument('--partition', choices=('refit', 'refit-matched', 'ward'), default='refit')
    parser.add_argument('--wgd-split', choices=('local', 'parent', 'rna', 'geometry', 'shuffle'), default='local')
    parser.add_argument('--no-shrinkage', action='store_true')
    parser.add_argument('--collapsed-history', action='store_true')
    parser.add_argument('--inferred-refit', choices=('soft', 'parent', 'ward', 'geometry'), default='soft')
    options = parser.parse_args()
    with np.load(options.input, allow_pickle=False) as archive:
        outputs = predict(archive, options)
    with open(options.output, 'wb') as stream:
        np.savez_compressed(stream, **outputs)


if __name__ == '__main__':
    main()
