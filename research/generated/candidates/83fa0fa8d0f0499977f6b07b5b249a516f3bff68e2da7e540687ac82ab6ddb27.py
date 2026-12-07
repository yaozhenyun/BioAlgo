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
        self.graph_rows = self.image_rows = self.image_row_changes = 0
        self.legacy_selector = False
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
        record('intervention', 27, eligible=self.graph_rows, selected=self.image_rows, changed=self.image_row_changes)
        if self.legacy_selector:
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
        if self.legacy_selector:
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
        for j, (panel_good, ratio, es) in enumerate(parts):
            # Keep panel-specific observability for the contrast; burden stays joint.
            z[j][l:l+rr.size] = np.where(panel_good, ratio, np.nan)
            cost = np.where(joint, np.maximum(0., np.abs(ratio)-1./np.sqrt(np.maximum(es, 4.))-.10)**2, 0.)
            burden[l:l+rr.size, j] = np.divide(cost.sum(axis=1), nw, out=np.full(rr.size, np.nan), where=rankable)
    return burden, z


@dataclass
class Calibration:
    used: np.ndarray
    q: np.ndarray
    t: np.ndarray


def calibrate(data, train, no_shrinkage, *, supplied_mode):
    used = np.zeros(data.s, dtype=bool)
    if not data.g:
        return Calibration(used, np.empty(0, dtype=np.float64), np.full(data.b, 2.))
    positive = train[data.depth[train] > 0]
    qv = fit_q(data, positive, np.full(data.g, 1./data.g))
    # The caller binds reference policy; calibration reads flags only on fit rows.
    if supplied_mode:
        supplied = positive[data.supplied[positive]]
        if not supplied.size:
            # Virtual CNA baseline only: no identified normals or fitted normal dispersion.
            return Calibration(used, qv, np.full(data.b, 2.))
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
                counts = np.zeros((2, 2, zz[0].shape[1]), dtype=np.intp)
                sums = np.zeros(counts.shape, dtype=np.float64)
                for j, z in enumerate(zz):
                    for k, group in enumerate((inside, outside)):
                        for l in range(0, group.size, ROW):
                            values = z[group[l:l+ROW]]
                            finite = np.isfinite(values)
                            counts[j, k] += finite.sum(axis=0)
                            sums[j, k] += np.sum(np.where(finite, values, 0.), axis=0, dtype=np.float64)
                w_ok = np.all(counts >= 3, axis=(0, 1))
                if w_ok.any():
                    means = sums[:, :, w_ok] / counts[:, :, w_ok]
                    diff = means[:, 1] - means[:, 0]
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


def descriptors(archive, data, mode, audit, *, scopes=()):
    if not bool(archive['image_available']):
        return None
    rgb = archive['image_rgb']
    if not rgb.size:
        return None
    ic = archive['image_coordinates']
    good = archive['image_mask'] & np.isfinite(ic).all(axis=1) & (ic[:, 0] >= 0) & (ic[:, 1] >= 0) & (ic[:, 0] < rgb.shape[1]) & (ic[:, 1] < rgb.shape[0])
    rows_by_scope = tuple(rows[good[rows]] for rows in (scopes or (data.order,)))
    audit.image_eligible = sum(int(rows.size) for rows in rows_by_scope)
    centers = np.zeros((data.s, 2), dtype=np.intp)
    desc = np.full((data.s, 16), np.nan, dtype=np.float32)
    valid_by_scope = []
    for rows in rows_by_scope:
        centers[rows] = np.ceil(ic[rows]-.5).astype(np.intp)
        # Registered patch-local transforms: no section statistic is fitted or transferred.
        for i in rows:
            a = stain_patch(rgb, centers[i], 2)
            b = stain_patch(rgb, centers[i], 6)
            if a is not None and b is not None:
                desc[i] = np.r_[a, b]
        valid_by_scope.append(rows[np.isfinite(desc[rows, 0])])
    audit.described = sum(int(valid.size) for valid in valid_by_scope)
    if mode in ('rna', 'space', 'no-rna-logits', 'geometry-only'):
        return None
    if mode in ('encoder', 'encoder-shuffle') and audit.described:
        encoded = None
        for valid in valid_by_scope:
            if valid.size:
                block = encoder_desc(rgb, centers, valid, data.s)
                if encoded is None:
                    encoded = block
                else:
                    encoded[valid] = block[valid]
                    del block
        desc = encoded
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
            base_weights = np.zeros(6, dtype=weights.dtype)
            image_at_dst = False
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
                    image_at_dst = True
                    if donors is not None:
                        ri, rj = donors[ri], donors[rj]
                    if desc.ndim == 3:
                        # Distance is the mean half-cosine distance across both scales.
                        di = np.clip(.5*(1.-np.sum(desc[ri]*desc[rj], axis=1, dtype=np.float64).mean()), 0., 1.)
                    else:
                        di = np.mean(np.abs(desc[ri]-desc[rj]), dtype=np.float64)
                    h = 1.-.8*min(1., float(di)/.25)
                denom += w
                base_weights[z] = w
                weights[i, z] = w*h
            if denom > 0.:
                # Keep the actual attenuation rule: both arms divide by the same RNA-only mass.
                weights[i] /= denom
                audit.graph_rows += 1
                if image_at_dst:
                    audit.image_rows += 1
                    base_weights /= denom
                    difference = np.abs(weights[i].astype(np.float64) - base_weights)
                    changed = int(np.count_nonzero(difference))
                    audit.edge_changes += changed
                    audit.edge_change_sum += float(difference.sum())
                    audit.image_row_changes += int(changed > 0)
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
    audit.legacy_selector = True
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


def emitted_states(gamma, fixed):
    p, g1, g2 = moments(gamma)
    winner = np.argmax(p, axis=1)
    win_p = p[np.arange(len(p)), winner]
    runner = np.partition(p, -2, axis=1)[:, -2]
    purity = factor(g1[np.arange(len(p)), np.maximum(winner-1, 0)].astype(np.float64), win_p.astype(np.float64))
    labels = np.where((winner > 0) & (win_p >= .55) & (win_p-runner >= .10) & (purity >= .50) & ~fixed,
                      winner-1, -1)
    return labels, g1, g2


def deployment_prefix(st, lineage, seeds, fixed, supported, graph, link, disable_rna, audit, monitor):
    for length in range(len(lineage), -1, -1):
        edge = lineage[length-1] if length else None
        template = edge.child if edge is not None else lineage[0].parent
        audit.full_attempts += 1
        monitor.deployed += int(edge is not None)
        fit, changed = fit_start(st, template.delta, seeds, fixed, supported, graph, link, disable_rna)
        audit.full_updates += int(changed)
        if fit is not None:
            current = fit.template
            gamma = assign(st, current.delta, fixed, graph, moments(fit.gamma)[0], disable_rna)
            labels, g1, g2 = emitted_states(gamma, fixed)
            ok = np.any(labels >= 0)
            for e in lineage[:length]:
                sl = slice(e.lo, e.hi)
                weight = np.minimum(current.j[e.left, sl], current.j[e.right, sl])
                signed = e.direction*(current.delta[e.right, sl]-current.delta[e.left, sl])
                ok = (ok and np.all(weight > 0.) and np.dot(weight, signed) > .03*weight.sum() and
                      np.count_nonzero(labels == e.left) >= 3 and np.count_nonzero(labels == e.right) >= 3)
            if ok:
                audit.full_viable = 1
                if edge is not None:
                    before = assign(st, edge.parent.delta, fixed, disable_rna=disable_rna)
                    before_labels = emitted_states(before, fixed)[0]
                    monitor.change_eligible = int(np.count_nonzero(~fixed))
                    monitor.changed = int(np.count_nonzero((before_labels != labels) & ~fixed))
                return current, gamma
        monitor.refit_lost += int(edge is not None)
    return None, None


def finalize(data, cal, template, desc, options, audit, lineage=(), monitor=None):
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
            if lineage:
                template, gamma = deployment_prefix(st, lineage, seeds, fixed, supported, graph, data.link,
                                                     disable_rna, audit, monitor)
            else:
                audit.full_attempts = 1
                fit, changed = fit_start(st, template.delta, seeds, fixed, supported, graph, data.link, disable_rna)
                audit.full_updates = int(changed)
                if fit is None:
                    gamma = assign(st, template.delta, fixed, disable_rna=disable_rna)
                else:
                    audit.full_viable = 1
                    template, gamma = fit.template, fit.gamma
        else:
            gamma = assign(st, template.delta, fixed, disable_rna=disable_rna)
        del feat
    k = 0 if template is None else len(template.delta)
    if k:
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
    # The actual fitted references already respect the selected production policy.
    reported_refs = cal.used
    return dict(relative_cna=cna, callable_mask=call, clone_labels=lab, wgd_clone_ids=np.arange(scores.size, dtype=np.int32),
                wgd_score=scores, normal_reference_mask=reported_refs)


@dataclass
class Sibling:
    parent: Template
    child: Template
    left: int
    right: int
    lo: int
    hi: int
    direction: float
    placebo: int
    carriers: float


class SplitAudit:
    def __init__(self):
        self.scope = 0
        self.anchor_eligible = self.anchor = self.starts = self.pairs = self.compared = 0
        self.confirmed = self.rejected = self.refit_lost = 0
        self.guard_tested = self.ancestor_blocked = 0
        self.rows = self.entries = self.unsupported = 0
        self.deployed = self.changed = self.change_eligible = 0
        self.tried = 0
        self.margins = []

    def emit(self, data, cal):
        record('intervention', 12, selected=int(self.scope != 0), eligible=1, changed=0,
               statistic_median=int(self.scope))
        record('intervention', 13, selected=int(self.anchor), eligible=int(self.anchor_eligible), changed=0)
        record('intervention', 14, selected=int(self.starts), eligible=int(self.tried), changed=0)
        record('intervention', 15, selected=int(self.pairs), eligible=int(self.starts), changed=0)
        record('intervention', 16, selected=int(self.compared), eligible=int(self.pairs), changed=0,
               **summary(self.margins))
        record('intervention', 17, selected=int(self.confirmed), eligible=int(self.compared), changed=0)
        record('intervention', 18, selected=int(self.rejected), eligible=int(self.guard_tested), changed=0)
        record('intervention', 25, selected=int(self.ancestor_blocked), eligible=int(self.confirmed), changed=0)
        record('intervention', 19, selected=int(self.refit_lost), eligible=int(self.deployed), changed=0)
        record('intervention', 20, selected=int(self.change_eligible), eligible=int(data.s), changed=int(self.changed))
        record('branch_coverage', 21, selected=int(self.rows), eligible=int(data.s))
        record('branch_coverage', 22, selected=int(self.entries), eligible=int(data.s*data.b))
        record('branch_coverage', 23, selected=int(self.unsupported), eligible=int(self.entries*self.pairs))
        record('branch_coverage', 24, selected=int(np.count_nonzero(cal.used)), eligible=int(data.s))


def aligned_array(data, archive, names, shape):
    for name in names:
        obj = getattr(data, name, None)
        if isinstance(obj, np.ndarray) and obj.shape == shape:
            return obj
    for name in names:
        if name in archive.files:
            obj = archive[name]
            if obj.shape == shape:
                return obj
    return None


def geometry(data, archive):
    xy = aligned_array(data, archive, ('coords', 'xy', 'coordinates', 'spot_coords', 'spatial_coords', 'spot_xy', 'spatial'), (data.s, 2))
    sec = aligned_array(data, archive, ('section', 'sections', 'section_ids', 'section_id', 'spot_section', 'spot_section_ids', 'spot_sections'), (data.s,))
    valid = aligned_array(data, archive, ('spatial_valid_mask',), (data.s,))
    if xy is None:
        xy = np.full((data.s, 2), np.nan)
    elif valid is not None:
        # Carry validity through all geometry consumers as unavailable coordinates.
        xy = np.where(valid.astype(bool, copy=False)[:, None], xy, np.nan)
    if sec is None:
        sec = np.zeros(data.s, dtype=np.int8)
    return xy, sec


def discover_fold(data, xy, sec):
    pos = data.depth > 0
    order = data.order
    target = np.count_nonzero(pos) / 3.

    def acceptable(hold):
        return np.count_nonzero(pos & hold) >= 2 and np.count_nonzero(pos & ~hold) >= 6

    # Choose one entire section by depth support, never by observed departures.
    best = None
    for ordinal, section in enumerate(np.unique(sec)):
        hold = sec == section
        if acceptable(hold):
            key = (abs(float(np.count_nonzero(pos & hold))-target), ordinal)
            if best is None or key < best[0]:
                best = key, hold
    if best is not None:
        hold = best[1]
        return order[~hold[order]], order[hold[order]], 3
    for phase in (0, 2, 1):
        hold = np.zeros(data.s, dtype=bool)
        for section in np.unique(sec):
            ii = order[(sec[order] == section) & np.all(np.isfinite(xy[order]), axis=1)]
            if ii.size < 6:
                continue
            z = xy[ii].astype(np.float64)
            axis = int(np.argmax(np.ptp(z, axis=0)))
            if np.ptp(z[:, axis]) == 0:
                continue
            boundary = np.quantile(z[:, axis], (1./3., 2./3.))
            # Equal coordinates stay in the same block, including at the cut.
            block = np.searchsorted(boundary, z[:, axis], side='right')
            hold[ii[block == phase]] = True
        if acceptable(hold):
            return order[~hold[order]], order[hold[order]], 2
    for phase in (2, 1, 0):
        hold = np.zeros(data.s, dtype=bool)
        hold[order[phase::3]] = True
        if acceptable(hold):
            return order[~hold[order]], order[hold[order]], 1
    return order, order[:0], 0


def protected_fold(data):
    order = data.order
    hold = np.zeros(data.s, dtype=bool)
    hold[order[2::3]] = True
    hold[data.supplied] = False
    return order[~hold[order]], order[hold[order]]


def nomination_edges(xy, sec, permitted, shuffled):
    from scipy.spatial import cKDTree
    n = len(permitted)
    indices = np.broadcast_to(np.arange(n)[:, None], (n, 6)).copy()
    weights = np.zeros((n, 6), np.float32)
    for section in np.unique(sec):
        ii = np.flatnonzero(permitted & (sec == section) & np.isfinite(xy).all(axis=1))
        if ii.size < 2:
            continue
        local = xy[ii].astype(np.float64)
        tree = cKDTree(local)
        d, jj = tree.query(local, k=min(8, ii.size))
        width = min(6, ii.size-1)
        nbr = np.empty((ii.size, width), dtype=np.intp)
        dist = np.empty((ii.size, width), dtype=np.float64)
        coincident = None
        for row in range(ii.size):
            good = jj[row] != row
            hits, dd = jj[row, good], d[row, good]
            if hits.size > width and dd[width-1] == dd[width]:
                cutoff = dd[width-1]
                if cutoff == 0.:
                    # Store at most seven canonical IDs per coordinate for zero-distance ties.
                    if coincident is None:
                        coincident = {}
                        for j, point in enumerate(local):
                            group = coincident.setdefault(tuple(point), [])
                            if len(group) <= width:
                                group.append(j)
                    hits = np.asarray([j for j in coincident[tuple(local[row])] if j != row], dtype=np.intp)
                    dd = np.zeros(hits.size, dtype=np.float64)
                else:
                    hits = np.asarray(tree.query_ball_point(local[row], np.nextafter(cutoff, np.inf)), dtype=np.intp)
                    hits = hits[hits != row]
                    offsets = local[hits] - local[row]
                    dd = np.sqrt(np.sum(offsets*offsets, axis=1))
            take = np.lexsort((ii[hits], dd))[:width]
            nbr[row], dist[row] = hits[take], dd[take]
        positive = dist[(dist > 0) & np.isfinite(dist)]
        scale = float(np.median(positive)) if positive.size else 1.
        if shuffled:
            # Permute donor identities, not destination rows, inside each training section.
            nbr = np.random.default_rng(247 + ii.size).permutation(ii.size)[nbr]
        indices[ii, :nbr.shape[1]] = ii[nbr]
        weights[ii, :nbr.shape[1]] = np.exp(-np.minimum(50., dist / scale)) * (ii[nbr] != ii[:, None])
    return indices, weights


def start_candidates(st, fit, link, permitted, xy, sec, edges, mode, count):
    p = moments(fit.gamma)[0][:, 1:]
    p = np.where(permitted[:, None] & (p >= .20), p, 0.)
    groups = np.flatnonzero(p.sum(axis=0, dtype=np.float64) >= 6.)
    if not groups.size:
        return []
    best = []

    def evaluate(z, valid, lo, hi):
        for group in groups:
            w = np.where(valid, p[:, group], 0.)
            total = float(w.sum(dtype=np.float64))
            if total < 6.:
                continue
            center = float(np.dot(w, z)/total)
            high = z > center
            wh = float(w[high].sum(dtype=np.float64))
            wl = total-wh
            if min(wl, wh) < 3.:
                continue
            diff = float(np.dot(w[high], z[high])/wh - np.dot(w[~high], z[~high])/wl)
            value = diff * math.sqrt(min(wl, wh))
            if value <= 0. or not np.isfinite(value):
                continue
            key = (value, -int(group), -lo, -(hi-lo))
            if len(best) < 16 or key > best[-1][0]:
                side = np.where(valid, np.where(high, .90, .10), .50).astype(np.float32)
                best.append((key, int(group), side))
                best.sort(key=lambda r: r[0], reverse=True)
                del best[16:]

    if mode == 'coordinates':
        for axis in range(2):
            z = np.zeros(p.shape[0], dtype=np.float64)
            valid = permitted & np.isfinite(xy).all(axis=1)
            for section in np.unique(sec):
                ii = valid & (sec == section)
                if np.any(ii):
                    zz = xy[ii, axis].astype(np.float64)
                    center = np.median(zz)
                    spread = np.median(np.abs(zz-center))
                    if spread <= 0:
                        spread = np.std(zz)
                    if spread > 0:
                        z[ii] = np.clip((zz-center)/spread, -5., 5.)
            evaluate(z, valid, axis, axis+1)
    else:
        domain = np.any(fit.template.j[groups] > 0, axis=0)
        for first, last in runs(domain, link):
            spans = {(first, last)}
            for length in LENGTHS:
                if length <= last-first:
                    spans.update((lo, lo+length) for lo in range(first, last-length+1, length))
                    spans.add((last-length, last))
            for lo, hi in sorted(spans):
                mass = st.v[:, lo:hi].sum(axis=1, dtype=np.float64)
                z = factor(st.x[:, lo:hi].sum(axis=1, dtype=np.float64), mass)
                valid = permitted & (mass > 0)
                if edges is not None:
                    nn, ww = edges
                    w = ww * valid[nn] * np.exp(-np.minimum(50., np.abs(z[nn]-z[:, None])/.25))
                    local = factor((w*z[nn]).sum(axis=1), w.sum(axis=1))
                    z = np.where(w.sum(axis=1) > 0., .75*z+.25*local, z)
                evaluate(z, valid, lo, hi)
    selected = []
    for _, group, side in best:
        if any(group == g and min(np.mean(np.abs(side-s)), np.mean(np.abs(side+s-1.))) < .06 for g, s in selected):
            continue
        selected.append((group, side))
        if len(selected) >= count:
            break
    return selected


def polish_siblings(st, fit, group, side, fixed, link):
    _, g1, g2 = moments(fit.gamma)
    # Divide component probability, not purity: both fraction moments split linearly.
    left1, left2 = g1[:, group].copy(), g2[:, group].copy()
    g1[:, group] *= 1.-side
    g2[:, group] *= 1.-side
    g1 = np.column_stack((g1, left1*side))
    g2 = np.column_stack((g2, left2*side))
    best = None
    previous = -math.inf
    for _ in range(3):
        u, j = pool(st, g1, g2)
        if np.any(j.sum(axis=1) <= 0):
            break
        template, penalty = segment(u, j, link)
        gamma = assign(st, template.delta, fixed)
        p, h1, h2 = moments(gamma)
        if np.any(p[:, 1:].sum(axis=0, dtype=np.float64) < 3.):
            break
        u2, j2 = pool(st, h1, h2)
        entropy = -float(np.sum(xlogy(gamma, gamma), dtype=np.float64))
        objective = float(np.sum(u2*template.delta-.5*j2*template.delta**2)
                          + np.sum(gamma @ priors(len(template.delta))) + entropy - penalty)
        if objective <= previous + 1.e-6:
            break
        best = Fit(template, gamma, objective)
        g1, g2, previous = h1, h2, objective
    return best


def frozen_event(st, parent, fit, group, link):
    t = fit.template
    right = len(t.delta)-1
    common = (t.j[group] > 0) & (t.j[right] > 0) & (parent.j[group] > 0)
    diff = t.delta[right] - t.delta[group]
    # Infer direction and size in fractional departure units, on the child intersection.
    wp = np.minimum(t.j[group], t.j[right])
    p = moments(fit.gamma)[0]
    w = p[:, right+1] - p[:, group+1]
    best = None
    for lo, hi in joint_intervals(t.parts[group], t.parts[right]):
        if hi-lo < 2 or not np.all(common[lo:hi]) or abs(diff[lo]) < .05:
            continue
        strength = abs(float(diff[lo]))*math.sqrt(float(wp[lo:hi].sum()))
        if best is None or strength > best[0]:
            yes = (st.v[:, lo:hi] > 0.).any(axis=1)
            carriers = min(float(np.maximum(w[yes], 0.).sum(dtype=np.float64)),
                           float(np.maximum(-w[yes], 0.).sum(dtype=np.float64)))
            if carriers >= 3.:
                best = strength, lo, hi, carriers
    if best is None:
        return None
    _, lo, hi, carriers = best
    width = hi-lo
    target = float(wp[lo:hi].sum())
    placebo = -1
    score = math.inf
    prefix = np.r_[0., np.cumsum(wp)]
    # Retain the strongest event even when it has no admissible placebo; it is then untestable.
    for a, b in runs(np.ones(len(common), dtype=bool), link):
        if not a <= lo < hi <= b:
            continue
        for l in range(a, b-width+1):
            r = l+width
            if (r > lo and l < hi) or not np.all(common[l:r]):
                continue
            ratio = float(prefix[r]-prefix[l])/target
            if .5 <= ratio <= 2.:
                misfit = abs(math.log(ratio))
                if misfit < score:
                    score, placebo = misfit, l
        break
    return Sibling(parent, t, group, right, lo, hi, float(np.sign(diff[lo])), placebo, carriers)


def independent_panels(archive, data, cal):
    # Alternate genes within each host bin, not within a spot's observed mask.
    mapping = np.asarray(archive['gene_to_bin'], dtype=np.intp)
    ids = aligned_array(data, archive, ('gene_ids', 'genes', 'gene_names'), mapping.shape)
    order = np.argsort(mapping, kind='stable') if ids is None else np.lexsort((ids, mapping))
    rank = np.arange(order.size) - np.repeat(np.r_[0, np.flatnonzero(np.diff(mapping[order]))+1],
                                                 np.diff(np.r_[0, np.flatnonzero(np.diff(mapping[order]))+1, order.size])) if order.size else order
    a = np.zeros(mapping.size, dtype=bool)
    a[order] = rank % 2 == 0
    return mapping, a


def heldout_batches(archive, data, rows, cal):
    mapping, a = independent_panels(archive, data, cal)
    panels = (np.flatnonzero(a), np.flatnonzero(~a))
    counts = getattr(data, 'counts', None)
    if not isinstance(counts, np.ndarray):
        counts = archive['counts']
    mask = getattr(data, 'count_mask', None)
    if not isinstance(mask, np.ndarray):
        mask = archive['count_mask']
    for start in range(0, len(rows), ROW):
        ids = rows[start:start+ROW]
        ys, masses = [], []
        for panel in panels:
            y = np.zeros((len(ids), data.b), dtype=np.float64)
            mass = np.zeros_like(y)
            for l in range(0, panel.size, GENE):
                g = panel[l:l+GENE]
                assay = mask[np.ix_(ids, g)]
                yy = np.where(assay, counts[np.ix_(ids, g)], 0)
                aa = assay*cal.q[g]
                for i in range(len(ids)):
                    y[i] += np.bincount(mapping[g], yy[i], minlength=data.b)
                    mass[i] += np.bincount(mapping[g], aa[i], minlength=data.b)
            ys.append(y)
            masses.append(mass)
        yA, yV = ys
        aA, aV = masses
        depth, qmass = yA.sum(axis=1), aA.sum(axis=1)
        exposure = factor(depth, qmass)
        eA = aA*exposure[:, None]
        eV = aV*exposure[:, None]
        denom = (3.*cal.t)*(1.+.05*eA)
        x = np.where(eA > 0., (yA-eA)/denom, 0.)
        v = eA/denom
        eligible = (depth > 0.) & (qmass > 0.) & (aV.sum(axis=1) > 0.)
        yield x, v, eA, yV, eV, eligible, cal.used[ids]


def a_prediction(x, v, expected, fixed, t):
    if t is None:
        return None, 1.
    delta = t.delta
    mu = factor(expected @ delta.T, expected.sum(axis=1)[:, None])
    u = x @ delta.T - x.sum(axis=1)[:, None]*mu
    vd = v @ delta.T
    j = np.maximum(0., v @ (delta**2).T - 2.*mu*vd + v.sum(axis=1)[:, None]*mu**2)
    f = F / (1.+mu[:, :, None]*F)
    logit = np.broadcast_to(priors(len(delta)), (x.shape[0], 1+4*len(delta))).copy()
    logit[:, 1:] += (u[:, :, None]*f - .5*j[:, :, None]*f**2).reshape(x.shape[0], -1)
    post = posterior(logit, fixed)
    p = moments(post)[0]
    coef = np.sum(post[:, 1:].reshape(x.shape[0], len(delta), 4)*f, axis=2)
    ratio = 1. + coef @ delta - np.sum(coef*mu, axis=1)[:, None]
    return p, np.maximum(ratio, 1.e-8)


class PairScore:
    def __init__(self, event):
        self.event = event
        self.full = 0.
        self.interval = np.zeros((2, 6), dtype=np.float64)

    def update(self, gain, p, residual, eligible, expected):
        self.full += float(np.sum(gain, dtype=np.float64))
        edge = self.event
        if edge is None:
            return
        lead = p[:, edge.right+1]-p[:, edge.left+1]
        width = edge.hi-edge.lo
        if not hasattr(self, 'carrier_bins'):
            self.carrier_bins = np.zeros((2, 4, width), dtype=np.float64)
        high = np.maximum(lead, 0.).astype(np.float64)
        low = np.maximum(-lead, 0.).astype(np.float64)
        for i, lo in enumerate((edge.lo, edge.placebo)):
            if lo < 0:
                continue
            sl = slice(lo, lo+width)
            exposure = expected[:, sl]
            measured = eligible[:, None] & (exposure > 0.)
            er = np.where(measured, exposure, 0.)
            rr = np.where(measured, residual[:, sl], 0.)
            self.interval[i, 0] += gain[:, sl].sum()
            self.interval[i, 1] += np.count_nonzero(exposure)
            self.carrier_bins[i] += (high @ rr, high @ er, low @ rr, low @ er)

    def confirmation(self):
        edge = self.event
        if edge is None or not hasattr(self, 'carrier_bins') or np.any(self.interval[:, 1] <= 0.):
            return None
        shared = (self.carrier_bins[:, 1] > 0.) & (self.carrier_bins[:, 3] > 0.)
        if not shared.any(axis=1).all():
            return None
        rh, eh, rl, el = np.where(shared[:, None, :], self.carrier_bins, 0.).sum(axis=2).T
        signed = edge.direction*(rh/eh-rl/el)
        local = self.interval[:, 0]/self.interval[:, 1]
        return float(signed[0]), float(local[0]), float(local[1])


def select_frozen(archive, data, train, test, cal, options, audit, monitor, xy, sec):
    st = full_stats(data, train, cal)
    feat = readout(st, data.link, no_shrinkage=options.no_shrinkage)
    seeds = eligible_seeds(data, train, feat, cal.used)
    supported = active_rows(st)
    fixed = ~supported | cal.used[train]
    permitted = ~fixed & ~data.supplied[train] & (data.depth[train] > 0.)
    anchor = None
    ward = []
    if seeds.size >= 3:
        sequences = seed_sequences(feat, seeds, 1)
        for seq in sequences[:3]:
            delta = np.exp2(filled(feat, seq[:1]))-1.
            fit, changed = fit_start(st, delta, seeds, fixed, supported, None, data.link, False)
            audit.attempts += 1
            audit.viable += int(fit is not None)
            audit.updates += int(changed)
            if fit is not None and (anchor is None or fit.score > anchor.score):
                anchor = fit
        if options.partition == 'ward':
            discovery = seeds[:2048]
            z = ward_tree(feat, discovery)
            for k in range(1, min(4, data.b//4, seeds.size//3)+1):
                fit, changed = ward_fit(z, k, feat, discovery, seeds, st, fixed, None, data.link, False)
                audit.attempts += 1
                audit.viable += int(fit is not None)
                audit.updates += int(changed)
                ward.append(fit.template if fit is not None else None)
    del feat
    paths = []
    mode = getattr(options, 'proposal', 'local')
    monitor.anchor_eligible = int(seeds.size >= 3 and np.count_nonzero(permitted) >= 6)
    monitor.anchor = int(monitor.anchor_eligible and anchor is not None and
                         np.sum(moments(anchor.gamma)[0][permitted, 1], dtype=np.float64) >= 6.)
    if monitor.anchor and options.partition not in ('split-off', 'ward'):
        xy, sec = xy[train], sec[train]
        edges = nomination_edges(xy, sec, permitted, mode == 'shuffled') if mode in ('local', 'shuffled') else None
        starts = start_candidates(st, anchor, data.link, permitted, xy, sec, edges, mode, 2)
        for group, side in starts:
            path = []
            prev = anchor
            for k in (2, 3, 4):
                monitor.tried += 1
                monitor.starts += 1
                fit = polish_siblings(st, prev, group, side, fixed, data.link)
                if fit is None:
                    break
                edge = frozen_event(st, prev.template, fit, group, data.link)
                if edge is None:
                    break
                path.append(edge)
                monitor.pairs += 1
                if k == 4:
                    break
                prev = fit
                nxt = start_candidates(st, prev, data.link, permitted, xy, sec, edges, mode, 1)
                if not nxt:
                    break
                group, side = nxt[0]
            if path:
                paths.append(path)
    base = anchor.template if anchor is not None else None
    # Tolerance is set only from discovery; stronger fractional departure permits
    # marginally more local/global disagreement, with a fixed cap in nat/bin.
    tolerance = .002 if base is None else min(.01, .002+.02*float(np.mean(base.delta**2)))
    del st, anchor
    base_score = PairScore(None)
    ward_scores = [PairScore(None) if t is not None else None for t in ward]
    pairs = [[PairScore(edge) for edge in path] for path in paths]
    for x, v, expected, observed, ev, eligible, reference in heldout_batches(archive, data, test, cal):
        fixed_a = ~eligible | reference
        ev[~eligible] = 0.
        monitor.rows += int(np.count_nonzero(eligible))
        n = int(np.count_nonzero(ev))
        monitor.entries += n
        y = np.where(ev > 0., observed, 0.)
        if not n:
            continue
        _, ratio = a_prediction(x, v, expected, fixed_a, base)
        ll0 = xlogy(y, ratio) - ev*(ratio-1.)
        base_score.update(ll0, None, None, eligible, ev)
        for t, s in zip(ward, ward_scores):
            if s is not None:
                _, r = a_prediction(x, v, expected, fixed_a, t)
                s.update(xlogy(y, r)-ev*(r-1.), None, None, eligible, ev)
        for path in pairs:
            parent_r, parent_ll = ratio, ll0
            for score in path:
                edge = score.event
                p, r = a_prediction(x, v, expected, fixed_a, edge.child)
                ll = xlogy(y, r)-ev*(r-1.)
                score.update(ll-parent_ll, p, y-ev*parent_r, eligible, ev)
                common = np.all(edge.child.j > 0., axis=0) & np.all(edge.parent.j > 0., axis=0)
                monitor.unsupported += int(np.count_nonzero(ev[:, ~common]))
                parent_r, parent_ll = r, ll
    if not monitor.entries:
        return None, ()
    den = monitor.entries
    if options.partition == 'ward':
        ranked = [(s.full/den, -i) for i, s in enumerate(ward_scores) if s is not None]
        value, idx = max(ranked, default=(0., 0))
        return (ward[-idx] if value > 0. else None), ()
    base_gain = base_score.full/den
    best, best_chain, key = (base if base_gain > 0. else None), (), None
    for path in pairs:
        admissible = True
        chain = []
        cumulative = base_gain
        signed_total = 0.
        for score in path:
            # Every edge contributes to the null-to-prefix contrast, even if locally unsupported.
            gain = score.full/den
            cumulative += gain
            result = score.confirmation()
            if result is None:
                admissible = False
                continue
            monitor.compared += 1
            signed, local, placebo = result
            monitor.margins.append(signed)
            if not (signed > .05 and local > max(0., placebo)):
                admissible = False
                continue
            monitor.confirmed += 1
            if not admissible:
                monitor.ancestor_blocked += 1
                continue
            monitor.guard_tested += 1
            if gain < -tolerance or cumulative < -tolerance:
                monitor.rejected += 1
                admissible = False
                continue
            chain.append(score.event)
            signed_total += signed
            rank = (len(chain), signed_total, cumulative)
            if key is None or rank > key:
                best, best_chain, key = score.event.child, tuple(chain), rank
    return best, best_chain


def predict(archive, options):
    data = Data(archive)
    audit, monitor = Audit(), SplitAudit()
    xy, sec = geometry(data, archive)
    train, test, scope = discover_fold(data, xy, sec)
    discovery_supplied = bool(np.any(data.supplied[train]))
    discovery_usable = bool(np.any(data.supplied[train] & (data.depth[train] > 0)))
    production_supplied = bool(np.any(data.supplied))
    # Policy veto, not fold selection or a license to substitute an inferred comparison.
    reference_block = bool(scope and production_supplied and not discovery_usable)
    record('intervention', 26, eligible=int(scope != 0), selected=int(reference_block), changed=0)
    monitor.scope = 0 if reference_block else scope
    lineage = ()
    if monitor.scope:
        cal = calibrate(data, train, options.no_shrinkage, supplied_mode=discovery_supplied)
        if options.partition == 'seed-selector':
            fold_desc = descriptors(archive, data, options.mode, Audit(), scopes=(train, test))
            template = select(data, train, test, cal, fold_desc, options, audit)
            del fold_desc
        else:
            template, lineage = select_frozen(archive, data, train, test, cal, options, audit, monitor, xy, sec)
    else:
        train, test = protected_fold(data)
        disable_split = not np.any(data.depth[train] > 0)
        if disable_split:
            train = data.order
        cal = calibrate(data, train, options.no_shrinkage, supplied_mode=production_supplied)
        template = None
        if not disable_split:
            fold_desc = descriptors(archive, data, options.mode, Audit(), scopes=(train, test))
            template = select(data, train, test, cal, fold_desc, options, audit)
            del fold_desc
    desc = descriptors(archive, data, options.mode, audit)
    output = finalize(data, cal, template, desc, options, audit, lineage, monitor)
    monitor.emit(data, cal)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--mode', choices=('aligned', 'rna', 'space', 'shuffle', 'encoder', 'encoder-shuffle', 'no-rna-logits', 'geometry-only'), default='aligned')
    parser.add_argument('--partition', choices=('refit', 'refit-matched', 'ward', 'split-off', 'seed-selector'), default='refit')
    parser.add_argument('--proposal', choices=('local', 'rna', 'coordinates', 'shuffled'), default='local')
    parser.add_argument('--no-shrinkage', action='store_true')
    parser.add_argument('--collapsed-history', action='store_true')
    options = parser.parse_args()
    with np.load(options.input, allow_pickle=False) as archive:
        outputs = predict(archive, options)
    with open(options.output, 'wb') as stream:
        np.savez_compressed(stream, **outputs)


if __name__ == '__main__':
    main()
