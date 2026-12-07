"""Masked relative RNA CNA with alternating clone segmentation and downstream history."""
import argparse
import json
import os
import sys
from dataclasses import dataclass

# Set before importing numerical libraries. No network, evaluator imports or scratch.
for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[_key] = '2'
import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from scipy.special import logsumexp, xlogy

TILE = 128
GRID = np.array(sorted((j / 4 for j in range(-8, 9)), key=lambda l: (abs(l), l)))
RATE = np.exp2(GRID)
LN2 = np.log(2.0)
TS = np.array([0.25, 0.5, 0.75, 1.0])


def diagnostic(stage, ident, **fields):
    record = {'stage': stage, 'mechanism_id': ident}
    record.update({k: int(v) if isinstance(v, (int, np.integer)) else float(v)
                   for k, v in fields.items() if np.isfinite(v)})
    print('[bioalgo-diagnostic] ' + json.dumps(record, allow_nan=False), flush=True)


def tiles(rows, size=TILE):
    for lo in range(0, len(rows), size):
        hi = min(lo + size, len(rows))
        yield slice(lo, hi), rows[lo:hi]


def boundaries(test):
    return np.flatnonzero(np.r_[True, test, True])


def sections(ids):
    if not len(ids):
        return
    order = np.argsort(ids, kind='stable')
    key = ids[order]
    cut = boundaries(key[1:] != key[:-1])
    for i, j in zip(cut[:-1], cut[1:]):
        yield order[i:j]


class Data:
    def __init__(self, z):
        self.counts = z['counts']
        self.mask = z['count_mask']
        self.S, self.G = self.counts.shape
        self.B = len(z['bin_ids'])
        chrom = z['bin_chromosomes']
        b = z['gene_to_bin']
        # Fix even the across-bin floating reduction order under tied gene coordinates.
        self.genes = np.lexsort((z['gene_ids'], b))
        self.offset = np.searchsorted(b[self.genes], np.arange(self.B))
        self.same = chrom[1:] == chrom[:-1]
        self.chr_runs = boundaries(~self.same) if self.B else np.array([0])
        self.chr_index = np.empty(self.B, dtype=np.int32)
        win, end, wc = [], [], []
        self.view = np.zeros(self.B, dtype=np.bool_)
        for j, (lo, hi) in enumerate(zip(self.chr_runs[:-1], self.chr_runs[1:])):
            self.chr_index[lo:hi] = j
            self.view[lo+1:hi:2] = True
            for i in range(lo, hi, 4):
                win.append(i)
                end.append(min(i+4, hi))
                wc.append(j)
        self.win = np.asarray(win, dtype=np.intp)
        self.win_end = np.asarray(end, dtype=np.intp)
        self.win_chr = np.asarray(wc, dtype=np.int32)
        self.section = z['section_ids']
        self.ids = z['spot_ids']
        self.xy = z['coordinates']
        self.spatial = z['spatial_valid_mask'] if 'spatial_valid_mask' in z else np.ones(self.S, bool)
        self.spatial = self.spatial & np.isfinite(self.xy).all(axis=1)
        self.supplied = z['reference_mask']
        self.has_supplied = bool(self.supplied.any())
        self.y = np.zeros((self.S, self.B), dtype=np.float64)
        self.call = np.zeros((self.S, self.B), dtype=np.bool_)
        self.n = np.zeros(self.S, dtype=np.float64)
        if self.G and self.B:
            for sl, rr in tiles(np.arange(self.S), 16):
                assay = self.mask[np.ix_(rr, self.genes)]
                raw = self.counts[np.ix_(rr, self.genes)]
                raw[~assay] = 0
                self.y[sl] = np.add.reduceat(raw, self.offset, axis=1, dtype=np.float64)
                members = np.add.reduceat(assay, self.offset, axis=1, dtype=np.uint8)
                self.n[sl] = self.y[sl].sum(axis=1)
                self.call[sl] = (members > 0) & (self.n[sl, None] > 0)
        self.v = temper(self.n)


def temper(n):
    return 2000.0 / np.maximum(n, 2000.0)


def profile(data, rows):
    g = data.G
    a = np.full(g, 1.0 / g) if g else np.empty(0)
    if not g or not len(rows):
        return a
    for _ in range(2):
        num = np.full(g, 0.5 / g)
        den = np.full(g, 0.5)
        for _, rr in tiles(rows, 16):
            ok = data.mask[np.ix_(rr, data.genes)]
            raw = data.counts[np.ix_(rr, data.genes)]
            raw[~ok] = 0
            ab = ok.astype(np.float64)
            exposed = ab @ a
            e = data.n[rr] / exposed
            num += data.v[rr] @ raw
            den += (data.v[rr] * e) @ ab
        a = num / den
        a /= a.sum()
    return a


def exposures(data, a, rows):
    out = np.empty((len(rows), data.B), dtype=np.float64)
    if data.B:
        for sl, rr in tiles(rows, 16):
            ok = data.mask[np.ix_(rr, data.genes)]
            out[sl] = np.add.reduceat(ok * a, data.offset, axis=1)
    return out


def feature_windows(data, rows, a_bin):
    x = np.full((len(rows), len(data.win)), np.nan, dtype=np.float32)
    if not len(data.win):
        return x
    for sl, rr in tiles(rows):
        a = a_bin[sl]
        at = a.sum(axis=1)
        scale = np.divide(data.n[rr], at, out=np.zeros(len(rr)), where=at > 0)
        yw = np.add.reduceat(data.y[rr], data.win, axis=1)
        aw = np.add.reduceat(a, data.win, axis=1)
        real = (aw > 0) & (data.n[rr, None] > 0)
        z = np.clip(np.log2((yw+8) / (aw * scale[:, None]+8)), -2, 2)
        x[sl] = np.where(real, z, np.nan)
    return x


def screen_stats(data, x):
    count = np.isfinite(x).sum(axis=1)
    burden = np.full(len(x), np.inf)
    altered = np.full(len(x), np.inf)
    nchrom = np.zeros(len(x), dtype=np.int32)
    ccut = boundaries(data.win_chr[1:] != data.win_chr[:-1]) if len(data.win) else [0]
    for sl, ii in tiles(np.flatnonzero(count)):
        u = np.abs(x[ii])
        burden[ii] = np.nanmedian(u, axis=1)
        altered[ii] = (u >= 0.35).sum(axis=1) / count[ii]
        for lo, hi in zip(ccut[:-1], ccut[1:]):
            nchrom[ii] += np.isfinite(u[:, lo:hi]).any(axis=1)
    return count, nchrom, burden, altered


@dataclass
class Reference:
    mask: np.ndarray  # global spot axis
    gene: np.ndarray  # canonical gene axis
    a: np.ndarray     # fitting-scope rows, host bins
    eligible: int     # reference-screen support, not clone-fitting support


def calibrate(data, rows):
    positive = rows[data.n[rows] > 0]
    pool = positive[data.supplied[positive]] if data.has_supplied else positive
    pilot = profile(data, pool)
    pa = exposures(data, pilot, pool)
    xp = feature_windows(data, pool, pa)
    del pa
    nw, nc, burden, alt = screen_stats(data, xp)
    if data.has_supplied:
        support = nw > 0
        take = support.copy()
        if support.sum() >= 4:
            med = np.median(burden[support])
            mad = np.median(np.abs(burden[support] - med))
            take &= ~((alt > 0.25) & (burden > med + max(0.15, 3*1.4826*mad)))
    else:
        support = (nw >= 4) & (nc >= 2)
        take = support & (burden <= 0.12) & (alt <= 0.10)
        others = support & ~take & (alt >= 0.25)
        seen = False
        if take.sum() >= 3 and others.sum() >= 3:
            for w in range(xp.shape[1]):
                signal = xp[others, w]
                if (signal >= 0.35).sum() >= 3 or (signal <= -0.35).sum() >= 3:
                    normal = xp[take, w]
                    normal = normal[np.isfinite(normal)]
                    if len(normal) and abs(np.median(normal)) <= 0.12:
                        seen = True
                        break
        if not seen:
            take[:] = False
    used = pool[take]
    del xp
    # An unsuccessful supplied screen does not switch to inferred normal labels.
    anchor = used if len(used) else positive
    a = pilot if np.array_equal(anchor, pool) else profile(data, anchor)
    mask = np.zeros(data.S, bool)
    mask[used] = True
    return Reference(mask, a, exposures(data, a, rows), int(support.sum()))


PATCH_OFF = np.arange(-24, 24)
RESAMPLE = (np.arange(96, dtype=np.float32) + 0.5) / 2 - 0.5
RESAMPLE_BASE = np.floor(RESAMPLE).astype(int)
RESAMPLE_WEIGHT = RESAMPLE - RESAMPLE_BASE.astype(np.float32)
I0 = RESAMPLE_BASE.clip(0, 47)
I1 = (RESAMPLE_BASE+1).clip(0, 47)


def image_tensor(patch):
    p = patch.astype(np.float32) / 255
    w = RESAMPLE_WEIGHT
    p = p[:, I0] * (1-w[None, :, None]) + p[:, I1] * w[None, :, None]
    p = p[I0] * (1-w[:, None, None]) + p[I1] * w[:, None, None]
    return (p.transpose(2, 0, 1) - np.array([.485, .456, .406], np.float32)[:, None, None]) / np.array([.229, .224, .225], np.float32)[:, None, None]


def stain_vector(patch):
    od = -np.log((patch.astype(np.float32)+1)/256)
    lum = patch.mean(axis=2) / 255
    return np.r_[od.mean(axis=(0, 1)), od.std(axis=(0, 1)),
                 np.abs(np.diff(lum, axis=1)).mean(), np.abs(np.diff(lum, axis=0)).mean()]


@dataclass
class Image:
    feature: np.ndarray
    patch: np.ndarray
    valid: np.ndarray


def read_image(data, z, mode):
    patch_ok = np.zeros(data.S, bool)
    good = np.zeros(data.S, bool)
    if mode in ('rna', 'space') or not bool(z['image_available']):
        return Image(np.empty((0, 0), np.float32), patch_ok, good)
    rgb = z['image_rgb']
    h, w = rgb.shape[:2]
    if not h or not w:
        return Image(np.empty((0, 0), np.float32), patch_ok, good)
    xy = np.rint(z['image_coordinates'])
    accept = z['image_mask'] & np.isfinite(xy).all(axis=1)
    accept &= (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
    width = 8 if mode == 'stain' else 512
    features = np.zeros((data.S, width), dtype=np.float32)
    session = None
    attempted = False
    batch, batch_ids = [], []

    def store(ii, out):
        out = np.asarray(out, dtype=np.float32).reshape(len(ii), -1)
        if out.shape[1] != width:
            return
        norm = np.linalg.norm(out.astype(np.float64), axis=1)
        keep = np.isfinite(out).all(axis=1) & np.isfinite(norm) & (norm > 0)
        features[ii[keep]] = out[keep] / norm[keep, None]
        good[ii[keep]] = True

    def flush():
        if not batch:
            return
        try:
            out = session.run(None, {session.get_inputs()[0].name: np.stack(batch)})[0]
            store(np.asarray(batch_ids), out)
        except Exception:
            # A failed encoder batch leaves only those endpoints unavailable.
            pass
        batch.clear()
        batch_ids.clear()

    for i in np.flatnonzero(accept):
        x, y = xy[i].astype(int)
        xx, yy = x+PATCH_OFF, y+PATCH_OFF
        ix = (xx >= 0) & (xx < w)
        iy = (yy >= 0) & (yy < h)
        ninside = int(ix.sum()) * int(iy.sum())
        if ninside < .75*48*48:
            continue
        patch = rgb[np.ix_(yy.clip(0, h-1), xx.clip(0, w-1))]
        if (patch[np.ix_(iy, ix)] < 230).any(axis=2).sum() < 0.10*ninside:
            continue
        patch_ok[i] = True
        if mode == 'stain':
            store(np.array([i]), stain_vector(patch)[None])
            continue
        if not attempted:
            attempted = True
            try:
                sys.path.insert(0, '/opt/bioalgo-vision/site')
                import onnxruntime as ort
                opts = ort.SessionOptions()
                opts.intra_op_num_threads = 2
                opts.inter_op_num_threads = 1
                session = ort.InferenceSession('/opt/bioalgo-vision/resnet18-v1-7-pooled.onnx',
                                               sess_options=opts, providers=['CPUExecutionProvider'])
            except Exception:
                session = None
        if session is not None:
            batch.append(image_tensor(patch))
            batch_ids.append(i)
            if len(batch) == 16:
                flush()
    flush()
    if mode == 'shuffled':
        rng = np.random.default_rng(73419)
        for rr in sections(data.section):
            rr = rr[good[rr]]
            rr = rr[np.lexsort((rr, data.ids[rr]))]
            features[rr] = features[rr[rng.permutation(len(rr))]]
    return Image(features, patch_ok, good)


def section_edges(xy, ranks):
    n = len(xy)
    if n < 2:
        return np.empty(0, int), np.empty(0, int), np.empty(0)
    want = min(6, n-1)
    tree = cKDTree(xy)
    ds, js = tree.query(xy, k=min(n, want+2))
    edges = np.empty(n*want, dtype=np.int64)
    for i in range(n):
        idx = js[i][js[i] != i]
        dist = ds[i][js[i] != i]
        if len(idx) > want and dist[want] <= dist[want-1] * (1+8*np.finfo(float).eps):
            rad = np.nextafter(dist[want-1] * (1+8*np.finfo(float).eps), np.inf)
            idx = np.asarray(tree.query_ball_point(xy[i], rad), dtype=np.intp)
            idx = idx[idx != i]
        d = xy[idx] - xy[i]
        distance = np.hypot(d[:, 0], d[:, 1])
        idx = idx[np.lexsort((ranks[idx], distance))[:want]]
        edges[i*want:(i+1)*want] = np.minimum(i, idx)*n + np.maximum(i, idx)
    u, v = np.divmod(np.unique(edges), n)
    d = xy[u] - xy[v]
    return u, v, np.hypot(d[:, 0], d[:, 1])


@dataclass
class Graph:
    weights: csr_matrix
    base: csr_matrix
    edges: int
    image_edges: int
    changed: int
    sum_change: float


def make_graph(data, rows, x, img, enabled, rna_gate=True):
    n = len(rows)
    ii, jj, vv, ff = [], [], [], []
    selected = changed = 0
    sum_change = 0.0
    if enabled:
        for local in sections(data.section[rows]):
            local = local[data.spatial[rows[local]]]
            if len(local) < 2:
                continue
            rr = rows[local]
            ranks = np.empty(len(rr), np.intp)
            ranks[np.lexsort((rr, data.ids[rr]))] = np.arange(len(rr))
            u, v, distance = section_edges(data.xy[rr], ranks)
            positive = distance[distance > 0]
            scale = np.median(positive) if len(positive) else 1.0
            for sl, _ in tiles(u):
                i, j = local[u[sl]], local[v[sl]]
                a = np.exp(-np.minimum(8, distance[sl]/scale))
                if rna_gate:
                    xa, xb = x[i], x[j]
                    common = np.isfinite(xa) & np.isfinite(xb)
                    cnt = common.sum(axis=1)
                    keep = cnt >= 2
                    d = np.where(common[keep], np.abs(xa[keep]-xb[keep]), 0).sum(axis=1, dtype=np.float64) / cnt[keep]
                    i, j = i[keep], j[keep]
                    a = a[keep]*np.exp(-np.minimum(8, d/0.25))
                if not len(i):
                    continue
                usable = img.valid[rows[i]] & img.valid[rows[j]] if rna_gate else np.zeros(len(i), bool)
                f = np.ones(len(i), dtype=np.float64)
                if usable.any():
                    delta = img.feature[rows[i[usable]]].astype(np.float64) - img.feature[rows[j[usable]]]
                    d2 = np.einsum('ij,ij->i', delta, delta).clip(0, 4)
                    f[usable] = .25 + .75*np.exp(-d2/.5)
                selected += int(usable.sum())
                ii.append(i)
                jj.append(j)
                vv.append(a)
                ff.append(f)
    if not ii:
        w = csr_matrix((n, n), dtype=np.float64)
        return Graph(w, w, 0, 0, 0, 0.)
    i, j, a, f = map(np.concatenate, (ii, jj, vv, ff))
    degree = np.bincount(i, weights=a, minlength=n) + np.bincount(j, weights=a, minlength=n)
    base = a / np.maximum(1., np.maximum(degree[i], degree[j]))
    weight = base * f
    changed = int(np.count_nonzero(weight != base))
    sum_change = float(np.abs(weight-base).sum())
    ends = (np.r_[i, j], np.r_[j, i])
    bmat = csr_matrix((np.tile(base, 2), ends), shape=(n, n))
    wmat = csr_matrix((np.tile(weight, 2), ends), shape=(n, n)) if changed else bmat
    return Graph(wmat, bmat, len(i), selected, changed, sum_change)


@dataclass
class Fit:
    data: Data
    ref: Reference
    rows: np.ndarray   # global rows corresponding to each local responsibility
    ia: np.ndarray     # positions within ref.a
    x: np.ndarray      # rows x windows
    graph: Graph
    t: np.ndarray
    freeze: bool


def fit_scope(data, rows, img, opt):
    ref = calibrate(data, rows)
    ia = np.flatnonzero((data.n[rows] > 0) & ~ref.mask[rows])
    rr = rows[ia]
    # Form window features in row tiles without copying the full exposure matrix.
    x = np.empty((len(rr), len(data.win)), np.float32)
    for sl, jj in tiles(ia):
        x[sl] = feature_windows(data, rows[jj], ref.a[jj])
    graph = make_graph(data, rr, x, img, opt.graph != 'rna')
    return Fit(data, ref, rr, ia, x, graph, np.ones(1) if opt.force_t1 else TS, opt.freeze_template)


def marginal(q, t):
    return np.column_stack((q[:, 0], q[:, 1:].reshape(len(q), (q.shape[1]-1)//len(t), len(t)).sum(axis=2)))


def expand(q, t):
    return np.column_stack((q[:, 0], np.repeat(q[:, 1:] / len(t), len(t), axis=1)))


def proportions(q, t):
    mass = marginal(q, t).sum(axis=0)+1
    return mass/mass.sum()


def seeded(labels, k, t):
    if k == 0:
        return np.ones((len(labels), 1))
    q = np.full((len(labels), k+1), 0.1/k)
    q[np.arange(len(labels)), labels] = .9
    return expand(q, t)


def mixture(grid, t):
    k, b = grid.shape
    r = RATE[grid]
    m = np.ones((1+k*len(t), b))
    m[1:] = (1 + (r[:, None, :]-1)*t[None, :, None]).reshape(k*len(t), b)
    return m


def logprior(pi, t):
    return np.r_[np.log(pi[:1]), np.repeat(np.log(pi[1:])-np.log(len(t)), len(t))]


def count_term(y, a, n, m, logm):
    # Relative to the k=0 conditional multinomial (data-only constant).
    if m.shape[0] == 1:
        return np.zeros((len(n), 1))
    ab = a @ m[1:].T
    at = a.sum(axis=1)
    alt = y @ logm[1:].T - n[:, None]*np.log(ab / at[:, None])
    return np.column_stack((np.zeros(len(n)), alt))


def rna_logits(fit, grid):
    data = fit.data
    m = mixture(grid, fit.t)
    logm = np.log(m)
    term = np.zeros((len(fit.rows), len(m)))
    if len(m) > 1:
        for sl, rr in tiles(fit.rows):
            term[sl] = data.v[rr, None]*count_term(data.y[rr], fit.ref.a[fit.ia[sl]], data.n[rr], m, logm)
    return term


def softmax(a):
    return np.exp(a-logsumexp(a, axis=1, keepdims=True))


def pool_counts(fit, q, grid, t):
    k, b = grid.shape
    u = np.zeros((k, b))
    v = np.zeros((k, b))
    if not k:
        return u, v
    data = fit.data
    m = mixture(grid, t)[1:]
    mt = np.tile(t, k)
    r = np.repeat(RATE[grid], len(t), axis=0)
    channel = mt[:, None]*r/m
    uu = np.zeros_like(m)
    vv = np.zeros_like(m)
    for sl, rr in tiles(fit.rows):
        a = fit.ref.a[fit.ia[sl]]
        depth = data.n[rr, None] / (a @ m.T)
        weight = q[sl, 1:] * data.v[rr, None]
        uu += (weight.T @ data.y[rr])*channel
        vv += (weight*depth*mt).T @ a
    u[:] = uu.reshape(k, len(t), b).sum(axis=1)
    v[:] = vv.reshape(k, len(t), b).sum(axis=1)
    return u, v


def segment(fit, u, v):
    k, b = v.shape
    states = np.zeros((k, b), np.uint8)  # grid index 0 is neutral
    support = v > 0
    back = np.empty((b, len(GRID)), np.uint8)
    indices = np.arange(len(GRID))
    for c in range(k):
        emit = u[c, :, None]*(LN2*GRID) - v[c, :, None]*RATE - .5*np.abs(GRID)
        sc = support[c]
        run = sc[1:] & sc[:-1] & fit.data.same
        cut = boundaries(~run) if b else [0]
        for lo, hi in zip(cut[:-1], cut[1:]):
            if not sc[lo]:
                continue
            value = emit[lo].copy()
            for j in range(lo+1, hi):
                first = int(np.argmax(value))
                first_value = value[first]
                value[first] = -np.inf
                second = int(np.argmax(value))
                value[first] = first_value
                other = np.full(len(GRID), first)
                other[first] = second
                switched = value[other]-4
                use = (switched > value) | ((switched == value) & (other < indices))
                back[j] = np.where(use, other, indices)
                value = emit[j] + np.where(use, switched, value)
            pos = int(np.argmax(value))
            for j in range(hi-1, lo-1, -1):
                states[c, j] = pos
                if j > lo:
                    pos = back[j, pos]
    return states, support


def penalty(fit, grid, support):
    joins = support[:, 1:] & support[:, :-1] & fit.data.same
    return -.5*np.abs(GRID[grid]).sum() - 4*np.count_nonzero(joins & (grid[:, 1:] != grid[:, :-1]))


@dataclass
class State:
    grid: np.ndarray
    support: np.ndarray
    q: np.ndarray
    pi: np.ndarray
    value: float
    updates: int = 0
    moved: int = 0


def state_step(fit, grid, support, pi, old_q=None):
    t = fit.t
    base = rna_logits(fit, grid) + logprior(pi, t)
    g = fit.graph.weights
    if g.nnz and old_q is not None and len(grid):
        prior = .75*(g @ marginal(old_q, t))
        prior = np.column_stack((prior[:, 0], np.repeat(prior[:, 1:], len(t), axis=1)))
        q = .5*old_q + .5*softmax(base+prior)
    else:
        q = softmax(base)
    if g.nnz:
        qc = marginal(q, t)
        obj = (q*base-xlogy(q, q)).sum() + .375*(qc*(g @ qc)).sum()
    else:
        obj = logsumexp(base, axis=1).sum()
    obj += np.log(pi).sum() + penalty(fit, grid, support)
    return State(grid, support, q, pi, float(obj))


def signature(state, t):
    return (marginal(state.q, t).argmax(axis=1).astype(np.uint8).tobytes(),
            state.grid.tobytes(), state.support.tobytes())


def alternate(fit, seed, k, warm=None):
    t = fit.t
    old_grid = np.zeros((k, fit.data.B), np.uint8) if warm is None else warm
    grid, support = segment(fit, *pool_counts(fit, seed, old_grid, t))
    # Initialize the graph after the seeded pooling, using an RNA-only posterior as its old field.
    pi = proportions(seed, t)
    init = state_step(fit, grid, support, pi)
    if fit.graph.weights.nnz and k:
        init = state_step(fit, grid, support, pi, init.q)
    best = init
    sig = {signature(best, t)}
    n = len(fit.rows)
    if not k:
        return best
    for it in range(1, 5):
        grid, support = ((best.grid, best.support) if fit.freeze else
                         segment(fit, *pool_counts(fit, best.q, best.grid, t)))
        nxt = state_step(fit, grid, support, proportions(best.q, t), best.q)
        gain = (nxt.value-best.value)/max(1, n)
        if gain < -1e-8:
            break
        nxt.updates = it
        nxt.moved = int(np.count_nonzero(np.max(np.abs(nxt.q-init.q), axis=1) > 1e-10))
        best = nxt
        s = signature(best, t)
        if gain < 1e-4 or s in sig:
            break
        sig.add(s)
    return best


def fixed_windows(fit):
    x = fit.x
    out = x.copy()
    if x.shape[1] < 2:
        return out
    same = fit.data.win_chr[1:] == fit.data.win_chr[:-1]
    for sl, _ in tiles(x):
        mid = x[sl]
        left, right = np.full_like(mid, np.nan), np.full_like(mid, np.nan)
        left[:, 1:] = np.where(same, mid[:, :-1], np.nan)
        right[:, :-1] = np.where(same, mid[:, 1:], np.nan)
        ok = np.isfinite(mid)
        out[sl][ok] = np.nanmedian(np.stack((left[ok], mid[ok], right[ok])), axis=0)
    return out


def fit_fixed(fit, seed, k, x):
    if not k:
        return alternate(fit, seed, k)
    labels = marginal(seed, fit.t).argmax(axis=1)
    for _ in range(4):
        cent = np.full((k+1, x.shape[1]), np.nan)
        for c in range(k+1):
            num = np.zeros(x.shape[1])
            den = np.zeros(x.shape[1], dtype=np.int64)
            for _, rr in tiles(np.flatnonzero(labels == c)):
                f = x[rr]
                ok = np.isfinite(f)
                num += np.where(ok, f, 0).sum(axis=0, dtype=np.float64)
                den += ok.sum(axis=0)
            np.divide(num, den, out=cent[c], where=den > 0)
        for sl, f in tiles(x):
            dist = np.full((len(f), k+1), np.inf)
            for c in range(k+1):
                shared = np.isfinite(f) & np.isfinite(cent[c])
                nn = shared.sum(axis=1)
                ss = np.where(shared, (f-cent[c])**2, 0).sum(axis=1)
                np.divide(ss, nn, out=dist[:, c], where=nn > 0)
            labels[sl] = np.where(np.isfinite(dist).any(axis=1), dist.argmin(axis=1), -1)
    qh = np.zeros((len(x), k+1))
    good = np.flatnonzero(labels >= 0)
    qh[good, labels[good]] = 1
    grid, support = segment(fit, *pool_counts(fit, qh, np.zeros((k, fit.data.B), np.uint8), np.ones(1)))
    pi = proportions(qh, np.ones(1))
    return state_step(fit, grid, support, pi)


def coherent(fit, contrast, support):
    links = fit.data.same & support[1:] & support[:-1]
    return bool(np.any(links & (contrast[1:] >= .25) & (contrast[:-1] >= .25)) or
                np.any(links & (contrast[1:] <= -.25) & (contrast[:-1] <= -.25)))


def remove_component(fit, state, src, dst):
    t = len(fit.t)
    q = state.q.copy()
    ss = slice(1+src*t, 1+(src+1)*t)
    if dst < 0:
        q[:, 0] += q[:, ss].sum(axis=1)
    else:
        q[:, 1+dst*t:1+(dst+1)*t] += q[:, ss]
    keep = np.arange(len(state.grid)) != src
    return np.column_stack((q[:, 0], q[:, 1:].reshape(len(q), len(keep), t)[:, keep].reshape(len(q), int(keep.sum())*t))), state.grid[keep]


def clean_fit(fit, seed, k, fixed, sibling, final):
    warm = None
    while True:
        st = alternate(fit, seed, k, warm) if fixed is None else fit_fixed(fit, seed, k, fixed)
        if not k:
            return st
        mass = marginal(st.q, fit.t).sum(axis=0)[1:]
        l = GRID[st.grid]
        support = st.support
        bad = [i for i in range(k) if mass[i] < 2 or not coherent(fit, l[i], support[i])]
        drop = None
        if bad:
            drop = (min(bad, key=lambda i: (mass[i], -i)), -1)
        elif sibling is not None and not coherent(fit, l[k-1]-l[sibling], support[k-1] & support[sibling]):
            drop = (k-1, sibling)
        elif final:
            for i in range(k):
                for j in range(i+1, k):
                    if not coherent(fit, l[i]-l[j], support[i] & support[j]):
                        drop = (j, i) if mass[i] >= mass[j] else (i, j)
                        break
                if drop is not None:
                    break
        if drop is None:
            return st
        seed, warm = remove_component(fit, st, *drop)
        k -= 1
        sibling = None


def start_one(fit):
    x = fit.x
    w = x.shape[1]
    energy = np.zeros(w)
    nobs = np.zeros(w, int)
    for _, z in tiles(x):
        ok = np.isfinite(z)
        energy += np.where(ok, z*z, 0).sum(axis=0, dtype=np.float64)
        nobs += ok.sum(axis=0)
    order = np.lexsort((np.arange(w), -energy))
    found = 0
    for j in order:
        if nobs[j] < 4 or energy[j] <= 0:
            continue
        ii = np.flatnonzero(np.isfinite(x[:, j]))
        rank = np.lexsort((fit.rows[ii], -np.abs(x[ii, j])))
        labels = np.zeros(len(x), int)
        labels[ii[rank[:(len(ii)+1)//2]]] = 1
        yield seeded(labels, 1, fit.t), None
        found += 1
        if found == 2:
            return
    if not found:
        yield seeded(np.ones(len(x), int), 1, fit.t), None


def split_starts(fit, state):
    k = len(state.grid)
    t = fit.t
    qc = marginal(state.q, t)
    owner = qc.argmax(axis=1)
    x = fit.x
    w = x.shape[1]
    n = np.zeros((k, w))
    sx = np.zeros_like(n)
    ss = np.zeros_like(n)
    for sl, z in tiles(x):
        present = np.isfinite(z)
        obs = np.where(present, z, 0).astype(np.float64)
        q = qc[sl, 1:]
        n += q.T @ present.astype(np.float64)
        sx += q.T @ obs
        ss += q.T @ (obs*obs)
    mu = np.divide(sx, n, out=np.zeros_like(sx), where=n > 0)
    err = np.maximum(0, ss - sx*mu)
    order = np.argsort(-err.ravel(), kind='stable')
    found = 0
    for flat in order:
        c, j = divmod(int(flat), w)
        if err[c, j] <= 0:
            break
        obs = np.flatnonzero(np.isfinite(x[:, j]) & (qc[:, c+1] > 0))
        if len(obs) < 4:
            continue
        residual = x[obs, j].astype(np.float64)-mu[c, j]
        rank = np.argsort(residual, kind='stable')
        cw = np.cumsum(qc[obs[rank], c+1])
        med = residual[rank[np.searchsorted(cw, .5*cw[-1])]]
        here = owner[obs] == c+1
        lo = here & (residual <= med)
        hi = here & (residual > med)
        if lo.sum() < 2 or hi.sum() < 2:
            continue
        labels = owner.copy()
        labels[obs[hi]] = k+1
        yield seeded(labels, k+1, t), c
        found += 1
        if found == 2:
            return


def row_split(data):
    val = np.zeros(data.S, bool)
    for rr in sections(data.section):
        order = np.lexsort((rr, data.ids[rr]))
        val[rr[order[3::4]]] = True
    return np.flatnonzero(~val), np.flatnonzero(val)


@dataclass
class Validation:
    rows: np.ndarray
    a: np.ndarray
    cols: tuple
    molecules: int
    depth: np.ndarray


def validation(data, rows, gene):
    cols = (np.flatnonzero(~data.view), np.flatnonzero(data.view))
    ok = np.zeros(len(rows), bool)
    if len(cols[0]) and len(cols[1]):
        for sl, rr in tiles(rows):
            ok[sl] = ((data.y[np.ix_(rr, cols[0])].sum(axis=1) > 0) &
                      (data.y[np.ix_(rr, cols[1])].sum(axis=1) > 0))
    rr = rows[ok]
    # A positive assayed bin count in each view implies assay support in each view.
    return Validation(rr, exposures(data, gene, rr), cols, int(data.n[rr].sum()), data.n[rr])


def heldout(data, val, st, t):
    # Unscaled log predictive density minus the common normal-only density.
    out = np.zeros(len(val.rows))
    if not len(st.grid):
        return out
    m = mixture(st.grid, t)
    m0, m1 = (np.ascontiguousarray(m[:, c]) for c in val.cols)
    lm0, lm1 = np.log(m0), np.log(m1)
    prior = logprior(st.pi, t)
    for sl, rr in tiles(val.rows):
        a = val.a[sl]
        c0, c1 = val.cols
        y0, y1 = data.y[np.ix_(rr, c0)], data.y[np.ix_(rr, c1)]
        n0, n1 = y0.sum(axis=1), y1.sum(axis=1)
        v0 = count_term(y0, a[:, c0], n0, m0, lm0)
        v1 = count_term(y1, a[:, c1], n1, m1, lm1)
        assign0 = temper(n0)[:, None]*v0 + prior
        assign1 = temper(n1)[:, None]*v1 + prior
        out[sl] = (logsumexp(assign0+v1, axis=1)-logsumexp(assign0, axis=1) +
                   logsumexp(assign1+v0, axis=1)-logsumexp(assign1, axis=1))
    return out


def search(fit, val, requested=None, fixed=None):
    kmax = min(5, len(fit.rows)//4)
    kmax = min(kmax, requested) if requested is not None else kmax
    chosen = alternate(fit, np.ones((len(fit.rows), 1)), 0)
    parts = None if val is None else np.zeros(len(val.rows))
    prev = chosen.value if val is None else 0.
    tried = survived = accepted = 0
    if not kmax or (val is not None and not val.molecules):
        return chosen, parts, (tried, survived, accepted)
    for k in range(1, kmax+1):
        best = None
        starts = start_one(fit) if k == 1 else split_starts(fit, chosen)
        for seed, sibling in starts:
            tried += 1
            st = clean_fit(fit, seed, k, fixed, sibling, final=(val is None))
            actual = len(st.grid)
            ev = heldout(fit.data, val, st, fit.t) if val is not None else None
            score = st.value if val is None else float(ev.sum()/val.molecules)
            if actual < k:
                if val is not None and score > prev:
                    chosen, parts, prev = st, ev, score
                continue
            survived += 1
            if best is None or score > best[0]:
                best = (score, st, ev)
        if best is None or (val is not None and best[0] - prev <= .001):
            break
        prev, chosen, parts = best
        accepted += 1
    return chosen, parts, (tried, survived, accepted)


def cna_and_labels(fit, st, all_rows):
    data, t = fit.data, fit.t
    k = len(st.grid)
    z = np.empty((data.S, data.B), dtype=np.float32)
    m = mixture(st.grid, t)
    qc = marginal(st.q, t)
    labels = np.full(data.S, -1, dtype=np.int32)
    modal = np.full(data.S, -1, dtype=np.int32)
    local = np.full(data.S, -1, dtype=np.intp)
    local[fit.rows] = np.arange(len(fit.rows))
    breaks = ((st.grid[:, 1:] != st.grid[:, :-1]) & st.support[:, 1:] & st.support[:, :-1])
    emitted = []
    rna_eligible = 0
    if k:
        top = qc[:, 1:].argmax(axis=1)
        ii = np.arange(len(top))
        strength = qc[ii, top+1]
        modal[fit.rows[strength > .5]] = top[strength > .5]
        posterior = softmax(rna_logits(fit, st.grid)+logprior(st.pi, t))
        pure = (st.q[:, 1:].reshape(len(ii), k, len(t)) @ t)[ii, top]
        mean_t = np.divide(pure, strength, out=np.zeros_like(pure), where=strength > 0)
        rna_eligible = int((marginal(posterior, t)[ii, top+1] >= .55).sum())
        pass_label = ((strength >= .8) & (marginal(posterior, t)[ii, top+1] >= .55) & (mean_t >= .65))
        used = fit.rows[pass_label]
        winner = top[pass_label]
        for c in winner:
            if int(c) not in emitted:
                emitted.append(int(c))
        for j, c in enumerate(emitted):
            labels[used[winner == c]] = j
    for sl, rr in tiles(all_rows):
        y, a = data.y[rr], fit.ref.a[sl]
        c = data.call[rr]
        at = a.sum(axis=1)
        e = a*np.divide(data.n[rr], at, out=np.zeros(len(rr)), where=at > 0)[:, None]
        f_rel = np.ones_like(e)
        active = local[rr] >= 0
        if k and active.any():
            aa = a[active]
            post = st.q[local[rr[active]]]
            f_rel[active] = (post*(at[active, None] / (aa @ m.T))) @ m
        yy, ee = y.copy(), e.copy()
        edge = c[:, :-1] & c[:, 1:] & data.same
        if k:
            b = modal[rr]
            hit = b >= 0
            edge[hit] &= ~breaks[b[hit]]
        for d in (1, 2):
            if data.B <= d:
                continue
            good = edge if d == 1 else edge[:, 1:] & edge[:, :-1]
            yy[:, :-d] += np.where(good, y[:, d:], 0)
            yy[:, d:] += np.where(good, y[:, :-d], 0)
            ee[:, :-d] += np.where(good, e[:, d:], 0)
            ee[:, d:] += np.where(good, e[:, :-d], 0)
        yy += 12*f_rel
        ee += 12
        yy /= ee
        np.log2(yy, out=yy)
        yy[~c] = np.nan
        z[sl] = yy
    return z, labels, emitted, rna_eligible


SCALES = np.array([1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 6, 7, 8])
DOSAGE = np.arange(1, 9)
LOC = np.log2(DOSAGE[None, :] / SCALES[:, None])


def history_priors(lam, lattice):
    a = np.arange(1, 5)
    p = np.exp(-np.abs(a-2)/.65)
    p /= p.sum()
    ans = []
    for mult in (1, 2):
        d = np.abs(DOSAGE[None, :]-mult*a[:, None])
        trans = (d == 0).astype(float) if lattice else np.exp(-d/lam)
        trans /= trans.sum(axis=1, keepdims=True)
        ans.append(p @ trans)
    return ans


def evidence(z, s, priors):
    d = (z[:, None, None]-LOC[None])/s[:, None, None]
    logt = -2.5*np.log1p(d*d/4) - np.log(s[:, None, None])
    # Student-t normalizing constant cancels in the two history log evidences.
    e, compat = [], []
    for p in priors:
        lp = np.full(8, -np.inf)
        np.log(p, out=lp, where=p > 0)
        e.append(logsumexp(logsumexp(logt+lp, axis=2).sum(axis=0))-np.log(len(SCALES)))
        hit = ((np.abs(d) <= 1) & (p[None, None, :] >= .05)).any(axis=2)
        compat.append(bool((10*hit.sum(axis=0) >= 9*len(z)).any()))
    return float(np.clip(.5*(e[1]-e[0]), -4, 4)), all(compat)


def wgd(fit, st, labels, emitted, mode):
    count = len(emitted)
    out = np.full(count, np.nan)
    delta = np.zeros(count)
    support = np.zeros(count, bool)
    ref_rows = np.flatnonzero(fit.ref.mask)
    if not count or len(ref_rows) < 2:
        return out, support
    data = fit.data
    u, v = pool_counts(fit, st.q, st.grid, fit.t)
    p0, p1 = history_priors(.55, mode == 'lattice'), history_priors(.8, mode == 'lattice')
    for cid, k in enumerate(emitted):
        if (labels == cid).sum() < 2:
            continue
        spt = st.support[k]
        run = (st.grid[k, 1:] == st.grid[k, :-1]) & spt[1:] & spt[:-1] & data.same
        cut = boundaries(~run)
        zz, ss, chrom = [], [], set()
        for lo, hi in zip(cut[:-1], cut[1:]):
            if hi-lo < 2 or not spt[lo] or (v[k, lo:hi] > 0).sum() < 2:
                continue
            vj = v[k, lo:hi].sum()
            if vj < 8:
                continue
            nr = sum(int(data.call[rr, lo:hi].any(axis=1).sum()) for _, rr in tiles(ref_rows))
            if nr < 2:
                continue
            uj = u[k, lo:hi].sum()
            zz.append(np.log2((uj+2)/(vj+2)))
            ss.append(np.sqrt(.12**2 + 1/((uj+2)*LN2**2) + .09/nr))
            chrom.add(data.chr_index[lo])
        if len(zz) < 3 or len(chrom) < 2:
            continue
        support[cid] = True
        if mode == 'neutral':
            continue
        z, s = np.array(zz), np.array(ss)
        d, compat = evidence(z, s, p0)
        d1, compat1 = evidence(z, 1.5*s, p1)
        if not (compat or compat1) and np.sign(d) == np.sign(d1):
            delta[cid] = np.sign(d)*min(abs(d), abs(d1))
    pattern = ((np.arange(1 << count)[:, None] >> np.arange(count)) & 1).astype(bool)
    if count == 1:
        prior = np.full(2, .5)
    else:
        prior = np.full(len(pattern), .25/(len(pattern)-2))
        prior[0], prior[-1] = .5, .25
    prob = softmax((np.log(prior) + pattern @ delta)[None, :])[0] @ pattern
    shrink = np.minimum(1, np.abs(delta)/2)
    out[support] = .5 + (prob[support]-.5)*shrink[support]
    return out, support


def coordinate_only_assignments(fit, st, img):
    """Assignment-only control on frozen training templates; not an RNA-free CNA fit."""
    g = make_graph(fit.data, fit.rows, fit.x, img, True, rna_gate=False).weights
    q = np.broadcast_to(st.pi, (len(fit.rows), len(st.pi))).copy()
    for _ in range(4):
        q = .5*q + .5*softmax(np.log(st.pi)[None, :] + .75*(g @ q))
    return q


# Regional WGD challenger. Its models and scores never feed the parent CNA path.
@dataclass
class RegionModel:
    grid: np.ndarray
    support: np.ndarray
    pi: np.ndarray
    rho: np.ndarray
    value: float

    def __post_init__(self):
        # All producers now supply state indices (including neutral zero and the empty null).
        self.grid = self.grid.astype(np.int8, copy=False)


def region_attr(data, names):
    for name in names:
        value = getattr(data, name, None)
        if value is not None:
            return value
    return None


def region_supplied(data):
    return bool(data.has_supplied)


def region_chromosomes(data):
    return data.chr_index


def region_tiles(data, rows):
    # At most sixteen tiles from each section, followed by a training-only support cap.
    rid = np.full(data.S, -1, dtype=np.int32)
    xy = region_attr(data, ('xy', 'coord', 'coords', 'coordinates', 'spatial_coords', 'spot_xy', 'spot_coordinates'))
    valid = region_attr(data, ('xy_valid', 'xy_ok', 'coord_valid', 'coords_valid', 'valid_coord', 'valid_xy', 'coord_ok', 'coordinate_valid', 'coordinate_mask', 'spatial_valid', 'coord_mask', 'xy_mask', 'coord_present'))
    if xy is None or valid is None:
        return rid
    xy, valid = np.asarray(xy), np.asarray(valid)
    if xy.shape != (data.S, 2) or valid.shape != (data.S,):
        return rid
    training = np.zeros(data.S, dtype=bool)
    training[rows] = True
    candidates = []
    for rr in sections(data.section):
        rr = rr[valid[rr].astype(bool)]  # Never inspect coordinate placeholders.
        rr = rr[np.isfinite(xy[rr]).all(axis=1)]
        tt = rr[training[rr]]
        if len(tt) < 4:
            continue
        cuts = np.quantile(xy[tt].astype(np.float64), [.25, .5, .75], axis=0)
        keys = np.zeros(len(rr), dtype=np.int8)
        for axis, stride in ((0, 1), (1, 4)):
            keys += stride * np.searchsorted(np.unique(cuts[:, axis]), xy[rr, axis], side='right')
        mass = np.bincount(keys[training[rr]], minlength=16)
        for j in np.flatnonzero(mass >= 4):
            candidates.append((int(mass[j]), rr[keys == j]))
    candidates.sort(key=lambda item: -item[0])
    for g, (_, rr) in enumerate(candidates[:64]):
        rid[rr] = g
    return rid


def region_prior(model, rid, t):
    base = logprior(model.pi, t)
    if not len(model.rho):
        return base
    idx = np.maximum(rid, 0)
    tumor = model.pi[1:] / model.pi[1:].sum()
    delta = np.log(model.rho[idx]) - np.log(tumor)
    delta[rid < 0] = 0.
    prior = np.broadcast_to(base, (len(rid), len(base))).copy()
    prior[:, 1:] += np.repeat(delta, len(t), axis=1)
    return prior


def region_weights(fit, model, rid, emit=False):
    m = mixture(model.grid, fit.t)
    lm = np.log(m)
    prior = logprior(model.pi, fit.t)
    q = np.empty((len(fit.rows), len(m)), dtype=np.float32)
    labels = np.full(fit.data.S, -1, dtype=np.int32) if emit else None
    value = rna_n = 0
    for sl, rr in tiles(fit.rows):
        n = fit.data.n[rr]
        v = temper(n)[:, None] * count_term(fit.data.y[rr], fit.ref.a[fit.ia[sl]], n, m, lm)
        z = v + region_prior(model, rid[rr], fit.t)
        ll = logsumexp(z, axis=1)
        here = np.exp(z - ll[:, None])
        q[sl] = here
        value += ll.sum()
        if emit:
            c = marginal(here, fit.t)[:, 1:]
            top = c.argmax(axis=1)
            j = np.arange(len(rr))
            strength = c[j, top]
            pure = (here[:, 1:].reshape(len(rr), len(model.grid), len(fit.t)) @ fit.t)[j, top]
            rna = marginal(softmax(v + prior), fit.t)[j, top + 1] >= .55
            rna_n += int(rna.sum())
            keep = (strength >= .8) & rna & (pure >= .65 * strength)
            labels[rr[keep]] = top[keep]
    return q, float(value), labels, rna_n


def region_potts(gain, support, chrom, cost):
    # Exact finite-state DP for per-bin gain with a constant state-change charge.
    out = np.zeros(len(support), dtype=np.int8)  # RATE indices; state zero is neutral.
    cuts = np.flatnonzero(np.r_[True, (~support[:-1] | ~support[1:] | (chrom[:-1] != chrom[1:])), True])
    for lo, hi in zip(cuts[:-1], cuts[1:]):
        if not support[lo]:
            continue
        vals = gain[:, lo].copy()
        back = np.zeros((hi - lo, len(GRID)), dtype=np.int8)
        states = np.arange(len(GRID), dtype=np.int8)
        for j in range(lo + 1, hi):
            win = int(vals.argmax())
            switch = vals[win] - cost > vals
            back[j - lo] = np.where(switch, win, states)
            vals = np.maximum(vals, vals[win] - cost) + gain[:, j]
        win = int(vals.argmax())
        for j in range(hi - 1, lo - 1, -1):
            out[j] = win
            win = back[j - lo, win]
    return out


def region_refit(fit, grid, q, rid, regional, chrom):
    k, b = grid.shape
    t = fit.t
    # The first update can receive an all-zero neutral seed rather than a RegionModel.
    m = mixture(grid.astype(np.int8, copy=False), t)[1:]
    obs = np.zeros((len(m), b))
    ex = np.zeros_like(obs)
    assays = np.zeros_like(obs)
    mass = np.zeros((64, k))
    totals = np.zeros(k + 1)
    for sl, rr in tiles(fit.rows):
        here = q[sl].astype(np.float64)
        a = fit.ref.a[fit.ia[sl]].astype(np.float64, copy=False)
        qc = marginal(here, t)
        positive = fit.data.n[rr] > 0
        qc[~positive] = 0
        totals += qc.sum(axis=0)
        g = rid[rr]
        good = regional & positive & (g >= 0)
        np.add.at(mass, g[good], qc[good, 1:])
        w = here[:, 1:] * positive[:, None]
        obs += w.T @ fit.data.y[rr]
        denom = a @ m.T
        ex += (w * np.divide(fit.data.n[rr, None], denom, out=np.zeros_like(denom), where=denom > 0)).T @ a
        assays += w.T @ (a > 0)
    pi = (totals + .5) / (totals.sum() + .5 * len(totals))
    rho = (mass + 8. * (pi[1:] / pi[1:].sum())) / (mass.sum(axis=1, keepdims=True) + 8.) if regional else np.empty((0, k))
    obs, ex, assays = (v.reshape(k, len(t), b) for v in (obs, ex, assays))
    supported = (assays.sum(axis=1) >= 1.5) & (ex.sum(axis=1) >= 1.)
    ratios = 1. + t[None, :] * (RATE[:, None] - 1.)
    updated = np.zeros_like(grid)
    for c in range(k):
        gain = np.log(ratios) @ obs[c] - (ratios - 1.) @ ex[c]
        updated[c] = region_potts(gain, supported[c], chrom, 3.)
    return RegionModel(updated, supported, pi, rho, -np.inf)


def region_complexity(model, chrom):
    active = model.support & (model.grid != 0.)
    start = np.ones_like(active)
    start[:, 1:] = (~active[:, :-1] | (model.grid[:, 1:] != model.grid[:, :-1]) | (chrom[1:] != chrom[:-1]))
    return int(np.count_nonzero(active & start))


def region_fit_start(fit, rid, chrom, initial, regional, k):
    if isinstance(initial, RegionModel):
        best = initial
        q, value, _, _ = region_weights(fit, best, rid)
        objective = value - .5 * region_complexity(best, chrom)
    else:
        best = None
        q = initial
        objective = -np.inf
    seen = set()
    for _ in range(6):
        oldgrid = best.grid if best is not None else np.zeros((k, fit.data.B))
        trial = region_refit(fit, oldgrid, q, rid, regional, chrom)
        del q
        q, value, _, _ = region_weights(fit, trial, rid)
        complexity = region_complexity(trial, chrom)
        obj = value - .5 * complexity
        # Exact-grid two-cycle detection does not stop a stable grid whose priors are still improving.
        sig = trial.grid.tobytes()
        prior_sig = None if best is None else best.grid.tobytes()
        if obj <= objective + 1e-7 or (sig in seen and sig != prior_sig):
            break
        best, objective = trial, obj
        seen.add(sig)
    if best is None:
        return None
    # Re-evaluate after any rejected update; q used for model selection must match the selected template.
    del q
    q, value, _, _ = region_weights(fit, best, rid)
    soft = np.zeros(k + 1)
    for sl, _ in tiles(fit.rows):
        soft += marginal(q[sl], fit.t).sum(axis=0)
    if (np.any(soft[1:] < 2.) or np.any(~(best.support & (best.grid != 0)).any(axis=1)) or
            len(np.unique(best.grid, axis=0)) != k):
        return None
    best.value = value - .5 * np.log1p(len(fit.rows)) * (k + region_complexity(best, chrom))
    return best


def region_family(fit, rid, chrom, regional):
    # Rank signed RNA windows on training spots only. The two starts of each order use different windows.
    var = np.zeros(fit.x.shape[1])
    for j in range(len(var)):
        z = fit.x[:, j]
        z = z[np.isfinite(z)]
        if len(z) >= 4:
            var[j] = z.var()
    windows = np.flatnonzero(var > 0)
    windows = windows[np.argsort(-var[windows], kind='stable')[:2]]
    b = fit.data.B
    best = RegionModel(np.zeros((0, b)), np.zeros((0, b), bool), np.ones(1), np.zeros((0, 0)), 0.)
    for k in range(1, min(4, len(fit.rows)//4) + 1):
        if k == 1:
            starts = (next(start_one(fit), (None, None))[0],)
        else:
            starts = windows
        for start in starts:
            if start is None:
                continue
            if k == 1:
                q = start.astype(np.float32, copy=False)
                starts = ()
                del start
            else:
                z = fit.x[:, start]
                ok = np.flatnonzero(np.isfinite(z))
                if len(ok) < 4 * k:
                    continue
                ranked = ok[np.argsort(z[ok], kind='stable')]
                labels = np.zeros(len(z), dtype=np.int32)
                for c, positions in enumerate(np.array_split(ranked, k), 1):
                    labels[positions] = c
                q = seeded(labels, k, fit.t).astype(np.float32, copy=False)
            trial = region_fit_start(fit, rid, chrom, q, regional, k)
            del q
            if trial is not None and trial.value > best.value:
                best = trial
    return best


def region_domains(data, rows, cols):
    keep = np.empty(len(rows), bool)
    for sl, rr in tiles(rows):
        keep[sl] = ((data.y[np.ix_(rr, cols[0])].sum(axis=1) > 0) &
                    (data.y[np.ix_(rr, cols[1])].sum(axis=1) > 0))
    return rows[keep]


def region_predict(data, rows, cols, gene, rid, t, regional, global_fit, fixed):
    # Return totals (model x assignment view), on precisely the same entries.
    empty = np.empty((0, 0))
    frozen = ((regional, False), (global_fit, False), (regional, True), (fixed, False))
    prepared = []
    for st, location_only in frozen:
        copies = mixture(st.grid, t)
        m = tuple(np.ascontiguousarray(copies[:, c]) for c in cols)
        prepared.append((st, location_only, m, tuple(np.log(v) for v in m)))
    scores = np.zeros((4, 2))
    for _, rr in tiles(rows):
        a = exposures(data, gene, rr)
        yy = tuple(data.y[np.ix_(rr, c)] for c in cols)
        n = tuple(y.sum(axis=1) for y in yy)
        for j, (st, location_only, m, lm) in enumerate(prepared):
            if not len(st.grid):
                continue  # Exactly the common normal-only baseline on this full domain.
            if isinstance(st, RegionModel):
                prior = region_prior(st, rid[rr], t)
            else:
                prior = logprior(st.pi, t)
            v = tuple(count_term(yy[i], a[:, cols[i]], n[i], m[i], lm[i]) for i in range(2))
            for i in range(2):
                assign = prior if location_only else prior + temper(n[i])[:, None] * v[i]
                scores[j, i] += (logsumexp(assign + v[1-i], axis=1) - logsumexp(assign, axis=-1)).sum()
    return scores


def region_challenge(data, img, opt, fit, state, labels, emitted, train, val, report):
    from scipy.optimize import linear_sum_assignment

    old = (state, labels, emitted)
    eligible = selected = pool = 0
    accepted = moved = survived = 0
    margins = None
    result = old
    retained = int(fit.ref.mask.sum())
    if region_supplied(data) and not opt.freeze_template:
        cols = (np.flatnonzero(~data.view), np.flatnonzero(data.view))
        hold = region_domains(data, val, cols)
        eligible = int(data.n[hold].sum())
        # Supplied flags qualify validation support only; retain all of hold for scoring.
        test = hold[~data.supplied[hold]]
        chrom = region_chromosomes(data)
        rna_opt = argparse.Namespace(**vars(opt))
        rna_opt.graph = 'rna'
        tr = fit_scope(data, train, img, rna_opt)
        good = region_domains(data, tr.rows, cols)
        pool = len(good)
        if len(test) and min(map(len, cols)) >= 8:
            assayed = np.zeros(data.B, bool)
            for _, rr in tiles(good):
                assayed |= data.call[rr].any(axis=0)
            if tr.ref.mask.sum() >= 2 and pool >= 4 and all(assayed[c].sum() >= 8 for c in cols):
                rid = region_tiles(data, tr.rows[data.n[tr.rows] > 0])
                global_fit = region_family(tr, rid, chrom, False)
                regional = region_family(tr, rid, chrom, True)
                fixed, _, _ = search(tr, None, requested=4, fixed=fixed_windows(tr))
                values = region_predict(data, hold, cols, tr.ref.gene, rid, tr.t, regional, global_fit, fixed)
                del fixed, global_fit
                if np.isfinite(values).all():
                    selected = eligible
                    margins = (values[0] - values[1:].max(axis=0)) / eligible
                del tr
                if retained >= 2 and margins is not None and np.all(margins > 1e-10) and len(regional.grid) > 1:
                    full_rid = region_tiles(data, fit.rows[data.n[fit.rows] > 0])
                    # Start each full-fit tile at the global conditional tumor prior.
                    cond = regional.pi[1:] / regional.pi[1:].sum()
                    seed = RegionModel(regional.grid, regional.support, regional.pi,
                                       np.tile(cond, (64, 1)), -np.inf)
                    full = region_fit_start(fit, full_rid, chrom, seed, True, len(regional.grid))
                    if full is not None and full is not seed:
                        q, value, proposed, _ = region_weights(fit, full, full_rid, emit=True)
                        won = list(dict.fromkeys(int(c) for c in proposed if c >= 0))
                        survived = len(won)
                        if survived == len(regional.grid):
                            ids = np.full(survived, -1, dtype=np.int32)
                            ids[won] = np.arange(survived)
                            both = (labels >= 0) & (proposed >= 0)
                            counts = np.zeros((len(emitted), survived), dtype=np.int64)
                            np.add.at(counts, (labels[both], ids[proposed[both]]), 1)
                            i, j = linear_sum_assignment(-counts)
                            moved = int(np.count_nonzero((labels >= 0) | (proposed >= 0)) - counts[i, j].sum())
                            ok = proposed >= 0
                            proposed[ok] = ids[proposed[ok]]
                            # Use template indices in the order that was assigned to output labels.
                            new_state = State(grid=full.grid, support=full.support, q=q, pi=full.pi,
                                              value=value, updates=0, moved=0)
                            result = (new_state, proposed, won)
                            accepted = 1
    if report:
        diagnostic('branch_coverage', 9, eligible=pool, selected=pool if selected else 0, reference_depth=retained)
        diagnostic('intervention', 9, eligible=eligible, selected=selected, changed=0,
                   **({'statistic_min': margins[0], 'statistic_max': margins[1], 'threshold': 1e-10}
                      if margins is not None else {}))
        diagnostic('intervention', 10, eligible=len(fit.rows), selected=len(fit.rows) if accepted else 0,
                   changed=moved)
        diagnostic('branch_applied', 10, selected=accepted, entries=survived)
    return result


def run(data, img, opt, report=True):
    train, val = row_split(data)
    tr = fit_scope(data, train, img, opt)
    ev = validation(data, val, tr.ref.gene)
    learned, parts, counts = search(tr, ev)
    target = len(learned.grid)
    if report:
        if ev.molecules and len(tr.rows) >= 4:
            _, fixed_parts, _ = search(tr, ev, fixed=fixed_windows(tr))
            # Report a margin only after the matched comparator returns actual scores.
            diff = parts - fixed_parts
            changed = np.abs(diff) > 1e-10
            diagnostic('intervention', 1, eligible=ev.molecules, selected=ev.molecules,
                       changed=int(ev.depth[changed].sum()), statistic_median=diff.sum()/ev.molecules,
                       statistic_min=parts.sum()/ev.molecules, statistic_max=fixed_parts.sum()/ev.molecules,
                       threshold=.001)
        else:
            diagnostic('intervention', 1, eligible=0, selected=0, changed=0)
        diagnostic('branch_coverage', 6, eligible=counts[0], selected=counts[1])
    del tr, learned, ev, parts
    all_rows = np.arange(data.S)
    fit = fit_scope(data, all_rows, img, opt)
    state, _, final_counts = search(fit, None, requested=target)
    cna, labels, emitted, rna_n = cna_and_labels(fit, state, all_rows)
    wgd_state, labels, emitted = region_challenge(data, img, opt, fit, state, labels, emitted, train, val, report)
    scores, supported = wgd(fit, wgd_state, labels, emitted, opt.history)
    if report:
        diagnostic('branch_coverage', 0, eligible=fit.ref.eligible, selected=int(fit.ref.mask.sum()))
        diagnostic('branch_coverage', 2, eligible=data.S, selected=int(img.patch.sum()))
        diagnostic('branch_applied', 2, selected=int(img.valid.sum()), entries=data.S)
        gg = fit.graph
        diagnostic('intervention', 2, eligible=gg.edges, selected=gg.image_edges, changed=gg.changed,
                   **({'mean_absolute_change': gg.sum_change/gg.edges} if gg.edges else {}))
        diagnostic('intervention', 3, eligible=len(emitted), selected=int(supported.sum()),
                   changed=int(np.count_nonzero(supported & (scores != .5))))
        diagnostic('intervention', 4, eligible=len(fit.rows), selected=rna_n, changed=int((labels >= 0).sum()))
        diagnostic('intervention', 5, eligible=len(fit.rows),
                   selected=len(fit.rows) if state.updates else 0, changed=state.moved)
        diagnostic('branch_coverage', 7, eligible=final_counts[0], selected=final_counts[1])
        if opt.coordinate_control:
            cq = coordinate_only_assignments(fit, state, img)
            diff = np.max(np.abs(cq-marginal(state.q, fit.t)), axis=1)
            diagnostic('intervention', 8, eligible=len(cq), selected=len(cq), changed=int((diff > 1e-6).sum()),
                       **({'mean_absolute_change': diff.mean(), 'threshold': 1e-6} if len(diff) else {}))
    return dict(relative_cna=cna, callable_mask=data.call, clone_labels=labels,
                normal_reference_mask=fit.ref.mask, wgd_clone_ids=np.arange(len(emitted), dtype=np.int32),
                wgd_score=scores)


def audit_image(data, img, opt, full):
    from copy import copy
    stripped = copy(opt)
    stripped.graph = 'space'
    withheld = Image(np.empty((0, 0), np.float32), np.zeros(data.S, bool), np.zeros(data.S, bool))
    other = run(data, withheld, stripped, report=False)
    rows = np.arange(data.S)
    n = np.zeros(data.S, dtype=np.int64)
    changed = n.copy()
    abs_sum = np.zeros(data.S)
    for sl, rr in tiles(rows):
        call = full['callable_mask'][sl] & other['callable_mask'][sl]
        diff = np.abs(full['relative_cna'][sl]-other['relative_cna'][sl])
        n[sl] = call.sum(axis=1)
        changed[sl] = (call & (diff > 1e-6)).sum(axis=1)
        abs_sum[sl] = np.where(call, diff, 0).sum(axis=1, dtype=np.float64)
    for ident, mask in ((10, np.ones(data.S, bool)), (11, img.patch)):
        cells = int(n[mask].sum())
        valid = mask & (n > 0)
        frac = changed[valid]/n[valid]
        diagnostic('intervention', ident, eligible=cells, selected=cells, changed=int(changed[mask].sum()),
                   **({'statistic_min': frac.min(), 'statistic_median': np.median(frac), 'statistic_max': frac.max(),
                       'mean_absolute_change': abs_sum[mask].sum()/cells, 'threshold': 1e-6} if cells else {}))
        diagnostic('branch_applied', ident, selected=int(valid.sum()), entries=int(mask.sum()),
                   **({'mean_own_weight': frac.mean()} if cells else {}))
    means = []
    for k in full['wgd_clone_ids']:
        keep = (n > 0) & (full['clone_labels'] == k)
        if keep.any():
            means.append(float(np.mean(changed[keep]/n[keep])))
    diagnostic('branch_coverage', 12, eligible=len(full['wgd_clone_ids']), selected=len(means))
    if means:
        diagnostic('branch_applied', 12, selected=len(means), entries=len(full['wgd_clone_ids']), mean_own_weight=np.mean(means))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--graph', choices=('aligned', 'rna', 'space', 'stain', 'shuffled'), default='aligned')
    p.add_argument('--force-t1', action='store_true')
    p.add_argument('--freeze-template', action='store_true')
    p.add_argument('--history', choices=('grammar', 'lattice', 'neutral'), default='grammar')
    p.add_argument('--coordinate-control', action='store_true')
    p.add_argument('--audit-image', action='store_true')
    opt = p.parse_args()
    with np.load(opt.input, allow_pickle=False) as archive:
        data = Data(archive)
        img = read_image(data, archive, opt.graph)
    result = run(data, img, opt)
    if opt.audit_image and opt.graph in ('aligned', 'stain', 'shuffled'):
        audit_image(data, img, opt, result)
    with open(opt.output, 'wb') as fh:
        np.savez_compressed(fh, **result)


if __name__ == '__main__':
    main()
