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


class SplitData(Data):
    """Keep the original supplied candidates separate from retained normals."""
    def __init__(self, archive):
        super().__init__(archive)
        self.split_candidates = np.asarray(archive.get('reference_mask', np.zeros(self.S, bool)), dtype=bool)


# Keep Data(...) as the common entry point for CLI and direct callers.
Data = SplitData


def split_rna_fit(fit, exclude=None):
    if exclude is None:
        rows, ia, x = fit.rows, fit.ia, fit.x
    else:
        keep = ~exclude[fit.rows]
        rows, ia, x = fit.rows[keep], fit.ia[keep], fit.x[keep]
    g = make_graph(fit.data, rows, x, None, False)
    return Fit(fit.data, fit.ref, rows, ia, x, g, fit.t, fit.freeze)


def split_supported(fit, state, targets):
    qc = marginal(state.q, fit.t)
    winners = qc.argmax(axis=1)
    for c in targets:
        if (qc[:, c+1].sum() < 2 or np.count_nonzero(winners == c+1) < 2
                or not state.support[c].any()):
            return False
    return True


def split_path_seed(fit, stem):
    """One deterministic archived responsibility constructor per path level."""
    k = len(stem.grid)
    if k == 0:
        magnitude = np.zeros(len(fit.rows))
        for sl, _ in tiles(fit.rows):
            x = fit.x[sl]
            if x.shape[1]:
                magnitude[sl] = np.max(np.where(np.isfinite(x), np.abs(x), 0), axis=1)
        median = np.median(magnitude)
        labels = (magnitude >= median).astype(np.intp)
        return seeded(labels, 1, fit.t), None
    qc = marginal(stem.q, fit.t)
    labels = qc.argmax(axis=1)
    sizes = np.bincount(labels, minlength=k+1)
    for parent in np.argsort(-sizes[1:], kind='stable') + 1:
        rows = np.flatnonzero(labels == parent)
        if len(rows) < 4 or not fit.x.shape[1]:
            continue
        mass = np.zeros(fit.x.shape[1]); total = mass.copy(); moment = mass.copy()
        for _, ii in tiles(rows):
            xx = fit.x[ii]
            have = np.isfinite(xx)
            w = qc[ii, parent, None] * have
            xx = np.where(have, xx, 0)
            mass += w.sum(axis=0)
            total += (w*xx).sum(axis=0)
            moment += (w*xx*xx).sum(axis=0)
        z = np.maximum(1e-12, mass)
        v = np.where(mass >= 2, moment/z - (total/z)**2, 0)
        j = int(np.argmax(v))
        if v[j] <= 0:
            continue
        xx = fit.x[rows, j]
        ii = rows[np.isfinite(xx)]
        if len(ii) < 4:
            continue
        order = np.lexsort((fit.rows[ii], fit.x[ii, j]))
        if fit.x[ii[order[0]], j] == fit.x[ii[order[-1]], j]:
            continue
        labels[ii[order[len(order)//2:]]] = k+1
        return seeded(labels, k+1, fit.t), np.vstack((stem.grid, stem.grid[parent-1]))
    return None, None


def split_training_stem(fit):
    stem = alternate(fit, np.ones((len(fit.rows), 1)), 0)
    # Reserve one of the five slots for the experiment's sibling.
    for k in range(1, 5):
        seed, warm = split_path_seed(fit, stem)
        if seed is None:
            break
        trial = alternate(fit, seed, k, warm)
        if (trial.value <= stem.value + 1e-8 or not np.any(trial.grid)
                or not split_supported(fit, trial, range(k))):
            break
        stem = trial
    return stem


def split_windows(fit, support):
    b = fit.data.B
    cuts = boundaries(~(support[1:] & support[:-1] & fit.data.same))
    start, stop = [], []
    for lo, hi in zip(cuts[:-1], cuts[1:]):
        if lo >= b or not support[lo]:
            continue
        for width in (1, 2, 4, 8):
            if hi-lo >= width:
                jj = np.arange(lo, hi-width+1, dtype=np.intp)
                start.append(jj)
                stop.append(jj+width)
    if not start:
        return np.empty(0, np.intp), np.empty(0, np.intp)
    return np.concatenate(start), np.concatenate(stop)


def split_window_sum(x, lo, hi):
    p = np.empty((len(x), x.shape[1]+1), dtype=np.float64)
    p[:, 0] = 0
    np.cumsum(x, axis=1, dtype=np.float64, out=p[:, 1:])
    return p[:, hi] - p[:, lo]


def split_residual(fit, stem, c, sl, rr, lo, hi, m):
    # Conditional-on-component mean and variance of raw window molecules.
    a = fit.ref.a[fit.ia[sl]]
    n = fit.data.n[rr]
    t = len(fit.t)
    q = stem.q[sl, 1+c*t:1+(c+1)*t]
    mass = q.sum(axis=1)
    q = q / np.maximum(mass[:, None], 1e-300)
    obs = split_window_sum(fit.data.y[rr], lo, hi)
    have = split_window_sum(a, lo, hi) > 0
    mean = np.zeros_like(obs)
    second = np.zeros_like(obs)
    for j in range(t):
        am = a*m[j]
        denom = am.sum(axis=1)
        prob = split_window_sum(am, lo, hi) / np.maximum(denom[:, None], 1e-300)
        np.clip(prob, 0., 1., out=prob)
        mu = n[:, None]*prob
        mean += q[:, j, None]*mu
        second += q[:, j, None]*(mu*(1-prob) + mu*mu)
    np.subtract(obs, mean, out=obs, where=have)
    np.divide(obs, np.sqrt(np.maximum(1., second-mean*mean)), out=obs, where=have)
    obs[~have] = 0
    return obs.clip(-8., 8.), have, mass


def split_rank(fit, stem):
    ranked = []
    for c in range(len(stem.grid)):
        lo, hi = split_windows(fit, stem.support[c])
        if not len(lo):
            continue
        m = mixture(stem.grid[c:c+1], fit.t)[1:]
        # Rows are in the deterministic training order; interleave disjoint subsets.
        mass = np.zeros((2, 2, 2, len(lo)))
        moment = np.zeros_like(mass)
        for sl, rr in tiles(fit.rows):
            z, have, w = split_residual(fit, stem, c, sl, rr, lo, hi, m)
            for f in (0, 1):
                local = slice((f-sl.start) % 2, None, 2)
                for d, sign in enumerate((1, -1)):
                    zz = sign*z[local]
                    ww = w[local, None]*have[local]
                    tail = zz > 1.
                    for g, side in enumerate((tail, ~tail)):
                        ws = ww*side
                        mass[f, d, g] += ws.sum(axis=0)
                        moment[f, d, g] += (ws*zz).sum(axis=0)
        sep = moment[:, :, 0]/np.maximum(mass[:, :, 0], 1e-12) - moment[:, :, 1]/np.maximum(mass[:, :, 1], 1e-12)
        balance = mass.min(axis=2)/np.maximum(mass.sum(axis=2), 1e-12)
        quality = np.where((mass >= 1.).all(axis=(0, 2)), (sep*np.sqrt(balance)).min(axis=0), 0.)
        for d, sign in enumerate((1, -1)):
            for j in np.argsort(-quality[d], kind='stable')[:2]:
                if quality[d, j] > 0:
                    ranked.append((-float(quality[d, j]), c, int(lo[j]), int(hi[j]), sign))
    return sorted(ranked)[:2]


def sibling_update(fit, template, targets, q):
    blocks = [q[:, 1+c*len(fit.t):1+(c+1)*len(fit.t)] for c in targets]
    subq = np.column_stack((np.zeros(len(q)), *blocks))
    ix = np.asarray(targets)
    sg, ss = segment(fit, *pool_counts(fit, subq, template.grid[ix], fit.t))
    grid, support = template.grid.copy(), template.support.copy()
    grid[ix], support[ix] = sg, ss
    return grid, support


def sibling_pair(fit, stem, start):
    _, c, lo, hi, sign = start
    k = len(stem.grid)
    targets = (c, k)
    t = len(fit.t)
    m = mixture(stem.grid[c:c+1], fit.t)[1:]
    seed = np.column_stack((stem.q, np.zeros((len(fit.rows), t))))
    old = slice(1+c*t, 1+(c+1)*t)
    for sl, rr in tiles(fit.rows):
        z, have, _ = split_residual(fit, stem, c, sl, rr, np.array([lo]), np.array([hi]), m)
        share = np.where(have, .05 + .9/(1.+np.exp(-2.*(sign*z-1.))), .5)
        seed[sl, -t:] = stem.q[sl, old]*share
        seed[sl, old] = stem.q[sl, old]*(1.-share)
    warm = State(np.vstack((stem.grid, stem.grid[c])), np.vstack((stem.support, stem.support[c])),
                 seed, proportions(seed, fit.t), stem.value)
    grid, support = sibling_update(fit, warm, targets, seed)
    fixed = state_step(fit, grid, support, warm.pi)
    if not split_supported(fit, fixed, targets):
        return None
    best = fixed
    seen = {signature(fixed, fit.t)}
    for it in range(1, 5):
        grid, support = sibling_update(fit, best, targets, best.q)
        nxt = state_step(fit, grid, support, fixed.pi)
        gain = (nxt.value-best.value) / len(fit.rows)
        if gain < -1e-8 or not split_supported(fit, nxt, targets):
            break
        nxt.updates = it
        nxt.moved = int(np.count_nonzero(np.max(np.abs(nxt.q-fixed.q), axis=1) > 1e-10))
        best = nxt
        sig = signature(best, fit.t)
        if gain < 1e-4 or sig in seen:
            break
        seen.add(sig)
    common = stem.support.all(axis=0) & fixed.support.all(axis=0) & best.support.all(axis=0)
    # Select support using training bins only; never revisit after an outer result.
    halves = np.arange(fit.data.B) % 2 == 0
    if not ((common & halves).any() and (common & ~halves).any()):
        return None
    if not np.any((fixed.grid[c] != fixed.grid[k]) & common) or not np.any((best.grid[c] != best.grid[k]) & common):
        return None
    return fixed, best, targets, common


@dataclass
class SplitTrace:
    invoked: int = 0
    training: int = 0
    completed: int = 0
    accepted: int = 0
    emitted: int = 0
    changed: int = 0
    eligible: tuple = (0, 0)
    represented: tuple = (0, 0)
    margins: tuple = ()


def train_siblings(tr, trace):
    data = tr.data
    if not data.split_candidates.any() or tr.freeze:
        return None
    trace.invoked = 1
    fit = split_rna_fit(tr, data.split_candidates)
    if len(fit.rows) < 4 or data.B < 2:
        return None
    stem = split_training_stem(fit)
    if not len(stem.grid):
        return None
    starts = split_rank(fit, stem)
    trace.training = int(bool(starts))
    pair = None
    for start in starts:
        trial = sibling_pair(fit, stem, start)
        if trial is not None and (pair is None or trial[1].value > pair[1].value):
            pair = trial
        del trial
    if pair is None:
        return None
    return stem, *pair


def compare_siblings(tr, rows, trained, trace):
    if trained is None:
        return None
    stem, fixed, alt, targets, common = trained
    data, t = tr.data, tr.t
    rows = rows[~data.split_candidates[rows]]
    half = np.arange(data.B) % 2 == 0
    original = (half, ~half)
    use = tuple(np.flatnonzero(h & common) for h in original)
    model = []
    for arm in (stem, fixed, alt):
        rate = mixture(arm.grid, t)
        model.append((tuple((rate[:, jj], np.log(rate[:, jj])) for jj in use), logprior(arm.pi, t)))
    eligible = [0, 0]
    represented = [0, 0]
    weights = np.zeros(2)
    gain = np.zeros((2, 2))
    c = targets[0]
    for _, rr in tiles(rows):
        a = exposures(data, a=tr.ref.gene, rows=rr)
        y = data.y[rr]
        depth = [y[:, h].sum(axis=1, dtype=np.int64) for h in original]
        keep = (depth[0] > 0) & (depth[1] > 0)
        for h in original:
            keep &= a[:, h].sum(axis=1) > 0
        for d in (0, 1):
            eligible[d] += int(depth[1-d][keep].sum(dtype=np.int64))
        if not keep.any():
            continue
        yy, aa, nn = [], [], []
        for jj in use:
            ax = a[:, jj]
            yx = np.where(ax > 0, y[:, jj], 0)
            aa.append(ax); yy.append(yx); nn.append(yx.sum(axis=1, dtype=np.int64))
            keep &= (nn[-1] > 0) & (ax.sum(axis=1) > 0)
        if not keep.any():
            continue
        ll = []
        for grids, lp in model:
            ll.append((tuple(count_term(yy[d][keep], aa[d][keep], nn[d][keep], *grids[d]) for d in (0, 1)), lp))
        for d in (0, 1):
            score = []
            n_assign = nn[d][keep]
            n_score = nn[1-d][keep]
            for j, (parts, lp) in enumerate(ll):
                post = temper(n_assign)[:, None]*parts[d]+lp
                post -= logsumexp(post, axis=1, keepdims=True)
                if j == 0:
                    w = np.exp(logsumexp(post[:, 1+c*len(t):1+(c+1)*len(t)], axis=1))
                score.append(logsumexp(post+parts[1-d], axis=1))
            good = (w > 0) & np.isfinite(score[0]) & np.isfinite(score[1]) & np.isfinite(score[2])
            if good.any():
                represented[d] += int(n_score[good].sum(dtype=np.int64))
                weights[d] += w[good].sum()
                gain[d, 0] += np.dot(w[good], (score[2][good]-score[0][good])/n_score[good])
                gain[d, 1] += np.dot(w[good], (score[2][good]-score[1][good])/n_score[good])
    trace.eligible = tuple(eligible)
    trace.represented = tuple(represented)
    if not all(represented) or not np.all(weights > 0):
        return None
    margin = gain / weights[:, None]
    if not np.isfinite(margin).all():
        return None
    trace.completed = 1
    trace.margins = tuple(tuple(float(x) for x in line) for line in margin)
    if np.all(margin[:, 0] > 0.) and np.all(margin[:, 1] >= 0.) and gain[:, 1].sum() > 0.:
        trace.accepted = 1
        return alt, targets
    return None


def transfer_siblings(full, winner):
    if winner is None or not full.ref.mask.any():
        return None
    template, targets = winner
    fit = split_rna_fit(full)
    if len(fit.rows) < 4:
        return None
    init = state_step(fit, template.grid, template.support, template.pi)
    grid, support = sibling_update(fit, init, targets, init.q)
    final = state_step(fit, grid, support, template.pi)
    if not split_supported(fit, final, targets) or final.value < init.value - 1e-8*len(fit.rows):
        return None
    final.updates = 1
    final.moved = int(np.count_nonzero(np.max(np.abs(final.q-init.q), axis=1) > 1e-10))
    return final


def report_siblings(trace):
    diagnostic('branch_coverage', 9, eligible=trace.invoked, selected=trace.training)
    diagnostic('branch_applied', 9, entries=trace.completed, selected=trace.emitted)
    diagnostic('intervention', 9, eligible=trace.invoked, selected=trace.accepted, changed=trace.changed)
    for d, ident in enumerate((10, 11)):
        fields = {}
        if trace.margins:
            stem, fixed = trace.margins[d]
            fields = dict(statistic_min=min(stem, fixed), statistic_median=stem,
                          statistic_max=max(stem, fixed), threshold=0.)
        diagnostic('intervention', ident, eligible=trace.eligible[d], selected=trace.represented[d],
                   changed=0, **fields)


def run(data, img, opt, report=True):
    train, val = row_split(data)
    tr = fit_scope(data, train, img, opt)
    split_trace = SplitTrace()
    trained = train_siblings(tr, split_trace)
    winner = compare_siblings(tr, val, trained, split_trace)
    del trained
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
    parent_state = state
    trial = transfer_siblings(fit, winner)
    adopted = None
    if trial is not None:
        trial_cna, trial_labels, trial_emitted, _ = cna_and_labels(fit, trial, all_rows)
        del trial_cna
        if all(c in trial_emitted for c in winner[1]):
            adopted = (trial, trial_labels, trial_emitted)
    del trial, winner
    cna, labels, emitted, rna_n = cna_and_labels(fit, state, all_rows)
    if adopted is not None:
        state, new_labels, emitted = adopted
        split_trace.emitted = 1
        split_trace.changed = int(state.grid.shape != parent_state.grid.shape
                                  or not np.array_equal(state.grid, parent_state.grid)
                                  or not np.array_equal(state.q, parent_state.q)
                                  or not np.array_equal(new_labels, labels))
        labels = new_labels
    scores, supported = wgd(fit, state, labels, emitted, opt.history)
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
                   selected=len(fit.rows) if parent_state.updates else 0, changed=parent_state.moved)
        diagnostic('branch_coverage', 7, eligible=final_counts[0], selected=final_counts[1])
        report_siblings(split_trace)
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
