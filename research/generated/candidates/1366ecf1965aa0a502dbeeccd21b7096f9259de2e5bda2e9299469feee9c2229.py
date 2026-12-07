"""Replicated RNA event refitting on the immutable host bin axis."""
import argparse
from bisect import bisect_left
from collections import deque
from dataclasses import dataclass
from hashlib import sha256
import json
import os
import warnings

for _name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_name] = '2'

import numpy as np
from scipy.special import logsumexp

TGRID = np.array([.35, .65, 1.])
WIDTH = 4096
CELLS = 64 * WIDTH


def diagnostic(stage, mechanism_id, **fields):
    fields.update(stage=stage, mechanism_id=mechanism_id)
    print('[bioalgo-diagnostic] ' + json.dumps(fields, allow_nan=False, separators=(',', ':')), flush=True)


def io_status(event, **fields):
    print('[bioalgo-io] ' + json.dumps(dict(event=event, **fields), allow_nan=False, separators=(',', ':')), flush=True)


def slabs(rows, width=1):
    size = max(1, min(64, CELLS // max(1, width)))
    for i in range(0, len(rows), size):
        yield slice(i, min(len(rows), i + size)), rows[i:i + size]


def spans(width):
    for start in range(0, width, WIDTH):
        yield slice(start, min(width, start + WIDTH))


def median_missing(a, axis):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmedian(a, axis=axis)


class Observations:
    def __init__(self, path):
        io_status('load_started', scratch_bytes_written=0)
        loaded_member_bytes = 0
        with np.load(path, allow_pickle=False) as archive:
            keys = set(archive.files)

            def get(key, optional=False):
                nonlocal loaded_member_bytes
                if optional and key not in keys:
                    return None
                array = archive[key]
                loaded_member_bytes += array.nbytes
                return array

            self.y = get('counts')
            self.m = get('count_mask')
            self.S, self.G = self.y.shape
            self.map = get('gene_to_bin')
            bin_ids = get('bin_ids')
            self.B = len(bin_ids)
            self.chrom = get('bin_chromosomes')
            self.cuts = np.ones(self.B + 1, dtype=bool)
            if self.B > 1:
                self.cuts[1:self.B] = self.chrom[1:] != self.chrom[:-1]
            starts, ends, gids = get('starts'), get('ends'), get('gene_ids')
            genes = np.lexsort((gids, ends, starts, self.map))
            gb = self.map[genes]
            if self.G:
                new = np.r_[True, gb[1:] != gb[:-1]]
                within = np.arange(self.G) - np.maximum.accumulate(np.where(new, np.arange(self.G), 0))
                choose_a = ((within + gb) % 2) == 0
            else:
                choose_a = np.zeros(0, dtype=bool)
            self.spot = get('spot_ids')
            self.section = get('section_ids')
            self.order = np.lexsort((self.spot, self.section))
            self.rank = np.empty(self.S, dtype=np.intp)
            self.rank[self.order] = np.arange(self.S)
            self.ref = np.asarray(get('reference_mask'), dtype=bool)
            self.xy = get('coordinates')
            valid = get('spatial_valid_mask', optional=True)
            self.valid = np.zeros(self.S, dtype=bool) if self.xy is None else np.isfinite(self.xy).all(axis=1)
            if valid is not None:
                self.valid &= valid
            flag = get('image_available', optional=True)
            self.image = self.pix = self.imask = None
            if flag is not None and bool(flag.item()):
                self.image = get('image_rgb')
                self.pix = get('image_coordinates')
                self.imask = get('image_mask')
        io_status('load_completed', loaded_member_bytes=loaded_member_bytes,
                  supplied_reference=int(self.ref.any()))
        self.A = Fold(self, genes[choose_a])
        self.C = Fold(self, genes[~choose_a])
        self.F = Fold(self, genes, (self.A.D + self.C.D, self.A.n + self.C.n))

    @staticmethod
    def mapped(shape, dtype):
        # Preserve zero initialization for workspaces with partially written rows.
        return np.zeros(shape, dtype=dtype)

    def canonical(self, rows):
        return rows[np.argsort(self.rank[rows], kind='stable')]


class Fold:
    def __init__(self, obs, genes, totals=None):
        self.o, self.genes = obs, genes
        self.size = len(genes)
        self.bins = np.asarray(obs.map[genes], dtype=np.intp)
        self.bin_sizes = np.bincount(self.bins, minlength=obs.B)
        self.chunks = []
        for a in range(0, self.size, 32):
            s = slice(a, min(self.size, a + 32))
            b = self.bins[s]
            first = np.flatnonzero(np.r_[True, b[1:] != b[:-1]])
            self.chunks.append((s, genes[s], b[first], first))
        if totals is not None:
            self.D, self.n = totals
        else:
            self.D = np.zeros(obs.S, dtype=np.float64)
            self.n = np.zeros(obs.S, dtype=np.int64)
            for _, rr in slabs(obs.order):
                depth = np.zeros(len(rr))
                num = np.zeros(len(rr), dtype=np.int64)
                for _, gg, _, _ in self.chunks:
                    iy = np.ix_(rr, gg)
                    m = obs.m[iy]
                    depth += np.sum(obs.y[iy], axis=1, where=m, dtype=np.float64)
                    num += m.sum(axis=1)
                self.D[rr], self.n[rr] = depth, num

    def rate(self, rows, prior):
        if not self.size:
            return prior.copy(), np.zeros(0, dtype=bool)
        rows = self.o.canonical(rows[self.D[rows] > 0])
        counts = np.zeros((5, self.size))
        expo = np.zeros_like(counts)
        for sl, rr in slabs(rows):
            level = self.D[rr] * self.size / self.n[rr]
            levels = [(np.arange(sl.start, sl.stop) % 5) == j for j in range(5)]
            for s, gg, _, _ in self.chunks:
                iy = np.ix_(rr, gg)
                m = self.o.m[iy]
                y = np.where(m, self.o.y[iy], 0)
                for j, ix in enumerate(levels):
                    counts[j, s] += np.sum(y[ix], axis=0, dtype=np.float64)
                    expo[j, s] += level[ix] @ m[ix]
        has = (expo > 0).any(axis=0)
        estimates = (counts + 10 * prior) / (expo + 10)
        estimates[expo <= 0] = np.nan
        r = median_missing(estimates, axis=0)
        r[~has] = prior[~has]
        np.maximum(r, 1e-8 / self.size, out=r)
        r /= r.sum()
        return r, has

    def uniform(self):
        return np.full(self.size, 1. / max(1, self.size))

    def bin_rate(self, q):
        return np.bincount(self.bins, weights=q, minlength=self.o.B)

    def aggregate(self, rr, q, residual=False):
        D = self.D[rr]
        shape = (len(rr), self.o.B)
        Y = np.zeros(shape, dtype=np.float64)
        E = np.zeros_like(Y)
        X = None
        n = np.zeros(shape, dtype=np.int32) if residual else None
        for s, gg, b, first in self.chunks:
            iy = np.ix_(rr, gg)
            m = self.o.m[iy]
            Y[:, b] += np.add.reduceat(np.where(m, self.o.y[iy], 0), first, axis=1, dtype=np.float64)
            E[:, b] += np.add.reduceat(m * q[s], first, axis=1)
            if residual:
                n[:, b] += np.add.reduceat(m, first, axis=1, dtype=np.int32)
        total = E.sum(axis=1)
        factor = np.divide(D, total, out=np.zeros_like(D), where=total > 0)
        E *= factor[:, None]
        if residual:
            X = np.zeros_like(Y)
            for s, gg, b, first in self.chunks:
                iy = np.ix_(rr, gg)
                m = self.o.m[iy]
                y = np.where(m, self.o.y[iy], 0)
                X[:, b] += np.add.reduceat(np.where(m, np.log2((y + 1.) / (1. + factor[:, None] * q[s])), 0.), first, axis=1)
            np.divide(X, n, out=X, where=n > 0)
            X = smooth(X, E, self.o.cuts, weighted=False).astype(np.float32)
        return Y, E, X


@dataclass
class Panel:
    rows: np.ndarray
    D: np.ndarray
    Y: np.ndarray
    E: np.ndarray
    X: object = None


def panel(fold, rows, q, residual=False):
    shape = (len(rows), fold.o.B)
    Y, E = (np.empty(shape, dtype=np.float64) for _ in range(2))
    X = np.empty(shape, dtype=np.float32) if residual else None
    for sl, rr in slabs(rows, fold.o.B):
        y, e, x = fold.aggregate(rr, q, residual)
        Y[sl], E[sl] = y, e
        if residual:
            X[sl] = x
    return Panel(rows, fold.D[rows], Y, E, X)


def smooth(values, E, cuts, weighted, row_cuts=None):
    valid = E > 0
    link = valid[:, 1:] & valid[:, :-1] & ~cuts[1:-1] if E.shape[1] else valid[:, :0]
    if row_cuts is not None and E.shape[1]:
        link &= ~row_cuts[:, 1:-1]
    wt = E if weighted else valid
    total = values * wt
    denom = wt.astype(np.float64, copy=True)
    for d in (1, 2):
        if E.shape[1] <= d:
            break
        joint = link if d == 1 else (link[:, 1:] & link[:, :-1])
        total[:, d:] += np.where(joint, values[:, :-d] * wt[:, :-d], 0.)
        total[:, :-d] += np.where(joint, values[:, d:] * wt[:, d:], 0.)
        denom[:, d:] += np.where(joint, wt[:, :-d], 0.)
        denom[:, :-d] += np.where(joint, wt[:, d:], 0.)
    np.divide(total, denom, out=total, where=valid)
    total[~valid] = np.nan
    return total


def run_intervals(good, cuts):
    good = np.asarray(good, dtype=bool)
    if not len(good):
        return
    a = np.flatnonzero(good & np.r_[True, ~good[:-1] | cuts[1:-1]])
    b = np.flatnonzero(good & np.r_[~good[1:] | cuts[1:-1], True]) + 1
    yield from zip(a.tolist(), b.tolist())


def round_robin(seq):
    q = deque(map(iter, seq))
    while q:
        it = q.popleft()
        v = next(it, None)
        if v is not None:
            yield v
            q.append(it)


class Blocks:
    def __init__(self, obs):
        self.groups = []
        self.block = np.empty(obs.S, dtype=np.intp)
        self.row_only = np.zeros(obs.S, dtype=bool)
        self.section_code = np.empty(obs.S, dtype=np.intp)
        number = 0
        if not obs.S:
            return
        section_values = obs.section[obs.order]
        bounds = np.r_[0, 1 + np.flatnonzero(section_values[1:] != section_values[:-1]), obs.S]
        for s, (a, b) in enumerate(zip(bounds[:-1], bounds[1:])):
            rr = obs.order[a:b]
            self.section_code[rr] = s
            ok = rr[obs.valid[rr]]
            if len(ok):
                coords = obs.xy[ok]
                ok = ok[np.lexsort((obs.rank[ok], coords[:, 1], coords[:, 0]))]
            bad = sorted(rr[~obs.valid[rr]], key=lambda i: (sha256(repr((obs.section[i].item() if hasattr(obs.section[i], 'item') else obs.section[i], obs.spot[i].item() if hasattr(obs.spot[i], 'item') else obs.spot[i])).encode()).digest(), obs.rank[i]))
            chunks = [x[i:i + 8] for x in (ok, np.asarray(bad, dtype=np.intp)) for i in range(0, len(x), 8)]
            if len(chunks) < 5:
                self.row_only[rr] = True
                chunks = [x[i:i + 1] for x in chunks for i in range(len(x))]
            self.groups.append(chunks)
            for x in chunks:
                self.block[x] = number
                number += 1

    def panels(self, obs):
        from itertools import islice
        p = min(2048, max(24, 1048576 // max(1, obs.B)))
        split = (0, 0, 0, 1, 2)
        return tuple(obs.canonical(np.fromiter(islice(round_robin([chunk for group in self.groups for j, chunk in enumerate(group) if split[j % 5] == f]), p), dtype=np.intp)) for f in range(3))

    def bank(self, eligible):
        from itertools import islice
        return np.fromiter(islice(round_robin([round_robin([c[eligible[c]] for c in group]) for group in self.groups]), 8192), dtype=np.intp)


def patches(o):
    features = None
    good = np.zeros(o.S, dtype=bool)
    if o.image is None or not np.any(o.imask):
        return features, good
    features = o.mapped((o.S, 128), np.float32)
    H, W = o.image.shape[:2]
    h = np.array([.65, .70, .29]); h /= h.sum()
    e = np.array([.07, .99, .11]); e /= e.sum()
    for i in o.order[o.imask[o.order]]:
        x, y = o.pix[i]
        if not (np.isfinite(x) and np.isfinite(y)):
            continue
        if not (15.5 <= x < W - 15.5 and 15.5 <= y < H - 15.5):
            continue
        x, y = int(np.floor(x + .5)), int(np.floor(y + .5))
        od = -np.log((o.image[y-16:y+16, x-16:x+16].astype(np.float64) + 1.) / 256.)
        if (od.mean(axis=2) >= .15).sum() < 256:
            continue
        v = []
        for z in (od[8:24, 8:24], od):
            d = len(z) // 4
            hp, ep = z @ h, z @ e
            for a in range(0, len(z), d):
                for b in range(0, len(z), d):
                    ht, et = hp[a:a+d, b:b+d], ep[a:a+d, b:b+d]
                    v.extend((ht.mean(), et.mean(), np.abs(np.diff(ht, axis=1)).mean(), np.abs(np.diff(ht, axis=0)).mean()))
        features[i] = np.clip(np.asarray(v) / 2., 0., 1.)
        good[i] = True
    return features, good


class Graph:
    def __init__(self, obs, blocks, eligible, bank, sketches, features, patch_ok, image_counts):
        self.o, self.block, self.bank = obs, blocks, bank
        self.sketch, self.features, self.patch_ok = sketches, features, patch_ok
        self.counts = image_counts
        self.group = {}
        self.xy = np.zeros((len(bank), 2))
        width = min(obs.B, 64)
        self.indices = np.arange(width, dtype=np.intp) * obs.B // max(1, width)
        sections = blocks.section_code[bank]
        eligible_rows = obs.order[eligible[obs.order]]
        # Canonical rows put each section in one consecutive group.
        codes = blocks.section_code[eligible_rows]
        for sec in np.unique(sections):
            ix = np.flatnonzero(sections == sec)
            rr = eligible_rows[np.searchsorted(codes, sec, 'left'):np.searchsorted(codes, sec, 'right')]
            scale = np.max(np.abs(obs.xy[rr]).astype(np.float64))
            if not scale:
                scale = 1.
            self.xy[ix] = obs.xy[bank[ix]] / scale
            self.group[sec] = (scale, tuple(sorted((self.key(self.xy[j], obs.rank[bank[j]], k), j) for j in ix) for k in range(4)))

    @staticmethod
    def key(xy, rank, k):
        x, y = xy
        a, b = ((x, y), (y, x), (x + y, x - y), (x - y, x + y))[k]
        return a, b, int(rank)

    def neighbors(self, i, x):
        empty = (np.zeros(0, dtype=np.intp), np.zeros(0))
        o = self.o
        if not o.valid[i] or not len(x):
            return empty
        entry = self.group.get(self.block.section_code[i])
        if entry is None:
            return empty
        scale, orders = entry
        xy = o.xy[i] / scale
        cs = set()
        for k, seq in enumerate(orders):
            key = self.key(xy, o.rank[i], k)
            at = bisect_left(seq, (key, -1))
            end = at + int(at < len(seq) and seq[at][0] == key)
            cs.update(j for _, j in seq[max(0, at-3):at])
            cs.update(j for _, j in seq[end:end+3])
        if not cs:
            return empty
        jj = np.asarray(sorted(cs, key=lambda j: o.rank[self.bank[j]]), dtype=np.intp)
        vals = self.sketch[jj]
        joint = np.isfinite(vals) & np.isfinite(x)
        n = joint.sum(axis=1)
        use = n > 0
        if not use.any():
            return empty
        d = np.minimum(1., np.where(joint[use], np.abs(vals[use] - x), 0.).sum(axis=1, dtype=np.float64) / n[use])
        jj = jj[use]
        g = np.linalg.norm(self.xy[jj] - xy, axis=1)
        if np.max(g) > 0:
            g /= np.max(g)
        rank = o.rank[self.bank[jj]]
        base = g + d
        ordered = np.lexsort((rank, base))
        original = set(ordered[:6])
        applied = False
        if self.patch_ok[i]:
            slots = np.flatnonzero(self.patch_ok[self.bank[jj[ordered]]])
            if len(slots) >= 2:
                s = ordered[slots]
                diff = np.abs(self.features[self.bank[jj[s]]] - self.features[i]).mean(axis=1, dtype=np.float64)
                ordered[slots] = s[np.lexsort((rank[s], base[s] + .5 * diff))]
                applied = True
        take = ordered[:6]
        revised = set(take)
        nedge = len(original | revised)
        self.counts[0] += nedge
        self.counts[1] += nedge if applied else 0
        self.counts[2] += len(original ^ revised)
        return jj[take], np.exp(-g[take]) * (1. - d[take] / 2.)


def train_graph(o, blocks, A, features, patch_ok, image_counts):
    eligible = np.zeros(o.S, dtype=bool)
    eligible[A.rows] = (A.D > 0) & o.valid[A.rows]
    bank = blocks.bank(eligible)
    ix = np.searchsorted(o.rank[A.rows], o.rank[bank])
    J = min(o.B, 64)
    sketch_idx = np.arange(J) * o.B // max(1, J)
    graph = Graph(o, blocks, eligible, bank, A.X[np.ix_(ix, sketch_idx)], features, patch_ok, image_counts)
    X = A.X.copy()
    for j, i in enumerate(A.rows):
        if not eligible[i]:
            continue
        z, w = graph.neighbors(i, A.X[j, graph.indices])
        if len(z):
            for sl in spans(o.B):
                values = A.X[ix[z], sl]
                ok = np.isfinite(values)
                d = w @ ok
                m = w @ np.where(ok, values, 0.)
                change = np.isfinite(A.X[j, sl]) & (d > 0)
                X[j, sl][change] = .75 * A.X[j, sl][change] + .25 * m[change] / d[change]
    return X


@dataclass
class Template:
    r: np.ndarray
    J: np.ndarray
    segments: tuple


@dataclass
class Model:
    A: tuple
    C: tuple = ()
    archive: tuple = ()
    primary: tuple = ()


def cuts_for(templates, cuts):
    result = cuts.copy()
    for p in templates:
        for a, b in p.segments:
            result[a] = result[b] = True
    return result


def segment(P, N, J, cuts, mode='dyadic'):
    r = np.ones_like(J)
    segments = []
    # C support is positive exposure, with a whole-segment minimum of one.
    good = J > 0 if mode == 'fixed' else J >= 1
    for a, b in run_intervals(good, cuts):
        w = J[a:b]
        d = P[a:b] - N[a:b]
        cp = np.r_[0., np.cumsum(d)]
        cj = np.r_[0., np.cumsum(w)]
        single = np.log2(np.clip((d + 4.) / (w + 4.), .25, 4.))
        cx = np.r_[0., np.cumsum(w * single)]

        def estimate(x, y):
            j = cj[y] - cj[x]
            return float(np.clip((cp[y] - cp[x] + 4.) / (j + 4.), .25, 4.)) if j >= 1 else 1.

        def reduction(x, y, old, new):
            return (old - new) * ((old + new) * (cj[y] - cj[x]) - 2. * (cx[y] - cx[x]))

        def fit(x, y, v):
            if mode == 'dyadic' and y - x >= 4:
                mid = (x + y) // 2
                left, right = estimate(x, mid), estimate(mid, y)
                log, l, u = np.log2([v, left, right])
                if abs(l - u) >= .15 and reduction(x, mid, log, l) + reduction(mid, y, log, u) > 1.:
                    fit(x, mid, left)
                    fit(mid, y, right)
                    return
            if cj[y] - cj[x] >= 1:
                r[a+x:a+y] = v
                segments.append((a+x, a+y))

        fit(0, b-a, estimate(0, b-a))
    return Template(r, J, tuple(segments))


def components(g):
    return np.column_stack((g[:, 0], g[:, 1:].reshape(len(g), (g.shape[1]-1)//3, 3).sum(axis=2)))


def pool(data, gamma):
    g = gamma[:, 1:].reshape(len(gamma), (gamma.shape[1]-1)//3, 3)
    w, wt = g.sum(axis=2), g @ TGRID
    return w.T @ data.Y, (w - wt).T @ data.E, wt.T @ data.E


def fit_from_pool(pooled, cuts, mode='dyadic'):
    return tuple(segment(p, n, j, cuts, mode) for p, n, j in zip(*pooled))


def modifiers(templates, B):
    u = np.ones((1 + 3*len(templates), B))
    for k, p in enumerate(templates):
        u[1+3*k:4+3*k] += TGRID[:, None] * (p.r - 1.)
    return u


def evidence(data, u, tempered):
    ans = np.zeros((len(data.rows), len(u)), dtype=np.float64)
    if len(u) == 1:
        return ans
    lu = np.log(u[1:])
    for sl, _ in slabs(data.rows, data.E.shape[1]):
        E = data.E[sl]
        D = data.D[sl]
        denom = E.sum(axis=1)
        norm = E @ u[1:].T
        np.divide(norm, denom[:, None], out=norm, where=denom[:, None] > 0)
        norm[denom <= 0] = 1.
        v = data.Y[sl] @ lu.T - D[:, None] * np.log(norm)
        if tempered:
            v /= np.maximum(1., D / 128.)[:, None]
        ans[sl, 1:] = v
    return ans


def logits(data, u):
    x = evidence(data, u, True)
    if len(u) > 1:
        x[:, 0] -= np.log(2.)
        x[:, 1:] -= np.log(2. * (len(u)-1))
    return x


def posterior(x, forced):
    x[forced] = -np.inf
    x[forced, 0] = 0.
    obj = logsumexp(x, axis=1)
    return np.exp(x - obj[:, None]), float(obj.sum())


def molecular(data, templates, ref):
    u = modifiers(templates, data.E.shape[1])
    return posterior(logits(data, u), ref[data.rows] | (data.D <= 0))


@dataclass
class SearchCounts:
    starts: int = 0
    seeded: int = 0
    viable: int = 0
    updates: int = 0
    accepted: int = 0
    changed: int = 0


def alternating(o, A, C, seed, tally):
    forced = o.ref[A.rows] | (A.D <= 0)
    tally.starts += 1
    if not np.all(np.count_nonzero(components(seed)[:, 1:] > 0, axis=0) >= 2):
        return None
    tally.seeded += 1
    a = fit_from_pool(pool(A, seed), o.cuts)
    g, obj = molecular(A, a, o.ref)
    signature = tuple(p.segments for p in a)
    seen = {signature}
    for _ in range(5):
        prop = fit_from_pool(pool(A, g), o.cuts)
        new_g, new_obj = molecular(A, prop, o.ref)
        tally.updates += 1
        if new_obj < obj - 1e-8 * np.count_nonzero(~forced):
            break
        delta = max((float(np.max(np.abs(p.r - q.r))) for p, q in zip(prop, a) if len(p.r)), default=0.)
        sign = tuple(p.segments for p in prop)
        stop = sign in seen and delta < 1e-3
        tally.accepted += 1
        tally.changed += int(delta > 0. or sign != signature)
        a, g, obj, signature = prop, new_g, new_obj, sign
        seen.add(sign)
        if stop:
            break
    membership = components(g)
    if not all(p.segments and np.count_nonzero(membership[:, j] >= .5) >= 2 for j, p in enumerate(a, 1)):
        return None
    tally.viable += 1
    c = fit_from_pool(pool(C, g), cuts_for(a, o.cuts), 'fixed')
    return Model(a, c), g


def starts(o, A, X, model, g):
    mem = components(g)
    available = (A.D > 0) & ~o.ref[A.rows]
    best = []
    for parent in (range(1, len(model.A)+1) if model.A else (0,)):
        ix = np.flatnonzero(available & (mem[:, parent] >= .5))
        if len(ix) < 4:
            continue
        y = X[ix]
        present = np.isfinite(y)
        good = present.any(axis=0)
        if parent:
            good &= model.A[parent-1].J >= 1
        n = np.zeros((len(ix), o.B + 1), dtype=np.int32)
        x = np.zeros((len(ix), o.B + 1))
        np.cumsum(present, axis=1, dtype=np.int32, out=n[:, 1:])
        np.cumsum(np.where(present, y, 0.), axis=1, dtype=np.float64, out=x[:, 1:])
        del present, y
        for a, b in run_intervals(good, o.cuts):
            windows = {(a, b)} if b-a >= 2 else set()
            for length in (2, 4, 8, 16, 32):
                windows.update((l, l + length) for l in range(a, b-length+1, length//2))
            for l, r in sorted(windows):
                counts = n[:, r] - n[:, l]
                ok = 2 * counts >= r-l
                if np.count_nonzero(ok) < 4:
                    continue
                vals = (x[ok, r] - x[ok, l]) / counts[ok]
                q1, q3 = np.quantile(vals, [.25, .75])
                stat = (q3 - q1) * np.sqrt(len(vals))
                if stat <= 0:
                    continue
                key = (-float(stat), l, r, parent)
                if len(best) == 3 and key >= best[-1][0]:
                    continue
                eligible = ix[ok]
                rank = np.argsort(vals, kind='stable')
                m = len(vals)//2
                low, high = eligible[rank[:m]], eligible[rank[m:]]
                c = (key, low, high, float(np.median(vals[rank[:m]])), float(np.median(vals[rank[m:]])))
                best = [v for v in best if v[0][1:3] != (l, r)] + [c]
                best.sort(key=lambda v: v[0]); best = best[:3]
    return best


def split_seed(g, proposal):
    (_, _, _, parent), low, high, lmedian, hmedian = proposal
    if not parent:
        take = low if abs(lmedian) > abs(hmedian) else high
        out = np.zeros((len(g), 4))
        out[:, 0] = 1.
        out[take, 0] = 0.
        out[take, 1:4] = 1./3.
        return out
    out = np.column_stack((g, np.zeros((len(g), 3))))
    p = slice(1+3*(parent-1), 1+3*parent)
    out[:, p] *= .5
    out[:, -3:] = out[:, p]
    out[low, p] *= 2.
    out[low, -3:] = 0.
    out[high, -3:] *= 2.
    out[high, p] = 0.
    return out


def closest(model):
    best = None
    for j, a in enumerate(model.A, 1):
        for k, b in enumerate(model.A[j:], j+1):
            ok = (a.J >= 1) & (b.J >= 1)
            dist = float(np.sqrt(np.mean(np.square(np.log2(a.r[ok]) - np.log2(b.r[ok]))))) if ok.any() else np.inf
            key = (dist, j, k)
            if best is None or key < best:
                best = key
    return None if best is None else best[1:]


def merge_seed(g, j, k):
    out = g.copy()
    a, b = 1 + 3*(j-1), 1 + 3*(k-1)
    out[:, a:a+3] += out[:, b:b+3]
    return np.delete(out, np.arange(b, b+3), axis=1)


@dataclass(frozen=True)
class Event:
    left: int
    right: int
    a: int
    b: int
    sign: int


def event_arrays(model, A, g):
    r = [np.ones(A.E.shape[1])] + [p.r for p in model.A]
    j = [g[:, 0] @ A.E] + [p.J for p in model.A]
    return r, j


def pick_event(model, cuts, rates, support, left, right):
    both = (support[left] >= 1) & (support[right] >= 1)
    bounds = cuts_for(model.A, cuts)
    best = None
    # Enumerate the frozen A-cut union before checking competitor support.
    edges = np.r_[0, np.flatnonzero(bounds[1:-1]) + 1, both.size]
    for a, b in zip(edges[:-1], edges[1:]):
        if b-a < 2 or not both[a:b].all():
            continue
        delta = np.log2(rates[left][a]) - np.log2(rates[right][a])
        if abs(delta) < .15:
            continue
        strength = abs(delta) * np.sqrt(min(support[left][a:b].sum(), support[right][a:b].sum()))
        key = (-float(strength), a, b)
        if best is None or key < best[0]:
            best = key, Event(left, right, a, b, 1 if delta > 0 else -1)
    return None if best is None else best[1]


def attach_events(o, old, new, A, g, kind, pair):
    K = len(new.A)
    rates, support = event_arrays(new, A, g)
    if kind == 'initial':
        mapping = {0: (0,)}
        new_event = pick_event(new, o.cuts, rates, support, 1, 0)
    elif kind == 'split':
        j = pair[0]
        mapping = {k: ((k, K) if k == j else (k,)) for k in range(K)}
        new_event = pick_event(new, o.cuts, rates, support, j, K)
    else:
        j, k = pair
        mapping = {i: (j if i == k else i - int(i > k),) for i in range(K+2)}
        new_event = None
    if kind != 'merge' and new_event is None:
        return False
    history = [] if new_event is None else [new_event]
    for event in old.archive:
        for x in mapping[event.left]:
            for y in mapping[event.right]:
                if x != y:
                    history.append(Event(x, y, event.a, event.b, event.sign))
    new.archive = tuple(dict.fromkeys(history))
    primary = []
    for k in range(1, K+1):
        chosen = None
        for e in new.archive:
            if k not in (e.left, e.right):
                continue
            sl = slice(e.a, e.b)
            w = np.minimum(support[e.left][sl], support[e.right][sl])
            if np.any(w < 1.):
                continue
            diff = np.log2(rates[e.left][sl]) - np.log2(rates[e.right][sl])
            if e.sign * float((w @ diff) / w.sum()) >= .15:
                chosen = e
                break
        if chosen is None:
            return False
        primary.append(chosen)
    new.primary = tuple(primary)
    return True


@dataclass(frozen=True)
class Move:
    kind: str
    pair: tuple


# Search context has one lifetime, and cannot affect training or final refitting.
_selection = None


class Prediction(tuple):
    def __new__(cls, model, values):
        obj = super().__new__(cls, values)
        obj.model = model
        return obj


def c_prediction(o, model, A, C):
    return Prediction(model, whole_prediction(o, model, A, C))


def whole_prediction(o, model, A, C):
    g, _ = molecular(A, model.A, o.ref)
    if not model.A:
        return components(g), np.zeros(len(A.rows))
    ll = evidence(C, modifiers(model.C, o.B), False)
    # One joint (clone, dilution) state explains the entire held-out C row.
    gp = np.full_like(g, -np.inf)
    np.log(g, out=gp, where=g > 0)
    ratio = logsumexp(gp + ll, axis=1)
    return components(g), np.divide(ratio, C.D, out=np.zeros_like(ratio), where=C.D > 0)


class ReplicationAudit:
    def __init__(self):
        self.scopes = self.left = self.right = 0
        self.values = []

    def add(self, nl, nr, signed):
        self.scopes += 1
        self.left += nl
        self.right += nr
        if signed is not None and np.isfinite(signed):
            self.values.append(float(signed))

    def report(self, mid):
        diagnostic('branch_coverage', mid, eligible=self.left+self.right, selected=self.left)
        diagnostic('intervention', mid, eligible=self.scopes, selected=len(self.values), changed=0,
                   threshold=.08, **summary_interval(self.values))


def replication(o, blocks, event, A, C, membership, eligible=None, audit=None):
    a, b = event.a, event.b
    ey = C.E[:, a:b].sum(axis=1)
    yy = C.Y[:, a:b].sum(axis=1)
    base = (A.D > 0) & (C.D > 0) & (ey > 0) & ~o.ref[C.rows]
    if eligible is not None:
        base &= eligible
    left = base & (membership[:, event.left] >= .65)
    right = base & (membership[:, event.right] >= .65) if event.right else np.zeros(len(base), dtype=bool)

    def passes(l, r, record=None):
        nl, nr = int(l.sum()), int(r.sum())
        signed = None
        if nl >= 2 and (not event.right or nr >= 2):
            v = np.log2((yy[l].sum() + 2.) / (ey[l].sum() + 2.))
            if event.right:
                v -= np.log2((yy[r].sum() + 2.) / (ey[r].sum() + 2.))
            signed = event.sign * v
        if record is not None:
            record.add(nl, nr, signed)
        return signed is not None and signed >= .08

    pooled = passes(left, right, None if audit is None else audit[0])
    if not pooled and audit is None:
        return None
    members = left | right
    sec = blocks.section_code[C.rows]
    sections = frozenset(int(s) for s in np.unique(sec[members])
                         if passes(left & (sec == s), right & (sec == s), None if audit is None else audit[1]))
    row_only = blocks.row_only[C.rows]
    if audit is not None:
        block = blocks.block[C.rows]
        for bcode in np.unique(block[members & ~row_only]):
            inside = (block == bcode) & ~row_only
            passes(left & inside, right & inside, audit[2])
        if np.any(base & row_only):
            passes(left & row_only, right & row_only, audit[3])
    if not pooled:
        return None
    return sections, bool(np.any(row_only[members]))


class ShadowAttribution:
    """Track the legacy global gate separately, without voting on the path."""
    def __init__(self, val_a):
        self.val_a = val_a
        self.nominated_view = {}
        self.pending = None
        self.confirmed = self.linked = self.global_negative = self.global_only = 0

    @staticmethod
    def proposal_key(model, move, predecessor_states):
        # Value identity survives the checkpoint's array copies. Never hash
        # held-out predictions, which refer to different rows in V and U.
        h = sha256()

        def add(x):
            if isinstance(x, np.ndarray):
                h.update(repr((x.shape, x.dtype.str)).encode())
                h.update(np.ascontiguousarray(x).tobytes())
            elif isinstance(x, (tuple, list)):
                h.update(b'[')
                for item in x:
                    add(item)
                h.update(b']')
            elif hasattr(x, '__dataclass_fields__'):
                h.update(type(x).__name__.encode() + b'{')
                for name in x.__dataclass_fields__:
                    h.update(name.encode() + b':')
                    add(getattr(x, name))
                h.update(b'}')
            else:
                if isinstance(x, np.generic):
                    x = x.item()
                h.update(repr(x).encode() + b';')

        add((move.kind, move.pair, predecessor_states, model))
        return h.digest()

    def observe(self, A, model, move, predecessor_states, status):
        key = self.proposal_key(model, move, predecessor_states)
        if A is self.val_a:
            if key not in self.nominated_view:
                self.nominated_view[key] = status
            elif self.nominated_view[key] != status:
                # Identical fit keys with contradictory shadow outcomes are
                # not attributable; never substitute the last outcome.
                self.nominated_view[key] = None
            self.pending = None
        else:
            self.pending = (self.nominated_view.get(key),)

    def confirm(self, legacy_rejected):
        if self.pending is not None:
            self.confirmed += 1
            status, = self.pending
            self.pending = None
            if status is not None:
                self.linked += 1
                negative, only = status
                self.global_negative += int(negative)
                self.global_only += int(only)
        return legacy_rejected

    def report(self):
        diagnostic('branch_coverage', 25, selected=self.linked, eligible=self.confirmed)
        diagnostic('intervention', 25, selected=self.global_negative, eligible=self.confirmed,
                   changed=self.global_only)


def shadow_screen(o, blocks, old_prediction, new, move, A, C, new_prediction):
    m0, old = old_prediction
    m1, pred = new_prediction
    joint = (A.D > 0) & (C.D > 0)
    if move.kind == 'initial':
        local = joint & ~o.ref[A.rows]
    else:
        local = joint & (m0[:, move.pair].sum(axis=1) >= .5)
    status = None
    decision = None
    if local.any() and joint.any():
        d = pred - old
        lg, gg = float(d[local].mean()), float(d[joint].mean())
        negative = bool(np.isfinite(gg) and gg < 0.)
        if np.isfinite(gg):
            status = (negative, False)
        if np.isfinite(lg + gg) and (lg > 0. or (move.kind == 'merge' and lg == 0.)):
            scope = {}
            for e in dict.fromkeys(new.primary):
                rec = replication(o, blocks, e, A, C, m1)
                if rec is None:
                    break
                scope[e] = rec
            else:
                status = (negative, negative)
                if not negative:
                    decision = lg, gg, scope
    if _selection is not None:
        _selection.shadow_attribution.observe(A, new, move, m0.shape[1], status)
    return decision


@dataclass(frozen=True)
class LocalRegion:
    event: Event
    flank: tuple
    null: object


def host_edges(o):
    return np.unique(np.r_[0, np.flatnonzero(o.cuts), o.B])


def fixed_region(o, old, new, move, mass):
    if move.kind == 'merge':
        left, right = move.pair
        r = [np.ones(o.B)] + [p.r for p in old.A]
        j = [np.zeros(o.B)] + [p.J for p in old.A]
        event = pick_event(old, o.cuts, r, j, left, right)
    else:
        event = new.archive[0] if new.archive else None
        r = [np.ones(o.B)] + [p.r for p in new.A]
    if event is None:
        return None
    a, b = event.a, event.b
    width = b-a
    if width <= 0 or np.any(mass[a:b] <= 0):
        return None
    edges = host_edges(o)
    pos = np.searchsorted(edges, a, side='right')
    lo, hi = int(edges[pos-1]), int(edges[pos])
    if b > hi:
        return None
    starts = np.arange(lo, hi-width+1, dtype=np.intp)
    ends = starts + width

    def window(x):
        s = np.r_[0., np.cumsum(x, dtype=np.float64)]
        return s[ends]-s[starts]

    quiet = window(np.abs(np.log2(r[event.left])-np.log2(r[event.right]))) / width
    gap = np.maximum(a-ends, starts-b)
    possible = np.flatnonzero((gap >= 0) & (quiet <= .12) & (window(mass <= 0) == 0))
    if not len(possible):
        return None
    cost = np.abs(np.log(np.maximum(window(mass), 1e-100) / mass[a:b].sum()))
    key = lambda i: (cost[i], gap[i], quiet[i], starts[i])
    i = min(possible, key=key)
    f, g = int(starts[i]), int(ends[i])
    rest = possible[(ends[possible] <= f) | (starts[possible] >= g)]
    k = min(rest, key=key) if len(rest) else None
    return LocalRegion(event, (f, g), None if k is None else (int(starts[k]), int(ends[k])))


def local_modifiers(templates, B):
    r = np.stack([t.r for t in templates]).astype(np.float64) if len(templates) else np.empty((0, B))
    grid = 1. + (r[:, None, :]-1.) * TGRID[None, :, None]
    return np.concatenate((np.ones((1, B)), grid.reshape((len(r)*len(TGRID), B))))


def a_state_weights(A, rows, ua, log_ua, membership):
    E, Y = A.E[rows], A.Y[rows]
    z = Y @ log_ua.T - A.D[rows, None] * np.log(np.maximum(E @ ua.T, 1e-100))
    k = (len(ua)-1)//len(TGRID)
    if membership is None:
        return z-logsumexp(z, axis=1, keepdims=True)
    w = np.asarray(membership[rows], dtype=np.float64)
    lw = np.full(w.shape, -np.inf)
    np.log(w, out=lw, where=w > 0)
    ans = np.empty_like(z)
    ans[:, 0] = lw[:, 0]
    if k:
        p = z[:, 1:].reshape(len(rows), k, len(TGRID))
        ans[:, 1:] = (lw[:, 1:, None] + p-logsumexp(p, axis=2, keepdims=True)).reshape(len(rows), -1)
    return ans


def interval_scores(A, C, base, interval, flank, fits):
    a, b = interval
    f, g = flank
    y = C.Y[:, a:b].sum(axis=1, dtype=np.float64)
    z = C.Y[:, f:g].sum(axis=1, dtype=np.float64)
    ok = base & (y+z > 0) & (C.E[:, a:b].sum(axis=1, dtype=np.float64) > 0)
    ok &= C.E[:, f:g].sum(axis=1, dtype=np.float64) > 0
    rr = np.flatnonzero(ok)
    result = [np.zeros(len(A.rows), dtype=np.float64) for _ in fits]
    if not len(rr):
        return ok, result
    for out, (ta, tc, m) in zip(result, fits):
        ua = local_modifiers(ta, A.E.shape[1]); uc = local_modifiers(tc, C.E.shape[1])
        lu = np.log(ua)
        for _, rows in slabs(rr, A.E.shape[1]):
            v = C.E[rows, a:b] @ uc[:, a:b].T
            w = C.E[rows, f:g] @ uc[:, f:g].T
            d = np.log(v+w)
            out[rows] = logsumexp(a_state_weights(A, rows, ua, lu, m) + y[rows, None]*(np.log(v)-d) + z[rows, None]*(np.log(w)-d), axis=1)
    return ok, result


def frozen_ward(o, A, C, ref):
    from scipy.cluster.hierarchy import cut_tree, linkage
    from types import SimpleNamespace
    rr = np.flatnonzero((A.D > 0) & ~ref[A.rows])
    if len(rr) < 2 or o.B == 0:
        return ()
    rr = rr[np.linspace(0, len(rr)-1, min(128, len(rr)), dtype=np.intp)]
    cuts = host_edges(o)

    def profile(Y, E, h):
        x = np.zeros_like(E, dtype=np.float64)
        for i in range(len(Y)):
            for a, b in zip(cuts[:-1], cuts[1:]):
                edges = np.flatnonzero(np.diff(np.r_[False, E[i, a:b] > 0, False]))+a
                for l, r in zip(edges[::2], edges[1::2]):
                    idx = np.arange(r-l)
                    lo, hi = np.maximum(0, idx-h), np.minimum(r-l, idx+h+1)
                    y = np.r_[0., np.cumsum(Y[i, l:r], dtype=np.float64)]
                    e = np.r_[0., np.cumsum(E[i, l:r], dtype=np.float64)]
                    x[i, l:r] = np.log((y[hi]-y[lo]+2.)/(e[hi]-e[lo]+2.))
        return np.clip(x, -1.4, 1.4)

    fits = []
    for h, nk in ((6, 2), (2, 4)):
        tree = linkage(profile(A.Y[rr], A.E[rr], h), method='ward')
        lab = cut_tree(tree, n_clusters=min(nk, len(rr))).ravel()
        pools = []
        for data in (A, C):
            r = []
            for k in np.unique(lab):
                y = np.zeros(o.B); e = np.zeros(o.B)
                for _, rows in slabs(rr[lab == k], o.B):
                    y += data.Y[rows].sum(axis=0, dtype=np.float64)
                    e += data.E[rows].sum(axis=0, dtype=np.float64)
                r.append(SimpleNamespace(r=np.exp(profile(y[None, :], e[None, :], h)[0])))
            pools.append(tuple(r))
        fits.append((*pools, None))
    return tuple(fits)


def fit_signature(model):
    h = sha256()
    for bank in (model.A, model.C):
        h.update(str(len(bank)).encode())
        for t in bank:
            h.update(np.ascontiguousarray(t.r).view(np.uint8))
    h.update(repr(model.archive).encode())
    return h.digest()


class LocalSelection:
    def __init__(self, o, train, val, confirm):
        self.mass = train[1].E.sum(axis=0, dtype=np.float64)
        self.val, self.confirm = val[0], confirm[0]
        self.ref = np.zeros(o.S, dtype=bool)
        for name in ('ref', 'reference', 'normal_reference_mask', 'supplied'):
            r = np.asarray(getattr(o, name, None))
            if r.shape == (o.S,) and r.dtype.kind == 'b':
                self.ref = r
                break
        self.ward = frozen_ward(o, *train, self.ref)
        self.regions = {}
        self.tried = self.scored = self.changed = self.v = self.u = 0
        self.u_shadow_disagreement = 0
        self.stats = [[], [], [], []]
        self.rows = self.row_only = 0
        self.replication_audit = tuple(tuple(ReplicationAudit() for _ in range(4)) for _ in range(2))

    def report(self):
        diagnostic('branch_coverage', 12, eligible=self.tried, selected=self.scored)
        diagnostic('intervention', 12, eligible=self.tried, selected=self.v+self.u, changed=self.changed, **summary_interval(self.stats[0]))
        diagnostic('branch_applied', 12, selected=self.u_shadow_disagreement, entries=self.u)
        diagnostic('branch_coverage', 16, eligible=self.rows, selected=self.row_only)
        for mid, values in enumerate(self.stats[1:], 13):
            diagnostic('intervention', mid, eligible=self.scored, selected=len(values), changed=0, **summary_interval(values))
        for view, group in enumerate(self.replication_audit):
            for scope, record in enumerate(group):
                record.report(17 + 4*view + scope)


def summary_interval(values):
    return {} if not values else dict(statistic_min=float(min(values)), statistic_median=float(np.median(values)), statistic_max=float(max(values)))


def screen(o, blocks, old_prediction, new, move, A, C):
    s = _selection
    old = old_prediction.model
    s.tried += 1
    key = (move.kind, tuple(move.pair) if move.pair is not None else (), fit_signature(old), fit_signature(new))
    if A is s.val:
        region = fixed_region(o, old, new, move, s.mass)
        s.regions[key] = region
    else:
        region = s.regions.get(key)
    proposed = c_prediction(o, new, A, C)
    legacy = shadow_screen(o, blocks, old_prediction, new, move, A, C, new_prediction=proposed)
    if region is None:
        s.changed += int(legacy is not None)
        return None
    before, after = old_prediction[0], proposed[0]
    base = (A.D > 0) & (C.D > 0) & ~s.ref[A.rows]
    if move.kind != 'initial':
        base &= before[:, move.pair].sum(axis=1) >= .5
    if A is s.confirm:
        base &= ~np.isin(A.rows, s.val.rows)
    interval = (region.event.a, region.event.b)
    fits = ((old.A, old.C, before), (new.A, new.C, after))
    ok, pred = interval_scores(A, C, base, interval, region.flank, fits+s.ward)
    depth = float(C.D[ok].sum(dtype=np.float64))
    if depth <= 0 or any(not np.all(np.isfinite(x[ok])) for x in pred[:2]):
        s.changed += int(legacy is not None)
        return None
    gain = float((pred[1][ok]-pred[0][ok]).sum()/depth)
    s.scored += 1
    if np.isfinite(gain):
        s.stats[0].append(gain)
    if A is s.confirm:
        s.rows += int(ok.sum())
        s.row_only += int(np.count_nonzero(blocks.row_only[C.rows[ok]]))
    for i, x in enumerate(pred[2:], 2):
        value = float((x[ok]-pred[1][ok]).sum()/depth)
        if np.isfinite(value):
            s.stats[i].append(value)
    if region.null is not None:
        nok, (p0, p1) = interval_scores(A, C, base, region.null, region.flank, fits)
        nd = float(C.D[nok].sum(dtype=np.float64))
        if nd > 0:
            value = float((p1[nok]-p0[nok]).sum()/nd)
            if np.isfinite(value):
                s.stats[1].append(value)
    result = None
    if np.isfinite(gain) and gain > 0.:
        scope = {}
        audit = s.replication_audit[int(A is s.confirm)]
        for e in dict.fromkeys(new.primary):
            rec = replication(o, blocks, e, A, C, after, eligible=ok, audit=audit)
            if rec is None:
                break
            scope[e] = rec
        else:
            result = gain, scope
    selected = result is not None
    s.changed += int(selected != (legacy is not None))
    if A is s.val:
        s.v += int(selected)
    if A is s.confirm:
        s.u += int(selected)
        s.u_shadow_disagreement += int(selected and s.shadow_attribution.confirm(legacy is None))
    return result


def checkpoint(o, m):
    def frozen(v):
        if not len(v):
            return v
        z = o.mapped(v.shape, v.dtype)
        z[:] = v
        return z
    def tpl(p):
        return Template(frozen(p.r), frozen(p.J), p.segments)
    return Model(tuple(map(tpl, m.A)), tuple(map(tpl, m.C)), m.archive, m.primary)


def search(o, blocks, train, val, confirm, X):
    A, C = train
    null = Model(())
    current = null
    path = []
    tally = SearchCounts()
    for _ in range(5):
        g, _ = molecular(A, current.A, o.ref)
        best = None
        old_v = c_prediction(o, current, *val)
        proposals = starts(o, A, X, current, g) if len(current.A) < 6 else []
        def options():
            for proposal in proposals:
                j = proposal[0][3]
                yield Move('split' if j else 'initial', (j,) if j else ()), split_seed(g, proposal)
            pair = closest(current)
            if pair is not None:
                yield Move('merge', pair), merge_seed(g, *pair)
        for move, seed in options():
            result = alternating(o, A, C, seed, tally)
            if result is None:
                continue
            model, post = result
            if attach_events(o, current, model, A, post, move.kind, move.pair):
                passed = screen(o, blocks, old_v, model, move, *val)
                if passed is not None:
                    gain, scope = passed
                    key = (gain, -len(model.A))
                    if best is None or key > best[0]:
                        best = key, checkpoint(o, model), move, scope
            del result, model, post
        if best is None:
            break
        _, current, move, scope = best
        path.append((current, move, scope))
    current = null
    n_confirm = cross = blocked = fallback = 0
    for model, move, vscope in path:
        old_u = c_prediction(o, current, *confirm)
        passed = screen(o, blocks, old_u, model, move, *confirm)
        if passed is None:
            break
        _, uscope = passed
        for e, (us, ur) in uscope.items():
            vs, vr = vscope[e]
            if vs and us and len(vs | us) >= 2:
                cross += 1
            elif ur or vr:
                fallback += 1
            else:
                blocked += 1
        current = model
        n_confirm += 1
    diagnostic('branch_coverage', 0, selected=tally.seeded, eligible=tally.starts)
    diagnostic('branch_applied', 0, selected=tally.viable, entries=tally.starts)
    diagnostic('intervention', 0, selected=tally.accepted, eligible=tally.updates, changed=tally.changed)
    diagnostic('branch_coverage', 1, selected=len(path), eligible=tally.starts)
    diagnostic('intervention', 1, selected=n_confirm, eligible=len(path), changed=n_confirm)
    total = cross + blocked + fallback
    diagnostic('branch_coverage', 9, selected=cross, eligible=total)
    diagnostic('branch_coverage', 10, selected=blocked, eligible=total)
    diagnostic('branch_coverage', 11, selected=fallback, eligible=total)
    return current


@dataclass
class Core:
    rows: np.ndarray
    rate_a: np.ndarray
    support_a: np.ndarray
    burden: float


@dataclass
class Calibration:
    mask: np.ndarray
    rate: np.ndarray
    provenance: np.ndarray
    core: object
    competitors: tuple
    cores: tuple
    gauge_a: np.ndarray
    gauge_support: np.ndarray


def supplied_screen(o, qA):
    rows = o.order[o.ref[o.order] & (o.F.D[o.order] > 0)]
    keep = np.ones(len(rows), dtype=bool)
    defined = 0
    if len(rows) >= 3 and o.B and o.A.size:
        arr = o.mapped((len(rows), o.B), np.float32)
        for sl, rr in slabs(rows, o.B):
            arr[sl] = o.A.aggregate(rr, qA, True)[2]
        per_bin = np.full(o.B, np.nan)
        width = max(1, min(32, CELLS // len(rows)))
        for a in range(0, o.B, width):
            sl = slice(a, min(o.B, a+width))
            vals = arr[:, sl]
            med = median_missing(vals, axis=0)
            med[np.isfinite(vals).sum(axis=0) < 2] = np.nan
            per_bin[sl] = med
        dist = np.full(len(rows), np.nan)
        for sl, _ in slabs(rows, o.B):
            dist[sl] = median_missing(np.abs(arr[sl] - per_bin), axis=1)
        del vals, arr
        ok = np.isfinite(dist)
        defined = int(ok.sum())
        if defined >= 3:
            med = np.median(dist[ok])
            mad = np.median(np.abs(dist[ok] - med))
            keep = ~(dist > med + 3. * max(.10, 1.4826 * mad))
    diagnostic('intervention', 4, selected=int((~keep).sum()), eligible=len(rows), changed=int((~keep).sum()))
    diagnostic('branch_coverage', 4, selected=defined, eligible=len(rows))
    return rows[keep]


def weighted_burden(o, f, rate, gauge, supported):
    if np.count_nonzero(supported) < 2:
        return np.inf
    z = np.log2(np.divide(rate, gauge, out=np.ones_like(rate), where=gauge > 0))
    altered = 0
    for sign in (-1, 1):
        for a, b in run_intervals(supported & (sign*z >= .2), o.cuts):
            if b-a >= 2:
                altered += int(f.bin_sizes[a:b].sum())
    return altered / float(f.bin_sizes[supported].sum())


def calibrate(o, blocks, model, A, C, qA, qC, qF):
    selected = None
    cores = ()
    rivals = ()
    gauge_a = o.A.bin_rate(qA)
    gauge_support = (A.E > 0).sum(axis=0) >= 2
    if o.ref.any():
        rows = supplied_screen(o, qA)
    else:
        refs = []
        g, _ = molecular(A, model.A, o.ref)
        m = components(g)
        joint = (A.D > 0) & (C.D > 0)
        for k in range(m.shape[1]):
            ix = np.flatnonzero(joint & (m[:, k] >= .65))
            rr = A.rows[ix]
            qa, _ = o.A.rate(rr, qA)
            qc, _ = o.C.rate(rr, qC)
            ra, rc = o.A.bin_rate(qa), o.C.bin_rate(qc)
            sa = np.zeros(o.B, dtype=np.int32)
            sc = np.zeros(o.B, dtype=np.int32)
            for _, kk in slabs(ix, o.B):
                sa += (A.E[kk] > 0).sum(axis=0, dtype=np.int32)
                sc += (C.E[kk] > 0).sum(axis=0, dtype=np.int32)
            burden = np.inf
            if len(rr) >= 4 and len(np.unique(blocks.block[rr])) >= 2:
                burden = max(weighted_burden(o, o.A, ra, gauge_a, sa >= 2), weighted_burden(o, o.C, rc, o.C.bin_rate(qC), sc >= 2))
            refs.append(Core(rr, ra, sa >= 2, float(burden)))
        cores = tuple(refs)
        eligible = sorted((c.burden, j) for j, c in enumerate(cores) if np.isfinite(c.burden))
        rivals = tuple(j for b, j in eligible if b <= .20)
        if eligible:
            b, j = eligible[0]
            if b <= .10 and ((len(eligible) > 1 and eligible[1][0] - b >= .10) or (len(eligible) == 1 and bool(model.primary))):
                selected = j
        rows = cores[selected].rows if selected is not None else np.zeros(0, dtype=np.intp)
        diagnostic('branch_coverage', 5, selected=len(rivals), eligible=len(eligible))
        diagnostic('intervention', 5, selected=int(selected is not None), eligible=len(eligible), changed=int(selected is not None))
    mask = np.zeros(o.S, dtype=bool)
    mask[rows] = True
    rate, used = o.F.rate(rows, qF) if len(rows) else (qF, np.zeros(o.G, dtype=bool))
    return Calibration(mask, rate, used, selected, rivals, cores, gauge_a, gauge_support)


def orient(c, model, k):
    if not c.cores:
        return True
    if c.core == k:
        return False
    alternatives = tuple(j for j in c.competitors if j != k)
    if not alternatives:
        return True
    group = c.cores[k]
    event = model.primary[k-1]
    sl = slice(event.a, event.b)

    def contrast(rate, support):
        shared = support[sl] & group.support_a[sl]
        if not shared.any():
            return None
        a, b = group.rate_a[sl][shared].sum(), rate[sl][shared].sum()
        return float(np.log2(a / b)) if min(a, b) > 0 else None

    if c.core is None:
        target = contrast(c.gauge_a, c.gauge_support)
    else:
        target = contrast(c.cores[c.core].rate_a, c.cores[c.core].support_a)
    if target is None or target == 0.:
        return False
    for j in alternatives:
        alt = contrast(c.cores[j].rate_a, c.cores[j].support_a)
        if alt is None or np.sign(target) * alt < .10:
            return False
    return True


def assign(o, blocks, model, qA, features, patch_ok, image_counts):
    u = modifiers(model.A, o.B)
    eligible = (o.A.D > 0) & o.valid
    bank = blocks.bank(eligible)
    count = min(o.B, 64)
    bins = np.arange(count) * o.B // max(1, count)
    sk = np.empty((len(bank), count), dtype=np.float32)
    post = np.empty((len(bank), len(model.A)+1))
    for sl, rr in slabs(bank, o.B):
        Y, E, X = o.A.aggregate(rr, qA, True)
        data = Panel(rr, o.A.D[rr], Y, E)
        g, _ = posterior(logits(data, u), o.ref[rr] | (data.D <= 0))
        post[sl] = components(g)
        sk[sl] = X[:, bins]
    graph = Graph(o, blocks, eligible, bank, sk, features, patch_ok, image_counts)
    gamma = o.mapped((o.S, len(u)), np.float64)
    selected = changed = 0
    for _, rr in slabs(o.order, o.B):
        Y, E, X = o.A.aggregate(rr, qA, bool(len(bank) and eligible[rr].any()))
        data = Panel(rr, o.A.D[rr], Y, E)
        force = o.ref[rr] | (data.D <= 0)
        x = logits(data, u)
        pre, _ = posterior(x.copy(), force)
        for j, i in enumerate(rr):
            if X is None or not eligible[i] or force[j]:
                continue
            js, w = graph.neighbors(i, X[j, bins])
            if len(js):
                selected += 1
                avg = .5 * (w @ post[js]) / w.sum()
                x[j, 0] += avg[0]
                x[j, 1:] += np.repeat(avg[1:], 3)
        g, _ = posterior(x, force)
        changed += np.count_nonzero(np.max(np.abs(components(g) - components(pre)), axis=1) > 1e-12)
        gamma[rr] = g
    diagnostic('intervention', 2, selected=selected, eligible=int(np.count_nonzero((o.A.D > 0) & ~o.ref)), changed=int(changed))
    return gamma


def refit_full(o, model, gamma, cal):
    K, B = len(model.A), o.B
    P = np.zeros((K, B)); N = np.zeros_like(P); J = np.zeros_like(P)
    E_R = np.zeros(B)
    hard = np.full(o.S, -1, dtype=np.int32)
    exclusions = o.ref | cal.mask
    for _, rr in slabs(o.order, B):
        Y, E, _ = o.F.aggregate(rr, cal.rate)
        E_R += E[cal.mask[rr]].sum(axis=0)
        g = gamma[rr]
        m = components(g)
        k = np.argmax(m, axis=1)
        p = m[np.arange(len(rr)), k]
        good = (k > 0) & (p >= .65) & (np.sum(m == p[:, None], axis=1) == 1) & ~exclusions[rr] & (o.A.D[rr] > 0)
        hard[rr[good]] = k[good]
        g[exclusions[rr], 1:] = 0.
        if K:
            pp, nn, jj = pool(Panel(rr, o.F.D[rr], Y, E), g)
            P += pp; N += nn; J += jj
    full = fit_from_pool((P, N, J), cuts_for(model.A, o.cuts))
    labels = np.full(o.S, -1, dtype=np.int32)
    emitted = []
    rejected = 0
    for k, t in enumerate(full, 1):
        rows = o.order[hard[o.order] == k]
        event = any(b-a >= 2 and abs(np.log2(t.r[a])) >= .15 for a, b in t.segments)
        if len(rows) >= 2 and event and model.primary[k-1] and orient(cal, model, k):
            emitted.append((int(o.rank[rows[0]]), k, t))
        else:
            rejected += len(rows)
    emitted.sort(key=lambda x: x[0])
    for cid, (_, k, _) in enumerate(emitted):
        labels[hard == k] = cid
    eligible = int(np.count_nonzero(hard > 0))
    diagnostic('branch_coverage', 6, selected=int(np.count_nonzero(labels >= 0)), eligible=eligible)
    diagnostic('intervention', 6, selected=rejected, eligible=eligible, changed=rejected)
    return labels, emitted, E_R


def render(o, gamma, emitted, labels, cal):
    # The slabs of o.order cover every spot, including depth-zero rows.
    cna = np.empty((o.S, o.B), dtype=np.float32)
    callable_ = np.empty((o.S, o.B), dtype=np.bool_)
    bounds = np.asarray([o.cuts] + [cuts_for((t,), o.cuts) for _, _, t in emitted])
    supported = [t.J >= 1 for _, _, t in emitted]
    eligible = selected = changed = 0
    for _, rr in slabs(o.order, o.B):
        Y, E, _ = o.F.aggregate(rr, cal.rate)
        ok = E > 0
        z = np.log2((Y + 2.) / (E + 2.))
        z = smooth(z, E, o.cuts, True, bounds[labels[rr]+1] if emitted else None)
        value = z.copy()
        used = np.zeros_like(ok)
        g = gamma[rr]
        exclude = o.ref[rr] | cal.mask[rr] | (o.A.D[rr] <= 0)
        g[exclude, 1:] = 0.
        for j, (_, k, t) in enumerate(emitted):
            for l, dilution in enumerate(TGRID):
                u = 1. + dilution * (t.r - 1.)
                D = o.F.D[rr]
                Z = np.divide(E @ u, D, out=np.ones(len(rr)), where=D > 0)
                w = .4 * g[:, 1+3*(k-1)+l]
                for sl in spans(o.B):
                    active = (w[:, None] > 0) & supported[j][sl] & ok[:, sl]
                    use = w[:, None] * (np.log2(u[sl])[None, :] - np.log2(Z)[:, None] - z[:, sl])
                    value[:, sl] += np.where(active, use, 0.)
                    used[:, sl] |= active
        result = value.astype(np.float32)
        eligible += int(ok.sum())
        selected += int(used.sum())
        changed += int(np.count_nonzero(used & (result != z.astype(np.float32))))
        callable_[rr], cna[rr] = ok, result
    diagnostic('intervention', 8, selected=selected, eligible=eligible, changed=changed)
    return cna, callable_


def history(o, cal, emitted, E_R):
    out = np.full(len(emitted), np.nan, dtype=np.float32)
    changed = finite = 0
    if cal.mask.sum() >= 2:
        v = np.arange(9)
        log_root = -np.abs(v-2.)
        log_root -= logsumexp(log_root)
        a = np.arange(-2., 2.01, .125)
        f = np.array([.5, .75, 1.])
        means = a[None, :, None] + np.log2(1. - f[:, None, None] + f[:, None, None] * np.maximum(.125, v/2.))
        priors = []
        for h in (0, 1):
            t = -np.abs(v[None, :] - (1+h)*v[:, None]).astype(np.float64)
            t -= logsumexp(t, axis=1, keepdims=True)
            joint = t + log_root[:, None]
            parent = np.argmax(joint, axis=0)
            order = np.lexsort((v, parent))
            priors.append((logsumexp(joint, axis=0), joint[parent, v], order))
        for k, (_, _, template) in enumerate(emitted):
            entries = []
            for x, y in template.segments:
                j = template.J[x:y].sum()
                e = E_R[x:y].sum()
                if y-x >= 2 and j >= 8 and e > 0:
                    entries.append((-j, x, e))
            per = {}
            take = []
            for j, x, e in sorted(entries):
                chrom = o.chrom[x]
                if per.get(chrom, 0) == 4:
                    continue
                take.append((j, x, e))
                per[chrom] = per.get(chrom, 0) + 1
                if len(take) == 96:
                    break
            if len(take) < 3 or len(per) < 2:
                continue
            # Reorder identical selected intervals into host order for MAP ties.
            take.sort(key=lambda z: z[1])
            j, x, e = np.asarray(take).T
            z = np.log2(template.r[x.astype(np.intp)])
            sd = np.maximum(.12, np.sqrt(1./(1.-j) + 1./(1.+e)) / np.log(2.))
            resid = z[None, None, :, None] - means[:, :, None, :]
            ll = -.5 * ((resid / sd[None, None, :, None])**2 + np.log(2.*np.pi)) - np.log(sd)[None, None, :, None]
            marginal, best, rms = [], [], []
            for p, mp, order in priors:
                m = logsumexp(ll + p, axis=-1).sum(axis=-1)
                marginal.append(float(logsumexp(m) - np.log(m.size)))
                ways = (ll + mp)[..., order]
                c2best = np.argmax(ways, axis=-1)
                joint = np.max(ways, axis=-1).sum(axis=-1)
                i, l = np.unravel_index(np.argmax(joint), joint.shape)
                best.append(float(joint[i, l] - np.log(joint.size) - np.log(2.)))
                r = resid[i, l, np.arange(len(take)), order[c2best[i, l]]]
                rms.append(float(np.sqrt(np.mean(r*r))))
            p = float(np.exp(marginal[1] - logsumexp(marginal)))
            finite += 1
            if abs(best[0]-best[1]) <= np.log(3.) and abs(rms[0]-rms[1]) <= .05:
                changed += int(np.float32(p) != np.float32(.5))
                p = .5
            out[k] = p
    diagnostic('intervention', 7, selected=finite, eligible=len(emitted), changed=changed)
    return out


def run(input_path, output_path):
    o = Observations(input_path)
    blocks = Blocks(o)
    T, V, U = blocks.panels(o)
    qA, _ = o.A.rate(T, o.A.uniform())
    qC, _ = o.C.rate(T, o.C.uniform())
    qF, _ = o.F.rate(T, o.F.uniform())
    train = panel(o.A, T, qA, True), panel(o.C, T, qC)
    val = panel(o.A, V, qA), panel(o.C, V, qC)
    confirm = panel(o.A, U, qA), panel(o.C, U, qC)
    feat, patch_ok = patches(o)
    image_counts = [0, 0, 0]
    X = train_graph(o, blocks, train[0], feat, patch_ok, image_counts)
    global _selection
    _selection = LocalSelection(o, train, val, confirm)
    _selection.shadow_attribution = ShadowAttribution(val[0])
    try:
        model = search(o, blocks, train, val, confirm, X)
        _selection.report()
        _selection.shadow_attribution.report()
    finally:
        _selection = None
    del X, val, confirm, T, V, U
    cal = calibrate(o, blocks, model, *train, qA, qC, qF)
    del train, qC, qF
    g = assign(o, blocks, model, qA, feat, patch_ok, image_counts)
    diagnostic('branch_coverage', 3, selected=int(patch_ok.sum()), eligible=o.S)
    diagnostic('intervention', 3, eligible=image_counts[0], selected=image_counts[1], changed=image_counts[2])
    del feat, patch_ok, image_counts, blocks, qA
    del o.image, o.pix, o.imask, o.C
    labels, emitted, e = refit_full(o, model, g, cal)
    del model
    io_status('render_entered')
    cna, callable_ = render(o, g, emitted, labels, cal)
    # History uses bin chromosomes, the final templates and reference exposure,
    # not raw counts, fold state or memberships.
    del g, o.y, o.m, o.A, o.F
    w = history(o, cal, emitted, e)
    ids = np.arange(len(emitted), dtype=np.int32)
    normal = cal.mask
    del o, cal, emitted, e
    io_status('prediction_ready', prediction_bytes=sum(
        a.nbytes for a in (cna, callable_, labels, normal, ids, w)))
    with open(output_path, 'wb') as out:
        np.savez_compressed(out, relative_cna=cna, callable_mask=callable_, clone_labels=labels, normal_reference_mask=normal, wgd_clone_ids=ids, wgd_score=w)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('--input', required=True)
    cli.add_argument('--output', required=True)
    args = cli.parse_args()
    run(args.input, args.output)


if __name__ == '__main__':
    main()
