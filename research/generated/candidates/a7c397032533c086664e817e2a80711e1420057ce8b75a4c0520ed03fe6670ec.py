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


def c_prediction(o, model, A, C):
    g, _ = molecular(A, model.A, o.ref)
    if not model.A:
        return components(g), np.zeros(len(A.rows))
    ll = evidence(C, modifiers(model.C, o.B), False)
    # One joint (clone, dilution) state explains the entire held-out C row.
    gp = np.full_like(g, -np.inf)
    np.log(g, out=gp, where=g > 0)
    ratio = logsumexp(gp + ll, axis=1)
    return components(g), np.divide(ratio, C.D, out=np.zeros_like(ratio), where=C.D > 0)


def replication(o, blocks, event, A, C, membership):
    a, b = event.a, event.b
    ey = C.E[:, a:b].sum(axis=1)
    yy = C.Y[:, a:b].sum(axis=1)
    base = (A.D > 0) & (C.D > 0) & (ey > 0) & ~o.ref[C.rows]
    left = base & (membership[:, event.left] >= .65)
    right = base & (membership[:, event.right] >= .65) if event.right else np.zeros(len(base), dtype=bool)

    def passes(l, r):
        if l.sum() < 2 or (event.right and r.sum() < 2):
            return False
        v = np.log2((yy[l].sum() + 2.) / (ey[l].sum() + 2.))
        if event.right:
            v -= np.log2((yy[r].sum() + 2.) / (ey[r].sum() + 2.))
        return event.sign * v >= .08

    if not passes(left, right):
        return None
    sec = blocks.section_code[C.rows]
    sections = frozenset(int(s) for s in np.unique(sec[left | right]) if passes(left & (sec == s), right & (sec == s)))
    return sections, bool(np.any(blocks.row_only[C.rows[left | right]]))


def screen(o, blocks, old_prediction, new, move, A, C):
    m0, old = old_prediction
    m1, pred = c_prediction(o, new, A, C)
    joint = (A.D > 0) & (C.D > 0)
    if move.kind == 'initial':
        local = joint & ~o.ref[A.rows]
    else:
        local = joint & (m0[:, move.pair].sum(axis=1) >= .5)
    if not local.any() or not joint.any():
        return None
    d = pred - old
    lg, gg = float(d[local].mean()), float(d[joint].mean())
    if not np.isfinite(lg + gg) or gg < 0. or lg < 0. or (move.kind != 'merge' and lg <= 0.):
        return None
    scope = {}
    for e in dict.fromkeys(new.primary):
        rec = replication(o, blocks, e, A, C, m1)
        if rec is None:
            return None
        scope[e] = rec
    return lg, gg, scope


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
                    lg, gg, scope = passed
                    key = (lg, gg, -len(model.A))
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
        for e, (us, ur) in passed[2].items():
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


# The fallback uses only count/exposure panel state, not image features.
@dataclass
class LocalEvent:
    lo: int
    hi: int
    parent: int
    child: int
    sign: int
    controls: tuple
    members: tuple = ()


@dataclass
class LocalFit:
    events: tuple
    cells: tuple
    rate: np.ndarray
    prior: np.ndarray
    gamma: np.ndarray


@dataclass
class LocalCounts:
    u_scored: int = 0
    attempted: int = 0
    viable: int = 0
    empty: int = 0
    cycles: int = 0
    scored: int = 0
    replicated: int = 0
    nominated: int = 0
    adopted: int = 0
    ward_delta: tuple = ()


def local_cells(cuts, good, events):
    active, other = [], []
    boundaries = sorted({x for event in events for x in (event.lo, event.hi)})
    for a, b in run_intervals(good, cuts):
        edge = [a] + [x for x in boundaries if a < x < b] + [b]
        for x, z in zip(edge[:-1], edge[1:]):
            if any(event.lo <= x < event.hi for event in events):
                active.append(((x, z),))
            else:
                other.append((x, z))
    return ((tuple(other),) if other else ()) + tuple(active)


def local_summary(Y, E, cells):
    y = np.zeros((len(Y), len(cells)))
    e = np.zeros_like(y)
    for j, pieces in enumerate(cells):
        for a, b in pieces:
            y[:, j] += Y[:, a:b].sum(axis=1)
            e[:, j] += E[:, a:b].sum(axis=1)
    return y, e


def local_panel(data, cells):
    y = np.empty((len(data.rows), len(cells)))
    e = np.empty_like(y)
    for sl, _ in slabs(data.rows, data.E.shape[1]):
        y[sl], e[sl] = local_summary(data.Y[sl], data.E[sl], cells)
    return y, e


def local_grid(m):
    return np.column_stack((m[:, 0], np.repeat(m[:, 1:]/3., 3, axis=1)))


def local_rates(y, e, g, event, cells):
    # Count moment equation: expected observed count = normal + diluted clone.
    w = components(g)
    p = w[:, 1:].T @ y
    j = (g[:, 1:].reshape(len(g), w.shape[1]-1, 3) @ TGRID).T @ e
    n = w[:, 1:].T @ e - j
    outside = np.array([not all(event.lo <= a and b <= event.hi for a, b in pieces) for pieces in cells])
    if event.parent:
        k, l = event.parent-1, event.child-1
        for arr in (p, n, j):
            arr[k, outside] = arr[l, outside] = arr[k, outside] + arr[l, outside]
    r = np.vstack((np.ones(len(cells)), np.clip((p-n+8.)/(j+8.), .25, 4.)))
    if not event.parent:
        r[event.child, outside] = 1.
    return r


def local_ll(y, e, rate):
    u = modifiers(tuple(Template(r, None, ()) for r in rate[1:]), rate.shape[1])
    depth = e.sum(axis=1)
    z = np.divide(e @ u.T, depth[:, None], out=np.ones((len(y), len(u))), where=depth[:, None] > 0)
    return y @ np.log(u).T - y.sum(axis=1)[:, None]*np.log(z)


def local_posterior(y, e, rate, prior, allowed):
    ll = local_ll(y, e, rate) / (3. + y.sum(axis=1)/250.)[:, None] + np.log(prior)[None, :]
    norm = logsumexp(ll, axis=1)
    g = np.exp(ll - norm[:, None])
    good = allowed & (np.count_nonzero(e > 0, axis=1) >= 2)
    g[~good] = 0.
    g[~good, 0] = 1.
    return g, float(norm[good].sum()), good


def local_sketch(o, good):
    cells = []
    for factor in (3, 1):
        width = factor * max(1, int(np.ceil(good.sum()/48)))
        pieces = [((a, min(a+width, z)),) for x, z in run_intervals(good, o.cuts) for a in range(x, z, width)]
        cells.extend(pieces[i] for i in np.linspace(0, len(pieces)-1, min(48, len(pieces)), dtype=int))
    return tuple(cells)


def local_sketch_values(data, cells):
    y, e = local_panel(data, cells)
    return np.clip(np.log((y+3.)/(e+3.)), -2., 2.)


def local_ward(x, eligible, n):
    from scipy.cluster.hierarchy import cut_tree, linkage
    ii = np.flatnonzero(eligible)
    if len(ii) < 2*n or x.shape[1] < 2:
        return None
    ii = ii[np.linspace(0, len(ii)-1, min(384, len(ii)), dtype=int)]
    label = cut_tree(linkage(x[ii], method='ward'), n_clusters=[n]).ravel()
    if any(np.count_nonzero(label == k) < 2 for k in range(n)):
        return None
    return np.stack([x[ii[label == k]].mean(axis=0) for k in range(n)])


def local_ward_assign(x, centers):
    d = (centers*centers).sum(axis=1)[None, :] - 2.*x @ centers.T
    return np.eye(len(centers))[np.argmin(d, axis=1)]


def local_pick(good, cuts, p, e, parent, child, used):
    pp, ee = (np.c_[np.zeros(2), np.cumsum(v, axis=1)] for v in (p, e))
    best = None
    for x, z in run_intervals(good, cuts):
        for w in (2, 3, 4, 6, 8, 12, 16, 24, 32, 64):
            if z-x < 2*w:
                break
            a = np.arange(x, z-w+1)
            b = a+w
            py, ex = pp[:, b]-pp[:, a], ee[:, b]-ee[:, a]
            cy = np.maximum(0., pp[:, -1, None]-py)
            cx = np.maximum(0., ee[:, -1, None]-ex)
            zz = np.log((py+4.)/(ex+4.)) - np.log((cy+4.)/(cx+4.))
            d = zz[1]-zz[0]
            score = np.abs(d)/np.sqrt((1./(ex+4.) + 1./(cx+4.)).sum(axis=0))
            score[(ex.min(axis=0) < 6.) | (cx.min(axis=0) < 6.) | ((a-x < w) & (z-b < w))] = -1.
            for lo, hi, sign in used:
                if hi-lo == w and x <= lo <= z-w and np.sign(d[lo-x]) == sign:
                    score[lo-x] = -1.
            j = int(np.argmax(score))
            if score[j] > 0. and (best is None or score[j] > best[0]):
                best = (float(score[j]), int(a[j]), int(b[j]), int(np.sign(d[j])), x, z)
    if best is None:
        return None
    _, a, b, sign, x, z = best
    w = b-a
    left = np.arange(x, z-w+1)
    left = left[(left+w <= a) | (left >= b)]
    total = ee.sum(axis=0)
    error = np.abs(np.log((total[left+w]-total[left]+1.)/(total[b]-total[a]+1.)))
    top = left[np.argsort(error, kind='stable')[:12]]
    shuffled = np.random.default_rng(1741).permutation(top)[:5]
    return LocalEvent(a, b, parent, child, sign, tuple((int(i), int(i+w)) for i in shuffled))


def local_fit(A, o, good, previous, event, seed, allowed, counts):
    events = previous.events + (event,)
    cells = local_cells(o.cuts, good, events)
    y, e = local_panel(A, cells)
    # The first rate update must use the same A-cell eligibility as assignment.
    assignment = allowed & (np.count_nonzero(e > 0, axis=1) >= 2)
    g = local_grid(seed)
    g[~assignment] = 0.
    g[~assignment, 0] = 1.
    best = None
    last = []
    for _ in range(8):
        r = local_rates(y, e, g, event, cells)
        m = components(g)[assignment].sum(axis=0) + 2.
        prior = local_grid((m/m.sum())[None])[0]
        new, obj, usable = local_posterior(y, e, r, prior, assignment)
        m = components(new)[usable]
        h = np.argmax(m, axis=1)
        first = 0 if event.parent == 0 else 1
        if np.any(m.sum(axis=0)[first:] < 2.) or any(np.count_nonzero(h == k) < 2 for k in range(first, len(r))):
            counts.empty += 1
            break
        if best is None or obj > best[0]:
            best = obj, LocalFit(events, cells, r, prior, new)
        if np.max(np.abs(new-g)) < .002:
            break
        signature = h.tobytes()
        if len(last) == 2 and signature == last[0] and signature != last[1]:
            counts.cycles += 1
            break
        last = (last + [signature])[-2:]
        g = new
    if best is None:
        return None
    fit = best[1]
    # Sum posterior mass only where the local A likelihood can distinguish cells.
    m = components(fit.gamma)[assignment].sum(axis=0)
    event.members = (float(m[event.parent]), float(m[event.child]))
    counts.viable += 1
    return fit


def local_replicates(o, blocks, C, good, event, g, eligible):
    m = components(g)[:, [event.parent, event.child]]
    pairs = ((event.lo, event.hi),) + event.controls
    domain = tuple(run_intervals(good, o.cuts))
    ty, te = local_panel(C, (domain,))
    wy, we = local_panel(C, tuple(((a, b),) for a, b in pairs))

    def check(use):
        w = m[use]
        if len(w) == 0 or w.sum(axis=0).min() < .85:
            return None
        py, ex = w.T @ wy[use], w.T @ we[use]
        cy = np.maximum(0., w.T @ ty[use] - py)
        cx = np.maximum(0., w.T @ te[use] - ex)
        if ex[:, 0].min() < 1. or cx[:, 0].min() < 1.:
            return None
        z = np.log((py+2.)/(ex+2.)) - np.log((cy+2.)/(cx+2.))
        se = np.sqrt((1./(ex+2.) + 1./(cx+2.)).sum(axis=0))
        supported = (ex.min(axis=0) >= 1.) & (cx.min(axis=0) >= 1.)
        return ((z[1]-z[0])/se)[supported]

    pooled = check(eligible)
    if pooled is None or len(pooled) < 2 or event.sign*pooled[0] <= max(.35, float(np.median(np.abs(pooled[1:])))):
        return False
    codes = blocks.section_code[C.rows]
    within = [check(eligible & (codes == s)) for s in np.unique(codes[eligible])]
    return all(v is None for v in within) or any(v is not None and event.sign*v[0] > 0. for v in within)


@dataclass
class LocalMove:
    simpler: LocalFit
    split: LocalFit
    c_simple: np.ndarray
    c_split: np.ndarray
    ward: object
    c_ward: object
    score: float = 0.


def local_predict(y, e, rate, g):
    lg = np.full_like(g, -np.inf)
    np.log(g, out=lg, where=g > 0)
    return logsumexp(local_ll(y, e, rate) + lg, axis=1)


def local_validate(o, blocks, move, panels, good, sketch):
    A, C = panels
    ay, ae = local_panel(A, move.split.cells)
    cy, ce = local_panel(C, move.split.cells)
    permitted = ~o.ref[A.rows] & (A.D > 0)
    g1, _, mask = local_posterior(ay, ae, move.split.rate, move.split.prior, permitted)
    eligible = mask & (C.D > 0) & (cy.sum(axis=1) > 0) & (np.count_nonzero(ce > 0, axis=1) >= 2)
    y, e = cy[eligible], ce[eligible]
    n = float(y.sum())
    if n <= 0.:
        return None, None, False
    if move.simpler.events:
        sy, se = local_panel(A, move.simpler.cells)
        g0, _, _ = local_posterior(sy, se, move.simpler.rate, move.simpler.prior, permitted)
    else:
        g0 = np.ones((len(A.rows), 1))
    base = local_predict(y, e, move.c_simple, g0[eligible])
    score = float((local_predict(y, e, move.c_split, g1[eligible])-base).sum()/n)
    comparison = None
    if move.ward is not None:
        wg = local_ward_assign(local_sketch_values(A, sketch)[eligible], move.ward)
        pure = np.zeros((len(wg), 1+3*wg.shape[1]))
        pure[:, 3::3] = wg
        comparison = float((local_predict(y, e, move.c_ward, pure)-base).sum()/n)
    replicate = local_replicates(o, blocks, C, good, move.split.events[-1], g1, eligible)
    return score, comparison, replicate


def local_base_c(C, simpler, cells, B):
    if not simpler.events:
        return np.ones((1, len(cells)))
    y, e = local_panel(C, simpler.cells)
    r = local_rates(y, e, simpler.gamma, simpler.events[-1], simpler.cells)
    mapping = np.zeros(B, dtype=np.intp)
    for j, pieces in enumerate(simpler.cells):
        for a, b in pieces:
            mapping[a:b] = j
    return r[:, [mapping[pieces[0][0]] for pieces in cells]]


def local_search(o, blocks, train, val, confirm, counts):
    A, C = train
    allowed = ~o.ref[A.rows] & (A.D > 0)
    if np.count_nonzero(allowed) < 6:
        return None
    ea = np.zeros(o.B, dtype=np.int32)
    ec = np.zeros_like(ea)
    for sl, _ in slabs(A.rows, o.B):
        ea += np.count_nonzero((A.E[sl] > 0) & allowed[sl, None], axis=0)
        ec += np.count_nonzero((C.E[sl] > 0) & allowed[sl, None], axis=0)
    good = (ea >= 2) & (ec >= 2)
    if not any(b-a >= 4 for a, b in run_intervals(good, o.cuts)):
        return None
    sketch = local_sketch(o, good)
    x = local_sketch_values(A, sketch)
    dx = x - x[allowed].mean(axis=0)
    _, eig = np.linalg.eigh(dx[allowed].T @ dx[allowed])
    axes = dx @ eig[:, -2:]
    selected = []
    simpler = LocalFit((), (), np.ones((1, 0)), np.ones(1), np.ones((len(A.rows), 1)))
    for child in range(1, 5):
        ward = local_ward(x, allowed, child+1)
        wg = local_ward_assign(x, ward) if ward is not None else None
        m = components(simpler.gamma)
        best = None
        for parent in range(child):
            used = []
            active = allowed & (m[:, parent] >= .35)
            if np.count_nonzero(active) < 6:
                continue
            high = axes[:, -1] > np.median(axes[active, -1])
            second = axes[:, 0] > np.median(axes[active, 0])
            proposals = [high, ~high, second] if parent == 0 else [high, second]
            if wg is not None:
                order = np.argsort(-wg[active].sum(axis=0), kind='stable')
                proposals.extend(wg[:, k] > .5 for k in order[:2])
            for take in proposals:
                if np.count_nonzero(active & take) < 2 or np.count_nonzero(active & ~take) < 2:
                    continue
                seed = np.column_stack((m, np.zeros(len(m))))
                seed[:, child] = m[:, parent]*np.where(take, .90, .10)*allowed
                seed[:, parent] -= seed[:, child]
                weights = seed[:, [parent, child]] * allowed[:, None]
                py, pe = weights.T @ A.Y, weights.T @ A.E
                py[:, ~good] = 0.
                pe[:, ~good] = 0.
                event = local_pick(good, o.cuts, py, pe, parent, child, used)
                if event is None:
                    continue
                used.append((event.lo, event.hi, event.sign))
                counts.attempted += 1
                split = local_fit(A, o, good, simpler, event, seed, allowed, counts)
                if split is None:
                    continue
                cy, ce = local_panel(C, split.cells)
                base_c = local_base_c(C, simpler, split.cells, o.B)
                alt_c = local_rates(cy, ce, split.gamma, event, split.cells)
                frozen_c = None
                if wg is not None:
                    wp, we = wg[allowed].T @ cy[allowed], wg[allowed].T @ ce[allowed]
                    frozen_c = np.vstack((np.ones(len(split.cells)), np.clip((wp+8.)/(we+8.), .25, 4.)))
                move = LocalMove(simpler, split, base_c, alt_c, ward, frozen_c)
                score, comparison, replicated = local_validate(o, blocks, move, val, good, sketch)
                if score is None:
                    continue
                counts.scored += 1
                counts.replicated += int(replicated)
                if comparison is not None:
                    counts.ward_delta += (score-comparison,)
                if score > 0. and replicated and (best is None or score > best.score):
                    move.score = score
                    best = move
        if best is None:
            break
        selected.append(best)
        simpler = best.split
        counts.nominated += 1
    # A failed confirmation retains only the confirmed simpler prefix.
    accepted = None
    for move in selected:
        score, _, replicated = local_validate(o, blocks, move, confirm, good, sketch)
        counts.u_scored += int(score is not None)
        if score is None or score <= 0. or not replicated:
            break
        accepted = move.split
        counts.adopted += 1
    return accepted


def local_full(o, fit, cal, qA):
    # Separate labels/emitted/reference exposure for the unchanged history.
    # Soft memberships are never substituted into the CNA render path.
    K = len(fit.events)
    P = np.zeros((K, o.B)); N = np.zeros_like(P); J = np.zeros_like(P)
    E_R = np.zeros(o.B)
    hard = np.full(o.S, -1, dtype=np.int32)
    exclusions = o.ref | cal.mask
    bounds = o.cuts.copy()
    for event in fit.events:
        bounds[event.lo] = bounds[event.hi] = True
    for _, rr in slabs(o.order, o.B):
        Y, E, _ = o.A.aggregate(rr, qA)
        ay, ae = local_summary(Y, E, fit.cells)
        allowed = ~exclusions[rr] & (o.A.D[rr] > 0)
        g, _, good = local_posterior(ay, ae, fit.rate, fit.prior, allowed)
        m = components(g)
        k = np.argmax(m, axis=1)
        p = m[np.arange(len(rr)), k]
        confident = good & (k > 0) & (p >= .55) & ((m == p[:, None]).sum(axis=1) == 1)
        hard[rr[confident]] = k[confident]
        del Y, E
        Y, E, _ = o.F.aggregate(rr, cal.rate)
        E_R += E[cal.mask[rr]].sum(axis=0)
        pp, nn, jj = pool(Panel(rr, o.F.D[rr], Y, E), g)
        P += pp; N += nn; J += jj
    full = fit_from_pool((P, N, J), bounds)
    labels = np.full(o.S, -1, dtype=np.int32)
    emitted = []
    for k, t in enumerate(full, 1):
        rows = o.order[hard[o.order] == k]
        event = fit.events[k-1]
        if len(rows) >= 2 and np.count_nonzero(t.J[event.lo:event.hi] > 0) >= 2:
            emitted.append((int(o.rank[rows[0]]), k, t))
    emitted.sort(key=lambda item: item[0])
    for cid, (_, k, _) in enumerate(emitted):
        labels[hard == k] = cid
    return labels, emitted, E_R, int(np.count_nonzero(hard > 0))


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
    # Evaluate the local confirmation path without conditioning on parent U.
    lc = LocalCounts()
    proposed = local_search(o, blocks, train, val, confirm, lc)
    feat, patch_ok = patches(o)
    image_counts = [0, 0, 0]
    X = train_graph(o, blocks, train[0], feat, patch_ok, image_counts)
    model = search(o, blocks, train, val, confirm, X)
    del X
    entered = len(model.A) == 0
    fallback = proposed if entered else None
    del proposed
    diagnostic('branch_coverage', 8, eligible=1, selected=int(entered))
    diagnostic('branch_coverage', 28, eligible=lc.attempted, selected=lc.viable)
    diagnostic('branch_coverage', 29, eligible=lc.scored, selected=lc.replicated)
    diagnostic('branch_coverage', 30, eligible=lc.nominated, selected=lc.adopted)
    diagnostic('intervention', 30, eligible=lc.nominated, selected=lc.u_scored, changed=lc.adopted)
    diagnostic('branch_coverage', 12, eligible=lc.attempted, selected=lc.cycles)
    diagnostic('branch_coverage', 15, eligible=lc.attempted, selected=lc.empty)
    stats = lc.ward_delta
    fields = dict(eligible=lc.scored, selected=len(stats), changed=0)
    if stats:
        fields.update(statistic_min=float(min(stats)), statistic_median=float(np.median(stats)),
                      statistic_max=float(max(stats)), threshold=0.)
    diagnostic('intervention', 13, **fields)
    scored = int(entered and lc.scored > 0)
    del stats, fields, lc, val, confirm, T, V, U
    cal = calibrate(o, blocks, model, *train, qA, qC, qF)
    del train, qC, qF
    g = assign(o, blocks, model, qA, feat, patch_ok, image_counts)
    diagnostic('branch_coverage', 3, selected=int(patch_ok.sum()), eligible=o.S)
    diagnostic('intervention', 3, eligible=image_counts[0], selected=image_counts[1], changed=image_counts[2])
    del feat, patch_ok, image_counts, blocks
    del o.image, o.pix, o.imask, o.C
    labels, emitted, e = refit_full(o, model, g, cal)
    del model
    clone_output = None
    before = after = changed = 0
    eligible = int(np.count_nonzero(~(o.ref | cal.mask) & (o.A.D > 0))) if entered else 0
    if fallback is not None:
        local_labels, local_emitted, local_e, before = local_full(o, fallback, cal, qA)
        if local_emitted:
            clone_output = local_labels, local_emitted, local_e
            after = int(np.count_nonzero(local_labels >= 0))
            changed = int(np.count_nonzero(local_labels != labels))
        del local_labels, local_emitted, local_e
    diagnostic('intervention', 31, eligible=int(entered), selected=scored, changed=int(changed > 0))
    diagnostic('branch_coverage', 14, eligible=before, selected=after)
    diagnostic('intervention', 14, eligible=eligible, selected=after, changed=changed)
    del fallback, qA
    io_status('render_entered')
    cna, callable_ = render(o, g, emitted, labels, cal)
    if clone_output is not None:
        labels, emitted, e = clone_output
    del clone_output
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
