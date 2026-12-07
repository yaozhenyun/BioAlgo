import os

for _var in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
             'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[_var] = '2'

import argparse
import json
from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial.distance import cdist
from scipy.special import expit, gammaln, logsumexp, xlogy

RHO = np.arange(1, 6, dtype=np.float64) / 5
EPS = 1e-6
CHUNK = 64


def diagnostic(stage, mechanism_id, **kw):
    vals = {k: int(v) if isinstance(v, (int, np.integer)) else float(v)
            for k, v in kw.items()}
    print('[bioalgo-diagnostic] ' + json.dumps(
        dict(stage=stage, mechanism_id=mechanism_id, **vals), allow_nan=False))


def chunks(n):
    for lo in range(0, n, CHUNK):
        yield slice(lo, min(lo + CHUNK, n))


@dataclass
class Axis:
    chrom: np.ndarray
    runs: tuple
    block: np.ndarray
    chrom_cut: np.ndarray
    genes: np.ndarray
    first: np.ndarray
    target: np.ndarray


def axes(chrom, gene_to_bin, ids):
    b = len(chrom)
    cut = np.ones(b, dtype=bool)
    cut[1:] = chrom[1:] != chrom[:-1]
    starts = np.flatnonzero(cut)
    runs = tuple(zip(starts, np.r_[starts[1:], b])) if b else ()
    block = np.array([j for lo, hi in runs for j in range(lo, hi, 4)], dtype=np.intp)
    genes = np.lexsort((ids, gene_to_bin))
    return layout(chrom, runs, block, cut, genes, gene_to_bin)


def layout(chrom, runs, block, cut, genes, gene_to_bin):
    group = gene_to_bin[genes]
    first = (np.r_[0, np.flatnonzero(group[1:] != group[:-1]) + 1]
             if len(genes) else np.empty(0, dtype=np.intp))
    return Axis(chrom, runs, block, cut, genes, first, group[first])


@dataclass
class Obs:
    y: np.ndarray
    mask: np.ndarray
    d: np.ndarray
    coverage: np.ndarray
    v: np.ndarray = None
    e: np.ndarray = None
    u: np.ndarray = None
    vsum: np.ndarray = None


def observed(x, mask, rows, ax):
    s, b = len(rows), len(ax.chrom)
    y = np.zeros((s, b), dtype=np.int64)
    m = np.zeros((s, b), dtype=bool)
    coverage = np.zeros(s, dtype=np.int64)
    if len(ax.genes):
        count_limit = np.iinfo(np.int64).max // int(np.diff(np.r_[ax.first, len(ax.genes)]).max())
        for sl in chunks(s):
            rr = rows[sl, None]
            assayed = mask[rr, ax.genes]
            counts = x[rr, ax.genes]
            np.multiply(counts, assayed, out=counts)
            if y.dtype == np.int64 and counts.max(initial=0) > count_limit:
                y = y.astype(np.float64)
            y[sl, ax.target] = np.add.reduceat(counts, ax.first, axis=1, dtype=y.dtype)
            m[sl, ax.target] = np.logical_or.reduceat(assayed, ax.first, axis=1)
            coverage[sl] = assayed.sum(axis=1)
    return Obs(y, m, y.sum(axis=1, dtype=np.float64), coverage)


def gene_stats(x, mask, rows, per_gene_depth, genes):
    n = np.zeros(len(genes), dtype=np.float64)
    t = np.zeros_like(n)
    for sl in chunks(len(rows)):
        rr = rows[sl, None]
        present = mask[rr, genes]
        raw = x[rr, genes]
        np.multiply(raw, present, out=raw)
        n += raw.sum(axis=0, dtype=np.float64)
        t += np.einsum('i,ig->g', per_gene_depth[sl], present, dtype=np.float64, optimize=False)
    return n, t


def expose(obs, mask, rows, ax, q):
    obs.v = np.zeros(obs.y.shape, dtype=np.float32)
    obs.e = np.zeros(obs.y.shape, dtype=np.float32)
    obs.u = np.zeros(len(ax.chrom), dtype=np.float64)
    obs.vsum = np.zeros(len(rows), dtype=np.float64)
    if not len(q):
        return
    obs.u[ax.target] = np.add.reduceat(q, ax.first)
    for sl in chunks(len(rows)):
        w = mask[rows[sl, None], ax.genes] * q
        obs.v[sl, ax.target] = np.add.reduceat(w, ax.first, axis=1)
        total = obs.v[sl].sum(axis=1, dtype=np.float64)
        obs.vsum[sl] = total
        scale = np.divide(obs.d[sl], total, out=np.zeros_like(total), where=obs.d[sl] > 0)
        obs.e[sl] = obs.v[sl] * scale[:, None]


def block_sum(a, ax):
    return np.add.reduceat(a, ax.block, axis=1, dtype=np.float64)


def signed_blocks(obs, ax, min_exposure):
    out = np.full((len(obs.d), len(ax.block)), np.nan, dtype=np.float32)
    for sl in chunks(len(obs.d)):
        if not len(ax.block):
            break
        y = block_sum(obs.y[sl], ax)
        e = block_sum(obs.e[sl], ax)
        valid = ((e >= min_exposure) if min_exposure > 0
                 else np.logical_or.reduceat(obs.mask[sl], ax.block, axis=1))
        valid &= obs.d[sl, None] > 0
        out[sl] = np.where(valid, np.log2((y + 2) / (e + 2)), np.nan)
    return out


def anchor_mass(mask, rows, active, ax, q):
    """Only row-by-block cache for the selector; zero mass means unassayed."""
    cache = np.zeros((len(rows), len(ax.block)), dtype=np.float32)
    bins = np.searchsorted(ax.block, ax.target, side='right') - 1
    cut = np.r_[0, np.flatnonzero(bins[1:] != bins[:-1]) + 1]
    for sl in chunks(len(active)):
        jj = active[sl]
        w = mask[rows[jj, None], ax.genes] * q
        v = np.add.reduceat(w, ax.first[cut], axis=1)
        cache[jj[:, None], bins[cut]] = np.where(v > 0, np.maximum(v, np.finfo(np.float32).tiny), 0)
    return cache


@dataclass
class AnchorView:
    obs: Obs
    ax: Axis
    cache: np.ndarray
    cols: np.ndarray

    def masses(self, rr):
        return self.cache[rr[:, None], self.cols].astype(np.float64)

    def counts(self, rr):
        return block_sum(self.obs.y[rr], self.ax)[:, self.cols]

    def support(self, rr):
        total = np.empty(len(rr), dtype=np.float64)
        ok = np.zeros(len(rr), dtype=bool)
        for sl in chunks(len(rr)):
            v = self.masses(rr[sl])
            y = self.counts(rr[sl])
            total[sl] = y.sum(axis=1)
            ok[sl] = (total[sl] > 0) & (np.count_nonzero(v, axis=1) >= 2)
        return total, ok


def anchor_scores(view, rr, total, a):
    out = np.empty((len(rr), len(a)), dtype=np.float64)
    loga = np.log(a)
    for sl in chunks(len(rr)):
        v, y = view.masses(rr[sl]), view.counts(rr[sl])
        out[sl] = y @ loga.T - total[sl, None] * np.log(v @ a.T)
    return out


def anchor_fit(view, rr, total, initial, fixed=None, seed=None):
    """Six bounded MM steps, with classification steps only on discovery."""
    a = initial.copy()
    k = len(a)
    members = fixed if fixed is not None else seed
    fixed_counts = None
    for _ in range(6):
        if members is not None and np.min(np.bincount(members, minlength=k)) < 3:
            return None
        numerator = np.zeros_like(a) if fixed_counts is None else fixed_counts
        denominator = np.zeros_like(a)
        for sl in chunks(len(rr)):
            v = view.masses(rr[sl])
            z = v @ a.T
            if members is not None:
                weights = members[sl, None] == np.arange(k)
            else:
                weights = np.ones((len(v), k), dtype=bool)
            if fixed_counts is None:
                numerator += weights.T @ view.counts(rr[sl])
            denominator += (weights * (total[sl, None] / z)).T @ v
        if fixed is not None or k == 1:
            fixed_counts = numerator
        a = np.clip((numerator + 2.0) / (denominator + 2.0), 0.125, 8.0)
        if k == 2 and fixed is None:
            scores = anchor_scores(view, rr, total, a)
            members = np.argmax(scores, axis=1)
    if members is not None and np.min(np.bincount(members, minlength=k)) < 3:
        return None
    return a, members


def anchor_starts(view, rr, total, a):
    # Small covariance power iteration of training residual proportions only.
    # This matrix has just two columns; residuals are streamed, not retained.
    p = len(view.cols)
    rng = np.random.default_rng(216)
    direction = rng.choice(np.array([-1., 1.]), size=(p, 2))
    direction[:, 0] = np.cos(np.arange(p) * 1.618)
    for _ in range(3):
        push = np.zeros_like(direction)
        for sl in chunks(len(rr)):
            v, y = view.masses(rr[sl]), view.counts(rr[sl])
            v *= a[0]
            v /= v.sum(axis=1, keepdims=True)
            residual = (y - total[sl, None] * v) / (total[sl, None] + 20.)
            push += residual.T @ (residual @ direction)
        norms = np.linalg.norm(push, axis=0)
        direction = np.divide(push, norms, out=np.zeros_like(push), where=norms > 0)
        direction[:, 1] -= (direction[:, 0] @ direction[:, 1]) * direction[:, 0]
        norm = np.linalg.norm(direction[:, 1])
        if norm > 0:
            direction[:, 1] /= norm
    projections = np.zeros((len(rr), 2), dtype=np.float64)
    for sl in chunks(len(rr)):
        v, y = view.masses(rr[sl]), view.counts(rr[sl])
        v *= a[0]
        v /= v.sum(axis=1, keepdims=True)
        projections[sl] = ((y - total[sl, None] * v) / (total[sl, None] + 20.)) @ direction
    for j in range(2):
        c = projections[:, j]
        init = (c > np.median(c)).astype(np.intp)
        if np.min(np.bincount(init, minlength=2)) >= 3:
            yield init


@dataclass
class AnchorPrediction:
    group: np.ndarray
    confident: np.ndarray
    gain: float
    counts: float
    profile: np.ndarray


def anchor_predict(discovery, scoring, train, valid, nd, ns, od, os, vd, vs):
    if od.sum() < 6 or (od & os).sum() < 6 or not len(valid):
        return None
    rr, n = train[od], nd[od]
    base, _ = anchor_fit(discovery, rr, n, np.ones((1, len(discovery.cols))))
    best, quality = None, -np.inf
    for seed in anchor_starts(discovery, rr, n, base):
        fit = anchor_fit(discovery, rr, n, np.repeat(base, 2, axis=0), seed=seed)
        if fit is not None:
            a, member = fit
            scores = anchor_scores(discovery, rr, n, a)
            objective = scores[np.arange(len(n)), member].sum() - 2 * (a - np.log(a) - 1).sum()
            if objective > quality:
                best, quality = fit, objective
    if best is None:
        return None
    a, member = best
    pair = os[od]
    rr, n = rr[pair], ns[od][pair]
    base_scoring, _ = anchor_fit(scoring, rr, n, np.ones((1, len(scoring.cols))))
    alt = anchor_fit(scoring, rr, n, np.repeat(base_scoring, 2, axis=0), fixed=member[pair])
    if alt is None:
        return None
    profile, _ = alt
    evidence = anchor_scores(discovery, valid, vd, a)
    group = np.argmax(evidence, axis=1)
    confident = np.abs(evidence[:, 1] - evidence[:, 0]) > np.log(4.)
    ll0 = anchor_scores(scoring, valid, vs, base_scoring)[:, 0]
    ll1 = anchor_scores(scoring, valid, vs, profile)[np.arange(len(group)), group]
    return AnchorPrediction(group, confident, float((ll1 - ll0).sum()), float(vs.sum()), profile)


def anchor_dispersion(view, rr, total, prediction):
    result = []
    for k in range(2):
        idx = np.flatnonzero(prediction.group == k)
        if len(idx) < 2:
            return None
        row_num, row_den = np.zeros(len(idx)), np.zeros(len(idx))
        col_num, col_den = np.zeros(len(view.cols)), np.zeros(len(view.cols))
        for sl in chunks(len(idx)):
            ii = idx[sl]
            v, y = view.masses(rr[ii]), view.counts(rr[ii])
            v *= prediction.profile[k]
            v /= v.sum(axis=1, keepdims=True)
            m = total[ii, None] * v
            r = (y - m) ** 2 - m * (1. - v)
            w = m * m
            row_num[sl], row_den[sl] = r.sum(axis=1), w.sum(axis=1)
            col_num += r.sum(axis=0)
            col_den += w.sum(axis=0)
        denom = row_den.sum()
        b = np.count_nonzero(col_den)
        if denom <= 0 or b < 2:
            return None
        d = row_num.sum() / denom
        ir = (row_num - d * row_den) / denom
        ib = (col_num - d * col_den) / denom
        se = np.sqrt(len(idx) / (len(idx) - 1) * (ir @ ir) + b / (b - 1) * (ib @ ib))
        result.append((d, se))
    (d0, se0), (d1, se1) = result
    return int(d1 < d0), float(abs(d1 - d0) - se0 - se1)


def anchor_fold(x, mask, rows, ax, obs, epg, active, train, test, views):
    n, t = gene_stats(x, mask, rows[train], epg[train], ax.genes)
    q = (n + .5) / (t + .5)
    q /= q.sum()
    cache = anchor_mass(mask, rows, active, ax, q)
    va, vb = (AnchorView(obs, ax, cache, cols) for cols in views)
    na, oa = va.support(train)
    nb, ob = vb.support(train)
    ma, pa = va.support(test)
    mb, pb = vb.support(test)
    paired = pa & pb
    rr, ma, mb = test[paired], ma[paired], mb[paired]
    ab = anchor_predict(va, vb, train, rr, na, nb, oa, ob, ma, mb)
    ba = anchor_predict(vb, va, train, rr, nb, na, ob, oa, mb, ma)
    gains = [(p.gain, p.counts) for p in (ab, ba) if p is not None]
    # Both directions score exactly rr on success; their scored row sets are identical or empty.
    scored_ab = len(rr) if ab is not None else 0
    scored_ba = len(rr) if ba is not None else 0
    compared = (max(scored_ab, scored_ba), scored_ab, scored_ba)
    if ab is None or ba is None or min(ab.gain, ba.gain) <= 0:
        return len(rr), compared, gains, [], None
    overlap = np.count_nonzero(ab.group == ba.group)
    if 2 * overlap == len(rr):
        return len(rr), compared, gains, [], None
    flip = int(2 * overlap < len(rr))
    da = anchor_dispersion(vb, rr, mb, ab)
    db = anchor_dispersion(va, rr, ma, ba)
    margins = [d[1] for d in (da, db) if d is not None]
    if da is None or db is None or min(margins) <= 0 or da[0] != (db[0] ^ flip):
        return len(rr), compared, gains, margins, None
    take = (ab.group == da[0]) & (ba.group == db[0]) & ab.confident & ba.confident
    if not take.any():
        return len(rr), compared, gains, margins, None
    signatures = []
    for p, k in ((ab, da[0]), (ba, db[0])):
        logcontrast = np.log(p.profile[k] / p.profile[1-k])
        signatures.append(logcontrast - logcontrast.mean())
    return len(rr), compared, gains, margins, (rr[take], signatures)


def crossfit_reference(x, mask, rows, ax, obs, epg, active):
    normal = np.zeros(len(rows), dtype=bool)
    chrom = ax.chrom[ax.block]
    _, first = np.unique(chrom, return_index=True)
    left = np.isin(chrom, chrom[np.sort(first)[::2]])
    views = np.flatnonzero(left), np.flatnonzero(~left)
    compared = (0, 0, 0)
    if len(active) < 12 or min(map(len, views)) < 2:
        return normal, 0, compared, [], []
    parts = [np.sort(p) for p in np.array_split(np.random.default_rng(740).permutation(active), 2)]
    supported, gains, margins, oriented = 0, [], [], []
    for fold in range(2):
        nr, scored, gg, dd, pick = anchor_fold(x, mask, rows, ax, obs, epg, active,
                                               parts[1-fold], parts[fold], views)
        supported += nr
        # Validation folds are disjoint, so row counts add without duplication.
        compared = tuple(a + b for a, b in zip(compared, scored))
        gains.extend(gg)
        margins.extend(dd)
        if pick is not None:
            oriented.append(pick)
    if len(oriented) == 2:
        (r0, sig0), (r1, sig1) = oriented
        if len(r0) + len(r1) >= 3 and all(a @ b > 0 for a, b in zip(sig0, sig1)):
            normal[r0] = normal[r1] = True
    return normal, supported, compared, gains, margins


def anchor_diagnostics(eligible, supported, compared, normal, gains, margins):
    diagnostic('branch_coverage', 12, selected=supported, eligible=eligible)
    for mechanism_id, scored_rows in zip((14, 15, 16), compared):
        diagnostic('intervention', mechanism_id, selected=scored_rows, eligible=eligible, changed=0)
    n = int(normal.sum())
    stats = {}
    if margins:
        stats = dict(statistic_min=min(margins), statistic_median=np.median(margins), statistic_max=max(margins))
    diagnostic('intervention', 12, selected=n, eligible=eligible, changed=n, threshold=0., **stats)
    total = sum(v for _, v in gains)
    rates = [g / v for g, v in gains]
    gs = {}
    if rates:
        gs = dict(statistic_min=min(rates), statistic_median=np.median(rates), statistic_max=max(rates))
    diagnostic('intervention', 13, selected=total, eligible=total, changed=0, threshold=0., **gs)


@dataclass
class Calibration:
    obs: Obs
    normal: np.ndarray
    q: np.ndarray
    signed: np.ndarray


def calibrate(x, mask, rows, ax, supplied, report=True):
    obs = observed(x, mask, rows, ax)
    active = obs.d > 0
    supplied = supplied[rows]
    normal = np.zeros(len(rows), dtype=bool)
    if not active.any():
        if report:
            anchor_diagnostics(0, 0, (0, 0, 0), normal, [], [])
        q = np.full(len(ax.genes), 1 / max(1, len(ax.genes)), dtype=np.float64)
        expose(obs, mask, rows, ax, q)
        return Calibration(obs, normal, q, signed_blocks(obs, ax, 0))
    epg = np.divide(obs.d, obs.coverage, out=np.zeros_like(obs.d), where=active)
    n, t = gene_stats(x, mask, rows[active], epg[active], ax.genes)
    pooled = (n + .5) / (t + .5)
    used_supplied_path = bool(supplied.any())
    if used_supplied_path:
        normal = active & supplied
        n, t = gene_stats(x, mask, rows[normal], epg[normal], ax.genes)
        pilot = (n + .5) / (t + .5)
        expose(obs, mask, rows, ax, pilot / pilot.sum())
        rb = signed_blocks(obs, ax, 8)
        chromosomes = ax.chrom[ax.block]
        f = np.full(len(rows), np.nan)
        strong = np.zeros(len(rows), dtype=np.intp)
        for i in np.flatnonzero(active):
            valid = np.isfinite(rb[i])
            a = np.abs(rb[i, valid])
            strong[i] = np.count_nonzero(a >= .45)
            if len(a) >= 4 and np.any(chromosomes[valid] != chromosomes[valid][0]):
                f[i] = np.median(a)
        del rb
        fc = f[normal & np.isfinite(f)]
        if len(fc) >= 4:
            med = np.median(fc)
            normal &= ~((f > med + max(.20, 3 * np.median(np.abs(fc - med)))) & (strong >= 2))
        if report:
            anchor_diagnostics(0, 0, (0, 0, 0), np.empty(0, dtype=bool), [], [])
    else:
        normal, support, compared, gains, margins = crossfit_reference(
            x, mask, rows, ax, obs, epg, np.flatnonzero(active))
        if report:
            anchor_diagnostics(int(active.sum()), support, compared, normal, gains, margins)
    if normal.any():
        n, t = gene_stats(x, mask, rows[normal], epg[normal], ax.genes)
        q = (n + 2 * pooled) / (t + 2)
    else:
        q = pooled.copy()
    q /= q.sum()
    obs.v = obs.e = None
    expose(obs, mask, rows, ax, q)
    return Calibration(obs, normal, q, signed_blocks(obs, ax, 0))


@dataclass
class Templates:
    r: np.ndarray
    segments: tuple
    breaks: int


@dataclass
class Fit:
    t: Templates
    p: np.ndarray
    f: float


def template(r, seg, ax):
    breaks = sum(1 for ss in seg for (_, h), (l, _) in zip(ss, ss[1:])
                 if h == l and not ax.chrom_cut[l])
    return Templates(r, tuple(seg), breaks)


def neutral(k, b):
    return Templates(np.ones((k, b)), ((),) * k, 0)


def mass(p):
    return p[:, 1:].reshape(len(p), (p.shape[1] - 1) // 5, 5).sum(axis=2)


def rates(t):
    return (1 + (t.r.T[:, :, None] - 1) * RHO).reshape(t.r.shape[1], 5 * len(t.r))


class Engine:
    def __init__(self, cal, ax):
        self.cal = cal
        self.obs = cal.obs
        self.ax = ax
        self.rows = np.flatnonzero((self.obs.d > 0) & ~cal.normal)
        self.d = self.obs.d[self.rows]
        self.a = 200 / (200 + self.d)
        self.work = [0, 0, 0, 0.0]

    def null(self):
        return Fit(neutral(0, len(self.ax.chrom)), np.ones((len(self.rows), 1)), 0.)

    def emissions(self, t):
        m = rates(t)
        k = len(t.r)
        s = len(self.rows)
        l = np.zeros((s, 1 + 5 * k), dtype=np.float64)
        a = np.ones((s, 5 * k), dtype=np.float64)
        if k:
            lm = np.log(m)
            for sl in chunks(s):
                rr = self.rows[sl]
                a[sl] = (self.obs.v[rr] @ m) / self.obs.vsum[rr, None]
                l[sl, 1:] = (self.obs.y[rr] @ lm) - self.d[sl, None] * np.log(a[sl])
        return l, a, m

    def pooled(self, fit, a):
        k, b = fit.t.r.shape
        c = np.zeros((k, b))
        t = np.zeros_like(c)
        n = np.zeros_like(c)
        if k:
            for sl in chunks(len(self.rows)):
                p = fit.p[sl, 1:].reshape(-1, k, 5) * self.a[sl, None, None]
                c += (p @ RHO).T @ self.obs.y[self.rows[sl]]
                p /= a[sl].reshape(-1, k, 5)
                wt = (p @ (RHO ** 2)).T
                wn = (p @ (RHO * (1 - RHO))).T
                e = self.obs.e[self.rows[sl]]
                t += wt @ e
                n += wn @ e
        return c, t, n

    def unary(self, l):
        out = l * self.a[:, None]
        if l.shape[1] > 1:
            out[:, 0] += np.log(.5)
            out[:, 1:] += np.log(.5 / (l.shape[1] - 1))
        return out

    @staticmethod
    def objective(p, unary, t, graph):
        if p.shape[1] == 1:
            return 0.
        f = np.sum(p * unary) - np.sum(xlogy(p, p)) - 4 * t.breaks - 6 * len(t.r)
        if graph is not None:
            q = mass(p)
            f += .3 * np.sum(q * (graph @ q))
        return float(f)

    def rescore(self, t, p, graph):
        l, _, _ = self.emissions(t)
        return Fit(t, p, self.objective(p, self.unary(l), t, graph))

    def assign(self, fit, unary, graph):
        p, f, t = fit.p, fit.f, fit.t
        if p.shape[1] == 1:
            return fit
        for _ in range(1 if graph is None else 3):
            h = unary.copy()
            if graph is not None:
                h[:, 1:].reshape(len(p), len(t.r), 5)[:] += .6 * (graph @ mass(p))[:, :, None]
            h -= h.max(axis=1, keepdims=True)
            np.exp(h, out=h)
            h /= h.sum(axis=1, keepdims=True)
            for w in ((1.,) if graph is None else (1., .5, .25, .125, .0625)):
                trial = h if w == 1 else (1 - w) * p + w * h
                score = self.objective(trial, unary, t, graph)
                if score > f + EPS:
                    p, f = trial, score
                    break
            else:
                break
        return Fit(t, p, f)

    def refit(self, fit, a, unary, graph, track):
        c, t, n = self.pooled(fit, a)
        proposal = segmented(c, t, n, self.ax)
        if track:
            self.work[0] += int(proposal.r.size)
        if np.array_equal(fit.t.r, proposal.r):
            pu, pa = unary, a
        else:
            pl, pa, _ = self.emissions(proposal)
            pu = self.unary(pl)
        f = self.objective(fit.p, pu, proposal, graph)
        if f > fit.f + EPS:
            if track:
                change = np.abs(np.log2(proposal.r / fit.t.r))
                self.work[1] += int(change.size)
                self.work[2] += int(np.count_nonzero(change > EPS))
                self.work[3] += float(change.sum())
            return Fit(proposal, fit.p, f), pa, pu
        return fit, a, unary

    def support(self, fit):
        t = fit.t
        ok = mass(fit.p).sum(axis=0) >= 3
        if t.r.shape[1] < 2:
            return np.zeros_like(ok)
        for k in np.flatnonzero(ok):
            supported = np.zeros(t.r.shape[1], dtype=bool)
            for lo, hi in t.segments[k]:
                supported[lo:hi] = True
            log = np.log2(t.r[k])
            ok[k] = np.any(supported[:-1] & supported[1:] & ~self.ax.chrom_cut[1:] &
                           (np.abs(log[:-1]) >= .18) & (np.abs(log[1:]) >= .18) &
                           (np.sign(log[:-1]) == np.sign(log[1:])))
        return ok

    def prune(self, fit, ok, graph):
        if not ok.any():
            return self.null()
        old = fit.p[:, 1:].reshape(len(fit.p), len(ok), 5)
        p = np.column_stack((fit.p[:, 0] + old[:, ~ok].sum(axis=(1, 2)),
                             old[:, ok].reshape(len(old), -1)))
        t = template(fit.t.r[ok], [fit.t.segments[k] for k in np.flatnonzero(ok)], self.ax)
        return self.rescore(t, p, graph)

    def optimize(self, t, p, graph=None, fixed=False, polish=False, track=False):
        best = self.null()
        left = 6
        fixed_refit_available = fixed
        while len(t.r):
            l, a, _ = self.emissions(t)
            unary = self.unary(l)
            del l
            fit = Fit(t, p, self.objective(p, unary, t, graph))
            if not polish:
                left = 6
            while left:
                left -= 1
                before = fit.f
                if polish:
                    fit = self.assign(fit, unary, graph)
                if not fixed or fixed_refit_available:
                    fit, a, unary = self.refit(fit, a, unary, graph, track)
                    fixed_refit_available = False
                if not polish:
                    fit = self.assign(fit, unary, graph)
                ok = self.support(fit)
                if ok.all() and fit.f > best.f + EPS:
                    best = fit
                if (polish and not ok.all()) or fit.f <= before + EPS:
                    break
            ok = self.support(fit)
            if ok.all():
                break
            reduced = self.prune(fit, ok, graph)
            if polish and left == 0:
                if reduced.f > best.f + EPS and self.support(reduced).all():
                    best = reduced
                break
            t, p = reduced.t, reduced.p
        return best

    def split(self, fit):
        k = len(fit.t.r)
        ax = self.ax
        p = fit.p[:, 1:].reshape(len(fit.p), k, 5)
        q = mass(fit.p)
        occ = np.flatnonzero((q >= .5).any(axis=0))
        if not len(occ) or not len(ax.block):
            return None
        _, a, m = self.emissions(fit.t)
        best = None
        best_size = -1.
        for j in occ:
            # Rank clone/block pairs by absolute pooled log2 observed/expected residual.
            nb = len(ax.block)
            pooled_y = np.zeros(nb)
            pooled_h = np.zeros(nb)
            possible = np.zeros(nb, dtype=bool)
            for sl in chunks(len(q)):
                rr = self.rows[sl]
                weight = self.a[sl] * q[sl, j]
                y = block_sum(self.obs.y[rr], ax)
                h = block_sum(self.conditional_mean(rr, p[sl, j], q[sl, j], a[sl, 5*j:5*j+5], m[:, 5*j:5*j+5]), ax)
                valid = np.logical_or.reduceat(self.obs.mask[rr], ax.block, axis=1)
                possible |= np.any(valid & (q[sl, j, None] >= .5), axis=0)
                pooled_y += weight @ y
                pooled_h += weight @ h
            residual = np.log2((pooled_y + 2) / (pooled_h + 2))
            if possible.any():
                b = int(np.argmax(np.where(possible, np.abs(residual), -1.)))
                if abs(residual[b]) > best_size:
                    best, best_size = (int(j), b, 1. if residual[b] >= 0 else -1.), abs(residual[b])
        if best is None:
            return None
        j, b, sign = best
        lo = ax.block[b]
        hi = ax.block[b + 1] if b + 1 < len(ax.block) else len(ax.chrom)
        residual = np.full(len(q), np.nan)
        for sl in chunks(len(q)):
            rr = self.rows[sl]
            valid = self.obs.mask[rr, lo:hi].any(axis=1) & (q[sl, j] > 0)
            h = self.conditional_mean(rr, p[sl, j], q[sl, j], a[sl, 5*j:5*j+5], m[lo:hi, 5*j:5*j+5], slice(lo, hi)).sum(axis=1)
            y = self.obs.y[rr, lo:hi].sum(axis=1, dtype=np.float64)
            residual[sl] = np.where(valid, sign * np.log2((y + 2) / (h + 2)), np.nan)
        med = np.median(residual[np.isfinite(residual) & (q[:, j] >= .5)])
        child = np.where(np.isfinite(residual), np.where(residual > med, .9, .1), 0.)
        pp = np.column_stack((fit.p, child[:, None] * p[:, j]))
        pp[:, 1+5*j:1+5*j+5] *= 1 - child[:, None]
        return template(np.vstack((fit.t.r, fit.t.r[j])), fit.t.segments + (fit.t.segments[j],), ax), pp

    def conditional_mean(self, rr, p, q, a, m, genes=slice(None)):
        coeff = np.divide(p, q[:, None] * a, out=np.zeros_like(p), where=q[:, None] > 0)
        return self.obs.e[rr, genes] * (coeff @ m.T)

    def merge(self, fit):
        total_u = self.obs.u.sum()
        q = mass(fit.p)
        occupied = np.flatnonzero(q.sum(axis=0) >= 3)
        if total_u <= 0 or len(occupied) < 2:
            return None
        best = None
        distance = np.inf
        lr = np.log2(fit.t.r)
        for a, i in enumerate(occupied[:-1]):
            for j in occupied[a + 1:]:
                d = self.obs.u @ ((lr[i] - lr[j]) ** 2) / total_u
                if d < distance:
                    best, distance = (int(i), int(j)), d
        i, j = best
        pp = fit.p.copy()
        pp[:, 1+5*i:1+5*i+5] += pp[:, 1+5*j:1+5*j+5]
        return template(np.delete(fit.t.r, j, axis=0), fit.t.segments[:j] + fit.t.segments[j+1:], self.ax), np.delete(pp, np.s_[1+5*j:1+5*j+5], axis=1)

    def discover(self, fixed=False, track=False):
        best = self.null()
        if not len(self.rows) or not len(self.ax.block):
            return best
        r = self.cal.signed[self.rows]
        absr = np.where(np.isfinite(r), np.abs(r), -1.)
        order = np.argsort(-absr.max(axis=1), kind='stable')[:2]
        for i in order:
            b = int(np.argmax(absr[i]))
            if absr[i, b] < 0:
                continue
            sign = 1 if r[i, b] >= 0 else -1
            q = np.where(sign * r[:, b] > .20, .9, .1)
            p = np.column_stack((1 - q, np.repeat((q / 5)[:, None], 5, axis=1)))
            f = self.optimize(neutral(1, len(self.ax.chrom)), p, fixed=fixed, track=track)
            if f.f > best.f + EPS:
                best = f
        for _ in range(5):
            if not 0 < len(best.t.r) < 6:
                break
            split = self.split(best)
            if split is None:
                break
            f = self.optimize(*split, fixed=fixed, track=track)
            if f.f <= best.f + EPS:
                break
            best = f
        merge = self.merge(best)
        if merge is not None:
            f = self.optimize(*merge, fixed=fixed, track=track)
            if f.f > best.f + EPS:
                best = f
        return best


def run_cost(prefix, l, h):
    """Return ridge cost and level at scalar or batched run-local endpoints.

    Mixed endpoint calls agree with independent scalar evaluations, including
    three candidates (where the original wrong-axis subtraction did not raise).

    >>> w = np.arange(1., 81.)
    >>> x = .5 + (w % 7) / 4
    >>> prefix = np.column_stack((np.zeros(3), np.cumsum([w, w*x, w*x*x], axis=1)))
    >>> for count in (1, 2, 3, 73):
    ...     l, h = 1, count + 4
    ...     u = np.arange(l+2, h-1)
    ...     np.testing.assert_allclose(run_cost(prefix, l, u),
    ...                                np.array([run_cost(prefix, l, j) for j in u]).T)
    ...     np.testing.assert_allclose(run_cost(prefix, u, h),
    ...                                np.array([run_cost(prefix, j, h) for j in u]).T)
    """
    # Gather by position with the three statistics on the trailing axis.
    by_position = prefix.T
    w, wx, wx2 = (by_position[h] - by_position[l]).T
    level = np.clip((wx + 2) / (w + 2), .25, 4.)
    cost = np.maximum(0., wx2 - 2 * level * wx + w * level ** 2) + 2 * (level - 1) ** 2
    return cost, level


def segmented(c, t, n, ax):
    k, b = t.shape
    r = np.ones((k, b))
    all_segments = []
    for j in range(k):
        segments = []
        for lo, hi in ax.runs:
            ok = t[j, lo:hi] > 0
            flips = np.flatnonzero(np.diff(np.r_[False, ok, False]))
            runs = []
            for l, h in flips.reshape(-1, 2):
                l, h = int(l + lo), int(h + lo)
                w = t[j, l:h]
                x = np.clip((c[j, l:h] - n[j, l:h]) / w, .25, 4.)
                prefix = np.column_stack((np.zeros(3), np.cumsum(np.vstack((w, w*x, w*x*x)), axis=1)))
                runs.append((l, prefix, [(0, h-l)]))
            for _ in range(4):
                gain, choice = 4., None
                for _, prefix, pieces in runs:
                    for idx, (l, h) in enumerate(pieces):
                        if h-l < 4:
                            continue
                        u = np.arange(l+2, h-1)
                        g = run_cost(prefix, l, h)[0] - run_cost(prefix, l, u)[0] - run_cost(prefix, u, h)[0]
                        jg = int(np.argmax(g))
                        if g[jg] > gain:
                            gain, choice = g[jg], (pieces, idx, l, int(u[jg]), h)
                if choice is None:
                    break
                pieces, idx, l, u, h = choice
                pieces[idx:idx+1] = [(l,u), (u,h)]
            for base, prefix, pieces in runs:
                merged = []
                for l, h in pieces:
                    if merged:
                        a, _ = merged[-1]
                        if run_cost(prefix, a, h)[0] < run_cost(prefix, a, l)[0] + run_cost(prefix, l, h)[0] + 4:
                            merged[-1] = (a, h)
                            continue
                    merged.append((l, h))
                for l, h in merged:
                    r[j, base+l:base+h] = run_cost(prefix, l, h)[1]
                    segments.append((base+l, base+h))
        all_segments.append(tuple(segments))
    return template(r, all_segments, ax)


def exact_edges(coords, section, eligible):
    n = len(eligible)
    encoded = []
    for sec in np.unique(section[eligible]):
        ids = np.flatnonzero(eligible & (section == sec))
        k = min(6, len(ids)-1)
        if k <= 0:
            continue
        for sl in chunks(len(ids)):
            query = ids[sl]
            best_d = np.full((len(query), k), np.inf)
            best_i = np.full(best_d.shape, n, dtype=np.intp)
            for lo in range(0, len(ids), 512):
                pool = ids[lo:lo+512]
                dist = cdist(coords[query], coords[pool], metric='sqeuclidean')
                ix = np.broadcast_to(pool, dist.shape).copy()
                self_pair = ix == query[:, None]
                dist[self_pair] = np.inf
                ix[self_pair] = n
                d = np.column_stack((best_d, dist))
                i = np.column_stack((best_i, ix))
                take = np.lexsort((i,d), axis=1)[:, :k]
                best_d = np.take_along_axis(d, take, axis=1)
                best_i = np.take_along_axis(i, take, axis=1)
            left = np.minimum(query[:, None], best_i).ravel()
            right = np.maximum(query[:, None], best_i).ravel()
            encoded.append(left.astype(np.int64) * n + right)
    if not encoded:
        return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.intp)
    z = np.unique(np.concatenate(encoded))
    return (z // n).astype(np.intp), (z % n).astype(np.intp)


def neighbors(engine, xy, section, spatial_valid, coordinate_only=False):
    rr = engine.rows
    xy = xy[rr]
    left, right = exact_edges(xy, section[rr], spatial_valid[rr] & np.isfinite(xy).all(axis=1))
    degree = np.bincount(np.r_[left, right], minlength=len(rr))
    w = 1. / np.maximum(1, np.maximum(degree[left], degree[right]))
    if not coordinate_only and len(left):
        signed = signed_blocks(engine.obs, engine.ax, 8)
        for j, (l,r) in enumerate(zip(rr[left], rr[right])):
            a, b = signed[l], signed[r]
            keep = np.isfinite(a) & np.isfinite(b)
            if np.count_nonzero(keep) >= 2:
                w[j] *= np.exp(-min(float(np.median(np.abs(a[keep] - b[keep]))), 4.) / .5)
            else:
                w[j] = 0.
    return left, right, w


def adjacency(s, l, r, w):
    keep = w > 0
    if not keep.any():
        return None
    l, r, w = l[keep], r[keep], w[keep]
    return csr_matrix((np.r_[w,w], (np.r_[l,r], np.r_[r,l])), shape=(s,s))


def texture(crop):
    od = -np.log((crop.astype(np.float64) + 1) / 256)
    grey = od.mean(axis=2)
    tissue = grey > .12
    if np.count_nonzero(tissue) < 8:
        return None
    pixels = od[tissue]
    v = np.abs(np.diff(grey, axis=0))[tissue[:-1] & tissue[1:]]
    h = np.abs(np.diff(grey, axis=1))[tissue[:,:-1] & tissue[:,1:]]
    return np.r_[pixels.mean(axis=0), pixels.std(axis=0), (v.sum()+h.sum())/max(1, len(v)+len(h))]


def image_features(image, pix, mask, section, encoder=False):
    f = np.zeros((len(mask), 1024 if encoder else 14), dtype=np.float32)
    valid = np.zeros(len(mask), dtype=bool)
    if image is None or not image.size:
        return f, valid
    height, width = image.shape[:2]
    sel = mask & np.isfinite(pix).all(axis=1)
    sel &= (pix[:,0] >= 0) & (pix[:,0] < width) & (pix[:,1] >= 0) & (pix[:,1] < height)
    session, pending, ids = None, [], []

    def flush():
        if pending:
            inp = np.stack(pending)
            out = session.run(None, {session.get_inputs()[0].name: inp})[0].reshape(len(inp), 512)
            for j, (i, scale) in enumerate(ids):
                f[i, 512*scale:512*(scale+1)] = out[j]
            pending.clear()
            ids.clear()

    for i in np.flatnonzero(sel):
        x, y = np.floor(pix[i] + .5).astype(np.intp)
        x, y = min(x,width-1), min(y,height-1)
        features, crops = [], []
        for rad in (8,16):
            crop = image[max(0,y-rad):min(height,y+rad+1), max(0,x-rad):min(width,x+rad+1)]
            if 2 * crop.shape[0] * crop.shape[1] < (2*rad+1)**2:
                break
            feat = texture(crop)
            if feat is None:
                break
            features.append(feat)
            crops.append(crop)
        if len(features) != 2:
            continue
        valid[i] = True
        if not encoder:
            f[i] = np.concatenate(features)
        else:
            if session is None:
                import sys
                from scipy.ndimage import map_coordinates
                sys.path.insert(0, '/opt/bioalgo-vision/site')
                import onnxruntime as ort
                opts = ort.SessionOptions()
                opts.intra_op_num_threads = 2
                opts.inter_op_num_threads = 1
                session = ort.InferenceSession('/opt/bioalgo-vision/resnet18-v1-7-pooled.onnx', sess_options=opts, providers=['CPUExecutionProvider'])
            for j, crop in enumerate(crops):
                yy, xx = np.meshgrid(np.linspace(0,crop.shape[0]-1,96), np.linspace(0,crop.shape[1]-1,96), indexing='ij')
                inp = np.stack([map_coordinates(crop[:,:,c].astype(np.float32), (yy,xx), order=1, prefilter=False) for c in range(3)])
                inp /= 255
                inp -= np.array([.485,.456,.406], dtype=np.float32)[:,None,None]
                inp /= np.array([.229,.224,.225], dtype=np.float32)[:,None,None]
                pending.append(inp)
                ids.append((int(i), j))
                if len(pending) == 16:
                    flush()
    flush()
    for sec in np.unique(section[valid]):
        rr = np.flatnonzero(valid & (section == sec))
        # Process encoder columns in short blocks to bound section-normalization copies.
        for lo in range(0, f.shape[1], 32):
            col = slice(lo,lo+32)
            a = f[rr, col]
            med = np.median(a, axis=0)
            a -= med
            scale = np.maximum(1.4826 * np.median(np.abs(a), axis=0), .05)
            f[rr, col] = np.clip(a / scale, -4., 4.)
    return f, valid


def image_weights(f, valid, rows, l, r, w):
    left, right = rows[l], rows[r]
    eligible = valid[left] & valid[right]
    out = w.copy()
    both = np.flatnonzero(eligible)
    for sl in chunks(len(both)):
        idx = both[sl]
        d = np.abs(f[left[idx]] - f[right[idx]]).mean(axis=1, dtype=np.float64)
        out[idx] *= .25 + .75 * np.exp(-d)
    return out, eligible


def break_union(t, ax):
    c = ax.chrom_cut.copy()
    for seg in t.segments:
        for (_, h), (l, _) in zip(seg, seg[1:]):
            if h == l and not ax.chrom_cut[h]:
                c[h] = True
    return c


def window_chunk(engine, fit, m, cut, fit_index, sl, call):
    obs = engine.obs
    bb = len(cut)
    out = np.full((sl.stop-sl.start, bb), np.nan, dtype=np.float32)
    if not bb:
        return out
    ixs = fit_index[sl]
    ev = obs.e[sl]
    h = ev.astype(np.float64)
    use = (ixs >= 0) & (fit.p.shape[1] > 1)
    if use.any():
        v = obs.v[sl][use]
        a = (v @ m) / obs.vsum[sl][use,None]
        pp = fit.p[ixs[use]]
        h[use] *= pp[:,0,None] + (pp[:,1:] / a) @ m.T
    js = np.arange(bb)
    for i, row in enumerate(range(sl.start, sl.stop)):
        if not call[row].any():
            continue
        boundary = cut.copy()
        boundary[1:] |= call[row,1:] != call[row,:-1]
        last = np.maximum.accumulate(np.where(boundary, js, 0))
        wi = np.flatnonzero((js-last) % 4 == 0)
        y = np.add.reduceat(obs.y[row], wi, dtype=np.float64)
        e = np.add.reduceat(ev[i], wi, dtype=np.float64)
        pred = np.add.reduceat(h[i], wi)
        values = np.log2((y + .4 * pred + 2) / (1.4 * e + 2))
        out[i] = np.repeat(values, np.diff(np.r_[wi,bb]))
        out[i, ~call[row]] = np.nan
    return out


def emit_cna(engine, fit, comparator, valid):
    obs, ax = engine.obs, engine.ax
    call = obs.mask & (obs.d[:,None] > 0)
    out = np.empty(obs.y.shape, dtype=np.float32)
    mapping = np.full(len(obs.d), -1, dtype=np.intp)
    mapping[engine.rows] = np.arange(len(engine.rows))
    m, cut = rates(fit.t), break_union(fit.t, ax)
    fractions = []
    if comparator is not None:
        old_m, old_cut = rates(comparator.t), break_union(comparator.t, ax)
    for sl in chunks(len(call)):
        out[sl] = window_chunk(engine, fit, m, cut, mapping, sl, call)
        if comparator is not None:
            kept = valid[sl] & call[sl].any(axis=1)
            if kept.any():
                if comparator is fit:
                    fractions.extend(np.zeros(np.count_nonzero(kept)))
                else:
                    old = window_chunk(engine, comparator, old_m, old_cut, mapping, sl, call)
                    diff = np.abs(out[sl][kept] - old[kept]) > EPS
                    fractions.extend(diff.sum(axis=1) / call[sl][kept].sum(axis=1))
    fr = np.asarray(fractions, dtype=np.float64)
    extra = (dict(statistic_min=fr.min(), statistic_median=np.median(fr), statistic_max=fr.max(), mean_absolute_change=fr.mean())
             if fr.size else {})
    diagnostic('intervention', 5, eligible=len(fr), selected=len(fr), changed=np.count_nonzero(fr), threshold=EPS, **extra)
    return out, call


def labels_for(engine, fit):
    labels = np.full(len(engine.obs.d), -1, dtype=np.int64)
    q = mass(fit.p)
    if not q.shape[1] or not len(q):
        return labels, []
    i = np.arange(len(q))
    win = np.argmax(q, axis=1)
    own = q[i, win]
    if q.shape[1] > 1:
        second = np.partition(q, -2, axis=1)[:, -2]
    else:
        second = np.zeros(len(q))
    rho = fit.p[:,1:].reshape(len(q),q.shape[1],5)[i,win] @ RHO
    good = (own >= .70) & (own - np.maximum(second, fit.p[:,0]) >= .20) & (rho >= .4 * own)
    emitted = []
    seen = {}
    for local in np.flatnonzero(good):
        k = int(win[local])
        if k not in seen:
            seen[k] = len(emitted)
            emitted.append(k)
        labels[engine.rows[local]] = seen[k]
    return labels, emitted


def history_priors(lam):
    n = np.arange(1,13)
    base = np.exp(-lam * np.abs(n[:,None] - n[None,:]))
    sparse = .5*np.eye(len(n)) + .5*base/base.sum(axis=1,keepdims=True)
    pre = sparse[1,:6]
    return np.stack((sparse[1], (pre/pre.sum()) @ sparse[2*n[:6]-1]))


def history_probability(x, var, lam, amplitude):
    n = np.arange(1.,13.)
    scales = np.array([2.,4.])[:,None] * np.exp2(np.arange(-8,13)/12)
    mu = np.log2(n[None,None,:] / scales[:,:,None])
    lp = np.log(history_priors(lam))[:,None,:]
    ell = np.zeros(scales.shape)
    for sl in chunks(len(x)):
        delta = amplitude*x[sl,None,None,None] - mu[None,:,:,:]
        v = var[sl,None,None,None]
        ell += logsumexp(lp - .5*(delta*delta/v + np.log(2*np.pi*v)), axis=3).sum(axis=0)
    ev = logsumexp(ell, axis=1) - np.log(scales.shape[1])
    return float(expit(ev[1] - ev[0]))


def contrast(x, chromosomes):
    seen_min, seen_max = np.inf, -np.inf
    for ch in np.unique(chromosomes):
        vals = x[chromosomes == ch]
        lo, hi = vals.min(), vals.max()
        if hi - seen_min >= .25 or seen_max - lo >= .25:
            return True
        seen_min, seen_max = min(lo,seen_min), max(hi,seen_max)
    return False


def support_totals(obs, rows):
    assayed = np.zeros(obs.y.shape[1], dtype=np.int64)
    e = np.zeros(obs.y.shape[1], dtype=np.float64)
    for sl in chunks(len(rows)):
        assayed += obs.mask[rows[sl]].sum(axis=0)
        e += obs.e[rows[sl]].sum(axis=0, dtype=np.float64)
    return assayed, e


def histories(engine, fit, labels, emitted):
    obs = engine.obs
    normal_rows = np.flatnonzero(engine.cal.normal)
    score = np.full(len(emitted), np.nan)
    change = []
    if len(normal_rows) >= 2 and emitted and obs.u.sum() > 0:
        _, a, _ = engine.emissions(fit.t)
        c, t, _ = engine.pooled(fit, a)
        normal_n, j = support_totals(obs, normal_rows)
        for label, k in enumerate(emitted):
            rows = np.flatnonzero(labels == label)
            if len(rows) < 3:
                continue
            clone_n, _ = support_totals(obs, rows)
            eligible = (clone_n >= 2) & (normal_n >= 2) & (t[k] > 0)
            levels, variance, ch = [], [], []
            eu = 0.
            for lo, hi in fit.t.segments[k]:
                idx = np.flatnonzero(eligible[lo:hi]) + lo
                if len(idx):
                    eu += obs.u[idx].sum()
                    levels.append(np.log2(fit.t.r[k,lo]))
                    variance.append(.18**2 + (1/(1+c[k,idx].sum()) + 1/(1+t[k,idx].sum()) + 1/(1+j[idx].sum())) / np.log(2)**2)
                    ch.append(engine.ax.chrom[lo])
            if len(levels) < 3 or len(set(ch)) < 2 or eu < .5 * obs.u.sum():
                continue
            x, var, chrom = np.asarray(levels), np.asarray(variance), np.asarray(ch)
            pp = np.array([history_probability(x,var,lam,amp) for lam in (.7,1.1,1.5) for amp in (.8,1.,1.2)])
            if not contrast(x, chrom):
                score[label] = .5
            elif np.all(pp > .65) or np.all(pp < .35):
                score[label] = np.median(pp)
            else:
                score[label] = np.clip(np.median(pp), .35, .65)
            change.append(abs(score[label] - pp[4]))
    diagnostic('intervention', 7, eligible=len(emitted), selected=len(change), changed=np.count_nonzero(np.asarray(change) > EPS),
               **({'mean_absolute_change': np.mean(change), 'threshold':EPS} if change else {}))
    return score


def view_ll(o, m, full):
    l = np.zeros((len(o.d), m.shape[1]+1))
    logm = np.log(m)
    for sl in chunks(len(o.d)):
        denom = o.vsum[sl]
        d = o.d[sl]
        a = np.divide(o.v[sl] @ m, denom[:,None], out=np.ones((len(d),m.shape[1])), where=denom[:,None] > 0)
        l[sl,1:] = o.y[sl] @ logm - d[:,None]*np.log(a)
        if full:
            y = o.y[sl]
            # The conditional multinomial is over host bins in the scoring view.
            logv = np.log(np.where(o.v[sl] > 0, o.v[sl], 1).astype(np.float64))
            norm = np.log(np.where(denom > 0, denom, 1))
            constant = gammaln(d+1) - gammaln(y.astype(np.float64)+1).sum(axis=1) + (y*logv).sum(axis=1) - d*norm
            l[sl] += constant[:,None]
    return l


def predict_views(one, two, fit, good):
    m = rates(fit.t)
    l = view_ll(one, m, False)
    if m.shape[1]:
        l *= (200 / (200 + one.d[:,None]))
        l[:,0] += np.log(.5)
        l[:,1:] += np.log(.5 / m.shape[1])
    l -= logsumexp(l, axis=1, keepdims=True)
    return float(logsumexp(l + view_ll(two, m, True), axis=1)[good].sum())


def heldout_check(x, mask, ax, gene_to_bin, supplied, section):
    # Fixed contiguous within-section spot blocks, and alternate canonical genes in each bin.
    folds = np.zeros(len(section), dtype=np.intp)
    for sec in np.unique(section):
        for j, rr in enumerate(np.array_split(np.flatnonzero(section == sec), 5)):
            folds[rr] = j
    vax = []
    parity = (np.arange(len(ax.genes)) - np.repeat(ax.first, np.diff(np.r_[ax.first,len(ax.genes)]))) % 2 if len(ax.genes) else np.empty(0, dtype=np.intp)
    for k in range(2):
        vax.append(layout(ax.chrom,ax.runs,ax.block,ax.chrom_cut,ax.genes[parity==k],gene_to_bin))
    total = np.zeros(2)
    counts, usable = 0, 0
    for fold in range(5):
        train = np.flatnonzero(folds != fold)
        test = np.flatnonzero(folds == fold)
        if not len(test):
            continue
        cal = calibrate(x,mask,train,ax,supplied,report=False)
        engine = Engine(cal,ax)
        two_models = [engine.discover(),engine.discover(fixed=True)]
        views = []
        for k in range(2):
            ob = observed(x,mask,test,vax[k])
            expose(ob,mask,test,vax[k],cal.q[parity==k])
            views.append(ob)
        del engine, cal
        good = (views[0].d > 0) & (views[1].d > 0)
        usable += int(good.sum())
        if good.any():
            counts += int(views[0].d[good].sum() + views[1].d[good].sum())
            for j, fit in enumerate(two_models):
                total[j] += predict_views(views[0],views[1],fit,good) + predict_views(views[1],views[0],fit,good)
        del views, two_models, ob
    diagnostic('branch_coverage', 9, selected=usable, eligible=len(section))
    for j in range(2):
        diagnostic('intervention', 10+j, eligible=counts, selected=counts, changed=0,
                   **({'statistic_median':total[j]/counts} if counts else {}))


def infer(cal, ax, archive, arm):
    engine = Engine(cal,ax)
    active = cal.obs.d > 0
    rn = int(cal.normal.sum())
    supplied = archive['reference_mask']
    if supplied.any():
        diagnostic('branch_coverage', 0, selected=rn, eligible=active.sum())
        diagnostic('intervention', 0, selected=rn, eligible=active.sum(),
                   changed=np.count_nonzero((supplied & active) != cal.normal))
    rna = engine.discover(fixed=(arm == 'fixed'),track=(arm != 'fixed'))
    eligible, selected, changed, delta = engine.work
    diagnostic('intervention', 1, eligible=eligible, selected=selected, changed=changed, threshold=EPS,
               **({'mean_absolute_change':delta/selected} if selected else {}))
    s = len(active)
    fit, comparator = rna, None
    valid = np.zeros(s, dtype=bool)
    l = r = np.empty(0, dtype=np.intp)
    w = w_image = np.empty(0, dtype=np.float64)
    paired_patches = np.empty(0, dtype=bool)
    image_arm = arm in ('auto','he','shuffled','encoder')
    if image_arm and bool(archive['image_available']):
        section = archive['section_ids']
        f, valid = image_features(archive['image_rgb'], archive['image_coordinates'], archive['image_mask'], section, encoder=(arm=='encoder'))
        if arm == 'shuffled':
            rng = np.random.default_rng(0)
            for sec in np.unique(section[valid]):
                valid_rows = np.flatnonzero(valid & (section == sec))
                f[valid_rows] = f[rng.permutation(valid_rows)]
    if (image_arm and valid.any()) or arm in ('space','coordinate'):
        section = archive['section_ids']
        spatial_valid = archive['spatial_valid_mask'] if 'spatial_valid_mask' in archive.files else np.ones(s,dtype=bool)
        l,r,w = neighbors(engine,archive['coordinates'],section,spatial_valid,coordinate_only=(arm=='coordinate'))
        graph = adjacency(len(engine.rows),l,r,w)
        if graph is not None and len(rna.t.r):
            fit = engine.optimize(rna.t,rna.p,graph,polish=True)
        if image_arm:
            comparator = fit
            w_image, paired_patches = image_weights(f,valid,engine.rows,l,r,w)
            if np.any(w_image != w) and len(rna.t.r):
                hg = adjacency(len(engine.rows),l,r,w_image)
                fit = engine.optimize(rna.t,rna.p,hg,polish=True)
    diagnostic('branch_coverage', 2, selected=valid.sum(), eligible=s)
    positive = int(np.count_nonzero(w))
    diagnostic('intervention', 3, eligible=len(w), selected=positive, changed=positive,
               **({'mean_absolute_change':np.sum(w)/len(w)} if len(w) else {}))
    weight_difference = np.abs(w_image-w) if comparator is not None else np.empty(0)
    diagnostic('intervention', 4, eligible=len(w), selected=paired_patches.sum(), changed=np.count_nonzero(weight_difference),
               **({'mean_absolute_change':weight_difference.mean()} if weight_difference.size else {}))
    cna, call = emit_cna(engine,fit,comparator,valid)
    labels, emitted = labels_for(engine,fit)
    diagnostic('branch_coverage', 6, eligible=len(engine.rows), selected=np.count_nonzero(labels >= 0))
    score = histories(engine,fit,labels,emitted)
    return cna, call, labels, np.arange(len(emitted),dtype=np.int64), score, cal.normal


def main():
    p = argparse.ArgumentParser(description='Alternating relative RNA CNA and clone-history inference')
    p.add_argument('--input',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--arm',default='auto',choices=('auto','rna','fixed','space','he','coordinate','shuffled','encoder'))
    p.add_argument('--heldout',action='store_true',help='Run the observed-only RNA predictive diagnostic before inference')
    args = p.parse_args()
    with np.load(args.input,allow_pickle=False) as archive:
        x, mask = archive['counts'], archive['count_mask']
        supplied = archive['reference_mask']
        mapping = archive['gene_to_bin']
        ax = axes(archive['bin_chromosomes'],mapping,archive['gene_ids'])
        if args.heldout:
            heldout_check(x,mask,ax,mapping,supplied,archive['section_ids'])
        cal = calibrate(x,mask,np.arange(len(x)),ax,supplied)
        out = infer(cal,ax,archive,args.arm)
        del cal, x, mask
    with open(args.output,'wb') as dest:
        np.savez_compressed(dest,relative_cna=out[0],callable_mask=out[1],clone_labels=out[2],
                            wgd_clone_ids=out[3],wgd_score=out[4],normal_reference_mask=out[5])


if __name__ == '__main__':
    main()
