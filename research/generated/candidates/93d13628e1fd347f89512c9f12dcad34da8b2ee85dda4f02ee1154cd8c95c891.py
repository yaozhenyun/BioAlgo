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


@dataclass
class Calibration:
    obs: Obs
    normal: np.ndarray
    q: np.ndarray
    signed: np.ndarray


def calibrate(x, mask, rows, ax, supplied):
    obs = observed(x, mask, rows, ax)
    active = obs.d > 0
    supplied = supplied[rows]
    normal = np.zeros(len(rows), dtype=bool)
    if not active.any():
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
    else:
        pilot = pooled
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
    if used_supplied_path:
        fc = f[normal & np.isfinite(f)]
        if len(fc) >= 4:
            med = np.median(fc)
            normal &= ~((f > med + max(.20, 3 * np.median(np.abs(fc - med)))) & (strong >= 2))
    else:
        flat = (f <= .20) & (strong == 0)
        if np.count_nonzero(flat) >= 3 and np.count_nonzero((f >= .35) & (strong >= 2)) >= 2:
            normal = flat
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

    def optimize(self, t, p, graph=None, fixed=False, polish=False, track=False, strict_size=False):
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
            if ok.all() or strict_size:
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

    def discover(self, fixed=False, track=False, return_single=False):
        best = self.null()
        if not len(self.rows) or not len(self.ax.block):
            return (best, best) if return_single else best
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
        single = best if return_single else None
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
        return (best, single) if return_single else best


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
        cal = calibrate(x,mask,train,ax,supplied)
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


def multiway_blocks(engine):
    ax, o = engine.ax, engine.obs
    z = engine.cal.signed[engine.rows]
    for sl in chunks(len(z)):
        z[sl][block_sum(o.e[engine.rows[sl]], ax) < 8] = np.nan
    keep = np.count_nonzero(np.isfinite(z), axis=0) >= max(4, (len(z) + 19) // 20)
    z = z[:, keep]
    for j in range(z.shape[1]):
        a = z[:, j]
        ok = np.isfinite(a)
        v = a[ok]
        center = np.median(v)
        scale = max(.20, 1.4826 * np.median(np.abs(v - center)))
        a[ok] = np.clip((v - center) / scale, -6., 6.)
    return z, keep


def block_distance(z, centers):
    dist = np.full((len(z), len(centers)), np.inf)
    for sl in chunks(len(z)):
        for j, center in enumerate(centers):
            delta = z[sl] - center
            ok = np.isfinite(delta)
            n = ok.sum(axis=1)
            v = np.where(ok, delta, 0.)
            np.divide((v*v).sum(axis=1), n, out=dist[sl, j], where=n > 0)
    return dist


def multiway_start(z, k, start):
    valid = np.count_nonzero(np.isfinite(z), axis=1) >= 2
    if valid.sum() < k:
        return None
    if start == 0:
        origin = np.zeros((1, z.shape[1]), dtype=z.dtype)
        first = int(np.argmax(np.where(valid, block_distance(z, origin)[:, 0], -np.inf)))
        seeds = [first]
    else:
        best = (-1., -1.)
        seeds = []
        for j in range(z.shape[1]):
            take = np.flatnonzero(valid & np.isfinite(z[:, j]))
            if len(take) < 2:
                continue
            v = z[take, j]
            lo, hi = int(np.argmin(v)), int(np.argmax(v))
            span = float(v[hi] - v[lo])
            key = (max(0., min(float(v[hi]), -float(v[lo]))), span)
            if span > 0 and key > best:
                best = key
                seeds = [int(take[hi]), int(take[lo])]
        if not seeds:
            return None
    while len(seeds) < k:
        d = block_distance(z, z[seeds]).min(axis=1)
        d[~(valid & np.isfinite(d))] = -np.inf
        d[seeds] = -np.inf
        i = int(np.argmax(d))
        if not d[i] > 0:
            return None
        seeds.append(i)
    centers = z[seeds].copy()
    for step in range(5):
        d = block_distance(z, centers)
        unseen = ~np.isfinite(d).any(axis=1)
        d[unseen] = 0.
        d -= d.min(axis=1, keepdims=True)
        q = np.exp(-d / .65)
        q /= q.sum(axis=1, keepdims=True)
        if step == 4:
            break
        totals = np.zeros(centers.shape)
        weights = np.zeros_like(totals)
        for sl in chunks(len(z)):
            ok = np.isfinite(z[sl])
            w = np.where(unseen[sl, None], 0., q[sl]).T
            totals += w @ np.where(ok, z[sl], 0.)
            weights += w @ ok
        np.divide(totals, weights, out=centers, where=weights > 0)
    q = .98*q + .02/k
    p = np.empty((len(z), 1 + 5*k))
    p[:, 0] = .10
    p[:, 1:].reshape(len(z), k, 5)[:] = .18*q[:, :, None]
    return p


def supported_multiway(engine, fit, k):
    if len(fit.t.r) != k or not engine.support(fit).all():
        return False
    lab, emitted = labels_for(engine, fit)
    return len(emitted) == k and np.all(np.bincount(lab[lab >= 0], minlength=k) >= 2)


def selection_views(x, mask, rows, ax, gene_to_bin, cal, blocks):
    size = np.diff(np.r_[ax.first, len(ax.genes)])
    within = np.arange(len(ax.genes)) - np.repeat(ax.first, size)
    block_id = np.searchsorted(ax.block, gene_to_bin[ax.genes], side='right') - 1
    parity = (within + block_id) % 2
    views = []
    for side in (0, 1):
        use = (parity == side) & blocks[block_id]
        vax = layout(ax.chrom, ax.runs, ax.block, ax.chrom_cut, ax.genes[use], gene_to_bin)
        ob = observed(x, mask, rows, vax)
        expose(ob, mask, rows, vax, cal.q[use])
        ob.mask = ob.coverage = ob.e = ob.u = None
        views.append(ob)
    return views


MULTIWAY_GAIN = 1e-9


def select_multiway(x, mask, ax, gene_to_bin, supplied, rows):
    order = np.random.default_rng(71423).permutation(rows)
    nv = max(4, len(rows) // 4)
    train = np.sort(np.r_[np.flatnonzero(supplied), order[nv:]])
    validation = np.sort(order[:nv])
    cal = calibrate(x, mask, train, ax, supplied)
    if not cal.normal.any():
        return None, False, None
    eng = Engine(cal, ax)
    z, blocks = multiway_blocks(eng)
    if blocks.sum() < 4 or np.unique(ax.chrom[ax.block[blocks]]).size < 2:
        return None, False, None
    cap = min(4, np.count_nonzero(np.isfinite(z).sum(axis=1) >= 2) // 6)
    if cap < 2:
        return None, False, None
    one, two = selection_views(x, mask, validation, ax, gene_to_bin, cal, blocks)
    good = (one.d > 0) & (two.d > 0)
    if good.sum() < 4:
        return None, False, None
    denom = np.array([two.d[good].sum(), one.d[good].sum()])
    if not np.all(np.isfinite(denom) & (denom > 0)):
        return None, False, None

    def score_fit(fit):
        return np.array([predict_views(one, two, fit, good),
                         predict_views(two, one, fit, good)]) / denom

    greedy, single = eng.discover(return_single=True)
    greedy_score, single_score = score_fit(greedy), score_fit(single)
    del greedy, single
    baseline = np.maximum(greedy_score, score_fit(eng.discover(fixed=True)))
    smaller = np.maximum(score_fit(eng.null()), single_score)
    if not (np.isfinite(baseline).all() and np.isfinite(smaller).all()):
        return None, False, None
    winner = None
    win_key = show_key = None
    win_margin = show_margin = None
    attempted = False
    for k in range(2, cap+1):
        same_size = None
        target = np.maximum(baseline, smaller)
        for start in (0, 1):
            p = multiway_start(z, k, start)
            if p is None:
                continue
            attempted = True
            fit = eng.optimize(neutral(k, len(ax.chrom)), p, strict_size=True)
            del p
            if not supported_multiway(eng, fit, k):
                del fit
                continue
            score = score_fit(fit)
            del fit
            if not np.isfinite(score).all():
                continue
            same_size = score if same_size is None else np.maximum(same_size, score)
            gain = score - target
            key = (float(gain.min()), float(gain.mean()))
            if show_key is None or key > show_key:
                show_key, show_margin = key, gain
            if key[0] > MULTIWAY_GAIN and (win_key is None or key > win_key):
                winner, win_key, win_margin = (k, start), key, gain
        if same_size is not None:
            smaller = np.maximum(smaller, same_size)
    return winner, attempted, win_margin if winner is not None else show_margin


def wgd_refit(engine, x, mask, gene_to_bin, supplied):
    rows = np.flatnonzero((engine.obs.d > 0) & ~supplied)
    eligible = len(rows)
    usable = bool(supplied.any() and engine.cal.normal.any())
    winner, attempted, margin = None, False, None
    if usable and eligible >= 16 and len(engine.obs.d) * len(engine.ax.chrom) <= 12_000_000:
        winner, attempted, margin = select_multiway(x, mask, engine.ax, gene_to_bin, supplied, rows)
    diagnostic('branch_coverage', 12, eligible=int(usable), selected=int(attempted))
    fit = None
    if winner is not None:
        k, start = winner
        z, _ = multiway_blocks(engine)
        p = multiway_start(z, k, start)
        del z
        if p is not None:
            proposal = engine.optimize(neutral(k, len(engine.ax.chrom)), p, strict_size=True)
            if supported_multiway(engine, proposal, k):
                fit = proposal
    diagnostic('branch_applied', 12, selected=int(fit is not None), entries=eligible if fit is not None else 0)
    return fit, rows, margin


def aligned_label_changes(before, after):
    from scipy.optimize import linear_sum_assignment

    both = (before >= 0) & (after >= 0)
    changed_status = np.count_nonzero((before >= 0) != (after >= 0))
    if not both.any():
        return changed_status
    _, i = np.unique(before[both], return_inverse=True)
    _, j = np.unique(after[both], return_inverse=True)
    overlap = np.zeros((i.max()+1, j.max()+1), dtype=np.int64)
    np.add.at(overlap, (i, j), 1)
    a, b = linear_sum_assignment(-overlap)
    return changed_status + int(both.sum() - overlap[a, b].sum())


def infer(cal, ax, archive, arm, raw=None):
    engine = Engine(cal,ax)
    active = cal.obs.d > 0
    rn = int(cal.normal.sum())
    diagnostic('branch_coverage', 0, selected=rn, eligible=active.sum())
    diagnostic('intervention', 0, selected=rn, eligible=active.sum(),
               changed=np.count_nonzero((archive['reference_mask'] & active) != cal.normal))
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
    del comparator, rna
    selected = changed = 0
    margin = None
    if raw is not None:
        replacement, rows, margin = wgd_refit(engine, *raw)
        eligible = len(rows)
        if replacement is not None:
            new_labels, new_emitted = labels_for(engine,replacement)
            changed = aligned_label_changes(labels[rows], new_labels[rows])
            fit, labels, emitted = replacement, new_labels, new_emitted
            selected = eligible
    else:
        eligible = np.count_nonzero(active & ~archive['reference_mask'])
        diagnostic('branch_coverage', 12, eligible=0, selected=0)
        diagnostic('branch_applied', 12, selected=0, entries=0)
    extra = {} if margin is None else dict(statistic_min=margin.min(),
                                           statistic_median=np.median(margin), statistic_max=margin.max())
    diagnostic('intervention', 12, eligible=eligible, selected=selected, changed=changed,
               threshold=MULTIWAY_GAIN, **extra)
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
        out = infer(cal,ax,archive,args.arm,raw=(x,mask,mapping,supplied))
        del cal, x, mask
    with open(args.output,'wb') as dest:
        np.savez_compressed(dest,relative_cna=out[0],callable_mask=out[1],clone_labels=out[2],
                            wgd_clone_ids=out[3],wgd_score=out[4],normal_reference_mask=out[5])


if __name__ == '__main__':
    main()
