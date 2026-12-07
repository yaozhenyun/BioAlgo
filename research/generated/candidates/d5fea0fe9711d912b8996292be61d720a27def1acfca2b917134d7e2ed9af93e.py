"""Soft pooled relative CNA followed by a separate clone-history comparison."""
import argparse
from dataclasses import dataclass
import json
import math
import os
import sys

# Bound the BLAS pools before importing NumPy/SciPy in the standalone process.
for _variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[_variable] = '2'

import numpy as np
from scipy.special import expit, logsumexp, xlogy
from scipy.sparse import csr_matrix

A = np.array([0.25, 0.65, 1.0], dtype=np.float64)
ROW = 64
BIN = 2048
GENE_ROW = 8
MARGIN = 0.0001


def blocks(n, size):
    for lo in range(0, n, size):
        yield slice(lo, min(n, lo + size))


def runs(values):
    if values.size:
        cuts = np.r_[0, np.flatnonzero(values[1:] != values[:-1]) + 1, values.size]
        yield from zip(cuts[:-1], cuts[1:])


def section_groups(section, rows):
    order = rows[np.argsort(section[rows], kind='stable')]
    for lo, hi in runs(section[order]):
        yield order[lo:hi]


def reserve_rows(section, spot_id, supplied):
    rows = np.flatnonzero(~supplied)
    order = rows[np.lexsort((rows, spot_id[rows], section[rows]))]
    hold = np.zeros(supplied.size, dtype=bool)
    for lo, hi in runs(section[order]):
        hold[order[lo + 4:hi:5]] = True
    return hold


class GeneInput:
    def __init__(self, src):
        self.raw = src['counts']
        self.mask = src['count_mask']
        self.s, self.g = self.raw.shape
        self.chrom = src['bin_chromosomes']
        self.b = src['bin_ids'].size
        gmap = src['gene_to_bin']
        gene_id = src['gene_ids']
        gchr, gs, ge = src['chromosomes'], src['starts'], src['ends']
        bs, be, bc = src['bin_starts'], src['bin_ends'], src['bin_gene_counts']
        if (self.raw.dtype.kind not in 'iu' or self.mask.dtype.kind != 'b'
                or self.mask.shape != self.raw.shape
                or any(z.shape != (self.g,) for z in (gmap, gene_id, gchr, gs, ge))
                or any(z.shape != (self.b,) for z in (self.chrom, bs, be, bc))
                or gmap.dtype.kind not in 'iu' or np.any(gmap < 0) or np.any(gmap >= self.b)):
            raise ValueError('Inconsistent gene/bin axes')
        gmap = gmap.astype(np.intp, copy=False)
        sizes = np.bincount(gmap, minlength=self.b)
        same = self.chrom[:-1] == self.chrom[1:]
        # Start order, not non-overlap of genomic bounding intervals.
        if (np.any(sizes != bc) or np.any(sizes == 0) or np.any(gchr != self.chrom[gmap])
                or np.any(gs > ge) or np.any(bs > be) or np.any(same & (bs[1:] < bs[:-1]))):
            raise ValueError('Inconsistent host mapping or chromosome order')
        self.by_id = np.argsort(gene_id, kind='stable')
        if np.any(gene_id[self.by_id[1:]] == gene_id[self.by_id[:-1]]):
            raise ValueError('Gene identifiers must be unique')
        self.by_bin = self.by_id[np.argsort(gmap[self.by_id], kind='stable')]
        self.offset = np.r_[0, np.cumsum(sizes, dtype=np.int64)[:-1]] if self.b else np.empty(0, dtype=np.intp)

    def aggregate(self):
        y = np.zeros((self.s, self.b), dtype=np.int64)
        m = np.zeros(y.shape, dtype=bool)
        if self.b:
            for j in blocks(self.s, GENE_ROW):
                assayed = self.mask[j, self.by_bin]
                x = self.raw[j, self.by_bin]
                x[~assayed] = 0
                if np.any(x < 0):
                    raise ValueError('Observed counts must be nonnegative')
                y[j] = np.add.reduceat(x, self.offset, axis=1, dtype=np.int64)
                m[j] = np.logical_or.reduceat(assayed, self.offset, axis=1)
        return y, m, y.sum(axis=1, dtype=np.int64)

    def fit_profile(self, rows, depth, prior):
        # prior and returned profile live in opaque-ID order, not input column order.
        if not rows.size:
            return prior
        a = prior.copy()
        for _ in range(2):
            numerator = prior.copy()
            denominator = np.ones(self.g, dtype=np.float64)
            for j in blocks(rows.size, GENE_ROW):
                rr = rows[j]
                ix = np.ix_(rr, self.by_id)
                m = self.mask[ix]
                u = depth[rr] / (m @ a)
                w = np.minimum(1.0, 1000.0 / depth[rr])
                clipped = np.minimum(self.raw[ix], 8.0 * u[:, None] * a + 5.0)
                numerator += np.sum(w[:, None] * np.where(m, clipped, 0.0), axis=0)
                denominator += (w * u) @ m
            a = numerator / denominator
            a /= a.mean(dtype=np.float64)
        return a

    def bin_profile(self, profile):
        raw_order = np.empty(self.g, dtype=np.float64)
        raw_order[self.by_id] = profile
        return raw_order[self.by_bin]

    def mass_block(self, rows, bin_profile):
        if not self.b:
            return np.empty((rows.size, 0), dtype=np.float64)
        m = self.mask[np.ix_(rows, self.by_bin)]
        return np.add.reduceat(np.where(m, bin_profile, 0.0), self.offset, axis=1)

    def mass_matrix(self, profile):
        f = np.empty((self.s, self.b), dtype=np.float32)
        a = self.bin_profile(profile)
        for j in blocks(self.s, GENE_ROW):
            f[j] = self.mass_block(np.arange(j.start, j.stop), a)
        return f


@dataclass
class Axis:
    chromosome: np.ndarray

    def __post_init__(self):
        self.chrom_runs = list(runs(self.chromosome))
        self.links = self.chromosome[:-1] == self.chromosome[1:]
        self.tiles = [(lo, min(lo + 4, end)) for start, end in self.chrom_runs for lo in range(start, end, 4)]
        self.starts = np.array([lo for lo, _ in self.tiles], dtype=np.intp)
        self.side_b = np.zeros(self.chromosome.size, dtype=bool)
        for lo, hi in self.tiles[1::2]:
            self.side_b[lo:hi] = True


def activity(genes, rows, d, y, axis, profile):
    out = np.full((rows.size, 2), np.nan)
    if not axis.tiles:
        return out
    a = genes.bin_profile(profile)
    for j in blocks(rows.size, GENE_ROW):
        rr = rows[j]
        f = genes.mass_block(rr, a)
        e = f * (d[rr] / f.sum(axis=1))[:, None]
        et = np.add.reduceat(e, axis.starts, axis=1)
        diff = np.add.reduceat(y[rr] - e, axis.starts, axis=1)
        variance = np.add.reduceat(e + 0.05 * e * e, axis.starts, axis=1)
        z2 = np.divide(diff * diff, variance, out=np.zeros_like(diff), where=variance > 0)
        for fold in (0, 1):
            ok = et[:, fold::2] >= 5
            count = ok.sum(axis=1)
            sums = np.sum(np.where(ok, np.minimum(z2[:, fold::2], 9.0), 0.0), axis=1)
            np.divide(sums, count, where=count >= 2, out=out[j, fold])
    return out


@dataclass
class Calibration:
    used: np.ndarray
    depth: np.ndarray
    exposure: np.ndarray


def calibrate(genes, y, d, axis, supplied, reserved, audit):
    pilot_rows = np.flatnonzero((d > 0) & ~reserved)
    pilot = genes.fit_profile(pilot_rows, d, np.ones(genes.g, dtype=np.float64))
    used = np.zeros(d.size, dtype=bool)
    screening = 0
    if supplied.any():
        rows = np.flatnonzero(supplied & (d > 0))
        provisional = genes.fit_profile(rows, d, pilot)
        act = activity(genes, rows, d, y, axis, provisional)
        both = np.isfinite(act).all(axis=1)
        screening = int(both.sum())
        keep = np.ones(rows.size, dtype=bool)
        if screening >= 5:
            v = act[both].mean(axis=1)
            med = np.median(v)
            mad = np.median(np.abs(v - med))
            keep[both] = v <= med + 3.0 * max(1.4826 * mad, 0.25)
        used[rows[keep]] = True
    else:
        rows = pilot_rows[d[pilot_rows] >= 30]
        act = activity(genes, rows, d, y, axis, pilot)
        both = np.isfinite(act).all(axis=1)
        act, rows = act[both], rows[both]
        screening = rows.size
        if screening >= 8:
            width = screening // 4
            low = []
            passed = True
            for fold in (0, 1):
                order = np.lexsort((rows, act[:, fold]))
                lo, hi = order[:width], order[-width:]
                gain = np.median(act[hi, 1 - fold]) - np.median(act[lo, 1 - fold])
                audit['reference_fold_margin_' + str(fold)] = gain
                passed &= gain > 0.15
                low.append(rows[lo])
            if passed:
                common = np.intersect1d(low[0], low[1], assume_unique=True)
                if common.size >= 2:
                    used[common] = True
    profile = genes.fit_profile(np.flatnonzero(used), d, pilot)
    audit.update(pilot_rows=pilot_rows.size, reference_screen_rows=screening,
                 supplied_positive=int(np.count_nonzero(supplied & (d > 0))), used_reference=int(used.sum()))
    metric('baseline', 0, reference_count=used.sum(), genes=genes.g, zero_genes=np.count_nonzero(profile == 0),
           **({'median': np.median(profile), 'mad': np.median(np.abs(profile - np.median(profile)))} if profile.size else {}))
    f = genes.mass_matrix(profile)
    # Keep assayed mass F, not depth-scaled E, on reserved rows until selection ends.
    to_exposure(f, d, np.flatnonzero(~reserved))
    return Calibration(used, d, f)


def to_exposure(f, depth, rows):
    for j in blocks(rows.size, ROW):
        rr = rows[j]
        z = f[rr]
        s = z.sum(axis=1, dtype=np.float64)
        scale = np.divide(depth[rr], s, out=np.zeros_like(s), where=s > 0)
        z *= scale[:, None]
        f[rr] = z


def logprior(k, l):
    if k == 0:
        return np.zeros(1)
    p = np.full(1 + k * l, math.log(0.75 / (k * l)))
    p[0] = math.log(0.25)
    return p


def softmax(u):
    return np.exp(u - logsumexp(u, axis=1, keepdims=True))


def unary_objective(q, unary):
    return float(np.sum(q * unary - xlogy(q, q), dtype=np.float64))


def diluted(r):
    return (1.0 + A[None, :, None] * (r[:, None, :] - 1.0)).reshape(3 * r.shape[0], r.shape[1])


@dataclass
class Fit:
    r: np.ndarray
    q: np.ndarray
    v: np.ndarray
    segments: list
    objective: float
    penalty: float
    trace: tuple

    @property
    def k(self):
        return self.r.shape[0]


def null_fit(n, b):
    return Fit(np.empty((0, b), dtype=np.float32), np.ones((n, 1)),
               np.empty((0, b)), [], 0.0, 0.0, ())


class CountPanel:
    def __init__(self, y, exposure, rows, axis, no_shrinkage):
        self.y, self.e, self.rows, self.axis = y, exposure, rows, axis
        self.n, self.b = rows.size, y.shape[1]
        self.discount = 0.0 if no_shrinkage else 0.05
        self.pseudo = 0.0 if no_shrinkage else 4.0

    def work(self, j, b):
        rr = self.rows[j]  # A 1-D row gather with a bin slice keeps [row, bin].
        ee = self.e[rr, b]
        if self.discount:
            v = 1.0 / (1.0 + self.discount * ee)
            return self.y[rr, b].astype(np.float32) * v, ee * v
        return self.y[rr, b].astype(np.float32), ee

    def unary(self, r):
        k = r.shape[0]
        out = np.broadcast_to(logprior(k, 3), (self.n, 1 + 3 * k)).copy()
        if k:
            for b in blocks(self.b, BIN):
                u = diluted(r[:, b]).astype(np.float32)
                lu, delta = np.log(u), u - 1.0
                for j in blocks(self.n, ROW):
                    yy, ee = self.work(j, b)
                    out[j, 1:] += yy @ lu.T
                    out[j, 1:] -= ee @ delta.T
        return out

    def pool(self, q, r, mode):
        k = r.shape[0]
        u_pool = np.zeros((k, self.b), dtype=np.float64)
        v_pool = np.zeros_like(u_pool)
        if not k:
            return u_pool, v_pool
        if mode == 'hard':
            joint = q.argmax(axis=1)
            w = (joint[:, None] == np.arange(1, 1 + 3 * k)).astype(np.float32)
        else:
            w = np.ascontiguousarray(q[:, 1:], dtype=np.float32)
        for b in blocks(self.b, BIN):
            sy = np.zeros((3 * k, b.stop - b.start))
            se = np.zeros_like(sy)
            for j in blocks(self.n, ROW):
                yy, ee = self.work(j, b)
                sy += w[j].T @ yy
                se += w[j].T @ ee
            fraction = (A[None, :, None] * r[:, None, b]) / diluted(r[:, b]).reshape(k, 3, -1)
            u_pool[:, b] = (fraction * sy.reshape(k, 3, -1)).sum(axis=1)
            v_pool[:, b] = (A[None, :, None] * se.reshape(k, 3, -1)).sum(axis=1)
        return u_pool, v_pool

    def support(self, q, k, mode):
        out = np.zeros((k, self.b))
        if not k:
            return out
        if mode == 'hard':
            joint = q.argmax(axis=1)
            z = (joint[:, None] == np.arange(1, 1 + 3 * k)).reshape(self.n, k, 3) @ A
        else:
            z = q[:, 1:].reshape(self.n, k, 3) @ A
        z = z.astype(np.float32)
        for b in blocks(self.b, BIN):
            for j in blocks(self.n, ROW):
                rr = self.rows[j]
                ee = self.e[rr, b]  # [row, bin] for the clone-by-row support product.
                if self.discount:
                    ee = ee / (1.0 + self.discount * ee)
                out[:, b] += z[j].T @ ee
        return out


def segments_from_pool(u, v, axis, pseudo):
    k, b = v.shape
    r = np.ones((k, b), dtype=np.float32)
    segs = []
    penalty = 0.0
    for c in range(k):
        cover = []
        # Prefix sums are local to each supported chromosome run.
        for start, end in axis.chrom_runs:
            supported = v[c, start:end] > 0
            cuts = np.flatnonzero(np.diff(np.r_[False, supported, False]))
            for aa, zz in zip(cuts[::2], cuts[1::2]):
                lo, hi = int(start + aa), int(start + zz)
                cp = np.r_[0.0, np.cumsum(u[c, lo:hi], dtype=np.float64)]
                ep = np.r_[0.0, np.cumsum(v[c, lo:hi], dtype=np.float64)]

                def tree(i, j):
                    cc = max(0.0, cp[j] - cp[i]) + pseudo
                    ee = max(0.0, ep[j] - ep[i]) + pseudo
                    ratio = min(4.0, max(0.25, cc / ee)) if ee > 0 else 1.0
                    val = cc * math.log(ratio) - ee * (ratio - 1.0)
                    if j - i > 1:
                        mid = (i + j) // 2
                        left, lc = tree(i, mid)
                        right, rc = tree(mid, j)
                        if left + right - 6.0 > val:
                            return left + right - 6.0, (lc, rc)
                    return val, (i, j, ratio)

                _, node = tree(0, hi - lo)
                before = len(cover)
                stack = [node]
                while stack:
                    item = stack.pop()
                    if len(item) == 3:
                        i, j, ratio = item
                        cover.append((lo + i, lo + j))
                        r[c, lo + i:lo + j] = ratio
                        rr = float(r[c, lo + i])
                        penalty += pseudo * (rr - 1.0 - math.log(rr))
                    else:
                        stack.append(item[1])
                        stack.append(item[0])
                penalty += 6.0 * (len(cover) - before - 1)
        segs.append(cover)
    return r, segs, penalty


def group_mass(q, k, l=3):
    return q[:, 1:].reshape(q.shape[0], k, l).sum(axis=2)


def spatial_objective(q, unary, graph, k):
    val = unary_objective(q, unary)
    if graph is not None:
        mass = group_mass(q, k)
        val += 0.5 * np.sum(mass * (graph @ mass), dtype=np.float64)
    return float(val)


def update_q(unary, old, graph, k):
    if graph is None:
        return softmax(unary)
    score = unary.copy()
    message = graph @ group_mass(old, k)
    score[:, 1:].reshape(score.shape[0], k, 3)[:] += message[:, :, None]
    return (old + softmax(score)) * 0.5


def stopping(new, old):
    return new - old < 1e-5 * max(1.0, abs(old))


def fit_counts(panel, r, q, mode, graph=None, warm=None):
    k = r.shape[0]
    trace = []
    current = None
    if warm is not None:
        # The fallback is a full-panel RNA assignment to a fitted, not seed, template.
        un = panel.unary(r)
        q = softmax(un)
        val = spatial_objective(q, un, graph, k) - warm.penalty
        current = Fit(r, q, warm.v, warm.segments, val, warm.penalty, ())
    for _ in range(4):
        frozen = mode == 'frozen' and current is not None
        if frozen:
            rr, segs, pen = current.r, current.segments, current.penalty
        else:
            u, v = panel.pool(q, r, mode)
            rr, segs, pen = segments_from_pool(u, v, panel.axis, panel.pseudo)
        un = panel.unary(rr)
        qq = update_q(un, q, graph, k)
        val = spatial_objective(qq, un, graph, k) - pen
        if not math.isfinite(val) or (current is not None and val < current.objective):
            break
        old = current
        trace.append(val)
        current = Fit(rr, qq, None, segs, val, pen, tuple(trace))
        r, q = rr, qq
        if old is not None and stopping(val, old.objective):
            break
    if current is not None:
        current.v = panel.support(current.q, k, mode)
    return current


def component_support(fit, l=3):
    valid = group_mass(fit.q, fit.k, l).sum(axis=0) >= 2.0
    for k, cover in enumerate(fit.segments):
        # A segment cannot qualify across bins with zero refreshed exposure.
        valid[k] &= any(hi - lo >= 2 and abs(math.log2(float(fit.r[k, lo]))) >= 0.25
                        and np.all(fit.v[k, lo:hi] > 0)
                        and fit.v[k, lo:hi].sum() >= 30.0 for lo, hi in cover)
    return valid


def tile_scores(panel):
    out = np.full((panel.n, len(panel.axis.tiles)), np.nan, dtype=np.float32)
    if panel.axis.tiles:
        for j in blocks(panel.n, ROW):
            rr = panel.rows[j]
            y = np.add.reduceat(panel.y[rr], panel.axis.starts, axis=1, dtype=np.int64)
            e = np.add.reduceat(panel.e[rr], panel.axis.starts, axis=1, dtype=np.float64)
            score = np.log2((y + 4.0) / (e + 4.0))
            out[j] = np.where(e >= 5.0, score, np.nan)
    return out


def starts(x, l):
    for direction in (0, 1, -1):
        if direction == 0:
            mass = np.full(x.shape[0], 0.75)
        else:
            peak = np.full(x.shape[0], -np.inf)
            for b in blocks(x.shape[1], BIN):
                v = direction * x[:, b]
                peak = np.maximum(peak, np.max(np.where(np.isfinite(v), v, -np.inf), axis=1))
            ok = np.isfinite(peak)
            mass = np.full(x.shape[0], 0.45)
            if ok.any():
                cutoff = np.quantile(peak[ok], 0.75, method='linear')
                mass[ok & (peak >= cutoff)] = 0.9
        q = np.empty((x.shape[0], 1 + l))
        q[:, 0] = 1.0 - mass
        q[:, 1:] = mass[:, None] / l
        yield q


def weighted_quantiles(values, weights):
    order = np.argsort(values, kind='stable')
    cw = np.cumsum(weights[order], dtype=np.float64)
    return values[order[np.searchsorted(cw, cw[-1] * np.array([0.25, 0.5, 0.75]))]]


def split_trials(fit, x, l):
    mass = group_mass(fit.q, fit.k, l)
    best = []
    for t in range(x.shape[1]):
        s = x[:, t]
        observed = np.isfinite(s)
        for k in range(fit.k):
            w = mass[:, k]
            ok = observed & (w > 0)
            if np.count_nonzero(ok) >= 4 and w[ok].sum() >= 2.0:
                q1, q2, q3 = weighted_quantiles(s[ok], w[ok])
                best.append((float(q1 - q3), t, k, float(q2)))
                best.sort()
                del best[2:]
    for _, t, k, median in best:
        s = x[:, t]
        frac = np.where(np.isfinite(s), np.where(s > median, 0.85, 0.15), 0.5)
        sl = slice(1 + k * l, 1 + (k + 1) * l)
        q = np.concatenate((fit.q, fit.q[:, sl] * frac[:, None]), axis=1)
        q[:, sl] *= 1.0 - frac[:, None]
        yield np.concatenate((fit.r, fit.r[k:k + 1]), axis=0), q


def merge_trial(fit, l):
    pairs = []
    for i in range(fit.k):
        for j in range(i + 1, fit.k):
            ok = (fit.v[i] >= 5.0) & (fit.v[j] >= 5.0)
            if ok.any():
                d = np.log2(fit.r[i, ok].astype(np.float64)) - np.log2(fit.r[j, ok].astype(np.float64))
                pairs.append((float(np.sqrt(np.mean(d * d))), i, j))
    if not pairs:
        return None
    _, i, j = min(pairs)
    remain = np.arange(fit.k) != j
    r = fit.r[remain]
    r[i] = (fit.r[i] + fit.r[j]) / 2.0
    groups = fit.q[:, 1:].reshape(fit.q.shape[0], fit.k, l)[:, remain, :]
    groups[:, i] += fit.q[:, 1 + j * l:1 + (j + 1) * l]
    q = np.column_stack((fit.q[:, 0], groups.reshape(fit.q.shape[0], -1)))
    return r, q


class Validation:
    def __init__(self, y, mass, axis, reserved, used):
        self.y, self.f = y, mass
        self.side = axis.side_b
        keep = []
        for rr in blocks(y.shape[0], ROW):
            rows = np.flatnonzero(reserved[rr] & ~used[rr]) + rr.start
            if rows.size:
                yy = y[rows]
                left = np.sum(yy, axis=1, where=~self.side, dtype=np.int64)
                right = np.sum(yy, axis=1, where=self.side, dtype=np.int64)
                keep.extend(rows[(left > 0) & (right > 0)])
        self.rows = np.asarray(keep, dtype=np.intp)

    def score(self, r):
        if not self.rows.size:
            return None
        k, bsize = r.shape
        prior = logprior(k, 3)
        nstate = prior.size
        total = 0.0
        for j in blocks(self.rows.size, ROW):
            rr = self.rows[j]  # Keep bin axis 1 when applying the fold mask.
            norm = np.zeros((2, rr.size, nstate))
            events = np.zeros_like(norm)
            depth = np.zeros((2, rr.size), dtype=np.int64)
            common_b = np.zeros(rr.size)
            for b in blocks(bsize, BIN):
                u = np.vstack((np.ones((1, b.stop - b.start)), diluted(r[:, b])))
                lu = np.log(u)
                f, y = self.f[rr, b].astype(np.float64), self.y[rr, b]
                for fold, mask in enumerate((~self.side[b], self.side[b])):
                    if mask.any():
                        z, m = y[:, mask], f[:, mask]
                        norm[fold] += m @ u[:, mask].T
                        events[fold] += z @ lu[:, mask].T
                        depth[fold] += z.sum(axis=1, dtype=np.int64)
                        if fold == 1:
                            ln_m = np.log(m, out=np.zeros_like(m), where=m > 0)
                            common_b += np.sum(z * ln_m, axis=1)
            conditional = events - depth[:, :, None] * np.log(norm)
            a = prior + conditional[0]
            a -= logsumexp(a, axis=1, keepdims=True)
            total += np.sum((logsumexp(a + conditional[1], axis=1) + common_b) / depth[1])
        return float(total / self.rows.size)


def gaussian_assignment(x, centers):
    k = centers.shape[0]
    unary = np.broadcast_to(logprior(k, 1), (x.shape[0], 1 + k)).copy()
    for k0 in range(k):
        for j in blocks(x.shape[0], ROW):
            accum = np.zeros(j.stop - j.start)
            used = np.zeros(accum.size, dtype=np.int64)
            for b in blocks(x.shape[1], BIN):
                z, c = x[j, b].astype(np.float64), centers[k0, b]
                ok = np.isfinite(z) & np.isfinite(c)
                # Relative Gaussian score versus zero, on the same intersection.
                accum += np.sum(np.where(ok, (2.0 * z * c - c * c) / 0.5, 0.0), axis=1)
                used += ok.sum(axis=1)
            unary[j, k0 + 1] += np.divide(accum, used, out=np.zeros_like(accum), where=used > 0)
    return softmax(unary), unary


def fixed_fit(panel, x, seed, pooled_blocks=None):
    k, t = seed.shape[1] - 1, x.shape[1]
    q = seed
    trace = []
    for _ in range(4):
        centers = np.full((k, t), np.nan)
        for b in blocks(t, BIN):
            counts = np.zeros((k, b.stop - b.start))
            sums = np.zeros_like(counts)
            for j in blocks(panel.n, ROW):
                z = x[j, b]
                ok = np.isfinite(z)
                counts += q[j, 1:].T @ ok
                sums += q[j, 1:].T @ np.where(ok, z, 0.0)
            np.divide(sums, counts, where=counts > 0, out=centers[:, b])
        qq, unary = gaussian_assignment(x, centers)
        val = unary_objective(qq, unary)
        if not math.isfinite(val) or (trace and val < trace[-1]):
            break
        q = qq
        stop = bool(trace and stopping(val, trace[-1]))
        trace.append(val)
        if stop:
            break
    if not trace:
        return None
    r = np.ones((k, panel.b), dtype=np.float32)
    v = np.zeros((k, panel.b))
    p = np.zeros_like(v)
    cover = [[] for _ in range(k)]
    # Pool once, after the fixed-feature memberships have been computed.
    block_count = 0
    for j in blocks(panel.n, ROW):
        rr = panel.rows[j]
        for b in blocks(panel.b, BIN):
            ti = np.searchsorted(panel.axis.starts, np.arange(b.start, b.stop), side='right') - 1
            eligible = np.isfinite(x[j, ti])
            v[:, b] += q[j, 1:].T @ np.where(eligible, panel.e[rr, b], 0.0)
            p[:, b] += q[j, 1:].T @ np.where(eligible, panel.y[rr, b], 0)
            block_count += 1
    if pooled_blocks is not None:
        pooled_blocks.append(block_count)
    for t0, (lo, hi) in enumerate(panel.axis.tiles):
        del t0
        for c in range(k):
            ratio = float(np.clip((p[c, lo:hi].sum() + 4.0) / (v[c, lo:hi].sum() + 4.0), 0.25, 4.0))
            cuts = np.flatnonzero(np.diff(np.r_[False, v[c, lo:hi] > 0, False]))
            for start, end in zip(cuts[::2], cuts[1::2]):
                r[c, lo + start:lo + end] = ratio
                cover[c].append((int(lo + start), int(lo + end)))
    return Fit(r, q, v, cover, trace[-1], 0.0, tuple(trace))


def select_models(panel, x, valid, audit, fixed, mode):
    key = 'fixed_' if fixed else 'rna_'
    l = 1 if fixed else 3
    fits = admissible = comparisons = tried_splits = accepts = 0
    current = null_fit(panel.n, panel.b)
    score = valid.score(current.r)
    comparisons += int(score is not None)
    null_score = score
    best_one = None
    split_margin = None
    pooled_blocks = []

    def trial(r, q):
        nonlocal fits, admissible, comparisons
        fits += 1
        tag = key + 'trial_' + str(fits)
        f = fixed_fit(panel, x, q, pooled_blocks) if fixed else fit_counts(panel, r, q, mode)
        ok = f is not None and bool(component_support(f, l).all())
        audit[tag + '_fitted'] = f is not None
        audit[tag + '_admissible'] = ok
        if f is not None:
            audit[tag + '_loss'] = -f.objective
            for j, value in enumerate(f.trace, 1):
                audit[tag + '_objective_' + str(j)] = value
        if not ok:
            return None, None
        admissible += 1
        s = valid.score(f.r)
        comparisons += int(s is not None)
        if s is not None:
            audit[tag + '_validation'] = s
        return f, s

    if panel.n and panel.b:
        best, best_value = None, -np.inf
        for q in starts(x, l):
            f, s = trial(np.ones((1, panel.b), dtype=np.float32), q)
            if f is not None:
                value = f.objective if s is None else s
                if value > best_value:
                    best, best_value, best_one = f, value, s
        # The same strict predictive margin applies to K=0 -> 1.
        if best is not None and ((score is None and best_value > math.log1p(panel.n))
                                 or (score is not None and best_value > score + MARGIN)):
            current = best
            if score is not None:
                score = best_value
        if score is not None:
            while 0 < current.k < 4:
                winner, win_score = None, score + MARGIN
                # At most two proposals, both compared to the unchanged parent.
                for r, q in split_trials(current, x, l):
                    tried_splits += 1
                    f, s = trial(r, q)
                    if f is not None and s > win_score:
                        winner, win_score = f, s
                if winner is None:
                    break
                if split_margin is None:
                    split_margin = win_score - score
                current, score = winner, win_score
                accepts += 1
            if current.k > 1:
                proposal = merge_trial(current, l)
                if proposal is not None:
                    f, s = trial(*proposal)
                    if f is not None and s >= score - MARGIN:
                        current, score = f, s
    audit.update({key + 'attempts': fits, key + 'admissible': admissible,
                  key + 'fits_scored_including_null': comparisons, key + 'eligible_splits_tried': tried_splits,
                  key + 'accepted_splits': accepts, key + 'selected_k': current.k,
                  key + 'null_validation': null_score, key + 'best_one_validation': best_one,
                  key + 'selected_validation': score, key + 'first_split_margin': split_margin})
    if fixed:
        audit['fixed_pool_blocks'] = sum(pooled_blocks)
    return current, score


def stain_texture(od):
    feat = []
    for z in (od, od[12:36, 12:36]):
        dx, dy = np.abs(np.diff(z, axis=1)), np.abs(np.diff(z, axis=0))
        edges = dx.shape[0] * dx.shape[1] + dy.shape[0] * dy.shape[1]
        feat.extend((z.mean(axis=(0, 1)), z.std(axis=(0, 1)),
                     (dx.sum(axis=(0, 1)) + dy.sum(axis=(0, 1))) / edges))
    return np.concatenate(feat).astype(np.float32)


def network_patch(crop):
    at = (np.arange(96, dtype=np.float32) + 0.5) / 2.0 - 0.5
    left = np.floor(at).astype(np.intp)
    w = at - left.astype(np.float32)
    lo, hi = np.clip(left, 0, 47), np.clip(left + 1, 0, 47)
    z = crop.astype(np.float32)
    z = z[:, lo] * (1.0 - w[None, :, None]) + z[:, hi] * w[None, :, None]
    z = z[lo] * (1.0 - w[:, None, None]) + z[hi] * w[:, None, None]
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    sd = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    return ((z / 255.0 - mean) / sd).transpose(2, 0, 1)


def encoder():
    sys.path.insert(0, '/opt/bioalgo-vision/site')
    import onnxruntime as ort
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 2
    opt.inter_op_num_threads = 1
    return ort.InferenceSession('/opt/bioalgo-vision/resnet18-v1-7-pooled.onnx',
                                sess_options=opt, providers=['CPUExecutionProvider'])


def image_features(src, section, mode):
    n = section.size
    z = [None] * n
    patch = np.zeros(n, dtype=bool)
    if mode == 'withheld' or not bool(src['image_available']):
        return z, patch
    rgb = src['image_rgb']
    if not rgb.size:
        return z, patch
    xy, mask = src['image_coordinates'], src['image_mask']
    if (rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8
            or xy.shape != (n, 2) or mask.shape != (n,) or mask.dtype.kind != 'b'):
        raise ValueError('Invalid image axes')
    session = None
    batch = []
    ids = []

    def record(i, a):
        if np.isfinite(a).all():
            norm = np.linalg.norm(a.astype(np.float64))
            if norm > 0:
                z[i] = (a / norm).astype(np.float32)

    def flush():
        nonlocal session
        if not ids:
            return
        if session is None:
            session = encoder()
        batch_array = np.stack(batch).astype(np.float32, copy=False)
        out = np.asarray(session.run(None, {session.get_inputs()[0].name: batch_array})[0])
        if out.size != len(ids) * 512 or out.shape[0] != len(ids):
            raise ValueError('Unexpected pooled encoder output')
        for i, a in zip(ids, out.reshape(-1, 512)):
            record(i, a)
        ids.clear()
        batch.clear()

    # Eligibility is independent of coordinate validity and observed RNA depth.
    for i in np.flatnonzero(mask & np.isfinite(xy).all(axis=1)):
        x, y = (math.floor(float(t) + 0.5) for t in xy[i])
        if x < 24 or y < 24 or x + 24 > rgb.shape[1] or y + 24 > rgb.shape[0]:
            continue
        crop = rgb[y - 24:y + 24, x - 24:x + 24]
        od = -np.log((crop.astype(np.float32) + 1.0) / 256.0)
        if np.count_nonzero(od.mean(axis=2) > 0.15) < 0.1 * 2304:
            continue
        patch[i] = True
        if mode == 'stain':
            record(i, stain_texture(od))
        else:
            ids.append(i)
            batch.append(network_patch(crop))
            if len(ids) == 16:
                flush()
    flush()
    if mode == 'shuffled':
        have = np.fromiter((vec is not None for vec in z), dtype=bool, count=n)
        for rr in section_groups(section, np.flatnonzero(have)):
            if rr.size > 1:
                shifted = [z[i] for i in np.roll(rr, 1)]
                for i, vec in zip(rr, shifted):
                    z[i] = vec
    return z, patch


def graphs(rows, coords, section, valid, z, audit):
    from_parts, to_parts, space_parts = [], [], []
    xy = coords[rows].astype(np.float64, copy=False)
    sec = section[rows]
    eligible = np.flatnonzero(valid[rows] & np.isfinite(xy).all(axis=1))
    for rr in section_groups(sec, eligible):
        x, y = xy[rr, 0], xy[rr, 1]
        pieces = []
        for order in (np.lexsort((rr, y, x)), np.lexsort((rr, x, y))):
            ordered = rr[order]
            for shift in (1, 2):
                if ordered.size > shift:
                    a, b = ordered[:-shift], ordered[shift:]
                    pieces.append(np.column_stack((np.minimum(a, b), np.maximum(a, b))))
        if pieces:
            i, j = np.unique(np.concatenate(pieces, axis=0), axis=0).T
            # A common power-of-two coordinate scale avoids overflow at extreme finite inputs.
            largest = max(float(np.max(np.abs(x))), float(np.max(np.abs(y))))
            power = 0 if largest < 1e150 else math.frexp(largest)[1]
            diff = np.ldexp(xy[i], -power) - np.ldexp(xy[j], -power)
            dist = np.hypot(diff[:, 0], diff[:, 1])
            positive = dist[dist > 0]
            length = np.median(positive) if positive.size else 1.0
            with np.errstate(over='ignore'):
                weight = 1.0 / (1.0 + (dist / length) ** 2)
            from_parts.append(i)
            to_parts.append(j)
            space_parts.append(weight)
    edges = sum(v.size for v in from_parts)
    audit.update(graph_rows=eligible.size, nominated_edges=edges, image_edge_pairs=0, image_changed_edges=0)
    if not edges:
        metric('intervention', 1, eligible=0, selected=0, changed=0)
        metric('intervention', 2, eligible=0, selected=0, changed=0)
        return None, None, 0
    i, j, s = np.concatenate(from_parts), np.concatenate(to_parts), np.concatenate(space_parts)
    f = np.ones(edges)
    pairs = 0
    for e, (left, right) in enumerate(zip(i, j)):
        a, b = z[rows[left]], z[rows[right]]
        if a is not None and b is not None:
            delta = a - b
            f[e] = np.clip(1.0 - 0.1875 * float(delta @ delta), 0.25, 1.0)
            pairs += 1
    v = s * f
    changed = int(np.count_nonzero(v != s))
    audit.update(image_edge_pairs=pairs, image_changed_edges=changed)
    metric('intervention', 1, eligible=edges, selected=np.count_nonzero(s), changed=np.count_nonzero(s),
           mean_absolute_change=np.mean(s))
    metric('intervention', 2, eligible=edges, selected=pairs, changed=changed,
           mean_absolute_change=np.mean(s - v))
    ij = (np.r_[i, j], np.r_[j, i])
    shape = (rows.size, rows.size)
    g0 = csr_matrix((0.25 * np.r_[s, s], ij), shape=shape)
    g = csr_matrix((0.25 * np.r_[v, v], ij), shape=shape) if changed else g0
    return g, g0, changed


def coordinate_groups(coords, section, valid, k):
    """Observation-only geometry control; not used by the predictor or saved."""
    out = np.full(section.size, -1, dtype=np.int32)
    if k:
        for rr in section_groups(section, np.flatnonzero(valid & np.isfinite(coords).all(axis=1))):
            order = rr[np.lexsort((rr, coords[rr, 1], coords[rr, 0]))]
            for c, block in enumerate(np.array_split(order, min(k, rr.size))):
                out[block] = c
    return out


def hard_labels(fit):
    out = np.full(fit.q.shape[0], -1, dtype=np.int32)
    if not fit.k:
        return out
    lq = fit.q[:, 1:].reshape(-1, fit.k, 3)
    g = lq.sum(axis=2)
    row = np.arange(g.shape[0])
    ids = np.argmax(g, axis=1)
    p = g[row, ids]
    primary = lq[row, ids] @ A
    g[row, ids] = 0.0
    runner = np.maximum(np.max(g, axis=1), fit.q[:, 0])
    ok = (p >= 0.55) & (p - runner >= 0.15) & (primary >= 0.5 * p)
    out[ok] = ids[ok]
    return out


def final_model(panel, selected, graph, mode, audit, prefix):
    f = null_fit(panel.n, panel.b)
    if selected.k:
        f = fit_counts(panel, selected.r, None, mode, graph=graph, warm=selected)
        for j, value in enumerate(f.trace, 1):
            audit[prefix + 'refit_objective_' + str(j)] = value
    initial = hard_labels(f)
    audit[prefix + 'confidence_eligible_labels'] = np.count_nonzero(initial >= 0)
    for _ in range(4):
        if not f.k:
            break
        labels = hard_labels(f)
        sizes = np.bincount(labels[labels >= 0], minlength=f.k)
        keep = (sizes >= 2) & component_support(f)
        if keep.all():
            break
        if not keep.any():
            f = null_fit(panel.n, panel.b)
            break
        r = f.r[keep]
        q = np.column_stack((f.q[:, 0], f.q[:, 1:].reshape(panel.n, f.k, 3)[:, keep, :].reshape(panel.n, -1)))
        den = q.sum(axis=1, keepdims=True)
        np.divide(q, den, where=den > 0, out=q)
        q[den[:, 0] == 0, 0] = 1.0
        segs = [seg for seg, yes in zip(f.segments, keep) if yes]
        k = int(keep.sum())
        un = panel.unary(r)
        proposal = update_q(un, q, graph, k)
        if graph is None or spatial_objective(proposal, un, graph, k) >= spatial_objective(q, un, graph, k):
            q = proposal
        f = Fit(r, q, panel.support(q, k, mode), segs, spatial_objective(q, un, graph, k), 0.0, ())
    labels = hard_labels(f)
    if f.k:
        first = np.full(f.k, panel.n, dtype=np.intp)
        ok = labels >= 0
        np.minimum.at(first, labels[ok], np.flatnonzero(ok))
        order = np.argsort(first, kind='stable')
        inverse = np.argsort(order)
        labels[ok] = inverse[labels[ok]]
        q = np.column_stack((f.q[:, 0], f.q[:, 1:].reshape(panel.n, f.k, 3)[:, order, :].reshape(panel.n, -1)))
        f = Fit(f.r[order], q, f.v[order], [f.segments[i] for i in order], f.objective, f.penalty, f.trace)
    audit[prefix + 'retained_groups'] = f.k
    audit[prefix + 'hard_labels'] = np.count_nonzero(labels >= 0)
    return f, labels


def histories(x, var):
    scale = np.arange(1.5, 6.01, 0.25)
    means = np.log2(np.arange(1, 9)[None, :] / scale[:, None])
    sq = (x[:, None, None] - means[None, :, :]) ** 2 / var[:, None, None]
    gain = np.array([0.03, 0.14, 0.66, 0.14, 0.03])
    p1 = np.zeros(8)
    for start, weight in enumerate((0.12, 0.76, 0.12), 1):
        for d, prob in enumerate(gain, -2):
            c = 2 * start + d
            if 1 <= c <= 8:
                p1[c - 1] += weight * prob
    p1 = 0.98 * p1 / p1.sum() + 0.02 / 8.0
    p0 = np.array([0.14, 0.64, 0.16, 0.04, 0.01, 0.005, 0.003, 0.002])
    logz, error = [], []
    for prior, center, sd, core in ((p0, 2.0, 0.5, slice(0, 3)), (p1, 4.0, 0.85, slice(1, 6))):
        lp = -0.5 * ((scale - center) / sd) ** 2
        lp -= logsumexp(lp)
        emission = logsumexp(-0.5 * sq + np.log(prior)[None, None, :], axis=2)
        # The per-segment Gaussian normalizer is identical in the two histories.
        logz.append(logsumexp(lp + emission.sum(axis=0)))
        error.append(sq[:, :, core].min(axis=2).mean(axis=0).min())
    e0, e1 = error
    constrained = min(error) > 4.0 or (max(error) <= 1.0 and abs(e1 - e0) <= 0.25)
    return float(logz[1] - logz[0]), bool(constrained)


def normal_stats(calib, mask):
    b = mask.shape[1]
    assayed = np.zeros(b, dtype=np.int64)
    exposure = np.zeros(b)
    rr = np.flatnonzero(calib.used)
    for j in blocks(rr.size, ROW):
        for sl in blocks(b, BIN):
            ids = rr[j]
            assayed[sl] += mask[ids, sl].sum(axis=0)
            exposure[sl] += calib.exposure[ids, sl].sum(axis=0, dtype=np.float64)
    return assayed, exposure


def wgd_scores(fit, labels, panel, calib, mask, mode, audit):
    out = np.full(fit.k, np.nan)
    represented_fallback = constrained_n = core_eligible = changed = qualified_segments = 0
    member_pool_blocks = 0
    amount = 0.0
    if fit.k and np.count_nonzero(calib.used) >= 2:
        normal_count, normal_e = normal_stats(calib, mask)
        for c, cover in enumerate(fit.segments):
            ii = np.flatnonzero(labels == c)
            ids = panel.rows[ii]
            q = fit.q[ii, 1 + 3 * c:1 + 3 * (c + 1)]
            cond = q / q.sum(axis=1, keepdims=True)
            var_a = np.maximum(cond @ (A ** 2) - (cond @ A) ** 2, 0.0)
            second = q @ (A ** 2)
            b = panel.b
            member_count = np.zeros(b, dtype=np.int64)
            tumor, weighted_var = np.zeros(b), np.zeros(b)
            for sl in blocks(b, BIN):
                for j in blocks(ids.size, ROW):
                    rr = ids[j]
                    e = calib.exposure[rr, sl].astype(np.float64)
                    ve = e / (1.0 + panel.discount * e)
                    tumor[sl] += second[j] @ ve
                    weighted_var[sl] += (second[j] * var_a[j]) @ ve
                    member_count[sl] += mask[rr, sl].sum(axis=0)
                    member_pool_blocks += 1
            logs = np.log2(fit.r[c].astype(np.float64))
            pos = fit.v[c] > 0
            energy = float(np.sum(logs[pos] ** 2))
            retained = 0.0
            x, var, chrom = [], [], []
            eligible = (normal_count >= 2) & (member_count >= 2) & pos
            for lo, hi in cover:
                sel = eligible[lo:hi]
                p = tumor[lo:hi][sel].sum()
                n = normal_e[lo:hi][sel].sum()
                if p < 10.0 or n < 10.0:
                    continue
                v = 0.08 ** 2 + (1.0 / p + 1.0 / n) / math.log(2.0) ** 2
                v += 0.10 ** 2 * weighted_var[lo:hi][sel].sum() / p
                x.append(logs[lo])
                var.append(v)
                chrom.append(panel.axis.chromosome[lo])
                retained += float(np.sum(logs[lo:hi][sel] ** 2))
            qualified_segments += len(x)
            if len(x) < 4 or len(set(chrom)) < 2:
                continue
            if energy == 0 or 1.0 - retained / energy > 0.25:
                out[c] = 0.5
                represented_fallback += 1
                continue
            bf, constrained = histories(np.asarray(x), np.asarray(var))
            p0 = float(expit(np.clip(bf / 2.0, -6.0, 6.0)))
            core_eligible += 1
            if mode == 'constant':
                out[c] = 0.5
            elif mode == 'untempered':
                out[c] = expit(bf)
            elif constrained:
                out[c] = 0.5 + 0.14 * np.tanh(bf / 2.0)
                constrained_n += 1
                changed += int(out[c] != p0)
                amount += abs(out[c] - p0)
            else:
                out[c] = p0
    metric('intervention', 4, eligible=core_eligible, selected=constrained_n, changed=changed,
           **({'mean_absolute_change': amount / core_eligible} if core_eligible else {}))
    audit.update(history_member_pool_blocks=member_pool_blocks,
                 history_segments=qualified_segments, history_emitted=fit.k,
                 history_representation_fallback=represented_fallback, finite_history=np.isfinite(out).sum())
    return out


def local_ratio(y, e, m, links, pseudo):
    numer = y.astype(np.float64)
    denom = e.astype(np.float64)
    one = links & m[:-1] & m[1:]
    for distance, connect in ((1, one), (2, one[:-1] & one[1:])):
        if distance >= y.size:
            continue
        weight = 1.0 - distance / 3.0
        numer[:-distance] += weight * np.where(connect, y[distance:], 0)
        numer[distance:] += weight * np.where(connect, y[:-distance], 0)
        denom[:-distance] += weight * np.where(connect, e[distance:], 0.0)
        denom[distance:] += weight * np.where(connect, e[:-distance], 0.0)
    # Only callable entries are evaluated; a zero observation is not a missing bin.
    return np.clip((numer[m] + pseudo) / (denom[m] + pseudo), 0.25, 4.0)


def cna_row(r0, m, fit, j):
    if j < 0 or not fit.k:
        return np.log2(r0).astype(np.float32), False
    q = fit.q[j]
    mixed_mass = q[1:].reshape(fit.k, 3) @ A
    template = 1.0 + mixed_mass @ (fit.r[:, m] - 1.0)
    h = 0.60 * (1.0 - q[0])
    return np.log2(np.clip((1.0 - h) * r0 + h * template, 0.25, 4.0)).astype(np.float32), h > 0.0


def cna_readout(y, mask, calib, axis, panel, fit, control, patch, no_shrinkage, audit):
    out = np.full(y.shape, np.nan, dtype=np.float32)
    slot = np.full(y.shape[0], -1, dtype=np.intp)
    slot[panel.rows] = np.arange(panel.n)
    n = used = changed = 0
    image_n = edge_cna = total_rows = edge_rows = image_rows = patch_cna = patch_rows = 0
    abs_cna = abs_blend = 0.0
    for i in np.flatnonzero(calib.depth > 0):
        m = mask[i]
        size = int(np.count_nonzero(m))
        if not size:
            continue
        r0 = local_ratio(y[i], calib.exposure[i], m, axis.links, 0.0 if no_shrinkage else 8.0)
        cna, active = cna_row(r0, m, fit, slot[i])
        out[i, m] = cna
        n += size
        total_rows += 1
        if active:
            d = np.abs(cna.astype(np.float64) - np.log2(r0).astype(np.float32))
            used += size
            changed += np.count_nonzero(d > 1e-6)
            abs_blend += float(d.sum())
        if patch[i]:
            image_n += size
            image_rows += 1
        if control is not None:
            other, _ = cna_row(r0, m, control, slot[i])
            d = np.abs(cna.astype(np.float64) - other)
            cnt = np.count_nonzero(d > 1e-6)
            edge_cna += cnt
            edge_rows += int(cnt > 0)
            abs_cna += float(d.sum())
            if patch[i]:
                patch_cna += cnt
                patch_rows += int(cnt > 0)
    mask[calib.depth == 0] = False
    metric('intervention', 0, eligible=n, selected=used, changed=changed, threshold=1e-6,
           **({'mean_absolute_change': abs_blend / n} if n else {}))
    metric('intervention', 3, eligible=n, selected=n if control is not None else 0, changed=edge_cna,
           threshold=1e-6, **({'mean_absolute_change': abs_cna / n} if n else {}))
    audit.update(common_callable_entries=n, rows_with_common_calls=total_rows,
                 image_changed_cna_entries=edge_cna, image_changed_cna_rows=edge_rows,
                 image_eligible_common_entries=image_n, image_eligible_common_rows=image_rows,
                 image_eligible_changed_entries=patch_cna, image_eligible_changed_rows=patch_rows)
    return out


def native(value):
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    v = float(value)
    return v if math.isfinite(v) else None


def metric(stage, mechanism_id, **fields):
    record = {'stage': stage, 'mechanism_id': mechanism_id}
    record.update({k: native(v) for k, v in fields.items()})
    print('[bioalgo-diagnostic] ' + json.dumps(record, allow_nan=False, separators=(',', ':')))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--input', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--graph', choices=('rank', 'off'), default='rank')
    p.add_argument('--vision', choices=('aligned', 'withheld', 'stain', 'shuffled'), default='aligned')
    p.add_argument('--fit-mode', choices=('alternating', 'frozen', 'hard'), default='alternating')
    p.add_argument('--history', choices=('core', 'constant', 'untempered'), default='core')
    p.add_argument('--no-shrinkage', action='store_true')
    args = p.parse_args()
    audit = {}
    with np.load(args.input, allow_pickle=False) as src:
        genes = GeneInput(src)
        axis = Axis(genes.chrom)
        s = genes.s
        section, spot = src['section_ids'], src['spot_ids']
        supplied = src['reference_mask']
        if any(z.shape != (s,) for z in (section, spot, supplied)) or supplied.dtype.kind != 'b':
            raise ValueError('Inconsistent spot axes')
        reserved = reserve_rows(section, spot, supplied)
        y, mask, d = genes.aggregate()
        calib = calibrate(genes, y, d, axis, supplied, reserved, audit)
        del genes
        train = np.flatnonzero(~reserved & ~calib.used & (d > 0))
        usable = np.flatnonzero(~calib.used & (d > 0))
        panel = CountPanel(y, calib.exposure, train, axis, args.no_shrinkage)
        valid = Validation(y, calib.exposure, axis, reserved, calib.used)
        audit.update(reserved_rows=reserved.sum(), validation_eligible_rows=valid.rows.size,
                     train_rows=train.size, final_usable_rows=usable.size)
        x = tile_scores(panel)
        selected, score = select_models(panel, x, valid, audit, False, args.fit_mode)
        fixed, comparator = select_models(panel, x, valid, audit, True, 'alternating')
        audit['rna_minus_fixed_validation'] = (score - comparator) if score is not None else None
        del fixed, x, panel, valid
        to_exposure(calib.exposure, d, np.flatnonzero(reserved))
        graph = space = None
        changed_edges = 0
        patch = np.zeros(s, dtype=bool)
        if args.graph == 'rank':
            coords = src['coordinates']
            coord_valid = src.get('spatial_valid_mask', np.ones(s, dtype=bool))
            if coords.shape != (s, 2) or coord_valid.shape != (s,) or coord_valid.dtype.kind != 'b':
                raise ValueError('Invalid spatial axes')
            z, patch = image_features(src, section, args.vision)
            audit['valid_image_features'] = sum(vec is not None for vec in z)
            graph, space, changed_edges = graphs(usable, coords, section, coord_valid, z, audit)
            del z
        else:
            metric('intervention', 1, eligible=0, selected=0, changed=0)
            metric('intervention', 2, eligible=0, selected=0, changed=0)
            audit.update(valid_image_features=0, graph_rows=0, nominated_edges=0,
                         image_edge_pairs=0, image_changed_edges=0)
        audit.update(total_rows=s, image_eligible_rows=patch.sum())
    panel = CountPanel(y, calib.exposure, usable, axis, args.no_shrinkage)
    fitted, hard = final_model(panel, selected, graph, args.fit_mode, audit, 'final_')
    control = None
    if changed_edges and selected.k:
        control, _ = final_model(panel, selected, space, args.fit_mode, audit, 'space_control_')
    del selected
    history = wgd_scores(fitted, hard, panel, calib, mask, args.history, audit)
    cna = cna_readout(y, mask, calib, axis, panel, fitted, control, patch, args.no_shrinkage, audit)
    labels = np.full(d.size, -1, dtype=np.int32)
    labels[usable] = hard
    print('[bioalgo-fit-audit] ' + json.dumps({k: native(v) for k, v in audit.items()},
                                            allow_nan=False, separators=(',', ':')))
    np.savez_compressed(args.output, relative_cna=cna, callable_mask=mask, clone_labels=labels,
                        normal_reference_mask=calib.used, wgd_clone_ids=np.arange(fitted.k, dtype=np.int32),
                        wgd_score=history)


if __name__ == '__main__':
    main()
