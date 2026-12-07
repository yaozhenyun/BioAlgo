#!/usr/bin/env python3
"""Host-bin relative CNA, shared calibration and RNA-only subclone histories."""
import argparse
import json
import sys
import warnings
from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp

DISP = 0.1
PSEUDO_FRAC = 0.02
LN2 = np.log(2.0)
TILE = 131072
MIN_CLONE = 8


def report(stage, mechanism_id, **values):
    print('[bioalgo-diagnostic] ' + json.dumps(dict(stage=stage, mechanism_id=mechanism_id,
          **{k: v.item() if isinstance(v, np.generic) else v for k, v in values.items()}),
          allow_nan=False), file=sys.stderr)


def intervention(mid, selected, eligible, changed, **kw):
    report('intervention', mid, selected=int(selected), eligible=int(eligible), changed=int(changed), **kw)


def summary(x):
    if len(x):
        return dict(statistic_min=float(np.min(x)), statistic_median=float(np.median(x)),
                    statistic_max=float(np.max(x)))
    return {}


def check(ok, why):
    if not ok:
        raise ValueError(why)


def axis(a, n, kind, name):
    check(a.shape == (n,) and a.dtype.kind in kind, 'invalid ' + name)
    if a.dtype.kind == 'f':
        check(np.all(np.isfinite(a)), 'nonfinite ' + name)
    return a


def mask_axis(a, shape, name):
    check(a.shape == shape and a.dtype.kind == 'b', 'invalid ' + name)
    return a


def median(x, axis=0):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmedian(x, axis=axis, overwrite_input=True)


def chunks(n, step):
    for lo in range(0, n, step):
        yield lo, min(n, lo + step)


class Genome:
    def __init__(self, d, g):
        ids = axis(d['gene_ids'], g, 'USiuf', 'gene_ids')
        ch = axis(d['chromosomes'], g, 'USiuf', 'chromosomes')
        st = axis(d['starts'], g, 'iuf', 'starts')
        en = axis(d['ends'], g, 'iuf', 'ends')
        bid = d['bin_ids']
        b = len(bid) if bid.ndim == 1 else 0
        axis(bid, b, 'USiuf', 'bin_ids')
        m = axis(d['gene_to_bin'], g, 'iu', 'gene_to_bin')
        bc = axis(d['bin_chromosomes'], b, 'USiuf', 'bin_chromosomes')
        bs = axis(d['bin_starts'], b, 'iuf', 'bin_starts')
        be = axis(d['bin_ends'], b, 'iuf', 'bin_ends')
        bn = axis(d['bin_gene_counts'], b, 'iu', 'bin_gene_counts')
        check(len(np.unique(bid)) == b and len(np.unique(ids)) == g, 'nonunique genomic IDs')
        check(np.all(st <= en) and np.all(bs <= be) and np.all((m >= 0) & (m < b)), 'invalid intervals or map')
        m = m.astype(np.intp, copy=False)
        check(np.array_equal(np.bincount(m, minlength=b), bn) and np.all((bn > 0) & (bn <= 25)), 'invalid bin sizes')
        check(np.all(ch == bc[m]) and np.all(st >= bs[m]) and np.all(en <= be[m]), 'inconsistent bin intervals/chromosomes')
        # Internal order is genomic; map back to the exact host axis on save.
        self.order = np.lexsort((bid, be, bs, bc))
        self.inv = np.empty(b, dtype=np.intp)
        self.inv[self.order] = np.arange(b)
        self.genes = np.lexsort((ids, en, st, self.inv[m]))
        self.ptr = np.r_[0, np.cumsum(bn[self.order], dtype=np.intp)]
        self.b = b
        bc = bc[self.order]
        self.cont = bc[1:] == bc[:-1]
        ends = np.r_[0, np.flatnonzero(~self.cont) + 1, b] if b else np.array([0])
        self.chrom = list(zip(ends[:-1], ends[1:]))
        check(all(np.all(np.diff(self.ptr)[l:r-1] == 25) for l, r in self.chrom), 'nonterminal partial bin')

    def blocks(self, width):
        return [(i, min(i + width, r)) for l, r in self.chrom for i in range(l, r, width)]

    def tiles(self):
        for l, r in chunks(self.b, 128):
            a, e = self.ptr[l], self.ptr[r]
            yield l, r, self.genes[a:e], self.ptr[l:r] - a


@dataclass
class Calibration:
    used: np.ndarray
    mu: np.ndarray
    anchor: np.ndarray
    center: np.ndarray
    scatter: np.ndarray
    pooled: float
    units: str = 'log2_relative_expression'


def depths(counts, mask):
    s, g = counts.shape
    dep = np.zeros(s, dtype=np.float64)
    positives = 0
    for a, e in chunks(s, 256):
        for l, r in chunks(g, 512):
            x = counts[a:e, l:r]
            ok = mask[a:e, l:r]
            check(not np.any(x < 0), 'negative count')
            dep[a:e] += np.sum(x, axis=1, where=ok, dtype=np.float64)
            positives += int(np.count_nonzero((x > 0) & ok))
    pos = dep > 0
    h = float(np.median(dep[pos])) if np.any(pos) else 0.0
    f = np.divide(h, dep, out=np.zeros_like(dep), where=pos)
    # Each positive-depth row contributes h normalized reads to this pool.
    neutral = h * int(pos.sum()) / max(1, positives)
    return pos, f, neutral, h


def gene_profile(counts, mask, rows, f, neutral, use_mean=False, *, fallback_depth=None):
    g = counts.shape[1]
    mu = np.empty(g, np.float64)
    anchor = np.zeros(g, bool)
    missing = observed_zero = positive_entries = 0
    fill = np.zeros(g, bool) if fallback_depth is not None else None
    step = max(1, min(128, TILE // max(1, len(rows))))
    for l, r in chunks(g, step):
        width = r - l
        vals = None if use_mean else np.empty((len(rows), width), np.float32)
        count = np.zeros(width, np.int64)
        total = np.zeros(width, np.float64)
        for a, e in chunks(len(rows), 1024):
            ix = rows[a:e]
            ok = mask[ix, l:r]
            x = counts[ix, l:r]
            if fill is not None:
                positive_entries += int(np.count_nonzero((x > 0) & ok))
            x = x * f[ix, None]
            count += ok.sum(axis=0)
            total += np.sum(x, axis=0, where=ok)
            if vals is not None:
                vals[a:e] = np.where(ok, x, np.nan)
        mean = total / np.maximum(1, count)
        med = mean if vals is None else np.nan_to_num(median(vals), nan=0.0)
        anchor[l:r] = med > 0
        mu[l:r] = np.where(med > 0, med, np.where(mean > 0, mean, neutral))
        if fill is not None:
            fill[l:r] = (med <= 0) & (mean <= 0)
        missing += int(np.count_nonzero(count == 0))
        observed_zero += int(np.count_nonzero((count > 0) & (mean == 0)))
    if fill is not None:
        # The supplied screen keeps at least one positive-depth row.
        # Each retained row contributes fallback_depth normalized reads.
        retained_neutral = fallback_depth * len(rows) / positive_entries
        selected = int(np.count_nonzero(fill))
        mu[fill] = retained_neutral
        delta = abs(retained_neutral - neutral)
        intervention(10, selected, g, selected if delta > 0.0 else 0,
                     mean_absolute_change=delta if selected else 0.0)
    return mu, anchor, missing, observed_zero


def bin_pool(counts, mask, rows, f, genome, mu, z, call, precision=None):
    totals = np.add.reduceat(mu[genome.genes], genome.ptr[:-1])
    complete = totals[np.diff(genome.ptr) == 25]
    p = PSEUDO_FRAC * np.median(complete if complete.size else totals) + 1e-6
    for l, r, gene, start in genome.tiles():
        exposure = mu[gene]
        for a, b in chunks(len(rows), max(1, min(256, TILE // len(gene)))):
            ix = rows[a:b]
            ok = mask[ix[:, None], gene]
            raw = counts[ix[:, None], gene]
            U = np.add.reduceat(np.where(ok, raw, 0).astype(np.float64), start, axis=1) * f[ix, None]
            E = np.add.reduceat(ok * exposure, start, axis=1)
            valid = np.logical_or.reduceat(ok, start, axis=1)
            T = E + p
            rel = (2 / LN2) * (np.arcsinh(np.sqrt(U + p)) - np.arcsinh(np.sqrt(T)))
            z[ix, l:r] = np.where(valid, rel, 0)
            call[ix, l:r] = valid
            if precision is not None:
                H = np.add.reduceat(ok * (exposure ** 2), start, axis=1)
                variance = (f[ix, None] * E + DISP * H) / (LN2**2 * T * (T + 1))
                precision[ix, l:r] = np.where(valid, variance + 0.035**2, 0)


def adjacent_mean(x, weight, cont):
    p = x * weight
    num = p.copy()
    den = weight.astype(np.float32, copy=True)
    num[:, 1:] += p[:, :-1] * cont
    num[:, :-1] += p[:, 1:] * cont
    den[:, 1:] += weight[:, :-1] * cont
    den[:, :-1] += weight[:, 1:] * cont
    return np.divide(num, den, out=x.copy(), where=den > 0)


def screen_stats(z, call, rows, genome, splits):
    stats = np.zeros((len(rows), 4), np.float32)
    # Use bounded row tiles; very wide axes still need only one row.
    for a, e in chunks(len(rows), max(1, min(256, TILE // genome.b))):
        ix = rows[a:e]
        valid = call[ix]
        x = z[ix]
        off = np.nan_to_num(median(np.where(valid, x, np.nan), axis=1), nan=0.0)
        guard = (splits[1:] == splits[:-1]) & genome.cont
        local = adjacent_mean(x - off[:, None], valid, guard) ** 2
        stats[a:e, 0] = np.abs(off)
        for j, v in enumerate((valid, valid & (splits == 0), valid & (splits == 1)), 1):
            stats[a:e, j] = np.sqrt(np.sum(local, axis=1, where=v) / np.maximum(1, v.sum(axis=1)))
    return stats


def column_robust(z, call, rows, left=0, right=None):
    if right is None:
        right = z.shape[1]
    center = np.zeros(right - left, np.float32)
    scatter = np.zeros_like(center)
    support = np.zeros(right - left, np.int32)
    step = max(1, min(128, TILE // max(1, len(rows))))
    for a, e in chunks(right - left, step):
        ok = call[rows, left+a:left+e]
        x = z[rows, left+a:left+e]
        m = np.nan_to_num(median(np.where(ok, x, np.nan)), nan=0.0)
        center[a:e] = m
        scatter[a:e] = 1.4826 * np.nan_to_num(median(np.where(ok, np.abs(x - m), np.nan)), nan=0.0)
        support[a:e] = ok.sum(axis=0)
    return center, scatter, support


def select_calibration(counts, cm, ref, rows, f, neutral, h, genome, z, call):
    s = len(ref)
    eligible = rows[ref[rows]]
    used = np.zeros(s, bool)
    splits = np.empty(genome.b, np.int8)
    for j, (l, r) in enumerate(genome.blocks(8)):
        splits[l:r] = j % 2
    cohort = rows
    if len(eligible) or not np.any(ref):
        group = eligible if len(eligible) else rows
        initial, _, _, _ = gene_profile(counts, cm, group, f, neutral, use_mean=bool(len(eligible)))
        bin_pool(counts, cm, group, f, genome, initial, z, call)
        stats = screen_stats(z, call, group, genome, splits)
        if len(eligible):
            med = np.median(stats[:, :2], axis=0)
            scale = np.maximum(0.035, 1.4826 * np.median(np.abs(stats[:, :2] - med), axis=0))
            worst = np.max((stats[:, :2] - med) / scale, axis=1)
            retain = worst <= 3
            if retain.sum() < (len(group) + 1) // 2:
                retain[np.argsort(worst, kind='stable')[:(len(group) + 1) // 2]] = True
            cohort = group[retain]
            used[cohort] = True
        else:
            rank = np.argsort(np.hypot(stats[:, 0], stats[:, 1]), kind='stable')
            cut = (3 * len(rank) + 3) // 4
            lo, hi = rank[:cut], rank[cut:]
            cohort = rows[lo]
            if len(hi) >= MIN_CLONE and len(lo) >= MIN_CLONE:
                m0, sd0, n0 = column_robust(z, call, cohort)
                m1, _, n1 = column_robust(z, call, rows[hi])
                support = (n0 >= (len(lo)+1)//2) & (n1 >= (len(hi)+1)//2)
                delta = m1 - m0
                event = support & (np.abs(delta) >= np.maximum(0.13, 1.5 * sd0))
                adjacent = event[:-1] & event[1:] & genome.cont & (delta[:-1] * delta[1:] > 0)
                split_ok = []
                for j in (0, 1):
                    central = np.median(stats[lo, j+2])
                    outer = np.median(stats[hi, j+2])
                    here = support & (splits == j)
                    split_ok.append(np.count_nonzero(here) >= 3 and
                        np.median(np.abs(m0[here])) <= 0.14 and central <= 0.22 and
                        outer >= max(central + 0.055, 1.22 * central) and
                        np.any(adjacent & (splits[:-1] == j) & (splits[1:] == j)))
                if all(split_ok):
                    used[cohort] = True
    # If supplied references exist but none are eligible, cohort stays
    # the positive-depth pool for the virtual CNA fit; used stays false.
    mu, anchored, missing, zero = gene_profile(counts, cm, cohort, f, neutral,
                                               fallback_depth=h if len(eligible) else None)
    if not len(eligible):
        intervention(10, 0, 0, 0)
    anchored &= bool(used.any())
    if len(eligible):
        intervention(0, used.sum(), len(eligible), len(eligible)-used.sum())
    else:
        intervention(0, used.sum(), len(rows) if not np.any(ref) else 0, used.sum())
    report('baseline', 0, reference_count=int(used.sum()), genes=len(mu), median=float(np.median(mu)),
           mad=float(np.median(np.abs(mu - np.median(mu)))), zero_genes=zero)
    intervention(7, anchored.sum(), len(mu), 0, statistic_min=float(missing),
                 statistic_median=float(zero), statistic_max=float(np.mean(anchored)))
    return used, cohort, mu, anchored


def calibrate(z, plane, call, cohort):
    center, sd, n = column_robust(z, call, cohort)
    pooled = max(0.035, float(np.median(sd[n >= 3]))) if np.any(n >= 3) else 0.12
    sd[n < 3] = pooled
    for a, e in chunks(z.shape[0], max(1, min(256, TILE // z.shape[1]))):
        x = z[a:e]
        valid = call[a:e]
        np.subtract(x, center, out=x, where=valid)
        v = plane[a:e]
        np.add(v, sd**2, out=v, where=valid)
        np.divide(1, v, out=v, where=valid)
    return center, sd, pooled


def alteration_rows(z, call, pos, cal, genome):
    rows = np.flatnonzero(pos & ~cal.used)
    selected = np.zeros(len(rows), bool)
    threshold = np.maximum(0.14, 1.45 * cal.scatter)
    for a, e in chunks(len(rows), max(1, min(256, TILE // genome.b))):
        ix = rows[a:e]
        valid = call[ix]
        x = adjacent_mean(z[ix], valid, genome.cont)
        hit = valid & (np.abs(x) >= threshold)
        pairs = hit[:, :-1] & hit[:, 1:] & genome.cont & (x[:, :-1] * x[:, 1:] > 0)
        # Normal calibration controls how many coherent adjacent hits are typical.
        selected[a:e] = (pairs.sum(axis=1) >= np.maximum(1, np.ceil(0.055 * valid.sum(axis=1))))
    intervention(1, selected.sum(), len(rows), 0, threshold=0.055)
    return rows[selected], len(rows)


def features(z, call, rows, blocks):
    out = np.full((len(rows), len(blocks)), np.nan, np.float32)
    for j, (l, r) in enumerate(blocks):
        for u in range(l, r, 256):
            v = min(u + 256, r)
            for a, e in chunks(len(rows), max(1, min(512, TILE // (v-u)))):
                # Typical blocks fit a single slice. Accumulation below handles large blocks.
                if u != l:
                    break
                ix = rows[a:e]
                n = np.zeros(len(ix), np.int32)
                total = np.zeros(len(ix), np.float32)
                for x in range(l, r, 256):
                    y = min(x + 256, r)
                    good = call[ix, x:y]
                    n += good.sum(axis=1).astype(np.int32)
                    total += np.sum(np.clip(z[ix, x:y], -1.8, 1.8), axis=1, where=good)
                out[a:e, j] = np.divide(total, n, out=np.full(len(ix), np.nan, np.float32),
                                        where=(n >= (r-l+1)//2))
            break
    return out


def distances(X, P):
    ans = np.full((len(X), len(P)), np.inf, np.float32)
    for j, p in enumerate(P):
        v = X - p
        ok = np.isfinite(v)
        n = ok.sum(axis=1)
        np.divide(np.sum(v*v, axis=1, where=ok), n, out=ans[:, j],
                  where=(n >= max(1, (X.shape[1]+1)//2)))
    return np.sqrt(ans, out=ans)


def fit_prototypes(z, call, candidates, genome, cal):
    labels = np.full(z.shape[0], -1, np.int32)
    train = []
    hold = np.zeros(genome.b, bool)
    if len(candidates) < MIN_CLONE:
        return labels, hold
    ss = candidates[np.linspace(0, len(candidates)-1, min(len(candidates), 3072), dtype=np.intp)]
    blocks = genome.blocks(max(3, (genome.b + 63)//64))
    # Reproducible, variable block contrasts have large median absolute signal
    # or an interquartile split. Screen on the prototype training sample only.
    ratings = []
    for j, (l, r) in enumerate(blocks):
        if j % 2 and len(blocks) > 2:
            hold[l:r] = True
            continue
        v = features(z, call, ss, [(l, r)])[:, 0]
        v = v[np.isfinite(v)]
        rating = 0.0
        if len(v) >= MIN_CLONE:
            q = np.quantile(v, [0.15, 0.5, 0.85])
            rating = float(max(q[2]-q[0], abs(q[1])) * min(1, len(v)/len(ss)))
        ratings.append((-rating, j))
    train = [blocks[j] for _, j in sorted(ratings)[:64]]
    for _, j in sorted(ratings)[64:]:
        l, r = blocks[j]
        hold[l:r] = True
    X = features(z, call, ss, train)
    keep = np.isfinite(X).sum(axis=1) >= max(1, (len(train)+1)//2)
    X = X[keep]
    if len(X) < MIN_CLONE:
        return labels, hold
    seed_radius = max(0.105, min(0.20, 0.085 + 0.55 * cal.pooled))
    P = [median(X.copy())]
    nearest = distances(X, P)[:, 0]
    for _ in range(1, min(8, len(X)//MIN_CLONE)):
        valid = np.flatnonzero(np.isfinite(nearest) & (nearest > seed_radius))
        if len(valid) < MIN_CLONE:
            break
        ix = valid[np.argsort(nearest[valid], kind='stable')[int(0.8 * (len(valid)-1))]]
        dist = distances(X, [X[ix]])[:, 0]
        local = np.flatnonzero(dist <= 0.85 * seed_radius)
        if len(local) < MIN_CLONE:
            break
        proto = median(X[local].copy())
        d = distances(X, [proto])[:, 0]
        if np.count_nonzero((d < nearest) & (d <= seed_radius)) < MIN_CLONE:
            break
        P.append(proto)
        nearest = np.minimum(nearest, d)
    for _ in range(3):
        d = distances(X, P)
        best = np.argmin(d, axis=1)
        updated = [median(X[(best == j) & (d[:, j] < 2.5*seed_radius)].copy())
                   for j in range(len(P)) if np.count_nonzero((best == j) & (d[:, j] < 2.5*seed_radius)) >= MIN_CLONE]
        if not updated:
            return labels, hold
        P = updated
    for a, e in chunks(len(candidates), 1024):
        rows = candidates[a:e]
        d = distances(features(z, call, rows, train), P)
        order = np.argsort(d, axis=1, kind='stable')
        ix = np.arange(len(rows))
        best = d[ix, order[:, 0]]
        good = best <= 1.65 * seed_radius
        if len(P) > 1:
            second = d[ix, order[:, 1]]
            good &= second >= best + max(0.027, 0.28 * seed_radius)
        labels[rows[good]] = order[good, 0]
    for j in range(len(P)):
        if np.count_nonzero(labels == j) < MIN_CLONE:
            labels[labels == j] = -1
    return labels, hold


def pool_profiles(z, plane, call, labels):
    ids = np.unique(labels[labels >= 0])
    k, b = len(ids), z.shape[1]
    means = np.zeros((k, b), np.float32)
    se2 = np.zeros_like(means)
    support = np.zeros((k, b), bool)
    individual = np.zeros_like(means)
    members = []
    for j, cid in enumerate(ids):
        rows = np.flatnonzero(labels == cid)
        m, sd, n = column_robust(z, call, rows)
        means[j] = m
        support[j] = n >= max(4, (len(rows)+1)//2)
        individual[j] = sd
        # Approximate mean measurement noise without treating within-segment bins as independent.
        for l, r in chunks(b, max(1, min(128, TILE // len(rows)))):
            w = plane[rows, l:r].sum(axis=0)
            se2[j, l:r] = 1.57 * sd[l:r]**2 / np.maximum(n[l:r], 1) + 1 / np.maximum(w, 1e-6)
        members.append(rows)
    return ids, means, se2, support, individual, members


def merge_profiles(labels, pooled, hold, cal, genome):
    ids, means, _, support, individual, _ = pooled
    reps = list(range(len(ids)))
    for j in range(len(ids)):
        for i in range(j):
            if reps[i] != i or reps[j] != j:
                continue
            common = support[i] & support[j]
            if not np.any(common):
                continue
            delta = means[i] - means[j]
            margin = np.maximum(0.12, 0.6 * np.maximum(individual[i], individual[j]))
            hit = common & (np.abs(delta) > margin)
            adj = hit[:-1] & hit[1:] & genome.cont & (delta[1:] * delta[:-1] > 0)
            held = np.any(adj & hold[:-1] & hold[1:])
            train = np.any(adj & ~hold[:-1] & ~hold[1:])
            strong = np.count_nonzero(adj) >= max(2, int(np.ceil(0.08 * common.sum())))
            rms = np.sqrt(np.mean(delta[common]**2))
            if not ((held and train) or (strong and rms >= max(0.095, 0.7*cal.pooled))):
                reps[j] = i
    for j, i in enumerate(reps):
        if i != j:
            labels[labels == ids[j]] = ids[i]
    return any(i != j for j, i in enumerate(reps))


def anchor_fraction(cm, genome, cal, members):
    ans = np.zeros((len(members), genome.b), np.float32)
    for l, r, gene, start in genome.tiles():
        for j, rows in enumerate(members):
            count = np.zeros(len(gene), np.int64)
            for a, e in chunks(len(rows), max(1, TILE // len(gene))):
                count += cm[rows[a:e, None], gene].sum(axis=0)
            exposure = count * cal.mu[gene]
            total = np.add.reduceat(exposure, start)
            anchored = np.add.reduceat(exposure * cal.anchor[gene], start)
            ans[j, l:r] = np.divide(anchored, total, out=np.zeros_like(total), where=total > 0)
    return ans


def segments(genome, means, se2, ok, individual):
    # Boundaries use replicated profile contrasts, not the fitted integer states.
    kind = np.where(ok, np.where(np.abs(means) >= np.maximum(0.13, 0.65 * individual),
                                  np.sign(means), 0), 2).astype(np.int8)
    same = (np.all(kind[:, 1:] == kind[:, :-1], axis=0) & genome.cont &
            ~np.any(ok[:, 1:] & ok[:, :-1] & (np.abs(np.diff(means, axis=1)) > 0.22), axis=0))
    cuts = np.r_[0, np.flatnonzero(~same)+1, genome.b]
    altered, neutral = [], []
    support_energy = np.sum(np.where(ok, means**2, 0), axis=1, dtype=np.float64)
    for l, r in zip(cuts[:-1], cuts[1:]):
        good = ok[:, l]
        if r-l < 2 or not np.any(good):
            continue
        v = se2[:, l:r]
        w = 1 / np.maximum(v, 0.035**2)
        m = np.sum(w * means[:, l:r], axis=1) / np.sum(w, axis=1)
        v = np.mean(v, axis=1) + np.mean((means[:, l:r]-m[:, None])**2, axis=1)
        event = np.any((kind[:, l] != 0) & good)
        reliability = np.max(np.where(good, (0.08 + np.abs(m)) / np.sqrt(0.12**2 + v), 0))
        row = (-float(reliability), int(l), int(r), m, v, good.copy())
        (altered if event else neutral).append(row)
    key = lambda x: x[:2]
    n0 = sorted(neutral, key=key)[:32]
    alt = sorted(altered, key=key)[:128-len(n0)]
    n1 = sorted(neutral, key=key)[len(n0):len(n0)+128-len(n0)-len(alt)]
    keep = sorted(alt+n0+n1, key=lambda x: x[1])
    if not keep:
        empty = np.empty((means.shape[0], 0))
        return empty, empty, empty.astype(bool), np.ones(means.shape[0])
    captured = np.zeros_like(support_energy)
    for _, l, r, _, _, good in keep:
        captured += np.sum(means[:, l:r]**2, axis=1, dtype=np.float64) * good
    fraction = np.divide(captured, support_energy, out=np.ones_like(captured), where=support_energy > 0)
    return (np.stack([x[3] for x in keep], axis=1), np.stack([x[4] for x in keep], axis=1),
            np.stack([x[5] for x in keep], axis=1), np.clip(1-fraction, 0, 1))


def transition_table(c):
    a, c1, c2 = c[:, None, None], c[None, :, None], c[None, None, :]
    u, v = np.abs(c1-a), np.abs(c2-a)
    root = np.abs(a-2)
    return np.stack([np.min(t, axis=0) for t in (root+u+v, np.abs(a-4)+u+v,
                   root+np.abs(c1-2*a)+v, root+u+np.abs(c2-2*a))])


def compare_history(m, v, table, scales, states):
    # m/v: (one or two clones, common independent segment observations).
    pred = np.log2((states[None, :] + 0.15) / (scales[:, None] + 0.15))
    cost = 0.5 * (m[:, None, :, None] - pred[None, :, None, :])**2 / (v[:, None, :, None] + 0.14**2)
    ix = np.argmin(cost, axis=-1)
    best = np.take_along_axis(cost, ix[..., None], axis=-1)[..., 0]
    nearest_tie = np.any(np.abs(cost - best[..., None]) <= 1e-10, axis=-1) & (np.sum(np.abs(cost - best[..., None]) <= 1e-10, axis=-1) > 1)
    power = min(1.0, 12.0 / m.shape[1])
    if len(m) == 1:
        endpoint = states[ix[0]]
        trans = np.stack([np.abs(endpoint-2), np.abs(endpoint-4)])
        e = power * (best[0].sum(axis=-1)[None, :] + 0.7 * trans.sum(axis=-1))
        flags = np.array([[False, True]])
    else:
        t = table[:, ix[0, :, None, :], ix[1, None, :, :]]
        e = power * (best[0].sum(axis=-1)[None, :, None] + best[1].sum(axis=-1)[None, None, :] + 0.7*t.sum(axis=-1))
        flags = np.array([[False, True, True, False], [False, True, False, True]])
    grid_axes = tuple(range(1, e.ndim))
    penalized = -e - np.r_[0., np.full(len(e)-1, 1.5)].reshape((-1,) + (1,)*len(grid_axes))
    logmass = logsumexp(penalized, axis=grid_axes) - len(grid_axes)*np.log(len(scales))
    mass = np.exp(logmass - logsumexp(logmass))
    scale_mass = np.exp(penalized - logsumexp(penalized)).sum(axis=0)
    raw = logsumexp(-e, axis=grid_axes) - len(grid_axes)*np.log(len(scales))
    out = []
    boundary = []
    for j, flag in enumerate(flags):
        p = float(mass[flag].sum())
        marginal = scale_mass if len(m) == 1 else scale_mass.sum(axis=1-j)
        boundary_mass = float(marginal[0] + marginal[-1])
        boundary.append(boundary_mass)
        clipping = float(np.dot(marginal, ((ix[j] == len(states)-1) | nearest_tie[j]).mean(axis=-1)))
        # Opposite histories plausible either by marginal evidence or best grid configuration.
        opposite = abs(logsumexp(raw[flag]) - logsumexp(raw[~flag])) <= 1.0 or abs(np.min(e[flag])-np.min(e[~flag])) <= 0.75
        if opposite or boundary_mass >= 0.80 or clipping >= 0.20:
            p = np.clip(p, 0.36, 0.64)
        out.append(p)
    return np.array(out), np.array(boundary)


def history(means, v, ok, missed, scores):
    k = len(scores)
    sizes = np.zeros(k, dtype=np.int32)
    n_pair = 0
    edge = []
    informative = lambda x: len(x) >= 4 and np.any(np.abs(x) >= 0.14) and np.any(np.abs(x) <= 0.10)
    valid = np.array([informative(means[j, ok[j]]) for j in range(k)], bool)
    dist = np.full((k, k), np.inf)
    for j in range(k):
        for i in range(j):
            joint = ok[i] & ok[j]
            x, y = means[i, joint], means[j, joint]
            if valid[i] and valid[j] and informative(x) and informative(y):
                shared = (x*y > 0) & (np.minimum(np.abs(x), np.abs(y)) >= 0.14) & (np.abs(x-y) <= 0.28)
                if np.any(shared) and np.mean(x*y) > 0:
                    dist[i, j] = dist[j, i] = np.sqrt(np.mean((x-y)**2))
    if k:
        nearest = np.argmin(dist, axis=1)
        states = np.arange(9)
        scales = np.arange(2.0, 5.01, 0.5)
        table = transition_table(states)
        visited = np.zeros(k, bool)
        for i in range(k):
            if visited[i] or not valid[i]:
                continue
            j = nearest[i]
            pair = np.isfinite(dist[i, j]) and nearest[j] == i and not visited[j]
            ids = [i, j] if pair else [i]
            keep = np.all(ok[ids], axis=0)
            p, b = compare_history(means[ids][:, keep], v[ids][:, keep], table, scales, states)
            scores[ids] = 0.5 + (p-0.5) * (1-missed[ids])
            sizes[ids] = int(keep.sum())
            visited[ids] = True
            n_pair += 2 if pair else 0
            edge.extend(b)
    return sizes, n_pair, edge


def clone_stage(cm, z, plane, call, pos, genome, cal):
    candidates, eligible = alteration_rows(z, call, pos, cal, genome)
    labels, hold = fit_prototypes(z, call, candidates, genome, cal)
    pooled = pool_profiles(z, plane, call, labels)
    if merge_profiles(labels, pooled, hold, cal, genome):
        del pooled
        pooled = pool_profiles(z, plane, call, labels)
    ids, means, v, support, individual, rows = pooled
    assigned = int(np.count_nonzero(labels >= 0))
    intervention(2, assigned, eligible, assigned)
    scores = np.full(len(ids), np.nan, np.float32)
    sizes, n_pair, edge, missed = [], 0, [], []
    anchor = anchor_fraction(cm, genome, cal, rows) if cal.used.any() and len(ids) else np.empty((len(ids), 0))
    anchored = support & (anchor >= 0.70) if anchor.size else np.zeros_like(support)
    intervention(8, anchored.sum(), support.sum(), 0, threshold=0.70, **summary(anchor[support] if anchor.size else []))
    if len(ids) and cal.used.sum() >= 3:
        m, s, ok, missed = segments(genome, means, v, anchored, individual)
        sizes, n_pair, edge = history(m, s, ok, missed, scores)
    fitted = int(np.count_nonzero(np.isfinite(scores)))
    uncertain = int(np.count_nonzero((scores >= 0.35) & (scores <= 0.65)))
    intervention(3, n_pair, len(ids), 0, **summary(sizes))
    intervention(4, fitted, len(ids), fitted, **summary(edge), threshold=0.80)
    intervention(5, uncertain, fitted, 0, **summary(missed))
    return labels, ids, scores


def denoise(z, plane, call, genome, tau):
    entries, changed = 0, 0
    total = 0.0
    for a, e in chunks(z.shape[0], max(1, min(256, TILE // genome.b))):
        x, good = z[a:e], call[a:e]
        y = 0.5 * (x + adjacent_mean(x, plane[a:e], genome.cont))
        y = np.where(good, np.sign(y) * np.maximum(np.abs(y) - tau, 0), 0)
        n = int(good.sum())
        delta = np.abs(y - x)
        changed += int(np.count_nonzero(delta))
        total += float(delta.sum(dtype=np.float64))
        entries += n
        x[:] = y
    intervention(9, entries, entries, changed, threshold=tau, mean_absolute_change=total/max(1, entries))


def image_inputs(d, s):
    coords = d['coordinates']
    xy = d['image_coordinates']
    available = d['image_available']
    valid = mask_axis(d['image_mask'], (s,), 'image_mask')
    check(coords.shape == (s, 2) and coords.dtype.kind in 'iuf' and
          xy.shape == (s, 2) and xy.dtype.kind in 'iuf' and
          available.shape == () and available.dtype.kind == 'b', 'invalid spatial inputs')
    spatial = np.all(np.isfinite(coords), axis=1)
    for key in ('spatial_mask', 'coordinate_mask', 'coordinates_mask'):
        if key in d.files:
            spatial &= mask_axis(d[key], (s,), key)
    sections = axis(d['section_ids'], s, 'USiuf', 'section_ids')
    return coords, xy, bool(available), valid & spatial, sections


def morphology(z, dst, call, genome, meta, rgb):
    coords, xy, available, valid, sections = meta
    check(rgb.ndim == 3 and rgb.shape[-1] == 3 and rgb.dtype == np.uint8, 'invalid image_rgb')
    check((rgb.shape[0] > 0 and rgb.shape[1] > 0) if available else
          (rgb.shape == (0, 0, 3) and not np.any(valid)), 'inconsistent image availability')
    if not available or not genome.b:
        intervention(6, 0, 0, 0)
        return z
    h, w = rgb.shape[:2]
    valid = valid & np.all(np.isfinite(xy), axis=1) & (xy[:,0] >= 0) & (xy[:,0] <= w-1) & (xy[:,1] >= 0) & (xy[:,1] <= h-1)
    # Exclude unsupported RNA spots before building any spatial order.
    valid &= call.any(axis=1)
    rows = np.flatnonzero(valid)
    selected = changed = nentry = 0
    total = 0.0
    dst[:] = z
    if len(rows):
        pix = np.floor(xy[rows]+0.5).astype(np.intp)
        od = np.empty((len(rows), 6), np.float32)
        for a, e in chunks(len(rows), 1024):
            x, y = pix[a:e].T
            ix = np.clip(x[:, None] + np.tile(np.arange(-2, 3), 5), 0, w-1)
            iy = np.clip(y[:, None] + np.repeat(np.arange(-2, 3), 5), 0, h-1)
            patch = -np.log((rgb[iy, ix].astype(np.float32)+1)/256)
            od[a:e, :3] = patch.mean(axis=1)
            od[a:e, 3:] = patch.std(axis=1)
        blocks = genome.blocks(max(3, (genome.b+15)//16))
        blocks = [blocks[j] for j in np.linspace(0, len(blocks)-1, min(16, len(blocks)), dtype=np.intp)]
        for sec in np.unique(sections[rows]):
            part = np.flatnonzero(sections[rows] == sec)
            ix = rows[part]
            if len(ix) < 2:
                continue
            # Bounded sample features and a streamed per-row target avoid a spot graph.
            p = coords[ix].astype(np.float64)
            rgbfeat = od[part]
            ranks = []
            spacing = []
            for j in (0, 1):
                order = np.lexsort((ix, p[:,1-j], p[:,j]))
                rev = np.empty(len(ix), dtype=np.intp)
                rev[order] = np.arange(len(ix))
                ranks.append((order, rev))
                dd = np.linalg.norm(np.diff(p[order], axis=0), axis=1)
                spacing.append(dd[dd > 0])
            grid = np.concatenate(spacing)
            radius = 1.8 * np.median(grid) if len(grid) else 0.0
            for a, e in chunks(len(ix), 128):
                ownfeat = features(z, call, ix[a:e], blocks)
                for u in range(a, e):
                    bag = []
                    for order, rev in ranks:
                        v = rev[u]
                        bag.extend(order[max(0, v-8):v])
                        bag.extend(order[v+1:v+9])
                    near = np.unique(bag).astype(np.intp)
                    dist = np.linalg.norm(p[near]-p[u], axis=1)
                    keep = dist <= radius
                    near = near[keep]
                    if not len(near):
                        continue
                    q = features(z, call, ix[near], blocks) - ownfeat[u-a]
                    ok = np.isfinite(q)
                    n = ok.sum(axis=1)
                    rna = np.sqrt(np.sum(q*q, axis=1, where=ok)/np.maximum(1,n))
                    good = (n > 0) & (rna <= 0.18)
                    if not np.any(good):
                        continue
                    near = near[good]
                    morph = np.mean((rgbfeat[near]-rgbfeat[u])**2, axis=1)
                    wt = np.exp(-morph/(2*0.25**2) - 0.5*(dist[keep][good]/max(radius, 1e-12))**2)
                    row = ix[u]
                    did_select = did_change = False
                    for l, r in chunks(genome.b, 512):
                        good_bins = call[row, l:r]
                        W = (call[ix[near], l:r] & good_bins) * wt[:, None]
                        den = W.sum(axis=0)
                        own = z[row, l:r]
                        A = (0.12 * den / (2 + den)).astype(np.float32)
                        target = np.divide(np.sum(W*z[ix[near], l:r], axis=0), den,
                                           out=own.astype(np.float64), where=den > 0)
                        pred = (own + A*(target-own)).astype(np.float32)
                        dst[row, l:r] = pred
                        did_select |= bool(np.any(A > 0))
                        did_change |= bool(np.any(pred != own))
                        total += float(np.abs(pred-own).sum(dtype=np.float64))
                        nentry += int(np.count_nonzero(A))
                    selected += did_select
                    changed += did_change
    intervention(6, selected, len(rows), changed, mean_absolute_change=total/max(1, nentry), threshold=0.12)
    return dst


def fit(d, genome, counts, cm, ref):
    s = len(ref)
    shape = (s, genome.b)
    z, plane, call = np.zeros(shape, np.float32), np.zeros(shape, np.float32), np.zeros(shape, bool)
    pos, f, neutral, h = depths(counts, cm)
    rows = np.flatnonzero(pos)
    if not len(rows) or not genome.b:
        for j in (0, 1, 2, 3, 4, 5, 7, 8, 9, 10):
            intervention(j, 0, 0, 0)
        return z, plane, call, np.zeros(s, bool), np.full(s, -1, np.int32), np.empty(0,np.int32), np.empty(0,np.float32)
    used, cohort, mu, anchor = select_calibration(counts, cm, ref, rows, f, neutral, h, genome, z, call)
    bin_pool(counts, cm, rows, f, genome, mu, z, call, plane)
    center, scatter, pooled = calibrate(z, plane, call, cohort)
    cal = Calibration(used, mu, anchor, center, scatter, pooled)
    labels, ids, scores = clone_stage(cm, z, plane, call, pos, genome, cal)
    denoise(z, plane, call, genome, min(0.08, 0.5*pooled))
    return z, plane, call, used, labels, ids, scores


def restore_axis(x, buffer, genome):
    for a, e in chunks(x.shape[0], max(1, min(256, TILE//max(1, genome.b)))):
        buffer[a:e] = x[a:e, genome.inv]
    return buffer


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', required=True)
    ap.add_argument('--output', required=True)
    args = ap.parse_args(argv)
    try:
        with np.load(args.input, allow_pickle=False) as d:
            counts = d['counts']
            check(counts.ndim == 2 and counts.dtype.kind in 'iu', 'counts must be a 2-D integer array')
            s, g = counts.shape
            cm = mask_axis(d['count_mask'], counts.shape, 'count_mask')
            ref = mask_axis(d['reference_mask'], (s,), 'reference_mask')
            axis(d['spot_ids'], s, 'USiuf', 'spot_ids')
            genome = Genome(d, g)
            meta = image_inputs(d, s)
            z, spare, call, used, labels, ids, scores = fit(d, genome, counts, cm, ref)
            del counts, cm, ref
            rgb = d['image_rgb']
            result = morphology(z, spare, call, genome, meta, rgb)
            del rgb, meta
            if not np.array_equal(genome.order, np.arange(genome.b)):
                result = restore_axis(result, z if result is spare else spare, genome)
                for a, e in chunks(s, max(1, min(256, TILE//max(1, genome.b)))):
                    call[a:e] = call[a:e, genome.inv]
            del z, spare
        np.savez_compressed(args.output, relative_cna=result, callable_mask=call,
                            clone_labels=labels, wgd_clone_ids=ids, wgd_score=scores,
                            normal_reference_mask=used)
    except (ValueError, TypeError, KeyError, OSError) as exc:
        print('input/output rejected: ' + str(exc), file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
