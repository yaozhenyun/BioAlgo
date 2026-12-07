import os

for _key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS',
             'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'

import argparse
import heapq
import json
from dataclasses import dataclass

import numpy as np
from scipy.special import expit, logsumexp, ndtr

GENE_PANEL = 512
BIN_PANEL = 256
ROW_PANEL = 512
EDGE_PANEL = 128
LOG2 = np.log(2.0)


def blocks(n, step):
    for start in range(0, n, step):
        yield start, min(start + step, n)


def diagnostic(mid, selected, eligible, changed, **extra):
    data = dict(stage='intervention', mechanism_id=int(mid), selected=int(selected),
                eligible=int(eligible), changed=int(changed))
    data.update({key: float(value) for key, value in extra.items()})
    print('[bioalgo-diagnostic] ' + json.dumps(data, allow_nan=False))


@dataclass
class Calibration:
    R: np.ndarray
    r: np.ndarray
    N: np.ndarray
    s: np.ndarray


def depth_vectors(x, mask, genes):
    S, G = x.shape
    depth = np.zeros(S, dtype=np.float64)
    assay = np.zeros(S, dtype=np.int64)
    for a, b in blocks(S, ROW_PANEL):
        for l, h in blocks(G, GENE_PANEL):
            gg = genes[l:h]
            m = mask[a:b, gg]
            depth[a:b] += np.sum(x[a:b, gg], axis=1, where=m, dtype=np.float64)
            assay[a:b] += np.count_nonzero(m, axis=1)
    t = np.zeros(S, dtype=np.float64)
    np.divide(depth, assay, out=t, where=depth > 0)
    return depth, t


def fit_template(x, mask, genes, rows, t, fallback=None):
    G = len(genes)
    f = np.full(G, 0.02, dtype=np.float64) if fallback is None else fallback.copy()
    support = np.zeros(G, dtype=np.int64)
    for l, h in blocks(G, GENE_PANEL):
        gg = genes[l:h]
        total = np.zeros(h - l, dtype=np.float64)
        exposure = np.zeros_like(total)
        n = np.zeros(h - l, dtype=np.int64)
        for a, b in blocks(len(rows), ROW_PANEL):
            rr = rows[a:b]
            ix = np.ix_(rr, gg)
            m = mask[ix]
            n += np.count_nonzero(m, axis=0)
            total += np.sum(x[ix], axis=0, where=m, dtype=np.float64)
            exposure += np.sum(m * t[rr, None], axis=0, dtype=np.float64)
        good = n > 0
        f[gg[good]] = np.maximum(0.02, total[good] / exposure[good])
        support[gg] = n
    return f, support


def size_factors(mask, genes, depth, f):
    s = np.zeros(len(depth), dtype=np.float64)
    rows = np.flatnonzero(depth > 0)
    for a, b in blocks(len(rows), ROW_PANEL):
        rr = rows[a:b]
        J = np.zeros(b - a, dtype=np.float64)
        for l, h in blocks(len(genes), GENE_PANEL):
            gg = genes[l:h]
            J += np.sum(mask[np.ix_(rr, gg)] * f[gg], axis=1, dtype=np.float64)
        s[rr] = depth[rr] / J
    return s


def runs(values):
    if not len(values):
        return np.zeros(1, dtype=np.intp)
    return np.r_[0, np.flatnonzero(values[1:] != values[:-1]) + 1, len(values)]


def reduce_groups(sorted_map):
    k = np.r_[0, np.flatnonzero(sorted_map[1:] != sorted_map[:-1]) + 1]
    return k, sorted_map[k]


def log_ratio(c, e, pc):
    return np.clip((np.log1p(c / pc) - np.log1p(e / pc)) / LOG2, -3.0, 3.0)


def bin_constructor(x, mask, genes, mapping, gene_offsets, bin_order, chrom_runs,
                    depth, f, s, final=False):
    S = len(depth)
    B = len(bin_order)
    L = np.zeros((S, B), dtype=np.float32)
    W = np.zeros_like(L)
    call = np.zeros((S, B), dtype=np.bool_)
    rows = np.flatnonzero(depth > 0)
    for l, h in blocks(B, BIN_PANEL):
        start, stop = gene_offsets[l], gene_offsets[h]
        if start == stop:
            continue
        for a, b in blocks(len(rows), ROW_PANEL):
            rr = rows[a:b]
            c = np.zeros((b - a, h - l), dtype=np.float64)
            e = np.zeros_like(c)
            for p, q in blocks(stop - start, GENE_PANEL):
                gg = genes[start + p:start + q]
                k, ids = reduce_groups(mapping[gg])
                ij = np.ix_(rr, gg)
                m = mask[ij]
                c[:, ids - l] += np.add.reduceat(np.where(m, x[ij], 0), k, axis=1, dtype=np.float64)
                e[:, ids - l] += np.add.reduceat(m * f[gg], k, axis=1, dtype=np.float64)
            valid = e > 0
            e *= s[rr, None]
            dest = np.ix_(rr, np.arange(l, h, dtype=np.intp))
            call[dest] = valid
            L[dest] = log_ratio(c, e, 2.0)
            W[dest] = e / (e + 5.0)
    del rows
    U = np.zeros_like(L)
    eligible = changed = 0
    for left, right in zip(chrom_runs[:-1], chrom_runs[1:]):
        for p, q in blocks(right - left, BIN_PANEL):
            lo, hi = left + p, left + q
            h0, h1 = max(left, lo - 8), min(right, hi + 8)
            halo = bin_order[h0:h1]
            target = bin_order[lo:hi]
            for a, b in blocks(S, ROW_PANEL):
                valid = call[a:b, target]
                if not valid.any():
                    continue
                ww = W[a:b, halo].astype(np.float64)
                wl = ww * L[a:b, halo]
                origin = slice(lo - h0, hi - h0)
                sw = ww[:, origin].copy()
                sl = wl[:, origin].copy()
                wings = []
                for sign in (-1, 1):
                    w = np.zeros_like(sw)
                    v = np.zeros_like(sl)
                    for r in range(1, 9):
                        delta = sign * r
                        j0 = max(lo, left - delta)
                        j1 = min(hi, right - delta)
                        if j1 > j0:
                            lhs = slice(j0 - lo, j1 - lo)
                            rhs = slice(j0 + delta - h0, j1 + delta - h0)
                            w[:, lhs] += ww[:, rhs]
                            v[:, lhs] += wl[:, rhs]
                        if r == 2:
                            sw += w
                            sl += v
                    wings.append((w, v))
                (aw, av), (bw, bv) = wings
                mw = ww[:, origin] + aw + bw
                ml = wl[:, origin] + av + bv
                np.divide(sl, sw, out=sl, where=sw > 0)
                np.divide(ml, mw, out=ml, where=mw > 0)
                np.divide(av, aw, out=av, where=aw > 0)
                np.divide(bv, bw, out=bv, where=bw > 0)
                v = np.ones_like(sl)
                both = (aw > 0) & (bw > 0)
                v[both] = 1.0 / (1.0 + ((av[both] - bv[both]) / 0.25) ** 2)
                out = np.where(valid, (sl + v * ml) / (1.0 + v), 0.0).astype(np.float32)
                U[a:b, target] = out
                if final:
                    eligible += np.count_nonzero(valid)
                    changed += np.count_nonzero(valid & (out != L[a:b, target]))
    if final:
        diagnostic(1, eligible, eligible, changed)
    return U, W, call


def quantiles(values, probs):
    return np.quantile(values, probs, method='linear')


def choose_calibration(x, mask, genes, positive, depth, t, supplied, f, pilot, call):
    S, B = pilot.shape
    burden = np.full(S, np.inf, dtype=np.float64)
    for a, b in blocks(S, ROW_PANEL):
        sq = np.zeros(b - a, dtype=np.float64)
        n = np.zeros(b - a, dtype=np.int64)
        for l, h in blocks(B, BIN_PANEL):
            m = call[a:b, l:h]
            v = pilot[a:b, l:h].astype(np.float64)
            sq += np.sum(v * v, axis=1, where=m)
            n += np.count_nonzero(m, axis=1)
        good = positive[a:b] & (n >= max(2, (B + 1) // 2))
        burden[a:b][good] = np.sqrt(sq[good] / n[good])
    defined = np.flatnonzero(np.isfinite(burden))
    R = np.zeros(S, dtype=bool)
    if supplied.any():
        P = np.flatnonzero(supplied & positive)
        R[P] = True
        if len(P) >= 5:
            sums = np.zeros(len(P), dtype=np.float64)
            support = np.zeros(len(P), dtype=np.int64)
            for j in range(B):
                valid = call[P, j]
                if not valid.any():
                    continue
                v = pilot[P[valid], j].astype(np.float64)
                delta = v - quantiles(v, 0.5)
                sums[valid] += delta * delta
                support[valid] += 1
            present = support > 0
            if np.count_nonzero(present) >= 5:
                dist = np.sqrt(sums[present] / support[present])
                center = quantiles(dist, 0.5)
                mad = quantiles(np.abs(dist - center), 0.5)
                R[P[present][dist > center + max(0.15, 3.0 * 1.4826 * mad)]] = False
    elif len(defined) >= 12:
        lo, q, hi = quantiles(burden[defined], (0.20, 0.25, 0.80))
        if hi - lo >= 0.15:
            keep = burden <= min(q, 0.22)
            if np.count_nonzero(keep) >= 3:
                R = keep
    real = bool(R.any())
    if real:
        fit = np.flatnonzero(R)
    elif len(defined):
        rank = np.argsort(burden[defined], kind='stable')
        fit = np.sort(defined[rank[:(len(rank) + 1) // 2]])
    else:
        fit = np.flatnonzero(positive)
    r, nfit = fit_template(x, mask, genes, fit, t, f)
    diagnostic(0, np.count_nonzero(nfit), len(f), np.count_nonzero(r != f))
    return Calibration(R, r, nfit if real else np.zeros_like(nfit), size_factors(mask, genes, depth, r))


def tile_ranges(left, right):
    for lo in range(left, right, 4):
        yield lo, min(right, lo + 4)


def tile_feature(U, call, rows, ids, count_out=None):
    sums = np.zeros(len(rows), dtype=np.float64)
    present = np.zeros(len(rows), dtype=np.int8)
    for j in ids:
        observed = call[rows, j]
        present += observed
        sums += np.where(observed, U[rows, j], 0.0)
    out = np.full(len(rows), np.nan, dtype=np.float64)
    np.divide(sums, present, out=out, where=present >= (len(ids) + 1) // 2)
    if count_out is not None:
        count_out[:] = present
    return out


def distances(features, centers, min_overlap, projection=False):
    n = len(features)
    d = np.full((n, len(centers)), np.inf, dtype=np.float64)
    a = np.zeros_like(d) if projection else None
    finite = np.isfinite(features)
    x = np.where(finite, features, 0.0).astype(np.float64)
    for j, v in enumerate(centers):
        keep = np.isfinite(v)
        u = x[:, keep]
        m = finite[:, keep]
        c = v[keep]
        xx = np.sum(u * u, axis=1)
        yy = np.sum(m * (c * c), axis=1)
        dot = np.sum(u * c, axis=1)
        good = (np.count_nonzero(m, axis=1) >= min_overlap) & (xx > 0) & (yy > 0)
        d[good, j] = np.clip(1.0 - dot[good] / (np.sqrt(xx[good]) * np.sqrt(yy[good])), 0.0, 2.0)
        if projection:
            a[good, j] = dot[good] / yy[good]
    return d, a


CLONE_MIN = 6


def clone_panel(T):
    return min(ROW_PANEL, max(1, 65536 // max(1, T)))


def supported_mean(feat, rows, seed=False):
    T = feat.shape[1]
    votes = np.zeros(T, dtype=np.int64)
    total = np.zeros(T, dtype=np.float64)
    for lo, hi in blocks(len(rows), clone_panel(T)):
        data = feat[rows[lo:hi]]
        observed = np.isfinite(data)
        votes += np.count_nonzero(observed, axis=0)
        total += np.sum(data, axis=0, where=observed, dtype=np.float64)
    center = np.full(T, np.nan, dtype=np.float64)
    floor = max(1 if seed else 3, (len(rows) + 1) // 2)
    np.divide(total, votes, out=center, where=votes >= floor)
    return center


def profile_loss(feat, rows, centers, minimum, support=None, projection=False):
    # Column 0 is the fixed zero anchor. All candidates use the same tiles.
    keep = np.logical_and.reduce([np.isfinite(c) for c in centers])
    if support is not None:
        keep &= support
    indices = np.flatnonzero(keep)
    loss = np.full((len(rows), 1 + len(centers)), np.inf, dtype=np.float64)
    scale = np.zeros(len(rows), dtype=np.float64) if projection else None
    if len(indices) < minimum:
        return loss, scale
    profiles = np.stack([c[indices] for c in centers], axis=1)
    squared = profiles * profiles
    for lo, hi in blocks(len(rows), clone_panel(len(indices))):
        data = feat[rows[lo:hi, None], indices].astype(np.float64)
        observed = np.isfinite(data)
        data[~observed] = 0.0
        n = np.count_nonzero(observed, axis=1)
        energy = np.einsum('ij,ij->i', data, data)
        denom = observed @ squared
        dot = np.maximum(data @ profiles, 0.0)
        slopes = np.divide(dot, denom, out=np.zeros_like(dot), where=denom > 0.0)
        residual = np.maximum(energy[:, None] - dot * slopes, 0.0)
        good = n >= minimum
        loss[lo:hi, 0][good] = energy[good] / n[good]
        loss[lo:hi, 1:][good] = residual[good] / n[good, None]
        if projection:
            scale[lo:hi][good] = slopes[good, 0]
    return loss, scale


def resolved(loss, neutral_margin, runner_margin):
    tumor = loss[:, 1:]
    winner = np.argmin(tumor, axis=1)
    best = tumor[np.arange(len(loss)), winner]
    finite = np.isfinite(loss[:, 0])
    good = finite & (best + 1e-8 < (1.0 - neutral_margin) * loss[:, 0])
    if tumor.shape[1] > 1:
        runner = np.partition(tumor, 1, axis=1)[:, 1]
        good &= runner > (1.0 + runner_margin) * best + 1e-8
    return np.where(good, winner, -1)


def opposed_seeds(feat, rows, parent, minimum):
    loss, scale = profile_loss(feat, rows, [parent], minimum, projection=True)
    comparable = np.isfinite(loss[:, 0])
    best_spread = 0.04
    seeds = None
    # One tile column at a time; the strongest training IQR wins in genomic order.
    for j in np.flatnonzero(np.isfinite(parent)):
        column = feat[rows, j].astype(np.float64)
        observed = np.flatnonzero(comparable & np.isfinite(column))
        if len(observed) < max(2 * CLONE_MIN, (len(rows) + 1) // 2):
            continue
        res = column[observed] - scale[observed] * parent[j]
        low, high = quantiles(res, (0.25, 0.75))
        spread = high - low
        if spread <= best_spread:
            continue
        # Pool disjoint neighborhoods of the opposed residual quartiles.
        n = max(1, len(res) // 8)
        left = np.flatnonzero(res < 0.5 * (low + high))
        right = np.flatnonzero(res > 0.5 * (low + high))
        if min(len(left), len(right)) < n:
            continue
        def near(indices, q):
            error = np.abs(res[indices] - q)
            edge = np.partition(error, n - 1)[n - 1]
            inner = indices[error < edge]
            return np.concatenate((inner, indices[error == edge][:n - len(inner)]))

        i = near(left, low)
        k = near(right, high)
        seeds = rows[observed[i]], rows[observed[k]]
        best_spread = spread
    if seeds is None:
        return None
    return [supported_mean(feat, subset, seed=True) for subset in seeds]


def coherent_contrast(parent, train, validation, adjacent):
    common = np.logical_and.reduce([np.isfinite(c) for c in (parent, *train, *validation)])
    if len(common) < 2 or not np.any(adjacent & common[:-1] & common[1:]):
        return False
    direction = np.where(common, parent, 0.0)
    norm = np.dot(direction, direction)

    def contrast(pair):
        delta = np.zeros(len(common), dtype=np.float64)
        delta[common] = pair[1][common] - pair[0][common]
        if norm > 0.0:
            delta -= direction * (np.dot(delta, direction) / norm)
        return delta

    a = contrast(train)
    b = contrast(validation)
    # Projection alone can spread an isolated difference onto other tiles.
    raw_a = train[1] - train[0]
    raw_b = validation[1] - validation[0]
    for sign in (-1.0, 1.0):
        agree = (common & (sign * a >= 0.04) & (sign * b >= 0.04)
                 & (sign * raw_a >= 0.04) & (sign * raw_b >= 0.04))
        if np.any(adjacent & agree[:-1] & agree[1:]):
            return True
    return False


def try_split(feat, tr, va, parent, minimum, adjacent, compared):
    if min(len(tr), len(va)) < 2 * CLONE_MIN:
        return None
    children = opposed_seeds(feat, tr, parent, minimum)
    if children is None:
        return None
    support = np.isfinite(parent)
    for _ in range(3):
        loss, _ = profile_loss(feat, tr, children, minimum, support=support)
        hard = resolved(loss, 0.05, 0.0)
        subsets = [tr[hard == k] for k in (0, 1)]
        if min(map(len, subsets)) < CLONE_MIN:
            return None
        children = [supported_mean(feat, subset) for subset in subsets]
    tr_loss, _ = profile_loss(feat, tr, children, minimum, support=support)
    hard = resolved(tr_loss, 0.05, 0.0)
    train_groups = [tr[hard == k] for k in (0, 1)]
    if min(map(len, train_groups)) < CLONE_MIN:
        return None
    val_loss, _ = profile_loss(feat, va, [parent, *children], minimum)
    paired = np.isfinite(val_loss[:, 0])
    compared[va[paired]] = True
    if not paired.all():
        return None
    parent_loss = np.minimum(val_loss[:, 0], val_loss[:, 1])
    split_loss = np.minimum(val_loss[:, 0], np.min(val_loss[:, 2:], axis=1))
    gain = parent_loss - split_loss
    se = np.std(gain, ddof=1) / np.sqrt(len(gain))
    if np.mean(gain) <= max(1e-6, 1.5 * se):
        return None
    hard = resolved(val_loss[:, [0, 2, 3]], 0.05, 0.0)
    val_groups = [va[hard == k] for k in (0, 1)]
    if min(map(len, val_groups)) < CLONE_MIN:
        return None
    val_centers = [supported_mean(feat, subset) for subset in val_groups]
    if not coherent_contrast(parent, children, val_centers, adjacent):
        return None
    return children, train_groups, val_groups


def clone_diagnostics(eligible, compared, splits, assigned, separated):
    print('[bioalgo-diagnostic] ' + json.dumps(dict(
        stage='branch_coverage', mechanism_id=2, selected=int(compared),
        eligible=int(eligible)), allow_nan=False))
    print('[bioalgo-diagnostic] ' + json.dumps(dict(
        stage='branch_applied', mechanism_id=2, selected=int(splits),
        entries=int(assigned)), allow_nan=False))
    diagnostic(2, separated, eligible, separated,
               mean_absolute_change=separated / eligible if eligible else 0.0)


FLAT_REL_MARGIN = 0.05
FLAT_ABS_MARGIN = 1e-6
FLAT_RETAIN = 0.5
FLAT_SIGN = 0.04
FLAT_ID = 26


def flat_folds(tiles):
    # Long chromosomes contribute to both sides; short ones are indivisible.
    sides = [[], []]
    bounds = [0] + [j for j in range(1, len(tiles)) if tiles[j][2] != tiles[j-1][2]] + [len(tiles)]
    for left, right in zip(bounds[:-1], bounds[1:]):
        if right - left >= 6:
            mid = (left + right) // 2
            sides[0].extend(range(left, mid - 1))
            sides[1].extend(range(mid + 1, right))
        else:
            sides[int(len(sides[1]) < len(sides[0]))].extend(range(left, right))
    return tuple(np.asarray(side, dtype=np.intp) for side in sides)


def flat_min(q):
    return max(2, (q + 1) // 2)


def flat_panel(feat, counts, inv_width, rows, cols):
    f = feat[np.ix_(rows, cols)].astype(np.float64)
    seen = np.isfinite(f)
    w = counts[np.ix_(rows, cols)] * inv_width[cols]
    w[~seen] = 0.0
    f[~seen] = 0.0
    return f, w


def flat_direction(feat, counts, inv_width, rows, cols):
    total = np.zeros(len(cols))
    weight = np.zeros_like(total)
    for lo, hi in blocks(len(rows), clone_panel(len(cols))):
        f, w = flat_panel(feat, counts, inv_width, rows[lo:hi], cols)
        total += np.einsum('ij,ij->j', w, f)
        weight += w.sum(axis=0)
    return (np.divide(total, weight, out=np.zeros_like(total), where=weight > 0),
            weight > 0)


def flat_residual(feat, counts, inv_width, rows, cols, direction):
    f, w = flat_panel(feat, counts, inv_width, rows, cols)
    m, supported = direction
    w[:, ~supported] = 0.0
    wm = w * m
    num = np.einsum('ij,ij->i', wm, f)
    den = wm @ m
    beta = np.divide(num, den, out=np.zeros_like(num), where=den > 0.0)
    f -= beta[:, None] * m
    return f, w


def flat_assign(feat, counts, inv_width, rows, cols, direction, centers, need):
    hard = np.full(len(rows), -1, dtype=np.intp)
    nearest = np.full(len(rows), np.inf)
    for lo, hi in blocks(len(rows), clone_panel(len(cols))):
        f, w = flat_residual(feat, counts, inv_width, rows[lo:hi], cols, direction)
        for k, c in enumerate(centers):
            keep = np.isfinite(c)
            if np.count_nonzero(keep) < need:
                continue
            support = w[:, keep]
            den = support.sum(axis=1)
            delta = f[:, keep] - c[keep]
            num = np.einsum('ij,ij->i', support, delta * delta)
            good = (np.count_nonzero(support, axis=1) >= need) & (den > 0.0)
            d = np.divide(num, den, out=np.full(hi-lo, np.inf), where=good)
            better = d < nearest[lo:hi]
            nearest[lo:hi][better] = d[better]
            hard[lo:hi][better] = k
    return hard, nearest


def flat_seeds(feat, counts, inv_width, rows, cols, direction, limit, need):
    first = None
    for lo, hi in blocks(len(rows), clone_panel(len(cols))):
        _, w = flat_residual(feat, counts, inv_width, rows[lo:hi], cols, direction)
        enough = np.flatnonzero(np.count_nonzero(w, axis=1) >= need)
        if len(enough):
            first = lo + int(enough[0])
            break
    seeds = []
    if first is None:
        return seeds
    nearest = np.full(len(rows), np.inf)
    available = np.ones(len(rows), dtype=bool)
    ix = first
    for _ in range(limit):
        f, w = flat_residual(feat, counts, inv_width, rows[ix:ix+1], cols, direction)
        c = np.where(w[0] > 0, f[0], np.nan)
        seeds.append(c)
        if len(seeds) == limit:
            break
        _, d = flat_assign(feat, counts, inv_width, rows, cols, direction, [c], need)
        np.minimum(nearest, d, out=nearest)
        available[ix] = False
        candidates = np.flatnonzero(available & np.isfinite(nearest))
        if not len(candidates):
            break
        ix = int(candidates[np.argmax(nearest[candidates])])
    return seeds


def flat_mean(feat, counts, inv_width, rows, cols, direction=None):
    weight = np.zeros(len(cols))
    total = np.zeros_like(weight)
    votes = np.zeros(len(cols), dtype=np.int64)
    for lo, hi in blocks(len(rows), clone_panel(len(cols))):
        r = rows[lo:hi]
        if direction is None:
            f, w = flat_panel(feat, counts, inv_width, r, cols)
        else:
            f, w = flat_residual(feat, counts, inv_width, r, cols, direction)
        weight += w.sum(axis=0)
        total += np.einsum('ij,ij->j', w, f)
        votes += np.count_nonzero(w, axis=0)
    enough = (votes >= max(3, (len(rows) + 1) // 2)) & (weight > 0.0)
    return np.divide(total, weight, out=np.full(len(cols), np.nan), where=enough)


def flat_fit(feat, counts, inv_width, rows, cols, direction, seeds, need):
    if not seeds:
        return None
    centers = seeds
    for _ in range(3):
        hard, _ = flat_assign(feat, counts, inv_width, rows, cols, direction, centers, need)
        groups = [rows[hard == k] for k in range(len(centers))]
        if min(map(len, groups)) < CLONE_MIN:
            return None
        centers = [flat_mean(feat, counts, inv_width, g, cols, direction) for g in groups]
        if any(np.count_nonzero(np.isfinite(c)) < need for c in centers):
            return None
    return hard, centers


def flat_heldout(feat, counts, inv_width, tr, va, discovery, hold, direction, seeds):
    fit = flat_fit(feat, counts, inv_width, tr, discovery, direction, seeds, flat_min(len(discovery)))
    if fit is None:
        return None
    labels, centers = fit
    native = np.stack([flat_mean(feat, counts, inv_width, tr[labels == k], hold)
                       for k in range(len(centers))])
    if np.any(np.count_nonzero(np.isfinite(native), axis=1) < flat_min(len(hold))):
        return None
    valid, _ = flat_assign(feat, counts, inv_width, va, discovery, direction, centers, flat_min(len(discovery)))
    if any(np.count_nonzero(valid == k) < CLONE_MIN for k in range(len(centers))):
        return None
    return valid, native


def flat_compare(feat, counts, inv_width, va, hold, adjacent, prev, trial):
    """Native validation; return pass and scalar support accounting by proposed child.

    Accounting columns are original weight, original entries, retained weight,
    retained entries; row 0 is the full domain, subsequent rows proposed children.
    """
    old_labels, old_centers = prev
    labels, centers = trial
    k, q = centers.shape
    stats = np.zeros((k + 1, 4))
    votes = np.zeros((k, q), dtype=np.int64)
    val_w = np.zeros((k, q))
    val_sum = np.zeros_like(val_w)
    keep_rows = np.zeros(k, dtype=np.int64)
    old_keep_rows = np.zeros(len(old_centers), dtype=np.int64)
    loss_old = loss_new = 0.0
    for lo, hi in blocks(len(va), clone_panel(q)):
        f, w = flat_panel(feat, counts, inv_width, va[lo:hi], hold)
        old_id, new_id = old_labels[lo:hi], labels[lo:hi]
        orig_w = w.sum(axis=1)
        orig_n = np.count_nonzero(w, axis=1)
        # Freeze the observed domain before using either model's predictions.
        old = old_centers[np.maximum(old_id, 0)]
        new = centers[np.maximum(new_id, 0)]
        common = ((w > 0.0) & np.isfinite(old) & np.isfinite(new)
                  & ((old_id >= 0) & (new_id >= 0))[:, None])
        row_ok = np.count_nonzero(common, axis=1) >= flat_min(q)
        common &= row_ok[:, None]
        w[~common] = 0.0
        joint_w = w.sum(axis=1)
        joint_n = np.count_nonzero(common, axis=1)
        stats[0] += (orig_w.sum(), orig_n.sum(), joint_w.sum(), joint_n.sum())
        a = np.where(common, f - old, 0.0)
        b = np.where(common, f - new, 0.0)
        loss_old += np.einsum('ij,ij,ij->', w, a, a)
        loss_new += np.einsum('ij,ij,ij->', w, b, b)
        old_keep_rows += np.bincount(old_id[row_ok], minlength=len(old_centers))
        for j in range(k):
            child = new_id == j
            stats[j+1] += (orig_w[child].sum(), orig_n[child].sum(),
                           joint_w[child].sum(), joint_n[child].sum())
            retained = child & row_ok
            keep_rows[j] += np.count_nonzero(retained)
            wk = w[retained]
            votes[j] += np.count_nonzero(wk, axis=0)
            val_w[j] += wk.sum(axis=0)
            val_sum[j] += np.einsum('ij,ij->j', wk, f[retained])
    if (np.any(keep_rows < CLONE_MIN) or np.any(old_keep_rows < CLONE_MIN)
            or np.any(stats[:, :2] <= 0.0)
            or np.any(stats[:, 2:] < FLAT_RETAIN * stats[:, :2])):
        return False, stats
    weight = stats[0, 2]
    if (loss_old - loss_new) / weight <= max(FLAT_ABS_MARGIN, FLAT_REL_MARGIN * loss_old / weight):
        return False, stats
    enough = (votes >= np.maximum(3, (keep_rows[:, None] + 1)//2)) & (val_w > 0.0)
    val = np.divide(val_sum, val_w, out=np.full_like(val_sum, np.nan), where=enough)
    neighbor = (hold[1:] == hold[:-1] + 1) & adjacent[hold[:-1]]
    for a in range(k):
        for b in range(a):
            fit_delta = centers[a] - centers[b]
            val_delta = val[a] - val[b]
            coherent = False
            for sign in (-1.0, 1.0):
                agree = (sign * fit_delta >= FLAT_SIGN) & (sign * val_delta >= FLAT_SIGN)
                coherent |= bool(np.any(neighbor & agree[:-1] & agree[1:]))
            if not coherent:
                return False, stats
    return True, stats


def flat_proposal(feat, counts, inv_width, tiles, adjacent, tr, va, active, minimum):
    limit = min(4, len(tr) // CLONE_MIN)
    sides = flat_folds(tiles)
    if limit < 2 or len(va) < 2 * CLONE_MIN or min(map(len, sides)) < 2:
        return None, None, (), 'fold_prerequisites'
    passed = np.ones(limit+1, dtype=bool)
    reports = [[None, None] for _ in range(limit+1)]
    comparisons = []
    for fold, (discovery, hold) in enumerate((sides, sides[::-1])):
        direction = flat_direction(feat, counts, inv_width, tr, discovery)
        seeds = flat_seeds(feat, counts, inv_width, tr, discovery, direction, limit, flat_min(len(discovery)))
        prev = None
        for k in range(1, limit+1):
            trial = (flat_heldout(feat, counts, inv_width, tr, va, discovery, hold, direction, seeds[:k])
                     if len(seeds) >= k else None)
            if k >= 2:
                ok = False
                if prev is not None and trial is not None:
                    ok, stats = flat_compare(feat, counts, inv_width, va, hold, adjacent, prev, trial)
                    reports[k][fold] = stats
                    comparisons.append((fold, k, ok, stats))
                passed[k] &= ok
            prev = trial
        del prev, trial, direction, seeds
    chosen = next((k for k in range(2, limit+1) if passed[k]), None)
    if chosen is None:
        attempted = next((r for r in reports[2:] if any(x is not None for x in r)), None)
        return None, attempted, comparisons, 'no_passing_trial'
    cols = np.sort(np.concatenate(sides))
    direction = flat_direction(feat, counts, inv_width, active, cols)
    seeds = flat_seeds(feat, counts, inv_width, active, cols, direction, chosen, flat_min(len(cols)))
    fit = flat_fit(feat, counts, inv_width, active, cols, direction, seeds, flat_min(len(cols))) if len(seeds) == chosen else None
    if fit is None:
        return None, reports[chosen], comparisons, 'full_refit_failed'
    hard, _ = fit
    centers = [supported_mean(feat, active[hard == k]) for k in range(chosen)]
    if np.count_nonzero(np.logical_and.reduce([np.isfinite(c) for c in centers])) < minimum:
        return None, reports[chosen], comparisons, 'full_refit_low_shared_support'
    return centers, reports[chosen], comparisons, None


FLAT_REPORT_PREFIX = '[bioalgo-flat-validation] '


def flat_json(**record):
    print(FLAT_REPORT_PREFIX + json.dumps(record, allow_nan=False))


def flat_report(eligible, admitted, selected=0, reports=None, *,
                comparisons=(), route, reason=None, committed_k=None, surviving=None):
    print('[bioalgo-diagnostic] ' + json.dumps(dict(stage='branch_coverage', mechanism_id=FLAT_ID,
                                                   selected=int(admitted), eligible=int(eligible)), allow_nan=False))
    detail = {}
    if reports is not None:
        fractions = [float(b/a) for r in reports if r is not None
                     for record in r for a, b in zip(record[:2], record[2:]) if a > 0]
        if fractions:
            detail = dict(statistic_min=min(fractions), statistic_median=float(np.median(fractions)),
                          statistic_max=max(fractions), threshold=FLAT_RETAIN)
    diagnostic(FLAT_ID, selected, eligible, selected, **detail)
    flat_json(record='summary', mechanism_id=FLAT_ID, route=route, reason=reason,
              eligible=int(eligible), admitted=int(admitted), finalized=int(selected),
              commitment_fraction=float(selected / eligible) if eligible else None,
              comparisons_computed=int(len(comparisons)), committed_k=committed_k,
              surviving_children=surviving)
    for fold, k, verdict, stats in comparisons:
        for index, (ow, on, rw, rn) in enumerate(stats):
            ow, rw = float(ow), float(rw)
            on, rn = int(on), int(rn)
            flat_json(record='comparison', mechanism_id=FLAT_ID,
                      discovery_side=int(fold), holdout_side=int(1 - fold),
                      trial_k=int(k), comparator_k=int(k - 1),
                      child=None if index == 0 else int(index - 1),
                      original_entries=on, retained_entries=rn,
                      original_weight=ow, retained_weight=rw,
                      entry_retention=float(rn / on) if on else None,
                      weight_retention=float(rw / ow) if ow else None,
                      verdict=bool(verdict), committed=bool(k == committed_k))


def native_finish(feat, active, rows, centers, minimum, panel, labels, amplitude, distance,
                  require_all=False, survival_audit=None):
    sizes = np.zeros(len(centers), dtype=np.int64)
    for lo, hi in blocks(len(active), panel):
        ids = active[lo:hi]
        loss, _ = profile_loss(feat, ids, centers, minimum)
        winners = resolved(loss, 0.20, 0.10)
        winners[loss[:, 0] < 0.12 ** 2] = -1
        for k, center in enumerate(centers):
            subset = ids[winners == k]
            if len(subset) == 0:
                continue
            d, a = distances(feat[subset], [center], minimum, projection=True)
            good = (d[:, 0] <= 0.12) & (a[:, 0] >= 0.60)
            mapped = rows[subset[good]]
            labels[mapped] = k
            amplitude[mapped] = a[good, 0]
            distance[mapped] = d[good, 0]
            sizes[k] += len(mapped)
    survives = sizes >= CLONE_MIN
    if survival_audit is not None:
        survival_audit.append(int(np.count_nonzero(survives)))
    if require_all and not survives.all():
        labels.fill(-1)
        amplitude.fill(0.0)
        distance.fill(np.inf)
        return None
    K = int(np.count_nonzero(survives))
    remap = np.full(len(centers), -1, dtype=np.int32)
    remap[survives] = np.arange(K, dtype=np.int32)
    assigned = labels >= 0
    labels[assigned] = remap[labels[assigned]]
    amplitude[labels < 0] = 0.0
    distance[labels < 0] = np.inf
    return K


def flat_prospective_checks():
    # Opt-in by a review harness only: no fixtures are called from inference.
    from contextlib import redirect_stdout
    from io import StringIO
    from pathlib import Path
    import sys
    from tempfile import TemporaryDirectory
    from types import SimpleNamespace
    from unittest.mock import patch

    def reject_constant(token):
        raise ValueError(token)

    def records(log, prefix=FLAT_REPORT_PREFIX):
        return [json.loads(line[len(prefix):], parse_constant=reject_constant)
                for line in log.getvalue().splitlines() if line.startswith(prefix)]

    production_compare = flat_compare

    def observe_commit_support(expected):
        # The fixture commits k=2. Its two 2-vs-1 calls occur in discovery-side
        # order, irrespective of whether any larger k was tried.
        def compare(feat, counts, inv_width, va, hold, adjacent, prev, trial):
            old_id, old_model = prev
            trial_id, trial_model = trial
            if len(old_model) == 1 and len(trial_model) == 2:
                fold = len(expected) // 3
                assert fold < 2 and len(old_id) == len(trial_id) == len(va)
                ix = np.ix_(va, hold)
                weight = counts[ix] * inv_width[hold]
                original = weight > 0
                assert np.isfinite(feat[ix][original]).all()

                def finite_prediction(ids, model):
                    held = model if model.shape[1] == len(hold) else model[:, hold]
                    return (ids[:, None] >= 0) & np.isfinite(held[ids.clip(0)])

                joint = (original & finite_prediction(old_id, old_model)
                         & finite_prediction(trial_id, trial_model))
                retained = joint & (np.count_nonzero(joint, axis=1) >= flat_min(len(hold)))[:, None]
                for child in (None, 0, 1):
                    domain = slice(None) if child is None else trial_id == child
                    a, b, w = original[domain], retained[domain], weight[domain]
                    expected[fold, child] = (np.count_nonzero(a), np.count_nonzero(b),
                                             w[a].sum(), w[b].sum())
            return production_compare(feat, counts, inv_width, va, hold, adjacent, prev, trial)
        return compare

    def check_commit(log, eligible, assigned, expected):
        summary, *details = records(log)
        assert summary['route'] == 'committed' and summary['committed_k'] == 2
        assert summary['surviving_children'] == 2
        assert summary['eligible'] == eligible and summary['finalized'] == assigned
        assert assigned > 0 and summary['admitted'] >= assigned
        assert summary['commitment_fraction'] == assigned / eligible
        committed = [d for d in details if d['committed']]
        keys = {(fold, child) for fold in range(2) for child in (None, 0, 1)}
        assert len(committed) == len(keys) and set(expected) == keys
        assert {(d['discovery_side'], d['child']) for d in committed} == keys
        for d in committed:
            fold = d['discovery_side']
            assert d['holdout_side'] == 1 - fold
            assert d['verdict'] and d['trial_k'] == 2 and d['comparator_k'] == 1
            assert (d['original_entries'], d['retained_entries'],
                    d['original_weight'], d['retained_weight']) == expected[fold, d['child']]
            assert d['original_entries'] == d['retained_entries'] > 0
            assert d['original_weight'] == d['retained_weight'] > 0
        coverage = [d for d in records(log, '[bioalgo-diagnostic] ')
                    if d.get('mechanism_id') == FLAT_ID and d['stage'] == 'intervention']
        assert len(coverage) == 1 and coverage[0]['selected'] == assigned

    n = 2 * CLONE_MIN
    counts = np.tile(np.array([4, 3, 2, 1], dtype=np.uint8), (n + 1, 1))
    va = np.arange(n + 1)
    hold = np.arange(4)
    adjacent = np.ones(3, dtype=bool)
    inv = np.full(4, 0.25)
    labels = np.repeat(np.arange(2), CLONE_MIN)
    centers = np.array([[0.3, 0.3, -0.3, -0.3], [-0.3, -0.3, 0.3, 0.3]], dtype=np.float32)
    feat = np.vstack((centers[labels], centers[0]))
    clean = np.r_[labels, 0]
    unresolved = np.r_[labels, -1]
    old_id = np.zeros(n + 1, dtype=np.intp)
    old_centers = np.zeros((1, 4))
    prev = (old_id, old_centers)
    unsupported = centers.copy()
    unsupported[1] = np.nan
    for ids, model, expected_verdict in ((clean, centers, True),
                                          (unresolved, unsupported, False),
                                          (np.zeros_like(clean), centers, False)):
        verdict, stats = flat_compare(feat, counts, inv, va, hold, adjacent, prev, (ids, model))
        assert verdict == expected_verdict
        log = StringIO()
        with redirect_stdout(log):
            flat_report(len(va), len(va), route='fallback', reason='fixture',
                        comparisons=((1, 2, verdict, stats),))
        summary, *details = records(log)
        assert summary['comparisons_computed'] == 1 and summary['finalized'] == 0
        assert len(details) == 3
        weight = counts[:, hold] * inv[hold]
        original = np.isfinite(feat[:, hold]) & (weight > 0)
        joint = original & (ids[:, None] >= 0) & np.isfinite(model[ids.clip(0)])
        joint &= (joint.sum(axis=1) >= flat_min(len(hold)))[:, None]
        for j, d in enumerate(details):
            domain = np.ones(len(va), dtype=bool) if j == 0 else (ids == j - 1)
            a, b = original & domain[:, None], joint & domain[:, None]
            assert d['child'] == (None if j == 0 else j - 1)
            assert d['discovery_side'] == 1 and d['holdout_side'] == 0
            assert d['comparator_k'] == 1 and d['verdict'] is expected_verdict and not d['committed']
            assert (d['original_entries'], d['retained_entries']) == (a.sum(), b.sum())
            assert (d['original_weight'], d['retained_weight']) == (weight[a].sum(), weight[b].sum())
            assert d['entry_retention'] == (b.sum() / a.sum() if a.any() else None)
            assert d['weight_retention'] == (weight[b].sum() / weight[a].sum() if a.any() else None)

    m = max(12, 2 * CLONE_MIN)
    axis = np.arange(40)
    chrom = np.array([0, 40])
    positive = np.ones(2 * m, dtype=bool)
    cal = SimpleNamespace(R=np.zeros_like(positive))
    pattern = np.repeat(np.array([1., 1., -1., -1., 1., -1., 1., 1., -1., -1.]), 4)
    native = (0.45 + 0.20 * np.repeat([1., -1.], m)[:, None] * pattern).astype(np.float32)
    present = np.ones_like(native, dtype=bool)
    log = StringIO()
    native_support = {}
    with redirect_stdout(log), patch.dict(globals(), flat_compare=observe_commit_support(native_support)):
        partition = clone_groups(native, present, axis, chrom, positive, cal)
    assert partition[3] == 2
    check_commit(log, 2 * m, int(np.count_nonzero(partition[0] >= 0)), native_support)
    log = StringIO()
    with redirect_stdout(log):
        abstained = clone_groups(native, present, axis, chrom, ~positive, cal)
    assert abstained[3] == 0 and np.all(abstained[0] == -1)
    summary, = records(log)
    assert summary['reason'] == 'zero_eligible' and summary['route'] == 'abstained'
    assert summary['comparisons_computed'] == summary['finalized'] == 0
    assert summary['commitment_fraction'] is summary['surviving_children'] is None

    # Public-format NPZ, no truth; call the same argument parser and serializer as the CLI.
    # Wide opposite-sign blocks survive chromosome smoothing in both directions.
    B, width = 160, 25
    G, S = B * width, 3 * m
    g = np.arange(G)
    bins = np.arange(B)
    sign = np.repeat([1, -1, 1, -1], G // 4)
    x = np.full((S, G), 50, dtype=np.int64)
    x[m:2*m] += 30 * sign
    x[2*m:] -= 30 * sign
    with TemporaryDirectory() as tmp:
        src, dst = Path(tmp) / 'input.npz', Path(tmp) / 'output.npz'
        np.savez_compressed(src, counts=x, count_mask=np.ones_like(x, dtype=bool),
                            chromosomes=np.full(G, '1'), starts=g, ends=g+1,
                            gene_ids=g, spot_ids=np.arange(S), section_ids=np.zeros(S, dtype=int),
                            gene_to_bin=g//width, bin_ids=bins, bin_chromosomes=np.full(B, '1'),
                            bin_starts=bins*width, bin_ends=(bins+1)*width,
                            bin_gene_counts=np.full(B, width), reference_mask=np.arange(S) < m,
                            coordinates=np.zeros((S, 2)), spatial_valid_mask=np.zeros(S, dtype=bool),
                            image_available=False, image_rgb=np.empty((0, 0, 3), dtype=np.uint8),
                            image_coordinates=np.full((S, 2), np.nan), image_mask=np.zeros(S, dtype=bool))
        log = StringIO()
        cli_support = {}
        with (redirect_stdout(log), patch.dict(globals(), flat_compare=observe_commit_support(cli_support)),
              patch.object(sys, 'argv', ['candidate.py', '--input', str(src), '--output', str(dst)])):
            main()
        with np.load(dst, allow_pickle=False) as result:
            assert set(result.files) == {'relative_cna', 'callable_mask', 'clone_labels',
                                         'normal_reference_mask', 'wgd_clone_ids', 'wgd_score'}
            eligible = int(np.count_nonzero(~result['normal_reference_mask']))
            assigned = int(np.count_nonzero(result['clone_labels'] >= 0))
        check_commit(log, eligible, assigned, cli_support)


def clone_groups(U, call, bin_order, chrom_runs, positive, cal):
    S = len(positive)
    labels = np.full(S, -1, dtype=np.int32)
    amplitude = np.zeros(S, dtype=np.float64)
    distance = np.full(S, np.inf, dtype=np.float64)
    # Half assignment depends on the original spot axis, before count-dependent filtering.
    rows = np.flatnonzero(positive & ~cal.R)
    eligible = len(rows)
    tiles = [(lo, hi, chrom) for chrom, (left, right) in enumerate(zip(chrom_runs[:-1], chrom_runs[1:]))
             for lo, hi in tile_ranges(left, right)]
    T = len(tiles)
    if eligible < 12 or T < 2:
        reason = ('zero_eligible' if not eligible else
                  'too_few_eligible' if eligible < 12 else 'too_few_tiles')
        flat_report(eligible, 0, route='abstained', reason=reason)
        clone_diagnostics(eligible, 0, 0, 0, 0)
        return labels, amplitude, distance, 0
    feat = np.empty((eligible, T), dtype=np.float32)
    counts = np.empty((eligible, T), dtype=np.uint8)
    for j, (lo, hi, _) in enumerate(tiles):
        feat[:, j] = tile_feature(U, call, rows, bin_order[lo:hi], counts[:, j])
    adjacent = np.asarray([x[2] == y[2] for x, y in zip(tiles[:-1], tiles[1:])], dtype=bool)
    minimum = max(2, (T + 1) // 2)
    panel = clone_panel(T)
    enough = np.empty(eligible, dtype=bool)
    for lo, hi in blocks(eligible, panel):
        enough[lo:hi] = np.count_nonzero(np.isfinite(feat[lo:hi]), axis=1) >= minimum
    active = np.flatnonzero(enough)
    tr = active[rows[active] % 2 == 0]
    va = active[rows[active] % 2 == 1]
    if len(tr) < CLONE_MIN:
        flat_report(eligible, len(active), route='abstained', reason='too_few_training_rows')
        clone_diagnostics(eligible, 0, 0, 0, 0)
        return labels, amplitude, distance, 0
    root = supported_mean(feat, tr)
    if np.count_nonzero(np.isfinite(root)) < minimum:
        flat_report(eligible, len(active), route='abstained', reason='low_root_support')
        clone_diagnostics(eligible, 0, 0, 0, 0)
        return labels, amplitude, distance, 0

    inv_width = 1.0 / np.asarray([hi-lo for lo, hi, _ in tiles], dtype=np.float64)
    proposal, reports, comparisons, reason = flat_proposal(
        feat, counts, inv_width, tiles, adjacent, tr, va, active, minimum)
    del counts, inv_width
    survival_audit = []
    if proposal is not None:
        accepted = native_finish(feat, active, rows, proposal, minimum, panel, labels, amplitude,
                                 distance, require_all=True, survival_audit=survival_audit)
        if accepted is not None:
            flat_report(eligible, len(active), np.count_nonzero(labels >= 0), reports,
                        comparisons=comparisons, route='committed', committed_k=accepted,
                        surviving=survival_audit[0])
            return labels, amplitude, distance, accepted
        reason = 'native_child_pruned'
    flat_report(eligible, len(active), reports=reports, comparisons=comparisons,
                route='fallback', reason=reason,
                surviving=survival_audit[0] if survival_audit else None)
    del proposal, reports, comparisons

    def residual_mass(ids, center):
        loss, _ = profile_loss(feat, ids, [center], minimum)
        finite = np.isfinite(loss[:, 0])
        return float(np.sum(loss[finite, 1]))

    root_loss, _ = profile_loss(feat, tr, [root], minimum)
    root_members = tr[resolved(root_loss, 0.05, 0.0) == 0]
    del root_loss
    if len(root_members) >= CLONE_MIN:
        improved = supported_mean(feat, root_members)
        if np.count_nonzero(np.isfinite(improved)) >= minimum:
            root = improved
    # Route the whole supported root group to the first split, not just root_members.
    leaves = [(root, tr, va, residual_mass(tr, root))]
    compared = np.zeros(eligible, dtype=bool)
    splits = 0
    while len(leaves) < 6:
        k = max(range(len(leaves)), key=lambda j: leaves[j][3])
        parent, train, valid, _ = leaves[k]
        trial = try_split(feat, train, valid, parent, minimum, adjacent, compared)
        if trial is None:
            break
        children, train_groups, val_groups = trial
        leaves[k:k + 1] = [(c, t, v, residual_mass(t, c))
                            for c, t, v in zip(children, train_groups, val_groups)]
        splits += 1
    centers = [leaf[0] for leaf in leaves]
    del leaves

    # Defer all-row refits until every held-out decision is frozen.
    losses, _ = profile_loss(feat, active, centers, minimum)
    hard = resolved(losses, 0.05, 0.0)
    del losses
    refit = []
    for k, center in enumerate(centers):
        assigned = active[hard == k]
        if len(assigned) < CLONE_MIN:
            break
        fitted = supported_mean(feat, assigned)
        fitted[~np.isfinite(center)] = np.nan
        refit.append(fitted)
    if len(refit) == len(centers):
        joint = np.logical_and.reduce([np.isfinite(c) for c in refit])
        if np.count_nonzero(joint) >= minimum:
            centers = refit
    del hard, refit

    K = native_finish(feat, active, rows, centers, minimum, panel, labels, amplitude, distance)
    final_count = int(np.count_nonzero(labels >= 0))
    # Before subdivision the root has no separated children; after final
    # pruning count membership in a surviving subdivision of that root.
    separated = final_count if splits and K > 1 else 0
    clone_diagnostics(eligible, np.count_nonzero(compared), splits, final_count, separated)
    return labels, amplitude, distance, K


def history_tables():
    z = np.arange(-24, 25, dtype=np.float64) / 8.0
    boundaries = (z[:-1] + z[1:]) * 0.5
    edges = np.r_[-np.inf, boundaries, np.inf]
    n = np.arange(1.0, 9.0)
    q = 1.5 + 0.25 * np.arange(19)
    loc = np.log2(n[None, :] / q[:, None])
    lo = (edges[:-1] - loc[:, :, None]) / 0.16
    hi = (edges[1:] - loc[:, :, None]) / 0.16
    mass = np.where(lo > 0.0, ndtr(-lo) - ndtr(-hi), ndtr(hi) - ndtr(lo))
    emission = 0.90 * mass + 0.10 / 49.0

    def local(center):
        p = np.exp(-1.4 * np.abs(n - center))
        return p / p.sum()

    p0 = local(2)
    early = p0[:4] / p0[:4].sum()
    p1 = 0.65 * local(4) + 0.35 * sum(early[m - 1] * local(2 * m) for m in range(1, 5))
    logp = np.log(np.sum(np.stack((p0, p1))[:, None, :, None] * emission[None, ...], axis=2))
    sq = (z[None, None, :] - loc[:, :, None]) ** 2
    residual = np.stack((np.min(sq[:, :3], axis=1), np.min(sq[:, 1:6], axis=1)))
    return boundaries, logp, residual


def pool_half(x, mask, genes, mapping, cal, rows, C, E):
    for l, h in blocks(len(genes), GENE_PANEL):
        gg = genes[l:h]
        k, ids = reduce_groups(mapping[gg])
        c = np.zeros(len(gg), dtype=np.float64)
        e = np.zeros_like(c)
        for a, b in blocks(len(rows), ROW_PANEL):
            rr = rows[a:b]
            ij = np.ix_(rr, gg)
            m = mask[ij]
            c += np.sum(x[ij], axis=0, where=m, dtype=np.float64)
            e += np.sum(m * cal.s[rr, None], axis=0, dtype=np.float64)
        C[ids] += np.add.reduceat(c, k)
        E[ids] += np.add.reduceat(e * cal.r[gg], k)


def history(x, mask, genes, mapping, cal, labels, a, distance, K, bin_order, chrom_runs):
    scores = np.full(K, np.nan, dtype=np.float64)
    supported = odds_changed = alias_selected = alias_changed = 0
    if K and np.count_nonzero(cal.R) >= 3:
        good_genes = genes[cal.N[genes] >= 2]
        if len(good_genes):
            boundaries, logp, residual = history_tables()
            B = len(bin_order)
            C = np.zeros((K, 2, B), dtype=np.float64)
            E = np.zeros_like(C)
            core_n = np.zeros(K, dtype=np.int64)
            concordant = (a >= 0.85) & (distance <= 0.08)
            for k in range(K):
                core = np.flatnonzero(concordant & (labels == k))
                core_n[k] = len(core)
                if len(core) < 4:
                    continue
                for half in (0, 1):
                    pool_half(x, mask, good_genes, mapping, cal, core[half::2], C[k, half], E[k, half])
            for k in range(K):
                if core_n[k] < 4:
                    continue
                H = np.zeros(49, dtype=np.float64)
                chrom_count = tile_count = 0
                for left, right in zip(chrom_runs[:-1], chrom_runs[1:]):
                    hist = np.zeros_like(H)
                    num = 0
                    for lo, hi in tile_ranges(left, right):
                        ids = bin_order[lo:hi]
                        joint = (E[k, 0, ids] >= 3.0) & (E[k, 1, ids] >= 3.0)
                        if np.count_nonzero(joint) < (hi - lo + 1) // 2:
                            continue
                        ids = ids[joint]
                        h = log_ratio(C[k][:, ids].sum(axis=1), E[k][:, ids].sum(axis=1), 0.5)
                        if abs(h[0] - h[1]) <= 0.25:
                            z = np.searchsorted(boundaries, 0.5 * (h[0] + h[1]), side='left')
                            hist[z] += 1.0
                            num += 1
                    if num:
                        H += hist / num
                        chrom_count += 1
                        tile_count += num
                if chrom_count < 2 or tile_count < 4:
                    continue
                H /= chrom_count
                e = min(12, 2 * chrom_count, tile_count)
                ell = logsumexp(e * np.sum(logp * H, axis=-1), axis=1) - np.log(19.0)
                r = np.sqrt(np.min(np.sum(residual * H, axis=-1), axis=1))
                rho = min(1.0, chrom_count / 4.0) * min(1.0, tile_count / 12.0) * min(1.0, core_n[k] / 16.0)
                delta = expit(np.clip(ell[1] - ell[0], -6.0, 6.0)) - 0.5
                pre_alias = 0.5 + rho * delta
                supported += 1
                odds_changed += int(pre_alias != 0.5)
                if np.all(r <= 0.14):
                    alias_selected += 1
                    rho = min(rho, 0.30)
                scores[k] = 0.5 + rho * delta
                alias_changed += int(scores[k] != pre_alias)
    diagnostic(3, supported, K, odds_changed)
    diagnostic(4, alias_selected, supported, alias_changed, threshold=0.14)
    return scores


def spread_bits(value):
    v = value.astype(np.uint32, copy=True)
    v = (v | v << 8) & np.uint32(0x00FF00FF)
    v = (v | v << 4) & np.uint32(0x0F0F0F0F)
    v = (v | v << 2) & np.uint32(0x33333333)
    return (v | v << 1) & np.uint32(0x55555555)


def morton_order(coords, section_rows):
    xy = coords[section_rows].astype(np.float64, copy=False)
    maximum = np.max(np.abs(xy))
    xy /= maximum if maximum > 0.0 else 1.0
    xy -= np.min(xy, axis=0)
    size = np.max(xy)
    xy /= size if size > 0.0 else 1.0
    quant = np.floor(65535 * np.clip(xy, 0.0, 1.0)).astype(np.uint32)
    key = spread_bits(quant[:, 0]) | (spread_bits(quant[:, 1]) << 1)
    order = np.lexsort((section_rows, key))
    return section_rows[order], xy[order]


def rank_edges(rows, xy, l, h):
    rank = np.arange(l, h, dtype=np.intp)
    offsets = np.r_[np.arange(-8, 0), np.arange(1, 9)]
    candidate = rank[:, None] + offsets
    valid = (candidate >= 0) & (candidate < len(rows))
    np.clip(candidate, 0, len(rows) - 1, out=candidate)
    dx = xy[rank, 0, None] - xy[candidate, 0]
    dy = xy[rank, 1, None] - xy[candidate, 1]
    dist = np.hypot(dx, dy)
    dist[~valid] = np.inf
    donors = rows[candidate]
    pick = np.lexsort((donors, dist), axis=1)[:, :6]
    return np.take_along_axis(donors, pick, axis=1), np.take_along_axis(dist, pick, axis=1)


def gate(distance, scale):
    distance = np.asarray(distance, dtype=np.float64)
    small = distance <= scale
    ratio = np.zeros_like(distance)
    np.divide(distance, scale, out=ratio, where=small)
    np.divide(scale, distance, out=ratio, where=~small)
    ratio *= ratio
    return np.where(small, 1.0, ratio) / (1.0 + ratio)


def describe(image, pixels, ids, F):
    lut = np.log(256.0 / (1.0 + np.arange(256))) / np.log(256.0)
    H, W = image.shape[:2]
    for i in ids:
        px, py = np.floor(pixels[i] + 0.5).astype(np.intp)
        patch = image[max(0, py - 4):min(H, py + 5), max(0, px - 4):min(W, px + 5)]
        u = lut[patch].reshape(-1, 3)
        F[i, :3] = np.mean(u, axis=0)
        F[i, 3] = np.std(u.mean(axis=1), ddof=0)


def edge_weights(U, call, target, donors, dist, pitch, image, pixels, image_ok, F):
    n, k = donors.shape
    common = np.zeros((n, k), dtype=np.int64)
    sq = np.zeros((n, k), dtype=np.float64)
    finite = np.isfinite(dist)
    for j in range(k):
        valid = finite[:, j]
        if not valid.any():
            continue
        ri, rj = target[valid], donors[valid, j]
        pairs = np.zeros(len(ri), dtype=np.int64)
        err = np.zeros(len(ri), dtype=np.float64)
        for lo, hi in blocks(U.shape[1], BIN_PANEL):
            m = call[ri, lo:hi] & call[rj, lo:hi]
            delta = U[ri, lo:hi].astype(np.float64) - U[rj, lo:hi]
            pairs += np.count_nonzero(m, axis=1)
            err += np.sum(delta * delta, axis=1, where=m)
        common[valid, j] = pairs
        sq[valid, j] = err
    keep = finite & (common > 0)
    np.divide(sq, common, out=sq, where=keep)
    base = np.where(keep, gate(dist, pitch) * gate(np.sqrt(sq), 0.30), 0.0)
    paired = np.zeros_like(keep)
    aligned = base
    if image_ok is not None:
        paired = keep & image_ok[target, None] & image_ok[donors]
        ti, dj = np.nonzero(paired)
        if len(ti):
            first, second = target[ti], donors[ti, dj]
            need = np.unique(np.r_[first, second])
            describe(image, pixels, need[~np.isfinite(F[need, 0])], F)
            change = F[first].astype(np.float64) - F[second]
            aligned = base.copy()
            aligned[ti, dj] *= gate(np.sqrt(np.mean(change * change, axis=1)), 0.10)
    return keep, base, aligned, paired


def spatial(U, W, call, positive, coords, sections, spatial_valid, image, pixels, image_mask):
    S, B = U.shape
    eligible = np.count_nonzero(call)
    geom_selected = geom_changed = im_selected = im_changed = 0
    Y = U.copy()
    image_ok = F = None
    if B and image is not None and image.size:
        hh, ww = image.shape[:2]
        image_ok = (image_mask & np.isfinite(pixels[:, 0]) & np.isfinite(pixels[:, 1]) &
                    (pixels[:, 0] >= 0) & (pixels[:, 0] <= ww - 1) &
                    (pixels[:, 1] >= 0) & (pixels[:, 1] <= hh - 1))
        F = np.full((S, 4), np.nan, dtype=np.float32)
    if B:
        admit = positive.copy()
        if spatial_valid is not None:
            admit &= spatial_valid
        admitted = np.flatnonzero(admit)
        for lo, hi in blocks(len(admitted), ROW_PANEL):
            rr = admitted[lo:hi]
            admit[rr] = np.isfinite(coords[rr]).all(axis=1)
        admitted = np.flatnonzero(admit)
        sec = sections[admitted]
        order = np.argsort(sec, kind='stable')
        traversal = admitted[order]
        boundaries = runs(sec[order])
        del sec, order, admitted, admit
        for left, right in zip(boundaries[:-1], boundaries[1:]):
            if right - left < 2:
                continue
            rows, xy = morton_order(coords, traversal[left:right])
            pitch_samples = np.full(len(rows), np.inf, dtype=np.float64)
            for l, h in blocks(len(rows), EDGE_PANEL):
                _, dist = rank_edges(rows, xy, l, h)
                pitch_samples[l:h] = np.min(np.where(dist > 0.0, dist, np.inf), axis=1)
            known = pitch_samples[np.isfinite(pitch_samples)]
            pitch = quantiles(known, 0.5) if len(known) else 1.0
            del known, pitch_samples
            for l, h in blocks(len(rows), EDGE_PANEL):
                target = rows[l:h]
                donors, dist = rank_edges(rows, xy, l, h)
                keep, base, aligned, paired = edge_weights(U, call, target, donors, dist, pitch,
                                                          image, pixels, image_ok, F)
                m = keep.sum(axis=1)
                coeff = np.zeros(len(m), dtype=np.float64)
                np.divide(0.6, m, out=coeff, where=m > 0)
                if not m.any():
                    continue
                has_image = paired.any()
                for lo, hi in blocks(B, BIN_PANEL):
                    valid = call[target, lo:hi]
                    own = U[target, lo:hi]
                    den = np.zeros(own.shape, dtype=np.float64)
                    num = np.zeros_like(den)
                    if has_image:
                        base_den = np.zeros_like(den)
                        base_num = np.zeros_like(den)
                        image_used = np.zeros_like(valid)
                    for j in range(donors.shape[1]):
                        rj = donors[:, j]
                        wj = W[rj, lo:hi].astype(np.float64)
                        uj = U[rj, lo:hi]
                        aw = aligned[:, j, None] * wj
                        den += aw
                        num += aw * uj
                        if has_image:
                            bw = base[:, j, None] * wj
                            base_den += bw
                            base_num += bw * uj
                            image_used |= paired[:, j, None] & call[rj, lo:hi]
                    scale = coeff[:, None]
                    out = ((own + scale * num) / (1.0 + scale * den)).astype(np.float32)
                    active = valid & (den > 0)
                    geom_selected += np.count_nonzero(active)
                    geom_changed += np.count_nonzero(active & (out != own))
                    Y[target, lo:hi] = np.where(valid, out, own)
                    if has_image:
                        withheld = ((own + scale * base_num) / (1.0 + scale * base_den)).astype(np.float32)
                        selected = valid & image_used
                        im_selected += np.count_nonzero(selected)
                        im_changed += np.count_nonzero(selected & (np.abs(out.astype(np.float64) - withheld) > 1e-6))
    for a, b in blocks(S, ROW_PANEL):
        for l, h in blocks(B, BIN_PANEL):
            np.copyto(Y[a:b, l:h], np.float32(np.nan), where=~call[a:b, l:h])
    diagnostic(5, geom_selected, eligible, geom_changed)
    diagnostic(6, im_selected, eligible, im_changed, threshold=1e-6)
    return Y


def run(input_path, output_path):
    with np.load(input_path, allow_pickle=False) as archive:
        x = archive['counts']
        mask = archive['count_mask']
        S, G = x.shape
        B = len(archive['bin_ids'])
        mapping = archive['gene_to_bin']
        genes = np.lexsort((archive['gene_ids'], archive['ends'], archive['starts'], mapping))
        gene_offsets = np.searchsorted(mapping[genes], np.arange(B + 1))
        chrom = archive['bin_chromosomes']
        bin_order = np.lexsort((np.arange(B), archive['bin_ends'], archive['bin_starts'], chrom))
        chrom_runs = runs(chrom[bin_order])
        del chrom
        depth, t = depth_vectors(x, mask, genes)
        positive = depth > 0.0
        supplied = archive['reference_mask'] if 'reference_mask' in archive else np.zeros(S, dtype=bool)
        f, pilot_support = fit_template(x, mask, genes, np.flatnonzero(positive), t)
        pilot_s = size_factors(mask, genes, depth, f)
        pilot, pilot_w, pilot_call = bin_constructor(x, mask, genes, mapping, gene_offsets,
                                                     bin_order, chrom_runs, depth, f, pilot_s)
        del pilot_w, pilot_s, pilot_support
        cal = choose_calibration(x, mask, genes, positive, depth, t, supplied, f, pilot, pilot_call)
        del pilot, pilot_call, t, f, supplied
        U, W, call = bin_constructor(x, mask, genes, mapping, gene_offsets, bin_order,
                                     chrom_runs, depth, cal.r, cal.s, final=True)
        del depth, gene_offsets
        labels, a, d, K = clone_groups(U, call, bin_order, chrom_runs, positive, cal)
        score = history(x, mask, genes, mapping, cal, labels, a, d, K, bin_order, chrom_runs)
        used = cal.R
        del cal, x, mask, genes, mapping, a, d, bin_order, chrom_runs
        available = 'image_available' in archive and bool(archive['image_available'].item())
        image = archive['image_rgb'] if available else None
        pixels = archive['image_coordinates'] if available else None
        image_mask = archive['image_mask'] if available else None
        spatial_valid = archive['spatial_valid_mask'] if 'spatial_valid_mask' in archive else None
        Y = spatial(U, W, call, positive, archive['coordinates'], archive['section_ids'],
                    spatial_valid, image, pixels, image_mask)
        del U, W, image, pixels, image_mask, spatial_valid, positive
    np.savez_compressed(output_path, relative_cna=Y, callable_mask=call,
                        clone_labels=labels, normal_reference_mask=used,
                        wgd_clone_ids=np.arange(K, dtype=np.int32), wgd_score=score)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    run(args.input, args.output)


if __name__ == '__main__':
    main()
