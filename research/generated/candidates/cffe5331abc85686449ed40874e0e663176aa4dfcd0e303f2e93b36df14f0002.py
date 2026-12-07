"""Observation-only host-bin RNA CNA and subclone history inference."""
import os

for _var in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[_var] = '2'

import argparse
import json
import math
import sys
from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import gammaln, logsumexp, xlogy

GRID = np.arange(-8, 9, dtype=np.float64) / 4
RATES = np.exp2(GRID)
LN_RATES = np.log(RATES)
FRACTIONS = np.arange(1, 5, dtype=np.float64) / 4
DILUTED = 1 + (RATES[None, :] - 1) * FRACTIONS[:, None]
LN_DILUTED = np.log(DILUTED)
NEUTRAL = 8
STATES = np.arange(17)[None, :]
MIN_E = np.finfo(np.float32).tiny
I64_MAX = np.iinfo(np.int64).max


def report(stage, mechanism, **fields):
    print('[bioalgo-diagnostic] ' + json.dumps(dict(stage=stage, mechanism_id=mechanism, **fields), allow_nan=False))


@dataclass
class Layout:
    order: np.ndarray
    genes: np.ndarray
    tiles: list
    adj: np.ndarray
    chromosomes: list


@dataclass
class Calibration:
    used: np.ndarray
    a: np.ndarray
    H: np.ndarray
    E: np.ndarray
    F: np.ndarray
    w: np.ndarray


@dataclass
class Fit:
    score: float
    q: np.ndarray
    states: np.ndarray
    support: np.ndarray
    initial_tumor: np.ndarray


def slices(n, size):
    for start in range(0, n, size):
        yield start, min(n, start + size)


def make_layout(obs):
    chr_id = obs['bin_chromosomes']
    b = len(obs['bin_ids'])
    order = np.lexsort((np.arange(b), obs['bin_ends'], obs['bin_starts'], chr_id))
    inv = np.empty(b, dtype=np.intp)
    inv[order] = np.arange(b)
    gbin = inv[obs['gene_to_bin']]
    genes = np.lexsort((obs['gene_ids'], gbin))
    limits = np.r_[0, np.cumsum(np.bincount(gbin, minlength=b), dtype=np.intp)]
    if b and np.any(np.diff(limits) == 0):
        raise ValueError('Host bin map contains an empty bin')
    adj = np.zeros(b, dtype=bool)
    if b:
        chrom = chr_id[order]
        adj[1:] = chrom[1:] == chrom[:-1]
    ends = np.r_[np.flatnonzero(~adj), b] if b else np.array([0])
    tiles = []
    l = 0
    while l < b:
        r = min(b, int(np.searchsorted(limits, limits[l] + 4096, side='right')) - 1)
        if r <= l:
            raise ValueError('Host bin exceeds one gene tile')
        a, z = int(limits[l]), int(limits[r])
        tiles.append((l, r, a, z, limits[l:r] - a))
        l = r
    return Layout(order, genes, tiles, adj, list(zip(ends[:-1], ends[1:])))


def aggregate_pass(counts, mask, rows, layout, dtype):
    Y = np.empty((len(rows), len(layout.order)), dtype=dtype)
    for i, j in slices(len(rows), 32):
        for l, r, a, z, starts in layout.tiles:
            ix = np.ix_(rows[i:j], layout.genes[a:z])
            c = np.where(mask[ix], counts[ix], 0)
            width = int(np.diff(np.r_[starts, z - a]).max())
            if int(c.max(initial=0)) <= I64_MAX // width:
                Y[i:j, l:r] = np.add.reduceat(c, starts, axis=1, dtype=np.int64)
            else:
                exact = np.add.reduceat(c.astype(object), starts, axis=1)
                if dtype == np.int64 and np.any(exact > I64_MAX):
                    return None
                Y[i:j, l:r] = exact.astype(dtype)
    return Y


def aggregate(counts, mask, rows, layout):
    Y = aggregate_pass(counts, mask, rows, layout, np.int64)
    if Y is None:
        # The partial int64 matrix was not returned; reuse the same memory budget.
        Y = aggregate_pass(counts, mask, rows, layout, np.float64)
    return Y, Y.sum(axis=1, dtype=np.float64)


def assayed_total(mask, rows, layout, rates):
    ans = np.zeros(len(rows), dtype=np.float64)
    for _, _, a, z, _ in layout.tiles:
        assayed = mask[np.ix_(rows, layout.genes[a:z])]
        ans += (assayed * rates[a:z]).sum(axis=1, dtype=np.float64)
    return ans


def fit_rates(counts, mask, rows, depth, pool, layout, anchor):
    if not len(pool):
        return anchor
    rates = anchor
    median_depth = float(np.median(depth[pool]))
    for _ in range(2):
        numerator = 32 * anchor
        denominator = np.full(len(anchor), 32., dtype=np.float64)
        for i, j in slices(len(pool), 32):
            take = pool[i:j]
            rr, dd = rows[take], depth[take]
            weights = np.minimum(1., median_depth / dd)
            scale = weights * (dd / assayed_total(mask, rr, layout, rates))
            for _, _, a, z, _ in layout.tiles:
                ix = np.ix_(rr, layout.genes[a:z])
                observed = mask[ix]
                c = np.where(observed, counts[ix], 0)
                numerator[a:z] += (weights[:, None] * c).sum(axis=0, dtype=np.float64)
                denominator[a:z] += (scale[:, None] * observed).sum(axis=0, dtype=np.float64)
        rates = np.maximum(1.e-12, numerator / denominator)
        rates /= rates.sum(dtype=np.float64)
    return rates


def exposure(mask, rows, layout, rates, depth, out=None):
    if out is None:
        out = np.zeros((len(rows), len(layout.order)), dtype=np.float32)
    for i, j in slices(len(rows), 32):
        rr = rows[i:j]
        total = assayed_total(mask, rr, layout, rates)
        scale = np.divide(depth[i:j], total, out=np.zeros_like(total), where=total > 0)
        for l, r, a, z, starts in layout.tiles:
            assayed = mask[np.ix_(rr, layout.genes[a:z])]
            A = np.add.reduceat(assayed * rates[a:z], starts, axis=1)
            ex = scale[:, None] * A
            out[i:j, l:r] = np.where((scale[:, None] > 0) & (A > 0), np.maximum(ex, MIN_E), 0.)
    return out


def window_values(Y, E, rows, l, r):
    ee = E[rows, l:r]
    xsum = ee.sum(axis=1, dtype=np.float64)
    good = (xsum >= 8.) & np.all(ee > 0, axis=1)
    out = np.full(len(rows), np.nan)
    out[good] = np.clip(np.log2((Y[rows[good], l:r].sum(axis=1, dtype=np.float64) + 4.) / (xsum[good] + 4.)), -2., 2.)
    return out


def calibrate(counts, count_mask, supplied, rows, Y, depth, layout):
    pos = np.flatnonzero(depth > 0)
    uniform = np.full(counts.shape[1], 1. / max(1, counts.shape[1]), dtype=np.float64)
    virtual = fit_rates(counts, count_mask, rows, depth, pos, layout, uniform)
    prior_ref = pos[supplied[pos]]
    pilot = fit_rates(counts, count_mask, rows, depth, prior_ref, layout, virtual)
    E = exposure(count_mask, rows, layout, pilot, depth)
    screened = prior_ref if supplied.any() else pos
    n = np.zeros(len(screened), dtype=np.int64)
    u2 = np.zeros(len(screened), dtype=np.float64)
    for a, z in layout.chromosomes:
        for b in range(a, z, 4):
            x = window_values(Y, E, screened, b, min(b + 4, z))
            good = np.isfinite(x)
            n[good] += 1
            u2[good] += x[good] ** 2
    U = np.full(len(screened), np.nan, dtype=np.float64)
    good = n >= 2
    U[good] = np.sqrt(u2[good] / n[good])
    if supplied.any():
        keep = np.ones(len(screened), dtype=bool)
        if np.count_nonzero(good) >= 5:
            median = np.median(U[good])
            mad = np.median(np.abs(U[good] - median))
            keep &= ~(good & (U > max(0.35, median + 3 * max(0.04, mad))))
    else:
        keep = U <= 0.22
        if np.count_nonzero(keep) < 3 or np.count_nonzero(U >= 0.35) < 3:
            keep[:] = False
    retained = screened[keep]
    used = np.zeros(len(rows), dtype=bool)
    used[retained] = True
    rates = fit_rates(counts, count_mask, rows, depth, retained, layout, virtual)
    exposure(count_mask, rows, layout, rates, depth, out=E)
    H = np.zeros(E.shape[1], dtype=np.float64)
    for i, j in slices(len(retained), 32):
        H += E[retained[i:j]].sum(axis=0, dtype=np.float64)
    return Calibration(used, rates, H, E, E > 0, 0.5 + 0.5 * H / (H + 32.))


def groups(rows, section):
    if len(rows):
        rows = rows[np.argsort(section[rows], kind='stable')]
        ids = section[rows]
        cuts = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1, len(rows)]
        for l, r in zip(cuts[:-1], cuts[1:]):
            yield rows[l:r]


def patches(image, xy):
    x, y = xy
    h, w = image.shape[:2]
    if not (np.isfinite(x) and np.isfinite(y) and 0 <= x < w and 0 <= y < h):
        return None
    x, y = math.floor(x + .5), math.floor(y + .5)
    out = []
    for half in (8, 24):
        if x < half or y < half or x + half > w or y + half > h:
            return None
        p = image[y-half:y+half, x-half:x+half, :]
        if np.count_nonzero(p.sum(axis=2, dtype=np.uint16) < 3 * 235) < .2 * p.shape[0] * p.shape[1]:
            return None
        out.append(p)
    return out


def stain(p):
    od = -np.log((p.astype(np.float64) + 1.) / 256.)
    h = od @ np.array([.65, .70, .29])
    return np.r_[od.mean(axis=(0, 1)), h.std(), np.abs(np.diff(h, axis=1)).mean(), np.abs(np.diff(h, axis=0)).mean()]


def resize96(p):
    n = p.shape[0]
    t = np.clip((np.arange(96) + .5) * n / 96 - .5, 0., n - 1.)
    lo = t.astype(np.intp)
    hi = np.minimum(lo + 1, n - 1)
    f = (t - lo).astype(np.float32)
    v = p[lo].astype(np.float32) * (1 - f[:, None, None]) + p[hi].astype(np.float32) * f[:, None, None]
    v = v[:, lo] * (1 - f[None, :, None]) + v[:, hi] * f[None, :, None]
    return ((v / 255. - np.array([.485, .456, .406], dtype=np.float32)) / np.array([.229, .224, .225], dtype=np.float32)).transpose(2, 0, 1)


def encoder_session():
    sys.path.insert(0, '/opt/bioalgo-vision/site')
    import onnxruntime as ort
    settings = ort.SessionOptions()
    settings.intra_op_num_threads = 2
    settings.inter_op_num_threads = 1
    return ort.InferenceSession('/opt/bioalgo-vision/resnet18-v1-7-pooled.onnx', sess_options=settings, providers=['CPUExecutionProvider'])


def descriptors(obs, size, section, mode):
    index = np.full(size, -1, dtype=np.int32)
    if mode not in ('aligned', 'shuffled', 'encoder') or not bool(obs['image_available']):
        return index, None
    image, xy = obs['image_rgb'], obs['image_coordinates']
    valid = np.flatnonzero(obs['image_mask'])
    if mode == 'encoder':
        chosen = [int(i) for i in valid if patches(image, xy[i]) is not None]
        feat = np.empty((len(chosen), 2, 512), dtype=np.float32)
        if chosen:
            sess = encoder_session()
            name = sess.get_inputs()[0].name
            for l, r in slices(len(chosen), 8):
                crops = [resize96(p) for i in chosen[l:r] for p in patches(image, xy[i])]
                emb = sess.run(None, {name: np.ascontiguousarray(crops, dtype=np.float32)})[0].reshape(-1, 512)
                norm = np.linalg.norm(emb, axis=1, keepdims=True)
                np.divide(emb, norm, out=emb, where=norm > 0)
                feat[l:r] = emb.reshape(r-l, 2, 512)
            index[chosen] = np.arange(len(chosen), dtype=np.int32)
    else:
        feat = np.empty((len(valid), 12), dtype=np.float32)
        n = 0
        for i in valid:
            cropped = patches(image, xy[i])
            if cropped is not None:
                feat[n] = np.clip(np.concatenate([stain(p) for p in cropped]) / 2., 0., 1.)
                index[i] = n
                n += 1
        if mode == 'shuffled':
            rng = np.random.default_rng(20261127)
            for rr in groups(np.flatnonzero(index >= 0), section):
                index[rr] = rng.permutation(index[rr])
    return index, feat


def graph(rows, coords, section, valid, index, feat, mode, diagnostic=None):
    n = len(rows)
    if mode == 'rna':
        if diagnostic is not None:
            report('intervention', diagnostic, eligible=0, selected=0, changed=0, mean_absolute_change=0.0)
        return csr_matrix((n, n), dtype=np.float32)
    allowed = valid[rows] & np.isfinite(coords[rows]).all(axis=1)
    parts = []
    opportunities = changed = 0
    abs_change = 0.
    for rr in groups(np.flatnonzero(allowed), section[rows]):
        s = len(rr)
        if s < 2:
            continue
        xy = coords[rows[rr]].astype(np.float64)
        x, y = xy.T
        # Common coordinate rescaling only for extreme finite values, preserving relative distances.
        extreme = np.max(np.abs(xy))
        if extreme > 1.e150:
            xy /= extreme
        lx = np.lexsort((rr, y, x))
        ly = np.lexsort((rr, x, y))
        px = np.empty(s, dtype=np.intp)
        py = np.empty(s, dtype=np.intp)
        px[lx] = np.arange(s)
        py[ly] = np.arange(s)
        edges = np.empty((s, min(6, s-1)), dtype=np.int64)
        width = edges.shape[1]
        for i in range(s):
            a, b = px[i], py[i]
            near = np.union1d(lx[max(0, a-12):a+13], ly[max(0, b-12):b+13])
            near = near[near != i]
            diff = xy[near] - xy[i]
            dist = np.hypot(diff[:, 0], diff[:, 1])
            near = near[np.lexsort((rr[near], dist))[:width]]
            edges[i] = np.minimum(i, near) * s + np.maximum(i, near)
        keys = np.unique(edges.ravel())
        del edges
        u, v = keys // s, keys % s
        diff = xy[u] - xy[v]
        dist = np.hypot(diff[:, 0], diff[:, 1])
        positive = dist[dist > 0]
        scale = np.median(positive) if len(positive) else 1.
        with np.errstate(over='ignore'):
            a = np.exp(-.5 * np.minimum(dist / scale, 8.) ** 2)
        deg = np.bincount(u, weights=a, minlength=s) + np.bincount(v, weights=a, minlength=s)
        w = (a / np.maximum(deg[u], deg[v])).astype(np.float32)
        if feat is not None:
            p, q = index[rows[rr[u]]], index[rows[rr[v]]]
            both = np.flatnonzero((p >= 0) & (q >= 0))
            opportunities += len(both)
            for l, r in slices(len(both), 1024):
                take = both[l:r]
                delta = feat[p[take]] - feat[q[take]]
                if mode == 'encoder':
                    L = np.clip(.5 * np.linalg.norm(delta, axis=2).mean(axis=1), 0., 1.)
                else:
                    L = np.abs(delta).mean(axis=1)
                base = w[take]
                w[take] = base * (1. - .8 * np.minimum(1., L / .20))
                diffw = np.abs(base - w[take])
                changed += int(np.count_nonzero(diffw))
                abs_change += float(diffw.sum(dtype=np.float64))
        parts.append((rr[u], rr[v], w))
    if diagnostic is not None:
        report('intervention', diagnostic, eligible=int(opportunities), selected=int(changed), changed=int(changed), mean_absolute_change=abs_change / max(1, opportunities))
    if not parts:
        return csr_matrix((n, n), dtype=np.float32)
    u, v, w = (np.concatenate(x) for x in zip(*parts))
    return csr_matrix((np.tile(w, 2), (np.r_[u, v], np.r_[v, u])), shape=(n, n), dtype=np.float32)


def best_state(score, changes):
    high = score == score.max(axis=1, keepdims=True)
    low = np.min(np.where(high, changes, np.iinfo(np.int32).max), axis=1, keepdims=True)
    return np.argmax(high & (changes == low), axis=1)


def segments(callable_, adj, penalty, emission):
    """Batched exact max-sum constant switch cost, one byte per backpointer."""
    n, b = callable_.shape
    if not n or not b:
        return np.full((n, b), NEUTRAL, dtype=np.uint8)
    rr = np.arange(n)
    score = np.zeros((n, 17))
    changes = np.zeros((n, 17), dtype=np.int32)
    ptr = np.empty((b, n, 17), dtype=np.uint8)
    terminal = np.empty((b, n), dtype=np.uint8)
    prev_good = np.zeros(n, dtype=bool)
    for l, r in slices(b, 256):
        emissions = emission(l, r)
        for k in range(l, r):
            current = callable_[:, k]
            active = current & prev_good & adj[k]
            if np.any(active):
                win = terminal[k-1].astype(np.intp)
                top = score[rr, win].copy()
                score[rr, win] = -np.inf
                runner = best_state(score, changes)
                score[rr, win] = top
                alt = np.where(STATES == win[:, None], runner[:, None], win[:, None])
                alt_score = score[rr[:, None], alt] - penalty
                alt_n = changes[rr[:, None], alt] + 1
                switch = (alt_score > score) | ((alt_score == score) & ((alt_n < changes) | ((alt_n == changes) & (alt < STATES))))
                ptr[k] = np.where(switch, alt, STATES)
                score = np.where(active[:, None], np.where(switch, alt_score, score), 0.)
                changes = np.where(active[:, None], np.where(switch, alt_n, changes), 0)
            else:
                ptr[k] = STATES
                score.fill(0.)
                changes.fill(0)
            score += emissions[:, k-l, :]
            terminal[k] = best_state(score, changes)
            prev_good = current
    path = np.empty((n, b), dtype=np.uint8)
    state = terminal[-1].copy()
    for k in range(b-1, -1, -1):
        path[:, k] = np.where(callable_[:, k], state, NEUTRAL)
        if k:
            active = adj[k] & callable_[:, k] & callable_[:, k-1]
            state = np.where(active, ptr[k, rr, state], terminal[k-1])
    return path


def pool(Y, E, rows, weights):
    # weights [rows, components] -> [components, bins]. Conversions are per slab.
    a = np.zeros((weights.shape[1], Y.shape[1]), dtype=np.float64)
    b = np.zeros_like(a)
    for l, r in slices(Y.shape[1], 2048):
        for i, j in slices(len(rows), 32):
            w = weights[i:j].T
            take = rows[i:j]
            a[:, l:r] += w @ Y[take, l:r].astype(np.float64)
            b[:, l:r] += w @ E[take, l:r].astype(np.float64)
    return a, b


def hard(q, K):
    if K == 0:
        return np.full(len(q), -1, dtype=np.int32)
    Q = q[:, 1:].reshape(len(q), K, 4).sum(axis=2)
    which = Q.argmax(axis=1)
    highest = Q[np.arange(len(q)), which]
    second = np.partition(Q, K-2, axis=1)[:, K-2] if K > 1 else np.zeros(len(q))
    ok = (highest >= .55) & (highest - np.maximum(second, q[:, 0]) >= .15)
    return np.where(ok, which, -1).astype(np.int32)


def fit_templates(Y, cal, rows, q, layout, frozen_seed=None):
    K = (q.shape[1] - 1) // 4
    b = Y.shape[1]
    py, pe = pool(Y, cal.E, rows, q[:, 1:])
    py, pe = py.reshape(K, 4, b), pe.reshape(K, 4, b)
    support = pe.sum(axis=1) > 0
    def emit(l, r):
        value = py[:, :, l:r].transpose(0, 2, 1) @ LN_DILUTED - pe[:, :, l:r].transpose(0, 2, 1) @ (DILUTED - 1)
        return value * cal.w[None, l:r, None] - .15 * GRID ** 2
    if frozen_seed is None:
        states = segments(support, layout.adj, 4., emit)
    else:
        states = np.full((K, b), NEUTRAL, dtype=np.uint8)
        labels = hard(q, K)
        for k in range(K):
            members = rows[labels == k]
            cut = ~layout.adj.copy()
            cut[1:] |= support[k, 1:] != support[k, :-1]
            for i in members:
                path = frozen_seed[i]
                cut[1:] |= (path[1:] != path[:-1]) & cal.F[i, 1:] & cal.F[i, :-1]
            limits = np.r_[np.flatnonzero(cut), b]
            starts = limits[:-1]
            ok = support[k, starts]
            connect = np.r_[False, ok[1:] & ok[:-1] & layout.adj[starts[1:]]]
            ys = np.add.reduceat(py[k] * cal.w, starts, axis=1).T
            es = np.add.reduceat(pe[k] * cal.w, starts, axis=1).T
            sizes = np.diff(limits)
            def fixed_emit(l, r):
                return (ys[l:r] @ LN_DILUTED - es[l:r] @ (DILUTED - 1) - .15 * sizes[l:r, None] * GRID ** 2)[None, :, :]
            path = segments(ok[None, :], connect, 4., fixed_emit)[0]
            states[k] = np.repeat(path, sizes)
    penalty = .15 * np.sum(GRID[states] ** 2 * support)
    penalty += 4. * np.count_nonzero((states[:, 1:] != states[:, :-1]) & support[:, 1:] & support[:, :-1] & layout.adj[1:])
    return states, support, float(penalty)


def spot_contrast(Y, E, rows, w, theta):
    K, B = theta.shape
    loss = np.zeros((len(rows), 1 + 4*K), dtype=np.float64)
    if not K:
        return loss
    for l, r in slices(B, 2048):
        state = theta[:, l:r]
        logm = LN_DILUTED[:, state].transpose(1, 0, 2).reshape(4*K, r-l).T * w[l:r, None]
        dm = (DILUTED[:, state].transpose(1, 0, 2).reshape(4*K, r-l).T - 1.) * w[l:r, None]
        for i, j in slices(len(rows), 32):
            take = rows[i:j]
            loss[i:j, 1:] += Y[take, l:r].astype(np.float64) @ logm - E[take, l:r].astype(np.float64) @ dm
    return loss


def prior(K):
    return np.full(1, 1.) if not K else np.r_[.5, np.full(4*K, 1. / (8*K))]


def posterior(logits):
    # Numerical positive floor only for vanishing joint probabilities.
    logits -= logits.max(axis=1, keepdims=True)
    p = np.maximum(np.exp(logits), 1.e-280)
    p /= p.sum(axis=1, keepdims=True)
    return p


def assignment_value(q, evidence, G, K):
    Q = q[:, 1:].reshape(len(q), K, 4).sum(axis=2)
    spatial = G @ Q
    val = np.einsum('ij,ij->', q, evidence) - xlogy(q, q).sum(dtype=np.float64)
    return float(val + .3 * np.einsum('ij,ij->', Q, spatial)), spatial


def fit_model(Y, cal, rows, G, q, layout, frozen_seed):
    K = (q.shape[1] - 1) // 4
    initial_tumor = 1. - q[:, 0]
    logprior = np.log(prior(K))
    kpen = 2 * K * np.log1p(len(rows))
    best = None
    last_score = 0.
    old_states = None
    tiny_count = 0
    for t in range(8):
        unchanged = False
        if t == 0 or frozen_seed is None:
            states, support, pen = fit_templates(Y, cal, rows, q, layout, frozen_seed)
            if old_states is not None and np.array_equal(states, old_states):
                unchanged = True
            else:
                evidence = spot_contrast(Y, cal.E, rows, cal.w, states)
                evidence += logprior
        else:
            unchanged = True
        old_val, spatial = assignment_value(q, evidence, G, K)
        logits = evidence.copy()
        logits[:, 1:].reshape(len(q), K, 4)[:] += .6 * spatial[:, :, None]
        update = posterior(logits)
        del logits, spatial
        accepted = False
        for weight in (1., .5, .25, .125):
            trial = update if weight == 1. else (1.-weight)*q + weight*update
            val, _ = assignment_value(trial, evidence, G, K)
            if val >= old_val - 1.e-8:
                accepted = True
                q = trial
                old_val = val
                break
        del trial, update
        score = old_val - pen - kpen
        if best is None or score > best.score:
            best = Fit(score, q, states, support, initial_tumor)
        if t and abs(score-last_score) / (1.+abs(last_score)) <= 1.e-5:
            tiny_count += 1
        else:
            tiny_count = 0
        if tiny_count >= 2 or (not accepted and unchanged):
            break
        last_score, old_states = score, states
    if frozen_seed is None:
        states, support, pen = fit_templates(Y, cal, rows, best.q, layout)
        if not np.array_equal(states, best.states):
            evidence = spot_contrast(Y, cal.E, rows, cal.w, states)
            evidence += logprior
            val, _ = assignment_value(best.q, evidence, G, K)
            if val - pen - kpen > best.score:
                best = Fit(val-pen-kpen, best.q, states, support, initial_tumor)
    return best


def reduction(fit, layout):
    K = fit.states.shape[0]
    labels = hard(fit.q, K)
    size = np.bincount(labels[labels >= 0], minlength=K)
    state = fit.states.astype(np.int16) - NEUTRAL
    paired = layout.adj[1:] & fit.support[:, :-1] & fit.support[:, 1:]
    individual = (size >= 3) & np.any(paired & (state[:, :-1] * state[:, 1:] > 0), axis=1)
    bad = np.flatnonzero(~individual)
    if len(bad):
        return int(bad[np.argmin(size[bad])]), -1
    for k in range(K):
        for j in range(k+1, K):
            d = state[k]-state[j]
            if not np.any(paired[k] & paired[j] & (d[:-1] * d[1:] > 0)):
                return j, k
    return None


def reduced_q(q, remove, into):
    K = (q.shape[1]-1)//4
    old = q[:, 1:].reshape(len(q), K, 4)
    out = np.empty((len(q), 1+4*(K-1)), dtype=np.float64)
    out[:, 0] = q[:, 0]
    if into < 0:
        out[:, 0] += old[:, remove].sum(axis=1)
    kk = 0
    for k in range(K):
        if k != remove:
            out[:, 1+4*kk:5+4*kk] = old[:, k] + old[:, remove] if k == into else old[:, k]
            kk += 1
    return out


def scan(Y, E, rows, layout, splitting=False, collect=True):
    active = np.zeros(len(rows), dtype=bool)
    ranked = []
    for a, z in layout.chromosomes:
        for l in range(a, z):
            for width in (2, 4):
                r = l + width
                if r > z:
                    continue
                x = window_values(Y, E, rows, l, r)
                active |= np.abs(x) >= .25
                if not collect:
                    continue
                xv = x[np.isfinite(x)]
                n = len(xv)
                if n < 6 or (splitting and np.ptp(xv) < .5):
                    continue
                median = float(np.median(xv))
                lo = np.count_nonzero(xv < median)
                if lo < 3 or n-lo < 3:
                    continue
                key = (-float(n * np.var(xv)), l, width, median)
                ranked.append(key)
                ranked.sort()
                if len(ranked) > 2:
                    ranked.pop()
    return active, ranked


def seed_side(Y, E, rows, loc):
    _, l, width, median = loc
    x = window_values(Y, E, rows, l, l+width)
    return np.where(np.isfinite(x), np.where(x < median, .8, .2), .5)


def choose_model(Y, cal, rows, G, layout, variant='alternating', frozen_seed=None):
    n, b = len(rows), Y.shape[1]
    null = Fit(0., np.ones((n, 1)), np.empty((0, b), dtype=np.uint8), np.empty((0, b), dtype=bool), np.zeros(n))
    if not n or variant == 'null' or not np.any(layout.adj):
        return null
    def evaluate(start):
        fit = fit_model(Y, cal, rows, G, start, layout, frozen_seed)
        how = reduction(fit, layout)
        if how is None:
            return fit
        if fit.states.shape[0] == 1 or variant == 'no-split-merge':
            return None
        fit = fit_model(Y, cal, rows, G, reduced_q(fit.q, *how), layout, frozen_seed)
        return fit if reduction(fit, layout) is None else None
    active, windows = scan(Y, cal.E, rows, layout, collect=(variant != 'one'))
    mass = np.where(active, .75, .25)
    start = np.column_stack((1.-mass, np.repeat((mass/4.)[:, None], 4, axis=1)))
    best = evaluate(start)
    for loc in windows:
        p = seed_side(Y, cal.E, rows, loc)
        start = np.column_stack((1.-mass, np.repeat((mass*p/4.)[:, None], 4, axis=1), np.repeat((mass*(1.-p)/4.)[:, None], 4, axis=1)))
        fit = evaluate(start)
        if fit is not None and (best is None or (fit.score, -fit.states.shape[0]) > (best.score, -best.states.shape[0])):
            best = fit
    if variant not in ('one', 'no-split-merge'):
        for _ in range(2):
            if best is None or best.states.shape[0] >= 6:
                break
            K = best.states.shape[0]
            labels = hard(best.q, K)
            picked = None
            for k in range(K):
                members = rows[labels == k]
                if len(members) >= 6:
                    _, opts = scan(Y, cal.E, members, layout, splitting=True)
                    if opts:
                        score, l, width, median = opts[0]
                        key = (score, l, width, k, median)
                        if picked is None or key < picked:
                            picked = key
            if picked is None:
                break
            score, l, width, split, median = picked
            p = seed_side(Y, cal.E, rows, (score, l, width, median))[:, None]
            j = 1+4*split
            start = np.column_stack((best.q, (1.-p) * best.q[:, j:j+4]))
            start[:, j:j+4] *= p
            fit = evaluate(start)
            if fit is not None and fit.score > best.score:
                best = fit
            else:
                break
    return best if best is not None and best.score > 0. else null


def local_R(Y, cal, adj, rows, l, r):
    yy = Y[rows, l:r].astype(np.float64)
    ee = cal.E[rows, l:r].astype(np.float64)
    if r > 1:
        b = max(1, l)
        left = cal.F[rows, b-1:r-1] & adj[b:r]
        yy[:, b-l:] += np.where(left, Y[rows, b-1:r-1], 0.)
        ee[:, b-l:] += np.where(left, cal.E[rows, b-1:r-1], 0.)
    b = min(len(adj)-1, r)
    if b > l:
        right = cal.F[rows, l+1:b+1] & adj[l+1:b+1]
        yy[:, :b-l] += np.where(right, Y[rows, l+1:b+1], 0.)
        ee[:, :b-l] += np.where(right, cal.E[rows, l+1:b+1], 0.)
    return np.clip((yy+4.)/(ee+4.), .25, 4.)


def spot_cna(Y, cal, positive, tumor, fit, G, layout, return_paths=False, diagnostics=False):
    s, B = Y.shape
    out = np.full((s, B), NEUTRAL if return_paths else np.nan, dtype=np.uint8 if return_paths else np.float32)
    eligible = 0
    sel_clone = diff_clone = sel_graph = diff_graph = 0
    change_clone = change_graph = 0.
    batch = max(1, min(32, 262144 // max(1, B)))
    K = fit.states.shape[0]
    ptr = G.indptr
    for i, j in slices(len(positive), batch):
        rr = positive[i:j]
        F = cal.F[rr]
        C = Y[rr].astype(np.float64) * cal.w + 2.
        L = cal.E[rr].astype(np.float64) * cal.w + 2.
        if diagnostics:
            eligible += int(np.count_nonzero(F))
        if K:
            qloc = np.searchsorted(tumor, rr)
            own = np.flatnonzero(~cal.used[rr])
            q = fit.q[qloc[own], 1:]
            for l, r in slices(B, 256):
                m = DILUTED[:, fit.states[:, l:r]].transpose(1, 0, 2).reshape(K*4, r-l)
                c0, e0 = C[own, l:r], L[own, l:r]
                a, b = c0 + 4. * (q @ m), e0 + 4. * q.sum(axis=1, keepdims=True)
                if diagnostics:
                    use = F[own, l:r] & (b != e0)
                    delta = np.abs(np.log2(np.clip(a[use]/b[use], .25, 4.)) - np.log2(np.clip(c0[use]/e0[use], .25, 4.)))
                    sel_clone += int(np.count_nonzero(use))
                    diff_clone += int(np.count_nonzero(delta > 1.e-8))
                    change_clone += float(delta.sum())
                C[own, l:r], L[own, l:r] = a, b
        if ptr[j] > ptr[i]:
            local = np.repeat(np.arange(j-i), np.diff(ptr[i:j+1]))
            remote = positive[G.indices[ptr[i]:ptr[j]]]
            weights = G.data[ptr[i]:ptr[j]]
            for l, r in slices(B, 256):
                z = np.log2(local_R(Y, cal, layout.adj, rr, l, r))
                add_c = np.zeros((j-i, r-l))
                add_l = np.zeros_like(add_c)
                for a, b in slices(len(local), 128):
                    owner, other = local[a:b], remote[a:b]
                    R = local_R(Y, cal, layout.adj, other, l, r)
                    gate = np.maximum(0., 1.-np.abs(z[owner]-np.log2(R))/.75)
                    gate *= 2. * weights[a:b, None]
                    gate *= F[owner, l:r] & cal.F[other, l:r]
                    np.add.at(add_c, owner, gate*R)
                    np.add.at(add_l, owner, gate)
                c0, e0 = C[:, l:r], L[:, l:r]
                if diagnostics:
                    use = add_l > 0
                    delta = np.abs(np.log2(np.clip((c0[use]+add_c[use])/(e0[use]+add_l[use]), .25, 4.)) - np.log2(np.clip(c0[use]/e0[use], .25, 4.)))
                    sel_graph += int(np.count_nonzero(use))
                    diff_graph += int(np.count_nonzero(delta > 1.e-8))
                    change_graph += float(delta.sum())
                c0 += add_c
                e0 += add_l
        def emit(l, r):
            return C[:, l:r, None] * LN_RATES - L[:, l:r, None] * (RATES - 1.)
        states = segments(F, layout.adj, 3., emit)
        if return_paths:
            out[rr] = states
        else:
            for irow, row in enumerate(rr):
                call = F[irow]
                path = states[irow]
                split = ~layout.adj.copy()
                split[1:] |= (call[1:] != call[:-1]) | (path[1:] != path[:-1])
                starts = np.flatnonzero(split)
                if len(starts):
                    lograt = np.log2(np.clip(np.add.reduceat(C[irow], starts) / np.add.reduceat(L[irow], starts), .25, 4.))
                    values = np.repeat(lograt, np.diff(np.r_[starts, B]))
                    out[row, layout.order[call]] = values[call].astype(np.float32)
    if diagnostics:
        report('intervention', 5, eligible=eligible, selected=sel_clone, changed=diff_clone, threshold=1.e-8, mean_absolute_change=change_clone/max(1, eligible))
        report('intervention', 6, eligible=eligible, selected=sel_graph, changed=diff_graph, threshold=1.e-8, mean_absolute_change=change_graph/max(1, eligible))
    return out


def endpoint_laws(rho):
    c = np.arange(13)
    p0 = np.exp(-np.abs(c-2)/.8)
    v = c[None, :] - 2*c[:, None]
    p1 = (p0[:, None] * np.where(np.abs(v) <= 12, np.exp(-np.abs(v)/rho), 0.)).sum(axis=0)
    return p0/p0.sum(), p1/p1.sum()


COPY_SCALE = np.arange(1., 8.01, .25)
COPY_RATIO = np.clip(np.arange(13)[None, :] / COPY_SCALE[:, None], .25, 4.)
COPY_M = 1. + (COPY_RATIO[None, :, :] - 1.) * FRACTIONS[:, None, None]
COPY_LOGM = np.log(COPY_M).reshape(4, -1)
COPY_DM = (COPY_M - 1.).reshape(4, -1)


def history_records(Y, cal, rows, qcond, states, layout):
    py, pe = pool(Y, cal.E, rows, qcond)
    available = (cal.H >= 8.) & (pe.sum(axis=0) > 0.)
    records = []
    altered_chromosomes = represented = 0
    for a, z in layout.chromosomes:
        prev = -1
        one_chrom = []
        l = a
        while l < z:
            if not available[l]:
                l += 1
                continue
            r = l+1
            while r < z and available[r] and states[r] == states[l]:
                r += 1
            counts = (py[:, l:r] * cal.w[l:r]).sum(axis=1)
            exposure_ = (pe[:, l:r] * cal.w[l:r]).sum(axis=1)
            total = float(exposure_.sum())
            if total >= 8.:
                temper = min(1., 40./total) / (1. + 16./(8.+cal.H[l:r].mean()))
                one_chrom.append((prev != l, counts, exposure_, temper, states[l] != NEUTRAL))
                prev = r
            l = r
        if one_chrom:
            represented += 1
            altered_chromosomes += int(any(item[4] for item in one_chrom))
            damp = max(1., len(one_chrom)/4.)
            records.extend((reset, c, e, t/damp) for reset, c, e, t, _ in one_chrom)
    return records, represented, altered_chromosomes


def log_history(records, laws):
    logp = np.log(laws)[:, None, :]
    total = np.zeros((len(laws), len(COPY_SCALE)), dtype=np.float64)
    alpha = None
    for l, r in slices(len(records), 64):
        reset, c, e, t = zip(*records[l:r])
        ev = (np.asarray(c) @ COPY_LOGM - np.asarray(e) @ COPY_DM).reshape(r-l, len(COPY_SCALE), 13)
        ev *= np.asarray(t)[:, None, None]
        for brk, emission in zip(reset, ev):
            if brk or alpha is None:
                if alpha is not None:
                    total += logsumexp(alpha, axis=-1)
                alpha = logp + emission
            else:
                alpha = emission + np.logaddexp(np.log(.3) + alpha, np.log(.7) + logsumexp(alpha, axis=-1, keepdims=True) + logp)
    if alpha is not None:
        total += logsumexp(alpha, axis=-1)
    return logsumexp(total, axis=1) - np.log(len(COPY_SCALE))


def subclone_history(Y, cal, tumor, fit, layout, equal_history=False, diagnostics=False):
    K = fit.states.shape[0]
    assigned = hard(fit.q, K)
    labels = np.full(Y.shape[0], -1, dtype=np.int32)
    scores = []
    ds = []
    sufficient_ref = np.count_nonzero(cal.used) >= 2
    h0, _ = endpoint_laws(.75)
    laws = np.stack([h0] + [h0 if equal_history else endpoint_laws(rho)[1] for rho in (.75, 1.25, 2.)])
    for k in range(K):
        ix = np.flatnonzero(assigned == k)
        if len(ix) < 3:
            continue
        labels[tumor[ix]] = len(scores)
        if not sufficient_ref:
            scores.append(np.nan)
            continue
        q = fit.q[ix, 1+4*k:5+4*k]
        conditional = q / q.sum(axis=1, keepdims=True)
        records, represented, altered = history_records(Y, cal, tumor[ix], conditional, fit.states[k], layout)
        if represented < 2:
            scores.append(np.nan)
        elif altered < 2:
            scores.append(.5)
        else:
            log_evidence = log_history(records, laws)
            diffs = log_evidence[1:] - log_evidence[0]
            d = float(diffs.min() if np.all(diffs > 0.) else diffs.max() if np.all(diffs < 0.) else 0.)
            d = float(np.clip(d, -4., 4.))
            ds.append(d)
            scores.append(1. / (1. + math.exp(-d)))
    if diagnostics:
        changes = [abs((1. / (1. + math.exp(-d))) - .5) for d in ds]
        stats = dict(statistic_min=min(ds), statistic_median=float(np.median(ds)), statistic_max=max(ds)) if ds else {}
        report('intervention', 7, eligible=len(scores), selected=len(ds), changed=sum(int(x > 0.) for x in changes), mean_absolute_change=sum(changes)/max(1, len(scores)), **stats)
    return labels, np.arange(len(scores), dtype=np.int32), np.asarray(scores, dtype=np.float64)


def train_rna(counts, mask, supplied, rows, layout, variant):
    Y, depth = aggregate(counts, mask, rows, layout)
    cal = calibrate(counts, mask, supplied[rows], rows, Y, depth, layout)
    positive = np.flatnonzero(depth > 0)
    tumor = np.flatnonzero((depth > 0) & ~cal.used)
    G = csr_matrix((len(tumor), len(tumor)), dtype=np.float32)
    seed = None
    if variant == 'fixed':
        null = choose_model(Y, cal, tumor, G, layout, variant='null')
        seed = spot_cna(Y, cal, positive, tumor, null, csr_matrix((len(positive), len(positive))), layout, return_paths=True)
    fit = choose_model(Y, cal, tumor, G, layout, variant, seed)
    return cal.a, cal.w, fit.states


def thin_row(counts, mask, row, layout, rng):
    B = len(layout.order)
    channel_a = np.zeros(B, dtype=np.int64)
    channel_b = np.zeros(B, dtype=np.int64)
    for l, r, a, z, starts in layout.tiles:
        genes = layout.genes[a:z]
        c = np.where(mask[row, genes], counts[row, genes], 0)
        width = int(np.diff(np.r_[starts, z-a]).max())
        largest = int(c.max(initial=0))
        risky = largest > I64_MAX // width
        if largest <= I64_MAX:
            c = c.astype(np.int64)
            draw = rng.binomial(c, .5)
        else:
            # The sampler accepts signed counts; independent portions add to Binomial(c, .5).
            c = c.astype(object)
            def split_draw(n):
                chunks, tail = divmod(n, I64_MAX)
                return sum(int(rng.binomial(I64_MAX, .5)) for _ in range(chunks)) + int(rng.binomial(tail, .5))
            draw = np.array([split_draw(n) for n in c], dtype=object)
        if risky:
            c = c.astype(object, copy=False)
            draw = draw.astype(object, copy=False)
        aa = np.add.reduceat(draw, starts)
        bb = np.add.reduceat(c - draw, starts)
        if risky and channel_a.dtype != object and (np.any(aa > I64_MAX) or np.any(bb > I64_MAX)):
            channel_a = channel_a.astype(object)
            channel_b = channel_b.astype(object)
        channel_a[l:r] = aa
        channel_b[l:r] = bb
    return channel_a, channel_b


def predictive_row(A, B, mass, w, theta):
    K = theta.shape[0]
    ia = A.sum(dtype=np.float64)
    f = mass > 0
    base = mass[f] / mass[f].sum()
    exposure_a = mass * 0.
    if ia > 0:
        exposure_a[f] = np.maximum(base*ia, MIN_E).astype(np.float32)
    ell = spot_contrast(A[None, :], exposure_a[None, :], np.array([0]), w, theta)
    logits = ell[0] + np.log(prior(K))
    logq = logits - logsumexp(logits)
    p = np.broadcast_to(base, (1+4*K, len(base))).copy()
    if K:
        p[1:] *= DILUTED[:, theta[:, f]].transpose(1, 0, 2).reshape(4*K, -1)
        p /= p.sum(axis=1, keepdims=True)
    by = B[f].astype(np.float64)
    n = by.sum()
    return float(gammaln(n+1.)-gammaln(by+1.).sum() + logsumexp(logq + np.log(p) @ by))


def heldout_comparison(obs, folds=2, seed=19431):
    """Optional orchestrator-side diagnostic. No effect on prediction/selection."""
    if folds < 2:
        raise ValueError('held-out comparison needs at least two folds')
    layout = make_layout(obs)
    counts, mask, supplied = obs['counts'], obs['count_mask'], obs['reference_mask']
    rows = np.arange(len(counts))
    fold = np.empty(len(rows), dtype=np.int32)
    for rr in groups(rows, obs['section_ids']):
        fold[rr] = np.arange(len(rr)) % folds
    result = []
    for k in range(folds):
        train, test = rows[fold != k], rows[fold == k]
        if not len(test):
            continue
        aa, wa, qa = train_rna(counts, mask, supplied, train, layout, 'alternating')
        ab, wb, qb = train_rna(counts, mask, supplied, train, layout, 'fixed')
        totals = [0., 0.]
        molecules = scored = 0
        for row in test:
            rng = np.random.default_rng(np.random.SeedSequence([seed, int(row)]))
            A, B = thin_row(counts, mask, row, layout, rng)
            n = sum(map(int, B))
            if not n:
                continue
            scored += 1
            molecules += n
            for j, (a, w, theta) in enumerate(((aa, wa, qa), (ab, wb, qb))):
                mass = np.zeros(len(A))
                for l, r, g0, g1, starts in layout.tiles:
                    mass[l:r] = np.add.reduceat(mask[row, layout.genes[g0:g1]] * a[g0:g1], starts)
                totals[j] += predictive_row(A, B, mass, w, theta)
        result.append((k, len(test), scored, molecules, totals[0], totals[1]))
    total_b = sum(x[3] for x in result)
    delta = sum(x[4]-x[5] for x in result) / total_b if total_b else None
    return result, delta


def coordinate_control(fit, G):
    """Coordinate-only hard labels, with frozen RNA fit K and no RNA likelihood."""
    K = fit.states.shape[0]
    n = G.shape[0]
    q = np.broadcast_to(prior(K), (n, 1+4*K)).copy()
    if K and n:
        evidence = np.broadcast_to(np.log(prior(K)), q.shape)
        for _ in range(8):
            val, spatial = assignment_value(q, evidence, G, K)
            logits = evidence.copy()
            logits[:, 1:].reshape(n, K, 4)[:] += .6 * spatial[:, :, None]
            proposal = posterior(logits)
            for weight in (1., .5, .25, .125):
                trial = (1.-weight)*q + weight*proposal
                new, _ = assignment_value(trial, evidence, G, K)
                if new >= val-1.e-8:
                    q = trial
                    break
    labels = hard(q, K)
    ids, count = np.unique(labels[labels >= 0], return_counts=True)
    for k in ids[count < 3]:
        labels[labels == k] = -1
    return labels


def run(obs, output, mode='aligned', variant='alternating', equal_history=False):
    layout = make_layout(obs)
    counts, mask = obs['counts'], obs['count_mask']
    s = len(counts)
    rows = np.arange(s)
    Y, depth = aggregate(counts, mask, rows, layout)
    cal = calibrate(counts, mask, obs['reference_mask'], rows, Y, depth, layout)
    del counts, mask
    positive = np.flatnonzero(depth > 0)
    tumor = np.flatnonzero((depth > 0) & ~cal.used)
    coords, section = obs['coordinates'], obs['section_ids']
    valid = obs['spatial_valid_mask'] if 'spatial_valid_mask' in obs else np.ones(s, dtype=bool)
    idx, feat = descriptors(obs, s, section, mode)
    report('baseline', 0, reference_count=int(cal.used.sum()), genes=len(cal.a))
    report('branch_coverage', 4, selected=int(np.count_nonzero(idx >= 0)), eligible=s)
    gm = graph(tumor, coords, section, valid, idx, feat, mode, diagnostic=2)
    seed = None
    if variant == 'fixed':
        null = choose_model(Y, cal, tumor, gm, layout, variant='null')
        seed = spot_cna(Y, cal, positive, tumor, null, csr_matrix((len(positive), len(positive))), layout, return_paths=True)
    fit = choose_model(Y, cal, tumor, gm, layout, variant, seed)
    if len(fit.states):
        delta = np.abs(1. - fit.q[:, 0] - fit.initial_tumor)
        selected = len(tumor)
        changed = int(np.count_nonzero(delta > 1.e-8))
        mean = float(delta.mean())
    else:
        selected = changed = 0
        mean = 0.
    report('intervention', 1, eligible=len(tumor), selected=selected, changed=changed, threshold=1.e-8, mean_absolute_change=mean)
    del gm, seed
    gc = graph(positive, coords, section, valid, idx, feat, mode, diagnostic=3)
    del idx, feat
    rel = spot_cna(Y, cal, positive, tumor, fit, gc, layout, diagnostics=True)
    del gc
    labels, ids, scores = subclone_history(Y, cal, tumor, fit, layout, equal_history, diagnostics=True)
    call = np.empty(cal.F.shape, dtype=bool)
    for l, r in slices(cal.F.shape[1], 64):
        call[:, layout.order[l:r]] = cal.F[:, l:r]
    with open(output, 'wb') as out:
        np.savez_compressed(out, relative_cna=rel, callable_mask=call, normal_reference_mask=cal.used, clone_labels=labels, wgd_clone_ids=ids, wgd_score=scores)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--mode', choices=('aligned', 'rna', 'space', 'shuffled', 'encoder'), default='aligned')
    parser.add_argument('--fit', choices=('alternating', 'fixed', 'null', 'one', 'no-split-merge'), default='alternating')
    parser.add_argument('--equal-history', action='store_true')
    args = parser.parse_args()
    with np.load(args.input, allow_pickle=False) as obs:
        run(obs, args.output, args.mode, args.fit, args.equal_history)


if __name__ == '__main__':
    main()
