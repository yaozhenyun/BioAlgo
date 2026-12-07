"""Mask-aware relative RNA segmentation and separate clone-ancestry scoring."""
import argparse
from dataclasses import dataclass
import json
import os
import sys

# Set before numerical imports (including when used by a source-review harness).
for _env in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[_env] = '2'

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial.distance import cdist
from scipy.special import expit, logsumexp, xlogy

BLOCK = 32
T = np.array([.25, .50, .75, 1.])
TP = np.array([.15, .25, .30, .30])
PURE = np.array([1.])
LN2 = np.log(2.)


def chunks(n, size=BLOCK):
    for l in range(0, n, size):
        yield slice(l, min(l + size, n))


def diag(mid, **fields):
    print('[bioalgo-diagnostic] ' + json.dumps(dict(stage='intervention', mechanism_id=mid, **fields), allow_nan=False), flush=True)


def intervention(mid, selected, eligible, changed, **fields):
    diag(mid, selected=int(selected), eligible=int(eligible), changed=int(changed), **fields)


class Observations:
    def __init__(self, z):
        self.counts = z['counts']
        self.mask = z['count_mask']
        self.s, self.g = self.counts.shape
        self.b = z['bin_ids'].size
        chrom = z['bin_chromosomes']
        self.link = chrom[:-1] == chrom[1:]
        sections = z['section_ids']
        self.order = np.lexsort((np.arange(self.s), z['spot_ids'], sections))
        sorted_sec = sections[self.order]
        sec_edges = np.r_[0, np.flatnonzero(sorted_sec[1:] != sorted_sec[:-1]) + 1, self.s]
        self.sections = tuple(slice(int(l), int(r)) for l, r in zip(sec_edges[:-1], sec_edges[1:]) if r > l)
        self.supplied = z.get('reference_mask', np.zeros(self.s, bool))[self.order]
        host = z['gene_to_bin']
        self.gene_order = np.argsort(z['gene_ids'], kind='stable')
        self.host = host[self.gene_order].astype(np.intp, copy=False)
        self.bin_perm = np.argsort(self.host, kind='stable')
        self.bin_cols = self.gene_order[self.bin_perm]
        sorted_host = self.host[self.bin_perm]
        self.bin_first = (np.r_[0, np.flatnonzero(sorted_host[1:] != sorted_host[:-1]) + 1]
                          if self.g else np.empty(0, np.intp))
        self.nonempty = sorted_host[self.bin_first]

    def roles(self):
        rank = np.empty(self.s, np.intp)
        for sec in self.sections:
            rank[sec] = np.arange(1, sec.stop - sec.start + 1)
        select = rank % 5 == 0
        audit = rank % 5 == 4
        return tuple(np.flatnonzero(m) for m in (~(select | audit), select, audit))

    def release_genes(self):
        self.counts = self.mask = None


@dataclass
class Raw:
    x: np.ndarray
    assayed: np.ndarray
    depth: np.ndarray
    genes_assayed: np.ndarray


def observed_block(obs, rows, cols):
    addr = np.ix_(obs.order[rows], cols)
    m = obs.mask[addr]
    x = obs.counts[addr].astype(np.float64, copy=False)
    np.copyto(x, 0., where=~m)
    return x, m


def aggregate(obs, rows):
    n, b = len(rows), obs.b
    x = np.zeros((n, b), np.float64)
    a = np.zeros((n, b), bool)
    ng = np.zeros(n, np.int64)
    if b and obs.g:
        for sl in chunks(n):
            v, mask = observed_block(obs, rows[sl], obs.bin_cols)
            x[sl, obs.nonempty] = np.add.reduceat(v, obs.bin_first, axis=1)
            a[sl, obs.nonempty] = np.logical_or.reduceat(mask, obs.bin_first, axis=1)
            ng[sl] = mask.sum(axis=1)
            del v, mask
    return Raw(x, a, x.sum(axis=1), ng)


def gene_fit(obs, rows, depth, prior, j, direct=None):
    if len(rows) == 0:
        return prior
    num = np.zeros(obs.g, np.float64)
    den = np.zeros_like(num)
    for sl in chunks(len(rows)):
        x, m = observed_block(obs, rows[sl], obs.gene_order)
        mass = m @ prior
        wt = np.minimum(1., 2000. / depth[sl])
        num += wt @ x
        del x
        den += (wt * depth[sl] / mass) @ m
        if direct is not None:
            direct |= m.any(axis=0)
    num += j * prior
    den += j
    num /= den
    num /= num.sum()
    return num


def assayed_mass(obs, rows, f):
    mass = np.zeros((len(rows), obs.b), np.float64)
    if obs.g and obs.b:
        fs = f[obs.bin_perm]
        for sl in chunks(len(rows)):
            m = obs.mask[np.ix_(obs.order[rows[sl]], obs.bin_cols)]
            mass[sl, obs.nonempty] = np.add.reduceat(m * fs, obs.bin_first, axis=1)
    return mass


def safe_ratio(n, d):
    n, d = np.broadcast_arrays(n, d)
    return np.divide(n, d, out=np.zeros_like(n, dtype=np.float64), where=d > 0.)


def window_sums(x, e, c, link, bounds=None):
    """Radius-two sums; bounds apply at the center, not symmetrically at a gap."""
    y, z = x.copy(), e.copy()
    b = c.shape[1]
    if b < 2:
        return y, z
    pair = c[:, :-1] & c[:, 1:] & link
    if bounds is not None:
        lo, hi = bounds
        idx = np.arange(b)
    for d in range(1, min(2, b - 1) + 1):
        reach = pair if d == 1 else pair[:, :-1] & pair[:, 1:]
        left = right = reach
        if bounds is not None:
            left = reach & (idx[:-d] >= lo[:, d:])
            right = reach & (idx[d:] < hi[:, :-d])
        np.add(y[:, d:], x[:, :-d], out=y[:, d:], where=left)
        np.add(z[:, d:], e[:, :-d], out=z[:, d:], where=left)
        np.add(y[:, :-d], x[:, d:], out=y[:, :-d], where=right)
        np.add(z[:, :-d], e[:, d:], out=z[:, :-d], where=right)
    return y, z


def quantile_rank(n, fifths):
    return (fifths * n + 4) // 5 - 1


def screen_refs(obs, rows, raw, provisional, supplied, positive):
    mass = assayed_mass(obs, rows, provisional)
    u = np.full(len(rows), np.nan)
    # Needed only for the hidden-reference shared-center witness.
    residual = None if supplied.any() else np.full(raw.x.shape, np.nan, dtype=np.float32)
    for sl in chunks(len(rows)):
        e = mass[sl] * safe_ratio(raw.depth[sl], mass[sl].sum(axis=1))[:, None]
        c = raw.assayed[sl] & positive[sl, None]
        y, v = window_sums(raw.x[sl], e, c, obs.link)
        good = c & (v >= 12.)
        log_r = np.log2((y + 6.) / (v + 6.))
        if residual is not None:
            np.copyto(residual[sl], log_r, where=good, casting='unsafe')
        for i in np.flatnonzero(good.sum(axis=1) >= 8):
            u[sl.start + i] = np.median(np.abs(log_r[i, good[i]]))
    available = np.isfinite(u)
    if supplied.any():
        use = supplied & positive
        evaluable = np.flatnonzero(use & available)
        if len(evaluable) >= 4:
            med = np.median(u[evaluable])
            mad = np.median(np.abs(u[evaluable] - med))
            bad = evaluable[u[evaluable] > med + max(.15, 3. * mad)]
            ranked = bad[np.argsort(-u[bad], kind='stable')]
            use[ranked[:3 * int(use.sum()) // 10]] = False
        return use
    use = np.zeros(len(rows), bool)
    count = int(available.sum())
    if count < 3:
        return use
    qu = np.sort(u[available])[quantile_rank(count, 1)]
    quiet = available & (u <= min(.15, qu))
    need = max(3, (count + 19) // 20)
    other = available & ~quiet
    if quiet.sum() < 3 or other.sum() < need:
        return use
    for b in range(obs.b):
        qr = residual[quiet, b]
        qr = qr[np.isfinite(qr)]
        if len(qr) < 3 or abs(np.median(qr)) > np.float32(.15):
            continue
        cr = residual[other, b]
        if (cr >= np.float32(.30)).sum() >= need or (cr <= np.float32(-.30)).sum() >= need:
            return quiet
    return use


@dataclass
class Calibration:
    used: np.ndarray
    f: np.ndarray
    direct: np.ndarray
    split_context: object = None


def calibrate(obs, rows, raw, report=False):
    positive = raw.depth > 0.
    supplied = obs.supplied[rows]
    before = supplied & positive
    f0 = np.full(obs.g, 1. / max(1, obs.g))
    used = np.zeros(len(rows), bool)
    direct = np.zeros(obs.g, bool)
    f = f0
    if obs.g and obs.b and positive.any():
        fv = gene_fit(obs, rows[positive], raw.depth[positive], f0, 200.)
        provisional = gene_fit(obs, rows[before], raw.depth[before], fv, 2000.)
        if not supplied.any() or before.any():
            used = screen_refs(obs, rows, raw, provisional, supplied, positive)
        # Release pilots before the one shared final fit.
        del f, f0, provisional
        f = gene_fit(obs, rows[used], raw.depth[used], fv, 2000., direct)
    if report:
        intervention(0, used.sum(), (before if supplied.any() else positive).sum(), (before ^ used).sum())
    # The supplied-arm flag is input-level; retained support is fit-scope local.
    usable_split_cal = not report and obs.supplied.any() and np.any(used & before) and direct.any()
    return Calibration(used, f, direct, obs if usable_split_cal else None)


@dataclass
class FitData:
    wx: np.ndarray
    we: np.ndarray
    c: np.ndarray
    u: np.ndarray
    active: np.ndarray
    link: np.ndarray
    split_context: object = None


def full_depth(raw, mass, cal, link):
    c = raw.assayed
    c &= raw.depth[:, None] > 0.
    mass *= safe_ratio(raw.depth, mass.sum(axis=1))[:, None]
    x = raw.x
    u = np.full(x.shape, np.nan, dtype=np.float32)
    for sl in chunks(len(x)):
        w = 1. / (1. + .03 * mass[sl])
        x[sl] *= w
        mass[sl] *= w
        y, z = window_sums(x[sl], mass[sl], c[sl], link)
        np.copyto(u[sl], np.log2((y + 6.) / (z + 6.)), where=c[sl], casting='unsafe')
    return FitData(x, mass, c, u, (raw.depth > 0.) & ~cal.used, link, cal.split_context)


@dataclass
class Snapshot:
    r: np.ndarray
    seg: tuple
    q: np.ndarray
    value: float = 0.


def null_snapshot(data):
    return Snapshot(np.ones((0, data.c.shape[1])), (), np.ones((len(data.c), 1)))


def prior_log(k, t):
    if not k:
        return np.zeros(1)
    return np.log(np.r_[.45, np.tile((.55 / k) * (TP if len(t) == 4 else np.ones(1)), k)])


def factors(r, t):
    return (1. + t[None, :, None] * (r[:, None, :] - 1.)).reshape(len(r) * len(t), r.shape[1])


def marginal(q, k, t):
    return q[:, 1:].reshape(len(q), k, len(t)).sum(axis=2)


def joint_logits(x, e, f, k, t):
    logits = np.empty((len(x), 1 + len(f)), np.float64)
    logits[:, 0] = 0.
    if k:
        logits[:, 1:] = x @ np.log(f).T - e @ (f - 1.).T
    logits += prior_log(k, t)
    return logits


def prob(logits, active):
    q = np.exp(logits - logsumexp(logits, axis=1, keepdims=True))
    q[~active] = 0.
    q[~active, 0] = 1.
    return q


def score_and_messages(data, r, q, t, graph):
    k = len(r)
    logits = joint_logits(data.wx, data.we, factors(r, t), k, t)
    if graph is None or not k:
        return logits, None
    return logits, graph @ marginal(q, k, t)


def propose_q(logits, messages, active, t):
    if messages is not None:
        logits = logits.copy()
        logits[:, 1:] += .7 * np.repeat(messages, len(t), axis=1)
    return prob(logits, active)


def runs(ok, link):
    if len(ok):
        joined = ok[:-1] & ok[1:] & link
        yield from zip(np.flatnonzero(ok & ~np.r_[False, joined]),
                       np.flatnonzero(ok & ~np.r_[joined, False]) + 1)


def segment_run(p, v):
    """Restricted exact dynamic program on at most 34 endpoints."""
    n = len(p)
    pp, vv = np.r_[0., np.cumsum(p)], np.r_[0., np.cumsum(v)]
    if n == 1:
        return ((0, 1, float(np.clip((pp[-1] + 2.) / (vv[-1] + 2.), .25, 4.))),)
    cut = np.arange(1, n)
    left, right = np.maximum(0, cut - 2), np.minimum(n, cut + 2)
    contrast = np.abs(np.log2((pp[cut] - pp[left] + 2.) / (vv[cut] - vv[left] + 2.))
                      - np.log2((pp[right] - pp[cut] + 2.) / (vv[right] - vv[cut] + 2.)))
    ends = np.r_[0, np.sort(cut[np.argsort(-contrast, kind='stable')[:32]]), n]
    cp = pp[ends][None, :] - pp[ends][:, None] + 2.
    cv = vv[ends][None, :] - vv[ends][:, None] + 2.
    # Values below the diagonal are never considered and need not be ratios.
    upper = np.triu(np.ones(cp.shape, bool))
    r = np.clip(np.divide(cp, cv, out=np.ones_like(cp), where=upper), .25, 4.)
    gains = cp * np.log(r) - cv * (r - 1.)
    best = np.zeros(len(ends))
    paths = [()]
    for j in range(1, len(ends)):
        scores = best[:j] + gains[:j, j]
        scores[1:] -= 6.
        ties = np.flatnonzero(scores == scores.max())
        i = min(ties, key=lambda u: (len(paths[u]), paths[u]))
        best[j] = scores[i]
        paths.append(paths[i] + (j,))
    path = (0,) + paths[-1]
    return tuple((int(ends[i]), int(ends[j]), r[i, j]) for i, j in zip(path[:-1], path[1:]))


def tumor_stats(n, h, r, t):
    f = factors(r, t).reshape(len(r), len(t), r.shape[1])
    tr = t[None, :, None] * r[:, None, :]
    p = (n.reshape(f.shape) * (tr / f)).sum(axis=1)
    v = (h.reshape(f.shape) * t[None, :, None]).sum(axis=1)
    return p, v


def segment_update(data, old, t):
    weights = np.ascontiguousarray(old.q[:, 1:].T)
    n = weights @ data.wx
    h = weights @ data.we
    p, v = tumor_stats(n, h, old.r, t)
    r = np.ones_like(old.r)
    seg = []
    for k in range(len(r)):
        intervals = []
        for l, u in runs(v[k] > 0., data.link):
            for a, b, ratio in segment_run(p[k, l:u], v[k, l:u]):
                r[k, l+a:l+b] = ratio
                intervals.append((int(l+a), int(l+b)))
        seg.append(tuple(intervals))
    return r, tuple(seg)


def objective(data, r, seg, q, logits, messages, t):
    a = data.active
    v = np.sum(q[a] * logits[a] - xlogy(q[a], q[a]))
    if messages is not None:
        v += .35 * np.sum(marginal(q, len(r), t) * messages)
    for k, intervals in enumerate(seg):
        prev = -1
        for l, u in intervals:
            v += 2. * (np.log(r[k, l]) - (r[k, l] - 1.))
            if l == prev and data.link[l-1]:
                v -= 6.
            prev = u
    return float(v)


def partition(q, k, t):
    return np.argmax(np.column_stack((q[:, 0], marginal(q, k, t))), axis=1)


def fit(data, init, t, graph=None):
    k = len(init.r)
    if not k:
        return init
    logits, msg = score_and_messages(data, init.r, init.q, t, graph)
    old = Snapshot(init.r, init.seg, init.q, objective(data, init.r, init.seg, init.q, logits, msg, t))
    best = old
    near = 0
    prev_part = partition(init.q, k, t).tobytes()
    seen = {prev_part}
    for _ in range(6):
        r, seg = segment_update(data, old, t)
        logits, msg = score_and_messages(data, r, old.q, t, graph)
        q = .5 * (old.q + propose_q(logits, msg, data.active, t))
        new_msg = None if graph is None else graph @ marginal(q, k, t)
        val = objective(data, r, seg, q, logits, new_msg, t)
        scale = max(1., abs(old.value))
        if val < old.value - 1e-8 * scale:
            break
        near = near + 1 if abs(val - old.value) < 1e-6 * scale else 0
        old = Snapshot(r, seg, q, val)
        if val > best.value:
            best = old
        part = partition(q, k, t).tobytes()
        if near >= 2 or (part != prev_part and part in seen):
            break
        seen.add(part)
        prev_part = part
    return best


def supported(data, snap, t):
    k = len(snap.r)
    if not k:
        return np.empty(0, bool)
    strong = np.abs(np.log2(snap.r)) >= .15
    event = (strong[:, :-1] & strong[:, 1:] & data.link).any(axis=1)
    return (marginal(snap.q, k, t).sum(axis=0) >= 3.) & event


def initial(data, mass, t):
    q = np.zeros((len(data.c), len(t) + 1), np.float64)
    q[:, 0] = 1.
    q[data.active, 0] -= mass[data.active]
    q[data.active, 1:] = mass[data.active, None] * (TP if len(t) == 4 else 1.)
    return Snapshot(np.ones((1, data.c.shape[1])), ((),), q)


def event_tails(data, parent_rows, limit, q=None, f=None, cent=None):
    """Keep only the top distinct parent/tail keys, not all window score arrays."""
    top = []
    for k, rows in enumerate(parent_rows):
        for b in np.flatnonzero(data.link):
            if len(rows) < 6:
                break
            use = data.c[rows, b] & data.c[rows, b+1]
            if cent is not None and not np.isfinite(cent[k, b:b+2]).all():
                continue
            take = rows[use]
            n = len(take)
            if n < 6:
                continue
            vals = data.u[take, b:b+2].astype(np.float64)
            if q is not None:
                vals -= np.log2(q[take, :1] + q[take, 1:] @ f[:, b:b+2])
            if cent is not None:
                vals -= cent[k, b:b+2]
            vals = vals.mean(axis=1)
            lo, hi = quantile_rank(n, 1), quantile_rank(n, 4)
            for sign_order, sign in enumerate((1., -1.)):
                sv = sign * vals
                kth = np.partition(sv, (lo, hi))
                span = kth[hi] - kth[lo]
                key = (-span, int(b), sign_order, k)
                if span < .20 or (len(top) == limit and key >= top[-1][0]):
                    continue
                tail = np.sort(take[np.argsort(-sv, kind='stable')[:(n+4)//5]])
                repeated = next((i for i, (key0, r0) in enumerate(top)
                                 if key0[3] == k and np.array_equal(r0, tail)), None)
                if repeated is not None:
                    if top[repeated][0] <= key:
                        continue
                    top.pop(repeated)
                top.append((key, tail))
                top.sort(key=lambda x: x[0])
                del top[limit:]
    return [(key[3], tail) for key, tail in top]


def split(init, parent, tail, t):
    start = 1 + parent * len(t)
    sl = slice(start, start + len(t))
    q = np.pad(init.q, ((0, 0), (0, len(t))))
    q[tail, -len(t):] = .8 * q[tail, sl]
    q[tail, sl] *= .2
    return Snapshot(np.vstack((init.r, init.r[parent])), init.seg + (init.seg[parent],), q)


@dataclass
class SplitCounts:
    proposals: int = 0
    eligible: int = 0
    fit_supported: int = 0
    accepted: int = 0
    accepted_distinct: int = 0
    rows: int = 0
    changed_rows: int = 0
    displacement: float = 0.
    blocks: object = None

    def __post_init__(self):
        self.blocks = []

    def report(self):
        distinct = len(self.blocks)
        intervention(16, distinct, self.eligible, distinct)
        intervention(17, self.eligible, self.proposals, 0)
        intervention(18, self.rows, self.rows, self.changed_rows,
                     mean_absolute_change=self.displacement / max(1, self.rows))
        fields = (dict(statistic_min=int(min(self.blocks)), statistic_max=int(max(self.blocks)),
                       statistic_median=float(np.median(self.blocks))) if distinct else {})
        intervention(19, sum(b >= 2 for b in self.blocks), distinct, 0, **fields)
        intervention(20, self.fit_supported, distinct, 0)
        intervention(21, self.accepted_distinct, self.accepted, 0)


def split_pair(data, init, parent, tail, parent_rows, t, counts):
    """Fit a provisional supported pair, then replace tail membership by RNA odds."""
    counts.proposals += 1
    complement = np.setdiff1d(parent_rows, tail, assume_unique=True)
    if not len(tail) or not len(complement):
        return split(init, parent, tail, t), False
    n, nt = len(init.q), len(t)
    start = 1 + parent * nt
    src = slice(start, start + nt)
    # Reuse the future (K+1)-clone q storage for the provisional two-clone fit.
    q = np.zeros((n, init.q.shape[1] + nt), np.float64)
    q[complement, 1:1+nt] = init.q[complement, src]
    q[tail, 1+nt:1+2*nt] = init.q[tail, src]
    seed_r = np.repeat(init.r[parent:parent+1], 2, axis=0)
    pair = Snapshot(seed_r, (init.seg[parent], init.seg[parent]), q[:, :1+2*nt])
    r_pair, seg_pair = segment_update(data, pair, t)
    # Segment entries are emitted only over supported exposure runs.
    covered = np.zeros_like(r_pair, dtype=bool)
    for j, segments in enumerate(seg_pair):
        for l, u in segments:
            covered[j, l:u] = True
    if not np.all(covered.any(axis=1)):
        del pair, q
        return split(init, parent, tail, t), False
    counts.eligible += 1
    contrast = covered.all(axis=0) & (np.abs(np.log(r_pair[1]) - np.log(r_pair[0])) > 1e-8)
    if not contrast.any():
        del pair, q
        return split(init, parent, tail, t), False
    counts.blocks.append(sum(1 for _ in runs(contrast, data.link)))
    f = factors(r_pair, t)
    f[:, ~contrast] = 1.
    r = np.vstack((init.r, r_pair[1:2]))
    r[parent] = r_pair[0]
    seg = init.seg[:parent] + (seg_pair[0],) + init.seg[parent+1:] + (seg_pair[1],)
    q[:, :init.q.shape[1]] = init.q
    for sl in chunks(n):
        logits = joint_logits(data.wx[sl], data.we[sl], f, 2, t)
        # Equal clone priors cancel at fixed t; expit is stable binary normalization.
        odds = expit(logits[:, 1+nt:] - logits[:, 1:1+nt])
        mass = init.q[sl, src]
        new = odds * mass
        q[sl, -nt:] = new
        q[sl, src] = mass - new
        left, right = np.searchsorted(tail, (sl.start, sl.stop))
        old_daughter = np.zeros_like(new)
        itail = tail[left:right] - sl.start
        old_daughter[itail] = .8 * mass[itail]
        shift = np.abs(new - old_daughter).sum(axis=1)
        eligible = data.active[sl] & (mass.sum(axis=1) > 0.)
        counts.rows += int(eligible.sum())
        counts.changed_rows += int(np.count_nonzero(eligible & (shift > 1e-12)))
        counts.displacement += float(shift[eligible].sum())
    return Snapshot(r, seg, q), True


@dataclass
class ParityData:
    raw: Raw
    mass: np.ndarray


def scoring_data(obs, rows, f):
    return ParityData(aggregate(obs, rows), assayed_mass(obs, rows, f))


def parity_chunk(parity, sl):
    x, a, m = parity.raw.x[sl], parity.raw.assayed[sl], parity.mass[sl]
    da, ma = x[:, ::2].sum(axis=1), m[:, ::2].sum(axis=1)
    eligible = (da > 0.) & (ma > 0.) & a[:, 1::2].any(axis=1)
    nb = int(a[eligible, 1::2].sum())
    xe, me = x[eligible], m[eligible]
    e = me * safe_ratio(da[eligible], ma[eligible])[:, None]
    weight = 1. / (1. + .03 * e)
    return xe * weight, e * weight, nb


def parity_predict(wx, we, f, k, t):
    ja = joint_logits(wx[:, ::2], we[:, ::2], f[:, ::2], k, t)
    return ja - logsumexp(ja, axis=1, keepdims=True)


def held_out(parity, models):
    """Return per-input log-score sums and common denominator, never adaptive truth."""
    fixed = [(len(r), factors(r, t), t) for r, t in models]
    total = np.zeros(len(fixed), np.float64)
    denominator = 0
    for sl in chunks(len(parity.raw.x)):
        wx, we, n = parity_chunk(parity, sl)
        denominator += n
        if not n:
            continue
        for i, (k, f, t) in enumerate(fixed):
            if k:
                log_qa = parity_predict(wx, we, f, k, t)
                b = joint_logits(wx[:, 1::2], we[:, 1::2], f[:, 1::2], k, t) - prior_log(k, t)
                total[i] += logsumexp(log_qa + b, axis=1).sum()
    return total, denominator


EVENT_GAIN = .002  # nats per observed scoring count, not per bin


@dataclass
class EventPair:
    challenger: np.ndarray
    domain: np.ndarray
    runs: int


def daughter_domain(data, cand, parent, t):
    daughters = (parent, len(cand.r) - 1)
    exposure = np.zeros((2, cand.r.shape[1]))
    for sl in chunks(len(data.active)):
        active = data.active[sl]
        if not active.any():
            continue
        q = cand.q[sl]
        w = np.column_stack([q[:, 1+k*len(t):1+(k+1)*len(t)] @ t for k in daughters])
        exposure += w[active].T @ data.we[sl][active]
    a, b = daughters
    good = (exposure > 0.).all(axis=0) & (np.abs(np.log2(cand.r[a]) - np.log2(cand.r[b])) >= .15)
    # Host bounding intervals can overlap. Only host order and chromosome links matter.
    edge = good[:-1] & good[1:] & data.link
    domain = np.zeros_like(good)
    domain[:-1] |= edge
    domain[1:] |= edge
    nrun = int(np.count_nonzero(edge[:1]) + np.count_nonzero(edge[1:] & ~edge[:-1]))
    return EventPair(cand.r, domain, nrun)


def event_halves(obs, f):
    # bin_perm groups the existing canonical gene-ID order stably by host bin.
    group_start = np.repeat(obs.bin_first, np.diff(np.r_[obs.bin_first, obs.g]))
    half = (np.arange(obs.g) - group_start) % 2
    layouts = []
    for side in range(2):
        ix = half == side
        canon = obs.bin_perm[ix]
        bins = obs.host[canon]
        starts = np.r_[0, np.flatnonzero(bins[1:] != bins[:-1]) + 1] if len(bins) else np.empty(0, np.intp)
        layouts.append((obs.bin_cols[ix], bins[starts], starts, f[canon]))
    return tuple(layouts)


def event_half_chunk(obs, rows, layout):
    cols, bins, starts, rates = layout
    x = np.zeros((len(rows), obs.b))
    m = np.zeros_like(x)
    a = np.zeros(x.shape, bool)
    if len(cols):
        v, observed = observed_block(obs, rows, cols)
        x[:, bins] = np.add.reduceat(v, starts, axis=1)
        a[:, bins] = np.logical_or.reduceat(observed, starts, axis=1)
        del v
        m[:, bins] = np.add.reduceat(observed * rates, starts, axis=1)
    return x, m, a


def event_model(r, t):
    f = factors(r, t)
    return f, np.log(f).T, (f - 1.).T, prior_log(len(r), t)


def event_predict(x, e, model):
    f, logf, delta, prior = model
    logits = np.empty((len(x), len(prior)))
    logits[:, 0] = prior[0]
    logits[:, 1:] = x @ logf - e @ delta + prior[1:]
    posterior = np.exp(logits - logsumexp(logits, axis=1, keepdims=True))
    return posterior[:, :1] + posterior[:, 1:] @ f


@dataclass
class EventTotals:
    nats: float = 0.
    counts: float = 0.
    entries: int = 0

    def add(self, delta, x, valid, domain=None):
        if domain is not None:
            valid = valid & domain[None, :]
        self.nats += float(np.sum(delta, where=valid))
        self.counts += float(np.sum(x, where=valid))
        self.entries += int(np.count_nonzero(valid))

    def margin(self):
        return self.nats / self.counts if self.counts > 0. else None

    def report(self):
        out = dict(scoring_counts=self.counts, scoring_entries=self.entries)
        margin = self.margin()
        if margin is not None:
            out['nats_per_count'] = margin
        return out


@dataclass
class EventStep:
    incumbent: np.ndarray
    pairs: tuple
    selection_scores: tuple
    assignment_directions: int
    legacy_margins: tuple
    legacy_choice: int
    choice: int
    compared: bool


def event_score(obs, rows, layouts, incumbent, pairs, t):
    totals = tuple((EventTotals(), EventTotals()) for _ in pairs)
    assignment_directions = 0
    if not pairs or not len(rows):
        return totals, assignment_directions
    base = event_model(incumbent, t)
    alternatives = tuple(event_model(pair.challenger, t) for pair in pairs)
    for sl in chunks(len(rows)):
        half = tuple(event_half_chunk(obs, rows[sl], layout) for layout in layouts)
        for side in range(2):
            xa, ma, _ = half[side]
            xs, ms, assayed = half[1-side]
            depth, mass = xa.sum(axis=1), ma.sum(axis=1)
            good = (depth > 0.) & (mass > 0.)
            assignment_directions += int(good.sum())
            if not good.any():
                continue
            D = (depth[good] / mass[good])[:, None]
            xa, ea = xa[good], ma[good] * D
            xs, ms = xs[good], ms[good]
            common = assayed[good] & (ms > 0.)
            if not common.any():
                continue
            es = D * ms
            before = event_predict(xa, ea, base)
            log_before = np.log(before)
            for (ev, full), pair, model in zip(totals, pairs, alternatives):
                after = event_predict(xa, ea, model)
                # Cancel the shared positive exposure in the log ratio; full means
                # are es*after and es*before. No pseudo-count or depth floor.
                delta = xs * (np.log(after) - log_before) - es * (after - before)
                ev.add(delta, xs, common, pair.domain)
                full.add(delta, xs, common)
    return totals, assignment_directions


def event_report_steps(steps, obs, rows, f):
    reports = []
    audited = []
    layouts = event_halves(obs, f) if steps else None
    for step in steps:
        scores, directions = event_score(obs, rows, layouts, step.incumbent, step.pairs, T)
        pair_reports = []
        for i, (pair, selection, audit) in enumerate(zip(step.pairs, step.selection_scores, scores)):
            s_ev, s_full = selection
            a_ev, a_full = audit
            out = dict(runs=pair.runs, event_bins=int(pair.domain.sum()), domain_bins=int(pair.domain.size),
                       adaptive_event=s_ev.report(), adaptive_full=s_full.report(),
                       audit_event=a_ev.report(), audit_full=a_full.report())
            legacy = step.legacy_margins[i]
            if legacy is not None:
                out['adaptive_legacy_nats_per_bin'] = float(legacy)
            if a_ev.margin() is not None:
                audited.append(a_ev.margin())
            pair_reports.append(out)
        reports.append(dict(incumbent_k=len(step.incumbent), event_compared=step.compared,
                            legacy_fallback=not step.compared, legacy_choice=step.legacy_choice, choice=step.choice,
                            adaptive_assignment_row_directions=step.assignment_directions,
                            audit_assignment_row_directions=directions, pairs=pair_reports))
    eligible = sum(pair.runs > 0 for step in steps for pair in step.pairs)
    fields = dict(statistic_median=float(np.median(audited))) if audited else {}
    intervention(27, len(audited), eligible, 0, **fields)
    return reports


@dataclass
class Search:
    selected: Snapshot
    one: Snapshot
    pooled: object
    attempted: int
    supported: int
    split_audit_models: tuple | None = None
    event_steps: tuple = ()


def train_path(data, selection, t, kmax=5, legacy_only=False, event_input=None):
    context = data.split_context if not legacy_only else None
    trials = SplitCounts() if context is not None else None
    legacy_r = None
    if trials is not None and getattr(context, 'split_audit_requested', False):
        legacy_r = train_path(data, selection, t, kmax, legacy_only=True).selected.r
    null = null_snapshot(data)
    base = np.full(len(data.c), .8)
    active = np.flatnonzero(data.active)
    _, den = held_out(selection, [(null.r, t)])
    seed_mass = [base]
    for _, tail in event_tails(data, [active], 1):
        vals = np.full(len(data.c), .05)
        vals[tail] = .8
        seed_mass.append(vals)
    chosen, pooled = null, None
    best_score = 0.
    attempted = n_supported = 0
    for i, mass in enumerate(seed_mass):
        cand = fit(data, initial(data, mass, t), t)
        attempted += 1
        if not supported(data, cand, t).all():
            continue
        n_supported += 1
        if i == 0:
            pooled = cand
        score = held_out(selection, [(cand.r, t)])[0][0] / den if den else cand.value
        if score > best_score:
            chosen, best_score = cand, score
    if den and best_score <= .002:
        chosen, best_score = null, 0.
    one = chosen
    use_events = context is not None and event_input is not None
    if use_events:
        event_obs, event_rows, event_f = event_input
        layouts = event_halves(event_obs, event_f)
    event_steps = []
    while (den or use_events) and 0 < len(chosen.r) < kmax:
        Q = marginal(chosen.q, len(chosen.r), t)
        parents = [np.flatnonzero(data.active & (Q[:, k] >= .5)) for k in range(len(chosen.r))]
        proposals = event_tails(data, parents, 2, q=chosen.q, f=factors(chosen.r, t))
        best, score_up = None, -np.inf
        best_distinct = False
        contenders = []
        for parent, tail in proposals:
            if trials is None:
                seed, distinct = split(chosen, parent, tail, t), False
            else:
                seed, distinct = split_pair(data, chosen, parent, tail, parents[parent], t, trials)
            cand = fit(data, seed, t)
            del seed
            attempted += 1
            if not supported(data, cand, t).all():
                continue
            if distinct:
                trials.fit_supported += 1
            n_supported += 1
            if use_events:
                contenders.append((cand, distinct, daughter_domain(data, cand, parent, t)))
            else:
                score = held_out(selection, [(cand.r, t)])[0][0] / den
                if score > score_up:
                    best, score_up, best_distinct = cand, score, distinct
        if use_events and contenders:
            # Every mask and the incumbent are fixed before opening this step's
            # gene-half count blocks. The legacy competition uses the same fits.
            pairs = tuple(c[2] for c in contenders)
            scores, directions = event_score(event_obs, event_rows, layouts, chosen.r, pairs, t)
            legacy_scores = tuple(held_out(selection, [(c[0].r, t)])[0][0] / den
                                  for c in contenders) if den else ()
            legacy_margins = tuple(float(s - best_score) for s in legacy_scores) if den else (None,) * len(pairs)
            legacy_choice = max(range(len(pairs)), key=legacy_scores.__getitem__) if den else -1
            if legacy_choice >= 0 and legacy_margins[legacy_choice] <= .002:
                legacy_choice = -1
            valid = [(i, ev.margin()) for i, (ev, _) in enumerate(scores) if ev.counts > 0.]
            choice = legacy_choice
            if valid:
                winner, gain = max(valid, key=lambda item: item[1])
                choice = winner if gain > EVENT_GAIN else -1
            event_steps.append(EventStep(chosen.r, pairs, scores, directions, legacy_margins,
                                         legacy_choice, choice, bool(valid)))
            if choice < 0:
                break
            best, best_distinct, _ = contenders[choice]
            score_up = legacy_scores[choice] if den else best_score
        elif best is None or score_up - best_score <= .002:
            break
        if trials is not None:
            trials.accepted += 1
            trials.accepted_distinct += int(best_distinct)
        chosen, best_score = best, score_up
    paired = None
    if trials is not None:
        trials.report()
        context.split_training_reported = True
        context.split_accepted_distinct = trials.accepted_distinct
        if legacy_r is not None and trials.eligible:
            paired = ((chosen.r, t), (legacy_r, t))
    return Search(chosen, one, pooled, attempted, n_supported, paired, tuple(event_steps))


def assignment(data, r, seg, t, graph=None):
    if not len(r):
        return null_snapshot(data)
    logits = joint_logits(data.wx, data.we, factors(r, t), len(r), t)
    q = prob(logits, data.active)
    if graph is not None:
        msg = graph @ marginal(q, len(r), t)
        q = .5 * (q + propose_q(logits, msg, data.active, t))
    return Snapshot(r, seg, q)


def hard_readout(data, snap):
    k = len(snap.r)
    if not k:
        absent = np.full(len(data.c), -1, np.intp)
        return absent, absent.copy()
    Q = marginal(snap.q, k, T)
    allm = np.column_stack((snap.q[:, 0], Q))
    win = allm.argmax(axis=1)
    naive = win - 1
    rows = np.arange(len(win))
    best = allm[rows, win].copy()
    allm[rows, win] = -1.
    runner = allm.max(axis=1)
    idx = np.maximum(win - 1, 0)
    qrna = assignment(data, snap.r, snap.seg, T).q
    rna = marginal(qrna, k, T)[rows, idx]
    pure_mass = snap.q[:, 1:].reshape(len(rows), k, len(T))[rows, idx, 2:].sum(axis=1)
    passes = (data.active & (win > 0) & (best >= .65) & (best-runner >= .15)
              & (rna >= .50) & (safe_ratio(pure_mass, Q[rows, idx]) >= .55))
    return np.where(passes, naive, -1), naive


def remove_unsupported(data, snap, graph=None, require_hard=False):
    while len(snap.r):
        good = supported(data, snap, T)
        if require_hard:
            h, _ = hard_readout(data, snap)
            good &= np.bincount(h[h >= 0], minlength=len(snap.r)) > 0
        if good.all():
            break
        snap = assignment(data, snap.r[good], tuple(g for g, ok in zip(snap.seg, good) if ok), T, graph)
    return snap


def build_graph(obs, data, coords, spatial_valid):
    n = obs.s
    keys = np.full((n, 6), -1, np.int64)
    eligible = data.active & spatial_valid & np.isfinite(coords).all(axis=1)
    for sec in obs.sections:
        ids = np.flatnonzero(eligible[sec]) + sec.start
        take = min(6, len(ids) - 1)
        if take < 1:
            continue
        xy = coords[ids].astype(np.float64, copy=False)
        m = np.max(np.abs(xy))
        if m > 1e140 or 0. < m < 1e-140:
            xy = xy / m
        for sl in chunks(len(ids)):
            ds = cdist(xy[sl], xy, metric='sqeuclidean')
            for i, d in enumerate(ds, sl.start):
                d[i] = np.inf
                cutoff = np.partition(d, take-1)[take-1]
                first = np.flatnonzero(d < cutoff)
                ties = np.flatnonzero(d == cutoff)
                ties = ties[ties != i]
                nbr = ids[np.r_[first, ties[:take-len(first)]]]
                ri = ids[i]
                keys[ri, :take] = np.minimum(ri, nbr) * n + np.maximum(ri, nbr)
    key = np.unique(keys[keys >= 0])
    src, dst = key // max(1, n), key % max(1, n)
    del keys, key
    w = np.zeros(len(src))
    for ii, (i, j) in enumerate(zip(src, dst)):
        m = data.c[i] & data.c[j]
        if m.any():
            delta = np.median(np.minimum(2., np.abs(data.u[i, m] - data.u[j, m])))
            w[ii] = 1. / (1. + (delta / .35)**2)
    keep = w > 0.
    i, j, w = src[keep], dst[keep], w[keep]
    g = np.bincount(i, w, minlength=n) + np.bincount(j, w, minlength=n)
    w /= np.maximum(1., np.maximum(g[i], g[j]))
    return i, j, w, g


def sparse_graph(n, i, j, w):
    if not len(w):
        return None
    return csr_matrix((np.r_[w, w], (np.r_[i, j], np.r_[j, i])), shape=(n, n))


@dataclass
class Image:
    rgb: object
    coords: object
    mask: np.ndarray


def load_image(z, obs):
    m = z.get('image_mask', np.zeros(obs.s, bool))[obs.order]
    if not bool(z.get('image_available', False)):
        return Image(None, None, m)
    rgb = z['image_rgb']
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.size == 0:
        return Image(None, None, m)
    return Image(rgb, z['image_coordinates'][obs.order], m)


def crop_pair(im, i):
    x, y = im.coords[i]
    height, width = im.rgb.shape[:2]
    if not (np.isfinite(x) and np.isfinite(y) and 0 <= x < width and 0 <= y < height):
        return None
    cx, cy = int(np.floor(x + .5)), int(np.floor(y + .5))
    out = []
    for r in (7, 15):
        rgb = im.rgb[max(0, cy-r):min(height, cy+r+1), max(0, cx-r):min(width, cx+r+1)]
        if 2 * rgb.shape[0] * rgb.shape[1] < (2*r+1)**2:
            return None
        tissue = (rgb.mean(axis=2) < 235.) & (rgb.max(axis=2) - rgb.min(axis=2) >= 10)
        if 5 * tissue.sum() < tissue.size:
            return None
        out.append((rgb, tissue))
    return out


def od_features(rgb, tissue):
    od = -np.log((rgb.astype(np.float64) + 1.) / 256.) / np.log(256.)
    t = od[tissue]
    hor = tissue[:, 1:] & tissue[:, :-1]
    ver = tissue[1:] & tissue[:-1]
    n = hor.sum() + ver.sum()
    grad = np.zeros(3)
    if n:
        grad = (np.abs(od[:, 1:] - od[:, :-1])[hor].sum(axis=0)
                + np.abs(od[1:] - od[:-1])[ver].sum(axis=0)) / n
    return np.r_[t.mean(axis=0), t.std(axis=0), grad]


def patch_features(im):
    feat = np.zeros((len(im.mask), 18), np.float64)
    v = np.zeros(len(im.mask), bool)
    if im.rgb is not None:
        for i in np.flatnonzero(im.mask):
            pair = crop_pair(im, i)
            if pair is not None:
                v[i] = True
                feat[i] = np.concatenate([od_features(*p) for p in pair])
    return feat, v


def resize_rgb(rgb):
    def coords(n):
        x = np.clip((np.arange(96) + .5) * n / 96. - .5, 0., n-1.)
        a = x.astype(np.intp)
        return a, np.minimum(n-1, a+1), (x-a).astype(np.float32)
    a, b, dx = coords(rgb.shape[1])
    c, d, dy = coords(rgb.shape[0])
    f = rgb.astype(np.float32)
    f = f[:, a] * (1.-dx)[None, :, None] + f[:, b] * dx[None, :, None]
    f = f[c] * (1.-dy)[:, None, None] + f[d] * dy[:, None, None]
    f /= 255.
    f -= np.asarray([.485, .456, .406], np.float32)
    f /= np.asarray([.229, .224, .225], np.float32)
    return f.transpose(2, 0, 1)


def encoder_features(im, eligible):
    ids = np.flatnonzero(eligible)
    if not len(ids):
        return None
    sys.path.insert(0, '/opt/bioalgo-vision/site')
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    enc = ort.InferenceSession('/opt/bioalgo-vision/resnet18-v1-7-pooled.onnx',
                               sess_options=opts, providers=['CPUExecutionProvider'])
    name = enc.get_inputs()[0].name
    out = np.zeros((len(im.mask), 1024), np.float32)
    for sl in chunks(len(ids), 16):
        rows = ids[sl]
        pairs = [crop_pair(im, i) for i in rows]
        for j in range(2):
            batch = np.stack([resize_rgb(pair[j][0]) for pair in pairs])
            emb = enc.run(None, {name: batch})[0].reshape(len(rows), 512)
            out[rows, 512*j:512*(j+1)] = emb
    return out


def morphology(sections, i, j, degree, f, valid, shuffled=False):
    match = valid[i] & valid[j]
    h = np.ones(len(i))
    if not match.any() or f is None:
        return h, match
    eligible = valid & (degree > 0.)
    z = np.zeros_like(f)
    rng = np.random.default_rng(607)
    for sec in sections:
        ids = np.flatnonzero(eligible[sec]) + sec.start
        if len(ids) > 1:
            v = f[ids]
            med = np.median(v, axis=0)
            v -= med
            mad = np.median(np.abs(v), axis=0)
            v /= np.maximum(mad, .02)
            z[ids] = v[rng.permutation(len(ids))] if shuffled else v
    ids = np.flatnonzero(match)
    for sl in chunks(len(ids)):
        at = ids[sl]
        delta = z[i[at]].astype(np.float64) - z[j[at]]
        r = np.minimum(4., np.sqrt((delta * delta).mean(axis=1))) / 4.
        h[at] = 1. / (1. + 3. * r*r)
    return h, match


def render(data, snap, hard, t=T):
    n, b = data.c.shape
    out = np.full((n, b), np.nan, np.float32)
    k = len(snap.r)
    if not b:
        return out
    f = factors(snap.r, t)
    lo, hi = np.zeros((k+1, b), np.intp), np.full((k+1, b), b, np.intp)
    for j, seg in enumerate(snap.seg, 1):
        for a, v in seg:
            lo[j, a:v] = a
            hi[j, a:v] = v
    for sl in chunks(n):
        idx = hard[sl] + 1
        y, z = window_sums(data.wx[sl], data.we[sl], data.c[sl], data.link, (lo[idx], hi[idx]))
        fbar = snap.q[sl, :1] + snap.q[sl, 1:] @ f
        rel = np.log2(np.clip((y + 6. * fbar) / (z + 6.), .25, 4.))
        np.copyto(out[sl], rel, where=data.c[sl], casting='unsafe')
    return out


def direct_bins(obs, cal):
    all_mass = np.bincount(obs.host, weights=cal.f, minlength=obs.b)
    assayed = np.bincount(obs.host, weights=cal.f * cal.direct, minlength=obs.b)
    return (all_mass > 0.) & (assayed >= .5 * all_mass)


def history_inputs(data, snap, hard, k, reference_count, ref_bins):
    ids = np.flatnonzero(hard == k)
    if reference_count < 2 or len(ids) < 5:
        return None
    n = np.zeros((len(T), data.c.shape[1]))
    h = np.zeros_like(n)
    for sl in chunks(len(ids)):
        rows = ids[sl]
        q = snap.q[rows, 1+len(T)*k:1+len(T)*(k+1)].T
        n += q @ data.wx[rows]
        h += q @ data.we[rows]
    p, v = tumor_stats(n, h, snap.r[k:k+1], T)
    p, v = p[0], v[0]
    chr_run = np.r_[0, np.cumsum(~data.link)]
    ys, sig, chrom = [], [], set()
    for l, u in snap.seg[k]:
        use = ref_bins[l:u]
        pn, vn = p[l:u][use].sum(), v[l:u][use].sum()
        if vn >= 20.:
            ys.append(np.log2(np.clip((pn+2.)/(vn+2.), .25, 4.)))
            sig.append(np.sqrt(.12**2 + (1./(pn+2.) + 1./(vn+2.)) / LN2**2))
            chrom.add(chr_run[l])
    if len(ys) < 3 or len(chrom) < 2 or np.ptp(ys) < .25:
        return None
    return np.asarray(ys), np.asarray(sig), len(ids)


def history_probability(evidence, common_centers=False):
    if evidence is None:
        return float('nan')
    y, sigma, n = evidence
    scale = np.arange(-24, 25) / 32.
    pa = -.5 * (scale / .35)**2
    pa -= logsumexp(pa)
    c = np.arange(9)
    ratios = np.maximum(.25, c)
    log_l, d = [], []
    for precursor in (2, 4):
        mu = scale[:, None] + np.log2(ratios / (2 if common_centers else precursor))
        lp = -np.array([.45, .80])[:, None] * np.abs(c - precursor)
        lp -= logsumexp(lp, axis=1, keepdims=True)
        accum = np.zeros((2, len(scale)))
        discrepancy = np.zeros(len(scale))
        for sl in chunks(len(y)):
            zz = ((y[sl, None, None] - mu) / sigma[sl, None, None])**2
            discrepancy += zz.min(axis=2).sum(axis=0)
            emission = -2.5 * np.log1p(zz / 4.)
            for j in range(len(lp)):
                accum[j] += logsumexp(emission + lp[j], axis=2).sum(axis=0)
        log_l.append(logsumexp(accum + pa, axis=1))
        d.append(discrepancy.min() / len(y))
    primary, check = log_l[1] - log_l[0]
    logit = np.clip(primary, -4., 4.) * n / (n+8.)
    if max(d) <= 1. or min(d) > 4. or np.sign(primary) != np.sign(check) or primary == 0. or check == 0.:
        cap = np.log(.60/.40)
        logit = np.clip(logit, -cap, cap)
    return float(expit(logit))


# Development-only comparator and frozen audit. No result is an inference input.
def masked_means(data, rows):
    n, b = np.zeros(data.c.shape[1]), np.zeros(data.c.shape[1], np.int64)
    for sl in chunks(len(rows)):
        idx = rows[sl]
        m = data.c[idx]
        n += np.sum(data.u[idx], axis=0, where=m, dtype=np.float64)
        b += m.sum(axis=0)
    return np.divide(n, b, out=np.full_like(n, np.nan), where=b > 0)


def distances(data, rows, center):
    m = data.c[rows] & np.isfinite(center)
    diff = np.zeros(m.shape)
    np.subtract(data.u[rows], center, where=m, out=diff)
    diff *= diff
    n = m.sum(axis=1)
    return np.divide(diff.sum(axis=1), n, out=np.full(len(rows), np.inf), where=n > 0)


def lloyd(data, centers):
    active = np.flatnonzero(data.active)
    a = np.full(len(data.c), -1, np.intp)
    seen = set()
    for _ in range(6):
        for sl in chunks(len(active)):
            r = active[sl]
            best = distances(data, r, np.zeros(data.c.shape[1]))
            lbl = np.full(len(r), -1, np.intp)
            for j, ctr in enumerate(centers):
                d = distances(data, r, ctr)
                better = d < best
                lbl[better] = j
                best[better] = d[better]
            a[r] = lbl
        parts = [np.flatnonzero(a == k) for k in range(len(centers))]
        if any(len(r) == 0 for r in parts):
            # Dropped groups cannot contribute a matched-K proposal.
            return None
        centers = np.stack([masked_means(data, r) for r in parts])
        key = a.tobytes()
        if key in seen:
            break
        seen.add(key)
    loss = 0.
    for j in range(-1, len(centers)):
        rows = active[a[active] == j]
        ctr = np.zeros(data.c.shape[1]) if j < 0 else centers[j]
        for sl in chunks(len(rows)):
            loss += distances(data, rows[sl], ctr).sum()
    q = np.zeros((len(a), len(centers) + 1))
    q[np.arange(len(a)), a+1] = 1.
    r, seg = segment_update(data, Snapshot(np.ones_like(centers), (), q), PURE)
    snap = Snapshot(r, seg, q)
    if not supported(data, snap, PURE).all():
        return None
    return loss, centers, a, snap


def fixed_comparator(data, target):
    if target == 0:
        return null_snapshot(data).r, 0
    rows = np.flatnonzero(data.active)
    seeds = [masked_means(data, rows)[None, :]]
    for _, tail in event_tails(data, [rows], 1):
        seeds.append(masked_means(data, tail)[None, :])
    for k in range(1, target+1):
        best = None
        for seed in seeds:
            candidate = lloyd(data, seed)
            if candidate is not None and (best is None or candidate[0] < best[0]):
                best = candidate
        if best is None:
            return None, k-1
        _, centers, labels, snap = best
        if k < target:
            seeds = []
            parents = [np.flatnonzero(labels == j) for j in range(k)]
            for p, tail in event_tails(data, parents, 2, cent=centers):
                other = np.setdiff1d(parents[p], tail, assume_unique=True)
                if len(other):
                    seed = np.vstack((centers, masked_means(data, tail)))
                    seed[p] = masked_means(data, other)
                    seeds.append(seed)
    return snap.r, target


def audit_report(obs, audit, train, selection, search, cal):
    target = len(search.selected.r)
    fixed, reached = fixed_comparator(train, target)
    # Match the inherited pure-dilution control; the four-state split is not part of it.
    pure = train_path(train, selection, PURE, legacy_only=True)
    arms = {'alternating': (search.selected.r, T), 'null': (null_snapshot(train).r, T),
            'no_split': (search.one.r, T), 'pure_t': (pure.selected.r, PURE)}
    if fixed is not None:
        arms['fixed'] = (fixed, T)
    if search.pooled is not None:
        arms['pooled_one'] = (search.pooled.r, T)
    # First access to audit values after all above models and calibration are frozen.
    p = scoring_data(obs, audit, cal.f)
    if search.split_audit_models is not None:
        paired_scores, paired_den = held_out(p, search.split_audit_models)
        if paired_den > 0:
            obs.split_audit_margin = float((paired_scores[0] - paired_scores[1]) / paired_den)
    sums, den = held_out(p, arms.values())
    del p
    event_steps = event_report_steps(search.event_steps, obs, audit, cal.f)
    sums = dict(zip(arms, map(float, sums)))
    result = dict(entries=den, selected_k=target, fixed_reached_k=reached, fixed_matched=(fixed is not None),
                  pooled_supported=(search.pooled is not None), pure_k=len(pure.selected.r), no_split_k=len(search.one.r),
                  proposals=search.attempted, supported_proposals=search.supported,
                  event_selection=dict(retained_reference_rows=int(cal.used.sum()) if train.split_context is not None else 0,
                                       supported_steps=len(event_steps),
                                       compared_steps=sum(step.compared for step in search.event_steps),
                                       fallback_steps=sum(not step.compared for step in search.event_steps),
                                       changed_steps=sum(step.compared and step.choice != step.legacy_choice
                                                         for step in search.event_steps),
                                       selection_rows=int(len(selection.raw.x)), audit_rows=int(len(audit)),
                                       steps=event_steps),
                  score_sums={name: sums[name] if den else None for name in arms},
                  paired={name: (sums['alternating'] - sums[name]) / den if den and name in sums else None
                          for name in ('fixed', 'null', 'pooled_one', 'pure_t', 'no_split')})
    print('[bioalgo-audit] ' + json.dumps(result, allow_nan=False), flush=True)


def coordinate_groups(coords, valid, sections, k):
    labels = np.full(len(coords), -1, np.intp)
    offset = 0
    if not k:
        return labels
    for sec in sections:
        ids = np.flatnonzero(valid[sec]) + sec.start
        if not len(ids):
            continue
        xy = coords[ids].astype(np.float64, copy=False)
        m = np.max(np.abs(xy))
        if m > 1e140 or 0. < m < 1e-140:
            xy = xy / m
        chosen = [0]
        nearest = np.full(len(xy), np.inf)
        for _ in range(1, min(k, len(xy))):
            nearest = np.minimum(nearest, ((xy - xy[chosen[-1]])**2).sum(axis=1))
            nearest[chosen] = -1.
            chosen.append(int(nearest.argmax()))
        ctr = xy[chosen].copy()
        last = None
        for _ in range(6):
            a = cdist(xy, ctr, metric='sqeuclidean').argmin(axis=1)
            keep, remap = np.unique(a, return_inverse=True)
            ctr = np.stack([xy[a == j].mean(axis=0) for j in keep])
            if last is not None and np.array_equal(remap, last):
                break
            last = remap
        labels[ids] = offset + remap
        offset += len(ctr)
    return labels


def coordinate_cna(data, coord_labels, sections):
    """Coordinate-only assignments, then one post-hoc count segmentation per section."""
    out = np.empty(data.c.shape, np.float32)
    for sec in sections:
        d = FitData(data.wx[sec], data.we[sec], data.c[sec], data.u[sec], data.active[sec], data.link)
        assigned = coord_labels[sec]
        h = np.full(len(assigned), -1, np.intp)
        usable = (assigned >= 0) & d.active
        groups, h[usable] = np.unique(assigned[usable], return_inverse=True)
        q = np.zeros((len(h), len(groups)+1))
        q[np.arange(len(h)), h+1] = 1.
        s = Snapshot(np.ones((len(groups), d.c.shape[1])), (), q)
        r, seg = segment_update(d, s, PURE)
        out[sec] = render(d, Snapshot(r, seg, q), h, PURE)
    return out


def phase_image(data, base_fit, graph):
    return remove_unsupported(data, fit(data, base_fit, T, graph), graph, require_hard=True)


def paired_change(a, b, c):
    """Return per-row counts on the shared callable domain for independent diagnostics."""
    num, den = np.zeros(len(a), np.int64), c.sum(axis=1)
    for sl in chunks(len(a)):
        num[sl] = (c[sl] & (np.abs(a[sl] - b[sl]) > 1e-6)).sum(axis=1)
    return num, den


def control_report(obs, data, coords, coord_valid, target, graph_parts, im, features, patch_valid,
                   rna, base, aligned, aligned_fit, production, hard, evidences):
    i, j, w, degree = graph_parts
    # Each member of the morphology comparison starts from exactly `base`.
    def render_control(s):
        h, _ = hard_readout(data, s)
        return render(data, s, h)
    def comparison(other):
        num, den = paired_change(production, other, data.c)
        return dict(changed=int(num.sum()), entries=int(den.sum()),
                    spots_changed=int(np.count_nonzero(num)), spots_callable=int(np.count_nonzero(den)))
    info = dict(raw_valid=int(patch_valid.sum()), all_rows=obs.s, image_mask_rows=int(im.mask.sum()),
                valid_in_image_mask=int((im.mask & patch_valid).sum()), edges=len(w), image_changed_edges=int((aligned != 1.).sum()),
                selected_k=int(target), rna_soft_k=len(rna.r), base_soft_k=len(base.r), hard_k=len(aligned_fit.r),
                hard_rows=int((hard >= 0).sum()), wgd_finite=sum(e is not None for e in evidences),
                image_valid_hard_rows=int(((hard >= 0) & patch_valid).sum()))
    info['rna_vs_aligned'] = comparison(render_control(remove_unsupported(data, rna, require_hard=True)))
    if len(w) and len(base.r):
        for arm in ('withheld', 'shuffled', 'encoder'):
            if arm == 'withheld':
                h = np.ones(len(i))
            else:
                f = features if arm == 'shuffled' else encoder_features(im, patch_valid & (degree > 0.))
                h, _ = morphology(obs.sections, i, j, degree, f, patch_valid, arm == 'shuffled')
                del f
            g = sparse_graph(obs.s, i, j, w*h)
            info[arm + '_vs_aligned'] = comparison(render_control(phase_image(data, base, g)))
    v = coord_valid & np.isfinite(coords).all(axis=1)
    coord = coordinate_groups(coords, v, obs.sections, target)
    info['coordinate_assigned'] = int((coord >= 0).sum())
    info['coordinate_valid'] = int(v.sum())
    info['coordinate_invalid'] = int((~v).sum())
    info['coordinate_vs_aligned'] = comparison(coordinate_cna(data, coord, obs.sections))
    print('[bioalgo-controls] ' + json.dumps(info, allow_nan=False), flush=True)


def training(obs, audit_requested):
    rows, select, audit = obs.roles()
    raw = aggregate(obs, rows)
    cal = calibrate(obs, rows, raw)
    d = full_depth(raw, assayed_mass(obs, rows, cal.f), cal, obs.link)
    del raw
    selection = scoring_data(obs, select, cal.f)
    search = train_path(d, selection, T, event_input=(obs, select, cal.f))
    compared = [step for step in search.event_steps if step.compared]
    changed = sum(step.choice != step.legacy_choice for step in compared)
    thresholds = [max(ev.margin() for ev, _ in step.selection_scores if ev.counts > 0.) for step in compared]
    fields = dict(statistic_min=float(min(thresholds)), statistic_median=float(np.median(thresholds)),
                  statistic_max=float(max(thresholds))) if thresholds else {}
    intervention(26, len(compared), len(search.event_steps), changed, threshold=EVENT_GAIN, **fields)
    obs.event_selection_changed = bool(changed)
    if audit_requested:
        audit_report(obs, audit, d, selection, search, cal)
    return search.selected.r, search.selected.seg


def predict(z, audit_requested=False, controls=False):
    obs = Observations(z)
    obs.split_audit_requested = audit_requested
    obs.split_accepted_distinct = 0
    obs.split_audit_margin = None
    start_r, start_seg = training(obs, audit_requested)
    if audit_requested and obs.supplied.any():
        margin = obs.split_audit_margin
        if margin is None:
            intervention(22, 0, 0, 0)
        else:
            intervention(22, 1, 1, 0, statistic_median=margin)
    if not obs.split_accepted_distinct and obs.supplied.any():
        # Training with usable calibration has already emitted its own record.
        # An unavailable calibration needs explicit zero coverage as well.
        if not hasattr(obs, 'split_training_reported'):
            SplitCounts().report()
    rows = np.arange(obs.s)
    raw = aggregate(obs, rows)
    cal = calibrate(obs, rows, raw, report=True)
    d = full_depth(raw, assayed_mass(obs, rows, cal.f), cal, obs.link)
    ref_bins = direct_bins(obs, cal)
    obs.release_genes()
    del raw
    init = assignment(d, start_r, start_seg, T)
    fitted = fit(d, init, T)
    exposed = (d.we > 0.).any(axis=0) if d.active.all() else np.any(d.we, axis=0, where=d.active[:, None])
    ncells = len(init.r) * int(exposed.sum())
    nseg = sum(u-l for seg in fitted.seg for l, u in seg)
    intervention(1, nseg, ncells, np.count_nonzero((fitted.r != init.r) & exposed))
    rna = remove_unsupported(d, fitted)
    if obs.supplied.any():
        intervention(23, len(rna.r) if obs.split_accepted_distinct else 0,
                     len(start_r) if obs.split_accepted_distinct else 0, 0)
    del init, fitted
    coords = z.get('coordinates', np.full((obs.s, 2), np.nan))[obs.order]
    coord_valid = z.get('spatial_valid_mask', np.ones(obs.s, bool))[obs.order]
    im = load_image(z, obs)
    feat, patch = patch_features(im)
    intervention(6, patch.sum(), im.mask.sum(), 0)
    base = rna
    snap = rna
    valid_edge = np.empty(0, bool)
    i = j = np.empty(0, np.intp)
    w = h = np.empty(0)
    degree = np.zeros(obs.s)
    g_img = None
    spatial_changed = spatial_nodes = 0
    if len(rna.r):
        i, j, w, degree = build_graph(obs, d, coords, coord_valid)
        if len(w):
            g_base = sparse_graph(obs.s, i, j, w)
            fit_base = fit(d, rna, T, g_base)
            linked = degree > 0.
            before, after = marginal(rna.q, len(rna.r), T), marginal(fit_base.q, len(rna.r), T)
            spatial_nodes = int(linked.sum())
            spatial_changed = int(np.count_nonzero(linked & np.any(np.abs(after-before) > 1e-12, axis=1)))
            base = remove_unsupported(d, fit_base, g_base)
            snap = base
            if len(base.r):
                h, valid_edge = morphology(obs.sections, i, j, degree, feat, patch)
                g_img = sparse_graph(obs.s, i, j, w*h)
                snap = fit(d, base, T, g_img)
    intervention(2, spatial_nodes, spatial_nodes, spatial_changed)
    intervention(3, valid_edge.sum(), len(h), np.count_nonzero(w*h != w) if len(h) else 0)
    # This readout diagnostic precedes group deletions, so label identities agree.
    hard0, naive = hard_readout(d, snap)
    intervention(4, (hard0 >= 0).sum(), d.active.sum(), (hard0 != naive).sum())
    snap = remove_unsupported(d, snap, g_img, require_hard=True)
    hard, _ = hard_readout(d, snap)
    member_order = sorted(range(len(snap.r)), key=lambda k: int(np.flatnonzero(hard == k)[0]))
    labels = np.full(obs.s, -1, np.int32)
    wgd, inputs = [], []
    used_count = int(cal.used.sum())
    for label, k in enumerate(member_order):
        labels[hard == k] = label
        ev = history_inputs(d, snap, hard, k, used_count, ref_bins)
        wgd.append(history_probability(ev))
        inputs.append(ev)
    wgd = np.asarray(wgd, np.float64)
    history_eligible = sum(ev is not None for ev in inputs)
    finite = int(np.isfinite(wgd).sum())
    intervention(5, finite, history_eligible, finite)
    if obs.supplied.any():
        if obs.split_accepted_distinct:
            intervention(24, len(member_order), len(rna.r), 0)
            intervention(25, finite, len(member_order), 0)
        else:
            intervention(24, 0, 0, 0)
            intervention(25, 0, 0, 0)
    event_k = len(start_r) if obs.event_selection_changed else 0
    final_k = len(member_order) if event_k else 0
    intervention(28, final_k, event_k, event_k - final_k)
    cna = render(d, snap, hard)
    if controls:
        control_report(obs, d, coords, coord_valid, len(start_r), (i, j, w, degree), im, feat, patch,
                       rna, base, h, snap, cna, hard, inputs)
    inverse = np.argsort(obs.order)
    # Build output in original spot order. Reorder large arrays one at a time.
    c = d.c
    used = cal.used[inverse]
    del d
    cna = cna[inverse]
    c = c[inverse]
    return dict(relative_cna=cna, callable_mask=c, clone_labels=labels[inverse],
                normal_reference_mask=used, wgd_clone_ids=np.arange(len(wgd), dtype=np.int32), wgd_score=wgd)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--development-audit', action='store_true', help='report frozen RNA audit; never used in prediction')
    p.add_argument('--development-controls', action='store_true', help='separate, more expensive observation-only image controls')
    args = p.parse_args()
    with np.load(args.input, allow_pickle=False) as z:
        pred = predict(z, args.development_audit, args.development_controls)
    with open(args.output, 'wb') as f:
        np.savez_compressed(f, **pred)


if __name__ == '__main__':
    main()
