#!/usr/bin/env python3
"""Host-bin relative RNA CNA and fixed-membership doubling-history comparison."""
import argparse
import json
import sys
import warnings
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree


LN2 = np.log(2.0)
TAU = 0.32


def diagnostic(stage, mechanism_id, **fields):
    print('[bioalgo-diagnostic] ' + json.dumps(dict(stage=stage, mechanism_id=mechanism_id, **fields), allow_nan=False), file=sys.stderr)


def vector(d, key, n):
    a = d[key]
    if a.shape != (n,):
        raise ValueError(f'invalid {key} axis')
    return a


def mask(d, key, n):
    a = vector(d, key, n)
    if a.dtype.kind != 'b':
        raise ValueError(f'{key} must be boolean')
    return a


def genomic_axes(d, g):
    ids = d['bin_ids']
    if ids.ndim != 1 or np.unique(ids).size != ids.size:
        raise ValueError('invalid bin_ids')
    b = ids.size
    m = vector(d, 'gene_to_bin', g)
    if m.dtype.kind not in 'iu' or np.any(m < 0) or np.any(m >= b):
        raise ValueError('invalid gene_to_bin')
    m = m.astype(np.intp, copy=False)
    ng = vector(d, 'bin_gene_counts', b)
    if ng.dtype.kind not in 'iu' or np.any(ng <= 0) or not np.array_equal(np.bincount(m, minlength=b), ng):
        raise ValueError('bin_gene_counts inconsistent with mapping')
    gc = vector(d, 'chromosomes', g).astype(str)
    bc = vector(d, 'bin_chromosomes', b).astype(str)
    if np.any(gc != bc[m]):
        raise ValueError('mapping crosses chromosomes')
    gs, ge = (vector(d, k, g).astype(float) for k in ('starts', 'ends'))
    bs, be = (vector(d, k, b).astype(float) for k in ('bin_starts', 'bin_ends'))
    if not all(np.isfinite(a).all() for a in (gs, ge, bs, be)) or np.any(ge < gs) or np.any(be < bs):
        raise ValueError('invalid genomic coordinates')
    gi = vector(d, 'gene_ids', g)
    if np.unique(gi).size != g:
        raise ValueError('gene IDs must identify columns uniquely')
    go = np.lexsort((gi, ge, gs, m))
    offsets = np.r_[0, np.cumsum(ng, dtype=np.intp)]
    bo = np.lexsort((ids, be, bs, bc))
    cuts = np.flatnonzero(bc[bo][1:] != bc[bo][:-1]) + 1
    chrom = [a for a in np.split(bo, cuts) if a.size]
    blocks = [a[i:i+3] for a in chrom for i in range(0, a.size, 3)]
    return b, go, offsets, chrom, blocks


def depth_of(x, obs, order):
    depth = np.zeros(x.shape[0], dtype=np.float64)
    for j in range(0, order.size, 96):
        col = order[j:j+96]
        xc, mc = x[:, col], obs[:, col]
        if np.any(xc[mc] < 0):
            raise ValueError('negative assayed counts')
        depth += np.sum(xc, where=mc, dtype=np.float64, axis=1)
    return depth


def nanmedian(x, axis=0):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmedian(x, axis=axis)


def gene_fit(x, obs, depth, rows, robust):
    q = np.zeros(x.shape[1], dtype=np.float64)
    n = np.zeros_like(q, dtype=np.int32)
    if not rows.size:
        return q, n
    width = max(1, min(96, 1000000 // rows.size))
    for j in range(0, x.shape[1], width):
        k = min(x.shape[1], j + width)
        xc = x[rows, j:k].astype(np.float64, copy=False)
        mc = obs[rows, j:k]
        xc /= depth[rows, None]
        nn = mc.sum(axis=0)
        n[j:k] = nn
        avg = np.sum(xc, where=mc, axis=0) / np.maximum(nn, 1)
        if robust:
            xc[~mc] = np.nan
            med = nanmedian(xc)
            # Keep sparse expressed genes when the masked median is zero.
            avg = np.where(med > 0, 0.75 * med + 0.25 * avg, avg)
        q[j:k] = avg
    return q, n


def reduce_bins(x, obs, depth, q, n, b, order, offsets):
    s = depth.size
    z = np.zeros((s, b), dtype=np.float32)
    var = np.zeros_like(z)
    call = np.zeros((s, b), dtype=bool)
    for j in range(b):
        cols = order[offsets[j]:offsets[j+1]]
        cols = cols[n[cols] > 0]
        if not cols.size:
            continue
        mc = obs[:, cols]
        included = mc.sum(axis=1)
        c = np.sum(x[:, cols], where=mc, dtype=np.float64, axis=1)
        # Reduction masks cannot expand the operand's spot axis.
        proportions = np.broadcast_to(q[cols, None], mc.T.shape)
        e = depth * np.sum(proportions, where=mc.T, axis=0, dtype=np.float64)
        ok = (included > 0) & (depth > 0) & (e > 0)
        call[:, j] = ok
        z[ok, j] = np.log2((c[ok] + 0.5) / (e[ok] + 0.5))
        var[ok, j] = 1.0 / (LN2**2 * (e[ok] + 0.5))
    return z, var, call


def null_fit(z, var, call, rows):
    b = z.shape[1]
    center = np.zeros(b, dtype=np.float32)
    excess = np.full(b, 0.07**2, dtype=np.float32)
    if not rows.size:
        return center, excess
    width = max(1, min(96, 500000 // rows.size))
    for j in range(0, b, width):
        k = min(b, j+width)
        cm = call[rows, j:k]
        vv = z[rows, j:k]
        vv[~cm] = np.nan
        med = nanmedian(vv)
        center[j:k] = np.nan_to_num(med, nan=0.0)
        mad = 1.4826 * nanmedian(np.abs(vv - med))
        floor = var[rows, j:k]
        floor[~cm] = np.nan
        robust = np.maximum(0.045**2, mad**2 - nanmedian(floor))
        excess[j:k] = np.where(cm.sum(axis=0) >= 5, robust, 0.07**2)
    return center, excess


def block_features(z, var, call, blocks, center=None, excess=None):
    p = np.zeros((z.shape[0], len(blocks)), dtype=np.float32)
    f = np.zeros_like(p)
    for j, ix in enumerate(blocks):
        val = z[:, ix]
        vv = var[:, ix]
        if center is not None:
            val -= center[ix]
            vv += excess[ix]
        w = np.where(call[:, ix], 1.0 / np.maximum(vv, 0.07**2), 0.0)
        wsum = w.sum(axis=1)
        p[:, j] = np.minimum(wsum, 200.0)
        f[:, j] = (w*val).sum(axis=1) / np.maximum(wsum, 1e-12)
    return f, p


def signatures(f, p):
    s = f.shape[0]
    breadth = np.zeros((s, 2), dtype=np.int32)
    support = np.zeros_like(breadth)
    for start in range(0, f.shape[1], 96):
        for v in range(2):
            x = f[:, start+v:start+96:2]
            w = p[:, start+v:start+96:2]
            support[:, v] += (w >= 4).sum(axis=1)
            breadth[:, v] += ((w >= 4) & (np.abs(x) >= 0.22) & (x*x*w >= 4.0)).sum(axis=1)
    return breadth, support


def replicated(breadth, support):
    return np.all((support >= 2) & (breadth >= np.maximum(2, np.ceil(0.08*support))), axis=1)


def select_reference(z, var, call, depth, supplied, blocks, pilot):
    # A diploid label needs more evidence than a usable virtual profile.
    c, e = null_fit(z, var, call, pilot if supplied.any() else np.empty(0, dtype=np.intp))
    f, p = block_features(z, var, call, blocks, c, e)
    breadth, support = signatures(f, p)
    broad = replicated(breadth, support)
    used = np.zeros(depth.size, dtype=bool)
    if supplied.any():
        keep = pilot[~broad[pilot]]
        if not keep.size and pilot.size:
            severity = (breadth[pilot] / np.maximum(support[pilot], 1)).sum(axis=1)
            keep = pilot[np.argsort(severity, kind='stable')[:max(1, (pilot.size+1)//2)]]
        used[keep] = True
    else:
        stable = (depth > 0) & np.all((support >= 3) & (breadth <= 0.05 * support), axis=1)
        # Require a sizeable cross-view stable bulk and a separate replicated tail.
        if stable.sum() >= max(4, int(np.ceil(0.20 * pilot.size))) and broad.sum() >= 4:
            used[stable] = True
    return used


@dataclass
class Calibration:
    z: np.ndarray
    var: np.ndarray
    call: np.ndarray
    used: np.ndarray


def calibrate(x, count_mask, depth, supplied, b, order, offsets, blocks):
    rows = np.flatnonzero(depth > 0)
    pilot = np.flatnonzero(supplied & (depth > 0)) if supplied.any() else rows
    q, n = gene_fit(x, count_mask, depth, pilot, True)
    provisional = reduce_bins(x, count_mask, depth, q, n, b, order, offsets)
    used = select_reference(*provisional, depth, supplied, blocks, pilot)
    del provisional, q, n
    rr = np.flatnonzero(used)
    q, n = gene_fit(x, count_mask, depth, rr if rr.size else rows, not rr.size)
    z, var, call = reduce_bins(x, count_mask, depth, q, n, b, order, offsets)
    # Virtual centering is only for the relative CNA path, never for labeling normals.
    center, excess = null_fit(z, var, call, rr if rr.size else rows)
    z -= center
    z[~call] = 0
    var += excess
    return Calibration(z, var, call, used)


def centers(f, p, labels=None):
    if labels is None:
        w = p.sum(axis=0, dtype=np.float64)
        return (p*f).sum(axis=0, dtype=np.float64) / np.maximum(w, 1e-12), w
    mu, weight = zip(*(centers(f[labels == k], p[labels == k]) for k in range(2)))
    return np.asarray(mu), np.asarray(weight)


def nearest(f, p, mu):
    # Positive contrast prefers daughter zero. We use a relative SSE gain for ambiguity.
    a = (p * (f-mu[0])**2).sum(axis=1)
    b = (p * (f-mu[1])**2).sum(axis=1)
    return (b < a).astype(np.int8), np.abs(b-a) / np.maximum(a+b, 1e-12)


def two_centroids(f, p):
    mu, _ = centers(f, p)
    dev = (p * (f-mu)**2).sum(axis=1) / np.maximum(p.sum(axis=1), 1e-12)
    seed = f[np.argmax(dev)]
    d = (p * (f-seed)**2).sum(axis=1) / np.maximum(p.sum(axis=1), 1e-12)
    pred, gap = nearest(f, p, np.asarray([seed, f[np.argmax(d)]]))
    for _ in range(8):
        if min(np.bincount(pred, minlength=2)) < 3:
            return None
        m, _ = centers(f, p, pred)
        new, gap = nearest(f, p, m)
        if np.array_equal(new, pred):
            break
        pred = new
    if min(np.bincount(pred, minlength=2)) < 3:
        return None
    return pred, gap


def corroborate(f, p, labels):
    # At each fold estimate held-view profiles without its validation rows, keeping
    # the proposing view's partition fixed. Same observations score parent/daughters.
    base = gain = 0.0
    sign = []
    for parity in range(2):
        tr = np.arange(labels.size) % 2 != parity
        te = ~tr
        if min(np.bincount(labels[tr], minlength=2)) < 2 or not te.any():
            return None
        parent, _ = centers(f[tr], p[tr])
        mu, w = centers(f[tr], p[tr], labels[tr])
        both = np.all(w > 0, axis=0)
        delta = mu[0] - mu[1]
        # Missing one daughter does not improve this entry over the parent model.
        mu[:, ~both] = parent[~both]
        a = (p[te] * (f[te] - parent)**2).sum(dtype=np.float64)
        b = (p[te] * (f[te] - mu[labels[te]])**2).sum(dtype=np.float64)
        base += a
        gain += a - b
        se = 1/np.maximum(w[0], 1e-12) + 1/np.maximum(w[1], 1e-12) + 0.08**2
        sign.append(np.where(both & (np.abs(delta) >= 0.18) & (delta**2 >= 4*se), np.sign(delta), 0))
    agree = (sign[0] != 0) & (sign[0] == sign[1])
    if agree.sum() < 2 or gain <= 0.06 * max(base, 1e-12):
        return None
    return gain / max(base, 1e-12)


def split_group(f, p, group):
    min_size = max(6, int(np.ceil(0.08*group.size)))
    if group.size < 2*min_size or f.shape[1] < 4:
        return False, None
    proposals = [two_centroids(f[group, v::2], p[group, v::2]) for v in range(2)]
    if any(item is None for item in proposals):
        return True, None
    (a, ga), (b, gb) = proposals
    if np.count_nonzero(a != b) > a.size/2:
        b = 1-b
    good = (a == b) & (ga >= .08) & (gb >= .08)
    if good.sum() < 0.75*group.size or min(np.bincount(a[good], minlength=2)) < min_size:
        return True, None
    # Fold by canonical position separately in each daughter so that both folds
    # contain both daughters even when the host has contiguous clone rows.
    # Score the original proposed memberships, not a subset selected by held-out fit.
    for pred, v in ((a, 1), (b, 0)):
        left = np.flatnonzero(pred == 0)
        right = np.flatnonzero(pred == 1)
        n_pair = min(left.size, right.size) // 2 * 2
        if n_pair < 4:
            return True, None
        order = np.r_[left[:n_pair].reshape(-1, 2).ravel(), right[:n_pair].reshape(-1, 2).ravel(), left[n_pair:], right[n_pair:]]
        held = corroborate(f[group[order], v::2], p[group[order], v::2], pred[order])
        if held is None:
            return True, None
    return True, (group[good & (a == 0)], group[good & (a == 1)])


def membership(cal, depth, blocks, row_order, enable_split):
    labels = np.full(depth.size, -1, dtype=np.int32)
    eligible = int(np.count_nonzero((depth > 0) & ~cal.used))
    attempted = changed = screened = 0
    if cal.used.any() and eligible and len(blocks) >= 4:
        f, p = block_features(cal.z, cal.var, cal.call, blocks)
        breadth, support = signatures(f, p)
        root = row_order[((depth > 0) & ~cal.used & replicated(breadth, support))[row_order]]
        screened = root.size
        groups = [root] if root.size >= 6 else []
        if enable_split:
            idx = 0
            while idx < len(groups) and len(groups) < 6:
                proposed, daughters = split_group(f, p, groups[idx])
                attempted = max(attempted, int(proposed))
                if daughters is None:
                    idx += 1
                else:
                    groups[idx:idx+1] = daughters
                    # Revisit both daughter hypotheses, while clone cap bounds recursion.
        groups.sort(key=lambda a: int(a[0]))
        for k, group in enumerate(groups):
            labels[group] = k
        if len(groups) > 1:
            changed = int(np.count_nonzero((labels[root] != 0)))
    diagnostic('branch_coverage', 0, selected=int(screened), eligible=eligible)
    diagnostic('intervention', 0, selected=int(eligible if attempted else 0), eligible=eligible, changed=changed)
    diagnostic('branch_applied', 0, selected=int(np.count_nonzero(labels >= 0) if changed else 0), entries=eligible)
    return labels


COPY = np.arange(9, dtype=np.float64)
LOGCOPY = np.log2(np.maximum(COPY, 0.25))
SCALES = 1.0 + 0.25*np.arange(-2, 5)
EVENT = 0.65


def pool_segments(cal, labels, ids, blocks):
    k, m = ids.size, len(blocks)
    z = np.zeros((k, m), dtype=np.float64)
    se = np.full((k, m), np.inf, dtype=np.float64)
    evidence = np.zeros((k, m), dtype=np.int64)
    for c, label in enumerate(ids):
        rows = np.flatnonzero(labels == label)
        for j, bins in enumerate(blocks):
            ix = np.ix_(rows, bins)
            valid = cal.call[ix]
            y = cal.z[ix]
            w = np.where(valid, np.minimum(100.0, 1.0/cal.var[ix]), 0.0)
            n = int(valid.sum())
            evidence[c, j] = n
            if n:
                sw = w.sum(dtype=np.float64)
                mu = (y*w).sum(dtype=np.float64) / sw
                z[c, j] = mu
                # Bounded precision; do not count every spot as independent biology.
                se[c, j] = np.sqrt(max(1.0/sw, 0.12**2))
    return z, se, evidence


def transitions(kind, k, branch):
    u = COPY[:, None]
    c = COPY[None, :]
    normal = np.abs(COPY-2)
    ordinary = np.abs(c-u)
    edit = [ordinary] * k
    if kind == 'shared':
        normal = (np.abs(COPY[:, None]-2) + np.abs(2*COPY[:, None]-COPY[None, :])).min(axis=0)
    if kind == 'branch':
        edit[branch] = np.abs(c-2*u)
    return EVENT*normal, [EVENT*e for e in edit]


def profile(z, w, trunk, edit):
    k, m = z.shape
    prior = 0.5*((SCALES-1.0)/0.50)**2
    scales = np.full(k, 2, dtype=np.intp)
    # With trunk path profiled, minimize over clone copy state per segment.
    def trunk_path():
        path = np.zeros(m, dtype=np.intp)
        cost = 0.0
        for start in range(0, m, 128):
            sl = slice(start, start+128)
            total = np.broadcast_to(trunk, (z[0, sl].size, COPY.size)).copy()
            for c in range(k):
                obs = 0.5*w[c, sl, None]*(z[c, sl, None] + SCALES[scales[c]] - LOGCOPY)**2
                total += (obs[:, None, :] + edit[c]).min(axis=2)
            path[sl] = total.argmin(axis=1)
            cost += total.min(axis=1).sum()
        return path, cost
    for _ in range(2):
        path, _ = trunk_path()
        for c in range(k):
            cost = prior.copy()
            for start in range(0, m, 128):
                sl = slice(start, start+128)
                obs = 0.5*w[c, sl, None, None]*(z[c, sl, None, None]+SCALES[None, :, None]-LOGCOPY)**2
                cost += (obs + edit[c][path[sl], None, :]).min(axis=2).sum(axis=0)
            scales[c] = cost.argmin()
    _, fit = trunk_path()
    return float(fit + prior[scales].sum())


def history_compare(z, se, evidence, have_normal):
    score = np.full(z.shape[0], np.nan, dtype=np.float64)
    good = (evidence > 0) & np.isfinite(z) & np.isfinite(se) & (se > 0)
    use = np.flatnonzero(good.sum(axis=1) >= 4) if have_normal else np.empty(0, dtype=np.intp)
    total = int(evidence.sum())
    if not use.size:
        return score, total, 0, None
    # Only participating clones can receive a comparison. Keep all their usable
    # segments including those missing on another branch (marginalized via zero weight).
    active = good[use].any(axis=0)
    take = np.ix_(use, np.flatnonzero(active))
    admitted = good[take]
    used_evidence = int(evidence[take][admitted].sum())
    y = np.where(admitted, z[take], 0)
    w = np.where(admitted, np.minimum(30, 1/np.maximum(se[take], 1e-6)**2), 0)
    k = use.size
    if k > 1:
        # Do not claim branch/shared discrimination where all comparisons have
        # disjoint genomic support. Such clones can still be evaluated alone.
        overlap = admitted.astype(np.int32) @ admitted.astype(np.int32).T
        np.fill_diagonal(overlap, 0)
        connected = np.zeros(k, dtype=bool)
        connected[0] = True
        for _ in range(k):
            connected |= np.any(overlap[connected] >= 4, axis=0)
        if not connected.all():
            matched = 0
            margins = []
            for u in use:
                one, _, used, gap = history_compare(z[u:u+1], se[u:u+1], evidence[u:u+1], True)
                score[u] = one[0]
                matched += used
                if gap is not None:
                    margins.append(gap)
            return score, total, matched, min(margins) if margins else None
    histories = [('none', -1), ('shared', -1)]
    if k > 1:
        histories += [('branch', c) for c in range(k)]
    else:
        # Unique singleton doubled path: allow edits before and after one WGD.
        histories[1] = ('branch', 0)
    losses, affected = [], []
    for kind, c in histories:
        trunk, edit = transitions(kind, k, c)
        # Shared and one-branch families each carry one class worth of prior mass.
        prior = np.log(k) if kind == 'branch' and k > 1 else 0.0
        losses.append(profile(y, w, trunk, edit) + prior + (1.5 if kind != 'none' else 0.0))
        affected.append((kind == 'shared') | (np.arange(k) == c))
    loss = np.asarray(losses)
    affected = np.asarray(affected)
    temp = max(1.0, np.sqrt(active.sum()/12.0))
    prob = np.exp(-(loss-loss.min())/temp)
    prob /= prob.sum()
    margin = []
    for i, u in enumerate(use):
        yes = affected[:, i]
        gap = float(abs(loss[yes].min() - loss[~yes].min()) / temp)
        margin.append(gap)
        raw = float(prob[yes].sum())
        score[u] = 0.5 + min(1.0, gap) * (raw-0.5)
    return score, total, used_evidence, min(margin)


def one_supported_clone_fixture():
    """Array-only reachability check, for the orchestrator to invoke, not CLI input."""
    z = np.array([[.2, -.6, .4, -.1, -.35], [0., 0., 0., 0., 0.]])
    se = np.vstack((np.full(5, .2), np.full(5, np.inf)))
    n = np.vstack((np.full(5, 8), np.zeros(5, dtype=int)))
    full, _, used, gap = history_compare(z, se, n, True)
    single, _, used_single, _ = history_compare(z[:1], se[:1], n[:1], True)
    return bool(np.isfinite(full[0]) and np.isnan(full[1]) and full[0] == single[0] and used == used_single == 40 and gap is not None)


def smooth(cal, chrom):
    z, var, call = cal.z, cal.var, cal.call
    out = np.zeros_like(z)
    for ix in chrom:
        for j, col in enumerate(ix):
            near = ix[max(0, j-2):j+3]
            wt = np.where(call[:, near], np.minimum(150, 1/var[:, near]), 0.0)
            kernel = 1/(1+np.abs(np.arange(max(0,j-2), min(ix.size,j+3))-j))
            wt *= kernel
            den = wt.sum(axis=1)
            wt /= np.maximum(den[:, None], 1e-12)
            center = (wt*z[:, near]).sum(axis=1)
            # Retain a fixed own signal component and conservative correlated variance.
            sm = 0.6*z[:, col] + 0.4*center
            eff = (0.6*np.sqrt(var[:, col]) + 0.4*(wt*np.sqrt(var[:, near])).sum(axis=1))**2
            out[:, col] = np.where(call[:, col], sm * (TAU**2/(TAU**2+eff)), 0.0)
    return out


def image_features(d, s):
    out = np.zeros((s, 12), dtype=np.float32)
    ok = np.zeros(s, dtype=bool)
    if 'image_available' not in d.files:
        return out, ok
    available = d['image_available']
    if available.shape != () or available.dtype.kind != 'b' or not bool(available):
        return out, ok
    if not all(k in d.files for k in ('image_rgb','image_coordinates','image_mask')):
        return out, ok
    im = d['image_rgb']
    xy = d['image_coordinates']
    mask_ = d['image_mask']
    if im.ndim != 3 or im.shape[2] != 3 or im.dtype != np.uint8 or xy.shape != (s, 2) or mask_.shape != (s,) or mask_.dtype.kind != 'b':
        return out, ok
    h, w = im.shape[:2]
    valid = mask_ & np.isfinite(xy).all(axis=1) & (xy[:,0] >= 0) & (xy[:,0] < w) & (xy[:,1] >= 0) & (xy[:,1] < h)
    for i in np.flatnonzero(valid):
        x, y = np.floor(xy[i]+0.5).astype(int)
        x, y = min(x,w-1), min(y,h-1)
        for a, r in enumerate((5, 13)):
            pix = im[max(0,y-r):y+r+1, max(0,x-r):x+r+1]
            od = -np.log((pix.astype(np.float32)+1)/256)
            stain = od @ np.array([.35,.50,.15], dtype=np.float32)
            tissue = stain > .12
            if tissue.sum() < max(8, .18*tissue.size):
                break
            dy = np.abs(np.diff(stain, axis=0))[tissue[1:] & tissue[:-1]]
            dx = np.abs(np.diff(stain, axis=1))[tissue[:,1:] & tissue[:,:-1]]
            vals = od[tissue]
            out[i, 6*a:6*a+6] = [*vals.mean(axis=0), stain[tissue].std(),
                                  (dy.sum()+dx.sum())/max(1, dy.size+dx.size), tissue.mean()]
        else:
            ok[i] = True
    if ok.any():
        scale = 1.4826*np.median(np.abs(out[ok]-np.median(out[ok],axis=0)),axis=0)
        out[ok] /= np.maximum(scale, .08)
    return out, ok


def neighbors(xy, sections, valid, rank):
    result = [None] * valid.size
    for sect in np.unique(sections[valid]):
        rows = np.flatnonzero(valid & (sections == sect))
        rows = rows[np.argsort(rank[rows])]
        if rows.size < 2:
            continue
        points, inv = np.unique(xy[rows], axis=0, return_inverse=True)
        batches = [[] for _ in range(points.shape[0])]
        for row, j in zip(rows, inv):
            if len(batches[j]) < 7:
                batches[j].append(row)
        tree = cKDTree(points)
        kp = min(7, len(points))
        ds, _ = tree.query(points, k=kp)
        ds = ds.reshape(-1, kp)
        shortlist = [None] * len(points)
        radius = float(np.median(ds[:,1])) if kp > 1 else 1.0
        radius = max(radius, 1e-12)
        for j, pt in enumerate(points):
            # Expand cutoff ties one unique location at a time; no S-by-S cache.
            cand = tree.query_ball_point(pt, np.nextafter(ds[j,-1], np.inf))
            pairs = []
            for other in cand:
                dist = float(np.linalg.norm(pt-points[other]))
                for row in batches[other]:
                    pairs.append((dist, int(rank[row]), row))
            pairs.sort()
            shortlist[j] = pairs[:7]
        for row, j in zip(rows, inv):
            result[row] = [(other, 1/(1+(dist/radius)**2)) for dist, _, other in shortlist[j] if row != other][:6]
    return result


def spatial_update(d, rel, call, sections, rank):
    s = rel.shape[0]
    features, image_ok = image_features(d, s)
    changed = selected = eligible = edge_changed = edge_eligible = 0
    magnitude = 0.0
    xy = d['coordinates'] if 'coordinates' in d.files else np.empty((0,2))
    if xy.shape == (s,2):
        valid = np.isfinite(xy).all(axis=1)
        if 'spatial_valid_mask' in d.files:
            valid &= mask(d, 'spatial_valid_mask', s)
        graph = neighbors(xy.astype(float, copy=False), sections, valid, rank)
        eligible = int(valid.sum())
        out = rel.copy() if any(graph) else rel
        for i, adj in enumerate(graph):
            if not adj or not call[i].any():
                continue
            js = np.array([j for j,_ in adj], dtype=np.intp)
            sp = np.array([w for _,w in adj], dtype=np.float32)
            pic = image_ok[i] & image_ok[js]
            selected += int(pic.any())
            imw = np.ones(js.size, dtype=np.float32)
            if pic.any():
                diff = ((features[js[pic]] - features[i])**2).mean(axis=1)
                imw[pic] = .30 + .70/(1+diff)
            delta = rel[js] - rel[i]
            joint = call[js] & call[i]
            weights = sp[:,None] * joint / (1+(delta/.30)**2)
            wi = weights*imw[:,None]
            den0 = 1+weights.sum(axis=0)
            den1 = 1+wi.sum(axis=0)
            # The leading one leaves absolute similarity able to attenuate update strength.
            rna = rel[i] + .10*(weights*delta).sum(axis=0)/den0
            colored = rel[i] + .10*(wi*delta).sum(axis=0)/den1
            out[i] = colored
            if pic.any():
                effect = np.abs(colored-rna)
                changed += int(np.any(effect > 1e-7))
                magnitude += float(effect.sum(dtype=np.float64))
            edge_eligible += js.size
            edge_changed += int(np.count_nonzero(np.any(np.abs(wi/den1-weights/den0)>1e-7,axis=1)))
        rel = out
    diagnostic('branch_coverage', 1, selected=int(selected), eligible=eligible)
    diagnostic('intervention', 1, selected=int(selected), eligible=eligible, changed=int(changed), mean_absolute_change=float(magnitude/max(1, rel.size)))
    diagnostic('intervention', 2, selected=int(edge_changed), eligible=int(edge_eligible), changed=int(edge_changed))
    return rel


def estimate_relative_cna(d, enable_split=True):
    x, obs = d['counts'], d['count_mask']
    if x.ndim != 2 or x.dtype.kind not in 'iu' or obs.shape != x.shape or obs.dtype.kind != 'b':
        raise ValueError('invalid counts/count_mask')
    s, g = x.shape
    refs = mask(d, 'reference_mask', s)
    spot = vector(d, 'spot_ids', s)
    sections = vector(d, 'section_ids', s)
    row_order = np.lexsort((spot, sections))
    rank = np.empty(s, dtype=np.intp)
    rank[row_order] = np.arange(s)
    b, go, offsets, chrom, blocks = genomic_axes(d, g)
    depth = depth_of(x, obs, go)
    cal = calibrate(x, obs, depth, refs, b, go, offsets, blocks)
    del x, obs
    diagnostic('intervention', 3, selected=int(cal.used.sum()), eligible=int((depth>0).sum()), changed=int(np.count_nonzero(cal.used != (refs & (depth>0)))))
    labels = membership(cal, depth, blocks, row_order, enable_split)
    ids = np.unique(labels[labels >= 0]).astype(np.int32, copy=False)
    z, se, evidence = pool_segments(cal, labels, ids, blocks)
    scores, all_support, attempted, margin = history_compare(z, se, evidence, cal.used.any())
    fields = dict(selected=int(attempted), eligible=int(all_support), changed=int(attempted))
    if margin is not None:
        fields['statistic_min'] = float(margin)
    diagnostic('intervention', 4, **fields)
    rel = smooth(cal, chrom)
    call, used = cal.call, cal.used
    del cal
    rel = spatial_update(d, rel, call, sections, rank)
    if rel.shape != (s,b) or call.shape != (s,b) or not np.isfinite(rel).all():
        raise ValueError('invalid internal CNA output')
    return dict(relative_cna=rel, callable_mask=call, clone_labels=labels,
                wgd_clone_ids=ids, wgd_score=scores, normal_reference_mask=used)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--input', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--no-split', action='store_true', help='same-input migrated unsplit experimental control')
    args = p.parse_args(argv)
    try:
        with np.load(args.input, allow_pickle=False) as d:
            result = estimate_relative_cna(d, not args.no_split)
        np.savez_compressed(args.output, **result)
    except (KeyError, ValueError, TypeError, OSError) as exc:
        print(f'candidate rejected input or output: {exc}', file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
