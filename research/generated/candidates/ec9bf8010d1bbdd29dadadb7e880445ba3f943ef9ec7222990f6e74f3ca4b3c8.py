#!/usr/bin/env python3
"""Expression-only bin CNA and model-conditional clone history inference."""
import argparse
import json
import sys
import numpy as np
from scipy.special import logsumexp
from scipy.spatial import cKDTree


def diag(stage, mechanism_id=0, **kwargs):
    print('[bioalgo-diagnostic] ' + json.dumps(dict(stage=stage, mechanism_id=mechanism_id, **kwargs), allow_nan=False), file=sys.stderr)


def weighted_median(x, w):
    good = np.isfinite(x) & np.isfinite(w) & (w > 0)
    if not np.any(good):
        return 0.0
    x, w = x[good], w[good]
    o = np.argsort(x, kind='mergesort')
    return float(x[o[np.searchsorted(np.cumsum(w[o]), 0.5 * np.sum(w), side='left')]])


def check_bool(x, shape, name):
    a = np.asarray(x)
    if a.shape != shape or a.dtype.kind != 'b':
        raise ValueError(name + ' must be boolean with the specified shape')
    return a


def get_axes(d, s, g):
    required = ('gene_to_bin', 'bin_ids', 'bin_chromosomes', 'bin_starts', 'bin_ends', 'bin_gene_counts', 'gene_ids')
    if any(k not in d.files for k in required):
        raise ValueError('missing host bin or gene axis')
    ids = np.asarray(d['gene_ids'])
    bins = np.asarray(d['bin_ids'])
    m = np.asarray(d['gene_to_bin'])
    chrom = np.asarray(d['bin_chromosomes'])
    start = np.asarray(d['bin_starts'])
    end = np.asarray(d['bin_ends'])
    ng = np.asarray(d['bin_gene_counts'])
    if ids.shape != (g,) or bins.ndim != 1 or len(bins) == 0 or m.shape != (g,) or m.dtype.kind not in 'iu':
        raise ValueError('invalid gene/bin axes')
    b = len(bins)
    if any(x.shape != (b,) for x in (chrom, start, end, ng)) or np.any(m < 0) or np.any(m >= b):
        raise ValueError('invalid bin metadata or map')
    if np.unique(ids).size != g or np.unique(bins).size != b:
        raise ValueError('gene and bin IDs must be unique')
    if not np.all(np.isfinite(start)) or not np.all(np.isfinite(end)) or np.any(end < start):
        raise ValueError('invalid bin coordinates')
    if ng.dtype.kind not in 'iu' or not np.array_equal(np.bincount(m, minlength=b), ng) or np.any(ng <= 0):
        raise ValueError('bin gene counts inconsistent with mapping')
    order = np.lexsort((ids, m))
    cuts = np.r_[0, np.cumsum(ng.astype(np.int64))]
    groups = [order[cuts[j]:cuts[j + 1]] for j in range(b)]
    # Host order is preserved. Consecutive runs, not genomic ID sorting, define paths.
    runs = []
    lo = 0
    for j in range(1, b + 1):
        if j == b or chrom[j] != chrom[lo]:
            runs.append((lo, j))
            lo = j
    return b, m, groups, runs


def depth_info(counts, mask):
    s, g = counts.shape
    dep = np.zeros(s, dtype=np.float64)
    n = np.zeros(s, dtype=np.int64)
    for lo in range(0, s, 256):
        hi = min(s, lo + 256)
        # Restrict both row and gene axes of temporary arrays.
        for gl in range(0, g, 1024):
            gh = min(g, gl + 1024)
            c = counts[lo:hi, gl:gh]
            m = mask[lo:hi, gl:gh]
            if c.dtype.kind not in 'iuf' or not np.all(np.isfinite(c)) or np.any(c < 0):
                raise ValueError('counts must be finite nonnegative numbers')
            dep[lo:hi] += np.sum(c, axis=1, where=m, dtype=np.float64)
            n[lo:hi] += np.sum(m, axis=1, dtype=np.int64)
    good = (dep > 0) & (n > 0)
    t = np.divide(dep, n, out=np.zeros(s), where=n > 0)
    a = float(np.median(t[good])) if np.any(good) else 1.0
    k = np.divide(a, t, out=np.zeros(s), where=good)
    return good, k


def gene_fit(counts, mask, k, rows):
    s, g = counts.shape
    total = np.zeros(g, dtype=np.float64)
    total2 = np.zeros(g, dtype=np.float64)
    kn = np.zeros(g, dtype=np.float64)
    support = np.zeros(g, dtype=np.int32)
    for gl in range(0, g, 512):
        gh = min(g, gl + 512)
        for rl in range(0, s, 256):
            rh = min(s, rl + 256)
            m = mask[rl:rh, gl:gh] & rows[rl:rh, None]
            x = np.asarray(counts[rl:rh, gl:gh], dtype=np.float64) * k[rl:rh, None]
            x *= m
            total[gl:gh] += x.sum(axis=0)
            total2[gl:gh] += np.square(x).sum(axis=0)
            kn[gl:gh] += (m * k[rl:rh, None]).sum(axis=0)
            support[gl:gh] += m.sum(axis=0)
    mu = np.divide(total, support, out=np.zeros(g), where=support > 0)
    var = np.maximum(0, np.divide(total2, support, out=np.zeros(g), where=support > 0) - mu * mu)
    poisson = mu * np.divide(kn, support, out=np.zeros(g), where=support > 0)
    phi = np.full(g, 0.2, dtype=np.float64)
    ok = (support >= 4) & (mu > 1e-10)
    phi[ok] = np.clip((var[ok] - poisson[ok]) / (mu[ok] ** 2), 0.0, 3.0)
    return mu, support, total, phi


def aggregate(counts, mask, k, groups, mu, phi):
    s = counts.shape[0]
    b = len(groups)
    a = np.zeros((s, b), np.float32)
    e = np.zeros((s, b), np.float32)
    h = np.zeros((s, b), np.float32)
    v = np.zeros((s, b), np.float32)
    for j, ix in enumerate(groups):
        # Further divide oversized host bins, without changing membership.
        for gl in range(0, len(ix), 128):
            ii = ix[gl:gl + 128]
            for rl in range(0, s, 256):
                rh = min(s, rl + 256)
                m = mask[rl:rh, ii]
                c = np.asarray(counts[rl:rh, ii], dtype=np.float64)
                c *= m
                kk = k[rl:rh, None]
                a[rl:rh, j] += (c * kk).sum(axis=1)
                e[rl:rh, j] += (m * mu[ii]).sum(axis=1)
                h[rl:rh, j] += m.sum(axis=1)
                v[rl:rh, j] += ((c + c * c * phi[ii]) * kk * kk).sum(axis=1)
    return a, e, h, v


def raw_profiles(a, e, h, valid, ref):
    b = a.shape[1]
    q = np.full(b, 1e-8, dtype=np.float64)
    use = ref if np.any(ref) else valid
    for j in range(b):
        vals = e[use & (h[:, j] > 0), j]
        vals = vals[vals > 0]
        if vals.size:
            q[j] = max(1e-8, 0.01 * float(np.median(vals)))
        a[:, j] = np.log2((a[:, j] + q[j]) / (e[:, j] + q[j]))
    for i in np.flatnonzero(valid):
        a[i] -= weighted_median(a[i], h[i])
    return q


def reference_select(pre, h, valid, supplied, runs):
    s, b = pre.shape
    smooth = np.empty_like(pre)
    for lo, hi in runs:
        for j in range(lo, hi):
            l, r = max(lo, j - 1), min(hi, j + 2)
            smooth[:, j] = np.median(pre[:, l:r], axis=1)
    used = np.zeros(s, dtype=bool)
    if np.any(supplied):
        ix = np.flatnonzero(supplied & valid)
        if ix.size <= 2:
            used[ix] = True
        else:
            center = np.median(smooth[ix], axis=0)
            dist = np.array([weighted_median(np.abs(smooth[i] - center), h[i]) for i in ix])
            med = float(np.median(dist))
            mad = 1.4826 * float(np.median(np.abs(dist - med)))
            used[ix[dist <= med + max(0.08, 3.0 * mad)]] = True
    else:
        ix = np.flatnonzero(valid)
        if ix.size >= 6 and b >= 8:
            magnitude = np.array([weighted_median(np.abs(smooth[i]), h[i]) for i in ix])
            # A neutral candidate must be distinguishable from an altered population
            # in both independent interleaved chromosome-bin views.
            candidate = magnitude < 0.12
            altered = magnitude > 0.22
            if np.sum(candidate) >= 3 and np.sum(altered) >= 2:
                for parity in (0, 1):
                    idx = np.arange(parity, b, 2)
                    ma = np.array([weighted_median(np.abs(smooth[i, idx]), h[i, idx]) for i in ix])
                    candidate &= ma < 0.16
                # Reproducible genomic block bootstrap; selection never uses WGD.
                blocks = [np.arange(l, min(l + 4, hi)) for lo, hi in runs for l in range(lo, hi, 4)]
                rng = np.random.default_rng(17)
                for _ in range(4):
                    sample = np.concatenate([blocks[j] for j in rng.integers(0, len(blocks), len(blocks))])
                    ma = np.array([weighted_median(np.abs(smooth[i, sample]), h[i, sample]) for i in ix])
                    candidate &= ma < 0.16
                if np.sum(candidate) >= 3:
                    used[ix[candidate]] = True
    return used


def segment_row(y, var, call, runs, penalty):
    out = y.copy()
    for lo, hi in runs:
        p = lo
        while p < hi:
            if not call[p]:
                p += 1
                continue
            end = p + 1
            while end < hi and call[end]:
                end += 1
            x = y[p:end].astype(float)
            w = 1.0 / np.maximum(var[p:end].astype(float), 1e-4)
            cw = np.r_[0., np.cumsum(w)]
            cx = np.r_[0., np.cumsum(w * x)]
            cx2 = np.r_[0., np.cumsum(w * x * x)]
            n = len(x)
            dp = np.full(n + 1, np.inf)
            prev = np.zeros(n + 1, dtype=int)
            dp[0] = -penalty
            for t in range(1, n + 1):
                z = np.arange(max(0, t - 64), t)
                sw = cw[t] - cw[z]
                costs = dp[z] + cx2[t] - cx2[z] - (cx[t] - cx[z]) ** 2 / sw + penalty
                q = int(np.argmin(costs))
                dp[t], prev[t] = costs[q], z[q]
            t = n
            while t:
                z = prev[t]
                out[p + z:p + t] = (cx[t] - cx[z]) / (cw[t] - cw[z])
                t = z
            p = end
    return out


def calibrate(counts, mask, k, valid, supplied, groups, runs):
    virtual, vsup, _, _ = gene_fit(counts, mask, k, valid)
    pre_a, pre_e, pre_h, pre_v = aggregate(counts, mask, k, groups, virtual, np.full(len(virtual), 0.2))
    raw_profiles(pre_a, pre_e, pre_h, valid, valid)
    used = reference_select(pre_a, pre_h, valid, supplied, runs)
    del pre_a, pre_e, pre_h, pre_v
    mu, support, sums, phi = gene_fit(counts, mask, k, used)
    mu = np.where(support > 0, mu, virtual)
    a, e, h, v = aggregate(counts, mask, k, groups, mu, phi)
    # A whole bin with zero supported expectation uses virtual expectation.
    fallback = np.array([not np.any((support[ix] > 0) & (mu[ix] > 0)) for ix in groups])
    for j in np.flatnonzero(fallback):
        ix = groups[j]
        for rl in range(0, len(valid), 256):
            rh = min(len(valid), rl + 256)
            e[rl:rh, j] = (mask[rl:rh, ix] * virtual[ix]).sum(axis=1)
    q = np.full(len(groups), 1e-8)
    use = used if np.any(used) else valid
    for j, ix in enumerate(groups):
        es = e[use & (h[:, j] > 0), j]
        es = es[es > 0]
        if es.size:
            q[j] = max(1e-8, 0.01 * float(np.median(es)))
        denom = np.log(2.0) * (a[:, j].astype(float) + q[j])
        v[:, j] = np.maximum(1e-4, v[:, j] / (denom * denom))
        a[:, j] = np.log2((a[:, j] + q[j]) / (e[:, j] + q[j]))
        # Reuse the expectation matrix for true leave-one-reference-out ratios.
        for i in np.flatnonzero(used):
            observed = mask[i, ix]
            xx = np.asarray(counts[i, ix], dtype=float) * k[i]
            ns = support[ix] - observed.astype(np.int32)
            loo = np.divide(sums[ix] - xx * observed, ns, out=virtual[ix].copy(), where=ns > 0)
            expected = float(np.sum(loo[observed]))
            obs = float(np.sum(xx[observed]))
            e[i, j] = np.log2((obs + q[j]) / (expected + q[j]))
    for i in np.flatnonzero(valid):
        a[i] -= weighted_median(a[i], h[i])
    for i in np.flatnonzero(used):
        e[i] -= weighted_median(e[i], h[i])
    offset = np.zeros(len(groups))
    null = np.full(len(groups), 0.12 ** 2)
    nr = int(used.sum())
    if nr >= 2:
        for j in range(len(groups)):
            rr = used & (h[:, j] > 0)
            if np.sum(rr) >= 2:
                z = e[rr, j].astype(float)
                offset[j] = np.median(z)
                null[j] = max(0.02 ** 2, (1.4826 * np.median(np.abs(z - offset[j]))) ** 2)
    a -= offset.astype(np.float32)[None, :]
    # Shared denominator uncertainty and null residual are log2 squared.
    shared = np.maximum(null / max(nr, 1), 0.04 ** 2 if nr < 2 else 0.0)
    v += (null + shared).astype(np.float32)[None, :]
    call = (h > 0) & valid[:, None] & np.isfinite(a)
    a[~call] = 0.0
    e.fill(0.0)
    cal = dict(used=used, mu=mu, support=support, null=null, shared=shared, fallback=fallback, q=q)
    diag('baseline', reference_count=nr, genes=int(len(mu)), median=float(np.median(mu)) if len(mu) else 0.0, mad=float(np.median(np.abs(mu - np.median(mu)))) if len(mu) else 0.0, zero_genes=int(np.sum(mu == 0)))
    diag('null_calibration', folds=nr if nr >= 2 else 0, arms=len(runs), offset_median=float(np.median(offset)), band_median=float(np.median(np.sqrt(null))), lambda_median=float(np.median(shared)), defaulted_genes=int(np.sum(support < 2)))
    return cal, a, h, v, call, e


def image_refine(d, profiles, call, valid, used, scratch):
    s, b = profiles.shape
    eligible = np.zeros(s, bool)
    selected = changed = 0
    total_change = 0.0
    if all(k in d.files for k in ('image_rgb', 'image_coordinates', 'image_available', 'image_mask', 'coordinates', 'section_ids')):
        available = np.asarray(d['image_available'])
        image = np.asarray(d['image_rgb'])
        xy = np.asarray(d['image_coordinates'])
        coords = np.asarray(d['coordinates'])
        sections = np.asarray(d['section_ids'])
        imask = check_bool(d['image_mask'], (s,), 'image_mask')
        spatial = check_bool(d['spatial_valid_mask'], (s,), 'spatial_valid_mask') if 'spatial_valid_mask' in d.files else np.ones(s, bool)
        if available.size != 1 or available.dtype.kind != 'b' or xy.shape != (s, 2) or coords.shape != (s, 2) or sections.shape != (s,) or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError('invalid spatial or image axes')
        if bool(available.reshape(-1)[0]) and image.shape[0] and image.shape[1]:
            eligible = valid & ~used & imask & spatial & np.all(np.isfinite(xy), axis=1) & np.all(np.isfinite(coords), axis=1)
            eligible &= (xy[:, 0] >= 0) & (xy[:, 1] >= 0) & (xy[:, 0] < image.shape[1]) & (xy[:, 1] < image.shape[0])
            features = np.zeros((s, 6), float)
            for i in np.flatnonzero(eligible):
                x, y = np.rint(xy[i]).astype(int)
                x, y = min(x, image.shape[1] - 1), min(y, image.shape[0] - 1)
                patch = image[max(0, y-4):min(image.shape[0], y+5), max(0, x-4):min(image.shape[1], x+5)].astype(float) / 255.0
                features[i, :3] = np.mean(patch, axis=(0, 1))
                features[i, 3:] = np.std(patch, axis=(0, 1))
            scratch[:] = profiles
            for sec in np.unique(sections[eligible]):
                ix = np.flatnonzero(eligible & (sections == sec))
                if len(ix) < 2:
                    continue
                tree = cKDTree(coords[ix])
                _, neigh = tree.query(coords[ix], k=min(5, len(ix)))
                for u, i in enumerate(ix):
                    js = ix[np.atleast_1d(neigh[u])[1:]]
                    vals, weights = [], []
                    for j in js:
                        common = call[i] & call[j]
                        if np.sum(common) < max(2, int(0.2*b)):
                            continue
                        dist = float(np.median(np.abs(scratch[i, common] - scratch[j, common])))
                        morph = float(np.sum((features[i] - features[j])**2))
                        weight = np.exp(-morph / 0.08 - dist * dist / 0.04)
                        if weight > 0.02:
                            vals.append(j); weights.append(weight)
                    if weights:
                        selected += 1
                        weights = np.asarray(weights)
                        for j, w in zip(vals, weights):
                            common = call[i] & call[j]
                            delta = 0.15 * w / (1.0 + weights.sum()) * (scratch[j, common] - scratch[i, common])
                            profiles[i, common] += delta
                            total_change += float(np.sum(np.abs(delta)))
                        if np.any(np.abs(profiles[i] - scratch[i]) > 1e-8):
                            changed += 1
    diag('intervention', mechanism_id=1, selected=int(selected), eligible=int(eligible.sum()), changed=int(changed), statistic_min=0.0, statistic_median=0.0, statistic_max=1.0, threshold=0.02, mean_absolute_change=float(total_change / max(1, selected*b)))


def clone_fit(profiles, call, valid, used):
    s, b = profiles.shape
    labels = np.full(s, -1, np.int32)
    eligible = np.flatnonzero(valid & ~used & (call.sum(axis=1) >= max(2, int(0.4*b))))
    if len(eligible) < 3 or b < 4:
        diag('intervention', mechanism_id=2, selected=0, eligible=int(len(eligible)), changed=0, statistic_min=0.0, statistic_median=0.0, statistic_max=0.0, threshold=0.04, mean_absolute_change=0.0)
        return labels
    train = (np.arange(b) % 5 != 0)
    hold = ~train
    # Streaming k-means: O(KB), never an S-by-S matrix.
    best = None
    maxk = min(6, len(eligible) // 3)
    for k in range(1, maxk + 1):
        centers = np.zeros((k, b), float)
        centers[0] = profiles[eligible[0]]
        near = np.full(len(eligible), np.inf)
        for c in range(1, k):
            for n, i in enumerate(eligible):
                m = call[i] & train
                dist = np.mean((profiles[i, m] - centers[c-1, m])**2) if np.any(m) else np.inf
                near[n] = min(near[n], dist)
            centers[c] = profiles[eligible[int(np.argmax(near))]]
        assign = np.zeros(len(eligible), dtype=int)
        for _ in range(5):
            sums = np.zeros((k, b)); ns = np.zeros((k, b))
            for n, i in enumerate(eligible):
                m = call[i] & train
                ds = np.mean((centers[:, m] - profiles[i, m])**2, axis=1) if np.any(m) else np.full(k, np.inf)
                c = int(np.argmin(ds)); assign[n] = c
                sums[c] += profiles[i] * call[i]; ns[c] += call[i]
            centers = np.divide(sums, ns, out=centers, where=ns > 0)
        loss = 0.0
        disagreements = 0
        for n, i in enumerate(eligible):
            m = call[i] & hold
            if np.any(m):
                ds = np.mean((centers[:, m] - profiles[i, m])**2, axis=1)
                loss += float(ds[assign[n]])
                disagreements += int(np.argmin(ds) != assign[n])
        score = loss / len(eligible) + 0.004 * k * np.log(len(eligible) + 1) + 0.01 * disagreements / len(eligible)
        if best is None or score < best[0]:
            best = (score, centers.copy(), assign.copy())
    _, centers, assign = best
    for n, i in enumerate(eligible):
        m = call[i]
        ds = np.mean((centers[:, m] - profiles[i, m])**2, axis=1)
        order = np.argsort(ds)
        c = int(order[0])
        margin = float(ds[order[1]] - ds[order[0]]) if len(order) > 1 else 1.0
        if ds[c] < 0.16 and margin > 0.002 and np.sum(assign == c) >= 3:
            labels[i] = c
    # Reindex only labels that survived uncertainty filtering.
    ids = np.unique(labels[labels >= 0])
    for new, old in enumerate(ids):
        labels[labels == old] = new + 10000
    labels[labels >= 10000] -= 10000
    selected = int(np.sum(labels >= 0))
    diag('intervention', mechanism_id=2, selected=selected, eligible=int(len(eligible)), changed=selected, statistic_min=0.0, statistic_median=float(best[0]), statistic_max=float(best[0]), threshold=0.04, mean_absolute_change=0.0)
    return labels


def clone_summary(profiles, var, call, labels, support_bins, parity=None):
    ids = np.unique(labels[labels >= 0])
    b = profiles.shape[1]
    means = np.zeros((len(ids), b)); vv = np.ones((len(ids), b)); observed = np.zeros((len(ids), b), bool)
    for c, label in enumerate(ids):
        ix = np.flatnonzero(labels == label)
        if parity is not None:
            ix = ix[parity::2]
        if not len(ix):
            continue
        for j in range(b):
            rows = ix[call[ix, j]]
            if len(rows) and support_bins[j]:
                x = profiles[rows, j].astype(float)
                means[c, j] = np.median(x)
                spread = (1.4826 * np.median(np.abs(x - means[c, j]))) ** 2
                vv[c, j] = max(0.0025, spread / max(1, len(rows)) + float(np.median(var[rows, j])) / len(rows))
                observed[c, j] = True
    return ids, means, vv, observed


def tree_proposals(means, obs):
    k = len(means)
    star = [-1] * k
    if k < 2:
        return [star]
    # Greedy diploid-rooted minimum-distance tree; order is a rooted Prim expansion.
    parents = [-2] * k
    left = set(range(k)); visited = []
    first = min(left, key=lambda c: float(np.mean(means[c, obs[c]]**2)) if np.any(obs[c]) else np.inf)
    parents[first] = -1; left.remove(first); visited.append(first)
    while left:
        best = (np.inf, None, None)
        for j in sorted(left):
            for i in visited:
                m = obs[i] & obs[j]
                d = float(np.mean((means[i, m] - means[j, m])**2)) if np.any(m) else np.inf
                if d < best[0]:
                    best = (d, i, j)
        if best[2] is None:
            j = min(left); parent = -1
        else:
            _, parent, j = best
        parents[j] = parent; visited.append(j); left.remove(j)
    return [star, parents] if parents != star else [star]


def history_evidence(means, vv, obs, runs, parents, cap, strength, shift):
    k, b = means.shape
    states = np.arange(cap + 1, dtype=float)
    children = [[j for j, p in enumerate(parents) if p == i] for i in range(k)]
    roots = [i for i, p in enumerate(parents) if p == -1]
    order = []
    def visit(i):
        for j in children[i]: visit(j)
        order.append(i)
    for i in roots: visit(i)
    # Interval evidence is integrated over fixed chromosome-local blocks; each
    # block's weighted mean is one shared segment-event observation.
    blocks = [(l, min(l+4, hi)) for lo, hi in runs for l in range(lo, hi, 4)]
    scenarios = [-2, -1] + list(range(k))  # none, common edge, descendant edge
    result = np.empty(len(scenarios))
    for ss, event in enumerate(scenarios):
        integrals = []
        for rho in (0.4, 0.7, 1.0):
            prediction = np.log2(np.maximum(1e-6, (1-rho) + rho*states/2))
            for center in (-0.5, 0.0, 0.5):
                evidence = 0.0
                for lo, hi in blocks:
                    messages = [None] * k
                    for c in order:
                        m = obs[c, lo:hi]
                        if np.any(m):
                            w = 1.0 / vv[c, lo:hi][m]
                            x = means[c, lo:hi][m] + shift
                            y = float(np.sum(w*x) / np.sum(w))
                            noise = max(0.01, 1.0 / np.sum(w))
                            emission = -0.5 * (y - (prediction - center))**2 / noise
                        else:
                            emission = np.zeros(cap+1)
                        for child in children[c]:
                            emission = emission + messages[child]
                        factor = 2.0 if event == c else 1.0
                        delta = np.abs(states[None, :] - factor * states[:, None])
                        transition = -strength * delta - 0.7 * (delta > 0)
                        # Normalize event transitions over child state.
                        transition -= logsumexp(transition, axis=1)[:, None]
                        messages[c] = logsumexp(transition + emission[None, :], axis=1)
                    root_state = min(cap, 4 if event == -1 else 2)
                    evidence += sum(messages[r][root_state] for r in roots)
                integrals.append(evidence)
        result[ss] = logsumexp(integrals) - np.log(len(integrals))
    return result


def history_scores(profiles, var, call, labels, cal, groups, runs):
    # History never incorporates a bin whose pooled expression contains any
    # gene lacking actual normal-reference support.
    support_bins = np.array([np.all(cal['support'][ix] > 0) and not cal['fallback'][j] for j, ix in enumerate(groups)])
    ids, means, vv, obs = clone_summary(profiles, var, call, labels, support_bins)
    scores = np.full(len(ids), np.nan)
    if not len(ids) or not np.any(cal['used']):
        print('[candidate-history] ' + json.dumps(dict(clones=int(len(ids)), finite=0, prior_range=0.0, equivalent_profile_difference=0.0)), file=sys.stderr)
        diag('intervention', mechanism_id=3, selected=0, eligible=int(len(ids)), changed=0, statistic_min=0.0, statistic_median=0.0, statistic_max=0.0, threshold=0.15, mean_absolute_change=0.0)
        return ids, scores
    trees = tree_proposals(means, obs)
    posterior_sets = []
    prior_sets = []
    bounds_ok = True
    equivalent = []
    for parity, shift in ((None, 0.0), (0, float(np.median(np.sqrt(cal['shared'])))), (1, -float(np.median(np.sqrt(cal['shared']))))):
        _, mm, vv0, oo = clone_summary(profiles, var, call, labels, support_bins, parity)
        for tree in trees:
            for strength in (0.7, 1.4):
                e8 = history_evidence(mm, vv0, oo, runs, tree, 8, strength, shift)
                e12 = history_evidence(mm, vv0, oo, runs, tree, 12, strength, shift)
                # Equal prior mass for no event and any event, divided over alternatives.
                logprior = np.r_[np.log(0.5), np.full(len(ids)+1, np.log(0.5/(len(ids)+1)))]
                pp8 = np.exp(e8 + logprior - logsumexp(e8 + logprior))
                pp = np.exp(e12 + logprior - logsumexp(e12 + logprior))
                if np.max(np.abs(pp - pp8)) > 0.05:
                    bounds_ok = False
                equivalent.append(float(np.max(np.abs((e12-e12[0]) - (e8-e8[0])))))
                clonep = np.zeros(len(ids))
                for c in range(len(ids)):
                    clonep[c] = pp[1]
                    p = c
                    while p != -1:
                        clonep[c] += pp[2+p]
                        p = tree[p]
                (posterior_sets if strength == 0.7 else prior_sets).append(clonep)
    if bounds_ok:
        out = np.mean(posterior_sets, axis=0)
        enough = obs.sum(axis=1) >= max(4, int(0.15*profiles.shape[1]))
        scores[enough] = out[enough]
    p0 = np.mean(posterior_sets, axis=0)
    p1 = np.mean(prior_sets, axis=0)
    # For pure mixture, doubling every positive state and shifting the
    # centering nuisance by one log2 unit leaves the profile identical.
    state = np.array([1.0, 2.0, 3.0])
    equiv = float(np.max(np.abs(np.log2(state/2.0) - (np.log2(2.0*state/2.0)-1.0))))
    print('[candidate-history] ' + json.dumps(dict(clones=int(len(ids)), finite=int(np.isfinite(scores).sum()), prior_range=float(np.max(np.abs(p0-p1))), equivalent_profile_difference=equiv, copy_bound_logevidence_difference=float(max(equivalent) if equivalent else 0.0), bound_stable=int(bounds_ok)), allow_nan=False), file=sys.stderr)
    finite = scores[np.isfinite(scores)]
    selected = int(len(finite))
    diag('intervention', mechanism_id=3, selected=selected, eligible=int(len(ids)), changed=int(np.sum(np.abs(finite-0.5)>1e-12)), statistic_min=float(np.min(finite)) if selected else 0.0, statistic_median=float(np.median(finite)) if selected else 0.0, statistic_max=float(np.max(finite)) if selected else 0.0, threshold=0.15, mean_absolute_change=float(np.mean(np.abs(finite-0.5))) if selected else 0.0)
    return ids, scores


def estimate(d, counts, mask, ref, groups, runs):
    s = len(counts); b = len(groups)
    valid, k = depth_info(counts, mask)
    if not np.any(valid):
        for mechanism in range(4):
            diag('intervention', mechanism_id=mechanism, selected=0, eligible=0, changed=0, statistic_min=0.0, statistic_median=0.0, statistic_max=0.0, threshold=0.0, mean_absolute_change=0.0)
        print('[candidate-coverage] ' + json.dumps(dict(positive_depth=0, used_normal=0, assigned=0, eligible_nonreference=0, clones=0, finite_history=0)), file=sys.stderr)
        return (np.zeros((s,b), np.float32), np.zeros((s,b), bool), np.full(s, -1, np.int32), np.empty(0, np.int32), np.empty(0, float), np.zeros(s, bool))
    cal, a, h, var, call, scratch = calibrate(counts, mask, k, valid, ref, groups, runs)
    before = 0.0; changed = 0; eligible = int(valid.sum())
    penalty = max(2.0, 2.0 * np.log(max(2, b)) * (1.0 + float(np.median(cal['null']))))
    for i in np.flatnonzero(valid):
        old = a[i].copy()
        a[i] = segment_row(a[i], var[i], call[i], runs, penalty)
        diff = np.abs(a[i] - old)
        if np.any(diff > 1e-8): changed += 1
        before += float(diff.sum())
    diag('intervention', mechanism_id=0, selected=eligible, eligible=eligible, changed=changed, statistic_min=float(penalty), statistic_median=float(penalty), statistic_max=float(penalty), threshold=float(penalty), mean_absolute_change=float(before/max(1,eligible*b)))
    image_refine(d, a, call, valid, cal['used'], scratch)
    labels = clone_fit(a, call, valid, cal['used'])
    ids, scores = history_scores(a, var, call, labels, cal, groups, runs)
    sizes = np.array([np.sum(labels == c) for c in ids], dtype=int)
    supported = np.array([np.all(cal['support'][ix] > 0) and not cal['fallback'][j] for j, ix in enumerate(groups)])
    fractions = np.array([np.mean(np.any(call[labels == c], axis=0) & supported) for c in ids], dtype=float)
    print('[candidate-coverage] ' + json.dumps(dict(positive_depth=int(valid.sum()), used_normal=int(cal['used'].sum()), assigned=int(np.sum(labels >= 0)), eligible_nonreference=int(np.sum(valid & ~cal['used'])), clones=int(len(ids)), clone_size_min=int(sizes.min()) if sizes.size else 0, clone_size_median=float(np.median(sizes)) if sizes.size else 0.0, clone_size_max=int(sizes.max()) if sizes.size else 0, supported_fraction_median=float(np.median(fractions)) if fractions.size else 0.0, finite_history=int(np.isfinite(scores).sum()), materially_away=int(np.sum(np.isfinite(scores) & (np.abs(scores-0.5) > 0.1)))), allow_nan=False), file=sys.stderr)
    return a, call, labels, ids.astype(np.int32), scores, cal['used']


def write_payload(path, result):
    a, call, labels, ids, scores, used = result
    np.savez_compressed(path, relative_cna=a.astype(np.float32, copy=False), callable_mask=call, clone_labels=labels, wgd_clone_ids=ids, wgd_score=scores, normal_reference_mask=used)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', required=True)
    ap.add_argument('--output', required=True)
    args = ap.parse_args(argv)
    shape = None
    try:
        with np.load(args.input, allow_pickle=False) as d:
            counts = np.asarray(d['counts'])
            if counts.ndim != 2:
                raise ValueError('counts must be 2-D')
            s, g = counts.shape
            b, mapping, groups, runs = get_axes(d, s, g)
            shape = (s, b)
            mask = check_bool(d['count_mask'], counts.shape, 'count_mask')
            ref = check_bool(d['reference_mask'], (s,), 'reference_mask')
            result = estimate(d, counts, mask, ref, groups, runs)
            if result[0].shape != shape or result[1].shape != shape or not np.all(np.isfinite(result[0])):
                raise ValueError('invalid internal CNA result')
            write_payload(args.output, result)
    except (ValueError, TypeError, KeyError, IndexError) as ex:
        print('input rejected: ' + str(ex), file=sys.stderr)
        if shape is not None:
            s, b = shape
            write_payload(args.output, (np.zeros((s,b), np.float32), np.zeros((s,b), bool), np.full(s, -1, np.int32), np.empty(0, np.int32), np.empty(0, float), np.zeros(s, bool)))
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
