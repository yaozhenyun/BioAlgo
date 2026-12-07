#!/usr/bin/env python3
"""Two-stage bin CNA and model-conditional clone history inference."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
os.environ.setdefault('OMP_NUM_THREADS', '2')
import argparse
import json
import zipfile
import numpy as np
from scipy.spatial import cKDTree
from scipy.special import logsumexp, expit


def require(ok, message):
    if not ok:
        raise ValueError(message)


def diagnostic(mid, eligible, selected, changed, total, lo, hi):
    # Statistics describe absolute within-execution changes, in log2 units.
    print('[bioalgo-diagnostic] ' + json.dumps(dict(
        stage='intervention', mechanism_id=mid, eligible=int(eligible),
        selected=int(selected), changed=int(changed), statistic_min=float(lo),
        statistic_max=float(hi), mean_absolute_change=float(total / eligible if eligible else 0),
        threshold=0.0)), flush=True)


def load(path):
    keys = ['counts', 'count_mask', 'chromosomes', 'starts', 'ends', 'gene_ids',
            'spot_ids', 'section_ids', 'reference_mask', 'gene_to_bin', 'bin_ids',
            'bin_chromosomes', 'bin_starts', 'bin_ends', 'bin_gene_counts']
    optional = ['coordinates', 'spatial_valid_mask', 'image_rgb', 'image_coordinates',
                'image_available', 'image_mask']
    with np.load(path, allow_pickle=False) as archive:
        require(all(k in archive for k in keys), 'missing mandatory input axis')
        d = {k: archive[k] for k in keys}
        d.update({k: archive[k] for k in optional if k in archive})
    X, M = d['counts'], d['count_mask']
    require(X.ndim == 2 and X.dtype.kind in 'iu', 'counts must be integer matrix')
    S, G = X.shape
    require(M.shape == X.shape and M.dtype == np.bool_, 'invalid count mask')
    for k in ['chromosomes', 'starts', 'ends', 'gene_ids', 'gene_to_bin']:
        require(d[k].shape == (G,), 'invalid gene axis ' + k)
    for k in ['spot_ids', 'section_ids', 'reference_mask']:
        require(d[k].shape == (S,), 'invalid spot axis ' + k)
    require(d['reference_mask'].dtype == np.bool_, 'invalid reference mask')
    require(d['bin_ids'].ndim == 1, 'invalid bin IDs')
    B = len(d['bin_ids'])
    for k in ['bin_chromosomes', 'bin_starts', 'bin_ends', 'bin_gene_counts']:
        require(d[k].shape == (B,), 'invalid bin axis ' + k)
    for k in ['starts', 'ends', 'bin_starts', 'bin_ends']:
        require(d[k].dtype.kind in 'iuf' and np.isfinite(d[k]).all(), 'invalid genomic coordinates')
    require(np.all(d['ends'] >= d['starts']) and np.all(d['bin_ends'] >= d['bin_starts']), 'reversed interval')
    require(len(np.unique(d['gene_ids'])) == G and len(np.unique(d['bin_ids'])) == B, 'nonunique IDs')
    mapping = d['gene_to_bin']
    require(mapping.dtype.kind in 'iu', 'invalid gene_to_bin type')
    require((G == 0 and B == 0) or (G > 0 and B > 0 and mapping.min() >= 0 and mapping.max() < B), 'invalid bin map')
    sizes = np.bincount(mapping.astype(np.int64), minlength=B)
    require(np.array_equal(sizes, d['bin_gene_counts']) and np.all((sizes > 0) & (sizes <= 25)), 'invalid bin sizes')
    order = np.lexsort((d['gene_ids'], d['ends'], d['starts'], mapping))
    cuts = np.r_[0, np.cumsum(sizes)]
    bins = [order[cuts[b]:cuts[b+1]] for b in range(B)]
    for b, genes in enumerate(bins):
        require(np.all(d['chromosomes'][genes] == d['bin_chromosomes'][b]), 'cross-chromosome bin')
        require(d['bin_starts'][b] == np.min(d['starts'][genes]) and d['bin_ends'][b] == np.max(d['ends'][genes]), 'inconsistent bin intervals')
    runs = []
    start = 0
    for b in range(1, B + 1):
        if b == B or d['bin_chromosomes'][b] != d['bin_chromosomes'][start]:
            runs.append((start, b))
            start = b
    require(len(runs) == len(np.unique(d['bin_chromosomes'])), 'noncontiguous chromosome axis')
    for start, end in runs:
        require(np.all(sizes[start:end-1] == 25), 'nonterminal partial bin')
        genes = np.concatenate(bins[start:end])
        expected = genes[np.lexsort((d['gene_ids'][genes], d['ends'][genes], d['starts'][genes]))]
        require(np.array_equal(genes, expected), 'noncanonical genomic bin order')
    for k in ['coordinates', 'image_coordinates']:
        if k in d:
            require(d[k].shape == (S, 2), 'invalid coordinate shape')
    for k in ['spatial_valid_mask', 'image_mask']:
        if k in d:
            require(d[k].shape == (S,) and d[k].dtype == np.bool_, 'invalid availability mask')
    if 'image_available' in d:
        require(d['image_available'].shape == () and d['image_available'].dtype == np.bool_, 'invalid image flag')
    if 'image_rgb' in d:
        im = d['image_rgb']
        require(im.ndim == 3 and im.shape[2] == 3 and im.dtype == np.uint8, 'invalid image')
    blocks = [(a, min(a+8, end), ci) for ci, (start, end) in enumerate(runs) for a in range(start, end, 8)]
    return d, order, bins, runs, blocks


def tiles(S, order):
    for a in range(0, len(order), 256):
        g = order[a:a+256]
        step = max(1, 1000000 // len(g))
        for s in range(0, S, step):
            yield slice(s, min(s+step, S)), g


def depth(X, M, order):
    S = len(X)
    D = np.zeros(S, dtype=np.float64)
    A = np.zeros(S, dtype=np.int64)
    for rows, g in tiles(S, order):
        counts = X[rows, :][:, g]
        mask = M[rows, :][:, g]
        require(np.all(counts >= 0), 'negative counts')
        D[rows] += np.sum(counts, axis=1, where=mask, dtype=np.float64)
        A[rows] += mask.sum(axis=1)
    q = np.divide(D, A, out=np.zeros(S), where=A > 0)
    require(np.isfinite(q).all(), 'nonfinite depth')
    return q


def gene_baseline(X, M, q, R, order):
    G = X.shape[1]
    all_sum, ref_sum = np.zeros(G), np.zeros(G)
    all_n, ref_n = np.zeros(G, dtype=np.int64), np.zeros(G, dtype=np.int64)
    for rows, g in tiles(len(X), order):
        mask = M[rows, :][:, g] & (q[rows, None] > 0)
        u = X[rows, :][:, g].astype(np.float64)
        np.divide(u, q[rows, None], out=u, where=mask)
        u[~mask] = 0
        all_sum[g] += u.sum(axis=0)
        all_n[g] += mask.sum(axis=0)
        ref = R[rows]
        ref_sum[g] += u[ref].sum(axis=0)
        ref_n[g] += mask[ref].sum(axis=0)
    a = np.divide(all_sum, all_n, out=np.ones(G), where=all_n > 0)
    np.divide(ref_sum, ref_n, out=a, where=ref_n > 0)
    return a, ref_n == 0


def aggregate(X, M, q, a, bins, C=None):
    S, B = len(X), len(bins)
    z = np.zeros((S, B), dtype=np.float32)
    build_mask = C is None
    if build_mask:
        C = np.zeros((S, B), dtype=bool)
    for b, g in enumerate(bins):
        step = max(1, 1000000 // len(g))
        for s in range(0, S, step):
            rows = slice(s, min(S, s+step))
            m = M[rows, :][:, g]
            y = np.sum(X[rows, :][:, g], axis=1, where=m, dtype=np.float64)
            e = q[rows] * np.sum(m * a[g], axis=1, dtype=np.float64)
            c = (q[rows] > 0) & m.any(axis=1)
            if build_mask:
                C[rows, b] = c
            z[rows, b] = np.where(c, np.log2((y+0.5)/(e+0.5)), 0)
    return z, C


def coarse(f, C, blocks):
    out = np.full((len(f), len(blocks)), np.nan, dtype=np.float32)
    for j, (a, b, _) in enumerate(blocks):
        n = C[:, a:b].sum(axis=1)
        out[:, j] = np.divide(np.sum(f[:, a:b], axis=1, where=C[:, a:b], dtype=np.float64), n,
                              out=np.full(len(f), np.nan), where=n > 0)
    return out


def center(x, C):
    for s in range(len(x)):
        if C[s].any():
            x[s, C[s]] -= np.median(x[s, C[s]])
        x[s, ~C[s]] = 0


def represented(C, runs):
    n = np.zeros(len(C), dtype=np.int32)
    for a, b in runs:
        n += C[:, a:b].any(axis=1)
    return n


def fit_calibration(X, M, q, supplied, order, bins, runs, blocks):
    a, _ = gene_baseline(X, M, q, supplied, order)
    z, C = aggregate(X, M, q, a, bins)
    center(z, C)
    cp = coarse(z, C, blocks)
    t = np.full(len(X), np.nan)
    for s in range(len(X)):
        valid = np.isfinite(cp[s])
        if valid.any():
            t[s] = np.median(np.abs(cp[s, valid]))
    del cp
    R = np.zeros(len(X), dtype=bool)
    if supplied.any():
        eligible = supplied & (q > 0) & np.isfinite(t)
        if eligible.any():
            med = np.median(t[eligible])
            mad = np.median(np.abs(t[eligible] - med))
            R = eligible & (t <= med + 3 * max(0.05, 1.4826*mad))
    else:
        proposed = (q > 0) & (t <= 0.10) & (C.sum(axis=1) >= 20) & (represented(C, runs) >= 2)
        if proposed.sum() >= 5 and np.any((q > 0) & np.isfinite(t) & (t >= 0.25)):
            R = proposed
    del z
    a, unsupported = gene_baseline(X, M, q, R, order)
    x, _ = aggregate(X, M, q, a, bins, C)
    r = np.zeros(len(bins))
    sigma = np.full(len(bins), 0.35)
    for b in range(len(bins)):
        values = x[R & C[:, b], b].astype(np.float64)
        if len(values):
            r[b] = np.median(values)
        if len(values) >= 3:
            sigma[b] = max(0.15, 1.4826*np.median(np.abs(values-r[b])))
        x[C[:, b], b] -= r[b]
    center(x, C)
    calibration = dict(reference_mask=R, baseline=a, unsupported=unsupported, r=r, sigma=sigma)
    return x, C, calibration


def tv1d(y, lam=0.20):
    """Exact direct envelope algorithm for unit-weight 1-D TV, free endpoints."""
    n = len(y)
    if n <= 1:
        return np.asarray(y, dtype=np.float64).copy()
    y = np.asarray(y, dtype=np.float64)
    out = np.empty(n)
    k = k0 = kplus = kminus = 0
    vmin, vmax = y[0]-lam, y[0]+lam
    umin, umax = lam, -lam
    while True:
        while k == n-1:
            if umin < 0:
                out[k0:kminus+1] = vmin
                k0 = kminus+1
                k = kplus = kminus = k0
                vmin, vmax = y[k0], y[k0]+2*lam
                umin, umax = lam, -lam
            elif umax > 0:
                out[k0:kplus+1] = vmax
                k0 = kplus+1
                k = kplus = kminus = k0
                vmin, vmax = y[k0]-2*lam, y[k0]
                umin, umax = lam, -lam
            else:
                out[k0:n] = vmin + umin/(k-k0+1)
                return out
        umin += y[k+1]-vmin
        umax += y[k+1]-vmax
        if umin < -lam:
            out[k0:kminus+1] = vmin
            k0 = kminus+1
            k = kplus = kminus = k0
            vmin, vmax = y[k0], y[k0]+2*lam
            umin, umax = lam, -lam
        elif umax > lam:
            out[k0:kplus+1] = vmax
            k0 = kplus+1
            k = kplus = kminus = k0
            vmin, vmax = y[k0]-2*lam, y[k0]
            umin, umax = lam, -lam
        else:
            k += 1
            if umin >= lam:
                vmin += (umin-lam)/(k-k0+1)
                umin = lam
                kminus = k
            if umax <= -lam:
                vmax += (umax+lam)/(k-k0+1)
                umax = -lam
                kplus = k


def tv_runs(x, C, runs):
    eligible = int(C.sum())
    changed = selected = 0
    total = hi = 0.0
    lo = float('inf')
    for s in range(len(x)):
        for a, b in runs:
            flags = np.r_[False, C[s, a:b], False]
            edges = np.flatnonzero(flags[1:] != flags[:-1]) + a
            for start, end in zip(edges[::2], edges[1::2]):
                old = x[s, start:end].copy()
                x[s, start:end] = tv1d(old)
                delta = np.abs(x[s, start:end].astype(float)-old)
                selected += end-start if end-start > 1 else 0
                changed += np.count_nonzero(delta)
                total += delta.sum()
                hi = max(hi, float(delta.max()))
                lo = min(lo, float(delta.min()))
    diagnostic(0, eligible, selected, changed, total, lo if eligible else 0, hi)
    return x


def neighbors(d, q):
    S = len(q)
    result = np.full((S, 6), -1, dtype=np.int64)
    if 'coordinates' not in d:
        return result
    xy = np.asarray(d['coordinates'], dtype=float)
    valid = (q > 0) & np.isfinite(xy).all(axis=1)
    if 'spatial_valid_mask' in d:
        valid &= d['spatial_valid_mask']
    for section in np.unique(d['section_ids'][valid]):
        ids = np.flatnonzero(valid & (d['section_ids'] == section))
        if len(ids) < 2:
            continue
        points = xy[ids]
        tree = cKDTree(points)
        take = min(6, len(ids)-1)
        for local, s in enumerate(ids):
            distances, near = tree.query(points[local], k=min(len(ids), take+1), eps=0)
            radius = float(np.max(distances))
            pool = np.asarray(tree.query_ball_point(points[local], np.nextafter(radius, np.inf), eps=0), dtype=np.int64)
            pool = pool[pool != local]
            dist = np.hypot(points[pool, 0]-points[local, 0], points[pool, 1]-points[local, 1])
            rank = np.lexsort((ids[pool], dist))
            chosen = ids[pool[rank[:take]]]
            require(len(chosen) == take, 'neighbor tie enumeration failed')
            result[s, :take] = chosen
    return result


def image_features(d, S):
    h = np.zeros((S, 6), dtype=np.float32)
    valid = np.zeros(S, dtype=bool)
    if not bool(d.get('image_available', False)):
        return h, valid
    require(all(k in d for k in ['image_rgb', 'image_coordinates', 'image_mask']), 'missing available image arrays')
    image, xy = d['image_rgb'], d['image_coordinates']
    H, W = image.shape[:2]
    for s in np.flatnonzero(d['image_mask']):
        x, y = xy[s]
        if not (np.isfinite(x) and np.isfinite(y) and 0 <= x < W and 0 <= y < H):
            continue
        x, y = int(np.floor(x)), int(np.floor(y))
        patch = image[max(0, y-8):min(H, y+9), max(0, x-8):min(W, x+9)].reshape(-1, 3)
        if len(patch):
            h[s, :3] = patch.mean(axis=0)/255.0
            h[s, 3:] = patch.std(axis=0)/255.0
            valid[s] = True
    return h, valid


def borrow(v, C, d, q):
    nb = neighbors(d, q)
    h, im = image_features(d, len(v))
    f = v.copy()  # Synchronous: every donor reads only v, never the destination.
    selected = changed = 0
    eligible = int(C.sum())
    total = hi = 0.0
    lo = float('inf')
    for s in range(len(v)):
        donors = nb[s, nb[s] >= 0]
        numer = np.zeros(v.shape[1], dtype=np.float64)
        denom = np.zeros(v.shape[1], dtype=np.float64)
        for t in donors:
            w = np.exp(-np.sum((h[s].astype(float)-h[t])**2)/0.25) if im[s] and im[t] else 1.0
            valid = C[s] & C[t] & (np.abs(v[t].astype(float)-v[s]) <= 0.5)
            numer[valid] += w*v[t, valid]
            denom[valid] += w
        use = C[s] & (denom > 0)
        f[s, use] = 0.8*v[s, use] + 0.2*numer[use]/denom[use]
        delta = np.abs(f[s, C[s]].astype(float)-v[s, C[s]])
        selected += use.sum()
        changed += np.count_nonzero(delta)
        total += delta.sum()
        if len(delta):
            hi = max(hi, float(delta.max()))
            lo = min(lo, float(delta.min()))
    diagnostic(1, eligible, selected, changed, total, lo if eligible else 0, hi)
    return f


def distances(row, profiles):
    valid = np.isfinite(profiles) & np.isfinite(row)[None, :]
    n = valid.sum(axis=1)
    diff = np.where(valid, profiles.astype(float)-row, 0)
    return np.sqrt(np.divide(np.sum(diff*diff, axis=1), n, out=np.full(len(profiles), np.inf), where=n >= 2))


def group_profile(f, C, members):
    B = f.shape[1]
    p = np.zeros(B, dtype=np.float32)
    mask = np.zeros(B, dtype=bool)
    for b in range(B):
        rows = members[C[members, b]]
        if len(rows):
            p[b] = np.median(f[rows, b])
            mask[b] = True
    return p, mask


def infer_clones(f, C, calibration, runs, blocks):
    cp = coarse(f, C, blocks)
    candidate = (~calibration['reference_mask']) & (C.sum(axis=1) >= 20) & (represented(C, runs) >= 2) & (np.sum(np.abs(cp) >= 0.25, axis=1) >= 2)
    rows = np.flatnonzero(candidate)
    labels = np.full(len(f), -1, dtype=np.int64)
    leaders = []
    for s in rows:
        ds = distances(cp[s], cp[leaders]) if leaders else np.empty(0)
        if len(ds) and np.min(ds) <= 0.20:
            labels[s] = int(np.argmin(ds))
        elif len(leaders) < 32:
            labels[s] = len(leaders)
            leaders.append(s)
    active = list(range(len(leaders)))
    for _ in range(2):
        if not active:
            break
        profiles = []
        for k in active:
            p, mask = group_profile(f, C, np.flatnonzero(labels == k))
            profiles.append(coarse(p[None, :], mask[None, :], blocks)[0])
        profiles = np.asarray(profiles)
        updated = np.full(len(f), -1, dtype=np.int64)
        # Every original candidate may re-enter; profile updates are synchronous.
        for s in rows:
            ds = distances(cp[s], profiles)
            rank = np.argsort(ds, kind='stable')
            best = ds[rank[0]]
            second = ds[rank[1]] if len(rank) > 1 else np.inf
            if np.isfinite(best) and best <= 0.20 and second-best >= 0.05:
                updated[s] = active[rank[0]]
        active = [k for k in active if np.count_nonzero(updated == k) >= 3]
        updated[~np.isin(updated, active)] = -1
        labels = updated
    active.sort(key=lambda k: int(np.flatnonzero(labels == k)[0]))
    final = np.full(len(f), -1, dtype=np.int64)
    for k, old in enumerate(active):
        final[labels == old] = k
    return final


def history_posterior(p, e, valid, blocks, bound):
    states = np.arange(1, 9, dtype=float)
    transition = -2*(states[:, None] != states[None, :])-np.abs(states[:, None]-states[None, :])
    transition -= logsumexp(transition, axis=1)[:, None]
    offsets = np.arange(-int(round(bound*20)), int(round(bound*20))+1)/20.0
    evidence = []
    for baseline in (2, 4):
        initial = -np.abs(states-baseline)
        initial -= logsumexp(initial)
        mu = np.log2(states/baseline)[None, :] + offsets[:, None]
        total = np.zeros(len(offsets))
        alpha = None
        last = -2
        last_chr = -1
        for j in np.flatnonzero(valid):
            variance = e[j]**2 + 0.10**2
            emission = -0.5*((p[j]-mu)**2/variance + np.log(2*np.pi*variance))
            if j != last+1 or blocks[j][2] != last_chr:
                alpha = initial[None, :] + emission
            else:
                alpha = logsumexp(alpha[:, :, None] + transition[None, :, :], axis=1) + emission
            scale = logsumexp(alpha, axis=1)
            total += scale
            alpha -= scale[:, None]
            last, last_chr = j, blocks[j][2]
        evidence.append(logsumexp(total)-np.log(len(offsets)))
    return float(expit(evidence[1]-evidence[0]))


def history(f, C, labels, calibration, blocks):
    ids = np.unique(labels[labels >= 0]).astype(np.int64)
    scores = np.full(len(ids), np.nan, dtype=np.float64)
    if calibration['reference_mask'].sum() < 3:
        return ids, scores
    for k in ids:
        members = np.flatnonzero(labels == k)
        p = np.zeros(f.shape[1])
        e = np.zeros(f.shape[1])
        good = np.zeros(f.shape[1], dtype=bool)
        for b in range(f.shape[1]):
            values = f[members[C[members, b]], b].astype(float)
            if len(values) >= 3:
                good[b] = True
                p[b] = np.median(values)
                e[b] = max(0.15, calibration['sigma'][b], 1.4826*np.median(np.abs(values-p[b])))
        bp, be = np.zeros(len(blocks)), np.zeros(len(blocks))
        valid = np.zeros(len(blocks), dtype=bool)
        for j, (a, b, _) in enumerate(blocks):
            mask = good[a:b]
            if mask.sum() >= 4:
                valid[j] = True
                bp[j] = np.mean(p[a:b][mask])
                be[j] = np.max(e[a:b][mask])
        chroms = {blocks[j][2] for j in np.flatnonzero(valid)}
        if good.sum() < 20 or valid.sum() < 4 or len(chroms) < 2:
            continue
        if not np.any(np.abs(bp[valid]) >= 0.25):
            scores[k] = 0.5
            continue
        score = history_posterior(bp, be, valid, blocks, 1.0)
        sensitivity = history_posterior(bp, be, valid, blocks, 1.5)
        if abs(score-sensitivity) <= 0.20:
            scores[k] = score
    return ids, scores


def save(path, arrays):
    # Same NPZ format as savez_compressed, without an in-memory archive copy.
    with zipfile.ZipFile(path, mode='w', compression=zipfile.ZIP_DEFLATED, allowZip64=True) as archive:
        for key, value in arrays.items():
            with archive.open(key+'.npy', 'w', force_zip64=True) as stream:
                np.lib.format.write_array(stream, value, allow_pickle=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    d, order, bins, runs, blocks = load(args.input)
    X, M = d['counts'], d['count_mask']
    q = depth(X, M, order)
    x, C, calibration = fit_calibration(X, M, q, d['reference_mask'], order, bins, runs, blocks)
    # The count arrays are no longer needed after the sole shared calibration.
    del d['counts'], d['count_mask'], X, M
    v = tv_runs(x, C, runs)
    f = borrow(v, C, d, q)
    del x, v
    labels = infer_clones(f, C, calibration, runs, blocks)
    ids, scores = history(f, C, labels, calibration, blocks)
    S, B = C.shape
    require(f.shape == (S, B) and f.dtype == np.float32 and C.dtype == np.bool_, 'invalid CNA output')
    for s in range(S):
        require(np.isfinite(f[s]).all() and np.all(f[s, ~C[s]] == 0), 'invalid CNA values')
    require(np.array_equal(np.unique(labels[labels >= 0]), ids), 'clone alignment failure')
    require(not np.isinf(scores).any() and np.all((scores[np.isfinite(scores)] >= 0) & (scores[np.isfinite(scores)] <= 1)), 'invalid probabilities')
    require(np.all(labels[calibration['reference_mask']] == -1), 'reference assigned to clone')
    if d['reference_mask'].any():
        require(np.all(~calibration['reference_mask'] | d['reference_mask']), 'reference subset failure')
    save(args.output, dict(relative_cna=f, callable_mask=C, clone_labels=labels,
                           wgd_clone_ids=ids, wgd_score=scores,
                           normal_reference_mask=calibration['reference_mask']))


if __name__ == '__main__':
    main()
