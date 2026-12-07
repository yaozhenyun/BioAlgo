#!/usr/bin/env python3
"""Continuous RNA CNA followed by conditional clone-history inference."""
import os
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '2'
import argparse
import json
from dataclasses import dataclass
import numpy as np
from scipy.spatial import cKDTree
from scipy.special import logsumexp, expit


def diagnostic(mid, eligible, selected, changed, total=0.0):
    print('[bioalgo-diagnostic] ' + json.dumps(dict(
        stage='intervention', mechanism_id=mid, eligible=int(eligible),
        selected=int(selected), changed=int(changed),
        mean_absolute_change=float(total / eligible if eligible else 0.0))), flush=True)


def require(ok, message):
    if not ok:
        raise ValueError(message)


@dataclass
class Calibration:
    used: np.ndarray
    q: np.ndarray
    sigma: np.ndarray


def load_input(path):
    names = ('counts', 'count_mask', 'chromosomes', 'starts', 'ends', 'gene_ids',
             'spot_ids', 'section_ids', 'reference_mask', 'gene_to_bin', 'bin_ids',
             'bin_chromosomes', 'bin_starts', 'bin_ends', 'bin_gene_counts',
             'coordinates', 'image_available', 'image_rgb', 'image_mask', 'image_coordinates')
    with np.load(path, allow_pickle=False) as archive:
        d = {name: archive[name] for name in names}
        if 'spatial_valid_mask' in archive:
            d['spatial_valid_mask'] = archive['spatial_valid_mask']
    x, m = d['counts'], d['count_mask']
    require(x.ndim == 2 and x.dtype.kind in 'iu', 'counts must be a 2D integer matrix')
    s, g = x.shape
    require(m.shape == x.shape and m.dtype.kind == 'b', 'invalid count_mask')
    b = len(d['bin_ids'])
    for name in ('chromosomes', 'starts', 'ends', 'gene_ids', 'gene_to_bin'):
        require(d[name].shape == (g,), 'invalid gene axis: ' + name)
    for name in ('spot_ids', 'section_ids', 'reference_mask', 'image_mask'):
        require(d[name].shape == (s,), 'invalid spot axis: ' + name)
    for name in ('bin_ids', 'bin_chromosomes', 'bin_starts', 'bin_ends', 'bin_gene_counts'):
        require(d[name].shape == (b,), 'invalid bin axis: ' + name)
    for name in ('coordinates', 'image_coordinates'):
        require(d[name].shape == (s, 2), 'invalid coordinate axis')
    for name in ('reference_mask', 'image_mask'):
        require(d[name].dtype.kind == 'b', 'invalid boolean mask')
    if 'spatial_valid_mask' in d:
        require(d['spatial_valid_mask'].shape == (s,) and d['spatial_valid_mask'].dtype.kind == 'b', 'invalid spatial mask')
    require(d['image_available'].size == 1, 'invalid image availability')
    im = d['image_rgb']
    require(im.ndim == 3 and im.shape[2] == 3 and im.dtype == np.uint8, 'invalid RGB image')
    mapping = d['gene_to_bin']
    require(mapping.dtype.kind in 'iu', 'gene_to_bin must be integer')
    require(g == 0 or (b > 0 and np.min(mapping) >= 0 and np.max(mapping) < b), 'invalid bin mapping')
    require(len(np.unique(d['gene_ids'])) == g, 'gene IDs must be unique')
    require(len(np.unique(d['bin_ids'])) == b, 'bin IDs must be unique')
    require(np.array_equal(np.bincount(mapping.astype(np.int64), minlength=b), d['bin_gene_counts']), 'bin gene counts mismatch')
    require(np.all(d['bin_gene_counts'] > 0), 'empty host bin')
    require(np.array_equal(d['chromosomes'], d['bin_chromosomes'][mapping]), 'chromosome mapping mismatch')
    # Gene-ID ordering, independent of physical column ordering and coordinate ties.
    order = np.lexsort((d['gene_ids'].astype(str), mapping))
    groups = np.split(order, np.cumsum(d['bin_gene_counts'].astype(np.int64))[:-1]) if b else []
    chrom_groups = [np.flatnonzero(d['bin_chromosomes'] == c) for c in np.unique(d['bin_chromosomes'])]
    return d, order, groups, chrom_groups


def normalization(x, m, order):
    s = x.shape[0]
    depth = np.zeros(s, np.float64)
    assayed = np.zeros(s, np.int64)
    for gene in order:
        col = x[:, gene]
        require(np.all(col >= 0), 'negative count')
        depth += np.where(m[:, gene], col, 0).astype(np.float64)
        assayed += m[:, gene]
    positive = (depth > 0) & (assayed > 0)
    scale = np.ones(s, np.float64)
    scale[positive] = depth[positive] / assayed[positive]
    require(np.all(np.isfinite(scale)), 'nonfinite normalization')
    return scale, positive


def gene_profile(x, m, scale, positive, used, order):
    q = np.ones(x.shape[1], np.float64)
    for gene in order:
        good = positive & m[:, gene]
        selected = good & used
        if not np.any(selected):
            selected = good
        if np.any(selected):
            q[gene] = max(0.01, float(np.median(x[selected, gene].astype(np.float64) / scale[selected])))
    return q


def residuals(x, m, scale, positive, q, groups):
    s, b = x.shape[0], len(groups)
    r = np.full((s, b), np.nan, np.float32)
    c = np.zeros((s, b), bool)
    # One bin's float64 sufficient statistics; never a normalized gene matrix.
    for bi, genes in enumerate(groups):
        y = np.zeros(s, np.float64)
        e = np.zeros(s, np.float64)
        seen = np.zeros(s, bool)
        for gene in genes:
            obs = m[:, gene]
            y += np.where(obs, x[:, gene], 0).astype(np.float64) / scale
            e += obs * q[gene]
            seen |= obs
        good = positive & seen
        c[:, bi] = good
        r[good, bi] = np.log2((y[good] + 0.5) / (e[good] + 0.5))
    for i in range(s):
        if np.any(c[i]):
            values = r[i, c[i]].astype(np.float64)
            r[i, c[i]] = values - np.median(values)
    return r, c


def calibrate(x, m, scale, positive, supplied, order, groups):
    q = gene_profile(x, m, scale, positive, supplied & positive, order)
    r, c = residuals(x, m, scale, positive, q, groups)
    t = np.full(x.shape[0], np.inf)
    n = np.sum(c, axis=1)
    for i in np.flatnonzero(n):
        t[i] = np.median(np.abs(r[i, c[i]].astype(np.float64)))
    used = np.zeros(x.shape[0], bool)
    if np.any(supplied):
        # Supplied-but-zero-depth references do not authorize inferred replacements.
        valid = supplied & positive & np.isfinite(t)
        if np.any(valid):
            center = np.median(t[valid])
            threshold = center + 3 * max(0.05, 1.4826 * np.median(np.abs(t[valid] - center)))
            used = valid & (t <= threshold)
    else:
        provisional = positive & (n >= min(len(groups), 20)) & (t <= 0.15)
        if np.sum(provisional) >= 3 and np.sum(provisional) >= 0.05 * np.sum(positive):
            used = provisional
    diagnostic(0, len(used), int(np.sum(supplied | used)), int(np.sum(used != supplied)), float(np.sum(used != supplied)))
    del r, c
    q = gene_profile(x, m, scale, positive, used, order)
    r, c = residuals(x, m, scale, positive, q, groups)
    sigma = np.full(len(groups), 0.3, np.float64)
    for bi in range(len(groups)):
        good = used & c[:, bi]
        if np.sum(good) >= 3:
            v = r[good, bi].astype(np.float64)
            sigma[bi] = max(0.1, 1.4826 * np.median(np.abs(v - np.median(v))))
    return Calibration(used, q, sigma), r, c


def genomic_smooth(r, c, chromosomes):
    u = np.full_like(r, np.nan)
    changed = selected = 0
    total = 0.0
    for bins in chromosomes:
        for pos, bi in enumerate(bins):
            neighbors = bins[max(0, pos - 1):pos + 2]
            vals = r[:, neighbors].astype(np.float64)
            valid = c[:, neighbors]
            sums = np.sum(np.where(valid, vals, 0), axis=1, dtype=np.float64)
            denom = np.sum(valid, axis=1)
            good = c[:, bi]
            u[good, bi] = sums[good] / denom[good]
            delta = np.abs(u[good, bi].astype(np.float64) - r[good, bi])
            changed += np.count_nonzero(delta)
            total += np.sum(delta, dtype=np.float64)
            selected += np.sum(good)
    diagnostic(1, np.sum(c), selected, changed, total)
    return u


def image_features(d):
    s = len(d['spot_ids'])
    f = np.zeros((s, 6), np.float64)
    good = np.zeros(s, bool)
    image = d['image_rgb']
    if not bool(d['image_available'].item()) or not image.size:
        return f, good
    h, w = image.shape[:2]
    xy = d['image_coordinates']
    eligible = d['image_mask'] & np.all(np.isfinite(xy), axis=1)
    eligible &= (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
    for i in np.flatnonzero(eligible):
        x, y = np.floor(xy[i]).astype(np.int64)
        patch = image[max(0, y - 8):min(h, y + 9), max(0, x - 8):min(w, x + 9)].reshape(-1, 3).astype(np.float64)
        if len(patch):
            f[i, :3] = np.mean(patch, axis=0) / 255.0
            f[i, 3:] = np.std(patch, axis=0, ddof=0) / 255.0
            good[i] = True
    return f, good


def spatial_pool(u, c, d, positive):
    v = u.copy()
    xy = d['coordinates'].astype(np.float64)
    valid = positive & np.all(np.isfinite(xy), axis=1)
    if 'spatial_valid_mask' in d:
        valid &= d['spatial_valid_mask']
    f, im_good = image_features(d)
    b = u.shape[1]
    selected = changed = im_selected = im_changed = 0
    total = im_total = 0.0
    for section in np.unique(d['section_ids']):
        ids = np.flatnonzero(valid & (d['section_ids'] == section))
        if len(ids) < 2:
            continue
        points = xy[ids]
        tree = cKDTree(points)
        take = min(7, len(ids))
        for local, i in enumerate(ids):
            distances, _ = tree.query(points[local], k=take, eps=0)
            radius = np.nextafter(float(np.max(distances)), np.inf)
            near = np.asarray(tree.query_ball_point(points[local], radius, eps=0), dtype=np.int64)
            near = near[ids[near] != i]
            dist2 = np.sum((points[near] - points[local]) ** 2, axis=1)
            near = near[np.lexsort((ids[near], dist2))[:6]]
            neighbors, weights, morph = [], [], []
            for j in ids[near]:
                overlap = c[i] & c[j]
                if np.sum(overlap) < min(b, 10) or not np.any(overlap):
                    continue
                diff = u[i, overlap].astype(np.float64) - u[j, overlap]
                mse = np.mean(diff * diff, dtype=np.float64)
                if mse > 0.25:
                    continue
                neighbors.append(j)
                weights.append(np.exp(-mse / 0.125))
                morph.append(np.exp(-np.sum((f[i] - f[j]) ** 2) / 0.1) if im_good[i] and im_good[j] else 1.0)
            if not neighbors:
                continue
            mask = c[neighbors]
            values = np.where(mask, u[neighbors], 0).astype(np.float64)
            weights = np.asarray(weights)[:, None]
            gated = weights * np.asarray(morph)[:, None]
            denom = np.sum(gated * mask, axis=0)
            good = c[i] & (denom > 0)
            pooled = np.sum(gated * values, axis=0)[good] / denom[good]
            v[i, good] = 0.8 * u[i, good].astype(np.float64) + 0.2 * pooled
            delta = np.abs(v[i, good].astype(np.float64) - u[i, good])
            selected += np.sum(good)
            changed += np.count_nonzero(delta)
            total += np.sum(delta)
            # Isolate morphology against the otherwise identical RNA-only mixture.
            plain_denom = np.sum(weights * mask, axis=0)
            plain = (0.8 * u[i, good].astype(np.float64) + 0.2 * np.sum(weights * values, axis=0)[good] / plain_denom[good]).astype(np.float32)
            delta = np.abs(v[i, good].astype(np.float64) - plain)
            image_bins = good & np.any(mask & (np.asarray(morph)[:, None] != 1.0), axis=0)
            im_selected += np.sum(image_bins)
            im_changed += np.count_nonzero(delta)
            im_total += np.sum(delta)
    diagnostic(2, np.sum(c), selected, changed, total)
    diagnostic(3, np.sum(c), im_selected, im_changed, im_total)
    return v


def distances(v, c, rows, centers, minimum):
    out = np.full((len(rows), len(centers)), np.inf)
    block = max(1, min(4096, 1000000 // max(1, v.shape[1])))
    for start in range(0, len(rows), block):
        rr = rows[start:start + block]
        values = v[rr].astype(np.float64)
        mask = c[rr]
        for j, center in enumerate(centers):
            common = mask & np.isfinite(center)
            n = np.sum(common, axis=1)
            diff = np.where(common, values - center, 0.0)
            sums = np.sum(diff * diff, axis=1, dtype=np.float64)
            good = (n >= minimum) & (n > 0)
            out[start:start + len(rr), j][good] = sums[good] / n[good]
    return out


def means(v, c, rows, labels, k):
    centers = np.full((k, v.shape[1]), np.nan, np.float64)
    for j in range(k):
        sums = np.zeros(v.shape[1], np.float64)
        n = np.zeros(v.shape[1], np.int64)
        for i in rows[labels == j]:
            sums += np.where(c[i], v[i], 0).astype(np.float64)
            n += c[i]
        good = n > 0
        centers[j, good] = sums[good] / n[good]
    return centers


def infer_clones(v, c, calibration):
    s, b = v.shape
    labels = np.full(s, -1, np.int64)
    n = np.sum(c, axis=1)
    burden = np.full(s, np.nan)
    for i in np.flatnonzero(n):
        burden[i] = np.count_nonzero(np.abs(v[i, c[i]]) > 0.25) / n[i]
    rows = np.flatnonzero(~calibration.used & (n >= min(b, 20)) & (burden >= 0.1))
    N = len(rows)
    if N < 5:
        return labels
    minimum = min(b, 20)
    best = None
    best_score = np.inf
    first = int(np.argmax(burden[rows]))
    for requested in range(1, min(8, N // 5) + 1):
        chosen = [first]
        centers = v[rows[chosen]].astype(np.float64)
        for unused in range(1, requested):
            dd = np.min(distances(v, c, rows, centers, minimum), axis=1)
            dd[chosen] = -np.inf
            # Disconnected rows (infinite distance) seed new overlap components first.
            idx = int(np.argmax(dd))
            chosen.append(idx)
            centers = v[rows[chosen]].astype(np.float64)
        previous = None
        valid_fit = True
        for iteration in range(30):
            dd = distances(v, c, rows, centers, minimum)
            assigned = np.argmin(dd, axis=1)
            if not np.all(np.isfinite(dd[np.arange(N), assigned])):
                valid_fit = False
                break
            active = np.unique(assigned)
            assigned = np.searchsorted(active, assigned)
            centers = means(v, c, rows, assigned, len(active))
            if previous is not None and np.array_equal(previous, assigned):
                break
            previous = assigned.copy()
        if not valid_fit:
            continue
        dd = distances(v, c, rows, centers, minimum)
        own = dd[np.arange(N), assigned]
        if not np.all(np.isfinite(own)):
            continue
        k = len(centers)
        score = N * np.log(max(float(np.sum(own)) / N, 0.0001)) + k * minimum * np.log(max(N, 2))
        if score < best_score or (score == best_score and best is not None and k < best[0]):
            best_score = score
            best = (k, assigned.copy(), centers.copy())
    if best is None:
        return labels
    k, assigned, centers = best
    dd = distances(v, c, rows, centers, minimum)
    nearest = np.argmin(dd, axis=1)
    own = dd[np.arange(N), nearest]
    keep = np.isfinite(own) & (own <= 0.09)
    if k > 1:
        second = np.partition(dd, 1, axis=1)[:, 1]
        keep &= (~np.isfinite(second)) | ((own <= 0.8 * second) & ~((own == 0) & (second == 0)))
    retained = nearest.copy()
    retained[~keep] = -1
    # One final mean update, explicitly without reassignment.
    centers = means(v, c, rows, retained, k)
    groups = [rows[retained == j] for j in range(k)]
    groups = sorted((rr for rr in groups if len(rr) >= 5), key=lambda rr: int(rr[0]))
    for j, rr in enumerate(groups):
        labels[rr] = j
    return labels


def history_probability(profile, tau, chromosomes, broad=False):
    states = np.arange(1, 9, dtype=np.float64)
    purity = np.repeat(np.array([0.5, 0.75, 1.0]), 21)
    offset = np.tile(np.arange(-10, 11, dtype=np.float64) / 10.0, 3)
    expectation = np.log2((2 * (1 - purity[:, None]) + purity[:, None] * states) / 2) - offset[:, None]
    evidence = []
    persistence = 0.95 if broad else 0.98
    for baseline in (2, 4):
        logpi = -np.abs(states - baseline) / (2.0 if broad else 1.0)
        logpi -= logsumexp(logpi)
        # Exactly T(c,c') = persistence I + (1-persistence) pi(c').
        # Rank-one reset permits an algebraically exact O(8) log forward update.
        likelihood = np.zeros(63, np.float64)
        for bins in chromosomes:
            alpha = np.broadcast_to(logpi, (63, 8)).copy()
            for pos, bi in enumerate(bins):
                if pos:
                    alpha = np.logaddexp(np.log(persistence) + alpha,
                        np.log1p(-persistence) + logsumexp(alpha, axis=1)[:, None] + logpi)
                if np.isfinite(profile[bi]):
                    z = (profile[bi] - expectation) / tau[bi]
                    alpha += -0.5 * z * z - np.log(tau[bi]) - 0.5 * np.log(2 * np.pi)
                norm = logsumexp(alpha, axis=1)
                likelihood += norm
                alpha -= norm[:, None]
        evidence.append(float(logsumexp(likelihood) - np.log(63.0)))
    return float(expit(evidence[1] - evidence[0]))


def infer_history(v, c, labels, calibration, chromosomes):
    ids = np.unique(labels[labels >= 0])
    scores = np.full(len(ids), np.nan, np.float64)
    eligible = selected = changed = 0
    total = 0.0
    if np.sum(calibration.used) >= 3:
        for k in ids:
            rows = np.flatnonzero(labels == k)
            profile = np.full(v.shape[1], np.nan)
            tau = np.full(v.shape[1], np.nan)
            for bi in range(v.shape[1]):
                rr = rows[c[rows, bi]]
                if len(rr) >= 3:
                    vals = v[rr, bi].astype(np.float64)
                    profile[bi] = np.median(vals)
                    tau[bi] = max(0.15, calibration.sigma[bi], 1.4826 * np.median(np.abs(vals - profile[bi])))
            if np.sum(np.isfinite(profile)) < 20:
                continue
            eligible += 1
            primary = history_probability(profile, tau, chromosomes)
            sensitivity = history_probability(profile, tau, chromosomes, broad=True)
            suppress = (primary < 0.5 < sensitivity) or (sensitivity < 0.5 < primary) or abs(primary - sensitivity) > 0.2
            score = 0.5 if suppress else (primary + sensitivity) / 2
            selected += int(suppress)
            changed += int(score != primary)
            total += abs(score - primary)
            scores[k] = score
    # Selection here includes averaging as well as suppression, so changed <= selected.
    diagnostic(4, eligible, eligible, changed, total)
    return ids.astype(np.int64), scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    d, order, groups, chromosomes = load_input(args.input)
    x, m = d['counts'], d['count_mask']
    scale, positive = normalization(x, m, order)
    calibration, r, c = calibrate(x, m, scale, positive, d['reference_mask'], order, groups)
    u = genomic_smooth(r, c, chromosomes)
    del r
    # Counts are no longer needed: release before spatial and clone inference.
    del x, m
    del d['counts'], d['count_mask']
    v = spatial_pool(u, c, d, positive)
    del u
    del d['image_rgb']
    labels = infer_clones(v, c, calibration)
    ids, scores = infer_history(v, c, labels, calibration, chromosomes)
    for i in range(len(v)):
        v[i, ~c[i]] = 0.0
    require(np.all(np.isfinite(v)), 'nonfinite CNA')
    with open(args.output, 'wb') as handle:
        np.savez_compressed(handle, relative_cna=v, callable_mask=c,
            clone_labels=labels, wgd_clone_ids=ids, wgd_score=scores,
            normal_reference_mask=calibration.used)


if __name__ == '__main__':
    main()
