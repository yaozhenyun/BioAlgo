#!/usr/bin/env python3
import argparse
import json
import sys

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import logsumexp


def report(mechanism, eligible, selected, changed, values, threshold):
    a = np.asarray(values, dtype=np.float64)
    if a.size:
        lo, mid, hi, mean = float(np.min(a)), float(np.median(a)), float(np.max(a)), float(np.mean(a))
    else:
        lo = mid = hi = mean = 0.0
    payload = {'stage': 'intervention', 'mechanism_id': mechanism,
               'eligible': int(eligible), 'selected': int(selected), 'changed': int(changed),
               'statistic_min': lo, 'statistic_median': mid, 'statistic_max': hi,
               'threshold': float(threshold), 'mean_absolute_change': mean}
    print('[bioalgo-diagnostic] ' + json.dumps(payload, allow_nan=False, separators=(',', ':')), file=sys.stderr)


def chromosomes_and_blocks(data, B):
    chrom = data['bin_chromosomes']
    order = np.lexsort((data['bin_ids'], data['bin_ends'], data['bin_starts'], chrom))
    chrom_groups = []
    if B:
        cuts = np.flatnonzero(chrom[order][1:] != chrom[order][:-1]) + 1
        chrom_groups = [x for x in np.split(order, cuts) if len(x)]
    h = max(1, (B + 127) // 128)
    blocks = [group[i:i+h] for group in chrom_groups for i in range(0, len(group), h)]
    block_chrom = [j for j, group in enumerate(chrom_groups) for _ in range(0, len(group), h)]
    return chrom_groups, blocks, np.asarray(block_chrom, dtype=np.int64)


def gene_groups(data, B):
    mapping = data['gene_to_bin'].astype(np.int64, copy=False)
    order = np.lexsort((data['gene_ids'], data['ends'], data['starts'], mapping))
    sizes = np.bincount(mapping, minlength=B)
    cuts = np.cumsum(sizes)
    return np.split(order, cuts[:-1]) if B else []


def aggregate(counts, mask, groups):
    S = counts.shape[0]
    B = len(groups)
    Y = np.zeros((S, B), dtype=np.float64)
    n = np.zeros((S, B), dtype=np.uint8)
    for b, genes in enumerate(groups):
        for lo in range(0, S, 1024):
            hi = min(S, lo + 1024)
            observed = mask[lo:hi, genes]
            values = counts[lo:hi, genes]
            Y[lo:hi, b] = np.sum(np.where(observed, values, 0), axis=1, dtype=np.float64)
            n[lo:hi, b] = np.sum(observed, axis=1, dtype=np.uint8)
    depth = np.sum(Y, axis=1, dtype=np.float64)
    assayed = np.sum(n, axis=1, dtype=np.int64)
    d = np.zeros(S, dtype=np.float64)
    np.divide(depth, assayed, out=d, where=(depth > 0) & (assayed > 0))
    return Y, n, depth, d


def fit_gene_profile(counts, mask, groups, d, rows, fallback=None):
    G = counts.shape[1]
    sums = np.zeros(G, dtype=np.float64)
    number = np.zeros(G, dtype=np.int64)
    S = counts.shape[0]
    for genes in groups:
        for lo in range(0, S, 1024):
            hi = min(S, lo + 1024)
            okrow = rows[lo:hi] & (d[lo:hi] > 0)
            if not np.any(okrow):
                continue
            obs = mask[lo:hi, genes] & okrow[:, None]
            vals = counts[lo:hi, genes].astype(np.float64)
            vals /= np.where(okrow, d[lo:hi], 1.0)[:, None]
            np.minimum(vals, 100.0, out=vals)
            sums[genes] += np.sum(np.where(obs, vals, 0.0), axis=0, dtype=np.float64)
            number[genes] += np.sum(obs, axis=0, dtype=np.int64)
    a = (1.0 + sums) / (1.0 + number)
    if fallback is not None:
        a[number == 0] = fallback[number == 0]
    return a, number


def centered_bins(mask, groups, Y, C, d, a):
    S, B = C.shape
    v = np.zeros((S, B), dtype=np.float32)
    # A bin exposure is materialized only for a bounded row tile.
    for lo in range(0, S, 512):
        hi = min(S, lo + 512)
        for b, genes in enumerate(groups):
            exposure = np.sum(mask[lo:hi, genes] * a[genes][None, :], axis=1, dtype=np.float64)
            good = C[lo:hi, b]
            values = np.log2((Y[lo:hi, b] + 0.5) / (d[lo:hi] * exposure + 0.5))
            v[lo:hi, b] = np.where(good, values, 0.0)
        for i in range(lo, hi):
            if np.any(C[i]):
                center = np.median(v[i, C[i]].astype(np.float64))
                v[i, C[i]] -= center
    return v


def rolling_provisional(v, C, chrom_groups):
    q = np.zeros_like(v)
    for group in chrom_groups:
        for j, b in enumerate(group):
            neighbors = group[max(0, j-2):min(len(group), j+3)]
            for lo in range(0, v.shape[0], 2048):
                hi = min(v.shape[0], lo + 2048)
                cm = C[lo:hi, neighbors]
                num = np.sum(np.where(cm, v[lo:hi, neighbors], 0.0), axis=1, dtype=np.float64)
                den = np.sum(cm, axis=1)
                val = np.divide(num, den, out=np.zeros(hi-lo, dtype=np.float64), where=den > 0)
                q[lo:hi, b] = np.where(C[lo:hi, b], val, 0.0)
    return q


def has_run(row, callable_row, chrom_groups, cutoff):
    for group in chrom_groups:
        x = row[group]
        good = callable_row[group]
        if len(group) >= 3:
            pos = good & (x > cutoff)
            neg = good & (x < -cutoff)
            if np.any(pos[:-2] & pos[1:-1] & pos[2:]) or np.any(neg[:-2] & neg[1:-1] & neg[2:]):
                return True
    return False


def choose_reference(q, C, depth, supplied, chrom_groups):
    S, B = C.shape
    eligible = (depth > 0) & np.any(C, axis=1)
    N = np.zeros(S, dtype=bool)
    statistics = np.zeros(S, dtype=np.float64)
    for s in np.flatnonzero(eligible):
        statistics[s] = np.median(np.abs(q[s, C[s]].astype(np.float64)))
    if np.any(supplied):
        candidates = np.flatnonzero(supplied & eligible)
        reference = np.zeros(B, dtype=np.float64)
        available = np.zeros(B, dtype=bool)
        for b in range(B):
            idx = candidates[C[candidates, b]]
            if idx.size:
                reference[b] = np.median(q[idx, b].astype(np.float64))
                available[b] = True
        scores = []
        valid = []
        for s in candidates:
            common = C[s] & available
            if np.any(common):
                scores.append(float(np.quantile(np.abs(q[s, common].astype(np.float64) - reference[common]), 0.9, method='linear')))
                valid.append(s)
        if scores:
            t = np.asarray(scores)
            med = np.median(t)
            cutoff = max(0.20, med + 3.0 * 1.4826 * np.median(np.abs(t-med)))
            N[np.asarray(valid, dtype=np.int64)[t <= cutoff]] = True
    else:
        proposed = []
        altered = []
        need = max(3, (4*B + 4)//5)
        for s in np.flatnonzero(eligible):
            ncall = int(np.sum(C[s]))
            vals = np.abs(q[s, C[s]])
            if ncall >= need and statistics[s] <= 0.08 and np.mean(vals > 0.20) <= 0.05:
                proposed.append(s)
            if np.mean(vals > 0.30) >= 0.10 and has_run(q[s], C[s], chrom_groups, 0.30):
                altered.append(s)
        if len(proposed) >= 3:
            proposed_set = set(proposed)
            if sum(s not in proposed_set for s in altered) >= 3:
                N[proposed] = True
    report(0, int(np.sum(eligible)), int(np.sum(N)), int(np.sum(N)), statistics[eligible], 0.08)
    return N


def shared_calibration(counts, mask, groups, Y, C, d, depth, supplied, chrom_groups):
    all_rows = depth > 0
    virtual, _ = fit_gene_profile(counts, mask, groups, d, all_rows)
    provisional = centered_bins(mask, groups, Y, C, d, virtual)
    q = rolling_provisional(provisional, C, chrom_groups)
    del provisional
    N = choose_reference(q, C, depth, supplied, chrom_groups)
    del q
    a, gene_support = fit_gene_profile(counts, mask, groups, d, N, virtual)
    # Expected observed counts use the final shared profile, not the provisional one.
    S, B = C.shape
    E = np.zeros((S, B), dtype=np.float32)
    for lo in range(0, S, 512):
        hi = min(S, lo + 512)
        for b, genes in enumerate(groups):
            exposure = np.sum(mask[lo:hi, genes] * a[genes][None, :],
                              axis=1, dtype=np.float64)
            E[lo:hi, b] = d[lo:hi] * exposure
    v = centered_bins(mask, groups, Y, C, d, a)
    B = C.shape[1]
    r = np.zeros(B, dtype=np.float64)
    sigma = np.full(B, 0.30, dtype=np.float64)
    nref = np.zeros(B, dtype=np.int64)
    refs = np.flatnonzero(N)
    for b in range(B):
        idx = refs[C[refs, b]]
        nref[b] = len(idx)
        if len(idx):
            values = v[idx, b].astype(np.float64)
            r[b] = np.median(values)
            if len(idx) >= 3:
                sigma[b] = max(0.10, 1.4826*np.median(np.abs(values-r[b])))
        v[C[:, b], b] -= r[b]
    return {'N': N, 'a': a, 'r': r, 'sigma': sigma, 'nref': nref,
            'virtual_gene': gene_support == 0, 'virtual_bin': nref == 0,
            'z': v, 'E': E}


def count_hmm_denoise(z, C, E, sigma, nref, chrom_groups):
    """Posterior mean for a reset HMM, with bounded forward checkpoints."""
    S, B = C.shape
    uout = np.zeros_like(z)
    theta = -3.0 + 0.1 * np.arange(61, dtype=np.float64)
    theta[30] = 0.0
    pi = np.exp(-np.abs(theta) / 0.6)
    pi[30] = 0.0
    pi *= 0.5 / np.sum(pi)
    pi[30] = 0.5
    tau2 = np.square(sigma) / np.maximum(nref, 1)
    inv_log2_sq = 1.0 / (np.log(2.0) ** 2)
    eligible = int(np.sum(C, dtype=np.int64))
    processed = changed = dominant = 0
    ratio_sum = diff_sum = boundary_sum = 0.0
    ratio_min, ratio_max = 1.0, 0.0
    ratio_hist = np.zeros(1024, dtype=np.int64)

    for lo in range(0, S, 16):
        hi = min(S, lo + 16)
        rows = hi - lo
        for group in chrom_groups:
            length = len(group)
            if not length:
                continue
            prior_rows = np.broadcast_to(pi, (rows, 61))

            def emission(b):
                good = C[lo:hi, b]
                observed = z[lo:hi, b].astype(np.float64)
                expected = E[lo:hi, b].astype(np.float64)
                if (np.any(~np.isfinite(observed[good])) or
                    np.any(~np.isfinite(expected[good])) or
                    np.any(expected[good] < 0) or not np.isfinite(tau2[b]) or tau2[b] < 0):
                    raise FloatingPointError('nonfinite or invalid callable HMM input')
                observed = np.where(good, observed, 0.0)
                expected = np.where(good, expected, 0.0)
                shot = inv_log2_sq / (expected + 0.5)
                variance = tau2[b] + shot
                if np.any(~np.isfinite(variance[good])) or np.any(variance[good] <= 0):
                    raise FloatingPointError('invalid callable HMM variance')
                loglike = -0.5 * (observed[:, None] - theta[None, :]) ** 2 / variance[:, None]
                loglike -= np.max(loglike, axis=1, keepdims=True)
                return np.exp(loglike), shot / variance

            def forward_step(alpha, previous_good, position):
                b = group[position]
                good = C[lo:hi, b]
                em, _ = emission(b)
                prediction = 0.98 * alpha + 0.02 * prior_rows
                prediction = np.where(previous_good[:, None], prediction, prior_rows)
                weighted = prediction * em
                norm = np.sum(weighted, axis=1, keepdims=True)
                if np.any(~np.isfinite(norm)) or np.any(norm <= 0):
                    raise FloatingPointError('invalid HMM forward normalization')
                alpha = weighted / norm
                return np.where(good[:, None], alpha, prior_rows), good

            # A checkpoint is the normalized forward state immediately before a chunk.
            checkpoints = []
            alpha = prior_rows.copy()
            previous_good = np.zeros(rows, dtype=bool)
            for start in range(0, length, 128):
                checkpoints.append(alpha.copy())
                for position in range(start, min(length, start + 128)):
                    alpha, previous_good = forward_step(alpha, previous_good, position)

            beta = np.ones((rows, 61), dtype=np.float64)
            for chunk in range(len(checkpoints) - 1, -1, -1):
                start = chunk * 128
                end = min(length, start + 128)
                alpha = checkpoints[chunk].copy()
                previous_good = (C[lo:hi, group[start - 1]] if start else
                                 np.zeros(rows, dtype=bool))
                forward = np.empty((end - start, rows, 61), dtype=np.float64)
                for position in range(start, end):
                    alpha, previous_good = forward_step(alpha, previous_good, position)
                    forward[position - start] = alpha
                for position in range(end - 1, start - 1, -1):
                    b = group[position]
                    good = C[lo:hi, b]
                    em, ratio = emission(b)
                    posterior = forward[position - start] * beta
                    norm = np.sum(posterior, axis=1, keepdims=True)
                    if np.any(~np.isfinite(norm)) or np.any(norm <= 0):
                        raise FloatingPointError('invalid HMM posterior normalization')
                    posterior /= norm
                    estimate = np.sum(posterior * theta[None, :], axis=1)
                    uout[lo:hi, b] = np.where(good, estimate, 0.0)
                    if np.any(good):
                        rr = ratio[good]
                        delta = np.abs(uout[lo:hi, b][good].astype(np.float64) -
                                       z[lo:hi, b][good].astype(np.float64))
                        count = int(np.sum(good))
                        processed += count
                        changed += int(np.sum(delta > 0))
                        dominant += int(np.sum(rr > 0.5))
                        ratio_sum += float(np.sum(rr, dtype=np.float64))
                        diff_sum += float(np.sum(delta, dtype=np.float64))
                        boundary_sum += float(np.sum(posterior[good, 0] + posterior[good, -1], dtype=np.float64))
                        ratio_min = min(ratio_min, float(np.min(rr)))
                        ratio_max = max(ratio_max, float(np.max(rr)))
                        bins = np.minimum((rr * 1024).astype(np.int64), 1023)
                        ratio_hist += np.bincount(bins, minlength=1024)
                    # beta for the preceding bin: T times the next emission times beta.
                    term = em * beta
                    back = 0.98 * term + 0.02 * np.sum(term * pi[None, :], axis=1, keepdims=True)
                    back_norm = np.max(back, axis=1, keepdims=True)
                    if np.any(~np.isfinite(back_norm)) or np.any(back_norm <= 0):
                        raise FloatingPointError('invalid HMM backward normalization')
                    back /= back_norm
                    previous_good = (C[lo:hi, group[position - 1]] if position else
                                     np.zeros(rows, dtype=bool))
                    beta = np.where((good & previous_good)[:, None], back, 1.0)

    if processed != eligible:
        raise RuntimeError('callable HMM coverage mismatch')
    if processed:
        median_bin = int(np.searchsorted(np.cumsum(ratio_hist), (processed + 1) // 2))
        ratio_median = (median_bin + 0.5) / 1024.0
        mean_diff = diff_sum / processed
        mean_ratio = ratio_sum / processed
    else:
        ratio_min = ratio_max = ratio_median = mean_diff = mean_ratio = 0.0
    diagnostic = {'stage': 'intervention', 'mechanism_id': 1,
                  'eligible': eligible, 'selected': processed, 'changed': changed,
                  'statistic_min': ratio_min, 'statistic_median': ratio_median,
                  'statistic_max': ratio_max, 'threshold': 0.5,
                  'mean_absolute_change': mean_diff}
    print('[bioalgo-diagnostic] ' + json.dumps(diagnostic, allow_nan=False, separators=(',', ':')), file=sys.stderr)
    diagnostic = {'stage': 'branch_applied', 'mechanism_id': 1,
                  'selected': processed, 'entries': eligible,
                  'scale_mean': mean_ratio, 'scale_min': ratio_min}
    print('[bioalgo-diagnostic] ' + json.dumps(diagnostic, allow_nan=False, separators=(',', ':')), file=sys.stderr)
    summary = {'callable': eligible, 'processed': processed, 'shot_dominant': dominant}
    if processed:
        summary['mean_shot_fraction'] = mean_ratio
        summary['mean_boundary_mass'] = boundary_sum / processed
    print('[hmm-summary] ' + json.dumps(summary, allow_nan=False, separators=(',', ':')), file=sys.stderr)
    return uout


def morphology(data, section, S):
    features = np.zeros((S, 6), dtype=np.float64)
    valid = np.zeros(S, dtype=bool)
    image = data['image_rgb']
    coords = data['image_coordinates']
    if bool(np.asarray(data['image_available']).item()) and image.shape[0] > 0 and image.shape[1] > 0:
        valid = data['image_mask'].astype(bool, copy=False) & np.all(np.isfinite(coords), axis=1)
        valid &= (coords[:, 0] >= 0) & (coords[:, 0] < image.shape[1])
        valid &= (coords[:, 1] >= 0) & (coords[:, 1] < image.shape[0])
        for s in np.flatnonzero(valid):
            x, y = int(np.floor(coords[s, 0])), int(np.floor(coords[s, 1]))
            patch = image[max(0, y-8):min(image.shape[0], y+9), max(0, x-8):min(image.shape[1], x+9)].astype(np.float64) / 255.0
            features[s, :3] = np.mean(patch, axis=(0, 1))
            features[s, 3:] = np.std(patch, axis=(0, 1), ddof=0)
        for sec in np.unique(section):
            idx = np.flatnonzero(valid & (section == sec))
            if idx.size:
                center = np.median(features[idx], axis=0)
                scale = np.maximum(0.05, 1.4826*np.median(np.abs(features[idx]-center), axis=0))
                features[idx] = (features[idx]-center)/scale
    return features, valid


def spatial_pool(data, u, C, depth, N):
    S, B = C.shape
    section = data['section_ids']
    spot_ids = data['spot_ids']
    coords = data['coordinates']
    spatial = np.all(np.isfinite(coords), axis=1) & (depth > 0)
    if 'spatial_valid_mask' in data:
        spatial &= data['spatial_valid_mask'].astype(bool, copy=False)
    features, image_valid = morphology(data, section, S)
    out = u.copy()
    selected = changed = 0
    diffs = []
    for sec in np.unique(section):
        idx = np.flatnonzero(spatial & (section == sec))
        if not idx.size:
            continue
        neighbor = np.full((len(idx), 6), -1, dtype=np.int64)
        distance = np.zeros((len(idx), 6), dtype=np.float64)
        if len(idx) > 1:
            tree = cKDTree(coords[idx])
            k = min(6, len(idx)-1)
            for j, s in enumerate(idx):
                distances, _ = tree.query(coords[s], k=k+1, eps=0)
                radius = np.nextafter(float(np.max(np.atleast_1d(distances))), np.inf)
                candidates = np.asarray(tree.query_ball_point(coords[s], radius, eps=0), dtype=np.int64)
                candidates = candidates[idx[candidates] != s]
                delta = coords[idx[candidates]] - coords[s]
                dd = np.hypot(delta[:, 0], delta[:, 1])
                order = np.lexsort((spot_ids[idx[candidates]], dd))[:k]
                chosen = candidates[order]
                neighbor[j, :len(chosen)] = idx[chosen]
                distance[j, :len(chosen)] = dd[order]
        positive = distance[(neighbor >= 0) & (distance > 0)]
        ell = float(np.median(positive)) if positive.size else 1.0
        for j, s in enumerate(idx):
            numer = np.zeros(B, dtype=np.float64)
            denom = np.zeros(B, dtype=np.float64)
            used = False
            for t, dist in zip(neighbor[j], distance[j]):
                if t < 0 or N[s] != N[t]:
                    continue
                common = C[s] & C[t]
                needed = max(1, (min(int(np.sum(C[s])), int(np.sum(C[t]))) + 1)//2)
                if int(np.sum(common)) < needed:
                    continue
                delta = u[s, common].astype(np.float64) - u[t, common].astype(np.float64)
                disagreement = float(np.mean(delta*delta))
                weight = np.exp(-0.5*(dist/ell)**2 - disagreement/(2.0*0.20**2))
                if image_valid[s] and image_valid[t]:
                    fd = features[s]-features[t]
                    weight *= np.exp(-0.5*float(np.mean(fd*fd)))
                if weight > 0:
                    used = True
                    numer[common] += weight*u[t, common]
                    denom[common] += weight
            active = C[s] & (denom > 0)
            if np.any(active):
                out[s, active] = 0.8*u[s, active] + 0.2*numer[active]/denom[active]
            selected += int(used)
            diff = np.abs(out[s, C[s]].astype(np.float64)-u[s, C[s]].astype(np.float64))
            changed += int(np.any(diff > 0))
            diffs.append(float(np.mean(diff)) if diff.size else 0.0)
    report(2, int(np.sum(spatial)), selected, changed, diffs, 0.0)
    return out


def block_features(values, C, blocks):
    S = C.shape[0]
    F = np.zeros((S, len(blocks)), dtype=np.float32)
    available = np.zeros((S, len(blocks)), dtype=bool)
    for l, block in enumerate(blocks):
        need = (len(block)+1)//2
        for lo in range(0, S, 512):
            hi = min(S, lo+512)
            cm = C[lo:hi, block]
            good = np.sum(cm, axis=1) >= need
            for i in np.flatnonzero(good):
                F[lo+i, l] = np.median(values[lo+i, block[cm[i]]].astype(np.float64))
            available[lo:hi, l] = good
    return F, available


def profile_distance(x, xm, y, ym):
    both = xm & ym
    need = max(1, (min(int(np.sum(xm)), int(np.sum(ym)))+1)//2)
    if int(np.sum(both)) < need:
        return np.inf
    diff = x[both].astype(np.float64)-y[both].astype(np.float64)
    return float(np.sqrt(np.mean(diff*diff)))


def _mixture_run(p, mask, block_chrom):
    # Three consecutive observed blocks of the same chromosome and sign.
    if len(p) < 3:
        return False
    for sign in (1.0, -1.0):
        good = mask & (sign * p > 0.20)
        same = (block_chrom[2:] == block_chrom[1:-1]) & (block_chrom[1:-1] == block_chrom[:-2])
        if np.any(good[2:] & good[1:-1] & good[:-2] & same):
            return True
    return False


def _mixture_grid(X, mask, predictions, scale, held):
    """Train weights and offsets on common blocks; score untouched blocks."""
    n, L = X.shape
    W = len(predictions)
    tr = np.full((n, W), np.inf, dtype=np.float64)
    te = np.full((n, W), np.inf, dtype=np.float64)
    eta = np.zeros((n, W), dtype=np.float64)
    train = mask & ~held[None, :]
    test = mask & held[None, :]
    valid = (np.sum(train, axis=1) >= 2) & (np.sum(test, axis=1) >= 1)
    valid &= np.sum(mask, axis=1) >= 3
    ii = np.flatnonzero(valid)
    if not len(ii):
        return tr, te, eta
    # Valid rows have at least two observed training blocks, so nanmedian has
    # no all-NaN slices. All temporary arrays are bounded by one row tile.
    residual = X[ii, None, :].astype(np.float64) - predictions[None, :, :]
    offsets = np.nanmedian(np.where(train[ii, None, :], residual, np.nan), axis=2)
    u = np.abs((residual - offsets[:, :, None]) / scale[None, None, :])
    huber = np.where(u <= 1.0, 0.5 * u * u, u - 0.5)
    tr[ii] = np.sum(np.where(train[ii, None, :], huber, 0.0), axis=2) / np.sum(train[ii], axis=1)[:, None]
    te[ii] = np.sum(np.where(test[ii, None, :], huber, 0.0), axis=2) / np.sum(test[ii], axis=1)[:, None]
    eta[ii] = offsets
    return tr, te, eta


def _single_grid(p):
    weights = np.array([0.0, 0.25, 0.5, 0.75, 0.85, 0.9, 1.0])
    ratios = np.exp2(np.clip(p, -3.0, 3.0))
    return weights, np.log2(1.0 + weights[:, None] * (ratios[None, :] - 1.0))


def _fit_single(X, M, p, pm, scale, held):
    common = M & pm[None, :]
    enough = np.sum(common, axis=1) >= np.maximum(3, (np.sum(M, axis=1) + 1) // 2)
    common = common & enough[:, None]
    weights, pred = _single_grid(p)
    tr, te, eta = _mixture_grid(X, common, pred, scale, held)
    ix = np.argmin(tr + 0.03 * (weights[None, :] > 0), axis=1)
    row = np.arange(len(X))
    valid = np.isfinite(tr[row, ix])
    advantage = np.full(len(X), -np.inf)
    advantage[valid] = te[valid, 0] - te[row[valid], ix[valid]]
    return advantage, weights[ix], eta[row, ix], tr[row, ix], te[row, ix]


def _pair_grid(p, q):
    single = [0.0, 0.25, 0.5, 0.75, 0.85, 0.9, 1.0]
    weights = [(w, 0.0) for w in single] + [(0.0, w) for w in single[1:]]
    weights += [(a, b) for a in (0.2, 0.4, 0.6, 0.8)
                for b in (0.2, 0.4, 0.6, 0.8) if a + b <= 1.000001]
    w = np.asarray(weights, dtype=np.float64)
    a = np.exp2(np.clip(p, -3.0, 3.0)) - 1.0
    b = np.exp2(np.clip(q, -3.0, 3.0)) - 1.0
    pred = np.log2(1.0 + w[:, :1] * a[None, :] + w[:, 1:] * b[None, :])
    return w, pred


def _score_mixtures(F, fm, rows, profiles, masks, scale, held):
    """Bounded row tiles and top-three single-template shortlist for pairs."""
    S = F.shape[0]
    K = len(profiles)
    winner = np.full(S, -1, dtype=np.int64)
    weights = np.zeros(S, dtype=np.float64)
    offsets = np.zeros(S, dtype=np.float64)
    mixed = np.zeros(S, dtype=bool)
    gains = np.zeros(S, dtype=np.float64)
    scored = np.zeros(S, dtype=bool)
    normal = np.zeros(S, dtype=bool)
    for lo in range(0, len(rows), 128):
        ids = rows[lo:lo+128]
        X, M = F[ids], fm[ids]
        n = len(ids)
        normal_tr, _, _ = _mixture_grid(X, M, np.zeros((1, F.shape[1])), scale, held)
        scored[ids] = np.isfinite(normal_tr[:, 0])
        normal[ids] = scored[ids]
        if not K:
            continue
        adv = np.full((n, K), -np.inf)
        ww = np.zeros((n, K))
        ee = np.zeros((n, K))
        train = np.full((n, K), np.inf)
        for k in range(K):
            adv[:, k], ww[:, k], ee[:, k], train[:, k], _ = _fit_single(X, M, profiles[k], masks[k], scale, held)
        order = np.argsort(-adv, axis=1, kind='stable')
        rr = np.arange(n)
        first = order[:, 0]
        best = adv[rr, first]
        second = adv[rr, order[:, 1]] if K > 1 else np.full(n, -np.inf)
        finite_best = np.isfinite(best)
        normal[ids] = scored[ids] & ((~finite_best) | (best <= 0.0))
        single_ok = finite_best & (best > 0.10) & (ww[rr, first] >= 0.85)
        single_ok &= (~np.isfinite(second)) | (best - second > 0.05)
        winner[ids[single_ok]] = first[single_ok]
        weights[ids[single_ok]] = ww[rr[single_ok], first[single_ok]]
        offsets[ids[single_ok]] = ee[rr[single_ok], first[single_ok]]
        # Pair fits are assessed against their best single fit on exactly the
        # same common blocks, with training-only weights and offset.
        for a in range(K):
            for b in range(a+1, K):
                shortlist = order[:, :min(3, K)]
                use = np.any(shortlist == a, axis=1) & np.any(shortlist == b, axis=1)
                jj = np.flatnonzero(use)
                if not len(jj):
                    continue
                common = M[jj] & masks[a][None, :] & masks[b][None, :]
                enough = np.sum(common, axis=1) >= np.maximum(3, (np.sum(M[jj], axis=1) + 1)//2)
                common &= enough[:, None]
                wp, pred = _pair_grid(profiles[a], profiles[b])
                tr, te, _ = _mixture_grid(X[jj], common, pred, scale, held)
                ispair = (wp[:, 0] > 0) & (wp[:, 1] > 0)
                si = np.argmin(np.where(~ispair[None, :], tr, np.inf), axis=1)
                mi = np.argmin(np.where(ispair[None, :], tr, np.inf), axis=1)
                r = np.arange(len(jj))
                ts, tm = tr[r, si], tr[r, mi]
                hs, hm = te[r, si], te[r, mi]
                valid = np.isfinite(ts) & np.isfinite(tm) & np.isfinite(hs) & np.isfinite(hm)
                improvement = np.zeros(len(jj), dtype=np.float64)
                positive = valid & (hs > 1e-12)
                improvement[positive] = np.maximum(0.0, (hs[positive] - hm[positive]) / hs[positive])
                gains[ids[jj]] = np.maximum(gains[ids[jj]], improvement)
                # A competitive two-tumor explanation must also improve the
                # training objective after its complexity charge.
                competitive = valid & (tm + 0.06 < ts) & (hm <= hs + 0.02)
                mixed[ids[jj[competitive]]] = True
        winner[ids[mixed[ids]]] = -1
        normal[ids[mixed[ids]]] = False
    return winner, weights, offsets, mixed, gains, scored, normal


def clone_groups(R, C, N, blocks, chrom_groups, spot_ids, block_chrom):
    S, B = C.shape
    F, fm = block_features(R, C, blocks)
    L = len(blocks)
    rows = np.flatnonzero((~N) & (np.sum(C, axis=1) >= max(3, (B+1)//2)))
    labels = np.full(S, -1, dtype=np.int64)
    scale = np.full(L, 0.20, dtype=np.float64)
    refs = np.flatnonzero(N)
    for l in range(L):
        v = F[refs[fm[refs, l]], l].astype(np.float64)
        if len(v) >= 3:
            med = np.median(v)
            scale[l] = max(0.10, 1.4826 * np.median(np.abs(v - med)))
    # Alternate genomic blocks within each chromosome, keeping a fixed fold.
    held = np.zeros(L, dtype=bool)
    for chrom in np.unique(block_chrom):
        idx = np.flatnonzero(block_chrom == chrom)
        held[idx[1::2]] = True
    if L >= 3 and (not np.any(held) or np.sum(~held) < 2):
        held[:] = False
        held[1::2] = True
    profiles, masks = [], []
    best_adv = np.zeros(S, dtype=np.float64)
    strength = np.zeros(S, dtype=np.float64)
    for lo in range(0, len(rows), 128):
        ids = rows[lo:lo+128]
        num = np.sum(np.where(fm[ids], F[ids] * F[ids], 0.0), axis=1)
        strength[ids] = np.sqrt(num / np.maximum(1, np.sum(fm[ids], axis=1)))
    anchors = sorted(rows.tolist(), key=lambda s: (-strength[s], spot_ids[s]))
    tested = []
    # Distinct CNA-supported anchor candidates; the cap is computational.
    for s in anchors:
        if len(profiles) >= 16 or len(tested) >= 64:
            break
        p = F[s].astype(np.float64).copy()
        pm = fm[s].copy()
        if not _mixture_run(p, pm, block_chrom):
            continue
        if any(profile_distance(p, pm, F[t], fm[t]) < 0.10 for t in tested):
            continue
        tested.append(s)
        additions = np.zeros(S, dtype=bool)
        trial = np.full(S, -np.inf, dtype=np.float64)
        for lo in range(0, len(rows), 128):
            ids = rows[lo:lo+128]
            adv, w, _, _, _ = _fit_single(F[ids], fm[ids], p, pm, scale, held)
            trial[ids] = adv
            additions[ids] = (w >= 0.85) & (adv > best_adv[ids] + 0.10)
        if np.sum(additions) >= 3:
            profiles.append(p)
            masks.append(pm)
            best_adv[rows] = np.maximum(best_adv[rows], trial[rows])
    # Alternate sparse row fits and robust inverse-mixture profile updates.
    for _ in range(3):
        if not profiles:
            break
        win, w, eta, _, _, _, _ = _score_mixtures(F, fm, rows, profiles, masks, scale, held)
        newp, newm = [], []
        for k in range(len(profiles)):
            members = np.flatnonzero(win == k)
            if len(members) < 3:
                continue
            p = np.zeros(L, dtype=np.float64)
            pm = np.zeros(L, dtype=bool)
            for l in range(L):
                ids = members[fm[members, l]]
                if len(ids) >= 3:
                    ratio = (np.exp2(np.clip(F[ids, l].astype(np.float64) - eta[ids], -10.0, 10.0)) - (1.0 - w[ids])) / w[ids]
                    p[l] = np.median(np.log2(np.clip(ratio, 0.125, 8.0)))
                    pm[l] = True
            if not _mixture_run(p, pm, block_chrom):
                continue
            if any(profile_distance(p, pm, q, qm) < 0.10 for q, qm in zip(newp, newm)):
                continue
            newp.append(p)
            newm.append(pm)
        profiles, masks = newp, newm
    # Removing an unsupported template can change competitors, so rescore until
    # every retained template has at least three final pure assignments.
    while profiles:
        win, w, eta, mixed, gains, scored, normal = _score_mixtures(F, fm, rows, profiles, masks, scale, held)
        active = [k for k in range(len(profiles)) if np.sum(win == k) >= 3]
        if len(active) == len(profiles):
            break
        profiles = [profiles[k] for k in active]
        masks = [masks[k] for k in active]
    if not profiles:
        win, w, eta, mixed, gains, scored, normal = _score_mixtures(F, fm, rows, profiles, masks, scale, held)
    active = sorted(range(len(profiles)), key=lambda k: min(spot_ids[np.flatnonzero(win == k)]))
    for j, k in enumerate(active):
        labels[win == k] = j
    assigned = labels >= 0
    support = np.array([np.sum(labels == k) for k in range(len(active))], dtype=np.float64)
    print('[bioalgo-diagnostic] ' + json.dumps({'stage': 'branch_coverage', 'mechanism_id': 3,
          'eligible': int(len(rows)), 'selected': int(np.sum(scored[rows]))}, allow_nan=False, separators=(',', ':')), file=sys.stderr)
    print('[bioalgo-diagnostic] ' + json.dumps({'stage': 'branch_applied', 'mechanism_id': 3,
          'selected': int(np.sum(mixed)), 'entries': int(len(active)),
          'mean_own_weight': float(np.mean(w[assigned])) if np.any(assigned) else 0.0,
          'scale_mean': float(np.sum(assigned)), 'scale_min': float(np.sum(normal))},
          allow_nan=False, separators=(',', ':')), file=sys.stderr)
    qualifying = gains >= 0.10
    report(3, len(rows), int(np.sum(qualifying)), int(np.sum(gains > 0.0)), gains[rows], 0.10)
    return labels, len(active)


def event_prior(rho, H):
    a = np.arange(7, dtype=np.float64)
    c = np.arange(13, dtype=np.float64)
    pa = np.exp(-rho*np.abs(a-2.0))
    pa /= np.sum(pa)
    cond = np.exp(-rho*np.abs(c[None, :]-(1+H)*a[:, None]))
    cond /= np.sum(cond, axis=1, keepdims=True)
    return np.sum(pa[:, None]*cond, axis=0)


def history_likelihood(X, V, retained, block_chrom, rho, H):
    prior = event_prior(rho, H)
    purities = np.repeat(np.array([0.5, 0.75, 1.0]), 25)
    scales = np.tile(-1.0 + 0.125*np.arange(25), 3)
    copy = np.arange(13, dtype=np.float64)
    means = np.log2(np.maximum(0.025, 1.0-purities[:, None]+purities[:, None]*copy[None, :]/2.0))-scales[:, None]
    logprior = np.log(prior)[None, :]
    alpha = np.broadcast_to(logprior, (75, 13)).copy()
    total = np.zeros(75, dtype=np.float64)
    previous_chrom = None
    for l in range(len(block_chrom)):
        if previous_chrom is None or block_chrom[l] != previous_chrom:
            alpha = np.broadcast_to(logprior, (75, 13)).copy()
        else:
            alpha = np.logaddexp(np.log(0.97)+alpha, np.log(0.03)+logprior)
        if retained[l]:
            alpha += -0.5*((X[l]-means)**2/V[l] + np.log(2.0*np.pi*V[l]))
        scale = logsumexp(alpha, axis=1)
        alpha -= scale[:, None]
        total += scale
        previous_chrom = block_chrom[l]
    return float(logsumexp(total)-np.log(len(total)))


def history_scores(z, C, N, labels, K, blocks, block_chrom):
    T, tm = block_features(z, C, blocks)
    refs = np.flatnonzero(N)
    scores = np.full(K, np.nan, dtype=np.float64)
    statistics = []
    for k in range(K):
        members = np.flatnonzero(labels == k)
        X = np.zeros(len(blocks), dtype=np.float64)
        V = np.zeros(len(blocks), dtype=np.float64)
        keep = np.zeros(len(blocks), dtype=bool)
        if len(refs) >= 3:
            for l in range(len(blocks)):
                mv = T[members[tm[members, l]], l].astype(np.float64)
                rv = T[refs[tm[refs, l]], l].astype(np.float64)
                if len(mv) < 3 or len(rv) < 3:
                    continue
                mm = np.median(mv)
                rm = np.median(rv)
                X[l] = mm
                member_mad = 1.4826*np.median(np.abs(mv-mm))
                reference_mad = max(0.10, 1.4826*np.median(np.abs(rv-rm)))
                V[l] = max(0.01, member_mad**2/min(len(mv), 20) + reference_mad**2/min(len(rv), 20))
                keep[l] = True
        need = min(len(blocks), max(3, (len(blocks)+4)//5))
        if len(refs) < 3 or int(np.sum(keep)) < need or not np.any(keep):
            continue
        flatness = float(np.quantile(X[keep], 0.9, method='linear')-np.quantile(X[keep], 0.1, method='linear'))
        if flatness <= 0.10:
            scores[k] = 0.5
        else:
            probabilities = []
            for rho in (0.5, 1.0, 2.0):
                ll0 = history_likelihood(X, V, keep, block_chrom, rho, 0)
                ll1 = history_likelihood(X, V, keep, block_chrom, rho, 1)
                difference = ll1-ll0
                probabilities.append(float(np.exp(-np.logaddexp(0.0, -difference))))
            if min(probabilities) <= 0.35 and max(probabilities) >= 0.65:
                scores[k] = 0.5
            else:
                scores[k] = np.median(probabilities)
        statistics.append(abs(float(scores[k])-0.5))
    selected = int(np.sum(np.isfinite(scores)))
    report(4, K, selected, selected, statistics, 0.0)
    return scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    with np.load(args.input, allow_pickle=False) as data:
        counts = data['counts']
        mask = data['count_mask']
        S = counts.shape[0]
        B = len(data['bin_ids'])
        groups = gene_groups(data, B)
        chrom_groups, blocks, block_chrom = chromosomes_and_blocks(data, B)
        Y, n, depth, d = aggregate(counts, mask, groups)
        C = (n > 0) & (depth[:, None] > 0)
        del n
        calibration = shared_calibration(counts, mask, groups, Y, C, d, depth,
                                         data['reference_mask'].astype(bool, copy=False), chrom_groups)
        del Y, counts, mask
        z = calibration['z']
        E = calibration.pop('E')
        u = count_hmm_denoise(z, C, E, calibration['sigma'], calibration['nref'], chrom_groups)
        del E
        R = spatial_pool(data, u, C, depth, calibration['N'])
        del u
        labels, K = clone_groups(R, C, calibration['N'], blocks, chrom_groups, data['spot_ids'], block_chrom)
        scores = history_scores(z, C, calibration['N'], labels, K, blocks, block_chrom)
        np.savez_compressed(args.output, relative_cna=R.astype(np.float32, copy=False),
                            callable_mask=C, clone_labels=labels,
                            normal_reference_mask=calibration['N'],
                            wgd_clone_ids=np.arange(K, dtype=np.int64), wgd_score=scores)


if __name__ == '__main__':
    main()
