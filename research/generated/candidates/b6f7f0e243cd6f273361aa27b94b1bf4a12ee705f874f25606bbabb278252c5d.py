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


def comparison_blocks(chrom_groups, B):
    h = max(1, (B + 127) // 128)
    blocks, chrom_index = [], []
    for j, chrom in enumerate(chrom_groups):
        for k in range(0, len(chrom), h):
            blocks.append(chrom[k:k+h])
            chrom_index.append(j)
    return blocks, np.asarray(chrom_index, dtype=np.int32)


def candidate_components(q, C, depth, chrom_groups):
    S, B = C.shape
    blocks, bc = comparison_blocks(chrom_groups, B)
    eligible = (depth > 0) & np.any(C, axis=1)
    broad = eligible & (np.sum(C, axis=1) >= max(3, (4*B+4)//5))
    nchrom = np.zeros(S, dtype=np.int32)
    for chrom in chrom_groups:
        if len(chrom) >= 2:
            for lo in range(0, S, 1024):
                hi = min(S, lo+1024)
                nchrom[lo:hi] += (np.sum(C[lo:hi, chrom], axis=1) >= 2)
    broad &= nchrom >= 2
    ids = np.flatnonzero(broad)
    if len(ids) < 4:
        return eligible, broad, [], np.full(S, -1, dtype=np.int32), blocks, bc
    F, A = block_features(q, C, blocks)

    def distance(i, j):
        common = A[i] & A[j]
        if np.count_nonzero(common) < max(2, (min(int(A[i].sum()), int(A[j].sum()))+1)//2):
            return np.inf
        if np.unique(bc[common]).size < 2:
            return np.inf
        x = F[i, common].astype(np.float64) - F[j, common].astype(np.float64)
        return float(np.sqrt(np.mean(x*x)))

    seeds = [int(ids[0])]
    nearest = np.full(len(ids), np.inf, dtype=np.float64)
    for _ in range(3):
        seed = seeds[-1]
        for j, s in enumerate(ids):
            nearest[j] = min(nearest[j], distance(int(s), seed))
        finite = np.isfinite(nearest)
        if not np.any(finite):
            break
        ix = int(np.argmax(np.where(finite, nearest, -1.0)))
        if nearest[ix] <= 0.22 or len(seeds) >= 3:
            break
        seeds.append(int(ids[ix]))
    labels = np.full(S, -1, dtype=np.int32)
    for s in ids:
        ds = [distance(int(s), seed) for seed in seeds]
        j = int(np.argmin(ds))
        if ds[j] <= 0.22:
            labels[s] = j
    components = []
    for j in range(len(seeds)):
        members = np.flatnonzero(labels == j)
        if len(members) >= 4:
            components.append(members)
    return eligible, broad, components, labels, blocks, bc


def fold_comparison_mask(mask, groups, C, support):
    # A bin is comparable only when every assayed gene in it was observed in training.
    good = C.copy()
    S = C.shape[0]
    for b, genes in enumerate(groups):
        unsupported = genes[support[genes] == 0]
        if len(unsupported):
            for lo in range(0, S, 1024):
                hi = min(S, lo+1024)
                good[lo:hi, b] &= ~np.any(mask[lo:hi, unsupported], axis=1)
    return good


def fold_noise(v, C, held, chrom_groups):
    estimates = []
    for s in held:
        diffs = []
        supported_chrom = 0
        for chrom in chrom_groups:
            if len(chrom) < 2:
                continue
            good = C[s, chrom[:-1]] & C[s, chrom[1:]]
            if np.any(good):
                x = v[s, chrom].astype(np.float64)
                diffs.extend(np.abs(np.diff(x)[good]).tolist())
                supported_chrom += 1
        if supported_chrom >= 2 and diffs:
            estimates.append(float(np.median(diffs)) / 0.9538725524)
    if len(estimates) != len(held) or not estimates:
        return None
    return max(0.04, float(np.median(estimates)))


def reconstruction_row(row, observed, blocks, bc, noise):
    nobs = int(np.sum(observed))
    if nobs == 0:
        return None
    residual = 0.0
    altered = 0
    breaks = 0
    previous = None
    chrom_values = {}
    for block, chrom in zip(blocks, bc):
        use = block[observed[block]]
        if len(use) < (len(block)+1)//2:
            previous = None
            continue
        x = row[use].astype(np.float64)
        mean = float(np.mean(x))
        threshold = max(0.10, 2.0*noise/np.sqrt(len(use)))
        level = mean if abs(mean) > threshold else 0.0
        residual += float(np.sum((x-level)**2))
        if level != 0.0:
            altered += len(use)
        if previous is not None and previous[0] == chrom and abs(level-previous[1]) > threshold:
            breaks += 1
        previous = (chrom, level)
        chrom_values.setdefault(int(chrom), []).append((mean, len(use)))
    if len(chrom_values) < 2:
        return None
    used = sum(n for vals in chrom_values.values() for _, n in vals)
    if used < (4*nobs+4)//5:
        return None
    disagreement = 0.0
    upper = 0.0
    for vals in chrom_values.values():
        total = sum(n for _, n in vals)
        rms = np.sqrt(sum(m*m*n for m, n in vals) / total)
        disagreement = max(disagreement, float(rms))
        upper = max(upper, float(rms + 2.0*noise/np.sqrt(total)))
    score = (residual + 0.25*noise*noise*altered +
             2.0*noise*noise*np.log1p(nobs)*breaks) / nobs
    return float(min(score, 1.0)), disagreement, upper


def evaluate_origin(counts, mask, groups, Y, C, d, members, eligible, labels,
                    blocks, bc, chrom_groups, require_stable=True):
    S = len(d)
    members = np.asarray(members, dtype=np.int64)
    if len(members) < 4:
        return None
    member_mask = np.zeros(S, dtype=bool)
    member_mask[members] = True
    row_scores = np.zeros(S, dtype=np.float64)
    nscore = np.zeros(S, dtype=np.int8)
    disagreement = np.full(S, np.nan, dtype=np.float64)
    upper = np.full(S, np.nan, dtype=np.float64)
    noises = []
    for fold in range(2):
        train = np.zeros(S, dtype=bool)
        train[members[fold::2]] = True
        held = members[1-fold::2]
        if np.sum(train) < 2 or len(held) < 2:
            return None
        a, support = fit_gene_profile(counts, mask, groups, d, train)
        cmp = fold_comparison_mask(mask, groups, C, support)
        v = centered_bins(mask, groups, Y, cmp, d, a)
        noise = fold_noise(v, cmp, held, chrom_groups)
        if noise is None or (require_stable and noise > 0.35):
            return None
        noises.append(noise)
        for s in np.flatnonzero(eligible & ~train):
            ncall = int(np.sum(C[s]))
            if int(np.sum(cmp[s])) < (4*ncall+4)//5:
                continue
            out = reconstruction_row(v[s], cmp[s], blocks, bc, noise)
            if out is None:
                continue
            row_scores[s] += out[0]
            nscore[s] += 1
            if member_mask[s]:
                disagreement[s] = out[1]
                upper[s] = out[2]
        del v, cmp, a, support
    # Members are held out once; nonmembers must be evaluable in both folds.
    required = np.where(member_mask, 1, 2)
    valid = eligible & (nscore == required)
    if not np.all(valid[members]) or np.sum(valid) < (4*int(np.sum(eligible))+4)//5:
        return None
    row_scores[valid] /= nscore[valid]
    row_scores[eligible & ~valid] = 1.0
    member_dis = disagreement[members]
    noise = float(np.mean(noises))
    if require_stable and float(np.quantile(member_dis, 0.9)) > max(0.20, 2.5*noise):
        return None
    # Equal weight for each provisional component and the unassigned group.
    means, variances = [], []
    for group in np.unique(labels[eligible]):
        x = row_scores[eligible & (labels == group)]
        if len(x):
            means.append(float(np.mean(x)))
            variances.append(float(np.var(x)/len(x)))
    if not means:
        return None
    return {'criterion': float(np.mean(means)),
            'se': float(np.sqrt(np.sum(variances))/len(means)),
            'noise': noise, 'disagreement': member_dis.copy(),
            'flat_upper': float(np.quantile(upper[members], 0.9))}


def inferred_reference(counts, mask, groups, Y, C, d, depth, q, chrom_groups):
    eligible, broad, components, labels, blocks, bc = candidate_components(q, C, depth, chrom_groups)
    S = len(d)
    N = np.zeros(S, dtype=bool)
    chosen_dis = np.empty(0, dtype=np.float64)
    cutoff = 0.0
    results = []
    for members in components:
        result = evaluate_origin(counts, mask, groups, Y, C, d, members, eligible,
                                 labels, blocks, bc, chrom_groups)
        if result is not None:
            results.append((members, result))
    # The all-positive-depth virtual origin participates as a CNA-only competitor.
    virtual_members = np.flatnonzero(eligible)
    virtual_result = evaluate_origin(counts, mask, groups, Y, C, d, virtual_members,
                                     eligible, labels, blocks, bc, chrom_groups,
                                     require_stable=False)
    if results:
        results.sort(key=lambda x: x[1]['criterion'])
        members, best = results[0]
        other = [r for _, r in results[1:]]
        if len(components) > 1 and virtual_result is not None:
            other.append(virtual_result)
        if len(components) > 1:
            separated = (len(results) == len(components) and virtual_result is not None and
                         all(r['criterion'] - best['criterion'] >
                             max(0.0025, 2.0*np.sqrt(r['se']**2 + best['se']**2))
                             for r in other))
        else:
            # A single apparent origin needs powered held-out evidence for flatness.
            separated = (len(results) == 1 and virtual_result is not None and
                         10*len(members) >= 9*int(np.sum(eligible)) and
                         best['flat_upper'] < 0.25 and best['noise'] < 0.20)
        if separated:
            chosen_dis = best['disagreement']
            med = float(np.median(chosen_dis))
            mad = float(np.median(np.abs(chosen_dis-med)))
            cutoff = max(0.12, 1.5*best['noise'], med + 3.0*1.4826*mad)
            retained = members[chosen_dis <= cutoff]
            if len(retained) >= 3 and len(retained)*2 >= len(members):
                N[retained] = True
    stats = chosen_dis if len(chosen_dis) else np.zeros(1, dtype=np.float64)
    neligible = int(np.sum(eligible))
    nselected = int(np.sum(N))
    payload = {'stage': 'intervention', 'mechanism_id': 5, 'eligible': neligible,
               'selected': nselected, 'changed': nselected,
               'statistic_min': float(np.min(stats)), 'statistic_median': float(np.median(stats)),
               'statistic_max': float(np.max(stats)), 'threshold': float(cutoff),
               'mean_absolute_change': float(nselected/max(1, neligible))}
    print('[bioalgo-diagnostic] ' + json.dumps(payload, allow_nan=False, separators=(',', ':')), file=sys.stderr)
    return N


def shared_calibration(counts, mask, groups, Y, C, d, depth, supplied, chrom_groups):
    all_rows = depth > 0
    virtual, _ = fit_gene_profile(counts, mask, groups, d, all_rows)
    provisional = centered_bins(mask, groups, Y, C, d, virtual)
    q = rolling_provisional(provisional, C, chrom_groups)
    del provisional
    if np.any(supplied):
        N = choose_reference(q, C, depth, supplied, chrom_groups)
    else:
        N = inferred_reference(counts, mask, groups, Y, C, d, depth, q, chrom_groups)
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


def clone_groups(R, C, N, blocks, chrom_groups, spot_ids):
    S, B = C.shape
    F, fm = block_features(R, C, blocks)
    eligible = []
    fractions = np.zeros(S, dtype=np.float64)
    for s in range(S):
        ncall = int(np.sum(C[s]))
        if not N[s] and ncall >= max(3, (B+1)//2) and has_run(R[s], C[s], chrom_groups, 0.25):
            eligible.append(s)
            fractions[s] = np.mean(np.abs(R[s, C[s]]) > 0.25)
    eligible.sort(key=lambda s: (-fractions[s], spot_ids[s]))
    labels = np.full(S, -1, dtype=np.int64)
    leaders = []
    for s in eligible:
        ds = [profile_distance(F[s], fm[s], F[t], fm[t]) for t in leaders]
        best = int(np.argmin(ds)) if ds else -1
        if best >= 0 and ds[best] <= 0.18:
            labels[s] = best
        elif len(leaders) < 32:
            labels[s] = len(leaders)
            leaders.append(s)
    active = [i for i in range(len(leaders)) if np.sum(labels == i) >= 3]
    labels[~np.isin(labels, active)] = -1
    for _ in range(5):
        profiles = []
        pmasks = []
        for k in active:
            members = np.flatnonzero(labels == k)
            profile = np.zeros(len(blocks), dtype=np.float32)
            pmask = np.zeros(len(blocks), dtype=bool)
            for l in range(len(blocks)):
                vals = F[members[fm[members, l]], l]
                if len(vals) >= 2:
                    profile[l] = np.median(vals.astype(np.float64))
                    pmask[l] = True
            profiles.append(profile)
            pmasks.append(pmask)
        newlabels = np.full(S, -1, dtype=np.int64)
        for s in eligible:
            ds = np.asarray([profile_distance(F[s], fm[s], p, m) for p, m in zip(profiles, pmasks)])
            if not len(ds):
                continue
            ranked = np.argsort(ds, kind='stable')
            first = int(ranked[0])
            best = ds[first]
            second = ds[ranked[1]] if len(ranked) > 1 else np.inf
            if not np.isfinite(best) or best > 0.18 or second-best < 0.04:
                continue
            reject = False
            if np.isfinite(second):
                other = int(ranked[1])
                common = fm[s] & pmasks[first] & pmasks[other]
                minimum = max(1, (min(int(np.sum(fm[s])), int(np.sum(pmasks[first])), int(np.sum(pmasks[other])))+1)//2)
                if int(np.sum(common)) >= minimum:
                    x = F[s, common].astype(np.float64)
                    p1 = profiles[first][common].astype(np.float64)
                    p2 = profiles[other][common].astype(np.float64)
                    single = float(np.sqrt(np.mean((x-p1)**2)))
                    mixed = min(float(np.sqrt(np.mean((x-(t*p1+(1.0-t)*p2))**2))) for t in np.arange(2, 9)/10.0)
                    reject = mixed < 0.7*single
            if not reject:
                newlabels[s] = active[first]
        active = [k for k in active if np.sum(newlabels == k) >= 3]
        newlabels[~np.isin(newlabels, active)] = -1
        labels = newlabels
    active.sort(key=lambda k: min(spot_ids[np.flatnonzero(labels == k)]))
    final = np.full(S, -1, dtype=np.int64)
    for j, k in enumerate(active):
        final[labels == k] = j
    report(3, len(eligible), int(np.sum(final >= 0)), int(np.sum(final >= 0)), fractions[eligible], 0.25)
    return final, len(active)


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
        labels, K = clone_groups(R, C, calibration['N'], blocks, chrom_groups, data['spot_ids'])
        scores = history_scores(z, C, calibration['N'], labels, K, blocks, block_chrom)
        np.savez_compressed(args.output, relative_cna=R.astype(np.float32, copy=False),
                            callable_mask=C, clone_labels=labels,
                            normal_reference_mask=calibration['N'],
                            wgd_clone_ids=np.arange(K, dtype=np.int64), wgd_score=scores)


if __name__ == '__main__':
    main()
