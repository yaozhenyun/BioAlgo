"""Observation-only CNA and clone-level history estimator for the host bin axis."""
import argparse
from collections import deque
from dataclasses import dataclass
import json
import math

import numpy as np
from scipy.special import expit, logsumexp


TILE = 128


def slices(n):
    for start in range(0, n, TILE):
        yield slice(start, min(start + TILE, n))


def intervention(mechanism, eligible, selected, changed, absolute=None, threshold=None):
    record = dict(stage='intervention', mechanism_id=int(mechanism),
                  eligible=int(eligible), selected=int(selected), changed=int(changed))
    if absolute is not None:
        record['mean_absolute_change'] = float(absolute / eligible) if eligible else 0.0
    if threshold is not None:
        record['threshold'] = float(threshold)
    print('[bioalgo-diagnostic] ' + json.dumps(record, allow_nan=False), flush=True)


def layout(bin_chromosomes):
    groups = {}
    for b, chrom in enumerate(bin_chromosomes):
        groups.setdefault(chrom, []).append(b)
    chromosomes = [np.asarray(group, dtype=np.intp) for group in groups.values()]
    blocks = []
    starts = []
    for chrom in chromosomes:
        for start in range(0, chrom.size, 4):
            blocks.append(chrom[start:start + 4])
            starts.append(start == 0)
    return chromosomes, blocks, np.asarray(starts, dtype=bool)


def depths(counts, mask, order):
    n, g = counts.shape
    total = np.zeros(n, dtype=np.float64)
    assayed = np.zeros(n, dtype=np.int64)
    for rows in slices(n):
        for cols in slices(g):
            ids = order[cols]
            observed = mask[rows, ids]
            total[rows] += counts[rows, ids].sum(axis=1, where=observed, dtype=np.float64)
            assayed[rows] += observed.sum(axis=1, dtype=np.int64)
    d = np.divide(total, assayed, out=np.zeros_like(total), where=assayed > 0)
    return d, total > 0


def exposure(counts, mask, order, depth, rows, pilot=None):
    if pilot is not None and not rows.size:
        return pilot
    out = np.empty(counts.shape[1], dtype=np.float64)
    for col_slice in slices(order.size):
        cols = order[col_slice]
        total = np.zeros(cols.size, dtype=np.float64)
        n = np.zeros(cols.size, dtype=np.int64)
        for row_slice in slices(rows.size):
            inds = rows[row_slice]
            ix = np.ix_(inds, cols)
            observed = mask[ix]
            value = np.zeros(observed.shape, dtype=np.float64)
            np.divide(counts[ix], depth[inds, None], out=value, where=observed)
            np.minimum(value, 20.0, out=value)
            total += value.sum(axis=0, dtype=np.float64)
            n += observed.sum(axis=0, dtype=np.int64)
        if pilot is None:
            rate = np.divide(total, n, out=np.zeros_like(total), where=n > 0)
        else:
            rate = (total + 4.0 * pilot[cols]) / (n + 4)
        out[cols] = np.maximum(0.001, rate)
    return out


def bin_tiles(edges):
    b0, nb = 0, len(edges) - 1
    while b0 < nb:
        b1 = b0 + 1
        while b1 < nb and edges[b1 + 1] - edges[b0] <= TILE:
            b1 += 1
        lo, hi = edges[b0], edges[b1]
        yield slice(b0, b1), slice(lo, hi), edges[b0:b1] - lo
        b0 = b1


def aggregate(counts, mask, order, edges, depth, rows, rates, final):
    shape = (counts.shape[0], len(edges) - 1)
    z0 = np.zeros(shape, dtype=np.float32)
    support = np.zeros(shape, dtype=bool)
    weight = np.zeros(shape, dtype=np.float32) if final else None
    for bins, genes, breaks in bin_tiles(edges):
        cols = order[genes]
        rate = rates[cols][None, :]
        for rs in slices(rows.size):
            inds = rows[rs]
            ix = np.ix_(inds, cols)
            observed = mask[ix]
            n = np.add.reduceat(observed, breaks, axis=1, dtype=np.int64)
            y = np.add.reduceat(np.where(observed, counts[ix], 0), breaks,
                                axis=1, dtype=np.float64)
            e = depth[inds, None] * np.add.reduceat(observed * rate, breaks,
                                                  axis=1, dtype=np.float64)
            c = n > 0
            support[inds, bins] = c
            z0[inds, bins] = np.clip(np.log2((y + 1.0) / (e + 1.0)), -3.0, 3.0)
            if final:
                weight[inds, bins] = e / (e + 5.0)
    return z0, support, weight


def block_features(values, support, blocks):
    out = np.full((values.shape[0], len(blocks)), np.nan, dtype=np.float32)
    for j, block in enumerate(blocks):
        k = np.zeros(values.shape[0], dtype=np.int8)
        total = np.zeros(values.shape[0], dtype=np.float64)
        for b in block:
            k += support[:, b]
            total += values[:, b]  # off-support slots in these inputs are zero
        np.divide(total, k, out=out[:, j], where=k >= (len(block) + 1) // 2)
    return out


def pilot_burdens(features, rows):
    energy = np.zeros(rows.size, dtype=np.float64)
    common = np.zeros(rows.size, dtype=np.intp)
    for j in range(features.shape[1]):
        vals = features[rows, j].astype(np.float64)
        defined = np.isfinite(vals)
        if defined.any():
            residual = vals[defined] - np.median(vals[defined])
            energy[defined] += residual * residual
            common += defined
    out = np.full(rows.size, np.nan, dtype=np.float64)
    np.divide(energy, common, out=out, where=common >= 4)
    return np.sqrt(out)


def choose_reference(features, valid, supplied):
    has_labels = bool(supplied.any())
    pool = np.flatnonzero(valid & supplied if has_labels else valid)
    b = pilot_burdens(features, pool)
    finite = b[np.isfinite(b)]
    used = np.zeros(valid.shape, dtype=bool)
    if has_labels:
        rejected = np.zeros(pool.size, dtype=bool)
        if finite.size >= 5:
            center = np.median(finite)
            mad = np.median(np.abs(finite - center))
            rejected = (b > 0.35) & (b > center + 3 * max(0.05, 1.4826 * mad))
        used[pool[~rejected]] = True
        change = np.count_nonzero(rejected)
    else:
        low = b <= 0.16
        if np.count_nonzero(low) >= 4 and np.count_nonzero(b >= 0.30) >= max(4, (finite.size + 9) // 10):
            used[pool[low]] = True
        change = np.count_nonzero(used)
    intervention(0, pool.size, change, change)
    return used


@dataclass
class Calibration:
    used: np.ndarray
    exposure: np.ndarray
    center: np.ndarray
    tau: np.ndarray
    ref_support: np.ndarray
    virtual: bool


def fit_reference(counts, mask, gene_ids, mapping, nb, blocks, supplied):
    order = np.lexsort((gene_ids, mapping))
    edges = np.searchsorted(mapping[order], np.arange(nb + 1), side='left')
    depth, valid = depths(counts, mask, order)
    rows = np.flatnonzero(valid)
    pilot = exposure(counts, mask, order, depth, rows)
    z0, c, _ = aggregate(counts, mask, order, edges, depth, rows, pilot, False)
    features = block_features(z0, c, blocks)
    del z0, c
    used = choose_reference(features, valid, supplied)
    del features
    refs = np.flatnonzero(used)
    rates = exposure(counts, mask, order, depth, refs, pilot)
    z, c, w = aggregate(counts, mask, order, edges, depth, rows, rates, True)
    center = np.zeros(nb, dtype=np.float64)
    tau = np.full(nb, 0.25, dtype=np.float64)
    ref_support = np.zeros(nb, dtype=np.intp)
    virtual = not refs.size
    base = rows if virtual else refs
    for b in range(nb):
        fit = base[c[base, b]]
        if not virtual:
            ref_support[b] = fit.size
        if fit.size:
            obs = z[fit, b].astype(np.float64)
            center[b] = np.median(obs)
            if fit.size >= 2:
                tau[b] = np.clip(1.4826 * np.median(np.abs(obs - center[b])), 0.08, 0.60)
            np.subtract(z[:, b], center[b], out=z[:, b], where=c[:, b], dtype=np.float64)
    return Calibration(used, rates, center, tau, ref_support, virtual), valid, z, c, w


def genomic_profile(z, c, w, chromosomes):
    u = np.zeros_like(z)
    entries, changed, absolute = 0, 0, 0.0
    for chrom in chromosomes:
        for cols in slices(chrom.size):
            bins = chrom[cols]
            for rows in slices(z.shape[0]):
                own = z[rows, bins]
                called = c[rows, bins]
                total = np.zeros(own.shape, dtype=np.float64)
                denom = np.zeros_like(total)
                for shift in range(-3, 4):
                    lo = max(cols.start, -shift)
                    hi = min(cols.stop, len(chrom) - shift)
                    if lo >= hi:
                        continue
                    j = chrom[lo + shift:hi + shift]
                    target = slice(lo - cols.start, hi - cols.start)
                    wij = w[rows, j].astype(np.float64) * (4 - abs(shift))
                    denom[:, target] += wij
                    total[:, target] += wij * z[rows, j]
                np.divide(total, denom, out=total, where=called)
                out = np.where(called, 0.25 * own + 0.75 * total, 0.0).astype(np.float32)
                u[rows, bins] = out
                entries += np.count_nonzero(called)
                before, after = own[called], out[called]
                changed += np.count_nonzero(after != before)
                absolute += np.abs(after.astype(np.float64) - before).sum()
    intervention(1, entries, entries, changed, absolute)
    return u


def burden_and_overlap(f):
    n, l = f.shape
    defined = np.zeros(n, dtype=np.intp)
    total = np.zeros(n, dtype=np.float64)
    for rows in slices(n):
        for col in slices(l):
            x = f[rows, col].astype(np.float64)
            ok = np.isfinite(x)
            defined[rows] += ok.sum(axis=1)
            y = np.maximum(0.0, np.abs(x) - 0.10)
            total[rows] += np.square(y).sum(axis=1, where=ok)
    out = np.full(n, np.nan, dtype=np.float64)
    np.divide(total, defined, out=out, where=defined >= 4)
    return np.sqrt(out), np.maximum(4, (defined + 1) // 2)


def centroid(f, rows):
    ncol = f.shape[1]
    n = np.zeros(ncol, dtype=np.intp)
    total = np.zeros(ncol, dtype=np.float64)
    for rs in slices(rows.size):
        for cs in slices(ncol):
            vals = f[rows[rs], cs]
            ok = np.isfinite(vals)
            total[cs] += vals.sum(axis=0, where=ok, dtype=np.float64)
            n[cs] += ok.sum(axis=0)
    out = np.full(ncol, np.nan, dtype=np.float64)
    np.divide(total, n, out=out, where=(n > 0) & (n >= (rows.size + 2) // 3))
    return out


def distances(f, rows, profile, minimum):
    total = np.zeros(rows.size, dtype=np.float64)
    n = np.zeros(rows.size, dtype=np.intp)
    for rs in slices(rows.size):
        for cs in slices(f.shape[1]):
            delta = f[rows[rs], cs] - profile[cs]
            common = np.isfinite(delta)
            total[rs] += np.square(delta).sum(axis=1, where=common)
            n[rs] += common.sum(axis=1)
    out = np.full(rows.size, np.inf, dtype=np.float64)
    np.divide(total, n, out=out, where=n >= minimum[rows])
    return out


def farthest(rows, distance, exclude=-1):
    ok = np.isfinite(distance) & (rows != exclude)
    indices = np.flatnonzero(ok)
    if not indices.size:
        return None
    return rows[indices[np.argmax(distance[indices])]]  # rows sorted by input index


PROJECTION_MIN_MEAN_ENERGY = 0.01
PROJECTION_REPORT_RMS = 0.02


def projected_node(f, rows, parent, minimum, root_stats):
    """Produce a node-local float32 matrix; None denotes an exact raw fallback."""
    n, d = rows.size, f.shape[1]
    numerator = np.zeros(n, dtype=np.float64)
    energy = np.zeros(n, dtype=np.float64)
    support = np.zeros(n, dtype=np.intp)
    observed = np.zeros(n, dtype=np.intp) if root_stats is not None else None
    profile_ok = np.isfinite(parent)
    safe_parent = np.where(profile_ok, parent, 0.0)
    for rs in slices(n):
        ix = rows[rs]
        for cs in slices(d):
            x = f[ix, cs]
            ok = np.isfinite(x)
            common = ok & profile_ok[cs]
            p = safe_parent[cs]
            product = np.zeros(x.shape, dtype=np.float64)
            np.multiply(x, p, out=product, where=common)
            numerator[rs] += product.sum(axis=1)
            energy[rs] += np.sum(np.square(p)[None, :], axis=1) if False else (common * np.square(p)).sum(axis=1)
            support[rs] += common.sum(axis=1)
            if observed is not None:
                observed[rs] += ok.sum(axis=1)
    usable = ((support >= minimum[rows]) & np.isfinite(energy) & (energy > 0.0)
              & (energy >= PROJECTION_MIN_MEAN_ENERGY * support) & np.isfinite(numerator))
    scale = np.zeros(n, dtype=np.float64)
    np.divide(numerator, energy, out=scale, where=usable)
    np.maximum(scale, 0.0, out=scale)
    changed = np.zeros(n, dtype=bool)
    residual = None
    if np.any(scale > 0.0):
        residual = np.empty((n, d), dtype=np.float32)
        for rs in slices(n):
            ix = rows[rs]
            for cs in slices(d):
                x = f[ix, cs]
                common = np.isfinite(x) & profile_ok[cs] & (scale[rs, None] > 0.0)
                fitted = scale[rs, None] * safe_parent[cs]
                dest = residual[rs, cs]
                dest[...] = x
                np.subtract(x, fitted, out=dest, where=common)
                changed[rs] |= np.any(common & (dest != x), axis=1)
    if root_stats is not None:
        rms = np.zeros(n, dtype=np.float64)
        np.divide(energy, observed, out=rms, where=observed > 0)
        rms = scale * np.sqrt(rms)
        root_stats.update(eligible=int(n), selected=int(np.count_nonzero(rms > PROJECTION_REPORT_RMS)),
                          changed=int(np.count_nonzero(changed)), statistic_min=float(rms.min()),
                          statistic_median=float(np.median(rms)), statistic_max=float(rms.max()))
    return residual if np.any(changed) else None


def projected_gain(f, rows, second, parent, c0, c1, shared, minimum):
    total = np.zeros(rows.size, dtype=np.float64)
    overlap = np.zeros(rows.size, dtype=np.intp)
    for rs in slices(rows.size):
        ix = rows[rs]
        for cs in slices(f.shape[1]):
            x = f[ix, cs]
            common = np.isfinite(x) & shared[cs]
            child = np.where(second[rs, None], c1[cs], c0[cs])
            improvement = np.square(x - parent[cs]) - np.square(x - child)
            total[rs] += improvement.sum(axis=1, where=common)
            overlap[rs] += common.sum(axis=1)
    keep = overlap >= minimum[rows]
    return float(np.sum(total[keep] / overlap[keep])), int(np.count_nonzero(keep))


def discover_split(f, rows, parent, minimum, projected=False):
    s0 = farthest(rows, distances(f, rows, parent, minimum))
    if s0 is None:
        return None
    c0 = f[s0].astype(np.float64)
    s1 = farthest(rows, distances(f, rows, c0, minimum), exclude=s0)
    if s1 is None:
        return None
    c1 = f[s1].astype(np.float64)
    for _ in range(4):
        d0 = distances(f, rows, c0, minimum)
        d1 = distances(f, rows, c1, minimum)
        if np.any(~np.isfinite(d0) & ~np.isfinite(d1)):
            return None
        second = d1 < d0
        f0, f1 = rows[~second], rows[second]
        if not f0.size or not f1.size:
            return None
        c0, c1 = centroid(f, f0), centroid(f, f1)
    # The fourth assignment and its recomputed centroids are the proposed split.
    n = rows.size
    if min(f0.size, f1.size) < max(4, (6 * n + 99) // 100):
        return None
    shared = np.isfinite(parent) & np.isfinite(c0) & np.isfinite(c1)
    if projected:
        gain, comparable = projected_gain(f, rows, second, parent, c0, c1, shared, minimum)
    else:
        gain, comparable = 0.0, 0
        for i, child in zip(rows, second):
            common = shared & np.isfinite(f[i])
            if np.count_nonzero(common) >= minimum[i]:
                row = f[i, common].astype(np.float64)
                child_center = c1 if child else c0
                gain += np.mean(np.square(row - parent[common]) - np.square(row - child_center[common]))
                comparable += 1
    if comparable < (4 * n + 4) // 5 or gain / comparable < 0.010:
        return None
    diff = c0 - c1
    replication = np.abs(diff) >= 0.22
    for j in range(2):
        half_diff = centroid(f, f0[j::2]) - centroid(f, f1[j::2])
        replication &= (np.abs(half_diff) >= 0.11) & (np.sign(half_diff) == np.sign(diff))
    if np.count_nonzero(replication) < 2:
        return None
    return (f0, c0), (f1, c1)


def propose_split(f, rows, parent, minimum, root_stats=None):
    residual = projected_node(f, rows, parent, minimum, root_stats)
    if residual is None:
        return discover_split(f, rows, parent, minimum)
    local = np.arange(rows.size, dtype=np.intp)
    result = discover_split(residual, local, centroid(residual, local), minimum[rows], projected=True)
    del residual
    if result is None:
        return None
    members = [rows[local_members] for local_members, _ in result]
    return tuple((group, centroid(f, group)) for group in members)


def clone_partition(f, used):
    burden, minimum = burden_and_overlap(f)
    labels = np.full(f.shape[0], -1, dtype=np.int32)
    seeds = np.flatnonzero(~used & (burden >= 0.14))
    queue = deque([(seeds, centroid(f, seeds), 0)] if seeds.size else [])
    leaves = []
    tested, accepted = 0, 0
    root_stats = dict(eligible=0, selected=0, changed=0)
    nonreference = int(np.count_nonzero(~used))
    while queue:
        group, center, level = queue.popleft()
        children = None
        if level < 4 and group.size >= 8:
            tested += 1
            children = propose_split(f, group, center, minimum, root_stats if level == 0 else None)
        if children is None:
            leaves.append((int(group[0]), center))
        else:
            accepted += 1
            for member, profile in children:
                queue.append((member, profile, level + 1))
    intervention(5, tested, accepted, accepted)
    print('[bioalgo-diagnostic] ' + json.dumps(dict(stage='intervention', mechanism_id=6,
          threshold=PROJECTION_REPORT_RMS, **root_stats), allow_nan=False), flush=True)
    intervention(7, nonreference, seeds.size, 0)
    if not leaves:
        intervention(8, nonreference, 0, 0)
        intervention(9, 0, 0, 0)
        return labels, []
    leaves.sort(key=lambda leaf: leaf[0])  # tie key: smallest member input index in each seed leaf
    rows = np.flatnonzero(~used & (burden >= 0.08))
    best = np.full(rows.size, np.inf)
    runner = best.copy()
    first_id = np.full(rows.size, -1, dtype=np.intp)
    runner_id = first_id.copy()
    for k, (_, profile) in enumerate(leaves):
        ds = distances(f, rows, profile, minimum)
        improve = ds < best
        replace_runner = ~improve & (ds < runner)
        runner[improve] = best[improve]
        runner_id[improve] = first_id[improve]
        best[improve] = ds[improve]
        first_id[improve] = k
        runner[replace_runner] = ds[replace_runner]
        runner_id[replace_runner] = k
    assigned = [[] for _ in leaves]
    for j in np.flatnonzero(best <= 0.09):
        i = rows[j]
        k, k2 = first_id[j], runner_id[j]
        row = f[i].astype(np.float64)
        center = leaves[k][1]
        shared = np.isfinite(row) & np.isfinite(center)
        x, y = row[shared], center[shared]
        denom = np.dot(y, y)
        if np.mean(np.square(x)) - best[j] < 0.010 or denom == 0.0 or np.dot(x, y) / denom < 0.65:
            continue
        if k2 >= 0:
            other = leaves[k2][1]
            common = shared & np.isfinite(other)
            if np.count_nonzero(common) < minimum[i]:
                continue
            x = row[common]
            if np.mean(np.square(x - other[common]) - np.square(x - center[common])) < 0.008:
                continue
        assigned[k].append(i)
    groups = [np.asarray(g, dtype=np.intp) for g in assigned if len(g) >= 4]
    groups.sort(key=lambda g: g[0])
    for k, g in enumerate(groups):
        labels[g] = k
    labeled = int(np.count_nonzero(labels >= 0))
    nonempty = sum(bool(g) for g in assigned)
    intervention(8, nonreference, labeled, labeled)
    intervention(9, nonempty, len(groups), nonempty - len(groups))
    return labels, groups


_ANCESTRAL = np.arange(1, 5, dtype=np.float64)
_PI0 = np.array([0.12, 0.70, 0.15, 0.03])
_PI1 = (_PI0[:, None] * np.array([0.17, 0.66, 0.17])).ravel()
_OFFSETS = np.arange(-10, 11, dtype=np.float64)[:, None] / 20.0
_HISTORIES = ((np.log2(_ANCESTRAL / 2), _PI0),
              (np.log2((2 * _ANCESTRAL[:, None] + np.array([-1, 0, 1])) / 4).ravel(), _PI1))


def log_marginal(y, sigma, resets, state, pi):
    expected = _OFFSETS + state[None, :]
    total = np.zeros(expected.shape[0], dtype=np.float64)
    posterior = None
    for obs, sd, reset in zip(y, sigma, resets):
        predictive = pi[None, :] if reset else 0.8 * posterior + 0.2 * pi[None, :]
        log_emission = -0.5 * np.square((obs - expected) / sd) - math.log(math.sqrt(2 * math.pi) * sd)
        shift = log_emission.max(axis=1, keepdims=True)
        unnormalized = predictive * np.exp(log_emission - shift)
        scale = unnormalized.sum(axis=1, keepdims=True)
        posterior = unnormalized / scale
        total += (np.log(scale) + shift)[:, 0]
    return float(logsumexp(total) - math.log(_OFFSETS.shape[0]))


def matched_summaries(z, support, blocks, chromosome_starts, members, calibration):
    nb = z.shape[1]
    full = np.full(nb, np.nan, dtype=np.float64)
    half = np.full((2, nb), np.nan, dtype=np.float64)
    f0, f1 = members[::2], members[1::2]
    for b in range(nb):
        all_rows = members[support[members, b]]
        if all_rows.size < 3:
            continue
        full[b] = np.median(z[all_rows, b].astype(np.float64))
        if calibration.ref_support[b] < 3:
            continue
        h0, h1 = f0[support[f0, b]], f1[support[f1, b]]
        if h0.size >= 2 and h1.size >= 2:
            half[0, b] = np.median(z[h0, b].astype(np.float64))
            half[1, b] = np.median(z[h1, b].astype(np.float64))
    n_original, omitted, represented = 0, 0.0, 0.0
    values, sigma, resets = [], [], []
    previous_fit = False
    for t, b in enumerate(blocks):
        enough = (len(b) + 1) // 2
        original = np.isfinite(full[b])
        if np.count_nonzero(original) < enough:
            previous_fit = False
            continue
        n_original += 1
        keep = np.isfinite(half[0, b])  # both halves are defined together
        if np.count_nonzero(keep) < enough:
            omitted += np.mean(full[b[original]]) ** 2
            previous_fit = False
            continue
        fit = b[keep]
        y = np.mean(full[fit])
        values.append((y, np.mean(half[0, fit]), np.mean(half[1, fit])))
        sigma.append(0.12 + np.median(calibration.tau[fit]))
        resets.append(bool(chromosome_starts[t] or not previous_fit))
        previous_fit = True
        represented += y * y
        excluded = b[original & ~keep]
        if excluded.size:
            omitted += np.mean(np.square(full[excluded]))
    if not n_original or len(values) < 4 or 2 * len(values) < n_original:
        return None
    q_n = len(values) / n_original
    q_e = represented / (represented + omitted) if represented + omitted > 0.0 else 0.0
    return np.asarray(values, dtype=np.float64).T, sigma, resets, q_n, q_e


def wgd_scores(z, support, blocks, starts, groups, calibration):
    out = np.full(len(groups), np.nan, dtype=np.float64)
    selected, changed, absolute = 0, 0, 0.0
    if not calibration.virtual and np.count_nonzero(calibration.used) >= 3:
        for k, members in enumerate(groups):
            if members.size < 6:
                continue
            summary = matched_summaries(z, support, blocks, starts, members, calibration)
            if summary is None:
                continue
            ys, sigmas, resets, q_n, q_e = summary
            a, a0, a1 = [log_marginal(y, sigmas, resets, *_HISTORIES[1]) -
                          log_marginal(y, sigmas, resets, *_HISTORIES[0]) for y in ys]
            sign_gate = min(1.0, min(abs(a0), abs(a1)) / 2.0) if a0 * a1 > 0.0 else 0.0
            shape_gate = np.clip((np.std(ys[0], ddof=0) - 0.10) / 0.20, 0.0, 1.0)
            untempered_by_support = float(expit(a / 2.0))
            score = 0.5 + q_n * q_e * shape_gate * sign_gate * (untempered_by_support - 0.5)
            out[k] = score
            selected += 1
            changed += int(score != untempered_by_support)
            absolute += abs(score - untempered_by_support)
    intervention(6, len(groups), selected, changed, absolute)
    return out


def patch_features(data, n):
    f = np.zeros((n, 6), dtype=np.float64)
    valid = np.zeros(n, dtype=bool)
    if not bool(data['image_available'].item()):
        return f, valid
    image = data['image_rgb']
    if image.ndim != 3 or image.shape[2] != 3 or not image.size:
        return f, valid
    xy = data['image_coordinates']
    h, w = image.shape[:2]
    od_lut = -np.log((np.arange(256, dtype=np.float64) + 1.0) / 256.0) / math.log(256.0)
    for i in np.flatnonzero(data['image_mask']):
        x, y = xy[i]
        if not (np.isfinite(x) and np.isfinite(y) and 0 <= x < w and 0 <= y < h):
            continue
        xc, yc = math.floor(x), math.floor(y)
        patch = od_lut[image[max(0, yc - 4):min(h, yc + 5), max(0, xc - 4):min(w, xc + 5)]]
        f[i, :3] = patch.mean(axis=(0, 1))
        f[i, 3:] = np.where(np.ptp(patch, axis=(0, 1)) > 0.0, patch.std(axis=(0, 1), ddof=0), 0.0)
        valid[i] = True
    return f, valid


def neighbors(xy, section, vertices):
    # No coordinate lookup, sorting, or distance for a nonvertex here.
    xy = xy[vertices].astype(np.longdouble)
    section = section[vertices]
    order = np.argsort(section, kind='stable')
    sorted_section = section[order]
    boundaries = np.r_[0, 1 + np.flatnonzero(sorted_section[1:] != sorted_section[:-1]), order.size]
    rank_x = np.empty(vertices.size, dtype=np.intp)
    rank_y = np.empty(vertices.size, dtype=np.intp)
    for lo, hi in zip(boundaries[:-1], boundaries[1:]):
        indices = order[lo:hi]
        if indices.size < 2:
            continue
        sx = indices[np.lexsort((vertices[indices], xy[indices, 1], xy[indices, 0]))]
        sy = indices[np.lexsort((vertices[indices], xy[indices, 0], xy[indices, 1]))]
        rank_x[sx] = np.arange(indices.size)
        rank_y[sy] = np.arange(indices.size)
        for i in indices:
            a, b = rank_x[i], rank_y[i]
            pool = np.union1d(sx[max(0, a - 8):a + 9], sy[max(0, b - 8):b + 9])
            pool = pool[pool != i]
            delta = xy[pool] - xy[i]
            dist = np.hypot(delta[:, 0], delta[:, 1])
            top = np.lexsort((vertices[pool], dist))[:8]
            selected = dist[top]
            positive = selected[selected > 0]
            h = np.median(positive) if positive.size else 1.0
            # Ratios beyond 40 have zero float64 Gaussian weight, without squaring an enormous ratio.
            standardized = np.minimum(selected / h, 40.0).astype(np.float64)
            yield vertices[i], vertices[pool[top]], np.exp(-0.5 * standardized * standardized)


def threshold_score(value, threshold):
    return (np.sign(value) * np.maximum(0.0, np.abs(value.astype(np.float64)) - threshold)).astype(np.float32)


def spot_cna(u, c, calibration, data, valid):
    n, nb = u.shape
    raw = data['coordinates']
    restricted = valid & data['spatial_valid_mask'] if 'spatial_valid_mask' in data.files else valid
    may_use = np.flatnonzero(restricted)
    vertices = may_use[np.isfinite(raw[may_use]).all(axis=1)]
    section = data['section_ids']
    f, patch_valid = patch_features(data, n)
    v = u.copy()
    called = int(np.count_nonzero(c))
    threshold = np.minimum(0.12, 0.5 * calibration.tau)
    spatial_selected, spatial_changed, spatial_abs = 0, 0, 0.0
    image_selected, image_changed, image_abs = 0, 0, 0.0
    for i, donors, geometric in neighbors(raw, section, vertices):
        numerator = np.zeros(nb, dtype=np.float64)
        denominator = np.zeros(nb, dtype=np.float64)
        img_num = np.zeros(nb, dtype=np.float64)
        img_den = np.zeros(nb, dtype=np.float64)
        affected = np.zeros(nb, dtype=bool)
        has_patch_pair = bool(patch_valid[i] and patch_valid[donors].any())
        for j, geo in zip(donors, geometric):
            common = c[i] & c[j]
            if not common.any() or geo == 0.0:
                continue
            delta = u[i, common].astype(np.float64) - u[j, common]
            r2 = np.mean(np.square(delta))
            kw = geo / ((1.0 + r2 / (0.30 ** 2)) * donors.size)
            donor = u[j, common].astype(np.float64)
            numerator[common] += kw * donor
            denominator[common] += kw
            if has_patch_pair:
                gate = 1.0
                if patch_valid[j]:
                    diff = f[i] - f[j]
                    gate = 0.1 + 0.9 * math.exp(-float(np.dot(diff, diff)) / (2 * 0.25 ** 2))
                    if gate < 1.0 and kw > 0.0:
                        affected |= common
                img_num[common] += kw * gate * donor
                img_den[common] += kw * gate
        no_image = ((u[i] + 0.5 * numerator) / (1.0 + 0.5 * denominator)).astype(np.float32)
        spatial_selected += np.count_nonzero(denominator > 0)
        spatial_changed += np.count_nonzero(no_image != u[i])
        spatial_abs += np.abs(no_image.astype(np.float64) - u[i]).sum()
        if affected.any():
            v[i] = ((u[i] + 0.5 * img_num) / (1.0 + 0.5 * img_den)).astype(np.float32)
            before = threshold_score(no_image[affected], threshold[affected])
            after = threshold_score(v[i, affected], threshold[affected])
            diff = np.abs(after.astype(np.float64) - before)
            image_selected += np.count_nonzero(affected)
            image_changed += np.count_nonzero(diff > 1e-6)
            image_abs += diff.sum()
        else:
            v[i] = no_image
    intervention(2, called, spatial_selected, spatial_changed, spatial_abs)
    intervention(3, called, image_selected, image_changed, image_abs, threshold=1e-6)
    shrunk, shrink_abs = 0, 0.0
    for rows in slices(n):
        for cols in slices(nb):
            before = v[rows, cols]
            after = threshold_score(before, threshold[cols])
            shrunk += np.count_nonzero(after != before)
            shrink_abs += np.abs(after.astype(np.float64) - before).sum()
            after[~c[rows, cols]] = np.nan
            v[rows, cols] = after
    intervention(4, called, called, shrunk, shrink_abs)
    return v


def predict(data):
    counts = data['counts']
    mask = data['count_mask']
    supplied = data['reference_mask'] if 'reference_mask' in data.files else np.zeros(counts.shape[0], bool)
    nb = len(data['bin_ids'])
    chromosomes, blocks, starts = layout(data['bin_chromosomes'])
    calibration, valid, z, c, w = fit_reference(counts, mask, data['gene_ids'], data['gene_to_bin'],
                                                nb, blocks, supplied)
    del counts, mask, supplied
    u = genomic_profile(z, c, w, chromosomes)
    del w
    features = block_features(u, c, blocks)
    labels, groups = clone_partition(features, calibration.used)
    del features
    scores = wgd_scores(z, c, blocks, starts, groups, calibration)
    del z, groups
    out = spot_cna(u, c, calibration, data, valid)
    return dict(relative_cna=out, callable_mask=c, clone_labels=labels,
                wgd_clone_ids=np.arange(scores.size, dtype=np.int32), wgd_score=scores,
                normal_reference_mask=calibration.used)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    with np.load(args.input, allow_pickle=False) as data:
        result = predict(data)
    with open(args.output, 'wb') as out:
        np.savez_compressed(out, **result)


if __name__ == '__main__':
    main()
