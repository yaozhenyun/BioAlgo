"""RNA CNA with a shared calibration and conditional clone history."""
import os
for _env in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
             'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_env] = '2'

import argparse
import json
import math
from collections import defaultdict
from typing import NamedTuple

import numpy as np
from scipy.special import expit

ROWS, GENES = 32, 256


def diagnostic(stage, mechanism_id, **fields):
    record = {'stage': stage, 'mechanism_id': mechanism_id}
    for key, value in fields.items():
        if isinstance(value, (int, np.integer)):
            record[key] = int(value)
        elif math.isfinite(float(value)):
            record[key] = float(value)
    print('[bioalgo-diagnostic] ' + json.dumps(record, allow_nan=False, separators=(',', ':')), flush=True)


def stats(values):
    if len(values) == 0:
        return {}
    return dict(statistic_min=np.min(values), statistic_median=np.median(values),
                statistic_max=np.max(values))


def mean_change(total, count):
    return {'mean_absolute_change': total / count} if count else {}


def chromosome_axes(chrom):
    if not chrom.size:
        return ()
    _, inverse, counts = np.unique(chrom, return_inverse=True, return_counts=True)
    order = np.argsort(inverse.reshape(-1), kind='stable')
    groups = np.split(order, np.cumsum(counts)[:-1])
    return tuple(sorted(groups, key=lambda bins: bins[0]))


def chromosome_links(groups, separation):
    active = [bins for bins in groups if bins.size > separation]
    if not active:
        return (np.empty(0, dtype=np.intp),) * 2
    return (np.concatenate([bins[:-separation] for bins in active]),
            np.concatenate([bins[separation:] for bins in active]))


def aggregate(counts, observed, mapping, bins):
    spots, genes = counts.shape
    y = np.zeros((spots, bins), dtype=np.float64)
    depth = np.zeros(spots, dtype=np.float64)
    call = np.zeros((spots, bins), dtype=bool)
    n = np.zeros(spots, dtype=np.int64)
    # Even the complete row of counts at or below this bound fits int64.
    count_limit = np.iinfo(np.int64).max // max(1, genes)
    zero = counts.dtype.type(0)
    wide_rows = updated_depths = 0
    for i in range(0, spots, ROWS):
        rr = slice(i, i + ROWS)
        partial = np.zeros(y[rr].shape, dtype=np.int64)
        ix = np.arange(partial.shape[0])[:, None]
        wide = np.zeros(partial.shape[0], dtype=bool)
        for j in range(0, genes, GENES):
            cc = slice(j, j + GENES)
            m = observed[rr, cc]
            dest = (ix, mapping[cc][None, :])
            v = np.where(m, counts[rr, cc], zero)
            large = v > count_limit
            wide |= np.any(large, axis=1)
            v[large] = 0
            np.add.at(partial, dest, v.astype(np.int64, copy=False))
            np.logical_or.at(call[rr], dest, m)
            n[rr] += m.sum(axis=1)
        partial_depth = partial.sum(axis=1, dtype=np.int64)
        y[rr] = partial
        depth[rr] = partial_depth
        for offset in np.flatnonzero(wide):
            row = i + offset
            wide_rows += 1
            extra_by_bin = defaultdict(int)
            for j in range(0, genes, GENES):
                cc = slice(j, j + GENES)
                v = counts[row, cc]
                cols = np.flatnonzero(observed[row, cc] & (v > count_limit))
                for col in cols:
                    extra_by_bin[mapping[j + col]] += int(v[col])
            corrected_depth = float(int(partial_depth[offset]) + sum(extra_by_bin.values()))
            updated_depths += int(corrected_depth != depth[row])
            for b, extra in extra_by_bin.items():
                y[row, b] = float(int(partial[offset, b]) + extra)
            depth[row] = corrected_depth
    for i in np.flatnonzero(depth == 0):
        call[i] = False
    diagnostic('intervention', 11, selected=wide_rows, eligible=np.count_nonzero(depth > 0),
               changed=updated_depths, threshold=count_limit)
    return y, call, depth, n


def gene_profile(counts, observed, rows, divisor, pilot=None):
    genes = counts.shape[1]
    profile = np.empty(genes, dtype=np.float64)
    support = np.zeros(genes, dtype=np.int64)
    for j in range(0, genes, GENES):
        cc = slice(j, min(j + GENES, genes))
        mass = np.zeros(cc.stop - j, dtype=np.float64)
        cap = 64.0 if pilot is None else 64.0 * pilot[cc]
        for i in range(0, rows.size, ROWS):
            rr = rows[i:i + ROWS]
            m = observed[rr, cc]
            v = counts[rr, cc].astype(np.float64)
            v /= divisor[rr, None]
            np.minimum(v, cap, out=v)
            v[~m] = 0.0
            v[0] += mass
            np.add.accumulate(v, axis=0, out=v)
            mass[:] = v[-1]
            support[cc] += m.sum(axis=0)
        if pilot is None:
            profile[cc] = (1.0 + mass) / (1.0 + support[cc])
        else:
            profile[cc] = (0.5 * pilot[cc] + mass) / (0.5 + support[cc])
            unseen = support[cc] == 0
            profile[cc][unseen] = pilot[cc][unseen]
    return profile, support


def residuals(observed, mapping, order, profile, y, call, depth, x, r):
    total_profile = np.zeros(y.shape[0], dtype=np.float64)
    for i in range(0, y.shape[0], ROWS):
        rr = slice(i, i + ROWS)
        if not np.any(depth[rr] > 0):
            x[rr] = np.nan
            r[rr] = 0.0
            continue
        exposure = np.zeros(y[rr].shape, dtype=np.float64)
        ii = np.arange(exposure.shape[0])[:, None]
        for j in range(0, order.size, GENES):
            cols = order[j:j + GENES]
            mass = observed[rr, cols] * profile[cols][None, :]
            np.add.at(exposure, (ii, mapping[cols][None, :]), mass)
        total_profile[rr] = exposure.sum(axis=1)
        factor = np.divide(depth[rr], total_profile[rr], out=np.zeros(exposure.shape[0]),
                           where=depth[rr] > 0)
        exposure *= factor[:, None]
        scratch = exposure + 8.0
        np.divide(exposure, scratch, out=r[rr])
        scratch[:] = y[rr]
        scratch += 2.0
        exposure += 2.0
        scratch /= exposure
        np.log2(scratch, out=scratch)
        np.clip(scratch, -3.0, 3.0, out=scratch)
        for offset, row in enumerate(scratch):
            idx = i + offset
            use = call[idx]
            x[idx] = np.nan
            if np.any(use):
                v = row[use]
                x[idx, use] = v - np.median(v)
    return total_profile


def smooth_genome(x, call, r, links, out, report=False):
    eligible = changed = 0
    absolute_change = 0.0
    for i, center in enumerate(x):
        out[i] = np.nan
        good = call[i]
        if not np.any(good):
            continue
        den = 3.0 * r[i].astype(np.float64)
        num = np.zeros_like(den)
        np.multiply(den, center, out=num, where=good)
        for radius, (left, right) in enumerate(links, start=1):
            joint = good[left] & good[right]
            if not np.any(joint):
                continue
            a, b = left[joint], right[joint]
            diff = np.abs(center[a].astype(np.float64) - center[b])
            penalty = (3 - radius) * np.exp(-np.minimum(diff, 2.0) ** 2 / 0.72)
            wa, wb = penalty * r[i, a], penalty * r[i, b]
            den[b] += wa
            den[a] += wb
            num[b] += wa * center[a]
            num[a] += wb * center[b]
        np.divide(num, den, out=out[i], where=good)
        if report:
            diff = np.abs(out[i, good].astype(np.float64) - center[good])
            eligible += diff.size
            changed += np.count_nonzero(diff)
            absolute_change += diff.sum()
    if report:
        diagnostic('intervention', 2, eligible=eligible, selected=eligible, changed=changed,
                   **mean_change(absolute_change, eligible))


def bin_medians(x, call, rows):
    medians = np.zeros(x.shape[1], dtype=np.float64)
    support = np.zeros(x.shape[1], dtype=np.int64)
    for b in range(x.shape[1]):
        rr = rows[call[rows, b]]
        support[b] = rr.size
        if rr.size:
            medians[b] = np.median(x[rr, b].astype(np.float64))
    return medians, support


def select_references(t, call, positive, supplied):
    minimum = min(8, call.shape[1])
    used = np.zeros_like(positive)
    if np.any(supplied):
        used = supplied & positive
        candidates = np.flatnonzero(used)
        evaluable, distances = [], []
        cut = {}
        removed = 0
        if candidates.size >= 5:
            profile, support = bin_medians(t, call, candidates)
            for i in candidates:
                shared = call[i] & (support > 0)
                if np.count_nonzero(shared) >= max(1, minimum):
                    distances.append(float(np.median(np.abs(t[i, shared] - profile[shared]))))
                    evaluable.append(i)
            if len(distances) >= 5:
                v = np.asarray(distances)
                median = np.median(v)
                threshold = max(0.20, median + 3.0 * np.median(np.abs(v - median)))
                flagged = np.asarray(evaluable, dtype=np.intp)[v > threshold]
                if 2 * flagged.size < candidates.size:
                    used[flagged] = False
                    removed = flagged.size
                cut = {'threshold': threshold}
        diagnostic('intervention', 0, eligible=candidates.size, selected=removed, changed=removed,
                   **stats(distances), **cut)
        return used
    row_calls = call.sum(axis=1)
    candidates = np.flatnonzero(positive & (row_calls >= max(1, minimum)))
    energy = np.empty(candidates.size, dtype=np.float64)
    for idx, i in enumerate(candidates):
        energy[idx] = np.minimum(np.abs(t[i, call[i]].astype(np.float64)), 0.75).mean()
    quiet = candidates[energy <= 0.14]
    if quiet.size >= 3 and np.count_nonzero(energy >= 0.25) >= 3:
        profile, support = bin_medians(t, call, quiet)
        bins = support >= 2
        if np.count_nonzero(bins) >= max(1, minimum) and np.abs(profile[bins]).mean() <= 0.12:
            used[quiet] = True
    size = np.count_nonzero(used)
    diagnostic('intervention', 1, eligible=candidates.size, selected=size, changed=size,
               **stats(energy), **({'threshold': 0.14} if candidates.size else {}))
    return used


class Calibration(NamedTuple):
    used: np.ndarray
    profile: np.ndarray
    gene_support: np.ndarray
    offsets: np.ndarray
    bin_support: np.ndarray
    call: np.ndarray
    x: np.ndarray
    t: np.ndarray
    r: np.ndarray


def calibrate(counts, observed, mapping, order, y, call, depth, n, supplied, links):
    positive = depth > 0
    a = np.divide(depth, n, out=np.zeros(depth.size), where=positive)
    u, _ = gene_profile(counts, observed, np.flatnonzero(positive), a)
    x = np.empty(y.shape, dtype=np.float32)
    t, r = np.empty_like(x), np.empty_like(x)
    total_profile = residuals(observed, mapping, order, u, y, call, depth, x, r)
    smooth_genome(x, call, r, links, t)
    used = select_references(t, call, positive, supplied)
    rr = np.flatnonzero(used)
    if rr.size:
        d = np.divide(depth, total_profile, out=np.zeros_like(total_profile), where=positive)
        profile, gene_support = gene_profile(counts, observed, rr, d, pilot=u)
        residuals(observed, mapping, order, profile, y, call, depth, x, r)
        offsets, bin_support = bin_medians(x, call, rr)
    else:
        profile = u
        gene_support = np.zeros(u.shape, dtype=np.int64)
        offsets = np.zeros(x.shape[1], dtype=np.float64)
        bin_support = np.zeros(x.shape[1], dtype=np.int64)
    np.subtract(x, offsets, out=x)
    np.clip(x, -3.0, 3.0, out=x)
    smooth_genome(x, call, r, links, t, report=True)
    diagnostic('baseline', 0, reference_count=rr.size, genes=profile.size)
    return Calibration(used, profile, gene_support, offsets, bin_support, call, x, t, r)


def section_rows(section_ids):
    groups = defaultdict(list)
    for i, sec in enumerate(section_ids):
        groups[sec].append(i)
    return [np.asarray(rows, dtype=np.intp) for rows in groups.values()]


def patch_features(rgb, x, y, radius):
    patch = rgb[max(0, y - radius):y + radius + 1, max(0, x - radius):x + radius + 1]
    od = -np.log((patch.astype(np.float64) + 1.0) / 256.0)
    tissue = od.mean(axis=2) >= 0.08
    count = np.count_nonzero(tissue)
    if count < max(8, (15 * tissue.size + 99) // 100):
        return None
    horizontal = tissue[:, 1:] & tissue[:, :-1]
    vertical = tissue[1:] & tissue[:-1]
    pairs = np.count_nonzero(horizontal) + np.count_nonzero(vertical)
    if pairs < 4:
        return None
    blue = od[:, :, 2]
    tex = (np.abs((blue[:, 1:] - blue[:, :-1])[horizontal]).sum()
           + np.abs((blue[1:] - blue[:-1])[vertical]).sum()) / pairs
    values = od[tissue]
    return np.concatenate((values.mean(axis=0), values.std(axis=0), [tex, count / tissue.size]))


def morphology(archive, sections, spots):
    feat = np.zeros((spots, 16), dtype=np.float32)
    eligible = np.zeros(spots, dtype=bool)
    if not bool(archive['image_available'].item()):
        return feat, eligible
    rgb = archive['image_rgb']
    if not rgb.size:
        return feat, eligible
    coords = archive['image_coordinates']
    mask = archive['image_mask'] & np.isfinite(coords).all(axis=1)
    height, width = rgb.shape[:2]
    for i in np.flatnonzero(mask):
        x, y = (math.floor(float(v) + 0.5) for v in coords[i])
        if not (0 <= x < width and 0 <= y < height):
            continue
        small = patch_features(rgb, x, y, 6)
        if small is None:
            continue
        large = patch_features(rgb, x, y, 18)
        if large is not None:
            feat[i, :8], feat[i, 8:] = small, large
            eligible[i] = True
    for section in sections:
        rows = section[eligible[section]]
        if rows.size:
            for j in range(feat.shape[1]):
                v = feat[rows, j].astype(np.float64)
                v -= np.median(v)
                scale = max(1.4826 * np.median(np.abs(v)), 0.05)
                feat[rows, j] = np.clip(v / scale, -3.0, 3.0)
    return feat, eligible


def spatial_targets(coords, valid, positive, sections):
    for section in sections:
        rows = section[valid[section]]
        if rows.size < 2:
            continue
        xy = coords[rows]
        origin = xy.min(axis=0)
        h = max(float(np.max(xy.max(axis=0) - origin)) / math.sqrt(rows.size), 1e-9)
        active = positive[rows]
        rows = rows[active]
        keys = np.floor((xy[active] - origin) / h).astype(np.int64)
        grid = defaultdict(list)
        for i, (gx, gy) in zip(rows, keys):
            pool = grid[(gx, gy)]
            if len(pool) < 16:
                pool.append(i)
        for i, (gx, gy) in zip(rows, keys):
            pool = [j for dx in (-1, 0, 1) for dy in (-1, 0, 1)
                    for j in grid.get((gx + dx, gy + dy), ()) if i != j]
            if not pool:
                continue
            neigh = np.asarray(pool, dtype=np.intp)
            delta = coords[neigh] - coords[i]
            d2 = np.einsum('ij,ij->i', delta, delta)
            order = np.lexsort((neigh, d2))[:12]
            yield i, neigh[order], d2[order] / (h * h)


def spatial_update(cal, positive, coords, spatial_mask, sections, feat, image_ok):
    t, call, r = cal.t, cal.call, cal.r
    spots, bins = call.shape
    coords = np.asarray(coords, dtype=np.float64)
    valid = spatial_mask & np.isfinite(coords).all(axis=1)
    result = t.copy()
    minimum = max(1, min(4, bins))
    row_support = call.sum(axis=1)
    cna_eligible = int(row_support.sum())
    image_eligible = int(row_support[image_ok].sum())
    spatial_selected = spatial_changed = factor_changed = total_edges = 0
    image_selected = image_changed = 0
    spatial_abs = image_abs = 0.0
    for i, neighbors, d2 in spatial_targets(coords, valid, positive, sections):
        edges = []
        for j, dsq in zip(neighbors, d2):
            shared = call[i] & call[j]
            if np.count_nonzero(shared) < minimum:
                continue
            delta = t[i, shared].astype(np.float64) - t[j, shared]
            distance = np.minimum(delta * delta, 1.0).mean()
            if distance > 0.18:
                continue
            weight = math.exp(-dsq / 2.0 - distance / 0.18)
            factor = 1.0
            if image_ok[i] and image_ok[j]:
                fd = feat[i].astype(np.float64) - feat[j]
                factor = 0.20 + 0.80 * math.exp(-float(np.mean(fd * fd)) / 2.0)
            edges.append((j, shared, weight, factor))
            factor_changed += (abs(factor - 1.0) > 1e-6)
        if not edges:
            continue
        total_edges += len(edges)
        rn, rd = np.zeros(bins), np.zeros(bins)
        use_image = any(m != 1.0 for _, _, _, m in edges)
        if use_image:
            mn, md = np.zeros(bins), np.zeros(bins)
            low, high = np.full(bins, np.inf), np.full(bins, -np.inf)
        for j, good, w, m in edges:
            signal = t[j, good].astype(np.float64)
            rn[good] += w * signal
            rd[good] += w
            if use_image:
                mn[good] += w * m * signal
                md[good] += w * m
                low[good] = np.minimum(low[good], m)
                high[good] = np.maximum(high[good], m)
        use = rd > 0.0
        base = t[i, use].astype(np.float64)
        mix = 0.50 - 0.30 * r[i, use].astype(np.float64)
        rna = (base + mix * (rn[use] / rd[use] - base)).astype(np.float32)
        result[i, use] = rna
        delta = np.abs(rna.astype(np.float64) - base)
        spatial_selected += delta.size
        spatial_changed += np.count_nonzero(delta)
        spatial_abs += delta.sum()
        if use_image:
            reweighted = use & (md > 0.0) & (low < high)
            if np.any(reweighted):
                orig = t[i, reweighted].astype(np.float64)
                lam = 0.50 - 0.30 * r[i, reweighted].astype(np.float64)
                before = result[i, reweighted].astype(np.float64)
                updated = (orig + lam * (mn[reweighted] / md[reweighted] - orig)).astype(np.float32)
                result[i, reweighted] = updated
                delta = np.abs(updated.astype(np.float64) - before)
                image_selected += delta.size
                image_changed += np.count_nonzero(delta > 1e-6)
                image_abs += delta.sum()
    diagnostic('branch_coverage', 4, selected=factor_changed, eligible=total_edges)
    diagnostic('branch_coverage', 5, selected=np.count_nonzero(image_ok), eligible=spots)
    diagnostic('intervention', 3, eligible=cna_eligible, selected=spatial_selected, changed=spatial_changed,
               **mean_change(spatial_abs, cna_eligible))
    diagnostic('intervention', 4, eligible=image_eligible, selected=image_selected, changed=image_changed,
               **mean_change(image_abs, image_eligible))
    return result


PARTITION_GAIN = 0.001
ROUTE_MARGIN = 0.001


def partition_axes(groups):
    sizes = [(b.size + 3) // 4 for b in groups]
    quota = [0] * len(sizes)
    remaining = 96
    for level in range(max(sizes, default=0)):
        for c, n in enumerate(sizes):
            if remaining and n > level:
                quota[c] += 1
                remaining -= 1
        if not remaining:
            break
    side, loads = [0] * len(sizes), [0, 0]
    for c in sorted(range(len(sizes)), key=lambda i: (-quota[i], i)):
        side[c] = int(loads[1] < loads[0])
        loads[side[c]] += quota[c]
    runs, folds = [], ([], [])
    for c, (bins, n, q) in enumerate(zip(groups, sizes, quota)):
        for j in range(q):
            start = 4 * ((2 * j + 1) * n // (2 * q))
            folds[side[c]].append(len(runs))
            runs.append(bins[start:start + 4])
    return runs, tuple(np.array(f, dtype=np.intp) for f in folds)


def batches(rows):
    for start in range(0, rows.size, ROWS):
        sl = slice(start, min(start + ROWS, rows.size))
        yield sl, rows[sl]


def run_features(cal, rows, runs):
    x = np.zeros((rows.size, len(runs)), dtype=np.float32)
    m = np.zeros(x.shape, dtype=bool)
    for j, bins in enumerate(runs):
        for sl, rr in batches(rows):
            ix = np.ix_(rr, bins)
            good = cal.call[ix]
            n = good.sum(axis=1)
            m[sl, j] = n > 0
            s = cal.t[ix].sum(axis=1, where=good, dtype=np.float64)
            np.divide(s, n, out=x[sl, j], where=n > 0)
    return x, m


def pooled(x, m, rows, cols, moments=False):
    n = np.zeros(cols.size, dtype=np.int64)
    total = np.zeros(cols.size)
    sq = np.zeros_like(total)
    for _, rr in batches(rows):
        ix = np.ix_(rr, cols)
        a, good = x[ix].astype(np.float64), m[ix]
        n += good.sum(axis=0)
        total += a.sum(axis=0, where=good)
        if moments:
            sq += (a * a).sum(axis=0, where=good)
    mu = np.divide(total, n, out=np.full_like(total, np.nan), where=n >= 2)
    if moments:
        return mu, np.divide(sq, n, out=np.zeros_like(sq), where=n > 0) - mu * mu, n
    return mu


def run_support(cols, n):
    return (cols.size > 0) & (n >= min(2, cols.size))


def pooled_routes(x, m, rows, cols, pair):
    route = np.full(rows.size, -1, dtype=np.int8)
    margin = np.full(rows.size, np.nan)
    active = cols[np.isfinite(pair[:, cols]).all(axis=0)]
    for sl, rr in batches(rows):
        ix = np.ix_(rr, active)
        a, good = x[ix], m[ix]
        n = good.sum(axis=1)
        diff = ((a - pair[0, active])**2 - (a - pair[1, active])**2).sum(axis=1, where=good)
        valid = run_support(cols, n)
        route[sl] = np.where(valid, diff > 0.0, -1)
        np.divide(np.abs(diff), n, out=margin[sl], where=valid)
    return route, margin


def pooled_children(x, m, rows, disc, held):
    if rows.size < 6 or not disc.size:
        return None
    mu, var, n = pooled(x, m, rows, disc, moments=True)
    for j in np.argsort(-np.where(n >= 6, var, -np.inf), kind='stable'):
        if n[j] < 6 or var[j] <= 0.0:
            return None
        h = disc[j]
        seen = rows[m[rows, h]]
        upper = x[seen, h] > mu[j]
        members = (seen[~upper], seen[upper])
        if min(a.size for a in members) >= 3:
            break
    else:
        return None
    pair = np.full((2, x.shape[1]), np.nan)
    previous = None
    for iteration in range(9):
        for z in range(2):
            pair[z, disc] = pooled(x, m, members[z], disc)
        if iteration == 8:
            break
        route, _ = pooled_routes(x, m, rows, disc, pair)
        if previous is not None and np.array_equal(route, previous):
            break
        previous = route
        members = (rows[route == 0], rows[route == 1])
        if min(a.size for a in members) < 3:
            return None
    for z in range(2):
        pair[z, held] = pooled(x, m, members[z], held)
    return members, pair


def pooled_gain(x, m, rows, cols, parent, pair=None, route=None):
    gain, null_gain = np.full(rows.size, np.nan), np.full(rows.size, np.nan)
    active = cols[np.isfinite(parent[cols])]
    if pair is not None:
        active = active[np.isfinite(pair[:, active]).all(axis=0)]
    for sl, rr in batches(rows):
        ix = np.ix_(rr, active)
        a, good = x[ix].astype(np.float64), m[ix]
        n = good.sum(axis=1)
        valid = run_support(cols, n)
        base = (a - parent[active])**2
        alt = base
        if pair is not None:
            r = route[sl]
            valid &= r >= 0
            alt = (a - pair[np.maximum(r, 0)[:, None], active])**2
            np.divide((base - alt).sum(axis=1, where=good), n, out=gain[sl], where=valid)
        np.divide((a * a - alt).sum(axis=1, where=good), n, out=null_gain[sl], where=valid)
    return gain, null_gain


def pair_orientation(a, b):
    good = np.isfinite(a).all(axis=0) & np.isfinite(b).all(axis=0)
    if np.count_nonzero(good) < 2:
        return None
    a, b = a[:, good], b[:, good]
    same, swapped = ((a - b)**2).sum(), ((a - b[::-1])**2).sum()
    return None if abs(same - swapped) <= 1e-12 else int(swapped < same)


def pooled_amplitude(x, m, rows, centers):
    numerator, denominator = np.zeros(rows.size), np.zeros(rows.size)
    valid = np.ones(rows.size, dtype=bool)
    for center in centers:
        cols = np.flatnonzero(np.isfinite(center))
        p = center[cols]
        for sl, rr in batches(rows):
            ix = np.ix_(rr, cols)
            good = m[ix]
            d = np.where(good, p * p, 0.0).sum(axis=1)
            valid[sl] &= d > 0.0
            numerator[sl] += (x[ix] * p).sum(axis=1, where=good)
            denominator[sl] += d
    amp = np.divide(numerator, denominator, out=np.full_like(numerator, np.nan), where=valid)
    return np.clip(amp, 0.0, 1.0)


def infer_pooled_clones(cal, positive, groups):
    rows = np.flatnonzero(positive & ~cal.used)
    labels = np.full(positive.size, -1, dtype=np.int32)
    attenuation = np.full(positive.size, np.nan)
    gain_sum, gain_count = np.zeros(rows.size), np.zeros(rows.size, dtype=np.int16)
    root_reach = np.zeros(rows.size, dtype=bool)
    k = 0
    if rows.size:
        runs, chrom = partition_axes(groups)
        x, m = run_features(cal, rows, runs)
        cols = np.arange(len(runs), dtype=np.intp)
        local = np.arange(rows.size, dtype=np.intp)
        spots = (local[::2], local[1::2])
        frontier = [(tuple(spots[1 - i % 2] for i in range(4)), spots, None)]
        leaves = 1
        for depth in range(5):
            following = []
            for train, valid, centers in frontier:
                if not any(v.size for v in valid):
                    continue
                attempt = depth < 4 and leaves < 12 and all(c.size for c in chrom)
                split_ok, root_ok = attempt, depth == 0
                trials, votes, parents = [], [], []
                root_good = [np.ones(v.size, dtype=bool) for v in valid]
                root_sum = [np.zeros(v.size) for v in valid]
                if attempt or depth == 0:
                    for i in range(4):
                        f, c = i % 2, i // 2
                        v, disc, held = valid[f], chrom[c], chrom[1 - c]
                        parent = pooled(x, m, train[i], cols)
                        parents.append(parent)
                        if depth == 0:
                            _, null = pooled_gain(x, m, v, held, parent)
                            use = np.isfinite(null)
                            root_reach[v[use]] = True
                            root_good[f] &= use
                            root_sum[f] += np.where(use, null, 0.0)
                            root_ok &= np.count_nonzero(use) >= 3 and null[use].mean() > PARTITION_GAIN
                        trial = pooled_children(x, m, train[i], disc, held) if attempt else None
                        trials.append(trial)
                        if trial is None:
                            split_ok = False
                            votes.append(np.full(v.size, -1, dtype=np.int8))
                            continue
                        pair = trial[1]
                        r, margin = pooled_routes(x, m, v, disc, pair)
                        gain, null = pooled_gain(x, m, v, held, parent, pair, r)
                        use = np.isfinite(gain)
                        gain_sum[v[use]] += gain[use]
                        gain_count[v[use]] += 1
                        votes.append(np.where(use & (margin >= ROUTE_MARGIN), r, -1))
                        split_ok &= np.count_nonzero(use) >= 3 and gain[use].mean() > PARTITION_GAIN
                        if depth == 0:
                            for z in range(2):
                                member = use & (r == z)
                                split_ok &= np.any(member) and null[member].mean() > 0.0
                if split_ok:
                    p = [trial[1] for trial in trials]
                    b, c, d = pair_orientation(p[0], p[1]), pair_orientation(p[0], p[2]), pair_orientation(p[1], p[3])
                    if b is not None and c is not None and d is not None:
                        flips = (0, b, c, b ^ d)
                        consensus = []
                        for f in range(2):
                            a, e = votes[f], votes[f + 2]
                            u, w = a ^ flips[f], e ^ flips[f + 2]
                            consensus.append(np.where((a >= 0) & (e >= 0) & (u == w), u, -1))
                        if all(np.count_nonzero(v == z) >= 2 for v in consensus for z in range(2)):
                            for z in range(2):
                                ix = [z ^ flip for flip in flips]
                                following.append((tuple(t[0][a] for t, a in zip(trials, ix)),
                                                  tuple(v[w == z] for v, w in zip(valid, consensus)),
                                                  tuple(t[1][a] for t, a in zip(trials, ix))))
                            leaves += 1
                            continue
                if depth == 0:
                    if not root_ok:
                        continue
                    valid = tuple(v[g & (s > 0.0)] for v, g, s in zip(valid, root_good, root_sum))
                    centers = parents
                made = False
                for f, v in enumerate(valid):
                    amp = pooled_amplitude(x, m, v, (centers[f], centers[f + 2]))
                    keep = np.isfinite(amp)
                    rr = rows[v[keep]]
                    if rr.size:
                        made = True
                        labels[rr], attenuation[rr] = k, amp[keep]
                k += int(made)
            frontier = following
            if not frontier:
                break
    reach = gain_count > 0
    assigned_count = np.count_nonzero(labels >= 0)
    diagnostic('branch_coverage', 20, selected=np.count_nonzero(reach), eligible=rows.size)
    diagnostic('branch_coverage', 21, selected=np.count_nonzero(attenuation >= 0.85), eligible=rows.size,
               reference_depth=np.count_nonzero(cal.used))
    diagnostic('branch_coverage', 22, selected=np.count_nonzero(root_reach), eligible=rows.size)
    diagnostic('intervention', 20, selected=assigned_count, changed=assigned_count, eligible=rows.size,
               threshold=PARTITION_GAIN, **stats(gain_sum[reach] / gain_count[reach]))
    return labels, attenuation, k


def seed_order(t, call, rows, adjacent):
    left, right = adjacent
    if not left.size:
        return np.empty(0, dtype=np.intp)
    seeds, energies = [], []
    for i in range(0, rows.size, ROWS):
        rr = rows[i:i + ROWS]
        l, r = t[np.ix_(rr, left)], t[np.ix_(rr, right)]
        signs = ((l >= 0.18) & (r >= 0.18)) | ((l <= -0.18) & (r <= -0.18))
        for row in rr[signs.any(axis=1)]:
            v = t[row, call[row]].astype(np.float64)
            seeds.append(row)
            energies.append(np.minimum(v * v, 1.0).mean())
    return np.asarray(seeds, dtype=np.intp)[np.argsort(-np.asarray(energies), kind='stable')]


def prototype_fit(t, r, rows, row_calls, prototype):
    gain = np.full(t.shape[0], -np.inf)
    attenuation = np.full(t.shape[0], np.nan)
    cols = np.flatnonzero(np.isfinite(prototype))
    minimum = max(1, min(4, t.shape[1]))
    if cols.size < minimum:
        return gain, attenuation
    p = prototype[cols].astype(np.float64)
    p_sq = p * p
    for i in range(0, rows.size, ROWS):
        rr = rows[i:i + ROWS]
        ix = np.ix_(rr, cols)
        v = t[ix].astype(np.float64)
        good = np.isfinite(v)
        overlap = good.sum(axis=1)
        v[~good] = 0.0
        w = r[ix].astype(np.float64)  # zero where the target has no call
        normalizer = w.sum(axis=1)
        denom = np.einsum('ij,j->i', w, p_sq)
        use = (overlap >= minimum) & (5 * overlap >= 3 * row_calls[rr]) & (denom > 0.0)
        if not np.any(use):
            continue
        dot = np.einsum('ij,ij,j->i', w, v, p)
        f = np.divide(dot, denom, out=np.zeros_like(dot), where=use)
        np.clip(f, 0.35, 1.0, out=f)
        resid = f[:, None] * p[None, :]
        resid -= v
        loss = np.einsum('ij,ij,ij->i', w, resid, resid)
        null = np.einsum('ij,ij,ij->i', w, v, v)
        d = np.divide(loss, normalizer, out=np.full_like(loss, np.inf), where=use)
        reduction = np.divide(null - loss, normalizer, out=np.full_like(loss, -np.inf), where=use)
        ok = use & (f >= 0.65) & (d <= 0.09) & (reduction >= 0.025)
        gain[rr[ok]] = reduction[ok]
        attenuation[rr[ok]] = f[ok]
    return gain, attenuation


def blank_ranking(spots):
    return (np.full(spots, -np.inf), np.full(spots, -np.inf),
            np.full(spots, -1, dtype=np.int32), np.full(spots, np.nan))


def add_fit(ranking, reduction, attenuation, label):
    best, second, winner, f_best = ranking
    wins = reduction > best
    return (np.where(wins, reduction, best), np.where(wins, best, np.maximum(second, reduction)),
            np.where(wins, np.int32(label), winner), np.where(wins, attenuation, f_best))


def assigned(ranking):
    best, second, winner, f_best = ranking
    finite = np.isfinite(best)
    margin = np.subtract(best, second, out=np.zeros_like(best), where=finite)
    keep = finite & (margin >= 0.012)
    return np.where(keep, winner, np.int32(-1)), np.where(keep, f_best, np.nan)


def rerank(t, r, rows, row_calls, prototypes):
    ranking = blank_ranking(t.shape[0])
    for k, prototype in enumerate(prototypes):
        gain, f = prototype_fit(t, r, rows, row_calls, prototype)
        ranking = add_fit(ranking, gain, f, k)
    return assigned(ranking)


def refit_prototypes(t, call, labels, attenuation, n_prototypes):
    result = []
    for k in range(n_prototypes):
        members = np.flatnonzero(labels == k)
        if members.size < 4:
            continue
        updated = np.full(t.shape[1], np.nan, dtype=np.float32)
        # The previous prototype mask does not constrain newly supported bins.
        for b in range(t.shape[1]):
            rows = members[call[members, b]]
            if rows.size >= 2:
                val = np.median(t[rows, b].astype(np.float64) / attenuation[rows])
                updated[b] = np.clip(val, -3.0, 3.0)
        result.append(updated)
    return result


def infer_clones(cal, positive, adjacent):
    t, call, r = cal.t, cal.call, cal.r
    row_calls = call.sum(axis=1)
    rows = np.flatnonzero(positive & ~cal.used)
    seeds = seed_order(t, call, rows, adjacent)
    ranking = blank_ranking(t.shape[0])
    labels, attenuation = assigned(ranking)
    prototypes = []
    trials = 0
    for seed in seeds:
        if trials >= 48 or len(prototypes) >= 12:
            break
        if labels[seed] >= 0:
            continue
        trials += 1
        k = len(prototypes)
        gain, f = prototype_fit(t, r, rows, row_calls, t[seed])
        trial = add_fit(ranking, gain, f, k)
        proposed, proposed_f = assigned(trial)
        if np.count_nonzero((labels == -1) & (proposed == k)) >= 4:
            prototypes.append(t[seed].copy())
            ranking, labels, attenuation = trial, proposed, proposed_f
    accepted = len(prototypes)
    for _ in range(2):
        prototypes = refit_prototypes(t, call, labels, attenuation, len(prototypes))
        labels, attenuation = rerank(t, r, rows, row_calls, prototypes)
    while prototypes:
        counts = np.bincount(labels[labels >= 0], minlength=len(prototypes))
        if np.all(counts >= 4):
            break
        prototypes = [p for p, size in zip(prototypes, counts) if size >= 4]
        labels, attenuation = rerank(t, r, rows, row_calls, prototypes)
    n_assigned = np.count_nonzero(labels >= 0)
    diagnostic('branch_coverage', 6, selected=seeds.size, eligible=rows.size)
    diagnostic('branch_coverage', 7, selected=accepted, eligible=trials)
    diagnostic('branch_coverage', 8, selected=len(prototypes), eligible=accepted)
    diagnostic('intervention', 6, eligible=rows.size, selected=n_assigned, changed=n_assigned)
    return labels, attenuation, len(prototypes)


def clone_bin_evidence(cal, labels, attenuation, k):
    values = np.full((k, cal.call.shape[1]), np.nan)
    errors = np.full_like(values, np.nan)
    ref_bins = np.flatnonzero(cal.bin_support >= 2)
    for clone in range(k):
        pure = np.flatnonzero((labels == clone) & (attenuation >= 0.85))
        if pure.size < 3:
            continue
        for b in ref_bins:
            rows = pure[cal.call[pure, b]]
            if rows.size >= 3:
                samples = cal.x[rows, b].astype(np.float64)
                center = np.median(samples)
                values[clone, b] = center
                errors[clone, b] = 1.4826 * np.median(np.abs(samples - center)) / math.sqrt(min(rows.size, 12))
    return values, errors


def transition_tables():
    states = np.arange(1, 9, dtype=np.float64)
    base = -1.25 * np.abs(states[None, :] - states[:, None])
    base -= np.logaddexp.reduce(base, axis=1, keepdims=True)
    legal = 2 * states <= 8
    doubled = np.full_like(base, -np.inf)
    logw = -1.25 * np.abs(states[None, :] - 2.0 * states[legal, None])
    doubled[legal] = logw - np.logaddexp.reduce(logw, axis=1, keepdims=True)
    root0, root_a = base[1], doubled[1]
    return (base, doubled, legal, root0, root_a, np.logaddexp.reduce(root0[legal]),
            np.log2(states / 2.0), np.log2(states / 4.0))


def run_likelihoods(v, s, good, lattice):
    base, doubled, legal, root0, root_a, terminal_norm, loc2, loc4 = lattice
    k = v.size
    a0, a4 = np.zeros((k, 8)), np.zeros((k, 8))
    ak = np.full((k, 8), -np.inf)
    ak[:, legal] = 0.0
    c = math.lgamma(2.5) - math.lgamma(2.0) - 0.5 * math.log(4.0 * math.pi)
    v, s = v[good, None], s[good, None]
    common = c - np.log(s)
    e2 = common - 2.5 * np.log1p(((v - loc2) / s) ** 2 / 4.0)
    e4 = common - 2.5 * np.log1p(((v - loc4) / s) ** 2 / 4.0)
    a0[good] = np.logaddexp.reduce(base[None, :, :] + e2[:, None, :], axis=2)
    a4[good] = np.logaddexp.reduce(base[None, :, :] + e4[:, None, :], axis=2)
    ak[good] = np.logaddexp.reduce(doubled[None, :, :] + e4[:, None, :], axis=2)
    prefix, suffix = np.zeros((k + 1, 8)), np.zeros((k + 1, 8))
    np.cumsum(a0, axis=0, out=prefix[1:])
    np.cumsum(a0[::-1], axis=0, out=suffix[k - 1::-1])
    likelihoods = np.empty(k + 2, dtype=np.float64)
    likelihoods[0] = np.logaddexp.reduce(root0 + prefix[-1])
    likelihoods[1] = np.logaddexp.reduce(root_a + a4.sum(axis=0))
    likelihoods[2:] = (np.logaddexp.reduce(root0[None, :] + prefix[:-1] + suffix[1:] + ak, axis=1)
                       - terminal_norm)
    return likelihoods


def grouped_log_odds(log_mass, clone):
    target = clone + 2
    other = np.ones(log_mass.size, dtype=bool)
    other[[1, target]] = False
    return float(np.logaddexp(log_mass[1], log_mass[target]) - np.logaddexp.reduce(log_mass[other]))


def score_history(cal, labels, attenuation, k, groups):
    probabilities = np.full(k, np.nan, dtype=np.float64)
    fitted = guarded = changed = usable_pairs = eligible_pairs = 0
    joint_runs = common_bins = eligible_joint = eligible_common = 0
    pair_count = k * (k - 1) // 2
    shifts = []
    absolute_change = 0.0
    if k and np.count_nonzero(cal.used) >= 3:
        values, errors = clone_bin_evidence(cal, labels, attenuation, k)
        support = np.zeros((len(groups), k), dtype=np.int64)
        by_chr = np.zeros((len(groups), k + 2), dtype=np.float64)
        lattice = transition_tables()
        for c, bins in enumerate(groups):
            retained = 0
            for start in range(0, bins.size, 4):
                run = bins[start:start + 4]
                vv, ss = values[:, run], errors[:, run]
                available = np.isfinite(vv)
                good = available.sum(axis=1) >= (run.size + 1) // 2
                eligible_pairs += k
                eligible_joint += pair_count
                eligible_common += pair_count * run.size
                n_good = np.count_nonzero(good)
                joint_runs += n_good * (n_good - 1) // 2
                bin_n = available.sum(axis=0)
                common_bins += int(np.sum(bin_n * (bin_n - 1) // 2))
                if not n_good:
                    continue
                s, v = np.ones(k), np.zeros(k)
                for clone in np.flatnonzero(good):
                    v[clone] = np.median(vv[clone, available[clone]])
                    s[clone] = 0.12 + np.median(ss[clone, available[clone]])
                support[c] += good
                usable_pairs += n_good
                by_chr[c] += run_likelihoods(v, s, good, lattice)
                retained += 1
            by_chr[c] /= max(1.0, retained / 2.0)
        prior = np.log(np.r_[0.50, 0.25, np.full(k, 0.25 / k)])
        total = by_chr.sum(axis=0)
        log_mass = prior + total
        for clone in range(k):
            informative = np.flatnonzero(support[:, clone] > 0)
            if informative.size < 2 or support[:, clone].sum() < 4:
                continue
            fitted += 1
            prior_odds = grouped_log_odds(prior, clone)
            odds = grouped_log_odds(log_mass, clone)
            delta = odds - prior_odds
            shifts.append(abs(delta))
            proposed = float(expit(odds))
            stable = abs(delta) >= math.log(3.0)
            if stable:
                for c in informative:
                    deletion = grouped_log_odds(prior + (total - by_chr[c]), clone) - prior_odds
                    if np.sign(deletion) != np.sign(delta):
                        stable = False
                        break
            if stable:
                probabilities[clone] = proposed
            else:
                probabilities[clone] = 0.5
                guarded += 1
                diff = abs(proposed - 0.5)
                changed += diff != 0.0
                absolute_change += diff
    diagnostic('branch_coverage', 9, selected=fitted, eligible=k)
    diagnostic('branch_coverage', 10, selected=usable_pairs, eligible=eligible_pairs)
    diagnostic('branch_coverage', 23, selected=joint_runs, eligible=eligible_joint)
    diagnostic('branch_coverage', 24, selected=common_bins, eligible=eligible_common)
    fields = stats(shifts)
    if fitted:
        fields.update(threshold=math.log(3.0), **mean_change(absolute_change, fitted))
    diagnostic('intervention', 9, eligible=fitted, selected=guarded, changed=changed, **fields)
    return probabilities


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    with np.load(args.input, allow_pickle=False) as archive:
        counts, observed = archive['counts'], archive['count_mask']
        mapping = archive['gene_to_bin'].astype(np.intp, copy=False)
        n_bins = len(archive['bin_ids'])
        groups = chromosome_axes(archive['bin_chromosomes'])
        order = np.argsort(archive['gene_ids'], kind='stable')
        adjacent = chromosome_links(groups, 1)
        links = (adjacent, chromosome_links(groups, 2))
        y, call, depth, n = aggregate(counts, observed, mapping, n_bins)
        cal = calibrate(counts, observed, mapping, order, y, call, depth, n,
                        archive['reference_mask'], links)
        del counts, observed, y, n, mapping, order
        positive = depth > 0
        labels, attenuation, k = infer_pooled_clones(cal, positive, groups)
        scores = score_history(cal, labels, attenuation, k, groups)
        sections = section_rows(archive['section_ids'])
        feat, image_ok = morphology(archive, sections, positive.size)
        spatial_valid = archive.get('spatial_valid_mask')
        if spatial_valid is None:
            spatial_valid = np.ones(positive.shape, dtype=bool)
        result = spatial_update(cal, positive, archive['coordinates'], spatial_valid, sections, feat, image_ok)
    with open(args.output, 'wb') as output:
        np.savez_compressed(output, relative_cna=result, callable_mask=cal.call,
                            clone_labels=labels, normal_reference_mask=cal.used,
                            wgd_clone_ids=np.arange(k, dtype=np.int32), wgd_score=scores)


if __name__ == '__main__':
    main()
