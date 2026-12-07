import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

import argparse
import json
import warnings
import numpy as np
from scipy.spatial import cKDTree
from scipy.special import logsumexp, expit


I64MAX = np.iinfo(np.int64).max
LN2SQ = np.log(2.0) ** 2


def diagnostic(mechanism_id, selected, eligible, changed, mean_change=0.0):
    record = dict(stage='intervention', mechanism_id=int(mechanism_id),
                  selected=int(selected), eligible=int(eligible), changed=int(changed),
                  mean_absolute_change=float(mean_change))
    print('[bioalgo-diagnostic] ' + json.dumps(record, allow_nan=False), flush=True)


def checked_sum_rows(values, mask):
    """Masked nonnegative integer row sums, with overflow checked before addition."""
    if values.size == 0:
        return np.zeros(values.shape[0], dtype=np.int64)
    if values.dtype.kind == 'u' and np.any(values[mask] > I64MAX):
        raise OverflowError('observed count exceeds int64')
    x = np.where(mask, values, 0)
    if np.any(x < 0):
        raise ValueError('observed counts must be nonnegative')
    x = x.astype(np.int64, copy=False)
    vmax = int(x.max(initial=0))
    if vmax <= I64MAX // max(1, x.shape[1]):
        return np.sum(x, axis=1, dtype=np.int64)
    total = np.zeros(x.shape[0], dtype=np.int64)
    for j in range(x.shape[1]):
        if np.any(x[:, j] > I64MAX - total):
            raise OverflowError('observed count sum exceeds int64')
        total += x[:, j]
    return total


def depths(counts, mask):
    s, g = counts.shape
    depth = np.zeros(s, dtype=np.int64)
    assays = np.zeros(s, dtype=np.int64)
    for lo in range(0, s, 512):
        hi = min(s, lo + 512)
        for gl in range(0, g, 256):
            gh = min(g, gl + 256)
            m = mask[lo:hi, gl:gh]
            v = checked_sum_rows(counts[lo:hi, gl:gh], m)
            if np.any(v > I64MAX - depth[lo:hi]):
                raise OverflowError('spot depth exceeds int64')
            depth[lo:hi] += v
            assays[lo:hi] += np.sum(m, axis=1, dtype=np.int64)
    valid = (depth > 0) & (assays > 0)
    d = np.ones(s, dtype=np.float64)
    d[valid] = depth[valid] / assays[valid]
    return valid, d


def bin_gene_order(mapping, gene_ids, b):
    if len(mapping) != len(gene_ids):
        raise ValueError('gene axes disagree')
    if len(mapping) and (np.any(mapping < 0) or np.any(mapping >= b)):
        raise ValueError('gene_to_bin out of range')
    # IDs are opaque; they only give a permutation-invariant reduction order.
    order = np.lexsort((gene_ids, mapping))
    cuts = np.searchsorted(mapping[order], np.arange(b + 1))
    return order, cuts


def calibration(counts, mask, valid, d, used, order, cuts, b, variance):
    """Shared gene calibration and early aggregation; all later arrays are bin-sized."""
    s, _ = counts.shape
    t = np.zeros((s, b), dtype=np.int64)
    exposure = np.zeros((s, b), dtype=np.float32)
    n = np.zeros((s, b), dtype=np.uint8)
    q = np.ones(counts.shape[1], dtype=np.float64)
    support = np.zeros(counts.shape[1], dtype=bool)
    reference = used & valid
    for bi in range(b):
        genes = order[cuts[bi]:cuts[bi + 1]]
        if len(genes) > 255:
            raise ValueError('host bin has more than 255 genes')
        if not len(genes):
            continue
        total_all = np.zeros(len(genes), dtype=np.float64)
        total_ref = np.zeros(len(genes), dtype=np.float64)
        num_all = np.zeros(len(genes), dtype=np.int64)
        num_ref = np.zeros(len(genes), dtype=np.int64)
        for lo in range(0, s, 1024):
            hi = min(s, lo + 1024)
            m = mask[lo:hi, genes]
            v = counts[lo:hi, genes]
            # Counts were validated by depths(); missing values never contribute.
            a = m & valid[lo:hi, None]
            r = m & reference[lo:hi, None]
            normalized = np.where(a, v, 0).astype(np.float64)
            normalized /= d[lo:hi, None]
            total_all += np.sum(normalized, axis=0, dtype=np.float64)
            total_ref += np.sum(np.where(r, normalized, 0.0), axis=0, dtype=np.float64)
            num_all += np.sum(a, axis=0, dtype=np.int64)
            num_ref += np.sum(r, axis=0, dtype=np.int64)
        support[genes] = num_ref > 0
        q[genes] = np.where(num_ref > 0, (1.0 + total_ref) / (1.0 + num_ref),
                            (1.0 + total_all) / (1.0 + num_all))
        for lo in range(0, s, 1024):
            hi = min(s, lo + 1024)
            m = mask[lo:hi, genes]
            t[lo:hi, bi] = checked_sum_rows(counts[lo:hi, genes], m)
            n[lo:hi, bi] = np.sum(m, axis=1, dtype=np.uint8)
            exposure[lo:hi, bi] = np.asarray(m @ q[genes], dtype=np.float32)
    callable_mask = (n > 0) & valid[:, None]
    del n
    # Reuse the int64 allocation as float64 variance after consuming each row.
    var = t.view(np.float64) if variance else None
    for i in range(s):
        c = callable_mask[i]
        if not np.any(c):
            exposure[i, :] = np.nan
            if variance:
                var[i, :] = 0.0
            continue
        raw_t = t[i, c].astype(np.float64)
        raw_e = exposure[i, c].astype(np.float64)
        r = np.log2((raw_t / d[i] + 0.5) / (raw_e + 0.5))
        r -= np.median(r)
        exposure[i, :] = np.nan
        exposure[i, c] = r
        if variance:
            v = (1.0 / (raw_t + 0.5) + 1.0 / (d[i] * raw_e + 0.5)) / LN2SQ
            var[i, :] = 0.0
            var[i, c] = v
    if not variance:
        del t
    return exposure, var, callable_mask, q, support


def genomic_window(r, var, callable_mask, chromosomes):
    s, b = r.shape
    result = np.full((s, b), np.nan, dtype=np.float32)
    changed = 0
    abs_change = 0.0
    smoothing_changed = 0
    smoothing_abs_change = 0.0
    for bi in range(b):
        for lo in range(0, s, 2048):
            hi = min(s, lo + 2048)
            target = callable_mask[lo:hi, bi]
            denom = np.zeros(hi - lo, dtype=np.float64)
            numer = np.zeros(hi - lo, dtype=np.float64)
            vv = np.zeros(hi - lo, dtype=np.float64) if var is not None else None
            for bj in range(max(0, bi - 2), min(b, bi + 3)):
                if chromosomes[bj] != chromosomes[bi]:
                    continue
                w = 3 - abs(bj - bi)
                m = callable_mask[lo:hi, bj]
                denom += w * m
                numer += w * np.where(m, r[lo:hi, bj], 0.0)
                if vv is not None:
                    vv += w * w * np.where(m, var[lo:hi, bj], 0.0)
            ix = np.flatnonzero(target)
            if ix.size:
                g = numer[ix] / denom[ix]
                if vv is not None:
                    original = r[lo + ix, bi].astype(np.float64)
                    smoothing_changed += int(np.count_nonzero(g != original))
                    smoothing_abs_change += float(np.sum(np.abs(g - original)))
                    z = g * (0.25 / (0.25 + vv[ix] / (denom[ix] ** 2)))
                    changed += int(np.count_nonzero(z != g))
                    abs_change += float(np.sum(np.abs(z - g)))
                else:
                    z = g
                result[lo + ix, bi] = z
    if var is not None:
        eligible = int(np.count_nonzero(callable_mask))
        diagnostic(2, eligible, eligible, changed, abs_change / eligible if eligible else 0.0)
        diagnostic(7, eligible, eligible, smoothing_changed,
                   smoothing_abs_change / eligible if eligible else 0.0)
    return result


def has_run(values, mask, chromosomes):
    if len(values) < 3:
        return False
    pos = mask & (values > 0.25)
    neg = mask & (values < -0.25)
    same = (chromosomes[:-2] == chromosomes[1:-1]) & (chromosomes[1:-1] == chromosomes[2:])
    return bool(np.any(same & ((pos[:-2] & pos[1:-1] & pos[2:]) |
                               (neg[:-2] & neg[1:-1] & neg[2:]))))


def features(x, callable_mask, valid):
    s, b = x.shape
    l = min(64, b)
    f = np.full((s, l), np.nan, dtype=np.float64)
    if not l:
        return f, np.zeros(s, dtype=bool)
    width, rem = divmod(b, l)
    start = 0
    for j in range(l):
        stop = start + width + (j < rem)
        for lo in range(0, s, 1024):
            hi = min(s, lo + 1024)
            m = callable_mask[lo:hi, start:stop]
            count = np.sum(m, axis=1)
            sums = np.sum(np.where(m, x[lo:hi, start:stop], 0.0), axis=1, dtype=np.float64)
            good = count > 0
            f[lo:hi, j][good] = sums[good] / count[good]
        start = stop
    return f, valid & (np.sum(np.isfinite(f), axis=1) >= (3 * l + 3) // 4)


def cluster_fit(f, rows, k):
    """Masked k-means, deterministic input-index and lower-center tie breaks."""
    if k < 1 or len(rows) < k:
        return None
    observed = np.isfinite(f[rows])
    a = np.where(observed, f[rows], 0.0)
    mf = observed.astype(np.float64)
    denom = np.sum(mf, axis=1)
    norms = np.sum(a * a, axis=1)
    centers = np.zeros((k, f.shape[1]), dtype=np.float64)
    chosen = np.zeros(len(rows), dtype=bool)
    centers[0] = a[0]
    chosen[0] = True
    closest = np.full(len(rows), np.inf)
    for j in range(1, k):
        c = centers[j - 1]
        distance = (norms - 2.0 * (a @ c) + mf @ (c * c)) / denom
        closest = np.minimum(closest, np.maximum(distance, 0.0))
        closest[chosen] = -1.0
        pick = int(np.argmax(closest))
        chosen[pick] = True
        centers[j] = a[pick]
    previous = None
    labels = None
    for _ in range(20):
        dist = (norms[:, None] - 2.0 * (a @ centers.T) + mf @ (centers * centers).T) / denom[:, None]
        labels = np.argmin(dist, axis=1)
        sizes = np.bincount(labels, minlength=k)
        if np.any(sizes == 0):
            return None
        membership = np.zeros((len(rows), k), dtype=np.float64)
        membership[np.arange(len(rows)), labels] = 1.0
        sums = membership.T @ a
        counts = membership.T @ mf
        centers = np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)
        if previous is not None and np.array_equal(labels, previous):
            break
        previous = labels.copy()
    if np.any(np.bincount(labels, minlength=k) < 5):
        return None
    resid = np.where(observed, a - centers[labels], 0.0)
    sse = float(np.sum(resid * resid, dtype=np.float64))
    nf = int(np.sum(observed))
    criterion = nf * np.log(max(sse / nf, 1e-4)) + k * (f.shape[1] + 1) * np.log(max(nf, 2))
    return labels, centers, criterion


def profile_median(x, callable_mask, rows, min_support, need_variance=False):
    b = x.shape[1]
    med = np.full(b, np.nan, dtype=np.float64)
    var = np.full(b, np.nan, dtype=np.float64)
    counts = np.zeros(b, dtype=np.int64)
    if not len(rows):
        return med, var, counts
    chunk = max(1, min(256, 1000000 // len(rows)))
    for lo in range(0, b, chunk):
        hi = min(b, lo + chunk)
        m = callable_mask[rows, lo:hi]
        counts[lo:hi] = np.sum(m, axis=0)
        a = np.where(m, x[rows, lo:hi], np.nan).astype(np.float64)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            v = np.nanmedian(a, axis=0)
            if need_variance:
                mad = np.nanmedian(np.abs(a - v), axis=0)
        good = counts[lo:hi] >= min_support
        med[lo:hi][good] = v[good]
        if need_variance:
            var[lo:hi][good] = np.maximum(0.01, (1.4826 * mad[good]) ** 2 / counts[lo:hi][good])
    return med, var, counts


def choose_reference(counts, mask, valid, d, supplied, order, cuts, chromosomes):
    b = len(chromosomes)
    used = supplied & valid
    trim_eligible = int(np.count_nonzero(used))
    removed = 0
    inferred_eligible = 0
    has_supplied_reference = bool(np.any(supplied))
    if has_supplied_reference:
        if trim_eligible >= 5:
            r, _, c, _, _ = calibration(counts, mask, valid, d, used, order, cuts, b, False)
            g = genomic_window(r, None, c, chromosomes)
            rows = np.flatnonzero(used)
            a = np.array([np.median(np.abs(g[i, c[i]])) if np.any(c[i]) else np.nan for i in rows])
            finite = np.isfinite(a)
            if np.any(finite):
                med = np.median(a[finite])
                mad = np.median(np.abs(a[finite] - med))
                threshold = med + 3.0 * max(1.4826 * mad, 0.05)
                for i, score in zip(rows, a):
                    if np.isfinite(score) and score > threshold and has_run(g[i], c[i], chromosomes):
                        used[i] = False
                        removed += 1
            del r, c, g
    else:
        r, _, c, _, _ = calibration(counts, mask, valid, d, valid, order, cuts, b, False)
        g = genomic_window(r, None, c, chromosomes)
        f, ok = features(g, c, valid)
        rows = np.flatnonzero(ok)
        inferred_eligible = len(rows)
        fit = cluster_fit(f, rows, 2) if len(rows) >= 10 else None
        if fit is not None:
            labels, _, _ = fit
            passed = []
            for k in (0, 1):
                members = rows[labels == k]
                other = rows[labels != k]
                feature_values = np.abs(f[members])
                feature_values = feature_values[np.isfinite(feature_values)]
                row_amp = [np.median(np.abs(g[i, c[i]])) for i in members if np.any(c[i])]
                other_profile, _, other_count = profile_median(g, c, other, 1)
                flat = (len(feature_values) > 0 and len(row_amp) > 0 and
                        np.median(feature_values) <= 0.10 and np.median(row_amp) <= 0.10 and
                        0.10 * len(rows) <= len(members) <= 0.80 * len(rows) and
                        has_run(other_profile, other_count > 0, chromosomes))
                if flat:
                    passed.append(k)
            if len(passed) == 1:
                used[rows[labels == passed[0]]] = True
        del r, c, g, f
    diagnostic(0, removed, trim_eligible, removed)
    inferred = int(np.count_nonzero(used)) if not has_supplied_reference else 0
    diagnostic(1, inferred, inferred_eligible, inferred)
    return used


def image_features(data, sections, s):
    f = np.full((s, 6), np.nan, dtype=np.float64)
    if 'image_available' not in data or not bool(np.asarray(data['image_available']).item()):
        return f
    image = data['image_rgb']
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3 or image.size == 0:
        return f
    if 'image_coordinates' not in data or 'image_mask' not in data:
        return f
    coordinates = data['image_coordinates']
    imask = data['image_mask']
    h, w = image.shape[:2]
    for i in range(s):
        if not imask[i] or not np.all(np.isfinite(coordinates[i])):
            continue
        x, y = coordinates[i]
        if not (0 <= x < w and 0 <= y < h):
            continue
        x, y = int(np.floor(x)), int(np.floor(y))
        patch = image[max(0, y - 16):min(h, y + 17), max(0, x - 16):min(w, x + 17)]
        if not patch.size:
            continue
        od = -np.log((patch.astype(np.float64) + 1.0) / 256.0)
        f[i, :3] = np.mean(od, axis=(0, 1))
        f[i, 3:] = np.std(od, axis=(0, 1))
    good = np.isfinite(f[:, 0])
    for section in np.unique(sections[good]):
        rows = np.flatnonzero(good & (sections == section))
        med = np.median(f[rows], axis=0)
        scale = np.maximum(1.4826 * np.median(np.abs(f[rows] - med), axis=0), 0.05)
        f[rows] = (f[rows] - med) / scale
    return f


def spatial_borrow(data, z, c, valid, sections):
    s, b = z.shape
    x = z.copy()
    eligible_entries = int(np.count_nonzero(c))
    selected = changed = img_selected = img_changed = 0
    spatial_diff = image_diff = 0.0
    if 'coordinates' not in data or b == 0:
        diagnostic(3, 0, eligible_entries, 0)
        diagnostic(4, 0, eligible_entries, 0)
        return x
    coords = data['coordinates']
    spatial_valid = data['spatial_valid_mask'] if 'spatial_valid_mask' in data else np.ones(s, dtype=bool)
    spatial = valid & spatial_valid & np.all(np.isfinite(coords), axis=1)
    f = image_features(data, sections, s)
    img_good = np.isfinite(f[:, 0])
    for section in np.unique(sections[spatial]):
        rows = np.flatnonzero(spatial & (sections == section))
        if len(rows) < 2:
            continue
        tree = cKDTree(coords[rows])
        for local, i in enumerate(rows):
            k = min(8, len(rows) - 1)
            distances, _ = tree.query(coords[i], k=k + 1, eps=0)
            kth = float(np.atleast_1d(distances)[-1])
            candidates = np.asarray(tree.query_ball_point(coords[i], np.nextafter(kth, np.inf), eps=0), dtype=np.int64)
            candidates = candidates[candidates != local]
            if not len(candidates):
                continue
            global_indices = rows[candidates]
            dist = np.linalg.norm(coords[global_indices] - coords[i], axis=1)
            ordering = np.lexsort((global_indices, dist))[:k]
            neighbors = global_indices[ordering]
            dist = dist[ordering]
            positive = dist[dist > 0]
            h = float(np.median(positive)) if len(positive) else 1.0
            logweights = []
            morphology = []
            image_pairs = []
            destinations = []
            for j, distance in zip(neighbors, dist):
                both = c[i] & c[j]
                if np.count_nonzero(both) < min(8, b):
                    continue
                delta = float(np.sqrt(np.mean((z[i, both].astype(np.float64) - z[j, both]) ** 2)))
                if delta > 0.35:
                    continue
                destinations.append(j)
                logweights.append(-0.5 * (distance / h) ** 2 - 0.5 * (delta / 0.25) ** 2)
                image_pairs.append(bool(img_good[i] and img_good[j]))
                morphology.append(-float(np.sum((f[i] - f[j]) ** 2)) / 12.0 if image_pairs[-1] else 0.0)
            if not destinations:
                continue
            js = np.asarray(destinations, dtype=np.int64)
            lw = np.asarray(logweights, dtype=np.float64)
            lm = np.asarray(morphology, dtype=np.float64)
            for lo in range(0, b, 4096):
                hi = min(b, lo + 4096)
                use = c[js, lo:hi] & c[i, lo:hi][None, :]
                ok = np.any(use, axis=0)
                if not np.any(ok):
                    continue
                masked = np.where(use, lw[:, None], -np.inf)
                ml = np.where(use, (lw + lm)[:, None], -np.inf)
                max0 = np.max(masked[:, ok], axis=0)
                max1 = np.max(ml[:, ok], axis=0)
                w0 = np.exp(masked[:, ok] - max0)
                w1 = np.exp(ml[:, ok] - max1)
                vals = np.where(use[:, ok], z[js, lo:hi][:, ok], 0.0)
                avg0 = np.sum(w0 * vals, axis=0) / np.sum(w0, axis=0)
                avg1 = np.sum(w1 * vals, axis=0) / np.sum(w1, axis=0)
                own = z[i, lo:hi][ok].astype(np.float64)
                out0 = 0.7 * own + 0.3 * avg0
                out1 = 0.7 * own + 0.3 * avg1
                stored1 = out1.astype(np.float32)
                stored0 = out0.astype(np.float32)
                x[i, lo:hi][ok] = stored1
                selected += len(own)
                diff = np.abs(stored1.astype(np.float64) - own)
                changed += int(np.count_nonzero(diff))
                spatial_diff += float(np.sum(diff))
                has_img = np.any(use[:, ok] & np.asarray(image_pairs)[:, None], axis=0)
                img_selected += int(np.count_nonzero(has_img))
                idiff = np.abs(stored1.astype(np.float64) - stored0.astype(np.float64))
                img_changed += int(np.count_nonzero(idiff))
                image_diff += float(np.sum(idiff))
    diagnostic(3, selected, eligible_entries, changed, spatial_diff / eligible_entries if eligible_entries else 0.0)
    diagnostic(4, img_selected, eligible_entries, img_changed, image_diff / eligible_entries if eligible_entries else 0.0)
    return x


def discover_clones(x, z, c, valid, used, chromosomes):
    s, _ = x.shape
    labels = np.full(s, -1, dtype=np.int64)
    f, feature_ok = features(x, c, valid)
    eligible = feature_ok & ~used
    rows0 = np.flatnonzero(eligible)
    candidates = np.array([i for i in rows0 if has_run(z[i], c[i], chromosomes)], dtype=np.int64)
    best = None
    for k in range(1, min(12, len(candidates) // 5) + 1):
        fit = cluster_fit(f, candidates, k)
        if fit is not None and (best is None or fit[2] < best[2]):
            best = fit
    if best is None:
        diagnostic(5, len(candidates), len(rows0), 0)
        return labels
    assignments, centers, _ = best
    retained = []
    for k in range(len(centers)):
        members = candidates[assignments == k]
        med, _, support = profile_median(x, c, members, 5)
        if has_run(med, support >= 5, chromosomes):
            retained.append(k)
    survivors = []
    if retained:
        for k in retained:
            members = candidates[assignments == k]
            a = f[members]
            observed = np.isfinite(a)
            clean = np.where(observed, a, 0.0)
            n = np.sum(observed, axis=1)
            distances = np.stack([np.sum(np.where(observed, (clean - centers[j]) ** 2, 0.0), axis=1) / n
                                  for j in retained], axis=1)
            keep = np.ones(len(members), dtype=bool)
            if len(retained) >= 2:
                ordered = np.sort(distances, axis=1)
                keep &= ordered[:, 1] - ordered[:, 0] >= 0.01
            members = members[keep]
            if len(members) >= 5:
                survivors.append(members)
    survivors.sort(key=lambda a: int(np.min(a)))
    for k, members in enumerate(survivors):
        labels[members] = k
    diagnostic(5, len(candidates), len(rows0), int(np.count_nonzero(labels >= 0)))
    return labels


def tile_summaries(x, c, members, ref_support, chromosomes):
    med, var, counts = profile_median(x, c, members, 5, True)
    supported = (counts >= 5) & ref_support
    tiles = []
    b = len(chromosomes)
    start = 0
    while start < b:
        end = start + 1
        while end < b and chromosomes[end] == chromosomes[start]:
            end += 1
        for lo in range(start, end, 5):
            hi = min(end, lo + 5)
            good = supported[lo:hi]
            n = int(np.sum(good))
            if n >= (hi - lo + 1) // 2:
                u = float(np.mean(med[lo:hi][good]))
                e2 = float(0.0225 + np.sum(var[lo:hi][good]) / (n * n))
                tiles.append((chromosomes[start], u, e2, True))
            else:
                tiles.append((chromosomes[start], 0.0, 1.0, False))
        start = end
    return tiles


def grid_for_history(h):
    scales = np.array([0.5, 1.0, 2.0], dtype=np.float64)
    purities = np.arange(5, 11, dtype=np.float64) / 10.0
    qs = np.arange(4, 33, dtype=np.float64) / 4.0
    aa, pp, qq = np.meshgrid(scales, purities, qs, indexing='ij')
    aa, pp, qq = aa.ravel(), pp.ravel(), qq.ravel()
    states = np.arange(9, dtype=np.float64)
    prior = np.exp(-np.abs(states[None, :] - (2 + 2 * h)) / aa[:, None])
    prior /= np.sum(prior, axis=1, keepdims=True)
    means = np.log2((0.05 + 2.0 * (1.0 - pp[:, None]) + pp[:, None] * states[None, :]) /
                    (0.05 + 2.0 * (1.0 - pp[:, None]) + pp[:, None] * qq[:, None]))
    return prior, means


def best_with_rank(score, rank):
    """Maximum score and lexicographically smallest prefix rank, for each grid."""
    top = np.max(score, axis=1)
    chosen = np.argmin(np.where(score == top[:, None], rank, 10), axis=1)
    return top, chosen


def viterbi_step(score, rank, prior):
    # P(dest|source) has a full diagonal stay+refresh probability.
    m = score.shape[0]
    top, first = best_with_rank(score, rank)
    excluded = score.copy()
    excluded[np.arange(m), first] = -np.inf
    second_score, second = best_with_rank(excluded, rank)
    dest = np.arange(9)[None, :]
    off_source = np.where(first[:, None] == dest, second[:, None], first[:, None])
    off_score = np.where(first[:, None] == dest, second_score[:, None], top[:, None])
    off_score = off_score + np.log(0.02 * prior)
    stay_score = score + np.log(0.98 + 0.02 * prior)
    off_rank = np.take_along_axis(rank, off_source, axis=1)
    take_off = (off_score > stay_score) | ((off_score == stay_score) & (off_rank < rank))
    pred = np.where(take_off, off_source, dest).astype(np.uint8)
    result = np.where(take_off, off_score, stay_score)
    prefix_rank = np.take_along_axis(rank, pred.astype(np.int64), axis=1)
    order = np.lexsort((np.broadcast_to(dest, (m, 9)), prefix_rank), axis=1)
    new_rank = np.empty_like(rank)
    np.put_along_axis(new_rank, order, np.broadcast_to(np.arange(9), (m, 9)), axis=1)
    return result, new_rank, pred


def emission(tile, means):
    _, u, e2, present = tile
    if not present:
        return np.zeros_like(means)
    return -0.5 * ((u - means) ** 2 / e2 + np.log(2.0 * np.pi * e2))


def history_likelihood(tiles, h):
    prior, means = grid_for_history(h)
    logprior = np.log(prior)
    grids = len(prior)
    forward_total = np.zeros(grids, dtype=np.float64)
    path_total = np.zeros(grids, dtype=np.float64)
    begin = 0
    while begin < len(tiles):
        end = begin + 1
        while end < len(tiles) and tiles[end][0] == tiles[begin][0]:
            end += 1
        initial = emission(tiles[begin], means)
        fw = logprior + initial
        dp = logprior + initial
        rank = np.broadcast_to(np.arange(9), (grids, 9)).copy()
        for j in range(begin + 1, end):
            emit = emission(tiles[j], means)
            fw = np.logaddexp(np.log(0.98) + fw,
                              np.log(0.02) + logprior + logsumexp(fw, axis=1)[:, None]) + emit
            dp, rank, _ = viterbi_step(dp, rank, prior)
            dp += emit
        forward_total += logsumexp(fw, axis=1)
        path_total += best_with_rank(dp, rank)[0]
        begin = end
    log_likelihood = float(logsumexp(forward_total) - np.log(grids))
    # np.argmax chooses the first grid in a,p,q ordering on exact ties.
    chosen = int(np.argmax(path_total))
    prior = prior[chosen:chosen + 1]
    means = means[chosen:chosen + 1]
    logprior = np.log(prior)
    path = np.zeros(len(tiles), dtype=np.int64)
    begin = 0
    while begin < len(tiles):
        end = begin + 1
        while end < len(tiles) and tiles[end][0] == tiles[begin][0]:
            end += 1
        dp = logprior + emission(tiles[begin], means)
        rank = np.arange(9)[None, :].copy()
        back = []
        for j in range(begin + 1, end):
            dp, rank, predecessor = viterbi_step(dp, rank, prior)
            dp += emission(tiles[j], means)
            back.append(predecessor[0].copy())
        _, state = best_with_rank(dp, rank)
        state = int(state[0])
        path[end - 1] = state
        for j in range(end - 2, begin - 1, -1):
            state = int(back[j - begin][state])
            path[j] = state
        begin = end
    return log_likelihood, path, means[0]


def wgd_scores(x, c, labels, used, chromosomes):
    ids = np.unique(labels[labels >= 0]).astype(np.int64)
    scores = np.full(len(ids), np.nan, dtype=np.float64)
    supported = 0
    aliases = 0
    changed = 0
    total_change = 0.0
    if np.count_nonzero(used) >= 5:
        ref_count = np.zeros(x.shape[1], dtype=np.int64)
        for lo in range(0, len(used), 1024):
            hi = min(len(used), lo + 1024)
            ref_count += np.sum(c[lo:hi] & used[lo:hi, None], axis=0, dtype=np.int64)
        ref_support = ref_count >= 5
        for j, k in enumerate(ids):
            tiles = tile_summaries(x, c, np.flatnonzero(labels == k), ref_support, chromosomes)
            observed = np.array([tile[3] for tile in tiles], dtype=bool)
            cover = {tile[0] for tile in tiles if tile[3]}
            if np.count_nonzero(observed) < max(3, (len(tiles) + 1) // 2) or len(cover) < 2:
                continue
            supported += 1
            ll0, path0, mean0 = history_likelihood(tiles, 0)
            ll1, path1, mean1 = history_likelihood(tiles, 1)
            probability = float(expit(ll1 - ll0))
            alias = bool(np.all(path1[observed] == 2 * path0[observed]) and
                         np.all(np.abs(mean1[path1[observed]] - mean0[path0[observed]]) <= 0.05))
            if alias:
                aliases += 1
                changed += int(probability != 0.5)
                total_change += abs(probability - 0.5)
                probability = 0.5
            scores[j] = probability
    diagnostic(6, aliases, supported, changed, total_change / supported if supported else 0.0)
    diagnostic(8, supported, len(ids), supported)
    return ids, scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    with np.load(args.input, allow_pickle=False) as data:
        counts = data['counts']
        mask = data['count_mask']
        if counts.ndim != 2 or counts.dtype.kind not in 'iu' or mask.shape != counts.shape or mask.dtype.kind != 'b':
            raise ValueError('counts and boolean count_mask must have matching two-dimensional shapes')
        s, g = counts.shape
        gene_ids = data['gene_ids']
        mapping = data['gene_to_bin']
        chromosomes = data['bin_chromosomes']
        b = len(data['bin_ids'])
        if len(chromosomes) != b or len(mapping) != g or len(gene_ids) != g:
            raise ValueError('inconsistent genomic axes')
        sections = data['section_ids']
        if len(sections) != s:
            raise ValueError('section axis mismatch')
        supplied = data['reference_mask'] if 'reference_mask' in data else np.zeros(s, dtype=bool)
        if supplied.shape != (s,) or supplied.dtype.kind != 'b':
            raise ValueError('invalid reference mask')
        valid, d = depths(counts, mask)
        order, cuts = bin_gene_order(mapping, gene_ids, b)
        used = choose_reference(counts, mask, valid, d, supplied, order, cuts, chromosomes)
        # Empty used masks automatically invoke the all-positive-row per-gene fallback.
        r, var, c, q, support = calibration(counts, mask, valid, d, used, order, cuts, b, True)
        del q, support
        z = genomic_window(r, var, c, chromosomes)
        del r, var
        x = spatial_borrow(data, z, c, valid, sections)
        labels = discover_clones(x, z, c, valid, used, chromosomes)
        del z
        ids, scores = wgd_scores(x, c, labels, used, chromosomes)
        np.savez_compressed(args.output, relative_cna=x, callable_mask=c,
                            clone_labels=labels, normal_reference_mask=used,
                            wgd_clone_ids=ids, wgd_score=scores)


if __name__ == '__main__':
    main()
