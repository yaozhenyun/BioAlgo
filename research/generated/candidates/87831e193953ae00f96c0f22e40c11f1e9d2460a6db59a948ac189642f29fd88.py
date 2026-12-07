#!/usr/bin/env python3
"""Two-stage relative RNA CNA and model-conditional clone history."""
import os
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['OPENBLAS_NUM_THREADS'] = '2'
os.environ['MKL_NUM_THREADS'] = '2'
import argparse
import json
import zipfile
import numpy as np
from scipy.spatial import cKDTree
from scipy.special import logsumexp, expit

BLOCK = 262144


def diagnostic(mid, **fields):
    print('[bioalgo-diagnostic] ' + json.dumps(dict(stage='intervention', mechanism_id=mid, **fields), allow_nan=False), flush=True)


def load(path):
    names = ('counts count_mask chromosomes starts ends gene_ids spot_ids section_ids '
             'reference_mask coordinates image_rgb image_coordinates image_available image_mask '
             'gene_to_bin bin_ids bin_chromosomes bin_starts bin_ends bin_gene_counts').split()
    with np.load(path, allow_pickle=False) as archive:
        a = {name: archive[name] for name in names}
        a['spatial_valid_mask'] = (archive['spatial_valid_mask'] if 'spatial_valid_mask' in archive
                                   else np.ones(len(a['spot_ids']), dtype=bool))
    x, m = a['counts'], a['count_mask']
    if x.ndim != 2 or x.dtype.kind not in 'iu' or m.dtype.kind != 'b' or m.shape != x.shape:
        raise ValueError('Invalid count matrix or assayed mask')
    s, g = x.shape
    b = len(a['bin_ids'])
    for name in ('chromosomes', 'starts', 'ends', 'gene_ids', 'gene_to_bin'):
        if a[name].shape != (g,):
            raise ValueError('Invalid gene axis: ' + name)
    for name in ('spot_ids', 'section_ids', 'reference_mask', 'image_mask', 'spatial_valid_mask'):
        if a[name].shape != (s,):
            raise ValueError('Invalid spot axis: ' + name)
    for name in ('reference_mask', 'image_mask', 'spatial_valid_mask'):
        if a[name].dtype.kind != 'b':
            raise ValueError('Expected boolean ' + name)
    for name in ('coordinates', 'image_coordinates'):
        if a[name].shape != (s, 2):
            raise ValueError('Invalid coordinate axis')
    for name in ('bin_chromosomes', 'bin_starts', 'bin_ends', 'bin_gene_counts'):
        if a[name].shape != (b,):
            raise ValueError('Invalid bin axis')
    if a['image_available'].shape != () or a['image_available'].dtype.kind != 'b':
        raise ValueError('Invalid image availability')
    im = a['image_rgb']
    if im.ndim != 3 or im.shape[2] != 3 or im.dtype != np.uint8:
        raise ValueError('Invalid RGB image')
    for name in ('spot_ids', 'gene_ids', 'bin_ids'):
        if np.unique(a[name]).size != a[name].size:
            raise ValueError('Duplicate identifiers')
    mapping = a['gene_to_bin']
    if mapping.dtype.kind not in 'iu' or (g and (mapping.min() < 0 or mapping.max() >= b)):
        raise ValueError('Invalid host mapping')
    actual = np.bincount(mapping.astype(np.int64), minlength=b)
    if not np.array_equal(actual, a['bin_gene_counts']) or np.any(actual < 1) or np.any(actual > 25):
        raise ValueError('Invalid host bin sizes')
    # Only a canonical traversal is constructed; membership is never reconstructed.
    order = np.lexsort((a['gene_ids'], mapping))
    edges = np.r_[0, np.cumsum(actual)]
    bins = [order[edges[j]:edges[j + 1]] for j in range(b)]
    for j, genes in enumerate(bins):
        if np.any(a['chromosomes'][genes] != a['bin_chromosomes'][j]):
            raise ValueError('Host bin crosses chromosomes')
    return a, bins


def row_blocks(s, width):
    n = max(1, BLOCK // max(width, 1))
    for lo in range(0, s, n):
        yield lo, min(s, lo + n)


def depths(x, mask, bins):
    s = len(x)
    d = np.zeros(s, np.float64)
    n = np.zeros(s, np.int64)
    for genes in bins:
        for lo, hi in row_blocks(s, len(genes)):
            observed = mask[lo:hi, genes]
            counts = x[lo:hi, genes]
            if np.any(counts < 0):
                raise ValueError('Negative count')
            # Float64 before reduction prevents integer overflow.
            d[lo:hi] += np.sum(np.where(observed, counts, 0), axis=1, dtype=np.float64)
            n[lo:hi] += np.sum(observed, axis=1, dtype=np.int64)
    if not np.all(np.isfinite(d)):
        raise ValueError('Nonfinite depth')
    t = np.divide(d, np.maximum(n, 1))
    return d > 0, t


def fit_genes(x, mask, bins, t, selected, fallback):
    q = fallback.copy()
    support = np.zeros(x.shape[1], np.int64)
    for genes in bins:
        total = np.zeros(len(genes), np.float64)
        number = np.zeros(len(genes), np.int64)
        for lo, hi in row_blocks(len(x), len(genes)):
            valid = mask[lo:hi, genes] & selected[lo:hi, None]
            y = x[lo:hi, genes].astype(np.float64)
            y /= np.where(t[lo:hi] > 0, t[lo:hi], 1)[:, None]
            y[~valid] = 0
            total += y.sum(axis=0, dtype=np.float64)
            number += valid.sum(axis=0, dtype=np.int64)
        q[genes] = np.divide(total, number, out=q[genes].copy(), where=number > 0)
        support[genes] = number
    return q, support


def aggregate(x, mask, bins, t, positive):
    s, b = len(x), len(bins)
    u = np.zeros((s, b), np.float32)
    call = np.zeros((s, b), bool)
    for j, genes in enumerate(bins):
        for lo, hi in row_blocks(s, len(genes)):
            valid = mask[lo:hi, genes]
            y = x[lo:hi, genes].astype(np.float64)
            y /= np.where(t[lo:hi] > 0, t[lo:hi], 1)[:, None]
            y[~valid] = 0
            u[lo:hi, j] = y.sum(axis=1, dtype=np.float64)
            call[lo:hi, j] = positive[lo:hi] & valid.any(axis=1)
    return u, call


def ratios(u, mask, bins, q, call):
    z = np.zeros_like(u)
    for j, genes in enumerate(bins):
        for lo, hi in row_blocks(len(u), len(genes)):
            e = np.sum(mask[lo:hi, genes] * q[genes], axis=1, dtype=np.float64)
            value = np.log2((u[lo:hi, j].astype(np.float64) + 0.5) / (e + 0.5))
            value[~call[lo:hi, j]] = 0
            z[lo:hi, j] = value
    return z


def smooth(z, call, chromosomes, report=False):
    s, b = z.shape
    v = np.zeros_like(z)
    changed = 0
    delta_sum = 0.0
    eligible = 0
    for j in range(b):
        near = [h for h in range(max(0, j - 2), min(b, j + 3)) if chromosomes[h] == chromosomes[j]]
        for lo, hi in row_blocks(s, len(near)):
            c = call[lo:hi, near]
            n = c.sum(axis=1)
            mean = (z[lo:hi, near].astype(np.float64) * c).sum(axis=1) / np.maximum(n, 1)
            val = (0.5 * z[lo:hi, j] + 0.5 * mean).astype(np.float32)
            target = call[lo:hi, j]
            val[~target] = 0
            v[lo:hi, j] = val
            if report:
                diff = np.abs(val.astype(np.float64) - z[lo:hi, j])
                changed += int(np.count_nonzero(diff[target]))
                delta_sum += float(diff[target].sum())
                eligible += int(target.sum())
    if report:
        fields = dict(eligible=eligible, selected=eligible, changed=changed)
        if eligible:
            fields['mean_absolute_change'] = delta_sum / eligible
        diagnostic(0, **fields)
    return v


def burden(values, call):
    s, b = values.shape
    total = np.zeros(s, np.float64)
    number = np.zeros(s, np.int64)
    for j in range(0, b, 128):
        for lo, hi in row_blocks(s, min(128, b - j)):
            total[lo:hi] += np.abs(values[lo:hi, j:j+128]).sum(axis=1, dtype=np.float64)
            number[lo:hi] += call[lo:hi, j:j+128].sum(axis=1)
    return np.divide(total, number, out=np.full(s, np.nan), where=number > 0), number


def shared_calibration(a, bins, positive, t):
    x, mask = a['counts'], a['count_mask']
    supplied = a['reference_mask']
    initial = supplied & positive
    if not initial.any():
        initial = positive.copy()
    q0, _ = fit_genes(x, mask, bins, t, initial, np.ones(x.shape[1], np.float64))
    u, call = aggregate(x, mask, bins, t, positive)
    z0 = ratios(u, mask, bins, q0, call)
    v0 = smooth(z0, call, a['bin_chromosomes'])
    del z0
    score, number = burden(v0, call)
    del v0
    used = np.zeros(len(x), bool)
    if supplied.any():
        candidates = supplied & positive & np.isfinite(score)
        ids = np.flatnonzero(candidates)
        if len(ids) >= 3:
            med = np.median(score[ids])
            threshold = med + max(0.15, 3 * 1.4826 * np.median(np.abs(score[ids] - med)))
            used = candidates & (score <= threshold)
        else:
            used = candidates.copy()
    else:
        candidates = positive & np.isfinite(score) & (number >= min(len(bins), 20))
        low = candidates & (score <= 0.10)
        high = candidates & (score >= 0.30)
        if low.sum() >= 5 and high.sum() >= 5:
            used = low
    diagnostic(3, eligible=int(candidates.sum()), selected=int(used.sum()),
               changed=int(np.count_nonzero(candidates & ~used)))
    q, ref_count = fit_genes(x, mask, bins, t, used, q0)
    del q0
    z = ratios(u, mask, bins, q, call)
    del u
    noise = np.full(len(bins), 0.35, np.float64)
    for j in range(len(bins)):
        vals = z[used & call[:, j], j].astype(np.float64)
        if len(vals) >= 3:
            noise[j] = max(0.10, 1.4826 * np.median(np.abs(vals - np.median(vals))))
    calibration = dict(used=used, q=q, reference_count=ref_count, noise=noise,
                       virtual_genes=ref_count == 0, scarce=int(used.sum()) < 3)
    return calibration, z, call


def image_features(a, positive):
    s = len(positive)
    features = np.zeros((s, 6), np.float64)
    valid = np.zeros(s, bool)
    im = a['image_rgb']
    h, w = im.shape[:2]
    if bool(a['image_available']) and h and w:
        for i in np.flatnonzero(positive & a['image_mask']):
            x, y = a['image_coordinates'][i]
            if not (np.isfinite(x) and np.isfinite(y) and 0 <= x < w and 0 <= y < h):
                continue
            # Pixel rounding uses NumPy ties-to-even, then clips only the patch.
            cx, cy = int(np.rint(x)), int(np.rint(y))
            patch = im[max(0, cy-8):min(h, cy+9), max(0, cx-8):min(w, cx+9)]
            if not patch.size:
                continue
            pixels = patch.reshape(-1, 3).astype(np.float64) / 255.0
            features[i, :3] = pixels.mean(axis=0)
            features[i, 3:] = pixels.std(axis=0, ddof=0)
            valid[i] = True
    for section in np.unique(a['section_ids']):
        ids = np.flatnonzero(valid & (a['section_ids'] == section))
        if len(ids):
            f = features[ids]
            med = np.median(f, axis=0)
            scale = np.maximum(1.4826 * np.median(np.abs(f - med), axis=0), 0.05)
            features[ids] = (f - med) / scale
    return features, valid


def graph(a, positive, features, image_valid):
    s = len(positive)
    neighbors = np.full((s, 6), -1, np.int64)
    weights = np.ones((s, 6), np.float64)
    xy = a['coordinates']
    valid = positive & a['spatial_valid_mask'] & np.isfinite(xy).all(axis=1)
    for section in np.unique(a['section_ids']):
        ids = np.flatnonzero(valid & (a['section_ids'] == section))
        if len(ids) < 2:
            continue
        points = xy[ids].astype(np.float64)
        tree = cKDTree(points)
        k = min(6, len(ids) - 1)
        for local, i in enumerate(ids):
            distances, _ = tree.query(points[local], k=k+1, workers=1)
            radius = float(np.atleast_1d(distances)[-1])
            # Include all boundary ties, then sort by exact distance and opaque ID.
            hits = np.asarray(tree.query_ball_point(points[local], np.nextafter(radius, np.inf)), dtype=np.int64)
            hits = hits[hits != local]
            d2 = np.sum((points[hits] - points[local]) ** 2, axis=1)
            ranked = np.lexsort((a['spot_ids'][ids[hits]], d2))
            chosen = ids[hits[ranked[:k]]]
            if len(chosen) != k:
                raise RuntimeError('Incomplete exact neighbor query')
            neighbors[i, :k] = chosen
            for p, j in enumerate(chosen):
                if image_valid[i] and image_valid[j]:
                    d = float(np.sum((features[i] - features[j]) ** 2))
                    weights[i, p] = np.exp(-min(d, 50.0) / 6.0)
    return neighbors, weights


def share(v, call, neighbors, weights):
    r = np.zeros_like(v)
    eligible = selected = changed = image_selected = image_changed = 0
    absolute = image_absolute = 0.0
    for i in range(len(v)):
        keep = neighbors[i] >= 0
        ids, w = neighbors[i, keep], weights[i, keep]
        for lo in range(0, v.shape[1], 32768):
            hi = min(v.shape[1], lo + 32768)
            target = call[i, lo:hi]
            old = v[i, lo:hi].astype(np.float64)
            c = call[ids, lo:hi]
            vals = v[ids, lo:hi].astype(np.float64)
            weighted = c * w[:, None]
            denom = weighted.sum(axis=0)
            avail = target & (denom > 0)
            h = (weighted * vals).sum(axis=0) / np.where(denom > 0, denom, 1)
            new = old.copy()
            new[avail] = 0.8 * old[avail] + 0.2 * h[avail]
            new = new.astype(np.float32)
            new[~target] = 0
            r[i, lo:hi] = new
            diff = np.abs(new.astype(np.float64) - old)
            eligible += int(target.sum())
            selected += int(avail.sum())
            changed += int(np.count_nonzero(diff[target]))
            absolute += float(diff[target].sum())
            image_target = avail & np.any(c & (w[:, None] < 1), axis=0)
            plain_den = c.sum(axis=0)
            plain_h = (c * vals).sum(axis=0) / np.maximum(plain_den, 1)
            plain = old.copy()
            plain[avail] = 0.8 * old[avail] + 0.2 * plain_h[avail]
            image_diff = np.abs(new.astype(np.float64) - plain.astype(np.float32))
            image_selected += int(image_target.sum())
            image_changed += int(np.count_nonzero(image_diff[image_target]))
            image_absolute += float(image_diff[image_target].sum())
    fields = dict(eligible=eligible, selected=selected, changed=changed)
    if eligible:
        fields['mean_absolute_change'] = absolute / eligible
    diagnostic(1, **fields)
    fields = dict(eligible=eligible, selected=image_selected, changed=image_changed)
    if image_selected:
        fields['mean_absolute_change'] = image_absolute / image_selected
    diagnostic(2, **fields)
    return r


def distances(row, rowcall, prototypes, supports, minimum):
    result = np.full(len(prototypes), np.inf)
    for k in range(len(prototypes)):
        total, n = 0.0, 0
        for lo in range(0, len(row), 32768):
            hi = lo + 32768
            joint = rowcall[lo:hi] & supports[k][lo:hi]
            dif = row[lo:hi].astype(np.float64) - prototypes[k][lo:hi]
            total += float(np.sum(dif[joint] ** 2))
            n += int(joint.sum())
        if n >= minimum and n > 0:
            result[k] = np.sqrt(total / n)
    return result


def means(r, call, labels, k):
    b = r.shape[1]
    p = np.zeros((k, b), np.float64)
    n = np.zeros((k, b), np.int64)
    for i in np.flatnonzero(labels >= 0):
        group = labels[i]
        for lo in range(0, b, 32768):
            hi = lo + 32768
            p[group, lo:hi] += r[i, lo:hi]
            n[group, lo:hi] += call[i, lo:hi]
    np.divide(p, n, out=p, where=n > 0)
    return p, n


def clone_fit(r, call, used, spot_ids):
    s, b = r.shape
    minimum = min(b, 20)
    score, number = burden(r, call)
    candidates = np.flatnonzero((~used) & (number >= minimum) & (score > 0.20))
    candidates = candidates[np.lexsort((spot_ids[candidates], -score[candidates]))]
    labels = np.full(s, -1, np.int64)
    seeds, supports = [], []
    for i in candidates:
        d = distances(r[i], call[i], seeds, supports, minimum)
        best = int(np.argmin(d)) if len(d) else -1
        if best >= 0 and d[best] <= 0.20:
            labels[i] = best
        elif len(seeds) < 16:
            labels[i] = len(seeds)
            seeds.append(r[i].astype(np.float64))
            supports.append(call[i].copy())
    k = len(seeds)
    del seeds, supports
    p, n = means(r, call, labels, k)
    # All original eligible candidates participate; passes are synchronous.
    for _ in range(5):
        new = np.full(s, -1, np.int64)
        for i in candidates:
            d = distances(r[i], call[i], p, n > 0, minimum)
            finite = np.flatnonzero(np.isfinite(d))
            if len(finite):
                ranked = finite[np.argsort(d[finite], kind='stable')]
                best = ranked[0]
                if d[best] <= 0.25 and (len(ranked) == 1 or d[ranked[1]] - d[best] >= 0.05):
                    new[i] = best
        alive = np.unique(new[new >= 0])
        labels.fill(-1)
        for new_id, old_id in enumerate(alive):
            labels[new == old_id] = new_id
        k = len(alive)
        p, n = means(r, call, labels, k)
    retained = []
    for group in range(k):
        members = np.flatnonzero(labels == group)
        supported = n[group] > 0
        if len(members) >= 5 and supported.any() and np.mean(np.abs(p[group, supported])) > 0.20:
            retained.append((np.min(spot_ids[members]), group))
    retained.sort(key=lambda pair: pair[0])
    final = np.full(s, -1, np.int64)
    for new_id, (_, old_id) in enumerate(retained):
        final[labels == old_id] = new_id
    p, n = means(r, call, final, len(retained))
    return final, p, n


def history_likelihood(x, variance, eligible, chromosomes, root):
    states = np.arange(1, 9, dtype=np.float64)
    pi = np.exp(-np.abs(states - root))
    pi /= pi.sum()
    offsets = np.arange(-20, 21, dtype=np.float64) / 20.0
    mu = np.log2(states / root)[None, :] - offsets[:, None]
    log_l = np.zeros(41, np.float64)
    alpha = np.broadcast_to(pi, (41, 8)).copy()
    for b in range(len(x)):
        if b == 0 or chromosomes[b] != chromosomes[b-1]:
            alpha[:] = pi
        else:
            # Exactly T(c,d)=.98 I(c=d)+.02 pi(d), applied to scaled alpha.
            alpha *= 0.98
            alpha += 0.02 * pi
        if eligible[b]:
            log_e = -0.5 * ((x[b] - mu) ** 2 / variance[b] + np.log(2 * np.pi * variance[b]))
            shift = np.max(log_e, axis=1)
            alpha *= np.exp(log_e - shift[:, None])
            scale = alpha.sum(axis=1)
            log_l += shift + np.log(scale)
            alpha /= scale[:, None]
    return float(logsumexp(log_l) - np.log(41.0))


def history(p, n, calibration, bins, chromosomes):
    scores = np.full(len(p), np.nan, np.float64)
    supported_reference = np.array([np.all(calibration['reference_count'][genes] > 0) for genes in bins], bool)
    transformed = scored = 0
    if not calibration['scarce']:
        for k in range(len(p)):
            eligible = (n[k] >= 3) & supported_reference
            if eligible.sum() < min(len(bins), 20) or not eligible.any():
                continue
            variance = 0.05 ** 2 + calibration['noise'] ** 2 / np.maximum(n[k], 1)
            l0 = history_likelihood(p[k], variance, eligible, chromosomes, 2)
            l1 = history_likelihood(p[k], variance, eligible, chromosomes, 4)
            odds = l1 - l0
            probability = float(expit(odds))
            if abs(odds) <= np.log(0.65 / 0.35):
                scores[k] = 0.5
                transformed += int(probability != 0.5)
            else:
                scores[k] = probability
            scored += 1
    diagnostic(4, eligible=len(p), selected=scored, changed=transformed, threshold=float(np.log(0.65 / 0.35)))
    return scores


def save(path, arrays):
    # NumPy's NPY writer streams bounded buffers into each ZIP entry.
    with zipfile.ZipFile(path, 'w', compression=zipfile.ZIP_DEFLATED, allowZip64=True) as archive:
        for name, value in arrays.items():
            with archive.open(name + '.npy', 'w', force_zip64=True) as stream:
                np.lib.format.write_array(stream, value, allow_pickle=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    a, bins = load(args.input)
    positive, t = depths(a['counts'], a['count_mask'], bins)
    calibration, z, call = shared_calibration(a, bins, positive, t)
    v = smooth(z, call, a['bin_chromosomes'], report=True)
    del z
    features, image_valid = image_features(a, positive)
    neighbors, weights = graph(a, positive, features, image_valid)
    r = share(v, call, neighbors, weights)
    del v, features, neighbors, weights
    labels, p, n = clone_fit(r, call, calibration['used'], a['spot_ids'])
    scores = history(p, n, calibration, bins, a['bin_chromosomes'])
    for lo, hi in row_blocks(len(r), max(r.shape[1], 1)):
        if not np.isfinite(r[lo:hi]).all():
            raise ValueError('Nonfinite relative CNA')
    if np.isinf(scores).any() or np.any((scores < 0) | (scores > 1)):
        raise ValueError('Invalid history probability')
    save(args.output, dict(relative_cna=r, callable_mask=call, clone_labels=labels,
                           wgd_clone_ids=np.arange(len(scores), dtype=np.int64),
                           wgd_score=scores, normal_reference_mask=calibration['used']))


if __name__ == '__main__':
    main()
