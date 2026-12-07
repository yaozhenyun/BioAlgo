#!/usr/bin/env python3
"""Relative-first, history-second RNA CNA estimator; no truth inputs."""
import argparse
import json
import math
import warnings
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import logsumexp, expit


CHUNK = 1000000


def diagnostic(mid, eligible, selected, changed):
    print('[bioalgo-diagnostic] ' + json.dumps(dict(
        stage='intervention', mechanism_id=int(mid), eligible=int(eligible),
        selected=int(selected), changed=int(changed))), flush=True)


def median(x):
    return float(np.median(x))


def windows(chrom):
    groups = []
    for c in np.unique(chrom):
        groups.append(np.flatnonzero(chrom == c))
    win = [None] * len(chrom)
    for ix in groups:
        for j, b in enumerate(ix):
            win[b] = ix[max(0, j - 2):j + 3]
    return groups, win


def smooth(x, mask, win):
    out = np.zeros_like(x)
    # Only O(S) scratch, not a window-expanded tensor.
    for b, ix in enumerate(win):
        total = np.zeros(x.shape[0], dtype=np.float64)
        n = np.zeros(x.shape[0], dtype=np.int32)
        for j in ix:
            total += np.where(mask[:, j], x[:, j], 0.0)
            n += mask[:, j]
        ok = mask[:, b]
        out[ok, b] = total[ok] / n[ok]
    return out


def burden(x, mask):
    out = np.full(x.shape[0], np.nan)
    for s in range(x.shape[0]):
        a = x[s, mask[s]].astype(np.float64)
        if a.size:
            out[s] = np.mean(a * a)
    return out


def depth_and_scale(counts, mask, order):
    s = counts.shape[0]
    depth = np.zeros(s, dtype=np.float64)
    assayed = np.zeros(s, dtype=np.int64)
    # Float64 accumulation prevents int64 overflow and canonical order makes
    # every gene-axis permutation use the same reduction order.
    for g in order:
        for lo in range(0, s, CHUNK):
            hi = min(s, lo + CHUNK)
            v = counts[lo:hi, g]
            if np.any(v < 0):
                raise ValueError('negative counts')
            m = mask[lo:hi, g]
            depth[lo:hi] += np.where(m, v, 0).astype(np.float64)
            assayed[lo:hi] += m
    good = (depth > 0) & (assayed > 0)
    scale = np.ones(s, dtype=np.float64)
    scale[good] = depth[good] / assayed[good]
    if not np.all(np.isfinite(scale)):
        raise ValueError('nonfinite depth normalization')
    return scale, good


def fit_q(counts, mask, scale, rows, order, fallback=None):
    gcount = counts.shape[1]
    q = np.zeros(gcount, dtype=np.float64) if fallback is None else fallback.copy()
    supported = np.zeros(gcount, dtype=bool)
    for g in order:
        ix = np.flatnonzero(rows & mask[:, g])
        if ix.size:
            # Only one gene is materialized. Divide in bounded chunks even
            # when a pathological input has more than a million rows.
            u = np.empty(ix.size, dtype=np.float64)
            for lo in range(0, ix.size, CHUNK):
                jj = ix[lo:lo + CHUNK]
                u[lo:lo + CHUNK] = counts[jj, g].astype(np.float64) / scale[jj]
            q[g] = median(u)
            supported[g] = True
    return q, supported


def aggregate(counts, mask, scale, good, bins, q):
    s, bcount = counts.shape[0], len(bins)
    r = np.zeros((s, bcount), dtype=np.float32)
    call = np.zeros((s, bcount), dtype=bool)
    for b, genes in enumerate(bins):
        # Gene order within each bin is the canonical opaque-ID order.
        for lo in range(0, s, CHUNK):
            hi = min(s, lo + CHUNK)
            c = np.zeros(hi - lo, dtype=np.float64)
            e = np.zeros(hi - lo, dtype=np.float64)
            n = np.zeros(hi - lo, dtype=np.int32)
            for g in genes:
                m = mask[lo:hi, g]
                c += np.where(m, counts[lo:hi, g], 0).astype(np.float64) / scale[lo:hi]
                e += m * q[g]
                n += m
            ok = good[lo:hi] & (n > 0)
            call[lo:hi, b] = ok
            z = np.log2((c[ok] + 0.5) / (e[ok] + 0.5))
            r[lo:hi, b][ok] = z
    for i in range(s):
        ok = call[i]
        if np.any(ok):
            r[i, ok] -= median(r[i, ok])
    return r, call


@dataclass
class Calibration:
    q: np.ndarray
    references: np.ndarray
    supported_genes: np.ndarray
    complete_bin_reference_count: np.ndarray
    variance: np.ndarray


def calibrate(counts, mask, scale, good, order, bins, supplied, win):
    q0, _ = fit_q(counts, mask, scale, good, order)
    r, call = aggregate(counts, mask, scale, good, bins, q0)
    pre = smooth(r, call, win)
    f = burden(pre, call)
    del pre, r
    bcount = len(bins)
    eligible = (call.sum(axis=1) >= min(bcount, 20)) & np.isfinite(f)
    if bcount == 0:
        eligible[:] = False
    ref = np.zeros(counts.shape[0], dtype=bool)
    if np.any(supplied):
        candidates = np.flatnonzero(eligible & supplied)
        if candidates.size >= 3:
            center = median(f[candidates])
            mad = median(np.abs(f[candidates] - center))
            ref[candidates] = f[candidates] <= center + 3 * max(1.4826 * mad, 0.01)
        else:
            ref[candidates] = True
    else:
        flat = eligible & (f <= 0.01)
        if flat.sum() >= 3 and np.count_nonzero(eligible & (f >= 0.04)) >= 3:
            ref = flat
    diagnostic(0, len(ref), np.count_nonzero(ref), np.count_nonzero(ref != supplied))
    del call
    q, supported = fit_q(counts, mask, scale, ref, order, q0)
    del q0
    r, call = aggregate(counts, mask, scale, good, bins, q)
    variance = np.full(bcount, 0.25, dtype=np.float64)
    complete = np.zeros(bcount, dtype=np.int64)
    refs = np.flatnonzero(ref)
    for b, genes in enumerate(bins):
        rr = r[ref & call[:, b], b].astype(np.float64)
        if rr.size >= 3:
            variance[b] = max(0.04, (1.4826 * median(np.abs(rr - median(rr)))) ** 2)
        # Complete-case support: the SAME reference rows assay all bin genes.
        all_genes = np.ones(refs.size, dtype=bool)
        for g in genes:
            all_genes &= mask[refs, g]
        complete[b] = np.count_nonzero(all_genes) if len(genes) else 0
    return Calibration(q, ref, supported, complete, variance), r, call


def image_features(data, s):
    features = np.zeros((s, 6), dtype=np.float64)
    available = np.zeros(s, dtype=bool)
    if 'image_available' not in data or not bool(np.asarray(data['image_available']).item()):
        return features, available
    image = data['image_rgb']
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError('invalid RGB image')
    xy = data['image_coordinates']
    imask = data['image_mask']
    if xy.shape != (s, 2) or imask.shape != (s,) or imask.dtype != np.bool_:
        raise ValueError('invalid image axes')
    h, w = image.shape[:2]
    for i in np.flatnonzero(imask):
        x, y = xy[i]
        if not (np.isfinite(x) and np.isfinite(y) and 0 <= x < w and 0 <= y < h):
            continue
        # Floor to containing pixel; inclusive radius eight, clipped to bounds.
        ix, iy = int(math.floor(x)), int(math.floor(y))
        patch = image[max(0, iy - 8):min(h, iy + 9), max(0, ix - 8):min(w, ix + 9)]
        if patch.size:
            a = patch.reshape(-1, 3).astype(np.float64) / 255.0
            features[i, :3] = a.mean(axis=0)
            features[i, 3:] = a.std(axis=0, ddof=0)
            available[i] = True
    return features, available


def spatial(r, call, good, data):
    s = len(good)
    xy = data['coordinates'] if 'coordinates' in data else np.full((s, 2), np.nan)
    if xy.shape != (s, 2):
        raise ValueError('invalid coordinate axes')
    valid = good & np.all(np.isfinite(xy), axis=1)
    if 'spatial_valid_mask' in data:
        sv = data['spatial_valid_mask']
        if sv.shape != (s,) or sv.dtype != np.bool_:
            raise ValueError('invalid spatial mask')
        valid &= sv
    sections = data['section_ids']
    features, have_image = image_features(data, s)
    out = r.copy()
    selected_entries = changed_entries = 0
    image_eligible = image_selected = image_changed = 0
    # Query each section independently; radius search resolves ALL kth ties.
    for section in np.unique(sections):
        ids = np.flatnonzero(valid & (sections == section))
        if ids.size < 2:
            continue
        coords = np.asarray(xy[ids], dtype=np.float64)
        tree = cKDTree(coords)
        k = min(7, ids.size)
        for local, row in enumerate(ids):
            dd, _ = tree.query(coords[local], k=k)
            radius = np.nextafter(float(np.max(dd)), np.inf)
            candidates = np.asarray(tree.query_ball_point(coords[local], radius), dtype=np.int64)
            candidates = candidates[candidates != local]
            delta = coords[candidates] - coords[local]
            distance = np.hypot(delta[:, 0], delta[:, 1])
            rank = np.lexsort((ids[candidates], distance))
            neighbors = ids[candidates[rank[:6]]]
            numerator = np.zeros(r.shape[1], dtype=np.float64)
            denominator = np.zeros(r.shape[1], dtype=np.float64)
            for other in neighbors:
                common = call[row] & call[other]
                if not np.any(common):
                    continue
                difference = r[row, common].astype(np.float64) - r[other, common]
                weight = float(np.exp(-np.mean(difference * difference) / 0.25))
                image_eligible += 1
                if have_image[row] and have_image[other]:
                    image_selected += 1
                    diff = features[row] - features[other]
                    new_weight = weight * float(np.exp(-np.dot(diff, diff) / 0.1))
                    image_changed += int(new_weight != weight)
                    weight = new_weight
                if weight > 0:
                    denominator[common] += weight
                    numerator[common] += weight * r[other, common]
            use = call[row] & (denominator > 0)
            out[row, use] = 0.8 * r[row, use].astype(np.float64) + 0.2 * numerator[use] / denominator[use]
            selected_entries += int(use.sum())
            changed_entries += int(np.count_nonzero(out[row, use] != r[row, use]))
    diagnostic(1, np.count_nonzero(call), selected_entries, changed_entries)
    diagnostic(2, image_eligible, image_selected, image_changed)
    return out


def profile(theta, call, members):
    bcount = theta.shape[1]
    p = np.zeros(bcount, dtype=np.float32)
    support = np.zeros(bcount, dtype=bool)
    for b in range(bcount):
        ix = members[call[members, b]]
        if ix.size:
            p[b] = median(theta[ix, b])
            support[b] = True
    return p, support


def rms(x, xm, y, ym, minimum):
    common = xm & ym
    if np.count_nonzero(common) < minimum or not np.any(common):
        return np.inf
    delta = x[common].astype(np.float64) - y[common]
    return float(np.sqrt(np.mean(delta * delta)))


def discover_clones(theta, call, cal):
    s, bcount = theta.shape
    labels = np.full(s, -1, dtype=np.int32)
    if not bcount:
        return labels
    minimum = min(bcount, 20)
    energy = burden(theta, call)
    eligible = np.flatnonzero((~cal.references) & (call.sum(axis=1) >= minimum) & (energy > 0.04))
    ordered = eligible[np.lexsort((eligible, -energy[eligible]))]
    leaders = []
    for row in ordered:
        distances = [rms(theta[row], call[row], theta[t], call[t], minimum) for t in leaders]
        best = int(np.argmin(distances)) if distances else -1
        if best >= 0 and distances[best] <= 0.15:
            labels[row] = best
        elif len(leaders) < 32:
            labels[row] = len(leaders)
            leaders.append(int(row))
    profiles = []
    for k in range(len(leaders)):
        members = np.flatnonzero(labels == k)
        if members.size >= 3:
            profiles.append(profile(theta, call, members))
    labels[:] = -1
    # Reassignment considers all originally eligible rows, including unmatched
    # rows and members of discarded small leader groups. Ties use leader order.
    for row in eligible:
        distances = np.asarray([rms(theta[row], call[row], p, m, minimum) for p, m in profiles])
        if not distances.size:
            break
        rank = np.argsort(distances, kind='stable')
        best = distances[rank[0]]
        runner = distances[rank[1]] if rank.size > 1 else np.inf
        if np.isfinite(best) and best <= 0.20 and runner - best >= 0.05:
            labels[row] = int(rank[0])
    new_labels = np.full(s, -1, dtype=np.int32)
    next_id = 0
    for k in range(len(profiles)):
        members = np.flatnonzero(labels == k)
        # Recompute once, even when the recomputed group is subsequently dropped.
        profile(theta, call, members)
        if members.size >= 3:
            new_labels[members] = next_id
            next_id += 1
    return new_labels


def history_likelihood(m, tau2, indices, chromosomes, p):
    hgrid = np.arange(41, dtype=np.float64) * 0.05 - 1.0
    dosage = np.log2(np.arange(1, 9, dtype=np.float64) / p)
    pi = np.exp(-np.abs(np.arange(1, 9, dtype=np.float64) - p))
    pi /= pi.sum()
    logpi = np.log(pi)
    totals = np.zeros(41, dtype=np.float64)
    residuals = np.zeros(41, dtype=np.float64)
    for chrom in np.unique(chromosomes[indices]):
        positions = np.flatnonzero(chromosomes[indices] == chrom)
        alpha = None
        previous = None
        for j in positions:
            error = (m[j] - dosage[None, :] + hgrid[:, None]) ** 2 / tau2[j]
            residuals += error.min(axis=1)
            emission = -0.5 * (np.log(2 * np.pi * tau2[j]) + error)
            if alpha is None:
                alpha = logpi[None, :] + emission
            else:
                gap = int(indices[j] - previous)
                # Q=.98 I+.02 1*pi; Q^gap=rho I+(1-rho)1*pi exactly.
                logrho = gap * math.log(0.98)
                logreset = math.log(-math.expm1(logrho))
                transition = np.logaddexp(alpha + logrho,
                    logsumexp(alpha, axis=1)[:, None] + logreset + logpi[None, :])
                alpha = transition + emission
            previous = int(indices[j])
        totals += logsumexp(alpha, axis=1)
    return float(logsumexp(totals) - math.log(41)), float(np.min(residuals) / len(indices))


def score_histories(theta, call, labels, cal, chromosomes):
    ids = np.unique(labels[labels >= 0]).astype(np.int32)
    scores = np.full(ids.size, np.nan, dtype=np.float64)
    evaluated = guarded = changed = 0
    if np.count_nonzero(cal.references) >= 3:
        for k in ids:
            members = np.flatnonzero(labels == k)
            indices, means, variances = [], [], []
            for b in range(theta.shape[1]):
                if cal.complete_bin_reference_count[b] < 3:
                    continue
                ix = members[call[members, b]]
                if ix.size < 3:
                    continue
                values = theta[ix, b].astype(np.float64)
                indices.append(b)
                means.append(median(values))
                variances.append(max(0.04, cal.variance[b] / ix.size + np.var(values, ddof=1) / ix.size))
            indices = np.asarray(indices, dtype=np.int64)
            if indices.size < 20 or np.unique(chromosomes[indices]).size < 2:
                continue
            m = np.asarray(means)
            tau2 = np.asarray(variances)
            l2, e2 = history_likelihood(m, tau2, indices, chromosomes, 2)
            l4, e4 = history_likelihood(m, tau2, indices, chromosomes, 4)
            raw = float(expit(l4 - l2))
            value = raw
            evaluated += 1
            if e2 <= 1 and e4 <= 1:
                value = 0.5
                guarded += 1
                changed += int(value != raw)
            elif e2 > 4 and e4 > 4:
                value = np.nan
                guarded += 1
                changed += 1
            scores[k] = value
    diagnostic(4, evaluated, guarded, changed)
    return ids, scores


def validate(data):
    counts, mask = data['counts'], data['count_mask']
    if counts.ndim != 2 or counts.dtype.kind not in 'iu':
        raise ValueError('counts must be a two-dimensional integer array')
    if mask.shape != counts.shape or mask.dtype != np.bool_:
        raise ValueError('count_mask must be boolean and match counts')
    s, g = counts.shape
    for name in ('chromosomes', 'starts', 'ends', 'gene_ids', 'gene_to_bin'):
        if data[name].shape != (g,):
            raise ValueError('invalid gene axis: ' + name)
    for name in ('spot_ids', 'section_ids'):
        if data[name].shape != (s,):
            raise ValueError('invalid spot axis: ' + name)
    bcount = len(data['bin_ids'])
    for name in ('bin_ids', 'bin_chromosomes', 'bin_starts', 'bin_ends', 'bin_gene_counts'):
        if data[name].shape != (bcount,):
            raise ValueError('invalid bin axis: ' + name)
    mapping = data['gene_to_bin']
    if mapping.dtype.kind not in 'iu' or (g and (mapping.min() < 0 or mapping.max() >= bcount)):
        raise ValueError('invalid host gene mapping')
    if np.unique(data['gene_ids']).size != g:
        raise ValueError('gene IDs must be unique')
    if not np.array_equal(np.bincount(mapping.astype(np.int64), minlength=bcount), data['bin_gene_counts']):
        raise ValueError('bin gene counts disagree with host map')
    if bcount and np.any(data['bin_gene_counts'] <= 0):
        raise ValueError('empty host bin')
    if g and not np.array_equal(data['chromosomes'], data['bin_chromosomes'][mapping]):
        raise ValueError('host bin crosses chromosome')
    supplied = data['reference_mask'] if 'reference_mask' in data else np.zeros(s, dtype=bool)
    if supplied.shape != (s,) or supplied.dtype != np.bool_:
        raise ValueError('invalid supplied reference mask')
    order = np.lexsort((data['gene_ids'], mapping))
    sizes = np.asarray(data['bin_gene_counts'], dtype=np.int64)
    bins = np.split(order, np.cumsum(sizes)[:-1]) if bcount else []
    return counts, mask, supplied, order, bins


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    # Load only explicitly approved observation fields, never arbitrary extras.
    names = ('counts', 'count_mask', 'chromosomes', 'starts', 'ends', 'spot_ids',
             'section_ids', 'gene_ids', 'reference_mask', 'gene_to_bin', 'bin_ids',
             'bin_chromosomes', 'bin_starts', 'bin_ends', 'bin_gene_counts',
             'coordinates', 'spatial_valid_mask', 'image_rgb', 'image_coordinates',
             'image_available', 'image_mask')
    with np.load(args.input, allow_pickle=False) as archive:
        data = {name: archive[name] for name in names if name in archive}
    counts, mask, supplied, order, bins = validate(data)
    _, win = windows(data['bin_chromosomes'])
    scale, good = depth_and_scale(counts, mask, order)
    cal, r, call = calibrate(counts, mask, scale, good, order, bins, supplied, win)
    t = spatial(r, call, good, data)
    del r
    theta = smooth(t, call, win)
    changed = sum(np.count_nonzero(theta[i] != t[i]) for i in range(len(theta)))
    diagnostic(3, np.count_nonzero(call), np.count_nonzero(call), changed)
    del t
    labels = discover_clones(theta, call, cal)
    ids, scores = score_histories(theta, call, labels, cal, data['bin_chromosomes'])
    np.savez_compressed(args.output, relative_cna=theta, callable_mask=call,
                        clone_labels=labels, wgd_clone_ids=ids, wgd_score=scores,
                        normal_reference_mask=cal.references)


if __name__ == '__main__':
    main()
