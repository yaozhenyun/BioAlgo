#!/usr/bin/env python3
"""Screen, fuse and confirm relative RNA CNA groups; then score WGD history."""
import argparse
from bisect import bisect_left
import hashlib
import json
import math
import os
from typing import NamedTuple

for _thread_var in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
                    'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_thread_var] = '2'

import numpy as np
from scipy.special import logsumexp

ROW_TILE = 64
GENE_TILE = 256


def diagnostic(stage, mechanism_id, **fields):
    print('[bioalgo-diagnostic] ' + json.dumps(dict(stage=stage, mechanism_id=mechanism_id,
                                                  **fields), allow_nan=False, separators=(',', ':')))


def partition_trace(stage, labels, report):
    if report:
        print('[bioalgo-partition] ' + json.dumps({'stage': stage, 'labels': labels.astype(int).tolist()},
                                                   separators=(',', ':')))


def chunks(n):
    for i in range(0, n, ROW_TILE):
        yield slice(i, min(n, i + ROW_TILE))


def roles(supplied, spot_ids):
    role = np.zeros(len(supplied), dtype=np.int8)
    other = np.flatnonzero(~supplied)
    if len(other) >= 8:
        def key(i):
            value = spot_ids[i]
            text = bytes(value) if isinstance(value, (bytes, np.bytes_)) else str(value).encode('utf-8')
            return hashlib.sha256(text).digest(), i
        order = np.array(sorted(other, key=key), dtype=np.intp)
        role[order[6::8]] = 1
        role[order[7::8]] = 2
    return role


def host_walks(chromosomes):
    walks = {}
    for b, chrom in enumerate(chromosomes):
        walks.setdefault(chrom, []).append(b)
    blocks = []
    before = np.full(len(chromosomes), -1, dtype=np.intp)
    after = before.copy()
    for chrom, indices in walks.items():
        walk = np.asarray(indices, dtype=np.intp)
        before[walk[1:]] = walk[:-1]
        after[walk[:-1]] = walk[1:]
        for i in range(0, len(walk), 3):
            blocks.append((chrom, walk[i:i+3]))
    blocks.sort(key=lambda block: int(block[1][0]))
    return blocks, before, after


class PanelFit(NamedTuple):
    values: np.ndarray
    mass: np.ndarray
    offset: np.ndarray
    reference_count: np.ndarray


class Assay:
    def __init__(self, archive):
        self.counts = archive['counts']
        self.mask = archive['count_mask']
        self.s, self.g = self.counts.shape
        self.b = len(archive['bin_ids'])
        mapping = archive['gene_to_bin']
        order = np.lexsort((archive['gene_ids'], archive['ends'], archive['starts'], mapping))
        ordered_bins = mapping[order]
        edge = np.zeros(self.g, dtype=bool)
        if self.g:
            edge[0] = True
            edge[1:] = ordered_bins[1:] != ordered_bins[:-1]
        ordinal = np.arange(self.g, dtype=np.intp)
        panel_a = (ordinal - np.maximum.accumulate(np.where(edge, ordinal, 0))) % 2 == 0
        self.tiles = {}
        self.depths = {}
        for name, ids in (('A', order[panel_a]), ('B', order[~panel_a]), ('C', order)):
            tiles = []
            for start in range(0, len(ids), GENE_TILE):
                genes = ids[start:start+GENE_TILE]
                gb = mapping[genes]
                cuts = np.r_[0, 1 + np.flatnonzero(gb[1:] != gb[:-1])]
                tiles.append((genes, cuts, gb[cuts]))
            self.tiles[name] = tiles
            self.depths[name] = self.panel_depth(tiles)

    def panel_depth(self, tiles):
        depth = np.zeros(self.s, dtype=np.float64)
        for sl in chunks(self.s):
            for genes, _, _ in tiles:
                depth[sl] += np.sum(self.counts[sl, genes], axis=1, dtype=np.float64,
                                    where=self.mask[sl, genes])
        return depth

    def masses(self, name, pool, discovery):
        tiles = self.tiles[name]
        ng = sum(len(tile[0]) for tile in tiles)
        mass = np.empty(ng, dtype=np.float64)
        if not ng:
            return mass
        depth = self.depths[name]
        donors = np.flatnonzero(discovery & (depth > 0))
        pool_donors = pool[donors]
        start = 0
        for genes, _, _ in tiles:
            sums_d = np.zeros(len(genes), dtype=np.float64)
            sums_u = sums_d.copy()
            ns_d = np.zeros(len(genes), dtype=np.int64)
            ns_u = ns_d.copy()
            for sl in chunks(len(donors)):
                rows = donors[sl]
                grid = np.ix_(rows, genes)
                observed = self.mask[grid]
                frac = np.zeros(observed.shape, dtype=np.float64)
                np.divide(self.counts[grid], depth[rows, None], out=frac, where=observed)
                sums_d += np.sum(frac, axis=0)
                ns_d += np.sum(observed, axis=0)
                used = pool_donors[sl, None]
                sums_u += np.sum(frac, axis=0, where=used)
                ns_u += np.sum(observed & used, axis=0)
            q = mass[start:start+len(genes)]
            q.fill(1.0 / ng)
            np.divide(sums_d, ns_d, out=q, where=ns_d > 0)
            np.divide(sums_u, ns_u, out=q, where=ns_u > 0)
            q += 0.01 / ng
            start += len(genes)
        mass /= np.sum(mass, dtype=np.float64)
        return mass

    def ratios(self, name, mass, rows=None):
        depth = self.depths[name]
        tiles = self.tiles[name]
        n = self.s if rows is None else len(rows)
        r = np.full((n, self.b), np.nan, dtype=np.float32)
        if not tiles:
            return r
        for sl in chunks(n):
            take = sl if rows is None else rows[sl]
            di = depth[take]
            if not np.any(di > 0):
                continue
            y = np.zeros((len(di), self.b), dtype=np.float64)
            m = np.zeros_like(y)
            start = 0
            for genes, cuts, bins in tiles:
                ix = (take, genes) if isinstance(take, slice) else np.ix_(take, genes)
                mask = self.mask[ix]
                counts = self.counts[ix]
                q = mass[start:start+len(genes)]
                y[:, bins] += np.add.reduceat(np.where(mask, counts, 0), cuts, axis=1,
                                              dtype=np.float64)
                m[:, bins] += np.add.reduceat(np.where(mask, q, 0.0), cuts, axis=1)
                start += len(genes)
            ok = (di[:, None] > 0) & (m > 0)
            total = m.sum(axis=1)
            scale = np.divide(di, total, out=np.zeros_like(di), where=total > 0)
            m *= scale[:, None]
            m += 0.5
            y += 0.5
            y /= m
            np.log2(y, out=y)
            y[~ok] = np.nan
            r[sl] = y
        return r


def center(values, reference, discovery):
    offset = np.zeros(values.shape[1], dtype=np.float64)
    nref = np.zeros(values.shape[1], dtype=np.intp)
    for b in range(values.shape[1]):
        col = values[:, b]
        finite = np.isfinite(col)
        by_ref = col[finite & reference]
        nref[b] = len(by_ref)
        sample = by_ref if len(by_ref) else col[finite & discovery]
        if len(sample):
            offset[b] = np.median(sample.astype(np.float64))
            np.subtract(col, offset[b], out=col, dtype=np.float64)
    return offset, nref


class Reference:
    def __init__(self, assay, discovery, used):
        self.assay = assay
        self.discovery = discovery
        self.used = used

    def calibrate(self, name):
        mass = self.assay.masses(name, self.used, self.discovery)
        values = self.assay.ratios(name, mass)
        offset, count = center(values, self.used, self.discovery)
        return PanelFit(values, mass, offset, count)


def block_value(matrix, bins, rows=None, min_support=None, supported=None):
    need = min(2, len(bins)) if min_support is None else min_support
    if supported is not None:
        bins = bins[supported[bins]]
    n = matrix.shape[0] if rows is None else len(rows)
    if len(bins) < need:
        return np.full(n, np.nan, dtype=np.float64)
    vals = matrix[:, bins] if rows is None else matrix[np.ix_(rows, bins)]
    finite = np.isfinite(vals)
    count = finite.sum(axis=1)
    total = np.sum(vals, axis=1, where=finite, dtype=np.float64)
    return np.divide(total, count, out=np.full(n, np.nan, dtype=np.float64), where=count >= need)


def quiet_statistic(values, blocks):
    n = values.shape[0]
    top = np.full((n, 5), -np.inf, dtype=np.float64)
    support = np.zeros(n, dtype=np.intp)
    for _, bins in blocks:
        if len(bins) < 2:
            continue
        val = block_value(values, bins)
        ok = np.isfinite(val)
        support += ok
        np.maximum(top[:, 0], np.where(ok, np.abs(val), -np.inf), out=top[:, 0])
        top.sort(axis=1)
    h = np.full(n, np.nan, dtype=np.float64)
    i = np.flatnonzero(support)
    k = np.minimum(5, support[i])
    h[i] = 0.5 * (top[i, 5-k+(k-1)//2] + top[i, 5-k+k//2])
    return h, support


def coherent_contrast(values, blocks, quiet, others):
    # Exact intersections of signed row sets; no dense block-pair table.
    previous = {}
    for chrom, bins in blocks:
        if len(bins) < 2:
            continue
        z = block_value(values, bins, quiet)
        z = z[np.isfinite(z)]
        if len(z) < 3:
            continue
        d = block_value(values, bins, others) - np.median(z)
        for mask in (d >= 0.35, d <= -0.35):
            if np.count_nonzero(mask) < 3:
                continue
            bits = int.from_bytes(np.packbits(mask).tobytes(), 'little')
            for prior_chrom, group in previous.items():
                if prior_chrom != chrom and any((bits & prev).bit_count() >= 3 for prev in group):
                    return True
            previous.setdefault(chrom, []).append(bits)
    return False


def fit_reference(assay, supplied, discovery, blocks):
    positive = assay.depths['C'] > 0
    supplied_mode = bool(np.any(supplied))
    provisional = (supplied if supplied_mode else discovery) & positive
    drows = np.flatnonzero(discovery)
    q = assay.masses('A', provisional, discovery)
    temp = assay.ratios('A', q, drows)
    center(temp, provisional[drows], np.ones(len(drows), dtype=bool))
    h, support = quiet_statistic(temp, blocks)
    used_d = provisional[drows].copy()
    usable = used_d & np.isfinite(h)
    hs = h[usable]
    if supplied_mode:
        if len(hs) >= 5:
            mid = np.median(hs)
            cutoff = max(0.45, float(mid + 3 * 1.4826 * np.median(np.abs(hs - mid))))
            used_d &= ~(usable & (h > cutoff))
        # Supplied trim: count only removals from the untrimmed reference mask.
        removed = int(np.count_nonzero(provisional[drows] & ~used_d))
    else:
        quiet = np.flatnonzero(usable & (h <= 0.25) & (support >= 4))
        used_d.fill(False)
        if len(quiet) >= 4 and 3 * len(quiet) >= len(hs):
            mask = np.ones(len(drows), dtype=bool)
            mask[quiet] = False
            others = np.flatnonzero(mask & positive[drows])
            if len(others) >= 3 and coherent_contrast(temp, blocks, quiet, others):
                used_d[quiet] = True
    used = np.zeros(assay.s, dtype=bool)
    used[drows] = used_d
    selected = int(np.count_nonzero(used))
    eligible = int(np.count_nonzero(provisional))
    if supplied_mode:
        diagnostic('intervention', 0, selected=selected, eligible=eligible, changed=removed)
    else:
        # Discovery pool is eligibility only; inferred membership starts empty.
        diagnostic('intervention', 9, selected=selected, eligible=eligible, changed=selected)
    return Reference(assay, discovery, used)


def select_blocks(values, blocks, discovery):
    drows = np.flatnonzero(discovery)
    spreads = []
    for block in blocks:
        z = block_value(values, block[1], drows)
        z = z[np.isfinite(z)]
        if len(z) >= 4:
            q = np.quantile(z, (0.25, 0.75))
            spreads.append((float(q[1] - q[0]), block))
    spreads.sort(key=lambda item: (-item[0], int(item[1][1][0])))
    head = [b for _, b in spreads[:24]]
    rest = sorted((b for _, b in spreads[24:]), key=lambda b: int(b[1][0]))
    if len(rest) > 24:
        rest = [rest[(j * (len(rest) - 1)) // 23] for j in range(24)]
    return head + rest


def block_matrix(values, blocks, rows=None, min_support=None, supported=None, features=False):
    out = np.empty((values.shape[0] if rows is None else len(rows), len(blocks)), dtype=np.float32)
    for j, (_, bins) in enumerate(blocks):
        z = block_value(values, bins, rows=rows, min_support=min_support, supported=supported)
        if features:
            z /= 0.35
            np.clip(z, -4.0, 4.0, out=z)
        out[:, j] = z
    return out


def image_features(archive, discovery):
    s = len(discovery)
    result = np.full((s, 10), np.nan, dtype=np.float32)
    if not bool(archive.get('image_available', False)):
        return result, 0
    rgb = archive['image_rgb']
    height, width = rgb.shape[:2]
    if not height or not width:
        return result, 0
    xy = archive['image_coordinates']
    valid = (archive['image_mask'] & np.isfinite(xy).all(axis=1) &
             (xy[:, 0] >= 0) & (xy[:, 0] < width) & (xy[:, 1] >= 0) & (xy[:, 1] < height))
    lut = -np.log((np.arange(256, dtype=np.float64) + 1) / 256)
    axes = np.array([[0.65, 0.70, 0.29], [0.07, 0.99, 0.11]], dtype=np.float64)
    axes /= np.linalg.norm(axes, axis=1)[:, None]
    for i in np.flatnonzero(valid):
        x = min(width - 1, math.floor(float(xy[i, 0]) + 0.5))
        y = min(height - 1, math.floor(float(xy[i, 1]) + 0.5))
        descriptor = []
        for radius in (8, 24):
            od = lut[rgb[max(0, y-radius):min(height, y+radius+1),
                         max(0, x-radius):min(width, x+radius+1)]]
            density = od.sum(axis=2)
            good = (density >= 0.15) & (density <= 7)
            if np.count_nonzero(good) < 16:
                break
            horizontal = good[:, :-1] & good[:, 1:]
            vertical = good[:-1, :] & good[1:, :]
            pairs = np.count_nonzero(horizontal) + np.count_nonzero(vertical)
            if not pairs:
                break
            stains = np.einsum('hwc,jc->hwj', od, axes)
            pix = stains[good]
            first = stains[:, :, 0]
            diff = (np.abs(np.diff(first, axis=1))[horizontal].sum() +
                    np.abs(np.diff(first, axis=0))[vertical].sum()) / pairs
            mean = pix.mean(axis=0)
            sd = pix.std(axis=0)
            descriptor.extend((mean[0], sd[0], mean[1], sd[1], diff))
        if len(descriptor) == 10:
            result[i] = descriptor
    eligible = np.isfinite(result[:, 0])
    count = int(np.count_nonzero(eligible))
    donors = result[eligible & discovery].astype(np.float64)
    if len(donors) < 4:
        result.fill(np.nan)
    else:
        median = np.median(donors, axis=0)
        scale = np.maximum(0.05, 1.4826 * np.median(np.abs(donors - median), axis=0))
        for sl in chunks(s):
            result[sl] = np.clip((result[sl] - median) / scale, -3, 3)
    return result, count


def donor_graph(features, discovery, positive, sections, coords, spatial_valid, histology):
    s, length = features.shape
    neighbors = np.full((s, 8), -1, dtype=np.int32)
    weights = np.zeros((s, 8), dtype=np.float32)
    eligible = selected = changed = 0
    if length < 2:
        return neighbors, weights, (eligible, selected, changed)
    valid = spatial_valid & np.isfinite(coords).all(axis=1)
    image_good = np.isfinite(histology[:, 0])
    by_section = {}
    for i in np.flatnonzero(valid):
        by_section.setdefault(sections[i], []).append(int(i))
    for queries in by_section.values():
        valid_d = [i for i in queries if discovery[i]]
        donors = [i for i in valid_d if positive[i]]
        if not donors:
            continue
        s_d = max(1.0, float(np.max(np.abs(coords[valid_d]))))
        keys = [sorted((float(coords[i, axis]), i) for i in donors) for axis in (0, 1)]
        for i in queries:
            candidates = set()
            for axis in (0, 1):
                target = (float(coords[i, axis]), i)
                ordered = keys[axis]
                j = bisect_left(ordered, target)
                start_right = j + int(j < len(ordered) and ordered[j] == target)
                candidates.update(k for _, k in ordered[max(0, j-16):j])
                candidates.update(k for _, k in ordered[start_right:start_right+16])
            if not candidates:
                continue
            ids = np.asarray(sorted(candidates), dtype=np.intp)
            s_i = s_d if discovery[i] else max(s_d, abs(float(coords[i, 0])), abs(float(coords[i, 1])))
            dif = coords[ids].astype(np.float64) / s_i - coords[i].astype(np.float64) / s_i
            dist = np.hypot(dif[:, 0], dif[:, 1])
            close = np.lexsort((ids, dist))[:8]
            ids, dist = ids[close], dist[close]
            far = max(float(dist[-1]), 1e-12)
            diff = features[i].astype(np.float64) - features[ids]
            common = np.isfinite(diff)
            n = common.sum(axis=1)
            sq = np.sum(diff * diff, axis=1, where=common)
            mse = np.divide(sq, n, out=np.full(len(n), np.inf), where=n >= 2)
            keep = mse <= 4.0
            ids = ids[keep]
            base = np.exp(-dist[keep] / far - 0.5 * mse[keep])
            w = base.copy()
            hvalid = image_good[ids] & image_good[i]
            if np.any(hvalid):
                dh = histology[ids[hvalid]].astype(np.float64) - histology[i]
                w[hvalid] *= 0.25 + 0.75 * np.exp(-0.5 * np.mean(dh * dh, axis=1))
            outw = w.astype(np.float32)
            neighbors[i, :len(ids)] = ids
            weights[i, :len(ids)] = outw
            eligible += len(ids)
            selected += int(np.count_nonzero(hvalid))
            changed += int(np.count_nonzero(outw != base.astype(np.float32)))
    return neighbors, weights, (eligible, selected, changed)


def weighted_blend(matrix, neighbors, weights, fraction):
    eligible = selected = changed = 0
    abs_change = 0.0
    active = bool(np.any(weights > 0))
    out = np.empty_like(matrix) if active else matrix
    for sl in chunks(len(matrix)):
        own = matrix[sl]
        ok = np.isfinite(own)
        eligible += int(np.count_nonzero(ok))
        if not active:
            continue
        out[sl] = own
        total = np.zeros(own.shape, dtype=np.float64)
        den = np.zeros_like(total)
        for k in range(neighbors.shape[1]):
            w = weights[sl, k]
            ix = np.flatnonzero(w > 0)
            if not len(ix):
                continue
            z = matrix[neighbors[sl, k][ix]]
            good = np.isfinite(z)
            wk = w[ix, None].astype(np.float64)
            total[ix] += wk * np.where(good, z, 0.0)
            den[ix] += wk * good
        use = ok & (den > 0)
        new = (1 - fraction) * own[use] + fraction * (total[use] / den[use])
        out[sl][use] = new
        new_stored = out[sl][use]
        selected += int(np.count_nonzero(use))
        changed += int(np.count_nonzero(new_stored != own[use]))
        abs_change += float(np.sum(np.abs(new_stored.astype(np.float64) - own[use])))
    return out, (eligible, selected, changed, abs_change)


def blend_log(mechanism, stats):
    eligible, selected, changed, absolute = stats
    diagnostic('intervention', mechanism, eligible=eligible, selected=selected, changed=changed,
               mean_absolute_change=absolute / eligible if eligible else 0.0)


def second_feature(matrix):
    score = np.full(len(matrix), -np.inf, dtype=np.float64)
    if matrix.shape[1] >= 2:
        for sl in chunks(len(matrix)):
            z = matrix[sl]
            ab = np.where(np.isfinite(z), np.abs(z), -np.inf)
            score[sl] = np.partition(ab, -2, axis=1)[:, -2]
    return score


def tumor_screen(raw, fused, used):
    a = second_feature(raw)
    ap = second_feature(fused)
    r = a[used & np.isfinite(a)]
    t = max(0.75, 0.15 + float(np.quantile(r, 0.95))) if len(r) >= 4 else 0.75
    screen = (~used) & ((a >= t) | ((a >= t / 2) & (ap >= t)))
    return screen, t, int(np.count_nonzero(screen & (a < t)))


def fit_centers(matrix, rows, labels, k):
    sums = np.zeros((k, matrix.shape[1]), dtype=np.float64)
    den = np.zeros_like(sums)
    for sl in chunks(len(rows)):
        z = matrix[rows[sl]]
        ok = np.isfinite(z)
        n = np.maximum(1, ok.sum(axis=1))
        np.add.at(sums, labels[sl], np.where(ok, z, 0.0) / n[:, None])
        np.add.at(den, labels[sl], ok / n[:, None])
    mask = den > 0
    np.divide(sums, den, out=sums, where=mask)
    return sums, mask


def distances(matrix_chunk, centers):
    ok = np.isfinite(matrix_chunk)
    n = ok.sum(axis=1)
    out = np.full((len(matrix_chunk), len(centers)), np.inf, dtype=np.float64)
    for c, center_value in enumerate(centers):
        err = matrix_chunk - center_value
        np.divide(np.sum(err * err, axis=1, where=ok), n, out=out[:, c], where=n > 0)
    return out


def nearest(matrix, rows, centers):
    labels = np.empty(len(rows), dtype=np.int8)
    for sl in chunks(len(rows)):
        labels[sl] = np.argmin(distances(matrix[rows[sl]], centers), axis=1)
    return labels


def seed_centers(matrix, rows, maximum):
    nearer = np.empty(len(rows), dtype=np.float64)
    center = np.zeros((1, matrix.shape[1]), dtype=np.float64)
    for sl in chunks(len(rows)):
        nearer[sl] = distances(matrix[rows[sl]], center)[:, 0]
    seeds = np.empty((maximum, matrix.shape[1]), dtype=np.float64)
    picked = np.zeros(len(rows), dtype=bool)
    for j in range(maximum):
        k = int(np.argmax(nearer))
        z = matrix[rows[k]]
        seeds[j] = np.where(np.isfinite(z), z, 0.0)
        picked[k] = True
        for sl in chunks(len(rows)):
            d = distances(matrix[rows[sl]], seeds[j:j+1])[:, 0]
            if j == 0:
                nearer[sl] = d
            else:
                np.minimum(nearer[sl], d, out=nearer[sl])
        nearer[picked] = -np.inf
    return seeds


def proposal(raw, fused, screen, discovery):
    rows = np.flatnonzero(screen & discovery)
    maximum = min(8, len(rows) // 6)
    assigned = np.full(len(screen), -1, dtype=np.int8)
    if maximum == 0:
        return assigned, 0, 0
    best_key = None
    survived = 0
    chosen = None
    for route, matrix in enumerate((fused, raw)):
        seeds = seed_centers(matrix, rows, maximum)
        for k in range(1, maximum+1):
            center_values = seeds[:k]
            previous = None
            for _ in range(12):
                labels = nearest(matrix, rows, center_values)
                if previous is not None and np.array_equal(previous, labels):
                    break
                center_values, _ = fit_centers(matrix, rows, labels, k)
                previous = labels
            if np.any(np.bincount(labels, minlength=k) < 6):
                continue
            survived += 1
            raw_centers, _ = fit_centers(raw, rows, labels, k)
            raw_error = 0.0
            for sl in chunks(len(rows)):
                z = raw[rows[sl]]
                err = z - raw_centers[labels[sl]]
                good = np.isfinite(z)
                raw_error += float(np.sum(np.sum(err * err, axis=1, where=good) / good.sum(axis=1)))
            key = (raw_error / len(rows) + 0.03 * (k-1), k, route)
            if (best_key is None or key < best_key or
                    (key == best_key and tuple(labels) < tuple(chosen[0]))):
                best_key = key
                chosen = (labels, center_values, route)
    if chosen is not None:
        labels, means, route = chosen
        assigned[rows] = labels
        hold = np.flatnonzero(screen & ~discovery)
        assigned[hold] = nearest(fused if route == 0 else raw, hold, means)
    return assigned, 2 * maximum, survived


def active_groups(labels):
    return [int(i) for i in np.unique(labels) if i >= 0]


def group_stats(matrix, labels, eligible, groups):
    means = np.full((8, matrix.shape[1]), np.nan, dtype=np.float64)
    counts = np.zeros(means.shape, dtype=np.intp)
    for k in groups:
        rows = np.flatnonzero(eligible & (labels == k))
        for sl in chunks(len(rows)):
            x = matrix[rows[sl]]
            good = np.isfinite(x)
            counts[k] += good.sum(axis=0)
            np.add(means[k], np.sum(x, axis=0, where=good, dtype=np.float64),
                   out=means[k], where=counts[k] < 0) if False else None
        # Separate sum and count, with bounded row scratch and a shared support mask.
        total = np.zeros(matrix.shape[1], dtype=np.float64)
        for sl in chunks(len(rows)):
            x = matrix[rows[sl]]
            total += np.sum(x, axis=0, where=np.isfinite(x), dtype=np.float64)
        np.divide(total, counts[k], out=means[k], where=counts[k] >= 3)
    return means, counts


def concordant(a, b, c=None):
    if c is None:
        return ((a >= 0.20) & (b >= 0.20)) | ((a <= -0.20) & (b <= -0.20))
    return (((a >= 0.20) & (b >= 0.20) & (c >= 0.20)) |
            ((a <= -0.20) & (b <= -0.20) & (c <= -0.20)))


def error_gain(matrix, rows, separate, alternative, usable):
    if not np.any(usable) or len(rows) < 3:
        return False
    count = 0
    gain = 0.0
    for sl in chunks(len(rows)):
        z = matrix[rows[sl]]
        good = np.isfinite(z) & usable
        n = good.sum(axis=1)
        change = (z - alternative)**2 - (z - separate)**2
        sums = np.sum(change, axis=1, where=good, dtype=np.float64)
        keep = n > 0
        count += int(np.count_nonzero(keep))
        gain += float(np.sum(sums[keep] / n[keep]))
    return count >= 3 and gain / count > 0.015


def confirm(proposed, role, a, b, blocks, reference):
    out = proposed.copy()
    groups = active_groups(out)
    if not groups:
        return out, 0, 0
    rows = np.flatnonzero((proposed >= 0) & (role != 2))
    d = role[rows] == 0
    v = role[rows] == 1
    a_obs = block_matrix(a.values, blocks, rows=rows, min_support=2)
    b_obs = block_matrix(b.values, blocks, rows=rows, min_support=2)
    attempts = merges = 0
    while len(groups) >= 2:
        labs = out[rows]
        a_d, _ = group_stats(a_obs, labs, d, groups)
        b_d, b_n = group_stats(b_obs, labs, d, groups)
        b_v, _ = group_stats(b_obs, labs, v, groups)
        failure = None
        for i, g in enumerate(groups):
            for h in groups[i+1:]:
                attempts += 1
                common = np.isfinite(b_d[g]) & np.isfinite(b_d[h])
                passes = np.any(common & concordant(a_d[g]-a_d[h], b_d[g]-b_d[h], b_v[g]-b_v[h]))
                if passes:
                    pooled = np.full(len(blocks), np.nan, dtype=np.float64)
                    pooled[common] = ((b_d[g, common] * b_n[g, common] + b_d[h, common] * b_n[h, common]) /
                                      (b_n[g, common] + b_n[h, common]))
                    for k in (g, h):
                        if not error_gain(b_obs, np.flatnonzero(v & (labs == k)), b_d[k], pooled, common):
                            passes = False
                            break
                if not passes:
                    failure = (g, h)
                    break
            if failure is not None:
                break
        if failure is None:
            break
        g, h = failure
        out[out == h] = g
        groups.remove(h)
        merges += 1
    if not np.any(reference.used):
        if len(groups) == 1:
            out.fill(-1)
        return out, attempts, merges
    # The absolute test keeps the D A block definitions; B is remeasured on replicated bins.
    del b_obs
    b_obs = block_matrix(b.values, blocks, rows=rows, min_support=2, supported=b.reference_count >= 2)
    labs = out[rows]
    a_d, _ = group_stats(a_obs, labs, d, groups)
    b_d, _ = group_stats(b_obs, labs, d, groups)
    b_v, _ = group_stats(b_obs, labs, v, groups)
    for g in groups:
        common = np.isfinite(b_d[g])
        passed = (np.any(common & concordant(a_d[g], b_d[g], b_v[g])) and
                  error_gain(b_obs, np.flatnonzero(v & (labs == g)), b_d[g], 0.0, common))
        if not passed:
            out[out == g] = -1
    return out, attempts, merges


def choose_group(scores, delta, groups):
    i = np.arange(len(scores))
    j = np.argmin(scores, axis=1)
    best = scores[i, j]
    ok = np.isfinite(best) & (delta[i, j] <= 2.25)
    if len(groups) > 1 and np.any(ok):
        second = np.partition(scores, 1, axis=1)[:, 1]
        ok[ok] = (second[ok] - best[ok]) >= 0.10
    labels = np.full(len(scores), -1, dtype=np.int8)
    labels[ok] = groups[j[ok]]
    return labels


def reassign(raw, fused, rows, discovery, labels, groups, neighbors, weights):
    assigned = np.full(len(rows), -1, dtype=np.int8)
    novote = assigned.copy()
    vote_count = viable_count = 0
    if not len(groups) or not len(rows):
        return assigned, novote, vote_count, viable_count
    groups = np.asarray(groups, dtype=np.int8)
    donors = np.flatnonzero(discovery & np.isin(labels, groups))
    which = np.searchsorted(groups, labels[donors])
    raw_c, raw_support = fit_centers(raw, donors, which, len(groups))
    fuse_c, fuse_support = fit_centers(fused, donors, which, len(groups))
    support = raw_support & fuse_support
    for sl in chunks(len(rows)):
        query = rows[sl]
        ok = np.isfinite(raw[query])
        delta = 0.5 * (distances(raw[query], raw_c) + distances(fused[query], fuse_c))
        for k in range(len(groups)):
            delta[(ok & support[k]).sum(axis=1) < 2, k] = np.inf
        ix = neighbors[query]
        edge_label = labels[np.maximum(ix, 0)]
        wk = weights[query].astype(np.float64)
        vote = np.column_stack([np.sum(wk, axis=1, where=edge_label == k) for k in groups])
        den = vote.sum(axis=1)
        np.divide(vote, den[:, None], out=vote, where=den[:, None] > 0)
        viable = np.isfinite(delta).any(axis=1)
        vote_count += int(np.count_nonzero(viable & (den > 0)))
        viable_count += int(np.count_nonzero(viable))
        novote[sl] = choose_group(delta, delta, groups)
        assigned[sl] = choose_group(delta - 0.30 * vote, delta, groups)
    return assigned, novote, vote_count, viable_count


def fixed_profile_audit(a, b, raw, fused, blocks, role, screen, proposed, neighbors, weights):
    """Registered observational diagnostic; no return value is used for prediction."""
    groups = active_groups(proposed)
    summary = {'eligible': 0, 'correct_changes': 0, 'worse_changes': 0,
               'changed': 0, 'mean_vote_b_error': None, 'mean_no_vote_b_error': None}
    if len(groups) < 2:
        return summary
    discovery = role == 0
    drows = np.flatnonzero(discovery & (proposed >= 0))
    da = proposed[drows]
    centers, support = fit_centers(raw, drows, np.searchsorted(groups, da), len(groups))
    a_d = np.full((len(groups), len(blocks)), np.nan)
    b_d = a_d.copy()
    counts = np.zeros(b_d.shape, dtype=np.intp)
    for j, (_, bins) in enumerate(blocks):
        za = block_value(a.values, bins, rows=drows, min_support=2)
        zb = block_value(b.values, bins, rows=drows, min_support=2)
        for k, group in enumerate(groups):
            for z, table in ((za, a_d), (zb, b_d)):
                members = (da == group) & np.isfinite(z)
                c = int(np.count_nonzero(members))
                if c >= 3:
                    table[k, j] = np.mean(z[members])
                    if table is b_d:
                        counts[k, j] = c
    best = None
    for i in range(len(groups)):
        for j in range(i+1, len(groups)):
            ok = support[i] & support[j]
            if not np.any(ok) or not np.any(concordant(a_d[i]-a_d[j], b_d[i]-b_d[j])):
                continue
            distance = np.mean((centers[i, ok]-centers[j, ok])**2)
            key = (distance, i, j)
            if distance > 0 and (best is None or key < best):
                best = key
    if best is None:
        return summary
    _, i, j = best
    pair = np.asarray([groups[i], groups[j]], dtype=np.int8)
    t = np.flatnonzero(screen & (role == 2))
    supported = support[i] & support[j]
    kept = np.zeros(len(t), dtype=bool)
    for sl in chunks(len(t)):
        kept[sl] = (np.isfinite(raw[t[sl]]) & supported).sum(axis=1) >= 2
    t = t[kept]
    error = np.zeros((len(t), 3), dtype=np.float64)
    n = np.zeros(len(t), dtype=np.intp)
    for block in np.flatnonzero(np.isfinite(b_d[i]) & np.isfinite(b_d[j])):
        z = block_value(b.values, blocks[block][1], rows=t, min_support=2)
        good = np.isfinite(z)
        n += good
        l, r = b_d[i, block], b_d[j, block]
        pooled = (l * counts[i, block] + r * counts[j, block]) / (counts[i, block] + counts[j, block])
        error[good] += (z[good, None] - np.array([l, r, pooled]))**2
    valid = n > 0
    if not np.any(valid):
        return summary
    t = t[valid]
    error = error[valid] / n[valid, None]
    yes, no, _, _ = reassign(raw, fused, t, discovery, proposed, pair, neighbors, weights)
    left_better = error[:, 0] < error[:, 1]
    right_better = error[:, 1] < error[:, 0]
    diff = yes != no
    correct = diff & (((yes == pair[0]) & left_better) | ((yes == pair[1]) & right_better))
    worse = diff & (((yes == pair[0]) & right_better) | ((yes == pair[1]) & left_better))
    def mean_error(labels):
        col = np.where(labels == pair[0], 0, np.where(labels == pair[1], 1, 2))
        return float(np.mean(error[np.arange(len(t)), col]))
    return {'eligible': len(t), 'correct_changes': int(np.count_nonzero(correct)),
            'worse_changes': int(np.count_nonzero(worse)), 'changed': int(np.count_nonzero(diff)),
            'mean_vote_b_error': mean_error(yes), 'mean_no_vote_b_error': mean_error(no)}


def history_evidence(values, chr_weight):
    log_prob = np.empty((2, 75), dtype=np.float64)
    prior = np.array([[1, 2, 7, 20, 7, 2, 1], [1, 6, 5, 20, 5, 6, 1]], dtype=np.float64)
    d_all = np.arange(-3, 4)
    j = 0
    for p in (2, 3, 4, 5, 6):
        keep = p + d_all >= 1
        d = d_all[keep]
        weights = prior[:, keep]
        log_weights = np.log(weights / weights.sum(axis=1)[:, None])
        for a in (-0.30, -0.15, 0.0, 0.15, 0.30):
            for t in (0.50, 0.75, 1.0):
                mu = a + np.log2(1 + t*d/p)
                total = np.zeros(2, dtype=np.float64)
                for sl in chunks(len(values)):
                    g = -0.5 * ((values[sl, None] - mu) / 0.18)**2
                    total += logsumexp(g[None, :, :] + log_weights[:, None, :], axis=2) @ chr_weight[sl]
                log_prob[:, j] = total
                j += 1
    log_evidence = logsumexp(log_prob, axis=1) - math.log(75)
    return float(log_evidence[1] - log_evidence[0])


def history_scores(reference, a, b, blocks, labels, ids):
    scores = np.full(len(ids), np.nan, dtype=np.float64)
    tested = changed = coverage = 0
    if len(ids) > 0 and np.count_nonzero(reference.used) >= 2:
        a_support = a.reference_count >= 2
        b_support = b.reference_count >= 2
        for k in ids:
            rows = np.flatnonzero(labels == k)
            if len(rows) < 4:
                continue
            va, vb, chrs = [], [], []
            for chrom, bins in blocks:
                if (len(bins) < 2 or np.count_nonzero(a_support[bins]) < 2 or
                        np.count_nonzero(b_support[bins]) < 2):
                    continue
                z = block_value(a.values, bins, rows=rows, min_support=2, supported=a_support)
                q = block_value(b.values, bins, rows=rows, min_support=2, supported=b_support)
                z, q = z[np.isfinite(z)], q[np.isfinite(q)]
                if len(z) >= 4 and len(q) >= 4:
                    ma, mb = np.median(z), np.median(q)
                    if abs(ma - mb) <= 0.30:
                        va.append(ma)
                        vb.append(mb)
                        chrs.append(chrom)
            if len(va) < 4 or len(set(chrs)) < 2:
                continue
            coverage += 1
            scores[k] = 0.5
            va, vb = np.asarray(va), np.asarray(vb)
            signal = concordant(va, vb)
            if len({chrom for chrom, good in zip(chrs, signal) if good}) < 2:
                continue
            tested += 1
            count = {}
            for chrom in chrs:
                count[chrom] = 1 + count.get(chrom, 0)
            w = np.asarray([1.0 / count[chrom] for chrom in chrs])
            ea, eb = history_evidence(va, w), history_evidence(vb, w)
            strength = min(abs(ea), abs(eb))
            if ea * eb > 0 and strength >= math.log(2):
                logit = math.copysign(min(6.0, strength), ea)
                scores[k] = 1.0 / (1.0 + math.exp(-logit))
                changed += 1
    diagnostic('branch_coverage', 8, eligible=len(ids), selected=coverage)
    diagnostic('intervention', 8, eligible=len(ids), selected=tested, changed=changed)
    return scores


def cna_output(reference, before, after, neighbors, weights):
    panel = reference.calibrate('C')
    x = panel.values
    z = np.empty_like(x)
    walks = [(np.flatnonzero(links >= 0), links[links >= 0]) for links in (before, after)]
    for sl in chunks(len(x)):
        own = x[sl]
        total = 2.0 * own.astype(np.float64)
        den = np.full(own.shape, 2, dtype=np.uint8)
        for target, source in walks:
            val = own[:, source]
            ok = np.isfinite(val)
            total[:, target] += np.where(ok, val, 0.0)
            den[:, target] += ok
        total /= den
        z[sl] = total
    del panel, x
    out, stats = weighted_blend(z, neighbors, weights, 0.25)
    blend_log(6, stats)
    return out, np.isfinite(out)


def estimate(archive, audit=False):
    assay = Assay(archive)
    s = assay.s
    supplied = archive.get('reference_mask', np.zeros(s, dtype=bool))
    role = roles(supplied, archive['spot_ids'])
    discovery = role == 0
    blocks, before, after = host_walks(archive['bin_chromosomes'])
    reference = fit_reference(assay, supplied, discovery, blocks)
    a = reference.calibrate('A')
    kept = select_blocks(a.values, blocks, discovery)
    raw = block_matrix(a.values, kept, features=True)
    histology, image_count = image_features(archive, discovery)
    valid = archive.get('spatial_valid_mask', np.ones(s, dtype=bool))
    neighbors, weights, image_stats = donor_graph(raw, discovery, assay.depths['C'] > 0,
                                                   archive['section_ids'], archive['coordinates'], valid, histology)
    del histology
    diagnostic('branch_coverage', 2, selected=image_count, eligible=s)
    eligible, selected, changed = image_stats
    diagnostic('intervention', 2, eligible=eligible, selected=selected, changed=changed)
    fused, feature_stats = weighted_blend(raw, neighbors, weights, 0.50)
    blend_log(1, feature_stats)
    screen, threshold, assisted = tumor_screen(raw, fused, reference.used)
    screen_rows = np.flatnonzero(screen)
    diagnostic('intervention', 10, eligible=int(np.count_nonzero(~reference.used)),
               selected=assisted, changed=assisted, threshold=float(threshold))
    report = s <= 1024 and np.any(supplied)
    partition_trace('screen', screen, report)
    proposed, starts, fits = proposal(raw, fused, screen, discovery)
    partition_trace('proposed', proposed, report)
    diagnostic('branch_coverage', 3, eligible=starts, selected=fits)
    del raw, fused
    # No proposal can create a WGD row. The empty path need not materialize panel B.
    b = reference.calibrate('B') if np.any(proposed >= 0) else None
    if b is None:
        confirmed, tests, merges = proposed.copy(), 0, 0
    else:
        confirmed, tests, merges = confirm(proposed, role, a, b, kept, reference)
    partition_trace('confirmed', confirmed, report)
    diagnostic('branch_coverage', 4, eligible=tests, selected=merges)
    n_prop = int(np.count_nonzero(proposed >= 0))
    diagnostic('intervention', 4, eligible=n_prop, selected=n_prop,
               changed=int(np.count_nonzero(proposed != confirmed)))
    groups = active_groups(confirmed)
    audit_summary = None
    if groups or (audit and b is not None):
        raw = block_matrix(a.values, kept, features=True)
        fused, _ = weighted_blend(raw, neighbors, weights, 0.50)
        assigned, novote, voting, viable = reassign(raw, fused, screen_rows, discovery,
                                                     confirmed, groups, neighbors, weights)
        if audit:
            audit_summary = fixed_profile_audit(a, b, raw, fused, kept, role, screen, proposed, neighbors, weights)
        del raw, fused
    else:
        assigned = np.full(len(screen_rows), -1, dtype=np.int8)
        novote, voting, viable = assigned, 0, 0
    diagnostic('intervention', 5, eligible=len(screen_rows), selected=voting,
               changed=int(np.count_nonzero(assigned != novote)))
    diagnostic('intervention', 7, eligible=len(screen_rows), selected=viable,
               changed=int(np.count_nonzero(assigned != confirmed[screen_rows])))
    final = np.full(s, -1, dtype=np.int8)
    emitted = active_groups(assigned)
    for new, old in enumerate(emitted):
        final[screen_rows[assigned == old]] = new
    ids = np.arange(len(emitted), dtype=np.int8)
    wgd = history_scores(reference, a, b, blocks, final, ids)
    del a, b
    relative_cna, callable_mask = cna_output(reference, before, after, neighbors, weights)
    return dict(relative_cna=relative_cna, callable_mask=callable_mask, clone_labels=final,
                wgd_clone_ids=ids, wgd_score=wgd, normal_reference_mask=reference.used), audit_summary


def coordinate_isolation_regression():
    """Unexecuted unit-test entry for an orchestrated pre-measurement check."""
    discovery = np.array([True]*15 + [False]*2)
    raw = np.array([[0.55, 0.55], [0.962, 0.962], [0.962, 0.962]] +
                   [[1.4, 1.4]]*6 + [[-1.4, -1.4]]*6 + [[1.1, 1.1]]*2, dtype=np.float32)
    coords = np.column_stack((np.r_[0., 1., 2., np.arange(12), 1., 2.], np.zeros(17)))
    sections = np.array([0]*3 + [1]*12 + [0]*2)
    histology = np.full((17, 10), np.nan, dtype=np.float32)
    used = np.zeros(17, dtype=bool)
    def trial(co, valid):
        idx, w, _ = donor_graph(raw, discovery, ~used, sections, co, valid, histology)
        f, _ = weighted_blend(raw, idx, w, 0.50)
        screen, _, _ = tumor_screen(raw, f, used)
        labels, _, _ = proposal(raw, f, screen, discovery)
        return idx, w, f, screen, labels
    baseline = trial(coords, ~used)
    assert np.allclose(baseline[2][0], 0.756, rtol=0, atol=1e-6) and baseline[3][0]
    for i in (15, 16):
        move = coords.copy()
        move[i] = (1e14, 0)
        for state in (True, False):
            valid = ~used
            valid[i] = state
            trial_out = trial(move, valid)
            for expected, actual in zip(baseline, trial_out):
                assert np.array_equal(expected[discovery], actual[discovery], equal_nan=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    with np.load(args.input, allow_pickle=False) as archive:
        predictions, _ = estimate(archive)
    with open(args.output, 'wb') as stream:
        np.savez_compressed(stream, **predictions)


if __name__ == '__main__':
    main()
