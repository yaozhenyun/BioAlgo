"""Two-stage host-bin RNA CNA and model-conditional clone WGD."""
import argparse
from dataclasses import dataclass
from fractions import Fraction
import heapq
import json
import math

import numpy as np
from scipy.special import logsumexp


ROW = 128
GENE = 256
TILE = 512
BLOCK_ROWS = 4096
DIFF_TOL = 1e-6


def spans(n, step):
    for a in range(0, n, step):
        yield slice(a, min(n, a + step))


def row_step(width):
    return min(ROW, max(1, 131072 // max(1, width)))


def diagnostic(stage, mechanism, **fields):
    print('[bioalgo-diagnostic] ' + json.dumps(
        dict(stage=stage, mechanism_id=mechanism, **fields), allow_nan=False))


class Change:
    def __init__(self):
        self.eligible = 0
        self.selected = 0
        self.changed = 0
        self.absolute = 0.0

    def record(self, before, after):
        d = np.abs(np.subtract(after, before, dtype=np.float64))
        self.record_deltas(d)

    def record_deltas(self, d):
        self.selected += int(d.size)
        self.changed += int(np.count_nonzero(d > DIFF_TOL))
        self.absolute += float(np.sum(d, dtype=np.float64))

    def emit(self, mechanism):
        diagnostic('intervention', mechanism, eligible=int(self.eligible),
                   selected=int(self.selected), changed=int(self.changed),
                   mean_absolute_change=float(self.absolute / max(1, self.eligible)))


def bin_batches(order, sizes):
    """Greedily pack whole host bins in <=256 columns in canonical order."""
    starts = np.empty(sizes.size + 1, dtype=np.int64)
    starts[0] = 0
    np.cumsum(sizes, dtype=np.int64, out=starts[1:])
    first = 0
    while first < sizes.size:
        begin = int(starts[first])
        end = int(np.searchsorted(starts, begin + GENE, side='right') - 1)
        if end <= first:
            raise ValueError('host bin exceeds gather bound')
        yield (slice(first, end), order[begin:starts[end]], starts[first:end] - begin)
        first = end


def observed_bins(counts, mask, batches, bcount):
    shape = (counts.shape[0], bcount)
    xbin = np.empty(shape, dtype=np.float64)
    mbin = np.empty(shape, dtype=np.uint8)
    maxbin = 25  # host-defined upper bound, including partial bins
    for r in spans(shape[0], ROW):
        for b, cols, cuts in batches:
            observed = mask[r, cols]
            x = counts[r, cols]
            x[~observed] = 0
            if int(x.max(initial=0)) <= np.iinfo(np.int64).max // maxbin:
                total = np.add.reduceat(x, cuts, axis=1, dtype=np.int64)
            else:
                # Exact integer bin accumulation with two 32-bit limbs.
                u = x.astype(np.uint64, copy=False)
                lo = np.add.reduceat(u & np.uint64(0xffffffff), cuts, axis=1, dtype=np.uint64)
                hi = np.add.reduceat(u >> np.uint64(32), cuts, axis=1, dtype=np.uint64)
                # Carry low bits before converting the high limb to double.
                hi += lo >> np.uint64(32)
                lo &= np.uint64(0xffffffff)
                total = np.ldexp(hi.astype(np.float64), 32) + lo.astype(np.float64)
            xbin[r, b] = total
            mbin[r, b] = np.add.reduceat(observed, cuts, axis=1, dtype=np.int64)
    depth = np.sum(xbin, axis=1, dtype=np.float64)
    return xbin, mbin, depth


def profile_depth(profile, mask, depth, rows, order):
    d = np.zeros(depth.size, dtype=np.float64)
    for r in spans(rows.size, ROW):
        rr = rows[r]
        q = np.zeros(rr.size, dtype=np.float64)
        for c in spans(order.size, GENE):
            cc = order[c]
            q += np.sum(mask[np.ix_(rr, cc)] * profile[cc], axis=1, dtype=np.float64)
        d[rr] = depth[rr] / q
    return d


def profile_marginals(counts, mask, rows, order, d=None, pilot=None):
    g = order.size
    numerator = np.zeros(g, dtype=np.float64)
    denominator = np.zeros(g, dtype=np.float64) if d is not None else None
    for c in spans(g, GENE):
        cols = order[c]
        n = np.zeros(cols.size, dtype=np.float64)
        t = np.zeros_like(n)
        for r in spans(rows.size, ROW):
            rr = rows[r]
            ix = np.ix_(rr, cols)
            observed = mask[ix]
            x = counts[ix]
            x[~observed] = 0
            if pilot is not None:
                cap = 8.0 * d[rr, None] * pilot[cols] + 8.0
                x = np.minimum(x, cap)
            n += np.sum(x, axis=0, dtype=np.float64)
            if d is not None:
                t += np.sum(observed * d[rr, None], axis=0, dtype=np.float64)
        numerator[cols] = n
        if denominator is not None:
            denominator[cols] = t
    return numerator, denominator


def pilot_fit(counts, mask, depth, rows, order):
    q = np.full(order.size, 1.0 / order.size, dtype=np.float64)
    if not rows.size:
        return q, np.zeros_like(depth)
    counts_by_gene, _ = profile_marginals(counts, mask, rows, order)
    for _ in range(2):
        d = profile_depth(q, mask, depth, rows, order)
        t = np.zeros(order.size, dtype=np.float64)
        for c in spans(order.size, GENE):
            cc = order[c]
            acc = np.zeros(cc.size, dtype=np.float64)
            for r in spans(rows.size, ROW):
                rr = rows[r]
                acc += np.sum(mask[np.ix_(rr, cc)] * d[rr, None], axis=0, dtype=np.float64)
            t[cc] = acc
        q = (0.5 + counts_by_gene) / (max(1.0, float(np.median(d[rows]))) + t)
        q /= np.sum(q[order], dtype=np.float64)
    return q, profile_depth(q, mask, depth, rows, order)


def exposure_and_log(mask, batches, profile, depth, xbin, call):
    e = np.empty(xbin.shape, dtype=np.float64)
    l = np.zeros(xbin.shape, dtype=np.float32)
    for r in spans(depth.size, row_step(xbin.shape[1])):
        for b, cols, cuts in batches:
            mass = mask[r, cols] * profile[cols]
            e[r, b] = np.add.reduceat(mass, cuts, axis=1, dtype=np.float64)
        slab = e[r, :]
        d = depth[r]
        q = np.sum(slab, axis=1, dtype=np.float64)
        adjustment = np.divide(d, q, out=np.zeros_like(d), where=d > 0)
        slab *= adjustment[:, None]
        for i in range(r.start, r.stop):
            c = call[i]
            if not np.any(c):
                continue
            ex = e[i, c]
            values = np.log2((xbin[i, c] + 0.5) / (ex + 0.5))
            strong = ex >= 4.0
            center = np.median(values[strong]) if np.any(strong) else np.median(values)
            l[i, c] = values - center
    return e, l


def reliability(e, m, sizes):
    return (e / (e + 4.0)) * (m / sizes)


def genomic_mean(values, call, chrom, e=None, m=None, sizes=None, change=None):
    s, b = values.shape
    out = np.zeros_like(values)
    for rr in spans(s, ROW):
        for bb in spans(b, TILE):
            base = values[rr, bb].astype(np.float64)
            num, den = np.zeros_like(base), np.zeros_like(base)
            for offset in (0, -1, 1, -2, 2):
                a, z = max(bb.start, -offset), min(bb.stop, b - offset)
                if a >= z:
                    continue
                dst = slice(a - bb.start, z - bb.start)
                src = slice(a + offset, z + offset)
                same = chrom[a:z] == chrom[src]
                if not np.any(same):
                    continue
                donor = values[rr, src].astype(np.float64)
                weight = call[rr, src] & same
                if e is not None:
                    v = reliability(e[rr, src], m[rr, src], sizes[src])
                    weight = (weight * v * (2.0 ** (-abs(offset))) *
                              np.exp(-np.abs(base[:, dst] - donor) / 0.55))
                num[:, dst] += weight * donor
                den[:, dst] += weight
            c = call[rr, bb]
            out[rr, bb] = np.divide(num, den, out=np.zeros_like(num), where=c)
            if change is not None:
                change.record(base[c], out[rr, bb][c])
    return out


def reference_mask(pilot_e, pilot_l, call, chrom, depth, supplied):
    local = genomic_mean(pilot_l, call, chrom)
    s = depth.size
    positive = depth > 0
    activity = np.full(s, np.nan, dtype=np.float64)
    readable = np.zeros(s, dtype=bool)
    for i in np.flatnonzero(positive):
        c = call[i]
        activity[i] = np.quantile(np.abs(local[i, c].astype(np.float64)), 0.75)
        readable[i] = np.count_nonzero(pilot_e[i, c] >= 4.0) >= 4
    if np.any(supplied):
        r = supplied & positive
        if np.count_nonzero(r) >= 3:
            a = activity[r]
            center = np.median(a)
            cutoff = center + max(0.12, 3.0 * 1.4826 * np.median(np.abs(a - center)))
            r &= activity <= cutoff
        return r
    low = readable & (activity <= 0.18)
    contrast = readable & (activity >= 0.34)
    if np.count_nonzero(low) >= 8 and np.count_nonzero(contrast) >= 4:
        return low
    return np.zeros(s, dtype=bool)


@dataclass
class Calibration:
    used: np.ndarray
    exposure: np.ndarray
    y: np.ndarray
    sigma: np.ndarray


def calibrate(counts, mask, order, batches, chrom, depth, xbin, call, supplied, change):
    positive = np.flatnonzero(depth > 0)
    q, d = pilot_fit(counts, mask, depth, positive, order)
    exposure, pilot_l = exposure_and_log(mask, batches, q, depth, xbin, call)
    used = reference_mask(exposure, pilot_l, call, chrom, depth, supplied)
    refs = np.flatnonzero(used)
    sigma = np.full(xbin.shape[1], 0.15, dtype=np.float64)
    if not refs.size:
        np.clip(pilot_l, -2.0, 2.0, out=pilot_l)
        return Calibration(used, exposure, pilot_l, sigma)
    del exposure
    tau = max(1.0, 0.25 * float(np.median(d[refs])))
    n, t = profile_marginals(counts, mask, refs, order, d=d, pilot=q)
    p = np.where(t > 0.0, (tau * q + n) / (tau + t), q)
    p /= np.sum(p[order], dtype=np.float64)
    exposure, y = exposure_and_log(mask, batches, p, depth, xbin, call)
    h = np.zeros_like(sigma)
    for b in range(sigma.size):
        vals = y[refs[call[refs, b]], b].astype(np.float64)
        if vals.size:
            location = np.median(vals)
            h[b] = location * vals.size / (vals.size + 3.0)
            if vals.size >= 3:
                sigma[b] = max(0.08, 1.4826 * np.median(np.abs(vals - location)))
    for rr in spans(y.shape[0], ROW):
        for bb in spans(y.shape[1], TILE):
            c = call[rr, bb]
            y[rr, bb] = np.clip(y[rr, bb] - h[bb], -2.0, 2.0)
            change.record(np.clip(pilot_l[rr, bb][c], -2.0, 2.0), y[rr, bb][c])
    return Calibration(used, exposure, y, sigma)


def shrink(values, delta):
    return np.sign(values) * np.maximum(0.0, np.abs(values) - delta)


def equal_groups(ids, values):
    """Group row indices by actual ID; ties keep the incoming order."""
    ordered = ids[np.argsort(values, kind='stable')]
    sorted_values = values[np.argsort(values, kind='stable')] if False else None
    # The incoming values are aligned to ids, not necessarily to a full axis.
    return ordered


def runs(values):
    if values.size:
        boundaries = np.flatnonzero(values[1:] != values[:-1]) + 1
        first = 0
        for last in boundaries:
            yield slice(first, int(last))
            first = int(last)
        yield slice(first, values.size)


def morphology(data, ids, rgb, image_coordinates, image_mask):
    features = np.zeros((ids.size, 6), dtype=np.float64)
    xy = image_coordinates[ids]
    h, w = rgb.shape[:2]
    valid = (image_mask[ids] & np.all(np.isfinite(xy), axis=1) &
             (xy[:, 0] >= 0) & (xy[:, 0] <= w - 1) &
             (xy[:, 1] >= 0) & (xy[:, 1] <= h - 1))
    for i in np.flatnonzero(valid):
        x, y = np.floor(xy[i] + 0.5).astype(np.int64)
        patch = rgb[max(0, y-5):min(h, y+6), max(0, x-5):min(w, x+6)]
        patch = patch.reshape(-1, 3).astype(np.float64) / 255.0
        features[i, :3] = patch.mean(axis=0)
        features[i, 3:] = patch.std(axis=0, ddof=0)
    return features, valid


def graph_rows(data, depth):
    """Yield graph rows one at a time. No full edge table is retained."""
    coord = data['coordinates']
    sec = data['section_ids']
    valid = depth > 0
    if 'spatial_valid_mask' in data.files:
        valid &= data['spatial_valid_mask']
    valid &= np.isfinite(coord[:, 0]) & np.isfinite(coord[:, 1])
    ids = np.flatnonzero(valid)
    ids = ids[np.argsort(sec[ids], kind='stable')]
    if not ids.size:
        return
    img = None
    if 'image_available' in data.files and bool(data['image_available'].item()):
        img = (data['image_rgb'], data['image_coordinates'], data['image_mask'])
    for rr in runs(sec[ids]):
        group = ids[rr]
        n = group.size
        if n <= 1:
            continue
        xy = coord[group]
        rx = np.lexsort((group, xy[:, 1], xy[:, 0]))
        ry = np.lexsort((group, xy[:, 0], xy[:, 1]))
        ix = np.empty_like(rx)
        iy = np.empty_like(ry)
        ix[rx] = iy[ry] = np.arange(n)
        f, has_patch = morphology(data, group, *img) if img is not None else (None, None)
        extreme = float(np.max(np.abs(xy))) > np.finfo(np.float64).max / 4.0
        wider = extreme and np.finfo(np.longdouble).max > np.finfo(np.float64).max
        coordinate_factor = 0.25 if extreme and not wider else 1.0
        for i in range(n):
            a, b = int(ix[i]), int(iy[i])
            pool = np.union1d(rx[max(0, a-12):min(n, a+13)], ry[max(0, b-12):min(n, b+13)])
            pool = pool[pool != i]
            dtype = np.longdouble if wider else np.float64
            diff = (xy[pool].astype(dtype, copy=False) * coordinate_factor -
                    xy[i].astype(dtype, copy=False) * coordinate_factor)
            d = np.hypot(diff[:, 0], diff[:, 1])
            nn = np.lexsort((group[pool], d))[:6]
            local = pool[nn]
            d = d[nn]
            bw = max(1e-12 * coordinate_factor, d[-1])
            s = np.exp2(-d / bw).astype(np.float64)
            att = np.ones(local.size, dtype=np.float64)
            if has_patch is not None and has_patch[i]:
                p = has_patch[local]
                diff_f = f[local[p]] - f[i]
                att[p] = np.exp(-np.mean(diff_f * diff_f, axis=1) / 0.04)
            yield int(group[i]), group[local], s, att


def cna_output(data, z, call, m, sizes, depth, cal, spatial, image, threshold):
    delta = np.minimum(0.12, 0.5 * cal.sigma)
    out = np.full(z.shape, np.nan, dtype=np.float32)
    # Initialize all callable cells to the no-neighbor result. Record shrinkage
    # once, after receiver rows carrying edges have been handled.
    handled = np.zeros(z.shape[0], dtype=bool)
    for i, nbr, s, a in graph_rows(data, depth):
        same = cal.used[nbr] == cal.used[i]
        if not np.any(same):
            continue
        handled[i] = True
        nbr, s, a = nbr[same], s[same], a[same]
        for bb in spans(z.shape[1], TILE):
            c = call[i, bb]
            if not np.any(c):
                continue
            self_z = z[i, bb].astype(np.float64)
            donor = z[nbr, bb].astype(np.float64)
            eligible = call[nbr, bb]
            v = reliability(cal.exposure[nbr, bb], m[nbr, bb], sizes[bb])
            w = eligible * s[:, None] * v * np.exp(-np.abs(self_z - donor) / 0.38)
            den = np.sum(w, axis=0)
            keep = c & (den > 0)
            spatial_f = self_z.copy()
            spatial_f[keep] = 0.65*self_z[keep] + 0.35*np.sum(w[:, keep] * donor[:, keep], axis=0)/den[keep]
            withheld = shrink(spatial_f, delta[bb])
            spatial.record(shrink(self_z[keep], delta[bb][keep]), withheld[keep])
            full_f = spatial_f.copy()
            # One donor (or a common multiplier) cannot change a normalized mean.
            amin = np.min(np.where(eligible, a[:, None], np.inf), axis=0)
            amax = np.max(np.where(eligible, a[:, None], -np.inf), axis=0)
            effective = keep & (amax > amin)
            if np.any(effective):
                aw = w[:, effective] * a[:, None]
                full_f[effective] = (0.65 * self_z[effective] + 0.35 *
                                     np.sum(aw * donor[:, effective], axis=0) / np.sum(aw, axis=0))
            full = shrink(full_f, delta[bb])
            image.record(withheld[effective], full[effective])
            threshold.record(full_f[c], full[c])
            out[i, bb][c] = full[c]
    fallback = np.flatnonzero(~handled)
    for rr in spans(fallback.size, ROW):
        ii = fallback[rr]
        for bb in spans(z.shape[1], TILE):
            zz = z[ii, bb].astype(np.float64)
            c = call[ii, bb]
            f = shrink(zz, delta[bb])
            threshold.record(zz[c], f[c])
            f[~c] = np.nan
            out[ii, bb] = f
    return out


def host_blocks(chrom):
    order = np.argsort(chrom, kind='stable')
    blocks = []
    for code, run in enumerate(runs(chrom[order])):
        for a in range(run.start, run.stop, 4):
            cols = order[a:min(a + 4, run.stop)]
            blocks.append((int(cols[0]), code, cols))
    blocks.sort(key=lambda item: item[0])
    return blocks


def block_means(values, call, rr, cols, delta=None, exposure=None):
    axes = np.ix_(rr, cols)
    c = call[axes]
    if exposure is not None:
        c &= exposure[axes] >= 2.0
    n = c.sum(axis=1)
    enough = n >= (cols.size + 1)//2
    v = values[axes].astype(np.float64)
    if delta is not None:
        v = shrink(v, delta[cols])
    sums = np.sum(np.where(c, v, 0.0), axis=1, dtype=np.float64)
    means = np.divide(sums, n, out=np.full(rr.size, np.nan), where=enough)
    return means, enough, c


def select_features(z, call, blocks, population, delta):
    ranked = []
    for index, (_, _, cols) in enumerate(blocks):
        available = altered = 0
        for r in spans(population.size, BLOCK_ROWS):
            v, ok, _ = block_means(z, call, population[r], cols, delta=delta)
            available += int(np.count_nonzero(ok))
            altered += int(np.count_nonzero(np.abs(v) >= 0.16))
        if available >= 5 and altered >= 3:
            item = (Fraction(altered, available), -index)
            if len(ranked) < 48:
                heapq.heappush(ranked, item)
            elif item > ranked[0]:
                heapq.heapreplace(ranked, item)
    return [-item[1] for item in sorted(ranked, reverse=True)]


def squared_distances(features, centers, minimum):
    d = np.empty((features.shape[0], len(centers)), dtype=np.float64)
    for j, center in enumerate(centers):
        defined = np.isfinite(center)
        if np.count_nonzero(defined) < minimum:
            d[:, j] = np.inf
            continue
        for r in spans(features.shape[0], BLOCK_ROWS):
            f = features[r, :][:, defined]
            ok = np.isfinite(f)
            n = ok.sum(axis=1)
            diff = np.where(ok, f - center[defined], 0.0)
            d[r, j] = np.divide(np.sum(diff*diff, axis=1), n,
                                out=np.full(n.size, np.inf), where=n >= minimum)
    return d


def nearest(dist):
    labels = np.argmin(dist, axis=1)
    return labels, dist[np.arange(dist.shape[0]), labels]


def cluster(features, minimum, min_size):
    centers = [np.zeros(features.shape[1], dtype=np.float64)]
    dist = squared_distances(features, centers, minimum)
    _, loss = nearest(dist)
    average = loss.mean()
    for _ in range(8):
        start = int(np.argmax(loss))
        if loss[start] <= 0.16**2:
            break
        proposal = centers + [features[start].astype(np.float64)]
        for _ in range(4):
            assigned, _ = nearest(squared_distances(features, proposal, minimum))
            updated = [centers[0]]
            for j in range(1, len(proposal)):
                rows = np.flatnonzero(assigned == j)
                centroid = np.full(features.shape[1], np.nan)
                for feature in range(features.shape[1]):
                    vals = features[rows, feature]
                    vals = vals[np.isfinite(vals)].astype(np.float64)
                    if vals.size >= 2:
                        centroid[feature] = np.median(vals)
                updated.append(centroid)
            proposal = updated
        new_dist = squared_distances(features, proposal, minimum)
        assigned, new_loss = nearest(new_dist)
        new_average = new_loss.mean()
        count = np.bincount(assigned, minlength=len(proposal))[1:]
        if np.any(count < min_size) or average - new_average < 0.0025:
            break
        centers, dist, loss, average = proposal, new_dist, new_loss, new_average
    return np.stack(centers), dist


def mix_reject(row, best, alternate, minimum):
    common = np.isfinite(row) & np.isfinite(best) & np.isfinite(alternate)
    if np.count_nonzero(common) < minimum:
        return False, False
    diff = best[common] - alternate[common]
    target = row[common] - alternate[common]
    denominator = np.sum(diff * diff)
    if denominator <= 0.0:
        return False, False
    a = float(np.clip(np.sum(diff * target) / denominator, 0.0, 1.0))
    if not 0.2 <= a <= 0.8:
        return True, False
    res = np.mean((target - a * diff)**2)
    edge = min(np.mean(target**2), np.mean((target - diff)**2))
    return True, res + 0.004 <= edge


def infer_clones(z, call, blocks, depth, cal, mixture):
    labels = np.full(z.shape[0], -1, dtype=np.int32)
    population = np.flatnonzero((depth > 0) & ~cal.used)
    if population.size < 5:
        return labels, [], 0
    delta = np.minimum(0.12, 0.5*cal.sigma)
    ranked = select_features(z, call, blocks, population, delta)
    if not ranked:
        return labels, [], 0
    minimum = max(2, (len(ranked) + 2)//3)
    features = np.empty((population.size, len(ranked)), dtype=np.float32)
    count = np.zeros(population.size, dtype=np.uint8)
    for j, t in enumerate(ranked):
        cols = blocks[t][2]
        for r in spans(population.size, BLOCK_ROWS):
            means, ok, _ = block_means(z, call, population[r], cols, delta=delta)
            features[r, j] = means
            count[r] += ok
    ok = count >= minimum
    rows = population[ok]
    if rows.size < 5:
        return labels, [], rows.size
    features = features[ok, :]
    min_size = max(5, (rows.size + 99)//100)
    centers, dist = cluster(features, minimum, min_size)
    if centers.shape[0] == 1:
        return labels, [], rows.size
    best = 1 + np.argmin(dist[:, 1:], axis=1)
    row_id = np.arange(rows.size)
    loss = dist[row_id, best]
    dist[row_id, best] = np.inf
    other = dist[:, 1:].min(axis=1)
    contenders = np.isfinite(loss) & (loss + 0.01 <= dist[:, 0]) & (loss + 0.004 <= other)
    runner = np.argmin(dist, axis=1)
    mixture.eligible = int(np.count_nonzero(contenders))
    prelim = np.zeros(rows.size, dtype=np.int32)
    for i in np.flatnonzero(contenders):
        tested, reject = mix_reject(features[i], centers[best[i]], centers[runner[i]], minimum)
        mixture.selected += int(tested)
        mixture.changed += int(reject)
        mixture.absolute += float(reject)
        if not reject:
            prelim[i] = best[i]
    groups = []
    for j in range(1, centers.shape[0]):
        members = rows[prelim == j]
        if members.size >= min_size:
            groups.append(members)
    groups.sort(key=lambda x: int(x[0]))
    for k, members in enumerate(groups):
        labels[members] = k
    return labels, groups, rows.size


def history_blocks(members, blocks, call, cal, ref_readable):
    need = max(3, (members.size + 3)//4)
    u, spread, chrom, reference_blocks = [], [], [], 0
    means = np.empty(members.size, dtype=np.float64)
    for t, (_, chromosome, cols) in enumerate(blocks):
        supplying = np.zeros(cols.size, dtype=bool)
        for r in spans(members.size, BLOCK_ROWS):
            v, ok, eligible = block_means(cal.y, call, members[r], cols, exposure=cal.exposure)
            means[r] = v
            supplying |= np.any(eligible & ok[:, None], axis=0)
        valid = means[np.isfinite(means)]
        if valid.size >= need:
            center = np.median(valid)
            u.append(center)
            spread.append(max(0.10, float(np.median(cal.sigma[cols[supplying]])),
                              0.7413 * np.median(np.abs(valid - center))))
            chrom.append(chromosome)
            reference_blocks += int(ref_readable[t])
    if len(u) < 6 or len(set(chrom)) < 2 or reference_blocks < 4:
        return None
    return np.asarray(u), np.asarray(spread), np.asarray(chrom)


def normalized_mass(log_mass):
    return np.exp(log_mass - logsumexp(log_mass, axis=-1, keepdims=True))


def history_grid():
    n = np.arange(1.0, 9.0)
    a = np.arange(1.0, 5.0)
    p0 = normalized_mass(-1.25*np.abs(n - 2.0))
    precursor = normalized_mass(-1.75*np.abs(a - 2.0))
    p1 = np.sum(precursor[:, None] * normalized_mass(-1.35*np.abs(n - 2.0*a[:, None])), axis=0)
    rho = np.repeat(np.array([0.75, 1.0]), 19)[:, None]
    j = np.tile(np.arange(6, 25)*0.25, 2)[:, None]
    mu = np.log2((2.0*(1.0 - rho) + rho*n)/j)
    return np.log(np.stack((p0, p1))), mu


def shape_evidence(u, scale, chrom, log_pi, mu):
    _, index, multiplicity = np.unique(chrom, return_inverse=True, return_counts=True)
    chrom_weight = 1.0 / multiplicity[index]
    grid_ll = np.zeros((2, mu.shape[0]), dtype=np.float64)
    shadow = np.zeros_like(grid_ll)
    for r in spans(u.size, 32):
        resid2 = ((u[r, None, None] - mu[None, :, :]) / scale[r, None, None])**2
        shadow[0] += np.sum(np.min(resid2[:, :, :4], axis=-1), axis=0)
        shadow[1] += np.sum(np.min(resid2[:, :, 1::2], axis=-1), axis=0)
        emission = -2.0 * np.log1p(resid2 / 3.0)
        del resid2
        for h in (0, 1):
            block_ll = logsumexp(emission + log_pi[h], axis=-1)
            grid_ll[h] += np.sum(block_ll * chrom_weight[r, None], axis=0)
    ell = logsumexp(grid_ll, axis=1) - math.log(mu.shape[0])
    z = np.sqrt(np.min(shadow / u.size, axis=1))
    return ell, z


def wgd_scores(groups, blocks, call, cal, guard):
    k = len(groups)
    score = np.full(k, np.nan, dtype=np.float64)
    refs = np.flatnonzero(cal.used)
    if not k or refs.size < 3:
        return score
    ref_readable = np.zeros(len(blocks), dtype=bool)
    for t, (_, _, cols) in enumerate(blocks):
        count = 0
        for r in spans(refs.size, BLOCK_ROWS):
            ix = np.ix_(refs[r], cols)
            count += np.count_nonzero(np.sum(call[ix] & (cal.exposure[ix] >= 2.0), axis=1) >= (cols.size + 1)//2)
            if count >= 3:
                ref_readable[t] = True
                break
    ell = np.zeros((k, 2), dtype=np.float64)
    supported = np.zeros(k, dtype=bool)
    flat = np.zeros_like(supported)
    ambiguous = np.zeros_like(supported)
    log_pi, mu = history_grid()
    for i, members in enumerate(groups):
        summary = history_blocks(members, blocks, call, cal, ref_readable)
        if summary is not None:
            u, scale, chrom = summary
            ell[i], shadow = shape_evidence(u, scale, chrom, log_pi, mu)
            supported[i] = True
            flat[i] = np.ptp(u) <= 0.18
            ambiguous[i] = bool(np.all(shadow <= 1.0) or abs(ell[i, 1] - ell[i, 0]) <= 0.25)
    ell0, ell1 = ell.T
    branch_ll = np.logaddexp(math.log(0.7) + ell0, math.log(0.3) + ell1)
    classes = np.log([0.25, 0.25, 0.50]) + [ell0.sum(), ell1.sum(), branch_ll.sum()]
    posterior = np.exp(classes - logsumexp(classes))
    raw = np.clip(posterior[1] + posterior[2]*np.exp(math.log(0.3) + ell1 - branch_ll), 0.0, 1.0)
    sel = supported & (flat | ambiguous)
    score[supported] = raw[supported]
    score[supported & ambiguous] = np.clip(raw[supported & ambiguous], 0.35, 0.65)
    score[supported & flat] = 0.5
    guard.eligible = int(np.count_nonzero(supported))
    guard.record(raw[sel], score[sel])
    return score


def infer(data):
    counts = data['counts']
    mask = data['count_mask']
    s, g = counts.shape
    sizes = data['bin_gene_counts']
    chrom = data['bin_chromosomes']
    b = sizes.size
    changes = {i: Change() for i in range(7)}
    groups = []
    clone_eligible = 0
    if s and g and b:
        mapping = data['gene_to_bin']
        order = np.lexsort((data['gene_ids'], data['ends'], data['starts'], mapping))
        del mapping
        batches = list(bin_batches(order, sizes))
        x, m, depth = observed_bins(counts, mask, batches, b)
        call = np.empty((s, b), dtype=bool)
        for rr in spans(s, ROW):
            for bb in spans(b, TILE):
                call[rr, bb] = (m[rr, bb] > 0) & (depth[rr, None] > 0)
    else:
        depth = np.zeros(s, dtype=np.float64)
        call = np.zeros((s, b), dtype=bool)
    eligible = int(np.count_nonzero(call))
    for mechanism in range(5):
        changes[mechanism].eligible = eligible
    if eligible:
        supplied = data['reference_mask'] if 'reference_mask' in data.files else np.zeros(s, dtype=bool)
        cal = calibrate(counts, mask, order, batches, chrom, depth, x, call, supplied, changes[0])
        del x, counts, mask, order, batches
        z = genomic_mean(cal.y, call, chrom, e=cal.exposure, m=m, sizes=sizes, change=changes[1])
        out = cna_output(data, z, call, m, sizes, depth, cal, changes[2], changes[3], changes[4])
        del m
        blocks = host_blocks(chrom)
        labels, groups, clone_eligible = infer_clones(z, call, blocks, depth, cal, changes[5])
        del z
        score = wgd_scores(groups, blocks, call, cal, changes[6])
        used = cal.used
    else:
        # With no depth the uniform pilot (when G>0) has no numeric consumers.
        out = np.full(call.shape, np.nan, dtype=np.float32)
        used = np.zeros(s, dtype=bool)
        labels = np.full(s, -1, dtype=np.int32)
        score = np.empty(0, dtype=np.float64)
    diagnostic('baseline', 0, reference_count=int(np.count_nonzero(used)), genes=int(g))
    diagnostic('branch_coverage', 5, selected=int(np.count_nonzero(labels >= 0)), eligible=int(clone_eligible))
    diagnostic('branch_coverage', 6, selected=int(np.count_nonzero(np.isfinite(score))), eligible=int(len(groups)))
    for i, record in changes.items():
        record.emit(i)
    return dict(relative_cna=out, callable_mask=call, clone_labels=labels,
                wgd_clone_ids=np.arange(len(groups), dtype=np.int32), wgd_score=score,
                normal_reference_mask=used)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    with np.load(args.input, allow_pickle=False) as data:
        predictions = infer(data)
    with open(args.output, 'wb') as handle:
        np.savez_compressed(handle, **predictions)


if __name__ == '__main__':
    main()
