"""Masked host-bin RNA contrasts and clone-conditional WGD history."""
import argparse
import json
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import logsumexp


BLOCK = 32


def tiles(n, width=BLOCK):
    for lo in range(0, n, width):
        yield slice(lo, min(n, lo + width))


def number(mask):
    return int(np.count_nonzero(mask))


def record(stage, mechanism_id, **fields):
    print('[bioalgo-diagnostic] ' + json.dumps(
        dict(stage=stage, mechanism_id=mechanism_id, **fields), allow_nan=False))


class Change:
    def __init__(self, threshold=0.0):
        self.threshold = threshold
        self.eligible = self.selected = self.changed = 0
        self.total = 0.0

    def add(self, before, after, eligible, selected):
        delta = np.abs(np.subtract(after, before, dtype=np.float64))
        self.eligible += number(eligible)
        self.selected += number(selected)
        self.changed += number((delta > self.threshold) & eligible)
        self.total += float(np.sum(delta, where=eligible, dtype=np.float64))

    def emit(self, mechanism_id):
        fields = dict(eligible=self.eligible, selected=self.selected, changed=self.changed,
                      threshold=self.threshold)
        if self.eligible:
            fields['mean_absolute_change'] = self.total / self.eligible
        record('intervention', mechanism_id, **fields)


@dataclass(frozen=True)
class Calibration:
    refs: np.ndarray
    q: np.ndarray
    beta: np.ndarray
    sigma: np.ndarray
    gene_support: np.ndarray
    bin_support: np.ndarray


class Assay:
    def __init__(self, counts, mask, gene_ids, mapping, bins):
        self.counts, self.mask = counts, mask
        self.s, g = counts.shape
        self.b = bins
        if mask.shape != counts.shape or mask.dtype != np.bool_:
            raise ValueError('invalid assay mask')
        if mapping.shape != (g,) or gene_ids.shape != (g,):
            raise ValueError('invalid gene axis')
        if g and (mapping.min() < 0 or mapping.max() >= bins):
            raise ValueError('invalid host bin mapping')
        self.order = np.lexsort((gene_ids, mapping))
        ordered_bins = mapping[self.order]
        self.starts = np.flatnonzero(np.r_[True, ordered_bins[1:] != ordered_bins[:-1]]) if g else np.empty(0, dtype=np.intp)
        self.occupied = ordered_bins[self.starts]
        self.rows = np.arange(self.s, dtype=np.intp)
        self.depth = np.zeros(self.s, dtype=np.float64)
        self.t = np.zeros_like(self.depth)
        self.c = np.zeros((self.s, bins), dtype=np.float64)
        self.qmask = np.zeros((self.s, bins), dtype=bool)
        for sl in tiles(self.s):
            mask_tile, raw = self.gather(self.rows[sl])
            if np.any((raw < 0) & mask_tile):
                raise ValueError('negative assayed count')
            np.copyto(raw, 0, where=~mask_tile)
            self.c[sl, self.occupied] = np.add.reduceat(raw, self.starts, axis=1)
            d = self.c[sl].sum(axis=1, dtype=np.float64)
            m = mask_tile.sum(axis=1)
            self.depth[sl] = d
            np.divide(d, m, out=self.t[sl], where=m > 0)
            # Presence M is tile-local; it is not the output mask.
            present = np.logical_or.reduceat(mask_tile, self.starts, axis=1)
            self.qmask[sl, self.occupied] = present & (d[:, None] > 0)
        self.positive = self.depth > 0
        if not np.isfinite(self.depth).all():
            raise FloatingPointError('nonfinite observed depth')

    def gather(self, rows):
        ix = (rows[:, None], self.order[None, :])
        return self.mask[ix], self.counts[ix].astype(np.float64, copy=False)

    def fit_rates(self, rows, prior):
        total = np.zeros(len(self.order), dtype=np.float64)
        support = np.zeros(len(self.order), dtype=np.int64)
        for sl in tiles(len(rows)):
            ids = rows[sl]
            mask, raw = self.gather(ids)
            # X_ig in the recipe here means raw assayed gene count, not output X.
            np.copyto(raw, 0, where=~mask)
            np.divide(raw, self.t[ids, None], out=raw)
            np.minimum(raw, 30.0, out=raw)
            total += raw.sum(axis=0, dtype=np.float64)
            support += mask.sum(axis=0)
        return (total + 2.0 * prior) / (support + 2), support

    def exposure(self, q, ids, support=None, bin_support=None):
        mask = self.mask[ids[:, None], self.order[None, :]]
        mass = np.add.reduceat(mask * q, self.starts, axis=1)
        u = mass.sum(axis=1, dtype=np.float64)
        d = self.depth[ids]
        pos = d > 0
        if np.any(pos & (~np.isfinite(u) | (u <= 0))):
            raise FloatingPointError('invalid assayed exposure mass')
        scale = np.divide(d, u, out=np.zeros_like(u), where=pos)
        e = np.zeros((len(ids), self.b), dtype=np.float64)
        eligible = None
        if support is not None:
            retained = np.add.reduceat(mask * (q * (support >= 2)), self.starts, axis=1)
            eligible = np.zeros_like(e, dtype=bool)
            eligible[:, self.occupied] = ((mass > 0) & (retained >= 0.8 * mass) & pos[:, None]
                                            & (bin_support[self.occupied] >= 2))
        e[:, self.occupied] = mass * scale[:, None]
        return e, eligible


def ratio(c, a):
    return np.log2((c + 2.0) / (a + 2.0))


def residual(c, a, mask):
    y = np.clip(ratio(c, a), -2.0, 2.0).astype(np.float32)
    y[~mask] = 0.0
    return y


def neighbor_pairs(mask, adjacent):
    return mask[..., :-1] & mask[..., 1:] & adjacent


def signed_pair(v, mask, adjacent, threshold):
    a, b = v[..., :-1], v[..., 1:]
    return np.any(neighbor_pairs(mask, adjacent) & (((a >= threshold) & (b >= threshold)) |
                  ((a <= -threshold) & (b <= -threshold))), axis=-1)


def genomic_cuts(y, a, pairs):
    cut = np.zeros_like(pairs)
    if y.shape[1] < 4:
        return cut
    ay = a * y
    dl = a[:, 1:-2] + a[:, :-3]
    dr = a[:, 2:-1] + a[:, 3:]
    nl = ay[:, 1:-2] + ay[:, :-3]
    nr = ay[:, 2:-1] + ay[:, 3:]
    # The extra left bin contributes only through its original-run link to the next bin.
    left_link = pairs[:, :-3]
    dl[:, 1:] += a[:, :-4] * left_link
    nl[:, 1:] += ay[:, :-4] * left_link
    dr[:, :-1] += a[:, 4:] * pairs[:, 3:]
    nr[:, :-1] += ay[:, 4:] * pairs[:, 3:]
    # Both windows are from the original run, including both edge endpoints.
    good = pairs[:, :-2] & pairs[:, 1:-1] & pairs[:, 2:] & (dl >= 4.0) & (dr >= 4.0)
    ml = np.divide(nl, dl, out=np.zeros_like(nl), where=good)
    mr = np.divide(nr, dr, out=np.zeros_like(nr), where=good)
    cut[:, 1:-1] = good & (np.abs(ml - mr) > 0.32)
    return cut


def genomic_weights(y, a, links):
    w = a / (a + 12.0)
    wy = w * y
    num = 3.0 * wy
    den = 0.30 + 3.0 * w
    for dist, connect in ((1, links), (2, links[:, :-1] & links[:, 1:])):
        if y.shape[1] <= dist:
            continue
        coeff = (3 - dist) * connect
        num[:, dist:] += coeff * wy[:, :-dist]
        num[:, :-dist] += coeff * wy[:, dist:]
        den[:, dist:] += coeff * w[:, :-dist]
        den[:, :-dist] += coeff * w[:, dist:]
    return (num / den).astype(np.float32)


def genomic(y, a, qmask, adjacent, use_cuts, change=None):
    pairs = neighbor_pairs(qmask, adjacent)
    cut = genomic_cuts(y, a, pairs) if use_cuts else np.zeros_like(pairs)
    links = pairs & ~cut
    p = genomic_weights(y, a, links)
    if change is not None:
        active = np.zeros_like(qmask)
        active[:, :-1] |= cut
        active[:, 1:] |= cut
        if y.shape[1] > 2:
            crossed = (pairs[:, :-1] & pairs[:, 1:]) & (cut[:, :-1] | cut[:, 1:])
            active[:, :-2] |= crossed
            active[:, 2:] |= crossed
        before = genomic_weights(y, a, pairs) if np.any(cut) else p
        change.add(before, p, qmask, active)
    return p


def pilot(assay, q, rows, adjacent, use_cuts):
    screen = np.zeros(assay.s, dtype=bool)
    coherent = np.zeros_like(screen)
    activity = np.zeros(assay.s, dtype=np.float64)
    if not assay.b:
        return screen, coherent, activity
    for sl in tiles(len(rows)):
        ids = rows[sl]
        e, _ = assay.exposure(q, ids)
        m = assay.qmask[ids]
        p = genomic(residual(assay.c[ids], e, m), e, m, adjacent, use_cuts)
        support = m & (e >= 1.0)
        n = support.sum(axis=1)
        screen[ids] = n >= min(12, assay.b)
        activity[ids] = np.sqrt(np.divide(np.sum(np.square(p, dtype=np.float64), where=support, axis=1),
                                          n, out=np.zeros(len(ids)), where=n > 0))
        coherent[ids] = signed_pair(p, support, adjacent, 0.14)
    return screen, coherent, activity


def calibrate(assay, supplied, adjacent, use_cuts, screen_supplied):
    pos = assay.positive
    qp, _ = assay.fit_rates(assay.rows[pos], np.ones(len(assay.order)))
    threshold = 0.12
    if np.any(supplied):
        base = supplied & pos
        ids = assay.rows[base]
        pq, _ = assay.fit_rates(ids, qp)
        screen, _, activity = pilot(assay, pq, ids, adjacent, use_cuts)
        refs = base.copy()
        threshold = 0.20
        if number(screen) >= 5:
            values = activity[screen]
            center = float(np.median(values))
            mad = float(np.median(np.abs(values - center)))
            threshold = max(0.20, center + 3.0 * max(0.025, 1.4826 * mad))
            if screen_supplied:
                refs[screen & (activity > threshold)] = False
    else:
        base = np.zeros_like(pos)
        screen, coherent, activity = pilot(assay, qp, assay.rows[pos], adjacent, use_cuts)
        low = screen & (activity <= 0.12) & ~coherent
        high = screen & (activity >= 0.20) & coherent
        n0 = max(3, (4 * number(screen) + 99) // 100)
        refs = low if min(number(low), number(high)) >= n0 else base.copy()
    r = assay.rows[refs]
    q, ng = assay.fit_rates(r, qp) if r.size else (qp, np.zeros(len(qp), dtype=np.int64))
    beta = np.zeros(assay.b, dtype=np.float64)
    sigma = np.full(assay.b, 0.30, dtype=np.float64)
    nb = np.zeros(assay.b, dtype=np.int64)
    a = np.empty_like(assay.c)
    for sl in tiles(assay.s):
        a[sl], _ = assay.exposure(q, assay.rows[sl])
    if r.size:
        for b in range(assay.b):
            rr = r[assay.qmask[r, b]]
            nb[b] = rr.size
            if rr.size:
                x = ratio(assay.c[rr, b], a[rr, b])
                med = np.median(x)
                beta[b] = np.clip(med, -2.0, 2.0)
                if rr.size >= 2:
                    sigma[b] = np.clip(1.4826 * np.median(np.abs(x - med)), 0.12, 0.60)
    a *= np.exp2(beta)
    valid_ref_pool = base if np.any(supplied) else pos
    nchanged = number(base != refs)
    record('branch_coverage', 0, selected=number(screen), eligible=number(valid_ref_pool))
    record('intervention', 0, selected=nchanged, changed=nchanged,
           eligible=number(valid_ref_pool), threshold=float(threshold))
    baseline_fields = dict(reference_count=int(r.size), genes=int(q.size), zero_genes=number(ng == 0))
    if np.any(nb):
        values = beta[nb > 0]
        center = float(np.median(values))
        baseline_fields.update(median=center, mad=float(np.median(np.abs(values - center))))
    record('baseline', 0, **baseline_fields)
    wgd = np.zeros_like(assay.qmask)
    if r.size >= 2:
        for sl in tiles(assay.s):
            _, wgd[sl] = assay.exposure(q, assay.rows[sl], ng, nb)
    for sl in tiles(assay.s):
        aa = a[sl]
        if np.any(~np.isfinite(aa) | ((aa <= 0) & assay.qmask[sl])):
            raise FloatingPointError('invalid calibrated exposure')
    return Calibration(refs, q, beta, sigma, ng, nb), a, wgd


def group_rows(rows, keys):
    if rows.size:
        order = np.lexsort((rows, *(key[rows] for key in reversed(keys))))
        rr = rows[order]
        boundary = np.zeros(rr.size - 1, dtype=bool)
        for key in keys:
            values = key[rr]
            boundary |= values[1:] != values[:-1]
        yield from np.split(rr, np.flatnonzero(boundary) + 1)


def image_features(archive, sections, mode):
    s = len(sections)
    ok = np.zeros(s, dtype=bool)
    feat = np.zeros((s, 4 if mode == 'simple' else 40), dtype=np.float32)
    if mode == 'off' or not bool(archive.get('image_available', False)):
        return feat, ok
    rgb = archive['image_rgb']
    if rgb.size == 0:
        return feat, ok
    h, w, _ = rgb.shape
    xy = archive['image_coordinates']
    m = archive['image_mask'] & np.isfinite(xy).all(axis=1)
    m &= (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
    rr = np.flatnonzero(m)
    center = np.floor(xy[rr] + 0.5).astype(np.intp)
    inside = ((center[:, 0] >= 15) & (center[:, 0] < w - 15) &
              (center[:, 1] >= 15) & (center[:, 1] < h - 15))
    rr, center = rr[inside], center[inside]
    od = -np.log((np.arange(256, dtype=np.float64) + 1.0) / 256.0) / np.log(256.0)
    quadrants = (slice(0, 5), slice(5, 11))
    for sl in tiles(rr.size):
        ids = rr[sl]
        cx, cy = center[sl].T
        keep = np.ones(len(ids), dtype=bool)
        values = []
        for step in (1, 3):
            offset = np.arange(-5, 6) * step
            patch = od[rgb[cy[:, None, None] + offset[None, :, None],
                           cx[:, None, None] + offset[None, None, :], :]]
            keep &= (patch.mean(axis=3) > 0.025).sum(axis=(1, 2)) >= 13
            hp = 0.5 * (patch[:, :, :, 0] + patch[:, :, :, 1])
            ep = 0.5 * (patch[:, :, :, 1] + patch[:, :, :, 2])
            if mode == 'simple':
                values.extend((hp.mean(axis=(1, 2)), ep.mean(axis=(1, 2))))
            else:
                for sy in quadrants:
                    for sx in quadrants:
                        qh, qe = hp[:, sy, sx], ep[:, sy, sx]
                        values.extend((qh.mean(axis=(1, 2)), qe.mean(axis=(1, 2)),
                                       (qh > 0.15).mean(axis=(1, 2)),
                                       np.abs(np.diff(qh, axis=2)).mean(axis=(1, 2)),
                                       np.abs(np.diff(qh, axis=1)).mean(axis=(1, 2))))
        ok[ids] = keep
        feat[ids[keep]] = np.stack(values, axis=1)[keep]
    if mode == 'shuffle':
        rng = np.random.default_rng(0)
        for rows in sorted(group_rows(np.flatnonzero(ok), (sections,)), key=lambda r: r[0]):
            feat[rows] = feat[rng.permutation(rows)]
    return feat, ok


def shortlist(points, group, tree, local, distances, indices, k):
    if tree is None:
        hits = np.arange(len(group), dtype=np.intp)
        xy = points.astype(np.longdouble) - points[local].astype(np.longdouble)
        d = np.hypot(xy[:, 0], xy[:, 1])
    else:
        hits = indices
        d = distances
        not_self = hits != local
        ordered = np.sort(d[not_self])
        cutoff = ordered[k - 1]
        # An extra neighbor tests whether the kth-other radius is tied.
        if len(hits) < len(group) and d[-1] <= cutoff:
            hits = np.asarray(tree.query_ball_point(points[local], np.nextafter(cutoff, np.inf)), dtype=np.intp)
        xy = points[hits] - points[local]
        d = np.sqrt(xy[:, 0] ** 2 + xy[:, 1] ** 2)
    valid = hits != local
    hits, d = hits[valid], d[valid]
    order = np.lexsort((group[hits], d))[:k]
    d = d[order]
    return group[hits[order]], np.asarray(d / max(1e-6, d[-1]), dtype=np.float64)


def select_edges(ids, weights):
    take = np.lexsort((ids, -weights), axis=1)[:, :6]
    return (np.take_along_axis(ids, take, axis=1), np.take_along_axis(weights, take, axis=1), take)


def blend(p, qmask, target, donors, weight, expo):
    q = qmask[target]
    w = weight[:, :, None] * (qmask[donors] & q[:, None, :])
    sw = w.sum(axis=1)
    used = sw > 0
    own = p[target]
    donor = np.divide((p[donors] * w).sum(axis=1), sw,
                       out=np.zeros_like(sw), where=used)
    out = np.where(used, own + (0.35 / (1.0 + expo[target] / 25.0)) * (donor - own), own)
    return out.astype(np.float32), used


def graph_controls(stats, w0, t0, w1, t1, rms):
    # Original shortlist-position basis gives an exact selected-edge union.
    a, b = np.zeros_like(rms), np.zeros_like(rms)
    for w, t, out in ((w0, t0, a), (w1, t1, b)):
        sums = w.sum(axis=1, keepdims=True)
        np.put_along_axis(out, t, np.divide(w, sums, out=np.zeros_like(w), where=sums > 0), axis=1)
    pa, pb = a > 0, b > 0
    displaced, retained = pa & ~pb, pa & pb
    for key, mask in (('union', pa | pb), ('changed', (pa != pb) | (np.abs(a - b) > 1e-8)),
                      ('displaced', displaced), ('retained', retained),
                      ('displaced_boundary', displaced & (rms > 0.24)),
                      ('retained_boundary', retained & (rms > 0.24))):
        stats[key] = stats.get(key, 0) + number(mask)


def spatial(p, a, qmask, positive, refs, coords, spatial_valid, sections, feat, feature_ok, audit=None):
    v, x = p.copy(), p.copy()
    b = p.shape[1]
    eligible_rows = positive & spatial_valid & np.isfinite(coords).all(axis=1)
    rna_change, image_change = Change(), Change(1e-6)
    pairs = rna_edges = 0
    if b:
        for group in group_rows(np.flatnonzero(eligible_rows), (sections, refs)):
            n = group.size
            if n < 2:
                continue
            points = coords[group].astype(np.float64)
            mag = np.abs(points)
            # Unusually scaled coordinates avoid squared-distance overflow/underflow in the tree.
            unusual = np.any((mag > 1e145) | ((mag > 0) & (mag < 1e-135)))
            tree = None if unusual else cKDTree(points)
            k = min(16, n - 1)
            width = min(BLOCK, max(1, 262144 // (k * b)))
            for sl in tiles(n, width):
                local = np.arange(sl.start, sl.stop)
                ii = group[sl]
                if tree is not None:
                    ds, js = tree.query(points[sl], k=min(n, k + 2))
                else:
                    ds, js = [None] * len(ii), [None] * len(ii)
                ix = np.empty((len(ii), k), dtype=np.intp)
                radial = np.empty_like(ix, dtype=np.float64)
                for t, row in enumerate(local):
                    ix[t], radial[t] = shortlist(points, group, tree, row, ds[t], js[t], k)
                common = qmask[ii, None, :] & qmask[ix]
                m = common.sum(axis=2)
                diff = np.subtract(p[ii, None, :], p[ix], dtype=np.float64)
                np.square(diff, out=diff)
                sq = np.sum(diff, where=common, axis=2)
                err = np.sqrt(np.divide(sq, m, out=np.full_like(sq, np.inf), where=m > 0))
                del common, diff
                use = (m >= min(8, b)) & (err <= 0.45)
                w0 = np.where(use, 1.0 / ((1.0 + radial ** 2) * (1.0 + (err / 0.22) ** 2)), 0.0)
                ij0, wt0, t0 = select_edges(ix, w0)
                v[ii], used = blend(p, qmask, ii, ij0, wt0, a)
                rna_change.add(p[ii], v[ii], qmask[ii], used)
                pair = use & feature_ok[ii, None] & feature_ok[ix]
                pairs += number(pair)
                rna_edges += number(use)
                x[ii] = v[ii]
                wt1, t1 = wt0, t0
                modified = np.zeros_like(used)
                if np.any(pair):
                    d = np.abs(np.subtract(feat[ii, None, :], feat[ix], dtype=np.float64)).mean(axis=2)
                    factor = np.where(pair, 1.0 / (1.0 + 3.0 * d), 1.0)
                    ij1, wt1, t1 = select_edges(ix, w0 * factor)
                    x[ii], _ = blend(p, qmask, ii, ij1, wt1, a)
                    affected = np.any(pair & (factor < 1.0), axis=1)
                    modified = (qmask[ii] & affected[:, None] & used) | (x[ii] != v[ii])
                q_audit = qmask[ii] & feature_ok[ii, None]
                image_change.add(v[ii], x[ii], q_audit, modified & q_audit)
                if audit is not None:
                    graph_controls(audit, wt0, t0, wt1, t1, err)
    rna_change.eligible = number(qmask)
    image_change.eligible = sum(number(qmask[sl] & feature_ok[sl, None]) for sl in tiles(p.shape[0]))
    record('branch_coverage', 3, selected=number(feature_ok), eligible=int(len(feature_ok)))
    record('branch_applied', 3, selected=pairs, entries=rna_edges)
    rna_change.emit(2)
    image_change.emit(3)
    if audit is not None:
        audit.update(feature_spots=number(feature_ok), all_spots=int(len(feature_ok)),
                     feature_edges=pairs, rna_edges=rna_edges,
                     changed_entries=image_change.changed, feature_callable=image_change.eligible)
        for key in ('union', 'changed', 'displaced', 'retained', 'displaced_boundary', 'retained_boundary'):
            audit.setdefault(key, 0)
    return x, v


def prototype(v, q, rows):
    b = v.shape[1]
    support = np.zeros(b, dtype=np.int64)
    for sl in tiles(len(rows)):
        support += q[rows[sl]].sum(axis=0)
    good = support >= max(2, (len(rows) + 2) // 3)
    p = np.zeros(b, dtype=np.float64)
    for j in np.flatnonzero(good):
        p[j] = np.median(v[rows[q[rows, j]], j].astype(np.float64))
    return p, good


def distance2(v, q, rows, proto, minbins):
    p, support = proto
    result = np.full(len(rows), np.inf, dtype=np.float64)
    if number(support) < minbins:
        return result
    for sl in tiles(len(rows)):
        ids = rows[sl]
        good = q[ids] & support
        n = good.sum(axis=1)
        diff = np.subtract(v[ids], p, dtype=np.float64)
        np.square(diff, out=diff)
        np.divide(np.sum(diff, axis=1, where=good), n, out=result[sl], where=n >= minbins)
    return result


def split_proposal(v, q, rows, p, h, minbins):
    if len(rows) < 2 * h:
        return None
    parent = distance2(v, q, rows, p, minbins)
    first = rows[np.argmax(parent)]
    p0 = (v[first], q[first])
    d = distance2(v, q, rows, p0, minbins)
    second_pool = np.flatnonzero(np.isfinite(d) & (rows != first))
    if not second_pool.size:
        return None
    second = rows[second_pool[np.argmax(d[second_pool])]]
    p1 = (v[second], q[second])
    for _ in range(6):
        d0 = distance2(v, q, rows, p0, minbins)
        d1 = distance2(v, q, rows, p1, minbins)
        if np.any(~np.isfinite(np.minimum(d0, d1))):
            return None
        left = d0 <= d1
        r0, r1 = rows[left], rows[~left]
        if min(r0.size, r1.size) < h:
            return None
        p0, p1 = prototype(v, q, r0), prototype(v, q, r1)
    both = p0[1] & p1[1]
    if number(both) < minbins or np.mean((p0[0][both] - p1[0][both]) ** 2) < 0.15 ** 2:
        return None
    d0 = distance2(v, q, r0, p0, minbins)
    d1 = distance2(v, q, r1, p1, minbins)
    if not (np.isfinite(d0).all() and np.isfinite(d1).all()):
        return None  # A final assigned-child score cannot borrow the sibling's support.
    child_loss = (np.minimum(1.0, d0).sum() + np.minimum(1.0, d1).sum()) / len(rows)
    gain = float(np.minimum(1.0, parent).mean() - child_loss)
    return (gain, (r0, p0), (r1, p1)) if gain >= 0.012 else None


def clones(v, q, positive, refs, adjacent):
    s, b = v.shape
    minbins = min(8, b)
    pool = positive & ~refs
    y = np.full(s, -1, dtype=np.int32)
    cand = np.zeros(s, dtype=bool)
    if b:
        for sl in tiles(s):
            cand[sl] = pool[sl] & (q[sl].sum(axis=1) >= minbins) & signed_pair(v[sl], q[sl], adjacent, 0.10)
    rows = np.flatnonzero(cand)
    h = max(3, (8 * len(rows) + 999) // 1000)
    k = 0
    if len(rows) >= h:
        def leaf(r, p):
            return r, p, split_proposal(v, q, r, p, h, minbins)
        leaves = [leaf(rows, prototype(v, q, rows))]
        while len(leaves) < 12:
            possible = [i for i, x in enumerate(leaves) if x[2] is not None]
            if not possible:
                break
            best = min(possible, key=lambda i: (-leaves[i][2][0], leaves[i][0][0]))
            _, c0, c1 = leaves[best][2]
            can_split_again = len(leaves) < 11
            leaves[best:best + 1] = [leaf(r, p) if can_split_again else (r, p, None) for r, p in (c0, c1)]
        best = np.full(rows.size, np.inf)
        next_best = best.copy()
        nearest = np.full(rows.size, -1, dtype=np.int32)
        leaves.sort(key=lambda x: x[0][0])
        for j, (_, p, _) in enumerate(leaves):
            d = distance2(v, q, rows, p, minbins)
            improve = d < best
            next_best = np.where(improve, best, np.minimum(next_best, d))
            best = np.minimum(best, d)
            nearest[improve] = j
        keep = (best <= 0.24 ** 2) & (next_best >= best + 0.012)
        retained = []
        for j in range(len(leaves)):
            r = rows[keep & (nearest == j)]
            if len(r) >= h:
                p, ok = prototype(v, q, r)
                if number(ok) >= minbins and signed_pair(p, ok, adjacent, 0.10):
                    retained.append(r)
        for j, r in enumerate(sorted(retained, key=lambda r: r[0])):
            y[r] = j
        k = len(retained)
    nassigned = number(y >= 0)
    record('branch_coverage', 4, selected=int(rows.size), eligible=number(pool))
    record('intervention', 4, selected=nassigned, changed=nassigned, eligible=int(rows.size))
    return y, k


def segments(z, v):
    """Exact run-local weighted least squares with minimum segment length 2."""
    n = len(z)
    w = np.r_[0.0, np.cumsum(v)]
    wy = np.r_[0.0, np.cumsum(v * z)]
    wy2 = np.r_[0.0, np.cumsum(v * z * z)]
    loss = np.full(n + 1, np.inf)
    counts = np.zeros(n + 1, dtype=np.intp)
    previous = np.full(n + 1, -1, dtype=np.intp)
    loss[0] = 0.0
    for end in range(2, n + 1):
        left = np.arange(end - 1, dtype=np.intp)
        d = wy[end] - wy[left]
        sse = np.maximum(0.0, wy2[end] - wy2[left] - d * d / (w[end] - w[left]))
        cost = loss[left] + sse + 0.09 * (left > 0)
        best = np.flatnonzero(cost == np.min(cost))
        start = best[np.argmin(counts[best])]
        loss[end] = cost[start]
        counts[end] = counts[start] + 1
        previous[end] = start
    out = []
    end = n
    while end:
        start = previous[end]
        out.append((start, end, (wy[end] - wy[start]) / (w[end] - w[start])))
        end = start
    return out[::-1]


def history_kernel(mode):
    dilutions = (0.40, 0.55, 0.65, 0.80, 0.90, 1.0) if mode == 'wide' else (0.65, 0.80, 0.90, 1.0)
    a = np.repeat(dilutions, 21)[:, None]
    offset = np.tile(np.arange(-10, 11) / 20.0, len(dilutions))[:, None]
    k = np.arange(1, 7)
    n = np.arange(1, 13)
    p0 = np.exp(-0.9 * np.abs(k - 2))
    p0 /= p0.sum()
    transition = np.exp(-0.9 * np.abs(n[None, :] - 2 * k[:, None]))
    transition /= transition.sum(axis=1, keepdims=True)
    p1 = np.sum(p0[:, None] * transition, axis=0)
    return tuple((np.log2(1.0 - a + a * states / d) - offset, priors)
                 for states, d, priors in ((k, 2.0, p0), (n, 4.0, p1)))


def historical_evidence(z, tau, ch, kernel):
    chrom, ic = np.unique(ch, return_inverse=True)
    tables = []
    for expected, prior in kernel:
        t = np.zeros((len(chrom), expected.shape[0]), dtype=np.float64)
        for j in range(len(chrom)):
            hit = np.flatnonzero(ic == j)
            for sl in tiles(len(hit)):
                r = hit[sl]
                diff = (z[r, None, None] - expected) / tau[r, None, None]
                e = np.sum(np.exp(-np.minimum(12.0, 0.5 * diff ** 2)) * prior, axis=2)
                t[j] += np.log(e).sum(axis=0)
            t[j] *= min(1.0, 4.0 / len(hit))
        tables.append(t)
    t0, t1 = tables
    s0, s1 = t0.sum(axis=0), t1.sum(axis=0)
    delta = float(logsumexp(s1) - logsumexp(s0))  # Common log(grid size) cancels.
    deletion = logsumexp(s1 - t1, axis=1) - logsumexp(s0 - t0, axis=1)
    sign = np.sign(delta)
    t = sign * max(0.0, min(abs(delta), float(np.min(sign * deletion))))
    return delta, t


def probability(t):
    odds = 0.25 + 0.75 * np.exp(np.clip(t, -6.0, 6.0))
    return float(odds / (1.0 + odds))


def histories(labels, k, c, a, eligible, cal, adjacent, chromosomes, mode):
    b = c.shape[1]
    scores = np.full(k, np.nan, dtype=np.float64)
    kernel = history_kernel(mode)
    eligible_rows = np.zeros(len(labels), dtype=bool)
    if b and number(cal.refs) >= 2:
        for sl in tiles(len(labels)):
            eligible_rows[sl] = eligible[sl].sum(axis=1) >= min(8, b)
    attempted = 0
    history_change, guard_change = Change(), Change()
    for lab in range(k):
        rows = np.flatnonzero((labels == lab) & eligible_rows)
        if rows.size < 3:
            continue
        ca = np.zeros(b, dtype=np.float64)
        ex = np.zeros(b, dtype=np.float64)
        n = np.zeros(b, dtype=np.int64)
        for sl in tiles(len(rows)):
            rr = rows[sl]
            m = eligible[rr]
            ca += np.sum(c[rr], axis=0, where=m)
            ex += np.sum(a[rr], axis=0, where=m)
            n += m.sum(axis=0)
        info = (n >= max(2, (len(rows) + 2) // 3)) & (ex >= 12.0)
        z = np.clip(ratio(ca, ex), -2.0, 2.0)
        w = ex / (ex + 10.0)
        connected = neighbor_pairs(info, adjacent)
        starts = np.flatnonzero(info & ~np.r_[False, connected])
        stops = np.flatnonzero(info & ~np.r_[connected, False]) + 1
        zz, tt, ch = [], [], []
        for lo, hi in zip(starts, stops):
            if hi - lo < 2:
                continue
            for x, y, zmean in segments(z[lo:hi], w[lo:hi]):
                s = slice(lo + x, lo + y)
                zz.append(zmean)
                tt.append(np.sqrt(np.median(cal.sigma[s]) ** 2 + 1.0 / (1.0 + ex[s].sum())))
                ch.append(chromosomes[lo])
        if not zz:
            continue
        if len(zz) < 3 or len(set(ch)) < 2 or max(zz) - min(zz) < 0.24:
            scores[lab] = 0.5
            history_change.add(0.5, 0.5, True, False)
            continue
        attempted += 1
        if mode == 'null':
            scores[lab] = 0.5
            history_change.add(0.5, 0.5, True, False)
            continue
        raw, guarded = historical_evidence(np.asarray(zz), np.asarray(tt), np.asarray(ch), kernel)
        unguarded = probability(raw)
        scores[lab] = unguarded if mode == 'unguarded' else probability(guarded)
        history_change.add(0.5, scores[lab], True, True)
        guard_change.add(unguarded, scores[lab], True, mode != 'unguarded')
    record('branch_coverage', 5, selected=number(eligible_rows & (labels >= 0)), eligible=number(labels >= 0))
    record('branch_applied', 5, selected=attempted, entries=int(k))
    history_change.emit(5)
    guard_change.emit(6)
    if np.isinf(scores).any():
        raise FloatingPointError('nonfinite history calculation')
    return scores


def run(archive, *, use_cuts=True, screen_supplied=True, image_mode='aligned', history_mode='guarded', audit=None):
    """Inference; non-default keyword-only controls are for paired source ablations."""
    host = archive['bin_chromosomes']
    b = len(archive['bin_ids'])
    if host.shape != (b,):
        raise ValueError('invalid host chromosome axis')
    adjacent = host[:-1] == host[1:]
    assay = Assay(archive['counts'], archive['count_mask'], archive['gene_ids'], archive['gene_to_bin'], b)
    s = assay.s
    sg = int(assay.s * len(assay.order))
    supplied = archive.get('reference_mask', np.zeros(s, dtype=bool))
    cal, a, wgd_eligible = calibrate(assay, supplied, adjacent, use_cuts, screen_supplied)
    c, qmask, positive = assay.c, assay.qmask, assay.positive
    del assay
    p = np.empty((s, b), dtype=np.float32)
    cuts_change = Change()
    for sl in tiles(s):
        y = residual(c[sl], a[sl], qmask[sl])
        p[sl] = genomic(y, a[sl], qmask[sl], adjacent, use_cuts, cuts_change)
    cuts_change.emit(1)
    sections = archive['section_ids']
    coords = archive['coordinates']
    spatial_valid = archive.get('spatial_valid_mask', np.ones(s, dtype=bool))
    feat, feature_ok = image_features(archive, sections, image_mode)
    x, v = spatial(p, a, qmask, positive, cal.refs, coords, spatial_valid, sections, feat, feature_ok, audit)
    del p, feat
    labels, k = clones(v, qmask, positive, cal.refs, adjacent)
    del v
    score = histories(labels, k, c, a, wgd_eligible, cal, adjacent, host, history_mode)
    for sl in tiles(s):
        if not np.isfinite(x[sl]).all():
            raise FloatingPointError('nonfinite CNA prediction')
    result = dict(relative_cna=x, callable_mask=qmask, clone_labels=labels,
                  wgd_clone_ids=np.arange(k, dtype=np.int32), wgd_score=score,
                  normal_reference_mask=cal.refs)
    return result, sg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    with np.load(args.input, allow_pickle=False) as archive:
        pred, sg = run(archive)
    # Passing a file handle preserves the exact requested path and streams the ZIP.
    with open(args.output, 'wb') as stream:
        np.savez_compressed(stream, **pred)
        cap = min(4 << 30, max(128 << 20, 9 * sg + (16 << 20)))
        if stream.tell() > cap:
            raise ValueError('multimodal output archive exceeds byte budget')


if __name__ == '__main__':
    main()
