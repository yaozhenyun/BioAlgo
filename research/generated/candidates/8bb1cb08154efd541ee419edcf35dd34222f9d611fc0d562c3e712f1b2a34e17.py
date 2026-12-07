import argparse
from dataclasses import dataclass
import hashlib
import json
import math
import os

for _variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_variable] = '1'

import numpy as np
from scipy.special import expit, logsumexp, stdtrit

ROW_BLOCK = 128
GENE_BLOCK = 1024


def blocks(seq, block=ROW_BLOCK):
    for lo in range(0, len(seq), block):
        yield lo, seq[lo:lo + block]


def group_indices(keys):
    groups = {}
    for i, key in enumerate(keys):
        groups.setdefault(key, []).append(i)
    return [np.asarray(v, dtype=np.intp) for v in groups.values()]


def text_id(value):
    return value.decode('utf-8') if isinstance(value, bytes) else str(value)


def diagnostic(stage, mechanism, **fields):
    msg = dict(stage=stage, mechanism_id=mechanism, **fields)
    print('[bioalgo-diagnostic] ' + json.dumps(msg, separators=(',', ':'), allow_nan=False), flush=True)


def intervention(mechanism, eligible, selected, changed, values=()):
    stats = {}
    if len(values):
        stats = dict(statistic_min=float(np.min(values)), statistic_median=float(np.median(values)), statistic_max=float(np.max(values)))
    diagnostic('intervention', mechanism, eligible=int(eligible), selected=int(selected), changed=int(changed), **stats)


class Assay:
    def __init__(self, ar):
        self.counts = ar['counts']
        self.mask = ar['count_mask']
        self.size, self.genes = self.counts.shape
        self.mapping = ar['gene_to_bin'].astype(np.intp, copy=False)
        self.bins = len(ar['bin_ids'])
        self.chroms = group_indices(ar['bin_chromosomes'])
        gene_ids = np.asarray([text_id(g) for g in ar['gene_ids']], dtype=str)
        self.total = np.lexsort((gene_ids, ar['ends'], ar['starts'], self.mapping))
        grouped = self.mapping[self.total]
        starts = np.flatnonzero(np.r_[True, grouped[1:] != grouped[:-1]]) if len(grouped) else np.empty(0, dtype=np.intp)
        parity = (np.arange(self.genes) - np.repeat(starts, np.diff(np.r_[starts, self.genes]))) % 2
        self.a = self.total[parity == 0]
        self.b = self.total[parity == 1]
        self.rows = np.arange(self.size, dtype=np.intp)

    def read(self, rows, genes):
        ix = np.ix_(rows, genes)
        observed = self.mask[ix]
        return np.where(observed, self.counts[ix], 0).astype(np.float64, copy=False), observed

    def depth(self, rows, genes):
        d = np.zeros(len(rows), dtype=np.float64)
        m = np.zeros(len(rows), dtype=np.int64)
        for lo, rr in blocks(rows):
            dest = slice(lo, lo + len(rr))
            for _, gg in blocks(genes, GENE_BLOCK):
                y, observed = self.read(rr, gg)
                d[dest] += y.sum(axis=1)
                m[dest] += observed.sum(axis=1)
        return d, m

    def gene_fit(self, rows, genes, depth, width, prior):
        use = depth > 0
        rows = rows[use]
        inverse_exposure = width[use] / depth[use]
        q = np.array(prior, dtype=np.float64, copy=True)
        for _, gg in blocks(genes, GENE_BLOCK):
            total = np.zeros(len(gg), dtype=np.float64)
            support = np.zeros(len(gg), dtype=np.int64)
            for lo, rr in blocks(rows):
                y, observed = self.read(rr, gg)
                y *= inverse_exposure[lo:lo + len(rr), None]
                total += y.sum(axis=0)
                support += observed.sum(axis=0)
            q[gg] = (2.0 * q[gg] + total) / (2.0 + support)
        return q

    def project(self, rows, genes, q, beta=None, dtype=np.float32, want_e=False):
        # Panel projection always returns residuals, optional expected counts, and panel usability.
        z = np.empty((len(rows), self.bins), dtype=dtype)
        eout = np.empty_like(z, dtype=np.float32) if want_e else None
        usable = np.zeros(len(rows), dtype=bool)
        spans = []
        for _, gg in blocks(genes, GENE_BLOCK):
            mb = self.mapping[gg]
            cut = np.flatnonzero(np.r_[True, mb[1:] != mb[:-1]])
            spans.append((gg, cut, mb[cut]))
        for lo, rr in blocks(rows):
            c = np.zeros((len(rr), self.bins), dtype=np.float64)
            e = np.zeros_like(c)
            for gg, cut, bb in spans:
                y, mask = self.read(rr, gg)
                c[:, bb] += np.add.reduceat(y, cut, axis=1)
                e[:, bb] += np.add.reduceat(mask * q[gg], cut, axis=1)
            depth = c.sum(axis=1)
            good = depth > 0
            exposure = np.zeros(len(rr), dtype=np.float64)
            rate = e.sum(axis=1)
            np.divide(depth, rate, out=exposure, where=good)
            e *= exposure[:, None]
            target = slice(lo, lo + len(rr))
            if want_e:
                eout[target] = e
            support = e > 0
            c += 0.5
            c /= e + 0.5
            np.log2(c, out=c)
            if beta is not None:
                c -= beta
            c[~support] = np.nan
            z[target] = c
            usable[target] = good
        return z, eout, usable


def tile_layout(chroms, width):
    tiles = [(c, seq[i:i + width]) for c, seq in enumerate(chroms) for i in range(0, len(seq), width)]
    return sorted(tiles, key=lambda tile: int(tile[1][0]))


def interval_measure(z, rows, bins, minimum):
    result = np.full(len(rows), np.nan, dtype=np.float64)
    for lo, rr in blocks(rows):
        data = z[np.ix_(rr, bins)]
        have = np.isfinite(data)
        n = have.sum(axis=1)
        score = np.sum(np.clip(data, -2, 2), where=have, axis=1, dtype=np.float64)
        np.divide(score, n, out=result[lo:lo + len(rr)], where=n >= minimum)
    return result


def bin_means(z, rows, bins):
    count = np.zeros(len(bins), dtype=np.int64)
    total = np.zeros(len(bins), dtype=np.float64)
    for _, rr in blocks(rows):
        data = z[np.ix_(rr, bins)]
        have = np.isfinite(data)
        count += have.sum(axis=0)
        total += np.sum(np.clip(data, -2, 2), where=have, axis=0, dtype=np.float64)
    mean = np.full(len(bins), np.nan, dtype=np.float64)
    np.divide(total, count, out=mean, where=count >= 3)
    return mean


def partitions(sections, supplied, hash_key):
    fold = np.zeros(len(supplied), dtype=np.int8)  # 0 = D, 1 = V, 2 = H
    for section in sections:
        ordered = sorted((int(i) for i in section if not supplied[i]), key=hash_key.__getitem__)
        fold[ordered[1::4]] = 1
        fold[ordered[3::4]] = 2
    return fold


def select_references(provisional, tiles, chrom_count, supplied_mode, supplied_d, d_t):
    n = len(d_t)
    local = np.arange(n, dtype=np.intp)
    if supplied_mode:
        cand = np.flatnonzero(supplied_d & (d_t > 0))
        totals = np.zeros(len(cand), dtype=np.int64)
        discord = np.zeros_like(totals)
        for _, bb in tiles:
            v = interval_measure(provisional, cand, bb, min(2, len(bb)))
            have = np.isfinite(v)
            if np.count_nonzero(have) >= 3:
                totals += have
                discord += have & (np.abs(v - np.median(v[have])) > 0.35)
        dropped = (totals >= 4) & (discord > 0.20 * totals)
        removed = np.count_nonzero(dropped)
        intervention(9, len(cand), removed, removed)
        return cand[~dropped]

    have_parity = np.zeros((2, n), dtype=np.int64)
    squared = np.zeros((2, n), dtype=np.float64)
    chrom_tiles = [[] for _ in range(chrom_count)]
    for j, (c, bb) in enumerate(tiles):
        chrom_tiles[c].append((j, bb))
    supported_chroms = np.zeros(n, dtype=np.int64)
    for seq in chrom_tiles:
        seen = np.zeros(n, dtype=bool)
        for j, bb in seq:
            v = interval_measure(provisional, local, bb, min(2, len(bb)))
            have = np.isfinite(v)
            seen |= have
            have_parity[j % 2] += have
            squared[j % 2] += np.where(have, v * v, 0.0)
        supported_chroms += seen
    screen = (supported_chroms >= 2) & np.all(have_parity >= 2, axis=0)
    rms = np.full_like(squared, np.nan)
    np.divide(squared, have_parity, out=rms, where=have_parity > 0)
    np.sqrt(rms, out=rms)
    low = local[screen & np.all(rms <= 0.16, axis=0)]
    high = local[screen & np.any(rms >= 0.32, axis=0)]
    if len(low) >= 4 and len(high) >= 4:
        for _, bb in tiles:
            lv = interval_measure(provisional, low, bb, min(2, len(bb)))
            hv = interval_measure(provisional, high, bb, min(2, len(bb)))
            lv, hv = lv[np.isfinite(lv)], hv[np.isfinite(hv)]
            if len(lv) >= 3 and len(hv) >= 3 and abs(lv.mean() - hv.mean()) >= 0.30:
                intervention(16, np.count_nonzero(screen), len(low), len(low))
                return low
    # Reference-screen counts are rows, not split comparisons.
    intervention(16, np.count_nonzero(screen), 0, 0)
    return local[:0]


@dataclass
class Calibration:
    q: np.ndarray
    beta: np.ndarray
    reference: np.ndarray


def calibrate(assay, drows, supplied_mode: bool, supplied_d: np.ndarray, tiles):
    d_t, m_t = assay.depth(drows, assay.total)
    d_a, m_a = assay.depth(drows, assay.a)
    ones = np.ones(assay.genes, dtype=np.float64)
    provisional_q = assay.gene_fit(drows, assay.a, d_a, m_a, ones)
    provisional, _, _ = assay.project(drows, assay.a, provisional_q)
    # The input-wide reference regime is shared metadata. Row-level
    # reference candidates and all fitting observations are discovery-only.
    ri = select_references(provisional, tiles, len(assay.chroms), supplied_mode, supplied_d, d_t)
    del provisional, provisional_q
    rrows = drows[ri]
    q0 = assay.gene_fit(drows, assay.total, d_t, m_t, ones)
    q = assay.gene_fit(rrows, assay.total, d_t[ri], m_t[ri], q0) if len(ri) else q0
    beta = np.zeros(assay.bins, dtype=np.float64)
    if len(rrows) >= 3:
        centered_on, _, _ = assay.project(rrows, assay.total, q, dtype=np.float64)
        for b in range(assay.bins):
            v = centered_on[:, b]
            have = np.isfinite(v)
            if np.count_nonzero(have) >= 3:
                beta[b] = np.median(v[have])
        del centered_on
    r = np.zeros(assay.size, dtype=bool)
    r[rrows] = True
    return Calibration(q, beta, r)


def tile_features(z, drows, a_usable, tiles):
    threshold = max(4, math.ceil(0.20 * np.count_nonzero(a_usable[drows])))
    scored = []
    for j, (_, bb) in enumerate(tiles):
        v = interval_measure(z, drows, bb, min(2, len(bb)))
        v = v[np.isfinite(v)]
        if len(v) >= threshold:
            var = np.var(v, ddof=0)
            if var > 0:
                scored.append((-var, j))
    chosen = sorted(j for _, j in sorted(scored)[:24])
    raw = np.empty((len(z), len(chosen)), dtype=np.float32)
    all_rows = np.arange(len(z), dtype=np.intp)
    for k, j in enumerate(chosen):
        _, bb = tiles[j]
        raw[:, k] = interval_measure(z, all_rows, bb, min(2, len(bb)))
    return raw, [tiles[j] for j in chosen]


def patch_embedding(ar, size, fold):
    feat = np.zeros((size, 16), dtype=np.float32)
    valid = np.zeros(size, dtype=bool)
    if bool(ar.get('image_available', False)):
        rgb = ar['image_rgb']
        centers = ar['image_coordinates']
        height, width = rgb.shape[:2]
        hh = np.asarray([0.65, 0.70, 0.29]) / 1.64
        ee = np.asarray([0.07, 0.99, 0.11]) / 1.17
        for i in np.flatnonzero(ar['image_mask']):
            x, y = centers[i]
            if not (np.isfinite(x) and np.isfinite(y) and 0 <= x < width and 0 <= y < height):
                continue
            x, y = math.floor(x + 0.5), math.floor(y + 0.5)
            if x >= width or y >= height:
                continue
            descriptor = []
            for radius in (8, 24):
                patch = rgb[max(0, y - radius):y + radius + 1, max(0, x - radius):x + radius + 1]
                if patch.size < 48:
                    break
                od = -np.log((patch.astype(np.float64) + 1) / 256) / math.log(256)
                gray = od.mean(axis=2)
                if gray.mean() < 0.04:
                    break
                h = np.sum(od * hh, axis=2)
                e = np.sum(od * ee, axis=2)
                descriptor.extend([h.mean(), e.mean(), gray.mean(), h.std(), e.std(), gray.std()])
                for ax in (1, 0):
                    descriptor.append(float(np.abs(np.diff(h, axis=ax)).mean()) if h.shape[ax] > 1 else 0.0)
            if len(descriptor) == 16:
                valid[i] = True
                feat[i] = descriptor
        discover = valid & (fold == 0)
        for k in range(16):
            base = feat[discover, k].astype(np.float64)
            center = np.median(base) if len(base) else 0.0
            scale = max(0.025, 1.4826 * np.median(np.abs(base - center))) if len(base) else 1.0
            feat[valid, k] = np.clip((feat[valid, k].astype(np.float64) - center) / scale, -4, 4)
    return feat, valid


def make_graph(ar, sections, raw, fold, hash_key, edge_rank, coordinates=None, report=True):
    s, j = raw.shape
    neighbors = np.full((s, 6), -1, dtype=np.intp)
    weights = np.zeros((s, 6), dtype=np.float64)
    feat, patch_ok = patch_embedding(ar, s, fold)
    # The clone-only shuffled rebuild still embeds patches but does not report them.
    if report:
        diagnostic('branch_coverage', 8, selected=int(np.count_nonzero(patch_ok)), eligible=s)
    xy = ar.get('coordinates') if coordinates is None else coordinates
    image_eligible = image_selected = image_changed = 0
    if j and xy is not None:
        xy = np.asarray(xy, dtype=np.float64)
        coord_ok = np.all(np.isfinite(xy), axis=1)
        spatial_mask = ar.get('spatial_valid_mask')
        if spatial_mask is not None:
            coord_ok &= spatial_mask
        have = np.isfinite(raw)
        donor_ok = coord_ok & (fold == 0) & have.any(axis=1)
        need = min(3, j)
        for sec in sections:
            donors = sec[donor_ok[sec]]
            if not len(donors):
                continue
            queries = sec[coord_ok[sec] & have[sec].any(axis=1)]
            low, high = xy[donors].min(axis=0), xy[donors].max(axis=0)
            # Grid units: rescale extreme coordinates before subtracting to avoid overflow.
            scale = 0.5 if np.max(np.maximum(np.abs(low), np.abs(high))) > np.finfo(np.float64).max / 2 else 1.0
            low, high = scale * low, scale * high
            span = float(np.max(high - low))
            with np.errstate(over='ignore', invalid='ignore'):
                if span > 0:
                    local = ((scale * xy[queries] - low) / span) * math.sqrt(len(donors))
                else:
                    local = (scale * xy[queries] - low) / scale
            grid_of = {int(i): p for i, p in zip(queries, local)}
            cells = {}
            upper = np.floor(np.max(np.asarray([grid_of[int(i)] for i in donors]), axis=0)) + 2
            for i in sorted(donors.tolist(), key=hash_key.__getitem__):
                gx, gy = (math.floor(v) for v in grid_of[i])
                cell = cells.setdefault((gx, gy), [])
                if len(cell) < 8:
                    cell.append(i)
            for i, coord in zip(queries, local):
                if not np.all((coord >= -1) & (coord < upper)):
                    continue
                gx, gy = (math.floor(v) for v in coord)
                possible = np.asarray([d for dx in (-1, 0, 1) for dy in (-1, 0, 1)
                                       for d in cells.get((gx + dx, gy + dy), ()) if d != i], dtype=np.intp)
                if not possible.size:
                    continue
                both = have[possible] & have[i]
                count = both.sum(axis=1)
                diff = raw[possible].astype(np.float64) - raw[i]
                sq = np.sum(diff * diff, where=both, axis=1)
                cand = possible[(count >= need) & (sq <= (0.45 ** 2) * count)]
                if not cand.size:
                    continue
                delta = np.asarray([grid_of[int(d)] for d in cand]) - coord
                d2 = np.sum(delta * delta, axis=1)
                rho = np.zeros(len(cand), dtype=np.float64)
                pair_ok = patch_ok[cand] & patch_ok[i]
                if pair_ok.any():
                    image_eligible += 1
                    dist = feat[cand[pair_ok]].astype(np.float64) - feat[i]
                    m = np.mean(dist * dist, axis=1)
                    rho[pair_ok] = m / (1 + m)
                order = np.lexsort((edge_rank[cand], d2 + rho))[:6]
                if np.any(rho > 0):
                    image_selected += 1
                    before = np.lexsort((edge_rank[cand], d2))[:6]
                    image_changed += int(not np.array_equal(order, before))
                neighbors[i, :len(order)] = cand[order]
                weights[i, :len(order)] = 1.0 / (1.0 + d2[order])
    if report:
        intervention(8, image_eligible, image_selected, image_changed)
    return neighbors, weights


def blend(base, neighbors, weights, mechanism):
    out = np.empty_like(base)
    eligible = selected = changed = 0
    for lo in range(0, len(base), ROW_BLOCK):
        sl = slice(lo, lo + ROW_BLOCK)
        own = base[sl]
        support = np.isfinite(own)
        top = np.zeros(own.shape, dtype=np.float64)
        bot = np.zeros_like(top)
        for k in range(6):
            nr = neighbors[sl, k]
            linked = nr >= 0
            if not linked.any():
                continue
            vals = base[nr[linked]]
            has = np.isfinite(vals)
            w = weights[sl, k][linked, None]
            bot[linked] += has * w
            top[linked] += np.where(has, vals, 0) * w
        use = support & (bot > 0)
        dest = out[sl]
        dest[:] = own
        dest[use] = 0.65 * own[use].astype(np.float64) + 0.35 * top[use] / bot[use]
        eligible += np.count_nonzero(support)
        selected += np.count_nonzero(use)
        changed += np.count_nonzero(dest[use] != own[use])
    intervention(mechanism, eligible, selected, changed)
    if selected:
        diagnostic('smoothing', mechanism, entries=int(selected), mean_own_weight=0.65)
    return out


@dataclass
class Event:
    bins: np.ndarray
    contrast: float

    @property
    def direction(self):
        return 1 if self.contrast > 0 else -1


def resegment(profile, chroms, proposal=None):
    best = None
    best_score = 0.0
    best_key = None
    if proposal is not None:
        chosen_chrom, proposal_bins = proposal
        chrom_iter = ((chosen_chrom, chroms[chosen_chrom]),)
    else:
        chrom_iter = enumerate(chroms)
    for _, bb in chrom_iter:
        if len(bb) < 2:
            continue
        p = profile[bb]
        on_tile = np.isin(bb, proposal_bins) if proposal is not None else None
        for i in range(len(bb) - 1):
            if not np.isfinite(p[i]) or abs(p[i]) < 0.12:
                continue
            signed = np.sign(p[i])
            total = p[i]
            intersects = (on_tile is None) or bool(on_tile[i])
            for end in range(i + 1, min(i + 12, len(bb))):
                if not (signed * p[end] >= 0.12):
                    break
                total += p[end]
                intersects = intersects or bool(on_tile[end])
                if not intersects:
                    continue
                length = end - i + 1
                score = total * total / length
                key = (int(bb[i]), int(bb[end]))
                if score > best_score or (score == best_score and key < best_key):
                    best_score, best_key = score, key
                    best = Event(bb[i:end + 1], total / length)
    return best


def cut_routes(features, rows, k, t):
    v = features[rows, k].astype(np.float64)
    return rows[v < t - 0.08], rows[v > t + 0.08]


BEAM_WIDTH = 4
MAX_DEPTH = 3
CUT_QUANTILES = (0.20, 0.50, 0.80)


def route_codes(values, threshold):
    codes = np.zeros(len(values), dtype=np.int8)
    codes[values < threshold - 0.08] = -1
    codes[values > threshold + 0.08] = 1
    return codes


def spatial_partitions(rows, spatial):
    if spatial is None:
        return ()
    xy, valid, section_id = spatial
    layouts = np.zeros((2 * len(CUT_QUANTILES), len(rows)), dtype=np.int8)
    present = np.flatnonzero(valid[rows])
    for local in group_indices(section_id[rows[present]]):
        j = present[local]
        if len(j) < 4:
            continue
        for axis in range(2):
            coord = xy[rows[j], axis]
            for p, threshold in enumerate(np.quantile(coord, CUT_QUANTILES, method='inverted_cdf')):
                low, high = coord < threshold, coord > threshold
                if low.any() and high.any():
                    index = axis * len(CUT_QUANTILES) + p
                    layouts[index, j[low]] = -1
                    layouts[index, j[high]] = 1
    return tuple(layout for layout in layouts if np.any(layout))


def location_rank(membership, layouts, min_child):
    score = 0.0
    for layout in layouts:
        common = (membership != 0) & (layout != 0)
        if np.count_nonzero(common) < 2 * min_child:
            continue
        a = membership[common].astype(np.float64)
        b = layout[common].astype(np.float64)
        if min(np.count_nonzero(a < 0), np.count_nonzero(a > 0)) < min_child:
            continue
        a -= a.mean()
        b -= b.mean()
        denominator = float(np.dot(a, a) * np.dot(b, b))
        if denominator > 0:
            score = max(score, float(np.dot(a, b) ** 2 / denominator) * len(a) / len(membership))
    return score


def proposal_beam(features, rows, spatial=None):
    n = len(rows)
    min_child = max(6, math.ceil(0.02 * n))
    if n < 2 * min_child:
        return []
    layouts = spatial_partitions(rows, spatial)
    candidates = []
    for k in range(features.shape[1]):
        v = features[rows, k].astype(np.float64)
        have = np.isfinite(v)
        if np.count_nonzero(have) < 2 * min_child:
            continue
        for p, t in enumerate(np.quantile(v[have], CUT_QUANTILES, method='linear')):
            routes = route_codes(v, t)
            l, r = v[routes < 0], v[routes > 0]
            if len(l) < min_child or len(r) < min_child:
                continue
            rna = len(l) * len(r) * (l.mean() - r.mean()) ** 2 / ((len(l) + len(r)) * n)
            candidates.append((k, p, float(t), routes, float(rna), location_rank(routes, layouts, min_child)))
    # Spatial agreement changes ranking, not molecular feasibility.
    rank_by_location = any(c[5] > 0 for c in candidates)
    score_index = 5 if rank_by_location else 4
    candidates.sort(key=lambda c: (-c[score_index], c[0], c[1]))
    selected = []
    chosen_tiles = set()
    diverse = max(1, math.ceil(0.10 * n))
    while candidates and len(selected) < BEAM_WIDTH:
        remaining = []
        chosen = None
        priority = -1
        for c in candidates:
            distance = min((min(np.count_nonzero(c[3] != r), np.count_nonzero(c[3] != -r))
                            for _, r in selected), default=n)
            if distance == 0:
                continue
            remaining.append(c)
            fresh = c[0] not in chosen_tiles
            rank = 2 if fresh and distance >= diverse else int(fresh or distance >= diverse)
            if rank > priority:
                chosen, priority = c, rank
        if chosen is None:
            break
        k, _, t, routes, _, _ = chosen
        selected.append(((k, t), routes))
        chosen_tiles.add(k)
        candidates = remaining  # The next pass discards the selected partition and its aliases.
    return selected


def requirement(event):
    return max(2, (len(event.bins) + 1) // 2)


def b_summaries(assay, cal, rows, events, groups=None, paired_bins=True):
    values = np.full((len(events), len(rows)), np.nan, dtype=np.float64)
    totals = [np.zeros((2, len(ev.bins)), dtype=np.float64) for ev in events] if groups is not None else None
    counts = [np.zeros_like(t, dtype=np.int64) for t in totals] if totals is not None else None
    # Also bound the concurrent float64 C/E/expression buffers, not merely output bytes.
    block_rows = min(ROW_BLOCK, max(1, (8 << 20) // (4 * max(1, assay.bins))))
    for lo, rr in blocks(rows, block_rows):
        b, _, _ = assay.project(rr, assay.b, cal.q, cal.beta)
        dest = slice(lo, lo + len(rr))
        for j, ev in enumerate(events):
            data = b[:, ev.bins]
            have = np.isfinite(data)
            clipped = np.clip(data, -2, 2)
            n = have.sum(axis=1)
            summed = np.sum(clipped, where=have, axis=1, dtype=np.float64)
            result = values[j, dest]
            np.divide(summed, n, out=result, where=n >= requirement(ev))
            if groups is not None:
                route = groups[j][dest]
                for arm in range(2):
                    keep = route == (-1 if arm == 0 else 1)
                    if paired_bins:
                        keep &= np.isfinite(result)
                    use = have & keep[:, None]
                    counts[j][arm] += use.sum(axis=0)
                    totals[j][arm] += np.sum(clipped, where=use, axis=0, dtype=np.float64)
        del b
    if totals is None:
        return values, None
    profiles = [np.full_like(t, np.nan) for t in totals]
    for mean, total, count in zip(profiles, totals, counts):
        np.divide(total, count, out=mean, where=count >= 3)
    return values, profiles


def fit_b(values, routes):
    left = values[(routes < 0) & np.isfinite(values)]
    right = values[(routes > 0) & np.isfinite(values)]
    if min(len(left), len(right)) < 4:
        return None
    lm, rm = float(left.mean()), float(right.mean())
    pooled = (len(left) * lm + len(right) * rm) / (len(left) + len(right))
    return pooled, lm, rm, len(left), len(right)


def confirm_split(fitted, values, routes, profile, event):
    lv = values[(routes < 0) & np.isfinite(values)]
    rv = values[(routes > 0) & np.isfinite(values)]
    nl, nr = len(lv), len(rv)
    if min(nl, nr) < 4:
        return None
    pooled, lm, rm, ndl, ndr = fitted
    lg = (lv - pooled) ** 2 - (lv - lm) ** 2
    rg = (rv - pooled) ** 2 - (rv - rm) ** 2
    wl, wr = nl / (nl + nr), nr / (nl + nr)
    gain = float(wl * lg.mean() + wr * rg.mean())
    el, er = min(nl, 32), min(nr, 32)
    se = math.sqrt(wl ** 2 * float(lg.var(ddof=1)) / el + wr ** 2 * float(rg.var(ddof=1)) / er)
    critical = float(stdtrit(min(el, er) - 1, 1 - 0.05 / BEAM_WIDTH))
    lower = gain - critical * se
    diff = float(rv.mean() - lv.mean())
    threshold = max(0.12, 2 * math.sqrt(0.05 ** 2 + np.var(lv, ddof=1) / nl + np.var(rv, ddof=1) / nr))
    coherent = np.count_nonzero((profile[1] - profile[0]) * event.direction >= 0.08) >= 2
    passed = (lower > 0 and (rm - lm) * event.direction > 0
              and diff * event.direction >= threshold and coherent)
    return passed, gain, lower, min(ndl, ndr, nl, nr)


def certify_leaf(assay, cal, a, drows, vrows, all_bins):
    event = resegment(bin_means(a, drows, all_bins), assay.chroms)
    if event is None or len(vrows) < 4:
        return None, None
    values, profiles = b_summaries(assay, cal, vrows, [event],
                                  [np.full(len(vrows), -1, dtype=np.int8)], paired_bins=False)
    v = values[0, np.isfinite(values[0])]
    if len(v) < 4:
        return None, None
    mean = v.mean()
    threshold = max(0.12, 2 * math.sqrt(0.05 ** 2 + np.var(v, ddof=1) / len(v)))
    if mean * event.direction < threshold:
        return None, mean
    p = profiles[0][0]
    return (event if np.count_nonzero(p * event.direction >= 0.08) >= 2 else None), mean


@dataclass
class CertifiedNode:
    drows: np.ndarray
    vrows: np.ndarray
    cut: object = None
    children: tuple = ()
    event: object = None


def choose_split(assay, cal, a, features, tiles, dr, vr, spatial, counts):
    counts.searches += 1
    beam = proposal_beam(features, dr, spatial)
    counts.proposed += len(beam)
    events, memberships, cuts, slots = [], [], [], []
    for slot, (cut, routes) in enumerate(beam):
        tile, _ = cut
        chrom, bins = tiles[tile]
        bb = assay.chroms[chrom]
        profile = np.full(assay.bins, np.nan, dtype=np.float64)
        profile[bb] = bin_means(a, dr[routes > 0], bb) - bin_means(a, dr[routes < 0], bb)
        event = resegment(profile, assay.chroms, tiles[tile])
        if event is None:
            continue
        counts.intervals.append(event.contrast)
        counts.moved += int(not np.array_equal(event.bins, bins))
        counts.alternative_intervals += int(slot > 0)
        cuts.append(cut)
        slots.append(slot)
        events.append(event)
        memberships.append(routes)
    if not events:
        return None
    discovery, _ = b_summaries(assay, cal, dr, events)
    fits = [fit_b(y, r) for y, r in zip(discovery, memberships)]
    del discovery
    viable = [j for j, fitted in enumerate(fits) if fitted is not None]
    counts.fitted += len(viable)
    if not viable:
        return None
    vroutes = [route_codes(features[vr, cuts[j][0]].astype(np.float64), cuts[j][1]) for j in viable]
    validation, profiles = b_summaries(assay, cal, vr, [events[j] for j in viable], vroutes)
    best = None
    best_rank = None
    for j, route, y, profile in zip(viable, vroutes, validation, profiles):
        compared = confirm_split(fits[j], y, route, profile, events[j])
        if compared is None:
            continue
        passed, gain, lower, support = compared
        counts.gains.append(gain)
        counts.support.append(support)
        if slots[j] > 0:
            counts.alternative_gains.append(gain)
        counts.passed += int(passed)
        rank = (lower, gain, -slots[j])
        if passed and (best_rank is None or rank > best_rank):
            best_rank = rank
            best = (cuts[j], memberships[j], route, gain)
    return best


class BeamCounts:
    def __init__(self):
        self.searches = self.proposed = self.moved = self.fitted = self.passed = self.alternative_intervals = 0
        self.intervals, self.gains, self.support, self.alternative_gains, self.adopted_gains = [], [], [], [], []


def make_tree(assay, cal, a, features, tiles, d, v, spatial):
    counts = BeamCounts()
    all_bins = np.arange(assay.bins, dtype=np.intp)
    leaves = certified = 0
    leaf_delta = []

    def grow(dr, vr, depth):
        nonlocal leaves, certified
        node = CertifiedNode(dr, vr)
        split = choose_split(assay, cal, a, features, tiles, dr, vr, spatial, counts) if depth < MAX_DEPTH else None
        if split is not None:
            node.cut, routes, vroutes, gain = split
            counts.adopted_gains.append(gain)
            node.children = tuple(grow(dr[routes == sign], vr[vroutes == sign], depth + 1)
                                  for sign in (-1, 1))
            return node
        leaves += 1
        node.event, delta = certify_leaf(assay, cal, a, dr, vr, all_bins)
        if delta is not None:
            leaf_delta.append(delta)
        certified += int(node.event is not None)
        return node

    tree = grow(d, v, 0) if len(d) else None
    intervention(12, BEAM_WIDTH * counts.searches, counts.proposed, 0)
    intervention(1, counts.proposed, len(counts.intervals), counts.moved, counts.intervals)
    intervention(0, len(counts.intervals), counts.fitted, 0)
    intervention(2, counts.fitted, len(counts.gains), 0, counts.gains)
    intervention(10, len(counts.gains), counts.passed, 0, counts.support)
    intervention(11, counts.alternative_intervals, len(counts.alternative_gains), 0, counts.alternative_gains)
    intervention(13, counts.passed, len(counts.adopted_gains), len(counts.adopted_gains), counts.adopted_gains)
    intervention(3, leaves, certified, certified, leaf_delta)
    return tree, len(counts.adopted_gains), certified


def clone_assignments(assay, cal, fold, a, a_usable, raw, features, tiles, spatial=None):
    eligible = a_usable & ~cal.reference & np.isfinite(raw).any(axis=1)
    diagnostic('branch_coverage', 4, selected=int(np.count_nonzero(eligible)), eligible=assay.size)
    d = np.flatnonzero(eligible & (fold == 0))
    v = np.flatnonzero(eligible & (fold == 1))
    fixed, adopted, certified = make_tree(assay, cal, a, features, tiles, d, v, spatial)
    labels = np.full(assay.size, -1, dtype=np.int32)
    h = np.flatnonzero(eligible & (fold == 2))
    k = candidates = assigned = converted = 0

    def assign(node, hr):
        nonlocal k, candidates, assigned, converted
        if node.cut is not None:
            lh, rh = cut_routes(features, hr, *node.cut)
            left = assign(node.children[0], lh)
            right = assign(node.children[1], rh)
            converted += int(left and right)
            return left or right
        if node.event is not None:
            group = np.concatenate((node.drows, node.vrows, hr))
            candidates += len(group)
            values = interval_measure(a, group, node.event.bins, requirement(node.event))
            keep = group[values * node.event.direction >= 0.06]
            if len(keep):
                labels[keep] = k
                k += 1
                assigned += len(keep)
                return True
        return False

    if fixed is not None:
        assign(fixed, h)
    intervention(4, np.count_nonzero(eligible), candidates, assigned)
    intervention(14, adopted, converted, 0)
    intervention(15, certified, k, 0)
    return labels, k


OFFSETS = -2.0 + 0.025 * np.arange(161, dtype=np.float64)


def history_chromosomes(by_chrom, m):
    states = np.arange(max(1, m - 2), m + 3)
    dose = np.log2(states / m)
    weights = np.asarray([0.64, 0.15, 0.03])[np.abs(states - m)]
    log_w = np.log(weights / weights.sum())
    core = np.abs(states - m) <= 1
    log_columns = np.zeros((len(by_chrom), len(OFFSETS)), dtype=np.float64)
    distance = np.zeros(len(OFFSETS), dtype=np.float64)
    for i, summaries in enumerate(by_chrom):
        for r, sigma in summaries:
            sq = ((r - OFFSETS[:, None] - dose) / sigma) ** 2
            log_columns[i] += logsumexp(log_w - 0.5 * sq, axis=1) - math.log(sigma) - 0.5 * math.log(2 * math.pi)
            distance += sq[:, core].min(axis=1) / (len(summaries) * len(by_chrom))
        log_columns[i] /= len(summaries)
    return log_columns, distance.min()


def history_likelihood(tiles):
    by_chrom = [v for v in tiles if v]
    r = [x for v in by_chrom for x, _ in v]
    if len(r) < 6 or len(by_chrom) < 3:
        return np.nan, None
    col0, d0 = history_chromosomes(by_chrom, 2)
    col1, d1 = history_chromosomes(by_chrom, 4)
    tot0, tot1 = col0.sum(axis=0), col1.sum(axis=0)
    l0 = logsumexp(tot0) - math.log(len(OFFSETS))
    l1 = logsumexp(tot1) - math.log(len(OFFSETS))
    diff = l1 - l0
    sign = np.sign(diff)
    if (max(r) - min(r) <= 0.25 or (d0 <= 1 and d1 <= 1) or abs(d0 - d1) <= 0.25
            or sign == 0 or sign != np.sign(d0 - d1)):
        return 0.5, diff
    for c0, c1 in zip(col0, col1):
        loo = logsumexp(tot1 - c1) - logsumexp(tot0 - c0)
        if np.sign(loo) != sign:
            return 0.5, diff
    return 0.05 + 0.90 * expit(np.clip(diff / 2, -6, 6)), diff


def infer_history(assay, cal, fold, labels, k):
    scores = np.full(k, np.nan, dtype=np.float32)
    diagnostics = []
    refs = np.flatnonzero(cal.reference)
    h = np.flatnonzero((fold == 2) & (labels >= 0))
    if k and len(refs) >= 4 and len(h) >= 4:
        support = np.zeros(assay.bins, dtype=np.int64)
        for _, rows in blocks(refs):
            ref_b, _, _ = assay.project(rows, assay.b, cal.q, cal.beta)
            support += np.isfinite(ref_b).sum(axis=0)
        del ref_b
        hb, _, _ = assay.project(h, assay.b, cal.q, cal.beta)
        history_tiles = [(c, bb[support[bb] >= 4], max(2, (len(bb) + 1) // 2))
                         for c, bb in tile_layout(assay.chroms, 8)]
        h_labels = labels[h]
        for i in range(k):
            members = np.flatnonzero(h_labels == i)
            if len(members) < 4:
                continue
            tiles = [[] for _ in assay.chroms]
            for c, usable_bins, required in history_tiles:
                if len(usable_bins) < required:
                    continue
                v = interval_measure(hb, members, usable_bins, required)
                v = v[np.isfinite(v)]
                if len(v) >= 4:
                    tiles[c].append((v.mean(), max(0.12, v.std(ddof=1) / math.sqrt(len(v)))))
            scores[i], evidence = history_likelihood(tiles)
            if evidence is not None:
                diagnostics.append(evidence)
    intervention(5, k, len(diagnostics), len(diagnostics), diagnostics)
    return scores


def ordinal_smooth(z, exposure, chroms):
    u = np.empty_like(z)
    selected = changed = eligible = 0
    for lo in range(0, len(z), ROW_BLOCK):
        sl = slice(lo, lo + ROW_BLOCK)
        for bb in chroms:
            own = np.clip(z[sl, bb], -2, 2)
            use = np.isfinite(own)
            residual = np.where(use, own, 0).astype(np.float64)
            w = exposure[sl, bb].astype(np.float64)
            w /= w + 2.0
            top = 3 * w * residual
            bot = 3 * w
            extra = np.zeros_like(use)
            for delta in (1, 2):
                if delta >= len(bb):
                    continue
                weight = (3 - delta) * w
                top[:, :-delta] += (weight * residual)[:, delta:]
                top[:, delta:] += (weight * residual)[:, :-delta]
                bot[:, :-delta] += weight[:, delta:]
                bot[:, delta:] += weight[:, :-delta]
                extra[:, :-delta] |= use[:, delta:]
                extra[:, delta:] |= use[:, :-delta]
            active = use & extra
            dest = own.copy()
            dest[active] = top[active] / bot[active]
            u[sl, bb] = dest
            eligible += np.count_nonzero(use)
            selected += np.count_nonzero(active)
            changed += np.count_nonzero(dest[active] != own[active])
    intervention(11, eligible, selected, changed)
    return u


def relative_cna(assay, cal, neighbors, weights):
    z, exposure, _ = assay.project(assay.rows, assay.total, cal.q, cal.beta, want_e=True)
    callable_mask = np.isfinite(z)
    u = ordinal_smooth(z, exposure, assay.chroms)
    del z, exposure
    return blend(u, neighbors, weights, 7), callable_mask


def proposal_spatial(ar, sections, size):
    xy = ar.get('coordinates')
    if xy is None:
        return None
    xy = np.asarray(xy, dtype=np.float64)
    valid = np.all(np.isfinite(xy), axis=1)
    spatial_mask = ar.get('spatial_valid_mask')
    if spatial_mask is not None:
        valid &= spatial_mask
    ids = np.empty(size, dtype=np.intp)
    for i, rows in enumerate(sections):
        ids[rows] = i
    return xy, valid, ids


def estimate(ar, clone_proposal='fusion'):
    assay = Assay(ar)
    supplied = ar['reference_mask']
    sections = group_indices(ar['section_ids'])
    ids = [text_id(i) for i in ar['spot_ids']]
    hash_key = [(hashlib.sha256(t.encode('utf-8')).digest(), t, i) for i, t in enumerate(ids)]
    edge_rank = np.empty(assay.size, dtype=np.intp)
    edge_rank[sorted(range(assay.size), key=lambda i: (ids[i], i))] = np.arange(assay.size, dtype=np.intp)
    fold = partitions(sections, supplied, hash_key)
    drows = np.flatnonzero(fold == 0)
    tiles = tile_layout(assay.chroms, 4)
    supplied_mode = bool(supplied.any())
    cal = calibrate(assay, drows, supplied_mode, supplied[drows], tiles)
    a, _, usable = assay.project(assay.rows, assay.a, cal.q, cal.beta)
    raw, chosen_tiles = tile_features(a, drows, usable, tiles)
    neighbors, weights = make_graph(ar, sections, raw, fold, hash_key, edge_rank)
    spatial = None
    if clone_proposal == 'fusion':
        features = blend(raw, neighbors, weights, 6)
    elif clone_proposal == 'shuffled-coordinate':
        info = proposal_spatial(ar, sections, assay.size)
        if info is None:
            features = raw
        else:
            xy, valid, _ = info
            shuffled = xy.copy()
            rng = np.random.default_rng(73129)
            for sec in sections:
                indices = sec[valid[sec]]
                indices = indices[np.argsort(edge_rank[indices])]
                shuffled[indices] = xy[rng.permutation(indices)]
            nn, ww = make_graph(ar, sections, raw, fold, hash_key, edge_rank, coordinates=shuffled, report=False)
            features = blend(raw, nn, ww, 6)
            del nn, ww
    else:
        features = raw
        if clone_proposal == 'coordinate-only':
            spatial = proposal_spatial(ar, sections, assay.size)
    labels, k = clone_assignments(assay, cal, fold, a, usable, raw, features, chosen_tiles, spatial)
    del a, raw, features
    wgd = infer_history(assay, cal, fold, labels, k)
    cna, callable_mask = relative_cna(assay, cal, neighbors, weights)
    return dict(relative_cna=cna, callable_mask=callable_mask, clone_labels=labels,
                wgd_clone_ids=np.arange(k, dtype=np.int32), wgd_score=wgd, normal_reference_mask=cal.reference)


def main():
    parser = argparse.ArgumentParser(description='Host-bin relative CNA and subclone WGD inference')
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--clone-proposal', default='fusion',
                        choices=('fusion', 'a-only', 'coordinate-only', 'shuffled-coordinate'),
                        help='Development control for clone proposals only; leaves CNA unchanged.')
    args = parser.parse_args()
    with np.load(args.input, allow_pickle=False) as ar:
        result = estimate(ar, args.clone_proposal)
    with open(args.output, 'wb') as out:
        np.savez_compressed(out, **result)


if __name__ == '__main__':
    main()
