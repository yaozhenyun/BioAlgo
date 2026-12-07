"""Held-out interval fusion on immutable host RNA bins."""
import argparse
import json
import math
import os
from typing import NamedTuple

for _name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '2'
import numpy as np


class Assay(NamedTuple):
    counts: np.ndarray
    mask: np.ndarray
    gene_bin: np.ndarray
    genes: np.ndarray
    channels: tuple
    bins: int


class Calibration(NamedTuple):
    used: np.ndarray
    rates: np.ndarray
    support: np.ndarray
    relative_rates: np.ndarray


class Layout(NamedTuple):
    chromosomes: tuple
    windows: np.ndarray
    lengths: np.ndarray
    runs: tuple


def diagnostic(stage, mechanism_id, **fields):
    print('[bioalgo-diagnostic] ' + json.dumps(dict(stage=stage, mechanism_id=mechanism_id, **fields),
                                               separators=(',', ':'), allow_nan=False))


def genomic_layout(bin_chr):
    groups = {}
    for b, chrom in enumerate(bin_chr):
        groups.setdefault(chrom, []).append(b)
    chromosomes = tuple(np.asarray(v, dtype=np.intp) for v in groups.values())
    ordered = sorted((int(v[j]), c, v[j:j+4]) for c, v in enumerate(chromosomes)
                     for j in range(0, len(v), 4))
    windows = np.full((len(ordered), 4), -1, dtype=np.intp)
    lengths = np.empty(len(ordered), dtype=np.intp)
    runs = [[] for _ in chromosomes]
    for w, (_, c, bins) in enumerate(ordered):
        lengths[w] = len(bins)
        windows[w, :len(bins)] = bins
        runs[c].append(w)
    return Layout(chromosomes, windows, lengths, tuple(np.asarray(v, dtype=np.intp) for v in runs))


def fold_membership(section, supplied):
    # Every flagged row is frozen in D before any count-based operation.
    rank = np.zeros(int(section.max()) + 1 if section.size else 0, dtype=np.intp)
    discovery = np.ones(len(section), dtype=bool)
    for i in np.flatnonzero(~supplied):
        s = section[i]
        discovery[i] = rank[s] % 2 == 0
        rank[s] += 1
    return discovery


def blocks(n, width=0):
    size = min(128, max(1, 262144 // max(1, width)))
    for i in range(0, n, size):
        yield slice(i, min(i + size, n))


def gene_tiles(genes):
    for j in range(0, len(genes), 128):
        yield genes[j:j+128]


def observed(data, rows, genes):
    idx = np.ix_(rows, genes)
    m = data.mask[idx]
    return np.where(m, data.counts[idx], 0), m


def positive_rows(data):
    good = np.zeros(len(data.counts), dtype=bool)
    for sl in blocks(len(good)):
        for gs in gene_tiles(data.genes):
            good[sl] |= np.any((data.counts[sl, gs] > 0) & data.mask[sl, gs], axis=1)
    return good


def fit_rates(data, rows, genes):
    """Return aligned to genes: float64 rates and int64 positive-depth donor counts."""
    num = np.ones(len(genes), dtype=np.float64)
    n = np.zeros(len(genes), dtype=np.int64)
    for sl in blocks(len(rows)):
        rr = rows[sl]
        d = np.zeros(len(rr), dtype=np.float64)
        m = np.zeros(len(rr), dtype=np.int64)
        for gg in gene_tiles(genes):
            y, a = observed(data, rr, gg)
            d += y.sum(axis=1, dtype=np.float64)
            m += a.sum(axis=1)
        ok = d > 0
        factor = np.divide(m, d, out=np.zeros_like(d), where=ok)
        j = 0
        for gg in gene_tiles(genes):
            y, a = observed(data, rr, gg)
            end = j + len(gg)
            num[j:end] += (y * factor[:, None]).sum(axis=0, dtype=np.float64)
            n[j:end] += (a & ok[:, None]).sum(axis=0)
            j = end
    return num / (1 + n), n


def bin_block(data, rows, genes, rates, real=None, history=False):
    """One row tile of log ratios. If requested, also return its real assay support."""
    shape = (len(rows), data.bins)
    yb = np.zeros(shape, dtype=np.float64)
    qb = np.zeros(shape, dtype=np.float64)
    rb = np.zeros(shape, dtype=bool) if real is not None else None
    for gg in gene_tiles(genes):
        y, a = observed(data, rows, gg)
        b = data.gene_bin[gg]
        beg = np.r_[0, np.flatnonzero(b[1:] != b[:-1]) + 1]
        targets = b[beg]
        yb[:, targets] += np.add.reduceat(y, beg, axis=1, dtype=np.float64)
        qb[:, targets] += np.add.reduceat(a * rates[gg], beg, axis=1, dtype=np.float64)
        if rb is not None:
            rb[:, targets] |= np.logical_or.reduceat(a & real[gg], beg, axis=1)
    depth = yb.sum(axis=1, dtype=np.float64)
    q = qb.sum(axis=1, dtype=np.float64)
    mask = (depth[:, None] > 0) & (qb > 0)
    qb *= np.divide(depth, q, out=np.zeros_like(depth), where=q > 0)[:, None]
    if history:
        mask &= qb >= 2
    yb += 0.5
    qb += 0.5
    yb /= qb
    np.log2(yb, out=yb)
    np.clip(yb, -2, 2, out=yb)
    yb[~mask] = np.nan
    return yb.astype(np.float32), rb


def window_block(lr, windows, lengths):
    """Float64 window means with half-window support, and uint8 bin counts."""
    shape = (len(lr), len(windows))
    total = np.zeros(shape, dtype=np.float64)
    n = np.zeros(shape, dtype=np.uint8)
    for j in range(4):
        which = np.flatnonzero(lengths > j)
        x = lr[:, windows[which, j]]
        ok = np.isfinite(x)
        total[:, which] += np.where(ok, x, 0.)
        n[:, which] += ok
    valid = n >= ((lengths + 1) // 2)[None, :]
    np.divide(total, n, out=total, where=valid)
    total[~valid] = np.nan
    return total, n


def max_signal(z, witness):
    if z.shape[1] == 0:
        return np.full(z.shape[0], np.nan)
    u = np.max(np.where(witness, np.abs(z), -np.inf), axis=1)
    u[~np.isfinite(u)] = np.nan
    return u


def pilot_signal(data, rows, rates, layout):
    u = np.full(len(rows), np.nan, dtype=np.float64)
    for sl in blocks(len(rows), data.bins):
        lr, _ = bin_block(data, rows[sl], data.channels[0], rates)
        z, n = window_block(lr, layout.windows, layout.lengths)
        u[sl] = max_signal(z, (n >= 2) & np.isfinite(z))
    return u


def calibrate(data, supplied, discovery, f_positive, layout):
    initial = supplied & f_positive if supplied.any() else discovery & f_positive
    rows = np.flatnonzero(initial)
    a = data.channels[0]
    pilot = np.ones(len(data.gene_bin), dtype=np.float64)
    pilot[a], _ = fit_rates(data, rows, a)
    u = pilot_signal(data, rows, pilot, layout)
    used = np.zeros_like(supplied)
    if supplied.any():
        used[rows] = True
        finite = np.isfinite(u)
        if np.count_nonzero(finite) >= 6:
            center = np.median(u[finite])
            mad = np.median(np.abs(u[finite] - center))
            used[rows[u > center + max(0.25, 3 * 1.4826 * mad)]] = False
    else:
        quiet = u <= 0.15
        if np.count_nonzero(quiet) >= 6 and np.count_nonzero(u >= 0.40) >= 6:
            used[rows[quiet]] = True
    p = np.ones_like(pilot)
    n = np.zeros(len(p), dtype=np.int64)
    q = np.ones_like(p)
    rrows = np.flatnonzero(used)
    drows = np.flatnonzero(discovery & f_positive)
    for genes in data.channels:
        pr, nr = fit_rates(data, rrows, genes)
        missing = nr == 0
        p[genes], n[genes], q[genes] = pr, nr, pr
        if missing.any():
            # Fit virtual rates with the full channel's depth and assay size.
            pv, _ = fit_rates(data, drows, genes)
            q[genes[missing]] = pv[missing]
    return Calibration(used, p, n, q)


def proposal_observations(data, cal, layout):
    s = len(data.counts)
    w = len(layout.windows)
    z = np.empty((s, w), dtype=np.float32)
    witness = np.empty((s, w), dtype=bool)
    u = np.full(s, np.nan, dtype=np.float64)
    for sl in blocks(s, data.bins):
        rows = np.arange(sl.start, sl.stop)
        lr, _ = bin_block(data, rows, data.channels[0], cal.relative_rates)
        vals, n = window_block(lr, layout.windows, layout.lengths)
        ok = (n >= 2) & np.isfinite(vals)
        z[sl], witness[sl] = vals, ok
        u[sl] = max_signal(vals, ok)
    ref_u = np.sort(u[cal.used & np.isfinite(u)])
    threshold = max(0.22, ref_u[math.ceil(0.95 * len(ref_u)) - 1]) if len(ref_u) else 0.30
    return z, witness, (~cal.used) & (u > threshold)


def select_features(z, screen, discovery):
    pool = np.flatnonzero(screen & discovery)
    ranked = []
    for w in range(z.shape[1]):
        col = z[pool, w]
        q = np.sort(col[np.isfinite(col)].astype(np.float64))
        n = len(q)
        if n >= 4:
            iqr = q[math.ceil(0.75 * n) - 1] - q[math.ceil(0.25 * n) - 1]
            ranked.append((-float(iqr), w))
    chosen = [w for _, w in sorted(ranked)[:24]]
    minimum = max(1, (len(chosen) + 2) // 3)
    raw = z[:, chosen]
    fit_rows = pool[np.count_nonzero(np.isfinite(raw[pool]), axis=1) >= minimum]
    keep = np.any(np.isfinite(raw[fit_rows]), axis=0)
    return raw[:, keep], fit_rows, minimum


def image_features(archive, s):
    out = np.full((s, 20), np.nan, dtype=np.float32)
    if not bool(archive['image_available'].item()):
        diagnostic('branch_coverage', 2, eligible=0, selected=0)
        return out
    image_mask = archive['image_mask']
    eligible = int(np.count_nonzero(image_mask))
    rgb = archive['image_rgb']
    selected = 0
    if rgb.ndim == 3 and rgb.shape[2] == 3 and rgb.dtype == np.uint8 and rgb.size:
        xy = archive['image_coordinates']
        h, w = rgb.shape[:2]
        for i in np.flatnonzero(image_mask):
            x, y = xy[i]
            if not (np.isfinite(x) and np.isfinite(y) and 0 <= x < w and 0 <= y < h):
                continue
            px, py = math.ceil(float(x) - 0.5), math.ceil(float(y) - 0.5)
            if not (0 <= px < w and 0 <= py < h):
                continue
            feat = []
            for r in (4, 10):
                patch = rgb[max(0, py-r):min(h, py+r+1), max(0, px-r):min(w, px+r+1)]
                area = patch.shape[0] * patch.shape[1]
                if 2 * area < (2*r+1)**2:
                    break
                good = patch.sum(axis=2, dtype=np.uint16) < 720
                if 4 * np.count_nonzero(good) < area:
                    break
                od = -np.log((patch.astype(np.float64) + 1.) / 256.) / math.log(256.)
                val = od[good]
                g = od.mean(axis=2)
                dx = np.abs(g[:, 1:] - g[:, :-1])[good[:, 1:] & good[:, :-1]]
                dy = np.abs(g[1:, :] - g[:-1, :])[good[1:, :] & good[:-1, :]]
                grad = np.concatenate((dx, dy))
                hist = np.histogram(grad, bins=(0, 0.05, 0.15, 0.30, 1.))[0]
                feat.extend(np.r_[val.mean(axis=0), val.std(axis=0), hist / max(1, len(grad))])
            if len(feat) == 20:
                out[i] = np.clip(feat, 0., 1.)
                selected += 1
    diagnostic('branch_coverage', 2, eligible=eligible, selected=selected)
    return out


def graph(raw, xy, spatial, strata, pool, image, image_stat):
    s = len(raw)
    ids = np.full((s, 6), -1, dtype=np.intp)
    weights = np.zeros((s, 6), dtype=np.float64)
    rows = pool[spatial[pool] & np.all(np.isfinite(xy[pool]), axis=1)]
    rows = rows[np.argsort(strata[rows], kind='stable')]
    if not len(rows):
        return ids, weights
    for rr in np.split(rows, np.flatnonzero(np.diff(strata[rows])) + 1):
        if len(rr) < 2:
            continue
        image_stat[0] += len(rr)
        coords = xy[rr].astype(np.float64)
        with np.errstate(over='ignore'):
            span = float(np.max(np.max(coords, axis=0) - np.min(coords, axis=0)))
        if not np.isfinite(span):
            coords /= np.max(np.abs(coords))
            span = float(np.max(np.max(coords, axis=0) - np.min(coords, axis=0)))
        if span:
            unit = ((coords - coords.min(axis=0)) / span) * math.sqrt(len(rr))
        else:
            unit = np.zeros_like(coords)
        cells = np.floor(unit).astype(np.intp)
        occupied = {}
        for j, (cx, cy) in enumerate(cells):
            occupied.setdefault((cx, cy), []).append(j)
        capped = {}
        for key, jj in occupied.items():
            n = min(8, len(jj))
            capped[key] = [jj[j * len(jj) // n] for j in range(n)]
        for i, (cx, cy) in enumerate(cells):
            candidates = [j for dx in (-1, 0, 1) for dy in (-1, 0, 1)
                          for j in capped.get((cx+dx, cy+dy), ()) if j != i]
            if not candidates:
                continue
            j = np.asarray(candidates, dtype=np.intp)
            dist = np.hypot(*(unit[j] - unit[i]).T)
            order = np.lexsort((rr[j], dist))[:12]
            jj = rr[j[order]]
            dist = dist[order]
            row = rr[i]
            v = raw[jj].astype(np.float64) - raw[row]
            mask = np.isfinite(v)
            common = mask.sum(axis=1)
            sq = np.square(np.where(mask, v, 0.)).sum(axis=1)
            ok = (common >= 2) & (sq <= (0.45**2) * common)
            if not ok.any():
                continue
            jj, dist = jj[ok], dist[ok]
            cost = dist.copy()
            img_ok = np.isfinite(image[jj, 0]) & np.isfinite(image[row, 0])
            cost[img_ok] += 0.75 * np.abs(image[jj[img_ok]].astype(np.float64) - image[row]).mean(axis=1)
            take = np.lexsort((jj, cost))[:6]
            ww = 1. / (1. + cost[take])
            ids[row, :len(take)], weights[row, :len(take)] = jj[take], ww
            if np.any(cost != dist):
                image_stat[1] += 1
                off = np.lexsort((jj, dist))[:6]
                image_stat[2] += int(not (np.array_equal(take, off) and
                                           np.array_equal(ww, 1. / (1. + dist[off]))))
    return ids, weights


def fuse(raw, fit_rows, edges, weights):
    x = raw[fit_rows].astype(np.float64)
    selected = changed = 0
    delta_total = 0.
    eligible = int(np.count_nonzero(np.isfinite(x)))
    for i, row in enumerate(fit_rows):
        nbr = edges[row] >= 0
        if not nbr.any():
            continue
        val = raw[edges[row, nbr]].astype(np.float64)
        delta = val - x[i]
        ok = np.isfinite(delta)
        ww = np.where(ok, weights[row, nbr, None], 0.)
        mass = ww.sum(axis=0)
        apply = mass > 0
        adj = 0.4 * (ww * np.where(ok, delta, 0.)).sum(axis=0)[apply] / mass[apply]
        before = x[i, apply]
        x[i, apply] += adj
        actual = x[i, apply] - before
        selected += int(np.count_nonzero(apply))
        changed += int(np.count_nonzero(actual))
        delta_total += float(np.abs(actual).sum())
    diagnostic('intervention', 0, eligible=eligible, selected=selected, changed=changed,
               mean_absolute_change=delta_total / max(1, eligible))
    return x


def component_mean(x, fallback):
    valid = np.isfinite(x)
    n = valid.sum(axis=0)
    total = np.where(valid, x, 0.).sum(axis=0, dtype=np.float64)
    return np.divide(total, n, out=fallback.copy(), where=n > 0), n > 0


def distances(x, centers):
    ok = np.isfinite(x)
    n = ok.sum(axis=1)
    out = np.full((len(x), len(centers)), np.inf, dtype=np.float64)
    for k, c in enumerate(centers):
        err = np.where(ok, x - c, 0.)
        np.divide((err * err).sum(axis=1, dtype=np.float64), n, out=out[:, k], where=n > 0)
    return out


def k_search(x):
    n, p = x.shape
    attempted = min(8, n // 4) if p else 0
    feasible = 0
    best_score = np.inf
    best = np.full(n, -1, dtype=np.intp)
    if attempted:
        base, _ = component_mean(x, np.zeros(p))
        seeded = np.where(np.isfinite(x), x, base)
        for k in range(1, attempted + 1):
            seeds = [0]
            nearest = distances(x, seeded[:1])[:, 0]
            while len(seeds) < k:
                nearest[seeds] = -np.inf
                new = int(np.argmax(nearest))
                seeds.append(new)
                nearest = np.minimum(nearest, distances(x, seeded[new:new+1])[:, 0])
            centers = seeded[seeds].copy()
            last = None
            for _ in range(8):
                lab = np.argmin(distances(x, centers), axis=1)
                if last is not None and np.array_equal(lab, last):
                    break
                for g in range(k):
                    centers[g], _ = component_mean(x[lab == g], base)
                last = lab
            d = distances(x, centers)
            lab = np.argmin(d, axis=1)
            if np.any(np.bincount(lab, minlength=k) < 4):
                continue
            feasible += 1
            score = float(d[np.arange(n), lab].mean(dtype=np.float64)) + 0.012 * k
            if score < best_score:
                best_score, best = score, lab
    diagnostic('branch_coverage', 11, eligible=attempted, selected=feasible)
    return best


def raw_assignment(raw, rows, templates, kept):
    lab = np.full(len(rows), -1, dtype=np.intp)
    if not len(kept) or not len(rows):
        return lab
    x = raw[rows]
    d = distances(x, templates)
    ix = np.arange(len(rows))
    best = kept[np.argmin(d[:, kept], axis=1)]
    own = d[ix, best].copy()
    null = distances(x, np.zeros((1, x.shape[1])))[:, 0]
    accept = null - own >= 0.015
    if len(templates) > 1:
        d[ix, best] = np.inf
        accept &= d.min(axis=1) - own >= 0.01
    lab[accept] = best[accept]
    return lab


def a_events(z, witness, rows, labels, k):
    w = z.shape[1]
    means = np.zeros((k, w), dtype=np.float64)
    support = np.zeros((k, w), dtype=np.int64)
    for g in range(k):
        members = rows[labels == g]
        for sl in blocks(len(members), w):
            m = members[sl]
            ok = witness[m]
            means[g] += np.where(ok, z[m], 0.).sum(axis=0, dtype=np.float64)
            support[g] += ok.sum(axis=0)
    np.divide(means, support, out=means, where=support > 0)
    events = []
    if w:
        for g in range(k):
            for h in range(g + 1, k + 1):
                delta = means[g] if h == k else means[g] - means[h]
                ok = support[g] >= 4
                if h < k:
                    ok &= support[h] >= 4
                at = int(np.argmax(np.where(ok, np.abs(delta), -np.inf)))
                if ok[at] and abs(delta[at]) >= 0.18:
                    events.append((g, h, at, float(delta[at])))
    return events


def b_checks(data, cal, layout, proposed, discovery, k, events):
    passed = np.zeros((k, k + 1), dtype=bool)
    if not events:
        return passed
    wanted = np.unique([e[2] for e in events])
    windows, lengths = layout.windows[wanted], layout.lengths[wanted]
    genes = data.channels[1]
    real = cal.support > 0
    has_refs = bool(cal.used.any())
    rows = np.flatnonzero(cal.used | ((~discovery) & (proposed >= 0)))
    shape = (k + 1, len(wanted))
    n = np.zeros(shape, dtype=np.int64)
    total = np.zeros(shape, dtype=np.float64)
    square = np.zeros(shape, dtype=np.float64)
    contributing_support = np.zeros((k, len(wanted), 4), dtype=bool)
    for sl in blocks(len(rows), data.bins):
        rr = rows[sl]
        lr, assayed_real = bin_block(data, rr, genes, cal.relative_rates, real if has_refs else None)
        z, m = window_block(lr, windows, lengths)
        ok = (m >= 2) & np.isfinite(z)
        assigned = np.where(cal.used[rr], k, proposed[rr])
        for g in np.unique(assigned):
            here = assigned == g
            valid = ok[here]
            v = np.where(valid, z[here], 0.)
            n[g] += valid.sum(axis=0)
            total[g] += v.sum(axis=0, dtype=np.float64)
            square[g] += np.square(v).sum(axis=0, dtype=np.float64)
            if g < k and assayed_real is not None:
                ar = assayed_real[here]
                for j in range(4):
                    wj = np.flatnonzero(lengths > j)
                    contributing_support[g, wj, j] |= np.any(valid[:, wj] & ar[:, windows[wj, j]], axis=0)
    mean = total / np.maximum(n, 1)
    var = np.maximum(0.01, (square - total * mean) / np.maximum(n - 1, 1))
    for g, h, window, a in events:
        w = int(np.searchsorted(wanted, window))
        if n[g, w] < 4:
            continue
        b = mean[g, w]
        term = var[g, w] / n[g, w]
        if n[h, w] >= 4:
            b -= mean[h, w]
            term += var[h, w] / n[h, w]
        elif h != k or (has_refs and contributing_support[g, w].sum() < 2):
            continue
        passed[g, h] = (b * a > 0) and (abs(b) >= max(0.12, 2 * math.sqrt(term)))
        if h < k:
            passed[h, g] = passed[g, h]
    return passed


class SegmentModel(NamedTuple):
    profile: np.ndarray
    intervals: tuple
    boundaries: int


_SEG_MIN_GROUP = 6
_SEG_FIT_CAP = 512
_SEG_MAX_UPDATES = 4
_SEG_K = (2, 3, 4)
_SEG_STARTS = (('rna', 0), ('rna', 1), ('space', 0), ('space', 1), ('shuffle', 0))


def segment_cells(data, cal, rows, channel):
    # Same masked bin accumulation pattern as bin_block, but both sums are
    # restricted to reference-supported canonical genes before normalization.
    o = np.zeros((len(rows), data.bins), dtype=np.float64)
    q = np.zeros_like(o)
    genes = data.channels[channel]
    genes = genes[cal.support[genes] > 0]
    for gg in gene_tiles(genes):
        counts, mask = observed(data, rows, gg)
        b = data.gene_bin[gg]
        start = np.r_[0, np.flatnonzero(b[1:] != b[:-1]) + 1]
        o[:, b[start]] += np.add.reduceat(counts, start, axis=1, dtype=np.float64)
        q[:, b[start]] += np.add.reduceat(np.where(mask, cal.rates[gg], 0.), start, axis=1)
    d = o.sum(axis=1, keepdims=True)
    t = q.sum(axis=1, keepdims=True)
    ok = (q > 0) & np.isfinite(q) & (d > 0) & np.isfinite(d) & (t > 0) & np.isfinite(t)
    e = np.divide(d, t, out=np.zeros_like(d), where=(t > 0) & np.isfinite(t)) * q
    ok &= (e > 0) & np.isfinite(e)
    e[~ok] = 0.
    y = np.log2((o + 0.5) / (e + 0.5))
    y[~ok] = 0.
    return y.astype(np.float32), (e / (e + 8.)).astype(np.float32)


def segment_row_tiles(rows, bins):
    size = max(1, min(64, 131072 // max(1, bins)))
    for j in range(0, len(rows), size):
        yield rows[j:j + size]


def segment_cache(data, cal, rows, channel):
    y = np.empty((len(rows), data.bins), dtype=np.float32)
    w = np.empty_like(y)
    at = 0
    for rr in segment_row_tiles(rows, data.bins):
        stop = at + len(rr)
        y[at:stop], w[at:stop] = segment_cells(data, cal, rr, channel)
        at = stop
    return y, w


def segment_row_support(w):
    return ((w > 0).sum(axis=1) >= 2) & (w.sum(axis=1, dtype=np.float64) >= 0.5)


def segment_stats(y, w):
    return np.sum(w * y, axis=0, dtype=np.float64), w.sum(axis=0, dtype=np.float64)


def segment_noise(y, w):
    wy, weight = segment_stats(y, w)
    # Pooled training A variation, in squared log2 units, not an estimated
    # biological noise model or a calibrated variance for each cell.
    cost = np.sum(w * y * y, dtype=np.float64) - np.sum(wy * wy / np.maximum(weight, 1e-12))
    return max(0.04, float(cost / max(1., weight.sum())))


def segment_profile(y, w, ends, noise):
    wy, weight = segment_stats(y, w)
    profile = np.full(len(weight), np.nan, dtype=np.float64)
    intervals = []
    boundaries = 0
    penalty = noise * math.log1p(np.count_nonzero(weight))
    for lo, hi in zip(ends[:-1], ends[1:]):
        # Missing training bins neither carry a filled residual nor link runs.
        changes = np.flatnonzero(np.diff(np.r_[False, weight[lo:hi] > 0, False])) + lo
        for a, b in zip(changes[::2], changes[1::2]):
            n = int(b - a)
            grid = np.arange(n + 1) if n <= 128 else (np.arange(129) * n) // 128
            pw = np.r_[0., np.cumsum(weight[a:b])][grid]
            py = np.r_[0., np.cumsum(wy[a:b])][grid]
            # SSE minus the common sum(w*y*y): each segment contributes
            # -sum(w*y)^2/sum(w). DP charges internal boundaries only.
            best = np.zeros(len(grid), dtype=np.float64)
            best[0] = -penalty
            prev = np.zeros(len(grid), dtype=np.intp)
            for j in range(1, len(grid)):
                dw = pw[j] - pw[:j]
                dy = py[j] - py[:j]
                costs = best[:j] + penalty - dy * dy / np.maximum(dw, 1e-12)
                i = int(np.argmin(costs))
                best[j], prev[j] = costs[i], i
            j = len(grid) - 1
            local = []
            while j > 0:
                i = prev[j]
                u, v = int(a + grid[i]), int(a + grid[j])
                profile[u:v] = (py[j] - py[i]) / max(1e-12, pw[j] - pw[i])
                local.append((u, v))
                j = i
            intervals.extend(reversed(local))
            boundaries += len(local) - 1
    return SegmentModel(profile, tuple(intervals), boundaries)


def segment_assign(y, w, models):
    labels = np.full(len(y), -1, dtype=np.intp)
    if not models or not len(y):
        return labels
    profiles = np.stack([m.profile for m in models])
    shared = np.isfinite(profiles).all(axis=0)
    if np.count_nonzero(shared) < 2:
        return labels
    yy, ww = y[:, shared], w[:, shared]
    good = segment_row_support(ww)
    denom = np.maximum(ww.sum(axis=1, dtype=np.float64), 1e-12)
    null = np.sum(ww * yy * yy, axis=1, dtype=np.float64) / denom
    loss = np.column_stack([np.sum(ww * (yy - p[shared])**2, axis=1) / denom for p in profiles])
    win = np.argmin(loss, axis=1)
    best = loss[np.arange(len(y)), win]
    good &= (null - best) > np.maximum(0.004, 0.04 * null)
    if len(models) > 1:
        second = np.partition(loss, 1, axis=1)[:, 1]
        good &= (second - best) > np.maximum(0.0015, 0.04 * best)
    labels[good] = win[good]
    return labels


def segment_seed_features(y, w, pooled, ends):
    # RNA seeds use training-only weighted interval residuals against K=1.
    top = []
    base = np.nan_to_num(pooled.profile)
    for lo, hi in zip(ends[:-1], ends[1:]):
        for st in range(lo, hi, 4):
            sl = slice(st, min(hi, st + 4))
            mass = w[:, sl].sum(axis=1, dtype=np.float64)
            good = (mass >= 0.3) & ((w[:, sl] > 0).sum(axis=1) >= 2)
            if np.count_nonzero(good) < 2 * _SEG_MIN_GROUP:
                continue
            z = np.sum(w[:, sl] * (y[:, sl] - base[sl]), axis=1) / np.maximum(mass, 1e-12)
            mu = np.average(z[good], weights=mass[good])
            score = float(np.sum(mass[good] * (z[good] - mu)**2) / len(y))
            if score > 1e-12:
                top.append((score, st, np.where(good, z, np.nan)))
                top.sort(key=lambda x: (-x[0], x[1]))
                del top[2:]
    return tuple(item[2] for item in top)


def segment_spatial_seed(rows, section, xy, spatial, axis, shuffled):
    z = np.full(len(rows), np.nan, dtype=np.float64)
    x = xy[rows]
    valid = spatial[rows] & np.isfinite(x).all(axis=1)
    ss = section[rows]
    rng = np.random.default_rng(407)
    for s in np.unique(ss[valid]):
        ii = np.flatnonzero(valid & (ss == s))
        if len(ii) < 2 or np.all(x[ii, axis] == x[ii[0], axis]):
            continue
        jj = ii[np.argsort(x[ii, axis], kind='stable')]
        ranks = (np.arange(len(jj)) + 0.5) / len(jj)
        z[jj] = rng.permutation(ranks) if shuffled else ranks
    return z


def segment_seed_labels(seed, k):
    if seed is None:
        return None
    ii = np.flatnonzero(np.isfinite(seed))
    if len(ii) < k * _SEG_MIN_GROUP or np.ptp(seed[ii]) <= 1e-10:
        return None
    jj = ii[np.argsort(seed[ii], kind='stable')]
    labels = np.full(len(seed), -1, dtype=np.intp)
    labels[jj] = np.arange(len(jj)) * k // len(jj)
    return labels


def segment_split(y, w, ends, noise, seed, k):
    labels = segment_seed_labels(seed, k)
    if labels is None:
        return None
    for step in range(_SEG_MAX_UPDATES + 1):
        assigned = labels >= 0
        if np.any(np.bincount(labels[assigned], minlength=k) < _SEG_MIN_GROUP):
            return None
        profiles = []
        for g in range(k):
            use = labels == g
            profiles.append(segment_profile(y[use], w[use], ends, noise))
        profiles = tuple(profiles)
        if step == _SEG_MAX_UPDATES:
            return profiles, labels
        updated = segment_assign(y, w, profiles)
        if np.array_equal(updated, labels):
            return profiles, labels
        labels = updated
    return None


def segment_b_profile(y, w, model):
    wy, weight = segment_stats(y, w)
    out = np.full(len(weight), np.nan, dtype=np.float64)
    pw, py = np.r_[0., np.cumsum(weight)], np.r_[0., np.cumsum(wy)]
    for lo, hi in model.intervals:
        mass = pw[hi] - pw[lo]
        if mass >= 1.:
            out[lo:hi] = (py[hi] - py[lo]) / mass
    return out


def segment_b_loss(y, w, baseline, labels=None, alternatives=()):
    pred = np.broadcast_to(baseline, y.shape).copy()
    if labels is not None:
        for g, profile in enumerate(alternatives):
            here = labels == g
            pred[here] = np.where(np.isfinite(profile), profile, baseline)
    # Compare the actual scored predictions, including the pooled backstop.
    # One row at a time avoids another validation-row x bin allocation.
    different = labels is not None and any(
        np.any((row_weight > 0) & (np.abs(row_pred - baseline) > 1e-12))
        for row_pred, row_weight in zip(pred, w)
    )
    return float(np.sum(w * (y - pred)**2)), different


def segment_recipe_seeds(y, w, pooled, ends, rows, section, xy, spatial):
    rna = segment_seed_features(y, w, pooled, ends)
    return tuple((rna[axis] if axis < len(rna) else None) if family == 'rna' else
                 segment_spatial_seed(rows, section, xy, spatial, axis, family == 'shuffle')
                 for family, axis in _SEG_STARTS)


def choose_segment_recipe(data, cal, screen, discovery, supplied, section, xy, spatial, ends):
    recipes = tuple((k, s) for k in _SEG_K for s in range(len(_SEG_STARTS)))
    # Return (None, coverage, attempts) only when the comparison cannot run;
    # recipe (0,-1) is a valid scorable null and never invokes the legacy fit.
    attempts = np.zeros(len(recipes), dtype=np.intp)
    empty = (None, (0, 0), (recipes, attempts, attempts.copy(), None, None,
                            np.zeros(len(recipes), dtype=bool)))
    if not supplied.any() or not cal.used.any() or np.any(cal.used & ~supplied):
        return empty
    if any(np.count_nonzero(cal.support[data.channels[c]] > 0) < 2 for c in (0, 1)):
        return empty
    rng = np.random.default_rng(317)
    rr = np.flatnonzero(screen & discovery & ~supplied & ~cal.used)
    # Sample before fitting, with a refill for uninformative screened rows.
    candidates = rng.permutation(rr)
    good_rows = []
    for block in segment_row_tiles(candidates, data.bins):
        _, wq = segment_cells(data, cal, block, 0)
        good_rows.extend(block[segment_row_support(wq)])
        if len(good_rows) >= _SEG_FIT_CAP:
            break
    rows = np.asarray(good_rows[:_SEG_FIT_CAP], dtype=np.intp)
    if len(rows) < 4 * _SEG_MIN_GROUP:
        return empty
    # The deterministic permutation makes the parity folds complementary;
    # retain host row order within each fold for fitting and tie resolution.
    parity = np.arange(len(rows)) % 2
    order = np.argsort(rows)
    rows, parity = rows[order], parity[order]
    a, aw = segment_cache(data, cal, rows, 0)
    b, bw = segment_cache(data, cal, rows, 1)
    weight = bw.sum(dtype=np.float64)
    coverage = (int(np.count_nonzero(bw)), int(bw.size))
    if any(bw[parity == j].sum(dtype=np.float64) < 1. for j in (0, 1)):
        return None, coverage, empty[2]
    successes = np.zeros_like(attempts)
    prediction_changed = np.zeros(len(recipes), dtype=bool)
    raw_loss = np.zeros(len(recipes), dtype=np.float64)
    complexity = np.zeros_like(raw_loss)
    null_loss, pooled_loss, pooled_charge = 0., 0., 0.
    for j in (0, 1):
        train = parity == j
        ay, tw = a[train], aw[train]
        by, uw = b[train], bw[train]
        va, vw = a[~train], aw[~train]
        vb, vv = b[~train], bw[~train]
        noise = segment_noise(ay, tw)
        pooled = segment_profile(ay, tw, ends, noise)
        if np.count_nonzero(np.isfinite(pooled.profile)) < 2:
            return None, coverage, empty[2]
        backstop = np.nan_to_num(segment_b_profile(by, uw, pooled))
        null_loss += float(np.sum(vv * vb**2, dtype=np.float64))
        fold_pooled_loss, _ = segment_b_loss(vb, vv, backstop)
        pooled_loss += fold_pooled_loss
        base_charge = noise * math.log1p(len(ay))
        pooled_cost = base_charge * (2 + pooled.boundaries)
        pooled_charge += pooled_cost
        seeds = segment_recipe_seeds(ay, tw, pooled, ends, rows[train], section, xy, spatial)
        for i, (k, s) in enumerate(recipes):
            if len(ay) < k * _SEG_MIN_GROUP:
                continue
            attempts[i] += 1
            fit = segment_split(ay, tw, ends, noise, seeds[s], k)
            if fit is None:
                continue
            models, member = fit
            labels = segment_assign(va, vw, models)
            bp = tuple(segment_b_profile(by[member == g], uw[member == g], models[g]) for g in range(k))
            fold_loss, different = segment_b_loss(vb, vv, backstop, labels, bp)
            raw_loss[i] += fold_loss
            prediction_changed[i] |= different
            extra = max(0, sum(m.boundaries for m in models) - pooled.boundaries)
            complexity[i] += pooled_cost + base_charge * (3 * (k - 1) + extra)
            successes[i] += 1
    # Compare on the full common B denominator. Tie order is null, pooled,
    # then increasing K and the order in _SEG_STARTS; shuffled is control only.
    best = (null_loss / weight, 0, -1)
    best = min(best, ((pooled_loss + pooled_charge) / weight, 1, -1))
    for i, (k, s) in enumerate(recipes):
        if successes[i] == 2 and _SEG_STARTS[s][0] != 'shuffle':
            best = min(best, ((raw_loss[i] + complexity[i]) / weight, k, s))
    k, start = best[1:]
    models = ()
    if k:
        noise = segment_noise(a, aw)
        pooled = segment_profile(a, aw, ends, noise)
        if k == 1:
            models = (pooled,)
        else:
            seeds = segment_recipe_seeds(a, aw, pooled, ends, rows, section, xy, spatial)
            fit = segment_split(a, aw, ends, noise, seeds[start], k)
            if fit is not None:
                models = fit[0]
    return (k, models), coverage, (recipes, attempts, successes, raw_loss / weight,
                                   pooled_loss / weight, prediction_changed)


def segmented_partition(data, cal, layout, discovery, section, xy, spatial, supplied, chrom, z, witness, screen, trace):
    ends = np.r_[0, np.flatnonzero(chrom[1:] != chrom[:-1]) + 1, data.bins]
    choice, coverage, trial = choose_segment_recipe(data, cal, screen, discovery, supplied, section, xy, spatial, ends)
    recipes, attempts, successes, loss, pooled, prediction_changed = trial
    eligible = screen & ~supplied & ~cal.used
    diagnostic('branch_coverage', 5, eligible=int(supplied.any()), selected=int(choice is not None))
    diagnostic('branch_coverage', 6, eligible=coverage[1], selected=coverage[0])
    for mechanism, family in enumerate(('rna', 'space', 'shuffle'), start=7):
        take = np.asarray([_SEG_STARTS[s][0] == family for _, s in recipes], dtype=bool)
        paired = take & (successes == 2)
        stats = {}
        changed = 0
        if pooled is not None:
            stats['threshold'] = pooled
            if paired.any():
                vals = loss[paired]
                stats.update(statistic_min=float(vals.min()), statistic_median=float(np.median(vals)),
                             statistic_max=float(vals.max()))
                changed = int(np.count_nonzero(paired & prediction_changed))
        diagnostic('branch_coverage', mechanism, eligible=int(attempts[take].sum()), selected=int(successes[take].sum()))
        diagnostic('intervention', mechanism, eligible=int(np.count_nonzero(take & (attempts == 2))),
                   selected=int(paired.sum()), changed=changed, **stats)
    if choice is None:
        diagnostic('intervention', 5, eligible=int(eligible.sum()), selected=0, changed=0)
        diagnostic('intervention', 10, eligible=0, selected=0, changed=0)
        return None
    chosen, models = choice
    proposed = np.full(len(screen), -1, dtype=np.intp)
    rr = np.flatnonzero(eligible)
    if models:
        for block in segment_row_tiles(rr, data.bins):
            y, w = segment_cells(data, cal, block, 0)
            proposed[block] = segment_assign(y, w, models)
        disc = proposed[discovery & (proposed >= 0)]
        present = np.flatnonzero(np.bincount(disc, minlength=len(models)) >= _SEG_MIN_GROUP)
        remap = np.full(len(models), -1, dtype=np.intp)
        remap[present] = np.arange(len(present))
        active = proposed >= 0
        proposed[active] = remap[proposed[active]]
        models = tuple(models[g] for g in present)
    k = len(models)
    adopted = int(np.count_nonzero(proposed >= 0))
    diagnostic('intervention', 5, eligible=len(rr), selected=adopted, changed=adopted)
    diagnostic('intervention', 10, eligible=1, selected=int(chosen > 1), changed=int(k > 1))
    fit_rows = np.flatnonzero(discovery & (proposed >= 0))
    lab = proposed[fit_rows]
    events = a_events(z, witness, fit_rows, lab, k)
    checks = b_checks(data, cal, layout, proposed, discovery, k, events)
    sizes = np.bincount(lab, minlength=k)
    kept = []
    for g in sorted(range(k), key=lambda g: (-sizes[g], g)):
        if checks[g, k] and all(checks[g, h] for h in kept):
            kept.append(g)
    diagnostic('intervention', 3, eligible=k, selected=sum(h == k for _, h, _, _ in events), changed=k-len(kept))
    keep = np.asarray(sorted(kept), dtype=np.intp)
    confirmed = np.where(np.isin(proposed, keep), proposed, -1)
    if trace:
        for stage, values in (('screen', screen.astype(np.int8)), ('proposed', proposed), ('confirmed', confirmed)):
            print('[bioalgo-partition] ' + json.dumps(dict(stage=stage, labels=values.tolist()), separators=(',', ':')))
    final = np.full(len(screen), -1, dtype=np.intp)
    if len(keep):
        surviving = tuple(models[g] for g in keep)
        for block in segment_row_tiles(rr, data.bins):
            y, w = segment_cells(data, cal, block, 0)
            labels = segment_assign(y, w, surviving)
            assigned = labels >= 0
            final[block[assigned]] = keep[labels[assigned]]
    diagnostic('intervention', 4, eligible=len(rr), selected=int(np.count_nonzero(final >= 0)),
               changed=int(np.count_nonzero(final != confirmed)))
    active = final >= 0
    final[active] = np.searchsorted(np.unique(final[active]), final[active])
    return final


def partition(data, cal, layout, discovery, section, xy, spatial, image, image_stat, trace, supplied, chrom):
    z, witness, screen = proposal_observations(data, cal, layout)
    raw, fit_rows, minimum = select_features(z, screen, discovery)
    new_labels = segmented_partition(data, cal, layout, discovery, section, xy, spatial, supplied, chrom,
                                     z, witness, screen, trace)
    if new_labels is not None:
        return new_labels, raw
    edges, weights = graph(raw, xy, spatial, section, fit_rows, image, image_stat)
    x = fuse(raw, fit_rows, edges, weights)
    del edges, weights
    lab = k_search(x)
    del x
    k = int(lab.max()) + 1 if len(lab) else 0
    templates = np.empty((k, raw.shape[1]), dtype=np.float64)
    template_support = np.zeros_like(templates, dtype=bool)
    if k:
        base, _ = component_mean(raw[fit_rows], np.zeros(raw.shape[1]))
        for g in range(k):
            templates[g], template_support[g] = component_mean(raw[fit_rows[lab == g]], base)
    # Witnesses are read from observed A cells, never from a filled template component.
    enough = screen & (np.count_nonzero(np.isfinite(raw), axis=1) >= minimum)
    v_rows = np.flatnonzero(enough & ~discovery)
    proposed = np.full(len(screen), -1, dtype=np.intp)
    proposed[fit_rows] = lab
    proposed[v_rows] = raw_assignment(raw, v_rows, templates, np.arange(k))
    events = a_events(z, witness, fit_rows, lab, k)
    del z, witness
    checks = b_checks(data, cal, layout, proposed, discovery, k, events)
    kept = []
    if k:
        size = np.bincount(lab, minlength=k)
        for g in sorted(range(k), key=lambda g: (-size[g], g)):
            if checks[g, k] and all(checks[g, h] for h in kept):
                kept.append(g)
    diagnostic('intervention', 3, eligible=k, selected=sum(h == k for _, h, _, _ in events), changed=k-len(kept))
    keep = np.asarray(sorted(kept), dtype=np.intp)
    confirmed = np.where(np.isin(proposed, keep), proposed, -1)
    if trace:
        for stage, values in (('screen', screen.astype(np.int8)), ('proposed', proposed), ('confirmed', confirmed)):
            print('[bioalgo-partition] ' + json.dumps(dict(stage=stage, labels=values.tolist()), separators=(',', ':')))
    rr = np.flatnonzero(enough)
    final = np.full(len(screen), -1, dtype=np.intp)
    final[rr] = raw_assignment(raw, rr, templates, keep)
    diagnostic('intervention', 4, eligible=len(rr), selected=int(np.count_nonzero(final >= 0)),
               changed=int(np.count_nonzero(final != confirmed)))
    active = final >= 0
    present = np.unique(final[active])
    final[active] = np.searchsorted(present, final[active])
    return final, raw


def genomic_smooth(lr, layout):
    out = np.empty_like(lr)
    edges = []
    for d in (-2, -1, 1, 2):
        offset = abs(d)
        if not layout.chromosomes:
            continue
        before = np.concatenate([c[:-offset] for c in layout.chromosomes])
        after = np.concatenate([c[offset:] for c in layout.chromosomes])
        edges.append((before, after) if d > 0 else (after, before))
    for sl in blocks(len(lr), lr.shape[1]):
        x = lr[sl].astype(np.float64)
        numerator = x.copy()
        den = np.ones_like(x)
        for dest, src in edges:
            v = x[:, src]
            w = np.maximum(0., 1. - np.abs(x[:, dest] - v) / 1.25)
            w[~np.isfinite(w)] = 0.
            numerator[:, dest] += w * np.where(w > 0, v, 0.)
            den[:, dest] += w
        out[sl] = numerator / den
    return out


def spatial_projection(t, edges, weights):
    out = t.copy()
    eligible = 0
    selected = changed = 0
    delta_total = 0.
    for i in range(len(t)):
        own = t[i]
        eligible += int(np.count_nonzero(np.isfinite(own)))
        nbr = edges[i] >= 0
        if not nbr.any():
            continue
        delta = t[edges[i, nbr]].astype(np.float64) - own
        ok = np.isfinite(delta) & (np.abs(delta) <= 0.65)
        ww = np.where(ok, weights[i, nbr, None], 0.)
        mass = ww.sum(axis=0)
        apply = mass > 0
        adj = 0.35 * (ww * np.where(ok, delta, 0.)).sum(axis=0)[apply] / mass[apply]
        before = own[apply].astype(np.float64)
        out[i, apply] = np.clip(before + adj, -2., 2.)
        actual = out[i, apply].astype(np.float64) - before
        selected += int(np.count_nonzero(apply))
        changed += int(np.count_nonzero(actual))
        delta_total += float(np.abs(actual).sum())
    diagnostic('intervention', 1, eligible=eligible, selected=selected, changed=changed,
               mean_absolute_change=delta_total / max(1, eligible))
    return out


def full_cna(data, cal, layout, discovery, section, xy, spatial, image, image_stat, raw, f_positive):
    pool = np.flatnonzero(f_positive & np.any(np.isfinite(raw), axis=1))
    strata = 4 * section + 2 * discovery.astype(np.intp) + cal.used.astype(np.intp)
    edges, weights = graph(raw, xy, spatial, strata, pool, image, image_stat)
    lr = np.empty((len(raw), data.bins), dtype=np.float32)
    for sl in blocks(len(raw), data.bins):
        rows = np.arange(sl.start, sl.stop)
        lr[sl], _ = bin_block(data, rows, data.genes, cal.relative_rates)
    callable_mask = np.isfinite(lr)
    t = genomic_smooth(lr, layout)
    del lr
    out = spatial_projection(t, edges, weights)
    return out, callable_mask


def route(a, s, runs, h):
    copy = np.arange(9, dtype=np.float64)
    delta = np.repeat([-0.30, -0.15, 0., 0.15, 0.30], 4)
    f = np.tile([0., 0.15, 0.30, 0.50], 5)[:, None]
    mu = delta[:, None] + np.log2(f + (1. - f) * np.maximum(copy, 0.25) / h)
    trans = -np.abs(copy[:, None] - copy[None, :])
    np.fill_diagonal(trans, math.log(8.))
    trans -= np.logaddexp.reduce(trans, axis=1)[:, None]
    start = -np.abs(copy - h)
    start -= np.logaddexp.reduce(start)
    log_like = np.zeros(len(delta), dtype=np.float64)
    best = np.zeros_like(log_like)
    rss = np.zeros_like(log_like)
    grid = np.arange(len(delta))
    for chrom in runs:
        idx = np.flatnonzero(np.isfinite(a[chrom]))
        if not len(idx):
            continue
        for run in np.split(idx, np.flatnonzero(np.diff(idx) != 1) + 1):
            first = chrom[run[0]]
            residual = np.square((a[first] - mu) / s[first])
            forward = residual * -0.5 + start
            viterbi = forward.copy()
            errpath = residual
            for at in chrom[run[1:]]:
                residual = np.square((a[at] - mu) / s[at])
                emission = -0.5 * residual
                forward = np.logaddexp.reduce(forward[:, :, None] + trans, axis=1) + emission
                scores = viterbi[:, :, None] + trans
                pred = scores.argmax(axis=1)
                viterbi = scores.max(axis=1) + emission
                errpath = np.take_along_axis(errpath, pred, axis=1) + residual
            end = viterbi.argmax(axis=1)
            best += viterbi[grid, end]
            rss += errpath[grid, end]
            log_like += np.logaddexp.reduce(forward, axis=1)
    evidence = float(np.logaddexp.reduce(log_like) - math.log(len(delta)))
    rms = math.sqrt(rss[int(best.argmax())] / np.count_nonzero(np.isfinite(a)))
    return evidence, rms


def history_scores(data, cal, layout, labels):
    ids = np.unique(labels[labels >= 0])
    out = np.full(len(ids), np.nan, dtype=np.float64)
    ready = 0
    c = data.channels[2]
    c = c[cal.support[c] > 0]
    if len(ids) and np.count_nonzero(cal.used) >= 6 and c.size:
        rows = np.flatnonzero(labels >= 0)
        lr = np.empty((len(rows), data.bins), dtype=np.float32)
        for sl in blocks(len(rows), data.bins):
            lr[sl], _ = bin_block(data, rows[sl], c, cal.rates, history=True)
        group_labels = labels[rows]
        for t, g in enumerate(ids):
            members = np.flatnonzero(group_labels == g)
            a = np.full(len(layout.windows), np.nan, dtype=np.float64)
            scale = np.full_like(a, np.nan)
            for w, b in enumerate(layout.windows):
                bb = b[:layout.lengths[w]]
                if len(bb) < 2:
                    continue
                v = lr[np.ix_(members, bb)]
                ok = np.isfinite(v)
                n = ok.sum(axis=1)
                valid = n >= 2
                if np.count_nonzero(valid) < 4:
                    continue
                vals = np.where(ok, v, 0.).sum(axis=1, dtype=np.float64)[valid] / n[valid]
                a[w] = np.median(vals)
                scale[w] = max(0.15, 1.4826 * np.median(np.abs(vals - a[w])))
            avail = np.isfinite(a)
            if np.count_nonzero(avail) < 6 or sum(bool(avail[r].any()) for r in layout.runs) < 2:
                continue
            ready += 1
            l2, r2 = route(a, scale, layout.runs, 2)
            l4, r4 = route(a, scale, layout.runs, 4)
            if min(r2, r4) > 1.5:
                continue
            if max(r2, r4) <= 0.75:
                out[t] = 0.5
            else:
                logit = float(np.clip((l4 - l2) / 4., -4., 4.))
                out[t] = 1. / (1. + math.exp(-logit))
    diagnostic('intervention', 6, eligible=len(ids), selected=ready, changed=int(np.isfinite(out).sum()))
    return ids, out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    with np.load(args.input, allow_pickle=False) as archive:
        counts, mask = archive['counts'], archive['count_mask']
        gbin = archive['gene_to_bin'].astype(np.intp, copy=False)
        bins = len(archive['bin_ids'])
        genes = np.lexsort((archive['gene_ids'], archive['ends'], archive['starts'], gbin))
        gi = np.arange(len(genes), dtype=np.intp)
        begins = np.r_[0, np.flatnonzero(np.diff(gbin[genes])) + 1] if len(genes) else gi
        within = gi - np.maximum.accumulate(np.where(np.isin(gi, begins), gi, 0))
        channels = tuple(genes[within % 3 == j] for j in range(3))
        data = Assay(counts, mask, gbin, genes, channels, bins)
        _, section = np.unique(archive['section_ids'], return_inverse=True)
        section = section.reshape(-1)
        supplied = archive['reference_mask']
        discovery = fold_membership(section, supplied)
        f_positive = positive_rows(data)
        chrom = archive['bin_chromosomes']
        layout = genomic_layout(chrom)
        cal = calibrate(data, supplied, discovery, f_positive, layout)
        xy = archive['coordinates']
        spatial = archive['spatial_valid_mask'] if 'spatial_valid_mask' in archive.files else np.ones(len(counts), dtype=bool)
        image = image_features(archive, len(counts))
    image_stat = [0, 0, 0]
    labels, raw = partition(data, cal, layout, discovery, section, xy, spatial, image, image_stat,
                            bool(supplied.any()) and len(counts) <= 1024, supplied, chrom)
    wgd_ids, wgd = history_scores(data, cal, layout, labels)
    cna, callable_mask = full_cna(data, cal, layout, discovery, section, xy, spatial, image, image_stat, raw, f_positive)
    diagnostic('intervention', 2, eligible=image_stat[0], selected=image_stat[1], changed=image_stat[2])
    with open(args.output, 'wb') as handle:
        np.savez_compressed(handle, relative_cna=cna, callable_mask=callable_mask, clone_labels=labels,
                            wgd_clone_ids=wgd_ids, wgd_score=wgd, normal_reference_mask=cal.used)


if __name__ == '__main__':
    main()
