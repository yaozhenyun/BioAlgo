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
    diagnostic('branch_coverage', 5, eligible=attempted, selected=feasible)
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


# Supplied-reference RNA mixture. These arrays index interval panels, not genes.
FRACTIONS = (0.25, 0.50, 0.75, 1.0)
MAX_FIT_ROWS = 2048
DISPERSION = 2.0


class Mixture(NamedTuple):
    a: np.ndarray
    b: np.ndarray
    merged: tuple
    mass: np.ndarray
    centers: np.ndarray


def capped_rows(rows):
    if len(rows) <= MAX_FIT_ROWS:
        return rows
    return rows[np.arange(MAX_FIT_ROWS) * len(rows) // MAX_FIT_ROWS]


def make_panel(data, cal, layout, z, train):
    # Choose blocks with two adjacent subintervals that both have reference
    # support in both channels. Selection uses training A windows only.
    good = []
    for genes in data.channels[:2]:
        g = genes[cal.support[genes] > 0]
        good.append(np.bincount(data.gene_bin[g], minlength=data.bins) > 0)
    chrom_order = np.empty(data.bins, dtype=np.intp)
    for chrom in layout.chromosomes:
        chrom_order[chrom] = np.arange(len(chrom))
    rank = []
    for wi, n in enumerate(layout.lengths):
        if n < 2:
            continue
        bb = layout.windows[wi, :n]
        left, right = bb[:n//2], bb[n//2:]
        if not all(g[left].any() and g[right].any() for g in good):
            continue
        v = z[train, wi]
        v = v[np.isfinite(v)]
        if len(v) >= 4:
            lo, hi = np.percentile(v, (25, 75))
            rank.append((-max(abs(float(lo)), abs(float(hi)), float(hi-lo)), wi))
    dest = np.full(data.bins, -1, dtype=np.intp)
    chosen = sorted(wi for _, wi in sorted(rank)[:16])
    for j, wi in enumerate(chosen):
        n = layout.lengths[wi]
        bb = layout.windows[wi, :n]
        # layout windows are disjoint and already ordered within chromosome.
        if np.all(np.diff(chrom_order[bb]) == 1):
            dest[bb[:n//2]] = 2*j
            dest[bb[n//2:]] = 2*j+1
    channels = []
    for genes in data.channels[:2]:
        ix = dest[data.gene_bin[genes]]
        keep = (ix >= 0) & (cal.support[genes] > 0)
        channels.append((genes[keep], ix[keep]))
    return tuple(channels), 2*len(chosen)


def interval_counts(data, cal, panel, rows, channel):
    channels, width = panel
    genes, dest = channels[channel]
    y = np.zeros((len(rows), width), dtype=np.float64)
    q = np.zeros_like(y)
    for sl in blocks(len(rows), width):
        rr = rows[sl]
        for start in range(0, len(genes), 128):
            gg = genes[start:start+128]
            dd = dest[start:start+128]
            v, m = observed(data, rr, gg)
            for j, d in enumerate(dd):
                y[sl, d] += v[:, j]
                q[sl, d] += m[:, j] * cal.relative_rates[gg[j]]
    return y, q


def mixture_ok(y, q):
    # Zero observed counts in an assayed cell count as observations.
    return (y.sum(axis=1) > 0) & (np.count_nonzero(q > 0, axis=1) >= 2)


def ll_contrast(y, q, theta, f):
    # Baseline subtraction cancels log(Q), including for zero-mask cells.
    u = 1 + np.asarray(f).reshape(-1, 1) * np.expm1(theta)[None, :]
    q0 = q.sum(axis=1)
    z = np.sum(q * u, axis=1)
    return np.sum(y * np.log(u), axis=1) - y.sum(axis=1) * np.log(
        np.divide(z, q0, out=np.ones_like(z), where=q0 > 0))


def mix_assign(y, q, theta):
    k = len(theta)
    n = len(y)
    gains, f = np.zeros((n, k)), np.zeros((n, k))
    for g, t in enumerate(theta):
        gains[:, g] = -np.inf
        for frac in FRACTIONS:
            v = ll_contrast(y, q, t, frac)
            better = v > gains[:, g]
            gains[better, g], f[better, g] = v[better], frac
    if k:
        logits = np.column_stack((np.zeros(n), gains / DISPERSION - math.log(k)))
        prob = np.exp(logits - logits.max(axis=1, keepdims=True))
        prob /= prob.sum(axis=1, keepdims=True)
    else:
        prob = np.ones((n, 1))
    valid = mixture_ok(y, q)
    prob[~valid] = 0
    prob[~valid, 0] = 1
    f[~valid] = 0
    calls = np.full(n, -1, dtype=np.intp)
    if k:
        best = np.argmax(prob[:, 1:], axis=1)
        rr = np.arange(n)
        take = valid & (prob[rr, best+1] >= 0.65) & (gains[rr, best] >= 2.)
        calls[take] = best[take]
    return prob, f, calls


def project_theta(t, active):
    ans = np.zeros_like(t)
    if active.any():
        v = t[active] - np.mean(t[active])
        ans[active] = v / max(1., float(np.max(np.abs(v))) / 1.4)
    return ans


def update_profile(y, q, w, f, initial, iterations):
    # Weighted conditional multinomial fit. Unlike smoothing unrelated masks,
    # the pair penalty operates only on two supported consecutive intervals.
    w = np.where(mixture_ok(y, q), w, 0.)
    depth = y.sum(axis=1)
    qt = q.sum(axis=1)
    wd = w * depth
    support = (w * f) @ (q > 0)
    active = support >= 0.5
    pair = active[0::2] & active[1::2]
    scale = max(1., wd.sum() / max(1, np.count_nonzero(active)))
    ridge = 0.12 * scale
    coupling = 0.18 * scale
    t = project_theta(initial, active)
    if not np.any(pair):
        return np.zeros_like(t)

    def objective(a):
        dif = (a[0::2] - a[1::2]) * pair
        return w @ ll_contrast(y, q, a, f) - 0.5 * (ridge*(a @ a) + coupling*(dif @ dif))

    for _ in range(iterations):
        m = np.exp(t)[None, :]
        u = 1 + f[:, None] * (m - 1)
        qu = q * u
        su = qu.sum(axis=1)
        exp_y = qu * np.divide(depth, su, out=np.zeros_like(depth), where=su > 0)[:, None]
        deriv = f[:, None] * m / u
        g = np.sum(w[:, None] * (y - exp_y) * deriv, axis=0) - ridge*t
        dif = coupling * (t[0::2] - t[1::2]) * pair
        g[0::2] -= dif
        g[1::2] += dif
        diagonal = np.sum(w[:, None] * (exp_y + y) * deriv**2, axis=0)
        step = g / (diagonal + ridge + 2*coupling + 1.)
        old = objective(t)
        for damp in (1., 0.5, 0.25):
            cand = project_theta(t + damp*step, active)
            if objective(cand) > old + 1e-8:
                t = cand
                break
        else:
            break
    return t


def pooled_anchor(y, q):
    yy = y.sum(axis=0)
    d, tot = y.sum(axis=1), q.sum(axis=1)
    ee = np.divide(d, tot, out=np.zeros_like(d), where=tot > 0) @ q
    return project_theta(np.log((yy+5.) / (ee+5.)), ee > 0)


def bounded_unit(x):
    x = x.astype(np.float64, copy=False)
    x = x / max(1., float(np.max(np.abs(x))))
    span = float(np.max(np.ptp(x, axis=0)))
    return (x - x.min(axis=0)) * (math.sqrt(len(x)) / span) if span > 1e-12 else np.zeros_like(x)


def anchor_banks(y, q, rows, xy, spatial, section):
    n = len(rows)
    # RNA neighbors are selected by masked relative residuals, not coordinates.
    d, tot = y.sum(axis=1), q.sum(axis=1)
    ex = q * (d / tot)[:, None]
    feat = np.clip(np.log((y+2.)/(ex+2.)), -2., 2.)
    mask = q > 0
    bank = [[], [], []]
    valid = spatial[rows] & np.all(np.isfinite(xy[rows]), axis=1)
    sec = section[rows]
    rg = np.random.default_rng(4471)
    # Cap anchor starts at 24 in either domain, but let neighborhoods overlap.
    for seed in np.arange(min(n, 24)) * n // min(n, 24):
        both = mask & mask[seed]
        size = both.sum(axis=1)
        dist = np.sum(both*(feat-feat[seed])**2, axis=1) / np.maximum(size, 1)
        dist[size < 2] = np.inf
        dist[seed] = -1.
        ix = np.argsort(dist, kind='stable')[:8]
        ix = ix[np.isfinite(dist[ix])]
        bank[1].append(pooled_anchor(y[ix], q[ix]))
    local = np.flatnonzero(valid)
    if len(local):
        seed_rows = local[np.arange(min(len(local), 24))*len(local)//min(len(local), 24)]
        for s in np.unique(sec[seed_rows]):
            rr = np.flatnonzero(valid & (sec == s))
            u = bounded_unit(xy[rows[rr]])
            shuffled = rg.permutation(rr)
            for seed in seed_rows[sec[seed_rows] == s]:
                j = np.searchsorted(rr, seed)
                dist = np.sum((u-u[j])**2, axis=1)
                dx = np.argsort(dist, kind='stable')[:8]
                dx = dx[dist[dx] <= 9.]
                if len(dx) >= 3:
                    bank[0].append(pooled_anchor(y[rr[dx]], q[rr[dx]]))
                    bank[2].append(pooled_anchor(y[shuffled[dx]], q[shuffled[dx]]))
    return tuple(np.asarray(v).reshape(len(v), y.shape[1]) for v in bank)


def diverse_start(bank, k, offset):
    if len(bank) < k:
        return None
    order = np.argsort(-np.sum(bank*bank, axis=1), kind='stable')
    ids = [int(order[min(offset, len(order)-1)])]
    while len(ids) < k:
        ds = np.min(np.sum((bank[:, None, :] - bank[ids][None, :, :])**2, axis=2), axis=1)
        ds[ids] = -1.
        j = int(np.argmax(ds))
        if ds[j] < 0.005:
            return None
        ids.append(j)
    return bank[ids].copy()


def spatial_control(rows, centers, xy, spatial, section):
    lab = np.full(len(rows), -1, dtype=np.intp)
    valid = spatial[rows] & np.all(np.isfinite(xy[rows]), axis=1)
    rr = rows[valid]
    if len(rr) and len(centers):
        xx = xy[rr].astype(float)
        cc = xy[centers].astype(float)
        unit = max(1., float(np.max(np.abs(cc))), float(np.max(np.abs(xx))))
        ds = np.sum((xx[:, None, :]/unit - cc[None, :, :]/unit)**2, axis=2)
        ds[section[rr, None] != section[centers][None, :]] = np.inf
        best = np.argmin(ds, axis=1)
        lab[valid] = np.where(np.isfinite(ds[np.arange(len(rr)), best]), best, -1)
    return lab


def model_assign(model, y, q, rows, xy, spatial, section, subset=None):
    if model is None:
        return mix_assign(y, q, np.empty((0, y.shape[1])))
    if len(model.centers):
        calls = spatial_control(rows, model.centers, xy, spatial, section)
        calls[~mixture_ok(y, q)] = -1
        return np.eye(len(model.a)+1)[calls+1], np.ones((len(rows), len(model.a))), calls
    if subset is None:
        return mix_assign(y, q, model.a)
    p, f, lab = mix_assign(y, q, model.a[subset])
    hit = lab >= 0
    lab[hit] = subset[lab[hit]]
    return p, f, lab


def predictive_gain(y, q, templates, p, f):
    # B likelihood integrates frozen A uncertainty, with normal as component 0.
    ll = np.column_stack([np.zeros(len(y))] +
                         [ll_contrast(y, q, t, f[:, g]) for g, t in enumerate(templates)])
    with np.errstate(divide='ignore'):
        return np.logaddexp.reduce(np.log(p) + ll, axis=1)


def fit_mixture(a, b, rows, bank, family, k, xy, spatial, section, stats, outer):
    ay, aq = a
    by, bq = b
    if k == 0 or len(rows) < 4*k:
        return None
    empty = np.empty(0, dtype=np.intp)
    centers = empty
    bb = None
    if family == 3:
        r = rows[spatial[rows] & np.all(np.isfinite(xy[rows]), axis=1)]
        if len(r) < k:
            return None
        r = r[np.lexsort((r, xy[r, 1], xy[r, 0], section[r]))]
        starts = (r[(2*np.arange(k)+1)*len(r)//(2*k)],)
    else:
        starts = tuple(diverse_start(bank[family], k, off) for off in (0, 1))
    best = -np.inf
    for start in starts:
        if start is None:
            continue
        stats[0] += 1
        if family == 3:
            t = np.zeros((k, ay.shape[1]))
            lab = spatial_control(rows, start, xy, spatial, section)
            p = np.eye(k+1)[lab+1]
            f = np.ones((len(rows), k))
        else:
            t = start
            for _ in range(4):
                p, f, _ = mix_assign(ay, aq, t)
                t = np.asarray([update_profile(ay, aq, p[:, g+1], f[:, g], t[g], 1) for g in range(k)])
            p, f, _ = mix_assign(ay, aq, t)
        mass = p[:, 1:].sum(axis=0)
        bmass = p[mixture_ok(by, bq), 1:].sum(axis=0)
        if np.any(mass < 2.5) or np.any(bmass < 2.):
            continue
        if family == 3:
            t = np.asarray([update_profile(ay, aq, p[:, g+1], f[:, g], t[g], 4) for g in range(k)])
        elif np.any(np.linalg.norm(t, axis=1) < 0.05):
            continue
        stats[1] += 1
        value = float(predictive_gain(ay, aq, t, p, f).sum())
        if value > best:
            best, bb = value, (t, p, f, mass)
            centers = start if family == 3 else empty
    if bb is None:
        return None
    t, p, f, mass = bb
    zero = np.zeros(ay.shape[1])
    bfit = np.asarray([update_profile(by, bq, p[:, g+1], f[:, g], zero, 6) for g in range(k)])
    merged = []
    if outer and family < 2:
        for g in range(k):
            for h in range(g):
                wg, wh = p[:, g+1], p[:, h+1]
                tm = update_profile(np.concatenate((by, by)), np.concatenate((bq, bq)),
                                    np.r_[wg, wh], np.r_[f[:, g], f[:, h]], (bfit[g]+bfit[h])/2., 6)
                merged.append((g, h, tm))
    return Mixture(t, bfit, tuple(merged), mass, centers)


def inner_coverage_split(z, rows, train_side):
    # Only training A profiles may determine which columns count toward coverage.
    train = rows[train_side]
    rank = []
    for w in range(z.shape[1]):
        v = z[train, w]
        v = v[np.isfinite(v)]
        if v.size:
            rank.append((-float(np.quantile(np.abs(v), 0.80)), w))
    cols = [w for _, w in sorted(rank)[:24]]
    if not cols:
        return rows[:0], rows[:0]
    finite = np.zeros(len(rows), dtype=np.intp)
    for w in cols:
        finite += np.isfinite(z[rows, w])
    ok = finite >= min(3, len(cols))
    return rows[ok & train_side], rows[ok & ~train_side]


def fit_split(data, cal, layout, z, train):
    panel = make_panel(data, cal, layout, z, train)
    a = interval_counts(data, cal, panel, train, 0)
    b = interval_counts(data, cal, panel, train, 1)
    ok = mixture_ok(*a)
    if panel[1] < 4 or np.count_nonzero(ok & mixture_ok(*b)) < 8:
        return None
    return panel, tuple(x[ok] for x in a), tuple(x[ok] for x in b), train[ok]


def prediction(model, a, b, rr, xy, spatial, section):
    p, f, lab = model_assign(model, *a, rr, xy, spatial, section)
    if model is None:
        return np.zeros(len(rr)), lab, f
    return predictive_gain(*b, model.b, p, f), lab, f


def contrast_witness(y, q, t, base, frac):
    uq = q * (1 + frac[:, None] * np.expm1(base))
    uh = q * (1 + frac[:, None] * np.expm1(t))
    p = uq / uq.sum(axis=1, keepdims=True)
    r = uh / uh.sum(axis=1, keepdims=True)
    d = y.sum(axis=1)
    expected = d[:, None] * p
    gain = ll_contrast(y, q, t, frac) - ll_contrast(y, q, base, frac)
    return (float(gain.sum()), (y-expected).sum(axis=0), expected.sum(axis=0),
            (d[:, None]*(r-p)).sum(axis=0), np.count_nonzero(q > 0, axis=0), len(y))


def passes_witness(w):
    gain, resid, expected, shift, support, n = w
    yes = ((resid*shift > 0) & (np.abs(shift) >= 0.75) & (support >= 2) &
           (np.abs(resid) >= 0.55 * np.sqrt(DISPERSION * np.maximum(expected, 1.))))
    return bool(n >= 3 and gain > 4.0 and np.any(yes[0::2] & yes[1::2] &
                                                 (shift[0::2]*shift[1::2] > 0)))


def aligned_difference(a, b):
    from itertools import permutations
    ka = int(a.max(initial=-1)) + 1
    kb = int(b.max(initial=-1)) + 1
    k = max(ka, kb)
    tab = np.zeros((k, k), dtype=np.intp)
    both = (a >= 0) & (b >= 0)
    np.add.at(tab, (a[both], b[both]), 1)
    hits = max(sum(int(tab[i, j]) for i, j in enumerate(p)) for p in permutations(range(k)))
    return len(a) - hits - int(np.count_nonzero((a < 0) & (b < 0)))


def mixture_reports(entry, supplied, starts, tested, diff, pairs, confirm, assignment):
    diagnostic('branch_coverage', 5, eligible=int(supplied), selected=int(entry))
    diagnostic('intervention', 5, eligible=starts[0], selected=starts[1], changed=0)
    diagnostic('intervention', 6, eligible=tested[0], selected=tested[1], changed=0)
    diagnostic('intervention', 7, eligible=confirm[0], selected=confirm[1], changed=confirm[0]-confirm[1])
    diagnostic('intervention', 8, eligible=assignment[0], selected=assignment[1], changed=assignment[2])
    diagnostic('intervention', 9, eligible=diff[0], selected=diff[0], changed=diff[1])
    for j, delta in enumerate(pairs):
        if delta is None:
            diagnostic('intervention', 10+j, eligible=0, selected=0, changed=0)
        else:
            diagnostic('intervention', 10+j, eligible=1, selected=int(delta > 0.), changed=int(delta != 0.),
                       statistic_median=float(delta), threshold=0.)


def supplied_mixture(data, cal, layout, discovery, section, xy, spatial, supplied, z, screen, raw, minimum, trace):
    starts = [0, 0]
    tested = [0, 0]
    unavailable = (None, None, None)
    zero = (0, 0)
    empty = (0, 0, 0)
    use_supplied = bool(supplied is not None and supplied.any())
    if not use_supplied or not cal.used.any():
        mixture_reports(False, use_supplied, starts, tested, zero, unavailable, zero, empty)
        return None
    base = screen & ~supplied & ~cal.used
    eligible = base & (np.count_nonzero(np.isfinite(raw), axis=1) >= minimum)
    training = np.flatnonzero(eligible & discovery)
    validation = np.flatnonzero(eligible & ~discovery)
    inner_rows = np.flatnonzero(base & discovery)
    side = fold_membership(section, supplied | ~discovery)
    options = (1, 2, 3, 4)
    cv = np.zeros((4, len(options)))
    available = np.ones_like(cv, dtype=bool)
    fold_n = 0
    outer_fit = fit_split(data, cal, layout, z, capped_rows(training))
    if outer_fit is None or not len(validation):
        mixture_reports(False, True, starts, tested, zero, unavailable, zero, empty)
        return None
    panel, oa, ob, ot = outer_fit
    for test_side in (False, True):
        tr, va = inner_coverage_split(z, inner_rows, side[inner_rows] != test_side)
        if len(tr) < 8 or len(va) < 4:
            mixture_reports(False, True, starts, tested, zero, unavailable, zero, empty)
            return None
        split = fit_split(data, cal, layout, z, capped_rows(tr))
        if split is None:
            mixture_reports(False, True, starts, tested, zero, unavailable, zero, empty)
            return None
        pn, a, b, r = split
        banks = anchor_banks(*a, r, xy, spatial, section)
        fits = []
        for family in range(4):
            for kk, k in enumerate(options):
                tested[0] += 1
                m = fit_mixture(a, b, r, banks, family, k, xy, spatial, section, starts, False)
                if m is None:
                    available[family, kk] = False
                else:
                    tested[1] += 1
                    fits.append((family, kk, m))
        n = 0
        for sl in blocks(len(va), pn[1]):
            rr = va[sl]
            aa = interval_counts(data, cal, pn, rr, 0)
            bb = interval_counts(data, cal, pn, rr, 1)
            good = mixture_ok(*aa) & mixture_ok(*bb)
            aa, bb = tuple(x[good] for x in aa), tuple(x[good] for x in bb)
            rr = rr[good]
            n += len(rr)
            for family, kk, m in fits:
                gain, _, _ = prediction(m, aa, bb, rr, xy, spatial, section)
                cv[family, kk] += gain.sum()
        if n < 4:
            mixture_reports(False, True, starts, tested, zero, unavailable, zero, empty)
            return None
        fold_n += n
    score = np.where(available, cv / fold_n - 0.12*np.asarray(options)[None, :], -np.inf)
    best = score.argmax(axis=1)
    # A scored K=0 is distinct from no common inner fit (K=-1).
    chosen = np.where(score[np.arange(4), best] > 0, np.asarray(options)[best], 0)
    has_inner_comparison = available.any(axis=1)
    chosen = np.where(has_inner_comparison, chosen, -1)
    # Gate on common-fit support, not positive score: scored K=0 is valid.
    # Spatial-only and shuffled controls cannot make deployment available.
    if not has_inner_comparison[:2].any():
        diagnostic('branch_coverage', 5, eligible=1, selected=0)
        diagnostic('intervention', 5, eligible=starts[0], selected=starts[1], changed=0)
        diagnostic('intervention', 6, eligible=tested[0], selected=tested[1], changed=0)
        for mechanism_id in (9, 10, 11, 12):
            diagnostic('intervention', mechanism_id, eligible=0, selected=0, changed=0)
        return None
    winner = int(score[1, best[1]] > score[0, best[0]])
    banks = anchor_banks(*oa, ot, xy, spatial, section)
    models = []
    comparable = []
    for family, k in enumerate(chosen):
        model = None
        if k > 0:
            tested[0] += 1
            model = fit_mixture(oa, ob, ot, banks, family, int(k), xy, spatial, section, starts, family == winner)
            tested[1] += int(model is not None)
        models.append(model)
        comparable.append(bool(k == 0 or model is not None))
    model = models[winner]
    k = 0 if model is None else len(model.a)
    proposed = np.full(len(screen), -1, dtype=np.intp)
    rows = np.flatnonzero(eligible)
    pair_sums = np.zeros(3)
    compare_n = 0
    labels0, labels1 = [], []
    width = panel[1]
    zero_profile = np.zeros(width)
    keys = [] if model is None else [(g, -1, zero_profile) for g in range(k)]
    if model is not None:
        keys.extend((member, other, t) for g, h, t in model.merged for member, other in ((g, h), (h, g)))
    accum = np.zeros((len(keys), 4*width+2))
    for sl in blocks(len(rows), width):
        rr = rows[sl]
        a = interval_counts(data, cal, panel, rr, 0)
        p, f, lab = model_assign(model, *a, rr, xy, spatial, section)
        proposed[rr] = lab
        hold = ~discovery[rr] & mixture_ok(*a)
        vh = rr[hold]
        b = interval_counts(data, cal, panel, vh, 1)
        good = mixture_ok(*b)
        vh = vh[good]
        if not len(vh):
            continue
        va = tuple(x[hold][good] for x in a)
        vb = tuple(x[good] for x in b)
        vf, vl = f[hold][good], lab[hold][good]
        evals = [prediction(m, va, vb, vh, xy, spatial, section) if valid else None
                 for m, valid in zip(models, comparable)]
        compare_n += len(vh)
        if comparable[0] and comparable[1]:
            labels0.append(evals[0][1])
            labels1.append(evals[1][1])
        for j in range(3):
            if comparable[0] and comparable[j+1]:
                pair_sums[j] += (evals[0][0] - evals[j+1][0]).sum()
        for j, (g, h, base) in enumerate(keys):
            use = vl == g
            if np.any(use):
                l, r, e, s, v, n = contrast_witness(vb[0][use], vb[1][use], model.b[g], base, vf[use, g])
                accum[j] += np.r_[l, r, e, s, v, n]
    checks = np.zeros((k, k+1), dtype=bool)
    for j, (g, h, _) in enumerate(keys):
        w = accum[j]
        v = passes_witness((w[0], *np.split(w[1:-1], 4), w[-1]))
        checks[g, h] = v
    keep = []
    if model is not None:
        for g in np.argsort(-model.mass, kind='stable'):
            shape = np.expm1(model.a[g]); shape -= shape.mean()
            distinct = True
            for h in keep:
                other = np.expm1(model.a[h]); other -= other.mean()
                distinct &= bool(shape @ other < 0.98*np.linalg.norm(shape)*np.linalg.norm(other) and
                                 checks[g, h] and checks[h, g])
            if checks[g, k] and distinct:
                keep.append(g)
    confirmed = np.where(np.isin(proposed, keep), proposed, -1)
    if trace:
        for stage, values in (('screen', screen.astype(np.int8)), ('proposed', proposed), ('confirmed', confirmed)):
            print('[bioalgo-partition] ' + json.dumps(dict(stage=stage, labels=values.tolist()), separators=(',', ':')))
    final = np.full(len(screen), -1, dtype=np.intp)
    if keep:
        use = np.asarray(sorted(keep), dtype=np.intp)
        for sl in blocks(len(rows), width):
            rr = rows[sl]
            a = interval_counts(data, cal, panel, rr, 0)
            _, _, lab = model_assign(model, *a, rr, xy, spatial, section, use)
            final[rr] = lab
    assignment = (len(rows), int(np.count_nonzero(final >= 0)), int(np.count_nonzero(final != confirmed)))
    active = final >= 0
    final[active] = np.searchsorted(np.unique(final[active]), final[active])
    pairs = tuple(float(x / compare_n) if compare_n and comparable[0] and comparable[j+1] else None
                  for j, x in enumerate(pair_sums))
    diff = (compare_n, aligned_difference(np.concatenate(labels0), np.concatenate(labels1))) if pairs[0] is not None else zero
    mixture_reports(True, True, starts, tested, diff, pairs, (k, len(keep)), assignment)
    return final


def partition(data, cal, layout, discovery, section, xy, spatial, image, image_stat, trace, supplied=None):
    z, witness, screen = proposal_observations(data, cal, layout)
    raw, fit_rows, minimum = select_features(z, screen, discovery)
    labels = supplied_mixture(data, cal, layout, discovery, section, xy, spatial, supplied,
                              z, screen, raw, minimum, trace)
    if labels is not None:
        return labels, raw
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
        layout = genomic_layout(archive['bin_chromosomes'])
        cal = calibrate(data, supplied, discovery, f_positive, layout)
        xy = archive['coordinates']
        spatial = archive['spatial_valid_mask'] if 'spatial_valid_mask' in archive.files else np.ones(len(counts), dtype=bool)
        image = image_features(archive, len(counts))
    image_stat = [0, 0, 0]
    labels, raw = partition(data, cal, layout, discovery, section, xy, spatial, image, image_stat,
                            bool(supplied.any()) and len(counts) <= 1024, supplied)
    wgd_ids, wgd = history_scores(data, cal, layout, labels)
    cna, callable_mask = full_cna(data, cal, layout, discovery, section, xy, spatial, image, image_stat, raw, f_positive)
    diagnostic('intervention', 2, eligible=image_stat[0], selected=image_stat[1], changed=image_stat[2])
    with open(args.output, 'wb') as handle:
        np.savez_compressed(handle, relative_cna=cna, callable_mask=callable_mask, clone_labels=labels,
                            wgd_clone_ids=wgd_ids, wgd_score=wgd, normal_reference_mask=cal.used)


if __name__ == '__main__':
    main()
