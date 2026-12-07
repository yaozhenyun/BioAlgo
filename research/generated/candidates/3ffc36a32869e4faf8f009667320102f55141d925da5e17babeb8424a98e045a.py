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


COUNT_PRIOR = 20.0
CUT_K = (2, 3, 4, 6)


def interval_spec(data, cal, layout):
    # Window membership is by host index, not by overlapping genomic bounds.
    mapping = np.empty(data.bins, dtype=np.intp)
    for j, win in enumerate(layout.windows):
        mapping[win[win >= 0]] = j
    specs = []
    for channel in data.channels[:2]:
        genes = channel[(cal.support[channel] > 0) & np.isfinite(cal.rates[channel]) & (cal.rates[channel] > 0)]
        genes = genes[np.argsort(mapping[data.gene_bin[genes]], kind='stable')]
        tiles = []
        for gg in gene_tiles(genes):
            jj = mapping[data.gene_bin[gg]]
            first = np.r_[0, np.flatnonzero(jj[1:] != jj[:-1]) + 1]
            tiles.append((gg, jj[first], first, cal.rates[gg]))
        specs.append(tuple(tiles))
    return tuple(specs)


def count_intervals(data, rows, spec, width):
    o = np.zeros((len(rows), width), dtype=np.float64)
    e = np.zeros_like(o)
    for sl in blocks(len(rows), width):
        for genes, target, starts, rates in spec:
            y, assayed = observed(data, rows[sl], genes)
            o[sl, target] += np.add.reduceat(y, starts, axis=1, dtype=np.float64)
            e[sl, target] += np.add.reduceat(assayed * rates, starts, axis=1)
        d = o[sl].sum(axis=1)
        t = e[sl].sum(axis=1)
        factor = np.divide(d, t, out=np.zeros_like(d), where=(t > 0) & np.isfinite(t) & np.isfinite(d))
        e[sl] *= factor[:, None]
        bad = ~np.isfinite(e[sl]) | (e[sl] <= 0)
        e[sl][bad] = 0
        o[sl][bad] = 0
    return o, e


def count_supported(e):
    return (np.count_nonzero(e > 0, axis=1) >= 2) & (e.sum(axis=1) >= 20)


def pooled_multiplier(o, e, labels, k):
    return np.stack([(o[labels == g].sum(axis=0) + COUNT_PRIOR) /
                     (e[labels == g].sum(axis=0) + COUNT_PRIOR) for g in range(k)])


def count_gain(o, e, multipliers):
    # Twice the log-likelihood gain versus multiplier one (working Poisson).
    return 2 * (o @ np.log(multipliers).T - e @ (multipliers - 1).T)


def rna_embedding(o, e):
    x = np.log((o + 5.0) / (e + 5.0))
    spread = np.var(x, axis=0)
    take = np.argsort(-spread, kind='stable')[:48]
    return np.ascontiguousarray(x[:, take]), e[:, take] > 0


def section_trees(rows, section, xy, valid, labels=None, shuffle=False):
    from scipy.spatial import cKDTree
    result = {}
    ix = np.flatnonzero(valid[rows])
    ix = ix[np.argsort(section[rows[ix]], kind='stable')]
    if not len(ix):
        return result
    rng = np.random.default_rng(74223)
    for ii in np.split(ix, np.flatnonzero(np.diff(section[rows[ix]])) + 1):
        if labels is not None:
            ii = ii[labels[ii] >= 0]
        if len(ii) < 2:
            continue
        coords = xy[rows[ii]].astype(np.float64)
        if shuffle:
            coords = coords[rng.permutation(len(coords))]
        scale = max(1.0, float(np.max(np.abs(coords))))
        coords /= scale
        tree = cKDTree(coords)
        dd, _ = tree.query(coords, k=min(7, len(ii)))
        positive = dd[:, -1][dd[:, -1] > 0]
        step = float(np.median(positive)) if len(positive) else 1.0
        result[int(section[rows[ii[0]]])] = (ii, scale, step, tree)
    return result


def cut_forest(rows, section, xy, valid, x, assayed, mode):
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import minimum_spanning_tree
    edges = []
    for ii, _, step, tree in section_trees(rows, section, xy, valid, shuffle=(mode == 'shuffle')).values():
        dd, jj = tree.query(tree.data, k=min(7, len(ii)))
        for p, q in zip(*np.nonzero(dd <= 3 * step)):
            i, j = int(ii[p]), int(ii[jj[p, q]])
            if i == j:
                continue
            dij = 0.20 * float(dd[p, q] / step)
            if mode != 'location':
                common = assayed[i] & assayed[j]
                if not common.any():
                    continue
                dij += float(np.sqrt(np.mean((x[i, common] - x[j, common]) ** 2)))
            edges.append((dij + 1e-9, min(i, j), max(i, j)))
    degree = np.zeros(len(rows), dtype=np.int8)
    weights, left, right = [], [], []
    for w, i, j in sorted(set(edges)):
        if degree[i] < 8 and degree[j] < 8:
            degree[i] += 1
            degree[j] += 1
            weights.append(w)
            left.append(i)
            right.append(j)
    tree = minimum_spanning_tree(csr_matrix((weights, (left, right)), shape=(len(rows), len(rows)))).tocoo()
    adj = [[] for _ in rows]
    for i, j, w in zip(tree.row, tree.col, tree.data):
        adj[i].append((int(j), float(w)))
        adj[j].append((int(i), float(w)))
    return adj


def tree_order(adj, root):
    order = [root]
    up = {root: (-1, 0.0)}
    for i in order:
        for j, w in adj[i]:
            if j != up[i][0]:
                up[j] = (i, w)
                order.append(j)
    return order, up


def spatial_cuts(adj, minimum):
    seen = np.zeros(len(adj), dtype=bool)
    parts = []
    for i in range(len(adj)):
        if seen[i]:
            continue
        component, _ = tree_order(adj, i)
        seen[component] = True
        if len(component) >= minimum:
            parts.append(component)
    parts = sorted(parts, key=lambda p: (-len(p), min(p)))[:max(CUT_K)]
    if not parts:
        return
    # Components are disjoint. Each split removes one edge of the current forest.
    while True:
        k = len(parts)
        if k in CUT_K:
            labels = np.full(len(adj), -1, dtype=np.intp)
            for g, p in enumerate(parts):
                labels[p] = g
            yield k, labels
        if k == max(CUT_K):
            break
        best = None
        for g, part in enumerate(parts):
            order, up = tree_order(adj, part[0])
            size = dict.fromkeys(order, 1)
            for j in reversed(order[1:]):
                i, w = up[j]
                size[i] += size[j]
                if minimum <= size[j] <= len(part) - minimum:
                    key = (w, min(size[j], len(part) - size[j]), -min(i, j), -max(i, j), g, i, j)
                    if best is None or key > best:
                        best = key
        if best is None:
            break
        g, i, j = best[-3:]
        adj[i] = [(h, w) for h, w in adj[i] if h != j]
        adj[j] = [(h, w) for h, w in adj[j] if h != i]
        parts[g], _ = tree_order(adj, i)
        other, _ = tree_order(adj, j)
        parts.append(other)


class CountFit(NamedTuple):
    k: int
    a: np.ndarray
    b: np.ndarray
    merged_b: np.ndarray
    events: np.ndarray
    trees: dict
    members: np.ndarray


def a_members(o, e, template, rows, section, xy, valid, trees):
    n = len(rows)
    k = len(template)
    if not k or not n:
        return np.full(n, -1, dtype=np.intp)
    base = count_gain(o, e, template)
    score = base.copy()
    if trees:
        for sec in np.unique(section[rows]):
            record = trees.get(int(sec))
            if record is None:
                continue
            labels, scale, step, tree = record
            ii = np.flatnonzero((section[rows] == sec) & valid[rows])
            if not len(ii):
                continue
            # The fit scale is frozen; an extreme unseen coordinate gets no vote.
            query = np.clip(xy[rows[ii]] / scale, -10.0, 10.0)
            d, j = tree.query(query, k=min(6, len(labels)))
            w = np.where(d <= 2.0 * step, np.exp(-np.minimum(d / step, 50.0)), 0.0)
            for g in range(k):
                score[ii, g] += 2.0 * (w * (labels[j] == g)).sum(axis=1) / np.maximum(1.0, w.sum(axis=1))
    winner = np.argmax(score, axis=1)
    idx = np.arange(n)
    top = score[idx, winner].copy()
    score[idx, winner] = -np.inf
    runner = np.argmax(score, axis=1)
    good = (count_supported(e) & (base[idx, winner] >= 3.0) &
            (top - np.maximum(0.0, score.max(axis=1)) >= 1.5))
    if k > 1:
        # A midpoint check is a veto, not another released component.
        for g in range(k):
            for h in range(k):
                rr = np.flatnonzero(good & (winner == g) & (runner == h))
                if len(rr):
                    mix = 0.5 * (template[g:g+1] + template[h:h+1])
                    gain = count_gain(o[rr], e[rr], mix)[:, 0]
                    good[rr] &= gain <= base[rr, g] + 3.0
    return np.where(good, winner, -1)


def count_recipes(rows, a, section, xy, valid):
    from sklearn.cluster import KMeans
    o, e = a
    n = len(rows)
    minimum = 5
    x, assayed = rna_embedding(o, e)
    yield ('normal', 0, -1), np.full(n, -1, dtype=np.intp)
    yield ('pooled', 1, -1), np.zeros(n, dtype=np.intp)
    for k in CUT_K:
        if n >= k * minimum and x.shape[1]:
            lab = KMeans(n_clusters=k, n_init=3, max_iter=40, random_state=6041).fit_predict(x)
            if np.min(np.bincount(lab, minlength=k)) >= minimum:
                yield ('rna', k, -1), lab
    for mode in ('spatial', 'location', 'shuffle'):
        for k, lab in spatial_cuts(cut_forest(rows, section, xy, valid, x, assayed, mode), minimum):
            if mode == 'spatial' and k > 2:
                r = np.log(pooled_multiplier(o, e, lab, k))
                mass = np.stack([e[lab == g].sum(axis=0) for g in range(k)])
                best = None
                for g in range(k):
                    for h in range(g):
                        w = np.minimum(mass[g], mass[h])
                        if (w >= 10).sum() >= 2:
                            dist = float(np.sqrt(np.dot(w, (r[g] - r[h]) ** 2) / w.sum()))
                            key = (dist, h, g)
                            if best is None or key < best:
                                best = key
                if best is not None and best[0] <= 0.23:
                    _, h, g = best
                    merged = np.where(lab == g, h, lab)
                    merged[merged > g] -= 1
                    yield ('spatial', k - 1, k), merged
            yield (mode, k, -1), lab


def training_counts(data, rows, specs, width):
    # Caps apply to each of the two training folds, not to final assignments.
    cap = min(768, max(1, 1200000 // max(1, width)))
    if len(rows) > cap:
        rows = np.sort(np.random.default_rng(7612).choice(rows, size=cap, replace=False))
    ao, ae = count_intervals(data, rows, specs[0], width)
    ok = count_supported(ae)
    rows, ao, ae = rows[ok], ao[ok], ae[ok]
    return rows, (ao, ae), count_intervals(data, rows, specs[1], width)


def fit_count_recipe(key, lab, rows, a, b, section, xy, valid, multi_bin):
    mode, k, _ = key
    if not k:
        empty = np.empty((0, a[0].shape[1]), dtype=np.float64)
        return CountFit(0, empty, empty, empty, empty.astype(bool), {}, lab)
    if len(rows) < 5:
        return None
    uses_space = mode in ('spatial', 'location', 'shuffle')
    am = pooled_multiplier(*a, lab, k)
    if uses_space:
        # RNA alone extends domains to training rows without coordinates, once.
        ii = np.flatnonzero(~valid[rows])
        lab = lab.copy()
        lab[ii] = a_members(a[0][ii], a[1][ii], am, rows[ii], section, xy, valid, {})
        am = pooled_multiplier(*a, lab, k)
    b_ok = count_supported(b[1])
    if any(np.count_nonzero(b_ok & (lab == g)) < 4 for g in range(k)):
        return None
    # All valid training cells contribute; a zero-exposure cell has O=E=0.
    bm = pooled_multiplier(*b, lab, k)
    merged_b = pooled_multiplier(*b, np.where(lab >= 0, 0, -1), 1)
    be = np.stack([b[1][lab == g].sum(axis=0) for g in range(k)])
    # Frozen interval marks: index-contiguous, multiple host bins, and prior-sized exposure.
    strong = multi_bin[None, :] & (be >= 30.0)
    events = np.stack((strong & (np.abs(np.log(bm)) >= np.log(1.12)),
                       strong & (np.abs(np.log(bm / merged_b)) >= np.log(1.12))))
    near = {}
    if uses_space:
        for sec, (ii, scale, step, tree) in section_trees(rows, section, xy, valid, lab,
                                                          shuffle=(mode == 'shuffle')).items():
            near[sec] = (lab[ii], scale, step, tree)
    return CountFit(k, am, bm, merged_b, events, near, lab)


def count_evaluate(data, rows, specs, width, models, section, xy, valid, confirm_key=None):
    labels = {key: np.full(len(rows), -1, dtype=np.intp) for key in models}
    scores = dict.fromkeys(models, 0.0)
    support = np.zeros(len(rows), dtype=bool)
    exposure = 0.0
    model = models.get(confirm_key)
    k = model.k if model is not None else 0
    # Group totals on all supported cells and on the frozen multi-bin event cells.
    evidence = np.zeros((k, 7), dtype=np.float64)
    for sl in blocks(len(rows), width):
        rr = rows[sl]
        ao, ae = count_intervals(data, rr, specs[0], width)
        for key, fit in models.items():
            labels[key][sl] = a_members(ao, ae, fit.a, rr, section, xy, valid, fit.trees)
        bo, be = count_intervals(data, rr, specs[1], width)
        ok = count_supported(ae) & count_supported(be)
        support[sl] = ok
        exposure += float(be[ok].sum())
        for key, fit in models.items():
            for g in range(fit.k):
                use = ok & (labels[key][sl] == g)
                if not use.any():
                    continue
                obs = bo[use].sum(axis=0)
                exp = be[use].sum(axis=0)
                gain = 2.0 * (obs * np.log(fit.b[g]) - exp * (fit.b[g] - 1.0))
                scores[key] += float(gain.sum())
                if key != confirm_key:
                    continue
                merged = 2.0 * (obs * np.log(fit.merged_b[0]) - exp * (fit.merged_b[0] - 1.0))
                nom, diff = fit.events[:, g]
                evidence[g] += (int(use.sum()), exp.sum(), gain.sum(), (gain - merged).sum(),
                                gain[nom].sum(), (gain - merged)[diff].sum(), exp[nom].sum())
    return labels, scores, support, exposure, evidence


def count_assign_domain(data, rows, specs, width, fit, keep, section, xy, valid):
    full = np.full(len(data.counts), -1, dtype=np.intp)
    if not len(keep):
        return full
    remap = np.full(fit.k, -1, dtype=np.intp)
    remap[keep] = np.arange(len(keep))
    near = {}
    # Exclude rejected domains' votes without refitting on evaluation counts.
    for sec, (labels, scale, step, tree) in fit.trees.items():
        from scipy.spatial import cKDTree
        new = remap[labels]
        ok = new >= 0
        if np.count_nonzero(ok) >= 2:
            near[sec] = (new[ok], scale, step, cKDTree(tree.data[ok]))
    for sl in blocks(len(rows), width):
        rr = rows[sl]
        ao, ae = count_intervals(data, rr, specs[0], width)
        label = a_members(ao, ae, fit.a[keep], rr, section, xy, valid, near)
        use = label >= 0
        full[rr[use]] = keep[label[use]]
    return full


def different_assignments(a, b):
    # Optimal permutation on doubly resolved rows; -1 is fixed, never a group.
    from scipy.optimize import linear_sum_assignment
    ok = (a >= 0) & (b >= 0)
    both = int(ok.sum())
    shared = 0
    if both:
        table = np.zeros((max(CUT_K), max(CUT_K)), dtype=np.int64)
        np.add.at(table, (a[ok], b[ok]), 1)
        i, j = linear_sum_assignment(-table)
        shared = int(table[i, j].sum())
    return both - shared + int(np.count_nonzero((a >= 0) != (b >= 0)))


def count_trace(trace, screen, proposed, confirmed):
    if trace:
        for stage, values in (('screen', screen.astype(np.int8)), ('proposed', proposed), ('confirmed', confirmed)):
            print('[bioalgo-partition] ' + json.dumps(dict(stage=stage, labels=values.tolist()), separators=(',', ':')))


def make_count_models(data, train, specs, width, section, xy, valid, multi_bin, wanted=None):
    rows, a, b = training_counts(data, train, specs, width)
    models = {}
    tried = 0
    if len(rows) >= 5:
        recipes = count_recipes(rows, a, section, xy, valid)
    else:
        recipes = iter(((('normal', 0, -1), np.full(len(rows), -1, dtype=np.intp)),))
    for key, lab in recipes:
        if wanted is not None and key not in wanted:
            continue
        tried += 1
        fit = fit_count_recipe(key, lab, rows, a, b, section, xy, valid, multi_bin)
        if fit is not None:
            models[key] = fit
    return rows, models, tried


def compare_space(count, labels, scores, ok, exposure, spatial_key, other_key, mechanism):
    if exposure <= 0 or spatial_key not in labels or other_key not in labels:
        diagnostic('intervention', mechanism, eligible=count, selected=0, changed=0)
        return
    delta = (scores[spatial_key] - scores[other_key]) / exposure
    diagnostic('intervention', mechanism, eligible=count, selected=int(ok.sum()),
               changed=different_assignments(labels[spatial_key][ok], labels[other_key][ok]),
               statistic_median=float(delta))


def supplied_counts(data, cal, layout, supplied, screen, discovery, section, xy, spatial, trace):
    valid = spatial & np.all(np.isfinite(xy), axis=1)
    eligible = screen & ~supplied & ~cal.used
    rows = np.flatnonzero(eligible)
    dis = np.flatnonzero(discovery & ~supplied)
    inner_val = np.zeros(len(screen), dtype=bool)
    rng = np.random.default_rng(86521)
    dis = dis[np.argsort(section[dis], kind='stable')]
    if len(dis):
        for rr in np.split(dis, np.flatnonzero(np.diff(section[dis])) + 1):
            n = len(rr) // 3
            if n:
                inner_val[rng.permutation(rr)[:n]] = True
    train = np.flatnonzero(eligible & discovery & ~inner_val)
    inner = np.flatnonzero(eligible & inner_val)
    outer = np.flatnonzero(eligible & ~discovery)
    width = len(layout.windows)
    multi_bin = layout.lengths >= 2
    attempts = fits = replay_attempts = replay_fits = selected_k = 0
    inner_scored = outer_scored = 0
    multi_scored = multi_fits = 0
    annotated = 0
    keep = np.empty(0, dtype=np.intp)
    result = None
    controls = None
    if cal.used.any() and width >= 2 and len(train) >= 5 and len(inner) >= 6 and len(outer) >= 6:
        specs = interval_spec(data, cal, layout)
        if all(specs):
            _, models, attempts = make_count_models(data, train, specs, width, section, xy, valid, multi_bin)
            fits = len(models)
            multi_fits = sum(key[1] >= 2 for key in models)
            if fits > 1:
                ilab, iscore, iok, iexp, _ = count_evaluate(data, inner, specs, width, models, section, xy, valid)
                inner_scored = int(iok.sum())
                if inner_scored >= 6 and iexp >= 180.0:
                    # No partition is rewarded for unresolved rows (normal multiplier one).
                    def rank(key):
                        return (-iscore[key] / iexp + 0.002 * key[1], key[1], key)

                    def represented(key):
                        if key[1] == 0:
                            return True
                        lab = ilab[key][iok]
                        return np.all(np.bincount(lab[lab >= 0], minlength=key[1]) >= 2)

                    admissible = [key for key in models if represented(key)]
                    multi_scored = sum(key[1] >= 2 for key in admissible)
                    chosen = min((key for key in admissible if key[0] not in ('location', 'shuffle')), key=rank)
                    space_keys = [key for key in admissible if key[0] == 'spatial']
                    sp_key = min(space_keys, key=rank) if space_keys else None
                    comparisons = []
                    for mode in ('rna', 'location', 'shuffle'):
                        # The comparator resolution is locked to the spatial proposal's origin cut.
                        ck = (mode, sp_key[2] if sp_key[2] >= 0 else sp_key[1], -1) if sp_key else None
                        comparisons.append(ck if ck in models else None)
                    selected_k = chosen[1]
                    wanted = {chosen, sp_key, *comparisons} - {None}
                    del models, ilab
                    fr, refits, replay_attempts = make_count_models(data, rows[discovery[rows]], specs, width,
                                                                   section, xy, valid, multi_bin, wanted)
                    replay_fits = len(refits)
                    if chosen in refits:
                        olab, oscore, ook, oexp, ev = count_evaluate(data, outer, specs, width, refits, section,
                                                                  xy, valid, confirm_key=chosen)
                        outer_scored = int(ook.sum())
                        outer_valid = outer_scored >= 6 and oexp >= 180.0
                        if outer_valid or selected_k == 0:
                            if outer_valid:
                                controls = (olab, oscore, ook, oexp, sp_key, comparisons)
                            fit = refits[chosen]
                            proposed = count_assign_domain(data, rows, specs, width, fit, np.arange(fit.k),
                                                           section, xy, valid)
                            proposed[fr] = fit.members
                            proposed[outer] = olab[chosen]
                            n, mass, norm, merged, event, event_diff, event_mass = ev.T
                            annotated = int(np.count_nonzero(fit.events[0].any(axis=1))) if fit.k else 0
                            confirmed_group = ((n >= 3) & (mass >= 100.0) & (norm > 0.003 * mass) &
                                               (event_mass >= 30.0) & (event >= 4.0))
                            if fit.k > 1:
                                confirmed_group &= (merged > 0.002 * mass) & (event_diff >= 3.0)
                            keep = np.flatnonzero(confirmed_group)
                            confirmed = np.where(np.isin(proposed, keep), proposed, -1)
                            final = count_assign_domain(data, rows, specs, width, fit, keep, section, xy, valid)
                            changed = int(np.count_nonzero(final != confirmed))
                            count_trace(trace, screen, proposed, confirmed)
                            active = final >= 0
                            final[active] = np.searchsorted(np.unique(final[active]), final[active])
                            result = final
                            diagnostic('intervention', 8, eligible=len(rows), selected=int(active.sum()), changed=changed)
    diagnostic('intervention', 5, eligible=len(inner), selected=inner_scored, changed=0)
    diagnostic('intervention', 6, eligible=attempts, selected=fits, changed=0)
    diagnostic('intervention', 7, eligible=selected_k if result is not None else 0,
               selected=len(keep), changed=(selected_k - len(keep)) if result is not None else 0)
    diagnostic('intervention', 9, eligible=1, selected=int(result is None), changed=0)
    diagnostic('intervention', 13, eligible=multi_fits, selected=multi_scored, changed=0)
    diagnostic('intervention', 14, eligible=replay_attempts, selected=replay_fits, changed=0)
    diagnostic('intervention', 15, eligible=len(rows), selected=outer_scored, changed=0)
    diagnostic('intervention', 16, eligible=1, selected=int(result is not None and selected_k == 0), changed=0)
    diagnostic('intervention', 17, eligible=selected_k, selected=annotated, changed=0)
    active_k = int(np.unique(result[result >= 0]).size) if result is not None else 0
    diagnostic('intervention', 18, eligible=max(CUT_K), selected=selected_k, changed=0)
    diagnostic('intervention', 19, eligible=len(keep), selected=active_k, changed=0)
    for j in range(3):
        if controls is None:
            diagnostic('intervention', 10+j, eligible=outer_scored, selected=0, changed=0)
        else:
            ll, ss, ok, amount, sk, ck = controls
            compare_space(outer_scored, ll, ss, ok, amount, sk, ck[j], 10+j)
    if result is None:
        diagnostic('intervention', 8, eligible=len(rows), selected=0, changed=0)
    return result


def partition(data, cal, layout, discovery, section, xy, spatial, image, image_stat, trace, supplied):
    z, witness, screen = proposal_observations(data, cal, layout)
    raw, fit_rows, minimum = select_features(z, screen, discovery)
    if supplied.any():
        candidate = supplied_counts(data, cal, layout, supplied, screen, discovery, section, xy, spatial, trace)
        if candidate is not None:
            return candidate, raw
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
    labels[cal.used] = -1
    wgd_ids, wgd = history_scores(data, cal, layout, labels)
    cna, callable_mask = full_cna(data, cal, layout, discovery, section, xy, spatial, image, image_stat, raw, f_positive)
    diagnostic('intervention', 2, eligible=image_stat[0], selected=image_stat[1], changed=image_stat[2])
    with open(args.output, 'wb') as handle:
        np.savez_compressed(handle, relative_cna=cna, callable_mask=callable_mask, clone_labels=labels,
                            wgd_clone_ids=wgd_ids, wgd_score=wgd, normal_reference_mask=cal.used)


if __name__ == '__main__':
    main()
