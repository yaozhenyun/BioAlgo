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


def fuse(diagnostic, raw, fit_rows, edges, weights):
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


def k_search(coverage_id, x):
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
    diagnostic('branch_coverage', coverage_id, eligible=attempted, selected=feasible)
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


def restricted_bins(data, rows, genes, rates):
    out = np.empty((len(rows), data.bins), dtype=np.float32)
    for i in range(0, len(rows), 16):
        out[i:i+16], _ = bin_block(data, rows[i:i+16], genes, rates)
    return out


def interval_bank(chrom, widths, limit):
    ends = np.r_[0, np.flatnonzero(chrom[1:] != chrom[:-1]) + 1, len(chrom)]
    # Thin the ordered geometric bank before looking at any expression.
    grids = [(int(lo), int(hi), w, max(1, w // 2) if len(widths) > 1 else w)
             for lo, hi in zip(ends[:-1], ends[1:]) for w in widths if lo < hi]
    sizes = [(hi - lo + step - 1) // step for lo, hi, _, step in grids]
    total = sum(sizes)
    ranks = np.linspace(0, total - 1, min(total, limit), dtype=np.intp)
    out = []
    offset = cursor = 0
    for (lo, hi, width, step), size in zip(grids, sizes):
        while cursor < len(ranks) and ranks[cursor] < offset + size:
            start = lo + int(ranks[cursor] - offset) * step
            out.append((start, min(hi, start + width)))
            cursor += 1
        offset += size
    return tuple(dict.fromkeys(out))


def interval_values(lr, bank):
    out = np.full((len(lr), len(bank)), np.nan, dtype=np.float32)
    for j, (lo, hi) in enumerate(bank):
        view = lr[:, lo:hi]
        ok = np.isfinite(view)
        n = ok.sum(axis=1)
        np.divide(np.where(ok, view, 0.).sum(axis=1), n, out=out[:, j],
                  where=n >= (hi - lo + 1) // 2)
    return out


def fill_coordinates(x):
    base, _ = component_mean(x, np.zeros(x.shape[1]))
    return np.where(np.isfinite(x), x, base).astype(np.float64, copy=False)


def seeded_centers(x, count, first):
    ids = [int(first)]
    nearest = np.full(len(x), np.inf)
    for _ in range(1, count):
        np.minimum(nearest, np.sum((x - x[ids[-1]]) ** 2, axis=1), out=nearest)
        ids.append(int(np.argmax(nearest)))
    return x[ids].copy()


def center_distances(x, centers):
    return np.stack([np.sum((x - c) ** 2, axis=1) for c in centers], axis=1)


def interval_features(lr, geometry):
    bank = [b for b in geometry if b[1] - b[0] >= 2]
    features = interval_values(lr, bank)
    supported = np.flatnonzero(np.isfinite(features).sum(axis=0) >= max(4, (len(lr) + 2) // 3))
    if not len(supported):
        return (), features[:, :0]
    x = fill_coordinates(features[:, supported])
    spread = np.var(x, axis=0)
    take = np.argsort(-spread, kind='stable')[:16]
    seed_x = x[:, take]
    core = seeded_centers(seed_x, min(6, max(2, len(seed_x) // 8)),
                          np.argmax(np.sum((seed_x - seed_x.mean(axis=0)) ** 2, axis=1)))
    neighborhoods = np.argmin(center_distances(seed_x, core), axis=1)
    between = np.zeros(len(supported))
    usable = 0
    for j in range(len(core)):
        group = x[neighborhoods == j]
        if len(group) >= 3:
            usable += 1
            between += len(group) * (group.mean(axis=0) - x.mean(axis=0)) ** 2
    if usable < 2:
        return (), features[:, :0]
    contrast = (between / len(x)) / np.sqrt(spread + 0.04)
    chosen = []
    for idx in supported[np.argsort(-contrast, kind='stable')]:
        lo, hi = bank[idx]
        if all(hi <= bank[j][0] or lo >= bank[j][1] for j in chosen):
            chosen.append(int(idx))
        if len(chosen) == 24:
            break
    return tuple(bank[j] for j in chosen), features[:, chosen]


def pooling_stats():
    # Each row: sources, pooled sources, changed sources, candidate edges, used edges,
    # observed entries and their total absolute shift.
    return np.zeros((3, 7), dtype=np.float64)


def pool_intervals(own, rows, section, xy, spatial, image, stats):
    from scipy.spatial import cKDTree
    pts = xy[rows]
    img = image[rows]
    coordinate = spatial[rows] & np.isfinite(pts).all(axis=1)
    patch = np.isfinite(img).all(axis=1)
    kind = np.where(coordinate, patch.astype(np.intp), 2)
    pooled = own.copy()
    stats[:, 0] += np.bincount(kind, minlength=3)
    for sec in np.unique(section[rows][coordinate]):
        idx = np.flatnonzero(coordinate & (section[rows] == sec))
        if len(idx) < 2:
            continue
        section_pts = np.asarray(pts[idx], dtype=np.float64)
        section_rows = rows[idx]
        d, _ = cKDTree(section_pts).query(section_pts, k=2)
        positive = d[:, 1][d[:, 1] > 0]
        scale = float(np.median(positive)) if len(positive) else 1.
        for p, i in enumerate(idx):
            v = own[i]
            observed_a = np.isfinite(v)
            total = np.zeros(len(v))
            weight = np.zeros(len(v))
            # Rank one bounded training-section distance vector at a time.
            offset = section_pts - section_pts[p]
            dist = np.hypot(offset[:, 0], offset[:, 1])
            other = np.flatnonzero((idx != i) & np.isfinite(dist))
            nearest = other[np.lexsort((section_rows[other], dist[other]))[:8]]
            for neighbor in nearest:
                distance, j = dist[neighbor], idx[neighbor]
                stats[kind[i], 3] += 1
                overlap = observed_a & np.isfinite(own[j])
                if distance > 3 * scale or overlap.sum() < max(1, (len(v) + 2) // 3):
                    continue
                rms = float(np.sqrt(np.mean((v[overlap] - own[j, overlap]) ** 2)))
                if rms > 0.40:
                    continue
                w = math.exp(-distance / scale - (rms / 0.40) ** 2)
                if patch[i] and patch[j]:
                    delta = float(np.mean(np.abs(img[i] - img[j])))
                    if math.isfinite(delta):
                        w *= 0.60 + 0.40 / (1. + delta)
                total[overlap] += w * own[j, overlap]
                weight[overlap] += w
                stats[kind[i], 4] += 1
            use = weight > 0
            if use.any():
                pooled[i, use] = 0.65 * v[use] + 0.35 * total[use] / weight[use]
                shift = np.abs(pooled[i, use] - v[use])
                stats[kind[i], 1] += 1
                stats[kind[i], 2] += bool(np.any(shift > 0))
                stats[kind[i], 5] += use.sum()
                stats[kind[i], 6] += shift.sum(dtype=np.float64)
    return pooled


def boundary_fit(x, k, fit_stats):
    if k == 1:
        return np.zeros(len(x), dtype=np.intp) if len(x) >= 8 else None
    group_min = max(4, math.ceil(0.06 * len(x)))
    if k * group_min > len(x) or not x.shape[1]:
        return None
    fit_stats[0] += 1
    x = fill_coordinates(x)
    extremes = np.sum((x - x.mean(axis=0)) ** 2, axis=1)
    starts = tuple(dict.fromkeys((int(np.argmax(extremes)), 0, len(x) // 2)))
    best = None
    best_loss = np.inf
    for first in starts:
        fit_stats[2] += 1
        c = seeded_centers(x, k, first)
        last = None
        for _ in range(16):
            lab = np.argmin(center_distances(x, c), axis=1)
            size = np.bincount(lab, minlength=k)
            if (size == 0).any() or (last is not None and np.array_equal(lab, last)):
                break
            last = lab
            c = np.stack([x[lab == g].mean(axis=0) for g in range(k)])
        if (size >= group_min).all():
            loss = sum(np.sum((x[lab == g] - x[lab == g].mean(axis=0)) ** 2) for g in range(k))
            if loss < best_loss:
                best, best_loss = lab, loss
    fit_stats[1] += best is not None
    return best


def own_templates(own, lab, k):
    base, _ = component_mean(own, np.zeros(own.shape[1]))
    return np.stack([component_mean(own[lab == g], base)[0] for g in range(k)])


def legacy_inner(lr_train, lr_val, layout):
    vals, _ = window_block(lr_train, layout.windows, layout.lengths)
    rank = []
    for w in range(vals.shape[1]):
        q = np.sort(vals[np.isfinite(vals[:, w]), w])
        if len(q) >= 4:
            rank.append((-(q[math.ceil(0.75 * len(q)) - 1] - q[math.ceil(0.25 * len(q)) - 1]), w))
    chosen = np.asarray([j for _, j in sorted(rank)[:24]], dtype=np.intp)
    minimum = max(1, (len(chosen) + 2) // 3)
    own = vals[:, chosen]
    ok = np.isfinite(own).sum(axis=1) >= minimum
    chosen = chosen[np.any(np.isfinite(own[ok]), axis=0)]
    val, _ = window_block(lr_val, layout.windows[chosen], layout.lengths[chosen])
    return vals[:, chosen], val, ok, minimum


def b_prediction(own, val, minimum, lab, k, train_b, val_b, base, valid):
    templates = own_templates(own, lab, k)
    rr = np.flatnonzero(np.isfinite(val).sum(axis=1) >= minimum)
    assigned = np.full(len(val), -1, dtype=np.intp)
    assigned[rr] = raw_assignment(val, rr, templates, np.arange(k))
    prediction = np.broadcast_to(base, val_b.shape).copy()
    for g in range(k):
        x = train_b[lab == g]
        mean, _ = component_mean(x, base)
        supported = np.isfinite(x).sum(axis=0) >= 3
        prediction[assigned == g] = np.where(supported, mean, base)
    err = val_b[valid] - prediction[valid]
    return float(err @ err), int(np.count_nonzero(valid & (prediction != base)))


def interval_comparison(data, cal, layout, chrom, rows, section, xy, spatial, image, ps, fs):
    # Return an interval refit or None plus common score/exposure counters on every path.
    exposure = [0, 0, 0, 0]
    deltas = [None, None, None]
    channels = tuple(g[cal.support[g] > 0] for g in data.channels[:2])
    if len(rows) < 24 or not all(len(g) for g in channels):
        return None, exposure, deltas
    a = restricted_bins(data, rows, channels[0], cal.rates)
    eligible = np.isfinite(a).sum(axis=1) >= 2
    rows, a = rows[eligible], a[eligible]
    if len(rows) < 24:
        return None, exposure, deltas
    b = restricted_bins(data, rows, channels[1], cal.rates)
    geometry_a = interval_bank(chrom, (2, 4, 8), 288)
    geometry_b = interval_bank(chrom, (4,), 64)
    folds = np.empty(len(rows), dtype=bool)
    folds[np.random.default_rng(4831).permutation(len(rows))] = np.arange(len(rows)) % 2 == 0
    # Axes: legacy-style, interval, pooled interval; K=2,3,4; folds, SSE, changed B predictions.
    score = np.zeros((3, 3, 3), dtype=np.float64)
    null_sse = 0.
    for val_mask in (folds, ~folds):
        tr = ~val_mask
        atr, aval = a[tr], a[val_mask]
        train_b = interval_values(b[tr], geometry_b)
        val_b = interval_values(b[val_mask], geometry_b)
        support_b = np.isfinite(train_b).sum(axis=0) >= 4
        train_b, val_b = train_b[:, support_b], val_b[:, support_b]
        base, _ = component_mean(train_b, np.zeros(train_b.shape[1]))
        valid = np.isfinite(val_b)
        entries = int(valid.sum())
        exposure[0] += valid.size
        exposure[1] += entries
        if entries < 12 or len(base) < 2 or np.count_nonzero(valid.any(axis=1)) < 6:
            return None, exposure, deltas
        err = (val_b - base)[valid].astype(np.float64)
        null_sse += float(err @ err)
        train_rows = rows[tr]
        own, val, ok, minimum = legacy_inner(atr, aval, layout)
        local = np.flatnonzero(ok)
        if len(local) >= 8 and own.shape[1]:
            edges, weights = graph(own, xy[train_rows], spatial[train_rows], section[train_rows],
                                   local, image[train_rows], [0, 0, 0])
            # Complementary training folds either contain the first comparison row or do not.
            inner_fusion_id = 15 if rows[0] in train_rows else 16

            def report_inner_fusion(stage, _outer_id, **fields):
                diagnostic(stage, inner_fusion_id, **fields)

            fitted = fuse(report_inner_fusion, own, local, edges, weights)
            del edges, weights
            for k in (2, 3, 4):
                lab = boundary_fit(fitted, k, fs)
                if lab is not None:
                    loss, change = b_prediction(own[ok], val, minimum, lab, k, train_b[ok], val_b, base, valid)
                    score[0, k-2] += (1, loss, change)
            del fitted
        bank, own = interval_features(atr, geometry_a)
        if not bank:
            continue
        minimum = max(1, (len(bank) + 2) // 3)
        val = interval_values(aval, bank)
        ok = np.isfinite(own).sum(axis=1) >= minimum
        own = own[ok]
        if len(own) < 8:
            continue
        for recipe in (1, 2):
            fitted = own if recipe == 1 else pool_intervals(own, train_rows[ok], section, xy, spatial, image, ps)
            for k in (2, 3, 4):
                lab = boundary_fit(fitted, k, fs)
                if lab is not None:
                    loss, change = b_prediction(own, val, minimum, lab, k, train_b[ok], val_b, base, valid)
                    score[recipe, k-2] += (1, loss, change)
            del fitted
    paired = (score[1, :, 0] == 2) & (score[2, :, 0] == 2)
    legacy = score[0, :, 0] == 2
    if not paired.any() or not legacy.any():
        return None, exposure, deltas
    exposure[2] = 1
    entries = exposure[1]
    null_loss = null_sse / entries
    penalty = 0.02 * max(null_loss, 0.01)
    losses = score[:, :, 1] / entries + penalty * np.arange(1, 4)
    legacy_best = float(losses[0, legacy].min())
    deltas = [float(losses[1, paired].min() - legacy_best),
              float(losses[2, paired].min() - legacy_best), None]
    j_pair = int(np.argmin(np.where(paired, losses[1], np.inf)))
    deltas[2] = float(losses[2, j_pair] - losses[1, j_pair])
    choices = [(null_loss, 1, 1), *[(float(losses[0, j]), j+2, 0) for j in np.flatnonzero(legacy)]]
    choices.extend((float(losses[r, j]), j+2, r) for r in (1, 2) for j in np.flatnonzero(paired))
    best = min(q[0] for q in choices)
    _, k, recipe = min((q for q in choices if q[0] <= best + 1e-10), key=lambda q: (q[1], q[2]))
    if k > 1:
        exposure[3] = int(score[recipe, k-2, 2])
    if recipe == 0:
        return None, exposure, deltas
    del b, atr, aval, train_b, val_b, valid
    bank, own = interval_features(a, geometry_a)
    if not bank:
        return None, exposure, deltas
    minimum = max(1, (len(bank) + 2) // 3)
    ok = np.isfinite(own).sum(axis=1) >= minimum
    rows, own = rows[ok], own[ok]
    fitted = own if recipe == 1 else pool_intervals(own, rows, section, xy, spatial, image, ps)
    lab = boundary_fit(fitted, k, fs)
    if lab is None:
        return None, exposure, deltas
    return (rows, lab, own_templates(own, lab, k), minimum, bank, channels[0]), exposure, deltas


def interval_assign(data, cal, rows, genes, bank, minimum, templates, keep):
    enough = np.zeros(len(rows), dtype=bool)
    assigned = np.full(len(rows), -1, dtype=np.intp)
    for i in range(0, len(rows), 16):
        lr, _ = bin_block(data, rows[i:i+16], genes, cal.rates)
        x = interval_values(lr, bank)
        ok = np.isfinite(x).sum(axis=1) >= minimum
        enough[i:i+16] = ok
        assigned[i:i+16] = raw_assignment(x, np.flatnonzero(ok), templates, keep) if ok.all() else -1
        if ok.any() and not ok.all():
            ii = np.flatnonzero(ok)
            assigned[i + ii] = raw_assignment(x, ii, templates, keep)
    return enough, assigned


def partition(data, cal, layout, discovery, section, xy, spatial, image, image_stat, trace, supplied, chrom):
    z, witness, screen = proposal_observations(data, cal, layout)
    raw, fit_rows, minimum = select_features(z, screen, discovery)
    alt = None
    exposure = [0, 0, 0, 0]
    deltas = [None, None, None]
    ps, fs = pooling_stats(), [0, 0, 0]
    if supplied.any() and cal.used.any() and not (cal.used & ~supplied).any():
        rows = np.flatnonzero(screen & discovery & ~supplied)
        cap = min(384, 1200000 // max(1, data.bins))
        if len(rows) > cap:
            rows = rows[np.linspace(0, len(rows)-1, cap, dtype=np.intp)]
        alt, exposure, deltas = interval_comparison(data, cal, layout, chrom, rows, section, xy, spatial, image, ps, fs)
    diagnostic('branch_coverage', 5, eligible=int(supplied.any()), selected=exposure[2])
    diagnostic('intervention', 5, eligible=exposure[0], selected=exposure[1], changed=exposure[3])
    diagnostic('branch_coverage', 13, eligible=fs[0], selected=fs[1])
    diagnostic('branch_applied', 13, selected=fs[1], entries=fs[2])
    for j, (n, use, change, pairs, edges, entries, shift) in enumerate(ps, start=7):
        diagnostic('branch_coverage', j, eligible=int(pairs), selected=int(edges))
        diagnostic('intervention', j, eligible=int(n), selected=int(use), changed=int(change),
                   mean_absolute_change=float(shift / entries) if entries else 0.)
    for j, delta in enumerate(deltas, start=10):
        fields = {} if delta is None else {'statistic_median': delta}
        diagnostic('intervention', j, eligible=exposure[2], selected=int(delta is not None), changed=0, **fields)
    proposed = np.full(len(screen), -1, dtype=np.intp)
    if alt is None:
        edges, weights = graph(raw, xy, spatial, section, fit_rows, image, image_stat)
        x = fuse(diagnostic, raw, fit_rows, edges, weights)
        del edges, weights
        lab = k_search(17, x)
        del x
        k = int(lab.max()) + 1 if len(lab) else 0
        templates = np.empty((k, raw.shape[1]), dtype=np.float64)
        if k:
            templates = own_templates(raw[fit_rows], lab, k)
        enough = screen & (np.count_nonzero(np.isfinite(raw), axis=1) >= minimum)
        v_rows = np.flatnonzero(enough & ~discovery)
        proposed[v_rows] = raw_assignment(raw, v_rows, templates, np.arange(k))
        diagnostic('intervention', 14, eligible=0, selected=0, changed=0)
    else:
        fit_rows, lab, templates, minimum, bank, genes = alt
        k = len(templates)
        enough = np.zeros(len(screen), dtype=bool)
        rr = np.flatnonzero(screen)
        enough[rr], proposed[rr] = interval_assign(data, cal, rr, genes, bank, minimum, templates, np.arange(k))
        changed = len(lab) - int(np.bincount(lab, minlength=k).max())
        diagnostic('intervention', 14, eligible=len(lab), selected=len(lab), changed=changed)
    diagnostic('branch_applied', 5, selected=int(alt is not None), entries=len(lab) if alt is not None else 0)
    # Witnesses are read from observed A cells, never from a filled template component.
    proposed[fit_rows] = lab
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
    if alt is None:
        final[rr] = raw_assignment(raw, rr, templates, keep)
    else:
        _, final[rr] = interval_assign(data, cal, rr, genes, bank, minimum, templates, keep)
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
        bin_chrom = archive['bin_chromosomes']
        layout = genomic_layout(bin_chrom)
        cal = calibrate(data, supplied, discovery, f_positive, layout)
        xy = archive['coordinates']
        spatial = archive['spatial_valid_mask'] if 'spatial_valid_mask' in archive.files else np.ones(len(counts), dtype=bool)
        image = image_features(archive, len(counts))
    image_stat = [0, 0, 0]
    labels, raw = partition(data, cal, layout, discovery, section, xy, spatial, image, image_stat,
                            bool(supplied.any()) and len(counts) <= 1024, supplied, bin_chrom)
    wgd_ids, wgd = history_scores(data, cal, layout, labels)
    cna, callable_mask = full_cna(data, cal, layout, discovery, section, xy, spatial, image, image_stat, raw, f_positive)
    diagnostic('intervention', 2, eligible=image_stat[0], selected=image_stat[1], changed=image_stat[2])
    with open(args.output, 'wb') as handle:
        np.savez_compressed(handle, relative_cna=cna, callable_mask=callable_mask, clone_labels=labels,
                            wgd_clone_ids=wgd_ids, wgd_score=wgd, normal_reference_mask=cal.used)


if __name__ == '__main__':
    main()
