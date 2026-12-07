"""Observed-data, host-bin relative CNA and clone-conditional historical WGD."""
import os

for _var in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_var] = '2'

import argparse
from dataclasses import dataclass
import heapq
from itertools import product
import json
import math
import warnings

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial.distance import cdist
from scipy.special import gammaln, logsumexp, xlogy

ROWS, COLS = 128, 2048
DIL = np.array([0.35, 0.65, 1.0])
LOG2 = np.log(2.0)


def blocks(n, size):
    for lo in range(0, n, size):
        yield lo, min(n, lo + size)


def take(x, rows, lo, hi):
    return x[rows, lo:hi]


def diag(stage, mechanism_id, **fields):
    msg = dict(stage=stage, mechanism_id=mechanism_id)
    for key, val in fields.items():
        item = int(val) if isinstance(val, (int, np.integer)) else float(val)
        if math.isfinite(item):
            msg[key] = item
    print('[bioalgo-diagnostic] ' + json.dumps(msg, allow_nan=False, separators=(',', ':')), flush=True)


@dataclass
class Genome:
    breaks: np.ndarray
    runs: tuple
    windows: tuple
    parity: np.ndarray


def make_genome(chrom):
    b = len(chrom)
    breaks = np.ones(b, dtype=bool)
    if b > 1:
        breaks[1:] = chrom[1:] != chrom[:-1]
    edges = np.r_[np.flatnonzero(breaks), b]
    runs = tuple((int(lo), int(hi)) for lo, hi in zip(edges[:-1], edges[1:]))
    windows = tuple((lo, min(lo + 4, hi), c) for c, (start, hi) in enumerate(runs)
                    for lo in range(start, hi, 4))
    parity = np.zeros(b, dtype=bool)
    for lo, hi in runs:
        parity[lo + 1:hi:2] = True
    return Genome(breaks, runs, windows, parity)


def split_rows(spot_ids, sections, supplied, outer=False):
    n = len(spot_ids)
    stable = np.argsort(spot_ids, kind='stable')
    order = stable[np.argsort(sections[stable], kind='stable')]
    val = np.zeros(n, dtype=bool)
    outer_mask = np.zeros(n, dtype=bool)
    keys = sections[order]
    edges = np.r_[0, np.flatnonzero(keys[1:] != keys[:-1]) + 1, n]
    for lo, hi in zip(edges[:-1], edges[1:]):
        ix = order[lo:hi]
        ix = ix[~supplied[ix]]
        if outer:
            outer_mask[ix[9::10]] = True
            ix = ix[~outer_mask[ix]]
        val[ix[4::5]] = True
    return stable, val, outer_mask


@dataclass
class Reference:
    used: np.ndarray
    observed: np.ndarray
    expected: np.ndarray


def gene_tiles(mapping, gene_ids):
    order = np.lexsort((gene_ids, mapping))
    out = []
    for lo, hi in blocks(len(order), COLS):
        ix = order[lo:hi]
        k = mapping[ix]
        cuts = np.r_[0, np.flatnonzero(k[1:] != k[:-1]) + 1]
        out.append((ix, cuts, k[cuts]))
    return out


def aggregate(counts, mask, tiles, b):
    n = len(counts)
    y = np.zeros((n, b), dtype=np.int64)
    a = np.zeros((n, b), dtype=bool)
    l = np.zeros(n, dtype=np.int64)
    for s, t in blocks(n, ROWS):
        for ix, cuts, bins in tiles:
            flags = mask[s:t, ix]
            c = counts[s:t, ix]
            np.copyto(c, 0, where=~flags)
            l[s:t] += flags.sum(axis=1)
            y[s:t, bins] += np.add.reduceat(c, cuts, axis=1, dtype=np.int64)
            a[s:t, bins] |= np.logical_or.reduceat(flags, cuts, axis=1)
    depth = y.sum(axis=1, dtype=np.int64)
    a[depth == 0] = False
    return y, a, l, depth


def gene_rates(counts, mask, tiles, l, depth, rows, prior, strength):
    rates = np.empty(counts.shape[1], dtype=np.float64)
    w = np.minimum(1.0, depth[rows] / 100.0)
    scale = l[rows] / depth[rows]
    for ix, _, _ in tiles:
        num, den = np.zeros(len(ix)), np.zeros(len(ix))
        for s, t in blocks(len(rows), ROWS):
            rr = rows[s:t, None]
            m = mask[rr, ix]
            x = counts[rr, ix].astype(np.float64)
            np.copyto(x, 0, where=~m)
            x *= scale[s:t, None]
            np.minimum(x, 30.0, out=x)
            num += w[s:t] @ x
            den += w[s:t] @ m
        p = 1.0 if prior is None else prior[ix]
        rates[ix] = (strength * p + num) / (strength + den)
    return rates


def bin_q(mask, tiles, rates, rows, b):
    q = np.zeros((len(rows), b), dtype=np.float32)
    for s, t in blocks(len(rows), ROWS):
        rr = rows[s:t, None]
        for ix, cuts, bins in tiles:
            x = mask[rr, ix] * rates[ix]
            q[s:t, bins] += np.add.reduceat(x, cuts, axis=1)
    return q


def make_exposure(q, depth, out):
    # q is assayed expression mass, deliberately NOT normalized by observed depth.
    for s, t in blocks(len(q), ROWS):
        total = q[s:t].sum(axis=1, dtype=np.float64)
        factor = np.divide(depth[s:t], total, out=np.zeros_like(total), where=total > 0)
        for lo, hi in blocks(q.shape[1], COLS):
            out[s:t, lo:hi] = q[s:t, lo:hi] * factor[:, None]


def ratio_tile(y, e, a, breaks, lo, hi):
    # Inputs span bin columns [max(0,lo-2), min(B,hi+2)); no padding is callable.
    base = max(0, lo - 2)
    width = y.shape[1]
    core = slice(lo - base, hi - base)
    yy = y[:, core].astype(np.float64)
    ee = e[:, core].astype(np.float64)
    for direction in (-1, 1):
        valid = a[:, core].copy()
        for step in (1, 2):
            j = np.arange(lo, hi) - base + direction * step
            inbounds = (j >= 0) & (j < width)
            j = np.clip(j, 0, width - 1)
            boundary = base + j + (1 if direction < 0 else 0)
            valid &= inbounds & ~breaks[np.minimum(boundary, len(breaks) - 1)] & a[:, j]
            yy += np.where(valid, y[:, j], 0)
            ee += np.where(valid, e[:, j], 0)
    d = np.clip((yy + 2) / (ee + 2), 0.25, 4.0)
    d[~a[:, core]] = np.nan
    return d


def ratios(y, e, a, genome, rows=None):
    n = len(y) if rows is None else len(rows)
    b = y.shape[1]
    d = np.empty((n, b), dtype=np.float32)
    for s, t in blocks(n, ROWS):
        rr = slice(s, t) if rows is None else rows[s:t]
        for lo, hi in blocks(b, COLS):
            f, g = max(0, lo - 2), min(b, hi + 2)
            d[s:t, lo:hi] = ratio_tile(y[rr, f:g], e[s:t, f:g], a[rr, f:g], genome.breaks, lo, hi)
    return d


def window_values(d, e, lo, hi, correction=None):
    x = d[:, lo:hi]
    keep = (np.isfinite(x).sum(axis=1) >= 2) & (e[:, lo:hi].sum(axis=1, dtype=np.float64) >= 4)
    ids = np.flatnonzero(keep)
    if not len(ids):
        return ids, np.empty(0)
    x = np.log2(x[ids].astype(np.float64))
    if correction is not None:
        x -= np.log2(correction(ids))
    return ids, np.nanmedian(x, axis=1)


def screen(mask, tiles, q, rows, y, a, depth, genome):
    # Each screening statistic is computed using candidate/calibration-training rows only.
    quiet, event = np.full(len(rows), np.nan), np.full(len(rows), np.nan)
    for s, t in blocks(len(rows), ROWS):
        rr = rows[s:t]
        e = bin_q(mask, tiles, q, rr, y.shape[1])
        make_exposure(e, depth[rr], e)
        d = ratios(y, e, a, genome, rr)
        w = np.full((len(rr), len(genome.windows)), np.nan, dtype=np.float32)
        last = np.full(len(rr), -1)
        n_chrom = np.zeros(len(rr), dtype=np.int64)
        num = np.zeros(len(rr), dtype=np.int64)
        for j, (lo, hi, c) in enumerate(genome.windows):
            idx, x = window_values(d, e, lo, hi)
            w[idx, j] = np.abs(x)
            num[idx] += 1
            n_chrom[idx] += last[idx] != c
            last[idx] = c
        ok = (num >= 4) & (n_chrom >= 2)
        quiet[s:t][ok] = np.nanmedian(w[ok], axis=1)
        event[s:t][ok] = np.nanmax(w[ok], axis=1) if np.any(ok) else np.empty(0)
    return quiet, event


def cal_windows(genome):
    # Allocate contiguous windows to chromosomes before looking at any counts.
    runs = sorted(sorted(genome.runs, key=lambda r: (r[0] - r[1], r[0]))[:64])
    widths = np.array([hi - lo for lo, hi in runs], dtype=np.intp)
    parts = np.ones(len(runs), dtype=np.intp)
    target = min(64, int(widths.sum()), max(4, len(runs), int(np.ceil(widths.sum() / 3))))
    for _ in range(target - len(runs)):
        j = np.argmax(np.where(parts < widths, widths / parts, 0.0))
        parts[j] += 1
    return [(lo + j * (hi - lo) // p, lo + (j + 1) * (hi - lo) // p)
            for (lo, hi), p in zip(runs, parts) for j in range(p)]


def cal_data(mask, tiles, rate, rows, y, windows):
    # Bin masses are scratch for one row tile only; keep observed window counts
    # and window pilot mass. Full-row exposure includes even omitted windows.
    yy = np.zeros((len(rows), len(windows)))
    mass = np.zeros_like(yy)
    total_mass = np.empty(len(rows))
    for lo, hi in blocks(len(rows), ROWS):
        r = rows[lo:hi]
        m = bin_q(mask, tiles, rate, r, y.shape[1])
        total_mass[lo:hi] = m.sum(axis=1, dtype=np.float64)
        for j, (u, v) in enumerate(windows):
            mass[lo:hi, j] = m[:, u:v].sum(axis=1, dtype=np.float64)
            yy[lo:hi, j] = np.where(m[:, u:v] > 0, y[r, u:v], 0).sum(axis=1, dtype=np.float64)
    return yy, mass, total_mass


def cal_exposure(mass, total, norm):
    scale = np.divide(total, norm, out=np.zeros_like(norm), where=norm > 0)
    return mass * scale[:, None]


def cal_texture(y, e):
    # Fixed heteroskedastic precision in inverse squared log2 units.
    z = np.log2((y + 2.0) / (e + 2.0))
    w = np.where(e >= 4.0, 1.0 / (0.10**2 + 2.0 / ((e + 2.0) * LOG2**2)), 0.0)
    return z, w


def cal_em(z, w, null, order, k):
    # Exact penalized weighted-Gaussian updates; the omitted per-row quadratic
    # term is constant across components. Ridge and prior prevent empty states.
    pos = ((np.arange(k) + 0.5) * len(z) / k).astype(np.intp)
    seeds = order[pos]
    mu = np.where(w[seeds] > 0, z[seeds], null)
    pi = np.full(k, 1.0 / k)
    wz = w * z
    previous = -np.inf
    for step in range(11):
        logits = wz @ mu.T - 0.5 * (w @ (mu**2).T) + np.log(pi)
        lse = logsumexp(logits, axis=1)
        q = np.exp(logits - lse[:, None])
        objective = lse.sum() - 2.0 * np.sum((mu - null)**2) + np.log(pi).sum()
        if step == 10 or objective - previous <= 1e-5 * len(z):
            break
        previous = objective
        mu = (q.T @ wz + 4.0 * null) / (q.T @ w + 4.0)
        pi = (q.sum(axis=0) + 1.0) / (len(z) + k)
    return q, pi, objective


def cal_center(values, weights):
    out = values.copy()
    for i in range(len(values)):
        ix = np.argsort(values[i], kind='stable')
        cum = np.cumsum(weights[i, ix])
        if len(cum) and cum[-1] > 0:
            mid = np.searchsorted(cum, 0.5 * cum[-1])
            out[i] -= values[i, ix[mid]]
    return out


def cal_pool(y, e, q, *, center=True):
    py, pe = q.T @ y, q.T @ e
    solid = (q >= 0.70).astype(float).T @ (e >= 4.0).astype(float)
    eff_den = (q*q).T @ (e*e)
    neff = np.divide(pe*pe, eff_den, out=np.zeros_like(pe), where=eff_den > 0)
    ok = (solid >= 3) & (pe >= 32.0) & (neff >= 2.5)
    fold = np.log2((py + 2.0) / (pe + 2.0))
    se = np.sqrt((1.0 / (py + 2.0) + 1.0 / (pe + 2.0)) / LOG2**2 +
                 0.15**2 / np.maximum(neff, 1.0))
    if center:
        fold = cal_center(fold, np.where(ok, pe, 0.0))
    return fold, ok, se, pe


def cal_local(y, m):
    return cal_exposure(m, y.sum(axis=1), m.sum(axis=1))


def cal_dispersion(y, p):
    n = y.sum(axis=1)
    diversity = np.maximum(0.0, 1.0 - np.sum(p*p, axis=1))
    num = np.sum((y - n[:, None] * p)**2, axis=1) - n * diversity
    den = n * np.maximum(n - 1.0, 0.0) * diversity
    good = den > 0
    # Equal-row robust moment estimate of extra-multinomial variation.
    rho = np.median(num[good] / den[good]) if np.any(good) else 0.0
    return 1.0 / np.clip(rho, 0.002, 0.10) - 1.0


def cal_count_scores(y, m, profiles, theta):
    # Conditional Dirichlet-multinomial log score given the observed view total.
    # Drop terms that depend only on that total or on the observed y.
    ll = np.empty((len(y), len(profiles)))
    for lo, hi in blocks(len(y), ROWS):
        obs, mass = y[lo:hi], m[lo:hi]
        for j, profile in enumerate(profiles):
            p = mass * np.exp2(np.clip(profile, -6.0, 6.0))
            den = p.sum(axis=1, keepdims=True)
            np.divide(p, den, out=p, where=den > 0)
            alpha = np.where(mass > 0, np.maximum(theta * p, 1e-12), 1.0)
            ll[lo:hi, j] = (gammaln(alpha + obs) - gammaln(alpha)).sum(axis=1)
    return ll


def cal_posterior(log_joint):
    return np.exp(log_joint - logsumexp(log_joint, axis=1, keepdims=True))


def cal_compare(core, test, core_m, test_m, q, pi, support, views):
    # Use identical windows and rows for the null and this alternative.
    js = [v[support[v]] for v in views]
    if min(map(len, js)) < 2:
        return None
    keep = np.ones(len(test), dtype=bool)
    for j in js:
        keep &= (test[:, j].sum(axis=1) >= 12) & ((test_m[:, j] > 0).sum(axis=1) >= 2)
    if np.count_nonzero(keep) < max(6, 3 * len(pi)) or 2 * np.count_nonzero(keep) < len(test):
        return None
    yt, mt = test[keep], test_m[keep]
    prior = np.log(pi)
    trained, predicted, scores, post = [], [], [], []
    for j in js:
        yc, mc = core[:, j], core_m[:, j]
        ec = cal_local(yc, mc)
        alt = cal_pool(yc, ec, q)
        null = cal_pool(yc, ec, np.ones((len(yc), 1)))[0]
        if np.any(alt[1].sum(axis=1) < 2):
            return None
        rate = mc * np.exp2(np.clip(null[0], -6.0, 6.0))
        norm = rate.sum(axis=1, keepdims=True)
        np.divide(rate, norm, out=rate, where=norm > 0)
        theta = cal_dispersion(yc, rate)
        s = cal_count_scores(yt[:, j], mt[:, j], alt[0], theta)
        s0 = cal_count_scores(yt[:, j], mt[:, j], null, theta)[:, 0]
        scores.append((s, s0))
        post.append(cal_posterior(s + prior))
        trained.append(alt)
    margins = []
    replicated = True
    for v, j in enumerate(js):
        s, s0 = scores[v]
        delta = logsumexp(s + np.log(np.maximum(post[1-v], 1e-300)), axis=1) - s0
        margins.append(float(delta.mean() - 1.64 * delta.std(ddof=1) / np.sqrt(len(delta)) - 0.02))
        oth = post[1-v]
        # Measure signed differences only in the view not used for assignment.
        h = cal_pool(yt[:, j], cal_local(yt[:, j], mt[:, j]), oth)
        predicted.append(oth)
        t = trained[v]
        for a in range(len(pi)):
            for b in range(a):
                d, dh = t[0][a] - t[0][b], h[0][a] - h[0][b]
                sh = np.hypot(h[2][a], h[2][b])
                ok = t[1][a] & t[1][b] & h[1][a] & h[1][b]
                if not np.any(ok & (d * dh > 0) & (np.abs(d) >= 0.12) &
                              (np.abs(dh) > np.maximum(0.12, 1.28 * sh))):
                    replicated = False
    joint = cal_posterior(prior + scores[0][0] + scores[1][0])
    return min(margins), replicated, keep, joint, predicted


def cal_normals(yc, ec, qc, yt, et, cross, views, corr, voted, q, all_y, all_e):
    # Recheck neutrality against the same virtual reference, independently in
    # both views; cross[v] never references counts in view v for assignment.
    neutral = np.ones(q.shape[1], dtype=bool)
    altered = neutral.copy()
    for v, j in enumerate(views):
        j = j[voted[j]]
        if len(j) < 2:
            return np.zeros(len(q), dtype=bool)
        f = np.exp2(corr[j])
        a = cal_pool(yc[:, j], cal_local(yc[:, j], ec[:, j] * f), qc)
        b = cal_pool(yt[:, j], cal_local(yt[:, j], et[:, j] * f), cross[v])
        pair = a[1] & b[1]
        # Two-SE equivalence margin and broad window support;
        # intervals are working, not calibrated biological confidence bounds.
        near = (np.abs(a[0]) + 2.0*a[2] < 0.24) & (np.abs(b[0]) + 2.0*b[2] < 0.24)
        neutral &= ((pair & near).sum(axis=1) == pair.sum(axis=1)) & (pair.sum(axis=1) >= max(2, (2*len(j)+2)//3))
        altered &= np.any(pair & (a[0]*b[0] > 0) &
                          (np.abs(a[0]) > 0.20) & (np.abs(b[0]) > np.maximum(0.20, 1.64*b[2])), axis=1)
    ids = np.flatnonzero(neutral)
    if len(ids) != 1 or not np.all(altered[~neutral]):
        return np.zeros(len(q), dtype=bool)
    confident = q[:, ids[0]] >= 0.90
    for j in views:
        j = j[voted[j]]
        confident &= ((all_e[:, j] >= 4.0).sum(axis=1) >= 2) & (all_y[:, j].sum(axis=1) >= 12.0)
    return confident if np.count_nonzero(confident) >= 5 else np.zeros(len(q), dtype=bool)


def balanced_reference(counts, mask, tiles, y, l, depth, q0, rows, genome):
    windows = cal_windows(genome)
    nwin = len(windows)
    corr = np.zeros(nwin)
    voted = np.zeros(nwin, dtype=bool)
    eligible_win = 0
    supported = 0
    compared = False
    best_margin = None
    used = np.zeros(len(depth), dtype=bool)
    if len(rows) >= 24 and nwin >= 4:
        hold = np.arange(len(rows)) % 4 == 2
        core = rows[~hold]
        qi = gene_rates(counts, mask, tiles, l, depth, core, None, 1.0)
        yy, mm, total = cal_data(mask, tiles, qi, rows, y, windows)
        ee = cal_exposure(mm, depth[rows], total)
        views = [np.arange(v, nwin, 2) for v in range(2)]
        usable = np.ones(len(rows), dtype=bool)
        for j in views:
            usable &= ((ee[:, j] >= 4.0).sum(axis=1) >= 2) & (yy[:, j].sum(axis=1) >= 12)
        ic, it = np.flatnonzero(usable & ~hold), np.flatnonzero(hold)
        yc, mc, ec = yy[ic], mm[ic], ee[ic]
        yt, mt = yy[it], mm[it]
        eligible_win = int(np.count_nonzero((ee[ic] >= 4.0).sum(axis=0) >= 3))
        best = None
        if len(ic) >= 12 and len(it) >= 6:
            z, w = cal_texture(yc, ec)
            null = (w*z).sum(axis=0) / np.maximum(w.sum(axis=0), 1e-10)
            x = np.where(w > 0, np.clip(z-null, -2.0, 2.0), 0.0)
            _, pc = np.linalg.eigh(x.T @ x)
            orders = [np.argsort(x @ pc[:, j], kind='stable') for j in (-1, -2)]
            for k in range(2, min(4, len(ic)//4, len(it)//3) + 1):
                q, pi, _ = max((cal_em(z, w, null, o, k) for o in orders), key=lambda res: res[2])
                cp = cal_pool(yc, ec, q)
                res = cal_compare(yc, yt, mc, mt, q, pi, cp[1].all(axis=0), views)
                if res is None:
                    continue
                margin, replicated, keep, joint, cross = res
                compared = True
                best_margin = margin if best_margin is None else max(best_margin, margin)
                if margin > 0.0 and replicated and (best is None or margin > best[0] + 0.02):
                    best = margin, q, it[keep], joint, cross, cp[1]
        if best is not None:
            _, qc, iv, qt, cross, core_support = best
            supported = qc.shape[1]
            idx = np.r_[ic, iv]
            q = np.concatenate((qc, qt), axis=0)
            # Repool the same tested memberships at the full-training q0
            # scale only after the model comparison has ended.
            f_y, f_m, total = cal_data(mask, tiles, q0, rows[idx], y, windows)
            f_e = cal_exposure(f_m, depth[rows[idx]], total)
            ncore = len(ic)
            hp = np.zeros_like(core_support)
            for v, j in enumerate(views):
                v_y, v_m = yy[iv][:, j], mm[iv][:, j]
                hp[:, j] = cal_pool(v_y, cal_local(v_y, v_m), cross[v])[1]
            raw_fold, avail, _, pe = cal_pool(f_y, f_e, q, center=False)
            vote = avail & core_support & hp
            voted = vote.sum(axis=0) >= 3
            # A pool entry can set the center only where it could cast a vote.
            fold = cal_center(raw_fold, np.where(vote & voted[None, :], pe, 0.0))
            for j in np.flatnonzero(voted):
                corr[j] = np.median(fold[vote[:, j], j])
            normal = cal_normals(f_y[:ncore], f_m[:ncore], qc, f_y[ncore:], f_m[ncore:],
                                 cross, views, corr, voted, q, f_y, f_e)
            used[rows[idx[normal]]] = True
    diag('branch_coverage', 8, selected=int(compared), eligible=1)
    margin_fields = dict(statistic_median=best_margin, threshold=0.0) if compared else {}
    diag('intervention', 8, selected=int(supported > 0), eligible=1, changed=int(supported > 0),
         **margin_fields)
    diag('branch_coverage', 9, selected=supported, eligible=4 if compared else 0)
    changed = np.abs(corr[corr != 0.0])
    magnitude_fields = {}
    if len(changed):
        magnitude_fields['statistic_median'] = np.median(changed)
    if eligible_win:
        magnitude_fields['mean_absolute_change'] = changed.sum() / eligible_win
    diag('intervention', 9, selected=int(voted.sum()), eligible=eligible_win, changed=len(changed),
         **magnitude_fields)
    diag('branch_coverage', 10, selected=int(np.any(used)), eligible=1)
    diag('intervention', 10, selected=int(used.sum()), eligible=len(rows), changed=int(used.sum()))
    if len(changed):
        bin_corr = np.zeros(y.shape[1])
        for (lo, hi), c in zip(windows, corr):
            bin_corr[lo:hi] = c
        rate = q0.copy()
        for cols, cuts, bins in tiles:
            rate[cols] *= np.exp2(np.repeat(bin_corr[bins], np.diff(np.r_[cuts, len(cols)])))
        return rate, used
    return q0, used


def calibrate(counts, mask, tiles, y, a, l, depth, supplied, train, genome, stable=None):
    eligible = train & (depth > 0)
    rr = np.flatnonzero(eligible)
    q0 = gene_rates(counts, mask, tiles, l, depth, rr, None, 1.0)
    seed = np.flatnonzero(eligible & supplied)
    used = np.zeros(len(depth), dtype=bool)

    def fit(ref_rows):
        return gene_rates(counts, mask, tiles, l, depth, ref_rows, q0, 2.0)

    if np.any(supplied):
        used[seed] = True
        if len(seed) >= 5:
            _, ev = screen(mask, tiles, fit(seed), seed, y, a, depth, genome)
            valid = np.isfinite(ev)
            if valid.sum() >= 5:
                med = np.median(ev[valid])
                mad = np.median(np.abs(ev[valid] - med))
                used[seed[ev > max(0.6, med + 3 * 1.4826 * mad)]] = False
    else:
        ordered = stable[eligible[stable]] if stable is not None else rr
        q0, used = balanced_reference(counts, mask, tiles, y, l, depth, q0, ordered, genome)
    refs = np.flatnonzero(used)
    rate = fit(refs) if len(refs) else q0
    q = bin_q(mask, tiles, rate, np.arange(len(depth)), y.shape[1])
    observed = np.zeros(y.shape[1], dtype=np.float64)
    for s, t in blocks(len(refs), ROWS):
        for lo, hi in blocks(y.shape[1], COLS):
            observed[lo:hi] += take(y, refs[s:t], lo, hi).sum(axis=0, dtype=np.float64)
    if np.any(supplied):
        diag('intervention', 1, selected=used.sum(), eligible=len(rr), changed=np.count_nonzero(used != (eligible & supplied)))
    return q, Reference(used, observed, np.zeros(y.shape[1], dtype=np.float64))


@dataclass
class Graph:
    matrix: csr_matrix
    edges: int = 0
    image_edges: int = 0
    changed_edges: int = 0
    patches: int = 0


def descriptors(image, xy, ids):
    h, w = image.shape[:2]
    out = np.full((len(ids), 16), np.nan, dtype=np.float32)
    for position, row in enumerate(ids):
        x, y = xy[row]
        if not (0 <= x < w and 0 <= y < h):
            continue
        x, y = int(np.floor(x + 0.5)), int(np.floor(y + 0.5))
        if x >= w or y >= h:
            continue
        vals = []
        for r in (8, 20):
            patch = image[max(0, y-r):min(h, y+r+1), max(0, x-r):min(w, x+r+1)]
            if 2 * patch.shape[0] * patch.shape[1] < (2*r+1)**2:
                break
            od = -np.log((patch.astype(np.float32) + 1) / 256)
            tissue = od.sum(axis=2) > 0.25
            if tissue.sum() < 8:
                break
            gx = tissue[:, 1:] & tissue[:, :-1]
            gy = tissue[1:, :] & tissue[:-1, :]
            if not (gx.any() and gy.any()):
                break
            quant = np.percentile(od[tissue], [25, 50, 75], axis=0)
            od_mean = od.mean(axis=2)
            vals.extend(quant[1])
            vals.extend(quant[2] - quant[0])
            vals.extend((np.median(np.abs(np.diff(od_mean, axis=1)[gx])),
                         np.median(np.abs(np.diff(od_mean, axis=0)[gy]))))
        if len(vals) == 16:
            out[position] = vals
    return out


def nearest(x):
    # x is already sorted by opaque ID. Stable top-eight merges complete all ties.
    n = len(x)
    k = min(8, n - 1)
    ids = np.empty((n, k), dtype=np.int64)
    dist = np.empty((n, k), dtype=np.float64)
    for s, t in blocks(n, ROWS):
        di = np.full((t-s, k), np.inf)
        ii = np.full((t-s, k), -1, dtype=np.int64)
        for u, v in blocks(n, COLS):
            tile = cdist(x[s:t], x[u:v], metric='euclidean')
            overlap = np.arange(max(s, u), min(t, v))
            tile[overlap-s, overlap-u] = np.inf
            candidates = np.concatenate((di, tile), axis=1)
            rank = np.argsort(candidates, axis=1, kind='stable')[:, :k]
            di = np.take_along_axis(candidates, rank, axis=1)
            ii = np.where(rank < k, np.take_along_axis(ii, np.minimum(rank, k - 1), axis=1), rank - k + u)
        ids[s:t], dist[s:t] = ii, di
    return ids, dist


def build_graph(archive, rows, spot_ids, sections, mode, final=False):
    n = len(rows)
    if mode == 'rna':
        return Graph(csr_matrix((n, n), dtype=np.float64))
    coords = archive['coordinates']
    spatial_ok = archive.get('spatial_valid_mask', np.ones(len(spot_ids), dtype=bool))
    idx = np.flatnonzero(spatial_ok[rows] & np.isfinite(coords[rows]).all(axis=1))
    image_features = np.full((len(idx), 16), np.nan, dtype=np.float32)
    patches = 0
    if mode in ('image', 'shuffled') and bool(np.asarray(archive['image_available']).item()):
        mask = archive['image_mask']
        xy = archive['image_coordinates']
        gr = rows[idx]
        if np.any(mask[gr]) or (final and np.any(mask)):
            rgb = archive['image_rgb']
            ids = np.flatnonzero(mask[gr])
            for s, t in blocks(len(ids), ROWS):
                chosen = ids[s:t]
                image_features[chosen] = descriptors(rgb, xy, gr[chosen])
            if final:
                patches = int(np.isfinite(image_features[:, 0]).sum())
                outside = mask.copy()
                outside[gr] = False
                other = np.flatnonzero(outside)
                for s, t in blocks(len(other), ROWS):
                    patches += int(np.isfinite(descriptors(rgb, xy, other[s:t])[:, 0]).sum())
            del rgb
    keys = sections[rows[idx]]
    order = np.argsort(spot_ids[rows[idx]], kind='stable')
    order = order[np.argsort(keys[order], kind='stable')]
    keys = keys[order]
    limits = np.r_[0, np.flatnonzero(keys[1:] != keys[:-1]) + 1, len(keys)]
    aa, bb, ww = [], [], []
    edges = image_edges = changed_edges = 0
    rng = np.random.default_rng(2718)
    for lo, hi in zip(limits[:-1], limits[1:]):
        which = order[lo:hi]
        if len(which) < 2:
            continue
        loc = idx[which]
        x = coords[rows[loc]]
        # A section-wide change of numerical distance units protects squared norms
        # on exceptionally large finite inputs without changing d/h or tie order.
        maxabs = np.max(np.abs(x))
        if maxabs > 1e140:
            x = x / maxabs
        near, dd = nearest(x)
        left = np.repeat(np.arange(len(x)), near.shape[1])
        right = near.ravel()
        keep = left < right
        left, right, distances = left[keep], right[keep], dd.ravel()[keep]
        mutual = np.zeros(len(left), dtype=bool)
        for s, t in blocks(len(left), COLS):
            mutual[s:t] = np.any(near[right[s:t]] == left[s:t, None], axis=1)
        left, right, distances = left[mutual], right[mutual], distances[mutual]
        if not len(left):
            continue
        pos = distances[distances > 0]
        h = np.median(pos) if len(pos) else 1.0
        base = np.exp(-distances / h) / 8
        feat = image_features[which]
        valid = np.isfinite(feat[:, 0])
        weights = base.copy()
        if valid.sum() >= 2:
            fv = feat[valid]
            med = np.median(fv, axis=0)
            spread = np.maximum(0.05, 1.4826 * np.median(np.abs(fv-med), axis=0))
            fv = np.clip((fv-med)/spread, -4, 4)
            feat[valid] = fv[rng.permutation(len(fv))] if mode == 'shuffled' else fv
            pair = np.flatnonzero(valid[left] & valid[right])
            image_edges += len(pair)
            for s, t in blocks(len(pair), COLS):
                p = pair[s:t]
                discrepancy = np.abs(feat[left[p]] - feat[right[p]]).mean(axis=1)
                weights[p] *= np.exp(-np.minimum(4, discrepancy))
        edges += len(left)
        changed_edges += int(np.count_nonzero(np.abs(weights - base) > 1e-6))
        aa.append(loc[left]); bb.append(loc[right]); ww.append(weights)
    if not aa:
        return Graph(csr_matrix((n, n), dtype=np.float64), patches=patches)
    i, j, w = np.concatenate(aa), np.concatenate(bb), np.concatenate(ww)
    matrix = csr_matrix((np.r_[w, w], (np.r_[i, j], np.r_[j, i])), shape=(n, n))
    matrix.eliminate_zeros()
    return Graph(matrix, edges, image_edges, changed_edges, patches)


@dataclass
class Domain:
    y: np.ndarray
    e: np.ndarray
    a: np.ndarray
    d: np.ndarray
    rows: np.ndarray
    genome: Genome
    graph: Graph
    depth: np.ndarray
    support: np.ndarray


def domain(y, e, a, d, rows, genome, graph, depth):
    support = np.zeros(y.shape[1], dtype=bool)
    for s, t in blocks(len(rows), ROWS):
        for lo, hi in blocks(len(support), COLS):
            support[lo:hi] |= np.any(take(a, rows[s:t], lo, hi), axis=0)
    return Domain(y, e, a, d, rows, genome, graph, depth[rows], support)


def emissions(y, exposure, rows, r, bins=None, depth=None, tempered=True):
    """Depth-conditioned log score *relative* to the null; Z is row/state specific."""
    if bins is None:
        bins = np.arange(y.shape[1])
    n, k = len(rows), len(r)
    ell = np.zeros((n, 1 + 3*k), dtype=np.float64)
    z = np.zeros_like(ell)
    mass = np.zeros(n, dtype=np.float64)
    total = np.zeros(n, dtype=np.int64) if depth is None else depth
    for lo, hi in blocks(len(bins), COLS):
        cc = bins[lo:hi]
        is_run = cc[-1] - cc[0] + 1 == len(cc)
        levels = r[:, cc]
        plans = []
        for profile in levels:
            cut = np.r_[0, np.flatnonzero(profile[1:] != profile[:-1]) + 1]
            m = 1 - DIL + profile[cut, None] * DIL
            plans.append((cut, m, np.log(m)))
        for s, t in blocks(n, ROWS):
            rr = rows[s:t]
            if is_run:
                yc = y[rr, cc[0]:cc[-1]+1]
                ec = exposure[rr, cc[0]:cc[-1]+1]
            else:
                yc = y[rr[:, None], cc]
                ec = exposure[rr[:, None], cc]
            mass[s:t] += ec.sum(axis=1, dtype=np.float64)
            if depth is None:
                total[s:t] += yc.sum(axis=1, dtype=np.int64)
            for j, (cut, m, logm) in enumerate(plans):
                dst = slice(1 + 3*j, 4 + 3*j)
                sy = np.add.reduceat(yc, cut, axis=1, dtype=np.int64)
                se = np.add.reduceat(ec, cut, axis=1, dtype=np.float64)
                ell[s:t, dst] += sy @ logm
                z[s:t, dst] += se @ m
    z[:, 0] = 1.0
    for j in range(1, z.shape[1]):
        np.divide(z[:, j], mass, out=z[:, j], where=mass > 0)
        z[mass == 0, j] = 1.0
        ell[:, j] -= total * np.log(z[:, j])
        if tempered:
            ell[:, j] /= 1 + total / 500.0
    return ell, z, total


def add_prior(ell, k):
    if k:
        ell[:, 0] += math.log(0.5)
        ell[:, 1:] += math.log(0.5 / (3*k))
    return ell


def probs(logits):
    logq = logits - logsumexp(logits, axis=1, keepdims=True)
    out = np.exp(np.maximum(logq, -700))
    out /= out.sum(axis=1, keepdims=True)
    return out


def collapse(q):
    return np.column_stack((q[:, 0], q[:, 1:].reshape(len(q), (q.shape[1]-1)//3, 3).sum(axis=2)))


def hard(q):
    if q.shape[1] == 1:
        return np.full(len(q), -1, dtype=np.int32)
    states = q[:, 1:].reshape(len(q), -1, 3)
    p = states.sum(axis=2)
    label = np.argmax(p, axis=1).astype(np.int32)
    rr = np.arange(len(q))
    mass = p[rr, label]
    label[(mass < 0.70) | ((states[rr, label] @ DIL) < 0.60 * mass)] = -1
    return label


def penalty(r, support, breaks):
    total = 0.0
    for x in r:
        cuts = support[1:] & support[:-1] & ~breaks[1:] & (x[1:] != x[:-1])
        start = support.copy()
        start[1:] &= ~support[:-1] | breaks[1:] | cuts
        val = x[start]
        total += 4 * int(cuts.sum()) + 2 * np.sum(val - 1 - np.log(val))
    return total


def free_energy(q, score, graph, pen):
    val = np.einsum('ij,ij->', q, score) - np.sum(xlogy(q, q)) - pen
    if graph.matrix.nnz:
        cq = collapse(q)
        val += 0.25 * np.einsum('ij,ij->', cq, graph.matrix @ cq)
    return float(val)


def update_q(q, score, graph, pen, old):
    logits = score.copy()
    if graph.matrix.nnz:
        message = 0.5 * (graph.matrix @ collapse(q))
        logits[:, 0] += message[:, 0]
        logits[:, 1:].reshape(len(q), message.shape[1]-1, 3)[:] += message[:, 1:, None]
    propose = probs(logits)
    del logits
    for alpha in (1, 0.5, 0.25):
        trial = propose if alpha == 1 else q + alpha*(propose-q)
        val = free_energy(trial, score, graph, pen)
        if val >= old:
            return trial, val
    return q, old


def pools(dom, r, q, z):
    k, b = r.shape
    u, v = np.zeros_like(r), np.zeros_like(r)
    if not k:
        return u, v
    wy = q[:, 1:] / (1 + dom.depth[:, None]/500.0)
    wv = (wy / z[:, 1:]).reshape(len(q), k, 3)
    wv *= DIL
    wv = wv.reshape(len(q), 3*k)
    for lo, hi in blocks(b, COLS):
        uy, vv = np.zeros((3*k, hi-lo)), np.zeros((3*k, hi-lo))
        for s, t in blocks(len(dom.rows), ROWS):
            rr = dom.rows[s:t]
            uy += wy[s:t].T @ take(dom.y, rr, lo, hi)
            vv += wv[s:t].T @ take(dom.e, rr, lo, hi)
        dosage = r[:, None, lo:hi]*DIL[None, :, None]
        alloc = dosage / (1-DIL[None, :, None]+dosage)
        u[:, lo:hi] = np.sum(uy.reshape(k, 3, -1)*alloc, axis=1)
        v[:, lo:hi] = np.sum(vv.reshape(k, 3, -1), axis=1)
    return u, v


def runs_of(good, breaks):
    if not len(good):
        return []
    start = good.copy()
    stop = good.copy()
    start[1:] &= ~good[:-1] | breaks[1:]
    stop[:-1] &= ~good[1:] | breaks[1:]
    return list(zip(np.flatnonzero(start), 1 + np.flatnonzero(stop)))


def segment(u, v, genome):
    r = np.ones_like(u)
    runs = runs_of(v > 0, genome.breaks)
    pu, pv = np.r_[0, np.cumsum(u)], np.r_[0, np.cumsum(v)]
    heap = []

    def opt(lo, hi):
        yy, ee = pu[hi]-pu[lo]+2, pv[hi]-pv[lo]+2
        rr = np.clip(yy/ee, 0.25, 4)
        return rr, yy*np.log(rr) - ee*rr + 2

    def enter(lo, hi):
        rr, value = opt(lo, hi)
        r[lo:hi] = rr
        cut = np.arange(lo+1, hi)
        if len(cut):
            gain = opt(lo, cut)[1] + opt(cut, hi)[1] - value - 4
            j = np.argmax(gain)
            if gain[j] > 0:
                heapq.heappush(heap, (-float(gain[j]), int(cut[j]), lo, hi))

    for lo, hi in runs:
        enter(lo, hi)
    for _ in range(32):
        if not heap:
            break
        _, mid, lo, hi = heapq.heappop(heap)
        enter(lo, mid)
        enter(mid, hi)
    return r


def event(x, support, genome):
    a, b = x[:-1], x[1:]
    adj = support[:-1] & support[1:] & ~genome.breaks[1:]
    return bool(np.any(adj & (((a >= .20) & (b >= .20)) | ((a <= -.20) & (b <= -.20)))))


def simplify_one(dom, r, q, v):
    """Return (template array, remapped state probabilities); unchanged iff same K."""
    k = len(r)
    labels = hard(q)
    size = np.bincount(labels[labels >= 0], minlength=k)
    logs = np.log2(r)
    remove, target = -1, -1
    for i in range(k):
        for j in range(i+1, k):
            w = np.minimum(v[i], v[j])
            common = w > 0
            diff = logs[i]-logs[j]
            close = common.any() and (np.abs(diff) @ w) < .12*w.sum()
            if close or not event(diff, common, dom.genome):
                target, remove = (i, j) if size[i] >= size[j] else (j, i)
                break
        if remove >= 0:
            break
    if remove < 0:
        min_count = min(8, max(2, (len(labels)+99)//100))
        for j in range(k):
            if size[j] < min_count or not event(logs[j], v[j] > 0, dom.genome):
                remove = j
                break
    if remove < 0:
        return r, q
    retain = np.arange(k) != remove
    state = q[:, 1:].reshape(len(q), k, 3)
    remain = state[:, retain, :].copy()
    normal = q[:, 0].copy()
    if target < 0:
        normal += state[:, remove, :].sum(axis=1)
    else:
        remain[:, target - int(target > remove)] += state[:, remove, :]
    return r[retain], np.column_stack((normal, remain.reshape(len(q), 3*(k-1))))


@dataclass
class Fit:
    r: np.ndarray
    q: np.ndarray
    z: np.ndarray
    u: np.ndarray
    v: np.ndarray
    attempts: int = 0
    moved: int = 0


def score_full(dom, r):
    ll, z, _ = emissions(dom.y, dom.e, dom.rows, r, depth=dom.depth)
    return add_prior(ll, len(r)), z


def fixed_templates(dom, r, q):
    owner = np.argmax(collapse(q), axis=1)
    out = np.ones_like(r)
    for j in range(len(r)):
        rows = dom.rows[owner == j+1]
        for lo, hi in blocks(r.shape[1], COLS):
            e_sum = np.zeros(hi-lo)
            ed_sum = np.zeros(hi-lo)
            for s, t in blocks(len(rows), ROWS):
                e = take(dom.e, rows[s:t], lo, hi).astype(np.float64)
                d = take(dom.d, rows[s:t], lo, hi)
                d[~np.isfinite(d)] = 0
                e_sum += e.sum(axis=0)
                ed_sum += (e*d).sum(axis=0)
            np.divide(ed_sum, e_sum, out=out[j, lo:hi], where=e_sum>0)
    return np.clip(out, .25, 4)


def fit(dom, seed, cap, fixed=False, freeze=False):
    r = seed.copy()
    r[:, ~dom.support] = 1
    if not len(dom.rows):
        r = r[:0]
    score, z = score_full(dom, r)
    q = probs(score)
    if fixed and not freeze and len(r):
        r = fixed_templates(dom, r, q)
        score, z = score_full(dom, r)
        q = probs(score)
    pen = 0.0 if fixed else penalty(r, dom.support, dom.genome.breaks)
    obj = free_energy(q, score, dom.graph, pen)
    attempts = moved = 0
    for iteration in range(cap):
        if not len(r):
            break
        before = obj
        if not fixed:
            u, v = pools(dom, r, q, z)
            trial = np.stack([segment(uu, vv, dom.genome) for uu, vv in zip(u, v)])
            attempts += 1
            if not np.array_equal(trial, r):
                ss, zz = score_full(dom, trial)
                pp = penalty(trial, dom.support, dom.genome.breaks)
                obj_trial = free_energy(q, ss, dom.graph, pp)
                if obj_trial >= obj:
                    r, score, z, pen, obj = trial, ss, zz, pp, obj_trial
                    moved += 1
                del ss, zz
        q, obj = update_q(q, score, dom.graph, pen, obj)
        flat = obj - before <= 1e-6*len(q)
        if flat or iteration >= cap-2:
            _, v = pools(dom, r, q, z)
            rr, qq = simplify_one(dom, r, q, v)
            if len(rr) < len(r):
                r, q = rr, qq
                score, z = score_full(dom, r)
                pen = 0.0 if fixed else penalty(r, dom.support, dom.genome.breaks)
                obj = free_energy(q, score, dom.graph, pen)
                continue
        if flat:
            break
    # K changes are not within-fit monotonicity claims. Finish the posterior on
    # the retained K and remove any remaining unsupported groups without extra cuts.
    while True:
        q, obj = update_q(q, score, dom.graph, pen, obj)
        u, v = pools(dom, r, q, z)
        if not len(r):
            break
        rr, qq = simplify_one(dom, r, q, v)
        if len(rr) == len(r):
            break
        r = rr
        score, z = score_full(dom, r)
        q = probs(score)
        pen = 0.0 if fixed else penalty(r, dom.support, dom.genome.breaks)
        obj = free_energy(q, score, dom.graph, pen)
    return Fit(r, q, z, u, v, attempts, moved)


def proposals(dom, previous):
    # Proposal statistics use only local, active training rows; windows start at chr start.
    options = []
    ks = range(len(previous.r)) if previous is not None else (-1,)
    for k in ks:
        if k < 0:
            member = np.arange(len(dom.rows))
        else:
            part = previous.q[:, 1+3*k:4+3*k]
            mass = part.sum(axis=1)
            member = np.flatnonzero(mass >= .50)
            coeff = (part[member] / mass[member, None]) / previous.z[member, 1+3*k:4+3*k]
        if len(member) < 4:
            continue
        rows = dom.rows[member]
        for lo, hi, _ in dom.genome.windows:
            if hi-lo < 2:
                continue
            d = dom.d[rows, lo:hi]
            e = dom.e[rows, lo:hi]
            correction = None
            if k >= 0:
                m = 1-DIL + previous.r[k, lo:hi, None]*DIL
                correction = lambda ids: coeff[ids] @ m.T
            ids, values = window_values(d, e, 0, hi-lo, correction)
            if len(ids) < 4:
                continue
            for sign in (1, -1):
                x = np.sort(sign*values)
                q3 = (3*len(x)+3)//4 - 1
                rank = float(x[q3:].mean() - np.median(x))
                if rank > 0:
                    options.append((-rank, lo, k, -sign, hi))
    options.sort()
    for _, lo, k, neg_sign, hi in options[:2]:
        new = np.ones(dom.y.shape[1]) if k < 0 else previous.r[k].copy()
        new[lo:hi] = np.clip(new[lo:hi]*2**(-0.5*neg_sign), .25, 4)
        yield new[None, :] if k < 0 else np.vstack((previous.r, new))


@dataclass
class Score:
    mean: float
    spots: int
    directions: int


def heldout(y, qmass, rows, r, genome):
    if not len(rows):
        return Score(float('nan'), 0, 0)
    total = np.zeros(len(rows))
    dirs = np.zeros(len(rows), dtype=np.int64)
    for parity in (False, True):
        assign = np.flatnonzero(genome.parity == parity)
        test = np.flatnonzero(genome.parity != parity)
        # The posterior is completed using only the assignment-side gene-rate mass
        # and counts, before any score-side quantity is evaluated.
        ll, zz, a_depth = emissions(y, qmass, rows, r, bins=assign)
        del zz
        logq = add_prior(ll, len(r))
        logq -= logsumexp(logq, axis=1, keepdims=True)
        ll, zz, b_depth = emissions(y, qmass, rows, r, bins=test, tempered=False)
        del zz
        good = (a_depth > 0) & (b_depth > 0)
        total[good] += logsumexp((logq+ll)[good], axis=1) / b_depth[good]
        dirs[good] += 1
    ok = dirs > 0
    return Score(float(np.mean(total[ok]/dirs[ok])) if ok.any() else float('nan'),
                 int(ok.sum()), int(dirs.sum()))


def select(dom, qm, validation, fixed):
    seed = np.empty((0, dom.y.shape[1]), dtype=np.float64)
    null = heldout(dom.y, qm, validation, seed, dom.genome)
    best_score = null
    best = None
    for k in range(1, 5 if null.directions else 2):
        winner, win_score = None, best_score
        for start in proposals(dom, best):
            trial = fit(dom, start, 4, fixed=fixed)
            if len(trial.r) != k:
                continue
            val = heldout(dom.y, qm, validation, trial.r, dom.genome) if null.directions else null
            if null.directions:
                if not val.mean > best_score.mean + .005:
                    continue
                if winner is not None and not val.mean > win_score.mean:
                    continue
            elif winner is not None:
                continue
            winner, win_score = trial, val
        if winner is None:
            break
        best, best_score = winner, win_score
    return (best.r if best is not None else seed), best_score


def readout(dom, fit_result):
    p = dom.d
    r, q, z = fit_result.r, fit_result.q, fit_result.z
    for s, t in blocks(len(dom.rows), ROWS):
        rr = dom.rows[s:t]
        blend = .5*(1-q[s:t, 0])
        weight = q[s:t, 1:] / z[s:t, 1:]
        for lo, hi in blocks(p.shape[1], COLS):
            if not len(r):
                continue
            m = (1-DIL[None, :, None]+r[:, None, lo:hi]*DIL[None, :, None]).reshape(3*len(r), hi-lo)
            pred = q[s:t, 0, None] + weight @ m
            p[rr, lo:hi] = (1-blend[:, None])*p[rr, lo:hi] + blend[:, None]*pred
    # Snapshot P for all donors; out is disjoint until the simultaneous update ends.
    out = np.empty_like(p)
    graph = dom.graph.matrix
    local = np.full(len(p), -1, dtype=np.int64)
    local[dom.rows] = np.arange(len(dom.rows))
    selected = changed = eligible = 0
    absolute = 0.0
    for s, t in blocks(len(p), ROWS):
        iloc = local[s:t]
        active = np.flatnonzero(iloc >= 0)
        offset = graph.indptr[iloc[active]]
        degree = graph.indptr[iloc[active]+1]-offset
        for lo, hi in blocks(p.shape[1], COLS):
            source = p[s:t, lo:hi].astype(np.float64)
            logsource = np.log2(source)
            adjusted = source.copy()
            touched = np.zeros(source.shape, dtype=bool)
            for j in range(int(degree.max()) if len(degree) else 0):
                use = degree > j
                target = active[use]
                links = offset[use]+j
                donors = dom.rows[graph.indices[links]]
                vals = take(p, donors, lo, hi).astype(np.float64)
                valid = np.isfinite(vals) & np.isfinite(source[target])
                gate = np.exp(-2*np.abs(logsource[target]-np.log2(vals)))
                step = .25*graph.data[links, None]*gate*(vals-source[target])
                adjusted[target] += np.where(valid, step, 0.0)
                touched[target] |= valid
            before = np.clip(logsource, -2, 2).astype(np.float32)
            after = np.clip(np.log2(adjusted), -2, 2).astype(np.float32)
            out[s:t, lo:hi] = after
            delta = np.abs(after[touched].astype(np.float64)-before[touched])
            eligible += int(np.count_nonzero(dom.a[s:t, lo:hi]))
            selected += int(touched.sum())
            changed += int(np.count_nonzero(delta > 1e-6))
            absolute += float(delta.sum())
    diag('intervention', 4, selected=selected, eligible=eligible, changed=changed,
         threshold=1e-6, **({'mean_absolute_change': absolute/selected} if selected else {}))
    return out


def common_cells(r, v, genome):
    breaks = genome.breaks.copy()
    breaks[1:] |= np.any((r[:, 1:] != r[:, :-1]) | ((v[:, 1:] > 0) != (v[:, :-1] > 0)), axis=0)
    lo = np.flatnonzero(breaks)
    hi = np.r_[lo[1:], len(breaks)]
    chrom = (np.cumsum(genome.breaks)-1)[lo]
    return lo, hi, chrom


def historical(dom, model, original_ids, hard_labels, ref):
    nout = len(original_ids)
    result = np.full(nout, np.nan)
    if not nout or np.count_nonzero(ref.used) < 2:
        return result
    r, u, v = model.r[original_ids], model.u[original_ids], model.v[original_ids]
    lo, hi, chrom = common_cells(r, v, dom.genome)
    mask = np.zeros((nout, len(lo)), dtype=bool)
    center = np.zeros(mask.shape)
    var = np.ones(mask.shape)
    for j, raw_id in enumerate(original_ids):
        member = dom.rows[hard_labels == raw_id]
        match = (v[j] > 0) & (ref.expected > 0)
        hard_exposure = np.zeros(r.shape[1])
        for s, t in blocks(len(member), ROWS):
            for f, g in blocks(len(hard_exposure), COLS):
                hard_exposure[f:g] += take(dom.e, member[s:t], f, g).sum(axis=0, dtype=np.float64)
        ui, vi, ri, ei = (np.add.reduceat(np.where(match, x, 0), lo) for x in (u[j], v[j], ref.observed, hard_exposure))
        ok = (vi >= 10) & (ei > 0)
        if ok.sum() < 3 or len(np.unique(chrom[ok])) < 2:
            continue
        mask[j] = ok
        x = np.log2(r[j, lo[ok]])
        w = vi[ok]
        order = np.argsort(x, kind='stable')
        med = x[order[np.searchsorted(np.cumsum(w[order]), .5*w.sum(), side='left')]]
        center[j, ok] = x-med
        var[j, ok] = .12**2+(1/(1+ui[ok])+1/(1+vi[ok])+1/(1+ri[ok]))/LOG2**2
    kk = np.flatnonzero(mask.any(axis=1))
    k = len(kk)
    if not k:
        return result
    ids = mask[kk].any(axis=0)
    mask = mask[kk][:, ids]
    center, var = center[kk][:, ids], var[kk][:, ids]
    chrom = chrom[ids]
    lam = 1.0/np.bincount(chrom)[chrom]
    vstates = np.arange(9)
    ustates = np.arange(5)
    chisq = np.empty((k, 2))
    ll = np.zeros((k, 2, len(chrom), 9), dtype=np.float64)
    for j in range(k):
        obs = mask[j]
        best = math.inf
        for a in np.arange(1.5, 3.26, .25):
            scales = np.array([a, 2*a])
            pred = np.log2(np.maximum(vstates/scales[:, None], .125))
            residual = (center[j, obs, None]-pred[:, None, :])**2 / var[j, obs, None]
            sums = residual.min(axis=-1) @ lam[obs]
            if min(sums) < best:
                best = min(sums)
                chisq[j] = sums / lam[obs].sum()
                ll[j][:, obs, :] = -.5*residual
    configs = np.asarray(list(product((0, 1), repeat=k)), dtype=np.intp)
    p0 = np.full(len(configs), .5 if k == 1 else .25/max(1, len(configs)-2))
    p0[0] = .5
    p0[-1] = .5 if k == 1 else .25
    posteriors = []
    for beta in (1, 2):
        root = -beta*np.abs(ustates-2).astype(np.float64)
        root -= logsumexp(root)
        kernel = -beta*np.abs(vstates[None, None, :] - np.array([1, 2])[:, None, None]*ustates[None, :, None]).astype(np.float64)
        kernel -= logsumexp(kernel, axis=-1, keepdims=True)
        joint = np.zeros((len(configs), len(configs)))  # history, global scale vector
        for s, t in blocks(len(chrom), ROWS):
            trunk = np.zeros((*joint.shape, t-s, 5)) + root
            for j in range(k):
                terminal = logsumexp(ll[j, :, s:t, :][:, None, :, None, :] + kernel[None, :, None, :, :], axis=-1)
                terminal[:, :, ~mask[j, s:t], :] = 0.0
                trunk += terminal[configs[None, :, j], configs[:, None, j]]
            joint += logsumexp(trunk, axis=-1) @ lam[s:t]
        loghist = logsumexp(joint, axis=1)-math.log(len(configs))+np.log(p0)
        hist = np.exp(loghist-logsumexp(loghist))
        p = np.clip(hist @ configs, 0, 1)
        posteriors.append(np.sqrt(p)/(np.sqrt(p)+np.sqrt(1-p)))
    low, high = np.minimum(*posteriors), np.maximum(*posteriors)
    p = np.clip(.5, low, high)
    ambiguous = (chisq.max(axis=1) <= 1) & (np.abs(chisq[:, 0]-chisq[:, 1]) <= .25)
    p[ambiguous] = .5
    result[kk] = p
    return result


def predict(archive, mode='image', fixed=False, outer=False):
    spot_ids, sections = archive['spot_ids'], archive['section_ids']
    supplied = archive.get('reference_mask', np.zeros(len(spot_ids), dtype=bool))
    stable, validation, outer_mask = split_rows(spot_ids, sections, supplied, outer)
    train = ~(validation | outer_mask)
    genome = make_genome(archive['bin_chromosomes'])
    tiles = gene_tiles(archive['gene_to_bin'], archive['gene_ids'])
    counts, mask = archive['counts'], archive['count_mask']
    y, a, l, depth = aggregate(counts, mask, tiles, len(genome.breaks))
    qm, ref = calibrate(counts, mask, tiles, y, a, l, depth, supplied, train, genome, stable=stable)
    del counts, mask, tiles, l
    e = np.empty_like(qm)
    make_exposure(qm, depth, e)
    refs = np.flatnonzero(ref.used)
    for s, t in blocks(len(refs), ROWS):
        for lo, hi in blocks(y.shape[1], COLS):
            ref.expected[lo:hi] += take(e, refs[s:t], lo, hi).sum(axis=0, dtype=np.float64)
    d = ratios(y, e, a, genome)
    nonref = (depth > 0) & ~ref.used
    fit_rows = np.flatnonzero(train & nonref)
    graph = build_graph(archive, fit_rows, spot_ids, sections, mode)
    training = domain(y, e, a, d, fit_rows, genome, graph, depth)
    seed, score = select(training, qm, np.flatnonzero(validation), fixed)
    if outer:
        # Outer comparison has its own untouched rows and is not model selection.
        score = heldout(y, qm, np.flatnonzero(outer_mask), seed, genome)
    del training, graph, qm
    rows = np.flatnonzero(nonref & ~outer_mask)
    graph = build_graph(archive, rows, spot_ids, sections, mode, final=True)
    full = domain(y, e, a, d, rows, genome, graph, depth)
    model = fit(full, seed, 6, fixed=fixed, freeze=True)
    local_labels = hard(model.q)
    raw_labels = np.full(len(spot_ids), -1, dtype=np.int32)
    raw_labels[rows] = local_labels
    ids = np.array(list(dict.fromkeys(int(j) for j in raw_labels[stable] if j >= 0)), dtype=np.intp)
    labels = np.full(len(spot_ids), -1, dtype=np.int32)
    for k, j in enumerate(ids):
        labels[raw_labels == j] = k
    wgd = historical(full, model, ids, local_labels, ref)
    assigned = int(np.count_nonzero(labels >= 0))
    finite = int(np.count_nonzero(np.isfinite(wgd)))
    diag('intervention', 2, selected=assigned, eligible=len(rows), changed=assigned)
    diag('intervention', 3, selected=graph.image_edges, eligible=graph.edges,
         changed=graph.changed_edges, threshold=1e-6)
    diag('intervention', 5, selected=finite, eligible=len(ids), changed=finite)
    diag('branch_coverage', 6, selected=graph.patches, eligible=len(spot_ids))
    diag('intervention', 7, selected=model.moved, eligible=model.attempts, changed=model.moved)
    cna = readout(full, model)
    arrays = dict(relative_cna=cna, callable_mask=a, clone_labels=labels,
                  wgd_clone_ids=np.arange(len(ids), dtype=np.int32), wgd_score=wgd,
                  normal_reference_mask=ref.used)
    return arrays, score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--mode', choices=('image', 'space', 'rna', 'shuffled'), default='image')
    parser.add_argument('--fixed-cna', action='store_true', help='development fixed-template comparator')
    parser.add_argument('--outer-holdout', action='store_true', help='development outer spot split; no fit on outer rows')
    args = parser.parse_args()
    with np.load(args.input, allow_pickle=False) as arc:
        arrays, _ = predict(arc, mode=args.mode, fixed=args.fixed_cna, outer=args.outer_holdout)
    with open(args.output, 'wb') as output:
        np.savez_compressed(output, **arrays)


if __name__ == '__main__':
    main()
