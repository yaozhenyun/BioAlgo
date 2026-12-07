#!/usr/bin/env python3
"""Host-bin relative RNA CNA, alternating soft clones, and a common history head."""
import argparse
import json
import sys
import warnings
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits

R = 96
G = 192
LN2 = np.log(2.0)


def diag(stage, mechanism_id, **kw):
    record = dict(stage=stage, mechanism_id=mechanism_id)
    for k, v in kw.items():
        if v is not None and np.isfinite(v):
            record[k] = int(v) if isinstance(v, (int, np.integer)) else float(v)
    print('[bioalgo-diagnostic] ' + json.dumps(record, allow_nan=False), file=sys.stderr)


def chunks(rows, size=R):
    for i in range(0, len(rows), size):
        yield slice(i, min(len(rows), i + size)), rows[i:i + size]


def axis(x, n, name):
    if x.shape != (n,):
        raise ValueError(name + ' axis mismatch')
    return x


def boolean(x, shape, name):
    if x.shape != shape or x.dtype.kind != 'b':
        raise ValueError(name + ' must be boolean with host shape')
    return x


def positions(x, n, name):
    axis(x, n, name)
    if x.dtype.kind not in 'iuf' or not np.isfinite(x).all():
        raise ValueError('invalid ' + name)
    return x


def masked_median(x, axis):
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='All-NaN slice encountered')
        return np.nanmedian(x, axis=axis)


class Input:
    def __init__(self, z):
        x = z['counts']
        if x.ndim != 2 or x.dtype.kind not in 'iu':
            raise ValueError('counts must be a two-dimensional integer array')
        s, g = x.shape
        self.x, self.s, self.g = x, s, g
        self.mask = boolean(z['count_mask'], x.shape, 'count_mask')
        self.sup = boolean(z['reference_mask'], (s,), 'reference_mask')
        self.spot = axis(z['spot_ids'], s, 'spot_ids')
        self.section = axis(z['section_ids'], s, 'section_ids')
        ids = axis(z['gene_ids'], g, 'gene_ids')
        if any(v.dtype.kind not in 'SUiu' for v in (self.spot, self.section, ids)):
            raise ValueError('invalid opaque ID dtype')
        if len(np.unique(ids)) != g:
            raise ValueError('gene IDs must identify columns uniquely')
        ch = axis(z['chromosomes'], g, 'chromosomes').astype(str)
        gs = positions(z['starts'], g, 'starts')
        ge = positions(z['ends'], g, 'ends')
        bc = z['bin_chromosomes']
        if bc.ndim != 1:
            raise ValueError('invalid bin chromosome axis')
        self.b = b = len(bc)
        self.bc = bc.astype(str)
        bs = positions(z['bin_starts'], b, 'bin_starts')
        be = positions(z['bin_ends'], b, 'bin_ends')
        m = axis(z['gene_to_bin'], g, 'gene_to_bin')
        if m.dtype.kind not in 'iu' or np.any(m < 0) or np.any(m >= b):
            raise ValueError('gene_to_bin outside host bins')
        m = m.astype(np.intp, copy=False)
        if np.any(gs > ge) or np.any(bs > be) or np.any(ch != self.bc[m]):
            raise ValueError('invalid intervals or chromosome mapping')
        cut = np.flatnonzero(self.bc[1:] != self.bc[:-1]) + 1
        self.runs = [(int(a), int(c)) for a, c in zip(np.r_[0, cut], np.r_[cut, b]) if a < c]
        if any(np.any(bs[a+1:c] < bs[a:c-1]) for a, c in self.runs if c-a > 1):
            raise ValueError('host bin starts must be ordered within chromosomes')
        # Starts, not the prior bounding interval's end, establish adjacency.
        self.order = np.lexsort((ids, m))
        self.grouped = []
        for j in range(0, g, G):
            col = self.order[j:j+G]
            bm = m[col]
            cuts = np.r_[0, np.flatnonzero(bm[1:] != bm[:-1]) + 1]
            self.grouped.append((col, cuts, bm[cuts]))
        self.block = np.zeros(b, np.int8)
        self.adj = np.zeros(max(0, b-1), bool)
        offset = 0
        self.windows = []
        for a, c in self.runs:
            self.adj[a:c-1] = True
            stride = min(8, max(1, (c-a)//2))
            for j in range(a, c, stride):
                t = min(c, j+stride)
                self.block[j:t] = offset % 2
                self.windows.append((j, t, offset % 2))
                offset += 1
        self.rows = np.arange(s)
        self.row_order = np.argsort(self.spot, kind='stable')
        self.depth = np.zeros(s, np.float64)
        self.y = np.zeros((s, b), np.float32)
        self.assayed = np.zeros((s, b), np.uint32)
        for rs, rr in chunks(self.rows):
            cy = np.zeros((len(rr), b), np.float64)
            for col, cuts, bins in self.grouped:
                a = self.mask[np.ix_(rr, col)]
                raw = np.where(a, self.x[np.ix_(rr, col)], 0)
                if raw.dtype.kind == 'i' and np.any(raw < 0):
                    raise ValueError('negative assayed counts')
                cy[:, bins] += np.add.reduceat(raw, cuts, axis=1, dtype=np.float64)
                self.assayed[rs, bins] += np.add.reduceat(a, cuts, axis=1, dtype=np.uint32)
            self.y[rs] = cy
            self.depth[rs] = cy.sum(axis=1)
        self.xy = z.get('coordinates')
        if self.xy is not None and (self.xy.shape != (s, 2) or self.xy.dtype.kind not in 'iuf'):
            raise ValueError('invalid coordinates axis')
        self.spatial = boolean(z.get('spatial_valid_mask', np.ones(s, bool)), (s,), 'spatial_valid_mask')
        self.rgb = z.get('image_rgb')
        self.ixy = z.get('image_coordinates')
        self.imask = boolean(z.get('image_mask', np.zeros(s, bool)), (s,), 'image_mask')
        self.available = bool(boolean(z.get('image_available', np.array(False)), (), 'image_available'))
        if self.rgb is not None and (self.rgb.ndim != 3 or self.rgb.shape[2] != 3 or self.rgb.dtype != np.uint8):
            raise ValueError('invalid RGB image axis')
        if self.ixy is not None and (self.ixy.shape != (s, 2) or self.ixy.dtype.kind not in 'iuf'):
            raise ValueError('invalid image_coordinates axis')


def profile(d, rr, virtual=None):
    rr = rr[d.depth[rr] > 0]
    p = np.zeros(d.g, np.float64)
    known = np.zeros(d.g, bool)
    if len(rr):
        depth = d.depth[rr, None]
        for j in range(0, d.g, G):
            jj = slice(j, j+G)
            a = d.mask[rr, jj]
            x = d.x[rr, jj].astype(np.float64)
            x /= depth
            x[~a] = np.nan
            med = masked_median(x, 0)
            denom = a.sum(axis=0)
            avg = np.nansum(x, axis=0) / np.maximum(1, denom)
            p[jj] = np.where(np.isfinite(med) & (med > 0), med, avg)
        known = p > 0
    if virtual is None:
        positive = p[known]
        fallback = float(np.median(positive)) * 0.02 if positive.size else 1.0 / max(1, d.g)
    else:
        fallback = virtual
    return np.where(known, p, fallback), known


def mass(d, rr, p):
    m = np.empty((len(rr), d.b), np.float32)
    for sl, rows in chunks(rr):
        mb = np.zeros((len(rows), d.b), np.float64)
        for col, cuts, bins in d.grouped:
            a = d.mask[np.ix_(rows, col)]
            mb[:, bins] += np.add.reduceat(a * p[col], cuts, axis=1)
        m[sl] = mb
    return m


def history_domain(d, rr, known):
    # Only wholly anchored assayed bins enter the history exposure or numerator.
    good = d.assayed[rr] > 0
    for col, cuts, bins in d.grouped:
        bad = ~known[col]
        if bad.any():
            masked = d.mask[np.ix_(rr, col)] & bad
            good[:, bins] &= ~np.logical_or.reduceat(masked, cuts, axis=1)
    return good


def exposure(m, totals):
    denom = m.sum(axis=1, dtype=np.float64)
    return m * (totals / np.maximum(denom, 1e-35)).astype(np.float32)[:, None]


def residual(y, e, good):
    x = np.log2((y + 0.5) / (e + 0.5))
    ctr = masked_median(np.where(good, x, np.nan), 1)
    return np.where(good, x - np.nan_to_num(ctr)[:, None], 0.0).astype(np.float32)


def window_values(x, e, windows, phi=0.02):
    inv = np.where(e > 0, LN2**2 / (1 / np.maximum(e, 0.1) + phi), 0.0)
    a = np.r_[0, [v[1] for v in windows]]
    # Windows are a disjoint tiling in host order.
    wx = np.add.reduceat(x * inv, a[:-1], axis=1)
    wi = np.add.reduceat(inv, a[:-1], axis=1)
    return wx / np.maximum(wi, 1e-9), wi


def calibration_features(d, rr, m):
    n = len(rr)
    event = np.zeros((n, 2), np.float32)
    precision = np.zeros_like(event)
    discord = np.zeros(n, np.float32)
    for sl, rows in chunks(rr):
        e = exposure(m[sl], d.depth[rows])
        a = e > 0
        x = residual(d.y[rows], e, a)
        discord[sl] = np.nan_to_num(masked_median(np.where(a, abs(x), np.nan), 1), nan=np.inf)
        wx, wi = window_values(x, e, d.windows)
        for k in range(2):
            ids = [j for j, v in enumerate(d.windows) if v[2] == k and v[1]-v[0] >= 2]
            if ids:
                val = np.maximum(abs(wx[:, ids]) - 1.5 / np.sqrt(np.maximum(wi[:, ids], 1e-9)), 0)
                # A peak of signed, contiguous, uncertainty-adjusted windows.
                event[sl, k] = val.max(axis=1)
                precision[sl, k] = wi[:, ids].sum(axis=1)
    return event, precision, discord


@dataclass
class AnchorAudit:
    eligible: int = 0
    selected: int = 0
    changed: int = 0
    singleton_rows: int = 0

    def record(self, reduced, removed):
        self.eligible += 1
        self.selected += int(reduced)
        self.changed += int(removed > 0)
        self.singleton_rows += removed

    def report(self):
        # The maximum of the running tally is its terminal value.
        diag('intervention', 10, eligible=self.eligible, selected=self.selected,
             changed=self.changed, statistic_max=self.singleton_rows)


def anchor_features(d, rr, m, anchor_audit=None):
    """Score each block conditional on the frozen virtual profile and its own total."""
    event = np.zeros((len(rr), 2), np.float32)
    precision = np.zeros_like(event)
    assay_mass = np.zeros_like(event)
    reduced = False
    removed = 0
    for k in range(2):
        windows = [(lo, hi) for lo, hi, block in d.windows if block == k]
        multi = np.array([hi-lo >= 2 for lo, hi in windows], dtype=bool)
        if not multi.any():
            continue
        bins = np.unique(np.concatenate([np.arange(lo, hi) for lo, hi in windows]))
        local = [(int(np.searchsorted(bins, lo)), int(np.searchsorted(bins, hi)), k)
                 for lo, hi in windows]
        singleton = ~multi
        has_singleton = bool(singleton.any())
        for sl, rows in chunks(rr):
            bm = m[sl][:, bins]
            y = np.where(bm > 0, d.y[np.ix_(rows, bins)], 0)
            block_total = y.sum(axis=1, dtype=np.float64)
            e = exposure(bm, block_total)
            x = residual(y, e, e > 0)
            # reduceat needs the complete tiling, including the final tile.
            wx, wi = window_values(x, e, local)
            reduced = True
            if has_singleton:
                if anchor_audit is not None:
                    # The old tiling absorbed every singleton in this block.
                    removed += int(np.count_nonzero(wi[:, singleton] > 0))
                wx, wi = wx[:, multi], wi[:, multi]
            event[sl, k] = np.maximum(abs(wx) - 1.5 / np.sqrt(np.maximum(wi, 1e-9)), 0).max(axis=1)
            precision[sl, k] = wi.sum(axis=1)
            assay_mass[sl, k] = bm.sum(axis=1)
    if anchor_audit is not None:
        anchor_audit.record(reduced, removed)
    return event, precision, assay_mass


def anchor_groups(event, precision, assay_mass):
    empty = np.empty(0, dtype=int)
    nominations = []
    for k in range(2):
        # Neither nomination nor its eligibility uses the corroborating block.
        ok = np.flatnonzero(precision[:, k] > 20)
        if len(ok) < 12:
            return empty
        v = event[ok, k]
        low = ok[np.argsort(v, kind='stable')[:max(3, len(ok)//3)]]
        high = ok[(v >= np.quantile(v, .65)) & (v > event[low[-1], k])]
        if len(high) < 3:
            return empty
        nominations.append((low, high))

    verified = []
    for k, (low, high) in enumerate(nominations):
        other = 1-k
        low_test = low[precision[low, other] > 20]
        high_test = high[precision[high, other] > 20]
        if len(low_test) < max(3, .6*len(low)) or len(high_test) < max(3, .6*len(high)):
            return empty
        lm = np.median(assay_mass[low_test, other])
        hm = np.median(assay_mass[high_test, other])
        if min(lm, hm) < .85*max(lm, hm):
            return empty
        upper_low = np.quantile(event[low_test, other], .75)
        if upper_low > .10 or np.median(event[high_test, other]) - upper_low < .18:
            return empty
        verified.append(low_test)
    shared = np.intersect1d(verified[0], verified[1])
    if len(shared) < max(3, .6*max(len(low) for low, _ in nominations)):
        return empty
    return shared


def reference_noise(d, rr, fallback):
    noise = np.full(d.b, .12, np.float32)
    if len(rr) < 4:
        return noise
    held = rr[np.linspace(0, len(rr)-1, min(24, len(rr)), dtype=int)]
    xs, vs = [], []
    for k in range(2):
        test = held[k::2]
        train = rr[~np.isin(rr, test)]
        p, known = profile(d, train)
        m = mass(d, test, p)
        e = exposure(m, d.depth[test])
        ok = (e > 0) & history_domain(d, test, known)
        xs.append(np.where(ok, residual(d.y[test], e, ok), np.nan))
        vs.append(np.where(ok, 1.0 / (LN2**2 * np.maximum(e, .1)), np.nan))
    x = np.concatenate(xs, axis=0)
    ctr = masked_median(x, 0)
    sigma = 1.4826 * masked_median(abs(x - ctr), 0)
    count = masked_median(np.concatenate(vs, axis=0), 0)
    ok = (np.isfinite(x).sum(axis=0) >= 4) & np.isfinite(sigma) & np.isfinite(count)
    noise[ok] = np.sqrt(np.clip(sigma[ok]**2 - count[ok], .04**2, .5**2))
    return noise


@dataclass
class Calibration:
    p: np.ndarray
    known: np.ndarray
    used: np.ndarray
    noise: np.ndarray
    m: np.ndarray


def inferred_anchor_eligible(d, rows, positive):
    return len(positive) >= 8 and not d.sup[rows].any()


def calibrate(d, rr, report_anchor=False, anchor_audit=None):
    positive = rr[d.depth[rr] > 0]
    supplied = positive[d.sup[positive]]
    used = np.zeros(d.s, bool)
    virtual, _ = profile(d, positive)
    normal = np.empty(0, int)
    if len(supplied):
        normal = supplied
        if len(supplied) >= 5:
            p, _ = profile(d, supplied, virtual)
            mm = mass(d, supplied, p)
            ev, _, _ = calibration_features(d, supplied, mm)
            del mm
            v = ev.max(axis=1)
            med = np.median(v)
            mad = 1.4826 * np.median(abs(v-med))
            keep = v <= med + max(.16, 3*mad)
            if keep.sum() >= max(3, (len(supplied)+1)//2):
                normal = supplied[keep]
    elif inferred_anchor_eligible(d, rows, positive):
        mm = mass(d, positive, virtual)
        _, prec, dis = calibration_features(d, positive, mm)
        del mm
        ok = np.flatnonzero(np.isfinite(dis) & (prec.sum(axis=1) > 10))
        if len(ok) >= 8:
            rank = ok[np.argsort(dis[ok], kind='stable')]
            retain = rank[:max(6, len(rank)-len(rank)//4)]
            virtual, _ = profile(d, positive[retain])
        mm = mass(d, positive, virtual)
        ev, prec, assay_mass = anchor_features(d, positive, mm, anchor_audit)
        normal = positive[anchor_groups(ev, prec, assay_mass)]
        del mm
    if report_anchor:
        eligible = len(positive) if inferred_anchor_eligible(d, rows, positive) else 0
        adopted = len(normal) if eligible else 0
        diag('intervention', 9, eligible=eligible, selected=adopted, changed=adopted, threshold=.18)
    p, known = profile(d, normal, virtual)
    used[normal] = True
    noise = reference_noise(d, normal, virtual)
    return Calibration(p, known, used, noise, mass(d, rr, p))


def genomic_cna(d, cal):
    cna = np.zeros_like(d.y)
    call = np.zeros(d.y.shape, bool)
    own, neighbors = 0., 0
    for sl, rr in chunks(d.rows):
        y = d.y[sl]
        e = exposure(cal.m[sl], d.depth[sl])
        valid = (d.assayed[sl] > 0) & (d.depth[sl, None] > 0)
        x = residual(y, e, valid)
        v = (1 / np.maximum(e, .1) + .008)/LN2**2 + cal.noise**2
        # Triangular precision stencil with a capped neighbor/own ratio.
        w = 1 / v
        w *= valid
        num = w*x
        den = w.copy()
        pnum = w.copy()
        for step, taper in ((1, .65), (2, .32)):
            if d.b <= step:
                continue
            ok = valid[:, :-step] & valid[:, step:] & d.adj[:d.b-step]
            if step == 2:
                ok &= valid[:, 1:-1] & d.adj[1:]
            for left, right in ((slice(None, -step), slice(step, None)), (slice(step, None), slice(None, -step))):
                a = taper*np.minimum(w[:, right], 1.5*w[:, left])*ok
                den[:, left] += a
                num[:, left] += a*x[:, right]
                pnum[:, left] += a*a*v[:, right]
                neighbors += int(ok.sum())
        div = np.maximum(den, 1e-12)
        est = num/div
        # The extra center term prevents counting neighboring assay noise as fully independent.
        se = np.sqrt(pnum/div**2 + 0.25*cal.noise**2)
        cna[sl] = np.where(valid, np.sign(est)*np.maximum(abs(est)-1.10*se, 0), 0)
        call[sl] = valid
        own += float((w/div).sum(dtype=np.float64))
    diag('smoothing', 1, entries=int(call.sum()), mean_own_weight=own/max(1, call.sum()), half_window=2, tau=1.10)
    return cna, call


def segments(d, a, w, bg):
    slope = np.zeros(d.b, np.float32)
    parts = []
    # Greedy connected binary splitting using pooled count-unit SSE gains.
    for start, end in d.runs:
        ii = np.flatnonzero(w[start:end] > 1e-5)+start
        for run in np.split(ii, np.flatnonzero(np.diff(ii) != 1)+1):
            if not run.size:
                continue
            i, j = run[0], run[-1]+1
            pa = np.r_[0., np.cumsum(a[i:j], dtype=np.float64)]
            pw = np.r_[0., np.cumsum(w[i:j], dtype=np.float64)]
            todo = [(0, len(run), 0)]
            while todo:
                l, r, lev = todo.pop()
                aa, ww = pa[r]-pa[l], pw[r]-pw[l]
                if r-l >= 4 and lev < 4:
                    cross = np.arange(l+2, r-1)
                    la, lw = pa[cross]-pa[l], pw[cross]-pw[l]
                    ra, rw = aa-la, ww-lw
                    gains = la**2/np.maximum(lw, 1e-9)+ra**2/np.maximum(rw, 1e-9)-aa**2/ww
                    k = int(np.argmax(gains))
                    if gains[k] > 6.0*bg*np.log(2+r-l) and abs(la[k]/lw[k]-ra[k]/rw[k]) > .07:
                        mid = int(cross[k])
                        todo.extend(((mid, r, lev+1), (l, mid, lev+1)))
                        continue
                slope[i+l:i+r] = np.clip(aa/ww, -.82, 2.5)
                parts.append((int(i+l), int(i+r)))
    return slope, parts


@dataclass
class View:
    d: Input
    rows: np.ndarray
    m: np.ndarray
    noise: np.ndarray
    mi: object = None


@dataclass
class Fit:
    t: np.ndarray
    parts: list
    q: np.ndarray
    f: np.ndarray
    objective: float
    changed: int = 0
    entries: int = 0


def row_fit(y, e, t, noise, conditional=False):
    # Count-weighted, ridge-shrunk projection; the ridge fixes the weak dilution gauge.
    inv = 1 / (1 + e*(.008 + (LN2*noise)**2))
    w = e*inv
    diff = (y-e)*inv
    base = np.sum((y-e)**2 * inv / np.maximum(e, .1), axis=1)
    null = np.exp(-base.shape[0]*0.0)  # neutral prior does not depend on total read depth
    n, k = len(y), len(t)
    f = np.empty((n, k), np.float32)
    ll = np.empty_like(f)
    for j, delta in enumerate(t):
        if conditional:
            offset = (e @ delta)/np.maximum(e.sum(axis=1), 1e-9)
            tangent = delta - offset[:, None]
        else:
            tangent = delta
        u = np.sum(diff*tangent, axis=1)
        v = np.sum(w*tangent*tangent, axis=1)
        fj = np.clip((u + 7*.78)/(v + 7), 0, 1)
        if conditional:
            # Tangent coefficient is f/(1+f*offset) under block normalization.
            fj = np.clip(fj/np.maximum(1-fj*offset, .15), 0, 1)
            effective = fj / np.maximum(1 + fj*offset, .15)
        else:
            effective = fj
        f[:, j] = fj
        gain = 2*u*effective - v*effective**2
        # Propagate dilution uncertainty as evidence tempering and penalize weak purity estimates.
        trust = np.sqrt(v/(v+7))
        ll[:, j] = (gain*trust - 7*(fj-.78)**2)/6
    evidence = logsumexp(ll, axis=1)
    q = np.exp(ll-evidence[:, None]).astype(np.float32)
    return q, f, evidence - np.log(k*null)


def fit_rows(view, t):
    d = view.d
    n, k = len(view.rows), len(t)
    q, f = np.empty((n, k), np.float32), np.empty((n, k), np.float32)
    score = 0.
    for sl, rr in chunks(view.rows):
        e = exposure(view.m[sl], d.depth[rr])
        q[sl], f[sl], ll = row_fit(d.y[rr], e, t, view.noise)
        score += np.sum(ll, dtype=np.float64)
    return q, f, float(score)


def pooled(view, q, f, anchored=None):
    d = view.d
    k = q.shape[1]
    num = np.zeros((k, d.b), np.float64)
    info = np.zeros_like(num)
    bg, nn = 0., 0
    for sl, rr in chunks(view.rows):
        y = d.y[rr]
        m = view.m[sl] if view.mi is None else view.m[view.mi[sl]]
        if anchored is not None:
            ok = history_domain(d, rr, anchored)
            y = y*ok
            m = m*ok
            total = y.sum(axis=1, dtype=np.float64)
        else:
            total = d.depth[rr]
        e = exposure(m, total)
        a = q[sl]*f[sl]
        num += a.T @ (y-e)
        info += (a*f[sl]).T @ e
        bg += float(e.sum(dtype=np.float64))
        nn += int(np.count_nonzero(e))
    return num, info, 1.0 + .015*bg/max(1, nn)


def features(view):
    d = view.d
    # Two bounded RNA sketches: aggregate shape, and locally shifted signed windows.
    candidates = []
    for a, b in d.runs:
        step = max(2, min(10, (b-a+2)//3))
        for l in range(a, b, step):
            candidates.append((l, min(b, l+step)))
    nkeep = min(40, len(candidates))
    if not nkeep:
        return np.zeros((len(view.rows), 1), np.float32), np.zeros((len(view.rows), 1), np.float32)
    # Disjoint candidate windows. Screen across spots by uncertainty-adjusted energy.
    starts = np.array([j[0] for j in candidates])
    energy = np.zeros(len(candidates), np.float64)
    for sl, rr in chunks(view.rows):
        e = exposure(view.m[sl], d.depth[rr])
        y = d.y[rr]
        we = np.add.reduceat(e, starts, axis=1)
        wy = np.add.reduceat(y, starts, axis=1)
        r = (wy-we)/np.maximum(we, 1)
        energy += (np.clip(r, -1, 2)**2 * we/(we+25)).sum(axis=0)
    selected = np.argsort(-energy, kind='stable')[:nkeep]
    feats = np.empty((len(view.rows), nkeep), np.float32)
    for sl, rr in chunks(view.rows):
        e = exposure(view.m[sl], d.depth[rr])
        we = np.add.reduceat(e, starts, axis=1)[:, selected]
        wy = np.add.reduceat(d.y[rr], starts, axis=1)[:, selected]
        feats[sl] = np.clip((wy-we)/np.maximum(we, 1), -1, 2)*np.sqrt(we/(we+20))
    log = np.arcsinh(2*feats)
    return log, np.sign(feats)*np.maximum(abs(feats)-.09, 0)


def start_q(x, k, signed):
    n = len(x)
    if k == 1:
        return np.ones((n, 1), np.float32)
    if signed:
        spread = np.quantile(x, .9, axis=0)-np.quantile(x, .1, axis=0)
        v = x[:, int(np.argmax(spread))]
        p = np.argsort(v, kind='stable')
        centers = [x[p[int(.15*(n-1))]], x[p[int(.85*(n-1))]]]
    else:
        centers = [x[np.argmin(np.sum((x-np.median(x, axis=0))**2, axis=1))]]
    while len(centers) < k:
        ds = np.min(np.stack([np.mean((x-c)**2, axis=1) for c in centers], axis=1), axis=1)
        centers.append(x[int(np.argmax(ds))])
    c = np.array(centers)
    for _ in range(3):
        ds = np.maximum((x*x).sum(axis=1)[:, None]+(c*c).sum(axis=1)-2*(x@c.T), 0)/x.shape[1]
        ll = -ds/max(.003, .3*float(np.median(ds)))
        q = np.exp(ll-logsumexp(ll, axis=1)[:, None]).astype(np.float32)
        c = (q.T@x)/np.maximum(q.sum(axis=0)[:, None], 1e-6)
    return q


def refit_templates(view, q, f):
    num, info, bg = pooled(view, q, f)
    fits = [segments(view.d, a, w, bg) for a, w in zip(num, info)]
    return np.stack([v[0] for v in fits]), [v[1] for v in fits]


def retained(q, t):
    if len(t) == 1:
        return np.array([0])
    peak = np.argmax(q, axis=1)
    size = q.sum(axis=0)
    out = []
    for j in np.argsort(-size, kind='stable'):
        if size[j] < max(2., .025*len(q)) or np.count_nonzero((peak == j) & (q[:, j] > .46)) < 2:
            continue
        if all(np.sqrt(np.mean((t[j]-t[l])**2)) > .045 for l in out):
            out.append(j)
    return np.asarray(sorted(out) if out else [int(np.argmax(size))], dtype=int)


def paired_fit(view, x, k, signed, arms):
    q0 = start_q(x, k, signed)
    t0, p0 = refit_templates(view, q0, np.full(q0.shape, .78, np.float32))
    q, f, score = fit_rows(view, t0)
    keep = retained(q, t0)
    if len(keep) < len(t0):
        t0 = t0[keep]
        p0 = [p0[j] for j in keep]
        q, f, score = fit_rows(view, t0)
    initial = Fit(t0, p0, q, f, score)
    fixed = initial if 'fixed' in arms else None
    refit = None
    if 'refit' in arms:
        best, current = initial, initial
        for _ in range(6):
            t, parts = refit_templates(view, current.q, current.f)
            q, f, score = fit_rows(view, t)
            keep = retained(q, t)
            if len(keep) < len(t):
                t, parts = t[keep], [parts[j] for j in keep]
                q, f, score = fit_rows(view, t)
            stable = t.shape == current.t.shape and np.max(abs(t-current.t), initial=0) < .008
            current = Fit(t, parts, q, f, score)
            if score - 3*len(t) > best.objective - 3*len(best.t) + .001:
                best = current
            if stable:
                break
        # Compare same starting IDs, or count deleted/still-exchanged templates as changes.
        n = min(len(t0), len(best.t))
        changed = int(np.count_nonzero(abs(best.t[:n]-t0[:n]) > .008)) + abs(len(t0)-len(best.t))*view.d.b
        refit = Fit(best.t, best.parts, best.q, best.f, best.objective, changed, max(len(t0), len(best.t))*view.d.b)
    return refit, fixed


def fit_grid(view, wanted, arms):
    # Keys are requested (K,start); returned pairs always order refit, fixed.
    if not wanted or len(view.rows) == 0:
        return
    xs = features(view)
    for k in wanted:
        if k > 1 and len(view.rows) < max(6, 3*k):
            continue
        for s in range(2):
            yield (k, s), paired_fit(view, xs[s], k, bool(s), arms)


def conditional_assign(y_a, m_a, templates, noise_a):
    # These arguments contain no scoring-block data, including no scoring exposure.
    e = exposure(m_a, y_a.sum(axis=1, dtype=np.float64))
    q, f, _ = row_fit(y_a, e, templates, noise_a, conditional=True)
    return q, f


def predict_block(m, templates, q, f):
    prob = np.zeros_like(m)
    for j, t in enumerate(templates):
        v = m*(1+f[:, j, None]*t)
        den = v.sum(axis=1, dtype=np.float64)
        prob += q[:, j, None]*v/np.maximum(den[:, None], 1e-35)
    return prob


def score_deviance(y, prob):
    total = y.sum(axis=1, dtype=np.float64)
    mu = total[:, None]*prob
    ratio = np.maximum(y, 1e-30)/np.maximum(mu, 1e-30)
    return 2*np.sum(y*np.log(ratio), axis=1, dtype=np.float64)


def score_pair(d, held, m, domain, noise, pair):
    fr, ff = pair
    if fr is None or ff is None:
        raise ValueError('the comparison requires both fitted paths')
    cols = [np.flatnonzero(domain & (d.block == z)) for z in range(2)]
    n = 0
    sums = np.zeros(3, np.float64)
    # Keep direction-specific assignment independent even of the other block's positive-total guard.
    for sl, rr in chunks(held):
        counts = [d.y[np.ix_(rr, cb)] for cb in cols]
        mm = [m[sl][:, cb] for cb in cols]
        for a in (0, 1):
            b = 1-a
            ia = np.flatnonzero((counts[a].sum(axis=1) > 0) & (mm[a].sum(axis=1) > 0))
            if not len(ia):
                continue
            pr = []
            for fit in (fr, ff):
                q, f = conditional_assign(counts[a][ia], mm[a][ia], fit.t[:, cols[a]], noise[cols[a]])
                pr.append(predict_block(mm[b][ia], fit.t[:, cols[b]], q, f))
            mb = mm[b][ia]
            pr.append(mb/np.maximum(mb.sum(axis=1, keepdims=True), 1e-35))
            yy = counts[b][ia]
            ok = yy.sum(axis=1) > 0
            for pb in pr:
                ok &= pb.sum(axis=1) > 0
            n += int(ok.sum())
            for j, pb in enumerate(pr):
                sums[j] += score_deviance(yy[ok], pb[ok]).sum()
    return n, sums


def support_count(d, held, m, domain):
    n = 0
    for sl, rr in chunks(held):
        ok = np.ones(len(rr), bool)
        for a in (0, 1):
            cb = np.flatnonzero(domain & (d.block == a))
            ok &= (d.y[np.ix_(rr, cb)].sum(axis=1) > 0) & (m[sl][:, cb].sum(axis=1) > 0)
        n += 2*int(ok.sum())
    return n


def compare(d, anchor_audit=None):
    planned = 2*int((~d.sup).sum())
    supported = 0
    stats = {}
    valid_folds = 0
    for k in range(2):
        train = d.row_order[1-k::2]
        held = d.row_order[k::2]
        held = held[~d.sup[held]]
        if not len(train) or not len(held) or not d.b:
            continue
        cal = calibrate(d, train, anchor_audit=anchor_audit)
        use = (~cal.used[train]) & (~d.sup[train]) & (d.depth[train] > 0)
        if not use.any() or (d.sup.any() and not cal.used.any()):
            continue
        domain = np.zeros(d.b, np.float64)
        iz = np.flatnonzero(use)
        for _, ix in chunks(iz):
            domain += exposure(cal.m[ix], d.depth[train[ix]]).sum(axis=0, dtype=np.float64)
        domain = domain > 1
        if not all(np.any(domain & (d.block == a)) for a in (0, 1)):
            continue
        hm = mass(d, held, cal.p)
        n = support_count(d, held, hm, domain)
        supported += n
        if not n:
            continue
        valid_folds += 1
        view = View(d, train[use], cal.m[use], cal.noise)
        noise = cal.noise
        del cal
        for key, pair in fit_grid(view, range(1, 5), ('refit', 'fixed')):
            nn, loss = score_pair(d, held, hm, domain, noise, pair)
            if nn != n:
                raise ValueError('prediction changed the common assessment domain')
            a = stats.setdefault(key, [0, np.zeros(3, np.float64), 0, 0, 0])
            a[0] += nn
            a[1] += loss
            a[2] += pair[0].changed
            a[3] += pair[0].entries
            a[4] += 1
        del view, hm
    viable = [(key, v) for key, v in stats.items() if v[4] == valid_folds and v[0] > 0]
    if viable:
        # Matched complexity: choose K/start on the mean of the arms, before choosing an arm.
        key, a = min(viable, key=lambda kv: ((kv[1][1][0]+kv[1][1][1])/2/kv[1][0]+.20*kv[0][0], kv[0]))
        n, losses, changed, entries, _ = a
        margin = float((losses[1]-losses[0])/n)
        improvement = float((losses[2]-min(losses[:2]))/n)
        diag('intervention', 2, eligible=entries, selected=entries, changed=changed,
             mean_absolute_change=changed/max(1, entries))
        diag('intervention', 3, eligible=planned, selected=n, changed=0,
             statistic_min=(losses[2]-losses[1])/n, statistic_median=margin,
             statistic_max=(losses[2]-losses[0])/n, threshold=.08)
        diag('branch_coverage', 3, eligible=supported, selected=n)
        if improvement <= .20*key[0]:
            return 0, 0, 'fixed'
        return key[0], key[1], 'refit' if margin > .08 else 'fixed'
    diag('intervention', 2, eligible=0, selected=0, changed=0)
    diag('intervention', 3, eligible=planned, selected=0, changed=0)
    diag('branch_coverage', 3, eligible=supported, selected=0)
    # No compared domains: use only the null/one-clone production alternative.
    return 1, 1, 'refit'


def hard_readout(view, fit, labels):
    d = view.d
    pick = np.argmax(fit.q, axis=1)
    for sl, rr in chunks(view.rows):
        ix = np.arange(len(rr))
        k = pick[sl]
        e = exposure(view.m[sl], d.depth[rr])
        f = fit.f[sl][ix, k]
        t = fit.t[k]
        v = np.sum(e*t*t/(1+e*(.008+(LN2*view.noise)**2)), axis=1)
        a = np.sum((d.y[rr]-e)*t/(1+e*(.008+(LN2*view.noise)**2)), axis=1)
        gain = 2*f*a-f*f*v
        evidence = (gain > 5) & (f > .28) & (v > 5)
        p = fit.q[sl][ix, k]
        confident = p >= (.68 if len(fit.t) > 1 else .99)
        if len(fit.t) > 1:
            second = np.argsort(fit.q[sl], axis=1)[:, -2]
            alt = fit.t[second]*fit.f[sl][ix, second, None]
            primary = t*f[:, None]
            g = primary-alt
            iv = e/(1+e*(.008+(LN2*view.noise)**2))
            h = np.sum(iv*g*g, axis=1)
            proj = np.sum((d.y[rr]-e*(1+alt))*g/(1+e*(.008+(LN2*view.noise)**2)), axis=1)/np.maximum(h, 1e-9)
            confident &= (h >= 4) & (proj >= .72)
        labels[rr] = np.where(evidence & confident, k, -1)
    # An isolated hard spot is not a recovered tumor group.
    for k in np.unique(labels[labels >= 0]):
        if np.count_nonzero(labels == k) < 2:
            labels[labels == k] = -1


def history(view, cal, fit, ids):
    abstain = np.full(len(ids), np.nan, np.float32)
    if not len(ids) or not cal.used.any() or not cal.known.any():
        diag('branch_coverage', 5, eligible=0, selected=0)
        return abstain
    d = view.d
    a, w, bg = pooled(view, fit.q[:, ids], fit.f[:, ids], anchored=cal.known)
    # Common refinement of emitted templates; equal evidence for every history.
    breaks = {0, d.b}
    for k in ids:
        for l, r in fit.parts[k]:
            breaks.update((l, r))
    common = np.all(w >= 3., axis=0)
    breaks.update(np.flatnonzero(common[1:] != common[:-1])+1)
    cuts = sorted(breaks)
    fold, unc, lengths = [], [], []
    for l, r in zip(cuts[:-1], cuts[1:]):
        if not common[l]:
            continue
        ww = np.sum(w[:, l:r], axis=1)
        value = np.clip(np.sum(a[:, l:r], axis=1)/ww, -.82, 2.5)+1
        sigma = np.sqrt(bg/ww)/(LN2*value)
        sigma = np.hypot(sigma, max(.12, float(np.median(cal.noise[l:r]))))
        fold.append(np.log2(value))
        unc.append(sigma)
        lengths.append(r-l)
    diag('branch_coverage', 5, eligible=d.b, selected=int(common.sum()))
    if len(fold) < 2:
        return abstain
    x = np.stack(fold)
    se = np.stack(unc)
    length = np.asarray(lengths, float)
    for j in range(len(ids)):
        order = np.argsort(x[:, j], kind='stable')
        mid = np.searchsorted(np.cumsum(length[order]), length.sum()*.5)
        x[:, j] -= x[order[mid], j]
    if np.max(np.ptp(x, axis=0)) < .22:
        return abstain
    copies = np.arange(1, 10, dtype=float)
    switches = np.vstack((np.zeros(len(ids), bool), np.ones(len(ids), bool), np.eye(len(ids), dtype=bool)))
    if len(ids) == 1:
        switches = switches[:2]  # shared and branch-unique history are the same ancestry event
    scales = [2., 3., 4., 5., 6.]
    full = np.zeros((len(switches), len(scales)))
    evidence = np.zeros_like(full)
    root = .45*abs(copies-2)
    for j, scale in enumerate(scales):
        logp = -.5*((x[:, :, None]-np.log2(copies/scale))/se[:, :, None])**2
        for h, sw in enumerate(switches):
            shared = h == 1
            cost = np.broadcast_to(-root[None, :], (len(x), len(copies))).copy()
            witness = np.zeros_like(cost)
            for k, doubled in enumerate(sw):
                # For a shared event every branch starts at the very same doubled ancestor.
                start = copies*(2 if doubled else 1)
                step = abs(start[:, None]-copies[None, :])
                le = logp[:, k, None, :] - .45*step[None, :, :]
                # There need not be an endpoint above 9; a doubled ancestor may shed copies.
                endpoint = np.argmax(le, axis=2)
                witness += np.take_along_axis(np.broadcast_to(logp[:, k, None, :], le.shape), endpoint[:, :, None], axis=2)[:, :, 0]
                cost += logsumexp(le, axis=2)
            full[h, j] = np.sum(logsumexp(cost, axis=1)) - (1.1 if shared or sw.any() else 0.)
            lik = np.exp(cost-logsumexp(cost, axis=1)[:, None])
            evidence[h, j] = np.sum(lik*witness)
    result = abstain.copy()
    for k in range(len(ids)):
        doubled = switches[:, k]
        plus, minus = logsumexp(full[doubled]), logsumexp(full[~doubled])
        # Equal prior odds for the two ancestry classes; penalize events within that comparison.
        odds = plus-np.log(doubled.sum())-minus+np.log((~doubled).sum())
        ev = np.max(evidence[doubled])-np.max(evidence[~doubled])
        # Posterior path preference alone is not endpoint evidence for historical WGD.
        if abs(ev) < 1. or ev*odds <= 0 or abs(odds) < .65:
            result[k] = .5
        else:
            result[k] = 1/(1+np.exp(-np.clip(odds, -9., 9.)))
    return result


def patch_features(d, rows):
    out = np.zeros((len(rows), 16), np.float32)
    good = np.zeros(len(rows), bool)
    if not d.available or d.rgb is None or d.ixy is None or not d.rgb.size:
        return out, good
    h, w = d.rgb.shape[:2]
    for j, row in enumerate(rows):
        if not d.imask[row]:
            continue
        x, y = d.ixy[row]
        if not np.isfinite([x, y]).all() or not (0 <= x < w and 0 <= y < h):
            continue
        x, y = min(w-1, int(x+.5)), min(h-1, int(y+.5))
        vec = []
        for r in (7, 17):
            rgb = d.rgb[max(0, y-r):y+r+1, max(0, x-r):x+r+1]
            rgb = (rgb.astype(np.float32)+1.)/256.
            tissue = (rgb.mean(axis=2) < .93) & ((rgb.max(axis=2)-rgb.min(axis=2)) > .025)
            if tissue.sum() < max(10, .15*tissue.size):
                break
            od = -np.log(rgb)
            v = od[tissue]
            gray = od.mean(axis=2)
            mm = tissue[:, 1:] & tissue[:, :-1]
            grad = np.abs(np.diff(gray, axis=1))[mm]
            vec.extend((*np.mean(v, axis=0), *np.std(v, axis=0),
                        np.mean(v[:, 0]-.5*(v[:, 1]+v[:, 2])), float(np.mean(grad)) if len(grad) else 0.))
        if len(vec) == 16:
            good[j], out[j] = True, vec
    if good.any():
        med = np.median(out[good], axis=0)
        scale = 1.4826*np.median(abs(out[good]-med), axis=0)
        out[good] = (out[good]-med)/np.maximum(scale, .045)
    return out, good


def spatial_cna(d, cna, call):
    rna_rows = np.any(call, axis=1)
    if d.xy is None:
        diag('intervention', 6, eligible=0, selected=0, changed=0)
        diag('intervention', 7, eligible=0, selected=0, changed=0)
        return cna
    rows = d.row_order[(d.spatial & np.isfinite(d.xy).all(axis=1) & rna_rows)[d.row_order]]
    out = cna.copy()
    space_changed = image_changed = image_selected = image_eligible = linked = 0
    change = 0.
    weight_change = []
    if len(rows):
        for section in np.unique(d.section[rows]):
            rr = rows[d.section[rows] == section]
            xy = d.xy[rr].astype(np.float64)
            feat, valid = patch_features(d, rr)
            image_eligible += int(valid.sum())
            ux, inv = np.unique(xy, axis=0, return_inverse=True)
            groups = [[] for _ in ux]
            for i, g in enumerate(inv):
                if len(groups[g]) < 9:
                    groups[g].append(i)
            tree = cKDTree(ux)
            nk = min(9, len(ux))
            dists, idx = tree.query(ux, k=nk)
            dists = np.asarray(dists).reshape(len(ux), nk)
            idx = np.asarray(idx).reshape(len(ux), nk)
            spacing = max(1e-9, float(np.median(dists[:, 1]))) if nk > 1 else 1.
            for i, ix in enumerate(rr):
                g = inv[i]
                candidates = []
                for dist, other in sorted(zip(dists[g], idx[g])):
                    if dist <= 3*spacing:
                        for j in groups[other]:
                            if rr[j] != ix:
                                candidates.append((dist, j))
                candidates = candidates[:8]
                if not candidates:
                    continue
                adj = np.asarray([p[1] for p in candidates])
                base = np.exp(-.5*(np.asarray([p[0] for p in candidates])/spacing)**2)
                shared = call[rr[adj]] & call[ix]
                nshared = shared.sum(axis=1)
                dif = cna[rr[adj]]-cna[ix]
                mse = (np.minimum(dif*dif, 1)*shared).sum(axis=1)/np.maximum(nshared, 1)
                rna = np.exp(-mse/.075**2)*(nshared >= max(1, min(4, d.b)))
                base *= rna
                if base.sum() <= 1e-10:
                    continue
                linked += 1
                weighted = base.copy()
                eligible = valid[i] & valid[adj] & (base > 0)
                if eligible.any():
                    dist = np.mean((feat[adj[eligible]]-feat[i])**2, axis=1)
                    weighted[eligible] *= np.maximum(.08, np.exp(-.5*dist))
                    image_selected += 1
                    weight_change.append(float(.5*np.sum(abs(base/base.sum()-weighted/weighted.sum()))))
                lam = .22 * float(np.max(rna))
                def pull(w):
                    sw = w @ shared
                    return lam*(w @ (dif*shared))/np.maximum(sw, 1e-30)
                v0 = (cna[ix]+pull(base)).astype(np.float32)
                out[ix] = (cna[ix]+pull(weighted)).astype(np.float32)
                space_changed += int(np.any(v0 != cna[ix]))
                image_changed += int(np.any(out[ix] != v0))
                change += float(np.sum(abs(out[ix]-v0), dtype=np.float64))
    diag('intervention', 6, eligible=len(rows), selected=linked, changed=space_changed, threshold=.22)
    diag('intervention', 7, eligible=image_eligible, selected=image_selected, changed=image_changed,
         statistic_median=np.median(weight_change) if weight_change else None,
         mean_absolute_change=change/max(1, image_selected*d.b))
    return out


# Round-004 clone estimator. The seed's CNA and history heads remain separate.
DILUTION = np.array([.35, .65, .95])
NEIGHBOR_LOG_WEIGHT = 2.0
MAX_EVENTS = 12
SOFT_CHANGE = .001


@dataclass
class CountView:
    d: Input
    rows: np.ndarray
    m: np.ndarray
    mi: np.ndarray

    def batch(self, sl, bins=None):
        rr, ii = self.rows[sl], self.mi[sl]
        if bins is None:
            m, y = self.m[ii], self.d.y[rr]
        else:
            m = self.m[np.ix_(ii, bins)]
            y = self.d.y[np.ix_(rr, bins)]
        return m, np.where(m > 0, y, 0.)


def molecular_rows(v, bins=None):
    ok = np.zeros(len(v.rows), bool)
    for sl, _ in chunks(v.rows):
        m, y = v.batch(sl, bins)
        ok[sl] = (m.sum(axis=1, dtype=np.float64) > 0) & (y.sum(axis=1, dtype=np.float64) > 0)
    return ok


def local_graph(v, valid, mode):
    """Six exact nearest other eligible rows by (distance, stable row rank)."""
    d, rr = v.d, v.rows
    adj = np.full((len(rr), 6), -1, np.intp)
    if mode == 'rna' or d.xy is None:
        return adj
    xy = d.xy[rr].astype(np.float64)
    good = np.flatnonzero(valid & d.spatial[rr] & np.isfinite(xy).all(axis=1))
    for section in np.unique(d.section[rr[good]]):
        take = good[d.section[rr[good]] == section]
        if len(take) < 2:
            continue
        coords = xy[take].copy()
        if mode == 'shuffled':
            coords = coords[np.random.default_rng(7241).permutation(len(coords))]
        # Common rescaling protects the distance calculation, preserving order.
        coords /= max(1., float(np.max(abs(coords))) / 1e50)
        ux, inv = np.unique(coords, axis=0, return_inverse=True)
        groups = [[] for _ in ux]
        for i, g in zip(take, inv):
            if len(groups[g]) < 7:
                groups[g].append(i)
        tree = cKDTree(ux)
        nk = min(7, len(ux))
        ds, ix = tree.query(ux, k=nk)
        ds, ix = ds.reshape(-1, nk), ix.reshape(-1, nk)
        neighbors = []
        for j, here in enumerate(ux):
            if len(groups[j]) >= 7:
                neighbors.append(groups[j])
                continue
            # Query all distinct coordinates tied with the cutoff, but never
            # expand an unbounded number of coincident observations.
            counts = np.cumsum([len(groups[g]) for g in ix[j]])
            stop = min(nk-1, int(np.searchsorted(counts, 7)))
            near = tree.query_ball_point(here, ds[j, stop] + 1e-12*max(1e-100, ds[j, stop]))
            dst = np.linalg.norm(ux[near]-here, axis=1)
            rank = sorted((float(dist), i) for dist, g in zip(dst, near) for i in groups[g])
            neighbors.append([i for _, i in rank[:7]])
        for i, g in zip(take, inv):
            keep = [j for j in neighbors[g] if j != i][:6]
            adj[i, :len(keep)] = keep
    return adj


def graph_update(logp, prev, adj, strength, audit=False):
    has = adj >= 0
    n = has.sum(axis=1)
    term = np.zeros_like(logp)
    if strength:
        for j in range(adj.shape[1]):
            valid = has[:, j]
            term[valid] += prev[adj[valid, j]]
        linked = n > 0
        term[linked] = strength*(term[linked]/n[linked, None] - 1./logp.shape[1])
    z = logp + term
    q = np.exp(z - logsumexp(z, axis=1)[:, None])
    delta = np.empty(0)
    if audit and np.any(n > 0):
        raw = logp[n > 0]
        zero = np.exp(raw-logsumexp(raw, axis=1)[:, None])
        delta = np.max(abs(q[n > 0]-zero), axis=1)
    return q, term, delta


def ratio_sketch(v):
    d = v.d
    starts = np.array([j for l, r in d.runs for j in range(l, r, max(2, min(10, (r-l+2)//3)))])
    if not len(starts):
        return (np.zeros((len(v.rows), 1), np.float32),)*2
    energy = np.zeros(len(starts))
    for sl, _ in chunks(v.rows):
        m, y = v.batch(sl)
        e = exposure(m, y.sum(axis=1, dtype=np.float64))
        we = np.add.reduceat(e, starts, axis=1)
        wy = np.add.reduceat(y, starts, axis=1)
        r = np.clip((wy-we)/np.maximum(we, 1.), -1., 2.)
        energy += ((r*r)*we/(we+25.)).sum(axis=0)
    keep = np.argsort(-energy, kind='stable')[:40]
    x = np.empty((len(v.rows), len(keep)), np.float32)
    for sl, _ in chunks(v.rows):
        m, y = v.batch(sl)
        ms = np.add.reduceat(m, starts, axis=1)[:, keep]
        ys = np.add.reduceat(y, starts, axis=1)[:, keep]
        es = ms * (y.sum(axis=1, dtype=np.float64)/np.maximum(m.sum(axis=1, dtype=np.float64), 1e-30))[:, None]
        x[sl] = np.clip((ys-es)/np.maximum(es, 1.), -1., 2.)*np.sqrt(es/(es+20.))
    return np.arcsinh(2*x), np.sign(x)*np.maximum(abs(x)-.09, 0.)


def event_candidates(d, yy, ee, dilution):
    """Find bounded disjoint signed candidates on supported ordered bins."""
    supported = ee >= 1.
    contrast = np.log2((yy+.5)/(ee+.5))
    weight = np.where(supported, np.minimum(ee, 250.), 0.)
    bounds = []
    for start, end in d.runs:
        ii = np.flatnonzero(supported[start:end])+start
        for run in np.split(ii, np.flatnonzero(np.diff(ii) != 1)+1):
            if not len(run):
                continue
            i, j = int(run[0]), int(run[-1])+1
            pw = np.r_[0., np.cumsum(weight[i:j])]
            px = np.r_[0., np.cumsum((weight*contrast)[i:j])]
            todo = [(0, j-i, 0)]
            while todo:
                l, r, dep = todo.pop()
                w, x = pw[r]-pw[l], px[r]-px[l]
                if r-l >= 4 and dep < 4:
                    s = np.arange(l+2, r-1)
                    wl, xl = pw[s]-pw[l], px[s]-px[l]
                    wr, xr = w-wl, x-xl
                    gains = xl**2/wl + xr**2/wr - x*x/w
                    u = int(np.argmax(gains))
                    if gains[u] > 5.*np.log(2+r-l) and abs(xl[u]/wl[u]-xr[u]/wr[u]) >= .14:
                        cut = int(s[u])
                        todo.extend(((cut, r, dep+1), (l, cut, dep+1)))
                        continue
                lo, hi = i+l, i+r
                yc, ec = yy[lo:hi].sum(), ee[lo:hi].sum()
                z = np.log2((yc+.5)/(ec+.5))
                se = np.sqrt(1/(yc+.5)+1/(ec+.5))/LN2
                sigma = np.hypot(se, .08)
                if ec >= 10. and abs(z) >= .13 and abs(z) >= 2.*sigma:
                    t = np.clip(np.log2(max(.25, 1.+(np.exp2(z)-1.)/dilution)), -2., 2.)
                    bounds.append((abs(z)/sigma, lo, hi, float(t)))
    best = sorted(bounds, key=lambda a: (-a[0], a[1], a[2]))[:MAX_EVENTS]
    # Retain a positive-exposure neutral complement as the compositional anchor.
    while best and ee.sum()-sum(ee[l:r].sum() for _, l, r, _ in best) <= 1.:
        best.pop()
    return sorted((l, r, t) for _, l, r, t in best), supported


def interval_counts(v, bins, parts):
    """S x (events+neutral); intervals are in host order, not physical extents."""
    n, p = len(v.rows), len(parts)
    yy, mm = np.zeros((n, p+1)), np.zeros((n, p+1))
    edges = [(int(np.searchsorted(bins, l)), int(np.searchsorted(bins, r))) for l, r in parts]
    for sl, _ in chunks(v.rows):
        m, y = v.batch(sl, bins)
        yy[sl, -1], mm[sl, -1] = y.sum(axis=1, dtype=np.float64), m.sum(axis=1, dtype=np.float64)
        for j, (l, r) in enumerate(edges):
            yy[sl, j] = y[:, l:r].sum(axis=1, dtype=np.float64)
            mm[sl, j] = m[:, l:r].sum(axis=1, dtype=np.float64)
        yy[sl, -1] = np.maximum(yy[sl, -1]-yy[sl, :-1].sum(axis=1), 0.)
        mm[sl, -1] = np.maximum(mm[sl, -1]-mm[sl, :-1].sum(axis=1), 0.)
    return yy, mm


def multipliers(t):
    return 1.+DILUTION[:, None]*np.expm1(LN2*t[None, :])


def nodes(yy, mm, t):
    u = multipliers(t)
    n, m0 = yy.sum(axis=1), mm.sum(axis=1)
    z = mm[:, :-1] @ u.T + mm[:, -1, None]
    return yy[:, :-1] @ np.log(u).T - n[:, None]*np.log(np.maximum(z, 1e-300)/np.maximum(m0[:, None], 1e-300))


def optimize_events(yy, mm, initial, w):
    from scipy.optimize import minimize

    tot = yy.sum(axis=1)
    base = mm.sum(axis=1)
    counts = w.T @ yy[:, :-1]
    wn = w*tot[:, None]
    def loss(t):
        u = multipliers(t)
        norm = mm[:, :-1] @ u.T + mm[:, -1, None]
        norm = np.maximum(norm, 1e-300)
        rel = np.log(norm/np.maximum(base[:, None], 1e-300))
        du = LN2*DILUTION[:, None]*np.exp2(t)[None, :]
        val = np.sum(wn*rel)-np.sum(counts*np.log(u))+.5*np.dot(t, t)
        grad = np.sum(du*((wn/norm).T @ mm[:, :-1]-counts/u), axis=0)+t
        return val, grad

    bounds = [(.015, 2.) if t > 0 else (-2., -.015) for t in initial]
    initial = np.clip(initial, [a for a, _ in bounds], [b for _, b in bounds])
    fit = minimize(loss, initial, jac=True, bounds=bounds, method='L-BFGS-B',
                   options={'maxiter': 7, 'maxfun': 14, 'maxls': 5, 'ftol': 1e-7})
    base_loss = loss(initial)[0]
    return fit.x if np.isfinite(fit.fun) and fit.fun <= base_loss else initial


def reestimate(v, bins, q, dilution_post):
    d = v.d
    k = q.shape[1]-1
    a, e = np.zeros((k, d.b)), np.zeros((k, d.b))
    for sl, _ in chunks(v.rows):
        m, y = v.batch(sl)
        ex = exposure(m, y.sum(axis=1, dtype=np.float64))
        a += q[sl, 1:].T @ y
        e += q[sl, 1:].T @ ex
    mean_dil = np.einsum('skd,d,sk->k', dilution_post, DILUTION, q[:, 1:])/np.maximum(q[:, 1:].sum(axis=0), 1e-12)
    templates = []
    support = e >= 1.
    ll = np.zeros((len(v.rows), k+1))
    post = np.empty((len(v.rows), k, len(DILUTION)))
    for j in range(k):
        cand, support[j] = event_candidates(d, a[j], e[j], mean_dil[j])
        if not cand:
            return None
        parts = [(l, r) for l, r, t in cand]
        yy, mm = interval_counts(v, bins, parts)
        t = optimize_events(yy, mm, np.array([t for _, _, t in cand]), q[:, j+1, None]*dilution_post[:, j, :])
        templates.append((parts, t))
        s = nodes(yy, mm, t)
        z = logsumexp(s, axis=1)
        ll[:, j+1] = z-np.log(len(DILUTION))
        post[:, j, :] = np.exp(s-z[:, None])
    return templates, support, ll, post


def molecular(v, bins, templates):
    ll = np.zeros((len(v.rows), len(templates)+1))
    post = np.empty((len(v.rows), len(templates), len(DILUTION)))
    for j, (parts, t) in enumerate(templates):
        yy, mm = interval_counts(v, bins, parts)
        s = nodes(yy, mm, t)
        z = logsumexp(s, axis=1)
        ll[:, j+1] = z - np.log(len(DILUTION))
        post[:, j, :] = np.exp(s-z[:, None])
    return ll, post


@dataclass
class CountFit:
    templates: list
    support: np.ndarray
    prior: np.ndarray
    ll: np.ndarray
    post: np.ndarray
    q: np.ndarray
    objective: float
    delta: np.ndarray


def best_count_fit(v, cfg, k, stats, audit=None):
    bins, sketches, adj, strength = cfg
    best = None
    if len(v.rows) < 3*k:
        return None
    for seed, x in enumerate(sketches):
        stats[0] += 1
        init = start_q(x, k, bool(seed))
        burden = np.sqrt(np.mean(x*x, axis=1))
        orient = np.quantile(burden, .55 if seed else .30)
        bg = np.where(burden > orient, .12, .42)
        q = np.column_stack((bg, (1.-bg[:, None])*init))
        post = np.full((len(q), k, len(DILUTION)), 1./len(DILUTION))
        retained_start = False
        for step in range(4):
            if np.any(q[:, 1:].sum(axis=0) < 2.):
                break
            fitted = reestimate(v, bins, q, post)
            if fitted is None:
                break
            templates, support, ll, post = fitted
            prior = (q.sum(axis=0)+2.)/(len(q)+2.*(k+1))
            lp = ll+np.log(prior)
            new, _, delta = graph_update(lp, q, adj, strength, audit is not None and strength > 0)
            if delta.size:
                audit.observe(v.rows[adj[:, 0] >= 0], delta)
            # Monitor a common snapshot functional with q on both graph axes.
            _, term, _ = graph_update(lp, new, adj, strength)
            obj = np.sum(new*(lp-np.log(np.maximum(new, 1e-300))+.5*term))
            obj -= sum(.5*np.dot(t, t)+3.*len(parts) for parts, t in templates)
            if np.all(new[:, 1:].sum(axis=0) >= 2.) and np.isfinite(obj):
                retained_start = True
                if best is None or obj > best.objective:
                    best = CountFit(templates, support, prior, ll, post, new, float(obj), delta)
            change = np.max(abs(new-q))
            q = new
            if change < .002:
                break
        stats[1] += int(retained_start)
    return best


class UpdateAudit:
    def __init__(self, n):
        self.value = np.full(n, -1.)

    def observe(self, rows, delta):
        fresh = self.value[rows] < 0
        self.value[rows[fresh]] = delta[fresh]

    def report(self):
        report_delta(10, self.value[self.value >= 0])


def report_delta(mechanism, delta):
    n = len(delta)
    diag('intervention', mechanism, eligible=n, selected=n, changed=int(np.count_nonzero(delta > SOFT_CHANGE)),
         threshold=SOFT_CHANGE, statistic_min=np.min(delta) if n else None,
         statistic_median=np.median(delta) if n else None, statistic_max=np.max(delta) if n else None,
         mean_absolute_change=np.mean(delta) if n else None)


def clone_view(d, rows, m, mi):
    v = CountView(d, rows, m, mi)
    take = molecular_rows(v)
    return CountView(d, rows[take], m, mi[take])


def fit_config(v, mode):
    return (np.arange(v.d.b), ratio_sketch(v), local_graph(v, np.ones(len(v.rows), bool), mode),
            0. if mode == 'rna' else NEIGHBOR_LOG_WEIGHT)


def held_assign(v, bins, train, adj, valid, strength, audit):
    ll, post = molecular(v, bins, train.templates)
    lp = ll + np.log(train.prior)
    q = np.exp(lp-logsumexp(lp, axis=1)[:, None])
    for _ in range(4):
        q, _, delta = graph_update(lp, q, adj, strength, audit is not None and strength > 0)
        if delta.size:
            audit.observe(v.rows[adj[:, 0] >= 0], delta)
    # Graphs exclude invalid assignment rows; such rows never enter scoring.
    return q[valid], post[valid]


def score_held(v, bins, train, q, post):
    """Conditional predictive log-score relative to the same null, in nats."""
    gain = 0.
    for sl, _ in chunks(v.rows):
        m, y = v.batch(sl, bins)
        total = m.sum(axis=1, dtype=np.float64)
        ratio = np.broadcast_to(q[sl, :1], y.shape).copy()
        for j, (parts, t) in enumerate(train.templates):
            u = np.ones((len(DILUTION), len(bins)))
            for (l, r), value in zip(parts, multipliers(t).T):
                a, b = np.searchsorted(bins, (l, r))
                u[:, a:b] = value[:, None]
            z = m @ u.T
            w = q[sl, j+1, None]*post[sl, j, :]*total[:, None]/np.maximum(z, 1e-300)
            ratio += w @ u
        gain += np.sum(y*np.log(np.maximum(ratio, 1e-300)), dtype=np.float64)
    return float(gain)


def pair_intervals(d, fit, j, k):
    """Training-defined signed hypotheses on common training assay support."""
    common = fit.support[j] & fit.support[k]
    t = np.zeros(d.b)
    cuts = {0, d.b}
    cuts.update(l for l, _ in d.runs)
    cuts.update(np.flatnonzero(common[1:] != common[:-1])+1)
    for idx, sign in ((j, 1), (k, -1)):
        parts, val = fit.templates[idx]
        for (l, r), x in zip(parts, val):
            t[l:r] += sign*x
            cuts.update((l, r))
    cuts = sorted(cuts)
    return [(l, r, np.sign(t[l])) for l, r in zip(cuts[:-1], cuts[1:])
            if common[l] and abs(t[l]) >= .18]


def witness_sums(v, bins, events, w):
    # One pair-refinement interval cache, shared by all of that pair's tests.
    intervals = [(l, r) for l, r, _ in events]
    yy, mm = interval_counts(v, bins, intervals)
    n, m = yy.sum(axis=1), mm.sum(axis=1)
    expected = mm[:, :-1]*(n/np.maximum(m, 1e-300))[:, None]
    usable = (expected >= 1.) & (m[:, None] > mm[:, :-1])
    shared = np.zeros(len(intervals), bool)
    # Require common bin coverage among the actual eligible witness members.
    for j, (a, b) in enumerate(np.searchsorted(bins, np.array(intervals))):
        if b <= a:
            continue
        cover = np.zeros((2, b-a), bool)
        for sl, _ in chunks(v.rows):
            ww = w[sl] * usable[sl, j, None]
            assay = v.m[np.ix_(v.mi[sl], bins[a:b])] > 0
            cover |= (ww.T @ assay) > 0
        shared[j] = cover.all()
    return yy, expected, usable, shared


def corroborated(v, bins, fit, q):
    k = len(fit.templates)
    outcome = np.zeros((k, k), bool)
    pick = np.argmax(q, axis=1)
    for j in range(k):
        for h in range(j+1, k):
            events = pair_intervals(v.d, fit, j, h)
            if not events:
                continue
            ww = q[:, [j+1, h+1]]
            member = (pick[:, None] == np.array([j+1, h+1])) & (ww >= .55)
            w = np.where(member, ww, 0.)
            if np.any(member.sum(axis=0) < 3):
                continue
            zcrit = max(2., np.sqrt(2.*np.log(20.*len(events)*k*(k-1)/2.)))
            yy, expected, usable, shared = witness_sums(v, bins, events, w)
            for i, (_, _, direction) in enumerate(events):
                weights = w * usable[:, i, None]
                if not shared[i] or np.any((weights > 0).sum(axis=0) < 3):
                    continue
                yc, ec = weights.T @ yy[:, i], weights.T @ expected[:, i]
                if np.any(ec < 10.):
                    continue
                z = np.log2((yc+.5)/(ec+.5))
                influence = weights * (yy[:, i, None]/(yc+.5) - expected[:, i, None]/(ec+.5))
                se = np.sqrt(np.sum(influence**2, axis=0) + 1/(yc+.5) + 1/(ec+.5))/LN2
                if direction*(z[0]-z[1]) > max(.12, zcrit*np.sqrt(np.dot(se, se)+.08**2)):
                    outcome[j, h] = True
                    break
    return outcome


def chromosome_blocks(d):
    # Assign entire chromosomes (even repeated runs) in first host occurrence order.
    side = {}
    for chrom in d.bc:
        if chrom not in side:
            side[chrom] = len(side) % 2
    block = np.array([side[c] for c in d.bc])
    return [np.flatnonzero(block == a) for a in (0, 1)]


def select_count_k(d, anchor_audit, mode, stats, audit):
    blocks = chromosome_blocks(d)
    scores = np.zeros(5)
    complete = np.ones(5, bool)
    corroboration = np.zeros(5, int)
    n_score = 0
    n_folds = 0
    if not all(len(b) for b in blocks):
        return 0, 0, 0, 0
    for parity in range(2):
        train = d.row_order[1-parity::2]
        test = d.row_order[parity::2]
        if not len(train) or not len(test):
            continue
        cal = calibrate(d, train, anchor_audit=anchor_audit)
        ti = np.flatnonzero(~cal.used[train] & ~d.sup[train] & (d.depth[train] > 0))
        tv = clone_view(d, train[ti], cal.m, ti)
        if not len(tv.rows) or (d.sup[train].any() and not cal.used[train].any()):
            continue
        held = CountView(d, test, mass(d, test, cal.p), np.arange(len(test)))
        # Graph sources use only their own assignment block. Supplied flags
        # and reciprocal support restrict scoring, not held-out assignment.
        ok = [molecular_rows(held, b) for b in blocks]
        both = ok[0] & ok[1] & ~d.sup[test]
        if not np.any(both):
            continue
        scoring = CountView(d, test[both], held.m, held.mi[both])
        adjs = [local_graph(held, a, mode) for a in ok]
        cfg = fit_config(tv, mode)
        n_folds += 1
        n_score += 2*int(both.sum())
        for k in range(1, 5):
            fit = best_count_fit(tv, cfg, k, stats, audit)
            if fit is None:
                complete[k] = False
                continue
            split = np.zeros((k, k), bool)
            for a in (0, 1):
                q, post = held_assign(held, blocks[a], fit, adjs[a], both, cfg[-1], audit)
                scores[k] += score_held(scoring, blocks[1-a], fit, q, post)
                if k > 1:
                    split |= corroborated(scoring, blocks[1-a], fit, q)
            corroboration[k] += int(np.count_nonzero(split) == k*(k-1)//2)
            del fit
        del scoring, held, tv, cal
    selected = 0
    attempted = adopted = 0
    if n_folds == 2:
        if complete[1] and scores[1] > .10*n_score:
            selected = 1
        for k in range(2, 5):
            if not complete[k]:
                continue
            attempted += 1
            # Conservative sibling rule: all pairs must pass in both folds.
            smaller = max(scores[j] for j in range(k) if complete[j])
            if selected and scores[k] > smaller+.10*n_score and corroboration[k] == n_folds:
                selected = k
                adopted += 1
    comparison_support = n_score if attempted else 0
    return selected, attempted, adopted, comparison_support


def count_readout(v, fit, labels):
    q = fit.q
    j = np.argmax(q, axis=1)
    i = np.arange(len(j))
    top = q[i, j]
    runner = np.partition(q, -2, axis=1)[:, -2]
    # Equal-prior RNA-only likelihood provides an independent-of-graph check.
    ll = fit.ll[i, j]
    rival = fit.ll.copy()
    rival[i, j] = -np.inf
    accept = (j > 0) & (top >= .65) & (top-runner >= .20) & (ll >= 3.)
    accept &= ll-np.max(rival, axis=1) >= .7
    labels[v.rows[accept]] = j[accept]-1
    for k in range(len(fit.templates)):
        member = labels == k
        if member.sum() < 2:
            labels[member] = -1


def assigned_history(v, cal, fit, labels, ids):
    good = labels[v.rows] >= 0
    vv = View(v.d, v.rows[good], v.m, cal.noise, v.mi[good])
    if not len(ids) or not cal.used.any() or not cal.known.any():
        return history(vv, cal, None, ids)
    k = len(fit.templates)
    q = (labels[vv.rows, None] == np.arange(k)[None, :]).astype(float)
    f = fit.post[good] @ DILUTION
    num, info, bg = pooled(vv, q, f, anchored=cal.known)
    t, parts = [], []
    for j in range(k):
        slope, p = segments(v.d, num[j], info[j], bg)
        t.append(slope)
        parts.append(p)
    return history(vv, cal, Fit(np.stack(t), parts, q, f, 0.), ids)


def comparison_partition(d, mode, eligible_override=None):
    """Off-main exact Ward controls on frozen genomic profiles or coordinates."""
    from scipy.cluster.hierarchy import cut_tree, linkage
    from sklearn.metrics import silhouette_score

    if mode not in ('ward', 'coordinates'):
        raise ValueError('unrecognized comparator')
    cal = calibrate(d, d.rows)
    cna, call = genomic_cna(d, cal)
    eligible = (~cal.used) & (d.depth > 0) & call.any(axis=1)
    if eligible_override is not None:
        eligible &= boolean(eligible_override, (d.s,), 'comparator domain')
    if mode == 'coordinates':
        if d.xy is None:
            return np.full(d.s, -1, np.int32), np.zeros(d.s, bool)
        eligible &= d.spatial & np.isfinite(d.xy).all(axis=1)
    rr = d.row_order[eligible[d.row_order]]
    labels = np.full(d.s, -1, np.int32)
    if len(rr) < 6:
        return labels, eligible
    if len(rr) > 4096:
        raise ValueError('exact off-main Ward budget exceeded; no comparator prediction')
    if mode == 'ward':
        x = np.where(call[rr], cna[rr], 0.)
    else:
        x = np.asarray(d.xy[rr], dtype=np.float64).copy()
        x /= max(1., float(np.max(abs(x))))
        sections, sec = np.unique(d.section[rr], return_inverse=True)
        for j in range(len(sections)):
            take = sec == j
            xx = x[take]
            x[take] = (xx-np.mean(xx, axis=0))/max(np.std(xx), 1e-12)
        x = np.column_stack((x, 3.*np.eye(len(sections))[sec]))
    choices = np.arange(2, min(4, len(rr)//3)+1)
    memberships = cut_tree(linkage(x, method='ward'), n_clusters=choices)
    best = .12
    for j, k in enumerate(choices):
        p = memberships[:, j]
        if np.min(np.bincount(p, minlength=k)) < 3:
            continue
        sample = np.random.default_rng(1389).permutation(len(p))[:512]
        observed = len(np.unique(p[sample]))
        if not 2 <= observed < len(sample):
            continue
        score = silhouette_score(x[sample], p[sample])
        if score > best:
            labels[rr] = p
            best = score
    return labels, eligible


def estimate_relative_cna(d, clone_mode='space'):
    labels = np.full(d.s, -1, dtype=np.int32)
    ids = np.empty(0, dtype=np.int32)
    scores = np.empty(0, np.float32)
    anchor_audit = AnchorAudit()
    if not np.any(d.depth > 0) or d.b == 0:
        anchor_audit.report()
        report_delta(10, np.empty(0))
        report_delta(15, np.empty(0))
        for mech in (11, 12, 13, 14):
            diag('intervention', mech, eligible=0, selected=0, changed=0)
        diag('baseline', 4, reference_count=0, genes=d.g, zero_genes=d.g)
        diag('branch_coverage', 5, selected=0, eligible=0)
        diag('intervention', 6, eligible=0, selected=0, changed=0)
        diag('intervention', 7, eligible=0, selected=0, changed=0)
        diag('intervention', 9, eligible=0, selected=0, changed=0, threshold=.18)
        return np.zeros_like(d.y), np.zeros(d.y.shape, bool), labels, ids, scores, np.zeros(d.s, bool)
    if clone_mode not in ('space', 'rna', 'shuffled'):
        raise ValueError('unrecognized clone update mode')
    audit = UpdateAudit(d.s)
    cv = [0, 0]
    full = [0, 0]
    k, attempted, adopted, comparisons = select_count_k(d, anchor_audit, clone_mode, cv, audit)
    cal = calibrate(d, d.rows, report_anchor=True, anchor_audit=anchor_audit)
    anchor_audit.report()
    diag('baseline', 4, reference_count=int(cal.used.sum()), genes=d.g,
         zero_genes=int((~cal.known).sum()), median=np.median(cal.p))
    cna, call = genomic_cna(d, cal)
    take = (~cal.used) & (d.depth > 0)
    rr = d.row_order[take[d.row_order]]
    v = clone_view(d, rr, cal.m, rr)
    fit = best_count_fit(v, fit_config(v, clone_mode), k, full, audit) if k and len(v.rows) >= 3*k else None
    if fit is not None:
        count_readout(v, fit, labels)
        ids = np.unique(labels[labels >= 0])
        scores = assigned_history(v, cal, fit, labels, ids)
    else:
        diag('branch_coverage', 5, selected=0, eligible=0)
    audit.report()
    report_delta(15, fit.delta if fit is not None else np.empty(0))
    diag('intervention', 11, eligible=cv[0]+full[0], selected=cv[1]+full[1], changed=0,
         statistic_min=cv[0], statistic_max=full[0])
    diag('intervention', 12, eligible=attempted, selected=adopted, changed=adopted,
         statistic_median=comparisons if attempted else None)
    assigned = int(np.count_nonzero(labels >= 0))
    diag('intervention', 13, eligible=len(v.rows), selected=len(v.rows) if fit is not None else 0,
         changed=assigned, statistic_median=len(ids))
    diag('intervention', 14, eligible=min(4, len(v.rows)//3), selected=k if fit is not None else 0,
         changed=k if fit is not None else 0, statistic_median=k)
    used = cal.used
    del v, cal, fit
    cna = spatial_cna(d, cna, call)
    return cna, call, labels, ids, scores, used


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args(argv)
    try:
        with np.load(args.input, allow_pickle=False) as archive, threadpool_limits(limits=2):
            d = Input(archive)
            cna, call, labels, ids, scores, ref = estimate_relative_cna(d)
        if cna.shape != (d.s, d.b) or call.shape != cna.shape or labels.shape != (d.s,) or ref.shape != labels.shape or ids.shape != scores.shape:
            raise ValueError('internal output axis mismatch')
        if any(not np.isfinite(cna[sl]).all() for sl, _ in chunks(d.rows)) or np.any(np.isinf(scores)):
            raise ValueError('invalid output numeric values')
        if np.any(labels[ref] != -1) or (d.sup.any() and np.any(ref & ~d.sup)):
            raise ValueError('inconsistent used reference selection')
        del d
        np.savez_compressed(args.output, relative_cna=cna, callable_mask=call,
                            clone_labels=labels, wgd_clone_ids=ids, wgd_score=scores,
                            normal_reference_mask=ref)
        return 0
    except (ValueError, TypeError, KeyError, OSError) as exc:
        print('input/output rejected: ' + str(exc), file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
