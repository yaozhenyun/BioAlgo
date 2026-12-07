#!/usr/bin/env python3
"""Bin-resolution relative RNA CNA and conditional subclone history fitting."""
import argparse
import json
import sys
import warnings

import numpy as np
from scipy.spatial import cKDTree

PSEUDO_FRAC = 0.02
DISP = 0.1
LN2 = float(np.log(2.0))
TILE = 600_000


def diagnostic(stage, mechanism_id, **fields):
    print('[bioalgo-diagnostic] ' + json.dumps(dict(stage=stage, mechanism_id=mechanism_id, **fields), allow_nan=False), file=sys.stderr)


def _as_bool_mask(x, shape):
    if x.shape != shape or x.dtype.kind != 'b':
        raise ValueError('invalid boolean mask or shape')
    return x


def vector(x, n, kinds):
    if x.shape != (n,) or x.dtype.kind not in kinds or (x.dtype.kind == 'f' and not np.isfinite(x).all()):
        raise ValueError('invalid observation axis')
    return x


def boundaries(a):
    return np.r_[0, np.flatnonzero(a[1:] != a[:-1]) + 1, len(a)] if len(a) else np.array([0], dtype=np.intp)


def rows_and_bins(n, edges):
    # Tile whole intervals, where possible, to preserve the reduction order.
    lo = 0
    width = max(1, TILE // max(1, min(n, 8192)))
    while lo + 1 < len(edges):
        hi = max(lo + 1, int(np.searchsorted(edges, edges[lo] + width, side='right') - 1))
        yield lo, hi
        lo = hi


def read_rna(d):
    x = d['counts']
    if x.ndim != 2 or x.dtype.kind not in 'iu':
        raise ValueError('counts must be a matrix of nonnegative integers')
    s, g = x.shape
    m = _as_bool_mask(d['count_mask'], x.shape)
    ref = _as_bool_mask(d['reference_mask'], (s,))
    b_ids = d['bin_ids']
    b = b_ids.size
    vector(b_ids, b, 'USiu')
    bc = vector(d['bin_chromosomes'], b, 'USiu')
    bs = vector(d['bin_starts'], b, 'iuf')
    be = vector(d['bin_ends'], b, 'iuf')
    bg = vector(d['bin_gene_counts'], b, 'iu')
    gc = vector(d['chromosomes'], g, 'USiu')
    gs = vector(d['starts'], g, 'iuf')
    ge = vector(d['ends'], g, 'iuf')
    ids = vector(d['gene_ids'], g, 'USiu')
    mapping = vector(d['gene_to_bin'], g, 'iu')
    vector(d['spot_ids'], s, 'USiu')
    if np.unique(ids).size != g or np.unique(b_ids).size != b:
        raise ValueError('nonunique gene or bin IDs')
    if np.any(mapping >= b) or (mapping.dtype.kind == 'i' and np.any(mapping < 0)):
        raise ValueError('invalid gene_to_bin indices')
    order = np.lexsort((ids, mapping))
    group = mapping[order].astype(np.intp, copy=False)
    sizes = np.bincount(group, minlength=b)
    ends = np.r_[0, np.cumsum(sizes, dtype=np.intp)]
    chrom = boundaries(bc)
    if np.any(sizes != bg) or np.any(sizes <= 0) or np.any(sizes > 25):
        raise ValueError('invalid bin membership counts')
    if b:
        if (np.unique(bc[chrom[:-1]]).size != chrom.size - 1 or
                np.any(sizes[np.setdiff1d(np.arange(b), chrom[1:] - 1)] != 25) or
                np.any(gc[order] != bc[group]) or np.any(gs > ge) or
                np.any(np.minimum.reduceat(gs[order], ends[:-1]) != bs) or
                np.any(np.maximum.reduceat(ge[order], ends[:-1]) != be)):
            raise ValueError('invalid bin coordinates or chromosome boundaries')
    return x, m, ref, order, ends, chrom


def depth_of(x, mask):
    s, g = x.shape
    depth = np.zeros(s, np.float64)
    step = max(1, TILE // max(1, min(g, 4096)))
    for i in range(0, s, step):
        for j in range(0, g, 4096):
            a = x[i:i+step, j:j+4096]
            if x.dtype.kind == 'i' and np.any(a < 0):
                raise ValueError('negative count')
            depth[i:i+step] += np.sum(a, axis=1, where=mask[i:i+step, j:j+4096], dtype=np.float64)
    return depth


def nanmed(a, axis=0):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmedian(a, axis=axis)


def fit_genes(x, m, factor, order, rows):
    mu = np.zeros(x.shape[1], np.float64)
    support = np.zeros(mu.size, bool)
    if not rows.size:
        return mu, support
    # Deterministically bound the median workspace for extremely tall inputs.
    sampled = rows if rows.size <= TILE else rows[np.linspace(0, rows.size - 1, TILE, dtype=np.intp)]
    step = max(1, min(256, TILE // sampled.size))
    scale = factor[sampled, None]
    for j in range(0, order.size, step):
        cols = order[j:j+step]
        obs = m[sampled[:, None], cols]
        a = x[sampled[:, None], cols].astype(np.float64)
        a *= scale
        count = obs.sum(axis=0)
        means = np.sum(a, axis=0, where=obs) / np.maximum(count, 1)
        a[~obs] = np.nan
        med = nanmed(a)
        center = np.where(med > 0, med, means)
        if sampled.size != rows.size:
            # Sampling may approximate the center, never the observed support.
            del a, obs
            missed = count == 0
            missed_cols = cols[missed]
            full_count = np.zeros(cols.size, dtype=np.int64)
            missed_sum = np.zeros(missed_cols.size, dtype=np.float64)
            row_step = max(1, TILE // cols.size)
            for start in range(0, rows.size, row_step):
                rr = rows[start:start+row_step]
                full_obs = m[rr[:, None], cols]
                full_count += full_obs.sum(axis=0)
                if missed_cols.size:
                    seen = full_obs[:, missed]
                    v = x[rr[:, None], missed_cols].astype(np.float64)
                    v *= factor[rr, None]
                    missed_sum += np.sum(v, axis=0, where=seen)
            center[missed] = missed_sum / np.maximum(full_count[missed], 1)
            count = full_count
        mu[j:j+cols.size] = center
        support[j:j+cols.size] = count > 0
    return mu, support


def pool(x, m, rows, order, edges, mu, true=None):
    obs = m[np.ix_(rows, order)]
    n = x[np.ix_(rows, order)].astype(np.float64)
    n[~obs] = 0
    e = obs * mu
    nr = np.add.reduceat(n, edges, axis=1)
    er = np.add.reduceat(e, edges, axis=1)
    assayed = np.logical_or.reduceat(obs, edges, axis=1)
    if true is None:
        return nr, er, assayed
    n[:, ~true] = 0
    e[:, ~true] = 0
    return nr, er, assayed, np.add.reduceat(n, edges, axis=1), np.add.reduceat(e, edges, axis=1)


def subdivisions(chrom, n):
    cuts = [0]
    for a, b in zip(chrom[:-1], chrom[1:]):
        size = int(b-a)
        k = min(size, n)
        cuts.extend(a + (np.arange(1, k+1) * size) // k)
    return np.array(cuts, dtype=np.intp)


def half_ratios(x, m, factor, rows, order, edges, mu):
    # Entire long halves can be reduced in bounded subtiles without materializing
    # a normalized expression matrix, even when one half exceeds TILE genes.
    out = np.full((rows.size, len(edges)-1), np.nan, dtype=np.float32)
    for lo, hi in rows_and_bins(rows.size, edges):
        left, right = edges[lo], edges[hi]
        width = right-left
        step = max(1, min(rows.size, TILE // max(1, min(width, 4096) if hi-lo == 1 else width)))
        for i in range(0, rows.size, step):
            r = rows[i:i+step]
            if width > 4096 and hi-lo == 1:
                ns = np.zeros((r.size, 1)); es = np.zeros_like(ns)
                for a in range(left, right, 4096):
                    z = min(a+4096, right)
                    nn, ee, _ = pool(x, m, r, order[a:z], np.array([0]), mu[a:z])
                    ns += nn; es += ee
            else:
                ns, es, _ = pool(x, m, r, order[left:right], edges[lo:hi]-left, mu[left:right])
            ns *= factor[r, None]
            p = PSEUDO_FRAC * es + 1e-6
            out[i:i+r.size, lo:hi] = np.where(es > 0, np.log2((ns+p)/(es+p)), np.nan)
    return out


def select_reference(x, m, factor, supplied, order, bins, chrom):
    pos = np.flatnonzero(factor > 0)
    initial = np.flatnonzero(supplied & (factor > 0)) if supplied.any() else pos
    if not initial.size:
        initial = pos
    proto, _ = fit_genes(x, m, factor, order, initial)
    used = np.zeros(x.shape[0], bool)
    eligible = np.flatnonzero(supplied & (factor > 0)) if supplied.any() else pos
    h = bins[subdivisions(chrom, 2)]
    burden = np.full(eligible.size, np.inf, dtype=np.float32)
    batch = max(1, TILE // max(1, h.size-1))
    minimum = max(1, min(2, h.size-1))
    for i in range(0, eligible.size, batch):
        r = eligible[i:i+batch]
        v = half_ratios(x, m, factor, r, order, h, proto)
        valid = np.isfinite(v).sum(axis=1) >= minimum
        burden[i:i+r.size] = np.where(valid, nanmed(np.abs(v), 1), np.inf)
    supported = np.flatnonzero(np.isfinite(burden))
    if supplied.any() and supported.size:
        v = burden[supported]
        center = np.median(v)
        fence = center + max(0.08, 3 * 1.4826 * np.median(np.abs(v-center)))
        high = supported[v > fence]
        remove = high[np.argsort(-burden[high], kind='stable')[:supported.size//4]]
        used[eligible[supported]] = True
        used[eligible[remove]] = False
    elif not supplied.any():
        flat = np.flatnonzero(burden <= 0.14)
        if flat.size >= 4:
            # Keep the robust central low-burden group, not all moderately flat rows.
            ranked = flat[np.argsort(burden[flat], kind='stable')]
            trial = eligible[ranked[:max(4, (ranked.size+1)//2)]]
            tm, _ = fit_genes(x, m, factor, order, trial)
            keep = np.zeros(trial.size, bool)
            # Confirm a mutually flat group in held member rows relative to
            # the trial group center, without using that center as the final fit.
            for i in range(0, trial.size, batch):
                r = trial[i:i+batch]
                v = half_ratios(x, m, factor, r, order, h, tm)
                keep[i:i+r.size] = ((np.isfinite(v).sum(axis=1) >= minimum) &
                                    (nanmed(np.abs(v), 1) <= 0.16))
            if keep.sum() >= 4 and keep.mean() >= 0.75:
                # Expand only to other independently compatible flat rows.
                for i in range(0, ranked.size, batch):
                    r = eligible[ranked[i:i+batch]]
                    v = half_ratios(x, m, factor, r, order, h, tm)
                    good = ((np.isfinite(v).sum(axis=1) >= minimum) &
                            (nanmed(np.abs(v), 1) <= 0.16))
                    used[r[good]] = True
    finite = burden[supported]
    diagnostic('intervention', 0, selected=int(used.sum()), eligible=int(eligible.size), changed=int(used.sum()),
               statistic_median=float(np.median(finite)) if finite.size else 0.0)
    if not used.any():
        if supplied.any() and not np.array_equal(initial, pos):
            proto, _ = fit_genes(x, m, factor, order, pos)
        return used, proto, np.zeros(order.size, bool)
    mu, true = fit_genes(x, m, factor, order, np.flatnonzero(used))
    if not true.all():
        if supplied.any():
            proto, _ = fit_genes(x, m, factor, order, pos)
        mu[~true] = proto[~true]
    return used, mu, true


def col_floor(y, refs):
    if not refs.size:
        return np.zeros(y.shape[1]), np.zeros(y.shape[1])
    sample = y[refs]
    center = nanmed(sample)
    n = np.count_nonzero(np.isfinite(sample), axis=0)
    sample -= center
    np.abs(sample, out=sample)
    sig = 1.4826 * nanmed(sample)
    return np.nan_to_num(center, nan=0.0), np.where((n >= 3) & np.isfinite(sig), sig**2, 0.)


def vst(x):
    return np.arcsinh(np.sqrt(x))


def calibration(x, m, factor, used, order, bins, mu, true):
    s = len(factor)
    b = len(bins)-1
    shape = (s, b)
    y = np.empty(shape, dtype=np.float32, order='F')
    v = np.empty_like(y)
    call = np.empty(shape, dtype=bool, order='F')
    history = bool(used.any())
    z = np.empty_like(y) if history else None
    wz = np.empty_like(y) if history else None
    null_y, null_z = np.zeros(b), np.zeros(b) if history else None
    refs = np.flatnonzero(used)
    for lo, hi in rows_and_bins(s, bins):
        a, e = bins[lo], bins[hi]
        step = max(1, TILE // (e-a))
        sh = (s, hi-lo)
        # E is staged in the variance arrays so column centering has access
        # to all references without an extra spot-by-bin normalized layer.
        for i in range(0, s, step):
            r = np.arange(i, min(s, i+step))
            slab = (slice(i, i+r.size), slice(lo, hi))
            pooled = pool(x, m, r, order[a:e], bins[lo:hi]-a, mu[a:e], true[a:e] if history else None)
            n, exp, assayed = pooled[:3]
            f = factor[r, None]
            y[slab] = n*f
            v[slab] = exp
            call[slab] = assayed & (f > 0)
            if history:
                z[slab] = pooled[3]*f
                wz[slab] = pooled[4]
        # Column chunks also bound reference/positive-expectation selection.
        for j in range(lo, hi, max(1, TILE//max(1, s))):
            q = min(hi, j+max(1, TILE//max(1, s)))
            ys, vs, cs = y[:, j:q], v[:, j:q], call[:, j:q]
            e0 = np.where((vs > 0) & cs, vs, np.nan)
            p = PSEUDO_FRAC * np.nan_to_num(nanmed(e0), nan=0.0) + 1e-6
            u = e0 + p
            ys[:] = (2/LN2)*(vst(ys+p)-vst(u))
            vs[:] = (factor[:, None]*e0 + DISP*e0**2)/(LN2**2*u*(u+1))
            offset, null_y[j:q] = col_floor(ys, refs)
            ys -= offset
            if history:
                zs, ws = z[:, j:q], wz[:, j:q]
                ez = np.where((ws > 0) & cs, ws, np.nan)
                zs[:] = np.log2((zs+p)/(ez+p))
                ws[:] = (factor[:, None]*ez + DISP*ez**2)/(LN2**2*(ez+p)**2)
                offset, null_z[j:q] = col_floor(zs, refs)
                zs -= offset
    def apply_floor(arr, baseline, default):
        nonzero = baseline[baseline > 0]
        global_floor = max(0.035**2, float(np.median(nonzero))) if nonzero.size else default**2
        for j in range(0, b, max(1, TILE//max(1, s))):
            vb = arr[:, j:j+max(1, TILE//max(1, s))]
            vb += np.maximum(global_floor, baseline[j:j+vb.shape[1]])
        return global_floor
    fy = apply_floor(v, null_y, 0.15)
    if history:
        apply_floor(wz, null_z, 0.16)
    diagnostic('baseline', 1, reference_count=int(refs.size), genes=int(mu.size), mad=float(np.sqrt(fy)))
    return y, v, call, z, wz


def smooth(y, v, chrom):
    s, b = y.shape
    out = np.zeros_like(y)
    evidence = np.empty(y.shape, dtype=bool, order='F')
    entries = 0
    own = 0.0
    # Use a fixed global bin tiling even for numerous singleton chromosomes.
    edge = np.ones(b, bool)
    edge[chrom[:-1]] = False
    step = max(1, min(b, TILE // max(1, s)))
    for j in range(0, b, step):
        q = min(b, j+step)
        for i in range(0, s, max(1, TILE//step)):
            r = slice(i, min(s, i+max(1, TILE//step)))
            a = y[r, j:q]; vn = v[r, j:q]
            good = np.isfinite(vn)
            evidence[r, j:q] = good
            w0 = np.divide(1., vn, out=np.zeros_like(vn), where=good)
            w = w0.copy()
            sd = np.sqrt(w0)
            total = np.nan_to_num(a, nan=0.)*w0
            for d in (-1, 1):
                l, h = max(j, -d), min(q, b-d)
                if h <= l:
                    continue
                ok = edge[l+max(d, 0):h+max(d, 0)]
                delta = slice(l-j, h-j)
                nv = v[r, l+d:h+d]
                ww = np.divide(1., nv, out=np.zeros_like(nv), where=np.isfinite(nv) & ok)
                w[:, delta] += ww
                sd[:, delta] += np.sqrt(ww)
                total[:, delta] += ww*np.nan_to_num(y[r, l+d:h+d], nan=0.)
            w = np.maximum(w, 1e-20)
            own += float(np.sum(w0/w, dtype=np.float64))
            entries += int(good.sum())
            # Perfectly correlated neighbors is conservative for the SE.
            out[r, j:q] = np.where(good, np.sign(total)*np.maximum(np.abs(total)-0.70*sd, 0.)/w, 0.)
    diagnostic('smoothing', 2, entries=entries, mean_own_weight=own/max(entries, 1), half_window=1)
    return out, evidence


def block_view(z, var, rows, a, b, stride=1):
    acc = np.zeros(rows.size, np.float64)
    precision = np.zeros(rows.size, np.float64)
    for j in range(a, b, stride*max(1, TILE//max(1, rows.size))):
        sl = slice(j, min(b, j+stride*max(1, TILE//max(1, rows.size))), stride)
        q = z[rows, sl]
        v = var[rows, sl]
        ok = np.isfinite(v) & np.isfinite(q)
        w = np.divide(1., v, out=np.zeros_like(v), where=ok)
        acc += np.sum(np.where(ok, q, 0.)*w, axis=1, dtype=np.float64)
        precision += w.sum(axis=1, dtype=np.float64)
    return np.divide(acc, precision, out=np.full(rows.size, np.nan), where=precision >= 2.)


def distances(a, centers):
    # All centers in the same frozen feature space; unavailable dimensions
    # neither contribute evidence nor count toward the overlap minimum.
    out = np.full((a.shape[0], len(centers)), np.inf, dtype=np.float32)
    for j, c in enumerate(centers):
        diff = np.abs(a-c)
        ok = np.isfinite(diff)
        n = ok.sum(axis=1)
        d = np.where(ok, np.minimum(diff, 1.5)**2, 0.).sum(axis=1)
        np.divide(d, n, out=out[:, j], where=n >= min(2, a.shape[1]))
    return out


def _contrast_flank(z, var, rows, first, stop, offsets):
    """Inverse-variance mean for one replicate flank; cut axis first."""
    shape = (stop-first, rows.size)
    numerator = np.zeros(shape, dtype=np.float64)
    denominator = np.zeros_like(numerator)
    weight = np.zeros_like(numerator)
    for offset in offsets:
        sl = slice(first+offset, stop+offset)
        values, variances = z[rows, sl].T, var[rows, sl].T
        valid = np.isfinite(values) & np.isfinite(variances) & (variances > 0)
        weight.fill(0.)
        np.divide(1., variances, out=weight, where=valid, dtype=np.float64)
        denominator += weight
        np.multiply(weight, values, out=weight, where=valid)
        numerator += weight
    supported = denominator > 0
    np.divide(numerator, denominator, out=numerator, where=supported)
    numerator[~supported] = np.nan
    return numerator


def _fold_boundary_covariance(z, var, rows, first, stop):
    # At cut k, distances 1..4 are k-1..k-4 on the left and k..k+3 on the right.
    x = _contrast_flank(z, var, rows, first, stop, (0, 2))
    x -= _contrast_flank(z, var, rows, first, stop, (-1, -3))
    y = _contrast_flank(z, var, rows, first, stop, (1, 3))
    y -= _contrast_flank(z, var, rows, first, stop, (-2, -4))
    joint = np.isfinite(x) & np.isfinite(y)
    count = joint.sum(axis=1)
    scratch = np.empty_like(x)

    def median_in_place(v):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            return np.nanmedian(v, axis=1, overwrite_input=True)

    for v in (x, y):
        v[~joint] = np.nan
        scratch[:] = v
        v -= median_in_place(scratch)[:, None]
        np.abs(v, out=scratch)
        half_width = np.maximum(0.01, 4. * 1.4826 * median_in_place(scratch))[:, None]
        np.clip(v, -half_width, half_width, out=v)
        v[~joint] = 0.
        v -= (v.sum(axis=1) / np.maximum(1, count))[:, None]
    np.multiply(x, y, out=scratch)
    covariance = np.sum(scratch, axis=1, where=joint) / np.maximum(1, count)
    return np.where((count >= 8) & np.isfinite(covariance) & (covariance > 0), covariance, 0.)


def _partition_coverage(z, var, rows, chrom, old, new):
    old_interiors = np.setdiff1d(old, chrom, assume_unique=True)
    displaced = np.setdiff1d(old_interiors, new, assume_unique=True).size
    changed_bin = np.ones(int(chrom[-1]), dtype=bool)
    common = set(zip(old[:-1], old[1:])).intersection(zip(new[:-1], new[1:]))
    for a, b in common:
        changed_bin[a:b] = False
    eligible_entries = changed_entries = 0
    if z is not None and rows.size:
        for i in range(0, rows.size, 8192):
            rr = rows[i:i+8192]
            width = max(1, TILE//rr.size)
            for a in range(0, changed_bin.size, width):
                b = min(a+width, changed_bin.size)
                vv = var[rr, a:b]
                ok = np.isfinite(z[rr, a:b]) & np.isfinite(vv) & (vv > 0)
                eligible_entries += int(np.count_nonzero(ok))
                changed_entries += int(np.count_nonzero(ok & changed_bin[None, a:b]))
    diagnostic('branch_coverage', 6, selected=int(displaced), eligible=int(old_interiors.size))
    diagnostic('intervention', 6, selected=changed_entries, eligible=eligible_entries, changed=changed_entries)


def adaptive_block_cuts(z, var, chrom, eligible):
    old = subdivisions(chrom, 4)
    new = old
    if z is not None and eligible.size >= 16 and np.any(np.diff(chrom) >= 8):
        # Intermix input-ordered row slots independently of z, IDs and genes.
        perm = np.random.Generator(np.random.PCG64(0)).permutation(eligible.size)
        folds = tuple(np.sort(eligible[perm[p::2]]) for p in (0, 1))
        del perm
        width = max(1, TILE // max(r.size for r in folds))
        result = [0]
        for a, b in zip(chrom[:-1], chrom[1:]):
            lo, hi = int(a), int(b)
            old_local = old[np.searchsorted(old, lo, side='right'):np.searchsorted(old, hi)]
            first, stop = lo + 4, hi - 3
            if first >= stop or not old_local.size:
                result.extend(old_local)
                result.append(hi)
                continue
            scores = np.empty(stop-first, dtype=np.float64)
            for start in range(first, stop, width):
                end = min(start+width, stop)
                c0 = _fold_boundary_covariance(z, var, folds[0], start, end)
                c1 = _fold_boundary_covariance(z, var, folds[1], start, end)
                scores[start-first:end-first] = np.minimum(c0, c1)
            ranked = np.flatnonzero(scores > 0.)
            if not ranked.size:
                result.extend(old_local)
                result.append(hi)
                continue
            ranked = ranked[np.argsort(-scores[ranked], kind='stable')] + first
            blocked = np.zeros(hi-lo, dtype=bool)
            chosen = []
            for cuts in (ranked, old_local):
                for k in cuts:
                    if len(chosen) >= old_local.size:
                        break
                    pos = int(k) - lo
                    if 4 <= pos <= hi-lo-4 and not blocked[pos]:
                        chosen.append(int(k))
                        blocked[pos-3:pos+4] = True
            result.extend(sorted(chosen))
            result.append(hi)
        new = np.asarray(result, dtype=np.intp)
    _partition_coverage(z, var, eligible, chrom, old, new)
    return new


def cluster(z, var, chrom, used, factor):
    labels = np.full(used.size, -1, dtype=np.int32)
    eligible = np.flatnonzero(~used & (factor > 0))
    confidence = 0
    separation = []
    accepted = []
    best = []
    root = None
    cuts = adaptive_block_cuts(z, var, chrom, eligible)
    if z is not None and eligible.size >= 3:
        screen = eligible if eligible.size <= 8192 else eligible[np.linspace(0, eligible.size-1, 8192, dtype=np.intp)]
        # Ranking uses the complete block, not the alternating validation views.
        for a, b in zip(cuts[:-1], cuts[1:]):
            f = block_view(z, var, screen, a, b)
            valid = f[np.isfinite(f)]
            if valid.size < max(3, screen.size//4):
                continue
            low, med, high = np.quantile(valid, [0.15, 0.50, 0.85])
            rank = (high-low+0.5*abs(med))*np.sqrt(valid.size/screen.size)
            if rank > 0.09:
                best.append((float(rank), int(a), int(b)))
        best = sorted(best, key=lambda k: (-k[0], k[1]))[:48]
        if best:
            # Keep three float32 descriptor views in total; very tall inputs
            # train on a bounded systematic subset and assign all rows in tiles.
            train = eligible if eligible.size <= 32768 else eligible[np.linspace(0, eligible.size-1, 32768, dtype=np.intp)]
            def descriptors(rows, parity=None):
                vv = np.empty((rows.size, len(best)), dtype=np.float32)
                for j, (_, l, h) in enumerate(best):
                    vv[:, j] = block_view(z, var, rows, l+(parity or 0), h, 1 if parity is None else 2)
                return vv
            a = descriptors(train)
            va, vb = descriptors(train, 0), descriptors(train, 1)
            minimum = max(3, int(np.ceil(0.035*train.size)))
            groups = [np.flatnonzero(np.isfinite(a).sum(axis=1) >= min(2, a.shape[1]))]
            todo = [0]
            attempts = 0
            while todo and len(groups) < 8 and attempts < 8:
                idx = todo.pop(0)
                group = groups[idx]
                if group.size < 2*minimum:
                    continue
                attempts += 1
                data = a[group]
                # Start on the widest interquantile axis, using robust tail
                # groups to avoid choosing a single noisy seed observation.
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore', RuntimeWarning)
                    lo, hi = np.nanquantile(data, [0.20, 0.80], axis=0)
                delta = np.where(np.isfinite(hi-lo), hi-lo, -1.)
                axis = int(np.argmax(delta))
                if delta[axis] < 0.14:
                    continue
                tails = np.isfinite(data[:, axis])
                c = [nanmed(data[tails & (data[:, axis] <= lo[axis])]), nanmed(data[tails & (data[:, axis] >= hi[axis])])]
                for _ in range(4):
                    d = distances(data, c)
                    pick = np.argmin(d, axis=1)
                    finite = np.isfinite(d.min(axis=1))
                    g0, g1 = group[finite & (pick == 0)], group[finite & (pick == 1)]
                    if min(g0.size, g1.size) < minimum:
                        break
                    c = [nanmed(a[g0]), nanmed(a[g1])]
                if min(g0.size, g1.size) < minimum:
                    continue
                d0 = nanmed(va[g1])-nanmed(va[g0])
                d1 = nanmed(vb[g1])-nanmed(vb[g0])
                signed = (np.sign(d0) == np.sign(d1)) & (np.sign(d0) == np.sign(c[1]-c[0]))
                rep = np.where(signed, np.minimum(abs(d0), abs(d1)), 0.)
                d = distances(data, c)
                comparable = np.isfinite(d).all(axis=1)
                margin = np.abs(np.sqrt(d[comparable, 0])-np.sqrt(d[comparable, 1]))
                if not margin.size or np.median(margin) < 0.045 or not (np.sum(rep >= 0.16) >= 2 or np.any(rep >= 0.29)):
                    continue
                separation.append(float(np.max(rep)))
                groups[idx] = g0
                groups.append(g1)
                todo.extend((idx, len(groups)-1))
            ctr = [nanmed(a[g]) if g.size else np.full(a.shape[1], np.nan) for g in groups]
            # Nonflatness itself must replicate in alternating member bins.
            for k, g in enumerate(groups):
                if g.size >= minimum:
                    x0, x1 = nanmed(va[g]), nanmed(vb[g])
                    rep = np.where(np.sign(x0) == np.sign(x1), np.minimum(abs(x0), abs(x1)), 0.)
                    if np.sum(rep >= 0.18) >= 2 or np.any(rep >= 0.30):
                        accepted.append(k)
            for i in range(0, eligible.size, 8192):
                r = eligible[i:i+8192]
                d = distances(descriptors(r), ctr)
                pick = np.argmin(d, axis=1)
                dist = np.sqrt(d[np.arange(r.size), pick])
                good = np.isfinite(dist) & (dist <= 0.36) & np.isin(pick, accepted)
                if len(ctr) > 1:
                    runner = np.sqrt(np.partition(d, 1, axis=1)[:, 1])
                    good &= runner >= dist + 0.045
                labels[r[good]] = pick[good]
            n = np.bincount(labels[labels >= 0], minlength=len(ctr))
            keep = np.flatnonzero(n >= max(3, int(np.ceil(0.035*eligible.size))))
            lookup = np.full(len(ctr), -1, dtype=np.int32)
            lookup[keep] = np.arange(keep.size)
            valid = labels >= 0
            labels[valid] = lookup[labels[valid]]
            confidence = int(np.sum(labels >= 0))
            root = keep.size
    diagnostic('intervention', 3, selected=confidence, eligible=int(eligible.size), changed=confidence,
               statistic_median=float(np.median(separation)) if separation else 0., threshold=0.045)
    diagnostic('branch_coverage', 3, selected=int(used.sum()), eligible=int(np.sum(factor > 0)))
    return labels, int(root or 0)


def clone_profiles(z, w, labels, k):
    b = z.shape[1]
    profiles = np.full((k, b), np.nan, dtype=np.float32)
    var = np.full_like(profiles, np.nan)
    support = np.zeros_like(profiles)
    for a in range(k):
        rows = np.flatnonzero(labels == a)
        minimum = max(2, (rows.size+3)//4)
        take = rows if rows.size <= TILE else rows[np.linspace(0, rows.size-1, TILE, dtype=np.intp)]
        step = max(1, TILE//take.size)
        for j in range(0, b, step):
            r = slice(j, min(b, j+step))
            q = z[take, r].copy()
            w0 = w[take, r]
            ok = np.isfinite(q) & np.isfinite(w0)
            n = ok.sum(axis=0)
            q[~ok] = np.nan
            center = nanmed(q)
            q -= center
            np.abs(q, out=q)
            mad = 1.4826*nanmed(q)
            w0[~ok] = np.nan
            noise = nanmed(w0)
            enough = n/take.size >= minimum/rows.size
            profiles[a, r] = np.where(enough, center, np.nan)
            # Correlated clone members: effective samples saturate at 12.
            var[a, r] = np.where(enough, 0.065**2 + (noise+mad**2)/np.maximum(1, np.minimum(12., n)), np.nan)
            support[a, r] = np.where(enough, n/take.size, 0.)
    return profiles, var, support


def signs(profile, var):
    lim = np.maximum(0.15, 0.75*np.sqrt(var))
    return np.where(~np.isfinite(profile), 2, np.where(profile > lim, 1, np.where(profile < -lim, -1, 0))).astype(np.int8)


def transition_tables():
    c = np.arange(1., 9.)
    ordinary = np.abs(c[:, None]-c)
    pre = c[:4]
    # A doubling edge can have a change before and/or after exact doubling.
    doubled = (np.abs(c[:, None, None]-pre[None, :, None]) +
               np.abs(2*pre[:, None]-c[None, :])[None, :, :]).min(axis=1)
    single = np.stack([ordinary[1], doubled[1]])
    pair = []
    for t, l, r in ((ordinary, ordinary, ordinary), (doubled, ordinary, ordinary),
                    (ordinary, doubled, ordinary), (ordinary, ordinary, doubled)):
        pair.append((t[1, :, None, None]+l[:, :, None]+r[:, None, :]).min(axis=0))
    return single, np.stack(pair)


def run_fit_data(ids, profile, var, mass, state, chrom):
    # Intersect on bins BEFORE reduction; the union of boundaries is kept,
    # including missingness breaks. All subsequent histories see this one data set.
    q, vv, mm, ss = profile[ids], var[ids], mass[ids], state[ids]
    b = q.shape[1]
    good = np.all(np.isfinite(q) & (mm > 0), axis=0)
    cut = np.zeros(b, bool)
    cut[chrom[:-1]] = True
    cut[1:] |= np.any(ss[:, 1:] != ss[:, :-1], axis=0) | (good[1:] != good[:-1])
    start = np.flatnonzero(cut)
    if not start.size:
        return None
    sizes = np.diff(np.r_[start, b])
    eligible = mm.sum(axis=1, dtype=np.float64)
    weights = np.where(good, mm, 0.)
    mass_run = np.add.reduceat(weights, start, axis=1, dtype=np.float64)
    common = mass_run.sum(axis=1)
    usable = np.flatnonzero(good[start] & np.all(mass_run > 0, axis=0))
    # Higher joint precision/represented support first; canonical ties.
    ranked = usable[np.argsort(-mass_run[:, usable].min(axis=0), kind='stable')[:128]]
    chosen = np.sort(ranked)
    if not chosen.size:
        return None
    represented = mass_run[:, chosen].sum(axis=1)
    frac = represented/np.maximum(eligible, 1e-30)
    # Correlation-conservative SE: same weighted mean of individual SEs.
    ww = mass_run[:, chosen]
    def pool_run(value):
        return np.add.reduceat(weights*np.where(good, value, 0.), start, axis=1, dtype=np.float64)[:, chosen]/ww
    value = pool_run(q)
    error = pool_run(np.sqrt(vv))
    n = sizes[chosen]
    acceptable = bool(chosen.size >= 2 and n.sum() >= 4 and np.min(frac) >= (0.45 if len(ids) == 2 else 0.25) and np.any(ss[:, start[chosen]] != 0))
    return value, error, n, frac, acceptable, eligible, common, represented


def history_cost(value, error, n, table):
    k = value.shape[0]
    copies = np.arange(1., 9.)
    expect = np.log2(copies[None, :]/np.arange(2., 6.)[:, None])
    diff = np.abs((value[:, None, :, None]-expect[None, :, None, :])/error[:, None, :, None])
    huber = np.where(diff <= 1.5, 0.5*diff**2, 1.5*(diff-0.75))
    weight = np.minimum(n, 12)/np.minimum(n, 12).sum()
    best = np.full(table.shape[0], np.inf)
    for h, t in enumerate(table):
        tc = 0.40*t
        for a in range(4):
            if k == 1:
                per = (huber[0, a]+tc).min(axis=1)
                best[h] = min(best[h], float(per@weight))
            else:
                for b in range(4):
                    per = (huber[0, a, :, :, None]+huber[1, b, :, None, :]+tc).min(axis=(1, 2))
                    best[h] = min(best[h], float(per@weight))
    best[1:] += 0.12
    return best


def probability(cost, frac):
    odds = np.exp(-(cost-cost.min())/0.22)
    q = odds/odds.sum()
    paths = ([1],) if cost.size == 2 else ([1, 2], [1, 3])
    ans = []
    for i, path in enumerate(paths):
        no = np.setdiff1d(np.arange(cost.size), path)
        gap = abs(cost[path].min()-cost[no].min())
        ans.append(0.5+frac[i]*min(gap/0.20, 1.)*(q[path].sum()-0.5))
    return np.array(ans)


def relation(v, state, chrom, i, j):
    a, b = state[i], state[j]
    common = (a != 2) & (b != 2)
    shared = common & (a == b) & (a != 0)
    cuts = np.zeros(a.size, bool)
    cuts[chrom[:-1]] = True
    cuts[1:] |= (a[1:] != a[:-1]) | (b[1:] != b[:-1])
    starts = np.flatnonzero(cuts)
    counts = np.add.reduceat(shared, starts)
    # Count replicated shared signed runs and branch separation on actual common bins.
    branch = common & (np.abs(v[i]-v[j]) >= 0.23)
    if np.sum(counts >= 2) < 2 or branch.sum() < 2 or shared.sum()/max(1, np.sum(common & ((a != 0) | (b != 0)))) < 0.20:
        return None
    return int(shared.sum())


def histories(profile, var, support, chrom, *, same_support_singleton=False, audit_clone=None):
    k = len(profile)
    report = np.ones(k, dtype=bool) if audit_clone is None else np.arange(k) == audit_clone
    scores = np.full(k, np.nan, dtype=np.float32)
    pair_n = eligible_n = changed = 0
    fractions, delta, ambiguity = [], [], []
    lost_common = lost_cap = total_mass = 0.
    if k:
        state = signs(profile, var)
        mass = np.divide(support, var, out=np.zeros_like(var), where=np.isfinite(var))
        np.minimum(mass, 64., out=mass)
        single, pair = transition_tables()
        book = [None]*k
        for i in range(k):
            book[i] = run_fit_data([i], profile, var, mass, state, chrom)
            if book[i] is not None and book[i][4]:
                val, err, n, f = book[i][:4]
                scores[i] = probability(history_cost(val, err, n, single), f)[0]
        partners = np.full(k, -1, dtype=np.int32)
        best = np.zeros(k)
        for i in range(k):
            for j in range(i+1, k):
                related = relation(profile, state, chrom, i, j)
                if related is None:
                    continue
                if related > best[i]:
                    best[i], partners[i] = related, j
                if related > best[j]:
                    best[j], partners[j] = related, i
        eligible_n = int(np.count_nonzero(report & (partners >= 0)))
        selected = set()
        for i, j in enumerate(partners):
            if j <= i or partners[j] != i:
                continue
            data = run_fit_data([i, j], profile, var, mass, state, chrom)
            if data is None or not data[4]:
                continue
            val, err, n, frac, _, total, common, represented = data
            pp = probability(history_cost(val, err, n, pair), frac)
            for u, label in enumerate((i, j)):
                if same_support_singleton:
                    # Use the exact leaf slice of this accepted pair's capped run data.
                    replacement = probability(history_cost(val[u:u+1], err[u:u+1], n, single), frac[u:u+1])[0]
                else:
                    replacement = pp[u]
                replacement = np.float32(replacement)
                if report[label]:
                    pair_n += 1
                    before = scores[label]
                    if not np.isfinite(before) or replacement != before:
                        changed += 1
                    if np.isfinite(before):
                        delta.append(abs(float(replacement) - float(before)))
                    fractions.append(float(frac[u]))
                    total_mass += float(total[u])
                    lost_common += float(max(total[u]-common[u], 0.))
                    lost_cap += float(max(common[u]-represented[u], 0.))
                scores[label] = replacement
                selected.add(int(label))
        for i, data in enumerate(book):
            if not report[i] or i in selected or data is None:
                continue
            _, _, _, frac, ok, total, common, represented = data
            if ok:
                fractions.append(float(frac[0]))
            total_mass += float(total.sum())
            lost_common += float(np.maximum(total-common, 0.).sum())
            lost_cap += float(np.maximum(common-represented, 0.).sum()) if ok else float(common.sum())
        ambiguity = scores[report & np.isfinite(scores)].tolist()
    diagnostic('intervention', 4, selected=pair_n, eligible=eligible_n, changed=changed,
               mean_absolute_change=float(np.mean(delta)) if delta else 0.)
    reported_n = int(np.count_nonzero(report))
    diagnostic('branch_applied', 4, selected=pair_n, entries=reported_n,
               mean_own_weight=float(np.mean(fractions)) if fractions else 0.,
               scale_mean=float(np.mean((np.asarray(ambiguity) >= 0.35) & (np.asarray(ambiguity) <= 0.65))) if ambiguity else 0.,
               scale_min=float(min(fractions)) if fractions else 0.)
    diagnostic('intervention', 6, selected=len(fractions), eligible=reported_n, changed=0,
               statistic_min=lost_common, statistic_median=lost_cap, statistic_max=total_mass)
    return scores


def morphology(d, out, supported):
    s, b = out.shape
    used_entries = changed = eligible = 0
    change = 0.
    if 'image_available' in d.files:
        available = _as_bool_mask(d['image_available'], ())
        if available.item():
            im = d['image_rgb']
            if im.ndim != 3 or im.shape[2] != 3 or im.dtype != np.uint8:
                raise ValueError('invalid RGB image')
            xy = d['coordinates']; pixel = d['image_coordinates']
            if xy.shape != (s, 2) or pixel.shape != (s, 2) or xy.dtype.kind not in 'fiu' or pixel.dtype.kind not in 'fiu':
                raise ValueError('invalid spatial axes')
            section = vector(d['section_ids'], s, 'USiu')
            valid = _as_bool_mask(d['image_mask'], (s,)).copy()
            if 'spatial_valid_mask' in d.files:
                valid &= _as_bool_mask(d['spatial_valid_mask'], (s,))
            h, w = im.shape[:2]
            valid &= np.isfinite(xy).all(axis=1) & np.isfinite(pixel).all(axis=1)
            valid &= (pixel[:, 0] >= 0) & (pixel[:, 0] < w) & (pixel[:, 1] >= 0) & (pixel[:, 1] < h)
            ids = np.flatnonzero(valid)
            index = ids[np.argsort(section[ids], kind='stable')]
            cuts = boundaries(section[index])
            for a, zz in zip(cuts[:-1], cuts[1:]):
                r = index[a:zz]
                if r.size < 2:
                    eligible += int(supported[r].sum())
                    continue
                xyz, inv, cnt = np.unique(xy[r].astype(np.float64), axis=0, return_inverse=True, return_counts=True)
                # Coincident geometry is not a uniquely specified neighbor.
                r = r[cnt[inv] == 1]
                xyz = xy[r].astype(np.float64)
                if r.size < 2:
                    eligible += int(supported[r].sum())
                    continue
                px, py = pixel[r].astype(np.intp).T
                patches = np.stack([im[np.clip(py+dy, 0, h-1), np.clip(px+dx, 0, w-1)] for dx, dy in ((0,0),(-2,0),(2,0),(0,-2),(0,2))]).astype(np.float32)/255
                desc = np.c_[patches.mean(axis=0), patches.std(axis=0)]
                dist, neigh = cKDTree(xyz).query(xyz, k=min(r.size, 9), eps=0.1, workers=1)
                near = dist[:, 1]
                scale = np.median(near[np.isfinite(near)])
                dist, neigh = dist[:, 1:], neigh[:, 1:]
                f = np.sum((desc[neigh]-desc[:, None])**2, axis=2)
                weight = np.where((dist <= 2.5*scale) & (f <= 0.16), np.exp(-f/0.035 - dist/max(scale, 1e-12)), 0.)
                # Independent column tiles: never use a previously blended neighbor.
                step = max(1, TILE//max(1, r.size))
                for j in range(0, b, step):
                    sl = slice(j, min(b, j+step))
                    own = out[r, sl]
                    good = supported[r, sl]
                    eligible += int(good.sum())
                    sumw = np.zeros_like(own); summ = np.zeros_like(own)
                    for k in range(neigh.shape[1]):
                        t = r[neigh[:, k]]
                        val = out[t, sl]
                        compatible = ~((own*val < 0.) & (np.minimum(abs(own), abs(val)) >= 0.12))
                        ww = weight[:, k, None]*compatible*supported[t, sl]
                        sumw += ww
                        summ += ww*val
                    apply = good & (sumw >= 0.025)
                    blended = own + 0.12*np.where(apply, summ/np.maximum(sumw, 1e-12)-own, 0.)
                    final = blended.astype(out.dtype)
                    diff = abs(final-own)
                    used_entries += int(apply.sum())
                    changed += int(np.count_nonzero(diff))
                    change += float(diff.sum(dtype=np.float64))
                    out[r, sl] = final
    diagnostic('intervention', 5, selected=used_entries, eligible=eligible, changed=changed,
               threshold=0.025, mean_absolute_change=change/max(1, used_entries))


def _write_abstention(s, b):
    return (np.zeros((s, b), dtype=np.float32), np.zeros((s, b), bool),
            np.full(s, -1, dtype=np.int32), np.zeros(s, bool), np.empty(0, np.int32), np.empty(0, np.float32))


def estimate_relative_cna(d, *, same_support_singleton=False, audit_clone=None):
    x, mask, supplied, order, bins, chrom = read_rna(d)
    s, g = x.shape
    b = len(bins)-1
    depth = depth_of(x, mask)
    positive = depth > 0
    if not np.any(positive) or not b:
        used, mu, true = np.zeros(s, bool), np.zeros(g), np.zeros(g, bool)
        diagnostic('intervention', 0, selected=0, eligible=0, changed=0)
        lab, k = cluster(None, None, chrom, used, depth)
        table = np.empty((k, b), np.float32)
        histories(table, table, table, chrom, same_support_singleton=same_support_singleton,
                  audit_clone=audit_clone)
        diagnostic('intervention', 5, selected=0, eligible=0, changed=0)
        return _write_abstention(s, b)
    scale = np.median(depth[positive])
    factor = np.divide(scale, depth, out=np.zeros(s), where=positive)
    used, mu, true = select_reference(x, mask, factor, supplied, order, bins, chrom)
    y, var, call, z, vz = calibration(x, mask, factor, used, order, bins, mu, true)
    del x, mask, mu, true, order, depth, supplied
    lab, k = cluster(z, vz, chrom, used, factor)
    if k:
        profile, pv, ps = clone_profiles(z, vz, lab, k)
    else:
        profile = pv = ps = np.empty((0, b), dtype=np.float32)
    del z, vz
    score = histories(profile, pv, ps, chrom, same_support_singleton=same_support_singleton,
                      audit_clone=audit_clone)
    del profile, pv, ps
    rel, support = smooth(y, var, chrom)
    del y, var
    morphology(d, rel, support)
    return rel, call, lab, used, np.arange(k, dtype=np.int32), score


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--same-support-singleton', action='store_true',
                    help='replace each accepted pair score with its common-support singleton score')
    ap.add_argument('--history-audit-clone', type=int, choices=range(8),
                    help='scope history aggregate diagnostics to this inferred output row only')
    args = ap.parse_args(argv)
    try:
        with np.load(args.input, allow_pickle=False) as data:
            rel, call, labels, reference, clone_ids, probability_values = estimate_relative_cna(
                data, same_support_singleton=args.same_support_singleton, audit_clone=args.history_audit_clone)
        np.savez_compressed(args.output, relative_cna=rel, callable_mask=call,
                            clone_labels=labels, normal_reference_mask=reference,
                            wgd_clone_ids=clone_ids, wgd_score=probability_values)
    except (ValueError, TypeError, IndexError, KeyError, OSError, MemoryError) as exc:
        print('input or execution failure: '+str(exc), file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
