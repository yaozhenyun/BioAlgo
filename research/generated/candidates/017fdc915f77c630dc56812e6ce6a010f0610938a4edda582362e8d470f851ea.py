#!/usr/bin/env python3
"""Host-bin RNA CNA and a matched soft-assignment/refit experiment."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '2'
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['MKL_NUM_THREADS'] = '2'
import argparse
import json
import sys
import warnings
import numpy as np
from scipy.special import logsumexp, expit, gammaln, xlogy
from scipy.spatial import cKDTree

F = np.array([.35, .55, .75, .95])
THETA = np.arange(-20, 15, dtype=float) / 8
THETA = THETA[THETA != 0]
RAT = 1 + F[:, None] * np.expm1(np.log(2.) * THETA)[None, :]
PSEUDO_FRAC = .035
LOG2 = np.log(2.)
G_TILE = 512


def med(x, axis=None):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmedian(x, axis=axis)


def spans(chrom):
    p = np.r_[0, np.flatnonzero(chrom[1:] != chrom[:-1])+1, len(chrom)]
    return list(zip(p[:-1], p[1:])) if len(chrom) else []


def batches(rows, width):
    n = max(1, min(128, 350000 // max(1, width)))
    for j in range(0, len(rows), n):
        yield rows[j:j+n]


def vec(x, n, kinds, name):
    if x.shape != (n,) or x.dtype.kind not in kinds:
        raise ValueError('invalid axis or dtype: ' + name)
    return x


class _ParentInput:
    def __init__(self, f):
        self.y, self.m = f['counts'], f['count_mask']
        if self.y.ndim != 2 or self.y.dtype.kind not in 'iu' or self.m.dtype.kind != 'b' or self.m.shape != self.y.shape:
            raise ValueError('invalid counts or count_mask')
        self.s, self.g = self.y.shape
        self.ref = vec(f['reference_mask'], self.s, 'b', 'reference_mask')
        self.sid = vec(f['spot_ids'], self.s, 'USiu', 'spot_ids')
        self.sec = vec(f['section_ids'], self.s, 'USiu', 'section_ids')
        ids = vec(f['gene_ids'], self.g, 'USiu', 'gene_ids')
        vec(f['chromosomes'], self.g, 'USiu', 'chromosomes')
        gs = vec(f['starts'], self.g, 'iuf', 'starts')
        ge = vec(f['ends'], self.g, 'iuf', 'ends')
        bid = f['bin_ids']
        if bid.ndim != 1:
            raise ValueError('invalid bin_ids')
        self.b = len(bid)
        vec(bid, self.b, 'USiu', 'bin_ids')
        self.chrom = vec(f['bin_chromosomes'], self.b, 'USiu', 'bin_chromosomes')
        start = vec(f['bin_starts'], self.b, 'iuf', 'bin_starts')
        end = vec(f['bin_ends'], self.b, 'iuf', 'bin_ends')
        bc = vec(f['bin_gene_counts'], self.b, 'iu', 'bin_gene_counts')
        gb = vec(f['gene_to_bin'], self.g, 'iu', 'gene_to_bin')
        if np.any(gb < 0) or np.any(gb >= self.b):
            raise ValueError('gene_to_bin out of bounds')
        if np.any(bc <= 0) or not np.array_equal(np.bincount(gb.astype(np.intp), minlength=self.b), bc):
            raise ValueError('host gene/bin membership does not match bin_gene_counts')
        if (not all(np.isfinite(v).all() for v in (gs, ge, start, end)) or np.any(ge < gs)
                or np.any(end < start) or len(np.unique(bid)) != self.b or len(np.unique(ids)) != self.g):
            raise ValueError('invalid genomic intervals or duplicate IDs')
        self.ch = spans(self.chrom)
        if len(self.ch) != len(np.unique(self.chrom)):
            raise ValueError('chromosome appears in multiple host runs')
        for l, h in self.ch:
            if np.any(start[l+1:h] < start[l:h-1]):
                raise ValueError('bin starts are not ordered within chromosome')
        # Bounding intervals may overlap. Neither interval ends nor gene coordinates determine adjacency.
        order = np.lexsort((ids, gb))
        self.tiles = []
        for j in range(0, self.g, G_TILE):
            ix = order[j:j+G_TILE]
            groups = gb[ix].astype(np.intp)
            cuts = np.r_[0, np.flatnonzero(np.diff(groups))+1]
            self.tiles.append((ix, cuts, groups[cuts]))
        self.rows = np.lexsort((self.sid, self.sec))
        self.d = np.zeros(self.s)
        for rr in batches(self.rows, G_TILE):
            for j in range(0, self.g, G_TILE):
                y = self.y[rr, j:j+G_TILE]
                m = self.m[rr, j:j+G_TILE]
                if np.any(y < 0):
                    raise ValueError('negative count')
                self.d[rr] += np.sum(y, where=m, axis=1, dtype=np.float64)
        self.coords = self.xy(f, 'coordinates')
        self.spatial = vec(f.get('spatial_valid_mask', np.ones(self.s, bool)), self.s, 'b', 'spatial_valid_mask')
        self.ixy = self.xy(f, 'image_coordinates')
        self.imask = vec(f.get('image_mask', np.zeros(self.s, bool)), self.s, 'b', 'image_mask')
        av = f.get('image_available', np.array(False))
        if av.shape != () or av.dtype.kind != 'b':
            raise ValueError('invalid image_available')
        self.image = f.get('image_rgb', np.empty((0, 0, 3), np.uint8))
        if self.image.ndim != 3 or self.image.shape[2] != 3 or self.image.dtype != np.uint8:
            raise ValueError('invalid image_rgb')
        if bool(av) != (min(self.image.shape[:2]) > 0) or (not bool(av) and self.imask.any()):
            raise ValueError('inconsistent image availability')
        self.av = bool(av)

    def xy(self, f, name):
        x = f.get(name, np.full((self.s, 2), np.nan))
        if x.shape != (self.s, 2) or x.dtype.kind not in 'iuf':
            raise ValueError('invalid ' + name)
        return x

    def mean(self, rows, L, pilot=False):
        rows = rows[self.d[rows] > 0]
        out = np.full(self.g, np.nan)
        pos = np.zeros(self.g) if pilot else None
        for ix, _, _ in self.tiles:
            den, num = np.zeros(len(ix)), np.zeros(len(ix))
            if pilot:
                pd, pn = np.zeros(len(ix)), np.zeros(len(ix))
            for rr in batches(rows, G_TILE):
                m = self.m[np.ix_(rr, ix)]
                y = self.y[np.ix_(rr, ix)]
                x = np.where(m, y, 0) * (L / self.d[rr, None])
                num += x.sum(axis=0)
                den += m.sum(axis=0)
                if pilot:
                    pd += (x > 0).sum(axis=0)
                    pn += x.sum(axis=0)
            out[ix] = np.divide(num, den, out=np.full(len(ix), np.nan), where=den > 0)
            if pilot:
                pos[ix] = pn / np.maximum(pd, 1)
        return out, pos

    def pair(self, rr, mu, fallback=None):
        # R and T always have the same gene intersection. Measured zero is not missing.
        r = np.zeros((len(rr), self.b))
        t = np.zeros_like(r)
        assayed = np.zeros(r.shape, bool) if fallback is not None else None
        for ix, cuts, groups in self.tiles:
            m = self.m[np.ix_(rr, ix)]
            y = self.y[np.ix_(rr, ix)]
            v = mu[ix]
            g = np.isfinite(v)
            if fallback is None:
                m &= g[None, :]
                v = np.where(g, v, 0.)
            else:
                v = np.where(g, v, fallback[ix])
                assayed[:, groups] |= np.logical_or.reduceat(m, cuts, axis=1)
            r[:, groups] += np.add.reduceat(np.where(m, y, 0), cuts, axis=1, dtype=np.float64)
            t[:, groups] += np.add.reduceat(m * v, cuts, axis=1)
        return r, t, assayed


def bounded_sample(rows, limit):
    if len(rows) <= limit:
        return rows
    return rows[np.linspace(0, len(rows)-1, limit, dtype=int)]


def pseudo(d, rows, mu):
    rows = bounded_sample(rows, min(128, max(1, 900000 // max(d.b, 1))))
    if not len(rows):
        return 1.e-5
    _, t, _ = d.pair(rows, mu)
    return PSEUDO_FRAC * (float(np.median(t[t > 0])) if np.any(t > 0) else 0.) + 1.e-5


def provisional(d, rows, mu, L):
    p = pseudo(d, rows, mu)
    arms = [(a, b, j) for j, (l, h) in enumerate(d.ch)
            for a, b in ((l, (l+h+1)//2), ((l+h+1)//2, h)) if b > a]
    burden = np.full(len(rows), np.inf)
    # Keep arm summaries bounded by row tiles as well as feature axis. A human genome has few arms.
    sa = np.full((len(rows), len(arms)), np.nan, np.float32)
    sb = np.full_like(sa, np.nan)
    i = 0
    for rr in batches(rows, d.b):
        r, t, _ = d.pair(rr, mu)
        a = d.d[rr] / L
        z = np.log2((r/a[:, None] + p)/(t+p))
        z[t <= 0] = np.nan
        burden[i:i+len(rr)] = np.nan_to_num(med(abs(z), 1), nan=np.inf)
        for k, (l, h, _) in enumerate(arms):
            for dest, cols in ((sa, slice(l, h, 2)), (sb, slice(l+1, h, 2))):
                if cols.start >= h:
                    continue
                x, e = r[:, cols], t[:, cols]
                x = np.sum(x, axis=1, where=e > 0)
                e = np.sum(e, axis=1) * a
                log = np.log2((x+1)/(e+1))
                # Subtract a conservative shot-noise allowance only for the orientation screen.
                signed = np.sign(log) * np.maximum(abs(log) - .6/(LOG2*np.sqrt(e+1)), 0.)
                dest[i:i+len(rr), k] = np.where(e >= 8., signed, np.nan)
        i += len(rr)
    return burden, sa, sb, np.asarray([j for _, _, j in arms], int)


def lower_event_set(a, b, folds):
    n = len(a)
    if n < 16 or len(np.unique(folds)) < 4:
        return np.zeros(n, bool)
    features = []
    for x in (a, b):
        for parity in (0, 1):
            v = x[:, folds % 2 == parity]
            ok = np.isfinite(v)
            value = np.sqrt(np.sum(np.where(ok, np.minimum(v*v, 1.), 0.), axis=1) / np.maximum(1, ok.sum(axis=1)))
            enough = ok.sum(axis=1) >= 2
            if enough.sum() < max(12, n//2):
                return np.zeros(n, bool)
            features.append(np.where(enough, value, np.inf))
    support = np.isfinite(features).all(axis=0)
    if support.sum() < 12:
        return np.zeros(n, bool)
    low = [support & (v <= np.quantile(v[support], .50)) for v in features]
    keep = np.logical_and.reduce(low)
    rest = support & ~keep
    if min(keep.sum(), rest.sum()) < max(4, n//12):
        return np.zeros(n, bool)
    for v in features:
        if np.median(v[keep]) > .16 or np.median(v[rest])-np.median(v[keep]) < .045:
            return np.zeros(n, bool)
        # Check that the separation in this summary replicates across independent spot subsets.
        for p in (0, 1):
            j = np.arange(n) % 2 == p
            if not np.any(j & keep) or not np.any(j & rest) or np.median(v[j & rest])-np.median(v[j & keep]) < .025:
                return np.zeros(n, bool)
    return keep


class Input(_ParentInput):
    def __init__(self, archive):
        super().__init__(archive)
        if not self.ref.any():
            # Recover chromosome groups without using bounding interval ends as adjacency.
            self.ref_gene_bin = np.asarray(archive['gene_to_bin'], dtype=np.intp)
            chrom = np.asarray(archive['chromosomes'])
            self.ref_bin_chr = np.empty(self.b, dtype=chrom.dtype)
            self.ref_bin_chr[self.ref_gene_bin] = chrom


def ref_rates(w, r, e):
    observed, expected = w.T @ r, w.T @ e
    return np.clip((observed + 2.) / (expected + 2.), .125, 8.)


def ref_post(r, e, inverse, rate, prior):
    # Assignment composite count likelihood with frozen block overdispersion.
    ll = (r * inverse) @ np.log(rate).T - (e * inverse) @ (rate - 1.).T
    ll += np.log(prior)
    z = logsumexp(ll, axis=1)
    return np.exp(ll - z[:, None]), float(z.sum())


def ref_models(r, e):
    n, b = r.shape
    one = ref_rates(np.ones((n, 1)), r, e)
    v = e * one
    phi = np.clip(((r-v)**2-v).sum(axis=0) / np.maximum(1., (v*v).sum(axis=0)), .002, .5)
    del v
    inv = 1. / (1. + e*phi)
    z = np.clip(np.log2((r+2.)/(e+2.)), -3., 3.)
    z -= z.mean(axis=0)
    energy = np.einsum('ij,ij->j', z, z)
    axis = int(np.argmax(energy))
    local = z[:, axis].copy()
    loading = np.zeros(b)
    loading[axis] = 1.
    for _ in range(4):
        loading = z.T @ (z @ loading)
        loading /= max(1e-12, np.linalg.norm(loading))
    projection = z @ loading
    del z
    best = None
    for k in range(2, min(4, n//4)+1):
        for start in (local, projection):
            order = np.argsort(start, kind='stable')
            w = np.full((n, k), .05/k)
            w[order, np.arange(n)*k//n] += .95
            for _ in range(8):
                rates = ref_rates(w, r, e)
                prior = (w.sum(axis=0)+1.)/(n+k)
                post, obj = ref_post(r, e, inv, rates, prior)
                if np.min(post.sum(axis=0)) >= 3.:
                    penalized = obj - .5*(k-1)*(b+1)*np.log(n)
                    if best is None or penalized > best[0]:
                        best = (penalized, rates, prior, post)
                if np.max(np.abs(post-w)) < .002:
                    break
                w = post
    return one, phi, best


def ref_intervals(chrom, supported):
    out = [[], []]
    for j, (lo, hi) in enumerate(spans(chrom)):
        run = lo
        while run < hi:
            if not supported[run]:
                run += 1
                continue
            end = run+1
            while end < hi and end-run < 4 and supported[end]:
                end += 1
            out[j % 2].append((run, end))
            run = end
    return out


def ref_block_plane(x, intervals):
    out = np.empty((len(x), len(intervals)), dtype=float)
    for j, (lo, hi) in enumerate(intervals):
        out[:, j] = x[:, lo:hi].sum(axis=1)
    return out


def ref_assignment(raw, mass):
    a = raw.sum(axis=1) / np.maximum(mass.sum(axis=1), 1e-300)
    good = (raw.sum(axis=1) >= 12.) & ((mass > 0).sum(axis=1) >= 2)
    return a, good


def ref_level(w, r, e):
    mult = ref_rates(w, r, e)
    y, x = w.T @ r, w.T @ e
    support = (x >= 60.) & (w.T @ (e > 0) >= 3.)
    se = np.empty_like(mult)
    for k in range(w.shape[1]):
        residual = (r-e*mult[k]) * w[:, k, None]
        var = np.maximum(y[k], np.einsum('ij,ij->j', residual, residual))
        se[k] = np.sqrt(var+2.) / ((y[k]+2.)*LOG2)
    return np.log2(mult), se, support


def ref_neutral(train, held):
    lt, st, gt = train
    lh, sh, gh = held
    k, b = lt.shape
    result = []
    for j in range(b):
        # Only components with replicated support can witness a mode or its alternative.
        good = np.flatnonzero(gt[:, j] & gh[:, j] &
                              (abs(lt[:, j]-lh[:, j]) + 1.28*np.hypot(st[:, j], sh[:, j]) <= .33))
        if len(good) < 3:
            continue
        def qualifies(x, y, near):
            dt, dh = abs(lt[x, j]-lt[y, j]), abs(lh[x, j]-lh[y, j])
            ut, uh = 1.28*np.hypot(st[x, j], st[y, j]), 1.28*np.hypot(sh[x, j], sh[y, j])
            if near:
                return dt + ut <= .25 and dh + uh <= .25
            return dt - ut >= .17 and dh - uh >= .17 and (lt[x, j]-lt[y, j])*(lh[x, j]-lh[y, j]) > 0.
        groups = []
        for mask in range(1, 1 << len(good)):
            g = tuple(x for bit, x in enumerate(good) if mask & (1 << bit))
            if len(g) < 2 or len(g) >= len(good):
                continue
            if all(qualifies(x, y, True) for p, x in enumerate(g) for y in g[p+1:]):
                groups.append(g)
        if not groups:
            continue
        m = max(map(len, groups))
        winners = [g for g in groups if len(g) == m]
        if len(winners) == 1:
            g = winners[0]
            separated = tuple(x for x in good if x not in g and all(qualifies(x, y, False) for y in g))
            if separated:
                result.append((j, g, separated))
    return result


def ref_direction(raw, mass, nfit, assign, score):
    # Model, assignment-eligible held rows, scored bin-spot entries, direction support.
    if len(assign) < 2 or not score:
        return None, 0, 0, False
    r, t = ref_block_plane(raw, assign), ref_block_plane(mass, assign)
    a, good = ref_assignment(r, t)
    fit = np.flatnonzero(good[:nfit])
    held = np.flatnonzero(good[nfit:]) + nfit
    eligible = int(len(held))
    if len(fit) < 16 or len(held) < 6:
        return None, eligible, 0, False
    t *= a[:, None]
    one, phi, best = ref_models(r[fit], t[fit])
    if best is not None:
        _, rate, prior, wf = best
        wh, _ = ref_post(r[held], t[held], 1./(1.+t[held]*phi), rate, prior)
    del r, t
    # Scoring cannot enter good, a, or either assignment posterior above.
    # Count scoring support even if no usable multi-component fit was found.
    t = ref_block_plane(mass, score)
    ef = t[fit]*a[fit, None]
    support = np.count_nonzero(ef > 0, axis=0) >= 4
    entries = 0
    for j, (lo, hi) in enumerate(score):
        if support[j]:
            entries += int(np.count_nonzero(mass[held, lo:hi] > 0))
    direction_eligible = entries > 0
    if not direction_eligible or best is None:
        return None, eligible, 0, direction_eligible
    eh = t[held]*a[held, None]
    del t
    r = ref_block_plane(raw, score)
    rf, rh = r[fit], r[held]
    del r
    q0 = ref_rates(np.ones((len(fit), 1)), rf, ef)[0]
    q1 = ref_rates(wf, rf, ef)
    pred = wh @ q1
    gain = rh * np.log(pred/q0) - eh * (pred-q0)
    margin = float(gain[:, support].sum() / entries)
    levels = ref_neutral(ref_level(wf, rf, ef*support), ref_level(wh, rh, eh*support)) if margin > 0. else []
    post = np.zeros((len(raw), rate.shape[0]))
    post[fit], post[held] = wf, wh
    return (post, margin, [(score[j], g, x) for j, g, x in levels]), eligible, entries, direction_eligible


def reference_comparison(d, scope):
    # d.rows is the parent's canonical section/spot ordering; outer scope is frozen.
    scope = d.rows[np.isin(d.rows, scope)]
    fit, held = scope[::2], scope[1::2]
    result = dict(rows=np.empty(0, dtype=np.intp), members=None, anchor=-1,
                  blocks=[], margins=[], eligible=0, entries=0, eligible_directions=0)
    fit = fit[d.d[fit] > 0]
    if len(fit) < 16 or len(held) < 6 or not d.b:
        return result
    pilot, _ = d.mean(fit, float(np.median(d.d[fit])))
    rows = np.concatenate((fit, held))
    raw, mass = np.empty((len(rows), d.b)), np.empty((len(rows), d.b))
    for lo in range(0, len(rows), 128):
        ix = slice(lo, lo+128)
        r, t, _ = d.pair(rows[ix], pilot)
        raw[ix] = np.where(t > 0, r, 0.)
        mass[ix] = t
    del r, t, pilot
    supported = np.count_nonzero(mass[:len(fit)] > 0., axis=0) >= 4
    a, b = ref_intervals(d.ref_bin_chr, supported)
    directions = []
    for assign, score in ((a, b), (b, a)):
        model, eligible, entries, direction_eligible = ref_direction(raw, mass, len(fit), assign, score)
        result['eligible'] += eligible
        result['entries'] += entries
        result['eligible_directions'] += int(direction_eligible)
        if model is not None:
            result['margins'].append(model[1])
        directions.append(model)
    del raw, mass
    if any(m is None or m[1] <= 0. for m in directions):
        return result
    (p, _, x), (q, _, y) = directions
    k = p.shape[1]
    if k != q.shape[1]:
        return result
    from itertools import permutations
    pf, qf = p[:len(fit)], q[:len(fit)]
    overlap = pf.T @ qf
    options = sorted(((float(sum(overlap[i, j] for i, j in enumerate(perm))), perm)
                      for perm in permutations(range(k))), reverse=True)
    if options[0][0] <= options[1][0]+1e-6:
        return result
    perm = options[0][1]
    # Reject alignment without component-wise fitting overlap.
    if any(overlap[i, j] < .35*max(pf[:, i].sum(), qf[:, j].sum()) for i, j in enumerate(perm)):
        return result
    inv = np.argsort(perm)
    y = [(block, tuple(int(inv[i]) for i in g), tuple(int(inv[i]) for i in s)) for block, g, s in y]
    common = np.minimum(p, q[:, perm])
    result['rows'] = rows
    result['members'] = common >= .8
    result['blocks'] = x+y
    if x and y:
        agreed = set(range(k))
        separated = set()
        for _, group, other in x+y:
            agreed.intersection_update(group)
            separated.update(other)
        if len(agreed) == 1 and len(separated-agreed) == k-1:
            result['anchor'] = int(next(iter(agreed)))
    return result


def ref_rebuild(d, comparison, L, legacy):
    rr = comparison['rows']
    members = comparison['members']
    base = legacy.copy()
    touched = np.zeros(len(base), bool)
    if members is None or not comparison['blocks']:
        return base, rr[:0], touched
    anchor = comparison['anchor']
    if anchor >= 0:
        kept = rr[members[:, anchor] & (d.d[rr] > 0)]
        if len(kept) >= 4:
            base, _ = d.mean(kept, L)
            return base, kept, np.isfinite(base) | np.isfinite(legacy)
    means = []
    for k in range(members.shape[1]):
        rows = rr[members[:, k] & (d.d[rr] > 0)]
        means.append(d.mean(rows, L)[0] if len(rows) >= 4 else np.full_like(base, np.nan))
    bins = d.ref_gene_bin
    for (lo, hi), group, _ in comparison['blocks']:
        idx = np.flatnonzero((bins >= lo) & (bins < hi))
        local = np.array([means[k][idx] for k in group])
        valid = np.isfinite(local).all(axis=0)
        local = local[:, valid]
        if not local.shape[1]:
            continue
        total = local.sum(axis=1)
        if np.any(total <= 0.):
            continue
        # Equal component compositional weight on common genes at mean linear block mass.
        genes = idx[valid]
        base[genes] = (local/total[:, None]).mean(axis=0)*total.mean()
        touched[genes] = True
    return base, rr[:0], touched


def ref_report(mid, cmp, legacy, final, kept, touched):
    margins = cmp['margins']
    coverage = dict(stage='branch_coverage', mechanism_id=mid,
                    eligible=cmp['eligible_directions'], selected=len(margins))
    applied = dict(stage='branch_applied', mechanism_id=mid, selected=cmp['eligible'], entries=cmp['entries'])
    baseline = dict(stage='baseline', mechanism_id=mid, reference_count=int(len(kept)), genes=int(touched.sum()))
    for record in (coverage, applied, baseline):
        print('[bioalgo-diagnostic] '+json.dumps(record, allow_nan=False))
    before, after = np.isfinite(legacy), np.isfinite(final)
    comparable = before & after
    changed = (before != after) | (comparable & ~np.isclose(legacy, final, atol=1e-10, rtol=1e-8))
    diag = dict(eligible=int(np.count_nonzero(before | after)), selected=int(touched.sum()), changed=int(changed.sum()))
    if margins:
        diag.update(statistic_min=float(min(margins)), statistic_median=float(np.median(margins)),
                    statistic_max=float(max(margins)), threshold=0.)
    if np.any(comparable):
        diag['mean_absolute_change'] = float(np.mean(np.abs(final[comparable]-legacy[comparable])))
    diagnostic(mid, diag)


def calibration(d, rows, with_stats):
    ref_comparison = None if d.ref.any() else reference_comparison(d, rows)
    rows = rows[d.d[rows] > 0]
    L = float(np.median(d.d[rows])) if len(rows) else 1.
    all_mu, pilot = d.mean(rows, L, True)
    given = rows[d.ref[rows]]
    used = np.zeros(d.s, bool)
    if len(given):
        kept = given
        if len(given) >= 5:
            base, _ = d.mean(given, L)
            _, a, b, _ = provisional(d, given, base, L)
            v = np.where(np.isfinite(a) & np.isfinite(b), .5*(a+b), np.where(np.isfinite(a), a, b))
            loc = med(v, 0)
            err = abs(v-loc)
            threshold = np.maximum(.26, 4.5*1.4826*med(err, 0))
            bad = ((err > threshold).sum(axis=1) >= np.maximum(1, np.ceil(.10*np.isfinite(v).sum(axis=1))))
            if (~bad).sum() >= max(2, len(given)//2):
                kept = given[~bad]
        used[kept] = True
        mu, _ = d.mean(kept, L)
    else:
        if len(rows):
            u, _, _, _ = provisional(d, rows, all_mu, L)
            kept = rows[np.argsort(u, kind='stable')[:max(1, (3*len(rows)+3)//4)]]
        else:
            kept = rows
        mu, _ = d.mean(kept, L)
        if ref_comparison is not None:
            legacy = mu
            mu, anchor_rows, touched = ref_rebuild(d, ref_comparison, L, legacy)
            if len(anchor_rows):
                kept = anchor_rows
                used[kept] = True
            ref_report(6 if with_stats else 7, ref_comparison, legacy, mu, anchor_rows, touched)
            del ref_comparison, legacy, touched
    offset, phi, basevar = np.zeros(d.b), np.full(d.b, .035), np.full(d.b, .08)
    p = pseudo(d, kept, mu)
    folds_done = 0
    if with_stats and len(kept) >= 4 and d.b:
        # Opposite reference folds predict each row; fitted-reference uncertainty remains separate.
        halves = [kept[j::2] for j in range(2)]
        zlist, plist, dlist = [], [], []
        for j in range(2):
            other, _ = d.mean(halves[1-j], L)
            rr = bounded_sample(halves[j], min(80, max(1, 600000//d.b)))
            r, t, _ = d.pair(rr, other)
            a = d.d[rr, None]/L
            e = a*t
            z = np.log2((r/a+p)/(t+p))
            z[e <= 0] = np.nan
            w = t/(LOG2*(t+p))
            po = np.divide(w*w, e, out=np.full_like(e, np.nan), where=e > 0)
            zlist.append(z)
            plist.append(po)
            dlist.append(w*w)
            folds_done += 1
        z, po, w2 = map(np.vstack, (zlist, plist, dlist))
        center = med(z, 0)
        n = np.isfinite(z).sum(axis=0)
        mad = 1.4826*med(abs(z-center), 0)
        est = (mad*mad-med(po, 0))/np.maximum(med(w2, 0), .05)
        good = (n >= 4) & np.isfinite(est)
        pooled = np.clip(np.median(est[good]), .012, .35) if np.any(good) else .035
        phi[:] = pooled
        phi[good] = np.clip((n[good]*np.maximum(0, est[good])+8*pooled)/(n[good]+8), .008, .5)
        offset[good] = np.clip(center[good], -.45, .45)
        basevar[good] = np.clip((mad[good]**2 + np.nan_to_num(med(po[:, good], 0), nan=.08))/(1+np.minimum(n[good], len(kept))), .001, .20)
    return mu, pilot, L, p, offset, phi, basevar, used, int(len(kept)), folds_done


def relative(d, cal):
    mu, pilot, L, p, oz, phi, bv, _, _, _ = cal
    out = np.zeros((d.s, d.b), dtype=np.float32)
    call = np.zeros_like(out, dtype=bool)
    supported = np.zeros_like(call)
    # Transport private render support to spatial_image without changing the
    # output callability mask or retaining a count/exposure matrix.
    d._cna_spatial_support = supported
    eligible = selected = changed = 0
    absolute_change = 0.
    for rr in batches(d.rows[d.d[d.rows] > 0], d.b):
        r, t, seen = d.pair(rr, mu, pilot)
        a = d.d[rr, None]/L
        e = a*t
        support = t > 0
        z = np.where(support, np.log2((r/a+p)/(t+p))-oz, 0.)
        obs_var = (e+phi*e*e)/(a*(t+p)*LOG2)**2
        v = np.clip(obs_var+bv, .0025, 30.)  # archived weights, not the propagated variance
        ref_sd = np.sqrt(bv)
        prec = np.where(support, 1./v, 0.)
        weight, pooled = np.zeros_like(z), np.zeros_like(z)
        obs_sum, ref_sum = np.zeros_like(z), np.zeros_like(z)
        for l, h in d.ch:
            for delta in (1, 2):
                if h-l <= delta:
                    continue
                x, y = slice(l, h-delta), slice(l+delta, h)
                conn = support[:, x] & support[:, y]
                if delta == 2:
                    conn &= support[:, l+1:h-1]
                w1 = np.where(conn, prec[:, x]/delta, 0.)
                w2 = np.where(conn, prec[:, y]/delta, 0.)
                weight[:, x] += w2
                weight[:, y] += w1
                pooled[:, x] += w2*z[:, y]
                pooled[:, y] += w1*z[:, x]
                obs_sum[:, x] += w2*w2*obs_var[:, y]
                obs_sum[:, y] += w1*w1*obs_var[:, x]
                ref_sum[:, x] += w2*ref_sd[y]
                ref_sum[:, y] += w1*ref_sd[x]
        alpha = .62 * weight/np.maximum(weight+prec, 1.e-30)
        denom = np.maximum(weight, 1.e-30)
        beta = alpha/denom
        own = 1-alpha
        z = own*z + alpha*pooled/denom
        vv = own**2*obs_var + beta**2*obs_sum + (own*ref_sd + beta*ref_sum)**2
        new = np.where(support, z*.09/(.09+vv), 0.).astype(np.float32)
        old_vv = own**2*v + alpha*alpha/denom + bv
        old = np.where(support, z*.09/(.09+old_vv), 0.).astype(np.float32)
        eligible += int(support.sum())
        selected += int(support.sum())
        changed += int(np.count_nonzero(new != old))
        absolute_change += float(np.abs(new-old).sum(dtype=np.float64))
        out[rr] = new
        call[rr] = seen
        supported[rr] = seen & support
    diagnostic(2, dict(selected=selected, eligible=eligible, changed=changed,
                       mean_absolute_change=absolute_change/max(1, eligible)))
    return out, call


def count_pair(d, rows, cal):
    r = np.empty((len(rows), d.b), np.float32)
    e = np.empty_like(r)
    j = 0
    for rr in batches(rows, d.b):
        n, t, _ = d.pair(rr, cal[0])
        ee = t*(d.d[rr, None]/cal[2])
        e[j:j+len(rr)] = ee
        r[j:j+len(rr)] = np.where(e[j:j+len(rr)] > 0, n, 0.)
        j += len(rr)
    return r, e


def fit_counts(d, rows, cal):
    rows = rows[(d.d[rows] > 0) & ~cal[7][rows]]
    offered = len(rows)
    r, e = count_pair(d, rows, cal)
    keep = e.sum(axis=1, dtype=float) > 0.
    if not keep.all():
        r, e, rows = r[keep], e[keep], rows[keep]
    return rows, r, e, offered


def prefix(x):
    p = np.empty((x.shape[0], x.shape[1]+1), float)
    p[:, 0] = 0
    np.cumsum(x, axis=1, dtype=np.float64, out=p[:, 1:])
    return p


def lr_from_prefix(rp, ep, templates):
    out = np.zeros((len(rp), 1+len(F)*len(templates)))
    for k, seg in enumerate(templates):
        v = out[:, 1+k*len(F):1+(k+1)*len(F)]
        for l, h, theta, _ in seg:
            mult = 1+F*np.expm1(LOG2*theta)
            v += (rp[:, h]-rp[:, l])[:, None]*np.log(mult) - (ep[:, h]-ep[:, l])[:, None]*(mult-1)
    return out


def posterior(r, e, model, supported=None):
    templates, prior, _ = model
    if supported is None:
        supported = e.sum(axis=1, dtype=float) > 0.
    ans = np.zeros((len(r), len(prior)))
    obj = 0.
    for ix in batches(np.flatnonzero(supported), r.shape[1]):
        a = lr_from_prefix(prefix(r[ix]), prefix(e[ix]), templates)+np.log(prior)
        z = logsumexp(a, axis=1)
        ans[ix] = np.exp(a-z[:, None])
        obj += z.sum()
    cost = sum(seg[3] for t in templates for seg in t)
    return ans, float(obj-cost)


def pool(r, e, w):
    n, b = r.shape
    nr, ne = np.zeros((w.shape[1], b)), np.zeros((w.shape[1], b))
    for sl in range(0, n, max(1, min(512, 500000//max(1, b)))):
        h = sl+max(1, min(512, 500000//max(1, b)))
        nr += w[sl:h].T @ r[sl:h].astype(float)
        ne += w[sl:h].T @ e[sl:h].astype(float)
    return nr, ne


def segments(r, e, chrom, penalty):
    # Finite-state Poisson gain on a bounded dictionary of intervals, then exact capped scheduling.
    b = r.shape[1]
    present = e.sum(axis=0) >= 2.
    rp, ep = prefix(r), prefix(e)
    win = (1, 2, 3, 4, 6, 9, 13, 19, 28, 42, 64, 96, 144, 216, 324)
    edges = [[] for _ in range(b+1)]
    for l, h in chrom:
        p = np.r_[l, np.flatnonzero(present[l:h][1:] != present[l:h][:-1])+l+1, h]
        for a, z in zip(p[:-1], p[1:]):
            if not present[a]:
                continue
            for n in sorted(set(win+(int(z-a),))):
                if n > z-a:
                    break
                starts = np.arange(a, z-n+1)
                ends = starts+n
                pe = ep[:, ends]-ep[:, starts]
                pr = rp[:, ends]-rp[:, starts]
                charge = 6.5 + penalty*(1. + (n == 1)*1.5) + .9*abs(THETA)
                gain = pr.T@np.log(RAT) - pe.T@(RAT-1.) - charge
                # A minimum effect is a modeling prior, not an output/callability threshold.
                gain[:, abs(THETA) < (.24 if n > 1 else .49)] = -np.inf
                ii = np.argmax(gain, axis=1)
                gg = gain[np.arange(len(ii)), ii]
                for j in np.flatnonzero(gg > 0.):
                    edges[ends[j]].append((starts[j], float(gg[j]), float(THETA[ii[j]]), float(charge[ii[j]])))
    dp = np.zeros((b+1, 33))
    chose = np.full((b+1, 33), -1, np.int32)
    for h in range(1, b+1):
        dp[h] = dp[h-1]
        for i, (l, val, _, _) in enumerate(edges[h]):
            cand = dp[l, :-1]+val
            take = cand > dp[h, 1:]+1.e-10
            dp[h, 1:][take] = cand[take]
            chose[h, 1:][take] = i
    h, k = b, 32
    ans = []
    while h > 0 and k > 0:
        i = chose[h, k]
        if i < 0:
            h -= 1
            continue
        l, _, t, cost = edges[h][i]
        ans.append((int(l), h, t, cost))
        h, k = int(l), k-1
    return tuple(reversed(ans))


def template_matrix(templates, b):
    v = np.zeros((len(templates), b))
    for i, s in enumerate(templates):
        for l, h, t, _ in s:
            v[i, l:h] = t
    return v


def acceptable(model, w, row_exposure, b):
    k = len(model[0])
    if not k:
        return True
    if not all(model[0]):
        return False
    supported = row_exposure > 0.
    if not supported.any():
        return False
    z = w[supported, 1:].reshape(int(supported.sum()), k, len(F)).sum(axis=2)
    if np.any(z.sum(axis=0) < max(3., .025*len(z))) or np.any(z.T@row_exposure[supported] < 35.):
        return False
    x = template_matrix(model[0], b)
    for i in range(k):
        for j in range(i):
            diff = abs(x[i]-x[j])
            if np.count_nonzero(diff >= .249) < min(b, 2) or np.max(diff) < .249:
                return False
    return True


def update(r, e, chrom, starter, refit, penalty, exposure):
    m = starter
    supported = exposure > 0.
    w, obj = posterior(r, e, m, supported)
    for _ in range(3):
        if refit and m[0]:
            nr, ne = pool(r, e, w[:, 1:])
            new = tuple(segments(nr[i:i+len(F)], ne[i:i+len(F)], chrom, penalty)
                        for i in range(0, len(nr), len(F)))
        else:
            new = m[0]
        mass = w.sum(axis=0)+.5
        mass /= mass.sum()
        cand = (new, mass, 0.)
        nw, no = posterior(r, e, cand, supported)
        if no < obj-1.e-7 or not acceptable(cand, nw, exposure, r.shape[1]):
            break
        stable = no-obj < 1.e-5 and new == m[0]
        m, w, obj = cand, nw, no
        if stable:
            break
    return (m[0], m[1], obj), w


def local_starts(r, e, chrom, membership):
    # Local signed contrast spread, ranked on a deterministic subsample; no morphology.
    ss = bounded_sample(np.flatnonzero(membership > 0.), 224)
    rp, ep = prefix(r[ss]), prefix(e[ss])
    choices = []
    for l, h in chrom:
        n = min(h-l, 4)
        lo = np.arange(l, h-n+1, max(1, n//2))
        hi = lo+n
        x, a = rp[:, hi]-rp[:, lo], ep[:, hi]-ep[:, lo]
        z = np.clip(np.log2((x+2)/(a+2)), -2., 2.)
        w = membership[ss, None]*(a >= 5.)
        den = np.maximum(1., w.sum(axis=0))
        mean = (z*w).sum(axis=0)/den
        spread = (w*(z-mean)**2).sum(axis=0)/den - .85*(w/(a+2)).sum(axis=0)/(den*LOG2**2)
        val = np.where(den >= 3., spread, -np.inf)
        for j in np.argsort(-val, kind='stable')[:2]:
            if np.isfinite(val[j]):
                choices.append((float(val[j]), int(lo[j]), int(hi[j]), float(mean[j])))
    choices.sort(key=lambda x: (-x[0], x[1]))
    ans = []
    for v, l, h, center in choices:
        if ans and all(min(h, a[2])-max(l, a[1]) > 0 for a in ans):
            continue
        z = np.log2((r[:, l:h].sum(axis=1, dtype=float)+2)/(e[:, l:h].sum(axis=1, dtype=float)+2))
        score = np.where(e[:, l:h].sum(axis=1) >= 5, expit((z-center)/.16), .5)
        ans.append((v, l, h, score, center))
        if len(ans) == 2:
            break
    return ans


def initial(r, e, chrom, weights, penalty, previous=(), split=None):
    k = weights.shape[1]
    w = (weights[:, :, None] * np.array([.15, .30, .35, .20])[None, None, :]).reshape(len(r), k*len(F))
    nr, ne = pool(r, e, w)
    templates = []
    for i in range(k):
        if i < len(previous) and i != split:
            templates.append(previous[i])
        else:
            templates.append(segments(nr[i*len(F):(i+1)*len(F)], ne[i*len(F):(i+1)*len(F)], chrom, penalty))
    prior = np.r_[np.maximum(0., 1.-weights.sum(axis=1)).sum()+1, w.sum(axis=0)+.5]
    return tuple(templates), prior/prior.sum(), 0.


def split_seed_support(exposure):
    # Necessary mass before any proposed two-way start or model acceptance.
    return len(exposure) >= 6 and np.count_nonzero(exposure >= 12.) >= 2*max(3., .025*len(exposure))


def search(r, e, ch, max_k=4):
    null = ((), np.ones(1), 0.)
    pairs = [(null, null)]
    ex = e.sum(axis=1, dtype=float)
    supported = ex > 0.
    if not supported.all():
        r, e, ex = r[supported], e[supported], ex[supported]
    if len(r) < 6 or not e.shape[1] or max_k == 0:
        return pairs
    penalty = float(3. + min(14., .5*np.sqrt(np.median(ex))))
    eligible = (ex >= 12.).astype(float)
    for k in range(1, max_k+1):
        if k == 1:
            starts = [initial(r, e, ch, (.80*eligible)[:, None], penalty)]
            z = local_starts(r, e, ch, eligible)
            if z:
                level, _, _, v, center = z[0]
                v = v if center >= 0 else 1-v
                if abs(center) < .06:
                    v = np.maximum(v, 1-v)
                starts.append(initial(r, e, ch, (eligible*(.08+.88*v))[:, None], penalty))
        else:
            if not split_seed_support(ex):
                break
            prev, w = guide
            soft = w[:, 1:].reshape(len(r), k-1, len(F)).sum(axis=2)
            proposals = []
            for j in range(k-1):
                for value, lo, _, v, _ in local_starts(r, e, ch, soft[:, j]*eligible):
                    proposals.append((value, lo, j, v))
            proposals.sort(key=lambda z: (-z[0], z[1], z[2]))
            starts = []
            for _, _, j, v in proposals[:2]:
                mass = soft[:, j]*eligible
                if min(mass@v, mass@(1-v)) < max(3., .025*len(r)):
                    continue
                a = np.c_[soft*eligible[:, None], mass*v]
                a[:, j] = mass*(1-v)
                starts.append(initial(r, e, ch, a, penalty, prev[0], j))
        win = None
        for st in starts:
            fixed, wf = update(r, e, ch, st, False, penalty, ex)
            if not acceptable(fixed, wf, ex, r.shape[1]):
                continue
            joint, wj = update(r, e, ch, st, True, penalty, ex)
            if not acceptable(joint, wj, ex, r.shape[1]):
                continue
            if min(fixed[2], joint[2]) <= 2.*k:
                continue
            pairs.append((fixed, joint))
            value = .5*(fixed[2]+joint[2])
            if win is None or value > win:
                win, guide = value, (fixed, wf)
        if win is None:
            break  # Unsupported daughters merge back into the previous supported level.
    return pairs


def blocks(ch, b):
    flag = np.zeros(b, bool)
    if len(ch) == 1:
        flag[:b//2] = True
    else:
        for l, h in ch[::2]:
            flag[l:h] = True
    return flag


def held_inputs(r, t, assignment):
    m = t > 0
    j = m & assignment
    score = m & ~assignment
    ae = np.sum(t, axis=1, where=j)
    ar = np.sum(r, axis=1, where=j)
    a = np.divide(ar, ae, out=np.zeros_like(ae), where=ae > 0)
    ok = (j.sum(axis=1) >= 2) & (score.sum(axis=1) >= 2) & (a > 0)
    return a, ok, j, score


def held_post(r, e, assign, model):
    x = lr_from_prefix(prefix(np.where(assign, r, 0.)), prefix(np.where(assign, e, 0.)), model[0]) + np.log(model[1])
    return x-logsumexp(x, axis=1, keepdims=True)


def factors(templates, b):
    t = template_matrix(templates, b)
    r = (1 + F[None, :, None]*np.expm1(LOG2*t[:, None, :])).reshape(len(templates)*len(F), b)
    return np.vstack((np.ones((1, b)), r))


def predictive(r, e, score, logpost, fac):
    ii, jj = np.nonzero(score)
    total = 0.
    for q in range(0, len(ii), 16384):
        i, j = ii[q:q+16384], jj[q:q+16384]
        means = e[i, j, None]*fac[:, j].T
        raw = r[i, j, None]
        terms = xlogy(raw, means)-means-gammaln(raw+1.)
        total += logsumexp(logpost[i]+terms, axis=1).sum()
    return float(total)


def held_scores(d, rows, cal, pairs):
    fs = [[factors(m[0], d.b) for m in pair] for pair in pairs]
    sums = np.zeros((len(pairs), 2))
    scored = spots = supported_spots = 0
    flag = blocks(d.ch, d.b)
    rows = rows[~(d.ref[rows] | cal[7][rows])]
    used_folds = [False, False]
    for rr in batches(rows, d.b):
        r, t, _ = d.pair(rr, cal[0])  # No held-row depth, centering, or observed scoring-count gate.
        supported = np.zeros(len(rr), bool)
        for j, assign in enumerate((flag, ~flag)):
            a, ok, aa, ss = held_inputs(r, t, assign)
            supported |= ok
            if not np.any(ok):
                continue
            used_folds[j] = True
            spots += int(ok.sum())
            r0, e, aa, ss = r[ok], a[ok, None]*t[ok], aa[ok], ss[ok]
            scored += int(ss.sum())
            for i, pair in enumerate(pairs):
                for k, m in enumerate(pair):
                    lp = held_post(r0, e, aa, m)
                    sums[i, k] += predictive(r0, e, ss, lp, fs[i][k])
        supported_spots += int(supported.sum())
    folds = int(sum(used_folds))
    return (sums/scored if scored else None), scored, folds, spots, supported_spots


def perturbation_check():
    t = np.array([[2., 2., 3., 3.]])
    r = np.array([[2., 2., 0., 1.]])
    v = r.copy()
    v[:, 2:] += 7
    flag = np.array([True, True, False, False])
    m = ((((0, 4, .5, 0.),),), np.r_[.4, np.full(4, .15)], 0.)
    a, ok, j, sc = held_inputs(r, t, flag)
    b, ko, k, cs = held_inputs(v, t, flag)
    e, ee = a[:, None]*t, b[:, None]*t
    p, q = held_post(r, e, j, m), held_post(v, ee, k, m)
    f = factors(m[0], 4)
    if (not all(np.array_equal(i, l) for i, l in ((a, b), (ok, ko), (j, k), (sc, cs), (p, q), (e, ee)))
            or not bool(ok[0]) or predictive(r, e, sc, p, f) == predictive(v, ee, cs, q, f)):
        raise RuntimeError('held-out scoring-only separation check failed')


def split_spots(d):
    # Canonical order only; strata prevent avoidable loss of supplied training calibration.
    train, select, audit = [], [], []
    for isref in (False, True):
        rr = d.rows[d.ref[d.rows] == isref]
        for j, row in enumerate(rr):
            dest = select if j % 5 == 2 else audit if j % 5 == 4 else train
            dest.append(row)
    rank = np.empty(d.s, int)
    rank[d.rows] = np.arange(d.s)
    return tuple(np.array(sorted(x, key=lambda i: rank[i]), dtype=int) for x in (train, select, audit))


def comparison_record(invocations):
    return dict(comparison_invocations=invocations, training_spots=0, training_fit_spots=0,
                training_normal=0, training_split_seed_spots=0, selection_spots=0,
                selection_supported_spots=0, selection_scored_entries=0, audit_spots=0,
                audit_supported_spots=0, training_split_candidates=0, split_eligible=False,
                attempted=False, comparisons_performed=0, distinct_templates=False,
                distinct_template_pairs=0, accepted_changes=0, selected_clones=0,
                audit_folds=0, audit_spot_folds=0, audit_scored_entries=0, audit_support_entries=0)


def comparison(d):
    rec = comparison_record(1)
    train, select, audit = split_spots(d)
    cal = calibration(d, train, False)
    tr, r, e, _ = fit_counts(d, train, cal)
    ex = e.sum(axis=1, dtype=float)
    train_support = split_seed_support(ex)
    pairs = search(r, e, d.ch)
    del r, e
    sz = np.asarray([len(p[0][0]) for p in pairs])
    val, nsel, _, _, ssel = held_scores(d, select, cal, pairs)
    if val is not None:
        pick = int(np.argmax(val.mean(axis=1)-.002*sz))
    else:
        one = np.flatnonzero(sz == 1)
        pick = int(one[np.argmax([pairs[i][1][2] for i in one])]) if len(one) else 0
    fixed, joint = pairs[pick]
    # Score only the selection-frozen pair. Separately keep the available split support denominator.
    scores, n, nf, ns, nas = held_scores(d, audit, cal, [(fixed, joint)])
    eligible = bool(train_support and nsel > 0 and n > 0)
    margin = float(scores[0, 1]-scores[0, 0]) if eligible and sz[pick] >= 2 and scores is not None else None
    attempt = margin is not None and bool(np.isfinite(margin))
    distinct = attempt and different_templates(fixed, joint, d.b)
    accepted = sum(different_templates(a, b, d.b) for (a, b), order in zip(pairs, sz) if order >= 2)
    rec.update(training_spots=len(train), training_fit_spots=len(tr), training_normal=int(cal[7].sum()),
               training_split_seed_spots=int(np.count_nonzero(ex >= 12.)), selection_spots=len(select),
               selection_supported_spots=ssel, selection_scored_entries=nsel, audit_spots=len(audit),
               audit_supported_spots=nas, training_split_candidates=int(np.sum(sz >= 2)), split_eligible=eligible,
               attempted=attempt, comparisons_performed=int(attempt), distinct_templates=distinct,
               distinct_template_pairs=int(distinct), accepted_changes=accepted,
               selected_clones=int(sz[pick]), audit_folds=nf, audit_spot_folds=ns, audit_scored_entries=n if attempt else 0,
               audit_support_entries=n)
    if attempt:
        rec['refit_minus_fixed_log_score_per_entry'] = margin
    return int(sz[pick]), rec


def different_templates(fixed, joint, b):
    return bool(np.any(np.abs(template_matrix(joint[0], b)-template_matrix(fixed[0], b)) > 1.e-8))


def production_pair(d, r, e, target, no_selection):
    if no_selection:
        target = 4
    pairs = search(r, e, d.ch, target)
    k = max(len(p[0][0]) for p in pairs)
    if no_selection:
        win = max(pairs, key=lambda p: p[1][2]-6*len(p[1][0]))
    else:
        win = max((p for p in pairs if len(p[0][0]) == k), key=lambda p: .5*(p[0][2]+p[1][2]))
    fixed, joint = win
    diff = abs(template_matrix(joint[0], d.b)-template_matrix(fixed[0], d.b))
    per_clone = diff.mean(axis=1) if diff.size else np.zeros(len(joint[0]))
    changed = int(np.count_nonzero(per_clone > 1.e-8))
    stat = dict(selected=int(len(joint[0])), eligible=int(len(joint[0])), changed=changed, threshold=1.e-8,
                statistic_min=float(np.min(per_clone)) if len(per_clone) else 0.,
                statistic_median=float(np.median(per_clone)) if len(per_clone) else 0.,
                statistic_max=float(np.max(per_clone)) if len(per_clone) else 0.,
                mean_absolute_change=float(diff.mean()) if diff.size else 0.)
    return fixed, joint, stat


def labels_and_model(d, rows, r, e, model):
    labels = np.full(d.s, -1, dtype=np.int32)
    w, _ = posterior(r, e, model)
    if model[0]:
        ww = w[:, 1:].reshape(len(r), len(model[0]), len(F)).sum(axis=2)
        best = np.argmax(ww, axis=1)
        own = ww[np.arange(len(r)), best]
        second = np.sort(np.c_[w[:, 0], ww], axis=1)[:, -2]
        good = (own >= .64) & (own-second >= .17) & (e.sum(axis=1, dtype=float) >= 12.)
        labels[rows[good]] = best[good]
    return labels, w


def history_runs(ch, represented, template):
    out = []
    for l, h in ch:
        ok = represented[l:h]
        if not len(ok):
            continue
        change = np.any(template[:, l+1:h] != template[:, l:h-1], axis=0)
        cuts = np.r_[l, np.flatnonzero(change | (ok[1:] != ok[:-1]))+l+1, h]
        prev = -1
        for a, b in zip(cuts[:-1], cuts[1:]):
            if represented[a]:
                out.append((int(a), int(b), prev != a))
                prev = b
    return out


def history_fit(rr, ee, nodes, uncertainty, starts, local_signal):
    # Ordered segments: common ancestor c evolves along each chromosome, then conditional terminal copies.
    # Emissions are cached for every clone/segment/scale/status/state, with identical nuisance grids.
    k, b = rr.shape
    states = np.arange(9)
    ancestors = np.arange(5)
    scales = np.array([.88, .94, 1., 1.06, 1.12])
    em = np.empty((k, len(scales), 2, b, len(states)))
    for i, scale in enumerate(scales):
        for j in (0, 1):
            copies = scale*states/(2+2*j)
            pred = ee[:, :, None]*(1-nodes[:, :, None]+nodes[:, :, None]*copies)
            gain = xlogy(rr[:, :, None], pred/ee[:, :, None])-(pred-ee[:, :, None])
            em[:, i, j] = gain/uncertainty[:, :, None]
    alternatives = [np.zeros(k, int), np.ones(k, int)]
    if k > 1:
        alternatives.extend(np.eye(k, dtype=int))
    fit, loc, boundary = [], [], []
    root_to_pre = .65*abs(ancestors-2)
    for hi, hist in enumerate(alternatives):
        shared_event = k > 1 and hi == 1
        common_states = states if shared_event else ancestors
        along = .5*abs(common_states[:, None]-common_states[None, :])
        if shared_event:
            # Double once on the incoming lineage, then charge any
            # pre-divergence copy change once, not once per descendant.
            post_step = .85*abs(2*ancestors[:, None]-common_states[None, :])
            root = np.min(root_to_pre[:, None]+post_step, axis=0)
        else:
            root = root_to_pre
        these, own = [], []
        for i in range(len(scales)):
            x = em[np.arange(k), i, hist]
            own.append(x.max(axis=-1).sum(axis=1))
            fac = np.zeros((b, len(common_states)))
            for g in range(k):
                terminal = common_states if shared_event else common_states*(1+hist[g])
                charge = .85*abs(terminal[:, None]-states[None, :])
                fac += (x[g, :, None, :]-charge[None, :, :]).max(axis=-1)
            total = 0.
            dyn = np.zeros(len(common_states))
            for j in range(b):
                if starts[j]:
                    total += float(dyn.max())
                    dyn = fac[j]-root
                else:
                    dyn = fac[j]-root+np.max(dyn[:, None]-along, axis=0)
            these.append(total+dyn.max()-.16*(i-2)**2)
        these = np.array(these)
        fit.append(float(logsumexp(these)-np.log(len(scales))))
        loc.append(np.max(own, axis=0))
        boundary.append(int(np.argmax(these)) in (0, len(scales)-1))
    h = np.asarray(alternatives, bool)
    fit = np.asarray(fit)
    loc = np.asarray(loc)
    p = np.full(k, np.nan)
    for i in range(k):
        if not local_signal[i]:
            continue
        w = h[:, i]
        # Balance ancestry classes, then attenuate contrast unsupported by clone-local emissions.
        lo = logsumexp(fit[w])-np.log(w.sum())-logsumexp(fit[~w])+np.log((~w).sum())
        local = loc[w, i].max()-loc[~w, i].max()
        weight = np.clip((abs(local)-.65)/4., 0., 1.) if np.sign(lo) == np.sign(local) else 0.
        if boundary[int(np.argmax(fit))]:
            weight = min(weight, .26)
        p[i] = .5+weight*(expit(lo/1.8)-.5)
    return p


def history(d, rows, r, e, labels, model, w, cal):
    ids = np.unique(labels[labels >= 0])
    ans = np.full(len(ids), np.nan)
    diag = dict(realized_clones=int(len(ids)), eligible_clones=int(len(ids)), offered_bin_clone_entries=0,
                common_support_bin_clone_entries=0, represented_bin_clone_entries=0, omitted_bin_clone_entries=0,
                local_history_signal_clones=0, finite_scores=0)
    if not len(ids):
        return ids, ans, diag
    p = np.zeros((len(rows), len(ids)*len(F)))
    for k, cid in enumerate(ids):
        sel = labels[rows] == cid
        wc = w[sel, 1+cid*len(F):1+(cid+1)*len(F)]
        p[sel, k*len(F):(k+1)*len(F)] = wc / np.maximum(wc.sum(axis=1, keepdims=True), 1.e-30)
    nr, ne = pool(r, e, p)
    rr = nr.reshape(len(ids), len(F), d.b).sum(axis=1)
    en = ne.reshape(len(ids), len(F), d.b)
    ee = en.sum(axis=1)
    common = (ee >= 5.).all(axis=0)
    diag['common_support_bin_clone_entries'] = len(ids)*int(common.sum())
    diag['offered_bin_clone_entries'] = int((ee > 0).sum())
    diag['omitted_bin_clone_entries'] = diag['offered_bin_clone_entries']
    if not cal[7].any():
        return ids, ans, diag
    tx = template_matrix(model[0], d.b)[ids]
    runs = history_runs(d.ch, common, tx)
    if len(runs) < 2:
        return ids, ans, diag
    l, h, starts = np.asarray(runs).T
    pr = prefix(rr)
    R = pr[:, h]-pr[:, l]
    pn = prefix(en.reshape(len(ids)*len(F), d.b))
    exposure = (pn[:, h]-pn[:, l]).reshape(len(ids), len(F), len(runs))
    E = exposure.sum(axis=1)
    f = (exposure * F[None, :, None]).sum(axis=1)/E
    vd = (exposure*(F[None, :, None]-f[:, None, :])**2).sum(axis=1)/E
    pv = np.r_[0., np.cumsum(cal[5]+cal[6]*LOG2**2)]
    u = 1.+E*((pv[h]-pv[l])/(h-l)+.2*vd)
    # Require local nonneutral evidence. The other clone cannot confer history support.
    gain = (xlogy(R, np.maximum(R/E, 1.e-30))-(R-E))/u
    signal = (E.sum(axis=1) >= 45.) & (gain.sum(axis=1) >= 2.) & np.any((abs(tx[:, l]) >= .249) & (gain >= .65), axis=1)
    diag['local_history_signal_clones'] = int(signal.sum())
    if not signal.any():
        return ids, ans, diag
    ans = history_fit(R, E, f, u, starts, signal)
    # Each disjoint fitted run contributes only its actual bin-by-clone slices.
    represented = sum(int(np.count_nonzero(ee[:, a:b] > 0.)) for a, b, _ in runs)
    diag['represented_bin_clone_entries'] = represented
    diag['omitted_bin_clone_entries'] -= represented
    diag['finite_scores'] = int(np.isfinite(ans).sum())
    return ids, ans, diag


def features(d):
    feat = np.full((d.s, 16), np.nan, np.float32)
    if not d.av:
        return feat
    hi, wi = d.image.shape[:2]
    uv = d.ixy
    ok = d.imask & np.isfinite(uv).all(axis=1) & (uv[:, 0] >= 0) & (uv[:, 1] >= 0) & (uv[:, 0] < wi) & (uv[:, 1] < hi)
    for i in d.rows[ok[d.rows]]:
        x, y = uv[i]
        p = []
        for radius in (7, 19):
            yy = np.rint(np.linspace(y-radius, y+radius, 9)).astype(int)
            xx = np.rint(np.linspace(x-radius, x+radius, 9)).astype(int)
            yy, xx = yy[(yy >= 0) & (yy < hi)], xx[(xx >= 0) & (xx < wi)]
            if min(len(yy), len(xx)) < 4:
                break
            rgb = (d.image[np.ix_(yy, xx)].astype(float)+1.)/256.
            od = -np.log(rgb)
            gray = od.mean(axis=2)
            if np.mean(gray > .12) < .25:
                break
            p.extend(od.mean(axis=(0, 1)))
            p.extend(od.std(axis=(0, 1)))
            p.extend([np.mean(abs(np.diff(gray, axis=1))), np.mean(abs(np.diff(gray, axis=0)))])
        if len(p) == 16:
            feat[i] = p
    j = np.isfinite(feat[:, 0])
    if np.any(j):
        a = np.median(feat[j], axis=0)
        m = np.maximum(.045, 1.4826*np.median(abs(feat[j]-a), axis=0))
        feat[j] = np.clip((feat[j]-a)/m, -5., 5.)
    return feat


def spatial_image(d, rel, call):
    supported = d._cna_spatial_support
    feat = features(d)
    valid = np.isfinite(feat[:, 0])
    coords = d.spatial & np.isfinite(d.coords).all(axis=1)
    out = rel.copy() if np.any(coords) else rel
    eligible = selected = changed = effective = 0
    values = []
    mean_sum = 0.
    for sec in np.unique(d.sec[coords]):
        ix = d.rows[(coords & (d.sec == sec))[d.rows]]
        if len(ix) < 2:
            continue
        pts = d.coords[ix]
        tree = cKDTree(pts)
        width = min(10, len(ix))
        nd, ni = tree.query(pts, k=width, workers=1)
        pos = nd[:, 1]
        pos = pos[(pos > 0) & np.isfinite(pos)]
        scale = float(np.median(pos)) if len(pos) else 1.
        coincident = None
        for h, i in enumerate(ix):
            keep = (ni[h] != h) & (ni[h] < len(ix))
            ds, js = nd[h, keep], ni[h, keep]
            if (len(ix) > width and len(ds) >= 8 and np.isfinite(ds[7])
                    and ds[7] == nd[h, -1]):
                tied_js = js[ds == ds[7]]
                if ds[7] == 0. and np.all(pts[tied_js] == pts[h]):
                    if coincident is None:
                        coincident = {}
                        for q, point in enumerate(pts):
                            group = coincident.setdefault(tuple(point), [])
                            if len(group) < 9:
                                group.append(q)
                    js = np.asarray(coincident[tuple(pts[h])], dtype=np.intp)
                    ds = np.zeros(len(js))
                else:
                    radius = np.nextafter(ds[7], np.inf)
                    js = np.asarray(tree.query_ball_point(pts[h], radius), dtype=np.intp)
                    delta = pts[js]-pts[h]
                    ds = np.hypot(delta[:, 0], delta[:, 1])
            keep = js != h
            ds, js = ds[keep], js[keep]
            nearest = np.lexsort((js, ds))[:8]
            num, den = np.zeros(d.b), np.zeros(d.b)
            atten = np.zeros(d.b)
            for dist, j in zip(ds[nearest], ix[js[nearest]]):
                if dist > 3*scale:
                    continue
                common = supported[i] & supported[j]
                if not np.any(common):
                    continue
                err = rel[i, common]-rel[j, common]
                w = np.exp(-.5*(dist/scale)**2-np.mean(np.minimum(err*err, 1.))/(2*.19**2))
                if w < .01:
                    continue
                damp = 1.
                if valid[i] and valid[j]:
                    dis = float(np.mean((feat[i]-feat[j])**2))
                    damp = .28+.72*np.exp(-.5*dis)
                    effective += int(w*(1-damp) > 1.e-7)
                den[common] += w
                atten[common] += w*damp
                num[common] += w*rel[j, common]
            take = den > 0.
            if not np.any(take):
                continue
            eligible += 1
            own = rel[i, take]
            delta = num[take]/den[take]-own
            alpha0 = .24*den[take]/(1.+den[take])
            alpha = alpha0*atten[take]/den[take]
            a = (own+alpha*delta).astype(np.float32)
            b = (own+alpha0*delta).astype(np.float32)
            out[i, take] = a
            shift = float(np.mean(abs(alpha-alpha0)))
            values.append(shift)
            selected += int(shift > 1.e-7)
            changed += int(np.any(a != b))
            mean_sum += float(np.mean(abs(a-b)))
    diag = dict(selected=selected, eligible=eligible, changed=changed, threshold=1.e-7,
                statistic_min=float(min(values)) if values else 0., statistic_median=float(np.median(values)) if values else 0.,
                statistic_max=float(max(values)) if values else 0., mean_absolute_change=mean_sum/max(1, eligible))
    return out, diag, int(valid.sum()), effective


def diagnostic(mid, data):
    print('[bioalgo-diagnostic] '+json.dumps(dict(stage='intervention', mechanism_id=mid, **data), allow_nan=False))


def readout(d, rows, r, e, model, cal):
    labels, w = labels_and_model(d, rows, r, e, model)
    ids, score, hist = history(d, rows, r, e, labels, model, w, cal)
    return dict(clone_labels=labels, wgd_clone_ids=ids, wgd_score=score), hist


def compute(d, paired=False):
    perturbation_check()
    if not np.any(d.d > 0):
        k, compare = 0, comparison_record(0)
    else:
        k, compare = comparison(d)
    cal = calibration(d, d.rows, True)
    used = cal[7]
    rr, r, e, offered = fit_counts(d, d.rows, cal)
    fixed, joint, intervention = production_pair(
        d, r, e, k, compare['selection_scored_entries'] == 0 and len(rr) >= 6)
    calls, hist = readout(d, rr, r, e, joint, cal)
    fixed_calls = readout(d, rr, r, e, fixed, cal)[0] if paired else None
    del r, e
    cna, call = relative(d, cal)
    cna, image, patches, edges = spatial_image(d, cna, call)
    diagnostic(0, intervention)
    diagnostic(1, image)
    removed = offered-len(rr)
    diagnostic(3, dict(eligible=offered, selected=removed, changed=removed))
    split_diag = dict(eligible=int(compare['split_eligible']), selected=compare['comparisons_performed'],
                      changed=compare['distinct_template_pairs'])
    if compare['attempted']:
        margin = compare['refit_minus_fixed_log_score_per_entry']
        split_diag.update(statistic_min=margin, statistic_median=margin, statistic_max=margin)
    diagnostic(4, split_diag)
    common = hist['common_support_bin_clone_entries'] if used.any() else 0
    diagnostic(5, dict(eligible=hist['offered_bin_clone_entries'], selected=common,
                       changed=common-hist['represented_bin_clone_entries']))
    summary = dict(worlds=1, spots=int(d.s), callable_bins=int(call.sum()), positive_depth=int(np.count_nonzero(d.d)),
                   reference_count=int(used.sum()), virtual_calibration_rows=0 if used.any() else int(cal[8]),
                   split_reference_folds=int(cal[9]), assigned_spots=int(np.count_nonzero(calls['clone_labels'] >= 0)),
                   fit_spots=int(len(rr)), valid_patches=int(patches), effective_directed_image_edges=int(edges), **compare, **hist)
    print('[cna-wgd-summary] '+json.dumps(summary, allow_nan=False))
    common_output = dict(relative_cna=cna, callable_mask=call, normal_reference_mask=used)
    out = dict(**common_output, **calls)
    return (out, dict(**common_output, **fixed_calls)) if paired else out


def write_prediction(path, out, shape):
    if (out['relative_cna'].shape != shape or out['callable_mask'].shape != shape
            or not np.isfinite(out['relative_cna']).all() or np.any(np.isinf(out['wgd_score']))):
        raise ValueError('invalid output invariants')
    with open(path, 'wb') as fd:
        np.savez_compressed(fd, **out)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--input', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--development-fixed-output',
                   help='development only: also write the same-start frozen arm to a separate standard archive')
    args = p.parse_args(argv)
    try:
        with np.load(args.input, allow_pickle=False) as f:
            d = Input(f)
        fixed_path = args.development_fixed_output
        if fixed_path is not None and os.path.realpath(fixed_path) == os.path.realpath(args.output):
            raise ValueError('development fixed output must be separate from joint output')
        paired = fixed_path is not None
        result = compute(d, paired=paired)
        shape = (d.s, d.b)
        del d
        if paired:
            out, fixed = result
            write_prediction(args.output, out, shape)
            write_prediction(fixed_path, fixed, shape)
        else:
            write_prediction(args.output, result, shape)
    except (ValueError, TypeError, OSError, KeyError, OverflowError) as ex:
        print('input or output rejected: '+str(ex), file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
