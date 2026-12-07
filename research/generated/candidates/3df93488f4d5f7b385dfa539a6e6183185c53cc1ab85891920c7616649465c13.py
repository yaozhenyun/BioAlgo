#!/usr/bin/env python3
"""Masked bin-relative expression and fixed-partition total-copy history contrast."""
import argparse
import heapq
import json
import sys
import warnings

import numpy as np
from scipy.spatial import cKDTree

LN2 = np.log(2.0)
DISP = 0.10
FLOOR = 0.045


def diag(stage, mid, **fields):
    print('[bioalgo-diagnostic] ' + json.dumps(dict(stage=stage, mechanism_id=mid, **fields), allow_nan=False), file=sys.stderr)


def tiles(n, size):
    for a in range(0, n, size):
        yield slice(a, min(n, a + size))


def med(x, axis=None):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmedian(x, axis=axis, overwrite_input=True)


def boolean(x, shape, key):
    if x.shape != shape or x.dtype.kind != 'b':
        raise ValueError(key + ' must be Boolean with the specified axes')
    return x


class RNA:
    def __init__(self, d):
        self.x = d['counts']
        if self.x.ndim != 2 or self.x.dtype.kind not in 'iu':
            raise ValueError('counts must be an integer spot by gene array')
        self.s, self.g = self.x.shape
        self.mask = boolean(d['count_mask'], self.x.shape, 'count_mask')
        self.ref = boolean(d.get('reference_mask', np.zeros(self.s, bool)), (self.s,), 'reference_mask')
        ids = d['bin_ids']
        if ids.ndim != 1:
            raise ValueError('bin_ids must be a vector')
        self.b = len(ids)
        for k, n in (('spot_ids', self.s), ('section_ids', self.s), ('gene_ids', self.g), ('chromosomes', self.g), ('starts', self.g), ('ends', self.g), ('bin_chromosomes', self.b), ('bin_starts', self.b), ('bin_ends', self.b), ('bin_gene_counts', self.b)):
            if d[k].shape != (n,):
                raise ValueError('invalid axis ' + k)
        mapping = d['gene_to_bin']
        if mapping.shape != (self.g,) or mapping.dtype.kind not in 'iu' or np.any(mapping < 0) or np.any(mapping >= self.b):
            raise ValueError('invalid gene_to_bin')
        counts = np.bincount(mapping.astype(np.intp, copy=False), minlength=self.b)
        if d['bin_gene_counts'].dtype.kind not in 'iu' or np.any(counts != d['bin_gene_counts']) or np.any((counts < 1) | (counts > 25)):
            raise ValueError('mapping and bin sizes disagree')
        bc = self.bin_chromosomes = d['bin_chromosomes']
        gs, ge, bs, be = (d[k] for k in ('starts', 'ends', 'bin_starts', 'bin_ends'))
        for a in (gs, ge, bs, be):
            if a.dtype.kind not in 'iuf' or not np.isfinite(a).all():
                raise ValueError('invalid genomic coordinates')
        if np.any(gs > ge) or np.any(bs > be):
            raise ValueError('inverted genomic interval')
        gc = d['chromosomes']
        for t in tiles(self.g, 65536):
            m = mapping[t]
            if np.any(bc[m] != gc[t]) or np.any(gs[t] < bs[m]) or np.any(ge[t] > be[m]):
                raise ValueError('inconsistent gene/bin interval')
        self.order = np.lexsort((d['gene_ids'], mapping))
        self.binmap = mapping[self.order]
        self.border = np.concatenate(([0], np.cumsum(counts, dtype=np.intp)))
        self.genome = np.lexsort((ids, be, bs, bc))
        chroms = bc[self.genome]
        cuts = 1 + np.flatnonzero(chroms[1:] != chroms[:-1])
        self.chrom = list(np.split(self.genome, cuts)) if self.b else []
        self.invdepth = np.zeros(self.s)
        self.fraction = np.zeros(self.s, np.float32)
        for r in tiles(self.s, 128):
            dep, num = np.zeros(r.stop-r.start, np.longdouble), np.zeros(r.stop-r.start, np.int64)
            for t in tiles(self.g, 2048):
                z, m = self.x[r, t], self.mask[r, t]
                if z.dtype.kind == 'i' and np.any((z < 0) & m):
                    raise ValueError('negative observed count')
                dep += z.sum(axis=1, where=m, dtype=np.longdouble)
                num += m.sum(axis=1)
            self.invdepth[r] = np.divide(num, dep, out=np.zeros_like(dep), where=dep > 0)
            if self.g:
                self.fraction[r] = num / self.g
        self.pos = self.invdepth > 0
        self.batch = max(1, min(128, 524288 // max(1, self.b)))

    def profile(self, rows):
        # Tiled masked medians, including singleton and assayed zeros.
        mu = np.zeros(self.g, np.float64)
        support = np.zeros(self.g, np.uint32)
        if not len(rows):
            return mu, support
        tw = max(1, min(512, 524288 // len(rows)))
        for t in tiles(self.g, tw):
            m = self.mask[rows, t]
            x = self.x[rows, t].astype(np.float64)
            x *= self.invdepth[rows, None]
            n = m.sum(axis=0)
            avg = np.divide(x.sum(axis=0, where=m), np.maximum(1, n))
            x[~m] = np.nan
            v = med(x, axis=0)
            mu[t] = np.where(v > 0, v, avg)
            support[t] = n
        return mu, support

    def sums(self, rows, mu, actual=None, bins=None):
        if bins is None:
            bins = slice(0, self.b)
        size = bins.stop - bins.start
        shape = (len(rows), size)
        obs, exp, quad = (np.zeros(shape, np.float64) for _ in range(3))
        n = np.zeros(shape, np.uint8)
        supported = np.zeros(shape, np.uint8) if actual is not None else None
        offset = self.border[bins.start]
        stop = self.border[bins.stop]
        for t in tiles(stop - offset, 2048):
            lo, hi = t.start + offset, t.stop + offset
            g = self.order[lo:hi]
            b = self.binmap[lo:hi]
            idx = np.r_[0, 1 + np.flatnonzero(b[1:] != b[:-1])]
            dest = b[idx].astype(np.intp, copy=False) - bins.start
            m = self.mask[np.ix_(rows, g)]
            x = self.x[np.ix_(rows, g)].astype(np.float64)
            x[~m] = 0
            obs[:, dest] += np.add.reduceat(x, idx, axis=1)
            v = mu[g]
            exp[:, dest] += np.add.reduceat(m * v, idx, axis=1)
            quad[:, dest] += np.add.reduceat(m * (v * v), idx, axis=1)
            n[:, dest] += np.add.reduceat(m, idx, axis=1, dtype=np.uint8)
            if supported is not None:
                supported[:, dest] += np.add.reduceat(m & actual[g], idx, axis=1, dtype=np.uint8)
        obs *= self.invdepth[rows, None]
        return obs, exp, quad, n, supported

    def pseudocount(self, rows, mu, actual=None, sample_count=None):
        # Same deterministic row/bin sample in both charts, different admission.
        vals = []
        if len(rows) and self.b:
            rr = rows[np.linspace(0, len(rows)-1, min(64, len(rows)), dtype=int)]
            bb = np.linspace(0, self.b-1, min(512, self.b), dtype=int)
            for b in bb:
                g = self.order[self.border[b]:self.border[b+1]]
                m = self.mask[np.ix_(rr, g)]
                e = (m * mu[g]).sum(axis=1)
                ok = (e > 0) & self.pos[rr]
                if actual is not None:
                    ok &= m.any(axis=1) & ~np.any(m & ~actual[g], axis=1)
                vals.extend(e[ok])
        if sample_count is not None:
            sample_count.append(len(vals))
        return max(0.05, 0.05 * float(np.median(vals))) if vals else 0.05

    def contrast(self, rows, mu, p, actual=None, bins=None):
        o, e, q, n, a = self.sums(rows, mu, actual, bins)
        var = e * self.invdepth[rows, None] + DISP * q
        call = (n > 0) & self.pos[rows, None]
        good = call & (n == a) if a is not None else call
        # VST working contrast and its null derivative; transfer both through
        # the anchored exact amplitude chart before any linear operations.
        u = e + p
        anchor = np.arcsinh(np.sqrt(u))
        r0 = (2 / LN2) * (np.arcsinh(np.sqrt(o + p)) - anchor)
        variance0 = var / (LN2 * LN2 * u * (1 + u))
        t = anchor + (LN2 / 2) * r0
        amplitude = (2 / LN2) * (np.log(np.sinh(t)) - np.log(np.sinh(anchor)))
        variance = np.maximum(FLOOR**2, variance0 * (1 + 1 / u))
        return amplitude, variance, call, good


def halves(chrom):
    return [part for c in chrom for part in np.array_split(c, min(2, len(c))) if len(part)]


def choose_reference(rna):
    positive = np.flatnonzero(rna.pos)
    supplied = np.flatnonzero(rna.ref & rna.pos)
    panel = supplied if len(supplied) else positive
    pilot, _ = rna.profile(panel)
    p = rna.pseudocount(panel, pilot)
    used = np.zeros(rna.s, bool)
    if not len(panel):
        return panel, used, pilot
    n = len(panel)
    score = np.full(n, np.nan)
    folds = np.full((n, 2), np.nan)
    arm_score = np.full(n, np.nan)
    left = np.concatenate(rna.chrom[::2]) if rna.chrom else np.zeros(0, int)
    right = np.concatenate(rna.chrom[1::2]) if len(rna.chrom) > 1 else np.zeros(0, int)
    arms = halves(rna.chrom) if len(supplied) >= 3 else []
    for sl in tiles(n, rna.batch):
        a, _, _, _ = rna.contrast(panel[sl], pilot, p)
        # Zero-depth rows excluded; unsupported pilot members do not vote.
        _, e, _, _, _ = rna.sums(panel[sl], pilot)
        a[e <= 0] = np.nan
        if len(supplied):
            offset = med(a.copy(), axis=1)
            score[sl] = offset
            if arms:
                peak = np.full(len(offset), np.nan)
                for block in arms:
                    v = med(a[:, block], axis=1) - offset
                    peak = np.fmax(peak, np.abs(v))
                arm_score[sl] = peak
        elif not rna.ref.any():
            a = np.abs(a)
            for j, f in enumerate((left, right)):
                if len(f):
                    folds[sl, j] = med(a[:, f], axis=1)
            score[sl] = med(a, axis=1)
    if len(supplied):
        def excess(x, floor):
            if not np.isfinite(x).any():
                return np.zeros(n)
            center = med(x.copy())
            sd = 1.4826 * med(np.abs(x - center))
            return np.nan_to_num(np.abs(x - center) / max(floor, sd), nan=0.0)
        bad = np.maximum(excess(score, 0.08), excess(arm_score, 0.10))
        keep = bad <= 3.5 if n >= 3 else np.ones(n, bool)
        minimum = (3*n + 3)//4
        if keep.sum() < minimum:
            keep[np.argsort(bad, kind='stable')[:minimum]] = True
        retained = panel[keep]
        used[retained] = True
    elif rna.ref.any():
        retained = panel
    else:
        ok = np.flatnonzero(np.isfinite(score))
        k = (3*len(ok) + 3)//4
        idx = ok[np.argsort(score[ok], kind='stable')[:k]] if len(ok) >= 4 else np.arange(n)
        retained = panel[idx]
        # A repeatable central panel is not enough: require an observable,
        # separated out-of-panel tail on both chromosome-disjoint views.
        if len(idx) >= 4 and n - len(idx) >= 2 and np.isfinite(folds).all() and len(left) >= 3 and len(right) >= 3:
            rank = [np.argsort(folds[:, j], kind='stable')[:len(idx)] for j in range(2)]
            agreement = min(np.intersect1d(z, idx).size / len(idx) for z in rank)
            tail = np.ones(n, bool)
            tail[idx] = False
            gaps = np.median(folds[tail], axis=0) - np.median(folds[idx], axis=0)
            if agreement >= 0.85 and np.all(gaps > 0.055) and np.median(score[idx]) < 0.28 and np.median(rna.fraction[retained]) >= 0.4:
                used[retained] = True
    return retained, used, pilot


def centers(a, valid, refs):
    out = np.zeros(a.shape[1], np.float64)
    if not len(refs):
        return out
    for t in tiles(a.shape[1], max(1, min(256, 524288 // len(refs)))):
        v = a[refs, t].copy()
        v[~valid[refs, t]] = np.nan
        out[t] = np.nan_to_num(med(v, axis=0), nan=0.0)
    return out


def center_rows(a, mask, base):
    v = a - base
    v[~mask] = np.nan
    row = np.nan_to_num(med(v.copy(), axis=1), nan=0.0)
    return np.where(mask, v - row[:, None], 0.0)


def scalar_prior(profile):
    known = profile[profile > 0]
    return max(0.018, min(0.12, 0.15 * float(np.median(known)))) if len(known) else 0.03


def fold_residuals(rna, train, test, cols, m, p, actual):
    rt, vt, ct, good = rna.contrast(train, m, p, actual)
    del vt, ct
    base = centers(rt, good, np.arange(len(train)))
    del rt, good
    re, ve, ce, good = rna.contrast(test, m, p, actual)
    del ce
    re = center_rows(re, good, base)
    z = np.maximum(0, re[:, cols]**2 - ve[:, cols])
    return z[good[:, cols]]


def null_floor(rna, refs):
    # Cross-fit conditional on once-selected membership, not reference selection.
    cap = min(48, 524288 // max(1, rna.b))
    cna_vals, strict_vals = [], []
    fallback_genes = tested_genes = 0
    genome_before = rna.genome.copy()
    chrom_sizes = tuple(group.size for group in rna.chrom)
    sampled_bins = 0
    if len(refs) >= 6 and rna.b and cap >= 2:
        bstep = max(1, rna.b // 512)
        # Numeric bin-axis order is for the calibration gathers only.
        cols = np.sort(rna.genome[::bstep][:768])
        sampled_bins = int(cols.size)
        for f in range(2):
            train, test = refs[f::2], refs[1-f::2]
            m, support = rna.profile(train)
            actual = (support > 0) & (m > 0)
            del support
            missing = int((~actual).sum())
            tested_genes += rna.g
            fallback_genes += missing
            mt = m.copy() if missing else m
            if missing:
                mt[~actual] = scalar_prior(m)
                m[~actual] = 0.
            p = rna.pseudocount(train, mt)
            ps = rna.pseudocount(train, m, actual) if missing else p
            train = train[np.linspace(0, len(train)-1, min(len(train), cap), dtype=int)]
            test = test[np.linspace(0, len(test)-1, min(len(test), cap), dtype=int)]
            cv = fold_residuals(rna, train, test, cols, mt, p, None)
            sv = fold_residuals(rna, train, test, cols, m, ps, actual) if missing else cv
            cna_vals.append(cv)
            strict_vals.append(sv)
            diag('baseline', 8+f, reference_count=len(train), genes=rna.g, zero_genes=missing)
            possible = len(test) * len(cols)
            diag('branch_coverage', 8+f, selected=int(cv.size), eligible=possible)
            diag('branch_coverage', 10 + f,
                 selected=int(sv.size), eligible=possible)
    else:
        # Count only sampled support, not potential support on skipped folds.
        for f in range(2):
            diag('baseline', 8+f, reference_count=0, genes=0, zero_genes=0)
            diag('branch_coverage', 8+f, selected=0, eligible=0)
            diag('branch_coverage', 10+f, selected=0, eligible=0)

    def reduce_floor(vals):
        if len(vals) != 2 or any(len(v) < 12 for v in vals):
            return FLOOR, 0
        return float(np.clip(1.4826 * np.sqrt(np.median(np.concatenate(vals))), FLOOR, 0.18)), 2

    floor, folds = reduce_floor(cna_vals)
    strict_floor, strict_folds = reduce_floor(strict_vals) if any(c is not s for c, s in zip(cna_vals, strict_vals)) else (floor, folds)
    cna_n = sum(int(v.size) for v in cna_vals)
    strict_n = sum(int(v.size) for v in strict_vals)
    diag('intervention', 8, selected=fallback_genes, eligible=tested_genes, changed=fallback_genes)
    diag('intervention', 9, selected=cna_n-strict_n, eligible=cna_n, changed=cna_n-strict_n)
    diag('null_calibration', 0, folds=folds, band_median=floor)
    diag('null_calibration', 7, folds=strict_folds, band_median=strict_floor)

    moved = int(np.count_nonzero(rna.genome != genome_before))
    foreign_groups = 0
    groups_equal = chrom_sizes == tuple(group.size for group in rna.chrom)
    start = 0
    for width, group in zip(chrom_sizes, rna.chrom):
        original = genome_before[start:start + width]
        if not np.array_equal(group, original):
            groups_equal = False
            if width and group.size and np.any(rna.bin_chromosomes[group] != rna.bin_chromosomes[original[0]]):
                foreign_groups += 1
        start += width
    diag('intervention', 31, selected=sampled_bins, eligible=int(rna.b),
         changed=moved, statistic_max=foreign_groups)
    if moved or not groups_equal:
        raise ValueError('null calibration changed genomic bin order or chromosome groups')
    return floor, strict_floor


def pool(a, precision, prev, nxt):
    # Sentinel indexing uses the original row at a chromosome boundary;
    # the sentinel edge gets exactly zero weight.
    w1 = 0.55 * precision[:, prev[0]] * prev[1]
    w2 = 0.55 * precision[:, nxt[0]] * nxt[1]
    sw = precision + w1 + w2
    den = np.maximum(sw, 1e-12)
    out = (a*precision + a[:, prev[0]]*w1 + a[:, nxt[0]]*w2) / den
    se = np.sqrt(precision + 0.55*(w1+w2)) / den
    # Partial dependence protection for heterogeneous neighboring bins.
    se = np.maximum(se, 0.75 / np.sqrt(np.maximum(precision, 1e-12)))
    return out, se, precision / den


def pool_indices(rna):
    a = np.arange(rna.b)
    b = a.copy()
    c = a.copy()
    for g in rna.chrom:
        b[g[1:]] = g[:-1]
        c[g[:-1]] = g[1:]
    return (b, a != b), (c, a != c)


def block_index(chrom):
    chunks = sorted(enumerate(chrom), key=lambda x: (-len(x[1]), x[0]))[:32]
    while len(chunks) < 32 and chunks:
        j = max(range(len(chunks)), key=lambda i: len(chunks[i][1]))
        c, g = chunks[j]
        if len(g) < 4:
            break
        l, r = np.array_split(g, 2)
        chunks[j:j+1] = [(c,l), (c,r)]
    chunks.sort(key=lambda x: x[0])
    return [b for _, b in chunks]


def features(rna, a, var, rows):
    blocks = block_index(rna.chrom)
    f = np.zeros((len(rows), len(blocks)), np.float32)
    w = np.zeros_like(f)
    for t in tiles(len(rows), rna.batch):
        aa, vv = a[rows[t]], var[rows[t]]
        for j, b in enumerate(blocks):
            v = vv[:, b]
            p = np.divide(1., v, out=np.zeros_like(v), where=v > 0)
            sw = p.sum(axis=1)
            f[t,j] = (p * np.clip(aa[:, b], -2.5, 2.5)).sum(axis=1) / np.maximum(sw, 1e-12)
            neff = sw**2 / np.maximum((p*p).sum(axis=1), 1e-12)
            w[t,j] = sw / np.maximum(1, neff / 4)
    return f, w, blocks


def dist(f, w, r, proto, sub):
    # f/w indexed by the candidate spot set, never spot pairs.
    x = f[r][:, sub]
    q = w[r][:, sub] * np.isfinite(proto[sub])
    den = q.sum(axis=1)
    num = (q * (x - np.nan_to_num(proto[sub]))**2).sum(axis=1)
    return np.divide(num, den, out=np.full(len(r), np.inf, np.float32), where=den > 0)


def proto_fit(f, w, rows):
    num = np.zeros(f.shape[1])
    den = num.copy()
    for t in tiles(len(rows), 4096):
        z, p = f[rows[t]], np.minimum(w[rows[t]], 240.)
        num += (z*p).sum(axis=0, dtype=np.float64)
        den += p.sum(axis=0, dtype=np.float64)
    return np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0).astype(np.float32)


def clustered(rna, a, var, rows):
    lab = np.full(rna.s, -1, np.int32)
    if not len(rows) or not rna.b:
        return lab
    f, w, blocks = features(rna, a, var, rows)
    u = len(blocks)
    full = np.arange(u)
    views = (full[::2], full[1::2])
    candidate = np.zeros(len(rows), bool)
    for t in tiles(len(rows), 4096):
        x, p = np.abs(f[t]), w[t]
        peak = ((x >= 0.16) & (x*np.sqrt(p) >= 1.35)).sum(axis=1)
        power = (p*np.maximum(x-0.08, 0)**2).sum(axis=1)
        candidate[t] = (peak >= min(2,u)) & (power >= 6.)
    rr = np.flatnonzero(candidate)
    minimum = max(4, min(40, int(np.ceil(0.025 * len(rr)))))
    if len(rr) < minimum:
        return lab
    leaves = [rr]
    j = attempts = 0
    while j < len(leaves) and len(leaves) < 8 and attempts < 15:
        group = leaves[j]
        tr, te = views
        if len(group) < 2*minimum or not len(te):
            j += 1
            continue
        attempts += 1
        parent = proto_fit(f,w,group)
        distance = np.concatenate([dist(f,w,group[t],parent,tr) for t in tiles(len(group),4096)])
        finite = np.flatnonzero(np.isfinite(distance))
        if len(finite) < 2*minimum:
            j += 1
            continue
        high = group[finite[np.argsort(distance[finite], kind='stable')[-max(2,len(finite)//8):]]]
        p0, p1 = parent, proto_fit(f,w,high)
        split = None
        for _ in range(5):
            own = np.concatenate([dist(f,w,group[t],p1,tr) < dist(f,w,group[t],p0,tr) for t in tiles(len(group),4096)])
            split = (group[~own], group[own])
            if min(map(len, split)) < minimum:
                split = None
                break
            p0,p1 = [proto_fit(f,w,g) for g in split]
        if split is not None:
            delta = np.abs(p0-p1)
            if np.any(delta[tr] >= 0.15) and np.any(delta[te] >= 0.12):
                ok = True
                for g, p, other in ((split[0],p0,p1),(split[1],p1,p0)):
                    wins = evaluated = 0
                    for t in tiles(len(g),4096):
                        d0,d1 = dist(f,w,g[t],p,te),dist(f,w,g[t],other,te)
                        m = np.isfinite(d0) & np.isfinite(d1)
                        wins += int(np.count_nonzero(m & (d0 + 0.003 < d1)))
                        evaluated += int(m.sum())
                    ok &= evaluated >= minimum and wins >= 0.68 * len(g)
                if ok:
                    leaves[j:j+1] = split
                    continue
        j += 1
    prototypes = [proto_fit(f,w,g) for g in leaves]
    for t in tiles(len(rr),4096):
        r = rr[t]
        ds = np.column_stack([dist(f,w,r,p,full) for p in prototypes])
        best = np.argmin(ds, axis=1)
        d0 = ds[np.arange(len(r)),best]
        normal = dist(f,w,r,np.zeros(u,np.float32),full)
        ok = (d0 < 0.70*normal) & (d0 < 0.13)
        if len(leaves) > 1:
            second = np.partition(ds,1,axis=1)[:,1]
            ok &= d0 + 0.004 < 0.83*second
            for view in views:
                dv = np.column_stack([dist(f,w,r,p,view) for p in prototypes])
                ok &= (np.argmin(dv,axis=1)==best) & np.isfinite(dv[np.arange(len(r)),best])
        lab[rows[r[ok]]] = best[ok]
    for k in range(len(leaves)):
        match = lab == k
        if match.sum() < minimum:
            lab[match] = -1
    return lab


def clone_profiles(a, var, lab, ids):
    b = a.shape[1]
    y, se = np.zeros((len(ids), b),np.float32), np.zeros((len(ids), b),np.float32)
    for j,k in enumerate(ids):
        r = np.flatnonzero(lab == k)
        for t in tiles(b, max(1,min(256,524288//len(r)))):
            x, v = a[r,t].copy(), var[r,t]
            valid = v > 0
            v = np.divide(1., np.maximum(0.09**2,v), out=np.zeros_like(v),where=valid)
            x[~valid] = np.nan
            m = med(x.copy(),axis=0)
            scale = np.maximum(0.09,1.4826*med(np.abs(x-m),axis=0))
            x = np.where(valid,np.clip(x,m-2.5*scale,m+2.5*scale),0.)
            sw = v.sum(axis=0)
            n = sw**2 / np.maximum(1e-12,(v*v).sum(axis=0))
            good = valid.sum(axis=0) >= max(2,int(np.ceil(0.25*len(r))))
            y[j,t] = np.where(good,(v*x).sum(axis=0)/np.maximum(sw,1e-12),0.)
            se[j,t] = np.where(good,np.sqrt(0.07**2 + np.maximum(scale**2,n/np.maximum(sw,1e-12))/np.maximum(1,np.minimum(n,12))),0.)
    return y,se


def prepare_history(y, se, chrom):
    # Eligibility is fixed before choosing any cuts. Drop unsupported genomic
    # runs, not the worst fitting residuals of a proposed history.
    eligible = se > 0
    original = eligible.sum(axis=1)
    present = np.any(eligible,axis=0)
    heap = []
    for ci,g in enumerate(chrom):
        gg = np.flatnonzero(present[g])
        if not len(gg):
            continue
        for part in np.split(gg,1+np.flatnonzero(np.diff(gg)>1)):
            start,end = int(part[0]),int(part[-1])+1
            mass = int(eligible[:,g[start:end]].sum())
            heapq.heappush(heap,(-mass,ci,start,end))
    kept = [heapq.heappop(heap)[1:] for _ in range(min(128,len(heap)))]
    queue = []

    def offer(ci,l,r):
        if r-l < 4:
            return
        ss = se[:,chrom[ci][l:r]]
        yy = y[:,chrom[ci][l:r]]
        w = np.divide(1.,ss**2,out=np.zeros_like(ss),where=ss>0).astype(np.float64)
        cp = np.cumsum(w,axis=1)
        cy = np.cumsum(w*yy,axis=1)
        wl,wr = cp[:,1:-2],cp[:,-1,None]-cp[:,1:-2]
        zl,zr = cy[:,1:-2],cy[:,-1,None]-cy[:,1:-2]
        gap = zl/np.maximum(wl,1e-12)-zr/np.maximum(wr,1e-12)
        power = (np.maximum(np.abs(gap)-0.09,0)**2*wl*wr/np.maximum(wl+wr,1e-12)).sum(axis=0)
        t = int(np.argmax(power))
        if power[t] > 5:
            heapq.heappush(queue,(-float(power[t]),ci,l,r,l+t+2))

    regions = set(kept)
    if len(regions) < 128:
        for ci,l,r in kept:
            offer(ci,l,r)
    while queue and len(regions) < 128:
        _,ci,l,r,k = heapq.heappop(queue)
        regions.remove((ci,l,r))
        regions.update(((ci,l,k),(ci,k,r)))
        offer(ci,l,k)
        offer(ci,k,r)
    intervals = sorted(regions)
    obs = np.zeros((len(y),len(intervals)))
    prec = np.zeros_like(obs)
    cells = np.zeros_like(obs,dtype=int)
    for j,(ci,l,r) in enumerate(intervals):
        g = chrom[ci][l:r]
        s = se[:,g]
        w = np.divide(1.,s**2,out=np.zeros_like(s),where=s>0)
        sw = w.sum(axis=1)
        cells[:,j] = (s>0).sum(axis=1)
        obs[:,j] = (w*y[:,g]).sum(axis=1)/np.maximum(sw,1e-12)
        prec[:,j] = np.where(sw>0,1/(0.085**2 + np.maximum(1,cells[:,j]/4)/np.maximum(sw,1e-12)),0)
    chrom_id = np.array([ci for ci,_,_ in intervals])
    unique = np.unique(chrom_id)
    fold = np.searchsorted(unique,chrom_id)%2 if len(unique)>1 else np.arange(len(intervals)) >= len(intervals)//2
    return obs,prec,cells,original,fold


def linkage(obs, prec):
    k = len(obs)
    active = {i: (obs[i],prec[i]) for i in range(k)}
    children = {}
    while len(active)>1:
        keys = sorted(active)
        opts = []
        for a,i in enumerate(keys):
            x,u = active[i]
            for j in keys[a+1:]:
                y,v = active[j]
                w = u*v/np.maximum(u+v,1e-12)
                d = float(np.sum(w*(x-y)**2)/w.sum()) if w.sum() else np.inf
                opts.append((d,i,j))
        _,i,j = min(opts)
        x,u = active.pop(i)
        y,v = active.pop(j)
        n = k+len(children)
        children[n] = (i,j)
        active[n] = ((x*u+y*v)/np.maximum(u+v,1e-12), u+v)
    return next(iter(active)),children


STATES = np.arange(9)
COPY_MEAN = np.log2((STATES+0.25)/2.25)
GRID = np.linspace(-1.1,0.5,9)
STEP = 0.85 * np.abs(STATES[:,None]-STATES[None,:])
DOUBLE = 0.85 * np.abs(2*STATES[:,None]-STATES[None,:])
EVENT = 2.5


def offsets(obs, prec):
    err = 0.5*(obs[:,None,:,None]-COPY_MEAN[None,None,None,:]-GRID[None,:,None,None])**2 * prec[:,None,:,None]
    objective = err.min(axis=-1).sum(axis=-1) / np.maximum((prec>0).sum(axis=1,keepdims=True),1)
    objective += 0.012*np.abs(GRID)[None,:]
    idx = objective.argmin(axis=1)
    # Closest competitive grid alternative, and a distant scale alias test.
    val = objective[np.arange(len(idx)),idx]
    separated = np.abs(GRID[None,:]-GRID[idx,None]) >= 0.38
    gap = np.min(np.where(separated,objective-val[:,None],np.inf),axis=1)
    return idx, np.clip(gap/0.65,0.08,1.)


def history_costs(obs, prec, shift, tree):
    root, children = tree
    k,m = obs.shape
    n = k+len(children)
    # Row zero=no event; each remaining row chooses exactly one edge whose
    # child is numbered row-1, including the virtual root-to-tree trunk.
    hit = np.eye(n,dtype=bool)
    emit = 0.5*prec[:,:,None]*(obs[:,:,None]-shift[:,None,None]-COPY_MEAN)**2
    descendants = [prec[i]>0 for i in range(k)]
    ancestry = [set([i]) for i in range(k)]
    for i in range(k,n):
        u,v = children[i]
        descendants.append(descendants[u] | descendants[v])
        ancestry.append(ancestry[u] | ancestry[v])
    work = {}
    for i in range(n):
        val = emit[i][None,:,:] if i<k else work.pop(children[i][0]) + work.pop(children[i][1])
        if i == root:
            normal = np.min(val+STEP[2],axis=-1)
            doubled = np.min(val+DOUBLE[2],axis=-1)
            out = np.where(np.r_[False,hit[i]][:,None],doubled,normal)
        else:
            transition = np.where(np.r_[False,hit[i]][:,None,None,None],DOUBLE,STEP)
            msg = np.min(val[:,:,None,:]+transition,axis=-1)
            work[i] = np.where(descendants[i][None,:,None],msg,0.)
    ancestors = np.array([[False]+[j in a for a in ancestry] for j in range(k)])
    return out, ancestors, descendants


def probability_fit(obs, prec, cells, original, fold, idx, alias, shared):
    k = len(obs)
    result = np.full(k,np.nan)
    margin = np.zeros(k)
    # Fix the full and fold contrast scales on the common fitted panel.
    masks = (np.ones(prec.shape[1],bool),fold==0,fold==1)
    panel_counts = tuple(max(1,int(np.count_nonzero(prec[:,mask]>0))) for mask in masks)
    for group in ([np.arange(k)] if shared else [np.array([j]) for j in range(k)]):
        o,p = obs[group],prec[group]
        tree = linkage(o,p)
        all_scores = []
        for diff in (0,-1,1):
            shift = GRID[np.clip(idx[group]+diff,0,8)]
            cost, ancestors, desc = history_costs(o,p,shift,tree)
            fits = []
            for mask,n in zip(masks,panel_counts):
                vec = cost[:,mask].sum(axis=1)
                possible = np.r_[True,[np.any(x[mask]) for x in desc]]
                vec[1:] += EVENT
                vec[~possible] = np.inf
                fits.append([(vec[~ar].min()-vec[ar].min())/n if np.any(p[j,mask]>0) else 0. for j,ar in enumerate(ancestors)])
            all_scores.append(fits)
        full,f0,f1 = np.asarray(all_scores[0])
        alt = np.asarray(all_scores)[1:,0,:]
        for j,g in enumerate(group):
            f = full[j]
            use = p[j]>0
            rep = cells[g].sum()/max(1,original[g])
            # Unsupported, highly compressed, scale-aliased or nonreplicated
            # evidence must not create a confident event call.
            span = np.ptp(o[j,use])
            shape = float(np.clip((span-0.12)/0.35,0,1))
            stability = 1. if np.all(alt[:,j]*f > 0) else 0.2
            fold_stability = 1. if min(f0[j]*f,f1[j]*f)>0 else 0.20
            attenuation = rep * alias[g] * shape * stability * fold_stability
            if rep < 0.8:
                attenuation = min(0.15,attenuation)
            margin[g] = f
            result[g] = 0.5 + 0.49*np.tanh(f/0.65)*attenuation
    return result,margin


def score_histories(a,var,lab,ids,rna,refs,mode):
    ans = np.full(len(ids),np.nan,np.float32)
    represented = before = 0
    fit = np.zeros(len(ids),bool)
    margins = np.zeros(0)
    if len(ids) and len(refs):
        y,se = clone_profiles(a,var,lab,ids)
        o,p,c,n,fold = prepare_history(y,se,rna.chrom)
        before = int(n.sum())
        fit = ((p>0).sum(axis=1)>=2) & (c.sum(axis=1)>=3)
        if fit.any():
            o,p,c,n = o[fit],p[fit],c[fit],n[fit]
            # Remove intervals with no observed cells after pruning clones.
            keep = np.any(p>0,axis=0)
            o,p,c = o[:,keep],p[:,keep],c[:,keep]
            represented = int(c[p>0].sum())
            idx,alias = offsets(o,p)
            pr,margins = probability_fit(o,p,c,n,fold[keep],idx,alias,mode=='shared')
            ans[fit] = pr
    diag('branch_coverage',4,selected=represented,eligible=before)
    fields = dict(selected=int(fit.sum()),eligible=len(ids),changed=int(np.count_nonzero(np.isfinite(ans))))
    if margins.size:
        fields.update(statistic_min=float(margins.min()), statistic_median=float(np.median(margins)), statistic_max=float(margins.max()))
    diag('intervention',4,**fields)
    return ans


def patches(d, section, mode):
    image = d.get('image_rgb')
    available = d.get('image_available', np.array(False))
    if available.shape != () or available.dtype.kind != 'b':
        raise ValueError('invalid image_available')
    if not bool(available) or mode=='off':
        return {}
    xy = d['image_coordinates']
    mask = boolean(d['image_mask'], (len(section),), 'image_mask')
    if image is None or image.ndim!=3 or image.shape[2]!=3 or image.dtype!=np.uint8 or xy.shape!=(len(section),2):
        raise ValueError('invalid aligned image')
    feat = {}
    h,w = image.shape[:2]
    ok = mask & np.isfinite(xy).all(axis=1)
    ok &= (xy[:,0]>=12)&(xy[:,0]<w-12)&(xy[:,1]>=12)&(xy[:,1]<h-12)
    for i in np.flatnonzero(ok):
        x,y = np.rint(xy[i]).astype(int)
        q = image[y-11:y+12,x-11:x+12].astype(np.float32)
        od = -np.log((q+1)/256.)
        if (np.mean(od,axis=2)>0.12).mean()<0.2 or np.mean(q.max(axis=2)<12)>0.2:
            continue
        values = []
        for rgb in (od[7:16,7:16],od):
            he = rgb @ np.array([0.65,0.70,0.29],np.float32)
            values.extend(rgb.mean(axis=(0,1)))
            values.extend([he.std(),np.abs(np.diff(he,axis=0)).mean(),np.abs(np.diff(he,axis=1)).mean()])
        feat[int(i)] = np.asarray(values,np.float32)
    if not feat:
        return feat
    ids = np.fromiter(feat,dtype=int)
    ix = ids[np.argsort(section[ids],kind='stable')]
    groups = np.split(ix,1+np.flatnonzero(section[ix[1:]]!=section[ix[:-1]]))
    for rows in groups:
        z = np.stack([feat[i] for i in rows])
        center = np.median(z,axis=0)
        scale = np.maximum(0.04,1.4826*np.median(np.abs(z-center),axis=0))
        z = np.clip((z-center)/scale,-4,4)
        if mode=='shuffle' and len(z)>1:
            z = np.roll(z,max(1,len(z)//3),axis=0)
        for i,v in zip(rows,z):
            feat[int(i)] = v
    return feat


def graph_update(cna, call, d, mode):
    s,b = call.shape
    xy = d.get('coordinates')
    selected = changed = edges = image_edges = image_changed = 0
    total_change = image_change = 0.
    if xy is None:
        xy = np.full((s,2),np.nan)
    if xy.shape!=(s,2):
        raise ValueError('invalid coordinates shape')
    valid = boolean(d.get('spatial_valid_mask',np.ones(s,bool)),(s,),'spatial_valid_mask') & np.isfinite(xy).all(axis=1)
    sec = d['section_ids']
    feat = patches(d,sec,mode) if b and call.any() else {}
    out = cna.copy() if b and np.count_nonzero(valid)>1 and call.any() else cna
    ii = np.flatnonzero(valid)
    ii = ii[np.argsort(sec[ii],kind='stable')]
    for rows in np.split(ii,1+np.flatnonzero(sec[ii[1:]]!=sec[ii[:-1]])):
        if out is cna or len(rows)<2:
            continue
        coords = xy[rows].astype(np.float64)
        scale = max(float(np.max(np.abs(coords))),1.)
        coords /= scale
        tree = cKDTree(coords)
        k = min(9,len(rows))
        # Sample spacing from nearest strictly positive distances, without
        # expanding tied-coordinate neighborhoods.
        rr = np.linspace(0,len(rows)-1,min(len(rows),1024),dtype=int)
        dd,_ = tree.query(coords[rr],k=k)
        nnd = np.min(np.where(dd>0,dd,np.inf),axis=1)
        nnd = nnd[np.isfinite(nnd)]
        radius = 2.2*np.median(nnd) if nnd.size else 0.
        for sl in tiles(len(rows),256):
            ds,js = tree.query(coords[sl],k=k)
            for loc,(distances,neighbors) in enumerate(zip(ds,js),start=sl.start):
                i = int(rows[loc])
                nn = (neighbors!=loc) & (distances<=radius)
                js0 = rows[neighbors[nn]]
                dx = distances[nn]
                if not len(js0):
                    continue
                base = np.zeros(b,np.float32)
                imp = np.zeros(b,np.float32)
                weight = np.zeros(b,np.float32)
                for j,dt in zip(js0,dx):
                    m = call[i]&call[j]
                    if not m.any():
                        continue
                    delta = cna[j,m]-cna[i,m]
                    rm = float(np.mean(np.minimum(delta*delta,1.)))
                    wr = np.exp(-rm/0.08)/(1 + (dt/max(radius,1e-15))**2)
                    if wr<0.08:
                        continue
                    fac = 1.
                    if i in feat and int(j) in feat:
                        dd = float(np.mean((feat[i]-feat[int(j)])**2))
                        fac = 0.25+0.75*np.exp(-dd/2.)
                        image_edges += int(fac<1.-1e-7)
                    edges += 1
                    base[m] += wr*delta
                    imp[m] += wr*fac*delta
                    weight[m] += wr
                if not weight.any():
                    continue
                # base normalization times attenuated pull: equivalently
                # normalized image weights times sum(image)/max(1,sum(base)).
                den = np.maximum(1,weight)
                update = (0.10*imp/den).astype(np.float32)
                pre_image = cna[i]+0.1*base/den
                out[i] = cna[i]+update
                dz = float(np.abs(out[i]-cna[i]).sum())
                iz = float(np.abs(out[i]-pre_image).sum())
                selected += 1
                changed += int(dz>0)
                image_changed += int(iz>1e-7)
                total_change += dz
                image_change += iz
    diag('branch_coverage',5,selected=len(feat),eligible=s)
    diag('branch_coverage',6,selected=image_edges,eligible=edges)
    diag('intervention',5,selected=selected,eligible=s,changed=changed,mean_absolute_change=total_change/max(1,int(call.sum())))
    diag('intervention',6,selected=selected,eligible=s,changed=image_changed,mean_absolute_change=image_change/max(1,int(call.sum())))
    return out


def estimate_relative_cna(rna, d, history_mode, image_mode):
    s,g,b = rna.s,rna.g,rna.b
    shape = (s,b)
    call = np.zeros(shape,bool)
    a = np.zeros(shape,np.float32)
    lab = np.full(s,-1,np.int32)
    retained, used, pilot = choose_reference(rna)
    refs = np.flatnonzero(used)
    pos = np.flatnonzero(rna.pos)
    ids = np.zeros(0,np.int32)
    scores = np.zeros(0,np.float32)
    scope = int(np.count_nonzero(rna.pos & (rna.ref if rna.ref.any() else True)))
    diag('intervention',0,selected=len(refs),eligible=scope,changed=(scope-len(refs) if rna.ref.any() else len(refs)))
    eligible = int(np.count_nonzero(rna.pos & ~used))
    floor, strict_floor = null_floor(rna, refs)
    if len(pos) and b:
        fitted,support = rna.profile(retained)
        actual = (support>0)&(fitted>0)
        del support
        mu = fitted.copy()
        mu[~actual] = scalar_prior(pilot)
        del pilot
        samples = []
        p = rna.pseudocount(pos, mu, sample_count=samples)
        diag('baseline',0,reference_count=len(refs),genes=g,median=float(np.median(mu)),mad=float(np.median(np.abs(mu-np.median(mu)))),zero_genes=int((~actual).sum()))
        v = np.zeros(shape,np.float32)
        # First two planes: working log2 amplitude and variance. Last place to
        # consume all-member calibrated evidence before strict history support.
        for sl in tiles(s,rna.batch):
            rows = np.arange(sl.start,sl.stop)
            amp,var,m,_ = rna.contrast(rows,mu,p)
            a[sl]=amp
            v[sl]=var
            call[sl]=m
        base = centers(a,call,refs if len(refs) else retained)
        prev,nxt = pool_indices(rna)
        entries = pulled = 0
        own_sum = amount = 0.
        for sl in tiles(s,rna.batch):
            m = call[sl]
            val = center_rows(a[sl],m,base)
            prec = np.where(m,1/v[sl],0)
            local,se,own = pool(val,prec,prev,nxt)
            band = 1.15*np.maximum(se,floor)
            out = np.where(m,np.sign(local)*np.maximum(np.abs(local)-band,0),0)
            entries += int(m.sum())
            own_sum += float(own[m].sum())
            pulled += int(np.count_nonzero(m & (np.abs(local.astype(np.float32)-out.astype(np.float32))>0)))
            amount += float(np.sum(np.abs(local-out),where=m))
            a[sl]=out
        diag('smoothing',1,entries=entries,mean_own_weight=own_sum/max(1,entries),half_window=1)
        diag('intervention',1,selected=entries,eligible=entries,changed=pulled,mean_absolute_change=amount/max(1,entries))
        del mu
        if len(refs):
            # No virtual CNA anchor or borrowed means may enter the clone fit.
            fitted[~actual] = 0.
            ps = rna.pseudocount(pos, fitted, actual, samples)
            rejected = samples[0] - samples[1]
            diag('intervention',7,selected=rejected,eligible=samples[0],changed=rejected)
            diag('branch_coverage',7,selected=samples[1],eligible=samples[0])
            h = np.zeros_like(a)
            hm = np.zeros_like(call)
            for sl in tiles(s,rna.batch):
                rows=np.arange(sl.start,sl.stop)
                amp,var,_,ok = rna.contrast(rows,fitted,ps,actual)
                h[sl]=amp
                hm[sl]=ok
                v[sl]=var
            hb = centers(h,hm,refs)
            for sl in tiles(s,rna.batch):
                m=hm[sl]
                val=center_rows(h[sl],m,hb)
                local,se,_=pool(val,np.where(m,1/v[sl],0),prev,nxt)
                h[sl]=np.where(m,local,0)
                v[sl]=np.where(m,np.maximum(se**2,strict_floor**2),0)
            del hm
            lab = clustered(rna,h,v,np.flatnonzero(rna.pos & ~used))
            ids = np.unique(lab[lab>=0])
            scores = score_histories(h,v,lab,ids,rna,refs,history_mode)
            del h
        del v
    else:
        diag('baseline',0,reference_count=0,genes=g,zero_genes=g)
        diag('smoothing',1,entries=0)
        diag('intervention',1,selected=0,eligible=0,changed=0)
    if not len(refs):
        diag('intervention',7,selected=0,eligible=0,changed=0)
        diag('branch_coverage',7,selected=0,eligible=0)
        diag('branch_coverage',4,selected=0,eligible=0)
        diag('intervention',4,selected=0,eligible=0,changed=0)
    assigned = int(np.count_nonzero(lab>=0))
    diag('intervention',3,selected=assigned,eligible=eligible,changed=assigned)
    a = graph_update(a,call,d,image_mode)
    if np.any(used & (lab >= 0)) or not np.array_equal(ids, np.unique(lab[lab >= 0])) or scores.shape != ids.shape:
        raise ValueError('inconsistent clone membership or WGD alignment')
    return dict(relative_cna=a,callable_mask=call,normal_reference_mask=used,clone_labels=lab,wgd_clone_ids=ids,wgd_score=scores)


def main(argv=None):
    ap=argparse.ArgumentParser()
    ap.add_argument('--input',required=True)
    ap.add_argument('--output',required=True)
    ap.add_argument('--history-mode',choices=('shared','independent'),default='shared')
    ap.add_argument('--image-mode',choices=('aligned','off','shuffle'),default='aligned')
    args=ap.parse_args(argv)
    try:
        # Materialize only approved named observations, once. No scenario or
        # truth fields (even if supplied inadvertently) are read.
        keys=('counts','count_mask','reference_mask','spot_ids','section_ids','gene_ids','chromosomes','starts','ends','bin_ids','gene_to_bin','bin_chromosomes','bin_starts','bin_ends','bin_gene_counts','coordinates','spatial_valid_mask','image_available','image_rgb','image_coordinates','image_mask')
        with np.load(args.input,allow_pickle=False) as fd:
            d={k:fd[k] for k in keys if k in fd.files}
        rna=RNA(d)
        payload=estimate_relative_cna(rna,d,args.history_mode,args.image_mode)
        del rna,d
        with open(args.output,'wb') as out:
            np.savez_compressed(out,**payload)
    except (KeyError,ValueError,TypeError,OSError,OverflowError) as exc:
        print('input or output rejected: '+str(exc),file=sys.stderr)
        return 2
    return 0


if __name__=='__main__':
    sys.exit(main())
