import argparse
import errno
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
import zipfile

os.environ['OPENBLAS_NUM_THREADS'] = '2'
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['MKL_NUM_THREADS'] = '2'
import numpy as np
from scipy.special import expit, logsumexp

MIB = 1 << 20
GIB = 1 << 30
IO_CHUNK = 4 * MIB
KEYS = ('counts', 'count_mask', 'gene_ids', 'gene_to_bin', 'bin_ids',
        'bin_chromosomes', 'bin_starts', 'bin_gene_counts', 'reference_mask',
        'coordinates', 'section_ids', 'spatial_valid_mask', 'image_available',
        'image_mask', 'image_coordinates', 'image_rgb')
ABLATIONS = (None, 'untrimmed', 'no-genomic', 'no-image', 'compact',
             'shuffle-image', 'fixed-rna-neighbors', 'history-null', 'local-history')


def diagnostic(stage, mechanism_id, **fields):
    vals = {}
    for k, v in fields.items():
        if isinstance(v, (int, np.integer)):
            vals[k] = int(v)
        elif v is not None and math.isfinite(float(v)):
            vals[k] = float(v)
    print('[bioalgo-diagnostic] ' + json.dumps(dict(stage=stage, mechanism_id=mechanism_id, **vals), allow_nan=False))


def rate(num, den):
    return num / den if den else None


def batch_rows(width, bytes_per_entry, cap=32):
    return max(1, min(cap, (24 * MIB) // max(1, width * bytes_per_entry)))


def require_space(directory, amount):
    free = shutil.disk_usage(directory).free
    if amount > free:
        raise OSError(errno.ENOSPC, f'CNA scratch/output requires {amount} additional bytes; {free} available')


def close_map(a):
    if isinstance(a, np.memmap):
        a._mmap.close()


class Storage:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.arrays = {}
        self.spill = False
        self.output_reserve = 0

    def stage(self, input_path):
        with zipfile.ZipFile(input_path, 'r') as archive:
            members = {f.filename: f for f in archive.infolist() if f.filename in {k + '.npy' for k in KEYS}}
            require_space(self.directory, sum(((m.file_size + 4095) // 4096) * 4096 for m in members.values()))
            for key in KEYS:
                member = members.get(key + '.npy')
                if member is None:
                    continue
                path = self.directory / ('raw-' + key + '.npy')
                with archive.open(member) as src, path.open('wb') as dst:
                    shutil.copyfileobj(src, dst, IO_CHUNK)
                self.arrays[key] = (np.load(path, mmap_mode='r', allow_pickle=False), path)

    def get(self, key, default=None):
        pair = self.arrays.get(key)
        return default if pair is None else pair[0]

    def allocate(self, key, shape, dtype):
        count = math.prod(shape)
        if not self.spill or not count:
            return np.empty(shape, dtype=dtype)
        path = self.directory / ('bin-' + key + '.npy')
        require_space(self.directory, count * np.dtype(dtype).itemsize + 8192 + self.output_reserve)
        a = np.lib.format.open_memmap(path, mode='w+', dtype=dtype, shape=shape)
        try:
            with path.open('r+b', buffering=0) as handle:
                if hasattr(os, 'posix_fallocate'):
                    try:
                        os.posix_fallocate(handle.fileno(), 0, path.stat().st_size)
                        self.arrays[key] = (a, path)
                        return a
                    except OSError as exc:
                        if exc.errno not in (errno.ENOSYS, errno.EINVAL, errno.EOPNOTSUPP):
                            raise
                handle.seek(a.offset)
                remaining = a.nbytes
                zeros = bytes(min(IO_CHUNK, remaining))
                while remaining:
                    written = handle.write(zeros[:min(len(zeros), remaining)])
                    if not written:
                        raise OSError(errno.EIO, 'Short CNA scratch allocation')
                    remaining -= written
        except BaseException:
            close_map(a)
            raise
        self.arrays[key] = (a, path)
        return a

    def release(self, key):
        pair = self.arrays.pop(key, None)
        if pair is not None:
            a, path = pair
            close_map(a)
            path.unlink()

    def close(self):
        for a, _ in self.arrays.values():
            close_map(a)
        self.arrays.clear()


def genomic_axis(chrom, starts):
    ids = np.arange(len(chrom), dtype=np.intp)
    order = np.lexsort((ids, starts, chrom))
    adjacent = chrom[order[1:]] == chrom[order[:-1]]
    if not len(order):
        return order, adjacent, []
    cuts = np.r_[0, np.flatnonzero(~adjacent) + 1, len(order)]
    return order, adjacent, [(int(a), int(b)) for a, b in zip(cuts[:-1], cuts[1:])]


def aggregate(store, gene_order, cuts, b):
    xg, mask = store.get('counts'), store.get('count_mask')
    s, g = xg.shape
    x = store.allocate('X', (s, b), np.float32)
    c = store.allocate('C', (s, b), np.uint16)
    calls = store.allocate('callable', (s, b), np.bool_)
    depth = np.zeros(s, dtype=np.float64)
    if g:
        step = batch_rows(g, 25)
        for a in range(0, s, step):
            sl = slice(a, min(s, a + step))
            observed = mask[sl, gene_order]
            counts = xg[sl, gene_order]
            np.copyto(counts, 0, where=~observed)
            xb = np.add.reduceat(counts, cuts, axis=1, dtype=np.float64)
            cb = np.add.reduceat(observed, cuts, axis=1, dtype=np.uint16)
            depth[sl] = np.sum(xb, axis=1, dtype=np.float64)
            x[sl] = xb
            c[sl] = cb
            calls[sl] = (cb > 0) & (depth[sl, None] > 0)
    return x, c, depth, calls


def fit_distribution(xg, mask, gene_order, depth, rows, prior):
    if not rows.size:
        return prior
    step = batch_rows(gene_order.size, 25)
    numerator = 0.25 * prior
    for a in range(0, rows.size, step):
        rr = rows[a:a + step]
        observed = mask[rr[:, None], gene_order]
        frac = np.zeros(observed.shape, dtype=np.float64)
        np.divide(xg[rr[:, None], gene_order], depth[rr, None], where=observed, out=frac)
        numerator += np.sum(frac, axis=0, dtype=np.float64)
    p = prior
    for _ in range(3):
        denominator = np.full(prior.shape, 0.25, dtype=np.float64)
        for a in range(0, rows.size, step):
            rr = rows[a:a + step]
            observed = mask[rr[:, None], gene_order]
            assay_mass = np.einsum('ig,g->i', observed, p, dtype=np.float64, optimize=False)
            denominator += np.einsum('ig,i->g', observed, 1.0 / assay_mass, dtype=np.float64, optimize=False)
        p = numerator / denominator
        p /= np.sum(p, dtype=np.float64)
    return p


def smooth_slab(centered, weights, cs, order, runs):
    raw = centered[:, order]
    w = weights[:, order]
    called = cs[:, order]
    total = np.zeros(raw.shape, dtype=np.float64)
    denom = np.zeros(raw.shape, dtype=np.float64)
    wr = raw * w
    for lo, hi in runs:
        for shift in range(-2, 3):
            if hi - lo <= abs(shift):
                continue
            target = slice(lo + max(-shift, 0), hi - max(shift, 0))
            source = slice(lo + max(shift, 0), hi - max(-shift, 0))
            kernel = 3 - abs(shift)
            total[:, target] += kernel * wr[:, source]
            denom[:, target] += kernel * w[:, source]
    out = raw.copy()
    np.divide(total, denom, out=out, where=denom > 0)
    out[~called] = np.nan
    return out, called & (denom > 0)


def project_and_denoise(mask, gene_order, cuts, p, x, c, depth, calls, bin_sizes,
                        order, runs, h, w, informed, smooth, report=False, selector=None):
    s, b = x.shape
    if not b:
        if report:
            diagnostic('intervention', 1, selected=0, eligible=0, changed=0, mean_absolute_change=0.0)
        return
    eligible = selected = changed = 0
    magnitude = 0.0
    step = min(batch_rows(gene_order.size, 10), batch_rows(b, 104))
    for a in range(0, s, step):
        sl = slice(a, min(s, a + step))
        observed = mask[sl, gene_order]
        exposure = np.add.reduceat(observed * p, cuts, axis=1, dtype=np.float64)
        d = np.sum(exposure, axis=1, dtype=np.float64)
        multiplier = np.divide(depth[sl], d, out=np.zeros_like(d), where=depth[sl] > 0)
        if selector is not None:
            selector.observe(sl, observed, exposure, d, multiplier, calls[sl])
        exposure *= multiplier[:, None]
        cs = calls[sl]
        known = cs & (exposure >= 2.0)
        informed[sl] = known
        weights = (c[sl] / bin_sizes) * (exposure / (exposure + 8.0))
        weights[~cs] = 0.0
        w[sl] = weights
        r = np.log2((x[sl].astype(np.float64) + 2.0) / (exposure + 2.0))
        for j in range(r.shape[0]):
            if np.any(known[j]):
                r[j] -= np.median(r[j, known[j]])
        r[~cs] = 0.0
        if smooth:
            value, active = smooth_slab(r, weights, cs, order, runs)
            stored = value.astype(np.float32)
            h[sl, order] = stored
            if report:
                diff = np.abs(stored[active].astype(np.float64) - r[:, order].astype(np.float32)[active])
                selected += int(np.count_nonzero(active))
                changed += int(np.count_nonzero(diff))
                magnitude += float(np.sum(diff, dtype=np.float64))
        else:
            r[~cs] = np.nan
            h[sl] = r
        if report:
            eligible += int(np.count_nonzero(cs))
    if report:
        diagnostic('intervention', 1, selected=selected, eligible=eligible, changed=changed,
                   mean_absolute_change=magnitude / max(1, eligible))


def column_profile(h, informed, members, min_members):
    b = h.shape[1]
    profile = np.full(b, np.nan, dtype=np.float64)
    supported = np.zeros(b, dtype=bool)
    if members.size < min_members:
        return profile, supported
    stride = max(1, min(64, (16 * MIB) // (32 * members.size)))
    for a in range(0, b, stride):
        bins = np.arange(a, min(b, a + stride), dtype=np.intp)
        good = np.sum(informed[members[:, None], bins], axis=0) >= min_members
        bins = bins[good]
        if bins.size:
            known = informed[members[:, None], bins]
            vals = h[members[:, None], bins].astype(np.float64)
            vals[~known] = np.nan
            profile[bins] = np.nanmedian(vals, axis=0)
            supported[bins] = True
    return profile, supported


def row_rms(h, informed, rows, profile, support, n=None, min_common=1):
    result = np.full(len(rows), np.inf, dtype=np.float64)
    step = batch_rows(h.shape[1], 24, cap=64)
    support_n = int(np.count_nonzero(support)) if support is not None else 0
    for a in range(0, len(rows), step):
        rr = rows[a:a + step]
        common = informed[rr]
        if support is not None:
            common &= support
        count = np.sum(common, axis=1, dtype=np.intp)
        needed = min_common if n is None else np.maximum(min_common, (np.minimum(n[rr], support_n) + 1) // 2)
        ok = count >= needed
        if not np.any(ok):
            continue
        diff = np.zeros(common.shape, dtype=np.float64)
        np.subtract(h[rr], profile, where=common, out=diff, dtype=np.float64)
        result[a:a + len(rr)][ok] = np.sqrt(np.einsum('ij,ij->i', diff, diff)[ok] / count[ok])
    return result


SELECT_EXPOSURE = 2.0  # expected counts per half-run
SELECT_EQUIVALENCE = 0.04  # squared fractional departure from pilot
SELECT_EXCESS = 0.01  # product of fractional departures from pilot
SELECT_Z = 1.645
SELECT_PRODUCT_LIMIT = math.isqrt(int(np.iinfo(np.int64).max))


def selector_runs(order, chromosomes):
    folds = ([], [])
    ordinal = 0
    for lo, hi in chromosomes:
        for a in range(lo, hi, 4):
            bins = list(order[a:min(a + 4, hi)])
            if len(bins) >= 2:
                bins += [len(order)] * (4 - len(bins))
                folds[ordinal % 2].append(bins)
                ordinal += 1
    return tuple(np.asarray(f, dtype=np.intp).reshape(-1, 4) for f in folds)


def conditional_fold_bounds(a, b, pa, pb, depth):
    """Return two marginal upper bounds and the concordance lower bound."""
    if depth > SELECT_PRODUCT_LIMIT:
        a, b = a.astype(object, copy=False), b.astype(object, copy=False)
    factorial = float(depth * (depth - 1))
    df = float(depth)
    ea, eb = df * pa, df * pb
    ra, rb = np.asarray(a, dtype=np.float64) / ea, np.asarray(b, dtype=np.float64) / eb
    ma = np.asarray(a * (a - 1), dtype=np.float64) / (factorial * pa * pa) - 2 * ra + 1
    mb = np.asarray(b * (b - 1), dtype=np.float64) / (factorial * pb * pb) - 2 * rb + 1
    cross = np.asarray(a * b, dtype=np.float64) / (factorial * pa * pb) - ra - rb + 1
    n = len(a)
    da, db = ra / pa, rb / pb  # diagonal of covariance before subtracting rank one
    ua, ub = ra - 1, rb - 1

    def bound(term, ga, gb, qa, qb, diag_trace, sign):
        # g=Q mu and q=Q v; Sigma=diag(da,db,...)-v v^T, v=(ra,rb,...).
        g_cov_g = (np.dot(da, ga * ga) + np.dot(db, gb * gb)
                   - (np.dot(ra, ga) + np.dot(rb, gb)) ** 2)
        trace = (diag_trace - 2 * (np.dot(da, qa * qa) + np.dot(db, qb * qb))
                 + (np.dot(ra, qa) + np.dot(rb, qb)) ** 2)
        jack = np.var(term, ddof=1) / n
        if not all(math.isfinite(t) for t in (g_cov_g, trace, jack)):
            return float('nan')
        var = (4 * max(0.0, g_cov_g) / df + 2 * max(0.0, trace) / factorial) / (n * n)
        return np.mean(term) + sign * SELECT_Z * math.sqrt(max(jack, var))

    return (bound(ma, ua, 0 * ub, ra, 0 * rb, np.dot(da, da), 1),
            bound(mb, 0 * ua, ub, 0 * ra, rb, np.dot(db, db), 1),
            bound(cross, ub / 2, ua / 2, rb / 2, ra / 2, 0.5 * np.dot(da, db), -1))


class ReferenceEvidence:
    def __init__(self, counts, gene_order, cuts, order, runs, enabled):
        self.counts, self.gene_order, self.cuts = counts, gene_order, cuts
        self.folds = selector_runs(order, runs) if enabled else ()
        self.active = enabled and all(len(f) >= 2 for f in self.folds)
        self.neutral = np.zeros(counts.shape[0], dtype=bool)
        self.eligible = self.tested = self.altered = 0

    def observe(self, sl, observed, mass, total_mass, archived_multiplier, calls):
        b = mass.shape[1]
        need = max(min(8, b), (b + 1) // 2)
        eligible = np.flatnonzero((archived_multiplier > 0) &
                                  (np.sum(calls & (mass * archived_multiplier[:, None] >= 2.0),
                                          axis=1) >= need))
        self.eligible += len(eligible)
        if not self.active or not len(eligible):
            return
        safe_max = np.iinfo(np.int64).max // len(self.gene_order)
        # Reuse the projection's mask gather. Gather the count plane only for pilot-eligible rows.
        raw = self.counts[(sl.start + eligible)[:, None], self.gene_order]
        np.copyto(raw, 0, where=~observed[eligible])
        safe = np.max(raw, axis=1) <= safe_max
        if np.all(safe):
            native = np.add.reduceat(raw, self.cuts, axis=1, dtype=np.int64)
        elif np.any(safe):
            native = np.add.reduceat(raw[safe], self.cuts, axis=1, dtype=np.int64)
        else:
            native = None
        k = 0
        for j, at in enumerate(eligible):
            if safe[j]:
                xb = native[k]
                depth = int(np.sum(xb, dtype=np.int64))
                k += 1
            else:
                xb = np.add.reduceat(raw[j].astype(object), self.cuts)
                depth = int(sum(xb))
            if depth <= 1 or not math.isfinite(total_mass[at]) or total_mass[at] <= 0:
                continue
            probs = np.empty(b + 1, dtype=np.float64)
            probs[:b] = mass[at] / total_mass[at]
            probs[b] = 0.0
            bins = np.empty(b + 1, dtype=xb.dtype)
            bins[:b], bins[b] = xb, 0
            results = []
            for f in self.folds:
                a0, b0, a1, b1 = f.T
                pa, pb = probs[a0] + probs[a1], probs[b0] + probs[b1]
                ea, eb = float(depth) * pa, float(depth) * pb
                take = (np.isfinite(ea) & np.isfinite(eb) &
                        (ea >= SELECT_EXPOSURE) & (eb >= SELECT_EXPOSURE))
                if np.count_nonzero(take) < 2:
                    break
                a = bins[a0[take]] + bins[a1[take]]
                b_half = bins[b0[take]] + bins[b1[take]]
                results.append(conditional_fold_bounds(a, b_half, pa[take], pb[take], depth))
            if len(results) != 2 or not all(math.isfinite(t) for r in results for t in r):
                continue
            self.tested += 1
            neutral = all(max(ua, ub) < SELECT_EQUIVALENCE for ua, ub, _ in results)
            altered = all(lower > SELECT_EXCESS for _, _, lower in results)
            if neutral and not altered:
                self.neutral[sl.start + at] = True
            elif altered and not neutral:
                self.altered += 1

    def admit(self):
        neutral = int(np.count_nonzero(self.neutral))
        attempt = self.eligible >= 8 and neutral >= 3 and self.altered >= 3
        used = self.neutral if attempt else np.zeros_like(self.neutral)
        selected = neutral if attempt else 0
        diagnostic('branch_coverage', 8, eligible=self.eligible, selected=self.tested)
        diagnostic('branch_applied', 8, selected=neutral, entries=neutral + self.altered)
        diagnostic('intervention', 8, eligible=self.eligible, selected=selected, changed=selected,
                   threshold=SELECT_EQUIVALENCE if attempt else None)
        return used


def select_reference(h, informed, depth, supplied, ablation, selector):
    used = np.zeros(len(depth), dtype=bool)
    positive = depth > 0
    if np.any(supplied):
        rows = np.flatnonzero(supplied & positive)
        used[rows] = True
        threshold = None
        if rows.size >= 5 and ablation != 'untrimmed':
            med, sup = column_profile(h, informed, rows, 1)
            d = row_rms(h, informed, rows, med, sup)
            defined = np.isfinite(d)
            if np.count_nonzero(defined) >= 5:
                median = np.median(d[defined])
                mad = np.median(np.abs(d[defined] - median))
                threshold = median + max(0.18, 3.0 * 1.4826 * mad)
                used[rows[defined & (d > threshold)]] = False
        chosen = int(np.count_nonzero(used))
        diagnostic('intervention', 0, selected=chosen, eligible=rows.size,
                   changed=rows.size - chosen, threshold=threshold)
        return used
    return selector.admit()


class Calibration:
    def __init__(self, p, used, h, w, informed):
        self.p, self.used = p, used
        self.h, self.w, self.informed = h, w, informed


def calibrate(store, gene_order, cuts, x, c, depth, calls, bin_sizes, order, runs, ablation):
    xg, mask = store.get('counts'), store.get('count_mask')
    h = store.allocate('H', x.shape, np.float32)
    w = store.allocate('W', x.shape, np.float32)
    informed = store.allocate('informed', x.shape, np.bool_)
    g = len(gene_order)
    smooth = ablation != 'no-genomic'
    supplied = store.get('reference_mask')
    selector = None if np.any(supplied) else ReferenceEvidence(
        xg, gene_order, cuts, order, runs, ablation != 'untrimmed')
    if g:
        v = fit_distribution(xg, mask, gene_order, depth, np.flatnonzero(depth > 0), np.full(g, 1.0 / g))
        project_and_denoise(mask, gene_order, cuts, v, x, c, depth, calls, bin_sizes,
                            order, runs, h, w, informed, smooth, selector=selector)
    else:
        v = np.empty(0, dtype=np.float64)
    used = select_reference(h, informed, depth, supplied, ablation, selector)
    del selector
    p = fit_distribution(xg, mask, gene_order, depth, np.flatnonzero(used), v)
    project_and_denoise(mask, gene_order, cuts, p, x, c, depth, calls, bin_sizes,
                        order, runs, h, w, informed, smooth, report=True)
    return Calibration(p, used, h, w, informed)


def coherent(values, support, adjacent):
    up = support & (values >= 0.16)
    down = support & (values <= -0.16)
    return np.any(adjacent & ((up[..., :-1] & up[..., 1:]) | (down[..., :-1] & down[..., 1:])), axis=-1)


def mixtures_reject(row, h, informed, n, profiles, best, runner):
    v, sup = profiles[best]
    common = informed[row] & sup
    if np.count_nonzero(common) < max(2, (min(n[row], np.count_nonzero(sup)) + 1) // 2):
        return False, 0.0
    alternate = None
    if runner is not None:
        other, other_sup = profiles[runner]
        both = common & other_sup
        need = max(2, (min(n[row], np.count_nonzero(sup), np.count_nonzero(other_sup)) + 1) // 2)
        if np.count_nonzero(both) >= need:
            common = both
            alternate = np.exp2(other[common])
    obs = h[row, common].astype(np.float64)
    best_log = v[common]
    best_linear = np.exp2(best_log)
    own = float(np.mean((obs - best_log) ** 2, dtype=np.float64))
    least = np.inf
    for other_linear in (1.0,) if alternate is None else (1.0, alternate):
        for f in (0.25, 0.50, 0.75):
            mix = np.log2(f * best_linear + (1.0 - f) * other_linear)
            least = min(least, float(np.mean((obs - mix) ** 2, dtype=np.float64)))
    gain = own - least
    return gain > 0.01, gain


def clone_discovery(cal, depth, order, adjacent):
    h, informed = cal.h, cal.informed
    s, b = h.shape
    labels = np.full(s, -1, dtype=np.int32)
    n = np.sum(informed, axis=1, dtype=np.intp)
    possible = np.flatnonzero(~cal.used & (depth > 0) & (n >= max(2, (b + 1) // 2)))
    is_seed = np.zeros(len(possible), dtype=bool)
    step = batch_rows(b, 20)
    for a in range(0, len(possible), step):
        rr = possible[a:a + step]
        is_seed[a:a + len(rr)] = coherent(h[rr[:, None], order].astype(np.float64), informed[rr[:, None], order], adjacent)
    rows = possible[is_seed]
    diagnostic('branch_coverage', 4, selected=rows.size, eligible=possible.size)
    cap = min(12, rows.size // 3)
    if cap == 0:
        diagnostic('intervention', 4, selected=0, eligible=0, changed=0, threshold=0.01)
        return labels, []
    seed_pos = int(np.argmax(row_rms(h, informed, rows, 0.0, None)))
    profiles = []
    nearest = np.full(rows.size, np.inf, dtype=np.float64)
    while len(profiles) < cap:
        row = rows[seed_pos]
        initial = (h[row].astype(np.float64), informed[row].copy())
        profiles.append(initial)
        nearest = np.minimum(nearest, row_rms(h, informed, rows, *initial, n=n, min_common=2))
        seed_pos = int(np.argmax(np.where(np.isfinite(nearest), nearest, -np.inf)))
        if not np.isfinite(nearest[seed_pos]) or nearest[seed_pos] <= 0.22:
            break
    for _ in range(5):
        dists = np.column_stack([row_rms(h, informed, rows, *p, n=n, min_common=2) for p in profiles])
        best = np.argmin(dists, axis=1)
        nearest_now = dists[np.arange(rows.size), best]
        new_profiles = []
        for j in range(len(profiles)):
            members = rows[(best == j) & (nearest_now <= 0.27)]
            if members.size >= 3:
                v, sup = column_profile(h, informed, members, 2)
                if coherent(v[order], sup[order], adjacent):
                    new_profiles.append((v, sup))
        profiles = new_profiles
        if not profiles:
            diagnostic('intervention', 4, selected=0, eligible=0, changed=0, threshold=0.01)
            return labels, []
    dists = np.column_stack([row_rms(h, informed, rows, *p, n=n, min_common=2) for p in profiles])
    tested = rejected = 0
    for at, row in enumerate(rows):
        ranking = np.argsort(dists[at], kind='stable')
        best = int(ranking[0])
        dist = dists[at, best]
        if dist > 0.27:
            continue
        runner = int(ranking[1]) if len(ranking) > 1 and np.isfinite(dists[at, ranking[1]]) else None
        if runner is not None and dists[at, runner] - dist <= 0.04:
            continue
        tested += 1
        failed, _ = mixtures_reject(row, h, informed, n, profiles, best, runner)
        if failed:
            rejected += 1
        else:
            labels[row] = best
    diagnostic('intervention', 4, selected=rejected, eligible=tested, changed=rejected, threshold=0.01)
    final = []
    for prev in range(len(profiles)):
        members = np.flatnonzero(labels == prev)
        if members.size < 3:
            labels[members] = -1
        else:
            labels[members] = len(final)
            final.append(column_profile(h, informed, members, 2))
    return labels, final


def history_blocks(cal, members, profile, support, normal_support, order, runs):
    h, informed = cal.h, cal.informed
    good = support & (normal_support >= 2)
    y, sigma, chromosome = [], [], []
    for group, (lo, hi) in enumerate(runs):
        for a in range(lo, hi, 4):
            cb = order[a:min(a + 4, hi)]
            cb = cb[good[cb]]
            if cb.size < 2:
                continue
            y.append(np.median(profile[cb]))
            mads = []
            for j in cb:
                fitted = members[informed[members, j]]
                mads.append(np.median(np.abs(h[fitted, j].astype(np.float64) - profile[j])))
            sigma.append(np.clip(0.12 + 1.4826 * np.median(mads), 0.15, 0.40))
            chromosome.append(group)
    y = np.asarray(y, dtype=np.float64)
    chromosome = np.asarray(chromosome, dtype=np.intp)
    if y.size < 6 or np.unique(chromosome[np.abs(y) >= 0.18]).size < 2:
        return None
    counts = np.bincount(chromosome)
    return y, np.asarray(sigma, dtype=np.float64), 1.0 / counts[chromosome]


def event_components(lam, doubled):
    n = np.arange(1, 9, dtype=np.float64)
    r = 4 if doubled else 2
    if doubled:
        t = np.arange(1, 5, dtype=np.float64)
        log_pre = -lam * np.abs(t - 2)
        log_cond = -lam * np.abs(n[None, :] - 2 * t[:, None])
        log_cond -= logsumexp(log_cond, axis=1, keepdims=True)
        log_edit = logsumexp(log_pre[:, None] - logsumexp(log_pre) + log_cond, axis=0)
    else:
        log_edit = -lam * np.abs(n - 2)
    off = n != r
    log_edit[off] += np.log(0.35) - logsumexp(log_edit[off])
    log_edit[~off] = np.log(0.65)
    f = np.repeat([0.75, 0.90, 1.0], 3)[:, None]
    offset = np.tile([-0.12, 0.0, 0.12], 3)[:, None]
    mu = offset + np.log2(1.0 - f + f * n[None, :] / r)
    return log_edit, mu


def expression_evidence(blocks, sigma_factor, components):
    y, sigma, weights = blocks
    sigma = sigma * sigma_factor
    log_edit, mu = components
    z = (y[:, None, None] - mu[None, :, :]) / sigma[:, None, None]
    log_density = -0.5 * z ** 2 - np.log(sigma[:, None, None]) - 0.5 * np.log(2.0 * np.pi)
    log_mix = logsumexp(log_density + log_edit, axis=2)
    return float(logsumexp(np.sum(weights[:, None] * log_mix, axis=0, dtype=np.float64)) - np.log(9.0))


def history_scores(cal, labels, profiles, order, runs, ablation):
    score = np.full(len(profiles), np.nan, dtype=np.float64)
    refs = np.flatnonzero(cal.used)
    blocks, ids = [], []
    if refs.size >= 2 and profiles:
        normal_support = np.zeros(cal.h.shape[1], dtype=np.intp)
        step = batch_rows(len(normal_support), 10)
        for a in range(0, len(refs), step):
            normal_support += np.sum(cal.informed[refs[a:a + step]], axis=0, dtype=np.intp)
        for k, (profile, support) in enumerate(profiles):
            members = np.flatnonzero(labels == k)
            evidence = history_blocks(cal, members, profile, support, normal_support, order, runs)
            if evidence is not None:
                blocks.append(evidence)
                ids.append(k)
    if ids:
        comparisons = []
        for lam, factor in ((0.8, 1.0), (1.2, 1.25)):
            h0 = event_components(lam, False)
            ell0 = np.array([expression_evidence(bl, factor, h0) for bl in blocks])
            if ablation == 'history-null':
                ell1 = ell0.copy()
            else:
                h1 = event_components(lam, True)
                ell1 = np.array([expression_evidence(bl, factor, h1) for bl in blocks])
            local = expit(ell1 - ell0)
            if ablation == 'local-history':
                pooled = local
            else:
                likelihoods = np.array([np.mean(ell0), np.mean(ell1),
                                        np.mean(np.logaddexp(ell0, ell1) - np.log(2.0))])
                regimes = likelihoods + np.log([0.25, 0.25, 0.50])
                probs = np.exp(regimes - logsumexp(regimes))
                pooled = probs[1] + probs[2] * local
            comparisons.extend([local, pooled])
        lo, hi = np.min(comparisons, axis=0), np.max(comparisons, axis=0)
        chosen = np.where(lo > 0.5, lo, np.where(hi < 0.5, hi, 0.5))
        score[ids] = 0.5 + 0.8 * (chosen - 0.5)
    delta = np.abs(score[ids] - 0.5)
    diagnostic('intervention', 5, selected=len(ids), eligible=len(profiles),
               changed=np.count_nonzero(delta), mean_absolute_change=float(np.sum(delta)) / max(1, len(profiles)))
    return score


def image_centers(store, s, ablation):
    empty = np.empty(0, dtype=np.intp)
    available = store.get('image_available')
    rgb = store.get('image_rgb')
    xy = store.get('image_coordinates')
    mask = store.get('image_mask')
    if (ablation == 'no-image' or available is None or not bool(available.item()) or
            rgb is None or not rgb.size or xy is None or mask is None):
        return empty, empty, empty
    ids = np.flatnonzero(mask & np.all(np.isfinite(xy), axis=1))
    x = np.floor(xy[ids, 0].astype(np.float64) + 0.5)
    y = np.floor(xy[ids, 1].astype(np.float64) + 0.5)
    r = 32
    valid = (x >= r) & (y >= r) & (x < rgb.shape[1] - r) & (y < rgb.shape[0] - r)
    return ids[valid], x[valid].astype(np.intp), y[valid].astype(np.intp)


def patch(rgb, x, y, radius):
    return rgb[y - radius:y + radius + 1, x - radius:x + radius + 1]


def resize_indices(side):
    p = np.clip((np.arange(96, dtype=np.float64) + 0.5) * (side / 96.0) - 0.5, 0.0, side - 1.0)
    lo = np.floor(p).astype(np.intp)
    hi = np.minimum(lo + 1, side - 1)
    return lo, hi, (p - lo).astype(np.float32)


def image_tensor(crop, interpolation):
    lo, hi, fraction = interpolation
    source = crop.astype(np.float32)
    k = fraction[:, None, None]
    vertical = (1.0 - k) * source[lo] + k * source[hi]
    k = fraction[None, :, None]
    image = (1.0 - k) * vertical[:, lo] + k * vertical[:, hi]
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    return ((image / np.float32(255.0) - mean) / std).transpose(2, 0, 1)


def resnet_features(rgb, ids, xx, yy, out):
    sys.path.insert(0, '/opt/bioalgo-vision/site')
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession('/opt/bioalgo-vision/resnet18-v1-7-pooled.onnx',
                                   sess_options=options, providers=['CPUExecutionProvider'])
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    ok = np.ones(ids.size, dtype=bool)
    tensor = np.empty((16, 3, 96, 96), dtype=np.float32)
    for scale, r in enumerate((16, 32)):
        interp = resize_indices(2 * r + 1)
        for a in range(0, len(ids), 16):
            b = min(a + 16, len(ids))
            for k in range(a, b):
                tensor[k - a] = image_tensor(patch(rgb, xx[k], yy[k], r), interp)
            raw = session.run([output_name], {input_name: tensor[:b - a]})[0]
            if raw.shape[0] != b - a or raw.size != (b - a) * 512:
                raise ValueError('Unexpected pooled ResNet-18 output shape')
            raw = raw.reshape((b - a, 512)).astype(np.float64)
            norms = np.linalg.norm(raw, axis=1)
            valid = (norms > 0) & np.isfinite(norms)
            ok[a:b] &= valid
            out[ids[a:b][valid], 512 * scale:512 * (scale + 1)] = raw[valid] / (np.sqrt(2.0) * norms[valid, None])
    return ok


def compact_descriptor(rgb, x, y):
    pieces = []
    for r in (16, 32):
        od = -np.log((patch(rgb, x, y, r).astype(np.float64) + 1.0) / 256.0)
        mean_channel = np.mean(od, axis=2)
        texture = np.concatenate((np.abs(np.diff(mean_channel, axis=0)).ravel(),
                                  np.abs(np.diff(mean_channel, axis=1)).ravel()))
        pieces.append(np.r_[np.mean(od, axis=(0, 1)), np.std(od, axis=(0, 1)), np.mean(texture), np.std(texture)])
    return np.concatenate(pieces) / np.log(256.0)


def feature_layer(store, s, ablation):
    ids, xx, yy = image_centers(store, s, ablation)
    usable = np.zeros(s, dtype=bool)
    diagnostic('branch_coverage', 3, selected=ids.size, eligible=s)
    if not ids.size:
        return None, usable, None, int(ids.size)
    rgb = store.get('image_rgb')
    features = None
    if ablation != 'compact':
        features = store.allocate('encoder', (s, 1024), np.float32)
        try:
            ok = resnet_features(rgb, ids, xx, yy, features)
        except MemoryError:
            raise
        except Exception:
            store.release('encoder')
            features = None
        else:
            usable[ids] = ok
    if features is None:
        features = store.allocate('compact', (s, 16), np.float32)
        for i, x, y in zip(ids, xx, yy):
            vec = compact_descriptor(rgb, x, y)
            norm = np.linalg.norm(vec)
            if np.isfinite(norm) and norm > 0.0:
                features[i] = vec / norm
                usable[i] = True
    feature_source = None
    if ablation == 'shuffle-image':
        feature_source = np.arange(s, dtype=np.intp)
        rows = np.flatnonzero(usable)
        if rows.size:
            sections = store.get('section_ids')
            rows = rows[np.lexsort((rows, sections[rows]))]
            cuts = np.r_[0, np.flatnonzero(sections[rows[1:]] != sections[rows[:-1]]) + 1, len(rows)]
            rng = np.random.Generator(np.random.PCG64(0))
            for a, b in zip(cuts[:-1], cuts[1:]):
                if b - a >= 2:
                    feature_source[rows[a:b]] = rng.permutation(rows[a:b])
    return features, usable, feature_source, int(ids.size)


def retained_rows(x, y, i, j, delta):
    a = x[i]
    b = y[i]
    xj, yj = x[j], y[j]
    peak = max(abs(a), abs(b), np.max(np.abs(xj)), np.max(np.abs(yj)))
    if peak > 1.0e150:
        a, b, xj, yj = a / peak, b / peak, xj / peak, yj / peak
    distances = np.hypot(xj - a, yj - b)
    nz = distances[distances > 0.0]
    rho = np.median(nz) if nz.size else 1.0
    with np.errstate(over='ignore'):
        spatial = np.exp(-0.5 * np.minimum(distances / rho, 4.0) ** 2)
    return spatial * np.exp(-0.5 * (delta / 0.18) ** 2)


def blend(h, w, informed, i, called, neighbors, affinity):
    hrow = h[i, called].astype(np.float64)
    if not len(neighbors):
        return hrow.astype(np.float32), 0
    weight_sum = np.zeros(len(called), dtype=np.float64)
    total = np.zeros(len(called), dtype=np.float64)
    for j, weight in zip(neighbors, affinity):
        good = informed[j, called]
        cb = called[good]
        t = weight * w[j, cb].astype(np.float64)
        weight_sum[good] += t
        total[good] += t * h[j, cb].astype(np.float64)
    active = weight_sum > 0
    alpha = 0.4 * (1.0 - w[i, called[active]].astype(np.float64))
    hrow[active] = (1.0 - alpha) * hrow[active] + alpha * (total[active] / weight_sum[active])
    return hrow.astype(np.float32), int(np.count_nonzero(active))


def spatial_update(store, cal, depth, calls, features, usable, feature_source, crop_count, ablation):
    h, w, informed = cal.h, cal.w, cal.informed
    s, b = h.shape
    result = store.allocate('output', h.shape, np.float32)
    all_calls = image_calls = image_rows = 0
    for a in range(0, s, batch_rows(b, 12)):
        sl = slice(a, min(s, a + batch_rows(b, 12)))
        result[sl] = h[sl]
        all_calls += int(np.count_nonzero(calls[sl]))
        has_call = np.any(calls[sl], axis=1)
        image_rows += int(np.count_nonzero(usable[sl] & has_call))
        image_calls += int(np.count_nonzero(calls[sl] & usable[sl, None]))
    positions = store.get('coordinates')
    sections = store.get('section_ids')
    valid = store.get('spatial_valid_mask')
    if valid is None:
        valid = np.ones(s, dtype=bool)
    if positions is None:
        rows = np.empty(0, dtype=np.intp)
    else:
        rows = np.flatnonzero(valid & np.all(np.isfinite(positions), axis=1) & (depth > 0.0))
    rows = rows[np.lexsort((rows, cal.used[rows], sections[rows]))]
    breaks = (sections[rows[1:]] != sections[rows[:-1]]) | (cal.used[rows[1:]] != cal.used[rows[:-1]])
    group_cuts = np.r_[0, np.flatnonzero(breaks) + 1, len(rows)]
    rank = np.empty((2, s), dtype=np.intp)
    n = np.sum(informed, axis=1, dtype=np.intp)
    union_total = edge_change = affinity_change = retained = affinity_selected = 0
    rna_selected = rna_change = img_selected = img_change = usable_change = usable_row_change = 0
    rna_magnitude = img_magnitude = 0.0
    for lo, hi in zip(group_cuts[:-1], group_cuts[1:]):
        if hi - lo < 2:
            continue
        rr = rows[lo:hi]
        x, y = positions[:, 0], positions[:, 1]
        x_order = rr[np.lexsort((rr, x[rr]))]
        y_order = rr[np.lexsort((rr, y[rr]))]
        rank[0, x_order] = np.arange(rr.size)
        rank[1, y_order] = np.arange(rr.size)
        for i in rr:
            rx, ry = rank[:, i]
            pool = np.union1d(x_order[max(0, rx - 16):rx + 17], y_order[max(0, ry - 16):ry + 17])
            pool = pool[pool != i]
            delta = row_rms(h, informed, pool, h[i], informed[i], n=n, min_common=1)
            accept = delta <= 0.30
            if not np.any(accept):
                continue
            j = pool[accept]
            base = retained_rows(x, y, i, j, delta[accept])
            base_sel = np.lexsort((j, -base))[:8]
            m = np.ones(len(j), dtype=np.float64)
            both = usable[j] & usable[i]
            if np.any(both):
                src_i, src_j = (i, j[both]) if feature_source is None else (feature_source[i], feature_source[j[both]])
                diff = features[src_j].astype(np.float64) - features[src_i].astype(np.float64)
                m[both] = np.exp(-0.5 * np.minimum(np.einsum('ij,ij->i', diff, diff), 4.0))
            weighted = base * m
            final_sel = base_sel if ablation == 'fixed-rna-neighbors' else np.lexsort((j, -weighted))[:8]
            a0 = np.zeros_like(base)
            a1 = np.zeros_like(base)
            a0[base_sel] = base[base_sel]
            a1[final_sel] = weighted[final_sel]
            changed_graph = (a0 > 0) != (a1 > 0)
            union = (a0 > 0) | (a1 > 0)
            union_total += int(np.count_nonzero(union))
            edge_change += int(np.count_nonzero(changed_graph))
            affinity_change += int(np.count_nonzero(np.abs(a1 - a0) > 1e-6))
            affinity_selected += int(np.count_nonzero(union & both))
            retained += len(final_sel)
            called = np.flatnonzero(calls[i])
            baseline, cnt = blend(h, w, informed, i, called, j[base_sel], base[base_sel])
            rna_selected += cnt
            dif = np.abs(baseline.astype(np.float64) - h[i, called])
            rna_change += int(np.count_nonzero(dif))
            rna_magnitude += float(np.sum(dif, dtype=np.float64))
            if np.any(a1 != a0) or not np.array_equal(final_sel, base_sel):
                update, _ = blend(h, w, informed, i, called, j[final_sel], weighted[final_sel])
                potential = np.zeros(called.size, dtype=bool)
                for donor in j[a1 != a0]:
                    potential |= informed[donor, called]
                diff = np.abs(update.astype(np.float64) - baseline)
                affected = diff > 1e-6
                img_selected += int(np.count_nonzero(potential | affected))
                count = int(np.count_nonzero(affected))
                img_change += count
                img_magnitude += float(np.sum(diff, dtype=np.float64))
                if usable[i]:
                    usable_change += count
                    usable_row_change += int(count > 0)
            else:
                update = baseline
            result[i, called] = update
    usable_count = int(np.count_nonzero(usable))
    diagnostic('intervention', 2, selected=rna_selected, eligible=all_calls, changed=rna_change,
               mean_absolute_change=rna_magnitude / max(1, all_calls))
    diagnostic('branch_applied', 3, selected=usable_count, entries=image_calls)
    diagnostic('intervention', 3, selected=img_selected, eligible=all_calls, changed=img_change,
               threshold=1e-6, mean_absolute_change=img_magnitude / max(1, all_calls))
    diagnostic('intervention', 6, selected=retained, eligible=union_total, changed=edge_change)
    diagnostic('intervention', 7, selected=affinity_selected, eligible=union_total,
               changed=affinity_change, threshold=1e-6)
    report = dict(spots=s, crop_eligible=crop_count, usable=usable_count,
                  crop_rate=rate(crop_count, s), usable_rate=rate(usable_count, s),
                  graph_union=union_total, edge_change=edge_change, affinity_change=affinity_change,
                  edge_rate=rate(edge_change, union_total), affinity_rate=rate(affinity_change, union_total),
                  common_calls=all_calls, changed_calls=img_change, call_change_rate=rate(img_change, all_calls),
                  usable_common_calls=image_calls, usable_changed_calls=usable_change,
                  usable_call_change_rate=rate(usable_change, image_calls),
                  usable_rows_with_common_calls=image_rows, usable_changed_rows=usable_row_change,
                  usable_row_change_rate=rate(usable_row_change, image_rows))
    return result, report


def publish(output_path, output, bound, budget):
    directory = Path(output_path).parent
    require_space(directory, bound)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=directory, prefix='.cna-publish-', suffix='.npz', delete=False) as f:
            temporary = Path(f.name)
            np.savez_compressed(f, **output)
            f.flush()
            os.fsync(f.fileno())
        if temporary.stat().st_size > budget:
            raise OSError(errno.EFBIG, 'Prediction NPZ exceeds multimodal archive budget')
        os.replace(temporary, output_path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def run(input_path, output_path, *, ablation=None):
    if ablation not in ABLATIONS:
        raise ValueError('Unknown paired-control setting')
    parent = Path(output_path).parent
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=parent, prefix='.cna-scratch-') as scratch:
        store = Storage(scratch)
        try:
            store.stage(input_path)
            s, g = store.get('counts').shape
            b = len(store.get('bin_ids'))
            raw_bytes = sum(a.nbytes for a, _ in store.arrays.values())
            envelope = (raw_bytes + 48 * s * b + 4096 * s + 96 * s + 64 * (g + b) +
                        25 * batch_rows(g, 25) * g + 64 * MIB)
            store.spill = envelope > 2 * GIB
            output_payload = 5 * s * b + 5 * s + 12 * min(12, s // 3)
            store.output_reserve = output_payload + (output_payload + 63) // 64 + MIB
            gt = store.get('gene_to_bin')
            order_g = np.lexsort((store.get('gene_ids'), gt))
            bin_population = store.get('bin_gene_counts').astype(np.float64)
            cuts = np.r_[0, np.cumsum(bin_population[:-1], dtype=np.intp)] if b else np.empty(0, dtype=np.intp)
            order, adjacent, runs = genomic_axis(store.get('bin_chromosomes'), store.get('bin_starts'))
            x, c, depth, calls = aggregate(store, order_g, cuts, b)
            cal = calibrate(store, order_g, cuts, x, c, depth, calls, bin_population, order, runs, ablation)
            del x, c, order_g, cuts, gt, bin_population
            for key in ('X', 'C', 'counts', 'count_mask', 'gene_ids', 'gene_to_bin'):
                store.release(key)
            labels, profiles = clone_discovery(cal, depth, order, adjacent)
            wgd = history_scores(cal, labels, profiles, order, runs, ablation)
            del profiles
            features, usable, source, crop_count = feature_layer(store, s, ablation)
            store.release('image_rgb')
            cna, diagnostics = spatial_update(store, cal, depth, calls, features, usable, source, crop_count, ablation)
            used = cal.used
            del cal, features
            for key in ('encoder', 'compact', 'H', 'W', 'informed'):
                store.release(key)
            budget = min(4 * GIB, max(128 * MIB, 9 * s * g + 16 * MIB))
            publish(output_path, dict(relative_cna=cna, callable_mask=calls,
                                      clone_labels=labels, normal_reference_mask=used,
                                      wgd_clone_ids=np.arange(len(wgd), dtype=np.int32), wgd_score=wgd),
                    store.output_reserve, budget)
        finally:
            store.close()
    return diagnostics


def main():
    ap = argparse.ArgumentParser(description='Insulated relative-expression CNA and clone-level history')
    ap.add_argument('--input', required=True)
    ap.add_argument('--output', required=True)
    args = ap.parse_args()
    run(args.input, args.output)


if __name__ == '__main__':
    main()
