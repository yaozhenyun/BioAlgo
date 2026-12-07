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
                        order, runs, h, w, informed, smooth, report=False):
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


def select_reference(h, informed, depth, supplied, ablation):
    used = np.zeros(len(depth), dtype=bool)
    positive = depth > 0
    b = h.shape[1]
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
    n = np.sum(informed, axis=1, dtype=np.intp)
    rows = np.flatnonzero(positive & (n >= max(min(8, b), (b + 1) // 2))) if b else np.empty(0, dtype=np.intp)
    threshold = None
    if rows.size >= 8 and ablation != 'untrimmed':
        activity = row_rms(h, informed, rows, 0.0, None)
        q25, q75 = np.quantile(activity, [0.25, 0.75], method='linear')
        threshold = min(q25, 0.14)
        take = rows[activity <= threshold]
        if take.size >= 3 and q75 - q25 >= 0.08:
            used[take] = True
    chosen = int(np.count_nonzero(used))
    diagnostic('intervention', 0, selected=chosen, eligible=rows.size, changed=chosen, threshold=threshold)
    return used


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
    if g:
        v = fit_distribution(xg, mask, gene_order, depth, np.flatnonzero(depth > 0), np.full(g, 1.0 / g))
        project_and_denoise(mask, gene_order, cuts, v, x, c, depth, calls, bin_sizes,
                            order, runs, h, w, informed, smooth)
    else:
        v = np.empty(0, dtype=np.float64)
    used = select_reference(h, informed, depth, store.get('reference_mask'), ablation)
    p = fit_distribution(xg, mask, gene_order, depth, np.flatnonzero(used), v)
    project_and_denoise(mask, gene_order, cuts, p, x, c, depth, calls, bin_sizes,
                        order, runs, h, w, informed, smooth, report=True)
    return Calibration(p, used, h, w, informed)


def coherent(values, support, adjacent):
    up = support & (values >= 0.16)
    down = support & (values <= -0.16)
    return np.any(adjacent & ((up[..., :-1] & up[..., 1:]) | (down[..., :-1] & down[..., 1:])), axis=-1)


class _CloneBlocks:
    def __init__(self, cal, order, runs):
        self.cal, self.order = cal, order
        self.starts = np.fromiter((i for a, b in runs for i in range(a, b, 4)), dtype=np.intp)
        self.need = np.minimum(4, np.diff(np.r_[self.starts, len(order)]))
        self.need = (self.need + 1) // 2
        self.q = self.starts.size
        self.step = batch_rows(order.size, 128, cap=256)

    def slabs(self, rows):
        for a in range(0, rows.size, self.step):
            rr = rows[a:a + self.step]
            mask = self.cal.informed[rr[:, None], self.order]
            values = self.cal.h[rr[:, None], self.order]
            values[~mask] = 0
            n = np.add.reduceat(mask, self.starts, axis=1, dtype=np.int8)
            support = n >= self.need
            x = np.add.reduceat(values, self.starts, axis=1, dtype=np.float64)
            np.divide(x, np.maximum(1, n), out=x)
            x[~support] = 0
            yield a, rr, x, support


class _CloneMoments:
    def __init__(self, k, q):
        self.n = np.zeros((k, q), dtype=np.intp)
        self.total = np.zeros((k, q), dtype=np.float64)
        self.size = np.zeros(k, dtype=np.intp)

    def add(self, k, x, support):
        # Block values with false support are already zero.
        self.n[k] += support.sum(axis=0, dtype=np.intp)
        self.total[k] += np.clip(x, -1.0, 1.0).sum(axis=0)
        self.size[k] += len(x)

    def centers(self):
        support = self.n >= np.maximum(2, (self.size[:, None] + 3) // 4)
        return [(np.divide(self.total[k], self.n[k], out=np.zeros_like(self.total[k]),
                           where=support[k]), support[k]) for k in range(len(self.size))]


def _clone_folds(rows, section_ids):
    # Section values only form groups; group order is first eligible occurrence.
    _, first, section = np.unique(section_ids[rows], return_index=True, return_inverse=True)
    priority = np.empty_like(first)
    priority[np.argsort(first, kind='stable')] = np.arange(first.size)
    by_section = np.argsort(priority[section], kind='stable')
    fold = np.empty(rows.size, dtype=bool)
    fold[by_section] = (np.arange(rows.size) % 2) != 0
    return rows[~fold], rows[fold]


def _clone_local_slabs(blocks, rows, groups):
    for a, rr, x, mask in blocks.slabs(rows):
        local = groups[a:a + len(rr)]
        for j in np.unique(local):
            ii = np.flatnonzero(local == j)
            yield a + ii, rr[ii], int(j), x[ii], mask[ii]


def _clone_seed(blocks, rows, groups, parents):
    k = len(parents)
    sums = np.zeros((k, blocks.q), dtype=np.float64)
    squares = np.zeros_like(sums)
    counts = np.zeros_like(sums, dtype=np.intp)
    for _, _, j, x, m in _clone_local_slabs(blocks, rows, groups):
        sums[j] += x.sum(axis=0)
        squares[j] += (x * x).sum(axis=0)
        counts[j] += m.sum(axis=0, dtype=np.intp)
    means = sums / np.maximum(1, counts)
    var = squares / np.maximum(1, counts) - means * means
    for j, (_, support) in enumerate(parents):
        var[j, ~(support & (counts[j] >= 4))] = -np.inf
    pivot = np.argmax(var, axis=1)
    feasible = var[np.arange(k), pivot] > 1e-12
    moments = _CloneMoments(2 * k, blocks.q)
    if feasible.any():
        for _, _, j, x, m in _clone_local_slabs(blocks, rows, groups):
            if not feasible[j]:
                continue
            p = pivot[j]
            left = x[:, p] <= means[j, p]
            for c, side in enumerate((left, ~left)):
                use = side & m[:, p]
                moments.add(2 * j + c, x[use], m[use])
    return moments


def _clone_loss(x, center, common, den):
    delta = x - center
    return np.sum(delta * delta, axis=1, where=common) / den


def _clone_split_pass(blocks, rows, groups, parents, children, entered, confirm):
    k = len(parents)
    moments = _CloneMoments(2 * k, blocks.q)
    chosen = np.full(rows.size, -1, dtype=np.int8)
    paired = np.zeros((k, 4), dtype=np.float64) if confirm else None
    common_profiles = [p[1] & children[2*j][1] & children[2*j+1][1]
                       for j, p in enumerate(parents)]
    for at, rr, j, x, m in _clone_local_slabs(blocks, rows, groups):
        shared = m & common_profiles[j]
        den = shared.sum(axis=1)
        use = (den > 0) & (2 * den >= m.sum(axis=1))
        if not use.any():
            continue
        entered[rr[use]] = True
        x, m, shared, den, at = x[use], m[use], shared[use], den[use], at[use]
        d0 = _clone_loss(x, children[2*j][0], shared, den)
        d1 = _clone_loss(x, children[2*j+1][0], shared, den)
        left = d0 <= d1
        chosen[at] = np.where(left, 0, 1)
        for c, side in enumerate((left, ~left)):
            moments.add(2 * j + c, x[side], m[side])
        if confirm:
            zero = _clone_loss(x, 0.0, shared, den)
            baseline = np.minimum(zero, _clone_loss(x, parents[j][0], shared, den))
            gain = baseline - np.minimum(zero, np.minimum(d0, d1))
            paired[j] += (len(gain), gain.sum(), gain @ gain, baseline.sum())
    return moments, chosen, paired


def _clone_contrast(left, right, vl, vr):
    common = left[1] & right[1] & vl[1] & vr[1]
    if not common.any():
        return False
    u = left[0][common] - right[0][common]
    v = vl[0][common] - vr[0][common]
    norm = np.linalg.norm(u) * np.linalg.norm(v)
    return norm > 1e-12 and u @ v >= 0.5 * norm


def _clone_assign(blocks, rows, centers, labels):
    available = used = tested = vetoed = 0
    for _, rr, x, m in blocks.slabs(rows):
        n = m.sum(axis=1)
        available += int(n.sum())
        common = m.copy()
        supported = np.zeros((len(rr), len(centers)), dtype=bool)
        for j, (_, sup) in enumerate(centers):
            overlap = (m & sup).sum(axis=1)
            ok = (overlap > 0) & (2 * overlap >= n)
            supported[:, j] = ok
            common &= ~ok[:, None] | sup
        den = common.sum(axis=1)
        fit = (den > 0) & (2 * den >= n) & supported.any(axis=1)
        if not fit.any():
            continue
        used += int(den[fit].sum())
        x, common, den, rr, supported = x[fit], common[fit], den[fit], rr[fit], supported[fit]
        zero = _clone_loss(x, 0.0, common, den)
        loss = np.full(supported.shape, np.inf)
        for j, (v, _) in enumerate(centers):
            ok = supported[:, j]
            if ok.any():
                loss[ok, j] = _clone_loss(x[ok], v, common[ok], den[ok])
        ri = np.arange(len(rr))
        best = np.argmin(loss, axis=1)
        own = loss[ri, best].copy()
        loss[ri, best] = np.inf
        rival = np.argmin(loss, axis=1)
        rival_loss = loss[ri, rival]
        clear = (own + 1e-12 < 0.95 * zero) & (own + 1e-12 < 0.95 * rival_loss)
        tested += int(clear.sum())
        if not clear.any():
            continue
        x, common, den, rr = x[clear], common[clear], den[clear], rr[clear]
        best, rival, own = best[clear], rival[clear], own[clear]
        use_rival = rival_loss[clear] < zero[clear]
        # Candidate assignment before the mixture check is the diagnostic baseline.
        labels[rr] = best
        p = np.stack([v for v, _ in centers])
        alternate = np.where(use_rival[:, None], p[rival], 0.0)
        direction = p[best] - alternate
        centered = x - alternate
        vv = np.sum(direction * direction, axis=1, where=common)
        xv = np.sum(centered * direction, axis=1, where=common)
        alpha = np.clip(np.divide(xv, vv, out=np.ones_like(xv), where=vv > 1e-12), 0, 1)
        fit_mix = _clone_loss(x, alternate + alpha[:, None] * direction, common, den)
        reject = (alpha > 0.2) & (alpha < 0.8) & (own - fit_mix > np.maximum(0.0025, 0.15 * own))
        labels[rr[reject]] = -1
        vetoed += int(reject.sum())
    return available, used, tested, vetoed


def clone_discovery(cal, depth, order, adjacent, runs, section_ids):
    h, informed = cal.h, cal.informed
    s, b = h.shape
    labels = np.full(s, -1, dtype=np.int32)
    n = informed.sum(axis=1, dtype=np.intp)
    possible = np.flatnonzero(~cal.used & (depth > 0) & (n >= max(2, (b + 1) // 2)))
    del n
    entered = np.zeros(s, dtype=bool)
    blocks = _CloneBlocks(cal, order, runs)
    cap = min(12, possible.size // 3)
    accepted = attempts = 0
    margins = []
    models = []
    if cap and blocks.q:
        train, valid = _clone_folds(possible, section_ids)
        root = []
        for rows in (train, valid):
            moments = _CloneMoments(1, blocks.q)
            for _, _, x, m in blocks.slabs(rows):
                moments.add(0, x, m)
            root.append(moments.centers()[0])
        if all(support.any() for _, support in root):
            models.append(tuple(root))
            route = np.full(s, -1, dtype=np.int8)
            route[possible] = 0
            active = [0]
            for _ in range(4):
                train_counts = np.bincount(route[train] + 1, minlength=cap + 1)[1:]
                valid_counts = np.bincount(route[valid] + 1, minlength=cap + 1)[1:]
                active = [j for j in sorted(active) if min(train_counts[j], valid_counts[j]) >= 4]
                active = active[:cap - len(models)]
                if not active:
                    break
                slot = np.full(cap + 1, -1, dtype=np.int8)
                slot[np.asarray(active) + 1] = np.arange(len(active))
                tg, vg = slot[route[train] + 1], slot[route[valid] + 1]
                tr, va = train[tg >= 0], valid[vg >= 0]
                tg, vg = tg[tg >= 0], vg[vg >= 0]
                parents = [models[j][0] for j in active]
                tm = _clone_seed(blocks, tr, tg, parents)
                for _ in range(5):
                    if not np.any((tm.size[0::2] >= 2) & (tm.size[1::2] >= 2)):
                        break
                    tm, tc, _ = _clone_split_pass(blocks, tr, tg, parents, tm.centers(), entered, False)
                if not np.any((tm.size[0::2] >= 2) & (tm.size[1::2] >= 2)):
                    break
                tcent = tm.centers()
                vm, vc, paired = _clone_split_pass(blocks, va, vg, parents, tcent, entered, True)
                vcent = vm.centers()
                next_active = []
                # Map each parent-side result in one routing update per fold.
                tmap = np.tile(np.array(active, dtype=np.int8)[:, None], (1, 3))
                for i, node in enumerate(active):
                    num, total, square, base = paired[i]
                    if num == 0:
                        continue
                    attempts += 1
                    mean = total / num
                    se = math.sqrt(max(0.0, square - total * mean) / (num * (num - 1))) if num > 1 else 0.0
                    margin = mean - se - 0.05 * base / num
                    margins.append(margin)
                    a, z = 2*i, 2*i+1
                    if min(tm.size[a], tm.size[z], vm.size[a], vm.size[z]) < 2 or margin <= 1e-12:
                        continue
                    if not _clone_contrast(tcent[a], tcent[z], vcent[a], vcent[z]):
                        continue
                    child = len(models)
                    models[node] = (tcent[a], vcent[a])
                    models.append((tcent[z], vcent[z]))
                    tmap[i] = (-1, node, child)
                    next_active.extend((node, child))
                    accepted += 1
                route[tr] = tmap[tg, tc + 1]
                route[va] = tmap[vg, vc + 1]
                active = next_active
            del route
    eligible_blocks = common_blocks = tested = vetoed = 0
    if models:
        for rows, opposite in ((train, 1), (valid, 0)):
            total, common, pre, reject = _clone_assign(blocks, rows, [p[opposite] for p in models], labels)
            eligible_blocks += total
            common_blocks += common
            tested += pre
            vetoed += reject
    elif blocks.q:
        for _, _, _, mask in blocks.slabs(possible):
            eligible_blocks += int(mask.sum())
    bypass = 0
    step = batch_rows(b, 20)
    entered_rows = np.flatnonzero(entered)
    for a in range(0, len(entered_rows), step):
        rr = entered_rows[a:a + step]
        seen = coherent(h[rr[:, None], order], informed[rr[:, None], order], adjacent)
        bypass += int(len(rr) - seen.sum())
    final = []
    for prev in range(len(models)):
        members = np.flatnonzero(labels == prev)
        if members.size >= 3:
            v, sup = column_profile(h, informed, members, 2)
            if coherent(v[order], sup[order], adjacent):
                labels[members] = len(final)
                final.append((v, sup))
                continue
        labels[members] = -1
    diagnostic('branch_coverage', 4, selected=bypass, eligible=possible.size)
    diagnostic('branch_coverage', 6, selected=common_blocks, eligible=eligible_blocks)
    diagnostic('intervention', 31, selected=accepted, eligible=attempts, changed=accepted,
               statistic_min=min(margins) if margins else None,
               statistic_median=np.median(margins) if margins else None,
               statistic_max=max(margins) if margins else None, threshold=1e-12 if margins else None)
    diagnostic('intervention', 4, selected=vetoed, eligible=tested, changed=vetoed)
    diagnostic('branch_applied', 4, selected=np.count_nonzero(labels >= 0), entries=possible.size)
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
            labels, profiles = clone_discovery(cal, depth, order, adjacent, runs, store.get('section_ids'))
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
