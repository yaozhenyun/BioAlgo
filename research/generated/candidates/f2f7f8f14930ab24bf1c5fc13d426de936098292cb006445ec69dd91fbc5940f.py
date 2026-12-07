#!/usr/bin/env python3
"""Frozen split-then-history estimator on host genomic bins."""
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
from dataclasses import dataclass

for _var in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_var] = '2'
import numpy as np

ROWS = 64
COLS = 256
MIB = 1024**2


def diag(stage, mechanism_id, **fields):
    record = dict(stage=stage, mechanism_id=mechanism_id)
    for key, value in fields.items():
        if value is not None and np.isfinite(value):
            record[key] = int(value) if isinstance(value, (int, np.integer)) else float(value)
    print('[bioalgo-diagnostic] ' + json.dumps(record, allow_nan=False, separators=(',', ':')), flush=True)


def slices(n, step):
    for lo in range(0, n, step):
        yield slice(lo, min(lo + step, n))


class Workspace:
    def __init__(self, directory):
        self.directory = Path(directory)

    def require(self, size):
        if shutil.disk_usage(self.directory).free < size:
            raise OSError(errno.ENOSPC, 'Insufficient output-mount capacity for candidate scratch/output')

    def member(self, archive, key):
        # Only called with explicit contract keys, never with names enumerated as data.
        entry = archive.getinfo(key + '.npy')
        self.require(entry.file_size)
        path = self.directory / ('in_' + key + '.npy')
        with archive.open(entry) as src, path.open('wb') as dst:
            shutil.copyfileobj(src, dst, length=MIB)
        return np.load(path, mmap_mode='r', allow_pickle=False)

    def array(self, key, shape, dtype):
        size = math.prod(shape) * np.dtype(dtype).itemsize
        if size <= 24 * MIB:
            return np.empty(shape, dtype=dtype)
        self.require(size + 4096)
        path = self.directory / ('tmp_' + key + '.npy')
        a = np.lib.format.open_memmap(path, mode='w+', dtype=dtype, shape=shape)
        with path.open('r+b', buffering=0) as dst:
            try:
                os.posix_fallocate(dst.fileno(), 0, a.offset + size)
            except (AttributeError, OSError) as exc:
                if isinstance(exc, OSError) and exc.errno not in (errno.EINVAL, errno.ENOSYS, errno.EOPNOTSUPP):
                    raise
                dst.seek(a.offset)
                zeros = bytes(MIB)
                left = size
                while left:
                    wrote = dst.write(zeros[:min(left, MIB)])
                    if not wrote:
                        raise OSError(errno.ENOSPC, 'Could not reserve candidate scratch')
                    left -= wrote
        return a

    def remove(self, key, input_member=False):
        prefix = 'in_' if input_member else 'tmp_'
        (self.directory / (prefix + key + '.npy')).unlink(missing_ok=True)


def gene_tiles(mapping, order):
    for gs in slices(len(order), COLS):
        cols = order[gs]
        bins = mapping[cols]
        cuts = np.r_[0, 1 + np.flatnonzero(bins[1:] != bins[:-1])]
        yield cols, cuts, bins[cuts]


def counts_to_bins(store, count, mask, mapping, order, B):
    S = count.shape[0]
    Y = store.array('Y', (S, B), np.float64)
    C = store.array('C', (S, B), np.bool_)
    D = np.zeros(S, dtype=np.float64)
    for rs in slices(S, ROWS):
        yy, cc = Y[rs], C[rs]
        yy.fill(0)
        cc.fill(False)
        for cols, cuts, bins in gene_tiles(mapping, order):
            assayed = mask[rs, cols]
            obs = np.where(assayed, count[rs, cols], 0)
            yy[:, bins] += np.add.reduceat(obs, cuts, axis=1, dtype=np.float64)
            cc[:, bins] |= np.add.reduceat(assayed, cuts, axis=1, dtype=np.int32) > 0
        D[rs] = np.sum(yy, axis=1, dtype=np.float64)
        cc[D[rs] == 0] = False
    return Y, C, D


def fit_exposure(count, mask, D, training):
    G = count.shape[1]
    if G == 0:
        return np.empty(0, dtype=np.float64)
    p = np.full(G, 1.0 / G, dtype=np.float64)
    stripes = min(7, training.size)
    if not stripes:
        return p
    # Stripe membership is the rank in the input-row-ordered training set, not i % 7.
    for gs in slices(G, COLS):
        n = np.zeros((stripes, gs.stop - gs.start), dtype=np.int64)
        a = np.zeros(n.shape, dtype=np.float64)
        for k in range(stripes):
            rows = training[k::stripes]
            for rs in slices(rows.size, ROWS):
                ids = rows[rs]
                assayed = mask[ids, gs]
                obs = np.where(assayed, count[ids, gs], 0)
                a[k] += np.sum(obs / D[ids, None], axis=0, dtype=np.float64)
                n[k] += np.sum(assayed, axis=0, dtype=np.int64)
        value = np.sort(np.where(n > 0, (a + 0.25 / G) / (n + 0.25), np.inf), axis=0)
        nonempty = np.count_nonzero(n, axis=0)
        ix = np.flatnonzero(nonempty)
        p[gs][ix] = 0.5 * (value[(nonempty[ix] - 1) // 2, ix] + value[nonempty[ix] // 2, ix])
    return p


def fill_expected(E, p, D, mask, mapping, order):
    # Sum p in the same canonical order even when the input gene axis is permuted.
    if p.size == 0:
        return
    p /= np.sum(p[order], dtype=np.float64)
    for rs in slices(D.size, ROWS):
        ex = E[rs]
        ex.fill(0)
        for cols, cuts, bins in gene_tiles(mapping, order):
            exposure = np.where(mask[rs, cols], p[cols], 0.0)
            ex[:, bins] += np.add.reduceat(exposure, cuts, axis=1, dtype=np.float64)
        denom = np.sum(ex, axis=1, dtype=np.float64)
        scale = np.divide(D[rs], denom, out=np.zeros_like(denom), where=(D[rs] > 0) & (denom > 0))
        ex *= scale[:, None]


def abundance(Y, E, C, e, center):
    for rs in slices(Y.shape[0], ROWS):
        for bs in slices(Y.shape[1], COLS):
            r = np.log2((Y[rs, bs] + 2.0) / (E[rs, bs] + 2.0)) - center[bs]
            e[rs, bs] = np.where(C[rs, bs], np.clip(r, -3.0, 3.0), 0.0)


def genome(bin_chromosomes):
    B = bin_chromosomes.size
    if not B:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty, empty, empty
    bounds = np.r_[0, 1 + np.flatnonzero(bin_chromosomes[1:] != bin_chromosomes[:-1]), B]
    run = np.repeat(np.arange(bounds.size - 1), np.diff(bounds))
    blocks = np.concatenate([np.arange(start, end, 4, dtype=np.int64) for start, end in zip(bounds[:-1], bounds[1:])])
    block_end = np.minimum(blocks + 4, bounds[run[blocks] + 1])
    return run, blocks, block_end, run[blocks]


def view_features(E, e, starts, ends, odd, even):
    for rs in slices(E.shape[0], ROWS):
        for js in slices(starts.size, COLS):
            first, end = starts[js], ends[js]
            for positions, view in (((0, 2), odd), ((1, 3), even)):
                denom = np.zeros((rs.stop - rs.start, first.size), dtype=np.float64)
                num = np.zeros_like(denom)
                for pos in positions:
                    idx = first + pos
                    safe = np.minimum(idx, end - 1)
                    ex = E[rs, safe]
                    w = np.where(idx < end, ex / (ex + 4.0), 0.0)
                    denom += w
                    num += w * e[rs, safe]
                view[rs, js] = np.divide(num, denom, out=np.full_like(num, np.nan), where=denom > 0)


def moments(view, rows, min_n, variance=False):
    J = view.shape[1]
    sums = np.zeros(J, dtype=np.float64)
    ss = np.zeros(J, dtype=np.float64) if variance else None
    n = np.zeros(J, dtype=np.int64)
    for rs in slices(rows.size, ROWS):
        ids = rows[rs]
        for js in slices(J, COLS):
            x = np.array(view[ids, js], dtype=np.float64)
            ok = np.isfinite(x)
            x[~ok] = 0
            n[js] += np.sum(ok, axis=0)
            sums[js] += np.sum(x, axis=0)
            if variance:
                ss[js] += np.sum(x * x, axis=0)
    mu = np.divide(sums, n, out=np.full(J, np.nan), where=n >= min_n)
    var = np.maximum(0, ss / np.maximum(n, 1) - mu * mu) if variance else None
    return mu, n, var


def enough_features(view, rows):
    keep = np.zeros(rows.size, dtype=np.bool_)
    for rs in slices(rows.size, ROWS):
        counts = np.zeros(rs.stop - rs.start, dtype=np.int64)
        for js in slices(view.shape[1], COLS):
            counts += np.count_nonzero(np.isfinite(view[rows[rs], js]), axis=1)
        keep[rs] = counts >= 2
    return rows[keep]


def assign(view, rows, first, second, advantage=None):
    targets = np.full(rows.size, -1, dtype=np.int8)
    common = np.flatnonzero(np.isfinite(first) & np.isfinite(second))
    if common.size < 2:
        return targets
    for rs in slices(rows.size, ROWS):
        n = np.zeros(rs.stop - rs.start, dtype=np.int64)
        d0, d1 = np.zeros(n.size), np.zeros(n.size)
        for js in slices(common.size, COLS):
            cols = common[js]
            values = np.array(view[rows[rs, None], cols], dtype=np.float64)
            ok = np.isfinite(values)
            n += np.sum(ok, axis=1)
            d0 += np.sum(np.where(ok, (values - first[cols])**2, 0), axis=1)
            d1 += np.sum(np.where(ok, (values - second[cols])**2, 0), axis=1)
        usable = n >= 2
        if advantage is not None:
            usable &= np.abs(d0 - d1) > advantage * n
        targets[rs] = np.where(usable, d1 < d0, -1)
    return targets


def concordant(d0, d1, minimum):
    return (np.abs(d0) >= minimum) & (np.abs(d1) >= minimum) & (np.sign(d0) == np.sign(d1))


def partition(odd, even, rows, root_only=False, report=False):
    root = enough_features(odd, rows)
    trials, passes = 0, 0
    corroboration = np.zeros(3, dtype=np.int64)  # count, sum, max; counts are blocks per trial
    did_split = False

    def split(node, level):
        nonlocal trials, passes, did_split
        if root_only or level == 4 or node.size < 10:
            return [node]
        _, _, var = moments(odd, node, 8, variance=True)
        axes = np.flatnonzero(var > 0)
        axes = axes[np.argsort(-var[axes], kind='stable')[:4]]
        best, best_strength = None, -1.0
        for axis in axes:
            trials += 1
            values = odd[node, axis]
            obs = np.isfinite(values)
            seen = node[obs]
            ranked = seen[np.lexsort((seen, values[obs]))]
            m = ranked.size // 3
            first = moments(odd, np.sort(ranked[:m]), 2)[0]
            second = moments(odd, np.sort(ranked[-m:]), 2)[0]
            good = True
            for _ in range(6):
                z = assign(odd, node, first, second)
                left, right = node[z == 0], node[z == 1]
                if min(left.size, right.size) < 5:
                    good = False
                    break
                first = moments(odd, left, 2)[0]
                second = moments(odd, right, 2)[0]
            replicated = 0
            if good:
                z = assign(odd, node, first, second, advantage=0.01)
                left, right = node[z == 0], node[z == 1]
                if min(left.size, right.size) >= 5:
                    dm = moments(odd, right, 3)[0] - moments(odd, left, 3)[0]
                    dv = moments(even, right, 3)[0] - moments(even, left, 3)[0]
                    yes = concordant(dm, dv, 0.15)
                    replicated = int(np.count_nonzero(yes))
                    if replicated >= 2:
                        passes += 1
                        strength = float(np.sum(np.minimum(np.abs(dm[yes]), np.abs(dv[yes]))))
                        if strength > best_strength:
                            best, best_strength = (left, right), strength
            corroboration[0] += 1
            corroboration[1] += replicated
            corroboration[2] = max(corroboration[2], replicated)
        if best is None:
            return [node]
        did_split = True
        return split(best[0], level + 1) + split(best[1], level + 1)

    leaves = split(root, 0) if root.size else []
    leaves.sort(key=lambda leaf: int(leaf[0]))
    if report:
        eligible = root.size
        kept = sum(leaf.size for leaf in leaves)
        diag('branch_coverage', 5, selected=passes, eligible=trials)
        diag('branch_applied', 5, selected=kept, entries=eligible)
        diag('intervention', 5, selected=eligible if did_split else 0, eligible=eligible,
             changed=eligible - leaves[0].size if did_split else 0,
             statistic_max=corroboration[2] if trials else None, threshold=2)
    return leaves, root.size


def high_reference_deviation(view, rows):
    mid = np.full(view.shape[1], np.nan)
    for j in range(view.shape[1]):
        x = view[rows, j]
        x = x[np.isfinite(x)]
        if x.size >= 3:
            mid[j] = np.median(x)
    cols = np.flatnonzero(np.isfinite(mid))
    dev = np.full(rows.size, np.nan)
    for k, i in enumerate(rows):
        x = view[i, cols]
        ok = np.isfinite(x)
        if np.count_nonzero(ok) >= 2:
            dev[k] = np.median(np.abs(x[ok] - mid[cols[ok]]))
    usable = dev[np.isfinite(dev)]
    if usable.size < 5:
        return np.zeros(rows.size, dtype=np.bool_)
    median = np.median(usable)
    mad = np.median(np.abs(usable - median))
    return dev > median + 3 * max(0.05, 1.4826 * mad)


def choose_reference(supplied, positive_rows, odd, even):
    if np.any(supplied):
        initial = positive_rows[supplied[positive_rows]]
        keep = initial
        if initial.size >= 5:
            outlier = high_reference_deviation(odd, initial) & high_reference_deviation(even, initial)
            keep = initial[~outlier]
        diag('intervention', 0, selected=keep.size, eligible=initial.size, changed=initial.size - keep.size)
        return keep
    leaves, eligible = partition(odd, even, positive_rows)
    stats = [(moments(odd, node, 3, variance=True), moments(even, node, 3, variance=True)) for node in leaves]
    best_rank, keep = None, np.empty(0, dtype=np.int64)
    for k, node in enumerate(leaves):
        if node.size < 5:
            continue
        (u, nu, vu), (v, nv, vv) = stats[k]
        ok = np.isfinite(u) & np.isfinite(v)
        if np.count_nonzero(ok) < 2:
            continue
        quiet_u = float(np.mean(np.maximum(0, u[ok]**2 - vu[ok] / np.minimum(nu[ok], 8))))
        quiet_v = float(np.mean(np.maximum(0, v[ok]**2 - vv[ok] / np.minimum(nv[ok], 8))))
        if max(quiet_u, quiet_v) > 0.0225:
            continue
        for j, ((a, _, _), (b, _, _)) in enumerate(stats):
            if j == k:
                continue
            witness = concordant(a - u, b - v, 0.20) & (np.abs(a) > np.abs(u)) & (np.abs(b) > np.abs(v))
            if np.count_nonzero(witness) >= 2:
                rank = (quiet_u + quiet_v, -node.size, int(node[0]))
                if best_rank is None or rank < best_rank:
                    best_rank, keep = rank, node
                break
    diag('intervention', 0, selected=keep.size, eligible=eligible, changed=keep.size)
    return keep


@dataclass
class Calibration:
    used: np.ndarray
    p: np.ndarray
    center: np.ndarray
    dispersion: np.ndarray
    support: np.ndarray
    E: np.ndarray
    e: np.ndarray


def fit_calibration(count, mask, Y, C, D, E, e, mapping, order, starts, ends, odd, even, supplied):
    positive = np.flatnonzero(D > 0)
    pilot = fit_exposure(count, mask, D, positive)
    fill_expected(E, pilot, D, mask, mapping, order)
    B = Y.shape[1]
    c = np.zeros(B, dtype=np.float64)
    a = np.zeros_like(c)
    support = np.zeros(B, dtype=np.int64)
    # A supplied set with fewer than five viable rows has no pilot screening.
    if not np.any(supplied) or np.count_nonzero(supplied[positive]) >= 5:
        abundance(Y, E, C, e, c)
        view_features(E, e, starts, ends, odd, even)
    reference = choose_reference(supplied, positive, odd, even)
    used = np.zeros(D.size, dtype=np.bool_)
    used[reference] = True
    if reference.size:
        p = fit_exposure(count, mask, D, reference)
        fill_expected(E, p, D, mask, mapping, order)
        for b in range(B):
            obs = reference[C[reference, b]]
            support[b] = obs.size
            if obs.size:
                r = np.log2((Y[obs, b] + 2.0) / (E[obs, b] + 2.0))
                c[b] = np.median(r)
                if obs.size >= 3:
                    a[b] = 1.4826 * np.median(np.abs(r - c[b]))
    else:
        p = pilot
    abundance(Y, E, C, e, c)
    diag('baseline', 0, reference_count=reference.size, genes=p.size,
         median=np.median(c) if B else None, mad=np.median(a) if B else None)
    return Calibration(used, p, c, a, support, E, e)


def local_cna(store, cal, C, run, no_shrinkage):
    g = store.array('g', C.shape, np.float32)
    S, B = C.shape
    eligible = changed = 0
    own_sum, change_sum = 0.0, 0.0
    for rs in slices(S, ROWS):
        for bs in slices(B, COLS):
            at = C[rs, bs]
            bs_idx = np.arange(bs.start, bs.stop)
            num = np.zeros(at.shape)
            mass = np.zeros(at.shape)
            noise = np.zeros(at.shape)

            def add_part(cols, available, kernel):
                ex = cal.E[rs, cols]
                t = np.where(available, kernel * ex / (ex + 4.0), 0.0)
                mass[:] += t
                num[:] += t * cal.e[rs, cols]
                noise[:] += (t * t) * (1.0 / (ex + 2.0) + cal.dispersion[cols]**2)

            add_part(bs_idx, at, 3)
            for sign in (-1, 1):
                reachable = at.copy()
                for hop in (1, 2):
                    raw = bs_idx + sign * hop
                    cols = np.clip(raw, 0, B - 1)
                    reachable &= (raw == cols) & (run[cols] == run[bs_idx]) & C[rs, cols]
                    add_part(cols, reachable, 3 - hop)
            q = np.divide(num, mass, out=np.zeros_like(num), where=at)
            n_at = np.count_nonzero(at)
            eligible += n_at
            if no_shrinkage:
                g[rs, bs] = q
                own_sum += n_at
                continue
            v = 0.04 + np.divide(noise, mass * mass, out=np.zeros_like(noise), where=at)
            own = np.divide(q * q, q * q + v, out=np.zeros_like(q), where=at)
            est = (q * own).astype(np.float32)
            g[rs, bs] = est
            delta = np.abs(est.astype(np.float64) - q.astype(np.float32))
            changed += np.count_nonzero(delta)
            change_sum += np.sum(delta)
            own_sum += np.sum(own)
    diag('shrinkage', 1, entries=eligible, entries_pulled=changed,
         mean_own_weight=own_sum / eligible if eligible else None)
    diag('intervention', 1, selected=0 if no_shrinkage else eligible, eligible=eligible, changed=changed,
         mean_absolute_change=change_sum / eligible if eligible else None)
    return g


def call_clones(cal, odd, even, D, root_only):
    rows = np.flatnonzero((D > 0) & ~cal.used)
    leaves, _ = partition(odd, even, rows, root_only=root_only, report=True)
    retained = []
    for node in leaves:
        mo = moments(odd, node, 3)[0]
        mv = moments(even, node, 3)[0]
        if np.count_nonzero(concordant(mo, mv, 0.18)) < 2:
            continue
        cols = np.flatnonzero(np.isfinite(mo))
        kept = np.zeros(node.size, dtype=np.bool_)
        for rs in slices(node.size, ROWS):
            n = np.zeros(rs.stop - rs.start, dtype=np.int64)
            gain = np.zeros(n.size, dtype=np.float64)
            for js in slices(cols.size, COLS):
                c = cols[js]
                x = np.array(odd[node[rs, None], c], dtype=np.float64)
                ok = np.isfinite(x)
                n += np.sum(ok, axis=1)
                gain += np.sum(np.where(ok, x * x - (x - mo[c])**2, 0.0), axis=1)
            kept[rs] = (n >= 2) & (gain > 0.015 * n)
        if np.count_nonzero(kept) >= 5:
            retained.append(node[kept])
    retained.sort(key=lambda x: int(x[0]))
    labels = np.full(D.size, -1, dtype=np.int32)
    for k, group in enumerate(retained):
        labels[group] = k
    called = sum(x.size for x in retained)
    diag('intervention', 9, selected=called, eligible=rows.size, changed=called)
    return labels, retained


def pool_block(cal, rows, cols):
    pooled = np.full(rows.size, np.nan)
    if cols.size:
        for rs in slices(rows.size, ROWS):
            ii = rows[rs, None]
            ex = cal.E[ii, cols]
            w = ex / (ex + 4.0)
            den = np.sum(w, axis=1)
            num = np.sum(w * cal.e[ii, cols], axis=1)
            pooled[rs] = np.divide(num, den, out=np.full_like(den, np.nan), where=den > 0)
    return pooled[np.isfinite(pooled)]


def history_support(cal, rows, starts, ends):
    original = 0
    represented, q, s = [], [], []
    denominator, omitted = 0.0, 0.0
    for j, (lo, hi) in enumerate(zip(starts, ends)):
        cols = np.arange(lo, hi)
        values = pool_block(cal, rows, cols)
        if values.size < 3:
            continue
        original += 1
        raw = float(np.median(values))
        denominator += raw * raw
        usable = cal.support[cols] >= 2
        restricted = values if np.all(usable) else pool_block(cal, rows, cols[usable])
        if restricted.size < 3:
            omitted += raw * raw
            continue
        v = float(np.median(restricted))
        represented.append(j)
        q.append(v)
        s.append(max(0.12, 1.4826 * float(np.median(np.abs(restricted - v))) / math.sqrt(min(8, restricted.size))))
        omitted += (raw - v)**2
    fraction = len(represented) / original if original else None
    lost = min(1.0, max(0.0, omitted / denominator)) if denominator > 0 else (0.0 if original else None)
    return original, np.asarray(represented, dtype=np.int64), np.asarray(q), np.asarray(s), fraction, lost


def consolidate(represented, q, s, block_chr):
    # The adjacency is on the original block axis, not on compressed support indices.
    ec, eq, es = [], [], []
    start, total = 0, float(q[0])
    for j in range(1, q.size + 1):
        if (j < q.size and represented[j] == represented[j - 1] + 1
                and block_chr[represented[j]] == block_chr[represented[j - 1]]
                and abs(q[j] - total / (j - start)) <= 0.12):
            total += float(q[j])
            continue
        ec.append(block_chr[represented[start]])
        eq.append(total / (j - start))
        es.append(np.median(s[start:j]))
        if j < q.size:
            start, total = j, float(q[j])
    return np.asarray(ec), np.asarray(eq), np.asarray(es)


ENDPOINTS = np.arange(1, 9, dtype=np.int64)
PREDOUBLE = np.arange(1, 5, dtype=np.int64)
LOG_COPIES = np.log2(ENDPOINTS / 2.0)
OFFSETS = np.arange(-32, 33, dtype=np.float64) / 16.0
OFFSETS = OFFSETS[np.lexsort((OFFSETS, np.abs(OFFSETS)))]
PENALTY0 = 0.65 * np.abs(ENDPOINTS - 2)
_EDITS1 = np.abs(PREDOUBLE - 2) + np.abs(ENDPOINTS[:, None] - 2 * PREDOUBLE)
# The emission depends only on n, so the first minimum over increasing m is exact.
WINNING_M = PREDOUBLE[np.argmin(_EDITS1, axis=1)]
PENALTY1 = 0.65 * np.min(_EDITS1, axis=1)


def cost_panel(q, s, offsets, penalty):
    z = np.abs((q[None, :, None] - (LOG_COPIES[None, None, :] - offsets[:, None, None])) / s[None, :, None])
    loss = np.where(z <= 1.0, 0.5 * z * z, z - 0.5)
    total = loss + penalty
    idx = np.argmin(total, axis=2)
    choice = idx[:, :, None]
    return (np.take_along_axis(total, choice, axis=2)[:, :, 0],
            np.take_along_axis(loss, choice, axis=2)[:, :, 0], idx + 1)


def fit_path(chrom, q, s, penalty):
    bounds = np.r_[0, 1 + np.flatnonzero(chrom[1:] != chrom[:-1]), chrom.size]
    costs = np.zeros(OFFSETS.size)
    losses = np.zeros_like(costs)
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        cs, ls = np.zeros_like(costs), np.zeros_like(losses)
        for bs in slices(hi - lo, COLS):
            k = slice(lo + bs.start, lo + bs.stop)
            cost, loss, _ = cost_panel(q[k], s[k], OFFSETS, penalty)
            cs += np.sum(cost, axis=1)
            ls += np.sum(loss, axis=1)
        costs += cs / (hi - lo)
        losses += ls / (hi - lo)
    winner = int(np.argmin(costs))
    endpoint = np.empty(q.size, dtype=np.int64)
    for bs in slices(q.size, COLS):
        endpoint[bs] = cost_panel(q[bs], s[bs], OFFSETS[winner:winner + 1], penalty)[2][0]
    return costs[winner] / (bounds.size - 1), losses[winner] / (bounds.size - 1), endpoint


def score_history(cal, groups, starts, ends, block_chr, disable_alias):
    result = np.full(len(groups), np.nan, dtype=np.float64)
    n_ref = np.count_nonzero(cal.used)
    orig_count = rep_count = aliases = alias_changes = 0
    margins, omissions = [], []
    for k, rows in enumerate(groups):
        original, represented, q, s, fraction, omitted = history_support(cal, rows, starts, ends)
        orig_count += original
        rep_count += represented.size
        if omitted is not None:
            omissions.append(omitted)
        if n_ref < 3 or original == 0 or fraction < 0.60 or np.unique(block_chr[represented]).size < 2:
            continue
        chrom, eq, es = consolidate(represented, q, s, block_chr)
        c0, l0, n0 = fit_path(chrom, eq, es, PENALTY0)
        c1, l1, n1 = fit_path(chrom, eq, es, PENALTY1)
        margin = float(c0 - c1)
        margins.append(margin)
        z = min(6.0, max(-6.0, 3.0 * fraction * (1.0 - omitted) * margin))
        before = 1.0 / (1.0 + math.exp(-z))
        flat_or_bad = np.ptp(eq) <= 0.20 or (l0 > 2 and l1 > 2)
        alias = (n0[0] != n1[0] and np.all(n0 * n1[0] == n1 * n0[0]) and abs(l0 - l1) <= 0.10)
        if flat_or_bad:
            result[k] = 0.5
        elif alias and not disable_alias:
            aliases += 1
            alias_changes += int(before != 0.5)
            result[k] = 0.5
        else:
            result[k] = before
    finite = result[np.isfinite(result)]
    diag('branch_coverage', 6, selected=rep_count, eligible=orig_count)
    diag('branch_applied', 6, selected=len(margins), entries=len(groups),
         scale_mean=np.mean(omissions) if omissions else None, scale_min=min(omissions) if omissions else None)
    diag('intervention', 6, selected=len(margins), eligible=len(groups), changed=np.count_nonzero(finite != 0.5),
         statistic_min=min(margins) if margins else None, statistic_median=np.median(margins) if margins else None,
         statistic_max=max(margins) if margins else None,
         mean_absolute_change=np.mean(np.abs(finite - 0.5)) if finite.size else None)
    diag('intervention', 7, selected=aliases, eligible=len(margins), changed=alias_changes)
    return result


@dataclass
class Patches:
    lookup: np.ndarray
    stain: np.ndarray
    encoder_index: np.ndarray
    embeddings: np.ndarray


def no_embeddings():
    return np.empty((0, 2, 512), dtype=np.float32)


def empty_patches(S):
    return Patches(np.full(S, -1, dtype=np.int64), np.empty((0, 8)), np.empty(0, dtype=np.int64), no_embeddings())


OD = -np.log((np.arange(256, dtype=np.float64) + 1.0) / 256.0) / math.log(256.0)


def image_integral(image, integral, mode):
    H, W = image.shape[:2]
    integral[0, :] = 0
    integral[:, 0] = 0
    step = min(64, max(1, (1 << 19) // W))
    for rs in slices(H, step):
        if 0 <= mode < 3:
            x = OD[image[rs, :, mode]]
        else:
            luma = np.sum(image[rs], axis=2, dtype=np.int16)
            if mode == 3:
                x = (luma < 675).astype(np.float64)
            else:
                x = np.zeros(luma.shape, dtype=np.float64)
                if mode == 4:
                    x[:, 1:] = np.abs(luma[:, 1:] - luma[:, :-1]) / 765.0
                else:
                    x[1:] = np.abs(luma[1:] - luma[:-1]) / 765.0
                    if rs.start:
                        prev = np.sum(image[rs.start - 1], axis=1, dtype=np.int16)
                        x[0] = np.abs(luma[0] - prev) / 765.0
        np.cumsum(x, axis=1, out=x)
        np.cumsum(x, axis=0, out=x)
        x += integral[rs.start, 1:]
        integral[rs.start + 1:rs.stop + 1, 1:] = x


def rectangle(integral, x0, x1, y0, y1):
    return integral[y1, x1] - integral[y0, x1] - integral[y1, x0] + integral[y0, x0]


def bounds_xy(x, y, w, h, size):
    r = size // 2
    return np.maximum(x - r, 0), np.minimum(x + r, w), np.maximum(y - r, 0), np.minimum(y + r, h)


def resized_crop(image, x, y, size):
    # Pixel-center bilinear interpolation of the replicated, not re-registered, patch.
    grid = (np.arange(96, dtype=np.float64) + 0.5) * (size / 96.0) - 0.5
    i = np.floor(grid).astype(np.int64)
    alpha = (grid - i).astype(np.float32)
    lo = np.clip(i, 0, size - 1) - size // 2
    hi = np.clip(i + 1, 0, size - 1) - size // 2
    x0, x1 = np.clip(x + lo, 0, image.shape[1] - 1), np.clip(x + hi, 0, image.shape[1] - 1)
    y0, y1 = np.clip(y + lo, 0, image.shape[0] - 1), np.clip(y + hi, 0, image.shape[0] - 1)
    wx, wy = alpha[None, :, None], alpha[:, None, None]
    top = (1.0 - wx) * image[y0[:, None], x0, :] + wx * image[y0[:, None], x1, :]
    bottom = (1.0 - wx) * image[y1[:, None], x0, :] + wx * image[y1[:, None], x1, :]
    rgb = ((1.0 - wy) * top + wy * bottom).transpose(2, 0, 1) / np.float32(255.0)
    return (rgb - np.asarray([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]) / np.asarray(
        [0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]


def embed_patches(image, x, y, valid, first_rows, mode):
    enc_index = np.full(x.size, -1, dtype=np.int64)
    model = '/opt/bioalgo-vision/resnet18-v1-7-pooled.onnx'
    if not np.any(valid) or mode == 'stain-only' or not os.path.isfile(model):
        return enc_index, no_embeddings()
    ids = np.flatnonzero(valid)
    ids = ids[np.argsort(first_rows[ids], kind='stable')[:2048]]
    sys.path.insert(0, '/opt/bioalgo-vision/site')
    try:
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = 2
        so.inter_op_num_threads = 1
        session = ort.InferenceSession(model, sess_options=so, providers=['CPUExecutionProvider'])
        input_name = session.get_inputs()[0].name
    except MemoryError:
        raise
    except Exception:
        return enc_index, no_embeddings()
    embedding = np.zeros((ids.size, 2, 512), dtype=np.float32)
    ok = np.ones(ids.size, dtype=np.bool_)
    for crops in slices(2 * ids.size, 16):
        batch = np.empty((crops.stop - crops.start, 3, 96, 96), dtype=np.float32)
        for k, i in enumerate(range(crops.start, crops.stop)):
            j = ids[i // 2]
            batch[k] = resized_crop(image, x[j], y[j], (32, 96)[i % 2])
        try:
            raw = np.asarray(session.run(None, {input_name: batch})[0])
        except MemoryError:
            raise
        except Exception:
            return enc_index, no_embeddings()
        if raw.ndim < 2 or raw.shape[0] != batch.shape[0] or raw.size != 512 * batch.shape[0]:
            return enc_index, no_embeddings()
        raw = raw.reshape(batch.shape[0], 512).astype(np.float64)
        norm = np.sqrt(np.sum(raw * raw, axis=1))
        for k, i in enumerate(range(crops.start, crops.stop)):
            if not np.isfinite(norm[k]) or norm[k] <= 0:
                ok[i // 2] = False
            else:
                embedding[i // 2, i % 2] = raw[k] / norm[k]
    enc_index[ids[ok]] = np.flatnonzero(ok)
    return enc_index, embedding


def groups_by_section(rows, sections):
    if rows.size == 0:
        return
    rows = rows[np.argsort(sections[rows], kind='stable')]
    ordered = sections[rows]
    stop = np.r_[0, 1 + np.flatnonzero(ordered[1:] != ordered[:-1]), rows.size]
    for lo, hi in zip(stop[:-1], stop[1:]):
        yield rows[lo:hi]


def patch_features(store, archive, S, sections, mode):
    if mode == 'withheld':
        return empty_patches(S)
    available = store.member(archive, 'image_available')
    use_image = bool(available.item())
    del available
    store.remove('image_available', True)
    if not use_image:
        return empty_patches(S)
    image_mask = store.member(archive, 'image_mask')
    xy = store.member(archive, 'image_coordinates')
    rows = np.flatnonzero(image_mask & np.isfinite(xy[:, 0]) & np.isfinite(xy[:, 1]))
    del image_mask
    store.remove('image_mask', True)
    if not rows.size:
        del xy
        store.remove('image_coordinates', True)
        return empty_patches(S)
    image = store.member(archive, 'image_rgb')
    h, w = image.shape[:2]
    in_frame = ((xy[rows, 0] >= 0) & (xy[rows, 0] < w) & (xy[rows, 1] >= 0) & (xy[rows, 1] < h))
    rows = rows[in_frame]
    xrow = np.floor(xy[rows, 0] + 0.5).astype(np.int64)
    yrow = np.floor(xy[rows, 1] + 0.5).astype(np.int64)
    rounded_ok = (xrow < w) & (yrow < h)
    rows = rows[rounded_ok]
    del xy
    store.remove('image_coordinates', True)
    if not rows.size:
        del image
        store.remove('image_rgb', True)
        return empty_patches(S)
    keys, first, inverse = np.unique(yrow[rounded_ok] * w + xrow[rounded_ok], return_index=True, return_inverse=True)
    first_rows = rows[first]
    y, x = np.divmod(keys, w)
    limits = [bounds_xy(x, y, w, h, size) for size in (32, 96)]
    area = [(x1 - x0) * (y1 - y0) for x0, x1, y0, y1 in limits]
    valid = (4 * area[0] >= 3 * 32**2) & (4 * area[1] >= 3 * 96**2)
    if np.any(valid):
        integral = store.array('image_integral', (h + 1, w + 1), np.float64)
        image_integral(image, integral, 3)
        for lim, a in zip(limits, area):
            valid &= 20 * rectangle(integral, *lim) >= 3 * a
        if np.any(valid):
            stain = np.zeros((x.size, 8), dtype=np.float64)
            ids = np.flatnonzero(valid)
            for channel in range(3):
                image_integral(image, integral, channel)
                for k, (lim, a) in enumerate(zip(limits, area)):
                    stain[ids, 4 * k + channel] = rectangle(integral, *(b[ids] for b in lim)) / a[ids]
            pair_sum = np.zeros((2, ids.size), dtype=np.float64)
            for axis in (4, 5):
                image_integral(image, integral, axis)
                for k, lim in enumerate(limits):
                    x0, x1, y0, y1 = (b[ids] for b in lim)
                    pair_sum[k] += rectangle(integral, x0 + (axis == 4), x1, y0 + (axis == 5), y1)
            for k, lim in enumerate(limits):
                x0, x1, y0, y1 = (b[ids] for b in lim)
                nx, ny = x1 - x0, y1 - y0
                n = (nx - 1) * ny + nx * (ny - 1)
                stain[ids, 4 * k + 3] = np.divide(pair_sum[k], n, out=np.zeros(ids.size), where=n > 0)
            np.clip(stain, 0.0, 1.0, out=stain)
        del integral
        store.remove('image_integral')
    if not np.any(valid):
        del image
        store.remove('image_rgb', True)
        return empty_patches(S)
    encoder_index, emb = embed_patches(image, x, y, valid, first_rows, mode)
    del image
    store.remove('image_rgb', True)
    lookup = np.full(S, -1, dtype=np.int64)
    ok = valid[inverse]
    lookup[rows[ok]] = inverse[ok]
    if mode == 'shuffled':
        rng = np.random.default_rng(217620)
        for group in groups_by_section(np.flatnonzero(lookup >= 0), sections):
            lookup[group] = lookup[rng.permutation(group)]
    return Patches(lookup, stain, encoder_index, emb)


def geometry_blocks(rows, coordinates):
    x, y = coordinates[rows, 0], coordinates[rows, 1]
    xo = np.lexsort((rows, y, x))
    yo = np.lexsort((rows, x, y))
    ypos = np.empty(rows.size, dtype=np.int64)
    ypos[yo] = np.arange(rows.size)
    for rs in slices(rows.size, ROWS):
        targets = xo[rs]
        nbr = np.full((targets.size, 8), -1, dtype=np.int64)
        multiplier = np.zeros((targets.size, 8), dtype=np.float64)
        for k, (p, i) in enumerate(zip(range(rs.start, rs.stop), targets)):
            r = int(ypos[i])
            can = np.union1d(xo[max(0, p - 8):p + 9], yo[max(0, r - 8):r + 9])
            can = can[can != i]
            dx = x[can].astype(np.longdouble) - np.longdouble(x[i])
            dy = y[can].astype(np.longdouble) - np.longdouble(y[i])
            d = np.hypot(dx, dy)
            ix = np.lexsort((rows[can], d))[:8]
            d = d[ix]
            positive = d[d > 0]
            scale = np.median(positive) if positive.size else 1.0
            nbr[k, :ix.size] = rows[can[ix]]
            multiplier[k, :ix.size] = 1.0 / (1.0 + d / scale)
        yield rows[targets], nbr, multiplier


def he_weights(patches, rows, neighbor, active):
    dst = patches.lookup[rows, None]
    src = patches.lookup[neighbor]
    opp = active & (dst >= 0) & (src >= 0)
    ii, jj = np.nonzero(opp)
    h = np.ones(active.shape)
    a, b = dst[ii, 0], src[ii, jj]
    if a.size:
        d = np.mean((patches.stain[a] - patches.stain[b])**2, axis=1)
        ea, eb = patches.encoder_index[a], patches.encoder_index[b]
        with_emb = (ea >= 0) & (eb >= 0)
        if np.any(with_emb):
            difference = patches.embeddings[ea[with_emb]].astype(np.float64) - patches.embeddings[eb[with_emb]]
            d[with_emb] = np.mean(np.sum(difference * difference, axis=2), axis=1) / 4.0
        h[ii, jj] = 1.0 - 0.8 * np.clip(d, 0.0, 1.0)
    return h, opp


def spatial_cna(store, cal, C, g, D, coordinates, spatial_valid, sections, patches):
    out = store.array('output', g.shape, np.float32)
    np.copyto(out, g)
    S, B = C.shape
    valid = spatial_valid & (D > 0) & np.isfinite(coordinates[:, 0]) & np.isfinite(coordinates[:, 1])
    spatial = np.flatnonzero(valid)
    image_rows = np.count_nonzero((patches.lookup >= 0) & (D > 0))
    diag('branch_coverage', 4, selected=np.count_nonzero(patches.lookup >= 0), eligible=S)
    all_edges = image_edges = modified_edges = 0
    rna_selected = rna_changed = he_selected = he_changed = 0
    he_sum, he_min = 0.0, 1.0
    for section in groups_by_section(spatial, sections):
        for used_status in (False, True):
            rows = section[cal.used[section] == used_status]
            if rows.size < 2:
                continue
            for rr, nbr, distance in geometry_blocks(rows, coordinates):
                neighbor = np.where(nbr >= 0, nbr, rr[:, None])
                shared = np.zeros(nbr.shape, dtype=np.int64)
                distance_rna = np.zeros(nbr.shape, dtype=np.float64)
                for bs in slices(B, COLS):
                    target = g[rr, bs].astype(np.float64)
                    for k in range(8):
                        jk = neighbor[:, k]
                        common = C[rr, bs] & C[jk, bs]
                        shared[:, k] += np.count_nonzero(common, axis=1)
                        distance_rna[:, k] += np.sum(np.where(common, np.abs(target - g[jk, bs]), 0.0), axis=1)
                average = distance_rna / np.maximum(shared, 1)
                active = (nbr >= 0) & (shared >= max(1, min(6, B)))
                edge = np.where(active, (1.0 / 8.0) * np.maximum(0.0, 1.0 - average / 1.2) * distance, 0.0)
                active = edge > 0
                h, opp = he_weights(patches, rr, neighbor, active)
                rna_selected += np.count_nonzero(np.any(active, axis=1))
                he_selected += np.count_nonzero(np.any(opp, axis=1))
                all_edges += np.count_nonzero(active)
                image_edges += np.count_nonzero(opp)
                altered_h = h < 1.0
                modified_edges += np.count_nonzero(altered_h)
                if np.any(opp):
                    he_sum += np.sum(h[opp])
                    he_min = min(he_min, float(np.min(h[opp])))
                if not np.any(active):
                    continue
                rna_row = np.zeros(rr.size, dtype=np.bool_)
                he_row = np.zeros(rr.size, dtype=np.bool_)
                use_he = np.any(altered_h)
                for bs in slices(B, COLS):
                    target = g[rr, bs].astype(np.float64)
                    mass, shift = np.zeros_like(target), np.zeros_like(target)
                    if use_he:
                        hm, hs = np.zeros_like(target), np.zeros_like(target)
                    call = C[rr, bs]
                    for k in range(8):
                        if not np.any(active[:, k]):
                            continue
                        jk = neighbor[:, k]
                        ex = cal.E[jk, bs]
                        v = np.where(call, edge[:, k, None] * ex / (ex + 4.0), 0.0)
                        delta = g[jk, bs] - target
                        mass += v
                        shift += v * delta
                        if use_he:
                            hv = h[:, k, None] * v
                            hm += hv
                            hs += hv * delta
                    rna = (target + shift / (1 + mass)).astype(np.float32)
                    rna_row |= np.any(rna != target, axis=1)
                    if use_he:
                        estimate = (target + hs / (1 + hm)).astype(np.float32)
                        he_row |= np.any(np.abs(estimate.astype(np.float64) - rna) > 1e-6, axis=1)
                    else:
                        estimate = rna
                    out[rr, bs] = estimate
                rna_changed += np.count_nonzero(rna_row)
                he_changed += np.count_nonzero(he_row)
    diag('intervention', 2, selected=rna_selected, eligible=spatial.size, changed=rna_changed)
    diag('branch_coverage', 3, selected=image_edges, eligible=all_edges)
    diag('branch_applied', 3, selected=modified_edges, entries=image_edges,
         scale_mean=he_sum / image_edges if image_edges else None, scale_min=he_min if image_edges else None)
    diag('intervention', 3, selected=he_selected, eligible=image_rows, changed=he_changed, threshold=1e-6)
    return out


def predict(args, store):
    with zipfile.ZipFile(args.input) as archive:
        counts = store.member(archive, 'counts')
        count_mask = store.member(archive, 'count_mask')
        S, G = counts.shape
        mapping = store.member(archive, 'gene_to_bin')
        genes = store.member(archive, 'gene_ids')
        bins = store.member(archive, 'bin_chromosomes')
        supplied = store.member(archive, 'reference_mask')
        B = bins.size
        order = np.lexsort((genes, mapping))
        run, starts, ends, block_chr = genome(bins)
        del genes, bins
        store.remove('gene_ids', True)
        store.remove('bin_chromosomes', True)
        Y, C, D = counts_to_bins(store, counts, count_mask, mapping, order, B)
        E = store.array('E', (S, B), np.float64)
        e = store.array('e', (S, B), np.float32)
        odd = store.array('odd', (S, starts.size), np.float32)
        even = store.array('even', (S, starts.size), np.float32)
        cal = fit_calibration(counts, count_mask, Y, C, D, E, e, mapping, order, starts, ends, odd, even, supplied)
        del counts, count_mask, Y, mapping, order, supplied, E, e
        for name in ('counts', 'count_mask', 'gene_to_bin', 'reference_mask'):
            store.remove(name, True)
        store.remove('Y')
        view_features(cal.E, cal.e, starts, ends, odd, even)
        labels, groups = call_clones(cal, odd, even, D, args.root_only)
        del odd, even
        store.remove('odd')
        store.remove('even')
        scores = score_history(cal, groups, starts, ends, block_chr, args.no_alias_guard)
        g = local_cna(store, cal, C, run, args.no_shrinkage)
        sections = store.member(archive, 'section_ids')
        coord = store.member(archive, 'coordinates')
        try:
            archive.getinfo('spatial_valid_mask.npy')
        except KeyError:
            spatial_valid = np.ones(S, dtype=np.bool_)
        else:
            spatial_valid = store.member(archive, 'spatial_valid_mask')
        patches = patch_features(store, archive, S, sections, args.image_mode)
        out = spatial_cna(store, cal, C, g, D, coord, spatial_valid, sections, patches)
        used = cal.used
        del g, cal, patches, sections, coord, spatial_valid
        for name in ('E', 'e', 'g'):
            store.remove(name)
        for name in ('section_ids', 'coordinates', 'spatial_valid_mask'):
            store.remove(name, True)
        return out, C, labels, used, np.arange(scores.size, dtype=np.int32), scores


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--input', required=True)
    cli.add_argument('--output', required=True)
    cli.add_argument('--image-mode', choices=('aligned', 'withheld', 'stain-only', 'shuffled'), default='aligned')
    cli.add_argument('--root-only', action='store_true', help='Ablate final clone splitting only')
    cli.add_argument('--no-shrinkage', action='store_true', help='Keep local Q before the unchanged graph rule')
    cli.add_argument('--no-alias-guard', action='store_true', help='Ablate only the proportional-endpoint guard')
    args = cli.parse_args()
    output = Path(args.output)
    with tempfile.TemporaryDirectory(prefix='.cna-scratch-', dir=output.parent) as scratch:
        store = Workspace(scratch)
        cna, call, labels, ref, ids, scores = predict(args, store)
        payload = sum(a.nbytes for a in (cna, call, labels, ref, ids, scores))
        store.require(payload + payload // 100 + MIB)
        archive = store.directory / 'predictions.npz'
        with archive.open('wb') as fp:
            np.savez_compressed(fp, relative_cna=cna, callable_mask=call, clone_labels=labels,
                                normal_reference_mask=ref, wgd_clone_ids=ids, wgd_score=scores)
        del cna, call, labels, ref, ids, scores
        os.replace(archive, output)


if __name__ == '__main__':
    main()
