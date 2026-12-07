"""Conditional RNA dosage, followed by clone-local historical model comparison."""
import argparse
from dataclasses import dataclass
import errno
import json
import os
from pathlib import Path
import shutil
import tempfile
import zipfile

for _name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
              'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[_name] = '2'

import numpy as np
from scipy.special import expit, logsumexp

ROW = 128
BIN = 256
COPY = 1 << 20
LN2 = np.log(2.0)
INV_LN2_SQ = 1.0 / LN2**2
MIN_EXPOSURE = np.nextafter(np.float32(0), np.float32(1))
SOFT_THRESHOLD = 0.55
EQUAL_FIT_GUARD = True
SHUFFLE_IMAGE_FEATURES = False
IMAGE_CHANGE_ATOL = 1e-6


def diagnostic(stage, mechanism_id, **fields):
    print('[bioalgo-diagnostic] ' + json.dumps(
        dict(stage=stage, mechanism_id=mechanism_id, **fields), allow_nan=False))


def strips(n, width):
    for lo in range(0, n, width):
        yield slice(lo, min(n, lo + width))


def require_space(root, needed):
    available = shutil.disk_usage(root).free
    if available < needed:
        raise OSError(errno.ENOSPC, f'Need {needed} bytes for candidate scratch/output; {available} available', str(root))


def make_plane(root, name, shape, dtype):
    path = root / name
    size = shape[0] * shape[1] * np.dtype(dtype).itemsize
    if not size:
        return np.empty(shape, dtype=dtype)
    with path.open('wb') as handle:
        reserved = False
        if hasattr(os, 'posix_fallocate'):
            try:
                os.posix_fallocate(handle.fileno(), 0, size)
                reserved = True
            except OSError as exc:
                if exc.errno not in (errno.EOPNOTSUPP, errno.ENOSYS, errno.EINVAL):
                    raise
        if not reserved:
            zero = bytes(min(size, COPY))
            for start in range(0, size, COPY):
                handle.write(zero[:min(COPY, size - start)])
    return np.memmap(path, mode='r+', shape=shape, dtype=dtype)


def spool_counts(bundle, root):
    names = ('counts.npy', 'count_mask.npy')
    for name in names:
        with bundle.open(name) as source, (root / name).open('wb') as dest:
            shutil.copyfileobj(source, dest, length=COPY)
    return tuple(np.load(root / name, mmap_mode='r', allow_pickle=False) for name in names)


@dataclass(frozen=True)
class Layout:
    tiles: tuple
    chromosomes: tuple
    blocks: tuple
    block_bins: np.ndarray
    block_starts: np.ndarray
    j0: int
    gene_counts: np.ndarray


def make_layout(data, gene_ids):
    mapping = data['gene_to_bin']
    host_b = len(data['bin_ids'])
    denom = data['bin_gene_counts']
    canon = np.lexsort((gene_ids, mapping))
    if len(canon):
        mapped = mapping[canon]
        beginnings = np.r_[0, np.flatnonzero(mapped[1:] != mapped[:-1]) + 1, len(canon)]
        member_bins = mapped[beginnings[:-1]]
    else:
        beginnings = np.array([0], dtype=np.intp)
        member_bins = np.empty(0, dtype=np.intp)
    tiles = []
    k = 0
    while k < len(member_bins):
        stop = int(np.searchsorted(beginnings, beginnings[k] + 256, side='right') - 1)
        stop = max(k + 1, stop)  # Valid host bins have at most 25 genes.
        start_gene = beginnings[k]
        tiles.append((canon[start_gene:beginnings[stop]], member_bins[k:stop],
                      beginnings[k:stop] - start_gene))
        k = stop
    chrom = data['bin_chromosomes']
    starts, ends = data['bin_starts'], data['bin_ends']
    host_idx = np.arange(host_b, dtype=np.intp)
    genome = np.lexsort((host_idx, ends, starts, chrom))
    breaks = np.flatnonzero(chrom[genome][1:] != chrom[genome][:-1]) + 1
    chroms = tuple(np.split(genome, breaks)) if host_b else ()
    blocks = [ch[sl] for ch in chroms for sl in strips(len(ch), 4)]
    blocks.sort(key=lambda block: int(block.min()))
    j0 = sum(len(block) >= 2 for block in blocks)
    starts = np.cumsum([0] + [len(block) for block in blocks], dtype=np.intp)[:-1]
    block_bins = np.concatenate(blocks) if blocks else host_idx
    return Layout(tuple(tiles), chroms, tuple(blocks), block_bins, starts, j0, denom)


def observed_bins(counts, mask, layout, y, q):
    depth = np.zeros(y.shape[0], dtype=np.float64)
    for sl in strips(len(depth), ROW):
        rows = np.arange(sl.start, sl.stop)
        for genes, bins, starts in layout.tiles:
            ix = np.ix_(rows, genes)
            m = mask[ix]
            x = np.where(m, counts[ix], 0).astype(np.float64)
            depth[sl] += x.sum(axis=1)
            y[np.ix_(rows, bins)] = np.add.reduceat(x, starts, axis=1)
            q[np.ix_(rows, bins)] = np.logical_or.reduceat(m, starts, axis=1)
        q[sl, :] &= depth[sl, None] > 0.0
    return depth


def row_mass(mask, rows, p, tiles):
    f = np.zeros(len(rows), dtype=np.float64)
    for genes, _, _ in tiles:
        f += (mask[np.ix_(rows, genes)] * p[genes]).sum(axis=1)
    return f


def composition(counts, mask, rows, depth, t, p0, tiles):
    if not len(rows):
        return p0
    c = np.zeros_like(p0)
    for sl in strips(len(rows), ROW):
        ixr = rows[sl]
        w = np.minimum(1.0, t / depth[ixr])
        for genes, _, _ in tiles:
            ix = np.ix_(ixr, genes)
            x = np.where(mask[ix], counts[ix], 0).astype(np.float64)
            x *= w[:, None]
            c[genes] += x.sum(axis=0)
    p = p0
    num = c + t * p0
    for _ in range(4):
        a = np.zeros_like(p0)
        for sl in strips(len(rows), ROW):
            ixr = rows[sl]
            f = row_mass(mask, ixr, p, tiles)
            factor = np.minimum(t, depth[ixr]) / f
            for genes, _, _ in tiles:
                a[genes] += (mask[np.ix_(ixr, genes)] * factor[:, None]).sum(axis=0)
        p = num / (a + t)
        p /= p.sum()
    return p


def expected_bins(mask, rows, depth, p, layout, e):
    for sl in strips(len(rows), ROW):
        rr = rows[sl]
        f = row_mass(mask, rr, p, layout.tiles)
        for genes, bins, starts in layout.tiles:
            mass = np.add.reduceat(mask[np.ix_(rr, genes)] * p[genes], starts, axis=1)
            exposure = (mass / f[:, None]) * depth[rr, None]
            small = exposure.astype(np.float32)
            np.maximum(small, MIN_EXPOSURE, out=small, where=mass > 0.0)
            e[np.ix_(rr, bins)] = small


def log_ratio(y, e):
    return (np.log1p(y) - np.log1p(e)) / LN2


def mad(x):
    return float(np.median(np.abs(x - np.median(x))))


def coherent_available(q, rows, blocks, minimum):
    if len(rows) < minimum:
        return False
    found = np.zeros(len(rows), dtype=bool)
    for block in blocks:
        if len(block) >= 2:
            found |= q[np.ix_(rows, block)].sum(axis=1) >= 2
            if np.count_nonzero(found) >= minimum:
                return True
    return False


def row_summaries(y, e, q, layout, rows, screen):
    offset = np.zeros(len(rows), dtype=np.float64)
    amplitudes = np.full(len(rows), np.nan) if screen else None
    coherent = np.zeros(len(rows), dtype=np.intp) if screen else None
    bins, begins = layout.block_bins, layout.block_starts
    if len(bins) == 0:
        return offset, amplitudes, coherent
    width = max(1, min(ROW, 32768 // len(bins)))
    for sl in strips(len(rows), width):
        ix = np.ix_(rows[sl], bins)
        n = np.add.reduceat(q[ix].astype(np.int16), begins, axis=1)
        yy = np.add.reduceat(y[ix], begins, axis=1, dtype=np.float64)
        ee = np.add.reduceat(e[ix], begins, axis=1, dtype=np.float64)
        ll = log_ratio(yy, ee)
        # In a positive-depth row at least one block has an observation.
        offset[sl] = np.nanmedian(np.where(n > 0, ll, np.nan), axis=1)
        if screen:
            for k in range(len(ll)):
                seen = n[k] >= 2
                i = sl.start + k
                coherent[i] = int(seen.sum())
                if coherent[i]:
                    amplitudes[i] = np.quantile(np.abs(ll[k, seen] - offset[i]), 0.8)
    return offset, amplitudes, coherent


def block_contrast(y, e, q, offsets, rows, block, min_bins):
    ix = np.ix_(rows, block)
    n = q[ix].sum(axis=1)
    yy = y[ix].sum(axis=1, dtype=np.float64)
    ee = e[ix].sum(axis=1, dtype=np.float64)
    return log_ratio(yy, ee) - offsets, n >= min_bins


@dataclass(frozen=True)
class Calibration:
    reference: np.ndarray
    p: np.ndarray
    h: np.ndarray
    sigma: np.ndarray
    e: np.ndarray
    offset: np.ndarray


def calibrate(counts, mask, y, q, e, depth, supplied, layout):
    pos = np.flatnonzero(depth > 0.0)
    t = max(1.0, float(np.median(depth[pos]))) if len(pos) else 1.0
    p0 = np.full(counts.shape[1], 1.0 / counts.shape[1], dtype=np.float64)
    pilot = composition(counts, mask, pos, depth, t, p0, layout.tiles)
    reference = np.zeros(len(depth), dtype=bool)
    if supplied.any():
        rt = np.flatnonzero(supplied & (depth > 0))
        reference[rt] = True
        if coherent_available(q, rt, layout.blocks, 5):
            provisional = composition(counts, mask, rt, depth, t, pilot, layout.tiles)
            expected_bins(mask, rt, depth, provisional, layout, e)
            _, amp, _ = row_summaries(y, e, q, layout, rt, True)
            defined = np.isfinite(amp)
            a = amp[defined]
            limit = np.median(a) + max(0.12, 3.0 * 1.4826 * mad(a))
            reference[rt[defined & (amp > limit)]] = False
        ref_changed = len(rt) - int(reference.sum())
    else:
        need = max(2, (layout.j0 + 1) // 2)
        if len(pos) >= 10 and layout.j0 >= need:
            expected_bins(mask, pos, depth, pilot, layout, e)
            off, amp, coherent = row_summaries(y, e, q, layout, pos, True)
            low = (coherent >= need) & (amp <= 0.12)
            high = (coherent >= need) & (amp >= 0.24)
            if np.count_nonzero(low) >= 5 and np.count_nonzero(high) >= 5:
                lr, la = pos[low], off[low]
                supported = passed = 0
                for block in layout.blocks:
                    if len(block) < 2:
                        continue
                    r, ok = block_contrast(y, e, q, la, lr, block, 2)
                    if np.count_nonzero(ok) >= 3:
                        supported += 1
                        passed += int(np.median(np.abs(r[ok])) <= 0.12)
                if supported >= need and 5 * passed >= 4 * supported:
                    reference[lr] = True
        ref_changed = int(reference.sum())
    rr = np.flatnonzero(reference)
    p = composition(counts, mask, rr, depth, t, pilot, layout.tiles)
    expected_bins(mask, pos, depth, p, layout, e)
    offsets = np.zeros(len(depth), dtype=np.float64)
    offsets[pos], _, _ = row_summaries(y, e, q, layout, pos, False)
    h = np.zeros(y.shape[1], dtype=np.float64)
    sigma = np.full(y.shape[1], 0.22, dtype=np.float64)
    if len(rr) >= 2:
        for genes, bins, starts in layout.tiles:
            freq = np.zeros(len(genes), dtype=np.intp)
            for sl in strips(len(rr), ROW):
                freq += mask[np.ix_(rr[sl], genes)].sum(axis=0)
            den = layout.gene_counts[bins]
            h[bins] = np.divide(np.add.reduceat((freq >= 2).astype(np.intp), starts), den,
                                out=np.zeros(len(bins)), where=den > 0)
    if len(rr) >= 5:
        for b in range(y.shape[1]):
            rc = rr[q[rr, b]]
            if len(rc) >= 5:
                r = log_ratio(y[rc, b].astype(np.float64), e[rc, b].astype(np.float64)) - offsets[rc]
                sigma[b] = max(0.12, 1.4826 * mad(r))
    diagnostic('intervention', 0, eligible=int(len(pos)), selected=int(ref_changed), changed=int(ref_changed))
    diagnostic('baseline', 0, reference_count=int(len(rr)), genes=int(len(p)))
    for array in (reference, p, h, sigma, e, offsets):
        array.flags.writeable = False
    return Calibration(reference, p, h, sigma, e, offsets)


def contrast_variance(y, e, es2, n, a):
    dispersion = np.divide(es2, e, out=np.zeros_like(e), where=e > 0.0)
    return log_ratio(y, e) - a, INV_LN2_SQ / (1.0 + e) + dispersion / np.maximum(1, np.minimum(3, n))


def genomic_dose(y, q, layout, cal, z):
    eligible = selected = changed = 0
    delta_total = 0.0
    for ch in layout.chromosomes:
        for bs in strips(len(ch), BIN):
            left, right = max(0, bs.start - 3), min(len(ch), bs.stop + 3)
            halo = ch[left:right]
            out_bins = ch[bs]
            center = slice(3, 3 + len(out_bins))
            shift = slice(3 + left - bs.start, 3 + right - bs.start)
            for rs in strips(y.shape[0], ROW):
                rows = np.arange(rs.start, rs.stop)
                ix = np.ix_(rows, halo)
                shape = (len(rows), len(out_bins) + 6)
                yy, ee = np.zeros(shape), np.zeros(shape)
                qq = np.zeros(shape, dtype=bool)
                yy[:, shift], ee[:, shift], qq[:, shift] = y[ix], cal.e[ix], q[ix]
                ss = np.zeros(shape[1])
                ss[shift] = cal.sigma[halo]**2
                es = ee * ss
                yc, ec, sc, qc = yy[:, center], ee[:, center], es[:, center], qq[:, center]
                a = cal.offset[rows, None]
                rc, vc = contrast_variance(yc, ec, sc, 1, a)
                best_r, best_v = rc.copy(), vc.copy()
                best_n = qc.astype(np.int8)
                sides = []
                for _ in range(2):
                    sides.append((qc.copy(), np.zeros_like(yc), np.zeros_like(ec),
                                  np.zeros_like(sc), np.zeros(qc.shape, dtype=np.int8)))
                for radius in (1, 2, 3):
                    for direction, (live, yl, el, sl, nl) in zip((-1, 1), sides):
                        step = direction * radius
                        dst = slice(center.start + step, center.stop + step)
                        live &= qq[:, dst]
                        np.add(yl, yy[:, dst], out=yl, where=live)
                        np.add(el, ee[:, dst], out=el, where=live)
                        np.add(sl, es[:, dst], out=sl, where=live)
                        nl += live
                    if radius == 2:
                        continue
                    (_, yl, el, sl, nl), (_, yr, er, sr, nr) = sides
                    rl, vl = contrast_variance(yl, el, sl, nl, a)
                    rr, vr = contrast_variance(yr, er, sr, nr, a)
                    nw = 1 + nl + nr
                    take = qc & (nw > best_n)
                    take &= (nl == 0) | (np.abs(rl - rc) <= 0.18 + 1.5 * np.sqrt(vl + vc))
                    take &= (nr == 0) | (np.abs(rr - rc) <= 0.18 + 1.5 * np.sqrt(vr + vc))
                    r, v = contrast_variance(yc + yl + yr, ec + el + er, sc + sl + sr, nw, a)
                    best_n[take], best_r[take], best_v[take] = nw[take], r[take], v[take]
                shrunk = np.sign(best_r) * np.maximum(0.0, np.abs(best_r) - SOFT_THRESHOLD * np.sqrt(best_v))
                pre_store = best_r.astype(np.float32)
                post_store = shrunk.astype(np.float32)
                delta = np.abs(post_store.astype(np.float64) - pre_store)
                eligible += int(qc.sum())
                selected += int(np.count_nonzero(qc & (SOFT_THRESHOLD > 0)))
                changed += int(np.count_nonzero(qc & (delta > 0)))
                delta_total += float(delta[qc].sum())
                z[np.ix_(rows, out_bins)] = np.where(qc, post_store, np.float32(np.nan))
    diagnostic('intervention', 1, eligible=eligible, selected=selected, changed=changed,
               threshold=0.0, mean_absolute_change=delta_total / max(1, eligible))


def fingerprint(y, q, cal, blocks, positive, min_bins):
    n = len(positive)
    minimum = max(3, (n + 9) // 10)
    spread = []
    a = cal.offset[positive]
    for j, block in enumerate(blocks):
        if len(block) < min_bins:
            continue
        r, seen = block_contrast(y, cal.e, q, a, positive, block, min_bins)
        if np.count_nonzero(seen) >= minimum:
            lo, hi = np.quantile(r[seen], [0.1, 0.9])
            spread.append((float(lo - hi), j))
    keep = sorted(spread)[:64]
    x = np.zeros((y.shape[0], len(keep)), dtype=np.float32)
    m = np.zeros(x.shape, dtype=bool)
    for k, (_, j) in enumerate(keep):
        r, seen = block_contrast(y, cal.e, q, a, positive, blocks[j], min_bins)
        x[positive, k] = np.where(seen, r, 0.0)
        m[positive, k] = seen
    return x, m


RAY_OBS_FLOOR = 0.12
RAY_PRED_FLOOR = 0.08
RAY_AMP_FLOOR = 0.20
RAY_RESIDUAL_MAX = 0.55
RAY_MARGIN = 0.06
RAY_PENALTY = 0.025


def ray_data(x, mask):
    values = np.where(mask, x, 0.0).astype(np.float64)
    obs = mask.astype(np.float64)
    energy = np.einsum('if,if->i', values, values)
    signed = np.where(np.abs(values) >= RAY_OBS_FLOOR, np.sign(values), 0.0)
    return values, obs, energy, signed


def ray_coherence(signed, u, a):
    # Masked/weak observations have sign zero; unsupported coordinates have u=0.
    return signed * u >= RAY_PRED_FLOOR / np.maximum(a, 1e-30)[:, None]


def ray_scores(values, obs, energy, signed, profiles):
    n, k = len(values), len(profiles)
    loss = np.full((n, k + 1), np.inf, dtype=np.float64)
    amp = np.zeros_like(loss)
    loss[:, 0] = 1.0
    if k:
        numerator = values @ profiles.T
        denominator = obs @ (profiles * profiles).T
        for g, u in enumerate(profiles, 1):
            d, p = denominator[:, g - 1], numerator[:, g - 1]
            valid = (d >= 1e-6) & np.isfinite(d) & (p > 0.0) & np.isfinite(p)
            a = amp[:, g]
            np.divide(p, d, out=a, where=valid)
            valid &= np.isfinite(a) & (energy > 0.0) & np.isfinite(energy)
            a[~valid] = 0.0
            valid &= ray_coherence(signed, u, a).sum(axis=1) >= 2
            # Full observed row energy includes coordinates missing from this prototype.
            loss[valid, g] = np.clip(1.0 - (p[valid] / energy[valid]) * a[valid], 0.0, 1.0)
            a[~valid] = 0.0
    return loss, amp, loss.argmin(axis=1)


def ray_update(values, obs, amp, group, k):
    updated = []
    for g in range(1, k + 1):
        members = (group == g) & (amp[:, g] > 0.0)
        if np.count_nonzero(members) < 3:
            continue
        a, flags = amp[members, g], obs[members]
        w = (a * a) @ flags
        u = np.divide(a @ values[members], w, out=np.zeros(values.shape[1]),
                      where=(w > 1e-12) & (flags.sum(axis=0) >= 3))
        norm = np.linalg.norm(u)
        if np.isfinite(norm) and norm > 1e-8 and np.count_nonzero(u) >= 2:
            # Reproject after normalization: refitting a absorbs the scale of u.
            updated.append(u / norm)
    return np.asarray(updated).reshape(-1, values.shape[1])


def rays_distinct(u, v, shared):
    if np.count_nonzero(shared) < 2:
        return False
    us, vs = u[shared], v[shared]
    nu, nv = us @ us, vs @ vs
    return nu >= 0.10 and nv >= 0.10 and us @ vs <= 0.95 * np.sqrt(nu * nv)


def ray_prune(signed, profiles, loss, amp, group):
    candidates = []
    for g, u in enumerate(profiles, 1):
        good = (group == g) & (loss[:, g] <= RAY_RESIDUAL_MAX) & (amp[:, g] >= RAY_AMP_FLOOR)
        n = int(np.count_nonzero(good))
        if n >= 5:
            reliable = ray_coherence(signed[good], u, amp[good, g]).sum(axis=0) >= 3
            if np.count_nonzero(reliable) >= 2:
                candidates.append((g - 1, n, reliable))
    kept = []
    for g, _, rg in sorted(candidates, key=lambda item: (-item[1], item[0])):
        if all(rays_distinct(profiles[g], profiles[h], rg & rh) for h, rh in kept):
            kept.append((g, rg))
    return np.asarray(sorted(g for g, _ in kept), dtype=np.intp)


def fit_rays(x, mask):
    values, obs, energy, signed = ray_data(x, mask)
    n, f = values.shape
    active = optimum = np.empty((0, f), dtype=np.float64)
    endpoints = np.empty(0, dtype=np.float64)
    if n < 5:
        return optimum, endpoints
    strength = np.partition(np.abs(values), f - 2, axis=1)[:, f - 2].copy()
    seeded = np.zeros(n, dtype=bool)
    ix = np.arange(n)
    active_residual = np.ones(n, dtype=np.float64)
    objective = 1.0
    for _ in range(min(12, n // 5)):
        priority = np.where(~seeded & (active_residual >= 0.12),
                            active_residual * np.minimum(1.0, strength / 0.40), 0.0)
        worst = int(np.argmax(priority))
        if priority[worst] <= 0.0:
            break
        seeded[worst] = True
        seed = values[worst] / np.sqrt(energy[worst])
        trial = np.vstack((active, seed))
        for _ in range(4):
            loss, amp, group = ray_scores(values, obs, energy, signed, trial)
            trial = ray_update(values, obs, amp, group, len(trial))
            if not len(trial):
                break
        if not len(trial):
            continue
        loss, amp, group = ray_scores(values, obs, energy, signed, trial)
        keep = ray_prune(signed, trial, loss, amp, group)
        if not len(keep):
            continue
        if len(keep) < len(trial):
            trial = trial[keep]
            columns = np.r_[0, keep + 1]
            loss, amp = loss[:, columns], amp[:, columns]
            group = loss.argmin(axis=1)
        best = loss[ix, group]
        if len(trial) >= len(active):
            active, active_residual = trial, best
        penalized = float(best.mean()) + RAY_PENALTY * len(trial)
        if penalized < objective - 1e-12:
            optimum, objective = trial, penalized
            endpoints = np.empty(len(trial), dtype=np.float64)
            for g in range(1, len(trial) + 1):
                good = (group == g) & (loss[:, g] <= RAY_RESIDUAL_MAX) & (amp[:, g] >= RAY_AMP_FLOOR)
                endpoints[g - 1] = np.quantile(amp[good, g], 0.80)
    return optimum, endpoints


def ray_diagnostic(eligible, supported, fit_count, assigned):
    diagnostic('branch_coverage', 11, selected=supported, eligible=eligible)
    diagnostic('branch_applied', 11, selected=fit_count, entries=assigned)
    diagnostic('intervention', 11, selected=supported, eligible=eligible, changed=assigned,
               threshold=RAY_MARGIN, mean_absolute_change=assigned / max(1, eligible))


def infer_clones(x, mask, reference, positive):
    labels = np.full(len(x), -1, dtype=np.int32)
    eligible = positive[~reference[positive]]
    supported = np.empty(len(eligible), dtype=np.intp)
    n = 0
    if x.shape[1] >= 2:
        for sl in strips(len(eligible), ROW):
            rows = eligible[sl]
            vals, flags = x[rows], mask[rows]
            finite = np.isfinite(vals)
            good = (~flags | finite).all(axis=1) & (
                (flags & finite & (np.abs(vals) >= RAY_OBS_FLOOR)).sum(axis=1) >= 2)
            take = rows[good]
            supported[n:n + len(take)] = take
            n += len(take)
    fit_count = min(n, 8192) if n >= 5 else 0
    assigned, k = 0, 0
    if fit_count:
        fit = supported[(np.arange(fit_count, dtype=np.int64) * n) // fit_count]
        profiles, endpoints = fit_rays(x[fit], mask[fit])
        if len(profiles):
            used = np.zeros(len(profiles) + 1, dtype=bool)
            amp_cut = np.r_[np.inf, np.maximum(RAY_AMP_FLOOR, 0.35 * endpoints)]
            for sl in strips(n, ROW):
                rows = supported[sl]
                loss, amp, group = ray_scores(*ray_data(x[rows], mask[rows]), profiles)
                ix = np.arange(len(rows))
                best = loss[ix, group]
                runner = np.partition(loss, 1, axis=1)[:, 1]
                take = ((group > 0) & (best <= RAY_RESIDUAL_MAX) & (runner - best >= RAY_MARGIN)
                        & (amp[ix, group] >= amp_cut[group]))
                winners = group[take]
                labels[rows[take]] = winners
                used[winners] = True
                assigned += int(len(winners))
            ids = np.flatnonzero(used)
            mapping = np.full(len(profiles) + 2, -1, dtype=np.int32)
            mapping[ids] = np.arange(len(ids), dtype=np.int32)
            for sl in strips(len(labels), ROW):
                labels[sl] = mapping[labels[sl]]
            k = int(len(ids))
    ray_diagnostic(int(len(eligible)), int(n), int(fit_count), assigned)
    return labels, k


def history_grid():
    bases = np.array([2., 4.])
    states = np.arange(1., 9.)
    fractions = np.array([0.65, 0.80, 0.95, 1.0])
    delta = np.array([-0.25, -0.125, 0.0, 0.125, 0.25])
    mu = delta[None, None, :, None] + np.log2(
        1.0 + fractions[None, :, None, None] * (states[None, None, None, :] / bases[:, None, None, None] - 1.0))
    pri = -np.abs(states[None, :] - bases[:, None]) / 0.9
    pri -= logsumexp(pri, axis=1, keepdims=True)
    dp = -0.5 * (delta / 0.125)**2
    dp -= logsumexp(dp)
    return mu, pri[:, None, None, :], dp - np.log(len(fractions))


def infer_history(y, q, layout, cal, labels, k):
    scores = np.full(k, np.nan, dtype=np.float64)
    support_total = fitted = guarded = changed = 0
    total_delta = 0.0
    if k and np.count_nonzero(cal.reference) >= 2 and layout.j0:
        mu, pri, nuisance = history_grid()
        minimum = max(3, (35 * layout.j0 + 99) // 100)
        usable_blocks = [block[cal.h[block] >= 0.5] for block in layout.blocks]
        for g in range(k):
            members = np.flatnonzero(labels == g)
            a = cal.offset[members]
            need = max(3, (len(members) + 1) // 2)
            ll = np.zeros(mu.shape[:-1])
            lack = np.zeros_like(ll)
            j = 0
            for block in usable_blocks:
                if len(block) < 2:
                    continue
                n = q[np.ix_(members, block)].sum(axis=1)
                contributes = n >= 2
                used = int(np.count_nonzero(contributes))
                if used < need:
                    continue
                # On noncallable entries Y=E=0, with no contribution to n.
                ix = np.ix_(members[contributes], block)
                yy = y[ix].sum(axis=1, dtype=np.float64)
                ee = cal.e[ix].astype(np.float64)
                es = (ee * cal.sigma[block]**2).sum(axis=1)
                r, v = contrast_variance(yy, ee.sum(axis=1), es, n[contributes], a[contributes])
                u = np.median(r)
                s2 = 0.07**2 + (np.median(v) + (1.4826 * mad(r))**2) / min(8, used)
                err = (u - mu)**2 / s2
                lack += np.min(err, axis=-1)
                ll += logsumexp(pri - 0.5 * (err + np.log(2.0 * np.pi * s2)), axis=-1)
                j += 1
            support_total += j
            if j < minimum:
                continue
            d0, d1 = (lack / j).min(axis=(1, 2))
            if min(d0, d1) > 4.0:
                continue
            fitted += 1
            totals = logsumexp(ll * (min(12, j) / j) + nuisance[None, None, :], axis=(1, 2))
            raw = float(expit(totals[1] - totals[0]))
            if EQUAL_FIT_GUARD and max(d0, d1) <= 1.0 and abs(d0 - d1) <= 0.25:
                guarded += 1
                changed += int(raw != 0.5)
                total_delta += abs(raw - 0.5)
                scores[g] = 0.5
            else:
                scores[g] = raw
    diagnostic('branch_coverage', 3, selected=int(support_total), eligible=int(k * layout.j0))
    diagnostic('intervention', 3, selected=int(guarded), eligible=int(fitted), changed=int(changed),
               threshold=0.25, mean_absolute_change=total_delta / max(1, fitted))
    return scores


def patch_scale(rgb, centers, radius, lut):
    off = np.arange(-radius, radius + 1, 2)
    y = centers[:, 1, None] + off
    x = centers[:, 0, None] + off
    od = lut[rgb[y[:, :, None], x[:, None, :]]]
    tissue = od.sum(axis=-1) >= 0.30
    frac = tissue.mean(axis=(1, 2))
    use = frac >= 0.25
    feat = np.zeros((len(centers), 9), dtype=np.float64)
    if not use.any():
        return feat, use
    od = od[use]
    m = tissue[use]
    h = 0.65 * od[..., 0] + 0.70 * od[..., 1] + 0.29 * od[..., 2]
    e = 0.07 * od[..., 0] + 0.99 * od[..., 1] + 0.11 * od[..., 2]
    n = m.sum(axis=(1, 2))
    hm = np.where(m, h, 0.0).sum(axis=(1, 2)) / n
    hs = np.sqrt(np.where(m, (h - hm[:, None, None])**2, 0.0).sum(axis=(1, 2)) / n)
    em = np.where(m, e, 0.0).sum(axis=(1, 2)) / n
    patch_median = np.nanmedian(np.where(m, h, np.nan).reshape(len(n), -1), axis=1)
    quadrants = []
    mid = radius // 2
    halves = (slice(None, mid), slice(mid, None))
    for a in halves:
        for b in halves:
            qm = m[:, a, b].reshape(len(n), -1)
            qh = h[:, a, b].reshape(len(n), -1)
            some = qm.any(axis=1)
            med = patch_median.copy()
            if some.any():
                med[some] = np.nanmedian(np.where(qm[some], qh[some], np.nan), axis=1)
            quadrants.append(med)
    mx, my = m[:, :, 1:] & m[:, :, :-1], m[:, 1:, :] & m[:, :-1, :]
    g_sum = (np.where(mx, np.abs(h[:, :, 1:] - h[:, :, :-1]), 0.0).sum(axis=(1, 2)) +
             np.where(my, np.abs(h[:, 1:, :] - h[:, :-1, :]), 0.0).sum(axis=(1, 2)))
    pairs = mx.sum(axis=(1, 2)) + my.sum(axis=(1, 2))
    feat[use] = np.column_stack((frac[use], hm, hs, em, *quadrants, g_sum / np.maximum(1, pairs)))
    return feat, use


def sorted_groups(rows, keys):
    if len(rows):
        values = keys[rows]
        order = np.argsort(values, kind='stable')
        values = values[order]
        yield from np.split(rows[order], np.flatnonzero(values[1:] != values[:-1]) + 1)


def image_features(data, sections):
    okay = np.zeros(len(sections), dtype=bool)
    if not bool(data.get('image_available', False)):
        return None, okay
    rgb = data['image_rgb']
    xy = data['image_coordinates']
    height, width = rgb.shape[:2]
    in_bounds = (np.isfinite(xy).all(axis=1) & (xy[:, 0] >= 0) & (xy[:, 0] < width) &
                 (xy[:, 1] >= 0) & (xy[:, 1] < height))
    candidates = np.flatnonzero(data['image_mask'] & in_bounds)
    centers = np.floor(xy[candidates] + 0.5).astype(np.intp)
    interior = ((centers[:, 0] >= 20) & (centers[:, 0] < width - 20) &
                (centers[:, 1] >= 20) & (centers[:, 1] < height - 20))
    candidates, centers = candidates[interior], centers[interior]
    feature = np.zeros((len(sections), 18), dtype=np.float32)
    lut = -np.log((np.arange(256, dtype=np.float64) + 1.0) / 256.0)
    for sl in strips(len(candidates), 256):
        low, use_low = patch_scale(rgb, centers[sl], 8, lut)
        high, use_high = patch_scale(rgb, centers[sl], 20, lut)
        keep = use_low & use_high
        r = candidates[sl][keep]
        okay[r] = True
        feature[r, :9], feature[r, 9:] = low[keep], high[keep]
    del rgb
    for rows in sorted_groups(np.flatnonzero(okay), sections):
        for j in range(18):
            v = feature[rows, j].astype(np.float64)
            feature[rows, j] = np.clip((v - np.median(v)) / max(0.05, 1.4826 * mad(v)), -4.0, 4.0)
        if SHUFFLE_IMAGE_FEATURES and len(rows) >= 2:
            permuted = rows[(np.arange(len(rows)) + len(rows) // 2) % len(rows)]
            for j in range(18):
                feature[rows, j] = feature[permuted, j]
    return feature, okay


def bounded_distance(points, origin):
    # Preserve tiny local differences even if unrelated candidates are extreme.
    with np.errstate(over='ignore'):
        ds = points - origin
        d = np.hypot(ds[:, 0], ds[:, 1])
    over = ~np.isfinite(d)
    positive = d > 0
    if not positive.any():
        return d
    if over.any():
        logd = np.full(len(d), -np.inf)
        good = positive & ~over
        logd[good] = np.log(d[good])
        ds = points[over] * 0.25 - origin * 0.25
        logd[over] = np.log(np.hypot(ds[:, 0], ds[:, 1])) + np.log(4.)
        central = np.sort(logd[positive])
        n = len(central)
        logmed = central[n // 2] if n % 2 else np.logaddexp(central[n // 2 - 1], central[n // 2]) - LN2
        return expit(logd - logmed)
    central = np.sort(d[positive])
    n = len(central)
    lo, hi = central[(n - 1) // 2], central[n // 2]
    median = lo + 0.5 * (hi - lo)
    factor = np.maximum(d, median)
    ds, ms = d / factor, median / factor
    return ds / (ds + ms)


def ranked_edges(row, pool, coords, x, m, feature, patch):
    d = bounded_distance(coords[pool], coords[row])
    common = m[pool] & m[row]
    n = common.sum(axis=1)
    dif = x[pool].astype(np.float64) - x[row]
    dif[~common] = 0.0
    t = np.sqrt(np.square(dif).sum(axis=1) / np.maximum(1, n))
    rna = np.where(n >= 2, t / (1.0 + t), 0.5)
    key = d + rna
    pre_order = np.lexsort((pool, d, key))
    post_order = pre_order.copy()
    active = False
    if patch[row]:
        slots = np.flatnonzero(patch[pool[pre_order]])
        if len(slots) >= 2:
            active = True
            entries = pre_order[slots]
            h = np.sqrt(np.square(feature[pool[entries]].astype(np.float64) - feature[row]).mean(axis=1))
            score = key[entries] + 0.9 * h / (1.0 + h)
            post_order[slots] = entries[np.lexsort((pool[entries], d[entries], score))]
    pre, post = pre_order[:8], post_order[:8]
    exchanges = int(np.count_nonzero(pre != post))
    # Canonical summation makes within-set rank exchanges value-invariant.
    pre = pre[np.argsort(pool[pre])]
    post = post[np.argsort(pool[post])]
    weight = 1.0 / (1.0 + key)
    return pool[pre], weight[pre], pool[post], weight[post], active, exchanges


def combine(z, q, base, rows, weights, bs):
    observed = q[rows, bs] & (weights[..., None] > 0.0)
    w = np.where(observed, weights[..., None], 0.0)
    values = np.where(observed, z[rows, bs], 0.0)
    normalizer = w.sum(axis=1)
    average = np.divide((w * values).sum(axis=1), normalizer,
                        out=np.zeros_like(normalizer), where=normalizer > 0.0)
    result = np.where(normalizer > 0, 0.65 * base.astype(np.float64) + 0.35 * average, base)
    return result.astype(np.float32), normalizer > 0.0


def spatial_average(data, depth, reference, x, m, z, q, out):
    sections = np.unique(data['section_ids'], return_inverse=True)[1]
    feature, patch = image_features(data, sections)
    coords = data['coordinates'].astype(np.float64, copy=False)
    valid = data.get('spatial_valid_mask', None)
    geo = (depth > 0.0) & np.isfinite(coords).all(axis=1)
    if valid is not None:
        geo &= valid
    slots = exchanges = eligible = selected = changed = entries = 0
    total_delta = 0.0
    for rs in strips(len(depth), ROW):
        for bs in strips(z.shape[1], BIN):
            out[rs, bs] = z[rs, bs]
            if patch[rs].any():
                eligible += int(np.count_nonzero(q[rs, bs] & patch[rs, None]))
    for rows in sorted_groups(np.flatnonzero(geo), 2 * sections + reference):
        if len(rows) < 2:
            continue
        ordered = [np.lexsort((rows, coords[rows, ax])) for ax in (0, 1)]
        rank = [np.argsort(order) for order in ordered]
        for sl in strips(len(rows), ROW):
            queries = rows[sl]
            n0 = np.zeros((len(queries), 8), dtype=np.intp)
            n1 = n0.copy()
            w0 = np.zeros(n0.shape)
            w1 = w0.copy()
            activated = np.zeros(len(queries), dtype=bool)
            differs = np.zeros_like(activated)
            for k, row in enumerate(queries):
                a = sl.start + k
                pools = [order[max(0, r[a] - 16):r[a] + 17] for order, r in zip(ordered, rank)]
                local = np.union1d(*pools)
                pool = rows[local[local != a]]
                bp, bw, ap, aw, use, moves = ranked_edges(row, pool, coords, x, m, feature, patch)
                length = len(bp)
                n0[k, :length], w0[k, :length] = bp, bw
                n1[k, :length], w1[k, :length] = ap, aw
                activated[k] = use
                differs[k] = not np.array_equal(bp, ap)
                slots += length
                exchanges += moves
            for bs in strips(z.shape[1], BIN):
                base = z[queries, bs]
                calling = q[queries, bs]
                after, supported = combine(z, q, base, n1, w1, bs)
                out[queries, bs] = after
                entries += int(np.count_nonzero(calling & supported))
                if activated.any():
                    selected += int(np.count_nonzero(calling[activated]))
                if differs.any():
                    before, _ = combine(z, q, base[differs], n0[differs], w0[differs], bs)
                    sel = calling[differs]
                    delta = np.abs(after[differs][sel].astype(np.float64) - before[sel])
                    changed += int(np.count_nonzero(delta > IMAGE_CHANGE_ATOL))
                    total_delta += float(delta.sum())
    diagnostic('branch_coverage', 2, selected=int(patch.sum()), eligible=int(len(depth)))
    diagnostic('branch_applied', 2, selected=int(exchanges), entries=int(slots))
    diagnostic('intervention', 2, selected=int(selected), eligible=int(eligible), changed=int(changed),
               threshold=IMAGE_CHANGE_ATOL, mean_absolute_change=total_delta / max(1, eligible))
    diagnostic('smoothing', 4, entries=int(entries), mean_own_weight=0.65 if entries else 0.0)


def save_output(path, cna, q, labels, scores, reference):
    with path.open('wb') as dest:
        np.savez_compressed(dest, relative_cna=cna, callable_mask=q, clone_labels=labels,
                            wgd_clone_ids=np.arange(len(scores), dtype=np.int32), wgd_score=scores,
                            normal_reference_mask=reference)


def run(input_path, output_path):
    parent = output_path.parent
    parent.mkdir(parents=True, exist_ok=True)
    with np.load(input_path, allow_pickle=False) as data:
        s = len(data['spot_ids'])
        gids = data['gene_ids']
        g, b = len(gids), len(data['bin_ids'])
        if not s or not g or not b:
            ray_diagnostic(0, 0, 0, 0)
            save_output(output_path, np.full((s, b), np.nan, dtype=np.float32),
                        np.zeros((s, b), dtype=bool), np.full(s, -1, dtype=np.int32),
                        np.empty(0, dtype=np.float64), np.zeros(s, dtype=bool))
            return
        layout = make_layout(data, gids)
        del gids
        supplied = data.get('reference_mask', np.zeros(s, dtype=bool))
        with tempfile.TemporaryDirectory(prefix='.dosage-', dir=parent) as name:
            root = Path(name)
            shape = (s, b)
            sb = s * b
            with zipfile.ZipFile(input_path) as bundle:
                input_bytes = sum(bundle.getinfo(n).file_size for n in ('counts.npy', 'count_mask.npy'))
                require_space(root, max(input_bytes + 9 * sb, 13 * sb, 15 * sb + 10 * s) + COPY)
                counts, mask = spool_counts(bundle, root)
            y = make_plane(root, 'y', shape, np.float32)
            e = make_plane(root, 'e', shape, np.float32)
            q = make_plane(root, 'q', shape, bool)
            depth = observed_bins(counts, mask, layout, y, q)
            cal = calibrate(counts, mask, y, q, e, depth, supplied, layout)
            # No view of the input maps survives these phases.
            del counts, mask, e
            (root / 'counts.npy').unlink()
            (root / 'count_mask.npy').unlink()
            pos = np.flatnonzero(depth > 0.0)
            x, m = fingerprint(y, q, cal, layout.blocks, pos, 2)
            labels, k = infer_clones(x, m, cal.reference, pos)
            scores = infer_history(y, q, layout, cal, labels, k)
            z = make_plane(root, 'z', shape, np.float32)
            genomic_dose(y, q, layout, cal, z)
            reference = cal.reference
            del y, cal
            (root / 'y').unlink()
            (root / 'e').unlink()
            final = make_plane(root, 'final', shape, np.float32)
            spatial_average(data, depth, reference, x, m, z, q, final)
            del z, x, m
            (root / 'z').unlink()
            save_output(output_path, final, q, labels, scores, reference)
            del final, q


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--input', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    run(args.input, args.output)


if __name__ == '__main__':
    main()
