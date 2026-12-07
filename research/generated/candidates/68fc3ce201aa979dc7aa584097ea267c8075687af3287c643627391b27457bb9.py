import argparse
import contextlib
import errno
import json
import math
import os
import shutil
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path

for _var in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[_var] = '2'

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import logsumexp


def report(stage, mechanism_id, **values):
    print('[bioalgo-diagnostic] ' + json.dumps(dict(stage=stage, mechanism_id=mechanism_id, **values), allow_nan=False))


def stat(values):
    if len(values) == 0:
        return {}
    return dict(statistic_min=float(np.min(values)), statistic_median=float(np.median(values)),
                statistic_max=float(np.max(values)))


def rowslices(n, width=1):
    step = max(1, min(64, 131072 // max(width, 1)))
    for i in range(0, n, step):
        yield slice(i, min(n, i + step))


class Arena:
    def __init__(self, stack, output, mapped, capacity):
        self.root = None
        self.maps = []
        parent = output.parent
        if shutil.disk_usage(parent).free < capacity:
            raise OSError(errno.ENOSPC, 'insufficient capacity for predictions and required scratch', str(parent))
        if mapped:
            self.root = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix='.candidate-', dir=parent)))
            stack.callback(self.close)

    def close(self):
        for a in reversed(self.maps):
            a._mmap.close()
        self.maps.clear()

    def create(self, name, shape, dtype):
        if self.root is None or math.prod(shape) == 0:
            return np.empty(shape, dtype=dtype)
        path = self.root / (name + '.npy')
        a = np.lib.format.open_memmap(path, mode='w+', dtype=dtype, shape=shape)
        self.maps.append(a)
        if hasattr(os, 'posix_fallocate'):
            with path.open('r+b') as f:
                try:
                    os.posix_fallocate(f.fileno(), 0, path.stat().st_size)
                except OSError as exc:
                    if exc.errno not in (errno.EINVAL, errno.ENOSYS, errno.EOPNOTSUPP):
                        raise
                    # Allocate the payload by ordinary bounded writes before mapped computation.
                    f.seek(a.offset)
                    chunk = bytes(1024 * 1024)
                    for left in range(a.nbytes, 0, -len(chunk)):
                        f.write(chunk[:min(left, len(chunk))])
                    f.flush()
        else:
            with path.open('r+b') as f:
                f.seek(a.offset)
                chunk = bytes(1024 * 1024)
                for left in range(a.nbytes, 0, -len(chunk)):
                    f.write(chunk[:min(left, len(chunk))])
                f.flush()
        return a

    def load(self, archive, zipped, name):
        if self.root is None:
            return archive[name]
        member = name + '.npy'
        path = self.root / member
        with zipped.open(member) as src, path.open('xb') as dst:
            shutil.copyfileobj(src, dst, length=1024 * 1024)
        a = np.load(path, mmap_mode='r', allow_pickle=False)
        self.maps.append(a)
        return a


@dataclass
class Axes:
    order: np.ndarray
    edges: np.ndarray
    chrom: list
    blocks: list
    block_chrom: np.ndarray


def host_axes(mapping, genes, chromosomes):
    size = chromosomes.size
    order = np.lexsort((genes, mapping))
    edges = np.searchsorted(mapping[order], np.arange(size + 1))
    groups = {}
    for b, ch in enumerate(chromosomes):
        groups.setdefault(ch, []).append(b)
    chrom = [np.asarray(g, dtype=np.intp) for g in groups.values()]
    blocks = []
    block_chrom = []
    for c, ix in enumerate(chrom):
        for k in range(0, ix.size, 4):
            blocks.append(ix[k:k + 4])
            block_chrom.append(c)
    return Axes(order, edges, chrom, blocks, np.asarray(block_chrom, dtype=np.intp))


def gene_tiles(axes):
    for lo in range(0, axes.edges.size - 1, 64):
        hi = min(lo + 64, axes.edges.size - 1)
        start = axes.edges[lo]
        gx = axes.order[start:axes.edges[hi]]
        yield slice(lo, hi), gx, axes.edges[lo:hi] - start


def aggregate(counts, mask, axes, A, C):
    for bins, gx, starts in gene_tiles(axes):
        for rr in rowslices(counts.shape[0], gx.size):
            assayed = mask[rr, gx]
            obs = counts[rr, gx].astype(np.float64, copy=False)
            np.copyto(obs, 0., where=~assayed)
            A[rr, bins] = np.add.reduceat(assayed, starts, axis=1, dtype=np.uint16)
            C[rr, bins] = np.add.reduceat(obs, starts, axis=1, dtype=np.float64)
    return A.sum(axis=1, dtype=np.float64), C.sum(axis=1, dtype=np.float64)


def gene_rates(counts, mask, axes, rows, depth, n_assayed, prior, mass):
    if rows.size == 0:
        return prior
    q = np.empty(counts.shape[1], dtype=np.float64)
    for _, gx, _ in gene_tiles(axes):
        total = np.zeros(gx.size, dtype=np.float64)
        n = np.zeros(gx.size, dtype=np.int64)
        for rr in rowslices(rows.size, gx.size):
            r = rows[rr]
            assayed = mask[np.ix_(r, gx)]
            t = counts[np.ix_(r, gx)].astype(np.float64, copy=False)
            np.copyto(t, 0., where=~assayed)
            t *= (n_assayed[r] / depth[r])[:, None]
            np.minimum(t, 64., out=t)
            total += t.sum(axis=0, dtype=np.float64)
            n += assayed.sum(axis=0)
        if np.isscalar(prior):
            q[gx] = (total + mass * prior) / (n + mass)
        else:
            q[gx] = (total + mass * prior[gx]) / (n + mass)
    return q


def contrasts(mask, axes, q, depth, A, C, callable_mask, E, Z, V):
    for bins, gx, starts in gene_tiles(axes):
        rate = q[gx]
        for rr in rowslices(A.shape[0], gx.size):
            P = mask[rr, gx] * rate
            E[rr, bins] = np.add.reduceat(P, starts, axis=1, dtype=np.float64)
    for rr in rowslices(A.shape[0], A.shape[1]):
        e = E[rr]
        pi = e.sum(axis=1, dtype=np.float64)
        factor = np.divide(depth[rr], pi, out=np.zeros_like(pi), where=pi > 0)
        e *= factor[:, None]
        z = np.log2((C[rr] + 4.) / (e + 4.))
        support = callable_mask[rr]
        for i in range(z.shape[0]):
            if depth[rr.start + i] <= 0:
                z[i].fill(np.nan)
                continue
            preferred = support[i] & (e[i] >= 1.)
            if not np.any(preferred):
                preferred = support[i]
            z[i] -= np.median(z[i, preferred])
            z[i, ~support[i]] = np.nan
        np.clip(z, -2., 2., out=z)
        Z[rr] = z
        for j, ix in enumerate(axes.blocks):
            excess = e[:, ix]
            observed = support[:, ix]
            weights = excess / (excess + 4.)
            valid = ((observed.sum(axis=1) >= (ix.size + 1) // 2) &
                     (excess.sum(axis=1) >= 3.))
            value = np.sum(weights * np.where(observed, Z[rr][:, ix], 0.), axis=1)
            denom = weights.sum(axis=1)
            V[rr, j] = np.divide(value, denom, out=np.full(value.shape, np.nan), where=valid)


def supplied_scout(V, positive, supplied):
    s, f = V.shape
    burden = np.zeros(s)
    altered = np.zeros(s)
    adequate = np.zeros(s, dtype=bool)
    for rr in rowslices(s, f):
        x = V[rr].astype(np.float64)
        observed = np.isfinite(x)
        n = observed.sum(axis=1)
        ok = positive[rr] & (n >= max(3, (f + 1) // 2))
        adequate[rr] = ok
        x = np.where(observed, x, 0.)
        b = np.minimum(x * x, 1.).sum(axis=1)
        burden[rr] = np.sqrt(np.divide(b, n, out=np.zeros_like(b), where=ok))
        hits = (np.abs(x) >= 0.28).sum(axis=1)
        altered[rr] = np.divide(hits, n, out=np.zeros_like(b), where=ok)
    initial = supplied & positive
    used = initial.copy()
    cohort = adequate & initial
    threshold = None
    if cohort.sum() >= 5:
        med = np.median(burden[cohort])
        threshold = float(med + max(0.12, 3. * np.median(np.abs(burden[cohort] - med))))
        used[cohort & (altered >= 0.20) & (burden > threshold)] = False
    changed = int(np.count_nonzero(used != initial))
    fields = stat(burden[adequate & initial])
    if threshold is not None:
        fields['threshold'] = threshold
    report('intervention', 0, eligible=int(positive.sum()), selected=changed, changed=changed, **fields)
    return used


def scout_views(block_chrom):
    # Within each multi-block chromosome alternate; carry the phase across
    # these chromosomes to balance the two totals. Assign singletons last.
    sizes = np.bincount(block_chrom)
    views = ([], [])
    singletons = []
    side = 0
    for j, ch in enumerate(block_chrom):
        if sizes[ch] == 1:
            singletons.append(j)
        else:
            views[side].append(j)
            side ^= 1
    for j in singletons:
        views[side].append(j)
        side ^= 1
    return tuple(np.asarray(sorted(view), dtype=np.intp) for view in views)


def scout_tiles(V, E, call, rows, features, bins, real_bins):
    for rr in rowslices(rows.size, bins.size):
        ix = rows[rr]
        x = V[ix[:, None], features].astype(np.float64)
        finite = np.isfinite(x)
        expected = E[ix[:, None, None], bins[None, :, :]]
        present = call[ix[:, None, None], bins[None, :, :]] & real_bins[None, :, :]
        np.copyto(expected, 0., where=~present)
        t = expected.sum(axis=2, dtype=np.float64)
        w = t / (t + 4.)
        w[~finite] = 0.
        x[~finite] = 0.
        yield rr, x, w


def scout_view_fit(V, E, call, rows, features, blocks):
    if rows.size < 2:
        return None
    width = max(blocks[j].size for j in features)
    bins = np.zeros((features.size, width), dtype=np.intp)
    real_bins = np.zeros_like(bins, dtype=bool)
    for k, j in enumerate(features):
        block = blocks[j]
        bins[k, :block.size] = block
        real_bins[k, :block.size] = True

    def tiles():
        return scout_tiles(V, E, call, rows, features, bins, real_bins)

    burden = np.empty(rows.size, dtype=np.float64)
    for rr, x, w in tiles():
        mass = w.sum(axis=1)
        if np.any(mass <= 0.):
            return None
        burden[rr] = np.sqrt((w * x * x).sum(axis=1) / mass)
    order = np.argsort(burden, kind='stable')
    tail = max(1, rows.size // 4)
    seeds = np.full(rows.size, -1, dtype=np.int8)
    seeds[order[:tail]] = 0
    seeds[order[-tail:]] = 1
    sums = np.zeros((2, features.size), dtype=np.float64)
    mass = np.zeros_like(sums)

    def reduce_tile(x, w, labels):
        wx = w * x
        for g in (0, 1):
            subset = labels == g
            sums[g] += wx[subset].sum(axis=0)
            mass[g] += w[subset].sum(axis=0)

    for rr, x, w in tiles():
        reduce_tile(x, w, seeds[rr])
    previous = None
    labels = np.empty(rows.size, dtype=np.int8)
    for _ in range(6):
        supported = mass > 0.
        if not supported.any(axis=1).all():
            return None
        centroids = np.divide(sums, mass, out=np.zeros_like(sums), where=supported)
        sums.fill(0.)
        mass.fill(0.)
        for rr, x, w in tiles():
            losses = []
            for g in (0, 1):
                common = w * supported[g]
                denom = common.sum(axis=1)
                if np.any(denom <= 0.):
                    return None
                losses.append((common * np.square(x - centroids[g])).sum(axis=1) / denom)
            labels[rr] = losses[1] < losses[0]
            reduce_tile(x, w, labels[rr])
        if not (np.any(labels == 0) and np.any(labels == 1)):
            return None
        if previous is not None and np.array_equal(labels, previous):
            break
        previous = labels.copy()
    # Report centroids of the returned membership, including at the cap.
    shared = (mass > 0.).all(axis=0)
    rms = None
    if shared.any():
        means = sums[:, shared] / mass[:, shared]
        rms = np.sqrt(np.mean(means * means, axis=1))
    return labels, rms


def scout_report(eligible=0, fitted=0, corroborated=0, oriented=0, used=0, gaps=()):
    report('branch_coverage', 20, selected=fitted, eligible=eligible)
    report('branch_applied', 20, selected=oriented, entries=corroborated)
    report('intervention', 20, selected=used, eligible=eligible, changed=used,
           mean_absolute_change=used / eligible if eligible else 0., **stat(gaps))


def scout(V, E, call, positive, blocks, block_chrom):
    used = np.zeros(V.shape[0], dtype=bool)
    views = scout_views(block_chrom)
    if min(map(len, views)) < 3:
        scout_report()
        return used
    eligible = positive.copy()
    for rr in rowslices(V.shape[0], V.shape[1]):
        for features in views:
            eligible[rr] &= np.isfinite(V[rr, features]).sum(axis=1) >= 3
    rows = np.flatnonzero(eligible)
    n = int(rows.size)
    fits = [scout_view_fit(V, E, call, rows, features, blocks) for features in views]
    gaps = tuple(float(abs(fit[1][1] - fit[1][0])) for fit in fits
                 if fit is not None and fit[1] is not None)
    if any(fit is None for fit in fits):
        scout_report(eligible=n, gaps=gaps)
        return used
    (a, rms_a), (b, rms_b) = fits
    if np.count_nonzero(a == b) < np.count_nonzero(a != b):
        b = 1 - b
        if rms_b is not None:
            rms_b = rms_b[::-1]
    agreement = a == b
    for g in (0, 1):
        size_a = int(np.count_nonzero(a == g))
        size_b = int(np.count_nonzero(b == g))
        overlap = int(np.count_nonzero(agreement & (a == g)))
        if overlap < 4 or 5 * overlap < 4 * max(size_a, size_b):
            scout_report(eligible=n, fitted=n, gaps=gaps)
            return used
    corroborated = int(np.count_nonzero(agreement))
    if rms_a is not None and rms_b is not None:
        low = int(np.argmin(rms_a))
        if (int(np.argmin(rms_b)) == low and
                all(rms[low] <= 0.13 and rms[1 - low] - rms[low] >= 0.08
                    for rms in (rms_a, rms_b))):
            used[rows[agreement & (a == low)]] = True
            scout_report(eligible=n, fitted=n, corroborated=corroborated,
                         oriented=corroborated, used=int(np.count_nonzero(used)), gaps=gaps)
            return used
    scout_report(eligible=n, fitted=n, corroborated=corroborated, gaps=gaps)
    return used


def genomic(axes, E, Z, callable_mask, H):
    eligible = changed = 0
    change_total = 0.
    for rr in rowslices(Z.shape[0], Z.shape[1]):
        for ix in axes.chrom:
            e = E[rr][:, ix]
            wanted = callable_mask[rr][:, ix]
            z = np.where(wanted, Z[rr][:, ix], 0.)
            w = e / (e + 4.)
            wz = w * z
            num, den, exposure = wz.copy(), w.copy(), e.copy()
            for d in (1, 2):
                num[:, d:] += wz[:, :-d] / (1. + d)
                num[:, :-d] += wz[:, d:] / (1. + d)
                den[:, d:] += w[:, :-d] / (1. + d)
                den[:, :-d] += w[:, d:] / (1. + d)
                exposure[:, d:] += e[:, :-d]
                exposure[:, :-d] += e[:, d:]
            u = np.divide(num, den, out=np.zeros_like(num), where=wanted)
            h = 0.055 + 0.14 / np.sqrt(1. + exposure)
            post = np.copysign(np.maximum(0., np.abs(u) - h), u).astype(np.float32)
            post[~wanted] = np.nan
            H[rr, ix] = post
            dif = np.abs(post[wanted].astype(np.float64) - u.astype(np.float32)[wanted])
            eligible += dif.size
            changed += int(np.count_nonzero(dif))
            change_total += float(dif.sum())
    fields = {'mean_absolute_change': change_total / eligible} if eligible else {}
    report('intervention', 1, eligible=eligible, selected=eligible, changed=changed, **fields)


def image_features(rgb, xy, mask):
    feat = np.zeros((mask.size, 40), dtype=np.float32)
    ok = np.zeros(mask.size, dtype=bool)
    rgb_mean = np.zeros((mask.size, 3), dtype=np.float32)
    height, width = rgb.shape[:2]
    if height == 0 or width == 0:
        return feat, ok, rgb_mean
    possible = mask & np.isfinite(xy).all(axis=1)
    for i in np.flatnonzero(possible):
        x, y = (math.floor(float(a) + 0.5) for a in xy[i])
        if x < 24 or y < 24 or x + 24 > width or y + 24 > height:
            continue
        patch = rgb[y-24:y+24, x-24:x+24]
        od = -np.log((patch.astype(np.float64) + 1.) / 256.)
        if np.count_nonzero(od.sum(axis=2) >= 0.25) * 10 < 48 * 48:
            continue
        ok[i] = True
        rgb_mean[i] = patch.mean(axis=(0, 1)) / 255.
        j = 0
        for radius in (8, 24):
            crop = od[24-radius:24+radius, 24-radius:24+radius, :]
            for yy in (0, radius):
                for xx in (0, radius):
                    sub = crop[yy:yy+radius, xx:xx+radius]
                    r, b = sub[:, :, 0], sub[:, :, 2]
                    dx = np.minimum(1., np.abs(np.diff(r, axis=1)))
                    dy = np.minimum(1., np.abs(np.diff(r, axis=0)))
                    feat[i, j:j+5] = (np.minimum(1., r / 2.).mean(), np.minimum(1., b / 2.).mean(),
                                      (sub.sum(axis=2) >= 0.5).mean(), np.minimum(1., np.abs(r-b)).mean(),
                                      (dx.sum() + dy.sum()) / (dx.size + dy.size))
                    j += 5
    return feat, ok, rgb_mean


def grouped_rows(section, eligible):
    groups = {}
    for i in np.flatnonzero(eligible):
        groups.setdefault(section[i], []).append(i)
    return groups.values()


def nearest(tree, xy, i):
    k = min(24, xy.shape[0] - 1)
    if k <= 0:
        return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.float64)
    if xy.shape[0] <= 25 or tree is None:
        hits = np.arange(xy.shape[0])
    else:
        radii, _ = tree.query(xy[i], k=k+1, eps=0)
        r = float(radii[-1])
        if np.isfinite(r):
            hits = np.asarray(tree.query_ball_point(xy[i], r + max(1e-150, 8.*np.spacing(r)), eps=0), dtype=np.intp)
        else:
            hits = np.arange(xy.shape[0])
    hits = hits[hits != i]
    if hits.size < k:
        hits = np.delete(np.arange(xy.shape[0]), i)
    # Extreme valid coordinates use extended-range differences, not tree squared distances.
    if tree is None:
        diff = xy[hits].astype(np.longdouble) - xy[i].astype(np.longdouble)
    else:
        diff = xy[hits] - xy[i]
    dist = np.hypot(diff[:, 0], diff[:, 1])
    if hits.size > k:
        cutoff = np.partition(dist, k-1)[k-1]
        strict = np.flatnonzero(dist < cutoff)
        tied = np.flatnonzero(dist == cutoff)
        count = k - strict.size
        if tied.size > count:
            tied = tied[np.argpartition(hits[tied], count-1)[:count]]
        take = np.concatenate((strict, tied))
        hits, dist = hits[take], dist[take]
    order = np.lexsort((hits, dist))
    return hits[order], dist[order]


def available_counts(V):
    n = np.empty(V.shape[0], dtype=np.intp)
    for rr in rowslices(*V.shape):
        n[rr] = np.isfinite(V[rr]).sum(axis=1)
    return n


def borrow(i, donor_rows, edge_cost, E, H, extra_weight=None):
    e = E[donor_rows]
    w = (e / (e + 4.)) / (1. + edge_cost[:, None])
    if extra_weight is not None:
        w *= extra_weight[:, None]
    den = w.sum(axis=0)
    active = (E[i] > 0.) & (den > 0.)
    num = (w * np.where(e > 0., H[donor_rows], 0.)).sum(axis=0)
    lam = 5.2 / (8. + E[i, active])
    pred = H[i].copy()
    pred[active] = (1. - lam) * H[i, active] + lam * num[active] / den[active]
    return pred, active


def spatial(V, E, H, n, section, coords, spatial_ok, feat, image_ok, rgb_mean, out, image_mode='texture'):
    # Nondefault modes are observation-only experimental controls, not CLI or input selectors.
    if image_mode == 'shuffle':
        feat = feat.copy()
        for g in grouped_rows(section, image_ok):
            feat[g] = feat[np.roll(g, 1)]
    elif image_mode == 'rgb':
        feat = rgb_mean
    out[:] = H
    spatial_selected = spatial_changed = screened = swapped = 0
    spatial_delta = 0.
    image_fractions = []
    image_callable = image_changed_rows = 0
    for i in np.flatnonzero(image_ok):
        image_callable += int(np.count_nonzero(E[i] > 0.))
    image_changed_bins = np.zeros(image_ok.shape, dtype=np.intp)
    for group in grouped_rows(section, spatial_ok):
        g = np.asarray(group, dtype=np.intp)
        if g.size < 2:
            continue
        xy = np.ascontiguousarray(coords[g], dtype=np.float64)
        tree = cKDTree(xy) if np.max(np.abs(xy)) < 1e145 else None
        for local, i in enumerate(g):
            hits, dist = nearest(tree, xy, local)
            j = g[hits]
            d_spatial = np.asarray(dist / max(1e-6, dist[-1]), dtype=np.float64)
            vi, vj = V[i].astype(np.float64), V[j].astype(np.float64)
            both = np.isfinite(vj) & np.isfinite(vi)
            count = both.sum(axis=1)
            required = np.maximum(min(4, V.shape[1]), (35 * np.minimum(n[i], n[j]) + 99) // 100)
            diff = np.where(both, vj - vi, 0.)
            d_rna = np.sqrt(np.divide((diff * diff).sum(axis=1), count,
                                     out=np.full(count.size, np.inf), where=count > 0)) / 4.
            keep = (count >= required) & (d_rna <= 0.16)
            if not np.any(keep):
                continue
            j, a = j[keep], d_spatial[keep] + 2. * d_rna[keep]
            screened += j.size
            base = np.sort(np.lexsort((j, a))[:6])
            penalty = np.zeros_like(a)
            with_image = image_ok[i] & image_ok[j]
            if image_mode != 'off' and with_image.any():
                penalty[with_image] = 0.70 * np.abs(feat[j[with_image]].astype(np.float64) - feat[i]).mean(axis=1)
            if image_mode == 'attenuation':
                selected = base
                extra = 1. / (1. + penalty[selected])
            else:
                selected = np.sort(np.lexsort((j, a + penalty))[:6])
                extra = None
            edge_change = 2 * (selected.size - np.intersect1d(base, selected, assume_unique=True).size)
            swapped += edge_change
            pred, active = borrow(i, j[selected], a[selected], E, H, extra)
            out[i] = pred
            change = np.abs(pred[active].astype(np.float64) - H[i, active])
            spatial_selected += int(active.sum())
            spatial_changed += int(np.count_nonzero(change))
            spatial_delta += float(change.sum())
            if edge_change or (extra is not None and np.any(extra != 1.)):
                before, _ = borrow(i, j[base], a[base], E, H)
                target = E[i] > 0.
                image_changed_bins[i] = np.count_nonzero(np.abs(pred[target].astype(np.float64) - before[target]) > 1e-6)
    for i in np.flatnonzero(image_ok):
        denom = int(np.count_nonzero(E[i] > 0.))
        if denom:
            image_fractions.append(int(image_changed_bins[i]) / denom)
            image_changed_rows += int(image_changed_bins[i] > 0)
    all_callable = 0
    for rr in rowslices(*E.shape):
        all_callable += int(np.count_nonzero(E[rr] > 0.))
    fields = {'mean_absolute_change': spatial_delta / all_callable} if all_callable else {}
    report('intervention', 2, eligible=all_callable, selected=spatial_selected, changed=spatial_changed, **fields)
    report('branch_coverage', 3, eligible=int(image_ok.size), selected=int(image_ok.sum()))
    report('intervention', 3, eligible=int(screened), selected=swapped, changed=swapped)
    fields = dict(scale_mean=float(np.mean(image_fractions)), scale_min=min(image_fractions)) if image_fractions else {}
    report('branch_applied', 3, selected=image_changed_rows, entries=image_callable, **fields)


def profile(V, ix):
    threshold = max(2, (ix.size + 3) // 4)
    p = np.full(V.shape[1], np.nan, dtype=np.float64)
    for b in range(p.size):
        vals = V[ix, b]
        finite = np.isfinite(vals)
        if finite.sum() >= threshold:
            p[b] = np.median(vals[finite].astype(np.float64))
    return p


def distances(V, ix, n, p):
    out = np.full(ix.size, np.inf)
    supported = np.isfinite(p)
    for rr in rowslices(ix.size, V.shape[1]):
        rows = ix[rr]
        x = V[rows].astype(np.float64)
        common = np.isfinite(x) & supported
        overlap = common.sum(axis=1)
        loss = np.where(common, x - p, 0.)
        numerator = (loss * loss).sum(axis=1) + 0.25**2 * (n[rows] - overlap)
        need = np.maximum(1, (65 * n[rows] + 99) // 100)
        np.divide(numerator, n[rows], out=out[rr], where=overlap >= need)
    return out


def partition(V, n, positive, used, force_single=False):
    s, f = V.shape
    labels = np.full(s, -1, dtype=np.int32)
    eligible = np.flatnonzero(positive & ~used & (n >= max(3, (2*f + 4)//5)))
    recruited = np.zeros(s, dtype=bool)
    for rr in rowslices(eligible.size, f):
        ix = eligible[rr]
        magnitude = np.abs(V[ix].astype(np.float64))
        recruited[ix] = ((magnitude >= 0.21).sum(axis=1) >= 2) | np.any(magnitude >= 0.40, axis=1)
    seed_rows = np.flatnonzero(recruited)
    m = max(4, (seed_rows.size + 199) // 200)
    leaves = []

    def visit(ix, p, depth):
        split = None
        if not force_single and ix.size >= 2*m and depth < 4:
            d = distances(V, ix, n, p)
            if np.isfinite(d).all():
                first = int(np.argmax(d))
                a = V[ix[first]].astype(np.float64)
                sd = distances(V, ix, n, a)
                choices = np.flatnonzero(np.isfinite(sd) & (np.arange(ix.size) != first))
                if choices.size:
                    second = choices[np.argmax(sd[choices])]
                    b = V[ix[second]].astype(np.float64)
                    for _ in range(8):
                        da = distances(V, ix, n, a)
                        db = distances(V, ix, n, b)
                        if not np.any(np.isfinite(np.minimum(da, db)) == False):
                            left = da <= db
                            l, r = ix[left], ix[~left]
                            if min(l.size, r.size) >= m:
                                a, b = profile(V, l), profile(V, r)
                                continue
                        break
                    else:
                        dl = distances(V, l, n, a)
                        dr = distances(V, r, n, b)
                        if np.isfinite(dl).all() and np.isfinite(dr).all():
                            old = float(d.mean())
                            new = (dl.sum() + dr.sum()) / ix.size
                            if old - new >= max(0.010, 0.18 * old) and np.count_nonzero(np.abs(a-b) >= 0.22) >= 2:
                                split = (l, a, r, b)
        if split is None:
            if np.isfinite(p).any():
                leaves.append((int(ix[0]), p))
        else:
            l, a, r, b = split
            visit(l, a, depth+1)
            visit(r, b, depth+1)

    if seed_rows.size >= m:
        visit(seed_rows, profile(V, seed_rows), 0)
    leaves.sort(key=lambda x: x[0])
    if leaves:
        profiles = np.stack([p for _, p in leaves])
        d = np.stack([distances(V, eligible, n, p) for p in profiles], axis=1)
        best = np.argmin(d, axis=1)
        d1 = d[np.arange(eligible.size), best].copy()
        d[np.arange(eligible.size), best] = np.inf
        d2 = d.min(axis=1)
        for rr in rowslices(eligible.size, f):
            ix = eligible[rr]
            x = V[ix].astype(np.float64)
            p = profiles[best[rr]]
            joint = np.isfinite(x) & np.isfinite(p)
            vals = np.where(np.isfinite(x), x, 0.)
            pp = np.where(joint, p, 0.)
            d0 = (vals * vals).sum(axis=1) / n[ix]
            den = (pp * pp).sum(axis=1)
            proj = (pp * vals).sum(axis=1)
            accept = ((d1[rr] <= 0.14) & (d0 - d1[rr] >= 0.014) &
                      (d2[rr] >= d1[rr] + 0.008) & (den > 0.) & (proj >= 0.65 * den))
            labels[ix[accept]] = best[rr][accept]
        group_rows = [np.flatnonzero(labels == k) for k in range(len(leaves))]
        keep = sorted((g for g in group_rows if g.size >= 4), key=lambda g: g[0])
        labels.fill(-1)
        for new, g in enumerate(keep):
            labels[g] = new
    assigned = int(np.count_nonzero(labels >= 0))
    report('branch_coverage', 4, eligible=int(eligible.size), selected=int(seed_rows.size))
    report('intervention', 4, eligible=int(eligible.size), selected=assigned, changed=assigned)
    return labels


@dataclass
class Evidence:
    observed_both: int
    support: np.ndarray
    y: np.ndarray
    sigma: np.ndarray
    energy: float
    adequate: bool


def adequate(support, y, chrom):
    return (support.size >= 6 and np.unique(chrom[support]).size >= 2 and
            np.count_nonzero(np.abs(y[support]) >= 0.20) >= 2)


def half_evidence(V, groups, used, chrom):
    f = V.shape[1]
    noise = np.full(f, 0.20)
    refs = np.flatnonzero(used)
    for b in range(f):
        z = V[refs, b]
        z = z[np.isfinite(z)].astype(np.float64)
        if z.size >= 3:
            noise[b] = np.median(np.abs(z))
    all_evidence = []
    for group in groups:
        halves = (group[::2], group[1::2])
        need = [max(2, (part.size + 1) // 2) for part in halves]
        y = np.full(f, np.nan)
        sigma = np.full(f, np.nan)
        observed_both = 0
        for b in range(f):
            l, r = (V[part, b] for part in halves)
            l = l[np.isfinite(l)].astype(np.float64)
            r = r[np.isfinite(r)].astype(np.float64)
            if l.size < need[0] or r.size < need[1]:
                continue
            observed_both += 1
            m1, m2 = np.median(l), np.median(r)
            diff = abs(m1 - m2)
            if diff <= 0.25:
                y[b] = (m1 + m2) / 2.
                sigma[b] = max(0.18, 0.5 * diff, noise[b])
        support = np.flatnonzero(np.isfinite(y))
        all_evidence.append(Evidence(observed_both, support, y, sigma, float(np.sum(y[support]**2)),
                                     adequate(support, y, chrom)))
    return all_evidence


def fit_domains(evidence, chrom, singleton_only):
    options = []
    for i, a in enumerate(evidence):
        if singleton_only or not a.adequate or a.energy <= 0.:
            continue
        for j in range(i+1, len(evidence)):
            b = evidence[j]
            if not b.adequate or b.energy <= 0.:
                continue
            joint = np.intersect1d(a.support, b.support, assume_unique=True)
            if not (adequate(joint, a.y, chrom) and adequate(joint, b.y, chrom)):
                continue
            rho = (float(np.sum(a.y[joint]**2)) / a.energy, float(np.sum(b.y[joint]**2)) / b.energy)
            if min(rho) >= 0.60:
                rms = float(np.sqrt(np.mean((a.y[joint] - b.y[joint])**2)))
                options.append((rms, i, j, joint, rho))
    used = set()
    for _, i, j, joint, rho in sorted(options, key=lambda item: item[:3]):
        if i not in used and j not in used:
            used.update((i, j))
            yield (i, j), joint, rho
    for i, e in enumerate(evidence):
        if e.adequate and i not in used:
            yield (i,), e.support, (1.,)


def history(items, domain, chrom, tau):
    u = np.arange(1, 9)
    states = np.arange(1, 17)
    stem = -tau * np.abs(u - 2)
    stem = stem - logsumexp(stem)
    edit = np.exp(-tau * np.abs(states[:, None] - states[None, :]))
    np.fill_diagonal(edit, 0.)
    edit *= 0.45 / edit.sum(axis=1, keepdims=True)
    np.fill_diagonal(edit, 0.55)
    log_edit = np.log(edit)
    beta = np.array([0.75, 1., 1.25])
    means = beta[:, None, None] * np.log2(states[None, None, :] / u[None, :, None])
    _, memberships, counts = np.unique(chrom[domain], return_inverse=True, return_counts=True)
    weight = np.minimum(1., 2. / counts[memberships])
    pair = len(items) == 2
    patterns = ((1, 1), (2, 2), (2, 1), (1, 2)) if pair else ((1,), (2,))
    grid = np.zeros((len(patterns), 3, 8, 8) if pair else (len(patterns), 3, 8))
    for lo in range(0, domain.size, 32):
        ix = domain[lo:lo+32]
        wt = weight[lo:lo+32]
        branch = []
        for e in items:
            sigma = e.sigma[ix, None]
            em = (-0.5 * ((e.y[ix, None] - means[:, :, None, :]) / sigma)**2 -
                  np.log(sigma) - 0.5 * math.log(2. * math.pi))
            # [beta, anchor, block, center], summing terminal v in log space.
            branch.append(logsumexp(em[..., None, :] + log_edit, axis=-1))
        for h, pattern in enumerate(patterns):
            a = branch[0][..., pattern[0]*u-1]
            if pair:
                b = branch[1][..., pattern[1]*u-1]
                by_block = logsumexp(a[:, :, None, :, :] + b[:, None, :, :, :] + stem, axis=-1)
            else:
                by_block = logsumexp(a + stem, axis=-1)
            grid[h] += np.sum(by_block * wt, axis=-1)
    l = logsumexp(grid.reshape((len(patterns), -1)), axis=1) - math.log(grid[0].size)
    p = np.exp(l - logsumexp(l))
    if pair:
        return np.array([p[1]+p[2], p[1]+p[3]])
    return p[1:2]


def wgd(V, labels, used, chrom, singleton_only=False):
    ids = np.unique(labels[labels >= 0]).astype(np.int32)
    scores = np.full(ids.size, np.nan, dtype=np.float64)
    groups = [np.flatnonzero(labels == k) for k in ids]
    ev = half_evidence(V, groups, used, chrom)
    n_refs = int(used.sum())
    fitted_blocks = 0
    paired = 0
    retention = []
    for kinds, domain, rho in fit_domains(ev, chrom, singleton_only) if n_refs else ():
        items = [ev[i] for i in kinds]
        p1 = history(items, domain, chrom, 1.0) - 0.5
        p2 = history(items, domain, chrom, 1.8) - 0.5
        if not (np.isfinite(p1).all() and np.isfinite(p2).all()):
            continue
        n_chr = np.unique(chrom[domain]).size
        for j, k in enumerate(kinds):
            margin = 0. if p1[j]*p2[j] <= 0. else min((p1[j], p2[j]), key=abs)
            scores[k] = 0.5 + margin * rho[j] * min(1., n_refs/4.) * min(1., n_chr/4.)
            fitted_blocks += domain.size
            retention.append(rho[j])
        if len(kinds) == 2:
            paired += 2
    original = sum(e.support.size for e in ev)
    both = sum(e.observed_both for e in ev)
    report('branch_coverage', 5, selected=int(original), eligible=int(both))
    report('branch_applied', 5, selected=len(retention), entries=int(fitted_blocks),
           **({'scale_mean': float(np.mean(retention)), 'scale_min': min(retention)} if retention else {}))
    report('intervention', 5, selected=len(retention), eligible=int(ids.size), changed=len(retention))
    report('branch_coverage', 6, eligible=int(original), selected=int(fitted_blocks))
    report('intervention', 6, eligible=sum(int(e.adequate) for e in ev), selected=paired, changed=paired,
           **stat(retention))
    return ids, scores


def solve(archive, zipped, arena, section, axes, B, *, image_mode='texture', force_single=False, singleton_only=False):
    counts = arena.load(archive, zipped, 'counts')
    mask = arena.load(archive, zipped, 'count_mask')
    S = counts.shape[0]
    shape = (S, B)
    A = arena.create('A', shape, np.uint16)
    C = arena.create('C', shape, np.float64)
    observed_n, depth = aggregate(counts, mask, axes, A, C)
    positive = depth > 0
    call = arena.create('callable', shape, np.bool_)
    for rr in rowslices(S, B):
        call[rr] = (A[rr] > 0) & positive[rr, None]
    H = arena.create('H', shape, np.float32)
    E = arena.create('E', shape, np.float64)
    out = arena.create('cna', shape, np.float32)
    V = arena.create('V', (S, len(axes.blocks)), np.float32)
    supplied = archive['reference_mask']
    if positive.any():
        Z = arena.create('Z', shape, np.float32)
        prior = gene_rates(counts, mask, axes, np.flatnonzero(positive), depth, observed_n, 1., 1.)
        initial = supplied & positive
        preliminary = gene_rates(counts, mask, axes, np.flatnonzero(initial), depth, observed_n, prior, 4.)
        contrasts(mask, axes, preliminary, depth, A, C, call, E, Z, V)
        if supplied.any():
            used = supplied_scout(V, positive, supplied)
        else:
            used = scout(V, E, call, positive, axes.blocks, axes.block_chrom)
        if not np.array_equal(used, initial):
            final = gene_rates(counts, mask, axes, np.flatnonzero(used), depth, observed_n, prior, 4.)
            contrasts(mask, axes, final, depth, A, C, call, E, Z, V)
        genomic(axes, E, Z, call, H)
    else:
        E.fill(0.)
        V.fill(np.nan)
        H.fill(np.nan)
        used = np.zeros(S, dtype=bool)
        if supplied.any():
            report('intervention', 0, selected=0, eligible=0, changed=0)
        else:
            scout_report()
        report('intervention', 1, selected=0, eligible=0, changed=0)
    n = available_counts(V)
    coords = archive['coordinates']
    spatial_valid = (archive['spatial_valid_mask'] if 'spatial_valid_mask' in archive.files else np.ones(S, dtype=bool))
    spatial_ok = positive & spatial_valid & np.isfinite(coords).all(axis=1)
    if bool(archive['image_available']):
        rgb = arena.load(archive, zipped, 'image_rgb')
        feat, image_ok, rgb_mean = image_features(rgb, archive['image_coordinates'], archive['image_mask'])
    else:
        feat, image_ok, rgb_mean = (np.zeros((S, 40), dtype=np.float32), np.zeros(S, dtype=bool),
                                    np.zeros((S, 3), dtype=np.float32))
    spatial(V, E, H, n, section, coords, spatial_ok, feat, image_ok, rgb_mean, out, image_mode)
    labels = partition(V, n, positive, used, force_single)
    ids, scores = wgd(V, labels, used, axes.block_chrom, singleton_only)
    return dict(relative_cna=out, callable_mask=call, normal_reference_mask=used,
                clone_labels=labels, wgd_clone_ids=ids, wgd_score=scores)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    output = Path(args.output).absolute()
    with contextlib.ExitStack() as stack:
        archive = stack.enter_context(np.load(args.input, allow_pickle=False))
        zipped = stack.enter_context(zipfile.ZipFile(args.input))
        section = archive['section_ids']
        chromosomes = archive['bin_chromosomes']
        B = chromosomes.size
        S = section.size
        genes = archive['gene_ids']
        axes = host_axes(archive['gene_to_bin'], genes, chromosomes)
        F = len(axes.blocks)
        input_members = ('counts', 'count_mask', 'image_rgb') if bool(archive['image_available']) else ('counts', 'count_mask')
        input_bytes = sum(zipped.getinfo(name+'.npy').file_size for name in input_members)
        metadata = (genes.nbytes + chromosomes.nbytes + section.nbytes + 768*S + 64*genes.size +
                    192*B + 192*F + 128*math.ceil(F/1) + 128*S)
        states = 39*S*B + 30*S*F
        forecast = input_bytes + metadata + states + 384 * 1024**2
        mapped = forecast > 4 * 1024**3
        output_reserve = 6*S*B + 8*S + 4*1024**2
        scratch = input_bytes + 31*S*B + 4*S*F + 1024**2 if mapped else 0
        arena = Arena(stack, output, mapped, output_reserve + scratch)
        result = solve(archive, zipped, arena, section, axes, B)
        with output.open('wb') as dst:
            np.savez_compressed(dst, **result)


if __name__ == '__main__':
    main()
