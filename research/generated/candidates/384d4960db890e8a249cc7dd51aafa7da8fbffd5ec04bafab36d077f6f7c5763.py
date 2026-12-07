import argparse
import hashlib
import json
import math
import os
import shutil
import tempfile
import zipfile

for _var in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
             'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_var] = '2'

import numpy as np
from scipy.special import logsumexp
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


D, F, V = range(3)
BLOCK = 256


def blocks(n, width=BLOCK):
    for i in range(0, n, width):
        yield i, min(i + width, n)


def members(mask):
    return np.flatnonzero(mask)


def strata(x):
    groups = {}
    for i, value in enumerate(x):
        groups.setdefault(value, []).append(i)
    return [np.asarray(g, dtype=np.intp) for g in groups.values()]


def genome_windows(chroms, width):
    return [ix[a:b] for ix in chroms for a, b in blocks(len(ix), width)]


def hash_number(key):
    return int.from_bytes(hashlib.sha256(key.encode('ascii')).digest(), 'big')


def diagnostic(stage, mechanism_id, **fields):
    print('[bioalgo-diagnostic] ' + json.dumps(dict(stage=stage, mechanism_id=mechanism_id, **fields), allow_nan=False))


def partition_trace(stage, labels):
    print('[bioalgo-partition] ' + json.dumps({'stage': stage, 'labels': labels.tolist()}))


class Storage:
    def __init__(self, path, directory):
        self.archive = zipfile.ZipFile(path)
        self.directory = directory
        self.serial = 0

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.archive.close()

    def have(self, key):
        return key + '.npy' in self.archive.NameToInfo

    def read(self, key):
        name = key + '.npy'
        info = self.archive.getinfo(name)
        with self.archive.open(info) as f:
            if info.file_size <= (64 << 20):
                return np.load(f, allow_pickle=False)
            path = self.path()
            with open(path, 'wb') as out:
                shutil.copyfileobj(f, out, length=1 << 20)
        return np.load(path, allow_pickle=False, mmap_mode='r')

    def path(self):
        self.serial += 1
        return os.path.join(self.directory, str(self.serial) + '.npy')

    def array(self, shape, dtype, fill=None):
        size = math.prod(shape) * np.dtype(dtype).itemsize
        if size >= (32 << 20):
            out = np.lib.format.open_memmap(self.path(), mode='w+', dtype=dtype, shape=shape)
        else:
            out = np.empty(shape, dtype=dtype)
        if fill is not None:
            out.fill(fill)
        return out

    @staticmethod
    def release(array):
        if isinstance(array, np.memmap):
            path = array.filename
            array.flush()
            os.unlink(path)


class Assay:
    def __init__(self, store):
        self.store = store
        self.counts = store.read('counts')
        self.mask = store.read('count_mask')
        self.S, self.G = self.counts.shape
        self.B = len(store.read('bin_ids'))
        self.chroms = strata(store.read('bin_chromosomes'))
        self.windows = genome_windows(self.chroms, 4)
        self.sections = strata(store.read('section_ids'))
        self.supplied = store.read('reference_mask')
        ids = store.read('gene_ids')
        byte_ids = np.char.encode(ids, 'utf-8') if ids.dtype.kind == 'U' else ids
        host = store.read('gene_to_bin')
        self.genes = np.lexsort((byte_ids, store.read('ends'), store.read('starts'), host))
        self.gbin = host[self.genes]
        within = np.zeros(self.B, dtype=np.intp)
        for ix in self.chroms:
            within[ix] = np.arange(len(ix))
        rank = np.arange(self.G) - np.searchsorted(self.gbin, self.gbin, side='left')
        cycle = np.asarray([D, F, D, V])
        self.panel = cycle[(rank + within[self.gbin]) % 4]
        self.positions = [members(self.panel == p) for p in (D, F, V)]
        self.positions.append(np.arange(self.G))  # index 3 is all genes
        self.depth, self.exposure = self.measure_exposure()

    def extract(self, rr, gg):
        axes = np.ix_(rr, gg)
        m = self.mask[axes]
        c = self.counts[axes]
        c[~m] = 0
        return c, m

    def measure_exposure(self):
        depth = np.zeros((4, self.S), dtype=np.float64)
        n = np.zeros((4, self.S), dtype=np.int64)
        rows = np.arange(self.S)
        for p in (D, F, V):
            gg = self.genes[self.positions[p]]
            for a, b in blocks(self.S):
                rr = rows[a:b]
                for lo, hi in blocks(len(gg)):
                    c, m = self.extract(rr, gg[lo:hi])
                    depth[p, a:b] += c.sum(axis=1, dtype=np.float64)
                    n[p, a:b] += m.sum(axis=1)
        depth[3] = depth[:3].sum(axis=0)
        n[3] = n[:3].sum(axis=0)
        e = np.zeros_like(depth)
        np.divide(depth, n, out=e, where=(depth > 0))
        return depth, e

    def fit_rates(self, cohort, panels=(D, F, V)):
        mu = np.ones(self.G, dtype=np.float64)  # canonical gene axis
        for p in panels:
            rr = members(cohort & (self.exposure[p] > 0))
            ix = self.positions[p]
            for lo, hi in blocks(len(ix)):
                pos = ix[lo:hi]
                gg = self.genes[pos]
                total = np.full(hi - lo, 2.0)
                n = np.full(hi - lo, 2, dtype=np.int64)
                for a, b in blocks(len(rr)):
                    r = rr[a:b]
                    c, m = self.extract(r, gg)
                    z = c / self.exposure[p, r, None]
                    np.clip(z, 0.0, 64.0, out=z)
                    total += z.sum(axis=0)
                    n += m.sum(axis=0)
                mu[pos] = total / n
        return mu

    def project(self, p, mu, rows, windows, write_windows=True, raw_mode=None):
        # raw_mode='compact' follows the supplied window order; 'host' scatters by bin index.
        # Return types are always (array or None, array or None), even with empty axes.
        ww = self.store.array((self.S, len(windows)), np.float32, np.nan) if write_windows else None
        raw_size = self.B if raw_mode == 'host' else sum(map(len, windows))
        raw = self.store.array((self.S, raw_size), np.float32, np.nan) if raw_mode else None
        if not len(windows) or not len(rows):
            return ww, raw
        rows = rows[self.exposure[p, rows] > 0]
        pi = self.positions[p]
        pbins = self.gbin[pi]
        raw_offset = 0
        for a, b in blocks(len(windows), 64):
            group = windows[a:b]
            bins = np.concatenate(group)
            lengths = np.array(list(map(len, group)), dtype=np.intp)
            offsets = np.r_[0, np.cumsum(lengths)[:-1]]
            lo = np.searchsorted(pbins, bins, side='left')
            hi = np.searchsorted(pbins, bins, side='right')
            pos = np.concatenate([pi[l:h] for l, h in zip(lo, hi)])
            dest = np.repeat(np.arange(len(bins)), hi - lo)
            gene_blocks = []
            for j, k in blocks(len(pos)):
                targets, starts = np.unique(dest[j:k], return_index=True)
                gene_blocks.append((targets, starts, self.genes[pos[j:k]], mu[pos[j:k]]))
            raw_columns = bins if raw_mode == 'host' else np.arange(raw_offset, raw_offset + len(bins))
            for j, k in blocks(len(rows)):
                rr = rows[j:k]
                C = np.zeros((len(rr), len(bins)), dtype=np.float64)
                E = np.zeros_like(C)
                observed = np.zeros(C.shape, dtype=bool)
                for dest_block, starts, gg, rates in gene_blocks:
                    c, m = self.extract(rr, gg)
                    C[:, dest_block] += np.add.reduceat(c, starts, axis=1, dtype=np.float64)
                    E[:, dest_block] += np.add.reduceat(m * rates, starts, axis=1)
                    observed[:, dest_block] |= np.logical_or.reduceat(m, starts, axis=1)
                E *= self.exposure[p, rr, None]
                X = np.clip(np.log2((C + 2.0) / (E + 2.0)), -2.0, 2.0)
                if raw is not None:
                    raw[np.ix_(rr, raw_columns)] = np.where(observed, X, np.nan)
                if ww is not None:
                    n = np.add.reduceat(observed, offsets, axis=1, dtype=np.int32)
                    z = np.add.reduceat(np.where(observed, X, 0.0), offsets, axis=1)
                    ww[rr, a:b] = np.where(n >= np.minimum(lengths, 2), z / np.maximum(n, 1), np.nan)
            raw_offset += len(bins)
        return ww, raw


def masked_sums(x):
    valid = np.isfinite(x)
    z = np.where(valid, x, 0.0).astype(np.float64, copy=False)
    return np.stack((valid.sum(axis=0), z.sum(axis=0), np.square(z).sum(axis=0)))


def moments(array, rr):
    stats = np.zeros((3, array.shape[1]), dtype=np.float64)
    for lo, hi in blocks(array.shape[1], 128):
        for a, b in blocks(len(rr)):
            stats[:, lo:hi] += masked_sums(array[rr[a:b], lo:hi])
    return stats


def mean_variance(stats):
    n, z, zz = stats
    mean = z / np.maximum(n, 1)
    var = np.maximum(0.0, zz - z * mean) / np.maximum(n - 1, 1)
    return n, mean, var


def row_amplitude(dw):
    s, w = dw.shape
    amp = np.full(s, np.nan)
    n = np.zeros(s, dtype=np.int32)
    peaks = np.zeros((s, 3), dtype=np.float32)
    for a, b in blocks(s):
        largest = np.zeros((b - a, 3), dtype=np.float32)
        for lo, hi in blocks(w):
            z = dw[a:b, lo:hi]
            obs = np.isfinite(z)
            n[a:b] += obs.sum(axis=1, dtype=np.int32)
            x = np.concatenate((largest, np.where(obs, np.abs(z), 0.0)), axis=1)
            largest = np.partition(x, x.shape[1] - 3, axis=1)[:, -3:].copy()
        amp[a:b] = np.where(n[a:b] > 0, largest.sum(axis=1, dtype=np.float64) / (2 * np.clip(n[a:b], 1, 3)), np.nan)
        peaks[a:b] = largest
    return amp, n, peaks.max(axis=1)


def nearest_rank(x, p):
    j = max(0, math.ceil(p * len(x)) - 1)
    return float(np.partition(x, j)[j])


def choose_reference(assay, train):
    supplied = assay.supplied
    positive_d = train & (assay.depth[D] > 0)
    seed = positive_d & supplied if supplied.any() else positive_d
    provisional = assay.fit_rates(seed, (D,))
    dw, _ = assay.project(D, provisional, members(seed if supplied.any() else train), assay.windows)
    amp, n, _ = row_amplitude(dw)
    ref = np.zeros(assay.S, dtype=bool)
    if supplied.any():
        ref = supplied & (assay.depth[3] > 0)
        valid = seed & np.isfinite(amp)
        if valid.sum() >= 5:
            med = np.median(amp[valid])
            mad = np.median(np.abs(amp[valid] - med))
            ref &= ~(valid & (amp > max(0.16, med + 3 * max(0.02, 1.4826 * mad))))
    else:
        u = members(train & (n >= 2) & (amp <= 0.08))
        high = members(train & (amp >= 0.14))
        if len(u) >= 8 and len(high) >= 4:
            l, m1, _ = mean_variance(moments(dw, u[::2]))
            r, m2, _ = mean_variance(moments(dw, u[1::2]))
            joint = (l >= 4) & (r >= 4)
            if joint.sum() >= 2 and np.all(np.abs(m1[joint] - m2[joint]) <= 0.10):
                nh, mh, _ = mean_variance(moments(dw, high))
                mu = (l * m1 + r * m2) / np.maximum(l + r, 1)
                if np.any((l + r >= 4) & (nh >= 4) & (np.abs(mu - mh) >= 0.22)):
                    ref[u] = True
    assay.store.release(dw)
    cohort = ref if ref.any() else positive_d if positive_d.any() else train & (assay.depth[3] > 0)
    return ref, assay.fit_rates(cohort)


def screen_features(assay, dw, ref, train):
    amp, n, largest = row_amplitude(dw)
    screen = ~ref & (assay.depth[D] > 0) & (n >= 2)
    rr = ref & (n >= 2)
    if rr.sum() >= 4:
        q = nearest_rank(amp[rr], 0.90)
        d0 = np.median(assay.depth[D, rr])
        confident = (assay.depth[D] >= d0) & (amp <= min(0.035, q + 0.01)) & (largest <= 0.12)
        screen &= ~confident
    n, _, var = mean_variance(moments(dw, members(screen & train)))
    ok = members(n >= 4)
    # Window list may gather interleaved chromosomes; tie by first host bin.
    order_key = np.asarray([w[0] for w in assay.windows], dtype=np.intp)
    order = np.lexsort((order_key[ok], -var[ok]))
    return screen, ok[order[:16]]


def patch_summary(img, x, y, radius):
    h, w = img.shape[:2]
    patch = img[max(0, y-radius):min(h, y+radius+1), max(0, x-radius):min(w, x+radius+1)]
    if 2 * patch.shape[0] * patch.shape[1] < (2 * radius + 1) ** 2:
        return None
    od = -np.log((patch.astype(np.float64) + 1.0) / 256.0)
    density = od.sum(axis=2)
    valid = density >= 0.25
    if valid.sum() < 8:
        return None
    hx = valid[:, 1:] & valid[:, :-1]
    vy = valid[1:, :] & valid[:-1, :]
    if not hx.any() or not vy.any():
        return None
    z = od[valid]
    return np.r_[z.mean(axis=0), z.std(axis=0),
                 np.abs(np.diff(density, axis=1))[hx].mean(),
                 np.abs(np.diff(density, axis=0))[vy].mean()]


def image_features(store, sections, S):
    z = np.full((S, 16), np.nan, dtype=np.float32)
    if not store.have('image_available') or not bool(store.read('image_available')):
        return z
    img = store.read('image_rgb')
    h, w = img.shape[:2]
    xy = store.read('image_coordinates')
    mask = store.read('image_mask') & np.isfinite(xy).all(axis=1)
    mask &= (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
    for i in members(mask):
        x, y = np.floor(xy[i] + 0.5).astype(np.intp)
        if not (0 <= x < w and 0 <= y < h):
            continue
        a = patch_summary(img, x, y, 4)
        if a is not None:
            b = patch_summary(img, x, y, 12)
            if b is not None:
                z[i] = np.r_[a, b]
    store.release(img)
    for section in sections:
        ok = section[np.isfinite(z[section, 0])]
        if len(ok) < 2:
            z[ok] = np.nan
        else:
            q = z[ok].astype(np.float64)
            d = q - np.median(q, axis=0)
            z[ok] = np.clip(d / np.maximum(0.05, 1.4826 * np.median(np.abs(d), axis=0)), -3, 3)
    return z


def distances(x, y):
    valid = np.isfinite(x) & np.isfinite(y)
    n = valid.sum(axis=-1)
    z = np.where(valid, np.abs(x - y), 0.0).sum(axis=-1, dtype=np.float64)
    return np.where(n >= 2, z / (4 * np.maximum(n, 1)), np.inf)


def morton(coords):
    lo = coords.min(axis=0)
    span = coords.max(axis=0) - lo
    normalized = np.divide(coords-lo, span, out=np.zeros_like(coords), where=span > 0)
    q = np.floor(np.clip(normalized, 0, 1) * 65535 + 0.5).astype(np.uint32)
    code = np.zeros(len(q), dtype=np.uint32)
    for bit in range(16):
        code |= ((q[:, 0] >> bit) & 1) << (2 * bit)
        code |= ((q[:, 1] >> bit) & 1) << (2 * bit + 1)
    return code


def shortlist_offsets(radius):
    return np.r_[np.arange(-radius, 0), np.arange(1, radius+1)]


def spatial_graph(pop, xy, located, sections, d, embed, mech):
    S, P = d.shape
    dest = np.full((S, 8), -1, dtype=np.int32)
    cost = np.ones((S, 8), dtype=np.float64)
    patch_ok = np.isfinite(embed[:, 0])
    changed = 0
    selected = 0
    if P >= 2:
        for section in sections:
            rr = section[pop[section] & located[section]]
            if len(rr) < 2:
                continue
            rr = rr[np.lexsort((rr, morton(xy[rr])))]
            nn = np.full((len(rr), 24), -1, dtype=np.int32)
            dd = np.full(nn.shape, np.inf)
            for a, b in blocks(len(rr), 128):
                base = np.arange(a, b)
                j0 = base[:, None] + shortlist_offsets(48)
                js = rr[np.clip(j0, 0, len(rr)-1)]
                ii = rr[base]
                r = distances(d[ii, None, :], d[js])
                delta = xy[ii, None, :] - xy[js]
                dist = np.hypot(delta[..., 0], delta[..., 1])
                dist[(j0 < 0) | (j0 >= len(rr)) | ~np.isfinite(r)] = np.inf
                order = np.lexsort((js, dist), axis=1)[:, :24]
                best = np.take_along_axis(dist, order, axis=1)
                nn[a:b] = np.where(np.isfinite(best), np.take_along_axis(js, order, axis=1), -1)
                dd[a:b] = best
            closest = np.full(len(rr), np.inf)
            for a, b in blocks(len(rr)):
                vals = dd[a:b]
                closest[a:b] = np.min(np.where(vals > 0, vals, np.inf), axis=1)
            positive = closest[np.isfinite(closest)]
            s0 = float(np.median(positive)) if len(positive) else 1.0
            for a, b in blocks(len(rr), 128):
                ii = rr[a:b]
                js = nn[a:b]
                safe = np.maximum(js, 0)
                valid = js >= 0
                g = -np.expm1(-dd[a:b] / s0)
                r = distances(d[ii, None, :], d[safe])
                u0 = np.where(valid, 0.5 * (g + r), 1.0)
                has_patch = valid & patch_ok[ii, None] & patch_ok[safe]
                h = np.where(has_patch, np.abs(embed[ii, None, :] - embed[safe]).mean(axis=2, dtype=np.float64) / 6, 0.0)
                u = u0 + (1-u0) * 0.45 * h
                order = np.lexsort((js, np.where(valid, u, np.inf)), axis=1)[:, :8]
                dest[ii] = np.take_along_axis(js, order, axis=1)
                cost[ii] = np.take_along_axis(u, order, axis=1)
                selected += int(has_patch.any(axis=1).sum())
                if has_patch.any():
                    baseline_order = np.lexsort((js, np.where(valid, u0, np.inf)), axis=1)[:, :8]
                    baseline_dest = np.take_along_axis(js, baseline_order, axis=1)
                    baseline_cost = np.take_along_axis(u0, baseline_order, axis=1)
                    changed += int(np.sum(np.any((dest[ii] != baseline_dest) | (cost[ii] != baseline_cost), axis=1)))
    diagnostic('intervention', mech, eligible=int((pop & located).sum()), selected=selected, changed=changed)
    return dest, cost


def spatial_average(src, graph, own, store=None, mech=2):
    S, B = src.shape
    dest, u = graph
    weights = np.where(dest >= 0, (1-u)**2, 0.0)
    if store is None:
        out = np.empty_like(src)
    else:
        out = store.array(src.shape, np.float32)
    selected = changed = eligible = 0
    absolute = 0.0
    for lo, hi in blocks(B, 128):
        for a, b in blocks(S, 128):
            x = src[a:b, lo:hi]
            valid = np.isfinite(x)
            denom = np.zeros(x.shape, dtype=np.float64)
            total = np.zeros_like(denom)
            for j in range(dest.shape[1]):
                w = weights[a:b, j, None]
                rr = np.maximum(dest[a:b, j], 0)
                vals = src[rr, lo:hi]
                seen = (w > 0) & np.isfinite(vals)
                denom += seen * w
                total += np.where(seen, vals, 0.0) * w
            support = valid & (denom > 0)
            z = np.where(support, own * x.astype(np.float64) + (1-own) * total / np.where(support, denom, 1.0), x).astype(np.float32)
            out[a:b, lo:hi] = z
            eligible += int(valid.sum())
            selected += int(support.sum())
            changed += int(np.count_nonzero(support & (z != x)))
            absolute += np.where(support, np.abs(z.astype(np.float64) - x), 0).sum()
    diagnostic('intervention', mech, eligible=eligible, selected=selected, changed=changed,
               mean_absolute_change=float(absolute / max(1, selected)))
    return out


def graph_proposals(rows, feature, graph, located):
    # Work in screened-row indices for connectivity; map memberships back afterwards.
    labels_index = np.full(len(feature), -1, dtype=np.int32)
    labels_index[rows] = np.arange(len(rows), dtype=np.int32)
    dest, u = graph
    e_i, e_j, e_c = [], [], []
    for a, b in blocks(len(rows), 128):
        i = rows[a:b]
        j = dest[i]
        r = distances(feature[i, None, :], feature[np.maximum(j, 0)])
        ok = (j >= 0) & np.isfinite(r)
        e_i.append(np.broadcast_to(i[:, None], j.shape)[ok])
        e_j.append(j[ok])
        e_c.append(((u[i] + r) / 2)[ok])
    order_value = np.where(np.isfinite(feature[rows]), feature[rows], 0.0).mean(axis=1, dtype=np.float64)
    order = rows[np.lexsort((rows, order_value))]
    for a, b in blocks(len(order), 128):
        i = order[a:b]
        j0 = np.arange(a, b)[:, None] + shortlist_offsets(16)
        j = order[np.clip(j0, 0, len(order)-1)]
        r = distances(feature[i, None, :], feature[j])
        r[(j0 < 0) | (j0 >= len(order))] = np.inf
        top = np.lexsort((j, r), axis=1)[:, :4]
        r = np.take_along_axis(r, top, axis=1)
        j = np.take_along_axis(j, top, axis=1)
        geometry = located[i, None] & located[j]
        ok = np.isfinite(r) & (~geometry | (r <= 0.12))
        e_i.append(np.broadcast_to(i[:, None], j.shape)[ok])
        e_j.append(j[ok])
        e_c.append(np.where(geometry, 0.35 + 0.65*r, r)[ok])
    proposals = []
    if e_i:
        ii = labels_index[np.concatenate(e_i)]
        jj = labels_index[np.concatenate(e_j)]
        cc = np.concatenate(e_c)
        if len(cc):
            l, h = np.minimum(ii, jj), np.maximum(ii, jj)
            order = np.lexsort((cc, h, l))
            l, h, cc = l[order], h[order], cc[order]
            take = np.r_[True, (l[1:] != l[:-1]) | (h[1:] != h[:-1])]
            l, h, cc = l[take], h[take], cc[take]
            for q in (0.20, 0.35, 0.50, 0.65, 0.80, 0.90, 1.0):
                use = cc <= nearest_rank(cc, q)
                adjacency = coo_matrix((np.ones(int(use.sum()), dtype=np.uint8), (l[use], h[use])), shape=(len(rows), len(rows))).tocsr()
                _, ids = connected_components(adjacency, directed=False)
                groups = [rows[g] for g in strata(ids) if len(g) >= 4]
                groups.sort(key=lambda g: (-len(g), g[0]))
                if groups:
                    proposals.append(sorted(groups[:8], key=lambda g: g[0]))
    if len(rows) >= 4:
        proposals.append([rows])
    return proposals


def median_prototype(x):
    med = np.full(x.shape[1], np.nan, dtype=np.float64)
    for j in range(len(med)):
        z = x[np.isfinite(x[:, j]), j]
        if len(z):
            med[j] = np.median(z)
    return med


def closest(x, prototypes):
    cost = np.column_stack([distances(x, p) for p in prototypes])
    j = cost.argmin(axis=1)
    return np.where(np.isfinite(cost[np.arange(len(x)), j]), j, -1)


def global_proposals(rows, d):
    x = d[rows]
    proposals = []
    limit = min(8, len(rows) // 4)
    if limit == 0:
        return proposals
    seeds = [int(np.argmax(np.isfinite(x).sum(axis=1)))]
    near = np.ones(len(x))
    for _ in range(1, limit):
        r = distances(x, x[seeds[-1]])
        near = np.minimum(near, np.where(np.isfinite(r), r, 1.0))
        near[seeds] = -1
        seeds.append(int(near.argmax()))
    for k in range(1, limit + 1):
        prototypes = x[seeds[:k]]
        previous = None
        for _ in range(6):
            j = closest(x, prototypes)
            if previous is not None and np.array_equal(j, previous):
                break
            use = [i for i in range(len(prototypes)) if np.any(j == i)]
            if not use:
                prototypes = prototypes[:0]
                break
            # Express the previous assignments in the surviving prototype IDs.
            # Removed prototypes have no assignments; the final lookup is still
            # performed below even if the bounded loop stops on convergence.
            remap = np.full(len(prototypes), -1, dtype=np.intp)
            remap[use] = np.arange(len(use), dtype=np.intp)
            previous = np.where(j >= 0, remap[np.maximum(j, 0)], -1)
            prototypes = np.stack([median_prototype(x[j == i]) for i in use])
        if len(prototypes):
            j = closest(x, prototypes)
            groups = [rows[j == i] for i in range(len(prototypes)) if np.sum(j == i) >= 4]
            if groups:
                proposals.append(sorted(groups, key=lambda g: g[0]))
    return proposals


def discovery_score(groups, feature, size):
    cost = float(size - sum(map(len, groups)))
    for g in groups:
        x = feature[g]
        r = distances(x, median_prototype(x))
        cost += np.where(np.isfinite(r), r, 1.0).sum()
    return cost / size + 0.02 * (len(groups) - 1)


def label_groups(groups, S):
    labels = np.full(S, -1, dtype=np.int32)
    for i, rr in enumerate(groups):
        labels[rr] = i
    return labels


class Referee:
    def __init__(self, d, v, vb, windows, train, ref):
        self.arrays = (d, v, vb)
        self.train = train
        self.windows = windows
        self.slices = []
        offset = 0
        for w in windows:
            self.slices.append(slice(offset, offset + len(w)))
            offset += len(w)
        self.reference = self.profile(members(ref)) if ref.any() else None
        placebo = []
        rr = members(ref)
        if len(rr) >= 8:
            for k in range(16):
                bit = np.array([hash_number(f'{k}:{i}') % 2 == 0 for i in rr], dtype=bool)
                if bit.sum() >= 4 and (~bit).sum() >= 4:
                    score, supported, _ = self.pair(self.profile(rr[bit]), self.profile(rr[~bit]))
                    if supported:
                        placebo.append(score)
        self.tau = max(0.05, min(1.0, nearest_rank(np.asarray(placebo), 0.95) + 0.01)) if placebo else 0.05

    def profile(self, rr):
        rr = rr[self.train[rr]]
        return tuple(moments(x, rr) for x in self.arrays)

    def pair(self, g, h):
        (ndg, dg, _), (nvg, vg, svg), (nbg, bg, _) = map(mean_variance, g)
        (ndh, dh, _), (nvh, vh, svh), (nbh, bh, _) = map(mean_variance, h)
        eligible = (ndg >= 4) & (ndh >= 4) & (nvg >= 4) & (nvh >= 4)
        if not eligible.any():
            return 0.0, 0, 0.0
        d, v, b = dg-dh, vg-vh, bg-bh
        se = np.sqrt(svg / np.maximum(nvg, 1) + svh / np.maximum(nvh, 1) + 0.05**2)
        supported = np.flatnonzero(eligible)
        coherent = (nbg >= 4) & (nbh >= 4)
        score = 0.0
        for i in supported:
            if not ((d[i] > 0 and v[i] > 0) or (d[i] < 0 and v[i] < 0)):
                continue
            sl = self.slices[i]
            hit = coherent[sl] & (b[sl] * np.sign(v[i]) >= 0.10)
            if np.any(hit[1:] & hit[:-1]):
                score = max(score, min(abs(d[i]), abs(v[i]) - 2 * se[i]) / 4)
        maxdiff = max(np.abs(d[eligible]).max(), np.abs(v[eligible]).max())
        return score, len(supported), maxdiff

    def confirm(self, groups):
        kept = [(g, self.profile(g)) for g in groups]
        if self.reference is not None:
            kept = [(g, p) for g, p in kept if self.pair(p, self.reference)[0] >= self.tau]
        # Each restart reduces the group count by one or more; at most seven operations.
        for _ in range(7):
            kept.sort(key=lambda gp: gp[0][0])
            failed = None
            for i, (_, p) in enumerate(kept):
                for j in range(i+1, len(kept)):
                    score, support, delta = self.pair(p, kept[j][1])
                    if score < self.tau:
                        failed = i, j, support, delta
                        break
                if failed is not None:
                    break
            if failed is None:
                break
            i, j, support, delta = failed
            if support >= 2 and delta <= 0.15:
                h, ph = kept.pop(j)
                g, pg = kept.pop(i)
                pooled = tuple(x+y for x, y in zip(pg, ph))
                if self.reference is None or self.pair(pooled, self.reference)[0] >= self.tau:
                    kept.append((np.sort(np.r_[g, h]), pooled))
            else:
                kept.pop(i if len(kept[i][0]) < len(kept[j][0]) else j)
        if self.reference is None and len(kept) < 2:
            return []
        return [g for g, _ in sorted(kept, key=lambda gp: gp[0][0])]


def choose_partition(proposals, feature, screen, train, referee):
    S = len(screen)
    null = np.full(S, -1, dtype=np.int32)
    if not proposals:
        return null, null.copy()
    nscreen = int(screen.sum())
    ranked = sorted(proposals, key=lambda gs: discovery_score(gs, feature, nscreen))
    proposed = label_groups(ranked[0], S)
    denominator = int((screen & train).sum())
    best = 0.0
    winner = []
    if denominator:
        for groups in ranked:
            result = referee.confirm(groups)
            if result:
                score = sum(int(train[g].sum()) for g in result) / denominator - 0.03 * (len(result) - 1)
                if score > best:
                    best = score
                    winner = result
    return proposed, label_groups(winner, S)


def template_distance(x, rr, stats, subtract, minimum):
    v = x[rr]
    finite = np.isfinite(v)
    subtract = subtract[:, None] & finite
    n = stats[0] - subtract
    z = stats[1] - np.where(subtract, v, 0.0)
    template = np.where(n >= minimum, z / np.maximum(n, 1), np.nan)
    return distances(v, template)


def assign_from_cost(cost, bg):
    i = np.arange(len(cost))
    best = cost.argmin(axis=1)
    val = cost[i, best]
    next_tumor = np.partition(cost, 1, axis=1)[:, 1] if cost.shape[1] > 1 else np.full(len(cost), np.inf)
    runner = np.minimum(next_tumor, bg)
    gap = runner - np.where(np.isfinite(val), val, 0.0)
    return np.where((val <= 0.22) & (gap >= 0.0125), best, -1)


def assign(screen, confirmed, train, ref, d, f, graph, alternative):
    K = int(confirmed.max(initial=-1)) + 1
    out = np.full(len(screen), -1, dtype=np.int32)
    rr = members(screen)
    selected = changed = 0
    if K:
        raw_cost = np.full((len(rr), K), np.inf)
        tumor_cost = np.full_like(raw_cost, np.inf)
        origins = confirmed[rr]
        t = train[rr]
        if ref.any():
            rd = template_distance(d, rr, moments(d, members(ref)), np.zeros(len(rr), bool), 1)
            rf = template_distance(f, rr, moments(f, members(ref)), np.zeros(len(rr), bool), 1)
            bg = np.where(np.isfinite(rf), 0.30 * rd + 0.70 * rf, rd)
            missing_bg = ~np.isfinite(bg)
            bg[missing_bg] = 0.25
        else:
            bg = np.full(len(rr), np.inf)
            missing_bg = np.zeros(len(rr), bool)
        if not alternative:
            dest, u = graph
            js = dest[rr]
            lab = confirmed[np.maximum(js, 0)]
            weights = np.where((js >= 0) & (lab >= 0), (1-u[rr])**2, 0.0)
            denom = weights.sum(axis=1)
        bonus_live = np.zeros(len(rr), dtype=bool)
        for k in range(K):
            own = origins == k
            g = members(train & (confirmed == k))
            rd = template_distance(d, rr, moments(d, g), t & own, 3)
            rf = template_distance(f, rr, moments(f, g), t & own, 3)
            has_f = np.isfinite(rf)
            raw_cost[:, k] = np.where(has_f, 0.30*rd + 0.70*rf, np.where(own & ~missing_bg, rd, np.inf))
            if not alternative:
                vote = (weights * (lab == k)).sum(axis=1) / np.where(denom > 0, denom, 1.0)
                bonus = 0.04 * (own + vote) / 2
                bonus_live |= np.isfinite(raw_cost[:, k]) & (bonus > 0)
                tumor_cost[:, k] = raw_cost[:, k] - bonus
        chosen = assign_from_cost(raw_cost if alternative else tumor_cost, bg)
        if not alternative:
            selected = int(bonus_live.sum())
            changed = int(np.count_nonzero(chosen != assign_from_cost(raw_cost, bg)))
        # Split membership never changes after this assignment, except for compact ID remapping.
        groups = [rr[chosen == k] for k in range(K) if np.any(chosen == k)]
        out = label_groups(sorted(groups, key=lambda g: g[0]), len(screen))
    if not alternative:
        diagnostic('intervention', 3, eligible=len(rr), selected=selected, changed=changed, threshold=0.0125)
    return out


def local_cna(X, assay):
    out = assay.store.array(X.shape, np.float32)
    for ix in assay.chroms:
        for lo, hi in blocks(len(ix), 128):
            index = np.arange(lo, hi)
            target = ix[index]
            for a, b in blocks(assay.S):
                x = X[a:b, target]
                valid = np.isfinite(x)
                total = np.where(valid, x, 0.0).astype(np.float64)
                n = valid.astype(np.int8)
                for direction in (-1, 1):
                    j = index + direction
                    q = X[a:b, ix[np.clip(j, 0, len(ix)-1)]]
                    ok = np.isfinite(q) & (j >= 0) & (j < len(ix))
                    total += np.where(ok, q, 0.0)
                    n += ok
                out[a:b, target] = np.where(valid, total / np.maximum(n, 1), np.nan)
    return out


def window_stats(X, rr, group, min_bins):
    stats = np.zeros((3, len(group)), dtype=np.float64)
    for lo, hi in blocks(len(group), 32):
        ws = group[lo:hi]
        lens = np.array(list(map(len, ws)))
        bins = np.concatenate(ws)
        offsets = np.r_[0, np.cumsum(lens)[:-1]]
        required = np.full(len(ws), 2) if min_bins else np.minimum(lens, 2)
        for a, b in blocks(len(rr)):
            x = X[np.ix_(rr[a:b], bins)]
            valid = np.isfinite(x)
            n = np.add.reduceat(valid, offsets, axis=1, dtype=np.int32)
            z = np.add.reduceat(np.where(valid, x, 0.0), offsets, axis=1, dtype=np.float64)
            stats[:, lo:hi] += masked_sums(np.where(n >= required, z / np.maximum(n, 1), np.nan))
    return stats


def finish_cna(gamma, raw, groups, assay):
    # Modify the spatial estimate in place, preserving its callability until zeros are written.
    eligible = selected = changed = 0
    absolute = 0.0
    binwin = np.empty(assay.B, dtype=np.intp)
    for w, ix in enumerate(assay.windows):
        binwin[ix] = w
    for g in groups:
        stats = window_stats(raw, g, assay.windows, False)
        mean = np.where(stats[0] >= 4, stats[1] / np.maximum(stats[0], 1), np.nan)
        for lo, hi in blocks(assay.B, 128):
            mu = mean[binwin[lo:hi]]
            for a, b in blocks(len(g)):
                rr = g[a:b]
                x = gamma[rr, lo:hi]
                valid = np.isfinite(x)
                use = valid & np.isfinite(mu)
                y = np.where(use, 0.8 * x.astype(np.float64) + 0.2 * mu, x).astype(np.float32)
                eligible += int(valid.sum())
                selected += int(use.sum())
                changed += int(np.count_nonzero(use & (y != x)))
                absolute += np.where(use, np.abs(y.astype(np.float64)-x), 0.0).sum()
                gamma[rr, lo:hi] = y
    diagnostic('intervention', 5, eligible=eligible, selected=selected, changed=changed,
               mean_absolute_change=float(absolute / max(1, selected)))
    callable_mask = assay.store.array(gamma.shape, np.bool_)
    for lo, hi in blocks(assay.B, 128):
        for a, b in blocks(assay.S):
            x = gamma[a:b, lo:hi]
            call = np.isfinite(x)
            callable_mask[a:b, lo:hi] = call
            x[~call] = 0.0
    return gamma, callable_mask


def copy_log_masses(lam):
    c = np.arange(1, 9)
    t = np.arange(1, 5)
    log0 = -lam * np.abs(c - 2)
    log0 -= logsumexp(log0)
    logt = -lam * np.abs(t - 2)
    logt -= logsumexp(logt)
    logct = -lam * np.abs(c[None, :] - 2*t[:, None])
    logct -= logsumexp(logct, axis=1, keepdims=True)
    log1 = logsumexp(logt[:, None] + logct, axis=0)
    return np.stack((log0, log1))


def log_history(y, s, weight, means, logmass):
    grid = np.zeros((2, len(means)))
    for a, b in blocks(len(y), 128):
        z = (y[a:b, None, None] - means[None, :, :]) / s[a:b, None, None]
        ll = -0.5 * z**2
        for h in range(2):
            grid[h] += (logsumexp(ll + logmass[h], axis=2) * weight[a:b, None]).sum(axis=0)
    return logsumexp(grid, axis=1) - math.log(len(means))


def histories(raw, groups, ref, assay):
    score = np.full(len(groups), np.nan, dtype=np.float32)
    if not ref.any() or not len(groups):
        return score
    observations = []
    for width in (4, 8):
        ws = genome_windows(assay.chroms, width)
        chr_id = np.repeat(np.arange(len(assay.chroms), dtype=np.intp), [(len(c) + width - 1) // width for c in assay.chroms])
        by_width = []
        for g in groups:
            point = None
            if len(g) >= 4:
                n, mean, var = mean_variance(window_stats(raw, g, ws, True))
                use = n >= 4
                cid = chr_id[use]
                if len(cid) >= 6 and len(np.unique(cid)) >= 2:
                    weights = np.minimum(1.0, 8 / np.bincount(cid)[cid])
                    s = np.maximum(0.15, np.sqrt(var[use] / np.minimum(n[use], 20)))
                    point = mean[use], s, weights
            by_width.append(point)
        observations.append(by_width)
    supported = [i for i in range(len(groups)) if observations[0][i] is not None and observations[1][i] is not None]
    K = len(supported)
    if not K:
        return score
    p = np.array([0.65, 0.8, 1.0])[:, None, None]
    a = np.arange(-2, 2.0001, 0.125)[None, :, None]
    c = np.arange(1, 9)[None, None, :]
    grid = (np.log2((2*(1-p) + p*c)/2) - a).reshape(-1, 8)
    bits = (np.arange(2**K)[:, None] >> np.arange(K)) & 1
    prior = np.full(2**K, 0.5 / 2**K)
    prior[0] += 0.25
    prior[-1] += 0.25
    marginals, bfs = [], []
    for table in observations:
        for lam in (0.8, 1.4):
            mass = copy_log_masses(lam)
            ev = np.stack([log_history(*table[k], grid, mass) for k in supported])
            bfs.append(ev[:, 1] - ev[:, 0])
            joint = np.log(prior) + ev[np.arange(K)[None, :], bits].sum(axis=1)
            prob = np.exp(joint - logsumexp(joint))
            marginals.append((bits * prob[:, None]).sum(axis=0))
    M, BF = np.stack(marginals), np.stack(bfs)
    for j, k in enumerate(supported):
        span_ok = all(np.ptp(o[k][0]) >= 0.25 for o in observations)
        plus = np.all(BF[:, j] > math.log(2)) and np.all(M[:, j] > 0.65)
        minus = np.all(BF[:, j] < -math.log(2)) and np.all(M[:, j] < 0.35)
        score[k] = np.clip(0.5 + 0.85*(M[:, j].mean()-0.5), 0, 1) if span_ok and (plus or minus) else 0.5
    return score


def run(store, output, alternative):
    assay = Assay(store)
    S = assay.S
    train = np.fromiter((bool(assay.supplied[i]) or hash_number(str(i)) % 5 != 0 for i in range(S)), dtype=bool, count=S)
    rows = np.arange(S, dtype=np.intp)
    ref, mu = choose_reference(assay, train)
    med = float(np.median(mu)) if len(mu) else 0.0
    diagnostic('baseline', 0, reference_count=int(ref.sum()), genes=len(mu), median=med,
               mad=float(np.median(np.abs(mu-med))) if len(mu) else 0.0, zero_genes=int(np.sum(mu == 0)))
    dw, _ = assay.project(D, mu, rows, assay.windows)
    screen, selected = screen_features(assay, dw, ref, train)
    d = dw[:, selected]
    store.release(dw)
    del dw
    xy = store.read('coordinates').astype(np.float64, copy=False)
    located = np.isfinite(xy).all(axis=1)
    if store.have('spatial_valid_mask'):
        located &= store.read('spatial_valid_mask')
    embed = image_features(store, assay.sections, S)
    win = [assay.windows[w] for w in selected]
    graph = None
    proposals = []
    if not alternative:
        graph = spatial_graph(screen, xy, located, assay.sections, d, embed, 0)
        feature = spatial_average(d, graph, 0.55, mech=2)
    else:
        feature = d
    if len(selected) >= 2 and screen.sum() >= 4:
        rr = members(screen)
        proposals = global_proposals(rr, feature) if alternative else graph_proposals(rr, feature, graph, located)
    proposed = np.full(S, -1, dtype=np.int32)
    confirmed = proposed.copy()
    if proposals:
        v, vb = assay.project(V, mu, members(train), win, raw_mode='compact')
        referee = Referee(d, v, vb, win, train, ref)
        proposed, confirmed = choose_partition(proposals, feature, screen, train, referee)
        del referee
        store.release(v)
        store.release(vb)
        del v, vb
    if assay.supplied.any() and S <= 1024:
        partition_trace('screen', screen.astype(np.int32))
        partition_trace('proposed', proposed)
        partition_trace('confirmed', confirmed)
    if np.any(confirmed >= 0):
        f, _ = assay.project(F, mu, rows, win)
    else:
        f = np.empty((S, 0), dtype=np.float32)
    labels = assign(screen, confirmed, train, ref, d, f, graph, alternative)
    store.release(f)
    del f, graph, feature, proposals, proposed, confirmed
    K = int(labels.max(initial=-1)) + 1
    groups = [members(labels == k) for k in range(K)]
    cna_graph = spatial_graph(assay.depth[D] > 0, xy, located, assay.sections, d, embed, 1)
    del d, xy, embed
    _, raw = assay.project(3, mu, rows, assay.windows, write_windows=False, raw_mode='host')
    store.release(assay.counts)
    store.release(assay.mask)
    del assay.counts, assay.mask
    history = histories(raw, groups, ref, assay)
    j = local_cna(raw, assay)
    gamma = spatial_average(j, cna_graph, 0.65, store=store, mech=4)
    store.release(j)
    del j, cna_graph
    relative, callable_mask = finish_cna(gamma, raw, groups, assay)
    store.release(raw)
    del raw
    np.savez_compressed(output, relative_cna=relative, callable_mask=callable_mask,
                        clone_labels=labels, wgd_clone_ids=np.arange(K, dtype=np.int32),
                        wgd_score=history, normal_reference_mask=ref)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--partition-alternative', action='store_true')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix='cna-buffers-') as tmp:
        with Storage(args.input, tmp) as store:
            run(store, args.output, args.partition_alternative)


if __name__ == '__main__':
    main()
