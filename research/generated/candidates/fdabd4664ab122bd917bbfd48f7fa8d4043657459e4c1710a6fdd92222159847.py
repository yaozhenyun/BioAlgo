"""Observation-only relative RNA CNA and conditional clone-ancestry inference."""
import argparse
import errno
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
from dataclasses import dataclass

for _env in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[_env] = '2'

import numpy as np
from scipy.special import logsumexp, xlogy
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix

U64 = (1 << 64) - 1
F = np.array([.25, .5, .75, 1.])
# DP indices are already in the stipulated preference order.
J = np.array(sorted(range(-8, 9), key=lambda j: (abs(j), j)), dtype=np.int8)
RATIO = np.exp2(J / 4.)
DELTA = (RATIO[:, None] - 1) * F
LOGM = np.log1p(DELTA)
PEN = .15 * abs(J / 4.)
ROWS, BINS = 32, 1024


def diagnostic(stage, mid, **values):
    print('[bioalgo-diagnostic] ' + json.dumps(dict(stage=stage, mechanism_id=mid, **values), allow_nan=False))


def blocks(n, width):
    for a in range(0, n, width):
        yield a, min(a + width, n)


class Storage:
    def __init__(self, root):
        self.root = root
        self.serial = 0
        self.files = {}
        self.save_reserve = 0

    def make(self, shape, dtype):
        n = math.prod(shape) * np.dtype(dtype).itemsize
        if n < 64 * 1024**2:
            return np.empty(shape, dtype=dtype)
        if shutil.disk_usage(self.root).free < n + self.save_reserve:
            raise OSError(errno.ENOSPC, 'insufficient output-mount space for scratch and predictions')
        self.serial += 1
        path = self.root / str(self.serial)
        with path.open('wb') as handle:
            try:
                os.posix_fallocate(handle.fileno(), 0, n)
            except AttributeError:
                self._allocate_writes(handle, n)
            except OSError as exc:
                if exc.errno not in (errno.EINVAL, errno.ENOSYS, errno.EOPNOTSUPP):
                    raise
                self._allocate_writes(handle, n)
        array = np.memmap(path, dtype=dtype, mode='r+', shape=shape)
        self.files[id(array)] = (array, path)
        return array

    @staticmethod
    def _allocate_writes(handle, n):
        chunk = bytes(min(n, 1024**2))
        for a, b in blocks(n, len(chunk)):
            handle.write(chunk[:b-a])

    def release(self, x):
        record = self.files.pop(id(x), None)
        if record is not None:
            array, path = record
            array._mmap.close()
            path.unlink()

    def close(self):
        while self.files:
            self.release(next(iter(self.files.values()))[0])


def numeric(lo, hi):
    out = lo.astype(np.float64)
    if hi is not None:
        flat_lo, flat_hi = lo.ravel(), hi.ravel()
        for j in np.flatnonzero(flat_hi):
            out.flat[j] = float((int(flat_hi[j]) << 64) | int(flat_lo[j]))
    return out


def order_sections(section):
    if section.size == 0:
        return []
    idx = np.argsort(section, kind='stable')
    split = np.flatnonzero(section[idx[1:]] != section[idx[:-1]]) + 1
    return np.split(idx, split)


class Binned:
    def __init__(self, archive, counts, mask, store):
        self.store = store
        self.S, self.G = counts.shape
        self.B = len(archive['bin_ids'])
        chrom = archive['bin_chromosomes']
        self.boundary = np.ones(self.B, dtype=bool)
        self.boundary[1:] = chrom[1:] != chrom[:-1]
        self.chrom = np.cumsum(self.boundary) - 1
        self.windows = []
        self.even = np.zeros(self.B, dtype=bool)
        bounds = np.r_[np.flatnonzero(self.boundary), self.B]
        for a, b in zip(bounds[:-1], bounds[1:]):
            self.even[a:b:2] = True
            self.windows.extend((i, min(i+8, b)-i) for i in range(a, b, 8))
        self.width_groups = []
        if self.windows:
            starts, widths = np.asarray(self.windows, dtype=np.intp).T
            self.width_groups = [(w, np.flatnonzero(widths == w), starts[widths == w]) for w in range(1, 9) if np.any(widths == w)]
        self.sections = order_sections(archive['section_ids'])
        self.supplied = np.asarray(archive.get('reference_mask', np.zeros(self.S, bool)), dtype=bool)
        self.supplied_mode = bool(self.supplied.any())
        mapping = archive['gene_to_bin'].astype(np.intp, copy=False)
        self.canonical = np.lexsort((archive['gene_ids'], archive['ends'], archive['starts'], archive['chromosomes']))
        self.bybin = self.canonical[np.argsort(mapping[self.canonical], kind='stable')]
        self.cuts = np.r_[0, np.cumsum(np.bincount(mapping, minlength=self.B), dtype=np.intp)]
        if self.cuts.size != self.B + 1 or np.any(np.diff(self.cuts) == 0):
            raise ValueError('invalid host gene_to_bin axis')
        self.gtiles = [(a, b, self.bybin[self.cuts[a]:self.cuts[b]], self.cuts[a:b]-self.cuts[a]) for a, b in blocks(self.B, 32)]
        largest = np.zeros(self.S, dtype=np.uint64)
        for i, j in blocks(self.S, ROWS):
            for a, b in blocks(self.G, 1024):
                values = np.where(mask[i:j, a:b], counts[i:j, a:b], 0)
                largest[i:j] = np.maximum(largest[i:j], values.max(axis=1).astype(np.uint64))
        self.wide = np.fromiter((int(v)*self.G > U64 for v in largest), dtype=bool, count=self.S)
        shape = (self.S, self.B)
        self.y = store.make(shape, np.uint64)
        self.hi = store.make(shape, np.uint64) if self.wide.any() else None
        self.call = store.make(shape, bool)
        self.dlo = np.zeros(self.S, dtype=np.uint64)
        self.dhi = np.zeros(self.S, dtype=np.uint64) if self.hi is not None else None
        for i, j in blocks(self.S, ROWS):
            narrow = ~self.wide[i:j]
            big = np.flatnonzero(~narrow)
            for a, b, cols, cuts in self.gtiles:
                observed = mask[i:j, cols]
                values = np.where(observed, counts[i:j, cols], 0)
                self.call[i:j, a:b] = np.logical_or.reduceat(observed, cuts, axis=1)
                if self.hi is not None:
                    self.hi[i:j, a:b] = 0
                yy = self.y[i:j, a:b]
                yy[narrow] = np.add.reduceat(values[narrow], cuts, axis=1, dtype=np.uint64)
                if big.size:
                    last = np.r_[cuts[1:], len(cols)]
                    for s in big:
                        for t, (left, right) in enumerate(zip(cuts, last)):
                            exact = sum(map(int, values[s, left:right]))
                            yy[s, t] = exact & U64
                            self.hi[i+s, a+t] = exact >> 64
            short_rows = np.flatnonzero(narrow) + i
            # Sum bounded column tiles without gathering an unbounded row slab.
            for a, b in blocks(self.B, BINS):
                self.dlo[short_rows] += self.y[short_rows, a:b].sum(axis=1, dtype=np.uint64)
            for s in big + i:
                dep = self.exact_sum(s)
                self.dlo[s], self.dhi[s] = dep & U64, dep >> 64
        self.positive = self.dlo != 0
        if self.dhi is not None:
            self.positive |= self.dhi != 0
        self.depth = numeric(self.dlo, self.dhi)
        for i, j in blocks(self.S, ROWS):
            self.call[i:j] &= self.positive[i:j, None]
        self.t = store.make(shape, np.float64)
        self.mass = np.zeros(self.S)

    def exact_sum(self, row, side=None):
        total = 0
        for a, b in blocks(self.B, BINS):
            sel = slice(None) if side is None else (self.even[a:b] == side)
            lo = self.y[row, a:b][sel]
            if self.wide[row]:
                hi = self.hi[row, a:b][sel]
                total += sum(map(int, lo)) + (sum(map(int, hi)) << 64)
            else:
                total += int(lo.sum(dtype=np.uint64))
        return total

    def get_y(self, rows, a, b):
        return numeric(self.y[rows, a:b], None if self.hi is None else self.hi[rows, a:b])

    def get_e(self, rows, a, b):
        m = self.mass[rows, None]
        t = self.t[rows, a:b]
        return self.depth[rows, None] * np.divide(t, m, out=np.zeros_like(t), where=m > 0)

    def exposures(self, mask, profile):
        self.mass.fill(0.)
        for i, j in blocks(self.S, ROWS):
            for a, b, cols, cuts in self.gtiles:
                x = np.where(mask[i:j, cols], profile[cols], 0.)
                v = np.add.reduceat(x, cuts, axis=1)
                self.t[i:j, a:b] = v
                self.mass[i:j] += v.sum(axis=1)


def gene_profile(d, counts, mask, rows, p):
    if not rows.size:
        return p.copy()
    q = p.copy()
    depth = d.depth[rows]
    omega = np.minimum(1., 1000./depth)
    for _ in range(3):
        t = np.zeros(rows.size)
        num, den = 20*p, np.full(d.G, 20.)
        for i, j in blocks(rows.size, ROWS):
            rr = rows[i:j, None]
            for a, b in blocks(d.G, 1024):
                gg = d.canonical[a:b]
                t[i:j] += np.sum(np.where(mask[rr, gg], q[gg], 0.), axis=1)
        effective = np.minimum(depth, 1000.)/t
        for i, j in blocks(rows.size, ROWS):
            rr = rows[i:j, None]
            for a, b in blocks(d.G, 1024):
                gg = d.canonical[a:b]
                assayed = mask[rr, gg]
                val = np.where(assayed, counts[rr, gg], 0)
                num[gg] += np.sum(val * omega[i:j, None], axis=0)
                den[gg] += np.sum(assayed * effective[i:j, None], axis=0)
        q = num / den
        q /= q[d.canonical].sum()
    return q


def residual(y, e):
    return (y-e)/np.sqrt(1. + 4.*e + .04*e*e)


def add_limbs(lo, hi, lo2, hi2):
    new = lo + lo2
    if hi is not None:
        hi += hi2 + (new < lo)
    lo[...] = new


def features(d, rows, keep_windows=False):
    n = rows.size
    feat = d.store.make((n, len(d.windows)), np.float64) if keep_windows else None
    nr = np.zeros(n, dtype=np.int64)
    nbig = np.zeros(n, dtype=np.int64)
    loss = np.zeros(n)
    highest = np.full(n, -np.inf)
    for i, j in blocks(n, ROWS):
        r = rows[i:j]
        for width, ids, starts in d.width_groups:
            for a, b in blocks(ids.size, 128):
                col = starts[a:b, None] + np.arange(width)
                rr = r[:, None, None]
                mrow = d.mass[r, None, None]
                t = d.t[rr, col]
                e = d.depth[r, None, None]*np.divide(t, mrow, out=np.zeros_like(t), where=mrow > 0)
                assay = d.call[rr, col]
                y = d.y[rr, col]
                highs = d.hi[rr, col] if np.any(d.wide[r]) else None
                dims = y.shape[:2]
                if assay.all() and highs is None:
                    ee = e.sum(axis=2)
                    ok = ee >= 20.
                    z = residual(y.sum(axis=2, dtype=np.uint64).astype(float), ee)
                    nr[i:j] += ok.sum(axis=1)
                    nbig[i:j] += (ok & (abs(z) > 2)).sum(axis=1)
                    loss[i:j] += np.where(ok, np.minimum(z*z, 9.), 0.).sum(axis=1)
                else:
                    lo = np.zeros(dims, dtype=np.uint64)
                    hi = None if highs is None else np.zeros_like(lo)
                    all_lo = np.zeros_like(lo)
                    all_hi = None if hi is None else np.zeros_like(lo)
                    re = np.zeros(dims)
                    ee = np.zeros(dims)
                    for k in range(width):
                        add_limbs(lo, hi, y[:, :, k], None if hi is None else highs[:, :, k])
                        re += e[:, :, k]
                        end = assay[:, :, k] if k+1 == width else (assay[:, :, k] & ~assay[:, :, k+1])
                        good = end & (re >= 20.)
                        z0 = residual(numeric(lo, hi), re)
                        nr[i:j] += good.sum(axis=1)
                        nbig[i:j] += (good & (abs(z0) > 2.)).sum(axis=1)
                        loss[i:j] += np.where(good, np.minimum(z0*z0, 9.), 0.).sum(axis=1)
                        add_limbs(all_lo, all_hi, np.where(good, lo, 0), None if hi is None else np.where(good, hi, 0))
                        ee += np.where(good, re, 0.)
                        lo[end] = 0
                        if hi is not None:
                            hi[end] = 0
                        re[end] = 0
                    ok = ee > 0
                    z = residual(numeric(all_lo, all_hi), ee)
                highest[i:j] = np.maximum(highest[i:j], np.max(np.where(ok, abs(z), -np.inf), axis=1))
                if feat is not None:
                    feat[i:j, ids[a:b]] = np.where(ok, z, np.nan)
    l = np.divide(loss, nr, out=np.full(n, np.nan), where=nr > 0)
    h = np.divide(nbig, nr, out=np.full(n, np.nan), where=nr > 0)
    return nr, l, h, highest, feat


@dataclass
class Calibration:
    references: np.ndarray
    profile: np.ndarray
    nref: int
    rows: np.ndarray
    high: np.ndarray
    peak: np.ndarray
    windows: np.ndarray


def calibrate(d, counts, mask, included):
    rows = np.flatnonzero(included & d.positive)
    p = np.full(d.G, 1./max(d.G, 1))
    refs = np.zeros(d.S, bool)
    virtual = None
    if d.supplied_mode:
        given = rows[d.supplied[rows]]
        refs[given] = True
        if given.size >= 4:
            provisional = gene_profile(d, counts, mask, given, p)
            d.exposures(mask, provisional)
            nr, loss, _, _, _ = features(d, given)
            good = nr >= 2
            if np.count_nonzero(good) >= 4:
                ml = np.median(loss[good])
                mad = np.median(abs(loss[good]-ml))
                refs[given[good & (loss > ml + 3*max(mad, .05))]] = False
    else:
        virtual = gene_profile(d, counts, mask, rows, p)
        d.exposures(mask, virtual)
        nr, loss, high, _, _ = features(d, rows)
        quiet = (nr >= 2) & (loss <= 1.25) & (high <= .25)
        if np.count_nonzero(quiet) >= 3 and np.count_nonzero((nr >= 2) & (loss > 1.25)) >= 3:
            refs[rows[quiet]] = True
    used = np.flatnonzero(refs)
    if used.size:
        profile = gene_profile(d, counts, mask, used, p)
        d.exposures(mask, profile)
    elif virtual is None:
        profile = gene_profile(d, counts, mask, rows, p)
        d.exposures(mask, profile)
    else:
        profile = virtual  # the pilot exposures already occupy T
    nr, _, h, peak, win = features(d, rows, keep_windows=True)
    frozen = refs[rows]
    h[frozen], peak[frozen] = np.nan, -np.inf
    return Calibration(refs, profile, int(np.count_nonzero(frozen & (nr >= 2))), rows, h, peak, win)


def patches(archive, rows):
    image = archive['image_rgb']
    coords, mask = archive['image_coordinates'], archive['image_mask']
    height, width = image.shape[:2]
    desc = np.full((rows.size, 10), np.nan, dtype=np.float32)
    centers = np.full((rows.size, 2), -1, dtype=np.intp)
    for i in np.flatnonzero(mask[rows]):
        xx, yy = coords[rows[i]]
        if not (np.isfinite(xx) and np.isfinite(yy)):
            continue
        x, y = math.floor(float(xx)+.5), math.floor(float(yy)+.5)
        if not (0 <= x < width and 0 <= y < height):
            continue
        stat = []
        for radius in (4, 10):
            patch = crop(image, x, y, radius)
            if 4*patch.shape[0]*patch.shape[1] < 3*(2*radius+1)**2:
                break
            od = -np.log((patch.astype(float)+1.)/256.)
            tissue = float(np.mean(np.any(od > .15, axis=2)))
            if tissue < .10:
                break
            od = np.minimum(od, 2.)*.5
            dx, dy = np.diff(od, axis=1), np.diff(od, axis=0)
            grad = (abs(dx).sum()+abs(dy).sum())/max(1, dx.size+dy.size)
            stat.extend([*od.mean(axis=(0, 1)), tissue, grad])
        if len(stat) == 10:
            desc[i] = stat
            centers[i] = (x, y)
    return image, desc, centers


def crop(image, x, y, r):
    return image[max(0, y-r):y+r+1, max(0, x-r):x+r+1, :]


def resize_rgb(p):
    def axis(n):
        t = np.clip((np.arange(96)+.5)*n/96.-.5, 0., n-1.)
        a = t.astype(np.intp)
        return a, np.minimum(a+1, n-1), (t-a).astype(np.float32)
    a, b, w = axis(p.shape[0])
    c, d, u = axis(p.shape[1])
    p = p.astype(np.float32)
    h = (1-u[None, :, None])*p[:, c] + u[None, :, None]*p[:, d]
    return (1-w[:, None, None])*h[a] + w[:, None, None]*h[b]


def encode(image, centers, ids):
    sys.path.insert(0, '/opt/bioalgo-vision/site')
    import onnxruntime as ort
    opt = ort.SessionOptions()
    opt.intra_op_num_threads, opt.inter_op_num_threads = 2, 1
    session = ort.InferenceSession('/opt/bioalgo-vision/resnet18-v1-7-pooled.onnx', sess_options=opt, providers=['CPUExecutionProvider'])
    key = session.get_inputs()[0].name
    out = np.zeros((centers.shape[0], 2, 512), dtype=np.float32)
    mean = np.array([.485, .456, .406], dtype=np.float32)
    sd = np.array([.229, .224, .225], dtype=np.float32)
    for k, r in enumerate((4, 10)):
        for a, b in blocks(ids.size, 16):
            ix = ids[a:b]
            batch = np.stack([resize_rgb(crop(image, x, y, r)) for x, y in centers[ix]])
            batch = np.ascontiguousarray(((batch/255.-mean)/sd).transpose(0, 3, 1, 2), dtype=np.float32)
            enc = session.run(None, {key: batch})[0].reshape(ix.size, 512)
            norm = np.linalg.norm(enc, axis=1, keepdims=True)
            out[ix, k] = np.divide(enc, norm, where=norm > 0, out=np.zeros_like(enc))
    return out


@dataclass
class Graph:
    matrix: object
    a: np.ndarray
    b: np.ndarray
    weight: np.ndarray
    patch_count: int
    both: int
    attenuation: np.ndarray


def mutual_edges(points):
    n = len(points)
    if n < 2:
        empty = np.empty(0, np.intp)
        return empty, empty, np.empty(0)
    tree = cKDTree(points)
    nearest = []
    for i in range(n):
        if n <= 7:
            hit = np.arange(n)
        else:
            ds, ix = tree.query(points[i], k=7)
            radius = np.nextafter(ds[-1] + 8*np.finfo(float).eps*ds[-1], np.inf)
            tied_hits = tree.query_ball_point(points[i], radius)
            hit = np.union1d(tied_hits, ix)
        hit = hit[hit != i]
        v = points[hit] - points[i]
        dist = np.hypot(v[:, 0], v[:, 1])
        nearest.append(set(hit[np.lexsort((hit, dist))[:6]].tolist()))
    pairs = [(i, j) for i, nbr in enumerate(nearest) for j in sorted(nbr) if j > i and i in nearest[j]]
    if not pairs:
        empty = np.empty(0, np.intp)
        return empty, empty, np.empty(0)
    a, b = np.asarray(pairs, dtype=np.intp).T
    v = points[a] - points[b]
    return a, b, np.hypot(v[:, 0], v[:, 1])


def make_graph(archive, d, cal, included, mode):
    def empty(patch_count=0):
        return Graph(None, np.empty(0, np.intp), np.empty(0, np.intp), np.empty(0), patch_count, 0, np.empty(0))
    if mode == 'rna' or not bool(archive.get('image_available', False)):
        return empty()
    rows = np.flatnonzero(included)
    image, stain, centers = patches(archive, rows)
    good = centers[:, 0] >= 0
    num = int(good.sum())
    if not num:
        return empty()
    z = encode(image, centers, np.flatnonzero(good)) if mode == 'encoder' else stain
    del image
    rgb_index = np.full(d.S, -1, dtype=np.intp)
    rgb_index[rows] = np.arange(rows.size)
    fit_index = np.full(d.S, -1, dtype=np.intp)
    fit_index[cal.rows] = np.arange(cal.rows.size)
    coords = archive['coordinates']
    valid = archive.get('spatial_valid_mask', np.ones(d.S, bool)) & np.isfinite(coords).all(axis=1)
    keep = included & d.positive & ~cal.references & valid
    As, Bs, weights, changes = [], [], [], []
    both_count = 0
    rng = np.random.default_rng(0)
    for section in d.sections:
        if mode == 'shuffled':
            members = rgb_index[section[included[section]]]
            gmembers = members[good[members]]
            z[gmembers] = z[rng.permutation(gmembers)]
        ids = section[keep[section]]
        a, b, dist = mutual_edges(coords[ids].astype(float, copy=False))
        if not a.size:
            continue
        positive = dist[dist > 0.]
        ell = float(np.median(positive)) if positive.size else 1.
        p = 1./(1.+dist/ell)
        degrees = np.bincount(a, weights=p, minlength=ids.size) + np.bincount(b, weights=p, minlength=ids.size)
        base = p/np.maximum(degrees[a], degrees[b])
        ra, rb = rgb_index[ids[a]], rgb_index[ids[b]]
        paired = good[ra] & good[rb]
        both_count += int(paired.sum())
        atten = np.zeros(a.size)
        if mode != 'space':
            da = z[ra[paired]] - z[rb[paired]]
            dh = np.linalg.norm(da, axis=2).mean(axis=1)*.5 if mode == 'encoder' else np.mean(abs(da), axis=1)
            atten[paired] = .75*np.clip(dh, 0., 1.)
        As.append(fit_index[ids[a]])
        Bs.append(fit_index[ids[b]])
        weights.append(base*(1.-atten))
        changes.append(base*atten)
    if not As:
        return empty(num)
    a, b, w, delta = map(np.concatenate, (As, Bs, weights, changes))
    matrix = csr_matrix((np.r_[w, w], (np.r_[a, b], np.r_[b, a])), shape=(cal.rows.size, cal.rows.size))
    return Graph(matrix, a, b, w, num, both_count, delta)


def clone_mass(q):
    return q[:, 1:].reshape(q.shape[0], q.shape[1]//4, 4).sum(axis=2)


def log_prior(k):
    return np.r_[np.log(.5), np.full(4*k, -np.log(8*k))] if k else np.zeros(1)


def parent_pools(d, rows, q):
    k = q.shape[1]//4
    u = d.store.make((k, 4, d.B), np.float64)
    v = d.store.make((k, 4, d.B), np.float64)
    for a, b in blocks(d.B, BINS):
        ut, vt = np.zeros((4*k, b-a)), np.zeros((4*k, b-a))
        for i, j in blocks(rows.size, ROWS):
            rr = rows[i:j]
            e = d.get_e(rr, a, b)
            w = 1./(4.+e/100.)
            qt = q[i:j, 1:].T
            ut += qt @ (w*d.get_y(rr, a, b))
            vt += qt @ (w*e)
        u[:, :, a:b] = ut.reshape(k, 4, b-a)
        v[:, :, a:b] = vt.reshape(k, 4, b-a)
    return u, v


def runs(mask, boundary):
    starts = np.flatnonzero(mask & (boundary | ~np.r_[False, mask[:-1]])) if mask.size else np.empty(0, int)
    ends = np.flatnonzero(mask & (np.r_[boundary[1:], True] | ~np.r_[mask[1:], False])) + 1 if mask.size else np.empty(0, int)
    return zip(starts, ends)


def parent_segment(d, rows, q):
    u, v = pools(d, rows, q)
    k = u.shape[0]
    state = np.zeros((k, d.B), dtype=np.int8)
    supported = np.zeros((k, d.B), bool)
    grid = np.arange(J.size)
    startcost = 3.*(grid != 0)
    for group in range(k):
        for a, b in blocks(d.B, BINS):
            supported[group, a:b] = v[group, :, a:b].sum(axis=0) > 0
        for a, b in runs(supported[group], d.boundary):
            back = d.store.make((b-a, J.size), np.uint8)
            try:
                for l, r in blocks(b-a, BINS):
                    reward = u[group, :, a+l:a+r].T @ LOGM.T - v[group, :, a+l:a+r].T @ DELTA.T - PEN
                    for offset, emission in enumerate(reward, start=l):
                        if offset == 0:
                            prev = emission - startcost
                            continue
                        first = int(np.argmax(prev))
                        val = prev[first]
                        prev[first] = -np.inf
                        second = int(np.argmax(prev))
                        prev[first] = val
                        other = np.full(J.size, first)
                        other[first] = second
                        switch = prev[other]-3.
                        use = (switch > prev) | ((switch == prev) & (other < grid))
                        back[offset] = np.where(use, other, grid)
                        prev = emission + np.where(use, switch, prev)
                ix = int(np.argmax(prev))
                for t in range(b-a-1, -1, -1):
                    state[group, a+t] = ix
                    if t:
                        ix = int(back[t, ix])
            finally:
                d.store.release(back)
    d.store.release(u)
    d.store.release(v)
    return state, supported


def penalty(d, state, support):
    pen = 0.
    for s, sup in zip(state, support):
        for a, b in blocks(d.B, BINS):
            mid = s[a:b]
            if not mid.size:
                continue
            prev = np.r_[s[a-1] if a else 0, mid[:-1]]
            connected = sup[a:b] & ~d.boundary[a:b] & np.r_[sup[a-1] if a else False, sup[a:b-1]]
            pen += PEN[mid].sum() + 3.*np.count_nonzero(np.where(connected, mid != prev, mid != 0))
    return pen


def coefficients(state, a, b, table):
    return table[state[:, a:b]].transpose(1, 0, 2).reshape(b-a, 4*state.shape[0])


def fixed_exposure_scores(d, rows, state):
    k = state.shape[0]
    score = np.zeros((rows.size, 1+4*k))
    if k:
        for a, b in blocks(d.B, BINS):
            lm = coefficients(state, a, b, LOGM)
            dm = coefficients(state, a, b, DELTA)
            for i, j in blocks(rows.size, ROWS):
                rr = rows[i:j]
                e = d.get_e(rr, a, b)
                w = 1./(4.+e/100.)
                score[i:j, 1:] += (w*d.get_y(rr, a, b)) @ lm - (w*e) @ dm
    return score


def variational(q, logits, graph, live):
    value = 0.
    for i, j in blocks(q.shape[0], 1024):
        z = q[i:j][live[i:j]]
        value += float(np.sum(z*logits[i:j][live[i:j]]-xlogy(z, z)))
    if graph.matrix is not None:
        mass = clone_mass(q)
        value += .75*float(np.sum(mass*(graph.matrix @ mass)))
    return value


@dataclass
class Fit:
    q: np.ndarray
    state: np.ndarray
    support: np.ndarray
    objective: float
    first_mass: float


def null_fit(d, cal):
    return Fit(np.ones((cal.rows.size, 1)), np.zeros((0, d.B), np.int8), np.zeros((0, d.B), bool), 0., 0.)


def parent_block_fit(d, cal, graph, q, first, fixed):
    live = ~cal.references[cal.rows]
    k = q.shape[1]//4
    prior = log_prior(k)
    previous = None
    best = None
    first_mass = 0.
    for step in range(6):
        if step == 0 or not fixed:
            st, sup = first if step == 0 else segment(d, cal.rows, q)
            logits = rna_scores(d, cal.rows, st)
            logits += prior
            cost = penalty(d, st, sup)
        base = variational(q, logits, graph, live)
        move = logits.copy()
        if graph.matrix is not None:
            messages = 1.5*(graph.matrix @ clone_mass(q))
            move[:, 1:].reshape(q.shape[0], k, 4)[:] += messages[:, :, None]
        move -= move.max(axis=1, keepdims=True)
        np.exp(move, out=move)
        move /= move.sum(axis=1, keepdims=True)
        move[~live] = 0.
        move[~live, 0] = 1.
        accepted = q
        value = base
        for alpha in (1., .5, .25, .125, .0625):
            trial = move if alpha == 1. else (1.-alpha)*q + alpha*move
            v = variational(trial, logits, graph, live)
            if v >= base:
                accepted, value = trial, v
                break
        q = accepted
        value -= cost
        if step == 0:
            first_mass = float(clone_mass(q).sum(axis=0).min())
        if best is None or value >= best.objective:
            best = Fit(q, st, sup, float(value), first_mass)
        if previous is not None and value-previous <= 1.e-5*max(1., abs(previous)):
            break
        previous = value
    return best


def profile_terms(a, shift, ytotal, etotal):
    """Leading axes are spots (or a single spot); last axis is hypothesis."""
    valid = (ytotal > 0.) & (etotal > 0.)
    relative_shift = np.divide(shift, etotal, out=np.zeros_like(shift), where=valid)
    cost = ytotal * np.log1p(relative_shift)
    score = a - cost
    close = np.abs(score) <= 64*np.finfo(float).eps*(1. + np.abs(a) + np.abs(cost))
    score = np.where(valid & ~close, score, 0.)
    offset = np.divide(ytotal, etotal+shift, out=np.zeros_like(shift), where=valid)
    return score, offset


def rna_profile(d, rows, state, support=None, compare=False):
    # A clone without support at a bin has unit multiplier, not its own
    # private normalization domain. get_e is zero for unassayed bins.
    if support is not None:
        state = np.where(support, state, 0)
    n, h = len(rows), 4*state.shape[0]
    scores = np.zeros((n, 1+h))
    offsets = np.zeros((n, h))
    informative = np.zeros(n, bool)
    old_scores = np.zeros_like(scores) if compare else None
    for lo, hi in blocks(n, ROWS):
        rr = rows[lo:hi]
        a_h = np.zeros((hi-lo, h))
        shift = np.zeros_like(a_h)
        yt = np.zeros((hi-lo, 1))
        et = np.zeros_like(yt)
        for a, b in blocks(d.B, BINS):
            e = d.get_e(rr, a, b)
            y = d.get_y(rr, a, b)
            w = 1./(4.+e/100.)
            wy, we = np.where(e > 0., y*w, 0.), e*w
            yt[:, 0] += wy.sum(axis=1)
            et[:, 0] += we.sum(axis=1)
            if h:
                a_h += wy @ coefficients(state, a, b, LOGM)
                shift += we @ coefficients(state, a, b, DELTA)
        informative[lo:hi] = ((yt > 0.) & (et > 0.))[:, 0]
        scores[lo:hi, 1:], offsets[lo:hi] = profile_terms(a_h, shift, yt, et)
        if compare:
            old_scores[lo:hi, 1:] = np.where(informative[lo:hi, None], a_h-shift, 0.)
    return scores, offsets, informative, old_scores


def rna_scores(d, rows, state):
    scores, offsets, informative, _ = rna_profile(d, rows, state)
    if getattr(d, '_profile_block', None) is not None:
        d._profile_block = (offsets, informative)
    return scores


def pools(d, rows, q):
    offsets, informative = d._profile_pool
    counts_q = q.copy()
    counts_q[~informative] = 0.
    exposure_q = counts_q.copy()
    exposure_q[:, 1:] *= offsets
    # Keep the parent's reducers, count role in the first call and exposure
    # role in the second. Offsets do not modify y, e, w or the assay mask.
    counts = parent_pools(d, rows, counts_q)
    exposure = parent_pools(d, rows, exposure_q)
    return (counts[0], exposure[1], *counts[2:])


def segment(d, rows, q, template=None, support=None):
    h = q.shape[1]-1
    current = getattr(d, '_profile_block', None)
    if template is None and current is not None and current[0].shape == (len(rows), h):
        offsets, informative = current
    else:
        if template is None:
            template = np.zeros((h//4, d.B), dtype=np.int8)
        _, offsets, informative, _ = rna_profile(d, rows, template, support)
    d._profile_pool = (offsets, informative)
    try:
        return parent_segment(d, rows, q)
    finally:
        del d._profile_pool


def block_fit(d, cal, graph, q, first, fixed):
    _, offsets, informative, _ = rna_profile(d, cal.rows, first[0], first[1])
    d._profile_block = (offsets, informative)
    try:
        return parent_block_fit(d, cal, graph, q, first, fixed)
    finally:
        del d._profile_block


def pairs_event(level, support, boundary):
    if level.size < 2:
        return False
    valid = support[:-1] & support[1:] & ~boundary[1:]
    return bool(np.any(valid & (((level[:-1] >= 1) & (level[1:] >= 1)) | ((level[:-1] <= -1) & (level[1:] <= -1)))))


def prune(d, cal, graph, fit, fixed):
    first_mass = fit.first_mass
    while fit.state.shape[0]:
        mass = clone_mass(fit.q).sum(axis=0)
        level = J[fit.state]
        remove, keep = -1, -1
        for i in range(mass.size):
            if mass[i] < 3. or not pairs_event(level[i], fit.support[i], d.boundary):
                remove = i
                break
        if remove < 0:
            for i in range(mass.size):
                for j in range(i+1, mass.size):
                    if not pairs_event(level[i]-level[j], fit.support[i] & fit.support[j], d.boundary):
                        keep, remove = (i, j) if mass[i] >= mass[j] else (j, i)
                        break
                if remove >= 0:
                    break
        if remove < 0:
            break
        if mass.size == 1:
            fit = null_fit(d, cal)
            break
        q = fit.q.copy()
        removed = slice(1+4*remove, 5+4*remove)
        if keep >= 0:
            q[:, 1+4*keep:5+4*keep] += q[:, removed]
        else:
            q[:, 0] += q[:, removed].sum(axis=1)
        q = np.concatenate((q[:, :removed.start], q[:, removed.stop:]), axis=1)
        surviving = np.arange(mass.size) != remove
        surviving_state, surviving_support = fit.state[surviving], fit.support[surviving]
        # Score the reduced-K survivors before proposing another segmentation.
        fit = block_fit(d, cal, graph, q, (surviving_state, surviving_support), fixed)
    fit.first_mass = first_mass
    return fit


def weighted_median(x, w):
    order = np.argsort(x, kind='stable')
    cw = np.cumsum(w[order])
    return x[order[np.searchsorted(cw, .5*cw[-1])]]


def starts(cal, parent):
    n = cal.rows.size
    k = parent.state.shape[0]
    if k == 0:
        live = ~cal.references[cal.rows]
        for rank in (cal.high, cal.peak):
            ok = np.flatnonzero(np.isfinite(rank) & live)
            if ok.size:
                top = ok[np.argsort(-rank[ok], kind='stable')[:(ok.size+3)//4]]
                prob = np.where(live, .1, 0.)
                prob[top] = .8
                yield np.column_stack((1.-prob, np.broadcast_to(prob[:, None]/4., (n, 4))))
        return
    mass = clone_mass(parent.q)
    best = []
    for a, b in blocks(cal.windows.shape[1], 16):
        x = cal.windows[:, a:b]
        observed = np.isfinite(x)
        safe = np.where(observed, x, 0.)
        for g in range(k):
            ww = mass[:, g]
            eligible = np.sum(observed & (ww[:, None] >= .3), axis=0) >= 3
            total = ww @ observed
            avg = np.divide(ww @ safe, total, where=total > 0, out=np.zeros(b-a))
            var = np.divide(ww @ np.where(observed, (safe-avg)**2, 0.), total, where=total > 0, out=np.zeros(b-a))
            best.extend((-float(var[j]), g, a+int(j)) for j in np.flatnonzero(eligible))
        best = sorted(best)[:2]
    for _, g, w in best:
        x = cal.windows[:, w]
        ok = np.isfinite(x)
        med = weighted_median(x[ok], mass[ok, g])
        transfer = np.where(ok, np.where(x > med, .8, .2), .5)
        q = np.empty((n, 1+4*(k+1)))
        q[:, :-4] = parent.q
        q[:, -4:] = parent.q[:, 1+4*g:5+4*g]*transfer[:, None]
        q[:, 1+4*g:5+4*g] *= 1.-transfer[:, None]
        yield q


def validation_rows(d):
    held = np.zeros(d.S, bool)
    for section in d.sections:
        held[section[4::5]] = True
    both = []
    for row in np.flatnonzero(held & d.positive & ~d.supplied):
        lhs, rhs = d.exact_sum(row, True), d.exact_sum(row, False)
        if lhs > 0 and rhs > 0:
            both.append((int(row), lhs, rhs))
    return held, both


def odd_predict(d, fit, valid):
    state = np.where(fit.support, fit.state, 0)
    size = 1+4*state.shape[0]
    out = np.empty(len(valid))
    for i, (row, even_depth, odd_depth) in enumerate(valid):
        score = log_prior(state.shape[0])
        even_mass = 0.
        normalizer = np.zeros(size)
        for a, b in blocks(d.B, BINS):
            even = d.even[a:b]
            t = d.t[row, a:b]
            dm = coefficients(state, a, b, DELTA)
            even_mass += t[even].sum()
            normalizer[0] += t[~even].sum()
            normalizer[1:] += t[~even] @ (1.+dm[~even])
        odd_ll = np.zeros(size)
        a_h = np.zeros(size-1)
        shift = np.zeros_like(a_h)
        yt, et = 0., 0.
        for a, b in blocks(d.B, BINS):
            t = d.t[row, a:b]
            y = d.get_y(slice(row, row+1), a, b)[0]
            even = d.even[a:b]
            lm = coefficients(state, a, b, LOGM)
            dm = coefficients(state, a, b, DELTA)
            assayed_even = even & (t > 0.)
            e = float(even_depth)*(t[assayed_even]/even_mass)
            w = 1./(4.+e/100.)
            wy, we = y[assayed_even]*w, e*w
            yt += float(wy.sum())
            et += float(we.sum())
            a_h += wy @ lm[assayed_even]
            shift += we @ dm[assayed_even]
            used = ~even & (y > 0.)
            prob0 = t[used]/normalizer[0]
            prob1 = (t[used, None]*(1.+dm[used]))/normalizer[1:]
            odd_ll[0] += y[used] @ np.log(prob0)
            odd_ll[1:] += y[used] @ np.log(prob1)
        score[1:] += profile_terms(a_h, shift, yt, et)[0]
        out[i] = logsumexp(score-logsumexp(score)+odd_ll)/float(odd_depth)
    return out


def train_path(d, cal, graph, valid, audit):
    fit = null_fit(d, cal)
    null_score = float(odd_predict(d, fit, valid).mean())
    smaller = null_score
    paired = None
    for target in range(1, 7):
        winner = None
        winner_vector = None
        fixed_vector = None
        winner_value = -np.inf
        winner_fixed_k = 0
        control_k = 0
        for q0 in starts(cal, fit):
            first = segment(d, cal.rows, q0)
            alt = prune(d, cal, graph, block_fit(d, cal, graph, q0, first, False), False)
            fixed = prune(d, cal, graph, block_fit(d, cal, graph, q0, first, True), True)
            ak, fk = alt.state.shape[0], fixed.state.shape[0]
            control_k = max(control_k, fk)
            a_pred = odd_predict(d, alt, valid) if ak == target else None
            # Report prediction only at matched supported K and shared start.
            f_pred = odd_predict(d, fixed, valid) if ak == fk == target else None
            audit.append((target, ak, fk, alt.first_mass,
                          float(clone_mass(alt.q).sum(axis=0).min()) if ak else 0.,
                          None if a_pred is None else float(a_pred.mean()),
                          None if f_pred is None else float(f_pred.mean())))
            if a_pred is None:
                continue
            value = float(a_pred.mean())
            if value > winner_value:
                winner, winner_value = alt, value
                winner_vector, fixed_vector, winner_fixed_k = a_pred, f_pred, fk
        accepted = winner is not None and winner_value > null_score and winner_value > smaller
        if winner is not None:
            paired = (target, winner_fixed_k, None if fixed_vector is None else winner_vector-fixed_vector)
        elif paired is None:
            paired = (target, control_k, None)
        if not accepted:
            break
        fit, smaller = winner, winner_value
    return fit.state.shape[0], paired


def full_path(d, cal, graph, cap, fallback):
    fit = null_fit(d, cal)
    for target in range(1, cap+1):
        best = None
        for q0 in starts(cal, fit):
            first = segment(d, cal.rows, q0)
            candidate = prune(d, cal, graph, block_fit(d, cal, graph, q0, first, False), False)
            if candidate.state.shape[0] == target and (best is None or candidate.objective > best.objective):
                best = candidate
        if best is None or (fallback and best.objective <= fit.objective):
            break
        fit = best
    return fit


def assign(d, cal, fit):
    labels = np.full(d.S, -1, dtype=np.int32)
    k = fit.state.shape[0]
    score, _, informative, old = rna_profile(d, cal.rows, fit.state, fit.support, compare=True)
    live = ~cal.references[cal.rows]
    eligible = live & informative
    values = (np.max(np.abs(score[eligible, 1:] - old[eligible, 1:]), axis=1)
              if k else np.empty(0, dtype=float))
    diagnostic('intervention', 27, selected=int(values.size),
               eligible=int(eligible.sum()), changed=int(np.sum(values > 1e-8)),
               threshold=1e-8, **(dict(statistic_min=float(values.min()),
               statistic_median=float(np.median(values)), statistic_max=float(values.max()),
               mean_absolute_change=float(values.mean())) if values.size else {}))
    supported_bins = int(np.count_nonzero(fit.support.any(axis=0)))
    diagnostic('branch_coverage', 27, selected=supported_bins, eligible=d.B)
    # Local comparison only: same prior, with no graph or template refit.
    logits = score + log_prior(k)
    old_logits = old + log_prior(k)
    post = np.exp(logits-logsumexp(logits, axis=1, keepdims=True))
    old_post = np.exp(old_logits-logsumexp(old_logits, axis=1, keepdims=True))
    posterior_changed = np.max(np.abs(post-old_post), axis=1) > 1e-8
    local_label_changed = np.argmax(post, axis=1) != np.argmax(old_post, axis=1)
    diagnostic('branch_applied', 27, selected=int(np.sum(eligible & local_label_changed)),
               entries=int(np.sum(eligible & posterior_changed)))
    if not k:
        return labels, [], 0
    mass = clone_mass(fit.q)
    ix = np.arange(mass.shape[0])
    best = np.argmax(mass, axis=1)
    val = mass[ix, best].copy()
    mass[ix, best] = -np.inf
    competitor = np.maximum(fit.q[:, 0], mass.max(axis=1))
    score = score[:, 1:].reshape(len(ix), k, 4)
    ok = eligible & (val >= .65) & (val-competitor >= .20) & (score[ix, best].max(axis=1) > 0.)
    emitted = list(dict.fromkeys(best[ok].tolist()))
    for label, group in enumerate(emitted):
        labels[cal.rows[ok & (best == group)]] = label
    return labels, emitted, int(live.sum())


def coordinate_label_control(archive, d, cal, k):
    """Development-only matching control; never a CNA or WGD estimator."""
    out = np.full(d.S, -1, dtype=np.int32)
    if not k:
        return out
    xy = archive['coordinates']
    good = archive.get('spatial_valid_mask', np.ones(d.S, bool)) & np.isfinite(xy).all(axis=1)
    for section in d.sections:
        keep = section[good[section] & d.positive[section] & ~cal.references[section]]
        rank = keep[np.argsort(xy[keep, 0], kind='stable')]
        for j, band in enumerate(np.array_split(rank, k)):
            out[band] = j
    return out


def cna_readout(d, cal, fit, smooth=True):
    out = d.store.make((d.S, d.B), np.float32)
    index = np.full(d.S, -1, dtype=np.intp)
    index[cal.rows] = np.arange(cal.rows.size)
    k = fit.state.shape[0]
    eligible = changed = 0
    difference = 0.
    width = 4 if smooth else 0
    for a, b in blocks(d.B, BINS):
        lo, hi = max(a-width, 0), min(b+width, d.B)
        l, r = a-lo, b-lo
        dm = coefficients(fit.state, a, b, DELTA)
        for i, j in blocks(d.S, ROWS):
            rr = slice(i, j)
            data = d.get_y(rr, lo, hi)
            expo = d.get_e(rr, lo, hi)
            assay = d.call[rr, lo:hi]
            rid = np.cumsum(~assay | d.boundary[lo:hi], axis=1)
            valid = assay[:, l:r]
            sy, se = data[:, l:r].copy(), expo[:, l:r].copy()
            for h in range(-width, width+1):
                if h == 0:
                    continue
                s, t = max(l, -h), min(r, hi-lo-h)
                if t <= s:
                    continue
                ok = (rid[:, s:t] == rid[:, s+h:t+h]) & assay[:, s+h:t+h] & assay[:, s:t]
                w = ((5.-abs(h))/5.)*ok
                sy[:, s-l:t-l] += w*data[:, s+h:t+h]
                se[:, s-l:t-l] += w*expo[:, s+h:t+h]
            dmean = np.zeros_like(sy)
            ids = index[rr]
            live = ids >= 0
            if k and np.any(live):
                dmean[live] = fit.q[ids[live], 1:] @ dm.T
            ans = np.log2(np.clip((sy+20.+10.*dmean)/(se+20.), .25, 4.))
            base = np.log2(np.clip((sy+20.)/(se+20.), .25, 4.))
            diff = abs(ans[valid]-base[valid])
            changed += int(np.count_nonzero(diff > 1.e-6))
            difference += float(diff.sum())
            eligible += int(valid.sum())
            out[rr, a:b] = np.where(valid, ans, np.nan)
    return out, eligible, changed, difference


def ancestry(d, cal, fit, emitted, trunk_only=False):
    out = np.full(len(emitted), np.nan)
    if not emitted:
        return out, (0, 0, 0, 0, 0, 0.)
    st, sup = fit.state[emitted], fit.support[emitted]
    k = len(emitted)
    q = np.zeros((fit.q.shape[0], 1+4*k))
    for i, g in enumerate(emitted):
        q[:, 1+4*i:5+4*i] = fit.q[:, 1+4*g:5+4*g]
    u = v = None
    try:
        if cal.nref >= 2:
            u, v = pools(d, cal.rows, q)
        boundary = d.boundary.copy()
        for i in range(k):
            if v is not None:
                for a, b in blocks(d.B, BINS):
                    sup[i, a:b] &= v[i, :, a:b].sum(axis=0) > 0
            boundary[1:] |= (st[i, :-1] != st[i, 1:]) | (sup[i, :-1] != sup[i, 1:])
        starts_ = np.flatnonzero(boundary)
        stops = np.r_[starts_[1:], d.B]
        ns = starts_.size
        possible = k*ns
        if v is None:
            return out, (possible, 0, 0, 0, 0, 0.)
        chrom = d.chrom[starts_]
        x = np.full((k, ns), np.nan)
        variance = np.full((k, ns), np.nan)
        good = []
        for g in range(k):
            up = np.add.reduceat(u[g], starts_, axis=1).T
            vp = np.add.reduceat(v[g], starts_, axis=1).T
            known = sup[g, starts_] & (stops-starts_ >= 2) & (vp.sum(axis=1) >= 10.)
            for a, b in blocks(ns, BINS):
                si = np.flatnonzero(known[a:b])+a
                if not si.size:
                    continue
                ud, vd = up[si], vp[si]
                def derivative(r):
                    return np.sum(F*(ud/(1.+(r[:, None]-1.)*F)-vd), axis=1)
                low, high = np.full(si.size, .25), np.full(si.size, 4.)
                at_low, at_high = derivative(low) <= 0., derivative(high) >= 0.
                for _ in range(32):
                    mid = (low+high)*.5
                    go_right = derivative(mid) > 0.
                    low = np.where(go_right, mid, low)
                    high = np.where(go_right, high, mid)
                r = np.where(at_low, .25, np.where(at_high, 4., (low+high)*.5))
                info = np.sum(ud*(F/(1.+(r[:, None]-1.)*F))**2, axis=1)
                ix = info > 0.
                rr = r[ix]
                x[g, si[ix]] = np.log2(rr)
                variance[g, si[ix]] = 1./(info[ix]*(rr*np.log(2.))**2) + .12**2 + .20**2/cal.nref
            reliable = np.isfinite(x[g]) & np.isfinite(variance[g])
            if not np.any(reliable):
                continue
            x[g, reliable] -= weighted_median(x[g, reliable], (stops-starts_)[reliable])
            if np.unique(chrom[reliable & (abs(x[g]) >= .15)]).size >= 2:
                good.append(g)
        reliable = np.isfinite(x) & np.isfinite(variance)
        nrel = int(reliable.sum())
        nused = int(reliable[good].sum())
        if not good:
            return out, (possible, nrel, nused, 0, 0, 0.)
        n = len(good)
        patterns = np.vstack((np.zeros((1, n), int), np.ones((1, n), int), np.eye(n, dtype=int))) if n > 1 and not trunk_only else np.array([[0]*n, [1]*n])
        priors = np.r_[.4, .4, np.full(n, .2/n)] if n > 1 and not trunk_only else np.array([.4, .6])
        edits = np.arange(-2, 3)
        edit_weight = np.array([.06, .17, .54, .17, .06])
        ancestor = np.array([.12, .70, .15, .03])
        log_weight = np.log(priors)
        centers, ew = [], []
        for h in (0, 1):
            copies = (2**h)*np.arange(1, 5)[:, None]+edits
            pedit = (copies >= 1)*edit_weight
            pedit /= pedit.sum(axis=1, keepdims=True)
            with np.errstate(divide='ignore'):
                ew.append(np.log(pedit))
            centers.append(np.log2(np.maximum(1, copies)/(2*2**h)))
        witness = np.zeros((n, 2), dtype=np.int64)
        covered_any = reliable[good].any(axis=0)
        cstarts = np.r_[0, np.flatnonzero(chrom[1:] != chrom[:-1])+1, ns]
        for ca, cb in zip(cstarts[:-1], cstarts[1:]):
            chrom_sums = np.zeros(len(priors))
            denom = int(covered_any[ca:cb].sum())
            flag = np.zeros((n, 2), bool)
            if not denom:
                continue
            for l, r in blocks(cb-ca, 256):
                a, b = ca+l, ca+r
                joint = np.broadcast_to(np.log(ancestor), (len(priors), b-a, 4)).copy()
                for j, g in enumerate(good):
                    ok = reliable[g, a:b]
                    if not ok.any():
                        continue
                    z, vv = x[g, a:b][ok], variance[g, a:b][ok]
                    distances = []
                    for h in (0, 1):
                        diff = (z[:, None, None]-centers[h])/np.sqrt(vv[:, None, None])
                        dist = np.where(np.isfinite(ew[h]), abs(diff), np.inf)
                        distances.append(dist.min(axis=(1, 2)))
                        e = logsumexp(ew[h]-.5*(diff**2+np.log(2.*np.pi*vv[:, None, None])), axis=2)
                        for path in np.flatnonzero(patterns[:, j] == h):
                            joint[path, ok] += e
                    for h in (0, 1):
                        flag[j, h] |= bool(np.any((distances[h] <= 1.) & (distances[1-h] > 2.)))
                chrom_sums += logsumexp(joint[:, covered_any[a:b]], axis=2).sum(axis=1)
            log_weight += chrom_sums/denom
            witness += flag
        raw = np.exp(log_weight-logsumexp(log_weight)) @ patterns
        eta = np.minimum(1., witness.max(axis=1)/2.)
        transformed = .5+(.30+.70*eta)*(np.clip(raw, 0., 1.)-.5)
        out[good] = transformed
        change = abs(transformed-raw)
        return out, (possible, nrel, nused, n, int(np.count_nonzero(change > 1.e-12)), float(change.sum()))
    finally:
        d.store.release(u)
        d.store.release(v)


def report(graph, paired, valid, labels, assignment_n, history, readout, spots):
    diagnostic('branch_coverage', 1, selected=graph.patch_count, eligible=spots)
    diagnostic('branch_coverage', 6, selected=graph.both, eligible=int(graph.a.size))
    da = graph.attenuation
    edge_n = int(da.size)
    edge_changed = int(np.count_nonzero(da > 1.e-6))
    diagnostic('intervention', 1, eligible=edge_n, selected=graph.both, changed=edge_changed,
               threshold=1.e-6, **({'mean_absolute_change': float(da.mean())} if edge_n else {}))
    target, fixed_k, delta = paired if paired is not None else (0, 0, None)
    diagnostic('branch_applied', 0, selected=int(fixed_k), entries=int(target))
    cmp = {} if delta is None else dict(statistic_min=float(delta.min()), statistic_median=float(np.median(delta)),
                                         statistic_max=float(delta.max()), mean_absolute_change=float(np.mean(abs(delta))))
    chosen = 0 if delta is None else int(delta.size)
    diff_n = 0 if delta is None else int(np.count_nonzero(abs(delta) > 1.e-12))
    diagnostic('intervention', 0, eligible=int(len(valid)), selected=chosen, changed=diff_n, threshold=1.e-12, **cmp)
    assigned = int(np.count_nonzero(labels >= 0))
    diagnostic('intervention', 2, eligible=assignment_n, selected=assigned, changed=assigned, threshold=.65)
    possible, rel, used, scored, changed, delta_total = history
    diagnostic('branch_coverage', 3, selected=rel, eligible=possible)
    diagnostic('branch_coverage', 7, selected=used, eligible=possible)
    nlabels = int(np.unique(labels[labels >= 0]).size)
    diagnostic('intervention', 4, eligible=nlabels, selected=scored, changed=changed, threshold=1.e-12,
               **({'mean_absolute_change': delta_total/scored} if scored else {}))
    n, c, total = readout
    diagnostic('intervention', 5, eligible=n, selected=c, changed=c, threshold=1.e-6,
               **({'mean_absolute_change': total/n} if n else {}))


def run(source, output, store, mode='aligned', history_mode='full', smooth=True):
    fit_audit = []
    with np.load(source, allow_pickle=False) as inp:
        counts, mask = inp['counts'], inp['count_mask']
        d = Binned(inp, counts, mask, store)
        store.save_reserve = 5*d.S*d.B + 18*d.S + 1024**2
        all_rows = np.ones(d.S, bool)
        held, valid = validation_rows(d)
        included = ~held if valid else all_rows
        cal = calibrate(d, counts, mask, included)
        del counts, mask
        # No predictive comparison limits K, not the modalities in the full fit.
        graph = make_graph(inp, d, cal, included, mode)
    paired = None
    if valid:
        cap, paired = train_path(d, cal, graph, valid, fit_audit)
        store.release(cal.windows)
        del cal, graph
        with np.load(source, allow_pickle=False) as inp:
            counts, mask = inp['counts'], inp['count_mask']
            cal = calibrate(d, counts, mask, all_rows)
            del counts, mask
            graph = make_graph(inp, d, cal, all_rows, mode)
    else:
        cap = 1
    fit = full_path(d, cal, graph, cap, not valid)
    store.release(cal.windows)
    labels, emitted, assignment_n = assign(d, cal, fit)
    wgd, history = ancestry(d, cal, fit, emitted, history_mode == 'trunk')
    cna, n, changed, total = cna_readout(d, cal, fit, smooth)
    report(graph, paired, valid, labels, assignment_n, history, (n, changed, total), d.S)
    store.release(d.y)
    store.release(d.hi)
    store.release(d.t)
    if shutil.disk_usage(output.parent).free < store.save_reserve:
        raise OSError(errno.ENOSPC, 'insufficient space for prediction serialization')
    with output.open('wb') as dst:
        np.savez_compressed(dst, relative_cna=cna, callable_mask=d.call, clone_labels=labels,
                            wgd_clone_ids=np.arange(len(emitted), dtype=np.int32), wgd_score=wgd,
                            normal_reference_mask=cal.references)
    store.release(cna)
    store.release(d.call)
    return fit_audit  # observation-only per-proposal development audit, not a prediction field


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument('--input', required=True)
    arg.add_argument('--output', required=True, type=Path)
    arg.add_argument('--development-graph', choices=('aligned', 'rna', 'space', 'shuffled', 'encoder'), default='aligned')
    arg.add_argument('--development-history', choices=('full', 'trunk'), default='full')
    arg.add_argument('--development-unpooled', action='store_true')
    args = arg.parse_args()
    with tempfile.TemporaryDirectory(dir=args.output.parent, prefix='.cna-owned-') as root:
        store = Storage(Path(root))
        try:
            run(args.input, args.output, store, args.development_graph, args.development_history, not args.development_unpooled)
        finally:
            store.close()


if __name__ == '__main__':
    main()
