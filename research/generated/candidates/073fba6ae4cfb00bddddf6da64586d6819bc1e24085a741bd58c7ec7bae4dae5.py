"""Fixed bin-gated quadratic estimator; no training or truth inputs."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
import argparse
import json
import warnings
import numpy as np

CHUNK = 1_000_000


def diagnostic(mid, eligible, selected, changed, values=None, threshold=0.0, change=0.0):
    z = np.asarray([] if values is None else values)
    z = z[np.isfinite(z)]
    print('[bioalgo-diagnostic] ' + json.dumps(dict(
        stage='intervention', mechanism_id=mid, eligible=int(eligible),
        selected=int(selected), changed=int(changed),
        statistic_min=float(z.min()) if z.size else 0.0,
        statistic_median=float(np.median(z)) if z.size else 0.0,
        statistic_max=float(z.max()) if z.size else 0.0,
        threshold=float(threshold), mean_absolute_change=float(change))), flush=True)


def load_inputs(path):
    names = ('counts count_mask chromosomes starts ends spot_ids section_ids gene_ids '
             'reference_mask gene_to_bin bin_ids bin_chromosomes bin_starts bin_ends '
             'bin_gene_counts coordinates image_rgb image_coordinates image_available image_mask').split()
    with np.load(path, allow_pickle=False) as f:
        a = {k: f[k] for k in names}
        if 'spatial_valid_mask' in f:
            a['spatial_valid_mask'] = f['spatial_valid_mask']
    y = a['counts']
    if y.ndim != 2 or y.dtype.kind not in 'iu':
        raise ValueError('counts must be a nonnegative integer matrix')
    s, g = y.shape
    b = len(a['bin_ids'])
    shapes = {k: (g,) for k in ('chromosomes', 'starts', 'ends', 'gene_ids', 'gene_to_bin')}
    shapes.update({k: (s,) for k in ('spot_ids', 'section_ids', 'reference_mask', 'image_mask')})
    shapes.update({k: (b,) for k in ('bin_ids', 'bin_chromosomes', 'bin_starts', 'bin_ends', 'bin_gene_counts')})
    shapes.update(count_mask=(s, g), coordinates=(s, 2), image_coordinates=(s, 2))
    if 'spatial_valid_mask' in a:
        shapes['spatial_valid_mask'] = (s,)
    for k, sh in shapes.items():
        if a[k].shape != sh:
            raise ValueError('invalid shape: ' + k)
    for k in ('count_mask', 'reference_mask', 'image_mask', 'image_available', 'spatial_valid_mask'):
        if k in a and a[k].dtype != np.bool_:
            raise ValueError('expected boolean: ' + k)
    if a['image_available'].shape != ():
        raise ValueError('image_available must be scalar')
    im = a['image_rgb']
    if im.ndim != 3 or im.shape[2] != 3 or im.dtype != np.uint8:
        raise ValueError('invalid RGB image')
    mp = a['gene_to_bin']
    if mp.dtype.kind not in 'iu' or (g and (mp.min() < 0 or mp.max() >= b)):
        raise ValueError('invalid gene_to_bin')
    if not np.array_equal(np.bincount(mp.astype(np.int64), minlength=b), a['bin_gene_counts']):
        raise ValueError('inconsistent bin counts')
    if g and np.any(a['chromosomes'] != a['bin_chromosomes'][mp]):
        raise ValueError('cross-chromosome bin mapping')
    for k in ('gene_ids', 'bin_ids'):
        if np.unique(a[k]).size != a[k].size:
            raise ValueError('IDs must be unique: ' + k)
    return a


def aggregate_bins(a):
    y, mask = a['counts'], a['count_mask']
    s, g = y.shape
    b = len(a['bin_ids'])
    # Fixed gene reduction order, including tied intervals and opaque IDs.
    order = np.lexsort((a['gene_ids'], a['ends'], a['starts'], a['chromosomes']))
    n = np.zeros(s, np.int64)
    d = np.zeros(s, np.float64)
    rows = max(1, CHUNK // max(1, min(g, 256)))
    for lo in range(0, s, rows):
        hi = min(s, lo + rows)
        # Sequential canonical depth reductions avoid permutation-dependent sums.
        for j in order:
            v = y[lo:hi, j]
            if np.any(v < 0):
                raise ValueError('negative count')
            m = mask[lo:hi, j]
            n[lo:hi] += m
            d[lo:hi] += np.where(m, v, 0).astype(np.float64)
    t = np.ones(s, np.float64)
    pos = d > 0
    t[pos] = d[pos] * g / n[pos]
    L = np.zeros((s, b), np.float32)
    cardinality = np.zeros((s, b), np.int32)
    # One bin accumulator, bounded row slices; no gene-resolution CNA state.
    grouped = order[np.argsort(a['gene_to_bin'][order], kind='stable')]
    offsets = np.r_[0, np.cumsum(a['bin_gene_counts'], dtype=np.int64)]
    for j in range(b):
        genes = grouped[offsets[j]:offsets[j + 1]]
        for lo in range(0, s, CHUNK):
            hi = min(s, lo + CHUNK)
            total = np.zeros(hi-lo, np.float64)
            cnt = np.zeros(hi-lo, np.int32)
            for k in genes:
                m = mask[lo:hi, k]
                val = y[lo:hi, k].astype(np.float64)
                val[~m] = 0
                val *= 10000.0 / t[lo:hi]
                np.log1p(val, out=val)
                total += val / np.log(2.0)
                cnt += m
            cardinality[lo:hi, j] = cnt
            L[lo:hi, j] = total / np.maximum(cnt, 1)
    C = (cardinality > 0) & pos[:, None]
    L[~C] = 0
    return L, C, cardinality, pos


def reference_bins(L, C, supplied, cardinality):
    s, b = L.shape
    q = np.full(b, np.nan, np.float64)
    for j in range(b):
        if C[:, j].any():
            q[j] = np.median(L[C[:, j], j].astype(np.float64))
    h = np.full(s, np.nan)
    for i in range(s):
        if C[i].any():
            h[i] = np.median(np.abs(L[i, C[i]].astype(np.float64) - q[C[i]]))
    good = np.isfinite(h)
    I = good & (h <= np.median(h[good])) if good.any() else good.copy()
    mi = q.copy()
    for j in range(b):
        keep = I & C[:, j]
        if keep.any():
            mi[j] = np.median(L[keep, j].astype(np.float64))
    P = supplied & good
    e = np.zeros(s)
    for i in np.flatnonzero(P):
        e[i] = np.median(np.abs(L[i, C[i]].astype(np.float64) - mi[C[i]]))
    threshold = 0.0
    R = np.zeros(s, bool)
    if P.any():
        center = np.median(e[P])
        threshold = center + 3 * max(1.4826 * np.median(np.abs(e[P] - center)), 0.1)
        R = P & (e <= threshold)
    diagnostic(0, P.sum(), (P & ~R).sum(), (P & ~R).sum(), e[P], threshold,
               float((P & ~R).sum()) / max(1, int(P.sum())))
    k = np.zeros(b, np.int64)
    sigma = np.zeros(b)
    m = mi.copy()
    for j in range(b):
        T = R & C[:, j]
        if T.sum() >= 3:
            m[j] = np.median(L[T, j].astype(np.float64))
        else:
            T = I & C[:, j]
            if not T.any():
                T = C[:, j]
        k[j] = T.sum()
        if k[j]:
            vals = L[T, j].astype(np.float64)
            sigma[j] = max(0.1, 1.4826 * np.median(np.abs(vals - np.median(vals))))
        L[:, j] -= np.float32(m[j]) if np.isfinite(m[j]) else 0
        L[~C[:, j], j] = 0
    # Internal heuristic uncertainty is evaluated in bounded slices, not emitted.
    for lo in range(0, b, max(1, CHUNK // max(1, s))):
        hi = min(b, lo + max(1, CHUNK // max(1, s)))
        U = np.sqrt(sigma[lo:hi]**2 * (1 + 1 / np.maximum(k[lo:hi], 1)) +
                    1 / np.maximum(cardinality[:, lo:hi], 1))
        U[~C[:, lo:hi]] = np.nan
        del U
    return L


def image_features(a):
    s = len(a['spot_ids'])
    features = np.zeros((s, 6), np.float64)
    valid = np.zeros(s, bool)
    im = a['image_rgb']
    if not bool(a['image_available']) or not im.size:
        return features, valid
    height, width = im.shape[:2]
    xy = a['image_coordinates']
    valid = (a['image_mask'] & np.isfinite(xy).all(axis=1) &
             (xy[:, 0] >= 0) & (xy[:, 0] < width) & (xy[:, 1] >= 0) & (xy[:, 1] < height))
    for i in np.flatnonzero(valid):
        x, y = np.floor(xy[i]).astype(np.int64)
        # Clip the patch bounds, retaining each available pixel once.
        patch = im[max(0, y-8):min(height, y+9), max(0, x-8):min(width, x+9)]
        od = -np.log((patch.astype(np.float64).reshape(-1, 3) + 1) / 256)
        features[i, :3] = od.mean(axis=0)
        features[i, 3:] = od.std(axis=0)
    for section in np.unique(a['section_ids']):
        idx = np.flatnonzero(valid & (a['section_ids'] == section))
        if idx.size:
            f = features[idx]
            med = np.median(f, axis=0)
            scale = np.maximum(1.4826 * np.median(np.abs(f-med), axis=0), 0.1)
            features[idx] = (f-med) / scale
    return features, valid


def build_spatial(a, pos):
    xy = a['coordinates'].astype(np.float64)
    valid = pos & np.isfinite(xy).all(axis=1)
    if 'spatial_valid_mask' in a:
        valid &= a['spatial_valid_mask']
    left, right, distance_gates = [], [], []
    for section in np.unique(a['section_ids']):
        idx = np.flatnonzero(valid & (a['section_ids'] == section))
        if idx.size < 2:
            continue
        edges = []
        for primary, secondary in ((0, 1), (1, 0)):
            ix = idx[np.lexsort((idx, a['spot_ids'][idx], xy[idx, secondary], xy[idx, primary]))]
            edges.append(np.sort(np.column_stack((ix[:-1], ix[1:])), axis=1))
        edges = np.unique(np.concatenate(edges), axis=0)
        u, v = edges.T
        dist = np.hypot(xy[u, 0]-xy[v, 0], xy[u, 1]-xy[v, 1])
        positive = dist[dist > 0]
        ell = np.median(positive) if positive.size else 1.0
        left.append(u)
        right.append(v)
        distance_gates.append(np.exp(-dist / ell))
    u = np.concatenate(left) if left else np.empty(0, np.int64)
    v = np.concatenate(right) if right else np.empty(0, np.int64)
    base = np.concatenate(distance_gates) if left else np.empty(0)
    features, iv = image_features(a)
    both = iv[u] & iv[v]
    H = np.ones(len(u))
    delta = np.mean((features[u[both]]-features[v[both]])**2, axis=1)
    H[both] = 0.1 + 0.9 * np.exp(-delta / 2)
    diagnostic(1, len(u), both.sum(), np.count_nonzero(H != 1), delta, 0,
               np.mean(1-H) if H.size else 0)
    return u, v, base * H


def genomic_neighbors(a):
    b = len(a['bin_ids'])
    prev = np.full(b, -1, np.int64)
    nxt = prev.copy()
    for chrom in np.unique(a['bin_chromosomes']):
        idx = np.flatnonzero(a['bin_chromosomes'] == chrom)
        idx = idx[np.lexsort((a['bin_ids'][idx], a['bin_ends'][idx], a['bin_starts'][idx]))]
        prev[idx[1:]] = idx[:-1]
        nxt[idx[:-1]] = idx[1:]
    return prev, nxt


def solve_bins(r, C, a, spatial):
    s, b = r.shape
    u, v, base = spatial
    prev, nxt = genomic_neighbors(a)
    # One stored normalized genomic edge per left bin; absent edges are zero.
    w = np.zeros_like(r)
    dg = np.zeros_like(r)
    width = max(1, CHUNK // max(1, s, 2 * len(u)))
    for lo in range(0, b, width):
        jj = np.arange(lo, min(b, lo+width))
        jj = jj[nxt[jj] >= 0]
        kk = nxt[jj]
        raw = np.exp(-np.abs(r[:, jj].astype(np.float64)-r[:, kk]) / 0.35)
        raw *= C[:, jj] & C[:, kk]
        w[:, jj] = raw
        dg[:, jj] += raw
        dg[:, kk] += raw
    for lo in range(0, b, width):
        jj = np.arange(lo, min(b, lo+width))
        jj = jj[nxt[jj] >= 0]
        kk = nxt[jj]
        w[:, jj] /= np.maximum(1, np.maximum(dg[:, jj], dg[:, kk]))
    del dg
    x = r.copy()
    out = np.empty_like(x)
    for iteration in range(40):
        for lo in range(0, b, width):
            hi = min(b, lo+width)
            jj = np.arange(lo, hi)
            rhs = r[:, lo:hi].astype(np.float64)
            degree = np.zeros_like(rhs)
            for neighbor, edge in ((prev[jj], prev[jj]), (nxt[jj], jj)):
                keep = neighbor >= 0
                ew = w[:, edge[keep]]
                rhs[:, keep] += 0.4 * ew * x[:, neighbor[keep]]
                degree[:, keep] += ew
            if len(u):
                raw = np.exp(-np.abs(r[u, lo:hi].astype(np.float64)-r[v, lo:hi]) / 0.35)
                raw *= base[:, None]
                raw *= C[u, lo:hi] & C[v, lo:hi]
                ds = np.zeros_like(rhs)
                np.add.at(ds, u, raw)
                np.add.at(ds, v, raw)
                raw /= np.maximum(1, np.maximum(ds[u], ds[v]))
                del ds
                np.add.at(degree, u, raw)
                np.add.at(degree, v, raw)
                np.add.at(rhs, u, 0.4 * raw * x[v, lo:hi])
                np.add.at(rhs, v, 0.4 * raw * x[u, lo:hi])
            rhs /= 1 + 0.4 * degree
            rhs[~C[:, lo:hi]] = 0
            out[:, lo:hi] = rhs
        x, out = out, x
    changed = 0
    total = 0.0
    eligible = int(C.sum())
    for lo in range(0, b, width):
        diff = np.abs(x[:, lo:lo+width].astype(np.float64)-r[:, lo:lo+width])
        changed += np.count_nonzero(diff)
        total += diff.sum(dtype=np.float64)
    diagnostic(2, eligible, eligible, changed, threshold=0, change=total/max(1, eligible))
    return x


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--input', required=True)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    a = load_inputs(args.input)
    L, C, cardinality, pos = aggregate_bins(a)
    # Release dense inputs before all bin-reference and graph operations.
    del a['counts'], a['count_mask']
    r = reference_bins(L, C, a['reference_mask'], cardinality)
    del cardinality, L
    spatial = build_spatial(a, pos)
    del a['image_rgb']
    x = solve_bins(r, C, a, spatial)
    np.savez_compressed(args.output, relative_cna=x, callable_mask=C)


if __name__ == '__main__':
    main()
