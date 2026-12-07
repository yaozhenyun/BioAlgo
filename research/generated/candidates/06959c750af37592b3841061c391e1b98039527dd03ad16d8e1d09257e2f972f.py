import os
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['OPENBLAS_NUM_THREADS'] = '2'
os.environ['MKL_NUM_THREADS'] = '2'
import argparse
import json
import math
import tempfile
import numpy as np
from scipy.spatial import cKDTree
from scipy.linalg import expm
from scipy.special import logsumexp, expit

TILE = 262144


def mad(a):
    m = np.median(a)
    return 1.4826 * np.median(np.abs(a-m))


def diagnostic(stage, mechanism_id, **values):
    print('[bioalgo-diagnostic] ' + json.dumps(dict(stage=stage, mechanism_id=mechanism_id, **values), allow_nan=False), flush=True)


class Workspace:
    def __init__(self, use_disk):
        self.tmp = tempfile.TemporaryDirectory() if use_disk else None
        self.counter = 0
    def zeros(self, shape, dtype):
        if self.tmp is None or not all(shape):
            return np.zeros(shape, dtype=dtype)
        p = os.path.join(self.tmp.name, str(self.counter))
        self.counter += 1
        a = np.memmap(p, mode='w+', shape=shape, dtype=dtype)
        a[:] = 0
        return a


def axis(a, name, length):
    v = np.asarray(a[name])
    if v.ndim != 1 or len(v) != length:
        raise ValueError('invalid axis ' + name)
    return v


def compute_rates(counts, mask, valid, A, D, rows, genes):
    g = len(genes)
    total = np.zeros(g, np.float64)
    support = np.zeros(g, np.int64)
    if not g:
        return total, support
    block = max(1, TILE // g)
    for lo in range(0, len(rows), block):
        rr = rows[lo:lo+block]
        rr = rr[valid[rr]]
        if not len(rr):
            continue
        m = mask[np.ix_(rr, genes)]
        c = counts[np.ix_(rr, genes)].astype(np.float64)
        c *= m
        c *= (A[rr] / D[rr])[:, None]
        total += c.sum(axis=0, dtype=np.float64)
        support += m.sum(axis=0, dtype=np.int64)
    return total, support


def solve_genomic(x, w, C, order, chrom, out):
    S, B = x.shape
    for i in range(S):
        pos = 0
        while pos < B:
            b = order[pos]
            if not C[i, b]:
                pos += 1
                continue
            end = pos+1
            while end < B and chrom[order[end]] == chrom[b] and C[i, order[end]]:
                end += 1
            ix = order[pos:end]
            if end-pos == 1:
                out[i, b] = x[i, b]
            else:
                xv = np.asarray(x[i, ix], np.float64)
                ww = np.asarray(w[i, ix], np.float64)
                e = 2.0*(0.05+0.95*np.exp(-np.abs(np.diff(xv))/0.5))
                diag = ww.copy()
                diag[:-1] += e
                diag[1:] += e
                rhs = ww*xv
                for j in range(1, len(ix)):
                    t = e[j-1]/diag[j-1]
                    diag[j] -= t*e[j-1]
                    rhs[j] += t*rhs[j-1]
                rhs[-1] /= diag[-1]
                for j in range(len(ix)-2, -1, -1):
                    rhs[j] = (rhs[j]+e[j]*rhs[j+1])/diag[j]
                out[i, ix] = rhs.astype(np.float32)
            pos = end


def solve_genomic_multiscale(counts, mask, mu, D, valid, genes_by_bin, x, C, R, order, chrom, out):
    """Final count-precision shrinkage; calibration's provisional solver is separate."""
    S, B = x.shape
    exposure = np.zeros(S, np.float64)
    for genes in genes_by_bin:
        step = max(1, TILE // len(genes))
        for lo in range(0, S, step):
            hi = min(S, lo + step)
            m = mask[lo:hi, :][:, genes]
            exposure[lo:hi] += np.sum(m * mu[genes], axis=1, dtype=np.float64)
    rho = np.full(S, np.nan, np.float64)
    good = valid & np.isfinite(exposure) & (exposure > 0) & np.isfinite(D) & (D > 0)
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        rho[good] = D[good] / exposure[good]
    tau2 = np.full(B, 0.35**2, np.float64)
    log2sq = math.log(2.0)**2
    # Use only valid raw variances, not substituted values, to estimate tau2.
    for b, genes in enumerate(genes_by_bin):
        ids = np.flatnonzero(R & C[:, b])
        if len(ids) < 3:
            continue
        vals = np.empty(len(ids), np.float64)
        variances = np.empty(len(ids), np.float64)
        used = 0
        step = max(1, TILE // len(genes))
        for lo in range(0, len(ids), step):
            rr = ids[lo:lo + step]
            m = mask[np.ix_(rr, genes)]
            c = counts[np.ix_(rr, genes)]
            y = np.sum(np.where(m, c, 0), axis=1, dtype=np.float64)
            q = rho[rr] * np.sum(m * mu[genes], axis=1, dtype=np.float64)
            with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
                v = (1.0 / (y + 0.5) + 1.0 / (q + 0.5)) / log2sq
            xv = np.asarray(x[rr, b], np.float64)
            ok = np.isfinite(rho[rr]) & (rho[rr] > 0) & np.isfinite(y) & (y >= 0) & np.isfinite(q) & (q > 0) & np.isfinite(v) & (v > 0) & np.isfinite(xv)
            n_ok = int(np.count_nonzero(ok))
            vals[used:used+n_ok] = xv[ok]
            variances[used:used+n_ok] = v[ok]
            used += n_ok
        if used >= 3:
            dispersion = mad(vals[:used])
            tau2[b] = max(0.0, dispersion * dispersion - float(np.median(variances[:used])))
    if not np.all(np.isfinite(tau2)):
        raise ValueError('nonfinite reference dispersion')
    eligible = raw_valid = roots = roots_kept = contrasts = contrasts_kept = 0
    for i in range(S):
        if not np.any(C[i]):
            continue
        # Keep only row-length bin scratch. Consecutive bin groups are bounded tiles.
        p = np.empty(B, np.float64)
        for first in range(0, B, 4096):
            last = min(B, first + 4096)
            groups = genes_by_bin[first:last]
            lens = np.fromiter((len(g) for g in groups), dtype=np.int64, count=len(groups))
            offsets = np.empty(len(groups), np.int64)
            offsets[0] = 0
            if len(groups) > 1:
                offsets[1:] = np.cumsum(lens[:-1])
            gg = np.concatenate(groups)
            m = mask[i, gg]
            y = np.add.reduceat(np.where(m, counts[i, gg], 0).astype(np.float64), offsets)
            q = rho[i] * np.add.reduceat(m * mu[gg], offsets)
            with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
                v = (1.0 / (y + 0.5) + 1.0 / (q + 0.5)) / log2sq
            ok = np.isfinite(rho[i]) & (rho[i] > 0) & np.isfinite(y) & (y >= 0) & np.isfinite(q) & (q > 0) & np.isfinite(v) & (v > 0)
            called = C[i, first:last]
            eligible += int(np.count_nonzero(called))
            raw_valid += int(np.count_nonzero(called & ok))
            vv = np.where(ok, v, 0.35**2)
            p[first:last] = 1.0 / np.maximum(vv + tau2[first:last], 0.05**2)
        if not np.all(np.isfinite(p)) or np.any(p <= 0):
            raise ValueError('nonfinite genomic precision')
        pos = 0
        while pos < B:
            b = order[pos]
            if not C[i, b]:
                pos += 1
                continue
            end = pos + 1
            while end < B and chrom[order[end]] == chrom[b] and C[i, order[end]]:
                end += 1
            ix = order[pos:end]
            L = len(ix)
            pp = p[ix]
            xx = np.asarray(x[i, ix], np.float64)
            pref_p = np.empty(L + 1, np.float64)
            pref_px = np.empty(L + 1, np.float64)
            pref_p[0] = pref_px[0] = 0.0
            np.cumsum(pp, out=pref_p[1:])
            np.cumsum(pp * xx, out=pref_px[1:])
            P = pref_p[L]
            mean = pref_px[L] / P
            threshold2 = 2.0 * math.log(max(2, L))
            roots += 1
            root = mean * max(0.0, 1.0 - threshold2 / P / (mean * mean)) if mean != 0 else 0.0
            roots_kept += int(root != 0.0)
            stack = [(0, L, root)]
            while stack:
                left, right, reconstructed = stack.pop()
                if right - left == 1:
                    out[i, ix[left]] = reconstructed
                    continue
                mid = (left + right) // 2
                pl = pref_p[mid] - pref_p[left]
                pr = pref_p[right] - pref_p[mid]
                if not (np.isfinite(pl) and np.isfinite(pr) and pl > 0 and pr > 0):
                    raise ValueError('invalid interval precision')
                ml = (pref_px[mid] - pref_px[left]) / pl
                mr = (pref_px[right] - pref_px[mid]) / pr
                d = ml - mr
                variance = 1.0 / pl + 1.0 / pr
                dhat = d * max(0.0, 1.0 - threshold2 * variance / (d * d)) if d != 0 else 0.0
                contrasts += 1
                contrasts_kept += int(dhat != 0.0)
                parent = pl + pr
                stack.append((mid, right, reconstructed - pl / parent * dhat))
                stack.append((left, mid, reconstructed + pr / parent * dhat))
            pos = end
    diagnostic('branch_coverage', 1, selected=raw_valid, eligible=eligible)
    print('[multiscale-detail] ' + json.dumps(dict(callable_cells=eligible, valid_raw_variance=raw_valid, fallback_cells=eligible-raw_valid, empty_callable=int(eligible == 0), roots_tested=roots, roots_retained=roots_kept, empty_roots=int(roots == 0), contrasts_tested=contrasts, contrasts_retained=contrasts_kept, empty_contrasts=int(contrasts == 0)), allow_nan=False), flush=True)


def aggregate(counts, mask, mu, A, D, valid, genes_by_bin, n, C, x, w, refs=None):
    S, B = n.shape
    exposure = np.zeros(S, np.float64)
    # Lexicographic order within each bin makes reductions invariant to input gene order.
    for genes in genes_by_bin:
        if not len(genes):
            continue
        step = max(1, TILE//len(genes))
        for lo in range(0, S, step):
            hi = min(S, lo+step)
            m = mask[lo:hi, :][:, genes]
            exposure[lo:hi] += np.sum(m*mu[genes], axis=1, dtype=np.float64)
    scale = np.zeros(S, np.float64)
    scale[valid] = D[valid]/exposure[valid]
    centers = np.zeros(B, np.float64)
    sigma = np.full(B, 0.35, np.float64)
    support = np.zeros(B, np.int64)
    for b, genes in enumerate(genes_by_bin):
        if not len(genes):
            continue
        step = max(1, TILE//len(genes))
        for lo in range(0, S, step):
            hi = min(S, lo+step)
            m = mask[lo:hi, :][:, genes]
            c = counts[lo:hi, :][:, genes].astype(np.float64)
            c *= m
            nb = m.sum(axis=1)
            y = c.sum(axis=1, dtype=np.float64)
            e = scale[lo:hi]*np.sum(m*mu[genes], axis=1, dtype=np.float64)
            cb = valid[lo:hi] & (nb > 0)
            n[lo:hi, b] = nb
            C[lo:hi, b] = cb
            r = np.log2((y+0.5)/(e+0.5))
            v = (1/(y+0.5)+1/(e+0.5))/(math.log(2)**2)
            x[lo:hi, b] = np.where(cb, r, 0)
            w[lo:hi, b] = np.where(cb, v, 0)
        if refs is not None:
            ids = np.flatnonzero(refs & C[:, b])
            support[b] = len(ids)
            if len(ids):
                vals = np.asarray(x[ids, b], np.float64)
                centers[b] = np.median(vals)
                if len(ids) >= 3:
                    sigma[b] = max(0.10, mad(vals))
        for lo in range(0, S, max(1, TILE)):
            hi = min(S, lo+TILE)
            cb = C[lo:hi, b]
            r = np.asarray(x[lo:hi, b], np.float64)
            v = np.asarray(w[lo:hi, b], np.float64)
            weight = np.clip((n[lo:hi, b].astype(np.float64)/len(genes))/(v+sigma[b]**2), 0.05, 20)
            x[lo:hi, b] = np.where(cb, r-centers[b], 0)
            w[lo:hi, b] = np.where(cb, weight, 0)
    return centers, sigma, support


def calibration(counts, mask, A, D, valid, supplied, genes_by_bin, gene_order, order, chrom, n, C, x, w, z0):
    S, G = counts.shape
    nu = np.ones(G, np.float64)
    # Fixed bounded gene tiles, independent of input column order.
    for lo in range(0, G, 128):
        genes = gene_order[lo:lo+128]
        total, k = compute_rates(counts, mask, valid, A, D, np.arange(S), genes)
        nu[genes] = np.where(k > 0, np.maximum(.001, total/np.maximum(k, 1)), 1.)
    supplied_mode = supplied.any()
    R0 = supplied & valid
    provisional = nu.copy()
    if supplied_mode and R0.any():
        rows = np.flatnonzero(R0)
        for lo in range(0, G, 128):
            genes = gene_order[lo:lo+128]
            total, k = compute_rates(counts, mask, valid, A, D, rows, genes)
            provisional[genes] = np.where(k > 0, np.maximum(.001, total/np.maximum(k, 1)), nu[genes])
    aggregate(counts, mask, provisional, A, D, valid, genes_by_bin, n, C, x, w)
    solve_genomic(x, w, C, order, chrom, z0)
    callable_count = np.sum(C, axis=1)
    changed_count = np.zeros(S, np.int64)
    for lo in range(0, S, max(1, TILE//max(1, x.shape[1]))):
        hi = min(S, lo+max(1, TILE//max(1, x.shape[1])))
        changed_count[lo:hi] = np.sum(C[lo:hi] & (np.abs(z0[lo:hi]) > .25), axis=1)
    frac = np.full(S, np.nan)
    np.divide(changed_count, callable_count, out=frac, where=callable_count>0)
    R = np.zeros(S, bool)
    if supplied_mode:
        ids = np.flatnonzero(R0 & (callable_count > 0))
        if len(ids):
            threshold = max(.10, float(np.median(frac[ids])+3*mad(frac[ids])))
            R[ids] = frac[ids] <= threshold
    else:
        proposed = valid & (callable_count >= math.ceil(.8*x.shape[1])) & (frac <= .05)
        if proposed.sum() >= 3 and np.sum(valid & (frac > .20)) >= max(3, math.ceil(.05*valid.sum())):
            R = proposed
    mu = nu.copy()
    k = np.zeros(G, np.int64)
    rows = np.flatnonzero(R)
    if len(rows):
        for lo in range(0, G, 128):
            genes = gene_order[lo:lo+128]
            total, kk = compute_rates(counts, mask, valid, A, D, rows, genes)
            k[genes] = kk
            mu[genes] = np.where(kk > 0, np.maximum(.001, total/np.maximum(kk, 1)), nu[genes])
    c, sigma, support = aggregate(counts, mask, mu, A, D, valid, genes_by_bin, n, C, x, w, R)
    return R, mu, k, c, sigma, support


def image_features(data, valid, sections, S):
    f = np.zeros((S, 7), np.float64)
    eligible = np.zeros(S, bool)
    available = bool(np.asarray(data['image_available']).item()) if 'image_available' in data else False
    if not available:
        return f, eligible
    image = np.asarray(data['image_rgb'])
    if image.ndim != 3 or image.shape[2] != 3 or image.shape[0] == 0 or image.shape[1] == 0:
        return f, eligible
    coords = np.asarray(data['image_coordinates'], dtype=np.float64)
    imask = axis(data, 'image_mask', S).astype(bool)
    if coords.shape != (S, 2):
        raise ValueError('invalid image coordinates')
    H, W = image.shape[:2]
    for i in np.flatnonzero(imask & valid):
        xx, yy = coords[i]
        if not (np.isfinite(xx) and np.isfinite(yy) and 0 <= xx < W and 0 <= yy < H):
            continue
        x, y = int(math.floor(xx+.5)), int(math.floor(yy+.5))
        patch = image[max(0,y-8):min(H,y+9), max(0,x-8):min(W,x+9)]
        if patch.shape[0]*patch.shape[1] < 16:
            continue
        rgb = patch.astype(np.float64).reshape(-1, 3)
        od = -np.log((rgb+1)/256.)
        f[i, :3] = od.mean(axis=0)
        f[i, 3:6] = od.std(axis=0)
        f[i, 6] = np.mean(rgb.mean(axis=1)/255 < .5)
        eligible[i] = True
    for sec in np.unique(sections):
        ids = np.flatnonzero((sections == sec) & eligible)
        if len(ids) < 2:
            f[ids] = 0
        else:
            for j in range(7):
                vals = f[ids, j]
                f[ids, j] = (vals-np.median(vals))/max(.05, mad(vals))
    return f, eligible


def spatial(data, valid, sections, spots, C, z0, z, disk):
    S, B = C.shape
    z[:] = z0
    if 'coordinates' not in data:
        diagnostic('intervention', 1, selected=0, eligible=int(C.sum()), changed=0, statistic_min=0., statistic_median=0., statistic_max=0., threshold=.5, mean_absolute_change=0.)
        return
    coords = np.asarray(data['coordinates'], np.float64)
    if coords.shape != (S, 2):
        raise ValueError('invalid coordinates')
    spatial_valid = axis(data, 'spatial_valid_mask', S).astype(bool) if 'spatial_valid_mask' in data else np.ones(S, bool)
    good = valid & spatial_valid & np.isfinite(coords).all(axis=1)
    feats, image_ok = image_features(data, valid, sections, S)
    counts = C.sum(axis=1)
    eligible = int(C.sum())
    selected = changed = 0
    totalchange = 0.
    dmin, dmax, dsum, dn = float('inf'), 0., 0., 0
    edge_distances = []
    for sec in np.unique(sections):
        ids = np.flatnonzero(good & (sections == sec))
        if len(ids) < 2:
            continue
        tree = None if disk else cKDTree(coords[ids])
        for i in ids:
            if tree is None:
                candidates = ids
            else:
                distances, _ = tree.query(coords[i], k=min(9, len(ids)), eps=0)
                cutoff = float(np.atleast_1d(distances)[-1])
                candidates = ids[np.asarray(tree.query_ball_point(coords[i], np.nextafter(cutoff, np.inf), eps=0), dtype=np.int64)]
            candidates = candidates[candidates != i]
            if not len(candidates):
                continue
            distances = np.sqrt(np.sum((coords[candidates]-coords[i])**2, axis=1))
            rank = sorted(range(len(candidates)), key=lambda j:(float(distances[j]), spots[candidates[j]]))[:8]
            js = candidates[rank]
            ds = distances[rank]
            positive = ds[ds > 0]
            h = float(np.median(positive)) if len(positive) else 1.
            neighbor_ids, weights = [], []
            for j, pd in zip(js, ds):
                common = C[i] & C[j]
                if common.sum() < max(1, math.ceil(.2*min(counts[i], counts[j]))):
                    continue
                d = float(np.median(np.abs(z0[i, common].astype(np.float64)-z0[j, common])))
                if d > .5:
                    continue
                morphology = 1.
                if image_ok[i] and image_ok[j]:
                    morphology = .1+.9*math.exp(-float(np.sum((feats[i]-feats[j])**2))/14.)
                weight = (.1+.9*math.exp(-(float(pd)/h)**2))*(.1+.9*math.exp(-d/.25))*morphology
                neighbor_ids.append(j)
                weights.append(weight)
                dmin = min(dmin, d); dmax = max(dmax, d); dsum += d; dn += 1
                edge_distances.append(d)
            if not neighbor_ids:
                continue
            numer = np.zeros(B, np.float64)
            denom = np.zeros(B, np.float64)
            for j, a in zip(neighbor_ids, weights):
                cm = C[j]
                numer[cm] += a*z0[j, cm]
                denom[cm] += a
            use = C[i] & (denom > 0)
            old = np.asarray(z0[i, use], np.float64)
            new = .75*old+.25*numer[use]/denom[use]
            z[i, use] = new
            diff = np.abs(np.asarray(z[i, use], np.float64)-old)
            selected += int(use.sum()); changed += int(np.count_nonzero(diff)); totalchange += float(diff.sum())
    diagnostic('intervention', 1, selected=selected, eligible=eligible, changed=changed, statistic_min=float(dmin if dn else 0), statistic_median=float(np.median(edge_distances) if dn else 0), statistic_max=float(dmax if dn else 0), threshold=.5, mean_absolute_change=float(totalchange/selected if selected else 0))


def distance(i, p, pm, z, C, w, sketch):
    use = C[i, sketch] & pm
    if np.sum(use) < max(1, math.ceil(.25*len(sketch))):
        return float('inf')
    zz = z[i, sketch[use]].astype(np.float64)
    ww = w[i, sketch[use]].astype(np.float64)
    return float(np.sqrt(np.sum(ww*(zz-p[use])**2)/np.sum(ww)))


def clones(z, C, w, R, order, chrom, spots):
    S, B = z.shape
    labels = np.full(S, -1, np.int32)
    if not B:
        return labels
    n = C.sum(axis=1)
    f = np.zeros(S, np.float64)
    for i in range(S):
        if n[i]:
            f[i] = np.sum(C[i] & (np.abs(z[i]) > .25))/n[i]
    T = []
    for i in range(S):
        if R[i] or n[i] < math.ceil(.5*B) or f[i] < .10:
            continue
        for j in range(B-2):
            a, b, c = order[j:j+3]
            if chrom[a] == chrom[b] == chrom[c] and C[i,a] and C[i,b] and C[i,c] and ((z[i,a]>.25 and z[i,b]>.25 and z[i,c]>.25) or (z[i,a]<-.25 and z[i,b]<-.25 and z[i,c]<-.25)):
                T.append(i); break
    if len(T) < 3:
        return labels
    J = min(128, B)
    sketch = order[np.floor((np.arange(J)+.5)*B/J).astype(int)]
    cap = min(12, len(T)//3)
    seeds = [min(T, key=lambda i:(-f[i], spots[i]))]
    while len(seeds) < cap:
        best = None; bestd = -.0
        for i in T:
            if i in seeds:
                continue
            d = min(distance(i, z[s, sketch], C[s, sketch], z, C, w, sketch) for s in seeds)
            if np.isfinite(d) and (best is None or d > bestd or (d == bestd and spots[i] < spots[best])):
                best, bestd = i, d
        if best is None or bestd <= .30:
            break
        seeds.append(best)
    ps = np.asarray(z[np.ix_(seeds, sketch)], np.float64).copy()
    pm = np.asarray(C[np.ix_(seeds, sketch)], bool).copy()
    for _ in range(10):
        assign = []
        for i in T:
            ds = [distance(i, ps[j], pm[j], z, C, w, sketch) for j in range(len(ps))]
            j = int(np.argmin(ds))
            assign.append(j if np.isfinite(ds[j]) else -1)
        keep = [j for j in range(len(ps)) if j in assign]
        newp = []; newm = []
        for j in keep:
            members = [i for i, a in zip(T, assign) if a == j]
            den = np.zeros(J, np.float64)
            num = np.zeros(J, np.float64)
            for i in members:
                ww = np.asarray(w[i, sketch], np.float64)*C[i, sketch]
                den += ww
                num += ww*z[i, sketch]
            newp.append(np.divide(num, den, out=np.zeros(J), where=den>0))
            newm.append(den>0)
        ps = np.asarray(newp); pm = np.asarray(newm)
        if not len(ps):
            return labels
    groups = [[] for _ in range(len(ps))]
    for i in T:
        ds = np.array([distance(i, ps[j], pm[j], z, C, w, sketch) for j in range(len(ps))])
        idx = np.argsort(ds, kind='stable')
        first = ds[idx[0]]
        second = ds[idx[1]] if len(ds)>1 else np.inf
        if np.isfinite(first) and first <= .35 and second-first >= .05:
            groups[idx[0]].append(i)
    k = 0
    for group in groups:
        if len(group) >= 3:
            labels[group] = k; k += 1
    return labels


def history(labels, x, w, C, R, sigma, refsupport, k_gene, genes_by_bin, order):
    K = int(labels.max())+1 if len(labels) and labels.max()>=0 else 0
    out = np.full(K, np.nan, np.float64)
    if R.sum() < 3:
        return out
    Q = np.zeros((13,13), np.float64)
    for c in range(13):
        if c > 0: Q[c,c-1] = .5
        if c < 12: Q[c,c+1] = .5
        Q[c,c] = -Q[c].sum()
    W = np.zeros((13,13), np.float64)
    for c in range(13): W[c,min(2*c,12)] = 1.
    priors = []
    for H in (0,1):
        row = []
        for lam in (0., .5, 1.5, 3.):
            e = np.zeros(13); e[2] = 1.
            if H == 0:
                pi = e@expm(lam*Q)
            else:
                pi = e@expm(lam*Q/2)@W@expm(lam*Q/2)
            row.append(np.maximum(pi, 0))
        priors.append(row)
    gene_support = np.array([np.sum(k_gene[g]>=3) >= math.ceil(len(g)/2) for g in genes_by_bin])
    for clone in range(K):
        ids = np.flatnonzero(labels == clone)
        if len(ids) < 5:
            continue
        u = np.zeros(len(order), np.float64); var = np.zeros(len(order), np.float64)
        elig = np.zeros(len(order), bool)
        for b in order:
            if refsupport[b] < 3 or not gene_support[b]:
                continue
            ii = ids[C[ids,b]]
            if len(ii) < math.ceil(len(ids)/2):
                continue
            ww = np.asarray(w[ii,b], np.float64); xx = np.asarray(x[ii,b], np.float64)
            den = ww.sum()
            if den <= 0: continue
            u[b] = np.sum(ww*xx)/den
            var[b] = .15**2+sigma[b]**2+np.sum(ww*(xx-u[b])**2)/den/len(ii)
            elig[b] = True
        eb = order[elig[order]]
        if len(eb) < 8: continue
        L = min(64, len(eb))
        bins = eb[np.floor((np.arange(L)+.5)*len(eb)/L).astype(int)]
        ll = [[], []]; bestfit = float('inf')
        for H in (0,1):
            for pi in priors[H]:
                a = np.sum(pi*np.arange(13))
                base = np.log2((np.arange(13)+.05)/(a+.05))
                logpi = np.full(13, -np.inf)
                logpi[pi>0] = np.log(pi[pi>0])
                for delta in np.arange(-4,5)*.125:
                    means = base-delta
                    residual = (u[bins,None]-means[None,:])**2/var[bins,None]
                    mix = logpi[None,:]-.5*(np.log(2*np.pi*var[bins,None])+residual)
                    ll[H].append(min(12,L)/L*np.sum(logsumexp(mix, axis=1)))
                    bestfit = min(bestfit, float(np.mean(np.min(residual[:,pi>=1e-6], axis=1))))
        if bestfit <= 4:
            out[clone] = expit((logsumexp(ll[1])-logsumexp(ll[0]))/3.)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True); parser.add_argument('--output', required=True)
    args = parser.parse_args()
    with np.load(args.input, allow_pickle=False) as data:
        counts = np.asarray(data['counts']); mask = np.asarray(data['count_mask'])
        if counts.ndim != 2 or mask.shape != counts.shape or mask.dtype != np.bool_ or not np.issubdtype(counts.dtype, np.integer):
            raise ValueError('invalid counts or count_mask')
        S, G = counts.shape
        spots = axis(data, 'spot_ids', S); sections = axis(data, 'section_ids', S)
        genes = axis(data, 'gene_ids', G)
        axis(data, 'chromosomes', G); axis(data, 'starts', G); axis(data, 'ends', G)
        mapping = axis(data, 'gene_to_bin', G)
        binids = np.asarray(data['bin_ids']); B = len(binids)
        chrom = axis(data, 'bin_chromosomes', B); starts = axis(data, 'bin_starts', B); ends = axis(data, 'bin_ends', B)
        ng = axis(data, 'bin_gene_counts', B)
        if not np.issubdtype(mapping.dtype, np.integer) or np.any(mapping < 0) or np.any(mapping >= B):
            raise ValueError('invalid gene_to_bin')
        if len(np.unique(genes)) != G or len(np.unique(spots)) != S or len(np.unique(binids)) != B:
            raise ValueError('IDs must be unique')
        if not np.array_equal(np.bincount(mapping.astype(np.int64), minlength=B), ng) or np.any(ng <= 0) or np.any(ng > 25):
            raise ValueError('invalid bin counts')
        order = np.array(sorted(range(B), key=lambda b:(chrom[b], starts[b], ends[b], binids[b])), np.int64)
        gene_order = np.argsort(genes, kind='stable')
        genes_by_bin = [gene_order[mapping[gene_order] == b] for b in range(B)]
        supplied = axis(data, 'reference_mask', S).astype(bool) if 'reference_mask' in data else np.zeros(S, bool)
        A = np.zeros(S, np.int64); D = np.zeros(S, np.float64)
        # Count reductions use a stable gene order and bounded two-dimensional tiles.
        for lo in range(0, G, 128):
            gg = gene_order[lo:lo+128]
            step = max(1, TILE//len(gg))
            for start in range(0, S, step):
                stop = min(S, start+step)
                m = mask[start:stop, :][:, gg]
                cc = counts[start:stop, :][:, gg]
                if np.any(cc[m] < 0): raise ValueError('negative observed count')
                A[start:stop] += m.sum(axis=1, dtype=np.int64)
                D[start:stop] += np.sum(np.where(m, cc, 0), axis=1, dtype=np.float64)
        valid = (A>0) & (D>0)
        # Include resident archive arrays, axes, image and conservative working estimate.
        axes_bytes = sum(np.asarray(data[name]).nbytes for name in ('spot_ids','section_ids','gene_ids','chromosomes','starts','ends','gene_to_bin','bin_ids','bin_chromosomes','bin_starts','bin_ends','bin_gene_counts') if name in data)
        image_bytes = np.asarray(data['image_rgb']).nbytes if 'image_rgb' in data else 0
        estimate = counts.nbytes+mask.nbytes+18*S*B+8*B+24*(S//3)*B+128*S+32*G+32*TILE+64*1024**2+axes_bytes+image_bytes
        limit = 16*1024**3 if S*G > 80000000 else 6*1024**3
        disk = estimate > .7*limit
        ws = Workspace(disk)
        n = ws.zeros((S,B), np.uint8); C = ws.zeros((S,B), np.bool_)
        x = ws.zeros((S,B), np.float32); w = ws.zeros((S,B), np.float32)
        z0 = ws.zeros((S,B), np.float32); z = ws.zeros((S,B), np.float32)
        if S and B:
            R, mu, k, center, sigma, refsupport = calibration(counts, mask, A, D, valid, supplied, genes_by_bin, gene_order, order, chrom, n, C, x, w, z0)
            solve_genomic_multiscale(counts, mask, mu, D, valid, genes_by_bin, x, C, R, order, chrom, z0)
            genomic_rows = []
            genomic_eligible = genomic_changed = 0
            genomic_sum = 0.0
            for i in range(S):
                use = C[i]
                if np.any(use):
                    diff = np.abs(np.asarray(z0[i, use], np.float64)-np.asarray(x[i, use], np.float64))
                    genomic_eligible += len(diff)
                    genomic_changed += int(np.count_nonzero(diff > 0.01))
                    genomic_sum += float(diff.sum())
                    genomic_rows.append(float(diff.mean()))
            diagnostic('intervention', 0, selected=genomic_eligible, eligible=genomic_eligible, changed=genomic_changed, statistic_min=float(min(genomic_rows) if genomic_rows else 0), statistic_median=float(np.median(genomic_rows) if genomic_rows else 0), statistic_max=float(max(genomic_rows) if genomic_rows else 0), threshold=0.01, mean_absolute_change=float(genomic_sum/genomic_eligible if genomic_eligible else 0))
            spatial(data, valid, sections, spots, C, z0, z, disk)
            labels = clones(z, C, w, R, order, chrom, spots)
            scores = history(labels, x, w, C, R, sigma, refsupport, k, genes_by_bin, order)
        else:
            R = np.zeros(S, bool); labels = np.full(S, -1, np.int32); scores = np.empty(0, np.float64)
        np.savez_compressed(args.output, relative_cna=z, callable_mask=C, clone_labels=labels, wgd_clone_ids=np.arange(len(scores),dtype=np.int32), wgd_score=scores, normal_reference_mask=R)


if __name__ == '__main__':
    main()
