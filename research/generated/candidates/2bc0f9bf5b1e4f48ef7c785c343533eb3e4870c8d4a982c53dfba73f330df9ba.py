import argparse
import json
import os
import tempfile

import numpy as np
from scipy.linalg import expm
from scipy.special import logsumexp, expit
from scipy.spatial import cKDTree


# Accounting excludes the final accounting record itself.
_diagnostic_calls = 0
_diagnostic_converted_calls = 0
_diagnostic_converted_scalars = 0


def diagnostic(stage, mechanism_id, **fields):
    global _diagnostic_calls, _diagnostic_converted_calls, _diagnostic_converted_scalars
    converted = 0

    def scalar_default(value):
        nonlocal converted
        if isinstance(value, np.generic):
            result = value.item()
            if isinstance(result, np.generic):
                raise TypeError('NumPy scalar item() did not produce a supported Python value')
            converted += 1
            return result
        raise TypeError('Object of type ' + type(value).__name__ + ' is not JSON serializable')

    payload = dict(stage=stage, mechanism_id=mechanism_id, **fields)
    encoded = json.dumps(payload, allow_nan=False, default=scalar_default)
    _diagnostic_calls += 1
    _diagnostic_converted_calls += int(converted > 0)
    _diagnostic_converted_scalars += converted
    print('[bioalgo-diagnostic] ' + encoded, flush=True)


def diagnostic_accounting():
    # One singleton run-level statistic: the total number of converted scalars.
    total = int(_diagnostic_converted_scalars)
    report = dict(stage='intervention', mechanism_id=2,
                  selected=int(_diagnostic_converted_calls),
                  eligible=int(_diagnostic_calls),
                  changed=int(_diagnostic_converted_calls),
                  statistic_min=total, statistic_median=total, statistic_max=total,
                  threshold=0)
    print('[bioalgo-diagnostic] ' + json.dumps(report, allow_nan=False), flush=True)


def checked_bool(x, shape, name):
    x = np.asarray(x)
    if x.shape != shape or x.dtype != np.bool_:
        raise ValueError(name + ' must be a boolean array of the specified shape')
    return x


def ids(x, n, name, unique=False):
    x = np.asarray(x)
    if x.shape != (n,) or x.dtype.kind not in 'USiuf':
        raise ValueError('invalid ' + name)
    if unique and len(np.unique(x)) != n:
        raise ValueError(name + ' must be unique')
    return x


def nbytes_limit():
    try:
        with open('/sys/fs/cgroup/memory.max') as f:
            t = f.read().strip()
        if t != 'max':
            return int(t)
    except (OSError, ValueError):
        pass
    try:
        with open('/sys/fs/cgroup/memory/memory.limit_in_bytes') as f:
            v = int(f.read())
        if v < (1 << 60):
            return v
    except (OSError, ValueError):
        pass
    return 6 * (1 << 30)


class Storage:
    def __init__(self, disk):
        self.dir = tempfile.TemporaryDirectory() if disk else None
        self.i = 0
    def array(self, shape, dtype, zero=True):
        if self.dir is None or np.prod(shape, dtype=np.int64) == 0:
            return np.zeros(shape, dtype) if zero else np.empty(shape, dtype)
        path = os.path.join(self.dir.name, str(self.i)); self.i += 1
        a = np.memmap(path, mode='w+', shape=shape, dtype=dtype)
        if zero:
            a[:] = 0
        return a


def gene_profile(x, mask, rows, ell, order):
    s, g = x.shape
    sums = np.zeros(g, np.float64)
    support = np.zeros(g, np.int64)
    # Fixed canonical per-gene reductions; chunks never exceed 2**20 entries.
    rowids = np.flatnonzero(rows)
    for j0 in range(0, g, 256):
        js = order[j0:j0 + 256]
        block_rows = max(1, (1 << 20) // max(1, len(js)))
        for r0 in range(0, len(rowids), block_rows):
            rr = rowids[r0:r0 + block_rows]
            mm = mask[np.ix_(rr, js)]
            vals = x[np.ix_(rr, js)].astype(np.float64)
            vals /= ell[rr, None]
            np.minimum(vals, 20.0, out=vals)
            vals *= mm
            sums[js] += vals.sum(axis=0, dtype=np.float64)
            support[js] += mm.sum(axis=0, dtype=np.int64)
    q = np.divide(sums, support, out=np.zeros(g), where=support > 0)
    return q, support


def depths(x, mask, order):
    s, g = x.shape
    depth = np.zeros(s, np.float64)
    assayed = np.zeros(s, np.int64)
    for j0 in range(0, g, 256):
        js = order[j0:j0 + 256]
        rs = max(1, (1 << 20) // max(1, len(js)))
        for r0 in range(0, s, rs):
            sl = slice(r0, min(s, r0 + rs))
            mm = mask[sl, :][:, js]
            xx = x[sl, :][:, js]
            depth[sl] += np.sum(xx, axis=1, where=mm, dtype=np.float64)
            assayed[sl] += np.sum(mm, axis=1, dtype=np.int64)
    positive = depth > 0
    ell = np.ones(s, np.float64)
    ell[positive] = depth[positive] / assayed[positive]
    return positive, ell


def bins_for(x, mask, q, ell, positive, groups, storage, need_tau=False, sigma2=None):
    s = len(ell); b = len(groups)
    r = storage.array((s, b), np.float32)
    c = storage.array((s, b), np.bool_)
    tau = storage.array((s, b), np.float32) if need_tau else None
    slab = max(1, min(s, (16 << 20) // max(1, b * 32)))
    for lo in range(0, s, slab):
        hi = min(s, lo + slab); nr = hi - lo
        ratios = np.zeros((nr, b), np.float64)
        valid = np.zeros((nr, b), bool)
        if need_tau:
            tv = np.zeros((nr, b), np.float64)
        for k, genes in enumerate(groups):
            if not len(genes):
                continue
            mm = mask[lo:hi, :][:, genes]
            xx = x[lo:hi, :][:, genes]
            n = mm.sum(axis=1)
            y = np.sum(xx, axis=1, where=mm, dtype=np.float64)
            expected = mm @ q[genes]
            v = positive[lo:hi] & (n > 0)
            valid[:, k] = v
            ratios[v, k] = np.log2((y[v] + 0.5) / (ell[lo:hi][v] * expected[v] + 0.5))
            if need_tau:
                tv[:, k] = sigma2[k] + 1.0 / (np.log(2.0)**2 * (y + 0.5))
        for i in range(nr):
            if valid[i].any():
                ratios[i, valid[i]] -= np.median(ratios[i, valid[i]])
        r[lo:hi] = ratios
        c[lo:hi] = valid
        if need_tau:
            tau[lo:hi] = tv
    return r, c, tau


def neighbor_mean(r, c, chrom, storage):
    s, b = c.shape
    h = storage.array((s, b), np.float32)
    for j in range(b):
        inds = [k for k in range(max(0, j-2), min(b, j+3)) if chrom[k] == chrom[j]]
        vals = np.asarray(r[:, inds], np.float64)
        present = np.asarray(c[:, inds], bool)
        den = present.sum(axis=1)
        v = np.divide((vals * present).sum(axis=1), den, out=np.zeros(s), where=den > 0)
        h[:, j] = np.where(c[:, j], v, 0)
    return h


def consensus_dist(h, c, rows):
    s, b = c.shape
    cons = np.zeros(b, np.float64); defined = np.zeros(b, bool)
    for j in range(b):
        rr = rows[c[rows, j]]
        if len(rr):
            cons[j] = np.median(h[rr, j]); defined[j] = True
    d = np.full(len(rows), np.nan)
    for i, row in enumerate(rows):
        valid = np.asarray(c[row]) & defined
        if valid.any():
            d[i] = np.sqrt(np.mean((np.asarray(h[row, valid], np.float64)-cons[valid])**2))
    return d


def calibrate(x, mask, positive, ell, order, groups, chrom, supplied, storage):
    s = len(positive); b = len(groups)
    q0, _ = gene_profile(x, mask, positive, ell, order)
    r0, c0, _ = bins_for(x, mask, q0, ell, positive, groups, storage)
    h = neighbor_mean(r0, c0, chrom, storage)
    energy = np.full(s, np.nan)
    for i in range(s):
        v = np.asarray(c0[i])
        if v.any():
            energy[i] = np.sqrt(np.mean(np.asarray(h[i, v], np.float64)**2))
    used = np.zeros(s, bool)
    if supplied.any():
        rr = np.flatnonzero(supplied & positive)
        if len(rr) >= 4:
            d = consensus_dist(h, c0, rr)
            finite = np.isfinite(d)
            if finite.any():
                med = np.median(d[finite]); mad = np.median(np.abs(d[finite] - med))
                rr = rr[finite & (d <= med + 3 * max(1.4826 * mad, 0.05))]
            else:
                rr = rr[:0]
        used[rr] = True
    else:
        candidates = np.flatnonzero(positive & (np.sum(c0, axis=1) >= int(np.ceil(0.6*b))) & (energy <= 0.15))
        contrast = np.count_nonzero(positive & (energy >= 0.30))
        if len(candidates) >= 5 and contrast >= 5:
            d = consensus_dist(h, c0, candidates)
            survivors = candidates[np.isfinite(d) & (d <= 0.15)]
            if len(survivors) >= 5:
                used[survivors] = True
    del h, r0, c0
    if used.any():
        q, e = gene_profile(x, mask, used, ell, order)
        q[e == 0] = q0[e == 0]
    else:
        q, e = q0, np.zeros(x.shape[1], np.int64)
    r, c, _ = bins_for(x, mask, q, ell, positive, groups, storage)
    sigma2 = np.full(b, 0.25**2, np.float64)
    nref = np.zeros(b, np.int64)
    for j in range(b):
        rr = used & c[:, j]
        nref[j] = np.count_nonzero(rr)
        if nref[j] >= 3:
            v = np.asarray(r[rr, j], np.float64); m = np.median(v)
            sigma2[j] = max(0.05**2, (1.4826*np.median(np.abs(v-m)))**2)
    diagnostic('baseline', 0, reference_count=int(used.sum()), genes=int(len(q)), median=float(np.median(q)) if len(q) else 0.0, mad=float(np.median(np.abs(q-np.median(q)))) if len(q) else 0.0, zero_genes=int(np.count_nonzero(q == 0)))
    return dict(used=used, q=q, e=e, sigma2=sigma2, nref=nref), r, c


def image_features(data, sections, s):
    feat = np.zeros((s, 6), np.float64); ok = np.zeros(s, bool)
    available = bool(np.asarray(data['image_available']).item()) if 'image_available' in data else False
    if not available:
        return feat, ok
    image = np.asarray(data['image_rgb'])
    xy = np.asarray(data['image_coordinates'], dtype=np.float64)
    im = checked_bool(data['image_mask'], (s,), 'image_mask')
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8 or xy.shape != (s, 2):
        raise ValueError('invalid image data')
    height, width = image.shape[:2]
    ok = im & np.isfinite(xy).all(axis=1) & (xy[:, 0] >= 0) & (xy[:, 0] <= width-1) & (xy[:, 1] >= 0) & (xy[:, 1] <= height-1)
    for i in np.flatnonzero(ok):
        x, y = np.floor(xy[i] + 0.5).astype(int)
        patch = image[max(0,y-8):min(height,y+9), max(0,x-8):min(width,x+9)].astype(np.float64)
        od = -np.log((patch + 1.0) / 256.0)
        feat[i, :3] = od.mean(axis=(0,1)); feat[i, 3:] = od.std(axis=(0,1))
    for sec in np.unique(sections):
        rr = np.flatnonzero(ok & (sections == sec))
        if len(rr):
            med = np.median(feat[rr], axis=0)
            mad = np.median(np.abs(feat[rr] - med), axis=0)
            feat[rr] = np.clip((feat[rr]-med)/np.maximum(1.4826*mad, 0.05), -5, 5)
    return feat, ok


def pooling(data, sections, spotids, positive, r, c, tau, storage):
    s, b = c.shape
    z = storage.array((s,b), np.float32); w = storage.array((s,b), np.float32)
    feat, image_ok = image_features(data, sections, s)
    coords = np.asarray(data['coordinates'], dtype=np.float64) if 'coordinates' in data else np.full((s,2), np.nan)
    if coords.shape != (s,2):
        raise ValueError('invalid coordinates')
    spatial_mask = checked_bool(data['spatial_valid_mask'], (s,), 'spatial_valid_mask') if 'spatial_valid_mask' in data else np.ones(s, bool)
    eligible = positive & np.any(c, axis=1) & spatial_mask & np.isfinite(coords).all(axis=1)
    links = [[] for _ in range(s)]
    selected = np.zeros(s, bool)
    for sec in np.unique(sections):
        rr = np.flatnonzero(eligible & (sections == sec))
        if len(rr) < 2:
            continue
        tree = cKDTree(coords[rr])
        for i in rr:
            count = min(6, len(rr)-1)
            distances, _ = tree.query(coords[i], k=min(len(rr), count+1), eps=0)
            radius = float(np.max(np.atleast_1d(distances)))
            near = rr[tree.query_ball_point(coords[i], np.nextafter(radius, np.inf), eps=0)]
            near = near[near != i]
            ds = np.linalg.norm(coords[near]-coords[i], axis=1)
            rank = np.lexsort((spotids[near], ds))[:count]
            near = near[rank]; ds = ds[rank]
            h = max(float(ds[-1]), 1e-12)
            for t, dist in zip(near, ds):
                shared = np.asarray(c[i]) & np.asarray(c[t])
                if shared.sum() < min(5,b) or b == 0:
                    continue
                dr = np.asarray(r[i, shared], np.float64)-np.asarray(r[t, shared], np.float64)
                base = np.exp(-float(dist)**2/(2*h*h)-float(np.mean(dr*dr))/(2*0.25**2))
                phi = 1.0
                if image_ok[i] and image_ok[t]:
                    phi = 0.1 + 0.9*np.exp(-np.sum((feat[i]-feat[t])**2)/12.0)
                    selected[i] = True
                links[i].append((int(t), float(base), float(base*phi)))
    changed = 0; delta_total = 0.0; statistics = []
    for i in range(s):
        own = np.asarray(r[i], np.float64)
        numerator = own.copy(); den = np.ones(b, np.float64)
        vnum = np.asarray(tau[i], np.float64).copy()
        plain_num = own.copy(); plain_den = np.ones(b, np.float64)
        for t, base, a in links[i]:
            valid = np.asarray(c[t], bool)
            numerator[valid] += 0.5*a*np.asarray(r[t, valid], np.float64)
            den[valid] += 0.5*a
            vnum[valid] += 0.25*a*a*np.asarray(tau[t, valid], np.float64)
            plain_num[valid] += 0.5*base*np.asarray(r[t, valid], np.float64)
            plain_den[valid] += 0.5*base
        zi = numerator/den
        z[i] = np.where(c[i], zi, 0)
        w[i] = np.where(c[i], 1/np.maximum(0.05**2, vnum/den**2), 0)
        if selected[i]:
            valid = np.asarray(c[i], bool)
            d = float(np.mean(np.abs(zi[valid]-plain_num[valid]/plain_den[valid])))
            statistics.append(d); delta_total += d
            changed += int(d > 0)
    diagnostic('intervention', 0, selected=int(selected.sum()), eligible=int(eligible.sum()), changed=changed, statistic_min=float(min(statistics)) if statistics else 0.0, statistic_median=float(np.median(statistics)) if statistics else 0.0, statistic_max=float(max(statistics)) if statistics else 0.0, threshold=0.0, mean_absolute_change=float(delta_total/len(statistics)) if statistics else 0.0)
    return z, w


def tv(z, w, c, chrom):
    s, b = c.shape
    # Each slab's live float64 state is bounded; missing bins decouple runs.
    slab = max(1, min(s, (32 << 20)//max(1, b*112)))
    tv_changed = 0; tv_eligible = 0; diffs = []
    for lo in range(0, s, slab):
        hi = min(s,lo+slab)
        valid = np.asarray(c[lo:hi], bool)
        zz = np.asarray(z[lo:hi], np.float64)
        ww = np.asarray(w[lo:hi], np.float64)
        edges = valid[:, :-1] & valid[:, 1:] & (chrom[:-1] == chrom[1:])[None, :]
        diag = ww + np.where(valid, 0.0001, 1.0)
        diag[:, :-1] += 4*edges; diag[:, 1:] += 4*edges
        upper = -4.0*edges
        inv = np.empty_like(diag); factor = np.zeros_like(upper)
        if b:
            inv[:,0] = 1/diag[:,0]
        for j in range(1,b):
            factor[:,j-1] = upper[:,j-1]*inv[:,j-1]
            inv[:,j] = 1/(diag[:,j]-factor[:,j-1]*upper[:,j-1])
        theta = zz.copy(); d = (zz[:,1:]-zz[:,:-1])*edges; u = np.zeros_like(d)
        for _ in range(40):
            du = (d-u)*edges
            rhs = ww*zz
            rhs[:,:-1] -= 4*du; rhs[:,1:] += 4*du
            for j in range(1,b):
                rhs[:,j] -= factor[:,j-1]*rhs[:,j-1]
            theta[:,-1:] = rhs[:,-1:]*inv[:,-1:]
            for j in range(b-2,-1,-1):
                theta[:,j] = (rhs[:,j]-upper[:,j]*theta[:,j+1])*inv[:,j]
            ft = (theta[:,1:]-theta[:,:-1])*edges
            a = ft+u
            d = np.sign(a)*np.maximum(np.abs(a)-0.5,0)*edges
            u += ft-d
        theta[~valid] = 0
        for k in range(hi-lo):
            if valid[k].any():
                val = float(np.mean(np.abs(theta[k,valid[k]]-zz[k,valid[k]])))
                diffs.append(val); tv_eligible += 1; tv_changed += int(val>0)
        z[lo:hi] = theta.astype(np.float32)
    diagnostic('intervention', 1, selected=tv_eligible, eligible=tv_eligible, changed=tv_changed, statistic_min=float(min(diffs)) if diffs else 0.0, statistic_median=float(np.median(diffs)) if diffs else 0.0, statistic_max=float(max(diffs)) if diffs else 0.0, threshold=0.0, mean_absolute_change=float(np.mean(diffs)) if diffs else 0.0)
    return z


def make_blocks(chrom):
    blocks = []; blockchr = []
    j = 0
    while j < len(chrom):
        k = j+1
        while k < len(chrom) and chrom[k] == chrom[j]:
            k += 1
        for p in range(j,k,8):
            blocks.append(np.arange(p,min(p+8,k)))
            blockchr.append(chrom[j])
        j = k
    return blocks, np.asarray(blockchr, dtype=chrom.dtype)


def infer_clones(theta, c, used, blocks, spotids):
    s = len(used); jn = len(blocks)
    labels = np.full(s, -1, np.int32)
    if not jn:
        return labels
    f = np.zeros((s,jn), np.float32); valid = np.zeros((s,jn), bool)
    for j, block in enumerate(blocks):
        m = np.asarray(c[:,block], bool)
        n = m.sum(axis=1); valid[:,j] = n >= (len(block)+1)//2
        vals = np.asarray(theta[:,block], np.float64)
        f[:,j] = np.divide((vals*m).sum(axis=1), n, out=np.zeros(s), where=n>0)
    n = valid.sum(axis=1)
    rms = np.sqrt(np.divide(np.sum(np.asarray(f,np.float64)**2*valid,axis=1),n,out=np.zeros(s),where=n>0))
    ref = used & (n >= int(np.ceil(0.6*jn)))
    threshold = max(0.15,float(np.percentile(rms[ref],95))+0.05) if ref.any() else 0.20
    candidate = (~used) & (n >= int(np.ceil(0.6*jn))) & (rms > threshold) & (((np.abs(f)>0.25)&valid).sum(axis=1) >= min(2,jn))
    idx = np.flatnonzero(candidate)
    idx = idx[np.argsort(spotids[idx], kind='stable')]
    if len(idx) < 5:
        return labels
    v = valid[idx]; x = np.asarray(f[idx], np.float64); count = v.sum(axis=0)
    fallback = np.divide((x*v).sum(axis=0),count,out=np.zeros(jn),where=count>0)
    filled = np.where(v,x,fallback)
    nobs = int(v.sum()); best = None
    for k in range(1, min(8,len(idx)//5)+1):
        seeds = [int(np.argmax(rms[idx]))]
        while len(seeds) < k:
            distances = np.stack([np.sum((x-filled[t])**2*v,axis=1)/v.sum(axis=1) for t in seeds],axis=1)
            nearest = distances.min(axis=1); nearest[seeds] = -1
            seeds.append(int(np.argmax(nearest)))
        centers = filled[seeds].copy()
        for _ in range(40):
            dist = np.stack([np.sum((x-centers[t])**2*v,axis=1) for t in range(k)],axis=1)
            assignment = np.argmin(dist,axis=1)
            for t in range(k):
                members = assignment == t
                ct = v[members].sum(axis=0)
                centers[t] = np.divide((x[members]*v[members]).sum(axis=0),ct,out=fallback.copy(),where=ct>0)
        sizes = np.bincount(assignment,minlength=k)
        if np.any(sizes<5):
            continue
        sse = float(np.sum((x-centers[assignment])**2*v))
        bic = nobs*np.log(max(sse/nobs,1e-6))+(k*jn+k-1)*np.log(max(nobs,2))
        if best is None or bic < best[0]:
            best = (bic,centers.copy())
    if best is None:
        return labels
    centers = best[1]; k = len(centers)
    dist = np.stack([np.sum((x-centers[t])**2*v,axis=1)/v.sum(axis=1) for t in range(k)],axis=1)
    a = np.argmin(dist,axis=1); first = dist[np.arange(len(idx)),a]
    keep = np.sqrt(first) <= 0.20
    if k > 1:
        second = np.partition(dist,1,axis=1)[:,1]
        keep &= first/(second+1e-6) <= 0.80
    retained = []
    for t in range(k):
        members = idx[(a==t)&keep]
        if len(members)>=5:
            retained.append((np.min(spotids[members]),members))
    retained.sort(key=lambda z:z[0])
    for new, (_,members) in enumerate(retained):
        labels[members] = new
    return labels


def generator(limit):
    q = np.zeros((limit+1,limit+1), np.float64)
    for c in range(1,limit+1):
        q[c,c-1] = 0.15*c
        if c < limit:
            q[c,c+1] = 0.12*c
        q[c,c] = -q[c].sum()
    return q


def history_score(m, variance, blockchr):
    q6, q12 = generator(6), generator(12)
    times = (0.25,0.75,1.5)
    p = np.repeat(np.array([0.50,0.65,0.80,0.95,1.0]),29)
    d = np.tile(np.arange(1.0,8.01,0.25),5)
    copies = np.arange(13, dtype=np.float64)
    means = np.log2((p[:,None]*copies[None,:]+2*(1-p[:,None])+0.05)/(d[:,None]+0.05))
    probs = []
    for rate in (0.5,1.0,2.0):
        pre = [expm(rate*t*q6)[2] for t in times]
        post = [expm(rate*t*q12) for t in times]
        logs = [[],[]]
        for h in (0,1):
            for a in range(3):
                initial = np.zeros(13)
                initial[np.arange(7)*(2 if h else 1)] = pre[a]
                for b in range(3):
                    pi = initial @ post[b]
                    pi = np.maximum(pi,0); pi /= pi.sum()
                    alpha = np.broadcast_to(pi,(len(p),13)).copy()
                    ll = np.zeros(len(p))
                    for j in range(len(m)):
                        if j and blockchr[j] != blockchr[j-1]:
                            alpha[:] = pi
                        elif j:
                            alpha = 0.9*alpha+0.1*pi
                        if np.isfinite(m[j]):
                            loge = -0.5*((m[j]-means)**2/variance[j]+np.log(2*np.pi*variance[j]))
                            shift = np.max(loge,axis=1)
                            alpha *= np.exp(loge-shift[:,None])
                            scale = alpha.sum(axis=1)
                            ll += shift+np.log(scale)
                            alpha /= scale[:,None]
                    logs[h].append(ll)
        l0 = logsumexp(np.concatenate(logs[0]))-np.log(9*len(p))
        l1 = logsumexp(np.concatenate(logs[1]))-np.log(9*len(p))
        probs.append(float(expit(l1-l0)))
    if any(0.35 <= v <= 0.65 for v in probs) or max(probs)-min(probs)>0.15:
        return 0.5
    return float(np.mean(probs))


def history(theta, c, mask, groups, calibration, labels, blocks, blockchr):
    ids = np.unique(labels[labels >= 0]).astype(np.int32)
    scores = np.full(len(ids), np.nan, np.float64)
    if calibration['used'].sum() < 5:
        return ids, scores
    for index, k in enumerate(ids):
        rr = np.flatnonzero(labels == k)
        t = np.zeros(len(groups)); var = np.zeros(len(groups)); ok = np.zeros(len(groups),bool)
        for b, genes in enumerate(groups):
            if calibration['nref'][b] < 3 or not len(genes):
                continue
            mm = mask[np.ix_(rr,genes)]
            n = mm.sum(axis=1)
            real = (mm & (calibration['e'][genes]>=3)[None,:]).sum(axis=1)
            take = np.asarray(c[rr,b]) & (n>0) & (real >= 0.8*n)
            if take.sum() < 3:
                continue
            vals = np.asarray(theta[rr[take],b],np.float64)
            t[b] = np.median(vals)
            a2 = (1.4826*np.median(np.abs(vals-t[b])))**2
            var[b] = a2/len(vals)+calibration['sigma2'][b]/calibration['nref'][b]
            ok[b] = True
        m = np.full(len(blocks),np.nan); v = np.ones(len(blocks))
        for j, block in enumerate(blocks):
            good = block[ok[block]]
            if len(good) >= (len(block)+1)//2:
                m[j] = np.mean(t[good]); v[j] = 0.05**2+np.mean(var[good])
        valid = np.isfinite(m)
        if valid.sum() >= 10 and len(np.unique(blockchr[valid])) >= 2:
            scores[index] = history_score(m,v,blockchr)
    return ids, scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', required=True); ap.add_argument('--output', required=True)
    args = ap.parse_args()
    with np.load(args.input, allow_pickle=False) as data:
        x = np.asarray(data['counts']); mask = np.asarray(data['count_mask'])
        if x.ndim != 2 or x.dtype.kind not in 'iu' or mask.shape != x.shape or mask.dtype != np.bool_:
            raise ValueError('invalid counts or count_mask')
        s,g = x.shape
        for lo in range(0,s,max(1,(1<<20)//max(1,g))):
            if np.any(x[lo:lo+max(1,(1<<20)//max(1,g))] < 0):
                raise ValueError('negative counts')
        gene_ids = ids(data['gene_ids'],g,'gene_ids',True)
        chrom = ids(data['chromosomes'],g,'chromosomes')
        starts = ids(data['starts'],g,'starts'); ends = ids(data['ends'],g,'ends')
        spotids = ids(data['spot_ids'],s,'spot_ids',True)
        sections = ids(data['section_ids'],s,'section_ids')
        mapping = np.asarray(data['gene_to_bin'])
        binids = np.asarray(data['bin_ids']); b = len(binids)
        bchrom = ids(data['bin_chromosomes'],b,'bin_chromosomes')
        bs = ids(data['bin_starts'],b,'bin_starts'); be = ids(data['bin_ends'],b,'bin_ends')
        bg = ids(data['bin_gene_counts'],b,'bin_gene_counts')
        if mapping.shape != (g,) or mapping.dtype.kind not in 'iu' or (g and (mapping.min()<0 or mapping.max()>=b)) or len(np.unique(binids)) != b:
            raise ValueError('invalid bin mapping')
        if not np.array_equal(np.bincount(mapping.astype(np.int64),minlength=b),bg):
            raise ValueError('inconsistent bin gene counts')
        if g and not np.array_equal(chrom, bchrom[mapping]):
            raise ValueError('bin chromosome mismatch')
        supplied = checked_bool(data['reference_mask'],(s,),'reference_mask') if 'reference_mask' in data else np.zeros(s,bool)
        if not s or not b:
            np.savez_compressed(args.output,relative_cna=np.zeros((s,b),np.float32),callable_mask=np.zeros((s,b),bool),clone_labels=np.full(s,-1,np.int32),wgd_clone_ids=np.empty(0,np.int32),wgd_score=np.empty(0,np.float64),normal_reference_mask=np.zeros(s,bool))
            diagnostic_accounting()
            return
        order = np.lexsort((gene_ids,ends,starts,chrom))
        groups = [order[mapping[order] == j] for j in range(b)]
        # Census resident NPZ arrays in hand and conservative workspace/features estimate.
        resident = sum(a.nbytes for a in (x,mask,gene_ids,chrom,starts,ends,spotids,sections,mapping,binids,bchrom,bs,be,bg,supplied))
        for name in ('coordinates','image_rgb','image_coordinates','image_available','image_mask','spatial_valid_mask'):
            if name in data:
                resident += data[name].nbytes
        projected = resident + 25*s*b + 64*(1<<20) + 32*s*((b+7)//8) + 256*s + 64*g
        storage = Storage(projected > 0.75*nbytes_limit())
        positive, ell = depths(x,mask,order)
        calibration, r, c = calibrate(x,mask,positive,ell,order,groups,bchrom,supplied,storage)
        # Recompute Y-derived variance in slabs; final r remains the calibration output.
        r2, c2, tau = bins_for(x,mask,calibration['q'],ell,positive,groups,storage,True,calibration['sigma2'])
        del r2,c2
        z,w = pooling(data,sections,spotids,positive,r,c,tau,storage)
        del r,tau
        theta = tv(z,w,c,bchrom)
        del w
        blocks, blockchr = make_blocks(bchrom)
        labels = infer_clones(theta,c,calibration['used'],blocks,spotids)
        wgd_ids, scores = history(theta,c,mask,groups,calibration,labels,blocks,blockchr)
        np.savez_compressed(args.output,relative_cna=theta,callable_mask=c,clone_labels=labels,wgd_clone_ids=wgd_ids,wgd_score=scores,normal_reference_mask=calibration['used'])
        diagnostic_accounting()


if __name__ == '__main__':
    main()
