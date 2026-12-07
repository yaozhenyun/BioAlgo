"""Two-stage bin-resolution CNA and model-conditional historical WGD CLI."""
import os
for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '2'
import argparse
import json
import numpy as np
from scipy.spatial import cKDTree
from scipy.special import logsumexp


def diagnostic(mid, eligible, selected, changed, **kwargs):
    record = dict(stage='intervention', mechanism_id=mid, eligible=int(eligible),
                  selected=int(selected), changed=int(changed))
    record.update({k: float(v) for k, v in kwargs.items()})
    print('[bioalgo-diagnostic] ' + json.dumps(record, allow_nan=False), flush=True)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def axis(data, key, shape, kind=None):
    a = data[key]
    require(a.shape == shape, 'Invalid shape: ' + key)
    if kind is not None:
        require(a.dtype.kind in kind, 'Invalid dtype: ' + key)
    return a


def validate(data):
    counts = data['counts']
    require(counts.ndim == 2 and counts.dtype.kind in 'iu', 'Counts must be integer matrix')
    S, G = counts.shape
    mask = axis(data, 'count_mask', (S, G), 'b')
    ids = axis(data, 'gene_ids', (G,), 'USiu')
    require(np.unique(ids).size == G, 'Duplicate gene IDs')
    axis(data, 'spot_ids', (S,), 'USiu')
    sections = axis(data, 'section_ids', (S,), 'USiu')
    chrom = axis(data, 'chromosomes', (G,), 'USiu')
    starts = axis(data, 'starts', (G,), 'iuf')
    ends = axis(data, 'ends', (G,), 'iuf')
    require(np.all(np.isfinite(starts)) and np.all(np.isfinite(ends)) and
            np.all(starts <= ends), 'Invalid genomic coordinates')
    bins = data['bin_ids']
    require(bins.ndim == 1 and np.unique(bins).size == bins.size, 'Invalid bin IDs')
    B = bins.size
    bc = axis(data, 'bin_chromosomes', (B,), 'USiu')
    bs = axis(data, 'bin_starts', (B,), 'iuf')
    be = axis(data, 'bin_ends', (B,), 'iuf')
    ng = axis(data, 'bin_gene_counts', (B,), 'iu')
    mapping = axis(data, 'gene_to_bin', (G,), 'iu')
    require(np.all(mapping < B) and np.all(mapping >= 0), 'Invalid mapping range')
    require(np.all(np.isfinite(bs)) and np.all(np.isfinite(be)) and np.all(bs <= be), 'Invalid bin coordinates')
    require(np.array_equal(np.bincount(mapping.astype(np.int64), minlength=B), ng), 'Bin counts disagree')
    require(np.all((ng > 0) & (ng <= 25)), 'Invalid bin gene counts')
    require(np.all(chrom == bc[mapping]), 'Cross-chromosome mapping')
    # Canonical reduction order depends on opaque IDs only to resolve identity.
    order = np.lexsort((ids, mapping))
    cuts = np.r_[0, np.cumsum(ng, dtype=np.int64)]
    for b in range(B):
        ix = order[cuts[b]:cuts[b+1]]
        require(bs[b] == np.min(starts[ix]) and be[b] == np.max(ends[ix]), 'Inconsistent bin extents')
    groups = []
    seen = set()
    begin = 0
    while begin < B:
        end = begin + 1
        while end < B and bc[end] == bc[begin]:
            end += 1
        key = bc[begin].item()
        require(key not in seen, 'Noncontiguous chromosome bins')
        seen.add(key)
        require(np.all(bs[begin+1:end] >= bs[begin:end-1]), 'Unordered bins')
        require(np.all(ng[begin:end-1] == 25), 'Nonfinal partial bin')
        groups.append((begin, end))
        begin = end
    ref = axis(data, 'reference_mask', (S,), 'b')
    coords = axis(data, 'coordinates', (S, 2), 'iuf')
    spatial = axis(data, 'spatial_valid_mask', (S,), 'b') if 'spatial_valid_mask' in data else np.ones(S, bool)
    return counts, mask, order, cuts, groups, ref, coords, spatial, sections, B


def aggregate(counts, mask, order, cuts, B):
    S, G = counts.shape
    depth = np.zeros(S, np.float64)
    assayed = np.zeros(S, np.int64)
    # Summation is float64, not overflowing integer depth. Fixed canonical blocks.
    for lo in range(0, S, 512):
        hi = min(S, lo + 512)
        for g in range(0, G, 256):
            cols = order[g:g+256]
            raw = counts[lo:hi, cols]
            require(np.all(raw >= 0), 'Negative counts')
            m = mask[lo:hi, cols]
            block = raw.astype(np.float64)
            block[~m] = 0.0
            depth[lo:hi] += block.sum(axis=1, dtype=np.float64)
            assayed[lo:hi] += m.sum(axis=1, dtype=np.int64)
    usable = depth > 0
    require(np.all(np.isfinite(depth)), 'Nonfinite depth')
    scale = np.zeros(S, np.float64)
    np.divide(assayed, depth, out=scale, where=usable)
    q = np.zeros((S, B), np.float32)
    n = np.zeros((S, B), np.uint8)
    for b in range(B):
        cols = order[cuts[b]:cuts[b+1]]
        for lo in range(0, S, 512):
            hi = min(S, lo + 512)
            m = mask[lo:hi, cols]
            block = counts[lo:hi, cols].astype(np.float64)
            block[~m] = 0.0
            block *= scale[lo:hi, None]
            nb = m.sum(axis=1)
            n[lo:hi, b] = nb
            np.divide(block.sum(axis=1), nb, out=block[:, 0], where=nb > 0)
            q[lo:hi, b] = np.where(nb > 0, block[:, 0], 0)
    C = n > 0
    C &= usable[:, None]
    del n
    return q, C, usable


def centered(q, C, baseline, out=None):
    if out is None:
        out = np.zeros_like(q)
    for s in range(q.shape[0]):
        good = C[s]
        row = np.log2((q[s, good].astype(np.float64) + 0.05) / (baseline[good] + 0.05))
        out[s] = 0
        if row.size:
            out[s, good] = row - np.median(row)
    return out


def smooth(r, C, groups):
    out = np.zeros_like(r)
    # Bounded row/bin scratch even for unusually long chromosomes.
    for a, b in groups:
        for lo in range(0, r.shape[0], 512):
            hi = min(r.shape[0], lo+512)
            for j in range(a, b, 256):
                k = min(b, j+256)
                total = np.zeros((hi-lo, k-j), np.float64)
                number = np.zeros((hi-lo, k-j), np.uint8)
                for shift in range(-2, 3):
                    left, right = max(j, a-shift), min(k, b-shift)
                    if left < right:
                        total[:, left-j:right-j] += r[lo:hi, left+shift:right+shift]
                        number[:, left-j:right-j] += C[lo:hi, left+shift:right+shift]
                np.divide(total, number, out=total, where=number > 0)
                total[~C[lo:hi, j:k]] = 0
                out[lo:hi, j:k] = total
    return out


def fit_shared_reference(q, C, usable, supplied, groups):
    S, B = q.shape
    v = np.ones(B, np.float64)
    for b in range(B):
        vals = q[C[:, b], b]
        if vals.size:
            v[b] = np.median(vals.astype(np.float64))
    r = centered(q, C, v)
    provisional = smooth(r, C, groups)
    flatness = np.full(S, np.inf)
    number = C.sum(axis=1)
    for s in range(S):
        if number[s]:
            flatness[s] = np.median(np.abs(provisional[s, C[s]]).astype(np.float64))
    del provisional
    eligible = usable & (number >= min(B, 10))
    used = np.zeros(S, bool)
    if supplied.any():
        eligible &= supplied
        f = flatness[eligible]
        if f.size:
            m = np.median(f)
            h = max(0.05, 1.4826*np.median(np.abs(f-m)))
            used = eligible & (flatness <= m+3*h)
    else:
        chosen = eligible & (flatness <= 0.10)
        if chosen.sum() >= 5 and chosen.sum() >= 0.05*eligible.sum():
            used = chosen
    diagnostic(4, eligible.sum(), used.sum(), np.count_nonzero(eligible & ~used))
    u = v.copy()
    support = np.zeros(B, np.int64)
    for b in range(B):
        ix = used & C[:, b]
        support[b] = ix.sum()
        if support[b]:
            u[b] = np.median(q[ix, b].astype(np.float64))
    centered(q, C, u, out=r)
    tau = np.full(B, 0.30, np.float64)
    for b in range(B):
        if support[b] >= 3:
            vals = r[used & C[:, b], b].astype(np.float64)
            tau[b] = max(0.10, 1.4826*np.median(np.abs(vals-np.median(vals))))
    return dict(used=used, u=u, tau=tau, support=support), r


def image_features(data, S):
    available = data['image_available']
    require(available.shape == () and available.dtype.kind == 'b', 'Invalid image_available')
    imask = axis(data, 'image_mask', (S,), 'b')
    xy = axis(data, 'image_coordinates', (S, 2), 'iuf')
    rgb = data['image_rgb']
    require(rgb.ndim == 3 and rgb.shape[2] == 3 and rgb.dtype == np.uint8, 'Invalid RGB image')
    features = np.zeros((S, 6), np.float64)
    valid = np.zeros(S, bool)
    if bool(available):
        H, W = rgb.shape[:2]
        for s in np.flatnonzero(imask & np.isfinite(xy).all(axis=1)):
            x, y = xy[s]
            if not (0 <= x < W and 0 <= y < H):
                continue
            x, y = int(np.floor(x)), int(np.floor(y))
            patch = rgb[max(0,y-8):min(H,y+9), max(0,x-8):min(W,x+9)].reshape(-1,3).astype(np.float64)/255.0
            if patch.shape[0]:
                features[s,:3] = patch.mean(axis=0)
                features[s,3:] = patch.std(axis=0, ddof=0)
                valid[s] = True
    return features, valid


def distance(a, am, b, bm, minimum):
    common = am & bm
    if np.count_nonzero(common) < minimum:
        return np.inf
    delta = a[common].astype(np.float64) - b[common]
    return float(np.sqrt(np.mean(delta*delta)))


def pool_neighbors(x, C, usable, coords, spatial, sections, features, image_valid):
    S, B = x.shape
    minimum = min(B, 10)
    Z = x.copy()
    coordinate_ok = usable & spatial & np.isfinite(coords).all(axis=1)
    selected = changed = entries = 0
    change_sum = 0.0
    image_eligible = image_selected = image_changed = 0
    image_change_sum = 0.0
    for section in np.unique(sections):
        rows = np.flatnonzero(coordinate_ok & (sections == section))
        if rows.size < 2:
            continue
        positions = coords[rows].astype(np.float64)
        tree = cKDTree(positions)
        for local, s in enumerate(rows):
            k = min(9, rows.size)
            ds, _ = tree.query(positions[local], k=k, eps=0, workers=1)
            radius = np.nextafter(float(np.max(ds)), np.inf)
            # Include every kth-radius tie, but only retain eight row-index-tied neighbors.
            candidates = np.asarray(tree.query_ball_point(positions[local], radius), dtype=np.int64)
            candidates = candidates[candidates != local]
            diff = positions[candidates] - positions[local]
            squared = np.einsum('ij,ij->i', diff, diff)
            candidates = candidates[np.lexsort((rows[candidates], squared))[:8]]
            neighbors, weights = [], []
            for j in candidates:
                t = rows[j]
                d = distance(x[s], C[s], x[t], C[t], minimum)
                if d > 0.30:
                    continue
                w = 1.0
                image_eligible += 1
                if image_valid[s] and image_valid[t]:
                    image_selected += 1
                    delta = features[s]-features[t]
                    w = float(np.exp(-np.dot(delta, delta)/0.02))
                    image_changed += int(w != 1.0)
                    image_change_sum += abs(w-1.0)
                neighbors.append(t)
                weights.append(w)
            if not neighbors:
                continue
            selected += 1
            row_changed = False
            # Scratch is bounded along bins, not an 8-by-B full temporary.
            for b in range(0, B, 256):
                e = min(B, b+256)
                numerator = np.zeros(e-b, np.float64)
                denominator = np.zeros(e-b, np.float64)
                for t, w in zip(neighbors, weights):
                    numerator += w*x[t,b:e]*C[t,b:e]
                    denominator += w*C[t,b:e]
                ok = C[s,b:e] & (denominator > 0)
                if ok.any():
                    before = x[s,b:e][ok]
                    after = (0.75*before.astype(np.float64) + 0.25*numerator[ok]/denominator[ok]).astype(np.float32)
                    view = Z[s,b:e]
                    view[ok] = after
                    delta = np.abs(after.astype(np.float64)-before)
                    entries += delta.size
                    change_sum += delta.sum()
                    row_changed |= bool(np.any(delta > 0))
            changed += int(row_changed)
    diagnostic(1, coordinate_ok.sum(), selected, changed,
               mean_absolute_change=change_sum/max(1, entries), threshold=0.30)
    diagnostic(2, image_eligible, image_selected, image_changed,
               mean_absolute_change=image_change_sum/max(1, image_selected), threshold=0.02)
    return Z


def profiles(Z, C, labels):
    ids = np.unique(labels[labels >= 0])
    B = Z.shape[1]
    p = np.zeros((ids.size, B), np.float32)
    m = np.zeros((ids.size, B), bool)
    for j, k in enumerate(ids):
        rows = np.flatnonzero(labels == k)
        for b in range(B):
            vals = Z[rows[C[rows,b]], b]
            if vals.size:
                p[j,b] = np.median(vals.astype(np.float64))
                m[j,b] = True
    return ids, p, m


def clone_fit(Z, C, used):
    S, B = Z.shape
    minimum = min(B,10)
    labels = np.full(S, -1, np.int32)
    strength = np.zeros(S, np.float64)
    candidates = []
    for s in range(S):
        count = int(C[s].sum())
        if used[s] or count == 0 or count < minimum:
            continue
        vals = np.abs(Z[s,C[s]]).astype(np.float64)
        if np.count_nonzero(vals > 0.25)/count >= 0.10:
            candidates.append(s)
            strength[s] = np.median(vals)
    candidates.sort(key=lambda s: (-strength[s], s))
    seeds = []
    for s in candidates:
        distances = [distance(Z[s],C[s],Z[t],C[t],minimum) for t in seeds]
        if distances and min(distances) <= 0.20:
            labels[s] = int(np.argmin(distances))
        elif len(seeds) < 32:
            labels[s] = len(seeds)
            seeds.append(s)
    for _ in range(5):
        ids, p, m = profiles(Z,C,labels)
        # Equal profile distances choose the group with the smallest current member row.
        tie = np.array([np.flatnonzero(labels == k)[0] for k in ids], dtype=np.int64)
        new = np.full(S, -1, np.int32)
        for s in candidates:
            ds = np.array([distance(Z[s],C[s],p[j],m[j],minimum) for j in range(ids.size)])
            finite = np.flatnonzero(np.isfinite(ds))
            if not finite.size:
                continue
            rank = finite[np.lexsort((tie[finite],ds[finite]))]
            best = rank[0]
            if ds[best] <= 0.20 and (rank.size == 1 or ds[rank[1]]-ds[best] >= 0.05):
                new[s] = ids[best]
        for k in ids:
            if np.count_nonzero(new == k) < 3:
                new[new == k] = -1
        labels = new
    ids, p, m = profiles(Z,C,labels)
    for j,k in enumerate(ids):
        vals = np.abs(p[j,m[j]]).astype(np.float64)
        if not vals.size or np.median(vals) <= 0.10 or np.mean(vals > 0.25) < 0.10:
            labels[labels == k] = -1
    survivors = list(np.unique(labels[labels >= 0]))
    survivors.sort(key=lambda k: int(np.flatnonzero(labels == k)[0]))
    final = np.full(S, -1, np.int32)
    for j,k in enumerate(survivors):
        final[labels == k] = j
    diagnostic(5, S-int(used.sum()), len(candidates), np.count_nonzero(final >= 0), threshold=0.20)
    return final


def history_probabilities(y, variance, emission, groups):
    # Axes: sensitivity (4), origin (2), purity/scale grid (36), copy (8).
    states = np.arange(1,9, dtype=np.float64)
    pi = np.exp(-np.abs(states[None,:]-np.array([2.0,4.0])[:,None]))
    pi /= pi.sum(axis=1, keepdims=True)
    pi = np.broadcast_to(pi[None,:,None,:], (4,2,36,8))
    purity = np.repeat(np.array([0.5,0.75,1.0]), 12)
    scales = np.tile(np.array([1,1.5,2,2.5,3,3.5,4,4.5,5,6,7,8]),3)
    mu = np.log2(((1-purity[:,None])*2+purity[:,None]*states)/scales[:,None])
    rates = np.array([0.02,0.01,0.05,0.02])[:,None,None,None]
    vmult = np.array([1.,1.,1.,2.])[:,None,None]
    loglike = np.zeros((4,2,36), np.float64)
    for start,end in groups:
        alpha = pi.copy()
        for b in range(start,end):
            if b != start:
                alpha = (1-rates)*alpha + rates*pi
            if not emission[b]:
                continue
            var = vmult*variance[b]
            loge = -0.5*(np.log(2*np.pi*var)+(y[b]-mu[None,:,:])**2/var)
            # Emission rescaling and normalized forward recursion avoid underflow.
            shift = np.max(loge,axis=-1)
            alpha *= np.exp(loge-shift[:,:,None])[:,None,:,:]
            mass = alpha.sum(axis=-1)
            loglike += np.log(mass)+shift[:,None,:]
            alpha /= mass[:,:,:,None]
    marginal = logsumexp(loglike,axis=2)-np.log(36.0)
    return np.exp(marginal[:,1]-np.logaddexp(marginal[:,0],marginal[:,1]))


def history_scores(Z, C, labels, calibration, groups):
    K = int(labels.max())+1 if labels.size else 0
    scores = np.full(K, np.nan, np.float64)
    support = calibration['support']
    sensitivity = []
    changed = 0
    if calibration['used'].sum() >= 3:
        B = Z.shape[1]
        for k in range(K):
            rows = np.flatnonzero(labels == k)
            y = np.zeros(B, np.float64)
            variance = np.zeros(B, np.float64)
            defined = np.zeros(B, bool)
            for b in range(B):
                vals = Z[rows[C[rows,b]],b].astype(np.float64)
                if vals.size:
                    defined[b] = True
                    y[b] = np.median(vals)
                    mad = 1.4826*np.median(np.abs(vals-y[b]))
                    variance[b] = 0.10**2 + (calibration['tau'][b]**2+mad**2)/vals.size
            supported = defined & (support >= 3)
            # Global min(B,20) plus at least one supported bin on each of two chromosomes.
            supported_chromosomes = sum(bool(supported[a:b].any()) for a,b in groups)
            if supported.sum() < min(B,20) or supported_chromosomes < 2:
                continue
            emission = defined & (support > 0)
            probabilities = history_probabilities(y,variance,emission,groups)
            span = float(np.ptp(probabilities))
            sensitivity.append(span)
            mean = float(np.mean(probabilities))
            scores[k] = 0.5 if span > 0.20 else mean
            changed += int(scores[k] != mean)
    diagnostic(3, K, len(sensitivity), changed, threshold=0.20,
               statistic_min=min(sensitivity,default=0.0),
               statistic_median=float(np.median(sensitivity)) if sensitivity else 0.0,
               statistic_max=max(sensitivity,default=0.0))
    return np.arange(K,dtype=np.int32), scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    with np.load(args.input, allow_pickle=False) as data:
        counts, mask, order, cuts, groups, supplied, coords, spatial, sections, B = validate(data)
        S = counts.shape[0]
        q, C, usable = aggregate(counts,mask,order,cuts,B)
        del counts, mask, order, cuts
        if S == 0 or B == 0:
            Z = np.zeros((S,B),np.float32)
            labels = np.full(S,-1,np.int32)
            used = np.zeros(S,bool)
            ids, scores = np.empty(0,np.int32), np.empty(0,np.float64)
            del q
        else:
            calibration, r = fit_shared_reference(q,C,usable,supplied,groups)
            del q
            x = smooth(r,C,groups)
            changed = 0
            absolute = 0.0
            for s in range(S):
                delta = np.abs(x[s].astype(np.float64)-r[s])
                changed += np.count_nonzero(delta)
                absolute += delta.sum()
            calls = int(C.sum())
            diagnostic(0,calls,calls,changed,mean_absolute_change=absolute/max(1,calls),threshold=2)
            del r
            features,image_valid = image_features(data,S)
            Z = pool_neighbors(x,C,usable,coords,spatial,sections,features,image_valid)
            del x, features, image_valid
            labels = clone_fit(Z,C,calibration['used'])
            ids,scores = history_scores(Z,C,labels,calibration,groups)
            used = calibration['used']
            del calibration
    # Only six approved predictions; preserve host bin axes implicitly.
    with open(args.output,'wb') as handle:
        np.savez_compressed(handle,relative_cna=Z,callable_mask=C,clone_labels=labels,
                            normal_reference_mask=used,wgd_clone_ids=ids,wgd_score=scores)


if __name__ == '__main__':
    main()
