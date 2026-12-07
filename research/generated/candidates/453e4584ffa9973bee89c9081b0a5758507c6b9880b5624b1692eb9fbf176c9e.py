import argparse
import json
import math
import numpy as np
from scipy.spatial import cKDTree
from scipy.special import logsumexp, expit


def diagnostic(mechanism, selected, eligible, changed, values, threshold=0.0, mean_change=0.0):
    a = np.asarray(values, dtype=np.float64)
    a = a[np.isfinite(a)]
    if a.size:
        lo, mid, hi = float(np.min(a)), float(np.median(a)), float(np.max(a))
    else:
        lo = mid = hi = 0.0
    record = dict(stage='intervention', mechanism_id=mechanism, selected=int(selected),
                  eligible=int(eligible), changed=int(changed), statistic_min=lo,
                  statistic_median=mid, statistic_max=hi, threshold=float(threshold),
                  mean_absolute_change=float(mean_change))
    print('[bioalgo-diagnostic] ' + json.dumps(record, allow_nan=False), flush=True)


def mad(x):
    med = np.median(x)
    return np.median(np.abs(x - med))


def axes(data):
    counts = data['counts']
    mask = data['count_mask']
    if counts.ndim != 2 or mask.shape != counts.shape or mask.dtype.kind != 'b' or counts.dtype.kind not in 'iu':
        raise ValueError('counts and boolean count_mask must have matching two-dimensional axes')
    s, g = counts.shape
    mapping = np.asarray(data['gene_to_bin'], dtype=np.int64)
    bins = np.asarray(data['bin_ids'])
    b = len(bins)
    if mapping.shape != (g,) or (g and (np.min(mapping) < 0 or np.max(mapping) >= b)):
        raise ValueError('invalid host gene_to_bin')
    for name in ('chromosomes', 'starts', 'ends', 'gene_ids'):
        if np.asarray(data[name]).shape != (g,):
            raise ValueError('invalid gene axis: ' + name)
    for name in ('bin_chromosomes', 'bin_starts', 'bin_ends', 'bin_gene_counts'):
        if np.asarray(data[name]).shape != (b,):
            raise ValueError('invalid bin axis: ' + name)
    for name in ('spot_ids', 'section_ids', 'reference_mask'):
        if np.asarray(data[name]).shape != (s,):
            raise ValueError('invalid spot axis: ' + name)
    if np.asarray(data['reference_mask']).dtype.kind != 'b':
        raise ValueError('reference_mask must be boolean')
    ids = np.asarray(data['gene_ids']).astype(str)
    if len(np.unique(ids)) != g or len(np.unique(bins)) != b:
        raise ValueError('gene and bin IDs must be unique')
    canonical_genes = np.argsort(ids, kind='stable')
    groups = [canonical_genes[mapping[canonical_genes] == j] for j in range(b)]
    if not np.array_equal(np.array([len(q) for q in groups]), np.asarray(data['bin_gene_counts'])):
        raise ValueError('bin gene counts disagree with mapping')
    chrom = np.asarray(data['bin_chromosomes']).astype(str)
    order = np.lexsort((bins.astype(str), np.asarray(data['bin_ends']),
                        np.asarray(data['bin_starts']), chrom))
    return counts, mask, groups, canonical_genes, order, chrom


def depth(counts, mask, gene_order):
    s, g = counts.shape
    total = np.zeros(s, np.float64)
    assayed = np.zeros(s, np.int64)
    for i in range(0, s, 256):
        sl = slice(i, min(i + 256, s))
        for j in range(0, g, 256):
            ix = gene_order[j:j + 256]
            c = counts[sl][:, ix]
            m = mask[sl][:, ix]
            if np.any(c[m] < 0):
                raise ValueError('negative observed counts')
            total[sl] += np.sum(np.where(m, c, 0), axis=1, dtype=np.float64)
            assayed[sl] += np.sum(m, axis=1, dtype=np.int64)
    eligible = total > 0
    d = np.ones(s, np.float64)
    d[eligible] = total[eligible] / assayed[eligible]
    return eligible, d


def reference_profile(counts, mask, eligible, d, ref, gene_order):
    s, g = counts.shape
    p = np.zeros(g, np.float64)
    support = np.zeros(g, bool)
    for j in range(0, g, 128):
        ix = gene_order[j:j + 128]
        sums = np.zeros(len(ix), np.float64)
        num = np.zeros(len(ix), np.int64)
        rsums = np.zeros(len(ix), np.float64)
        rnum = np.zeros(len(ix), np.int64)
        for i in range(0, s, 256):
            sl = slice(i, min(i + 256, s))
            m = mask[sl][:, ix] & eligible[sl, None]
            z = np.where(m, counts[sl][:, ix] / d[sl, None], 0.0)
            mr = m & ref[sl, None]
            sums += z.sum(axis=0, dtype=np.float64)
            num += m.sum(axis=0, dtype=np.int64)
            rsums += np.where(mr, z, 0.0).sum(axis=0, dtype=np.float64)
            rnum += mr.sum(axis=0, dtype=np.int64)
        supported = rnum > 0
        values = np.divide(sums, num, out=np.zeros_like(sums), where=num > 0)
        values[supported] = rsums[supported] / rnum[supported]
        p[ix] = values
        support[ix] = supported
    return p, support


def bin_calibration(counts, mask, groups, eligible, d, ref, gene_order, history):
    s, _ = counts.shape
    b = len(groups)
    p, support = reference_profile(counts, mask, eligible, d, ref, gene_order)
    u = np.zeros((s, b), np.float32)
    n = np.zeros((s, b), np.uint32)
    t = np.zeros((s, b), np.float32)
    h = np.zeros((s, b), bool) if history else None
    for bi, genes in enumerate(groups):
        if not len(genes):
            continue
        # Host bins usually contain 25 genes. Chunk both dimensions even for unusual inputs.
        for i in range(0, s, 256):
            sl = slice(i, min(i + 256, s))
            length = min(256, s - i)
            ns = np.zeros(length, np.int64)
            ts = np.zeros(length, np.float64)
            ys = np.zeros(length, np.float64)
            missing_ref = np.zeros(length, bool)
            for j in range(0, len(genes), 128):
                ix = genes[j:j + 128]
                m = mask[sl][:, ix] & eligible[sl, None]
                c = counts[sl][:, ix]
                ns += m.sum(axis=1, dtype=np.int64)
                ts += np.where(m, c, 0).sum(axis=1, dtype=np.float64)
                z = c / d[sl, None]
                y = np.log2((z + 0.1) / (p[ix][None, :] + 0.1))
                ys += np.where(m, y, 0.0).sum(axis=1, dtype=np.float64)
                missing_ref |= np.any(m & ~support[ix][None, :], axis=1)
            n[sl, bi] = ns
            t[sl, bi] = ts
            u[sl, bi] = np.divide(ys, ns, out=np.zeros_like(ys), where=ns > 0)
            if history:
                h[sl, bi] = (ns > 0) & ~missing_ref
    call = n > 0
    for i in range(s):
        if np.any(call[i]):
            u[i, call[i]] -= np.median(u[i, call[i]].astype(np.float64))
    return u, n, t, call, h, p, support


def variance(u, n, t, call, ref, provisional=False):
    s, b = u.shape
    tau = np.full(b, 0.3, np.float64)
    if not provisional:
        for j in range(b):
            x = u[ref & call[:, j], j].astype(np.float64)
            if x.size >= 3:
                tau[j] = 1.4826 * mad(x)
    v = np.zeros((s, b), np.float32)
    for i in range(0, s, 256):
        sl = slice(i, min(i + 256, s))
        ns = n[sl].astype(np.float64)
        ts = t[sl].astype(np.float64)
        base = (tau[None, :] ** 2 + 0.04) * 25.0
        np.divide(base * (1.0 + 25.0 / (ts + 1.0)), ns,
                  out=ts, where=ns > 0)
        ts[ns == 0] = 0
        v[sl] = ts
    return v, tau


def genomic(u, v, call, order, chrom):
    s, b = u.shape
    out = np.zeros((s, b), np.float32)
    for pos, target in enumerate(order):
        num = np.zeros(s, np.float64)
        den = np.zeros(s, np.float64)
        for j in range(max(0, pos - 2), min(b, pos + 3)):
            other = order[j]
            if chrom[other] != chrom[target]:
                continue
            good = call[:, other]
            weight = np.zeros(s, np.float64)
            np.divide(3 - abs(pos - j), v[:, other], out=weight, where=good)
            num += weight * u[:, other]
            den += weight
        good = call[:, target]
        out[good, target] = (num[good] / den[good]).astype(np.float32)
    return out


def row_summary(x, call):
    s = x.shape[0]
    burden = np.full(s, np.nan, np.float64)
    frac = np.full(s, np.nan, np.float64)
    for i in range(s):
        if np.any(call[i]):
            a = np.abs(x[i, call[i]].astype(np.float64))
            burden[i] = np.median(a)
            frac[i] = np.mean(a > 0.25)
    return burden, frac


def select_calibration(counts, mask, groups, gene_order, order, chrom, supplied, eligible, d):
    s = counts.shape[0]
    b = len(groups)
    provisional_ref = supplied & eligible if supplied.any() else eligible.copy()
    u, n, t, call, _, _, _ = bin_calibration(counts, mask, groups, eligible, d, provisional_ref, gene_order, False)
    half = call.sum(axis=1) * 2 >= b
    if supplied.any():
        provisional_ref &= half
        # Refit the provisional profile on A, not on ineligible supplied rows.
        del u, n, t, call
        u, n, t, call, _, _, _ = bin_calibration(counts, mask, groups, eligible, d, provisional_ref, gene_order, False)
    v, _ = variance(u, n, t, call, provisional_ref, True)
    theta = genomic(u, v, call, order, chrom)
    burden, fraction = row_summary(theta, call)
    ref = np.zeros(s, bool)
    threshold = 0.12
    if supplied.any():
        a = provisional_ref & np.isfinite(burden)
        if np.any(a):
            threshold = max(0.15, float(np.median(burden[a]) + 3 * 1.4826 * mad(burden[a])))
            ref = a & (burden <= threshold) & (fraction <= 0.25)
    else:
        candidates = eligible & half & (burden <= 0.12) & (fraction <= 0.05)
        others = eligible & half & ~candidates & np.isfinite(burden)
        if candidates.sum() >= 3 and others.sum() >= 3 and np.median(burden[others]) >= np.median(burden[candidates]) + 0.20:
            ref = candidates
    diagnostic(0, ref.sum(), eligible.sum(), ref.sum(), burden[eligible], threshold, float(ref.sum()) / max(1, int(eligible.sum())))
    del u, n, t, call, v, theta
    u, n, t, call, h, p, support = bin_calibration(counts, mask, groups, eligible, d, ref, gene_order, True)
    v, tau = variance(u, n, t, call, ref)
    del n, t
    return {'ref': ref, 'p': p, 'support': support, 'tau': tau, 'u': u, 'v': v, 'call': call, 'history': h}


def image_features(data, sections, s):
    features = np.zeros((s, 6), np.float64)
    valid = np.zeros(s, bool)
    available = bool(np.asarray(data['image_available']).item()) if 'image_available' in data else False
    if not available:
        return features, valid
    image = np.asarray(data['image_rgb'])
    coords = np.asarray(data['image_coordinates'], dtype=np.float64)
    imask = np.asarray(data['image_mask'], dtype=bool)
    if image.ndim != 3 or image.shape[2] != 3 or coords.shape != (s, 2) or imask.shape != (s,):
        raise ValueError('invalid image axes')
    height, width = image.shape[:2]
    for i in range(s):
        x, y = coords[i]
        if not imask[i] or not np.isfinite(x) or not np.isfinite(y) or not (0 <= x < width and 0 <= y < height):
            continue
        x, y = int(math.floor(x)), int(math.floor(y))
        tile = image[max(0, y-8):min(height, y+9), max(0, x-8):min(width, x+9)].astype(np.float64)
        if not tile.size:
            continue
        od = -np.log((tile + 1.0) / 256.0).reshape(-1, 3)
        features[i, :3] = od.mean(axis=0)
        features[i, 3:] = od.std(axis=0)
        valid[i] = True
    for section in np.unique(sections):
        ix = np.flatnonzero((sections == section) & valid)
        if ix.size:
            a = features[ix]
            med = np.median(a, axis=0)
            scale = np.maximum(0.1, 1.4826 * np.median(np.abs(a - med), axis=0))
            features[ix] = (a - med) / scale
    return features, valid


def spatial_pool(data, theta, v, call, eligible):
    s, b = theta.shape
    sections = np.asarray(data['section_ids'])
    features, image_valid = image_features(data, sections, s)
    coord = np.asarray(data['coordinates'], dtype=np.float64) if 'coordinates' in data else np.full((s, 2), np.nan)
    if coord.shape != (s, 2):
        raise ValueError('invalid coordinate axis')
    spatial_valid = np.isfinite(coord).all(axis=1)
    if 'spatial_valid_mask' in data:
        sv = np.asarray(data['spatial_valid_mask'], dtype=bool)
        if sv.shape != (s,):
            raise ValueError('invalid spatial_valid_mask')
        spatial_valid &= sv
    result = theta.copy()
    minimum = min(b, max(3, int(math.ceil(0.25 * b))))
    selected_rows = 0
    changed_rows = 0
    diffs = []
    for section in np.unique(sections):
        ix = np.flatnonzero((sections == section) & eligible & spatial_valid)
        if ix.size < 2:
            continue
        xy = coord[ix]
        tree = cKDTree(xy)
        k = min(8, ix.size - 1)
        for local, row in enumerate(ix):
            distances, _ = tree.query(xy[local], k=k+1, eps=0)
            radius = np.nextafter(float(np.atleast_1d(distances)[-1]), np.inf)
            nearby = tree.query_ball_point(xy[local], radius, eps=0)
            pairs = []
            for j in nearby:
                if j != local:
                    delta = xy[j] - xy[local]
                    pairs.append((float(np.dot(delta, delta)), int(ix[j])))
            neighbors = [r for _, r in sorted(pairs)[:k]]
            num = theta[row].astype(np.float64)
            den = np.ones(b, np.float64)
            used = False
            for r in neighbors:
                common = call[row] & call[r]
                if int(common.sum()) < minimum:
                    continue
                delta = theta[row, common].astype(np.float64) - theta[r, common]
                d = np.mean(delta * delta / (v[row, common].astype(np.float64) + v[r, common]))
                w = math.exp(-0.5 * float(d))
                if image_valid[row] and image_valid[r]:
                    fd = features[row] - features[r]
                    w *= math.exp(-float(np.dot(fd, fd)) / 12.0)
                if w == 0:
                    continue
                good = call[r] & call[row]
                num[good] += w * theta[r, good]
                den[good] += w
                used |= bool(np.any(good))
            if used:
                selected_rows += 1
                good = call[row]
                result[row, good] = num[good] / den[good]
                diff = np.abs(result[row, good].astype(np.float64) - theta[row, good])
                changed_rows += int(np.any(diff > 0))
                diffs.append(float(np.mean(diff)))
    diagnostic(2, selected_rows, int(np.sum(call.any(axis=1))), changed_rows, diffs, 0.0, float(np.mean(diffs)) if diffs else 0.0)
    return result


def distance_block(x, v, call, centers, supported, minimum):
    nr = x.shape[0]
    k = centers.shape[0]
    dist = np.full((nr, k), np.inf, np.float64)
    for j in range(k):
        m = call & supported[j][None, :]
        w = np.divide(1.0, v, out=np.zeros_like(v, dtype=np.float64), where=m)
        diff = x.astype(np.float64) - centers[j]
        num = np.sum(w * diff * diff, axis=1, dtype=np.float64)
        den = np.sum(w, axis=1, dtype=np.float64)
        valid = (m.sum(axis=1) >= minimum) & (den > 0)
        dist[valid, j] = num[valid] / den[valid]
    return dist


def update_centers(x, v, call, rows, labels, k):
    b = x.shape[1]
    num = np.zeros((k, b), np.float64)
    den = np.zeros((k, b), np.float64)
    for start in range(0, len(rows), 128):
        rr = rows[start:start+128]
        ll = labels[start:start+128]
        for j in range(k):
            selected = rr[ll == j]
            if not len(selected):
                continue
            m = call[selected]
            w = np.divide(1.0, v[selected], out=np.zeros(m.shape, np.float64), where=m)
            den[j] += w.sum(axis=0, dtype=np.float64)
            num[j] += (w * x[selected]).sum(axis=0, dtype=np.float64)
    support = den > 0
    centers = np.divide(num, den, out=np.zeros_like(num), where=support)
    return centers, support


def fit_clones(x, v, call, ref):
    s, b = x.shape
    minimum = min(b, max(3, int(math.ceil(0.25*b))))
    burden, fraction = row_summary(x, call)
    candidate = (~ref) & (call.sum(axis=1)*2 >= b) & (burden >= 0.08) & (fraction >= 0.05)
    rows = np.flatnonzero(candidate)
    labels_out = np.full(s, -1, np.int64)
    if len(rows) < 3:
        diagnostic(3, 0, len(rows), 0, burden[rows], 0.08, 0.0)
        diagnostic(4, 0, 0, 0, [], 9.0, 0.0)
        return labels_out
    best = None
    nobs = int(call[rows].sum())
    for k in range(1, min(12, len(rows)//3) + 1):
        seeds = [int(rows[0])]
        centers = np.zeros((k, b), np.float64)
        support = np.zeros((k, b), bool)
        centers[0] = x[seeds[0]]
        support[0] = call[seeds[0]]
        nearest = np.full(len(rows), np.inf, np.float64)
        for j in range(1, k):
            for start in range(0, len(rows), 128):
                rr = rows[start:start+128]
                dd = distance_block(x[rr], v[rr], call[rr], centers[j-1:j], support[j-1:j], minimum)[:, 0]
                nearest[start:start+len(rr)] = np.minimum(nearest[start:start+len(rr)], dd)
            choices = nearest.copy()
            choices[np.isin(rows, seeds)] = -np.inf
            chosen = int(rows[int(np.argmax(choices))])
            seeds.append(chosen)
            centers[j] = x[chosen]
            support[j] = call[chosen]
        old = None
        assigned = None
        for iteration in range(20):
            assigned = np.empty(len(rows), np.int64)
            valid = True
            for start in range(0, len(rows), 128):
                rr = rows[start:start+128]
                dd = distance_block(x[rr], v[rr], call[rr], centers, support, minimum)
                bestj = np.argmin(dd, axis=1)
                if not np.isfinite(dd[np.arange(len(rr)), bestj]).all():
                    valid = False
                    break
                assigned[start:start+len(rr)] = bestj
            if not valid or np.any(np.bincount(assigned, minlength=k) < 3):
                assigned = None
                break
            centers, support = update_centers(x, v, call, rows, assigned, k)
            if old is not None and np.array_equal(old, assigned):
                break
            old = assigned.copy()
        if assigned is None:
            continue
        loss = 0.0
        for start in range(0, len(rows), 128):
            rr = rows[start:start+128]
            ll = assigned[start:start+len(rr)]
            for j in range(k):
                rj = rr[ll == j]
                if not len(rj):
                    continue
                m = call[rj] & support[j]
                w = np.divide(1.0, v[rj], out=np.zeros(m.shape, np.float64), where=m)
                diff = x[rj].astype(np.float64) - centers[j]
                loss += float(np.sum(w * diff * diff, dtype=np.float64))
        score = loss + (int(support.sum()) + k - 1) * math.log(max(2, nobs))
        if best is None or score < best[0]:
            best = (score, assigned.copy(), centers.copy(), support.copy())
    if best is None:
        diagnostic(3, 0, len(rows), 0, burden[rows], 0.08, 0.0)
        diagnostic(4, 0, 0, 0, [], 9.0, 0.0)
        return labels_out
    _, assigned, centers, support = best
    k = len(centers)
    diagnostic(3, len(rows), len(rows), len(rows), burden[rows], 0.08, 1.0)
    mixed = np.zeros(len(rows), bool)
    improvements = []
    screened = 0
    for z, row in enumerate(rows):
        best_improve = 0.0
        did_screen = False
        for a in range(k):
            for c in range(a + 1, k):
                m = call[row] & support[a] & support[c] & support[assigned[z]]
                if m.sum() < minimum:
                    continue
                did_screen = True
                w = 1.0 / v[row, m].astype(np.float64)
                xx = x[row, m].astype(np.float64)
                ca, cb = centers[a, m], centers[c, m]
                diff = ca - cb
                denom = np.sum(w * diff * diff)
                alpha = 0.5 if denom == 0 else float(np.clip(np.sum(w * diff * (xx - cb)) / denom, 0.2, 0.8))
                mixture = alpha * ca + (1-alpha) * cb
                single = centers[assigned[z], m]
                improvement = float(np.sum(w * ((xx - single)**2 - (xx - mixture)**2)))
                best_improve = max(best_improve, improvement)
        screened += int(did_screen)
        if did_screen:
            improvements.append(best_improve)
        mixed[z] = best_improve > 9.0
    diagnostic(4, screened, len(rows), mixed.sum(), improvements, 9.0, float(mixed.sum()) / len(rows))
    assigned[mixed] = -1
    counts = np.bincount(assigned[assigned >= 0], minlength=k)
    assigned[np.isin(assigned, np.flatnonzero(counts < 3))] = -1
    surviving = [j for j in range(k) if np.any(assigned == j)]
    surviving.sort(key=lambda j: int(np.min(rows[assigned == j])))
    for new, old in enumerate(surviving):
        labels_out[rows[assigned == old]] = new
    return labels_out


def history_score(x, v, h, labels, calibration, order, chrom):
    ids = np.unique(labels[labels >= 0]).astype(np.int64)
    scores = np.full(len(ids), np.nan, np.float64)
    groups = []
    for ch in np.unique(chrom[order]):
        ix = order[chrom[order] == ch]
        for start in range(0, len(ix), 5):
            groups.append((ch, start // 5, ix[start:start+5]))
    # np.unique chromosome order agrees with the canonical lexicographic order.
    observed_counts = []
    eligible_clones = 0
    for ci, label in enumerate(ids):
        if not calibration['ref'].any():
            continue
        members = np.flatnonzero(labels == label)
        values = []
        variances = []
        keys = []
        for ch, index, bins in groups:
            num = 0.0
            den = 0.0
            for j in bins:
                good = members[h[members, j]]
                if len(good):
                    w = 1.0 / v[good, j].astype(np.float64)
                    num += float(np.sum(w * x[good, j], dtype=np.float64))
                    den += float(np.sum(w, dtype=np.float64))
            if den > 0:
                values.append(num / den)
                variances.append(1.0 / den)
                keys.append((ch, index))
        if len(values) > 128:
            take = np.floor(np.arange(128) * (len(values)-1) / 127).astype(int)
            values = [values[j] for j in take]
            variances = [variances[j] for j in take]
            keys = [keys[j] for j in take]
        observed_counts.append(len(values))
        if len(values) < 6:
            continue
        eligible_clones += 1
        xx = np.asarray(values, np.float64)
        vv = np.asarray(variances, np.float64)
        resets = np.ones(len(xx), bool)
        for j in range(1, len(xx)):
            resets[j] = keys[j][0] != keys[j-1][0] or keys[j][1] != keys[j-1][1] + 1
        q = np.arange(1, 9, dtype=np.float64)
        purities = np.repeat(np.array([0.6, 0.8, 1.0]), 17)
        offsets = np.tile(np.arange(-8, 9, dtype=np.float64) / 4.0, 3)
        means = offsets[:, None] + np.log2((2*(1-purities[:, None]) + purities[:, None]*q[None, :]) / 2.0)
        ratios = []
        for eta in (0.75, 1.5, 3.0):
            likelihoods = []
            for q0 in (2.0, 4.0):
                logpi = -eta * np.abs(q - q0)
                logpi -= logsumexp(logpi)
                logtrans = (-3.0 * (q[:, None] != q[None, :])
                            - eta * np.abs(q[None, :] - q[:, None])
                            - 0.25 * eta * np.abs(q[None, :] - q0))
                logtrans -= logsumexp(logtrans, axis=1)[:, None]
                alpha = None
                total = np.zeros(51, np.float64)
                for j in range(len(xx)):
                    var = vv[j] + 0.01
                    emission = -0.1 * (math.log(2 * math.pi * var) + (xx[j] - means)**2 / var)
                    if resets[j]:
                        if alpha is not None:
                            total += logsumexp(alpha, axis=1)
                        alpha = logpi[None, :] + emission
                    else:
                        alpha = logsumexp(alpha[:, :, None] + logtrans[None, :, :], axis=1) + emission
                total += logsumexp(alpha, axis=1)
                likelihoods.append(float(logsumexp(total) - math.log(51)))
            ratios.append(likelihoods[1] - likelihoods[0])
        rr = np.asarray(ratios)
        if not np.isfinite(rr).all():
            continue
        if np.ptp(xx) <= 0.10 or (np.min(rr) <= 0 <= np.max(rr)) or np.ptp(rr) > 2:
            scores[ci] = 0.5
        else:
            scores[ci] = 0.25 + 0.5 * expit(float(np.mean(rr)))
    finite = np.isfinite(scores)
    diagnostic(5, eligible_clones, len(ids), int(finite.sum()), scores[finite], 0.0, 0.0)
    return ids, scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    with np.load(args.input, allow_pickle=False) as data:
        counts, mask, groups, gene_order, order, chrom = axes(data)
        s, _ = counts.shape
        b = len(groups)
        if s == 0 or b == 0:
            x = np.zeros((s, b), np.float32)
            call = np.zeros((s, b), bool)
            labels = np.full(s, -1, np.int64)
            ref = np.zeros(s, bool)
            ids = np.empty(0, np.int64)
            scores = np.empty(0, np.float64)
        else:
            eligible, d = depth(counts, mask, gene_order)
            supplied = np.asarray(data['reference_mask'], dtype=bool)
            calibration = select_calibration(counts, mask, groups, gene_order, order, chrom, supplied, eligible, d)
            call = calibration['call']
            ref = calibration['ref']
            u, v = calibration['u'], calibration['v']
            theta = genomic(u, v, call, order, chrom)
            diffstats = []
            changed = 0
            for i in range(s):
                if np.any(call[i]):
                    delta = np.abs(theta[i, call[i]].astype(np.float64) - u[i, call[i]])
                    diffstats.append(float(np.mean(delta)))
                    changed += int(np.any(delta > 0))
            diagnostic(1, int(call.any(axis=1).sum()), int(call.any(axis=1).sum()), changed, diffstats, 0.0, float(np.mean(diffstats)) if diffstats else 0.0)
            del calibration['u'], u
            x = spatial_pool(data, theta, v, call, eligible)
            del theta
            labels = fit_clones(x, v, call, ref)
            ids, scores = history_score(x, v, calibration['history'], labels, calibration, order, chrom)
            x[~call] = 0.0
            if not np.isfinite(x[call]).all() or np.isinf(scores).any():
                raise ValueError('nonfinite output')
        np.savez_compressed(args.output, relative_cna=x, callable_mask=call, clone_labels=labels,
                            wgd_clone_ids=ids, wgd_score=scores, normal_reference_mask=ref)


if __name__ == '__main__':
    main()
