import argparse
import json

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import logsumexp


ROW_TILE = 32
BIN_TILE = 128
GENE_TILE = 256
POOL = 16
KEEP = 6
CHANGE = 1e-6


def diagnostic(stage, mechanism_id, **values):
    fields = {'stage': stage, 'mechanism_id': mechanism_id}
    for key, value in values.items():
        if isinstance(value, (int, np.integer)):
            fields[key] = int(value)
        elif np.isfinite(value):
            fields[key] = float(value)
    print('[bioalgo-diagnostic] ' + json.dumps(fields, allow_nan=False), flush=True)


def slices(n, size):
    for lo in range(0, n, size):
        yield slice(lo, min(lo + size, n))


def genome(archive):
    b = len(archive['bin_ids'])
    chrom = archive['bin_chromosomes']
    starts, ends = archive['bin_starts'], archive['bin_ends']
    order = np.lexsort((np.arange(b), ends, starts, chrom))
    breaks = np.flatnonzero(chrom[order[1:]] != chrom[order[:-1]]) + 1
    chromosomes = [x for x in np.split(order, breaks) if x.size]
    blocks = []
    block_chromosomes = []
    inverse = np.empty(b, dtype=np.intp)
    for bins in chromosomes:
        lo = len(blocks)
        for part in slices(len(bins), 4):
            bb = bins[part]
            inverse[bb] = len(blocks)
            blocks.append(bb)
        block_chromosomes.append(slice(lo, len(blocks)))
    mapping = archive['gene_to_bin']
    gene_order = np.lexsort((archive['gene_ids'], mapping))
    offsets = np.searchsorted(mapping[gene_order], np.arange(b + 1))
    groups = []
    lo = 0
    while lo < b:
        hi = np.searchsorted(offsets, offsets[lo] + GENE_TILE, side='right') - 1
        groups.append((slice(lo, hi), gene_order[offsets[lo]:offsets[hi]],
                       offsets[lo:hi] - offsets[lo]))
        lo = hi
    return b, chromosomes, blocks, block_chromosomes, inverse, groups


def bin_counts(counts, mask, b, groups):
    y = np.empty((len(counts), b), dtype=np.float64)
    m = np.empty(y.shape, dtype=np.uint8)
    for rows in slices(len(counts), ROW_TILE):
        for bins, genes, first in groups:
            obs = mask[rows, genes]
            y[rows, bins] = np.add.reduceat(np.where(obs, counts[rows, genes], 0),
                                            first, axis=1, dtype=np.float64)
            m[rows, bins] = np.add.reduceat(obs, first, axis=1, dtype=np.uint8)
    return y, m


def gene_fit(counts, mask, groups, rows, w, exposure, prior, strength, support=False):
    q = np.empty(counts.shape[1], dtype=np.float64)
    seen = np.zeros(q.shape, dtype=bool) if support else None
    for _, genes, _ in groups:
        num = np.zeros(len(genes), dtype=np.float64)
        den = np.zeros_like(num)
        have = np.zeros(len(genes), dtype=bool) if support else None
        for tile in slices(len(rows), ROW_TILE):
            r = rows[tile]
            key = np.ix_(r, genes)
            obs = mask[key]
            num += np.sum(w[r, None] * np.where(obs, counts[key], 0), axis=0)
            den += np.sum((w[r] * exposure[r])[:, None] * obs, axis=0)
            if support:
                have |= obs.any(axis=0)
        q[genes] = (strength * prior[genes] + num) / (strength + den)
        if support:
            seen[genes] = have
            q[genes[~have]] = prior[genes[~have]]
    return q, seen


def residuals(mask, groups, depth, y, m, call, q, reference_genes=None):
    expected = np.empty(y.shape, dtype=np.float64)
    history_ok = np.empty(y.shape, dtype=bool) if reference_genes is not None else None
    for rows in slices(len(y), ROW_TILE):
        for bins, genes, first in groups:
            obs = mask[rows, genes]
            expected[rows, bins] = np.add.reduceat(obs * q[genes], first, axis=1)
            if history_ok is not None:
                ns = np.add.reduceat(obs & reference_genes[genes], first, axis=1,
                                     dtype=np.uint8)
                history_ok[rows, bins] = call[rows, bins] & (2 * ns >= m[rows, bins])
    mass = expected.sum(axis=1)
    d = np.divide(depth, mass, out=np.zeros_like(depth), where=depth > 0)
    x = np.empty_like(expected)
    for rows in slices(len(y), ROW_TILE):
        for bins in slices(y.shape[1], BIN_TILE):
            key = rows, bins
            buf = expected[key]
            buf *= d[rows, None]
            raw = np.log2((y[key] + 0.5) / (buf + 0.5))
            x[key] = np.where(call[key], np.clip(raw, -3, 3), np.nan)
            mm = m[key]
            buf[:] = (mm / (mm + 5.0)) * (buf / (buf + 3.0))
    return x, expected, d, history_ok


def genomic_smooth(x, u, call, chromosomes, report=False):
    z = np.empty_like(x)
    eligible = selected = changed = 0
    abs_change = 0.0
    for rows in slices(len(x), ROW_TILE):
        for chrom in chromosomes:
            for part in slices(len(chrom), BIN_TILE):
                bins = chrom[part]
                here = call[rows, bins]
                own = 3.0 * u[rows, bins]
                raw = x[rows, bins]
                denom = own.copy()
                num = own * np.where(here, raw, 0.0)
                for step in (-2, -1, 1, 2):
                    lo = max(part.start, -step)
                    hi = min(part.stop, len(chrom) - step)
                    if lo >= hi:
                        continue
                    loc = slice(lo - part.start, hi - part.start)
                    nb = chrom[lo + step:hi + step]
                    ok = here[:, loc] & call[rows, nb]
                    if abs(step) == 2:
                        mid = step // 2
                        ok &= call[rows, chrom[lo + mid:hi + mid]]
                    w = np.where(ok, (3 - abs(step)) * u[rows, nb], 0.0)
                    denom[:, loc] += w
                    num[:, loc] += w * np.where(ok, x[rows, nb], 0.0)
                result = np.divide(num, denom, out=np.full_like(num, np.nan), where=here)
                # The exact singleton formula is the identity, without rounding from division.
                result = np.where(here & (denom == own), raw, result)
                z[rows, bins] = result
                if report:
                    diff = np.abs(result[here] - raw[here])
                    eligible += np.count_nonzero(here)
                    selected += np.count_nonzero(denom > own)
                    changed += np.count_nonzero(diff > CHANGE)
                    abs_change += diff.sum()
    if report:
        report_update(1, eligible, selected, changed, abs_change)
    return z


def block_value(x, valid=None):
    xx = x if valid is None else np.where(valid, x, np.nan)
    n = np.count_nonzero(np.isfinite(xx), axis=1)
    ordered = np.sort(xx, axis=1)
    rows = np.arange(len(x))
    n_safe = np.maximum(n, 1)
    med = (ordered[rows, (n_safe - 1) // 2] + ordered[rows, n_safe // 2]) * 0.5
    return np.where(n >= (xx.shape[1] + 1) // 2, med, np.nan)


def profiles(x, blocks):
    v = np.empty((len(x), len(blocks)), dtype=np.float64)
    for f, bins in enumerate(blocks):
        v[:, f] = block_value(x[:, bins])
    return v


def prototype(v, rows, minimum):
    p = np.full(v.shape[1], np.nan)
    for f in range(v.shape[1]):
        col = v[rows, f]
        finite = col[np.isfinite(col)]
        if len(finite) >= minimum:
            p[f] = np.median(finite)
    return p


def summaries(stat):
    if not len(stat):
        return {}
    return dict(statistic_min=np.min(stat), statistic_median=np.median(stat),
                statistic_max=np.max(stat))


def select_reference(v, positive, supplied):
    f = v.shape[1]
    chosen = np.zeros(len(v), dtype=bool)
    stats = []
    threshold = {}
    selected = 0
    if supplied.any():
        chosen = positive & supplied
        rows = np.flatnonzero(chosen)
        if len(rows) >= 4:
            p = prototype(v, rows, 1)
            measured = []
            for row in rows:
                delta = np.abs(v[row] - p)
                good = delta[np.isfinite(delta)]
                if len(good) >= max(2, (f + 3) // 4):
                    measured.append(row)
                    stats.append(np.median(good))
            if stats:
                middle = np.median(stats)
                cutoff = middle + max(0.18, 3 * 1.4826 * np.median(np.abs(stats - middle)))
                rejected = np.asarray(stats) > cutoff
                chosen[np.asarray(measured)[rejected]] = False
                selected = np.count_nonzero(rejected)
                threshold = {'threshold': cutoff}
    else:
        scored_rows = []
        for row in np.flatnonzero(positive):
            values = np.abs(v[row, np.isfinite(v[row])])
            n = len(values)
            if n >= max(2, (f + 1) // 2):
                k = min(4, n)
                stats.append(np.mean(np.partition(values, n - k)[-k:]))
                scored_rows.append(row)
        if stats:
            score = np.asarray(stats)
            low, high = score <= 0.16, score >= 0.30
            if (np.count_nonzero(low) >= 8 and np.count_nonzero(high) >= 4
                    and np.median(score[high]) - np.median(score[low]) >= 0.20):
                chosen[np.asarray(scored_rows)[low]] = True
                selected = np.count_nonzero(low)
            threshold = {'threshold': 0.16}
    diagnostic('intervention', 0, eligible=len(stats), selected=selected, changed=selected,
               **threshold, **summaries(stats))
    return chosen


def shared_calibration(counts, mask, groups, y, m, depth, call, chromosomes, blocks, supplied):
    rows = np.flatnonzero(depth > 0)
    w = np.zeros_like(depth)
    w[rows] = np.minimum(1.0, np.median(depth[rows]) / depth[rows])
    e = np.zeros_like(depth)
    e[rows] = depth[rows] / np.sum(m[rows] if len(rows) <= ROW_TILE else m.sum(axis=1)[rows, None], axis=1)
    q0, _ = gene_fit(counts, mask, groups, rows, w, e, np.ones(counts.shape[1]), 25.0)
    x0, u0, d0, _ = residuals(mask, groups, depth, y, m, call, q0)
    z0 = genomic_smooth(x0, u0, call, chromosomes)
    del x0, u0
    pilot = profiles(z0, blocks)
    del z0
    used = select_reference(pilot, depth > 0, supplied)
    refs = np.flatnonzero(used)
    if len(refs):
        q, seen = gene_fit(counts, mask, groups, refs, w, d0, q0, 10.0, support=True)
    else:
        q, seen = q0, np.zeros_like(q0, dtype=bool)
    logq = np.log2(q)
    center = np.median(logq)
    diagnostic('baseline', 0, reference_count=len(refs), genes=len(q), median=center,
               mad=np.median(np.abs(logq - center)), zero_genes=np.count_nonzero(q == 0))
    return used, q, seen


def patch_features(rgb, x, y, radius):
    px = rgb[max(y - radius, 0):y + radius + 1, max(x - radius, 0):x + radius + 1]
    n = px.shape[0] * px.shape[1]
    if 2 * n < (2 * radius + 1) ** 2:
        return None
    od = -np.log((px.astype(np.float64) + 1.0) / 256.0)
    tissue = od.mean(axis=2) >= 0.08
    if 4 * np.count_nonzero(tissue) < n:
        return None
    horizontal = tissue[:, :-1] & tissue[:, 1:]
    vertical = tissue[:-1] & tissue[1:]
    edges = np.count_nonzero(horizontal) + np.count_nonzero(vertical)
    if not edges:
        return None
    h = np.clip(od @ np.array([0.65, 0.70, 0.29]), 0, 2) * 0.5
    ee = np.clip(od @ np.array([0.07, 0.99, 0.11]), 0, 2) * 0.5
    hp, ep = h[tissue], ee[tissue]
    grad = (np.abs(h[:, 1:] - h[:, :-1])[horizontal].sum()
            + np.abs(h[1:] - h[:-1])[vertical].sum()) / edges
    return hp.mean(), ep.mean(), hp.std(), ep.std(), grad, np.mean(hp >= 0.5)


def image_features(archive, s):
    features = np.full((s, 12), np.nan)
    if bool(archive['image_available']):
        rgb = archive['image_rgb']
        if rgb.size:
            xy = archive['image_coordinates']
            active = archive['image_mask'] & np.isfinite(xy).all(axis=1)
            for i in np.flatnonzero(active):
                x, y = np.floor(xy[i] + 0.5)
                if 0 <= x < rgb.shape[1] and 0 <= y < rgb.shape[0]:
                    small = patch_features(rgb, int(x), int(y), 6)
                    if small is not None:
                        large = patch_features(rgb, int(x), int(y), 15)
                        if large is not None:
                            features[i] = small + large
    valid = np.isfinite(features[:, 0])
    diagnostic('branch_coverage', 3, selected=np.count_nonzero(valid), eligible=s)
    return features, valid


def euclidean(q, xy):
    diff = xy - q
    return np.hypot(diff[:, 0], diff[:, 1])


def exact_scan(row, ids, xy, k):
    best = np.empty(0, dtype=np.intp)
    dist = np.empty(0, dtype=xy.dtype)
    for tile in slices(len(ids), 4096):
        candidates = np.arange(tile.start, tile.stop)
        candidates = candidates[candidates != row]
        d = euclidean(xy[row], xy[candidates])
        candidates = np.concatenate((best, candidates))
        d = np.concatenate((dist, d))
        order = np.lexsort((ids[candidates], d))[:k]
        best, dist = candidates[order], d[order]
    return ids[best], dist


def spatial_pools(archive, depth, features, im_valid):
    coords = np.asarray(archive['coordinates'], dtype=np.float64)
    active = archive.get('spatial_valid_mask', np.ones(len(depth), dtype=bool))
    ids = np.flatnonzero(active & (depth > 0) & np.isfinite(coords).all(axis=1))
    sections = archive['section_ids'][ids]
    sort = np.argsort(sections, kind='stable')
    ids, sections = ids[sort], sections[sort]
    pool = np.full((len(depth), POOL), -1, dtype=np.intp)
    attenuation = np.ones(pool.shape, dtype=np.float64)
    rank = np.tile(np.arange(POOL, dtype=np.intp), (len(depth), 1))
    splits = np.flatnonzero(sections[1:] != sections[:-1]) + 1
    for same in np.split(ids, splits):
        n = len(same)
        if n < 2:
            continue
        xy = coords[same]
        wide = np.abs(xy).max() > 1e150
        if wide:
            xy = xy.astype(np.longdouble)
        tree = cKDTree(xy) if n > POOL + 1 and not wide else None
        k = min(POOL, n - 1)
        for query in slices(n, 128):
            if tree is not None:
                td, ti = tree.query(xy[query], k=min(n, POOL + 2), eps=0)
            for off, local in enumerate(range(query.start, query.stop)):
                row = same[local]
                if tree is None:
                    nbr, dist = exact_scan(local, same, xy, k)
                else:
                    near = ti[off] != local
                    tdrow, cand = td[off, near], ti[off, near]
                    kth = tdrow[k - 1]
                    # Query one additional nonself point and complete boundary ties by scan.
                    if kth < 1e-150 or tdrow[k] <= kth * (1 + 16 * np.finfo(float).eps):
                        nbr, dist = exact_scan(local, same, xy, k)
                    else:
                        d = euclidean(xy[local], xy[cand])
                        order = np.lexsort((same[cand], d))[:k]
                        nbr, dist = same[cand[order]], d[order]
                h = max(np.median(dist), 1e-12)
                pool[row, :k] = nbr
                attenuation[row, :k] = h / (dist + h)
                if im_valid[row]:
                    pair = im_valid[nbr]
                    if pair.any():
                        cost = dist / (dist + h)
                        image_distance = np.mean(np.abs(features[nbr[pair]] - features[row]), axis=1)
                        if np.any(image_distance > 0):
                            cost[pair] += 0.65 * image_distance
                            rank[row, :k] = np.lexsort((nbr, cost))
    return pool, attenuation, rank


def report_update(mech, eligible, selected, changed, total_abs):
    diagnostic('intervention', mech, eligible=eligible, selected=selected, changed=changed,
               threshold=CHANGE, **({'mean_absolute_change': total_abs / eligible} if eligible else {}))


def donor_update(rows, bins, z, u, call, used, pool, attenuation, rank, block_view=None,
                 block_ids=None):
    key = np.ix_(rows, bins)
    own = z[key]
    called = call[key]
    n = np.zeros(own.shape, dtype=np.uint8)
    codes = np.zeros(own.shape, dtype=np.uint32)
    dtype = np.longdouble if np.any(attenuation[rows] < 1e-250) else np.float64
    numerator = np.zeros(own.shape, dtype=dtype)
    denom = np.zeros_like(numerator)
    if block_view is not None:
        pv = block_view[np.ix_(rows, block_ids)]
    crossings = compared = 0
    for step in range(POOL):
        r = rank[rows, step] if rank is not None else np.full(len(rows), step, dtype=np.intp)
        donor = pool[rows, r]
        safe = np.maximum(donor, 0)
        compatible = (donor >= 0) & (used[safe] == used[rows])
        if not compatible.any():
            continue
        ix = np.ix_(safe, bins)
        dz = z[ix]
        good = (compatible[:, None] & called & call[ix] & (n < KEEP)
                & (np.abs(dz - own) <= 0.45))
        w = np.where(good, u[ix].astype(dtype, copy=False) * attenuation[rows, r, None], 0.0)
        denom += w
        numerator += w * np.where(good, dz, 0.0)
        n += good
        codes = np.where(good, (codes << 4) | r.astype(np.uint32)[:, None], codes)
        if block_view is not None:
            dv = block_view[np.ix_(safe, block_ids)]
            defined = good & np.isfinite(pv) & np.isfinite(dv)
            compared += np.count_nonzero(defined)
            crossings += np.count_nonzero(defined & (np.abs(pv - dv) > 0.30))
    a = 0.65 * (1.0 - u[key])
    mean = np.divide(numerator, denom, out=np.zeros_like(numerator), where=n > 0)
    value = np.where(n > 0, (1 - a) * own + a * mean, own).astype(np.float32)
    return value, n, codes, crossings, compared


def spatial_estimate(z, u, call, used, genome_blocks, block_ids, pools, im_valid):
    pool, attenuation, rank = pools
    out = z.astype(np.float32)
    pre = profiles(z, genome_blocks)
    eligible = np.count_nonzero(call)
    image_eligible = image_selected = image_changed = 0
    selected = changed = crossings = compared = 0
    total_abs = image_abs = 0.0
    for tile in slices(len(z), ROW_TILE):
        rows = np.arange(tile.start, tile.stop)
        image_eligible += np.count_nonzero(call[rows[im_valid[rows]]])
        rows = rows[pool[rows, 0] >= 0]
        if not len(rows):
            continue
        reranked = np.any(rank[rows] != np.arange(POOL), axis=1)
        for g in slices(z.shape[1], BIN_TILE):
            bins = np.arange(g.start, g.stop)
            key = np.ix_(rows, bins)
            updated, n, codes, cross, comp = donor_update(
                rows, bins, z, u, call, used, pool, attenuation, rank, pre, block_ids[bins])
            called = call[key]
            delta = np.abs(updated[called].astype(np.float64) - out[key][called])
            selected += np.count_nonzero(n)
            changed += np.count_nonzero(delta > CHANGE)
            total_abs += delta.sum()
            crossings += cross
            compared += comp
            out[key] = updated
            if reranked.any():
                control, plain_n, plain_codes, _, _ = donor_update(
                    rows[reranked], bins, z, u, call, used, pool, attenuation, None)
                qc = called[reranked]
                image_selected += np.count_nonzero(qc & ((n[reranked] != plain_n)
                                                          | (codes[reranked] != plain_codes)))
                di = np.abs(updated[reranked][qc].astype(np.float64) - control[qc])
                image_changed += np.count_nonzero(di > CHANGE)
                image_abs += di.sum()
    report_update(2, eligible, selected, changed, total_abs)
    report_update(3, image_eligible, image_selected, image_changed, image_abs)
    diagnostic('branch_applied', 2, selected=crossings, entries=compared)
    return out


PART_MARGIN = 0.005  # normalized squared log2-expression loss


def partition_bins(blocks):
    paired = [bins for bins in blocks if len(bins) >= 2]
    if len(paired) > 64:
        paired = [paired[j] for j in np.linspace(0, len(paired) - 1, 64, dtype=np.intp)]
    halves = np.full((2, len(paired), 2), -1, dtype=np.intp)
    for j, bins in enumerate(paired):
        for h in (0, 1):
            part = bins[h::2]
            halves[h, j, :len(part)] = part
    return halves


def partition_features(rows, x, y, support, halves):
    shape = (2, len(rows), halves.shape[1])
    v, p = np.empty(shape, np.float32), np.empty(shape, np.float32)
    for tile in slices(len(rows), ROW_TILE):
        for h in (0, 1):
            first, second = halves[h].T
            a, b = np.ix_(rows[tile], first), np.ix_(rows[tile], np.maximum(second, 0))
            xa, xb = x[a], x[b]
            pa = support[a] & np.isfinite(xa)
            pb = support[b] & np.isfinite(xb) & (second >= 0)
            # At most two entries per half. A storage zero with weight zero
            # is missing, distinct from an observed zero with positive weight.
            n = pa.astype(np.int8) + pb
            count = np.where(pa, y[a], 0.0) + np.where(pb, y[b], 0.0)
            v[h, tile] = (np.where(pa, xa, 0.0) + np.where(pb, xb, 0.0)) / np.maximum(n, 1)
            p[h, tile] = np.where(n > 0, 1.0 / (0.20**2 + 1.0 / ((1.0 + count) * np.log(2.0)**2)), 0.0)
    return v, p


def partition_center(v, p, rows):
    w = p[rows]
    return np.divide((v[rows] * w).sum(axis=0), w.sum(axis=0),
                     out=np.full(v.shape[1], np.nan, dtype=np.float32),
                     where=np.count_nonzero(w, axis=0) >= 4)


def partition_gain(v, p, templates):
    # All alternatives in this comparison share exactly the same blocks and denominator.
    common = np.all(np.isfinite(templates), axis=0)
    w = p[:, common]
    total = w.sum(axis=1, keepdims=True)
    good = (np.count_nonzero(w, axis=1) >= 2) & (total[:, 0] > 0)
    t = templates[:, common]
    # Loss(zero) - Loss(template), evaluated without forming rows x templates x blocks.
    gain = 2.0 * ((w * v[:, common]) @ t.T) - w @ (t * t).T
    gain /= np.where(total > 0, total, 1.0)
    return gain, good


def partition_split(v, p, train, held, parent):
    if len(train) < 8 or len(held) < 8:
        return None
    va, wa = v[0, train], p[0, train]
    totals = wa.sum(axis=0)
    n = np.count_nonzero(wa, axis=0)
    center = np.where(np.isfinite(parent[0]), parent[0], 0.0)
    seed_stat = ((wa * (va - center)**2).sum(axis=0) - n) / np.maximum(totals, 1e-12)
    seed_stat[n < 8] = -np.inf
    j = int(np.argmax(seed_stat))
    if not np.isfinite(seed_stat[j]):
        return None
    avail = np.flatnonzero(wa[:, j] > 0)
    order = avail[np.argsort(va[avail, j], kind='stable')]
    nseed = max(4, len(order) // 4)
    seeds = (train[order[:nseed]], train[order[-nseed:]])
    a = np.stack([partition_center(v[0], p[0], rows) for rows in seeds])
    for _ in range(2):
        loss_gain, good = partition_gain(va, wa, a)
        gap = loss_gain[:, 1] - loss_gain[:, 0]
        children = (train[good & (gap < 0)], train[good & (gap > 0)])
        if min(map(len, children)) < 4:
            return None
        a = np.stack([partition_center(v[0], p[0], rows) for rows in children])
    b = np.stack([partition_center(v[1], p[1], rows) for rows in children])
    centers = np.stack((a, b), axis=1)  # child x view x block
    gains, supported = [], []
    for h in (0, 1):
        models = np.concatenate((centers[:, h], parent[h:h + 1]), axis=0)
        g, ok = partition_gain(v[h, held], p[h, held], models)
        gains.append(g)
        supported.append(ok)
    common = supported[0] & supported[1]
    result = []
    for c in (0, 1):
        other = 1 - c
        routed = supported[0] & (gains[0][:, c] > gains[0][:, other])
        tested = common & routed
        agreed = tested.copy()
        for g in gains:
            agreed &= (g[:, c] - g[:, other] > PART_MARGIN) & (g[:, c] - g[:, 2] > PART_MARGIN)
        replicated = np.count_nonzero(agreed)
        if replicated < 4 or 2 * replicated < np.count_nonzero(tested):
            return None
        result.append((children[c], held[routed], centers[c]))
    return result


def partition_fit(v, p):
    n = v.shape[1]
    folded = (np.arange(n) % (2 if n < 24 else 3)) == 1
    train, held = np.flatnonzero(~folded), np.flatnonzero(folded)
    center = np.stack([partition_center(v[h], p[h], train) for h in (0, 1)])
    pending = [(train, held, center)]
    leaves = []
    while pending:
        train, held, center = pending.pop()
        if len(leaves) + len(pending) + 1 < 16:
            split = partition_split(v, p, train, held, center)
            if split is not None:
                pending.extend(reversed(split))
                continue
        supported = np.ones(len(held), dtype=bool)
        for h in (0, 1):
            g, ok = partition_gain(v[h, held], p[h, held], center[h:h + 1])
            supported &= ok & (g[:, 0] > PART_MARGIN)
        if np.count_nonzero(supported) >= 4:
            leaves.append(center)
        else:
            # A rejected leaf still occupies a tree slot, so pruning cannot
            # increase the number of attempted splits beyond the tree budget.
            leaves.append(None)
    return [center for center in leaves if center is not None]


def partition_report(eligible, blocks, *, adequate=0, compared=0, fitted=0,
                     concordant=0, assigned=0):
    # Structural coverage uses a block denominator, not the assignment row denominator.
    diagnostic('branch_coverage', 4, selected=sum(len(bins) >= 2 for bins in blocks),
               eligible=len(blocks))
    # The statistic slots carry named aggregate counters (see design.md), not quantiles.
    diagnostic('intervention', 4, selected=compared, eligible=eligible, changed=assigned,
               statistic_min=fitted, statistic_median=concordant, statistic_max=adequate,
               threshold=PART_MARGIN)


def clone_partition(x, y, call, ok, depth, blocks, used):
    labels = np.full(len(x), -1, dtype=np.int32)
    candidates = np.flatnonzero((depth > 0) & ~used)
    halves = partition_bins(blocks)
    n = len(candidates)
    if n == 0 or halves.shape[1] < 2:
        partition_report(n, blocks)
        return labels, 0
    support = call if ok is None else ok
    fitted = []
    if n >= 8:
        sample = candidates[np.linspace(0, n - 1, min(2048, n), dtype=np.intp)]
        v, p = partition_features(sample, x, y, support, halves)
        fitted = partition_fit(v, p)
        del v, p, sample
    k = len(fitted)
    templates = np.stack(fitted, axis=1) if k else None  # view x template x block
    adequate = compared = 0
    sizes = np.zeros(k, dtype=np.intp)
    for tile in slices(n, ROW_TILE):
        rows = candidates[tile]
        v, p = partition_features(rows, x, y, support, halves)
        adequate += np.count_nonzero(np.all(np.count_nonzero(p > 0, axis=2) >= 2, axis=0))
        if templates is None:
            continue
        bests, eligible, passes = [], [], []
        for h in (0, 1):
            gain, good = partition_gain(v[h], p[h], templates[h])
            best = np.argmax(gain, axis=1)
            win = gain[np.arange(len(rows)), best]
            passed = good & (win > PART_MARGIN)
            if k > 1:
                runner = np.partition(gain, k - 2, axis=1)[:, k - 2]
                passed &= (win - runner > PART_MARGIN)
            bests.append(best)
            eligible.append(good)
            passes.append(passed)
        compared += np.count_nonzero(eligible[0] & eligible[1])
        accept = passes[0] & passes[1] & (bests[0] == bests[1])
        labels[rows[accept]] = bests[0][accept]
        sizes += np.bincount(bests[0][accept], minlength=k)
    # Use index -1 as the final unmapped entry. Do not rescore rejected memberships.
    retained = sizes >= 4
    k_final = int(np.count_nonzero(retained))
    remap = np.full(k + 1, -1, dtype=np.int32)
    remap[np.flatnonzero(retained)] = np.arange(k_final, dtype=np.int32)
    for tile in slices(len(labels), ROW_TILE):
        labels[tile] = remap[labels[tile]]
    partition_report(n, blocks, adequate=adequate, compared=compared, fitted=k,
                     concordant=sizes.sum(), assigned=sizes[retained].sum())
    return labels, k_final


def markov(values, middle):
    initial = np.exp(-1.3 * np.abs(values - middle))
    initial /= initial.sum()
    t = np.exp(-1.2 * np.abs(values[:, None] - values[None, :]))
    np.fill_diagonal(t, 0.0)
    t *= 0.08 / t.sum(axis=1, keepdims=True)
    np.fill_diagonal(t, 0.92)
    return initial, t


def history_model(doubled):
    a = np.arange(1, 7)
    pa, ta = markov(a, 2)
    if doubled:
        j = np.arange(-3, 4)
        pj, tj = markov(j, 0)
        copy = 2 * a[:, None] + j[None, :]
    else:
        pj, tj = np.ones(1), np.ones((1, 1))
        copy = a[:, None]
    valid = (copy >= 1) & (copy <= 12)
    start = pa[:, None] * pj[None, :] * valid
    start /= start.sum()
    destination_mass = ta @ valid.astype(float) @ tj.T
    return np.where(valid, copy, 1), valid, start, ta.T.copy(), tj, destination_mass


def log_history(t, s, chrom_blocks, model, ancestral_baseline):
    copy, valid, start, at, jt, destination_mass = model
    alpha = np.tile(np.repeat(np.median(t[np.isfinite(t)]) + np.arange(-3, 4) * 0.2, 3), 3)
    p = np.tile([0.75, 0.9, 1.0], 21)[:, None, None]
    beta = np.repeat([0.8, 1.0, 1.2], 21)[:, None, None]
    mu = alpha[:, None, None] + beta * np.log2((1 - p) + p * copy / ancestral_baseline)
    ll = np.zeros(63)
    log_normal = 0.5 * np.log(2 * np.pi)
    for chrom in chrom_blocks:
        if not np.any(np.isfinite(t[chrom])):
            continue
        mass = np.broadcast_to(start, mu.shape)
        for f in range(chrom.start, chrom.stop):
            if f != chrom.start:
                mass = (at @ (mass / destination_mass) @ jt) * valid
            if np.isfinite(t[f]):
                emission = -0.5 * ((t[f] - mu) / s[f]) ** 2 - np.log(s[f]) - log_normal
                emission[:, ~valid] = -np.inf
                shift = emission.max(axis=(1, 2))
                mass = mass * np.exp(emission - shift[:, None, None])
                norm = mass.sum(axis=(1, 2))
                ll += shift + np.log(norm)
                mass /= norm[:, None, None]
    return logsumexp(ll.reshape(3, 21), axis=1) - np.log(21)


def wgd_scores(labels, k, reference, x, ok, blocks, chrom_blocks):
    scores = np.full(k, np.nan, dtype=np.float64)
    margins = []
    attempted = attempted_blocks = attempted_chromosomes = 0
    if k and np.count_nonzero(reference) >= 2:
        models = history_model(False), history_model(True)
        for clone in range(k):
            members = np.flatnonzero(labels == clone)
            minimum = max(3, (len(members) + 1) // 2)
            t = np.full(len(blocks), np.nan)
            s = np.full_like(t, np.nan)
            for f, bins in enumerate(blocks):
                key = np.ix_(members, bins)
                bv = block_value(x[key], ok[key])
                bv = bv[np.isfinite(bv)]
                n = len(bv)
                if n >= minimum:
                    center = np.median(bv)
                    t[f] = center
                    s[f] = 0.12 + 0.12 / np.sqrt(n) + 0.5 * min(
                        0.6, 1.4826 * np.median(np.abs(bv - center)))
            usable = np.count_nonzero(np.isfinite(t))
            nchrom = sum(np.any(np.isfinite(t[chrom])) for chrom in chrom_blocks)
            if usable < 8 or nchrom < 2:
                continue
            attempted += 1
            attempted_blocks += usable
            attempted_chromosomes += nchrom
            l0 = log_history(t, s, chrom_blocks, models[0], 2)
            l1 = log_history(t, s, chrom_blocks, models[1], 4)
            odds = (l1 - l0) / max(1.0, np.sqrt(usable / 4))
            eta = odds.min() if odds.min() > 0 else (odds.max() if odds.max() < 0 else 0.0)
            margins.append(eta)
            scores[clone] = 1.0 / (1.0 + np.exp(-np.clip(eta, -4, 4)))
    finite = scores[np.isfinite(scores)]
    # j=0 gives exactly the H0 ladder, so the supported within-fit null is 0.5.
    # Count changes in score availability, from initial NaN to any finite probability.
    report = dict(eligible=k, selected=attempted, changed=finite.size,
                  statistic_min=attempted_chromosomes, statistic_max=attempted_blocks)
    if attempted:
        finite_margins = [margin for margin in margins if np.isfinite(margin)]
        if finite_margins:
            report['statistic_median'] = np.median(finite_margins)
        report['mean_absolute_change'] = np.abs(finite - 0.5).sum() / k
    diagnostic('intervention', 5, **report)
    return scores


def infer(archive):
    counts = archive['counts']
    observed = archive['count_mask']
    s = len(counts)
    supplied = archive.get('reference_mask', np.zeros(s, dtype=bool))
    b, chromosomes, blocks, chrom_blocks, block_ids, groups = genome(archive)
    y, m = bin_counts(counts, observed, b, groups)
    depth = y.sum(axis=1)
    call = (m > 0) & (depth[:, None] > 0)
    features, image_valid = image_features(archive, s)
    if np.any(depth > 0):
        reference, q, reference_genes = shared_calibration(
            counts, observed, groups, y, m, depth, call, chromosomes, blocks, supplied)
        support = reference_genes if np.count_nonzero(reference) >= 2 else None
        x, u, _, ok = residuals(observed, groups, depth, y, m, call, q, support)
        labels, k = clone_partition(x, y, call, ok, depth, blocks, reference)
        del counts, observed, y, m
        z = genomic_smooth(x, u, call, chromosomes, report=True)
        pools = spatial_pools(archive, depth, features, image_valid)
        del features
        cna = spatial_estimate(z, u, call, reference, blocks, block_ids, pools, image_valid)
        del pools, u, z
        scores = wgd_scores(labels, k, reference, x, ok, blocks, chrom_blocks)
    else:
        del counts, observed, y, m, features
        cna = np.full(call.shape, np.nan, dtype=np.float32)
        reference = np.zeros(s, dtype=bool)
        labels = np.full(s, -1, dtype=np.int32)
        k = 0
        diagnostic('intervention', 0, selected=0, eligible=0, changed=0)
        diagnostic('baseline', 0, reference_count=0, genes=sum(len(g) for _, g, _ in groups))
        for mechanism in (1, 2, 3):
            report_update(mechanism, 0, 0, 0, 0.0)
        diagnostic('branch_applied', 2, selected=0, entries=0)
        partition_report(0, blocks)
        scores = wgd_scores(labels, k, reference, None, None, blocks, chrom_blocks)
    return dict(relative_cna=cna, callable_mask=call, clone_labels=labels,
                wgd_clone_ids=np.arange(k, dtype=np.int32), wgd_score=scores,
                normal_reference_mask=reference)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    with np.load(args.input, allow_pickle=False) as observations:
        predictions = infer(observations)
    with open(args.output, 'wb') as result:
        np.savez_compressed(result, **predictions)


if __name__ == '__main__':
    main()
