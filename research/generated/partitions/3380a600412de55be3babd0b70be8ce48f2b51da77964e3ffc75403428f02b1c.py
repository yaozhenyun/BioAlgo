import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree
from scipy.special import ndtri


def partition(obs):
    counts = np.asarray(obs['counts'], dtype=float)
    n, g = counts.shape
    labels = np.full(n, -1, dtype=np.int64)
    normal = np.asarray(obs['reference_mask'], dtype=bool).copy()
    marked = bool(normal.any())
    chrom = np.asarray(obs['bin_chromosomes'])
    gb = np.asarray(obs['gene_to_bin'], dtype=np.int64)
    if n < 6 or g == 0 or chrom.size == 0 or normal.all():
        return labels, normal
    mapped = (gb >= 0) & (gb < chrom.size)
    if not mapped.any():
        return labels, normal
    ok = np.asarray(obs['count_mask'], dtype=bool) & np.isfinite(counts) & (counts >= 0)
    c = np.where(ok, counts, 0.)
    lib = c.sum(axis=1)
    gene_rate = c.sum(axis=0) / np.maximum(ok.sum(axis=0), 1)
    expected = ok @ gene_rate
    has_depth = (lib > 0) & (expected > 0)
    if not has_depth.any():
        return labels, normal
    factor = np.ones(n)
    factor[has_depth] = lib[has_depth] / expected[has_depth]
    factor /= np.median(factor[has_depth])
    y = np.log1p(c / np.maximum(factor[:, None], 1.e-8))
    guse = mapped & (ok & has_depth[:, None]).any(axis=0) & (gene_rate > 0)
    genes = np.flatnonzero(guse)
    bin_counts = np.bincount(gb[genes], minlength=chrom.size)
    bins = np.flatnonzero(bin_counts >= 2)
    p = bins.size
    if p < 2:
        return labels, normal
    lookup = np.full(chrom.size, -1, dtype=int)
    lookup[bins] = np.arange(p)
    genes = genes[lookup[gb[genes]] >= 0]
    genes = genes[np.argsort(gb[genes], kind='stable')]
    starts = np.r_[0, np.flatnonzero(np.diff(gb[genes])) + 1]
    half = (np.arange(genes.size) - np.repeat(starts, np.diff(np.r_[starts, genes.size]))) % 2
    _, ch = np.unique(chrom, return_inverse=True)
    _, sec = np.unique(np.asarray(obs['section_ids']), return_inverse=True)
    ns = int(sec.max()) + 1

    def average(a, b):
        return np.divide(a, b, out=np.zeros_like(a, dtype=float), where=b > 0)

    def gene_view(h):
        j = genes[half == h]
        good = ok[:, j] & has_depth[:, None]
        value = y[:, j] * good
        mu = average(value.sum(axis=0), good.sum(axis=0))
        if marked:
            r = good[normal].sum(axis=0)
            mu = np.where(r >= 2, average(value[normal].sum(axis=0), r), mu)
        mat = sparse.csr_matrix((np.ones(j.size), (lookup[gb[j]], np.arange(j.size))), shape=(p, j.size))
        num = (mat @ ((value - mu) * good).T).T
        den = (mat @ good.astype(float).T).T
        a = average(num, den)
        present = den > 0
        a -= average((a * present).sum(axis=1), present.sum(axis=1))[:, None]
        return np.where(present, a, np.nan)

    a, b = gene_view(0), gene_view(1)
    enough = max(2, int(np.ceil(.40 * p)))
    usable = has_depth & (np.isfinite(a).sum(axis=1) >= enough) & (np.isfinite(b).sum(axis=1) >= enough)
    work = np.flatnonzero(usable & ~normal)
    if work.size < 6 or (marked and (usable & normal).sum() < 2):
        return labels, normal

    # Bin array order is genomic order within a chromosome. An empty bin
    # breaks a run; no smoothing or corroboration window crosses that break.
    fine, coarse, windows, window_ch, left, right = [], [], [], [], [], []
    for c_id in np.unique(ch[bins]):
        track = lookup[np.flatnonzero(ch == c_id)]
        edges = np.flatnonzero(track < 0)
        for l, r in zip(np.r_[-1, edges] + 1, np.r_[edges, track.size]):
            run = track[l:r]
            q = run.size
            if q == 0:
                continue
            fine.extend(run[max(0, k - 1):min(q, k + 2)] for k in range(q))
            coarse.extend(run[k:k + 4] for k in range(0, q, 4))
            left.extend(run[:-1])
            right.extend(run[1:])
            for w in sorted({2, 3, 4, 6, 8, 12, q}):
                if 2 <= w <= q:
                    for k in sorted(set(range(0, q - w + 1, max(1, w // 3))) | {q - w}):
                        windows.append(run[k:k + w])
                        window_ch.append(c_id)
    if not windows:
        return labels, normal

    def indicator(rows):
        length = np.array([len(r) for r in rows], dtype=int)
        mat = sparse.csr_matrix((np.ones(length.sum()), (np.repeat(np.arange(length.size), length), np.concatenate(rows))), shape=(length.size, p))
        return mat, length

    H, widths = indicator(windows)
    window_ch = np.asarray(window_ch)
    left, right = np.asarray(left, dtype=int), np.asarray(right, dtype=int)
    scan_z = max(2.5, float(ndtri(1. - .15 / (2 * widths.size))))

    xy0 = np.asarray(obs['coordinates'], dtype=float)
    loc = np.asarray(obs['spatial_valid_mask'], dtype=bool) & np.isfinite(xy0).all(axis=1)
    xy = np.zeros((n, 2))
    peripheral = np.zeros(n, dtype=bool)
    rows, cols, ww = [], [], []
    for s in np.unique(sec[work]):
        ids = work[(sec[work] == s) & loc[work]]
        if ids.size < 2:
            continue
        u = xy0[ids] - np.median(xy0[ids], axis=0)
        u = np.clip(u / np.maximum(np.std(u, axis=0), 1.e-12), -4., 4.)
        xy[ids] = u - u.mean(axis=0)
        radius = np.sum(xy[ids] ** 2, axis=1)
        if np.ptp(radius) > 1.e-10:
            peripheral[ids] = radius > np.quantile(radius, .75)
        k = min(8, ids.size)
        dist, nbr = cKDTree(xy0[ids]).query(xy0[ids], k=k)
        positive = dist[dist > 0]
        floor = .1 * np.median(positive) if positive.size else 1.
        bandwidth = np.maximum(dist[:, min(3, k - 1)], floor)
        w = np.exp(-.5 * (dist / bandwidth[:, None]) ** 2) * (ids[nbr] != ids[:, None])
        rows.append(np.repeat(ids, k))
        cols.append(ids[nbr].ravel())
        ww.append(w.ravel())
    scale_xy = np.mean(np.sum(xy[work] ** 2, axis=1))
    if scale_xy > 1.e-12:
        xy *= np.sqrt(.20 / scale_xy)
    else:
        xy[:] = 0.
    aa = np.nan_to_num(a, nan=0.)
    va = np.isfinite(a).astype(float)
    if rows:
        G = sparse.csr_matrix((np.concatenate(ww), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
        weight = G @ va
        sm = average(G @ aa, weight)
        den = .60 * va + .40 * (weight > 0)
        za = average(.60 * aa + .40 * sm, den)
    else:
        za, den = aa, va

    def scaled_features(blocks, budget):
        mat, _ = indicator(blocks)
        mass = (mat @ den.T).T
        val = average((mat @ (za * den).T).T, mass)
        present = mass[work] > 0
        z = val[work]
        mean = average((z * present).sum(axis=0), present.sum(axis=0))
        z = (z - mean) * present
        sd = np.sqrt(average((z * z).sum(axis=0), present.sum(axis=0)))
        z = np.clip(z / np.maximum(sd, .06), -5., 5.)
        z -= z.mean(axis=0)
        energy = np.mean(np.sum(z * z, axis=1))
        return z * np.sqrt(budget / energy) if energy > 1.e-12 else np.zeros_like(z)

    X = np.zeros((n, len(fine) + len(coarse)))
    X[work] = np.column_stack((scaled_features(fine, .40), scaled_features(coarse, .40)))
    xa = np.sum(X * X, axis=1)
    ya = np.sum(xy * xy, axis=1)

    def coordinate_centers(i, fallback=None):
        j = i[loc[i]]
        sc = sec[j]
        m = np.bincount(sc, minlength=ns)
        total = np.column_stack([np.bincount(sc, weights=xy[j, k], minlength=ns) for k in range(2)])
        center = average(total, m[:, None])
        if fallback is not None:
            center[m == 0] = fallback[m == 0]
        return m, center

    def loss(i):
        if i.size == 0:
            return 0.
        z = X[i].mean(axis=0)
        m, u = coordinate_centers(i)
        return max(0., float(xa[i].sum() - i.size * (z @ z) + ya[i].sum() - np.sum(m[:, None] * u * u)))

    # L1 and charge are both TOTAL squared distance. Each extra group
    # costs charge, not charge times its membership. Nonnegative fitting
    # error bounds the saving for any proposed split by the parent loss.
    L1 = loss(work)
    nw = work.size
    charge = max(.025 * L1, (1.5 + .60 * np.log1p(nw)) * (L1 / nw), 1.e-9)
    min_group = max(6, int(np.ceil(.012 * nw)))

    raw = [(np.nan_to_num(z, nan=0.), np.isfinite(z)) for z in (a, b)]

    def bin_stats(view, i):
        z, present = view
        v = z[i]
        k = present[i].sum(axis=0)
        mu = average(v.sum(axis=0), k)
        ss = np.maximum(0., (v * v).sum(axis=0) - k * mu * mu)
        var = average(ss, np.maximum(k - 1, 1))
        return k, mu, var

    def contrast(i, j):
        i, j = i[usable[i]], j[usable[j]]
        accum = np.zeros((2, 3, p))
        for s in np.intersect1d(sec[i], sec[j]):
            ii, jj = i[sec[i] == s], j[sec[j] == s]
            if ii.size < 2 or jj.size < 2:
                continue
            for h in range(2):
                x, u, vx = bin_stats(raw[h], ii)
                y, v, vy = bin_stats(raw[h], jj)
                w = average(x * y, x + y) * ((x >= 2) & (y >= 2))
                # Variance inflation is a guard against spatial pseudoreplication,
                # not a claim that spots or neighboring bins are independent.
                var = 2. * (average(np.maximum(vx, .025 ** 2), x) + average(np.maximum(vy, .025 ** 2), y))
                accum[h, 0] += w
                accum[h, 1] += w * (u - v)
                accum[h, 2] += w * w * var
        w = accum[:, 0]
        d = average(accum[:, 1], w)
        se = np.sqrt(average(accum[:, 2], w * w) + .012 ** 2)
        return d, se, w > 0

    def corroborate(profile, level):
        # level 0: candidate split; 1: supplied anchor; 2: inferred anchor.
        d, se, present = profile
        shared = present.all(axis=0)
        if shared.sum() < max(2, int(np.ceil(.35 * p))):
            return 0.
        avail = np.asarray(H @ shared.astype(float)).ravel()
        mu = average(H @ (d * shared).T, avail[:, None])
        # Average SE rather than dividing it by sqrt(window length).
        err = average(H @ (se * shared).T, avail[:, None])
        z = average(np.abs(mu), err)
        tau = np.full(2, (.040, .055, .070)[level])
        adj = shared[left] & shared[right]
        if adj.sum() >= 4:
            tau = np.maximum(tau, 1.30 * np.median(np.abs(d[:, left[adj]] - d[:, right[adj]]), axis=1))
        pos = H @ (shared & (d[0] > .25 * tau[0]) & (d[1] > .25 * tau[1])).astype(float)
        neg = H @ (shared & (d[0] < -.25 * tau[0]) & (d[1] < -.25 * tau[1])).astype(float)
        coherence = np.where(mu[:, 0] > 0, pos, neg)
        hit = (avail >= np.maximum(2, np.ceil(.75 * widths))) & (coherence >= np.ceil(.70 * avail))
        hit &= (mu[:, 0] * mu[:, 1] > 0) & (np.abs(mu) >= tau).all(axis=1)
        hit &= (z[:, 0] >= scan_z + .15 * level) & (z[:, 1] >= 2.15 + .25 * level)
        if not hit.any():
            return 0.
        if level == 2 and np.unique(window_ch[hit]).size == 1:
            long_strong = hit & (coherence >= 4) & (z.min(axis=1) >= 3.5) & (np.abs(mu).min(axis=1) >= .11)
            if not long_strong.any():
                return 0.
        return float(np.max(z[hit].min(axis=1)))

    def propose(i, parent_loss):
        if i.size < 2 * min_group or parent_loss <= charge:
            return None
        q = X[i] - X[i].mean(axis=0)
        residual = q.copy()
        projections = []
        for _ in range(2):
            j = int(np.argmax(np.sum(residual * residual, axis=0)))
            t = residual[:, j].copy()
            for _ in range(7):
                scale = np.linalg.norm(t)
                if scale <= 1.e-10:
                    break
                t = residual @ (residual.T @ (t / scale))
            scale = np.linalg.norm(t)
            if scale <= 1.e-10:
                break
            t /= scale
            projections.append((t, (.30, .50, .70)))
            residual -= np.outer(t, t @ residual)
        projections.extend((t, (.50,)) for t in (xy[i, 0], xy[i, 1], np.sum(q * q, axis=1)))
        _, fallback = coordinate_centers(i)
        candidates = {}
        loc_i = loc[i]

        def remember(mask):
            if not mask[0]:
                mask = ~mask
            key = np.packbits(mask).tobytes()
            if key in candidates:
                return candidates[key][0]
            j, k = i[mask], i[~mask]
            if min(j.size, k.size) < min_group:
                return np.inf
            cost = loss(j) + loss(k)
            candidates[key] = (cost, j, k)
            return cost

        for t, fractions in projections:
            if np.ptp(t) <= 1.e-10:
                continue
            order = np.argsort(t, kind='stable')
            for f in fractions:
                cut = min(i.size - min_group, max(min_group, int(f * i.size)))
                mask = np.zeros(i.size, dtype=bool)
                mask[order[:cut]] = True
                cost = remember(mask)
                for _ in range(8):
                    j, k = i[mask], i[~mask]
                    cj, ck = X[j].mean(axis=0), X[k].mean(axis=0)
                    _, uj = coordinate_centers(j, fallback)
                    _, uk = coordinate_centers(k, fallback)
                    # Difference of squared distances; terms independent of
                    # the candidate group cancel. Coordinates only compare
                    # each spot with a centroid in its own section.
                    delta = X[i] @ (2. * (ck - cj)) + (cj @ cj - ck @ ck)
                    dj, dk = xy[i] - uj[sec[i]], xy[i] - uk[sec[i]]
                    delta += loc_i * np.sum(dj * dj - dk * dk, axis=1)
                    nxt = np.where(delta == 0, mask, delta < 0)
                    if np.array_equal(nxt, mask):
                        break
                    new_cost = remember(nxt)
                    if new_cost >= cost - 1.e-10:
                        break
                    mask, cost = nxt, new_cost
        viable = sorted((v for v in candidates.values() if parent_loss - v[0] > charge), key=lambda v: v[0])
        for _, j, k in viable[:16]:
            if corroborate(contrast(j, k), 0) > 0:
                return j, k
        return None

    # Parents precede children; retaining memberships permits an independently
    # supported broad population to survive an unconvincing finer cut.
    nodes = [work]
    children = [None]
    cursor = 0
    while cursor < len(nodes):
        pair = propose(nodes[cursor], loss(nodes[cursor])) if L1 > charge else None
        if pair is not None:
            children[cursor] = (len(nodes), len(nodes) + 1)
            nodes.extend(pair)
            children.extend((None, None))
        cursor += 1

    if not marked:
        leaves = [i for i, child in zip(nodes, children) if child is None]
        if len(leaves) < 2:
            return labels, normal

        def anchor_score(i):
            # An orientation prior, not evidence that a large clone is normal.
            loc_n = int(loc[i].sum())
            outer = (peripheral[i].sum() + 1.) / (loc_n + 4.)
            return np.log(i.size / nw) + 2.0 * (outer - .25)

        ranked = sorted(leaves, key=anchor_score, reverse=True)
        anchor = ranked[0]
        if anchor.size < max(min_group, .20 * nw) or anchor_score(anchor) - anchor_score(ranked[1]) < .12:
            return labels, normal
        normal[anchor] = True

    ref = np.flatnonzero(normal & usable)
    level = 1 if marked else 2

    def supported(i):
        if i.size < min_group:
            return None
        profile = contrast(i, ref)
        score = corroborate(profile, level)
        return (i, profile, score, loss(i)) if score > 0 else None

    accepted = [None] * len(nodes)
    for k in range(len(nodes) - 1, -1, -1):
        child = children[k]
        groups = [] if child is None else accepted[child[0]] + accepted[child[1]]
        if not groups:
            i = nodes[k][~normal[nodes[k]]]
            group = supported(i)
            if group is not None:
                groups = [group]
        accepted[k] = groups
    groups = accepted[0]
    if not groups:
        if not marked:
            normal[:] = False
        return labels, normal

    def distinct(u, v):
        du, su, vu = u[1]
        dv, sv, vv = v[1]
        shared = (vu & vv).all(axis=0)
        if shared.sum() < max(2, int(np.ceil(.35 * p))):
            return False
        if np.sum(du[:, shared] ** 2) < np.sum(dv[:, shared] ** 2):
            du, dv, su, sv = dv, du, sv, su
        # Reconstruct the weaker profile from the stronger one with one
        # amplitude per view. A sibling needs a replicated genomic residual.
        alpha = average(np.sum(du[:, shared] * dv[:, shared], axis=1), np.sum(du[:, shared] ** 2, axis=1))
        residual = dv - alpha[:, None] * du
        se = np.sqrt(sv ** 2 + (alpha[:, None] * su) ** 2)
        return corroborate((residual, se, np.broadcast_to(shared, residual.shape)), 0) > 0

    # Coalesce the least separated pair first. A merge may not turn an
    # independently supported membership into a call on unsupported spots.
    while len(groups) > 1:
        best = None
        cheapest = np.inf
        for j, u in enumerate(groups):
            for k in range(j + 1, len(groups)):
                v = groups[k]
                union = np.concatenate((u[0], v[0]))
                gain = loss(union) - u[3] - v[3]
                if gain < cheapest and (gain <= charge or not distinct(u, v)):
                    best, cheapest = (j, k, union), gain
        if best is None:
            break
        j, k, union = best
        merged = supported(union)
        if merged is None:
            # Keep the better-supported original group; the other remains
            # unresolved rather than being attached by nearest centroid.
            merged = max((groups[j], groups[k]), key=lambda u: (u[2], u[0].size))
        groups[j] = merged
        del groups[k]
    for k, group in enumerate(groups):
        labels[group[0]] = k
    return labels, normal
