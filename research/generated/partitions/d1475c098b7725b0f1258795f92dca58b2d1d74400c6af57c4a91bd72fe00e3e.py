import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from sklearn.cluster import ward_tree


def report_membership(name, labels):
    pass


def partition(obs):
    counts = np.asarray(obs['counts'])
    mask = np.asarray(obs['count_mask'], dtype=bool)
    n, ng = counts.shape
    ref = np.asarray(obs['reference_mask'], dtype=bool).copy()
    marked = bool(ref.any())
    proposed = np.full(n, -1, dtype=np.int64)
    result = proposed.copy()

    def finish():
        result[ref] = -1
        report_membership('confirmed', result.copy())
        return result, ref

    def early():
        report_membership('proposed', proposed.copy())
        return finish()

    def div(a, b):
        a, b = np.broadcast_arrays(a, b)
        return np.divide(a, b, out=np.zeros(a.shape, dtype=float), where=b > 0)

    def read(cols):
        x = counts[:, cols].astype(float, copy=False)
        h = mask[:, cols] & np.isfinite(x) & (x >= 0)
        return np.where(h, x, 0.), h

    chrom = np.asarray(obs['bin_chromosomes'])
    B = len(chrom)
    if n == 0 or ng == 0 or B < 3 or ref.all():
        return early()
    _, chrom = np.unique(chrom, return_inverse=True)
    order = np.argsort(chrom, kind='stable')
    inverse = np.empty(B, dtype=int)
    inverse[order] = np.arange(B)
    chrom = chrom[order]
    cuts = np.r_[0, np.flatnonzero(chrom[1:] != chrom[:-1]) + 1, B]
    lo = np.repeat(cuts[:-1], np.diff(cuts))
    hi = np.repeat(cuts[1:], np.diff(cuts))
    mapping = np.asarray(obs['gene_to_bin'], dtype=int)
    genes = np.flatnonzero((mapping >= 0) & (mapping < B))
    bins = inverse[mapping[genes]]
    order = np.argsort(bins, kind='stable')
    genes, bins = genes[order], bins[order]
    ptr = np.searchsorted(bins, np.arange(B + 1))
    if np.count_nonzero(np.diff(ptr)) < 3:
        return early()

    total = np.zeros(n)
    coverage = np.zeros(n)
    for a in range(0, ng, 256):
        x, h = read(slice(a, a + 256))
        total += x.sum(axis=1)
        coverage += h.sum(axis=1)
    if not (total > 0).any():
        return early()
    depth = div(total, coverage)
    initial = np.clip(depth / np.median(depth[total > 0]), .06, 30.)
    abundance = np.zeros(ng)
    expected = np.zeros(n)
    for a in range(0, ng, 256):
        sl = slice(a, a + 256)
        x, h = read(sl)
        abundance[sl] = div((x / initial[:, None]).sum(axis=0), h.sum(axis=0))
        expected += h @ abundance[sl]
    scale = div(total, expected)
    if not (scale > 0).any():
        return early()
    scale = np.clip(scale / np.median(scale[scale > 0]), .06, 30.)

    # Interleave the abundance ranks in each bin to build disjoint panels.
    F = np.zeros((n, 2, B))
    H = np.zeros(F.shape, dtype=bool)
    for b in np.flatnonzero(np.diff(ptr)):
        g = genes[ptr[b]:ptr[b + 1]]
        g = g[np.argsort(-abundance[g], kind='stable')]
        for f in range(2):
            panel = g[(f - b) % 2::2]
            num, den = np.zeros(n), np.zeros(n)
            for a in range(0, len(panel), 256):
                c = panel[a:a + 256]
                x, h = read(c)
                y = np.log1p(1.5 * x / scale[:, None])
                k = h.sum(axis=0)
                mu = div(y.sum(axis=0), k)
                var = div((y * y).sum(axis=0), k) - mu * mu
                if marked:
                    kr = h[ref].sum(axis=0)
                    mu = div(y[ref].sum(axis=0) + 5 * mu, kr + 5)
                w = np.sqrt(div(abundance[c], abundance[c] + .55))
                w *= (var > 1.e-8) & (k >= 3)
                num += (np.clip(y - mu, -3., 3.) * h) @ w
                den += h @ w
            F[:, f, b] = div(num, den)
            H[:, f, b] = den > 1.e-8

    _, sec = np.unique(np.asarray(obs['section_ids']), return_inverse=True)
    sections = [np.flatnonzero(sec == s) for s in np.unique(sec)]
    if marked:
        center = div(F[ref].sum(axis=0), H[ref].sum(axis=0))
        for ids in sections:
            rr = ids[ref[ids]]
            if rr.size:
                hr = H[rr].sum(axis=0)
                offset = div(F[rr].sum(axis=0) - hr * center, hr + 8.)
                F[ids] = np.where(H[ids], F[ids] - offset, 0.)
    med = np.ma.median(np.ma.array(F, mask=~H), axis=-1).filled(0.)
    F = np.where(H, F - .65 * med[..., None], 0.)
    active = H.any(axis=(0, 1))
    usable = (total > 0) & (H.any(axis=1).sum(axis=1) >= max(2, int(np.ceil(.14 * active.sum()))))
    eligible = usable & ~ref
    if active.sum() < 3 or eligible.sum() < 5:
        return early()

    def pref(x):
        return np.concatenate((np.zeros(x.shape[:-1] + (1,)), np.cumsum(x, axis=-1)), axis=-1)

    def gmean(x, h, radius):
        l = np.maximum(lo, np.arange(B) - radius)
        r = np.minimum(hi, np.arange(B) + radius + 1)
        sx, sh = pref(x * h), pref(h)
        den = sh[..., r] - sh[..., l]
        return div(sx[..., r] - sx[..., l], den), den > 0

    xy = np.asarray(obs['coordinates'], dtype=float)
    spatial = np.asarray(obs['spatial_valid_mask'], dtype=bool) & np.isfinite(xy).all(axis=1)
    rows, cols, weights = [], [], []
    for ids in sections:
        # Estimate physical spacing before removing known normals, so an
        # intervening strip of normals does not create long artificial edges.
        q = ids[spatial[ids] & usable[ids]]
        if len(q) < 2:
            continue
        k = min(9, len(q))
        dd, jj = cKDTree(xy[q]).query(xy[q], k=k)
        local = dd[:, min(k - 1, 3)]
        typical = np.median(local[local > 0]) if (local > 0).any() else 1.
        rad = np.maximum(local, .35 * typical)
        ii = np.broadcast_to(np.arange(len(q))[:, None], jj.shape)
        rel = dd / np.maximum(rad[:, None], rad[jj])
        keep = (ii != jj) & (rel <= 2.8) & ~ref[q[ii]] & ~ref[q[jj]]
        rows.append(q[ii[keep]])
        cols.append(q[jj[keep]])
        weights.append(np.exp(-rel[keep] ** 2))
    G = sparse.csr_matrix((n, n), dtype=float)
    if rows:
        G = sparse.csr_matrix((np.concatenate(weights), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
        G = G.maximum(G.T).tocsr()
    deg = np.asarray(G.sum(axis=1)).ravel()
    P = sparse.diags(div(1., deg)) @ G

    def diffuse(x, h, coef):
        px, ph = P @ x, P @ h
        sx, sh = coef[0] * x + coef[1] * px, coef[0] * h + coef[1] * ph
        if coef[2]:
            sx += coef[2] * (P @ px)
            sh += coef[2] * (P @ ph)
        return div(sx, sh), sh > 0

    D, DH = diffuse(F.sum(axis=1), H.sum(axis=1).astype(float), (.43, .41, .16))
    short, hs = gmean(D, DH, 1)
    broad, hb = gmean(D, DH, 3)
    J, JH = diffuse(F[:, 0], H[:, 0].astype(float), (.80, .20, 0.))
    sharp, hj = gmean(J, JH, 1)
    wide, hw = gmean(J, JH, 3)

    def block(x, h, floor):
        c = np.where(h, x - div(np.where(h, x, 0.).sum(axis=0), h.sum(axis=0)), 0.)
        z = c / np.maximum(np.sqrt(np.mean(c * c, axis=0)), floor)
        rms = np.sqrt(np.mean(np.sum(z * z, axis=1)))
        return z / rms if rms > 1.e-7 else None

    regions = []

    def tree_cut(ids, geo, fine):
        m = len(ids)
        minimum = max(5, int(np.ceil(.10 * m))) if fine else max(5, min(15, int(np.ceil(.009 * m))))
        if m < 2 * minimum:
            return [ids]
        views = [(sharp, hj, .049, .56), (wide, hw, .042, .24)] if fine else [(short, hs, .045, .49), (broad, hb, .039, .28)]
        blocks = [(block(x[ids], h[ids], floor), w) for x, h, floor, w in views]
        if geo:
            z = xy[ids]
            blocks.append((block(z, np.ones(z.shape, dtype=bool), 1.e-10), .20 if fine else .23))
        # A nonconstant block has mean squared row norm one. Its weight
        # multiplies its squared distance, not its number of columns.
        parts = [np.sqrt(w) * x for x, w in blocks if x is not None]
        if not parts:
            return [ids]
        X = np.ascontiguousarray(np.concatenate(parts, axis=1))
        X -= X.mean(axis=0)
        xx = (X * X).sum(axis=1)
        baseline = xx.sum()
        graph = G[ids][:, ids] if geo else None
        if graph is not None and graph.nnz:
            mass = np.asarray(graph.sum(axis=1)).ravel()
            Q = sparse.diags(div(1., mass)) @ graph
            edge_error = np.median(np.maximum(0., xx + Q @ xx - 2 * (X * (Q @ X)).sum(axis=1))[mass > 0])
        else:
            edge_error = .13 * baseline / m
        cost = max((.100 if fine else .035) * baseline, (1.6 + .65 * np.log1p(m)) * edge_error)
        # Every extra group costs 'cost' in Ward SSE units. Even a perfect
        # partition saves at most the entire one-group loss.
        if baseline <= cost + 1.e-10:
            return [ids]
        children, _, _, _, dist = ward_tree(X, connectivity=graph if graph is not None and graph.nnz else None, return_distance=True)
        inc = .5 * dist ** 2
        size = np.ones(2 * m - 1, dtype=int)
        loss = np.zeros(2 * m - 1)
        fit = loss.copy()
        split = np.zeros(len(loss), dtype=bool)
        for u, (a, b) in enumerate(children, m):
            size[u] = size[a] + size[b]
            loss[u] = loss[a] + loss[b] + inc[u - m]
            alt = fit[a] + fit[b] + cost
            split[u] = min(size[a], size[b]) >= minimum and alt < loss[u] - 1.e-10
            fit[u] = alt if split[u] else loss[u]

        def members(u):
            todo, out = [u], []
            while todo:
                v = todo.pop()
                if v < m:
                    out.append(v)
                else:
                    todo.extend(children[v - m])
            return ids[np.sort(out)]

        todo, out = [2 * m - 2], []
        while todo:
            u = todo.pop()
            if split[u]:
                if not fine:
                    regions.append(members(u))
                a, b = children[u - m]
                todo.extend((b, a))
            else:
                out.append(members(u))
        return out

    populations = []

    def propose(ids, geo):
        if len(ids) < 5:
            return
        for parent in tree_cut(ids, geo, False):
            regions.append(parent)
            # No genomic witness, reference template, or sibling scan is
            # required to expose this provisional boundary to the runner.
            populations.extend(tree_cut(parent, geo, True))

    for ids in sections:
        q = ids[spatial[ids] & eligible[ids]]
        if len(q):
            nc, comp = connected_components(G[q][:, q], directed=False)
            ix = np.argsort(comp, kind='stable')
            for c in np.split(q[ix], np.searchsorted(comp[ix], np.arange(1, nc))):
                propose(c, True)
        propose(ids[~spatial[ids] & eligible[ids]], False)
    for k, ids in enumerate(populations):
        proposed[ids] = k
    report_membership('proposed', proposed.copy())
    if not populations:
        return finish()

    # All tissue and boundary witnesses below use the unsmoothed RNA panels.
    # Block shuffles are coherence comparators, not post-selection p-values.
    windows = set()
    for l, r in zip(cuts[:-1], cuts[1:]):
        for length in {2, 3, 5, 8, 13, 21, r - l}:
            if 2 <= length <= r - l:
                windows.update((a, a + length) for a in range(l, r - length + 1, max(1, length // 9)))
                windows.add((r - length, r))
    if not windows:
        return finish()
    L, R = np.asarray(sorted(windows), dtype=int).T
    span = R - L
    wc = chrom[L]
    wstart = np.r_[0, np.flatnonzero(wc[1:] != wc[:-1]) + 1]

    prior_h = H[usable].sum(axis=0)
    prior_mu = div(F[usable].sum(axis=0), prior_h)
    prior = np.clip(div((F[usable] ** 2).sum(axis=0), prior_h) - prior_mu ** 2, .008, .5)

    def moment(ids):
        x = F[ids]
        return np.stack((x.sum(axis=0), (x * x).sum(axis=0), H[ids].sum(axis=0)))

    def stats(m):
        s, ss, h = m
        mu = div(s, h)
        var = div(np.maximum(0., ss - s * mu) + 5 * prior, np.maximum(h - 1, 0) + 5)
        return mu, var, h

    def contrast(a, b):
        mu, va, ha = a
        mv, vb, hb = b
        ok = (ha >= 2) & (hb >= 1)
        d = mu - mv
        offset = np.ma.median(np.ma.array(d, mask=~ok), axis=-1).filled(0.)
        d = np.where(ok, d - .75 * offset[:, None], 0.)
        e = np.sqrt(va * (div(1.65, ha) + .022) + vb * (div(1.65, hb) + .022) + .018 ** 2)
        return d, e, ok

    def scan(profile, orders=None):
        d, e, ok = profile
        if orders is None:
            v, err, h = d[None], e[None], ok[None]
        else:
            v, err, h = (x[:, orders].transpose(1, 0, 2) for x in profile)

        def roll(x):
            p = pref(x)
            return p[..., R] - p[..., L]

        nn = roll(h)
        mean = div(roll(v * h), nn)
        se = np.sqrt(div(roll(err ** 2 * h), nn) * (.38 + div(.62, nn)))
        sign = np.where(mean[:, :1] >= 0, 1., -1.)
        agree = np.where(sign > 0, roll((v > .021) & h), roll((v < -.021) & h))
        valid = (nn >= np.maximum(2., .5 * span)) & (agree >= np.maximum(2., .54 * nn))
        effect = mean * sign
        score = np.minimum(div(effect, se), effect / .030).min(axis=1)
        score = np.where(valid.all(axis=1), np.maximum(score, 0.), 0.)
        return score * (1 + .09 * np.minimum(1., (span - 2) / 4.)), mean

    moments = np.array([moment(ids) for ids in populations])
    summaries = [stats(x) for x in moments]
    K = len(populations)
    pr = np.array([sec[ids[0]] for ids in populations])
    rr = np.flatnonzero(ref & usable)
    anchors, alternatives = [], []
    if not marked:
        h = moments[:, 2].sum(axis=1)
        sig, sh = gmean(div(moments[:, 0].sum(axis=1), h), h > 0, 2)
        sizes = np.array([len(ids) for ids in populations], dtype=float)
        w = np.sqrt(sizes[:, None])
        center = .65 * np.ma.median(np.ma.array(sig, mask=~sh), axis=0).filled(0.)
        center += .35 * div((sig * w * sh).sum(axis=0), (sh * w).sum(axis=0))
        dev = div((np.abs(sig - center) * sh).sum(axis=1), sh.sum(axis=1))
        dispersion = np.array([np.mean(np.abs(short[ids] - short[ids].mean(axis=0))) for ids in populations])
        rate = dev + .19 * dispersion + .023 * np.sqrt(np.median(sizes) / sizes) + .05 * (1. - sh.mean(axis=1))
        ranked = np.argsort(rate, kind='stable')
        a = int(ranked[0])

        def similar(k, j):
            common = sh[k] & sh[j]
            if common.sum() < max(3, .45 * active.sum()):
                return False
            rms = np.sqrt(np.mean((sig[k, common] - sig[j, common]) ** 2))
            return rms < .047 and scan(contrast(summaries[k], summaries[j]))[0].max() < 1.35

        anchors = [a]
        for k in map(int, ranked[1:]):
            if similar(k, a):
                anchors.append(k)
            elif rate[k] <= rate[a] + .010 and (sh[k] & sh[a]).sum() >= max(3, .45 * active.sum()):
                alternatives.append(k)
        rr = np.concatenate([populations[k] for k in anchors])
    candidates = sorted(set(range(K)) - set(anchors))
    if not len(rr):
        return finish()
    if not candidates:
        if not marked and not alternatives:
            ref[rr] = True
        return finish()
    baseline = stats(moment(rr))
    local_sections = np.unique(sec[rr])
    profiles = {k: contrast(summaries[k], baseline) for k in candidates}
    alt_profiles = {(k, a): contrast(summaries[k], summaries[a]) for k in candidates for a in alternatives if k != a}

    orders = []
    for draw in range(39):
        chunks = []
        for i, (l, r) in enumerate(zip(cuts[:-1], cuts[1:])):
            starts = np.r_[l, np.arange(l + 1 + (draw + i) % 3, r, 3), r]
            chunks.extend(np.arange(a, b) for a, b in zip(starts[:-1], starts[1:]))
        key = np.arange(1, len(chunks) + 1, dtype=np.uint64) ^ np.uint64((draw + 1) * 2654435761)
        key = (key ^ (key >> np.uint64(30))) * np.uint64(0xbf58476d1ce4e5b9)
        key = (key ^ (key >> np.uint64(27))) * np.uint64(0x94d049bb133111eb)
        orders.append(np.concatenate([chunks[i] for i in np.argsort(key ^ (key >> np.uint64(31)))]))
    orders = np.array(orders)

    def strength(sc, joint):
        top = sc.max(axis=-1)
        if not joint or len(wstart) < 2:
            return top
        chrom_peaks = np.maximum.reduceat(sc, wstart, axis=-1)
        second = np.partition(chrom_peaks, -2, axis=-1)[..., -2]
        return np.maximum(top, np.where(second >= 1.10, .82 * np.hypot(top, second), 0.))

    def uncommon(profile, top, draws, limit, joint=False):
        hits = 0
        for j in range(0, draws, 8):
            sc = scan(profile, orders[j:min(j + 8, draws)])[0]
            hits += np.count_nonzero(strength(sc, joint) >= top - 1.e-10)
            if hits > limit:
                return False
        return True

    def carriers(profile, picks, means, inside, aggregate=False):
        d, e, ok = profile
        values, errors, targets = [], [], []
        for w in picks:
            sl = slice(L[w], R[w])
            h = ok[:, sl]
            nn = h.sum(axis=1)
            if np.any(nn < max(2., .5 * span[w])):
                continue
            z = np.sign(means[:, w].sum()) * div((d[:, sl] * h).sum(axis=1), nn)
            se = np.sqrt(div((e[:, sl] ** 2 * h).sum(axis=1), nn) * (.42 + .58 / nn))
            target = np.min(np.abs(means[:, w]))
            if z.min() >= max(.035 if inside else .050, .25 * target) and div(z, se).min() >= (1.10 if inside else 1.55):
                return True
            values.append(z)
            errors.append(se)
            targets.append(target)
        if not aggregate or len(values) < 2:
            return False
        z, se = np.array(values), np.array(errors)
        w = 1. / np.maximum(se, .050) ** 2
        w /= w.sum(axis=0)
        avg = (w * z).sum(axis=0)
        # Error floor allows correlated tracts. Strong contradictions cannot
        # be averaged away, and both panels must support the direction.
        pooled_se = np.sqrt((w * se ** 2).sum(axis=0) * (.42 + .58 * (w * w).sum(axis=0)))
        concord = (w * (z > 0.)).sum(axis=0)
        return bool(np.all(avg >= max(.023, .18 * np.mean(targets))) and np.all(avg >= 1.12 * pooled_se) and np.all(concord >= .65))

    shape_cache = {}

    def shape(k, j, alternative=None):
        k, j = sorted((k, j))
        key = (k, j, alternative)
        if key not in shape_cache:
            d, e, ok = contrast(summaries[k], summaries[j])
            pa = profiles[k] if alternative is None else alt_profiles[k, alternative]
            pb = profiles[j] if alternative is None else alt_profiles[j, alternative]
            a, _, ha = pa
            b, _, hb = pb
            shared = ha & hb & (a * b > 0.)
            common = np.where(shared, np.sign(a) * np.minimum(np.abs(a), np.abs(b)), 0.)
            common, _ = gmean(common, ha & hb, 1)
            w = div(ok, e * e)
            slope = (w * common * d).sum() / max(1.e-10, (w * common ** 2).sum())
            residual = (np.where(ok, d - np.clip(slope, -4., 4.) * common, 0.), e, ok)
            sc, mean = scan(residual)
            shape_cache[key] = residual, sc[0], mean[0]
        return shape_cache[key]

    ga, gb = sparse.triu(G, k=1).nonzero()
    p = proposed.copy()
    p[rr] = -1
    use = (p[ga] >= 0) & (p[gb] >= 0) & (p[ga] != p[gb])
    contacts = {tuple(sorted((int(a), int(b)))) for a, b in zip(p[ga[use]], p[gb[use]])}
    keys = {(k,) for k in candidates} | contacts | {tuple(candidates)}
    for ids in regions:
        z = np.unique(p[ids])
        key = tuple(int(k) for k in z if k >= 0)
        if key:
            keys.add(key)
    for s in np.unique(pr[candidates]):
        keys.add(tuple(k for k in candidates if pr[k] == s))

    # Tissue decision: singletons, earlier Ward regions, adjacent pairs and
    # section pools face the same broad/multitract coherence requirement.
    # Pool selection never replaces the original fine memberships.
    supported = []
    direct = set()
    for key in sorted(keys, key=lambda t: (len(t), t)):
        pooled_moment = moments[list(key)].sum(axis=0)
        pooled = stats(pooled_moment)
        profile = profiles[key[0]] if len(key) == 1 else contrast(pooled, baseline)
        sc, mean = scan(profile)
        sc, mean = sc[0], mean[0]
        lead = int(np.argmax(sc))
        top = sc[lead]
        local = np.isin(pr[list(key)], local_sections).any()
        threshold = 2.43 + (.14 if not marked else 0.) + (.24 if not local else 0.) + (.10 if len(key) > 2 else 0.)
        if top < threshold:
            continue
        second = (wc != wc[lead]) & (sc >= max(1.92, .48 * top))
        multi = bool(second.any() and (span[lead] >= 3 or np.any(second & (span >= 3))))
        very_broad = span[lead] >= max(8, .65 * (hi[L[lead]] - lo[L[lead]])) and top >= 3.95 and np.min(np.abs(mean[:, lead])) >= .135
        if not multi and not very_broad and (len(key) < 2 or span[lead] < 3):
            continue
        picks = []
        for w in np.argsort(-sc, kind='stable'):
            if sc[w] < max(1.80, .48 * top) or len(picks) == 5:
                break
            if all(R[w] <= L[v] or L[w] >= R[v] for v in picks):
                picks.append(int(w))
        if multi and not any(second[w] for w in picks):
            picks.append(int(np.argmax(np.where(second, sc, -1.))))
        robust = True
        for a in alternatives:
            others = [k for k in key if k != a]
            if not others:
                robust = False
                break
            av = pooled if a not in key else stats(pooled_moment - moments[a])
            if not carriers(contrast(av, summaries[a]), picks, mean, True):
                robust = False
                break
        if not robust:
            continue
        limit = 2 if marked and local and len(key) <= 2 else 1
        if not uncommon(profile, top, 39, limit):
            continue
        if not (multi or very_broad):
            # One regional tract alone is not a tissue witness. Require a
            # second, different tract separating two carriers of the first.
            trunk = [k for k in key if k not in alternatives and carriers(profiles[k], [lead], mean, True)]
            outside = ((R <= L[lead]) | (L >= R[lead])) & (span >= 3)
            branched = False
            for i, k in enumerate(trunk):
                for j in trunk[:i]:
                    rp, rs, rm = shape(k, j)
                    w = int(np.argmax(np.where(outside, rs, 0.)))
                    peak = rs[w] if outside[w] else 0.
                    if peak < 2.40 or not uncommon(rp, peak, 19, 1):
                        continue
                    if all(shape(k, j, a)[1][w] >= 1.75 and np.dot(shape(k, j, a)[2][:, w], rm[:, w]) > 0. for a in alternatives):
                        branched = True
                        break
                if branched:
                    break
            if not branched:
                continue
        supported.append((frozenset(key), picks, mean, pooled_moment))
        if len(key) == 1:
            direct.add(key[0])

    # Population decision: a region can vouch for multiple weak populations,
    # but the weak route requires both the population and the rest of that
    # region to carry the witness. Neither uses the spatially diffused RNA.
    accepted = []
    supporting = {}
    for k in candidates:
        if k in alternatives:
            continue
        tags = set()
        for t, (members, picks, mean, pooled_moment) in enumerate(supported):
            inside = k in members
            strong = carriers(profiles[k], picks, mean, inside)
            if not strong:
                if not inside or len(members) < 2 or not carriers(profiles[k], picks, mean, True, aggregate=True):
                    continue
                remaining = contrast(stats(pooled_moment - moments[k]), baseline)
                if not carriers(remaining, picks, mean, True, aggregate=True):
                    continue
            if all(carriers(alt_profiles[k, a], picks, mean, inside, aggregate=inside) for a in alternatives):
                tags.add(t)
        if k in direct or tags:
            accepted.append(k)
            supporting[k] = tags
    if not marked and not alternatives:
        ref[rr] = True
    if not accepted:
        return finish()

    # A sibling boundary needs replicated shape, not merely a different
    # amplitude of a shared profile. Direct pair contrasts cancel the common
    # reference; under ambiguity, check the residual at the same tract(s).
    M = len(accepted)
    separate = np.zeros((M, M), dtype=bool)
    joins = []
    for i, k in enumerate(accepted):
        for j, l in enumerate(accepted[:i]):
            rp, sc, mean = shape(k, l)
            peak = float(strength(sc, True))
            lead = int(np.argmax(sc))
            limit = 3 if peak >= 2.35 else 2
            distinct = peak >= 1.75 and uncommon(rp, peak, 19, limit, joint=True)
            if distinct and alternatives:
                proof = (sc >= max(1.10, .70 * sc[lead]))
                for a in alternatives:
                    _, alt_sc, alt_mean = shape(k, l, a)
                    same = (mean * alt_mean > 0.).all(axis=0)
                    if not (proof & same & (alt_sc >= np.maximum(1.15, .72 * sc))).any():
                        distinct = False
                        break
            d, _, ok = rp
            if ok.all(axis=0).sum() < 3 and not (supporting[k] & supporting[l]):
                distinct = True  # insufficient overlap to assert equivalence
            separate[i, j] = separate[j, i] = distinct
            if not distinct:
                distance = float(np.sqrt(div((d * d).sum(), ok.sum())))
                joins.append((distance * (.91 if (l, k) in contacts else 1.), i, j))
    owner = np.arange(M)
    clans = {i: [i] for i in range(M)}
    for _, i, j in sorted(joins):
        a, b = int(owner[i]), int(owner[j])
        if a != b and not separate[np.ix_(clans[a], clans[b])].any():
            owner[clans[b]] = a
            clans[a].extend(clans.pop(b))
    for g, members in enumerate(clans.values()):
        result[np.concatenate([populations[accepted[i]] for i in members])] = g
    finish()

    # Only never-proposed holes are eligible for final reassignment. Use
    # frozen neighbors and require RNA agreement as well as a spatial vote.
    fixed = result.copy()
    nm, _, nh = baseline
    bg = div((nm * (nh > 0)).sum(axis=0), (nh > 0).sum(axis=0))
    centers = []
    for g in range(len(clans)):
        sel = fixed == g
        centers.append(div((D[sel] * DH[sel]).sum(axis=0), DH[sel].sum(axis=0)))
    for i in np.flatnonzero((proposed < 0) & (fixed < 0) & ~ref & usable & spatial):
        a, b = G.indptr[i:i + 2]
        nb, w = G.indices[a:b], G.data[a:b]
        good = fixed[nb] >= 0
        if good.sum() < 4:
            continue
        vote = np.bincount(fixed[nb[good]], weights=w[good], minlength=len(clans))
        g = int(np.argmax(vote))
        h = DH[i] & active & (nh > 0).any(axis=0)
        if h.sum() >= 3 and vote[g] >= .76 * w.sum():
            if np.sum((D[i, h] - centers[g][h]) ** 2) < .78 * np.sum((D[i, h] - bg[h]) ** 2):
                result[i] = g
    return result, ref
