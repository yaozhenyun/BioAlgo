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

    def early():
        report_membership('proposed', proposed.copy())
        report_membership('confirmed', result.copy())
        return result, ref

    def finish():
        result[ref] = -1
        report_membership('confirmed', result.copy())
        return result, ref

    def div(a, b):
        a, b = np.broadcast_arrays(a, b)
        return np.divide(a, b, out=np.zeros(a.shape, dtype=float), where=b > 0)

    def read(cols):
        x = counts[:, cols].astype(float, copy=False)
        h = mask[:, cols] & np.isfinite(x) & (x >= 0)
        return np.where(h, x, 0.), h

    chrom = np.asarray(obs['bin_chromosomes'])
    B = len(chrom)
    if n == 0 or ng == 0 or ref.all() or B < 3:
        return early()
    _, chrom = np.unique(chrom, return_inverse=True)
    order = np.argsort(chrom, kind='stable')
    inverse = np.empty(B, dtype=int)
    inverse[order] = np.arange(B)
    chrom = chrom[order]
    cuts = np.r_[0, np.flatnonzero(chrom[1:] != chrom[:-1]) + 1, B]
    lo = np.repeat(cuts[:-1], np.diff(cuts))
    hi = np.repeat(cuts[1:], np.diff(cuts))
    gb = np.asarray(obs['gene_to_bin'], dtype=int)
    genes = np.flatnonzero((gb >= 0) & (gb < B))
    bins = inverse[gb[genes]]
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
    if not np.any(total > 0):
        return early()
    depth = div(total, coverage)
    s0 = np.clip(depth / np.median(depth[total > 0]), .06, 30.)
    abundance = np.zeros(ng)
    expected = np.zeros(n)
    for a in range(0, ng, 256):
        sl = slice(a, a + 256)
        x, h = read(sl)
        abundance[sl] = div((x / s0[:, None]).sum(axis=0), h.sum(axis=0))
        expected += h @ abundance[sl]
    scale = div(total, expected)
    if not np.any(scale > 0):
        return early()
    scale = np.clip(scale / np.median(scale[scale > 0]), .06, 30.)

    F = np.zeros((n, 2, B), dtype=float)
    H = np.zeros(F.shape, dtype=bool)
    for b in np.flatnonzero(np.diff(ptr)):
        cols = genes[ptr[b]:ptr[b + 1]]
        cols = cols[np.argsort(-abundance[cols], kind='stable')]
        for f in range(2):
            panel = cols[(f - b) % 2::2]
            num = np.zeros(n)
            den = np.zeros(n)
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
            H[:, f, b] = den > 1.e-8
            F[:, f, b] = div(num, den)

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
    if active.sum() < 3 or np.count_nonzero(usable & ~ref) < 5:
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
        q = ids[spatial[ids] & usable[ids]]
        if len(q) < 2:
            continue
        k = min(9, len(q))
        dd, jj = cKDTree(xy[q]).query(xy[q], k=k)
        local = dd[:, min(k - 1, 3)]
        typical = np.median(local[local > 0]) if np.any(local > 0) else 1.
        rad = np.maximum(local, .35 * typical)
        ii = np.broadcast_to(np.arange(len(q))[:, None], jj.shape)
        rel = dd / np.maximum(rad[:, None], rad[jj])
        keep = (ii != jj) & (rel <= 2.8)
        rows.append(q[ii[keep]])
        cols.append(q[jj[keep]])
        weights.append(np.exp(-rel[keep] ** 2))
    G = sparse.csr_matrix((n, n), dtype=float)
    if rows:
        G = sparse.csr_matrix((np.concatenate(weights), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
        G = G.maximum(G.T).tocsr()
    degree = np.asarray(G.sum(axis=1)).ravel()
    P = sparse.diags(div(np.ones(n), degree)) @ G

    def diffuse(x, h, coef):
        px, ph = P @ x, P @ h
        sx, sh = coef[0] * x + coef[1] * px, coef[0] * h + coef[1] * ph
        if coef[2]:
            sx += coef[2] * (P @ px)
            sh += coef[2] * (P @ ph)
        return div(sx, sh), sh > 0

    D, DH = diffuse(F.sum(axis=1), H.sum(axis=1).astype(float), (.40, .43, .17))
    short, hs = gmean(D, DH, 1)
    broad, hb = gmean(D, DH, 3)
    A0, AH = diffuse(F[:, 0], H[:, 0].astype(float), (.78, .22, 0.))
    sharp, hsharp = gmean(A0, AH, 1)
    wide, hwide = gmean(A0, AH, 3)

    prior_h = H[usable].sum(axis=0)
    prior_m = div(F[usable].sum(axis=0), prior_h)
    prior = np.clip(div((F[usable] ** 2).sum(axis=0), prior_h) - prior_m ** 2, .008, .5)

    def moment(ids):
        x = F[ids]
        return np.stack((x.sum(axis=0), (x * x).sum(axis=0), H[ids].sum(axis=0)))

    def stats(m):
        s, ss, h = m
        mu = div(s, h)
        v = div(np.maximum(0., ss - s * mu) + 5 * prior, np.maximum(h - 1, 0) + 5)
        return mu, v, h

    def contrast(a, b):
        mu, va, ha = a
        mv, vb, hb = b
        ok = (ha >= 2) & (hb >= 1)
        d = mu - mv
        offset = np.ma.median(np.ma.array(d, mask=~ok), axis=-1).filled(0.)
        d = np.where(ok, d - .75 * offset[:, None], 0.)
        e = np.sqrt(va * (div(1.65, ha) + .022) + vb * (div(1.65, hb) + .022) + .018**2)
        return d, e, ok

    windows = set()
    for l, r in zip(cuts[:-1], cuts[1:]):
        for length in {2, 3, 5, 8, 13, 21, r - l}:
            if 2 <= length <= r - l:
                windows.update((a, a + length) for a in range(l, r - length + 1, max(1, length // 9)))
                windows.add((r - length, r))
    if windows:
        L, R = np.asarray(sorted(windows), dtype=int).T
    else:
        L = R = np.empty(0, dtype=int)
    span = R - L
    wc = chrom[L]

    def scan(d, e, ok, orders=None):
        if orders is None:
            v, err, h = d[None], e[None], ok[None]
        else:
            v, err, h = (x[:, orders].transpose(1, 0, 2) for x in (d, e, ok))

        def roll(x):
            p = pref(x)
            return p[..., R] - p[..., L]

        nn = roll(h)
        mean = div(roll(v * h), nn)
        se = np.sqrt(div(roll(err**2 * h), nn) * (.38 + div(.62, nn)))
        sign = np.where(mean[:, :1] >= 0, 1., -1.)
        agree = np.where(sign > 0, roll((v > .021) & h), roll((v < -.021) & h))
        valid = (nn >= np.maximum(2., .5 * span)) & (agree >= np.maximum(2., .54 * nn))
        effect = mean * sign
        score = np.minimum(div(effect, se), effect / .030).min(axis=1)
        score = np.where(valid.all(axis=1), np.maximum(score, 0.), 0.)
        return score * (1. + .09 * np.minimum(1., (span - 2) / 4.)), mean

    def block(x, h, floor):
        centered = np.where(h, x - div(np.where(h, x, 0.).sum(axis=0), h.sum(axis=0)), 0.)
        z = centered / np.maximum(np.sqrt(np.mean(centered**2, axis=0)), floor)
        rms = np.sqrt(np.mean(np.sum(z * z, axis=1)))
        return z / rms if rms > 1.e-7 else None

    def embedding(ids, geo, refine):
        if refine:
            data = [(sharp, hsharp, .049, .57), (wide, hwide, .042, .23)]
        else:
            data = [(short, hs, .045, .49), (broad, hb, .039, .28)]
        blocks = [(block(x[ids], h[ids], floor), w) for x, h, floor, w in data]
        if geo:
            z = xy[ids]
            blocks.append((block(z, np.ones(z.shape, dtype=bool), 1.e-10), .20 if refine else .23))
        # Each block has unit mean squared row norm before weighting; the
        # weights set its distance contribution, not its column count.
        parts = [np.sqrt(w) * x for x, w in blocks if x is not None]
        return np.ascontiguousarray(np.concatenate(parts, axis=1)) if parts else None

    def tree(ids, geo, refine):
        X = embedding(ids, geo, refine)
        if X is None:
            return None
        m = len(ids)
        X -= X.mean(axis=0)
        baseline = np.einsum('ij,ij->', X, X)
        graph = G[ids][:, ids] if geo else None
        if graph is not None and graph.nnz:
            deg = np.asarray(graph.sum(axis=1)).ravel()
            Q = sparse.diags(div(np.ones(m), deg)) @ graph
            xx = (X * X).sum(axis=1)
            ed = np.median(np.maximum(0., xx + Q @ xx - 2 * (X * (Q @ X)).sum(axis=1))[deg > 0])
        else:
            ed = .13 * baseline / m
        cost = max((.095 if refine else .031) * baseline, (1.6 + .65 * np.log1p(m)) * ed)
        # SSE cannot be negative, so even a perfect multi-group fit saves
        # at most the one-group SSE. One extra group already costs `cost`.
        if baseline <= cost + 1.e-10:
            return None
        children, _, _, _, dist = ward_tree(X, connectivity=graph if graph is not None and graph.nnz else None, return_distance=True)
        return children, .5 * dist**2, cost

    def leaves(children, t, m):
        out, todo = [], [t]
        while todo:
            u = todo.pop()
            if u < m:
                out.append(u)
            else:
                todo.extend(children[u - m])
        return np.array(out, dtype=int)

    populations = []

    def refine_population(ids, geo):
        ids = ids[~ref[ids]]
        m = len(ids)
        if m < 5:
            return
        floor = max(5, int(np.ceil(.10 * m)))
        t = tree(ids, geo, True) if m >= 2 * floor and L.size else None
        if t is not None:
            c, inc, cost = t
            if inc[-1] > cost:
                a, b = (ids[leaves(c, int(u), m)] for u in c[-1])
                if min(len(a), len(b)) >= floor:
                    # This alternative split is fitted using panel 0 only.
                    # Panel 1 checks its genomic shape; it cannot reject either
                    # child as background. No tissue decision has been made.
                    d, e, ok = contrast(stats(moment(a)), stats(moment(b)))
                    score = scan(d, e, ok)[0][0]
                    if np.any((span >= 3) & (score >= 2.05)):
                        populations.extend((a, b))
                        return
        populations.append(ids)

    def propose(ids, geo):
        m = len(ids)
        if m < 5:
            return
        t = tree(ids, geo, False)
        if t is None:
            refine_population(ids, geo)
            return
        children, inc, cost = t
        size = np.ones(2 * m - 1, dtype=int)
        loss = np.zeros(2 * m - 1)
        fit = loss.copy()
        split = np.zeros(len(loss), dtype=bool)
        minimum = max(5, min(15, int(np.ceil(.009 * m))))
        for u, (a, b) in enumerate(children, m):
            size[u] = size[a] + size[b]
            loss[u] = loss[a] + loss[b] + inc[u - m]
            alt = fit[a] + fit[b] + cost
            split[u] = min(size[a], size[b]) >= minimum and alt < loss[u] - 1.e-10
            fit[u] = alt if split[u] else loss[u]
        todo = [2 * m - 2]
        while todo:
            u = todo.pop()
            if split[u]:
                todo.extend(children[u - m])
            else:
                refine_population(ids[leaves(children, u, m)], geo)

    for ids in sections:
        q = ids[spatial[ids] & usable[ids]]
        if len(q):
            nc, comp = connected_components(G[q][:, q], directed=False)
            ix = np.argsort(comp, kind='stable')
            for c in np.split(q[ix], np.searchsorted(comp[ix], np.arange(1, nc))):
                propose(c, True)
        propose(ids[~spatial[ids] & usable[ids]], False)
    for k, ids in enumerate(populations):
        proposed[ids] = k
    report_membership('proposed', proposed.copy())
    if not populations or not L.size:
        return finish()

    moments = np.array([moment(ids) for ids in populations])
    summaries = [stats(m) for m in moments]
    K = len(populations)
    pr = np.array([sec[ids[0]] for ids in populations])
    rr = np.flatnonzero(ref & usable)
    anchors, alternatives = [], []
    if not marked:
        h = moments[:, 2].sum(axis=1)
        sig, sh = gmean(div(moments[:, 0].sum(axis=1), h), h > 0, 2)
        count = np.array([len(ids) for ids in populations], dtype=float)
        central = np.ma.median(np.ma.array(sig, mask=~sh), axis=0).filled(0.)
        avg = div((sig * np.sqrt(count[:, None])).sum(axis=0), (sh * np.sqrt(count[:, None])).sum(axis=0))
        center = .65 * central + .35 * avg
        dev = div((np.abs(sig - center) * sh).sum(axis=1), sh.sum(axis=1))
        dispersion = np.array([np.mean(np.abs(short[ids] - short[ids].mean(axis=0))) for ids in populations])
        rate = dev + .19 * dispersion + .023 / np.sqrt(count / np.median(count)) + .05 * (1. - sh.mean(axis=1))
        ranked = np.argsort(rate, kind='stable')
        anchor = int(ranked[0])
        anchors = [anchor]
        for j in ranked[1:]:
            k = int(j)
            shared = sh[k] & sh[anchor]
            rms = np.sqrt(div(np.sum((sig[k] - sig[anchor])**2 * shared), shared.sum()))
            score = scan(*contrast(summaries[k], summaries[anchor]))[0].max()
            if shared.sum() >= max(3, .45 * active.sum()) and rms < .047 and score < 1.35:
                anchors.append(k)
            elif rate[k] <= rate[anchor] + .010 and shared.sum() >= max(3, .45 * active.sum()):
                alternatives.append(k)
        rr = np.concatenate([populations[k] for k in anchors])
    if not len(rr):
        return finish()
    baseline = stats(moment(rr))
    baseline_sections = np.unique(sec[rr])
    candidates = [k for k in range(K) if k not in anchors]
    if not candidates:
        if not marked and not alternatives:
            ref[rr] = True
        return finish()

    # Rearrange short blocks, not individual bins. This keeps some local
    # correlation and the two panels' joint missingness in the comparator.
    # Exceedance counts are filters, not post-selection p-values.
    orders = []
    for draw in range(39):
        chunks = []
        for i, (l, r) in enumerate(zip(cuts[:-1], cuts[1:])):
            offset = (draw + i) % 3
            starts = np.r_[l, np.arange(l + 1 + offset, r, 3), r]
            chunks.extend(np.arange(a, b) for a, b in zip(starts[:-1], starts[1:]))
        key = np.arange(1, len(chunks) + 1, dtype=np.uint64) ^ np.uint64((draw + 1) * 2654435761)
        key = (key ^ (key >> np.uint64(30))) * np.uint64(0xbf58476d1ce4e5b9)
        key = (key ^ (key >> np.uint64(27))) * np.uint64(0x94d049bb133111eb)
        orders.append(np.concatenate([chunks[i] for i in np.argsort(key ^ (key >> np.uint64(31)))]))
    orders = np.array(orders)

    def hits(profile, top, draws, limit):
        nhit = 0
        for j in range(0, draws, 8):
            sc = scan(*profile, orders=orders[j:min(j + 8, draws)])[0]
            nhit += np.count_nonzero(sc.max(axis=1) >= top - 1.e-10)
            if nhit > limit:
                break
        return nhit

    profiles = {k: contrast(summaries[k], baseline) for k in candidates}
    alt = alternatives[0] if alternatives else None
    ga, gb = sparse.triu(G, k=1).nonzero()
    p = proposed.copy()
    if anchors:
        p[rr] = -1
    use = (p[ga] >= 0) & (p[gb] >= 0) & (p[ga] != p[gb])
    contacts = {tuple(sorted((int(a), int(b)))) for a, b in zip(p[ga[use]], p[gb[use]])}
    keys = {(k,) for k in candidates} | contacts | {tuple(candidates)}
    for s in np.unique(pr[candidates]):
        keys.add(tuple(k for k in candidates if pr[k] == s))

    def template_pass(profile, windows, means, inside):
        d, e, ok = profile
        for w in windows:
            sl = slice(L[w], R[w])
            h = ok[:, sl]
            nn = h.sum(axis=1)
            if np.any(nn < 2):
                continue
            z = np.sign(means[:, w].sum()) * div((d[:, sl] * h).sum(axis=1), nn)
            se = np.sqrt(div((e[:, sl]**2 * h).sum(axis=1), nn) * (.42 + .58 / nn))
            effect = max(.035 if inside else .050, .25 * np.min(np.abs(means[:, w])))
            if z.min() >= effect and div(z, se).min() >= (1.10 if inside else 1.55):
                return True
        return False

    shape_cache = {}

    def shape(k, j):
        key = tuple(sorted((k, j)))
        if key not in shape_cache:
            k, j = key
            d, e, ok = contrast(summaries[k], summaries[j])
            a, _, ha = profiles[k]
            b, _, hb = profiles[j]
            same = ha & hb & (a * b > 0)
            common = np.where(same, np.sign(a) * np.minimum(np.abs(a), np.abs(b)), 0.)
            common, _ = gmean(common, np.ones_like(same), 1)
            w = div(ok, e * e)
            slope = (w * common * d).sum() / max(1.e-10, (w * common**2).sum())
            resid = np.where(ok, d - np.clip(slope, -3., 3.) * common, 0.)
            residual_profile = (resid, e, ok)
            sc = scan(*residual_profile)[0][0]
            shape_cache[key] = residual_profile, sc
        return shape_cache[key]

    supported = []
    direct = set()
    for key in sorted(keys, key=lambda t: (len(t), t)):
        pooled = summaries[key[0]] if len(key) == 1 else stats(moments[list(key)].sum(axis=0))
        profile = profiles[key[0]] if len(key) == 1 else contrast(pooled, baseline)
        sc, mean = scan(*profile)
        sc, mean = sc[0], mean[0]
        lead = int(np.argmax(sc))
        top = sc[lead]
        local = np.isin(pr[list(key)], baseline_sections).any()
        threshold = 2.43 + (.14 if not marked else 0.) + (.24 if not local else 0.)
        if top < threshold:
            continue
        second = (wc != wc[lead]) & (sc >= max(1.92, .48 * top))
        multi = bool(second.any() and (span[lead] >= 3 or np.any(second & (span >= 3))))
        # A single exceptionally strong, broad event is a limited fallback;
        # a short coherent tract by itself is not a tissue witness.
        very_broad = (span[lead] >= max(8, .65 * (hi[L[lead]] - lo[L[lead]])) and top >= 3.95 and np.min(np.abs(mean[:, lead])) >= .135)
        picks = []
        for w in np.argsort(-sc, kind='stable'):
            if sc[w] < max(1.80, .48 * top) or len(picks) == 5:
                break
            if all(R[w] <= L[v] or L[w] >= R[v] for v in picks):
                picks.append(int(w))
        if multi and not any(second[w] for w in picks):
            picks.append(int(np.argmax(np.where(second, sc, -1.))))
        if alt is not None:
            if alt not in key:
                ap = contrast(pooled, summaries[alt])
            else:
                other = [k for k in key if k != alt]
                ap = contrast(stats(moments[other].sum(axis=0)), summaries[alt]) if other else None
            if ap is None or not template_pass(ap, picks, mean, True):
                continue
        limit = 2 if marked and local else 1
        if hits(profile, top, 39, limit) > limit:
            continue
        branched = False
        if not multi and not very_broad and len(key) > 1 and span[lead] >= 3:
            carriers = [k for k in key if template_pass(profiles[k], [lead], mean, True)]
            # An alternate route for a pooled trunk: two carriers must also
            # disagree on a different tract after shared-amplitude removal.
            outside = ((R <= L[lead]) | (L >= R[lead])) & (span >= 3)
            for i, k in enumerate(carriers):
                for j in carriers[:i]:
                    rp, rs = shape(k, j)
                    residual_top = np.max(np.where(outside, rs, 0.))
                    if residual_top >= 2.40 and hits(rp, residual_top, 19, 1) <= 1:
                        branched = True
                        break
                if branched:
                    break
        if not (multi or very_broad or branched):
            continue
        supported.append((set(key), picks, mean))
        if len(key) == 1:
            direct.add(key[0])

    accepted = set(direct)
    for k in candidates:
        if k not in accepted and any(template_pass(profiles[k], picks, mean, k in members) for members, picks, mean in supported):
            accepted.add(k)
    accepted = sorted(accepted)
    if not marked and not alternatives:
        ref[rr] = True
    if not accepted:
        return finish()

    # In supported tissue, distinguish boundaries from shared amplitude.
    # Complete-link compatibility avoids merging via a weak bridge.
    M = len(accepted)
    distinct = np.zeros((M, M), dtype=bool)
    joins = []
    for i, k in enumerate(accepted):
        for j, l in enumerate(accepted[:i]):
            rp, sc = shape(k, l)
            top = sc.max()
            if top >= 1.75:
                limit = 3 if top >= 2.35 else 2
                distinct[i, j] = distinct[j, i] = hits(rp, top, 19, limit) <= limit
            if not distinct[i, j]:
                d, _, ok = rp
                distance = np.sqrt(div((d*d).sum(), ok.sum()))
                joins.append((float(distance) * (.91 if (l, k) in contacts else 1.), i, j))
    owner = np.arange(M)
    clans = {i: [i] for i in range(M)}
    for _, i, j in sorted(joins):
        a, b = int(owner[i]), int(owner[j])
        if a != b and not distinct[np.ix_(clans[a], clans[b])].any():
            owner[clans[b]] = a
            clans[a].extend(clans.pop(b))
    for g, pop in enumerate(clans.values()):
        result[np.concatenate([populations[accepted[i]] for i in pop])] = g
    finish()

    # Fill only never-proposed holes using frozen memberships. Neither a
    # rejected population nor an accepted reference can be reassigned here.
    fixed = result.copy()
    normal_ids = np.zeros(n, dtype=bool)
    normal_ids[rr] = True
    nm, _, nh = baseline
    bg = div((nm * (nh > 0)).sum(axis=0), (nh > 0).sum(axis=0))
    centers = [div((D[fixed == g] * DH[fixed == g]).sum(axis=0), DH[fixed == g].sum(axis=0)) for g in range(len(clans))]
    for i in np.flatnonzero((proposed < 0) & (fixed < 0) & ~normal_ids & ~ref & usable & spatial):
        a, b = G.indptr[i:i + 2]
        nb, w = G.indices[a:b], G.data[a:b]
        good = fixed[nb] >= 0
        if good.sum() < 4:
            continue
        vote = np.bincount(fixed[nb[good]], weights=w[good], minlength=len(clans))
        g = int(np.argmax(vote))
        h = DH[i] & active & (nh > 0).any(axis=0)
        if h.sum() >= 3 and vote[g] >= .76 * w.sum():
            if np.sum((D[i, h] - centers[g][h])**2) < .78 * np.sum((D[i, h] - bg[h])**2):
                result[i] = g
    return result, ref
