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
    marked = ref.any()
    proposed = np.full(n, -1, dtype=np.int64)
    result = proposed.copy()

    def stop():
        report_membership('proposed', proposed.copy())
        report_membership('confirmed', result.copy())
        return result, ref

    if n == 0 or ng == 0 or ref.all():
        return stop()
    gbin = np.asarray(obs['gene_to_bin'], dtype=np.int64)
    chrom = np.asarray(obs['bin_chromosomes'])
    B = len(chrom)
    if B < 3:
        return stop()
    _, ch = np.unique(chrom, return_inverse=True)
    border = np.argsort(ch, kind='stable')
    reverse = np.empty(B, dtype=int)
    reverse[border] = np.arange(B)
    ch = ch[border]
    cuts = np.r_[0, np.flatnonzero(ch[1:] != ch[:-1]) + 1, B]
    lo = np.repeat(cuts[:-1], np.diff(cuts))
    hi = np.repeat(cuts[1:], np.diff(cuts))
    j = np.flatnonzero((gbin >= 0) & (gbin < B))
    bj = reverse[gbin[j]]
    order = np.argsort(bj, kind='stable')
    j, bj = j[order], bj[order]
    ptr = np.searchsorted(bj, np.arange(B + 1))
    if np.count_nonzero(np.diff(ptr)) < 3:
        return stop()

    def div(a, b):
        a, b = np.broadcast_arrays(a, b)
        return np.divide(a, b, out=np.zeros(a.shape, dtype=float), where=b > 0)

    def read(cols):
        x = counts[:, cols].astype(float, copy=False)
        m = mask[:, cols] & np.isfinite(x) & (x >= 0)
        return np.where(m, x, 0.), m

    # Estimate depth using all measured genes, correcting expected coverage.
    total = np.zeros(n)
    coverage = np.zeros(n)
    for a in range(0, ng, 256):
        x, m = read(slice(a, a + 256))
        total += x.sum(axis=1)
        coverage += m.sum(axis=1)
    if not np.any(total > 0):
        return stop()
    depth = div(total, coverage)
    unit = np.median(depth[total > 0])
    s0 = np.clip(depth / unit, .06, 30.)
    abundance = np.zeros(ng)
    expected = np.zeros(n)
    for a in range(0, ng, 256):
        sl = slice(a, a + 256)
        x, m = read(sl)
        ab = div((x / s0[:, None]).sum(axis=0), m.sum(axis=0))
        abundance[sl] = ab
        expected += m @ ab
    scale = div(total, expected)
    scale = np.clip(scale / np.median(scale[scale > 0]), .06, 30.)

    # Alternate abundance-matched genes between panels. Singleton bins
    # alternate at successive genomic positions rather than being duplicated.
    F = np.zeros((n, 2, B), dtype=float)
    H = np.zeros(F.shape, dtype=bool)
    for b in np.flatnonzero(np.diff(ptr)):
        cols = j[ptr[b]:ptr[b + 1]]
        cols = cols[np.argsort(-abundance[cols], kind='stable')]
        for f in range(2):
            sel = cols[(f - b) % 2::2]
            num = np.zeros(n)
            den = np.zeros(n)
            for a in range(0, len(sel), 256):
                c = sel[a:a + 256]
                x, m = read(c)
                y = np.log1p(1.5 * x / scale[:, None])
                k = m.sum(axis=0)
                mu = div(y.sum(axis=0), k)
                if marked:
                    kr = m[ref].sum(axis=0)
                    mu = div(y[ref].sum(axis=0) + 5 * mu, kr + 5)
                # Constant features cannot supply evidence.
                vy = div((y * y).sum(axis=0), k) - div(y.sum(axis=0), k)**2
                w = np.sqrt(abundance[c] / (abundance[c] + .55))
                w *= (vy > 1.e-8) & (k >= 3)
                num += (np.clip(y - mu, -3., 3.) * m) @ w
                den += m @ w
            H[:, f, b] = den > 1.e-8
            F[:, f, b] = div(num, den)

    _, sec = np.unique(np.asarray(obs['section_ids']), return_inverse=True)
    sections = [np.flatnonzero(sec == s) for s in np.unique(sec)]
    if marked:
        gref = div(F[ref].sum(axis=0), H[ref].sum(axis=0))
        for ids in sections:
            rr = ids[ref[ids]]
            if len(rr):
                hr = H[rr].sum(axis=0)
                off = div(F[rr].sum(axis=0) - gref * hr, hr + 8.)
                F[ids] = np.where(H[ids], F[ids] - off, 0.)
    med = np.ma.median(np.ma.array(F, mask=~H), axis=2).filled(0.)
    F = np.where(H, F - .65 * med[:, :, None], 0.)
    active_bins = H.any(axis=(0, 1))
    if active_bins.sum() < 3:
        return stop()
    usable = (total > 0) & (H.any(axis=1).sum(axis=1) >= max(2, int(np.ceil(.14 * active_bins.sum()))))
    if np.count_nonzero(usable & ~ref) < 5:
        return stop()

    def pref(x):
        return np.concatenate((np.zeros(x.shape[:-1] + (1,)), np.cumsum(x, axis=-1)), axis=-1)

    def gmean(x, h, width):
        k = np.arange(B)
        l = np.maximum(lo, k - width)
        r = np.minimum(hi, k + width + 1)
        sx, sh = pref(x * h), pref(h)
        return div(sx[..., r] - sx[..., l], sh[..., r] - sh[..., l]), (sh[..., r] - sh[..., l]) > 0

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
        keep = (ii != jj) & (dd <= 2.8 * np.maximum(rad[:, None], rad[jj]))
        w = np.exp(-np.minimum(10., (dd / np.maximum(rad[:, None], rad[jj]))**2))
        rows.append(q[ii[keep]])
        cols.append(q[jj[keep]])
        weights.append(w[keep])
    if rows:
        graph = sparse.csr_matrix((np.concatenate(weights), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
        graph = graph.maximum(graph.T).tocsr()
    else:
        graph = sparse.csr_matrix((n, n), dtype=float)
    degree = np.asarray(graph.sum(axis=1)).ravel()
    P = sparse.diags(div(np.ones(n), degree)) @ graph
    h0 = H.sum(axis=1).astype(float)
    v0 = F.sum(axis=1)
    v1, h1 = P @ v0, P @ h0
    vd = .40 * v0 + .43 * v1 + .17 * (P @ v1)
    hd = .40 * h0 + .43 * h1 + .17 * (P @ h1)
    D = div(vd, hd)
    short, hs = gmean(D, hd > 0, 1)
    broad, hb = gmean(D, hd > 0, 3)

    def block(a, available, floor):
        a = np.where(available, a - div(np.where(available, a, 0.).sum(axis=0), available.sum(axis=0)), 0.)
        sd = np.sqrt(np.mean(a * a, axis=0))
        a = a / np.maximum(sd, floor)
        rms = np.sqrt(np.mean(np.sum(a * a, axis=1)))
        return a / rms if rms > 1.e-7 else None

    populations = []

    def cut(ids, geometry):
        m = len(ids)
        if m < 5:
            return
        blocks = [(block(short[ids], hs[ids], .045), .49), (block(broad[ids], hb[ids], .039), .28)]
        if geometry:
            blocks.append((block(xy[ids], np.ones((m, 2), dtype=bool), 1.e-10), .23))
        parts = [np.sqrt(w) * z for z, w in blocks if z is not None]
        if not parts:
            populations.append(ids)
            return
        # Each surviving block contributes its specified weight to the
        # mean squared radius, independent of its number of columns.
        X = np.ascontiguousarray(np.concatenate(parts, axis=1))
        X -= X.mean(axis=0)
        W0 = np.einsum('ij,ij->', X, X)
        G = graph[ids][:, ids] if geometry else None
        if G is not None and G.nnz:
            deg = np.asarray(G.sum(axis=1)).ravel()
            Q = sparse.diags(div(np.ones(m), deg)) @ G
            xx = (X * X).sum(axis=1)
            edge = np.median(np.maximum(0., xx + Q @ xx - 2 * (X * (Q @ X)).sum(axis=1))[deg > 0])
        else:
            edge = .13 * W0 / m
        charge = max(.031 * W0, (1.6 + .65 * np.log1p(m)) * edge)
        # Same units as W0. Even singleton fitting cannot improve by > W0.
        if W0 <= charge + 1.e-10:
            populations.append(ids)
            return
        children, _, _, _, distance = ward_tree(X, connectivity=G, return_distance=True)
        loss = np.zeros(2 * m - 1)
        opt = np.zeros_like(loss)
        split = np.zeros(len(loss), dtype=bool)
        for t, (a, b) in enumerate(children, m):
            loss[t] = loss[a] + loss[b] + .5 * distance[t - m]**2
            alt = opt[a] + opt[b] + charge
            split[t] = alt < loss[t] - 1.e-10
            opt[t] = min(alt, loss[t])
        todo = [2 * m - 2]
        min_members = max(5, min(15, int(np.ceil(.009 * m))))
        while todo:
            t = todo.pop()
            if split[t]:
                todo.extend(children[t - m])
                continue
            leaves, stack = [], [t]
            while stack:
                u = stack.pop()
                if u < m:
                    leaves.append(u)
                else:
                    stack.extend(children[u - m])
            if len(leaves) >= min_members:
                populations.append(ids[np.asarray(leaves)])

    for ids in sections:
        q = ids[spatial[ids] & usable[ids]]
        if len(q):
            nc, comp = connected_components(graph[q][:, q], directed=False)
            ci = np.argsort(comp, kind='stable')
            for c in np.split(q[ci], np.searchsorted(comp[ci], np.arange(1, nc))):
                cut(c, True)
        cut(ids[~spatial[ids] & usable[ids]], False)
    groups = [ids[~ref[ids]] for ids in populations]
    groups = [ids for ids in groups if len(ids) >= 5]
    for k, ids in enumerate(groups):
        proposed[ids] = k
    report_membership('proposed', proposed.copy())
    if not groups:
        report_membership('confirmed', result.copy())
        return result, ref

    # Summarize unsmoothed observations for confirmation. The sample-size
    # term limits confidence when nearby spots share the same RNA variation.
    hn = H[usable].sum(axis=0)
    fm = div(F[usable].sum(axis=0), hn)
    prior = np.clip(div((F[usable]**2).sum(axis=0), hn) - fm**2, .008, .5)

    def summary(ids):
        h = H[ids].sum(axis=0)
        s = F[ids].sum(axis=0)
        ss = (F[ids]**2).sum(axis=0)
        mu = div(s, h)
        var = div(np.maximum(0., ss - s * mu) + 5 * prior, np.maximum(h - 1, 0) + 5)
        return mu, var, h

    def contrast(A, C):
        a, va, ha = A
        c, vc, hc = C
        ok = (ha >= 2) & (hc >= 1)
        d = a - c
        # Remove a panel-wise offset, not a chromosome-wise offset.
        z = np.ma.median(np.ma.array(d, mask=~ok), axis=1).filled(0.)
        d = np.where(ok, d - .75 * z[:, None], 0.)
        e = np.sqrt(va * (div(1.65, ha) + .022) + vc * (div(1.65, hc) + .022) + .018**2)
        return d, e, ok

    windows = set()
    for l, r in zip(cuts[:-1], cuts[1:]):
        for length in (2, 3, 5, 8, 13, 21, r - l):
            if 2 <= length <= r - l:
                windows.update((start, start + length) for start in range(l, r - length + 1, max(1, length // 9)))
                windows.add((r - length, r))
    if not windows:
        report_membership('confirmed', result.copy())
        return result, ref
    L, R = np.asarray(sorted(windows), dtype=int).T
    span = R - L
    identity = np.arange(B)[None, :]
    # Fixed genomic-order surrogates, independent of all spot identifiers.
    surrogates = []
    pos = np.arange(1, B + 1, dtype=np.uint64)
    for k in range(1, 40):
        u = pos ^ np.uint64(k * 2654435761)
        u = (u ^ (u >> np.uint64(30))) * np.uint64(0xbf58476d1ce4e5b9)
        u = (u ^ (u >> np.uint64(27))) * np.uint64(0x94d049bb133111eb)
        surrogates.append(np.argsort(u ^ (u >> np.uint64(31))))
    surrogates = np.asarray(surrogates)

    def scan(d, e, ok, orders):
        v = d[:, orders].transpose(1, 0, 2)
        h = ok[:, orders].transpose(1, 0, 2)
        ve = e[:, orders].transpose(1, 0, 2)

        def roll(x):
            z = pref(x)
            return z[..., R] - z[..., L]

        nn = roll(h)
        mean = div(roll(v * h), nn)
        err = np.sqrt(div(roll(ve * ve * h), nn) * (.38 + div(.62, nn)))
        sgn = np.where(mean[:, :1, :] >= 0, 1., -1.)
        votes = np.where(sgn > 0, roll((v > .021) & h), roll((v < -.021) & h))
        valid = (nn >= np.maximum(2., .50 * span)) & (votes >= np.maximum(2., .54 * nn))
        score = np.minimum(div(mean * sgn, err), mean * sgn / .030).min(axis=1)
        score = np.where(valid.all(axis=1), np.maximum(score, 0.), 0.)
        score *= 1. + .09 * np.minimum(1., (span - 2) / 4.)
        return score, mean

    def order_hits(d, e, ok, top, draws):
        hits = 0
        for a in range(0, draws, 8):
            scores, _ = scan(d, e, ok, surrogates[a:min(a + 8, draws)])
            hits += np.count_nonzero(scores.max(axis=1) >= top - 1.e-10)
        return hits

    summaries = [summary(ids) for ids in groups]
    K = len(groups)
    if not marked:
        # Choose a central, relatively compact provisional population, then
        # pool only quiet neighbors in profile space. This is a provisional
        # diploid anchor, not an absolute ploidy measurement.
        sig = np.asarray([gmean(s[0].mean(axis=0), (s[2] > 0).any(axis=0), 2)[0] for s in summaries])
        size = np.asarray([len(ids) for ids in groups], dtype=float)
        center = .65 * np.median(sig, axis=0) + .35 * np.average(sig, axis=0, weights=np.sqrt(size))
        central = np.mean(np.abs(sig - center), axis=1)
        dispersion = np.asarray([np.mean(np.abs(short[ids] - short[ids].mean(axis=0))) for ids in groups])
        reliable = .023 / np.sqrt(size / np.median(size))
        anchor = int(np.argmin(central + .19 * dispersion + reliable))
        anchor_ids = [anchor]
        for k in range(K):
            if k == anchor:
                continue
            d, e, ok = contrast(summaries[k], summaries[anchor])
            scores, _ = scan(d, e, ok, identity)
            if scores.max() < 1.42 and np.sqrt(np.mean((sig[k] - sig[anchor])**2)) < .070:
                anchor_ids.append(k)
        ref[np.concatenate([groups[k] for k in anchor_ids])] = True
    rr = np.flatnonzero(ref & usable)
    if not len(rr):
        report_membership('confirmed', result.copy())
        return result, ref
    baseline = summary(rr)
    ref_sections = np.unique(sec[rr])
    candidates = [k for k in range(K) if not ref[groups[k]].any()]
    if not candidates:
        report_membership('confirmed', result.copy())
        return result, ref

    # Independent tissue-level gate: search individuals, adjacent unions,
    # sections, and the specimen. No sibling-specific test is used here.
    region_keys = {(k,) for k in candidates}
    region_keys.add(tuple(candidates))
    for s in np.unique(sec):
        key = tuple(k for k in candidates if sec[groups[k][0]] == s)
        if key:
            region_keys.add(key)
    p = proposed.copy()
    p[ref] = -1
    ga, gb = sparse.triu(graph, k=1).nonzero()
    adj = (p[ga] >= 0) & (p[gb] >= 0) & (p[ga] != p[gb])
    contacts = {tuple(sorted((int(a), int(b)))) for a, b in zip(p[ga[adj]], p[gb[adj]])}
    region_keys.update(contacts)
    profiles = {k: contrast(summaries[k], baseline) for k in candidates}
    witnesses = []
    direct = set()

    def events(scores, threshold):
        picks = []
        for w in np.argsort(-scores, kind='stable'):
            if scores[w] < threshold or len(picks) == 4:
                break
            if all(R[w] <= L[v] or L[w] >= R[v] for v in picks):
                picks.append(w)
        return picks

    for key in sorted(region_keys, key=lambda t: (len(t), t)):
        if len(key) == 1:
            d, e, ok = profiles[key[0]]
            ids = groups[key[0]]
        else:
            ids = np.concatenate([groups[k] for k in key])
            d, e, ok = contrast(summary(ids), baseline)
        scores, means = scan(d, e, ok, identity)
        scores = scores[0]
        top = scores.max()
        shared_section = np.isin(sec[ids], ref_sections).any()
        threshold = 2.45 + (.19 if not marked else 0.) + (.24 if not shared_section else 0.)
        if top < threshold:
            continue
        picks = events(scores, max(1.82, .55 * top))
        if not picks or (span[picks[0]] < 3 and len(picks) == 1 and top < 3.35):
            continue
        hits = order_hits(d, e, ok, top, 39)
        if hits > (1 if not marked or not shared_section else 2):
            continue
        witnesses.append((set(key), picks, means[0, :, picks].reshape(len(picks), 2)))
        if len(key) == 1:
            direct.add(key[0])

    accepted = set(direct)
    if witnesses:
        for k in candidates:
            if k in accepted:
                continue
            d, e, ok = profiles[k]
            for members, picks, template in witnesses:
                inside = k in members
                passed = False
                for w, t in zip(picks, template):
                    sl = slice(L[w], R[w])
                    h = ok[:, sl]
                    nn = h.sum(axis=1)
                    if np.any(nn < 2):
                        continue
                    z = np.sign(t.sum()) * div((d[:, sl] * h).sum(axis=1), nn)
                    se = np.sqrt(div((e[:, sl]**2 * h).sum(axis=1), nn) * (.42 + .58 / nn))
                    if z.min() >= max(.037 if inside else .051, .28 * np.min(np.abs(t))) and np.min(div(z, se)) >= (1.14 if inside else 1.57):
                        passed = True
                        break
                if passed:
                    accepted.add(k)
                    break
    accepted = sorted(accepted)
    if not accepted:
        report_membership('confirmed', result.copy())
        return result, ref

    # Test boundaries conditionally on tissue support. A common signed
    # profile at different amplitude can arise from one spatial program or
    # changing tumour fraction, so remove that component before testing.
    M = len(accepted)
    separate = np.zeros((M, M), dtype=bool)
    merges = []
    for i, k in enumerate(accepted):
        ai, _, oi = profiles[k]
        for j in range(i):
            l = accepted[j]
            aj, _, oj = profiles[l]
            d, e, ok = contrast(summaries[k], summaries[l])
            common = oi & oj & (ai * aj > 0)
            shared = np.where(common, np.sign(ai) * np.minimum(np.abs(ai), np.abs(aj)), 0.)
            shared, _ = gmean(shared, np.ones_like(shared, dtype=bool), 1)
            ww = div(ok, e * e)
            slope = (ww * shared * d).sum() / max(1.e-10, (ww * shared**2).sum())
            resid = np.where(ok, d - np.clip(slope, -3., 3.) * shared, 0.)
            scores, _ = scan(resid, e, ok, identity)
            top = scores.max()
            if top >= 1.69:
                hits = order_hits(resid, e, ok, top, 19)
                separate[i, j] = separate[j, i] = hits <= (3 if top >= 2.35 else 2)
            if not separate[i, j]:
                dist = np.sqrt(div((resid**2).sum(), ok.sum()))
                if tuple(sorted((k, l))) in contacts:
                    dist *= .91
                merges.append((float(dist), i, j))
    # Complete-link compatibility prevents an ambiguous intermediate
    # fragment from joining two independently distinguishable populations.
    owner = np.arange(M)
    members = {i: [i] for i in range(M)}
    for _, i, j in sorted(merges):
        a, b = int(owner[i]), int(owner[j])
        if a != b and not separate[np.ix_(members[a], members[b])].any():
            owner[members[b]] = a
            members[a].extend(members.pop(b))
    for g, pop in enumerate(members.values()):
        result[np.concatenate([groups[accepted[i]] for i in pop])] = g
    result[ref] = -1
    report_membership('confirmed', result.copy())

    # Only fill previously unproposed holes with local and molecular
    # agreement. Never move a confirmed member or revive a rejected group.
    fixed = result.copy()
    bg = div(baseline[0].sum(axis=0), (baseline[2] > 0).sum(axis=0))
    centers = [D[fixed == g].mean(axis=0) for g in range(len(members))]
    for i in np.flatnonzero((proposed < 0) & (fixed < 0) & ~ref & usable & spatial):
        a, b = graph.indptr[i:i + 2]
        nb = graph.indices[a:b]
        w = graph.data[a:b]
        good = fixed[nb] >= 0
        if good.sum() < 4:
            continue
        vote = np.bincount(fixed[nb[good]], weights=w[good], minlength=len(centers))
        g = int(np.argmax(vote))
        h = (hd[i] > 0) & active_bins
        if h.sum() >= 3 and vote[g] >= .76 * w.sum():
            if np.sum((D[i, h] - centers[g][h])**2) < .78 * np.sum((D[i, h] - bg[h])**2):
                result[i] = g
    return result, ref
