import numpy as np
from scipy import sparse
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from sklearn.cluster import ward_tree

MEMBERSHIP_POLICY = 'reference_vote'


def report_membership(name, labels):
    pass


def report_fitted_reference(mask):
    pass


def partition(obs):
    policy = MEMBERSHIP_POLICY
    y0 = np.asarray(obs['counts'])
    mask0 = np.asarray(obs['count_mask'], dtype=bool)
    n, ng = y0.shape
    donor = np.asarray(obs['reference_mask'], dtype=bool).copy()
    supplied = donor.any()
    public = donor.copy()
    fitted = np.zeros(n, dtype=bool)
    empty = np.full(n, -1, dtype=np.int64)
    emitted = set()

    def emit(name, a):
        emitted.add(name)
        report_membership(name, a.copy())

    def finish(a=None):
        a = empty.copy() if a is None else a.copy()
        for name in ('proposed', 'linked', 'joined', 'tissue', 'role', 'admitted'):
            if name not in emitted:
                emit(name, empty)
        a[public] = -1
        report_fitted_reference(fitted.copy())
        emit('confirmed', a)
        return a, public

    def div(a, b):
        a, b = np.broadcast_arrays(a, b)
        return np.divide(a, b, out=np.zeros(a.shape, dtype=float), where=b > 0)

    def read(c):
        y = y0[:, c].astype(float, copy=False)
        h = mask0[:, c] & np.isfinite(y) & (y >= 0)
        return np.where(h, y, 0.), h

    def prefix(x):
        return np.concatenate((np.zeros(x.shape[:-1] + (1,)), np.cumsum(x, axis=-1)), axis=-1)

    def median(x, h):
        return np.ma.median(np.ma.array(x, mask=~h), axis=-1).filled(0.)

    chr0 = np.asarray(obs['bin_chromosomes'])
    B = len(chr0)
    if not n or not ng or B < 3:
        return finish()
    _, chr0 = np.unique(chr0, return_inverse=True)
    ix = np.argsort(chr0, kind='stable')
    inv = np.empty(B, dtype=int)
    inv[ix] = np.arange(B)
    ch = chr0[ix]
    cuts = np.r_[0, np.flatnonzero(np.diff(ch)) + 1, B]
    length = np.diff(cuts)
    C = len(length)
    lo, hi = np.repeat(cuts[:-1], length), np.repeat(cuts[1:], length)
    gb = np.asarray(obs['gene_to_bin'], dtype=int)
    genes = np.flatnonzero((gb >= 0) & (gb < B))
    bins = inv[gb[genes]]
    ix = np.argsort(bins, kind='stable')
    genes, bins = genes[ix], bins[ix]
    ptr = np.searchsorted(bins, np.arange(B + 1))
    occ = np.flatnonzero(np.diff(ptr))
    if len(occ) < 3:
        return finish()

    def smooth(x, h, radius):
        l = np.maximum(lo, np.arange(B) - radius)
        r = np.minimum(hi, np.arange(B) + radius + 1)
        s, t = prefix(x * h), prefix(h)
        den = t[..., r] - t[..., l]
        return div(s[..., r] - s[..., l], den), den > 0

    total, seen = np.zeros(n), np.zeros(n)
    for a in range(0, ng, 256):
        y, h = read(slice(a, a + 256))
        total += y.sum(1)
        seen += h.sum(1)
    positive = total > 0
    if not positive.any():
        return finish()
    depth = div(total, seen)
    size = np.clip(depth / np.median(depth[positive]), .06, 30.)
    abundance, expected = np.zeros(ng), np.zeros(n)
    for a in range(0, ng, 256):
        c = slice(a, a + 256)
        y, h = read(c)
        abundance[c] = div((y / size[:, None]).sum(0), h.sum(0))
        expected += h @ abundance[c]
    size = div(total, expected)
    if not (size > 0).any():
        return finish()
    size = np.clip(size / np.median(size[size > 0]), .06, 30.)
    rn = donor & positive
    F = np.zeros((n, 2, B))
    H = np.zeros(F.shape, dtype=bool)
    for b in occ:
        c = genes[ptr[b]:ptr[b + 1]]
        c = c[np.argsort(-abundance[c], kind='stable')]
        for p in range(2):
            panel = c[(p - b) % 2::2]
            num, den = np.zeros(n), np.zeros(n)
            for a in range(0, len(panel), 256):
                cc = panel[a:a + 256]
                y, h = read(cc)
                y = np.log1p(1.5 * y / size[:, None])
                k = h.sum(0)
                mu = div(y.sum(0), k)
                var = div((y * y).sum(0), k) - mu * mu
                if supplied:
                    mu = div(y[rn].sum(0) + 4 * mu, h[rn].sum(0) + 4)
                w = np.sqrt(div(abundance[cc], abundance[cc] + .55)) * ((var > 1.e-8) & (k >= 3))
                num += (np.clip(y - mu, -3., 3.) * h) @ w
                den += h @ w
            F[:, p, b], H[:, p, b] = div(num, den), den > 1.e-9
    H &= positive[:, None, None]
    F = np.where(H, F, 0.)
    fitted[:] = rn & H.any(axis=(1, 2))
    active = int(H.any(axis=(0, 1)).sum())
    usable = positive & (H.any(1).sum(1) >= max(3, int(np.ceil(.15 * active))))
    if active < 3 or (usable & ~donor).sum() < 3 or (supplied and not fitted.any()):
        return finish()

    _, sec = np.unique(np.asarray(obs['section_ids']), return_inverse=True)
    sections = [np.flatnonzero(sec == s) for s in np.unique(sec)]
    global_center = div(F[usable].sum(0), H[usable].sum(0))
    donor_center = div(F[fitted].sum(0), H[fitted].sum(0))
    for ids in sections:
        rr, uu = ids[fitted[ids]], ids[usable[ids]]
        if len(rr):
            h = H[rr].sum(0)
            offset = div(F[rr].sum(0) - h * donor_center, h + 7.)
        elif len(uu) and len(sections) > 1:
            h = H[uu].sum(0)
            d = div(F[uu].sum(0) - h * global_center, h + 20.)
            broad, _ = smooth(d, h > 0, 2)
            offset = .57 * (d - broad)
        else:
            continue
        F[ids] = np.where(H[ids], F[ids] - offset, 0.)
    F = np.where(H, F - .68 * median(F, H)[..., None], 0.)

    xy = np.asarray(obs['coordinates'], dtype=float)
    spatial = np.asarray(obs['spatial_valid_mask'], dtype=bool) & np.isfinite(xy).all(1)
    row, col, wei = [], [], []
    for ids in sections:
        q = ids[spatial[ids] & usable[ids]]
        if len(q) < 2:
            continue
        k = min(9, len(q))
        d, j = cKDTree(xy[q]).query(xy[q], k=k)
        r = d[:, min(3, k - 1)]
        typ = np.median(r[r > 0]) if (r > 0).any() else 1.
        r = np.maximum(r, .35 * typ)
        rel = d / np.maximum(r[:, None], r[j])
        i = np.broadcast_to(np.arange(len(q))[:, None], j.shape)
        take = (i != j) & (rel <= 2.8)
        row.extend(q[i[take]])
        col.extend(q[j[take]])
        wei.extend(np.exp(-rel[take] ** 2))
    G = sparse.csr_matrix((wei, (row, col)), shape=(n, n), dtype=float)
    G = G.maximum(G.T).tocsr()
    P = sparse.diags(div(1., np.asarray(G.sum(1)).ravel())) @ G
    v, h = F.sum(1), H.sum(1).astype(float)
    pv, ph = P @ v, P @ h
    den = .54 * h + .34 * ph + .12 * (P @ ph)
    D = div(.54 * v + .34 * pv + .12 * (P @ pv), den)
    short, sh = smooth(D, den > 0, 1)
    broad, bh = smooth(D, den > 0, 3)

    def block(x, h, floor):
        z = np.where(h, x - div((x * h).sum(0), h.sum(0)), 0.)
        z /= np.maximum(floor, np.sqrt(np.mean(z * z, axis=0)))
        norm = np.sqrt(np.mean(np.sum(z * z, axis=1)))
        return z / norm if norm > 1.e-9 else None

    pieces, cut_gain = [], np.zeros(C)

    def cut(ids, spatial_cut):
        m = len(ids)
        if not m:
            return
        if m == 1:
            pieces.append(ids)
            return
        z = [block(short[ids], sh[ids], .045), block(broad[ids], bh[ids], .040)]
        blocks = [np.sqrt(w) * a for w, a in zip((.48, .29), z) if a is not None]
        molecular_columns = len(blocks) * B
        if spatial_cut:
            a = block(xy[ids] - xy[ids[0]], np.ones((m, 2), bool), 1.e-10)
            if a is not None:
                blocks.append(np.sqrt(.23) * a)
        if not blocks:
            pieces.append(ids)
            return
        # Mean squared row norm per present block equals its assigned weight.
        E = np.concatenate(blocks, axis=1)
        E -= E.mean(0)
        one = float(np.sum(E * E))
        local = .34 * one / m
        graph = G[ids][:, ids] if spatial_cut else None
        if graph is not None and graph.nnz:
            i, j = sparse.triu(graph, k=1).nonzero()
            if len(i):
                local = float(np.median(np.sum((E[i] - E[j]) ** 2, axis=1)))
        price = max(.024 * one, (1.45 + .53 * np.log1p(m)) * local)
        min_size = max(4, int(np.ceil(.012 * m)))
        # Minimize total SSE + price*(leaves-1). No split can save more than one.
        if m < 2 * min_size or one <= price + 1.e-10:
            pieces.append(ids)
            return
        children, _, _, _, dist = ward_tree(E, connectivity=graph, return_distance=True)
        mass = np.ones(2 * m - 1, dtype=int)
        sse, opt = np.zeros(2 * m - 1), np.zeros(2 * m - 1)
        split = np.zeros(2 * m - 1, dtype=bool)
        for u, ((l, r), d) in enumerate(zip(children, dist), m):
            mass[u] = mass[l] + mass[r]
            sse[u] = sse[l] + sse[r] + .5 * d * d
            trial = opt[l] + opt[r] + price
            split[u] = min(mass[l], mass[r]) >= min_size and trial < sse[u] - 1.e-10
            opt[u] = trial if split[u] else sse[u]
        todo, parts = [2 * m - 2], []
        while todo:
            u = todo.pop()
            if split[u]:
                todo.extend(children[u - m])
                continue
            stack, leaves = [u], []
            while stack:
                a = stack.pop()
                if a < m:
                    leaves.append(a)
                else:
                    stack.extend(children[a - m])
            q = np.asarray(leaves, dtype=int)
            parts.append(q)
            pieces.append(ids[q])
        if molecular_columns and len(parts) > 1:
            z = E[:, :molecular_columns]
            all_sse = (z * z).sum(0)
            between = sum(len(q) * z[q].mean(0) ** 2 for q in parts)
            gain = between - (len(parts) - 1) / max(1, m - len(parts)) * np.maximum(0., all_sse - between)
            cut_gain[:] += np.maximum(0., np.bincount(ch, weights=gain.reshape(-1, B).sum(0), minlength=C))

    for ids in sections:
        u = ids[usable[ids] & ~donor[ids]]
        q = u[spatial[u]]
        if len(q):
            k, cc = connected_components(G[q][:, q], directed=False)
            ix = np.argsort(cc, kind='stable')
            for p in np.split(q[ix], np.searchsorted(cc[ix], np.arange(1, k))):
                cut(p, True)
        cut(u[~spatial[u]], False)
    proposed = empty.copy()
    for i, p in enumerate(pieces):
        proposed[p] = i
    emit('proposed', proposed)
    K = len(pieces)
    if not K:
        return finish()
    ps = np.array([sec[p[0]] for p in pieces])
    pn = np.array([len(p) for p in pieces])
    ga, gb = sparse.triu(G, k=1).nonzero()
    touch = {tuple(sorted((int(i), int(j)))) for i, j in zip(proposed[ga], proposed[gb]) if min(i, j) >= 0 and i != j}

    windows = set()
    for a, b in zip(cuts[:-1], cuts[1:]):
        for w in {3, 4, 5, 7, 10, 15, 23, 35, b - a}:
            if 3 <= w <= b - a:
                windows.update((l, l + w) for l in range(a, b - w + 1, max(1, w // 10)))
                windows.add((b - w, b))
    if not windows:
        return finish()
    L, R = np.asarray(sorted(windows), dtype=int).T
    span, wc = R - L, ch[L]
    cw = [wc == c for c in range(C)]
    controls = []
    for c in range(C):
        z = np.flatnonzero((np.arange(C) != c) & (length >= 3))
        controls.append(z[np.argsort(np.abs(np.log(length[z] / length[c])), kind='stable')[:3]])
    coverage = max(3, int(np.ceil(.27 * active)))
    nh = H[usable].sum(0)
    mm = div(F[usable].sum(0), nh)
    prior = np.clip(div((F[usable] ** 2).sum(0), nh) - mm * mm, .008, .50)

    def moments(ids):
        y = F[ids]
        return np.stack((y.sum(0), (y * y).sum(0), H[ids].sum(0)))

    def stats(m):
        s, t, h = m
        mu = div(s, h)
        return mu, div(np.maximum(t - s * mu, 0.) + 5 * prior, np.maximum(h - 1., 0.) + 5.), h

    pm = np.array([moments(p) for p in pieces])
    pool_cache = {}

    def pool(g):
        if g not in pool_cache:
            pool_cache[g] = stats(pm[list(g)].sum(0))
        return pool_cache[g]

    def contrast(a, b):
        u, v, h = a
        r, s, k = b
        ok = (h >= 2) & (k >= 2)
        d = u - r
        d = np.where(ok, d - .74 * median(d, ok)[:, None], 0.)
        e = np.sqrt(v * (div(1.55, h) + .022) + s * (div(1.55, k) + .022) + .018 ** 2)
        return d, e, ok

    def restrict(p, keep):
        return p[0], p[1], p[2] & keep

    def scan(p, order=None):
        if order is None:
            d, e, h = (a[None] for a in p)
        else:
            d, e, h = (a[:, order].transpose(1, 0, 2) for a in p)

        def roll(z):
            t = prefix(z)
            return t[..., R] - t[..., L]

        nn = roll(h)
        mu = div(roll(d * h), nn)
        err = np.sqrt(div(roll(e * e * h), nn) * (.40 + div(.60, nn)))
        sign = np.where(mu[:, :1] >= 0, 1., -1.)
        same = np.where(sign > 0, roll((d > .018) & h), roll((d < -.018) & h))
        ok = (nn >= np.maximum(2., .55 * span)) & (same >= np.maximum(2., .57 * nn))
        z = np.minimum(div(mu * sign, err), mu * sign / .028).min(1)
        z = np.where(ok.all(1), np.maximum(0., z), 0.)
        return (z[0], mu[0]) if order is None else z

    permutations = []
    for draw in range(15):
        blocks = []
        w = 2 + draw % 2
        for j, (a, b) in enumerate(zip(cuts[:-1], cuts[1:])):
            ix = np.r_[a, np.arange(a + 1 + (draw + j) % w, b, w), b]
            blocks.extend(np.arange(l, r) for l, r in zip(ix[:-1], ix[1:]))
        t = 1. + np.arange(len(blocks))
        key = np.mod(t * np.sqrt(2. + draw) + np.sin(t * (1.37 + draw)), 1.)
        permutations.append(np.concatenate([blocks[i] for i in np.argsort(key, kind='stable')]))
    permutations = np.asarray(permutations)

    def coherent(p, top, limit=2):
        # Preserve panel agreement and short-range correlation in the control.
        # This stress test is not a post-selection p-value.
        hits = 0
        for ix in range(0, len(permutations), 5):
            hits += np.count_nonzero(scan(p, permutations[ix:ix + 5]).max(1) >= top - 1.e-10)
            if hits > limit:
                return False
        return top > 0.

    def shape(p):
        d, e, h = p
        sm, ok = smooth(d, h, 1)
        ok &= h
        return (float(np.sqrt(div((sm * sm * ok).sum(), ok.sum()))),
                float(np.sqrt(div((e * e * h).sum(), h.sum()))), int(h.sum(1).min()))

    def equivalent(p, peak):
        gap, err, num = shape(p)
        return num >= coverage and gap < .052 and err < .137 and peak < 1.32

    def best(sc, keep=None):
        if keep is None:
            j = int(np.argmax(sc))
            return j, float(sc[j])
        j = int(np.argmax(np.where(keep, sc, -1.)))
        return j, float(sc[j]) if keep[j] else 0.

    def aligned(p, j, sign):
        d, e, h = (a[:, L[j]:R[j]] for a in p)
        hn = h.sum(1)
        mu = div((d * h).sum(1), hn)
        se = np.sqrt(div((e * e * h).sum(1), hn) * (.44 + div(.56, hn)))
        return np.where(hn >= max(2., .53 * span[j]), sign * mu / np.maximum(.026, se), 0.)

    def flanks(p, j, sign):
        l, r = L[j], R[j]
        d, e, h = p
        hn = h[:, l:r].sum(1)
        mu = div((d[:, l:r] * h[:, l:r]).sum(1), hn)
        checked, passed = 0, 0
        w = min(6, r - l)
        for a, b in ((max(lo[l], l - w), l), (r, min(hi[l], r + w))):
            nn = h[:, a:b].sum(1)
            if nn.min() < 2 or hn.min() < 2:
                continue
            z = div((d[:, a:b] * h[:, a:b]).sum(1), nn)
            se = np.sqrt(div((e[:, a:b] ** 2 * h[:, a:b]).sum(1), nn))
            checked += 1
            passed += int(np.all(sign * (mu - z) >= np.maximum(.047, .85 * se)))
        return checked, passed

    def witness(sc):
        return np.stack([sc[..., m].max(axis=-1, initial=0.) for m in cw], axis=-1)

    def orientation(ev):
        if not ev.size:
            return 0.
        z = np.sort(np.minimum(ev, 4.5), axis=0)
        a = z[-1] + (.30 * z[-2] if len(z) > 1 else 0.)
        a = np.sort(a)[::-1]
        return float(a[0] + .55 * a[1:3].sum())

    def step_sections(inside, outside, j, sign):
        # Competing explanation for a sole event: a smooth spatial program.
        # Compare short cross-boundary edges to same-side edges using raw spot
        # contrasts, not the smoothed features on which Ward was cut.
        l, r = int(L[j]), int(R[j])
        w = min(6, r - l)
        flank = np.r_[max(lo[l], l - w):l, r:min(hi[l], r + w)].astype(int)
        if len(flank) < 2:
            return 0
        hc = H[:, :, l:r].sum(2)
        hf = H[:, :, flank].sum(2)
        good = ((hc >= max(2., .55 * (r - l))) & (hf >= 2)).all(1)
        z = sign * (div(F[:, :, l:r].sum(2), hc) - div(F[:, :, flank].sum(2), hf))
        ok = good[ga] & good[gb]
        a, b = ga[ok], gb[ok]
        ix = (inside[a] & outside[b]) | (outside[a] & inside[b])
        a1, b1 = a[ix], b[ix]
        left = np.where(inside[a1], a1, b1)
        right = np.where(inside[a1], b1, a1)
        support = 0
        for s in np.unique(sec[left]):
            take = np.flatnonzero(sec[left] == s)
            dist = np.sum((xy[left[take]] - xy[right[take]]) ** 2, axis=1)
            used, keep = set(), []
            for k in take[np.argsort(dist, kind='stable')]:
                u, v = int(left[k]), int(right[k])
                if u not in used and v not in used:
                    keep.append(k)
                    used.update((u, v))
            if len(keep) < 5:
                continue
            # Restrict controls to local edges of comparable physical length.
            u, v = left[keep], right[keep]
            within = (sec[a] == s) & ((inside[a] & inside[b]) | (outside[a] & outside[b]))
            ai, bi = a[within], b[within]
            dd = np.sum((xy[ai] - xy[bi]) ** 2, axis=1)
            limit = np.quantile(np.sum((xy[u] - xy[v]) ** 2, axis=1), .8)
            near = dd <= 1.3 * limit + 1.e-12
            if near.sum() < 5:
                continue
            noise = np.median(np.abs(z[ai[near]] - z[bi[near]]), axis=0)
            jump = z[u] - z[v]
            ik, ok = inside & good & (sec == s), outside & good & (sec == s)
            plate = np.median(z[ik], axis=0) - np.median(z[ok], axis=0)
            floor = np.maximum.reduce((np.full(2, .045), 1.10 * noise, .49 * plate))
            support += int((np.median(jump, axis=0) > floor).all() and ((jump > 0).mean(0) >= .70).all())
        return support

    roots = []
    if supplied:
        roots = [((), np.flatnonzero(fitted))]
    else:
        # Distributed gene centering is not a discrete reference annotation.
        eq = np.eye(K, dtype=bool)
        for i in range(K):
            for j in range(i):
                p = contrast(pool((i,)), pool((j,)))
                g, e, h = shape(p)
                if h >= coverage and g < .058 and e < .157:
                    eq[i, j] = eq[j, i] = scan(p)[0].max() < 1.35
        candidates = {(i,) for i in range(K)}
        for i in range(K):
            g = [i]
            for j in np.flatnonzero(eq[i]):
                if j != i and eq[j, g].all():
                    g.append(int(j))
            candidates.add(tuple(sorted(g)))
        ranked = []
        for g in sorted(candidates):
            base = pool(g)
            sc = np.array([scan(contrast(pool((i,)), base))[0] for i in range(K)])
            ev = witness(sc)
            ev[list(g)] = 0.
            merit = orientation(ev) + .13 * np.log1p(len(set(ps[list(g)])))
            ranked.append((-merit, g))
        for _, g in sorted(ranked)[:10]:
            roots.append((g, np.concatenate([pieces[i] for i in g])))

    def model(root, rr, extra=False):
        base = stats(moments(rr))
        anchor = np.zeros(K, dtype=bool)
        anchor[list(root)] = True
        local_base = {}
        measured = set()
        for s in np.unique(ps):
            ids = rr[sec[rr] == s]
            if len(ids) < 3:
                local_base[s] = base
                continue
            a, v, h = stats(moments(ids))
            b, u, k = base
            q = np.where(k >= 2, h / (h + 9.), 1.)
            local_base[s] = (q * a + (1. - q) * b,
                             q * v + (1. - q) * u + q * (1. - q) * (a - b) ** 2,
                             q * h + (1. - q) * k)
            measured.add(s)

        def by_section(g):
            z = {}
            for s in np.unique(ps[list(g)]):
                ids = tuple(i for i in g if ps[i] == s)
                z[s] = contrast(pool(ids), local_base[s])
            return z

        def mix(profiles):
            if len(profiles) == 1:
                return profiles[0]
            d, e, h = (np.stack(v) for v in zip(*profiles))
            pre = div(h, np.maximum(.025 ** 2, e * e))
            den = pre.sum(0)
            w = div(pre, den)
            mu = (w * d).sum(0)
            var = div(.69, den) + .31 * (w * e).sum(0) ** 2 + .33 * (w * (d - mu) ** 2).sum(0)
            return mu, np.sqrt(var), den > 0

        pp = [contrast(pool((i,)), local_base[ps[i]]) for i in range(K)]
        ss = [scan(p) for p in pp]
        peaks = np.array([z.max() for z, _ in ss])
        normal = np.array([equivalent(p, t) for p, t in zip(pp, peaks)]) | anchor
        ev = witness(np.array([z for z, _ in ss]))
        ev[normal] = 0.
        depart = (peaks >= 1.8) & ~normal
        cost = np.full((K, K), np.inf)
        compatible, tight = np.eye(K, dtype=bool), np.eye(K, dtype=bool)
        for i in range(K):
            for j in range(i):
                if (normal[i] and depart[j]) or (normal[j] and depart[i]):
                    continue
                if (anchor[i] and not normal[j]) or (anchor[j] and not normal[i]):
                    continue
                raw = contrast(pool((i,)), pool((j,)))
                p = raw
                if ps[i] != ps[j] and ps[i] in measured and ps[j] in measured:
                    d, e, h = pp[i]
                    f, u, k = pp[j]
                    ok = h & k
                    v = .78 * (d - f) + .22 * raw[0]
                    p = np.where(ok, v - .65 * median(v, ok)[:, None], 0.), np.sqrt(.70 * (e * e + u * u) + .30 * raw[1] ** 2), ok
                gap, err, num = shape(p)
                if num < coverage or gap > .122 or err > .219:
                    continue
                peak = scan(p)[0].max()
                if peak >= 2.12 and coherent(p, peak):
                    continue
                driver = wc[np.argmax(np.maximum(ss[i][0], ss[j][0]))]
                bonus = 0.
                if ps[i] != ps[j] and not (normal[i] or normal[j]):
                    for a, b in ((i, j), (j, i)):
                        l, t = best(ss[a][0], wc != driver)
                        if t >= 1.20:
                            sg = np.sign(ss[a][1][:, l].sum())
                            bonus = max(bonus, .18 * np.clip(aligned(pp[b], l, sg).min() - .65, 0., 1.4))
                d = gap / np.clip(err, .047, .102) + .23 * min(3.5, peak) - bonus
                cost[i, j] = cost[j, i] = d
                compatible[i, j] = compatible[j, i] = d < 1.59 and gap < .109
                tight[i, j] = tight[j, i] = gap < .052 and err < .158 and peak < 1.34 and num >= .35 * active

        links = []
        for s in np.unique(ps):
            a = np.flatnonzero(ps == s)
            for t in np.unique(ps[ps > s]):
                b = np.flatnonzero(ps == t)
                d = cost[np.ix_(a, b)]
                eligible = (d < 1.26) & (d <= d.min(1)[:, None] + .20) & (d <= d.min(0)[None, :] + .20)
                for i, j in zip(*np.nonzero(eligible)):
                    left = a[d[:, j] <= d[i, j] + .12]
                    right = b[d[i] <= d[i, j] + .12]
                    if not compatible[a[i], left].all() or not compatible[b[j], right].all():
                        eligible[i, j] = False
                obj = np.c_[np.where(eligible, d - 1.26, 1.), np.zeros((len(a), len(a)))]
                ii, jj = linear_sum_assignment(obj)
                links.extend((0, float(d[i, j]), int(a[i]), int(b[j])) for i, j in zip(ii, jj) if j < len(b) and eligible[i, j])
        if extra:
            for i in range(K):
                for j in range(i):
                    d = cost[i, j]
                    same = ps[i] == ps[j]
                    if not tight[i, j] or d >= (.75 if same else .86) or (same and (j, i) not in touch):
                        continue
                    a = np.flatnonzero((ps == ps[i]) & (cost[j] <= d + .16))
                    b = np.flatnonzero((ps == ps[j]) & (cost[i] <= d + .16))
                    if compatible[i, a].all() and compatible[j, b].all():
                        links.append((1, float(d), j, i))
        owner = np.arange(K)
        groups = {i: (i,) for i in range(K)}
        for tier, _, i, j in sorted(links):
            a, b = int(owner[i]), int(owner[j])
            if a == b:
                continue
            g, h = groups[a], groups[b]
            ix = np.ix_(g, h)
            if not compatible[ix].all() or (tier and not tight[ix].all()):
                continue
            if len(g) + len(h) > 2:
                d, e, ok = mix(list(by_section(g).values()))
                f, u, k = mix(list(by_section(h).values()))
                p = d - f, np.sqrt(.78 * (e * e + u * u)), ok & k
                q = scan(p)[0].max()
                if q >= 2.06 and coherent(p, q):
                    continue
            owner[list(h)] = a
            groups[a] = tuple(sorted(g + h))
            del groups[b]
        groups = tuple(sorted(groups.values()))
        for j, g in enumerate(groups):
            owner[list(g)] = j
        adj = {tuple(sorted((int(owner[i]), int(owner[j])))) for i, j in touch if owner[i] != owner[j]}
        local = [by_section(g) for g in groups]
        prof = [mix(list(z.values())) for z in local]
        val = [scan(p) for p in prof]
        sc = np.array([z for z, _ in val])
        fx = np.array([z for _, z in val])
        avail = tuple(j for j, g in enumerate(groups) if not anchor[list(g)].any() and not equivalent(prof[j], sc[j].max()))
        result = dict(rr=rr, root=root, normal=normal, ev=ev, groups=groups, local=local, prof=prof,
                      merit=0., attempt=orientation(ev), lead=-1, sign=0., concentrated=False, single=False,
                      role=np.zeros(len(groups)), piece=np.zeros(K),
                      by_section=by_section, mix=mix, piece_profiles=pp)
        if not avail:
            return result
        aa = set(avail)
        pools = {(j,) for j in avail} | {p for p in adj if set(p) <= aa} | {avail}
        strongest = []
        for j in np.argsort(-sc[list(avail)].max(0), kind='stable'):
            if len(strongest) >= 8 or sc[list(avail), j].max() < 1.12:
                break
            if any(wc[j] == wc[k] and min(R[j], R[k]) - max(L[j], L[k]) > .55 * min(span[j], span[k]) for k in strongest):
                continue
            strongest.append(j)
            for sign in (-1., 1.):
                pools.add(tuple(k for k in avail if sc[k, j] >= .76 and sign * fx[k, 0, j] > 0.))
        tickets = []
        for key in sorted(pools - {()}):
            if len(key) == 1:
                s = key[0]
                p, z, f, loc = prof[s], sc[s], fx[s], local[s]
            else:
                g = tuple(sorted(i for s in key for i in groups[s]))
                loc = by_section(g)
                p = mix(list(loc.values()))
                z, f = scan(p)
            j, q = best(z)
            if q >= 2.46 + .10 * (not supplied):
                tickets.append((q, key, j, p, z, f, loc))
        for q, key, j, p, z, f, loc in sorted(tickets, key=lambda a: (-a[0], len(a[1]), a[1]))[:16]:
            if not coherent(p, q):
                continue
            c, sg = wc[j], np.sign(f[:, j].sum())
            off = wc != c
            k, runner = best(z, off)
            sg2 = np.sign(f[:, k].sum()) if runner else 0.
            ctrl = controls[c]
            keep = [z[wc != d].max(initial=0.) for d in ctrl]
            mol_dep = runner < .72 * (np.median(keep) if keep else q)
            cut_dep = cut_gain[c] > .45 * cut_gain.sum() and cut_gain[c] > 1.55 * (np.median(cut_gain[ctrl]) if len(ctrl) else 0.)
            concentrated = bool(mol_dep and (cut_dep or runner < .49 * q))
            _, edge1 = flanks(p, j, sg)
            _, edge2 = flanks(p, k, sg2) if runner else (0, 0)
            off_rep = sum(aligned(v, k, sg2).min() >= 1.04 for v in loc.values()) if runner else 0
            dual = (q >= 2.68 and runner >= 2.25 + .18 * (sg2 == sg) + .24 * concentrated
                    and (edge2 or (edge1 and sg2 != sg) or runner >= 2.80)
                    and (not concentrated or off_rep >= 2 or (edge2 and runner >= 2.85))
                    and coherent(restrict(p, ch != c), runner))
            private = {}
            for s in avail:
                k2, v = best(sc[s], off)
                if v < 2.55 + .18 * (not supplied) + .27 * concentrated or q < 2.81:
                    continue
                sg3 = np.sign(fx[s, :, k2].sum())
                rep = sum(aligned(a, k2, sg3).min() >= 1.05 for a in local[s].values())
                if (flanks(prof[s], k2, sg3)[1] or (v >= 2.94 and sg3 != sg)) and (not concentrated or rep >= 2 or v >= 3.04):
                    if coherent(restrict(prof[s], ch != c), v):
                        private[s] = (k2, sg3, v)

            single = False
            if not (dual or private) and q >= 4.45 + .20 * (not supplied):
                tested, jumps = flanks(p, j, sg)
                terminal = (L[j] == lo[L[j]]) ^ (R[j] == hi[L[j]])
                reps = sum(aligned(a, j, sg).min() >= 1.66 and flanks(a, j, sg)[1] >= 1 for a in loc.values())
                mid = (L[j] + R[j]) // 2
                halves = []
                for a, b in ((L[j], mid), (mid, R[j])):
                    hh = p[2][:, a:b]
                    halves.append(sg * div((p[0][:, a:b] * hh).sum(1), hh.sum(1)))
                plateau = (np.minimum(*halves) >= np.maximum(.070, .56 * np.maximum(*halves))).all()
                geometry = ((reps >= 2 and (jumps == 2 or (jumps == 1 and terminal)) and q >= 4.45 + .25 * concentrated + .20 * (not supplied))
                            or (jumps == 2 and q >= 5.05 + .27 * (not supplied)))
                if plateau and span[j] >= 5 and tested == jumps and geometry:
                    inside, outside = np.zeros(n, bool), np.zeros(n, bool)
                    outside[rr] = True
                    for i in np.flatnonzero(normal):
                        outside[pieces[i]] = True
                    for s in key:
                        for i in groups[s]:
                            inside[pieces[i]] = True
                    outside &= ~inside
                    required = 2 if jumps == 1 or not supplied else 1
                    single = step_sections(inside, outside, j, sg) >= required
            if not (dual or private or single):
                continue
            shared = [(j, sg)] + ([(k, sg2)] if dual else [])
            role = np.zeros(len(groups))
            part = np.zeros(K)
            for s in avail:
                tests = shared + ([(private[s][0], private[s][1])] if s in private else [])
                a, b = max(tests, key=lambda t: aligned(prof[s], *t).min())
                score = float(aligned(prof[s], a, b).min())
                if score < (.91 if s in key else 1.08):
                    continue
                g = groups[s]
                agree = np.array([aligned(pp[i], a, b).min() for i in g])
                if normal[list(g)].any() or (agree < -1.0).any() or agree.max() < .73:
                    continue
                role[s] = score
                part[list(g)] = np.minimum(3., score) * np.where(agree >= .55, 1., .72)
            if not role.any():
                continue
            off_power = max(runner if dual else 0., max((v[2] for v in private.values()), default=0.))
            merit = (.59 * min(q, 5.1) + .47 * min(off_power, 3.7) + .18 * np.log1p(len(loc))
                     + .16 * np.log1p(np.minimum(role, 2.4).sum()) - .14 * concentrated)
            if merit > result['merit']:
                result.update(merit=float(merit), lead=j, sign=sg, concentrated=concentrated,
                              single=single, role=role, piece=part)

        # Separate regional admission from the specimen ticket. A secondary
        # event can admit a population without being used to qualify the tissue.
        if result['merit'] > 0. and not result['single']:
            c = wc[result['lead']]
            for s in avail:
                if result['role'][s] > 0.:
                    continue
                g = groups[s]
                if normal[list(g)].any():
                    continue
                j, q = best(sc[s], wc != c)
                if q < 2.08 + .12 * (not supplied) + .20 * result['concentrated']:
                    continue
                sign = np.sign(fx[s, :, j].sum())
                rep = sum(aligned(a, j, sign).min() >= 1.04 for a in local[s].values())
                _, jumps = flanks(prof[s], j, sign)
                if not (rep >= 2 or jumps == 2 or (jumps == 1 and q >= 2.54)):
                    continue
                agree = np.array([aligned(pp[i], j, sign).min() for i in g])
                if agree.max() < .95 or (agree < -.75).any():
                    continue
                if coherent(restrict(prof[s], ch != c), q):
                    result['role'][s] = min(q, 2.35)
                    result['piece'][list(g)] = np.where(agree >= .52, q, .70 * q)
        return result

    def mosaic(m, groups):
        # A second specimen test on locked whole populations. It is not a new
        # segmentation and changes no winning ticket from the original test.
        local = [m['by_section'](g) for g in groups]
        mix = m['mix']
        prof = [mix(list(v.values())) for v in local]
        ss = [scan(p) for p in prof]
        eligible = [s for s, g in enumerate(groups)
                    if not m['normal'][list(g)].any() and shape(prof[s])[2] >= coverage]
        if not eligible or C < 2:
            return None
        events = []
        for s in eligible:
            z, f = ss[s]
            for c in np.flatnonzero(length >= 3):
                j, q = best(z, cw[c])
                if q >= 1.78 + .10 * (not supplied):
                    events.append((q, s, j, float(np.sign(f[:, j].sum()))))
        events.sort(key=lambda a: (-a[0], a[1], a[2]))
        if len(events) < 2:
            return None

        # The edge/replication observations refer to the same fixed interval,
        # not to a different peak picked in each section. Neither agreement of
        # the two gene panels nor spatial separation alone counts as replication.
        checked = {}
        def validation(e, exclude=-1):
            q, s, j, sg = e
            key = s, j, exclude
            if key not in checked:
                p = prof[s]
                jumps = flanks(p, j, sg)[1]
                reps = sum(aligned(a, j, sg).min() >= 1.07 for a in local[s].values())
                contrary = any(aligned(a, j, sg).max() <= -.86 for a in local[s].values())
                ok = not contrary and bool(jumps or reps >= 2)
                if ok:
                    ok = coherent(p if exclude < 0 else restrict(p, ch != exclude), q)
                checked[key] = bool(ok), jumps, reps
            return checked[key]

        def levels(p, j, sg):
            d, e, h = (a[:, L[j]:R[j]] for a in p)
            nn = h.sum(1)
            mu = sg * div((d * h).sum(1), nn)
            se = np.sqrt(div((e * e * h).sum(1), nn) * (.44 + div(.56, nn)))
            return mu, se, nn

        def amplitude_residual(a, b, j, sg):
            # Fit a one-program null on the leading interval only. Predict a
            # different chromosome without fitting its effect. Error includes
            # uncertainty in transporting the fitted loading to that chromosome.
            u, eu, nu = levels(a, j, sg)
            v, ev, nv = levels(b, j, sg)
            if min(nu.min(), nv.min()) < max(2., .55 * span[j]):
                return None
            if min(u.min(), v.min()) < .034:
                return None
            r = u.mean() / v.mean()
            if not .34 <= r <= 2.95:
                return None
            discord = abs(np.log(u[0] / v[0]) - np.log(u[1] / v[1]))
            if discord > .69:
                return None
            tau = np.clip(.45 * np.hypot(np.mean(eu) / u.mean(), np.mean(ev) / v.mean()) + .26 * discord, .11, .48)
            d, e, h = a
            f, g, k = b
            ok = h & k
            k1 = np.sqrt(r)
            diff = d / k1 - k1 * f
            diff = np.where(ok, diff - .70 * median(diff, ok)[:, None], 0.)
            err = np.sqrt((e / k1) ** 2 + (k1 * g) ** 2 + (tau * k1 * f) ** 2)
            return diff, err, ok

        pairs = []
        for e in events[:12]:
            q, s, j, sg = e
            c = wc[j]
            if q < 2.16 + .12 * (not supplied):
                break
            ok, jump1, rep1 = validation(e)
            if not ok:
                continue
            # Keep alternatives outside the lead chromosome even when many
            # populations have a strong contrast on that chromosome.
            off = [f for f in events if wc[f[2]] != c][:16]
            for f in off:
                v, t, k, tg = f
                if v < 1.86 + .10 * (not supplied):
                    break
                valid, jump2, rep2 = validation(f, c)
                if not valid:
                    continue
                residual_score = 0.
                # Test the secondary effect against another population with the
                # same signed leading event, rather than against normal twice.
                alternatives = [i for i in eligible if i != t and aligned(prof[i], j, sg).min() >= .95]
                alternatives.sort(key=lambda i: (i != s, -aligned(prof[i], j, sg).min(), i))
                for i in alternatives[:4]:
                    p = amplitude_residual(prof[t], prof[i], j, sg)
                    if p is None:
                        continue
                    z, _ = scan(p)
                    score = float(z[k])
                    if (score >= 1.62 + .12 * (not supplied) and aligned(p, k, tg).min() >= 1.43
                            and (flanks(p, k, tg)[1] or rep2 >= 2)
                            and coherent(restrict(p, ch != c), score, limit=3)):
                        residual_score = max(residual_score, score)
                # A specimen with one observed population can still have CNA.
                # For this route a second signed event must be present within
                # that population; amplitudes of one tracked locus cannot win.
                paired = (s == t and sg != tg and q >= 2.37 + .10 * (not supplied)
                          and v >= 1.99 + .12 * (not supplied)
                          and ((jump1 + jump2 >= 3) or (jump1 and jump2 and max(rep1, rep2) >= 2)
                               or (min(rep1, rep2) >= 2 and jump1 + jump2 >= 1)))
                if not (residual_score or paired):
                    continue
                strength = (.60 * min(q, 5.1) + .52 * min(v, 3.7)
                            + .18 * min(residual_score, 2.8) + .12 * min(3, jump1 + jump2)
                            + .14 * min(2, max(rep1, rep2)))
                pairs.append((float(strength), e, f))
        if not pairs:
            return None
        for strength, e, f in sorted(pairs, key=lambda a: (-a[0], a[1][1:3], a[2][1:3])):
            role, piece = np.zeros(len(groups)), np.zeros(K)
            for s in eligible:
                g = groups[s]
                for _, origin, j, sg in (e, f):
                    score = float(aligned(prof[s], j, sg).min())
                    if score < (1.00 if s == origin else 1.25):
                        continue
                    agree = np.array([aligned(m['piece_profiles'][i], j, sg).min() for i in g])
                    if agree.max() < .85 or (agree < -.78).any():
                        continue
                    role[s] = max(role[s], min(score, 3.))
                    piece[list(g)] = np.maximum(piece[list(g)], np.minimum(score, 3.) * np.where(agree >= .53, 1., .72))
            if role[e[1]] <= 0. or role[f[1]] <= 0.:
                continue
            return dict(m, groups=groups, local=local, prof=prof, merit=strength,
                        lead=e[2], sign=e[3], single=False, concentrated=False, role=role, piece=piece)
        return None

    def reference_transport(m):
        # Test the fitted anchor against itself out of section. A quiet clone
        # can pass transport, so this only supports a reference together with
        # a margin over distinct, observationally plausible alternatives.
        rr = m['rr']
        good = np.zeros(n, dtype=bool)
        passed, contradicted = 0, 0
        for s in np.unique(sec[rr]):
            test = rr[sec[rr] == s]
            train = rr[sec[rr] != s]
            if min(len(test), len(train)) < 4:
                continue
            p = contrast(stats(moments(test)), stats(moments(train)))
            gap, err, num = shape(p)
            if num < coverage or err > .155:
                continue
            q = scan(p)[0].max()
            if gap < .050 and err < .137 and q < 1.27:
                passed += 1
                good[test] = True
            elif q >= 1.85 and coherent(p, q):
                contradicted += 1
        return passed, contradicted, good

    pair_cache = {}

    def replicated_pair(m, i, k):
        key = (id(m), min(i, k), max(i, k))
        if key not in pair_cache:
            pair_cache[key] = transported_residual(m, key[1], key[2])
        return pair_cache[key]

    def transported_residual(m, i, k):
        j = m['lead']
        off = ch != wc[j]
        a, b = m['local'][i], m['local'][k]
        profiles = []
        sl = slice(L[j], R[j])
        for s in sorted(set(a) & set(b)):
            d, e, h = a[s]
            f, g, v = b[s]
            ok = h & v
            hh = ok[:, sl]
            nn = hh.sum(1)
            if nn.min() < max(2., .55 * span[j]):
                continue
            mu = np.array([div((z[:, sl] * hh).sum(1), nn) for z in (d, f)])
            se = np.sqrt(np.array([div((z[:, sl] ** 2 * hh).sum(1), nn) for z in (e, g)])
                         * (.44 + div(.56, nn)))
            u, v = mu.mean(1)
            size = np.hypot(u, v)
            discord = np.linalg.norm(mu[:, 0] - mu[:, 1])
            if size < .065 or discord > .70 * size:
                continue
            # Project perpendicular to the lead loading; no off-lead fit.
            x, y = v / size, u / size
            tau = max(.10, (.56 * np.linalg.norm(se.mean(1)) + .28 * discord) / size)
            if tau > .58:
                continue
            ok &= off
            z = x * d - y * f
            z = np.where(ok, z - .65 * median(z, ok)[:, None], 0.)
            err = np.sqrt((x * e) ** 2 + (y * g) ** 2 + (tau * (y * d + x * f)) ** 2)
            profiles.append((z, err, ok))
        if len(profiles) < 2:
            return False
        scans = [scan(p) for p in profiles]
        pairs = [(a, b) for a in range(len(scans)) for b in range(a)]
        strength = 0.
        for a, b in pairs:
            x, f = scans[a]
            y, g = scans[b]
            same = (f[0] * g[0] > 0.) & (np.minimum(x, y) >= 1.04)
            score = np.where(same & (wc != wc[j]) & (span >= 4), np.sqrt(x * y), 0.)
            for l in np.argsort(-score, kind='stable')[:4]:
                if score[l] <= max(strength, 1.40 + .10 * (not supplied)):
                    break
                sign = np.sign(f[0, l])
                if not any(aligned(p, l, sign).max() < -.85 for p in profiles):
                    strength = float(score[l])
                    break
        if not strength:
            return False
        hits = 0
        for t in range(0, len(permutations), 5):
            null = [scan(p, permutations[t:t + 5]) for p in profiles]
            peak = np.maximum.reduce([(null[a] * null[b]).max(1) for a, b in pairs])
            hits += np.count_nonzero(peak >= strength * strength - 1.e-10)
            if hits > 2:
                return False
        return True

    def concentration_guard(m):
        ids = list(map(int, np.flatnonzero(m['role'] > 0.)))
        j, sign = m['lead'], m['sign']
        c = wc[j]
        profiles = [(m['prof'][i], m['local'][i], m['groups'][i]) for i in ids]
        pieces_tested = tuple(sorted(k for i in ids for k in m['groups'][i]))
        loc = m['by_section'](pieces_tested)
        profiles.append((m['mix'](list(loc.values())), loc, pieces_tested))
        scores = np.maximum.reduce([scan(p)[0] for p, _, _ in profiles])
        peak = scores.max()
        off = scores[wc != c].max(initial=0.)
        ctrl = controls[c]
        held = [scores[wc != d].max(initial=0.) for d in ctrl]
        drivers = cut_gain[c] > .45 * cut_gain.sum()
        if not (peak > 0. and off < .70 * (np.median(held) if held else peak)
                and (drivers or off < .49 * peak)):
            return False, True
        for a, i in enumerate(ids):
            for k in ids[:a]:
                if replicated_pair(m, i, k):
                    return True, True
        # A single event may qualify, but a smooth spatial program is a rival.
        outside = np.zeros(n, bool)
        outside[m['rr']] = True
        for i in np.flatnonzero(m['normal']):
            outside[pieces[i]] = True
        for p, loc, group in profiles:
            if span[j] < 5 or scan(p)[0][j] < 4.58 + .20 * (not supplied):
                continue
            tested, jumps = flanks(p, j, sign)
            terminal = (L[j] == lo[L[j]]) ^ (R[j] == hi[L[j]])
            if tested != jumps or not (jumps == 2 or (terminal and jumps == 1)):
                continue
            reps = sum(aligned(a, j, sign).min() >= 1.55 and flanks(a, j, sign)[1] >= 1
                       for a in loc.values())
            if (len(loc) >= 2 and reps < 2) or (len(loc) == 1 and (jumps < 2 or scan(p)[0][j] < 5.20)):
                continue
            inside = np.zeros(n, bool)
            for k in group:
                inside[pieces[k]] = True
            if step_sections(inside, outside & ~inside, j, sign) >= (2 if terminal else 1):
                return True, True
        return True, False

    def labels_for(groups):
        a = empty.copy()
        for j, g in enumerate(groups):
            for i in g:
                a[pieces[i]] = j
        return a

    primary = [model(g, rr) for g, rr in roots]
    chosen = max(primary, key=lambda m: (m['merit'], m['attempt']))
    emit('linked', labels_for(chosen['groups']))
    ens = [m for m in primary if m['merit'] > 0. and chosen['merit'] - m['merit'] <= .85]
    if policy != 'mosaic_primary_links':
        # Freeze primary root choices and the linked memberships for the
        # assembly comparison; only then try additional complete-link joins.
        switched = [model(m['root'], m['rr'], extra=True) for m in (ens or [chosen])]
        chosen = next(m for m in switched if m['root'] == chosen['root'])
        ens = [m for m in switched if m['merit'] > 0. and chosen['merit'] - m['merit'] <= .85]
    groups = chosen['groups']
    joined = labels_for(groups)
    emit('joined', joined)
    if chosen['merit'] <= 0.:
        alternative = mosaic(chosen, groups)
        if alternative is not None:
            chosen, ens = alternative, [alternative]
    fitted[chosen['rr']] = True
    if chosen['merit'] <= 0.:
        return finish()
    if policy == 'guarded':
        challenged, passed = concentration_guard(chosen)
        emit('guard_examined', joined if challenged else empty)
        emit('guard_passed', joined if challenged and passed else empty)
        if not passed:
            return finish()
    emit('tissue', joined)
    emit('role', np.where(np.isin(joined, np.flatnonzero(chosen['role'] > 0.)), joined, -1))
    weight = np.exp(np.array([(m['merit'] - chosen['merit']) / .52 for m in ens]))
    weight /= weight.sum()
    for m in ens:
        fitted[m['rr']] = True
    pos = weight @ np.array([m['piece'] > 0. for m in ens])
    bg = weight @ np.array([m['normal'] for m in ens])
    conf = np.array([np.average(pos[list(g)], weights=np.sqrt(pn[list(g)])) for g in groups])
    role = chosen['role'].copy()
    allowed = (role > 0.) & (conf >= (.60 if not supplied else .50))
    for j, g in enumerate(groups):
        if bg[list(g)].max() >= .59:
            allowed[j] = False
    lead = chosen['lead']
    c = wc[lead]
    sg = chosen['sign']

    if policy == 'reference_vote' and not supplied:
        options = []
        for m in primary:
            good, bad, _ = reference_transport(m)
            if not bad:
                options.append((m, .21 * min(good, 3)))
        examined = []
        before = allowed.copy()
        for j, g in enumerate(groups):
            if len(options) < 2:
                break
            other = np.ones(K, bool)
            other[list(g)] = False
            rows = []
            for m, _ in options:
                loc = m['by_section'](g)
                p = m['mix'](list(loc.values()))
                z, f = scan(p)
                rows.append((loc, p, z, np.sign(f[0]), equivalent(p, z.max())))
            rescue, dissent = None, None
            for d in np.flatnonzero((length >= 3) & (np.arange(C) != c)):
                # Neither this population nor the test chromosome orients the baseline.
                ranks = np.array([orientation(m['ev'][other][:, np.arange(C) != d]) + bonus
                                  for m, bonus in options])
                near = np.flatnonzero(ranks >= ranks.max() - .44)
                if ranks.max() < 2.15 or len(near) < 2:
                    continue
                examined.append(j)
                z = np.array([rows[a][2] for a in near])
                signs = np.array([rows[a][3] for a in near])
                k0, _ = best(z.max(0), cw[d])
                if any(rows[a][4] for a in near) and z[:, k0].max() >= 1.86:
                    dissent = near
                    continue
                k, q = best(z.min(0), cw[d] & (np.abs(signs.sum(0)) == len(near)))
                if q < 1.90 or chosen['single']:
                    continue
                sign = signs[0, k]
                for a in near:
                    loc, p, zz, _, _ = rows[a]
                    reps = sum(aligned(v, k, sign).min() >= 1.05 for v in loc.values())
                    if not (reps >= 2 or (q >= 2.30 and flanks(p, k, sign)[1] == 2)):
                        break
                    if not coherent(restrict(p, ch == d), zz[k]):
                        break
                else:
                    if rescue is None or q > rescue[0]:
                        rescue = (q, near)
            if dissent is not None and allowed[j]:
                allowed[j] = False
                used = dissent
            elif rescue is not None and dissent is None and not allowed[j]:
                q, used = rescue
                allowed[j], conf[j], role[j] = True, max(conf[j], .65), max(role[j], min(q, 2.35))
            else:
                continue
            for a in used:
                fitted[options[a][0]['rr']] = True
        emit('reference_reconsidered', np.where(np.isin(joined, examined), joined, -1))
        emit('reference_changed', np.where(np.isin(joined, np.flatnonzero(before != allowed)), joined, -1))

    if not supplied and allowed.any() and policy != 'reference_vote':
        protected = {i for j in np.flatnonzero(allowed) for i in groups[j]}
        for i in np.flatnonzero((bg >= .95) & (pos <= .04)):
            if i in protected:
                continue
            other = [m for m in ens if i not in m['root']]
            if other and all(m['normal'][i] for m in other):
                public[pieces[i]] = True
    admitted = empty.copy()
    for k in np.flatnonzero(allowed):
        admitted[joined == k] = k
    emit('admitted', admitted)
    if not allowed.any():
        return finish()

    def residual(a, b, scale):
        u, e, h = a
        v, f, k = b
        x, y, tau = scale
        ok = h & k
        d = x * u - y * v
        d = np.where(ok, d - .65 * median(d, ok)[:, None], 0.)
        err = np.sqrt(.74 * (x * x * e * e + y * y * f * f) + (tau * (x * u + y * v)) ** 2)
        return d, err, ok

    tested_pairs, supported_pairs = set(), set()

    def supplement(i, j, fallback):
        if len(set(chosen['local'][i]) & set(chosen['local'][j])) < 2:
            return fallback
        tested_pairs.update((i, j))
        if replicated_pair(chosen, i, j):
            supported_pairs.update((i, j))
            return 2
        return fallback

    def boundary(i, j):
        # 2: positive sibling witness. -1: measured common profile.
        # 0: inconclusive with coverage. -2: inadequate joint coverage.
        a, b = chosen['prof'][i], chosen['prof'][j]
        h = a[2][:, L[lead]:R[lead]] & b[2][:, L[lead]:R[lead]]
        nn = h.sum(1)
        u, v = [sg * div((p[0][:, L[lead]:R[lead]] * h).sum(1), nn) for p in (a, b)]
        scale = (1., 1., .12)
        if nn.min() >= max(2., .53 * span[lead]) and min(u.min(), v.min()) >= .025:
            ratio = np.clip(u.mean() / v.mean(), .18, 5.6)
            r = np.sqrt(ratio)
            discord = abs(np.diff(np.log(np.clip(u / v, .13, 7.7)))[0])
            scale = (1. / r, r, min(.36, .09 + .11 * abs(np.log(ratio)) + .40 * discord))
        p = residual(a, b, scale)
        if p[2].sum(1).min() < coverage:
            return supplement(i, j, -2)
        z, f = scan(p)
        off = wc != c
        k, q = best(z, off)
        left, right = chosen['local'][i], chosen['local'][j]
        both = sorted(set(left) & set(right))
        lim = (2.04 if both else 2.22) + .17 * chosen['concentrated'] + .10 * (not supplied)
        sign = np.sign(f[:, k].sum())
        rep, contrary = 0, 0
        if q >= 1.52:
            for s in both:
                v = aligned(residual(left[s], right[s], scale), k, sign)
                rep += int(v.min() >= .84)
                contrary += int(v.max() <= -.82)
        if not chosen['single'] and not contrary:
            if q >= lim or (q >= 1.63 and rep >= 2):
                if coherent(restrict(p, ch != c), q, limit=3 if rep >= 2 else 2):
                    return 2
            # For a weaker contrast, require either a bounded change measured
            # within one section or a second affected chromosome. A common
            # change in amplitude on the discovery chromosome cannot qualify.
            k2, q2 = best(z, off & (wc != wc[k]))
            bounded = rep >= 1 and flanks(p, k, sign)[1] == 2
            separate = q2 >= 1.52 and coherent(restrict(p, (ch != c) & (ch != wc[k])), q2, limit=3)
            if q >= lim - .30 and (bounded or separate) and coherent(restrict(p, ch != c), q):
                return 2
        eligible = cw[c] & ((R <= L[lead]) | (L >= R[lead]) |
                            ((span <= .60 * span[lead]) & (L > L[lead]) & (R < R[lead])))
        k, q = best(z, eligible)
        sign = np.sign(f[:, k].sum())
        if q >= lim + .53 and flanks(p, k, sign)[1] and coherent(p, q):
            if not chosen['single'] or (flanks(p, k, sign)[1] == 2 and
                    sum(aligned(residual(left[s], right[s], scale), k, sign).min() >= .94 for s in both) >= 2):
                return 2
        gap, err, num = shape(p)
        same = num >= coverage and gap < .054 and err < .146 and z[off | eligible].max(initial=0.) < 1.45
        return supplement(i, j, -1 if same else 0)

    utility = .55 * np.minimum(role, 3.) + .48 * conf + .17 * np.log1p([len(a) for a in chosen['local']])
    candidates = sorted(map(int, np.flatnonzero(allowed)), key=lambda j: (-utility[j], j))
    memo = {}

    def relation(i, j):
        k = tuple(sorted((i, j)))
        if k not in memo:
            memo[k] = boundary(*k)
        return memo[k]

    # Inconclusive edges cost utility but do not imply redundancy. In the
    # final set each sibling must have at least one positively supported edge.
    # Keep unresolved states in the search so a later group can supply a witness.
    beam = [(0., ())]
    winning = (float(utility[candidates[0]]), (candidates[0],))
    for j in candidates:
        add = []
        for v, a in beam:
            r = [relation(i, j) for i in a]
            if any(x < 0 for x in r):
                continue
            v2 = v + float(utility[j]) - .48 * r.count(0)
            a2 = a + (j,)
            add.append((v2, a2))
            if v2 > winning[0] and (len(a2) == 1 or all(any(i != k and relation(i, k) == 2 for k in a2) for i in a2)):
                winning = (v2, a2)
        beam = sorted(beam + add, key=lambda x: (-x[0], x[1]))[:32]
    emit('replicated_tested', np.where(np.isin(joined, sorted(tested_pairs)), joined, -1))
    emit('replicated_supported', np.where(np.isin(joined, sorted(supported_pairs)), joined, -1))
    labels = empty.copy()
    for j, a in enumerate(winning[1]):
        labels[joined == a] = j
    return finish(labels)
