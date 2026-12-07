import numpy as np
from scipy import sparse
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from sklearn.cluster import ward_tree

MEMBERSHIP_POLICY = 'crossfit_reference'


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
        for name in ('proposed', 'linked', 'joined', 'admitted'):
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

    def step_sections(inside, outside, j, sign, audit=False):
        # Competing explanation for a sole event: a smooth spatial program.
        # Compare short cross-boundary edges to same-side edges using raw spot
        # contrasts, not the smoothed features on which Ward was cut.
        l, r = int(L[j]), int(R[j])
        w = min(6, r - l)
        flank = np.r_[max(lo[l], l - w):l, r:min(hi[l], r + w)].astype(int)
        if len(flank) < 2:
            return (0, 0) if audit else 0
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
        support, continuity = 0, 0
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
            if audit and len(keep) >= 8 and min(ik.sum(), ok.sum()) >= 12:
                # Compare comparable-length edges near the observed interface,
                # not distant interior edges. These are descriptive checks,
                # not independent edge-level significance tests.
                cross_mid = .5 * (xy[u] + xy[v])
                within_mid = .5 * (xy[ai] + xy[bi])
                near &= cKDTree(cross_mid).query(within_mid)[0] <= 2.5 * np.sqrt(limit + 1.e-12)
                if near.sum() < 10:
                    continue
                local_noise = np.median(np.abs(z[ai[near]] - z[bi[near]]), axis=0)
                continuity += int(
                    (plate >= np.maximum(.09, 1.40 * local_noise)).all()
                    and (np.quantile(jump, .75, axis=0) < .58 * plate).all()
                    and (np.median(np.abs(jump), axis=0) <= np.maximum(.024, 1.15 * local_noise)).all())
        return (support, continuity) if audit else support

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

        # Link identity using relative profiles within each section. Fixed
        # windows discovered in either section must agree in the other after
        # a shared-amplitude adjustment; no cross-section XY comparisons.
        links, apart = [], set()
        link_score = np.where(normal[:, None], 0., np.stack([v[0] for v in ss]))
        link_lead = int(np.argmax(link_score.max(0)))
        link_off = wc != wc[link_lead]
        link_sign = np.sign(ss[int(np.argmax(link_score[:, link_lead]))][1][:, link_lead].sum())
        fingerprints, orders = {}, {}

        def fingerprint(i, j):
            key = (i, j)
            if key in fingerprints:
                return fingerprints[key]
            raw = contrast(pool((i,)), pool((j,)))
            u, e, h = pp[i]
            v, f, k = pp[j]
            a, b = L[link_lead], R[link_lead]
            ok = h & k
            hh = ok[:, a:b]
            nn = hh.sum(1)
            aa, bb = [link_sign * div((x[:, a:b] * hh).sum(1), nn) for x in (u, v)]
            p = raw
            if nn.min() >= max(2., .55 * (b - a)) and min(aa.min(), bb.min()) >= .028:
                ratio = np.clip(aa.mean() / bb.mean(), .25, 4.)
                scale = np.sqrt(ratio)
                delta = u / scale - v * scale
                delta = np.where(ok, delta - .65 * median(delta, ok)[:, None], 0.)
                disagreement = abs(float(np.diff(np.log(np.clip(aa / bb, .20, 5.)))[0]))
                tau = min(.34, .09 + .11 * abs(np.log(ratio)) + .32 * disagreement)
                err = np.sqrt(.77 * ((e / scale) ** 2 + (f * scale) ** 2)
                              + (tau * (u / scale + v * scale)) ** 2)
                p = delta, err, ok
            z, means = scan(p)
            fingerprints[key] = raw, p, z, means
            return fingerprints[key]

        def order(i, j, u, v):
            key = (i, j, u, v)
            if key in orders:
                return orders[key]
            raw, p, z, means = fingerprint(i, j)
            other, q, w, qm = fingerprint(u, v)
            by_sign = {1: {}, -1: {}}
            bounded = {1: 0., -1: 0.}
            for chrom in np.unique(wc[link_off]):
                here = wc == chrom
                x, _ = best(z, here)
                y, _ = best(w, here)
                for t in sorted({x, y}):
                    if max(z[t], w[t]) < 1.62:
                        continue
                    a = np.sign(means[:, t].sum())
                    b = np.sign(qm[:, t].sum())
                    if a == 0 or b == 0:
                        continue
                    strength = min(aligned(p, t, a).min(), aligned(q, t, b).min())
                    if strength < 1.13 or min(aligned(raw, t, a).min(), aligned(other, t, b).min()) < .71:
                        continue
                    direction = int(a * b)
                    scores = by_sign[direction]
                    scores[chrom] = max(scores.get(chrom, 0.), strength)
                    if strength >= 1.56 and max(z[t], w[t]) >= 2.02:
                        na, nb = flanks(p, t, a)[1], flanks(q, t, b)[1]
                        if min(na, nb) >= 1 and na + nb >= 3:
                            bounded[direction] = max(bounded[direction], strength)
            support = {}
            for direction, by_chrom in by_sign.items():
                peaks = sorted(by_chrom.values(), reverse=True)
                if len(peaks) >= 2 or bounded[direction]:
                    support[direction] = max(bounded[direction], .50 * sum(peaks[:2]))
            # Conflicting replicated orderings are not a swap instruction.
            result = next(iter(support.items())) if len(support) == 1 else (0, 0.)
            orders[key] = result
            return result

        check_links = policy != 'legacy_links' and link_off.any() and link_score.max() >= 1.20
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
                pairs = [(int(i), int(j)) for i, j in zip(ii, jj) if j < len(b) and eligible[i, j]]
                if check_links:
                    offers = []
                    for x, (i, j) in enumerate(pairs):
                        for y in range(x):
                            k, l = pairs[y]
                            if max(d[i, l], d[k, j]) >= 1.26:
                                continue
                            premium = d[i, l] + d[k, j] - d[i, j] - d[k, l]
                            if premium > .27:
                                continue
                            direction, power = order(int(a[i]), int(a[k]), int(b[j]), int(b[l]))
                            if direction == -1:
                                offers.append((premium - .32 * power, x, y))
                    used = set()
                    for _, x, y in sorted(offers):
                        if x in used or y in used:
                            continue
                        used.update((x, y))
                        i, j = pairs[x]
                        k, l = pairs[y]
                        apart.update([(int(a[i]), int(b[j])), (int(a[k]), int(b[l]))])
                        pairs[x], pairs[y] = (i, l), (k, j)
                    # A replicated same-section distinction is a cannot-join
                    # constraint even if optional joins try to bridge it.
                    for x, (i, j) in enumerate(pairs):
                        for y in range(x):
                            k, l = pairs[y]
                            if order(int(a[i]), int(a[k]), int(b[j]), int(b[l]))[0] == 1:
                                apart.update([(int(a[i]), int(a[k])), (int(b[j]), int(b[l]))])
                links.extend((0, float(d[i, j]), int(a[i]), int(b[j])) for i, j in pairs)
        for i, j in sorted(apart):
            compatible[i, j] = compatible[j, i] = False
            tight[i, j] = tight[j, i] = False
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
                      project=by_section, mixer=mix, atoms=pp, marks=(), ticket=None)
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
                              single=single, role=role, piece=part, marks=tuple(shared), ticket=(key, z.copy()))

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
    if policy != 'primary_links':
        # Freeze primary root choices and the linked memberships for the
        # assembly comparison; only then try additional complete-link joins.
        switched = [model(m['root'], m['rr'], extra=True) for m in (ens or [chosen])]
        chosen = next(m for m in switched if m['root'] == chosen['root'])
        ens = [m for m in switched if m['merit'] > 0. and chosen['merit'] - m['merit'] <= .85]
    groups = chosen['groups']
    joined = labels_for(groups)
    emit('joined', joined)
    fitted[chosen['rr']] = True
    if chosen['merit'] <= 0.:
        return finish()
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

    # Freeze the original admissions before testing weaker regions. Rescued
    # regions are not allowed to define templates for subsequent rescues.
    core = allowed.copy()
    predictive = policy == 'predictive_reference' and not supplied and len(ens) > 1
    if core.any() and not chosen['single']:
        off = wc != c
        other_chr = (np.arange(C) != c) & (length >= 3)
        projected = {}

        def view(m, j):
            key = (id(m), j)
            if key not in projected:
                if m is chosen:
                    loc, p = m['local'][j], m['prof'][j]
                else:
                    # Refit the contrast, not the membership or its links.
                    loc = m['project'](groups[j])
                    p = m['mixer'](list(loc.values()))
                z, f = scan(p)
                overlap = any(i in m['root'] for i in groups[j])
                whole = all(i in m['root'] for i in groups[j])
                normal = whole or (not overlap and equivalent(p, z.max()))
                projected[key] = (p, z, f, loc, overlap, normal)
            return projected[key]

        def scores(p, marks):
            return np.array([aligned(p, k, s).min() for k, s in marks])

        def repeats(loc, k, s, floor=1.02):
            return sum(aligned(p, k, s).min() >= floor for p in loc.values())

        def intact(j, marks):
            # Missing windows neither corroborate nor contradict. Require
            # observed support in at least one constituent at each locus.
            for k, s in marks:
                v = np.array([aligned(chosen['atoms'][i], k, s) for i in groups[j]])
                if v.min(1).max() < .53 or (v.max(1) < -.88).any():
                    return False
            return True

        templates = []
        for j in np.flatnonzero(core):
            p, z, f, loc, _, _ = view(chosen, j)
            k, q = best(z, off)
            s = np.sign(f[:, k].sum())
            marks = ((lead, sg), (k, s))
            if q < 2.30 or scores(p, marks).min() < 1.12:
                continue
            if not (flanks(p, k, s)[1] or repeats(loc, k, s) >= 2):
                continue
            if coherent(restrict(p, ch != c), q):
                templates.append((int(j), marks, q))
        templates.sort(key=lambda a: (-a[2], a[0]))

        def two_peak(z):
            a = np.sort(witness(z)[..., other_chr], axis=-1)
            return np.minimum(a[..., -1], 2.65) + .85 * np.minimum(a[..., -2], 2.30)

        def diffuse_control(p, z):
            # Re-run the same two-chromosome maximum, preserving gene-panel
            # pairing and short local runs. This is a stress test, not a p-value.
            t = two_peak(z)
            hits = 0
            p = restrict(p, ch != c)
            for a in range(0, len(permutations), 5):
                zz = scan(p, permutations[a:a + 5])
                hits += int(np.count_nonzero(two_peak(zz) >= t - 1.e-10))
                if hits > 2:
                    return False
            return True

        def tickets(j):
            p, z, f, loc, overlap, normal = view(chosen, j)
            if overlap or normal or p[2].sum(1).min() < coverage:
                return []
            out = []
            k, q = best(z, off)
            if q >= 1.74:
                s = np.sign(f[:, k].sum())
                jumps = flanks(p, k, s)[1]
                rep = repeats(loc, k, s)
                bump = .13 * chosen['concentrated']
                if ((q >= 2.30 + bump and jumps == 2)
                        or (q >= 2.17 + bump and rep >= 2 and jumps >= 1)):
                    if coherent(restrict(p, ch != c), q):
                        out.append((min(2.25, q), ((k, s),)))
                h, r = best(z, off & (wc != wc[k]))
                if other_chr.sum() >= 2 and r >= 1.49 + bump:
                    v = np.sign(f[:, h].sum())
                    marks = ((k, s), (h, v))
                    plausible = (jumps == 2 or flanks(p, h, v)[1] == 2
                                 or (rep >= 2 and repeats(loc, h, v, .86) >= 2))
                    if plausible and scores(p, marks).min() >= .94 and diffuse_control(p, z):
                        out.append((min(2.10, .57 * (q + r)), marks))
            for owner, marks, _ in templates:
                if owner == j:
                    continue
                a = scores(p, marks)
                if a.min() < .72 or a.sum() < 1.92:
                    continue
                h, s = marks[1]
                if chosen['concentrated'] and not (flanks(p, h, s)[1] or repeats(loc, h, s, .76) >= 2):
                    continue
                out.append((min(1.78, .72 * a.sum()), marks))
            return sorted((t for t in out if intact(j, t[1])), reverse=True)

        def reference_weights(j):
            if not predictive:
                return weight
            others = [(owner, marks) for owner, marks, _ in templates if owner != j]
            if not others:
                return weight
            # The query supplies neither a template nor a scoring region.
            # Retain the original tissue-ticket weights as a bounded prior;
            # test whether each reference preserves the other regional signals.
            ll = .45 * np.log(np.maximum(weight, 1.e-12))
            for a, m in enumerate(ens):
                vals = []
                for owner, marks in others:
                    p, _, _, _, overlap, normal = view(m, owner)
                    if overlap or normal:
                        vals.append(-1.)
                    else:
                        vals.append(np.clip((scores(p, marks).min() - .72) / .78, -1., 1.))
                ll[a] += 1.65 * np.mean(vals)
            w = np.exp(ll - ll.max())
            return w / w.sum()

        def assignment(j, marks, w):
            pos_mass, normal_mass = 0., 0.
            for m, a in zip(ens, w):
                p, _, _, _, overlap, normal = view(m, j)
                if normal:
                    normal_mass += a
                elif not overlap:
                    # A window without joint coverage contributes no positive
                    # vote. It is not evidence that the region is normal.
                    v = scores(p, marks)
                    if v.min() >= (.96 if len(marks) == 1 else .71):
                        pos_mass += a
            return pos_mass, normal_mass

        for j, g in enumerate(groups):
            if core[j] and not (predictive and conf[j] < .86):
                continue
            if chosen['normal'][list(g)].any():
                continue
            if not predictive and bg[list(g)].max() >= .59:
                continue
            w = reference_weights(j)
            opts = tickets(j)
            if core[j]:
                # Only overturn a legacy admission on measured normal
                # equivalence, not on disagreement or loss of coverage alone.
                marks = opts[0][1] if opts else tuple(
                    t for t in chosen['marks'] if scores(chosen['prof'][j], (t,))[0] >= 1.03)
                if marks:
                    a, b = assignment(j, marks, w)
                    if b >= .60 and a < .35:
                        allowed[j] = False
                continue
            for strength, marks in opts:
                a, b = assignment(j, marks, w)
                if a >= (.58 if predictive else .66) and b < .38:
                    allowed[j] = True
                    conf[j] = a
                    role[j] = max(role[j], min(1.85, strength))
                    break

    if policy == 'crossfit_reference' and not supplied and core.any() and not chosen['single']:
        seeds = [(j, marks) for j, marks, _ in templates]
        if len(chosen['marks']) == 2:
            marks = chosen['marks']
            seeds.extend((int(j), marks) for j in np.flatnonzero(core)
                         if scores(chosen['prof'][j], marks).min() >= 1.04)
        seeds = sorted(set(seeds))
        hypotheses = {}
        for m in ens + sorted(primary, key=lambda a: -a['merit']):
            if m['merit'] > 0. and m['merit'] >= chosen['merit'] - 1.15:
                hypotheses.setdefault(m['root'], m)
        candidates_ref = list(hypotheses.values())[:6]
        cv_cache = {}

        def heldout(m, j, omit):
            hide = tuple(sorted(set((j,) + omit)))
            key = (m['root'], j, hide)
            if key in cv_cache:
                return cv_cache[key]
            rr = m['rr'][~np.isin(joined[m['rr']], hide)]
            if len(rr) < max(4, .23 * len(m['rr'])):
                cv_cache[key] = None, rr, {}
                return cv_cache[key]
            base = stats(moments(rr))
            loc, atoms = {}, {}
            for s in np.unique(ps[list(groups[j])]):
                g = tuple(i for i in groups[j] if ps[i] == s)
                sub = rr[sec[rr] == s]
                ref = base
                if len(sub) >= 3:
                    u, v, h = stats(moments(sub))
                    x, y, k = base
                    w = np.where(k >= 2, h / (h + 9.), 1.)
                    ref = (w * u + (1. - w) * x,
                           w * v + (1. - w) * y + w * (1. - w) * (u - x) ** 2,
                           w * h + (1. - w) * k)
                loc[s] = contrast(pool(g), ref)
                for i in g:
                    atoms[i] = contrast(pool((i,)), ref)
            p = chosen['mixer'](list(loc.values()))
            cv_cache[key] = p, rr, atoms
            return cv_cache[key]

        def observed(p, marks):
            return p is not None and all(
                p[2][:, L[k]:R[k]].sum(1).min() >= max(2., .53 * span[k]) for k, _ in marks)

        if len(candidates_ref) >= 2:
            for j, g in enumerate(groups):
                if allowed[j] and conf[j] >= .86 and bg[list(g)].max() <= .24:
                    continue
                others = [(owner, marks) for owner, marks in seeds if owner != j]
                if not others:
                    continue
                ll, votes, supports, validated = [], [], [], []
                for m in candidates_ref:
                    evidence = []
                    for owner, marks in others:
                        p, _, _ = heldout(m, owner, (j,))
                        if observed(p, marks):
                            evidence.append(float(np.clip((scores(p, marks).min() - .78) / .75, -1., 1.)))
                    ll.append(.80 * (m['merit'] - chosen['merit']) + 1.35 * (np.mean(evidence) if evidence else 0.))
                    validated.append(any(x > 0. for x in evidence))
                    p, rr, atoms = heldout(m, j, ())
                    supports.append(rr)
                    vote, power = 0, 0.
                    if p is not None:
                        z, _ = scan(p)
                        if equivalent(p, z.max()):
                            vote = -1
                        else:
                            for _, marks in others:
                                if not observed(p, marks):
                                    continue
                                v = scores(p, marks)
                                intact_ref = all(
                                    not any(aligned(a, k, s).max() <= -.82 for a in atoms.values())
                                    and any(aligned(a, k, s).min() >= .55 for a in atoms.values())
                                    for k, s in marks)
                                if intact_ref and v.min() >= .88 and v.sum() >= 2.04:
                                    vote, power = 1, max(power, float(v.mean()))
                    votes.append((vote, power))
                w = np.exp(np.asarray(ll) - np.max(ll))
                w /= w.sum()
                # Depleted anchors and unmeasured loci are abstentions. Do
                # not renormalize mass onto the references that can vote.
                pos_mass = sum(q for q, (v, _), ok in zip(w, votes, validated) if v == 1 and ok)
                normal_mass = sum(q for q, (v, _) in zip(w, votes) if v == -1)
                for rr, (v, _) in zip(supports, votes):
                    if v != 0:
                        fitted[rr] = True
                if pos_mass >= .62 and normal_mass < .25:
                    allowed[j] = True
                    conf[j] = max(conf[j], pos_mass)
                    role[j] = max(role[j], min(1.85, max(r for _, r in votes)))
                elif normal_mass >= .68 and pos_mass < .24:
                    allowed[j] = False

    if not supplied and allowed.any():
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
            return -2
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
        if num >= coverage and gap < .054 and err < .146 and z[off | eligible].max(initial=0.) < 1.45:
            return -1
        return 0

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
    labels = empty.copy()
    for j, a in enumerate(winning[1]):
        labels[joined == a] = j

    def regulatory_explanation():
        if chosen['single'] or chosen['ticket'] is None or not len(controls[c]):
            return False
        key, z = chosen['ticket']
        off = wc != c
        rest = z[off].max(initial=0.)
        size_matched = np.median([z[wc != t].max(initial=0.) for t in controls[c]])
        # Dropping a chromosome is a sensitivity check only. All spot and
        # gene observations and all winning memberships remain unchanged.
        if size_matched <= 0. or rest >= .80 * size_matched:
            return False
        inside = np.isin(joined, key)
        outside = np.zeros(n, dtype=bool)
        outside[chosen['rr']] = True
        for i in np.flatnonzero(chosen['normal']):
            outside[pieces[i]] = True
        step, smooth_count = step_sections(inside, outside & ~inside, lead, sg, audit=True)
        if step or smooth_count < (1 if supplied else 2):
            return False
        # Check the frozen ordinary admissions, not the eventual winning
        # siblings. A localized residual departure defeats the shared-program
        # explanation even when its omission would change the specimen call.
        for j in np.flatnonzero(core):
            p = chosen['prof'][j]
            zz, means = scan(p)
            support = 0
            region = joined == j
            for chrom in np.unique(wc[off]):
                k, q = best(zz, wc == chrom)
                if q < 1.94:
                    continue
                s = np.sign(means[:, k].sum())
                edges = flanks(p, k, s)[1]
                rep = sum(aligned(a, k, s).min() >= 1.02 for a in chosen['local'][j].values())
                if not edges or (rep < 2 and (edges < 2 or q < 2.62)):
                    continue
                if not coherent(restrict(p, ch == chrom), q):
                    continue
                support += int(rep >= 2)
                if support >= 2 or (q >= 2.23 and edges == 2 and rep >= 2):
                    return False
                if edges == 2 and q >= 2.62 and step_sections(region, outside & ~region, k, s) >= 1:
                    return False
        return True

    return finish() if regulatory_explanation() else finish(labels)
