import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from sklearn.cluster import ward_tree

MEMBERSHIP_POLICY = 'joint'


def report_membership(name, labels):
    pass


def report_fitted_reference(mask):
    pass


def partition(obs):
    policy = MEMBERSHIP_POLICY
    x = np.asarray(obs['counts'])
    observed = np.asarray(obs['count_mask'], dtype=bool)
    n, ng = x.shape
    ref = np.asarray(obs['reference_mask'], dtype=bool).copy()
    donor = bool(ref.any())
    fitted = np.zeros(n, dtype=bool)
    proposed = np.full(n, -1, dtype=np.int64)
    labels = proposed.copy()

    def stop(before_proposal=False):
        if before_proposal:
            report_membership('proposed', proposed.copy())
        labels[ref] = -1
        report_fitted_reference(fitted.copy())
        report_membership('confirmed', labels.copy())
        return labels, ref

    def div(a, b):
        a, b = np.broadcast_arrays(a, b)
        return np.divide(a, b, out=np.zeros(a.shape, dtype=float), where=b > 0)

    def read(c):
        y = x[:, c].astype(float, copy=False)
        h = observed[:, c] & np.isfinite(y) & (y >= 0)
        return np.where(h, y, 0.), h

    ch = np.asarray(obs['bin_chromosomes'])
    B = len(ch)
    if not n or not ng or B < 3:
        return stop(True)
    _, ch = np.unique(ch, return_inverse=True)
    order = np.argsort(ch, kind='stable')
    inv = np.empty(B, dtype=int)
    inv[order] = np.arange(B)
    ch = ch[order]
    cuts = np.r_[0, np.flatnonzero(ch[1:] != ch[:-1]) + 1, B]
    lo, hi = np.repeat(cuts[:-1], np.diff(cuts)), np.repeat(cuts[1:], np.diff(cuts))
    gb = np.asarray(obs['gene_to_bin'], dtype=int)
    genes = np.flatnonzero((gb >= 0) & (gb < B))
    bins = inv[gb[genes]]
    order = np.argsort(bins, kind='stable')
    genes, bins = genes[order], bins[order]
    ptr = np.searchsorted(bins, np.arange(B + 1))
    if np.count_nonzero(np.diff(ptr)) < 3:
        return stop(True)

    total, seen = np.zeros(n), np.zeros(n)
    for a in range(0, ng, 256):
        y, h = read(slice(a, a + 256))
        total += y.sum(axis=1)
        seen += h.sum(axis=1)
    if not np.any(total > 0):
        return stop(True)
    depth = div(total, seen)
    size = np.clip(depth / np.median(depth[total > 0]), .06, 30.)
    abundance, expected = np.zeros(ng), np.zeros(n)
    for a in range(0, ng, 256):
        c = slice(a, a + 256)
        y, h = read(c)
        abundance[c] = div((y / size[:, None]).sum(axis=0), h.sum(axis=0))
        expected += h @ abundance[c]
    size = div(total, expected)
    if not np.any(size > 0):
        return stop(True)
    size = np.clip(size / np.median(size[size > 0]), .06, 30.)
    rn = ref & (total > 0)
    F = np.zeros((n, 2, B), dtype=float)
    H = np.zeros(F.shape, dtype=bool)
    for b in np.flatnonzero(np.diff(ptr)):
        c = genes[ptr[b]:ptr[b + 1]]
        c = c[np.argsort(-abundance[c], kind='stable')]
        for p in range(2):
            panel = c[(p - b) % 2::2]
            num, den = np.zeros(n), np.zeros(n)
            for a in range(0, len(panel), 256):
                c0 = panel[a:a + 256]
                y, h = read(c0)
                y = np.log1p(1.5 * y / size[:, None])
                k = h.sum(axis=0)
                mu = div(y.sum(axis=0), k)
                v = div((y*y).sum(axis=0), k) - mu*mu
                if donor:
                    mu = div(y[rn].sum(axis=0) + 5*mu, h[rn].sum(axis=0) + 5)
                w = np.sqrt(div(abundance[c0], abundance[c0] + .55)) * ((v > 1.e-8) & (k >= 3))
                num += (np.clip(y - mu, -3., 3.) * h) @ w
                den += h @ w
            F[:, p, b] = div(num, den)
            H[:, p, b] = den > 1.e-9
    fitted[:] = rn & H.any(axis=(1, 2))
    H &= (total > 0)[:, None, None]
    F = np.where(H, F, 0.)
    active = H.any(axis=(0, 1))
    usable = (total > 0) & (H.any(axis=1).sum(axis=1) >= max(3, int(np.ceil(.14*active.sum()))))
    if active.sum() < 3 or (usable & ~ref).sum() < 5:
        return stop(True)

    def pref(a):
        return np.concatenate((np.zeros(a.shape[:-1] + (1,)), np.cumsum(a, axis=-1)), axis=-1)

    def smooth(a, h, rad):
        l = np.maximum(lo, np.arange(B) - rad)
        r = np.minimum(hi, np.arange(B) + rad + 1)
        s, t = pref(a*h), pref(h)
        d = t[..., r] - t[..., l]
        return div(s[..., r] - s[..., l], d), d > 0

    def mid(a, h):
        return np.ma.median(np.ma.array(a, mask=~h), axis=-1).filled(0.)

    _, sec = np.unique(np.asarray(obs['section_ids']), return_inverse=True)
    sections = [np.flatnonzero(sec == s) for s in np.unique(sec)]
    global_mean = div(F[usable].sum(axis=0), H[usable].sum(axis=0))
    donor_mean = div(F[rn].sum(axis=0), H[rn].sum(axis=0))
    for ids in sections:
        rr = ids[rn[ids]]
        uu = ids[usable[ids]]
        if rr.size:
            h = H[rr].sum(axis=0)
            off = div(F[rr].sum(axis=0) - h*donor_mean, h + 7.)
        elif uu.size and len(sections) > 1:
            h = H[uu].sum(axis=0)
            d = div(F[uu].sum(axis=0) - h*global_mean, h + 20.)
            contig, _ = smooth(d, h > 0, 2)
            # Do not estimate a section's broad baseline from its occupants.
            # Without donors correct only the shrunk high-frequency shift.
            off = .60*(d - contig)
        else:
            continue
        F[ids] = np.where(H[ids], F[ids] - off, 0.)
    F = np.where(H, F - .65*mid(F, H)[..., None], 0.)

    xy = np.asarray(obs['coordinates'], dtype=float)
    spatial = np.asarray(obs['spatial_valid_mask'], dtype=bool) & np.isfinite(xy).all(axis=1)
    rows, cols, ww = [], [], []
    for ids in sections:
        q = ids[spatial[ids] & usable[ids]]
        if q.size < 2:
            continue
        k = min(9, len(q))
        d, j = cKDTree(xy[q]).query(xy[q], k=k)
        local = d[:, min(k - 1, 3)]
        typical = np.median(local[local > 0]) if np.any(local > 0) else 1.
        rad = np.maximum(local, .35*typical)
        rel = d / np.maximum(rad[:, None], rad[j])
        i = np.broadcast_to(np.arange(len(q))[:, None], j.shape)
        take = (i != j) & (rel <= 2.8)
        rows.append(q[i[take]])
        cols.append(q[j[take]])
        ww.append(np.exp(-rel[take]**2))
    G = sparse.csr_matrix((n, n), dtype=float)
    if rows:
        G = sparse.csr_matrix((np.concatenate(ww), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
        G = G.maximum(G.T).tocsr()
    P = sparse.diags(div(1., np.asarray(G.sum(axis=1)).ravel())) @ G
    v, h = F.sum(axis=1), H.sum(axis=1).astype(float)
    pv, ph = P @ v, P @ h
    den = .47*h + .40*ph + .13*(P @ ph)
    D = div(.47*v + .40*pv + .13*(P @ pv), den)
    DH = den > 0
    short, sh = smooth(D, DH, 1)
    broad, bh = smooth(D, DH, 3)

    def block(y, h, noise):
        z = np.where(h, y - div((y*h).sum(axis=0), h.sum(axis=0)), 0.)
        z /= np.maximum(noise, np.sqrt(np.mean(z*z, axis=0)))
        norm = np.sqrt(np.mean(np.sum(z*z, axis=1)))
        return z / norm if norm > 1.e-9 else None

    pieces = []

    def cut(ids, geo):
        m = len(ids)
        if m < 4:
            return
        blocks = [(block(short[ids], sh[ids], .045), .49), (block(broad[ids], bh[ids], .041), .30)]
        if geo:
            z = xy[ids] - xy[ids[0]]
            blocks.append((block(z, np.ones(z.shape, dtype=bool), 1.e-10), .21))
        # Squared distance is the sum of these weighted block distances.
        # Every nonconstant block has mean squared row norm one first.
        features = [np.sqrt(w)*z for z, w in blocks if z is not None]
        if not features:
            pieces.append(ids)
            return
        E = np.ascontiguousarray(np.concatenate(features, axis=1))
        E -= E.mean(axis=0)
        one = float(np.sum(E*E))
        graph = G[ids][:, ids] if geo else None
        local_loss = .16*one/m
        if graph is not None and graph.nnz:
            i, j = sparse.triu(graph, k=1).nonzero()
            if len(i):
                local_loss = float(np.median(np.sum((E[i]-E[j])**2, axis=1)))
        price = max(.025*one, (1.35 + .55*np.log1p(m))*local_loss)
        minimum = max(4, int(np.ceil(.012*m)))
        # SSE cannot go below zero. Saving one group-cost is impossible
        # if even eliminating every residual would not pay for it.
        if m < 2*minimum or one <= price + 1.e-10:
            pieces.append(ids)
            return
        children, _, _, _, dist = ward_tree(E, connectivity=graph if graph is not None and graph.nnz else None, return_distance=True)
        loss = np.zeros(2*m-1)
        fit = loss.copy()
        size = np.ones(len(loss), dtype=int)
        split = np.zeros(len(loss), dtype=bool)
        for u, ((a, b), d) in enumerate(zip(children, dist), m):
            size[u] = size[a] + size[b]
            loss[u] = loss[a] + loss[b] + .5*d*d
            alt = fit[a] + fit[b] + price
            split[u] = min(size[a], size[b]) >= minimum and alt < loss[u] - 1.e-10
            fit[u] = alt if split[u] else loss[u]
        todo = [2*m-2]
        while todo:
            u = todo.pop()
            if split[u]:
                todo.extend(children[u-m])
                continue
            stack, leaves = [u], []
            while stack:
                a = stack.pop()
                if a < m:
                    leaves.append(a)
                else:
                    stack.extend(children[a-m])
            pieces.append(ids[np.asarray(leaves, dtype=int)])

    for ids in sections:
        u = ids[usable[ids] & ~ref[ids]]
        q = u[spatial[u]]
        if q.size:
            nc, comp = connected_components(G[q][:, q], directed=False)
            order = np.argsort(comp, kind='stable')
            for c in np.split(q[order], np.searchsorted(comp[order], np.arange(1, nc))):
                cut(c, True)
        cut(u[~spatial[u]], False)
    for k, ids in enumerate(pieces):
        proposed[ids] = k
    report_membership('proposed', proposed.copy())
    K = len(pieces)
    if not K:
        return stop()
    pr = np.array([sec[p[0]] for p in pieces])

    windows = set()
    for a, b in zip(cuts[:-1], cuts[1:]):
        for w in {2, 3, 5, 8, 13, 21, b-a}:
            if 2 <= w <= b-a:
                windows.update((l, l+w) for l in range(a, b-w+1, max(1, w//9)))
                windows.add((b-w, b))
    if not windows:
        return stop()
    L, R = np.asarray(sorted(windows), dtype=int).T
    span, chrw = R-L, ch[L]
    hh = H[usable].sum(axis=0)
    mu = div(F[usable].sum(axis=0), hh)
    prior = np.clip(div((F[usable]**2).sum(axis=0), hh) - mu*mu, .008, .5)

    def moment(ids):
        y = F[ids]
        return np.stack((y.sum(axis=0), (y*y).sum(axis=0), H[ids].sum(axis=0)))

    def stats(m):
        s, t, h = m
        mu = div(s, h)
        v = div(np.maximum(t-s*mu, 0.) + 5*prior, np.maximum(h-1., 0.) + 5.)
        return mu, v, h

    moments = np.array([moment(a) for a in pieces])
    summaries = [stats(m) for m in moments]

    def compare(a, b):
        mu, v, h = a
        nu, u, j = b
        ok = (h >= 2) & (j >= 2)
        d = mu - nu
        d = np.where(ok, d - .75*mid(d, ok)[:, None], 0.)
        e = np.sqrt(v*(div(1.65, h)+.022) + u*(div(1.65, j)+.022) + .018**2)
        return d, e, ok

    def scan(profile, order=None):
        d, e, h = profile
        if order is None:
            d, e, h = d[None], e[None], h[None]
        else:
            d, e, h = (z[:, order].transpose(1, 0, 2) for z in (d, e, h))

        def roll(z):
            t = pref(z)
            return t[..., R] - t[..., L]

        nn = roll(h)
        effect = div(roll(d*h), nn)
        se = np.sqrt(div(roll(e*e*h), nn)*(.38 + div(.62, nn)))
        sign = np.where(effect[:, :1] >= 0., 1., -1.)
        agree = np.where(sign > 0, roll((d > .020) & h), roll((d < -.020) & h))
        valid = (nn >= np.maximum(2., .52*span)) & (agree >= np.maximum(2., .54*nn))
        score = np.minimum(div(effect*sign, se), effect*sign/.030).min(axis=1)
        score = np.where(valid.all(axis=1), np.maximum(0., score), 0.)
        return score*(1.+.08*np.minimum(1., (span-2)/4.)), effect

    # Preserve short runs and the joint missingness of the two gene views.
    # This is a filter for tract coherence, not a post-selection p-value.
    orders = []
    rng = np.random.default_rng(271)
    for draw in range(23):
        chunks = []
        for i, (a, b) in enumerate(zip(cuts[:-1], cuts[1:])):
            w = 2 + (draw % 2)
            starts = np.r_[a, np.arange(a+1+(draw+i)%w, b, w), b]
            chunks.extend(np.arange(l, r) for l, r in zip(starts[:-1], starts[1:]))
        orders.append(np.concatenate([chunks[i] for i in rng.permutation(len(chunks))]))
    orders = np.asarray(orders)

    def coherent(profile, top, limit):
        hits = 0
        for a in range(0, len(orders), 8):
            scores = scan(profile, orders[a:a+8])[0].max(axis=1)
            hits += int(np.count_nonzero(scores >= top-1.e-10))
            if hits > limit:
                return False
        return True

    def rms(a, h):
        return np.sqrt(div((a*a*h).sum(), h.sum()))

    def near(profile, top):
        d, e, h = profile
        s, v = smooth(d, h, 1)
        if h.sum(axis=1).min() < max(3, .32*active.sum()):
            return False
        return top < 1.42 and rms(s, v & h) < .052 and div((e*h).sum(), h.sum()) < .16

    def corr(a, b, h):
        if h.sum() < max(3, .30*active.sum()):
            return 0.
        a, b = a[h], b[h]
        a, b = a-a.mean(), b-b.mean()
        scale = np.linalg.norm(a)*np.linalg.norm(b)
        return float(a @ b / scale) if scale > 1.e-9 else 0.

    native = [smooth(mu, h >= 2, 2) for mu, _, h in summaries]
    aq = np.eye(K)
    for k in range(K):
        a, h = native[k]
        for j in range(k):
            b, q = native[j]
            within = min(corr(a[p], b[p], h[p] & q[p]) for p in range(2))
            across = min(corr(a[p], b[1-p], h[p] & q[1-p]) for p in range(2))
            aq[k, j] = aq[j, k] = .65*within + .35*across
    best = {}
    for s in np.unique(pr):
        jj = np.flatnonzero(pr == s)
        for k in np.flatnonzero(pr != s):
            rank = jj[np.argsort(-aq[k, jj], kind='stable')]
            j = rank[0]
            gap = aq[k, j]-aq[k, rank[1]] if len(rank) > 1 else 1.
            if aq[k, j] >= .39 and gap >= (.019 if aq[k, j] >= .68 else .055):
                best[k, s] = int(j)
    links = {(k, j) for (k, s), j in best.items() if k < j and best.get((j, pr[k])) == k}
    partners = [set() for _ in pieces]
    for k, j in links:
        partners[k].add(j)
        partners[j].add(k)
    ga, gb0 = sparse.triu(G, k=1).nonzero()
    aa, bb = proposed[ga], proposed[gb0]
    contact = {tuple(sorted((int(k), int(j)))) for k, j in zip(aa, bb) if k >= 0 and j >= 0 and k != j}
    pools = {(k,) for k in range(K)} | links | contact | {tuple(range(K))}
    pools |= {tuple(np.flatnonzero(pr == s)) for s in np.unique(pr)}
    for k in range(K):
        if len(partners[k]) >= 2:
            pools.add(tuple(sorted({k} | partners[k])))

    def pooled(ids):
        return summaries[ids[0]] if len(ids) == 1 else stats(moments[list(ids)].sum(axis=0))

    # Positive rescaling is the shared-program hypothesis. Refit the
    # relative amplitude in each view, shrinking toward a common slope.
    # A boundary must have a coherent residual, not just a larger signal.
    def residual(pa, pb, pd):
        a, _, h = pa
        b, _, j = pb
        d, e, ok = pd
        ok = ok & h & j
        u = .5*(a+b)
        w = div(ok, e*e)
        xy0 = (u*d*w).sum(axis=1)
        xx0 = (u*u*w).sum(axis=1)
        slope = div(xy0 + .55*xy0.sum(), xx0 + .55*xx0.sum() + .01)
        return np.where(ok, d - np.clip(slope, -1.92, 1.92)[:, None]*u, 0.), e, ok

    def templ(profile, w, means):
        d, e, h = profile
        l, r = L[w], R[w]
        h = h[:, l:r]
        nn = h.sum(axis=1)
        if np.any(nn < max(2., .45*span[w])):
            return 0.
        val = np.sign(means[:, w].sum())*div((d[:, l:r]*h).sum(axis=1), nn)
        se = np.sqrt(div((e[:, l:r]**2*h).sum(axis=1), nn)*(.42 + .58/nn))
        return float(max(0., min(div(val, se).min(), (val/np.maximum(.029, .23*np.abs(means[:, w]))).min())))

    if donor:
        rr = np.flatnonzero(fitted)
        if not len(rr):
            return stop()
        base = stats(moment(rr))
        hypotheses = [(rr, (), base, 0.)]
    else:
        # Each root is a whole-region hypothesis, possibly with equivalent
        # regions from other sections. Recurrence is not assumed to be normal.
        if K < 2:
            return stop()
        equivalent = np.eye(K, dtype=bool)
        strength = np.zeros((K, K))
        for k in range(K):
            for j in range(k):
                pd = compare(summaries[k], summaries[j])
                top = scan(pd)[0].max()
                strength[k, j] = strength[j, k] = top
                equivalent[k, j] = equivalent[j, k] = near(pd, top)
        roots = set()
        for k in range(K):
            root = [k]
            for j in sorted(np.flatnonzero(equivalent[k]), key=lambda j: (strength[k, j], -aq[k, j], j)):
                if j != k and equivalent[j, root].all():
                    root.append(int(j))
            roots.add(tuple(sorted(root)))
        hypotheses = []
        for root in sorted(roots):
            other = np.flatnonzero(~np.isin(np.arange(K), root))
            if not len(other):
                continue
            base = pooled(root)
            scores = np.array([scan(compare(summaries[k], base))[0][0] for k in other])
            tops = scores.max(axis=0)
            lead = int(np.argmax(tops))
            second = np.max(np.where(chrw != chrw[lead], tops, 0.))
            recurrence = np.count_nonzero(scores[:, lead] >= max(1.35, .48*tops[lead]))
            rank = min(4., tops[lead]) + .42*min(3., second) + .24*np.log1p(recurrence)
            hypotheses.append((np.concatenate([pieces[k] for k in root]), root, base, rank))
        # Screening budget, not a bound on the number of tumour identities.
        hypotheses.sort(key=lambda z: -z[3])
        hypotheses = hypotheses[:10]
    if not hypotheses:
        return stop()

    def evaluate(rr, root, base, rank):
        prof = [compare(s, base) for s in summaries]
        scanned = [scan(p)[0][0] for p in prof]
        normal = np.array([near(p, s.max()) for p, s in zip(prof, scanned)])
        normal[list(root)] = True
        other = tuple(np.flatnonzero(~normal))
        available = set(other)
        role = np.zeros(K)
        merit = 0.
        root_sections = np.unique(sec[rr])
        keys = {tuple(k for k in key if k in available) for key in pools}
        keys.add(other)
        keys.discard(())
        rc = {}
        for key in sorted(keys, key=lambda z: (len(z), z)):
            p = prof[key[0]] if len(key) == 1 else compare(pooled(key), base)
            sc, means = scan(p)
            sc, means = sc[0], means[0]
            lead = int(np.argmax(sc))
            top = sc[lead]
            local = np.isin(pr[list(key)], root_sections).any()
            if top < 2.40 + .13*(not donor) + .19*(not local):
                continue
            opp = (chrw != chrw[lead]) & (means[0]*means[0, lead] < 0)
            opposite = float(np.max(np.where(opp & (span >= 3), sc, 0.)))
            broad_balanced = (span[lead] >= 3 and top >= 3.05 + .10*(not donor) and opposite >= max(2.03, .49*top))
            carrier = {k: templ(prof[k], lead, means) for k in other}
            carriers = [k for k in other if carrier[k] >= (1.00 if k in key else 1.17)]
            if not carriers or (not broad_balanced and (len(carriers) < 2 or span[lead] < 3)):
                continue
            if not coherent(p, top, 2 if donor and local else 1):
                continue
            outside = ((R <= L[lead]) | (L >= R[lead])) & (span >= 3)
            branch = False
            for i, k in enumerate(carriers):
                for j in carriers[:i]:
                    pair = (j, k)
                    if pair not in rc:
                        rp = residual(prof[k], prof[j], compare(summaries[k], summaries[j]))
                        rc[pair] = rp, scan(rp)[0][0]
                    rp, rs = rc[pair]
                    q = np.max(np.where(outside, rs, 0.))
                    if q >= 2.22 + .12*(not donor) and coherent(rp, q, 2):
                        branch = True
                        break
                if branch:
                    break
            if not (branch or broad_balanced):
                continue
            picks = [lead]
            for w in np.argsort(-sc, kind='stable'):
                if sc[w] < max(1.78, .47*top) or len(picks) >= 5:
                    break
                if all(R[w] <= L[z] or L[w] >= R[z] for z in picks):
                    picks.append(int(w))
            strengths = {k: max(templ(prof[k], w, means) for w in picks) for k in other}
            merit = max(merit, .65*min(4.3, top) + .35*min(2.7, opposite) + .59*branch
                        + .48*np.log1p(len(carriers)) + .17*np.log1p(len(np.unique(pr[carriers]))))
            for k in other:
                t = strengths[k]
                if policy == 'local':
                    # The specimen can pass via a pool, but every retained
                    # region must now pass its own blind tract scan.
                    own = scanned[k].max()
                    if t >= 1.34 and own >= 2.46 + .12*(not donor) and coherent(prof[k], own, 2):
                        role[k] = max(role[k], min(own, t))
                elif t >= (1.04 if k in key else 1.24):
                    role[k] = max(role[k], t)
                elif carrier[k] >= .65 and any(j in key and strengths.get(j, 0.) >= 1.22 for j in partners[k]):
                    # A weak piece can be retained as a whole with a
                    # reciprocal partner, but needs same-sign local RNA.
                    role[k] = max(role[k], .85)
        if np.any(role > 0):
            merit += .25*np.log1p(np.minimum(role, 2.).sum())
        return (merit, rr, base, normal, role)

    models = [evaluate(*h) for h in hypotheses]
    viable = [m for m in models if m[0] > 0 and np.any(m[4] > 0)]
    if not viable:
        # Report the baseline of the strongest attempted explanation, not
        # a claimed set of normal spots on an RNA-negative specimen.
        m = max(models, key=lambda z: z[0])
        fitted[m[1]] = True
        if donor:
            for k in np.flatnonzero(m[3]):
                ref[pieces[k]] = True
        return stop()
    peak = max(m[0] for m in viable)
    viable = [m for m in viable if peak-m[0] <= .78]
    weights = np.exp(np.array([(m[0]-peak)/.57 for m in viable]))
    weights /= weights.sum()
    roles = np.array([m[4] for m in viable])
    vote = weights @ (roles > 0)
    support = weights @ np.minimum(roles, 3.)
    accepted = list(np.flatnonzero(vote >= (1.-1.e-9 if policy == 'consensus' else .57)))
    all_normal = np.logical_and.reduce([m[3] for m in viable])
    for m in viable:
        fitted[m[1]] = True
    for k in np.flatnonzero(all_normal & (vote == 0.)):
        ref[pieces[k]] = True
    if not accepted:
        return stop()

    def relation(aa, bb, threshold):
        # Compare only under roots that support both populations. For an
        # already linked population, use all of its supported pieces.
        mass, diff, sim, err = 0., 0., 0., 0.
        for w, m in zip(weights, viable):
            role = m[4]
            a = [k for k in aa if role[k] > 0]
            b = [k for k in bb if role[k] > 0]
            if not a or not b:
                continue
            sa, sb = pooled(a), pooled(b)
            pa, pb = compare(sa, m[2]), compare(sb, m[2])
            rp = residual(pa, pb, compare(sa, sb))
            d, e, h = rp
            if h.sum(axis=1).min() < max(3, .27*active.sum()):
                continue
            sc = scan(rp)[0][0]
            top = np.max(np.where(span >= 3, sc, 0.))
            if sc.max() >= max(2.55, threshold):
                top = sc.max()
            if top >= threshold and coherent(rp, top, 2 if top < 2.50 else 3):
                diff += w
            ua, ha = smooth(pa[0], pa[2], 2)
            ub, hb = smooth(pb[0], pb[2], 2)
            sim += w*min(corr(ua[p], ub[p], ha[p] & hb[p]) for p in range(2))
            ds, hs = smooth(d, h, 1)
            err += w*rms(ds, hs & h)
            mass += w
        if mass < .23:
            return False, 0., np.inf
        return diff >= .55*mass, sim/mass, err/mass

    M = len(accepted)
    compatible = np.eye(M, dtype=bool)
    edges = []
    gap = .18 if policy == 'local' else 0.
    for i, k in enumerate(accepted):
        for j, l in enumerate(accepted[:i]):
            pair = (l, k)
            same = pr[k] == pr[l]
            distinct, sim, err = relation([k], [l], (1.92 if same else 2.10) + gap)
            q = aq[k, l]
            compatible[i, j] = compatible[j, i] = not distinct and err < .113 and (sim >= .34 or q >= .38)
            link = (pair in links and err < .100 and (sim >= .31 or q >= .51))
            adjacent = (pair in contact and sim >= .59 and err < .078)
            match = (sim >= .76 and q >= (.39 if same else .48) and err < .081)
            if compatible[i, j] and (link or adjacent or match):
                edges.append((-(.45*q + .40*sim - 2.0*err + .15*link), i, j))
    owner = np.arange(M)
    clans = {i: [i] for i in range(M)}
    for _, i, j in sorted(edges):
        a, b = int(owner[i]), int(owner[j])
        if a != b and compatible[np.ix_(clans[a], clans[b])].all():
            owner[clans[b]] = a
            clans[a].extend(clans.pop(b))
    groups = [[accepted[i] for i in g] for g in clans.values()]
    groups.sort(key=lambda g: -(max(support[g]) + .24*np.log1p(sum(support[g]))))
    keep = []
    for g in groups:
        # Lack of a credible partner is not itself evidence for a new clone.
        # Unresolved pieces stay unassigned rather than adding fragment IDs.
        if all(relation(g, z, 1.91 + gap)[0] for z in keep):
            keep.append(g)
    for k, g in enumerate(keep):
        labels[np.concatenate([pieces[i] for i in g])] = k
    stop()

    # Only fill small, never-proposed holes. A rejected region, a reference,
    # or a confirmed spot cannot be moved by this spatial reassignment.
    if len(viable) == 1 and keep:
        fixed = labels.copy()
        b, _, h = viable[0][2]
        bg = div((b*(h > 0)).sum(axis=0), (h > 0).sum(axis=0))
        centers, coverage = [], []
        for k in range(len(keep)):
            take = fixed == k
            z = DH[take].sum(axis=0)
            centers.append(div((D[take]*DH[take]).sum(axis=0), z))
            coverage.append(z > 0)
        for i in np.flatnonzero((proposed < 0) & (fixed < 0) & ~ref & ~fitted & usable & spatial):
            l, r = G.indptr[i:i+2]
            nb, w = G.indices[l:r], G.data[l:r]
            yes = fixed[nb] >= 0
            if yes.sum() < 4:
                continue
            v = np.bincount(fixed[nb[yes]], weights=w[yes], minlength=len(keep))
            k = int(np.argmax(v))
            ok = DH[i] & coverage[k] & (h > 0).any(axis=0)
            if v[k] >= .82*w.sum() and ok.sum() >= 3:
                if np.sum((D[i, ok]-centers[k][ok])**2) < .70*np.sum((D[i, ok]-bg[ok])**2):
                    labels[i] = k
    return labels, ref

MEMBERSHIP_POLICY = 'consensus'
