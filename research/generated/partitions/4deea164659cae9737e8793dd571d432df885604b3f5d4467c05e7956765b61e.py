import numpy as np
from scipy import sparse
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from sklearn.cluster import ward_tree

MEMBERSHIP_POLICY = 'joint_regional'


def report_membership(name, labels):
    pass


def report_fitted_reference(mask):
    pass


def partition(obs):
    policy = MEMBERSHIP_POLICY
    counts = np.asarray(obs['counts'])
    observed = np.asarray(obs['count_mask'], dtype=bool)
    n, ng = counts.shape
    supplied = np.asarray(obs['reference_mask'], dtype=bool).copy()
    donor = bool(supplied.any())
    public = supplied.copy()
    fitted = np.zeros(n, dtype=bool)
    labels = np.full(n, -1, dtype=np.int64)
    stages = set()

    def emit(stage, a):
        stages.add(stage)
        report_membership(stage, a.copy())

    def finish():
        for stage in ('proposed', 'joined', 'admitted'):
            if stage not in stages:
                emit(stage, np.full(n, -1, dtype=np.int64))
        labels[public] = -1
        report_fitted_reference(fitted.copy())
        emit('confirmed', labels)
        return labels, public

    def div(a, b):
        a, b = np.broadcast_arrays(a, b)
        return np.divide(a, b, out=np.zeros(a.shape, dtype=float), where=b > 0)

    def read(c):
        y = counts[:, c].astype(float, copy=False)
        h = observed[:, c] & np.isfinite(y) & (y >= 0)
        return np.where(h, y, 0.), h

    chr0 = np.asarray(obs['bin_chromosomes'])
    B = len(chr0)
    if not n or not ng or B < 3:
        return finish()
    _, chr0 = np.unique(chr0, return_inverse=True)
    order = np.argsort(chr0, kind='stable')
    inv = np.empty(B, dtype=int)
    inv[order] = np.arange(B)
    chrom = chr0[order]
    cuts = np.r_[0, np.flatnonzero(chrom[1:] != chrom[:-1]) + 1, B]
    length = np.diff(cuts)
    C = len(length)
    lo, hi = np.repeat(cuts[:-1], length), np.repeat(cuts[1:], length)
    gb = np.asarray(obs['gene_to_bin'], dtype=int)
    genes = np.flatnonzero((gb >= 0) & (gb < B))
    bins = inv[gb[genes]]
    order = np.argsort(bins, kind='stable')
    genes, bins = genes[order], bins[order]
    ptr = np.searchsorted(bins, np.arange(B + 1))
    occupied = np.flatnonzero(np.diff(ptr))
    if len(occupied) < 3:
        return finish()

    total, seen = np.zeros(n), np.zeros(n)
    for a in range(0, ng, 256):
        y, h = read(slice(a, a + 256))
        total += y.sum(axis=1)
        seen += h.sum(axis=1)
    positive = total > 0
    if not positive.any():
        return finish()
    depth = div(total, seen)
    size = np.clip(depth / np.median(depth[positive]), .06, 30.)
    abundance, expected = np.zeros(ng), np.zeros(n)
    for a in range(0, ng, 256):
        c = slice(a, a + 256)
        y, h = read(c)
        abundance[c] = div((y / size[:, None]).sum(axis=0), h.sum(axis=0))
        expected += h @ abundance[c]
    size = div(total, expected)
    if not (size > 0).any():
        return finish()
    size = np.clip(size / np.median(size[size > 0]), .06, 30.)
    rn = supplied & positive
    F = np.zeros((n, 2, B))
    H = np.zeros(F.shape, dtype=bool)
    for b in occupied:
        c = genes[ptr[b]:ptr[b + 1]]
        c = c[np.argsort(-abundance[c], kind='stable')]
        for p in range(2):
            panel = c[(p-b) % 2::2]
            num, den = np.zeros(n), np.zeros(n)
            for a in range(0, len(panel), 256):
                cc = panel[a:a+256]
                y, h = read(cc)
                y = np.log1p(1.5*y/size[:, None])
                k = h.sum(axis=0)
                mu = div(y.sum(axis=0), k)
                v = div((y*y).sum(axis=0), k) - mu*mu
                if donor:
                    mu = div(y[rn].sum(axis=0)+4.*mu, h[rn].sum(axis=0)+4.)
                w = np.sqrt(div(abundance[cc], abundance[cc]+.55)) * ((v > 1.e-8) & (k >= 3))
                num += (np.clip(y-mu, -3., 3.) * h) @ w
                den += h @ w
            F[:, p, b] = div(num, den)
            H[:, p, b] = den > 1.e-9
    H &= positive[:, None, None]
    F = np.where(H, F, 0.)
    fitted[:] = rn & H.any(axis=(1, 2))
    active = H.any(axis=(0, 1)).sum()
    usable = positive & (H.any(axis=1).sum(axis=1) >= max(3, int(np.ceil(.15*active))))
    if active < 3 or (usable & ~supplied).sum() < 3:
        return finish()

    def prefix(a):
        return np.concatenate((np.zeros(a.shape[:-1]+(1,)), np.cumsum(a, axis=-1)), axis=-1)

    def smooth(a, h, rad):
        l = np.maximum(lo, np.arange(B)-rad)
        r = np.minimum(hi, np.arange(B)+rad+1)
        s, t = prefix(a*h), prefix(h)
        d = t[..., r]-t[..., l]
        return div(s[..., r]-s[..., l], d), d > 0

    def mid(a, h):
        return np.ma.median(np.ma.array(a, mask=~h), axis=-1).filled(0.)

    _, sec = np.unique(np.asarray(obs['section_ids']), return_inverse=True)
    sections = [np.flatnonzero(sec == s) for s in np.unique(sec)]
    center = div(F[usable].sum(axis=0), H[usable].sum(axis=0))
    donor_center = div(F[rn].sum(axis=0), H[rn].sum(axis=0))
    for ids in sections:
        rr = ids[fitted[ids]]
        uu = ids[usable[ids]]
        if len(rr):
            h = H[rr].sum(axis=0)
            offset = div(F[rr].sum(axis=0)-h*donor_center, h+7.)
        elif len(uu) and len(sections) > 1:
            h = H[uu].sum(axis=0)
            d = div(F[uu].sum(axis=0)-h*center, h+20.)
            broad, _ = smooth(d, h > 0, 2)
            offset = .57*(d-broad)
        else:
            continue
        F[ids] = np.where(H[ids], F[ids]-offset, 0.)
    F = np.where(H, F-.68*mid(F, H)[..., None], 0.)

    xy = np.asarray(obs['coordinates'], dtype=float)
    spatial = np.asarray(obs['spatial_valid_mask'], dtype=bool) & np.isfinite(xy).all(axis=1)
    row, col, weight = [], [], []
    for ids in sections:
        q = ids[spatial[ids] & usable[ids]]
        if len(q) < 2:
            continue
        k = min(9, len(q))
        d, j = cKDTree(xy[q]).query(xy[q], k=k)
        local = d[:, min(3, k-1)]
        typical = np.median(local[local > 0]) if np.any(local > 0) else 1.
        rad = np.maximum(local, .35*typical)
        rel = d / np.maximum(rad[:, None], rad[j])
        i = np.broadcast_to(np.arange(len(q))[:, None], j.shape)
        take = (i != j) & (rel <= 2.8)
        row.append(q[i[take]])
        col.append(q[j[take]])
        weight.append(np.exp(-rel[take]**2))
    G = sparse.csr_matrix((n,n), dtype=float)
    if row:
        G = sparse.csr_matrix((np.concatenate(weight), (np.concatenate(row), np.concatenate(col))), shape=(n,n))
    G = G.maximum(G.T).tocsr()
    P = sparse.diags(div(1., np.asarray(G.sum(axis=1)).ravel())) @ G
    v, h = F.sum(axis=1), H.sum(axis=1).astype(float)
    pv, ph = P @ v, P @ h
    den = .54*h + .34*ph + .12*(P @ ph)
    D = div(.54*v + .34*pv + .12*(P @ pv), den)
    short, sh = smooth(D, den > 0, 1)
    broad, bh = smooth(D, den > 0, 3)

    def block(y, h, noise):
        z = np.where(h, y-div((y*h).sum(axis=0), h.sum(axis=0)), 0.)
        z /= np.maximum(noise, np.sqrt(np.mean(z*z, axis=0)))
        norm = np.sqrt(np.mean(np.sum(z*z, axis=1)))
        return z/norm if norm > 1.e-9 else None

    pieces = []
    gain = np.zeros(C)

    def cut(ids, geo):
        m = len(ids)
        if m < 2:
            return
        zs = [(block(short[ids], sh[ids], .045), .48), (block(broad[ids], bh[ids], .040), .29)]
        mol = [np.sqrt(w)*z for z,w in zs if z is not None]
        blocks = list(mol)
        if geo:
            z = block(xy[ids]-xy[ids[0]], np.ones((m,2), dtype=bool), 1.e-10)
            if z is not None:
                blocks.append(np.sqrt(.23)*z)
        # Each block has unit mean squared row norm before weighting. The
        # molecular columns together contribute .77, not .77 per column.
        if not blocks:
            pieces.append(ids)
            return
        E = np.ascontiguousarray(np.concatenate(blocks, axis=1))
        E -= E.mean(axis=0)
        one = float(np.sum(E*E))
        graph = G[ids][:,ids] if geo else None
        local = .34*one/m
        if graph is not None and graph.nnz:
            a,b = sparse.triu(graph, k=1).nonzero()
            if len(a):
                local = float(np.median(np.sum((E[a]-E[b])**2, axis=1)))
        price = max(.024*one, (1.45+.53*np.log1p(m))*local)
        minimum = max(4, int(np.ceil(.012*m)))
        # Both quantities are total SSE. Even a zero-residual partition
        # cannot save more than 'one', regardless of its membership.
        if m < 2*minimum or one <= price+1.e-10:
            pieces.append(ids)
            return
        children, _, _, _, dist = ward_tree(E, connectivity=graph, return_distance=True)
        mass = np.ones(2*m-1, dtype=int)
        sse = np.zeros(2*m-1)
        opt = sse.copy()
        split = np.zeros(len(sse), dtype=bool)
        for u, ((a,b), d) in enumerate(zip(children, dist), m):
            mass[u] = mass[a]+mass[b]
            sse[u] = sse[a]+sse[b]+.5*d*d
            alt = opt[a]+opt[b]+price
            split[u] = min(mass[a],mass[b]) >= minimum and alt < sse[u]-1.e-10
            opt[u] = alt if split[u] else sse[u]
        todo, cells = [2*m-2], []
        while todo:
            u = todo.pop()
            if split[u]:
                todo.extend(children[u-m])
            else:
                stack, leaf = [u], []
                while stack:
                    j = stack.pop()
                    if j < m:
                        leaf.append(j)
                    else:
                        stack.extend(children[j-m])
                q = np.asarray(leaf, dtype=int)
                cells.append(q)
                pieces.append(ids[q])
        if len(cells) > 1 and mol:
            # Keep the cut and coordinate contribution fixed; measure
            # the chance-adjusted between-region molecular gain lost on deletion.
            z = E[:, :len(mol)*B]
            total0 = (z*z).sum(axis=0)
            between = sum(len(q)*z[q].mean(axis=0)**2 for q in cells)
            g = between - (len(cells)-1)/max(1,m-len(cells))*np.maximum(0.,total0-between)
            gain[:] += np.maximum(0., np.bincount(chrom, weights=g.reshape(-1,B).sum(axis=0), minlength=C))

    for ids in sections:
        u = ids[usable[ids] & ~supplied[ids]]
        q = u[spatial[u]]
        if len(q):
            nc, comp = connected_components(G[q][:,q], directed=False)
            order = np.argsort(comp, kind='stable')
            for p in np.split(q[order], np.searchsorted(comp[order], np.arange(1,nc))):
                cut(p, True)
        cut(u[~spatial[u]], False)
    proposed = np.full(n, -1, dtype=np.int64)
    for k,p in enumerate(pieces):
        proposed[p] = k
    emit('proposed', proposed)
    K = len(pieces)
    if not K:
        return finish()
    ps = np.array([sec[p[0]] for p in pieces])
    pn = np.array([len(p) for p in pieces])

    windows = set()
    for a,b in zip(cuts[:-1], cuts[1:]):
        for w in {2,3,4,6,9,14,22,35,b-a}:
            if 2 <= w <= b-a:
                windows.update((l,l+w) for l in range(a,b-w+1,max(1,w//9)))
                windows.add((b-w,b))
    if not windows or (donor and not fitted.any()):
        return finish()
    L,R = np.asarray(sorted(windows), dtype=int).T
    span, cw = R-L, chrom[L]
    regular = span >= 3
    by_chr = [regular & (cw == c) for c in range(C)]
    controls = []
    for c in range(C):
        j = np.flatnonzero((np.arange(C) != c) & (length >= 3))
        j = j[np.argsort(np.abs(np.log(length[j]/length[c])), kind='stable')]
        controls.append(j[:3])
    nh = H[usable].sum(axis=0)
    mm = div(F[usable].sum(axis=0), nh)
    prior = np.clip(div((F[usable]**2).sum(axis=0), nh)-mm*mm, .008, .50)
    cover = max(3., .27*active)

    def moments(ids):
        y = F[ids]
        return np.stack((y.sum(axis=0), (y*y).sum(axis=0), H[ids].sum(axis=0)))

    def stats(m):
        s,t,h = m
        mu = div(s,h)
        return mu, div(np.maximum(t-s*mu,0.)+5*prior,np.maximum(h-1.,0.)+5.), h

    pm = np.array([moments(p) for p in pieces])
    pools = {}

    def pool(g):
        if g not in pools:
            pools[g] = stats(pm[list(g)].sum(axis=0))
        return pools[g]

    def compare(a,b):
        mu,v,h = a
        nu,u,j = b
        ok = (h >= 2) & (j >= 2)
        d = mu-nu
        d = np.where(ok, d-.74*mid(d,ok)[:,None], 0.)
        e = np.sqrt(v*(div(1.55,h)+.022)+u*(div(1.55,j)+.022)+.018**2)
        return d,e,ok

    def scan(p, orders=None):
        if orders is None:
            d,e,h = (z[None] for z in p)
        else:
            d,e,h = (z[:,orders].transpose(1,0,2) for z in p)

        def roll(z):
            t = prefix(z)
            return t[...,R]-t[...,L]

        nn = roll(h)
        fx = div(roll(d*h),nn)
        se = np.sqrt(div(roll(e*e*h),nn)*(.40+div(.60,nn)))
        sign = np.where(fx[:,:1] >= 0, 1., -1.)
        agree = np.where(sign > 0, roll((d > .018)&h), roll((d < -.018)&h))
        good = (nn >= np.maximum(2.,.53*span)) & (agree >= np.maximum(2.,.55*nn))
        sc = np.minimum(div(fx*sign,se), fx*sign/.028).min(axis=1)
        sc = np.where(good.all(axis=1), np.maximum(sc,0.), 0.)
        sc *= 1.+.07*np.minimum(1.,(span-2)/4.)
        return (sc[0], fx[0]) if orders is None else sc

    # Both panels and masks move together. These shuffles challenge tract
    # coherence; they do not give p-values for data-selected memberships.
    permutations = []
    for draw in range(17):
        runs = []
        w = 2 + draw % 2
        for j,(a,b) in enumerate(zip(cuts[:-1],cuts[1:])):
            st = np.r_[a,np.arange(a+1+(draw+j)%w,b,w),b]
            runs.extend(np.arange(l,r) for l,r in zip(st[:-1],st[1:]))
        t = 1.+np.arange(len(runs), dtype=float)
        key = np.mod(t*np.sqrt(2.+draw)+np.sin(t*(1.37+draw)),1.)
        permutations.append(np.concatenate([runs[j] for j in np.argsort(key,kind='stable')]))
    permutations = np.asarray(permutations)

    def coherent(p, top, limit=2):
        if top <= 0.:
            return False
        hits = 0
        for j in range(0,len(permutations),6):
            hits += np.count_nonzero(scan(p,permutations[j:j+6]).max(axis=1) >= top-1.e-10)
            if hits > limit:
                return False
        return True

    def restrict(p, keep):
        return p[0],p[1],p[2] & keep

    def spread(p):
        d,e,h = p
        sm, hm = smooth(d,h,1)
        z = hm & h
        gap = np.sqrt(div((sm*sm*z).sum(),z.sum()))
        err = np.sqrt(div((e*e*h).sum(),h.sum()))
        return float(gap), float(err), int(h.sum(axis=1).min())

    def near(p, top):
        gap,err,count = spread(p)
        return count >= cover and gap < .052 and err < .155 and top < 1.40

    def align(p,j,sign):
        d,e,h = (z[:,L[j]:R[j]] for z in p)
        nn = h.sum(axis=1)
        if np.any(nn < max(2.,.5*span[j])):
            return np.zeros(2)
        val = sign*div((d*h).sum(axis=1),nn)
        err = np.sqrt(div((e*e*h).sum(axis=1),nn)*(.44+div(.56,nn)))
        return val/np.maximum(.026,err)

    def edges(p,j,sign):
        l,r = L[j],R[j]
        d,e,h = p
        ni = h[:,l:r].sum(axis=1)
        inner = div((d[:,l:r]*h[:,l:r]).sum(axis=1),ni)
        tested,passed = 0,0
        for a,b in ((max(lo[l],l-min(6,r-l)),l),(r,min(hi[l],r+min(6,r-l)))):
            nn = h[:,a:b].sum(axis=1)
            if nn.min() < 2 or ni.min() < 2:
                continue
            flank = div((d[:,a:b]*h[:,a:b]).sum(axis=1),nn)
            err = np.sqrt(div((e[:,a:b]**2*h[:,a:b]).sum(axis=1),nn))
            tested += 1
            passed += int(np.all(sign*(inner-flank) >= np.maximum(.044,.82*err)))
        return tested,passed

    def witness(scores):
        return np.stack([scores[...,m].max(axis=-1,initial=0.) for m in by_chr],axis=-1)

    ga,gb = sparse.triu(G,k=1).nonzero()
    contact = {tuple(sorted((int(i),int(j)))) for i,j in zip(proposed[ga],proposed[gb]) if i >= 0 and j >= 0 and i != j}
    distance = np.full((K,K),np.inf)
    compatible = np.eye(K,dtype=bool)
    tight = np.eye(K,dtype=bool)
    eq = np.eye(K,dtype=bool)
    for j in range(K):
        for i in range(j):
            p = compare(pool((i,)),pool((j,)))
            gap,err,count = spread(p)
            if count < cover or gap >= .118 or err >= .212:
                continue
            top = float(scan(p)[0].max())
            eq[i,j] = eq[j,i] = gap < .052 and err < .155 and top < 1.40
            if top >= 2.18 and coherent(p,top):
                continue
            # A private segment has influence even in a many-chromosome fit.
            d = gap/max(.046,min(.098,err))+.23*min(3.5,top)
            distance[i,j] = distance[j,i] = d
            compatible[i,j] = compatible[j,i] = d < 1.55 and gap < .100
            tight[i,j] = tight[j,i] = gap < .049 and err < .145 and top < 1.25 and count >= .38*active

    extra = []
    for j in range(K):
        for i in range(j):
            same = ps[i] == ps[j]
            d = distance[i,j]
            if not tight[i,j] or d >= (.72 if same else .83) or (same and (i,j) not in contact):
                continue
            a = np.flatnonzero((ps == ps[i]) & (distance[j] <= d+.15))
            b = np.flatnonzero((ps == ps[j]) & (distance[i] <= d+.15))
            if compatible[i,a].all() and compatible[j,b].all():
                extra.append((1,float(d),i,j))
    group_test = {}

    def assemble(root, normal, peak):
        is_root = np.zeros(K,dtype=bool)
        is_root[list(root)] = True
        normal = normal | is_root
        departure = (peak >= 1.84) & ~normal
        forbidden = ((normal[:,None] & departure) | (departure[:,None] & normal) |
                     (is_root[:,None] & ~normal) | (~normal[:,None] & is_root))
        ok_pair = compatible & ~forbidden
        ds = np.where(forbidden,np.inf,distance)
        links = []
        for s in np.unique(ps):
            a = np.flatnonzero(ps == s)
            for t in np.unique(ps[ps > s]):
                b = np.flatnonzero(ps == t)
                d = ds[np.ix_(a,b)]
                ok = (d < 1.24) & (d <= d.min(axis=1)[:,None]+.14) & (d <= d.min(axis=0)[None,:]+.14)
                for i,j in zip(*np.nonzero(ok)):
                    left = a[d[:,j] <= d[i,j]+.13]
                    right = b[d[i] <= d[i,j]+.13]
                    if not ok_pair[a[i],left].all() or not ok_pair[b[j],right].all():
                        ok[i,j] = False
                obj = np.c_[np.where(ok,d-1.24,1.), np.zeros((len(a),len(a)))]
                ii,jj = linear_sum_assignment(obj)
                for i,j in zip(ii,jj):
                    if j < len(b) and ok[i,j]:
                        links.append((0,float(d[i,j]),int(a[i]),int(b[j])))
        if policy != 'primary_only':
            links.extend(extra)
        owner = np.arange(K)
        groups = {k:[k] for k in range(K)}
        for tier,_,i,j in sorted(links):
            a,b = int(owner[i]),int(owner[j])
            if a == b:
                continue
            ix = np.ix_(groups[a],groups[b])
            if not ok_pair[ix].all() or (tier and not tight[ix].all()):
                continue
            if len(groups[a])+len(groups[b]) > 2:
                g = tuple(sorted(groups[a]))
                h = tuple(sorted(groups[b]))
                key = tuple(sorted((g,h)))
                if key not in group_test:
                    p = compare(pool(g),pool(h))
                    top = float(scan(p)[0].max())
                    group_test[key] = top < 2.04 or not coherent(p,top)
                if not group_test[key]:
                    continue
            owner[groups[b]] = a
            groups[a].extend(groups.pop(b))
        return tuple(sorted(tuple(sorted(g)) for g in groups.values()))

    def orient(ev):
        if not ev.size:
            return 0.
        z = np.sort(np.minimum(ev,4.5),axis=0)
        v = np.sort(z[-1]+(.32*z[-2] if len(z) > 1 else 0.))[::-1]
        return float(v[0]+.43*v[1:min(3,len(v))].sum())

    def singleton_evidence(base):
        pp = [compare(pool((k,)),base) for k in range(K)]
        sc0 = np.array([scan(p)[0] for p in pp])
        close = np.array([near(p,s.max()) for p,s in zip(pp,sc0)])
        return pp,sc0,close

    hypotheses = []
    if donor:
        rr = np.flatnonzero(fitted)
        hypotheses.append(((),stats(moments(rr)),rr))
    else:
        # The globally centered features are a distributed normalization,
        # not an inferred normal set. Fit discrete alternatives only here.
        roots = {(k,) for k in range(K)}
        for k in range(K):
            g = [k]
            for j in np.argsort(distance[k],kind='stable'):
                if j != k and eq[j,g].all():
                    g.append(int(j))
            if len(g) < K:
                roots.add(tuple(sorted(g)))
        ranked = []
        for g in sorted(roots):
            base = pool(g)
            p,s,close = singleton_evidence(base)
            close[list(g)] = True
            ev = witness(s)
            ev[close] = 0.
            # Distinct coherent departures, not the size or location
            # of the baseline territory, rank the candidate orientations.
            merit = orient(ev)+.13*np.log1p(len(set(ps[list(g)])))
            ranked.append((-merit,g,base))
        for _,g,base in sorted(ranked,key=lambda t:(t[0],t[1]))[:12]:
            hypotheses.append((g,base,np.concatenate([pieces[k] for k in g])))

    def best_window(sc, mask):
        j = int(np.argmax(np.where(mask,sc,-1.)))
        return j, float(sc[j]) if mask[j] else 0.

    def evaluate(root,base,rr):
        pp,ss,close = singleton_evidence(base)
        close[list(root)] = True
        groups = assemble(root,close,ss.max(axis=1))
        home = np.empty(K,dtype=int)
        for j,g in enumerate(groups):
            home[list(g)] = j
        adjacent = {tuple(sorted((int(home[i]),int(home[j])))) for i,j in contact if home[i] != home[j]}
        gsecs = [set(ps[list(g)]) for g in groups]
        profiles = [compare(pool(g),base) for g in groups]
        z = [scan(p) for p in profiles]
        scores = np.array([v[0] for v in z])
        effect = np.array([v[1] for v in z])
        roots = set(root)
        avail = tuple(j for j,g in enumerate(groups) if not roots.intersection(g) and not near(profiles[j],scores[j].max()))
        ev = witness(ss)
        ev[close] = 0.
        model = dict(root=root,base=base,rr=rr,groups=groups,home=home,gsecs=gsecs,profiles=profiles,
                     ev=ev,close=close,attempt=orient(ev),merit=0.,lead=-1,sign=0.,concentrated=False,
                     roles=np.zeros(len(groups)),piece_role=np.zeros(K))
        if not avail:
            return model
        av = set(avail)
        keys = {(j,) for j in avail} | {t for t in adjacent if set(t) <= av}
        keys.add(avail)
        keys.update(tuple(j for j in avail if s in gsecs[j]) for s in np.unique(ps))
        seen_w = []
        order = np.argsort(-scores[list(avail)].max(axis=0),kind='stable')
        for j in order:
            if len(seen_w) >= 9 or scores[list(avail),j].max() < 1.20:
                break
            if not regular[j] or any(cw[j] == cw[q] and min(R[j],R[q])-max(L[j],L[q]) > .55*min(span[j],span[q]) for q in seen_w):
                continue
            seen_w.append(j)
            for sign in (-1,1):
                keys.add(tuple(k for k in avail if scores[k,j] >= .78 and sign*effect[k,0,j] > 0.))
        tickets = []
        for key in sorted(keys - {()}):
            if len(key) == 1:
                k = key[0]
                p,sc,fx = profiles[k],scores[k],effect[k]
            else:
                g = tuple(sorted(i for k in key for i in groups[k]))
                p = compare(pool(g),base)
                sc,fx = scan(p)
            j,top = best_window(sc,regular)
            if top >= 2.45+.12*(not donor):
                tickets.append((top,key,p,sc,fx,j))
        for top,key,p,sc,fx,j in sorted(tickets,key=lambda x:(-x[0],len(x[1]),x[1]))[:20]:
            if not coherent(p,top):
                continue
            sign = np.sign(fx[:,j].sum())
            carriers = [k for k in avail if align(profiles[k],j,sign).min() >= (.90 if k in key else 1.08)]
            if not carriers:
                continue
            c = cw[j]
            off = regular & (cw != c)
            v,runner = best_window(sc,off)
            ctrl = controls[c]
            keep = [sc[regular & (cw != d)].max(initial=0.) for d in ctrl]
            ctrl_gain = float(np.median(gain[ctrl])) if len(ctrl) else 0.
            mol_dep = runner < .73*(float(np.median(keep)) if keep else top)
            cut_dep = gain[c] > .46*gain.sum() and gain[c] > 1.60*ctrl_gain
            concentrated = bool(mol_dep and (cut_dep or runner < .46*top))
            tested,jump = edges(p,j,sign)
            s2 = np.sign(fx[:,v].sum()) if runner else 0.
            sharp2 = edges(p,v,s2)[1] if runner else 0
            two = (top >= 2.71+.13*(not donor) and runner >= 2.15+.19*(s2 == sign)+.12*concentrated
                   and (jump or sharp2 or (s2 != sign and runner >= 2.55))
                   and coherent(restrict(p,chrom != c),runner))
            # An independent tract may be private and disappear when pooled.
            private = {}
            for k in avail:
                u,q = best_window(scores[k],off)
                s3 = np.sign(effect[k,:,u].sum()) if q else 0.
                if (top >= 2.86 and q >= 2.66+.16*(not donor)+.18*concentrated
                    and (edges(profiles[k],u,s3)[1] or (s3 != sign and q >= 3.03))
                    and coherent(restrict(profiles[k],chrom != c),q)):
                    private[k] = (u,s3,q)
            ns = len(set().union(*(gsecs[k] for k in carriers)))
            terminal = (L[j] == lo[L[j]]) or (R[j] == hi[L[j]])
            whole = (L[j] == lo[L[j]]) and (R[j] == hi[L[j]])
            sharp = tested == jump and (jump == 2 or (jump == 1 and terminal))
            single = sharp and span[j] >= 4 and top >= 4.15+.24*(not donor)+.34*concentrated+.15*(ns < 2)
            single |= donor and whole and ns >= 2 and span[j] >= 5 and top >= 5.18+.32*concentrated
            if not (two or private or single):
                continue
            shared = [(j,sign)] + ([(v,s2)] if two else [])
            roles, part = np.zeros(len(groups)), np.zeros(K)
            for k in avail:
                tests = shared + ([(private[k][0],private[k][1])] if k in private else [])
                u,sgn = max(tests,key=lambda t:align(profiles[k],*t).min())
                val = float(align(profiles[k],u,sgn).min())
                if val < (.90 if k in key else 1.04):
                    continue
                g = groups[k]
                local = np.array([align(pp[i],u,sgn) for i in g])
                veto = close[list(g)] | (local.min(axis=1) < -1.)
                if veto.any():
                    continue
                # Weak members may borrow pooled evidence. Require direct
                # support somewhere in the linked population and no precise
                # baseline member or replicated sign contradiction anywhere.
                if local.min(axis=1).max() < .76:
                    continue
                support = np.where(local.min(axis=1) >= .55,1.,.74)
                roles[k] = val
                part[list(g)] = support*min(3.,val)
            if not roles.any():
                continue
            off_power = max(runner if two else 0.,max((v[2] for v in private.values()),default=0.))
            merit = (.56*min(top,4.9)+.42*min(off_power,3.6)+.16*single
                     +.18*np.log1p(ns)+.26*np.log1p(np.count_nonzero(roles))
                     +.16*np.log1p(np.minimum(roles,2.6).sum())-.13*concentrated)
            if merit > model['merit']:
                model.update(merit=float(merit),lead=j,sign=sign,concentrated=concentrated,roles=roles,piece_role=part)
        return model

    models = [evaluate(*h) for h in hypotheses]
    viable = [m for m in models if m['merit'] > 0.]
    if viable:
        best = max(viable,key=lambda m:(m['merit'],m['attempt']))
    else:
        best = max(models,key=lambda m:m['attempt'])
    groups = best['groups']
    joined = np.full(n,-1,dtype=np.int64)
    for k,g in enumerate(groups):
        for i in g:
            joined[pieces[i]] = k
    emit('joined',joined)
    if not viable:
        # The best fitting attempted local orientation underlies this
        # abstention. It is not a returned normal annotation.
        fitted[best['rr']] = True
        return finish()
    ensemble = [m for m in viable if best['merit']-m['merit'] <= .82]
    ww = np.exp(np.array([(m['merit']-best['merit'])/.53 for m in ensemble]))
    ww /= ww.sum()
    # These roots actually contribute to assignment votes; do not report
    # every alternative root examined during model selection.
    for m in ensemble:
        fitted[m['rr']] = True
    piece_pos = np.array([m['piece_role'] > 0. for m in ensemble])
    vote = ww @ piece_pos
    vote_normal = ww @ np.array([m['close'] for m in ensemble])
    confidence = np.array([np.average(vote[list(g)],weights=np.sqrt(pn[list(g)])) for g in groups])
    allowed = (best['roles'] > 0.) & (confidence >= (.59 if not donor else .50))
    for j,g in enumerate(groups):
        if vote_normal[list(g)].max() >= .57:
            allowed[j] = False

    if not donor and policy == 'crossfit_orientation' and len(models) > 1:
        for k,g in enumerate(groups):
            if best['roles'][k] <= 0. or vote[list(g)].min() >= .90:
                continue
            gs = set(g)
            # Do not fit a test population as its own reference. A compound
            # anchor can contribute only through its other pieces.
            anchors = {}
            for m in models:
                a = tuple(i for i in m['root'] if i not in gs)
                if not a or a in anchors:
                    continue
                ab = pool(a)
                _,ss,close = singleton_evidence(ab)
                close[list(a)] = True
                we = witness(ss)
                we[close] = 0.
                we[list(g)] = 0.
                anchors[a] = (we,compare(pool(g),ab))
            pos,neg = 0,0
            for c in range(C):
                other = (np.arange(C) != c) & (length >= 3)
                if length[c] < 3 or not other.any() or len(anchors) < 2:
                    continue
                ar = sorted(((-orient(we[:,other]),a) for a,(we,p) in anchors.items()))
                if -ar[0][0] < 1.75 or ar[1][0]-ar[0][0] < .28:
                    continue
                a = ar[0][1]
                p = anchors[a][1]
                sub = restrict(p,chrom == c)
                sc,_ = scan(sub)
                gap,err,num = spread(sub)
                pos += int(sc[by_chr[c]].max(initial=0.) >= 1.67)
                neg += int(num >= min(4.,max(2.,.48*length[c])) and gap < .047 and err < .15)
                fitted[np.concatenate([pieces[i] for i in a])] = True
            allowed[k] = pos >= 2 and neg == 0
            if allowed[k]:
                confidence[k] = max(confidence[k],.62)

    if not donor and allowed.any():
        # Exclusion and baseline fitting are not public normal calls.
        # Publish only strongly agreeing, independently compared normal pieces.
        for i in np.flatnonzero((vote_normal >= .94) & (vote <= .04)):
            if allowed[best['home'][i]]:
                continue
            independent = [m for m in ensemble if i not in m['root']]
            if independent and all(m['close'][i] for m in independent):
                public[pieces[i]] = True
    admitted = np.full(n,-1,dtype=np.int64)
    assigned = joined >= 0
    accepted = assigned & allowed[np.maximum(joined,0)]
    admitted[accepted] = joined[accepted]
    emit('admitted',admitted)
    if not allowed.any():
        return finish()

    lead = best['lead']
    c = cw[lead]
    off = regular & (cw != c)
    sign0 = best['sign']

    def residual(a,b):
        # Fit a positive common-program scale on the driving tract, not
        # on the other chromosomes being asked to distinguish siblings.
        # A region without a measured driver cannot be explained away as
        # a rescaling. Allow extra noise where scaling is poorly identified.
        d,e,h = a
        f,u,z = b
        common = h & z
        l,r = L[lead],R[lead]
        ok = common[:,l:r]
        nn = ok.sum(axis=1)
        ax = div((d[:,l:r]*ok).sum(axis=1),nn)
        bx = div((f[:,l:r]*ok).sum(axis=1),nn)
        good = (nn >= max(2.,.5*span[lead])).all() and min(np.min(sign0*ax),np.min(sign0*bx)) >= .027
        if good:
            ratio = np.clip(abs(ax.mean()/bx.mean()),.18,5.6)
            mult = np.sqrt(ratio)
            aa,bb = 1./mult,mult
            tau = min(.38,.095+.12*abs(np.log(ratio))+.42*abs(np.log(np.clip(ax[0]/bx[0],.12,8.))-np.log(np.clip(ax[1]/bx[1],.12,8.))))
        else:
            aa,bb,tau = 1.,1.,.12
        return apply_residual(a,b,aa,bb,tau), (aa,bb,tau), good

    def apply_residual(a,b,aa,bb,tau):
        d,e,h = a
        f,u,z = b
        mask = h & z
        delta = aa*d-bb*f
        delta = np.where(mask,delta-.65*mid(delta,mask)[:,None],0.)
        noise = np.sqrt(.72*(aa*aa*e*e+bb*bb*u*u)+(tau*(aa*d+bb*f))**2)
        return delta,noise,mask

    section_profiles = {}

    def local_profile(k,s):
        if (k,s) not in section_profiles:
            g = tuple(i for i in groups[k] if ps[i] == s)
            section_profiles[k,s] = compare(pool(g),best['base'])
        return section_profiles[k,s]

    def distinct(i,j):
        a,b = best['profiles'][i],best['profiles'][j]
        p,scale,shared = residual(a,b)
        if p[2].sum(axis=1).min() < cover:
            return False
        scores,fx = scan(p)
        v,q = best_window(scores,off)
        both = best['gsecs'][i] & best['gsecs'][j]
        cutpoint = (2.04 if both else 2.22)+.08*(not donor)+.14*best['concentrated']
        if q >= cutpoint and coherent(restrict(p,chrom != c),q):
            return True
        if q >= 1.55 and len(both) >= 2 and coherent(restrict(p,chrom != c),q,limit=3):
            sign = np.sign(fx[:,v].sum())
            reps,contrary = 0,0
            for s in sorted(both):
                r = apply_residual(local_profile(i,s),local_profile(j,s),*scale)
                z = align(r,v,sign)
                reps += int(z.min() >= .83)
                contrary += int(z.max() <= -.83)
            if reps >= 2 and not contrary:
                return True
        # On the driver chromosome, require a new transition not explained
        # by scaling the shared interval. No split based only on amplitude.
        eligible = by_chr[c] & ((R <= L[lead]) | (L >= R[lead]) |
                               ((span <= .60*span[lead]) & (L > L[lead]) & (R < R[lead])))
        v,q = best_window(scores,eligible)
        return (q >= cutpoint+.49+.17*best['concentrated'] and
                edges(p,v,np.sign(fx[:,v].sum()))[1] > 0 and coherent(p,q))

    # Choose a compatible set of supported identities, not a fixed number.
    # A failed distinction does not make the two memberships exchangeable:
    # leave the unresolved competitor unassigned instead of merging spots.
    candidates = list(map(int,np.flatnonzero(allowed)))
    utility = (.57*np.minimum(best['roles'],3.)+.48*confidence+
               .16*np.log1p([len(s) for s in best['gsecs']]))
    candidates.sort(key=lambda k:(-utility[k],k))
    pairs = {}

    def separate(i,j):
        a,b = sorted((i,j))
        if (a,b) not in pairs:
            pairs[a,b] = distinct(a,b)
        return pairs[a,b]

    beam = [(0.,())]
    for k in candidates:
        extra_sets = [(v+utility[k],s+(k,)) for v,s in beam if all(separate(k,j) for j in s)]
        beam = sorted(beam+extra_sets,key=lambda t:(-t[0],t[1]))[:24]
    for j,k in enumerate(beam[0][1]):
        labels[joined == k] = j
    return finish()

MEMBERSHIP_POLICY = 'crossfit_orientation'
