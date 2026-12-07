import numpy as np
from scipy import sparse
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import connected_components
from sklearn.cluster import ward_tree

MEMBERSHIP_POLICY = 'guarded_extra'


def report_membership(name, labels):
    pass


def report_fitted_reference(mask):
    pass


def partition(obs):
    policy = MEMBERSHIP_POLICY
    x = np.asarray(obs['counts'])
    observed = np.asarray(obs['count_mask'], dtype=bool)
    n, ng = x.shape
    supplied = np.asarray(obs['reference_mask'], dtype=bool).copy()
    donor = bool(supplied.any())
    public = supplied.copy()
    fitted = np.zeros(n, dtype=bool)
    labels = np.full(n, -1, dtype=np.int64)
    emitted = set()

    def emit(stage, a):
        report_membership(stage, a.copy())
        emitted.add(stage)

    def finish():
        for stage in ('proposed', 'joined', 'admitted'):
            if stage not in emitted:
                emit(stage, np.full(n, -1, dtype=np.int64))
        labels[public] = -1
        report_fitted_reference(fitted.copy())
        emit('confirmed', labels)
        # No spot reassignment follows molecular confirmation.
        return labels, public

    def div(a, b):
        a, b = np.broadcast_arrays(a, b)
        return np.divide(a, b, out=np.zeros(a.shape, dtype=float), where=b > 0)

    def read(c):
        y = x[:, c].astype(float, copy=False)
        h = observed[:, c] & np.isfinite(y) & (y >= 0)
        return np.where(h, y, 0.), h

    chrom0 = np.asarray(obs['bin_chromosomes'])
    B = len(chrom0)
    if not n or not ng or B < 3:
        return finish()
    _, chrom0 = np.unique(chrom0, return_inverse=True)
    order = np.argsort(chrom0, kind='stable')
    inv = np.empty(B, dtype=int)
    inv[order] = np.arange(B)
    chrom = chrom0[order]
    cuts = np.r_[0, np.flatnonzero(chrom[1:] != chrom[:-1]) + 1, B]
    lengths = np.diff(cuts)
    C = len(lengths)
    lo = np.repeat(cuts[:-1], lengths)
    hi = np.repeat(cuts[1:], lengths)
    gb = np.asarray(obs['gene_to_bin'], dtype=int)
    genes = np.flatnonzero((gb >= 0) & (gb < B))
    bins = inv[gb[genes]]
    order = np.argsort(bins, kind='stable')
    genes, bins = genes[order], bins[order]
    ptr = np.searchsorted(bins, np.arange(B + 1))
    if np.count_nonzero(np.diff(ptr)) < 3:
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
    for b in np.flatnonzero(np.diff(ptr)):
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
    active = H.any(axis=(0, 1))
    usable = positive & (H.any(axis=1).sum(axis=1) >= max(3, int(np.ceil(.15*active.sum()))))
    if active.sum() < 3 or (usable & ~supplied).sum() < 3:
        return finish()

    def pref(a):
        return np.concatenate((np.zeros(a.shape[:-1]+(1,)), np.cumsum(a, axis=-1)), axis=-1)

    def smooth(a, h, rad):
        l = np.maximum(lo, np.arange(B)-rad)
        r = np.minimum(hi, np.arange(B)+rad+1)
        s, t = pref(a*h), pref(h)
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
            # No local donor: do not center away a private broad segment.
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
    G = sparse.csr_matrix((n, n), dtype=float)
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
    genomic_gain = np.zeros(C)

    def cut(ids, geo):
        m = len(ids)
        if m < 2:
            return
        zs = [(block(short[ids], sh[ids], .045), .48),
              (block(broad[ids], bh[ids], .040), .29)]
        molecular = [np.sqrt(w)*z for z,w in zs if z is not None]
        blocks = list(molecular)
        if geo:
            z = xy[ids]-xy[ids[0]]
            z = block(z, np.ones(z.shape, dtype=bool), 1.e-10)
            if z is not None:
                blocks.append(np.sqrt(.23)*z)
        # Before weighting, each nonconstant block has mean squared row
        # norm one. Squared spot distances add the three weighted costs.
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
        # Same units: one-group total SSE and total SSE price per split.
        # No alternative can reduce SSE by more than one, even at zero error.
        if m < 2*minimum or one <= price+1.e-10:
            pieces.append(ids)
            return
        children, _, _, _, dist = ward_tree(E, connectivity=graph, return_distance=True)
        mass = np.ones(2*m-1, dtype=int)
        mse = np.zeros(2*m-1)
        opt = mse.copy()
        split = np.zeros(len(mse), dtype=bool)
        for u, ((a,b), d) in enumerate(zip(children, dist), m):
            mass[u] = mass[a]+mass[b]
            mse[u] = mse[a]+mse[b]+.5*d*d
            alt = opt[a]+opt[b]+price
            split[u] = min(mass[a],mass[b]) >= minimum and alt < mse[u]-1.e-10
            opt[u] = alt if split[u] else mse[u]
        todo = [2*m-2]
        cells = []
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
        if len(cells) > 1 and molecular:
            # Descriptive deletion leverage at the *fixed* cut: holding
            # coordinates fixed, what genomic SSE saving is lost? Subtract
            # the chance gain expected from spending these degrees of freedom.
            z = E[:, :len(molecular)*B]
            total0 = (z*z).sum(axis=0)
            between = np.zeros(z.shape[1])
            for q in cells:
                between += len(q)*z[q].mean(axis=0)**2
            gain = between - (len(cells)-1)/max(1,m-len(cells))*np.maximum(0.,total0-between)
            g = gain.reshape(-1,B).sum(axis=0)
            genomic_gain[:] += np.maximum(0., np.bincount(chrom, weights=g, minlength=C))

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
        js = np.flatnonzero((np.arange(C) != c) & (lengths >= 3))
        order = np.argsort(np.abs(np.log(lengths[js]/lengths[c])), kind='stable')
        controls.append(js[order[:min(3,len(js))]])
    hh = H[usable].sum(axis=0)
    mm = div(F[usable].sum(axis=0), hh)
    prior = np.clip(div((F[usable]**2).sum(axis=0), hh)-mm*mm, .008, .50)

    def moments(ids):
        y = F[ids]
        return np.stack((y.sum(axis=0), (y*y).sum(axis=0), H[ids].sum(axis=0)))

    def stats(m):
        s,t,h = m
        mu = div(s,h)
        return mu, div(np.maximum(t-s*mu,0.)+5*prior,np.maximum(h-1.,0.)+5.), h

    pm = np.array([moments(p) for p in pieces])
    cache = {}

    def pool(ids):
        key = tuple(sorted(ids))
        if key not in cache:
            cache[key] = stats(pm[list(key)].sum(axis=0))
        return cache[key]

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
            t = pref(z)
            return t[...,R]-t[...,L]

        nn = roll(h)
        fx = div(roll(d*h),nn)
        se = np.sqrt(div(roll(e*e*h),nn)*(.40+div(.60,nn)))
        sign = np.where(fx[:,:1] >= 0, 1., -1.)
        agree = np.where(sign > 0, roll((d > .018)&h), roll((d < -.018)&h))
        good = (nn >= np.maximum(2.,.53*span)) & (agree >= np.maximum(2.,.55*nn))
        sc = np.minimum(div(fx*sign,se), fx*sign/.028).min(axis=1)
        sc = np.where(good.all(axis=1), np.maximum(sc,0.), 0.)
        return sc*(1.+.07*np.minimum(1.,(span-2)/4.)), fx

    # Shuffle short blocks, not individual genes. Both panels and their
    # missingness move together. This is a coherence challenge, not a p-value.
    permutations = []
    for draw in range(17):
        runs = []
        w = 2 + draw % 2
        for j,(a,b) in enumerate(zip(cuts[:-1],cuts[1:])):
            starts = np.r_[a,np.arange(a+1+(draw+j)%w,b,w),b]
            runs.extend(np.arange(l,r) for l,r in zip(starts[:-1],starts[1:]))
        t = 1.+np.arange(len(runs), dtype=float)
        key = np.mod(t*np.sqrt(2.+draw)+np.sin(t*(1.37+draw)),1.)
        permutations.append(np.concatenate([runs[j] for j in np.argsort(key,kind='stable')]))
    permutations = np.asarray(permutations)

    def coherent(p, top, limit=2):
        hits = 0
        for j in range(0,len(permutations),6):
            score = scan(p,permutations[j:j+6])[0]
            hits += np.count_nonzero(score.max(axis=1) >= top-1.e-10)
            if hits > limit:
                return False
        return True

    def restrict(p, keep):
        return p[0],p[1],p[2] & keep

    def rms(v, h):
        return float(np.sqrt(div((v*v*h).sum(),h.sum())))

    def spread(p):
        d,e,h = p
        sm, hm = smooth(d,h,1)
        return rms(sm,hm&h), rms(e,h), h.sum(axis=1).min()

    coverage = max(3.,.27*active.sum())

    def near(p,top):
        gap,noise,count = spread(p)
        return count >= coverage and gap < .054 and noise < .157 and top < 1.43

    def template(p,j,fx):
        d,e,h = (z[:,L[j]:R[j]] for z in p)
        nn = h.sum(axis=1)
        if np.any(nn < max(2.,.50*span[j])):
            return 0.
        val = np.sign(fx[:,j].sum())*div((d*h).sum(axis=1),nn)
        se = np.sqrt(div((e*e*h).sum(axis=1),nn)*(.44+div(.56,nn)))
        return float(max(0.,min(div(val,se).min(),div(val,np.maximum(.026,.24*np.abs(fx[:,j]))).min())))

    def edges(p,j,fx):
        l,r = L[j],R[j]
        w = min(6,r-l)
        sgn = np.sign(fx[:,j].sum())
        d,e,h = p
        tested,passed = 0,0
        for a,b in ((max(lo[l],l-w),l),(r,min(hi[l],r+w))):
            nn = h[:,a:b].sum(axis=1)
            if nn.min() < 2:
                continue
            tested += 1
            flank = div((d[:,a:b]*h[:,a:b]).sum(axis=1),nn)
            jump = sgn*(fx[:,j]-flank)
            uncertainty = np.sqrt(div((e[:,a:b]**2*h[:,a:b]).sum(axis=1),nn))
            passed += int(np.all(jump >= np.maximum(.044,.82*uncertainty)))
        return tested,passed

    ga,gb0 = sparse.triu(G,k=1).nonzero()
    aa,bb = proposed[ga],proposed[gb0]
    contact = {tuple(sorted((int(k),int(j)))) for k,j in zip(aa,bb) if k >= 0 and j >= 0 and k != j}
    singleton = [pool((k,)) for k in range(K)]
    distance = np.full((K,K),np.inf)
    compatible = np.eye(K,dtype=bool)
    tight = np.eye(K,dtype=bool)
    for k in range(K):
        for j in range(k):
            p = compare(singleton[k],singleton[j])
            gap,noise,count = spread(p)
            if count < coverage or gap >= .118 or noise >= .212:
                continue
            score = scan(p)[0][0]
            top = float(score.max())
            if top >= 2.27 and coherent(p,top):
                continue
            # The peak term prevents diffuse agreement across the rest of
            # the genome from making a segment-specific discrepancy cheap.
            dij = gap/max(.046,min(.098,noise))+.22*min(3.5,top)
            distance[k,j] = distance[j,k] = dij
            compatible[k,j] = compatible[j,k] = dij < 1.56 and gap < .100
            tight[k,j] = tight[j,k] = gap < .049 and noise < .145 and top < 1.25 and count >= .38*active.sum()

    links = []
    for s in np.unique(ps):
        a = np.flatnonzero(ps == s)
        for t in np.unique(ps[ps > s]):
            b = np.flatnonzero(ps == t)
            d = distance[np.ix_(a,b)]
            ok = (d < 1.24) & (d <= d.min(axis=1)[:,None]+.14) & (d <= d.min(axis=0)[None,:]+.14)
            for i,j in zip(*np.nonzero(ok)):
                left = a[d[:,j] <= d[i,j]+.13]
                right = b[d[i] <= d[i,j]+.13]
                if not compatible[a[i],left].all() or not compatible[b[j],right].all():
                    ok[i,j] = False
            # A region can remain private: all dummy columns cost zero.
            obj = np.c_[np.where(ok,d-1.24,1.), np.zeros((len(a),len(a)))]
            ii,jj = linear_sum_assignment(obj)
            for i,j in zip(ii,jj):
                if j < len(b) and ok[i,j]:
                    links.append((0,float(d[i,j]),int(a[i]),int(b[j])))

    if policy != 'primary_only':
        for k in range(K):
            for j in range(k):
                same = ps[k] == ps[j]
                # Extra links are equivalence claims, not a fallback when
                # power is low. Same-section extras additionally need contact.
                if same and (j,k) not in contact:
                    continue
                d = distance[k,j]
                if not tight[k,j] or d >= (.72 if same else .83):
                    continue
                altk = np.flatnonzero((ps == ps[j]) & (distance[k] <= d+.15))
                altj = np.flatnonzero((ps == ps[k]) & (distance[j] <= d+.15))
                if compatible[j,altk].all() and compatible[k,altj].all():
                    links.append((1,float(d),k,j))

    owner = np.arange(K)
    clans = {k:[k] for k in range(K)}
    for tier,_,i,j in sorted(links):
        a,b = int(owner[i]),int(owner[j])
        if a == b or not compatible[np.ix_(clans[a],clans[b])].all():
            continue
        if tier and not tight[np.ix_(clans[a],clans[b])].all():
            continue
        if len(clans[a])+len(clans[b]) > 2:
            p = compare(pool(clans[a]),pool(clans[b]))
            top = float(scan(p)[0].max())
            if top >= 2.06 and coherent(p,top):
                continue
        owner[clans[b]] = a
        clans[a].extend(clans.pop(b))
    pops = [tuple(sorted(g)) for g in clans.values()]
    M = len(pops)
    home = np.empty(K,dtype=int)
    joined = np.full(n,-1,dtype=np.int64)
    pop_sections = []
    for j,g in enumerate(pops):
        home[list(g)] = j
        pop_sections.append(set(ps[list(g)]))
        for p in g:
            joined[pieces[p]] = j
    emit('joined',joined)
    if not donor and M < 2:
        return finish()
    touching = {tuple(sorted((int(home[i]),int(home[j])))) for i,j in contact if home[i] != home[j]}
    summaries = [pool(g) for g in pops]

    def together(groups):
        return tuple(sorted(p for j in groups for p in pops[j]))

    raw_cache = {}

    def raw(i,j):
        a,b = sorted((i,j))
        if (a,b) not in raw_cache:
            raw_cache[a,b] = compare(summaries[a],summaries[b])
        d,e,h = raw_cache[a,b]
        return (d,e,h) if i == a else (-d,e,h)

    def residual(a,b,p):
        d,e,h = p
        h = h & a[2] & b[2]
        u = .5*(a[0]+b[0])
        w = div(h,e*e)
        ud,uu = u*d*w,u*u*w
        xy0,xx0 = ud.sum(axis=1),uu.sum(axis=1)
        udc,uuc = np.diff(pref(ud)[:,cuts],axis=1),np.diff(pref(uu)[:,cuts],axis=1)
        # Give preference to amplitude estimated off the tested chromosome.
        # Borrow from the full fit when the remaining chromosomes carry
        # little amplitude information; then count that uncertainty below.
        xy1 = 1.20*xy0[:,None]-udc
        xx1 = 1.20*xx0[:,None]-uuc
        xy1 += .45*xy1.sum(axis=0)
        xx1 += .45*xx1.sum(axis=0)
        slope = np.clip(div(xy1,xx1+.24),-1.94,1.94)
        global_slope = np.clip(div(xy0+.45*xy0.sum(),xx0+.45*xx0.sum()+.24),-1.94,1.94)
        rho = slope[:,chrom]
        er = np.sqrt(e*e+div(u*u,xx1[:,chrom]+6.)+.32*(u*(rho-global_slope[:,None]))**2)
        return np.where(h,d-rho*u,0.),er,h

    def chromosome_scores(sc):
        return np.array([np.max(sc[...,w],axis=-1) if w.any() else np.zeros(sc.shape[:-1]) for w in by_chr]).T

    hypotheses = []
    if donor:
        rr = np.flatnonzero(fitted)
        hypotheses.append(((),stats(moments(rr)),rr))
    else:
        eq = np.eye(M,dtype=bool)
        prox = np.zeros((M,M))
        for j in range(M):
            for i in range(j):
                p = raw(i,j)
                top = float(scan(p)[0].max())
                eq[i,j] = eq[j,i] = near(p,top)
                prox[i,j] = prox[j,i] = top+5.*spread(p)[0]
        roots = {(j,) for j in range(M)}
        for i in range(M):
            group = [i]
            for j in np.argsort(prox[i],kind='stable'):
                if j != i and eq[j,group].all():
                    group.append(int(j))
            if len(group) < M:
                roots.add(tuple(sorted(group)))
        ranked = []
        for root in sorted(roots):
            g = together(root)
            base = pool(g)
            s = np.array([scan(compare(a,base))[0][0] if j not in root else np.zeros(len(L)) for j,a in enumerate(summaries)])
            witness = chromosome_scores(s)
            z = np.sort(np.minimum(witness,4.6),axis=0)
            q = np.sort(z[-1]+.40*z[-2])[::-1]
            merit = q[0]+(.43*q[1] if C > 1 else 0.)
            ranked.append((float(merit),root,base,g))
        # The cap bounds alternative fits, not the population count.
        ranked.sort(key=lambda v:(-v[0],-len(v[1]),v[1]))
        hypotheses.extend((root,base,np.concatenate([pieces[p] for p in g])) for _,root,base,g in ranked[:12])

    def evaluate(root,base,rr):
        profiles = [compare(a,base) for a in summaries]
        scanned = [scan(p) for p in profiles]
        scores = np.array([v[0][0] for v in scanned])
        effects = np.array([v[1][0] for v in scanned])
        normal = np.array([near(p,s.max()) for p,s in zip(profiles,scores)])
        normal[list(root)] = True
        available = tuple(int(j) for j in np.flatnonzero(~normal))
        avail_set = set(available)
        witness = chromosome_scores(scores)
        witness[normal] = 0.
        z = np.sort(np.minimum(witness,4.),axis=0)
        orient = z[-1]+(.42*z[-2] if M > 1 else 0.)
        attempt = float(orient.max()+.36*(np.sort(orient)[-2] if C > 1 else 0.))
        model = dict(rr=rr, normal=normal, role=np.zeros(M), merit=0., attempt=attempt,
                     evidence=witness, lead=-1, profiles=profiles, residuals={}, concentrated=False)
        if not available:
            return model

        keys = {(j,) for j in available} | {g for g in touching if set(g) <= avail_set}
        keys.add(available)
        for s in np.unique(ps):
            g = tuple(j for j in available if s in pop_sections[j])
            if g:
                keys.add(g)
        # Find possible pools of weak carriers by signed tract concordance;
        # a pool proposes evidence, it does not create a clone identity.
        seen_windows = []
        for j in np.argsort(-scores[list(available)].max(axis=0),kind='stable'):
            if len(seen_windows) >= 8 or scores[list(available),j].max() < 1.22:
                break
            if not regular[j] or any(cw[j] == cw[q] and min(R[j],R[q])-max(L[j],L[q]) > .55*min(span[j],span[q]) for q in seen_windows):
                continue
            seen_windows.append(int(j))
            for sign in (-1,1):
                g = tuple(k for k in available if scores[k,j] >= .78 and sign*effects[k,0,j] > 0.)
                if g:
                    keys.add(g)
        tickets = []
        for key in sorted(keys):
            if len(key) == 1:
                p,sc,fx = profiles[key[0]],scores[key[0]],effects[key[0]]
            else:
                p = compare(pool(together(key)),base)
                s,f = scan(p)
                sc,fx = s[0],f[0]
            j = int(np.argmax(np.where(regular,sc,0.)))
            top = float(sc[j]) if regular[j] else 0.
            if top >= 2.41+.13*(not donor):
                tickets.append((top,key,p,sc,fx,j))
        tickets.sort(key=lambda t:(-t[0],len(t[1]),t[1]))
        best = 0.
        best_role = np.zeros(M)
        best_lead = -1
        best_concentrated = False
        for top,key,p,sc,fx,j in tickets[:16]:
            if not coherent(p,top):
                continue
            carriers = [k for k in available if template(profiles[k],j,fx) >= (1.00 if k in key else 1.15)]
            if not carriers:
                continue
            c = cw[j]
            not_lead = regular & (cw != c)
            runner = int(np.argmax(np.where(not_lead,sc,0.)))
            other = float(sc[runner]) if not_lead[runner] else 0.
            off = sc[not_lead].max(initial=0.)
            retain_controls = [sc[regular & (cw != d)].max(initial=0.) for d in controls[c]]
            spec_conc = off < .71*(float(np.median(retain_controls)) if retain_controls else top)
            loss = genomic_gain[c]
            comp_loss = float(np.median(genomic_gain[controls[c]])) if len(controls[c]) else 0.
            group_conc = loss > .48*genomic_gain.sum() and loss > 1.65*comp_loss
            concentrated = bool(spec_conc and (group_conc or off < .48*top))
            tested,jump = edges(p,j,fx)
            s2 = 0.
            same = bool(other and fx[0,runner]*fx[0,j] > 0.)
            opposite = bool(other and not same)
            edge2 = edges(p,runner,fx)[1] if other else 0
            two = (top >= 2.75+.12*(not donor) and other >= 2.15+.16*same+.08*(not donor)
                   and ((jump or edge2) or (opposite and other >= 2.55))
                   and coherent(restrict(p,chrom != c),other))
            if two:
                s2 = other
            branch = False
            for ik,k in enumerate(carriers):
                for i in carriers[:ik]:
                    pair = (i,k)
                    if pair not in model['residuals']:
                        rp = residual(profiles[i],profiles[k],raw(i,k))
                        rs,rf = scan(rp)
                        model['residuals'][pair] = rp,rs[0],rf[0]
                    rp,rs,rf = model['residuals'][pair]
                    q = float(rs[not_lead].max(initial=0.))
                    if q >= 2.12+.15*(not donor) and coherent(restrict(rp,chrom != c),q):
                        branch = True
                        break
                    # Two resolved tracts on one chromosome are possible.
                    # Require a residual transition outside the shared tract.
                    disjoint = by_chr[c] & ((R <= L[j]) | (L >= R[j]))
                    v = int(np.argmax(np.where(disjoint,rs,0.)))
                    q = float(rs[v]) if disjoint[v] else 0.
                    if q >= 2.52+.14*(not donor)+.12*concentrated and edges(rp,v,rf)[1] and coherent(rp,q):
                        branch = True
                        break
                if branch:
                    break
            ns = len(set().union(*(pop_sections[k] for k in carriers)))
            terminal = (L[j] == lo[L[j]]) or (R[j] == hi[L[j]])
            whole = (L[j] == lo[L[j]]) and (R[j] == hi[L[j]])
            sharp = tested == jump and (jump == 2 or (jump == 1 and terminal))
            # Single-event exception: an internal/terminal breakpoint needs
            # replicated flank transitions. An entire chromosome has no flank
            # and needs a stronger externally oriented, multi-section signal.
            single = (sharp and top >= 4.17+.23*(not donor)+.26*concentrated and span[j] >= 4)
            single |= (donor and whole and ns >= 2 and span[j] >= 5 and top >= 5.0+.28*concentrated)
            if not (two or branch or single):
                continue
            picks = [(j,fx)]
            if two:
                picks.append((runner,fx))
            role = np.zeros(M)
            for k in available:
                val = max(template(profiles[k],v,f) for v,f in picks)
                if val >= (.97 if k in key else 1.12):
                    role[k] = val
            if two or branch:
                # A supported specimen may have a private region that does
                # not carry the lead. Demand a strong off-lead tract for it.
                for k in available:
                    q = float(scores[k,not_lead].max(initial=0.))
                    if role[k] == 0. and q >= 2.60+.14*(not donor) and coherent(restrict(profiles[k],chrom != c),q):
                        role[k] = q
            value = (.56*min(top,4.8)+.36*min(s2,3.5)+.79*branch+.17*single
                     +.42*np.log1p(len(carriers))+.16*np.log1p(ns)
                     +.19*np.log1p(np.minimum(role,2.5).sum()))
            if value > best:
                best,best_role,best_lead,best_concentrated = value,role,j,concentrated
        model.update(merit=best,role=best_role,lead=best_lead,concentrated=best_concentrated)
        return model

    models = [evaluate(*h) for h in hypotheses]
    viable = [m for m in models if m['merit'] > 0. and np.any(m['role'] > 0.)]
    if not viable:
        # Keep track of the fitted backgrounds underlying the abstention;
        # neither a tested root nor the distributed centering is a public normal.
        if not donor and models:
            best = max(m['attempt'] for m in models)
            for m in models:
                if best-m['attempt'] <= .35:
                    fitted[m['rr']] = True
        return finish()
    peak = max(m['merit'] for m in viable)
    viable = [m for m in viable if peak-m['merit'] <= .84]
    w = np.exp(np.array([(m['merit']-peak)/.59 for m in viable]))
    w /= w.sum()
    for m in viable:
        fitted[m['rr']] = True
    roles = np.array([m['role'] for m in viable])
    vote = w @ (roles > 0.)
    strength = w @ np.minimum(roles,3.2)
    allowed = vote >= (.57 if not donor else .50)
    consensus_normal = np.logical_and.reduce([m['normal'] for m in viable]) & (vote == 0.)
    if policy == 'heldout_reference' and not donor and len(viable) > 1:
        for k in np.flatnonzero((vote > .07) & (vote < .91)):
            pos,neg = 0,0
            for c in range(C):
                other = (np.arange(C) != c) & (lengths >= 3)
                if not other.any() or lengths[c] < 3:
                    continue
                merit = []
                for m in viable:
                    # The switcher cannot vote for its own reference. Train
                    # orientation off chromosome c with other populations.
                    ev = m['evidence'].copy()
                    ev[k] = 0.
                    z = np.sort(np.minimum(ev[:,other],4.),axis=0)
                    q = np.sort(z[-1]+.43*z[-2])[::-1]
                    merit.append(float(q[0]+.46*q[1:min(3,len(q))].sum()))
                order = np.argsort(-np.asarray(merit),kind='stable')
                if merit[order[0]] < 1.77 or merit[order[0]]-merit[order[1]] < .24:
                    continue
                m = viable[order[0]]
                pos += int(m['role'][k] > 0. and m['evidence'][k,c] >= 1.61)
                p = restrict(m['profiles'][k],chrom == c)
                gap,noise,count = spread(p)
                neg += int(m['normal'][k] and count >= min(4.,max(2.,.44*lengths[c])) and gap < .049 and noise < .15)
            allowed[k] = pos >= 2 and neg == 0
            if not allowed[k] and neg >= 2 and pos == 0:
                consensus_normal[k] = True
    if not donor:
        for j in np.flatnonzero(consensus_normal & ~allowed):
            public[joined == j] = True
    admitted = np.where((joined >= 0) & allowed[np.maximum(joined,0)],joined,-1)
    emit('admitted',admitted)
    if not allowed.any():
        return finish()

    def distinct(i,j):
        a,b = sorted((i,j))
        mass, yes = 0.,0.
        threshold = (1.99 if pop_sections[a] & pop_sections[b] else 2.14)+.09*(not donor)
        for weight,m in zip(w,viable):
            if not (m['role'][a] > 0. and m['role'][b] > 0.):
                continue
            rc = m['residuals']
            if (a,b) not in rc:
                rp = residual(m['profiles'][a],m['profiles'][b],raw(a,b))
                rs,rf = scan(rp)
                rc[a,b] = rp,rs[0],rf[0]
            rp,sc,fx = rc[a,b]
            if rp[2].sum(axis=1).min() < coverage:
                continue
            mass += weight
            lead = m['lead']
            c = cw[lead]
            off = regular & (cw != c)
            q = float(sc[off].max(initial=0.))
            if q >= threshold and coherent(restrict(rp,chrom != c),q):
                yes += weight
                continue
            # A residual on the lead chromosome needs a new transition,
            # not another window whose mean is the same shared effect.
            inside = by_chr[c] & ((R <= L[lead]) | (L >= R[lead]) |
                                ((span <= .60*span[lead]) & (L > L[lead]) & (R < R[lead])))
            v = int(np.argmax(np.where(inside,sc,0.)))
            q = float(sc[v]) if inside[v] else 0.
            if q >= threshold+.38+.12*m['concentrated'] and edges(rp,v,fx)[1] and coherent(rp,q):
                yes += weight
        return mass >= .29 and yes >= .57*mass and yes >= .25

    # Select supported identities jointly. An unresolved conflict does not
    # merge members into their neighbour, or manufacture a second identity.
    rank = list(map(int,np.flatnonzero(allowed)))
    utility = .60*strength + .37*vote + .11*np.log1p([len(s) for s in pop_sections])
    rank.sort(key=lambda j:(-utility[j],j))
    pair_ok = {}

    def separate(i,j):
        key = tuple(sorted((i,j)))
        if key not in pair_ok:
            pair_ok[key] = distinct(*key)
        return pair_ok[key]

    beam = [(0.,())]
    for j in rank:
        more = [(v+utility[j],g+(j,)) for v,g in beam if all(separate(j,k) for k in g)]
        beam = sorted(beam+more,key=lambda q:(-q[0],q[1]))[:24]
    for k,j in enumerate(beam[0][1]):
        labels[joined == j] = k
    return finish()

MEMBERSHIP_POLICY = 'heldout_reference'
