import numpy as np
from scipy import sparse
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from sklearn.cluster import ward_tree

MEMBERSHIP_POLICY = 'assembly'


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
    public = supplied.copy()
    donor = bool(supplied.any())
    fitted = np.zeros(n, dtype=bool)
    labels = np.full(n, -1, dtype=np.int64)
    proposed = labels.copy()
    sent = False

    def finish():
        if not sent:
            report_membership('proposed', proposed.copy())
        labels[public] = -1
        report_fitted_reference(fitted.copy())
        report_membership('confirmed', labels.copy())
        return labels, public

    def div(a, b):
        a, b = np.broadcast_arrays(a, b)
        return np.divide(a, b, out=np.zeros(a.shape, dtype=float), where=b > 0)

    def read(c):
        y = x[:, c].astype(float, copy=False)
        h = observed[:, c] & np.isfinite(y) & (y >= 0)
        return np.where(h, y, 0.), h

    chrom = np.asarray(obs['bin_chromosomes'])
    B = len(chrom)
    if not n or not ng or B < 3:
        return finish()
    _, chrom = np.unique(chrom, return_inverse=True)
    order = np.argsort(chrom, kind='stable')
    inv = np.empty(B, dtype=int)
    inv[order] = np.arange(B)
    chrom = chrom[order]
    cuts = np.r_[0, np.flatnonzero(chrom[1:] != chrom[:-1]) + 1, B]
    lo = np.repeat(cuts[:-1], np.diff(cuts))
    hi = np.repeat(cuts[1:], np.diff(cuts))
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
                c0 = panel[a:a + 256]
                y, h = read(c0)
                y = np.log1p(1.5 * y / size[:, None])
                k = h.sum(axis=0)
                mu = div(y.sum(axis=0), k)
                v = div((y*y).sum(axis=0), k) - mu*mu
                if donor:
                    mu = div(y[rn].sum(axis=0) + 5*mu, h[rn].sum(axis=0) + 5)
                w = np.sqrt(div(abundance[c0], abundance[c0] + .55)) * ((v > 1.e-8) & (k >= 3))
                num += (np.clip(y-mu, -3., 3.) * h) @ w
                den += h @ w
            F[:, p, b] = div(num, den)
            H[:, p, b] = den > 1.e-9
    H &= positive[:, None, None]
    fitted[:] = rn & H.any(axis=(1, 2))
    F = np.where(H, F, 0.)
    active = H.any(axis=(0, 1))
    usable = positive & (H.any(axis=1).sum(axis=1) >= max(3, int(np.ceil(.14*active.sum()))))
    if active.sum() < 3 or (usable & ~supplied).sum() < 4 or (donor and not fitted.any()):
        return finish()

    def pref(a):
        return np.concatenate((np.zeros(a.shape[:-1] + (1,)), np.cumsum(a, axis=-1)), axis=-1)

    def smooth(a, h, rad):
        l = np.maximum(lo, np.arange(B)-rad)
        r = np.minimum(hi, np.arange(B)+rad+1)
        s, t = pref(a*h), pref(h)
        d = t[..., r] - t[..., l]
        return div(s[..., r]-s[..., l], d), d > 0

    def mid(a, h):
        return np.ma.median(np.ma.array(a, mask=~h), axis=-1).filled(0.)

    _, sec = np.unique(np.asarray(obs['section_ids']), return_inverse=True)
    sections = [np.flatnonzero(sec == s) for s in np.unique(sec)]
    center = div(F[usable].sum(axis=0), H[usable].sum(axis=0))
    donor_center = div(F[rn].sum(axis=0), H[rn].sum(axis=0))
    for ids in sections:
        rr = ids[rn[ids]]
        uu = ids[usable[ids]]
        if rr.size:
            h = H[rr].sum(axis=0)
            offset = div(F[rr].sum(axis=0)-h*donor_center, h+7.)
        elif uu.size and len(sections) > 1:
            h = H[uu].sum(axis=0)
            d = div(F[uu].sum(axis=0)-h*center, h+20.)
            broad, _ = smooth(d, h > 0, 2)
            # An unmatched section may contain private clones. Do not
            # subtract its broad genomic profile as a batch effect.
            offset = .60*(d-broad)
        else:
            continue
        F[ids] = np.where(H[ids], F[ids]-offset, 0.)
    F = np.where(H, F-.65*mid(F, H)[..., None], 0.)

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
    pv, ph = P@v, P@h
    den = .47*h + .40*ph + .13*(P@ph)
    D = div(.47*v + .40*pv + .13*(P@pv), den)
    short, sh = smooth(D, den > 0, 1)
    broad, bh = smooth(D, den > 0, 3)

    def block(y, h, noise):
        z = np.where(h, y-div((y*h).sum(axis=0), h.sum(axis=0)), 0.)
        z /= np.maximum(noise, np.sqrt(np.mean(z*z, axis=0)))
        norm = np.sqrt(np.mean(np.sum(z*z, axis=1)))
        return z/norm if norm > 1.e-9 else None

    pieces = []

    def cut(ids, geo):
        m = len(ids)
        if m < 4:
            return
        blocks = [(block(short[ids], sh[ids], .045), .49), (block(broad[ids], bh[ids], .041), .30)]
        if geo:
            z = xy[ids]-xy[ids[0]]
            blocks.append((block(z, np.ones(z.shape, dtype=bool), 1.e-10), .21))
        # Each nonconstant block has mean squared row norm one before
        # weighting. Squared distance sums the weighted block distances.
        blocks = [np.sqrt(w)*z for z, w in blocks if z is not None]
        if not blocks:
            pieces.append(ids)
            return
        E = np.ascontiguousarray(np.concatenate(blocks, axis=1))
        E -= E.mean(axis=0)
        one = float(np.sum(E*E))
        graph = G[ids][:, ids] if geo else None
        local_loss = .32*one/m
        if graph is not None and graph.nnz:
            i, j = sparse.triu(graph, k=1).nonzero()
            if len(i):
                local_loss = float(np.median(np.sum((E[i]-E[j])**2, axis=1)))
        price = max(.025*one, (1.35+.55*np.log1p(m))*local_loss)
        minimum = max(4, int(np.ceil(.012*m)))
        # Nonnegative within-group SSE implies an improvement <= one.
        # If one additional boundary costs this much, no cut can win.
        if m < 2*minimum or one <= price+1.e-10:
            pieces.append(ids)
            return
        children, _, _, _, dist = ward_tree(E, connectivity=graph, return_distance=True)
        size = np.ones(2*m-1, dtype=int)
        loss = np.zeros(2*m-1)
        fit = loss.copy()
        split = np.zeros(len(loss), dtype=bool)
        for u, ((a,b), d) in enumerate(zip(children, dist), m):
            size[u] = size[a]+size[b]
            loss[u] = loss[a]+loss[b]+.5*d*d
            alt = fit[a]+fit[b]+price
            split[u] = min(size[a],size[b]) >= minimum and alt < loss[u]-1.e-10
            fit[u] = alt if split[u] else loss[u]
        todo = [2*m-2]
        while todo:
            u = todo.pop()
            if split[u]:
                todo.extend(children[u-m])
            else:
                stack, leaves = [u], []
                while stack:
                    j = stack.pop()
                    if j < m:
                        leaves.append(j)
                    else:
                        stack.extend(children[j-m])
                pieces.append(ids[np.asarray(leaves, dtype=int)])

    for ids in sections:
        u = ids[usable[ids] & ~supplied[ids]]
        q = u[spatial[u]]
        if len(q):
            nc, comp = connected_components(G[q][:,q], directed=False)
            order = np.argsort(comp, kind='stable')
            for c in np.split(q[order], np.searchsorted(comp[order], np.arange(1,nc))):
                cut(c, True)
        cut(u[~spatial[u]], False)
    for k, ids in enumerate(pieces):
        proposed[ids] = k
    report_membership('proposed', proposed.copy())
    sent = True
    K = len(pieces)
    if not K:
        return finish()
    ps = np.array([sec[p[0]] for p in pieces])

    windows = set()
    for a,b in zip(cuts[:-1],cuts[1:]):
        for w in {2,3,5,8,13,21,34,b-a}:
            if 2 <= w <= b-a:
                windows.update((l,l+w) for l in range(a,b-w+1,max(1,w//9)))
                windows.add((b-w,b))
    if not windows:
        return finish()
    L,R = np.asarray(sorted(windows), dtype=int).T
    span, cw = R-L, chrom[L]
    C = len(cuts)-1
    hh = H[usable].sum(axis=0)
    mm = div(F[usable].sum(axis=0), hh)
    prior = np.clip(div((F[usable]**2).sum(axis=0), hh)-mm*mm, .008, .50)

    def moments(ids):
        y = F[ids]
        return np.stack((y.sum(axis=0), (y*y).sum(axis=0), H[ids].sum(axis=0)))

    def stats(m):
        s,t,h = m
        mu = div(s,h)
        return mu, div(np.maximum(t-s*mu,0.)+5*prior,np.maximum(h-1.,0.)+5), h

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
        d = np.where(ok, d-.75*mid(d,ok)[:,None], 0.)
        e = np.sqrt(v*(div(1.65,h)+.022)+u*(div(1.65,j)+.022)+.018**2)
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
        se = np.sqrt(div(roll(e*e*h),nn)*(.38+div(.62,nn)))
        sign = np.where(fx[:,:1] >= 0, 1., -1.)
        agree = np.where(sign > 0, roll((d > .020)&h), roll((d < -.020)&h))
        good = (nn >= np.maximum(2.,.52*span)) & (agree >= np.maximum(2.,.54*nn))
        sc = np.minimum(div(fx*sign,se),fx*sign/.030).min(axis=1)
        sc = np.where(good.all(axis=1),np.maximum(sc,0.),0.)
        return sc*(1.+.08*np.minimum(1.,(span-2)/4.)), fx

    # This is a tract-coherence control, not a post-selection p-value.
    # Use cyclic re-orderings of short runs at several resolutions so
    # the control retains short-range noise and paired-panel missingness.
    orders = []
    for draw in range(19):
        chunks = []
        w = 2+draw%2
        for j,(a,b) in enumerate(zip(cuts[:-1],cuts[1:])):
            starts = np.r_[a,np.arange(a+1+(draw+j)%w,b,w),b]
            chunks.extend(np.arange(l,r) for l,r in zip(starts[:-1],starts[1:]))
        t = np.arange(len(chunks),dtype=float)+1.
        key = np.mod(t*np.sqrt(2.+draw)+np.sin(t*(1.37+draw)),1.)
        orders.append(np.concatenate([chunks[j] for j in np.argsort(key,kind='stable')]))
    orders = np.asarray(orders)

    def coherent(p,top,limit=2):
        hits = 0
        for j in range(0,len(orders),7):
            hits += np.count_nonzero(scan(p,orders[j:j+7])[0].max(axis=1) >= top-1.e-10)
            if hits > limit:
                return False
        return True

    def rms(x,h):
        return float(np.sqrt(div((x*x*h).sum(),h.sum())))

    def spread(p):
        d,e,h = p
        s,v = smooth(d,h,1)
        return rms(s,v&h), rms(e,h), h.sum(axis=1).min()

    coverage = max(3,.28*active.sum())

    def near(p,top):
        gap,noise,count = spread(p)
        return count >= coverage and gap < .054 and noise < .158 and top < 1.43

    def agreement(a,b,h):
        if h.sum() < coverage:
            return 0.
        a,b = a[h],b[h]
        a,b = a-a.mean(),b-b.mean()
        den = np.linalg.norm(a)*np.linalg.norm(b)
        return float(a@b/den) if den > 1.e-9 else 0.

    ga,gb0 = sparse.triu(G,k=1).nonzero()
    aa,bb = proposed[ga],proposed[gb0]
    contact = {tuple(sorted((int(k),int(j)))) for k,j in zip(aa,bb) if k >= 0 and j >= 0 and k != j}

    # Assemble against the alternative of leaving each region private.
    # No root, tumour call, or across-section coordinates enter this step.
    distance = np.full((K,K),np.inf)
    compatible = np.eye(K,dtype=bool)
    for k in range(K):
        for j in range(k):
            p = compare(pool((k,)),pool((j,)))
            gap,noise,count = spread(p)
            if count < coverage or gap >= .125 or noise >= .23:
                continue
            top = float(scan(p)[0].max())
            if top >= 2.45 and coherent(p,top):
                continue
            d = gap/max(.052,min(.105,noise)) + .21*min(3.,top)
            distance[k,j] = distance[j,k] = d
            compatible[k,j] = compatible[j,k] = d < 1.72 and gap < .114
    edges = []
    for s in np.unique(ps):
        a = np.flatnonzero(ps == s)
        for t in np.unique(ps[ps > s]):
            b = np.flatnonzero(ps == t)
            d = distance[np.ix_(a,b)]
            row_min = d.min(axis=1)[:,None]
            col_min = d.min(axis=0)[None,:]
            ok = np.isfinite(d) & (d < 1.30) & (d <= row_min+.19) & (d <= col_min+.19)
            # Dummy columns let any number of regions remain unmatched.
            cost = np.c_[np.where(ok,d-1.30,1.),np.zeros((len(a),len(a)))]
            ii,jj = linear_sum_assignment(cost)
            for i,j in zip(ii,jj):
                if j < len(b) and cost[i,j] < 0:
                    edges.append((float(d[i,j])-.17,int(a[i]),int(b[j])))
    for k in range(K):
        for j in range(k):
            if ps[k] == ps[j]:
                limit = .99 if (j,k) in contact else .69
                bias = .08 if (j,k) in contact else 0.
            else:
                # Very close unselected edges may explain an extra piece
                # in a section, but still have to pass complete linkage.
                limit,bias = .73,0.
            if distance[k,j] < limit:
                edges.append((float(distance[k,j])-bias,k,j))
    owner = np.arange(K)
    clans = {k:[k] for k in range(K)}
    for _,i,j in sorted(edges):
        a,b = int(owner[i]),int(owner[j])
        if a != b and compatible[np.ix_(clans[a],clans[b])].all():
            owner[clans[b]] = a
            clans[a].extend(clans.pop(b))
    pops = [tuple(sorted(g)) for g in clans.values()]
    M = len(pops)
    if not donor and M < 2:
        return finish()
    summaries = [pool(g) for g in pops]
    home = np.empty(K,dtype=int)
    for j,g in enumerate(pops):
        home[list(g)] = j
    touching = {tuple(sorted((int(home[i]),int(home[j])))) for i,j in contact if home[i] != home[j]}
    pop_sections = [{int(ps[p]) for p in g} for g in pops]

    def together(groups):
        return tuple(sorted(p for j in groups for p in pops[j]))

    def residual(a,b,raw):
        d,e,h = raw
        h = h & a[2] & b[2]
        u = .5*(a[0]+b[0])
        w = div(h,e*e)
        xy0 = (u*d*w).sum(axis=1)
        xx0 = (u*u*w).sum(axis=1)
        slope = np.clip(div(xy0+.60*xy0.sum(),xx0+.60*xx0.sum()+.15),-1.95,1.95)
        # Positive rescaling of a single profile is the null for a sibling
        # boundary. Include uncertainty in the estimated amplitude.
        er = np.sqrt(e*e + div(u*u,xx0[:,None]+.60*xx0.sum()+9.))
        return np.where(h,d-slope[:,None]*u,0.),er,h

    def template(p,j,fx):
        d,e,h = (z[:,L[j]:R[j]] for z in p)
        nn = h.sum(axis=1)
        if np.any(nn < max(2.,.48*span[j])):
            return 0.
        val = np.sign(fx[:,j].sum())*div((d*h).sum(axis=1),nn)
        se = np.sqrt(div((e*e*h).sum(axis=1),nn)*(.42+div(.58,nn)))
        return float(max(0.,min(div(val,se).min(),div(val,np.maximum(.028,.25*np.abs(fx[:,j]))).min())))

    def edge_support(p,j,fx):
        l,r = L[j],R[j]
        w = min(6,r-l)
        if l == lo[l] and r == hi[l]:
            return span[j] >= 4
        sign = np.sign(fx[:,j].sum())
        d,e,h = p
        for a,b in ((max(lo[l],l-w),l),(r,min(hi[l],r+w))):
            nn = h[:,a:b].sum(axis=1)
            if np.min(nn) < 2:
                continue
            flank = div((d[:,a:b]*h[:,a:b]).sum(axis=1),nn)
            jump = sign*(fx[:,j]-flank)
            uncertainty = np.sqrt(div((e[:,a:b]**2*h[:,a:b]).sum(axis=1),nn))
            if np.all(jump >= np.maximum(.043,.76*uncertainty)):
                return True
        return False

    hypotheses = []
    if donor:
        rr = np.flatnonzero(fitted)
        hypotheses.append(((),stats(moments(rr)),rr))
    else:
        equiv = np.eye(M,dtype=bool)
        proximity = np.zeros((M,M))
        for k in range(M):
            for j in range(k):
                p = compare(summaries[k],summaries[j])
                top = float(scan(p)[0].max())
                equiv[k,j] = equiv[j,k] = near(p,top)
                proximity[k,j] = proximity[j,k] = top+5*spread(p)[0]
        roots = set()
        for k in range(M):
            root = [k]
            for j in np.argsort(proximity[k],kind='stable'):
                if j != k and equiv[j,root].all():
                    root.append(int(j))
            roots.add(tuple(sorted(root)))
        ranked = []
        for root in sorted(roots):
            if len(root) == M:
                continue
            pp = together(root)
            base = pool(pp)
            s = np.array([scan(compare(a,base))[0][0] for a in summaries])
            top = s.max(axis=0)
            lead = int(np.argmax(top))
            other = float(np.max(np.where(cw != cw[lead],top,0.)))
            merit = min(4.6,top[lead])+.38*min(3.,other)+.21*np.log1p(np.count_nonzero(s[:,lead] >= 1.4))
            ranked.append((float(merit),root,base,pp))
        ranked.sort(key=lambda a:-a[0])
        # Limit baseline-search cost, not the number of reported clones.
        hypotheses.extend((root,base,np.concatenate([pieces[p] for p in pp])) for _,root,base,pp in ranked[:12])
    if not hypotheses:
        return finish()

    def evaluate(root,base,rr):
        profiles = [compare(a,base) for a in summaries]
        scores = [scan(p)[0][0] for p in profiles]
        normal = np.array([near(p,s.max()) for p,s in zip(profiles,scores)])
        normal[list(root)] = True
        others = tuple(int(j) for j in np.flatnonzero(~normal))
        available = set(others)
        witness = np.zeros((M,C))
        for c in range(C):
            w = (cw == c) & (span >= 3)
            if w.any() and others:
                witness[list(others),c] = np.array(scores)[list(others)][:,w].max(axis=1)
        order = np.sort(np.minimum(witness,4.),axis=0)
        orient = order[-1] + (.40*order[-2] if M >= 2 else 0.)
        attempt = float(np.max(orient))
        role = np.zeros(M)
        merit = 0.
        rc = {}
        candidates = {(j,) for j in others} | {g for g in touching if set(g) <= available}
        if others:
            candidates.add(others)
            for s in np.unique(ps):
                candidates.add(tuple(j for j in others if s in pop_sections[j]))
            candidates.discard(())
        for key in sorted(candidates,key=lambda g:(len(g),g)):
            p = profiles[key[0]] if len(key) == 1 else compare(pool(together(key)),base)
            sc, fx = scan(p)
            sc, fx = sc[0],fx[0]
            lead = int(np.argmax(np.where(span >= 3,sc,0.)))
            top = float(sc[lead]) if span[lead] >= 3 else 0.
            if top < 2.44+.12*(not donor):
                continue
            carrier = {j:template(profiles[j],lead,fx) for j in others}
            carriers = [j for j in others if carrier[j] >= (1.00 if j in key else 1.14)]
            if not carriers or not coherent(p,top):
                continue
            opp = (cw != cw[lead]) & (span >= 3) & (fx[0]*fx[0,lead] < 0)
            jopp = int(np.argmax(np.where(opp,sc,0.)))
            second = float(sc[jopp]) if opp[jopp] else 0.
            balanced = (top >= 3.23+.13*(not donor) and second >= max(2.16,.48*top)
                        and (edge_support(p,lead,fx) or edge_support(p,jopp,fx)))
            outside = ((R <= L[lead]) | (L >= R[lead])) & (span >= 3)
            branch = False
            for i,k in enumerate(carriers):
                for j in carriers[:i]:
                    if (j,k) not in rc:
                        rp = residual(profiles[k],profiles[j],compare(summaries[k],summaries[j]))
                        rc[j,k] = rp,scan(rp)[0][0]
                    rp,rs = rc[j,k]
                    q = float(np.max(np.where(outside,rs,0.)))
                    if q >= 2.14+.13*(not donor) and coherent(rp,q):
                        branch = True
                        break
                if branch:
                    break
            if not (balanced or branch):
                continue
            picks = [lead]
            for w in np.argsort(-sc,kind='stable'):
                if sc[w] < max(1.71,.44*top) or len(picks) == 5:
                    break
                if span[w] >= 3 and all(R[w] <= L[z] or L[w] >= R[z] for z in picks):
                    picks.append(int(w))
            ns = len(set().union(*(pop_sections[j] for j in carriers)))
            merit = max(merit,.61*min(4.6,top)+.32*min(3.2,second)+.72*branch
                        +.47*np.log1p(len(carriers))+.19*np.log1p(ns))
            for j in others:
                val = max(template(profiles[j],w,fx) for w in picks)
                if val >= (.94 if j in key else 1.14):
                    role[j] = max(role[j],val)
        used = list(pops)
        if merit > 0:
            # A private population need not carry the shared lead tract.
            # Test its own profile only after the specimen passes.
            for j in others:
                top = float(np.max(np.where(span >= 3,scores[j],0.)))
                if role[j] == 0 and top >= 2.39+.13*(not donor) and coherent(profiles[j],top):
                    role[j] = top
            if policy == 'individual':
                for j in np.flatnonzero(role > 0):
                    kept = []
                    for k in pops[j]:
                        p = compare(pool((k,)),base)
                        top = float(np.max(np.where(span >= 3,scan(p)[0][0],0.)))
                        if top >= 2.43+.13*(not donor) and coherent(p,top):
                            kept.append(k)
                    used[j] = tuple(kept)
                    if not kept:
                        role[j] = 0.
            merit += .19*np.log1p(np.minimum(role,2.5).sum())
        return (merit,attempt,base,rr,normal,role,used,witness,orient)

    models = [evaluate(*h) for h in hypotheses]
    viable = [m for m in models if m[0] > 0 and np.any(m[5] > 0)]
    if not viable:
        best = max(models,key=lambda m:(m[0],m[1]))
        fitted[best[3]] = True
        return finish()
    peak = max(m[0] for m in viable)
    viable = [m for m in viable if peak-m[0] <= .88]
    weights = np.exp(np.array([(m[0]-peak)/.61 for m in viable]))
    weights /= weights.sum()
    for m in viable:
        fitted[m[3]] = True
    roles = np.array([m[5] for m in viable])
    vote = weights @ (roles > 0)
    support = weights @ np.minimum(roles,3.)
    accepted = set(int(j) for j in np.flatnonzero(vote >= .56))
    if policy == 'chromosome_witness' and not donor and len(viable) > 1:
        # For a switcher, choose a root using signal on other chromosomes,
        # then check this population's contrast on the omitted chromosome.
        # The root shortlist was fitted on the specimen: this is a
        # sensitivity rule, not an independent significance test.
        for k in np.flatnonzero((vote > .10) & (vote < .86)):
            positive_votes, background_votes = 0,0
            for c in range(C):
                q = []
                for m in viable:
                    v = np.sort(np.delete(m[8],c))[::-1]
                    q.append(float(v[0]+.48*v[1:min(3,len(v))].sum()) if len(v) else 0.)
                ii = np.argsort(-np.asarray(q),kind='stable')
                if q[ii[0]] < 1.75 or q[ii[0]]-q[ii[1]] < .24:
                    continue
                model = viable[ii[0]]
                positive_votes += int(model[5][k] > 0 and model[7][k,c] >= 1.63)
                background_votes += int(model[4][k])
            accepted.discard(int(k))
            if positive_votes >= 2 and background_votes == 0:
                accepted.add(int(k))
    if not donor:
        normal = np.logical_and.reduce([m[4] for m in viable])
        for j in np.flatnonzero(normal & (vote == 0.)):
            for k in pops[j]:
                public[pieces[k]] = True
    if not accepted:
        return finish()

    relations = {}

    def relation(a,b):
        ka,kb = sorted((tuple(sorted(a)),tuple(sorted(b))))
        key = ka,kb
        if key in relations:
            return relations[key]
        mass,distinct,sim,err = 0.,0.,0.,0.
        sa = set().union(*(pop_sections[j] for j in a))
        sb = set().union(*(pop_sections[j] for j in b))
        threshold = (1.93 if sa & sb else 2.06)+.14*(policy == 'individual')
        for weight,m in zip(weights,viable):
            pa = [k for j in a if m[5][j] > 0 for k in m[6][j]]
            pb = [k for j in b if m[5][j] > 0 for k in m[6][j]]
            if not pa or not pb:
                continue
            xa,xb = pool(pa),pool(pb)
            u,v = compare(xa,m[2]),compare(xb,m[2])
            p = residual(u,v,compare(xa,xb))
            gap,_,count = spread(p)
            if count < coverage:
                continue
            sc = scan(p)[0][0]
            top = float(np.max(np.where(span >= 3,sc,0.)))
            if top >= threshold and coherent(p,top):
                distinct += weight
            su,hu = smooth(u[0],u[2],2)
            sv,hv = smooth(v[0],v[2],2)
            sim += weight*min(agreement(su[i],sv[i],hu[i]&hv[i]) for i in range(2))
            err += weight*gap
            mass += weight
        out = (False,False,-np.inf)
        if mass >= .24:
            separate = distinct >= .58*mass
            same = distinct < .36*mass and sim/mass >= .57 and err/mass < .085
            out = separate,same,(sim-3.*err)/mass
        relations[key] = out
        return out

    # Comparable amplitude variants may be joined, but uncertainty alone
    # cannot create either a join or a new identity. Use complete linkage.
    rank = sorted(accepted,key=lambda j:(-support[j],-len(pops[j]),j))
    groups = []
    for j in rank:
        eligible = []
        for i,g in enumerate(groups):
            rr = [relation((j,),(k,)) for k in g]
            if all(z[1] for z in rr):
                eligible.append((min(z[2] for z in rr),i))
        if eligible:
            groups[max(eligible)[1]].append(j)
        else:
            groups.append([j])
    keep = []
    for g in groups:
        if all(relation(g,z)[0] for z in keep):
            keep.append(g)
    for label,g in enumerate(keep):
        for j in g:
            for k in pops[j]:
                if policy == 'individual':
                    mass = sum(w for w,m in zip(weights,viable) if m[5][j] > 0 and k in m[6][j])
                    if mass < .56:
                        continue
                labels[pieces[k]] = label
    return finish()

MEMBERSHIP_POLICY = 'chromosome_witness'
