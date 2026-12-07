import numpy as np
from scipy import sparse
from scipy.optimize import linear_sum_assignment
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
    supplied = np.asarray(obs['reference_mask'], dtype=bool).copy()
    donor = bool(supplied.any())
    public = supplied.copy()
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
            # Protect broad section-private genomic profiles.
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
    G = sparse.csr_matrix((n,n), dtype=float)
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
        # Whole-block mean squared row norm is one before weighting.
        # Squared distances are .49, .30 and .21 times block distances.
        blocks = [np.sqrt(w)*z for z, w in blocks if z is not None]
        if not blocks:
            pieces.append(ids)
            return
        E = np.ascontiguousarray(np.concatenate(blocks, axis=1))
        E -= E.mean(axis=0)
        one = float(np.sum(E*E))
        graph = G[ids][:,ids] if geo else None
        local_loss = .32*one/m
        if graph is not None and graph.nnz:
            i,j = sparse.triu(graph,k=1).nonzero()
            if len(i):
                local_loss = float(np.median(np.sum((E[i]-E[j])**2,axis=1)))
        price = max(.025*one,(1.35+.55*np.log1p(m))*local_loss)
        minimum = max(4,int(np.ceil(.012*m)))
        # SSE + price*(number of groups - 1). Both terms use squared
        # embedding units. No cut can save more than the entire one-group SSE.
        if m < 2*minimum or one <= price+1.e-10:
            pieces.append(ids)
            return
        children, _, _, _, dist = ward_tree(E,connectivity=graph,return_distance=True)
        size = np.ones(2*m-1,dtype=int)
        loss, fit = np.zeros(2*m-1), np.zeros(2*m-1)
        split = np.zeros(2*m-1,dtype=bool)
        for u, ((a,b),d) in enumerate(zip(children,dist),m):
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
                pieces.append(ids[np.asarray(leaves,dtype=int)])

    for ids in sections:
        u = ids[usable[ids] & ~supplied[ids]]
        q = u[spatial[u]]
        if len(q):
            nc, comp = connected_components(G[q][:,q],directed=False)
            order = np.argsort(comp,kind='stable')
            for c in np.split(q[order],np.searchsorted(comp[order],np.arange(1,nc))):
                cut(c,True)
        cut(u[~spatial[u]],False)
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
    L,R = np.asarray(sorted(windows),dtype=int).T
    span, cw = R-L, chrom[L]
    C = len(cuts)-1
    long = span >= 3
    if not long.any():
        return finish()
    chr_windows = [long & (cw == c) for c in range(C)]
    hh = H[usable].sum(axis=0)
    mm = div(F[usable].sum(axis=0),hh)
    prior = np.clip(div((F[usable]**2).sum(axis=0),hh)-mm*mm,.008,.50)

    def moments(ids):
        y = F[ids]
        return np.stack((y.sum(axis=0),(y*y).sum(axis=0),H[ids].sum(axis=0)))

    def stats(m):
        s,t,h = m
        mu = div(s,h)
        v = div(np.maximum(t-s*mu,0.)+5*prior,np.maximum(h-1.,0.)+5)
        return mu,v*(div(1.65,h)+.022),h

    pm = np.array([moments(p) for p in pieces])
    cache = {}

    def pool(ids):
        key = tuple(sorted(ids))
        if key not in cache:
            cache[key] = stats(pm[list(key)].sum(axis=0))
        return cache[key]

    def compare(a,b):
        ok = (a[2] >= 2) & (b[2] >= 2)
        d = a[0]-b[0]
        d = np.where(ok,d-.75*mid(d,ok)[:,None],0.)
        return d,np.sqrt(a[1]+b[1]+.018**2),ok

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
        sign = np.where(fx[:,:1] >= 0,1.,-1.)
        agree = np.where(sign > 0,roll((d > .020)&h),roll((d < -.020)&h))
        good = (nn >= np.maximum(2.,.52*span)) & (agree >= np.maximum(2.,.54*nn))
        sc = np.minimum(div(fx*sign,se),fx*sign/.030).min(axis=1)
        sc = np.where(good.all(axis=1),np.maximum(sc,0.),0.)
        sc *= 1.+.08*np.minimum(1.,(span-2)/4.)
        return (sc[0],fx[0]) if orders is None else (sc,fx)

    # Coverage and short runs are preserved in the genomic order control.
    # It is an empirical specificity check, not a post-selection p-value.
    orders = []
    for draw in range(19):
        chunks = []
        w = 2+draw%2
        for c,(a,b) in enumerate(zip(cuts[:-1],cuts[1:])):
            starts = np.r_[a,np.arange(a+1+(draw+c)%w,b,w),b]
            chunks.extend(np.arange(l,r) for l,r in zip(starts[:-1],starts[1:]))
        t = np.arange(len(chunks),dtype=float)+1.
        key = np.mod(t*np.sqrt(2.+draw)+np.sin(t*(1.37+draw)),1.)
        orders.append(np.concatenate([chunks[j] for j in np.argsort(key,kind='stable')]))
    orders = np.asarray(orders)

    def coherent(p, top, limit=2):
        hits = 0
        for j in range(0,len(orders),7):
            ctrl = scan(p,orders[j:j+7])[0]
            hits += np.count_nonzero(ctrl[:,long].max(axis=1) >= top-1.e-10)
            if hits > limit:
                return False
        return True

    def rms(x,h):
        return float(np.sqrt(div((x*x*h).sum(),h.sum())))

    def spread(p):
        d,e,h = p
        s,v = smooth(d,h,1)
        return rms(s,v&h),rms(e,h),h.sum(axis=1).min()

    coverage = max(3,.28*active.sum())

    def near(p,top):
        gap,noise,count = spread(p)
        return count >= coverage and gap < .054 and noise < .158 and top < 1.43

    ga,gb0 = sparse.triu(G,k=1).nonzero()
    aa,bb = proposed[ga],proposed[gb0]
    contact = {tuple(sorted((int(k),int(j)))) for k,j in zip(aa,bb) if k >= 0 and j >= 0 and k != j}
    # Compare whole regions before a root or tumour call is chosen. Dummy
    # assignments allow private populations, and no coordinates cross sections.
    distance = np.full((K,K),np.inf)
    compatible = np.eye(K,dtype=bool)
    for k in range(K):
        for j in range(k):
            p = compare(pool((k,)),pool((j,)))
            gap,noise,count = spread(p)
            if count < coverage or gap >= .125 or noise >= .23:
                continue
            score = scan(p)[0]
            top = float(score.max())
            lead = float(score[long].max())
            if lead >= 2.45 and coherent(p,lead):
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
            ok = np.isfinite(d) & (d < 1.30) & (d <= d.min(axis=1)[:,None]+.19) & (d <= d.min(axis=0)[None,:]+.19)
            cost = np.c_[np.where(ok,d-1.30,1.),np.zeros((len(a),len(a)))]
            ii,jj = linear_sum_assignment(cost)
            for i,j in zip(ii,jj):
                if j < len(b) and cost[i,j] < 0:
                    edges.append((float(d[i,j])-.17,int(a[i]),int(b[j])))
    for k in range(K):
        for j in range(k):
            if ps[k] == ps[j]:
                limit,bias = (.99,.08) if (j,k) in contact else (.69,0.)
            else:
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
    summaries = [pool(g) for g in pops]
    home = np.empty(K,dtype=int)
    for j,g in enumerate(pops):
        home[list(g)] = j
    touching = {tuple(sorted((int(home[i]),int(home[j])))) for i,j in contact if home[i] != home[j]}
    pop_sections = [{int(ps[k]) for k in g} for g in pops]

    def together(groups):
        return tuple(sorted(k for j in groups for k in pops[j]))

    def template(p,w,fx):
        d,e,h = (z[:,L[w]:R[w]] for z in p)
        nn = h.sum(axis=1)
        if np.any(nn < max(2.,.48*span[w])):
            return 0.
        sign = np.sign(fx[:,w].sum())
        val = sign*div((d*h).sum(axis=1),nn)
        se = np.sqrt(div((e*e*h).sum(axis=1),nn)*(.42+div(.58,nn)))
        return float(max(0.,min(div(val,se).min(),div(val,np.maximum(.026,.24*np.abs(fx[:,w]))).min())))

    def edge(p,w,fx):
        l,r = L[w],R[w]
        if l == lo[l] and r == hi[l]:
            return span[w] >= 4
        d,e,h = p
        sign = np.sign(fx[:,w].sum())
        width = min(6,r-l)
        for a,b in ((max(lo[l],l-width),l),(r,min(hi[l],r+width))):
            nn = h[:,a:b].sum(axis=1)
            if np.min(nn) < 2:
                continue
            flank = div((d[:,a:b]*h[:,a:b]).sum(axis=1),nn)
            jump = sign*(fx[:,w]-flank)
            noise = np.sqrt(div((e[:,a:b]**2*h[:,a:b]).sum(axis=1),nn))
            if np.all(jump >= np.maximum(.043,.70*noise)):
                return True
        return False

    def peak(sc, ok=long):
        w = int(np.argmax(np.where(ok,sc,-1.)))
        return float(sc[w]) if ok[w] else 0.,w

    def independent(w):
        return long & ((cw != cw[w]) | (R <= L[w]) | (L >= R[w]))

    def axis_test(i,j,m):
        key = tuple(sorted((i,j)))
        if key in m['axis']:
            return m['axis'][key]
        i,j = key
        a,b = m['profiles'][i],m['profiles'][j]
        h = a[2]&b[2]
        result = (0.,0.,np.inf,False)
        if h.sum(axis=1).min() >= coverage:
            A = np.stack((a[0],b[0]),axis=1)
            S, _ = smooth(A,np.broadcast_to(h[:,None,:],A.shape),1)
            vectors = []
            for k in range(2):
                W = div(h[k],a[1][k]**2+b[1][k]**2+.02**2)
                Q = (S[k]*W)@S[k].T
                vectors.append(np.linalg.eigh(Q)[1][:,-1])
            if vectors[0]@vectors[1] < 0:
                vectors[1] = -vectors[1]
            stability = float(vectors[0]@vectors[1])
            corr = float(np.mean([v[0]*v[1]*2. for v in vectors]))
            # Fit the common direction on the other gene panel. Test its
            # perpendicular, allowing a single program with signed amplitudes.
            # The uncertainty includes their shared reference.
            coef = np.asarray(vectors[::-1])[:,::-1]*np.array([1.,-1.])*np.sqrt(2.)
            dr = np.einsum('pi,pib->pb',coef,A)
            vr = (coef[:,0,None]**2*summaries[i][1]+coef[:,1,None]**2*summaries[j][1]
                  +coef.sum(axis=1)[:,None]**2*m['base'][1]+.024**2
                  +(.10*np.abs(A).sum(axis=1))**2)
            p = (np.where(h,dr,0.),np.sqrt(vr),h)
            gap,_,_ = spread(p)
            if stability < .78:
                result = (0.,corr,gap,False)
            else:
                sc,fx = scan(p)
                q,w = peak(sc)
                raw = compare(summaries[i],summaries[j])
                direct = float(scan(raw)[0][w])
                # Evidence of another tract can be in either sibling, not
                # necessarily a shared lead carried by both.
                other = max(peak(m['scan'][i],independent(w))[0],peak(m['scan'][j],independent(w))[0])
                distinct = (q >= 1.83 and direct >= 1.13 and other >= 1.32 and coherent(p,q))
                result = (q if distinct else 0.,corr,gap,distinct and edge(p,w,fx))
        m['axis'][key] = result
        return result

    def make_model(root,base,rr):
        profiles = [compare(a,base) for a in summaries]
        scans = [scan(p) for p in profiles]
        sc = np.asarray([s for s,f in scans])
        fx = np.asarray([f for s,f in scans])
        normal = np.array([near(p,s.max()) for p,s in zip(profiles,sc)])
        normal[list(root)] = True
        sc[normal] = 0.
        tops = sc[:,long].max(axis=1)
        # Root evidence includes directional recurrence, not population size
        # or spatial location. A sign-reversed contrast to a single territory
        # cannot by itself make a competing root preferable.
        orient, witness = np.zeros(C),np.zeros((M,C))
        shared = np.zeros(C)
        for c,w in enumerate(chr_windows):
            if not w.any():
                continue
            u = sc[:,w]
            witness[:,c] = u.max(axis=1)
            orient[c] = min(4.,u.max())
            if M >= 2:
                for sign in (-1.,1.):
                    z = np.sort(np.minimum(3.3,u)*(sign*fx[:,0,w] > 0),axis=0)
                    shared[c] = max(shared[c],float(z[-2].max()))
        orient += .58*shared
        return dict(root=root,base=base,rr=rr,profiles=profiles,scan=sc,fx=fx,tops=tops,normal=normal,axis={},orient=orient,witness=witness,shared=shared)

    if donor:
        rr = np.flatnonzero(fitted)
        models = [make_model((),stats(moments(rr)),rr)]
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
        models = []
        for root in sorted(roots):
            group = together(root)
            rr = np.concatenate([pieces[k] for k in group])
            if len(root) == M:
                # All observed populations are indistinguishable at this scale.
                fitted[rr] = True
                return finish()
            models.append(make_model(root,pool(group),rr))

    def orientation(orient):
        t = np.sort(orient)[::-1]
        return float(t[0]+.44*t[1:3].sum()) if len(t) else 0.

    models.sort(key=lambda m:-orientation(m['orient']))
    # Bound root evaluation, not the number of clone identities.
    models = models[:12]
    for m in models:
        role = np.zeros(M)
        merit = 0.
        avail = np.flatnonzero(~m['normal'])
        tops, sc, profiles = m['tops'],m['scan'],m['profiles']
        valid = {}

        def is_coherent(j):
            if j not in valid:
                valid[j] = tops[j] > 0 and coherent(profiles[j],tops[j])
            return valid[j]

        # Branch gate. A direct sibling contrast and two loci can establish
        # the specimen even when pooling all siblings would cancel an event.
        strength = 0.
        delta = .12 if not donor else 0.
        assess = [int(j) for j in avail if tops[j] >= 1.43+delta]
        for u,j in enumerate(assess):
            for i in assess[:u]:
                if max(tops[i],tops[j]) < 2.12+delta:
                    continue
                q,_,_,ed = axis_test(i,j,m)
                if q < 1.92+delta:
                    continue
                if not (is_coherent(i) or is_coherent(j)):
                    continue
                if not ed and q < 2.26+delta and max(tops[i],tops[j]) < 2.76+delta:
                    continue
                strength = max(strength,2.02+.43*min(3.8,q)+.24*min(3.8,max(tops[i],tops[j])))
                role[i] = max(role[i],min(3.,tops[i]))
                role[j] = max(role[j],min(3.,tops[j]))
        merit = strength

        # Pooled absolute evidence can support one identity without a branch.
        # A single shared tract is not sufficient for this route.
        all_ids = tuple(int(j) for j in avail)
        avail_set = set(all_ids)
        candidates = {(j,) for j in all_ids} | {g for g in touching if set(g) <= avail_set}
        if all_ids:
            candidates.add(all_ids)
            for s in np.unique(ps):
                g = tuple(j for j in all_ids if s in pop_sections[j])
                if g:
                    candidates.add(g)
        trusted = []
        for g in sorted(candidates,key=lambda g:(len(g),g)):
            p = profiles[g[0]] if len(g) == 1 else compare(pool(together(g)),m['base'])
            if len(g) == 1:
                s,fx = sc[g[0]],m['fx'][g[0]]
            else:
                s,fx = scan(p)
            top,w = peak(s)
            if top < 2.18+delta:
                continue
            opp = long & (cw != cw[w]) & (fx[0]*fx[0,w] < 0)
            second,v = peak(s,opp)
            two = (top >= 3.15+delta and second >= max(2.10+delta,.48*top)
                   and (edge(p,w,fx) or edge(p,v,fx)))
            # Once branch evidence exists, isolated one-tract templates
            # can contribute membership but cannot open the specimen gate.
            if not (two or strength > 0) or not coherent(p,top):
                continue
            if two:
                merit = max(merit,1.77+.49*min(4.6,top)+.34*min(3.4,second))
            picks = [w,v] if two else [w]
            for k in np.argsort(-s,kind='stable'):
                if s[k] < max(1.67,.49*top) or len(picks) == 4:
                    break
                if long[k] and all(independent(z)[k] for z in picks):
                    picks.append(int(k))
            trusted.append((g,fx,picks))
        if merit > 0:
            for g,fx,picks in trusted:
                for j in all_ids:
                    val = max(template(profiles[j],w,fx) for w in picks)
                    if val >= (.96 if j in g else 1.16):
                        role[j] = max(role[j],val)
            for j in all_ids:
                if role[j] == 0 and tops[j] >= 2.42+delta and is_coherent(j):
                    role[j] = tops[j]
            merit += .24*min(3.,float(m['shared'].max())) + .24*np.log1p(np.minimum(role,2.5).sum())
        used = list(pops)
        if policy == 'individual' and merit > 0:
            for j in np.flatnonzero(role > 0):
                kept = []
                for k in pops[j]:
                    p = compare(pool((k,)),m['base'])
                    q,_ = peak(scan(p)[0])
                    if q >= 2.39+delta and coherent(p,q):
                        kept.append(k)
                used[j] = tuple(kept)
        m.update(role=role,used=used,merit=merit)

    viable = [m for m in models if m['merit'] > 0 and np.any(m['role'] > 0)]
    if not viable:
        # No single inferred root was selected: rejection is the result of
        # evaluating the competing fitted baselines against the null gate.
        for m in models:
            fitted[m['rr']] = True
        return finish()
    best = max(m['merit'] for m in viable)
    viable = [m for m in viable if best-m['merit'] <= .92]
    weights = np.exp(np.array([(m['merit']-best)/.49 for m in viable]))
    weights /= weights.sum()
    for m in viable:
        fitted[m['rr']] = True
    roles = np.asarray([m['role'] for m in viable])
    vote = weights@(roles > 0)
    support = weights@np.minimum(roles,3.)
    take = vote >= .60
    if policy == 'omitted_chromosomes' and not donor:
        # Use other chromosomes to choose the root for each independent
        # chromosome witness. Include plausible roots even if their global
        # specimen gate failed. This is root sensitivity, not a p-value.
        for j in np.flatnonzero((vote > 0.) & (vote < .90)):
            pos, neg = 0.,0.
            for c in range(C):
                rank = sorted(((orientation(np.delete(m['orient'],c)),k) for k,m in enumerate(models)),reverse=True)
                if not rank or rank[0][0] < 1.8 or (len(rank) > 1 and rank[0][0]-rank[1][0] < .21):
                    continue
                m = models[rank[0][1]]
                fitted[m['rr']] = True
                pos += int(not m['normal'][j] and m['witness'][j,c] >= 1.43)
                neg += int(m['normal'][j])
            take[j] = pos >= 2 and pos > neg
    if not donor:
        consensus = np.logical_and.reduce([m['normal'] for m in viable])
        for j in np.flatnonzero(consensus & (vote == 0.) & ~take):
            public[np.concatenate([pieces[k] for k in pops[j]])] = True
    idx = np.flatnonzero(take)
    A = len(idx)
    if not A:
        return finish()

    # Identity evidence and membership evidence are separate. A population
    # can be a supported member without being a supported new identity.
    distinct = np.zeros((A,A),dtype=bool)
    attach = np.eye(A)
    for u,j in enumerate(idx):
        for v,i in enumerate(idx[:u]):
            mass, split, similarity = 0.,0.,0.
            limit = 1.89 if pop_sections[i] & pop_sections[j] else 2.01
            for w,m in zip(weights,viable):
                if m['role'][i] <= 0 or m['role'][j] <= 0:
                    continue
                q,align,gap,_ = axis_test(i,j,m)
                if not np.isfinite(gap):
                    continue
                mass += w
                if q >= limit:
                    split += w
                elif align > .25 and gap < .108:
                    similarity += w*(.47+.41*align)*np.clip(1.-2.8*max(0.,gap-.039),0.,1.)
            separate = mass >= .26 and split >= .60*mass
            distinct[u,v] = distinct[v,u] = separate
            if not separate and mass >= .30 and split < .36*mass and similarity >= .48*mass:
                attach[u,v] = attach[v,u] = similarity/mass
    reliability = .70+.25*np.minimum(support[idx],3.)+.14*np.log1p([len(pops[j]) for j in idx])

    def assign(anchors):
        anchors = np.asarray(anchors,dtype=int)
        z = attach[:,anchors]
        k = np.argmax(z,axis=1)
        val = z[np.arange(A),k]
        other = np.partition(z,-2,axis=1)[:,-2] if len(anchors) > 1 else np.zeros(A)
        ok = (val >= .48) & (val-other >= .09)
        ok[anchors] = True
        score = float(reliability@(val*ok)-.29*len(anchors))
        return score,np.where(ok,k,-1)

    # Compare several forward searches. Every additional anchor requires
    # molecular distinction from existing anchors and must improve explained
    # membership net of an identity cost. Non-anchors attach as whole regions.
    rank = sorted(range(A),key=lambda u:(-assign((u,))[0],-reliability[u],u))
    winner, outcome = (),None
    best_score = -np.inf
    for start in rank[:min(12,A)]:
        anchors = (start,)
        value, out = assign(anchors)
        while True:
            options = [int(j) for j in np.flatnonzero(distinct[:,anchors].all(axis=1))]
            new = anchors
            for j in options:
                trial = tuple(sorted(anchors+(j,)))
                v,o = assign(trial)
                if v > value+1.e-9:
                    value,out,new = v,o,trial
            if new == anchors:
                break
            anchors = new
        if value > best_score+1.e-9:
            winner,outcome,best_score = anchors,out,value
    for j,k in zip(idx,outcome):
        if k < 0:
            continue
        for p in pops[j]:
            if policy == 'individual':
                mass = sum(w for w,m in zip(weights,viable) if m['role'][j] > 0 and p in m['used'][j])
                if mass < .60:
                    continue
            labels[pieces[p]] = k
    return finish()

MEMBERSHIP_POLICY = 'omitted_chromosomes'
