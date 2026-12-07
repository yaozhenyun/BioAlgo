import numpy as np
from scipy import sparse
from sklearn.cluster import AgglomerativeClustering
from sklearn.neighbors import NearestNeighbors

MEMBERSHIP_POLICY = 'regional'


def report_membership(name, labels):
    pass


def report_fitted_reference(mask):
    pass


def _mean(x, axis=0):
    ok = np.isfinite(x)
    return np.divide(np.where(ok, x, 0).sum(axis=axis, dtype=float), ok.sum(axis=axis), out=np.full(ok.sum(axis=axis).shape, np.nan), where=ok.sum(axis=axis)>0)


def _center(v):
    v = v.copy()
    for row in v.reshape(-1, v.shape[-1]):
        ok = np.isfinite(row)
        if ok.any():
            row[ok] -= np.median(row[ok])
    return v


def _neighbors(chrom):
    p = len(chrom)
    left, right = np.full(p, -1), np.full(p, -1)
    for c in np.unique(chrom):
        b = np.flatnonzero(chrom == c)
        left[b[1:]], right[b[:-1]] = b[:-1], b[1:]
    return left, right


def _smooth(x, lr):
    ok = np.isfinite(x)
    s = 2.0*np.where(ok, x, 0)
    w = 2.0*ok.astype(float)
    for j in lr:
        use = j >= 0
        s[..., use] += np.where(ok[..., j[use]], x[..., j[use]], 0)
        w[..., use] += ok[..., j[use]]
    return np.divide(s, w, out=np.full_like(s, np.nan), where=w>0)


def _rna(obs):
    X = np.asarray(obs['counts'], dtype=np.float32)
    M = np.asarray(obs['count_mask'], bool) & np.isfinite(X) & (X>=0)
    gb = np.asarray(obs['gene_to_bin'], int)
    p = len(obs['bin_chromosomes'])
    mapped = (gb>=0) & (gb<p)
    X = np.where(M, X, 0)
    depth = X.sum(axis=1, dtype=float)
    usable = (depth>0) & (M[:, mapped].sum(axis=1)>=max(3, int(.15*mapped.sum())))
    Y = np.full((len(X), 2, p), np.nan, np.float32)
    if not usable.any():
        return Y, usable
    # Fit a library exposure, accounting for the typical abundance of observed genes.
    total = X[usable].sum(axis=0, dtype=float)
    nu = M[usable].sum(axis=0)
    abundance = total / np.maximum(nu, 1)
    exposure = M @ abundance
    lib = depth / np.maximum(exposure, 1e-8)
    scale = np.median(lib[usable]) / np.maximum(lib, 1e-8)
    scale = np.clip(scale, .05, 20.)
    order = np.flatnonzero(mapped)
    order = order[np.argsort(gb[order], kind='stable')]
    folds = np.zeros(len(gb), int)
    if len(order):
        runs = np.split(order, np.flatnonzero(np.diff(gb[order]))+1)
        singleton = 0
        for js in runs:
            if len(js)==1:
                folds[js] = singleton % 2
                singleton += 1
            else:
                folds[js] = np.arange(len(js)) % 2
        for js in runs:
            for f in (0, 1):
                jj = js[folds[js]==f]
                if not len(jj):
                    continue
                z = np.log1p(X[:, jj]*scale[:, None])
                z[~M[:, jj] | ~usable[:, None]] = np.nan
                mu = _mean(z)
                Y[:, f, gb[jj[0]]] = _mean(z-mu, axis=1)
    return Y, usable


def _block(x, floor):
    m = _mean(x)
    r = np.where(np.isfinite(x), x-np.nan_to_num(m), 0)
    v = np.mean(r*r, axis=0)
    return r / np.sqrt(np.maximum(v, floor**2)) / np.sqrt(max(1, np.count_nonzero(v>1e-9)))


def _cut(y, xy, lr):
    n = len(y)
    if n < 2:
        return np.zeros(n, int)
    a = y[:, 0, :]
    graph = None
    if xy is not None:
        k = min(n-1, max(4, min(15, int(np.sqrt(n)))))
        nn = NearestNeighbors(n_neighbors=k+1).fit(xy)
        d, j = nn.kneighbors(xy)
        scale = np.maximum(d[:, -1], 1e-10)
        ww = np.exp(-2*(d/scale[:, None])**2)
        G = sparse.csr_matrix((ww.ravel(), (np.repeat(np.arange(n), k+1), j.ravel())), shape=(n,n))
        G = G.maximum(G.T) + sparse.eye(n)
        G = sparse.diags(1/np.asarray(G.sum(axis=1)).ravel()) @ G
        obs = np.isfinite(a).astype(float)
        values = np.nan_to_num(a)
        u, w = G@values, G@obs
        near = np.divide(u,w,out=np.full_like(u,np.nan),where=w>0)
        u, w = G@(G@u), G@(G@w)
        far = np.divide(u,w,out=np.full_like(u,np.nan),where=w>0)
        # A tree over proposed merges needs connected input. These links do not
        # enter smoothing or distances; they only connect the merge search.
        chain = np.lexsort((xy[:, 1], xy[:, 0]))
        C = sparse.csr_matrix((np.ones(n-1),(chain[:-1],chain[1:])),shape=(n,n))
        graph = (G+G.T+C+C.T).tocsr()
    else:
        near = far = a
    b = _block(_smooth(near, lr), .095)
    c = _block(_smooth(_smooth(far, lr), lr), .095)
    # Distances add the squared block distances with these explicit weights.
    # Division by sqrt(active columns) in _block is essential here.
    if xy is not None:
        q = _block(xy - np.median(xy, axis=0), 1e-12)
        F = np.column_stack((np.sqrt(.17)*q, np.sqrt(.58)*b, np.sqrt(.25)*c))
        high = np.where(np.isfinite(near) & np.isfinite(far), near-far, 0)
        rough = np.mean(np.minimum((high/.13)**2, 4))
    else:
        F = np.column_stack((np.sqrt(.69)*b, np.sqrt(.31)*c))
        high = np.where(np.isfinite(a), a-_smooth(a, lr), 0)
        rough = np.mean(np.minimum(np.nan_to_num(high/.13)**2, 4))
    F -= F.mean(axis=0)
    baseline = float(np.sum(F*F))
    # In total SSE units, not mean-square units. Baseline is an upper bound
    # on any improvement, even with unrestricted memberships.
    fee = .023*baseline + np.log1p(n)*(.065 + .42*rough)
    minimum = max(4, int(np.ceil(.40*np.sqrt(n))))
    if n < 2*minimum or baseline <= fee+1e-10:
        return np.zeros(n, int)
    tree = AgglomerativeClustering(n_clusters=None, distance_threshold=0., linkage='ward', connectivity=graph).fit(F).children_
    mass = np.ones(2*n-1, int)
    mu = np.zeros((2*n-1, F.shape[1]))
    mu[:n] = F
    sse = np.zeros(2*n-1)
    obj = np.full(2*n-1, np.inf)
    cut = np.zeros(2*n-1, bool)
    for t, (a, b) in enumerate(tree, n):
        m, k = mass[a], mass[b]
        mass[t] = m+k
        mu[t] = (m*mu[a]+k*mu[b])/(m+k)
        delta = mu[a]-mu[b]
        sse[t] = sse[a]+sse[b]+(m*k/(m+k))*np.dot(delta,delta)
        if m+k >= minimum:
            obj[t] = sse[t]+fee
            alt = obj[a]+obj[b]
            if sse[t]>fee and alt < obj[t]-1e-10:
                obj[t], cut[t] = alt, True
    ans = np.empty(n, int)
    todo = [(2*n-2, -1)]
    label = 0
    while todo:
        t, g = todo.pop()
        if t < n:
            ans[t] = g
        else:
            if not cut[t] and g<0:
                g = label
                label += 1
            a,b = tree[t-n]
            todo.extend([(int(a), g),(int(b), g)])
    return ans


def _profile(Y, ids, weights=None):
    X = Y[ids]
    ok = np.isfinite(X)
    ww = np.ones(len(ids)) if weights is None else np.asarray(weights, float)
    W = ww[:,None,None]*ok
    den = W.sum(axis=0)
    mu = np.divide((W*np.nan_to_num(X)).sum(axis=0), den, out=np.full(den.shape,np.nan), where=den>0)
    ss = (W*np.where(ok, X-mu, 0)**2).sum(axis=0)/np.maximum(den,1e-12)
    ne = den**2 / np.maximum((W**2).sum(axis=0), 1e-12)
    ne /= 1+.095*np.maximum(ne-1,0)**.68
    se = np.sqrt(np.maximum(ss,.13**2)/np.maximum(ne,1)+.024**2)
    se[den==0] = np.nan
    return mu,se


def _align(Y, sec, usable, donor, lr):
    # Only directly anchored sections receive a full bin-level correction.
    # Without anchors, shrink a bounded high-frequency technical offset.
    out = Y.copy()
    global_mean = _mean(Y[usable])
    q = np.flatnonzero(donor & usable)
    anchor = _profile(Y,q)[0] if len(q) else None
    for s in np.unique(sec[usable]):
        ix = np.flatnonzero(usable & (sec==s))
        d = ix[donor[ix]]
        local = _mean(Y[ix])
        delta = _center(local-global_mean)
        h = delta - _smooth(_smooth(delta,lr),lr)
        shift = .40*np.clip(np.nan_to_num(h),-.16,.16)*len(ix)/(len(ix)+16.)
        if len(d)>=2 and len(q)>len(d):
            dm,ds = _profile(Y,d)
            shrink = .11**2/(.11**2+ds**2)
            target = np.where(np.isfinite(dm-anchor), shrink*np.clip(_center(dm-anchor),-.40,.40), shift)
            shift = np.nan_to_num(target)
        out[ix] -= shift
    return out


def _track(a,b,lr):
    raw = _center(a[0]-b[0])
    err = np.hypot(a[1],b[1])
    # Error is not divided by sqrt(window size): overlapping RNA windows
    # are correlated and smoothing must not create independent replicates.
    d = _smooth(raw,lr)
    e = _smooth(err,lr)
    ok = np.isfinite(d).all(axis=0) & np.isfinite(e).all(axis=0)
    same = ok & (np.sign(d[0])==np.sign(d[1]))
    amp = np.where(same,np.min(np.abs(d),axis=0),0.)
    z = np.where(same,np.min(np.abs(d)/np.maximum(e,.036),axis=0),0.)
    return raw,d,e,ok,amp,z


def _evidence(a,b,chrom,lr):
    raw,d,e,ok,amp,z = _track(a,b,lr)
    sign = np.sign(d[0])
    active = ok & (amp>=.077) & (z>=1.25)
    # A chromosome is a conservative hold-out unit, even when it contains
    # multiple apparent runs. Count each run with diminishing returns.
    weights = []
    peaks, widths = [], []
    loci = np.zeros(len(chrom),bool)
    for c in np.unique(chrom[active]):
        ix = np.flatnonzero(chrom==c)
        hits = np.flatnonzero(active[ix])
        breaks = (np.diff(hits)>1) | (sign[ix[hits[1:]]]!=sign[ix[hits[:-1]]])
        cw = 0.
        for sl in np.split(hits,np.flatnonzero(breaks)+1):
            run = ix[sl]
            rr = raw[:,run]*sign[run]
            # Raw measurements must corroborate the run, not just smoothed overlap.
            nraw = int(np.min(np.sum(np.isfinite(rr)&(rr>.045),axis=1)))
            zp, ap = float(np.median(z[run])), float(np.median(amp[run]))
            if nraw < min(2,len(run)) or (len(run)==1 and (zp<2.25 or ap<.115)):
                continue
            val = min(zp,4.5)*min(1.65,.62+.27*nraw)*min(1.,ap/.11)
            cw += val
            if ap>=.145 and nraw>=3:
                peaks.append(zp)
                widths.append(nraw)
            loci[run] = True
        if cw>0:
            weights.append(min(cw,7.))
    score = float(sum(weights))
    off = score-max(weights,default=0.)
    # Discovery locates the differences; validation must have the same sign.
    jj = np.flatnonzero(ok)
    if len(jj):
        kk = jj[np.argsort(np.abs(d[0,jj]))[-max(1,min(len(jj),int(np.ceil(.23*len(jj))))):]]
        gap = float(np.mean(np.minimum(amp[kk],.45)))
    else:
        gap = 0.
    return dict(score=score, off=off, gap=gap, peak=max(peaks,default=0.), width=max(widths,default=0), loci=loci)


def _shape(a,b,lr):
    _,d,e,ok,amp,z = _track(a,b,lr)
    if ok.sum()<min(len(ok),3) or not ok.any():
        return np.inf,np.inf,0.
    dd,ee = d[:,ok],e[:,ok]
    # Upper-like distance includes uncertainty: failure to detect a difference
    # is not in itself enough to establish clone identity.
    residual = (dd[0]**2+dd[1]**2)/2
    unc = (ee[0]**2+ee[1]**2)/2
    support = float(np.mean(np.minimum(amp[ok],.28)))
    high = float(np.mean(np.sort(amp[ok])[-max(1,int(np.ceil(.20*ok.sum()))):]))
    return float(np.sqrt(np.mean(residual+.24*unc))),high,support


def _link(P,S,chrom,lr,policy,donor_profile=None):
    n = len(P)
    dist = np.full((n,n),np.inf)
    legal = np.zeros((n,n),bool)
    donor_gap = None if donor_profile is None else [_evidence(p,donor_profile,chrom,lr) for p in P]
    for i in range(n):
        for j in range(i):
            d,h,_ = _shape(P[i],P[j],lr)
            dist[i,j] = dist[j,i] = d
            if d>.145 or h>.135:
                continue
            e = _evidence(P[i],P[j],chrom,lr)
            if e['score']>=2.35 or e['gap']>.10:
                continue
            if donor_gap is not None:
                x,y = donor_gap[i],donor_gap[j]
                if (min(x['gap'],y['gap'])<.045 and max(x['score'],y['score'])>=3.8):
                    continue
            same = S[i]==S[j]
            legal[i,j] = legal[j,i] = d < (.106 if same else .127) and h < (.087 if same else .112)
    # A nearly identical shared background shift is insufficient if a
    # section contains an equally plausible but distinguishable counterpart.
    for i,j in zip(*np.where(np.tril(legal,-1))):
        if S[i]==S[j]:
            if policy=='conservative_links' and dist[i,j]>.078:
                legal[i,j] = legal[j,i] = False
            continue
        margin = .023 if policy=='conservative_links' else .010
        for a,b in ((i,j),(j,i)):
            alternatives = np.flatnonzero((S==S[b]) & (np.arange(n)!=b))
            for k in alternatives:
                if dist[a,k] <= dist[a,b]+margin and (dist[b,k]>.112 or not legal[b,k]):
                    legal[i,j] = legal[j,i] = False
                    break
    pools = {i:[i] for i in range(n)}
    owner = np.arange(n)
    edges = sorted((dist[i,j],i,j) for i,j in zip(*np.where(np.tril(legal,-1))))
    for d,i,j in edges:
        a,b = owner[i],owner[j]
        if a==b:
            continue
        A,B = pools[a],pools[b]
        if np.all(legal[np.ix_(A,B)]):
            A.extend(B)
            owner[B] = a
            del pools[b]
    return list(pools.values())


def _background(P, groups, Y, chrom, lr, guarded):
    n = len(P)
    if not n:
        return [], [], None
    # Each region votes at each locus. Square-root capped mass prevents the
    # largest region from defining the normal, and no edge prior is used.
    votes = np.sqrt([len(g) for g in groups])
    votes = np.minimum(votes,1.6*np.median(votes))
    per_bin = np.zeros((n,len(chrom)))
    total = np.zeros_like(per_bin)
    for i in range(n):
        for j in range(i):
            _,d,e,ok,amp,z = _track(P[i],P[j],lr)
            delta = np.nan_to_num(np.sqrt(np.mean(d*d,axis=0)))
            noise = np.nan_to_num(np.sqrt(np.mean(e*e,axis=0)))
            fit = np.exp(-.5*(delta/(.085 + .42*noise))**2)/(1+.55*noise)
            per_bin[i] += votes[j]*fit*ok
            per_bin[j] += votes[i]*fit*ok
            total[i] += votes[j]*ok
            total[j] += votes[i]*ok
    valid = total>0
    val = per_bin/np.maximum(total,1e-12)
    scores = (val*valid).sum(axis=1)/np.maximum(valid.sum(axis=1),1)
    scores *= np.minimum(1,valid.sum(axis=1)/max(1,.4*len(chrom)))
    order = np.argsort(-scores,kind='stable')
    best = int(order[0])
    stable = n>1 and scores[best]-scores[order[1]]>(.067 if guarded else .046)
    if stable:
        # A single region of the genome cannot by itself orient diploidy.
        challenger = int(order[1])
        advantage = np.where(valid[best]&valid[challenger],val[best]-val[challenger],0.)
        chrom_mass = [(advantage[chrom==c].sum(),c) for c in np.unique(chrom)]
        if chrom_mass:
            influential = max(chrom_mass,key=lambda x:x[0])[1]
            keep = chrom!=influential
            stable = keep.any() and np.mean(advantage[keep])>(.038 if guarded else .015)
    if stable or n==1:
        return [best], [best], P[best]
    plausible = [int(j) for j in order if scores[j]>=scores[best]-(.095 if guarded else .065)]
    ix = np.concatenate([groups[j] for j in plausible])
    wt = np.concatenate([np.full(len(groups[j]),votes[j]/len(groups[j])) for j in plausible])
    return [], plausible, _profile(Y,ix,wt)


def _discrete(Y, ix, ref_ix, a, b, ev, lr):
    # Spot-level separation along a direction defined by discovery RNA.
    raw,_,_,_,_,_ = _track(a,b,lr)
    q = ev['loci'] & np.isfinite(raw[0])
    if not q.any() or not len(ref_ix):
        return 0.
    direction = np.sign(raw[0,q])
    A = _mean(Y[ix,1,:][:,q]*direction,axis=1)
    B = _mean(Y[ref_ix,1,:][:,q]*direction,axis=1)
    A,B = A[np.isfinite(A)],B[np.isfinite(B)]
    if len(A)<4 or len(B)<4:
        return 0.
    v = .5*(np.var(A)+np.var(B))
    return float((np.median(A)-np.median(B))/np.sqrt(v+.035**2))


def partition(obs):
    policy = MEMBERSHIP_POLICY
    guarded = policy=='locus_guard'
    n = len(obs['spot_ids'])
    donor = np.asarray(obs['reference_mask'],bool).copy()
    public = donor.copy()
    fitted = np.zeros(n,bool)
    pl = np.full(n,-1,dtype=int)
    chrom = np.asarray(obs['bin_chromosomes'])
    lr = _neighbors(chrom)
    sec = np.unique(np.asarray(obs['section_ids']),return_inverse=True)[1]
    Y, usable = _rna(obs)
    Y = _align(Y,sec,usable,donor,lr)
    donor_ix = np.flatnonzero(usable&donor)
    donor_profile = _profile(Y,donor_ix) if len(donor_ix) else None
    xy = np.asarray(obs['coordinates'],float)
    spatial = np.asarray(obs['spatial_valid_mask'],bool) & np.isfinite(xy).all(axis=1)
    pieces, piece_sec = [], []
    for s in np.unique(sec):
        ix = np.flatnonzero((sec==s)&usable&~donor)
        if len(ix)<4 or not len(chrom):
            continue
        valid = ix[spatial[ix]]
        if len(valid)>=4:
            ix = valid
            coords = xy[ix]
        else:
            coords = None
        g = _cut(Y[ix],coords,lr)
        for k in np.unique(g):
            ids = ix[g==k]
            pl[ids] = len(pieces)
            pieces.append(ids)
            piece_sec.append(s)
    report_membership('proposed',pl.copy())
    P0 = [_profile(Y,ix) for ix in pieces]
    links = _link(P0,np.asarray(piece_sec),chrom,lr,policy,donor_profile)
    groups = [np.concatenate([pieces[j] for j in ids]) for ids in links]
    P = [_profile(Y,ix) for ix in groups]
    linked = np.full(n,-1,int)
    for j,ix in enumerate(groups):
        linked[ix] = j
    report_membership('linked',linked.copy())
    confirmed = np.full(n,-1,int)
    normal_ids, plausible = [], []
    base = donor_profile
    if donor.any():
        fitted[donor_ix] = True
    else:
        normal_ids, plausible, base = _background(P,groups,Y,chrom,lr,guarded)
        for j in plausible:
            fitted[groups[j]] = True
    if base is not None and len(P):
        ref_ix = np.flatnonzero(fitted)
        E = [_evidence(p,base,chrom,lr) for p in P]
        eligible = np.ones(len(P),bool)
        eligible[normal_ids] = False
        if not donor.any() and not normal_ids:
            # Regional policy integrates alternative background fits. Guarded
            # policy leaves a candidate unresolved if any plausible discrete
            # reference can explain it, rather than treating a mixture as normal.
            for j,p in enumerate(P):
                yes = []
                for k in plausible:
                    a = _evidence(p,P[k],chrom,lr)
                    yes.append(a['gap']>=.071 and a['score']>=1.45)
                eligible[j] = bool(yes) and np.mean(yes)>=(1. if guarded else .74)
        multi = np.array([e['score']>=4.1 and e['off']>=1.38 for e in E]) & eligible
        single = np.zeros(len(P),bool)
        if not guarded:
            for j,e in enumerate(E):
                if eligible[j] and e['peak']>=3.15 and e['width']>=3:
                    single[j] = _discrete(Y,groups[j],ref_ix,P[j],base,e,lr)>=1.35
        weak = np.array([e['score']>=1.35 and e['gap']>=.067 for e in E]) & eligible
        backed = np.zeros(len(P),bool)
        # Pool similarly directed regions only for the tissue-level test.
        # This does not alter their proposed memberships or assert identity.
        if not guarded:
            columns = [_track(p,base,lr)[1] for p in P]
            for i in np.flatnonzero(weak):
                bloc = [i]
                v = columns[i][0]
                for j in np.flatnonzero(weak):
                    if j==i:
                        continue
                    w = columns[j][0]
                    ok = np.isfinite(v)&np.isfinite(w)
                    denom = np.linalg.norm(v[ok])*np.linalg.norm(w[ok])
                    if denom>0 and np.dot(v[ok],w[ok])/denom>.55:
                        bloc.append(j)
                if len(bloc)>1:
                    pooled = _profile(Y,np.concatenate([groups[j] for j in bloc]))
                    t = _evidence(pooled,base,chrom,lr)
                    if t['score']>=4.5 and t['off']>=1.50:
                        backed[bloc] = True
        if guarded:
            candidates = list(np.flatnonzero(eligible & np.array([e['off']>=1.75 and e['score']>=4.7 for e in E])))
        elif multi.any() or backed.any():
            candidates = list(np.flatnonzero(multi | single | backed | (weak & np.array([e['gap']>=.10 and e['score']>=2.3 for e in E]))))
        else:
            candidates = list(np.flatnonzero(single))
        rank = sorted(candidates,key=lambda j:(E[j]['score'],len(groups[j])),reverse=True)
        kept = []
        for j in rank:
            attach = None
            reject = False
            for k in kept:
                sibling = _evidence(P[j],P[k],chrom,lr)
                distance, peak, _ = _shape(P[j],P[k],lr)
                overlap = bool(np.intersect1d(sec[groups[j]],sec[groups[k]]).size)
                if guarded:
                    distinct = sibling['off']>=1.35 and sibling['score']>=3.45
                elif not (multi.any() or backed.any()):
                    distinct = sibling['off']>=1.30 and sibling['score']>=3.35
                else:
                    distinct = sibling['score']>=2.25 or (sibling['gap']>=.085 and (multi[j] or backed[j]))
                if not distinct and (overlap or guarded or not (multi.any() or backed.any())):
                    # Only rejoin a same-section piece with affirmative
                    # profile compatibility; otherwise it remains unresolved.
                    if overlap and not guarded and distance<.113 and peak<.092:
                        attach = k
                    else:
                        reject = True
                        break
            if not reject:
                if attach is None:
                    kept.append(j)
                    confirmed[groups[j]] = j
                else:
                    confirmed[groups[j]] = attach
        if kept and not donor.any():
            for j in normal_ids:
                public[groups[j]] = True
    report_fitted_reference(fitted.copy())
    report_membership('confirmed',confirmed.copy())
    labels = confirmed.copy()
    labels[donor | public] = -1
    good = labels>=0
    labels[good] = np.unique(labels[good],return_inverse=True)[1]
    return labels, public

MEMBERSHIP_POLICY = 'conservative_links'
