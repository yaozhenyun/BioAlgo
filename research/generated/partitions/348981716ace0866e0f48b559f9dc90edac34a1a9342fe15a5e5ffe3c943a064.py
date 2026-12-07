import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from sklearn.cluster import ward_tree

MEMBERSHIP_POLICY = 'unmatched'


def report_membership(name, labels):
    pass


def report_fitted_reference(mask):
    pass


def _tracks(obs):
    Y = np.asarray(obs['counts'], dtype=float)
    M = np.asarray(obs['count_mask'], dtype=bool) & np.isfinite(Y) & (Y >= 0)
    Y = np.where(M, Y, 0.)
    n, g = Y.shape
    gb = np.asarray(obs['gene_to_bin'], dtype=int)
    bc = np.asarray(obs['bin_chromosomes'])
    good = ((gb >= 0) & (gb < len(bc)) &
            (np.sum(M, axis=0) >= max(3, .10*n)) &
            (np.sum(Y > 0, axis=0) >= max(2, .035*n)))
    if not np.any(good):
        return None, None, None, None
    # Correct library depth for the expression mass of the actually observed panel.
    mu = Y.sum(0) / np.maximum(M.sum(0), 1)
    expected = M.astype(float) @ mu
    exposure = Y.sum(1) / np.maximum(expected, 1e-10)
    typical = np.median(exposure[exposure > 0]) if np.any(exposure > 0) else 1.
    usable = (exposure > .035*typical) & (expected > .12*np.sum(mu))
    if not np.any(usable):
        return None, None, None, None
    scale = np.maximum(exposure/typical, .035)
    ix = np.flatnonzero(good)
    ix = ix[np.argsort(gb[ix], kind='stable')]
    bins, starts = np.unique(gb[ix], return_index=True)
    bybin = np.split(ix, starts[1:])
    _, chrom = np.unique(bc[bins], return_inverse=True)
    blocks, chroms, runs = [], [], []
    run = -1
    for c in np.unique(chrom):
        k = np.flatnonzero(chrom == c)
        # Do not smooth or scan across long gaps with no measured bins.
        bdiff = np.diff(bins[k])
        typical_gap = np.median(bdiff) if len(bdiff) else 1.
        gaps = np.flatnonzero(bdiff > max(6, 4*typical_gap)) + 1
        for stretch in np.split(k, gaps):
            run += 1
            pending, total = [], 0
            local = []
            for j in stretch:
                genes = bybin[j]
                if total >= 9 and total + len(genes) > 37:
                    local.append(np.concatenate(pending))
                    pending, total = [], 0
                pending.append(genes)
                total += len(genes)
                if total >= 19:
                    local.append(np.concatenate(pending))
                    pending, total = [], 0
            if total >= 6:
                local.append(np.concatenate(pending))
            elif total and local:
                local[-1] = np.concatenate([local[-1]] + pending)
            for genes in local:
                blocks.append(genes)
                chroms.append(c)
                runs.append(run)
    if len(blocks) < 2:
        return None, None, None, None
    T = np.full((n, 2, len(blocks)), np.nan)
    for b, genes in enumerate(blocks):
        ok = M[:, genes] & usable[:, None]
        yy = Y[:, genes] / scale[:, None]
        z = np.log1p(yy)
        m = np.maximum(ok.sum(0), 1)
        center = (z*ok).sum(0)/m
        # Approximate log-dose units without giving rare genes enormous weight.
        response = np.clip(((yy/(1.+yy))*ok).sum(0)/m, .25, 1.)
        z = (z-center)/response
        rms = np.sqrt((z*z*ok).sum(0)/m)
        z = np.clip(z, -np.maximum(1., 3*rms), np.maximum(1., 3*rms))
        w = np.sqrt(response)/np.maximum(.6, rms)**.55
        order = np.argsort(w, kind='stable')
        for half in range(2):
            j = order[half::2]
            ww = ok[:, j]*w[j]
            den = ww.sum(1)
            vals = (ww*z[:, j]).sum(1)/np.maximum(den, 1e-12)
            keep = den >= .35*w[j].sum()
            T[keep, half, b] = vals[keep]
    covered = np.sum(np.isfinite(T).all(axis=1), axis=1)
    usable &= covered >= max(2, int(np.ceil(.45*len(blocks))))
    # Use one common compositional offset for both tracks, not a separate offset
    # which could manufacture agreement. With a tiny panel there is no robust offset.
    if len(blocks) >= 5:
        for i in np.flatnonzero(usable):
            a = T[i].mean(0)
            a = a[np.isfinite(a)]
            if len(a):
                T[i] -= np.median(a)
    return T, np.asarray(chroms), np.asarray(runs), usable


def _mean(A):
    ok = np.isfinite(A)
    return np.where(ok, A, 0.).sum(0)/np.maximum(ok.sum(0), 1)


def _gen_smooth(x, runs, passes):
    y = x.copy()
    for _ in range(passes):
        z = y.copy()
        den = np.ones(len(runs))
        same = runs[1:] == runs[:-1]
        v = .55*same
        z[..., 1:] += v*y[..., :-1]
        z[..., :-1] += v*y[..., 1:]
        den[1:] += v
        den[:-1] += v
        y = z/den
    return y


def _adjust_sections(T, section, usable, donor, runs):
    # Anchored sections use donor differences. In unanchored sections only
    # a shrunken high-frequency nuisance is removed, not a broad CNA offset.
    T = T.copy()
    overall = _mean(T[usable])
    anchor = _mean(T[donor]) if donor.any() else overall
    for s in np.unique(section[usable]):
        ids = section == s
        ref = ids & donor
        if ref.any() and np.any(donor & ~ids):
            delta = _mean(T[ref]) - anchor
            nn = np.sum(np.isfinite(T[ref]), axis=0)
            offset = delta*nn/(nn+5.)
        elif ref.any():
            offset = 0.
        else:
            delta = _mean(T[ids & usable])-overall
            shared = delta.mean(0)
            offset = .55*(shared-_gen_smooth(shared, runs, 3))
        T[ids] -= offset
    return T


def _neighbors(xy, k=9):
    n = len(xy)
    if n < 2:
        return np.empty(0, int), np.empty(0, int), np.empty(0)
    dist, idx = cKDTree(xy).query(xy, k=min(n, k+1))
    r = np.repeat(np.arange(n), dist.shape[1])
    c = idx.ravel()
    d = dist.ravel()
    # Symmetrize the scale test rather than bridging arbitrarily large gaps.
    local = np.maximum(dist[:, min(3, dist.shape[1]-1)], 1e-9)
    take = (r != c) & (d <= 2.9*np.maximum(local[r], local[c]))
    return r[take], c[take], d[take]/np.maximum(local[r[take]], local[c[take]])


def _ward_cut(F, G):
    n = len(F)
    lower = max(5, int(np.log(max(n, 2)))+2)
    L0 = np.sum((F-F.mean(0))**2)
    if n < 2*lower or L0 < 1e-10:
        return [np.arange(n)]
    if G is not None:
        r, c = G.nonzero()
        local = np.median(np.sum((F[r]-F[c])**2, axis=1))/2 if len(r) else 0.
    else:
        # A typical short feature-space distance, not an all-pairs matrix.
        dd = cKDTree(F).query(F, k=min(5, n))[0]
        local = np.median(dd[:, -1]**2)/2
    # Sum-of-squares units. L0 is also an upper bound on ALL possible
    # improvement; if a second group cannot pay, no tree search is needed.
    cost = max(.033*L0, (1.4+.65*np.log(n))*local, 1e-10)
    if cost >= L0:
        return [np.arange(n)]
    children, _, _, _, distances = ward_tree(F, connectivity=G, return_distance=True)
    m = 2*n-1
    size = np.ones(m, int)
    loss = np.zeros(m)
    best = np.full(m, cost)
    split = np.zeros(m, bool)
    for j, (a, b) in enumerate(children, n):
        size[j] = size[a]+size[b]
        loss[j] = loss[a]+loss[b]+.5*distances[j-n]**2
        best[j] = loss[j]+cost
        if min(size[a], size[b]) >= lower and best[a]+best[b] < best[j]:
            best[j] = best[a]+best[b]
            split[j] = True
    out, todo = [], [m-1]
    while todo:
        j = todo.pop()
        if split[j]:
            todo.extend(children[j-n])
        else:
            leaves, walk = [], [j]
            while walk:
                u = walk.pop()
                if u < n:
                    leaves.append(u)
                else:
                    walk.extend(children[u-n])
            out.append(np.asarray(sorted(leaves)))
    return out


def _features(T, runs, xy=None):
    n, _, b = T.shape
    center = _mean(T)
    ab = np.where(np.isfinite(T), T, center)
    x = ab.mean(1)
    noise = .5*np.median((ab[:, 0]-ab[:, 1])**2, axis=0)
    # Each family of columns has its own distance budget. In particular the
    # genomic block cannot get b times the weight of a coordinate column.
    x = _gen_smooth(x, runs, 1)
    if xy is not None:
        r, c, d = _neighbors(xy)
        A = sparse.csr_matrix((np.ones(len(r)), (r, c)), shape=(n, n))
        G = A.maximum(A.T)
        if len(r):
            md = np.mean((x[r]-x[c])**2, axis=1)
            base = max(np.median(md), .006)
            w = np.exp(-.6*d*d)/(1.+md/(2.5*base))
            W = sparse.csr_matrix((w, (r, c)), shape=(n, n))
            W = W + sparse.eye(n)*1.3
            W = sparse.diags(1./np.asarray(W.sum(1)).ravel()) @ W
            x1 = .30*x+.70*(W@x)
            x2 = _gen_smooth(.25*x1+.75*(W@x1), runs, 3)
        else:
            x1, x2 = x, _gen_smooth(x, runs, 3)
    else:
        G = None
        x1, x2 = x, _gen_smooth(x, runs, 3)
    floor = np.maximum(.040**2, .18*noise)
    def block(Z, weight):
        Z = Z-Z.mean(0)
        v = np.mean(Z**2, axis=0)
        Z = Z / np.sqrt(v+floor)
        return Z*np.sqrt(weight/(b+1e-12))
    F = [block(x1, .59), block(x2, .41)]
    if xy is not None:
        P = xy-np.median(xy, axis=0)
        sd = np.std(P, axis=0)
        P = np.clip(P/np.maximum(sd, max(1e-12, .20*sd.max())), -3.5, 3.5)
        P -= P.mean(0)
        F.append(P*np.sqrt(.24/2.))
    return np.column_stack(F), G


def _propose(T, runs, position, spatial, section, active):
    out = np.full(len(T), -1, int)
    groups = []
    for s in np.unique(section[active]):
        for loc in (True, False):
            ids = np.flatnonzero(active & (section == s) & (spatial == loc))
            if not len(ids):
                continue
            F, G = _features(T[ids], runs, position[ids] if loc else None)
            if G is None:
                sub = np.zeros(len(ids), int)
            else:
                _, sub = connected_components(G, directed=False)
            # Isolated units at the graph scale are unresolved, not private clones.
            for j in np.unique(sub):
                k = np.flatnonzero(sub == j)
                if len(k) < 5:
                    continue
                local = G[k][:, k] if G is not None else None
                for p in _ward_cut(F[k], local):
                    q = ids[k[p]]
                    out[q] = len(groups)
                    groups.append(q)
    return out, groups


def _profile(T, ids):
    X = T[ids]
    ok = np.isfinite(X)
    nn = ok.sum(0)
    mu = _mean(X)
    var = np.where(ok, (X-mu)**2, 0.).sum(0)/np.maximum(nn-1, 1)
    # Conservative effective sample size for spatially correlated spots.
    eff = np.maximum(1., np.minimum(nn**.72, 100.))
    se = (np.maximum(var, .075**2)+.06**2)/eff + .022**2
    se = np.where(nn == 0, .7**2, se)
    return mu, se


def _windows(chrom, runs):
    starts, ends, cc = [], [], []
    for r in np.unique(runs):
        ids = np.flatnonzero(runs == r)
        for w in sorted(set([1, len(ids)] + [w for w in (2, 3, 5, 8, 13) if w < len(ids)])):
            offsets = set(range(0, len(ids)-w+1, max(1, w//2))) | {len(ids)-w}
            for i in sorted(offsets):
                starts.append(ids[i]); ends.append(ids[i]+w); cc.append(chrom[ids[i]])
    return np.asarray(starts), np.asarray(ends), np.asarray(cc)


def _contr(P, Q, windows, tech=0.):
    l, h, chrom = windows
    w = h-l
    D = P[0]-Q[0]
    V = P[1]+Q[1]
    def interval(a):
        c = np.cumsum(np.pad(a, ((0, 0), (1, 0))), axis=1)
        return (c[:, h]-c[:, l])/w
    d = interval(D)
    se = np.sqrt(np.maximum(0., interval(V))*(.46+.54/w) + tech**2)
    z = np.abs(d)/se
    same = (d[0]*d[1] > 0)
    signed = d.mean(0)
    amp = np.abs(signed)
    minz = np.min(z, axis=0)
    stat = np.where(same, .60*minz+.40*z.mean(0), 0.)
    pos = interval(((D[0] > .025) & (D[1] > .025))[None, :])[0]
    neg = interval(((D[0] < -.025) & (D[1] < -.025))[None, :])[0]
    concord = np.where(signed >= 0, pos, neg)
    good = (same & (concord >= .55) & (minz >= 1.45) &
            (stat >= np.where(w == 1, 2.75, 2.25)) &
            (amp >= np.where(w == 1, .115, .078)))
    peak = good & (stat >= 3.1) & (amp >= .105)
    loose = same & (minz >= .9) & (stat >= 1.35) & (amp >= .051) & (concord >= .50)
    strength = np.where(good, np.minimum(stat, 8)*np.minimum(amp, .7)*np.sqrt(np.minimum(w, 5)), 0.)
    lead = int(np.argmax(strength))
    if not good[lead]:
        lead = int(np.argmax(np.where(loose, stat*amp, 0.)))
    outside = chrom != chrom[lead]
    hits = len(np.unique(chrom[good]))
    independently_broad = np.any(good & (w >= 2)) or hits >= 3
    multi = bool(np.any(peak) and np.any(good & outside) and independently_broad)
    isolated = (peak & (w >= 2) & (concord >= .70) & (minz >= 2.) &
                (stat >= 3.65) & (amp >= .145))
    rms = np.sqrt(np.mean(np.minimum(D.mean(0)**2, 1.)))
    rep = np.max(np.where(loose, amp, 0.))
    return dict(good=good, peak=peak, loose=loose, signed=signed, strength=strength,
                amp=amp, lead=lead, multi=multi, isolated=isolated, hits=hits,
                rms=float(rms), rep=float(rep), stat=stat)


def _tissue_edges(position, spatial, section, usable):
    R, C = [], []
    for s in np.unique(section[usable & spatial]):
        ids = np.flatnonzero(usable & spatial & (section == s))
        r, c, d = _neighbors(position[ids], k=7)
        take = d <= 1.75
        R.extend(ids[r[take]])
        C.extend(ids[c[take]])
    r, c = np.asarray(R, int), np.asarray(C, int)
    if not len(r):
        return r, c
    e = np.unique(np.column_stack([np.minimum(r, c), np.maximum(r, c)]), axis=0)
    return e[:, 0], e[:, 1]


def _assemble(T, groups, labels, section, donor, edge, windows):
    k = len(groups)
    if k <= 1:
        return groups
    sec = np.asarray([section[q[0]] for q in groups])
    anchored = set(section[donor].tolist())
    profiles = [_profile(T, q) for q in groups]
    r, c = edge
    adj = np.zeros((k, k), int)
    ok = (labels[r] >= 0) & (labels[c] >= 0) & (labels[r] != labels[c])
    np.add.at(adj, (labels[r[ok]], labels[c[ok]]), 1)
    adj += adj.T.copy()
    compat = np.eye(k, dtype=bool)
    distance = np.full((k, k), np.inf)
    direct = np.zeros((k, k), bool)
    for i in range(k):
        for j in range(i):
            cross = sec[i] != sec[j]
            tech = 0. if not cross else (.025 if sec[i] in anchored and sec[j] in anchored else .047)
            E = _contr(profiles[i], profiles[j], windows, tech)
            d = E['rms']+.28*E['rep']
            distance[i, j] = distance[j, i] = d
            # A weak but repeated sibling contrast vetoes a join even if the
            # shared tumour-versus-normal profile is large.
            unlike = np.any(E['good']) or (E['rep'] > (.145 if cross else .112))
            similar = not unlike and d < (.125 if cross else .090)
            compat[i, j] = compat[j, i] = similar
            direct[i, j] = direct[j, i] = similar and (cross or adj[i, j] >= 3)
    candidates = []
    for i in range(k):
        for j in range(i):
            if not direct[i, j]:
                continue
            d = distance[i, j]
            if sec[i] != sec[j]:
                a = (sec == sec[j]) & (np.arange(k) != j)
                b = (sec == sec[i]) & (np.arange(k) != i)
                runner = min(np.min(distance[i, a], initial=np.inf),
                             np.min(distance[j, b], initial=np.inf))
                if MEMBERSHIP_POLICY == 'unmatched':
                    if d > .090 or d+.023 >= runner:
                        continue
                elif d > runner+.010 or (d > .078 and d+.010 >= runner):
                    continue
            elif MEMBERSHIP_POLICY == 'unmatched':
                continue
            candidates.append((d+(0.008 if sec[i] == sec[j] else 0.), i, j))
    owner = np.arange(k)
    members = {i: [i] for i in range(k)}
    for _, i, j in sorted(candidates):
        a, b = owner[i], owner[j]
        if a == b:
            continue
        A, B = members[a], members[b]
        if not np.all(compat[np.ix_(A, B)]):
            continue
        # The strict policy permits several pieces only when complete-link
        # compatibility actually supports them; no assignment is compulsory.
        if MEMBERSHIP_POLICY == 'unmatched':
            if any(sec[u] == sec[v] and (adj[u, v] < 3 or distance[u, v] > .055)
                   for u in A for v in B):
                continue
        members[a] = A+B
        owner[B] = a
        del members[b]
    return [np.sort(np.concatenate([groups[j] for j in js])) for js in members.values()]


def _step(T, who, ref, E, windows, edges):
    # For an isolated event, ask whether geographically adjacent populations
    # retain the contrast, rather than just comparing distant interiors.
    r, c = edges
    a = who[r] & ref[c]
    b = ref[r] & who[c]
    x = np.unique(np.r_[r[a], c[b]])
    y = np.unique(np.r_[c[a], r[b]])
    if min(len(x), len(y)) < 5:
        return False
    X, Y = _profile(T, x), _profile(T, y)
    l, h, _ = windows
    for j in np.flatnonzero(E['isolated']):
        sl = slice(l[j], h[j]); w = h[j]-l[j]
        delta = (X[0][:, sl]-Y[0][:, sl]).mean(1)*np.sign(E['signed'][j])
        se = np.sqrt((X[1][:, sl]+Y[1][:, sl]).mean(1)*(.46+.54/w))
        if (np.mean(delta) >= .66*E['amp'][j] and np.min(delta) >= .075
                and np.min(delta/se) >= 1.35):
            return True
    return False


def _labels(groups, n):
    out = np.full(n, -1, dtype=int)
    for i, g in enumerate(groups):
        out[g] = i
    return out


def _decide(T, groups, L, profile, section, donor, windows, edges):
    n, k = len(T), len(groups)
    _, _, chrw = windows
    ssets = [set(section[q].tolist()) for q in groups]
    if donor.any():
        hypotheses = [donor.copy()]
    else:
        # Pool only mutually quiet regions. All resulting anchor hypotheses,
        # including distinct anchors in different sections, remain competitors.
        near = np.eye(k, dtype=bool)
        dist = np.zeros((k, k))
        for i in range(k):
            for j in range(i):
                tech = .041 if not (ssets[i] & ssets[j]) else 0.
                E = _contr(profile[i], profile[j], windows, tech)
                dist[i, j] = dist[j, i] = E['rms']+.35*E['rep']
                near[i, j] = near[j, i] = (dist[i, j] < .064 and not np.any(E['good']))
        hyp = set()
        for i in range(k):
            js = [i]
            for j in np.argsort(dist[i], kind='stable'):
                if j != i and np.all(near[j, js]):
                    js.append(j)
            hyp.add(tuple(sorted(js)))
        hypotheses = [np.isin(L, js) for js in sorted(hyp)]
    if not hypotheses:
        return np.zeros(k, bool), donor.copy(), donor.copy()
    records = []
    for ref in hypotheses:
        P = _profile(T, np.flatnonzero(ref))
        sr = set(section[ref].tolist())
        normal = np.asarray([np.all(ref[q]) for q in groups], bool)
        ev = [None]*k
        strong = np.zeros(k, bool)
        single = np.zeros(k, bool)
        for i in np.flatnonzero(~normal):
            tech = .043 if not (sr & ssets[i]) else 0.
            E = _contr(profile[i], P, windows, tech)
            ev[i] = E
            if E['multi']:
                strong[i] = True
            elif np.any(E['isolated']) and _step(T, L == i, ref, E, windows, edges):
                single[i] = True
        # A singleton chromosomal event can establish a tumour. It cannot, by
        # itself, validate several pieces of the same expression program.
        kept_one = []
        order = sorted(np.flatnonzero(single), key=lambda i: -np.max(ev[i]['strength']))
        for i in order:
            E = ev[i]
            lead_chr = chrw[E['lead']]
            conflict = False
            for j in list(np.flatnonzero(strong)) + kept_one:
                F = ev[j]
                shared = E['isolated'] & F['loose'] & (E['signed']*F['signed'] > 0)
                if not np.any(shared):
                    continue
                D = _contr(profile[i], profile[j], windows, .043 if not (ssets[i] & ssets[j]) else 0.)
                if not np.any(D['good'] & (chrw != lead_chr)):
                    conflict = True
                    break
            if not conflict:
                kept_one.append(i)
        admit = strong.copy()
        admit[kept_one] = True
        for i in np.flatnonzero(~normal & ~admit):
            E = ev[i]
            for j in np.flatnonzero(strong):
                F = ev[j]
                # Tissue/territory evidence can validate a population whose
                # sibling-specific contrast is weak. Its own members must
                # still reproduce the tumour signal outside the lead locus.
                repeat = E['loose'] & F['good'] & (E['signed']*F['signed'] > 0)
                if (np.any(repeat & E['good']) and
                        len(np.unique(chrw[repeat])) >= 2 and
                        np.any(repeat & (chrw != chrw[F['lead']]))):
                    admit[i] = True
                    break
        if donor.any():
            return admit, ref.copy(), donor.copy()
        # Compare the observed topology of genomic shifts, not region size
        # or distance to the edge. A replicated trunk outside its main locus
        # can orient a reference. Symmetric reciprocal contrasts cannot.
        others = [ev[i] for i in np.flatnonzero(admit)]
        shared_score = 0.
        if len(others) > 1:
            S = np.array([e['good']*np.sign(e['signed']) for e in others])
            p = np.maximum((S > 0).sum(0), (S < 0).sum(0))
            p = np.where(p >= 2, p/len(others), 0.)
            peaks = sorted([np.max(p[chrw == c]) for c in np.unique(chrw)], reverse=True)
            shared_score = .22*peaks[0] + (.80*peaks[1] if len(peaks) > 1 else 0.)
        burden = [min(e['hits'], 4) for e in others]
        diffuse = np.mean(burden) if burden else 0.
        # Evidence for unmarked background and evidence for null tissue are
        # different: having an anchor with no admissible alternative is null.
        score = (.63*bool(np.any(admit)) + .23*min(2, np.sum(strong)) +
                 .12*bool(kept_one) + shared_score - .045*diffuse)
        records.append((score, admit, ref))
    scores = np.asarray([r[0] for r in records])
    top = np.max(scores)
    if MEMBERSHIP_POLICY == 'averaged':
        # No synthetic discrete reference: each mask below was actually
        # fitted, and supports are combined as uncertainty-weighted votes.
        selected = np.flatnonzero(scores >= top-.62)
        w = np.exp((scores[selected]-top)/.22)
        w /= w.sum()
        vote = np.sum(np.asarray([records[i][1] for i in selected])*w[:, None], axis=0)
        admit = vote >= .68
    else:
        selected = np.flatnonzero(scores >= top-.19)
        admit = np.all([records[i][1] for i in selected], axis=0)
    fitted = np.any([records[i][2] for i in selected], axis=0)
    public = np.all([records[i][2] for i in selected], axis=0)
    if not np.any(admit) and top <= 0.:
        public[:] = False
    return admit, fitted, public


def partition(obs):
    n = len(obs['spot_ids'])
    original_donor = np.asarray(obs['reference_mask'], dtype=bool).copy()
    empty = np.full(n, -1, dtype=int)
    if n < 5 or np.asarray(obs['counts']).shape[1] == 0:
        report_membership('proposed', empty.copy())
        report_membership('linked', empty.copy())
        report_fitted_reference(np.zeros(n, bool))
        report_membership('confirmed', empty.copy())
        return empty, original_donor
    T, chrom, runs, usable = _tracks(obs)
    if T is None:
        report_membership('proposed', empty.copy())
        report_membership('linked', empty.copy())
        report_fitted_reference(np.zeros(n, bool))
        report_membership('confirmed', empty.copy())
        return empty, original_donor
    _, section = np.unique(np.asarray(obs['section_ids']), return_inverse=True)
    xy = np.asarray(obs['coordinates'], dtype=float)
    spatial = np.asarray(obs['spatial_valid_mask'], bool) & np.isfinite(xy).all(axis=1)
    donor = original_donor & usable
    T = _adjust_sections(T, section, usable, donor, runs)
    proposal, parts = _propose(T, runs, xy, spatial, section, usable & ~original_donor)
    report_membership('proposed', proposal.copy())
    edges = _tissue_edges(xy, spatial, section, usable)
    windows = _windows(chrom, runs)
    groups = _assemble(T, parts, proposal, section, donor, edges, windows)
    linked = _labels(groups, n)
    report_membership('linked', linked.copy())
    profiles = [_profile(T, q) for q in groups]
    admit, fitted, normal = _decide(T, groups, linked, profiles, section, donor, windows, edges)
    if np.any(original_donor):
        normal = original_donor.copy()
    # This is the union of actual fitted anchor supports when several
    # hypotheses were used. It is not a statement that their union is normal.
    fitted = fitted | donor
    report_fitted_reference(fitted.copy())
    labels = _labels([g for i, g in enumerate(groups) if admit[i]], n)
    report_membership('confirmed', labels.copy())
    labels[normal | original_donor] = -1
    return labels, normal.astype(bool)
