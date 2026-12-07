import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from sklearn.cluster import AgglomerativeClustering
from sklearn.neighbors import NearestNeighbors

MEMBERSHIP_POLICY = 'reference_core'


def report_membership(name, labels):
    pass


def report_fitted_reference(mask):
    pass


def _mean(x, axis=0):
    ok = np.isfinite(x)
    return np.sum(np.where(ok, x, 0.), axis=axis) / np.maximum(ok.sum(axis=axis), 1)


def _center(d, ok):
    return np.where(ok, d - (np.median(d[ok]) if ok.any() else 0.), 0.)


def _expression(obs, b):
    x = np.asarray(obs['counts'], dtype=float)
    valid = np.asarray(obs['count_mask'], bool) & np.isfinite(x) & (x >= 0)
    x = np.where(valid, x, 0.)
    n = len(x)
    covered = valid.sum(1)
    total = x.sum(1) / np.maximum(covered, 1)
    use = (total > 0) & (covered >= max(1, .15 * np.median(covered[covered > 0]) if covered.any() else 1))
    if b == 0 or not use.any():
        return None
    g = np.asarray(obs['gene_to_bin'], int)
    active = np.flatnonzero((g >= 0) & (g < b) & ((x[use] > 0).sum(0) >= np.maximum(1, .055 * valid[use].sum(0))))
    if not len(active):
        return None
    size = np.clip(total / np.median(total[use]), .025, 40.)
    z = np.log1p(x[:, active] / size[:, None])
    v = valid[:, active] & use[:, None]
    z -= _mean(np.where(v, z, np.nan))
    z = np.where(v, np.clip(z, -3., 3.), 0.)
    bins = g[active]
    order = np.argsort(bins, kind='stable')
    bs = bins[order]
    begin = np.maximum.accumulate(np.where(np.r_[True, bs[1:] != bs[:-1]], np.arange(len(bs)), 0))
    half = np.zeros(len(bins), int)
    half[order] = (np.arange(len(bs)) - begin + bs) % 2

    def pool(sel):
        ii = np.flatnonzero(sel)
        w = sparse.csr_matrix((np.ones(len(ii)), (bins[ii], ii)), shape=(b, len(bins)))
        den = (w @ v.T.astype(float)).T
        val = (w @ z.T).T
        expectation = np.asarray(w.sum(1)).ravel()
        ok = den >= np.maximum(1., .30 * expectation)
        return np.where(ok, val / np.maximum(1., den), np.nan)

    q, a, c = pool(np.ones(len(bins), bool)), pool(half == 0), pool(half == 1)
    use &= np.isfinite(q).sum(1) >= max(1, .30 * np.count_nonzero(np.bincount(bins, minlength=b)))
    vq = np.isfinite(q) & use[:, None]
    shift = np.array([np.median(row[ok]) if ok.any() else 0. for row, ok in zip(q, vq)])
    return tuple(np.where(use[:, None], p - shift[:, None], np.nan) for p in (q, a, c)) + (use,)


def _genome(chrom, observed):
    b = len(chrom)
    runs = []
    tiles, tile_chr = [], []
    for h in np.unique(chrom):
        full = np.flatnonzero(chrom == h)
        good = np.flatnonzero(observed[full])
        if not len(good):
            continue
        for part in np.split(good, np.flatnonzero(np.diff(good) > 1) + 1):
            r = full[part]
            runs.append(r)
            sets = {tuple(r)}
            for width in sorted({2, 4, 8, max(2, len(r) // 2)}):
                if width >= len(r):
                    continue
                step = max(1, width // 2)
                for start in list(range(0, len(r) - width + 1, step)) + [len(r) - width]:
                    sets.add(tuple(r[start:start + width]))
            for t in sorted(sets):
                tiles.append(t)
                tile_chr.append(h)

    def neighborhoods(radius):
        ii, jj, vals = [], [], []
        for run in runs:
            for k, j in enumerate(run):
                p = np.arange(max(0, k - radius), min(len(run), k + radius + 1))
                ii.extend([j] * len(p))
                jj.extend(run[p])
                vals.extend(1. - np.abs(p-k) / (radius + 1.))
        return sparse.csr_matrix((vals, (ii, jj)), shape=(b, b))

    lengths = np.asarray([len(t) for t in tiles], float)
    flat = np.asarray([j for t in tiles for j in t], int)
    w = sparse.csr_matrix((np.repeat(1. / lengths, lengths.astype(int)), (np.repeat(np.arange(len(tiles)), lengths.astype(int)), flat)), shape=(len(tiles), b))
    return neighborhoods(1), neighborhoods(4), w, np.asarray(tile_chr, int), lengths


def _smooth(w, q, *, axis):
    # Put the axis indexed by the kernel on the left of the data matrix.
    # Axis 0 is spatial; axis 1 is genomic. Never infer it from shape.
    x = q if axis == 0 else q.T
    ok = np.isfinite(x)
    num = w @ np.where(ok, x, 0.)
    den = w @ ok.astype(float)
    out = np.where(den > 0, num / np.maximum(den, 1.e-12), np.nan)
    return out if axis == 0 else out.T


def _block(q, standardize):
    z = np.where(np.isfinite(q), q - _mean(q), 0.)
    if standardize and z.shape[1]:
        sd = np.sqrt(np.mean(z*z, axis=0))
        z = np.clip(z / np.maximum(sd, max(.015, np.quantile(sd, .55))), -4., 4.)
        z -= z.mean(0)
    e = np.mean(np.sum(z*z, axis=1))
    return z / np.sqrt(e) if e > 1.e-14 else np.zeros_like(z)


def _ward_cut(f, graph, reliability):
    n = len(f)
    minimum = max(4, min(32, int(np.ceil(.038*n))))
    one = np.zeros(n, int)
    baseline = float(np.sum((f - f.mean(0))**2))
    # Ward merge increments and this complexity cost are both sums of squared distances.
    # No cut can save more than the full one-population fitting error.
    cost = baseline * (.066 + .061*(1.-reliability)) + .018 * np.log1p(n)
    if n < 2*minimum or baseline <= cost or baseline < 1.e-12:
        return one
    model = AgglomerativeClustering(n_clusters=None, distance_threshold=0., linkage='ward', connectivity=graph, compute_distances=True).fit(f)
    sizes = np.ones(2*n-1, int)
    small = n
    err = 0.
    best, step = baseline, n-1
    for t, ((u, v), dist) in enumerate(zip(model.children_, model.distances_)):
        k = n-1-t
        sizes[n+t] = sizes[u] + sizes[v]
        small += int(sizes[n+t] < minimum) - int(sizes[u] < minimum) - int(sizes[v] < minimum)
        err += .5*dist*dist
        if not small and k > 1 and (k-1)*cost < baseline:
            objective = err + (k-1)*cost
            if objective < best - 1.e-9:
                best, step = objective, t+1
    if step == n-1:
        return one
    parent = np.arange(2*n-1)
    for t, (u, v) in enumerate(model.children_[:step]):
        parent[u] = parent[v] = n+t
    for k in range(n+step-1, -1, -1):
        parent[k] = parent[parent[k]]
    return np.unique(parent[:n], return_inverse=True)[1]


def _propose(q, xy, section, usable, g1, g4):
    regions, sections, edges = [], [], []
    for h in np.unique(section[usable]):
        ii = np.flatnonzero(usable & (section == h))
        n = len(ii)
        if n < 2:
            regions.append(ii)
            sections.append(h)
            continue
        p = xy[ii]
        k = min(n, max(5, min(14, int(np.sqrt(n))+1)))
        d, j = NearestNeighbors(n_neighbors=k, algorithm='kd_tree').fit(p).kneighbors(p)
        radii = np.maximum(d[:, -1], 1.e-12)
        wt = np.exp(-2. * (d / radii[:, None])**2)
        graph = sparse.csr_matrix((wt.ravel(), (np.repeat(np.arange(n), k), j.ravel())), shape=(n,n))
        graph = graph.maximum(graph.T)
        nn, cc = connected_components(graph, directed=False)
        spatial = _smooth(graph, q[ii], axis=0)
        s1 = _smooth(g1, spatial, axis=1)
        s4 = _smooth(g4, _smooth(graph, spatial, axis=0), axis=1)
        edges.append((ii[np.repeat(np.arange(n), k)], ii[j.ravel()]))
        for component in range(nn):
            loc = np.flatnonzero(cc == component)
            raw = q[ii[loc]]
            r1, r4 = s1[loc], s4[loc]
            raw_e = np.mean(np.where(np.isfinite(raw), raw-_mean(raw), 0.)**2)
            smooth_e = np.mean(np.where(np.isfinite(r1), r1-_mean(r1), 0.)**2)
            rel = float(np.clip((smooth_e / max(1.e-10, raw_e) - .055) / .34, 0., 1.))
            # Each block has unit total mean squared radius BEFORE weighting.
            # A two-column coordinate block thus has the specified distance budget.
            f = np.column_stack((np.sqrt(.30)*_block(p[loc], False),
                                 np.sqrt(.62*(.12+.88*rel))*_block(r1, True),
                                 np.sqrt(.38*(.12+.88*rel))*_block(r4, True)))
            lab = _ward_cut(f, graph[loc][:,loc], rel)
            for u in np.unique(lab):
                regions.append(ii[loc[lab == u]])
                sections.append(h)
    return regions, np.asarray(sections), edges


def _profile(rows, q, a, b, noise):
    data = q[rows]
    n = np.isfinite(data).sum(0)
    m = _mean(data)
    v = _mean((data-m)**2)
    se = np.sqrt(np.maximum(v, (.60*noise)**2) / np.minimum(180., np.maximum(1., .67*n)))
    ans = [np.where(n > 0, m, np.nan)]
    for x in (a[rows], b[rows]):
        valid = np.isfinite(x).sum(0) >= max(1, .21 * len(rows))
        ans.append(np.where(valid, _mean(x), np.nan))
    ans.append(np.where(n > 0, se, np.nan))
    return np.asarray(ans)


def _contrast(p, ref):
    ok = np.isfinite(p[0]) & np.isfinite(ref[0])
    d = _center(p[0]-ref[0], ok)
    se = np.where(ok, np.hypot(p[3], ref[3]), 0.)
    halves = []
    for k in (1,2):
        hk = ok & np.isfinite(p[k]) & np.isfinite(ref[k])
        halves.append((_center(p[k]-ref[k], hk), hk))
    return d, ok, se, halves


def _evidence(c, genome):
    d, ok, se, halves = c
    w, ch, size, nch, penalty = genome
    cov = w @ ok.astype(float)
    den = np.maximum(.01, cov)
    m = (w @ d) / den
    s = np.sign(m)
    coherent = ((w @ ((d > 0) & ok).astype(float))* (s > 0) + (w @ ((d < 0) & ok).astype(float))*(s < 0)) / den
    v = np.abs(m)
    for h, valid in halves:
        hn = w @ valid.astype(float)
        hm = (w @ h) / np.maximum(.01, hn)
        # Interleaved genes corroborate direction but are not separate loci.
        v = np.where(hn >= .40*cov, np.minimum(v, np.maximum(0., .44*v + .56*s*hm)), v)
    err = np.sqrt((w @ (se**2)) / den / (1. + .28*np.maximum(0., size*cov-1.)))
    z = v * np.clip((coherent-.45)/.36, 0., 1.) / np.hypot(.023, err)
    z = np.where(cov >= .70, z * np.where(size == 1, .78, 1.) - penalty, 0.)
    strength = np.zeros(nch)
    np.maximum.at(strength, ch, z)
    top = np.argsort(strength)[::-1]
    h = int(top[0])
    return float(strength[h]), float(strength[top[1]]) if len(top)>1 else 0., h, strength


def _strong(e):
    return e[0] >= 2.85 and e[1] >= 1.98


def _near_zero(c, e):
    d, ok, se, _ = c
    if not ok.any():
        return False
    return e[0] < 2.35 and np.sqrt(np.mean(d[ok]**2)) < .032 + .52*min(.06, np.sqrt(np.mean(se[ok]**2)))


def _complete(n, links, additional_allowed=()):
    allowed = {(min(i,j),max(i,j)) for _,i,j in links}
    allowed.update(additional_allowed)
    owner = list(range(n))
    groups = {i:[i] for i in range(n)}
    for _, i, j in sorted(links):
        u, v = owner[i], owner[j]
        if u == v:
            continue
        if not all((min(x,y),max(x,y)) in allowed for x in groups[u] for y in groups[v]):
            continue
        for x in groups[v]:
            owner[x] = u
        groups[u].extend(groups.pop(v))
    return list(groups.values())


def _link(profiles, sec, touch, g1, genome, chrom, mode, available, ref, anchored_sections):
    n = len(profiles)
    sections = np.unique(sec[available])
    if len(sections) < 2:
        return [[i] for i in range(n)]
    w, _, tile_size, nch, _ = genome
    sig = _smooth(g1, profiles[:,0,:], axis=1)
    var = _smooth(g1, profiles[:,3,:]**2, axis=1)
    valid = np.isfinite(sig) & np.isfinite(var)
    by_chr = np.bincount(chrom, weights=valid.any(0), minlength=nch)
    cw = 1. / np.maximum(1., by_chr[chrom])
    covered = valid @ cw
    zero = np.zeros(len(chrom))

    def features(i, j):
        ok = valid[i] & valid[j]
        weights = ok * cw
        mass = weights.sum(1)
        d = np.where(ok, sig[i] - sig[j], 0.)
        d = np.where(ok, d - (np.sum(weights*d, axis=1) / np.maximum(mass, 1.e-12))[:,None], 0.)
        vv = .027**2 + np.where(ok, np.clip(var[i]+var[j], 0., .085**2), 0.)
        good = (ok.sum(1) >= 2) & (mass >= .64*np.maximum(covered[i], covered[j]))
        return d, ok, vv, good

    def distance(d, ok, vv, good, shift):
        weights = ok * cw
        mass = np.maximum(weights.sum(1), 1.e-12)
        r = np.where(ok, d-shift, 0.)
        r = np.where(ok, r - (np.sum(weights*r,axis=1)/mass)[:,None], 0.)
        z = r / np.sqrt(vv)
        rms = np.sqrt(np.sum(weights*r*r, axis=1)/mass)
        broad = np.sum(weights*np.minimum(z*z, 16.), axis=1)/mass
        cov = (w @ ok.T.astype(float)).T
        tile = np.abs((w @ z.T).T) / np.maximum(cov, .01)
        tile *= np.where(tile_size > 1, 1., .65)
        peak = np.max(np.where(cov >= .70, tile, 0.), axis=1)
        cost = np.sqrt(.76*broad + .24*peak**2) + .20*rms/.065
        return np.where(good, cost, np.inf), rms, r

    # These pairs are admissible, not merge triggers. They permit multiple
    # pieces in one section only when actual cross-section links support them.
    equivalent = np.eye(n, dtype=bool)
    extra = set()
    local = sorted((i,j) for i,j in touch if available[i] and available[j] and sec[i] == sec[j])
    if local:
        i, j = np.asarray(local, int).T
        cost, rms, _ = distance(*features(i,j), zero)
        for u,v in zip(i[(cost <= .72) & (rms <= .032)], j[(cost <= .72) & (rms <= .032)]):
            if _evidence(_contrast(profiles[u], profiles[v]), genome)[0] < 2.6:
                extra.add((u,v))
                equivalent[u,v] = equivalent[v,u] = True

    # Only known donor-backed sections get this opposed-status check. A
    # provisional inferred root does not exclude a piece before linkage.
    bg = np.zeros(n, bool)
    fg = np.zeros(n, bool)
    if ref is not None:
        for i in np.flatnonzero(available & np.isin(sec, anchored_sections)):
            c = _contrast(profiles[i], ref)
            e = _evidence(c, genome)
            bg[i] = _near_zero(c, e)
            fg[i] = _strong(e)

    links = []
    for s, h in enumerate(sections):
        aa = np.flatnonzero(available & (sec == h))
        for g in sections[:s]:
            bb = np.flatnonzero(available & (sec == g))
            m, k = len(aa), len(bb)
            i, j = np.repeat(aa,k), np.tile(bb,m)
            d, ok, vv, good = features(i,j)
            good &= ~((bg[i] & fg[j]) | (fg[i] & bg[j]))
            raw, raw_rms, _ = distance(d, ok, vv, good, zero)
            chosen = ()

            def fit(ids):
                ind = np.asarray(ids, int)
                den = ok[ind].sum(0)
                return .82*np.clip(d[ind].sum(0)/np.maximum(den,1), -.14, .14)

            def pilots(cost):
                # Mutual partners are used only to obtain separate calibration
                # pieces. The final linkage is not a one-to-one assignment.
                a = cost.reshape(m,k)
                u = np.arange(m)
                v = np.argmin(a, axis=1)
                use = (np.argmin(a,axis=0)[v] == u) & (a[u,v] < 1.55)
                return tuple((u[use]*k+v[use]).tolist())

            def separable(ids):
                # Repeated fragments with indistinguishable profiles do not
                # constitute two calibration correspondences.
                for p, x in enumerate(ids):
                    for y in ids[:p]:
                        u = np.array([i[x],j[x]])
                        v = np.array([i[y],j[y]])
                        c, _, _ = distance(*features(u,v), zero)
                        if np.isfinite(c).all() and np.min(c) >= .73:
                            return True
                return False

            if mode != 'zero_shift' and m > 1 and k > 1:
                base = pilots(raw)
                baseline = np.sum(1.55-raw[list(base)])
                a = raw.reshape(m,k)
                seeds = set((np.arange(m)*k+np.argmin(a,axis=1)).tolist())
                seeds.update((np.argmin(a,axis=0)*k+np.arange(k)).tolist())
                best_gain = .08
                tried = set()
                # Bounded pilot search for runtime, not a bound on clone count.
                for t in sorted(seeds, key=lambda t: (raw[t],t))[:24]:
                    if raw[t] > 3.6 or raw_rms[t] > .16:
                        continue
                    pilot_cost, _, _ = distance(d, ok, vv, good, fit((t,)))
                    p = pilots(pilot_cost)
                    if len(p) < 2 or p in tried:
                        continue
                    tried.add(p)
                    if not separable(p):
                        continue
                    shift = fit(p)
                    cost, _, _ = distance(d, ok, vv, good, shift)
                    p = pilots(cost)
                    if len(p) < 2 or not separable(p):
                        continue
                    shift = fit(p)
                    cost, _, _ = distance(d, ok, vv, good, shift)
                    if np.any(cost[list(p)] >= 1.55):
                        continue
                    complexity = .16 + .32*np.sqrt(np.dot(cw,shift*shift)/max(1.,np.sum(cw[by_chr[chrom] > 0])))/.065
                    gain = np.sum(1.55-cost[list(p)]) - baseline - complexity
                    if gain > best_gain:
                        best_gain, chosen = gain, p

            score = raw.copy()
            rms = raw_rms.copy()
            corrected = {}
            if chosen:
                cache = {}
                for t in np.flatnonzero(good):
                    ids = tuple(p for p in chosen if i[p] != i[t] and j[p] != j[t])
                    if not ids:
                        continue
                    if ids not in cache:
                        cache[ids] = distance(d, ok, vv, good, fit(ids))
                    c, rr, residual = cache[ids]
                    # A correction cannot explain away a single distinguishing
                    # chromosome. Check improvement after its largest benefit is removed.
                    if c[t] >= raw[t]:
                        continue
                    gain_by_chr = np.bincount(chrom, weights=ok[t]*cw*(d[t]**2-residual[t]**2)/vv[t], minlength=nch)
                    if gain_by_chr.sum()-max(0.,gain_by_chr.max()) > .025:
                        score[t], rms[t] = c[t], rr[t]
                        corrected[t] = c

            for t in np.flatnonzero((score <= 1.38) & (rms <= .080)):
                # Do not create identities on a shared trunk alone when a
                # distinct counterpart fits nearly as well. Check competitors
                # both under their own fit and under this candidate's offset.
                other = ((i == i[t]) & ~equivalent[j,j[t]]) | ((j == j[t]) & ~equivalent[i,i[t]])
                if other.any():
                    rival = np.min(score[other])
                    if t in corrected:
                        rival = min(rival, np.min(corrected[t][other]))
                    if rival < score[t] + .10 + .06*score[t]:
                        continue
                elif (m == 1 and k == 1) and score[t] > 1.02:
                    continue
                links.append((score[t], min(i[t],j[t]), max(i[t],j[t])))
    return _complete(n, links, extra)


def _projection(c, template, chrom, excluded):
    d, ok, se, halves = c
    t, tk, te, _ = template
    ok = ok & tk & (chrom != excluded)
    if ok.sum() < 2:
        return False
    cov = np.maximum(.023**2 + se**2 + .25*te**2, 1.e-8)
    weights = np.where(ok, t/cov, 0.)
    power = np.sum(weights*t)
    if power <= 1.e-12:
        return False
    gain = float(np.dot(weights, d)/power)
    z = float(np.dot(weights, d)/np.sqrt(power))
    cosine = float(np.dot(weights, d) / np.sqrt(max(1.e-12, power*np.sum(np.where(ok,d*d/cov,0.)))))
    if gain < .23 or z < 2.6 or cosine < .36:
        return False
    for v, hv in halves:
        both = ok & hv
        part = np.sum((weights*t)[both])
        if part >= .35*power and np.sum((weights*v)[both]) < .10*part:
            return False
    return True


def _decide(profiles, ref, genome, chrom, mode):
    ct = [_contrast(p, ref) for p in profiles]
    ev = [_evidence(c, genome) for c in ct]
    strict = np.array([_strong(e) for e in ev], bool)
    background = np.array([_near_zero(c,e) for c,e in zip(ct,ev)], bool)
    admit = strict.copy()
    if mode == 'piecewise':
        # Test whether specimen evidence and each membership survive the same
        # influential-chromosome deletion, rather than counting gene halves twice.
        if strict.any():
            influence = np.sum([np.maximum(0., e[3]-1.5)**2 for e,f in zip(ev,strict) if f],axis=0)
            h = int(np.argmax(influence))
            admit &= np.array([np.max(np.where(np.arange(len(e[3])) != h, e[3], 0.)) >= 2.12 for e in ev])
    else:
        for i, e in enumerate(ev):
            if admit[i] or background[i] or not (e[0] >= 2.17 and e[1] >= 1.05):
                continue
            for j in np.flatnonzero(strict):
                dominant = int(np.argmax(np.maximum(0., e[3])**2 + np.maximum(0.,ev[j][3])**2))
                if _projection(ct[i], ct[j], chrom, dominant):
                    admit[i] = True
                    break
    return admit, strict, background, ct, ev


def _reference_models(profiles, rows, build, genome, chrom, mode):
    models = []
    seen = set()
    for i, p in enumerate(profiles):
        # Propose whole normal populations, not just a large or peripheral spot cloud.
        eq = []
        for j, candidate in enumerate(profiles):
            c = _contrast(candidate, p)
            if i == j or _near_zero(c, _evidence(c,genome)):
                eq.append(j)
        root = tuple(eq)
        if root in seen:
            continue
        seen.add(root)
        support = np.concatenate([rows[j] for j in root])
        admit, strong, bg, contrasts, ev = _decide(profiles, build(support), genome, chrom, mode)
        strong[list(root)] = False
        admit[list(root)] = False
        bg[list(root)] = True
        yes = np.flatnonzero(strong)
        if not yes.size or not admit.any():
            continue
        # Compare a shared multi-locus trunk model against other possible roots.
        # Each identity has one vote, irrespective of region area or edge distance.
        stack = np.array([contrasts[j][0] for j in yes])
        trunk = np.median(stack,axis=0)
        norms = np.linalg.norm(stack,axis=1)*np.linalg.norm(trunk)
        align = stack @ trunk / np.maximum(1.e-10,norms)
        independent = np.median([min(4., ev[j][1]) for j in yes])
        score = (.74*np.log1p(len(yes)) + .82*np.mean(np.maximum(0.,align)) + .21*independent
                 - .19*np.mean(~admit & ~bg))
        models.append((float(score), root, support, admit, bg))
    return sorted(models, key=lambda m:m[0], reverse=True)


def partition(obs):
    n = len(obs['spot_ids'])
    donor = np.asarray(obs['reference_mask'],bool)
    labels = np.full(n,-1,dtype=np.int64)
    normal = donor.copy()
    fitted = np.zeros(n,bool)

    def finish(proposed_done=False, linked_done=False):
        if not proposed_done:
            report_membership('proposed', labels.copy())
        if not linked_done:
            report_membership('linked', labels.copy())
        report_fitted_reference(fitted.copy())
        report_membership('confirmed', labels.copy())
        return labels, normal

    if not n:
        return finish()
    _, chrom = np.unique(np.asarray(obs['bin_chromosomes']), return_inverse=True)
    expr = _expression(obs,len(chrom))
    if expr is None:
        return finish()
    q,a,b,expression_ok = expr
    xy = np.asarray(obs['coordinates'],float)
    usable = expression_ok & np.asarray(obs['spatial_valid_mask'],bool) & np.isfinite(xy).all(1)
    _, sec = np.unique(obs['section_ids'],return_inverse=True)
    observed = np.isfinite(q).any(0)
    if not observed.any():
        return finish()
    s1,s4,w,tile_chr,length = _genome(chrom,observed)
    nch = int(chrom.max())+1
    trials = np.bincount(tile_chr,minlength=nch)
    genome = w,tile_chr,length,nch,.11*np.sqrt(np.log1p(trials[tile_chr]))

    # Local technical calibration cannot remove an unsupported broad section shift.
    # Remove high-frequency shifts; adjust broad differences only using actual donors.
    good_d = donor & expression_ok
    if good_d.any():
        dm = np.where(np.isfinite(q[good_d]).any(0), _mean(q[good_d]), np.nan)
    else:
        dm = np.full(q.shape[1], np.nan)
    overall = _mean(q[expression_ok])
    for h in np.unique(sec[expression_ok]):
        here = (sec == h) & expression_ok
        diff = _mean(q[here])-overall
        smooth = _smooth(s4, diff[None,:], axis=1)[0]
        high = np.where(np.isfinite(smooth), diff-smooth, 0.)
        local = here & good_d
        if local.any():
            direct = _mean(q[local])-dm
            rho = min(.97, local.sum()/(local.sum()+3.))
            off = np.where(np.isfinite(direct) & np.isfinite(q[local]).any(0), rho*direct+(1.-rho)*high, high)
        else:
            off = high
        for x in (q,a,b):
            x[here] -= off

    subsets, sections, edges = _propose(q,xy,sec,usable,s1,s4)
    piece = np.full(n,-1,int)
    for j,r in enumerate(subsets):
        piece[r] = j
    proposed = piece.copy()
    proposed[donor] = -1
    report_membership('proposed',proposed)
    v = _mean((q[expression_ok]-_mean(q[expression_ok]))**2)
    noise = np.maximum(.025,np.sqrt(v))
    def build(rows):
        return _profile(rows,q,a,b,noise)
    if good_d.any():
        foreground_reference = build(np.flatnonzero(good_d))
        fitted[:] = good_d
    if not subsets:
        return finish(True)
    touch = set()
    for u,v in edges:
        a_id,b_id = piece[u],piece[v]
        ok = (a_id != b_id) & (a_id>=0) & (b_id>=0)
        touch.update(zip(np.minimum(a_id[ok],b_id[ok]),np.maximum(a_id[ok],b_id[ok])))
    non_donor = [r[~donor[r]] for r in subsets]
    sig = np.array([build(r if len(r) else s) for r,s in zip(non_donor,subsets)])
    available = np.array([len(r) >= 4 for r in non_donor], bool)
    reference = foreground_reference if good_d.any() else None
    links = _link(sig, sections, touch, s1, genome, chrom, MEMBERSHIP_POLICY,
                  available, reference, np.unique(sec[good_d]))
    linked = np.full(n,-1,int)
    populations = []
    for group in links:
        rr = np.concatenate([non_donor[j] for j in group])
        if len(rr):
            linked[rr] = len(populations)
            populations.append(rr)
    report_membership('linked',linked)
    if not populations:
        return finish(True,True)
    eligible = np.array([len(rr)>=4 for rr in populations],bool)
    rr = [p for p,t in zip(populations,eligible) if t]
    if not rr:
        return finish(True,True)
    ps = np.array([build(r) for r in rr])
    mode = MEMBERSHIP_POLICY
    if donor.any():
        if not good_d.any():
            return finish(True,True)
        keep,_,_,_,_ = _decide(ps,foreground_reference,genome,chrom,mode)
    else:
        models = _reference_models(ps,rr,build,genome,chrom,mode)
        if not models:
            return finish(True,True)
        best = models[0][0]
        credible = [m for m in models if m[0]>=best-.42]
        if mode == 'reference_core':
            # Same field test and same credible fits as the primary. A region
            # is retained only if the field test supports it under every fit.
            # Report normals only from the intersection of the fitted roots.
            used = credible
            keep = np.logical_and.reduce([m[3] for m in used])
            core = set(used[0][1])
            for m in used[1:]:
                core.intersection_update(m[1])
            norm = np.array([j in core for j in range(len(rr))], bool)
        else:
            # Model averaging rather than committing to an arbitrary reference.
            used = credible
            probability = np.exp(np.array([m[0]-best for m in used])/.25)
            probability /= probability.sum()
            keep = probability @ np.asarray([m[3] for m in used],float) >= .76
            norm = probability @ np.asarray([m[4] for m in used],float) >= .91
        # The report records the union of contributors to the separate fitted
        # hypotheses, not a claim that the union itself is a normal population.
        for m in used:
            fitted[m[2]] = True
        if keep.any():
            for p,z,k in zip(rr,norm,keep):
                if z and not k:
                    normal[p] = True
    for label,p in enumerate(p for p,k in zip(rr,keep) if k):
        labels[p] = label
    report_membership('admitted',labels.copy())
    return finish(True,True)
