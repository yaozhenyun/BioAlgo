import numpy as np
from scipy import sparse
from sklearn.cluster import AgglomerativeClustering
from sklearn.neighbors import NearestNeighbors

MEMBERSHIP_POLICY = 'joint'


def report_membership(name, labels):
    pass


def report_fitted_reference(mask):
    pass


def _mean(x, axis=0):
    use = np.isfinite(x)
    den = use.sum(axis=axis)
    return np.divide(np.where(use, x, 0).sum(axis=axis, dtype=float), den,
                     out=np.full(den.shape, np.nan), where=den > 0)


def _center(x):
    x = np.array(x, dtype=float, copy=True)
    for row in x.reshape(-1, x.shape[-1]):
        use = np.isfinite(row)
        if use.any():
            row[use] -= np.median(row[use])
    return x


def _neighbors(ch):
    left = np.full(len(ch), -1, int)
    right = left.copy()
    for c in np.unique(ch):
        j = np.flatnonzero(ch == c)
        left[j[1:]], right[j[:-1]] = j[:-1], j[1:]
    return left, right


def _smooth(x, lr):
    use = np.isfinite(x)
    s = 2.0 * np.where(use, x, 0)
    w = 2.0 * use.astype(float)
    for j in lr:
        q = j >= 0
        s[..., q] += np.where(use[..., j[q]], x[..., j[q]], 0)
        w[..., q] += use[..., j[q]]
    return np.divide(s, w, out=np.full_like(s, np.nan), where=w > 0)


def _rna(obs, p):
    X = np.asarray(obs['counts'], dtype=float)
    M = np.asarray(obs['count_mask'], bool) & np.isfinite(X) & (X >= 0)
    gb = np.asarray(obs['gene_to_bin'], int)
    mapped = (gb >= 0) & (gb < p)
    X = np.where(M, X, 0)
    depth = X.sum(axis=1)
    use = (depth > 0) & (M[:, mapped].sum(axis=1) >= max(3, int(.15 * mapped.sum())))
    Y = np.full((len(X), 2, p), np.nan, dtype=np.float32)
    if not use.any():
        return Y, use
    abundance = X[use].sum(axis=0) / np.maximum(M[use].sum(axis=0), 1)
    lib = depth / np.maximum(M @ abundance, 1e-8)
    scale = np.clip(np.median(lib[use]) / np.maximum(lib, 1e-8), .05, 20.)
    j = np.flatnonzero(mapped)
    j = j[np.argsort(gb[j], kind='stable')]
    singleton = 0
    for run in np.split(j, np.flatnonzero(np.diff(gb[j])) + 1):
        if not len(run):
            continue
        if len(run) == 1:
            fold = np.array([singleton % 2])
            singleton += 1
        else:
            fold = np.arange(len(run)) % 2
        for f in range(2):
            k = run[fold == f]
            if len(k):
                z = np.log1p(X[:, k] * scale[:, None])
                z[~M[:, k] | ~use[:, None]] = np.nan
                Y[:, f, gb[k[0]]] = _mean(z - _mean(z), axis=1)
    return Y, use


def _block(x, floor):
    r = np.where(np.isfinite(x), x - np.nan_to_num(_mean(x)), 0.)
    v = np.mean(r * r, axis=0)
    return r / np.sqrt(np.maximum(v, floor**2)) / np.sqrt(max(1, np.count_nonzero(v > 1e-9)))


def _cut(y, xy, lr):
    n = len(y)
    minimum = max(4, int(np.ceil(.40 * np.sqrt(n))))
    if n < 2 * minimum:
        return np.zeros(n, int)
    a = y[:, 0, :]
    graph = None
    if xy is not None:
        k = min(n - 1, max(4, min(15, int(np.sqrt(n)))))
        d, j = NearestNeighbors(n_neighbors=k + 1).fit(xy).kneighbors(xy)
        w = np.exp(-2 * (d / np.maximum(d[:, -1:], 1e-10))**2)
        G = sparse.csr_matrix((w.ravel(), (np.repeat(np.arange(n), k + 1), j.ravel())), shape=(n, n))
        G = G.maximum(G.T) + sparse.eye(n)
        G = sparse.diags(1 / np.asarray(G.sum(axis=1)).ravel()) @ G
        u, w = G @ np.nan_to_num(a), G @ np.isfinite(a).astype(float)
        near = np.divide(u, w, out=np.full_like(u, np.nan), where=w > 0)
        u, w = G @ (G @ u), G @ (G @ w)
        far = np.divide(u, w, out=np.full_like(u, np.nan), where=w > 0)
        # The chain connects the Ward search only. It does not smooth RNA.
        q = np.lexsort((xy[:, 1], xy[:, 0]))
        C = sparse.csr_matrix((np.ones(n - 1), (q[:-1], q[1:])), shape=(n, n))
        graph = (G + G.T + C + C.T).tocsr()
    else:
        near = far = a
    b = _block(_smooth(near, lr), .095)
    c = _block(_smooth(_smooth(far, lr), lr), .095)
    if xy is not None:
        q = _block(xy - np.median(xy, axis=0), 1e-12)
        # Squared distances add these three weighted, dimension-balanced blocks.
        F = np.column_stack((np.sqrt(.17) * q, np.sqrt(.58) * b, np.sqrt(.25) * c))
        high = near - far
    else:
        F = np.column_stack((np.sqrt(.69) * b, np.sqrt(.31) * c))
        high = a - _smooth(a, lr)
    rough = np.mean(np.minimum((np.nan_to_num(high) / .13)**2, 4))
    F -= F.mean(axis=0)
    baseline = float(np.sum(F * F))
    fee = .023 * baseline + np.log1p(n) * (.065 + .42 * rough)
    # Total SSE and fee have the same units. No partition can save more
    # than baseline, even if unconstrained by the Ward tree or minimum mass.
    if baseline <= fee + 1e-10:
        return np.zeros(n, int)
    tree = AgglomerativeClustering(n_clusters=None, distance_threshold=0.,
                                   linkage='ward', connectivity=graph).fit(F).children_
    mass = np.ones(2*n - 1, int)
    mu = np.zeros((2*n - 1, F.shape[1]))
    mu[:n] = F
    sse = np.zeros(2*n - 1)
    obj = np.full(2*n - 1, np.inf)
    split = np.zeros(2*n - 1, bool)
    for t, (i, j) in enumerate(tree, n):
        m, k = mass[i], mass[j]
        mass[t] = m + k
        mu[t] = (m * mu[i] + k * mu[j]) / (m + k)
        v = mu[i] - mu[j]
        sse[t] = sse[i] + sse[j] + m*k/(m+k) * np.dot(v, v)
        if mass[t] >= minimum:
            obj[t] = sse[t] + fee
            if sse[t] > fee and obj[i] + obj[j] < obj[t] - 1e-10:
                obj[t], split[t] = obj[i] + obj[j], True
    out = np.empty(n, int)
    todo = [(2*n - 2, -1)]
    label = 0
    while todo:
        t, g = todo.pop()
        if t < n:
            out[t] = g
        else:
            if not split[t] and g < 0:
                g, label = label, label + 1
            i, j = tree[t - n]
            todo.extend([(int(i), g), (int(j), g)])
    return out


def _profile(Y, ids, weights=None):
    x = Y[ids].astype(float)
    ok = np.isfinite(x)
    w = ok.astype(float) if weights is None else ok * weights[:, None, None]
    den = w.sum(axis=0)
    mu = np.divide((w * np.nan_to_num(x)).sum(axis=0), den,
                   out=np.full(den.shape, np.nan), where=den > 0)
    var = (w * np.where(ok, x - mu, 0)**2).sum(axis=0) / np.maximum(den, 1e-12)
    ne = den**2 / np.maximum((w*w).sum(axis=0), 1e-12)
    # Conservative effective size for spatially correlated spots.
    ne /= 1 + .095 * np.maximum(ne - 1, 0)**.68
    se = np.sqrt(np.maximum(var, .13**2) / np.maximum(ne, 1) + .024**2)
    se[den == 0] = np.nan
    return mu, se


def _align(Y, sec, use, donor, lr):
    out = Y.copy()
    center = _mean(Y[use])
    ix = np.flatnonzero(use & donor)
    anchor = _profile(Y, ix)[0] if len(ix) else None
    for s in np.unique(sec[use]):
        j = np.flatnonzero(use & (sec == s))
        d = j[donor[j]]
        off = _center(_mean(Y[j]) - center)
        high = off - _smooth(_smooth(off, lr), lr)
        shift = .40 * np.clip(np.nan_to_num(high), -.16, .16) * len(j)/(len(j)+16.)
        # Only anchored sections get a broad genomic offset correction.
        if len(d) >= 2 and len(ix) > len(d):
            dm, ds = _profile(Y, d)
            z = _center(dm - anchor)
            shift = np.where(np.isfinite(z), np.clip(z, -.40, .40) * .11**2 / (.11**2 + ds**2), shift)
        out[j] -= np.nan_to_num(shift)
    return out


def _contrast(a, b):
    return _center(a[0] - b[0]), np.hypot(a[1], b[1])


def _track(con, lr):
    raw, err = con
    # Smoothing is not an increase in sample size.
    return _smooth(raw, lr), np.maximum(_smooth(err, lr), .036)


def _stats(con, ch, lr, track=None):
    raw, err = con
    d, e = _track(con, lr) if track is None else track
    ok = np.isfinite(d).all(axis=0) & np.isfinite(e).all(axis=0)
    s = np.sign(d[0])
    z0 = np.abs(d[0]) / e[0]
    hit = ok & (np.abs(d[0]) >= .073) & (z0 >= 1.23)
    totals = []
    for c in np.unique(ch[hit]):
        j = np.flatnonzero(ch == c)
        k = np.flatnonzero(hit[j])
        cut = (np.diff(k) > 1) | (s[j[k[1:]]] != s[j[k[:-1]]])
        cw = 0.
        for run in np.split(j[k], np.flatnonzero(cut) + 1):
            v = d[:, run] * s[run]
            ap = float(np.min(np.median(v, axis=1)))
            z = float(np.min(np.median(v / e[:, run], axis=1)))
            nraw = int(np.min(np.sum(raw[:, run] * s[run] > .045, axis=1)))
            if (ap < .068 or z < 1.17 or nraw < min(2, len(run))
                    or np.mean(v[1] > 0) < .67):
                continue
            if len(run) == 1 and (ap < .115 or z < 2.25):
                continue
            cw += min(z, 4.5) * min(1.65, .62 + .27*nraw) * min(1., ap/.11)
        if cw:
            totals.append((min(7., cw), int(c)))
    peak, lead = max(totals, default=(0., -1))
    score = sum(w for w, c in totals)
    j = np.flatnonzero(ok)
    if len(j):
        k = j[np.argsort(np.abs(d[0, j]))[-max(1, int(np.ceil(.23*len(j)))):]]
        gap = float(np.mean(np.clip(np.minimum(np.abs(d[0, k]), d[1, k]*s[k]), 0, .45)))
    else:
        gap = 0.
    return score, score - peak, gap, lead


def _without(con, ch, lead):
    raw, err = (x.copy() for x in con)
    raw[:, ch == lead] = np.nan
    err[:, ch == lead] = np.nan
    return _center(raw), err


def _distance(track, axis=None):
    d, e = track
    ok = np.isfinite(d).all(axis=0) & np.isfinite(e).all(axis=0)
    if ok.sum() < min(len(ok), 3) or not ok.any():
        return np.inf, np.inf, np.inf
    d, e = d[:, ok], e[:, ok]
    amp = np.maximum(0., np.minimum(np.abs(d[0]), d[1] * np.sign(d[0])))
    high = float(np.mean(np.sort(amp)[-max(1, int(np.ceil(.2*len(amp)))):]))
    unc = .24 * np.mean(e*e)
    dist = float(np.sqrt(np.mean(d*d) + unc))
    r = d
    if axis is not None:
        v = axis[ok]
        r = d - ((d @ v) / max(float(v @ v), 1e-10))[:, None] * v
    return dist, high, float(np.sqrt(np.mean(r*r) + unc))


def _link(P, S, ch, lr, anchor, strict):
    n = len(P)
    if n < 2:
        return [[i] for i in range(n)]
    Z = _center(_smooth(np.asarray([p[0][0] for p in P]), lr))
    Z = np.nan_to_num(Z - _mean(Z))
    axis = None
    if np.any(Z):
        _, v = np.linalg.eigh(Z @ Z.T)
        axis = v[:, -1] @ Z
    G = np.full((n, n), -np.inf)
    D = np.full((n, n), np.inf)
    clash = np.zeros((n, n), bool)
    A = None if anchor is None else [_stats(_contrast(p, anchor), ch, lr) for p in P]
    for i in range(n):
        for j in range(i):
            con = _contrast(P[i], P[j])
            tr = _track(con, lr)
            d, hi, resid = _distance(tr, axis)
            D[i, j] = D[j, i] = d
            same = S[i] == S[j]
            if d > (.171 if same else .200) or hi > .175:
                clash[i, j] = clash[j, i] = True
                continue
            ev, off, gap, _ = _stats(con, ch, lr, tr)
            veto = (ev >= 3.55 and gap >= .079) or (ev >= 2.7 and resid >= .105 and gap >= .080)
            if A is not None:
                a, b = A[i], A[j]
                veto |= ((a[2] < .043 and b[0] >= 3.8 and b[2] >= .083)
                         or (b[2] < .043 and a[0] >= 3.8 and a[2] >= .083))
            if veto:
                clash[i, j] = clash[j, i] = True
                continue
            # Retain absolute similarity as well as similarity after removing
            # a common axis. The latter alone could equate tumour and normal.
            t = .126 if same else .159
            gain = 1 - .66*(d/t)**2 - .34*(resid/(.88*t))**2 - max(0., hi-.085)*2
            G[i, j] = G[j, i] = gain - (.18 if strict else 0.)
    for i, j in zip(*np.where(np.tril(G > 0, -1))):
        if S[i] == S[j]:
            continue
        ambiguous = False
        for a, b in ((i, j), (j, i)):
            rival = (S == S[b]) & clash[b] & (D[a] <= D[a, b] + (.019 if strict else .010))
            ambiguous |= bool(rival.any())
        if ambiguous:
            G[i, j] = G[j, i] = -np.inf if strict else G[i, j] - .27
    pools = [[i] for i in range(n)]
    while True:
        best = 1e-10
        join = None
        for i, a in enumerate(pools):
            for j in range(i):
                g = G[np.ix_(a, pools[j])]
                if not np.isfinite(g).all() or (strict and np.any(g <= 0)):
                    continue
                # Sum of pair gains is the objective increment. Rank positive
                # increments by mean gain so large pools do not win by size.
                value = float(np.mean(g))
                if value > best:
                    best, join = value, (i, j)
        if join is None:
            break
        i, j = join
        pools[j].extend(pools[i])
        del pools[i]
    return pools


def _projection(tr, template, ch):
    d, e = tr
    k = (np.abs(template) >= .055) & np.isfinite(d).all(axis=0) & np.isfinite(e).all(axis=0)
    if k.sum() < 2:
        return np.zeros(2), np.zeros(2), 0.
    v = template[k]
    w = np.minimum(np.abs(v), .24)
    mass = np.bincount(ch[k], weights=w)
    w *= np.minimum(1., 1.4*np.median(mass[mass > 0]) / mass[ch[k]])
    w /= w.sum()
    amp = (d[:, k] * np.sign(v)) @ w
    z = amp / np.maximum(e[:, k] @ w, .036)
    x = d[0, k]
    cos = float((v @ x) / max(1e-10, np.linalg.norm(v)*np.linalg.norm(x)))
    return amp, z, cos


def _template(track):
    v = np.nan_to_num(track[0][0])
    return np.sign(v) * np.maximum(0., np.abs(v) - .020)


def _fit(anchor, ref, P, groups, sec, Y, ch, lr, separated, cache):
    n = len(P)
    cons = [_contrast(p, anchor) for p in P]
    tracks = [_track(con, lr) for con in cons]
    normal = np.zeros(n, bool)
    for j, tr in enumerate(tracks):
        d, hi, _ = _distance(tr)
        normal[j] = d <= .087 and hi <= .071 and _stats(cons[j], ch, lr, tr)[0] < 1.5
    if ref >= 0:
        normal[ref] = True
    cohorts = set()
    for j, tr in enumerate(tracks):
        if normal[j]:
            continue
        t = _template(tr)
        if np.count_nonzero(np.abs(t) >= .055) < 2:
            continue
        # Propose cohorts from discovery RNA only; neither pooling nor its
        # corroboration assigns a shared clone ID to their members.
        pool = [j]
        for k in range(n):
            if k == j or normal[k]:
                continue
            amp, z, cos = _projection(tracks[k], t, ch)
            if amp[0] >= .046 and z[0] >= .66 and cos >= .51:
                pool.append(k)
        cohorts.add((j,))
        cohorts.add(tuple(sorted(pool)))
    quality = -np.inf
    support = np.zeros(n)
    templates = [None] * n
    for pool in sorted(cohorts):
        if len(pool) == 1:
            con, tr = cons[pool[0]], tracks[pool[0]]
        else:
            if pool not in cache:
                mass = np.sqrt([len(groups[j]) for j in pool])
                mass = np.minimum(mass, 1.6*np.median(mass))
                ids = np.concatenate([groups[j] for j in pool])
                w = np.concatenate([np.full(len(groups[j]), m/len(groups[j])) for j, m in zip(pool, mass)])
                cache[pool] = _profile(Y, ids, w)
            con = _contrast(cache[pool], anchor)
            tr = _track(con, lr)
        score, off, _, lead = _stats(con, ch, lr, tr)
        if score < 4.10 + .13*np.log1p(n) or off < 1.38:
            continue
        # Recentring after omission prevents a compensating global shift
        # from counting as fresh evidence on an unaffected chromosome.
        leave = _stats(_without(con, ch, lead), ch, lr)[0]
        if leave < 1.18:
            continue
        t = _template(tr)
        backed = []
        for j in pool:
            amp, z, cos = _projection(tracks[j], t, ch)
            if np.min(amp) < .048 or np.min(z) < .73 or cos < .47:
                continue
            backed.append(j)
            strength = min(2.5, np.min(amp)/.07, np.min(z)/.94) + .10*min(8., score)
            if strength > support[j]:
                support[j], templates[j] = strength, t
        if backed:
            # Oversplitting an essentially identical profile is not extra
            # orientation evidence. Count only distinguishable backers here.
            different = []
            for j in sorted(backed, key=lambda i: -support[i]):
                if all(separated[j, k] for k in different):
                    different.append(j)
            q = .37*min(8., score) + .16*min(4., leave) + .86*np.log(len(different))
            if ref >= 0:
                q += .16*np.log(len(np.unique(sec[groups[ref]])))
            quality = max(quality, q)
    return quality, support, normal, templates, tracks


def _strip(con, t, lr):
    if t is None:
        return con
    raw, err = con
    d, e = _track(con, lr)
    r = raw.copy()
    for f in range(2):
        k = np.isfinite(d[f]) & np.isfinite(e[f]) & (np.abs(t) >= .055)
        if k.sum() >= 2:
            v = t[k]
            slope = ((v / e[f, k]**2) @ d[f, k]) / max(1e-10, np.sum((v/e[f, k])**2))
            r[f] -= slope*t
    return _center(r), err


def _sibling(j, k, models, P, groups, sec, Y, ch, lr, strict):
    common = [m for m in models if m[1][j] > 0 and m[1][k] > 0]
    if not common:
        # Without a shared orientation, do not accept distinct identities on
        # the basis of two separate reference-conditional tissue calls alone.
        return False
    common.sort(key=lambda m: m[1][j] + m[1][k], reverse=True)
    if not strict:
        common = common[:1]
    for model in common:
        ts = []
        for t in (model[3][j], model[3][k]):
            if all(_projection(model[4][a], t, ch)[0][0] >= .045 for a in (j, k)):
                if not any(t is u for u in ts):
                    ts.append(t)
        if not ts:
            ts = [None]
        base = _contrast(P[j], P[k])
        for t in ts:
            con = _strip(base, t, lr)
            score, off, gap, lead = _stats(con, ch, lr)
            if strict:
                if score < 2.7 or off < 1.15 or gap < .062 or _stats(_without(con, ch, lead), ch, lr)[0] < 1.05:
                    return False
                continue
            if score >= 2.20 and gap >= .059:
                continue
            if score < 1.28 or gap < .052:
                return False
            # A weaker residual is usable if its sign replicates in local
            # comparisons, not merely when the pooled contrast is precise.
            direction = _template(_track(con, lr))
            a, b = groups[j], groups[k]
            reps = 0
            for s in np.intersect1d(sec[a], sec[b]):
                u, v = a[sec[a] == s], b[sec[b] == s]
                if len(u) >= 4 and len(v) >= 4:
                    local = _strip(_contrast(_profile(Y, u), _profile(Y, v)), t, lr)
                    amp, z, cos = _projection(_track(local, lr), direction, ch)
                    reps += int(np.min(amp) >= .042 and np.min(z) >= .61 and cos >= .48)
            if reps < 2:
                return False
    return True


def partition(obs):
    policy = MEMBERSHIP_POLICY
    strict_links = policy == 'pairwise_links'
    unanimous = policy == 'unanimous_loci'
    n = len(obs['spot_ids'])
    donor = np.asarray(obs['reference_mask'], bool)
    public = donor.copy()
    fitted = np.zeros(n, bool)
    proposed = np.full(n, -1, int)
    labels = proposed.copy()
    ch = np.unique(np.asarray(obs['bin_chromosomes']), return_inverse=True)[1].ravel()
    if not n or not len(ch):
        report_membership('proposed', proposed.copy())
        report_membership('linked', proposed.copy())
        report_fitted_reference(fitted.copy())
        report_membership('confirmed', labels.copy())
        return labels, public
    lr = _neighbors(ch)
    sec = np.unique(np.asarray(obs['section_ids']), return_inverse=True)[1].ravel()
    Y, use = _rna(obs, len(ch))
    Y = _align(Y, sec, use, donor, lr)
    ix = np.flatnonzero(use & donor)
    anchor = _profile(Y, ix) if len(ix) else None
    fitted[ix] = True
    xy = np.asarray(obs['coordinates'], float)
    spatial = np.asarray(obs['spatial_valid_mask'], bool) & np.isfinite(xy).all(axis=1)
    pieces, sections = [], []
    for s in np.unique(sec):
        j = np.flatnonzero(use & ~donor & (sec == s))
        good, missing = j[spatial[j]], j[~spatial[j]]
        batches = [(good, xy[good]), (missing, None)] if len(good) >= 4 else [(j, None)]
        for q, coords in batches:
            if len(q) < 4:
                continue
            lab = _cut(Y[q], coords, lr)
            for g in np.unique(lab):
                ids = q[lab == g]
                proposed[ids] = len(pieces)
                pieces.append(ids)
                sections.append(s)
    report_membership('proposed', proposed.copy())
    P0 = [_profile(Y, j) for j in pieces]
    pools = _link(P0, np.asarray(sections), ch, lr, anchor, strict_links)
    groups = [np.concatenate([pieces[j] for j in pool]) for pool in pools]
    linked = np.full(n, -1, int)
    for j, ids in enumerate(groups):
        linked[ids] = j
    report_membership('linked', linked.copy())
    P = [_profile(Y, j) for j in groups]
    ng = len(P)
    separated = np.zeros((ng, ng), bool)
    for i in range(ng):
        for j in range(i):
            tr = _track(_contrast(P[i], P[j]), lr)
            d, hi, _ = _distance(tr)
            separated[i, j] = separated[j, i] = np.isfinite(d) and (hi > .103 or d > .122)
    cache = {}
    models, refs = [], []
    if ng and anchor is not None:
        m = _fit(anchor, -1, P, groups, sec, Y, ch, lr, separated, cache)
        if np.isfinite(m[0]):
            models, refs = [m], [-1]
    elif ng >= 2:
        trials = [(_fit(p, j, P, groups, sec, Y, ch, lr, separated, cache), j) for j, p in enumerate(P)]
        trials.sort(key=lambda h: -h[0][0])
        # If no hypothesis produces a corroborated tissue contrast there is
        # no retained inferred fit. Otherwise trace even an ambiguous fit
        # that ultimately abstains. The union is support, not a pooled mean.
        if np.isfinite(trials[0][0][0]):
            best = trials[0][0][0]
            for m, j in trials:
                if m[0] >= best - (.99 if unanimous else .81):
                    models.append(m)
                    refs.append(j)
                    fitted[groups[j]] = True
    if models:
        q = np.asarray([m[0] for m in models])
        w = np.exp((q - q.max())/.36)
        w /= w.sum()
        strengths = np.asarray([m[1] for m in models])
        bg = np.asarray([m[2] for m in models])
        if unanimous:
            eligible = (strengths > 0).all(axis=0) & ~bg.any(axis=0)
        else:
            eligible = (w @ (strengths > 0) >= .66) & (w @ bg <= .24)
            eligible &= ~bg[q >= q.max() - .23].any(axis=0)
        # No late spot-level reassignment. Ambiguous sibling identities can
        # remain unresolved, and compatible pieces have already been joined.
        rank = sorted(np.flatnonzero(eligible), key=lambda j: (w @ strengths[:, j], len(groups[j])), reverse=True)
        keep = []
        for j in rank:
            if all(_sibling(j, k, models, P, groups, sec, Y, ch, lr, unanimous) for k in keep):
                keep.append(j)
                labels[groups[j]] = j
        if keep and not donor.any():
            for j in np.flatnonzero((w @ bg >= .94) & ~eligible):
                public[groups[j]] = True
    report_fitted_reference(fitted.copy())
    report_membership('confirmed', labels.copy())
    labels[donor | public] = -1
    use_label = labels >= 0
    labels[use_label] = np.unique(labels[use_label], return_inverse=True)[1]
    return labels, public

MEMBERSHIP_POLICY = 'pairwise_links'
