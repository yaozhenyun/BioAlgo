import numpy as np
from scipy import sparse
from sklearn.cluster import AgglomerativeClustering
from sklearn.neighbors import NearestNeighbors

MEMBERSHIP_POLICY = 'joint'


def report_membership(name, labels):
    pass


def report_fitted_reference(mask):
    pass


def _rms(x):
    return np.sqrt(np.mean(x * x, axis=-1))


def _block(x, weight, floor):
    if not x.shape[1]:
        return x
    x = x - x.mean(axis=0)
    return np.sqrt(weight / x.shape[1]) * np.clip(x / np.maximum(x.std(axis=0), floor), -4, 4)


def _tree_cut(f, graph, minimum):
    n = len(f)
    if n < 2 * minimum:
        return [np.arange(n)]
    f = f - f.mean(axis=0)
    baseline = float(np.sum(f * f))
    if graph is None:
        nn = NearestNeighbors(n_neighbors=2).fit(f)
        noise = float(np.median(nn.kneighbors(f, return_distance=True)[0][:, 1] ** 2))
    else:
        a, b = graph.nonzero()
        noise = float(np.median(np.sum((f[a] - f[b]) ** 2, axis=1))) if len(a) else 0.
    # SSE and cost are both sums of weighted squared distances. Even a
    # perfect fit cannot save more than baseline by introducing another group.
    cost = max(.023 * n, .026 * baseline, .65 * noise * np.log1p(n))
    if baseline <= cost:
        return [np.arange(n)]
    children = AgglomerativeClustering(n_clusters=None, distance_threshold=0.,
        linkage='ward', connectivity=graph, compute_full_tree=True).fit(f).children_
    size = np.ones(2 * n - 1, dtype=int)
    mean = np.zeros((2 * n - 1, f.shape[1]))
    mean[:n] = f
    loss = np.zeros(2 * n - 1)
    best = np.full(2 * n - 1, cost)
    split = np.zeros(2 * n - 1, dtype=bool)
    for u, (a, b) in enumerate(children, n):
        na, nb = size[a], size[b]
        size[u] = na + nb
        mean[u] = (na * mean[a] + nb * mean[b]) / size[u]
        loss[u] = loss[a] + loss[b] + (na * nb / size[u]) * np.sum((mean[a] - mean[b]) ** 2)
        best[u] = loss[u] + cost
        # loss[u] is also an upper bound on improvement over leaving u intact.
        if min(na, nb) >= minimum and loss[u] > cost and best[a] + best[b] < best[u]:
            best[u] = best[a] + best[b]
            split[u] = True
    groups, stack = [], [2 * n - 2]
    while stack:
        u = stack.pop()
        if split[u]:
            stack.extend(children[u - n].tolist())
            continue
        leaves, todo = [], [u]
        while todo:
            v = todo.pop()
            if v < n:
                leaves.append(v)
            else:
                todo.extend(children[v - n].tolist())
        groups.append(np.array(sorted(leaves), dtype=int))
    return groups


def _mat(rows, p):
    lengths = np.array([len(row) for row in rows], dtype=int)
    jj = np.concatenate(rows) if len(rows) else np.empty(0, dtype=int)
    return sparse.csr_matrix((np.ones(len(jj)), jj, np.r_[0, np.cumsum(lengths)]), shape=(len(rows), p))


def _genome(chrom):
    p = len(chrom)
    lo, hi = [None] * p, [None] * p
    rows, wc = [], []
    for c in np.unique(chrom):
        bins = np.flatnonzero(chrom == c)
        l = len(bins)
        for j, b in enumerate(bins):
            lo[b] = bins[max(0, j - 1):j + 2]
            r = max(2, min(5, l // 4))
            hi[b] = bins[max(0, j - r):j + r + 1]
        widths = sorted(set([2, 3, 5, 8, 13, 21, max(2, l // 2), l]))
        for w in widths:
            if w < 2 or w > l:
                continue
            for j in sorted(set(range(0, l - w + 1, max(1, w // 4))) | {l - w}):
                rows.append(bins[j:j + w])
                wc.append(c)
    return _mat(lo, p), _mat(hi, p), _mat(rows, p), np.asarray(wc)


def _mix(a, den, matrix):
    return (matrix @ (a * den)) / np.maximum(matrix @ den, 1e-9)


def _binmat(gbin, weights, p):
    return sparse.csr_matrix((weights, (gbin, np.arange(len(gbin)))), shape=(p, len(gbin)))


def _summaries(d, ba, bb, lo, hi):
    da = np.asarray(ba.sum(axis=1)).ravel()[:, None]
    db = np.asarray(bb.sum(axis=1)).ravel()[:, None]
    a = ba @ d.T / np.maximum(da, 1e-9)
    b = bb @ d.T / np.maximum(db, 1e-9)
    v = (a * da + b * db) / np.maximum(da + db, 1e-9)
    return a, b, da, db, v


def _shape(a, b, da, db, v, lo, hi):
    den = (da + db > 0).astype(float)
    za, zb = (da > 0).astype(float), (db > 0).astype(float)
    f = np.concatenate([np.sqrt(.70) * _mix(v, den, lo), np.sqrt(.30) * _mix(v, den, hi)], axis=0).T
    both = ((lo @ za > 0) & (lo @ zb > 0)).ravel()
    diff = (_mix(a, za, lo) - _mix(b, zb, lo)).T
    if np.any(both):
        uncertainty = np.clip(.012 + .36 * _rms(diff[:, both]), .018, .080)
    else:
        uncertainty = np.full(len(f), .080)
    return f, uncertainty


def _signed_min(a, b):
    return np.where(a * b > 0, np.minimum(np.abs(a), np.abs(b)), 0.)


def _screen(d, ba, bb, lo, hi, w, gbin, permute=True):
    m = len(d)
    if m == 0 or w.shape[0] == 0:
        return np.zeros(m), np.ones(m), np.ones(m), np.full(m, -1, dtype=int), np.empty((w.shape[0], m))
    # A few large expression changes cannot stand in for a broad dosage shift.
    cap = np.clip(2.8 * np.median(np.abs(d), axis=1), .27, 1.2)
    dc = np.clip(d, -cap[:, None], cap[:, None])
    a, b, da, db, v = _summaries(dc, ba, bb, lo, hi)
    qa, qb = (da > 0).astype(float), (db > 0).astype(float)
    length = np.asarray(w.sum(axis=1)).ravel()[:, None]
    scale = np.maximum(.062, np.sqrt(np.mean(v * v, axis=0)))
    ga = np.asarray((ba != 0).sum(axis=1)).ravel()[:, None]
    gb = np.asarray((bb != 0).sum(axis=1)).ravel()[:, None]
    signed_counts = _binmat(gbin, np.ones(len(gbin)), len(a))
    above = w @ (signed_counts @ (d.T > .015).astype(float))
    below = w @ (signed_counts @ (d.T < -.015).astype(float))

    def window(order, observed):
        na, nb = w @ qa[order], w @ qb[order]
        av = (w @ a[order]) / np.maximum(na, 1)
        bv = (w @ b[order]) / np.maximum(nb, 1)
        n1, n2 = w @ ga[order], w @ gb[order]
        amp = _signed_min(av, bv)
        valid = (na >= .40 * length) & (nb >= .40 * length) & (n1 >= 3) & (n2 >= 3) & (n1 + n2 >= 8)
        if observed:
            valid = valid & (np.where(av >= 0, above, below) >= .58 * (n1 + n2))
        amp = np.where(valid, amp, 0.)
        z = amp * np.sqrt(np.minimum(length, 2 * np.minimum(na, nb))) / scale
        return np.where(amp >= .077, z, 0.), amp

    z, amp = window(np.arange(len(a)), True)
    peak = np.argmax(z, axis=0)
    zs = z[peak, np.arange(m)]
    peak[zs == 0] = -1
    individual = np.ones(m)
    family = np.ones(m)
    if permute and np.any(zs > 0):
        # Matched bin shuffles preserve split-gene concordance and the same
        # scan is performed over every contrast. The family null takes its max.
        # Fixed generator is internal Monte Carlo integration, not input metadata.
        rng = np.random.default_rng(3167)
        for _ in range(63):
            null, _ = window(rng.permutation(len(a)), False)
            top = null.max(axis=0)
            individual += top >= zs - 1e-12
            family += top.max() >= zs - 1e-12
        individual /= 64.
        family /= 64.
    return zs, individual, family, peak, amp


def _distance(a, b):
    d = np.abs(a - b)
    return float(_rms(d) + .19 * np.quantile(d, .90))


def _joint_pieces(f, u, section, anchored):
    # Complete-link compatibility permits multiple pieces in either section,
    # but does not allow a chain of uncertain matches to bridge distinct states.
    n = len(f)
    pair = np.full((n, n), np.inf)
    for i in range(n):
        for j in range(i):
            if anchored[i] * anchored[j] == -1:
                continue
            d = _distance(f[i], f[j])
            tol = .044 + .58 * np.hypot(u[i], u[j])
            if section[i] != section[j]:
                e, g = _rms(f[i]), _rms(f[j])
                cosine = np.mean(f[i] * f[j]) / max(e * g, 1e-8)
                if max(e, g) > .085 and (min(e, g) < .036 or cosine < .62):
                    continue
                tol *= 1.08
            pair[i, j] = pair[j, i] = d / tol
    live = {i: [i] for i in range(n)}
    while live:
        i, j = np.unravel_index(np.argmin(pair), pair.shape)
        if pair[i, j] > 1.:
            break
        live[i].extend(live.pop(j))
        pair[i] = np.maximum(pair[i], pair[j])
        pair[:, i] = pair[i]
        pair[j, :] = pair[:, j] = np.inf
        pair[i, i] = np.inf
    return list(live.values())


def _cv_smooth_only(x, mask, xy, labs, genes):
    # Does the held-out gene signal predict like a smooth ramp rather than
    # receiving additional predictive support from the piecewise boundaries?
    uu, inv = np.unique(labs, return_inverse=True)
    n = len(labs)
    if len(uu) < 3 or n < max(35, 7 * len(uu)) or np.sum(genes) < 5:
        return False
    y = np.log1p(x[:, genes])
    m = mask[:, genes]
    gene_mean = np.sum(y * m, axis=0) / np.maximum(m.sum(axis=0), 1)
    y = np.sum((y - gene_mean) * m, axis=1) / np.maximum(m.sum(axis=1), 1)
    if np.std(y) < .02:
        return False
    v = np.clip((xy - xy.mean(axis=0)) / np.maximum(xy.std(axis=0), 1e-8), -3, 3)
    t, s = v.T
    intercept = np.ones((n, 1))
    trend = np.column_stack((intercept, t, s, t * t, t * s, s * s))
    region = np.eye(len(uu))[inv, 1:]
    designs = [intercept, np.column_stack((intercept, region)), trend,
               np.column_stack((trend, region))]
    order = np.lexsort((s, t))
    fold = np.empty(n, dtype=int)
    fold[order] = np.arange(n) % 3
    errors = np.zeros(4)
    for k in range(3):
        tr = fold != k
        for j, a in enumerate(designs):
            b = np.linalg.solve(a[tr].T @ a[tr] + .6 * np.eye(a.shape[1]), a[tr].T @ y[tr])
            errors[j] += np.sum((y[~tr] - a[~tr] @ b) ** 2)
    signal = errors[0] - errors[1]
    return signal > .025 * errors[0] and errors[2] <= errors[1] + .04 * signal and errors[2] - errors[3] < .12 * signal


def partition(obs):
    x0 = np.asarray(obs['counts'], dtype=float)
    n = len(obs['spot_ids'])
    ref = np.asarray(obs['reference_mask'], dtype=bool).copy()
    fit = np.zeros(n, dtype=bool)
    proposed = np.full(n, -1, dtype=np.int64)
    out = proposed.copy()

    def done():
        report_fitted_reference(fit.copy())
        report_membership('confirmed', out.copy())
        # No forced nearest-centroid reassignment: supported original pieces
        # survive as full memberships; unresolved spots remain unresolved.
        return out, ref

    m0 = np.asarray(obs['count_mask'], dtype=bool) & np.isfinite(x0) & (x0 >= 0)
    x0 = np.where(m0, x0, 0.)
    g0 = np.asarray(obs['gene_to_bin'], dtype=int)
    chromosomes = np.asarray(obs['bin_chromosomes'])
    mapped = (g0 >= 0) & (g0 < len(chromosomes))
    library = x0.sum(axis=1) / np.maximum(m0.sum(axis=1), 1)
    coverage = m0[:, mapped].sum(axis=1)
    use = (library > 0) & (coverage >= max(3, .14 * mapped.sum()))
    if use.sum() < 5 or mapped.sum() < 8:
        report_membership('proposed', proposed.copy())
        return done()
    section = np.unique(np.asarray(obs['section_ids']), return_inverse=True)[1]
    xy = np.asarray(obs['coordinates'], dtype=float)
    geo = np.asarray(obs['spatial_valid_mask'], dtype=bool) & np.all(np.isfinite(xy), axis=1)
    keep = mapped & (m0[use].sum(axis=0) >= max(2, .10 * use.sum())) & (x0[use].sum(axis=0) > 0)
    if keep.sum() < 8:
        report_membership('proposed', proposed.copy())
        return done()
    bins, gbin = np.unique(g0[keep], return_inverse=True)
    chrom = chromosomes[bins]
    p = len(bins)
    lo, hi, w, wc = _genome(chrom)
    m = m0[:, keep]
    size = np.maximum(library / np.median(library[use]), .07)
    x = x0[:, keep] / size[:, None]
    mu = x[use].sum(axis=0) / np.maximum(m[use].sum(axis=0), 1)
    x = np.minimum(x, 6. + 10. * mu)
    mu = x[use].sum(axis=0) / np.maximum(m[use].sum(axis=0), 1)
    weights = np.sqrt(mu / (mu + .35))
    fold_b = np.zeros(len(mu), dtype=bool)
    # Interleave abundance ranks within a bin, and alternate singleton bins
    # along each chromosome. The proposal uses the first gene set.
    order = np.lexsort((mu, gbin))
    bounds = np.r_[0, np.cumsum(np.bincount(gbin, minlength=p))]
    single = np.zeros(p, dtype=bool)
    for b in range(p):
        js = order[bounds[b]:bounds[b + 1]]
        if len(js) == 1:
            single[b] = True
        else:
            fold_b[js[1::2]] = True
    for c in np.unique(chrom):
        for b in np.flatnonzero((chrom == c) & single)[1::2]:
            fold_b[order[bounds[b]]] = True
    ba = _binmat(gbin, weights * ~fold_b, p)
    bb = _binmat(gbin, weights * fold_b, p)
    ba.eliminate_zeros()
    bb.eliminate_zeros()
    all_bins = ba + bb

    y = np.log1p(x)
    base_y = y[use].sum(axis=0) / np.maximum(m[use].sum(axis=0), 1)
    y = (y - base_y) * m
    sd_y = np.sqrt(np.sum(y[use] ** 2, axis=0) / np.maximum(m[use].sum(axis=0), 1))
    y /= np.maximum(sd_y, .32)
    y -= (np.sum(y, axis=1) / np.maximum(m.sum(axis=1), 1))[:, None] * m
    numer = ba @ y.T
    denom = ba @ m.T.astype(float)
    gf = np.concatenate([(lo @ numer / np.maximum(lo @ denom, .25)).T,
                         (hi @ numer / np.maximum(hi @ denom, .25)).T], axis=1)
    regions, origins = [], []
    for s in np.unique(section[use & ~ref]):
        for spatial in (True, False):
            idx = np.flatnonzero(use & ~ref & (section == s) & (geo == spatial))
            if len(idx) < 3:
                continue
            ff = gf[idx]
            graph = None
            if spatial:
                k = min(len(idx), max(5, min(24, int(2 * np.sqrt(len(idx))))))
                dis, nei = NearestNeighbors(n_neighbors=k).fit(xy[idx]).kneighbors(xy[idx])
                aa = np.repeat(np.arange(len(idx)), k)
                h = np.maximum(dis[:, min(4, k - 1)], 1e-8)
                ker = np.exp(-.5 * np.minimum(dis / h[:, None], 8.) ** 2)
                smoother = sparse.csr_matrix((ker.ravel(), (aa, nei.ravel())), shape=(len(idx), len(idx)))
                sm = (smoother @ ff) / np.maximum(np.asarray(smoother.sum(axis=1)), 1e-8)
                broad = (smoother @ sm) / np.maximum(np.asarray(smoother.sum(axis=1)), 1e-8)
                ff = .34 * ff + .46 * sm + .20 * broad
                kk = min(8, k)
                rr = np.repeat(np.arange(len(idx)), kk)
                graph = sparse.csr_matrix((np.ones(len(rr)), (rr, nei[:, :kk].ravel())), shape=smoother.shape)
                graph = graph.maximum(graph.T)
                graph.setdiag(0)
                graph.eliminate_zeros()
                # The nominal squared-distance weights are .24 for coordinates
                # and .76 for all RNA columns together, not .76 per column.
                f = np.column_stack((_block(xy[idx], .24, 1e-8), _block(ff, .76, .23)))
            else:
                f = _block(ff, 1., .28)
            minimum = max(3, min(18, int(np.ceil(.022 * len(idx)))))
            for members in _tree_cut(f, graph, minimum):
                spots = idx[members]
                proposed[spots] = len(regions)
                regions.append(spots)
                origins.append(s)
    report_membership('proposed', proposed.copy())

    # Pooled rate differences, not pooled log spot counts, validate the
    # boundaries. Low-coverage genes shrink toward the specimen gene rate.
    pseudo = .15 * mu + .055

    def pool(idx):
        count = m[idx].sum(axis=0)
        rate = (x[idx].sum(axis=0) + 1.5 * mu) / (count + 1.5)
        z = np.log2((rate + pseudo) / (mu + pseudo))
        return z - np.median(z)

    donors = np.flatnonzero(use & ref)
    if len(donors):
        fit[donors] = True
    if not regions:
        return done()
    presence = np.asarray(all_bins.sum(axis=1)).ravel()
    adjustments = {}
    for s in np.unique(section[use]):
        z = pool(np.flatnonzero(use & (section == s)))
        bn = (all_bins @ z) / np.maximum(presence, 1e-8)
        # Remove within-bin technical shifts, not the section's chromosome signal.
        adjustments[s] = .65 * np.clip(z - bn[gbin], -.65, .65)
    orig = np.asarray(origins)
    raw = np.array([pool(r) - adjustments[s] for r, s in zip(regions, orig)])
    raw -= np.median(raw, axis=1)[:, None]
    q = len(raw)
    a, b, da, db, v = _summaries(raw, ba, bb, lo, hi)
    unref, noise = _shape(a, b, da, db, v, lo, hi)
    hypotheses = np.empty(0, dtype=int)
    ambiguous = False
    if len(donors):
        global_ref = pool(donors) - np.mean([adjustments[s] for s in section[donors]], axis=0)
        anchors = {}
        for s in np.unique(orig):
            local = donors[section[donors] == s]
            strength = len(local) / (len(local) + 5.)
            anchors[s] = ((1. - strength) * global_ref + strength * (pool(local) - adjustments[s])) if len(local) else global_ref
        d = raw - np.array([anchors[s] for s in orig])
    else:
        # A baseline should explain neutral segments in several populations,
        # not just represent a large region. Saturate the cost of large changes
        # and discount duplicated profiles when counting the regional states.
        pair = np.zeros((q, q))
        edit = np.zeros((q, q))
        for i in range(q):
            for j in range(i):
                pair[i, j] = pair[j, i] = _distance(unref[i], unref[j])
                excess = np.maximum(np.abs(unref[i] - unref[j]) - .037, 0.)
                edit[i, j] = edit[j, i] = np.mean(1. - np.exp(-excess / .09))
        wstate = 1. / np.sum(np.exp(-.5 * (pair / .066) ** 2), axis=1)
        burden = (edit @ wstate) / wstate.sum()
        loss = burden + .18 * noise
        best = np.argmin(loss)
        hypotheses = np.flatnonzero(loss <= loss[best] + .022 + .08 * burden[best])
        ambiguous = bool(np.any(pair[np.ix_(hypotheses, hypotheses)] > .079))
        hw = wstate[hypotheses] * np.exp(-(loss[hypotheses] - loss[best]) / .024)
        hw /= hw.sum()
        baseline = hw @ raw[hypotheses]
        # This is the union of the actual supports of a weighted regional
        # baseline. In the ambiguous case it is not a claim of discrete normals.
        for h in hypotheses:
            fit[regions[h]] = True
        d = raw - baseline
    d -= np.median(d, axis=1)[:, None]
    a, b, da, db, v = _summaries(d, ba, bb, lo, hi)
    f, u = _shape(a, b, da, db, v, lo, hi)
    anchor_status = np.zeros(q, dtype=int)
    if not ambiguous:
        norm = np.array([_distance(xi, np.zeros_like(xi)) for xi in f])
        anchor_status[norm < .042 + .20 * u] = -1
        anchor_status[norm > .100 + .45 * u] = 1
    pieces = _joint_pieces(f, u, orig, anchor_status)
    joined = [np.concatenate([regions[i] for i in ids]) for ids in pieces]
    reg_w = np.array([len(r) for r in regions], dtype=float)
    jraw = np.array([np.average(raw[ids], axis=0, weights=reg_w[ids]) for ids in pieces])
    jd = np.array([np.average(d[ids], axis=0, weights=reg_w[ids]) for ids in pieces])
    npop = len(joined)
    a, b, da, db, v = _summaries(jd, ba, bb, lo, hi)
    jf, ju = _shape(a, b, da, db, v, lo, hi)
    distance = np.array([_distance(xi, np.zeros_like(xi)) for xi in jf])
    jsects = [set(orig[ids]) for ids in pieces]
    tests = list(jd)
    # Include local differences even when the fitted normal is uncertain; a
    # poorly positioned baseline must not erase the specimen-level test.
    pair_tests = {}
    for i in range(npop):
        for j in range(i):
            if (jsects[i] & jsects[j]) or ambiguous:
                if _distance(jf[i], jf[j]) >= .041:
                    pair_tests[i, j] = len(tests)
                    tests.append(jd[i] - jd[j])
    z, individual, family, peak, amps = _screen(np.asarray(tests), ba, bb, lo, hi, w, gbin)
    amp = amps.max(axis=0) if amps.shape[0] else np.zeros(len(tests))
    strongest = int(np.argmin(family + .0001 / (1. + z)))
    has_cna = bool(family[strongest] <= .047 and z[strongest] >= 1.88 and amp[strongest] >= .088)

    bg = (distance < .044 + .22 * ju) & (amp[:npop] < .083)
    ambiguity_dist = None
    if ambiguous:
        ambiguity_dist = np.empty((npop, len(hypotheses)))
        for k, h in enumerate(hypotheses):
            dz = jraw - raw[h]
            a, b, da, db, v = _summaries(dz, ba, bb, lo, hi)
            fh, _ = _shape(a, b, da, db, v, lo, hi)
            ambiguity_dist[:, k] = [_distance(xi, np.zeros_like(xi)) for xi in fh]
        bg &= np.max(ambiguity_dist, axis=1) < .065
    for i in np.flatnonzero(bg):
        ref[joined[i]] = True
    if has_cna and npop >= 3 and peak[strongest] >= 0:
        # A common rank-one profile alone is not a veto: a genuine single CNA
        # lineage can be rank one. Require direct evidence of a smooth program
        # and apply this check only near the genomic decision boundary.
        centered = jf - jf.mean(axis=0)
        singular = np.linalg.svd(centered, compute_uv=False)
        rank_one = singular[0] ** 2 / max(np.sum(singular ** 2), 1e-12)
        if rank_one >= .90 and (family[strongest] > .016 or amp[strongest] < .126):
            win = w.getrow(peak[strongest]).indices
            genes = fold_b & np.isin(gbin, win)
            assigned = np.full(n, -1, dtype=int)
            for i, r in enumerate(joined):
                assigned[r] = i
            checks = []
            for s in np.unique(orig):
                idx = np.flatnonzero((section == s) & geo & (assigned >= 0))
                if len(np.unique(assigned[idx])) >= 3 and len(idx) >= 35:
                    checks.append(_cv_smooth_only(x[idx], m[idx], xy[idx], assigned[idx], genes))
            if checks and all(checks):
                has_cna = False
    if not has_cna:
        return done()

    # Specimen confirmation and population membership are separate. A piece
    # can inherit support from a coherent trunk or a corroborated regional
    # difference without having to rediscover the trunk in its own small pool.
    supporting = (amp[:npop] >= .088) & (individual[:npop] <= .105) & (z[:npop] >= 1.60)
    regional = supporting.copy()
    for (i, j), k in pair_tests.items():
        if family[k] <= .047 and z[k] >= 1.88:
            regional[i] = regional[j] = True
    for i in range(npop):
        if regional[i] or bg[i]:
            continue
        for j in np.flatnonzero(supporting & ~bg):
            correlation = np.mean(jf[i] * jf[j]) / max(_rms(jf[i]) * _rms(jf[j]), 1e-8)
            if correlation > .62 and distance[i] >= .053 + .20 * ju[i]:
                regional[i] = True
                break
    keep = ~bg & regional & ((distance > .052 + .20 * ju) | (amp[:npop] >= .093))
    if MEMBERSHIP_POLICY == 'contrast':
        # Each sibling must add something other than a rescaling of the shared
        # profile. Differences are tested on independently split genomic genes.
        accepted = []
        for i in np.argsort(-z[:npop]):
            if bg[i] or not supporting[i]:
                continue
            contrasts = []
            for j in accepted:
                shared = .5 * (jd[i] + jd[j])
                delta = jd[i] - jd[j]
                delta = delta - shared * (shared @ delta) / max(shared @ shared, 1e-9)
                contrasts.append(delta)
            if contrasts:
                zz, pp, _, _, aa = _screen(np.array(contrasts), ba, bb, lo, hi, w, gbin)
                if not aa.shape[0] or not np.all((zz >= 1.55) & (pp <= .125) & (aa.max(axis=0) >= .083)):
                    continue
            accepted.append(int(i))
        keep[:] = False
        keep[accepted] = True
    elif MEMBERSHIP_POLICY == 'robust_reference' and ambiguous:
        # A departure seen only from the average of competing normal profiles
        # is insufficient here. Leave reference-dependent groups unassigned.
        # Give each fitted reference state, not each duplicate piece, a vote.
        votes = (ambiguity_dist > (.061 + .20 * ju[:, None])) @ hw
        keep &= (votes >= .76) & (supporting | (votes >= .90))
    for label, i in enumerate(np.flatnonzero(keep)):
        idx = joined[i]
        out[idx[~ref[idx]]] = label
    return done()

MEMBERSHIP_POLICY = 'robust_reference'
