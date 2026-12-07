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
    x = x - x.mean(axis=0)
    return np.sqrt(weight / x.shape[1]) * np.clip(x / np.maximum(x.std(axis=0), floor), -4, 4)


def _cut(f, graph, minimum):
    n = len(f)
    if n < 2 * minimum:
        return [np.arange(n)]
    f = f - f.mean(axis=0)
    baseline = float(np.sum(f * f))
    if graph is None:
        nn = NearestNeighbors(n_neighbors=2).fit(f)
        noise = float(np.median(nn.kneighbors(f)[0][:, 1] ** 2))
    else:
        i, j = graph.nonzero()
        noise = float(np.median(np.sum((f[i] - f[j]) ** 2, axis=1))) if len(i) else 0.
    cost = max(.023 * n, .026 * baseline, .65 * noise * np.log1p(n))
    # Both terms are sums of weighted squared distances. The entire one-group
    # residual is an upper bound on the improvement from any extra groups.
    if baseline <= cost:
        return [np.arange(n)]
    children = AgglomerativeClustering(n_clusters=None, distance_threshold=0., linkage='ward',
        connectivity=graph, compute_full_tree=True).fit(f).children_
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
        loss[u] = loss[a] + loss[b] + na * nb / size[u] * np.sum((mean[a] - mean[b]) ** 2)
        best[u] = loss[u] + cost
        if min(na, nb) >= minimum and loss[u] > cost and best[a] + best[b] < best[u]:
            best[u] = best[a] + best[b]
            split[u] = True
    groups, stack = [], [2 * n - 2]
    while stack:
        u = stack.pop()
        if split[u]:
            stack.extend(children[u - n].tolist())
        else:
            leaves, todo = [], [u]
            while todo:
                v = todo.pop()
                if v < n:
                    leaves.append(v)
                else:
                    todo.extend(children[v - n].tolist())
            groups.append(np.array(sorted(leaves), dtype=int))
    return groups


def _rows(rows, p):
    lengths = np.array([len(r) for r in rows], dtype=int)
    jj = np.concatenate(rows) if len(rows) else np.empty(0, dtype=int)
    return sparse.csr_matrix((np.ones(len(jj)), jj, np.r_[0, np.cumsum(lengths)]), shape=(len(rows), p))


def _genome(chrom):
    p = len(chrom)
    lo, hi, win = [None] * p, [None] * p, []
    for c in np.unique(chrom):
        bins = np.flatnonzero(chrom == c)
        l = len(bins)
        r = max(2, min(5, l // 4))
        for j, b in enumerate(bins):
            lo[b] = bins[max(0, j - 1):j + 2]
            hi[b] = bins[max(0, j - r):j + r + 1]
        for width in sorted({2, 3, 5, 8, 13, 21, max(2, l // 2), l}):
            if not 2 <= width <= l:
                continue
            for j in sorted(set(range(0, l - width + 1, max(1, width // 4))) | {l - width}):
                win.append(bins[j:j + width])
    return _rows(lo, p), _rows(hi, p), _rows(win, p)


def _binmat(gbin, weights, p):
    ans = sparse.csr_matrix((weights, (gbin, np.arange(len(gbin)))), shape=(p, len(gbin)))
    ans.eliminate_zeros()
    return ans


def _same(a, b):
    return np.where(a * b > 0, np.minimum(np.abs(a), np.abs(b)), 0.)


def _populations(d, mass, cost, equivalent, background_cost):
    # A free population pays cost plus its weighted pair loss divided by its
    # mass. The fixed donor state pays point-to-donor loss, not a group fee.
    # No piece is removed before the optimizer has considered both states.
    original = d * mass[:, None] * mass[None, :]
    cross = original.copy()
    q = len(d)
    live = {i: [i] for i in range(q)}
    total = mass.copy()
    inside = np.zeros(q)
    normal = []
    eq = equivalent.copy()
    bc = background_cost.copy()
    while live:
        keys = np.array(list(live), dtype=int)
        t = total[keys]
        num = inside[keys]
        own = num / t
        gains = own[:, None] + own[None, :] + cost - (
            num[:, None] + num[None, :] + cross[np.ix_(keys, keys)]) / (t[:, None] + t[None, :])
        np.fill_diagonal(gains, -np.inf)
        i, j = np.unravel_index(np.argmax(gains), gains.shape)
        b = np.where(eq[keys], own + cost - bc[keys], -np.inf)
        k = int(np.argmax(b))
        if b[k] > max(1e-10, gains[i, j]):
            normal.extend(live.pop(keys[k]))
        elif gains[i, j] > 1e-10:
            a, h = keys[i], keys[j]
            inside[a] += inside[h] + cross[a, h]
            total[a] += total[h]
            bc[a] += bc[h]
            eq[a] &= eq[h]
            cross[a] += cross[h]
            cross[:, a] = cross[a]
            cross[a, a] = 0.
            live[a].extend(live.pop(h))
        else:
            break

    def value(group):
        if not group:
            return 0.
        return cost + .5 * original[np.ix_(group, group)].sum() / mass[group].sum()

    # Reconsider individual proposal pieces, not individual spots. A move
    # can fix an early merge or start a private population in one section.
    live[-1] = normal
    next_id = q
    for _ in range(3):
        changed = False
        for i in range(q):
            origin = next(k for k, g in live.items() if i in g)
            rest = [j for j in live[origin] if j != i]
            leave = -background_cost[i] if origin == -1 else value(rest) - value(live[origin])
            best, target = 0., origin
            if origin != -1 and equivalent[i] and leave + background_cost[i] < best:
                best, target = leave + background_cost[i], -1
            if leave + cost < best - 1e-10:
                best, target = leave + cost, next_id
            for k, g in live.items():
                if k == -1 or k == origin:
                    continue
                delta = leave + value(g + [i]) - value(g)
                if delta < best - 1e-10:
                    best, target = delta, k
            if target != origin:
                live[origin] = rest
                if origin != -1 and not rest:
                    del live[origin]
                live.setdefault(target, []).append(i)
                if target == next_id:
                    next_id += 1
                changed = True
        if not changed:
            break
    return [g for k, g in live.items() if k != -1], live[-1]


def _smooth_only(x, mask, xy, labels, genes):
    n = len(labels)
    levels, lab = np.unique(labels, return_inverse=True)
    if len(levels) < 2 or n < max(24, 4 * len(levels)) or np.sum(genes) < 4:
        return None
    m = mask[:, genes]
    y = np.log1p(x[:, genes])
    y = np.sum((y - np.sum(y * m, axis=0) / np.maximum(m.sum(axis=0), 1)) * m, axis=1)
    y /= np.maximum(m.sum(axis=1), 1)
    ok = m.sum(axis=1) >= max(2, .3 * m.shape[1])
    if ok.sum() < 24 or np.std(y[ok]) < .018:
        return None
    v = np.clip((xy - xy.mean(axis=0)) / np.maximum(xy.std(axis=0), 1e-8), -3, 3)
    span = np.maximum(np.ptp(v, axis=0), 1e-8)
    cell = np.clip((4 * (v - v.min(axis=0)) / span).astype(int), 0, 3)
    block = 4 * cell[:, 0] + cell[:, 1]
    fold = (cell[:, 0] + 3 * cell[:, 1]) % 4
    centers = np.array([v[block == b].mean(axis=0) for b in np.unique(block)])
    rbf = np.exp(-np.sum((v[:, None, :] - centers[None, :, :]) ** 2, axis=2) / (2 * .85 ** 2))
    t, s = v.T
    one = np.ones((n, 1))
    trend = np.column_stack((one, t, s, .5 * t * t, .5 * t * s, .5 * s * s, rbf))
    step = np.eye(len(levels))[lab]
    designs = [one, np.column_stack((one, step)), trend, np.column_stack((trend, step))]
    errors = np.zeros(4)
    tested = 0
    splits = 0
    for k in np.unique(fold[ok]):
        tr = ok & (fold != k)
        count = np.bincount(lab[tr], minlength=len(levels))
        te = ok & (fold == k) & (count[lab] >= 3)
        if tr.sum() < 12 or te.sum() < 3:
            continue
        tested += te.sum()
        splits += 1
        for j, a in enumerate(designs):
            penalty = np.full(a.shape[1], 1.3)
            penalty[0] = 1e-6
            b = np.linalg.solve(a[tr].T @ a[tr] + np.diag(penalty), a[tr].T @ y[tr])
            errors[j] += np.sum((y[te] - a[te] @ b) ** 2)
    if splits < 2 or tested < .55 * ok.sum():
        return None
    null, step_error, smooth, both = errors
    gain = null - smooth
    if max(null - step_error, gain) < .025 * max(null, 1e-9):
        return None
    return bool(gain > .025 * null and smooth <= step_error + .12 * gain
                and smooth - both <= max(.008 * null, .18 * gain))


def partition(obs):
    x0 = np.asarray(obs['counts'], dtype=float)
    n = len(obs['spot_ids'])
    ref = np.asarray(obs['reference_mask'], dtype=bool).copy()
    fit = np.zeros(n, dtype=bool)
    proposed = np.full(n, -1, dtype=np.int64)
    out = proposed.copy()

    def done():
        out[ref] = -1
        report_fitted_reference(fit.copy())
        report_membership('confirmed', out.copy())
        return out, ref

    m0 = np.asarray(obs['count_mask'], dtype=bool) & np.isfinite(x0) & (x0 >= 0)
    x0 = np.where(m0, x0, 0.)
    g0 = np.asarray(obs['gene_to_bin'], dtype=int)
    chroms = np.asarray(obs['bin_chromosomes'])
    mapped = (g0 >= 0) & (g0 < len(chroms))
    library = x0.sum(axis=1) / np.maximum(m0.sum(axis=1), 1)
    use = (library > 0) & (m0[:, mapped].sum(axis=1) >= max(3, .14 * mapped.sum()))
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
    chrom = chroms[bins]
    p = len(bins)
    lo, hi, w = _genome(chrom)
    m = m0[:, keep]
    size = np.maximum(library / np.median(library[use]), .07)
    x = x0[:, keep] / size[:, None]
    mu = x[use].sum(axis=0) / np.maximum(m[use].sum(axis=0), 1)
    x = np.minimum(x, 6. + 10. * mu)
    mu = x[use].sum(axis=0) / np.maximum(m[use].sum(axis=0), 1)
    weights = np.sqrt(mu / (mu + .35))
    fold_b = np.zeros(len(mu), dtype=bool)
    order = np.lexsort((mu, gbin))
    bounds = np.r_[0, np.cumsum(np.bincount(gbin, minlength=p))]
    single = np.diff(bounds) == 1
    for b in range(p):
        fold_b[order[bounds[b]:bounds[b + 1]][1::2]] = True
    for c in np.unique(chrom):
        for b in np.flatnonzero((chrom == c) & single)[1::2]:
            fold_b[order[bounds[b]]] = True
    ba = _binmat(gbin, weights * ~fold_b, p)
    bb = _binmat(gbin, weights * fold_b, p)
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
                den = np.maximum(np.asarray(smoother.sum(axis=1)), 1e-8)
                sm = (smoother @ ff) / den
                broad = (smoother @ sm) / den
                ff = .34 * ff + .46 * sm + .20 * broad
                kk = min(8, k)
                rr = np.repeat(np.arange(len(idx)), kk)
                graph = sparse.csr_matrix((np.ones(len(rr)), (rr, nei[:, :kk].ravel())), shape=smoother.shape)
                graph = graph.maximum(graph.T)
                graph.setdiag(0)
                graph.eliminate_zeros()
                # Dividing each standardized block by sqrt(column count)
                # makes .24 and .76 weights on blocks, not on each column.
                f = np.column_stack((_block(xy[idx], .24, 1e-8), _block(ff, .76, .23)))
            else:
                f = _block(ff, 1., .28)
            minimum = max(3, min(18, int(np.ceil(.022 * len(idx)))))
            for members in _cut(f, graph, minimum):
                spots = idx[members]
                proposed[spots] = len(regions)
                regions.append(spots)
                origins.append(s)
    report_membership('proposed', proposed.copy())
    if not regions or not w.shape[0]:
        return done()

    pseudo = .15 * mu + .055

    def center(z):
        return z - np.median(z, axis=-1, keepdims=True)

    def pool(idx):
        count = m[idx].sum(axis=0)
        rate = (x[idx].sum(axis=0) + 1.5 * mu) / (count + 1.5)
        return center(np.log2((rate + pseudo) / (mu + pseudo)))

    presence = np.asarray(all_bins.sum(axis=1)).ravel()
    adjustments = {}
    for s in np.unique(section[use]):
        z = pool(np.flatnonzero(use & (section == s)))
        bn = (all_bins @ z) / np.maximum(presence, 1e-8)
        # Only remove within-bin shifts, not the section's broad dosage profile.
        adjustments[s] = .65 * np.clip(z - bn[gbin], -.65, .65)
    orig = np.asarray(origins)
    adj = np.array([adjustments[s] for s in orig])
    raw = center(np.array([pool(r) for r in regions]) - adj)
    q = len(raw)
    donors = np.flatnonzero(use & ref)
    anchored = bool(len(donors))
    offsets = np.zeros_like(raw)
    if anchored:
        fit[donors] = True
        ds, dc = np.unique(section[donors], return_counts=True)
        glob = pool(donors) - np.average([adjustments[s] for s in ds], axis=0, weights=dc)
        for s in np.unique(orig):
            local = donors[section[donors] == s]
            strength = len(local) / (len(local) + 8.)
            anchor = (1 - strength) * glob + strength * (pool(local) - adjustments[s]) if len(local) else glob
            offsets[orig == s] = anchor
    dr = center(raw - offsets)
    da = np.asarray(ba.sum(axis=1)).ravel()[:, None]
    db = np.asarray(bb.sum(axis=1)).ravel()[:, None]
    qa, qb = (da > 0).astype(float), (db > 0).astype(float)
    ga = np.diff(ba.indptr)[:, None]
    gb = np.diff(bb.indptr)[:, None]
    length = np.asarray(w.sum(axis=1)).ravel()
    wa, wb = w @ qa, w @ qb
    wg1, wg2 = w @ ga, w @ gb
    valid = ((wa >= .40 * length[:, None]) & (wb >= .40 * length[:, None]) &
             (wg1 >= 3) & (wg2 >= 3) & (wg1 + wg2 >= 8)).ravel()
    if not np.any(valid):
        return done()
    vrows = np.flatnonzero(valid)
    vw = w[vrows]
    va, vb = wa[valid], wb[valid]

    def views(z):
        zz = np.clip(z, -.95, .95)
        a = ba @ zz.T / np.maximum(da, 1e-9)
        b = bb @ zz.T / np.maximum(db, 1e-9)
        return (vw @ a / va).T, (vw @ b / vb).T

    a, b = views(dr)
    # Learn which windows distinguish populations. A window must change in
    # both gene sets. Near-duplicate genomic footprints do not get extra votes.
    relevance = _same(a, b).max(axis=0) if anchored else np.zeros(len(vrows))
    for i in range(1, q):
        peak = _same(a[i] - a[:i], b[i] - b[:i])
        peak *= np.where(orig[i] == orig[:i], 1., .93)[:, None]
        relevance = np.maximum(relevance, peak.max(axis=0))
    fold_noise = _rms(((a - b) - np.median(a - b, axis=0)) .T) if q > 1 else np.abs(a[0] - b[0])
    quality = relevance * np.sqrt(np.minimum(length[valid], 12.)) / np.maximum(.10, .045 + fold_noise)
    chosen = []
    for j in np.argsort(-quality, kind='stable'):
        if quality[j] <= 0 or (chosen and quality[j] < .19 * quality[chosen[0]]):
            break
        js = vw.getrow(j).indices
        duplicate = False
        for k in chosen:
            ks = vw.getrow(k).indices
            overlap = len(np.intersect1d(js, ks, assume_unique=True))
            if overlap > .48 * (len(js) + len(ks) - overlap):
                duplicate = True
                break
        if not duplicate:
            chosen.append(j)
        if len(chosen) >= min(28, max(6, 2 * int(np.ceil(np.sqrt(p))))):
            break
    fw = np.full(len(vrows), .22 / len(vrows))
    if chosen:
        fw[chosen] += .78 / len(chosen)
    fw /= fw.sum()

    def metric(u, v):
        # Cross-products estimate reproducible squared departure, without
        # counting disagreement between the disjoint gene sets as signal.
        repeat = np.maximum(0., (u * v) @ fw)
        average = (.25 * (u + v) ** 2) @ fw
        peak = _same(u, v).max(axis=-1)
        loss = .82 * repeat + .18 * average + .28 * np.maximum(peak - .045, 0.) ** 2
        return loss, peak

    pair = np.zeros((q, q))
    for i in range(1, q):
        pair[i, :i] = pair[:i, i] = metric(a[i] - a[:i], b[i] - b[:i])[0]
    uncertainty = np.minimum(.12, np.sqrt((.25 * (a - b) ** 2) @ fw))
    reg_n = np.array([len(r) for r in regions], dtype=float)
    mass = np.clip(np.sqrt(reg_n / np.median(reg_n)), .5, 1.8)
    cost = (.046 + .32 * min(.080, float(np.median(uncertainty)))) ** 2
    zero = np.zeros(q)
    equivalent = np.zeros(q, dtype=bool)
    if anchored:
        zero, pk = metric(a, b)
        equivalent = (np.sqrt(zero) < .057 + .16 * uncertainty) & (pk < .101 + .18 * uncertainty)
        shifted = (np.sqrt(zero) > .073 + .12 * uncertainty) & (pk > .105)
        # Soft incompatibility is part of the joint objective, not a deletion.
        pair += 2.1 * cost * (equivalent[:, None] & shifted[None, :] | shifted[:, None] & equivalent[None, :])
    pieces, background = _populations(pair, mass, cost, equivalent, .78 * mass * zero)
    if background:
        ref[np.concatenate([regions[i] for i in background])] = True
    if not pieces:
        return done()
    joined = [np.concatenate([regions[i] for i in ids]) for ids in pieces]
    npop = len(joined)
    jsects = [set(orig[ids]) for ids in pieces]
    jraw = center(np.array([pool(r) - np.average(adj[ids], axis=0, weights=reg_n[ids])
                            for r, ids in zip(joined, pieces)]))
    hypotheses = np.empty(0, dtype=int)
    ambiguous = False
    if anchored:
        jd = center(jraw - np.array([np.average(offsets[ids], axis=0, weights=reg_n[ids]) for ids in pieces]))
    else:
        # Compare intact regional states by the burden of replicated changes
        # needed to explain the other states. A large state gets no size vote.
        ua, ub = views(jraw)
        dp = np.zeros((npop, npop))
        edits = dp.copy()
        for i in range(1, npop):
            aa, ab = ua[i] - ua[:i], ub[i] - ub[:i]
            dp[i, :i] = dp[:i, i] = np.sqrt(metric(aa, ab)[0])
            excess = np.maximum(_same(aa, ab) - .032, 0.)
            edits[i, :i] = edits[:i, i] = np.mean(-np.expm1(-excess / .095), axis=1)
        distinct = 1. / np.exp(-.5 * (dp / .060) ** 2).sum(axis=1)
        burden = edits @ distinct / distinct.sum()
        loss = burden + .26 * _rms(.5 * (ua - ub))
        best = int(np.argmin(loss))
        hypotheses = np.flatnonzero(loss <= loss[best] + .015 + .09 * burden[best])
        hw = distinct[hypotheses] * np.exp(-(loss[hypotheses] - loss[best]) / .014)
        hw /= hw.sum()
        ambiguous = bool(np.max(dp[np.ix_(hypotheses, hypotheses)]) > .064)
        for h in hypotheses:
            fit[joined[h]] = True
        # The mask traces the support of this virtual baseline; these regions
        # are not declared normal or removed from clone discovery on that basis.
        jd = center(jraw - hw @ jraw[hypotheses])

    ca, cb = views(jd)
    zd, pk = metric(ca, cb)
    dist = np.sqrt(zd)
    unc = np.minimum(.12, np.sqrt((.25 * (ca - cb) ** 2) @ fw))
    bg = (dist < .047 + .14 * unc) & (pk < .080)
    votes = np.ones(npop)
    if not anchored:
        hd = np.empty((npop, len(hypotheses)))
        hp = np.empty_like(hd)
        hv = np.empty_like(hd, dtype=bool)
        for k, h in enumerate(hypotheses):
            ha, hb = views(center(jraw - jraw[h]))
            hh, hp[:, k] = metric(ha, hb)
            hd[:, k] = np.sqrt(hh)
            hv[:, k] = (hd[:, k] >= .051 + .11 * unc) & (hp[:, k] >= .067)
        votes = hv @ hw
        bg &= (hd.max(axis=1) < .061) & (hp.max(axis=1) < .090)
    elif np.any(bg):
        ref[np.concatenate([joined[i] for i in np.flatnonzero(bg)])] = True

    # Test whole-tissue evidence on population-versus-baseline contrasts and
    # on baseline-cancelling differences. No sibling is required to pass this
    # family-wide threshold independently to keep its membership.
    tests = list(jd)
    pairs = {}
    for i in range(npop):
        for j in range(i):
            if (jsects[i] & jsects[j]) or not anchored:
                if np.sqrt(metric(ca[i] - ca[j], cb[i] - cb[j])[0]) >= .044:
                    pairs[i, j] = len(tests)
                    tests.append(center(jd[i] - jd[j]))
    contrasts = np.asarray(tests)
    cap = np.clip(2.8 * np.median(np.abs(contrasts), axis=1), .27, 1.2)
    clipped = np.clip(contrasts, -cap[:, None], cap[:, None])
    za = (ba @ clipped.T) / np.maximum(da, 1e-9)
    zb = (bb @ clipped.T) / np.maximum(db, 1e-9)
    zbins = (za * da + zb * db) / np.maximum(da + db, 1e-9)
    scale = np.maximum(.062, _rms(zbins.T))
    cbins = _binmat(gbin, np.ones(len(gbin)), p)
    above = vw @ (cbins @ (contrasts.T > .015).astype(float))
    below = vw @ (cbins @ (contrasts.T < -.015).astype(float))
    wl = length[valid, None]

    def scan(order, observed):
        an, bn = vw @ qa[order], vw @ qb[order]
        am = (vw @ za[order]) / np.maximum(an, 1)
        bm = (vw @ zb[order]) / np.maximum(bn, 1)
        g1, g2 = vw @ ga[order], vw @ gb[order]
        ok = (an >= .40 * wl) & (bn >= .40 * wl) & (g1 >= 3) & (g2 >= 3) & (g1 + g2 >= 8)
        if observed:
            ok &= np.where(am >= 0, above, below) >= .58 * (g1 + g2)
        amp = np.where(ok, _same(am, bm), 0.)
        z = amp * np.sqrt(np.minimum(wl, 2 * np.minimum(an, bn))) / scale
        return np.where(amp >= .077, z, 0.), amp

    zmat, amat = scan(np.arange(p), True)
    best_w = zmat.argmax(axis=0)
    cols = np.arange(len(tests))
    zz = zmat[best_w, cols]
    amplitude = amat[best_w, cols]
    gate_eligible = (zz >= 1.88) & (amplitude >= .088)
    if not np.any(gate_eligible):
        return done()
    indiv = np.ones(len(tests))
    family = np.ones(len(tests))
    # Shuffling bins jointly preserves cross-gene-set agreement. The maxima
    # are calibration scores for RNA localization, not proof of DNA dosage.
    rng = np.random.default_rng(3167)
    for _ in range(63):
        null = scan(rng.permutation(p), False)[0].max(axis=0)
        indiv += null >= zz - 1e-12
        family += null.max() >= zz - 1e-12
    indiv /= 64.
    family /= 64.
    passed = gate_eligible & (family <= .047)
    if not np.any(passed):
        return done()

    supporting = (zz[:npop] >= 1.55) & (indiv[:npop] <= .14) & (amplitude[:npop] >= .081)
    corroborated = supporting.copy()
    for (i, j), k in pairs.items():
        if passed[k]:
            corroborated[i] = corroborated[j] = True
    mid = .5 * (ca + cb) * np.sqrt(fw)
    for i in range(npop):
        if corroborated[i] or bg[i]:
            continue
        for j in np.flatnonzero(supporting & ~bg):
            cosine = (mid[i] @ mid[j]) / max(np.linalg.norm(mid[i]) * np.linalg.norm(mid[j]), 1e-9)
            if cosine >= .67 and pk[i] >= .069:
                corroborated[i] = True
                break
    keep_group = (~bg) & corroborated & ((dist >= .049 + .12 * unc) | (amplitude[:npop] >= .092))
    if not anchored:
        if ambiguous:
            keep_group &= votes >= .48
            if MEMBERSHIP_POLICY == 'anchor_consensus':
                keep_group &= (votes >= .77) & (supporting | (votes >= .90))
        else:
            keep_group &= votes >= .58
        # Only concentrated, near-equivalent anchors can be public normals.
        # Ambiguity is abstention, not a normal label.
        if not ambiguous and npop >= 2 and hw.max() >= .83 and np.any(keep_group) and np.any(bg):
            ref[np.concatenate([joined[i] for i in np.flatnonzero(bg)])] = True

    if MEMBERSHIP_POLICY == 'smooth_gate' and np.any(keep_group):
        lab = np.full(n, -1, dtype=int)
        for i, r in enumerate(joined):
            lab[r] = i
        lab[ref & use] = npop
        # Select nonredundant supported windows; test held-out spatial blocks
        # on fold B. The only possible change is specimen-wide abstention.
        windows = []
        for k in np.argsort(-zz, kind='stable'):
            if not passed[k]:
                continue
            win = vw.getrow(best_w[k]).indices
            if all(len(np.intersect1d(win, old, assume_unique=True)) < .55 * min(len(win), len(old)) for old in windows):
                windows.append(win)
            if len(windows) >= 4:
                break
        smooth_checks = []
        for win in windows:
            genes = fold_b & np.isin(gbin, win)
            for s in np.unique(section[use & geo]):
                idx = np.flatnonzero((section == s) & use & geo & (lab >= 0))
                result = _smooth_only(x[idx], m[idx], xy[idx], lab[idx], genes)
                if result is not None:
                    smooth_checks.append(result)
        if smooth_checks and all(smooth_checks):
            return done()

    for label, i in enumerate(np.flatnonzero(keep_group)):
        idx = joined[i]
        out[idx[~ref[idx]]] = label
    return done()

MEMBERSHIP_POLICY = 'anchor_consensus'
