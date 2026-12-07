import numpy as np
from scipy import sparse
from sklearn.cluster import AgglomerativeClustering
from sklearn.neighbors import NearestNeighbors

MEMBERSHIP_POLICY = 'anchored_link'


def report_membership(name, labels):
    pass


def report_fitted_reference(mask):
    pass


def partition(obs):
    def rms(x):
        return np.sqrt(np.mean(x * x, axis=-1))

    def distance(a, b):
        t = np.abs(a - b)
        return rms(t) + .19 * np.quantile(t, .90, axis=-1)

    def block(x, weight, floor):
        z = (x - x.mean(axis=0)) / np.maximum(x.std(axis=0), floor)
        # After standardization this gives an entire block, not each column,
        # the indicated share of the nominal squared-distance budget.
        return np.sqrt(weight / x.shape[1]) * np.clip(z, -4., 4.)

    def tree_cut(f, graph, minimum):
        n = len(f)
        if n < 2 * minimum:
            return [np.arange(n)]
        f = f - f.mean(axis=0)
        baseline = float(np.sum(f * f))
        if graph is None:
            dd = NearestNeighbors(n_neighbors=2).fit(f).kneighbors(f)[0]
            noise = float(np.median(dd[:, 1] ** 2))
        else:
            a, b = graph.nonzero()
            noise = float(np.median(np.sum((f[a] - f[b]) ** 2, axis=1))) if len(a) else 0.
        cost = max(.023 * n, .026 * baseline, .65 * noise * np.log1p(n))
        # A second group costs cost in the same units as SSE. Even a perfect
        # multi-group fit cannot save more than the whole one-group SSE.
        if baseline <= cost:
            return [np.arange(n)]
        ch = AgglomerativeClustering(n_clusters=None, distance_threshold=0.,
             linkage='ward', connectivity=graph, compute_full_tree=True).fit(f).children_
        size = np.ones(2 * n - 1, dtype=int)
        mean = np.zeros((len(size), f.shape[1]))
        mean[:n] = f
        loss = np.zeros(len(size))
        best = np.full(len(size), cost)
        split = np.zeros(len(size), dtype=bool)
        for u, (a, b) in enumerate(ch, n):
            na, nb = size[a], size[b]
            size[u] = na + nb
            mean[u] = (na * mean[a] + nb * mean[b]) / size[u]
            loss[u] = loss[a] + loss[b] + (na * nb / size[u]) * np.sum((mean[a] - mean[b]) ** 2)
            best[u] = loss[u] + cost
            if min(na, nb) >= minimum and loss[u] > cost and best[a] + best[b] < best[u]:
                best[u] = best[a] + best[b]
                split[u] = True
        groups, pending = [], [2 * n - 2]
        while pending:
            u = pending.pop()
            if split[u]:
                pending.extend(ch[u - n])
                continue
            leaves, stack = [], [u]
            while stack:
                v = stack.pop()
                if v < n:
                    leaves.append(v)
                else:
                    stack.extend(ch[v - n])
            groups.append(np.array(sorted(leaves), dtype=int))
        return groups

    def row_matrix(rows, p):
        jj = np.concatenate(rows) if rows else np.empty(0, dtype=int)
        ptr = np.r_[0, np.cumsum([len(r) for r in rows])].astype(int)
        return sparse.csr_matrix((np.ones(len(jj)), jj, ptr), shape=(len(rows), p))

    x0 = np.asarray(obs['counts'], dtype=float)
    n = len(obs['spot_ids'])
    normal = np.asarray(obs['reference_mask'], dtype=bool).copy()
    fitted = np.zeros(n, dtype=bool)
    proposed = np.full(n, -1, dtype=np.int64)
    labels = proposed.copy()

    def finish():
        report_fitted_reference(fitted.copy())
        # These are the actual confirmed members. There is no subsequent
        # nearest-centroid reassignment or forced filling of unassigned spots.
        report_membership('confirmed', labels.copy())
        return labels, normal

    m0 = np.asarray(obs['count_mask'], dtype=bool) & np.isfinite(x0) & (x0 >= 0)
    x0 = np.where(m0, x0, 0.)
    cb = np.asarray(obs['bin_chromosomes'])
    g0 = np.asarray(obs['gene_to_bin'], dtype=int)
    mapped = (g0 >= 0) & (g0 < len(cb))
    lib = x0.sum(axis=1) / np.maximum(m0.sum(axis=1), 1)
    use = (lib > 0) & (m0[:, mapped].sum(axis=1) >= max(3, .14 * mapped.sum()))
    if use.sum() < 5 or mapped.sum() < 8:
        report_membership('proposed', proposed.copy())
        return finish()
    good = mapped & (m0[use].sum(axis=0) >= max(2, .10 * use.sum())) & (x0[use].sum(axis=0) > 0)
    if good.sum() < 8:
        report_membership('proposed', proposed.copy())
        return finish()
    sec = np.unique(np.asarray(obs['section_ids']), return_inverse=True)[1]
    xy = np.asarray(obs['coordinates'], dtype=float)
    geo = np.asarray(obs['spatial_valid_mask'], dtype=bool) & np.isfinite(xy).all(axis=1)
    bins, gb = np.unique(g0[good], return_inverse=True)
    chrom = cb[bins]
    p = len(bins)
    low, high, windows = [None] * p, [None] * p, []
    for c in np.unique(chrom):
        idx = np.flatnonzero(chrom == c)
        ell = len(idx)
        r = max(2, min(5, ell // 4))
        for j, b in enumerate(idx):
            low[b] = idx[max(0, j - 1):j + 2]
            high[b] = idx[max(0, j - r):j + r + 1]
        widths = sorted({2, 3, 5, 8, 13, 21, max(2, ell // 2), ell})
        for h in widths:
            if not 2 <= h <= ell:
                continue
            starts = sorted(set(range(0, ell - h + 1, max(1, h // 4))) | {ell - h})
            for j in starts:
                win = idx[j:j + h]
                # An isolated pair of observed bins separated by a large
                # unmapped gap is not an observed contiguous segment.
                if np.max(np.diff(bins[win])) <= 2:
                    windows.append(win)
    lo, hi, w = row_matrix(low, p), row_matrix(high, p), row_matrix(windows, p)

    m = m0[:, good]
    x = x0[:, good] / np.maximum(lib / np.median(lib[use]), .07)[:, None]
    mu = x[use].sum(axis=0) / np.maximum(m[use].sum(axis=0), 1)
    x = np.minimum(x, 6. + 10. * mu)
    mu = x[use].sum(axis=0) / np.maximum(m[use].sum(axis=0), 1)
    wt = np.sqrt(mu / (mu + .35))
    order = np.lexsort((mu, gb))
    bounds = np.r_[0, np.cumsum(np.bincount(gb, minlength=p))]
    fold_b = np.zeros(len(gb), dtype=bool)
    singles = np.diff(bounds) == 1
    for b in range(p):
        fold_b[order[bounds[b] + 1:bounds[b + 1]:2]] = True
    for c in np.unique(chrom):
        b = np.flatnonzero((chrom == c) & singles)[1::2]
        fold_b[order[bounds[b]]] = True

    def binmat(weights):
        a = sparse.csr_matrix((weights, (gb, np.arange(len(gb)))), shape=(p, len(gb)))
        a.eliminate_zeros()
        return a

    ba, bb = binmat(wt * ~fold_b), binmat(wt * fold_b)
    all_bins = ba + bb
    da, db = np.asarray(ba.sum(axis=1)), np.asarray(bb.sum(axis=1))
    qa, qb = (da > 0).astype(float), (db > 0).astype(float)
    ga = np.asarray(ba.getnnz(axis=1))[:, None]
    ngb = np.asarray(bb.getnnz(axis=1))[:, None]
    gcounts = binmat(np.ones(len(gb)))
    length = np.asarray(w.sum(axis=1))

    def summaries(d):
        a = (ba @ d.T) / np.maximum(da, 1e-9)
        b = (bb @ d.T) / np.maximum(db, 1e-9)
        v = (da * a + db * b) / np.maximum(da + db, 1e-9)
        return a, b, v

    def shape(d):
        a, b, v = summaries(d)
        den = ((da + db) > 0).astype(float)
        small = (lo @ v) / np.maximum(lo @ den, 1e-9)
        large = (hi @ v) / np.maximum(hi @ den, 1e-9)
        f = np.concatenate((np.sqrt(.70) * small, np.sqrt(.30) * large)).T
        sa, sb = lo @ qa, lo @ qb
        both = ((sa > 0) & (sb > 0)).ravel()
        split_error = ((lo @ a) / np.maximum(sa, 1) - (lo @ b) / np.maximum(sb, 1)).T
        u = np.clip(.012 + .36 * rms(split_error[:, both]), .018, .080) if both.any() else np.full(len(d), .080)
        return f, u

    def scan(d, permutations=False):
        k = len(d)
        if not k or not len(windows):
            return np.zeros(k), np.zeros(k), np.zeros(k), np.ones(k), np.ones(k), np.full(k, -1, dtype=int)
        cap = np.clip(2.8 * np.median(np.abs(d), axis=1), .27, 1.2)
        a, b, v = summaries(np.clip(d, -cap[:, None], cap[:, None]))
        scale = np.maximum(.062, rms(v.T))
        pos = gcounts @ (d.T > .015).astype(float)
        neg = gcounts @ (d.T < -.015).astype(float)

        def window(j, observed):
            na, nb = w @ qa[j], w @ qb[j]
            av, bv = (w @ a[j]) / np.maximum(na, 1), (w @ b[j]) / np.maximum(nb, 1)
            n1, n2 = w @ ga[j], w @ ngb[j]
            valid = (na >= .40 * length) & (nb >= .40 * length) & (n1 >= 3) & (n2 >= 3) & (n1 + n2 >= 8)
            if observed:
                valid = valid & (np.where(av >= 0, w @ pos[j], w @ neg[j]) >= .58 * (n1 + n2))
            amp = np.where(valid & (av * bv > 0), np.minimum(np.abs(av), np.abs(bv)), 0.)
            zz = amp * np.sqrt(np.minimum(length, 2 * np.minimum(na, nb))) / scale
            return np.where(amp >= .077, zz, 0.), amp

        zz, aa = window(np.arange(p), True)
        peak = np.argmax(zz, axis=0)
        z = zz[peak, np.arange(k)]
        peak_amp = aa[peak, np.arange(k)]
        peak[z == 0] = -1
        local, family = np.ones(k), np.ones(k)
        if permutations and np.any(z > 0):
            # Conditional localization null: preserve the paired gene-fold
            # summaries as bins, break their genomic order, and rescan. The
            # null omits the observed-only sign-count filter conservatively.
            # These ranks are evidence scores, not clinical CNA p-values.
            rng = np.random.default_rng(3167)
            for _ in range(63):
                top = window(rng.permutation(p), False)[0].max(axis=0)
                local += top >= z - 1e-12
                family += top.max() >= z - 1e-12
            local /= 64.
            family /= 64.
        return z, peak_amp, aa.max(axis=0), local, family, peak

    y = np.log1p(x)
    center = y[use].sum(axis=0) / np.maximum(m[use].sum(axis=0), 1)
    y = (y - center) * m
    sd = np.sqrt(np.sum(y[use] ** 2, axis=0) / np.maximum(m[use].sum(axis=0), 1))
    y /= np.maximum(sd, .32)
    y -= (y.sum(axis=1) / np.maximum(m.sum(axis=1), 1))[:, None] * m
    num, den = ba @ y.T, ba @ m.T.astype(float)
    gf = np.concatenate(((lo @ num / np.maximum(lo @ den, .25)).T,
                         (hi @ num / np.maximum(hi @ den, .25)).T), axis=1)
    regions, origins = [], []
    for s in np.unique(sec[use & ~normal]):
        for spatial in (True, False):
            idx = np.flatnonzero(use & ~normal & (sec == s) & (geo == spatial))
            if len(idx) < 3:
                continue
            ff, graph = gf[idx], None
            if spatial:
                k = min(len(idx), max(5, min(24, int(2 * np.sqrt(len(idx))))))
                dd, neigh = NearestNeighbors(n_neighbors=k).fit(xy[idx]).kneighbors(xy[idx])
                bandwidth = np.maximum(dd[:, min(4, k - 1)], 1e-8)
                kernel = np.exp(-.5 * np.minimum(dd / bandwidth[:, None], 8.) ** 2)
                mat = sparse.csr_matrix((kernel.ravel(), (np.repeat(np.arange(len(idx)), k), neigh.ravel())), shape=(len(idx), len(idx)))
                norm = np.maximum(np.asarray(mat.sum(axis=1)), 1e-8)
                sm = (mat @ ff) / norm
                ff = .34 * ff + .46 * sm + .20 * ((mat @ sm) / norm)
                kk = min(8, k)
                graph = sparse.csr_matrix((np.ones(len(idx) * kk), (np.repeat(np.arange(len(idx)), kk), neigh[:, :kk].ravel())), shape=mat.shape)
                graph = graph.maximum(graph.T)
                graph.setdiag(0)
                graph.eliminate_zeros()
                fspot = np.column_stack((block(xy[idx], .24, 1e-8), block(ff, .76, .23)))
            else:
                fspot = block(ff, 1., .28)
            minimum = max(3, min(18, int(np.ceil(.022 * len(idx)))))
            for r in tree_cut(fspot, graph, minimum):
                spots = idx[r]
                proposed[spots] = len(regions)
                regions.append(spots)
                origins.append(s)
    report_membership('proposed', proposed.copy())
    if not regions:
        return finish()

    pseudo = .15 * mu + .055

    def pool(idx):
        count = m[idx].sum(axis=0)
        rate = (x[idx].sum(axis=0) + 1.5 * mu) / (count + 1.5)
        z = np.log2((rate + pseudo) / (mu + pseudo))
        return z - np.median(z)

    adjust = {}
    for s in np.unique(sec[use]):
        z = pool(np.flatnonzero(use & (sec == s)))
        b = (all_bins @ z) / np.maximum((da + db).ravel(), 1e-9)
        # Remove within-bin technical shifts without using section coordinates
        # across sections or subtracting each section's chromosome profile.
        adjust[s] = .65 * np.clip(z - b[gb], -.65, .65)
    orig = np.asarray(origins)
    raw = np.array([pool(r) - adjust[s] for r, s in zip(regions, orig)])
    raw -= np.median(raw, axis=1, keepdims=True)
    q = len(raw)
    rsize = np.array([len(r) for r in regions], dtype=float)
    coverage = np.array([np.mean(m[r].sum(axis=0) >= 2) for r in regions])
    donors = np.flatnonzero(use & normal)
    ambiguous = False
    if len(donors):
        fitted[donors] = True
        ds, dn = np.unique(sec[donors], return_counts=True)
        b0 = pool(donors) - np.average([adjust[s] for s in ds], axis=0, weights=dn)
        anchors = {}
        for s in np.unique(orig):
            loc = donors[sec[donors] == s]
            a = len(loc) / (len(loc) + 5.)
            anchors[s] = (1. - a) * b0 + a * (pool(loc) - adjust[s]) if len(loc) else b0
        d = raw - np.array([anchors[s] for s in orig])
    else:
        f0, u0 = shape(raw)
        dist0, burden0 = np.zeros((q, q)), np.zeros((q, q))
        for i in range(1, q):
            dist0[i, :i] = dist0[:i, i] = distance(f0[i], f0[:i])
            excess = np.maximum(np.abs(f0[i] - f0[:i]) - .037, 0.)
            burden0[i, :i] = burden0[:i, i] = np.mean(-np.expm1(-excess / .09), axis=1)
        # Each alternative is evaluated by how many segments it would need
        # to change in other states. Repeated similar pieces share a vote.
        state_weight = 1. / np.exp(-.5 * (dist0 / .066) ** 2).sum(axis=1)
        burden = (burden0 @ state_weight) / state_weight.sum()
        loss = burden + .18 * u0
        best = int(np.argmin(loss))
        hyp = np.flatnonzero(loss <= loss[best] + .022 + .08 * burden[best])
        hw = state_weight[hyp] * np.exp(-(loss[hyp] - loss[best]) / .024)
        hw /= hw.sum()
        ambiguous = bool(np.any(dist0[np.ix_(hyp, hyp)] > .075))
        d = raw - hw @ raw[hyp]
        for h in hyp:
            fitted[regions[h]] = True
    d -= np.median(d, axis=1, keepdims=True)
    f, u = shape(d)
    fd = distance(f, 0.)
    _, _, ra, _, _, _ = scan(d)
    near = (fd < .047 + .13 * u) & (ra < .081) & (coverage >= .55)
    far = (fd > .081 + .20 * u) | (ra >= .103)
    if ambiguous:
        # Near the average of incompatible anchors is not normal evidence.
        near[:] = False

    # Decide equivalence before pooling. A broad shared trunk is not enough
    # to equate two pieces with a corroborated segment difference. This also
    # blocks normal islands from acquiring a tumour identity through pooling.
    pair = np.full((q, q), np.inf)
    candidates = []
    for i in range(1, q):
        for j in range(i):
            if (near[i] and far[j]) or (near[j] and far[i]):
                continue
            error = np.hypot(u[i], u[j])
            cross = orig[i] != orig[j]
            tol = (.051 + .32 * error) * (1.15 if cross else 1.)
            score = float(distance(f[i], f[j])) / tol + .18 * (1. - min(coverage[i], coverage[j]))
            if bool(near[i]) != bool(near[j]):
                k = j if near[i] else i
                if fd[k] > .061 + .14 * u[k] or ra[k] >= .088:
                    continue
                score += .22
            if cross and not ambiguous and max(fd[i], fd[j]) > .090:
                cos = np.mean(f[i] * f[j]) / max(float(rms(f[i]) * rms(f[j])), 1e-9)
                if cos < .55:
                    continue
            if score <= 1.10:
                candidates.append((i, j, score, error))
    for start in range(0, len(candidates), 64):
        chunk = candidates[start:start + 64]
        ii, jj = np.array([(i, j) for i, j, _, _ in chunk], dtype=int).T
        zz, _, aa, _, _, _ = scan(d[ii] - d[jj])
        for k, (i, j, score, error) in enumerate(chunk):
            if aa[k] >= .083 + .24 * error and zz[k] >= 1.60:
                continue
            pair[i, j] = pair[j, i] = score

    # Pool coherent pieces, but require all constituent pairs to be
    # compatible. Average affinity orders merges among those possibilities.
    avg, worst = pair.copy(), pair.copy()
    live = {i: [i] for i in range(q)}
    while len(live) > 1:
        order_cost = .60 * avg + .40 * worst
        order_cost[worst > 1.10] = np.inf
        i, j = np.unravel_index(np.argmin(order_cost), order_cost.shape)
        if order_cost[i, j] > 1.:
            break
        ni, nj = len(live[i]), len(live[j])
        av = (ni * avg[i] + nj * avg[j]) / (ni + nj)
        wo = np.maximum(worst[i], worst[j])
        live[i].extend(live.pop(j))
        avg[i, :], avg[:, i] = av, av
        worst[i, :], worst[:, i] = wo, wo
        avg[j, :], avg[:, j] = np.inf, np.inf
        worst[j, :], worst[:, j] = np.inf, np.inf
        avg[i, i] = worst[i, i] = np.inf
    pieces = list(live.values())
    joined = [np.concatenate([regions[i] for i in ids]) for ids in pieces]
    nd = len(joined)
    jd = np.array([np.average(d[ids], axis=0, weights=rsize[ids]) for ids in pieces])
    jr = np.array([np.average(raw[ids], axis=0, weights=rsize[ids]) for ids in pieces])
    jf, ju = shape(jd)
    mag = distance(jf, 0.)
    votes = np.ones(nd)
    if ambiguous:
        votes = np.zeros(nd)
        for h, weight in zip(hyp, hw):
            rel = jr - raw[h]
            rel -= np.median(rel, axis=1, keepdims=True)
            fh, _ = shape(rel)
            votes += weight * (distance(fh, 0.) > .061 + .20 * ju)

    local_profile = []
    for ids in pieces:
        ids = np.asarray(ids)
        dic = {}
        for s in np.unique(orig[ids]):
            sel = ids[orig[ids] == s]
            dic[s] = np.average(d[sel], axis=0, weights=rsize[sel])
        local_profile.append(dic)
    tests = list(jd)
    contrasts = []
    for i in range(1, nd):
        for j in range(i):
            common = sorted(local_profile[i].keys() & local_profile[j].keys())
            if not common and not ambiguous:
                continue
            if distance(jf[i], jf[j]) < .038:
                continue
            delta = np.mean([local_profile[i][s] - local_profile[j][s] for s in common], axis=0) if common else jd[i] - jd[j]
            contrasts.append((i, j, len(tests)))
            tests.append(delta)
    z, pa, amp, local, family, peak = scan(np.array(tests), True)
    evidence = (family <= .047) & (z >= 1.88) & (pa >= .088)
    has_signal = bool(evidence.any())
    bg = (mag < .046 + .16 * ju) & (amp[:nd] < .083)
    bg &= np.array([np.min(coverage[ids]) >= .55 and not np.any(far[ids]) for ids in pieces])
    if ambiguous:
        bg[:] = False
    elif not len(donors) and not has_signal:
        # Compatibility with one's own inferred baseline on an uninformative
        # specimen is not evidence for a discrete normal population.
        bg[:] = False

    supporting = (pa[:nd] >= .088) & (local[:nd] <= .105) & (z[:nd] >= 1.60)
    regional = supporting.copy()
    for i, j, k in contrasts:
        if evidence[k]:
            regional[i] = regional[j] = True
    for i in np.flatnonzero(~regional & ~bg):
        for j in np.flatnonzero(supporting & ~bg):
            cos = np.mean(jf[i] * jf[j]) / max(float(rms(jf[i]) * rms(jf[j])), 1e-9)
            if cos > .62 and mag[i] >= .053 + .20 * ju[i]:
                regional[i] = True
                break
    keep = ~bg & regional & ((mag > .051 + .20 * ju) | (amp[:nd] >= .093))
    if ambiguous:
        if MEMBERSHIP_POLICY == 'reference_consensus':
            keep &= (votes >= .76) & (supporting | (votes >= .90))
        else:
            keep &= (votes >= .48) | (supporting & (votes >= .35))

    def smooth_only():
        # Test the same candidate memberships, without re-cutting or re-linking.
        # Use spatial-block CV on gene-fold B expression in the strongest
        # nonredundant windows. A smooth fit must explain variation *within*
        # the proposed groups and the group indicators must add little to it.
        found = []
        for k in np.argsort(-z):
            if not evidence[k] or peak[k] < 0:
                continue
            win = windows[peak[k]]
            if any(len(np.intersect1d(win, old)) >= .65 * min(len(win), len(old)) for old in found):
                continue
            found.append(win)
            if len(found) == 3:
                break
        if not found:
            return False
        groups = np.full(n, -1, dtype=int)
        for i, r in enumerate(joined):
            groups[r] = i
        groups[donors] = nd
        for s in np.unique(orig):
            eligible = (sec == s) & (groups >= 0)
            idx = np.flatnonzero(eligible & geo)
            if len(idx) < 35 or len(idx) < .8 * eligible.sum():
                return False
            ids, inv = np.unique(groups[idx], return_inverse=True)
            if len(ids) < 2 or len(idx) < 5 * len(ids):
                return False
            v = xy[idx]
            span = np.ptp(v, axis=0)
            grid = np.clip((5 * (v - v.min(axis=0)) / np.maximum(span, 1e-8)).astype(int), 0, 4)
            cv = (grid[:, 0] + 2 * grid[:, 1]) % 3
            v = np.clip((v - v.mean(axis=0)) / np.maximum(v.std(axis=0), 1e-8), -3., 3.)
            t, ss = v.T
            centers = np.array([(a, b) for a in (-1., 0., 1.) for b in (-1., 0., 1.)])
            rad = np.exp(-.5 * np.sum((v[:, None] - centers[None]) ** 2, axis=2))
            one = np.ones((len(idx), 1))
            r = np.eye(len(ids))[inv, 1:]
            trend = np.column_stack((one, t, ss, t * t, t * ss, ss * ss, rad))
            designs = [one, np.column_stack((one, r)), trend, np.column_stack((trend, r))]
            used_window = False
            for win in found:
                genes = fold_b & np.isin(gb, win)
                if genes.sum() < 4:
                    return False
                ym = np.log1p(x[idx][:, genes])
                mm = m[idx][:, genes]
                goodrow = mm.sum(axis=1) >= max(2, .35 * genes.sum())
                error = np.zeros(4)
                for fold in range(3):
                    tr = goodrow & (cv != fold)
                    te = goodrow & (cv == fold)
                    if tr.sum() < 16 or te.sum() < 4 or len(np.unique(inv[tr])) < len(ids):
                        return False
                    center = (ym[tr] * mm[tr]).sum(axis=0) / np.maximum(mm[tr].sum(axis=0), 1)
                    target = (np.clip(ym - center, -2., 2.) * mm).sum(axis=1) / np.maximum(mm.sum(axis=1), 1)
                    for j, a in enumerate(designs):
                        reg = .6 * np.eye(a.shape[1])
                        reg[0, 0] = 1e-8
                        coef = np.linalg.solve(a[tr].T @ a[tr] + reg, a[tr].T @ target[tr])
                        error[j] += np.sum((target[te] - a[te] @ coef) ** 2)
                base, piece, smooth, both = error
                gain = max(base - piece, base - smooth)
                if gain <= .025 * max(base, 1e-9):
                    continue
                if not (smooth <= piece + .04 * gain and piece - both >= .07 * gain and smooth - both <= .11 * gain):
                    return False
                used_window = True
            if not used_window:
                return False
        return True

    if has_signal and MEMBERSHIP_POLICY == 'spatial_veto' and smooth_only():
        has_signal = False
        if not len(donors):
            bg[:] = False
    for i in np.flatnonzero(bg):
        normal[joined[i]] = True
    if has_signal:
        for label, i in enumerate(np.flatnonzero(keep)):
            r = joined[i]
            labels[r[~normal[r]]] = label
    return finish()

MEMBERSHIP_POLICY = 'reference_consensus'
