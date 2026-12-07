import heapq
import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import connected_components
from sklearn.cluster import AgglomerativeClustering
from sklearn.neighbors import NearestNeighbors

MEMBERSHIP_POLICY = 'fingerprint_orientation'


def report_membership(name, labels):
    pass


def report_fitted_reference(mask):
    pass


def report_decision(name, counts):
    pass


def _pools(obs):
    c0 = np.asarray(obs['counts'], dtype=float)
    m = np.asarray(obs['count_mask'], dtype=bool) & np.isfinite(c0) & (c0 >= 0)
    c = np.where(m, c0, 0.)
    n, g = c.shape
    bins = np.asarray(obs['gene_to_bin'], dtype=int)
    nb = len(obs['bin_chromosomes'])
    if g == 0 or n == 0 or nb == 0:
        return np.zeros((n, 2, nb)), np.zeros((n, 2, nb))
    lib = c.sum(1)
    total = c.sum(0)
    p = total / max(total.sum(), 1.)
    for _ in range(2):
        size = lib / np.maximum(m @ p, .05)
        p = total / np.maximum(size @ m, 1.)
        p /= max(p.sum(), 1e-12)
    size = lib / np.maximum(m @ p, .05)
    j = np.flatnonzero((bins >= 0) & (bins < nb) & (p > 0))
    if not j.size:
        return np.zeros((n, 2, nb)), np.zeros((n, 2, nb))
    fold = np.zeros(g, dtype=int)
    # Balance the two panels for expected expression; ties use array order.
    order = j[np.lexsort((-p[j], bins[j]))]
    for js in np.split(order, np.flatnonzero(np.diff(bins[order])) + 1):
        fold[js] = (np.arange(js.size) + 1) // 2 % 2
    med = np.median(size[size > 0]) if np.any(size > 0) else 1.
    w = 1. / (1. + med * p[j])
    k = fold[j] * nb + bins[j]
    mat = sparse.csr_matrix((w, (k, j)), shape=(2 * nb, g))
    expmat = sparse.csr_matrix((w * p[j], (k, j)), shape=mat.shape)
    a = np.asarray(mat @ c.T).T.reshape(n, 2, nb)
    b = (np.asarray(expmat @ m.T).T * size[:, None]).reshape(n, 2, nb)
    return a, b


def _profile(a, b, ids):
    x, y = a[ids], b[ids]
    sa, sb = x.sum(0), y.sum(0)
    p = np.log((sa + .7) / (sb + .7))
    r = x - y * np.exp(np.clip(p, -8., 8.))
    n = len(ids)
    neff = min(n, max(3., 2.2 * np.sqrt(n)))
    # Sandwich variance with a spatial design-effect allowance.
    v = ((r * r).sum(0) + .33 * (sa + .7)) / (sa + .7)**2
    u = np.sqrt(v * max(1., n / max(neff, 1.)) + .028**2)
    u[(sb < 3.) | ((y > .06).sum(0) < 3)] = np.inf
    return p, u


def _smooth_bins(x, chroms, width):
    out = np.zeros_like(x)
    for j in chroms:
        k = np.arange(len(j))
        lo, hi = np.maximum(0, k - width // 2), np.minimum(len(j), k + width // 2 + 1)
        xx = x[..., j]
        cs = np.concatenate([np.zeros(xx.shape[:-1] + (1,)), np.cumsum(xx, axis=-1)], axis=-1)
        out[..., j] = cs[..., hi] - cs[..., lo]
    return out


def _section_adjust(a, b, section_rows, donors, usable, chroms):
    if len(section_rows) <= 1:
        return
    gd = np.flatnonzero(donors & usable)
    ga = np.flatnonzero(usable)
    pc, uc = _profile(a, b, ga)
    pd, ud = _profile(a, b, gd)
    for ii in section_rows:
        jj = ii[usable[ii]]
        ps, us = _profile(a, b, jj)
        ok = np.isfinite(us) & np.isfinite(uc)
        d = np.where(ok, ps - pc, 0.)
        den = _smooth_bins(ok.astype(float), chroms, 5)
        low = _smooth_bins(d, chroms, 5) / np.maximum(den, 1.)
        # Never subtract an entire section's broad profile as a technical effect.
        shift = np.where(ok & (den >= 3), .55 * (d - low), 0.)
        ds = jj[donors[jj]]
        if len(ds) >= 3 and len(gd) > len(ds):
            q, uq = _profile(a, b, ds)
            z = len(ds) / (len(ds) + 6.)
            shift = np.where(np.isfinite(uq) & np.isfinite(ud), z * (q - pd), shift)
        a[ii] *= np.exp(-np.clip(shift, -.65, .65))


def _block(x, floor):
    if x.shape[1] == 0:
        return x
    x = x - np.median(x, axis=0)
    sd = x.std(0)
    use = sd > 1e-9
    if not np.any(use):
        return x[:, :0]
    x = np.clip(x[:, use] / np.maximum(sd[use], floor), -4., 4.)
    return (x - x.mean(0)) / np.sqrt(x.shape[1])


def _geo(x):
    n = len(x)
    if n <= 1:
        return sparse.eye(n, format='csr'), sparse.csr_matrix((n, n))
    ds, js = cKDTree(x).query(x, k=min(13, n))
    h = ds[:, min(4, ds.shape[1] - 1)]
    positive = h[h > 0]
    floor = .22 * np.median(positive) if positive.size else 1.
    h = np.maximum(h, floor)
    ii = np.repeat(np.arange(n), js.shape[1])
    jj, dd = js.ravel(), ds.ravel()
    keep = (ii != jj) & (dd <= 2.8 * np.maximum(h[ii], h[jj]))
    ii, jj, dd = ii[keep], jj[keep], dd[keep]
    w = np.exp(-.7 * (dd / h[ii])**2)
    sm = sparse.csr_matrix((w, (ii, jj)), shape=(n, n)) + sparse.eye(n, format='csr')
    sm = sparse.diags(1. / np.asarray(sm.sum(1)).ravel()) @ sm
    adj = sparse.csr_matrix((np.ones(len(ii)), (ii, jj)), shape=(n, n))
    return sm, adj.maximum(adj.T).tocsr()


def _embedding(a, b, chroms, xy, smooth):
    blocks = []
    if xy is not None:
        gs = np.std(xy, axis=0)
        scale = max(float(gs.max()), 1e-10)
        blocks.append(np.sqrt(.31) * _block((xy - xy[0]) / scale, .10))
    gm = .69 if xy is not None else 1.
    for width, budget in ((1, .47), (3, .34), (7, .19)):
        aa = _smooth_bins(a.sum(1), chroms, width)
        bb = _smooth_bins(b.sum(1), chroms, width)
        if smooth is not None:
            na, nb = smooth @ aa, smooth @ bb
            aa = .26 * aa + .47 * na + .27 * (smooth @ na)
            bb = .26 * bb + .47 * nb + .27 * (smooth @ nb)
        good = (bb > .20).mean(0) >= .4
        logfc = np.log((aa[:, good] + 1.) / (bb[:, good] + 1.))
        blocks.append(np.sqrt(gm * budget) * _block(logfc, .11))
    z = np.column_stack(blocks)
    return z if z.shape[1] else np.zeros((len(a), 1))


def _cut(z, graph):
    n = len(z)
    allrows = np.arange(n)
    if n < 3:
        return []
    center = z - z.mean(0)
    base = float(np.sum(center * center))
    if base <= 1e-10:
        return [allrows]
    edges = sparse.triu(graph, k=1).tocoo()
    # Near-neighbor differences give a local, observed noise scale in SSE units.
    es = np.empty(edges.nnz)
    for lo in range(0, edges.nnz, 4096):
        sl = slice(lo, lo + 4096)
        d = z[edges.row[sl]] - z[edges.col[sl]]
        es[sl] = np.einsum('ij,ij->i', d, d)
    noise = .5 * float(np.median(es)) if len(es) else base / n
    price = .044 * base + .85 * noise * np.log1p(n)
    leaf_min = max(3, int(.9 * np.log1p(n)))
    # No arrangement of extra groups can save more than the entire one-group SSE.
    if price >= base or n < 2 * leaf_min:
        return [allrows]
    tree = AgglomerativeClustering(n_clusters=None, distance_threshold=0.,
                                   connectivity=graph, linkage='ward', compute_full_tree=True)
    tree.fit(z)
    sz = np.ones(2 * n - 1, dtype=int)
    loss = np.zeros(2 * n - 1)
    opt = np.full(2 * n - 1, np.inf)
    split = np.zeros(2 * n - 1, dtype=bool)
    if leaf_min == 1:
        opt[:n] = price
    for j, (l, r) in enumerate(tree.children_, n):
        sz[j] = sz[l] + sz[r]
        loss[j] = loss[l] + loss[r] + .5 * tree.distances_[j - n]**2
        if sz[j] >= leaf_min:
            opt[j] = loss[j] + price
        cand = opt[l] + opt[r]
        if loss[j] > price and cand + 1e-10 < opt[j]:
            opt[j], split[j] = cand, True
    keep = []
    stack = [2 * n - 2]
    while stack:
        j = stack.pop()
        if split[j]:
            stack.extend(tree.children_[j - n])
        else:
            todo, leaves = [j], []
            while todo:
                v = todo.pop()
                if v < n:
                    leaves.append(v)
                else:
                    todo.extend(tree.children_[v - n])
            keep.append(np.asarray(leaves, dtype=int))
    return keep


def _regions(a, b, chroms, xy, located, rows, usable, donor):
    label = np.full(len(a), -1, dtype=int)
    parts, sections, edges = [], [], []
    for sec, rr in enumerate(rows):
        eligible = rr[usable[rr] & ~donor[rr]]
        for has_xy in (True, False):
            ids = eligible[located[eligible] == has_xy]
            if len(ids) < 3:
                continue
            xx = xy[ids] if has_xy else None
            sm, graph = _geo(xx) if has_xy else (None, None)
            z = _embedding(a[ids], b[ids], chroms, xx, sm)
            if graph is None:
                nn = NearestNeighbors(n_neighbors=min(9, len(ids)), n_jobs=1).fit(z)
                graph = nn.kneighbors_graph(mode='connectivity', X=z)
                graph.setdiag(0)
                graph.eliminate_zeros()
                graph = graph.maximum(graph.T).tocsr()
            nc, cc = connected_components(graph, directed=False)
            order = np.argsort(cc, kind='stable')
            for ii in np.split(order, np.flatnonzero(np.diff(cc[order])) + 1):
                for gg in _cut(z[ii], graph[ii][:, ii]):
                    g = ids[ii[gg]]
                    label[g] = len(parts)
                    parts.append(g)
                    sections.append(sec)
            if has_xy:
                ee = sparse.triu(graph, k=1).tocoo()
                p, q = label[ids[ee.row]], label[ids[ee.col]]
                ok = (p >= 0) & (q >= 0) & (p != q)
                edges.extend(zip(p[ok].tolist(), q[ok].tolist()))
    adj = np.zeros((len(parts), len(parts)), dtype=bool)
    for p, q in edges:
        adj[p, q] = adj[q, p] = True
    return label, parts, np.asarray(sections, dtype=int), adj


class _Genome:
    def __init__(self, chroms, nb):
        self.chroms = chroms
        self.order = np.concatenate(chroms) if chroms else np.empty(0, dtype=int)
        self.bin_chr = np.zeros(nb, dtype=int)
        lo, hi, ch = [], [], []
        off = 0
        for c, js in enumerate(chroms):
            self.bin_chr[js] = c
            for w in sorted(set(w for w in (1, 2, 3, 5, 8, 13, 21, len(js)) if w <= len(js))):
                starts = np.arange(len(js) - w + 1) + off
                lo.extend(starts)
                hi.extend(starts + w)
                ch.extend(np.full(len(starts), c, dtype=int))
            off += len(js)
        self.lo, self.hi, self.ch = (np.asarray(x, dtype=int) for x in (lo, hi, ch))
        self.width = self.hi - self.lo

    def contrast(self, one, two):
        p, u = one
        q, v = two
        ok = np.all(np.isfinite(u) & np.isfinite(v), axis=0)
        d = p - q
        if np.count_nonzero(ok) >= 5:
            d -= np.median(d[:, ok], axis=1, keepdims=True)
        d[:, ~ok] = 0.
        z = np.zeros(len(self.chroms))
        if not np.any(ok):
            return 0., z, np.inf, np.inf, d, ok
        rms = float(np.sqrt(np.mean(d[:, ok].mean(0)**2)))
        rep = float(np.sqrt(max(0., np.mean(d[0, ok] * d[1, ok]))))
        uv = np.where(ok[None, :], u * u + v * v, 0.)
        def scan(x):
            cs = np.concatenate([np.zeros(x.shape[:-1] + (1,)), np.cumsum(x[..., self.order], axis=-1)], axis=-1)
            return cs[..., self.hi] - cs[..., self.lo]
        count = scan(ok.astype(float))
        w = self.width
        enough = count >= np.ceil(.80 * w)
        den = np.maximum(count, 1.)
        mu = scan(d) / den
        se = np.sqrt(np.maximum(scan(uv), 0.) / den / np.maximum(1., np.minimum(count, 5.)) + .018**2)
        score = np.zeros(len(w))
        for s in (-1., 1.):
            agreement = scan(ok & (s * d[0] > 0) & (s * d[1] > 0)) / den
            amp = np.min(s * mu, axis=0)
            t = np.min(s * mu / se, axis=0)
            value = np.minimum(amp / np.where(w == 1, .23, .115), t / np.where(w == 1, 3.15, 2.15))
            score = np.maximum(score, np.where(enough, value * np.clip((agreement - .55) / .34, 0., 1.), 0.))
        np.maximum.at(z, self.ch, score)
        best = np.sort(z)[::-1]
        multi = min(best[0] / 1.02, best[1] / .82, (best[0] + best[1]) / 2.15) if len(best) > 1 else 0.
        broad = np.max(np.where((w >= 3) & (count >= 3), score, 0.), initial=0.)
        short = np.max(np.where(w == 2, score, 0.), initial=0.)
        strength = max(multi, broad / 1.48, short / 1.95)
        return float(strength), z, rms, rep, d, ok


def _equiv(e, tight=False):
    return (e[5].sum() >= 3 and e[0] < (.55 if tight else .73)
            and e[2] < (.088 if tight else .128) and e[3] < (.067 if tight else .100))


def _assemble(n, edges, compatible):
    # Complete-link compatibility is checked on the original pieces, not their means.
    parent = np.arange(n)
    groups = {i: [i] for i in range(n)}
    def root(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    heapq.heapify(edges)
    while edges:
        _, a, b = heapq.heappop(edges)
        a, b = root(a), root(b)
        if a == b or not np.all(compatible[np.ix_(groups[a], groups[b])]):
            continue
        if len(groups[a]) < len(groups[b]):
            a, b = b, a
        parent[b] = a
        groups[a].extend(groups.pop(b))
    return list(groups.values())


def _link(profiles, secs, adjacent, genome):
    n = len(profiles)
    compatible = np.eye(n, dtype=bool)
    level = np.full((n, n), np.inf)
    for i in range(n):
        for j in range(i):
            e = genome.contrast(profiles[i], profiles[j])
            level[i, j] = level[j, i] = e[2] + .35 * e[3]
            same = secs[i] == secs[j]
            ok = _equiv(e, tight=not same)
            if same and MEMBERSHIP_POLICY == 'unmatched_cross':
                ok = False
            compatible[i, j] = compatible[j, i] = ok
    edges = []
    for i in range(n):
        for j in range(i):
            if not compatible[i, j]:
                continue
            if secs[i] == secs[j]:
                if adjacent[i, j]:
                    edges.append((level[i, j], i, j))
                continue
            ambiguous = False
            for u, v in ((i, j), (j, i)):
                # Ignore a near-tie only if the competitors are themselves
                # indistinguishable and contiguous in their common section.
                rivals = np.flatnonzero((secs == secs[v]) & (np.arange(n) != v))
                for t in rivals:
                    if compatible[v, t] and adjacent[v, t]:
                        continue
                    if level[u, t] <= 1.18 * level[u, v] + .023:
                        ambiguous = True
                        break
            if ambiguous:
                compatible[i, j] = compatible[j, i] = False
            else:
                edges.append((level[i, j] + .012, i, j))
    return _assemble(n, edges, compatible)


def _replicated_link(profiles, secs, adjacent, genome):
    n = len(profiles)
    if n < 2:
        report_decision('cross_link', {'examined': 0, 'eligible': 0, 'ambiguous': 0, 'complete_link_veto': 0, 'joins': 0})
        return [[i] for i in range(n)]
    p, u = (np.stack(x) for x in zip(*profiles))
    observed = np.all(np.isfinite(u), axis=1)
    # Regional RNA views only: coordinates have no cross-section origin.
    blocks = []
    for width, budget in ((1, .38), (3, .62)):
        den = _smooth_bins(observed.astype(float), genome.chroms, width)
        px = _smooth_bins(np.where(observed[:, None, :], p, 0.), genome.chroms, width)
        vx = _smooth_bins(np.where(observed[:, None, :], u * u, 0.), genome.chroms, width)
        m = np.maximum(den[:, None, :], 1.)
        # Adjacent bins are correlated: use at most two effective observations.
        blocks.append((budget, px / m, vx / (m * np.minimum(m, 2.)), den >= min(width, 2)))

    def errors(query, options):
        # Each head-to-head comparison uses exactly the same bins and weights
        # for both candidates. Missing loci cannot make a rival look closer.
        idx = [query] + list(options)
        loss = np.zeros((len(options), 2))
        mass = 0.
        for budget, x, v, ok in blocks:
            shared = np.all(ok[idx], axis=0)
            count = int(shared.sum())
            if count < 3:
                continue
            d = x[query][:, shared] - x[list(options)][:, :, shared]
            if count >= 5:
                d -= np.median(d, axis=-1, keepdims=True)
            var = v[idx][:, :, shared]
            w = 1. / (.054**2 + var[0] + np.max(var[1:], axis=0))
            # Do not let a handful of high-coverage bins dictate the match.
            w = np.minimum(w, 3. * np.median(w, axis=1, keepdims=True))
            loss += budget * np.sum(w * d * d, axis=-1) / np.maximum(w.sum(-1), 1e-12)
            mass += budget
        return np.sqrt(loss / mass) if mass else None

    compat = np.eye(n, dtype=bool)
    proposals = []
    local = {s: np.flatnonzero(secs == s) for s in np.unique(secs)}
    examined = 0
    for i in range(n):
        for j in range(i):
            e = genome.contrast(profiles[i], profiles[j])
            if secs[i] == secs[j]:
                # No direct local join. A cross-section assembly may include
                # multiple local pieces only if they pass this direct check.
                compat[i, j] = compat[j, i] = adjacent[i, j] and _equiv(e, tight=True)
                continue
            examined += 1
            # A replicated contiguous difference is a veto even when the
            # average squared distance is small. Remaining pairs must beat
            # an absolute unmatched cost as well as any competing match.
            if e[0] >= .95 or e[2] > .17 or e[3] > .13:
                continue
            err = errors(i, (j,))
            if err is not None and np.max(err[0]) <= .122:
                proposals.append((float(np.mean(err[0])), i, j))

    def preferred(i, j):
        for t in local[secs[j]]:
            if t == j or compat[j, t]:
                continue
            err = errors(i, (j, int(t)))
            if err is None:
                return False
            gain = err[1] - err[0]
            if gain.min() <= .004 or gain.mean() <= .009 + .06 * err[1].mean():
                return False
        return True

    edges = []
    for cost, i, j in proposals:
        if preferred(i, j) and preferred(j, i):
            edges.append((cost, i, j))
    for _, i, j in edges:
        compat[i, j] = compat[j, i] = True
    groups = _assemble(n, edges.copy(), compat)
    owner = np.empty(n, dtype=int)
    for k, group in enumerate(groups):
        owner[group] = k
    report_decision('cross_link', {'examined': examined, 'eligible': len(proposals),
                                    'ambiguous': len(proposals) - len(edges),
                                    'complete_link_veto': sum(int(owner[i] != owner[j]) for _, i, j in edges),
                                    'joins': n - len(groups)})
    return groups


def _fingerprint_link(profiles, secs, adjacent, genome, a, b, rows, usable, donor):
    n = len(profiles)
    trace = dict(examined=0, missing_overlap=0, difference_veto=0, below_unmatched=0,
                 eligible=0, ambiguous=0, complete_link_veto=0, joins=0)
    if n < 2:
        report_decision('fingerprint_link', trace)
        return [[i] for i in range(n)]

    # Donor-relative levels when available; otherwise a distributed RNA origin
    # for matching only. The latter is not a fitted normal hypothesis.
    marked = donor & usable
    center_rows = np.flatnonzero(marked if marked.any() else usable)
    origin, ou = _profile(a, b, center_rows)
    p, u = (np.stack(x) for x in zip(*profiles))
    observed = np.all(np.isfinite(u) & np.isfinite(ou[None, :, :]), axis=1)
    p = p - origin
    v = np.where(observed[:, None, :], u * u, 0.)
    for s in np.unique(secs):
        ids = rows[s][marked[rows[s]]]
        if len(ids) < 3 or len(ids) == marked.sum():
            continue
        local, lu = _profile(a, b, ids)
        ok = np.isfinite(lu) & np.isfinite(ou)
        shrink = .75 * len(ids) / (len(ids) + 6.)
        take = secs == s
        p[take] -= shrink * np.where(ok, local - origin, 0.)
        v[take] += shrink**2 * np.where(ok, lu**2, 0.)
    for i in range(n):
        if observed[i].sum() >= 5:
            p[i] -= np.median(p[i][:, observed[i]], axis=1, keepdims=True)

    # Feature families: contiguous interval means and local left/right steps.
    # A step can identify a shared event endpoint even if a broad level moves
    # with section composition. Correlated windows are not counted as votes.
    left, mid, right, step = [], [], [], []
    offset = 0
    for bins in genome.chroms:
        size = len(bins)
        for w in sorted(set((2, 3, 5, 8, size))):
            if 2 <= w <= size:
                for j in range(offset, offset + size - w + 1):
                    left.append(j); mid.append(j); right.append(j + w); step.append(False)
        for w in (2, 3):
            for j in range(offset, offset + size - 2 * w + 1):
                left.append(j); mid.append(j + w); right.append(j + 2 * w); step.append(True)
        offset += size
    if not left:
        report_decision('fingerprint_link', trace)
        return [[i] for i in range(n)]
    lo, mi, hi = (np.asarray(x, dtype=int) for x in (left, mid, right))
    step = np.asarray(step, dtype=bool)
    wl, wr = np.maximum(1, mi - lo), hi - mi

    def prefix(x):
        return np.concatenate([np.zeros(x.shape[:-1] + (1,)),
                               np.cumsum(x[..., genome.order], axis=-1)], axis=-1)

    def feature(x, variance=False):
        pc = prefix(x)
        l = pc[..., mi] - pc[..., lo]
        r = pc[..., hi] - pc[..., mi]
        if variance:
            # At most three effective bins within each contiguous side.
            return np.maximum(r, 0.) / (wr * np.minimum(wr, 3)) + np.maximum(l, 0.) / (wl * np.minimum(wl, 3))
        return r / wr - l / wl

    pc = prefix(observed)
    covered = (pc[:, hi] - pc[:, lo]) == (hi - lo)
    x = feature(np.where(observed[:, None, :], p, 0.))
    var = feature(v, variance=True)
    common_var = feature(np.where(np.isfinite(ou), ou**2, 0.), variance=True)
    amp = np.where(step, .095, .075)
    sign = np.sign(x[:, 0])
    strength = np.min(np.minimum(np.abs(x) / amp,
                        np.abs(x) / (1.25 * np.sqrt(var + common_var + .024**2))), axis=1)
    strength *= (sign == np.sign(x[:, 1])) & covered

    compatible = np.eye(n, dtype=bool)
    eligible = np.zeros((n, n), dtype=bool)
    candidates = []
    for i in range(n):
        for j in range(i):
            if secs[i] == secs[j]:
                compatible[i, j] = compatible[j, i] = adjacent[i, j] and _equiv(
                    genome.contrast(profiles[i], profiles[j]), tight=True)
                continue
            trace['examined'] += 1
            shared = covered[i] & covered[j]
            if (observed[i] & observed[j]).sum() < 4 or not shared.any():
                trace['missing_overlap'] += 1
                continue
            d = x[i] - x[j]
            delta = np.abs(d)
            se = np.sqrt(var[i] + var[j] + .040**2)
            differential = np.min(np.minimum(delta / np.where(step, .155, .135),
                                               delta / (2.30 * se)), axis=0)
            if np.any(shared & (d[0] * d[1] > 0) & (differential >= 1.)):
                trace['difference_veto'] += 1
                continue
            concordant = shared & (sign[i] == sign[j])
            score = np.minimum(strength[i], strength[j]).clip(0., 1.8)
            score -= .55 * np.max(delta / (amp + 2. * se), axis=0)
            score += .08 * step
            best = np.max(score[concordant], initial=-np.inf)
            if best < .87:
                trace['below_unmatched'] += 1
                continue
            eligible[i, j] = eligible[j, i] = True
            candidates.append((-float(best), i, j))

    section_pieces = {s: np.flatnonzero(secs == s) for s in np.unique(secs)}

    def preferred(i, j):
        for t in section_pieces[secs[j]]:
            if not eligible[i, t] or compatible[j, t]:
                continue
            # A shared trunk alone cannot beat a rival. Use features that
            # actually distinguish the two candidates, on common coverage.
            shared = covered[i] & covered[j] & covered[t]
            sep = x[j] - x[t]
            shared &= sep[0] * sep[1] > 0
            if not shared.any():
                return False
            se = np.sqrt(var[j] + var[t] + .038**2)
            observed_sep = np.min(np.minimum(np.abs(sep) / amp,
                                              np.abs(sep) / (1.32 * se)), axis=0)
            gain = (np.abs(x[i] - x[t]) - np.abs(x[i] - x[j])) / np.maximum(.024, .23 * np.abs(sep))
            win = np.max(np.minimum(observed_sep, gain.min(axis=0))[shared], initial=0.)
            loss = np.max(np.minimum(observed_sep, (-gain).min(axis=0))[shared], initial=0.)
            if win < .85 or loss >= .88 * win + .05:
                return False
        return True

    edges = [(cost, i, j) for cost, i, j in candidates if preferred(i, j) and preferred(j, i)]
    for _, i, j in edges:
        compatible[i, j] = compatible[j, i] = True
    groups = _assemble(n, edges.copy(), compatible)
    owner = np.empty(n, dtype=int)
    for k, group in enumerate(groups):
        owner[group] = k
    trace.update(eligible=len(candidates), ambiguous=len(candidates) - len(edges),
                 complete_link_veto=sum(int(owner[i] != owner[j]) for _, i, j in edges),
                 joins=n - len(groups))
    report_decision('fingerprint_link', trace)
    return groups


def _orientation_rank(base, ev, admitted, repeats, clusters, pieces, secs, genome):
    # Predict the same signed interval in independently profiled populations.
    # Do not use spot counts, centrality, or the number of overlapping windows.
    seen = []
    peak = np.zeros(len(genome.chroms))
    multi_section = np.unique(secs).size > 1
    for j in np.flatnonzero(admitted):
        for i in clusters[j]:
            q = genome.contrast(pieces[i], base)
            if q[0] < .55:
                continue
            for k, sk, t in seen:
                if j == k or (multi_section and secs[i] == sk):
                    continue
                ok = q[5] & t[5]
                same = ok & (np.all(np.minimum(q[4], t[4]) >= .075, axis=0) |
                             np.all(np.maximum(q[4], t[4]) <= -.075, axis=0))
                scores = np.minimum(q[1], t[1])
                for c in np.flatnonzero(scores >= .70):
                    hit = same[genome.chroms[c]]
                    if np.any(hit[:-1] & hit[1:]):
                        peak[c] = max(peak[c], min(1., scores[c] / 1.25))
            seen.append((j, secs[i], q))
    unexplained = [min(2., x[3] / .14) if np.isfinite(x[3]) else 1.
                   for x, v in zip(ev, admitted) if not v and not _equiv(x)]
    lack = sum(unexplained) / max(1, len(ev))
    replicated = min(2., peak.sum()) * (1. if multi_section else .55)
    return .15 * repeats + .13 * replicated - .22 * lack


def _witness_votes(live, passed, genome):
    # Tissue support is still required under at least one fitted hypothesis.
    # At a particular locus, missing coverage is not a reversal, but a
    # measurable null or contrary contrast vetoes that locus as a witness.
    g = len(live[0][2])
    vote = np.zeros(g, dtype=bool)
    roots = {r[1] for r in live}
    for j in range(g):
        if j in roots:
            continue
        evidence = [r[2][j] for r in live]
        anchors = sorted((e for e, ok in zip(evidence, passed) if ok and e[0] >= 1.),
                         key=lambda e: -e[0])
        for e in anchors:
            windows = np.flatnonzero((genome.width >= 2) & (e[1][genome.ch] >= .95))
            for w in windows:
                bins = genome.order[genome.lo[w]:genome.hi[w]]
                need = int(np.ceil(.75 * len(bins)))
                sel = bins[e[5][bins]]
                if len(sel) < need:
                    continue
                for sign in (-1., 1.):
                    t = sign * e[4][:, sel]
                    if np.min(t.mean(axis=1)) < .10 or np.mean(np.all(t > .045, axis=0)) < .75:
                        continue
                    tested = 0
                    contradicted = False
                    for other in evidence:
                        shared = sel[other[5][sel]]
                        if len(shared) < need:
                            continue
                        tested += 1
                        qt = sign * other[4][:, shared]
                        if np.min(qt.mean(axis=1)) < .060 or np.mean(np.all(qt > .020, axis=0)) < .67:
                            contradicted = True
                            break
                    if not contradicted and tested >= max(2, (len(live) + 1) // 2):
                        vote[j] = True
                        break
                if vote[j]:
                    break
            if vote[j]:
                break
    return vote


def _aligned(e, t):
    valid = e[5] & t[5]
    if valid.sum() < 2:
        return False
    # Use both panels separately; the projection must have appreciable dosage.
    for x, y in zip(e[4][:, valid], t[4][:, valid]):
        xy, yy = np.dot(x, y), np.dot(y, y)
        if xy < .24 * yy or xy < .61 * np.sqrt(np.dot(x, x) * yy) or yy < 1e-8:
            return False
    return True


def _jitter(a, b, ids, profile, axis):
    n = len(ids)
    take = np.flatnonzero(np.abs(axis) >= .075)
    if n < 7 or take.size < 2:
        return 0.
    rates = np.exp(np.clip(profile[0][:, take], -3., 3.))
    x, y = a[ids][:, :, take], b[ids][:, :, take]
    resid = np.clip((x - y * rates) / (y * rates + 1.0), -2., 2.)
    w = axis[take] / np.abs(axis[take]).sum()
    proj = resid @ w
    proj -= np.median(proj, axis=0)
    proj = np.clip(proj, -.6, .6)
    return np.sqrt(max(0., float(np.mean(proj[:, 0] * proj[:, 1]))) * n / (n + 18.))


def _identity_after_admission(a, b, parts, clusters, admitted, stats, edges, genome, e):
    active = np.flatnonzero(admitted)
    if MEMBERSHIP_POLICY in ('unmatched_cross', 'replicated_cross', 'challenge_reference',
                             'fingerprint_link', 'fingerprint_orientation') or len(active) < 2:
        return [[int(i)] for i in active]
    compatible = np.eye(len(active), dtype=bool)
    seeds = []
    for ii, i in enumerate(active):
        for jj, j in enumerate(active[:ii]):
            zi, zj = e[i][1], e[j][1]
            if zi.size < 2 or np.argmax(zi) != np.argmax(zj):
                continue
            c = int(np.argmax(zi))
            outside = np.arange(zi.size) != c
            if max(zi[outside].max(), zj[outside].max()) >= .84:
                continue
            if not (_aligned(e[i], e[j]) or _aligned(e[j], e[i])):
                continue
            pair = genome.contrast(stats[i], stats[j])
            rest = pair[5] & (genome.bin_chr != c)
            hit = pair[5] & (genome.bin_chr == c)
            if rest.sum() < 3 or hit.sum() < 2 or pair[2] > .16 or pair[1][outside].max() > .78:
                continue
            off = np.sqrt(np.mean(pair[4][:, rest].mean(0)**2))
            if off > .076:
                continue
            # Compare both profiles on the influential chromosome after fitting
            # one scalar dosage change. A separate segment shape blocks the join.
            x = e[i][4][:, hit].ravel()
            y = e[j][4][:, hit].ravel()
            slope = np.dot(x, y) / max(np.dot(y, y), 1e-8)
            if not (.52 <= slope <= 1.93) or np.sqrt(np.mean((x - slope * y)**2)) > .085:
                continue
            compatible[ii, jj] = compatible[jj, ii] = True
            if np.any(edges[np.ix_(clusters[i], clusters[j])]):
                seeds.append((off + .25 * pair[2], ii, jj))
    return [[int(active[t]) for t in cc] for cc in _assemble(len(active), seeds, compatible)]


def partition(obs):
    a, b = _pools(obs)
    n, _, nb = a.shape
    labels = np.full(n, -1, dtype=int)
    donor = np.asarray(obs['reference_mask'], dtype=bool).copy()
    public = donor.copy()
    fitted = np.zeros(n, dtype=bool)
    usable = (b.sum(axis=(1, 2)) >= 2.) & (a.sum(axis=(1, 2)) > 0)
    ct = np.asarray(obs['coordinates'], dtype=float)
    located = np.asarray(obs['spatial_valid_mask'], dtype=bool) & np.all(np.isfinite(ct), axis=1)
    _, sec = np.unique(np.asarray(obs['section_ids']), return_inverse=True)
    rows = [np.flatnonzero(sec == v) for v in np.unique(sec)]
    _, ci = np.unique(np.asarray(obs['bin_chromosomes']), return_inverse=True)
    chroms = [np.flatnonzero(ci == v) for v in np.unique(ci)]
    genome = _Genome(chroms, nb)
    _section_adjust(a, b, rows, donor, usable, chroms)
    proposed, pieces, piece_secs, contacts = _regions(a, b, chroms, ct, located, rows, usable, donor)
    report_membership('proposed', proposed.copy())
    ps = [_profile(a, b, v) for v in pieces]
    fingerprint = MEMBERSHIP_POLICY in ('fingerprint_link', 'fingerprint_orientation')
    challenged = fingerprint or MEMBERSHIP_POLICY == 'challenge_reference'
    if fingerprint:
        clusters = _fingerprint_link(ps, piece_secs, contacts, genome, a, b, rows, usable, donor)
    else:
        link = _link if MEMBERSHIP_POLICY == 'unmatched_cross' else _replicated_link
        clusters = link(ps, piece_secs, contacts, genome)
    rid = [np.concatenate([pieces[i] for i in cc]) for cc in clusters]
    linked = labels.copy()
    for j, v in enumerate(rid):
        linked[v] = j
    report_membership('linked', linked.copy())
    stats = [_profile(a, b, v) for v in rid]
    g = len(stats)
    pooled_cache = {}

    def evaluate(base):
        ev = [genome.contrast(p, base) for p in stats]
        strength = np.array([x[0] for x in ev])
        seeds = [ev[i] for i in np.flatnonzero(strength >= 1.)]
        admitted = strength >= 1.
        weak = [i for i in range(g) if strength[i] >= .50 and ev[i][3] >= .067]
        # Pool only positive, replicated directions. Do not use other regions
        # merely because they are spatially nearby or have the same cut label.
        for i in weak:
            if admitted[i]:
                continue
            members = tuple(j for j in weak if j == i or (_aligned(ev[j], ev[i]) and _aligned(ev[i], ev[j])))
            if len(members) < 2:
                continue
            if members not in pooled_cache:
                pooled_cache[members] = _profile(a, b, np.concatenate([rid[j] for j in members]))
            q = genome.contrast(pooled_cache[members], base)
            if q[0] >= 1.:
                seeds.append(q)
                for j in members:
                    admitted[j] |= _aligned(ev[j], q)
        for i in weak:
            if any(_aligned(ev[i], t) for t in seeds):
                admitted[i] = True
        return ev, admitted

    def challenge(base, ev, admitted):
        # A tissue-level sensitivity analysis, not a sibling-level veto.
        # Both interleaved panels can reproduce the same expression program.
        anchors = [j for j in np.flatnonzero(admitted) if ev[j][0] >= 1.]
        if not anchors or not genome.chroms:
            report_decision('event_challenge', {'off_event': 0, 'section_exception': 0, 'no_anchor': 1})
            return False
        peak = np.max(np.asarray([ev[j][1] for j in anchors]), axis=0)
        c = int(np.argmax(peak))
        off = genome.bin_chr != c

        def without_event(profile):
            return profile[0], np.where(off[None, :], profile[1], np.inf)

        held = without_event(base)
        outside = [genome.contrast(without_event(stats[j]), held) for j in np.flatnonzero(admitted)]
        independent = any(e[0] >= .88 and e[3] >= .064 for e in outside)
        if independent:
            report_decision('event_challenge', {'off_event': 1, 'section_exception': 0})
            return True
        # A private single-event population without independent evidence is
        # unresolved here. Allow one strong event if its shape is reproduced
        # in pieces scored separately, without using the pooled size twice.
        for j in anchors:
            hits = []
            for i in clusters[j]:
                q = genome.contrast(ps[i], base)
                if q[0] >= 1. and q[1][c] >= 1.30 and _aligned(q, ev[j]):
                    if any(piece_secs[i] != piece_secs[k] and _aligned(q, t) and _aligned(t, q) for k, t in hits):
                        report_decision('event_challenge', {'off_event': 0, 'section_exception': 1})
                        return True
                    hits.append((i, q))
        report_decision('event_challenge', {'off_event': 0, 'section_exception': 0})
        return False

    def reference_repeats(i, ei, vi):
        # A bounded bonus for an independently observed neutral-like profile;
        # extra spots, extra fragments or proximity to the edge add no bonus.
        for h, p0 in enumerate(clusters[i]):
            for p1 in clusters[i][:h]:
                if piece_secs[p0] != piece_secs[p1] and _equiv(genome.contrast(ps[p0], ps[p1]), tight=True):
                    return True
        own_sections = set(piece_secs[clusters[i]])
        for j in range(g):
            if j != i and not vi[j] and _equiv(ei[j], tight=True):
                for p1 in clusters[j]:
                    s = piece_secs[p1]
                    if any(t != s for t in own_sections):
                        if _equiv(genome.contrast(stats[i], ps[p1]), tight=True):
                            return True
        return False

    bases = []
    vote = np.zeros(g, dtype=bool)
    ev = []
    if np.any(donor):
        fitted = donor & usable
        base = _profile(a, b, np.flatnonzero(fitted))
        ev, vote = evaluate(base)
        bases = [base]
        supported = int(vote.sum())
        if challenged and not challenge(base, ev, vote):
            vote = np.zeros(g, dtype=bool)
        report_decision('supplied_admission', {'supported': supported, 'admitted': int(vote.sum())})
    elif g > 1:
        # A no-background hypothesis is the default. Fit explicit competitors
        # only when they orient a corroborated genomic alteration elsewhere.
        candidates = []
        for i, base in enumerate(stats):
            ei, vi = evaluate(base)
            ix = np.flatnonzero(vi)
            if not len(ix):
                continue
            low = np.asarray([_equiv(x) for x in ei])
            unexplained = np.array([np.clip(x[3] / .14, 0., 2.) if np.isfinite(x[3]) else 1. for x in ei])
            lack = np.mean(np.where(vi | low, 0., unexplained))
            # Count independent altered chromosomes with saturation, not spots.
            burden = np.mean([np.maximum(x[1] - .70, 0.).clip(0., 1.).sum() for x in ei])
            shifts = []
            for j in ix:
                axis = ei[j][4].mean(0)
                jl = _jitter(a, b, rid[j], stats[j], axis)
                il = _jitter(a, b, rid[i], base, axis)
                shifts.append(np.clip((jl - il) / .075, -1., 1.))
            orient = float(np.mean(shifts))
            credibility = max(ei[j][0] for j in ix)
            rank = .46 * orient - .32 * lack - .17 * burden + .07 * min(credibility, 2.)
            candidates.append((rank, i, ei, vi))
        candidates.sort(key=lambda v: -v[0])
        report_decision('inferred_candidates', {'tested': g, 'viable': len(candidates)})
        if candidates and challenged:
            root_experiment = MEMBERSHIP_POLICY == 'fingerprint_orientation'
            ranked = []
            for rank, i, ei, vi in candidates:
                repeated = reference_repeats(i, ei, vi)
                score = (_orientation_rank(stats[i], ei, vi, repeated, clusters, ps, piece_secs, genome)
                         if root_experiment else rank + .12 * repeated)
                ranked.append((score, i, ei, vi))
            ranked.sort(key=lambda r: -r[0])
            live = []
            for r in ranked:
                if ranked[0][0] - r[0] > .10:
                    break
                if all(not _equiv(genome.contrast(stats[r[1]], stats[t[1]]), tight=True) for t in live):
                    live.append(r)
            bases = [stats[r[1]] for r in live]
            for r in live:
                fitted[rid[r[1]]] = True
            # Select plausible backgrounds before challenging the tissue call.
            # A credible orientation that fails the challenge cannot simply
            # be discarded to make a different orientation call tumour.
            passed = [challenge(base, r[2], r[3]) for base, r in zip(bases, live)]
            _, i, ev, vi = live[0]
            if root_experiment and len(live) > 1:
                vote = _witness_votes(live, passed, genome)
            elif all(passed):
                if len(live) == 1:
                    vote = vi.copy()
                    if reference_repeats(i, ev, vi):
                        public[rid[i]] = True
                else:
                    # Do not average conflicting directions or let weak pooled
                    # admissions decide an unresolved orientation.
                    for j in range(g):
                        ej = [r[2][j] for r in live]
                        vote[j] = all(x[0] >= 1. for x in ej) and all(
                            _aligned(x, y) and _aligned(y, x)
                            for h, x in enumerate(ej) for y in ej[:h])
            report_decision('reference_challenge', {'plausible': len(live),
                                                    'passed': sum(passed),
                                                    'admitted': int(vote.sum())})
        elif candidates:
            rank, i, ev, vote = candidates[0]
            vote = vote.copy()
            rivals = [r for r in candidates if rank - r[0] <= .11 and not _equiv(ev[r[1]], tight=True)]
            if MEMBERSHIP_POLICY == 'reference_mixture':
                # Marginalize orientation over a wider set. A region may win
                # without belonging to the best single baseline's population.
                live = [r for r in candidates if rank - r[0] <= .28]
                weights = np.exp((np.asarray([r[0] for r in live]) - rank) / .12)
                # Duplicate almost-equivalent references share one unit of prior mass.
                for j, r in enumerate(live):
                    multiplicity = sum(_equiv(genome.contrast(stats[r[1]], stats[t[1]]), tight=True) for t in live)
                    weights[j] /= max(1, multiplicity)
                weights /= weights.sum()
                votes = np.asarray([r[3] for r in live], dtype=float)
                vote = (weights @ votes) >= .70
                bases = [stats[r[1]] for r in live]
                for r in live:
                    fitted[rid[r[1]]] = True
                # Prefer the best credible orientation that admits each retained region.
                ev = [next((r[2][j] for r in live if r[3][j]), ev[j]) for j in range(g)]
                if not rivals and all(_equiv(genome.contrast(stats[i], t), tight=True) for t in bases):
                    public[rid[i]] = True
            else:
                live = [candidates[0]] + rivals
                bases = [stats[r[1]] for r in live]
                for r in live:
                    fitted[rid[r[1]]] = True
                    vote &= r[3]
                if not rivals:
                    public[rid[i]] = True
                    for j in range(g):
                        if not vote[j] and _equiv(ev[j], tight=True):
                            public[rid[j]] = True

    admitted_labels = np.full(n, -1, dtype=int)
    for j in np.flatnonzero(vote):
        admitted_labels[rid[j]] = j
    report_membership('admitted', admitted_labels)

    # A neutral piece cannot borrow an alteration simply by linking to an altered
    # piece. Preserve the original piece in other cases, including low power.
    kept = []
    admitted_count = int(vote.sum())
    neutral_pieces = 0
    reference_exclusions = 0
    for j in range(g):
        v = rid[j][:0]
        if vote[j]:
            sub = []
            for i in clusters[j]:
                neutral = False
                for base in bases:
                    q = genome.contrast(ps[i], base)
                    t = genome.contrast(stats[j], base)
                    if _equiv(q, tight=True) and not _aligned(q, t):
                        diff = genome.contrast(ps[i], stats[j])
                        if diff[0] >= .60 or diff[3] >= .108:
                            neutral = True
                            break
                if not neutral:
                    sub.append(pieces[i])
                else:
                    neutral_pieces += 1
            if sub:
                v = np.concatenate(sub)
                drop = fitted[v] | public[v]
                reference_exclusions += int(drop.sum())
                v = v[~drop]
        kept.append(v)
        vote[j] &= len(v) >= 3
    report_decision('membership_trim', {'neutral_pieces': neutral_pieces,
                                       'reference_spots_excluded': reference_exclusions,
                                       'groups_lost': admitted_count - int(vote.sum())})
    ids = _identity_after_admission(a, b, pieces, clusters, vote, stats, contacts, genome, ev)
    final_stats = []
    for k, cc in enumerate(ids):
        v = np.concatenate([kept[j] for j in cc])
        labels[v] = k
        final_stats.append(_profile(a, b, v))
    labels[public | donor] = -1
    report_fitted_reference(fitted.copy())
    report_membership('confirmed', labels.copy())

    # Only rescue previously unproposed spots, not members rejected as a region.
    # Require spatial consensus and a separate RNA likelihood gain in both panels.
    if len(bases) == 1 and len(final_stats):
        base = bases[0]
        before = labels.copy()
        gains = [genome.contrast(p, base) for p in final_stats]
        rate = np.exp(np.clip(base[0], -4., 4.))
        for rr in rows:
            core = rr[located[rr] & (before[rr] >= 0)]
            qry = rr[located[rr] & usable[rr] & (proposed[rr] < 0) & ~donor[rr] & ~fitted[rr] & ~public[rr]]
            if len(core) < 5 or not len(qry):
                continue
            tree = cKDTree(ct[core])
            radius = np.median(tree.query(ct[core], k=4)[0][:, -1])
            ds, js = tree.query(ct[qry], k=4)
            for s, ns, dd in zip(qry, js, ds):
                k = before[core[ns[0]]]
                if dd[-1] > 1.45 * radius or not np.all(before[core[ns]] == k):
                    continue
                z = gains[k]
                vk = z[5] & (np.abs(z[4].mean(0)) >= .09)
                if vk.sum() < 2:
                    continue
                d = np.clip(z[4][:, vk], -.8, .8)
                ll = a[s][:, vk] * d - b[s][:, vk] * rate[:, vk] * np.expm1(d)
                if np.all(ll.sum(1) > .4):
                    labels[s] = k
    return labels, public
