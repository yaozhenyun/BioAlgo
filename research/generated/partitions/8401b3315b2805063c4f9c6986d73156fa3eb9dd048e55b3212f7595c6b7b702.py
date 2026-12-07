import numpy as np
from scipy import sparse
from scipy.ndimage import uniform_filter1d
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from sklearn.cluster import ward_tree
from sklearn.neighbors import kneighbors_graph

MEMBERSHIP_POLICY = 'conditional_reference'


def report_membership(name, labels):
    pass


def report_fitted_reference(mask):
    pass


def _read(x, m, cols):
    a = np.asarray(x[:, cols], dtype=float)
    z = m[:, cols] & np.isfinite(a) & (a >= 0)
    return np.where(z, a, 0.), z


def _rna(obs):
    x = np.asarray(obs['counts'])
    m = np.asarray(obs['count_mask'], dtype=bool)
    n, g = x.shape
    chrom = np.asarray(obs['bin_chromosomes'])
    gb = np.asarray(obs['gene_to_bin'], dtype=int)
    slices = [slice(j, min(g, j + 256)) for j in range(0, g, 256)]
    total, gt = np.zeros(n), np.zeros(g)
    for sl in slices:
        a, _ = _read(x, m, sl)
        total += a.sum(axis=1)
        gt[sl] = a.sum(axis=0)
    if not np.any(total > 0):
        return None
    depth = total.copy()
    # Exposure uses the estimated fraction of transcripts that was assayed.
    for _ in range(2):
        rate = np.zeros(g)
        for sl in slices:
            _, z = _read(x, m, sl)
            den = np.einsum('ij,i->j', z, depth)
            rate[sl] = np.divide(gt[sl], den, out=np.zeros_like(den), where=den > 0)
        if rate.sum() == 0:
            return None
        rate /= rate.sum()
        frac = np.zeros(n)
        for sl in slices:
            _, z = _read(x, m, sl)
            frac += z @ rate[sl]
        depth = np.divide(total, np.maximum(frac, .05))
    med = np.median(depth[depth > 0])
    ii = np.flatnonzero((gb >= 0) & (gb < len(chrom)) & (rate > 0))
    ii = ii[np.argsort(gb[ii], kind='stable')]
    by_bin = {}
    if len(ii):
        for block in np.split(ii, np.flatnonzero(np.diff(gb[ii])) + 1):
            by_bin[int(gb[block[0]])] = block
    loci, ranges = [], []
    # Combine adjacent under-instrumented bins rather than duplicating genes
    # between discovery and confirmation. Never combine chromosomes.
    for c in np.unique(chrom):
        first = len(loci)
        pending = []
        for b in np.flatnonzero(chrom == c):
            if int(b) not in by_bin:
                continue
            pending.extend(by_bin[int(b)])
            if len(pending) >= 2:
                loci.append(np.array(pending, dtype=int))
                pending = []
        if pending and len(loci) > first:
            loci[-1] = np.r_[loci[-1], pending]
        if len(loci) > first:
            ranges.append((first, len(loci)))
    if len(loci) < 4:
        return None
    y = np.full((2, n, len(loci)), np.nan, dtype=np.float32)
    for b, genes in enumerate(loci):
        genes = genes[np.argsort(rate[genes], kind='stable')]
        for h in range(2):
            cols = genes[h::2]
            a, z = _read(x, m, cols)
            exp = depth[:, None] * rate[cols]
            w = (1. + med * rate[cols]) ** (-.65)
            cap = exp + 3. + 7. * np.sqrt(exp + .2 * exp ** 2)
            num = np.minimum(a, cap) @ w
            den = (exp * z) @ w
            v = (exp * z) @ (w * w)
            val = np.log((num + 1.5) / (den + 1.5)) + .35 * v / (den + 1.5) ** 2
            y[h, :, b] = np.where((den > .32) & (total > 2), val, np.nan)
    usable = (np.isfinite(y[0]) & np.isfinite(y[1])).sum(axis=1) >= 3
    return y, usable, _Genome(ranges)


class _Genome:
    def __init__(self, ranges):
        self.ranges = ranges
        windows = []
        for c, (a, b) in enumerate(ranges):
            length = b - a
            if length < 2:
                continue
            widths = set([2, length])
            w = 3
            while w < length:
                widths.add(w)
                w = max(w + 1, int(round(1.55 * w)))
            for w in sorted(widths):
                starts = list(range(a, b - w + 1, max(1, w // 5)))
                if starts[-1] != b - w:
                    starts.append(b - w)
                windows.extend((j, j + w, c) for j in starts)
        self.lo, self.hi, self.ch = np.asarray(windows, dtype=int).reshape(-1, 3).T
        self.width = self.hi - self.lo

    def smooth(self, x, width):
        out = np.full_like(x, np.nan, dtype=float)
        for a, b in self.ranges:
            v = x[..., a:b]
            ok = np.isfinite(v)
            k = min(width, 2 * ((b - a - 1) // 2) + 1)
            num = uniform_filter1d(np.where(ok, v, 0.).astype(float), k, axis=-1, mode='constant')
            den = uniform_filter1d(ok.astype(float), k, axis=-1, mode='constant')
            out[..., a:b] = np.divide(num, den, out=np.full_like(num, np.nan), where=den > 1.e-5)
        return out

    def sums(self, x):
        p = np.r_[0., np.cumsum(x, dtype=float)]
        return p[self.hi] - p[self.lo]


def _geom_graph(xy):
    n = len(xy)
    k = min(n, max(5, int(np.ceil(np.log2(n + 1))) + 2))
    d, j = cKDTree(xy).query(xy, k=k)
    i = np.broadcast_to(np.arange(n)[:, None], j.shape)
    nonzero = np.where((d > 0) & (i != j), d, np.inf).min(axis=1)
    v = nonzero[np.isfinite(nonzero)]
    radius = float(np.median(v)) if len(v) else 1.
    lim = max(5. * radius, 2.5 * np.quantile(v, .8)) if len(v) else 1.
    use = (i != j) & (d <= lim)
    w = np.exp(-.5 * (d[use] / max(2. * radius, 1.e-10)) ** 2)
    a = sparse.csr_matrix((w, (i[use], j[use])), shape=(n, n))
    return a.maximum(a.T).tocsr()


def _spatial_average(x, graph):
    w = graph + sparse.eye(graph.shape[0], format='csr')
    ok = np.isfinite(x)
    num = w @ np.where(ok, x, 0.)
    den = w @ ok.astype(float)
    return np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0.)


def _standard(x, floor):
    x = np.asarray(x, dtype=float)
    ok = np.isfinite(x)
    n = ok.sum(axis=0)
    a = np.where(ok, x, 0.)
    mean = a.sum(axis=0) / np.maximum(1, n)
    a = np.where(ok, x - mean, 0.)
    sd = np.sqrt((a * a).sum(axis=0) / np.maximum(1, n))
    keep = (n >= 2) & (sd > 1.e-9)
    if not keep.any():
        return np.zeros((len(x), 0))
    return np.clip(a[:, keep] / np.maximum(sd[keep], floor), -3.5, 3.5) / np.sqrt(keep.sum())


def _cut(f, graph, smallest):
    n = len(f)
    base = np.sum((f - f.mean(axis=0)) ** 2)
    if n < 2 * smallest or base <= 1.e-10:
        return [np.arange(n)]
    i, j = graph.nonzero()
    i, j = i[i < j], j[i < j]
    near = np.median(np.sum((f[i] - f[j]) ** 2, axis=1)) if len(i) else base / n
    cost = max(.022 * base, .24 * base / n ** .37, 1.65 * near * np.log1p(n))
    # Every candidate pays (k-1)*cost; its fitting error is nonnegative.
    if cost >= base:
        return [np.arange(n)]
    tree, _, _, _, heights = ward_tree(f, connectivity=graph, return_distance=True)
    size = np.ones(2 * n - 1, dtype=int)
    for j, (a, b) in enumerate(tree):
        size[n + j] = size[a] + size[b]
    active = {2 * n - 2}
    best, best_gain, improvement = tuple(active), 0., 0.
    for j in range(n - 2, -1, -1):
        extra = n - 1 - j
        if extra * cost >= base:
            break
        a, b = tree[j]
        active.remove(n + j)
        active.update((int(a), int(b)))
        improvement = min(base, improvement + .5 * heights[j] ** 2)
        gain = improvement - extra * cost
        if gain > best_gain and all(size[t] >= smallest for t in active):
            best, best_gain = tuple(sorted(active)), gain
    groups = []
    for root in best:
        todo, leaves = [root], []
        while todo:
            j = todo.pop()
            if j < n:
                leaves.append(j)
            else:
                todo.extend(tree[j - n])
        groups.append(np.array(sorted(leaves), dtype=int))
    return groups


def _propose(y, genome, valid, section, xy, spatial):
    labels = np.full(len(valid), -1, dtype=int)
    groups, homes, contacts = [], [], set()
    for s in np.unique(section):
        take = np.flatnonzero((section == s) & valid)
        good = take[spatial[take]]
        if len(take) < 5:
            continue
        geometric = len(good) >= 5 and np.any(np.ptp(xy[good], axis=0) > 0)
        ix = good if geometric else take
        x = y[0, ix].astype(float)
        for r in x:
            ok = np.isfinite(r)
            if ok.any():
                r[ok] -= np.median(r[ok])
        graph = _geom_graph(xy[ix]) if geometric else None
        fine = genome.smooth(x, 3)
        coarse = genome.smooth(x, 7)
        fine = np.where(np.isfinite(x), .60 * fine + .40 * x, fine)
        if geometric:
            fine = .38 * fine + .62 * _spatial_average(fine, graph)
            coarse = _spatial_average(_spatial_average(coarse, graph), graph)
        coords = _standard(xy[ix], 0.) if geometric else np.zeros((len(ix), 0))
        # Squared distance is .22*geometry + .51*fine + .27*coarse.
        # Each standardized block already includes the 1/sqrt(width) factor.
        f = np.column_stack((np.sqrt(.22) * coords,
                             np.sqrt(.51) * _standard(fine, .095),
                             np.sqrt(.27) * _standard(coarse, .073)))
        if f.shape[1] == 0:
            continue
        if graph is None:
            k = min(len(ix) - 1, max(4, int(np.ceil(np.log2(len(ix) + 1)))))
            graph = kneighbors_graph(f, k, mode='connectivity', include_self=False)
            graph = graph.maximum(graph.T).tocsr()
        _, components = connected_components(graph, directed=False)
        smallest = max(5, int(np.ceil(len(ix) ** .24)))
        for c in np.unique(components):
            t = np.flatnonzero(components == c)
            if len(t) < smallest:
                continue
            for part in _cut(f[t], graph[t][:, t], smallest):
                ids = ix[t[part]]
                labels[ids] = len(groups)
                groups.append(ids)
                homes.append(s)
        a, b = graph.nonzero()
        for j, k in zip(labels[ix[a]], labels[ix[b]]):
            if j >= 0 and k >= 0 and j < k:
                contacts.add((int(j), int(k)))
    return labels, groups, np.asarray(homes), contacts


def _profile(y, ix):
    a = y[:, ix, :]
    ok = np.isfinite(a)
    n = ok.sum(axis=1)
    z = np.where(ok, a, 0.).astype(float)
    mu = z.sum(axis=1) / np.maximum(1, n)
    var = np.maximum(0., (z * z).sum(axis=1) - n * mu * mu) / np.maximum(1, n - 1)
    var = (var * np.maximum(0, n - 1) + .08) / (np.maximum(0, n - 1) + 2.)
    neff = np.maximum(1., n / (1. + .32 * np.sqrt(n)))
    return np.where(n > 0, mu, np.nan), np.where(n > 0, var / neff, np.nan), var


def _normalize_sections(y, usable, section, donor, genome):
    if len(np.unique(section)) < 2:
        return
    global_mean = _profile(y, np.flatnonzero(usable))[0]
    glob_donor = _profile(y, np.flatnonzero(usable & donor))[0] if np.any(usable & donor) else None
    for s in np.unique(section):
        ix = np.flatnonzero(section == s)
        support = ix[usable[ix]]
        if not len(support):
            continue
        delta = _profile(y, support)[0] - global_mean
        hp = delta - genome.smooth(delta, 7)
        shift = np.nan_to_num(.72 * hp, nan=0.)
        d = support[donor[support]]
        if len(d) and glob_donor is not None:
            correction = _profile(y, d)[0] - glob_donor - shift
            blend = len(d) / (len(d) + 6.)
            shift += blend * np.nan_to_num(genome.smooth(correction, 3), nan=0.)
        y[:, ix, :] -= shift[:, None, :]


def _center(d, v):
    ok = np.isfinite(d).all(axis=0) & np.isfinite(v).all(axis=0)
    if ok.any():
        d = d - np.median(d[:, ok], axis=1)[:, None]
    return np.where(ok, d, np.nan), ok


def _scan(g, d, v):
    d, ok = _center(d, v)
    n = g.sums(ok)
    den = np.maximum(1, n)
    clean = np.where(ok, d, 0.)
    a, b = (g.sums(c) / den for c in clean)
    se = np.array([np.sqrt(g.sums(c) / den ** 2 + .019 ** 2) for c in np.where(ok, v, 0.)])
    amp = np.minimum(abs(a), abs(b))
    z = np.minimum(abs(a) / se[0], abs(b) / se[1])
    up = g.sums(ok & (clean[0] > .018) & (clean[1] > .018))
    down = g.sums(ok & (clean[0] < -.018) & (clean[1] < -.018))
    coherence = np.where(a > 0, up, down) / den
    keep = ((n >= 2) & (n >= .78 * g.width) & (a * b > 0) &
            (coherence >= .62) & (amp >= .045) & (z >= 1.45))
    rank = np.where(keep, np.minimum(z, 8.) * np.sqrt(np.minimum(n, 18.)) * np.minimum(amp, .45), -1.)
    events = []
    if keep.any():
        j = int(np.argmax(rank))
        lo, hi, c = int(g.lo[j]), int(g.hi[j]), int(g.ch[j])
        sg = 1 if a[j] > 0 else -1
        events.append((lo, hi, c, sg, float(amp[j]), float(z[j]), int(n[j])))
        # Re-test without the influential interval, its continuation, or its halo.
        left, right = g.ranges[c]
        x, y = lo, hi
        plateau = ok & (sg * clean[0] > .33 * amp[j]) & (sg * clean[1] > .33 * amp[j])
        while x > left and plateau[x - 1]:
            x -= 1
        while y < right and plateau[y]:
            y += 1
        outside = (g.ch != c) | (g.hi <= x - 1) | (g.lo >= y + 1)
        kk = keep & outside
        if kk.any():
            k = int(np.argmax(np.where(kk, rank, -1.)))
            events.append((int(g.lo[k]), int(g.hi[k]), int(g.ch[k]), 1 if a[k] > 0 else -1,
                           float(amp[k]), float(z[k]), int(n[k])))
    cert, qual = False, 0.
    if events:
        lo, hi, c, sg, amp0, z0, width = events[0]
        qual = min(z0 / 3., amp0 / .105)
        if len(events) == 2:
            e = events[1]
            cert = (z0 >= 2.75 and amp0 >= .083 and e[5] >= 2.5 and
                    e[4] >= max(.071, .23 * amp0) and (e[2] != c or e[5] >= 3.05))
        control = ok.copy()
        control[lo:hi] = False
        mid = .5 * (clean[0] + clean[1])
        quiet = np.count_nonzero(control & (np.abs(mid) < .62 * amp0))
        single = (quiet >= max(2, .16 * ok.sum()) and z0 >= 4.35 and
                  ((width >= 4 and amp0 >= .197) or (width >= 2 and amp0 >= .295 and z0 >= 5.1)))
        cert = bool(cert or single)
        qual += .2 * cert
    return d, v, events, cert, qual


def _compare(g, a, b):
    return _scan(g, a[0] - b[0], a[1] + b[1])


def _norm(r):
    d, v = r[:2]
    k = np.isfinite(d).all(axis=0) & np.isfinite(v).all(axis=0)
    if k.sum() < 3:
        return np.inf, np.inf
    mid = d[:, k].mean(axis=0)
    vv = .25 * v[:, k].sum(axis=0)
    return float(np.sqrt(max(0., np.mean(mid ** 2 - vv)))), float(np.sqrt(np.mean(vv)))


def _peak(r, a, z, w=2):
    return bool(r[2] and r[2][0][4] >= a and r[2][0][5] >= z and r[2][0][6] >= w)


def _assemble(genome, profiles, homes, contacts):
    n = len(profiles)
    ds = np.full((n, n), np.inf)
    can = np.zeros((n, n), dtype=bool)
    strict_links = MEMBERSHIP_POLICY == 'reciprocal'
    for i in range(n):
        for j in range(i + 1, n):
            r = _compare(genome, profiles[i], profiles[j])
            d, u = _norm(r)
            ds[i, j] = ds[j, i] = d
            within = homes[i] == homes[j]
            adjacent = (i, j) in contacts
            if within and (strict_links or (not adjacent and d > .035)):
                continue
            limit = (.067 if within else .075) + .08 * min(.10, u)
            if d <= limit and u < .19 and not r[3] and not _peak(r, .086, 2.65):
                can[i, j] = can[j, i] = True
    pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            if not can[i, j]:
                continue
            cross = homes[i] != homes[j]
            if cross:
                a = np.flatnonzero((homes == homes[j]) & can[i])
                b = np.flatnonzero((homes == homes[i]) & can[j])
                slack = .006 if strict_links else .022
                if ds[i, j] > min(ds[i, a]) + slack or ds[i, j] > min(ds[j, b]) + slack:
                    can[i, j] = can[j, i] = False
                    continue
            pairs.append((ds[i, j] + (.008 if cross else 0.), i, j))
    # Explicit unmatched option. Each pair of leaves must permit a join;
    # an admissible chain of contacts is not itself a candidate identity.
    owner = np.arange(n)
    pieces = {i: [i] for i in range(n)}
    for _, i, j in sorted(pairs):
        a, b = owner[i], owner[j]
        if a == b:
            continue
        if can[np.ix_(pieces[a], pieces[b])].all():
            owner[pieces[b]] = a
            pieces[a].extend(pieces.pop(b))
    return [sorted(pieces[k]) for k in sorted(pieces)]


def _link_populations(g, profiles, homes, contacts, ref):
    k = len(profiles)
    dist = np.full((k, k), np.inf)
    gain = np.zeros((k, k))
    can = np.zeros((k, k), dtype=bool)
    anchored = [_compare(g, p, ref) for p in profiles] if ref is not None else None
    for i in range(k):
        for j in range(i + 1, k):
            same = homes[i] == homes[j]
            r = _compare(g, profiles[i], profiles[j])
            d, u = _norm(r)
            ok = np.isfinite(r[0]).all(axis=0)
            if ok.sum() < max(3, .5 * len(ok)) or u >= .18:
                continue
            # Signed cross-panel products do not reward unreplicated noise.
            x = g.smooth(r[0], 3)[:, ok]
            broad = np.sqrt(max(0., float(np.mean(x[0] * x[1]))))
            cost = max(.84 * d, .93 * broad) + .15 * u
            if r[3] or _peak(r, .079, 2.5):
                continue
            if anchored is not None:
                separates_normal = False
                for a, b in ((i, j), (j, i)):
                    strong, weak = anchored[a], anchored[b]
                    if _peak(strong, .085, 2.55) and _norm(weak)[0] < .053:
                        fit, z = _event_fit(weak, strong[2][0])
                        if fit < .036 and z < 1.3:
                            separates_normal = True
                if separates_normal:
                    continue
            adjacent = (i, j) in contacts
            limit = (.069 if adjacent else .050) if same else .084
            if cost >= limit:
                continue
            can[i, j] = can[j, i] = True
            dist[i, j] = dist[j, i] = cost
            # Cross-section matches pay a small complexity cost; a private
            # population need not take a weak partner to enter the solution.
            gain[i, j] = gain[j, i] = limit - cost - (.006 if not same else .004)

    reciprocal = MEMBERSHIP_POLICY == 'reciprocal_blocks'
    for i in range(k):
        for j in range(i + 1, k):
            if not can[i, j]:
                continue
            if homes[i] == homes[j]:
                if reciprocal:
                    gain[i, j] = gain[j, i] = 0.
                continue
            margin = 0.
            for a, b in ((i, j), (j, i)):
                # Compatible fragments of the target are not rival identities.
                rivals = np.flatnonzero((homes == homes[b]) & can[a] & ~can[b])
                rivals = rivals[rivals != b]
                if len(rivals):
                    slack = .010 if reciprocal else .006
                    margin = max(margin, dist[i, j] + slack - dist[a, rivals].min())
            if reciprocal and margin > 0.:
                gain[i, j] = gain[j, i] = 0.
            else:
                gain[i, j] -= .85 * margin
                gain[j, i] = gain[i, j]

    if reciprocal:
        # Reciprocal edges initiate joins; all cross-pairs must support them.
        pieces = {i: [i] for i in range(k)}
        owner = np.arange(k)
        edges = [(gain[i, j], i, j) for i in range(k) for j in range(i + 1, k)
                 if gain[i, j] > 0.]
        for _, i, j in sorted(edges, key=lambda edge: (-edge[0], edge[1], edge[2])):
            a, b = owner[i], owner[j]
            if a != b and np.all(gain[np.ix_(pieces[a], pieces[b])] > 0.):
                owner[pieces[b]] = a
                pieces[a].extend(pieces.pop(b))
        return [sorted(v) for v in pieces.values()]

    def value(a):
        if len(a) < 2:
            return 0.
        # Discount repeated pair evidence within a large population.
        return .5 * gain[np.ix_(a, a)].sum() / (len(a) - 1) ** .40

    pieces = [[i] for i in range(k)]
    for _ in range(3):
        changed = False
        while True:
            best, move = 1.e-8, None
            scores = [value(a) for a in pieces]
            for i, a in enumerate(pieces):
                for j in range(i + 1, len(pieces)):
                    b = pieces[j]
                    if can[np.ix_(a, b)].all():
                        delta = value(a + b) - scores[i] - scores[j]
                        if delta > best:
                            best, move = delta, (i, j)
            if move is None:
                break
            i, j = move
            pieces[i].extend(pieces.pop(j))
            changed = True
        # Include a singleton destination. This is also a way to undo a join
        # after the other sections have been assembled into populations.
        for node in range(k):
            i = next(j for j, a in enumerate(pieces) if node in a)
            a = pieces[i]
            rest = [v for v in a if v != node]
            loss = value(a) - value(rest)
            best, target = 1.e-8, None
            if rest and -loss > best:
                best, target = -loss, len(pieces)
            for j, b in enumerate(pieces):
                if i != j and can[node, b].all():
                    delta = value(b + [node]) - value(b) - loss
                    if delta > best:
                        best, target = delta, j
            if target is not None:
                if target == len(pieces):
                    pieces.append([node])
                else:
                    pieces[target].append(node)
                pieces[i] = rest
                if not rest:
                    pieces.pop(i)
                changed = True
        if not changed:
            break
    return sorted(sorted(a) for a in pieces)


def _labels(n, groups):
    out = np.full(n, -1, dtype=int)
    for j, ix in enumerate(groups):
        out[ix] = j
    return out


def _cos(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    x, y = a[ok], b[ok]
    den = np.linalg.norm(x) * np.linalg.norm(y)
    return float(x @ y / den) if den > 1.e-9 else 0.


def _event_fit(r, e):
    lo, hi, _, sg, _, _, _ = e
    d, v = r[0][:, lo:hi], r[1][:, lo:hi]
    ok = np.isfinite(d).all(axis=0) & np.isfinite(v).all(axis=0)
    n = int(ok.sum())
    if n < max(2, .6 * (hi - lo)):
        return 0., 0.
    a = sg * d[:, ok].mean(axis=1)
    se = np.sqrt(v[:, ok].sum(axis=1) / n ** 2 + .019 ** 2)
    return float(a.min()), float((a / se).min())


def _backgrounds(y, g, groups, prof):
    k = len(groups)
    if k < 2:
        return []
    contrast = [[None] * k for _ in range(k)]
    eq = np.eye(k, dtype=bool)
    for i in range(k):
        for j in range(i + 1, k):
            r = contrast[i][j] = _compare(g, prof[j], prof[i])
            s = (-r[0], r[1], [(a,b,c,-sg,v,z,w) for a,b,c,sg,v,z,w in r[2]], r[3], r[4])
            contrast[j][i] = s
            d, u = _norm(r)
            eq[i, j] = eq[j, i] = d <= .048 and u < .16 and not _peak(r, .082, 2.45)
    rough, noise = [], []
    for p in prof:
        hp = p[0] - g.smooth(p[0], 5)
        v = abs(hp[np.isfinite(hp)])
        rough.append(.027 + (np.median(v) if len(v) else 0.))
        v = p[2][np.isfinite(p[0])]
        noise.append(.025 + (np.median(v) if len(v) else 0.))
    rough, noise = np.array(rough), np.array(noise)
    hyp = {}
    for i in range(k):
        near = [i]
        for j in np.flatnonzero(eq[i]):
            if j != i and eq[j, near].all():
                near.append(int(j))
        others = [j for j in range(k) if j not in near]
        witnesses = [j for j in others if _peak(contrast[i][j], .065, 1.9)]
        if not witnesses:
            continue
        # A plausible root can explain a shared departure in distinct populations.
        # Multiple copies of an indistinguishable profile do not add trunk evidence.
        trunk = 0.
        for j in witnesses:
            r = contrast[i][j]
            for l in witnesses:
                if l <= j or eq[j, l] or not _peak(contrast[j][l], .067, 2.):
                    continue
                a, z = _event_fit(contrast[i][l], r[2][0])
                if z > 1.65 and a > .055:
                    sim = _cos(r[0].mean(axis=0), contrast[i][l][0].mean(axis=0))
                    trunk = max(trunk, min(1., a / .16) * max(0., sim))
        fraction = sum(1. if contrast[i][j][3] else .40 for j in witnesses) / max(1, len(others))
        roughterm = np.clip(np.log(rough[i] / np.median(rough)), -.85, .85)
        noisefactor = np.clip(np.log(noise[i] / np.median(noise)), -.9, .9)
        score = .44 * fraction + 1.18 * trunk - .24 * roughterm - .31 * noisefactor
        key = tuple(sorted(near))
        if key not in hyp or score > hyp[key][0]:
            ix = np.unique(np.concatenate([groups[j] for j in key]))
            hyp[key] = (float(score), ix, _profile(y, ix), key)
    return sorted(hyp.values(), key=lambda h: (-h[0], h[3]))


def _regional(y, g, groups, comparisons, ref, barred):
    score = np.array([r[4] if r[3] else 0. for r in comparisons])
    score[list(barred)] = 0.
    pooled = set()
    for i, r in enumerate(comparisons):
        if i in barred or not _peak(r, .062, 1.85):
            continue
        t = r[0].mean(axis=0)
        members = []
        for j, s in enumerate(comparisons):
            if j in barred:
                continue
            a, z = _event_fit(s, r[2][0])
            if j == i or (a >= .041 and z >= 1.12 and _cos(t, s[0].mean(axis=0)) > .20):
                members.append(j)
        key = tuple(members)
        if len(key) < 2 or key in pooled:
            continue
        pooled.add(key)
        p = _profile(y, np.concatenate([groups[j] for j in key]))
        q = _compare(g, p, ref)
        if not q[3]:
            continue
        for j in key:
            a, z = _event_fit(comparisons[j], q[2][0])
            if a >= .048 and z >= 1.38:
                score[j] = max(score[j], min(.82 * q[4], z / 2., a / .077))
    return score


def _siblings(g, prof, comparisons, strength, groups):
    use = sorted(np.flatnonzero(strength > 0), key=lambda i: (-strength[i], -len(groups[i]), i))
    # Compare the one-program explanation with a distinct profile. Fit the
    # amplitude on discovery genes, then check the residual on both panels.
    cache = {}
    def pair(i, j):
        key = (min(i, j), max(i, j))
        if key in cache:
            return cache[key]
        r = _compare(g, prof[i], prof[j])
        raw, v = r[:2]
        t = .5 * (comparisons[i][0] + comparisons[j][0])
        ok = np.isfinite(raw[0]) & np.isfinite(t[0])
        beta = 0.
        if ok.sum() >= 3:
            xx = t[0, ok]
            yy = raw[0, ok]
            den = xx @ xx
            if den > .004:
                beta = float(np.clip((xx @ yy) / den, -1.8, 1.8))
        residual = np.where(np.isfinite(t), raw - beta * t, raw)
        q = _scan(g, residual, v * (1. + .22 * beta * beta))
        if MEMBERSHIP_POLICY == 'marginal':
            distinct = q[3] or _peak(q, .122, 3.15, 3)
        else:
            distinct = q[3] or (_peak(q, .074, 2.38) and _peak(r, .071, 2.05))
        d, u = _norm(r)
        rd, ru = _norm(q)
        compatible = not distinct and (d <= .107 + .10 * min(u, .15) or
                                      (rd < .067 and ru < .18 and abs(beta) > .26))
        cache[key] = (bool(distinct), bool(compatible), d)
        return cache[key]
    retained = []
    for j in use:
        if not retained or all(pair(j, cluster[0])[0] for cluster in retained):
            retained.append([j])
            continue
        targets = []
        for k, cluster in enumerate(retained):
            if all(pair(j, i)[1] for i in cluster):
                targets.append((max(pair(j, i)[2] for i in cluster), k))
        if targets:
            targets.sort()
            if len(targets) == 1 or targets[0][0] + .017 < targets[1][0]:
                retained[targets[0][1]].append(j)
    return [np.concatenate([groups[j] for j in cluster]) for cluster in retained]


def _panel_interval(g, r, blocked, amp, zlim, direction=0):
    v = np.where(blocked[None, :], np.nan, r[1])
    d, ok = _center(np.where(blocked[None, :], np.nan, r[0]), v)
    if not len(g.lo):
        return None
    clean = np.where(ok, d, 0.)
    n = g.sums(ok)
    den = np.maximum(n, 1.)
    a = g.sums(clean[0]) / den
    se = np.sqrt(np.maximum(0., g.sums(np.where(ok, v[0], 0.))) / den ** 2 + .019 ** 2)
    z = np.abs(a) / se
    pos = g.sums(ok & (clean[0] > .018))
    neg = g.sums(ok & (clean[0] < -.018))
    good = ((n >= 2) & (n >= .78 * g.width) & (g.sums(blocked) == 0) &
            (np.where(a > 0, pos, neg) >= .65 * den) & (np.abs(a) >= amp) & (z >= zlim))
    if direction:
        good &= direction * a > 0.
    if not np.any(good):
        return None
    rank = np.minimum(z, 8.) * np.sqrt(np.minimum(n, 18.)) * np.minimum(np.abs(a), .45)
    j = int(np.argmax(np.where(good, rank, -1.)))
    lo, hi, c = int(g.lo[j]), int(g.hi[j]), int(g.ch[j])
    sign = 1 if a[j] > 0 else -1
    ix = np.flatnonzero(ok[lo:hi]) + lo
    # The confirmation panel does not choose a new width, position or sign.
    b = sign * d[1, ix]
    bamp = float(b.mean())
    bz = bamp / np.sqrt(v[1, ix].sum() / len(ix) ** 2 + .019 ** 2)
    if bamp < amp or bz < zlim or np.mean(b > .018) < .65:
        return None
    return (lo, hi, c, sign, min(abs(float(a[j])), bamp), min(float(z[j]), float(bz)), len(ix))


def _tissue_ticket(g, r, replicate):
    blank = np.zeros(r[0].shape[1], dtype=bool)
    first = _panel_interval(g, r, blank, .079, 2.55)
    if first is None:
        return ()
    lo, hi, c, sign, amp, z, width = first
    left, right = g.ranges[c]
    omit = blank.copy()
    omit[left:right] = True
    second = _panel_interval(g, r, omit, max(.065, .24 * amp), 2.35)
    if second is not None:
        return first, second
    # Allow a separate, opposite event on the same chromosome, but do not
    # count the dominant plateau, its continuation or its immediate halo.
    d = r[0]
    plateau = np.all(sign * d > .33 * amp, axis=0)
    a, b = lo, hi
    while a > left and plateau[a - 1]:
        a -= 1
    while b < right and plateau[b]:
        b += 1
    omit[:] = False
    omit[max(left, a - 1):min(right, b + 1)] = True
    second = _panel_interval(g, r, omit, max(.078, .26 * amp), 2.9, -sign)
    # Require the second sign even on the original centering, so deleting a
    # large alteration cannot alone create a compensating event.
    if second is not None:
        effect, zz = _event_fit(r, second)
        if effect >= .064 and zz >= 2.25:
            return first, second
    if width < 3 or amp < .205 or z < 4.35:
        return ()
    finite = np.isfinite(d).all(axis=0)
    quiet = finite & (np.max(np.abs(d), axis=0) < .53 * amp)
    if np.count_nonzero(quiet & ~omit) < max(3, .19 * finite.sum()):
        return ()
    flanks = (quiet[max(left, a - 3):a].sum() >= 2 and
              quiet[b:min(right, b + 3)].sum() >= 2)
    if (flanks and width >= 4 and amp >= .26 and z >= 5.0) or replicate(first):
        return (first,)
    return ()


def _regional_admission(y, g, groups, profiles, section, ref, ref_ids, roots):
    comparisons = [_compare(g, p, ref) for p in profiles]
    normal = np.array([not _peak(r, .043, 1.25) and _norm(r)[0] < .057
                       for r in comparisons], dtype=bool)
    normal[list(roots)] = True
    scores = np.zeros(len(groups))
    local_ref = {}
    for s in np.unique(section[ref_ids]):
        ix = ref_ids[section[ref_ids] == s]
        if len(ix) >= 5:
            local_ref[s] = _profile(y, ix)
    seen = set()

    def test(key):
        if key in seen:
            return
        seen.add(key)
        ids = groups[key[0]] if len(key) == 1 else np.concatenate([groups[j] for j in key])
        r = comparisons[key[0]] if len(key) == 1 else _compare(g, _profile(y, ids), ref)

        def replicate(event):
            hits = 0
            for s, baseline in local_ref.items():
                ix = ids[section[ids] == s]
                if len(ix) < 5:
                    continue
                effect, z = _event_fit(_compare(g, _profile(y, ix), baseline), event)
                hits += effect >= max(.092, .40 * event[4]) and z >= 2.15
            return hits >= 2

        ticket = _tissue_ticket(g, r, replicate)
        if not ticket:
            return
        for j in key:
            if len(key) == 1:
                scores[j] = max(scores[j], min(ticket[0][4] / .10, ticket[0][5] / 3.))
                continue
            # Pooling establishes regional evidence, not identity. Check each
            # intact population at the fixed intervals before admitting it.
            effect, z = _event_fit(comparisons[j], ticket[0])
            if effect < .047 or z < 1.46:
                continue
            if len(ticket) == 2:
                other, oz = _event_fit(comparisons[j], ticket[1])
                if other < max(.030, .25 * ticket[1][4]) or oz < .95:
                    continue
            elif effect < .62 * ticket[0][4] or z < 2.55:
                continue
            scores[j] = max(scores[j], min(effect / .082, z / 2.3))

    active = [j for j, r in enumerate(comparisons) if not normal[j] and _peak(r, .057, 1.65)]
    for j in active:
        test((j,))
    for i in active:
        r = comparisons[i]
        seed = r[2][0]
        signature = r[0].mean(axis=0)
        pool = [i]
        for j in active:
            if j != i:
                a, z = _event_fit(comparisons[j], seed)
                if a >= .043 and z >= 1.16 and _cos(signature, comparisons[j][0].mean(axis=0)) > .23:
                    pool.append(j)
        if len(pool) >= 2:
            test(tuple(sorted(pool)))
    return scores, normal


def partition(obs):
    donor = np.asarray(obs['reference_mask'], dtype=bool).copy()
    n = len(donor)
    neg = np.full(n, -1, dtype=int)
    fitted = np.zeros(n, dtype=bool)
    public = donor.copy()
    data = _rna(obs) if n else None
    if data is None:
        report_membership('proposed', neg.copy())
        report_membership('confirmed', neg.copy())
        report_fitted_reference(fitted)
        return neg, public
    y, usable, g = data
    xy = np.asarray(obs['coordinates'], dtype=float)
    spatial = np.asarray(obs['spatial_valid_mask'], dtype=bool) & np.isfinite(xy).all(axis=1)
    _, section = np.unique(np.asarray(obs['section_ids']), return_inverse=True)
    proposed, pieces, homes, contacts = _propose(y, g, usable & ~donor, section, xy, spatial)
    report_membership('proposed', proposed.copy())
    _normalize_sections(y, usable, section, donor, g)
    p = [_profile(y, ix) for ix in pieces]
    donor_ids = np.flatnonzero(donor & usable)
    ref = _profile(y, donor_ids) if len(donor_ids) else None
    assembly = _link_populations(g, p, homes, contacts, ref)
    groups = [np.concatenate([pieces[j] for j in z]) for z in assembly]
    report_membership('linked', _labels(n, groups))
    prof = [_profile(y, ix) for ix in groups]
    keep = np.zeros(len(groups), dtype=bool)
    if donor.any():
        if ref is not None:
            fitted[donor_ids] = True
            scores, _ = _regional_admission(y, g, groups, prof, section, ref, donor_ids, ())
            keep = scores > 0.
    else:
        hyp = _backgrounds(y, g, groups, prof)
        if hyp:
            top = hyp[0][0]
            choices = []
            for h in hyp:
                if h[0] < top - .28:
                    break
                # Overlapping fits are not independent votes for a root.
                if not any(set(h[3]).intersection(q[3]) for q in choices):
                    choices.append(h)
            w = np.exp(np.array([h[0] - top for h in choices]) / .11)
            w /= w.sum()
            ev, bg = [], []
            for _, ids, baseline, roots in choices:
                fitted[ids] = True
                e, b = _regional_admission(y, g, groups, prof, section, baseline, ids, roots)
                ev.append(e > 0.)
                bg.append(b)
            ev, bg = np.asarray(ev), np.asarray(bg)
            background = w @ bg
            if MEMBERSHIP_POLICY == 'conditional_reference':
                credible = w >= .25 * w.max()
                keep = np.any(ev[credible], axis=0) & ~np.any(bg[credible], axis=0)
            else:
                keep = (w @ ev >= .57) & (background < .34)
            if w[0] >= .86 and np.any(keep):
                public[choices[0][1]] = True
    report_fitted_reference(fitted.copy())
    labels = _labels(n, [groups[i] for i in np.flatnonzero(keep)])
    report_membership('admitted', labels.copy())
    labels[public | donor] = -1
    # No final sibling veto, retrospective merge or nearest-centroid fill.
    report_membership('confirmed', labels.copy())
    return labels, public
