import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.cluster import ward_tree

MEMBERSHIP_POLICY = 'conservative_link'


def report_membership(name, labels):
    pass


def report_fitted_reference(mask):
    pass


def _blocks(mapping, chromosomes, good):
    # Adjacent bins with few informative genes are pooled before making holdouts.
    use = np.flatnonzero(good & (mapping >= 0) & (mapping < len(chromosomes)))
    by_bin = {}
    for g in use:
        by_bin.setdefault(int(mapping[g]), []).append(g)
    blocks, runs = [], []
    for chrom in np.unique(chromosomes):
        start = len(blocks)
        pending = []
        span = 0
        for b in np.flatnonzero(chromosomes == chrom):
            genes = by_bin.get(int(b), [])
            if not genes:
                if len(pending) >= 2:
                    blocks.append(pending)
                pending, span = [], 0
                continue
            pending.extend(genes)
            span += 1
            if len(pending) >= 6 or span >= 3:
                if len(pending) >= 2:
                    blocks.append(pending)
                pending, span = [], 0
        if len(pending) >= 2:
            blocks.append(pending)
        if len(blocks) > start:
            runs.append((start, len(blocks)))
    return blocks, runs


def _rna(obs):
    x = np.asarray(obs['counts'], dtype=float)
    m = np.asarray(obs['count_mask'], dtype=bool) & np.isfinite(x) & (x >= 0)
    x = np.where(m, x, 0.)
    total = x.sum(axis=1)
    positive = total > 0
    depth = total / max(1., np.median(total[positive]) if positive.any() else 1.)
    # Fit the count exposure on the genes that were actually observed in each spot.
    for _ in range(3):
        abundance = x.sum(axis=0) / np.maximum(np.einsum('ij,i->j', m, depth), 1.e-8)
        expected_total = np.einsum('ij,j->i', m, abundance)
        depth = np.divide(total, expected_total, out=np.zeros_like(total), where=expected_total > 0)
    blocks, runs = _blocks(np.asarray(obs['gene_to_bin']), np.asarray(obs['bin_chromosomes']), (x.sum(axis=0) >= 3) & (abundance > 0))
    z = np.zeros((len(x), 2, len(blocks)))
    w = np.zeros_like(z)
    for j, genes in enumerate(blocks):
        g = np.asarray(genes)
        g = g[np.argsort(-abundance[g], kind='stable')]
        for p in range(2):
            gp = g[p::2]
            # A single abundant gene must not stand in for an interval.
            a = abundance[gp]
            cap = np.minimum(1., 3. * np.median(a) / a)
            yy = np.einsum('ij,j->i', x[:, gp], cap)
            ee = depth * np.einsum('ij,j->i', m[:, gp], a * cap)
            z[:, p, j] = np.clip(np.log((yy + 2.) / (ee + 2.)), -2.2, 2.2)
            w[:, p, j] = ee / (ee + 5.)
    if blocks:
        location = (np.clip(z, -.65, .65) * w).sum(axis=2) / np.maximum(w.sum(axis=2), 1.e-8)
        z -= location[:, :, None]
    return z, w, runs


def _smooth(x, runs, radius):
    out = np.empty_like(x)
    for lo, hi in runs:
        a = x[..., lo:hi]
        t = np.arange(hi - lo)
        l, r = np.maximum(t - radius, 0), np.minimum(t + radius + 1, hi - lo)
        cs = np.concatenate((np.zeros(a.shape[:-1] + (1,)), np.cumsum(a, axis=-1)), axis=-1)
        out[..., lo:hi] = (cs[..., r] - cs[..., l]) / (r - l)
    return out


def _summary(z, w, ix):
    a, b = z[ix], w[ix]
    mass = b.sum(axis=0)
    mu = (a * b).sum(axis=0) / np.maximum(mass, 1.e-8)
    scatter = (b * (a - mu) ** 2).sum(axis=0) / np.maximum(mass, 1.e-8)
    # Discount spot replication: nearby RNA measurements are not independent.
    var = (scatter + .012) / np.maximum(mass / 2., 1.) + .017 ** 2
    return mu, var, mass


def _normalize_sections(z, w, sec, donor, runs):
    chosen = np.flatnonzero(donor & (w.sum(axis=(1, 2)) > 0))
    all_ix = np.flatnonzero(w.sum(axis=(1, 2)) > 0)
    if not len(all_ix):
        return
    all_bg = _summary(z, w, all_ix)
    donated = _summary(z, w, chosen) if len(chosen) else None
    shifts = []
    for sid in np.unique(sec):
        ix = np.flatnonzero(sec == sid)
        dd = ix[donor[ix] & (w[ix].sum(axis=(1, 2)) > 0)]
        if donated is not None and len(dd) >= 3:
            loc = _summary(z, w, dd)
            # Only donor-supported bins get a low-frequency section correction.
            mass = np.minimum(loc[2], donated[2])
            d = np.clip(loc[0] - donated[0], -.5, .5) * mass / (mass + 4.)
        else:
            loc = _summary(z, w, ix)
            mass = np.minimum(loc[2], all_bg[2])
            d = np.where(mass >= 1.5, loc[0] - all_bg[0], 0.)
            # Do not use the section-average contiguous signal as a batch effect.
            d = np.clip(d - _smooth(d, runs, 2), -.10, .10) * mass / (mass + 8.)
        shifts.append((ix, d))
    for ix, d in shifts:
        z[ix] -= d


def _cut_tree(f, graph, min_size):
    n = len(f)
    if n < min_size:
        return []
    baseline = float(((f - f.mean(axis=0)) ** 2).sum())
    # Objective = total within-group squared distance + price per group.
    # Even a perfect fit saves at most baseline compared with one group.
    price = max(1.05, .023 * baseline, .24 * np.log1p(n))
    if n < 2 * min_size or price >= baseline:
        return [np.arange(n)]
    children = ward_tree(f, connectivity=graph, return_distance=False)[0]
    size = np.ones(2 * n - 1, dtype=int)
    means = np.zeros((2 * n - 1, f.shape[1]))
    means[:n] = f
    loss = np.zeros(2 * n - 1)
    best = np.full(2 * n - 1, np.inf)
    split = np.zeros(2 * n - 1, dtype=bool)
    if min_size == 1:
        best[:n] = price
    for k, (i, j) in enumerate(children, n):
        ni, nj = size[i], size[j]
        size[k] = ni + nj
        means[k] = (ni * means[i] + nj * means[j]) / size[k]
        loss[k] = loss[i] + loss[j] + ni * nj / size[k] * np.sum((means[i] - means[j]) ** 2)
        if size[k] >= min_size:
            best[k] = loss[k] + price
        # A subtree whose entire fitting loss cannot buy another group stays intact.
        if loss[k] > price and best[i] + best[j] < best[k]:
            best[k], split[k] = best[i] + best[j], True
    roots, stack = [], [2 * n - 2]
    while stack:
        k = stack.pop()
        if split[k]:
            stack.extend(children[k - n])
        else:
            roots.append(k)
    groups = []
    for root in roots:
        leaf, stack = [], [root]
        while stack:
            k = stack.pop()
            if k < n:
                leaf.append(k)
            else:
                stack.extend(children[k - n])
        groups.append(np.asarray(leaf, dtype=int))
    return groups


def _propose(z, w, runs, xy, sec, eligible):
    labels = np.full(len(z), -1, dtype=np.int64)
    pieces, edges = [], []
    for sid in np.unique(sec[eligible]):
        ix = np.flatnonzero(eligible & (sec == sid))
        n = len(ix)
        if n < 4:
            continue
        raw = xy[ix] - np.median(xy[ix], axis=0)
        raw /= max(np.max(np.abs(raw)), 1.e-12)
        ds, nn = cKDTree(raw).query(raw, k=min(9, n))
        nz = ds[:, 1:][ds[:, 1:] > 0]
        scale = np.median(nz) if len(nz) else 1.
        row = np.repeat(np.arange(n), nn.shape[1])
        col = nn.ravel()
        d = ds.ravel()
        keep = (row != col) & (d <= 3.5 * scale)
        row, col, d = row[keep], col[keep], d[keep]
        edge_weight = 1. / (1. + (d / max(scale, 1.e-12)) ** 2)
        graph = csr_matrix((edge_weight, (row, col)), shape=(n, n))
        graph = graph.maximum(graph.T).tocsr()
        gr, gc = graph.nonzero()
        edges.append((ix[gr], ix[gc]))
        a, b = (z[ix] * w[ix]).sum(axis=1), w[ix].sum(axis=1)
        norm = 1. + np.asarray(graph.sum(axis=1)).ravel()[:, None]
        feature_blocks = []
        for t in range(2):
            a, b = (a + graph @ a) / norm, (b + graph @ b) / norm
            for radius in (1, 3):
                v = _smooth(a, runs, radius) / np.maximum(_smooth(b, runs, radius), 1.e-8)
                center = np.median(v, axis=0)
                v = (v - center) * np.minimum(1., _smooth(b, runs, radius) / .55)
                # Width cannot buy influence. Each scale has a budget for total
                # squared distance, not a budget per column. The floor keeps a
                # constant or nearly constant molecular block from gaining weight.
                scale_col = np.sqrt((v * v).mean(axis=0) + .045 ** 2)
                v = np.clip(v / scale_col, -3., 3.)
                rms = np.sqrt(((v - v.mean(axis=0)) ** 2).sum() / n)
                feature_blocks.append(v * np.sqrt(.60 / 4.) / max(rms, .45 * np.sqrt(v.shape[1])))
        geo = raw - raw.mean(axis=0)
        geo *= np.sqrt(.40) / max(np.sqrt((geo * geo).sum() / n), 1.e-12)
        f = np.column_stack([geo] + feature_blocks)
        _, components = connected_components(graph, directed=False)
        min_size = max(4, int(np.ceil(.014 * n)))
        for c in np.unique(components):
            local = np.flatnonzero(components == c)
            for take in _cut_tree(f[local], graph[local][:, local], min_size):
                ids = ix[local[take]]
                labels[ids] = len(pieces)
                pieces.append(ids)
    return labels, pieces, edges


def _difference(a, b):
    return a[0] - b[0], a[1] + b[1], np.minimum(a[2], b[2])


class _Scan:
    def __init__(self, runs, b):
        windows = []
        self.chrom = np.zeros(b, dtype=int)
        for c, (lo, hi) in enumerate(runs):
            self.chrom[lo:hi] = c
            for width in sorted(set((2, 3, 5, 8, 13, hi - lo))):
                if 2 <= width <= hi - lo:
                    windows.extend((i, i + width, c) for i in range(lo, hi - width + 1))
        self.l, self.r, self.c = np.asarray(windows, dtype=int).reshape(-1, 3).T
        self.width = self.r - self.l

    def __call__(self, contrast, omit=None):
        d, v, mass = contrast
        valid = (mass.min(axis=0) >= 1.15) & np.isfinite(d).all(axis=0)
        if omit is not None:
            valid &= self.chrom != omit
        enough = valid.sum() >= (4 if omit is None else 3)
        d = d - np.median(d[:, valid], axis=1)[:, None] if valid.any() else d.copy()
        d = np.where(valid, d, 0.)
        def pool(x):
            cs = np.concatenate((np.zeros(x.shape[:-1] + (1,)), np.cumsum(x, axis=-1)), axis=-1)
            return cs[..., self.r] - cs[..., self.l]
        nn = pool(valid.astype(float))
        mm = pool(d) / np.maximum(nn, 1.)
        se = np.sqrt(pool(np.where(valid, v, 0.))) / np.maximum(nn, 1.)
        amp = np.min(np.abs(mm), axis=0)
        sg = np.sign(mm[0])
        hf_ok = valid[1:] & valid[:-1] & (self.chrom[1:] == self.chrom[:-1])
        jump = np.abs(np.diff(d.mean(axis=0)))[hf_ok]
        hf = min(.13, np.median(jump)) if len(jump) else 0.
        zstat = np.min(np.abs(mm) / np.sqrt(se * se + .023 ** 2 + (.46 * hf) ** 2), axis=0)
        concordant = np.min(d, axis=0) > .035
        opposite = np.max(d, axis=0) < -.035
        coherent = np.where(sg > 0, pool(concordant.astype(float)), pool(opposite.astype(float)))
        ok = enough & (nn >= .80 * self.width) & (nn >= 2) & (coherent >= .60 * nn) & (mm[0] * mm[1] > 0) & (amp >= .072)
        score = np.where(ok, zstat, 0.)
        k = int(np.argmax(score)) if len(score) and np.max(score) > 0 else -1
        top, second, effect, quiet, off_count, edge = 0., 0., 0., np.inf, 0, False
        if k >= 0:
            top, effect = float(score[k]), float(amp[k])
            second = float(np.max(np.where((self.c != self.c[k]) & (amp >= .085), score, 0.)))
            outside = valid.copy()
            outside[self.l[k]:self.r[k]] = False
            off_count = int(outside.sum())
            quiet = float(np.median(np.abs(d[:, outside]))) if off_count else np.inf
            shoulders = [a for a in (self.l[k] - 1, self.r[k]) if 0 <= a < len(valid) and valid[a] and self.chrom[a] == self.c[k]]
            if shoulders:
                edge = np.any(sg[k] * d[:, shoulders].mean(axis=0) < .65 * effect)
            else:
                edge = bool(self.width[k] == np.sum(self.chrom == self.c[k]))
        return dict(k=k, top=top, other=second, effect=effect, quiet=quiet, off=off_count, edge=edge, score=score, mean=mm, se=se, nn=nn)


def _core(e, strict=False):
    if e['top'] >= 3.05 and e['effect'] >= .095 and e['other'] >= (2.9 if strict else 2.55):
        return True
    # A single event is admissible, but it needs a coherent domain, a return
    # towards baseline outside it, and adequately measured unaffected bins.
    return bool(e['top'] >= (4.75 if strict else 4.0) and e['effect'] >= (.175 if strict else .14) and e['off'] >= 3 and e['edge'] and e['quiet'] <= .54 * e['effect'])


def _curve(summary, runs):
    mu, var, mass = summary
    s = np.minimum(1., mass / 2.)
    v = (mu * s).sum(axis=0) / np.maximum(s.sum(axis=0), 1.e-8)
    ok = mass.min(axis=0) >= 1.15
    if ok.any():
        v -= np.median(v[ok])
    return _smooth(np.where(ok, v, 0.), runs, 1), ok


def _profile_distance(curve_a, curve_b):
    a, va = curve_a
    b, vb = curve_b
    both = va & vb
    if both.sum() < max(4, .45 * len(both)):
        return np.inf
    d = a[both] - b[both]
    return float(np.sqrt(np.mean((d - np.median(d)) ** 2)))


def _link(pieces, summaries, sec, proposed, edges, scan, runs, donor_summary, conservative):
    r = len(pieces)
    touching = set()
    for u, v in edges:
        for a, b in zip(proposed[u], proposed[v]):
            if a >= 0 and b >= 0 and a < b:
                touching.add((a, b))
    ps = np.asarray([sec[ix[0]] for ix in pieces])
    curves = [_curve(s, runs) for s in summaries]
    mat = np.stack([a for a, _ in curves])
    origin = _curve(donor_summary, runs)[0] if donor_summary is not None else np.median(mat, axis=0)
    signal = mat - origin
    common = np.median(signal, axis=0)
    residual = signal - np.outer(signal @ common, common) / max(common @ common, 1.e-8)
    compatible = np.eye(r, dtype=bool)
    distance = np.full((r, r), np.inf)
    cross_match = np.zeros((r, r), dtype=bool)
    for a in range(r):
        for b in range(a + 1, r):
            across = ps[a] != ps[b]
            d = _profile_distance(curves[a], curves[b])
            if not np.isfinite(d) or d > (.125 if across else .100):
                continue
            diff = _difference(summaries[a], summaries[b])
            both = curves[a][1] & curves[b][1]
            se = np.sqrt(np.median(diff[1][:, both]))
            ev = scan(diff)
            # Similar shared tumour/background signal cannot veto a measured
            # sibling difference. Nor does an imprecise null prove equivalence.
            if (ev['top'] >= 2.95 and ev['effect'] >= .096) or d + .42 * se > (.132 if across else .108):
                continue
            dr = np.sqrt(np.mean((residual[a, both] - residual[b, both]) ** 2))
            val = .76 * d + .24 * dr + .26 * se
            compatible[a, b] = compatible[b, a] = True
            distance[a, b] = distance[b, a] = val
            agreement = np.mean(signal[a, both] * signal[b, both])
            residual_agreement = np.mean(residual[a, both] * residual[b, both])
            if across:
                cross_match[a, b] = cross_match[b, a] = ((agreement > .030 ** 2 and (residual_agreement > .018 ** 2 or val < .080)) or val < .051)
    admissible = np.eye(r, dtype=bool)
    links = []
    for a in range(r):
        for b in range(a + 1, r):
            if not compatible[a, b]:
                continue
            val = distance[a, b]
            if ps[a] == ps[b]:
                take = (a, b) in touching and val < (.052 if conservative else .081)
            else:
                # Rivals must themselves be distinguishable. Several compatible
                # pieces may be counterparts, and no counterpart is also allowed.
                rival_a = (ps == ps[b]) & ~compatible[b]
                rival_b = (ps == ps[a]) & ~compatible[a]
                rival = min(np.min(distance[a, rival_a], initial=np.inf), np.min(distance[b, rival_b], initial=np.inf))
                take = cross_match[a, b] and val + (.022 if conservative else .006) <= rival
                if conservative:
                    take = take and val < .077
            if take:
                admissible[a, b] = admissible[b, a] = True
                links.append((val, a, b))
    owner = np.arange(r)
    members = {i: [i] for i in range(r)}
    for _, a, b in sorted(links):
        i, j = owner[a], owner[b]
        if i == j:
            continue
        aa, bb = members[i], members[j]
        if not np.all(compatible[np.ix_(aa, bb)]):
            continue
        if conservative:
            across = ps[aa, None] != ps[None, bb]
            if not np.all(admissible[np.ix_(aa, bb)] | ~across):
                continue
        owner[bb] = i
        members[i] = aa + members.pop(j)
    return list(members.values())


def _reference_hypotheses(groups, summaries, z, w, runs, scan, donor, strict):
    if donor.any():
        return [np.flatnonzero(donor)], donor.copy(), False
    n = len(groups)
    curves = [_curve(s, runs) for s in summaries]
    burden = np.zeros((n, n))
    equiv = np.eye(n, dtype=bool)
    has_structure = False
    for i in range(n):
        for j in range(i + 1, n):
            d = _profile_distance(curves[i], curves[j])
            delta = _difference(summaries[i], summaries[j])
            e = scan(delta)
            has_structure |= e['top'] >= 2.8 and e['effect'] >= .09
            ok = curves[i][1] & curves[j][1]
            if np.isfinite(d):
                a = np.mean(delta[0][:, ok], axis=0)
                a -= np.median(a)
                # Expected sparse contiguous changes under each candidate neutral
                # state. Broad dosage burden is counted over loci, not over spots.
                coherent = np.abs(_smooth(a_full(delta[0], ok), runs, 1)[ok])
                c = np.mean(np.minimum(coherent / .15, 1.4)) + .32 * np.mean(np.minimum(np.abs(a) / .19, 1.4))
                se = np.sqrt(np.median(delta[1][:, ok]))
                equiv[i, j] = equiv[j, i] = (d + .42 * se < .079 and e['top'] < 2.45)
            else:
                c = .55
            burden[i, j] = burden[j, i] = c
    # Near-identical territories do not vote repeatedly merely because a spatial
    # cut fragmented them, or because one territory had many more spots.
    weight = 1. / equiv.sum(axis=1)
    loss = burden @ weight / weight.sum()
    best = int(np.argmin(loss))
    plausible = np.flatnonzero(loss <= loss[best] + (.071 if strict else .039))
    public = np.zeros(len(z), dtype=bool)
    if not has_structure:
        # A distributed, unresolved background hypothesis, not a public normal call.
        return [np.concatenate(groups)], public, True
    index_sets = []
    keys = set()
    for candidate in plausible:
        compatible = tuple(np.flatnonzero(equiv[candidate]))
        if compatible not in keys:
            keys.add(compatible)
            index_sets.append(np.concatenate([groups[i] for i in compatible]))
    if len(index_sets) == 1:
        public[index_sets[0]] = w[index_sets[0]].sum(axis=(1, 2)) > 0
    return index_sets, public, False


def a_full(d, ok):
    a = np.mean(d, axis=0)
    return np.where(ok, a - np.median(a[ok]), 0.)


def _fit(z, w, sec, indices):
    ix = indices[w[indices].sum(axis=(1, 2)) > 0]
    pool = _summary(z, w, ix)
    local = {}
    for s in np.unique(sec[ix]):
        loc = ix[sec[ix] == s]
        if len(loc) >= 4:
            a = _summary(z, w, loc)
            # Local normalization where estimable, pooled reference for missing bins.
            k = a[2] >= 1.5
            local[s] = tuple(np.where(k, al, ap) for al, ap in zip(a, pool))
    return pool, local, ix


def _contrasts(z, w, sec, ids, fits):
    locals_ = [(s, _summary(z, w, ids[sec[ids] == s])) for s in np.unique(sec[ids])]
    results = []
    for pool, local, _ in fits:
        ds = [_difference(a, local.get(s, pool)) for s, a in locals_]
        if len(ds) == 1:
            results.append(ds[0])
            continue
        mu, va, mass = (np.stack(x) for x in zip(*ds))
        weight = np.where(mass >= 1.15, np.sqrt(mass), 0.)
        norm = weight.sum(axis=0)
        f = weight / np.maximum(norm, 1.e-8)
        d = (mu * f).sum(axis=0)
        # Retain an uncertainty floor for a shared fitted reference and penalize
        # disagreement. A single strong section cannot manufacture replication.
        v = (f * va).sum(axis=0) + .45 * (f * (mu - d) ** 2).sum(axis=0)
        results.append((d, v, np.where(norm > 0, mass.sum(axis=0), 0.)))
    return results


def _regional_support(tests, anchor):
    for e, a in zip(tests, anchor):
        k = a['k']
        if k < 0:
            return False
        s = np.sign(a['mean'][0, k])
        if e['score'][k] < 1.85 or np.min(s * e['mean'][:, k]) < max(.077, .35 * a['effect']):
            return False
    return True


def _normal_piece(piece_tests, group_tests):
    # Exclusion needs affirmative equivalence on the group's altered domains,
    # not simply a failed test in a small piece.
    for p, g in zip(piece_tests, group_tests):
        k = g['k']
        if k < 0 or g['effect'] < .12:
            return False
        if p['nn'][k] < max(2., .80 * g['nn'][k]) or np.max(np.abs(p['mean'][:, k]) + .85 * p['se'][:, k]) >= min(.10, .68 * g['effect']):
            return False
    return True


def partition(obs):
    donor = np.asarray(obs['reference_mask'], dtype=bool).copy()
    n = len(donor)
    labels = np.full(n, -1, dtype=np.int64)
    empty = np.zeros(n, dtype=bool)
    if n == 0:
        report_membership('proposed', labels.copy())
        report_membership('linked', labels.copy())
        report_fitted_reference(empty)
        report_membership('confirmed', labels.copy())
        return labels, donor
    xy = np.asarray(obs['coordinates'], dtype=float)
    _, sec = np.unique(obs['section_ids'], return_inverse=True)
    valid = np.asarray(obs['spatial_valid_mask'], dtype=bool) & np.isfinite(xy).all(axis=1)
    z, w, runs = _rna(obs)
    if z.shape[-1]:
        _normalize_sections(z, w, sec, donor, runs)
    observed = (w.min(axis=1) > .12).sum(axis=1)
    if z.shape[-1] >= 4:
        proposed, pieces, edges = _propose(z, w, runs, xy, sec, valid & ~donor & (observed >= 2))
    else:
        proposed, pieces, edges = labels.copy(), [], []
    report_membership('proposed', proposed.copy())
    donor_usable = donor & (w.sum(axis=(1, 2)) > 0)
    if not pieces:
        if donor_usable.any():
            _fit(z, w, sec, np.flatnonzero(donor_usable))
        report_membership('linked', labels.copy())
        report_fitted_reference(donor_usable)
        report_membership('confirmed', labels.copy())
        return labels, donor
    strict = MEMBERSHIP_POLICY == 'heldout'
    scan = _Scan(runs, z.shape[-1])
    ps = [_summary(z, w, p) for p in pieces]
    ds = _summary(z, w, np.flatnonzero(donor_usable)) if donor_usable.any() else None
    assembly = _link(pieces, ps, sec, proposed, edges, scan, runs, ds, MEMBERSHIP_POLICY == 'conservative_link')
    groups = [np.concatenate([pieces[j] for j in a]) for a in assembly]
    for i, ids in enumerate(groups):
        labels[ids] = i
    report_membership('linked', labels.copy())
    labels.fill(-1)
    gs = [_summary(z, w, ids) for ids in groups]
    hypotheses, public, unresolved = _reference_hypotheses(groups, gs, z, w, runs, scan, donor, strict)
    fits = [_fit(z, w, sec, h) for h in hypotheses]
    # These are the supports of the fitted model(s), including all competing
    # backgrounds actually used in a worst-case decision. Public calls are separate.
    fitted = empty.copy()
    for _, _, ix in fits:
        fitted[ix] = True
    report_fitted_reference(fitted)
    if unresolved or (donor.any() and ds is None):
        report_membership('confirmed', labels.copy())
        return labels, public
    tested = [[scan(d) for d in _contrasts(z, w, sec, ids, fits)] for ids in groups]
    anchors = [i for i, ev in enumerate(tested) if all(_core(e, strict) for e in ev)]
    if strict:
        # Assess whether two putative populations remain distinct after excluding
        # their shared most influential chromosome. One convincing population can
        # survive even if the data cannot establish two identities.
        keep = []
        for i in sorted(anchors, key=lambda k: min(e['top'] for e in tested[k]), reverse=True):
            eligible = True
            for j in keep:
                shared = {int(scan.c[a['k']]) for a, b in zip(tested[i], tested[j]) if a['k'] >= 0 and b['k'] >= 0 and scan.c[a['k']] == scan.c[b['k']] and a['mean'][0, a['k']] * b['mean'][0, b['k']] > 0}
                for chrom in shared:
                    residual = scan(_difference(gs[i], gs[j]), omit=chrom)
                    if residual['top'] < 2.65 or residual['effect'] < .09:
                        eligible = False
                        break
                if not eligible:
                    break
            if eligible:
                keep.append(i)
        anchors = keep
    for i, a in enumerate(assembly):
        admitted = i in anchors or (not strict and any(_regional_support(tested[i], tested[j]) for j in anchors))
        for p in a:
            ids = pieces[p]
            ev = tested[i] if len(a) == 1 else [scan(d) for d in _contrasts(z, w, sec, ids, fits)]
            if admitted and not (len(a) > 1 and _normal_piece(ev, tested[i])):
                labels[ids] = i
            elif not admitted and not strict and len(a) > 1 and all(_core(e) for e in ev):
                # A corroborated piece can survive a poorly supported pooled fit.
                labels[ids] = len(groups) + p
    labels[public | donor] = -1
    report_membership('confirmed', labels.copy())
    # Never overwrite a proposal's confirmed membership, nor recruit from a
    # rejected proposal. Only fill small holes surrounded by one confirmed group.
    before = labels.copy()
    for s in np.unique(sec[valid]):
        ix = np.flatnonzero(valid & ~donor & (sec == s))
        q = ix[(proposed[ix] < 0) & ~public[ix] & (observed[ix] >= .60 * z.shape[-1])]
        if len(ix) < 7 or not len(q) or not np.any(before[ix] >= 0):
            continue
        origin = np.median(xy[ix], axis=0)
        a = xy[ix] - origin
        scale = max(float(np.max(np.abs(a))), 1.e-12)
        tree = cKDTree(a / scale)
        dd, jj = tree.query((xy[q] - origin) / scale, k=7)
        for spot, dist, j in zip(q, dd, jj):
            nn = ix[j[ix[j] != spot]][:6]
            cand = before[nn]
            if len(cand) != 6 or cand[0] < 0 or not np.all(cand == cand[0]):
                continue
            local, _ = tree.query((xy[nn] - origin) / scale, k=3)
            if dist[-1] > 2.5 * max(np.median(local[:, -1]), 1.e-12):
                continue
            dif = z[spot] - _summary(z, w, nn)[0]
            good = w[spot].min(axis=0) > .12
            if good.any() and np.median(np.abs(dif[:, good])) < .23:
                labels[spot] = cand[0]
    return labels, public
