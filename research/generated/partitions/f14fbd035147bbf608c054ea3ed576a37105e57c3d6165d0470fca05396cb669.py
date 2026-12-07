import numpy as np
from scipy.spatial import cKDTree


def report_membership(name, labels):
    pass


def partition(obs):
    x = np.asarray(obs['counts'], dtype=float)
    n, p = x.shape
    normal = np.asarray(obs['reference_mask'], dtype=bool).copy()
    proposed = np.full(n, -1, dtype=int)
    final = proposed.copy()
    gbin = np.asarray(obs['gene_to_bin'], dtype=int)
    chrom = np.asarray(obs['bin_chromosomes'])
    nb = len(chrom)
    mapped = (gbin >= 0) & (gbin < nb)

    def empty():
        report_membership('proposed', proposed.copy())
        report_membership('confirmed', final.copy())
        return final, normal

    if not n or not mapped.any():
        return empty()
    ok = np.asarray(obs['count_mask'], dtype=bool) & np.isfinite(x) & (x >= 0)
    raw = np.where(ok, x, 0.0)
    lib = raw.sum(axis=1)
    abundance = raw.sum(axis=0) / np.maximum(1, ok.sum(axis=0))
    expected = ok @ abundance
    depth = np.divide(lib, expected, out=np.zeros(n), where=expected > 0)
    has_depth = (lib > 0) & (depth > 0) & np.isfinite(depth)
    typical = np.median(depth[has_depth]) if has_depth.any() else 1.0
    logx = np.log1p(raw / np.clip(depth / typical, 0.05, 20.0)[:, None])
    del raw
    genes = np.flatnonzero(mapped & (abundance > 0))
    genes = genes[np.argsort(gbin[genes], kind='stable')]
    use = np.zeros(nb, dtype=bool)
    panels = []
    for a in np.split(genes, np.flatnonzero(np.diff(gbin[genes])) + 1):
        if len(a) >= 2:
            a = a[np.argsort(abundance[a], kind='stable')]
            b = gbin[a[0]]
            use[b] = True
            panels.append((b, a[::2], a[1::2]))
    _, ci = np.unique(chrom, return_inverse=True)
    chrom_bins = [np.flatnonzero(ci == j) for j in np.unique(ci)]
    left = np.concatenate([a[:-1] for a in chrom_bins])
    right = np.concatenate([a[1:] for a in chrom_bins])
    e = use[left] & use[right]
    left, right = left[e], right[e]
    if len(left) < 2:
        return empty()
    dose_genes = genes[use[gbin[genes]]]
    dose_bins = gbin[dose_genes]
    xy = np.asarray(obs['coordinates'], dtype=float)
    sp = np.asarray(obs['spatial_valid_mask'], dtype=bool) & np.isfinite(xy).all(axis=1)
    _, sec = np.unique(np.asarray(obs['section_ids']), return_inverse=True)

    def principal_scores(z, count):
        if not z.shape[1]:
            return []
        out = []
        for _ in range(count):
            diag = np.einsum('ij,ij->j', z, z)
            for u in out:
                diag -= (u @ z) ** 2
            if diag.max() <= 1e-12:
                break
            q = z[:, np.argmax(diag)].copy()
            for _ in range(8):
                for u in out:
                    q -= (u @ q) * u
                nq = np.linalg.norm(q)
                if nq <= 1e-12:
                    break
                q = z @ ((q / nq) @ z)
            for u in out:
                q -= (u @ q) * u
            nq = np.linalg.norm(q)
            if nq <= 1e-12:
                break
            out.append(q / nq)
        return out

    def population_cut(f, nm, spatial, k):
        size = len(f)
        smallest = max(4, int(np.ceil(0.035 * size)), k + 1)
        base = np.sum((f - f.mean(axis=0)) ** 2)
        effective_n = size / max(1, k)
        # Price is per additional leaf, in TOTAL squared-distance units.
        # Even zero residual loss cannot improve the one-group fit by more than base.
        price = base * (0.043 + 0.30 / np.sqrt(effective_n))
        ids = np.arange(size)
        if base <= 1e-10 or price >= base or size < 2 * smallest:
            return [ids]

        def subtree(a):
            z = f[a] - f[a].mean(axis=0)
            loss = np.sum(z * z)
            if loss <= price or len(a) < 2 * smallest:
                return loss, [a]
            ns = len(a)
            ks = np.arange(smallest, ns - smallest + 1)

            def sweep(q):
                if np.ptp(q) <= 1e-10:
                    return 0.0, None
                order = np.argsort(q, kind='stable')
                sums = np.cumsum(z[order], axis=0)[ks - 1]
                gain = np.einsum('ij,ij->i', sums, sums) * ns / (ks * (ns - ks))
                gain[q[order[ks - 1]] == q[order[ks]]] = 0.0
                j = int(np.argmax(gain))
                return gain[j], (order[:ks[j]], order[ks[j]:])

            trials = principal_scores(z, 2) + principal_scores(z[:, :nm], 1)
            if spatial:
                trials.extend([z[:, -2], z[:, -1]])
            best, pair = 0.0, None
            for q in trials:
                gain, pp = sweep(q)
                if gain > best:
                    best, pair = gain, pp
            if pair is None:
                return loss, [a]
            for _ in range(5):
                h, j = pair
                gain, pp = sweep(z @ (z[h].mean(axis=0) - z[j].mean(axis=0)))
                if gain <= best + 1e-9:
                    break
                best, pair = gain, pp
            ca, ga = subtree(a[pair[0]])
            cb, gb = subtree(a[pair[1]])
            if ca + cb + price < loss:
                return ca + cb + price, ga + gb
            return loss, [a]

        return subtree(ids)[1]

    jobs = []
    next_id = 0
    for sid in np.unique(sec):
        rows = np.flatnonzero(sec == sid)
        data = np.full((2, len(rows), nb), np.nan)
        for b, g0, g1 in panels:
            for h, g in enumerate((g0, g1)):
                observed = ok[np.ix_(rows, g)]
                val = logx[np.ix_(rows, g)]
                center = np.where(observed, val, 0.0).sum(axis=0) / np.maximum(1, observed.sum(axis=0))
                weight = observed.sum(axis=1)
                num = np.where(observed, val - center, 0.0).sum(axis=1)
                np.divide(num, weight, out=data[h, :, b], where=weight > 0)
        coverage = np.isfinite(data[:, :, use]).mean(axis=2).min(axis=0)
        usable = has_depth[rows] & (coverage >= 0.35)
        eligible = np.flatnonzero(usable & ~normal[rows])
        refs = np.flatnonzero(usable & normal[rows])
        if len(eligible) < 4:
            continue
        located = eligible[sp[rows[eligible]]]
        spatial = len(located) >= max(4, int(np.ceil(0.60 * len(eligible))))
        spatial = spatial and np.max(np.ptp(xy[rows[located]], axis=0)) > 1e-10
        if spatial:
            eligible = located
        am = data[0, eligible]
        avail = np.isfinite(am).astype(float)
        am = np.nan_to_num(am, nan=0.0)
        num, den = am.copy(), avail.copy()
        num[:, left] += 0.45 * am[:, right]
        den[:, left] += 0.45 * avail[:, right]
        num[:, right] += 0.45 * am[:, left]
        den[:, right] += 0.45 * avail[:, left]
        k, nn = 0, None
        if spatial:
            coords = xy[rows[eligible]].copy()
            coords -= np.median(coords, axis=0)
            coords /= max(np.max(np.abs(coords)), 1e-12)
            k = min(len(coords) - 1, 16, max(3, int(np.sqrt(len(coords)) / 2)))
            dd, nn = cKDTree(coords).query(coords, k=k + 1)
            w = np.exp(-0.5 * (dd / np.maximum(dd[:, -1:], 1e-10)) ** 2)
            w[nn == np.arange(len(coords))[:, None]] = 0.0
            w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
            sn, sd = np.zeros_like(num), np.zeros_like(den)
            for j in range(nn.shape[1]):
                sn += w[:, j, None] * num[nn[:, j]]
                sd += w[:, j, None] * den[nn[:, j]]
            num, den = 0.30 * num + 0.70 * sn, 0.30 * den + 0.70 * sd
        mol = np.divide(num, den, out=np.zeros_like(num), where=den > 1e-10)[:, use]
        mol -= mol.mean(axis=0)
        # Budgets are for entire blocks. Weak/constant RNA cannot be inflated
        # to the full molecular budget by standardizing noise one bin at a time.
        mol_energy = np.sum(mol * mol) / len(mol)
        mol *= np.sqrt((0.64 if spatial else 1.0) / max(mol_energy, 0.028 ** 2 * mol.shape[1]))
        if spatial:
            coords -= coords.mean(axis=0)
            coords *= np.sqrt(0.36 / max(np.sum(coords * coords) / len(coords), 1e-12))
            f = np.column_stack((mol, coords))
        else:
            f = mol
        cut = population_cut(f, mol.shape[1], spatial, k)
        groups = [eligible[a] for a in cut]
        touch = np.ones((len(cut), len(cut)), dtype=bool)
        if nn is not None:
            loc = np.empty(len(eligible), dtype=int)
            for i, a in enumerate(cut):
                loc[a] = i
            links = np.zeros(touch.shape, dtype=int)
            np.add.at(links, (np.broadcast_to(loc[:, None], nn.shape), loc[nn]), 1)
            touch = (links + links.T) >= 2
        for a in groups:
            proposed[rows[a]] = next_id
            next_id += 1
        jobs.append((sid, rows, data, refs, groups, touch))
    report_membership('proposed', proposed.copy())

    def moments(data, ids):
        d = data[:, ids]
        good = np.isfinite(d)
        count = good.sum(axis=1)
        mean = np.where(good, d, 0.0).sum(axis=1) / np.maximum(1, count)
        var = np.where(good, (d - mean[:, None, :]) ** 2, 0.0).sum(axis=1) / np.maximum(1, count - 1)
        v = (2.0 * var + 0.05 ** 2) / np.maximum(1, count)
        mean[count < max(2, np.ceil(0.35 * len(ids)))] = np.nan
        return mean, v

    def center(d):
        d = d.copy()
        g = use & np.isfinite(d).all(axis=0)
        d[:, ~g] = np.nan
        if g.any():
            d[:, g] -= np.median(d[:, g], axis=1)[:, None]
        return d

    def remove_direction(d, t):
        if t is None:
            return d
        g = np.isfinite(d).all(axis=0) & np.isfinite(t).all(axis=0)
        if g.sum() < 3:
            return d
        q = t[:, g]
        energy = np.sum(q * q, axis=1)
        if np.min(energy) <= 1e-12:
            return d
        coef = np.sum(d[:, g] * q, axis=1) / energy
        if coef[0] * coef[1] <= 0:
            return d
        out = d.copy()
        out[:, g] -= coef[:, None] * q
        return center(out)

    def diff(a, b, nuisance=None):
        return remove_direction(center(a[0] - b[0]), nuisance), a[1] + b[1]

    def within_program(rows, data, refs, groups):
        # Learn only from contrasts *within* proposed populations. A between-
        # population contrast is never used as its own nuisance for tissue admission.
        axes, origin = [], []
        pools = [refs] if len(refs) else groups
        for i, a in enumerate(pools):
            a = a[sp[rows[a]]]
            if len(a) < 16:
                continue
            c = xy[rows[a]]
            for axis in range(2):
                if np.ptp(c[:, axis]) <= 1e-10:
                    continue
                order = np.argsort(c[:, axis], kind='stable')
                k = len(a) // 3
                d, _ = diff(moments(data, a[order[:k]]), moments(data, a[order[-k:]]))
                g = np.isfinite(d).all(axis=0)
                if g.sum() < 6:
                    continue
                q = np.clip(d[:, g], -0.25, 0.25)
                rms = np.sqrt(np.mean(q * q, axis=1))
                if rms.min() < 0.025 or np.mean(q[0] * q[1]) < 0.55 * np.prod(rms):
                    continue
                t = np.full_like(d, np.nan)
                t[:, g] = q / rms[:, None]
                axes.append(t)
                origin.append(i)
        best, axis = 0, None
        for j, a in enumerate(axes):
            matches = []
            represented = set()
            for i, b in enumerate(axes):
                g = np.isfinite(a).all(axis=0) & np.isfinite(b).all(axis=0)
                if g.sum() < 6:
                    continue
                cos = np.sum(a[:, g] * b[:, g], axis=1) / np.maximum(1e-12, np.linalg.norm(a[:, g], axis=1) * np.linalg.norm(b[:, g], axis=1))
                if cos[0] * cos[1] > 0 and np.min(np.abs(cos)) >= 0.58:
                    matches.append(np.sign(cos[0]) * b)
                    represented.add(origin[i])
            strength = len(matches) if len(refs) else len(represented)
            if strength >= 2 and strength > best:
                z = np.asarray(matches)
                ct = np.isfinite(z).sum(axis=0)
                axis = center(np.divide(np.nansum(z, axis=0), ct, out=np.full_like(a, np.nan), where=ct >= 2))
                best = strength
        return axis

    def distinct_blocks(a, b):
        return ci[a[0][0]] != ci[b[0][0]] or (a[1] != b[1] and not np.intersect1d(a[0], b[0]).size)

    def intervals(d, v, tissue):
        g = use & np.isfinite(d).all(axis=0)
        if g.sum() < 4:
            return []
        hits = []
        for bins in chrom_bins:
            ix = np.flatnonzero(g[bins])
            for rc in np.split(ix, np.flatnonzero(np.diff(ix) != 1) + 1):
                m = len(rc)
                if m < 2:
                    continue
                b = bins[rc]
                sd = np.pad(np.cumsum(d[:, b], axis=1), ((0, 0), (1, 0)))
                sv = np.pad(np.cumsum(v[:, b], axis=1), ((0, 0), (1, 0)))
                for k in sorted({j for j in (2, 3, 4, 6, 9, 13, 21, m) if j <= m}):
                    mu = (sd[:, k:] - sd[:, :-k]) / k
                    ve = np.maximum(0.0, sv[:, k:] - sv[:, :-k])
                    se = np.sqrt(ve / k ** 2 + 0.18 * ve / k + (0.012 if tissue else 0.010) ** 2)
                    amp = np.min(np.abs(mu), axis=0)
                    z = np.min(np.abs(mu) / se, axis=0)
                    need = (1.50 if k <= 3 else 1.20) if tissue else (1.43 if k <= 3 else 1.12)
                    q = (mu[0] * mu[1] > 0) & (amp >= (0.029 if tissue else 0.018)) & (z >= need)
                    for j in np.flatnonzero(q):
                        block = b[j:j + k]
                        s = int(np.sign(mu[0, j]))
                        if np.min(np.mean(s * d[:, block] > 0, axis=1)) < 0.66:
                            continue
                        hits.append((block, s, float(amp[j]), float(z[j]), float(z[j] * np.sqrt(k))))
        hits.sort(key=lambda a: -a[4])
        return hits

    def sufficiently_broad(hits, tissue):
        for i, a in enumerate(hits):
            k = len(a[0])
            if tissue:
                if k >= 4 and a[2] >= 0.053 and a[3] >= 1.65:
                    return True
            elif k >= 4 or (k == 3 and a[2] >= 0.041 and a[3] >= 1.65):
                return True
            for b in hits[:i]:
                if k + len(b[0]) >= 5 and distinct_blocks(a, b):
                    return True
        return False

    def ordered(d, v):
        g = use & np.isfinite(d).all(axis=0)
        e = g[left] & g[right]
        if e.sum() < 2:
            return False
        loc = np.cumsum(g) - 1
        l, r = loc[left[e]], loc[right[e]]
        z = np.clip(d[:, g] / np.sqrt(v[:, g] + 0.025 ** 2), -3.5, 3.5)
        real = np.mean(0.5 * (z[0, l] * z[1, r] + z[1, l] * z[0, r]))
        if real < 0.10:
            return False
        # Preserve agreement between panels but destroy genomic order. This is
        # a specificity diagnostic, not a selective-inference p-value.
        rng = np.random.default_rng(1847)
        perm = np.argsort(rng.random((63, z.shape[1])), axis=1)
        a, b = perm[:, l], perm[:, r]
        null = np.mean(0.5 * (z[0, a] * z[1, b] + z[1, a] * z[0, b]), axis=1)
        return real > np.quantile(null, 0.965) + 0.055

    def gene_mean(ids):
        m = ok[np.ix_(ids, dose_genes)]
        w = m.sum(axis=0)
        v = logx[np.ix_(ids, dose_genes)]
        return np.divide(np.where(m, v, 0.0).sum(axis=0), w, out=np.full(len(w), np.nan), where=w >= max(2, np.ceil(0.30 * len(ids))))

    def gene_breadth(delta, event):
        b, s = event[:2]
        g = np.flatnonzero(np.isin(dose_bins, b) & np.isfinite(delta))
        if len(g) < max(4, int(np.ceil(1.4 * len(b)))):
            return False
        q = s * delta[g]
        if np.mean(q > 0) < 0.62 or np.median(q) < 0.012:
            return False
        # A few highly responsive genes cannot drive the confirmation. Check
        # transfer to both abundance strata as well as the trimmed effect.
        order = np.argsort(abundance[dose_genes[g]], kind='stable')
        mid = len(q) // 2
        trim = len(q) // 5
        core = np.sort(q)[trim:len(q) - trim]
        return (np.mean(core) >= 0.014 and np.mean(q[order[:mid]] > 0) >= 0.53
                and np.mean(q[order[mid:]] > 0) >= 0.53)

    def gate(d, v, a, b):
        hits = intervals(d, v, True)
        if not sufficiently_broad(hits, True) or not ordered(d, v):
            return []
        delta = a - b
        g = np.isfinite(delta)
        if g.sum() < 5:
            return []
        delta[g] -= np.median(delta[g])
        passing = []
        # Limit redundant nested intervals, but let failed windows expose
        # smaller ones rather than allowing one selected span to veto a region.
        occupied = np.zeros(nb, dtype=bool)
        for h in hits:
            if np.mean(occupied[h[0]]) > 0.55:
                continue
            if gene_breadth(delta, h):
                passing.append(h)
                occupied[h[0]] = True
        return passing if sufficiently_broad(passing, True) else []

    def transfer(d, v, hits):
        score = 0.0
        for block, sign, amp, _, _ in hits:
            use_b = block[np.isfinite(d[:, block]).all(axis=0)]
            if len(use_b) < max(2, int(np.ceil(0.70 * len(block)))):
                continue
            a = sign * d[:, use_b]
            mu = a.mean(axis=1)
            ve = v[:, use_b].mean(axis=1)
            se = np.sqrt((1.0 / len(use_b) + 0.16) * ve + 0.010 ** 2)
            if np.min(mu) >= max(0.016, 0.22 * amp) and np.min(mu / se) >= 0.91 and np.min(np.mean(a > 0, axis=1)) >= 0.60:
                score = max(score, float(np.min(mu / se)))
        return score

    def shared_axis(profiles, trusted):
        if len(profiles) < 2 or not trusted:
            return None
        common = np.zeros(nb, dtype=bool)
        for h in trusted:
            common[h[0]] = True
        z = np.asarray(profiles)
        out = np.full(z.shape[1:], np.nan)
        for j in np.flatnonzero(common):
            good = np.isfinite(z[:, :, j]).all(axis=1)
            if good.sum() < 2:
                continue
            a = z[good, :, j]
            m = np.median(a, axis=0)
            if m[0] * m[1] > 0 and np.min(np.abs(m)) >= 0.015 and np.mean(np.all(a * m > 0, axis=1)) >= 0.70:
                out[:, j] = m
        return out if np.isfinite(out).all(axis=0).sum() >= 3 else None

    def separates(d, v, shared):
        return sufficiently_broad(intervals(remove_direction(d, shared), v, False), False)

    def equivalent(d, v, tight=False):
        good = np.isfinite(d).all(axis=0)
        e = good[left] & good[right]
        if e.sum() < max(2, int(np.ceil(0.55 * len(left)))):
            return False
        a, b = left[e], right[e]
        sm = 0.5 * (d[:, a] + d[:, b])
        margin = np.abs(sm) + 0.42 * np.sqrt(0.30 * (v[:, a] + v[:, b]))
        # Require positive similarity, not simply failure to detect a split.
        limit = 0.025 if tight else 0.042
        return np.max(np.quantile(margin, 0.80, axis=1)) <= limit and np.max(np.abs(sm)) <= 1.8 * limit

    records = []
    for sid, rows, data, refs, groups, touch in jobs:
        supplied = bool(np.any(normal[rows]))
        if supplied and len(refs) < 2:
            continue
        stats = [moments(data, a) for a in groups]
        nuisance = within_program(rows, data, refs, groups)
        gmeans = {}

        def group_mean(i):
            if i not in gmeans:
                gmeans[i] = gene_mean(rows[groups[i]])
            return gmeans[i]

        def union(ids):
            return np.concatenate([groups[i] for i in ids])

        anchors = ()
        if not supplied:
            # A recurrent outgroup contrast must orient two distinct foreground
            # leaves. Compare possible origins rather than using a global medoid.
            if len(groups) < 3:
                continue
            options = []
            seen = set()
            for i in range(len(groups)):
                near = [i]
                for j in range(len(groups)):
                    if i != j and all(equivalent(*diff(stats[j], stats[h]), tight=True) for h in near):
                        near.append(j)
                a = tuple(sorted(near))
                if a in seen:
                    continue
                seen.add(a)
                other = [j for j in range(len(groups)) if j not in a]
                if len(other) < 2:
                    continue
                aa, bb = union(a), union(other)
                base = moments(data, aa)
                d, v = diff(moments(data, bb), base, nuisance)
                h = gate(d, v, gene_mean(rows[bb]), gene_mean(rows[aa]))
                if not h:
                    continue
                reg = {j: diff(stats[j], base, nuisance) for j in other}
                support = {j: transfer(*reg[j], h) for j in other}
                pos = [j for j in other if support[j] > 0]
                if len(pos) < 2:
                    continue
                sh = shared_axis([reg[j][0] for j in pos], h)
                if sh is None:
                    continue
                branches = set()
                for k, j in enumerate(pos):
                    for l in pos[:k]:
                        if separates(*diff(stats[j], stats[l], nuisance), sh):
                            branches.update((j, l))
                if not branches:
                    continue
                mass = sum(len(groups[j]) for j in pos) / len(bb)
                reliability = np.median([min(3.0, support[j]) for j in branches])
                score = mass * (1.0 + 0.24 * reliability + 0.12 * np.sqrt(len(branches)))
                options.append((score, a))
            if not options:
                continue
            options.sort(key=lambda t: -t[0])
            best_score, anchors = options[0]
            if any(score >= 0.91 * best_score and not set(a).intersection(anchors) for score, a in options[1:]):
                continue
            refs = union(anchors)
        test = [j for j in range(len(groups)) if j not in anchors]
        if not test:
            continue
        ref = moments(data, refs)
        ref_genes = gene_mean(rows[refs])
        pooled_ids = union(test)
        d, v = diff(moments(data, pooled_ids), ref, nuisance)
        pooled = gate(d, v, gene_mean(rows[pooled_ids]), ref_genes)
        regional = {j: diff(stats[j], ref, nuisance) for j in test}
        local = {j: gate(*regional[j], group_mean(j), ref_genes) for j in test}
        templates = pooled + [h for j in test for h in local[j]]
        if not templates:
            continue
        # Tissue admission is independent of whether any two tumour leaves
        # differ. A validated event may be weak in an otherwise intact leaf.
        strength = {j: transfer(*regional[j], templates) for j in test}
        admitted = [j for j in test if local[j] or strength[j] > 0]
        if not admitted:
            continue
        shared = shared_axis([regional[j][0] for j in admitted], templates)
        mergeable = set()
        for k, j in enumerate(admitted):
            for l in admitted[:k]:
                d, v = diff(stats[j], stats[l], nuisance)
                if equivalent(d, v) and not separates(d, v, shared):
                    mergeable.add((min(j, l), max(j, l)))
        rank = lambda j: np.sqrt(len(groups[j])) * (1.0 + 0.18 * bool(local[j]) + 0.13 * min(3.0, strength[j]))
        comps = []
        for j in sorted(admitted, key=rank, reverse=True):
            for c in comps:
                if any(touch[j, l] for l in c) and all((min(j, l), max(j, l)) in mergeable for l in c):
                    c.append(j)
                    break
            else:
                comps.append([j])
        accepted = []
        for c in comps:
            ids = union(c)
            m = moments(data, ids)
            # No nearest-centroid step. An unverified distinction leaves the
            # competing leaf unresolved rather than mixing its spots into this one.
            if all(separates(*diff(m, old, nuisance), shared) for _, old in accepted):
                accepted.append((ids, m))
        if not supplied and len(accepted) < 2:
            continue
        if not supplied:
            normal[rows[refs]] = True
        for ids, m in accepted:
            final[rows[ids]] = len(records)
            records.append((sid, rows[ids], diff(m, ref, nuisance)[0], supplied))

    report_membership('confirmed', final.copy())
    # Only reconcile IDs across sections with comparable supplied references.
    # Complete-link compatibility prevents chaining and cannot move a border.
    def compatible(i, j):
        si, _, a, ai = records[i]
        sj, _, b, bi = records[j]
        if si == sj or not (ai and bi):
            return False
        g = np.isfinite(a).all(axis=0) & np.isfinite(b).all(axis=0)
        if g.sum() < 4:
            return False
        a, b = a[:, g], b[:, g]
        ra = np.sqrt(np.mean(a * a, axis=1))
        rb = np.sqrt(np.mean(b * b, axis=1))
        if np.min(np.minimum(ra, rb)) < 0.020:
            return False
        cos = np.mean(a * b, axis=1) / (ra * rb)
        err = np.sqrt(np.mean((a - b) ** 2, axis=1))
        return np.min(cos) >= 0.90 and np.all(err <= 0.45 * np.maximum(ra, rb))

    labels = []
    for i, (_, ids, _, _) in enumerate(records):
        for j, c in enumerate(labels):
            if all(compatible(i, h) for h in c):
                c.append(i)
                final[ids] = j
                break
        else:
            final[ids] = len(labels)
            labels.append([i])
    final[normal] = -1
    return final, normal
