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
    mb = len(chrom)
    mapped = (gbin >= 0) & (gbin < mb)
    if n == 0 or not mapped.any():
        report_membership('proposed', proposed.copy())
        report_membership('confirmed', final.copy())
        return final, normal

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

    # Balance the disjoint panels for expression level within each genomic bin.
    available = np.flatnonzero(mapped & (abundance > 0))
    available = available[np.argsort(gbin[available], kind='stable')]
    split = np.flatnonzero(np.diff(gbin[available])) + 1
    panels = []
    usable_bin = np.zeros(mb, dtype=bool)
    for genes in np.split(available, split):
        if len(genes) >= 2:
            genes = genes[np.argsort(abundance[genes], kind='stable')]
            j = gbin[genes[0]]
            panels.append((j, genes[::2], genes[1::2]))
            usable_bin[j] = True

    # Follow the supplied bin order within each chromosome. An unusable bin
    # breaks a run; it is not silently bridged in the order or run statistics.
    _, ci = np.unique(chrom, return_inverse=True)
    chrom_bins = [np.flatnonzero(ci == j) for j in np.unique(ci)] if mb else []
    left = np.concatenate([b[:-1] for b in chrom_bins]) if chrom_bins else np.empty(0, int)
    right = np.concatenate([b[1:] for b in chrom_bins]) if chrom_bins else np.empty(0, int)
    edges = usable_bin[left] & usable_bin[right]
    left, right = left[edges], right[edges]
    if not len(left):
        report_membership('proposed', proposed.copy())
        report_membership('confirmed', final.copy())
        return final, normal

    xy = np.asarray(obs['coordinates'], dtype=float)
    sp = np.asarray(obs['spatial_valid_mask'], dtype=bool) & np.isfinite(xy).all(axis=1)
    _, section = np.unique(np.asarray(obs['section_ids']), return_inverse=True)
    jobs = []
    next_proposal = 0

    def principal_scores(z, count):
        if z.shape[1] == 0:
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
                q /= nq
                q = z @ (q @ z)
            for u in out:
                q -= (u @ q) * u
            nq = np.linalg.norm(q)
            if nq <= 1e-12:
                break
            out.append(q / nq)
        return out

    def population_cut(f, nm, nc, k_local):
        size = len(f)
        smallest = max(4, int(np.ceil(0.035 * size)), k_local + 1)
        all_ids = np.arange(size)
        base = np.sum((f - f.mean(axis=0)) ** 2)
        # Both base and price are TOTAL squared distances, not a mixture
        # of total loss and per-spot loss. Neighborhood overlap reduces
        # the effective number of observations used to set the penalty.
        effective_n = size / max(1, k_local)
        price = base * (0.043 + 0.30 / np.sqrt(effective_n))
        if base <= 1e-10 or price >= base or size < 2 * smallest:
            return [all_ids]

        def subtree(ids):
            z = f[ids] - f[ids].mean(axis=0)
            loss = np.sum(z * z)
            # Even a perfect multi-group fit saves at most this loss.
            if loss <= price or len(ids) < 2 * smallest:
                return loss, [ids]
            ns = len(ids)
            ks = np.arange(smallest, ns - smallest + 1)

            def sweep(q):
                if np.ptp(q) <= 1e-10:
                    return 0.0, None
                order = np.argsort(q, kind='stable')
                sums = np.cumsum(z[order], axis=0)[ks - 1]
                gain = np.einsum('ij,ij->i', sums, sums) * ns / (ks * (ns - ks))
                gain[q[order[ks - 1]] == q[order[ks]]] = 0
                j = int(np.argmax(gain))
                return gain[j], (order[:ks[j]], order[ks[j]:])

            trials = principal_scores(z, 2) + principal_scores(z[:, :nm], 1)
            if nc:
                trials.extend([z[:, -2], z[:, -1]])
            best, pair = 0.0, None
            for q in trials:
                gain, pp = sweep(q)
                if gain > best:
                    best, pair = gain, pp
            if pair is None:
                return loss, [ids]
            for _ in range(5):
                a, b = pair
                gain, pp = sweep(z @ (z[a].mean(axis=0) - z[b].mean(axis=0)))
                if gain <= best + 1e-9:
                    break
                best, pair = gain, pp
            ca, ga = subtree(ids[pair[0]])
            cb, gb = subtree(ids[pair[1]])
            # Use a subtree cut: a split plus its descendants may earn the
            # price even when the immediate two-means step on its own does not.
            if ca + cb + price < loss:
                return ca + cb + price, ga + gb
            return loss, [ids]

        return subtree(all_ids)[1]

    for sid in np.unique(section):
        rows = np.flatnonzero(section == sid)
        data = np.full((2, len(rows), mb), np.nan)
        for j, a, b in panels:
            for h, genes in enumerate((a, b)):
                observed = ok[np.ix_(rows, genes)]
                vals = logx[np.ix_(rows, genes)]
                # Center genes before averaging, so a change in which genes
                # happen to be measured does not itself shift the bin mean.
                center = np.sum(np.where(observed, vals, 0.0), axis=0) / np.maximum(1, observed.sum(axis=0))
                weight = observed.sum(axis=1)
                num = np.sum(np.where(observed, vals - center, 0.0), axis=1)
                np.divide(num, weight, out=data[h, :, j], where=weight > 0)
        coverage = np.isfinite(data[:, :, usable_bin]).mean(axis=2).min(axis=0)
        usable = has_depth[rows] & (coverage >= 0.35)
        eligible = np.flatnonzero(usable & ~normal[rows])
        refs = np.flatnonzero(usable & normal[rows])
        if len(eligible) < 4:
            continue
        valid_xy = sp[rows[eligible]]
        with_xy = eligible[valid_xy]
        spatial = len(with_xy) >= max(4, int(np.ceil(0.6 * len(eligible))))
        spatial = spatial and np.max(np.ptp(xy[rows[with_xy]], axis=0)) > 1e-10
        if spatial:
            # Spots without coordinates are left unresolved in this cut rather
            # than given artificial coordinates that might create a population.
            eligible = with_xy
        am = data[0, eligible]
        avail = np.isfinite(am).astype(float)
        am = np.nan_to_num(am, nan=0.0)
        num, den = am.copy(), avail.copy()
        num[:, left] += 0.45 * am[:, right]
        den[:, left] += 0.45 * avail[:, right]
        num[:, right] += 0.45 * am[:, left]
        den[:, right] += 0.45 * avail[:, left]
        k = 0
        if spatial:
            coords = xy[rows[eligible]]
            # Normalize units without forcing the horizontal and vertical
            # spreads to be equal on an elongated tissue section.
            coords = coords - np.median(coords, axis=0)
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
            num = 0.30 * num + 0.70 * sn
            den = 0.30 * den + 0.70 * sd
        mol = np.divide(num, den, out=np.zeros_like(num), where=den > 1e-10)[:, usable_bin]
        mol -= mol.mean(axis=0)
        mol_energy = np.sum(mol * mol) / len(mol)
        # The whole molecular block contributes at most 0.64 (or 1.0
        # without coordinates) to mean squared scatter. Column count is
        # not a weight. The RNA noise floor prevents rescaling a constant
        # or near-constant molecular block to unit scatter.
        mol *= np.sqrt((0.64 if spatial else 1.0) / max(mol_energy, 0.028 ** 2 * mol.shape[1]))
        if spatial:
            coords -= coords.mean(axis=0)
            coords *= np.sqrt(0.36 / max(np.sum(coords * coords) / len(coords), 1e-12))
            features = np.column_stack((mol, coords))
        else:
            features = mol
        groups = [eligible[a] for a in population_cut(features, mol.shape[1], spatial, k)]
        for a in groups:
            proposed[rows[a]] = next_proposal
            next_proposal += 1
        jobs.append((sid, rows, data, refs, groups))

    report_membership('proposed', proposed.copy())

    def moments(data, ids):
        d = data[:, ids]
        good = np.isfinite(d)
        count = good.sum(axis=1)
        z = np.where(good, d, 0.0)
        mean = z.sum(axis=1) / np.maximum(1, count)
        var = (np.where(good, d - mean[:, None, :], 0.0) ** 2).sum(axis=1) / np.maximum(1, count - 1)
        # Conservative regularizers, not nominal independent-spot p-values.
        v = (2.0 * var + 0.05 ** 2) / np.maximum(1, count)
        mean[count < max(1, np.ceil(0.35 * len(ids)))] = np.nan
        return mean, v

    def recenter(d):
        d = d.copy()
        good = np.isfinite(d).all(axis=0)
        d[:, ~good] = np.nan
        if good.any():
            d[:, good] -= np.median(d[:, good], axis=1)[:, None]
        return d

    def contrast(a, b):
        return recenter(a[0] - b[0]), a[1] + b[1]

    def ordered_support(d, v, sibling=False):
        good = np.isfinite(d).all(axis=0) & usable_bin
        use_edge = good[left] & good[right]
        l, r = left[use_edge], right[use_edge]
        support = np.zeros(mb, dtype=bool)
        if len(l) < 2 or good.sum() < 4:
            return support
        z = np.where(good, np.clip(d / np.sqrt(v + 0.024 ** 2), -3.5, 3.5), 0.0)

        def lag(q, ll, rr):
            return np.mean((q[0, ll] * q[1, rr] + q[1, ll] * q[0, rr]) * 0.5)

        real = lag(z, l, r)
        if real < (0.085 if sibling else 0.13):
            return support
        strong_long = False
        hits = 0
        for bins in chrom_bins:
            positions = np.flatnonzero(good[bins])
            run_hit = False
            for ix in np.split(positions, np.flatnonzero(np.diff(positions) != 1) + 1):
                length = len(ix)
                if length < 2:
                    continue
                b = bins[ix]
                lengths = sorted({q for q in (2, 3, 5, 8, 13, 21, length) if q <= length})
                zc = np.pad(np.cumsum(z[:, b], axis=1), ((0, 0), (1, 0)))
                dc = np.pad(np.cumsum(d[:, b], axis=1), ((0, 0), (1, 0)))
                for ll in lengths:
                    mz = (zc[:, ll:] - zc[:, :-ll]) / ll
                    md = (dc[:, ll:] - dc[:, :-ll]) / ll
                    concord = (mz[0] * mz[1] > 0) & (md[0] * md[1] > 0) & (mz[0] * md[0] > 0)
                    amp = np.abs(md).min(axis=0)
                    level = np.abs(mz).min(axis=0)
                    test = concord & (amp >= (0.017 if sibling else 0.027))
                    test &= level >= max(0.46 if sibling else 0.58, (1.60 if sibling else 2.15) / np.sqrt(ll))
                    for j in np.flatnonzero(test):
                        block = b[j:j + ll]
                        same = (np.sign(d[:, block]) == np.sign(md[:, j, None])).all(axis=0)
                        if same.sum() < int(np.ceil(0.60 * ll)):
                            continue
                        support[block] = True
                        run_hit = True
                        if ll >= 4 and amp[j] >= 0.055 and level[j] >= 1.35:
                            strong_long = True
            hits += int(run_hit)
        if sibling:
            if support.sum() < 3:
                return np.zeros_like(support)
        elif hits < 2 and not strong_long:
            return np.zeros_like(support)

        # Shuffle paired columns together: gene-panel agreement alone
        # (including agreement from a regulatory program) cannot win this
        # comparison. This is an order diagnostic, not a formal p-value:
        # the discovery panel already influenced the provisional boundaries.
        g = np.flatnonzero(good)
        loc = np.full(mb, -1, dtype=int)
        loc[g] = np.arange(len(g))
        l, r = loc[l], loc[r]
        zz = z[:, g]
        rng = np.random.default_rng(1847)
        null = np.array([lag(zz[:, rng.permutation(len(g))], l, r) for _ in range(63)])
        quantile = 0.90 if sibling else (0.985 if hits < 2 else 0.965)
        if real <= np.quantile(null, quantile) + (0.035 if sibling else 0.065):
            return np.zeros_like(support)
        return support

    def inferred_anchor(stats):
        # With only two profiles, RNA differences alone cannot orient the
        # comparison. With more, use a low-burden medoid under the explicit
        # assumption that a typical bin is unchanged in most populations.
        if len(stats) < 3:
            return []
        a = np.array([m[0] for m in stats])
        g = np.isfinite(a).all(axis=(0, 1)) & usable_bin
        if g.sum() < 4:
            return []
        a = a[:, :, g]
        a -= np.median(a, axis=2, keepdims=True)
        target = np.median(a, axis=0)
        s = np.mean(np.minimum((a - target) ** 2, 0.25 ** 2), axis=(1, 2))
        j = int(np.argmin(s))
        gap = a - a[j]
        # Pool only very similar medoid neighbors, leaving the remaining
        # provisional memberships intact for tissue confirmation.
        rms = np.sqrt(np.mean(gap ** 2, axis=(1, 2)))
        return list(np.flatnonzero(rms <= max(0.013, 0.23 * np.median(rms))))

    def template_match(d, v, t, support):
        g = support & np.isfinite(d).all(axis=0) & np.isfinite(t).all(axis=0)
        if g.sum() < 3:
            return False
        signs = np.sign(t[:, g])
        for h in range(2):
            s = signs[h] * d[h, g]
            shift = np.mean(s)
            err = np.sqrt(np.sum(v[h, g]) / len(s) ** 2 + 0.012 ** 2)
            if shift < max(0.018, 1.35 * err, 0.23 * np.mean(np.abs(t[h, g]))):
                return False
            if np.mean(s > 0) < 0.60:
                return False
        return True

    def beyond_shared(d, t):
        g = np.isfinite(d).all(axis=0) & np.isfinite(t).all(axis=0)
        z = d.copy()
        if g.sum() >= 4:
            for h in range(2):
                direction = t[h, g]
                energy = direction @ direction
                if energy > 1e-10:
                    z[h, g] -= direction * ((z[h, g] @ direction) / energy)
        z[:, ~g] = np.nan
        return recenter(z)

    def coalesce(dist):
        # Complete-link merging: an uncertain intermediate region must not
        # chain two independently distinguished populations into one label.
        pool = [[j] for j in range(len(dist))]
        while len(pool) > 1:
            best, pair = np.inf, None
            for i in range(len(pool)):
                for j in range(i):
                    d = np.max(dist[np.ix_(pool[i], pool[j])])
                    if d < best:
                        best, pair = d, (i, j)
            if pair is None:
                break
            i, j = pair
            pool[j].extend(pool.pop(i))
        return pool

    records = []
    for sid, rows, data, refs, groups in jobs:
        stats = [moments(data, a) for a in groups]
        inferred = len(refs) == 0
        anchor = inferred_anchor(stats) if inferred else []
        if inferred and not anchor:
            continue
        if inferred:
            refs = np.concatenate([groups[j] for j in anchor])
        test_ids = [j for j in range(len(groups)) if j not in anchor]
        if not test_ids:
            continue
        reference = moments(data, refs)
        pooled = moments(data, np.concatenate([groups[j] for j in test_ids]))
        td, tv = contrast(pooled, reference)
        ts = ordered_support(td, tv)
        regional = [contrast(stats[j], reference) for j in test_ids]
        support = [ordered_support(d, v) for d, v in regional]
        strong = [h for h, s in enumerate(support) if s.any()]
        # This is the tissue gate, not a cut or membership reassignment.
        if not ts.any() and not strong:
            continue
        templates = [(td, ts)] if ts.any() else []
        templates.extend((regional[h][0], support[h]) for h in strong)
        admitted = [test_ids[h] for h, (d, v) in enumerate(regional)
                    if support[h].any() or any(template_match(d, v, t, s) for t, s in templates)]
        if not admitted:
            continue
        if inferred:
            normal[rows[refs]] = True
        # Estimate a shared direction from admitted group profiles, using
        # equal group weights so that the largest region cannot define it alone.
        dd = np.array([contrast(stats[j], reference)[0] for j in admitted])
        measured = np.isfinite(dd)
        shared = recenter(np.divide(np.where(measured, dd, 0.0).sum(axis=0), measured.sum(axis=0),
                                    out=np.full_like(dd[0], np.nan), where=measured.sum(axis=0) > 0))
        dist = np.full((len(admitted), len(admitted)), np.inf)
        for i, j in enumerate(admitted):
            for h in range(i):
                d, v = contrast(stats[j], stats[admitted[h]])
                residue = beyond_shared(d, shared)
                if not ordered_support(residue, v, sibling=True).any():
                    g = np.isfinite(residue).all(axis=0)
                    dist[i, h] = dist[h, i] = np.mean(residue[:, g] ** 2) if g.any() else 1e6
        for component in coalesce(dist):
            ids = np.concatenate([groups[admitted[j]] for j in component])
            profile, _ = contrast(moments(data, ids), reference)
            final[rows[ids]] = len(records)
            records.append((sid, rows[ids], profile, not inferred))

    report_membership('confirmed', final.copy())

    # Preserve the actual spot memberships. Reconcile identities across
    # sections only for closely agreeing profiles with supplied local anchors;
    # no within-section border is moved by a nearest-centroid step.
    if len({r[0] for r in records}) > 1:
        dmat = np.full((len(records), len(records)), np.inf)
        for i, (si, _, a, ai) in enumerate(records):
            for j in range(i):
                sj, _, b, aj = records[j]
                if si == sj or not (ai and aj):
                    continue
                g = np.isfinite(a).all(axis=0) & np.isfinite(b).all(axis=0)
                if g.sum() < 4:
                    continue
                aa, bb = a[:, g], b[:, g]
                ra = np.sqrt(np.mean(aa * aa, axis=1))
                rb = np.sqrt(np.mean(bb * bb, axis=1))
                if np.min(np.minimum(ra, rb)) < 0.020:
                    continue
                cosine = np.mean(aa * bb, axis=1) / (ra * rb)
                err = np.sqrt(np.mean((aa - bb) ** 2, axis=1))
                if np.min(cosine) >= 0.88 and np.all(err <= 0.48 * np.maximum(ra, rb)):
                    dmat[i, j] = dmat[j, i] = float(np.max(err))
        for label, component in enumerate(coalesce(dmat)):
            for j in component:
                final[records[j][1]] = label
    final[normal] = -1
    return final, normal
