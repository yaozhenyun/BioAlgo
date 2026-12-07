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
    gb = np.asarray(obs['gene_to_bin'], dtype=int)
    chrom = np.asarray(obs['bin_chromosomes'])
    nb = len(chrom)
    mapped = (gb >= 0) & (gb < nb)

    def empty():
        report_membership('proposed', proposed.copy())
        report_membership('confirmed', final.copy())
        return final, normal

    if not n or not mapped.any():
        return empty()
    ok = np.asarray(obs['count_mask'], dtype=bool) & np.isfinite(x) & (x >= 0)
    raw = np.where(ok, x, 0.0)
    abundance = raw.sum(axis=0) / np.maximum(1, ok.sum(axis=0))
    lib = raw.sum(axis=1)
    expected = ok @ abundance
    depth = np.divide(lib, expected, out=np.zeros(n), where=expected > 0)
    has_depth = (lib > 0) & (depth > 0) & np.isfinite(depth)
    typical = np.median(depth[has_depth]) if has_depth.any() else 1.0
    logx = np.log1p(raw / np.clip(depth / typical, 0.05, 20.0)[:, None])
    del raw
    genes = np.flatnonzero(mapped & (abundance > 0))
    genes = genes[np.argsort(gb[genes], kind='stable')]
    use = np.zeros(nb, dtype=bool)
    panels = []
    for a in np.split(genes, np.flatnonzero(np.diff(gb[genes])) + 1):
        if len(a) >= 2:
            a = a[np.argsort(abundance[a], kind='stable')]
            b = gb[a[0]]
            use[b] = True
            panels.append((b, a[::2], a[1::2]))
    if not panels:
        return empty()
    _, ci = np.unique(chrom, return_inverse=True)
    chrom_bins = [np.flatnonzero(ci == j) for j in np.unique(ci)]
    left0 = np.concatenate([a[:-1] for a in chrom_bins])
    right0 = np.concatenate([a[1:] for a in chrom_bins])
    e = use[left0] & use[right0]
    left, right = left0[e], right0[e]
    if len(left) < 2:
        return empty()
    dose_genes = genes[use[gb[genes]]]
    dose_bins = gb[dose_genes]
    gene_by_bin = [np.flatnonzero(dose_bins == b) for b in range(nb)]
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
        price = base * (0.043 + 0.30 / np.sqrt(size / max(1, k)))
        ids = np.arange(size)
        # Both values are TOTAL squared distances, not per-spot errors.
        # Even a perfect extra leaf cannot save more than the baseline SSE.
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
            cb, gb_ = subtree(a[pair[1]])
            if ca + cb + price < loss:
                return ca + cb + price, ga + gb_
            return loss, [a]

        return subtree(ids)[1]

    jobs = []
    next_id = 0
    for sid in np.unique(sec):
        rows = np.flatnonzero(sec == sid)
        data = np.full((2, len(rows), nb), np.nan)
        for b, g0, g1 in panels:
            for h, g in enumerate((g0, g1)):
                m = ok[np.ix_(rows, g)]
                a = logx[np.ix_(rows, g)]
                mu = np.where(m, a, 0.0).sum(axis=0) / np.maximum(1, m.sum(axis=0))
                w = m.sum(axis=1)
                np.divide(np.where(m, a - mu, 0.0).sum(axis=1), w,
                          out=data[h, :, b], where=w > 0)
        cov = np.isfinite(data[:, :, use]).mean(axis=2).min(axis=0)
        usable = has_depth[rows] & (cov >= 0.35)
        eligible = np.flatnonzero(usable & ~normal[rows])
        refs = np.flatnonzero(usable & normal[rows])
        if len(eligible) < 4:
            continue
        loc = np.flatnonzero(sp[rows[eligible]])
        spatial = (len(loc) >= max(4, int(np.ceil(0.60 * len(eligible))))
                   and np.max(np.ptp(xy[rows[eligible[loc]]], axis=0)) > 1e-10)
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
            q = xy[rows[eligible[loc]]].copy()
            q -= np.median(q, axis=0)
            q /= max(np.max(np.abs(q)), 1e-12)
            k = min(len(q) - 1, 16, max(3, int(np.sqrt(len(q)) / 2)))
            dd, nn = cKDTree(q).query(q, k=k + 1)
            w = np.exp(-0.5 * (dd / np.maximum(dd[:, -1:], 1e-10)) ** 2)
            w[nn == np.arange(len(q))[:, None]] = 0.0
            w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
            sn, sd = np.zeros_like(num[loc]), np.zeros_like(den[loc])
            for j in range(nn.shape[1]):
                sn += w[:, j, None] * num[loc[nn[:, j]]]
                sd += w[:, j, None] * den[loc[nn[:, j]]]
            num[loc], den[loc] = 0.30 * num[loc] + 0.70 * sn, 0.30 * den[loc] + 0.70 * sd
            coords = np.zeros((len(eligible), 2))
            coords[loc] = q - q.mean(axis=0)
        mol = np.divide(num, den, out=np.zeros_like(num), where=den > 1e-10)[:, use]
        mol -= mol.mean(axis=0)
        # Each budget applies to its ENTIRE block. The molecular floor keeps
        # rescaling from turning nearly constant RNA into a full-strength signal.
        energy = np.sum(mol * mol) / len(mol)
        mol *= np.sqrt((0.64 if spatial else 1.0) / max(energy, 0.028 ** 2 * mol.shape[1]))
        if spatial:
            coords *= np.sqrt(0.36 / max(np.sum(coords * coords) / len(coords), 1e-12))
            f = np.column_stack((mol, coords))
        else:
            f = mol
        cut = population_cut(f, mol.shape[1], spatial, k)
        groups = [eligible[a] for a in cut]
        touch = np.ones((len(cut), len(cut)), dtype=bool)
        if nn is not None:
            leaf = np.empty(len(eligible), dtype=int)
            for j, a in enumerate(cut):
                leaf[a] = j
            l = leaf[loc]
            links = np.zeros(touch.shape, dtype=int)
            np.add.at(links, (np.broadcast_to(l[:, None], nn.shape), l[nn]), 1)
            touch = (links + links.T) >= 2
        for a in groups:
            proposed[rows[a]] = next_id
            next_id += 1
        jobs.append((sid, rows, data, refs, groups, touch))
    report_membership('proposed', proposed.copy())

    def moments(data, ids):
        d = data[:, ids]
        good = np.isfinite(d)
        ct = good.sum(axis=1)
        mu = np.where(good, d, 0.0).sum(axis=1) / np.maximum(1, ct)
        var = np.where(good, (d - mu[:, None, :]) ** 2, 0.0).sum(axis=1) / np.maximum(1, ct - 1)
        v = (2.0 * var + 0.05 ** 2) / np.maximum(1, ct)
        mu[ct < max(2, np.ceil(0.35 * len(ids)))] = np.nan
        return mu, v

    def center(d):
        d = d.copy()
        g = use & np.isfinite(d).all(axis=0)
        d[:, ~g] = np.nan
        if g.any():
            d[:, g] -= np.median(d[:, g], axis=1)[:, None]
        return d

    def residual(d, axis, core=None):
        if axis is None:
            return d
        g = np.isfinite(d).all(axis=0) & np.isfinite(axis).all(axis=0)
        fit = g if core is None else (g & core)
        if fit.sum() < 3:
            return d
        q = axis[:, fit]
        en = np.sum(q * q, axis=1)
        if en.min() < 1e-10:
            return d
        b = np.sum(d[:, fit] * q, axis=1) / en
        if b[0] * b[1] <= 0:
            return d
        out = d.copy()
        out[:, g] -= b[:, None] * axis[:, g]
        return center(out)

    def contrast(a, b, axis=None):
        return residual(center(a[0] - b[0]), axis), a[1] + b[1]

    def within_program(rows, data, refs, groups):
        axes, origin = [], []
        # Only within-population trends can define this nuisance. A population
        # contrast is never regressed on a direction learned from itself.
        pools = ([refs] if len(refs) else []) + groups
        for i, ids in enumerate(pools):
            ids = ids[sp[rows[ids]]]
            if len(ids) < 16:
                continue
            c = xy[rows[ids]]
            for j in range(2):
                if np.ptp(c[:, j]) <= 1e-10:
                    continue
                order = np.argsort(c[:, j], kind='stable')
                k = len(ids) // 3
                d, _ = contrast(moments(data, ids[order[-k:]]), moments(data, ids[order[:k]]))
                g = np.isfinite(d).all(axis=0)
                if g.sum() < 6:
                    continue
                q = np.clip(d[:, g], -0.25, 0.25)
                rms = np.sqrt(np.mean(q * q, axis=1))
                if rms.min() < 0.025 or np.mean(q[0] * q[1]) < 0.60 * np.prod(rms):
                    continue
                a = np.full_like(d, np.nan)
                a[:, g] = q / rms[:, None]
                axes.append(a)
                origin.append(i)
        best, result = 0.0, None
        for i, a in enumerate(axes):
            matches, pools_seen = [], set()
            for j, b in enumerate(axes):
                g = np.isfinite(a).all(axis=0) & np.isfinite(b).all(axis=0)
                if g.sum() < 6:
                    continue
                aa, bb = a[:, g], b[:, g]
                cos = np.sum(aa * bb, axis=1) / np.maximum(1e-12, np.linalg.norm(aa, axis=1) * np.linalg.norm(bb, axis=1))
                if cos[0] * cos[1] > 0 and np.min(np.abs(cos)) >= 0.64:
                    matches.append(np.sign(cos[0]) * b)
                    pools_seen.add(origin[j])
            ref_pair = len(refs) >= 24 and origin[i] == 0 and len(pools_seen) == 1 and len(matches) >= 2
            if len(pools_seen) < 2 and not ref_pair:
                continue
            strength = len(pools_seen) + 0.1 * len(matches)
            if strength > best:
                z = np.asarray(matches)
                ct = np.isfinite(z).sum(axis=0)
                result = center(np.divide(np.nansum(z, axis=0), ct, out=np.full_like(a, np.nan), where=ct >= 2))
                best = strength
        return result

    def scan(d, v, tissue):
        g = use & np.isfinite(d).all(axis=0)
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
                for k in sorted({j for j in (2, 3, 4, 5, 6, 8, 9, 11, 13, 17, 21, m) if j <= m}):
                    mu = (sd[:, k:] - sd[:, :-k]) / k
                    vv = np.maximum(0.0, sv[:, k:] - sv[:, :-k])
                    se = np.sqrt(vv / k ** 2 + 0.18 * vv / k + (0.012 if tissue else 0.010) ** 2)
                    amp = np.min(np.abs(mu), axis=0)
                    z = np.min(np.abs(mu) / se, axis=0)
                    need = (1.50 if k <= 3 else 1.20) if tissue else (1.43 if k <= 3 else 1.12)
                    good = (mu[0] * mu[1] > 0) & (amp >= (0.029 if tissue else 0.018)) & (z >= need)
                    for j in np.flatnonzero(good):
                        block = b[j:j+k]
                        sign = int(np.sign(mu[0, j]))
                        if np.min(np.mean(sign * d[:, block] > 0, axis=1)) < 0.66:
                            continue
                        hits.append((block, sign, float(amp[j]), float(z[j]), bins, int(rc[j])))
        hits.sort(key=lambda h: -h[3] * np.sqrt(len(h[0])))
        return hits

    def distinct(a, b):
        aa, bb = a[0], b[0]
        if ci[aa[0]] != ci[bb[0]]:
            return True
        if np.intersect1d(aa, bb).size:
            return False
        gap = max(a[5], b[5]) - min(a[5] + len(aa), b[5] + len(bb))
        return a[1] != b[1] or gap >= 2

    def broad(hits, tissue):
        for i, a in enumerate(hits):
            k = len(a[0])
            if tissue:
                if k >= 4 and a[2] >= 0.053 and a[3] >= 1.65:
                    return True
            elif k >= 4 or (k == 3 and a[2] >= 0.041 and a[3] >= 1.65):
                return True
            if any(k + len(b[0]) >= 5 and distinct(a, b) for b in hits[:i]):
                return True
        return False

    def ordered(d, v, tissue):
        g = use & np.isfinite(d).all(axis=0)
        e = g[left] & g[right]
        if e.sum() < 2:
            return False
        loc = np.cumsum(g) - 1
        l, r = loc[left[e]], loc[right[e]]
        z = np.clip(d[:, g] / np.sqrt(v[:, g] + 0.025 ** 2), -3.5, 3.5)
        real = np.mean(0.5 * (z[0, l] * z[1, r] + z[1, l] * z[0, r]))
        if real < (0.10 if tissue else 0.065):
            return False
        # Bin order diagnostic. This is not a selective-inference p-value.
        rng = np.random.default_rng(1847)
        perm = np.argsort(rng.random((63, z.shape[1])), axis=1)
        a, b = perm[:, l], perm[:, r]
        null = np.mean(0.5 * (z[0, a] * z[1, b] + z[1, a] * z[0, b]), axis=1)
        return real > np.quantile(null, 0.965 if tissue else 0.90) + (0.055 if tissue else 0.025)

    def transitions(d, v, h, tissue):
        block, sign, _, _, bins, s = h
        k = len(block)
        width = min(3, k)
        result = 0
        for inner, outer in ((block[:width], bins[max(0, s-width):s]),
                             (block[-width:], bins[s+k:s+k+width])):
            if len(outer) < 2 or not np.isfinite(d[:, outer]).all():
                continue
            a, b = sign * d[:, inner].mean(axis=1), sign * d[:, outer].mean(axis=1)
            se = np.sqrt((1 / len(inner) + 0.18) * v[:, inner].mean(axis=1)
                         + (1 / len(outer) + 0.18) * v[:, outer].mean(axis=1) + 0.010 ** 2)
            # Test the flanks, not just the sign inside a selected window.
            if (np.min(a) >= (0.029 if tissue else 0.019)
                    and np.all(b <= 0.72 * a)
                    and np.min(a - b) >= (0.029 if tissue else 0.019)
                    and np.min((a - b) / se) >= (1.12 if tissue else 0.95)):
                result += 1
        return result

    def gene_mean(ids):
        m = ok[np.ix_(ids, dose_genes)]
        w = m.sum(axis=0)
        a = logx[np.ix_(ids, dose_genes)]
        return np.divide(np.where(m, a, 0.0).sum(axis=0), w, out=np.full(len(w), np.nan),
                         where=w >= max(2, np.ceil(0.30 * len(ids))))

    def gene_breadth(delta, h):
        b, sign = h[:2]
        ii = np.concatenate([gene_by_bin[j] for j in b])
        ii = ii[np.isfinite(delta[ii])]
        if len(ii) < max(4, int(np.ceil(1.4 * len(b)))):
            return False
        q = sign * delta[ii]
        if np.mean(q > 0) < 0.62 or np.median(q) < 0.012:
            return False
        order = np.argsort(abundance[dose_genes[ii]], kind='stable')
        mid, trim = len(q) // 2, len(q) // 5
        core = np.sort(q)[trim:len(q)-trim]
        return (np.mean(core) >= 0.014 and np.mean(q[order[:mid]] > 0) >= 0.53
                and np.mean(q[order[mid:]] > 0) >= 0.53)

    def transfer(d, v, h, markers=None):
        block, sign, amp = h[:3]
        b = block[np.isfinite(d[:, block]).all(axis=0)]
        if len(b) < max(2, int(np.ceil(0.70 * len(block)))):
            return 0.0
        a = sign * d[:, b]
        mu = a.mean(axis=1)
        se = np.sqrt((1 / len(b) + 0.16) * v[:, b].mean(axis=1) + 0.010 ** 2)
        z = np.min(mu / se)
        if (np.min(mu) < max(0.016, 0.24 * amp) or z < 0.91
                or np.min(np.mean(a > 0, axis=1)) < 0.60):
            return 0.0
        if markers is not None and not gene_breadth(markers, h):
            return 0.0
        return float(z)

    def equivalent(d, v, tight=False):
        good = np.isfinite(d).all(axis=0)
        e = good[left] & good[right]
        if e.sum() < max(2, int(np.ceil(0.55 * len(left)))):
            return False
        a, b = left[e], right[e]
        sm = 0.5 * (d[:, a] + d[:, b])
        margin = np.abs(sm) + 0.42 * np.sqrt(0.30 * (v[:, a] + v[:, b]))
        limit = 0.026 if tight else 0.042
        return np.max(np.quantile(margin, 0.80, axis=1)) <= limit and np.max(np.abs(sm)) <= 1.8 * limit

    def common_axis(profiles, hits):
        if len(profiles) < 2:
            return None, None
        stable = np.zeros(nb, dtype=bool)
        for h in hits:
            stable[h[0]] = True
        z = np.asarray(profiles)
        out = np.full(z.shape[1:], np.nan)
        for j in np.flatnonzero(use):
            a = z[np.isfinite(z[:, :, j]).all(axis=1), :, j]
            if len(a) < 2:
                continue
            m = np.median(a, axis=0)
            if m[0] * m[1] > 0 and np.min(np.abs(m)) >= 0.015 and np.mean(np.all(a * m > 0, axis=1)) >= 0.70:
                out[:, j] = m
        if np.sum(stable & np.isfinite(out).all(axis=0)) < 3:
            return None, None
        return out, stable

    def separates(d, v, shared, core):
        # Fit the amplitude on recurrent trunk markers, then compare residual
        # profiles over the genome. A change in trunk amplitude is not a sibling.
        d = residual(d, shared, core)
        hits = scan(d, v, False)
        if not broad(hits, False):
            return False
        if any(transitions(d, v, h, False) for h in hits[:18]):
            return True
        return ordered(d, v, False)

    def centered_delta(a, b):
        d = a - b
        g = np.isfinite(d)
        if g.any():
            d[g] -= np.median(d[g])
        return d

    records = []
    for sid, rows, data, refs, groups, touch in jobs:
        supplied = bool(np.any(normal[rows]))
        if supplied and len(refs) < 2:
            continue
        stats = [moments(data, a) for a in groups]
        nuisance = within_program(rows, data, refs, groups)
        gmeans = [gene_mean(rows[a]) for a in groups]
        valid = np.flatnonzero(sp[rows])
        c = np.zeros((len(rows), 2))
        spacing = 0.0
        if len(valid) >= 4:
            cv = xy[rows[valid]].copy()
            cv -= np.median(cv, axis=0)
            cv /= max(np.max(np.abs(cv)), 1e-12)
            c[valid] = cv
            near, _ = cKDTree(cv).query(cv, k=2)
            ds = near[:, 1]
            if np.any(ds > 1e-10):
                spacing = np.median(ds[ds > 1e-10])
        spot_center = np.ma.median(np.ma.masked_invalid(data[:, :, use]), axis=2).filled(np.nan)

        def union(ids):
            return np.concatenate([groups[j] for j in ids])

        def interface(a, b, hits):
            # Use comparable locations on both sides. A distant reference, or
            # poor overlap after conditioning on coordinates, is uninformative.
            if spacing <= 0.0:
                return 0
            a, b = a[sp[rows[a]]], b[sp[rows[b]]]
            if min(len(a), len(b)) < 6:
                return 0
            da = cKDTree(c[b]).query(c[a])[0]
            db = cKDTree(c[a]).query(c[b])[0]
            a, b = a[da <= 3.5 * spacing], b[db <= 3.5 * spacing]
            if min(len(a), len(b)) < 6:
                return 0
            ids = np.r_[a, b]
            label = np.r_[np.ones(len(a)), np.zeros(len(b))]
            q = c[ids] - c[ids].mean(axis=0)
            q /= np.maximum(np.std(q, axis=0), 1e-8)
            u, w = q.T
            basis = np.column_stack((np.ones(len(ids)), u, w, u*u, u*w, w*w))
            verdict = 0
            for h in hits[:4]:
                block, sign, amp = h[:3]
                z = data[:, ids][:, :, block] - spot_center[:, ids, None]
                ct = np.isfinite(z).sum(axis=2)
                y = sign * np.nansum(z, axis=2) / np.maximum(1, ct)
                good = (ct >= max(2, int(np.ceil(0.60 * len(block))))).all(axis=0)
                t = label[good]
                if min(t.sum(), (1-t).sum()) < 6:
                    continue
                B = basis[good]
                proj = np.linalg.lstsq(B, np.column_stack((t, y[:, good].T)), rcond=1e-7)[0]
                rt = t - B @ proj[:, 0]
                info = rt @ rt
                if info < max(1.5, 0.13 * np.sum((t - t.mean()) ** 2)):
                    continue
                ry = y[:, good].T - B @ proj[:, 1:]
                jump = rt @ ry / info
                err = ry - rt[:, None] * jump
                se = np.sqrt(2.0 * np.sum(err * err, axis=0) / max(1, len(t)-7) / info + 0.009 ** 2)
                raw = y[:, good][:, t > 0].mean(axis=1) - y[:, good][:, t == 0].mean(axis=1)
                if np.min(jump) >= max(0.016, 0.25 * amp) and np.min(jump / se) >= 0.95:
                    return 1
                # Call smooth only if there is an observed local contrast to
                # explain and the adjusted jump is small with useful precision.
                if np.min(raw) >= max(0.021, 0.35 * amp) and np.all(np.abs(jump) + 0.65 * se <= 0.55 * raw):
                    verdict = -1
            return verdict

        def tissue_gate(d, v, gm_a, gm_b, a, b):
            candidates = scan(d, v, True)
            if not broad(candidates, True) or not ordered(d, v, True):
                return []
            delta = centered_delta(gm_a, gm_b)
            shaped = []
            for h in candidates:
                if not gene_breadth(delta, h):
                    continue
                edges = transitions(d, v, h, True)
                whole = (len(h[0]) >= 4 and len(h[0]) >= 0.85 * len(h[4])
                         and h[2] >= 0.047 and h[3] >= 1.55)
                shaped.append((edges, whole, h))
            if not shaped:
                return []
            # Prefer windows with a measured transition, not a nested window
            # selected only for its largest mean. Do not count overlaps twice.
            shaped.sort(key=lambda t: -(0.38 * t[0] + 0.24 * t[1] + t[2][3] * np.sqrt(len(t[2][0]))))
            kept = []
            occupied = np.zeros(nb, dtype=bool)
            for edges, whole, h in shaped:
                if np.mean(occupied[h[0]]) > 0.45:
                    continue
                kept.append((edges, whole, h))
                occupied[h[0]] = True
            hits = [h for _, _, h in kept]
            if not broad(hits, True):
                return []
            step = interface(a, b, hits)
            if step < 0:
                return []
            double_edge = any(e >= 2 and len(h[0]) >= 4 and h[2] >= 0.040 for e, _, h in shaped)
            independent = any(distinct(h, other) and (e1 or w1) and (e2 or w2)
                              for i, (e1, w1, h) in enumerate(kept)
                              for e2, w2, other in kept[:i])
            edge_with_step = step > 0 and any(e > 0 for e, _, _ in shaped)
            if not (double_edge or independent or edge_with_step):
                return []
            return hits

        anchors = ()
        if not supplied:
            # Do not rank candidate references by the number of reported clones.
            # A reference must orient a marker in multiple intact foreground
            # leaves; sibling evidence can break a tie, but is not admission.
            if len(groups) < 3:
                continue
            options, seen = [], set()
            for i in range(len(groups)):
                peers = [i]
                for j in range(len(groups)):
                    if j != i and all(equivalent(*contrast(stats[j], stats[l], nuisance), tight=True) for l in peers):
                        peers.append(j)
                aa = tuple(sorted(peers))
                if aa in seen:
                    continue
                seen.add(aa)
                others = [j for j in range(len(groups)) if j not in aa]
                if len(others) < 2:
                    continue
                a, b = union(aa), union(others)
                ref = moments(data, a)
                rg = gene_mean(rows[a])
                d, v = contrast(moments(data, b), ref, nuisance)
                hits = tissue_gate(d, v, gene_mean(rows[b]), rg, b, a)
                if not hits:
                    continue
                region = {j: contrast(stats[j], ref, nuisance) for j in others}
                pos, best_score = [], 0.0
                for h in hits:
                    tr = {j: transfer(*region[j], h) for j in others}
                    support = [j for j in others if tr[j] > 0]
                    if len(support) < 2:
                        continue
                    mass = sum(len(groups[j]) for j in support) / len(b)
                    second = sorted((tr[j] for j in support), reverse=True)[1]
                    score = mass * (1.0 + 0.22 * min(second, 3.5))
                    if score > best_score:
                        pos, best_score = support, score
                if not pos:
                    continue
                shared, core = common_axis([region[j][0] for j in pos], hits)
                branch = any(separates(*contrast(stats[j], stats[l], nuisance), shared, core)
                             for ii, j in enumerate(pos) for l in pos[:ii])
                options.append((best_score * (1.10 if branch else 1.0), aa, a, ref, rg, hits))
            if not options:
                continue
            options.sort(key=lambda t: -t[0])
            score, anchors, refs, ref, ref_genes, pooled = options[0]
            if any(o[0] >= 0.90 * score and not set(o[1]).intersection(anchors) for o in options[1:]):
                continue
        else:
            ref, ref_genes = moments(data, refs), gene_mean(rows[refs])
            b = union(list(range(len(groups))))
            d, v = contrast(moments(data, b), ref, nuisance)
            pooled = tissue_gate(d, v, gene_mean(rows[b]), ref_genes, b, refs)

        test = [j for j in range(len(groups)) if j not in anchors]
        region = {j: contrast(stats[j], ref, nuisance) for j in test}
        local = {j: tissue_gate(*region[j], gmeans[j], ref_genes, groups[j], refs) for j in test}
        templates = pooled + [h for j in test for h in local[j]]
        if not templates:
            continue
        # Weaker tumour leaves may transfer a trusted marker. This test does
        # not impose a new spot-level threshold or redraw the proposed border.
        strength = {}
        for j in test:
            delta = centered_delta(gmeans[j], ref_genes)
            strength[j] = max(transfer(*region[j], h, delta) for h in templates)
        admitted = [j for j in test if local[j] or strength[j] > 0]
        if not admitted:
            continue
        shared, core = common_axis([region[j][0] for j in admitted], templates)
        mergeable = set()
        for ii, j in enumerate(admitted):
            for l in admitted[:ii]:
                d, v = contrast(stats[j], stats[l], nuisance)
                if equivalent(d, v) and not separates(d, v, shared, core):
                    mergeable.add((min(j, l), max(j, l)))
        comps = []
        rank = lambda j: np.sqrt(len(groups[j])) * (1.0 + 0.18 * bool(local[j]) + 0.13 * min(3.0, strength[j]))
        for j in sorted(admitted, key=rank, reverse=True):
            for comp in comps:
                if any(touch[j, l] for l in comp) and all((min(j, l), max(j, l)) in mergeable for l in comp):
                    comp.append(j)
                    break
            else:
                comps.append([j])
        accepted = []
        for comp in comps:
            ids = union(comp)
            m = moments(data, ids)
            if all(separates(*contrast(m, old, nuisance), shared, core) for _, old in accepted):
                accepted.append((ids, m))
        if not accepted:
            continue
        if not supplied:
            normal[rows[refs]] = True
        for ids, m in accepted:
            final[rows[ids]] = len(records)
            records.append((sid, rows[ids], contrast(m, ref, nuisance)[0], supplied))

    report_membership('confirmed', final.copy())

    def compatible(i, j):
        si, _, a, ai = records[i]
        sj, _, b, bi = records[j]
        if si == sj or not (ai and bi):
            return False
        g = np.isfinite(a).all(axis=0) & np.isfinite(b).all(axis=0)
        if g.sum() < max(4, int(np.ceil(0.55 * use.sum()))):
            return False
        a, b = a[:, g], b[:, g]
        ra = np.sqrt(np.mean(a * a, axis=1))
        rb = np.sqrt(np.mean(b * b, axis=1))
        if np.min(np.minimum(ra, rb)) < 0.020:
            return False
        cos = np.mean(a * b, axis=1) / (ra * rb)
        err = np.sqrt(np.mean((a - b) ** 2, axis=1))
        return np.min(cos) >= 0.92 and np.all(err <= 0.42 * np.maximum(ra, rb))

    # Reconcile aliases across sections only with comparable supplied normals.
    # Complete-link reconciliation cannot change a within-section border.
    labels = []
    for i, (_, ids, _, _) in enumerate(records):
        for j, comp in enumerate(labels):
            if all(compatible(i, h) for h in comp):
                comp.append(i)
                final[ids] = j
                break
        else:
            final[ids] = len(labels)
            labels.append([i])
    final[normal] = -1
    return final, normal
