import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.ndimage import uniform_filter1d
from sklearn.cluster import AgglomerativeClustering

MEMBERSHIP_POLICY = "replicated_program"


def report_decision(name, details):
    # Optional local trace; not used to make any decision.
    pass


def report_membership(name, labels):
    pass


def report_fitted_reference(mask):
    pass


def _empty(ref, fitted=None, proposed=None):
    y = np.full(len(ref), -1, dtype=np.int64)
    report_membership('proposed', (y if proposed is None else proposed).copy())
    report_membership('linked', y.copy())
    report_fitted_reference(np.zeros_like(ref) if fitted is None else fitted.copy())
    report_membership('confirmed', y.copy())
    return y, ref.copy()


def _rna(counts, mask, gb, nb):
    # Fit a missingness-adjusted library exposure. This all-tissue offset is
    # for discovery and is not a declaration of which spots are normal.
    use = (gb >= 0) & (gb < nb) & np.any(mask, axis=0)
    gb = gb[use]
    m = mask[:, use]
    y = np.where(m, np.maximum(counts[:, use], 0), 0.).astype(float)
    n = len(y)
    x = np.full((n, 2, nb), np.nan)
    if not len(gb):
        return x, np.zeros(n, bool)
    lib = y.sum(axis=1)
    obsfrac = m.mean(axis=1)
    depth = lib / np.maximum(obsfrac, .08)
    for _ in range(3):
        p = (y.sum(axis=0) + .25) / np.maximum(depth @ m, 1.)
        p /= p.sum()
        depth = lib / np.maximum(m @ p, .05)
    order = np.lexsort((-p, gb))
    split = np.flatnonzero(np.diff(gb[order])) + 1
    for ii in np.split(order, split):
        b = gb[ii[0]]
        # Two panels with comparable representation of abundant genes.
        for h, jj in enumerate((ii[::2], ii[1::2])):
            if not len(jj):
                continue
            e = depth * (m[:, jj] @ p[jj])
            z = np.log((y[:, jj].sum(axis=1) + 1.5) / (e + 1.5))
            x[:, h, b] = np.where(e >= .35, np.clip(z, -2., 2.), np.nan)
    both = np.isfinite(x).all(axis=1)
    available = np.sum(np.isfinite(x), axis=1)
    keep = ((lib > 0) & (obsfrac >= .12) &
            (np.sum(available > 0, axis=1) >= max(3, int(.25 * nb))) &
            (both.sum(axis=1) >= 2))
    if np.any(keep):
        x[keep] -= np.nanmedian(x[keep].reshape(np.sum(keep), -1), axis=1)[:, None, None]
    x[~keep] = np.nan
    return x, keep


def _genome(chrom):
    parts = [np.flatnonzero(chrom == c) for c in np.unique(chrom)]
    parts = [p for p in parts if len(p)]
    rr, ii, rh0, ih0, rh1, ih1 = [], [], [], [], [], []
    wc, wl, broad = [], [], []
    for c, p in enumerate(parts):
        n = len(p)
        lengths = sorted({2, 3, 5, 8, 13, 21, 34, n // 2, n})
        for l in lengths:
            if l < 2 or l > n:
                continue
            starts = set(range(0, n - l + 1, max(1, l // 3))) | {n - l}
            for start in sorted(starts):
                a = p[start:start + l]
                r = len(wc)
                rr.extend([r] * l)
                ii.extend(a)
                h = l // 2
                rh0.extend([r] * h)
                ih0.extend(a[:h])
                rh1.extend([r] * (l - h))
                ih1.extend(a[h:])
                wc.append(c)
                wl.append(l)
                broad.append(l >= max(3, min(10, int(np.ceil(.4 * n)))))
    def mat(r, i):
        return sparse.csr_matrix((np.ones(len(i)), (r, i)), shape=(len(wc), len(chrom)))
    return parts, mat(rr, ii), mat(rh0, ih0), mat(rh1, ih1), np.asarray(wc, int), np.asarray(wl, float), np.asarray(broad, bool)


def _stat(x, idx):
    a = x[idx]
    valid = np.isfinite(a)
    n = valid.sum(axis=0)
    a = np.where(valid, a, 0.)
    mu = a.sum(axis=0) / np.maximum(n, 1)
    var = np.maximum(0., (a * a).sum(axis=0) - n * mu * mu) / np.maximum(n - 1, 1)
    # A variance floor and a cap on effective replication limit the gain
    # from pooling many spatially correlated spots.
    var = np.where(n < 2, .22 ** 2, np.maximum(var, .065 ** 2))
    v = var * (1. / np.maximum(n, 1) + 1. / 100.) + .023 ** 2
    mu[n < max(1, min(6, int(np.ceil(.17 * len(idx)))))] = np.nan
    return mu, v


def _section_correct(x, sec, good, donors):
    # If possible, estimate shifts on measured donors; otherwise remove
    # only a bounded part of the section-wide offset. Full centering on a
    # section can erase a clone private to that section.
    xx = x.copy()
    normal = np.flatnonzero(good & donors)
    whole = _stat(x, normal if len(normal) else np.flatnonzero(good))[0]
    tissue_mu = _stat(x, np.flatnonzero(good))[0]
    for s in np.unique(sec[good]):
        ids = np.flatnonzero(good & (sec == s))
        d = ids[donors[ids]]
        if len(normal) > len(d) and len(d) >= 3:
            raw = _stat(x, d)[0] - whole
            delta = np.clip(raw, -.4, .4) * (len(d) / (len(d) + 5.))
        else:
            raw = _stat(x, ids)[0] - tissue_mu
            delta = np.clip(.23 * raw, -.055, .055)
        xx[ids] -= np.where(np.isfinite(delta), delta, 0.)
    return xx


def _smooth_genomic(z, parts, width):
    a = np.where(np.isfinite(z), z, 0.)
    v = np.isfinite(z).astype(float)
    out = np.full(z.shape, np.nan)
    for p in parts:
        w = min(width, len(p))
        num = uniform_filter1d(a[:, p], w, axis=1, mode='constant')
        den = uniform_filter1d(v[:, p], w, axis=1, mode='constant')
        out[:, p] = np.divide(num, den, out=np.full_like(num, np.nan), where=den > .01)
    return out


def _smooth_space(a, loc, xy, k):
    z = a.copy()
    if len(loc) < 2:
        return z
    d, nei = cKDTree(xy).query(xy, k=min(max(k, 2), len(loc)))
    w = np.exp(-1.6 * (d / np.maximum(d[:, -1:], 1.e-12)) ** 2)
    for lo in range(0, len(loc), 128):
        hi = min(len(loc), lo + 128)
        val = a[loc[nei[lo:hi]]]
        ok = np.isfinite(val)
        weight = w[lo:hi, :, None]
        den = np.sum(weight * ok, axis=1)
        num = np.sum(weight * np.where(ok, val, 0.), axis=1)
        z[loc[lo:hi]] = np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0)
    return z


def _block(a, floor):
    v = np.isfinite(a)
    n = v.sum(axis=0)
    mu = np.where(v, a, 0.).sum(axis=0) / np.maximum(n, 1)
    a = np.where(v, a - mu, 0.)
    scale = np.maximum(np.sqrt(np.sum(a * a, axis=0) / np.maximum(n, 1)), floor)
    return np.clip(a / scale, -4., 4.) / np.sqrt(max(1, a.shape[1]))


def _graph(f, loc, xy):
    n = len(f)
    r, c = [], []
    contact = np.empty((0, 2), int)
    if len(loc) >= 2:
        _, nn = cKDTree(xy).query(xy, k=min(10, len(loc)))
        r.extend(np.repeat(loc, nn.shape[1]))
        c.extend(loc[nn].ravel())
        take = min(5, nn.shape[1])
        contact = np.column_stack((np.repeat(loc, take), loc[nn[:, :take]].ravel()))
    missing = np.setdiff1d(np.arange(n), loc)
    if len(missing) or len(loc) < 2:
        ii = missing if len(loc) >= 2 else np.arange(n)
        _, nn = cKDTree(f).query(f[ii], k=min(8, n))
        nn = np.asarray(nn).reshape(len(ii), -1)
        r.extend(np.repeat(ii, nn.shape[1]))
        c.extend(nn.ravel())
    a = sparse.csr_matrix((np.ones(len(r)), (r, c)), shape=(n, n))
    a = (a + a.T).tolil()
    nc, comp = connected_components(a.tocsr())
    if nc > 1:
        reps = np.unique(comp, return_index=True)[1]
        reps = reps[np.argsort(f[reps, 0], kind='stable')]
        a[reps[:-1], reps[1:]] = 1.
        a[reps[1:], reps[:-1]] = 1.
    return a.tocsr(), contact


def _cut(z, xy, loc, parts):
    n = len(z)
    if n < 6:
        return np.zeros(n, int), np.empty((0, 2), int)
    k = min(24, max(5, int(.7 * np.sqrt(n))))
    fine = _smooth_genomic(_smooth_space(z, loc, xy, k), parts, 3)
    coarse = _smooth_genomic(_smooth_space(z, loc, xy, 2 * k), parts, 7)
    geo = np.full((n, 2), np.nan)
    geo[loc] = xy
    wg = .18 if len(loc) >= max(3, n // 3) and np.any(np.ptp(xy, axis=0) > 0) else 0.
    # Squared distances are weighted per-block averages, not sums over
    # an uncorrected number of columns. Missing coordinate rows are neutral.
    f = np.column_stack((np.sqrt(wg) * _block(geo, 1.e-10),
                         np.sqrt((1 - wg) * .63) * _block(fine, .067),
                         np.sqrt((1 - wg) * .37) * _block(coarse, .055)))
    baseline = float(np.sum((f - f.mean(axis=0)) ** 2))
    ff = _block(_smooth_genomic(z, parts, 3), .067)
    fs = _smooth_space(ff, loc, xy, min(k, 8))
    rough = np.median(np.sum((ff - fs) ** 2, axis=1)) if len(loc) > 1 else .12
    min_pop = max(4, min(24, int(np.ceil(.022 * n))))
    penalty = max(.047 * baseline, .85 * min_pop * rough, .025)
    # Both quantities have units of total squared embedding distance.
    # No cut, even a perfect fit, can gain more than the full baseline.
    conn, local_edges = _graph(f, loc, xy)
    if baseline <= penalty:
        return np.zeros(n, int), local_edges
    children = AgglomerativeClustering(n_clusters=None, distance_threshold=0,
                                       linkage='ward', connectivity=conn,
                                       compute_full_tree=True).fit(f).children_
    size = np.ones(2 * n - 1, int)
    loss = np.zeros(2 * n - 1)
    center = np.zeros((2 * n - 1, f.shape[1]))
    center[:n] = f
    cost = np.full(2 * n - 1, penalty * (1. + 2. * (1. - 1. / min_pop)))
    cut = np.zeros(2 * n - 1, bool)
    for v, (a, b) in enumerate(children, start=n):
        na, nb = size[a], size[b]
        size[v] = na + nb
        d = center[a] - center[b]
        loss[v] = loss[a] + loss[b] + (na * nb / (na + nb)) * np.dot(d, d)
        center[v] = center[b] + (na / (na + nb)) * d
        stop = loss[v] + penalty * (1. + 2. * max(0., 1. - size[v] / min_pop))
        split = cost[a] + cost[b]
        cut[v] = split < stop - 1.e-9
        cost[v] = min(stop, split)
    lab = np.full(n, -1, int)
    todo = [(2 * n - 2, -1)]
    nxt = 0
    while todo:
        v, g = todo.pop()
        if g < 0 and not cut[v]:
            g = nxt
            nxt += 1
        if v < n:
            lab[v] = g
        else:
            a, b = children[v - n]
            todo.extend(((a, g), (b, g)))
    return lab, local_edges


def _contrast(p, normal, genome):
    _, w, w0, w1, chrw, length, broad = genome
    d = p[0] - normal[0]
    ok = np.isfinite(d).all(axis=0)
    d = np.where(ok[None, :], d, 0.)
    var = np.where(ok[None, :], p[1] + normal[1], 0.)
    pooled = d.mean(axis=0)

    def score(mat, minimum, coh=True):
        cnt = mat @ ok.astype(float)
        den = np.maximum(cnt, 1.)
        mean = (mat @ d.T).T / den
        err = np.sqrt((mat @ var.T).T / den / np.minimum(den, 3.5) + .026 ** 2)
        amp = np.min(np.abs(mean), axis=0)
        t = np.min(np.abs(mean) / err, axis=0)
        sign = np.sign(mean.sum(axis=0))
        valid = cnt >= minimum
        q = np.minimum(amp / .106, t / 2.25)
        if coh:
            pos = mat @ (pooled > .022).astype(float)
            neg = mat @ (pooled < -.022).astype(float)
            frac = np.where(sign > 0, pos, neg) / den
            q *= np.clip((frac - .50) / .30, 0., 1.)
        q *= valid & (mean[0] * mean[1] > 0)
        return q, sign, mean.mean(axis=0), valid, err.mean(axis=0)

    q, sign, feature, valid, err = score(w, np.maximum(2., np.ceil(.67 * length)))
    q[length <= 2] *= .79
    half0, sign0, _, _, _ = score(w0, np.maximum(1., np.ceil(.62 * np.floor(length / 2))), False)
    half1, sign1, _, _, _ = score(w1, np.maximum(1., np.ceil(.62 * np.ceil(length / 2))), False)
    half = np.minimum(half0, half1)
    signed_half = np.where((sign0 == sign) & (sign1 == sign), half, 0.)
    peak_id = int(np.argmax(q))
    off = float(np.max(q[chrw != chrw[peak_id]], initial=0.))
    short = valid & (length <= 8)
    if not np.any(short):
        short = valid
    rms = np.sqrt(np.mean(feature[short] ** 2)) if np.any(short) else np.inf
    unc = float(np.median(err[short])) if np.any(short) else np.inf
    single_q = np.where(broad & (half >= 1.0), q, 0.)
    single = float(np.max(single_q, initial=0.))
    return dict(q=q, sign=sign, f=feature, valid=valid, peak=float(q[peak_id]),
                driver=chrw[peak_id], off=off, rms=float(rms), unc=unc,
                single=single, single_q=single_q, interval_err=err, signed_half=signed_half)


def _strong(e, guard=False, anchored=False):
    if guard:
        multi = e['peak'] >= 1.06 and e['off'] >= .87
        # A one-event tumour remains possible with a measured normal and
        # an exceptionally strong, broad event covering both half-intervals.
        return multi or (anchored and e['single'] >= 2.45)
    return (e['peak'] >= 1. and e['off'] >= .76) or e['single'] >= 1.73


def _finger(a, b):
    v = a['valid'] & b['valid']
    if np.sum(v) < 2:
        return 0., 0.
    x, y = a['f'][v], b['f'][v]
    nx, ny = np.linalg.norm(x), np.linalg.norm(y)
    return float(np.dot(x, y) / max(nx * ny, 1.e-10)), float(min(nx, ny) / np.sqrt(len(x)))


def _link(prof, regions, sections, touches, genome, origin):
    k = len(regions)
    if k < 2:
        return [list(range(k))]
    sig = [_contrast(p, origin, genome) for p in prof]
    equivalent = np.eye(k, dtype=bool)
    scores = np.full((k, k), np.inf)
    trigger = np.zeros((k, k), bool)
    for i in range(k):
        for j in range(i):
            if min(len(regions[i]), len(regions[j])) < 3:
                continue
            diff = _contrast(prof[i], prof[j], genome)
            same_sec = sections[i] == sections[j]
            sim, strength = _finger(sig[i], sig[j])
            contact = (j, i) in touches
            dist = diff['rms'] + .32 * diff['unc']
            if same_sec:
                ok = (dist < (.101 if contact else .082) and diff['peak'] < .87)
                start = contact
            else:
                ok = (dist < .119 and diff['peak'] < .98 and
                      (sim > .46 or (dist < .084 and strength < .065)))
                start = True
            if ok:
                equivalent[i, j] = equivalent[j, i] = True
                scores[i, j] = scores[j, i] = dist + .04 * diff['peak'] + (.012 if same_sec else 0.)
                trigger[i, j] = trigger[j, i] = start
    def unique(i, j, margin):
        # A competing, incompatible piece must not be nearly as good a
        # counterpart. Compatible repeated pieces do not force a tie.
        rival = ((sections == sections[j]) & trigger[i] & ~equivalent[j])
        return not np.any(rival & (scores[i] + 1.e-12 < scores[i, j] + margin))

    links = []
    unmatched = MEMBERSHIP_POLICY == 'unmatched'
    for i in range(k):
        for j in range(i):
            if not trigger[i, j]:
                continue
            if sections[i] == sections[j]:
                if unmatched:
                    continue
            else:
                margin = .027 if unmatched else .008
                if not (unique(i, j, margin) and unique(j, i, margin)):
                    continue
            links.append((scores[i, j], j, i))
    groups = {i: [i] for i in range(k)}
    owner = np.arange(k)
    for _, i, j in sorted(links):
        a, b = owner[i], owner[j]
        if a == b:
            continue
        aa, bb = groups[a], groups[b]
        if not np.all(equivalent[np.ix_(aa, bb)]):
            continue
        groups[a] = aa + bb
        owner[bb] = a
        del groups[b]
    return list(groups.values())


def _assign_sections(x, regions, sections, touches, sec, good, ref, genome, origin):
    from scipy.optimize import linear_sum_assignment

    k = len(regions)
    if k < 2:
        return [list(range(k))]
    donor = good & ref
    donor_count = int(donor.sum())
    levels = np.unique(sections)
    local_offset = {}
    for t in levels:
        d = np.flatnonzero(donor & (sec == t))
        if 4 <= len(d) < donor_count:
            mu, var = _stat(x, d)
            delta = mu - origin[0]
            valid = np.isfinite(delta)
            w = len(d) / (len(d) + 8.)
            local_offset[t] = (w * np.clip(np.where(valid, delta, 0.), -.16, .16),
                               np.where(valid, w * w * var, 0.))
    members = [ii[~ref[ii]] for ii in regions]
    size = np.asarray([len(ii) for ii in members])
    raw = [_stat(x, ii) for ii in members]
    aligned = []
    for p, t in zip(raw, sections):
        if t in local_offset:
            delta, var = local_offset[t]
            aligned.append((p[0] - delta, p[1] + var))
        else:
            aligned.append(p)
    sig = [_contrast(p, origin, genome) for p in aligned]
    normal_like = np.asarray([e['peak'] < .68 for e in sig])
    tumour_like = np.asarray([_strong(e, True, True) for e in sig])
    short = genome[5] <= 8
    min_windows = max(2, int(np.ceil(.30 * short.sum())))
    compatible = np.eye(k, dtype=bool)
    gain = np.zeros((k, k))
    local = []
    for i in range(k):
        for j in range(i):
            if min(size[i], size[j]) < 3:
                continue
            if sections[i] == sections[j]:
                e = _contrast(raw[i], raw[j], genome)
                contact = (j, i) in touches
                dist = e['rms'] + .32 * e['unc']
                if dist < (.101 if contact else .082) and e['peak'] < .87:
                    compatible[i, j] = compatible[j, i] = True
                    if contact:
                        local.append((dist + .04 * e['peak'], j, i))
                continue
            e = _contrast(aligned[i], aligned[j], genome)
            if np.sum(e['valid'] & short) < min_windows:
                continue
            # A strong direct difference cannot be explained away by a shared
            # tumour-versus-background event. Check broad, focal and multi-locus differences.
            if (e['single'] >= 1.35 or e['peak'] >= 1.65 or
                    (e['peak'] >= 1.24 and e['off'] >= .90)):
                continue
            if donor_count and e['peak'] >= .82:
                if ((normal_like[i] and tumour_like[j]) or
                        (normal_like[j] and tumour_like[i])):
                    continue
            dist = e['rms'] + .26 * e['unc']
            if dist >= .144:
                continue
            same_sign = sig[i]['sign'] == sig[j]['sign']
            common = np.max(np.minimum(sig[i]['q'], sig[j]['q']) * same_sign, initial=0.)
            # Positive gain must beat leaving a piece unmatched. Shared events
            # contribute a bounded bonus, not a substitute for profile agreement.
            v = .153 - dist - .021 * e['peak'] - .014 * e['off'] + .010 * min(common, 1.3)
            if v > 0.:
                gain[i, j] = gain[j, i] = v
                compatible[i, j] = compatible[j, i] = True

    def partial(a):
        # Each row has access to unused zero-gain columns. Unused real
        # columns are also free, so neither section must supply a counterpart.
        augmented = np.column_stack((np.where(a > 0., a, -1.), np.zeros((len(a), len(a)))))
        rows, cols = linear_sum_assignment(-augmented)
        use = cols < a.shape[1]
        rows, cols = rows[use], cols[use]
        return float(a[rows, cols].sum()), rows, cols

    anchors, tested = [], []
    for b, t in enumerate(levels):
        jj = np.flatnonzero(sections == t)
        for u in levels[:b]:
            ii = np.flatnonzero(sections == u)
            block = gain[np.ix_(ii, jj)]
            if not np.any(block > 0.):
                continue
            best, rr, cc = partial(block)
            for r, c in zip(rr, cc):
                i, j = int(ii[r]), int(jj[c])
                alternative = block.copy()
                # Test removal of an identity correspondence, not just
                # exchange of two compatible pieces of that identity.
                alternative[np.ix_(compatible[i, ii], compatible[j, jj])] = 0.
                other, _, _ = partial(alternative)
                gap = best - other
                passed = gap >= .009 and block[r, c] >= .009
                tested.append((i, j, float(gap), bool(passed)))
                if passed:
                    anchors.append((-gap, -gain[i, j], i, j))

    groups = {i: [i] for i in range(k)}
    owner = np.arange(k)
    committed, blocked = [], []

    def join(i, j, reason):
        a, b = int(owner[i]), int(owner[j])
        if a == b:
            return
        aa, bb = groups[a], groups[b]
        if not np.all(compatible[np.ix_(aa, bb)]):
            blocked.append((i, j, reason))
            return
        groups[a] = aa + bb
        owner[bb] = a
        del groups[b]
        committed.append((i, j, reason))

    for _, _, i, j in sorted(anchors):
        join(i, j, 'assignment')
    for _, i, j in sorted(local):
        join(i, j, 'local_contact')
    repeats = [(-gain[i, j], int(i), int(j))
               for i, j in zip(*np.nonzero(np.triu(gain >= .028, 1)))]
    for _, i, j in sorted(repeats):
        a, b = int(owner[i]), int(owner[j])
        if a == b:
            continue
        # An extra piece can attach to an already represented identity,
        # but this step cannot initiate a new cross-section correspondence.
        if not (np.any(sections[groups[a]] == sections[j]) or
                np.any(sections[groups[b]] == sections[i])):
            continue
        rival_j = (sections == sections[j]) & ~compatible[j] & (gain[i] > 0.)
        rival_i = (sections == sections[i]) & ~compatible[i] & (gain[j] > 0.)
        if (np.any(rival_j & (gain[i] > gain[i, j] - .008)) or
                np.any(rival_i & (gain[j] > gain[i, j] - .008))):
            continue
        join(i, j, 'repeat_piece')
    report_decision('section_assignment', dict(feasible_cross=int(np.count_nonzero(gain) // 2),
                    tested=tested, committed=committed, blocked=blocked))
    return list(groups.values())


def _program_check(profiles, base, ev, eligible, genome):
    # Choose a single candidate program axis using its strongest observed
    # interval. Test residual contrasts on other chromosomes. Fit the
    # expression response to that axis without the population being tested.
    use = np.flatnonzero(eligible)
    if not len(use):
        return False
    lead = max(use, key=lambda i: ev[i]['peak'])
    if ev[lead]['peak'] < 1.0:
        return False
    top = int(np.argmax(ev[lead]['q']))
    chrw = genome[4]
    off = chrw != chrw[top]
    if not np.any(off):
        return False
    a = np.full(len(profiles), np.nan)
    for i in use:
        if ev[i]['valid'][top]:
            a[i] = ev[i]['f'][top]
    residual = np.stack([p[0] - base[0] for p in profiles])
    var = np.stack([p[1] + base[1] for p in profiles])
    for i in use:
        if not np.isfinite(a[i]) or ev[i]['off'] < .83:
            # Compute the actual off-axis maximum below when this population
            # has a different leading chromosome from the shared axis.
            if not np.isfinite(a[i]) or np.max(ev[i]['q'][off], initial=0.) < .83:
                continue
        q = ev[i]['q']
        if np.max(q[off], initial=0.) < .83:
            continue
        # An event in a region with little evidence for the shared axis is
        # already a counterexample to a single proportional program.
        if abs(a[i]) + ev[i]['unc'] < .105 and np.max(q[off], initial=0.) >= 1.06:
            return True
        train = use[(use != i) & np.isfinite(a[use]) & (np.abs(a[use]) >= .075)]
        if len(train) < 2:
            continue
        z = residual[train]
        observed = np.isfinite(z)
        z = np.where(observed, z, 0.)
        w = np.where(observed, 1. / np.maximum(var[train] + .04 ** 2, 1.e-8), 0.)
        t = a[train, None, None]
        den = np.sum(w * t * t, axis=0)
        v = np.maximum(den, 1.e-8)
        slope = np.sum(w * t * z, axis=0) / v
        count = np.sum(observed, axis=0)
        scatter = np.sum(w * (z - t * slope) ** 2, axis=0) / np.maximum(count - 1, 1)
        mean = np.where((count >= 2) & (den > 1.e-8), base[0] + a[i] * slope, np.nan)
        predvar = (base[1] + a[i] ** 2 * np.maximum(scatter, 1.) / v +
                   (ev[i]['unc'] * slope) ** 2 + .018 ** 2)
        cf = _contrast(profiles[i], (mean, predvar), genome)
        if np.any(off & (q >= .83) & (cf['q'] >= 1.) & (cf['sign'] == ev[i]['sign'])):
            return True
    return False


def _replicated_branch(x, members, eligible, donors, sec, genome):
    # Use one section to nominate an anchor and an off-anchor interval.
    # Repeat that test with different spots and local donors. Linked IDs
    # delimit the territories tested, but the witness need not be a join.
    # This is a reproducibility rule, not an independent p-value: the
    # provisional boundaries were discovered from the same RNA assay.
    chrw, length = genome[4:6]
    long = length >= 3
    tables, covers = [], []
    for t in np.unique(sec[donors]):
        d = donors[sec[donors] == t]
        if len(d) < 3:
            continue
        base = _stat(x, d)
        pools = {}
        for i in np.flatnonzero(eligible):
            ids = members[i][sec[members[i]] == t]
            if len(ids) < 4:
                continue
            p = _stat(x, ids)
            e = _contrast(p, base, genome)
            if np.unique(chrw[long & e['valid']]).size >= 2:
                pools[int(i)] = (p, e)
        if len(pools) < 2:
            continue
        covers.append(long & (np.sum([e['valid'] for _, e in pools.values()], axis=0) >= 2))
        tables.append((int(t), base, pools))
    comparable = [(a, b) for a in range(len(tables)) for b in range(len(tables))
                  if a != b and np.unique(chrw[covers[a] & covers[b]]).size >= 2]
    trace = dict(sections=[(t, len(p)) for t, _, p in tables],
                 comparable=len(comparable) // 2, discovery_fits=0,
                 validation_fits=0, nominated=0, witness=None)
    if not comparable:
        report_decision('replicated_branch', dict(trace, status='unavailable'))
        return None

    cache = {}

    def residual(a, i, j, axis, stage):
        # i is the template; j is the challenged territory. Fit the loading
        # only at the anchor. Propagate its error and the shared donor error
        # to the off-anchor prediction, rather than subtracting two noisy
        # donor contrasts as if they used independent donors.
        key = (a, i, j, axis)
        if key in cache:
            return cache[key]
        _, base, pool = tables[a]
        p, u = pool[i]
        q, v = pool[j]
        off = long & (chrw != chrw[axis])
        cache[key] = None
        if (u['q'][axis] < 1.05 or abs(u['f'][axis]) < .106 or
                not v['valid'][axis] or np.max(v['q'][off], initial=0.) < .86):
            return None
        load = v['f'][axis] / u['f'][axis]
        if abs(load) > 2.5:
            return None
        load_var = (v['interval_err'][axis] ** 2 +
                    load ** 2 * u['interval_err'][axis] ** 2) / u['f'][axis] ** 2
        pred = (1. - load) * base[0] + load * p[0]
        predvar = ((1. - load) ** 2 * base[1] + load ** 2 * p[1] +
                   load_var * (p[0] - base[0]) ** 2 + .018 ** 2)
        r = _contrast(q, (pred, predvar), genome)
        support = (off & (v['q'] >= .86) & (r['q'] >= 1.) &
                   (r['signed_half'] >= .65) & (v['sign'] == r['sign']))
        trace[stage] += 1
        cache[key] = (float(load), support, r)
        return cache[key]

    offered = {}
    for a in sorted({a for a, _ in comparable}):
        _, _, pool = tables[a]
        witnesses = {}
        for i, (_, u) in pool.items():
            axis = int(np.argmax(np.where(long, u['q'], 0.)))
            if not long[axis] or u['q'][axis] < 1.05:
                continue
            for j in pool:
                if i == j:
                    continue
                out = residual(a, i, j, axis, 'discovery_fits')
                if out is None:
                    continue
                load, support, r = out
                v = pool[j][1]
                strength = np.minimum(np.minimum(v['q'] / .86, r['q']), r['signed_half'] / .65)
                for c in np.unique(chrw[support]):
                    loci = np.flatnonzero(support & (chrw == c))
                    locus = int(loci[np.argmax(strength[loci])])
                    # Limit redundant multiscale windows and nomination
                    # multiplicity before looking at the validation section.
                    signature = (int(chrw[axis]), int(c), int(u['sign'][axis]), int(r['sign'][locus]))
                    item = (float(strength[locus]), i, j, axis, locus, load, signature)
                    if signature not in witnesses or item[0] > witnesses[signature][0]:
                        witnesses[signature] = item
        offered[a] = sorted(witnesses.values(), key=lambda w: -w[0])[:12]
        trace['nominated'] += len(offered[a])

    for a, b in comparable:
        _, _, pool = tables[b]
        for _, i, j, axis, locus, load, signature in offered[a]:
            if not (covers[b][axis] and covers[b][locus]):
                continue
            for m, (_, u) in pool.items():
                if u['q'][axis] < 1.05 or u['sign'][axis] != signature[2]:
                    continue
                for n, (_, v) in pool.items():
                    if n == m or v['q'][locus] < .86 or v['sign'][locus] != signature[3]:
                        continue
                    out = residual(b, m, n, axis, 'validation_fits')
                    if out is None:
                        continue
                    other, support, r = out
                    if (support[locus] and r['sign'][locus] == signature[3] and
                            abs(other - load) <= .35 + .25 * max(abs(other), abs(load))):
                        trace['witness'] = (tables[a][0], i, j, tables[b][0], m, n, axis, locus)
                        report_decision('replicated_branch', dict(trace, status='passed'))
                        return True
    report_decision('replicated_branch', dict(trace, status='no_replicated_witness'))
    return False


def _replicated_single(x, ii, d, sections, genome, pooled):
    # A single broad event need not have an off-chromosome counterpart.
    # For this conservative competitor require the same event in separate
    # sections, each contrasted against its own observed donors.
    supported = np.zeros(len(pooled['q']), int)
    for t in np.unique(sections[ii]):
        a = ii[sections[ii] == t]
        b = d[sections[d] == t]
        if len(a) < 4 or len(b) < 3:
            continue
        e = _contrast(_stat(x, a), _stat(x, b), genome)
        supported += ((e['single_q'] >= 1.35) & (e['sign'] == pooled['sign']))
    return bool(np.any((pooled['single_q'] >= 2.45) & (supported >= 2)))


def _orient(e):
    # A weak tie-breaker using dosage geometry, not an absolute CN call.
    # Direction can carry information when more than one locus participates:
    # reciprocal gains/losses do not have equal log amplitudes. An orientation
    # backed by only one sign is not identified by this model.
    v = e['valid'] & (e['q'] >= .72)
    a = e['f'][v]
    pos = a[a > 0]
    neg = -a[a < 0]
    if len(pos) < 2 or len(neg) < 2:
        return 0.
    p, n = np.median(pos), np.median(neg)
    expected = -np.log(max(.25, 2. - np.exp(min(p, .55))))
    return float(np.clip((abs(n - p) - abs(n - expected)) / .10, -.8, .8))


def _roots(profiles, sizes, genome, guard):
    k = len(profiles)
    e = [[None for _ in range(k)] for _ in range(k)]
    score = np.full(k, -np.inf)
    chrw = genome[4]
    for j in range(k):
        for i in range(k):
            if i != j:
                e[i][j] = _contrast(profiles[i], profiles[j], genome)
    for j in range(k):
        others = [i for i in range(k) if i != j and sizes[i] >= 4]
        if sizes[j] < 4 or not any(_strong(e[i][j], guard) for i in others):
            continue
        trunk = np.zeros_like(chrw, dtype=float)
        opp = np.zeros_like(trunk)
        for b, i in enumerate(others):
            for t in others[:b]:
                # The descendant pair must be distinguishable; duplicate
                # pieces of one population do not by themselves establish a trunk.
                if e[i][t]['peak'] < .68 or e[i][t]['rms'] < .043:
                    continue
                a, c = e[i][j], e[t][j]
                shared = np.minimum(a['q'], c['q'])
                same = a['sign'] == c['sign']
                trunk = np.maximum(trunk, shared * same)
                opp = np.maximum(opp, shared * ~same)
        top = np.argmax(trunk)
        second = np.max(trunk[chrw != chrw[top]], initial=0.)
        orient = np.mean([_orient(e[i][j]) for i in others])
        score[j] = (.65 * min(trunk[top], 2.) + .36 * min(second, 2.) -
                    .16 * min(np.max(opp, initial=0.), 2.) + .17 * orient)
    return e, score


def _mix(profiles, ix, weights):
    mean = np.stack([profiles[i][0] for i in ix])
    var = np.stack([profiles[i][1] for i in ix])
    valid = np.isfinite(mean)
    w = valid * weights[:, None, None]
    den = w.sum(axis=0)
    w = w / np.maximum(den, 1.e-12)
    m = np.sum(w * np.where(valid, mean, 0.), axis=0)
    # Anchor disagreement is part of baseline uncertainty, not independent
    # replication that should make the inferred baseline more precise.
    v = np.sum(w * (var + np.where(valid, (mean - m) ** 2, 0.)), axis=0)
    m[den <= 0] = np.nan
    return m, v


def _shared(a, b, minimum):
    x = np.minimum(a['q'], b['q'])
    return np.max(x * (a['sign'] == b['sign']), initial=0.) >= minimum


def partition(obs):
    y = np.asarray(obs['counts'])
    n = len(obs['spot_ids'])
    ref = np.asarray(obs['reference_mask'], dtype=bool).copy()
    chrom = np.asarray(obs['bin_chromosomes'])
    if n == 0 or y.shape[1] == 0 or len(chrom) < 3:
        return _empty(ref)
    cm = np.asarray(obs['count_mask'], dtype=bool) & np.isfinite(y) & (y >= 0)
    x, good = _rna(y, cm, np.asarray(obs['gene_to_bin'], dtype=int), len(chrom))
    genome = _genome(chrom)
    if np.sum(good) < 6 or genome[1].shape[0] == 0:
        return _empty(ref)
    _, s = np.unique(obs['section_ids'], return_inverse=True)
    xy = np.asarray(obs['coordinates'], dtype=float)
    spatial = np.asarray(obs['spatial_valid_mask'], dtype=bool) & np.isfinite(xy).all(axis=1)
    d = np.flatnonzero(good & ref)
    anchored = len(d) > 0
    x = _section_correct(x, s, good, ref)
    valid = np.isfinite(x)
    z = np.where(valid, x, 0.).sum(axis=1) / np.maximum(valid.sum(axis=1), 1)
    z[~np.any(valid, axis=1)] = np.nan
    regions, rs, borders = [], [], set()
    proposed = np.full(n, -1, np.int64)
    for sec in np.unique(s[good]):
        ids = np.flatnonzero(good & (s == sec))
        loc = np.flatnonzero(spatial[ids])
        co = xy[ids[loc]]
        if len(co):
            co = co - np.median(co, axis=0)
        lab, edges = _cut(z[ids], co, loc, genome[0])
        start = len(regions)
        for g in range(1 + lab.max()):
            jj = ids[lab == g]
            regions.append(jj)
            rs.append(sec)
            proposed[jj[~ref[jj]]] = start + g
        if len(edges):
            ij = np.sort(lab[edges] + start, axis=1)
            ij = ij[ij[:, 0] != ij[:, 1]]
            pairs, count = np.unique(ij, axis=0, return_counts=True)
            borders.update(map(tuple, pairs[count >= 2]))
    report_membership('proposed', proposed.copy())
    origin_idx = d if anchored else np.flatnonzero(good)
    origin = _stat(x, origin_idx)
    revised_program = MEMBERSHIP_POLICY in ('replicated_program', 'conditional_roots')
    if revised_program or MEMBERSHIP_POLICY in ('joint_sections', 'joint_program'):
        groups = _assign_sections(x, regions, np.asarray(rs), borders, s, good, ref,
                                  genome, origin)
    else:
        prof = [_stat(x, ids) for ids in regions]
        groups = _link(prof, regions, np.asarray(rs), borders, genome, origin)
    idx = [np.concatenate([regions[j] for j in g]) for g in groups]
    linked = np.full(n, -1, np.int64)
    owner = np.full(len(regions), -1, int)
    for g, ii in enumerate(idx):
        linked[ii[~ref[ii]]] = g
        owner[groups[g]] = g
    report_membership('linked', linked.copy())
    touch = [set() for _ in groups]
    for i, j in borders:
        a, b = owner[i], owner[j]
        if a != b:
            touch[a].add(b)
            touch[b].add(a)
    fitted = np.zeros(n, bool)
    normals = ref.copy()
    label = np.full(n, -1, np.int64)
    # Do not dilute a contrast by including marked donors as tumour members.
    members = [ii[~ref[ii]] for ii in idx]
    size = np.asarray([len(ii) for ii in members])
    profiles = [_stat(x, ii) for ii in members]
    k = len(groups)
    guard = revised_program or MEMBERSHIP_POLICY in ('locus_guard', 'joint_sections', 'joint_program')
    program = revised_program or MEMBERSHIP_POLICY == 'joint_program'
    can_call = size >= 4
    root = -1
    pair = None
    candidate = np.empty(0, int)
    vote = np.zeros(k)
    if anchored:
        base = origin
        fitted[d] = True
    else:
        pair, evidence = _roots(profiles, size, genome, guard)
        best = np.max(evidence, initial=-np.inf)
        if np.isfinite(best):
            candidate = np.flatnonzero(evidence >= best - (.23 if guard else .19))
        if len(candidate) == 1:
            root = int(candidate[0])
            base = profiles[root]
            fitted[members[root]] = True
            can_call[root] = False
            # Public normal inference requires a resolved, non-donor root.
            if not np.any(ref):
                normals[members[root]] = True
        elif len(candidate) > 1:
            weights = np.exp((evidence[candidate] - best) / .22)
            weights /= weights.sum()
            base = _mix(profiles, candidate, weights)
            for j in candidate:
                fitted[members[j]] = True
            for i in range(k):
                vote[i] = sum(w for j, w in zip(candidate, weights)
                              if i != j and _strong(pair[i][j], guard))
        else:
            # No coherent root hypothesis. This is a distributed null fit,
            # not a normal population. Do not discover against this fit.
            base = origin
            fitted[origin_idx] = True
            can_call[:] = False
    evidence = [_contrast(p, base, genome) for p in profiles]
    tissue_ok = True
    gate_eligible = can_call.copy()
    conditional = []
    if program:
        single_exception = False
        single_carriers = []
        gate_model = 'pooled_axis'
        if anchored or root >= 0:
            replicated = (_replicated_branch(x, members, can_call, d, s, genome)
                          if anchored and revised_program else None)
            if replicated is None:
                tissue_ok = _program_check(profiles, base, evidence, can_call, genome)
            else:
                gate_model = 'replicated_branches'
                tissue_ok = replicated
            if anchored and not tissue_ok:
                if revised_program:
                    single_carriers = [int(i) for i in np.flatnonzero(can_call)
                                       if evidence[i]['single'] >= 2.45 and
                                       _replicated_single(x, members[i], d, s, genome, evidence[i])]
                    single_exception = bool(single_carriers)
                    gate_eligible[:] = False
                    gate_eligible[single_carriers] = True
                else:
                    single_exception = any(_replicated_single(x, members[i], d, s, genome, evidence[i])
                                           for i in np.flatnonzero(can_call)
                                           if evidence[i]['single'] >= 2.45)
                tissue_ok = single_exception
        elif len(candidate) > 1:
            # Keep all plausible roots in the denominator, even roots
            # that fail the tissue test. A root cannot vote for itself.
            vote[:] = 0.
            tissue_ok = False
            for j, w in zip(candidate, weights):
                eligible = can_call.copy()
                eligible[j] = False
                ev_j = [pair[i][j] for i in range(k)]
                passed = _program_check(profiles, profiles[j], ev_j, eligible, genome)
                conditional.append((int(j), float(w), bool(passed)))
                if passed:
                    tissue_ok = True
                    for i in np.flatnonzero(eligible):
                        if _strong(ev_j[i], True):
                            vote[i] += w
        else:
            tissue_ok = False
        if not anchored and root < 0:
            gate_model = 'root_conditional_axis' if len(candidate) else 'no_coherent_root'
        report_decision('program_gate', dict(passed=bool(tissue_ok), conditional=conditional,
                                             model=gate_model, single_carriers=single_carriers,
                                             single_exception=bool(single_exception)))
    root_regional = (MEMBERSHIP_POLICY == 'conditional_roots' and not anchored and
                     root < 0 and len(candidate) > 1)
    passing_roots = [(j, w) for j, w, passed in conditional if passed]
    accepted = np.zeros(k, bool)
    for i, e in enumerate(evidence):
        if not gate_eligible[i] or not tissue_ok:
            continue
        if anchored or root >= 0:
            accepted[i] = _strong(e, guard, anchored)
        elif len(candidate) > 1:
            if program:
                accepted[i] = vote[i] >= .67
            elif guard:
                # Evaluate root-conditioned assignments, never treating the
                # weighted average of two plausible roots as a measured normal.
                # A population cannot vote for itself under its own root model.
                accepted[i] = (vote[i] >= .67 and e['peak'] >= .68 and e['off'] >= .56)
            else:
                accepted[i] = (_strong(e) and vote[i] >= .54) or (vote[i] >= .83 and e['peak'] >= .70 and e['off'] >= .46)
    core = accepted.copy()
    regional_votes = []
    if np.any(core):
        for i, e in enumerate(evidence):
            if not gate_eligible[i] or core[i]:
                continue
            if root_regional:
                # Assign a weak territory only when the same independently
                # admitted neighbour supports it under sufficient original
                # root mass. A pooled baseline can hide or create an event.
                for j in sorted(touch[i]):
                    if not core[j]:
                        continue
                    mass = 0.
                    for r, w in passing_roots:
                        if r == i or r == j:
                            continue
                        u, v = pair[i][r], pair[j][r]
                        if (u['peak'] >= .66 and u['rms'] >= .041 and u['off'] >= .62 and
                                _strong(v, True) and _shared(u, v, .69)):
                            mass += w
                    regional_votes.append((int(i), int(j), float(mass)))
                    if mass >= .67:
                        accepted[i] = True
                        break
                continue
            # A near-baseline population is excluded, not forced into the
            # closest clone. A weaker piece needs a measured shared event
            # plus local contact with an independently admitted population.
            if e['peak'] < .66 or e['rms'] < .041:
                continue
            if not anchored and root < 0 and vote[i] < (.62 if guard else .5):
                continue
            if guard and e['off'] < .62:
                continue
            for j in touch[i]:
                if core[j] and _shared(e, evidence[j], .69):
                    accepted[i] = True
                    break
    admitted = np.full(n, -1, np.int64)
    for i in np.flatnonzero(accepted):
        admitted[members[i]] = i
    report_membership('admitted', admitted)
    report_decision('admission', dict(anchored=anchored, root=root, candidates=candidate.copy(),
                    eligible=can_call.copy(), gate_eligible=gate_eligible.copy(),
                    vote=vote.copy(), core=core.copy(), regional_votes=regional_votes,
                    admitted=accepted.copy()))
    deferred = []
    boundary_votes = []
    if guard and np.sum(accepted) > 1:
        # Influence check on sibling boundaries. Hold out the dominant
        # chromosome(s) before checking for an independent contrast. If
        # both profiles follow the same influential event and lack residual
        # contrast, keep the better-supported population and defer the other.
        chrw = genome[4]
        def rank(i):
            if root_regional:
                merit = sum(w * (min(pair[i][r]['peak'], 2.8) + 1.25 * pair[i][r]['off'])
                            for r, w in passing_roots if r != i)
            else:
                merit = min(evidence[i]['peak'], 2.8) + 1.25 * evidence[i]['off']
            return merit, size[i]
        order = sorted(np.flatnonzero(accepted), key=rank, reverse=True)
        kept = []
        for i in order:
            a = evidence[i]
            for j in kept:
                if root_regional:
                    # Abstain on a sibling boundary only when plausible
                    # passing roots agree that it is unsupported away from
                    # a shared driver. The direct sibling contrast itself
                    # does not depend on the reference.
                    delta = pair[i][j]
                    mass = 0.
                    for r, w in passing_roots:
                        if r == i or r == j:
                            continue
                        u, v = pair[i][r], pair[j][r]
                        if (u['driver'] == v['driver'] and _shared(u, v, .88) and
                                np.max(delta['q'][chrw != u['driver']], initial=0.) < .66):
                            mass += w
                    boundary_votes.append((int(i), int(j), float(mass)))
                    if mass >= .67:
                        accepted[i] = False
                        deferred.append((int(i), int(j)))
                        break
                    continue
                b = evidence[j]
                if a['driver'] != b['driver'] or not _shared(a, b, .88):
                    continue
                delta = pair[i][j] if pair is not None else _contrast(profiles[i], profiles[j], genome)
                q_other = np.max(delta['q'][chrw != a['driver']], initial=0.)
                if q_other < .66:
                    accepted[i] = False
                    deferred.append((int(i), int(j)))
                    break
            if accepted[i]:
                kept.append(i)
    report_decision('confirmation', dict(deferred=deferred, boundary_votes=boundary_votes))
    for g, i in enumerate(np.flatnonzero(accepted)):
        label[members[i]] = g
    report_fitted_reference(fitted.copy())
    report_membership('confirmed', label.copy())
    # No nearest-centroid reassignment: retain the admitted population's
    # observed membership. The public donor contract is enforced separately.
    masked = int(np.count_nonzero((label >= 0) & (ref | normals)))
    label[ref | normals] = -1
    report_decision('public_reference_mask', dict(masked_members=masked,
                                                fitted_spots=int(fitted.sum()),
                                                public_spots=int(normals.sum())))
    return label, normals.astype(bool, copy=False)
