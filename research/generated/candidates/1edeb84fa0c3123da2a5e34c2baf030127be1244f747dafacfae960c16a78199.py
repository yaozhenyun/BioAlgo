import argparse
import json
import math
import os
import tempfile
from dataclasses import dataclass

for _thread_var in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[_thread_var] = '2'

import numpy as np
from scipy.special import ndtri, logsumexp, expit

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


def _superseded_inline_partition(obs):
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


_CONTROL_STAGES = None


def report_membership(name, labels):
    if _CONTROL_STAGES is not None and name in ('proposed', 'confirmed'):
        _CONTROL_STAGES[name] = np.asarray(labels, dtype=np.int32)


def diagnostic(mechanism, selected, eligible, changed, **extras):
    payload = dict(stage='intervention', mechanism_id=mechanism,
                   selected=int(selected), eligible=int(eligible), changed=int(changed), **extras)
    print('[bioalgo-diagnostic] ' + json.dumps(payload, separators=(',', ':'), allow_nan=False))


class Slabs:
    def __init__(self, directory, shape):
        self.directory = directory
        self.shape = shape
        self.serial = 0
        self.disk = math.prod(shape) * 4 > 160 * 1024**2

    def floats(self):
        if not self.disk:
            return np.empty(self.shape, np.float32)
        self.serial += 1
        return np.memmap(os.path.join(self.directory, str(self.serial)), mode='w+',
                         dtype=np.float32, shape=self.shape)


class Layout:
    def __init__(self, obs):
        self.gb = obs['gene_to_bin']
        self.b = len(obs['bin_ids'])
        self.order = np.lexsort((obs['gene_ids'], obs['ends'], obs['starts'], self.gb))
        self.genes = [[] for _ in range(self.b)]
        for g in self.order:
            self.genes[self.gb[g]].append(g)
        self.panels = {}
        for key in ('D', 'V', 'N'):
            ranks = {'D': (0, 1, 2), 'V': (3,), 'N': (0, 1, 2, 4)}[key]
            self.panels[key] = [np.asarray([g for j, g in enumerate(gg) if j % 5 in ranks], dtype=np.intp)
                                for gg in self.genes]
        self.runs = list(group_indices(obs['bin_chromosomes']))
        self.blocks = [(ci, run[j:j+3]) for ci, run in enumerate(self.runs)
                       for j in range(0, len(run), 3)]
        self.windows = []
        for width in (2, 4, 8):
            for run in self.runs:
                last = len(run) - width
                if last < 0:
                    continue
                for start in sorted(set(range(0, last+1, width//2)) | {last}):
                    self.windows.append(run[start:start+width])
        self.windows.sort(key=lambda bb: (len(bb), int(bb[0])))
        self.left = np.full(self.b, -1, dtype=np.intp)
        self.right = self.left.copy()
        for run in self.runs:
            self.left[run[1:]] = run[:-1]
            self.right[run[:-1]] = run[1:]


def group_indices(values):
    _, codes = np.unique(values, return_inverse=True)
    order = np.argsort(codes, kind='stable')
    if len(order):
        yield from np.split(order, np.flatnonzero(np.diff(codes[order])) + 1)


def join_genes(parts):
    return np.concatenate(parts) if len(parts) else np.empty(0, dtype=np.intp)


def row_chunks(n, width, cap=256):
    stride = max(1, min(cap, (1 << 18) // max(1, width)))
    for lo in range(0, n, stride):
        yield slice(lo, min(n, lo+stride))


def panel_totals(obs, genes):
    y, m = obs['counts'], obs['count_mask']
    count = np.zeros(len(y), np.int32)
    depth = np.zeros(len(y), np.float64)
    for g0 in range(0, len(genes), 256):
        gg = genes[g0:g0+256]
        for sl in row_chunks(len(y), len(gg), cap=1024):
            have = m[sl, gg]
            count[sl] += have.sum(axis=1, dtype=np.int32)
            depth[sl] += np.sum(y[sl, gg], where=have, axis=1, dtype=np.float64)
    return depth, count


def rates(obs, genes, depth, entries, donors, population):
    # In a held-out fit population is training-only, including fallback genes.
    yy, mm = obs['counts'], obs['count_mask']
    fit_rows = np.flatnonzero(donors & population & (depth > 0))
    pop_rows = np.flatnonzero(population & (depth > 0))
    q = np.ones(yy.shape[1], np.float64)
    support = np.zeros(yy.shape[1], np.int32)

    def reduce(rows, gg):
        sums = np.zeros(len(gg), np.float64)
        sizes = np.zeros(len(gg), np.int32)
        for sl in row_chunks(len(rows), len(gg), cap=1024):
            rr = rows[sl]
            have = mm[np.ix_(rr, gg)]
            vals = yy[np.ix_(rr, gg)].astype(np.float64)
            vals *= (entries[rr] / depth[rr])[:, None]
            np.minimum(vals, 20., out=vals)
            sums += np.sum(vals, axis=0, where=have, dtype=np.float64)
            sizes += have.sum(axis=0, dtype=np.int32)
        return sums, sizes

    for i in range(0, len(genes), 256):
        gg = genes[i:i+256]
        sums, sizes = reduce(fit_rows, gg)
        support[gg] = sizes
        missing = sizes == 0
        if missing.any():
            sums[missing], sizes[missing] = reduce(pop_rows, gg[missing])
        q[gg] = np.maximum(.02, (1. + sums) / (1. + sizes))
    return q, support


def panel_bins(obs, parts, depth, q, slabs):
    n, b = slabs.shape
    result = slabs.floats()
    exposure = np.zeros(n, np.float64)
    if b == 0 or n == 0:
        return result, exposure
    yy, mm = obs['counts'], obs['count_mask']
    packs = []
    for lo in range(0, b, 32):
        widths = np.array([len(gg) for gg in parts[lo:lo+32]], dtype=np.intp)
        nonempty = np.flatnonzero(widths)
        if len(nonempty):
            indices = np.cumsum(np.r_[0, widths[nonempty][:-1]])
            gg = join_genes(parts[lo:lo+32])
            packs.append((lo+nonempty, indices, gg, q[gg]))
    for sl in row_chunks(n, max(b, 800), cap=128):
        k = sl.stop - sl.start
        # Two float64 bin accumulators; never retained across row blocks.
        y = np.zeros((k,b), np.float64)
        e = np.zeros_like(y)
        for bb, offsets, gg, qq in packs:
            have = mm[sl, gg]
            vals = np.where(have, yy[sl, gg], 0).astype(np.float64, copy=False)
            y[:, bb] = np.add.reduceat(vals, offsets, axis=1)
            e[:, bb] = np.add.reduceat(have * qq, offsets, axis=1)
        total = e.sum(axis=1)
        a = np.divide(depth[sl], total, out=np.zeros(k), where=total>0)
        exposure[sl] = a
        have_bin = (e > 0) & (depth[sl, None] > 0)
        e *= a[:,None]
        e += 1.
        y += 1.
        y /= e
        np.log2(y, out=y)
        np.clip(y, -2., 2., out=y)
        y[~have_bin] = np.nan
        result[sl] = y
    return result, exposure


def block_mean(values):
    good = np.isfinite(values)
    n = good.sum(axis=1)
    s = np.sum(values, where=good, axis=1, dtype=np.float64)
    return np.divide(s, n, out=np.full(len(n), np.nan), where=n>0), n


def burden(r, genome):
    n, b = r.shape
    out = np.full(n, np.nan)
    for sl in row_chunks(n, b):
        x = r[sl]
        best = np.full(len(x), np.nan)
        for _, bb in genome.blocks:
            mu, count = block_mean(x[:,bb])
            best = np.fmax(best, np.where(count >= 2, np.abs(mu), np.nan))
        fb = np.max(np.where(np.isfinite(x), np.abs(x), -np.inf), axis=1, initial=-np.inf)
        out[sl] = np.where(np.isfinite(best), best, np.where(np.isfinite(fb), fb, np.nan))
    return out


def domain_coverage(r, population):
    n, b = r.shape
    domain = np.zeros(b, bool)
    count = np.zeros(n, np.int32)
    for sl in row_chunks(n, b):
        valid = np.isfinite(r[sl])
        domain |= np.any(valid & population[sl,None], axis=0)
        count[sl] = valid.sum(axis=1, dtype=np.int32)
    return int(domain.sum()), count


def choose_reference(obs, layout, dgenes, depths, entries, population, slabs):
    nominal = obs['reference_mask']
    usable = population & (depths > 0)
    empty = np.zeros(len(nominal), bool)
    panels = layout.panels['D']

    def provisional(donors, available):
        q, _ = rates(obs, dgenes, depths, entries, donors, available)
        return panel_bins(obs, panels, depths, q, slabs)[0]

    if nominal.any():
        donor = nominal & usable
        if donor.sum() >= 4:
            rb = provisional(donor, population)
            bi = burden(rb, layout)
            del rb
            med = np.median(bi[donor])
            mad = np.median(np.abs(bi[donor] - med))
            donor &= np.isfinite(bi) & (bi <= med + max(.20, 3*1.4826*mad))
        return donor
    if usable.sum() < 4:
        return empty
    rb = provisional(empty, population)
    bi = burden(rb, layout)
    domain, coverage = domain_coverage(rb, population)
    del rb
    anchor = empty.copy()
    for sec in group_indices(obs['section_ids']):
        ids = sec[usable[sec]]
        low = ids[np.lexsort((ids, bi[ids]))[:(len(ids)+3)//4]]
        low = low[(bi[low] <= .22) & (2*coverage[low] >= domain)]
        anchor[low] = True
    ids = np.flatnonzero(anchor)
    if len(ids) < 4:
        return empty
    other = usable & ~anchor
    if other.any():
        om = np.median(bi[other])
        if not (om <= .14 or om >= np.median(bi[anchor]) + .12):
            return empty
    for parity in (0, 1):
        fit = empty.copy()
        fit[ids[parity::2]] = True
        check = ids[1-parity::2]
        available = population.copy()
        available[check] = False
        rb = provisional(fit, available)
        v = burden(rb, layout)[check]
        del rb
        if not np.isfinite(v).all() or np.median(v) > .14:
            return empty
    return anchor


@dataclass
class Calibration:
    donors: np.ndarray
    q_d: np.ndarray
    n_d: np.ndarray
    q_n: object = None
    n_n: object = None

    @property
    def virtual(self):
        return not self.donors.any()


def genomic(r, layout, slabs):
    n, b = r.shape
    out = slabs.floats()
    for sl in row_chunks(n, b):
        cur = r[sl]
        valid = np.isfinite(cur)
        v = np.where(valid, cur, 0.).astype(np.float64)
        w = valid.astype(np.uint8)
        for adj in (layout.left, layout.right):
            bb = np.flatnonzero(adj >= 0)
            x = cur[:,adj[bb]]
            have = np.isfinite(x)
            v[:,bb] += np.where(have, x, 0.)
            w[:,bb] += have
        np.divide(v, w, out=v, where=w>0)
        v[~valid] = np.nan
        out[sl] = v
    return out


def coordinates(obs, td, population):
    xy = obs['coordinates']
    positive_valid = obs['spatial_valid_mask'] & np.isfinite(xy).all(axis=1) & (td>0)
    z = np.zeros((len(td),2), np.float64)
    valid = np.zeros(len(td), bool)
    sections = list(group_indices(obs['section_ids']))
    sid = np.empty(len(td), dtype=np.intp)
    for si, section in enumerate(sections):
        sid[section] = si
        rows = section[positive_valid[section]]
        fit = rows[population[rows]]
        if not len(fit):
            continue
        sub = xy[fit]
        lo, hi = np.quantile(sub, [.1,.9], axis=0)
        span = 2.*(hi-lo)
        if not np.any(span > 0):
            continue
        med = np.median(sub, axis=0)
        z[rows] = np.clip(np.divide(xy[rows]-med, span,
                                   out=np.zeros((len(rows),2)), where=span>0), -1., 1.)
        valid[rows] = True
    return z, valid, sections, sid


def stain_features(obs, sections, mode):
    n = len(obs['spot_ids'])
    ok = np.zeros(n, bool)
    dim = 6 if mode == 'rgb' else 8
    feats = np.zeros((n,dim), np.float32)
    if mode == 'off' or not bool(obs.get('image_available', False)):
        return feats, ok
    image = obs['image_rgb']
    xy = obs['image_coordinates']
    height, width = image.shape[:2]
    ids = np.flatnonzero(obs['image_mask'] & np.isfinite(xy).all(axis=1) &
                         (xy[:,0]>=0) & (xy[:,0]<width) & (xy[:,1]>=0) & (xy[:,1]<height))
    lut = -np.log((np.arange(256, dtype=np.float64) + 1.) / 256.)
    for batch in range(0, len(ids), 64):
        for i in ids[batch:batch+64]:
            x, y = np.ceil(xy[i]-.5).astype(int)
            x, y = min(x, width-1), min(y, height-1)
            f = []
            for rad in (8, 24):
                patch = image[max(0,y-rad):min(height,y+rad+1), max(0,x-rad):min(width,x+rad+1)]
                od = lut[patch]
                take = od.mean(axis=2) >= .08
                k = int(take.sum())
                if k < 16 or 4*k < take.size:
                    break
                if mode == 'rgb':
                    f.extend(patch[take].mean(axis=0) / 255.)
                    continue
                h = np.clip((.65*od[...,0]+.70*od[...,1]+.29*od[...,2])/2.,0.,1.)
                e = np.clip((.07*od[...,0]+.99*od[...,1]+.11*od[...,2])/2.,0.,1.)
                hpair = take[:,:-1] & take[:,1:]
                vpair = take[:-1,:] & take[1:,:]
                npair = int(hpair.sum()+vpair.sum())
                df = ((np.abs(h[:,:-1]-h[:,1:])[hpair].sum() +
                       np.abs(h[:-1,:]-h[1:,:])[vpair].sum()) / max(1,npair))
                f.extend((h[take].mean(), h[take].std(), e[take].mean(), df))
            if len(f) == dim:
                ok[i] = True
                feats[i] = f
    if mode == 'permuted':
        rng = np.random.default_rng(715)
        for sec in sections:
            rows = sec[ok[sec]]
            feats[rows] = feats[rng.permutation(rows)]
    return feats, ok


def neighbor_graph(u, geo, feats, patch, population):
    z, valid, sections, _ = geo
    n,b = u.shape
    adj = np.full((n,6), -1, np.int32)
    dist = np.zeros((n,6), np.float32)
    offsets = np.r_[np.arange(-6,0), np.arange(1,7)]
    for sec in sections:
        rows = sec[valid[sec]]
        fit = rows[population[rows]]
        if not len(fit):
            continue
        lists = []
        ranks = []
        for a in (0,1):
            order = rows[np.lexsort((rows,z[rows,1-a],z[rows,a]))]
            keep = population[order]
            ranks.append(np.cumsum(keep) - keep)
            lists.append((order, order[keep]))
        # Map query rows to their insertion ranks in each training ordering.
        positions = [np.argsort(order, kind='stable') for order, _ in lists]
        for sl in row_chunks(len(rows), 24):
            rr = rows[sl]
            pools = []
            for (order, fitted), rank, pos in zip(lists,ranks,positions):
                t = rank[pos[sl]]
                idx = t[:,None] + offsets[None,:]
                idx[:,6:] -= (~population[rr])[:,None]
                good = (idx >= 0) & (idx < len(fitted))
                pools.append(np.where(good, fitted[np.clip(idx,0,len(fitted)-1)], -1))
            pool = np.sort(np.concatenate(pools,axis=1),axis=1)
            bad = pool < 0
            bad[:,1:] |= pool[:,1:] == pool[:,:-1]
            dd = np.sum((z[np.maximum(pool,0)]-z[rr,None,:])**2,axis=2)
            dd[bad] = np.inf
            pick = np.lexsort((pool,dd),axis=1)[:,:6]
            jj = np.take_along_axis(pool,pick,axis=1)
            ds = np.take_along_axis(dd,pick,axis=1)
            adj[rr] = np.where(np.isfinite(ds),jj,-1)
            dist[rr] = np.sqrt(np.where(np.isfinite(ds),ds,0.))
    scale = dist.max(axis=1)
    scale[scale==0] = 1.
    w = np.zeros_like(dist)
    ee, im, changed = int(np.count_nonzero(adj >= 0)), 0, 0
    for sl in row_chunks(n,b):
        for k in range(6):
            rec = np.flatnonzero(adj[sl,k]>=0) + sl.start
            if not len(rec):
                continue
            don = adj[rec,k]
            diff = np.abs(u[rec] - u[don])
            delta, count = block_mean(diff)
            base = np.exp(-np.square(dist[rec,k]/scale[rec])) * np.where(
                count>0, np.maximum(0.,1.-.5*delta), 0.)
            has = patch[rec] & patch[don]
            image_gap = np.mean(np.abs(feats[rec]-feats[don]),axis=1,dtype=np.float64)
            ww = base * np.where(has,1.-.75*image_gap,1.)
            w[rec,k] = ww
            im += int(has.sum())
            changed += int(np.count_nonzero(w[rec,k] != base.astype(np.float32)))
    return adj, w, (im, ee, changed)


def spatial(u, graph, slabs):
    adj, w, _ = graph
    n,b = u.shape
    out = slabs.floats()
    targets = entries = changed = 0
    for sl in row_chunks(n,b):
        x = u[sl]
        own = np.isfinite(x)
        sw = np.zeros(x.shape, np.float64)
        sy = np.zeros_like(sw)
        for k in range(6):
            donor = u[np.maximum(0,adj[sl,k])]
            good = np.isfinite(donor) & own
            wt = w[sl,k,None] * good
            sw += wt
            sy += np.where(good,donor,0.) * wt
        cap = np.maximum(1.,sw)
        y = (x + sy/cap)/(1.+sw/cap)
        out[sl] = y
        targets += int(own.sum())
        entries += int(np.count_nonzero(sw>0))
        changed += int(np.count_nonzero(own & (out[sl]!=x)))
    return out, (entries, targets, changed)


def spot_features(u, rows, blocks, selected=None):
    if selected is None:
        cand = []
        for j,(_,bb) in enumerate(blocks):
            x,_ = block_mean(u[np.ix_(rows,bb)])
            good = np.isfinite(x)
            if good.any():
                variance = np.var(x[good]/2.) if good.sum()>=2 else 0.
                cand.append((-variance,int(bb[0]),j))
        selected = [j for _,_,j in sorted(cand)[:24]]
    x = np.empty((len(rows),len(selected)), np.float32)
    for col,j in enumerate(selected):
        vals,_ = block_mean(u[np.ix_(rows,blocks[j][1])])
        x[:,col] = vals/2.
    return x, selected


def center(features, xi):
    q = features.shape[1]
    count = np.zeros(q,np.int64)
    s = np.zeros(q,np.float64)
    for sl in row_chunks(len(xi),q,cap=1024):
        x = features[xi[sl]]
        good = np.isfinite(x)
        count += good.sum(axis=0)
        s += np.sum(x,axis=0,where=good,dtype=np.float64)
    return np.divide(s,count,out=np.zeros_like(s),where=count>0),count>0


def geo_center(rows, z, has, sid, ns):
    row = rows[has[rows]]
    ids = sid[row]
    n = np.bincount(ids,minlength=ns)
    cols = [np.bincount(ids,weights=z[row,k],minlength=ns) for k in (0,1)]
    return np.column_stack(cols)/np.maximum(n[:,None],1)


def molecular(x, c):
    delta = np.square(x-c)
    a,_ = block_mean(delta)
    return np.where(np.isfinite(a),a/4.,np.inf)


def loss(x, c, rows, gc, geo, route):
    m = molecular(x,c)
    if route == 'molecular' or route == 'interval':
        return m,m
    z,valid,_,sid = geo
    g = np.sum((z[rows]-gc[sid[rows]])**2,axis=1)/8.
    if route == 'coordinate':
        return np.where(np.isfinite(m),np.where(valid[rows],g,0.),np.inf),m
    return np.where(valid[rows],.75*m+.25*g,m),m


def lex_less(a,b):
    d = np.flatnonzero(a != b)
    return len(d)>0 and a[d[0]]<b[d[0]]


def fused_proposal(x, rows, bi, geo, route):
    n,kmax = len(rows),min(8,len(rows)//4)
    out = np.full(n,-1,np.int32)
    use = np.flatnonzero(np.isfinite(x).any(axis=1))
    z,has,secs,sid = geo
    ns = len(secs)
    best_key = (np.inf,0)
    attempts = surviving = 0
    if len(use)<4:
        return out, (0,0)
    for k in range(1,kmax+1):
        for first in (use[0], use[np.argmax(bi[rows[use]])]):
            attempts += 1
            if k>len(use):
                continue
            seeds = []
            near = np.full(n,np.inf)
            cc,gc = [],[]
            seed = int(first)
            for j in range(k):
                seeds.append(seed)
                c = np.nan_to_num(x[seed],nan=0.).astype(np.float64)
                g = geo_center(rows[np.array([seed])],z,has,sid,ns)
                cc.append(c)
                gc.append(g)
                for sl in row_chunks(n,x.shape[1],cap=1024):
                    l,_ = loss(x[sl],c,rows[sl],g,geo,route)
                    np.minimum(near[sl],l,out=near[sl])
                near[seeds] = -np.inf
                seed = int(use[np.argmax(near[use])])
            old = None
            realized = None
            rs = np.inf
            for _ in range(12):
                a = np.full(n,-1,np.int32)
                for sl in row_chunks(n,x.shape[1],cap=1024):
                    lbest = np.full(sl.stop-sl.start,np.inf)
                    lab = a[sl]
                    for j,(c,g) in enumerate(zip(cc,gc)):
                        l,_ = loss(x[sl],c,rows[sl],g,geo,route)
                        take = l < lbest
                        lbest[take],lab[take] = l[take],j
                members = [np.flatnonzero(a==j) for j in range(k)]
                if any(len(ii)==0 for ii in members):
                    realized = None
                    break
                cc = [center(x,ii)[0] for ii in members]
                gc = [geo_center(rows[ii],z,has,sid,ns) for ii in members]
                if min(map(len,members)) >= 4:
                    total = 0.
                    for j,ii in enumerate(members):
                        for sl in row_chunks(len(ii),x.shape[1],cap=1024):
                            pix = ii[sl]
                            total += loss(x[pix],cc[j],rows[pix],gc[j],geo,route)[0].sum()
                    score = total / len(use)
                    if score < rs or (score==rs and realized is not None and lex_less(a,realized)):
                        rs,realized = score,a.copy()
                if old is not None and np.array_equal(old,a):
                    break
                old = a
            if realized is not None:
                surviving += 1
                key = (rs+.015*(k-1),k)
                if key < best_key or (key==best_key and lex_less(realized,out)):
                    best_key,out = key,realized
    return out, (surviving,attempts)


def interval_proposal(u, rows, layout):
    out = np.full(len(rows),-1,np.int32)
    if len(rows)<4:
        return out,(0,0)
    groups = [np.arange(len(rows),dtype=np.intp)]
    cached = {}
    attempts = adopted = 0

    def best_split(loc):
        nonlocal attempts
        winner = None
        key = None
        if len(loc)<8:
            return None
        rr = rows[loc]
        for iw,bb in enumerate(layout.windows):
            mu, n = block_mean(u[np.ix_(rr,bb)])
            got = n>=max(2,len(bb)//2)
            found = np.flatnonzero(got)
            nn = len(found)
            if nn<8:
                continue
            order = found[np.lexsort((rr[found],mu[found]))]
            s = mu[order]
            gaps = np.flatnonzero(np.diff(s)>0)+1
            gaps = gaps[(gaps>=4)&(nn-gaps>=4)]
            if not len(gaps):
                continue
            cuts = sorted({int(gaps[np.argmin(np.abs(gaps-p*nn))]) for p in (.25,.5,.75)})
            for cut in cuts:
                attempts += 1
                # The two-child SSE reduction equals the between-child SSE.
                delta = s[:cut].mean()-s[cut:].mean()
                score = (cut*(nn-cut)/nn)*delta**2/(16.*len(loc))
                now = (-score,int(rr[0]),iw,cut)
                if score>.025 and (key is None or now<key):
                    threshold = .5*(s[cut-1]+s[cut])
                    lower = np.where(got,mu<=threshold,cut>=nn-cut)
                    winner = (now,loc[lower],loc[~lower])
                    key = now
        return winner

    while len(groups)<8:
        available = []
        for j,loc in enumerate(groups):
            token = int(loc[0])
            if token not in cached:
                cached[token] = best_split(loc)
            if cached[token] is not None:
                available.append((cached[token][0],j,cached[token]))
        if not available:
            break
        _,j,(_,left,right) = min(available,key=lambda a:a[0])
        cached.pop(int(groups[j][0]))
        groups[j:j+1] = [left,right]
        adopted += 1
    for j,ii in enumerate(sorted(groups,key=lambda a:a[0])):
        out[ii] = j
    return out,(adopted,attempts)


def bin_stats(r, rows):
    b = r.shape[1]
    n = np.zeros(b,np.int64)
    sy = np.zeros(b,np.float64)
    sy2 = np.zeros(b,np.float64)
    for sl in row_chunks(len(rows),b):
        v = r[rows[sl]].astype(np.float64)
        have = np.isfinite(v)
        n += have.sum(axis=0)
        sy += np.sum(v,where=have,axis=0)
        sy2 += np.sum(v*v,where=have,axis=0)
    mean = np.divide(sy,n,out=np.zeros_like(sy),where=n>0)
    var = np.maximum(0.,sy2-sy*mean)/np.maximum(1,n-1)
    return n,mean,var


def witness_windows(delta, count_ok, windows):
    ranked = []
    for j,bb in enumerate(windows):
        if not np.all(count_ok[bb]):
            continue
        ds = delta[bb]
        a = ds.mean()
        sign = 1 if a>=0 else -1
        same = sign*ds>0
        if abs(a)>=.12 and np.any(same[1:] & same[:-1]):
            ranked.append((-abs(a),j,sign))
    chosen = []
    occupied = set()
    for _,j,sign in sorted(ranked):
        bb = windows[j]
        if not occupied.intersection(bb):
            chosen.append((bb,sign))
            occupied.update(bb)
            if len(chosen)==3:
                break
    return chosen


def verification_bin(obs, gg, a):
    z = np.full(len(a),np.nan)
    if not len(gg):
        return z
    for sl in row_chunks(len(a),len(gg),cap=1024):
        ok = obs['count_mask'][sl,gg].all(axis=1) & (a[sl]>0)
        rr = np.flatnonzero(ok)+sl.start
        count = obs['counts'][np.ix_(rr,gg)].sum(axis=1,dtype=np.float64)
        z[rr] = np.clip(np.log2((count+.5)/(a[rr]*len(gg)+.5)),-4.,4.)
    return z


def stratum_stats(x, stratum, group, strata, k):
    have = np.isfinite(x)&(group>=0)
    vals = x[have]
    key = k*stratum[have]+group[have]
    n = np.bincount(key,minlength=strata*k).reshape(strata,k)
    s = np.bincount(key,weights=vals,minlength=strata*k).reshape(strata,k)
    ss = np.bincount(key,weights=vals**2,minlength=strata*k).reshape(strata,k)
    m = s/np.maximum(1,n)
    return n,m,np.maximum(0.,ss-s*m)/np.maximum(1,n-1)


def witness_contrast(stats, g, h, fallback):
    n,m,v = stats
    take = (n[:,g]>=3)&(n[:,h]>=3)
    if not take.any():
        return None
    n1,n2 = n[take,g].astype(float),n[take,h].astype(float)
    w = n1*n2/(n1+n2)
    w /= w.sum()
    effect = np.dot(w,m[take,g]-m[take,h])
    se = max(.05,np.sqrt(4.*np.dot(w*w,v[take,g]/n1+v[take,h]/n2)))
    return effect, se*(2. if fallback else 1.)


def verify(obs, layout, raw, proposal, donors, a, geo, population):
    members = [np.flatnonzero(proposal==g) for g in range(int(proposal.max(initial=-1))+1)]
    k = len(members)
    cards = {}
    stats = [bin_stats(raw,ii) for ii in members+[np.flatnonzero(donors)]]
    comparisons = [(g,k) for g in range(k) if donors.any()]
    comparisons += [(g,h) for g in range(k) for h in range(g+1,k)]
    demand = {}
    tests = 0
    for g,h in comparisons:
        ng,mg,_ = stats[g]
        nh,mh,_ = stats[h]
        cs = witness_windows(mg-mh,(ng>=2)&(nh>=2),layout.windows)
        cards[g,h] = cs
        for bb,sign in cs:
            tests += len(bb)
            for b in bb:
                demand.setdefault(int(b),[]).append((g,h))
    verified = {}
    bin_result = {}
    if not tests:
        return members,verified
    thresh = ndtri(1.-.05/tests)
    _,_,secs,sid = geo
    positive = (a>0)&population
    quart = np.quantile(np.log2(a[positive]),[.25,.5,.75])
    depth = np.searchsorted(quart,np.log2(a,where=a>0,out=np.full_like(a,-np.inf)),side='left')
    strata = 4*sid+depth
    labels = proposal.copy()
    labels[donors] = k
    labels[~population] = -1
    for b,pairs in sorted(demand.items()):
        xx = verification_bin(obs,layout.panels['V'][b],a)
        section_stats = stratum_stats(xx,strata,labels,4*len(secs),k+1)
        pooled = None
        for g,h in pairs:
            result = witness_contrast(section_stats,g,h,False)
            if result is None:
                if pooled is None:
                    pooled = stratum_stats(xx,depth,labels,4,k+1)
                result = witness_contrast(pooled,g,h,True)
            bin_result[g,h,b] = result
    for (g,h),cs in cards.items():
        yes = []
        for bb,sign in cs:
            strong = np.zeros(len(bb),bool)
            effects = []
            for j,b in enumerate(bb):
                result = bin_result[g,h,b]
                if result is None:
                    continue
                effect,se = result
                effect *= sign
                effects.append(effect)
                strong[j] = effect>=.15 and effect/se>thresh
            if effects and np.mean(effects)>=.15 and np.any(strong[1:]&strong[:-1]):
                yes.append((bb,sign))
        if yes:
            verified[g,h] = yes
    return members,verified


def confirm(proposal, members, checks, raw_features, rows):
    k = len(members)
    supported = [g for g in range(k) if (g,k) in checks]
    order = sorted(supported,key=lambda g:(-len(members[g]),int(members[g][0])))
    cn = [center(raw_features,np.flatnonzero(proposal[rows]==g)) for g in range(k)]

    def compatible(g,h):
        a,am = cn[g]
        b,bm = cn[h]
        both = am&bm
        return (min(g,h),max(g,h)) not in checks and both.sum()>=2 and np.mean(
            (a[both]-b[both])**2)/4.<=.025

    unions = []
    for g in order:
        for arr in unions:
            if all(compatible(g,h) for h in arr):
                arr.append(g)
                break
        else:
            unions.append([g])
    keep = []
    for arr in unions:
        if all((min(g,h),max(g,h)) in checks for earlier in keep for h in earlier for g in arr):
            keep.append(arr)
    keep.sort(key=lambda arr:min(members[g][0] for g in arr))
    confirmed = np.full_like(proposal,-1)
    for j,arr in enumerate(keep):
        for g in arr:
            confirmed[members[g]] = j
    return confirmed,keep,cn


def templates(x, rows, confirmed, geo):
    z,has,secs,sid = geo
    cs = []
    for g in range(int(confirmed.max(initial=-1))+1):
        ii = np.flatnonzero(confirmed[rows]==g)
        cs.append((center(x,ii)[0],geo_center(rows[ii],z,has,sid,len(secs))))
    return cs


def assign(x, rows, confirmed, geo, centroids, route):
    out = np.full(len(confirmed),-1,np.int32)
    if not centroids:
        return out
    for sl in row_chunks(len(rows),x.shape[1],cap=1024):
        xx,rr = x[sl],rows[sl]
        best = np.full(len(rr),np.inf)
        second = best.copy()
        mm = best.copy()
        win = np.full(len(rr),-1,np.int32)
        for g,(c,gc) in enumerate(centroids):
            ll,m = loss(xx,c,rr,gc,geo,route)
            take = ll<best
            second = np.where(take,best,np.minimum(second,ll))
            best[take],mm[take],win[take] = ll[take],m[take],g
        got = np.isfinite(best)
        gap = np.ones(len(rr))
        if len(centroids)>1:
            np.subtract(second,best,out=gap,where=got)
        base = molecular(xx,np.zeros(xx.shape[1]))
        improve = np.zeros(len(rr))
        np.subtract(base,mm,out=improve,where=got)
        mask = got & (gap>=.012) & (mm<=.20) & ((improve>=.015)|((confirmed[rr]==win)&(mm<=.05)))
        out[rr[mask]] = win[mask]
    return out


def relabel(labels):
    groups = [np.flatnonzero(labels==j) for j in np.unique(labels[labels>=0])]
    out = np.full_like(labels,-1)
    for j,ii in enumerate(sorted(groups,key=lambda a:a[0])):
        out[ii] = j
    return out


@dataclass
class Membership:
    cal: Calibration
    raw: np.ndarray
    proposal: np.ndarray
    confirmed: np.ndarray
    final: np.ndarray
    screen: np.ndarray
    graph: tuple
    audit: object


def membership(obs, layout, slabs, td, md, dgenes, population, options, trace=False):
    n = len(td)
    if options.partition_control:
        global _CONTROL_STAGES
        _CONTROL_STAGES = {}
        try:
            exact_labels, exact_donors = registered_membership(obs)
            archived = _CONTROL_STAGES
        finally:
            _CONTROL_STAGES = None
        # Positive-D correction is downstream only; registered labels never refit.
        donors = np.asarray(exact_donors,dtype=bool) & (td>0)
        if trace:
            diagnostic(9,int(donors.sum()),int(np.count_nonzero(exact_donors)),
                       int(np.count_nonzero(exact_donors & ~donors)))
    else:
        donors = choose_reference(obs,layout,dgenes,td,md,population,slabs)
    q,ng = rates(obs,dgenes,td,md,donors,population)
    raw,a = panel_bins(obs,layout.panels['D'],td,q,slabs)
    cal = Calibration(donors,q,ng)
    u = genomic(raw,layout,slabs)
    geo = coordinates(obs,td,population)
    f,patch = stain_features(obs,geo[2],options.image_mode)
    graph = neighbor_graph(u,geo,f,patch,population)
    if trace:
        diagnostic(0,int(patch.sum()),n,0)
        diagnostic(1,*graph[2])
    if options.partition_control:
        missing = np.full(n,-1,np.int32)
        p = archived.get('proposed',missing)
        c = archived.get('confirmed',missing)
        return Membership(cal,raw,p,c,np.asarray(exact_labels,dtype=np.int32),p>=0,graph,None)
    bi = burden(raw,layout)
    domain,cov = domain_coverage(raw,population)
    flat = (td>=200)&(5*cov>=4*domain)&(bi<=.08)
    screen = (td>0)&(cov>0)&~donors&~flat if domain else np.zeros(n,bool)
    train_rows = np.flatnonzero(screen & population)
    app_rows = np.flatnonzero(screen)
    alt = options.partition_alternative
    proto = 'interval' if alt else options.proposal_mode if options.proposal_mode!='full' else 'fused'
    smooth = not alt and proto!='molecular'
    if smooth:
        d,dcounts = spatial(u,graph,slabs)
        if trace:
            diagnostic(2,*dcounts)
    else:
        d = u
    feature_train,chosen = spot_features(d,train_rows,layout.blocks)
    if alt:
        local, counters = interval_proposal(u,train_rows,layout)
    else:
        local, counters = fused_proposal(feature_train,train_rows,bi,geo,proto)
    if trace:
        diagnostic(5 if alt else 4,*counters,0,threshold=.025 if alt else .015)
    proposal = np.full(n,-1,np.int32)
    proposal[train_rows] = local
    members,checks = verify(obs,layout,raw,proposal,donors,a,geo,population)
    if smooth:
        feature_raw,_ = spot_features(u,train_rows,layout.blocks,chosen)
    else:
        feature_raw = feature_train
    confirmed,unions,raw_centers = confirm(proposal,members,checks,feature_raw,train_rows)
    del feature_raw
    if trace:
        diagnostic(6,int(np.count_nonzero(confirmed>=0)),int(np.count_nonzero(proposal>=0)),
                   int(np.count_nonzero((confirmed<0)&(proposal>=0))))
    cs = templates(feature_train,train_rows,confirmed,geo)
    del feature_train
    xx,_ = spot_features(d,app_rows,layout.blocks,chosen)
    route = 'molecular' if alt or proto=='molecular' else 'fused'
    final = assign(xx,app_rows,confirmed,geo,cs,route)
    simple = None
    if route=='fused' and (trace or options.audit_heldout or options.fixed_profile_molecular):
        simple = assign(xx,app_rows,confirmed,geo,cs,'molecular')
        if trace:
            diagnostic(3,int(np.count_nonzero((simple>=0)|(final>=0))),len(app_rows),
                       int(np.count_nonzero(simple!=final)),threshold=.012)
    if trace:
        # Compare status and identity before renumbering; normal/screened-out rows cannot change.
        emitted = simple if options.fixed_profile_molecular and simple is not None else final
        diagnostic(7,int(np.count_nonzero(emitted>=0)),len(app_rows),
                   int(np.count_nonzero(emitted!=confirmed)))
    if options.fixed_profile_molecular and simple is not None:
        final_out = simple
    else:
        final_out = final
    details = None
    if options.audit_heldout and not trace and simple is not None:
        details = (a,unions,raw_centers,checks,simple,final)
    return Membership(cal,raw,proposal,confirmed,relabel(final_out),screen,graph,details)


def heldout_audit(obs, layout, slabs, td, md, genes, options):
    fold = np.zeros(len(td),bool)
    for ids in group_indices(obs['section_ids']):
        fold[ids[1::2]] = True
    # Audit outcome counters are aggregate only, reported separately from predictions.
    totals = dict(pairs=0,switches=0,wins=0,losses=0,ties=0,unavailable=0)
    for train in (fold,~fold):
        fit = membership(obs,layout,slabs,td,md,genes,train,options)
        if fit.audit is None:
            continue
        a,unions,centers,checks,simple,fused = fit.audit
        pair = None
        for j,aa in enumerate(unions):
            for k in range(j+1,len(unions)):
                bb = unions[k]
                # Estimate union raw D centers exactly by bin-observed member counts
                # through the individual closest confirmed constituent boundary.
                for g in aa:
                    for h in bb:
                        key = (min(g,h),max(g,h))
                        if key not in checks:
                            continue
                        x,xmask = centers[g]
                        y,ymask = centers[h]
                        have = xmask & ymask
                        if have.sum()<2:
                            continue
                        proposal = (float(np.mean((x[have]-y[have])**2)/4.),j,k,g,h)
                        if pair is None or proposal<pair:
                            pair = proposal
        if pair is None:
            continue
        totals['pairs'] += 1
        _,j,k,g,h = pair
        idx = np.flatnonzero(~train & (((simple==j)&(fused==k))|((simple==k)&(fused==j))))
        totals['switches'] += len(idx)
        sum_j = np.zeros(len(idx))
        sum_k = np.zeros(len(idx))
        scored = np.zeros(len(idx),np.int32)
        bins = sorted({int(b) for bb,_ in checks[min(g,h),max(g,h)] for b in bb})
        for b in bins:
            xx = verification_bin(obs,layout.panels['V'][b],a)
            l = xx[train&(fit.confirmed==j)]
            r = xx[train&(fit.confirmed==k)]
            l,r = l[np.isfinite(l)],r[np.isfinite(r)]
            if len(l)<1 or len(r)<1:
                continue
            v = xx[idx]
            have = np.isfinite(v)
            scored += have
            sum_j += np.where(have,(v-l.mean())**2,0.)
            sum_k += np.where(have,(v-r.mean())**2,0.)
        diff = np.where(fused[idx]==j,sum_k-sum_j,sum_j-sum_k)
        supported = scored>=2
        totals['unavailable'] += int(np.count_nonzero(~supported))
        totals['wins'] += int(np.count_nonzero(supported&(diff>0)))
        totals['losses'] += int(np.count_nonzero(supported&(diff<0)))
        totals['ties'] += int(np.count_nonzero(supported&(diff==0)))
        del fit
    print('[bioalgo-audit] '+json.dumps(totals,separators=(',',':')))


def cna_output(obs, layout, slabs, raw_n, graph, labels, tn):
    n,b = slabs.shape
    u = genomic(raw_n,layout,slabs)
    pred,stats = spatial(u,graph,slabs)
    del u
    mask = np.empty((n,b),bool)
    # Fill only V-only assayed bins from immediate D/P-panel-supported neighbors.
    for lo,genes in enumerate(layout.panels['V']):
        if not len(genes):
            continue
        nei = np.array([j for j in (layout.left[lo],layout.right[lo]) if j>=0],dtype=np.intp)
        if not len(nei):
            continue
        for sl in row_chunks(n,len(genes),cap=1024):
            rows = np.flatnonzero((tn[sl]>0) & ~np.isfinite(raw_n[sl,lo]) &
                                  obs['count_mask'][sl,genes].any(axis=1))+sl.start
            if not len(rows):
                continue
            vals = pred[np.ix_(rows,nei)]
            vals[~np.isfinite(raw_n[np.ix_(rows,nei)])] = np.nan
            mu,nn = block_mean(vals)
            pred[rows[nn>0],lo] = mu[nn>0]
    selected = eligible = changed = 0
    for label in np.unique(labels[labels>=0]):
        rows = np.flatnonzero(labels==label)
        nmem,mu,_ = bin_stats(raw_n, rows)
        for sl in row_chunks(len(rows),b):
            idx = rows[sl]
            available = np.isfinite(raw_n[idx])
            pull = available & (nmem>=4)
            x = pred[idx]
            y = np.where(pull,.80*x+.20*mu,x).astype(np.float32)
            eligible += int(available.sum())
            selected += int(pull.sum())
            changed += int(np.count_nonzero(pull & (x!=y)))
            pred[idx] = y
    for sl in row_chunks(n,b):
        mask[sl] = np.isfinite(pred[sl])
        np.copyto(pred[sl],0.,where=~mask[sl])
    diagnostic(8,*stats)
    diagnostic(10,selected,eligible,changed,threshold=.20)
    return pred,mask


def history_segments(layout, member_n, member_d, donor_n):
    nn,yn,vn = member_n
    nd,yd,_ = member_d
    usable = (nn>=4)&(nd>=4)&(donor_n>=2)
    current = []
    last = -1
    seg = []

    def flush():
        if current:
            bb = np.asarray(current,dtype=np.intp)
            seg.append((last,yn[bb].mean(),max(.12,np.sqrt(np.mean(vn[bb]/nn[bb])))))

    for ci,block in layout.blocks:
        bb = block[usable[block]]
        if len(bb)<2:
            flush()
            current = []
            last = -1
            continue
        if current and ci==last and abs(yd[current].mean()-yd[bb].mean())<=.12:
            current.extend(bb.tolist())
        else:
            flush()
            current = bb.tolist()
            last = ci
    flush()
    return seg


def model_history(seg):
    if len(seg)<4 or len({ci for ci,_,_ in seg})<2:
        return np.nan
    aa,bb,oo = np.meshgrid((.35,.55,.75,1.),(.75,1.,1.25),np.arange(-20,21)/10.,indexing='ij')
    a,b,o = aa.ravel(),bb.ravel(),oo.ravel()
    c = np.arange(1,11)
    mu = np.clip(o[:,None] + b[:,None]*np.log2(1.-a[:,None]+a[:,None]*c/2.),-2.,2.)
    tau = np.array([.70,1.20,.95])
    costs = np.abs(np.array([2,4])[:,None]-c)
    lp = -costs[None,:,:]/tau[:,None,None]
    lp -= logsumexp(lp,axis=2,keepdims=True)
    grid = np.zeros((3,2,len(a)),np.float64)
    nearest = np.zeros(len(a),np.float64)
    pure = mu[a==1.]
    alias_obj = np.zeros((2,len(pure)),np.float64)
    for _,y,s in seg:
        sq = (y-mu)**2
        nearest += sq.min(axis=1)
        log_y = -.5*sq/(s*s)-math.log(s*math.sqrt(2.*math.pi))
        grid += logsumexp(log_y[None,None,:,:] + lp[:,:,None,:],axis=3)
        alias_obj += np.min((y-pure[None,:,:])**2/(s*s)+2.*costs[:,None,:],axis=2)
    if np.sqrt(nearest.min()/len(seg))>.30:
        return np.nan
    # The nearest-state fit guard does not depend on tau or history root.
    index = np.argmin(alias_obj,axis=1)
    estimated = pure[index]
    means_distance = e0 = e1 = 0.
    for _,y,s in seg:
        score = (y-estimated)**2/(s*s)+2.*costs
        fits = estimated[np.arange(2),np.argmin(score,axis=1)]
        means_distance += (fits[0]-fits[1])**2
        e0 += (fits[0]-y)**2
        e1 += (fits[1]-y)**2
    if (np.sqrt(means_distance/len(seg))<=.08 and max(np.sqrt(e0/len(seg)),np.sqrt(e1/len(seg)))<=.20
            and abs(alias_obj[0,index[0]]-alias_obj[1,index[1]])<=2.):
        return .5
    loge = logsumexp(grid,axis=2)-math.log(len(a))
    bf = loge[:,1]-loge[:,0]
    sens = expit(bf[:2,None]+np.log(np.array([.5,2.]))[None,:])
    nominal = expit(bf[2])
    if (np.all(sens<.35) and nominal<.35) or (np.all(sens>.65) and nominal>.65):
        return nominal
    return .5


def history_output(layout, labels, donor, raw_d, raw_n):
    ids = np.unique(labels[labels>=0]).astype(np.int32,copy=False)
    scores = np.full(len(ids),np.nan,np.float32)
    if donor.any() and len(ids):
        donor_n = bin_stats(raw_n,np.flatnonzero(donor))[0]
        for j,g in enumerate(ids):
            rows = np.flatnonzero(labels==g)
            seg = history_segments(layout,bin_stats(raw_n,rows),bin_stats(raw_d,rows),donor_n)
            scores[j] = model_history(seg)
    return ids,scores


def load_inputs(path):
    required = ('counts','count_mask','chromosomes','starts','ends','gene_ids','gene_to_bin',
                'bin_ids','bin_chromosomes','spot_ids','section_ids','reference_mask','coordinates')
    with np.load(path,allow_pickle=False) as ar:
        obs = {name:ar[name] for name in required}
        obs['count_mask'] = obs['count_mask'].astype(bool,copy=False)
        obs['reference_mask'] = obs['reference_mask'].astype(bool,copy=False)
        obs['spatial_valid_mask'] = (ar['spatial_valid_mask'].astype(bool,copy=False) if 'spatial_valid_mask' in ar
                                     else np.isfinite(obs['coordinates']).all(axis=1))
        obs['image_available'] = bool(ar['image_available']) if 'image_available' in ar else False
        if obs['image_available']:
            for name in ('image_rgb','image_coordinates','image_mask'):
                obs[name] = ar[name]
    return obs


_trace_registered_membership = report_membership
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

# Bind tracing after the registered source defines its default no-op hook.
report_membership = _trace_registered_membership
_CONTROL_PUBLIC_REFERENCE = None


def registered_membership(obs):
    global _CONTROL_PUBLIC_REFERENCE
    labels, public_reference = partition(obs)
    _CONTROL_PUBLIC_REFERENCE = np.array(public_reference, dtype=bool, copy=True)
    return labels, public_reference


def run(options):
    global _CONTROL_PUBLIC_REFERENCE
    _CONTROL_PUBLIC_REFERENCE = None
    obs = load_inputs(options.input)
    layout = Layout(obs)
    shape = (len(obs['spot_ids']),layout.b)
    genes = join_genes(layout.panels['D'])
    td,md = panel_totals(obs,genes)
    with tempfile.TemporaryDirectory(prefix='interval-slabs-') as tmp:
        slabs = Slabs(tmp,shape)
        if options.audit_heldout:
            heldout_audit(obs,layout,slabs,td,md,genes,options)
        fit = membership(obs,layout,slabs,td,md,genes,np.ones(shape[0],bool),options,trace=True)
        if obs['reference_mask'].any() and shape[0]<=1024:
            for name, labels in (('screen',fit.screen),('proposed',fit.proposal),('confirmed',fit.confirmed)):
                print('[bioalgo-partition] '+json.dumps(dict(stage=name,labels=labels.astype(np.int32).tolist()),
                                                        separators=(',',':')))
        public_reference = fit.cal.donors
        if options.partition_control:
            if _CONTROL_PUBLIC_REFERENCE is None:
                raise RuntimeError('registered partition was not called')
            public_reference = _CONTROL_PUBLIC_REFERENCE
        ngenes = join_genes(layout.panels['N'])
        tn,mn = panel_totals(obs,ngenes)
        fit.cal.q_n,fit.cal.n_n = rates(obs,ngenes,tn,mn,fit.cal.donors,np.ones(shape[0],bool))
        rn,_ = panel_bins(obs,layout.panels['N'],tn,fit.cal.q_n,slabs)
        ids,wgd = history_output(layout,fit.final,fit.cal.donors,fit.raw,rn)
        del fit.raw
        pred,call = cna_output(obs,layout,slabs,rn,fit.graph,fit.final,tn)
        # Writing to an open file keeps the exact output path without an implicit suffix.
        with open(options.output,'wb') as output:
            np.savez_compressed(output,relative_cna=pred,callable_mask=call,clone_labels=fit.final,
                                wgd_clone_ids=ids,wgd_score=wgd,normal_reference_mask=public_reference)


def main():
    cli = argparse.ArgumentParser(description='Masked relative CNA and observation-selected subclones')
    cli.add_argument('--input',required=True)
    cli.add_argument('--output',required=True)
    arms = cli.add_mutually_exclusive_group()
    arms.add_argument('--partition-alternative',action='store_true',help='global discovery interval-split')
    arms.add_argument('--partition-control','--registered-partition',action='store_true',help='registered source memberships')
    cli.add_argument('--image-mode',choices=('stain','off','rgb','permuted'),default='stain')
    cli.add_argument('--proposal-mode',choices=('full','molecular','coordinate'),default='full')
    cli.add_argument('--fixed-profile-molecular',action='store_true')
    cli.add_argument('--audit-heldout',action='store_true')
    options = cli.parse_args()
    if options.partition_control or options.partition_alternative:
        if options.fixed_profile_molecular or options.audit_heldout or options.proposal_mode!='full':
            cli.error('frozen-profile, proposal, and audit switches are fused-route diagnostics')
    elif options.proposal_mode!='full' and (options.fixed_profile_molecular or options.audit_heldout):
        cli.error('fixed-profile and held-out comparisons require full fused proposal')
    run(options)


if __name__ == '__main__':
    main()
