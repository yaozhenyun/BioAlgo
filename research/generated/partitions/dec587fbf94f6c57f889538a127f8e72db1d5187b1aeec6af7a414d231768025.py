import numpy as np
from scipy import sparse
from sklearn.cluster import AgglomerativeClustering
from sklearn.neighbors import NearestNeighbors

MEMBERSHIP_POLICY = 'joint_affinity'


def report_membership(name, labels):
    pass


def report_fitted_reference(mask):
    pass


def _mean(a, axis=0):
    ok = np.isfinite(a)
    n = ok.sum(axis=axis)
    return np.divide(np.where(ok, a, 0).sum(axis=axis, dtype=float), n,
                     out=np.full(n.shape, np.nan), where=n > 0)


def _center(a):
    a = a.copy()
    for row in a.reshape(-1, a.shape[-1]):
        ok = np.isfinite(row)
        if ok.any():
            row[ok] -= np.median(row[ok])
    return a


def _neighbors(ch):
    left = np.full(len(ch), -1, int)
    right = left.copy()
    for c in np.unique(ch):
        j = np.flatnonzero(ch == c)
        left[j[1:]], right[j[:-1]] = j[:-1], j[1:]
    return left, right


def _smooth(a, lr):
    ok = np.isfinite(a)
    x = 2. * np.where(ok, a, 0.)
    w = 2. * ok.astype(float)
    for j in lr:
        k = j >= 0
        x[..., k] += np.where(ok[..., j[k]], a[..., j[k]], 0.)
        w[..., k] += ok[..., j[k]]
    return np.divide(x, w, out=np.full_like(x, np.nan), where=w > 0)


def _rna(obs, p):
    x = np.asarray(obs['counts'], dtype=np.float32)
    m = np.asarray(obs['count_mask'], bool) & np.isfinite(x) & (x >= 0)
    gb = np.asarray(obs['gene_to_bin'], int)
    mapped = (gb >= 0) & (gb < p)
    x = np.where(m, x, 0.)
    depth = x.sum(axis=1, dtype=float)
    use = (depth > 0) & (m[:, mapped].sum(axis=1) >= max(3, int(.15 * mapped.sum())))
    y = np.full((len(x), 2, p), np.nan, np.float32)
    if not use.any():
        return y, use
    abundance = x[use].sum(axis=0, dtype=float) / np.maximum(1, m[use].sum(axis=0))
    lib = depth / np.maximum(m @ abundance, 1.e-8)
    scale = np.clip(np.median(lib[use]) / np.maximum(lib, 1.e-8), .05, 20.)
    order = np.flatnonzero(mapped)
    order = order[np.argsort(gb[order], kind='stable')]
    single = 0
    for jj in np.split(order, np.flatnonzero(np.diff(gb[order])) + 1):
        if len(jj) == 1:
            ff = np.array([single % 2])
            single += 1
        else:
            ff = np.arange(len(jj)) % 2
        for f in (0, 1):
            j = jj[ff == f]
            if not len(j):
                continue
            z = np.log1p(x[:, j] * scale[:, None])
            z[~m[:, j] | ~use[:, None]] = np.nan
            y[:, f, gb[j[0]]] = _mean(z - _mean(z), axis=1)
    return y, use


def _block(a, floor):
    r = np.where(np.isfinite(a), a - np.nan_to_num(_mean(a)), 0.)
    v = np.mean(r * r, axis=0)
    # Unit average column variance is not enough: divide squared distance
    # by the number of active columns, independently in every block.
    return r / np.sqrt(np.maximum(v, floor * floor)) / np.sqrt(max(1, np.count_nonzero(v > 1.e-9)))


def _cut(y, xy, lr):
    n = len(y)
    minimum = max(4, int(np.ceil(.40 * np.sqrt(n))))
    if n < 2 * minimum:
        return np.zeros(n, int)
    a = y[:, 0, :]
    graph = None
    if xy is not None:
        k = min(n - 1, max(4, min(15, int(np.sqrt(n)))))
        d, j = NearestNeighbors(n_neighbors=k + 1).fit(xy).kneighbors(xy)
        w = np.exp(-2. * (d / np.maximum(d[:, -1:], 1.e-10)) ** 2)
        g = sparse.csr_matrix((w.ravel(), (np.repeat(np.arange(n), k + 1), j.ravel())), shape=(n, n))
        g = g.maximum(g.T) + sparse.eye(n)
        g = sparse.diags(1. / np.asarray(g.sum(axis=1)).ravel()) @ g
        v, o = g @ np.nan_to_num(a), g @ np.isfinite(a).astype(float)
        near = np.divide(v, o, out=np.full_like(v, np.nan), where=o > 0)
        v, o = g @ (g @ v), g @ (g @ o)
        far = np.divide(v, o, out=np.full_like(v, np.nan), where=o > 0)
        # Search connectivity only. These edges do not enter RNA denoising.
        j = np.lexsort((xy[:, 1], xy[:, 0]))
        chain = sparse.csr_matrix((np.ones(n - 1), (j[:-1], j[1:])), shape=(n, n))
        graph = (g + g.T + chain + chain.T).tocsr()
    else:
        near = far = a
    b = _block(_smooth(near, lr), .095)
    c = _block(_smooth(_smooth(far, lr), lr), .095)
    if not (np.any(b) or np.any(c)):
        return np.zeros(n, int)
    # Ward operates on the sum of these explicitly weighted squared distances.
    if xy is not None:
        q = _block(xy - np.median(xy, axis=0), 1.e-12)
        f = np.column_stack((np.sqrt(.17) * q, np.sqrt(.58) * b, np.sqrt(.25) * c))
        high = near - far
    else:
        f = np.column_stack((np.sqrt(.69) * b, np.sqrt(.31) * c))
        high = a - _smooth(a, lr)
    rough = np.mean(np.minimum(np.nan_to_num(high / .13) ** 2, 4.))
    f -= f.mean(axis=0)
    baseline = float(np.sum(f * f))
    fee = .023 * baseline + np.log1p(n) * (.065 + .42 * rough)
    # Nonnegative within-population SSE bounds the total improvement over
    # one population by baseline. A cut pays at least one additional fee.
    if baseline <= fee + 1.e-10:
        return np.zeros(n, int)
    tree = AgglomerativeClustering(n_clusters=None, distance_threshold=0., linkage='ward', connectivity=graph).fit(f).children_
    mass = np.ones(2 * n - 1, int)
    mu = np.zeros((2 * n - 1, f.shape[1]))
    mu[:n] = f
    sse = np.zeros(2 * n - 1)
    obj = np.full(2 * n - 1, np.inf)
    split = np.zeros(2 * n - 1, bool)
    for t, (i, j) in enumerate(tree, n):
        m, k = mass[i], mass[j]
        mass[t] = m + k
        mu[t] = (m * mu[i] + k * mu[j]) / (m + k)
        delta = mu[i] - mu[j]
        sse[t] = sse[i] + sse[j] + m * k / (m + k) * np.dot(delta, delta)
        if mass[t] >= minimum:
            obj[t] = sse[t] + fee
            alt = obj[i] + obj[j]
            if sse[t] > fee and alt < obj[t] - 1.e-10:
                obj[t] = alt
                split[t] = True
    out = np.empty(n, int)
    todo = [(2 * n - 2, -1)]
    label = 0
    while todo:
        t, k = todo.pop()
        if t < n:
            out[t] = k
        else:
            if not split[t] and k < 0:
                k = label
                label += 1
            i, j = tree[t - n]
            todo.extend(((int(i), k), (int(j), k)))
    return out


def _profile(y, ids):
    x = y[ids]
    ok = np.isfinite(x)
    n = ok.sum(axis=0).astype(float)
    mu = _mean(x)
    var = np.where(ok, (x - mu) ** 2, 0.).sum(axis=0) / np.maximum(n, 1.)
    ne = n / (1. + .095 * np.maximum(n - 1., 0.) ** .68)
    se = np.sqrt(np.maximum(var, .13 ** 2) / np.maximum(ne, 1.) + .024 ** 2)
    se[n == 0] = np.nan
    return mu, se


def _align(y, sec, use, donor, lr):
    out = y.copy()
    glob = _mean(y[use])
    anchor = np.flatnonzero(donor & use)
    ref = _profile(y, anchor)[0] if len(anchor) else None
    for s in np.unique(sec[use]):
        ids = np.flatnonzero(use & (sec == s))
        dm = ids[donor[ids]]
        delta = _center(_mean(y[ids]) - glob)
        high = delta - _smooth(_smooth(delta, lr), lr)
        shift = .40 * np.clip(np.nan_to_num(high), -.16, .16) * len(ids) / (len(ids) + 16.)
        if 2 <= len(dm) < len(anchor):
            mu, se = _profile(y, dm)
            diff = _center(mu - ref)
            shrink = .11 ** 2 / (.11 ** 2 + se ** 2)
            shift = np.where(np.isfinite(diff), np.nan_to_num(shrink * np.clip(diff, -.40, .40)), shift)
        out[ids] -= shift
    return out


def _evidence(a, b, ch, lr, keep=None):
    raw = a[0] - b[0]
    err = np.hypot(a[1], b[1])
    if keep is not None:
        raw[:, ~keep] = np.nan
        err[:, ~keep] = np.nan
    raw = _center(raw)
    d, e = _smooth(raw, lr), _smooth(err, lr)
    # Smoothing overlapping windows must not artificially shrink errors.
    ok = np.isfinite(d).all(axis=0) & np.isfinite(e).all(axis=0)
    sign = np.sign(d[0])
    same = ok & (sign == np.sign(d[1]))
    amp = np.where(same, np.min(np.abs(d), axis=0), 0.)
    z = np.where(same, np.min(np.abs(d) / np.maximum(e, .036), axis=0), 0.)
    active = ok & (amp >= .077) & (z >= 1.25)
    by = {}
    for c in np.unique(ch[active]):
        ix = np.flatnonzero(ch == c)
        hits = np.flatnonzero(active[ix])
        br = (np.diff(hits) > 1) | (sign[ix[hits[1:]]] != sign[ix[hits[:-1]]])
        val = 0.
        for sl in np.split(hits, np.flatnonzero(br) + 1):
            run = ix[sl]
            rr = raw[:, run] * sign[run]
            nr = int(np.min(np.sum(np.isfinite(rr) & (rr > .045), axis=1)))
            zz, aa = float(np.median(z[run])), float(np.median(amp[run]))
            if nr < min(2, len(run)) or (len(run) == 1 and (zz < 2.25 or aa < .115)):
                continue
            val += min(zz, 4.5) * min(1.65, .62 + .27 * nr) * min(1., aa / .11)
        if val > 0.:
            by[c] = min(val, 7.)
    j = np.flatnonzero(ok)
    if len(j) >= min(len(ch), max(3, int(np.ceil(.30 * len(ch))))) and len(j):
        k = max(1, int(np.ceil(.23 * len(j))))
        top = j[np.argsort(np.abs(d[0, j]))[-k:]]
        gap = float(np.mean(np.minimum(amp[top], .45)))
        peak = float(np.mean(np.sort(amp[j])[-k:]))
        u, v = d[:, j]
        sq = .65 * np.maximum(u * v, 0.) + .35 * (u * u + v * v) / 2.
        dist = float(np.sqrt(np.mean(sq + .24 * np.mean(e[:, j] ** 2, axis=0))))
    else:
        gap, peak, dist = 0., np.inf, np.inf
    sig = np.where(same & (amp >= .041), np.nan_to_num(sign) * np.minimum(amp, .32), 0.)
    return dict(score=float(sum(by.values())), by=by, gap=gap, peak=peak,
                dist=dist, sig=sig, d=d, ok=ok)


def _cos(u, v):
    norm = np.linalg.norm(u) * np.linalg.norm(v)
    return float(np.dot(u, v) / norm) if norm > 1.e-12 else 0.


def _near(e):
    # Operational equivalence to the reference, not failure to attain a p-value.
    return e['dist'] < .085 and e['peak'] < .080 and e['gap'] < .060 and e['score'] < 1.45


def _graph(profiles, sections, donor_ev, ch, lr):
    n = len(profiles)
    affinity = np.full((n, n), -1.)
    veto = np.eye(n, dtype=bool)
    tight = np.full((n, n), -1.)
    normal_eq = np.full((n, n), -1.)
    for i in range(n):
        for j in range(i):
            e = _evidence(profiles[i], profiles[j], ch, lr)
            d, h = e['dist'], e['peak']
            if not np.isfinite(d):
                veto[i, j] = veto[j, i] = True
                continue
            same = sections[i] == sections[j]
            bad = (d > .181 or h > .158 or e['gap'] > .129 or
                   (e['score'] >= 3.0 and e['gap'] >= .079) or e['score'] >= 5.5)
            if donor_ev is not None:
                a, b = donor_ev[i], donor_ev[j]
                bad |= (_near(a) and b['score'] >= 3.1 and b['gap'] >= .090)
                bad |= (_near(b) and a['score'] >= 3.1 and a['gap'] >= .090)
            veto[i, j] = veto[j, i] = bad
            val = 1. - .70 * d / .132 - .30 * h / .119 - (.115 if same else .035)
            affinity[i, j] = affinity[j, i] = val
            if not bad and d < (.100 if same else .118) and h < (.091 if same else .105):
                tight[i, j] = tight[j, i] = val
            if not bad and _near(e):
                normal_eq[i, j] = normal_eq[j, i] = 1. - d / .10
    return affinity, veto, tight, normal_eq


def _margin(tight, sections):
    # Assess competitors against an unchanged matrix; the result does not
    # depend on the order in which ambiguous edges are visited.
    out = tight.copy()
    for i, j in zip(*np.where(np.tril(tight > 0., -1))):
        if sections[i] == sections[j]:
            continue
        for a, b in ((i, j), (j, i)):
            alt = (sections == sections[b]) & (np.arange(len(sections)) != b)
            if np.any(alt & (tight[a] >= tight[a, b] - .13) & (tight[b] <= 0.)):
                out[i, j] = out[j, i] = -1.
    return out


def _join(ids, affinity, veto, complete=False):
    # Agglomerate by the signed between-group gain, not single-link reachability.
    # A soft negative edge costs gain; a contradictory segment forbids a join.
    groups = [[int(j)] for j in ids]
    if len(groups) < 2:
        return groups
    ix = np.asarray(ids, int)
    gain = affinity[np.ix_(ix, ix)].copy()
    bad = veto[np.ix_(ix, ix)].copy()
    if complete:
        bad |= gain <= 0.
    gain[bad] = -np.inf
    while len(groups) > 1:
        i, j = np.unravel_index(np.argmax(gain), gain.shape)
        if gain[i, j] <= .025:
            break
        m, n = len(groups[i]), len(groups[j])
        row = (m * gain[i] + n * gain[j]) / (m + n)
        row[i] = row[j] = -np.inf
        gain[i] = row
        gain[:, i] = row
        groups[i].extend(groups[j])
        del groups[j]
        sel = np.arange(len(gain)) != j
        gain = gain[np.ix_(sel, sel)]
    return groups


def _outside(ev, p, ref, ch, lr):
    if len(ev['by']) < 2 or ev['score'] < 3.85:
        return 0., None
    lead = max(ev['by'], key=ev['by'].get)
    # Remove the locus before centering, not just from the final score:
    # a large offset must not manufacture opposite effects elsewhere.
    reduced = _evidence(p, ref, ch, lr, ch != lead)
    return reduced['score'], lead


def _innovation(e, f):
    # Orientation evidence from multiple profiles should not simply count
    # replicas or changes in the amplitude of one discovery-fold pattern.
    use = e['ok'] & f['ok'] & ((e['sig'] != 0.) | (f['sig'] != 0.))
    if use.sum() < 3:
        return 0.
    a, b = e['d'][:, use], f['d'][:, use]
    def residual(x, y):
        alpha = max(0., np.dot(x[0], y[0]) / max(1.e-8, np.dot(x[0], x[0])))
        r = y - alpha * x
        v = np.where(r[0] * r[1] > 0., np.minimum(np.abs(r[0]), np.abs(r[1])), 0.)
        k = max(2, int(np.ceil(.35 * len(v))))
        return float(np.mean(np.sort(v)[-k:]))
    return min(residual(a, b), residual(b, a))


def _world(y, pieces, profiles, links, ref, origin, ch, lr, atom=None):
    excluded = set(origin)
    nodes = [[j for j in g if j not in excluded] for g in links]
    nodes = [g for g in nodes if g]
    owner = np.full(len(pieces), -1, int)
    gp = []
    for k, g in enumerate(nodes):
        owner[g] = k
        gp.append(profiles[g[0]] if len(g) == 1 else _profile(y, np.concatenate([pieces[j] for j in g])))
    ev = [_evidence(p, ref, ch, lr) for p in gp]
    weak = [k for k, e in enumerate(ev) if e['score'] >= .95 and e['gap'] >= .051]
    neighborhoods = {tuple([k]) for k in range(len(nodes))}
    for k in weak:
        g = [k]
        others = sorted(((_cos(ev[k]['sig'], ev[j]['sig']), j) for j in weak if j != k), reverse=True)
        for sim, j in others:
            if sim >= .48 and all(_cos(ev[i]['sig'], ev[j]['sig']) >= .32 for i in g):
                g.append(j)
        neighborhoods.add(tuple(sorted(g)))
    accepted = []
    backed = set()
    best = 0.
    for g in sorted(neighborhoods):
        if len(g) == 1:
            p, e = gp[g[0]], ev[g[0]]
        else:
            p = _profile(y, np.concatenate([pieces[j] for k in g for j in nodes[k]]))
            e = _evidence(p, ref, ch, lr)
        off, lead = _outside(e, p, ref, ch, lr)
        best = max(best, .22 * min(e['score'], 8.) + .20 * min(off, 4.))
        if off < 1.40 or e['score'] < (4.15 if len(g) == 1 else 4.45):
            continue
        accepted.append(e)
        backed.update(g)
        # Give diffuse, shared direction more credit when the agreeing
        # regions also have reproducible departures from that direction.
        peers = [j for j in weak if _cos(e['sig'], ev[j]['sig']) >= .50]
        innovations = 0.
        concord = 0.
        offmask = ch != lead
        for a, i in enumerate(peers):
            for j in peers[:a]:
                co = _cos(ev[i]['sig'][offmask], ev[j]['sig'][offmask])
                if co > .24:
                    concord = max(concord, co)
                    innovations = max(innovations, min(1., _innovation(ev[i], ev[j]) / .085) * co)
        opposed = max((min(1., a['score'] / 5.) for a in ev if _cos(a['sig'], e['sig']) < -.40), default=0.)
        rank = (2.8 + .20 * min(e['score'], 11.) + .36 * min(off, 5.) +
                .65 * concord + 2.5 * innovations - .85 * opposed)
        best = max(best, rank)
    yes = np.zeros(len(pieces), bool)
    if not accepted:
        return best, yes, False
    if atom is None:
        atom = [_evidence(p, ref, ch, lr) for p in profiles]
    for j, a in enumerate(atom):
        k = owner[j]
        if k < 0 or _near(a):
            continue
        aligned = max(_cos(a['sig'], t['sig']) for t in accepted)
        direct = a['score'] >= 2.20 and a['gap'] >= .077
        coherent = a['gap'] >= .055 and a['score'] >= .95 and (k in backed or aligned >= .46)
        if direct or coherent:
            yes[j] = True
            continue
        peers = [i for i in nodes[k] if i != j]
        if k in backed and peers and a['gap'] >= .039:
            # Test membership against a prototype that did not use this piece.
            # Evaluate the preference on the gene fold absent from the cut.
            other = _profile(y, np.concatenate([pieces[i] for i in peers]))
            b = _evidence(profiles[j], other, ch, lr)
            good = a['ok'] & b['ok']
            if good.sum() >= 3 and b['dist'] < .119:
                r = np.mean(np.minimum(a['d'][1, good] ** 2, .30 ** 2))
                q = np.mean(np.minimum(b['d'][1, good] ** 2, .30 ** 2))
                yes[j] = r - q >= .0017
    return best, yes, True


def partition(obs):
    n = len(obs['spot_ids'])
    supplied = np.asarray(obs['reference_mask'], bool).copy()
    public = supplied.copy()
    fitted = np.zeros(n, bool)
    proposed = np.full(n, -1, int)
    confirmed = np.full(n, -1, int)
    ch = np.asarray(obs['bin_chromosomes'])
    y, use = _rna(obs, len(ch))
    if not len(ch) or not use.any():
        report_membership('proposed', proposed.copy())
        report_membership('linked', proposed.copy())
        report_fitted_reference(fitted.copy())
        report_membership('confirmed', confirmed.copy())
        return confirmed, public
    lr = _neighbors(ch)
    sec = np.unique(np.asarray(obs['section_ids']), return_inverse=True)[1]
    y = _align(y, sec, use, supplied, lr)
    xy = np.asarray(obs['coordinates'], float)
    spatial = np.asarray(obs['spatial_valid_mask'], bool) & np.isfinite(xy).all(axis=1)
    pieces, sections = [], []
    for s in np.unique(sec):
        ids = np.flatnonzero(use & ~supplied & (sec == s))
        valid, missing = ids[spatial[ids]], ids[~spatial[ids]]
        batches = [(valid, xy[valid]), (missing, None)] if len(valid) >= 4 else [(ids, None)]
        for j, coords in batches:
            if len(j) < 4:
                continue
            g = _cut(y[j], coords, lr)
            for k in np.unique(g):
                ix = j[g == k]
                proposed[ix] = len(pieces)
                pieces.append(ix)
                sections.append(s)
    report_membership('proposed', proposed.copy())
    profiles = [_profile(y, j) for j in pieces]
    sections = np.asarray(sections)
    ref_ids = np.flatnonzero(use & supplied)
    donor = _profile(y, ref_ids) if len(ref_ids) else None
    if donor is not None:
        fitted[ref_ids] = True
    donor_ev = [_evidence(p, donor, ch, lr) for p in profiles] if donor is not None else None
    a, veto, tight, normal_eq = _graph(profiles, sections, donor_ev, ch, lr)
    strict = MEMBERSHIP_POLICY == 'complete_affinity'
    a_use = _margin(tight, sections) if strict else a
    all_nodes = np.arange(len(pieces))
    links = _join(all_nodes, a_use, veto, strict)
    linked = np.full(n, -1, int)
    for k, g in enumerate(links):
        for j in g:
            linked[pieces[j]] = k
    report_membership('linked', linked.copy())
    yes = np.zeros(len(pieces), bool)
    public_candidate = None
    if links and donor is not None:
        _, yes, _ = _world(y, pieces, profiles, links, donor, (), ch, lr, donor_ev)
    elif links and not supplied.any():
        # Reference hypotheses use tighter equivalence than identity linkage.
        # No hypothesis is a mixture of mutually distinguishable pieces.
        worlds = []
        for g in _join(all_nodes, normal_eq, veto, True):
            support = np.concatenate([pieces[j] for j in g])
            p = _profile(y, support)
            rank, vote, gate = _world(y, pieces, profiles, links, p, g, ch, lr)
            worlds.append((rank, vote, gate, support, p))
        worlds.sort(key=lambda z: -z[0])
        top = worlds[0][0]
        if worlds[0][2]:
            plausible = []
            for h in worlds:
                # Do not count a different fit of an equivalent background as
                # another independent vote. Keep distinct near-optimal fits.
                if h[0] < top - 1.35:
                    continue
                if any(_near(_evidence(h[4], q[4], ch, lr)) for q in plausible):
                    continue
                plausible.append(h)
            weights = np.exp((np.array([h[0] for h in plausible]) - top) / .85)
            votes = np.stack([h[1] for h in plausible])
            if MEMBERSHIP_POLICY == 'reference_unanimity':
                yes = np.all(votes, axis=0)
            else:
                yes = np.average(votes, axis=0, weights=weights) >= .69
            for h in plausible:
                fitted[h[3]] = True
            if len(plausible) == 1:
                public_candidate = plausible[0][3]
        else:
            # During abstention these are the actual separate fits tested;
            # they were never averaged into a specimen-wide normal profile.
            for h in worlds:
                fitted[h[3]] = True
    # Reoptimize identity on the surviving whole pieces. A background-like
    # piece cannot drag a better supported sibling into the background or
    # be carried into tumour just because it shared an initial linked ID.
    final = _join(np.flatnonzero(yes), a_use, veto, strict)
    for k, g in enumerate(final):
        for j in g:
            confirmed[pieces[j]] = k
    if final and public_candidate is not None:
        public[public_candidate[confirmed[public_candidate] < 0]] = True
    report_fitted_reference(fitted.copy())
    report_membership('confirmed', confirmed.copy())
    labels = confirmed.copy()
    labels[public | supplied] = -1
    return labels, public

MEMBERSHIP_POLICY = 'reference_unanimity'
