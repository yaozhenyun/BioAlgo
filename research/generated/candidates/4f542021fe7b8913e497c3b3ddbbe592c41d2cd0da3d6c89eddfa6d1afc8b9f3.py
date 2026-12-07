#!/usr/bin/env python3
"""Shared-calibration bin NB mixture and bounded relative-history inference."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
os.environ.setdefault('OMP_NUM_THREADS', '2')
import argparse
import json
import sys
import warnings
import numpy as np
from scipy.special import logsumexp, softmax
from scipy.spatial import cKDTree

L2 = np.log(2.0)


def diagnostic(stage, mechanism_id, **values):
    print('[bioalgo-diagnostic] ' + json.dumps(dict(stage=stage, mechanism_id=mechanism_id, **values)), file=sys.stderr)


def boolean(x, shape, name):
    x = np.asarray(x)
    if x.shape != shape or x.dtype.kind not in 'bifu' or not np.all((x == 0) | (x == 1)):
        raise ValueError('invalid ' + name)
    return x.astype(bool, copy=False)


def axes(d, shape):
    s, g = shape
    ids = np.asarray(d['bin_ids'])
    b = len(ids)
    if ids.ndim != 1 or b < 1 or b > g or np.unique(ids).size != b:
        raise ValueError('invalid bin IDs')
    mapping = np.asarray(d['gene_to_bin'])
    if mapping.shape != (g,) or mapping.dtype.kind not in 'iu' or np.any(mapping < 0) or np.any(mapping >= b):
        raise ValueError('invalid gene_to_bin')
    chrom = np.asarray(d['bin_chromosomes']).astype(str)
    start = np.asarray(d['bin_starts'], dtype=float)
    end = np.asarray(d['bin_ends'], dtype=float)
    n = np.asarray(d['bin_gene_counts'])
    if any(a.shape != (b,) for a in (chrom, start, end, n)):
        raise ValueError('invalid bin axis shape')
    if not np.all(np.isfinite(start)) or not np.all(np.isfinite(end)) or np.any(end < start):
        raise ValueError('invalid bin coordinates')
    if n.dtype.kind not in 'iu' or np.any(n < 1) or np.any(n > 25) or not np.array_equal(np.bincount(mapping, minlength=b), n):
        raise ValueError('invalid bin membership counts')
    genes = np.asarray(d['gene_ids'])
    gc = np.asarray(d['chromosomes']).astype(str)
    if genes.shape != (g,) or np.unique(genes).size != g or gc.shape != (g,) or np.any(gc != chrom[mapping]):
        raise ValueError('invalid gene identity/chromosome axes')
    groups = []
    for c in np.unique(chrom):
        ix = np.flatnonzero(chrom == c)
        groups.append(ix[np.lexsort((ids[ix].astype(str), end[ix], start[ix]))])
    left = np.concatenate([ix[:-1] for ix in groups])
    right = np.concatenate([ix[1:] for ix in groups])
    members = [np.flatnonzero(mapping == j) for j in range(b)]
    for j in range(b):
        members[j] = members[j][np.argsort(genes[members[j]].astype(str), kind='stable')]
    return b, members, left, right, np.maximum(end - start, 1.)


def row_blocks(s, b, cap=180000):
    step = max(1, min(128, cap // max(b, 1)))
    for i in range(0, s, step):
        yield slice(i, min(s, i + step))


def composition(c, m, depth, use, fallback=None, robust=True):
    """Masked conditional q fixed point; only G vectors and bounded gene blocks."""
    s, g = c.shape
    rows = np.flatnonzero(use & (depth > 0))
    support = np.zeros(g, dtype=np.int64)
    floor = 0.5 / (float(depth[rows].sum()) + 0.5 * g + 1.)
    r = np.full(g, 1. / g) if fallback is None else fallback.copy()
    if not rows.size:
        return r, support
    width = max(1, min(256, 500000 // max(len(rows), 1)))
    for iteration in range(3):
        mass = np.zeros(len(rows))
        for j in range(0, g, width):
            ix = np.arange(j, min(g, j + width))
            mass += m[np.ix_(rows, ix)] @ r[ix]
        new = np.empty(g)
        for j in range(0, g, width):
            ix = np.arange(j, min(g, j + width))
            mask = m[np.ix_(rows, ix)]
            q = c[np.ix_(rows, ix)].astype(float)
            q *= (mass / depth[rows])[:, None]
            q[~mask] = 0.
            den = mask.sum(axis=0)
            support[ix] = den
            mean = q.sum(axis=0) / np.maximum(den, 1)
            if robust and len(rows) > 2:
                sd = np.sqrt(np.maximum((q*q).sum(axis=0) / np.maximum(den, 1) - mean*mean, 0.))
                q = np.minimum(q, mean + 3. * sd)
                mean = q.sum(axis=0) / np.maximum(den, 1)
            new[ix] = np.where(den > 0, mean, r[ix])
        r = np.maximum(new, floor)
        r /= r.sum()
    return r, support


def aggregate(c, m, depth, r, members):
    s = len(depth)
    b = len(members)
    y = np.zeros((s, b), np.float32)
    e = np.zeros_like(y)
    call = np.zeros((s, b), bool)
    for j, ix in enumerate(members):
        for sl in row_blocks(s, len(ix), 200000):
            mask = m[sl][:, ix]
            y[sl, j] = np.where(mask, c[sl][:, ix], 0).sum(axis=1, dtype=float)
            e[sl, j] = depth[sl] * (mask @ r[ix])
            call[sl, j] = mask.any(axis=1) & (depth[sl] > 0)
    # Conditioning is essential when different rows assay different gene subsets.
    for sl in row_blocks(s, b):
        mass = e[sl].sum(axis=1, dtype=float)
        e[sl] *= (depth[sl] / np.maximum(mass, 1e-30))[:, None]
    return y, e, call


def own_and_variance(y, e, call, phi, inflation):
    own = np.zeros_like(y)
    var = np.zeros_like(y)
    for sl in row_blocks(len(y), y.shape[1]):
        yy, ee = y[sl].astype(float), e[sl].astype(float)
        x = np.log2((yy + .5) / (ee + .5))
        x -= (x * ee).sum(axis=1)[:, None] / np.maximum(ee.sum(axis=1)[:, None], 1.)
        own[sl] = np.where(call[sl], np.clip(x, -8., 8.), 0.)
        v = (1. / (yy + .5) + 1. / (ee + .5) + phi[None, :]) / L2**2
        var[sl] = np.where(call[sl], v * inflation[None, :], 1e6)
    return own, var


def dispersion(y, e, call, use):
    rows = np.flatnonzero(use)
    if not rows.size:
        rows = np.arange(len(y))
    total = np.zeros(y.shape[1]); den = np.zeros_like(total)
    for sl in row_blocks(len(rows), y.shape[1]):
        ix = rows[sl]
        yy, ee = y[ix].astype(float), e[ix].astype(float)
        total += np.where(call[ix], (yy-ee)**2 - yy, 0.).sum(axis=0)
        den += np.where(call[ix], ee**2, 0.).sum(axis=0)
    raw = np.clip(total / np.maximum(den, 1.), 0., 2.)
    pool = float(np.median(raw[den > 0])) if np.any(den > 0) else .1
    pool = max(pool, .01 if use.any() else .08)
    strength = min(max(int(use.sum()) - 1, 0) / 12., 1.)
    return np.clip(strength * raw + (1-strength) * pool, .005, 2.)


def tv_prox(v, lam, left, right):
    """Dual projected gradient for .5||x-v||^2 + lam ||Dx||_1.
    D is the disjoint union of chromosome paths; no edge bridges chromosomes.
    """
    p = np.zeros(len(left))
    for _ in range(70):
        dt = np.bincount(right, weights=p, minlength=len(v)) - np.bincount(left, weights=p, minlength=len(v))
        x = v - dt
        p = np.clip(p + .24 * (x[right] - x[left]), -lam, lam)
    dt = np.bincount(right, weights=p, minlength=len(v)) - np.bincount(left, weights=p, minlength=len(v))
    return v - dt


def nb_terms(theta, y, e, phi, weights=None, gradient=False):
    # NB constants independent of theta cancel in all mixture comparisons.
    mu = e * np.exp2(theta)[None, :]
    mu *= (y.sum(axis=1) / np.maximum(mu.sum(axis=1), 1e-30))[:, None]
    size = 1. / phi
    ll = (y*np.log(np.maximum(mu, 1e-30)) - (y+size)*np.log(mu+size)).sum(axis=1)
    if not gradient:
        return ll
    u = (mu-y) / (1. + phi*mu)
    u -= mu / np.maximum(mu.sum(axis=1)[:, None], 1e-30) * u.sum(axis=1)[:, None]
    return -float(weights @ ll), L2 * (weights[:, None]*u).sum(axis=0)


def fit_profile(theta, y, e, phi, weights, left, right):
    weights = weights / max(float(weights.sum()), 1.)
    lam = .7
    def objective(t):
        f, grad = nb_terms(t, y, e, phi, weights, True)
        return f + lam*np.abs(t[right]-t[left]).sum(), grad
    old, grad = objective(theta)
    step = .03
    for _ in range(16):
        accepted = False
        for _ in range(12):
            new = tv_prox(theta - step*grad, step*lam, left, right)
            new -= new.mean()
            new = np.clip(new, -4., 4.)
            val, ng = objective(new)
            if val <= old + 1e-8:
                accepted = True
                break
            step *= .5
        if not accepted:
            break
        change = np.max(np.abs(new-theta))
        theta, old, grad = new, val, ng
        step = min(step*1.4, .1)
        if change < 1e-4:
            break
    return theta


def responsibilities(y, e, phi, profiles, mixing, refs):
    result = np.empty((len(y), len(profiles)), np.float32)
    ll_sum = 0.
    for sl in row_blocks(len(y), y.shape[1]):
        yy, ee = y[sl].astype(float), e[sl].astype(float)
        ll = np.column_stack([nb_terms(t, yy, ee, phi) for t in profiles])
        ll += np.log(np.maximum(mixing, 1e-8))
        ll_sum += float(logsumexp(ll, axis=1).sum())
        result[sl] = softmax(ll, axis=1)
        rr = np.flatnonzero(refs[sl]) + sl.start
        result[rr] = 0.; result[rr, 0] = 1.
    return result, ll_sum


def mixture(y, e, own, phi, refs, left, right):
    positive = np.flatnonzero(y.sum(axis=1) > 0)
    if not len(positive):
        return np.zeros((1, y.shape[1])), np.ones((len(y), 1), np.float32), np.ones(1)
    # Bounded deterministic training sample; final responsibilities use every row.
    train = positive[np.linspace(0, len(positive)-1, min(384, len(positive))).astype(int)]
    yy, ee = y[train].astype(float), e[train].astype(float)
    rr = refs[train]
    x = own[train].astype(float)
    smooth = np.array([tv_prox(v, .25, left, right) for v in x])
    profiles = np.zeros((1, y.shape[1]))
    mixing = np.ones(1)
    best = None
    for count in range(min(5, max(1, len(train)//4))):
        if count:
            distance = np.min(np.stack([((smooth-t)**2).mean(axis=1) for t in profiles]), axis=0)
            distance[rr] = -1.
            seed = smooth[int(np.argmax(distance))]
            profiles = np.vstack([profiles, seed])
            mixing = np.full(len(profiles), 1. / len(profiles))
        for iteration in range(9 if count else 1):
            resp, _ = responsibilities(yy, ee, phi, profiles, mixing, rr)
            mixing = (resp.sum(axis=0) + 1.) / (len(train) + len(profiles))
            for k in range(1, len(profiles)):
                profiles[k] = fit_profile(profiles[k], yy, ee, phi, resp[:, k], left, right)
        resp, ll = responsibilities(yy, ee, phi, profiles, mixing, rr)
        segments = sum(1 + int(np.sum(np.abs(t[right]-t[left]) > .04)) for t in profiles[1:])
        penalty = .5*(segments + 2*count)*np.log(max(int((ee > 0).sum()), 2))
        # Small unsupported components pay an additional description length.
        penalty += sum(max(0., 4.-float(resp[:, k].sum()))*10. for k in range(1, len(profiles)))
        score = -ll + penalty
        if best is None or score < best[0]:
            best = (score, profiles.copy(), mixing.copy())
    _, profiles, mixing = best
    resp, _ = responsibilities(y, e, phi, profiles, mixing, refs)
    return profiles, resp, mixing


def select_calibration(c, m, depth, supplied, members, left, right):
    positive = depth > 0
    pooled, _ = composition(c, m, depth, positive)
    used = supplied & positive
    initial, _ = composition(c, m, depth, used, pooled) if used.any() else (pooled, None)
    y, e, call = aggregate(c, m, depth, initial, members)
    phi = dispersion(y, e, call, used)
    own, var = own_and_variance(y, e, call, phi, np.ones(len(members)))
    if used.any():
        rows = np.flatnonzero(used)
        scores = np.array([np.sqrt(np.mean(tv_prox(own[i], .3, left, right)**2)) for i in rows])
        med = float(np.median(scores)); mad = float(np.median(np.abs(scores-med)))
        used[rows[scores > med + max(3.*1.4826*mad, .15)]] = False
    elif not supplied.any():
        p, resp, mix = mixture(y, e, own, phi, used, left, right)
        # Alternative baseline fits are translations to each supported component.
        # Equal component weights prevent largest-component selection by size.
        supported = np.flatnonzero(resp.sum(axis=0) >= 3.)
        if len(supported) >= 3 and 0 in supported:
            costs = []
            for k in supported:
                z = p[supported] - p[k]
                costs.append(float(np.mean(np.abs(z))) + .1*float(np.mean(np.abs(z[:, right]-z[:, left]))))
            order = np.argsort(costs)
            if supported[order[0]] == 0 and costs[order[1]]-costs[order[0]] > .03:
                # Cross-bin stability: independent even/odd bin likelihood assignments.
                stable = resp[:, 0] > .95
                for parity in (0, 1):
                    ix = np.arange(parity, len(members), 2)
                    if not len(ix):
                        stable[:] = False
                        break
                    half, _ = responsibilities(y[:, ix], e[:, ix], phi[ix], p[:, ix], mix, used)
                    stable &= half[:, 0] > .8
                used = stable & positive
    # Selection occurs exactly once. A virtual fallback is never an observed normal.
    r, support = composition(c, m, depth, used, pooled) if used.any() else (pooled, np.zeros(c.shape[1], np.int64))
    del y, e, call, own, var
    return dict(used=used, r=r, support=support, ambiguous=not used.any())


def morphology(d, resp, profiles, depth):
    s = len(resp)
    result = resp.copy()
    eligible = np.zeros(s, bool)
    connected = np.zeros(s, bool)
    if 'image_available' in d and bool(np.asarray(d['image_available']).item()):
        image = np.asarray(d['image_rgb'])
        xy = np.asarray(d['image_coordinates'], float)
        spatial = np.asarray(d['coordinates'], float)
        im = boolean(d['image_mask'], (s,), 'image_mask')
        valid = boolean(d['spatial_valid_mask'], (s,), 'spatial_valid_mask') if 'spatial_valid_mask' in d else np.ones(s, bool)
        section = np.asarray(d['section_ids'])
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8 or xy.shape != (s, 2) or spatial.shape != (s, 2) or section.shape != (s,):
            raise ValueError('invalid image/spatial axes')
        h, w = image.shape[:2]
        eligible = im & valid & np.isfinite(xy).all(axis=1) & np.isfinite(spatial).all(axis=1) & (depth > 0)
        eligible &= (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
        feature = np.zeros((s, 6))
        for i in np.flatnonzero(eligible):
            x, y = np.rint(xy[i]).astype(int)
            patch = image[max(0,y-4):min(h,y+5), max(0,x-4):min(w,x+5)].astype(float)
            od = -np.log((patch.reshape(-1, 3)+1.)/256.)
            feature[i, :3] = od.mean(axis=0); feature[i, 3:] = od.var(axis=0)
        scale = np.maximum(np.std(feature[eligible], axis=0), .05) if eligible.any() else np.ones(6)
        for sec in np.unique(section[eligible]):
            rows = np.flatnonzero(eligible & (section == sec))
            if len(rows) < 2:
                continue
            dist, idx = cKDTree(spatial[rows]).query(spatial[rows], k=min(7, len(rows)))
            bandwidth = max(float(np.median(dist[:, 1:])), 1e-8)
            for a, i in enumerate(rows):
                js = rows[idx[a, 1:]]
                agreement = (resp[js] @ resp[i]) > .65
                agreement &= np.mean((resp[js] @ profiles - resp[i] @ profiles)**2, axis=1) < .04
                weights = np.exp(-.5*np.mean(((feature[js]-feature[i])/scale)**2, axis=1) - .5*(dist[a, 1:]/bandwidth)**2) * agreement
                if weights.sum() > 1e-8:
                    connected[i] = True
                    result[i] = .8*resp[i] + .2*(weights @ resp[js])/weights.sum()
    change = np.abs(result-resp).sum(axis=1)
    diagnostic('intervention', 2, eligible=int(eligible.sum()), selected=int(connected.sum()), changed=int(np.sum(change > 1e-7)), statistic_min=float(change.min()) if s else 0., statistic_median=float(np.median(change)) if s else 0., statistic_max=float(change.max()) if s else 0., threshold=1e-7, mean_absolute_change=float(change.mean()) if s else 0.)
    return result


def history_segments(profiles, left, right, lengths):
    # Joint clone change points, then deterministic adjacent coarsening to <=64.
    adjacency = {int(a): int(b) for a, b in zip(left, right)}
    incoming = set(int(b) for b in right)
    blocks = []
    for root in range(profiles.shape[1]):
        if root in incoming:
            continue
        current = [root]; a = root
        while a in adjacency:
            b = adjacency[a]
            if np.max(np.abs(profiles[:, b]-profiles[:, a])) > .08:
                blocks.append(np.array(current)); current = []
            current.append(b); a = b
        blocks.append(np.array(current))
    # Do not merge chromosomes; if more than 64 segments, retain all but bounded
    # state work is per segment. Cap affects bootstrap count, not domain coverage.
    return blocks


def history_inference(profiles, uncertainty, support_fraction, lengths, left, right, used):
    k = len(profiles)
    if not k:
        return np.empty(0)
    if not used.any() or np.mean(support_fraction) < .7:
        return np.full(k, np.nan)
    segments = history_segments(profiles, left, right, lengths)
    target = np.array([np.average(profiles[:, ix], axis=1, weights=lengths[ix]) for ix in segments]).T
    variance = np.array([np.maximum(np.mean(uncertainty[:, ix], axis=1), .015**2) for ix in segments]).T
    lens = np.array([lengths[ix].sum() for ix in segments])
    length_weight = np.clip(np.sqrt(lens / max(float(np.median(lens)), 1.)), .25, 4.)
    # Bounded common-ancestor star approximation, with no event, ancestral WGD,
    # and each possible terminal WGD. Integer segment paths are marginalized.
    patterns = [np.zeros(k, bool), np.ones(k, bool)] + [np.arange(k) == j for j in range(k)]
    scores = []; fits = []
    for maximum in (6, 10):
        states = np.arange(maximum+1, dtype=float)
        model_scores = []; model_fits = []
        for mode in range(len(patterns)):
            grid_scores = []; grid_fits = []
            for alpha in (.7, 1., 1.3):
                for purity in (.55, .8, 1.):
                    for center in np.log2([1.5, 2., 3., 4., 5.]):
                        emission = alpha*(np.log2(np.maximum(purity*states+(1-purity)*2., .1))-center)
                        seg_scores = []; seg_fits = []
                        for j in range(len(segments)):
                            loglike = -.5*((target[:, j, None]-emission)**2/variance[:, j, None] + np.log(2*np.pi*variance[:, j, None]))
                            # Root is diploid. For ancestral doubling latent a
                            # precedes WGD and child paths start at 2*a.
                            root_cost = -.45*length_weight[j]*np.abs(states-2.)
                            root_cost -= logsumexp(root_cost)
                            branches = []
                            for a in states:
                                branch_value = 0.
                                ancestor = 2*a if mode == 1 else a
                                for z in range(k):
                                    origin = 2*ancestor if mode == z+2 else ancestor
                                    prior = -.45*length_weight[j]*np.abs(states-origin)
                                    prior -= logsumexp(prior)
                                    post = loglike[z] + prior
                                    branch_value += logsumexp(post)
                                branches.append(branch_value)
                            posterior = root_cost + np.asarray(branches)
                            seg_scores.append(logsumexp(posterior))
                            # Profile emission likelihood alone: every terminal state
                            # is reachable under every finite-prior history mode.
                            # Do not use posterior predictions or event weights here.
                            seg_fits.append(float(np.max(loglike, axis=1).sum()))
                        grid_scores.append(seg_scores); grid_fits.append(seg_fits)
            gs = np.asarray(grid_scores); gf = np.asarray(grid_fits)
            # Integrate GLOBAL scale, purity and centering, not separate per-bin grids.
            totals = gs.sum(axis=1)
            post = softmax(totals)
            model_scores.append(logsumexp(totals)-np.log(len(totals)))
            # One global nuisance grid point for all segments; no prior weighting.
            model_fits.append((post @ gs, float(np.max(gf.sum(axis=1)))))
        # Predictive evidence plus explicit state-range description length.
        scores.append(np.asarray(model_scores) - .5*np.log(maximum+1)*k)
        fits.append(model_fits)
    choice = int(np.argmax([logsumexp(v) for v in scores]))
    evidence = scores[choice]
    segment_evidence = np.array([v[0] for v in fits[choice]])
    # Profile state range independently of penalized-evidence range selection.
    emission_fit = np.max(np.array([[v[1] for v in range_fits]
                                    for range_fits in fits]), axis=0)
    # Prior mass half absent, half one event split over possible placements.
    prior = np.full(len(patterns), np.log(.5/(len(patterns)-1)))
    prior[0] = np.log(.5)
    probability = softmax(evidence+prior)
    rng = np.random.default_rng(71237)
    boot = []
    for _ in range(24):
        ix = rng.integers(0, len(segments), len(segments))
        boot.append(softmax(segment_evidence[:, ix].sum(axis=1)+prior))
    boot = np.asarray(boot)
    answer = []
    for clone in range(k):
        has = np.array([p[clone] for p in patterns])
        raw = float(probability[has].sum())
        yes = np.flatnonzero(has); no = np.flatnonzero(~has)
        # Unpenalized emission-fit separation, not event parsimony, controls confidence.
        gap = abs(float(np.max(emission_fit[yes])-np.max(emission_fit[no])))
        stability = abs(2*float(np.mean(boot[:, has].sum(axis=1) > .5))-1.)
        temper = min(1., max(0., gap-1.)/(5.+np.sqrt(len(segments)))) * stability
        answer.append(.5 + temper*(raw-.5))
    return np.asarray(answer)


def empty(s, b):
    return dict(relative_cna=np.zeros((s,b), np.float32), callable_mask=np.zeros((s,b), bool), clone_labels=np.full(s,-1,np.int64), wgd_clone_ids=np.empty(0,np.int64), wgd_score=np.empty(0), normal_reference_mask=np.zeros(s,bool))


def estimate(d, c, axis):
    s, g = c.shape
    b, members, left, right, lengths = axis
    m = boolean(d['count_mask'], c.shape, 'count_mask')
    supplied = boolean(d['reference_mask'], (s,), 'reference_mask')
    if c.dtype.kind not in 'iuf':
        raise ValueError('counts must be numeric nonnegative integers')
    depth = np.zeros(s)
    for sl in row_blocks(s, g, 500000):
        block = c[sl]
        if not np.all(np.isfinite(block)) or np.any(block < 0) or np.any(block != np.floor(block)):
            raise ValueError('counts must be finite nonnegative integers')
        depth[sl] = np.where(m[sl], block, 0).sum(axis=1, dtype=float)
    if not np.any(depth > 0):
        diagnostic('intervention', 0, selected=0, eligible=s, changed=0, threshold=0.)
        diagnostic('intervention', 1, selected=0, eligible=0, changed=0, threshold=.001)
        diagnostic('intervention', 2, selected=0, eligible=0, changed=0, threshold=1e-7)
        diagnostic('intervention', 3, selected=0, eligible=0, changed=0, threshold=0.)
        return empty(s, b)
    cal = select_calibration(c, m, depth, supplied, members, left, right)
    used, r, support = cal['used'], cal['r'], cal['support']
    y, e, call = aggregate(c, m, depth, r, members)
    phi = dispersion(y, e, call, used)
    cal['dispersion'] = phi
    supported = np.array([np.mean(support[ix] > 0) for ix in members])
    inflation = (1.+2.*(1.-supported)) * (2. if used.sum() == 1 else 1.)
    own, var = own_and_variance(y, e, call, phi, inflation)
    profiles, resp, mixing = mixture(y, e, own, phi, used, left, right)
    resp = morphology(d, resp, profiles, depth)
    resp[used] = 0.; resp[used, 0] = 1.
    labels = np.full(s, -1, np.int64)
    winners = resp.argmax(axis=1)
    conf = resp.max(axis=1)
    keep = []
    for k in range(1, len(profiles)):
        rows = (winners == k) & (conf > .9) & ~used & (depth > 0)
        # Require assignment support in two disjoint bin subsets.
        for parity in (0, 1):
            ix = np.arange(parity, b, 2)
            if not len(ix):
                rows[:] = False
                break
            half, _ = responsibilities(y[:, ix], e[:, ix], phi[ix], profiles[:, ix], mixing, used)
            rows &= (half.argmax(axis=1) == k) & (half[:, k] > .7)
        if rows.sum() >= 3 and np.sqrt(np.mean(profiles[k]**2)) > .12:
            labels[rows] = len(keep); keep.append(k)
    ids = np.arange(len(keep), dtype=np.int64)
    # Clone-mean variance is inverse raw-count information plus calibration floor.
    uncertainty = np.full((len(keep), b), .1)
    for j in ids:
        rows = np.flatnonzero(labels == j)
        info = np.zeros(b)
        for sl in row_blocks(len(rows), b):
            info += (1./np.maximum(var[rows[sl]], 1e-6)).sum(axis=0)
        uncertainty[j] = 1./np.maximum(info, 1e-6) + .02**2*(1.+1./max(int(used.sum()),1))
    wgd = history_inference(profiles[keep], uncertainty, supported, lengths, left, right, used)
    del y, e
    out = np.zeros_like(own)
    changed = 0; delta_sum = 0.; weight_sum = 0.; eligible = int(call.sum())
    signal = np.zeros(b); total = np.zeros(b)
    for sl in row_blocks(s,b):
        target = resp[sl] @ profiles
        residual = (own[sl]-target)**2 - var[sl]
        signal += np.where(call[sl], residual, 0.).sum(axis=0)
        total += call[sl].sum(axis=0)
    signal = np.clip(signal/np.maximum(total,1.), .0025, .25)
    for sl in row_blocks(s,b):
        target = resp[sl] @ profiles
        weight = signal[None,:] / (signal[None,:] + var[sl])
        val = weight*own[sl] + (1.-weight)*target
        out[sl] = np.where(call[sl], np.clip(val,-8.,8.), 0.)
        diff = np.abs(out[sl]-own[sl])
        changed += int(np.sum((diff > .001) & call[sl]))
        delta_sum += float(diff[call[sl]].sum()); weight_sum += float(weight[call[sl]].sum())
    diagnostic('baseline',0,reference_count=int(used.sum()),genes=g,median=float(np.median(r)),mad=float(np.median(np.abs(r-np.median(r)))),zero_genes=int(np.sum(support == 0)))
    diagnostic('intervention',0,eligible=s,selected=int((depth>0).sum()),changed=int(used.sum()),threshold=0.,statistic_median=float(used.mean()) if s else 0.,statistic_max=float(bool(used.any())))
    diagnostic('intervention',1,eligible=eligible,selected=eligible,changed=changed,threshold=.001,mean_absolute_change=delta_sum/max(eligible,1),statistic_median=float(np.mean(labels>=0)),statistic_max=int(len(ids)))
    diagnostic('shrinkage',1,entries=eligible,entries_pulled=changed,mean_own_weight=weight_sum/max(eligible,1),tau=float(np.sqrt(np.median(signal))),cap=1.)
    diagnostic('intervention',3,eligible=len(ids),selected=int(np.isfinite(wgd).sum()),changed=int(np.sum(np.isfinite(wgd) & (np.abs(wgd-.5)>1e-8))),threshold=1e-8,statistic_min=float(np.nanmin(wgd)) if np.isfinite(wgd).any() else 0.,statistic_median=float(np.nanmedian(wgd)) if np.isfinite(wgd).any() else 0.,statistic_max=float(np.nanmax(wgd)) if np.isfinite(wgd).any() else 0.)
    return dict(relative_cna=out,callable_mask=call,clone_labels=labels,wgd_clone_ids=ids,wgd_score=wgd,normal_reference_mask=used)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--input',required=True); parser.add_argument('--output',required=True)
    args = parser.parse_args(argv)
    shape = None
    try:
        with np.load(args.input, allow_pickle=False) as d:
            c = np.asarray(d['counts'])
            if c.ndim != 2:
                raise ValueError('counts must be 2D')
            axis = axes(d, c.shape)
            shape = (len(c), axis[0])
            result = estimate(d, c, axis)
            if result['relative_cna'].shape != shape or not np.isfinite(result['relative_cna']).all():
                raise ValueError('invalid internal prediction')
            np.savez_compressed(args.output, **result)
        return 0
    except (ValueError, TypeError, KeyError, IndexError, OverflowError) as ex:
        print('input/inference rejected: '+str(ex), file=sys.stderr)
        if shape is not None:
            np.savez_compressed(args.output, **empty(*shape))
        return 2


if __name__ == '__main__':
    sys.exit(main())
