#!/usr/bin/env python3
"""Bin-level shared-reference clone CNA and conditional event-history inference."""
import argparse
import json
import sys
import warnings
import numpy as np
from scipy.special import logsumexp, gammaln
from scipy.spatial import cKDTree

LN2 = np.log(2.0)
TEMP_BYTES = 32 * 1024 * 1024


def mask(a, shape, name):
    a = np.asarray(a)
    if a.shape != shape or a.dtype.kind not in 'biuf':
        raise ValueError(name + ' has invalid shape or type')
    if a.dtype.kind != 'b' and not np.all((a == 0) | (a == 1)):
        raise ValueError(name + ' must contain only 0 or 1')
    return a.astype(bool, copy=False)


def axes(d, g):
    names = ('gene_to_bin', 'bin_ids', 'bin_chromosomes', 'bin_starts', 'bin_ends', 'bin_gene_counts')
    if any(k not in d.files for k in names):
        raise ValueError('missing host bin axes')
    m = np.asarray(d['gene_to_bin'])
    ids = np.asarray(d['bin_ids'])
    if ids.ndim != 1 or m.shape != (g,) or m.dtype.kind not in 'iu':
        raise ValueError('invalid bin mapping')
    b = len(ids)
    if b == 0 or len(np.unique(ids)) != b or np.any(m < 0) or np.any(m >= b):
        raise ValueError('invalid bin IDs or mapping range')
    chrom = np.asarray(d['bin_chromosomes'])
    start = np.asarray(d['bin_starts'])
    end = np.asarray(d['bin_ends'])
    n = np.asarray(d['bin_gene_counts'])
    if any(x.shape != (b,) for x in (chrom, start, end, n)):
        raise ValueError('invalid bin axis shape')
    if start.dtype.kind not in 'iuf' or end.dtype.kind not in 'iuf' or not np.all(np.isfinite(start)) or not np.all(np.isfinite(end)) or np.any(start > end):
        raise ValueError('invalid bin coordinates')
    if n.dtype.kind not in 'iu' or not np.array_equal(np.bincount(m, minlength=b), n) or np.any(n <= 0):
        raise ValueError('bin member counts disagree')
    if 'gene_ids' not in d.files or np.asarray(d['gene_ids']).shape != (g,):
        raise ValueError('missing gene IDs')
    gid = np.asarray(d['gene_ids'])
    if len(np.unique(gid)) != g:
        raise ValueError('gene IDs must be unique')
    if all(k in d.files for k in ('chromosomes', 'starts', 'ends')):
        gc, gs, ge = (np.asarray(d[k]) for k in ('chromosomes', 'starts', 'ends'))
        if any(x.shape != (g,) for x in (gc, gs, ge)) or np.any(gc != chrom[m]) or np.any(gs < start[m]) or np.any(ge > end[m]):
            raise ValueError('gene and bin axes disagree')
    groups = []
    for c in np.unique(chrom):
        ix = np.flatnonzero(chrom == c)
        ix = ix[np.lexsort((end[ix], start[ix]))]
        groups.append(ix)
    order = np.lexsort((gid, m))
    return m.astype(np.int64, copy=False), groups, order, b


def blocks(groups, width=4):
    return [v[j:j + width] for v in groups for j in range(0, len(v), width)]


def aggregate(x, cm, mapping, order, b):
    s, g = x.shape
    depth = np.zeros(s, np.float64)
    assayed = np.zeros(s, np.int64)
    chunk = max(1, TEMP_BYTES // max(16 * s, 1))
    for j in range(0, g, chunk):
        sl = slice(j, min(g, j + chunk))
        a = x[:, sl]
        if a.dtype.kind not in 'iuf' or not np.all(np.isfinite(a)) or np.any(a < 0):
            raise ValueError('counts must be finite and nonnegative')
        mm = cm[:, sl]
        depth += np.sum(a, axis=1, where=mm, dtype=np.float64)
        assayed += np.sum(mm, axis=1, dtype=np.int64)
    size = np.divide(depth, assayed, out=np.zeros(s), where=assayed > 0)
    y = np.zeros((s, b), np.float32)
    observed = np.zeros((s, b), bool)
    for j in order:
        v = cm[:, j]
        y[:, mapping[j]] += np.where(v, x[:, j], 0).astype(np.float32)
        observed[:, mapping[j]] |= v
    observed &= (depth > 0)[:, None]
    return depth, size, y, observed


def shape_profile(x, cm, size, selected):
    s, g = x.shape
    rows = np.flatnonzero(selected & (size > 0))
    allrows = np.flatnonzero(size > 0)
    mu = np.ones(g, np.float32)
    supported = np.zeros(g, bool)
    if len(allrows) == 0:
        return mu, supported
    width = max(1, min(g, TEMP_BYTES // max(16 * len(allrows), 1)))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        for j in range(0, g, width):
            sl = slice(j, min(g, j + width))
            z = np.asarray(x[allrows, sl], np.float32) / size[allrows, None]
            z[~cm[allrows, sl]] = np.nan
            fallback = np.nanmedian(z, axis=0)
            del z
            if len(rows):
                z = np.asarray(x[rows, sl], np.float32) / size[rows, None]
                z[~cm[rows, sl]] = np.nan
                loc = np.nanmedian(z, axis=0)
                ok = np.any(cm[rows, sl], axis=0)
                del z
            else:
                loc = fallback
                ok = np.zeros(len(fallback), bool)
            loc = np.where(np.isfinite(loc), loc, fallback)
            loc = np.where(np.isfinite(loc), loc, 1.0)
            mu[sl] = np.maximum(loc, 0.01)
            supported[sl] = ok
    return mu, supported


def exposures(cm, size, mu, supported, mapping, order, b):
    s = len(size)
    e = np.zeros((s, b), np.float32)
    support = np.zeros(b, np.float64)
    total = np.zeros(b, np.float64)
    for j in order:
        e[:, mapping[j]] += cm[:, j] * mu[j]
        total[mapping[j]] += float(mu[j])
        if supported[j]:
            support[mapping[j]] += float(mu[j])
    e *= size[:, None]
    return e, np.divide(support, total, out=np.zeros(b), where=total > 0)


def residual(y, e, call):
    q = np.log2((y + 0.5) / (e + 0.5)).astype(np.float32)
    q[~call] = 0
    for i in range(len(q)):
        if np.any(call[i]):
            q[i, call[i]] -= np.median(q[i, call[i]])
    return q


def block_features(q, call, bl):
    f = np.zeros((len(q), len(bl)), np.float32)
    for j, ix in enumerate(bl):
        den = np.maximum(call[:, ix].sum(axis=1), 1)
        f[:, j] = (q[:, ix] * call[:, ix]).sum(axis=1) / den
    return f


def choose_reference(q, call, supplied, positive, bl, groups):
    f = block_features(q, call, bl)
    used = np.zeros(len(q), bool)
    if supplied.any():
        inds = np.flatnonzero(supplied & positive)
        if len(inds):
            center = np.median(f[inds], axis=0)
            dev = np.mean(np.abs(f[inds] - center) > 0.25, axis=1)
            med = np.median(dev)
            mad = 1.4826 * np.median(np.abs(dev - med))
            used[inds] = dev <= max(0.15, med + 3 * max(mad, 0.02))
        return used
    inds = np.flatnonzero(positive)
    if len(inds) < 4 or len(groups) < 2 or len(bl) < 4:
        return used
    z = f[inds]
    norm = np.mean(z * z, axis=1)
    centers = np.stack((z[np.argmin(norm)], z[np.argmax(norm)]))
    for _ in range(8):
        dist = ((z[:, None, :] - centers[None, :, :]) ** 2).mean(axis=2)
        lab = np.argmin(dist, axis=1)
        if any(np.sum(lab == k) < 2 for k in range(2)):
            return used
        centers = np.stack([np.median(z[lab == k], axis=0) for k in range(2)])
    burden = np.mean(np.abs(centers), axis=1)
    low = int(np.argmin(burden)); high = 1 - low
    if burden[high] - burden[low] < 0.06:
        return used
    block_chrom = np.array([next(i for i, group in enumerate(groups) if v[0] in group) for v in bl])
    for parity in (0, 1):
        part = block_chrom % 2 == parity
        if not np.any(part):
            return used
        d = ((z[:, None, part] - centers[None, :, part]) ** 2).mean(axis=2)
        if np.mean(np.argmin(d, axis=1) == lab) < 0.8 or np.mean(np.abs(centers[high, part])) - np.mean(np.abs(centers[low, part])) < 0.03:
            return used
    used[inds[lab == low]] = True
    return used


def calibrate(x, cm, mapping, order, b, size, y, call, supplied, positive, bl, groups):
    init = supplied & positive if supplied.any() else positive
    mu, sup = shape_profile(x, cm, size, init)
    e, _ = exposures(cm, size, mu, sup, mapping, order, b)
    q = residual(y, e, call)
    used = choose_reference(q, call, supplied, positive, bl, groups)
    del q, e
    mu, sup = shape_profile(x, cm, size, used)
    e, support = exposures(cm, size, mu, sup, mapping, order, b)
    a = np.ones(len(size), np.float64)
    for i in np.flatnonzero(positive):
        ok = call[i] & (e[i] > 0)
        if np.any(ok):
            a[i] = np.clip(np.median((y[i, ok] + 0.5) / (e[i, ok] + 0.5)), 0.1, 10)
    e *= a[:, None]
    phi = np.full(b, 0.15, np.float32)
    offset = np.zeros(b, np.float32)
    refvar = np.full(b, 0.25, np.float32)
    rr = np.flatnonzero(used)
    if len(rr) >= 2:
        for j in range(b):
            ii = rr[call[rr, j] & (e[rr, j] > 0)]
            if len(ii) < 2:
                continue
            yy = y[ii, j].astype(np.float64)
            ee = e[ii, j].astype(np.float64)
            r = np.log2((yy + 0.5) / (ee + 0.5))
            # Cross-fitted centered residual: each reference is compared to
            # the other references' bin residuals, not a second reference set.
            loo = np.array([r[k] - np.median(np.delete(r, k)) for k in range(len(r))])
            offset[j] = np.median(loo)
            refvar[j] = max(0.0025, (1.4826 * np.median(np.abs(loo - np.median(loo)))) ** 2 / len(ii))
            num = np.maximum((yy - ee) ** 2 - ee, 0)
            if len(num) >= 4:
                num = np.minimum(num, np.quantile(num, 0.9))
            phi[j] = np.clip(num.sum() / max(np.sum(ee * ee), 1e-8), 0.01, 2.0)
    e *= np.exp2(offset)[None, :]
    return {'used': used, 'mu': mu, 'support': support, 'phi': phi, 'refvar': refvar, 'offset': offset, 'exposure': e}


def segment_templates(raw, weight, bl):
    out = np.zeros_like(raw)
    for k in range(1, len(raw)):
        for ix in bl:
            w = weight[k, ix]
            out[k, ix] = np.sum(w * raw[k, ix]) / max(np.sum(w), 1e-8)
    return np.clip(out, -2.5, 2.5)


def morphology(d, f, positive):
    s = len(positive)
    empty = ([], np.zeros(s, bool))
    needed = ('image_available', 'image_mask', 'spatial_valid_mask', 'coordinates', 'image_coordinates', 'image_rgb', 'section_ids')
    if any(k not in d.files for k in needed) or not bool(np.asarray(d['image_available']).item()):
        return empty
    im = np.asarray(d['image_rgb']); xy = np.asarray(d['image_coordinates']); co = np.asarray(d['coordinates']); sec = np.asarray(d['section_ids'])
    if im.ndim != 3 or im.shape[2] != 3 or xy.shape != (s, 2) or co.shape != (s, 2) or sec.shape != (s,):
        return empty
    valid = mask(d['image_mask'], (s,), 'image_mask') & mask(d['spatial_valid_mask'], (s,), 'spatial_valid_mask') & positive
    valid &= np.isfinite(xy).all(axis=1) & np.isfinite(co).all(axis=1)
    valid &= (xy[:, 0] >= 0) & (xy[:, 0] < im.shape[1]) & (xy[:, 1] >= 0) & (xy[:, 1] < im.shape[0])
    feat = np.zeros((s, 10), np.float32)
    for i in np.flatnonzero(valid):
        xx, yy = int(xy[i, 0]), int(xy[i, 1])
        p = im[max(0, yy-4):min(im.shape[0], yy+5), max(0, xx-4):min(im.shape[1], xx+5)].astype(np.float32) / 255
        od = -np.log(np.maximum(p, 1/255))
        feat[i, :3] = p.mean(axis=(0, 1)); feat[i, 3:6] = p.std(axis=(0, 1)); feat[i, 6:9] = od.mean(axis=(0, 1))
        feat[i, 9] = np.mean(np.abs(np.diff(p, axis=1))) if p.shape[1] > 1 else 0
    edges = []
    for section in np.unique(sec[valid]):
        ii = np.flatnonzero(valid & (sec == section))
        if len(ii) < 2:
            continue
        _, near = cKDTree(co[ii]).query(co[ii], k=min(5, len(ii)))
        for a in range(len(ii)):
            for n in np.atleast_1d(near[a])[1:]:
                i, j = ii[a], ii[n]
                fd = float(np.sum((feat[i] - feat[j]) ** 2))
                rd = float(np.mean((f[i] - f[j]) ** 2))
                edges.append((i, j, fd, rd))
    if not edges:
        return [], valid
    scale = np.median([e[2] for e in edges])
    if not np.isfinite(scale) or scale <= 1e-12:
        return [], valid
    rscale = max(float(np.median([e[3] for e in edges])), 0.01)
    return [(i, j, np.exp(-fd / scale) * np.exp(-rd / rscale)) for i, j, fd, rd in edges], valid


def clone_fit(y, e, call, phi, used, positive, bl, d):
    s, b = y.shape
    q = residual(y, e, call)
    f = block_features(q, call, bl)
    edges, image_valid = morphology(d, f, positive & ~used)
    ids = np.flatnonzero(positive & ~used)
    maxk = min(5, len(ids) // 2, max(0, len(bl) // 2))
    best = None
    for k in range(maxk + 1):
        centers = [np.zeros(f.shape[1], np.float32)]
        for _ in range(k):
            dd = np.min(np.stack([np.mean((f[ids] - c) ** 2, axis=1) for c in centers]), axis=0)
            centers.append(f[ids[np.argmax(dd)]].copy())
        raw = np.zeros((k + 1, b), np.float32)
        weight = np.ones_like(raw)
        for t in range(1, k + 1):
            for j, ix in enumerate(bl):
                raw[t, ix] = centers[t][j]
        templates = segment_templates(raw, weight, bl)
        resp = np.zeros((s, k + 1), np.float32); resp[:, 0] = 1
        rna_resp = resp.copy()
        for iteration in range(5):
            logp = np.zeros((s, k + 1), np.float64)
            for j in range(k + 1):
                for lo in range(0, s, max(1, TEMP_BYTES // max(32*b, 1))):
                    sl = slice(lo, min(s, lo + max(1, TEMP_BYTES // max(32*b, 1))))
                    lam = np.maximum(e[sl] * np.exp2(templates[j])[None, :], 1e-8)
                    r = 1 / np.maximum(phi, 0.01)
                    yy = y[sl]
                    lp = gammaln(yy + r) - gammaln(r) - gammaln(yy + 1) + r * np.log(r / (r + lam)) + yy * np.log(lam / (r + lam))
                    logp[sl, j] = np.sum(np.where(call[sl], lp, 0), axis=1)
            # Soft cluster likelihoods are tempered by the number of genomic blocks.
            logits = logp / max(1.0, np.sqrt(len(bl)))
            logits -= logsumexp(logits, axis=1)[:, None]
            rna_resp = np.exp(logits).astype(np.float32)
            if edges and k:
                adj = np.zeros_like(rna_resp); den = np.zeros(s, np.float32)
                for i, j, w in edges:
                    adj[i] += w * rna_resp[j]; den[i] += w
                logits += 0.5 * np.divide(adj, den[:, None], out=np.zeros_like(adj), where=den[:, None] > 0)
                logits -= logsumexp(logits, axis=1)[:, None]
            resp = np.exp(logits).astype(np.float32)
            resp[used] = 0; resp[used, 0] = 1
            if not k:
                continue
            for j in range(1, k + 1):
                num = np.zeros(b, np.float64); denom = np.zeros(b, np.float64)
                for lo in range(0, s, max(1, TEMP_BYTES // max(32*b, 1))):
                    sl = slice(lo, min(s, lo + max(1, TEMP_BYTES // max(32*b, 1))))
                    lam = np.maximum(e[sl] * np.exp2(templates[j])[None, :], 1e-8)
                    w = resp[sl, j, None] * call[sl] / (1 + phi[None, :] * lam)
                    num += np.sum(w * (y[sl] - lam), axis=0)
                    denom += np.sum(w * lam, axis=0)
                raw[j] = templates[j] + np.clip(num / np.maximum(denom, 1e-8) / LN2, -1, 1)
                weight[j] = denom
            templates = segment_templates(raw, weight, bl)
        score = float(np.sum(logsumexp(logp[ids], axis=1) - np.log(k + 1))) - 0.5 * k * len(bl) * np.log(max(len(ids), 2))
        if best is None or score > best[0]:
            best = (score, templates.copy(), resp.copy(), rna_resp.copy(), weight.copy())
    _, templates, resp, rna_resp, weight = best
    dominant = np.argmax(resp, axis=1)
    labels = np.full(s, -1, np.int32)
    for j in range(1, len(templates)):
        # A coherent signal requires at least two adjacent bins in a chromosome block.
        coherent = any(len(ix) >= 2 and abs(float(np.mean(templates[j, ix]))) >= 0.15 for ix in bl)
        members = positive & ~used & (dominant == j) & (resp[:, j] >= 0.7)
        if coherent and members.sum() >= 2:
            labels[members] = j - 1
    prediction = np.zeros((s, b), np.float32)
    for lo in range(0, s, max(1, TEMP_BYTES // max(32*b, 1))):
        sl = slice(lo, min(s, lo + max(1, TEMP_BYTES // max(32*b, 1))))
        mix = resp[sl] @ np.exp2(templates)
        z = np.log2(np.maximum(mix, 1e-8))
        info = e[sl] / (1 + phi[None, :] * e[sl]) * LN2**2
        own = info / (info + 8.0)
        prediction[sl] = own * q[sl] + (1 - own) * z
    changed_img = int(np.sum(image_valid & (np.max(np.abs(resp - rna_resp), axis=1) > 1e-6)))
    eligible_img = int(image_valid.sum())
    selected_img = len({i for i, j, w in edges if w > 0})
    print('[bioalgo-diagnostic] ' + json.dumps({'stage':'intervention','mechanism_id':1,'selected':selected_img,'eligible':eligible_img,'changed':changed_img,'mean_absolute_change':float(np.mean(np.abs(resp[image_valid] - rna_resp[image_valid]))) if eligible_img else 0.0}), file=sys.stderr)
    eligible = int((positive & ~used).sum()); selected = int((labels >= 0).sum())
    delta = np.abs(prediction - q)
    changed = int(np.sum((positive & ~used) & np.any((delta > 1e-6) & call, axis=1)))
    print('[bioalgo-diagnostic] ' + json.dumps({'stage':'intervention','mechanism_id':0,'selected':selected,'eligible':eligible,'changed':changed,'mean_absolute_change':float(delta[call].mean()) if np.any(call) else 0.0}), file=sys.stderr)
    return prediction, labels, templates, resp, weight


def history_evidence(profile, se2, parent_profile, parent_se2, support, groups, root_doubled, branch_doubled):
    # Bounded HMM: states 1..8 copies; emission is relative log2 dosage.
    # Global additive log2 expression nuisance is integrated over the same grid.
    copies = np.arange(1, 9, dtype=float)
    states = np.log2(copies / 2)
    trans = np.exp(-0.9 * np.abs(copies[:, None] - copies[None, :]))
    trans /= trans.sum(axis=1, keepdims=True)
    lt = np.log(trans)
    vals = []
    for shift in np.linspace(-1.5, 1.5, 7):
        total = 0.0
        for ix in groups:
            alpha = None
            for b in ix:
                if support[b] < 0.8:
                    continue
                if parent_profile is None:
                    targets = np.array([4.0 if branch_doubled else 2.0]); pp = np.array([1.0])
                else:
                    root = 4.0 if root_doubled else 2.0
                    lp = -0.5 * (parent_profile[b] - (states + shift))**2 / max(parent_se2[b], 0.02) - 0.9 * np.abs(copies - root)
                    pp = np.exp(lp - logsumexp(lp))
                    targets = copies * (2 if branch_doubled else 1)
                base = np.exp(-0.9 * np.abs(copies[:, None] - targets[None, :]))
                base /= np.maximum(base.sum(axis=0, keepdims=True), 1e-30)
                prior = np.maximum(base @ pp, 1e-30)
                emission = -0.5 * (profile[b] - (states + shift))**2 / max(se2[b], 0.02) + np.log(prior)
                alpha = emission if alpha is None else emission + logsumexp(alpha[:, None] + lt, axis=0)
            if alpha is not None:
                total += float(logsumexp(alpha))
        vals.append(total)
    return float(logsumexp(vals) - np.log(len(vals)))


def history(labels, templates, weight, cal, groups):
    ids = np.unique(labels[labels >= 0]).astype(np.int32)
    scores = np.full(len(ids), np.nan, np.float32)
    if not cal['used'].any() or not np.any(cal['support'] >= 0.8):
        print('[bioalgo-diagnostic] ' + json.dumps({'stage':'intervention','mechanism_id':2,'selected':0,'eligible':int(len(ids)),'changed':0,'mean_absolute_change':0.0}), file=sys.stderr)
        return ids, scores
    for n, label in enumerate(ids):
        scores[n] = 0.5
        j = int(label) + 1
        se = 1 / np.maximum(weight[j] * LN2**2, 0.01) + cal['refvar']
        zero = [history_evidence(templates[j], se, None, None, cal['support'], groups, False, False)]
        yes = [history_evidence(templates[j], se, None, None, cal['support'], groups, False, True)]
        for other in ids:
            if other == label:
                continue
            h = int(other) + 1
            pse = 1 / np.maximum(weight[h] * LN2**2, 0.01) + cal['refvar']
            zero.append(history_evidence(templates[j], se, templates[h], pse, cal['support'], groups, False, False))
            yes.append(history_evidence(templates[j], se, templates[h], pse, cal['support'], groups, False, True))
            yes.append(history_evidence(templates[j], se, templates[h], pse, cal['support'], groups, True, False))
        l0 = logsumexp(zero) - np.log(len(zero))
        l1 = logsumexp(yes) - np.log(len(yes))
        diff = float(np.clip(l1 - l0, -30, 30))
        p = 1 / (1 + np.exp(-diff))
        if abs(diff) <= np.log(3):
            p = float(np.clip(p, 0.35, 0.65))
        scores[n] = p
    finite = np.isfinite(scores)
    change = np.abs(scores[finite] - 0.5)
    print('[bioalgo-diagnostic] ' + json.dumps({'stage':'intervention','mechanism_id':2,'selected':int(finite.sum()),'eligible':int(len(ids)),'changed':int(np.sum(change > 1e-6)),'mean_absolute_change':float(change.mean()) if len(change) else 0.0}), file=sys.stderr)
    return ids, scores


def write_abstention(path, s, b, used=None):
    np.savez_compressed(path, relative_cna=np.zeros((s,b), np.float32), callable_mask=np.zeros((s,b), bool), clone_labels=np.full(s, -1, np.int32), wgd_clone_ids=np.empty(0, np.int32), wgd_score=np.empty(0, np.float32), normal_reference_mask=np.zeros(s, bool) if used is None else used)


def main(argv=None):
    p = argparse.ArgumentParser(); p.add_argument('--input', required=True); p.add_argument('--output', required=True)
    args = p.parse_args(argv)
    d = np.load(args.input, allow_pickle=False)
    try:
        x = np.asarray(d['counts'])
        if x.ndim != 2:
            raise ValueError('counts must be two-dimensional')
        s, g = x.shape
        mapping, groups, order, b = axes(d, g)
    except (KeyError, ValueError, TypeError) as ex:
        print('invalid bin axes or counts: ' + str(ex), file=sys.stderr)
        return 2
    used = np.zeros(s, bool)
    try:
        cm = mask(d['count_mask'], (s, g), 'count_mask')
        supplied = mask(d['reference_mask'], (s,), 'reference_mask')
        depth, size, y, call = aggregate(x, cm, mapping, order, b)
        positive = depth > 0
        bl = blocks(groups)
        cal = calibrate(x, cm, mapping, order, b, size, y, call, supplied, positive, bl, groups)
        used = cal['used']
        prediction, labels, templates, resp, weight = clone_fit(y, cal['exposure'], call, cal['phi'], used, positive, bl, d)
        ids, score = history(labels, templates, weight, cal, groups)
        call &= np.isfinite(prediction)
        prediction[~call] = 0
        np.savez_compressed(args.output, relative_cna=prediction, callable_mask=call, clone_labels=labels, wgd_clone_ids=ids, wgd_score=score, normal_reference_mask=used)
        return 0
    except (KeyError, ValueError, TypeError, FloatingPointError) as ex:
        print('input or inference rejected: ' + str(ex), file=sys.stderr)
        write_abstention(args.output, s, b, used)
        return 2


if __name__ == '__main__':
    sys.exit(main())
