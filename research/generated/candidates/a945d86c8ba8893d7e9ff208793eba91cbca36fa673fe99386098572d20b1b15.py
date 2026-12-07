"""Bin-native count-precision estimator; no truth or external data inputs."""
import argparse
import json
import sys
import warnings
import numpy as np
from scipy.spatial import cKDTree
from scipy.linalg import solve_banded


def diagnostic(stage, mechanism_id, **fields):
    print('[bioalgo-diagnostic] ' + json.dumps(dict(stage=stage, mechanism_id=mechanism_id, **fields)), file=sys.stderr)


def bool_mask(x, shape, name):
    x = np.asarray(x)
    if x.shape != shape or x.dtype.kind not in 'biuf' or not np.all(np.isfinite(x)) or not np.all((x == 0) | (x == 1)):
        raise ValueError(name + ' must be a boolean mask of the required shape')
    return x.astype(bool, copy=False)


def validate_axes(d, G):
    names = ('gene_to_bin', 'bin_ids', 'bin_chromosomes', 'bin_starts', 'bin_ends', 'bin_gene_counts', 'gene_ids', 'chromosomes', 'starts', 'ends')
    a = {k: np.asarray(d[k]) for k in names}
    B = len(a['bin_ids'])
    for k in names[1:6]:
        if a[k].shape != (B,):
            raise ValueError('invalid bin axis: ' + k)
    for k in names[6:] :
        if a[k].shape != (G,):
            raise ValueError('invalid gene axis: ' + k)
    m = a['gene_to_bin']
    if m.shape != (G,) or m.dtype.kind not in 'iu' or (G and (B == 0 or m.min() < 0 or m.max() >= B)):
        raise ValueError('invalid gene_to_bin')
    for k in ('starts', 'ends', 'bin_starts', 'bin_ends', 'bin_gene_counts'):
        if a[k].dtype.kind not in 'iuf' or not np.all(np.isfinite(a[k])):
            raise ValueError('invalid numerical axis: ' + k)
    if np.any(a['ends'] < a['starts']) or np.any(a['bin_ends'] < a['bin_starts']):
        raise ValueError('reversed genomic interval')
    if len(np.unique(a['gene_ids'])) != G or len(np.unique(a['bin_ids'])) != B:
        raise ValueError('IDs must be unique')
    if not np.array_equal(np.bincount(m.astype(np.int64), minlength=B), a['bin_gene_counts']):
        raise ValueError('bin_gene_counts mismatch')
    if B and (np.any(a['bin_gene_counts'] <= 0) or np.any(a['bin_gene_counts'] > 25)):
        raise ValueError('empty or oversized bin')
    if G and np.any(a['chromosomes'].astype(str) != a['bin_chromosomes'][m].astype(str)):
        raise ValueError('bin crosses chromosome')
    # IDs break complete coordinate ties; summations never depend on input columns.
    order = np.lexsort((a['gene_ids'].astype(str), a['ends'], a['starts'], a['chromosomes'].astype(str)))
    members = [[] for _ in range(B)]
    for g in order:
        members[int(m[g])].append(int(g))
    groups = []
    bc = a['bin_chromosomes'].astype(str)
    for ch in np.unique(bc):
        ix = np.flatnonzero(bc == ch)
        ix = ix[np.lexsort((a['bin_ids'][ix].astype(str), a['bin_ends'][ix], a['bin_starts'][ix]))]
        groups.append(ix)
    for b, ix in enumerate(members):
        if a['bin_starts'][b] != np.min(a['starts'][ix]) or a['bin_ends'][b] != np.max(a['ends'][ix]):
            raise ValueError('bin interval mismatch')
    return B, order, members, groups


def reference_profile(counts, mask, refs, depth, order):
    S, G = counts.shape
    p = np.zeros(G, dtype=np.float64)
    positive = depth > 0
    # One gene at a time avoids an SG floating normalization matrix.
    for g in order:
        ok = mask[:, g] & positive
        z = counts[ok, g].astype(np.float64) / depth[ok]
        aa = float(np.median(z)) if z.size else 0.0
        if aa == 0 and z.size:
            aa = float(np.mean(z))
        del z
        ok &= refs
        n = int(ok.sum())
        z = counts[ok, g].astype(np.float64) / depth[ok]
        rr = float(np.median(z)) if n else 0.0
        if rr == 0 and n:
            rr = float(np.mean(z))
        p[g] = (n * rr + 5 * aa) / (n + 5) + 1e-8 / max(G, 1)
    total = sum(float(p[g]) for g in order)
    p /= total
    return p


def morphology_neighbors(d, S):
    sections = np.asarray(d['section_ids'])
    coords = np.asarray(d['coordinates'], dtype=np.float64)
    if sections.shape != (S,) or coords.shape != (S, 2):
        raise ValueError('invalid section/coordinate shape')
    valid = bool_mask(d['spatial_valid_mask'], (S,), 'spatial_valid_mask') if 'spatial_valid_mask' in d.files else np.ones(S, bool)
    valid = valid & np.isfinite(coords).all(axis=1)
    features = np.zeros((S, 3), dtype=np.float64)
    image_ok = np.zeros(S, bool)
    available = bool_mask(d['image_available'], (), 'image_available').item() if 'image_available' in d.files else False
    if available:
        image = np.asarray(d['image_rgb'])
        loc = np.asarray(d['image_coordinates'], dtype=np.float64)
        imask = bool_mask(d['image_mask'], (S,), 'image_mask')
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8 or loc.shape != (S, 2):
            raise ValueError('invalid image arrays')
        h, w = image.shape[:2]
        for s in np.flatnonzero(imask & np.isfinite(loc).all(axis=1)):
            xx, yy = loc[s]
            if not (0 <= xx < w and 0 <= yy < h):
                continue
            x, y = int(np.floor(xx)), int(np.floor(yy))
            features[s] = image[max(0,y-8):min(h,y+9), max(0,x-8):min(w,x+9)].mean(axis=(0,1)) / 255.0
            image_ok[s] = True
        del image
    neighbors = [None] * S
    for section in np.unique(sections):
        ids = np.flatnonzero(valid & (sections == section))
        if ids.size < 2:
            continue
        tree = cKDTree(coords[ids])
        for local, s in enumerate(ids):
            dist, _ = tree.query(coords[s], k=min(7, len(ids)))
            radius = np.nextafter(float(np.max(dist)), np.inf)
            near = tree.query_ball_point(coords[s], radius)
            near = sorted(int(ids[t]) for t in near if int(ids[t]) != s)
            if not near or len(near) > 64:
                continue
            ns = np.asarray(near, dtype=np.int64)
            weights = np.ones(len(ns), dtype=np.float64)
            both = image_ok[s] & image_ok[ns]
            delta = features[ns[both]] - features[s]
            weights[both] = np.exp(-np.sum(delta * delta, axis=1) / (2 * .1**2))
            neighbors[s] = (ns, weights)
    return neighbors, image_ok & valid


def genomic_solve(z, variance, call, groups):
    out = np.zeros(len(z), dtype=np.float64)
    for ix in groups:
        present = call[ix]
        bounds = np.flatnonzero(np.diff(np.r_[False, present, False]))
        for lo, hi in zip(bounds[::2], bounds[1::2]):
            run = ix[lo:hi]
            if len(run) == 1:
                out[run] = z[run]
                continue
            precision = 1.0 / variance[run]
            band = np.zeros((3, len(run)), dtype=np.float64)
            band[1] = precision + 8.0
            band[1, 0] -= 4.0
            band[1, -1] -= 4.0
            band[0, 1:] = -4.0
            band[2, :-1] = -4.0
            out[run] = solve_banded((1, 1), band, precision * z[run], overwrite_ab=True, overwrite_b=True, check_finite=False)
    return out


def estimate_relative_cna(counts, mask, refs, axes, d):
    S, G = counts.shape
    B, order, members, groups = axes
    depth = np.zeros(S, dtype=np.float64)
    for g in order:
        depth += np.where(mask[:, g], counts[:, g], 0)
    y = np.zeros((S, B), np.float32)
    v = np.zeros((S, B), np.float32)
    call = np.zeros((S, B), bool)
    output = np.zeros((S, B), np.float32)
    if not np.any(depth > 0) or not G:
        diagnostic('intervention', 0, selected=0, eligible=0, changed=0, mean_absolute_change=0.0)
        diagnostic('intervention', 1, selected=0, eligible=0, changed=0, mean_absolute_change=0.0)
        return output, call
    p = reference_profile(counts, mask, refs, depth, order)
    mass = np.zeros(S, dtype=np.float64)
    for g in order:
        mass += mask[:, g] * p[g]
    good = (depth > 0) & (mass > 0) & np.isfinite(depth) & np.isfinite(mass)
    drow = np.divide(depth, mass, out=np.zeros(S), where=good)
    for b, genes in enumerate(members):
        for lo in range(0, S, 4096):
            hi = min(S, lo + 4096)
            Y = np.zeros(hi-lo); Q = np.zeros(hi-lo); N = np.zeros(hi-lo, np.int32)
            for g in genes:
                mm = mask[lo:hi, g]
                Y += np.where(mm, counts[lo:hi, g], 0)
                Q += mm * p[g]
                N += mm
            E = drow[lo:hi] * Q
            cc = good[lo:hi] & (N > 0)
            y[lo:hi, b] = np.where(cc, np.log2((Y + .5) / (E + .5)), 0)
            v[lo:hi, b] = np.where(cc, (1/(Y+.5) + 1/(E+.5))/np.log(2)**2 + .05**2, 0)
            call[lo:hi, b] = cc
    del p, mass, drow
    for s in range(S):
        cc = call[s]
        if cc.any():
            y[s, cc] -= np.median(y[s, cc])
    neighbors, image_ok = morphology_neighbors(d, S)
    eligible = selected = changed = row_eligible = row_selected = 0
    diff_sum = 0.0
    smooth_changed = smooth_selected = 0
    smooth_diff = 0.0
    for s in range(S):
        cc = call[s]
        z = y[s].astype(np.float64)
        vz = v[s].astype(np.float64)
        uniform_z = z.copy(); uniform_v = vz.copy()
        altered_weights = np.zeros(B, bool)
        eligible_bin = np.zeros(B, bool)
        if neighbors[s] is not None:
            ns, weights = neighbors[s]
            # Bound neighbor temporaries to 64 x 1024, not 64 x B.
            for lo in range(0, B, 1024):
                hi = min(B, lo+1024)
                m = call[ns, lo:hi]
                w = weights[:, None] * m
                denom = w.sum(axis=0)
                n = m.sum(axis=0)
                has = (n > 0) & cc[lo:hi]
                a = np.divide(w, denom, out=np.zeros_like(w), where=denom > 0)
                u = np.divide(m, n, out=np.zeros_like(w), where=n > 0)
                yy = y[ns, lo:hi]; vv = v[ns, lo:hi]
                z[lo:hi][has] = .8*y[s, lo:hi][has] + .2*np.sum(a*yy, axis=0)[has]
                vz[lo:hi][has] = .64*v[s, lo:hi][has] + .04*np.sum(a*a*vv, axis=0)[has]
                uniform_z[lo:hi][has] = .8*y[s, lo:hi][has] + .2*np.sum(u*yy, axis=0)[has]
                uniform_v[lo:hi][has] = .64*v[s, lo:hi][has] + .04*np.sum(u*u*vv, axis=0)[has]
                eligible_bin[lo:hi] = has & image_ok[s]
                altered_weights[lo:hi] = has & np.any(np.abs(a-u) > 1e-12, axis=0)
        x = genomic_solve(z, vz, cc, groups)
        xu = genomic_solve(uniform_z, uniform_v, cc, groups) if altered_weights.any() else x
        if not np.all(np.isfinite(x[cc])):
            raise ValueError('nonfinite callable solution')
        output[s] = np.clip(x, -8, 8)
        e = eligible_bin
        eligible += int(e.sum()); selected += int((altered_weights & e).sum())
        row_eligible += int(e.any()); row_selected += int((altered_weights & e).any())
        delta = np.abs(output[s].astype(np.float64) - np.clip(xu, -8, 8).astype(np.float32))
        changed += int(np.count_nonzero(delta[e])); diff_sum += float(delta[e].sum())
        sd = np.abs(x[cc] - z[cc])
        smooth_selected += int(cc.sum()); smooth_changed += int(np.count_nonzero(sd > 1e-12)); smooth_diff += float(sd.sum())
    diagnostic('branch_coverage', 0, eligible=row_eligible, selected=row_selected)
    diagnostic('intervention', 0, eligible=eligible, selected=selected, changed=changed, mean_absolute_change=diff_sum/max(eligible,1))
    diagnostic('intervention', 1, eligible=smooth_selected, selected=smooth_selected, changed=smooth_changed, mean_absolute_change=smooth_diff/max(smooth_selected,1))
    return output, call


def _write_abstention(path, shape):
    np.savez_compressed(path, relative_cna=np.zeros(shape, np.float32), callable_mask=np.zeros(shape, bool))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', required=True); ap.add_argument('--output', required=True)
    args = ap.parse_args(argv)
    shape = None
    try:
        with np.load(args.input, allow_pickle=False) as d:
            counts = np.asarray(d['counts'])
            if counts.ndim != 2:
                raise ValueError('counts must be 2-D')
            S, G = counts.shape
            axes = validate_axes(d, G)
            shape = (S, axes[0])
            if counts.dtype.kind not in 'iu':
                raise ValueError('counts must be nonnegative integers')
            for lo in range(0, S, 4096):
                if np.any(counts[lo:lo+4096] < 0):
                    raise ValueError('negative counts')
            mask = bool_mask(d['count_mask'], counts.shape, 'count_mask')
            refs = bool_mask(d['reference_mask'], (S,), 'reference_mask')
            rel, call = estimate_relative_cna(counts, mask, refs, axes, d)
            if rel.shape != shape or call.shape != shape:
                raise ValueError('output shape mismatch')
            np.savez_compressed(args.output, relative_cna=rel, callable_mask=call)
        return 0
    except (ValueError, TypeError, KeyError, OSError, IndexError) as exc:
        print('input/estimator rejected: ' + str(exc), file=sys.stderr)
        if shape is not None:
            _write_abstention(args.output, shape)
        return 2


if __name__ == '__main__':
    sys.exit(main())
