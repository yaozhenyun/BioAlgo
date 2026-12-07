#!/usr/bin/env python3
"""Robust median bin-smoothing candidate with optional H-and-E-gated edges.

Implements accepted experiment 'alt-robust-median-bin-smoothing-he'.
All scientific definitions follow experiment.json algorithm_steps.
"""
import argparse
import sys

import numpy as np

GENE_CHUNK_BYTES = 64 * 1024 * 1024
K_NEIGHBORS = 8
SMOOTH_W = 0.4
PATCH_HALF = 8  # 16x16 patch
RHO_GATE = 0.5
RECENTER_GUARD = 0.25


def diag(stage, **fields):
    rec = {"stage": stage}
    rec.update(fields)
    items = ",".join("%s:%s" % (k, v) for k, v in rec.items())
    print("[bioalgo-diagnostic] {%s}" % items, file=sys.stderr)


def _get(d, key, default=None):
    return d[key] if key in d else default


def normalize_and_aggregate(counts, count_mask, gene_to_bin, n_bins):
    """Chunked gene normalization + exact bin aggregation (steps 2-3)."""
    counts = np.asarray(counts)
    count_mask = np.asarray(count_mask, dtype=bool)
    gene_to_bin = np.asarray(gene_to_bin, dtype=np.int64)
    S, G = counts.shape
    depth = np.where(count_mask, counts.astype(np.float64), 0.0).sum(axis=1)
    bin_sum = np.zeros((S, n_bins), dtype=np.float64)
    n_assayed = np.zeros((S, n_bins), dtype=np.int64)
    if S == 0 or G == 0:
        Y = np.full((S, n_bins), np.nan)
        return Y, n_assayed, depth
    denom = np.log2(depth + 1.0)
    c_g = max(1, int(GENE_CHUNK_BYTES // (S * 8)))
    for g0 in range(0, G, c_g):
        g1 = min(G, g0 + c_g)
        c = counts[:, g0:g1].astype(np.float64)
        m = count_mask[:, g0:g1]
        y = np.log2(c + 1.0) - denom[:, None]
        y = np.where(m, y, 0.0)
        mb = m.astype(np.int64)
        gbin = gene_to_bin[g0:g1]
        for b in np.unique(gbin):
            cols = np.nonzero(gbin == b)[0]
            bin_sum[:, b] += y[:, cols].sum(axis=1)
            n_assayed[:, b] += mb[:, cols].sum(axis=1)
        del y, mb, c, m
    Y = np.where(n_assayed > 0, bin_sum / np.maximum(n_assayed, 1), np.nan)
    return Y, n_assayed, depth


def inferred_anchor(Y, n_assayed, depth):
    """Step 4(b): 25th-percentile diploid anchor over positive-depth assayed
    spots; re-centered to median 0 over defined entries."""
    S, B = Y.shape
    r = np.full(B, np.nan)
    pos = depth > 0
    for b in range(B):
        elig = pos & (n_assayed[:, b] > 0)
        if elig.any():
            r[b] = np.percentile(Y[elig, b], 25)
    defined = np.isfinite(r)
    if defined.any():
        r[defined] -= np.median(r[defined])
    return r


def build_sections(section_ids):
    secs = {}
    for i, s in enumerate(np.asarray(section_ids)):
        secs.setdefault(str(s), []).append(i)
    return {k: np.asarray(v, dtype=np.int64) for k, v in secs.items()}


def extract_patches(image_rgb, image_coordinates, image_mask, coord_ok):
    """Mean-centered 16x16 RGB patch vectors; None where unusable."""
    S = len(image_coordinates)
    H, W = image_rgb.shape[0], image_rgb.shape[1]
    if H < 2 * PATCH_HALF or W < 2 * PATCH_HALF:
        return [None] * S  # image too small for one 16x16 patch
    patches = [None] * S
    use = image_mask & coord_ok
    img = image_rgb.astype(np.float64)
    for s in np.nonzero(use)[0]:
        cx = int(np.rint(image_coordinates[s, 0]))
        cy = int(np.rint(image_coordinates[s, 1]))
        x0 = max(0, min(cx - PATCH_HALF, W - 2 * PATCH_HALF))
        y0 = max(0, min(cy - PATCH_HALF, H - 2 * PATCH_HALF))
        p = img[y0:y0 + 2 * PATCH_HALF, x0:x0 + 2 * PATCH_HALF, :]
        v = p.reshape(-1)
        patches[s] = v - v.mean()
    return patches


def cosine(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0.0 or nb == 0.0:
        return 1.0
    return float(np.dot(a, b) / (na * nb))


def neighbor_sets(coordinates, coord_ok, depth, section_ids, image_available,
                  image_rgb, image_coordinates, image_mask):
    '''Step 6: per-section exact k=8 neighbors with optional H-and-E gating.

    Gating is applied to the FULL same-section candidate ranking before
    selection (experiment step 6): edges failing rho<RHO_GATE are removed
    from the eligible set and k-prime<=8 nearest remaining neighbors are
    re-selected exactly, so a gated spot can keep neighbors ranked 9th+.
    '''
    S = coordinates.shape[0]
    neigh = [np.empty(0, dtype=np.int64) for _ in range(S)]
    if S == 0:
        return neigh, 0, 0, 0.0
    pos = (depth > 0) & coord_ok
    patches = None
    if image_available and image_rgb.size > 0 and image_mask.any():
        patches = extract_patches(image_rgb, image_coordinates, image_mask,
                                  coord_ok)
    gated_seen, gated_removed, rho_vals = 0, 0, []
    for _, idx in build_sections(section_ids).items():
        elig = np.sort(idx[pos[idx]])
        n = len(elig)
        if n < 2:
            continue
        P = coordinates[elig].astype(np.float64)
        step = max(1, int(8 * 1024 * 1024 // (8 * max(n, 1))))
        kk = min(K_NEIGHBORS, n - 1)
        for i0 in range(0, n, step):
            i1 = min(n, i0 + step)
            d = np.sqrt(((P[i0:i1, None, :] - P[None, :, :]) ** 2).sum(-1))
            d[np.arange(i0, i1), np.arange(i0, i1)] = np.inf
            ordn = np.argsort(d, kind="stable", axis=-1)  # ties: lower index
            del d
            for ci in range(i1 - i0):
                li = i0 + ci
                s = elig[li]
                keep = []
                for t_local in ordn[ci]:
                    if len(keep) >= kk:
                        break
                    t = elig[t_local]
                    if patches is not None and patches[s] is not None \
                            and patches[t] is not None:
                        rho = cosine(patches[s], patches[t])
                        gated_seen += 1
                        rho_vals.append(rho)
                        if rho < RHO_GATE:
                            gated_removed += 1
                            continue
                    keep.append(int(t))
                neigh[s] = np.asarray(keep, dtype=np.int64)
            del ordn
    mean_rho = float(np.mean(rho_vals)) if rho_vals else 0.0
    return neigh, gated_seen, gated_removed, mean_rho


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    d = np.load(args.input, allow_pickle=False)

    counts = np.asarray(d["counts"])
    count_mask = np.asarray(d["count_mask"]).astype(bool)
    S, G = counts.shape
    gene_to_bin = np.asarray(d["gene_to_bin"], dtype=np.int64)
    B = len(np.asarray(d["bin_ids"]))
    reference_mask = np.asarray(_get(d, "reference_mask",
                                     np.zeros(S, dtype=bool))).astype(bool)
    coordinates = np.asarray(_get(d, "coordinates",
                                  np.zeros((S, 2), dtype=np.float64)),
                             dtype=np.float64)
    image_available = bool(np.asarray(_get(d, "image_available",
                                           False)).all())
    image_rgb = np.asarray(_get(d, "image_rgb",
                                np.zeros((0, 0, 3), np.uint8)))
    image_coordinates = np.asarray(
        _get(d, "image_coordinates", np.zeros((S, 2), dtype=np.float64)),
        dtype=np.float64)
    image_mask = np.asarray(_get(d, "image_mask",
                                 np.zeros(S, dtype=bool))).astype(bool)
    spatial_valid = np.asarray(_get(d, "spatial_valid_mask",
                                    np.ones(S, dtype=bool))).astype(bool)
    section_ids = np.asarray(_get(d, "section_ids",
                                  np.zeros(S, dtype=np.int64)))

    relative = np.zeros((S, B), dtype=np.float64)
    callable_mask = np.zeros((S, B), dtype=bool)
    tumor_score = np.full(S, 0.5, dtype=np.float64)

    if S > 0 and G > 0 and B > 0:
        Y, n_assayed, depth = normalize_and_aggregate(
            counts, count_mask, gene_to_bin, B)

        refs = np.nonzero(reference_mask)[0]
        if len(refs) > 0:
            r, n_excl, estats = reference_profile(Y, n_assayed, depth, refs)
            diag("intervention", mechanism_id=1, selected=int(n_excl),
                 eligible=int(len(refs)), changed=int(n_excl),
                 statistic_min=estats[0], statistic_median=estats[1],
                 statistic_max=estats[2], threshold=estats[3],
                 mean_absolute_change=float(estats[4]))
        else:
            r = inferred_anchor(Y, n_assayed, depth)
        dm = np.isfinite(r)
        if dm.any():
            diag("baseline", mechanism_id=2 if len(refs) == 0 else 1,
                 reference_count=int(len(refs)), genes=int(dm.sum()),
                 median=float(np.median(r[dm])),
                 mad=float(np.median(np.abs(r[dm] - np.median(r[dm])))),
                 zero_genes=int((~dm).sum()))

        r_defined = dm[None, :]
        pre_callable = (n_assayed > 0) & (depth[:, None] > 0) & r_defined
        L0 = np.where(pre_callable, Y - r[None, :], np.nan)

        coord_ok = spatial_valid & np.isfinite(coordinates).all(axis=1)
        neigh, gseen, grem, mrho = neighbor_sets(
            coordinates, coord_ok, depth, section_ids, image_available,
            image_rgb, image_coordinates, image_mask)
        if gseen > 0:
            diag("intervention", mechanism_id=0, selected=int(gseen),
                 eligible=int(gseen), changed=int(grem),
                 statistic_min=0.0, statistic_median=mrho,
                 statistic_max=1.0, threshold=float(RHO_GATE),
                 mean_absolute_change=mrho)

        nentries = 0
        wsum = 0.0
        nsmoothed = 0
        for s in range(S):
            mrow = pre_callable[s]
            if not mrow.any():
                continue
            row = L0[s]
            nb = neigh[s]
            if len(nb) == 0:
                out = row
            else:
                Ln = L0[nb]
                fin = np.isfinite(Ln)
                cnt = fin.sum(axis=0)
                nsum = np.where(fin, Ln, 0.0).sum(axis=0)
                has = cnt > 0
                nbmean = np.where(has, nsum / np.maximum(cnt, 1), 0.0)
                out = np.where(has,
                               (1 - SMOOTH_W) * row + SMOOTH_W * nbmean, row)
                nsmoothed += int(has.sum())
            rel_row = np.where(mrow, out, 0.0)
            med = float(np.median(rel_row[mrow]))
            if abs(med) > RECENTER_GUARD:
                rel_row = np.where(mrow, rel_row - med, rel_row)
            relative[s] = rel_row
            callable_mask[s] = mrow
            nentries += int(mrow.sum())
            wsum += (1 - SMOOTH_W) * float(mrow.sum())
        if nentries > 0:
            nbcounts = [len(neigh[s]) for s in range(S)
                        if callable_mask[s].any()]
            med_nb = float(np.median(nbcounts)) if nbcounts else 0.0
            diag("smoothing", mechanism_id=3, entries=int(nentries),
                 mean_own_weight=float(wsum / nentries),
                 median_neighbors=med_nb, half_window=0.0,
                 tau=0.0)

        m_s = np.zeros(S)
        for s in range(S):
            if callable_mask[s].any():
                m_s[s] = np.median(np.abs(relative[s][callable_mask[s]]))
        mad_all = 1.4826 * float(np.median(m_s))
        if mad_all > 0:
            q = float(np.percentile(m_s, 75))
            tumor_score = 1.0 / (1.0 + np.exp(-((m_s - q) / mad_all)))

    relative[~np.isfinite(relative)] = 0.0
    np.savez_compressed(args.output, relative_cna=relative,
                        callable_mask=callable_mask, tumor_score=tumor_score)


def reference_profile(Y, n_assayed, depth, refs):
    """Step 4(a) supplied-reference robust profile with MAD guard."""
    S, B = Y.shape

    def per_bin_median(idx):
        r = np.full(B, np.nan)
        for b in range(B):
            ok = idx[n_assayed[idx, b] > 0]
            if len(ok) > 0:
                r[b] = np.median(Y[ok, b])
        return r

    r = per_bin_median(refs)
    n_excl = 0
    mean_abs_change = 0.0
    stats = (0.0, 0.0, 0.0, 0.0, 0.0)
    if len(refs) >= 2:
        defined = np.isfinite(r)
        e = np.full(len(refs), np.nan)
        for j, s in enumerate(refs):
            dom = (n_assayed[s, :] > 0) & defined
            if dom.any():
                e[j] = np.median(np.abs(Y[s, dom] - r[dom]))
        fin = np.isfinite(e)
        if fin.sum() >= 2:
            med = float(np.median(e[fin]))
            mad = float(np.median(np.abs(e[fin] - med)))
            thr = med + 3.0 * mad
            excl = fin & (e > thr)
            stats = (float(np.min(e[fin])), med, float(np.max(e[fin])), thr,
                     med)
            if excl.all():
                excl[:] = False
            n_excl = int(excl.sum())
            if n_excl > 0:
                r2 = per_bin_median(refs[~excl])
                both = np.isfinite(r) & np.isfinite(r2)
                if both.any():
                    mean_abs_change = float(
                        np.mean(np.abs(r2[both] - r[both])))
                r = r2
    elif len(refs) == 1:
        miss = ~np.isfinite(r)
        if miss.any():
            ra = inferred_anchor(Y, n_assayed, depth)
            r[miss] = ra[miss]
    return r, n_excl, stats


if __name__ == "__main__":
    main()
