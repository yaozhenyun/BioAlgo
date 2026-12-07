#!/usr/bin/env python3
"""Robust-medians-hybrid spatial CNA candidate (bin resolution).

CLI: candidate.py --input OBSERVATIONS_NPZ --output PREDICTIONS_NPZ
Implements the accepted specification in experiment.json (selected_id
'robust-medians-hybrid'). Diagnostic stage/field units documented in design.md.
"""

import argparse
import json

import numpy as np

K_NEIGHBORS = 8
HALF_WINDOW = 1
MORPH_WEIGHT = 0.3
COORD_WEIGHT = 0.7
TUMOR_SCORE_SCALE = 0.25
TUMOR_SCORE_MIN_BINS = 10


def _diag(stage, mechanism_id, **fields):
    rec = {"stage": stage, "mechanism_id": mechanism_id}
    rec.update(fields)
    print("[bioalgo-diagnostic] " + json.dumps(rec, separators=(",", ":")))


def _unique_in_order(arr):
    seen, out = set(), []
    for v in arr:
        k = str(v)
        if k not in seen:
            seen.add(k)
            out.append(v)
    return out


def compute_bin_expression(counts, count_mask, gene_to_bin, n_bins, lib_size,
                           n_assayed):
    """Steps 2-3: per-gene log2 normalization aggregated onto host bins.

    norm[s,g] = log2((counts+0.5)/(L[s]+0.5*G_assay[s])); bin_expr[s,b] is the
    unweighted mean over assayed member genes (values sorted before summation
    so sums are bit-stable under gene-column permutation). Unassayed entries
    are NaN. Live temporaries are (S x bin_genes) per bin, bounded by S*25.
    """
    S = counts.shape[0]
    bin_expr = np.full((S, n_bins), np.nan, dtype=np.float64)
    n_obs = np.zeros((S, n_bins), dtype=np.int64)
    denom = lib_size + 0.5 * n_assayed
    ok_denom = denom > 0
    for b in range(n_bins):
        cols = np.where(gene_to_bin == b)[0]
        if cols.size == 0:
            continue
        c = counts[:, cols].astype(np.float64)
        m = count_mask[:, cols]
        with np.errstate(divide="ignore", invalid="ignore"):
            vals = np.log2((c + 0.5) / denom[:, None])
        vals[~m] = np.nan
        vals[~ok_denom, :] = np.nan
        ssum = np.nansum(np.sort(vals, axis=1), axis=1)
        cnt = m.sum(axis=1).astype(np.int64)
        has = cnt > 0
        bin_expr[has, b] = ssum[has] / cnt[has]
        n_obs[:, b] = cnt
        del c, m, vals
    return bin_expr, n_obs


def inferred_reference(bin_expr, lib_size, n_iters=3):
    """Step 5: median initialization plus 3 trimmed-cohort iterations.

    Cohort size = ceil(0.5 * eligible spots); ties in |m[s]| broken by spot
    index (lexsort) so the iteration is deterministic under spot order.
    """
    S, B = bin_expr.shape
    cand = lib_size > 0
    if not np.any(cand):
        return np.full(B, np.nan)
    with np.errstate(invalid="ignore"):
        ref = np.nanmedian(bin_expr[cand, :], axis=0)
    n_cohort = max(1, int(np.ceil(0.5 * int(cand.sum()))))
    for _ in range(n_iters):
        with np.errstate(invalid="ignore"):
            r = bin_expr[cand, :] - ref[None, :]
        m = np.nanmedian(r, axis=1)
        keep = cand.copy()
        idx = np.where(cand)[0]
        if idx.size > n_cohort:
            order = np.lexsort((idx, np.abs(m)))
            keep = np.zeros(S, dtype=bool)
            keep[idx[order[:n_cohort]]] = True
        with np.errstate(invalid="ignore"):
            new_ref = np.nanmedian(bin_expr[keep, :], axis=0)
        ref = np.where(np.isfinite(new_ref), new_ref, ref)
    return ref


def supplied_reference(bin_expr, ref_mask, lib_size):
    """Step 4: per-bin trimmed mean over finite reference entries.

    t = floor(0.1*nR) trimmed from each end; needs >=2 survivors else median
    of finite entries. Returns NaN where no finite reference value exists.
    """
    R = ref_mask & (lib_size > 0)
    nR = int(R.sum())
    B = bin_expr.shape[1]
    ref = np.full(B, np.nan)
    if nR >= 3:
        sub = bin_expr[R, :]
        for b in range(B):
            vals = sub[:, b]
            vals = vals[np.isfinite(vals)]
            if vals.size == 0:
                continue
            t = int(np.floor(0.1 * vals.size))
            if vals.size - 2 * t >= 2:
                ref[b] = float(np.mean(np.sort(vals)[t:vals.size - t]))
            else:
                ref[b] = float(np.median(vals))
    return ref, nR


def genomic_smooth(rel, callable_mask, bin_chromosomes):
    """Step 7: single w=3 running median within each chromosome, over the
    eligible same-chromosome entries only, in supplied bin-axis order."""
    S, B = rel.shape
    out = np.full((S, B), np.nan)
    if bin_chromosomes is None:
        groups = [np.arange(B)]
    else:
        chroms = np.asarray(bin_chromosomes).astype(str)
        groups = [np.where(chroms == ch)[0] for ch in _unique_in_order(chroms)]
    for pos in groups:
        if pos.size == 0:
            continue
        stack = []
        for off in (-1, 0, 1):
            gathered = np.full((S, pos.size), np.nan)
            valid_j = [j for j in range(pos.size) if 0 <= j + off < pos.size]
            for j in valid_j:
                src = pos[j + off]
                col = rel[:, src].copy()
                col[~callable_mask[:, src]] = np.nan
                gathered[:, j] = col
            stack.append(gathered)
        with np.errstate(invalid="ignore"):
            sm = np.nanmedian(np.stack(stack, axis=0), axis=0)
        out[:, pos] = sm
    return out


def zscore(mat):
    mu = np.nanmean(mat, axis=0)
    sd = np.nanstd(mat, axis=0)
    sd = np.where((sd > 0) & np.isfinite(sd), sd, 1.0)
    mu = np.where(np.isfinite(mu), mu, 0.0)
    return (mat - mu[None, :]) / sd[None, :]


def morphology_features(image_rgb, image_coordinates, image_mask):
    """Step 9: 25x25 mean-RGB + darkness 4-vector, z-scored across all
    image-eligible spots (global population; documented in design.md)."""
    idx = np.where(image_mask)[0]
    if image_rgb.size == 0 or idx.size == 0:
        return idx, None
    H, W = image_rgb.shape[0], image_rgb.shape[1]
    img = image_rgb.astype(np.float64)
    half = 12
    feats = np.zeros((idx.size, 4), dtype=np.float64)
    for i, s in enumerate(idx):
        x = int(np.rint(image_coordinates[s, 0]))
        y = int(np.rint(image_coordinates[s, 1]))
        x0, x1 = max(x - half, 0), min(x + half + 1, W)
        y0, y1 = max(y - half, 0), min(y + half + 1, H)
        if x0 >= x1 or y0 >= y1:
            x = min(max(x, 0), W - 1)
            y = min(max(y, 0), H - 1)
            patch = img[y:y + 1, x:x + 1, :]
        else:
            patch = img[y0:y1, x0:x1, :]
        mr = float(patch[..., 0].mean())
        mg = float(patch[..., 1].mean())
        mb = float(patch[..., 2].mean())
        feats[i] = (mr, mg, mb, 300.0 - mr - mg - mb)
    return idx, zscore(feats)


def _knn(dists, k):
    n = dists.shape[1]
    kk = min(k, n)
    if kk < n:
        return np.argpartition(dists, kk - 1, axis=1)[:, :kk]
    return np.arange(n)[None, :].repeat(dists.shape[0], axis=0)


def build_neighbors(section_ids, coord_eligible, coords_z, img_of, img_feats_z,
                    chunk=256):
    """Steps 8-9: exact k=8 neighbor sets within each section among
    coordinate-eligible spots. Image-eligible spots (img_of>=0) use joint
    distance 0.7*coord+0.3*morphology restricted to image-eligible candidates;
    all others use coordinate distance over all eligible candidates. Distances
    computed in float64 blocks of (chunk x candidates)."""
    S = section_ids.shape[0]
    neighbors = [None] * S
    sections = np.asarray(section_ids).astype(str)
    for sec in _unique_in_order(sections):
        sec_idx = np.where((sections == sec) & coord_eligible)[0]
        if sec_idx.size == 0:
            continue
        sec_img = sec_idx[img_of[sec_idx] >= 0] if img_of is not None else sec_idx[:0]
        is_secimg = np.isin(sec_idx, sec_img) if sec_img.size else np.zeros(sec_idx.size, bool)
        for start in range(0, sec_idx.size, chunk):
            block = sec_idx[start:start + chunk]
            d = np.sqrt(((coords_z[block][:, None, :] - coords_z[sec_idx][None, :, :]) ** 2).sum(-1))
            use_img = img_of is not None and np.any(img_of[block] >= 0) and sec_img.size > 0
            if use_img:
                bi = np.where(img_of[block] >= 0)[0]
                ci = np.where(img_of[block] < 0)[0]
                dm_full = np.full((bi.size, sec_idx.size), np.inf)
                pos = np.where(is_secimg)[0]
                gi = img_of[block[bi]]
                dm = np.sqrt(((img_feats_z[gi][:, None, :] - img_feats_z[img_of[sec_img]][None, :, :]) ** 2).sum(-1))
                dm_full[:, pos] = dm
                joint = COORD_WEIGHT * d[bi] + MORPH_WEIGHT * dm_full
                joint[:, ~is_secimg] = np.inf
                nb = _knn(joint, K_NEIGHBORS)
                for r, spot in enumerate(block[bi]):
                    neighbors[spot] = sec_idx[nb[r]]
                if ci.size:
                    nb2 = _knn(d[ci], K_NEIGHBORS)
                    for r, spot in enumerate(block[ci]):
                        neighbors[spot] = sec_idx[nb2[r]]
            else:
                nb = _knn(d, K_NEIGHBORS)
                for r, spot in enumerate(block):
                    neighbors[spot] = sec_idx[nb[r]]
            del d
    return neighbors


def spatial_smooth(neighbors, gs):
    """Step 8: per-(spot,bin) median over {self} U eligible neighbors of the
    genomic-smoothed value (self always included; distance 0)."""
    S, B = gs.shape
    out = np.full((S, B), np.nan)
    for s in range(S):
        nb = neighbors[s]
        if nb is None:
            continue
        with np.errstate(invalid="ignore"):
            out[s, :] = np.nanmedian(gs[nb, :], axis=0)
    return out


def neighbor_weights(nb_coord, coords_z, img_of, img_feats_z):
    """Continuous morphology-weighted fusion weights (experiment.json step 2).

    For each coordinate-eligible spot s and its coordinate neighbor set nb
    (from nb_coord, always containing s itself): w_j = exp(-(0.7*d_coord_sj +
    0.3*d_morph_sj)/median_d) where d_coord/d_morph are Euclidean distances in
    the same z-scored spaces used by build_neighbors. median_d is the median
    of d_coord over that spot's own neighbor set (including the self zero);
    if it is not finite or <= 0 (coincident/degenerate section geometry) all
    weights are 1.0. Edges where either endpoint lacks image features use
    coordinate distance only: w_j = exp(-0.7*d_coord_sj/median_d), matching
    the plan's 'coordinate-distance weights only' rule and avoiding the
    infinite d_morph used only for candidate selection. The self edge has
    both distances 0, hence weight exactly 1.0 = maximal. Weights are
    dimensionless ratios of z-scored distances.
    """
    S = coords_z.shape[0]
    weights = [None] * S
    for s in range(S):
        nb = nb_coord[s]
        if nb is None:
            continue
        dv = coords_z[nb] - coords_z[s][None, :]
        d = np.sqrt((dv * dv).sum(axis=1))
        med = float(np.median(d)) if d.size else 0.0
        w = np.ones(nb.size, dtype=np.float64)
        if np.isfinite(med) and med > 0:
            has_img = (img_of[s] >= 0) if img_of is not None else False
            fs = img_feats_z[img_of[s]] if has_img else None
            cand_img = ((img_of[nb] >= 0) if img_of is not None
                        else np.zeros(nb.size, bool))
            for j in range(nb.size):
                if fs is not None and cand_img[j]:
                    fm = img_feats_z[img_of[nb[j]]] - fs
                    dm = float(np.sqrt((fm * fm).sum()))
                    w[j] = np.exp(-(COORD_WEIGHT * d[j] + MORPH_WEIGHT * dm) / med)
                else:
                    w[j] = np.exp(-COORD_WEIGHT * d[j] / med)
        weights[s] = w
    return weights


def spatial_smooth_weighted(neighbors, weights, gs):
    """Experiment.json step 3 (fused path only): masked weighted mean over
    self+neighbors, out[s,b] = sum_j w_j*gs[j,b]*m_j / sum_j w_j*m_j with m_j
    the finiteness mask of gs[j,b]. Empty denominator (no finite member
    value) yields NaN, exactly matching the parent nanmedian convention;
    downstream rel_out converts non-finite entries to 0.0 as before.
    """
    S, B = gs.shape
    out = np.full((S, B), np.nan)
    for s in range(S):
        nb = neighbors[s]
        w = weights[s]
        if nb is None or w is None:
            continue
        vals = gs[nb, :]
        m = np.isfinite(vals)
        wv = w[:, None] * m
        den = wv.sum(axis=0)
        num = (np.where(m, vals, 0.0) * wv).sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            row = num / den
        out[s, den > 0] = row[den > 0]
    return out


def spatial_smooth_mean(neighbors, gs):
    """Unweighted masked mean over the same coordinate neighbor sets; used
    only for the intervention diagnostic so the reported change isolates the
    effect of the weights rather than median-vs-mean set differences."""
    S, B = gs.shape
    out = np.full((S, B), np.nan)
    for s in range(S):
        nb = neighbors[s]
        if nb is None:
            continue
        vals = gs[nb, :]
        m = np.isfinite(vals)
        cnt = m.sum(axis=0)
        num = np.where(m, vals, 0.0).sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            row = num / cnt
        out[s, cnt > 0] = row[cnt > 0]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    data = np.load(args.input, allow_pickle=False)
    counts = np.asarray(data["counts"])
    count_mask = np.asarray(data["count_mask"]).astype(bool)
    S, G = counts.shape
    gene_to_bin = np.asarray(data["gene_to_bin"]).astype(np.int64)
    n_bins = int(gene_to_bin.max()) + 1 if G > 0 else 0
    files = data.files
    bin_chromosomes = data["bin_chromosomes"] if "bin_chromosomes" in files else None
    reference_mask = (np.asarray(data["reference_mask"]).astype(bool)
                      if "reference_mask" in files else np.zeros(S, dtype=bool))
    section_ids = (np.asarray(data["section_ids"]) if "section_ids" in files
                   else np.zeros(S, dtype=int))
    coordinates = (np.asarray(data["coordinates"], dtype=np.float64)
                   if "coordinates" in files else np.full((S, 2), np.nan))
    image_available = (bool(np.asarray(data["image_available"]).item())
                       if "image_available" in files else False)
    image_mask = (np.asarray(data["image_mask"]).astype(bool)
                  if "image_mask" in files else np.zeros(S, dtype=bool))
    image_rgb = (np.asarray(data["image_rgb"]) if "image_rgb" in files
                 else np.zeros((0, 0, 3), dtype=np.uint8))
    image_coordinates = (np.asarray(data["image_coordinates"], dtype=np.float64)
                         if "image_coordinates" in files
                         else np.full((S, 2), np.nan))
    spatial_valid_mask = (np.asarray(data["spatial_valid_mask"]).astype(bool)
                          if "spatial_valid_mask" in files else np.ones(S, dtype=bool))

    # Step 2: per-spot assayed library size
    lib_size = np.where(count_mask, counts, 0).sum(axis=1)
    n_assayed = count_mask.sum(axis=1).astype(np.float64)

    # Steps 3-6: bin expression, reference, raw ratio, recentering
    bin_expr, n_obs = compute_bin_expression(counts, count_mask, gene_to_bin,
                                             n_bins, lib_size, n_assayed)
    inf_ref = inferred_reference(bin_expr, lib_size)
    sup_ref, nR = supplied_reference(bin_expr, reference_mask, lib_size)
    if nR >= 3:
        ref_expr = np.where(np.isfinite(sup_ref), sup_ref, inf_ref)
        ref_source = "supplied"
    else:
        ref_expr = inf_ref
        ref_source = "inferred"

    with np.errstate(invalid="ignore"):
        raw = bin_expr - ref_expr[None, :]
    eligible = np.isfinite(raw) & (lib_size > 0)[:, None]
    n_elig = eligible.sum(axis=1)
    with np.errstate(invalid="ignore"):
        c = np.where(n_elig > 0,
                     np.nanmedian(np.where(eligible, raw, np.nan), axis=1), 0.0)
    rel = np.where(eligible, raw - c[:, None], np.nan)

    callable_mask = ((lib_size > 0)[:, None] & (n_obs > 0)
                     & np.isfinite(ref_expr)[None, :])

    fin = np.isfinite(ref_expr)
    if fin.any():
        med = float(np.median(ref_expr[fin]))
        mad = float(np.median(np.abs(ref_expr[fin] - med)))
    else:
        med = mad = 0.0
    _diag("baseline", 0, reference_count=int(nR), genes=int(n_bins),
          median=med, mad=mad, zero_genes=int((~fin).sum()))

    # Step 7: genomic smoothing (single w=3 running median)
    gs = genomic_smooth(rel, callable_mask, bin_chromosomes)
    n_smooth = int(np.sum(np.isfinite(gs)))
    fin_row = np.isfinite(gs).sum(axis=1)
    if fin_row.any():
        own = float(np.nanmedian(fin_row[fin_row > 0]))
    else:
        own = 0.0
    _diag("smoothing", 1, entries=n_smooth, median_neighbors=own,
          half_window=HALF_WINDOW)

    # Steps 8-9: spatial smoothing and H&E fusion (activation: at least one
    # coordinate-eligible same-section spot). Emitted stage is the spatial
    # (or fused) value; otherwise the genomic-smoothed value is emitted.
    coord_eligible = (np.all(np.isfinite(coordinates), axis=1) & spatial_valid_mask)
    final = gs
    if np.any(coord_eligible):
        cz = np.full((S, 2), np.nan)
        cz[coord_eligible] = zscore(coordinates[coord_eligible])
        use_image = (image_available and bool(image_mask.any())
                     and image_rgb.size > 0 and image_rgb.shape[0] > 0)
        img_idx, img_feats = None, None
        if use_image:
            img_idx, img_feats = morphology_features(image_rgb, image_coordinates,
                                                     image_mask)
            use_image = img_feats is not None and img_idx.size > 0
        nb_coord = build_neighbors(section_ids, coord_eligible, cz, None, None)
        sp_coord = spatial_smooth(nb_coord, gs)
        if use_image:
            img_of = -np.ones(S, dtype=np.int64)
            img_of[img_idx] = np.arange(img_idx.size)
            # Continuous morphology-weighted smoothing over the coordinate
            # neighbor sets (experiment.json steps 2-3): weights from H&E
            # similarity replace the parent's hard fused neighbor-set choice.
            wts = neighbor_weights(nb_coord, cz, img_of, img_feats)
            sp_fused = spatial_smooth_weighted(nb_coord, wts, gs)
            sp_mean = spatial_smooth_mean(nb_coord, gs)
            # Diagnostic isolates the weighting: weighted mean vs unweighted
            # mean over the identical neighbor sets (review RecDiag).
            diff = np.abs(np.nan_to_num(sp_fused, nan=0.0)
                          - np.nan_to_num(sp_mean, nan=0.0))
            changed = int(np.sum(np.any((diff > 0) & coord_eligible[:, None], axis=1)))
            _diag("intervention", 2, selected=int(img_idx.size),
                  eligible=int(coord_eligible.sum()), changed=changed,
                  statistic_min=float(diff.min()),
                  statistic_median=float(np.median(diff)),
                  statistic_max=float(diff.max()), threshold=0.0,
                  mean_absolute_change=float(diff.mean()))
            final = sp_fused
        else:
            final = sp_coord

    rel_out = np.where(np.isfinite(final), final, 0.0)

    _diag("branch_coverage", 3, selected=1, eligible=int(S))

    # Step 11: optional tumor_score (relative-amplitude index in [0,1], not a
    # calibrated malignancy probability)
    n_callable = callable_mask.sum(axis=1)
    tumor = np.full(S, np.nan)
    ok = n_callable >= TUMOR_SCORE_MIN_BINS
    if np.any(ok):
        with np.errstate(invalid="ignore"):
            med_abs = np.nanmedian(np.abs(np.where(callable_mask, rel_out, np.nan)),
                                   axis=1)
        tumor[ok] = np.clip(med_abs[ok] / TUMOR_SCORE_SCALE, 0.0, 1.0)

    np.savez_compressed(args.output,
                        relative_cna=rel_out.astype(np.float64),
                        callable_mask=callable_mask.astype(bool),
                        tumor_score=tumor.astype(np.float64))


if __name__ == "__main__":
    main()
