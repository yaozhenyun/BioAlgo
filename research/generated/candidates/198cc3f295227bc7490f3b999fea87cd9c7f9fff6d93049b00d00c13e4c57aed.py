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


def compute_bin_counts(counts, count_mask, gene_to_bin, n_bins, lib_size):
    """Steps 2-3 (proportion domain): pooled bin counts and proportions.

    n_bin[s,b]  = int64 sum of counts over ASSAYED member genes (exact,
                  permutation-invariant under gene-column reordering).
    n_assayed_bin[s,b] = number of assayed member genes.
    prop_sum[s,b] = sum over assayed member genes of u_sg = count/L_s;
                  NaN where the spot has zero depth or no assayed member.
    Live temporaries are (S x bin_genes) per bin, bounded by S*25.
    """
    S = counts.shape[0]
    n_bin = np.zeros((S, n_bins), dtype=np.int64)
    n_assayed_bin = np.zeros((S, n_bins), dtype=np.int64)
    prop_sum = np.full((S, n_bins), np.nan)
    safeL = np.where(lib_size > 0, lib_size, np.nan)
    for b in range(n_bins):
        cols = np.where(gene_to_bin == b)[0]
        if cols.size == 0:
            continue
        c = counts[:, cols].astype(np.int64)
        m = count_mask[:, cols]
        n_bin[:, b] = np.where(m, c, 0).sum(axis=1)
        cnt = m.sum(axis=1).astype(np.int64)
        n_assayed_bin[:, b] = cnt
        with np.errstate(invalid="ignore"):
            u = np.where(m, c / safeL[:, None], np.nan)
            ps = np.nansum(u, axis=1)
        ps[cnt == 0] = np.nan
        prop_sum[:, b] = ps
        del c, m, u
    return n_bin, n_assayed_bin, prop_sum


def gene_ref_proportions(counts, count_mask, lib_size, rows, chunk=2048):
    """q[g] = median over eligible reference rows of u_sg = count/L_s on
    assayed entries; NaN where gene has no finite reference value. Chunked
    over genes so live temporaries are (n_rows x chunk)."""
    G = counts.shape[1]
    q = np.full(G, np.nan)
    sel = rows & (lib_size > 0)
    if not np.any(sel):
        return q
    safeL = lib_size[sel]
    for start in range(0, G, chunk):
        cols = np.arange(start, min(start + chunk, G))
        m = count_mask[np.ix_(sel, cols)]
        c = counts[np.ix_(sel, cols)].astype(np.float64)
        with np.errstate(invalid="ignore"):
            u = np.where(m, c / safeL[:, None], np.nan)
            q[cols] = np.nanmedian(u, axis=0)
        del m, c, u
    return q


def total_ref_mass(count_mask, q, chunk=2048):
    """total_q[s] = sum over assayed genes of spot s of q_g (NaN q treated
    as 0, so never-assayed-in-reference genes do not poison the share)."""
    S, G = count_mask.shape
    total_q = np.zeros(S)
    q0 = np.nan_to_num(q, nan=0.0)
    for start in range(0, G, chunk):
        cols = np.arange(start, min(start + chunk, G))
        total_q += np.where(count_mask[:, cols], q0[cols], 0.0).sum(axis=1)
    return total_q


def compute_pooled_statistic(counts, count_mask, gene_to_bin, n_bins,
                             lib_size, q, total_q):
    """Pooled proportion statistic (proportion domain -> log2 units).

    p_bin[s,b] = (sum of q_g over ASSAYED member genes) / total_q[s];
    denom[s,b] = L_s * p_bin[s,b];
    e[s,b] = log2((n_bin[s,b]+0.5)/(denom[s,b]+0.5)) where at least one
    member gene is assayed and the denominator is finite and positive.
    Spots with total_q == 0 are wholly uncallable (NaN everywhere).
    """
    S = counts.shape[0]
    e = np.full((S, n_bins), np.nan)
    denom = np.full((S, n_bins), np.nan)
    ok_total = np.isfinite(total_q) & (total_q > 0)
    q0 = np.nan_to_num(q, nan=0.0)
    for b in range(n_bins):
        cols = np.where(gene_to_bin == b)[0]
        if cols.size == 0:
            continue
        m = count_mask[:, cols]
        nass = m.sum(axis=1).astype(np.int64)
        qsum = np.where(m, q0[cols], 0.0).sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            p = np.where(ok_total, qsum / np.where(ok_total, total_q, 1.0),
                         np.nan)
            d = lib_size * p
            nb = np.zeros(S, dtype=np.int64)
            for j in range(cols.size):
                cj = counts[:, cols[j]].astype(np.int64)
                nb += np.where(m[:, j], cj, 0)
            eb = np.log2((nb + 0.5) / (d + 0.5))
        good = (nass > 0) & np.isfinite(d) & (d >= 0)
        e[:, b] = np.where(good, eb, np.nan)
        denom[:, b] = d
        del m, qsum, p, d, eb
    return e, denom


def ref_center(n_bin, denom, rows):
    """Single chosen recentering form (resolves R-ref-center-two-formulas):
    ref_expr[b] = log2((median n_bin over rows, b + 0.5) /
                       (median denom over rows, b + 0.5)).
    Median over the SAME eligible reference row set for both components;
    NaN bins propagate as NaN."""
    B = n_bin.shape[1]
    ref = np.full(B, np.nan)
    if not np.any(rows):
        return ref
    with np.errstate(invalid="ignore", divide="ignore"):
        mn = np.nanmedian(n_bin[rows, :].astype(np.float64), axis=0)
        md = np.nanmedian(denom[rows, :], axis=0)
        ref = np.log2((mn + 0.5) / (md + 0.5))
    return ref


def inferred_reference_rows(prop_sum, lib_size, n_iters=3):
    """Step 5 (proportion domain): trimmed-cohort iteration on bin proportion
    sums. Initialize r_b = median over spots with L>0; iterate 3 times:
    m_s = nanmedian over bins of (prop_sum_sb - r_b); keep the
    ceil(0.5*n_cand) smallest |m_s| spots (lexsort tie-break by spot index).
    Returns the kept-row boolean mask (all-False if no eligible spot)."""
    S, B = prop_sum.shape
    cand = lib_size > 0
    keep = np.zeros(S, dtype=bool)
    if not np.any(cand):
        return keep
    with np.errstate(invalid="ignore"):
        ref = np.nanmedian(prop_sum[cand, :], axis=0)
    n_cohort = max(1, int(np.ceil(0.5 * int(cand.sum()))))
    for _ in range(n_iters):
        with np.errstate(invalid="ignore"):
            r = prop_sum[cand, :] - ref[None, :]
        m = np.nanmedian(r, axis=1)
        m = np.where(np.isfinite(m), m, np.inf)
        keep = cand.copy()
        idx = np.where(cand)[0]
        if idx.size > n_cohort:
            order = np.lexsort((idx, np.abs(m)))
            keep = np.zeros(S, dtype=bool)
            keep[idx[order[:n_cohort]]] = True
        with np.errstate(invalid="ignore"):
            new_ref = np.nanmedian(prop_sum[keep, :], axis=0)
        ref = np.where(np.isfinite(new_ref), new_ref, ref)
    return keep


def reference_rows(prop_sum, ref_mask, lib_size):
    """Single reference-row decision shared by q, p_bin and ref_center.
    Supplied path: R = reference_mask & (lib_size > 0), used when nR >= 3
    (explicit abstention below that: falls back to the inferred trimmed
    cohort). Returns (rows, source, nR)."""
    R = ref_mask & (lib_size > 0)
    nR = int(R.sum())
    if nR >= 3:
        return R, "supplied", nR
    keep = inferred_reference_rows(prop_sum, lib_size)
    return keep, "inferred", nR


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    data = np.load(args.input, allow_pickle=False)
    counts = np.asarray(data["counts"])
    count_mask = np.asarray(data["count_mask"]).astype(bool)
    S, G = counts.shape
    files = data.files
    gene_to_bin = np.asarray(data["gene_to_bin"]).astype(np.int64)
    # Contract: B = len(bin_ids) supplied by the host; fall back to the map
    # maximum only if the axis array is absent.
    if "bin_ids" in files:
        n_bins = int(np.asarray(data["bin_ids"]).shape[0])
    else:
        n_bins = int(gene_to_bin.max()) + 1 if G > 0 else 0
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

    # Step 2: per-spot assayed library size (counts masked by count_mask)
    lib_size = np.where(count_mask, counts, 0).sum(axis=1)

    # Steps 3-6 (proportion domain): pooled bin counts/proportions, one
    # reference-row decision, gene-level reference proportions q, per-spot
    # assayed-share denominators, pooled log2 statistic, and recentering.
    n_bin, n_assayed_bin, prop_sum = compute_bin_counts(
        counts, count_mask, gene_to_bin, n_bins, lib_size)
    ref_rows, ref_source, nR = reference_rows(prop_sum, reference_mask,
                                              lib_size)
    q = gene_ref_proportions(counts, count_mask, lib_size, ref_rows)
    total_q = total_ref_mass(count_mask, q)
    bin_expr, denom = compute_pooled_statistic(
        counts, count_mask, gene_to_bin, n_bins, lib_size, q, total_q)
    ref_expr = ref_center(n_bin, denom, ref_rows & (lib_size > 0))

    with np.errstate(invalid="ignore"):
        raw = bin_expr - ref_expr[None, :]
    eligible = (np.isfinite(raw) & (lib_size > 0)[:, None]
                & np.isfinite(denom))
    n_elig = eligible.sum(axis=1)
    with np.errstate(invalid="ignore"):
        c = np.where(n_elig > 0,
                     np.nanmedian(np.where(eligible, raw, np.nan), axis=1), 0.0)
    rel = np.where(eligible, raw - c[:, None], np.nan)

    callable_mask = ((lib_size > 0)[:, None] & (n_assayed_bin > 0)
                     & np.isfinite(ref_expr)[None, :]
                     & np.isfinite(denom) & (total_q > 0)[:, None])

    # New mechanism (id 4): count-pooled proportion statistic replaces the
    # parent's mean-of-per-gene-log2. Report coverage and the pooled
    # statistic magnitude distribution in log2 units (|e| over selected
    # entries, comparison target 0 log2).
    cand_entries = ((lib_size > 0)[:, None] & (n_assayed_bin > 0)
                    & (total_q > 0)[:, None])
    sel_vals = np.abs(bin_expr[callable_mask])
    # changed: real within-execution difference between the pooled statistic
    # and a per-gene-mean comparator (mean over assayed member genes of
    # log2((c+0.5)/(L+0.5))), counted on callable entries. This measures how
    # much the pooling actually moved the statistic relative to averaging
    # per-gene log2 values; it is not a copy of the selected count.
    changed_cnt = 0
    with np.errstate(invalid="ignore"):
        safeL2 = np.where(lib_size > 0, lib_size, 1.0)
        for b in range(n_bins):
            cols = np.where(gene_to_bin == b)[0]
            if cols.size == 0:
                continue
            cm = callable_mask[:, b]
            if not np.any(cm):
                continue
            m = count_mask[np.ix_(cm, cols)]
            c = counts[np.ix_(cm, cols)].astype(np.float64)
            gmean = np.nanmean(np.where(m, np.log2((c + 0.5)
                                                   / (safeL2[cm][:, None] + 0.5)),
                                         np.nan), axis=1)
            changed_cnt += int(np.sum(np.isfinite(gmean)
                                      & (np.abs(bin_expr[cm, b] - gmean) > 0)))
            del m, c, gmean
    _diag("intervention", 4, selected=int(callable_mask.sum()),
          eligible=int(cand_entries.sum()),
          changed=int(changed_cnt),
          statistic_min=float(sel_vals.min()) if sel_vals.size else 0.0,
          statistic_median=float(np.median(sel_vals)) if sel_vals.size else 0.0,
          statistic_max=float(sel_vals.max()) if sel_vals.size else 0.0,
          threshold=0.0,
          mean_absolute_change=float(sel_vals.mean()) if sel_vals.size else 0.0)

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
            nb_fused = build_neighbors(section_ids, coord_eligible, cz,
                                       img_of, img_feats)
            sp_fused = spatial_smooth(nb_fused, gs)
            diff = np.abs(np.nan_to_num(sp_fused, nan=0.0)
                          - np.nan_to_num(sp_coord, nan=0.0))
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

    # Rows excluded from the spatial stage (spatial_valid_mask=False or
    # non-finite coordinates keep neighbors=None, leaving NaN) retain their
    # RNA-only genomic-smoothed value instead of being replaced by 0.0.
    final = np.where(np.isfinite(final), final, gs)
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
