#!/usr/bin/env python3
"""Hybrid robust bin-smoothing CNA candidate (alt-D-hybrid-robust-bin-smoothing-he).

Estimates relative_cna[spot,bin] = log2 relative expression vs a robust reference,
per the accepted experiment specification. RNA-only path; optional H&E morphology
reweighting of a fixed K=6 same-section nearest-neighbor smoother.
"""

import argparse
import json
import math
import warnings

import numpy as np

warnings.filterwarnings("ignore", category=RuntimeWarning)

EPS = 1e-3
K_NEIGHBORS = 6
OWN_WEIGHT = 0.6
RNA_WEIGHT_FLOOR = 0.05
SPLIT_T = 3.0
MAX_SPLITS_PER_CHROM = 50
PATCH_HALF = 15  # 31x31 patch


def _diag(record):
    print("[bioalgo-diagnostic] " + json.dumps(record), flush=True)


def _load_array(zf, key, default=None):
    if key in zf.files:
        return np.asarray(zf[key])
    return default


def _nanmedian_cols(mat, valid):
    """Per-column median over valid entries; NaN where none."""
    with_vals = np.where(valid, mat, np.nan)
    cnt = valid.sum(axis=0)
    out = np.full(mat.shape[1], np.nan, dtype=np.float64)
    pos = cnt > 0
    if np.any(pos):
        out[pos] = np.nanmedian(with_vals[:, pos], axis=0)
    return out


def _normalize(counts, count_mask, gene_to_bin, bin_gene_counts):
    """Steps 2-3: exact integer bin accumulation, chunked over gene columns."""
    S, G = counts.shape
    B = int(np.max(gene_to_bin)) + 1 if G > 0 else 0
    binsum = np.zeros((S, B), dtype=np.float64)
    n_assayed = np.zeros((S, B), dtype=np.int64)
    lib = np.zeros(S, dtype=np.float64)
    C = int(min(G, 20000)) if G > 0 else 0
    for a in range(0, G, max(C, 1)):
        b = min(a + C, G)
        gb = gene_to_bin[a:b]
        m = count_mask[:, a:b]
        cm = counts[:, a:b]
        for u in np.unique(gb):
            u = int(u)
            cols = np.where(gb == u)[0]
            vals = cm[:, cols].astype(np.float64) * m[:, cols]
            s = vals.sum(axis=1)
            binsum[:, u] += s
            n_assayed[:, u] += m[:, cols].sum(axis=1)
            lib += s
        del gb, m, cm, vals, s
    scale = 1e6 / np.maximum(lib, 1.0)
    gene_scale = 25.0 / np.maximum(np.asarray(bin_gene_counts, dtype=np.float64), 1.0)
    X = binsum * scale[:, None] * gene_scale[None, :]
    X_defined = n_assayed > 0
    X[~X_defined] = np.nan
    return X, X_defined, n_assayed, lib


def _reweight_reference(X, X_defined, rows):
    """Per-bin iterative reweighting inside an already-selected reference subset.

    R_b^(0) is the per-bin median over the selected rows. Then T=5 iterations:
    d_ib = P_ib - R_b (P_ib is the existing _normalize X operand, same units);
    sigma_b = 1.4826 * median|d_ib| over finite entries, floored at 1e-6
    (degeneracy guard, not an operating scale);
    w_ib = min(1, 3*sigma_b/|d_ib|), 0 for non-finite d_ib;
    R_b_next = sum_i w_ib*P_ib / sum_i w_ib.
    Bins whose R_b^(0) is NaN stay NaN; bins with <2 finite P_ib keep R_b^(0);
    an empty weight denominator keeps the previous R_b.
    Returns (R, diag) with diag=None when iteration did not run.
    """
    rows = np.asarray(rows, dtype=int)
    sub = X[rows]
    sub_def = np.isfinite(sub) & X_defined[rows]
    R = _nanmedian_cols(sub, sub_def)
    if rows.size < 2 or not np.any(np.isfinite(R)):
        return R, None
    R0 = R.copy()
    B = X.shape[1]
    finite_cnt = sub_def.sum(axis=0)
    eligible = int(finite_cnt.sum())
    downw = np.zeros((rows.size, B), dtype=bool)
    dw_weights = []
    for _ in range(5):
        Rf = np.isfinite(R)
        d = sub - R[None, :]
        fin = sub_def & Rf[None, :]
        ad = np.where(fin, np.abs(d), np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sigma = 1.4826 * np.nanmedian(ad, axis=0)
        sigma = np.maximum(np.where(np.isfinite(sigma), sigma, 0.0), 1e-6)
        with np.errstate(divide="ignore", invalid="ignore"):
            w = np.where(fin, np.minimum(1.0, 3.0 * sigma[None, :] / np.abs(d)), 0.0)
        w = np.where(np.isfinite(w), w, 0.0)
        m = fin & (w < 1.0)
        downw |= m
        if np.any(m):
            dw_weights.extend(float(v) for v in w[m])
        num = (np.where(fin, w * np.where(sub_def, sub, 0.0), 0.0)).sum(axis=0)
        den = (np.where(fin, w, 0.0)).sum(axis=0)
        upd = (den > 0) & (finite_cnt >= 2) & Rf
        Rn = R.copy()
        if np.any(upd):
            Rn[upd] = num[upd] / den[upd]
        R = Rn
    changed_bins = int(np.sum(np.isfinite(R) & np.isfinite(R0) & (R != R0)))
    diff = np.where(np.isfinite(R) & np.isfinite(R0), np.abs(R - R0), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mabs = float(np.nanmedian(diff)) if np.any(np.isfinite(diff)) else 0.0
    diag = {
        "stage": "intervention",
        "mechanism_id": 2,
        "selected": int(downw.sum()),
        "eligible": eligible,
        "changed": changed_bins,
        "statistic_min": float(np.min(dw_weights)) if dw_weights else 0.0,
        "statistic_median": float(np.median(dw_weights)) if dw_weights else 0.0,
        "statistic_max": float(np.max(dw_weights)) if dw_weights else 0.0,
        "threshold": 1.0,
        "mean_absolute_change": mabs,
    }
    return R, diag


def _estimate_reference(X, X_defined, reference_mask):
    """Step 4: robust reference profile r[b] (NaN = undefined)."""
    S, B = X.shape
    ref_idx = np.where(reference_mask)[0]
    if ref_idx.size >= 1:
        Xr = X[ref_idx]
        r0 = _nanmedian_cols(Xr, X_defined[ref_idx])
        if np.any(np.isfinite(r0)):
            ok = np.isfinite(r0)
            ratio = np.where(
                np.isfinite(Xr) & ok[None, :],
                np.abs(np.log2((Xr + EPS) / (r0[None, :] + EPS))),
                np.nan,
            )
            d = np.nanmedian(ratio, axis=1)
            d = np.where(np.isfinite(d), d, np.inf)
            keep = ref_idx
            if ref_idx.size >= 8:
                n_drop = int(math.floor(0.25 * ref_idx.size))
                if n_drop > 0:
                    order = np.argsort(d, kind="stable")
                    keep = ref_idx[order[: ref_idx.size - n_drop]]
            r, diag = _reweight_reference(X, X_defined, keep)
            if np.any(np.isfinite(r)):
                if diag is not None:
                    _diag(diag)
                return r, True
    if S == 1:
        return X[0].copy(), False
    m = _nanmedian_cols(X, X_defined)
    dev = np.where(
        np.isfinite(X) & np.isfinite(m[None, :]),
        np.abs(X - m[None, :]),
        np.nan,
    )
    dev_s = np.nanmedian(dev, axis=1)
    dev_s = np.where(np.isfinite(dev_s), dev_s, np.inf)
    n_sel = max(1, int(math.ceil(S / 4.0)))
    order = np.argsort(dev_s, kind="stable")
    cand = order[:n_sel]
    r, diag = _reweight_reference(X, X_defined, cand)
    if diag is not None:
        _diag(diag)
    return r, False


def _recenter(y, bin_chromosomes):
    """Step 6: per-spot per-chromosome median recentering."""
    S = y.shape[0]
    z = y.copy()
    genome = np.nanmedian(y, axis=1)
    fallback = np.where(np.isfinite(genome), genome, 0.0)
    for ch in np.unique(bin_chromosomes):
        cols = np.where(bin_chromosomes == ch)[0]
        sub = y[:, cols]
        cnt = np.isfinite(sub).sum(axis=1)
        c = np.full(S, np.nan)
        good = cnt >= 3
        if np.any(good):
            c[good] = np.nanmedian(sub[good], axis=1)
        c = np.where(np.isfinite(c), c, fallback)
        z[:, cols] = sub - c[:, None]
    return z


def _segment_values(vals):
    """Greedy CBS on one spot's ordered finite z values (step 7)."""
    n = vals.shape[0]
    out = np.empty(n, dtype=np.float64)
    splits = [0]

    def process(p, q):
        m = q - p
        if m < 6 or splits[0] >= MAX_SPLITS_PER_CHROM:
            out[p:q] = np.median(vals[p:q])
            return
        cs = np.cumsum(vals[p:q])
        cs2 = np.cumsum(vals[p:q] ** 2)
        js = np.arange(3, m - 2)
        if js.size == 0:
            out[p:q] = np.median(vals[p:q])
            return
        sl = cs[js - 1]
        sl2 = cs2[js - 1]
        sr = cs[-1] - sl
        sr2 = cs2[-1] - sl2
        ml = sl / js
        mr = sr / (m - js)
        vl = np.maximum(sl2 / js - ml ** 2, 0.0)
        vr = np.maximum(sr2 / (m - js) - mr ** 2, 0.0)
        t = np.abs(ml - mr) / np.sqrt(vl + vr + 1e-6)
        best = int(np.argmax(t))
        if t[best] >= SPLIT_T and splits[0] < MAX_SPLITS_PER_CHROM:
            j = int(js[best])
            splits[0] += 1
            process(p, p + j)
            process(p + j, q)
        else:
            out[p:q] = np.median(vals[p:q])

    process(0, n)
    return out


def _segment(z, bin_chromosomes):
    """Step 7 over all spots."""
    S, B = z.shape
    seg = z.copy()
    for ch in np.unique(bin_chromosomes):
        cols = np.where(bin_chromosomes == ch)[0]
        sub = z[:, cols]
        for s in range(S):
            fin = np.isfinite(sub[s])
            if fin.sum() < 6:
                continue
            vals = sub[s, fin]
            seg[s, cols[fin]] = _segment_values(vals)
    return seg


def _color_hist(image_rgb, x, y):
    """27-bin (3x3x3) L1-normalized RGB histogram of a clipped 31x31 patch."""
    H, W = image_rgb.shape[0], image_rgb.shape[1]
    xi = int(round(float(x)))
    yi = int(round(float(y)))
    x0, x1 = max(0, xi - PATCH_HALF), min(W, xi + PATCH_HALF + 1)
    y0, y1 = max(0, yi - PATCH_HALF), min(H, yi + PATCH_HALF + 1)
    if x1 <= x0 or y1 <= y0:
        return None
    patch = image_rgb[y0:y1, x0:x1, :].astype(np.int64)
    q = np.minimum(patch // 86, 2)
    idx = q[:, :, 0] * 9 + q[:, :, 1] * 3 + q[:, :, 2]
    h = np.bincount(idx.ravel(), minlength=27).astype(np.float64)
    tot = h.sum()
    if tot <= 0:
        return None
    return h / tot


def _rna_similarity_weights(seg, s, nb, bin_chromosomes):
    """RNA profile-similarity neighbor weights for spot s vs neighbors nb.

    corr[s,t] = median over chromosomes of the Pearson correlation of
    seg[s, cols] vs seg[t, cols] on jointly finite columns (chromosomes with
    >= 6 jointly finite bins); fallback 0 when no chromosome yields a defined
    correlation. Weight = max(corr, 0)^2, floored at 0.05. Computed from
    post-segmentation, pre-smoothing seg values only (never outputs/truth).
    """
    k = nb.shape[0]
    per_chrom = [[] for _ in range(k)]
    a_row = seg[s, :]
    for ch in np.unique(bin_chromosomes):
        cols = np.where(bin_chromosomes == ch)[0]
        a = a_row[cols]
        bmat = seg[nb][:, cols]
        mask = np.isfinite(a)[None, :] & np.isfinite(bmat)
        n = mask.sum(axis=1)
        good = n >= 6
        if not np.any(good):
            continue
        a0 = np.where(np.isfinite(a), a, 0.0)
        b0 = np.where(np.isfinite(bmat), bmat, 0.0)
        am = (mask * a0[None, :]).sum(axis=1) / np.maximum(n, 1)
        bm = (mask * b0).sum(axis=1) / np.maximum(n, 1)
        da = np.where(mask, a0[None, :] - am[:, None], 0.0)
        db = np.where(mask, b0 - bm[:, None], 0.0)
        cov = (mask * da * db).sum(axis=1) / np.maximum(n - 1, 1)
        va = (mask * da * da).sum(axis=1) / np.maximum(n - 1, 1)
        vb = (mask * db * db).sum(axis=1) / np.maximum(n - 1, 1)
        den = np.sqrt(np.maximum(va, 0.0) * np.maximum(vb, 0.0))
        with np.errstate(divide="ignore", invalid="ignore"):
            corr = np.where((good) & (den > 0), cov / np.maximum(den, 1e-300), np.nan)
        for j in np.where(good)[0]:
            c = corr[j]
            if np.isfinite(c):
                per_chrom[j].append(float(c))
    weights = np.full(k, RNA_WEIGHT_FLOOR, dtype=np.float64)
    for j in range(k):
        if per_chrom[j]:
            c = float(np.median(np.asarray(per_chrom[j])))
            weights[j] = max(RNA_WEIGHT_FLOOR, max(c, 0.0) ** 2)
    return weights


def _smoothing(seg, section_ids, coordinates, spatial_valid, image_available,
               image_rgb, image_coordinates, image_mask, bin_chromosomes):
    """Steps 8-9: K=6 same-section nearest-neighbor smoothing, optional H&E weights."""
    S, B = seg.shape
    w = seg.copy()
    if spatial_valid is None:
        spatial_valid = np.all(np.isfinite(coordinates), axis=1)
    else:
        spatial_valid = np.asarray(spatial_valid, dtype=bool) & np.all(
            np.isfinite(coordinates), axis=1
        )

    hists = [None] * S
    he_active = False
    if (
        image_available
        and image_rgb is not None
        and image_rgb.ndim == 3
        and image_rgb.shape[0] > 0
        and image_rgb.shape[1] > 0
        and image_mask is not None
        and np.any(image_mask)
    ):
        for s in range(S):
            if not image_mask[s]:
                continue
            xc = image_coordinates[s]
            if not np.all(np.isfinite(xc)):
                continue
            h = _color_hist(image_rgb, xc[0], xc[1])
            if h is not None:
                hists[s] = h
        he_active = any(h is not None for h in hists)

    entries = 0
    neigh_counts = []
    he_eligible = 0
    he_selected = 0
    he_changed = 0
    he_stat_vals = []
    he_abs_changes = []
    rna_eligible = 0
    rna_selected = 0
    rna_changed = 0
    rna_stat_vals = []
    rna_abs_changes = []

    for sec in np.unique(section_ids):
        members = np.where(section_ids == sec)[0]
        valid = members[spatial_valid[members]]
        if valid.size < 2:
            continue
        coords = coordinates[valid]
        for ii in range(valid.size):
            s = int(valid[ii])
            others = np.delete(np.arange(valid.size), ii)
            d = np.sqrt(((coords[others] - coords[ii]) ** 2).sum(axis=1))
            order = np.argsort(d, kind="stable")
            nb = valid[others[order[:K_NEIGHBORS]]]
            if nb.size == 0:
                continue
            nb = np.asarray([int(t) for t in nb], dtype=int)
            entries += 1
            neigh_counts.append(nb.size)
            nb_seg = seg[nb, :]
            nb_def = np.isfinite(nb_seg)
            num_u = np.where(nb_def, nb_seg, 0.0).sum(axis=0)
            den_u = nb_def.sum(axis=0)
            mean_u = np.where(den_u > 0, num_u / np.maximum(den_u, 1), np.nan)
            mean_w = mean_u
            # RNA profile-similarity weights (always computed; mechanism 1)
            rna_w = _rna_similarity_weights(seg, s, nb, bin_chromosomes)
            rna_eligible += 1
            rna_selected += 1
            rna_stat_vals.extend(float(v) for v in rna_w)
            num_w = (np.where(nb_def, nb_seg, 0.0) * rna_w[:, None]).sum(axis=0)
            den_w = (nb_def * rna_w[:, None]).sum(axis=0)
            mean_rna = np.where(den_w > 0, num_w / np.maximum(den_w, 1e-300), np.nan)
            fin_r = np.isfinite(mean_rna) & np.isfinite(mean_u)
            if np.any(fin_r & (np.abs(np.nan_to_num(mean_rna) - np.nan_to_num(mean_u)) > 1e-9)):
                rna_changed += 1
            if np.any(fin_r):
                rna_abs_changes.append(float(np.abs(mean_rna[fin_r] - mean_u[fin_r]).mean()))
            mean_w = mean_rna
            if he_active and hists[s] is not None:
                he_eligible += 1
                wts = np.ones(nb.size, dtype=np.float64)
                used = False
                for j, t in enumerate(nb):
                    if hists[t] is not None:
                        l1 = np.abs(hists[s] - hists[t]).sum()
                        # H&E L1 in [0,2] gives weights in [0,0.5]; rescale
                        # to [0,1] before blending with RNA weights in [0,1].
                        wts[j] = 1.0 - 0.5 * l1
                        he_stat_vals.append(wts[j])
                        used = True
                if used:
                    he_selected += 1
                    wts = 0.5 * wts + 0.5 * rna_w
                    num_w = (np.where(nb_def, nb_seg, 0.0) * wts[:, None]).sum(axis=0)
                    den_w = (nb_def * wts[:, None]).sum(axis=0)
                    mean_w = np.where(den_w > 0, num_w / np.maximum(den_w, 1e-300), np.nan)
                    fin = np.isfinite(mean_w) & np.isfinite(mean_u)
                    if np.any(fin & (np.abs(np.nan_to_num(mean_w) - np.nan_to_num(mean_u)) > 1e-9)):
                        he_changed += 1  # per-spot count: changed never exceeds eligible
                    if np.any(fin):
                        he_abs_changes.append(
                            float(np.abs(mean_w[fin] - mean_u[fin]).mean())
                        )
            mean = mean_w
            has_mean = np.isfinite(mean)
            w[s, :] = np.where(
                has_mean,
                OWN_WEIGHT * seg[s, :] + (1.0 - OWN_WEIGHT) * np.nan_to_num(mean),
                seg[s, :],
            )

    if entries > 0:
        _diag({
            "stage": "smoothing",
            "entries": entries,
            "mean_own_weight": OWN_WEIGHT,
            "median_neighbors": float(np.median(neigh_counts)),
            "half_window": 0.0,
            "tau": float(np.median(rna_stat_vals)) if rna_stat_vals else 0.0,
            "mechanism_id": 1,
        })
    _diag({
        "stage": "intervention",
        "mechanism_id": 0,
        "selected": he_selected,
        "eligible": he_eligible,
        "changed": he_changed,
        "statistic_min": float(np.min(he_stat_vals)) if he_stat_vals else 0.0,
        "statistic_median": float(np.median(he_stat_vals)) if he_stat_vals else 0.0,
        "statistic_max": float(np.max(he_stat_vals)) if he_stat_vals else 0.0,
        "threshold": 0.0,
        "mean_absolute_change": float(np.mean(he_abs_changes)) if he_abs_changes else 0.0,
    })
    _diag({
        "stage": "intervention",
        "mechanism_id": 1,
        "selected": rna_selected,
        "eligible": rna_eligible,
        "changed": rna_changed,
        "statistic_min": float(np.min(rna_stat_vals)) if rna_stat_vals else 0.0,
        "statistic_median": float(np.median(rna_stat_vals)) if rna_stat_vals else 0.0,
        "statistic_max": float(np.max(rna_stat_vals)) if rna_stat_vals else 0.0,
        "threshold": 0.0,
        "mean_absolute_change": float(np.mean(rna_abs_changes)) if rna_abs_changes else 0.0,
    })
    return w


def run(input_path, output_path):
    zf = np.load(input_path, allow_pickle=False)
    counts = np.asarray(zf["counts"])
    count_mask = np.asarray(zf["count_mask"]).astype(bool)
    gene_to_bin = np.asarray(zf["gene_to_bin"]).astype(np.int64)
    bin_ids = np.asarray(zf["bin_ids"])
    bin_chromosomes = np.asarray(zf["bin_chromosomes"])
    bin_gene_counts = np.asarray(zf["bin_gene_counts"])
    reference_mask = np.asarray(zf["reference_mask"]).astype(bool)
    section_ids = np.asarray(zf["section_ids"])
    coordinates = np.asarray(zf["coordinates"], dtype=np.float64)
    image_available = bool(np.asarray(zf["image_available"]).reshape(-1)[0])
    image_rgb = _load_array(zf, "image_rgb")
    image_coordinates = _load_array(zf, "image_coordinates")
    image_mask = _load_array(zf, "image_mask")
    spatial_valid = _load_array(zf, "spatial_valid_mask")
    zf.close()

    B = int(bin_ids.shape[0])
    S = counts.shape[0]

    X, X_defined, n_assayed, lib = _normalize(
        counts, count_mask, gene_to_bin, bin_gene_counts
    )
    del counts, count_mask

    r, supplied = _estimate_reference(X, X_defined, reference_mask)
    r_finite = np.isfinite(r)

    y = np.full((S, B), np.nan, dtype=np.float64)
    ok = X_defined & r_finite[None, :]
    y[ok] = np.log2((X[ok] + EPS) / (np.broadcast_to(r, (S, B))[ok] + EPS))
    del X, X_defined

    # Reference-relative log2 expression is the scored signal; per-spot
    # per-chromosome median recentering is intentionally NOT applied because
    # it removes broad chromosome/arm-level CNA deviations.
    z = y
    del y

    seg = _segment(z, bin_chromosomes)
    del z

    w = _smoothing(
        seg, section_ids, coordinates, spatial_valid, image_available,
        image_rgb, image_coordinates, image_mask, bin_chromosomes,
    )
    del seg

    callable_mask = (
        (n_assayed > 0) & r_finite[None, :] & np.isfinite(w) & (lib > 0)[:, None]
    )
    relative = np.where(callable_mask, np.nan_to_num(w), 0.0).astype(np.float32)

    tumor_score = np.zeros(S, dtype=np.float32)
    for s in range(S):
        vals = np.abs(w[s, callable_mask[s]])
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            continue
        k = min(20, vals.size)
        top = np.sort(vals)[-k:]
        m20 = float(np.median(top))
        tumor_score[s] = np.clip(1.0 - math.exp(-m20 / 0.3), 0.0, 1.0)

    np.savez_compressed(
        output_path,
        relative_cna=relative,
        callable_mask=callable_mask.astype(bool),
        tumor_score=tumor_score,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    run(args.input, args.output)


if __name__ == "__main__":
    main()
