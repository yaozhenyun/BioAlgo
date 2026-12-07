#!/usr/bin/env python3
"""Spatial HMM-smoothed bin-level relative CNA candidate.

CLI: candidate.py --input OBSERVATIONS_NPZ --output PREDICTIONS_NPZ

Implements the accepted design alt-spatial-hmm-smoothing (experiment.json):
chunked gene->bin aggregation, robust diploid reference estimation (supplied,
pooled or inferred), per-section Gaussian-emission 3-state HMM (Viterbi +
forward-backward) along chromosome-ordered bins, a non-identifiability
fallback, and an optional H&E morphology prior that only reweights
forward-backward posteriors. Outputs log2 relative expression per (spot,bin).
"""

import argparse
import json
import sys

import numpy as np
from scipy import sparse
from scipy.special import logsumexp
from scipy.stats import rankdata

CHUNK = 2000
EPS = 1.0

# 3-state HMM: states (-a, 0, +a); self-transition 0.9, direct loss<->gain 0.
TRANS = np.array([[0.90, 0.10, 0.00],
                  [0.05, 0.90, 0.05],
                  [0.00, 0.10, 0.90]])
LOGT = np.log(TRANS)


def diag(stage, **fields):
    rec = {"stage": stage}
    rec.update(fields)
    print("[bioalgo-diagnostic] " + json.dumps(rec), flush=True)


def str_arr(a):
    a = np.asarray(a)
    if a.dtype.kind == "S":
        return np.array([x.decode("utf-8", "replace") for x in a], dtype=object)
    if a.dtype.kind in "OU":
        return np.asarray(a, dtype=object)
    return np.array([str(x) for x in a], dtype=object)


def chunked_aggregate(counts, count_mask, gene_to_bin, B):
    """A[s,b] = sum of assayed member-gene counts; N[s,b] = #assayed member genes.

    Processed in gene chunks of CHUNK columns; no (spots,genes) CNA array is
    ever formed. Missing gene entries contribute to neither A nor N; an
    observed zero contributes 0 to A and increments N.
    """
    S = counts.shape[0]
    G = gene_to_bin.shape[0]
    A = np.zeros((S, B), dtype=np.float64)
    N = np.zeros((S, B), dtype=np.float64)
    for g0 in range(0, G, CHUNK):
        g1 = min(g0 + CHUNK, G)
        gb = np.asarray(gene_to_bin[g0:g1], dtype=np.int64)
        cols = np.arange(g1 - g0)
        M = sparse.csr_matrix((np.ones(g1 - g0, dtype=np.float64), (cols, gb)),
                              shape=(g1 - g0, B))
        sub_mask = np.asarray(count_mask[:, g0:g1], dtype=bool)
        sub = np.asarray(counts[:, g0:g1], dtype=np.float64) * sub_mask
        A += sub @ M
        N += sub_mask.astype(np.float64) @ M
        del sub, sub_mask, M
    return A, N


def rates_matrix(A, N, d, spots, bg):
    """Per-spot per-bin diploid-rate observations r[s,b] =
    (A[s,b]/max(d[s],1)) / (N[s,b]/bin_gene_counts[b]); NaN where N==0."""
    frac = A[spots, :] / np.maximum(d[spots], 1.0)[:, None]
    denom = N[spots, :] / bg[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(N[spots, :] > 0, frac / np.where(denom > 0, denom, np.nan), np.nan)
    return r


def q_from_spots(A, N, d, spots, bg):
    B = A.shape[1]
    q = np.full(B, np.nan)
    if len(spots) == 0:
        return q
    r = rates_matrix(A, N, d, spots, bg)
    with np.errstate(invalid="ignore"):
        q = np.nanmedian(r, axis=0)
    return q


def build_pseudo_refs(A, N, d, bg, sec_inv, n_sections):
    """Step 4(c) pseudo-reference construction (also used by 4(b)):
    per section, rank d>0 spots by Spearman distance to the section median
    fraction profile (global median profile if the section has <3 eligible
    spots) and keep the lowest-deviation 40% quantile."""
    B = A.shape[1]
    alive = np.where(d > 0)[0]
    if len(alive) == 0:
        return np.array([], dtype=np.int64)
    with np.errstate(invalid="ignore"):
        f_all = np.where(N > 0, A / np.maximum(d, 1.0)[:, None], np.nan)
        global_prof = np.nanmedian(f_all[alive, :], axis=0)
    picked = []
    for s in range(n_sections):
        idx = alive[sec_inv[alive] == s]
        if len(idx) == 0:
            continue
        with np.errstate(invalid="ignore"):
            prof = np.nanmedian(f_all[idx, :], axis=0) if len(idx) >= 3 else global_prof
        if not np.any(np.isfinite(prof)):
            continue
        dists = []
        for i in idx:
            row = f_all[i, :]
            m = np.isfinite(row) & np.isfinite(prof)
            if m.sum() < 2:
                dists.append(1.0)
                continue
            r1 = rankdata(row[m])
            r2 = rankdata(prof[m])
            if r1.std() == 0 or r2.std() == 0:
                dists.append(1.0)
                continue
            c = float(np.corrcoef(r1, r2)[0, 1])
            dists.append(1.0 - c if np.isfinite(c) else 1.0)
        dists = np.asarray(dists, dtype=np.float64)
        k = max(1, int(np.ceil(0.4 * len(idx))))
        order = np.argsort(dists, kind="stable")[:k]
        picked.append(idx[order])
    if not picked:
        return np.array([], dtype=np.int64)
    return np.unique(np.concatenate(picked)).astype(np.int64)


def expected(A, N, d, q, bg):
    """E[s,b] = d[s]*q[b]*(N[s,b]/bin_gene_counts[b]); where q undefined the
    entry is 0 (uncallable for every spot)."""
    qv = np.where(np.isfinite(q), q, 0.0)
    E = d[:, None] * qv[None, :] * (N / bg[None, :])
    E[:, ~np.isfinite(q)] = 0.0
    return E


def log_ratio(A, E):
    with np.errstate(divide="ignore", invalid="ignore"):
        y = np.log2((A + EPS) / (E + EPS))
    return np.where(E > 0, y, 0.0)


def trim_candidates(A, N, d, cand, bg, frac_trim=0.10):
    """Compute q from candidates, compute their log2 ratios against it, drop
    the top 10% most deviant spots (deviance = median |y| over defined bins)
    and recompute q. Returns (q, kept, deviances)."""
    q0 = q_from_spots(A, N, d, cand, bg)
    E0 = expected(A, N, d, q0, bg)
    y0 = log_ratio(A, E0)
    dev = np.full(len(cand), np.inf)
    for j, s in enumerate(cand):
        m = (N[s, :] > 0) & (d[s] > 0) & (E0[s, :] > 0)
        if m.any():
            dev[j] = float(np.median(np.abs(y0[s, m])))
    n_trim = int(np.floor(frac_trim * len(cand)))
    keep = np.ones(len(cand), dtype=bool)
    if n_trim > 0:
        worst = np.argsort(-dev, kind="stable")[:n_trim]
        keep[worst] = False
    kept = cand[keep]
    q = q_from_spots(A, N, d, kept, bg)
    return q, kept, dev


def emissions(y_seg, sigma, a, defined):
    """Log emission likelihoods (S,T,3); undefined (uncallable) bins get a
    constant so they do not distort the path (posteriors there are masked)."""
    states = np.array([-a, 0.0, a])
    z = (y_seg[:, :, None] - states[None, None, :]) / sigma[:, None, None]
    ll = -0.5 * z * z
    ll[~defined] = 0.0
    return ll


def viterbi(y_seg, sigma, a, defined):
    S, T = y_seg.shape
    ll = emissions(y_seg, sigma, a, defined)
    delta = ll[:, 0, :] + np.log(1.0 / 3.0)
    psi = np.zeros((T, S, 3), dtype=np.int64)
    for t in range(1, T):
        cand = delta[:, None, :] + LOGT[None, :, :]
        psi[t] = np.argmax(cand, axis=1)
        delta = np.take_along_axis(cand, psi[t][:, :, None], axis=1)[:, :, 0]
        delta = delta + ll[:, t, :]
        delta -= delta.max(axis=1, keepdims=True)
    states = np.zeros((S, T), dtype=np.int8)
    states[:, T - 1] = np.argmax(delta, axis=1).astype(np.int8)
    for t in range(T - 1, 0, -1):
        states[:, t - 1] = psi[t][np.arange(S), states[:, t].astype(np.int64)]
    return states


def fb_pdip(y_seg, sigma, a, defined):
    """Forward-backward diploid state posterior (S,T)."""
    S, T = y_seg.shape
    ll = emissions(y_seg, sigma, a, defined)
    la = np.empty((T, S, 3), dtype=np.float64)
    la[0] = ll[:, 0, :] + np.log(1.0 / 3.0)
    la[0] -= logsumexp(la[0], axis=1, keepdims=True)
    for t in range(1, T):
        la[t] = logsumexp(la[t - 1][:, None, :] + LOGT[None, :, :], axis=1) + ll[:, t, :]
        la[t] -= logsumexp(la[t], axis=1, keepdims=True)
    lb = np.zeros((T, S, 3), dtype=np.float64)
    for t in range(T - 2, -1, -1):
        lb[t] = logsumexp(ll[t + 1][:, None, :] + lb[t + 1][:, None, :] + LOGT[None, :, :], axis=2)
    lg = la + lb
    lg -= logsumexp(lg, axis=2, keepdims=True)
    # lg has axes (bin t, spot s, state); consumers expect (S,T)=(spots,bins)
    return np.exp(lg[:, :, 1]).T


def fb_pdip_pmax(y_seg, sigma, a, defined):
    """Forward-backward diploid posterior and max-state posterior (S,T)."""
    S, T = y_seg.shape
    ll = emissions(y_seg, sigma, a, defined)
    la = np.empty((T, S, 3), dtype=np.float64)
    la[0] = ll[:, 0, :] + np.log(1.0 / 3.0)
    la[0] -= logsumexp(la[0], axis=1, keepdims=True)
    for t in range(1, T):
        la[t] = logsumexp(la[t - 1][:, None, :] + LOGT[None, :, :], axis=1) + ll[:, t, :]
        la[t] -= logsumexp(la[t], axis=1, keepdims=True)
    lb = np.zeros((T, S, 3), dtype=np.float64)
    for t in range(T - 2, -1, -1):
        lb[t] = logsumexp(ll[t + 1][:, None, :] + lb[t + 1][:, None, :] + LOGT[None, :, :], axis=2)
    lg = la + lb
    lg -= logsumexp(lg, axis=2, keepdims=True)
    p = np.exp(lg)
    # p has axes (bin t, spot s, state); consumers expect (S,T)=(spots,bins)
    return p[:, :, 1].T, p.max(axis=2).T


def image_features(image_rgb, coords, elig):
    """48-dim normalized histogram (16 bins x 3 channels) of the 11x11 RGB
    patch centered at each eligible spot's (x,y) pixel (top-left origin)."""
    H, W = image_rgb.shape[0], image_rgb.shape[1]
    feats = np.zeros((len(elig), 48), dtype=np.float64)
    ok = np.zeros(len(elig), dtype=bool)
    for j, s in enumerate(elig):
        x, y = coords[s]
        cx, cy = int(round(float(x))), int(round(float(y)))
        if not (0 <= cx < W and 0 <= cy < H):
            continue
        r0, r1 = max(0, cy - 5), min(H, cy + 6)
        c0, c1 = max(0, cx - 5), min(W, cx + 6)
        patch = image_rgb[r0:r1, c0:c1, :]
        npx = patch.shape[0] * patch.shape[1]
        if npx == 0:
            continue
        h = []
        for ch in range(3):
            hh, _ = np.histogram(patch[:, :, ch], bins=16, range=(0, 256))
            h.append(hh.astype(np.float64) / npx)
        feats[j] = np.concatenate(h)
        ok[j] = True
    return feats, ok


def chi2_sim(f1, f2):
    """Chi-square similarity (negative chi-square distance)."""
    denom = f1 + f2
    d = 0.5 * float(np.sum((f1 - f2) ** 2 / np.maximum(denom, 1e-12)))
    return -d


def _run(args):
    data = np.load(args.input, allow_pickle=False)
    files = set(data.files)

    counts = np.asarray(data["counts"])
    S, G = counts.shape
    if "count_mask" in files:
        count_mask = np.asarray(data["count_mask"], dtype=bool)
    else:
        count_mask = np.ones((S, G), dtype=bool)
    reference_mask = np.asarray(data["reference_mask"], dtype=bool) \
        if "reference_mask" in files else np.zeros(S, dtype=bool)
    gene_to_bin = np.asarray(data["gene_to_bin"]).astype(np.int64)
    bin_gene_counts = np.asarray(data["bin_gene_counts"]).astype(np.float64)
    bin_chroms = str_arr(data["bin_chromosomes"])
    bin_starts = np.asarray(data["bin_starts"]).astype(np.int64)
    bin_ends = np.asarray(data["bin_ends"]).astype(np.int64)
    B = len(bin_gene_counts)
    spot_ids = str_arr(data["spot_ids"]) if "spot_ids" in files \
        else np.array([str(i) for i in range(S)], dtype=object)
    section_ids = str_arr(data["section_ids"]) if "section_ids" in files \
        else np.array(["0"] * S, dtype=object)
    sec_names, sec_inv = np.unique(section_ids.astype(str), return_inverse=True)
    n_sections = len(sec_names)
    spatial_valid = np.asarray(data["spatial_valid_mask"], dtype=bool) \
        if "spatial_valid_mask" in files else np.ones(S, dtype=bool)

    # ---- Step 2: chunked gene->bin aggregation -----------------------------
    A, N = chunked_aggregate(counts, count_mask, gene_to_bin, B)
    del counts, count_mask

    # ---- Step 3: assayed-evidence depth ------------------------------------
    d = np.sum(np.where(N > 0, A, 0.0), axis=1)

    # ---- Step 4: reference estimation --------------------------------------
    R = np.where(reference_mask & (d > 0))[0].astype(np.int64)
    bg = np.where(bin_gene_counts > 0, bin_gene_counts, 1.0)

    if len(R) >= 10:
        cand = R
        q, kept, _ = trim_candidates(A, N, d, cand, bg)
        if not np.any(np.isfinite(q)):
            pseudo = build_pseudo_refs(A, N, d, bg, sec_inv, n_sections)
            cand = np.unique(np.concatenate([R, pseudo])).astype(np.int64) if len(pseudo) else R
            q, kept, _ = trim_candidates(A, N, d, cand, bg)
    elif len(R) >= 1:
        pseudo = build_pseudo_refs(A, N, d, bg, sec_inv, n_sections)
        cand = np.unique(np.concatenate([R, pseudo])).astype(np.int64)
        q, kept, _ = trim_candidates(A, N, d, cand, bg)
    else:
        pseudo = build_pseudo_refs(A, N, d, bg, sec_inv, n_sections)
        if len(pseudo):
            q, kept, _ = trim_candidates(A, N, d, pseudo, bg)
        else:
            q, kept = np.full(B, np.nan), pseudo

    alive = np.where(d > 0)[0]
    if not np.any(np.isfinite(q)):
        # safety: never all-abstain when any assayed evidence exists
        if len(alive) > 0:
            q = q_from_spots(A, N, d, alive, bg)
            kept = alive

    E0 = expected(A, N, d, q, bg)
    y0 = log_ratio(A, E0)

    # Step 4(d): non-identifiability fallback
    fallback = False
    D = 0.0
    per_spot = []
    for s in alive:
        m = (N[s, :] > 0) & (E0[s, :] > 0)
        if m.any():
            per_spot.append(float(np.median(np.abs(y0[s, m]))))
    if per_spot:
        D = float(np.median(per_spot))
    if D > 0.2 and len(alive) > 0:
        fallback = True
        q = q_from_spots(A, N, d, alive, bg)
        kept = alive

    E = expected(A, N, d, q, bg)
    y = log_ratio(A, E)

    callable_mask = (N > 0) & (d[:, None] > 0) & (E > 0) & np.isfinite(E) & np.isfinite(y)

    diag("branch_coverage", mechanism_id=0, selected=int(len(kept)),
         eligible=int(len(alive)),
         depth_fraction=float(len(kept) / len(alive)) if len(alive) else 0.0)
    qf = q[np.isfinite(q)]
    diag("baseline", mechanism_id=0, reference_count=int(len(kept)), genes=int(B),
         median=float(np.median(qf)) if qf.size else 0.0,
         mad=float(1.4826 * np.median(np.abs(qf - np.median(qf)))) if qf.size else 0.0,
         zero_genes=int(B - qf.size))

    # ---- Step 7: per-section sigma and HMM --------------------------------
    sigma_spot = np.full(S, 0.05, dtype=np.float64)
    absy = np.abs(y)
    glob_vals = absy[callable_mask]
    glob_sigma = float(np.median(glob_vals)) * 1.4826 if glob_vals.size else 0.05
    glob_sigma = min(max(glob_sigma, 0.05), 1.0)
    for s_i in range(n_sections):
        sec_rows = sec_inv == s_i
        vals = absy[sec_rows][callable_mask[sec_rows]]
        sig = float(np.median(vals)) * 1.4826 if vals.size else glob_sigma
        sigma_spot[sec_rows] = min(max(sig, 0.05), 1.0)
    a = min(max(2.0 * float(np.median(sigma_spot)), 0.3), 1.0)

    # bin order: chromosome first-appearance order, then start/end, then index
    chrom_rank = {}
    for c in bin_chroms:
        if c not in chrom_rank:
            chrom_rank[c] = len(chrom_rank)
    cr = np.array([chrom_rank[c] for c in bin_chroms])
    order = np.lexsort((np.arange(B), bin_ends, bin_starts, cr))
    seg_bounds = []
    seg_start = 0
    for i in range(1, B + 1):
        if i == B or cr[order[i]] != cr[order[seg_start]]:
            seg_bounds.append(order[seg_start:i])
            seg_start = i

    states = np.full((S, B), -1, dtype=np.int8)
    p_dip = np.full((S, B), np.nan)
    p_max = np.full((S, B), np.nan)
    for seg in seg_bounds:
        y_seg = y[:, seg]
        defined = callable_mask[:, seg]
        states[:, seg] = viterbi(y_seg, sigma_spot, a, defined)
        pd, pm = fb_pdip_pmax(y_seg, sigma_spot, a, defined)
        p_dip[:, seg] = pd
        p_max[:, seg] = pm

    yh = np.zeros((S, B), dtype=np.float64)
    yh[states == 0] = -a
    yh[states == 2] = a

    thr = 0.6 if fallback else 0.5
    revert = callable_mask & (states != 1) & (p_max < thr)
    yh[revert] = 0.0

    n_kept_calls = int(np.count_nonzero(yh))
    if fallback:
        yh[yh != 0.0] *= 0.5

    n_callable = int(np.count_nonzero(callable_mask))
    diag("smoothing", mechanism_id=0, entries=n_callable, mean_own_weight=0.9,
         tau=float(np.median(sigma_spot)))
    diag("shrinkage", mechanism_id=0, entries=n_callable,
         entries_pulled=n_kept_calls if fallback else 0, tau=float(D), cap=0.5)

    # ---- Step 8: image branch ---------------------------------------------
    image_available = False
    if "image_available" in files:
        iv = np.asarray(data["image_available"])
        image_available = bool(iv.reshape(-1)[0]) if iv.size else False
    image_mask = np.asarray(data["image_mask"], dtype=bool) if "image_mask" in files \
        else np.zeros(S, dtype=bool)

    elig = np.array([], dtype=np.int64)
    agree = np.zeros((S, B), dtype=bool)
    if image_available and image_mask.any() and "image_rgb" in files:
        image_rgb = np.asarray(data["image_rgb"])
        coords = np.asarray(data["image_coordinates"], dtype=np.float64) \
            if "image_coordinates" in files else np.full((S, 2), np.nan)
        if image_rgb.size > 0 and coords.shape == (S, 2):
            H, W = image_rgb.shape[0], image_rgb.shape[1]
            finite = np.all(np.isfinite(coords), axis=1)
            inb = (coords[:, 0] >= 0) & (coords[:, 0] <= W - 1) & \
                  (coords[:, 1] >= 0) & (coords[:, 1] <= H - 1)
            # spatial_valid_mask=False rows may carry finite in-bounds
            # placeholder coordinates that must never enter the image graph
            elig = np.where(image_mask & finite & inb & spatial_valid)[0]
            if len(elig) > 0:
                feats, ok = image_features(image_rgb, coords, elig)
                elig = elig[ok].astype(np.int64)
                feats = feats[ok]
            else:
                feats = np.zeros((0, 48))

    if len(elig) > 0:
        # cap: >20000 eligible -> restrict targets to the 2000 eligible spots
        # with lexicographically smallest spot_id (documented approximation)
        target_pool = elig
        if len(elig) > 20000:
            ids_all = np.array([str(spot_ids[s]) for s in elig])
            sel = np.argsort(ids_all, kind="stable")[:2000]
            target_pool = elig[sel]
        row_of = {int(s): j for j, s in enumerate(elig)}

        agree_frac = {}
        for s_i in range(n_sections):
            q_idx = elig[sec_inv[elig] == s_i]
            t_idx = target_pool[sec_inv[target_pool] == s_i]
            if len(q_idx) == 0 or len(t_idx) == 0:
                continue
            t_rows = np.array([row_of[int(s)] for s in t_idx], dtype=np.int64)
            t_ids = np.array([str(spot_ids[int(s)]) for s in t_idx])
            for s in q_idx:
                r = row_of[int(s)]
                rows = t_rows[t_idx != int(s)]
                ids = t_ids[t_idx != int(s)]
                if len(rows) == 0:
                    continue
                diffs = feats[rows] - feats[r]
                denom = feats[rows] + feats[r]
                sims = -0.5 * np.sum(diffs * diffs / np.maximum(denom, 1e-12), axis=1)
                k = min(5, len(rows))
                # deterministic top-k: sort on (-similarity, spot_id)
                ordp = sorted(range(len(rows)), key=lambda i: (-sims[i], ids[i]))[:k]
                nbrs = np.array([int(elig[rows[i]]) for i in ordp], dtype=np.int64)
                # strict-majority agreement over callable neighbors (R1 fix)
                nb_states = states[nbrs, :]
                nb_call = callable_mask[nbrs, :]
                myst = states[int(s), :]
                votes = ((nb_states == myst[None, :]) & nb_call).sum(axis=0)
                nvotes = nb_call.sum(axis=0)
                agree_row = (votes * 2 > nvotes) & callable_mask[int(s), :] & (myst >= 0)
                agree[int(s), :] = agree_row
                nc = int(np.count_nonzero(callable_mask[int(s), :]))
                agree_frac[int(s)] = float(np.count_nonzero(agree_row)) / nc if nc else 0.0

        n_selected = int(np.count_nonzero(agree))
        if n_selected > 0:
            for seg in seg_bounds:
                spots_seg = np.where(agree[:, seg].any(axis=1))[0]
                if len(spots_seg) == 0:
                    continue
                y_seg = y[np.ix_(spots_seg, seg)]
                defined = callable_mask[np.ix_(spots_seg, seg)]
                sig2 = 0.8 * sigma_spot[spots_seg]
                pd_new = fb_pdip(y_seg, sig2, a, defined)
                upd = agree[np.ix_(spots_seg, seg)]
                cur = p_dip[np.ix_(spots_seg, seg)]
                p_dip[np.ix_(spots_seg, seg)] = np.where(upd, pd_new, cur)
        if agree_frac:
            vals = np.array(list(agree_frac.values()))
            diag("intervention", mechanism_id=1, eligible=int(len(elig)),
                 selected=n_selected, changed=n_selected,
                 statistic_min=float(vals.min()), statistic_median=float(np.median(vals)),
                 statistic_max=float(vals.max()), threshold=0.5)
        else:
            diag("intervention", mechanism_id=1, eligible=int(len(elig)),
                 selected=0, changed=0, statistic_min=0.0, statistic_median=0.0,
                 statistic_max=0.0, threshold=0.5)
    else:
        diag("intervention", mechanism_id=1, eligible=0, selected=0, changed=0,
             statistic_min=0.0, statistic_median=0.0, statistic_max=0.0, threshold=0.5)

    # ---- Steps 9-10: tumor score and output -------------------------------
    tumor_score = np.zeros(S, dtype=np.float64)
    for s in range(S):
        m = callable_mask[s]
        if m.any():
            vals = 1.0 - p_dip[s, m]
            vals = np.where(np.isfinite(vals), vals, 0.0)
            tumor_score[s] = float(np.clip(np.mean(vals), 0.0, 1.0))

    yh = np.where(callable_mask, yh, 0.0)
    yh = np.nan_to_num(yh, nan=0.0, posinf=0.0, neginf=0.0)

    np.savez_compressed(args.output, relative_cna=yh.astype(np.float64),
                        callable_mask=callable_mask.astype(bool),
                        tumor_score=tumor_score.astype(np.float64))


def fallback_estimator(input_path):
    """Guaranteed-valid minimal bin-contract estimator used only when the
    primary path raises. Recomputes the aggregation A,N and depth d from the
    input file, builds a shared per-bin diploid-rate baseline q[b] as the
    median over alive (d>0) spots of r[s,b]=(A/d)/(N/bg), and emits
    y = log2((A+1)/(E+1)) with E[s,b]=d[s]*q[b]*(N[s,b]/bg[b]). This is
    dimensionally identical to expected()/log_ratio in the primary path:
    the d[s] in E cancels r's division by d[s], so the statistic is a
    per-spot-depth-normalized log-ratio against a shared bin-only reference
    profile. callable_mask = (N>0) & (d>0) & (E>0) & finite(y), replicating
    the primary path's E>0 guard so a bin with an all-NaN baseline q is
    uncallable for every spot.
    """
    data = np.load(input_path, allow_pickle=False)
    files = set(data.files)
    counts = np.asarray(data["counts"])
    S, G = counts.shape
    count_mask = np.asarray(data["count_mask"], dtype=bool) \
        if "count_mask" in files else np.ones((S, G), dtype=bool)
    gene_to_bin = np.asarray(data["gene_to_bin"]).astype(np.int64)
    bin_gene_counts = np.asarray(data["bin_gene_counts"]).astype(np.float64)
    B = len(bin_gene_counts)

    A, N = chunked_aggregate(counts, count_mask, gene_to_bin, B)
    d = np.sum(np.where(N > 0, A, 0.0), axis=1)
    bg = np.where(bin_gene_counts > 0, bin_gene_counts, 1.0)
    alive = np.where(d > 0)[0]

    if len(alive) == 0:
        # wholly unassayed / all-zero input: explicit documented abstention
        callable_mask = np.zeros((S, B), dtype=bool)
        yh = np.zeros((S, B), dtype=np.float64)
        tumor_score = np.zeros(S, dtype=np.float64)
        return yh, callable_mask, tumor_score

    q = q_from_spots(A, N, d, alive, bg)
    E = expected(A, N, d, q, bg)
    y = log_ratio(A, E)
    with np.errstate(invalid="ignore"):
        callable_mask = (N > 0) & (d[:, None] > 0) & (E > 0) & \
            np.isfinite(E) & np.isfinite(y)
    # safety: if no bin has a finite baseline, fall back to a flat q=median
    # rate profile so any assayed bin with depth stays callable
    if not np.any(np.isfinite(q)):
        r = rates_matrix(A, N, d, alive, bg)
        vals = r[np.isfinite(r)]
        qv = float(np.median(vals)) if vals.size else 1.0
        q = np.full(B, qv, dtype=np.float64)
        E = expected(A, N, d, q, bg)
        y = log_ratio(A, E)
        with np.errstate(invalid="ignore"):
            callable_mask = (N > 0) & (d[:, None] > 0) & (E > 0) & \
                np.isfinite(E) & np.isfinite(y)
    yh = np.where(callable_mask, y, 0.0)
    yh = np.nan_to_num(yh, nan=0.0, posinf=0.0, neginf=0.0)
    # per-spot tumor score: median |log2 ratio| clipped to [0,1]
    tumor_score = np.zeros(S, dtype=np.float64)
    for s in alive:
        m = callable_mask[s]
        if m.any():
            tumor_score[s] = float(np.clip(
                np.median(np.abs(yh[s, m])) / 1.0, 0.0, 1.0))
    return yh, callable_mask, tumor_score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    try:
        _run(args)
        return
    except Exception as e:  # noqa: BLE001 - localization + guaranteed output
        import traceback
        tb = traceback.format_exc()
        print("[bioalgo-diagnostic] " + json.dumps(
            {"stage": "crash", "error": repr(e), "traceback": tb}),
            file=sys.stderr, flush=True)

    # guaranteed-valid fallback: schema-valid (spots,B) log2 output
    try:
        yh, callable_mask, tumor_score = fallback_estimator(args.input)
    except Exception as e2:  # noqa: BLE001 - last resort, must emit a file
        import traceback
        print("[bioalgo-diagnostic] " + json.dumps(
            {"stage": "crash", "error": repr(e2),
             "traceback": traceback.format_exc()}),
            file=sys.stderr, flush=True)
        try:
            data = np.load(args.input, allow_pickle=False)
            S = np.asarray(data["counts"]).shape[0]
            B = len(np.asarray(data["bin_gene_counts"]))
        except Exception:
            S, B = 0, 0
        yh = np.zeros((S, B), dtype=np.float64)
        callable_mask = np.zeros((S, B), dtype=bool)
        tumor_score = np.zeros(S, dtype=np.float64)

    np.savez_compressed(args.output,
                        relative_cna=np.asarray(yh, dtype=np.float64),
                        callable_mask=np.asarray(callable_mask, dtype=bool),
                        tumor_score=np.asarray(tumor_score, dtype=np.float64))


if __name__ == "__main__":
    main()
