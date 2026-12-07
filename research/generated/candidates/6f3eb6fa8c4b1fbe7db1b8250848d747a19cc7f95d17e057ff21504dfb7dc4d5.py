"""Bin-resolution relative CNA candidate: C-image-gated-neighbors.

CLI: candidate.py --input OBSERVATIONS_NPZ --output PREDICTIONS_NPZ

Implements the accepted experiment.json specification:
  - gene normalization with a global per-spot observed-gene depth, early
    aggregation onto host-supplied bins (gene_to_bin), all inference state on
    (spots, bins),
  - robust all-spot Huber-weighted-median reference profile with a trimmed
    per-bin median supplied-reference branch,
  - optional H&E morphology-gated exact k-nearest-neighbor smoothing with a
    defined geometry-only fallback (the H&E-off path is identical to running
    with the image arrays withheld),
  - bin-chain Rauch-Tung-Striebel DLM fixed-interval smoothing (replacing
    the former 3-bin running median) with a robust per-bin MAD observation
    variance and q2 = 0.01*median(s_b^2),
  - count-likelihood bin observation log2((raw_b+0.5)/(depth*bin_wsum+0.5))
    where bin_wsum sums per-gene reference count shares over exactly the
    spot's assayed genes in bin b (missing-gene-invariant exposure), with
    identity amplitude calibration (the former global IQR rescale is
    removed), fully-assayed-bin median centering, defined callability, and
    a deterministic tumor_score.

Only numpy / scipy / scikit-learn / stdlib are permitted; this file uses
numpy + stdlib only. No truth, patient, scenario or filename information is
read at runtime.
"""

import argparse
import json
import math
import sys
import warnings

import numpy as np

K_NEIGHBORS = 8
MIN_QUALIFYING = 3
SMOOTH_ROW_CHUNK = 1024
PATCH = 64
MIN_IMAGE_SPOTS = 30


def _log_diag(record):
    sys.stdout.write("[bioalgo-diagnostic] " + json.dumps(record) + "\n")
    sys.stdout.flush()


def _weighted_median(values, weights):
    order = np.argsort(values, kind="stable")
    vs = values[order]
    ws = weights[order]
    total = float(ws.sum())
    if not np.isfinite(total) or total <= 0.0:
        return float(np.median(values))
    cw = np.cumsum(ws)
    i = int(np.searchsorted(cw, total / 2.0, side="left"))
    i = min(i, len(vs) - 1)
    return float(vs[i])


def _robust_all_spot_profile(bin_value, bin_count):
    """Step 4 all-spot robust profile: per-bin median over assayed spots,
    then <=3 Huber-weighted median iterations, sigma = 1.4826*MAD,
    early stop when the estimate changes by <1e-4."""
    B = bin_value.shape[1]
    r = np.full(B, np.nan, dtype=np.float64)
    for b in range(B):
        v = bin_value[:, b]
        v = v[(bin_count[:, b] > 0) & np.isfinite(v)]
        if v.size == 0:
            continue
        m = float(np.median(v))
        for _ in range(3):
            resid = v - m
            mad = float(np.median(np.abs(resid)))
            sigma = 1.4826 * mad
            if not np.isfinite(sigma) or sigma <= 1e-12:
                break
            w = np.minimum(1.0, 1.345 / np.maximum(np.abs(resid), 1e-9) / sigma)
            m_new = _weighted_median(v, w)
            done = abs(m_new - m) < 1e-4
            m = m_new
            if done:
                break
        r[b] = m
    return r


def _supplied_reference_profile(bin_value, bin_count, ref_rows):
    """Step 4 supplied branch: per-bin trimmed median over assayed reference
    spots, dropping floor(0.1*n) values from each tail (minimum 0); bins with
    fewer than 5 assayed reference spots return NaN and fall back to the
    all-spot robust profile."""
    B = bin_value.shape[1]
    r = np.full(B, np.nan, dtype=np.float64)
    for b in range(B):
        cnt = bin_count[ref_rows, b]
        v = bin_value[ref_rows, b]
        v = v[(cnt > 0) & np.isfinite(v)]
        n = int(v.size)
        if n < 5:
            continue
        lo = int(math.floor(0.1 * n))
        vs = np.sort(v, kind="stable")
        if lo > 0:
            vs = vs[lo:n - lo]
        r[b] = float(np.median(vs))
    return r


def _gene_bin_lists(gene_to_bin, B):
    lists = []
    order = np.argsort(gene_to_bin, kind="stable")
    bounds = np.searchsorted(gene_to_bin[order], np.arange(B + 1))
    for b in range(B):
        lists.append(order[bounds[b]:bounds[b + 1]])
    return lists


def _aggregate_bins(counts, count_mask, depth, gene_lists, B, p_g=None):
    """Steps 2-3: per-bin observation statistics. Outputs per bin:
      - bin_value: median over assayed genes of n[s,g] = (counts+0.5)/depth_s
        (parent statistic; retained ONLY to drive the pre/post estimator
        diagnostic, not the prediction path),
      - bin_raw: SUM over assayed genes of raw counts (count-magnitude
        statistic feeding the count-likelihood observation),
      - bin_wsum: SUM over assayed genes of the per-gene reference count
        share p_g (review blockers blk_centering_missing_bias /
        rec_partial_bin_denominator): the expected exposure of bin b for
        spot s is depth_s * bin_wsum[s,b], so numerator and denominator
        refer to the SAME assayed gene set. Missing genes contribute to
        neither, so partial missingness creates no structural offset.
    bin_count is the assayed-gene support count. Gene-axis temporaries are
    per-bin (<=25 columns), well inside the 4096-gene bound."""
    S = counts.shape[0]
    bin_value = np.full((S, B), np.nan, dtype=np.float64)
    bin_raw = np.zeros((S, B), dtype=np.float64)
    bin_wsum = np.zeros((S, B), dtype=np.float64)
    bin_count = np.zeros((S, B), dtype=np.int64)
    share_count = np.zeros((S, B), dtype=np.int64)
    positive = depth > 0
    safe_depth = np.where(positive, depth, 1.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for b in range(B):
            genes = gene_lists[b]
            if genes.size == 0:
                continue
            sub_c = counts[:, genes].astype(np.float64)
            ok = count_mask[:, genes] & positive[:, None]
            bin_count[:, b] = ok.sum(axis=1)
            bin_raw[:, b] = np.where(ok, sub_c, 0.0).sum(axis=1)
            if p_g is not None:
                pg = p_g[genes]
                fin = ok & np.isfinite(pg)[None, :]
                bin_wsum[:, b] = np.where(
                    fin, pg[None, :], 0.0).sum(axis=1)
                share_count[:, b] = fin.sum(axis=1)
            n = (sub_c + 0.5) / safe_depth[:, None]
            bin_value[:, b] = np.nanmedian(np.where(ok, n, np.nan), axis=1)
    bin_value[bin_count == 0] = np.nan
    return bin_value, bin_count, bin_raw, bin_wsum, share_count


def _gene_shares(counts, count_mask, depth, rows, G):
    """Per-gene reference count share p_g (counts per unit depth):
    median over the supplied `rows` (reference rows when >=20 are
    available, else all non-zero-depth rows) of the per-row assayed-gene
    share c[s,g]/depth_s. NaN where no row supplies a finite assayed entry.
    Each gene is estimated from the rows that assay it, so genes with
    partial missingness across rows still receive a share."""
    p_g = np.full(G, np.nan, dtype=np.float64)
    if rows.size == 0:
        return p_g
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        sub = counts[rows, :].astype(np.float64)
        ok = count_mask[rows, :] & (depth[rows] > 0)[:, None]
        d = np.where(depth[rows] > 0, depth[rows], 1.0)[:, None]
        shares = np.where(ok, sub / d, np.nan)
        p_g = np.nanmedian(shares, axis=0)
    return p_g


def _ordered_candidates(dist_row, cand_idx, want):
    """Exact `want` nearest candidates ordered by (distance, spot index)."""
    m = cand_idx.size
    want = min(want, m)
    if want <= 0:
        return cand_idx[:0].copy(), dist_row[:0].copy()
    if m <= 4096:
        order = np.lexsort((cand_idx, dist_row))
        return cand_idx[order[:want]].copy(), dist_row[order[:want]].copy()
    take = min(m, want + 64)
    part = np.argpartition(dist_row, take - 1)[:take]
    sub_order = np.lexsort((cand_idx[part], dist_row[part]))
    sel = part[sub_order][:want]
    return cand_idx[sel].copy(), dist_row[sel].copy()


def _section_groups(section_ids, S):
    if section_ids is None:
        return [np.arange(S, dtype=np.int64)]
    groups = {}
    for i in range(S):
        groups.setdefault(section_ids[i], []).append(i)
    return [np.asarray(v, dtype=np.int64) for v in groups.values()]


def _geometry_neighbors(section_groups, coords, valid_set, S):
    """Step 7 geometry mode: exact k=8 nearest eligible (same-section,
    valid-coordinate) neighbors per spot, ties broken by spot index."""
    neighbors = {}
    for grp in section_groups:
        cand = np.array([i for i in grp if i in valid_set], dtype=np.int64)
        for s in cand:
            others = cand[cand != s]
            if others.size == 0:
                neighbors[int(s)] = (np.empty(0, dtype=np.int64),
                                     np.empty(0, dtype=np.float64))
                continue
            diff = coords[others] - coords[s]
            ds = np.sqrt((diff * diff).sum(axis=1))
            idx, d = _ordered_candidates(ds, others, K_NEIGHBORS)
            neighbors[int(s)] = (idx, d)
    return neighbors


def _patch_descriptor(patch):
    """16-dim descriptor: RGB means/stds (6), hematoxylin/eosin optical
    density channel means (2, Ruifrok color matrix), gradient magnitude
    mean/std (2), and 6 grid-band channel means (4x4 grid; each of R,G,B
    averaged over the top two rows and the bottom two rows)."""
    p = patch.astype(np.float64)
    desc = np.empty(16, dtype=np.float64)
    desc[0] = p[:, :, 0].mean()
    desc[1] = p[:, :, 1].mean()
    desc[2] = p[:, :, 2].mean()
    desc[3] = p[:, :, 0].std()
    desc[4] = p[:, :, 1].std()
    desc[5] = p[:, :, 2].std()
    od = -np.log10((p + 1.0) / 255.0)
    desc[6] = (od[:, :, 0] * 0.65 + od[:, :, 1] * 0.70 +
               od[:, :, 2] * 0.29).mean()
    desc[7] = (od[:, :, 0] * 0.07 + od[:, :, 1] * 0.99 +
               od[:, :, 2] * 0.11).mean()
    gray = 0.299 * p[:, :, 0] + 0.587 * p[:, :, 1] + 0.114 * p[:, :, 2]
    gy, gx = np.gradient(gray)
    gm = np.sqrt(gx * gx + gy * gy)
    desc[8] = gm.mean()
    desc[9] = gm.std()
    half = PATCH // 2
    pos = 10
    for c in range(3):
        ch = p[:, :, c]
        desc[pos] = ch[:half, :].mean()
        desc[pos + 1] = ch[half:, :].mean()
        pos += 2
    return desc


def _extract_descriptors(image_rgb, image_coordinates, eligible_rows):
    H, W = int(image_rgb.shape[0]), int(image_rgb.shape[1])
    descs = np.zeros((len(eligible_rows), 16), dtype=np.float64)
    half = PATCH // 2
    for i, s in enumerate(eligible_rows):
        x = int(round(float(image_coordinates[s, 0])))
        y = int(round(float(image_coordinates[s, 1])))
        patch = np.zeros((PATCH, PATCH, 3), dtype=np.uint8)
        r0, r1 = y - half, y + half
        c0, c1 = x - half, x + half
        tr0, tr1 = max(r0, 0), min(r1, H)
        tc0, tc1 = max(c0, 0), min(c1, W)
        if tr1 > tr0 and tc1 > tc0:
            patch[tr0 - r0:tr1 - r0, tc0 - c0:tc1 - c0, :] = \
                image_rgb[tr0:tr1, tc0:tc1, :]
        descs[i] = _patch_descriptor(patch)
    mu = descs.mean(axis=0)
    sd = descs.std(axis=0)
    out = np.zeros_like(descs)
    nz = sd > 0
    out[:, nz] = (descs[:, nz] - mu[nz]) / sd[nz]
    return out


def _cosine_sims(desc_s, desc_pool):
    qn = float(np.linalg.norm(desc_s))
    cn = np.linalg.norm(desc_pool, axis=1)
    num = desc_pool @ desc_s
    den = cn * qn
    sims = np.where(den > 0, num / np.where(den > 0, den, 1.0), 0.0)
    return sims


def _image_neighbors(section_groups, coords, valid_set, desc, eligible_rows,
                     row_to_desc, geometry_neighbors):
    """Step 7 image mode. Candidate pool per spot: image-eligible same-section
    valid spots. Threshold: median of the cosine similarities to the k=8
    nearest candidates (or to all available candidates when fewer than 8,
    per review note R3). Failing neighbors are replaced by the next nearest;
    fewer than 3 qualifying -> geometry-only neighbors for that spot."""
    img_set = set(int(x) for x in eligible_rows)
    neighbors = {}
    thresholds = {}
    for grp in section_groups:
        cand = np.array([i for i in grp if i in valid_set and i in img_set],
                        dtype=np.int64)
        for s in cand:
            others = cand[cand != s]
            if others.size == 0:
                thresholds[int(s)] = 0.0
                neighbors[int(s)] = geometry_neighbors[int(s)]
                continue
            diff = coords[others] - coords[s]
            ds = np.sqrt((diff * diff).sum(axis=1))
            pool_want = min(others.size, K_NEIGHBORS + 64)
            order_idx, order_d = _ordered_candidates(ds, others, pool_want)
            pool_desc = desc[[row_to_desc[int(t)] for t in order_idx]]
            sims = _cosine_sims(desc[row_to_desc[int(s)]], pool_desc)
            thr_pool = sims[:min(K_NEIGHBORS, sims.size)]
            thr = float(np.median(thr_pool))
            thresholds[int(s)] = thr
            accepted = []
            acc_d = []
            if order_idx.size >= others.size:
                scan_idx, scan_d, scan_s = order_idx, order_d, sims
            else:
                full_order = np.lexsort((others, ds))
                scan_idx = others[full_order]
                scan_d = ds[full_order]
                scan_s = _cosine_sims(
                    desc[row_to_desc[int(s)]],
                    desc[[row_to_desc[int(t)] for t in scan_idx]])
            for p in range(scan_idx.size):
                if len(accepted) >= K_NEIGHBORS:
                    break
                if scan_s[p] > thr:
                    accepted.append(int(scan_idx[p]))
                    acc_d.append(float(scan_d[p]))
            if len(accepted) < MIN_QUALIFYING:
                neighbors[int(s)] = geometry_neighbors[int(s)]
            else:
                neighbors[int(s)] = (np.asarray(accepted, dtype=np.int64),
                                     np.asarray(acc_d, dtype=np.float64))
    return neighbors, thresholds


def _window_indices(bin_chromosomes, bin_starts, B):
    """3-bin window table (prev, self, next) along each chromosome's bin
    chain, ordered by bin_starts ascending (stable), never crossing
    chromosome boundaries; single-bin chains keep self in all slots."""
    win = np.empty((B, 3), dtype=np.int64)
    chrom_arr = np.asarray(bin_chromosomes)
    starts = np.asarray(bin_starts, dtype=np.float64)
    seen = []
    for c in chrom_arr:
        if c not in seen:
            seen.append(c)
    for c in seen:
        chain = np.where(chrom_arr == c)[0]
        chain = chain[np.argsort(starts[chain], kind="stable")]
        m = chain.size
        for pos in range(m):
            i = int(chain[pos])
            prev_i = int(chain[pos - 1]) if pos > 0 else i
            next_i = int(chain[pos + 1]) if pos < m - 1 else i
            win[i] = (prev_i, i, next_i)
    return win


def _smooth(L, assayed, nb_idx, nb_w, rows):
    """Step 8a: weighted mean of L over self plus qualifying neighbors,
    weights exp(-d/d_med) with d_med the spot's median neighbor distance;
    only assayed (t,b) contribute; no assayed contribution -> L[s,b]."""
    B = L.shape[1]
    out = np.full((len(rows), B), np.nan, dtype=np.float64)
    for start in range(0, len(rows), SMOOTH_ROW_CHUNK):
        rr = rows[start:start + SMOOTH_ROW_CHUNK]
        idx = nb_idx[rr]
        w = nb_w[rr]
        valid = idx >= 0
        idxc = np.where(valid, idx, rr[:, None])
        vals = L[idxc]
        okm = np.isfinite(vals) & assayed[idxc] & valid[:, :, None]
        ww = np.where(okm, w[:, :, None], 0.0)
        denom = ww.sum(axis=1)
        vv = np.where(okm, vals, 0.0)
        num = (vv * ww).sum(axis=1)
        safe = denom > 0
        sm = np.where(safe, num / np.where(safe, denom, 1.0), L[rr])
        out[start:start + len(rr)] = sm
    return out


def _dlm_chains(win):
    """Recover per-chromosome bin chains from the (prev, self, next) window
    table: a chain starts where prev == self and is followed via next until
    next == self. Every bin belongs to exactly one chain."""
    B = win.shape[0]
    chains = []
    starts = np.where(win[:, 0] == np.arange(B))[0]
    for i in starts:
        chain = [int(i)]
        nxt = int(win[i, 2])
        while nxt != chain[-1]:
            chain.append(nxt)
            nxt = int(win[nxt, 2])
        chains.append(np.asarray(chain, dtype=np.int64))
    return chains


def _dlm_smooth(y_rows, win, s_b2, q2):
    """Step 8b: exact linear-Gaussian local-level DLM fixed-interval
    (Rauch-Tung-Striebel) smoother along each chromosome bin chain.
    Per-bin observation variance s_b2 (log2 units squared), process
    variance q2. Each row's chain is filtered to its finite entries before
    smoothing; smoothed values are written only where the input was finite,
    so unassayed bins stay NaN. Chains of length 1 pass through unchanged.
    Rows are processed in SMOOTH_ROW_CHUNK chunks: O(chunk * B) float64."""
    n = y_rows.shape[0]
    out = y_rows.copy()
    chains = _dlm_chains(win)
    for st in range(0, n, SMOOTH_ROW_CHUNK):
        en = min(st + SMOOTH_ROW_CHUNK, n)
        Y = out[st:en]
        m = en - st
        for ch in chains:
            Lc = int(ch.size)
            if Lc < 2:
                continue
            ych = Y[:, ch]
            fin = np.isfinite(ych)
            if not fin.any():
                continue
            mu_f = np.full((m, Lc), np.nan, dtype=np.float64)
            V_f = np.full((m, Lc), np.nan, dtype=np.float64)
            mu = np.full(m, np.nan, dtype=np.float64)
            V = np.full(m, np.nan, dtype=np.float64)
            # forward filtering pass; V accumulates q2 at EVERY chain step
            # (prediction), so gaps of unassayed bins inflate the prediction
            # variance by gap*q2, matching the backward gap accounting.
            for p in range(Lc):
                ok = fin[:, p]
                Vp = V + q2
                if ok.any():
                    s2 = float(s_b2[ch[p]])
                    upd = ok & np.isfinite(Vp)
                    K = np.where(upd, Vp / np.where(upd, Vp + s2, 1.0), 0.0)
                    init = ok & ~np.isfinite(mu)
                    mu = np.where(init, ych[:, p],
                                  np.where(ok, mu + K * (ych[:, p] - mu),
                                           mu))
                    V = np.where(init, s2,
                                 np.where(ok, (1.0 - K) * Vp, Vp))
                else:
                    V = Vp
                mu_f[:, p] = np.where(ok, mu, np.nan)
                V_f[:, p] = np.where(ok, V, np.nan)
            # backward smoothing pass
            th = mu_f[:, Lc - 1].copy()
            res = np.full((m, Lc), np.nan, dtype=np.float64)
            res[:, Lc - 1] = th
            gap = np.ones(m, dtype=np.float64)
            for p in range(Lc - 2, -1, -1):
                fin_p = fin[:, p]
                fin_n = fin[:, p + 1]
                # gap counts the number of prediction steps between bin p
                # and the next observed bin at or after p+1, PER ROW: reset
                # to 1 whenever bin p+1 itself is observed in that row,
                # incremented otherwise. The gap state advances for every
                # row at every chain step regardless of whether any
                # chunk-mate observes bin p, so each row's smoothed values
                # are independent of chunk composition and row ordering
                # (exact RTS smoother per row).
                gap = np.where(fin_n, 1.0, gap + 1.0)
                if not fin_p.any():
                    continue
                Vf = V_f[:, p]
                Vpred = Vf + q2 * gap
                Kb = np.where(fin_p & np.isfinite(th) & (Vpred > 0),
                              Vf / np.where(Vpred > 0, Vpred, 1.0), 0.0)
                # a row whose later smoothed state is still undefined (its
                # right-hand neighbour chain tail was unobserved) restarts
                # from its own filtered mean instead of propagating NaN.
                th_new = np.where(np.isfinite(th),
                                  mu_f[:, p] + Kb * (th - mu_f[:, p]),
                                  mu_f[:, p])
                th = np.where(fin_p, th_new, th)
                res[:, p] = np.where(fin_p, th, np.nan)
            Y[:, ch] = np.where(fin, res, ych)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    data = np.load(args.input, allow_pickle=False)
    keys = set(data.files)

    counts = np.asarray(data["counts"])
    count_mask = np.asarray(data["count_mask"]).astype(bool)
    if counts.ndim != 2:
        raise ValueError("counts must be 2-D")
    S, G = counts.shape
    if count_mask.shape != (S, G):
        raise ValueError("count_mask shape mismatch")
    if "gene_to_bin" not in keys or "bin_ids" not in keys:
        raise ValueError("host bin axes absent; refusing to derive bins")
    gene_to_bin = np.asarray(data["gene_to_bin"]).astype(np.int64).ravel()
    if gene_to_bin.shape[0] != G:
        raise ValueError("gene_to_bin length mismatch")
    bin_ids = np.asarray(data["bin_ids"])
    B = int(bin_ids.shape[0])
    bin_chromosomes = np.asarray(data["bin_chromosomes"])
    bin_starts = np.asarray(data["bin_starts"])
    np.asarray(data["bin_ends"])
    np.asarray(data["bin_gene_counts"])
    if B <= 0 or gene_to_bin.size == 0:
        raise ValueError("empty bin axis")
    if gene_to_bin.min() < 0 or gene_to_bin.max() >= B:
        raise ValueError("gene_to_bin out of range")

    reference_mask = (np.asarray(data["reference_mask"]).astype(bool).ravel()
                      if "reference_mask" in keys else np.zeros(S, dtype=bool))
    coordinates = (np.asarray(data["coordinates"], dtype=np.float64)
                   if "coordinates" in keys else np.zeros((S, 2)))
    section_ids = (np.asarray(data["section_ids"]) if "section_ids" in keys
                   else None)
    spatial_valid = (np.asarray(data["spatial_valid_mask"]).astype(bool).ravel()
                     if "spatial_valid_mask" in keys
                     else np.ones(S, dtype=bool))

    image_available = False
    if "image_available" in keys:
        arr = np.asarray(data["image_available"])
        image_available = bool(arr.reshape(-1)[0]) if arr.size else False
    image_rgb = (np.asarray(data["image_rgb"]) if "image_rgb" in keys
                 else np.zeros((0, 0, 3), dtype=np.uint8))
    image_coordinates = (np.asarray(data["image_coordinates"], dtype=np.float64)
                         if "image_coordinates" in keys
                         else np.zeros((S, 2)))
    image_mask = (np.asarray(data["image_mask"]).astype(bool).ravel()
                  if "image_mask" in keys else np.zeros(S, dtype=bool))

    # ---- Steps 2-3: depth, gene normalization, bin aggregation -----------
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        depth = np.asarray(counts, dtype=np.float64).sum(
            axis=1, where=count_mask)
    zero_depth = depth <= 0
    gene_lists = _gene_bin_lists(gene_to_bin, B)
    rows_ok = (~zero_depth) & (count_mask.sum(axis=1) > 0)
    ref_rows = np.where(reference_mask & rows_ok)[0]
    share_rows = (ref_rows if ref_rows.size >= 20
                  else np.where(rows_ok)[0])
    # Step 4b: per-gene reference count share p_g = median over share
    # rows of per-row assayed-gene share c[s,g]/depth_s; the bin expected
    # exposure is built per spot from p_g restricted to that spot's
    # assayed genes (bin_wsum), so numerator and denominator of the
    # observation cover the same gene set (blockers
    # blk_centering_missing_bias, rec_partial_bin_denominator).
    p_g = _gene_shares(counts, count_mask, depth, share_rows, G)
    p_floor = 1.0 / (100.0 * max(B, 1))
    p_g = np.where(np.isfinite(p_g), np.maximum(p_g, p_floor), np.nan)
    bin_value, bin_count, bin_raw, bin_wsum, share_count = _aggregate_bins(
        counts, count_mask, depth, gene_lists, B, p_g=p_g)
    del p_g
    # Fallback exposure (repair of round-003 zero/NaN-share defect chain): a
    # bin whose assayed genes all lack a finite reference share (gene assayed
    # but observed zero in every share row, or never assayed by any share
    # row) would otherwise have bin_wsum == 0 and be uncallable despite
    # valid assayed counts and positive depth. Give such bins an explicit
    # small fallback exposure p_floor per assayed gene so the expected
    # exposure is strictly positive for any positive-depth spot. Wholly
    # unassayed bins (bin_count == 0), zero-depth spots and the true
    # abstention path (share_rows empty: no positive-depth observation
    # exists at all) remain uncallable.
    has_rows = share_rows.size > 0
    fallback = has_rows & (bin_count > 0) & (share_count == 0)
    bin_wsum = np.where(fallback, p_floor * bin_count, bin_wsum)
    del share_count, fallback, has_rows
    # assayed_bin gate: bin_count>0 (>=1 assayed gene, depth>0) AND
    # bin_wsum>0 (expected exposure defined: at least one finite floored
    # share, or the fallback exposure above). A bin with no reference share
    # for any assayed gene has zero expected exposure and is uncallable
    # (design decision per the migration map; the parent's isfinite term is
    # redundant because bin_value is NaN exactly where bin_count==0).
    assayed_bin = (bin_count > 0) & (bin_wsum > 0) & (~zero_depth[:, None])

    # ---- Step 4: reference profile ----------------------------------------
    r_all = _robust_all_spot_profile(bin_value, bin_count)
    if ref_rows.size >= 20:
        r_sup = _supplied_reference_profile(bin_value, bin_count, ref_rows)
        r = np.where(np.isfinite(r_sup), r_sup, r_all)
    else:
        r = r_all.copy()

    # ---- Step 5: count-likelihood log2 observation ------------------------
    # y_ib = log2((raw_ib + 0.5) / (depth_i * bin_wsum_ib + 0.5)).
    # bin_wsum_ib sums the per-gene reference shares p_g over exactly the
    # assayed genes of bin b for spot s, so the expected exposure matches
    # the raw-count numerator gene set (rec_partial_bin_denominator): a
    # spot missing half the genes of a diploid bin gets a halved expected
    # exposure too, removing the structural log2(assayed_fraction) offset.
    # The old median-based statistic is computed only for the pre/post
    # estimator diagnostic below.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        E_ib = depth[:, None] * bin_wsum
        L = np.log2(bin_raw + 0.5) - np.log2(E_ib + 0.5)
        L_old = np.log2(bin_value) - r[None, :]
    L[~assayed_bin] = np.nan
    L[~np.isfinite(L)] = np.nan
    L_old[~assayed_bin] = np.nan
    # Per-spot median centering over fully-assayed bins only: partially
    # assayed bins are excluded so a spot's missing genes elsewhere cannot
    # shift its fully-assayed bin values (blocker
    # blk_centering_missing_bias). Fallback: if fewer than 10 fully
    # assayed bins exist, use the median over all assayed bins (>= 10
    # required); else center 0.
    full_bin = np.zeros_like(bin_count, dtype=bool)
    for b, genes in enumerate(gene_lists):
        full_bin[:, b] = bin_count[:, b] == genes.size
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        L_full = np.where(full_bin, L, np.nan)
        med_full = np.nanmedian(L_full, axis=1)
        med_all = np.nanmedian(L, axis=1)
        n_full = np.isfinite(L_full).sum(axis=1)
        defined = np.isfinite(L).sum(axis=1)
        center = np.where(n_full >= 10, med_full,
                          np.where(defined >= 10, med_all, 0.0))
        center[~np.isfinite(center)] = 0.0
        del L_full, med_full, med_all, n_full, defined, full_bin
    L = L - center[:, None]
    L_old = L_old - center[:, None]
    # estimator-replacement diagnostic: within-execution pre/post change of
    # the observation statistic (old median-of-proportions log2 vs new
    # count-likelihood log2), absolute log2 units per finite entry; both
    # terms share the same per-spot median centering so the difference
    # isolates the estimator swap alone.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        d_est = np.abs(L - L_old)
        fin_e = np.isfinite(d_est)
        if fin_e.any():
            _log_diag({"stage": "intervention", "mechanism_id": 2,
                       "selected": int(fin_e.sum()),
                       "eligible": int(assayed_bin.sum()),
                       "changed": int((d_est[fin_e] > 0).sum()),
                       "statistic_min": float(d_est[fin_e].min()),
                       "statistic_median": float(np.median(d_est[fin_e])),
                       "statistic_max": float(d_est[fin_e].max()),
                       "threshold": 0.0,
                       "mean_absolute_change": float(d_est[fin_e].mean())})
        del d_est, fin_e, L_old, E_ib, bin_raw, bin_value

    # ---- Steps 6-7: neighbors (geometry / optional image gating) ----------
    valid_rows = np.where(spatial_valid &
                          np.isfinite(coordinates).all(axis=1))[0]
    valid_set = set(int(x) for x in valid_rows)
    image_eligible = (np.where(image_mask & spatial_valid &
                               np.isfinite(image_coordinates).all(axis=1))[0]
                      if image_available else np.zeros(0, dtype=np.int64))
    image_mode = bool(image_available and image_rgb.size > 0 and
                      image_eligible.size >= MIN_IMAGE_SPOTS)

    section_groups = _section_groups(section_ids, S)
    geometry_neighbors = _geometry_neighbors(section_groups, coordinates,
                                              valid_set, S)

    thresholds = {}
    if image_mode:
        desc = _extract_descriptors(image_rgb, image_coordinates,
                                    image_eligible)
        row_to_desc = {int(s): i for i, s in enumerate(image_eligible)}
        neighbors, thresholds = _image_neighbors(
            section_groups, coordinates, valid_set, desc, image_eligible,
            row_to_desc, geometry_neighbors)
    else:
        neighbors = geometry_neighbors

    nb_idx = np.full((S, K_NEIGHBORS + 1), -1, dtype=np.int64)
    nb_w = np.zeros((S, K_NEIGHBORS + 1), dtype=np.float64)
    nb_idx[:, 0] = np.arange(S)
    nb_w[:, 0] = 1.0
    nb_count = np.zeros(S, dtype=np.int64)
    d_meds = []
    own_w = []
    for s in range(S):
        s_int = int(s)
        if s_int not in valid_set or s_int not in neighbors:
            continue
        idx, d = neighbors[s_int]
        k = int(len(idx))
        nb_count[s] = k
        if k == 0:
            continue
        d_med = float(np.median(d))
        if not np.isfinite(d_med) or d_med <= 0:
            d_med = 1e-12
        d_meds.append(d_med)
        w = np.exp(-d / d_med)
        nb_idx[s, 1:1 + k] = idx
        nb_w[s, 1:1 + k] = w
        own_w.append(1.0 / (1.0 + float(w.sum())))

    # ---- Step 8: smoothing + bin-chain DLM fixed-interval smoother -------
    rows_with_vals = np.where(np.isfinite(L).any(axis=1))[0]
    sm = np.full((S, B), np.nan, dtype=np.float64)
    if rows_with_vals.size:
        sm[rows_with_vals] = _smooth(L, assayed_bin, nb_idx, nb_w,
                                     rows_with_vals)
    # per-bin observation variance: robust MAD of the centered log2 signal
    # over the reference rows (or the rows that defined the all-spot robust
    # profile when no supplied reference is available), floored at 0.1 * the
    # global median residual MAD; bins without any finite reference-row
    # entry fall back to the global median; constant epsilon floor keeps
    # K = V/(V+s2) well-defined (review note R1).
    var_rows = ref_rows if ref_rows.size >= 20 else rows_with_vals
    if var_rows is None or var_rows.size == 0:
        var_rows = np.arange(S, dtype=np.int64)
    win = _window_indices(bin_chromosomes, bin_starts, B)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        Lr = L[np.ix_(var_rows, np.arange(B))]
        med_b = np.nanmedian(Lr, axis=0)
        s_b = 1.4826 * np.nanmedian(np.abs(Lr - med_b[None, :]), axis=0)
        gm = float(np.nanmedian(s_b[np.isfinite(s_b)])) if \
            np.isfinite(s_b).any() else 0.0
        if not np.isfinite(gm) or gm <= 0.0:
            gm = 0.1
        s_b = np.where(np.isfinite(s_b) & (s_b > 0), s_b, 0.1 * gm)
        s_b = np.maximum(s_b, 1e-8)
        s_b2 = s_b * s_b
        q2 = 0.01 * float(np.median(s_b2))
    if not np.isfinite(q2) or q2 <= 0.0:
        q2 = 1e-8
    if rows_with_vals.size:
        sm_pre = sm[rows_with_vals].copy()
        sm[rows_with_vals] = _dlm_smooth(sm[rows_with_vals], win,
                                         s_b2, q2)
        # self-reported intervention coverage for the DLM mechanism: units
        # are absolute log2 change per finite entry (pre/post within this
        # execution); changed counts rows whose smoothed values differ at
        # all from the pre-smoother spatial-mean values.
        d = np.abs(sm[rows_with_vals] - sm_pre)
        fin_d = np.isfinite(d)
        if fin_d.any():
            row_mac = np.where(fin_d, d, 0.0).sum(axis=1) / \
                np.maximum(fin_d.sum(axis=1), 1)
            _log_diag({"stage": "intervention", "mechanism_id": 1,
                       "selected": int(rows_with_vals.size),
                       "eligible": int(rows_with_vals.size),
                       "changed": int((row_mac > 0).sum()),
                       "statistic_min": float(row_mac.min()),
                       "statistic_median": float(np.median(row_mac)),
                       "statistic_max": float(row_mac.max()),
                       "threshold": 0.0,
                       "mean_absolute_change": float(d[fin_d].mean())})
        del sm_pre, d, fin_d

    # ---- Step 9: identity calibration -------------------------------------
    # The parent's global IQR amplitude rescale (factor a in [0.5,2] toward
    # pooled IQR 0.1) is removed: the count-likelihood ratio carries its own
    # absolute log2 amplitude (migration-map decision). Step 11's f_high
    # |relative_cna|>0.25 consumer and the evaluator's 0.25 altered threshold
    # now see the raw count-likelihood amplitude (review opinion
    # rec_tumor_score_scale_shift is acknowledged as an intended scale shift).
    relative_cna = sm

    # ---- Step 10: callability ---------------------------------------------
    callable_mask = assayed_bin & (~zero_depth[:, None]) & np.isfinite(sm)
    relative_cna[~callable_mask] = 0.0
    relative_cna[~np.isfinite(relative_cna)] = 0.0
    relative_cna[~callable_mask] = 0.0
    callable_mask &= np.isfinite(relative_cna)

    # ---- Step 11: tumor_score ---------------------------------------------
    tumor_score = np.full(S, 0.5, dtype=np.float64)
    for s in range(S):
        row = callable_mask[s]
        n = int(row.sum())
        if n == 0:
            continue
        f_high = float(np.mean(np.abs(relative_cna[s, row]) > 0.25))
        val = 1.0 / (1.0 + math.exp(-(3.0 * f_high - 1.5)))
        tumor_score[s] = float(min(1.0, max(0.0, val)))

    # ---- diagnostics ------------------------------------------------------
    _log_diag({"stage": "branch_coverage", "mechanism_id": 0,
               "selected": int(image_eligible.size) if image_mode else 0,
               "eligible": int(image_eligible.size)})
    _log_diag({"stage": "smoothing", "mechanism_id": 0,
               "entries": int(S),
               "mean_own_weight": (float(np.mean(own_w)) if own_w else 1.0),
               "median_neighbors": (float(np.median(nb_count))
                                    if nb_count.size else 0.0),
               "half_window": 1,
               "tau": (float(np.median(d_meds)) if d_meds else 0.0)})

    if image_mode and image_eligible.size:
        # within-execution pre/post comparison of the image mechanism against
        # the geometry-only neighbor definition on the same RNA input
        g_idx = np.full((S, K_NEIGHBORS + 1), -1, dtype=np.int64)
        g_w = np.zeros((S, K_NEIGHBORS + 1), dtype=np.float64)
        g_idx[:, 0] = np.arange(S)
        g_w[:, 0] = 1.0
        changed = 0
        for s in image_eligible:
            s_int = int(s)
            gi, gd = geometry_neighbors.get(
                s_int, (np.empty(0, dtype=np.int64),
                        np.empty(0, dtype=np.float64)))
            ii, _ = neighbors.get(
                s_int, (np.empty(0, dtype=np.int64),
                        np.empty(0, dtype=np.float64)))
            if set(int(x) for x in ii) != set(int(x) for x in gi):
                changed += 1
            if len(gi):
                gd_med = float(np.median(gd))
                if not np.isfinite(gd_med) or gd_med <= 0:
                    gd_med = 1e-12
                g_idx[s, 1:1 + len(gi)] = gi
                g_w[s, 1:1 + len(gi)] = np.exp(-gd / gd_med)
        sel_rows = np.asarray(image_eligible, dtype=np.int64)
        sm_g = _smooth(L, assayed_bin, g_idx, g_w, sel_rows)
        sm_g = _dlm_smooth(sm_g, win, s_b2, q2)
        diff = np.abs(sm[np.ix_(sel_rows, np.arange(B))] - sm_g)
        both = np.isfinite(diff)
        mac = float(diff[both].mean()) if bool(both.any()) else 0.0
        # mac is reported UNSCALED (raw log2 units) so the paired statistic
        # isolates neighbor gating alone; no amplitude calibration exists
        # on the main path (Step 9 is the identity, review note R4).
        thr_vals = np.asarray([thresholds.get(int(s), 0.0)
                               for s in image_eligible], dtype=np.float64)
        _log_diag({"stage": "intervention", "mechanism_id": 0,
                   "selected": int(image_eligible.size),
                   "eligible": int(image_eligible.size),
                   "changed": int(changed),
                   "statistic_min": (float(thr_vals.min())
                                     if thr_vals.size else 0.0),
                   "statistic_median": (float(np.median(thr_vals))
                                        if thr_vals.size else 0.0),
                   "statistic_max": (float(thr_vals.max())
                                     if thr_vals.size else 0.0),
                   "threshold": (float(np.median(thr_vals))
                                  if thr_vals.size else 0.0),
                   "mean_absolute_change": mac})

    np.savez_compressed(args.output, relative_cna=relative_cna,
                        callable_mask=callable_mask,
                        tumor_score=tumor_score)


if __name__ == "__main__":
    main()
