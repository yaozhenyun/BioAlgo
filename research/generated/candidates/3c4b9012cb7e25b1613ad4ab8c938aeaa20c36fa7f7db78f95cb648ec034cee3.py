#!/usr/bin/env python3
"""Robust median bin-smoothing candidate with optional H-and-E-gated edges.

Implements accepted experiment 'alt-robust-median-bin-smoothing-he'.
All scientific definitions follow experiment.json algorithm_steps.

Round-002 execution repair (experiment.json action=repair, parent round-001
b8f435f8...): vectorized inferred_anchor, reference_profile.per_bin_median,
neighbor_sets (cKDTree with adaptive-k full-ranking scan) and the main
smoothing blend. All statistics (25th-percentile diploid anchor over
positive-depth assayed spots, median reference profile, rho>=0.5 gating on
the full ranking, 0.6/0.4 blend with finite-only neighbor means, recenter
guard) are preserved. Y and L0 are cast to float32 (documented precision
change).
"""
import argparse
import sys
import warnings

import numpy as np
from scipy.spatial import cKDTree

GENE_CHUNK_BYTES = 64 * 1024 * 1024
K_NEIGHBORS = 8
SMOOTH_W = 0.4
PATCH_HALF = 8  # 16x16 patch
RHO_GATE = 0.5
RECENTER_GUARD = 0.25
# a 16x16 RGB patch flattens to 2*PATCH_HALF x 2*PATCH_HALF x 3 values;
# round-003 fix: the previous 4*PATCH_HALF*PATCH_HALF (=256) preallocation
# mismatched extract_patches' 768-length vectors and raised ValueError
PATCH_DIM = 2 * PATCH_HALF * 2 * PATCH_HALF * 3


def diag(stage, **fields):
    rec = {"stage": stage}
    rec.update(fields)
    items = ",".join("%s:%s" % (k, v) for k, v in rec.items())
    print("[bioalgo-diagnostic] {%s}" % items, file=sys.stderr)


def _get(d, key, default=None):
    return d[key] if key in d else default


def normalize_and_aggregate(counts, count_mask, gene_to_bin, n_bins):
    """Chunked bounded gene pass + exact pooled integer bin aggregation.

    Returns bin_count (S,B) float64 POOLED COUNTS (sum over assayed member
    genes of raw integer counts), n_assayed (S,B) int64 and depth (S,)
    float64 assayed-row total counts. Replaces the parent's per-gene log2
    mean; no gene-resolution CNA statistic is produced.
    """
    counts = np.asarray(counts)
    count_mask = np.asarray(count_mask, dtype=bool)
    gene_to_bin = np.asarray(gene_to_bin, dtype=np.int64)
    S, G = counts.shape
    depth = np.where(count_mask, counts.astype(np.float64), 0.0).sum(axis=1)
    bin_count = np.zeros((S, n_bins), dtype=np.float64)
    n_assayed = np.zeros((S, n_bins), dtype=np.int64)
    if S == 0 or G == 0:
        bin_count[:] = np.nan
        return bin_count, n_assayed, depth
    c_g = max(1, int(GENE_CHUNK_BYTES // (S * 8)))
    for g0 in range(0, G, c_g):
        g1 = min(G, g0 + c_g)
        c = np.where(count_mask[:, g0:g1],
                     counts[:, g0:g1].astype(np.float64), 0.0)
        m = count_mask[:, g0:g1]
        mb = m.astype(np.int64)
        gbin = gene_to_bin[g0:g1]
        for b in np.unique(gbin):
            cols = np.nonzero(gbin == b)[0]
            bin_count[:, b] += c[:, cols].sum(axis=1)
            n_assayed[:, b] += mb[:, cols].sum(axis=1)
        del c, m, mb
    bin_count = np.where(n_assayed > 0, bin_count, np.nan)
    return bin_count, n_assayed, depth


def inferred_anchor(Y, n_assayed, depth):
    """Step 4(b): 25th-percentile diploid anchor over positive-depth assayed
    spots; re-centered to median 0 over defined entries.

    Vectorized: identical statistic to the parent's per-bin loop -- for each
    bin b, elig = (depth>0) & (n_assayed[:,b]>0), r[b] = 25th percentile
    (linear interpolation) of Y[elig,b], NaN when elig is empty; then defined
    entries are shifted by their median. Implemented by sorting the eligible
    (depth>0) rows per column with NaN (n_assayed==0) pushed to the end, then
    interpolating position 0.25*(cnt-1) exactly as np.percentile(...,25).
    """
    S, B = Y.shape
    r = np.full(B, np.nan, dtype=np.float64)
    if S == 0 or B == 0:
        return r
    pos = depth > 0
    if not pos.any():
        return r
    # bin proportions p_sb = bin_count_sb/(depth_s+1); percentile and
    # median recenter operate on proportions (float64)
    P = np.where(n_assayed > 0, Y / (depth + 1.0)[:, None], np.nan)
    Ye = np.where(n_assayed[pos, :] > 0, P[pos, :], np.nan)
    Ye.sort(axis=0)  # NaNs sort to the end of each column
    cnt = np.isfinite(Ye).sum(axis=0)
    valid = cnt > 0
    cols = np.arange(B)
    posf = 0.25 * (cnt - 1.0)
    posf = np.where(valid, posf, 0.0)
    lo = np.floor(posf).astype(np.int64)
    hi = np.ceil(posf).astype(np.int64)
    frac = (posf - lo).astype(Ye.dtype)
    vlo = Ye[lo, cols]
    vhi = Ye[hi, cols]
    rv = vlo + frac * (vhi - vlo)
    r = np.where(valid, rv.astype(np.float64), np.nan)
    defined = np.isfinite(r)
    if defined.any():
        r[defined] -= np.median(r[defined])
    r = np.where(defined, np.maximum(r, 0.0), np.nan)
    tot = np.nansum(r)
    if np.isfinite(tot) and tot > 0:
        r = np.where(defined, r / tot, np.nan)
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


def _section_patch_matrix(patches, elig):
    """Float32 (n, PATCH_DIM) patch matrix for a section plus norms/flags."""
    n = len(elig)
    if patches is None:
        return None, None, None
    phas = np.array([patches[s] is not None for s in elig], dtype=bool)
    if not phas.any():
        return None, None, None
    M = np.zeros((n, PATCH_DIM), dtype=np.float32)
    for i, s in enumerate(elig):
        if patches[s] is not None:
            M[i] = patches[s]
    nrm = np.linalg.norm(M, axis=1)
    return M, nrm, phas


def neighbor_sets(coordinates, coord_ok, depth, section_ids, image_available,
                  image_rgb, image_coordinates, image_mask):
    """Step 6: per-section exact k=8 neighbors with optional H-and-E gating.

    Gating is applied to the FULL same-section candidate ranking before
    selection (experiment step 6): edges failing rho<RHO_GATE are removed
    from the eligible set and k-prime<=8 nearest remaining neighbors are
    re-selected exactly, so a gated spot can keep neighbors ranked 9th+.

    Vectorized execution: a per-section cKDTree is queried with an adaptive
    k that doubles (up to k=n, i.e. the full same-section ranking) for the
    subset of spots that have not yet accumulated k-prime accepted
    neighbors. Candidates are scanned in returned distance order applying
    the identical rho>=RHO_GATE rule of the parent's full ordn scan, so the
    accepted set is the first k-prime gated-passing neighbors exactly as in
    the parent; the candidate pool is never capped below what a spot needs.
    Tie order on equidistant neighbors may differ from the parent's stable
    argsort (acknowledged risk; no definitional change).
    """
    S = coordinates.shape[0]
    neigh = [np.empty(0, dtype=np.int64) for _ in range(S)]
    if S == 0:
        return neigh, 0, 0, 0.0
    pos = (depth > 0) & coord_ok
    patches = None
    if image_available and image_rgb.size > 0 and image_mask.any():
        patches = extract_patches(image_rgb, image_coordinates, image_mask,
                                  coord_ok)
    # round-003: diagnostics are accumulated from unique (spot,target)
    # patch pairs folded once per section, not per adaptive round
    gated_seen, gated_removed, rho_vals = 0, 0, []
    for _, idx in build_sections(section_ids).items():
        elig = np.sort(idx[pos[idx]])
        n = len(elig)
        if n < 2:
            continue
        P = coordinates[elig].astype(np.float64)
        kk = min(K_NEIGHBORS, n - 1)
        tree = cKDTree(P)
        M, nrm, phas = _section_patch_matrix(patches, elig)
        acc_seen = {}
        # round-003 fix: adaptive rounds re-scan nearer candidates, so each
        # (spot,target) pair is collected once here and deduplicated after
        # the loop; rho is deterministic per pair, so the first occurrence
        # carries the pair's value.
        pair_keys, pair_rhos = [], []
        active = np.arange(n, dtype=np.int64)
        k = int(min(n, max(2 * kk, 16)))
        while active.size > 0:
            # bound per-chunk temporaries: (m,k) index arrays plus an
            # (m,k,PATCH_DIM) gather when H-and-E gating is active
            mcap = 16384 if M is not None else 262144
            qc = int(max(1, mcap // k))
            nxt = []
            for a0 in range(0, active.size, qc):
                a = active[a0:a0 + qc]
                _, j = tree.query(P[a], k=k)
                if j.ndim == 1:
                    j = j[:, None]
                ok = j != a[:, None]  # drop self-match (parent diagonal inf)
                if M is not None:
                    pa = phas[a]
                    A = M[a]
                    Cg = M[j]
                    dots = np.einsum("ik,ijk->ij", A, Cg)
                    na = nrm[a][:, None]
                    nb = nrm[j]
                    denom = na * nb
                    safe = denom > 0
                    rho = np.where(safe, dots / np.where(safe, denom,
                                                         np.float32(1.0)),
                                   np.float32(1.0))
                    both = pa[:, None] & phas[j]
                    ok &= ~both | (rho >= RHO_GATE)
                    # round-003: collect examined patch pairs per round;
                    # deduplicated after the section loop so adaptive
                    # re-scans cannot double-count diagnostics
                    br, bc = np.nonzero(both)
                    if br.size:
                        pair_keys.append(np.stack([a[br], j[br, bc]]))
                        pair_rhos.append(rho[br, bc])
                    del Cg, dots, rho, both, denom, safe
                csum = np.cumsum(ok, axis=1)
                acc = ok & (csum <= kk)  # first kk accepted, in scan order
                ri, ci = np.nonzero(acc)  # row-major keeps distance order
                if ri.size:
                    spots = elig[a[ri]]
                    targs = elig[j[ri, ci]]
                    for spt, tgt in zip(spots.tolist(), targs.tolist()):
                        # later adaptive rounds re-query nearer candidates;
                        # keep each edge once, nearest (first) occurrence wins
                        seen = acc_seen.setdefault(spt, set())
                        if tgt not in seen:
                            seen.add(tgt)
                            neigh[spt] = np.append(neigh[spt], tgt)
                if k < n:
                    got = acc.sum(axis=1)
                    if (got < kk).any():
                        nxt.append(a[got < kk])
                del j, ok, csum, acc
            if k >= n:
                break
            active = (np.concatenate(nxt) if nxt
                      else np.empty(0, dtype=np.int64))
            if active.size == 0:
                break
            k = int(min(n, k * 2))
        if pair_keys:
            keys = np.concatenate(pair_keys, axis=1)  # (2, pairs) int64
            rvals = np.concatenate(pair_rhos)
            # dedupe to unique (spot,target) pairs; rho is deterministic
            # per pair so the first (nearest) occurrence carries the value
            _, first = np.unique(keys, axis=1, return_index=True)
            gated_seen += int(first.size)
            gated_removed += int((rvals[first] < RHO_GATE).sum())
            rho_vals.extend(rvals[first].tolist())
            del keys, rvals, first
        pair_keys, pair_rhos = [], []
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
        BC, n_assayed, depth = normalize_and_aggregate(
            counts, count_mask, gene_to_bin, B)
        # pooled bin counts stay float64 end-to-end through the ratio;
        # only the final L0 is cast to float32 before smoothing
        refs = np.nonzero(reference_mask)[0]
        if len(refs) > 0:
            r, n_excl, estats = reference_profile(BC, n_assayed, depth, refs)
            diag("intervention", mechanism_id=1, selected=int(n_excl),
                 eligible=int(len(refs)), changed=int(n_excl),
                 statistic_min=estats[0], statistic_median=estats[1],
                 statistic_max=estats[2], threshold=estats[3],
                 mean_absolute_change=float(estats[4]))
        else:
            r = inferred_anchor(BC, n_assayed, depth)
        dm = np.isfinite(r)
        if dm.any():
            diag("baseline", mechanism_id=2 if len(refs) == 0 else 1,
                 reference_count=int(len(refs)), genes=int(dm.sum()),
                 median=float(np.median(r[dm])),
                 mad=float(np.median(np.abs(r[dm] - np.median(r[dm])))),
                 zero_genes=int((~dm).sum()))

        r_defined = dm[None, :]
        pre_callable = (n_assayed > 0) & (depth[:, None] > 0) & r_defined
        # mu_sb = (depth_s+1)*q_b expected pooled counts (float64, computed
        # in bounded row chunks); L0 = log2(C_sb+1) - log2(mu_sb+1)
        L0 = np.full((S, B), np.nan, dtype=np.float64)
        mu_r = max(1, int(16 * 1024 * 1024 // (max(B, 1) * 8)))
        qf = r.astype(np.float64)
        for r0 in range(0, S, mu_r):
            rr = np.arange(r0, min(S, r0 + mu_r))
            ok = pre_callable[rr]
            mu = (depth[rr] + 1.0)[:, None] * qf[None, :]
            with np.errstate(divide="ignore", invalid="ignore"):
                lr = np.log2(BC[rr] + 1.0) - np.log2(mu + 1.0)
            L0[rr] = np.where(ok, lr, np.nan)
            del mu, lr, ok
        del BC
        L0 = L0.astype(np.float32)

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

        any_call = pre_callable.any(axis=1)
        rows_call = np.nonzero(any_call)[0]
        nentries = int(pre_callable.sum())
        if rows_call.size > 0:
            with_nb = np.array([s for s in rows_call
                                if len(neigh[s]) > 0], dtype=np.int64)
            cnt = np.zeros(S, dtype=np.int64)
            nsum = np.zeros((S, B), dtype=np.float32)
            if with_nb.size > 0:
                src = np.concatenate(
                    [np.full(len(neigh[s]), s, dtype=np.int64)
                     for s in with_nb])
                dst = np.concatenate([neigh[s] for s in with_nb])
                # finite-only neighbor accumulation, exactly the parent's
                # fin = isfinite(L0[nb]); cnt = fin.sum(0); sum of finite
                pc = max(1, int(32 * 1024 * 1024 // (B * 4)))
                for p0 in range(0, dst.size, pc):
                    p1 = min(dst.size, p0 + pc)
                    v = L0[dst[p0:p1]]
                    fin = np.isfinite(v)
                    np.add.at(nsum, src[p0:p1],
                              np.where(fin, v, np.float32(0.0)))
                    np.add.at(cnt, src[p0:p1], fin.sum(axis=1))
                    del v, fin
                # first kk accepted in scan order per spot (neigh lists are
                # appended in nondecreasing distance)
                c = cnt[with_nb][:, None]
                has = c > 0
                nbmean = nsum[with_nb] / np.maximum(c, 1).astype(np.float32)
                blended = np.where(
                    has,
                    (np.float32(1.0 - SMOOTH_W) * L0[with_nb]
                     + np.float32(SMOOTH_W) * nbmean),
                    L0[with_nb])
                L0[with_nb] = blended
                del c, has, nbmean, blended
            del nsum, cnt
            if nentries > 0:
                wsum = (1.0 - SMOOTH_W) * float(nentries)
                nbcounts = [len(neigh[s]) for s in rows_call]
                med_nb = float(np.median(nbcounts)) if nbcounts else 0.0
                diag("smoothing", mechanism_id=3, entries=int(nentries),
                     mean_own_weight=float(wsum / nentries),
                     median_neighbors=med_nb, half_window=0.0,
                     tau=0.0)
            # fill outputs in bounded row chunks: masked fill plus per-row
            # median recenter under the parent's RECENTER_GUARD rule
            rc = max(1, int(16 * 1024 * 1024 // (max(B, 1) * 8)))
            for r0 in range(0, rows_call.size, rc):
                rr = rows_call[r0:r0 + rc]
                rel = np.where(pre_callable[rr],
                               L0[rr].astype(np.float64), np.nan)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    med = np.nanmedian(rel, axis=1)
                shift = np.where(np.abs(med) > RECENTER_GUARD, med, 0.0)
                rel = rel - shift[:, None]
                relative[rr] = np.where(np.isfinite(rel), rel, 0.0)
                callable_mask[rr] = pre_callable[rr]
                del rel, med, shift
            del L0

            m_s = np.zeros(S)
            for r0 in range(0, rows_call.size, rc):
                rr = rows_call[r0:r0 + rc]
                ab = np.where(callable_mask[rr],
                              np.abs(relative[rr]), np.nan)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    m_s[rr] = np.nanmedian(ab, axis=1)
                del ab
            mad_all = 1.4826 * float(np.median(m_s))
            if mad_all > 0:
                q = float(np.percentile(m_s, 75))
                tumor_score = 1.0 / (1.0 + np.exp(-((m_s - q) / mad_all)))

    relative[~np.isfinite(relative)] = 0.0
    np.savez_compressed(args.output, relative_cna=relative,
                        callable_mask=callable_mask, tumor_score=tumor_score)


def reference_profile(Y, n_assayed, depth, refs):
    """Supplied-reference robust profile on BIN PROPORTIONS.

    p_rb = bin_count_rb/(depth_r+1) for eligible (assayed) reference rows,
    then q_b = column median over retained refs, clipped at 0 and renormed
    to sum 1 over defined bins. Contamination exclusion is the parent's
    median-|p_rb - q_b| MAD guard (>=2 refs) applied on proportion rows;
    a single reference falls back to inferred_anchor for undefined bins.
    All arithmetic in float64.
    """
    S, B = Y.shape
    dep_ref = depth[refs] + 1.0
    P = np.where(n_assayed[refs, :] > 0, Y[refs, :] / dep_ref[:, None],
                 np.nan)

    def per_bin_median(idx):
        if len(idx) == 0:
            return np.full(B, np.nan)
        sub = np.where(n_assayed[idx, :] > 0, Y[idx, :] / (depth[idx] + 1.0)
                       [:, None], np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            r = np.nanmedian(sub, axis=0)
        return np.asarray(r, dtype=np.float64)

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
                e[j] = np.median(np.abs(P[j, dom] - r[dom]))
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
    r = np.where(np.isfinite(r), np.maximum(r, 0.0), np.nan)
    tot = np.nansum(r)
    if np.isfinite(tot) and tot > 0:
        r = np.where(np.isfinite(r), r / tot, np.nan)
    return r, n_excl, stats


if __name__ == "__main__":
    main()
