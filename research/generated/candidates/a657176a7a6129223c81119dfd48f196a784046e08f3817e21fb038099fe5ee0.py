#!/usr/bin/env python3
"""Bin-resolution median-ratio robust relative CNA estimator
(round-002 refine of parent seed 41a764c...).

CHANGE (experiment.json action=refine, parent code_sha256
41a764cfef97ed82451908a536716fb846d874b7b7b1cb6442ef79be0f6132ba):
mandatory bin-contract migration plus the H1 median-ratio robust
baseline. All inference state now lives on bins (host gene_to_bin, 25
genes per bin per chromosome): exact pooled bin counts c_ib, per-spot
assayed depth L_i, proportions p_ib = c_ib/L_i, a robust shared
baseline q_b (per-bin weighted median of p_ib/s_i, weights
w_i = 1/(1+(MAD_i/tau)^2), tau=1, 5 iterations, unweighted median
fallback when top-50% weights exceed half of total weight), a
Poisson-ratio statistic log2((c_ib+0.5)/(mu_ib+0.5)) with
mu_ib = L_i*q_b*o_ib, a 3-bin running median per chromosome over
callable bins, and per-spot recentering (mean over callable bins).
The seed's gene-resolution state (self-baseline trim, VST window
pooling, depth shrinkage, gene covariate adjust, LOO calibration,
gene smoothing, soft thresholds) is removed with the migration.
Callability is o_ib > 0 (per-spot per-bin assayed gene count), NOT
c_ib > 0, so observed zeros remain callable (review R2).

Retained from the seed: input validation, canonical genomic ordering
with tied-coordinate fail-fast, abstention regimes, CLI contract.
"""

import argparse
import sys
import warnings

import numpy as np

BIN_GENES = 25       # fallback bin width when no gene_to_bin supplied
GENE_CHUNK = 2048    # gene-axis chunk for bounded aggregation
EPS = 1e-8           # ratio floor only (B3); separate from pseudocount
POIS_PSEUDO = 0.5    # Poisson-ratio pseudocount
BASE_ITERS = 5       # weighted-median baseline iterations
BASE_TAU = 1.0       # MAD scale of contamination weights
SMOOTH_HALF = 1      # 3-bin running median
CLIP = 8.0           # output log2 clip


def _coord_array(arr, G):
    if arr is None:
        return None
    a = np.asarray(arr).ravel()
    if a.size != G:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        try:
            a = a.astype(np.float64)
        except (TypeError, ValueError):
            return None
    if not np.all(np.isfinite(a)):
        return None
    return a


def _id_rank(gene_ids, G):
    if gene_ids is None:
        return None
    ids = np.asarray(gene_ids).ravel()
    if ids.size != G:
        return None
    try:
        ids = ids.astype(str)
    except Exception:
        return None
    try:
        _, rk = np.unique(ids, return_inverse=True)
    except TypeError:
        try:
            ids = np.asarray([str(x) for x in ids])
            _, rk = np.unique(ids, return_inverse=True)
        except Exception:
            return None
    return rk.astype(np.int64)


def _chrom_groups(chroms, starts, ends, G, id_rank=None):
    """Per-chromosome gene index lists in canonical (start, end, id) order.

    Retained from the seed (round-026 B1 hardening): coordinate ties with
    no usable gene_id tie-break, or a colliding tie-break, raise
    ValueError rather than producing permutation-dependent ordering.
    """
    s = _coord_array(starts, G)
    e = _coord_array(ends, G)
    if s is None and e is None:
        pos_s = np.arange(G, dtype=float)
        pos_e = pos_s
    else:
        if s is None:
            s = e
        if e is None:
            e = s
        pos_s, pos_e = s, e

    def order_of(idx):
        idx = np.asarray(idx, dtype=np.int64)
        if id_rank is not None:
            return np.lexsort((id_rank[idx], pos_e[idx], pos_s[idx]))
        return np.lexsort((pos_e[idx], pos_s[idx]))

    def check_coord_ties(idx):
        if idx.size < 2:
            return False
        oc = np.lexsort((pos_e[idx], pos_s[idx]))
        src = idx[oc]
        tied = (np.diff(pos_s[src]) == 0) & (np.diff(pos_e[src]) == 0)
        if not tied.any():
            return False
        if id_rank is None:
            raise ValueError(
                "genomic coordinates tie within a chromosome but no "
                "usable gene_id tie-break is available; refusing to "
                "produce permutation-dependent predictions")
        of = np.lexsort((id_rank[idx], pos_e[idx], pos_s[idx]))
        srf = idx[of]
        full = ((np.diff(pos_s[srf]) == 0) & (np.diff(pos_e[srf]) == 0)
                & (np.diff(id_rank[srf]) == 0))
        if full.any():
            raise ValueError(
                "genomic coordinates tie and the gene_id tie-break "
                "collides; refusing to produce permutation-dependent "
                "predictions")
        return True

    any_ties = False
    if chroms is None:
        idx = np.arange(G)
        any_ties = check_coord_ties(idx)
        return {0: idx[order_of(idx)]}
    ch = np.asarray(chroms).ravel()
    try:
        ch = ch.astype(str)
    except Exception:
        ch = np.asarray([str(x) for x in ch])
    if ch.size != G:
        print("[candidate] warning: chromosomes size != number of genes; "
              "falling back to a single all-gene ordering group",
              file=sys.stderr)
        idx = np.arange(G)
        any_ties = check_coord_ties(idx)
        return {0: idx[order_of(idx)]}
    groups = {}
    for c in np.unique(ch):
        idx = np.where(ch == c)[0]
        any_ties |= check_coord_ties(idx)
        groups[c] = idx[order_of(idx)]
    if any_ties and id_rank is not None:
        print("[candidate] note: tied genomic coordinates present; "
              "gene_id rank tie-break engaged", file=sys.stderr)
    return groups


def _as_bool_mask(m, name):
    """Contract-fixed boolean coercion; reject exotic/non-0-1 masks."""
    m = np.asarray(m)
    if m.dtype == bool:
        return m
    if m.dtype.kind in ("f", "i", "u"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            fin = np.isfinite(m.astype(np.float64))
        vals = np.where(fin, m.astype(np.float64), 0.5)
        if np.any((vals != 0.0) & (vals != 1.0)):
            raise ValueError(
                name + " is not an exact 0/1 finite mask; coercion "
                "would fabricate labels")
        return vals.astype(bool)
    raise ValueError(
        name + " has dtype " + str(m.dtype) + "; only boolean or "
        "exact 0/1 numeric masks are accepted")


def _weighted_median_per_bin(p, s, w, rows):
    """Per-bin weighted 50th percentile of p[r,b]/s[r] over selected rows.

    B3: if the top-50% weights (largest ceil(n/2)) exceed half of the
    total weight, fall back to the unweighted per-bin median.
    """
    B = p.shape[1]
    q = np.zeros(B, dtype=np.float64)
    n = int(rows.sum())
    if n == 0:
        return q
    ridx = np.where(rows)[0]
    ss = s[ridx]
    ww = w[ridx]
    tot = float(ww.sum())
    ws = np.sort(ww)[::-1]
    top_half = float(ws[:max(1, int(np.ceil(0.5 * n)))].sum())
    dominated = (n >= 2) and (top_half > 0.5 * tot)
    for b in range(B):
        with np.errstate(divide="ignore", invalid="ignore"):
            v = p[ridx, b] / ss
        good = np.isfinite(v)
        v = v[good]
        wb = ww[good]
        if v.size == 0:
            continue
        if dominated or float(wb.sum()) <= 0.0:
            q[b] = float(np.median(v))
            continue
        order = np.argsort(v, kind="stable")
        cv = np.cumsum(wb[order])
        k = int(np.searchsorted(cv, 0.5 * float(wb.sum())))
        k = min(k, v.size - 1)
        q[b] = float(v[order[k]])
    return q


def _bin_chrom_groups(gene_groups, gene_to_bin):
    """Ordered per-chromosome bin index lists (first-member order)."""
    out = {}
    for key, gidx in gene_groups.items():
        bseq = gene_to_bin[np.asarray(gidx, dtype=np.int64)]
        seen = []
        have = set()
        for b in bseq.tolist():
            if b not in have:
                have.add(b)
                seen.append(b)
        out[key] = np.asarray(seen, dtype=np.int64)
    return out


def _derive_gene_to_bin(groups, G):
    """Fallback mapping: BIN_GENES consecutive canonical genes per bin."""
    g2b = np.empty(G, dtype=np.int64)
    nxt = 0
    for _, gidx in groups.items():
        idx = np.asarray(gidx, dtype=np.int64)
        for c0 in range(0, idx.size, BIN_GENES):
            chunk = idx[c0:c0 + BIN_GENES]
            g2b[chunk] = nxt
            nxt += 1
    return g2b, nxt


def estimate_relative_cna(counts, reference_mask, count_mask, chroms,
                          starts, ends, gene_ids=None, gene_to_bin=None,
                          n_bins=None):
    counts = np.asarray(counts, dtype=np.float64)
    if counts.ndim != 2:
        raise ValueError("counts must be 2-D")
    if not np.all(np.isfinite(counts)) or np.any(counts < 0):
        raise ValueError(
            "counts must be finite, non-negative integer-valued counts")
    S, G = counts.shape
    reference_mask = _as_bool_mask(reference_mask, "reference_mask").ravel()
    if reference_mask.size != S:
        raise ValueError("reference_mask must have one entry per spot")
    if count_mask.shape != counts.shape:
        raise ValueError("count_mask shape must equal counts shape")
    count_mask = _as_bool_mask(count_mask, "count_mask")

    id_rank = _id_rank(gene_ids, G)
    groups = _chrom_groups(chroms, starts, ends, G, id_rank)

    if gene_to_bin is not None:
        g2b = np.asarray(gene_to_bin).ravel()
        if g2b.size != G:
            raise ValueError("gene_to_bin must have one entry per gene")
        try:
            g2b = g2b.astype(np.int64)
        except (TypeError, ValueError):
            raise ValueError("gene_to_bin must be integer bin indices")
        if g2b.size and int(g2b.min()) < 0:
            raise ValueError("gene_to_bin entries must be >= 0")
        B = int(g2b.max()) + 1 if g2b.size else 0
        if n_bins is not None:
            nb = int(n_bins)
            if nb < B:
                raise ValueError("gene_to_bin exceeds declared bin count")
            B = nb
    else:
        g2b, B = _derive_gene_to_bin(groups, G)
        print("[candidate] note: no supplied gene_to_bin; derived "
              + str(BIN_GENES) + "-gene canonical bins (B=" + str(B)
              + ")", file=sys.stderr)

    rel0 = np.zeros((S, B), dtype=np.float32)
    call0 = np.zeros((S, B), dtype=bool)
    if B == 0 or S == 0:
        return rel0, call0

    # ---- chunked gene -> bin aggregation (bounded temporaries) ------------
    # c_ib pooled counts; o_ib per-spot per-bin ASSAYED gene count (the
    # R2 callability predicate, so observed zeros stay callable).
    c = np.zeros((S, B), dtype=np.float64)
    o = np.zeros((S, B), dtype=np.float64)
    for g0 in range(0, G, GENE_CHUNK):
        g1 = min(g0 + GENE_CHUNK, G)
        bidx = g2b[g0:g1]
        ub = np.unique(bidx)
        ind = (bidx[:, None] == ub[None, :]).astype(np.float64)
        y = np.where(count_mask[:, g0:g1], counts[:, g0:g1], 0.0)
        msk = count_mask[:, g0:g1].astype(np.float64)
        c[:, ub] += y @ ind
        o[:, ub] += msk @ ind
        del ind, y, msk, bidx, ub

    L = c.sum(axis=1)
    pos = L > 0
    if not np.any(pos):
        return rel0, call0

    with np.errstate(divide="ignore", invalid="ignore"):
        p = c / np.where(pos, L, 1.0)[:, None]

    assayed = o > 0
    entry = assayed & pos[:, None]

    # ---- baseline row set and initialization u_b --------------------------
    ref_rows = reference_mask & pos
    inferred_mode = int(ref_rows.sum()) == 0
    if inferred_mode:
        # B1: per-bin MEDIAN of p_ib over all nonzero-depth spots.
        rows = pos.copy()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            u = np.nanmedian(np.where(entry, p, np.nan), axis=0)
    else:
        # supplied mode: per-bin MEAN over positive-depth reference spots.
        rows = ref_rows.copy()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            u = np.nanmean(np.where(entry & rows[:, None], p, np.nan),
                           axis=0)
    u = np.where(np.isfinite(u) & (u > 0), u, 0.0)

    with np.errstate(divide="ignore", invalid="ignore"):
        rat = p / np.maximum(u, EPS)[None, :]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        s = np.nanmedian(np.where(entry, rat, np.nan), axis=1)
    s = np.where(np.isfinite(s) & (s > 0), s, np.nan)
    del rat

    # ---- 5 weighted-median baseline iterations ----------------------------
    q_prev = u.copy()
    mad_last = np.zeros(S)
    for _ in range(BASE_ITERS):
        with np.errstate(divide="ignore", invalid="ignore"):
            lg = np.abs(np.log2(
                (p + EPS) / (np.maximum(q_prev, EPS) + EPS)[None, :]))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mad = np.nanmedian(
                np.where(entry & np.isfinite(s)[:, None], lg, np.nan),
                axis=1)
        mad = np.where(np.isfinite(mad), mad, 0.0)
        w = 1.0 / (1.0 + (mad / BASE_TAU) ** 2)
        elig = rows & np.isfinite(s)
        q = _weighted_median_per_bin(
            p, np.where(np.isfinite(s), s, 1.0), w, elig)
        mad_last = mad
        if np.allclose(q, q_prev, rtol=0, atol=1e-12):
            q_prev = q
            break
        q_prev = q
        del lg
    q = q_prev
    q = np.where(np.isfinite(q) & (q > 0), q, 0.0)

    # ---- Poisson-ratio log2 statistic -------------------------------------
    mu = L[:, None] * q[None, :] * o
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = np.log2((c + POIS_PSEUDO) / (mu + POIS_PSEUDO))
    call = entry & np.isfinite(rel)
    rel = np.where(call, rel, 0.0)

    # baseline diagnostic (self-reported coverage, NOT a qualification
    # metric). mechanism_id 4 = bin-resolution median-ratio baseline (H1).
    n_base_rows = int(rows.sum())
    genes_q = int((q > 0).sum())
    mfin = mad_last[np.isfinite(mad_last)]
    m_med = float(np.median(mfin)) if mfin.size else 0.0
    m_mad = (1.4826 * float(np.median(np.abs(mfin - m_med)))
             if mfin.size else 0.0)
    print("[candidate] H1 bin median-ratio baseline: mode="
          + ("inferred" if inferred_mode else "supplied")
          + " rows=" + str(n_base_rows) + "/" + str(S)
          + " bins_with_q=" + str(genes_q) + "/" + str(B)
          + " mad_median=" + format(m_med, ".5f")
          + " mad_mad=" + format(m_mad, ".5f"), file=sys.stderr)
    print('[bioalgo-diagnostic] {"stage":"baseline","mechanism_id":4,'
          + '"reference_count":' + str(n_base_rows)
          + ',"genes":' + str(genes_q)
          + ',"median":' + format(m_med, ".5f")
          + ',"mad":' + format(m_mad, ".5f")
          + ',"zero_genes":' + str(B - genes_q) + '}', file=sys.stderr)
    del mfin

    # ---- 3-bin running median per chromosome, callable bins only ---------
    bgroups = _bin_chrom_groups(groups, g2b)
    pre = rel.copy()
    neigh = []
    for _, bidx in bgroups.items():
        bidx = np.asarray(bidx, dtype=np.int64)
        if bidx.size == 0:
            continue
        vals = rel[:, bidx]
        ok = call[:, bidx]
        n = bidx.size
        parts = []
        for dlt in (-1, 0, 1):
            j = np.arange(n) + dlt
            valid = (j >= 0) & (j < n)
            jj = np.clip(j, 0, n - 1)
            shifted = vals[:, jj]
            sok = ok[:, jj] & valid[None, :]
            parts.append(np.where(sok, shifted, np.nan))
            neigh.append(int((ok[:, jj] & valid[None, :]).sum()))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            sm = np.nanmedian(np.stack(parts, axis=0), axis=0)
        has = np.isfinite(sm)
        rel[:, bidx] = np.where(has, sm, vals)
        del vals, ok, parts, sm, has
    neigh_med = float(np.median(neigh)) if neigh else 0.0
    print('[bioalgo-diagnostic] {"stage":"smoothing",'
          + '"entries":' + str(int(call.sum()))
          + ',"median_neighbors":' + format(neigh_med, ".1f")
          + ',"half_window":' + str(SMOOTH_HALF) + '}', file=sys.stderr)

    # intervention diagnostic for the running median (same H1 mechanism,
    # mechanism_id 4; changed = within-execution pre/post difference;
    # statistic units: absolute log2 change per callable entry).
    diff = np.where(call, np.abs(rel - pre), 0.0)
    changed = int((diff > 0).sum())
    elig_n = int(call.sum())
    if elig_n:
        dv = diff[call]
        dmin = float(dv.min())
        dmed = float(np.median(dv))
        dmax = float(dv.max())
        dmean = float(dv.mean())
    else:
        dmin = dmed = dmax = dmean = 0.0
    del diff, pre
    print('[bioalgo-diagnostic] {"stage":"intervention","mechanism_id":4,'
          + '"selected":' + str(changed)
          + ',"eligible":' + str(elig_n)
          + ',"changed":' + str(changed)
          + ',"statistic_min":' + format(dmin, ".6f")
          + ',"statistic_median":' + format(dmed, ".6f")
          + ',"statistic_max":' + format(dmax, ".6f")
          + ',"threshold":0.0'
          + ',"mean_absolute_change":' + format(dmean, ".6f") + '}',
          file=sys.stderr)

    # ---- per-spot recentering: mean over callable bins ---------------------
    if elig_n:
        cnt = call.sum(axis=1)
        tot = np.where(call, rel, 0.0).sum(axis=1)
        spot_mean = np.where(cnt > 0, tot / np.maximum(cnt, 1), 0.0)
        rel = rel - spot_mean[:, None]

    rel = np.where(call, np.clip(rel, -CLIP, CLIP), 0.0)
    return rel.astype(np.float32), call


def _write_abstention(path, shape):
    """Write the valid all-False abstention npz (shapes equal to `shape`)."""
    np.savez_compressed(
        path,
        relative_cna=np.zeros(shape, dtype=np.float32),
        callable_mask=np.zeros(shape, dtype=bool))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args(argv)
    d = np.load(args.input, allow_pickle=False)
    for k in ("counts", "reference_mask", "count_mask"):
        if k not in d.files:
            print("missing " + k, file=sys.stderr)
            return 2
    try:
        counts = np.asarray(d["counts"])
    except Exception as ex:
        print("input rejected: counts unreadable under allow_pickle=False: "
              + str(ex), file=sys.stderr)
        return 2
    if counts.ndim != 2:
        print("counts must be 2-D", file=sys.stderr)
        return 2

    def _abstain_and_fail(msg, shape):
        print(msg, file=sys.stderr)
        try:
            _write_abstention(args.output, shape)
            print("wrote abstention " + args.output + ": callable 0/"
                  + str(int(np.prod(shape))), file=sys.stderr)
        except Exception as wex:
            print("could not write abstention output: " + str(wex),
                  file=sys.stderr)
        return 2

    try:
        cm = np.asarray(d["count_mask"])
    except Exception as ex:
        return _abstain_and_fail(
            "input rejected: count_mask unreadable: " + str(ex),
            (counts.shape[0], 0))
    if cm.shape != counts.shape:
        return _abstain_and_fail(
            "input rejected: count_mask shape must equal counts shape",
            (counts.shape[0], 0))
    try:
        chroms = d["chromosomes"] if "chromosomes" in d.files else None
        starts = d["starts"] if "starts" in d.files else None
        ends = d["ends"] if "ends" in d.files else None
        gene_ids = d["gene_ids"] if "gene_ids" in d.files else None
        reference_mask = d["reference_mask"]
        gene_to_bin = d["gene_to_bin"] if "gene_to_bin" in d.files else None
        n_bins = None
        if "bin_ids" in d.files:
            n_bins = int(np.asarray(d["bin_ids"]).ravel().size)
        rel, call = estimate_relative_cna(
            counts, reference_mask, cm,
            chroms, starts, ends, gene_ids, gene_to_bin, n_bins)
    except (ValueError, TypeError) as ex:
        # Bins are unknown at rejection time, so the abstention npz uses
        # the spot axis with a zero bin axis (a shape-determinable valid
        # abstention; the diagnostic explains the rejection).
        return _abstain_and_fail("input rejected: " + str(ex),
                                 (counts.shape[0], 0))
    S = counts.shape[0]
    if rel.ndim != 2 or rel.shape[0] != S or call.shape != rel.shape:
        return _abstain_and_fail(
            "internal error: output shapes do not match the spot axis",
            counts.shape)
    if not np.all(np.isfinite(rel)):
        return _abstain_and_fail(
            "internal error: non-finite relative_cna entries", rel.shape)
    payload = {"relative_cna": rel.astype(np.float32),
               "callable_mask": call.astype(bool)}
    np.savez_compressed(args.output, **payload)
    print("wrote " + args.output + ": callable " + str(int(call.sum()))
          + "/" + str(call.size), file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
