"""Bin-resolution relative CNA estimator (experiment round-003, parent seed
41a764cfef97ed82451908a536716fb846d874b7b7b1cb6442ef79be0f6132ba).

One scientific mechanism (robust bin baseline) plus the mandatory bin-state
migration, per the registered experiment.json:

  * Output resolution is BIN (25 consecutive genes per bin, host-supplied
    gene_to_bin / bin_ids / bin_chromosomes / bin_starts / bin_ends /
    bin_gene_counts axes). All inference state is (spots, B); gene-indexed
    arrays exist only inside bounded GENE_CHUNK-column normalization
    blocks and are released after integer bin aggregation.
  * Baseline: a bin-level median-of-ratios proportion baseline q_b with
    per-spot size factors s_i (5 Jacobi iterations over nonzero-depth
    rows; supplied-reference mode restricts the rows to reference spots
    and adds MAD reweighting w_i = 1/(1+MAD_i^2), replacing the parent's
    _offset_clean/_contam_clean and _gene_covariate_adjust stages).
  * Expected bin count mu_ib = L_i * q_b * a_ib (L_i = assayed count
    depth, a_ib = assayed member-gene count); statistic
    rel_ib = VST_SCALE*(vst(c_ib+p)-vst(den_ib))/LN2 with the SINGLE
    denominator rule den_ib = max(mu_ib, p_bin) + p_bin (review R2
    resolved to one rule; the q_b==0 fallback is the mu==0 special case
    of it).
  * Retained parent stages migrated to bins, definitions unchanged:
    VST statistic, per-spot unbounded median recentering, LOO null
    calibration (per-chromosome bin arms), depth-anchored absolute-count
    sampling noise, depth shrinkage toward the arm median with the
    low-depth steepened ramp, variance-adaptive smoothing (half = 1 bin,
    i.e. a 3-bin window), noise-standardized band-protection gate,
    capped soft threshold, null-band soft threshold, information gate
    and null shrinkage.
  * H&E morphology mechanism (review blocker HE_mechanism_absent): when
    the input supplies an ACTUAL aligned image (image_available true),
    per-spot Ruifrok H&E stain concentrations from an 8x8 pixel patch at
    the supplied image_coordinates (top-left origin, x right, y down;
    used directly, no re-registration) modulate the per-ROW smoothing
    prior scale: morphologically typical tissue keeps SMOOTH_TAU,
    atypical tissue is smoothed more (tau clipped to [0.5, 2.0]*SMOOTH_TAU).
    With no image the path is fully disabled and predictions are
    identical to the RNA-only run; image data is never fabricated.
  * Removed (named, per the migration map): _gene_covariate_adjust
    (gene-space PC regression has no bin-native analogue after integer
    aggregation; its cleaning role is subsumed by MAD-reweighted q_b),
    _offset_clean/_contam_clean (subsumed by the MAD-reweighted
    median-of-ratios iteration), and the gene-level windowed pooling.

CLI: candidate.py --input OBSERVATIONS_NPZ --output PREDICTIONS_NPZ.
Outputs: relative_cna (float32, log2 relative expression, (S, B), finite
wherever callable) and callable_mask (bool, (S, B)). No integer copy-state,
absolute copy number or historical-WGD claim is made; relative dosage only.
"""
import argparse
import sys
import warnings

import numpy as np

# --- frozen parent policy constants (unchanged values) ---------------------
DISP = 0.1                  # NB inverse-dispersion: Var = mu + d*mu^2
LAMBDA_FACTOR = 0.5         # soft-threshold scale multiplier
LAMBDA_CAP = 0.05           # never shrink more than this (recall protection)
DEFAULT_SIGMA_REF = 0.15    # fallback between-reference noise (nref < 3)
PSEUDO_FRAC = 0.02          # pseudocount as fraction of median expected bin
SMOOTH_TAU = 0.12           # signal prior scale (log2)
LN2 = float(np.log(2.0))
VST_SCALE = 2.0             # recovers log2-ratio scale
DEPTH_TAU = 0.15            # depth-shrinkage prior scale (log2)
DEPTH_CAP = 0.5             # base max fraction pulled toward the arm median
DEPTH_STEEP_GAMMA = 1.0     # low-depth ramp slope steepening
DEPTH_STEEP_CAP_MAX = 0.85  # per-row cap ceiling for lowest-depth rows
Z_GATE = 2.0                # noise-standardized protection threshold (sd)
MAX_LOO_FOLDS = 400         # hard cap on leave-one-out folds
NULL_Q = 0.95               # upper quantile of |LOO residual| = null band
LOO_BAND_MIN = 0.03         # band floor (log2)
LOO_BAND_MAX = 0.12         # band ceiling (log2)
LOO_LAM_FRAC = 0.5          # per-arm soft-threshold floor = frac * band
LOO_LAM_CAP = 0.08
LOO_SIG_BLEND = 0.5
DEFAULT_BAND = 0.08
NSHRINK_TAU = 0.12          # null-shrinkage prior scale (= SMOOTH_TAU)
NSHRINK_RATIO_CAP = 100.0
GATE_DEPTH_Q = 0.10
GATE_FLOOR_FRAC = 0.05
GATE_MAX_FRAC = 0.02

# --- bin-migration constants -----------------------------------------------
GENE_CHUNK = 2048           # gene columns per bounded normalization block
ROW_CHUNK = 512             # row block for (S, B) float64 passes
ABS_CHUNK = 128             # row block for the depth-anchored noise pass
SMOOTH_HALF = 1             # smoothing half-width in BINS (3-bin window)
BASE_ITERS = 5              # median-of-ratios Jacobi iterations


def _vst(x):
    """CopyKAT-style VST log(sqrt(x)+sqrt(x+1)); x >= 0 here."""
    x = np.asarray(x, dtype=np.float64)
    return np.log(np.sqrt(x) + np.sqrt(x + 1.0))


def _vst_deriv(x):
    """Derivative of _vst: 1 / (2*sqrt(x)*sqrt(x+1))."""
    x = np.asarray(x, dtype=np.float64)
    return 1.0 / (2.0 * np.sqrt(x) * np.sqrt(x + 1.0))


def _as_bool_mask(m, name):
    """Validate a contract mask without ever fabricating labels."""
    m = np.asarray(m)
    if m.dtype.kind not in ("b", "i", "u", "f"):
        raise ValueError(f"{name} must be a boolean-valued array")
    if m.dtype.kind == "f":
        v = m.astype(np.float64, copy=False).ravel()
        if v.size and (not np.all(np.isfinite(v))
                       or not np.all((v == 0.0) | (v == 1.0))):
            raise ValueError(
                f"{name} is float-dtype but not an exact 0/1 finite mask; "
                f"coercion would fabricate labels (NaN -> True)")
    return m.astype(bool)


def _as_str_array(a, n):
    """Coerce an axis array to a length-n unicode array (never fails)."""
    try:
        v = np.asarray(a).ravel()
    except Exception:
        v = None
    if v is None or v.size != n:
        return np.array([str(i) for i in range(n)])
    if v.dtype.kind in ("U", "S"):
        return v.astype("U")
    try:
        return v.astype("U")
    except Exception:
        return np.array([str(x) for x in v])


def _coord_axis(a, n):
    """Finite float coordinate axis of length n, or zeros."""
    try:
        v = np.asarray(a, dtype=float).ravel()
    except Exception:
        v = None
    if v is None or v.size != n:
        return np.zeros(n, dtype=np.float64)
    return np.where(np.isfinite(v), v, 0.0)


def _bin_groups(bin_chromosomes, bin_starts, bin_ends, bin_ids, B):
    """Per-chromosome bin column blocks in canonical
    (start, end, opaque bin_id rank) order.

    Membership comes ONLY from the host-supplied bin axes (coordinates and
    opaque IDs); it never depends on expression, labels or predictions.
    Gene-column permutations leave these axes unchanged, so bin-level
    equivariance is exact by construction.
    """
    ch = _as_str_array(bin_chromosomes, B)
    st = _coord_axis(bin_starts, B)
    en = _coord_axis(bin_ends, B)
    ids = _as_str_array(bin_ids, B)
    try:
        id_rank = np.unique(ids, return_inverse=True)[1].astype(np.int64)
    except Exception:
        id_rank = np.arange(B, dtype=np.int64)
    groups = {}
    for c in np.unique(ch):
        sel = np.where(ch == c)[0]
        order = np.lexsort((id_rank[sel], en[sel], st[sel]))
        groups[str(c)] = sel[order]
    if not groups:
        groups["all"] = np.arange(B, dtype=np.int64)
    return groups


def _arm_index_lists(groups):
    """Chromosome-arm column blocks (two halves per chromosome group)."""
    arms = []
    for _, idx in groups.items():
        idx = np.asarray(idx, dtype=np.int64)
        n = len(idx)
        h = n // 2
        if h >= 5 and n - h >= 5:
            arms.append(idx[:h])
            arms.append(idx[h:])
        elif n >= 5:
            arms.append(idx)
    return arms


def _mor_baseline(c, a, L, rows, iters=BASE_ITERS, mad_reweight=False):
    """Bin-level median-of-ratios baseline (the experiment mechanism).

    Per-assayed-gene proportion r_ib = c_ib / (L_i * a_ib). Jacobi
    iteration (review R4 resolved: all s_i recomputed from the previous
    iteration's q, then q from the NEW s within the same iteration;
    failed bins keep the previous q):
        s_i  = median_b ( c_ib / (L_i * q_b * a_ib) )   over a_ib>0, q_b>0
        q_b  = median_i ( r_ib / s_i )                  over a_ib>0
    Supplied-reference mode additionally reweights the q update with
    w_i = 1/(1+MAD_i^2), MAD_i = median_b |log2((c_ib+0.5)/(mu_ib+0.5))|
    (a weighted MEAN of r_ib/s_i; the reweight statistic form is fixed
    here because the plan named only the weights).

    Returns (q (B,), s (len(rows),), diag).
    """
    rows = np.asarray(rows, dtype=np.int64)
    B = c.shape[1]
    diag = {"rows": int(rows.size), "iters": int(iters),
            "mad_reweight": bool(mad_reweight)}
    if rows.size == 0 or B == 0:
        return np.zeros(B, dtype=np.float64), np.zeros(0), diag
    cs = c[rows]
    asub = a[rows]
    Ls = L[rows].astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(asub > 0,
                     cs / np.maximum(Ls[:, None] * asub, 1e-300), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        q = np.nanmean(r, axis=0)
    q = np.where(np.isfinite(q) & (q > 0), q, 0.0)
    s = np.ones(rows.size, dtype=np.float64)
    for _ in range(int(iters)):
        with np.errstate(divide="ignore", invalid="ignore"):
            mu = Ls[:, None] * q[None, :] * asub
            ratio = np.where((asub > 0) & (q[None, :] > 0),
                             cs / np.maximum(mu, 1e-300), np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            s_new = np.nanmedian(ratio, axis=1)
        s_new = np.where(np.isfinite(s_new) & (s_new > 0), s_new, 1.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            x = np.where(asub > 0, r / s_new[:, None], np.nan)
        if mad_reweight:
            with np.errstate(divide="ignore", invalid="ignore"):
                lr = np.abs(np.log2((cs + 0.5)
                                    / (np.maximum(mu, 0.0) + 0.5)))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                mad_i = np.nanmedian(np.where(asub > 0, lr, np.nan), axis=1)
            w = 1.0 / (1.0 + np.nan_to_num(mad_i, nan=1e6) ** 2)
            w = np.where(np.isfinite(w) & (w > 0), w, 0.0)
            wm = np.where(np.isfinite(x), w[:, None], 0.0)
            den = wm.sum(axis=0)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                num = np.nansum(np.where(np.isfinite(x), x, 0.0) * wm,
                                axis=0)
            q_new = np.where(den > 0, num / np.where(den > 0, den, 1.0),
                             np.nan)
            del lr, mad_i, w, wm, den, num
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                q_new = np.nanmedian(x, axis=0)
        q = np.where(np.isfinite(q_new) & (q_new > 0), q_new, q)
        s = s_new
        del mu, ratio, x
    diag["bins_positive_q"] = int(np.sum(q > 0))
    diag["s_median"] = float(np.median(s)) if s.size else 1.0
    return q, s, diag


def _he_stain_features(image_rgb, image_coordinates, image_available,
                        image_mask, n_spots):
    """Per-spot H&E stain-concentration features from an actual aligned
    image (review blocker HE_mechanism_absent).

    Uses ONLY the supplied image_rgb pixels (never RNA counts, labels or
    fabricated data). For each spot with a finite, mask-true image
    coordinate inside the image, the mean RGB of an 8x8 patch centered
    on (x, y) (top-left origin, x right, y down; coordinates are pixels
    in image_rgb and are used directly, with no re-registration or
    resize) is decomposed by Ruifrok-style stain unmixing with FIXED H&E
    reference stain vectors H=(0.65,0.70,0.29), E=(0.07,0.99,0.11) in
    optical-density space (od = -log((rgb+1)/256)): the (H,E)
    concentrations solve od = c_H*H + c_E*E by least squares.

    Returns (H, E) concentration arrays (length n_spots) and a validity
    mask; spots without a valid patch get 0/False and never influence
    the mechanism. Returns all-invalid when no usable image is supplied
    or fewer than 3 valid patches exist (the mechanism is disabled
    rather than extrapolated).
    """
    H = np.zeros(n_spots, dtype=np.float64)
    E = np.zeros(n_spots, dtype=np.float64)
    valid = np.zeros(n_spots, dtype=bool)
    if not bool(image_available):
        return H, E, valid
    try:
        img = np.asarray(image_rgb)
    except Exception:
        return H, E, valid
    if img.ndim != 3 or img.shape[2] < 3 or img.shape[0] < 1 \
            or img.shape[1] < 1:
        return H, E, valid
    img = img[:, :, :3]
    ih, iw = img.shape[0], img.shape[1]
    try:
        coords = np.asarray(image_coordinates, dtype=np.float64)
    except Exception:
        return H, E, valid
    if coords.ndim != 2 or coords.shape[0] != n_spots or coords.shape[1] < 2:
        return H, E, valid
    coords = coords[:, :2]
    try:
        m = np.asarray(image_mask)
        msk = _as_bool_mask(m, "image_mask").ravel() \
            if m.size == n_spots else np.ones(n_spots, dtype=bool)
    except Exception:
        msk = np.ones(n_spots, dtype=bool)
    ok = msk & np.all(np.isfinite(coords), axis=1)
    half = 3  # 8x8-ish window, clamped at the image border
    xi = np.clip(np.rint(coords[:, 0]).astype(np.int64), 0, iw - 1)
    yi = np.clip(np.rint(coords[:, 1]).astype(np.int64), 0, ih - 1)
    x0 = np.clip(xi - half, 0, iw)
    x1 = np.clip(xi + half + 1, 0, iw)
    y0 = np.clip(yi - half, 0, ih)
    y1 = np.clip(yi + half + 1, 0, ih)
    stain = np.array([[0.65, 0.70, 0.29],
                      [0.07, 0.99, 0.11]], dtype=np.float64)
    pinv = np.linalg.pinv(stain)
    n_valid = 0
    for i in np.where(ok)[0]:
        if x1[i] <= x0[i] or y1[i] <= y0[i]:
            continue
        patch = img[y0[i]:y1[i], x0[i]:x1[i], :].astype(np.float64)
        rgb = patch.reshape(-1, 3).mean(axis=0)
        if not np.all(np.isfinite(rgb)):
            continue
        od = -np.log((rgb + 1.0) / 256.0)
        conc = pinv @ od
        if not np.all(np.isfinite(conc)):
            continue
        H[i] = float(conc[0])
        E[i] = float(conc[1])
        valid[i] = True
        n_valid += 1
    if n_valid < 3:
        return (np.zeros(n_spots, dtype=np.float64),
                np.zeros(n_spots, dtype=np.float64),
                np.zeros(n_spots, dtype=bool))
    return H, E, valid


def _he_morphology_tau(H, E, valid, live):
    """Per-row smoothing prior scale from H&E stain concentrations.

    Rows without valid stain features keep tau = SMOOTH_TAU exactly (no
    image influence). Among valid, live rows, the atypicality score is
    the robust Mahalanobis distance of log(H/(E+eps)) and log(H+E)
    (stain proportions and total stain amount, both dimensionless
    log-concentration units) from the row-wise median; tau_i =
    clip(1 + 0.5 * z_i, 0.5, 2.0) * SMOOTH_TAU, where z_i is the
    MAD-scaled atypicality. Atypical morphology therefore gets MORE
    smoothing (larger prior scale -> lower weight on the row's own
    value); typical tissue is unchanged or smoothed slightly less.
    Returns tau (S,), diag dict.
    """
    S = len(H)
    tau = np.full(S, float(SMOOTH_TAU), dtype=np.float64)
    diag = {"valid": int(valid.sum()), "selected": 0, "eligible": 0,
            "changed": 0, "statistic_min": 0.0, "statistic_median": 0.0,
            "statistic_max": 0.0, "tau_median": float(SMOOTH_TAU)}
    sel = valid & live
    if not np.any(sel):
        return tau, diag
    with np.errstate(divide="ignore", invalid="ignore"):
        f1 = np.log(np.maximum(H, 1e-6) / np.maximum(E, 1e-6))
        f2 = np.log(np.maximum(H + E, 1e-6))
    feats = np.column_stack([f1[sel], f2[sel]])
    med = np.median(feats, axis=0)
    d = np.abs(feats - med[None, :])
    mad = 1.4826 * np.median(d, axis=0)
    mad = np.where(mad > 1e-6, mad, 1e-6)
    z = np.sqrt(np.sum((d / mad[None, :]) ** 2, axis=1))
    if not np.all(np.isfinite(z)):
        return tau, diag
    mult = np.clip(1.0 + 0.5 * z, 0.5, 2.0)
    tau[sel] = float(SMOOTH_TAU) * mult
    changed = int(np.sum(np.abs(tau[sel] - float(SMOOTH_TAU)) > 1e-9))
    diag.update({"selected": int(sel.sum()), "eligible": int(sel.sum()),
                 "changed": changed,
                 "statistic_min": float(z.min()),
                 "statistic_median": float(np.median(z)),
                 "statistic_max": float(z.max()),
                 "tau_median": float(np.median(tau[sel]))})
    return tau, diag


def _loo_null_calibration_bins(cR, aR, LR, q, p, arms):
    """Leave-one-reference-out null calibration on BINS (round-023
    mechanism, redefined at (n_ref, B)).

    For each (capped) reference row r, the baseline is rebuilt EXCLUDING r
    (one median pass of the per-assayed-gene proportions over the other
    reference rows, seeded by the converged full-data baseline at failed
    bins -- a documented single-pass approximation to a 5-iteration LOO
    refit that keeps runtime bounded), the same VST bin statistic is
    applied to row r, and the fold residual (median-centered) is stored.
    Outputs: per-bin offset (bin median blended 50/50 with its arm
    median), per-bin null band (NULL_Q quantile of |residual| aggregated
    to per-arm medians, clipped to [LOO_BAND_MIN, LOO_BAND_MAX]), per-bin
    lam floor and sig floor. All statistics are per-column
    (order-independent); arms are fixed canonical bin index sets.
    """
    diag = {"folds": 0, "arms": len(arms), "defaulted_genes": 0}
    n, B = cR.shape
    zero = np.zeros(B, dtype=np.float64)
    if n < 2 or B == 0:
        diag["reason"] = "insufficient references for LOO"
        return zero, None, None, zero, diag
    folds = np.arange(n, dtype=np.int64)
    if n > MAX_LOO_FOLDS:
        folds = np.unique(np.linspace(0, n - 1, MAX_LOO_FOLDS)
                          .astype(np.int64))
    nf = int(folds.size)
    diag["folds"] = nf
    with np.errstate(divide="ignore", invalid="ignore"):
        Rat = np.where(aR > 0,
                       cR / np.maximum(LR[:, None] * aR, 1e-300), np.nan)
    R = np.full((nf, B), np.nan, dtype=np.float64)
    for fi in range(nf):
        r = int(folds[fi])
        msk = np.ones(n, dtype=bool)
        msk[r] = False
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            q_r = np.nanmedian(Rat[msk], axis=0)
        q_r = np.where(np.isfinite(q_r) & (q_r > 0), q_r, q)
        mu_r = LR[r] * q_r * aR[r]
        den_r = np.maximum(mu_r, p) + p
        okr = aR[r] > 0
        with np.errstate(divide="ignore", invalid="ignore"):
            relr = VST_SCALE * (_vst(cR[r] + p) - _vst(den_r)) / LN2
        relr = np.where(okr & np.isfinite(relr), relr, np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mrow = np.nanmedian(relr)
        R[fi] = relr - mrow if np.isfinite(mrow) else relr
    del Rat
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        o = np.nanmedian(R, axis=0)
        qq = np.nanquantile(np.abs(R), NULL_Q, axis=0)
    del R
    o = np.where(np.isfinite(o), o, 0.0)
    qq = np.where(np.isfinite(qq) & (qq > 0), qq, np.nan)

    off_arm = np.zeros(B, dtype=np.float64)
    sig_null = np.full(B, np.nan, dtype=np.float64)
    arm_bands = []
    for aidx in arms:
        aidx = np.asarray(aidx, dtype=np.int64)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            off_arm[aidx] = np.median(o[aidx])
        vals = qq[aidx]
        vals = vals[np.isfinite(vals)]
        s_arm = float(np.median(vals)) if vals.size else np.nan
        sig_null[aidx] = s_arm
        arm_bands.append(s_arm)
    fin = [b for b in arm_bands if np.isfinite(b)]
    gdef = float(np.median(fin)) if fin else DEFAULT_BAND
    band = np.where(np.isfinite(sig_null), sig_null, gdef)
    diag["defaulted_genes"] = int(np.sum(~np.isfinite(sig_null)))
    band = np.clip(band, LOO_BAND_MIN, LOO_BAND_MAX)
    lam_null = np.clip(LOO_LAM_FRAC * band, 0.0, LOO_LAM_CAP)
    sig_floor = LOO_SIG_BLEND * band
    off = np.where(np.isfinite(qq) | (o != 0.0), 0.5 * (o + off_arm),
                   off_arm)
    diag["offset_median"] = float(np.median(off))
    diag["band_median"] = float(np.median(band))
    diag["lam_median"] = float(np.median(lam_null))
    return off, band, lam_null, sig_floor, diag


def _smooth_profile(rel, call, sig_eff, groups, half, tau, protect=None):
    """Variance-adaptive per-chromosome smoothing pass (bin columns).

    Unchanged parent definition; the window is half=1 BIN (3-bin window
    over the canonical per-chromosome bin order). `tau` may be a scalar
    or a per-ROW array (the H&E morphology mechanism supplies per-row
    prior scales; a scalar reproduces the parent behavior exactly).
    Entries flagged in `protect` are exempt from the run-mean shrinkage
    (symmetric in sign)."""
    tau_arr = np.asarray(tau, dtype=np.float64).ravel()
    if tau_arr.size == rel.shape[0] and np.ndim(tau) > 0:
        t2_rows = tau_arr ** 2
    else:
        tv = float(tau_arr[0]) if tau_arr.size == 1 else float(SMOOTH_TAU)
        t2_rows = None
        t2_scalar = tv * tv
    wsum = 0.0
    ksum = []
    for _, idx in groups.items():
        idx = np.asarray(idx, dtype=np.int64)
        sub = rel[:, idx]
        ok = call[:, idx]
        vals = np.where(ok, sub, 0.0)
        cs = np.cumsum(vals, dtype=np.float64, axis=1)
        cs = np.concatenate([np.zeros((cs.shape[0], 1)), cs], axis=1)
        cnt = np.cumsum(ok.astype(np.float64), axis=1)
        cnt = np.concatenate([np.zeros((cnt.shape[0], 1)), cnt], axis=1)
        n = sub.shape[1]
        ar = np.arange(n)
        lo = np.maximum(0, ar - half)
        hi = np.minimum(n, ar + half + 1)
        s = cs[:, hi] - cs[:, lo]
        k = cnt[:, hi] - cnt[:, lo]
        with np.errstate(divide="ignore", invalid="ignore"):
            m = np.where(k > 0, s / np.where(k > 0, k, 1.0), np.nan)
        s2 = sig_eff[:, idx].astype(np.float64) ** 2
        if t2_rows is not None:
            w = t2_rows[:, None] / (t2_rows[:, None] + s2)
        else:
            w = t2_scalar / (t2_scalar + s2)
        if protect is not None:
            w = np.maximum(w, protect[:, idx].astype(np.float64))
        sm = w * sub + (1.0 - w) * np.where(np.isfinite(m), m, sub)
        rel[:, idx] = sm
        wsum += float(w[ok].sum()) if ok.any() else 0.0
        ksum.append(k[ok] if ok.any() else np.empty(0))
        del sub, ok, vals, cs, cnt, s, k, m, s2, w, sm
    kk = np.concatenate(ksum) if ksum else np.empty(0)
    return rel, wsum, kk


def _depth_shrink(rel, call, sig_pois, groups, tau=DEPTH_TAU, cap=DEPTH_CAP,
                  steep_gamma=DEPTH_STEEP_GAMMA,
                  steep_cap_max=DEPTH_STEEP_CAP_MAX):
    """Depth-dependent shrinkage toward the arm median (parent round-016
    mechanism, unchanged definition, bin columns / bin arms).

    w = max( tau^2/(tau^2 + ((1+GAMMA*ramp)*s)^2),
             1 - (CAP + (CAP_MAX-CAP)*ramp) )
    with the parent ramp on the row mean of sig_pois over callable
    entries (effective-depth proxy)."""
    t2 = float(tau) * float(tau)
    floor = 1.0 - float(cap)
    S = rel.shape[0]
    nrow = np.zeros(S, dtype=np.float64)
    for r0 in range(0, S, ROW_CHUNK):
        r1 = min(r0 + ROW_CHUNK, S)
        c = call[r0:r1]
        sblk = sig_pois[r0:r1]
        d = c.sum(axis=1)
        num = np.where(c, sblk, 0.0).sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            nrow[r0:r1] = np.where(d > 0, num / np.maximum(d, 1.0), 0.0)
        del c, sblk, d, num
    pos = nrow[np.isfinite(nrow) & (nrow > 0)]
    ramp = np.zeros(S, dtype=np.float64)
    q50 = float(np.median(pos)) if pos.size else 0.0
    if pos.size >= 8:
        q50 = float(np.quantile(pos, 0.50))
        q75 = float(np.quantile(pos, 0.75))
        spread = q75 - q50
        if spread > 1e-12:
            ramp = np.clip((nrow - q50) / spread, 0.0, 1.0)
    alpha = 1.0 + float(steep_gamma) * ramp
    cap_row = float(cap) + (float(steep_cap_max) - float(cap)) * ramp
    floor_row = 1.0 - cap_row
    sel = ramp > 0.0

    tot = 0
    wsum = 0.0
    pulled = 0
    sel_wsum = 0.0
    sel_cnt = 0
    dw_sum = np.zeros(S, dtype=np.float64)
    dw_cnt = np.zeros(S, dtype=np.int64)
    dw_row = np.zeros(S, dtype=bool)
    for aidx in _arm_index_lists(groups):
        aidx = np.asarray(aidx, dtype=np.int64)
        for r0 in range(0, S, ROW_CHUNK):
            r1 = min(r0 + ROW_CHUNK, S)
            sub = rel[r0:r1, aidx]
            ok = call[r0:r1, aidx]
            vals = np.where(ok, sub, np.nan)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                med = np.nanmedian(vals, axis=1)
            has = np.isfinite(med)
            sig = sig_pois[r0:r1, aidx].astype(np.float64) \
                * alpha[r0:r1, None]
            s2 = sig * sig
            w = np.maximum(t2 / (t2 + s2), floor_row[r0:r1, None])
            s2p = sig_pois[r0:r1, aidx].astype(np.float64) ** 2
            wp = np.maximum(t2 / (t2 + s2p), floor)
            m = np.where(has, med, 0.0)[:, None]
            new = w * sub + (1.0 - w) * np.where(has[:, None], m, sub)
            rel[r0:r1, aidx] = np.where(ok, new, sub)
            if ok.any():
                tot += int(ok.sum())
                wsum += float(w[ok].sum())
                pulled += int((w[ok] < 1.0 - 1e-12).sum())
                dw = np.abs(w - wp) * ok
                dw_row[r0:r1] |= (dw > 1e-3).any(axis=1)
                dw_sum[r0:r1] += dw.sum(axis=1)
                dw_cnt[r0:r1] += ok.sum(axis=1)
                selm = sel[r0:r1]
                if selm.any():
                    sel_wsum += float(w[ok & selm[:, None]].sum())
                    sel_cnt += int((ok & selm[:, None]).sum())
            del sub, ok, vals, med, has, sig, s2, w, s2p, wp, m, new, dw

    below = nrow > q50
    with np.errstate(divide="ignore", invalid="ignore"):
        per_row = np.where(dw_cnt > 0, dw_sum / np.maximum(dw_cnt, 1), 0.0)
    mean_below = float(per_row[below & (dw_cnt > 0)].mean()) \
        if np.any(below & (dw_cnt > 0)) else 0.0
    mean_above = float(per_row[~below & (dw_cnt > 0)].mean()) \
        if np.any(~below & (dw_cnt > 0)) else 0.0
    diag = {"entries": tot, "mean_own_weight": (wsum / tot) if tot else 1.0,
            "entries_pulled": pulled,
            "rows_total": int(S),
            "rows_selected": int(sel.sum()),
            "rows_weight_changed_gt_1e-3": int(dw_row.sum()),
            "mean_dw_below_median_depth": mean_below,
            "mean_dw_above_median_depth": mean_above,
            "ramp_mean_selected": float(ramp[sel].mean()) if sel.any() else 0.0,
            "cap_mean_selected": float(cap_row[sel].mean()) if sel.any() else float(cap),
            "sel_mean_own_weight": (sel_wsum / sel_cnt) if sel_cnt else 1.0,
            "sel_entries": int(sel_cnt)}
    return rel, diag


def estimate_relative_cna(counts, reference_mask, count_mask, gene_to_bin,
                          bin_ids, bin_chromosomes, bin_starts, bin_ends,
                          image_rgb=None, image_coordinates=None,
                          image_available=False, image_mask=None):
    counts = np.asarray(counts)
    if counts.ndim != 2:
        raise ValueError("counts must be 2-D")
    if not np.all(np.isfinite(counts)) or np.any(counts < 0) \
            or np.any(counts != np.floor(counts)):
        raise ValueError(
            "counts must be finite, non-negative integer-valued counts")
    counts = counts.astype(np.float64, copy=False)
    S, G = counts.shape
    reference_mask = _as_bool_mask(reference_mask, "reference_mask").ravel()
    if reference_mask.size != S:
        raise ValueError("reference_mask must have one entry per spot")
    if count_mask.shape != counts.shape:
        raise ValueError("count_mask shape must equal counts shape")
    count_mask = _as_bool_mask(count_mask, "count_mask")

    g2b = np.asarray(gene_to_bin).ravel()
    try:
        g2b = g2b.astype(np.int64)
    except Exception:
        raise ValueError("gene_to_bin must be an integer gene->bin index")
    try:
        B = int(np.asarray(bin_ids).ravel().size)
    except Exception:
        raise ValueError("bin_ids must be a readable bin axis")
    if B <= 0:
        raise ValueError("bin axis must be non-empty")
    if g2b.size != G:
        raise ValueError("gene_to_bin must have one entry per gene")
    if g2b.size and (g2b.min() < 0 or g2b.max() >= B):
        raise ValueError("gene_to_bin values must be in [0, B)")

    # --- (1) bounded gene-chunk normalization + integer bin aggregation ----
    c = np.zeros((S, B), dtype=np.float64)     # assayed bin count sums
    a = np.zeros((S, B), dtype=np.int32)       # assayed member-gene counts
    for g0 in range(0, G, GENE_CHUNK):
        g1 = min(g0 + GENE_CHUNK, G)
        idx = g2b[g0:g1]
        blk = np.where(count_mask[:, g0:g1], counts[:, g0:g1], 0.0)
        # accumulate into the (B, S) views so `idx` indexes bins (axis 0)
        np.add.at(c.T, idx, blk.T)
        np.add.at(a.T, idx, count_mask[:, g0:g1].astype(np.int32).T)
        del blk
    del counts, count_mask, g2b   # no (S, G) state survives past this point

    L = c.sum(axis=1)                          # per-spot assayed depth
    zero_row = L <= 0.0
    if not np.any(L > 0):
        return (np.zeros((S, B), dtype=np.float32),
                np.zeros((S, B), dtype=np.bool_))

    groups = _bin_groups(bin_chromosomes, bin_starts, bin_ends, bin_ids, B)

    # --- H&E morphology smoothing prior (review HE_mechanism_absent) -------
    # Reads ONLY actual aligned image pixels when supplied; with no image
    # every row keeps tau = SMOOTH_TAU and predictions are byte-identical
    # to the RNA-only run.
    heH, heE, he_ok = _he_stain_features(image_rgb, image_coordinates,
                                         image_available, image_mask, S)
    he_tau, he_diag = _he_morphology_tau(heH, heE, he_ok, ~zero_row)
    del heH, heE, he_ok
    if he_diag["selected"] > 0:
        print("[candidate] H&E morphology prior: valid_spots="
              f"{he_diag['valid']} used={he_diag['selected']} "
              f"atypicality_z(min/med/max)={he_diag['statistic_min']:.3f}/"
              f"{he_diag['statistic_median']:.3f}/"
              f"{he_diag['statistic_max']:.3f} "
              f"tau_median={he_diag['tau_median']:.4f} "
              f"rows_with_changed_tau={he_diag['changed']}",
              file=sys.stderr)
        print('[bioalgo-diagnostic] {"stage":"intervention",'
              '"mechanism_id":2,'
              f'"selected":{he_diag["selected"]},'
              f'"eligible":{he_diag["eligible"]},'
              f'"changed":{he_diag["changed"]},'
              f'"statistic_min":{he_diag["statistic_min"]:.5f},'
              f'"statistic_median":{he_diag["statistic_median"]:.5f},'
              f'"statistic_max":{he_diag["statistic_max"]:.5f},'
              '"threshold":0.0,'
              f'"mean_absolute_change":'
              f'{abs(he_diag["tau_median"] - float(SMOOTH_TAU)):.5f}}}',
              file=sys.stderr)
    else:
        print("[candidate] H&E morphology prior: disabled "
              "(no usable aligned image patches)", file=sys.stderr)

    # --- (3) baseline: median-of-ratios q_b with size factors s_i ----------
    ref_idx = np.where(reference_mask & ~zero_row)[0]
    inferred = ref_idx.size == 0
    if inferred:
        base_rows = np.where(~zero_row)[0]
        q, s_base, bdiag = _mor_baseline(c, a, L, base_rows,
                                         mad_reweight=False)
    else:
        q, s_base, bdiag = _mor_baseline(c, a, L, ref_idx,
                                         mad_reweight=True)
    usable = q > 0
    if not np.any(usable):
        return (np.zeros((S, B), dtype=np.float32),
                np.zeros((S, B), dtype=np.bool_))

    # --- (2) expected bin count, pseudocount, VST bin statistic -----------
    mu = L[:, None] * q[None, :] * a           # (S, B) expected bin count
    call = (a > 0) & (~zero_row)[:, None]      # assayed bins in live rows
    mu_pos = mu[call & (mu > 0)]
    if mu_pos.size == 0:
        return (np.zeros((S, B), dtype=np.float32),
                np.zeros((S, B), dtype=np.bool_))
    p_bin = float(np.median(mu_pos)) * PSEUDO_FRAC + 1e-6
    del mu_pos

    # SINGLE denominator rule (review R2): den = max(mu, p_bin) + p_bin.
    # For mu >= p_bin this is the parent's mu + p form; for mu == 0
    # (q_b == 0 bins) it is the fallback 2*p_bin.
    rel = np.zeros((S, B), dtype=np.float64)
    den = np.empty((S, B), dtype=np.float64)
    for r0 in range(0, S, ROW_CHUNK):
        r1 = min(r0 + ROW_CHUNK, S)
        d = np.maximum(mu[r0:r1], p_bin) + p_bin
        with np.errstate(divide="ignore", invalid="ignore"):
            blk = VST_SCALE * (_vst(c[r0:r1] + p_bin) - _vst(d)) / LN2
        rel[r0:r1] = np.where(np.isfinite(blk), blk, 0.0)
        den[r0:r1] = d
        del d, blk

    # --- (5) bin noise model ----------------------------------------------
    nref = int(ref_idx.size)
    if nref >= 3:
        rr = np.where(call[ref_idx], rel[ref_idx], np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(rr, axis=0)
            mad = np.nanmedian(np.abs(rr - med[None, :]), axis=0)
        sig_ref = 1.4826 * mad
        sig_ref = np.where(np.isfinite(sig_ref) & (sig_ref > 0.02),
                           sig_ref, DEFAULT_SIGMA_REF)
        del rr, med, mad
    else:
        sig_ref = np.full(B, DEFAULT_SIGMA_REF, dtype=np.float64)

    var_num = c + DISP * c * c                 # plug-in NB (count units)
    with np.errstate(divide="ignore", invalid="ignore"):
        sig_pois = VST_SCALE * np.sqrt(np.maximum(var_num, 0.0)) \
            * _vst_deriv(den) / LN2
    sig_pois = np.where(np.isfinite(sig_pois) & (sig_pois > 0),
                        sig_pois, 0.0)
    del var_num

    # --- (10) per-spot unbounded median recentering (bin axis) ------------
    masked = np.where(call, rel, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        spot_med = np.nanmedian(masked, axis=1)
    spot_med = np.where(np.isfinite(spot_med), spot_med, 0.0)
    del masked
    fin = spot_med[np.isfinite(spot_med)]
    if fin.size:
        med_fin = float(np.median(fin))
        print("[candidate] pre-centering per-spot median: "
              f"n={int(fin.size)} median={med_fin:+.4f} "
              f"mean={float(fin.mean()):+.4f} "
              f"mad={1.4826 * float(np.median(np.abs(fin - med_fin))):.4f} "
              f"min={float(fin.min()):+.4f} max={float(fin.max()):+.4f} "
              f"frac_abs_gt_0.25="
              f"{float(np.mean(np.abs(fin) > 0.25)):.4f}",
              file=sys.stderr)
    del fin
    rel = rel - spot_med[:, None]

    # --- (7) LOO null calibration on bins ----------------------------------
    if nref:
        cR = c[ref_idx]
        aR = a[ref_idx]
        LR = L[ref_idx]
    else:
        cR = np.zeros((0, B), dtype=np.float64)
        aR = np.zeros((0, B), dtype=np.int32)
        LR = np.zeros(0, dtype=np.float64)
    arms = _arm_index_lists(groups)
    off, band, lam_null, sig_floor, ldiag = _loo_null_calibration_bins(
        cR, aR, LR, q, p_bin, arms)
    del cR, aR, LR
    rel = rel - off[None, :]
    sig_eff = np.sqrt(
        np.maximum(sig_ref[None, :], sig_floor[None, :]) ** 2
        + sig_pois ** 2)
    print("[candidate] LOO null calibration: folds="
          f"{ldiag.get('folds', 0)} arms={ldiag.get('arms', 0)} "
          f"offset_median={ldiag.get('offset_median', 0.0):+.5f} "
          f"band_median={ldiag.get('band_median', 0.0):.4f} "
          f"lam_median={ldiag.get('lam_median', 0.0):.4f} "
          f"defaulted_genes={ldiag.get('defaulted_genes', 0)}"
          + (f" ({ldiag['reason']})" if "reason" in ldiag else ""),
          file=sys.stderr)
    print('[bioalgo-diagnostic] {"stage":"null_calibration",'
          f'"folds":{ldiag.get("folds", 0)},'
          f'"arms":{ldiag.get("arms", 0)},'
          f'"offset_median":{ldiag.get("offset_median", 0.0):.5f},'
          f'"band_median":{ldiag.get("band_median", 0.0):.5f},'
          f'"lambda_median":{ldiag.get("lam_median", 0.0):.5f},'
          f'"defaulted_genes":{ldiag.get("defaulted_genes", 0)}}}',
          file=sys.stderr)

    # --- baseline diagnostics (review R7: actually emitted) ----------------
    s_med = float(bdiag.get("s_median", 1.0))
    sf = np.asarray(s_base, dtype=np.float64)
    sf = sf[np.isfinite(sf) & (sf > 0)]
    s_mad = (1.4826 * float(np.median(np.abs(sf - np.median(sf))))
             if sf.size else 0.0)
    n_base_rows = int(bdiag.get("rows", 0))
    print("[candidate] median-of-ratios bin baseline: mode="
          f"{'inferred' if inferred else 'supplied'} rows={n_base_rows} "
          f"bins_with_q>0={int(usable.sum())}/{B} iters={BASE_ITERS} "
          f"mad_reweight={not inferred}", file=sys.stderr)
    # mechanism_id 4 = median-of-ratios bin baseline. median/mad report the
    # per-row size factors s_i (unitless ratios c/mu); genes = bins with
    # q_b > 0; zero_genes = bins with q_b == 0 (fallback-denominator bins).
    print('[bioalgo-diagnostic] {"stage":"baseline","mechanism_id":4,'
          f'"reference_count":{n_base_rows},'
          f'"genes":{int(usable.sum())},'
          f'"median":{s_med:.5f},"mad":{s_mad:.5f},'
          f'"zero_genes":{int(B - usable.sum())}}}', file=sys.stderr)
    elig_rows = int(np.sum(~zero_row))
    print('[bioalgo-diagnostic] {"stage":"branch_coverage",'
          '"mechanism_id":4,'
          f'"selected":{n_base_rows},"eligible":{elig_rows}}}',
          file=sys.stderr)

    # q_b == 0 fallback coverage (review R7). changed = entries whose value
    # differs from the no-fallback (mu + p) form; for mu == 0 the two
    # denominator forms differ by the constant VST term
    # VST_SCALE*(_vst(p)-_vst(2p))/LN2, so mean_absolute_change is that
    # constant whenever any fallback entry fired (0.0 otherwise).
    fb = call & (mu <= 0.0)
    n_fb = int(fb.sum())
    n_call = int(call.sum())
    fb_const = abs(VST_SCALE * (_vst(p_bin) - _vst(2.0 * p_bin)) / LN2)
    if n_fb:
        afb = np.abs(rel[fb])
        st_min = float(afb.min())
        st_med = float(np.median(afb))
        st_max = float(afb.max())
        del afb
    else:
        st_min = st_med = st_max = 0.0
    print("[candidate] q_b==0 fallback: entries="
          f"{n_fb}/{n_call} p_bin={p_bin:.6g}", file=sys.stderr)
    print('[bioalgo-diagnostic] {"stage":"intervention","mechanism_id":5,'
          f'"selected":{n_fb},"eligible":{n_call},"changed":{n_fb},'
          f'"statistic_min":{st_min:.5f},'
          f'"statistic_median":{st_med:.5f},'
          f'"statistic_max":{st_max:.5f},"threshold":0.0,'
          f'"mean_absolute_change":'
          f'{(fb_const if n_fb else 0.0):.5f}}}', file=sys.stderr)

    # --- (8) depth-anchored absolute-count sampling noise ------------------
    dpos = L[L > 0]
    scale = float(np.median(dpos)) if dpos.size else 0.0
    del dpos
    low_row = (L > 0) & (L < scale)
    depth_ratio = np.where(L > 0, L / scale, 0.0)
    sod = np.where(L > 0, scale / np.where(L > 0, L, 1.0), 0.0)
    anc = {"entries": 0, "raised": 0,
           "ratio_low_sum": 0.0, "ratio_low_n": 0,
           "ratio_high_sum": 0.0, "ratio_high_n": 0}
    with np.errstate(divide="ignore", invalid="ignore"):
        for r0 in range(0, S, ABS_CHUNK):
            r1 = min(r0 + ABS_CHUNK, S)
            mub = mu[r0:r1]
            A = mub * depth_ratio[r0:r1, None]
            var_abs = (sod[r0:r1] ** 2)[:, None] * A * (1.0 + DISP * A)
            sa = VST_SCALE * np.sqrt(np.maximum(var_abs, 0.0)) \
                * _vst_deriv(den[r0:r1]) / LN2
            sa = np.where(np.isfinite(sa) & (sa > 0), sa, 0.0)
            del A, var_abs, mub
            blk = sig_pois[r0:r1]
            m = call[r0:r1] & (blk > 0)
            if m.any():
                anc["entries"] += int(m.sum())
                anc["raised"] += int((m & (sa > blk)).sum())
                rr = np.where(blk > 0,
                              np.maximum(blk, sa)
                              / np.where(blk > 0, blk, 1.0), 1.0)
                lo = m & low_row[r0:r1, None]
                hi = m & ~low_row[r0:r1, None]
                anc["ratio_low_sum"] += float(rr[lo].sum())
                anc["ratio_low_n"] += int(lo.sum())
                anc["ratio_high_sum"] += float(rr[hi].sum())
                anc["ratio_high_n"] += int(hi.sum())
                del rr, lo, hi
            np.maximum(blk, sa, out=blk)
            del blk, sa, m
    rlo = (anc["ratio_low_sum"] / anc["ratio_low_n"]) \
        if anc["ratio_low_n"] else 1.0
    rhi = (anc["ratio_high_sum"] / anc["ratio_high_n"]) \
        if anc["ratio_high_n"] else 1.0
    print("[candidate] depth-anchored noise (sig_pois_eff): callable="
          f"{anc['entries']} raised={anc['raised']} "
          f"mean_eff/orig_below_median_depth={rlo:.4f} "
          f"mean_eff/orig_above_median_depth={rhi:.4f} "
          f"(A=mu*depth/scale, NB var converted by (scale/depth)^2, "
          f"Z_GATE={Z_GATE})", file=sys.stderr)
    del low_row, depth_ratio, sod

    # --- depth shrinkage toward the bin-arm median --------------------------
    rel, ddiag = _depth_shrink(rel, call, sig_pois, groups)
    print("[candidate] depth shrinkage: callable_entries="
          f"{ddiag['entries']} mean_own_weight="
          f"{ddiag['mean_own_weight']:.4f} entries_pulled="
          f"{ddiag['entries_pulled']} (tau={DEPTH_TAU}, cap={DEPTH_CAP})",
          file=sys.stderr)
    print('[bioalgo-diagnostic] {"stage":"shrinkage","mechanism_id":0,'
          f'"entries":{ddiag["entries"]},'
          f'"entries_pulled":{ddiag["entries_pulled"]},'
          f'"mean_own_weight":{ddiag["mean_own_weight"]:.5f},'
          f'"tau":{DEPTH_TAU},"cap":{DEPTH_CAP}}}', file=sys.stderr)
    print("[candidate] depth-steepening: rows_selected="
          f"{ddiag['rows_selected']}/{ddiag['rows_total']} "
          f"rows_weight_changed_gt_1e-3={ddiag['rows_weight_changed_gt_1e-3']}"
          f" mean_dw_below_median_depth="
          f"{ddiag['mean_dw_below_median_depth']:.5f} "
          f"mean_dw_above_median_depth="
          f"{ddiag['mean_dw_above_median_depth']:.5f} "
          f"(gamma={DEPTH_STEEP_GAMMA}, cap_max={DEPTH_STEEP_CAP_MAX})",
          file=sys.stderr)
    print('[bioalgo-diagnostic] {"stage":"branch_coverage",'
          '"mechanism_id":0,'
          f'"selected":{ddiag["rows_selected"]},'
          f'"eligible":{ddiag["rows_total"]},'
          f'"reference_depth":{ddiag["ramp_mean_selected"]:.5f},'
          f'"depth_fraction":'
          f'{(ddiag["rows_selected"] / ddiag["rows_total"]) if ddiag["rows_total"] else 0.0:.5f}'
          '}', file=sys.stderr)
    print('[bioalgo-diagnostic] {"stage":"branch_applied",'
          '"mechanism_id":0,'
          f'"selected":{ddiag["rows_selected"]},'
          f'"entries":{ddiag["sel_entries"]},'
          f'"mean_own_weight":{ddiag["sel_mean_own_weight"]:.5f},'
          f'"scale_mean":{ddiag["cap_mean_selected"]:.5f},'
          f'"scale_min":{min(float(DEPTH_CAP), ddiag["cap_mean_selected"]):.5f}'
          '}', file=sys.stderr)

    # (_gene_covariate_adjust is REMOVED per the migration map: no bin-native
    # analogue after integer aggregation; its cleaning role is subsumed by
    # the MAD-reweighted median-of-ratios baseline.)

    # --- smoothing with the noise-standardized band-protection gate --------
    if band is not None:
        protect = np.zeros((S, B), dtype=bool)
        t2s = float(SMOOTH_TAU) * float(SMOOTH_TAU)
        n_elig = 0
        n_kept = 0
        dw_sum = 0.0
        dw_n = 0
        zmin = zmed = zmax = 0.0
        z_parts = []
        with np.errstate(divide="ignore", invalid="ignore"):
            for r0 in range(0, S, ABS_CHUNK):
                r1 = min(r0 + ABS_CHUNK, S)
                ab = np.abs(rel[r0:r1])
                old = call[r0:r1] & (ab > band[None, :])
                z = ab / np.maximum(sig_pois[r0:r1], 1e-12)
                new = old & (z > Z_GATE)
                protect[r0:r1] = new
                flip = old & ~new
                if old.any():
                    if sum(zp.size for zp in z_parts) < 2000000:
                        z_parts.append(z[old])
                    n_elig += int(old.sum())
                    n_kept += int(new.sum())
                    if flip.any():
                        s2 = sig_eff[r0:r1].astype(np.float64) ** 2
                        w = t2s / (t2s + s2)
                        dw_sum += float((1.0 - w[flip]).sum())
                        dw_n += int(flip.sum())
                        del s2, w
                del ab, old, z, new, flip
        if z_parts:
            za = np.concatenate(z_parts)
            zmin = float(np.min(za))
            zmed = float(np.median(za))
            zmax = float(np.max(za))
            del za
        del z_parts
        mac = (dw_sum / dw_n) if dw_n else 0.0
        print("[candidate] protection gate: band_passing="
              f"{n_elig} still_protected={n_kept} protection_removed="
              f"{n_elig - n_kept} z(|rel|/sig_pois_eff) min/med/max="
              f"{zmin:.3f}/{zmed:.3f}/{zmax:.3f} "
              f"mean_own_weight_drop_removed={mac:.4f} (Z_GATE={Z_GATE})",
              file=sys.stderr)
        print('[bioalgo-diagnostic] {"stage":"intervention",'
              '"mechanism_id":1,'
              f'"selected":{n_kept},"eligible":{n_elig},'
              f'"changed":{n_elig - n_kept},'
              f'"statistic_min":{zmin:.5f},'
              f'"statistic_median":{zmed:.5f},'
              f'"statistic_max":{zmax:.5f},'
              f'"threshold":{float(Z_GATE)},'
              f'"mean_absolute_change":{mac:.5f}}}', file=sys.stderr)
    else:
        protect = None

    # per-ROW prior scale from actual H&E morphology when available;
    # scalar SMOOTH_TAU (RNA-only / no valid patches) reproduces the
    # parent behavior exactly.
    smooth_tau = he_tau if he_diag["selected"] > 0 else SMOOTH_TAU
    rel, wsum, kk = _smooth_profile(rel, call, sig_eff, groups,
                                     SMOOTH_HALF, smooth_tau, protect)
    del sig_eff
    if kk.size:
        print("[candidate] smoothing: callable_entries="
              f"{int(kk.size)} mean_weight_on_own_value="
              f"{wsum / kk.size:.4f} median_callable_neighbors="
              f"{float(np.median(kk)):.1f} (half={SMOOTH_HALF} bins, "
              f"tau={SMOOTH_TAU})", file=sys.stderr)
        print('[bioalgo-diagnostic] {"stage":"smoothing",'
              f'"entries":{int(kk.size)},'
              f'"mean_own_weight":{wsum / kk.size:.5f},'
              f'"median_neighbors":{float(np.median(kk)):.5f},'
              f'"half_window":{int(SMOOTH_HALF)},'
              f'"tau":{float(SMOOTH_TAU)}}}', file=sys.stderr)

    # --- capped soft-threshold shrinkage ------------------------------------
    lam = np.clip(LAMBDA_FACTOR * sig_pois, 0.0, LAMBDA_CAP)
    del sig_pois
    rel = np.sign(rel) * np.maximum(np.abs(rel) - lam, 0.0)
    del lam

    # --- null-band soft threshold (inside band only, sign-symmetric) -------
    if band is not None:
        ab = np.abs(rel)
        inb = ab < band[None, :]
        l = np.minimum(lam_null[None, :], ab)
        rel = np.where(inb, np.sign(rel) * (ab - l), rel)
        del ab, inb, l

    # --- information gate + null shrinkage (parent round-025, on bins) -----
    band_g = np.asarray(band, dtype=np.float64) \
        if band is not None else np.full(B, DEFAULT_BAND, dtype=np.float64)
    if nref:
        if nref > MAX_LOO_FOLDS:
            grows = np.unique(np.linspace(0, nref - 1,
                                          MAX_LOO_FOLDS).astype(np.int64))
        else:
            grows = np.arange(nref, dtype=np.int64)
        gref = ref_idx[grows]
        mref = call[gref] & (mu[gref] > 0)
        vals = mu[gref][mref]
        D_REF = float(np.median(vals)) if vals.size else 0.0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            d_rq = np.nanquantile(np.where(mref, mu[gref], np.nan),
                                  GATE_DEPTH_Q, axis=0)
        del gref, mref, vals
    else:
        D_REF = 0.0
        d_rq = np.full(B, np.nan)
    if not (D_REF > 0):
        D_REF = p_bin

    gated = 0
    if np.any(np.isfinite(d_rq) & (np.nan_to_num(d_rq) > 0)):
        fl = np.where(np.isfinite(d_rq) & (d_rq > 0),
                      GATE_FLOOR_FRAC * np.nan_to_num(d_rq, nan=0.0,
                                                       posinf=0.0),
                      np.inf)
        below = call & ((mu + p_bin) < fl[None, :])
        n_below = int(below.sum())
        max_gate = int(np.floor(GATE_MAX_FRAC * float(call.sum())))
        if n_below > max_gate and n_below > 0:
            if groups:
                canon = np.concatenate([np.asarray(i, dtype=np.int64)
                                        for _, i in groups.items()])
            else:
                canon = np.arange(B, dtype=np.int64)
            canon_rank = np.empty(B, dtype=np.int64)
            canon_rank[canon] = np.arange(B)
            bi = np.where(below)
            dv = mu[bi]
            order = np.lexsort((canon_rank[bi[1]], dv))
            selx = order[:max(0, max_gate)]
            new_below = np.zeros_like(below)
            new_below[bi[0][selx], bi[1][selx]] = True
            below = new_below
            n_below = int(below.sum())
        call = call & ~below
        gated = n_below
    del d_rq

    w_mean = 1.0
    if D_REF > 0:
        t2 = float(NSHRINK_TAU) * float(NSHRINK_TAU)
        wsum2 = 0.0
        wcnt = 0
        for r0 in range(0, S, ROW_CHUNK):
            r1 = min(r0 + ROW_CHUNK, S)
            with np.errstate(divide="ignore", invalid="ignore"):
                d = mu[r0:r1] + p_bin
                ratio = D_REF / np.where(d > 0, d, 1.0)
                ratio = np.where(d > 0, np.clip(ratio, 1.0,
                                                NSHRINK_RATIO_CAP),
                                 NSHRINK_RATIO_CAP)
                s2 = (band_g[None, :] ** 2) * ratio
                w = t2 / (t2 + s2)
            m = call[r0:r1]
            rel[r0:r1] = np.where(m, w * rel[r0:r1], rel[r0:r1])
            if m.any():
                wsum2 += float(w[m].sum())
                wcnt += int(m.sum())
            del d, ratio, s2, w, m
        w_mean = (wsum2 / wcnt) if wcnt else 1.0
    del mu, den
    print("[candidate] gate+shrink: gated_entries="
          f"{gated} (cap {GATE_MAX_FRAC:.0%} of callable, floor="
          f"{GATE_FLOOR_FRAC} x q{GATE_DEPTH_Q} ref expected depth) "
          f"null-shrink mean_weight_on_own_value={w_mean:.4f} "
          f"(tau={NSHRINK_TAU}, D_REF={D_REF:.4g})", file=sys.stderr)

    call = call & np.isfinite(rel)
    rel = np.where(call, np.clip(rel, -8.0, 8.0), 0.0)
    return rel.astype(np.float32), call


def _write_abstention(path, shape):
    """Write the valid all-False abstention npz (shapes equal to `shape`)."""
    np.savez_compressed(
        path,
        relative_cna=np.zeros(shape, dtype=np.float32),
        callable_mask=np.zeros(shape, dtype=np.bool_))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args(argv)
    d = np.load(args.input, allow_pickle=False)
    for k in ("counts", "reference_mask", "count_mask", "gene_to_bin",
              "bin_ids"):
        if k not in d.files:
            print(f"missing {k}", file=sys.stderr)
            return 2
    try:
        counts = np.asarray(d["counts"])
    except Exception as ex:
        print(f"input rejected: counts unreadable under allow_pickle=False: "
              f"{ex}", file=sys.stderr)
        return 2
    if counts.ndim != 2:
        print("counts must be 2-D", file=sys.stderr)
        return 2

    def _abstain_and_fail(msg):
        print(msg, file=sys.stderr)
        try:
            B = int(np.asarray(d["bin_ids"]).ravel().size)
            _write_abstention(args.output, (counts.shape[0], B))
            print(f"wrote abstention {args.output}: callable 0/"
                  f"{counts.shape[0] * B}", file=sys.stderr)
        except Exception:
            try:
                _write_abstention(args.output, counts.shape)
            except Exception as wex:
                print(f"could not write abstention output: {wex}",
                      file=sys.stderr)
        return 2

    try:
        cm = np.asarray(d["count_mask"])
    except Exception as ex:
        return _abstain_and_fail(
            f"input rejected: count_mask unreadable under "
            f"allow_pickle=False: {ex}")
    if cm.shape != counts.shape:
        return _abstain_and_fail(
            "input rejected: count_mask shape must equal counts shape")
    try:
        gene_to_bin = np.asarray(d["gene_to_bin"])
        bin_ids = np.asarray(d["bin_ids"])
        bin_chroms = d["bin_chromosomes"] \
            if "bin_chromosomes" in d.files else None
        bin_starts = d["bin_starts"] if "bin_starts" in d.files else None
        bin_ends = d["bin_ends"] if "bin_ends" in d.files else None
        reference_mask = d["reference_mask"]
        img_avail = False
        image_rgb = None
        image_coords = None
        image_mask = None
        if "image_available" in d.files:
            try:
                img_avail = bool(np.asarray(d["image_available"]).ravel()[0])
            except Exception:
                img_avail = False
        if img_avail:
            try:
                image_rgb = np.asarray(d["image_rgb"])
                image_coords = np.asarray(d["image_coordinates"],
                                          dtype=np.float64)
            except Exception:
                image_rgb = None
                image_coords = None
            if image_rgb is None or image_rgb.ndim != 3 \
                    or image_rgb.shape[0] < 1:
                img_avail = False
                image_rgb = None
                image_coords = None
            if "image_mask" in d.files:
                try:
                    image_mask = np.asarray(d["image_mask"])
                except Exception:
                    image_mask = None
        rel, call = estimate_relative_cna(
            counts, reference_mask, cm, gene_to_bin,
            bin_ids, bin_chroms, bin_starts, bin_ends,
            image_rgb=image_rgb, image_coordinates=image_coords,
            image_available=img_avail, image_mask=image_mask)
    except (ValueError, TypeError) as ex:
        return _abstain_and_fail(f"input rejected: {ex}")
    if rel.shape != call.shape or rel.shape[0] != counts.shape[0]:
        return _abstain_and_fail(
            "internal error: output shapes do not match the bin axis")
    if not np.all(np.isfinite(rel)):
        return _abstain_and_fail(
            "internal error: non-finite relative_cna entries")
    payload = {"relative_cna": rel.astype(np.float32),
               "callable_mask": call.astype(bool)}
    np.savez_compressed(args.output, **payload)
    print(f"wrote {args.output}: callable {int(call.sum())}/{call.size}",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
