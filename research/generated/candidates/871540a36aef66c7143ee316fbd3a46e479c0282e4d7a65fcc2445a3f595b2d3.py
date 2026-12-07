#!/usr/bin/env python3
'''Bin-native relative RNA CNA and conditional subclone event-history inference.

Standalone interface: candidate.py --input observations.npz --output predictions.npz
No evaluator, truth, annotation, network, training data, or filename-derived input.
'''
import argparse
import hashlib
import json
import math
from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_banded
from scipy.spatial import cKDTree
from scipy.special import expit, logsumexp


BIN_FLOAT = np.float32
ROW_TILE = 256
GENE_TILE = 512
BIN_TILE = 2048
SOLVE_BLOCK = 32768
TIE_SCAN = 4096
SMOOTH_LAMBDA = 2.0
SPATIAL_FRACTION = 0.25
LN2 = math.log(2.0)


def diagnostic(stage, mechanism_id, **fields):
    record = {'stage': stage, 'mechanism_id': int(mechanism_id)}
    for key, value in fields.items():
        if isinstance(value, (int, np.integer)):
            record[key] = int(value)
        else:
            value = float(value)
            if not math.isfinite(value):
                raise ValueError('Nonfinite aggregate diagnostic')
            record[key] = value
    print('[bioalgo-diagnostic] ' + json.dumps(record, sort_keys=True, allow_nan=False), flush=True)


def intervention(mechanism_id, eligible, selected, changed, absolute_sum=None, **fields):
    if not (0 <= changed <= selected <= eligible):
        raise ValueError('Invalid intervention accounting')
    if absolute_sum is not None and eligible > 0:
        fields['mean_absolute_change'] = float(absolute_sum) / int(eligible)
    diagnostic('intervention', mechanism_id, eligible=eligible, selected=selected,
               changed=changed, **fields)


def opaque_key(value):
    if isinstance(value, (bytes, np.bytes_)):
        return bytes(value)
    if isinstance(value, (str, np.str_)):
        return str(value).encode('utf-8', 'surrogatepass')
    return str(value.item() if isinstance(value, np.generic) else value).encode('utf-8')


def axis(archive, name, length, kind=None):
    if name not in archive.files:
        raise ValueError('Missing required array: ' + name)
    value = archive[name]
    if value.shape != (length,):
        raise ValueError('Invalid axis: ' + name)
    if kind == 'bool' and value.dtype != np.dtype(bool):
        raise ValueError('Expected boolean axis: ' + name)
    if kind == 'integer' and value.dtype.kind not in 'iu':
        raise ValueError('Expected integer axis: ' + name)
    if kind == 'numeric':
        if value.dtype.kind not in 'iuf' or not np.all(np.isfinite(value)):
            raise ValueError('Expected finite numeric axis: ' + name)
    return value


@dataclass
class Layout:
    G: int
    B: int
    order: np.ndarray
    chrom_bins: list
    gene_order: np.ndarray
    offsets: np.ndarray


@dataclass(frozen=True)
class Calibration:
    reference_mask: np.ndarray
    q: np.ndarray
    n_ref: np.ndarray
    tau2: np.ndarray
    x: np.ndarray
    V: np.ndarray
    Aref: np.ndarray


def load_core(archive):
    counts = archive['counts']
    mask = archive['count_mask']
    if counts.ndim != 2 or counts.dtype.kind not in 'iu':
        raise ValueError('counts must be a two-dimensional integer array')
    if mask.shape != counts.shape or mask.dtype != np.dtype(bool):
        raise ValueError('count_mask must be boolean, True meaning assayed')
    S, G = counts.shape
    gids = axis(archive, 'gene_ids', G)
    spot_ids = axis(archive, 'spot_ids', S)
    section_ids = axis(archive, 'section_ids', S)
    starts = axis(archive, 'starts', G, 'numeric')
    ends = axis(archive, 'ends', G, 'numeric')
    chromosomes = axis(archive, 'chromosomes', G)
    if np.any(ends < starts):
        raise ValueError('Reversed gene interval')
    bin_ids = archive['bin_ids']
    if bin_ids.ndim != 1:
        raise ValueError('Invalid bin_ids axis')
    B = len(bin_ids)
    bstarts = axis(archive, 'bin_starts', B, 'numeric')
    bends = axis(archive, 'bin_ends', B, 'numeric')
    bchrom_raw = axis(archive, 'bin_chromosomes', B)
    sizes = axis(archive, 'bin_gene_counts', B, 'integer')
    mapping = axis(archive, 'gene_to_bin', G, 'integer')
    if np.any(bends < bstarts):
        raise ValueError('Reversed bin interval')
    if (G == 0) != (B == 0):
        raise ValueError('Empty gene and bin axes must agree')
    if G and (np.any(mapping < 0) or np.any(mapping >= B)):
        raise ValueError('Invalid immutable gene_to_bin membership')
    mapping = mapping.astype(np.int64, copy=False)
    actual = np.bincount(mapping, minlength=B)
    if not np.array_equal(actual, sizes) or np.any(actual < 1) or np.any(actual > 25):
        raise ValueError('Host bins must retain their one to 25 member genes')
    gkey = [opaque_key(v) for v in gids]
    bid = [opaque_key(v) for v in bin_ids]
    gchrom = [opaque_key(v) for v in chromosomes]
    bchrom = [opaque_key(v) for v in bchrom_raw]
    if len(set(gkey)) != G or len(set(bid)) != B:
        raise ValueError('Gene IDs and bin IDs must be unique on their respective axes')
    if any(gchrom[g] != bchrom[int(mapping[g])] for g in range(G)):
        raise ValueError('A supplied bin crosses chromosome identities')
    bin_order = np.asarray(sorted(range(B), key=lambda b: (bchrom[b], bstarts[b].item(), bends[b].item(), bid[b])), dtype=np.int64)
    bin_rank = np.empty(B, dtype=np.int64)
    bin_rank[bin_order] = np.arange(B, dtype=np.int64)
    gene_order = np.asarray(sorted(range(G), key=lambda g: (int(bin_rank[mapping[g]]), starts[g].item(), ends[g].item(), gkey[g])), dtype=np.int64)
    offsets = np.empty(B + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(actual[bin_order], out=offsets[1:])
    chrom_bins = []
    lo = 0
    while lo < B:
        hi = lo + 1
        while hi < B and bchrom[int(bin_order[hi])] == bchrom[int(bin_order[lo])]:
            hi += 1
        chrom_bins.append(bin_order[lo:hi])
        lo = hi
    spot_keys = [opaque_key(v) for v in spot_ids]
    row_order = np.asarray(sorted(range(S), key=lambda s: (spot_keys[s], s)), dtype=np.int64)
    row_rank = np.empty(S, dtype=np.int64)
    row_rank[row_order] = np.arange(S, dtype=np.int64)
    section_keys = [opaque_key(v) for v in section_ids]
    section_lookup = {key: i for i, key in enumerate(sorted(set(section_keys)))}
    sections = np.asarray([section_lookup[key] for key in section_keys], dtype=np.int64)
    if 'reference_mask' in archive.files:
        references = axis(archive, 'reference_mask', S, 'bool')
    else:
        references = np.zeros(S, dtype=bool)
    layout = Layout(G, B, bin_order, chrom_bins, gene_order, offsets)
    return counts, mask, layout, spot_keys, row_order, row_rank, sections, references


def gene_bin_tiles(layout):
    for first in range(0, layout.B, 32):
        last = min(layout.B, first + 32)
        g0, g1 = int(layout.offsets[first]), int(layout.offsets[last])
        yield (layout.order[first:last], layout.gene_order[g0:g1],
               layout.offsets[first:last] - g0)


def aggregate_bins(counts, mask, layout):
    S = counts.shape[0]
    Y = np.zeros((S, layout.B), dtype=np.float64)
    A = np.zeros((S, layout.B), dtype=np.uint8)
    for bins, genes, offsets in gene_bin_tiles(layout):
        for lo in range(0, S, ROW_TILE):
            hi = min(S, lo + ROW_TILE)
            observed = mask[lo:hi, genes]
            values = counts[lo:hi, genes].astype(np.float64)
            values[~observed] = 0.0
            if np.any(values < 0):
                raise ValueError('Observed counts must be nonnegative')
            Y[lo:hi, bins] = np.add.reduceat(values, offsets, axis=1, dtype=np.float64)
            A[lo:hi, bins] = np.add.reduceat(observed, offsets, axis=1, dtype=np.uint16).astype(np.uint8)
    D = np.sum(Y, axis=1, dtype=np.float64)
    assayed = np.sum(A, axis=1, dtype=np.int64)
    positive = D > 0
    d = np.zeros(S, dtype=np.float64)
    np.divide(D, assayed, out=d, where=positive)
    C = A > 0
    C &= positive[:, None]
    return Y, A, D, d, positive, C


def fit_reference(counts, mask, d, selection, row_order, layout, fallback=None):
    q = np.ones(layout.G, dtype=np.float64) if fallback is None else fallback.copy()
    support = np.zeros(layout.G, dtype=np.int64)
    rows = row_order[selection[row_order] & (d[row_order] > 0)]
    if not len(rows):
        return q, support
    L = min(5, max(1, len(rows) // 3))
    for lo in range(0, layout.G, GENE_TILE):
        genes = layout.gene_order[lo:lo + GENE_TILE]
        rates = np.full((L, len(genes)), np.nan, dtype=np.float64)
        total_support = np.zeros(len(genes), dtype=np.int64)
        for j in range(L):
            group = rows[j::L]
            sum_n = np.zeros(len(genes), dtype=np.float64)
            sum_d = np.zeros(len(genes), dtype=np.float64)
            number = np.zeros(len(genes), dtype=np.int64)
            for r0 in range(0, len(group), ROW_TILE):
                rr = group[r0:r0 + ROW_TILE]
                observed = mask[np.ix_(rr, genes)]
                values = counts[np.ix_(rr, genes)].astype(np.float64)
                values[~observed] = 0.0
                sum_n += np.sum(values, axis=0, dtype=np.float64)
                sum_d += np.sum(observed * d[rr, None], axis=0, dtype=np.float64)
                number += np.sum(observed, axis=0, dtype=np.int64)
            good = number > 0
            rates[j, good] = (sum_n[good] + 0.5) / (sum_d[good] + 0.5)
            total_support += number
        good = total_support > 0
        if np.any(good):
            q[genes[good]] = np.nanmedian(rates[:, good], axis=0)
        support[genes] = total_support
    if np.any(~np.isfinite(q)) or np.any(q <= 0):
        raise FloatingPointError('Nonpositive reference abundance')
    return q, support


def make_observations(Y, D, C, mask, q, layout, n_ref=None):
    S, B = Y.shape
    Q = np.zeros((S, B), dtype=np.float64)
    Aref = None if n_ref is None else np.zeros((S, B), dtype=np.uint8)
    for bins, genes, offsets in gene_bin_tiles(layout):
        for lo in range(0, S, ROW_TILE):
            hi = min(S, lo + ROW_TILE)
            observed = mask[lo:hi, genes]
            values = observed * q[genes][None, :]
            Q[lo:hi, bins] = np.add.reduceat(values, offsets, axis=1, dtype=np.float64)
            if Aref is not None:
                supported = observed & (n_ref[genes][None, :] >= 3)
                Aref[lo:hi, bins] = np.add.reduceat(supported, offsets, axis=1, dtype=np.uint16).astype(np.uint8)
    total_q = np.sum(Q, axis=1, dtype=np.float64)
    positive = D > 0
    if np.any(positive & ((total_q <= 0) | ~np.isfinite(total_q))):
        raise FloatingPointError('Invalid positive-depth exposure')
    scale = np.zeros(S, dtype=np.float64)
    np.divide(D, total_q, out=scale, where=positive)
    x = np.full((S, B), np.nan, dtype=BIN_FLOAT)
    variance = np.full((S, B), np.nan, dtype=BIN_FLOAT)
    for r0 in range(0, S, ROW_TILE):
        r1 = min(S, r0 + ROW_TILE)
        for b0 in range(0, B, BIN_TILE):
            b1 = min(B, b0 + BIN_TILE)
            expectation = Q[r0:r1, b0:b1]
            expectation *= scale[r0:r1, None]
            obs = Y[r0:r1, b0:b1] + 0.5
            exp = expectation + 0.5
            called = C[r0:r1, b0:b1]
            ratio = np.log2(obs / exp)
            var = (1.0 / obs + 1.0 / exp) / (LN2 * LN2)
            ratio[~called] = np.nan
            var[~called] = np.nan
            x[r0:r1, b0:b1] = ratio
            variance[r0:r1, b0:b1] = var
    del Q
    return x, variance, Aref


def add_noise_in_place(V, tau2):
    S, B = V.shape
    for r0 in range(0, S, ROW_TILE):
        r1 = min(S, r0 + ROW_TILE)
        for b0 in range(0, B, BIN_TILE):
            b1 = min(B, b0 + BIN_TILE)
            V[r0:r1, b0:b1] = V[r0:r1, b0:b1].astype(np.float64) + tau2[b0:b1]


def weights(V, eligible):
    result = np.minimum(100.0, 1.0 / (np.asarray(V, dtype=np.float64) + 0.0025))
    result[~eligible] = 0.0
    return result


def _band_for_block(row, bins, run_lo, run_hi, lo, hi, x, V):
    ext_lo = max(run_lo, lo - 1)
    ext_hi = min(run_hi, hi + 1)
    idx = bins[ext_lo:ext_hi]
    xx = x[row, idx].astype(np.float64)
    ww = np.minimum(100.0, 1.0 / (V[row, idx].astype(np.float64) + 0.0025))
    edges = np.sqrt(ww[:-1] * ww[1:]) / (1.0 + ((xx[:-1] - xx[1:]) / 0.35) ** 2)
    start = lo - ext_lo
    n = hi - lo
    diagonal = ww[start:start + n].copy()
    rhs = diagonal * xx[start:start + n]
    ab = np.zeros((3, n), dtype=np.float64)
    internal = SMOOTH_LAMBDA * edges[start:start + n - 1]
    if n > 1:
        diagonal[:-1] += internal
        diagonal[1:] += internal
        ab[0, 1:] = -internal
        ab[2, :-1] = -internal
    left = SMOOTH_LAMBDA * edges[start - 1] if start > 0 else 0.0
    right = SMOOTH_LAMBDA * edges[start + n - 1] if start + n < len(xx) else 0.0
    diagonal[0] += left
    diagonal[-1] += right
    ab[1] = diagonal
    return ab, rhs, -right


def _solve_callable_run(row, bins, lo, hi, x, V, z):
    '''Exact float64 tridiagonal solve; large runs use scalar Schur complements.'''
    if hi - lo == 1 or SMOOTH_LAMBDA == 0:
        z[row, bins[lo:hi]] = x[row, bins[lo:hi]]
        return
    if hi - lo <= SOLVE_BLOCK:
        ab, rhs, _ = _band_for_block(row, bins, lo, hi, lo, hi, x, V)
        answer = solve_banded((1, 1), ab, rhs, overwrite_ab=True, overwrite_b=True, check_finite=False)
        z[row, bins[lo:hi]] = answer
        return
    records = []
    carry_diagonal = 0.0
    carry_rhs = 0.0
    for start in range(lo, hi, SOLVE_BLOCK):
        stop = min(hi, start + SOLVE_BLOCK)
        records.append((start, stop, carry_diagonal, carry_rhs))
        ab, rhs, right = _band_for_block(row, bins, lo, hi, start, stop, x, V)
        ab[1, 0] -= carry_diagonal
        rhs[0] -= carry_rhs
        if stop < hi:
            two_rhs = np.zeros((stop - start, 2), dtype=np.float64, order='F')
            two_rhs[:, 0] = rhs
            two_rhs[-1, 1] = 1.0
            solved = solve_banded((1, 1), ab, two_rhs, overwrite_ab=True, overwrite_b=True, check_finite=False)
            carry_diagonal = right * right * float(solved[-1, 1])
            carry_rhs = right * float(solved[-1, 0])
        else:
            solved = solve_banded((1, 1), ab, rhs, overwrite_ab=True, overwrite_b=True, check_finite=False)
            z[row, bins[start:stop]] = solved
            next_first = float(solved[0])
    for start, stop, delta_diag, delta_rhs in reversed(records[:-1]):
        ab, rhs, right = _band_for_block(row, bins, lo, hi, start, stop, x, V)
        ab[1, 0] -= delta_diag
        rhs[0] -= delta_rhs
        rhs[-1] -= right * next_first
        solved = solve_banded((1, 1), ab, rhs, overwrite_ab=True, overwrite_b=True, check_finite=False)
        z[row, bins[start:stop]] = solved
        next_first = float(solved[0])


def chromosome_smooth(x, V, C, layout, report=False):
    z = np.full(x.shape, np.nan, dtype=BIN_FLOAT)
    selected = 0
    for row in range(x.shape[0]):
        for bins in layout.chrom_bins:
            called = C[row, bins]
            if not np.any(called):
                continue
            if np.all(called):
                runs = ((0, len(bins)),)
            else:
                padded = np.empty(len(bins) + 2, dtype=bool)
                padded[0] = False
                padded[-1] = False
                padded[1:-1] = called
                bounds = np.flatnonzero(padded[1:] != padded[:-1])
                runs = bounds.reshape(-1, 2)
            for lo, hi in runs:
                lo, hi = int(lo), int(hi)
                _solve_callable_run(row, bins, lo, hi, x, V, z)
                if hi - lo > 1 and SMOOTH_LAMBDA > 0:
                    selected += hi - lo
    if report:
        eligible = int(np.count_nonzero(C))
        changed = 0
        absolute_sum = 0.0
        for row in range(x.shape[0]):
            for b0 in range(0, layout.B, BIN_TILE):
                b1 = min(layout.B, b0 + BIN_TILE)
                cm = C[row, b0:b1]
                after = z[row, b0:b1][cm].astype(np.float64)
                before = x[row, b0:b1][cm].astype(np.float64)
                if not np.all(np.isfinite(after)):
                    raise FloatingPointError('Nonfinite callable smoother result')
                changed += int(np.count_nonzero(after != before))
                absolute_sum += float(np.sum(np.abs(after - before), dtype=np.float64))
        intervention(1, eligible, selected, changed, absolute_sum)
    return z


def has_three_run(values, supported, layout, inclusive=False):
    for bins in layout.chrom_bins:
        if len(bins) < 3:
            continue
        for lo in range(0, len(bins), BIN_TILE):
            idx = bins[lo:min(len(bins), lo + BIN_TILE + 2)]
            if len(idx) < 3:
                continue
            vv = values[idx]
            cc = supported[idx]
            if inclusive:
                positive = cc & (vv >= 0.25)
                negative = cc & (vv <= -0.25)
            else:
                positive = cc & (vv > 0.25)
                negative = cc & (vv < -0.25)
            if np.any(positive[:-2] & positive[1:-1] & positive[2:]):
                return True
            if np.any(negative[:-2] & negative[1:-1] & negative[2:]):
                return True
    return False


def burdens(z, C, ncall):
    S, B = z.shape
    H = np.full(S, np.nan, dtype=np.float64)
    F = np.full(S, np.nan, dtype=np.float64)
    for row in range(S):
        if ncall[row] == 0:
            continue
        squared = 0.0
        altered = 0
        for b0 in range(0, B, BIN_TILE):
            b1 = min(B, b0 + BIN_TILE)
            vals = z[row, b0:b1][C[row, b0:b1]].astype(np.float64)
            squared += float(np.sum(vals * vals, dtype=np.float64))
            altered += int(np.count_nonzero(np.abs(vals) > 0.25))
        H[row] = math.sqrt(squared / int(ncall[row]))
        F[row] = altered / int(ncall[row])
    return H, F


def estimate_tau(x, count_variance, C, R):
    B = x.shape[1]
    tau2 = np.full(B, 0.25 ** 2, dtype=np.float64)
    refs = np.flatnonzero(R)
    if len(refs) < 3:
        return tau2
    width = max(1, min(128, 262144 // len(refs)))
    for lo in range(0, B, width):
        bins = np.arange(lo, min(B, lo + width))
        called = C[np.ix_(refs, bins)]
        good = np.sum(called, axis=0, dtype=np.int64) >= 3
        if not np.any(good):
            continue
        bins = bins[good]
        called = called[:, good]
        values = x[np.ix_(refs, bins)].astype(np.float64)
        variances = count_variance[np.ix_(refs, bins)].astype(np.float64)
        values[~called] = np.nan
        variances[~called] = np.nan
        med = np.nanmedian(values, axis=0)
        mad = np.nanmedian(np.abs(values - med), axis=0)
        median_variance = np.nanmedian(variances, axis=0)
        tau2[bins] = np.maximum(0.05 ** 2, (1.4826 * mad) ** 2 - median_variance)
    return tau2


def select_and_calibrate(counts, mask, Y, D, d, positive, C, supplied, row_order, layout, ncall):
    '''The only reference selection and calibration entry point for both branches.'''
    virtual, _ = fit_reference(counts, mask, d, positive, row_order, layout)
    original_supplied = bool(np.any(supplied))
    R0 = supplied & positive
    if original_supplied:
        preliminary, _ = fit_reference(counts, mask, d, R0, row_order, layout, virtual)
    else:
        preliminary = virtual
    pre_x, pre_V, _ = make_observations(Y, D, C, mask, preliminary, layout)
    add_noise_in_place(pre_V, np.full(layout.B, 0.25 ** 2, dtype=np.float64))
    pre_z = chromosome_smooth(pre_x, pre_V, C, layout, report=False)
    H, F = burdens(pre_z, C, ncall)
    if original_supplied:
        R = R0.copy()
        if np.count_nonzero(R0) >= 3:
            h0 = H[R0]
            med = float(np.median(h0))
            mad = float(np.median(np.abs(h0 - med)))
            threshold = max(0.25, med + 3.0 * 1.4826 * mad)
            R[R0 & (F > 0.10) & (H > threshold)] = False
    else:
        required = min(layout.B, max(3, (layout.B + 1) // 2))
        eligible = (ncall >= required) & (ncall > 0)
        low = eligible & (H <= 0.15) & (F <= 0.10)
        high = eligible & (H >= 0.30) & (F >= 0.20)
        for row in np.flatnonzero(high):
            if not has_three_run(pre_z[row], C[row], layout):
                high[row] = False
        R = low if np.count_nonzero(low) >= 3 and np.count_nonzero(high) >= 3 else np.zeros_like(positive)
    selected = int(np.count_nonzero(R != R0))
    intervention(0, int(np.count_nonzero(positive)), selected, selected, float(selected))
    del pre_x, pre_V, pre_z, H, F, preliminary
    if np.any(R):
        q, n_ref = fit_reference(counts, mask, d, R, row_order, layout, virtual)
    else:
        q = virtual
        n_ref = np.zeros(layout.G, dtype=np.int64)
    x, V, Aref = make_observations(Y, D, C, mask, q, layout, n_ref)
    tau2 = estimate_tau(x, V, C, R)
    add_noise_in_place(V, tau2)
    median_q = float(np.median(q))
    diagnostic('baseline', 0, reference_count=int(np.count_nonzero(R)), genes=layout.G,
               median=median_q, mad=float(np.median(np.abs(q - median_q))),
               zero_genes=int(np.count_nonzero(n_ref == 0)))
    for arr in (R, q, n_ref, tau2, x, V, Aref):
        arr.setflags(write=False)
    return Calibration(R, q, n_ref, tau2, x, V, Aref)


def image_features(archive, S, sections, positive, ncall):
    features = np.full((S, 6), np.nan, dtype=np.float64)
    eligible = np.zeros(S, dtype=bool)
    if 'image_available' not in archive.files:
        return features, eligible
    available = archive['image_available']
    if available.shape != () or available.dtype != np.dtype(bool):
        raise ValueError('image_available must be a scalar boolean')
    if not bool(available):
        return features, eligible
    image = archive['image_rgb']
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.dtype(np.uint8):
        raise ValueError('image_rgb must be uint8 RGB')
    coords = archive['image_coordinates']
    imask = axis(archive, 'image_mask', S, 'bool')
    if coords.shape != (S, 2) or coords.dtype.kind not in 'iuf':
        raise ValueError('Invalid registered image coordinates')
    height, width = image.shape[:2]
    if height == 0 or width == 0:
        return features, eligible
    eligible = (imask & positive & (ncall > 0) & np.all(np.isfinite(coords), axis=1)
                & (coords[:, 0] >= 0) & (coords[:, 0] <= width - 1)
                & (coords[:, 1] >= 0) & (coords[:, 1] <= height - 1))
    for row in np.flatnonzero(eligible):
        xx = int(math.floor(float(coords[row, 0]) + 0.5))
        yy = int(math.floor(float(coords[row, 1]) + 0.5))
        patch = image[max(0, yy - 8):min(height, yy + 9),
                      max(0, xx - 8):min(width, xx + 9)].astype(np.float64)
        patch += 1.0
        patch /= 256.0
        np.log(patch, out=patch)
        patch *= -1.0
        features[row, :3] = np.mean(patch, axis=(0, 1))
        features[row, 3:] = np.std(patch, axis=(0, 1), ddof=0)
    for section in np.unique(sections[eligible]):
        rows = np.flatnonzero(eligible & (sections == section))
        values = features[rows]
        med = np.median(values, axis=0)
        mad = np.median(np.abs(values - med), axis=0)
        features[rows] = (values - med) / np.maximum(1.4826 * mad, 0.05)
    return features, eligible


def spatial_coordinates(archive, S):
    if 'spatial_valid_mask' in archive.files:
        valid = axis(archive, 'spatial_valid_mask', S, 'bool').copy()
    else:
        valid = np.ones(S, dtype=bool)
    if 'coordinates' not in archive.files:
        return None, np.zeros(S, dtype=bool)
    coords = archive['coordinates']
    if coords.shape != (S, 2) or coords.dtype.kind not in 'iuf':
        raise ValueError('Invalid spatial coordinate axis')
    valid &= np.all(np.isfinite(coords), axis=1)
    return coords, valid


def _nearest_from_indices(indices, target, points, members, row_rank, k):
    indices = np.asarray(indices, dtype=np.int64)
    indices = indices[indices != target]
    if len(indices) == 0:
        return indices, np.empty(0, dtype=np.float64)
    delta = points[indices] - points[target]
    dist = np.hypot(delta[:, 0], delta[:, 1])
    order = np.lexsort((row_rank[members[indices]], dist))[:k]
    return indices[order], dist[order]


def _bounded_exact_scan(target, points, members, row_rank, k):
    best = np.empty(0, dtype=np.int64)
    best_d = np.empty(0, dtype=np.float64)
    for lo in range(0, len(points), TIE_SCAN):
        chunk = np.arange(lo, min(len(points), lo + TIE_SCAN), dtype=np.int64)
        local, _ = _nearest_from_indices(chunk, target, points, members, row_rank, k)
        best, best_d = _nearest_from_indices(np.concatenate((best, local)), target, points, members, row_rank, k)
    return best, best_d


def exact_spatial_neighbors(coords, valid, positive, sections, R, row_rank):
    S = len(positive)
    neighbors = np.full((S, 8), -1, dtype=np.int64)
    distances = np.full((S, 8), np.nan, dtype=np.float64)
    if coords is None:
        return neighbors, distances
    usable = valid & positive
    for section in np.unique(sections[usable]):
        for reference_flag in (False, True):
            members = np.flatnonzero(usable & (sections == section) & (R == reference_flag))
            if len(members) < 2:
                continue
            members = members[np.argsort(row_rank[members], kind='stable')]
            points = coords[members].astype(np.float64)
            maximum = float(np.max(np.abs(points)))
            exponent = math.frexp(maximum)[1] if maximum else 0
            points = np.ldexp(points, -exponent)
            tree = cKDTree(points, compact_nodes=True, balanced_tree=True)
            k = min(8, len(members) - 1)
            for local, row in enumerate(members):
                query_d, query_i = tree.query(points[local], k=k + 1, eps=0, workers=1)
                query_d = np.atleast_1d(query_d)
                query_i = np.atleast_1d(query_i)
                other = query_d[query_i != local]
                if len(other) < k:
                    chosen, dist = _bounded_exact_scan(local, points, members, row_rank, k)
                else:
                    kth = float(np.partition(other, k - 1)[k - 1])
                    radius = np.nextafter(kth * (1.0 + 8.0 * np.finfo(np.float64).eps), np.inf)
                    number = int(tree.query_ball_point(points[local], radius, eps=0, return_length=True))
                    if number > TIE_SCAN:
                        chosen, dist = _bounded_exact_scan(local, points, members, row_rank, k)
                    else:
                        candidates = tree.query_ball_point(points[local], radius, eps=0)
                        chosen, dist = _nearest_from_indices(candidates, local, points, members, row_rank, k)
                        if len(chosen) < k:
                            chosen, dist = _bounded_exact_scan(local, points, members, row_rank, k)
                neighbors[row, :k] = members[chosen]
                distances[row, :k] = dist
    return neighbors, distances


def edge_discrepancy(s, t, z, V, C):
    number = 0
    total = 0.0
    for lo in range(0, z.shape[1], BIN_TILE):
        hi = min(z.shape[1], lo + BIN_TILE)
        common = C[s, lo:hi] & C[t, lo:hi]
        number += int(np.count_nonzero(common))
        if np.any(common):
            delta = z[s, lo:hi][common].astype(np.float64) - z[t, lo:hi][common].astype(np.float64)
            var = V[s, lo:hi][common].astype(np.float64) + V[t, lo:hi][common].astype(np.float64) + 0.25 ** 2
            total += float(np.sum(delta * delta / var, dtype=np.float64))
    return number, total / number if number else math.inf


def morphology_mix(z, C, calibration, ncall, neighbors, distances, features, feature_valid):
    S, B = z.shape
    output = np.full((S, B), np.nan, dtype=BIN_FLOAT)
    spatial_selected = spatial_changed = image_selected = image_changed = 0
    spatial_absolute = image_absolute = 0.0
    for row in range(S):
        if ncall[row] == 0:
            continue
        physical = neighbors[row] >= 0
        targets = neighbors[row, physical]
        dist = distances[row, physical]
        positive_d = dist[dist > 0]
        h = float(np.median(positive_d)) if len(positive_d) else 1.0
        edges = []
        for target, distance in zip(targets, dist):
            target = int(target)
            common, u = edge_discrepancy(row, target, z, calibration.V, C)
            if common < min(B, 10) or 2 * common < ncall[row] or u > 4.0:
                continue
            with np.errstate(over='ignore', under='ignore'):
                spatial = float(np.exp(-0.5 * np.square(np.float64(distance) / h)))
            base = spatial * math.exp(-0.5 * u)
            if base <= 0:
                continue
            image_edge = bool(feature_valid[row] and feature_valid[target])
            factor = 1.0
            if image_edge:
                delta = features[row] - features[target]
                factor = math.exp(-float(np.sum(delta * delta)) / 12.0)
            edges.append((target, base, base * factor, image_edge))
        for lo in range(0, B, BIN_TILE):
            hi = min(B, lo + BIN_TILE)
            cm = C[row, lo:hi]
            own = z[row, lo:hi].astype(np.float64)
            base_num = np.zeros(hi - lo, dtype=np.float64)
            base_den = np.zeros(hi - lo, dtype=np.float64)
            gated_num = np.zeros(hi - lo, dtype=np.float64)
            gated_den = np.zeros(hi - lo, dtype=np.float64)
            image_bins = np.zeros(hi - lo, dtype=bool)
            for target, base, gated, image_edge in edges:
                observed = C[target, lo:hi]
                vals = np.where(observed, z[target, lo:hi], 0.0).astype(np.float64)
                base_num += base * vals
                base_den += base * observed
                if gated > 0:
                    gated_num += gated * vals
                    gated_den += gated * observed
                if image_edge:
                    image_bins |= observed
            mixed = own.copy()
            ungated = own.copy()
            selected = cm & (gated_den > 0)
            baseline_selected = cm & (base_den > 0)
            mixed[selected] = (1.0 - SPATIAL_FRACTION) * own[selected] + SPATIAL_FRACTION * gated_num[selected] / gated_den[selected]
            ungated[baseline_selected] = (1.0 - SPATIAL_FRACTION) * own[baseline_selected] + SPATIAL_FRACTION * base_num[baseline_selected] / base_den[baseline_selected]
            after = mixed.astype(BIN_FLOAT)
            noimage = ungated.astype(BIN_FLOAT)
            output[row, lo:hi] = after
            spatial_selected += int(np.count_nonzero(selected))
            spatial_changed += int(np.count_nonzero(cm & (after != z[row, lo:hi])))
            image_selected += int(np.count_nonzero(cm & image_bins))
            image_changed += int(np.count_nonzero(cm & (after != noimage)))
            spatial_absolute += float(np.sum(np.abs(after[cm].astype(np.float64) - own[cm]), dtype=np.float64))
            image_absolute += float(np.sum(np.abs(after[cm].astype(np.float64) - noimage[cm].astype(np.float64)), dtype=np.float64))
    eligible = int(np.count_nonzero(C))
    intervention(3, eligible, spatial_selected, spatial_changed, spatial_absolute)
    intervention(2, eligible, image_selected, image_changed, image_absolute)
    return output


@dataclass
class CloneContext:
    values: np.ndarray
    C: np.ndarray
    V: np.ndarray
    ncall: np.ndarray
    weight_sums: np.ndarray
    row_rank: np.ndarray
    layout: Layout


def row_weight_sums(V, C):
    S, B = V.shape
    result = np.zeros(S, dtype=np.float64)
    for r0 in range(0, S, 64):
        r1 = min(S, r0 + 64)
        for b0 in range(0, B, BIN_TILE):
            b1 = min(B, b0 + BIN_TILE)
            result[r0:r1] += np.sum(weights(V[r0:r1, b0:b1], C[r0:r1, b0:b1]), axis=1, dtype=np.float64)
    return result


def _prototype(ctx, rows):
    rows = rows[np.argsort(ctx.row_rank[rows], kind='stable')]
    B = ctx.layout.B
    numerator = np.zeros(B, dtype=np.float64)
    denominator = np.zeros(B, dtype=np.float64)
    for r0 in range(0, len(rows), 64):
        rr = rows[r0:r0 + 64]
        for lo in range(0, B, BIN_TILE):
            bins = np.arange(lo, min(B, lo + BIN_TILE))
            called = ctx.C[np.ix_(rr, bins)]
            alpha = weights(ctx.V[np.ix_(rr, bins)], called)
            alpha /= ctx.weight_sums[rr, None]
            values = ctx.values[np.ix_(rr, bins)].astype(np.float64)
            values[~called] = 0.0
            numerator[bins] += np.sum(alpha * values, axis=0, dtype=np.float64)
            denominator[bins] += np.sum(alpha, axis=0, dtype=np.float64)
    result = np.full(B, np.nan, dtype=np.float64)
    np.divide(numerator, denominator, out=result, where=denominator > 0)
    return result


def _row_loss(ctx, row, prototype):
    total = 0.0
    denominator = 0.0
    number = 0
    for lo in range(0, ctx.layout.B, BIN_TILE):
        hi = min(ctx.layout.B, lo + BIN_TILE)
        common = ctx.C[row, lo:hi] & np.isfinite(prototype[lo:hi])
        number += int(np.count_nonzero(common))
        if np.any(common):
            w = np.minimum(100.0, 1.0 / (ctx.V[row, lo:hi][common].astype(np.float64) + 0.0025))
            delta = ctx.values[row, lo:hi][common].astype(np.float64) - prototype[lo:hi][common]
            total += float(np.sum(w * delta * delta, dtype=np.float64))
            denominator += float(np.sum(w, dtype=np.float64))
    if number < min(ctx.layout.B, 10) or 2 * number < ctx.ncall[row] or denominator <= 0:
        return math.inf
    return total / denominator


def _losses(ctx, rows, prototypes):
    result = np.empty((len(rows), len(prototypes)), dtype=np.float64)
    for i, row in enumerate(rows):
        for j, prototype in enumerate(prototypes):
            result[i, j] = _row_loss(ctx, int(row), prototype)
    return result


def _new_group(rows, prototype):
    return {'rows': rows, 'prototype': prototype, 'evaluated': False, 'proposal': None}


def _propose_split(ctx, group):
    rows = group['rows']
    if len(rows) < 6:
        return None
    parent_loss = _losses(ctx, rows, [group['prototype']])[:, 0]
    if not np.all(np.isfinite(parent_loss)):
        return None
    parent_cost = float(np.sum(parent_loss, dtype=np.float64))
    first = int(rows[int(np.argmax(parent_loss))])
    seed_loss = _losses(ctx, rows, [ctx.values[first].astype(np.float64)])[:, 0]
    candidates = np.isfinite(seed_loss) & (rows != first)
    if not np.any(candidates):
        return None
    second = int(rows[int(np.argmax(np.where(candidates, seed_loss, -np.inf)))])
    seeds = sorted((first, second), key=lambda r: int(ctx.row_rank[r]))
    centers = [ctx.values[r].astype(np.float64) for r in seeds]
    child_rows = None
    for _ in range(10):
        loss = _losses(ctx, rows, centers)
        if np.any(~np.any(np.isfinite(loss), axis=1)):
            return None
        assignment = np.argmin(loss, axis=1)
        child_rows = [rows[assignment == j] for j in range(2)]
        if any(len(child) == 0 for child in child_rows):
            return None
        child_rows.sort(key=lambda child: int(ctx.row_rank[child[0]]))
        centers = [_prototype(ctx, child) for child in child_rows]
    if any(len(child) < 3 for child in child_rows):
        return None
    child_cost = 0.0
    for child, center in zip(child_rows, centers):
        loss = _losses(ctx, child, [center])[:, 0]
        if not np.all(np.isfinite(loss)):
            return None
        child_cost += float(np.sum(loss, dtype=np.float64))
    gain = parent_cost - child_cost
    if gain / (parent_cost + 1e-12) < 0.20:
        return None
    common = np.isfinite(centers[0]) & np.isfinite(centers[1])
    number = int(np.count_nonzero(common))
    if number == 0:
        return None
    difference = np.zeros(ctx.layout.B, dtype=np.float64)
    difference[common] = centers[0][common] - centers[1][common]
    separation = math.sqrt(float(np.mean(difference[common] ** 2)))
    if separation < 0.20 or np.count_nonzero(np.abs(difference[common]) >= 0.25) < 0.10 * number:
        return None
    if not has_three_run(difference, common, ctx.layout, inclusive=True):
        return None
    children = [_new_group(child, center) for child, center in zip(child_rows, centers)]
    return gain, children


def _mixture_reject(ctx, row, first, second):
    number = 0
    total_weight = 0.0
    pure_sums = np.zeros(2, dtype=np.float64)
    mixture_sums = np.zeros(7, dtype=np.float64)
    grid = np.arange(2, 9, dtype=np.float64) / 10.0
    for lo in range(0, ctx.layout.B, BIN_TILE):
        hi = min(ctx.layout.B, lo + BIN_TILE)
        common = ctx.C[row, lo:hi] & np.isfinite(first[lo:hi]) & np.isfinite(second[lo:hi])
        number += int(np.count_nonzero(common))
        if not np.any(common):
            continue
        observed = ctx.values[row, lo:hi][common].astype(np.float64)
        mu1 = first[lo:hi][common]
        mu2 = second[lo:hi][common]
        w = np.minimum(100.0, 1.0 / (ctx.V[row, lo:hi][common].astype(np.float64) + 0.0025))
        total_weight += float(np.sum(w, dtype=np.float64))
        pure_sums[0] += np.sum(w * (observed - mu1) ** 2, dtype=np.float64)
        pure_sums[1] += np.sum(w * (observed - mu2) ** 2, dtype=np.float64)
        for j, t in enumerate(grid):
            mixture = np.logaddexp(math.log1p(-float(t)) + LN2 * mu1,
                                   math.log(float(t)) + LN2 * mu2) / LN2
            mixture_sums[j] += np.sum(w * (observed - mixture) ** 2, dtype=np.float64)
    if number < min(ctx.layout.B, 10) or 2 * number < ctx.ncall[row] or total_weight <= 0:
        return False
    pure_error = min(pure_sums) / total_weight
    mixture_error = float(np.min(mixture_sums)) / total_weight
    return pure_error > 0.01 ** 2 and mixture_error <= 0.75 * pure_error


def altered_fraction_pass(values, supported):
    number = int(np.count_nonzero(supported))
    if number == 0:
        return False
    altered = 0
    for lo in range(0, len(values), BIN_TILE):
        hi = min(len(values), lo + BIN_TILE)
        altered += int(np.count_nonzero(supported[lo:hi] & (np.abs(values[lo:hi]) > 0.25)))
    return altered >= 0.10 * number


def infer_clones(relative, C, calibration, ncall, layout, spot_keys, row_rank):
    S, B = relative.shape
    labels = np.full(S, -1, dtype=np.int32)
    eligible_rows = (~calibration.reference_mask) & (ncall > 0)
    required = min(B, max(10, (B + 1) // 2))
    tumor = []
    for row in np.flatnonzero(eligible_rows & (ncall >= required)):
        if altered_fraction_pass(relative[row], C[row]) and has_three_run(relative[row], C[row], layout):
            tumor.append(int(row))
    tumor = np.asarray(tumor, dtype=np.int64)
    if len(tumor) < 3:
        intervention(4, int(np.count_nonzero(eligible_rows)), len(tumor), 0)
        return labels, 0
    hashed = sorted(tumor.tolist(), key=lambda r: (hashlib.sha256(spot_keys[r]).digest(), r))[:512]
    training = np.asarray(sorted(hashed, key=lambda r: int(row_rank[r])), dtype=np.int64)
    ctx = CloneContext(relative, C, calibration.V, ncall,
                       row_weight_sums(calibration.V, C), row_rank, layout)
    groups = [_new_group(training, _prototype(ctx, training))]
    while len(groups) < 12:
        for group in groups:
            if not group['evaluated']:
                group['proposal'] = _propose_split(ctx, group)
                group['evaluated'] = True
        eligible = [group for group in groups if group['proposal'] is not None]
        if not eligible:
            break
        best = min(eligible, key=lambda group: (-group['proposal'][0], int(row_rank[group['rows'][0]])))
        position = next(i for i, group in enumerate(groups) if group is best)
        children = best['proposal'][1]
        groups = groups[:position] + children + groups[position + 1:]
        del eligible, best, children
    groups.sort(key=lambda group: int(row_rank[group['rows'][0]]))
    prototypes = [group['prototype'] for group in groups]
    initial = np.full(S, -1, dtype=np.int32)
    for row in tumor:
        loss = _losses(ctx, np.asarray([row]), prototypes)[0]
        order = np.argsort(loss, kind='stable')
        supported = order[np.isfinite(loss[order])]
        if len(supported) == 0:
            continue
        nearest = int(supported[0])
        first_rms = math.sqrt(float(loss[nearest]))
        second_rms = math.sqrt(float(loss[supported[1]])) if len(supported) > 1 else math.inf
        if first_rms > 0.35 or second_rms - first_rms < 0.05:
            continue
        if len(supported) > 1 and _mixture_reject(ctx, int(row), prototypes[nearest], prototypes[int(supported[1])]):
            continue
        initial[row] = nearest
    surviving = []
    for group_id in range(len(groups)):
        members = np.flatnonzero(initial == group_id)
        if len(members) < 3:
            continue
        members = members[np.argsort(row_rank[members], kind='stable')]
        prototype = _prototype(ctx, members)
        supported = np.isfinite(prototype)
        if altered_fraction_pass(prototype, supported) and has_three_run(prototype, supported, layout):
            surviving.append(members)
    surviving.sort(key=lambda members: int(row_rank[members[0]]))
    for clone_id, members in enumerate(surviving):
        labels[members] = clone_id
    intervention(4, int(np.count_nonzero(eligible_rows)), len(tumor), int(np.count_nonzero(labels >= 0)))
    return labels, len(surviving)


def _history_tile(rows, bins, calibration, A, C):
    index = np.ix_(rows, bins)
    assayed = A[index]
    supported = calibration.Aref[index]
    eligible = C[index] & (assayed > 0) & (5 * supported >= 4 * assayed)
    x = calibration.x[index].astype(np.float64)
    V = calibration.V[index].astype(np.float64)
    w = weights(V, eligible)
    x[~eligible] = 0.0
    V[~eligible] = 0.0
    return eligible, x, V, w


def clone_bin_evidence(members, calibration, A, C, B):
    means = np.full(B, np.nan, dtype=np.float64)
    variances = np.full(B, np.nan, dtype=np.float64)
    for lo in range(0, B, BIN_TILE):
        bins = np.arange(lo, min(B, lo + BIN_TILE))
        n = len(bins)
        number = np.zeros(n, dtype=np.int64)
        sw = np.zeros(n, dtype=np.float64)
        sw2 = np.zeros(n, dtype=np.float64)
        sx = np.zeros(n, dtype=np.float64)
        sv = np.zeros(n, dtype=np.float64)
        for r0 in range(0, len(members), 64):
            rows = members[r0:r0 + 64]
            eligible, x, V, w = _history_tile(rows, bins, calibration, A, C)
            number += np.sum(eligible, axis=0, dtype=np.int64)
            sw += np.sum(w, axis=0, dtype=np.float64)
            sw2 += np.sum(w * w, axis=0, dtype=np.float64)
            sx += np.sum(w * x, axis=0, dtype=np.float64)
            sv += np.sum(w * V, axis=0, dtype=np.float64)
        good = number >= 3
        if not np.any(good):
            continue
        mean = np.zeros(n, dtype=np.float64)
        np.divide(sx, sw, out=mean, where=sw > 0)
        scatter = np.zeros(n, dtype=np.float64)
        for r0 in range(0, len(members), 64):
            rows = members[r0:r0 + 64]
            _, x, _, w = _history_tile(rows, bins, calibration, A, C)
            scatter += np.sum(w * (x - mean[None, :]) ** 2, axis=0, dtype=np.float64)
        effective = sw[good] ** 2 / sw2[good]
        variance = ((scatter[good] / sw[good] + sv[good] / sw[good])
                    / np.minimum(effective, 20.0) + calibration.tau2[bins[good]])
        means[bins[good]] = mean[good]
        variances[bins[good]] = np.maximum(0.05 ** 2, variance)
    return means, variances


def history_blocks(means, variances, layout):
    length = max(1, (layout.B + 127) // 128)
    chromosomes = []
    observed_count = 0
    for bins in layout.chrom_bins:
        blocks = (len(bins) + length - 1) // length
        y = np.full(blocks, np.nan, dtype=np.float64)
        s2 = np.full(blocks, np.nan, dtype=np.float64)
        for i, lo in enumerate(range(0, len(bins), length)):
            idx = bins[lo:lo + length]
            idx = idx[np.isfinite(means[idx]) & np.isfinite(variances[idx])]
            if len(idx) == 0:
                continue
            a = 1.0 / variances[idx]
            total = float(np.sum(a, dtype=np.float64))
            value = float(np.sum(a * means[idx], dtype=np.float64)) / total
            y[i] = value
            s2[i] = max(0.05 ** 2, 1.0 / total + float(np.sum(a * (means[idx] - value) ** 2, dtype=np.float64)) / total)
            observed_count += 1
        chromosomes.append((y, s2))
    return chromosomes, observed_count


def history_posterior(chromosomes, observed_count):
    lambdas = np.repeat(np.asarray([0.5, 1.0, 2.0]), 51)
    fractions = np.tile(np.repeat(np.asarray([0.5, 0.75, 1.0]), 17), 3)
    betas = np.tile(np.linspace(-1.0, 3.0, 17), 9)
    likelihoods = []
    best_fit = math.inf
    for W in (0, 1):
        states = [(a, d, (2 ** W) * a + d) for a in range(1, 13) for d in (-1, 0, 1)
                  if 1 <= (2 ** W) * a + d <= 12]
        costs = np.asarray([abs(a - 2) + abs(d) for a, d, _ in states], dtype=np.float64)
        endpoints = np.asarray([c for _, _, c in states], dtype=np.float64)
        log_pi = -lambdas[:, None] * costs[None, :]
        log_pi -= logsumexp(log_pi, axis=1, keepdims=True)
        pi = np.exp(log_pi)
        mu = np.log2(1.0 - fractions[:, None] + fractions[:, None] * endpoints[None, :] / 2.0) - betas[:, None]
        log_likelihood = np.zeros(153, dtype=np.float64)
        fit_cost = np.zeros(51, dtype=np.float64)
        for y, s2 in chromosomes:
            if not np.any(np.isfinite(y)):
                continue
            forward = pi.copy()
            for i in range(len(y)):
                if i > 0:
                    forward *= 0.9
                    forward += 0.1 * pi
                if not np.isfinite(y[i]):
                    forward /= np.sum(forward, axis=1, keepdims=True)
                    continue
                variance = float(s2[i]) + 0.15 ** 2
                squared = (float(y[i]) - mu) ** 2 / variance
                fit_cost += np.min(squared[:51], axis=1)
                log_emission = -0.5 * (math.log(2.0 * math.pi * variance) + squared)
                offset = np.max(log_emission, axis=1, keepdims=True)
                forward *= np.exp(log_emission - offset)
                scale = np.sum(forward, axis=1)
                log_likelihood += offset[:, 0] + np.log(scale)
                forward /= scale[:, None]
        likelihoods.append(log_likelihood.reshape(3, 3, 17))
        best_fit = min(best_fit, float(np.min(fit_cost)) / observed_count)
    log_z0 = float(logsumexp(likelihoods[0]) - math.log(153.0))
    log_z1 = float(logsumexp(likelihoods[1]) - math.log(153.0))
    log_odds = log_z1 - log_z0
    raw = float(expit(log_odds))
    if best_fit > 4.0:
        return math.nan, raw, False, best_fit
    conditional_lambda = expit(logsumexp(likelihoods[1], axis=(1, 2)) - logsumexp(likelihoods[0], axis=(1, 2)))
    conditional_fraction = expit(logsumexp(likelihoods[1], axis=(0, 2)) - logsumexp(likelihoods[0], axis=(0, 2)))
    observed_y = np.concatenate([y[np.isfinite(y)] for y, _ in chromosomes])
    observed_s2 = np.concatenate([s2[np.isfinite(y)] for y, s2 in chromosomes])
    rms_weights = 1.0 / (observed_s2 + 0.15 ** 2)
    rms = math.sqrt(float(np.sum(rms_weights * observed_y ** 2)) / float(np.sum(rms_weights)))
    uncertain = (float(np.ptp(conditional_lambda)) > 0.20
                 or float(np.ptp(conditional_fraction)) > 0.20
                 or abs(log_odds) <= math.log(3.0) or rms <= 0.15)
    return (0.5 if uncertain else raw), raw, uncertain, best_fit


def infer_history(labels, K, calibration, A, C, layout, row_rank):
    scores = np.full(K, np.nan, dtype=np.float64)
    structural = 0
    adequate = 0
    uncertain_count = 0
    changed_uncertainty = 0
    uncertainty_absolute = 0.0
    fit_statistics = []
    if np.count_nonzero(calibration.reference_mask) >= 3 and layout.B >= 12:
        for clone_id in range(K):
            members = np.flatnonzero(labels == clone_id)
            members = members[np.argsort(row_rank[members], kind='stable')]
            means, variances = clone_bin_evidence(members, calibration, A, C, layout.B)
            supported = np.isfinite(means) & np.isfinite(variances)
            number = int(np.count_nonzero(supported))
            chromosomes_supported = sum(np.count_nonzero(supported[bins]) >= 3 for bins in layout.chrom_bins)
            if number < 12 or 2 * number < layout.B or chromosomes_supported < 2:
                continue
            blocks, observed = history_blocks(means, variances, layout)
            if observed < 6:
                continue
            structural += 1
            score, raw, uncertain, fit = history_posterior(blocks, observed)
            fit_statistics.append(fit)
            scores[clone_id] = score
            if np.isfinite(score):
                adequate += 1
                if uncertain:
                    uncertain_count += 1
                    changed_uncertainty += int(score != raw)
                    uncertainty_absolute += abs(score - raw)
    statistics = {}
    if fit_statistics:
        statistics = {'statistic_min': min(fit_statistics),
                      'statistic_median': float(np.median(fit_statistics)),
                      'statistic_max': max(fit_statistics), 'threshold': 4.0}
    intervention(5, K, structural, int(np.count_nonzero(np.isfinite(scores))), **statistics)
    intervention(6, adequate, uncertain_count, changed_uncertainty, uncertainty_absolute)
    return scores


def save_predictions(path, relative, C, labels, scores, R):
    S, B = relative.shape
    K = len(scores)
    if C.shape != (S, B) or C.dtype != np.dtype(bool):
        raise ValueError('Invalid output callability')
    for lo in range(0, S, 64):
        hi = min(S, lo + 64)
        for b0 in range(0, B, BIN_TILE):
            b1 = min(B, b0 + BIN_TILE)
            called = C[lo:hi, b0:b1]
            values = relative[lo:hi, b0:b1]
            if np.any(~np.isfinite(values[called])) or np.any(~np.isnan(values[~called])):
                raise FloatingPointError('Invalid callable or uncallable CNA output')
    ids = np.arange(K, dtype=np.int32)
    if not np.array_equal(np.unique(labels[labels >= 0]), ids):
        raise ValueError('Clone labels and WGD table do not agree')
    if np.any(labels[R] != -1) or np.any(labels < -1):
        raise ValueError('Invalid reference or unresolved clone labels')
    finite_scores = scores[np.isfinite(scores)]
    if np.any(np.isinf(scores)) or np.any((finite_scores < 0) | (finite_scores > 1)):
        raise FloatingPointError('Invalid historical probability')
    with open(path, 'wb') as handle:
        np.savez_compressed(handle, relative_cna=relative, callable_mask=C,
                            clone_labels=labels, wgd_clone_ids=ids,
                            wgd_score=scores, normal_reference_mask=R)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    with np.load(args.input, allow_pickle=False) as archive:
        counts, mask, layout, spot_keys, row_order, row_rank, sections, supplied = load_core(archive)
        S = counts.shape[0]
        if S == 0 or layout.B == 0:
            relative = np.full((S, layout.B), np.nan, dtype=BIN_FLOAT)
            C = np.zeros((S, layout.B), dtype=bool)
            labels = np.full(S, -1, dtype=np.int32)
            R = np.zeros(S, dtype=bool)
            scores = np.empty(0, dtype=np.float64)
            for mechanism_id in range(7):
                intervention(mechanism_id, 0, 0, 0)
            save_predictions(args.output, relative, C, labels, scores, R)
            return
        Y, A, D, d, positive, C = aggregate_bins(counts, mask, layout)
        ncall = np.sum(C, axis=1, dtype=np.int64)
        calibration = select_and_calibrate(counts, mask, Y, D, d, positive, C,
                                           supplied, row_order, layout, ncall)
        del counts, mask, Y, D, d, supplied, row_order
        z = chromosome_smooth(calibration.x, calibration.V, C, layout, report=True)
        features, feature_valid = image_features(archive, S, sections, positive, ncall)
        coords, spatial_valid = spatial_coordinates(archive, S)
        neighbors, distances = exact_spatial_neighbors(coords, spatial_valid, positive,
                                                       sections, calibration.reference_mask, row_rank)
        del coords, spatial_valid
        relative = morphology_mix(z, C, calibration, ncall, neighbors, distances, features, feature_valid)
        del z, neighbors, distances, features, feature_valid, sections, positive
        labels, K = infer_clones(relative, C, calibration, ncall, layout, spot_keys, row_rank)
        del spot_keys, ncall
        scores = infer_history(labels, K, calibration, A, C, layout, row_rank)
        save_predictions(args.output, relative, C, labels, scores, calibration.reference_mask)


if __name__ == '__main__':
    main()
