"""Host-owned genomic bins and bounded compatibility views.

Binning uses genomic axes only, never expression, references, predictions or truth.
Compact predictions remain spot-by-bin on disk and during real-data scoring.
"""
from __future__ import annotations
import re
import numpy as np

DEFAULT_GENES_PER_BIN = 25
BIN_LAYOUT = "npz_gene_bins_v1"
BIN_AXIS_KEYS = frozenset(("gene_to_bin", "bin_ids", "bin_chromosomes",
                           "bin_starts", "bin_ends", "bin_gene_counts"))
GENE_AXIS_KEYS = ("gene_ids", "chromosomes", "starts", "ends")


def validate_resolution(output_resolution="gene", genes_per_bin=DEFAULT_GENES_PER_BIN, *, io_contract=None):
    if output_resolution not in {"gene", "bin"}:
        raise ValueError("output_resolution must be gene or bin")
    if type(genes_per_bin) is not int or genes_per_bin <= 0:
        raise ValueError("genes_per_bin must be a positive integer")
    if output_resolution == "bin" and io_contract == "bioalgo_csr_v1":
        raise ValueError("Bin predictions require the NPZ output contract; legacy CSR remains gene resolution")
    return output_resolution, genes_per_bin


def binning_policy(genes_per_bin=DEFAULT_GENES_PER_BIN):
    validate_resolution("bin", genes_per_bin)
    return {
        "version": "fixed_gene_count_v1", "genes_per_bin": genes_per_bin,
        "ordering": "natural chromosome, start, end, opaque gene ID",
        "boundary": "never cross chromosome; retain final partial bin",
        "domain": "every input gene belongs to exactly one bin; axes only",
        "interval": "minimum member start to maximum member end; 0-based-half-open",
        "interval_note": "Gene-count bins may overlap in coordinates when member genes overlap; membership is disjoint.",
    }


def _chromosome_key(value):
    text = str(value)
    bare = text[3:] if text.lower().startswith("chr") else text
    if bare.isdigit():
        return (0, int(bare), text)
    known = {"X": 0, "Y": 1, "M": 2, "MT": 3}
    if bare.upper() in known:
        return (1, known[bare.upper()], text)
    natural = tuple((0, int(token)) if token.isdigit() else (1, token.casefold())
                    for token in re.split("([0-9]+)", bare) if token)
    return (2, natural, text)


def build_gene_bins(axes, genes_per_bin=DEFAULT_GENES_PER_BIN):
    """Partition original gene columns deterministically, preserving their index mapping."""
    validate_resolution("bin", genes_per_bin)
    ids = np.asarray(axes["gene_ids"]).astype(str)
    chrom = np.asarray(axes["chromosomes"]).astype(str)
    starts, ends = np.asarray(axes["starts"]), np.asarray(axes["ends"])
    g = len(ids)
    if not g or any(value.shape != (g,) for value in (ids, chrom, starts, ends)):
        raise ValueError("Binning requires nonempty aligned one-dimensional genomic axes")
    if len(set(ids.tolist())) != g or np.any(ids == "") or np.any(chrom == ""):
        raise ValueError("Binning requires unique nonempty gene IDs and nonempty chromosomes")
    if (not np.issubdtype(starts.dtype, np.integer) or not np.issubdtype(ends.dtype, np.integer)
            or np.any(starts < 0) or np.any(ends <= starts)):
        raise ValueError("Binning requires integer 0-based half-open gene intervals")
    mapping = np.empty(g, dtype=np.int64)
    b_ids, b_chr, b_start, b_end, b_count = [], [], [], [], []
    for chromosome in sorted(set(chrom.tolist()), key=_chromosome_key):
        columns = np.flatnonzero(chrom == chromosome)
        order = np.lexsort((ids[columns], ends[columns], starts[columns]))
        columns = columns[order]
        for offset in range(0, len(columns), genes_per_bin):
            members = columns[offset:offset + genes_per_bin]
            index = len(b_ids)
            mapping[members] = index
            b_ids.append("bin-%06d" % index)
            b_chr.append(chromosome)
            b_start.append(int(starts[members].min()))
            b_end.append(int(ends[members].max()))
            b_count.append(len(members))
    return {"gene_to_bin": mapping, "bin_ids": np.asarray(b_ids),
            "bin_chromosomes": np.asarray(b_chr), "bin_starts": np.asarray(b_start, dtype=np.int64),
            "bin_ends": np.asarray(b_end, dtype=np.int64), "bin_gene_counts": np.asarray(b_count, dtype=np.int64)}


def validate_bin_axes(axes, genes_per_bin=DEFAULT_GENES_PER_BIN):
    """Rebuild host policy and reject drift, fabricated domains, or reordered bin axes."""
    expected = build_gene_bins(axes, genes_per_bin)
    for key, value in expected.items():
        if key not in axes:
            raise ValueError("Missing prediction bin axis: " + key)
        actual = np.asarray(axes[key])
        if key not in {"bin_ids", "bin_chromosomes"} and not np.issubdtype(actual.dtype, np.integer):
            raise ValueError("Prediction bin index/coordinate axes must be integers")
        if not np.array_equal(actual, value):
            raise ValueError("Prediction bin axis differs from host genomic policy: " + key)
    return expected["gene_to_bin"]


def is_binned_prediction(meta):
    layout = meta.get("prediction_layout")
    resolution = meta.get("output_resolution", "gene")
    if (layout == BIN_LAYOUT) != (resolution == "bin"):
        raise ValueError("Prediction layout and output resolution disagree")
    if resolution not in {"gene", "bin"}:
        raise ValueError("Unsupported prediction output resolution")
    return resolution == "bin"


def prediction_gene_columns(meta, pred, genes):
    genes = np.asarray(genes)
    if genes.ndim != 1 or not np.issubdtype(genes.dtype, np.integer):
        raise ValueError("Explicit one-dimensional integer gene indices required")
    bound = len(pred["gene_ids"])
    if np.any(genes < 0) or np.any(genes >= bound):
        raise ValueError("Prediction gene selection is out of range")
    return np.asarray(pred["gene_to_bin"])[genes] if is_binned_prediction(meta) else genes


def project_gene_block(meta, pred, rows, genes, *, count_mask=None, max_entries=4_000_000):
    """Read a bounded comparison block; never invent calls for missing observations.

    count_mask, when supplied, is already sliced to the requested original gene
    and spot indices. Callers with observation data must supply this mask.
    """
    rows, genes = np.asarray(rows), np.asarray(genes)
    if rows.ndim != 1 or not np.issubdtype(rows.dtype, np.integer):
        raise ValueError("Explicit one-dimensional integer row indices required")
    if type(max_entries) is not int or max_entries <= 0 or len(rows) * len(genes) > max_entries:
        raise ValueError("Gene compatibility view exceeds bounded entry budget")
    if np.any(rows < 0) or np.any(rows >= len(pred["spot_ids"])):
        raise ValueError("Prediction row selection is out of range")
    columns = prediction_gene_columns(meta, pred, genes)
    values = np.asarray(pred["relative_cna"])[np.ix_(rows, columns)]
    calls = np.asarray(pred["callable_mask"])[np.ix_(rows, columns)]
    if calls.dtype != bool or not np.isfinite(values[calls]).all():
        raise ValueError("Invalid callable prediction block")
    if count_mask is not None:
        observed = np.asarray(count_mask)
        if observed.dtype != bool or observed.shape != calls.shape:
            raise ValueError("Observed mask must match projected gene block")
        calls = calls & observed
    return values, calls


def bounded_gene_prediction_view(meta, pred, obs, *, max_entries=1_000_000):
    """Temporary bounded simulation view only; caller must check simulation provenance."""
    n, g = obs["counts"].shape
    if type(max_entries) is not int or max_entries <= 0 or n * g > max_entries:
        raise ValueError("Simulation gene view exceeds bounded entry budget")
    result = dict(pred)
    if not is_binned_prediction(meta):
        return result
    values, calls = project_gene_block(meta, pred, np.arange(n), np.arange(g),
                                      count_mask=obs.get("count_mask"), max_entries=max_entries)
    result["relative_cna"], result["callable_mask"] = values, calls
    if "clone_profiles" in pred:
        profiles = np.asarray(pred["clone_profiles"])
        if profiles.shape[0] * g > max_entries:
            raise ValueError("Simulation clone profile view exceeds bounded entry budget")
        result["clone_profiles"] = profiles[:, np.asarray(pred["gene_to_bin"])]
    return result
