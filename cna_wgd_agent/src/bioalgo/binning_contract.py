"""Prospective bin-output contract shared by parent and de novo generation."""
from .binning import DEFAULT_GENES_PER_BIN, binning_policy, validate_resolution

def campaign_resolution(config):
    resolution = config.get("output_resolution", "bin")
    size = config.get("genes_per_bin", DEFAULT_GENES_PER_BIN)
    validate_resolution(resolution, size)
    if resolution != "bin":
        raise ValueError("New parent and de novo campaigns require bin output resolution")
    return {"output_resolution": "bin", "genes_per_bin": size}

def bin_candidate_contract(base, genes_per_bin=DEFAULT_GENES_PER_BIN):
    validate_resolution("bin", genes_per_bin)
    text = base.replace(
        "Save np.savez_compressed(output, relative_cna=FLOAT_ARRAY, callable_mask=BOOLEAN_ARRAY) with shapes equal to counts.",
        "Save np.savez_compressed(output, relative_cna=FLOAT_ARRAY, callable_mask=BOOLEAN_ARRAY), both shape (spots, bins).")
    text = text.replace(
        "Reordering gene columns together with every gene axis must preserve predictions and callable_mask after inverse reindexing, including tied coordinates.",
        "Reordering gene columns together with every gene axis and gene_to_bin must leave the canonical bin predictions and callable_mask unchanged, including tied coordinates.")
    text = text.replace(
        "An observed zero count is valid data. Ignore missing entries in estimates and mark them uncallable.",
        "An observed zero count is valid data. Ignore missing gene entries in estimates; mark a bin uncallable if none of its genes is assayed for that spot.")
    return text + f"""
Mandatory genomic bin output contract (both parent improvement and de novo):
- Output resolution is bin, with {genes_per_bin} consecutive genes per bin within each chromosome. This is an engineering default supported by a published spatial CNA gene-bin example, not an empirically optimal resolution or a performance claim. Never cross chromosome boundaries; retain every final partial bin and every input gene.
- The host provides gene_to_bin (genes, integer 0..B-1), bin_ids (B,), bin_chromosomes, bin_starts, bin_ends and bin_gene_counts. B=len(bin_ids). These immutable axes are derived only from genomic coordinates and opaque unique IDs; never derive membership from expression, reference labels, truth, patient IDs or predictions. Use the supplied mapping, even after gene-axis permutations.
- Input counts/count_mask remain (spots, genes) for normalization and robust reference estimation. Aggregate observed gene evidence onto the supplied bins early; CNA smoothing, segmentation, inference, uncertainty and persistent predictions must operate on (spots, bins). Do not create a full spot-by-gene CNA prediction merely to average it at save time. Process gene-normalization intermediates in bounded chunks and release them. Document peak live arrays and memory complexity in design.md.
- relative_cna is floating log2_relative_expression (spots, B); callable_mask is boolean (spots, B). Finite values are mandatory wherever callable. No supplied reference, observed zeros, partial gene missingness and zero-depth spots must have explicit behavior. A wholly unassayed bin or zero-depth spot must be uncallable; partially assayed bins may be called if supported. The evaluator never treats a missing member gene as observed.
- Positive observed depth means at least one assayed count is greater than zero. An assayed zero remains data; a positive-depth sparse row can have median observed count zero. Trace the declared normalization on that case separately from an all-zero or wholly unassayed row. Also trace empty and singleton supplied references and partially assayed reference genes. Input-semantics probes allow explicit abstention for scarce references; this alone does not establish the unchanged scientific coverage or reference-free accuracy gates. Do not infer a gate failure merely from the word abstention; identify the affected calls and comparison domain.
- For resource reasoning let S=spots, G=genes, B=bins. The supplied map has B=sum over chromosomes of ceil(G_chromosome/genes_per_bin), hence B<=G. Respect the applicable configured S*G ceiling, if provided, jointly with this relation; independent extrema for S and B need not be jointly reachable. A byte calculation for an unreachable shape is not a valid resource counterexample. A reachable bound alone does not prove memory safety: include all resident inputs and simultaneous temporaries, and distinguish estimates from measurements.
- Output only recognized prediction arrays; do not emit or override axes, count_mask, counts or gene_to_bin. Optional clone_profiles use (clones, B). Spot-level tumor_score, clone_labels and section-level WGD fields keep their existing axes and evidence limits.
- Frozen scientific scoring domains and thresholds remain unchanged. Where a historical comparison uses genes or fixed 100 kb positions, the evaluator projects only bounded slices through gene_to_bin, with original observation missingness and denominators preserved. Bin compression cannot improve coverage by excluding genes.
- For an existing gene-resolution parent, redesign its inference state at bin resolution while preserving justified mechanisms; the historical seed may still be evaluated under its declared old contract. All newly generated candidates and repairs must follow this bin contract. In the experiment plan, distinguish mandatory contract migration from the scientific hypothesis. Explicitly reconcile any restriction such as 'only this branch' or 'unchanged downstream' with the required migration: every retained execution path must satisfy the bin-state and output requirements. A narrower hypothesis does not waive those requirements.
- Include an explicit migration map in the experiment plan's change field: for each retained gene-indexed stage or array, name the bound source function/variable, its input/output axes and units, and whether it is retained in bounded gene normalization, redefined on bins, replaced or removed. Define the exact aggregation point and statistic, reference estimation, calibration/uncertainty/noise quantities, smoothing and output/callability paths. State the bin-level definitions and how their consumers receive consistent axes and units; 'keep downstream unchanged' or 'aggregate normalized relative values' is not a definition. This map must cover supplied-reference, inferred-reference, full-domain and abstention paths without inventing unavailable bin axes for invalid inputs. The model must choose and justify the estimator; the controller does not supply algorithm formulas. In a revision, preserve already explicit scientific definitions unless deliberately changing them, and explain any such change rather than replacing them with a vague migration summary.
"""
