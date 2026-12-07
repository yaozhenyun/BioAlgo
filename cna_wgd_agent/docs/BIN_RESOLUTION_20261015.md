# Genomic bin prediction resolution — 2026-10-15

New parent-improvement and de novo generation use **25 genes per bin** by default.
The representation on disk is (spots, bins), the transpose convention of bin × spot.
This is a prospective engineering resolution, not a claim that 25 is optimal or that
a new candidate has achieved scientific acceptance.

## Evidence and choice

- SCOIGET, Diagnostics 2025, 15(24):3169, describes non-overlapping genomic bins of
  25 genes in its Methods. This supplies a direct spatial-CNA example of fixed
  gene-count bins: https://pmc.ncbi.nlm.nih.gov/articles/PMC12731904/
  DOI: https://doi.org/10.3390/diagnostics15243169
- SpaCNA describes 1 Mb genomic bins, a physical-distance resolution rather than a
  fixed gene count: https://www.nature.com/articles/s41467-026-72284-0
  DOI: https://doi.org/10.1038/s41467-026-72284-0
- inferCNV's conventional 101-gene smoothing window is a rolling estimation
  window; it is not evidence that output should be disjoint 101-gene bins.
  https://github.com/broadinstitute/inferCNV/wiki/Running-InferCNV

Other primary methods reinforce the need to distinguish output bins from other
windows. CalicoST uses allele-count-driven variable bins (reported median 4–11
genes/bin for its Visium data), so its resolution depends on allele information
(https://pmc.ncbi.nlm.nih.gov/articles/PMC11621028/). CopyKAT's win.size=25
minimum segment setting, approximately 220 kb output grid, and approximately
5 Mb reported effective detection resolution describe different concepts
(https://github.com/navinlabcode/copykat and
https://www.nature.com/articles/s41587-020-00795-2). XClone's 100-gene BAF
phasing bins do not make its final combined output universally 100-gene bins
(https://www.nature.com/articles/s41467-024-51026-0).

SCOIGET's incomplete-tail handling is not adopted here: BioAlgo retains the
last partial bin and every input gene to preserve its existing scoring domain.

We use 25 as a configurable conservative starting point. Gene density varies, so
25 genes cannot be described as a universal Mb resolution. We have not run a
10/25/50-bin search or measured an accuracy-versus-resolution optimum. A future
change to genes_per_bin must be declared and frozen prospectively in campaign
configuration, not selected after inspecting qualification truth.

## Contract and storage

New generation config: output_resolution: bin, genes_per_bin: 25.
Legacy declared gene candidates and stored historical results remain readable.
The old CSR prediction protocol remains gene-only; requesting new bin generation
with it fails explicitly. NPZ and multimodal NPZ input protocols support bins.

Membership is host-owned and uses only genomic axes. Genes are ordered by natural
chromosome, start, end and opaque unique gene ID. No bin crosses chromosomes.
Every gene occurs once, including final short bins. Genomic intervals may overlap
when member genes overlap; gene membership never overlaps. The host supplies
gene_to_bin and the six bin-axis arrays; candidates cannot substitute their own.

Counts and observation missingness remain on the original gene axis. Candidates
are instructed to aggregate early, then smooth, segment, infer and store CNA on
bins, with bounded gene-normalization intermediates. This prompt requirement is
not a claim that the harness can prove a candidate's private memory use.
relative_cna and callable_mask have shape (spots, bins). clone_profiles use bins;
spot/section-level outputs keep their existing axes.

Canonical artifacts use npz_gene_bins_v1: compact prediction archive plus a small
hash-bound axis sidecar containing original gene metadata and the gene-to-bin map.
The input gene matrix is never included in a prediction archive. No candidate
output is silently expanded and saved as spot-by-gene.

For G genes and chromosome gene counts Gc, B=sum(ceil(Gc/25)). The main signal and
call-mask entry count changes from N*G to N*B, approximately 25-fold smaller except
for chromosome tails. This is an array-size estimate; compressed disk size and
whole-process peak memory depend on values, input counts and estimator design.

## Scientific comparison and verification

Frozen CopyKAT results, thresholds, truth and scoring domains are unchanged.
Historical gene/100 kb comparisons use explicit bounded projections through the
membership map. Original missingness, baseline-called entries, coverage
denominators, patient domains and thresholds remain in force. Real-data
comparisons never materialize a full N-by-G CNA prediction. Small bounded
simulation/semantics views may project transiently and are never persisted.

Gene coverage exports contain only gene IDs, bin membership and call counts,
not gene-resolution CNA signals. Profile/heatmap axes explicitly identify bins.
Release replay binds resolution, bin size, canonical membership, input axes,
raw outputs and the original observed comparison domain.

The old supplemental CopyKAT manifest has source hashes. New code requires an
explicit hash-pinned compatibility receipt binding its unchanged baseline,
legacy source, current source, protected scientific logic and passing engineering
equivalence tests. Missing or mismatched receipt remains an error. The historical
manifest and scientific artifacts must never be rewritten to bless new code.

This revision performs code development and engineering fixtures only. The
previous campaign and scheduled follow-up remain stopped/paused; no model calls
or new scientific campaign are authorized by this change.
