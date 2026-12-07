#!/usr/bin/env Rscript
# Export the complete available RNA counts slots, never normalized data.
# The caller verifies the source RDS hash and writes a hash-bound receipt.
suppressPackageStartupMessages(library(Matrix))
args <- commandArgs(trailingOnly=TRUE)
if (length(args) != 3L) stop('usage: script RDS FRESH_OUTPUT BIOALGO_ROOT')
root <- normalizePath(args[[3]], mustWork=TRUE)
source <- normalizePath(args[[1]], mustWork=TRUE)
out <- args[[2]]
parent <- normalizePath(dirname(out), mustWork=TRUE)
inside <- function(path) startsWith(paste0(path, '/'), paste0(root, '/'))
if (!inside(source) || !inside(parent) || dir.exists(out) || file.exists(out))
  stop('Source/output must remain under BioAlgo root; output must be fresh')
x <- readRDS(source)
# Serialized Seurat S4 slots remain attributes even when Seurat itself is not
# installed. Read only the explicit raw-count slots, without class methods or
# namespace attachment that could normalize/filter the data.
if (!isS4(x) || !'assays' %in% names(attributes(x))) stop('Expected a Seurat assays slot')
assays <- attr(x, 'assays', exact=TRUE)
# The reviewed HRA000437 normal RDS objects retain raw transcript counts in
# Spatial@counts and also contain SCT-corrected counts. Never select SCT, the
# active assay, normalized data, or an arbitrary first assay as a fallback.
raw_assays <- intersect(c('RNA', 'Spatial'), names(assays))
if (length(raw_assays) != 1L) stop('Exactly one explicit RNA or Spatial raw-count assay is required')
assay_name <- raw_assays[[1]]
rna <- assays[[assay_name]]
if ('counts' %in% names(attributes(rna))) {
  counts <- attr(rna, 'counts', exact=TRUE)
  origin <- paste0(assay_name, '@counts')
} else if ('layers' %in% names(attributes(rna)) && 'counts' %in% names(attr(rna, 'layers', exact=TRUE))) {
  counts <- attr(rna, 'layers', exact=TRUE)[['counts']]
  origin <- paste0(assay_name, '@layers$counts')
} else stop('No unambiguous RNA counts slot; normalized data are prohibited')
if (!inherits(counts, 'sparseMatrix')) stop('Source counts must remain sparse')
counts <- as(counts, 'dgCMatrix')
if (!nrow(counts) || !ncol(counts) || is.null(rownames(counts)) || is.null(colnames(counts)) ||
    anyDuplicated(rownames(counts)) || anyDuplicated(colnames(counts)) ||
    any(!is.finite(counts@x)) || any(counts@x < 0) || any(counts@x != floor(counts@x)))
  stop('Unique axes and finite nonnegative integer RNA counts are required')
dir.create(out, recursive=FALSE)
writeMM(counts, file.path(out, 'counts.mtx'))
writeLines(enc2utf8(rownames(counts)), file.path(out, 'features.txt'), useBytes=TRUE)
writeLines(enc2utf8(colnames(counts)), file.path(out, 'barcodes.txt'), useBytes=TRUE)
roundtrip <- as(readMM(file.path(out, 'counts.mtx')), 'dgCMatrix')
if (!identical(dim(roundtrip), dim(counts)) || any(roundtrip != counts) ||
    !identical(readLines(file.path(out, 'features.txt'), encoding='UTF-8'), enc2utf8(rownames(counts))) ||
    !identical(readLines(file.path(out, 'barcodes.txt'), encoding='UTF-8'), enc2utf8(colnames(counts))))
  stop('Complete exported counts and axes differ from the original raw-count slot')
rm(roundtrip)
coordinates <- NULL
if ('images' %in% names(attributes(x))) {
  images <- attr(x, 'images', exact=TRUE)
  if (length(images) == 1L && isS4(images[[1]]) && 'coordinates' %in% names(attributes(images[[1]]))) {
    candidate <- attr(images[[1]], 'coordinates', exact=TRUE)
    if (all(c('imagecol', 'imagerow') %in% colnames(candidate)) &&
        !is.null(rownames(candidate)) && !anyDuplicated(rownames(candidate)) &&
        all(colnames(counts) %in% rownames(candidate))) {
      candidate <- candidate[colnames(counts), , drop=FALSE]
      if (all(is.finite(as.matrix(candidate[, c('imagecol', 'imagerow'), drop=FALSE])))) {
        coordinates <- data.frame(barcode=rownames(candidate), x=candidate$imagecol, y=candidate$imagerow)
        write.table(coordinates, file.path(out, 'coordinates.tsv'), sep='\t', row.names=FALSE, quote=FALSE)
      }
    }
  }
}
metadata <- list(status='exported', source_rds=source, assay=assay_name, count_slot=origin,
  genes=nrow(counts), spots=ncol(counts), stored_nonzero=length(counts@x),
  counts_total=sum(counts@x),
  coordinates_exported=!is.null(coordinates), full_available_counts_exported=TRUE,
  count_axis_roundtrip_verified=TRUE,
  normalized_data_used=FALSE, rows_subsampled=0L, genes_subsampled=0L,
  runtime=R.version.string)
values <- vapply(metadata, function(value) if (is.numeric(value)) format(value, scientific=FALSE, trim=TRUE) else as.character(value), '')
if (any(grepl('[\t\r\n]', values))) stop('Invalid metadata field')
write.table(data.frame(field=names(metadata), value=values), file.path(out, 'export.tsv'),
            sep='\t', row.names=FALSE, quote=FALSE)
