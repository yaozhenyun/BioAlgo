# Thin I/O wrapper around the pinned, unchanged official CopyKAT 1.2.5.
suppressPackageStartupMessages(library(copykat))
suppressPackageStartupMessages(library(Matrix))
stopifnot(as.character(packageVersion('copykat')) == '1.2.5')
genes <- readLines('/input/genes.txt')
spots <- readLines('/input/spots.txt')
sample <- readLines('/input/sample.txt')
stopifnot(length(sample) == 1, length(genes) > 0, length(spots) > 0,
          !anyDuplicated(genes), !anyDuplicated(spots))
load_counts <- function() {
  counts <- as.matrix(readMM('/input/counts.mtx'))
  stopifnot(nrow(counts) == length(genes), ncol(counts) == length(spots),
            all(is.finite(counts)), all(counts >= 0), all(counts == floor(counts)))
  rownames(counts) <- genes
  colnames(counts) <- spots
  counts
}
writeLines(capture.output(sessionInfo()), 'sessionInfo.txt')
writeLines(format(Sys.time(), tz='UTC', usetz=TRUE), 'started_at_utc.txt')
# No external normal labels were acquired for P2: use the official default
# automatic baseline. FACETS data are never mounted in the inference container.
result <- copykat(rawmat=load_counts(), id.type='E', norm.cell.names='',
                  ngene.chr=5, min.gene.per.cell=200, LOW.DR=0.05, UP.DR=0.1,
                  win.size=25, KS.cut=0.1, distance='euclidean', genome='hg20',
                  n.cores=2, cell.line='no', sam.name=sample,
                  plot.genes='FALSE', output.seg='FALSE')
saveRDS(result, 'copykat_result.rds')
raw <- read.delim(paste0(sample, '_copykat_raw_results_gene_by_cell.txt'), check.names=FALSE)
kept <- intersect(spots, colnames(raw))
stopifnot(length(kept) > 0, 'ensembl_gene_id' %in% colnames(raw),
          !anyDuplicated(raw[['ensembl_gene_id']]))
scores <- as.matrix(raw[,kept,drop=FALSE])
stopifnot(is.numeric(scores), all(is.finite(scores)))
# Descriptive all-retained-tissue mean, never labeled a tumor-only DNA profile.
profile <- data.frame(ensembl_gene_id=raw[['ensembl_gene_id']],
                      CN_Score=rowMeans(scores), N_Called=length(kept), N_Eligible=length(spots))
write.table(profile, 'profile_native_all_retained_tissue.tsv', sep='\t', row.names=FALSE, quote=FALSE)
writeLines(kept, 'called_spots.txt')
writeLines(setdiff(spots, kept), 'filtered_spots.txt')
write.table(data.frame(input_spots=length(spots), retained_spots=length(kept),
                      input_genes=length(genes), retained_genes=nrow(raw),
                      supplied_reference_spots=0),
            'retention.tsv', sep='\t', row.names=FALSE, quote=FALSE)
writeLines(format(Sys.time(), tz='UTC', usetz=TRUE), 'completed_at_utc.txt')
writeLines('completed', 'inference_completed.txt')
