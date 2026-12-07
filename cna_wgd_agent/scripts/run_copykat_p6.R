suppressPackageStartupMessages(library(copykat))
suppressPackageStartupMessages(library(Matrix))
stopifnot(as.character(packageVersion('copykat')) == '1.2.5')
genes <- readLines('/input/genes.txt')
spots <- readLines('/input/spots.txt')
refs <- readLines('/input/normal_spots.txt')
load_counts <- function() {
  counts <- as.matrix(readMM('/input/counts.mtx'))
  rownames(counts) <- genes
  colnames(counts) <- spots
  stopifnot(nrow(counts)==19755, ncol(counts)==3712, length(refs)==1234,
            all(refs %in% colnames(counts)))
  counts
}
# Do not retain an extra global copy of the full dense matrix during inference.
writeLines(capture.output(sessionInfo()), 'sessionInfo.txt')
result <- copykat(rawmat=load_counts(), id.type='E', norm.cell.names=refs,
                  ngene.chr=5, min.gene.per.cell=200, LOW.DR=0.05, UP.DR=0.1,
                  win.size=25, KS.cut=0.1, distance='euclidean', genome='hg20',
                  n.cores=2, cell.line='no', sam.name='P6',
                  plot.genes='FALSE', output.seg='FALSE')
saveRDS(result, 'copykat_result.rds')
raw <- read.delim('P6_copykat_raw_results_gene_by_cell.txt', check.names=FALSE)
eligible <- setdiff(spots, refs)
kept <- intersect(eligible, colnames(raw))
stopifnot(length(kept) >= ceiling(0.5*length(eligible)))
score <- as.matrix(raw[,kept,drop=FALSE])
stopifnot(is.numeric(score), all(is.finite(score)), 'ensembl_gene_id' %in% colnames(raw),
          !anyDuplicated(raw[['ensembl_gene_id']]))
summary <- data.frame(ensembl_gene_id=raw[['ensembl_gene_id']],
                      CN_Score=rowMeans(score), N_Called=length(kept), N_Eligible=length(eligible))
write.table(summary, 'profile_native.tsv', sep='\t', row.names=FALSE, quote=FALSE)
writeLines(kept, 'called_nonreference_spots.txt')
writeLines(intersect(refs, colnames(raw)), 'retained_reference_spots.txt')
writeLines('completed', 'inference_completed.txt')
