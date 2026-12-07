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
  stopifnot(nrow(counts)==length(genes), ncol(counts)==length(spots),
            all(refs %in% spots), !anyDuplicated(genes), !anyDuplicated(spots))
  counts
}
set.seed(20260925)
writeLines(capture.output(sessionInfo()), 'sessionInfo.txt')
result <- copykat(rawmat=load_counts(), id.type='E', norm.cell.names=refs,
                  ngene.chr=5, min.gene.per.cell=200, LOW.DR=0.05, UP.DR=0.1,
                  win.size=25, KS.cut=0.1, distance='euclidean', genome='hg20',
                  n.cores=2, cell.line='no', sam.name='SIM',
                  plot.genes='FALSE', output.seg='FALSE')
saveRDS(result, 'copykat_result.rds')
raw <- read.delim('SIM_copykat_raw_results_gene_by_cell.txt', check.names=FALSE)
called <- intersect(spots, colnames(raw))
stopifnot(length(called) >= ceiling(.8*length(spots)), nrow(raw) >= 1000,
          all(is.finite(as.matrix(raw[,called,drop=FALSE]))))
write.table(data.frame(input_spots=length(spots), called_spots=length(called),
                       input_genes=length(genes), called_genes=nrow(raw)),
            'compatibility.tsv', sep='\t', quote=FALSE, row.names=FALSE)
writeLines('completed', 'inference_completed.txt')
