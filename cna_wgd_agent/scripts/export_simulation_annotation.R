suppressPackageStartupMessages(library(copykat))
stopifnot(as.character(packageVersion('copykat'))=='1.2.5')
a <- full.anno[,c('ensembl_gene_id','hgnc_symbol','chromosome_name','start_position','end_position')]
colnames(a) <- c('gene_id','symbol','chromosome','start_1based','end_inclusive')
write.table(a,'/work/copykat_hg38_annotation.tsv',sep='\t',quote=FALSE,row.names=FALSE)
