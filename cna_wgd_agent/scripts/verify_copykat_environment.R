# Run inside the pinned CopyKAT container, with /work as an isolated output directory.
suppressPackageStartupMessages(library(copykat))
stopifnot(as.character(packageVersion("copykat")) == "1.2.5")
data("exp.rawdata", package="copykat")
exp.rawdata <- as.matrix(exp.rawdata)
stopifnot(is.matrix(exp.rawdata), nrow(exp.rawdata) > 0, ncol(exp.rawdata) > 0)
writeLines(capture.output(sessionInfo()), "sessionInfo.txt")
write.table(data.frame(genes=nrow(exp.rawdata), cells=ncol(exp.rawdata)),
            "example_dimensions.tsv", sep="\t", row.names=FALSE, quote=FALSE)
cat("Official example dimensions:", dim(exp.rawdata), "\n")
result <- copykat(rawmat=exp.rawdata, sam.name="official_example", n.cores=2,
                  plot.genes="FALSE", output.seg="FALSE")
stopifnot(is.list(result), all(c("prediction", "CNAmat") %in% names(result)),
          nrow(result$prediction) > 0, nrow(result$CNAmat) > 0)
saveRDS(result, "official_example_result.rds")
writeLines(c("status=passed", "scope=official_example_runtime_smoke_not_P6_accuracy",
             paste0("copykat_version=", packageVersion("copykat")),
             paste0("input_cells=", ncol(exp.rawdata)),
             paste0("prediction_rows=", nrow(result$prediction)),
             paste0("cna_rows=", nrow(result$CNAmat))), "verification.txt")
cat("COPYKAT_ENVIRONMENT_VERIFIED\n")
