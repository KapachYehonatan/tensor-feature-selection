# Write one published cMD abundance table (features x samples, an .rda or .rds file) as text names and a binary matrix.
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 2)
x <- tryCatch(readRDS(args[[1]]), error = function(error) {
    environment <- new.env()
    objects <- load(args[[1]], envir = environment)
    stopifnot(length(objects) == 1)
    environment[[objects[[1]]]]
})
x <- as.matrix(x)
stopifnot(is.numeric(x), !anyNA(x), !is.null(rownames(x)), !is.null(colnames(x)))
dir.create(args[[2]], recursive = TRUE, showWarnings = FALSE)
writeLines(rownames(x), file.path(args[[2]], "features.txt"))
writeLines(colnames(x), file.path(args[[2]], "samples.txt"))
con <- file(file.path(args[[2]], "x.bin"), "wb")
writeBin(as.double(x), con, size = 8, endian = "little")
close(con)
