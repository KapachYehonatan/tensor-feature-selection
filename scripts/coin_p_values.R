# Exact two-sided Wilcoxon rank-sum p-values from the R package coin, one per row of a CSV.
# Usage: Rscript coin_p_values.R input.csv output.csv cores   (input: id, labels, values; space-separated lists)
suppressMessages({library(coin); library(parallel)})
args <- commandArgs(TRUE)
tests <- read.csv(args[1])
numbers <- function(text) as.numeric(strsplit(text, " ")[[1]])
exact_p <- function(i) {
  y <- factor(ifelse(numbers(tests$labels[i]) == 1, "case", "control"))
  as.numeric(pvalue(wilcox_test(numbers(tests$values[i]) ~ y, distribution = "exact")))
}
tests$p_coin <- unlist(mclapply(seq_len(nrow(tests)), exact_p, mc.cores = as.integer(args[3]), mc.preschedule = FALSE))
tests$p_coin <- formatC(tests$p_coin, digits = 17, format = "g")
write.csv(tests[c("id", "p_coin")], args[2], row.names = FALSE, quote = FALSE)
