# Made reference.tsv with indicspecies (GPL): Rscript reference.R FOLDER; run once, not part of the tests.
suppressMessages(library(indicspecies))
folder <- commandArgs(TRUE)[1]
set.seed(7)
groups <- rep(c("a", "b", "c"), c(5, 6, 7))
x <- matrix(rnbinom(18 * 12, mu = 6, size = 0.6), 18, dimnames = list(paste0("s", 1:18), paste0("f", 1:12)))
x[groups == "a", 1] <- x[groups == "a", 1] + 25
x[groups != "c", 2] <- x[groups != "c", 2] + 25
x <- cbind(x, rest = 200 - rowSums(x))  # equal totals, so that depth plays no part
r <- multipatt(as.data.frame(x), groups, func = "IndVal.g", control = how(nperm = 9999), duleg = FALSE,
                restcomb = 1:6)  # single groups and pairs; "all three" is not an indicator of anything
s <- r$sign
write.table(data.frame(feature = rownames(s), t(x)), file.path(folder, "reference_table.tsv"),
            sep = "\t", quote = FALSE, row.names = FALSE)
best <- apply(s[, 1:3], 1, function(v) paste(c("a", "b", "c")[v == 1], collapse = " + "))
write.table(data.frame(feature = rownames(s), indicates = best, indval = s$stat, p = s$p.value),
            file.path(folder, "reference.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
