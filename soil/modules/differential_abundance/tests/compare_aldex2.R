# The fast regression of fit.R against ALDEx2's own aldex.glm: prints the largest difference.
suppressPackageStartupMessages(library(ALDEx2))
lines <- readLines(commandArgs(TRUE)[1])
from <- grep("^regress <-", lines)
eval(parse(text = lines[from:min(grep("^}", lines[from:length(lines)]) + from - 1)]))
set.seed(1)
counts <- matrix(rnbinom(200, mu = 30, size = 1), 20, dimnames = list(paste0("f", 1:20), paste0("s", 1:10)))
counts[1, 6:10] <- counts[1, 6:10] * 20
model <- model.matrix(~ group + b, data.frame(group = rep(c("a", "c"), each = 5), b = factor(rep(1:5, 2))))
draws <- suppressWarnings(suppressMessages(aldex.clr(counts, model, mc.samples = 16, denom = "all")))
theirs <- suppressMessages(aldex.glm(draws, fdr.method = "BH"))
ours <- regress(draws, model, "groupc")$groupc
cat(max(abs(theirs[["groupc:Est"]] - ours$est), abs(theirs[["groupc:SE"]] - ours$se),
        abs(theirs[["groupc:pval"]] - ours$p)), "\n")
