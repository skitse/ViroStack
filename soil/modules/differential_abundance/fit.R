# Rscript fit.R SEED MC_SAMPLES FOLDER [FOLDER ...]; reads counts, design and pairs.tsv, writes result.tsv
# Every pair of groups with LinDA (MicrobiomeStat) and ALDEx2, both adjusted for the other columns of DESIGN.
suppressPackageStartupMessages({library(ALDEx2); library(MicrobiomeStat)})
arg <- commandArgs(TRUE)
read <- function(path, ...) read.table(path, sep = "\t", header = TRUE, quote = "", comment.char = "",
                                       check.names = FALSE, ...)
# The regression of aldex.glm for all features at once: the same estimates, standard errors and p values
# (tests compare them), in seconds instead of hours. One-sided p values, doubled, are averaged for each
# direction over the Monte Carlo instances, and the smaller average is reported.
regress <- function(instances, model, terms) {
  draws <- getMonteCarloInstances(instances)
  cube <- vapply(draws, function(x) x, matrix(0, nrow(draws[[1]]), ncol(draws[[1]])))  # feature, draw, sample
  size <- dim(cube)
  inverse <- solve(crossprod(model))
  df <- nrow(model) - ncol(model)
  sums <- lapply(terms, function(t) list(est = 0, se = 0, low = 0, high = 0))
  names(sums) <- terms
  for (i in seq_len(size[2])) {
    y <- t(matrix(cube[, i, ], size[1], size[3]))
    beta <- inverse %*% crossprod(model, y)
    sigma2 <- colSums((y - model %*% beta)^2) / df
    for (t in terms) {
      j <- match(t, colnames(model))
      se <- sqrt(sigma2 * inverse[j, j])
      stat <- beta[j, ] / se
      now <- list(est = beta[j, ], se = se, low = pmin(1, 2 * pt(stat, df)),
                  high = pmin(1, 2 * pt(stat, df, lower.tail = FALSE)))
      sums[[t]] <- Map(`+`, sums[[t]], now)
    }
  }
  lapply(sums, function(s) data.frame(est = s$est / size[2], se = s$se / size[2],
                                      p = pmin(s$low, s$high) / size[2]))
}

fit <- function(folder) {
  counts <- as.matrix(read(file.path(folder, "counts.tsv"), row.names = 1))
  design <- read(file.path(folder, "design.tsv"), row.names = 1)
  pairs <- read(file.path(folder, "pairs.tsv"))  # numerator, denominator: codes g1, g2, ...
  stopifnot(identical(colnames(counts), rownames(design)))
  for (name in names(design)) if (is.character(design[[name]])) design[[name]] <- factor(design[[name]])
  formula <- paste("~", paste(names(design), collapse = " + "))
  result <- list()
  for (base in unique(pairs$denominator)) {
    design$group <- relevel(factor(design$group), ref = base)
    others <- pairs$numerator[pairs$denominator == base]
    # LinDA chooses how to treat zeros by whether depth is related to the design. In MicrobiomeStat 1.4
    # adaptive = TRUE announces the imputation but never applies it, so the choice is made here.
    depth <- summary(lm(as.formula(paste("log(colSums(counts))", formula)), design))$coefficients
    related <- any(depth[-1, 4] <= 0.1, na.rm = TRUE)
    linda_fit <- suppressMessages(linda(counts, design, formula, feature.dat.type = "count", is.winsor = TRUE,
                                        adaptive = FALSE, verbose = FALSE,
                                        zero.handling = if (related) "imputation" else "pseudo-count"))
    set.seed(as.integer(arg[1]))
    model <- model.matrix(as.formula(formula), design)
    instances <- suppressMessages(aldex.clr(counts, model, mc.samples = as.integer(arg[2]), denom = "all"))
    aldex_fit <- regress(instances, model, paste0("group", others))
    for (other in others) {
      term <- paste0("group", other)
      a <- linda_fit$output[[term]]
      b <- aldex_fit[[term]]
      half <- qt(0.975, a$df) * a$lfcSE
      result[[length(result) + 1]] <- data.frame(
        feature = rownames(counts), numerator = other, denominator = base,
        linda_log2fc = a$log2FoldChange, linda_se = a$lfcSE, df = a$df, linda_p = a$pvalue,
        log2fc_low = a$log2FoldChange - half, log2fc_high = a$log2FoldChange + half,
        aldex2_log2fc = b$est, aldex2_se = b$se, aldex2_p = b$p,
        zeros = if (related) "imputation" else "pseudo-count")
    }
  }
  write.table(do.call(rbind, result), file.path(folder, "result.tsv"), sep = "\t", quote = FALSE,
              row.names = FALSE)
}

for (folder in arg[-(1:2)]) fit(folder)
