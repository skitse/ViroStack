# Recomputes reference.json from counts.tsv and groups.tsv with R's own functions, vegan and iNEXT:
#   micromamba create -n rcheck -c conda-forge r-base=4.4 r-vegan=2.7 r-inext=3.0 r-jsonlite
#   Rscript reference.R    (in this folder)
suppressMessages({library(vegan); library(iNEXT); library(jsonlite)})
counts <- as.matrix(read.table("counts.tsv", header = TRUE, row.names = 1, sep = "\t"))
groups <- read.table("groups.tsv", header = TRUE, sep = "\t", stringsAsFactors = TRUE)
x <- t(counts)
m <- min(rowSums(x))
out <- list(depth = m)

out$richness <- as.numeric(rarefy(x, m))
out$chao1 <- as.numeric(estimateR(x)["S.chao1", ])
out$shannon_all <- as.numeric(diversity(x)); out$simpson_all <- as.numeric(diversity(x, "simpson"))
out$coverage <- sapply(seq_len(nrow(x)), function(i) iNEXT:::Chat.Ind(x[i, ], m))
out$coverage_all <- sapply(seq_len(nrow(x)), function(i) iNEXT:::Chat.Ind(x[i, ], sum(x[i, ])))

y <- out$richness; g <- groups$group; b <- groups$block
welch <- oneway.test(y ~ g); out$welch <- c(welch$statistic, welch$parameter, p = welch$p.value)
pair <- t.test(y[g == "A"], y[g == "B"]); out$welch_t <- c(pair$statistic, pair$parameter, p = pair$p.value, pair$conf.int)
fit <- lm(y ~ b + g); out$blocks <- unlist(anova(fit)["g", c("F value", "Df", "Pr(>F)")])
fit2 <- lm(y ~ b + relevel(g, "C")); s <- summary(fit)$coefficients; s2 <- summary(fit2)$coefficients
out$blocks_pairs <- rbind(AB = -s["gB", c(1, 3)], AC = -s["gC", c(1, 3)], BC = s2[grep("B$", rownames(s2)), c(1, 3)])
out$blocks_pairs_p <- c(AB = s["gB", 4], AC = s["gC", 4], BC = s2[grep("B$", rownames(s2)), 4])

share <- x / rowSums(x)
measures <- list(bray_curtis = vegdist(share, "bray"), jaccard = vegdist(x > 0, "jaccard", binary = TRUE),
                 aitchison = vegdist(x, "aitchison", pseudocount = 1))
set.seed(1)
for (name in names(measures)) {
  d <- measures[[name]]
  one <- adonis2(d ~ group, data = groups, permutations = 99999)
  two <- adonis2(d ~ block + group, data = groups, by = "terms", permutations = how(blocks = groups$block, nperm = 99999))
  spread <- betadisper(d, groups$group, type = "median", bias.adjust = TRUE)
  test <- permutest(spread, permutations = 99999)
  eig <- eigenvals(cmdscale(d, k = 2, eig = TRUE))
  nm <- metaMDS(d, k = 2, trymax = 100, trace = 0, autotransform = FALSE, maxit = 1000)
  out$distances[[name]] <- list(
    distance = as.numeric(d), F = one$F[1], R2 = one$R2[1], p = one[["Pr(>F)"]][1],
    block_F = two$F[2], block_R2 = two$R2[1:2], block_p = two[["Pr(>F)"]][2],
    scatter = as.numeric(spread$distances), scatter_F = test$tab$F[1], scatter_p = test$tab[["Pr(>F)"]][1],
    eigenvalues = as.numeric(eig), stress = nm$stress)
}
write_json(out, "reference.json", digits = 12, auto_unbox = TRUE, pretty = TRUE)

# Distances averaged over random subsamples, for modules/beta_diversity.
set.seed(1)
averaged <- function(method, ...) {
  d <- as.matrix(avgdist(x, m, iterations = 2000, dmethod = method, ...))
  unlist(lapply(1:(nrow(d) - 1), function(i) d[i, (i + 1):nrow(d)]))
}
write_json(list(bray_curtis = averaged("bray"), jaccard = averaged("jaccard", binary = TRUE),
                aitchison = averaged("aitchison", pseudocount = 1)), "avgdist.json", digits = 6)
