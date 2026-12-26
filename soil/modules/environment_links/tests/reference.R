# Made reference.json with vegan (GPL): Rscript reference.R EXAMPLE_FOLDER > reference.json; not part of the tests.
suppressMessages(library(vegan))
folder <- commandArgs(TRUE)[1]
read <- function(name) read.table(file.path(folder, name), sep = "\t", header = TRUE, row.names = 1)
x <- t(read("abundance.tsv")); x <- x / rowSums(x)
e <- read("groups.tsv")[rownames(x), ]
d <- vegdist(x, "bray")
set.seed(1)
ph <- dbrda(d ~ ph, e); beyond <- dbrda(d ~ mat + Condition(lat + lon), e)
within <- dbrda(d ~ ph + Condition(land_use), e)
a <- anova(ph, permutations = 9999); b <- anova(beyond, permutations = 9999)
w <- anova(within, permutations = how(nperm = 9999, blocks = e$land_use))
v <- varpart(d, ~ ph + soc, ~ mat, ~ lat + lon, data = e)$part$indfract$Adj.R.square
all <- dbrda(d ~ ph + soc + mat, e)
step <- ordiR2step(dbrda(d ~ 1, e), all, permutations = how(nperm = 999), trace = FALSE)
km <- dist(cbind(e$lat, e$lon))
m <- mantel(d, km, method = "spearman", permutations = 9999)
num <- function(...) paste(format(c(...), digits = 12), collapse = ", ")
cat("{\n",
    '"ph": [', num(RsquareAdj(ph)$r.squared, RsquareAdj(ph)$adj.r.squared, a$F[1], a$`Pr(>F)`[1]), "],\n",
    '"mat_beyond": [', num(RsquareAdj(beyond)$r.squared, RsquareAdj(beyond)$adj.r.squared, b$F[1], b$`Pr(>F)`[1]), "],\n",
    '"ph_within": [', num(RsquareAdj(within)$r.squared, RsquareAdj(within)$adj.r.squared, w$F[1], w$`Pr(>F)`[1]), "],\n",
    '"varpart": [', num(v), "],\n",
    '"vif": [', num(vif.cca(dbrda(d ~ ph + soc + tn + mat, e))), "],\n",
    '"eigenvalues": [', num(eigenvals(all, model = "constrained") / all$tot.chi), "],\n",
    '"selected": "', paste(attr(terms(step), "term.labels"), collapse = " "), '",\n',
    '"mantel": [', num(m$statistic, m$signif), "]\n}\n", sep = "")
