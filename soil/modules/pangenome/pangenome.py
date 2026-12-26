"""Reading a gene presence table and telling core genes from accessory ones when genomes are incomplete."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import community as c

BINS = (("core", 0.99), ("soft_core", 0.95), ("shell", 0.15), ("cloud", 0.0))
FIRST_COLUMNS = ("Gene", "Non-unique Gene name", "Annotation")


def read_presence(path: Path | str) -> pd.DataFrame:
    """Panaroo's or Roary's gene_presence_absence.csv as genes x genomes of True and False."""
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    if "Gene" not in table.columns:
        raise c.TableError(f"{path}: no Gene column; this should be panaroo's gene_presence_absence.csv")
    genomes = [x for x in table.columns if x not in FIRST_COLUMNS and not x.startswith("No. ")]
    if not genomes:
        raise c.TableError(f"{path}: no genome columns")
    presence = table.set_index("Gene")[genomes].map(lambda x: bool(str(x).strip()))
    if presence.index.duplicated().any():
        presence = presence.groupby(level=0).any()
    return presence


def classify(share: pd.Series) -> pd.Series:
    """The usual bins: core, soft core, shell, cloud, by the share of genomes a gene is in."""
    names = pd.Series("cloud", index=share.index)
    for name, least in reversed(BINS):  # from the widest bin to the narrowest, so the narrowest wins
        names[share >= least] = name
    return names


def poisson_binomial(probabilities: np.ndarray) -> np.ndarray:
    """How likely every number of successes is when each try has its own probability."""
    pmf = np.zeros(len(probabilities) + 1)
    pmf[0] = 1.0
    for p in probabilities:
        pmf[1:] = pmf[1:] * (1 - p) + pmf[:-1] * p
        pmf[0] *= 1 - p
    return pmf


def fewest_for_core(detection: np.ndarray, risk: float = 0.05) -> int:
    """In how few genomes a truly core gene can still turn up, at the given risk of calling it accessory."""
    pmf = poisson_binomial(np.asarray(detection, float))
    return int(np.searchsorted(np.cumsum(pmf), risk, side="left"))


def detection_chance(presence: pd.DataFrame, completeness: pd.Series, loss: float = 0.0) -> np.ndarray:
    """How likely a gene that the organism has is seen in each genome: its completeness, less what annotation misses."""
    return np.clip(completeness.reindex(presence.columns).to_numpy(float) / 100 * (1 - loss), 1e-6, 1 - 1e-9)


def corrected(presence: pd.DataFrame, completeness: pd.Series, loss: float = 0.0) -> tuple[pd.Series, int]:
    """Which genes can still be core once incompleteness is allowed for, and the fewest genomes that allows.

    A gene is kept as possibly core when a model in which every genome has it (and it is seen with the chance
    its completeness gives) fits the counts no worse than a model with a free presence rate, by a likelihood
    ratio test at 5% (one degree of freedom). This is an upper estimate: accessory genes that most genomes
    happen to carry are not told apart from core genes.
    """
    detection = detection_chance(presence, completeness, loss)
    seen = presence.to_numpy(bool)
    found = seen.sum(axis=1)
    core_likelihood = (seen * np.log(detection) + ~seen * np.log1p(-detection)).sum(axis=1)
    rate = np.clip(found / seen.shape[1], 1e-9, 1 - 1e-9)
    free = found * np.log(rate) + (seen.shape[1] - found) * np.log1p(-rate)
    keep = 2 * (free - core_likelihood) <= stats.chi2.ppf(0.95, 1)
    return pd.Series(keep, index=presence.index), fewest_for_core(detection)


def false_core_rate(detection: np.ndarray, rate: float = 0.5, draws: int = 2000, seed: int = 4) -> float:
    """How often a gene that really is in a share ``rate`` of the genomes passes the core test anyway.

    The genomes are as complete as they are here, so this says how much of the corrected core genome can be
    accessory genes that most genomes happen to carry.
    """
    rng = np.random.default_rng(seed)
    has = rng.random((draws, len(detection))) < rate
    seen = has & (rng.random((draws, len(detection))) < detection)
    frame = pd.DataFrame(seen, columns=[str(i) for i in range(len(detection))])
    keep, _ = corrected(frame, pd.Series(detection * 100, index=frame.columns))
    return float(keep.mean())


def rarefaction(presence: pd.DataFrame, repeats: int = 20, seed: int = 11) -> pd.DataFrame:
    """How the pangenome and the core genome grow as genomes are added, averaged over random orders."""
    rng = np.random.default_rng(seed)
    values = presence.to_numpy(bool)
    genomes = values.shape[1]
    whole, core = np.zeros((repeats, genomes)), np.zeros((repeats, genomes))
    for row in range(repeats):
        order = rng.permutation(genomes)
        seen = np.zeros(values.shape[0], bool)
        everywhere = np.ones(values.shape[0], bool)
        for step, which in enumerate(order):
            seen |= values[:, which]
            everywhere &= values[:, which]
            whole[row, step], core[row, step] = seen.sum(), everywhere.sum()
    return pd.DataFrame(
        {
            "genomes": np.arange(1, genomes + 1),
            "pangenome": whole.mean(axis=0),
            "pangenome_sd": whole.std(axis=0),
            "core": core.mean(axis=0),
            "core_sd": core.std(axis=0),
        }
    )


def genes_in_annotation(path: Path | str) -> int:
    """How many coding genes the annotation holds, before panaroo leaves any of them out."""
    count = 0
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.startswith("##FASTA"):
                break
            if not line.startswith("#"):
                parts = line.split("\t")
                count += len(parts) > 8 and parts[2] == "CDS"
    return count


def openness(curve: pd.DataFrame) -> float:
    """Heaps' law: new genes per genome fall as n^-alpha. Below 1 the pangenome is open (Tettelin 2008)."""
    new = np.diff(curve["pangenome"].to_numpy())
    at = np.arange(2, len(curve) + 1, dtype=float)
    keep = new > 0
    if keep.sum() < 3:
        return float("nan")
    slope = np.polyfit(np.log(at[keep]), np.log(new[keep]), 1)[0]
    return float(-slope)


def enriched(presence: pd.DataFrame, labels: pd.Series, names: tuple[str, str]) -> pd.DataFrame:
    """Genes held by more genomes of one group than of the other (Fisher's exact test, BH adjusted)."""
    first = labels.reindex(presence.columns) == names[0]
    rows = []
    for gene, row in presence.iterrows():
        a, b = int(row[first.to_numpy()].sum()), int(row[~first.to_numpy()].sum())
        n1, n2 = int(first.sum()), int((~first).sum())
        if a + b in (0, n1 + n2):
            continue
        p = stats.fisher_exact([[a, n1 - a], [b, n2 - b]]).pvalue
        rows.append(
            {
                "gene": gene,
                "in_" + names[0]: a,
                "of_" + names[0]: n1,
                "in_" + names[1]: b,
                "of_" + names[1]: n2,
                "p": p,
            }
        )
    table = pd.DataFrame(rows)
    if table.empty:
        return table
    table["q"] = c.adjust_pvalues(table["p"].to_numpy())
    return table.sort_values("q").reset_index(drop=True)
