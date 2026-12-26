"""One number per sample (a diversity index, a gene's abundance), compared between groups.

Without blocks: Welch's test, which does not assume equal variances. Its F approximation gives too many
false positives with many small groups (11% for 8 groups of 3 at a nominal 5%, simulated), so from five
groups on, if one has fewer than eight samples, the Brown-Forsythe F* test takes its place (3%). With blocks
that cross the groups: a linear model with the block as an additive factor. Pairs are Holm-adjusted. The
permutation p value next to it asks the same question without assuming normal data.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from community import design

MINIMUM = 3  # samples per group below which its spread is not worth estimating
TESTED, TOO_FEW, CONSTANT = "tested", "too_few_samples", "no_variation"
WITH_BLOCKS = "linear model with blocks"
TESTS_ZH = {
    "Welch t test": "Welch t 检验",
    "Welch ANOVA": "Welch 方差分析",
    "Brown-Forsythe F* test": "Brown-Forsythe F* 检验",
    WITH_BLOCKS: "带区组的线性模型",
}
PAIR_COLUMNS = (
    "group_a mean_a group_b mean_b difference ci_low ci_high percent_difference hedges_g p p_adjusted".split()
)


@dataclass
class Comparison:
    """``state``: tested; too_few_samples (fewer than two groups with enough samples, or no error degrees of
    freedom); no_variation (samples of a group do not differ at all, so there is no error to compare with)."""

    state: str
    groups: pd.DataFrame  # one row per group: n, mean, sd, median, tested
    test: str = ""
    f: float = math.nan
    df1: float = math.nan
    df2: float = math.nan
    p: float = math.nan
    adjusted: float = math.nan  # for the caller who tests several quantities
    omega2: float = math.nan  # share of the variation (inside blocks) that the groups explain, less chance
    permutation_p: float = math.nan
    smallest_permutation_p: float = math.nan
    pairs: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=PAIR_COLUMNS))
    letters: dict[str, str] = field(default_factory=dict)
    spread_ratio: float = math.nan  # largest group standard deviation over the smallest
    unequal_spread: bool = False  # more than fourfold, and more than chance gives with so few samples


def compare(
    values: pd.Series,
    labels: pd.Series,
    block: pd.Series | None = None,
    minimum: int = MINIMUM,
    permutations: int = 9999,
    seed: int = 1,
) -> Comparison:
    """Compare ``values`` (NaN: not measured, left out) between the groups with at least ``minimum`` samples."""
    known = values.notna()
    values, labels = values[known].astype(float), labels[known]
    block = None if block is None else block[known]
    names = list(dict.fromkeys(labels))
    by_group = {name: values[labels == name].to_numpy() for name in names}
    enough = [name for name in names if len(by_group[name]) >= minimum]
    table = pd.DataFrame(
        {
            "group": names,
            "n": [len(by_group[g]) for g in names],
            "mean": [by_group[g].mean() for g in names],
            "sd": [by_group[g].std(ddof=1) if len(by_group[g]) > 1 else math.nan for g in names],
            "median": [np.median(by_group[g]) for g in names],
            "tested": [g in enough for g in names],
        }
    )
    result = Comparison(TOO_FEW, table)
    if len(enough) < 2:
        return result
    chosen = labels.isin(enough)
    values, labels = values[chosen], labels[chosen]
    block = None if block is None else block[chosen]
    if design.block_kind(labels, block) != design.CROSSED:
        block = None
    samples = {name: by_group[name] for name in enough}
    spread = np.array([x.std(ddof=1) for x in samples.values()])
    # Differences this small are arithmetic, not variation between samples: an expected richness or coverage
    # at a common depth is summed over many terms and carries about this much numerical error.
    noise = 1e-7 * max(abs(values).max(), 1e-300)
    if spread.min() > noise:
        result.spread_ratio = float(spread.max() / spread.min())
        wide, tight = (len(samples[enough[i]]) - 1 for i in (spread.argmax(), spread.argmin()))
        chance = len(enough) * (len(enough) - 1) * stats.f.sf(result.spread_ratio**2, wide, tight)
        result.unequal_spread = bool(result.spread_ratio > 4 and chance < 0.01)

    fit = _blocks(values, labels, block, enough) if block is not None else _welch(samples, noise)
    if fit is None:
        return result
    if fit["error"] <= noise:
        result.state = CONSTANT
        return result
    result.state = TESTED
    result.test, result.f, result.df1, result.df2 = (fit[key] for key in ("test", "f", "df1", "df2"))
    result.p = float(stats.f.sf(result.f, result.df1, result.df2))

    relabelings = design.Relabelings(labels, block, permutations, seed)
    centred = values.to_numpy() - values.mean()
    sums, total, df_group, df_left = design.group_sums(np.outer(centred, centred), relabelings)
    result.permutation_p = relabelings.p_value(sums)
    result.smallest_permutation_p = relabelings.smallest_p
    f = sums[0] / df_group / ((total - sums[0]) / df_left) if total > sums[0] else math.inf
    result.omega2 = float(df_group * (f - 1) / (df_group * (f - 1) + len(values))) if np.isfinite(f) else 1.0

    pooled = {name: x.var(ddof=1) for name, x in samples.items()}
    rows = []
    for a, b in itertools.combinations(enough, 2):
        difference, error, df = fit["pair"](a, b)
        mean_a, mean_b = samples[a].mean(), samples[b].mean()
        n_a, n_b = len(samples[a]), len(samples[b])
        usable = np.isfinite(difference) and error > noise
        reach = stats.t.ppf(0.975, df) * error if usable else math.nan
        deviation = math.sqrt(((n_a - 1) * pooled[a] + (n_b - 1) * pooled[b]) / (n_a + n_b - 2))
        rows.append(
            {
                "group_a": a,
                "mean_a": mean_a,
                "group_b": b,
                "mean_b": mean_b,
                "difference": difference,
                "ci_low": difference - reach,
                "ci_high": difference + reach,
                "percent_difference": 100 * difference / mean_b if mean_b else math.nan,
                # Hedges' g: the difference in standard deviations, corrected for small samples.
                "hedges_g": difference / deviation * (1 - 3 / (4 * (n_a + n_b) - 9))
                if deviation > noise
                else math.nan,
                "p": float(2 * stats.t.sf(abs(difference) / error, df)) if usable else math.nan,
            }
        )
    pairs = pd.DataFrame(rows)
    pairs["p_adjusted"] = design.holm(pairs["p"])
    result.pairs = pairs[PAIR_COLUMNS]
    order = sorted(enough, key=lambda name: -samples[name].mean())
    apart = pairs[pairs["p_adjusted"] < 0.05]
    result.letters = design.letters(order, list(zip(apart["group_a"], apart["group_b"])))
    return result


def outliers(
    values: pd.Series, labels: pd.Series, block: pd.Series | None = None, level: float = 0.01
) -> list[str]:
    """Samples too far from the rest of their group to be chance: residuals judged by the variation of all
    other samples, Bonferroni-adjusted (the outlier test of the R package car). Of three samples nobody can
    say which is the odd one, so a group has to have four."""
    known = values.notna() & labels.map(labels[values.notna()].value_counts()).gt(MINIMUM)
    values, labels = values[known].astype(float), labels[known]
    if not len(values):
        return []
    parts = [pd.get_dummies(labels.to_numpy(), dtype=float).to_numpy()]
    if block is not None:
        parts.append(pd.get_dummies(block[known].to_numpy(), dtype=float).to_numpy())
    design_matrix = np.hstack(parts)
    hat = design_matrix @ np.linalg.pinv(design_matrix, rcond=1e-10)
    y = values.to_numpy()
    left = y - hat @ y
    free = 1 - np.diag(hat)
    df = int(round(free.sum())) - 1
    if df < 1:
        return []
    alone = free < 1e-9  # fitted exactly, whatever its value
    square = np.where(alone, 0, left**2 / np.where(alone, 1, free))
    others = np.maximum((left**2).sum() - square, 0) / df
    tiny = max((1e-9 * np.abs(y).max()) ** 2, 1e-300)
    t = np.sqrt(square / np.maximum(others, tiny))
    return list(values.index[2 * stats.t.sf(t, df) * len(y) < level])


def _welch(samples: dict[str, np.ndarray], noise: float) -> dict:
    n = np.array([len(x) for x in samples.values()], float)
    mean = np.array([x.mean() for x in samples.values()])
    variance = np.array([x.var(ddof=1) for x in samples.values()])
    place = {name: i for i, name in enumerate(samples)}
    count = len(n)

    def pair(a, b):
        i, j = place[a], place[b]
        parts = variance[[i, j]] / n[[i, j]]
        error = math.sqrt(parts.sum())
        df = parts.sum() ** 2 / (parts**2 / (n[[i, j]] - 1)).sum() if error > 0 else math.nan
        return mean[i] - mean[j], error, df

    result = {"pair": pair, "error": math.sqrt(variance.max())}
    if result["error"] <= noise:
        return result
    if count == 2:
        difference, error, df = pair(*samples)
        return result | {"test": "Welch t test", "f": (difference / error) ** 2, "df1": 1, "df2": df}
    if (count >= 5 and n.min() < 8) or math.sqrt(variance.min()) <= noise:
        # Brown & Forsythe (1974): defined even when one group does not vary.
        parts = (1 - n / n.sum()) * variance
        between = (n * (mean - (n * mean).sum() / n.sum()) ** 2).sum()
        df2 = parts.sum() ** 2 / (parts**2 / (n - 1)).sum()
        return result | {
            "test": "Brown-Forsythe F* test",
            "f": between / parts.sum(),
            "df1": count - 1,
            "df2": df2,
        }
    weight = n / variance
    share = weight / weight.sum()
    between = (weight * (mean - (share * mean).sum()) ** 2).sum() / (count - 1)
    lack = ((1 - share) ** 2 / (n - 1)).sum()
    f = between / (1 + 2 * (count - 2) / (count**2 - 1) * lack)
    return result | {"test": "Welch ANOVA", "f": f, "df1": count - 1, "df2": (count**2 - 1) / (3 * lack)}


def _blocks(values: pd.Series, labels: pd.Series, block: pd.Series, names: list[str]) -> dict | None:
    y = values.to_numpy()
    inside = pd.get_dummies(block.to_numpy(), dtype=float).to_numpy()
    full = np.hstack([inside, np.array([(labels == name).to_numpy(float) for name in names]).T])
    solve = np.linalg.pinv(full, rcond=1e-10)
    coefficient = solve @ y
    rank = np.linalg.matrix_rank(full, tol=1e-8)
    df1, df2 = int(rank - inside.shape[1]), int(len(y) - rank)
    if df1 < 1 or df2 < 2:
        return None
    left = ((y - full @ coefficient) ** 2).sum()
    left_blocks = ((y - inside @ (np.linalg.pinv(inside) @ y)) ** 2).sum()
    variance = left / df2
    spread = solve @ solve.T
    kept = solve @ full

    def pair(a, b):
        contrast = np.zeros(full.shape[1])
        contrast[inside.shape[1] + names.index(a)] = 1
        contrast[inside.shape[1] + names.index(b)] = -1
        if (
            np.abs(contrast @ kept - contrast).max() > 1e-6
        ):  # never in one block, not even through a third group
            return math.nan, math.nan, df2
        return float(contrast @ coefficient), math.sqrt(variance * contrast @ spread @ contrast), df2

    return {
        "pair": pair,
        "error": math.sqrt(variance),
        "test": WITH_BLOCKS,
        "f": (left_blocks - left) / df1 / variance if variance > 0 else math.nan,
        "df1": df1,
        "df2": df2,
    }
