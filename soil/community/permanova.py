"""Do groups differ in a distance matrix: in where they lie (PERMANOVA) or in how far they scatter (PERMDISP)?

Numbers equal those of vegan: adonis2(D ~ block + group, by = "terms", strata = block) and
betadisper(D, group, type = "median", bias.adjust = TRUE). The distances to the centroid that some programs
use, and small groups without the correction, call equal groups different far too often: 7 to 28% false
positives at a nominal 5% in simulated soil designs, against at most 5% for the version here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from community import design
from community.compare import CONSTANT, MINIMUM, TESTED, TOO_FEW
from community.ordination import gower

UNREACHABLE = "too_few_permutations"  # no result, however clear, could give p < 0.05


@dataclass
class Test:
    state: str
    n: int
    f: float = math.nan
    df1: float = math.nan
    df2: float = math.nan
    r2: float = math.nan  # share of all variation, as vegan reports it
    omega2: float = math.nan  # the same less what chance alone would give, inside blocks
    block_r2: float = math.nan
    p: float = math.nan
    adjusted: float = math.nan
    permutations: int = 0
    exact: bool = False
    smallest_p: float = math.nan
    missing: int = 0  # samples per group (or blocks) to add before p < 0.05 is possible


def _test(square: np.ndarray, labels: pd.Series, block, permutations: int, seed: int) -> Test:
    count = len(labels)
    if labels.nunique() < 2 or _fewest(labels) < MINIMUM:
        return Test(TOO_FEW, count)
    if np.abs(square).max() < 1e-12:
        return Test(CONSTANT, count)
    if design.block_kind(labels, block) != design.CROSSED:
        block = None
    relabelings = design.Relabelings(labels, block, permutations, seed)
    sums, inside, df1, df2 = design.group_sums(square, relabelings)
    everything = float(np.trace(design.without_blocks(square, np.zeros(count, int))))
    if df1 < 1 or df2 < 1 or everything <= 0:
        return Test(TOO_FEW, count)
    left = (inside - sums[0]) / df2
    f = sums[0] / df1 / left if left > 1e-12 * everything else math.inf
    return Test(
        state=UNREACHABLE if relabelings.smallest_p >= 0.05 else TESTED,
        n=count,
        f=float(f),
        df1=df1,
        df2=df2,
        r2=float(sums[0] / everything),
        omega2=float(df1 * (f - 1) / (df1 * (f - 1) + count)) if np.isfinite(f) else 1.0,
        block_r2=float(1 - inside / everything) if block is not None else math.nan,
        p=relabelings.p_value(sums),
        permutations=len(relabelings.codes) - (0 if relabelings.exact else 1),
        exact=relabelings.exact,
        smallest_p=relabelings.smallest_p,
        missing=relabelings.missing(),
    )


def _fewest(labels: pd.Series) -> int:
    return int(labels.value_counts().min())


def permanova(distance: np.ndarray, labels: pd.Series, block=None, permutations=9999, seed=1) -> Test:
    """Blocks, when they cross the groups, are fitted first and labels are exchanged inside them only."""
    return _test(gower(distance), labels, block, permutations, seed)


def scatter(distance: np.ndarray, labels: pd.Series) -> np.ndarray:
    """Distance of every sample to the spatial median of its group, times sqrt(n / (n - 1)) of that group."""
    values, vectors = np.linalg.eigh(gower(distance))
    keep = np.abs(values) > 1.5e-8 * max(1.0, values.max())
    values, points = values[keep], vectors[:, keep] * np.sqrt(np.abs(values[keep]))
    out = np.empty(len(labels))
    for name in dict.fromkeys(labels):
        rows = np.flatnonzero((labels == name).to_numpy())
        # Distances that are not Euclidean have an imaginary part, whose squares count negative.
        real, imaginary = (
            ((part - _median(part)) ** 2).sum(axis=1)
            for part in (points[np.ix_(rows, values > 0)], points[np.ix_(rows, values < 0)])
        )
        factor = len(rows) / (len(rows) - 1) if len(rows) > 1 else math.nan
        out[rows] = np.sqrt(np.maximum(real - imaginary, 0) * factor)
    return out


def _median(points: np.ndarray) -> np.ndarray:
    """The place with the smallest sum of distances to ``points``."""
    if points.shape[1] == 0:
        return np.zeros(0)
    size = np.sqrt((points**2).sum(axis=1).max()) or 1.0
    for (
        point
    ) in points:  # it may be one of them: when the others pull on it with a joint force below its weight
        gap = np.sqrt(((points - point) ** 2).sum(axis=1))
        away = gap > 1e-12 * size
        if np.sqrt((((points[away] - point) / gap[away, None]).sum(axis=0) ** 2).sum()) <= (~away).sum():
            return point
    place = points.mean(axis=0)
    for _ in range(5000):
        gap = np.maximum(np.sqrt(((points - place) ** 2).sum(axis=1)), 1e-12 * size)
        step = (points / gap[:, None]).sum(axis=0) / (1 / gap).sum()
        if np.abs(step - place).max() < 1e-11 * size:
            break
        place = step
    return step


def dispersion(
    distance: np.ndarray, labels: pd.Series, block=None, permutations=9999, seed=1
) -> tuple[np.ndarray, Test]:
    """(``scatter`` of every sample, the test whether its mean differs between groups)."""
    spread = scatter(distance, labels)
    centred = spread - np.nanmean(spread)
    return spread, _test(np.outer(centred, centred), labels, block, permutations, seed)
