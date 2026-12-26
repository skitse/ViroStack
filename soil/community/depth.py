"""Sequencing depth: what a sample would have shown had fewer reads been drawn from it.

Expected values over all possible subsamples are computed exactly (Hurlbert 1971; Chao & Jost 2012), so they
need no random numbers. ``subsample`` draws one of those subsamples, for statistics without such a formula.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import gammaln

import community as c

LOW_SHARE = 0.1  # a sample with less than this share of the median depth is taken for a failed library


def common_depth(
    totals: pd.Series, wanted: int | None = None, labels: pd.Series | None = None
) -> tuple[int, list[str]]:
    """(reads per sample at which to compare, samples that have fewer).

    By default the smallest sample sets the depth; one with less than a tenth of the median reads does not,
    because it would throw away nearly all data of the others. The median is that of its own group when
    ``labels`` are given: a group sequenced less deeply throughout is no set of failures.
    """
    if wanted is not None:
        wanted = int(wanted)
        if wanted < 1:
            raise c.TableError(f"depth must be at least 1 read, not {wanted}")
        if wanted > totals.max():
            raise c.TableError(
                f"depth {wanted} is more than any sample has (at most {int(totals.max())} reads)"
            )
        return wanted, list(totals.index[totals < wanted])
    usual = totals.median() if labels is None else totals.groupby(labels.to_numpy()).transform("median")
    usable = totals[totals >= LOW_SHARE * usual]
    return int(usable.min()), list(totals.index[totals < usable.min()])


def subsample(counts: np.ndarray, depth: int, rng: np.random.Generator) -> np.ndarray:
    """``depth`` reads drawn without replacement from one sample."""
    counts = np.asarray(counts).astype(np.int64)
    out = np.zeros_like(counts)
    seen = np.flatnonzero(counts)
    out[seen] = rng.multivariate_hypergeometric(counts[seen], int(depth), method="marginals")
    return out


def _tally(counts: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    counts = np.asarray(counts)
    values, times = np.unique(counts[counts > 0].astype(np.int64), return_counts=True)
    return values, times, int((values * times).sum())


def _log_absent(values: np.ndarray, total: int, depth: np.ndarray) -> np.ndarray:
    """log P(a feature with this many reads is missing from the subsample); -inf when it cannot be."""
    room = total - values[:, None] - depth[None, :]
    with np.errstate(invalid="ignore"):
        log = (
            gammaln(total - values + 1)[:, None]
            - gammaln(np.maximum(room, 0) + 1)
            - gammaln(total + 1)
            + gammaln(total - depth + 1)[None, :]
        )
    return np.where(room >= 0, log, -np.inf)


def richness(counts: np.ndarray, depth) -> np.ndarray:
    """Expected number of features among ``depth`` reads (one depth or many, none above the sample's reads)."""
    values, times, total = _tally(counts)
    depth = np.atleast_1d(np.asarray(depth, dtype=np.int64))
    return times.sum() - (times[:, None] * np.exp(_log_absent(values, total, depth))).sum(axis=0)


def coverage(counts: np.ndarray, depth=None) -> np.ndarray:
    """Share of the community's individuals that belong to features seen (Chao & Jost 2012), at ``depth``."""
    values, times, total = _tally(counts)
    depth = np.atleast_1d(np.asarray(total if depth is None else depth, dtype=np.int64))
    ones, twos = (int(times[values == k].sum()) for k in (1, 2))
    out = np.empty(len(depth))
    for i, m in enumerate(depth):
        if m >= total:
            if ones == 0:
                out[i] = 1.0
                continue
            pairs = (total - 1) * (ones if twos else ones - 1)
            out[i] = 1 - ones / total * pairs / (pairs + 2 * (twos or 1))
            continue
        room = total - values - m
        fits = room >= 0
        log = (
            gammaln(total - values[fits] + 1) - gammaln(room[fits] + 1) - gammaln(total) + gammaln(total - m)
        )
        out[i] = 1 - (times[fits] * values[fits] / total * np.exp(log)).sum()
    return out


def shannon(counts: np.ndarray, depth: int) -> float:
    """Expected Shannon index (natural logarithm) among ``depth`` reads."""
    values, times, total = _tally(counts)
    if depth >= total:
        share = values / total
        return float(-(times * share * np.log(share)).sum())
    # The mean of -share log(share) over the hypergeometric number of reads k each feature keeps; k further
    # than 12 standard deviations from its mean adds nothing.
    mean = depth * values / total
    reach = 12 * np.sqrt(mean * (1 - values / total) * (total - depth) / (total - 1)) + 12
    low = np.maximum(1, (mean - reach).astype(np.int64))
    high = np.minimum(np.minimum(values, depth), (mean + reach).astype(np.int64) + 1)
    length = high - low + 1
    owner = np.repeat(np.arange(len(values)), length)
    k = np.arange(length.sum()) - np.repeat(np.cumsum(length) - length, length) + low[owner]
    reads = values[owner]
    fits = total - reads - (depth - k) >= 0
    owner, k, reads = owner[fits], k[fits], reads[fits]
    log = _log_choose(reads, k) + _log_choose(total - reads, depth - k) - _log_choose(total, depth)
    share = k / depth
    return float(-(times[owner] * np.exp(log) * share * np.log(share)).sum())


def _log_choose(n, k):
    return gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)


def simpson(counts: np.ndarray, depth: int) -> float:
    """Expected Gini-Simpson index, 1 - sum(share^2), among ``depth`` reads."""
    values, times, total = _tally(counts)
    share = values / total
    mean = depth * share
    variance = mean * (1 - share) * (total - depth) / max(total - 1, 1)
    return float(1 - (times * (variance + mean**2)).sum() / depth**2)


def chao1(counts: np.ndarray) -> float:
    """Lower bound of the number of features in the community (bias-corrected form, as in vegan)."""
    counts = np.asarray(counts)
    ones, twos = int((counts == 1).sum()), int((counts == 2).sum())
    return float((counts > 0).sum() + ones * (ones - 1) / (2 * (twos + 1)))


def singletons_removed(counts: np.ndarray) -> bool:
    """Were features seen once taken out of the table before it got here (DADA2 and many OTU pipelines do)?

    Whatever the community, features seen once, twice and three times satisfy f1 >= 2 f2^2 / (3 f3) on
    average (Cauchy-Schwarz; Chiu & Chao 2016). Far fewer singletons than that were not left by chance, and
    Chao1 and coverage, which rest on f1, mean nothing.
    """
    counts = np.asarray(counts)
    ones, twos, threes = (int((counts == k).sum()) for k in (1, 2, 3))
    expected = 2 * twos**2 / (3 * max(threes, 1))
    return expected >= 10 and ones < expected / 2


def is_counts(abundance: pd.DataFrame) -> bool:
    values = abundance.to_numpy()
    return bool((values == np.floor(values)).all() and values.max() > 1)
