"""Null communities, the shared-individuals half of the framework, and the neutral model."""

import numpy as np
from scipy import optimize, stats


def rarefy(counts, depth, rng):
    """Every sample drawn down to ``depth`` reads without replacement."""
    result = np.zeros_like(counts)
    for k in range(counts.shape[1]):
        result[:, k] = rng.multivariate_hypergeometric(counts[:, k], depth, method="marginals")
    return result


def shared(table):
    """Individuals in common, for every pair of columns in np.triu_indices order."""
    rows = table.T
    return np.concatenate([np.minimum(rows[k], rows[k + 1 :]).sum(axis=1) for k in range(len(rows) - 1)])


def fill(members, depth, weight, rng):
    """One individual for every member, the rest by abundance in the pool (Stegen et al. 2013)."""
    result = np.zeros(len(weight), dtype=np.int32)
    p = weight[members]
    result[members] = 1 + rng.multinomial(depth - len(members), p / p.sum())
    return result


def trade(sets, rng, times):
    """Curveball swaps (Strona et al. 2014): richness and the occupancy of every feature stay fixed."""
    for _ in range(times):
        a, b = rng.choice(len(sets), 2, replace=False)
        only_a = np.setdiff1d(sets[a], sets[b], assume_unique=True)
        only_b = np.setdiff1d(sets[b], sets[a], assume_unique=True)
        if not len(only_a) or not len(only_b):
            continue
        both = np.intersect1d(sets[a], sets[b], assume_unique=True)
        pool = rng.permutation(np.concatenate([only_a, only_b]))
        sets[a] = np.concatenate([both, pool[: len(only_a)]])
        sets[b] = np.concatenate([both, pool[len(only_a) :]])


def null_shared(table, times, rng, swap=False):
    """Shared individuals of ``times`` null tables (times x pairs).

    Depth and richness of every sample are kept. Which features a sample has is drawn by occupancy in the
    pool, or with ``swap`` by trades that also keep every feature's occupancy exactly.
    """
    present = table > 0
    richness, depth = present.sum(axis=0), table.sum(axis=0)
    occupancy, weight = present.sum(axis=1).astype(float), table.sum(axis=1).astype(float)
    keep = occupancy > 0
    occupancy, weight, present = occupancy[keep], weight[keep], present[keep]
    samples = table.shape[1]
    sets = [np.flatnonzero(present[:, k]) for k in range(samples)]
    if swap:
        trade(sets, rng, 10 * samples)
    result = np.empty((times, samples * (samples - 1) // 2), dtype=np.int64)
    for t in range(times):
        if swap:
            trade(sets, rng, samples)
        else:
            keys = rng.standard_exponential((samples, len(weight))) / occupancy
            sets = [np.argpartition(keys[k], richness[k] - 1)[: richness[k]] for k in range(samples)]
        null = np.stack([fill(np.sort(s), d, weight, rng) for s, d in zip(sets, depth)], axis=1)
        result[t] = shared(null)
    return result


def raup_crick(observed, null):
    """RCbray from -1 (more alike than every null table) to 1; ties count half."""
    less_alike = (null > observed).sum(axis=0) + 0.5 * (null == observed).sum(axis=0)
    return 2 * less_alike / len(null) - 1


def stochasticity(observed, null, depth):
    """Per pair: (ratio, its value if fully determined, its value in the null communities).

    Similarity C is Ruzicka, E its null mean. The ratio is E/C when the samples are more alike than the null
    and (1-E)/(1-C) when less; full determinism (C = 1 or C = 0) gives E or 1-E.
    """
    c, n = observed / (2 * depth - observed), null / (2 * depth - null)
    e = n.mean(axis=0)

    def ratio(x):
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(x >= e, e / x, (1 - e) / (1 - x))

    same = (e <= 0) | (e >= 1)
    value = np.where(same, np.nan, ratio(c))
    return value, np.where(same, np.nan, np.where(c >= e, e, 1 - e)), np.where(same, np.nan, ratio(n).mean(0))


def normalised(value, low, high):
    """One index per set of pairs: 1 when they differ like null communities, 0 when fully determined."""
    known = np.isfinite(value)
    if not known.any():
        return np.nan
    v, a, b = value[known].mean(), low[known].mean(), high[known].mean()
    return float(np.clip((v - a) / (b - a), 0, 1)) if b > a else np.nan


def jackknife(function, size, level=0.95):
    """(estimate, low, high) leaving out one sample at a time, so pairs are never taken as independent."""
    everything = np.arange(size)
    estimate = function(everything)
    left = np.array([function(np.delete(everything, k)) for k in range(size)])
    if not np.isfinite(estimate) or not np.isfinite(left).all():
        return estimate, np.nan, np.nan
    error = np.sqrt((size - 1) / size * ((left - left.mean()) ** 2).sum())
    if error == 0:
        return estimate, np.nan, np.nan
    reach = stats.t.ppf((1 + level) / 2, size - 1) * error
    return estimate, estimate - reach, estimate + reach


def expected_occupancy(share, depth, m):
    """Sloan et al. 2006: chance that a feature of this pool share reaches one read in a sample."""
    return stats.beta.sf(1 / depth, depth * m * share, depth * m * (1 - share))


def fit_neutral(table):
    """Migration rate by least squares on occupancy, as in Burns et al. 2016; None when it cannot be fitted."""
    depth = int(table[:, 0].sum())
    share = table.mean(axis=1) / depth
    seen = share > 0
    share, occupancy = share[seen], (table[seen] > 0).mean(axis=1)
    if len(share) < 10 or occupancy.std() == 0:
        return None

    def loss(log_m):
        return ((occupancy - expected_occupancy(share, depth, np.exp(log_m))) ** 2).sum()

    grid = np.linspace(np.log(1e-6), 0, 60)
    best = int(np.argmin([loss(g) for g in grid]))
    bounds = grid[max(best - 1, 0)], grid[min(best + 1, 59)]
    log_m = optimize.minimize_scalar(loss, bounds=bounds, method="bounded", options={"xatol": 1e-8}).x
    predicted = expected_occupancy(share, depth, np.exp(log_m))
    total = ((occupancy - occupancy.mean()) ** 2).sum()
    # The same pool sampled at random, without any limit to dispersal
    random = stats.binom.sf(0, depth, share)
    return {
        "m": float(np.exp(log_m)),
        "r2": 1 - loss(log_m) / total,
        "r2_random": 1 - ((occupancy - random) ** 2).sum() / total,
        "seen": seen,
        "share": share,
        "occupancy": occupancy,
        "predicted": predicted,
    }


def wilson(p, n, level=0.95):
    z = stats.norm.ppf((1 + level) / 2)
    middle = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z / (1 + z**2 / n) * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))
    return middle - half, middle + half
