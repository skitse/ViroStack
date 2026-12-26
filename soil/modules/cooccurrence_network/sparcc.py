"""Correlations between features of compositional data, and a threshold that chance does not reach.

The estimate is SparCC (Friedman & Alm 2012 PLoS Comput. Biol. 8:e1002687): from the variances of log-ratios,
assuming that most pairs are uncorrelated, the variances and correlations of the unseen absolute amounts are
solved for, strongly correlated pairs being set aside one by one. tests/ compares it with FastSpar.
"""

import numpy as np


def log_draws(counts, draws, rng):
    """draws x samples x features: log shares drawn from the Dirichlet posterior of the counts (prior 1)."""
    x = np.asarray(counts, dtype=float).T + 1.0
    gamma = rng.standard_gamma(np.broadcast_to(x, (draws, *x.shape)))
    gamma = np.maximum(gamma, 1e-300)
    return np.log(gamma) - np.log(gamma.sum(axis=2, keepdims=True))


def centre(logs, labels):
    """Take the mean of each group off every feature, so that differences between groups make no edges."""
    result = np.array(logs, dtype=float)
    for name in dict.fromkeys(labels):
        rows = np.flatnonzero(np.asarray(labels) == name)
        result[:, rows] -= result[:, rows].mean(axis=1, keepdims=True)
    return result


def equations(logs, lost=0):
    """(variances of the log-ratios, the matrix of the basis equations, its right-hand side)."""
    n, p = logs.shape
    x = logs - logs.mean(axis=0)
    cov = x.T @ x / (n - 1 - lost)
    diagonal = np.diag(cov)
    apart = diagonal[:, None] + diagonal - 2 * cov  # variances of the log-ratios
    np.fill_diagonal(apart, 0)
    m = np.ones((p, p)) + (p - 2) * np.eye(p)
    return apart, m, apart.sum(axis=1)


def sparcc(logs, rounds=10, strong=0.1, lost=0):
    """Correlation matrix from one table of log shares (samples x features).

    ``lost`` is the number of means already removed besides the overall one.
    """
    p = logs.shape[1]
    apart, m, total = equations(logs, lost)
    used = np.ones((p, p), dtype=bool)
    np.fill_diagonal(used, False)

    def solve():
        basis = np.maximum(np.linalg.solve(m, total), 1e-4)
        size = np.sqrt(basis)
        r = (basis[:, None] + basis - apart) / (2 * size[:, None] * size)
        np.fill_diagonal(r, 1)
        # A value beyond +-1 is not a correlation: the assumption failed for that pair, usually because one
        # feature was solved a variance near zero. Such a pair has no estimate, and must not pass for 1.
        return np.where(np.abs(r) > 1 + 1e-6, np.nan, np.clip(r, -1, 1))

    r = solve()
    for _ in range(rounds):
        left = np.where(used, np.nan_to_num(np.abs(r)), 0)
        i, j = np.unravel_index(left.argmax(), left.shape)
        # Three partners must remain for every feature, or its variance cannot be solved for.
        if left[i, j] <= strong or min(used[i].sum(), used[j].sum()) <= 3:
            break
        used[i, j] = used[j, i] = False
        for a, b in ((i, j), (j, i)):
            total[a] -= apart[a, b]
            m[a, b] -= 1
            m[a, a] -= 1
        r = solve()
    return r


def estimate(draws, lost=0):
    """Median over the draws; a pair most draws could not estimate stays not estimated (NaN)."""
    every = np.array([sparcc(x, lost=lost) for x in draws])
    missing = np.isnan(every)
    lost_pairs = missing.sum(axis=0) * 2 > len(draws)
    # Pairs no draw could estimate would make nanmedian complain; they are dropped either way.
    middle = np.nanmedian(np.where(missing & ~lost_pairs, np.nan, np.where(missing, 0.0, every)), axis=0)
    return np.where(lost_pairs, np.nan, middle)


def shuffled(draws, rng, labels=None):
    """Every feature permuted over the samples on its own (within groups when given), alike in all draws."""
    _, n, p = draws.shape
    order = np.empty((n, p), dtype=int)
    for rows in [np.arange(n)] if labels is None else groups_of(labels):
        order[rows] = rows[rng.permuted(np.tile(np.arange(len(rows)), (p, 1)), axis=1).T]
    return draws[:, order, np.arange(p)]


def groups_of(labels):
    labels = np.asarray(labels)
    return [np.flatnonzero(labels == name) for name in dict.fromkeys(labels)]


def null_sizes(draws, permutations, rng, labels=None, lost=0):
    """permutations x pairs: |r| after the features were shuffled."""
    pairs = np.triu_indices(draws.shape[2], 1)
    return np.array(
        [np.abs(estimate(shuffled(draws, rng, labels), lost)[pairs]) for _ in range(permutations)]
    )


def threshold(observed, null, level):
    """Smallest |r| at which the pairs expected by chance are at most ``level`` of the pairs found.

    Pairs with no estimate, in the shuffled tables as well as in this one, take no part and get no q.
    Returns (limit, expected false share at the limit, q value of every pair).
    """
    size = np.abs(observed)
    pool = np.sort(null[~np.isnan(null)].ravel())
    q = np.full(len(size), np.nan)
    here = np.flatnonzero(~np.isnan(size))
    if not len(pool) or not len(here):
        return np.inf, np.nan, q
    order = here[np.argsort(-size[here], kind="stable")]
    found = np.arange(1, len(order) + 1)
    beyond = len(pool) - np.searchsorted(pool, size[order] - 1e-12)
    chance = (beyond + 1) / (len(null) + 1)  # pairs expected by chance in one table
    share = np.minimum(chance / found, 1)
    share = np.minimum.accumulate(share[::-1])[::-1]
    q[order] = share
    good = np.flatnonzero(share <= level)
    limit = float(size[order][good[-1]]) if len(good) else np.inf
    return limit, float(share[good[-1]]) if len(good) else np.nan, q
