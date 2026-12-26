"""Pictures of a distance matrix: principal coordinates and non-metric scaling."""

from __future__ import annotations

import numpy as np
from scipy.optimize import isotonic_regression, minimize


def gower(distance: np.ndarray) -> np.ndarray:
    """-D^2 / 2 with row and column means taken out: the cross products of the points behind the distances."""
    square = -0.5 * np.asarray(distance, float) ** 2
    return square - square.mean(axis=0) - square.mean(axis=1, keepdims=True) + square.mean()


def pcoa(distance: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(coordinates on every axis with a positive eigenvalue, each axis' share of their sum).

    Distances such as Bray-Curtis are not Euclidean and leave negative eigenvalues, which no axis can show.
    """
    values, vectors = np.linalg.eigh(gower(distance))
    values, vectors = values[::-1], vectors[:, ::-1]
    keep = values > 1e-9 * max(values[0], 1e-300)
    values, vectors = values[keep], vectors[:, keep]
    return _facing(vectors * np.sqrt(values)), values / values.sum()


def _facing(points: np.ndarray) -> np.ndarray:
    """An axis may point either way; its largest value is made positive, so that a rerun looks the same."""
    if not points.size:
        return points
    largest = np.abs(points).round(9).argmax(axis=0)
    return points * np.where(points[largest, np.arange(points.shape[1])] < 0, -1.0, 1.0)


def nmds(distance: np.ndarray, axes: int = 2, starts: int = 20, seed: int = 1) -> tuple[np.ndarray, float]:
    """(coordinates, Kruskal's stress 1) of the best of up to ``starts`` runs, the first from the principal
    coordinates and the others from random places; three runs that end at the same stress are enough. Tied
    distances may come apart, as in vegan's monoMDS."""
    distance = np.asarray(distance, float)
    count = len(distance)
    first, second = np.triu_indices(count, 1)
    wanted = distance[first, second]
    rng = np.random.default_rng(seed)

    def stress(flat):
        points = flat.reshape(count, axes)
        gap = points[first] - points[second]
        length = np.sqrt((gap**2).sum(axis=1)) + 1e-12
        order = np.lexsort((length, wanted))
        fitted = np.empty_like(length)
        fitted[order] = isotonic_regression(length[order]).x
        off, total = length - fitted, (length**2).sum()
        value = np.sqrt((off**2).sum() / total)
        push = ((off - value**2 * length) / (total * max(value, 1e-12)) / length)[:, None] * gap
        slope = np.zeros_like(points)
        np.add.at(slope, first, push)
        np.add.at(slope, second, -push)
        return value, slope.ravel()

    best, agree = None, 0
    for attempt in range(max(1, starts)):
        begin = rng.standard_normal((count, axes))
        if attempt == 0:
            known = pcoa(distance)[0][:, :axes]
            begin[:, : known.shape[1]] = known
        begin /= np.sqrt((begin**2).mean()) or 1.0
        run = minimize(
            stress,
            begin.ravel(),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 2000, "ftol": 1e-12, "gtol": 1e-9},
        )
        if best is None or run.fun < best.fun - 1e-5:
            best, agree = run, 1
        elif run.fun < best.fun + 1e-5:
            agree += 1
        if agree == 3:
            break
    points = best.x.reshape(count, axes)
    points = points - points.mean(axis=0)
    # The picture may be turned and stretched at will: longest direction first, unit mean square.
    points = points @ np.linalg.svd(points, full_matrices=False)[2].T
    return _facing(points / np.sqrt((points**2).mean())), float(best.fun)
