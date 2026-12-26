"""A random forest judged only by samples it has never seen.

- Nested cross-validation: the outer folds give the score. Inside each training part, inner folds choose how
  many features a split may look at (mtry), and which features are common enough to be used is decided there.
- Samples of one block are never divided between training and test.
- Every tree is grown on a bootstrap sample with equally many samples of each group (Chen, Liaw & Breiman
  2004), so that a large group is not favoured.
- Importance is permutation importance on the samples left out. Its expected value is computed exactly: what
  the forest predicts when a feature takes the value it has in another sample, over all those samples.

A target is a matrix of samples x columns: one column of 0 and 1 for every group, or a single column with the
number to predict. Least squares on such columns splits exactly as the Gini index does.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import sklearn
from sklearn.tree import DecisionTreeRegressor

GRID = (1, 2.5, 6)  # mtry, in units of the square root of the number of features
INNER = 3  # folds that choose it
PREVALENCE = 0.1  # a feature has to occur in this share of the training samples
OTHERS = 60  # at most so many samples lend their values to the importance
TOP = 10


@dataclass
class Run:
    """One nested cross-validation."""

    prediction: np.ndarray  # shaped like the target: votes for the groups, or the number
    centre: np.ndarray  # mean of the training samples: the guess without any community data
    fold: np.ndarray
    kept: list[int]  # features used, per fold
    mtry: list[int]
    importance: np.ndarray | None  # of every feature; adds up over the folds
    top: np.ndarray | None  # in how many of the models a feature is among the first TOP


def deal(target, blocks, count, rng):
    """Fold of every sample: whole blocks, and the groups (or the range of values) spread over the folds."""
    n, fold = len(target), np.empty(len(target), int)
    if blocks is not None:
        names, place = np.unique(blocks, return_inverse=True)
        parts = target
        if target.shape[1] == 1:
            parts = np.column_stack([np.ones(n), (target - target.mean()) / (target.std() or 1)])
        best = math.inf
        for _ in range(20):
            trial = (rng.permutation(len(names)) % count)[place]
            held = np.array([parts[trial == k].sum(axis=0) for k in range(count)])
            uneven = ((held - held.mean(axis=0)) ** 2).sum()
            if uneven < best - 1e-9:
                best, fold = uneven, trial
    elif target.shape[1] > 1:
        order = np.lexsort((rng.random(n), target.argmax(axis=1)))
        fold[order] = np.arange(n) % count
    else:
        order = np.lexsort((rng.random(n), target[:, 0]))
        for start in range(0, n, count):
            part = order[start : start + count]
            fold[part] = rng.permutation(count)[: len(part)]
    return fold


def grow(x, target, mtry, trees, rng):
    """The trees of one forest; ``x`` is float32 with samples in rows."""
    n, forest, target = len(x), [], np.ascontiguousarray(target)
    groups = target.shape[1] > 1
    members = [m for m in (np.flatnonzero(column) for column in target.T) if len(m)] if groups else []
    size = min(map(len, members), default=0)
    state = np.random.RandomState(rng.integers(2**32))
    with sklearn.config_context(assume_finite=True, skip_parameter_validation=True):
        for _ in range(trees):
            if groups:
                drawn = np.concatenate([m[rng.integers(len(m), size=size)] for m in members])
            else:
                drawn = rng.integers(n, size=n)
            weight = np.bincount(drawn, minlength=n).astype(float)
            tree = DecisionTreeRegressor(max_features=mtry, random_state=state)  # grown to the end
            forest.append(tree.fit(x, target, weight, check_input=False).tree_)
    return forest


def predict(forest, x):
    return sum(tree.value[tree.apply(x), :, 0] for tree in forest) / len(forest)


def choose_mtry(x, target, blocks, trees, rng):
    """The mtry with the smallest squared error in the inner folds. For groups that is the error of the
    votes, a finer measure than right or wrong."""
    grid = sorted({min(x.shape[1], max(1, round(k * math.sqrt(x.shape[1])))) for k in GRID})
    if len(grid) == 1:
        return grid[0]
    if blocks is not None and len(np.unique(blocks)) < INNER:
        blocks = None
    fold, loss = deal(target, blocks, INNER, rng), np.zeros(len(grid))
    for k in range(INNER):
        train, test = fold != k, fold == k
        for i, mtry in enumerate(grid):
            guess = predict(grow(x[train], target[train], mtry, trees, rng), x[test])
            loss[i] += ((guess - target[test]) ** 2).sum()
    return grid[int(np.argmin(loss))]


def replaced(tree, rows, others):
    """What a tree predicts for ``rows`` when one feature takes the values it has in ``others``.

    Returns the features the tree looks at, whether each row reaches each leaf if that feature allows it, and
    whether the feature allows it with the value of each other sample: features x samples x leaves.
    """
    left, right = tree.children_left, tree.children_right
    inner, leaves = np.flatnonzero(left >= 0), np.flatnonzero(left < 0)
    # Nodes are numbered depth first: from a node to its right child lies everything on its left side.
    end = np.empty(tree.node_count, int)
    end[0] = tree.node_count
    for a in inner:
        end[left[a]], end[right[a]] = right[a], end[a]
    turn = right[inner][:, None]
    on_left = (leaves > inner[:, None]) & (leaves < turn)
    on_right = (leaves >= turn) & (leaves < end[inner][:, None])
    features, place = np.unique(tree.feature[inner], return_inverse=True)
    member = np.eye(len(features))[:, place]

    def broken(x):  # how many conditions on the way to a leaf a sample breaks, by feature
        goes_left = x[:, tree.feature[inner]] <= tree.threshold[inner]
        breaks = np.where(goes_left[:, :, None], on_right, on_left).astype(float)
        return np.einsum("fa,sal->fsl", member, breaks)

    mine = broken(rows)
    return features, mine == mine.sum(axis=0), broken(others) == 0, tree.value[leaves, :, 0]


def importance(forest, rows, target, others):
    """Features x rows: votes lost by the right group, or the increase of the squared error."""
    out, guess = np.zeros((rows.shape[1], len(rows))), predict(forest, rows)
    if target.shape[1] > 1:
        own = target.argmax(axis=1)
        for tree in forest:
            if tree.node_count > 1:
                features, reaches, allows, value = replaced(tree, rows, others)
                votes = np.einsum("frl,fl,lr->fr", reaches, allows.mean(axis=1), value[:, own])
                out[features] += tree.value[tree.apply(rows), own, 0] - votes
        return out / len(forest)
    change = {}
    for tree in forest:
        if tree.node_count > 1:
            features, reaches, allows, value = replaced(tree, rows, others)
            new = (reaches * value[:, 0]) @ allows.transpose(0, 2, 1)
            for f, g in zip(features, (new - tree.value[tree.apply(rows), 0]) / len(forest)):
                change[f] = change.get(f, 0) + g
    error = guess - target
    for f, g in change.items():
        out[f] = ((error + g) ** 2).mean(axis=1) - error[:, 0] ** 2
    return out


def run(x, target, blocks, count, trees, seed, explain=True):
    """One nested cross-validation of ``target`` on ``x`` (float32, samples x features)."""
    rng = np.random.default_rng(seed)
    n, p = x.shape
    if blocks is not None:
        count = min(count, len(np.unique(blocks)))
    fold = deal(target, blocks, count, rng)
    prediction, centre, kept, chosen = np.zeros(target.shape), np.zeros(target.shape), [], []
    total, top = np.zeros(p), np.zeros(p)
    for k in range(count):
        train, test = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
        least = max(2, math.ceil(PREVALENCE * len(train)))
        common = np.flatnonzero((x[train] > 0).sum(axis=0) >= least)
        known, new = x[np.ix_(train, common)], x[np.ix_(test, common)]
        inside = None if blocks is None else blocks[train]
        mtry = choose_mtry(
            known, target[train], inside, max(trees // 3, 5), rng
        )  # a third is enough to choose
        forest = grow(known, target[train], mtry, trees, rng)
        prediction[test], centre[test] = predict(forest, new), target[train].mean(axis=0)
        kept.append(len(common))
        chosen.append(mtry)
        if explain:
            others = known if len(known) <= OTHERS else known[rng.choice(len(known), OTHERS, replace=False)]
            part = importance(forest, new, target[test], others) @ sample_weights(target)[test]
            total[common] += part
            first = np.argsort(-part, kind="stable")[:TOP]
            top[common[first[part[first] > 0]]] += 1
    if target.shape[1] == 1:
        total /= ((target - centre) ** 2).sum()
    return Run(prediction, centre, fold, kept, chosen, total if explain else None, top if explain else None)


def several(tables, target, blocks, count, trees, seed):
    """Mean score over one run for each of ``tables``, and the largest mean importance of any feature."""
    runs = [run(x, target, blocks, count, trees, (*seed, r)) for r, x in enumerate(tables)]
    largest = np.mean([one.importance for one in runs], axis=0).max()
    return float(np.mean([score(one, target) for one in runs])), float(largest)


def sample_weights(target):
    """Every group counts the same however many samples it has; with numbers every sample counts 1."""
    if target.shape[1] == 1:
        return np.ones(len(target))
    return target @ (1 / target.sum(axis=0)) / target.shape[1]


def credit(votes):
    """1 for the group with most votes; m groups with equally many get 1/m each."""
    first = votes >= votes.max(axis=1, keepdims=True) - 1e-9
    return first / first.sum(axis=1, keepdims=True)


def score(result, target):
    """Balanced accuracy, or the share of the squared error of guessing the mean that the forest takes away."""
    if target.shape[1] > 1:
        return float((credit(result.prediction) * target).sum(axis=1) @ sample_weights(target))
    return float(1 - ((target - result.prediction) ** 2).sum() / ((target - result.centre) ** 2).sum())
