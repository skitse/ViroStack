"""Trees and the phylogenetic half of the framework: nearest relatives, beta-NTI, phylogenetic signal."""

import re
from pathlib import Path

import numpy as np

import community as c

TOKEN = re.compile(r"\[[^\]]*\]|'(?:[^']|'')*'|[(),:;]|[^\s(),:;\[\]']+")


class Tree:
    """Nodes with children listed before parents. Tips come first, in the order of ``tips``; the root is last."""

    def __init__(self, tips, parent, length):
        self.tips, self.parent, self.length = tips, parent, length


def read_tree(path):
    """(parents, lengths, names) of a Newick file; branch lengths are required, support values are ignored."""
    text = Path(path).read_text(encoding="utf-8-sig").strip()
    if not text.startswith("(") and not text.startswith("["):
        raise c.TableError(f"{path}: not a Newick tree (it should start with a bracket)")
    parent, length, name = [-1], [np.nan], [""]
    node, expect, closed = 0, "name", False
    for token in TOKEN.findall(text):
        if token.startswith("["):
            continue
        if token == "(":
            parent.append(node), length.append(np.nan), name.append("")
            node, expect = len(parent) - 1, "name"
        elif token == ",":
            if parent[node] < 0:
                raise c.TableError(f"{path}: brackets of the tree do not match")
            parent.append(parent[node]), length.append(np.nan), name.append("")
            node, expect = len(parent) - 1, "name"
        elif token == ")":
            node, expect = parent[node], "name"
            if node < 0:
                raise c.TableError(f"{path}: brackets of the tree do not match")
        elif token == ":":
            expect = "length"
        elif token == ";":
            closed = True
            break
        elif expect == "length":
            try:
                length[node] = float(token)
            except ValueError:
                raise c.TableError(f"{path}: branch length {token!r} is not a number") from None
            expect = "name"
        else:
            quoted = token.startswith("'")
            name[node] = token[1:-1].replace("''", "'") if quoted else (name[node] + " " + token).strip()
    if node != 0 or not closed:
        raise c.TableError(f"{path}: the tree is cut short or its brackets do not match")
    return np.array(parent), np.array(length), name


def load_tree(path, features):
    """The tree of the features it has, with everything else pruned; the features it lacks; negative branches.

    FastTree and RAxML write small negative branch lengths. They are read as zero, which shortens every
    distance through them, so their number is returned and the report names it.
    """
    parent, length, name = read_tree(path)
    inner = np.zeros(len(parent), bool)
    inner[parent[1:]] = True
    where = {}
    for node in np.flatnonzero(~inner):
        if name[node] in where:
            raise c.TableError(f"{path}: tip {name[node]!r} occurs twice")
        where[name[node]] = node
    tips = [f for f in features if f in where]
    if len(tips) < len(features):
        # Newick has no space: ape, FastTree and RAxML write one as an underscore and read it back as a
        # space, so a tip written that way is the feature whose name has the space, unless both are tips.
        named = set(features)
        for feature in features:
            written = str(feature).replace(" ", "_")
            if feature not in where and written != feature and written in where and written not in named:
                where[feature] = where[written]
        tips = [f for f in features if f in where]
    if len(tips) < 3:
        raise c.TableError(
            f"{path}: only {len(tips)} feature ids of the abundance table are tips of the tree; "
            "the names in both files must be the same (a space may be written as an underscore)"
        )
    if np.isnan(length[1:]).any():
        raise c.TableError(f"{path}: the tree has branches without a length; use a tree with branch lengths")
    negative = int((length[1:] < 0).sum())
    length = np.maximum(length, 0.0)
    length[0] = 0.0
    keep = np.zeros(len(parent), bool)
    for tip in tips:
        node = where[tip]
        while node >= 0 and not keep[node]:
            keep[node] = True
            node = parent[node]
    # Nodes are numbered parents first, so descending order puts children first.
    order = [where[t] for t in tips]
    order += [n for n in range(len(parent) - 1, -1, -1) if keep[n] and inner[n]]
    new = {old: i for i, old in enumerate(order)}
    lifted = np.array([new[parent[n]] if parent[n] >= 0 else -1 for n in order])
    return Tree(tips, lifted, length[order]), [f for f in features if f not in where], negative


def nearest(tree, present):
    """Distance from every tip to the nearest present tip; ``present`` is tips x cases."""
    size = len(tree.parent)
    tips = len(tree.tips)
    reach = np.full((size, present.shape[1]), np.inf, dtype=np.float32)
    reach[:tips][present] = 0
    length = tree.length.astype(np.float32)
    for node in range(size - 1):
        up = tree.parent[node]
        np.minimum(reach[up], reach[node] + length[node], out=reach[up])
    for node in range(size - 2, -1, -1):
        np.minimum(reach[node], reach[tree.parent[node]] + length[node], out=reach[node])
    return reach[:tips]


def turnover(tree, shares, shuffles=None):
    """Abundance-weighted beta-MNTD, samples x samples; with shuffles (tips x times), one matrix per shuffle.

    A shuffle moves whole features to other tips: abundances, richness and what the samples share stay as
    they are, and only who is related to whom changes.
    """
    if shuffles is None:
        shuffles = np.arange(len(tree.tips))[:, None]
    times, samples = shuffles.shape[1], shares.shape[1]
    moved = shares[shuffles]  # tips x times x samples
    near = nearest(tree, (moved > 0).reshape(len(shares), -1)).reshape(moved.shape)
    one_way = np.matmul(moved.transpose(1, 2, 0), near.transpose(1, 0, 2))
    assert one_way.shape == (times, samples, samples)
    return (one_way + one_way.transpose(0, 2, 1)) / 2


def nti(tree, shares, times, rng, strata=None):
    """(beta-MNTD, beta-NTI): how many null standard deviations the turnover lies from its null mean."""
    samples = shares.shape[1]
    shares = shares.astype(np.float32)
    observed = turnover(tree, shares)[0]
    batch = max(1, min(times, int(4e7 / (len(tree.parent) * samples))))
    total, squares, done = np.zeros((samples, samples)), np.zeros((samples, samples)), 0
    strata = np.zeros(len(shares), int) if strata is None else strata
    members = [np.flatnonzero(strata == s) for s in np.unique(strata)]
    while done < times:
        now = min(batch, times - done)
        shuffles = np.empty((len(shares), now), dtype=int)
        for rows in members:
            shuffles[rows] = rows[np.argsort(rng.random((len(rows), now)), axis=0)]
        gap = turnover(tree, shares, shuffles).astype(float) - observed
        total += gap.sum(axis=0)
        squares += (gap**2).sum(axis=0)
        done += now
    mean = total / times
    spread = np.sqrt(np.maximum(squares - times * mean**2, 0) / (times - 1))
    flat = spread <= 1e-6 * max(float(tree.length.sum()) / len(tree.parent), 1e-30)
    return observed, np.where(flat, np.nan, -mean / np.where(flat, 1, spread))


def distances(tree, chosen):
    """Path length between the chosen tips."""
    size, tips = len(tree.parent), len(tree.tips)
    depth = np.zeros(size)
    for node in range(size - 2, -1, -1):
        depth[node] = depth[tree.parent[node]] + tree.length[node]
    below = [[] for _ in range(size)]
    place = {t: i for i, t in enumerate(chosen)}
    for t in range(tips):
        below[t] = [place[t]] if t in place else []
    result = np.zeros((len(chosen), len(chosen)))
    for node in range(size - 1):
        up = tree.parent[node]
        mine = below[node]
        if mine and below[up]:
            block = np.ix_(below[up], mine)
            result[block] = -2 * depth[up]
        below[up] = below[up] + mine
        below[node] = []
    result = result + result.T
    own = depth[np.array(chosen)]
    result += own[:, None] + own[None, :]
    np.fill_diagonal(result, 0)
    return np.maximum(result, 0)


def signal(tree, chosen, traits, times, rng, classes=10):
    """Mantel correlogram: are relatives at each distance more alike in their traits than chance?

    Relatedness is only trusted over short distances, so the first class alone decides; its p is one-sided.
    ``traits`` has one row per chosen tip. The first class is widened until it holds one pair per feature.
    """
    apart = distances(tree, chosen)
    i, j = np.triu_indices(len(chosen), 1)
    d = apart[i, j]
    edges = np.linspace(0, d.max() * (1 + 1e-9), classes + 1)
    short = max(edges[1], np.sort(d)[min(len(chosen), len(d)) - 1])
    kept = [0.0, short, *[e for e in edges[2:] if e > short * (1 + 1e-9)]]
    group = np.clip(np.searchsorted(kept, d, side="left") - 1, 0, len(kept) - 2)
    count = np.bincount(group, minlength=len(kept) - 1)
    square = (traits**2).sum(axis=1)
    unlike = np.sqrt(np.maximum(square[:, None] + square[None, :] - 2 * traits @ traits.T, 0))
    values = unlike[i, j]
    mean, spread = values.mean(), values.std()
    if spread == 0:
        return None

    def correlations(order):
        sums = np.bincount(group, weights=unlike[order][:, order][i, j], minlength=len(count))
        n = len(values)
        with np.errstate(invalid="ignore", divide="ignore"):
            # Pearson correlation of likeness with membership in the class
            return (mean - sums / count) / spread * np.sqrt(count / (n - count))

    observed = correlations(np.arange(len(chosen)))
    null = np.array([correlations(rng.permutation(len(chosen))) for _ in range(times)])
    rows = []
    for k in range(len(count)):
        if count[k] in (0, len(values)):
            continue
        higher = (1 + (null[:, k] >= observed[k] - 1e-12).sum()) / (times + 1)
        lower = (1 + (null[:, k] <= observed[k] + 1e-12).sum()) / (times + 1)
        rows.append(
            {
                "distance_from": kept[k],
                "distance_to": kept[k + 1],
                "pairs": int(count[k]),
                "correlation": observed[k],
                "p": higher if k == 0 else min(1.0, 2 * min(higher, lower)),
            }
        )
    # Every pair in one class (a tree of zero-length branches, say) tells nothing about relatives.
    return rows or None
