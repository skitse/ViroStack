"""Distance-based redundancy analysis and what is built on it, in terms of centred matrices.

dbRDA after McArdle & Anderson 2001 (Ecology 82:290), permutation of residuals under the reduced model as in
vegan, adjusted R2 after Peres-Neto et al. 2006 (Ecology 87:2614), forward selection with two stopping
rules after Blanchet et al. 2008 (Ecology 89:2623), spatial eigenvectors after Dray et al. 2006 (Ecol. Modell.
196:483). tests/ compares the numbers with vegan.
"""

from dataclasses import dataclass

import numpy as np


def bray_curtis(share):
    """Samples x samples from a features x samples matrix of shares."""
    x = np.asarray(share, dtype=float).T
    total = x.sum(axis=1)
    apart = np.array([np.abs(x - row).sum(axis=1) for row in x])
    return apart / (total[:, None] + total)


def gower(distance):
    """Double-centred -d^2/2; its trace is the total variation."""
    a = -0.5 * np.asarray(distance) ** 2
    return a - a.mean(axis=0) - a.mean(axis=1)[:, None] + a.mean()


def basis(x, given=None):
    """Orthonormal columns spanning the centred ``x`` after removing ``given`` (already orthonormal)."""
    x = np.asarray(x, dtype=float).reshape(len(x), -1)
    x = x - x.mean(axis=0)
    size = np.sqrt((x**2).sum(axis=0))
    x = x[:, size > 0] / size[size > 0]
    if given is not None and given.shape[1]:
        x = x - given @ (given.T @ x)
        x = x - given @ (given.T @ x)
    u, s, _ = np.linalg.svd(x, full_matrices=False)
    return u[:, s > 1e-7]


def shuffle_rows(n, blocks, times, rng):
    """times x n row orders; with blocks, samples move only within their block."""
    order = np.tile(np.arange(n), (times, 1))
    if blocks is None:
        return rng.permuted(order, axis=1)
    for block in dict.fromkeys(blocks):
        place = np.flatnonzero(np.asarray(blocks) == block)
        order[:, place] = rng.permuted(order[:, place], axis=1)
    return order


@dataclass
class Fit:
    r2: float  # share of the total variation, over and above the conditions
    adjusted: float  # the same, adjusted (semi-partial when there are conditions)
    f: float
    p: float
    df: int
    residual_df: int


def explained(q, g):
    return float(np.einsum("ij,ik,kj->", q, g, q)) if q.shape[1] else 0.0


def adjusted_r2(q, g):
    """Of a whole set of terms, without conditions."""
    n, m = q.shape
    return 1 - (1 - explained(q, g) / np.trace(g)) * (n - 1) / (n - m - 1) if n - m - 1 > 0 else np.nan


@dataclass
class Space:
    """What a test needs so that nearness alone does not pass for an effect."""

    vectors: np.ndarray  # orthonormal spatial patterns, of every scale, spanning all samples
    signs: np.ndarray  # surrogates x patterns, +1 or -1
    terms: np.ndarray  # the coordinates and patterns that the community follows; may have no column

    def surrogates(self, x):
        """Copies of ``x`` with the same spatial correlation but otherwise unrelated to it.

        Moran spectral randomisation, singleton form (Wagner & Dray 2015 Methods Ecol. Evol. 6:1169): the
        part of x in every spatial pattern keeps its size and gets a random sign, the same for all columns.
        """
        part = self.vectors.T @ (x - x.mean(axis=0))
        return np.einsum("ij,bj,jk->bik", self.vectors, self.signs, part)


def spatial_p(x, g, space, given=None):
    """The larger p of two tests against surrogates: as it is, and with the community's own spatial terms held.

    Each alone is too lenient for some ranges of spatial correlation; needing both keeps false positives
    near the level (README.md has the simulation).
    """
    x = np.asarray(x, dtype=float).reshape(len(g), -1)
    copies, ps = space.surrogates(x), []
    held = [given]
    if space.terms.shape[1]:
        more = basis(space.terms, given)
        held.append(more if given is None else np.hstack([given, more]))
    for z in held:
        q = basis(x, z)
        if q.shape[1] == 0 or len(g) - 1 - q.shape[1] - (0 if z is None else z.shape[1]) < 1:
            return np.nan
        # The conditions and degrees of freedom are the same for all copies, so explained variation ranks them.
        e = g
        if z is not None:
            keep = np.eye(len(g)) - z @ z.T
            e = keep @ g @ keep
        found = explained(q, e)
        above = sum(explained(basis(copy, z), e) >= found * (1 - 1e-10) for copy in copies)
        ps.append((1 + above) / (len(copies) + 1))
    return max(ps)


def fit(x, g, orders, given=None, space=None):
    """Test ``x`` given the orthonormal conditions ``given``.

    ``orders`` are the permutations; with ``space`` the p value comes from spatial surrogates instead.
    """
    n = len(g)
    z = np.zeros((n, 0)) if given is None else given
    q = basis(x, z)
    df, left = q.shape[1], n - 1 - z.shape[1] - q.shape[1]
    if df == 0 or left < 1:
        return Fit(np.nan, np.nan, np.nan, np.nan, df, left)
    keep = np.eye(n) - z @ z.T
    e = keep @ g @ keep

    def ratio(rows):
        moved = q[rows]  # B x n x df: moving the rows of q is moving the residuals the other way
        up = np.einsum("bij,bij->b", moved, e @ moved)
        total = np.full(len(rows), np.trace(e))
        if z.shape[1]:
            back = z[rows]
            total = total - np.einsum("bij,bij->b", back, e @ back)
        return up, (up / df) / ((total - up) / left)

    up, f = ratio(np.arange(n)[None])
    if space is not None:
        p = spatial_p(x, g, space, given)
    else:
        above = 1
        for part in np.array_split(orders, max(1, len(orders) // 500)):
            above += int((ratio(part)[1] >= f[0] * (1 - 1e-10)).sum()) if len(part) else 0
        p = above / (len(orders) + 1)
    whole = adjusted_r2(np.hstack([z, q]), g)
    base = adjusted_r2(z, g) if z.shape[1] else 0.0
    r2 = up[0] / np.trace(g)
    return Fit(float(r2), float(whole - base), float(f[0]), p, df, left)


def variance_inflation(x):
    """1 / (1 - R2) of every column on the others."""
    x = np.asarray(x, dtype=float)
    result = []
    for j in range(x.shape[1]):
        q = basis(np.delete(x, j, axis=1)) if x.shape[1] > 1 else np.zeros((len(x), 0))
        y = basis(x[:, [j]])
        left = 1 - ((q.T @ y) ** 2).sum()
        result.append(1 / left if left > 1e-10 else np.inf)
    return np.array(result)


def forward(x, g, orders, alpha, given=None, most=None, space=None):
    """Columns of ``x`` chosen one by one, and why it stopped.

    Nothing is chosen unless all columns together are significant; then a column enters while it is
    significant itself and the adjusted R2 does not exceed that of all columns. The second rule starts with
    the second column: useless columns lower the adjusted R2 of all, so that the only useful one would
    otherwise be refused for doing better alone.
    """
    whole = fit(x, g, orders, given, space)
    if not whole.p <= alpha:
        return [], "global", whole
    chosen, left = [], list(range(x.shape[1]))
    most = x.shape[1] if most is None else most
    z = np.zeros((len(g), 0)) if given is None else given
    while left and len(chosen) < most:
        base = np.hstack([z, basis(x[:, chosen], z)]) if chosen else z
        gains = [explained(basis(x[:, [j]], base), g) for j in left]
        best = left[int(np.argmax(np.round(gains, 12)))]
        if not fit(x[:, [best]], g, orders, base, space).p <= alpha:
            return chosen, "p", whole
        if chosen and fit(x[:, [*chosen, best]], g, orders[:0], given).adjusted > whole.adjusted + 1e-12:
            return chosen, "r2", whole
        chosen.append(best)
        left.remove(best)
    return chosen, "all" if not left else "most", whole


def kilometres(latitude, longitude):
    """Great-circle distances."""
    lat, lon = np.radians(latitude), np.radians(longitude)
    h = np.sin((lat[:, None] - lat) / 2) ** 2
    h = h + np.cos(lat[:, None]) * np.cos(lat) * np.sin((lon[:, None] - lon) / 2) ** 2
    return 2 * 6371.0088 * np.arcsin(np.sqrt(np.clip(h, 0, 1)))


def longest_link(distance):
    """Longest edge of the minimum spanning tree: the reach that keeps all sites connected."""
    near, reached = distance[0].copy(), np.zeros(len(distance), dtype=bool)
    reached[0], longest = True, 0.0
    for _ in range(len(distance) - 1):
        near[reached] = np.inf
        nxt = int(np.argmin(near))
        longest = max(longest, float(near[nxt]))
        reached[nxt] = True
        near = np.minimum(near, distance[nxt])
    return longest


def spatial_terms(latitude, longitude):
    """East, north (km) and the eigenvectors of positive spatial correlation, broad to fine."""
    distance = kilometres(latitude, longitude)
    middle = np.radians(np.mean(latitude))
    east = np.radians(longitude - np.mean(longitude)) * np.cos(middle) * 6371.0088
    north = np.radians(latitude - np.mean(latitude)) * 6371.0088
    reach = longest_link(distance)
    if reach <= 0:
        return np.column_stack([east, north]), ["east", "north"]
    cut = np.where(distance > reach, 4 * reach, distance)
    np.fill_diagonal(cut, 4 * reach)
    values, vectors = np.linalg.eigh(gower(cut))
    order = [i for i in np.argsort(-values) if values[i] > 1e-6 * values.max()]
    vectors = vectors[:, order]
    vectors = vectors * np.where(vectors[np.abs(vectors).argmax(axis=0), range(len(order))] < 0, -1, 1)
    names = ["east", "north", *(f"mem{i + 1}" for i in range(len(order)))]
    return np.column_stack([east, north, vectors]), names


def spatial_patterns(latitude, longitude):
    """Orthonormal spatial patterns of every scale (the eigenvectors of either sign), n - 1 or fewer."""
    distance = kilometres(latitude, longitude)
    reach = longest_link(distance)
    cut = np.where(distance > reach, 4 * reach, distance)
    np.fill_diagonal(cut, 4 * reach)
    values, vectors = np.linalg.eigh(gower(cut))
    # The constant is also an eigenvector (value 0); every other one is at right angles to it.
    n = len(distance)
    centre = np.eye(n) - 1 / n
    ones = np.full(n, 1 / np.sqrt(n))
    keep = np.abs(vectors.T @ ones) < 1e-6
    if keep.sum() == n - 1:
        return vectors[:, keep]
    # Value 0 occurs more than once: rebuild that part without the constant.
    zero = np.abs(values) < 1e-8 * np.abs(values).max()
    rest = centre @ vectors[:, zero]
    u, size, _ = np.linalg.svd(rest, full_matrices=False)
    return np.hstack([vectors[:, ~zero], u[:, size > 1e-6]])


def ranks(values):
    """Average ranks of every column."""
    values = np.asarray(values, dtype=float)
    result = np.empty_like(values)
    for j in range(values.shape[1]):
        _, back, count = np.unique(values[:, j], return_inverse=True, return_counts=True)
        end = np.cumsum(count)
        result[:, j] = (end - (count - 1) / 2)[back]
    return result


def standard(values, blocks=None):
    """Columns with mean 0 (within each block) and length 1; a constant column becomes NaN."""
    values = np.asarray(values, dtype=float).copy()
    for block in [None] if blocks is None else dict.fromkeys(blocks):
        rows = slice(None) if block is None else np.asarray(blocks) == block
        values[rows] -= values[rows].mean(axis=0)
    size = np.sqrt((values**2).sum(axis=0))
    return values / np.where(size > 1e-9, size, np.nan)


def rank_correlations(x, y, orders, blocks=None):
    """Spearman of every column of x with every column of y (ranks centred within blocks), and its p."""
    a, b = standard(ranks(x), blocks), standard(ranks(y), blocks)
    r = a.T @ b
    above = np.ones(r.shape)
    for order in orders:
        above += np.abs(a[order].T @ b) >= np.abs(r) - 1e-12
    p = above / (len(orders) + 1)
    return r, np.where(np.isnan(r), np.nan, p)


def spatial_correlation_p(x, y, space):
    """P of the rank correlations of the columns of x with the single column y against spatial surrogates of y."""
    a, b = ranks(x), ranks(y)
    result = np.zeros(a.shape[1])
    for z in (np.zeros((len(a), 0)), basis(space.terms) if space.terms.shape[1] else None):
        if z is None:
            continue

        def clean(v):
            v = v - v.mean(axis=0)
            v = v - z @ (z.T @ v)
            size = np.sqrt((v**2).sum(axis=0))
            return v / np.where(size > 1e-9, size, np.nan)

        left = clean(a)
        r = np.abs(left.T @ clean(b))[:, 0]
        copies = clean(space.surrogates(b)[:, :, 0].T)
        above = (np.abs(left.T @ copies) >= r[:, None] - 1e-12).sum(axis=1)
        result = np.maximum(result, (1 + above) / (copies.shape[1] + 1))
    return result


def mantel(first, second, orders):
    """Rank Mantel statistic of two distance matrices and its two-sided p."""
    upper = np.triu_indices(len(first), 1)
    a = standard(ranks(np.asarray(first)[upper][:, None]))[:, 0]
    whole = np.zeros_like(np.asarray(first, dtype=float))
    whole[upper] = a
    whole = whole + whole.T
    b = standard(ranks(np.asarray(second)[upper][:, None]))[:, 0]
    r = float(a @ b)
    above = 1 + sum(abs(whole[np.ix_(o, o)][upper] @ b) >= abs(r) - 1e-12 for o in orders)
    return r, above / (len(orders) + 1)


def partition(parts, g):
    """Adjusted fractions for one to three sets of terms: {frozenset of set names: fraction}.

    The fraction of {A, B} is what A and B share and no other set has; it can be negative.
    """
    names = list(parts)

    def total(chosen):
        if not chosen:
            return 0.0
        return adjusted_r2(basis(np.hstack([parts[n] for n in chosen])), g)

    sizes = range(1, 2 ** len(names))
    sets = [frozenset(n for i, n in enumerate(names) if k >> i & 1) for k in sizes]
    result = {}
    for part in sets:
        # Inclusion and exclusion over the sets outside and inside the wanted region.
        others = [n for n in names if n not in part]
        value = 0.0
        inside = sorted(part, key=names.index)
        for k in range(2 ** len(inside)):
            taken = [n for i, n in enumerate(inside) if k >> i & 1]
            value += (-1) ** (len(taken) + 1) * total([*others, *taken])
        result[part] = value
    return result
