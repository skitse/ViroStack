"""What the samples are independent of, and which comparisons that allows.

- independent_samples: the tables a module goes on with, and what the reader has to know about the design;
- copies: samples whose numbers are the same throughout, one sample entered twice;
- merge_replicates: repeated cores or repeated sequencing of one plot become one sample;
- block_kind: whether a block column crosses the groups, or names the plots themselves;
- Relabelings: every way to hand the group labels round that the design allows, and the smallest p value
  they can give, so that a design too small to reach 0.05 is called that, not "no difference";
- group_sums: the sum of squares between groups, after blocks, for one number per sample or a distance matrix.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Iterator, Sequence

import numpy as np
import pandas as pd

import community as c
from community.text import both, names, quoted

NONE, CROSSED, NESTED = "none", "crossed", "nested"


@dataclass
class Samples:
    """``block`` is None unless it crosses the groups; ``notes`` belong under the limits of the summary."""

    abundance: pd.DataFrame
    groups: pd.DataFrame
    labels: pd.Series
    block: pd.Series | None
    notes: list[dict[str, str]]


def independent_samples(
    abundance: pd.DataFrame,
    groups: pd.DataFrame,
    group: str,
    block: str | None = None,
    unit: str | None = None,
    counts: bool = True,
) -> Samples:
    """Merge repeats of one plot, keep a block only if it is one, and say what the groups table gives away.

    ``unit`` names the column that tells which samples repeat each other. A ``block`` whose every value occurs
    in one group only is such a column too, whatever it was called, and is treated as one.
    """
    labels, notes = c.group_labels(groups, group), []
    for name in (block, unit):
        if name == group:
            raise c.TableError(f"{name!r} is the grouping column; block and unit have to be other columns")
    abundance, groups = _without_copies(abundance, groups, [group, block, unit], notes)
    labels = groups[group]
    cells = None if block is None else c.group_labels(groups, block)
    kind = block_kind(labels, cells)
    if kind == NESTED and unit is None:
        unit = block
        notes.append(
            both(
                f"{block} 列的每个取值只出现在一个组里，所以它不是区组，而是同一块地的重复取样。",
                f"Every value of {block} occurs in one group only, so it names plots sampled repeatedly, "
                "not blocks.",
            )
        )
    elif kind == NONE and block is not None:
        notes.append(
            both(
                f"{block} 列的每个取值只有一个样品，不能当区组，检验没有用它。",
                f"Every value of {block} has a single sample; it cannot serve as a block and was not used.",
            )
        )
    if kind != CROSSED:
        block = None
    if unit is not None:
        before = abundance.shape[1]
        repeats = c.group_labels(groups, unit).value_counts()
        same = [group] if block is None else [group, block]
        abundance, groups = merge_replicates(abundance, groups, unit, same, counts)
        labels = groups[group]
        after = abundance.shape[1]
        if after < before:
            notes.append(
                both(
                    f"{unit} 列相同的样品是同一块地的重复，不能当独立样品：已把 {before} 个样品合并成 {after} 个"
                    f"（{'reads 相加' if counts else '取平均'}），所有检验以合并后的样品为单位。",
                    f"Samples with the same {unit} repeat one plot and are not independent: {before} samples "
                    f"were merged into {after} ({'reads added' if counts else 'averaged'}), and every test "
                    "counts those.",
                )
            )
            if repeats.nunique() > 1:
                few, many = repeats.min(), repeats.max()
                notes.append(
                    both(
                        f"各块地合并的样品数不一样（{few} 到 {many} 个）。合并得多的那些会显得种类更多，"
                        "这和分组无关；最好每块地取一样多的样品。",
                        f"The plots were merged from unequal numbers of samples ({few} to {many}). Those with more "
                        "look richer for that reason alone; sample every plot equally often.",
                    )
                )
    if block is not None:
        kinds = groups[group].groupby(groups[block].to_numpy(), sort=False).nunique()
        alone = [name for name, count in kinds.items() if count < 2]
        if alone:
            notes.append(
                both(
                    f"区组 {names(alone)} 里只有一个组的样品，区组内没有可比的对象，这些样品对组间比较没有贡献。",
                    f"Blocks with samples of one group only add nothing to the comparison: {names(alone, zh=False)}.",
                )
            )
    twins = [name for name in same_split(groups, group) if name != unit]
    if twins:
        notes.append(
            both(
                f"{names(twins)} 列和分组完全重合。如果它是批次、地点或采样时间，组间的差异也可能来自它，"
                "这份数据分不开。",
                f"{names(twins, zh=False)} splits the samples exactly as the groups do. If it is a batch, a site "
                "or a date, a difference between groups may as well come from it; these data cannot tell.",
            )
        )
    if unit is None:
        for name in possible_repeats(groups, group):
            notes.append(
                both(
                    f"{name} 列里同一个取值有多个样品，而且只在一个组里出现。如果它们是同一块地的重复取样，"
                    f"就不是独立样品，现在的 p 值会偏小；请加 --set unit={name} 重跑。",
                    f"Several samples share a value of {name}, each value in one group only. If these are "
                    f"repeats of one plot they are not independent and the p values here are too small: run "
                    f"again with --set unit={name}.",
                )
            )
    if block is None and unit is None:
        for name in possible_blocks(groups, group):
            notes.append(
                both(
                    f"{name} 列的每个取值在两个以上的组里都有。如果它是区组或地点，加 --set block={name} "
                    "重跑，比较会更准。",
                    f"Every value of {name} occurs in more than one group. If it is a block or a site, "
                    f"--set block={name} makes the comparison more precise.",
                )
            )
    return Samples(abundance, groups, labels, None if block is None else groups[block], notes)


def copies(abundance: pd.DataFrame) -> list[list[str]]:
    """Sets of samples that agree in every number. Two sequenced samples never do; ten features are asked
    for, so that a small table does not match by chance."""
    values = abundance.to_numpy()
    same: dict[bytes, list[str]] = {}
    for name, cells in zip(abundance.columns, values.T):
        if (cells > 0).sum() >= 10:
            same.setdefault(np.ascontiguousarray(cells).tobytes(), []).append(name)
    return [members for members in same.values() if len(members) > 1]


def _without_copies(abundance, groups, columns, notes):
    drop = []
    for same in copies(abundance):
        for column in columns:
            if column is not None and c.group_labels(groups, column)[same].nunique() > 1:
                raise c.TableError(
                    f"samples {', '.join(same)} have exactly the same numbers but differ in {column!r}: one "
                    "sample was entered twice; correct the abundance table"
                )
        drop += same[1:]
        notes.append(
            both(
                f"{names(same)} 的数据一模一样，是同一份数据重复录入，只算一个样品（留下 {quoted(same[0])}）。",
                f"{names(same, zh=False)} have exactly the same numbers: one sample entered more than once. Only "
                f"{quoted(same[0], zh=False)} was kept.",
            )
        )
    return abundance.drop(columns=drop), groups.drop(index=drop)


def merge_replicates(
    abundance: pd.DataFrame, groups: pd.DataFrame, column: str, same: Sequence[str], counts: bool = True
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Samples sharing a value of ``column`` become one sample, named by that value.

    Reads are added (``counts``) or shares averaged. The columns in ``same`` (grouping, block) must agree
    within a unit. Other columns of the groups table: numbers are averaged, text that differs is joined.
    """
    units = c.group_labels(groups, column)
    for name in same:
        kinds = c.group_labels(groups, name).groupby(units.to_numpy(), sort=False).unique()
        for unit, values in kinds.items():
            if len(values) > 1:
                raise c.TableError(
                    f"groups column {column!r}: {unit!r} has samples of more than one {name} "
                    f"({', '.join(values)}). Give every plot its own name; a name that comes back in each "
                    "group is a block, not a repeated sample"
                )
    order = list(dict.fromkeys(units))
    joined = abundance.T.groupby(units.to_numpy(), sort=False)
    merged = (joined.sum() if counts else joined.mean()).T[order]
    merged.index.name = abundance.index.name
    rows = {}
    for unit in order:
        rows[unit] = {name: _one_value(groups.loc[units == unit, name]) for name in groups.columns}
    return merged, pd.DataFrame.from_dict(rows, orient="index", columns=groups.columns).rename_axis("sample")


def _one_value(cells: pd.Series) -> str:
    values = list(dict.fromkeys(cells))
    if len(values) == 1:
        return values[0]
    known = [v for v in values if v not in c.MISSING]
    number = pd.to_numeric(cells[~cells.isin(c.MISSING)], errors="coerce")
    if len(number) and number.notna().all():
        return repr(float(number.mean()))
    return " / ".join(known)


def block_kind(labels: pd.Series, block: pd.Series | None) -> str:
    """``crossed``: a block holds several groups, so groups can be compared inside it. ``nested``: every
    block holds one group and several samples, so the block is the plot and its samples are repeats of it.
    ``none``: no block column, or one that gives every sample its own name."""
    if block is None:
        return NONE
    table = pd.crosstab(block.to_numpy(), labels.to_numpy())
    if ((table > 0).sum(axis=1) > 1).any():
        return CROSSED
    return NESTED if (table.sum(axis=1) > 1).any() else NONE


def same_split(groups: pd.DataFrame, column: str) -> list[str]:
    """Other columns that split the samples exactly as ``column`` does: the two cannot be told apart."""
    wanted = pd.factorize(groups[column])[0]
    return [
        name
        for name in groups.columns
        if name != column and np.array_equal(pd.factorize(groups[name])[0], wanted)
    ]


def _codes(cells: pd.Series) -> bool:
    """Could these cells name plots or blocks? Text and whole numbers can, measurements cannot."""
    number = pd.to_numeric(cells, errors="coerce")
    measured = number.notna().all() and (number != np.floor(number)).any()
    return not (cells.isin(c.MISSING).any() or measured)


def possible_repeats(groups: pd.DataFrame, column: str) -> list[str]:
    """Columns whose values each occur in one group only and in several samples: perhaps the plots."""
    return [
        name
        for name in groups.columns
        if name != column
        and _codes(groups[name])
        and groups[name].nunique() > groups[column].nunique()
        and block_kind(groups[column], groups[name]) == NESTED
    ]


def possible_blocks(groups: pd.DataFrame, column: str) -> list[str]:
    """Columns whose every value occurs in several groups: perhaps blocks or sites."""
    found = []
    for name in groups.columns:
        if name != column and _codes(groups[name]) and groups[name].nunique() > 1:
            if (groups[column].groupby(groups[name].to_numpy()).nunique() > 1).all():
                found.append(name)
    return found


class Relabelings:
    """The group labels as given (row 0 of ``codes``) and every other allocation the design allows.

    Labels move only inside a block. When there are no more than ``limit`` allocations all of them are used
    and the p value is exact; otherwise ``limit`` random ones are drawn.
    """

    def __init__(self, labels: pd.Series, block: pd.Series | None = None, limit: int = 9999, seed: int = 1):
        self.names = list(dict.fromkeys(labels))
        lookup = {name: i for i, name in enumerate(self.names)}
        observed = np.array([lookup[name] for name in labels])
        self.blocks = np.zeros(len(observed), int) if block is None else pd.factorize(block)[0]
        members = [np.flatnonzero(self.blocks == b) for b in range(self.blocks.max() + 1)]
        self.table = np.array([np.bincount(observed[m], minlength=len(self.names)) for m in members])
        self.total = math.prod(_arrangements(row) for row in self.table)
        self.exact = self.total <= limit + 1
        if self.exact:
            choices = [list(_spread(row)) for row in self.table]
            codes = np.empty((self.total, len(observed)), int)
            for i, parts in enumerate(itertools.product(*choices)):
                for m, part in zip(members, parts):
                    codes[i, m] = part
            first = int(np.flatnonzero((codes == observed).all(axis=1))[0])
            codes[[0, first]] = codes[[first, 0]]
        else:
            rng = np.random.default_rng(seed)
            codes = np.repeat(observed[None], limit + 1, axis=0)
            for m in members:
                if len(m) > 1:
                    codes[1:, m] = rng.permuted(codes[1:, m], axis=1)
        self.codes = codes

    @property
    def smallest_p(self) -> float:
        """The p value of the strongest possible result, for a statistic that ignores the groups' names."""
        return max(_smallest_p(self.table), 0.0 if self.exact else 1 / len(self.codes))

    def missing(self, level: float = 0.05) -> int:
        """How much the design lacks before p < ``level`` is possible: samples more in every group or, with
        blocks, blocks more that hold one sample of each group."""
        table, more = self.table, 0
        while _smallest_p(table) >= level:
            more += 1
            table = table + 1 if len(self.table) == 1 else np.vstack([table, np.ones_like(table[:1])])
        return more

    def p_value(self, statistic: np.ndarray) -> float:
        """Share of allocations at least as extreme as the observed one, which is row 0 and counts itself."""
        observed = statistic[0]
        if not np.isfinite(observed):
            return math.nan
        slack = 1e-9 * max(abs(observed), np.nanmax(np.abs(statistic)), 1e-300)
        return float((statistic >= observed - slack).mean())


def _smallest_p(table: np.ndarray) -> float:
    columns = [tuple(column) for column in table.T]
    same = math.prod(math.factorial(columns.count(column)) for column in set(columns))
    return same / math.prod(_arrangements(row) for row in table)


def _arrangements(sizes: Sequence[int]) -> int:
    return math.factorial(int(sum(sizes))) // math.prod(math.factorial(int(n)) for n in sizes)


def _spread(sizes: Sequence[int]) -> Iterator[tuple[int, ...]]:
    """Every distinct order of ``sizes[g]`` copies of each code g."""
    if not sum(sizes):
        yield ()
        return
    for g, n in enumerate(sizes):
        if n:
            rest = list(sizes)
            rest[g] -= 1
            for tail in _spread(rest):
                yield (g, *tail)


def without_blocks(square: np.ndarray, blocks: np.ndarray) -> np.ndarray:
    """A matrix of cross products with the block means (one block: the overall mean) taken out of both sides."""
    member = (blocks[:, None] == np.unique(blocks)[None, :]).astype(float)
    keep = np.eye(len(blocks)) - member @ (member / member.sum(axis=0)).T
    return keep @ square @ keep


def group_sums(square: np.ndarray, relabelings: Relabelings) -> tuple[np.ndarray, float, int, int]:
    """(between-group sums of squares of every relabeling, their total after blocks, df groups, df residual).

    ``square`` is y y' for one number per sample, or the Gower matrix -D^2/2 of a distance matrix. Blocks are
    fitted first, so a group is judged against the variation inside blocks.
    """
    table = relabelings.table.astype(float)
    inner = without_blocks(square, relabelings.blocks)
    # What is left of the group indicators once the block means are out: the same for every relabeling.
    left = np.diag(table.sum(axis=0)) - table.T @ (table / table.sum(axis=1, keepdims=True))
    inverse = np.linalg.pinv(left, rcond=1e-10, hermitian=True)
    df_group = int(np.linalg.matrix_rank(left, tol=1e-8 * max(table.sum(), 1), hermitian=True))
    df_left = len(square) - len(table) - df_group
    sums = np.empty(len(relabelings.codes))
    kinds = np.arange(len(relabelings.names))
    step = max(1, int(4e7 / (len(kinds) * len(square))))  # allocations at a time: at most 0.3 GB
    for start in range(0, len(sums), step):
        codes = relabelings.codes[start : start + step]
        member = (codes[:, None, :] == kinds[None, :, None]).astype(float)
        crossed = (member @ inner) @ member.transpose(0, 2, 1)
        sums[start : start + step] = np.einsum("pab,ab->p", crossed, inverse)
    return sums, float(np.trace(inner)), df_group, df_left


def holm(values: Sequence[float]) -> np.ndarray:
    """Holm-adjusted p values over the finite ones; a test that was not run (NaN) stays NaN."""
    p = np.asarray(values, float)
    out = np.full(p.shape, np.nan)
    known = np.flatnonzero(np.isfinite(p))
    order = known[np.argsort(p[known], kind="stable")]
    out[order] = np.minimum(np.maximum.accumulate(p[order] * np.arange(len(order), 0, -1)), 1.0)
    return out


def letters(names: Sequence[str], different: Sequence[tuple[str, str]]) -> dict[str, str]:
    """Compact letter display: two groups share a letter unless they are in ``different``.

    ``names`` in the order in which letters are handed out, usually highest mean first (insert and absorb,
    Piepho 2004).
    """
    sets = [frozenset(names)]
    for a, b in different:
        split = []
        for members in sets:
            split += [members - {a}, members - {b}] if {a, b} <= members else [members]
        unique = list(dict.fromkeys(split))
        sets = [s for s in unique if not any(s < other for other in unique)]
    rank = {name: i for i, name in enumerate(names)}
    sets.sort(key=lambda s: sorted(rank[name] for name in s))
    return {name: "".join(chr(97 + i) for i, s in enumerate(sets) if name in s) for name in names}
