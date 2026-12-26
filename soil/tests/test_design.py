"""Which samples are independent, and what a design can and cannot show."""

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import community as c  # noqa: E402
from community import design  # noqa: E402


def series(text):
    return pd.Series(list(text), index=[f"S{i}" for i in range(len(text))])


def table(**columns):
    size = len(next(iter(columns.values())))
    return pd.DataFrame(
        {k: list(v) for k, v in columns.items()}, index=[f"S{i}" for i in range(size)], dtype=str
    )


def test_samples_of_one_plot_are_added_up():
    abundance = pd.DataFrame(
        [[1.0, 2, 3, 4], [0, 5, 0, 1]], index=["f1", "f2"], columns=["S0", "S1", "S2", "S3"]
    )
    groups = table(use=["a", "a", "b", "b"], plot=["x", "x", "y", "z"], ph=["5", "7", "6", "NA"])
    merged, rows = design.merge_replicates(abundance, groups, "plot", ["use"])
    assert list(merged.columns) == ["x", "y", "z"] and merged.loc["f1"].tolist() == [3, 3, 4]
    assert rows.loc["x", "use"] == "a" and float(rows.loc["x", "ph"]) == 6 and rows.loc["z", "ph"] == "NA"
    shares, _ = design.merge_replicates(abundance, groups, "plot", ["use"], counts=False)
    assert shares.loc["f2", "x"] == 2.5


def test_a_plot_name_used_in_two_groups_is_refused_not_merged():
    groups = table(use="aabb", plot="xyxy")
    with pytest.raises(c.TableError, match="'x' has samples of more than one use"):
        design.merge_replicates(pd.DataFrame(np.ones((1, 4)), columns=groups.index), groups, "plot", ["use"])


@pytest.mark.parametrize(
    "block, kind", [("xyxy", "crossed"), ("xxyy", "nested"), ("wxyz", "none"), ("xyzx", "crossed")]
)
def test_kind_of_block(block, kind):
    assert design.block_kind(series("aabb"), series(block)) == kind


def test_a_block_that_names_plots_becomes_the_statistical_unit():
    groups = table(use="aaaabbbb", plot="wwxxyyzz")
    abundance = pd.DataFrame(np.arange(16.0).reshape(2, 8) + 1, columns=groups.index)
    data = design.independent_samples(abundance, groups, "use", block="plot")
    assert data.block is None and list(data.labels) == ["a", "a", "b", "b"]
    assert "合并成 4 个" in data.notes[1]["zh"]
    # Without being told, the module at least says that the samples may be repeats.
    data = design.independent_samples(abundance, groups, "use")
    assert data.abundance.shape[1] == 8 and "--set unit=plot" in data.notes[0]["en"]


def test_a_batch_that_equals_the_groups_is_named():
    groups = table(use="aabb", run="1122", ph=["5.1", "5.2", "6.3", "6.4"])
    data = design.independent_samples(pd.DataFrame(np.ones((1, 4)), columns=groups.index), groups, "use")
    assert len(data.notes) == 1 and data.notes[0]["zh"].startswith("run 列和分组完全重合")


@pytest.mark.parametrize(
    "labels, block, total, smallest",
    [
        ("aaabbb", None, 20, 2 / 20),  # either way round gives the same statistic
        ("aaabbbb", None, 35, 1 / 35),
        ("abababab", "wwxxyyzz", 16, 2 / 16),
        ("abcabcabcabc", "wwwxxxyyyzzz", 1296, 6 / 1296),
        ("aabaab", "xxxyyy", 9, 1 / 9),
    ],
)
def test_all_allocations_of_a_small_design(labels, block, total, smallest):
    block = None if block is None else series(block)
    every = design.Relabelings(series(labels), block)
    assert every.exact and every.total == total == len(np.unique(every.codes, axis=0)) == len(every.codes)
    assert every.smallest_p == pytest.approx(smallest)
    assert [every.names[i] for i in every.codes[0]] == list(labels)
    if block is not None:
        for name in set(block):
            inside = np.sort(every.codes[:, (block == name).to_numpy()], axis=1)
            assert (inside == inside[0]).all()


def test_random_allocations_of_a_large_design_stay_in_their_block():
    labels, block = series("abc" * 10), series("".join(ch * 3 for ch in "0123456789"))
    some = design.Relabelings(labels, block, limit=500, seed=3)
    assert not some.exact and some.codes.shape == (501, 30)
    assert (np.sort(some.codes.reshape(501, 10, 3), axis=2) == [0, 1, 2]).all()
    assert some.smallest_p == pytest.approx(1 / 501)


def test_exact_p_value_by_hand():
    y = np.array([1.0, 2, 3, 7, 8, 9])
    every = design.Relabelings(series("aaabbb"))
    sums, *_ = design.group_sums(np.outer(y - y.mean(), y - y.mean()), every)
    assert every.p_value(sums) == pytest.approx(0.1)  # only itself and its mirror image are as extreme


def test_group_sums_equal_least_squares_in_an_unbalanced_block_design():
    rng = np.random.default_rng(1)
    labels, block = series("aabcabccabbc"), series("xxxxyyyyzzzz")
    y = rng.normal(size=12)
    every = design.Relabelings(labels, block, limit=200)
    sums, total, df_group, df_left = design.group_sums(np.outer(y, y), every)
    assert (df_group, df_left) == (2, 7)
    blocks = pd.get_dummies(block).to_numpy(float)

    def left(x):
        return ((y - x @ np.linalg.lstsq(x, y, rcond=None)[0]) ** 2).sum()

    assert total == pytest.approx(left(blocks))
    for codes, value in itertools.islice(zip(every.codes, sums), 20):
        full = np.hstack([blocks, (codes[:, None] == np.arange(3)).astype(float)])
        assert value == pytest.approx(left(blocks) - left(full))


def test_holm_by_hand():
    result = design.holm([0.01, np.nan, 0.04, 0.03])
    assert np.allclose(result[[0, 2, 3]], [0.03, 0.06, 0.06]) and np.isnan(result[1])


def test_letters_say_exactly_which_pairs_differ():
    assert design.letters(["x", "y", "z"], [("x", "z")]) == {"x": "a", "y": "ab", "z": "b"}
    assert design.letters(["x", "y"], []) == {"x": "a", "y": "a"}
    rng = np.random.default_rng(5)
    for _ in range(200):
        names = list("uvwxyz")
        apart = [pair for pair in itertools.combinations(names, 2) if rng.random() < 0.4]
        given = design.letters(names, apart)
        for a, b in itertools.combinations(names, 2):
            assert ((a, b) in apart) == (not set(given[a]) & set(given[b]))


def test_one_sample_entered_twice_is_kept_once_or_refused():
    column = np.arange(12.0)
    abundance = pd.DataFrame({"S0": column, "S1": column, "S2": column[::-1], "S3": column * 2})
    groups = table(use="aabb")
    data = design.independent_samples(abundance, groups, "use")
    assert list(data.abundance.columns) == ["S0", "S2", "S3"] == list(data.labels.index)
    assert data.notes[0]["zh"].startswith("S0、S1 的数据一模一样")
    with pytest.raises(c.TableError, match="S0, S1 have exactly the same numbers but differ in 'use'"):
        design.independent_samples(abundance, table(use="abab"), "use")
    # Few features may agree by chance.
    assert design.copies(pd.DataFrame({"S0": [0, 1, 2], "S1": [0, 1, 2]})) == []


def test_plots_merged_from_unequal_numbers_are_pointed_out():
    groups = table(use="aaabbb", plot="wwwxyz")
    rng = np.random.default_rng(1)
    abundance = pd.DataFrame(rng.integers(0, 9, (20, 6)).astype(float), columns=groups.index)
    notes = design.independent_samples(abundance, groups, "use", unit="plot").notes
    assert any("1 到 3 个" in note["zh"] for note in notes)


def test_a_block_with_one_group_only_is_pointed_out():
    groups = table(use="ababa", site="xxyyz")
    rng = np.random.default_rng(1)
    abundance = pd.DataFrame(rng.integers(0, 9, (20, 5)).astype(float), columns=groups.index)
    data = design.independent_samples(abundance, groups, "use", block="site")
    assert data.block is not None and any("区组 z 里只有一个组" in note["zh"] for note in data.notes)


@pytest.mark.parametrize(
    "labels, block, missing",
    [("aaabbb", None, 1), ("aaaabbbb", None, 0), ("ab" * 5, "vvwwxxyyzz", 1), ("ab" * 3, "xxyyzz", 3)],
)
def test_what_a_design_lacks_to_reach_significance(labels, block, missing):
    assert design.Relabelings(series(labels), None if block is None else series(block)).missing() == missing
