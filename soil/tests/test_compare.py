"""One number per sample between groups: equal to R, honest without a difference, able to find one."""

import json
import sys
from pathlib import Path

import math

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import community as c  # noqa: E402
from community import compare  # noqa: E402

REFERENCE = Path(__file__).parent / "reference"
EXPECTED = json.loads((REFERENCE / "reference.json").read_text())


def sample(values, labels, block=None):
    index = [f"S{i}" for i in range(len(values))]
    return (
        pd.Series(values, index, float),
        pd.Series(list(labels), index),
        block and pd.Series(list(block), index),
    )


def test_numbers_equal_r():
    groups = c.read_groups(REFERENCE / "groups.tsv", [f"s{i:02d}" for i in range(1, 16)])
    values = pd.Series(EXPECTED["richness"], groups.index)
    plain = compare.compare(values, groups["group"])
    assert plain.test == "Welch ANOVA"
    assert np.allclose([plain.f, plain.df1, plain.df2, plain.p], EXPECTED["welch"], rtol=1e-8)
    first = plain.pairs.iloc[0]
    t, df, p, low, high = EXPECTED["welch_t"]
    assert np.allclose([first["p"], first["ci_low"], first["ci_high"]], [p, low, high], rtol=1e-8)
    blocked = compare.compare(values, groups["group"], groups["block"])
    assert np.allclose([blocked.f, blocked.df1, blocked.p], EXPECTED["blocks"], rtol=1e-8)
    assert np.allclose(blocked.pairs["difference"], [row[0] for row in EXPECTED["blocks_pairs"]], rtol=1e-8)
    assert np.allclose(blocked.pairs["p"], EXPECTED["blocks_pairs_p"], rtol=1e-8)


def test_brown_forsythe_equals_the_plain_f_when_groups_are_equally_large():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(5, 4))
    result = compare.compare(*sample(x.ravel(), "aaaabbbbccccddddeeee"))
    between = 4 * ((x.mean(1) - x.mean()) ** 2).sum() / 4
    within = x.var(axis=1, ddof=1)
    assert result.test == "Brown-Forsythe F* test" and result.f == pytest.approx(between / within.mean())
    assert result.df2 == pytest.approx(3 * within.sum() ** 2 / (within**2).sum())


@pytest.mark.parametrize(
    "sizes, spreads, blocked",
    [
        ((3, 3), (1, 1), False),
        ((3, 9), (4, 1), False),
        ((4, 4, 4), (1, 1, 4), False),
        ((3,) * 6, (1,) * 6, False),
        ((4, 4, 4), (1, 1, 1), True),
    ],
)
def test_without_a_difference_few_results_are_significant(sizes, spreads, blocked):
    rng = np.random.default_rng(11)
    labels = np.repeat([f"g{i}" for i in range(len(sizes))], sizes)
    blocks = np.concatenate([np.arange(n) for n in sizes])
    index = [f"S{i}" for i in range(len(labels))]
    hits, runs = 0, 700
    for _ in range(runs):
        values = rng.normal(size=len(labels)) * np.repeat(spreads, sizes) + (
            3 * rng.normal(size=9)[blocks] * blocked
        )
        result = compare.compare(
            pd.Series(values, index),
            pd.Series(labels, index),
            pd.Series(blocks.astype(str), index) if blocked else None,
            permutations=0,
        )
        hits += result.p < 0.05
    assert hits / runs < 0.075  # nominal 0.05, standard error 0.008


def test_a_real_difference_is_found_and_named():
    rng = np.random.default_rng(3)
    values = np.r_[rng.normal(10, 1, 6), rng.normal(10, 1, 6), rng.normal(15, 1, 6)]
    result = compare.compare(*sample(values, "aaaaaabbbbbbcccccc"))
    assert result.p < 0.001 and result.permutation_p < 0.001 and result.omega2 > 0.6
    assert result.letters["c"] == "a" and result.letters["a"] == result.letters["b"] == "b"
    pair = result.pairs.set_index(["group_a", "group_b"]).loc[("a", "c")]
    assert pair["ci_low"] < -5 < pair["ci_high"] < 0 and pair["hedges_g"] < -3


def test_blocks_uncover_a_difference_hidden_by_them():
    block = "123456" * 2
    values = np.r_[np.arange(6) * 10.0, np.arange(6) * 10 + 2 + np.array([0.1, -0.2, 0.3, 0, -0.1, 0.2])]
    plain = compare.compare(*sample(values, "aaaaaabbbbbb"))
    blocked = compare.compare(*sample(values, "aaaaaabbbbbb", block))
    assert plain.p > 0.5 and blocked.p < 0.001 and blocked.pairs["difference"][0] == pytest.approx(-2.05)


def test_what_cannot_be_tested_is_said_and_has_no_p_value():
    few = compare.compare(*sample([1, 2, 3, 4, 5], "aaabb"))
    assert few.state == "too_few_samples" and np.isnan(few.p) and list(few.groups["tested"]) == [True, False]
    same = compare.compare(*sample([1.0] * 6, "aaabbb"))
    assert same.state == "no_variation" and np.isnan(same.p)
    # One pair of blocks leaves one degree of freedom for the error.
    assert compare.compare(*sample([1, 2, 3, 4, 5, 6], "aaabbb", "112233")).state == "tested"
    assert compare.compare(*sample([1, 2, 5, 3], "aabb", "1212"), minimum=2).state == "too_few_samples"


def test_missing_values_leave_only_their_sample_out():
    result = compare.compare(*sample([1, 2, 3, np.nan, 4, 5, 6.5], "aaaabbb"))
    assert list(result.groups["n"]) == [3, 3] and result.state == "tested"


def test_groups_that_never_share_a_block_are_not_compared():
    # a and b meet in blocks 1-3, c and d in 4-6: nothing links the two halves.
    result = compare.compare(*sample([1, 2, 3, 2, 3, 5, 7, 8, 9, 9, 9, 11], "aaabbbcccddd", "123123456456"))
    pairs = result.pairs.set_index(["group_a", "group_b"])
    assert np.isfinite(pairs.loc[("a", "b"), "p"]) and np.isnan(pairs.loc[("a", "c"), "p"])


def test_a_sample_unlike_its_group_is_named_and_ordinary_ones_are_not():
    rng = np.random.default_rng(4)
    values, labels, _ = sample(np.r_[rng.normal(0, 1, 6), rng.normal(5, 1, 6)], "aaaaaabbbbbb")
    values["S3"] = 30
    assert compare.outliers(values, labels) == ["S3"]
    named = 0
    for _ in range(300):
        values, labels, _ = sample(rng.normal(0, 1, 12), "aaaaaabbbbbb")
        named += bool(compare.outliers(values, labels))
    assert named <= 8  # nominal 1 in 100
    # Of three samples nobody can say which is the odd one; equal values have no odd one.
    assert compare.outliers(*sample([1, 1.001, 50, 1, 1.002, 1.001], "aaabbb")[:2]) == []
    assert compare.outliers(*sample([1.0] * 8, "aaaabbbb")[:2]) == []


def test_unequal_spread_needs_more_than_chance():
    rng = np.random.default_rng(5)
    wide = compare.compare(*sample(np.r_[rng.normal(0, 0.05, 8), rng.normal(0, 5, 8)], "aaaaaaaabbbbbbbb"))
    assert wide.unequal_spread
    equal = [
        compare.compare(*sample(rng.normal(0, 1, 15), "aaabbbcccdddeee")).unequal_spread for _ in range(100)
    ]
    assert sum(equal) <= 4


def test_values_that_differ_only_in_the_last_digits_are_not_a_difference():
    """Expected richness at a common depth is 30 in every sample but for arithmetic: that is no variation."""
    values = pd.Series([30.0, 30.0, 29.99999919, 30.0, 30.0, 30.0], index=list("abcdef"))
    labels = pd.Series(list("AAABBB"), index=values.index)
    blocks = pd.Series(["p", "p", "q", "p", "q", "q"], index=values.index)
    for block in (None, blocks):
        result = compare.compare(values, labels, block, permutations=99, seed=1)
        assert result.state == compare.CONSTANT
        assert math.isnan(result.p)
    # A difference a thousand times larger is still far too small to matter, but it is tested, not hidden
    real = pd.Series([30.0, 30.0, 29.9, 30.0, 30.0, 29.8], index=values.index)
    assert compare.compare(real, labels, None, permutations=99, seed=1).state == compare.TESTED
