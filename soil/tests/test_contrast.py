import numpy as np
import pandas as pd
import pytest
from scipy import stats

import community as c
from community import contrast, genes


def test_difference_equals_textbook_tests():
    x = np.random.default_rng(1).lognormal(0, 1, 12)
    first = np.array([True] * 6 + [False] * 6)
    ratio, low, high, p = contrast.difference(x, first, np.tile(np.arange(6), 2))
    paired = stats.ttest_rel(np.log2(x[6:]), np.log2(x[:6]))
    assert (ratio, p) == pytest.approx((np.log2(x[6:] / x[:6]).mean(), paired.pvalue))
    assert (low, high) == pytest.approx(tuple(paired.confidence_interval()))
    ratio, low, high, p = contrast.difference(x, first, np.arange(12))
    welch = stats.ttest_ind(np.log2(x[6:]), np.log2(x[:6]), equal_var=False)
    assert p == pytest.approx(welch.pvalue)
    assert (low, high) == pytest.approx(tuple(welch.confidence_interval()))


def test_incomplete_blocks_equal_a_linear_model():
    rng = np.random.default_rng(2)
    x, blocks = rng.lognormal(0, 1, 9), np.array(list("aabbccdde"))
    first = np.array([True, False] * 4 + [True])
    ratio, _, _, p = contrast.difference(x, first, blocks)
    design = np.column_stack([~first, *(blocks == b for b in "abcde")]).astype(float)
    beta, rss, *_ = np.linalg.lstsq(design, np.log2(x), rcond=None)
    error = np.sqrt(rss[0] / (9 - 6) * np.linalg.inv(design.T @ design)[0, 0])
    assert (ratio, p) == pytest.approx((beta[0], 2 * stats.t.sf(abs(beta[0]) / error, 3)))


@pytest.mark.parametrize("sizes, blocked", [((3, 3), False), ((6, 6), True), ((4, 12), False)])
def test_no_difference_is_rarely_reported(sizes, blocked):
    rng = np.random.default_rng(3)
    first = np.repeat([True, False], sizes)
    blocks = np.tile(np.arange(sizes[0]), 2) if blocked else np.arange(sum(sizes))
    p = []
    for _ in range(1500):
        shift = rng.normal(0, 0.5, blocks.max() + 1)[blocks] if blocked else 0
        counts = rng.poisson(10 * np.exp(rng.normal(0, 0.4, len(first)) + shift))
        p.append(contrast.difference(counts, first, blocks)[3])
    assert np.nanmean(np.array(p) <= 0.05) <= 0.07


def test_compare_lists_what_it_does_not_test():
    rng = np.random.default_rng(4)
    values = pd.DataFrame(rng.lognormal(0, 0.1, (4, 8)), index=["same", "more", "rare", "flat"])
    values.loc["more", 4:] *= 4
    values.loc["rare", 3:] = 0
    values.loc["flat"] = 1.0
    labels, blocks = np.array(["a"] * 4 + ["b"] * 4), np.arange(8)
    result = contrast.compare(values, labels, blocks, ["a", "b"]).set_index("feature")
    assert result.loc["more", "q"] < 0.01 and result.loc["more", "log2_ratio"] == pytest.approx(2, abs=0.3)
    assert result.loc["rare", "not_tested"].startswith("seen") and np.isnan(result.loc["rare", "q"])
    assert np.isnan(result.loc["flat", "q"])
    found = contrast.sentences(result.reset_index(), {"more": "多的"}, "家族", "families")
    assert "多的（" in found[0]["text"]["zh"] and found[0]["values"]["significant"] == 1


def test_repeats_are_merged():
    values = pd.DataFrame([[1.0, 3, 5, 7]], columns=list("wxyz"))
    labels, blocks = pd.Series(list("aabb")), pd.Series(list("1112"))
    merged, labels, blocks, repeats = contrast.merge_repeats(values, labels, blocks)
    assert merged.iloc[0].tolist() == [2, 5, 7] and list(labels) == ["a", "b", "b"] and repeats == 1


def test_copies_per_genome(tmp_path):
    names = [f"g{i}" for i in range(31)]
    table = pd.DataFrame({"s": [10.0] * 30 + [5], "t": [40.0] * 30 + [5]}, index=names)
    lines = [f"{g}\tx\tko:{k}" for g, k in zip(names, genes.SINGLE_COPY)]
    (tmp_path / "ko.tsv").write_text("gene\tKO\n" + "\n".join(lines) + "\n*\tg30\tK00001\ng5\t-\n")
    ko = genes.read_ko(tmp_path / "ko.tsv")
    assert ko["g30"] == ["K00001"]
    values, unit, why = genes.per_genome(table, ko)
    assert unit == genes.COPIES and not why and values.loc["g30"].tolist() == [0.5, 0.125]
    values, unit, why = genes.per_genome(table.iloc[20:], ko)
    assert unit == genes.AS_GIVEN and "too few" in why
    (tmp_path / "no.tsv").write_text("gene\tKO\ng1\t-\n")
    with pytest.raises(c.TableError):
        genes.read_ko(tmp_path / "no.tsv")


def test_a_feature_that_never_moves_says_so_instead_of_blaming_the_sample_size():
    """Eight samples are enough; what is missing is any variation, and the reason has to say which."""
    values = pd.DataFrame([[1.0] * 4 + [2.0] * 4, [1.0, 1.1, 0.9, 1.0] * 2], index=["steady", "moving"])
    labels, blocks = np.array(["a"] * 4 + ["b"] * 4), np.arange(8)
    result = contrast.compare(values, labels, blocks, ["a", "b"]).set_index("feature")
    assert result.loc["steady", "not_tested"] == "the same value in every sample of a group"
    assert result.loc["moving", "not_tested"] == ""
