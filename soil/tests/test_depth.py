"""Expected diversity among fewer reads: by hand, against R, and against random draws."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import community as c  # noqa: E402
from community import depth  # noqa: E402

REFERENCE = Path(__file__).parent / "reference"


def test_two_reads_out_of_four_by_hand():
    # Reads a a b c: of the six pairs one is a a, the other five hold two features.
    counts = np.array([2, 1, 1, 0])
    assert depth.richness(counts, 2)[0] == pytest.approx(11 / 6)
    assert depth.shannon(counts, 2) == pytest.approx(5 / 6 * np.log(2))
    assert depth.simpson(counts, 2) == pytest.approx(5 / 6 * 0.5)


def test_numbers_equal_vegan_and_inext():
    expected = json.loads((REFERENCE / "reference.json").read_text())
    table = c.read_abundance(REFERENCE / "counts.tsv", counts=True)
    samples = [table[name].to_numpy() for name in table.columns]
    reads = expected["depth"]
    assert depth.common_depth(table.sum()) == (reads, [])
    for name, mine in {
        "richness": [depth.richness(x, reads)[0] for x in samples],
        "chao1": [depth.chao1(x) for x in samples],
        "shannon_all": [depth.shannon(x, int(x.sum())) for x in samples],
        "simpson_all": [depth.simpson(x, int(x.sum())) for x in samples],
        "coverage": [depth.coverage(x, reads)[0] for x in samples],
        "coverage_all": [depth.coverage(x)[0] for x in samples],
    }.items():
        assert np.allclose(mine, expected[name], rtol=1e-9), name


def test_expected_values_equal_the_mean_of_random_draws():
    rng = np.random.default_rng(4)
    counts = rng.negative_binomial(0.4, 0.02, 200)
    reads = 300
    drawn = np.array([depth.subsample(counts, reads, rng) for _ in range(3000)])
    assert (drawn.sum(axis=1) == reads).all() and (drawn <= counts).all()
    share = drawn / reads
    entropy = -(share * np.log(np.where(share > 0, share, 1))).sum(axis=1)
    for values, mine in (
        ((drawn > 0).sum(axis=1), depth.richness(counts, reads)[0]),
        (entropy, depth.shannon(counts, reads)),
        (1 - (share**2).sum(axis=1), depth.simpson(counts, reads)),
    ):
        assert abs(values.mean() - mine) < 4 * values.std() / np.sqrt(len(values))


def test_all_reads_give_the_plain_index_and_deep_samples_do_not_overflow():
    counts = np.array([60_000_000, 25_000_000, 1, 2, 700])
    total = int(counts.sum())
    assert depth.richness(counts, total)[0] == pytest.approx(5)
    assert depth.richness(counts, 1)[0] == pytest.approx(1)
    share = counts / total
    assert depth.shannon(counts, total) == pytest.approx(-(share * np.log(share)).sum())
    assert depth.shannon(counts, total // 2) == pytest.approx(-(share * np.log(share)).sum(), rel=1e-4)


def test_a_failed_library_does_not_set_the_depth():
    totals = pd.Series({"S1": 10000, "S2": 9000, "S3": 12, "S4": 11000})
    assert depth.common_depth(totals) == (9000, ["S3"])
    assert depth.common_depth(totals, 9500) == (9500, ["S2", "S3"])
    with pytest.raises(c.TableError, match="more than any sample has"):
        depth.common_depth(totals, 20000)


def test_a_group_sequenced_less_deeply_is_no_set_of_failures():
    totals = pd.Series([900, 1000, 1100, 5, 30000, 31000, 32000, 33000], list("abcdefgh"), float)
    labels = pd.Series(list("xxxxyyyy"), totals.index)
    assert depth.common_depth(totals, labels=labels) == (900, ["d"])
    assert depth.common_depth(totals) == (30000, ["a", "b", "c", "d"])


def test_removed_singletons_are_noticed_and_natural_tables_are_not_accused():
    rng = np.random.default_rng(8)
    accused = 0
    for _ in range(200):
        spread = rng.uniform(1, 2.5)
        table = rng.poisson(rng.lognormal(rng.uniform(-1, 2), spread, (800, 6)))
        accused += depth.singletons_removed(table)
        assert depth.singletons_removed(np.where(table == 1, 0, table))
    assert accused == 0
    assert not depth.singletons_removed(np.full((50, 4), 1000))  # everything seen a thousand times


def test_counts_are_told_from_shares_and_from_presence():
    assert depth.is_counts(pd.DataFrame({"a": [3.0, 0]}))
    assert not depth.is_counts(pd.DataFrame({"a": [0.5, 0.5]}))
    assert not depth.is_counts(pd.DataFrame({"a": [1.0, 0]}))
