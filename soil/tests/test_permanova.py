"""Distance-based tests and pictures: equal to vegan, honest without a difference."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from scipy.spatial.distance import pdist, squareform

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import community as c  # noqa: E402
from community import ordination, permanova  # noqa: E402

REFERENCE = Path(__file__).parent / "reference"
EXPECTED = json.loads((REFERENCE / "reference.json").read_text())["distances"]
GROUPS = c.read_groups(REFERENCE / "groups.tsv", [f"s{i:02d}" for i in range(1, 16)])


@pytest.mark.parametrize("name", list(EXPECTED))
def test_numbers_equal_vegan(name):
    expected = EXPECTED[name]
    distance = squareform(np.array(expected["distance"]))
    plain = permanova.permanova(distance, GROUPS["group"])
    assert np.allclose([plain.f, plain.r2], [expected["F"], expected["R2"]], rtol=1e-9)
    assert abs(plain.p - expected["p"]) < 4 * np.sqrt(expected["p"] * (1 - expected["p"]) / 9999) + 2e-4
    blocked = permanova.permanova(distance, GROUPS["group"], GROUPS["block"])
    assert np.allclose(
        [blocked.f, blocked.block_r2, blocked.r2], [expected["block_F"], *expected["block_R2"]]
    )
    # All 5184 allocations within blocks, in both programs.
    assert blocked.exact and blocked.p == pytest.approx(expected["block_p"])
    spread, test = permanova.dispersion(distance, GROUPS["group"])
    # vegan finds the spatial median by a numerical search that stops at about five digits.
    assert np.allclose(spread, expected["scatter"], rtol=1e-4) and test.f == pytest.approx(
        expected["scatter_F"], rel=1e-3
    )
    assert abs(test.p - expected["scatter_p"]) < 0.02
    points, share = ordination.pcoa(distance)
    known = np.array(expected["eigenvalues"])
    known = known[known > 1e-9 * known[0]]
    assert np.allclose((points**2).sum(axis=0), known) and np.allclose(share, known / known.sum())
    assert ordination.nmds(distance)[1] == pytest.approx(expected["stress"], abs=1e-5)


def test_one_variable_gives_the_analysis_of_variance():
    y = np.array([1.0, 2, 4, 6, 7, 9, 3, 5, 5])
    labels = pd.Series(list("aaabbbccc"))
    result = permanova.permanova(np.abs(y[:, None] - y[None, :]), labels)
    assert result.f == pytest.approx(stats.f_oneway(y[:3], y[3:6], y[6:]).statistic)


def community(rng, size, moved=(), wide=(), noise=0.6):
    """Bray-Curtis distances of simulated samples. The rows in ``moved`` have the first 20 features trade places,
    which shifts the community and leaves its spread as it is; the rows in ``wide`` vary more."""
    base = np.tile(rng.normal(0, 1.3, 60), (size, 1))
    base[np.ix_(moved, range(20))] = base[np.ix_(moved, range(19, -1, -1))]
    spread = np.full((size, 1), noise)
    spread[list(wide)] = 3 * noise
    counts = rng.poisson(12 * np.exp(base + spread * rng.normal(size=(size, 60))))
    return squareform(pdist(counts / counts.sum(axis=1, keepdims=True), "braycurtis"))


@pytest.mark.parametrize("sizes", [(6, 6), (4, 4, 4), (4, 12)])
def test_without_a_difference_few_results_are_significant(sizes):
    rng = np.random.default_rng(7)
    labels = pd.Series(np.repeat([f"g{i}" for i in range(len(sizes))], sizes))
    place = spread = 0
    runs = 300
    for i in range(runs):
        distance = community(rng, sum(sizes))
        place += permanova.permanova(distance, labels, permutations=399, seed=i).p < 0.05
        spread += permanova.dispersion(distance, labels, permutations=399, seed=i)[1].p < 0.05
    assert place / runs < 0.085 and spread / runs < 0.085


def test_a_shift_and_a_difference_in_spread_are_told_apart():
    rng = np.random.default_rng(9)
    labels = pd.Series(np.repeat(["a", "b"], 10))
    shifted = warned = 0
    for _ in range(40):
        distance = community(rng, 20, moved=range(10, 20), noise=0.3)
        shifted += permanova.permanova(distance, labels, permutations=399).p < 0.05
        warned += permanova.dispersion(distance, labels, permutations=399)[1].p < 0.05
    assert shifted == 40 and warned <= 5
    spread, test = permanova.dispersion(community(rng, 20, wide=range(10, 20), noise=0.3), labels)
    assert test.p < 0.01 and spread[10:].mean() > spread[:10].mean()


def test_a_design_too_small_to_reach_significance_is_called_that():
    labels = pd.Series(list("aaabbb"))
    points = np.array([0, 1, 2, 100, 101, 102.0])
    result = permanova.permanova(np.abs(points[:, None] - points[None, :]), labels)
    assert result.state == "too_few_permutations" and result.p == result.smallest_p == pytest.approx(0.1)
    assert (
        permanova.permanova(np.ones((4, 4)) - np.eye(4), pd.Series(list("aabb"))).state == "too_few_samples"
    )


def test_scaling_recovers_points_in_a_plane():
    rng = np.random.default_rng(1)
    points = rng.normal(size=(12, 2))
    distance = squareform(pdist(points))
    placed, share = ordination.pcoa(distance)
    assert placed.shape[1] == 2 and np.allclose(squareform(pdist(placed)), distance)
    again, stress = ordination.nmds(distance)
    assert stress < 1e-3 and stats.spearmanr(pdist(again), pdist(points)).statistic > 0.999
    assert np.array_equal(again, ordination.nmds(distance)[0])
