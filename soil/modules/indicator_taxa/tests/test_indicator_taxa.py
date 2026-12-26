"""IndVal by hand and against indicspecies; planted indicators are found, random ones are not."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).parent
SPEC = importlib.util.spec_from_file_location("indicator_run", HERE.parent / "run.py")
run = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(run)

SETTINGS = {"combine_groups": True, "permutations": 999, "seed": 1, "alpha": 0.05}


def series(values, index):
    return pd.Series(list(values), index=index)


def test_indval_by_hand():
    # Group a: 4 and 8, mean 6; group b: 0, 2, 4, mean 2. A = 6/8, B = 2/2 for a; A = 2/8, B = 2/3 for b.
    share, codes = np.array([[4.0, 8, 0, 2, 4]]), np.array([0, 0, 1, 1, 1])
    a, b, value = run.indval(share, (share > 0).astype(float), codes, np.eye(2))
    assert np.allclose(a, [[0.75, 0.25]]) and np.allclose(b, [[1, 2 / 3]])
    assert np.allclose(value, [[np.sqrt(0.75), np.sqrt(1 / 6)]])


def test_detection_is_the_chance_of_being_drawn():
    # 1 of 4 reads, 2 drawn: seen in half of the draws. 3 of 4: always. The other sample is at depth already.
    counts = pd.DataFrame({"deep": [1.0, 3, 0], "even": [2.0, 0, 0]}, index=list("xyz"))
    seen = run.detection(counts, 2)
    assert np.allclose(seen["deep"], [0.5, 1, 0]) and np.allclose(seen["even"], [1, 0, 0])


def test_same_numbers_as_indicspecies():
    table = pd.read_csv(HERE / "reference_table.tsv", sep="\t", index_col=0).astype(float)
    expected = pd.read_csv(HERE / "reference.tsv", sep="\t", index_col=0)
    labels = series(["a"] * 5 + ["b"] * 6 + ["c"] * 7, table.columns)
    seen = run.detection(table, int(table.sum().min()))
    result = run.indicators(table, seen, labels, None, {**SETTINGS, "permutations": 9999})
    result = result.set_index("feature").loc[expected.index]
    assert list(result["indicates"]) == list(expected["indicates"])
    assert np.allclose(result["indval"], expected["indval"], atol=1e-6)
    assert np.allclose(result["p"], expected["p"], atol=0.02)  # both are drawn from 9999 permutations


def test_the_smallest_p_counts_labelings_that_only_swap_names():
    # 3 + 3: 20 labelings, each with a mirror image. 3 + 4: 35 and no mirror. Three pairs: 8, two alike.
    assert run.smallest_p(np.array([0, 0, 0, 1, 1, 1]), None) == pytest.approx(2 / 20)
    assert run.smallest_p(np.array([0, 0, 0, 1, 1, 1, 1]), None) == pytest.approx(1 / 35)
    pairs = np.array(list("xyzxyz"))
    assert run.smallest_p(np.array([0, 0, 0, 1, 1, 1]), pairs) == pytest.approx(2 / 8)


def test_blocks_keep_their_own_labels():
    codes, blocks = np.array([0, 1, 0, 1, 0, 0]), np.array(list("xxyyzz"))
    for moved in run.shuffles(codes, blocks, 50, np.random.default_rng(1)):
        assert [sorted(moved[blocks == b]) for b in "xyz"] == [[0, 1], [0, 1], [0, 0]]


def test_false_positives_stay_at_the_level_even_when_depth_differs():
    """No group has its own taxa, but group b is sequenced ten times deeper."""
    rng, p = np.random.default_rng(3), []
    for _ in range(40):
        base = np.exp(rng.normal(0, 2, 40))
        level = base[:, None] * rng.gamma(2, 0.5, (40, 12))
        depth = np.array([1000] * 6 + [10000] * 6)
        counts = pd.DataFrame(rng.poisson(level / level.sum(axis=0) * depth), dtype=float)
        counts.columns = [f"s{i}" for i in range(12)]
        counts = counts[(counts > 0).sum(axis=1) >= 3]
        labels = series(["a"] * 6 + ["b"] * 6, counts.columns)
        seen = run.detection(counts, int(counts.sum().min()))
        result = run.indicators(counts / counts.sum(), seen, labels, None, {**SETTINGS, "permutations": 199})
        p += list(result["p"])
    # Taxa of one table are not independent; 1500 of them over 40 tables give about 1.5 points of noise.
    assert np.mean(np.array(p) <= 0.05) < 0.075


def write(folder, counts, groups):
    counts.to_csv(folder / "a.tsv", sep="\t", index_label="feature")
    groups.to_csv(folder / "g.tsv", sep="\t", index_label="sample")
    return ["--input", f"abundance={folder / 'a.tsv'}", "--input", f"groups={folder / 'g.tsv'}"]


def planted(units, seed=1):
    rng = np.random.default_rng(seed)
    names = [f"样 {i}" for i in range(2 * units)]
    counts = pd.DataFrame(rng.poisson(20, (30, 2 * units)), columns=names, index=[f"f{i}" for i in range(30)])
    counts.iloc[0, units:] = 0
    counts.iloc[1, :units] = 0
    counts.iloc[2, units:] = 60  # three times as much, but everywhere: different, hardly an indicator
    return counts, pd.DataFrame({"group": ["林 地"] * units + ["农田"] * units}, index=names)


def test_planted_indicators_are_found_from_files(tmp_path):
    counts, groups = planted(8)
    run.main([*write(tmp_path, counts, groups), "--set", "permutations=999", "--out", str(tmp_path / "o")])
    table = pd.read_csv(tmp_path / "o/indicators.tsv", sep="\t").set_index("feature")
    assert table.loc["f0", "indicates"] == "林 地" and table.loc["f1", "indicates"] == "农田"
    assert (table.loc[["f0", "f1"], "status"] == "indicator").all()
    assert table.loc["f2", "indval"] < 0.9 < table.loc["f0", "indval"]
    core = pd.read_csv(tmp_path / "o/core_taxa.tsv", sep="\t").set_index("feature")
    assert not core.loc["f0", "core"] and core.loc["f0", "core_林 地"] and core.loc["f5", "core"]


@pytest.mark.parametrize("units", [2, 3])
def test_too_few_samples_give_no_indicators_but_say_why(tmp_path, units):
    counts, groups = planted(units)
    run.main([*write(tmp_path, counts, groups), "--out", str(tmp_path / "o")])
    record = json.loads((tmp_path / "o/summary.json").read_text())
    assert record["limits"][0]["zh"].startswith("没有做指示类群")
    assert set(pd.read_csv(tmp_path / "o/indicators.tsv", sep="\t")["status"]) == {"not_tested"}


def test_repeats_in_a_plot_are_one_unit(tmp_path):
    counts, groups = planted(6)
    groups["plot"] = [f"p{i // 3}" for i in range(12)]  # three cores in each of four plots, two per group
    arguments = [*write(tmp_path, counts, groups), "--set", "block=plot", "--out", str(tmp_path / "o")]
    run.main(arguments)
    limits = " ".join(v["zh"] for v in json.loads((tmp_path / "o/summary.json").read_text())["limits"])
    assert "独立样品是 4 个" in limits and "不到 3 个" in limits


def test_a_column_that_looks_like_repeated_sampling_is_named(tmp_path):
    """Nobody wrote block=plot: the plot column is still in the table, and the samples are not independent."""
    counts, groups = planted(6)
    groups["plot"] = [f"p{i // 3}" for i in range(12)]
    run.main([*write(tmp_path, counts, groups), "--out", str(tmp_path / "o")])
    limits = " ".join(v["zh"] for v in json.loads((tmp_path / "o/summary.json").read_text())["limits"])
    assert "plot 列里" in limits and "--set block=plot" in limits
    groups["depth_cm"] = [f"d{i}" for i in range(12)]  # a column without repeats says nothing
    run.main([*write(tmp_path, counts, groups), "--set", "block=plot", "--out", str(tmp_path / "p")])
    limits = " ".join(v["zh"] for v in json.loads((tmp_path / "p/summary.json").read_text())["limits"])
    assert "plot 列里" not in limits and "depth_cm" not in limits
