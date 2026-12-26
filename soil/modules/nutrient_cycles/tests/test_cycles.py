import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[2]), str(HERE.parent)]
import community as c  # noqa: E402
import run  # noqa: E402
import simulate  # noqa: E402
import steps as s  # noqa: E402

STEPS = s.read_steps()


def values(rows, samples=2):
    return pd.DataFrame(rows, index=[f"S{i + 1}" for i in range(samples)], dtype=float).T


def test_the_table_of_steps_is_sound():
    assert STEPS.index.is_unique and (STEPS["basis"] != "").all()
    assert set(STEPS["number_checked"]) <= {"yes", "partly", "no"}
    for definition in STEPS["definition"]:
        assert re.fullmatch(r"K\d{5}([|+/-]K\d{5})*", definition)
        assert all(needed for needed, _ in s.parse(definition))
    drawn = {(cycle, step) for cycle, step, *_ in run.ARROWS}
    assert drawn == {(k, n) for n, r in STEPS.iterrows() for k in r["cycle"].split(";")}


def test_definitions_are_read_as_written():
    assert s.parse("K1+K2/K9-K3|K4") == [([("K1",), ("K2", "K9")], [("K3",)]), ([("K4",)], [])]


def test_subunits_are_averaged_and_routes_added():
    table = values(
        {
            "K02588": [6, 0],  # nifHDK: mean of 6, 3, 0 and of 0, 3, 3
            "K02586": [3, 3],
            "K02591": [0, 3],
            "K22899": [90, 90],  # one stray subunit of the other nitrogenase adds nothing
            "K00368": [2, 1],  # nirK and nirS are alternatives
            "K15864": [5, 0],
        }
    )
    result, evidence, details = s.step_values(STEPS, table)
    assert list(result.loc["nitrogen_fixation"]) == [3, 2]
    assert list(result.loc["nitrite_reduction_to_NO"]) == [7, 1]
    assert evidence.loc["nitrogen_fixation", "missing_subunits"] == "K22896, K22897, K22898"
    assert result.loc["anammox"].isna().all() and evidence.loc["anammox", "evidence"] == "not detected"
    assert list(details[details["subunit"] == "K22899"][["S1", "S2"]].iloc[0]) == [90, 90]


def test_a_missing_subunit_leaves_the_step_without_a_value():
    result, evidence, _ = s.step_values(STEPS, values({"K10944": [5, 5], "K10945": [5, 5]}))
    row = evidence.loc["ammonia_or_methane_oxidation"]
    assert row["evidence"] == "incomplete" and row["missing_subunits"] == "K10946"
    assert result.loc["ammonia_or_methane_oxidation"].isna().all()


def test_a_fused_gene_is_both_subunits():
    result, _, _ = s.step_values(STEPS, values({"K01428": [4, 4], "K14048": [4, 1]}))
    assert list(result.loc["urea_hydrolysis"]) == [4, 2]


def test_ko_names_as_tools_write_them():
    table = values(
        {"ko:K00001": [1, 1], "K00002 | name": [2, 2], "ko:K00001,ko:K00003": [4, 4], "UNMAPPED": [9, 9]}
    )
    kos, total, without = s.by_ko(table)
    assert list(kos["S1"]) == [5, 2, 4] and list(kos.index) == ["K00001", "K00002", "K00003"]
    assert total["S1"] == 7 and without == ["UNMAPPED"]
    with pytest.raises(c.TableError, match="KEGG number"):
        s.by_ko(values({"nifH": [1, 1]}))


def test_scaling():
    rows = {k: [10, 30] for k in s.SINGLE_COPY}
    scaled, unit = s.normalise(values({**rows, "K02588": [5, 5]}), None)
    assert unit == "copies per genome" and list(scaled.loc["K02588"]) == pytest.approx([0.5, 1 / 6])
    many = values({f"K{i:05d}": [1, 3] for i in range(20000, 21000)})
    scaled, unit = s.normalise(many, many.sum())
    assert unit == "per million" and scaled.iloc[0].tolist() == pytest.approx([1000, 1000])
    assert s.normalise(values({"K02588": [5, 7]}), None) == (None, "counts of an excerpt")
    assert s.normalise(values({"K02588": [5.5, 7]}), None)[1] == "as given"


def test_differences_equal_textbook_tests():
    from scipy import stats

    rng = np.random.default_rng(1)
    x = rng.lognormal(0, 1, 12)
    first = np.array([True] * 6 + [False] * 6)
    ratio, low, high, p = s.difference(x, first, np.tile(np.arange(6), 2))
    paired = stats.ttest_rel(np.log2(x[6:]), np.log2(x[:6]))
    assert (ratio, p) == pytest.approx((np.log2(x[6:] / x[:6]).mean(), paired.pvalue))
    assert (low, high) == pytest.approx(tuple(paired.confidence_interval()))
    ratio, low, high, p = s.difference(x, first, np.arange(12))
    welch = stats.ttest_ind(np.log2(x[6:]), np.log2(x[:6]), equal_var=False)
    assert p == pytest.approx(welch.pvalue)
    assert (low, high) == pytest.approx(tuple(welch.confidence_interval()))


@pytest.mark.parametrize("sizes, blocked", [((3, 3), False), ((6, 6), True), ((4, 12), False)])
def test_no_difference_is_rarely_reported(sizes, blocked):
    rng = np.random.default_rng(3)
    first = np.repeat([True, False], sizes)
    blocks = np.tile(np.arange(sizes[0]), 2) if blocked else np.arange(sum(sizes))
    p = []
    for _ in range(1500):
        shift = rng.normal(0, 0.5, blocks.max() + 1)[blocks] if blocked else 0
        counts = rng.poisson(10 * np.exp(rng.normal(0, 0.4, len(first)) + shift))
        p.append(s.difference(counts, first, blocks)[3])
    assert np.nanmean(np.array(p) <= 0.05) <= 0.07


# The command as a user runs it


def go(folder, ko, groups, **settings):
    folder.mkdir(exist_ok=True)
    ko.to_csv(folder / "ko.tsv", sep="\t", index_label="ko")
    groups.to_csv(folder / "g.tsv", sep="\t", index=False)
    command = [sys.executable, str(HERE.parent / "run.py"), "--out", str(folder / "out")]
    command += ["--input", f"ko={folder / 'ko.tsv'}", "--input", f"groups={folder / 'g.tsv'}"]
    for name, value in settings.items():
        command += ["--set", f"{name}={json.dumps(value, ensure_ascii=False)}"]
    done = subprocess.run(command, capture_output=True, text=True)
    record = folder / "out/summary.json"
    return done, json.loads(record.read_text(encoding="utf-8")) if record.exists() else None


def example(n1=5, n2=5, second=1, seed=1):
    rng = np.random.default_rng(seed)
    table = pd.concat([simulate.copies(rng, n1, 0), simulate.copies(rng, n2, second)], axis=1).fillna(0)
    table = pd.DataFrame(rng.poisson(table * 1000), index=table.index)
    table.columns = [f"样品 {i + 1}" for i in range(n1 + n2)]
    groups = pd.DataFrame({"sample": table.columns, "land": ["林 地"] * n1 + ["农田"] * n2})
    return table, groups


def test_planted_differences_and_only_those_are_found(tmp_path):
    table, groups = example(8, 8)
    done, record = go(tmp_path / "x", table, groups, group="land")
    rows = pd.read_csv(tmp_path / "x/out/comparison.tsv", sep="\t").set_index("step")
    found = set(rows.index[rows["q"] <= 0.05])
    assert len(found & set(simulate.COPIES)) >= 6 and len(found - set(simulate.COPIES)) <= 1
    for step in found & set(simulate.COPIES):
        low, high = simulate.COPIES[step]
        assert np.sign(rows.loc[step, "log2_ratio"]) == np.sign(high - low)
    mean = pd.read_csv(tmp_path / "x/out/steps.tsv", sep="\t").set_index("step")["样品 1"]
    assert mean["nitric_oxide_reduction"] == pytest.approx(0.1, rel=0.7)
    # Sequencing one sample ten times deeper changes nothing but noise
    table["样品 1"] *= 10
    _, again = go(tmp_path / "y", table, groups, group="land")
    assert again["findings"][0] == record["findings"][0]


def test_same_groups(tmp_path):
    found = []
    for seed in range(3):
        table, groups = example(5, 5, second=0, seed=seed)
        _, record = go(tmp_path / str(seed), table, groups, group="land")
        found.append(record["findings"][0]["values"]["significant"])
    assert sum(found) <= 2


def test_two_samples_a_group_are_not_compared(tmp_path):
    done, record = go(tmp_path / "x", *example(2, 2), group="land")
    assert record["state"] == "completed" and not (tmp_path / "x/out/comparison.tsv").exists()
    assert any("没有参加比较" in x["zh"] for x in record["limits"])


def test_an_excerpt_of_counts_is_refused(tmp_path):
    table, groups = example()
    done, record = go(tmp_path / "x", table.loc[["K02588", "K02586", "K02591"]], groups, group="land")
    assert record["state"] == "not_applicable" and "完整的 KO 表" in record["limits"][0]["zh"]


def test_three_groups_and_none(tmp_path):
    table, groups = example(6, 6)
    groups["land"] = ["a"] * 4 + ["b"] * 4 + ["c"] * 4
    done, record = go(tmp_path / "x", table, groups, group="land")
    assert record["state"] == "completed", done.stderr
    assert [f["values"].get("group_1") for f in record["findings"][:3]] == ["a", "a", "b"]
    done, record = go(tmp_path / "y", table, groups)
    assert record["state"] == "completed", done.stderr


def test_repeats_in_a_plot_are_averaged(tmp_path):
    table, groups = example(6, 6)
    groups["plot"] = [f"P{i // 3}" for i in range(12)]
    _, record = go(tmp_path / "x", table, groups, group="land", block="plot")
    assert not (tmp_path / "x/out/comparison.tsv").exists()
    assert any("4 个独立样品" in x["zh"] for x in record["limits"])


def test_a_step_that_one_sample_carries_is_not_called_the_most_abundant_bare(tmp_path):
    """One wild value makes a mean 40 times the median: the ranking is by mean, so it has to be said."""
    table, groups = example(6, 6)
    table.loc["K00376"] = 1.0
    table.loc["K00376", table.columns[-1]] = 5000.0
    _, record = go(tmp_path / "x", table, groups, group="land")
    values = pd.read_csv(tmp_path / "x/out/steps.tsv", sep="\t").set_index("step")
    row = values.loc["nitrous_oxide_reduction", list(table.columns)].astype(float)
    assert row.mean() > 10 * row.median()  # the one sample carries it
    said = " ".join(x["zh"] for x in record["limits"]) + " ".join(f["text"]["zh"] for f in record["findings"])
    assert "N2O 还原为 N2" in said and str(table.columns[-1]) in said
    # Ordinary data says nothing of the sort
    _, plain = go(tmp_path / "y", *example(6, 6), group="land")
    assert "个别样品" not in " ".join(x["zh"] for x in plain["limits"])
