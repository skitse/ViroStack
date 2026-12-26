"""Units, designs and filters by hand; planted differences are found and even communities stay quiet."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import benchmark  # noqa: E402
import run  # noqa: E402

SETTINGS = {"min_units": 4, "min_prevalence": 0.2, "alpha": 0.05, "covariates": [], "block": ""}


def frame(groups, **columns):
    index = [f"s{i}" for i in range(len(groups))]
    return pd.DataFrame({"group": list(groups), **columns}, index=index)


def table(design, features=3):
    values = np.arange(1, features * len(design) + 1, dtype=float).reshape(features, -1)
    return pd.DataFrame(values, columns=design.index, index=[f"f{i}" for i in range(features)])


def reasons(call, *arguments):
    with pytest.raises(run.Unsuited) as caught:
        call(*arguments)
    return " ".join(zh for zh, _ in caught.value.args[0])


def test_repeats_in_one_plot_are_added_up():
    design = frame("aab", block=["p", "p", "q"])
    design["covariate ph"] = [6.0, 7.0, 5.0]
    counts, merged, repeats = run.merge_repeats(table(design, 1), design, True)
    assert counts.loc["f0"].to_dict() == {"a|p": 3, "b|q": 3} and repeats == 2
    assert merged["covariate ph"].to_dict() == {"a|p": 6.5, "b|q": 5}


def test_plots_inside_one_group_are_the_units():
    # 6 samples per group look like enough, but they come from 3 plots per group.
    design = frame("a" * 6 + "b" * 6, block=[f"p{i // 2}" for i in range(12)])
    text = reasons(run.prepare, table(design), design, SETTINGS)
    assert "a（3 个）、b（3 个）" in text
    _, used, _ = run.prepare(table(design), design, {**SETTINGS, "min_units": 3})
    assert len(used) == 6 and "block" not in used


def test_blocks_with_one_group_do_not_count_as_replicates():
    design = frame("aaaaabbbbb", block=list("12345") + list("12367"))
    assert "a（3 个）" in reasons(run.prepare, table(design), design, SETTINGS)


def test_a_small_group_is_left_out_and_named():
    design = frame("aaaabbbbcc")
    _, used, notes = run.prepare(table(design), design, SETTINGS)
    assert set(used["group"]) == {"a", "b"} and "c（2 个）" in notes[0][0]


def test_a_covariate_equal_to_the_groups_is_refused():
    design = frame("aaaabbbb")
    design["covariate site"] = list("xxxxyyyy")
    assert "重合" in reasons(run.prepare, table(design), design, SETTINGS)
    design["covariate site"] = [1.0, 2, 3, None, 1, 2, 3, 4]
    assert "s3 的协变量有缺失" in reasons(run.prepare, table(design), design, SETTINGS)


def test_the_filter_counts_samples_of_all_groups_together():
    counts = pd.DataFrame(np.eye(20)[:, :20] * 0, index=[f"f{i}" for i in range(20)])
    counts.iloc[0, :4], counts.iloc[1, :3] = 5, 5
    kept, needed = run.keep_features(counts, 0.2)
    assert needed == 4 and list(kept[:3]) == [True, False, False]
    assert run.keep_features(counts, 0.0)[1] == 3


def test_support_needs_both_methods_and_one_direction(tmp_path):
    rows = [
        (3, 0.001, 2, 0.001),
        (3, 0.001, -2, 0.001),
        (3, 0.001, 2, 0.9),
        (3, 0.9, 2, 0.001),
        (3, 0.9, 2, 0.9),
    ]
    result = pd.DataFrame(rows, columns=["linda_log2fc", "linda_p", "aldex2_log2fc", "aldex2_p"])
    result = result.assign(feature=[f"f{i}" for i in range(5)], numerator="g1", denominator="g0")
    result.to_csv(tmp_path / "result.tsv", sep="\t", index=False)
    done = run.read_job(tmp_path, table(frame("ab"), 5), frame("ab"), 0.05)
    assert list(done["support"]) == ["both", "neither", "linda_only", "aldex2_only", "neither"]


def test_the_regression_is_that_of_aldex2():
    command = ["Rscript", str(HERE / "compare_aldex2.R"), str(HERE.parent / "fit.R")]
    done = subprocess.run(command, capture_output=True, text=True, check=True)
    assert float(done.stdout) < 1e-12


def test_error_rates_in_a_small_version_of_the_benchmark(tmp_path):
    plain = {"units": 6, "fold": 1, "share": 0, "sparse": False, "depth_ratio": 5, "one_way": False}
    nothing = benchmark.scenario(1, 20, plain, tmp_path)
    assert nothing["both any"] <= 0.15  # 5% expected; 20 tables give at most 3 by chance (98%)
    changed = {**plain, "units": 12, "fold": 8, "share": 0.1, "depth_ratio": 1}
    planted = benchmark.scenario(2, 5, changed, tmp_path)
    assert planted["both power"] > 0.7 and planted["both fdr"] < 0.1


def files(folder, counts, groups):
    counts.to_csv(folder / "a.tsv", sep="\t", index_label="feature")
    groups.to_csv(folder / "g.tsv", sep="\t", index_label="sample")
    return ["--input", f"abundance={folder / 'a.tsv'}", "--input", f"groups={folder / 'g.tsv'}"]


def test_three_groups_with_awkward_names_from_files(tmp_path):
    rng = np.random.default_rng(5)
    names = [f"样品 {i}" for i in range(18)]
    counts = pd.DataFrame(rng.poisson(100, (40, 18)), columns=names, index=[f"类群#{i}'" for i in range(40)])
    counts.iloc[0, 12:] *= 8
    counts.iloc[39] = [3, 1] + [0] * 16
    groups = pd.DataFrame({"处 理": ["CK"] * 6 + ["N + P"] * 6 + ["有机肥"] * 6}, index=names)
    out = tmp_path / "o"
    run.main([*files(tmp_path, counts, groups), "--set", "group=处 理", "--out", str(out)])
    result = pd.read_csv(out / "differential_abundance.tsv", sep="\t")
    assert len(result) == 3 * 40
    hits = result[result["support"] == "both"]
    assert set(hits["feature"]) == {"类群#0'"} and set(hits["numerator"]) == {"有机肥"}
    assert np.allclose(hits["log2fc"], 3, atol=0.3)
    rare = result[result["feature"] == "类群#39'"]
    assert (rare["support"] == "not_tested").all() and rare["linda_p"].isna().all()
    record = json.loads((out / "summary.json").read_text())
    assert "类群#0'" in record["findings"][0]["text"]["zh"]


def test_shares_are_refused_as_counts(tmp_path):
    counts = pd.DataFrame(np.full((12, 8), 0.5), columns=[f"s{i}" for i in range(8)])
    groups = pd.DataFrame({"group": list("aaaabbbb")}, index=counts.columns)
    run.main([*files(tmp_path, counts, groups), "--out", str(tmp_path / "o")])
    record = json.loads((tmp_path / "o/summary.json").read_text())
    assert record["state"] == "not_applicable" and "不是原始计数" in record["limits"][0]["zh"]


def test_a_column_that_looks_like_repeated_sampling_is_named(tmp_path):
    """Nobody wrote block=plot: the plot column is still in the table, and the samples are not independent."""
    rng = np.random.default_rng(7)
    names = [f"s{i:02d}" for i in range(12)]
    counts = pd.DataFrame(rng.poisson(100, (20, 12)), columns=names, index=[f"f{i}" for i in range(20)])
    groups = pd.DataFrame(
        {"group": ["a"] * 6 + ["b"] * 6, "plot": [f"p{i // 3}" for i in range(12)], "ph": np.arange(12.0)},
        index=names,
    )
    run.main([*files(tmp_path, counts, groups), "--out", str(tmp_path / "o")])
    limits = " ".join(v["zh"] for v in json.loads((tmp_path / "o/summary.json").read_text())["limits"])
    assert "plot 列里" in limits and "--set block=plot" in limits and "ph" not in limits
    run.main([*files(tmp_path, counts, groups), "--set", "block=plot", "--out", str(tmp_path / "p")])
    limits = " ".join(v["zh"] for v in json.loads((tmp_path / "p/summary.json").read_text())["limits"])
    assert "plot 列里" not in limits and "独立样品" in limits


@pytest.mark.parametrize(("zeros", "word"), [("imputation", "插补"), ("pseudo-count", "伪计数")])
def test_the_chinese_method_names_the_zero_handling(zeros, word):
    """It is chosen from the data and it changes the results, so the sentence a user reads must hold it."""
    settings = {**SETTINGS, "mc_samples": 128}
    text = run.method_text(settings, 4, zeros, False)
    assert word in text["zh"] and zeros in text["en"]
    other = "伪计数" if word == "插补" else "插补"
    assert other not in text["zh"]
