"""The module end to end: numbers by hand, the effect of depth taken out, honest without a difference."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

FOLDER = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("alpha_diversity", FOLDER / "run.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def run(tmp_path, table, groups, **settings):
    table, groups, out = pd.DataFrame(table), pd.DataFrame(groups), tmp_path / "out"
    table.index = [f"f{i}" for i in range(len(table))]
    table.to_csv(tmp_path / "abundance.tsv", sep="\t", index_label="feature")
    groups.to_csv(tmp_path / "groups.tsv", sep="\t", index=False)
    given = [f"abundance={tmp_path / 'abundance.tsv'}", f"groups={tmp_path / 'groups.tsv'}"]
    argv = [part for text in given for part in ("--input", text)] + ["--out", str(out)]
    for name, value in settings.items():
        argv += ["--set", f"{name}={json.dumps(value)}"]
    module.main(argv)
    record = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    tables = {path.stem: pd.read_csv(path, sep="\t") for path in out.glob("*.tsv")}
    return record, tables


def zh(items):
    return " ".join((item.get("text") or item)["zh"] for item in items)


def community(rng, sizes, reads, keep=1.0, blocks=None):
    """One simulated soil: every sample draws from the same 150 taxa; group 2 keeps only a share of them."""
    base = rng.lognormal(0, 1.5, 150)
    left = rng.random(150) < keep
    columns = {}
    for i in range(sum(sizes)):
        weight = base * rng.lognormal(0, 0.4, 150)
        if blocks is not None:
            weight = weight * blocks[:, i]
        if i >= sizes[0]:
            weight = weight * left
        columns[f"S{i + 1}"] = rng.multinomial(reads[i], weight / weight.sum())
    labels = np.repeat([f"g{i}" for i in range(len(sizes))], sizes)
    return columns, {"sample": list(columns), "group": labels}


def test_indices_by_hand(tmp_path):
    # S1 holds reads 2 1 1; at two reads one pair of six is the same feature twice.
    table = {"S1": [2, 1, 1, 0], "S2": [1, 1, 0, 0], "S3": [0, 1, 0, 1], "S4": [1, 0, 0, 1]}
    groups = {"sample": list(table), "group": ["a", "a", "b", "b"]}
    record, tables = run(tmp_path, table, groups)
    first = tables["diversity"].iloc[0]
    assert (first["reads"], first["features_in_all_reads"]) == (4, 3)
    assert first["richness"] == pytest.approx(11 / 6)
    assert first["shannon"] == pytest.approx(5 / 6 * np.log(2))
    assert first["simpson"] == pytest.approx(5 / 12)
    assert record["state"] == "not_applicable" and record["findings"] == []
    assert "a（2 个）" in zh(record["limits"]) and "b（2 个）" in zh(record["limits"])


def test_a_difference_in_depth_alone_is_not_a_difference_in_diversity(tmp_path):
    rng = np.random.default_rng(1)
    reads, levelled, counted = [1500] * 6 + [30000] * 6, 0, 0
    for _ in range(60):
        table, groups = community(rng, (6, 6), reads)
        table, labels = pd.DataFrame(table), pd.Series(groups["group"], groups["sample"])
        richness = module.of_counts(table, 1500, 1, 1, rare=False)[0]["richness"]
        levelled += module.compare.compare(richness, labels, permutations=0).p < 0.05
        counted += module.compare.compare((table > 0).sum().astype(float), labels, permutations=0).p < 0.05
    assert counted == 60 and levelled <= 7  # 3 expected by chance
    record, _ = run(tmp_path, table, groups)
    assert "测序深度差得很大" in zh(record["limits"])


def test_a_loss_of_taxa_is_found(tmp_path):
    rng = np.random.default_rng(2)
    record, tables = run(tmp_path, *community(rng, (5, 5), rng.integers(3000, 9000, 10), keep=0.6))
    row = tables["tests"].set_index("index").loc["richness"]
    pair = tables["pairs"].set_index("index").loc["richness"]
    assert row["p_adjusted"] < 0.001 and row["permutation_p"] < 0.05
    assert pair["difference"] > 20 and pair["ci_low"] > 0
    text = record["findings"][0]["text"]["zh"]
    assert "丰富度在两组之间有差异" in text and f"g0 高 {pair['difference']:.1f}" in text


@pytest.mark.parametrize("design", ["plain", "blocks"])
def test_without_a_difference_few_reports_claim_one(tmp_path, monkeypatch, design):
    monkeypatch.setattr(module, "draw_indices", lambda *a: ["x.pdf", "summary.json"])
    monkeypatch.setattr(module, "draw_curves", lambda *a: ["x.pdf", "summary.json"])
    (tmp_path / "out").mkdir()
    (tmp_path / "out/summary.json").touch()
    rng = np.random.default_rng(3)
    runs, wrong, single = 60, 0, np.zeros(4)
    for _ in range(runs):
        effect, settings = None, {}
        if design == "blocks":
            effect, settings = np.tile(rng.lognormal(0, 1, (150, 5)), 3), {"block": "site"}
        table, groups = community(rng, (5, 5, 5), rng.integers(500, 4000, 15), blocks=effect)
        if design == "blocks":
            groups["site"] = list("vwxyz") * 3
        record, tables = run(tmp_path, table, groups, permutations=99, draws=5, **settings)
        assert record["state"] == "completed"
        p = tables["tests"].set_index("index").loc[list(module.MAIN), ["p", "p_adjusted"]]
        single += (p["p"] < 0.05).to_numpy()
        wrong += (p["p_adjusted"] < 0.05).any()
    assert (single / runs).max() < 0.13 and wrong / runs < 0.13  # nominal 0.05, standard error 0.03


def test_what_needs_counts_is_not_applicable_to_fractions(tmp_path):
    rng = np.random.default_rng(4)
    table, groups = community(rng, (4, 4), [5000] * 8)
    shares = {name: x / x.sum() for name, x in table.items()}
    record, tables = run(tmp_path, shares, groups)
    tests = tables["tests"].set_index("index")
    assert (tests.loc[["richness", "chao1", "coverage"], "state"] == "not_applicable").all()
    assert (tests.loc[["shannon", "simpson"], "state"] == "tested").all()
    assert not {"richness", "chao1", "coverage"} & set(tables["diversity"].columns)
    assert "rarefaction" not in tables and "丰富度、Chao1 和覆盖度不适用" in zh(record["limits"])
    x = shares["S1"][shares["S1"] > 0]
    assert tables["diversity"].iloc[0]["shannon"] == pytest.approx(-(x * np.log(x)).sum())


def test_removed_singletons_stop_chao1_and_coverage(tmp_path):
    rng = np.random.default_rng(5)
    table, groups = community(rng, (4, 4), [3000] * 8)
    record, tables = run(tmp_path, {k: np.where(x == 1, 0, x) for k, x in table.items()}, groups)
    tests = tables["tests"].set_index("index")
    assert (tests.loc[["chao1", "coverage"], "state"] == "not_applicable").all()
    assert tests.loc["richness", "state"] == "tested" and tables["rarefaction"]["coverage"].isna().all()


def test_repeated_cores_count_once(tmp_path):
    rng = np.random.default_rng(6)
    table, groups = community(rng, (6, 6), [4000] * 12)
    groups["plot"] = ["P1", "P1", "P1", "P2", "P2", "P2", "P3", "P3", "P3", "P4", "P4", "P4"]
    record, tables = run(tmp_path, table, groups, unit="plot")
    assert list(tables["diversity"]["sample"]) == ["P1", "P2", "P3", "P4"]
    assert record["state"] == "not_applicable"  # twelve cores, but two plots per group
    unsaid, tables = run(tmp_path, table, groups)
    assert unsaid["state"] == "completed" and "--set unit=plot" in zh(unsaid["limits"])


def test_a_failed_library_and_an_odd_sample_are_named(tmp_path):
    rng = np.random.default_rng(7)
    table, groups = community(rng, (6, 6), [5000] * 11 + [60])
    table["S2"] = np.r_[5000, np.ones(5, int), np.zeros(144, int)]
    record, tables = run(tmp_path, table, groups)
    text = zh(record["limits"])
    assert "S12（60）" in text and "S2（" in text and "差得很远" in text
    assert tables["diversity"].set_index("sample").loc["S12", "compared"] == "too few reads"
    assert np.isnan(tables["diversity"].set_index("sample").loc["S12", "richness"])


def test_one_sample_entered_twice(tmp_path):
    rng = np.random.default_rng(8)
    table, groups = community(rng, (4, 4), [3000] * 8)
    table["S2"] = table["S1"]
    record, tables = run(tmp_path, table, groups)
    assert "S1、S2 的数据一模一样" in zh(record["limits"]) and len(tables["diversity"]) == 7
    table["S8"] = table["S1"]
    with pytest.raises(module.c.TableError, match="entered twice"):
        run(tmp_path, table, groups)


def test_the_order_of_the_samples_does_not_matter(tmp_path):
    rng = np.random.default_rng(9)
    table, groups = community(rng, (4, 4), rng.integers(2000, 5000, 8))
    _, one = run(tmp_path, table, groups, draws=20)
    turned = {name: table[name] for name in reversed(table)}
    _, other = run(tmp_path, turned, groups, draws=20)
    one, other = (t["diversity"].set_index("sample").sort_index() for t in (one, other))
    pd.testing.assert_frame_equal(one, other)


@pytest.mark.parametrize(
    "setting", [{"depth": 0}, {"draws": "many"}, {"permutations": 9}, {"group": "field"}]
)
def test_a_wrong_setting_is_a_sentence_not_a_result(tmp_path, setting):
    rng = np.random.default_rng(10)
    with pytest.raises(module.c.TableError, match=str(next(iter(setting))) + "|field"):
        run(tmp_path, *community(rng, (3, 3), [500] * 6), **setting)


def test_a_number_too_small_to_show_is_not_written_as_minus_zero():
    assert module.number(module.RICHNESS, -1e-7) == "0.0"
    assert module.number(module.RICHNESS, -0.0) == "0.0"
    assert module.number(module.COVERAGE, -1e-9) == "0.0%"
    assert module.number(module.RICHNESS, -0.6) == "-0.6"
    assert module.number(module.SHANNON, -0.0001) == "0.000"


def test_the_two_tests_disagreeing_is_said_both_ways(tmp_path):
    """A no-difference headline next to a significant permutation p must not be left unsaid."""
    rng = np.random.default_rng(7)
    reads = [6000] * 10
    table, groups = community(rng, [5, 5], reads)
    # one group varies far more than the other: Welch keeps quiet, the permutation test does not
    for i, name in enumerate(list(table)[:5]):
        table[name] = rng.multinomial(reads[i], rng.dirichlet(np.full(150, 0.05 + 0.9 * (i == 0))))
    record, tables = run(tmp_path, table, groups)
    row = tables["tests"].set_index("index")
    quiet = [i for i in row.index if row.loc[i, "p_adjusted"] >= 0.05 > row.loc[i, "permutation_p"]]
    assert quiet, "the simulated data no longer makes the two tests disagree"
    said = zh(record["limits"])
    for index in quiet:
        assert "两个检验不一致" in said
        assert f"{row.loc[index, 'permutation_p']:.3f}"[:4] in said or "p < 0.001" in said
