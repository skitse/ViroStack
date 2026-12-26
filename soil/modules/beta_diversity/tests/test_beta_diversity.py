"""The module end to end: distances by hand, depth taken out, verdicts that say what they rest on."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

FOLDER = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("beta_diversity", FOLDER / "run.py")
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


def community(rng, sizes, reads=4000, shift=0.0, spread=(0.4, 0.4, 0.4), blocks=None):
    """Samples of 120 taxa. From group to group 40 taxa trade places (``shift`` of the way)."""
    base = np.sort(rng.normal(0, 1.5, 120))
    order = rng.permutation(120)
    columns, reads = {}, np.broadcast_to(reads, sum(sizes))
    group = np.repeat(np.arange(len(sizes)), sizes)
    for i, g in enumerate(group):
        logs = base[order].copy()
        moved = logs[:40].copy()
        logs[:40] = (1 - shift * (g > 0)) * moved + shift * (g > 0) * np.roll(moved, 7 * g)
        logs += rng.normal(0, spread[g], 120) + (0 if blocks is None else blocks[:, i])
        columns[f"S{i + 1}"] = rng.multinomial(reads[i], np.exp(logs) / np.exp(logs).sum())
    return columns, {"sample": list(columns), "group": [f"g{g}" for g in group]}


def test_distances_by_hand(tmp_path):
    table = {"S1": [6, 2, 2, 0], "S2": [2, 6, 0, 2], "S3": [5, 5, 0, 0]}
    _, tables = run(tmp_path, table, {"sample": list(table), "group": ["a", "a", "b"]})
    # Equal totals, so nothing is drawn. Sum of smaller shares S1, S2: .2 + .2 = .4.
    pair = {k: tables[f"distance_{k}"].set_index("sample") for k in ("bray_curtis", "jaccard", "aitchison")}
    assert pair["bray_curtis"].loc["S1", "S2"] == pytest.approx(0.6)
    assert pair["bray_curtis"].loc["S1", "S3"] == pytest.approx(1 - (0.5 + 0.2))
    assert pair["jaccard"].loc["S1", "S2"] == pytest.approx(1 - 2 / 4)
    assert pair["jaccard"].loc["S1", "S3"] == pytest.approx(1 - 2 / 3)
    logs = np.log(np.array([[7, 3, 3, 1], [3, 7, 1, 3]]))
    centred = logs - logs.mean(axis=1, keepdims=True)
    assert pair["aitchison"].loc["S1", "S2"] == pytest.approx(np.linalg.norm(centred[0] - centred[1]))
    assert all(np.allclose(np.diag(d), 0) and np.allclose(d, d.T) for d in pair.values())


def test_averaged_distances_equal_vegans_avgdist():
    # avgdist(t(counts), sample = 414, iterations = 2000, dmethod = "bray"), rows 1-3 of tests/reference.
    folder = FOLDER.parents[1] / "tests/reference"
    counts = module.c.read_abundance(folder / "counts.tsv", counts=True)
    expected = json.loads((folder / "avgdist.json").read_text())
    found = module.distances(counts.to_numpy().astype(np.int64), 414, 300, 1)
    for measure, values in expected.items():
        off = (found[measure][np.triu_indices(15, 1)] - values) / np.mean(values)
        assert abs(off.mean()) < 0.004 and np.abs(off).max() < 0.035, measure  # both are random averages


def test_a_difference_in_depth_alone_is_not_a_difference_in_composition():
    rng = np.random.default_rng(1)
    labels, levelled, raw = pd.Series(["a"] * 6 + ["b"] * 6), np.zeros(3), 0
    for i in range(40):
        table = np.column_stack(list(community(rng, (6, 6), [1000] * 6 + [30000] * 6)[0].values()))
        found = module.distances(table, 1000, 10, i)
        levelled += [
            module.permanova.permanova(found[m], labels, permutations=199).p < 0.05 for m in module.MEASURES
        ]
        plain = module.squareform(module.between(table.astype(float), "jaccard"))
        raw += module.permanova.permanova(plain, labels, permutations=199).p < 0.05
    assert raw == 40 and levelled.max() <= 6  # 2 expected by chance


def test_a_shift_is_found_and_put_down_to_composition(tmp_path):
    rng = np.random.default_rng(2)
    record, tables = run(tmp_path, *community(rng, (6, 6, 6), shift=1.0), draws=5)
    overall = tables["permanova"].query("comparison == 'all groups'")
    assert (overall["p_adjusted"] < 0.001).all() and (overall["R2"] > 0.2).all()
    assert (tables["permanova"].query("comparison != 'all groups'")["p_adjusted"] < 0.05).all()
    text = zh(record["findings"])
    assert text.count("差异更可能来自组成本身") >= 2 and text.count("每两组之间都不同") == 3
    assert tables["coordinates"].groupby(["distance", "method"]).size().eq(18).all()


def test_a_difference_in_spread_is_not_sold_as_a_shift(tmp_path):
    rng = np.random.default_rng(3)
    record, tables = run(tmp_path, *community(rng, (4, 12), spread=(1.2, 0.3)), draws=5)
    assert (tables["dispersion"]["p"] < 0.05).all()
    claims = [f["text"]["zh"] for f in record["findings"] if f["values"]["p_adjusted"] < 0.05]
    assert len(claims) >= 2 and all("这个显著可能来自离散度" in t and "不能当证据" in t for t in claims)
    record, tables = run(tmp_path, *community(rng, (4, 12), spread=(0.3, 1.2)), draws=5)
    assert (tables["permanova"]["p"] > 0.05).all() and "可能漏掉真实的差异" in zh(record["findings"])


def test_too_few_samples_for_any_p_value_is_said(tmp_path):
    rng = np.random.default_rng(4)
    record, tables = run(tmp_path, *community(rng, (3, 3), shift=1.0), draws=2)
    row = tables["permanova"].iloc[0]
    assert row["state"] == "too_few_permutations" and row["smallest_possible_p"] == pytest.approx(0.1)
    text = zh(record["findings"])
    assert "只有 20 种排法" in text and "每组再加 1 个独立样品" in text and "不同" not in text
    table, groups = community(rng, (5, 5), shift=1.0)
    record, tables = run(tmp_path, table, groups | {"site": list("vwxyz") * 2}, draws=2, block="site")
    assert "再加 1 个区组" in zh(record["findings"])  # five pairs: 2 of 32 ways, p >= 0.0625


def test_labels_move_inside_blocks_only(tmp_path):
    rng = np.random.default_rng(5)
    sites = np.tile(rng.normal(0, 1.5, (120, 7)), 2)
    table, groups = community(rng, (7, 7), shift=0.5, blocks=sites)
    groups["site"] = [f"site {i}" for i in range(7)] * 2
    _, blocked = run(tmp_path, table, groups, block="site", draws=5)
    record, plain = run(tmp_path, table, groups, draws=5)
    assert (blocked["permanova"]["permutations"] == 2**7).all()
    assert (blocked["permanova"]["p"] < 0.05).all() and (plain["permanova"]["p"] > 0.05).all()
    assert "--set block=site" in zh(record["limits"])


@pytest.mark.parametrize("blocked", [False, True])
def test_without_a_difference_few_reports_claim_one(blocked):
    rng, runs = np.random.default_rng(6), 80
    labels = pd.Series(np.repeat(["a", "b", "c"], 5))
    block = pd.Series(list("vwxyz") * 3) if blocked else None
    single, wrong = np.zeros(3), 0
    for i in range(runs):
        sites = np.tile(rng.normal(0, 1, (120, 5)), 3) if blocked else None
        reads = rng.integers(500, 4000, 15)
        table = np.column_stack(list(community(rng, (5, 5, 5), reads, blocks=sites)[0].values()))
        found = module.distances(table, reads.min(), 5, i)
        p = np.array([module.permanova.permanova(d, labels, block, 199, i).p for d in found.values()])
        single += p < 0.05
        wrong += (module.c.adjust_pvalues(p) < 0.05).any()
    assert (single / runs).max() < 0.125 and wrong / runs < 0.125  # nominal 0.05, standard error 0.024


def test_fractions_leave_jaccard_out(tmp_path):
    rng = np.random.default_rng(7)
    table, groups = community(rng, (4, 4))
    record, tables = run(tmp_path, {k: x / x.sum() for k, x in table.items()}, groups)
    assert set(tables["permanova"]["distance"]) == {"bray_curtis", "aitchison"}
    assert "Jaccard 不适用" in zh(record["limits"]) and not (tmp_path / "out/distance_jaccard.tsv").exists()


@pytest.mark.parametrize(
    "sizes, reason", [((5,), "只有 g0 一个组"), ((2, 1), "g0（2 个）、g1（1 个）"), ((1, 1), "g1")]
)
def test_designs_without_a_comparison(tmp_path, sizes, reason):
    record, tables = run(tmp_path, *community(np.random.default_rng(8), sizes), draws=2)
    assert record["state"] == "not_applicable" and record["findings"] == [] and reason in zh(record["limits"])
    assert (tables["permanova"]["state"] == "too_few_samples").all() and tables["permanova"]["p"].isna().all()


def test_the_same_taxa_everywhere_leave_jaccard_nothing_to_compare(tmp_path):
    table = {f"S{i}": [500 + 30 * i, 400, 300 + 7 * i * i] for i in range(8)}
    record, tables = run(tmp_path, table, {"sample": list(table), "group": list("aaaabbbb")}, draws=2)
    states = tables["permanova"].set_index("distance")["state"]
    assert states["jaccard"] == "no_variation" and states["bray_curtis"] == "tested"
    assert "所有样品之间的距离都是 0" in zh(record["findings"])
