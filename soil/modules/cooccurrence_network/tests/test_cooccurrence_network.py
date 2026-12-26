"""Correlations against FastSpar; no edges from nothing, planted ones found, groups compared fairly."""

import json
import sys
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import run  # noqa: E402
import sparcc as s  # noqa: E402

SETTINGS = {"seed": 1, "draws": 3, "permutations": 20, "false_edges": 0.05, "min_prevalence": 0.5}


def community(rng, samples, features=60, load=None, depth=0.3):
    """Counts of independent features, or with the shared factors of ``load`` (features x factors)."""
    level = rng.normal(0, 1.5, features) + rng.normal(0, 1, (samples, features))
    if load is not None:
        level = level * 0.6 + rng.normal(size=(samples, load.shape[1])) @ load.T
    share = np.exp(level)
    reads = 10000 * np.exp(rng.normal(0, depth, samples))
    counts = rng.poisson(share / share.sum(axis=1, keepdims=True) * reads[:, None]).T
    names = [f"f{i}" for i in range(features)]
    return pd.DataFrame(counts, index=names, columns=[f"s{i}" for i in range(samples)], dtype=float)


def test_correlations_like_fastspar():
    counts = pd.read_csv(HERE.parent / "example/abundance.tsv", sep="\t", index_col=0).iloc[:, :26]
    theirs = pd.read_csv(HERE / "fastspar_forest.tsv", sep="\t", index_col=0).loc[counts.index, counts.index]
    ours = s.estimate(s.log_draws(counts.to_numpy(), 60, np.random.default_rng(1)))
    pairs = np.triu_indices(len(counts), 1)
    gap = np.abs(ours - theirs.to_numpy())[pairs]
    assert np.median(gap) < 0.01 and np.quantile(gap, 0.99) < 0.05  # both draw at random


def test_the_variance_equations_by_hand():
    # Four independent features with log variances 1, 1, 4, 4 and exactly zero covariances.
    base = np.array([[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]] * 2, dtype=float)
    base = np.vstack([base, -base])
    logs = base * np.sqrt([1, 1, 4, 4]) * np.sqrt(15 / 16)
    assert np.allclose(s.sparcc(logs), np.eye(4), atol=1e-9)
    # Adding any total to a sample (depth, closure) must change nothing.
    moved = logs + np.random.default_rng(1).normal(0, 3, (16, 1))
    assert np.allclose(s.sparcc(moved), np.eye(4), atol=1e-9)


def test_the_threshold_by_hand():
    # Two shuffled tables of four pairs; one of eight null values reaches 0.8, none 0.9.
    null = np.array([[0.1, 0.2, 0.3, 0.8], [0.1, 0.1, 0.2, 0.3]])
    limit, share, q = s.threshold(np.array([0.95, -0.9, 0.5, 0.1]), null, 0.2)
    # At 0.9: (0 + 1) / 3 pairs by chance among 2 found = 1/6; at 0.5: (1 + 1) / 3 among 3 = 2/9; at 0.1: (8 + 1) / 3 among 4.
    assert limit == 0.9 and share == pytest.approx(1 / 6)
    assert q == pytest.approx([1 / 6, 1 / 6, 2 / 9, 3 / 4])


@pytest.mark.parametrize("depth", [0.3, 1.0])
def test_unrelated_features_give_almost_no_edges(depth):
    edges = []
    for seed in range(20):
        counts = community(np.random.default_rng(seed), 20, depth=depth)
        counts = counts.loc[run.choose_features(counts, 0.5, 200)[0]]
        table, _, _ = run.build(counts, SETTINGS)
        edges.append(int((table["q"] <= 0.05).sum()))
    # About one table in twenty may have an edge; pairs tested: about 1700 per table.
    assert np.mean(np.array(edges) > 0) <= 0.2 and np.mean(edges) < 1


def test_differences_between_groups_make_no_edges_once_removed():
    rng = np.random.default_rng(3)
    a, b = community(rng, 10), community(rng, 10)
    b.iloc[:20] *= 20
    both = pd.concat([a, b.add_prefix("b")], axis=1)
    labels = np.array(["a"] * 10 + ["b"] * 10)
    assert (run.build(both, SETTINGS)[0]["q"] <= 0.05).sum() > 20  # habitat alone fills the network
    assert (run.build(both, SETTINGS, labels)[0]["q"] <= 0.05).sum() <= 1


def test_a_planted_module_is_found():
    load = np.zeros((60, 1))
    load[:8] = 1.3
    counts = community(np.random.default_rng(5), 40, load=load)
    table, _, _ = run.build(counts, SETTINGS)
    kept = table[table["q"] <= 0.05]
    inside = kept["feature_1"].isin([f"f{i}" for i in range(8)]) & kept["feature_2"].isin(
        [f"f{i}" for i in range(8)]
    )
    assert inside.sum() >= 20 and (~inside).sum() <= 4 and (kept["correlation"][inside] > 0).all()


def test_roles_by_hand():
    # Two triangles joined by 0-3: node 0 has two links inside and one outside, Pi = 1 - (4 + 1) / 9.
    graph = nx.Graph([(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5), (0, 3)])
    table = run.roles(graph, [[0, 1, 2], [3, 4, 5]])
    assert table.loc[0, "pi"] == pytest.approx(4 / 9) and table.loc[1, "pi"] == 0 and table.loc[0, "zi"] == 0
    assert set(table["role"]) == {"network too small"}
    assert run.shape(graph, 1)["modules"] == 2


def test_groups_with_the_same_structure_do_not_differ():
    """More samples in one group must not pass for a different network."""
    load = np.zeros((40, 2))
    load[:7, 0], load[7:14, 1] = 1.3, 1.3
    ps = []
    for seed in range(12):
        rng = np.random.default_rng(seed)
        counts = community(rng, 45, 40, load)
        labels = pd.Series(["a"] * 30 + ["b"] * 15, index=counts.columns)
        rows, _, size = run.compare(counts, labels, ["a", "b"], SETTINGS | {"permutations": 39}, repeats=6)
        assert size == 15
        ps += [r["p"] for r in rows if np.isfinite(r["p"])]
    assert np.mean(np.array(ps) <= 0.05) <= 0.15


def launch(folder, counts, groups, *settings):
    counts.to_csv(folder / "a.tsv", sep="\t", index_label="feature")
    groups.to_csv(folder / "g.tsv", sep="\t", index_label="sample")
    arguments = ["--input", f"abundance={folder / 'a.tsv'}", "--input", f"groups={folder / 'g.tsv'}"]
    for item in ("permutations=20", "draws=3", *settings):
        arguments += ["--set", item]
    run.main([*arguments, "--out", str(folder / "o")])
    return json.loads((folder / "o/summary.json").read_text())


def test_too_few_samples_and_too_few_per_group(tmp_path):
    counts = community(np.random.default_rng(1), 20)
    groups = pd.DataFrame({"组 别": ["林 地"] * 10 + ["农田"] * 10, "plot": range(20)}, index=counts.columns)
    record = launch(tmp_path, counts, groups, "group=组 别")
    assert record["state"] == "completed" and "改用全部 20 个样品" in " ".join(
        v["zh"] for v in record["limits"]
    )
    record = launch(tmp_path, counts.iloc[:, :12], groups, "group=组 别")
    assert record["state"] == "not_applicable" and "林 地（10 个）" in record["limits"][0]["zh"]
    groups["plot"] = [i // 2 for i in range(20)]
    record = launch(tmp_path, counts, groups, "group=组 别", "block=plot")
    assert record["state"] == "not_applicable"  # 20 samples, 10 independent ones


def test_shares_are_refused(tmp_path):
    counts = community(np.random.default_rng(1), 20) / 3
    groups = pd.DataFrame({"g": ["a"] * 20}, index=counts.columns)
    assert launch(tmp_path, counts, groups)["state"] == "not_applicable"


def test_the_whole_set_is_named_in_chinese_when_there_is_no_group(tmp_path):
    """With no group column the one network is "all samples" inside the code, never in the text."""
    counts = community(np.random.default_rng(1), 12)
    groups = pd.DataFrame({"组 别": ["林 地"] * 12}, index=counts.columns)
    for settings in ([], ["group=组 别"]):
        record = launch(tmp_path, counts, groups, *settings)
        said = " ".join(v["zh"] for v in record["limits"]) + " ".join(
            v["text"]["zh"] for v in record["findings"]
        )
        assert record["state"] == "not_applicable" and "all samples" not in said
    assert "全部样品（12 个）" in record["limits"][0]["zh"] or "林 地（12 个）" in record["limits"][0]["zh"]


def test_a_correlation_beyond_one_is_no_estimate_and_sets_no_threshold():
    """An impossible value means the assumptions failed for that pair; passed off as 1 it hides every edge."""
    # Nine features whose amounts are unrelated, and a tenth that never moves: its variance solves to zero.
    rng = np.random.default_rng(3)
    logs = np.log(np.exp(rng.normal(0, 1, (30, 10))) / 10)
    logs[:, 9] = -2.3
    r = s.sparcc(logs)
    assert np.isnan(r[9]).sum() and np.nanmax(np.abs(r[np.triu_indices(10, 1)])) <= 1
    # Such a pair is not an edge, and must not count as a chance correlation of 1 either
    null = np.array([[0.1, 0.2, np.nan, 0.8], [0.1, 0.1, np.nan, 0.3]])
    limit, share, q = s.threshold(np.array([0.95, -0.9, np.nan, 0.1]), null, 0.2)
    assert limit == 0.9 and share == pytest.approx(1 / 6) and np.isnan(q[2])


def test_one_feature_that_never_moves_does_not_cost_the_network_every_edge(tmp_path):
    """A spike-in, or a count that is always the same, used to empty the whole network without a word.

    Its own variance comes out at nothing, so pairs with it break the assumption and come out beyond 1.
    Taken for a correlation of 1, those pairs put the chance threshold above every real edge.
    """
    load = np.zeros((60, 1))
    load[:8] = 1.3
    counts = community(np.random.default_rng(5), 40, load=load, depth=0.05)
    counts.loc["f7"] = 500.0  # the same count in every sample, with little else to vary the depth
    table, limit, _ = run.build(counts, SETTINGS)
    kept = table[table["q"] <= 0.05]
    planted = [f"f{i}" for i in range(8)]
    inside = kept["feature_1"].isin(planted) & kept["feature_2"].isin(planted)
    assert np.isfinite(limit) and inside.sum() >= 15
    groups = pd.DataFrame({"g": ["a"] * 20 + ["b"] * 20}, index=counts.columns)
    record = launch(tmp_path, counts, groups, "group=g")
    assert record["state"] == "completed"


def test_a_sample_entered_twice_is_counted_once(tmp_path):
    """A copied column is not a second sample: it agrees with itself in every pair of taxa."""
    counts = community(np.random.default_rng(4), 20)
    counts["s19"] = counts["s3"]
    groups = pd.DataFrame({"g": ["a"] * 20}, index=counts.columns)
    record = launch(tmp_path, counts, groups, "group=g", "min_samples=15")
    said = " ".join(v["zh"] for v in record["limits"])
    assert "s3、s19（留下 s3）" in said and "每组只算一个样品" in said
    counted = [f["values"]["samples"] for f in record["findings"] if "samples" in f.get("values", {})]
    assert counted and all(n == 19 for n in counted)


def test_the_modules_are_the_best_of_several_starts_and_the_noise_is_named(tmp_path):
    """One Louvain start is a coin toss, and the topology numbers move with the seed either way."""
    graph = nx.Graph()
    for part in range(3):  # three cliques joined in a line: the division is clear
        nodes = [f"{part}-{i}" for i in range(6)]
        graph.add_edges_from((a, b) for i, a in enumerate(nodes) for b in nodes[i + 1 :])
        if part:
            graph.add_edge(f"{part - 1}-0", f"{part}-0")
    parts, counted = run.modules_of(graph, 1)
    assert len(parts) == 3 and counted[0] == counted[-1] == 3
    best = nx.community.modularity(graph, parts, weight=None)
    for seed in range(1, 6):
        one = nx.community.louvain_communities(graph, weight=None, seed=seed)
        assert nx.community.modularity(graph, one, weight=None) <= best + 1e-12
    counts = community(np.random.default_rng(5), 20)
    groups = pd.DataFrame({"g": ["a"] * 20}, index=counts.columns)
    record = launch(tmp_path, counts, groups, "group=g", "min_samples=15")
    said = " ".join(v["zh"] for v in record["limits"])
    assert "换一个随机种子就会变" in said and "低于默认值" in said
