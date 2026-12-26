"""No score without a signal, whatever tempts the model; a signal that is there is found, with its features."""

import dataclasses
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GridSearchCV, PredefinedSplit, cross_val_predict

FOLDER = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("group_prediction", FOLDER / "run.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
forest = module.forest
QUICK = {"repeats": 3, "permutations": 39, "trees": 30}


def run(tmp_path, table, groups, **settings):
    table, groups, out = pd.DataFrame(table), pd.DataFrame(groups), tmp_path / "out"
    table.index = [f"f{i}" for i in range(len(table))]
    table.to_csv(tmp_path / "abundance.tsv", sep="\t", index_label="feature")
    groups.to_csv(tmp_path / "groups.tsv", sep="\t", index=False)
    given = [f"abundance={tmp_path / 'abundance.tsv'}", f"groups={tmp_path / 'groups.tsv'}"]
    argv = [part for text in given for part in ("--input", text)] + ["--out", str(out)]
    for name, value in (QUICK | settings).items():
        argv += ["--set", f"{name}={json.dumps(value)}"]
    module.main(argv)
    record = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    tables = {path.stem: pd.read_csv(path, sep="\t") for path in out.glob("*.tsv")}
    return record, tables


def zh(items):
    return " ".join((item.get("text") or item)["zh"] for item in items)


def community(rng, effect, reads=4000, taxa=120, spread=1.0):
    """Reads of samples whose log abundances are shifted by ``effect`` (samples x some taxa)."""
    logs = rng.normal(0, 1.5, taxa) + rng.normal(0, spread, (len(effect), taxa))
    logs[:, : np.shape(effect)[1]] += effect
    share = np.exp(logs) / np.exp(logs).sum(axis=1, keepdims=True)
    return np.array([rng.multinomial(n, p) for n, p in zip(np.broadcast_to(reads, len(share)), share)])


def table(counts, **columns):
    names = [f"S{i + 1}" for i in range(len(counts))]
    return dict(zip(names, counts)), {"sample": names} | columns


def codes(*sizes):
    return np.repeat(np.arange(len(sizes)), sizes)


def scores(x, y, blocks=None, runs=1, trees=30, seed=0):
    x = x.astype(np.float32)
    return np.mean(
        [forest.score(forest.run(x, y, blocks, 5, trees, (seed, r), False), y) for r in range(runs)]
    )


# --- by hand ------------------------------------------------------------------------------------------------


def test_scores_by_hand():
    y = np.eye(2)[[0, 0, 0, 0, 1, 1]]
    votes = np.array([[0.9, 0.1], [0.8, 0.2], [0.5, 0.5], [0.3, 0.7], [0.4, 0.6], [0.6, 0.4]])
    result = forest.Run(votes, None, None, [], [], None, None)
    # Group 0: 1, 1, a tie for 1/2, 0 of four samples; group 1: 1 of 2.
    assert forest.score(result, y) == pytest.approx((2.5 / 4 + 1 / 2) / 2)
    assert forest.sample_weights(y) == pytest.approx([1 / 8] * 4 + [1 / 4] * 2)
    number = np.array([[1.0], [2.0], [6.0]])
    result = forest.Run(
        np.array([[2.0], [2.0], [5.0]]), np.array([[4.0], [3.5], [1.5]]), None, [], [], None, None
    )
    assert forest.score(result, number) == pytest.approx(1 - 2 / (9 + 2.25 + 20.25))
    # Wilson interval of 8 out of 10, as in textbooks.
    assert module.wilson(0.8, 10) == pytest.approx((0.4902, 0.9433), abs=1e-4)


def test_importance_of_one_split_by_hand():
    # The feature decides everything. Of the others, two in five lie on the wrong side for a sample of either group.
    x = np.array([[0], [0], [1], [1]], np.float32)
    y = np.eye(2)[[0, 0, 1, 1]]
    trees = [t for t in forest.grow(x, y, 1, 30, np.random.default_rng(1)) if t.node_count == 3]
    others = np.array([[0], [0], [0], [1], [1]], np.float32)
    assert len(trees) > 20
    assert forest.importance(trees, x, y, others) == pytest.approx(np.array([[0.4, 0.4, 0.6, 0.6]]))


# --- against scikit-learn -----------------------------------------------------------------------------------


@pytest.mark.parametrize("groups", [True, False])
def test_importance_is_the_mean_of_many_shufflings(groups):
    rng = np.random.default_rng(3)
    x = rng.normal(0, 1, (40, 8)).astype(np.float32)
    signal = x[:, 0] - x[:, 1] + rng.normal(0, 0.5, 40)
    y = np.eye(2)[(signal > 0).astype(int)] if groups else signal[:, None]
    grown = forest.grow(x[:25], y[:25], 3, 30, rng)
    mine = forest.importance(grown, x[25:], y[25:], x[25:]).mean(axis=1)

    class Model:
        def fit(self, *_):
            return self

    def score(_, rows, target):
        guess = forest.predict(grown, rows.astype(np.float32))
        if groups:
            return (guess * target).sum(axis=1).mean()
        return -((guess - target) ** 2).mean()

    found = permutation_importance(Model(), x[25:], y[25:], scoring=score, n_repeats=400, random_state=1)
    assert np.allclose(mine, found.importances_mean, atol=4 * found.importances_std.max() / 20)


@pytest.mark.parametrize("groups", [True, False])
def test_as_accurate_as_the_forest_of_scikit_learn(groups):
    rng, mine, theirs = np.random.default_rng(4), [], []
    for i in range(5):
        side = codes(12, 12)
        z = side * 2.0 - 1 if groups else rng.uniform(-1.7, 1.7, 24)
        y = np.eye(2)[side] if groups else z[:, None]
        x = community(rng, 0.7 * z[:, None] * np.ones(15)).astype(np.float32)
        own = forest.run(x, y, None, 5, 40, i, False)
        kind = RandomForestClassifier if groups else RandomForestRegressor
        model = GridSearchCV(kind(40, random_state=i), {"max_features": [11, 27, 66]}, cv=3)
        guess = cross_val_predict(model, x, side if groups else z, cv=PredefinedSplit(own.fold))
        guess = np.eye(2)[guess] if groups else guess[:, None]
        mine.append(forest.score(own, y))
        theirs.append(forest.score(dataclasses.replace(own, prediction=guess), y))
    # One data set differs by 0.08 (standard deviation); over 60 the means differ by 0.02 and 0.01, see README.
    assert np.mean(mine) == pytest.approx(np.mean(theirs), abs=2.5 * 0.08 / 5**0.5)
    assert np.mean(mine) > (0.7 if groups else 0.2)


# --- nothing there ------------------------------------------------------------------------------------------


def test_no_signal_gives_the_score_of_guessing():
    rng, two, uneven, number = np.random.default_rng(5), [], [], []
    for i in range(30):
        two.append(scores(community(rng, np.zeros((16, 0))), np.eye(2)[codes(8, 8)], seed=i))
        uneven.append(scores(community(rng, np.zeros((26, 0))), np.eye(2)[codes(20, 6)], seed=i))
        number.append(scores(community(rng, np.zeros((16, 0))), rng.normal(0, 1, (16, 1)), seed=i))
    assert abs(np.mean(two) - 0.5) < 0.07 and abs(np.mean(uneven) - 0.5) < 0.07  # standard error 0.025
    assert -0.25 < np.mean(number) < 0.03


def test_choosing_features_before_the_folds_would_invent_a_signal():
    """Why everything that looks at the groups has to stay inside the training samples."""
    rng, y, honest, leaking = np.random.default_rng(6), codes(8, 8), [], []
    for i in range(12):
        x = community(rng, np.zeros((16, 0)), taxa=400)
        gap = np.abs(x[y == 0].mean(axis=0) - x[y == 1].mean(axis=0)) / (x.std(axis=0) + 1e-9)
        leaking.append(scores(x[:, np.argsort(-gap)[:10]], np.eye(2)[y], seed=i))
        honest.append(scores(x, np.eye(2)[y], seed=i))
    assert np.mean(leaking) > 0.7 and np.mean(honest) < 0.6


def test_samples_of_one_block_stay_together():
    rng = np.random.default_rng(7)
    # Ten plots with four samples each: all the likeness is between samples of one plot, none between groups.
    plots, together, apart = codes(*[4] * 10), [], []
    y = np.eye(2)[(plots % 2)]
    for i in range(10):
        x = community(rng, rng.normal(0, 1.5, (10, 60))[plots], spread=0.3)
        together.append(scores(x, y, plots, seed=i))
        apart.append(scores(x, y, seed=i))
    assert np.mean(apart) > 0.9 and np.mean(together) < 0.65
    for blocks in (plots, codes(*[1] * 5, *[3] * 6)):
        for target in (np.eye(2)[blocks % 2], rng.normal(0, 1, (len(blocks), 1))):
            fold = forest.deal(target, blocks, 5, rng)
            assert set(fold) == set(range(5))
            assert (pd.Series(fold).groupby(blocks).nunique() == 1).all()


def test_folds_hold_equal_shares_of_every_group_and_range():
    rng = np.random.default_rng(8)
    fold = forest.deal(np.eye(3)[codes(10, 5, 7)], None, 5, rng)
    table = pd.crosstab(codes(10, 5, 7), fold).to_numpy()
    assert (table.max(axis=1) - table.min(axis=1) <= 1).all() and np.ptp(table.sum(axis=0)) <= 1
    fold = forest.deal(np.arange(20.0)[:, None], None, 5, rng)
    assert all(set(fold[i : i + 5]) == set(range(5)) for i in range(0, 20, 5))


def test_depth_alone_does_not_tell_groups_apart(tmp_path):
    rng = np.random.default_rng(9)
    reads = [1000] * 8 + [30000] * 8
    kept, raw = [], []
    for i in range(12):
        x = community(rng, np.zeros((16, 0)), reads, taxa=300)
        frame = pd.DataFrame(x.T.astype(float), columns=[f"S{k}" for k in range(16)])
        level = module.level(
            frame, pd.Series(list("ab"), [0, 1])[codes(8, 8)].set_axis(frame.columns), None, True
        )
        kept.append(scores(module.subsamples(frame, level, 1, i)[0], np.eye(2)[codes(8, 8)], seed=i))
        raw.append(scores(x / x.sum(axis=1, keepdims=True), np.eye(2)[codes(8, 8)], seed=i))
    assert np.mean(raw) > 0.9 and np.mean(kept) < 0.62
    record, _ = run(tmp_path, *table(x, group=["a"] * 8 + ["b"] * 8), group="group")
    assert "测序深度差得很大" in zh(record["limits"])


def test_shuffling_gives_few_false_alarms():
    """The p value of the module, from the same steps with fewer trees: 5 in 100 at most, plus chance."""
    rng, runs, alarms = np.random.default_rng(10), 30, 0
    labels = pd.Series(list("ab") * 5, [f"S{i}" for i in range(10)])
    block = pd.Series(codes(*[2] * 5), labels.index)
    ways, times, exact = module.shufflings(labels, block, labels.index, 199, 1)
    assert exact and len(ways) == 16 and times.sum() == 32
    for i in range(runs):
        x = community(rng, rng.normal(0, 1, (5, 60))[block]).astype(np.float32)
        one = [
            forest.several([x], np.eye(2)[way], block.to_numpy(), 3, 10, (i, k))[0]
            for k, way in enumerate(ways)
        ]
        alarms += times[np.array(one) >= one[0] - 1e-9].sum() / times.sum() <= 0.125
    assert alarms / runs < 0.31  # nominal 0.125, standard error 0.06


# --- something there ----------------------------------------------------------------------------------------


def test_groups_with_different_taxa_are_told_apart_by_those(tmp_path):
    rng = np.random.default_rng(11)
    side = codes(10, 10, 6)
    effect = np.zeros((26, 6))
    effect[side == 1, :3] = 4, -4, 4
    effect[side == 2, 3:] = 4, -4, 4
    names = np.array(["林地", "草地 2", "farm"])[side]
    record, tables = run(tmp_path, *table(community(rng, effect), group=names), group="group")
    first = tables["performance"].iloc[0]
    assert (
        first["value"] > 0.8
        and first["p"] == pytest.approx(1 / 40)
        and first["guess"] == pytest.approx(1 / 3)
    )
    assert first["low"] < first["value"] <= first["high"] <= 1
    clear = tables["importance"].query("p_adjusted < 0.05")
    assert len(clear) >= 3 and set(clear["feature"]) <= {f"f{i}" for i in range(6)}
    assert (clear["top10_share"] > 0.8).all()
    text = zh(record["findings"])
    assert (
        "群落能把各组分开" in text
        and "模型最依赖" in text
        and "“草地 2” 最多" in text
        and "farm 最多" in text
    )
    assert (tables["predictions"]["group"] == tables["predictions"]["predicted"]).mean() > 0.8
    shares = tables["confusion"].filter(like="taken_for").to_numpy()
    assert np.allclose(shares.sum(axis=1), 1) and np.diag(shares).mean() == pytest.approx(first["value"])


def test_a_large_group_does_not_make_a_useless_model_look_good(tmp_path):
    rng = np.random.default_rng(12)
    names = ["a"] * 30 + ["b"] * 6
    record, tables = run(tmp_path, *table(community(rng, np.zeros((36, 0))), group=names), group="group")
    text = zh(record["findings"])
    assert "没有看出群落能区分各组" in text and "全部猜成 a 也有 83%" in text
    assert "没有意义" in zh(record["limits"])


def test_a_soil_property_is_predicted(tmp_path):
    rng = np.random.default_rng(13)
    ph = rng.uniform(4, 8, 30)
    effect = np.outer(ph - 6, [2, 2, -2, -2])
    given = table(community(rng, effect, spread=0.5), ph=ph.round(2), use=list("abc") * 10)
    record, tables = run(tmp_path, *given, target="ph", group="use")
    measures = tables["performance"].set_index("measure")
    assert measures.loc["r_squared", "value"] > 0.6 and measures.loc["r_squared", "p"] == pytest.approx(
        1 / 40
    )
    assert measures.loc["mean_absolute_error", "value"] < measures.loc["mean_absolute_error", "guess"] / 1.5
    best = tables["importance"].iloc[:4].set_index("feature")
    assert set(best.index) == {"f0", "f1", "f2", "f3"}
    assert (np.sign(best.loc[["f0", "f1", "f2", "f3"], "rank_correlation"]) == [1, 1, -1, -1]).all()
    assert "f1" in best.loc["f0", "together_with"] and "分摊" in zh(record["limits"])


def test_a_property_that_only_follows_the_groups_is_not_sold_as_a_link(tmp_path):
    rng = np.random.default_rng(14)
    side = codes(12, 12)
    effect = np.outer(side, [3.0] * 10)
    soc = side * 10 + rng.normal(0, 1, 24)
    record, tables = run(
        tmp_path, *table(community(rng, effect), soc=soc, use=side), target="soc", group="use"
    )
    assert tables["performance"].set_index("measure").loc["r_squared_of_group_means", "value"] > 0.9
    assert "模型可能只是认出了样品属于哪一组" in zh(record["findings"])


# --- designs ------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "columns, settings, reason",
    [
        ({"group": list("aaaabbbbb")}, {"group": "group"}, "a 再加 1 个"),
        ({"group": list("aaaaaaaaa")}, {"group": "group"}, "只有 a 一个组"),
        ({"group": list("aaaaabbbb")}, {}, "没有分组列"),
        ({"ph": range(9)}, {"target": "ph"}, "至少要 10 个"),
        ({"group": list("aaaaabbbb"), "ph": [None] * 9}, {"target": "ph"}, "没有 ph 的数值"),
    ],
)
def test_too_little_data_is_said_not_modelled(tmp_path, columns, settings, reason):
    counts = community(np.random.default_rng(15), np.zeros((9, 0)))
    record, tables = run(tmp_path, *table(counts, **columns), **settings)
    assert record["state"] == "not_applicable" and reason in zh(record["limits"]) and not tables


def test_repeats_of_a_plot_are_one_sample(tmp_path):
    rng = np.random.default_rng(16)
    plots = codes(*[2] * 12)
    x = community(rng, rng.normal(0, 1, (12, 60))[plots], spread=0.2)
    names = {"group": [f"g{p % 2}" for p in plots], "plot": [f"p{p}" for p in plots]}
    record, tables = run(tmp_path, *table(x, **names), group="group", block="plot")
    assert len(tables["predictions"]) == 12 and "已把 24 个样品合并成 12 个" in zh(record["limits"])
    record, tables = run(tmp_path, *table(x, ph=plots * 0.3, plot=names["plot"]), target="ph", block="plot")
    assert len(tables["predictions"]) == 12 and "重复取样，不是区组" in zh(record["limits"])


def test_a_design_that_cannot_reach_significance_says_so(tmp_path):
    rng = np.random.default_rng(17)
    side, site = np.tile([0, 1], 5), codes(*[2] * 5)
    x = community(rng, np.outer(side, [4.0] * 10))
    record, tables = run(
        tmp_path, *table(x, group=side, site=[f"s{s}" for s in site]), group="group", block="site"
    )
    assert (
        tables["performance"].loc[0, "p"] == pytest.approx(2 / 32)
        and tables["shuffled"]["counted"].sum() == 30
    )
    assert "只有 32 种排法" in zh(record["limits"]) and "0.062" in zh(record["limits"])


def test_the_same_seed_gives_the_same_result(tmp_path):
    x = community(np.random.default_rng(18), np.outer(codes(6, 6), [1.0] * 10))
    given = table(x, group=list("aaaaaabbbbbb"))
    (tmp_path / "1").mkdir(), (tmp_path / "2").mkdir()
    one, two = (run(tmp_path / k, *given, group="group")[1] for k in "12")
    assert all(one[name].equals(two[name]) for name in one)


@pytest.mark.parametrize(
    "settings, message",
    [
        ({"group": "group", "folds": 1}, "folds must be between 3 and 20"),
        ({"group": "group", "permutations": 5}, "permutations must be at least 39"),
        ({"target": "group"}, "'a' is not a number"),
        ({"group": "nothing"}, "no column 'nothing'"),
    ],
)
def test_wrong_settings_are_named(tmp_path, settings, message):
    counts = community(np.random.default_rng(19), np.zeros((10, 0)))
    with pytest.raises(module.c.TableError, match=message):
        run(tmp_path, *table(counts, group=list("aaaaabbbbb")), **settings)
