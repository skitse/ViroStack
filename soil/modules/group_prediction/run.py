"""Can samples be told apart by their community, or a soil property predicted from it, and by which features?"""

import math
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FOLDER = Path(__file__).resolve().parent
sys.path[:0] = [str(FOLDER.parents[1]), str(FOLDER)]
import community as c  # noqa: E402
import forest  # noqa: E402
from community import depth, design, figures, options  # noqa: E402
from community.level import level  # noqa: E402
from community.taxa import called  # noqa: E402
from community.text import both, names, p, quoted, some  # noqa: E402

figures.style()

PER_GROUP = 5  # independent samples a group needs: one for every outer fold
FOR_NUMBERS, VALUES = 10, 5  # samples, and different values among them, that a number needs
SHUFFLED_RUNS = 3  # foldings behind the score of one shuffled labeling
SHOWN = 15
TOGETHER = 0.8  # rank correlation at which two features are taken to share their importance
QUESTION = both(
    "只看群落组成，能不能认出样品属于哪一组，或者预测出某个土壤指标？靠的是哪些类群？",
    "Can the group of a sample, or a soil property, be told from its community alone, and from which taxa?",
)


def main(argv=None):
    inputs, settings, out = c.start(__file__, argv)
    abundance = c.read_abundance(inputs["abundance"])
    groups = c.read_groups(inputs["groups"], abundance.columns)
    taxonomy = None if inputs["taxonomy"] is None else c.read_labels(inputs["taxonomy"])
    group, target, block, unit = (options.column(settings, k) for k in ("group", "target", "block", "unit"))
    folds, trees = options.whole(settings, "folds", 3, 20), options.whole(settings, "trees", 10)
    repeats, permutations = options.whole(settings, "repeats"), options.whole(settings, "permutations", 39)
    seed = options.whole(settings, "seed", 0)
    wanted = None if settings["depth"] is None else options.whole(settings, "depth")
    counts = depth.is_counts(abundance)

    def stop(reasons):
        c.write_summary(
            out / "summary.json",
            module="group_prediction",
            state=c.NOT_APPLICABLE,
            question=QUESTION,
            method=both(
                "随机森林加嵌套交叉验证；这份数据不够做。",
                "Random forest with nested cross-validation; not run.",
            ),
            findings=[],
            limits=reasons,
            settings=settings,
        )

    if target is not None:
        abundance, groups, values, block, notes = with_numbers(abundance, groups, target, block, unit, counts)
        labels = None
    elif group is not None:
        data = design.independent_samples(abundance, groups, group, block, unit, counts)
        abundance, groups, labels, block, notes = (
            data.abundance,
            data.groups,
            data.labels,
            data.block,
            data.notes,
        )
    else:
        return stop(
            [
                both(
                    "没有分组列，也没有指定要预测的指标。用 --set group=列名 或 --set target=列名 指定一个。",
                    "There is neither a grouping column nor a property to predict: --set group=COLUMN or "
                    "--set target=COLUMN.",
                )
            ]
        )
    if not abundance.shape[1]:
        return stop(notes)
    levelled = level(abundance, labels, wanted, counts)
    limits = [*notes, *levelled.notes]
    table = levelled.abundance
    if labels is None:
        values = values[table.columns]
        reasons = too_few_numbers(target, values, block, table)
    else:
        labels, reasons, dropped = large_groups(labels[table.columns], block)
        limits += dropped
        table = table[labels.index]
    if reasons:
        return stop([*reasons, *limits])
    block = None if block is None else block[table.columns]
    side = None  # groups to show and to compare with when a number is predicted
    if labels is None and group is not None and group in groups.columns:
        side = c.group_labels(groups, group)[table.columns]

    kinds = [] if labels is None else list(dict.fromkeys(labels))
    y = (
        values.to_numpy(float)[:, None]
        if labels is None
        else np.eye(len(kinds))[[kinds.index(k) for k in labels]]
    )
    ways, times, exact = shufflings(labels, block, table.columns, permutations, seed)
    blocks = None if block is None else pd.factorize(block)[0]
    smallest = len(y) // 2 if labels is None else int(labels.value_counts().min())
    folds = min(folds, smallest) if blocks is None else min(folds, blocks.max() + 1)
    table = table[
        (table > 0).sum(axis=1) >= 2
    ]  # what occurs in one sample never passes the filter in the folds
    if table.empty:
        return stop(
            [
                both("没有一个特征在两个以上的样品里出现。", "No feature occurs in more than one sample."),
                *limits,
            ]
        )
    drawn = subsamples(table, levelled, repeats, seed)
    runs = min(SHUFFLED_RUNS, repeats)
    with Parallel(n_jobs=-1) as pool:
        seen = pool(
            delayed(forest.run)(drawn[r], y, blocks, folds, trees, (seed, 0, r)) for r in range(repeats)
        )
        shuffled = pool(
            delayed(forest.several)(
                [drawn[(i + r) % repeats] for r in range(runs)],
                y[way] if labels is None else np.eye(len(kinds))[way],
                blocks,
                folds,
                trees,
                (seed, i),
            )
            for i, way in enumerate(ways[1:], 1)
        )
    result = summarise(seen, shuffled, times, y, kinds)
    ranking = rank(result, table, levelled, labels, None if labels is not None else values)
    if side is not None:
        result["by_group"] = by_group_means(seen, y, side)
    write_tables(
        out, result, ranking, seen, table, labels, kinds, values if labels is None else None, times, taxonomy
    )
    draw_performance(
        result, labels, kinds, target, values if labels is None else None, side, out / "performance"
    )
    spreads = pd.DataFrame(result["spread"], columns=table.index)
    draw_importance(result, ranking, spreads, kinds, target, taxonomy, out / "importance")

    limits += about_design(labels, kinds, block, result, target, exact, len(y), folds)
    limits += about_importance(result, ranking, taxonomy)
    limits += about_meaning(kinds, side, taxonomy, table)
    table_list = [
        ("performance.tsv", "模型对没见过的样品猜得多准", "How well unseen samples are predicted"),
        ("predictions.tsv", "每个样品的预测", "Prediction of every sample"),
        ("importance.tsv", "每个特征的重要性", "Importance of every feature"),
        ("shuffled.tsv", "打乱以后重做的成绩", "Scores with shuffled labels"),
        ("folds.tsv", "每一折用了多少样品和特征", "Samples and features used in every fold"),
    ]
    if labels is not None:
        table_list.insert(1, ("confusion.tsv", "各组被认成哪一组", "Which group is taken for which"))
    c.write_summary(
        out / "summary.json",
        module="group_prediction",
        question=QUESTION,
        method=method(levelled, trees, folds, repeats, runs, result, exact, block, kinds),
        findings=findings(result, ranking, labels, kinds, target, side, group, taxonomy),
        limits=limits,
        tables=[{"file": name, "title": both(zh, en)} for name, zh, en in table_list],
        figures=[
            {"file": "performance.png", "title": both("模型猜得准不准", "Performance on unseen samples")},
            {"file": "importance.png", "title": both("贡献最大的特征", "Features the model relies on")},
        ],
        settings=settings,
    )


# --- which samples, and how the labels may be shuffled ------------------------------------------------------


def with_numbers(abundance, groups, target, block, unit, counts):
    """Independent samples with a number to predict: (abundance, groups, values, block, notes)."""
    notes, values = [], c.numeric_variables(groups, [target])[target]
    if absent := list(values.index[values.isna()]):
        abundance, groups, values = (
            abundance.drop(columns=absent),
            groups.drop(index=absent),
            values.drop(absent),
        )
        notes.append(
            both(
                f"{names(absent)} 没有 {quoted(target)} 的数值，没有参加。",
                f"No {quoted(target, zh=False)} for {names(absent, zh=False)}: left out.",
            )
        )
    for same in design.copies(abundance):
        if values[same].nunique() > 1:
            raise c.TableError(
                f"samples {', '.join(same)} have exactly the same numbers but differ in {target!r}: one sample "
                "was entered twice; correct the abundance table"
            )
        abundance, groups, values = (
            abundance.drop(columns=same[1:]),
            groups.drop(index=same[1:]),
            values.drop(same[1:]),
        )
        notes.append(
            both(
                f"{names(same)} 的数据一模一样，是同一份数据重复录入，只算一个样品（留下 {quoted(same[0])}）。",
                f"{names(same, zh=False)} have exactly the same numbers: one sample entered more than once. Only "
                f"{quoted(same[0], zh=False)} was kept.",
            )
        )
    if block is not None and len(values):
        cells = c.group_labels(groups, block)
        if not cells.duplicated().any():
            notes.append(
                both(
                    f"{block} 列的每个取值只有一个样品，不能当区组，没有用它。",
                    f"Every value of {block} has a single sample; it cannot serve as a block and was not used.",
                )
            )
            block = None
        elif unit is None and (values.groupby(cells.to_numpy()).nunique() == 1).all():
            unit, block = block, None
            notes.append(
                both(
                    f"{unit} 相同的样品 {quoted(target)} 也相同，所以它们是同一块地的重复取样，不是区组。",
                    f"Samples with the same {unit} have the same {quoted(target, zh=False)}: they repeat one plot.",
                )
            )
    if unit is not None and len(values):
        before = len(values)
        same = [] if block is None else [block]
        abundance, groups = design.merge_replicates(abundance, groups, unit, same, counts)
        values = c.numeric_variables(groups, [target])[target]
        if len(values) < before:
            notes.append(
                both(
                    f"{unit} 列相同的样品是同一块地的重复，不能当独立样品：已把 {before} 个样品合并成 {len(values)} 个。",
                    f"Samples with the same {unit} repeat one plot and are not independent: {before} samples were "
                    f"merged into {len(values)}.",
                )
            )
    return abundance, groups, values, None if block is None else groups[block], notes


def too_few_numbers(target, values, block, table):
    if len(values) < FOR_NUMBERS:
        return [
            both(
                f"只有 {len(values)} 个独立样品有 {quoted(target)}，至少要 {FOR_NUMBERS} 个才能一边训练一边检验。",
                f"Only {len(values)} independent samples have {quoted(target, zh=False)}; at least {FOR_NUMBERS} are "
                "needed to train a model and to test it.",
            )
        ]
    if values.nunique() < VALUES:
        return [
            both(
                f"{quoted(target)} 只有 {values.nunique()} 种取值，不像连续的指标。把它当分组列用：--set group={target}。",
                f"{quoted(target, zh=False)} has only {values.nunique()} different values. Use it as the grouping "
                f"column: --set group={target}.",
            )
        ]
    if block is not None and block[table.columns].nunique() < 2:
        return [
            both(
                "所有样品都在同一个区组里，没法留出一个区组来检验。",
                "All samples are in one block; none can be left out to test the model.",
            )
        ]
    return []


def large_groups(labels, block):
    """(labels of the groups large enough, why nothing can be done, notes on groups left out)."""
    sizes = labels.value_counts()
    small = c.groups_below(labels, PER_GROUP)
    alone = []
    if block is not None:
        spread = block[labels.index].groupby(labels.to_numpy()).nunique()
        alone = [g for g in dict.fromkeys(labels) if g not in small and spread[g] < 2]
    kept = labels[~labels.isin([*small, *alone])]
    listed = "、".join(f"{quoted(g)}（{sizes[g]} 个）" for g in small)
    listed_en = ", ".join(f"{quoted(g, zh=False)} ({sizes[g]})" for g in small)
    notes = []
    if small:
        notes.append(
            both(
                f"独立样品不到 {PER_GROUP} 个的组没有参加：{listed}。每组至少 {PER_GROUP} 个，才能每一折都留出一个来检验。",
                f"Groups with fewer than {PER_GROUP} independent samples were left out: {listed_en}. Each fold has to "
                "hold back one sample of every group.",
            )
        )
    if alone:
        notes.append(
            both(
                f"{names(alone)} 只在一个区组里出现，留出那个区组就没有样品可学，没有参加。",
                f"{names(alone, zh=False)} occurs in one block only; without that block there is nothing to learn it "
                "from. It was left out.",
            )
        )
    if kept.nunique() >= 2:
        return kept, [], notes
    missing = [f"{quoted(g)} 再加 {PER_GROUP - sizes[g]} 个" for g in small]
    missing_en = [f"{PER_GROUP - sizes[g]} more in {quoted(g, zh=False)}" for g in small]
    reason = both(
        f"能参加的组不到两个，没法做分组预测。{'需要补独立样品：' + some(missing) + '。' if missing else ''}",
        "Fewer than two groups can take part, so there is nothing to tell apart. "
        + (f"Independent samples needed: {some(missing_en, zh=False)}." if missing else ""),
    )
    if labels.nunique() < 2:
        reason = both(
            f"只有 {quoted(labels.iloc[0])} 一个组，没有可以区分的。",
            f"There is only one group, {quoted(labels.iloc[0], zh=False)}: nothing to tell apart.",
        )
    return kept, [reason], notes


def shufflings(labels, block, samples, permutations, seed):
    """(codes or places of every shuffling, how often each occurs, whether these are all).

    Row 0 is what was observed. Two allocations that differ only in which group is called what are one and the
    same task, so it is solved once and counted twice.
    """
    if labels is None:
        every = design.Relabelings(pd.Series(samples, samples), block, permutations, seed)
        return every.codes, np.ones(len(every.codes), int), every.exact
    every = design.Relabelings(labels, block, 20_000, seed)
    if not every.exact or 1 / every.smallest_p > permutations + 1:  # that many different allocations
        every = design.Relabelings(labels, block, permutations, seed)
    codes = np.empty_like(every.codes)
    for i, row in enumerate(every.codes):
        _, first, place = np.unique(row, return_index=True, return_inverse=True)
        codes[i] = np.argsort(np.argsort(first))[place]
    ways, place, times = np.unique(codes, axis=0, return_inverse=True, return_counts=True)
    order = [place.reshape(-1)[0], *[i for i in range(len(ways)) if i != place.reshape(-1)[0]]]
    return ways[order], times[order], every.exact


def subsamples(table, levelled, repeats, seed):
    """Samples x features at the common depth, drawn anew for every repeat.

    One draw each, never the mean of several: that would be smoother for a deeply sequenced sample than for a
    shallow one, and the forest could tell groups by their depth.
    """
    whole = levelled.abundance[table.columns]
    totals = whole.sum()
    if levelled.reads is None or (totals == levelled.reads).all():
        return [(table / totals).to_numpy(np.float32).T.copy()] * repeats
    place, drawn = whole.index.get_indexer(table.index), []
    for r in range(repeats):
        rng = np.random.default_rng((seed, r))
        columns = [
            depth.subsample(whole[name].to_numpy(), levelled.reads, rng)[place] for name in whole.columns
        ]
        drawn.append((np.array(columns) / levelled.reads).astype(np.float32))
    return drawn


# --- results ------------------------------------------------------------------------------------------------


def wilson(share, n, z=1.96):
    middle, half = share + z * z / (2 * n), z * math.sqrt(share * (1 - share) / n + z * z / (4 * n * n))
    return (middle - half) / (1 + z * z / n), (middle + half) / (1 + z * z / n)


def summarise(seen, shuffled, times, y, kinds):
    scores = np.array([forest.score(run, y) for run in seen])
    null = np.array([score for score, _ in shuffled])
    best = np.array([largest for _, largest in shuffled])
    observed = scores.mean()
    importance = np.mean([run.importance for run in seen], axis=0)
    total = times.sum()
    result = {
        "score": observed,
        "p": float((times[0] + times[1:][null >= observed - 1e-9].sum()) / total),
        "smallest_p": times[0] / total,
        "null": np.repeat(null, times[1:]),
        "null_95": float(np.quantile(np.repeat(null, times[1:]), 0.95)),
        "null_mean": float(np.average(null, weights=times[1:])),
        "null_scores": null,
        "best": best,
        "best_95": float(np.quantile(np.repeat(best, times[1:]), 0.95)),
        "importance": importance,
        "spread": np.array([run.importance for run in seen]),
        "importance_p": (times[0] + ((best[:, None] >= importance - 1e-12) * times[1:, None]).sum(axis=0))
        / total,
        "top": np.sum([run.top for run in seen], axis=0) / sum(len(run.kept) for run in seen),
        "prediction": np.mean([run.prediction for run in seen], axis=0),
        "shuffled": int(total - times[0]) if times[0] == 1 else int(total),
    }
    if kinds:
        right = np.mean([forest.credit(run.prediction) for run in seen], axis=0)  # samples x groups
        confusion = np.array([right[y[:, g] == 1].mean(axis=0) for g in range(len(kinds))])
        sizes = y.sum(axis=0)
        ends = np.array([wilson(confusion[g, g], sizes[g]) for g in range(len(kinds))])
        # The interval of a mean of independent shares out of the interval of each (Zou & Donner 2008).
        recall = np.diag(confusion)
        below = math.sqrt(((recall - ends[:, 0]) ** 2).sum()) / len(kinds)
        above = math.sqrt(((ends[:, 1] - recall) ** 2).sum()) / len(kinds)
        result |= {
            "credit": right,
            "confusion": confusion,
            "recall_ends": ends,
            "low": observed - below,
            "high": observed + above,
            "accuracy": float((right * y).sum(axis=1).mean()),
            "largest": float(sizes.max() / sizes.sum()),
            "guess": 1 / len(kinds),
        }
        return result
    return result | {
        "low": math.nan,  # resampling the samples gives intervals that hold the truth 6 times in 10 (README)
        "high": math.nan,
        "off": float(np.mean([np.abs(y - run.prediction).mean() for run in seen])),
        "off_guess": float(np.mean([np.abs(y - run.centre).mean() for run in seen])),
        "wobble": np.std([run.prediction[:, 0] for run in seen], axis=0),
        "guess": 0.0,
    }


def by_group_means(seen, y, side):
    """R squared of guessing every sample from the other samples of its group, in the same folds."""
    scores = []
    for run in seen:
        guess = run.centre[:, 0].copy()
        for k in np.unique(run.fold):
            train = run.fold != k
            for name in side.unique():
                own = (side == name).to_numpy()
                if (own & train).any():
                    guess[own & ~train] = y[own & train, 0].mean()
        scores.append(1 - ((y[:, 0] - guess) ** 2).sum() / ((y - run.centre) ** 2).sum())
    return float(np.mean(scores))


def rank(result, table, levelled, labels, values):
    """Features by importance, with where they are abundant and which others rise and fall with them."""
    share = table / levelled.abundance[table.columns].sum()
    frame = pd.DataFrame(
        {
            "feature": table.index,
            "importance": result["importance"],
            "sd_between_repeats": result["spread"].std(axis=0),
            "p_adjusted": result["importance_p"],
            "top10_share": result["top"],
        }
    )
    ranks = share.rank(axis=1).to_numpy()
    ranks = ranks - ranks.mean(axis=1, keepdims=True)
    ranks /= np.maximum(np.linalg.norm(ranks, axis=1, keepdims=True), 1e-12)
    if labels is not None:
        for name in dict.fromkeys(labels):
            frame[f"mean_percent {name}"] = share.loc[:, labels == name].mean(axis=1).to_numpy() * 100
    else:
        own = values.rank().to_numpy() - (len(values) + 1) / 2
        frame["rank_correlation"] = ranks @ own / np.linalg.norm(own)
    frame = frame.sort_values(["importance", "feature"], ascending=[False, True], kind="stable")
    order = frame.index.to_numpy()
    frame = frame.reset_index(drop=True)
    shown = max(SHOWN, int((frame["p_adjusted"] < 0.05).sum()))
    together = [""] * len(frame)
    for i, row in enumerate(order[:shown]):
        close = np.flatnonzero(np.abs(ranks @ ranks[row]) >= TOGETHER)
        together[i] = "; ".join(table.index[j] for j in close if j != row)
    frame["together_with"] = together
    return frame


def write_tables(out, result, ranking, seen, table, labels, kinds, values, times, taxonomy):
    blank = dict.fromkeys(["low", "high", "guess", "shuffled_mean", "shuffled_95", "p"], math.nan)
    main_row = {
        "low": result["low"],
        "high": result["high"],
        "guess": result["guess"],
        "shuffled_mean": result["null_mean"],
        "shuffled_95": result["null_95"],
        "p": result["p"],
    }
    votes = result["prediction"]
    if labels is not None:
        rows = [
            {"measure": "balanced_accuracy", "group": "all", "value": result["score"]} | main_row,
            {"measure": "accuracy", "group": "all", "value": result["accuracy"]}
            | blank
            | {"guess": result["largest"]},
        ]
        for g, name in enumerate(kinds):
            low, high = result["recall_ends"][g]
            rows.append(
                {"measure": "accuracy_within_group", "group": name, "value": result["confusion"][g, g]}
                | blank
                | {"low": low, "high": high, "guess": result["guess"]}
            )
        confusion = pd.DataFrame(result["confusion"], columns=[f"taken_for {name}" for name in kinds])
        confusion.insert(0, "group", kinds)
        confusion.insert(1, "samples", [int((labels == name).sum()) for name in kinds])
        c.write_table(out / "confusion.tsv", confusion)
        guess = pd.DataFrame(votes, columns=[f"votes {name}" for name in kinds])
        guess.insert(0, "sample", list(labels.index))
        guess.insert(1, "group", list(labels))
        guess.insert(2, "predicted", [kinds[i] for i in votes.argmax(axis=1)])
        own = [kinds.index(name) for name in labels]
        guess.insert(3, "right_share", result["credit"][np.arange(len(own)), own])
    else:
        rows = [
            {"measure": "r_squared", "value": result["score"]} | main_row,
            {"measure": "mean_absolute_error", "value": result["off"]}
            | blank
            | {"guess": result["off_guess"]},
        ]
        if "by_group" in result:
            rows.append({"measure": "r_squared_of_group_means", "value": result["by_group"]} | blank)
        guess = pd.DataFrame(
            {
                "sample": list(values.index),
                "observed": values.to_numpy(),
                "predicted": votes[:, 0],
                "sd_between_repeats": result["wobble"],
            }
        )
    c.write_table(out / "performance.tsv", pd.DataFrame(rows))
    c.write_table(out / "predictions.tsv", guess)
    listed = ranking.copy()
    if taxonomy is not None:
        listed.insert(1, "name", [called(f, taxonomy) for f in listed["feature"]])
    c.write_table(out / "importance.tsv", listed)
    c.write_table(
        out / "shuffled.tsv",
        pd.DataFrame(
            {"score": result["null_scores"], "largest_importance": result["best"], "counted": times[1:]}
        ),
    )
    folds = [
        {
            "repeat": r + 1,
            "fold": k + 1,
            "training_samples": int((run.fold != k).sum()),
            "test_samples": int((run.fold == k).sum()),
            "features": run.kept[k],
            "mtry": run.mtry[k],
        }
        for r, run in enumerate(seen)
        for k in range(len(run.kept))
    ]
    c.write_table(out / "folds.tsv", pd.DataFrame(folds))


# --- figures ------------------------------------------------------------------------------------------------


def draw_performance(result, labels, kinds, target, values, side, stem):
    size = max(3.0, 0.62 * len(kinds) + 1.6)
    figure, (left, right) = plt.subplots(
        1, 2, figsize=(size + 4.2, size), width_ratios=(size, 3.4), layout="constrained"
    )
    if labels is not None:
        left.imshow(result["confusion"], cmap="Blues", vmin=0, vmax=1)
        for g in range(len(kinds)):
            for h in range(len(kinds)):
                share = result["confusion"][g, h]
                colour = "white" if share > 0.55 else "black"
                left.text(h, g, f"{share * 100:.0f}%", ha="center", va="center", color=colour, fontsize=8)
        rows = [f"{name} (n = {int((labels == name).sum())})" for name in kinds]
        left.set_yticks(range(len(kinds)), rows)
        figures.label_groups(left, kinds)
        left.spines[:].set_visible(False)
        left.tick_params(length=0)
        left.set(xlabel="Predicted group", ylabel="True group")
        left.set_title("Unseen samples", loc="left")
        name, marks = "Balanced accuracy", {result["guess"]: "guessing"}
    else:
        guess = result["prediction"][:, 0]
        colours = {"": c.COLOURS[0]} if side is None else c.group_colours(side)
        for name, colour in colours.items():
            own = np.ones(len(guess), bool) if side is None else (side == name).to_numpy()
            left.scatter(
                values[own], guess[own], s=26, color=colour, edgecolor=figures.EDGE, linewidth=0.4, label=name
            )
        ends = [min(values.min(), guess.min()), max(values.max(), guess.max())]
        left.plot(ends, ends, color="#888888", linewidth=0.8, linestyle="--", zorder=0)
        if side is not None:
            left.legend(loc="best", handletextpad=0.2)
        left.set(xlabel=f"Observed {target}", ylabel=f"Predicted {target}")
        left.set_title("Unseen samples", loc="left")
        name, marks = "R² (share of variation predicted)", {0.0: "guessing the mean"}
    right.hist(
        result["null"], bins=20, color="#BBBBBB", label="shuffled labels" if kinds else "shuffled values"
    )
    for place, text in marks.items():
        right.axvline(place, color="#555555", linestyle=":", linewidth=1.2, label=text)
    right.axvline(result["score"], color=c.COLOURS[1], linewidth=2, label="observed")
    right.set(xlabel=name, ylabel="Shuffled data sets")
    right.set_title(p(result["p"]), loc="right", fontsize=9)
    right.legend(loc="upper left", bbox_to_anchor=(0, -0.22), ncol=1, borderaxespad=0)
    c.save_figure(figure, stem)
    plt.close(figure)


def draw_importance(result, ranking, spreads, kinds, target, taxonomy, stem):
    top = ranking[ranking["importance"] > 0].head(SHOWN)
    scale = 100 if kinds else 1
    figure, axis = plt.subplots(figsize=(6.4, 0.27 * max(len(top), 4) + 1.5), layout="constrained")
    if kinds:
        means = top[[f"mean_percent {name}" for name in kinds]].to_numpy()
        colours = {name: c.COLOURS[i % len(c.COLOURS)] for i, name in enumerate(kinds)}
        side = [kinds[i] for i in means.argmax(axis=1)] if len(top) else []
        title = "Most abundant in"
    else:
        rises, falls = f"rises with {target}", f"falls with {target}"
        colours = {rises: c.COLOURS[0], falls: c.COLOURS[1]}
        side = [rises if r > 0 else falls for r in top["rank_correlation"]]
        title = "Abundance"
    for i, (row, colour) in enumerate(zip(top.itertuples(), side)):
        spread = spreads[row.feature] * scale
        axis.hlines(i, *np.quantile(spread, [0.1, 0.9]), color=colours[colour], linewidth=1.4)
        axis.scatter(
            row.importance * scale,
            i,
            s=30,
            color=colours[colour],
            edgecolor=figures.EDGE,
            linewidth=0.4,
            zorder=3,
        )
        axis.text(
            1.02,
            i,
            f"{row.top10_share * 100:.0f}%",
            transform=axis.get_yaxis_transform(),
            va="center",
            fontsize=8,
        )
    axis.text(1.02, -1, "in top 10", transform=axis.get_yaxis_transform(), va="center", fontsize=8)
    line = axis.axvline(result["best_95"] * scale, color="#555555", linestyle="--", linewidth=1)
    axis.axvline(0, color="#CCCCCC", linewidth=0.8, zorder=0)
    axis.set_yticks(range(len(top)), [called(f, taxonomy) for f in top["feature"]])
    axis.set_ylim(max(len(top), 4) - 0.4, -1.5)
    unit = "Votes for the right group lost (percentage points)" if kinds else "R² lost"
    axis.set_xlabel(f"{unit} when the feature is shuffled")
    used = [name for name in colours if name in side]
    handles = [plt.Line2D([], [], marker="o", linestyle="", color=colours[name]) for name in used]
    figure.legend(
        [*handles, line],
        [*used, "95% of the best feature after shuffling"],
        title=title,
        loc="outside lower center",
        ncol=min(len(used) + 1, 4),
    )
    c.save_figure(figure, stem)
    plt.close(figure)


# --- the report ---------------------------------------------------------------------------------------------


def percent(share):
    return f"{share * 100:.0f}%"


def method(levelled, trees, folds, repeats, runs, result, exact, block, kinds):
    drawn = drawn_en = ""
    if levelled.reads is not None:
        drawn = f"每个样品随机抽 {levelled.reads:,} 条 reads，每次重复重新抽。"
        drawn_en = f"{levelled.reads:,} reads were drawn from every sample, anew for every repeat. "
    whole = "同一区组的样品总在同一折里，" if block is not None else ""
    whole_en = "Samples of one block are always in the same fold. " if block is not None else ""
    what, what_en = ("标签", "labels") if kinds else ("数值", "values")
    inside = "只在区组内" if block is not None else ""
    inside_en = " within blocks" if block is not None else ""
    ways = f"所有 {result['shuffled']} 种排法都做了" if exact else f"{result['shuffled']} 次"
    ways_en = f"in all {result['shuffled']} ways" if exact else f"{result['shuffled']} times"
    even = "，每棵树从各组抽同样多的样品" if kinds else ""
    even_en = " grown on equally many samples of each group" if kinds else ""
    return both(
        f"随机森林（{trees} 棵树{even}）加嵌套交叉验证：{folds} 折，重复 {repeats} 次，{whole}每次留出的一折只用来打分。"
        f"{drawn}哪些特征够常见（训练样品里至少 {percent(forest.PREVALENCE)} 有）、每次分叉看多少个特征，"
        f"都只用训练样品决定。{inside}打乱{what}再全部重做（{ways}，每次 {runs} 遍取平均），得到 p 值。"
        "重要性是置换重要性：把留出样品里一个特征的丰度换成别的样品的，看预测变差多少。",
        f"Random forest ({trees} trees{even_en}) in nested cross-validation: {folds} folds, {repeats} repeats; the "
        f"fold left out only gives the score. {whole_en}{drawn_en}Which features are common enough (in at least "
        f"{percent(forest.PREVALENCE)} of the training samples) and how many a split looks at was decided from the "
        f"training samples alone. For the p value the {what_en} were shuffled{inside_en} {ways_en} and everything "
        f"repeated (mean of {runs} runs each). Importance is permutation importance: how much worse the samples left "
        "out are predicted when a feature takes its value from another sample.",
    )


def findings(result, ranking, labels, kinds, target, side, group, taxonomy):
    found = [groups_told_apart(result, kinds) if kinds else number_predicted(result, target)]
    if kinds and result["largest"] > 1.3 / len(kinds):
        biggest = labels.value_counts().idxmax()
        found.append(
            {
                "text": both(
                    f"不分组算的总准确率是 {percent(result['accuracy'])}，但各组样品数不同，全部猜成 {quoted(biggest)} 也有 "
                    f"{percent(result['largest'])}，所以要看平衡准确率。",
                    f"Over all samples {percent(result['accuracy'])} are right, but the groups differ in size and "
                    f"always guessing {quoted(biggest, zh=False)} gives {percent(result['largest'])}; balanced "
                    "accuracy is the one to look at.",
                ),
                "values": {"accuracy": result["accuracy"], "largest_group": result["largest"]},
            }
        )
    if "by_group" in result:
        found.append(beyond_the_groups(result, target, group))
    if result["p"] < 0.05:
        if len(kinds) > 2:
            found.append(mixed_up(result, kinds))
        found.append(relied_on(result, ranking, kinds, target, taxonomy))
    return [item for item in found if item]


def groups_told_apart(result, kinds):
    got, low, high, guess = (percent(result[k]) for k in ("score", "low", "high", "guess"))
    values = {
        "balanced_accuracy": result["score"],
        "low": result["low"],
        "high": result["high"],
        "guess": result["guess"],
        "p": result["p"],
    }
    if result["p"] < 0.05:
        skill = (result["score"] - result["guess"]) / (1 - result["guess"])
        word, word_en = "群落能把各组分开", "The community tells the groups apart"
        if skill < 0.6:
            word, word_en = "群落能把各组大体分开，但错的不少", "The community tells the groups apart in part"
        if skill < 0.3:
            word, word_en = "群落只能把各组分开一点", "The community tells the groups apart only slightly"
        text = both(
            f"{word}：模型没见过的样品有 {got} 认对了组（平衡准确率，各组分别算再平均；95% 区间 {low} 到 {high}），"
            f"瞎猜是 {guess}（和打乱标签比，{p(result['p'])}）。",
            f"{word_en}: {got} of the samples the model had not seen were put into the right group (balanced "
            f"accuracy, the mean over groups; 95% interval {low} to {high}). Guessing gives {guess} (against "
            f"shuffled labels {p(result['p'])}).",
        )
    else:
        needed = percent(result["null_95"])
        text = both(
            f"没有看出群落能区分各组：模型没见过的样品有 {got} 认对了组（平衡准确率，各组分别算再平均；95% 区间 {low} 到 "
            f"{high}），瞎猜就有 {guess}（和打乱标签比，{p(result['p'])}）。这么多样品要认对 {needed} 以上才说得上不是碰巧，"
            "所以这不等于各组相同。",
            f"No sign that the community tells the groups apart: {got} of the samples the model had not seen were put "
            f"into the right group (balanced accuracy, the mean over groups; 95% interval {low} to {high}), and "
            f"guessing gives {guess} (against shuffled labels {p(result['p'])}). With this many samples more than "
            f"{needed} would have to be right to rule out chance, so the groups need not be the same.",
        )
        values["needed"] = result["null_95"]
    return {"text": text, "values": values}


def number_predicted(result, target):
    name, name_en = quoted(target), quoted(target, zh=False)
    got = f"{result['score']:.2f}"
    off, off_guess = (f"{result[k]:.3g}" for k in ("off", "off_guess"))
    values = {
        "r_squared": result["score"],
        "p": result["p"],
        "mean_absolute_error": result["off"],
        "error_of_guessing_the_mean": result["off_guess"],
    }
    if result["p"] < 0.05 and result["score"] > 0:
        text = both(
            f"群落能预测一部分 {name}：对模型没见过的样品，R² = {got}（和打乱数值比，{p(result['p'])}），"
            f"平均差 {off}；只猜平均值会差 {off_guess}。",
            f"The community predicts part of {name_en}: on samples the model had not seen R² = {got} (against "
            f"shuffled values {p(result['p'])}). Predictions are off by {off} on average; guessing the mean is off "
            f"by {off_guess}.",
        )
    else:
        needed = f"{result['null_95']:.2f}"
        text = both(
            f"没有看出群落能预测 {name}：对模型没见过的样品，R² = {got}（和打乱数值比，{p(result['p'])}），平均差 {off}，"
            f"只猜平均值差 {off_guess}。这么多样品 R² 要超过 {needed} 才说得上不是碰巧，所以这不等于两者无关。",
            f"No sign that the community predicts {name_en}: on samples the model had not seen R² = {got} (against "
            f"shuffled values {p(result['p'])}). Predictions are off by {off} on average, guessing the mean by "
            f"{off_guess}. With this many samples R² would have to exceed {needed} to rule out chance, so the two may "
            "still be related.",
        )
        values["needed"] = result["null_95"]
    return {"text": text, "values": values}


def beyond_the_groups(result, target, group):
    """Does the community say more about the number than the group the sample belongs to?"""
    name, name_en, own = quoted(target), quoted(target, zh=False), result["by_group"]
    if own <= 0.05:
        return None
    values = {"r_squared": result["score"], "r_squared_of_group_means": own}
    start = f"只用 {quoted(group)} 各组的平均值去猜 {name}，R² 就有 {own:.2f}"
    start_en = f"Guessing {name_en} from the mean of its {quoted(group, zh=False)} alone gives R² = {own:.2f}"
    if result["score"] <= own:
        return {
            "text": both(
                f"{start}，不比用群落预测（{result['score']:.2f}）差：模型可能只是认出了样品属于哪一组，"
                f"不能说明群落和 {name} 有直接关系。",
                f"{start_en}, no worse than the community does ({result['score']:.2f}). The model may merely recognise "
                f"the group of a sample; this is no evidence of a direct link with {name_en}.",
            ),
            "values": values,
        }
    return {
        "text": both(
            f"{start}，用群落预测是 {result['score']:.2f}：其中一部分来自组间差别，另一部分是组内的变化。",
            f"{start_en}; the community gives {result['score']:.2f}. Part of it is the difference between groups, "
            "part is variation inside them.",
        ),
        "values": values,
    }


def mixed_up(result, kinds):
    confusion = result["confusion"]
    wrong = confusion - np.diag(np.diag(confusion))
    g, h = np.unravel_index(int(wrong.argmax()), wrong.shape)
    if wrong[g, h] < 0.1:
        return None
    a, b, a_en, b_en = quoted(kinds[g]), quoted(kinds[h]), quoted(kinds[g], False), quoted(kinds[h], False)
    return {
        "text": both(
            f"最容易认错的是 {a}：有 {percent(wrong[g, h])} 被当成 {b}（反过来是 {percent(wrong[h, g])}）。",
            f"Most often mistaken is {a_en}: {percent(wrong[g, h])} are taken for {b_en} (the other way round "
            f"{percent(wrong[h, g])}).",
        ),
        "values": {"group": kinds[g], "taken_for": kinds[h], "share": wrong[g, h], "other_way": wrong[h, g]},
    }


def leaning(row, kinds, target, zh=True):
    """Where a feature is abundant."""
    if kinds:
        most = max(kinds, key=lambda name: row[f"mean_percent {name}"])
        return f"{quoted(most)} 最多" if zh else f"most in {quoted(most, zh=False)}"
    up = row["rank_correlation"] > 0
    if zh:
        return f"{quoted(target)} 越高越{'多' if up else '少'}"
    return f"{'rises' if up else 'falls'} with {quoted(target, zh=False)}"


def relied_on(result, ranking, kinds, target, taxonomy):
    clear = ranking[(ranking["p_adjusted"] < 0.05) & (ranking["importance"] > 0)]
    if clear.empty:
        first = ranking.head(3)
        listed = [
            f"{called(f, taxonomy)}（{percent(s)}）" for f, s in zip(first["feature"], first["top10_share"])
        ]
        listed_en = [
            f"{called(f, taxonomy)} ({percent(s)})" for f, s in zip(first["feature"], first["top10_share"])
        ]
        return {
            "text": both(
                "没有哪个特征单独就重要到超出碰巧（校正后 p ≥ 0.05），预测靠很多特征一起。排在最前的是 "
                f"{some(listed)}，括号里是它在多少模型里进前 10 名。",
                "No single feature is important beyond chance (adjusted p >= 0.05); the prediction rests on many "
                f"together. First come {some(listed_en, zh=False)}; in brackets, the share of models in which each is "
                "among the top 10.",
            ),
            "values": {
                "clear": 0,
                "features": list(first["feature"]),
                "top10_share": list(first["top10_share"]),
            },
        }
    rows = [row for _, row in clear.iterrows()]
    listed = [f"{called(r['feature'], taxonomy)}（{leaning(r, kinds, target)}）" for r in rows]
    listed_en = [f"{called(r['feature'], taxonomy)} ({leaning(r, kinds, target, zh=False)})" for r in rows]
    few, many = clear["top10_share"].min(), clear["top10_share"].max()
    stable = percent(few) if percent(few) == percent(many) else f"{percent(few)} 到 {percent(many)}"
    stable_en = percent(few) if percent(few) == percent(many) else f"{percent(few)} to {percent(many)}"
    return {
        "text": both(
            f"模型最依赖 {len(clear)} 个特征：{some(listed, 5)}。它们的重要性超过打乱后最好的特征（校正后 p < 0.05），"
            f"在 {stable} 的模型里排进前 10 名。",
            f"The model relies most on {len(clear)} features: {some(listed_en, 5, zh=False)}. Their importance exceeds "
            f"that of the best feature after shuffling (adjusted p < 0.05); they are among the top 10 in {stable_en} "
            "of the models.",
        ),
        "values": {
            "clear": len(clear),
            "features": list(clear["feature"]),
            "importance": list(clear["importance"]),
            "top10_share_min": few,
            "top10_share_max": many,
        },
    }


def about_design(labels, kinds, block, result, target, exact, size, folds):
    limits = []
    if result["smallest_p"] >= 0.05:  # only when all allocations were used; else there are 40 or more
        limits.append(
            both(
                f"这个设计打乱后总共只有 {result['shuffled']} 种排法，p 值最小也只能到 {result['smallest_p']:.3f}，"
                "再准也达不到 0.05；要增加独立样品或区组。",
                f"The design allows only {result['shuffled']} ways to shuffle, so p cannot fall below "
                f"{result['smallest_p']:.3f} however good the prediction; more independent samples or blocks are "
                "needed.",
            )
        )
    if labels is not None:
        fewest = int(labels.value_counts().min())
        if fewest < 75:
            limits.append(
                both(
                    f"最小的组只有 {fewest} 个独立样品，准确率本身误差很大（见 95% 区间）；要把它估准，"
                    "每组大约需要 75 个以上（Beleites 等 2013）。",
                    f"The smallest group has {fewest} independent samples, so the accuracy itself is uncertain (see the "
                    "95% interval). A precise estimate takes about 75 or more per group (Beleites et al. 2013).",
                )
            )

    elif size <= 60:
        off = 0.2 if size <= 30 else 0.1  # two standard deviations in simulations, see README
        limits.append(
            both(
                f"只有 {size} 个独立样品，R² 本身误差很大：在这么多样品的模拟里，换一批样品 R² 上下差 {off} 是常事。",
                f"With {size} independent samples R² itself is uncertain: in simulations of this size it often differs "
                f"by {off} between two sets of samples.",
            )
        )
    if block is not None:
        limits.append(
            both(
                f"留出的总是整个区组，所以成绩说的是没见过的区组；一共只有 {block.nunique()} 个区组。",
                f"Whole blocks were left out, so the score is for blocks not seen before; there are only "
                f"{block.nunique()}.",
            )
        )
    limits.append(
        both(
            "这是在同一批样品内部检验的。换一个地方、年份或实验室，成绩通常会低一些，要用新采的样品验证。",
            "The test stays within one set of samples. In another place, year or laboratory the score is usually lower; "
            "check it with newly collected samples.",
        )
    )
    return limits


def about_importance(result, ranking, taxonomy):
    if result["p"] >= 0.05:
        return [
            both(
                "模型没有比打乱后更准，特征的重要性排名没有意义，不要据此挑选类群。",
                "The model is no better than after shuffling, so the ranking of the features means nothing; do not pick "
                "taxa from it.",
            )
        ]
    clear = ranking[ranking["p_adjusted"] < 0.05]
    looked = ranking.head(max(5, len(clear)))
    shared = looked[looked["together_with"] != ""]
    limits = []
    if len(shared):
        first = shared.iloc[0]
        others = [called(f, taxonomy) for f in first["together_with"].split("; ")]
        limits.append(
            both(
                f"有些特征的丰度变化高度同步（或正好相反），重要性会分摊到它们身上，谁排在前面带有偶然性。例如 "
                f"{called(first['feature'], taxonomy)} 和 {some(others, 3)}（秩相关绝对值不低于 {TOGETHER}）；"
                "importance.tsv 的 together_with 列写了每个靠前特征的同伴。",
                "Some features change in step (or in opposite directions). They share their importance, and which comes first is partly "
                f"chance: for example {called(first['feature'], taxonomy)} and {some(others, 3, zh=False)} (absolute "
                f"rank correlation of {TOGETHER} or more). The column together_with of importance.tsv names the "
                "partners of the leading features.",
            )
        )
    else:
        limits.append(
            both(
                "丰度同步变化的特征会分摊重要性，所以排名靠后不等于和分组或指标没有关系。",
                "Features that rise and fall together share their importance, so a low rank does not mean that a "
                "feature is unrelated.",
            )
        )
    return limits


def about_meaning(kinds, side, taxonomy, table):
    limits = [
        both(
            "重要的特征只是对预测有用，不等于是它们造成了差别，也不等于单独检验会显著；要看哪些类群的丰度不同，"
            "请看差异分析。",
            "Important features are useful for the prediction. That does not make them the cause, nor significant when "
            "tested alone; see the differential abundance analysis for that.",
        )
    ]
    shown = [*kinds, *([] if side is None else side.unique())]
    if taxonomy is not None:
        shown += [called(f, taxonomy) for f in table.index]
    if hidden := figures.missing_letters(shown):
        limits.append(
            both(
                f"没有能显示这些名字的字体，图里会是方框：{names(hidden)}。重跑一次 bash setup.sh 会装上中文字体。",
                f"No installed font can draw these names, the figures show boxes: {names(hidden, zh=False)}. "
                "Running bash setup.sh again installs one for Chinese.",
            )
        )
    return limits


if __name__ == "__main__":
    try:
        main()
    except c.TableError as error:
        raise SystemExit(f"group_prediction: {error}") from None
