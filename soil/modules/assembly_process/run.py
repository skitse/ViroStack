"""Selection, dispersal or chance: beta-NTI with RCbray, a stochasticity ratio and the neutral model."""

import sys
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE)]
import community as c  # noqa: E402
import nulls as n  # noqa: E402
import phylo  # noqa: E402

QUESTION = {
    "zh": "样品之间的差异主要来自环境选择、扩散，还是随机漂变？",
    "en": "Do differences between samples come from selection, dispersal or chance?",
}
PROCESSES = {
    "heterogeneous selection": "异质选择（环境不同，选出不同的类群）",
    "homogeneous selection": "同质选择（环境相似，选出相近的类群）",
    "dispersal limitation": "扩散限制（加漂变）",
    "homogenizing dispersal": "同质扩散",
    "undominated": "没有哪个过程占主导（包括漂变）",
}
UNKNOWN = "undetermined"
ALL = "all samples"
SIGNAL_FEATURES = 1000
TREE_SHARE = 0.8
NULLS = {
    "main": "所有样品做物种库，按出现频率抽类群",
    "group pool": "只用本组样品做物种库",
    "stricter": "保持每个类群的出现频率不变；树上只和丰度相近的类群互换",
}


def text(zh, en):
    return {"zh": zh, "en": en}


def merge_repeats(counts, labels, blocks):
    """Samples of one group in one block are repeats: add their counts to one unit."""
    keys = [f"{g}|{b}" for g, b in zip(labels, blocks)]
    order = list(dict.fromkeys(keys))
    if len(order) == len(keys):
        return counts, 0
    merged = counts.T.groupby(np.array(keys)).sum().T[order]
    return merged, sum(keys.count(k) > 1 for k in keys)


def classify(nti, rc):
    """The five processes of Stegen et al. 2013; selection is judged first."""
    return np.select(
        [~np.isfinite(nti), nti > 2, nti < -2, rc > 0.95, rc < -0.95],
        [UNKNOWN, *list(PROCESSES)[:4]],
        "undominated",
    )


def square(values, size):
    """Values in pair order as a symmetric matrix with an empty diagonal."""
    result = np.full((size, size), np.nan, dtype=object if values.dtype.kind in "UO" else float)
    result[np.triu_indices(size, 1)] = values
    result.T[np.triu_indices(size, 1)] = values
    return result


def pairs_of(matrix, members):
    block = matrix[np.ix_(members, members)]
    return block[np.triu_indices(len(members), 1)]


def abundance_classes(table, classes=5):
    """Features cut into equal classes by mean abundance."""
    order = np.argsort(np.argsort(-table.sum(axis=1), kind="stable"), kind="stable")
    return order * classes // len(table)


def null_model(table, tree, tips, settings, kind, stream):
    """Per pair of columns: turnover, NTI, RC, process and the three parts of the stochasticity ratio."""
    times = settings["randomizations"]
    rng = np.random.default_rng([settings["seed"], stream])
    depth, size = int(table[:, 0].sum()), table.shape[1]
    observed = n.shared(table)
    null = n.null_shared(table, times, rng, swap=kind == "stricter")
    value, low, high = n.stochasticity(observed, null, depth)
    result = {
        "bray": 1 - observed / depth,
        "rc_bray": n.raup_crick(observed, null),
        "ratio": value,
        "ratio_if_determined": low,
        "ratio_of_null": high,
    }
    if tree is not None:
        part = table[tips] / table[tips].sum(axis=0)
        inside = part.sum(axis=1) > 0
        strata = np.where(inside, 0, -1)  # features this pool does not hold only trade among themselves
        if kind == "stricter":
            strata[inside] = abundance_classes(part[inside])
        turnover, nti = phylo.nti(tree, part, times, rng, strata)
        pick = np.triu_indices(size, 1)
        result["beta_mntd"], result["beta_nti"] = turnover[pick], nti[pick]
        result["process"] = classify(result["beta_nti"], result["rc_bray"])
    return result


def ratio_with_range(parts, members):
    matrices = [square(parts[k], parts["size"]) for k in ("ratio", "ratio_if_determined", "ratio_of_null")]

    def index(chosen):
        return n.normalised(*[pairs_of(m, members[chosen]) for m in matrices])

    value, low, high = n.jackknife(index, len(members))
    return value, max(low, 0.0) if np.isfinite(low) else low, min(high, 1.0) if np.isfinite(high) else high


def process_shares(parts, members, others=None):
    """Share of every process among the pairs of one group, or between two groups, with its range."""
    matrix = square(parts["process"], parts["size"])
    rows = []
    for process in PROCESSES:

        def share(chosen, process=process):
            if others is None:
                own = pairs_of(matrix, members[chosen])
            else:
                both = np.concatenate([members, others])[chosen]
                own = matrix[np.ix_(both[np.isin(both, members)], both[np.isin(both, others)])].ravel()
            known = own[own != UNKNOWN]
            return float((known == process).mean()) if len(known) else np.nan

        value, low, high = n.jackknife(share, len(members) + (0 if others is None else len(others)))
        rows.append(
            {"process": process, "share": value, "low": np.maximum(low, 0), "high": np.minimum(high, 1)}
        )
    return rows


def permutations(labels, blocks, times, rng):
    """Labels reshuffled within blocks; without usable blocks, among all samples."""
    labels = np.asarray(labels)
    mixed = any(len(set(labels[blocks == b])) > 1 for b in set(blocks))
    where = blocks if mixed else np.zeros(len(labels), int)
    places = [np.flatnonzero(where == b) for b in dict.fromkeys(where)]
    result = np.empty((times, len(labels)), dtype=labels.dtype)
    for t in range(times):
        for rows in places:
            result[t, rows] = labels[rng.permutation(rows)]
    return result


def compare(parts, labels, blocks, names, settings):
    """Are two groups' within-group values further apart than after reshuffling the samples?"""
    rng = np.random.default_rng([settings["seed"], 99])
    size = parts["size"]
    ratio = [square(parts[k], size) for k in ("ratio", "ratio_if_determined", "ratio_of_null")]
    measures = {"stochasticity ratio": lambda m: n.normalised(*[pairs_of(x, m) for x in ratio])}
    if "beta_nti" in parts:
        nti = square(parts["beta_nti"], size)

        def mean_nti(members):
            own = pairs_of(nti, members)
            return np.nanmean(own) if np.isfinite(own).any() else np.nan

        measures["mean beta-NTI"] = mean_nti
    rows = []
    labels = np.asarray(labels)
    for a, b in combinations(names, 2):
        both = np.flatnonzero((labels == a) | (labels == b))
        draws = permutations(labels[both], blocks[both], settings["randomizations"], rng)
        distinct = len({tuple(d) for d in draws})
        for measure, function in measures.items():
            one, two = function(np.flatnonzero(labels == a)), function(np.flatnonzero(labels == b))
            null = np.array([function(both[d == a]) - function(both[d == b]) for d in draws])
            tested = distinct >= 20 and np.isfinite(one - two) and np.isfinite(null).all()
            p = (1 + (abs(null) >= abs(one - two) - 1e-12).sum()) / (len(null) + 1) if tested else np.nan
            rows.append(
                {"measure": measure, "group_1": a, "group_2": b, "value_1": one, "value_2": two, "p": p}
            )
    for row, q in zip(rows, c.adjust_pvalues([r["p"] for r in rows])):
        row["q"] = q
    return rows


def niche(table, environment):
    """Traits for the phylogenetic signal: abundance-weighted mean conditions, or the profile over samples."""
    share = table / np.maximum(table.sum(axis=1, keepdims=True), 1)
    if environment is None:
        return np.sqrt(share)
    known = environment.dropna()
    z = ((known - known.mean()) / known.std(ddof=0)).to_numpy()
    use = environment.notna().all(axis=1).to_numpy()
    weight = table[:, use]
    return weight @ z / np.maximum(weight.sum(axis=1, keepdims=True), 1)


def test_signal(table, tree, tips, environment, settings):
    """The correlogram on the most abundant features seen in at least two samples; None if not testable."""
    part = table[tips]
    if environment is not None:
        usable = environment.notna().all(axis=1).to_numpy()
        seen = (part[:, usable] > 0).sum(axis=1) >= 2
    else:
        seen = (part > 0).sum(axis=1) >= 2
    rank = np.argsort(-part.sum(axis=1), kind="stable")
    chosen = np.sort(rank[seen[rank]][:SIGNAL_FEATURES])
    if len(chosen) < 20:
        return None, len(chosen)
    rng = np.random.default_rng([settings["seed"], 50])
    traits = niche(part[chosen], environment)
    return phylo.signal(tree, chosen, traits, settings["randomizations"], rng), len(chosen)


def fit_groups(table, sets):
    """Neutral model of every set of samples: parameters with a leave-one-out range, and every feature."""
    fits, rows, features = {}, [], []
    for name, members in sets.items():
        fit = n.fit_neutral(table[:, members])
        if fit is None:
            continue

        def log_m(chosen, members=members):
            part = n.fit_neutral(table[:, members[chosen]])
            return np.nan if part is None else np.log(part["m"])

        _, low, high = n.jackknife(log_m, len(members))
        lower, upper = n.wilson(fit["predicted"], len(members))
        slack = 1e-9
        fit["class"] = np.select(
            [fit["occupancy"] > upper + slack, fit["occupancy"] < lower - slack],
            ["more widespread", "less widespread"],
            "as predicted",
        )
        fits[name] = fit
        weight = fit["share"] / fit["share"].sum()
        rows.append(
            {
                "group": name,
                "samples": len(members),
                "features": len(fit["share"]),
                "migration_rate": fit["m"],
                "low": np.exp(low),
                "high": min(np.exp(high), 1.0) if np.isfinite(high) else np.nan,
                "r2": fit["r2"],
                "r2_random_sampling": fit["r2_random"],
                "features_as_predicted": (fit["class"] == "as predicted").mean(),
                "reads_as_predicted": weight[fit["class"] == "as predicted"].sum(),
            }
        )
        features.append(
            pd.DataFrame(
                {
                    "group": name,
                    "feature": np.flatnonzero(fit["seen"]),
                    "mean_share": fit["share"],
                    "occupancy": fit["occupancy"],
                    "predicted": fit["predicted"],
                    "low": lower,
                    "high": upper,
                    "class": fit["class"],
                }
            )
        )
    return fits, pd.DataFrame(rows), pd.concat(features) if features else None


def draw_processes(shares, stem):
    sets = list(dict.fromkeys(shares["set"]))
    figure, axis = plt.subplots(figsize=(6.8, 1.6 + 0.5 * len(sets)))
    left = np.zeros(len(sets))
    colours = ("#D55E00", "#E69F00", "#0072B2", "#56B4E9", "#BBBBBB")
    for process, colour in zip(PROCESSES, colours):
        width = 100 * shares[shares["process"] == process]["share"].to_numpy()
        axis.barh(sets, width, left=left, color=colour, edgecolor="white", label=process.capitalize())
        for y, (start, size) in enumerate(zip(left, width)):
            if size >= 8:
                axis.text(
                    start + size / 2,
                    y,
                    f"{size:.0f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if colour in ("#D55E00", "#0072B2") else "black",
                )
        left += width
    axis.set(xlim=(0, 100), xlabel="Sample pairs (%)")
    axis.invert_yaxis()
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=3, frameon=False, fontsize=8)
    names = c.save_figure(figure, stem)
    plt.close(figure)
    return names[1]


def draw_ratios(rows, stem):
    kinds = [k for k in NULLS if k in set(rows["null_model"])]
    groups = list(dict.fromkeys(rows["group"]))
    figure, axis = plt.subplots(figsize=(1.8 + 1.3 * len(groups), 3.4))
    names = {
        "main": "Whole pool",
        "group pool": "Pool of the group",
        "stricter": "Occupancy fixed",
    }
    for k, kind in enumerate(kinds):
        part = rows[rows["null_model"] == kind].set_index("group").loc[groups]
        x = np.arange(len(groups)) + (k - (len(kinds) - 1) / 2) * 0.2
        y = 100 * part["ratio"].to_numpy(float)
        low, high = (100 * part[side].to_numpy(float) for side in ("low", "high"))
        axis.errorbar(
            x,
            y,
            yerr=[np.nan_to_num(y - low), np.nan_to_num(high - y)],
            fmt="osD"[k],
            color=c.COLOURS[k],
            capsize=3,
            label=names[kind],
        )
    axis.axhline(50, color="0.5", lw=0.8, ls="--")
    axis.set(xticks=range(len(groups)), ylim=(-3, 103), ylabel="Stochasticity ratio (%)")
    axis.set_xticklabels(
        groups, rotation=0 if len(groups) < 5 else 40, ha="center" if len(groups) < 5 else "right"
    )
    axis.set_xlim(-0.5, len(groups) - 0.5)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(loc="center left", bbox_to_anchor=(1, 0.5), frameon=False, fontsize=8, title="Null model")
    saved = c.save_figure(figure, stem)
    plt.close(figure)
    return saved[1]


def draw_neutral(fits, sets, table, stem):
    columns = min(3, len(fits))
    lines = -(-len(fits) // columns)
    figure, axes = plt.subplots(
        lines, columns, figsize=(3.2 * columns + 0.4, 3.0 * lines + 0.3), squeeze=False, sharey=True
    )
    colours = {"more widespread": "#009E73", "as predicted": "0.6", "less widespread": "#D55E00"}
    for axis, (name, fit) in zip(axes.flat, fits.items()):
        depth, size = int(table[:, 0].sum()), len(sets[name])
        x = np.geomspace(fit["share"].min(), fit["share"].max(), 200)
        curve = n.expected_occupancy(x, depth, fit["m"])
        low, high = n.wilson(curve, size)
        axis.fill_between(x, 100 * low, 100 * high, color="0.88", lw=0)
        axis.plot(x, 100 * curve, color="black", lw=1)
        for kind, colour in colours.items():
            rows = fit["class"] == kind
            axis.plot(
                fit["share"][rows],
                100 * fit["occupancy"][rows],
                "o",
                ms=3,
                color=colour,
                label=kind.capitalize(),
            )
        axis.set_xscale("log")
        axis.set_title(f"{name} (m = {fit['m']:.2g}, R² = {fit['r2']:.2f})", fontsize=9)
        axis.set_xlabel("Mean relative abundance")
        axis.spines[["top", "right"]].set_visible(False)
    for axis in axes[:, 0]:
        axis.set_ylabel("Samples occupied (%)")
    for axis in list(axes.flat)[len(fits) :]:
        axis.set_visible(False)
    handles, names = axes[0, 0].get_legend_handles_labels()
    figure.tight_layout()
    figure.legend(
        handles, names, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=8
    )
    saved = c.save_figure(figure, stem)
    plt.close(figure)
    return saved[1]


def verdict(rows):
    """What a reader would take away from the process shares: the leading one, and whether selection leads."""
    share = {r["process"]: r["share"] for r in rows}
    selection = share["heterogeneous selection"] + share["homogeneous selection"]
    return max(share, key=lambda p: share[p]), selection > 0.5


def percent(value):
    return f"{100 * value:.0f}%"


def main():
    inputs, settings, out = c.start(__file__)
    counts = c.read_abundance(inputs["abundance"], counts=True)
    groups = c.read_groups(inputs["groups"], counts.columns)
    for name, least in (("min_samples", 4), ("randomizations", 99), ("depth", 0)):
        if not isinstance(settings[name], int) or settings[name] < least:
            raise c.TableError(f"{name} must be a whole number of at least {least}")
    column = settings["group"]
    labels = c.group_labels(groups, column) if column else pd.Series(ALL, index=counts.columns)
    blocks = (
        c.group_labels(groups, settings["block"])
        if settings["block"]
        else pd.Series(counts.columns, counts.columns)
    )
    wanted = settings["variables"] or []
    wanted = [wanted] if isinstance(wanted, str) else list(wanted)
    environment = c.numeric_variables(groups, wanted) if wanted else None
    counts, repeats = merge_repeats(counts, labels, blocks)
    if repeats:
        keys = np.array([f"{g}|{b}" for g, b in zip(labels, blocks)])
        first = [int(np.flatnonzero(keys == k)[0]) for k in counts.columns]
        if environment is not None:
            environment = environment.groupby(keys).mean().loc[counts.columns]
        labels, blocks = (pd.Series(x.to_numpy()[first], index=counts.columns) for x in (labels, blocks))
    method = text(
        f"抽平后，用零模型随机 {settings['randomizations']} 次：有树时用 βNTI 和 RCbray 判断每对样品之间的主导过程（Stegen 等 2013），"
        "同时算不需要树的随机性比例（按 Ning 等 2019 的思路）和中性模型（Sloan 等 2006）。范围用逐个去掉样品的刀切法，组间比较打乱样品的分组标签。",
        f"Rarefied counts against {settings['randomizations']} null draws: beta-NTI with RCbray when there is a tree (Stegen et al. 2013), "
        "a stochasticity ratio in the manner of Ning et al. 2019, and the neutral model (Sloan et al. 2006). Ranges leave out one sample at a time.",
    )
    small = c.groups_below(labels, settings["min_samples"])
    names = [g for g in dict.fromkeys(labels) if g not in small]
    limits = []

    def give_up(zh, en):
        c.write_summary(
            out / "summary.json",
            module="assembly_process",
            question=QUESTION,
            method=method,
            findings=[],
            limits=[text(zh, en)],
            settings=settings,
            state=c.NOT_APPLICABLE,
        )

    sizes = labels.value_counts()
    if not names:
        listed = "、".join(f"{g} {sizes[g]} 个" for g in small)
        return give_up(
            f"每组独立样品都不到 {settings['min_samples']} 个（{listed}），过程的比例会随便一个样品就大变，没有计算。"
            "需要每组更多独立样地的样品；同一样地多次取样不算。",
            f"No group has {settings['min_samples']} independent samples; more independent plots are needed.",
        )
    if small:
        listed = "、".join(f"{g}（{sizes[g]} 个）" for g in small)
        limits.append(
            text(
                f"样品太少没有算的组：{listed}。它们也没有进入物种库。",
                f"Groups with too few samples, left out: {', '.join(small)}.",
            )
        )
        kept = labels.isin(names)
        counts, labels, blocks = counts.loc[:, kept], labels[kept], blocks[kept]
        environment = environment[kept] if environment is not None else None
    if repeats:
        limits.append(
            text(
                f"有 {repeats} 个样品是同一区组同一组的重复，已经合并，合并后一共 {counts.shape[1]} 个独立样品。",
                f"{repeats} repeated samples were merged; {counts.shape[1]} independent samples remain.",
            )
        )
    smallest = int(counts.sum().min())
    depth = settings["depth"] or smallest
    if depth > smallest:
        raise c.TableError(f"depth is {depth}, but sample {counts.sum().idxmin()} has only {smallest} reads")
    if depth < 100:
        return give_up(
            f"样品 {counts.sum().idxmin()} 只有 {smallest} 条序列，抽平到这么少看不出群落差异。请去掉测序失败的样品后重做。",
            f"Sample {counts.sum().idxmin()} has only {smallest} reads; remove failed samples.",
        )
    table = n.rarefy(counts.to_numpy().astype(np.int64), depth, np.random.default_rng([settings["seed"], 0]))
    present = table.sum(axis=1) > 0
    table, features = table[present], list(counts.index[present])
    if len(features) < 20:
        return give_up(
            f"只有 {len(features)} 个类群，太少，零模型没有打乱的余地。请用更细的分类水平（如 ASV、OTU 或属）。",
            f"Only {len(features)} features; use a finer taxonomic level.",
        )
    if depth < 1000:
        limits.append(
            text(
                f"最浅的样品只有 {depth} 条序列，所有样品都抽平到这个数，稀有类群大多看不到了。",
                f"All samples were rarefied to {depth} reads.",
            )
        )
    members = {g: np.flatnonzero((labels == g).to_numpy()) for g in names}
    size = table.shape[1]

    # Is there a usable tree, and do relatives live alike?
    tree, tips, signal, why = None, None, None, None
    if inputs["tree"] is None:
        why = text(
            "没有系统发育树，所以分不清选择和扩散，只能说随机的成分有多大。要做五种过程的划分，请提供带枝长的树。",
            "No tree, so selection and dispersal cannot be told apart.",
        )
    else:
        tree, lacking, negative = phylo.load_tree(inputs["tree"], features)
        if negative:
            limits.append(
                text(
                    f"树里有 {negative} 条枝长是负数（FastTree、RAxML 常这样写），已当作 0。"
                    "经过这些枝的系统发育距离会偏小，βNTI 跟着偏，最好用把负枝长处理过的树重跑。",
                    f"{negative} branch lengths of the tree are negative (FastTree and RAxML write them so) "
                    "and were read as zero; distances through them come out shorter and beta-NTI with them.",
                )
            )
        place = {f: i for i, f in enumerate(features)}
        tips = np.array([place[t] for t in tree.tips])
        share = (table[tips].sum(axis=0) / depth).min()
        if share < TREE_SHARE:
            why = text(
                f"树里缺 {len(lacking)} 个类群，有的样品只有 {percent(share)} 的序列在树上（要求至少 {percent(TREE_SHARE)}），没有用树做分析。",
                f"{len(lacking)} features are not in the tree, which covers only {percent(share)} of a sample.",
            )
        else:
            if lacking:
                limits.append(
                    text(
                        f"有 {len(lacking)} 个类群不在树上，算 βNTI 时没有用到；树最少覆盖每个样品 {percent(share)} 的序列。",
                        f"{len(lacking)} features are not in the tree.",
                    )
                )
            if environment is not None and (
                environment.notna().all(axis=1).sum() < 5 or (environment.std() == 0).any()
            ):
                limits.append(
                    text(
                        "环境因子缺得太多或没有变化，系统发育信号改用各类群在样品间的分布来检验。",
                        "Environmental variables could not be used for the phylogenetic signal.",
                    )
                )
                environment = None
            signal, used = test_signal(table, tree, tips, environment, settings)
            if signal is None:
                why = text(
                    "没法检验近缘类群的习性是否相近，所以没有用树下结论："
                    "要么至少在两个样品里出现、又在树上的类群太少，要么树里的枝长分不出远近（例如全是 0）。",
                    "The phylogenetic signal could not be tested: too few features, or a tree whose branch "
                    "lengths tell no distance apart.",
                )
            elif not (signal[0]["correlation"] > 0 and signal[0]["p"] <= 0.05):
                why = text(
                    f"近缘的类群习性并不更相近（最近一档的相关 r = {signal[0]['correlation']:.3f}，p = {signal[0]['p']:.3f}），"
                    "βNTI 的前提不成立，所以没有给出五种过程的比例。这不等于没有环境选择。",
                    f"No phylogenetic signal (r = {signal[0]['correlation']:.3f}, p = {signal[0]['p']:.3f}); beta-NTI would not be valid.",
                )
    if why is not None:
        tree = None
        limits.insert(0, why)

    findings, tables, figures = [], [], []
    main_null = {**null_model(table, tree, tips, settings, "main", 1), "size": size}
    if tree is not None:
        inside = np.concatenate([pairs_of(square(main_null["beta_nti"], size), m) for m in members.values()])
        if np.isfinite(inside).mean() < 0.5:
            tree = None
            for key in ("beta_mntd", "beta_nti", "process"):
                del main_null[key]
            limits.insert(
                0,
                text(
                    "大多数样品的类群几乎完全一样（只有多少不同），βNTI 只看各自独有的类群，所以算不出来。",
                    "Most samples hold the same features, which leaves beta-NTI undefined.",
                ),
            )
    pick = np.triu_indices(size, 1)
    pairs = pd.DataFrame({"sample_1": counts.columns[pick[0]], "sample_2": counts.columns[pick[1]]})
    pairs["group_1"], pairs["group_2"] = labels.to_numpy()[pick[0]], labels.to_numpy()[pick[1]]
    for key in ("bray", "beta_mntd", "beta_nti", "rc_bray", "process", "ratio"):
        if key in main_null:
            pairs[key] = main_null[key]
    c.write_table(out / "pairs.tsv", pairs.round(9))
    tables.append(
        (
            "pairs.tsv",
            "每一对样品的数值；成对的数值互不独立，不要拿去做 t 检验",
            "Every pair of samples; pairs are not independent",
        )
    )

    if tree is not None:
        rows = []
        for g, m in members.items():
            own = pairs_of(square(main_null["process"], size), m)
            for r in process_shares(main_null, m):
                rows.append(
                    {
                        "set": g,
                        "samples": len(m),
                        "pairs": len(own),
                        "undetermined_pairs": int((own == UNKNOWN).sum()),
                        **r,
                    }
                )
        for a, b in combinations(names, 2):
            own = square(main_null["process"], size)[np.ix_(members[a], members[b])].ravel()
            for r in process_shares(main_null, members[a], members[b]):
                rows.append(
                    {
                        "set": f"{a} vs {b}",
                        "samples": len(members[a]) + len(members[b]),
                        "pairs": len(own),
                        "undetermined_pairs": int((own == UNKNOWN).sum()),
                        **r,
                    }
                )
        shares = pd.DataFrame(rows)
        c.write_table(out / "processes.tsv", shares.round(9))
        tables.append(
            (
                "processes.tsv",
                "五种过程各占多少对样品，带 95% 范围",
                "Share of the five processes, with 95% ranges",
            )
        )
        between = [f"{a} vs {b}" for a, b in combinations(names, 2)]
        for g in [*names, *(between if len(names) <= 3 else [])]:
            own = shares[shares["set"] == g]
            best = own.loc[own["share"].idxmax()]
            span = (
                f"（95% 范围 {percent(best['low'])}–{percent(best['high'])}）"
                if np.isfinite(best["low"])
                else ""
            )
            selection = own["share"].iloc[:2].sum()
            where = "全部样品" if g == ALL else f"{g} 两组之间" if g in between else f"{g} 组内"
            findings.append(
                {
                    "text": text(
                        f"{where}：样品之间的差异里最常见的是{PROCESSES[best['process']]}，占 {percent(best['share'])} 的样品对{span}；"
                        f"环境选择合计占 {percent(selection)}。",
                        f"{g}: {best['process']} is the most common, in {percent(best['share'])} of sample pairs; selection in total {percent(selection)}.",
                    ),
                    "values": {
                        "group": g,
                        "process": best["process"],
                        "share": best["share"],
                        "low": best["low"],
                        "high": best["high"],
                        "selection": selection,
                    },
                }
            )
        figures.append(
            (
                draw_processes(shares, out / "processes"),
                "五种过程各占多少对样品（%）",
                "Share of assembly processes",
            )
        )
    if signal is not None:
        c.write_table(out / "signal.tsv", pd.DataFrame(signal).round(9))
        tables.append(
            (
                "signal.tsv",
                "系统发育信号：不同亲缘距离上，类群的习性是否相近；第一行用来下判断",
                "Phylogenetic signal by distance class; the first row decides",
            )
        )
        if tree is not None:
            basis = "对环境因子的偏好" if environment is not None else "在样品间的分布"
            findings.append(
                {
                    "text": text(
                        f"前提成立：近缘的类群{basis}更相近（最近一档的相关 r = {signal[0]['correlation']:.3f}，p = {signal[0]['p']:.3f}，用了 {used} 个类群）。",
                        f"Close relatives are alike (r = {signal[0]['correlation']:.3f}, p = {signal[0]['p']:.3f}, {used} features).",
                    ),
                    "values": {
                        "correlation": signal[0]["correlation"],
                        "p": signal[0]["p"],
                        "features": used,
                    },
                }
            )

    # The same under other reasonable null models
    ratio_rows, process_rows = [], []
    kinds = ["main", "group pool", "stricter"] if len(names) > 1 else ["main", "stricter"]
    strict = {**null_model(table, tree, tips, settings, "stricter", 2), "size": size}
    for index, g in enumerate(names):
        m = members[g]
        for kind in kinds:
            if kind == "group pool":
                parts = {**null_model(table[:, m], tree, tips, settings, kind, 10 + index), "size": len(m)}
                own = np.arange(len(m))
            else:
                parts, own = (main_null if kind == "main" else strict), m
            value, low, high = ratio_with_range(parts, own)
            ratio_rows.append(
                {"group": g, "null_model": kind, "samples": len(m), "ratio": value, "low": low, "high": high}
            )
            if tree is not None:
                shares_now = process_shares(parts, own)
                leading, mostly = verdict(shares_now)
                process_rows.append(
                    {
                        "group": g,
                        "null_model": kind,
                        **{r["process"]: r["share"] for r in shares_now},
                        "leading": leading,
                        "selection_over_half": mostly,
                    }
                )
    ratios = pd.DataFrame(ratio_rows)
    c.write_table(out / "stochasticity.tsv", ratios.round(9))
    tables.append(
        ("stochasticity.tsv", "随机性比例，三种零模型各算一遍", "Stochasticity ratio under each null model")
    )
    for g in names:
        own = ratios[(ratios["group"] == g)].set_index("null_model")
        best = own.loc["main"]
        if not np.isfinite(best["ratio"]):
            continue
        where = "全部样品" if g == ALL else g
        known = np.isfinite(best["low"])
        span = f"（95% 范围 {percent(best['low'])}–{percent(best['high'])}）" if known else ""
        alike = np.nanmean(pairs_of(square(main_null["rc_bray"], size), members[g])) < 0
        if known and best["low"] > 0.5:
            zh, en = "和随机抽样的差距不大", "close to random sampling"
        elif known and best["high"] < 0.5:
            zh = f"明显偏离随机，样品之间比随机{'更像' if alike else '更不像'}；" + (
                "环境相似和扩散强都会这样，光看这个数分不开"
                if alike
                else "环境不同和扩散受限（加漂变）都会这样，光看这个数分不开"
            )
            en = f"far from random, samples being {'more' if alike else 'less'} alike than chance"
        else:
            zh, en = "范围跨过 50%，说不准", "undecided"
        findings.append(
            {
                "text": text(
                    f"{where}：不靠树的随机性比例是 {percent(best['ratio'])}{span}，{zh}。",
                    f"{g}: stochasticity ratio {percent(best['ratio'])}, {en}.",
                ),
                "values": {"group": g, "ratio": best["ratio"], "low": best["low"], "high": best["high"]},
            }
        )
    figures.append(
        (
            draw_ratios(ratios, out / "stochasticity"),
            "随机性比例和 95% 范围；虚线是 50%",
            "Stochasticity ratio with 95% ranges",
        )
    )
    changed = []
    if process_rows:
        frame = pd.DataFrame(process_rows)
        c.write_table(out / "null_models.tsv", frame.round(9))
        tables.append(
            ("null_models.tsv", "换一种零模型后五种过程的比例", "Process shares under each null model")
        )
        for g in names:
            own = frame[frame["group"] == g]
            if len(set(own["leading"])) > 1 or len(set(own["selection_over_half"])) > 1:
                changed.append((g, "过程"))
    for g in names:
        own = ratios[(ratios["group"] == g) & ratios["ratio"].notna()]
        if len(set(own["ratio"] > 0.5)) > 1:
            changed.append((g, "随机性比例"))
    used_nulls = "；".join(NULLS[k] for k in kinds)
    if changed:
        listed = "、".join(f"{g} 的{what}" for g, what in changed)
        zh = f"换零模型后结论会变：{listed}。这几条不要写成确定的结论。用过的零模型：{used_nulls}。"
        en = f"Conclusions that depend on the null model: {', '.join(sorted({g for g, _ in changed}))}."
    else:
        zh = f"换零模型后，主要过程和随机性比例在 50% 的哪一边都没有变。用过的零模型：{used_nulls}。"
        en = "The conclusions are the same under every null model tried."
    findings.append(
        {"text": text(zh, en), "values": {"null_models": kinds, "changed": [g for g, _ in changed]}}
    )

    if len(names) > 1:
        rows = compare(main_null, labels, blocks.to_numpy(), names, settings)
        c.write_table(out / "group_comparison.tsv", pd.DataFrame(rows).round(9))
        tables.append(
            (
                "group_comparison.tsv",
                "组间比较，打乱样品的分组标签得到 p 值",
                "Groups compared by permuting samples",
            )
        )
        label = {"stochasticity ratio": "随机性比例", "mean beta-NTI": "平均 βNTI"}
        clear = [r for r in rows if r["q"] <= 0.05]
        tested = [r for r in rows if np.isfinite(r["q"])]
        if clear:
            zh = (
                "组间有差别："
                + "；".join(
                    f"{label[r['measure']]}，{r['group_1']} 是 {r['value_1']:.2f}，{r['group_2']} 是 {r['value_2']:.2f}（校正后 p = {r['q']:.3f}）"
                    for r in clear
                )
                + ("。其余没有显著差别。" if len(clear) < len(tested) else "。")
            )
            en = (
                "Groups differ: "
                + "; ".join(
                    f"{r['measure']} {r['value_1']:.2f} in {r['group_1']}, {r['value_2']:.2f} in {r['group_2']} (adjusted p {r['q']:.3f})"
                    for r in clear
                )
                + "."
            )
        elif tested:
            zh = (
                "各组的随机性比例"
                + ("和平均 βNTI " if tree is not None else "")
                + "没有检出显著差别；样品少时，这不能证明各组一样。"
            )
            en = "No significant difference between groups, which does not show that they are the same."
        else:
            zh, en = None, None
            limits.append(
                text(
                    "可用的区组太少，打乱标签的方式不到 20 种，没有检验组间差别。",
                    "Too few blocks to test differences between groups.",
                )
            )
        if zh:
            findings.append(
                {
                    "text": text(zh, en),
                    "values": {"tested": len(tested), "significant": len(clear), "comparisons": rows},
                }
            )

    fits, parameters, by_feature = fit_groups(table, members)
    if fits:
        by_feature["feature"] = [features[i] for i in by_feature["feature"]]
        c.write_table(out / "neutral_model.tsv", parameters.round(9))
        c.write_table(out / "neutral_features.tsv", by_feature.round(9))
        tables += [
            ("neutral_model.tsv", "中性模型：迁移率 m、拟合度 R²", "Neutral model: migration rate and fit"),
            (
                "neutral_features.tsv",
                "每个类群的出现频率和中性模型的预测",
                "Every feature against the neutral prediction",
            ),
        ]
        for _, r in parameters.iterrows():
            where = "全部样品" if r["group"] == ALL else r["group"]
            span = f"（95% 范围 {r['low']:.2g}–{r['high']:.2g}）" if np.isfinite(r["low"]) else ""
            fit = (
                "出现频率大体符合只靠随机出生、死亡和迁移的预测"
                if r["r2"] >= 0.5
                else "拟合差，迁移率不要引用"
            )
            findings.append(
                {
                    "text": text(
                        f"{where}：中性模型 R² = {r['r2']:.2f}，迁移率 m = {r['migration_rate']:.2g}{span}；{fit}。",
                        f"{r['group']}: neutral model R² = {r['r2']:.2f}, m = {r['migration_rate']:.2g}.",
                    ),
                    "values": {k: r[k] for k in ("group", "r2", "migration_rate", "low", "high")},
                }
            )
        figures.append(
            (
                draw_neutral(fits, members, table, out / "neutral_model"),
                "中性模型：灰带是预测的 95% 范围",
                "Neutral model with its 95% band",
            )
        )
    if tree is not None:
        limits.append(
            text(
                "“同质选择”很容易漏掉：在模拟里，所有样品都受同一种环境筛选时，只有约两成样品对被认出来，其余归到了“没有主导”或“同质扩散”。"
                "所以同质选择比例低，不能说环境没有起筛选作用。",
                "Homogeneous selection is easily missed: simulations recognised it in about a fifth of the pairs where it acted.",
            )
        )
    limits += [
        text(
            "这些过程是从分布格局倒推的，不是直接观察到的。“没有哪个过程占主导”只表示没有超出随机，不等于证明了漂变。",
            "Processes are inferred from patterns; 'undominated' does not prove drift.",
        ),
        text(
            "随机性比例衡量的是离随机抽样有多远，不是“随机过程占百分之几”：在模拟里，只有扩散限制和漂变时它可以低于 50%，"
            "有环境选择时它也可以高于 80%。",
            "The stochasticity ratio is a distance from random sampling, not the share of random processes.",
        ),
        text(
            "中性模型拟合得好不代表没有选择：有选择的群落也常常拟合得不错。R² 高只能说“不矛盾”。",
            "A good neutral fit does not rule out selection.",
        ),
        text(
            "结论取决于取样范围：所有样品合在一起当物种库，换一批样品或加一组，比例会变，不要和别的论文直接比数字。",
            "Shares depend on the pool of samples and are not comparable between studies.",
        ),
    ]
    c.write_summary(
        out / "summary.json",
        module="assembly_process",
        question=QUESTION,
        method=method,
        findings=findings,
        limits=limits,
        tables=[{"file": f, "title": text(zh, en)} for f, zh, en in tables],
        figures=[{"file": f, "title": text(zh, en)} for f, zh, en in figures],
        settings=settings,
    )


if __name__ == "__main__":
    try:
        main()
    except c.TableError as error:
        raise SystemExit(f"assembly_process: {error}") from None
