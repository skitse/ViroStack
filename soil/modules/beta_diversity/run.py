"""Differences in composition between samples, and whether the groups explain them."""

import itertools
import math
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import community as c  # noqa: E402
from community import compare, depth, design, figures, options, ordination, permanova  # noqa: E402
from community.text import both, names, p, quoted, some  # noqa: E402

figures.style()

BRAY, JACCARD, AITCHISON = "bray_curtis", "jaccard", "aitchison"
# Name, what it looks at (zh, en).
MEASURES = {
    BRAY: ("Bray-Curtis", "主要看丰度高的类群", "mostly the abundant taxa"),
    JACCARD: ("Jaccard", "只看有没有，不看多少", "presence only, not amounts"),
    AITCHISON: ("Aitchison", "看类群之间的比例", "ratios between taxa"),
}
ALL = "all groups"
MARKERS = "osD^vPX*"


def between(table, measure, zero=1.0):
    """Condensed distances between the columns of ``table``; ``zero`` is added to every cell before logs."""
    rows = table.T
    if measure == BRAY:
        return pdist(rows / rows.sum(axis=1, keepdims=True), "braycurtis")
    if measure == JACCARD:
        seen = (rows > 0).astype(float)
        shared = seen @ seen.T
        size = np.diag(shared)
        return squareform(1 - shared / (size[:, None] + size[None, :] - shared), checks=False)
    logs = np.log(rows + zero)
    return pdist(logs - logs.mean(axis=1, keepdims=True), "euclidean")


def distances(counts, reads, draws, seed):
    """Mean distance over ``draws`` random subsamples of ``reads`` reads per sample (as vegan's avgdist)."""
    counts = counts[counts.sum(axis=1) > 0]
    if (counts.sum(axis=0) == reads).all():
        draws = 1
    total = dict.fromkeys(MEASURES, 0.0)
    for draw in range(draws):
        rng = np.random.default_rng([seed, draw])
        table = np.column_stack([depth.subsample(column, reads, rng) for column in counts.T]).astype(float)
        for measure in MEASURES:
            total[measure] = total[measure] + between(table, measure)
    return {measure: squareform(value / draws) for measure, value in total.items()}


def of_shares(abundance):
    """Without counts depth cannot be levelled: presence means nothing then, so no Jaccard. Zeros take half of
    the smallest share in the table before logs."""
    share = (abundance / abundance.sum()).to_numpy()
    share = share[share.sum(axis=1) > 0]
    filled = np.where(share > 0, share, share[share > 0].min() / 2)
    return {
        BRAY: squareform(between(share, BRAY)),
        AITCHISON: squareform(between(filled, AITCHISON, 0.0)),
    }


def analyse(distance, labels, block, permutations, seed):
    options_ = {"permutations": permutations, "seed": seed}
    sizes = labels.value_counts()
    tested = (labels.map(sizes) >= permanova.MINIMUM).to_numpy()
    kept, inside = labels[tested], None if block is None else block[tested]
    part = distance[np.ix_(tested, tested)]
    groups = list(dict.fromkeys(kept))
    spread = permanova.scatter(distance, labels)
    overall, scattered = (permanova.Test(permanova.TOO_FEW, len(kept)) for _ in range(2))
    if len(groups) > 1:
        overall = permanova.permanova(part, kept, inside, **options_)
        scattered = permanova.dispersion(part, kept, inside, **options_)[1]
    result = {
        "overall": overall,
        "scatter": spread,
        "dispersion": scattered,
        "outliers": compare.outliers(pd.Series(spread, labels.index), labels),
        "pairs": {},
    }
    if len(groups) > 2:
        for a, b in itertools.combinations(groups, 2):
            two = kept.isin([a, b]).to_numpy()
            result["pairs"][a, b] = permanova.permanova(
                part[np.ix_(two, two)], kept[two], None if inside is None else inside[two], **options_
            )
        for test, value in zip(
            result["pairs"].values(), design.holm([test.p for test in result["pairs"].values()])
        ):
            test.adjusted = float(value)
    points, share = ordination.pcoa(distance)
    result["pcoa"] = np.pad(points[:, :2], ((0, 0), (0, max(0, 2 - points.shape[1]))))
    result["share"] = np.pad(share[:2], (0, max(0, 2 - len(share))))
    if len(labels) >= 4 and distance.max() > 0:
        result["nmds"], result["stress"] = ordination.nmds(distance, seed=seed)
    return result


def draw(results, labels, block, stem):
    colours = c.group_colours(labels)
    kinds = [] if block is None else list(dict.fromkeys(block))
    if len(kinds) > len(MARKERS):
        kinds = []
    shown = [method for method in ("pcoa", "nmds") if any(method in result for result in results.values())]
    figure, axes = plt.subplots(
        len(shown), len(results), figsize=(3.1 * len(results) + 1.5, 3.0 * len(shown)), squeeze=False
    )
    for column, (measure, result) in enumerate(results.items()):
        for row, method in enumerate(shown):
            axis, test = axes[row, column], result["overall"]
            if method == "pcoa":
                axis.set_title(MEASURES[measure][0], loc="left")
                if test.state == permanova.TESTED:
                    axis.set_title(f"R² = {test.r2:.2f}, adj. {p(test.adjusted)}", fontsize=8, loc="right")
                axis.set_xlabel(f"PCoA 1 ({100 * result['share'][0]:.1f}%)")
                axis.set_ylabel(f"PCoA 2 ({100 * result['share'][1]:.1f}%)")
                axis.axhline(0, color="#DDDDDD", linewidth=0.7, zorder=0)
                axis.axvline(0, color="#DDDDDD", linewidth=0.7, zorder=0)
            else:
                axis.set(xlabel="NMDS 1", ylabel="NMDS 2")
            if method not in result:
                axis.text(0.5, 0.5, "all distances are 0", ha="center", transform=axis.transAxes)
                continue
            if method == "nmds":
                axis.set_title(f"stress = {result['stress']:.3f}", fontsize=8, loc="right")
            points = result[method]
            for name, colour in colours.items():
                rows = np.flatnonzero((labels == name).to_numpy())
                middle = points[rows].mean(axis=0)
                for i in rows:
                    if len(rows) > 2:
                        axis.plot(*zip(middle, points[i]), color=colour, linewidth=0.6, alpha=0.5, zorder=1)
                    marker = MARKERS[kinds.index(block.iloc[i])] if kinds else "o"
                    axis.scatter(
                        *points[i],
                        s=28,
                        color=colour,
                        marker=marker,
                        edgecolor=figures.EDGE,
                        linewidth=0.4,
                        zorder=2,
                    )
            axis.margins(0.1)
            axis.set_aspect("equal", adjustable="datalim")  # distances in the picture are distances
            axis.locator_params(nbins=5)
    figure.tight_layout()
    handles = [plt.Line2D([], [], color=v, marker="o", ls="", label=k) for k, v in colours.items()]
    legends = [("Group", handles)]
    if kinds:
        shapes = [
            plt.Line2D([], [], color="#777777", marker=MARKERS[i], ls="", label=str(name))
            for i, name in enumerate(kinds)
        ]
        legends.append(("Block", shapes))
    top = 0.97
    for title, handles in legends:
        figure.legend(
            handles=handles,
            title=title,
            bbox_to_anchor=(1.0, top),
            loc="upper left",
            borderaxespad=0,
            alignment="left",
        )
        top -= (0.21 * (len(handles) + 1) + 0.15) / figure.get_figheight()
    files = c.save_figure(figure, stem)
    plt.close(figure)
    return files


def spread_in_words(result, labels, values):
    """Which group scatters most and least."""
    means = pd.Series(result["scatter"]).groupby(labels.to_numpy(), sort=False).mean()
    means = means[[name for name in means.index if (labels == name).sum() >= permanova.MINIMUM]]
    values["mean_distance_to_median"] = means.to_dict()
    values["dispersion_p"] = result["dispersion"].p
    wide, tight = means.idxmax(), means.idxmin()
    return (
        wide,
        tight,
        f"PERMDISP {p(result['dispersion'].p)}，{quoted(wide)} 最散，{quoted(tight)} 最集中",
        f"PERMDISP {p(result['dispersion'].p)}; {quoted(wide, zh=False)} most, {quoted(tight, zh=False)} least",
    )


def finding(measure, result, labels, blocked):
    name, zh, en = MEASURES[measure]
    test, spread = result["overall"], result["dispersion"]
    sizes = labels.value_counts()
    values = {"measure": measure, "r2": test.r2, "p_adjusted": test.adjusted}
    head_zh, head_en = f"{name} 距离（{zh}）：", f"{name} distances ({en}): "
    if test.state == permanova.CONSTANT:
        return {
            "text": both(
                f"{head_zh}所有样品之间的距离都是 0，没有差别可比。",
                f"{head_en}all distances are 0; there is nothing to compare.",
            ),
            "values": {"measure": measure},
        }
    if test.state == permanova.UNREACHABLE:
        values |= {"smallest_possible_p": test.smallest_p, "missing": test.missing}
        more = f"再加 {test.missing} 个区组" if blocked else f"每组再加 {test.missing} 个独立样品"
        more_en = (
            f"{test.missing} more blocks" if blocked else f"{test.missing} more independent samples per group"
        )
        return {
            "text": both(
                f"{head_zh}分组占全部差异的 {100 * test.r2:.0f}%，但下不了结论：样品太少，分组标签一共只有 "
                f"{test.permutations} 种排法，p 最小也有 {test.smallest_p:.2f}，差别再大也不可能显著。{more}才有可能检出。",
                f"{head_en}the groups account for {100 * test.r2:.0f}% of all variation, but this stays open: with so "
                f"few samples there are only {test.permutations} ways to assign the groups and p cannot go below "
                f"{test.smallest_p:.2f}, however large the difference. It takes at least {more_en}.",
            ),
            "values": values,
        }
    unlike = spread.state == permanova.TESTED and spread.p < 0.05
    if test.adjusted >= 0.05:
        text_zh = (
            f"{head_zh}没有检出组间差异（PERMANOVA，校正后 {p(test.adjusted)}，R² = {test.r2:.2f}）。"
            "没有检出不等于各组相同。"
        )
        text_en = (
            f"{head_en}no difference between groups was detected (PERMANOVA, adjusted {p(test.adjusted)}, "
            f"R2 = {test.r2:.2f}). That does not show that the groups are equal."
        )
        if test.p < 0.05:
            values["p"] = test.p
            text_zh += f"单看这一种距离 {p(test.p)}，但几种距离一起校正后不显著，只能当线索。"
            text_en += (
                f" On its own {p(test.p)}, but several distances were tested together and it does not hold after "
                "adjustment; take it as a hint only."
            )
        if unlike:
            wide, tight, words_zh, words_en = spread_in_words(result, labels, values)
            text_zh += f"各组内部的离散程度倒是不同（{words_zh}）：有的组里样品彼此差得更多。"
            text_en += (
                f" The groups do scatter unequally ({words_en}): samples differ more within some groups."
            )
            if sizes[wide] > sizes[tight]:
                text_zh += "最散的组样品也多，这种情况 PERMANOVA 偏保守，可能漏掉真实的差异。"
                text_en += (
                    " The widest group is also the larger one, which makes PERMANOVA miss real differences."
                )
        return {"text": both(text_zh, text_en), "values": values}
    text_zh = f"{head_zh}各组的群落不同（PERMANOVA，校正后 {p(test.adjusted)}），分组占全部差异的 {100 * test.r2:.0f}%。"
    text_en = (
        f"{head_en}the groups differ (PERMANOVA, adjusted {p(test.adjusted)}) and account for "
        f"{100 * test.r2:.0f}% of all variation."
    )
    if unlike:
        wide, tight, words_zh, words_en = spread_in_words(result, labels, values)
        text_zh += f"但各组内部的离散程度也不同（{words_zh}），所以这个显著可能来自离散度，不一定是组成变了。"
        text_en += (
            f" But the groups also scatter unequally ({words_en}), so the result may come from the spread and not "
            "from a shift of composition."
        )
        if sizes[wide] < sizes[tight]:
            text_zh += "最散的组样品反而少，这种情况 p 值会严重偏小，不能当证据。"
            text_en += (
                " The widest group has fewer samples, which makes p far too small: do not use it as evidence."
            )
        elif sizes[wide] == sizes[tight]:
            text_zh += "两者样品数相同能减轻这个影响，但不能消除；请看排序图里各组的中心是不是分开。"
            text_en += (
                " Equal numbers of samples soften that but do not remove it; look whether the centres of the "
                "groups are apart in the ordination."
            )
        else:
            text_zh += "不过最散的组样品也多，这种情况检验偏保守，差异更可能是真的。"
            text_en += " The widest group is also the larger one, though, which makes the test cautious."
    elif spread.state == permanova.TESTED:
        values["dispersion_p"] = spread.p
        text_zh += (
            f"没有检出组内离散度的差别（PERMDISP {p(spread.p)}；样品少时它不灵敏），差异更可能来自组成本身。"
        )
        text_en += (
            f" No difference in spread was detected (PERMDISP {p(spread.p)}; not a sensitive test with few samples), "
            "which points to a shift of composition."
        )
    else:
        text_zh += "组内离散度没法检验，差异也可能来自离散度。"
        text_en += " The spread within groups could not be tested and may be behind the difference."
    if result["pairs"]:
        words = pairs_in_words(result["pairs"], values)
        text_zh, text_en = text_zh + words[0], text_en + words[1]
    return {"text": both(text_zh, text_en), "values": values}


def pairs_in_words(pairs, values):
    apart = [pair for pair, test in pairs.items() if test.adjusted < 0.05]
    values["pairs_different"], values["pairs"] = len(apart), len(pairs)
    lowest = min(test.smallest_p for test in pairs.values()) * len(pairs)
    if len(apart) == len(pairs):
        return "两两比较（Holm 校正），每两组之间都不同。", " Every two groups differ (Holm)."
    if apart:
        zh = "，".join(f"{quoted(a)} 和 {quoted(b)}" for a, b in apart[:6])
        en = ", ".join(f"{quoted(a, zh=False)} and {quoted(b, zh=False)}" for a, b in apart[:6])
        cut_zh, cut_en = (
            ("等，全部见 permanova.tsv", ", all in permanova.tsv") if len(apart) > 6 else ("", "")
        )
        return (
            f"两两比较（Holm 校正），{len(pairs)} 对里有 {len(apart)} 对不同：{zh}{cut_zh}。",
            f" {len(apart)} of {len(pairs)} pairs differ (Holm): {en}{cut_en}.",
        )
    if lowest >= 0.05:
        values["smallest_possible_pair_p"] = least = min(lowest, 1)
        return (
            f"但说不出是哪几组：每对的样品太少，校正后的 p 最小也有 {least:.2f}，两两比较不可能显著。",
            f" Which groups differ stays open: with so few samples per pair the adjusted p cannot go below {least:.2f}.",
        )
    return "两两比较没有哪一对单独达到显著。", " No single pair reaches significance."


def main(argv=None):
    inputs, settings, out = c.start(__file__, argv)
    abundance = c.read_abundance(inputs["abundance"])
    groups = c.read_groups(inputs["groups"], abundance.columns)
    columns = {key: options.column(settings, key) for key in ("group", "block", "unit")}
    draws, seed = options.whole(settings, "draws"), options.whole(settings, "seed", 0)
    permutations = options.whole(settings, "permutations", 99)
    wanted = None if settings["depth"] is None else options.whole(settings, "depth")
    if abundance.to_numpy().max() <= 1 and set(np.unique(abundance.to_numpy())) <= {0.0, 1.0}:
        raise c.TableError(f"{inputs['abundance']}: only 0 and 1; this needs abundances, not presence")
    counts = depth.is_counts(abundance)
    data = design.independent_samples(abundance, groups, **columns, counts=counts)
    totals = data.abundance.sum()
    if counts:
        reads, shallow = depth.common_depth(totals, wanted, data.labels)
        kept = data.abundance.drop(columns=shallow)
    else:
        if wanted is not None:
            raise c.TableError("depth needs read counts, and this table holds fractions or normalised values")
        reads, shallow, kept = None, [], data.abundance
    labels = data.labels[kept.columns]
    block = None if data.block is None else data.block[kept.columns]
    if counts:
        matrices = distances(kept.to_numpy().astype(np.int64), reads, draws, seed)
    else:
        matrices = of_shares(kept)

    results = {
        measure: analyse(matrix, labels, block, permutations, seed) for measure, matrix in matrices.items()
    }
    for test in ("overall", "dispersion"):
        adjusted = c.adjust_pvalues([result[test].p for result in results.values()])
        for result, value in zip(results.values(), adjusted):
            result[test].adjusted = float(value)
    write_tables(out, results, matrices, labels, block)
    picture = draw(results, labels, block, out / "ordination")

    possible = {result["overall"].state for result in results.values()} & {
        permanova.TESTED,
        permanova.UNREACHABLE,
    }
    findings = []
    if possible:
        findings = [
            finding(measure, result, labels, block is not None) for measure, result in results.items()
        ]
    tables = [
        ("permanova.tsv", "组间差异的检验（PERMANOVA）", "Tests between groups (PERMANOVA)"),
        ("dispersion.tsv", "组内离散度（PERMDISP）", "Spread within groups (PERMDISP)"),
        ("coordinates.tsv", "排序图坐标", "Coordinates of the ordinations"),
        *(
            (f"distance_{m}.tsv", f"{MEASURES[m][0]} 距离矩阵", f"{MEASURES[m][0]} distances")
            for m in matrices
        ),
    ]
    c.write_summary(
        out / "summary.json",
        module="beta_diversity",
        state=c.COMPLETED if findings else c.NOT_APPLICABLE,
        question=both(
            "各组的群落组成是不是不同？差别来自组成本身，还是有的组内部更杂？",
            "Do the groups differ in community composition, and is that a shift of composition or a difference in "
            "spread?",
        ),
        method=method(counts, reads, block, draws, permutations),
        findings=findings,
        limits=[
            *data.notes,
            *about_input(counts, wanted, reads, shallow, totals, labels),
            *about_tests(columns["group"], labels, results, findings),
            *about_pictures(results, labels, data.block),
            *about_meaning(findings),
        ],
        tables=[{"file": name, "title": both(zh, en)} for name, zh, en in tables],
        figures=[{"file": picture[1], "title": both("PCoA 和 NMDS 排序图", "PCoA and NMDS ordinations")}],
        settings=settings,
    )


def write_tables(out, results, matrices, labels, block):
    tests, spreads, places = [], [], []
    for measure, result in results.items():
        named = {ALL: result["overall"], **{f"{a} vs {b}": t for (a, b), t in result["pairs"].items()}}
        for name, test in named.items():
            tests.append(
                {
                    "distance": measure,
                    "comparison": name,
                    "state": test.state,
                    "samples": test.n,
                    "F": test.f,
                    "df1": test.df1,
                    "df2": test.df2,
                    "R2": test.r2,
                    "omega2": test.omega2,
                    "block_R2": test.block_r2,
                    "p": test.p,
                    "p_adjusted": test.adjusted,
                    "permutations": test.permutations,
                    "all_permutations": test.exact,
                    "smallest_possible_p": test.smallest_p,
                }
            )
        spread = result["dispersion"]
        scatter = pd.Series(result["scatter"], index=labels.index)
        for name in dict.fromkeys(labels):
            spreads.append(
                {
                    "distance": measure,
                    "group": name,
                    "samples": int((labels == name).sum()),
                    "mean_distance_to_median": scatter[labels == name].mean(),
                    "state": spread.state,
                    "F": spread.f,
                    "df1": spread.df1,
                    "df2": spread.df2,
                    "p": spread.p,
                    "p_adjusted": spread.adjusted,
                    "smallest_possible_p": spread.smallest_p,
                }
            )
        for method in ("pcoa", "nmds"):
            if method not in result:
                continue
            part = pd.DataFrame(
                {"distance": measure, "method": method.upper().replace("PCOA", "PCoA")}, labels.index
            )
            part.insert(2, "sample", labels.index)
            part.insert(3, "group", labels.to_numpy())
            if block is not None:
                part.insert(4, "block", block.to_numpy())
            part["axis1"], part["axis2"] = result[method].T.round(9)
            part["axis1_percent"], part["axis2_percent"] = (
                100 * result["share"] if method == "pcoa" else (math.nan, math.nan)
            )
            part["stress"] = round(result["stress"], 9) if method == "nmds" else math.nan
            places.append(part)
        matrix = pd.DataFrame(matrices[measure], index=labels.index, columns=labels.index)
        matrix.index.name = "sample"
        c.write_table(out / f"distance_{measure}.tsv", matrix, index=True)
    c.write_table(out / "permanova.tsv", pd.DataFrame(tests))
    c.write_table(out / "dispersion.tsv", pd.DataFrame(spreads))
    c.write_table(out / "coordinates.tsv", pd.concat(places, ignore_index=True))


def method(counts, reads, block, draws, permutations):
    if counts:
        zh = (
            f"每个样品随机抽 {reads:,} 条 reads，算 Bray-Curtis、Jaccard（有无）和 Aitchison 距离（加 1 后取中心"
            f"对数比），重复 {draws} 次取平均；"
        )
        en = (
            f"{reads:,} reads were drawn at random from each sample and Bray-Curtis, Jaccard (presence) and Aitchison "
            f"distances (centred log-ratio after adding 1) computed; distances are means over {draws} "
            "draws. "
        )
    else:
        zh = "用相对丰度算 Bray-Curtis 和 Aitchison 距离（0 用表中最小非零值的一半代替）；"
        en = (
            "Bray-Curtis and Aitchison distances come from the relative abundances (zeros replaced by half of the "
            "smallest share). "
        )
    inside = "，区组先进入模型，置换只在区组内进行" if block is not None else ""
    inside_en = ", with blocks fitted first and permutations inside blocks" if block is not None else ""
    zh += (
        f"PERMANOVA 检验组间差异（最多 {permutations} 次置换{inside}），三种距离的 p 值用 "
        "Benjamini-Hochberg 校正，两两比较用 Holm 校正；PERMDISP 用到空间中位数的距离检验组内离散度，"
        "它只用来提醒，不做校正。"
    )
    en += (
        f"Groups were compared by PERMANOVA (up to {permutations} permutations{inside_en}); p values were "
        "adjusted over the distances (Benjamini-Hochberg) and over the pairs (Holm). PERMDISP compares distances to "
        "the spatial median; it serves as a warning and is not adjusted."
    )
    return both(zh, en)


def about_input(counts, wanted, reads, shallow, totals, labels):
    """What was wrong with the table, and what was done about it."""
    if not counts:
        return [
            both(
                "输入不是 reads 数，没法把测序深度拉平：Jaccard 不适用，另外两种距离里也可能混有测序深度的影响。"
                "要排除的话请提供原始计数表。",
                "The input is not read counts, so sequencing depth cannot be levelled: Jaccard does not apply, and the "
                "other two distances may carry an effect of depth. Provide raw counts to rule that out.",
            )
        ]
    limits = []
    if shallow:
        reason = "你设定的深度" if wanted else "同组中位数的十分之一"
        reason_en = "the depth you set" if wanted else "a tenth of the median of their group"
        listed = [f"{quoted(name)}（{int(totals[name]):,}）" for name in shallow]
        listed_en = [f"{quoted(name, zh=False)} ({int(totals[name]):,})" for name in shallow]
        limits.append(
            both(
                f"{len(shallow)} 个样品的 reads 太少，不到{reason}，没有参加比较：{some(listed)}。",
                f"{len(shallow)} samples have fewer reads than {reason_en} and were left out: "
                f"{some(listed_en, zh=False)}.",
            )
        )
    usual = float(totals[labels.index].median())
    if reads < depth.LOW_SHARE * usual:
        limits.append(
            both(
                f"样品的测序深度差得很大：为了公平，都按 {reads:,} 条 reads 比较，而中位数是 {usual:,.0f} 条，"
                "多数 reads 没有用上，少见的类群看不到。如果只有几个样品特别浅，可以用 --set depth=N 提高深度、"
                "舍去它们，再看结论变不变。",
                f"Depth differs widely between samples: all were compared at {reads:,} reads for fairness, while the "
                f"median is {usual:,.0f}, so most reads were not used and rare taxa stay unseen. If only a few "
                "samples are that shallow, raise the depth with --set depth=N, which leaves them out, and see "
                "whether the conclusions hold.",
            )
        )
    return limits


def about_tests(group, labels, results, findings):
    limits, sizes = [], labels.value_counts()
    small = c.groups_below(labels, permanova.MINIMUM)
    if len(sizes) == 1:
        limits.append(
            both(
                f"{group} 列里只有 {quoted(sizes.index[0])} 一个组，没有可以比较的对象。",
                f"Column {group} holds one group only, {quoted(sizes.index[0], zh=False)}: nothing to compare with.",
            )
        )
    elif small:
        listed = [f"{quoted(name)}（{sizes[name]} 个）" for name in small]
        listed_en = [f"{quoted(name, zh=False)} ({sizes[name]})" for name in small]
        limits.append(
            both(
                f"独立样品少于 {permanova.MINIMUM} 个的组只画在图上，不做检验：{some(listed)}。至少要补到 "
                f"{permanova.MINIMUM} 个，最好 5 个以上。",
                f"Groups with fewer than {permanova.MINIMUM} independent samples are drawn but not tested: "
                f"{some(listed_en, zh=False)}. They need at least {permanova.MINIMUM}, better 5 or more.",
            )
        )
    if not findings and len(sizes) - len(small) >= 2:
        if all(result["overall"].state == permanova.CONSTANT for result in results.values()):
            limits.append(
                both(
                    "所有样品的组成完全一样，没有差别可比。",
                    "All samples have the same composition; nothing to compare.",
                )
            )
        else:
            limits.append(
                both(
                    "扣除区组的影响后，剩下的样品不够估计误差，没有做检验。需要更多区组，或每个区组里有更多组的样品。",
                    "Once blocks are accounted for, too few samples are left to estimate the error; nothing was tested. "
                    "It takes more blocks, or blocks that hold samples of more groups.",
                )
            )
    return limits


def about_pictures(results, labels, block):
    limits = []
    far = {}
    for measure, result in results.items():
        for name in result["outliers"]:
            far.setdefault(name, []).append(MEASURES[measure][0])
    if far:
        listed = [f"{quoted(name)}（{some(measures)}）" for name, measures in far.items()]
        listed_en = [
            f"{quoted(name, zh=False)} ({some(measures, zh=False)})" for name, measures in far.items()
        ]
        limits.append(
            both(
                f"{some(listed)}离同组其他样品特别远，会把排序图拉开，也会左右检验。请先查取样、建库和标签有没有出错；"
                "没有正当理由不要删。",
                f"Far from the rest of their group: {some(listed_en, zh=False)}. Such samples stretch the ordination and "
                "sway the tests. Check sampling, library and labels first; do not remove a sample without a reason.",
            )
        )
    stress = {MEASURES[m][0]: result["stress"] for m, result in results.items() if "stress" in result}
    high = {name: value for name, value in stress.items() if value > 0.2}
    if high:
        limits.append(
            both(
                f"NMDS 的 stress 超过 0.2（{some([f'{name} {value:.2f}' for name, value in high.items()])}），二维图"
                "不能如实反映样品间的距离，请看 PCoA 和检验结果。",
                f"NMDS stress is above 0.2 ({some([f'{name} {value:.2f}' for name, value in high.items()], zh=False)}): "
                "two dimensions do not show the distances faithfully; rely on the PCoA and the tests.",
            )
        )
    flat = [name for name, value in stress.items() if value < 0.01]
    if flat:
        limits.append(
            both(
                f"{some(flat)} 的 NMDS stress 接近 0，这不说明图画得好：样品太少，或者有的样品、有的组离得太远，其余的就会挤成"
                "一团，点的位置不可靠，请看 PCoA。",
                f"NMDS stress is about 0 for {some(flat, zh=False)}. That is no sign of a good picture: it happens with "
                "few samples, or when some samples or groups lie so far off that the others collapse. Look at the PCoA instead.",
            )
        )
    limits.append(
        both(
            "排序图只显示了一部分差异，两组在图上分开或重叠都不能代替检验。",
            "An ordination shows part of the variation; groups lying apart or together there is no test.",
        )
    )
    hidden = figures.missing_letters([*labels.unique(), *(block.unique() if block is not None else [])])
    if hidden:
        limits.append(
            both(
                f"没有能显示这些名字的字体，图里会是方框：{names(hidden)}。重跑一次 bash setup.sh 会装上中文字体。",
                f"No installed font can draw these names, the figure shows boxes: {names(hidden, zh=False)}. Running "
                "bash setup.sh again installs one for Chinese.",
            )
        )
    return limits


def about_meaning(findings):
    if not findings:
        return []
    return [
        both(
            "群落不同不等于由分组因素造成，除非处理是随机分配的；是哪些类群不同要看差异分析。",
            "Communities that differ were not necessarily changed by what defines the groups, unless treatments were "
            "assigned at random; which taxa differ is the question of the differential analysis.",
        )
    ]


if __name__ == "__main__":
    try:
        main()
    except c.TableError as error:
        raise SystemExit(f"beta_diversity: {error}") from None
