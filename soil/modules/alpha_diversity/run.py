"""Alpha diversity at one sequencing depth, compared between groups."""

import math
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import community as c  # noqa: E402
from community import compare, depth, design, figures, options  # noqa: E402
from community.text import both, names, p, quoted, some  # noqa: E402

figures.style()

RICHNESS, CHAO1, SHANNON, SIMPSON = "richness", "chao1", "shannon", "simpson"
COVERAGE, SAME_COVERAGE = "coverage", "richness_same_coverage"
NAMES = {
    RICHNESS: ("丰富度", "Richness", "Richness (features)"),
    CHAO1: ("Chao1 指数", "Chao1", "Chao1 (features)"),
    SHANNON: ("Shannon 指数", "Shannon", "Shannon index (ln)"),
    SIMPSON: ("Simpson 指数", "Simpson", "Simpson index (1 - D)"),
    COVERAGE: ("覆盖度", "Coverage", "Coverage"),
    SAME_COVERAGE: ("等覆盖度下的丰富度", "Richness at equal coverage", "Features"),
}
MAIN = (RICHNESS, CHAO1, SHANNON, SIMPSON)  # reported and adjusted together; the other two are checks
DIGITS = {RICHNESS: 1, CHAO1: 1, SHANNON: 3, SIMPSON: 4, COVERAGE: 4, SAME_COVERAGE: 1}
# Why an index has no test, for the table and for the report.
NO_COUNTS = "needs read counts"
NO_SINGLETONS = "features seen once were removed from the table"


def reads_for_coverage(counts, wanted):
    """The smallest number of reads at which a sample reaches this coverage."""
    low, high = 1, int(counts.sum())
    while low < high:
        middle = (low + high) // 2
        if depth.coverage(counts, middle)[0] >= wanted:
            high = middle
        else:
            low = middle + 1
    return low


def of_counts(abundance, reads, draws, seed, rare):
    """Indices of every sample at ``reads`` reads. ``rare``: features seen once are in the table."""
    columns = {name: abundance[name].to_numpy().astype(np.int64) for name in abundance.columns}
    lowest = min(depth.coverage(x)[0] for x in columns.values()) if rare else math.nan
    rows = {}
    for name, x in columns.items():
        row = {
            RICHNESS: depth.richness(x, reads)[0],
            SHANNON: depth.shannon(x, reads),
            SIMPSON: depth.simpson(x, reads),
        }
        if rare:
            rng = np.random.default_rng(seed)  # the same for every sample: their order must not matter
            whole = x.sum() == reads
            row[CHAO1] = (
                depth.chao1(x)
                if whole
                else np.mean([depth.chao1(depth.subsample(x, reads, rng)) for _ in range(draws)])
            )
            row[COVERAGE] = depth.coverage(x, reads)[0]
            row[SAME_COVERAGE] = depth.richness(x, reads_for_coverage(x, lowest))[0]
        rows[name] = row
    return pd.DataFrame.from_dict(rows, orient="index").reindex(columns=list(NAMES)), lowest


def of_shares(abundance):
    """What does not need counts. How many features a sample shows depends on its reads, so not richness."""
    share = abundance / abundance.sum()
    logs = np.log(share.where(share > 0, 1.0))
    table = pd.DataFrame({SHANNON: -(share * logs).sum(), SIMPSON: 1 - (share**2).sum()})
    return table.reindex(columns=list(NAMES))


def curves(abundance, reads):
    rows = []
    for name in abundance.columns:
        x = abundance[name].to_numpy().astype(np.int64)
        total = int(x.sum())
        points = np.r_[np.geomspace(1, total, 40), np.linspace(1, total, 30), min(reads, total)]
        points = np.unique(points.round().astype(np.int64))
        rows.append(
            pd.DataFrame(
                {
                    "sample": name,
                    "reads": points,
                    "expected_features": depth.richness(x, points),
                    "coverage": depth.coverage(x, points),
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def draw_curves(table, labels, reads, stem):
    colours = c.group_colours(labels)
    figure, axis = plt.subplots(figsize=(5.6, 3.8))
    for name, part in table.groupby("sample", sort=False):
        axis.plot(part["reads"], part["expected_features"], color=colours[labels[name]], linewidth=1.1)
        last = part.iloc[-1]
        axis.plot(last["reads"], last["expected_features"], "o", ms=3, color=colours[labels[name]])
    axis.axvline(reads, color="#555555", linestyle="--", linewidth=0.9)
    axis.annotate(
        f"compared at {reads:,} reads",
        (reads, 0.02),
        xycoords=("data", "axes fraction"),
        xytext=(4, 0),
        textcoords="offset points",
        fontsize=8,
        color="#555555",
    )
    axis.set(xlabel="Reads", ylabel="Expected number of features", xlim=(0, None), ylim=(0, None))
    axis.xaxis.set_major_formatter(lambda value, _: f"{value:,.0f}")
    axis.locator_params(axis="x", nbins=6)
    handles = [plt.Line2D([], [], color=colour, label=name) for name, colour in colours.items()]
    axis.legend(handles=handles, bbox_to_anchor=(1.01, 1), loc="upper left")
    files = c.save_figure(figure, stem)
    plt.close(figure)
    return files


def draw_indices(table, labels, results, shown, stem):
    colours = c.group_colours(labels)
    width = min(max(2.3, 0.62 * len(colours) + 0.9), 4.6)
    columns = len(shown) if width * len(shown) <= 13 else 2
    rows = -(-len(shown) // columns)
    figure, axes = plt.subplots(rows, columns, figsize=(width * columns, 3.3 * rows), squeeze=False)
    for axis, index in zip(axes.flat, shown):
        result = results[index]
        different = result.state == compare.TESTED and result.adjusted < 0.05
        letters = result.letters if different and len(result.letters) > 2 else None
        figures.by_group(axis, table[index], labels, colours, letters)
        axis.set_ylabel(NAMES[index][2])
        note = f"adjusted {p(result.adjusted)}" if result.state == compare.TESTED else "not tested"
        axis.set_title(note, fontsize=8.5, loc="left")
    figure.tight_layout()
    files = c.save_figure(figure, stem)
    plt.close(figure)
    return files


def number(index, value):
    text = f"{100 * value:.1f}%" if index == COVERAGE else f"{value:.{DIGITS[index]}f}"
    # A difference too small to show must not come out as "-0.0": that reads as a difference the wrong way
    return text.lstrip("-") if float(text.rstrip("%")) == 0 else text


def means_in_words(index, table):
    """Group means, highest first; of many groups the three highest and lowest."""
    zh = [f"{quoted(row.group)} {number(index, row.mean)}" for row in table.itertuples()]
    en = [f"{quoted(row.group, zh=False)} {number(index, row.mean)}" for row in table.itertuples()]
    if len(zh) <= 6:
        return f"各组平均：{'、'.join(zh)}", f"means: {', '.join(en)}"
    return (
        f"{len(zh)} 个组里平均最高的是 {'、'.join(zh[:3])}，最低的是 {'、'.join(zh[-3:])}",
        f"of {len(en)} groups the highest means are {', '.join(en[:3])}, the lowest {', '.join(en[-3:])}",
    )


def pairs_in_words(index, result, values):
    apart = result.pairs[result.pairs["p_adjusted"] < 0.05]
    apart = apart.reindex(apart["difference"].abs().sort_values(ascending=False, kind="stable").index)
    values["pairs_different"], values["pairs_tested"] = len(apart), int(result.pairs["p"].notna().sum())
    if not len(apart):
        return (
            "但两两比较时没有哪一对单独达到显著，只能说各组不全相同，说不出是哪几组。",
            " No single pair reaches significance: the groups are not all equal, but which differ stays open.",
        )
    listed_zh, listed_en = [], []
    for row in apart.head(4 if len(apart) <= 4 else 1).itertuples():
        high, low = (row.group_a, row.group_b) if row.difference > 0 else (row.group_b, row.group_a)
        gap = number(index, abs(row.difference))
        listed_zh.append(f"{quoted(high)} 比 {quoted(low)} 高 {gap}")
        listed_en.append(f"{quoted(high, zh=False)} is {gap} above {quoted(low, zh=False)}")
        values[f"pair_{len(listed_zh)}"] = [high, low, abs(row.difference), row.p_adjusted]
    inside = "（差值已扣除区组的影响）" if result.test == compare.WITH_BLOCKS else ""
    inside_en = " (differences are net of blocks)" if inside else ""
    total = len(result.pairs)
    if len(apart) == total:
        head, head_en = "每两组之间都有差异", "Every two groups differ"
    else:
        head, head_en = f"{total} 对里有 {len(apart)} 对有差异", f"{len(apart)} of {total} pairs differ"
    if len(apart) <= 4:
        return (
            f"两两比较，{head}：{'，'.join(listed_zh)}{inside}。",
            f" {head_en}: {', '.join(listed_en)}{inside_en}.",
        )
    return (
        f"两两比较，{head}，相差最大的是 {listed_zh[0]}{inside}；其余见 pairs.tsv。",
        f" {head_en}; the largest gap: {listed_en[0]}{inside_en}; see pairs.tsv for the others.",
    )


def finding(index, result):
    """One sentence per index; every number in it comes from the tables."""
    zh, en, _ = NAMES[index]
    table = result.groups[result.groups["tested"]].sort_values("mean", ascending=False, kind="stable")
    means_zh, means_en = means_in_words(index, table)
    values = {"index": index, "p_adjusted": result.adjusted, **dict(zip(table["group"], table["mean"]))}
    different = result.adjusted < 0.05
    if len(table) == 2:
        row = result.pairs.iloc[0]
        turned = row["difference"] < 0
        low, high = sorted(
            [row["ci_low"], row["ci_high"]] if not turned else [-row["ci_high"], -row["ci_low"]]
        )
        gap = abs(row["difference"])
        values |= {"difference": gap, "ci_low": low, "ci_high": high}
        top = row["group_b"] if turned else row["group_a"]
        net = "扣除区组的影响后，" if result.test == compare.WITH_BLOCKS else ""
        net_en = "net of blocks " if net else ""
        gap_zh = (
            f"{net}{quoted(top)} 高 {number(index, gap)}，"
            f"95% 置信区间 {number(index, low)} 到 {number(index, high)}"
        )
        gap_en = (
            f"{net_en}{quoted(top, zh=False)} is higher by {number(index, gap)} "
            f"(95% confidence interval {number(index, low)} to {number(index, high)})"
        )
        if different:
            text = (
                f"{zh}在两组之间有差异（校正后 {p(result.adjusted)}）。{means_zh}；{gap_zh}。",
                f"{en} differs between the groups (adjusted {p(result.adjusted)}); {means_en}; {gap_en}.",
            )
        elif result.p < 0.05:
            values["p"] = result.p
            text = (
                f"{zh}没有检出组间差异（校正后 {p(result.adjusted)}）。{means_zh}；{gap_zh}。单看这一项 "
                f"{p(result.p)}，但同时检验了好几个指数，校正后不显著，只能当线索。",
                f"{en}: no difference between the groups was detected (adjusted {p(result.adjusted)}); {means_en}; "
                f"{gap_en}. On its own {p(result.p)}, but several indices were tested together and it does not "
                "hold after adjustment; take it as a hint only.",
            )
        else:
            text = (
                f"{zh}没有检出组间差异（校正后 {p(result.adjusted)}）。{means_zh}；{gap_zh}。"
                "这个区间里的差别都有可能，所以不能说两组相同。",
                f"{en}: no difference between the groups was detected (adjusted {p(result.adjusted)}); {means_en}; "
                f"{gap_en}. Any difference inside that interval is possible, so the groups are not shown to be "
                "equal.",
            )
        return {"text": both(*text), "values": values}
    if not different:
        fewest = int(table["n"].min())
        values["smallest_group"] = fewest
        return {
            "text": both(
                f"{zh}没有检出组间差异（校正后 {p(result.adjusted)}）；{means_zh}。最少的一组只有 {fewest} 个样品，"
                "小的差别查不出来，不能说各组相同。",
                f"{en}: no difference between groups was detected (adjusted {p(result.adjusted)}); {means_en}. "
                f"With as few as {fewest} samples in a group small differences stay hidden; this does not show "
                "that the groups are equal.",
            ),
            "values": values,
        }
    values["omega2"] = share = max(result.omega2, 0.0)
    pairs_zh, pairs_en = pairs_in_words(index, result, values)
    return {
        "text": both(
            f"{zh}在各组之间有差异（校正后 {p(result.adjusted)}，分组约解释 {100 * share:.0f}% 的变化）；{means_zh}。"
            f"{pairs_zh}",
            f"{en} differs between groups (adjusted {p(result.adjusted)}; the groups explain about "
            f"{100 * share:.0f}% of the variation); {means_en}.{pairs_en}",
        ),
        "values": values,
    }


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
    limits, state = list(data.notes), {}
    totals = data.abundance.sum()

    if counts:
        rare = not depth.singletons_removed(data.abundance.to_numpy())
        reads, shallow = depth.common_depth(totals, wanted, data.labels)
        kept = data.abundance.drop(columns=shallow)
        table, lowest = of_counts(kept, reads, draws, seed, rare)
        if not rare:
            state = dict.fromkeys((CHAO1, COVERAGE, SAME_COVERAGE), NO_SINGLETONS)
        curve = curves(data.abundance, reads)
        if not rare:
            curve["coverage"] = math.nan
    else:
        if wanted is not None:
            raise c.TableError("depth needs read counts, and this table holds fractions or normalised values")
        shallow, reads, kept, curve = [], None, data.abundance, None
        table = of_shares(kept)
        state = dict.fromkeys((RICHNESS, CHAO1, COVERAGE, SAME_COVERAGE), NO_COUNTS)

    labels = data.labels[kept.columns]
    block = None if data.block is None else data.block[kept.columns]
    results = {
        index: compare.compare(table[index], labels, block, permutations=permutations, seed=seed)
        for index in NAMES
        if index not in state
    }
    adjust(results)
    write_tables(out, data, table, labels, block, results, state, totals, reads, shallow)
    shown = [index for index in MAIN if index not in state]
    pictures = draw_indices(table, labels, results, shown, out / "diversity")
    figure_list = [{"file": pictures[1], "title": both("各组的多样性指数", "Diversity indices by group")}]
    table_list = [
        ("diversity.tsv", "每个样品的多样性指数", "Indices of every sample"),
        ("tests.tsv", "各指数的组间检验", "Tests between groups"),
        ("group_means.tsv", "各组的均值和标准差", "Mean and standard deviation per group"),
        ("pairs.tsv", "两两比较", "Pairs of groups"),
    ]
    if counts:
        c.write_table(out / "rarefaction.tsv", curve)
        lines = draw_curves(curve, data.labels, reads, out / "rarefaction")
        figure_list.append({"file": lines[1], "title": both("稀释曲线", "Rarefaction curves")})
        table_list.append(("rarefaction.tsv", "稀释曲线的数值", "Points of the rarefaction curves"))

    tested = [index for index in shown if results[index].state == compare.TESTED]
    findings = [finding(index, results[index]) for index in tested]
    if counts and tested:
        findings.append(sequencing(table, reads, rare, curve))
    limits += about_input(data, wanted, reads, shallow, state, totals, labels)
    limits += about_tests(columns["group"], results, tested, labels, block, table)
    limits += about_meaning(state, tested, labels)
    c.write_summary(
        out / "summary.json",
        module="alpha_diversity",
        state=c.COMPLETED if tested else c.NOT_APPLICABLE,
        question=both(
            "每个样品里有多少种微生物、分布是否均匀，各组之间有没有差别？测序测够了吗？",
            "How many taxa does a sample hold and how evenly, do the groups differ, and was sequencing deep "
            "enough?",
        ),
        method=method(counts, reads, results, draws),
        findings=findings,
        limits=limits,
        tables=[{"file": name, "title": both(zh, en)} for name, zh, en in table_list],
        figures=figure_list,
        settings=settings,
    )


def adjust(results):
    """The indices reported are one family. Richness at equal coverage is judged as if it stood in for richness."""
    for index in (*MAIN, SAME_COVERAGE):
        if index not in results:
            continue
        family = [index] + [i for i in MAIN if i in results and i != index]
        if index == SAME_COVERAGE:
            family.remove(RICHNESS)
        results[index].adjusted = float(c.adjust_pvalues([results[i].p for i in family])[0])


def write_tables(out, data, table, labels, block, results, state, totals, reads, shallow):
    x = data.abundance.to_numpy()
    counts = reads is not None
    whole = pd.DataFrame({"sample": data.abundance.columns, "group": data.labels.to_numpy()})
    if data.block is not None:
        whole["block"] = data.block.to_numpy()
    if counts:
        whole["reads"] = totals.to_numpy().astype(np.int64)
        whole["features_in_all_reads"] = (x > 0).sum(axis=0)
        whole["compared"] = ["too few reads" if name in shallow else "yes" for name in whole["sample"]]
    whole = whole.merge(table, how="left", left_on="sample", right_index=True)
    c.write_table(out / "diversity.tsv", whole.drop(columns=list(state)))

    rows, means, pairs = [], [], []
    for index, (_, name, _) in NAMES.items():
        if index in state:
            rows.append({"index": index, "state": c.NOT_APPLICABLE, "reason": state[index]})
            continue
        result = results[index]
        rows.append(
            {
                "index": index,
                "state": result.state,
                "reason": ""
                if index in MAIN
                else "check, not adjusted"
                if index == COVERAGE
                else "check of richness",
                "test": result.test,
                "F": result.f,
                "df1": result.df1,
                "df2": result.df2,
                "p": result.p,
                "p_adjusted": result.adjusted,
                "omega2": result.omega2,
                "permutation_p": result.permutation_p,
                "smallest_possible_permutation_p": result.smallest_permutation_p,
            }
        )
        means.append(result.groups.assign(letters=result.groups["group"].map(result.letters)))
        means[-1].insert(0, "index", index)
        pairs.append(result.pairs.copy())
        pairs[-1].insert(0, "index", index)
    c.write_table(out / "tests.tsv", pd.DataFrame(rows))
    c.write_table(out / "group_means.tsv", pd.concat(means, ignore_index=True))
    filled = [part for part in pairs if len(part)] or pairs[:1]
    c.write_table(out / "pairs.tsv", pd.concat(filled, ignore_index=True))


def sequencing(table, reads, rare, curve):
    """Was it deep enough? Coverage answers that; the end of a curve only suggests it."""
    ends = curve.groupby("sample", sort=False).last().loc[table.index]
    if not rare:
        return {
            "text": both(
                f"所有样品统一到 {reads:,} 条 reads 再比较。表里只出现一次的特征已被去掉，所以判断不了测序够不够。",
                f"All samples were compared at {reads:,} reads. Features seen once were removed from the table, so "
                "it cannot tell whether sequencing was deep enough.",
            ),
            "values": {"reads": reads},
        }
    worst = table[COVERAGE].idxmin()
    at, full = table[COVERAGE].min(), ends["coverage"].min()
    verdict = (
        ("测得比较够", "sequencing was deep enough for the main taxa")
        if at >= 0.95
        else ("还有一部分没测到", "part of the community was missed")
        if at >= 0.8
        else ("测得太浅，丰富度被明显低估", "sequencing was shallow and richness is clearly underestimated")
    )
    return {
        "text": both(
            f"所有样品统一到 {reads:,} 条 reads 再比较。这个深度下覆盖度最低的是 {worst}，{100 * at:.1f}%"
            f"（按全部 reads 算，最低 {100 * full:.1f}%）：{verdict[0]}。",
            f"All samples were compared at {reads:,} reads. Coverage there is lowest in {worst}, {100 * at:.1f}% "
            f"(lowest with all reads: {100 * full:.1f}%): {verdict[1]}.",
        ),
        "values": {"reads": reads, "sample": worst, "coverage": at, "coverage_all_reads": full},
    }


def method(counts, reads, results, draws):
    tests = sorted({result.test for result in results.values() if result.test})
    if counts:
        zh = (
            f"丰富度、Shannon（自然对数）和 Simpson（1−D）取每个样品随机抽 {reads:,} 条 reads 时的期望值"
            f"（精确公式），Chao1 取 {draws} 次随机抽样的平均；覆盖度按 Chao & Jost (2012)。"
        )
        en = (
            f"Richness, Shannon (natural logarithm) and Simpson (1 - D) are the expected values among {reads:,} "
            f"reads drawn from each sample (exact formulas); Chao1 is the mean of {draws} random draws; "
            "coverage follows Chao & Jost (2012). "
        )
    else:
        zh = "Shannon（自然对数）和 Simpson（1−D）直接由各样品的相对丰度计算。"
        en = "Shannon (natural logarithm) and Simpson (1 - D) come from the relative abundances as given. "
    if tests:
        zh += f"组间检验：{'、'.join(compare.TESTS_ZH[test] for test in tests)}；"
        zh += "各指数的 p 值一起用 Benjamini-Hochberg 校正，两两比较用 Holm 校正。"
        en += f"Groups were compared with {' and '.join(tests)}; p values were adjusted over the indices "
        en += "(Benjamini-Hochberg) and over the pairs of groups (Holm)."
    return both(zh, en.strip())


def about_input(data, wanted, reads, shallow, state, totals, labels):
    """What was wrong with the table, and what was done about it."""
    limits = []
    if RICHNESS in state:
        return [
            both(
                "输入不是 reads 数，丰富度、Chao1 和覆盖度不适用：测得越深看到的种类越多，没有 reads 数就没法"
                "扣除这个影响。Shannon 和 Simpson 也可能受测序深度影响，这里检查不了。要做的话请提供原始计数表。",
                "The input is not read counts, so richness, Chao1 and coverage do not apply: deeper sequencing "
                "shows more taxa, and without counts that cannot be taken out. Shannon and Simpson may depend on "
                "depth too, which cannot be checked here. Provide the table of raw counts.",
            )
        ]
    if CHAO1 in state:
        limits.append(
            both(
                "表里几乎没有只出现一次的特征（DADA2 等流程会去掉它们）。Chao1 和覆盖度靠这些特征估计，所以"
                "不适用；稀释曲线也会显得比实际更平，不能用来证明测够了。",
                "The table has hardly any feature seen once (DADA2 and other pipelines remove them). Chao1 and "
                "coverage rest on those, so they do not apply; the rarefaction curves look flatter than they are "
                "and cannot show that sequencing was deep enough.",
            )
        )
    if shallow:
        reason = "你设定的深度" if wanted else "同组中位数的十分之一"
        reason_en = "the depth you set" if wanted else "a tenth of the median of their group"
        listed = [f"{quoted(name)}（{int(totals[name]):,}）" for name in shallow]
        listed_en = [f"{quoted(name, zh=False)} ({int(totals[name]):,})" for name in shallow]
        limits.append(
            both(
                f"{len(shallow)} 个样品的 reads 太少，不到{reason}，没有参加比较：{some(listed)}。"
                "它们可能是建库失败，建议重测。",
                f"{len(shallow)} samples have fewer reads than {reason_en} and were not compared: "
                f"{some(listed_en, zh=False)}. Their libraries may have failed; consider sequencing them again.",
            )
        )
        gone = [name for name in dict.fromkeys(data.labels) if name not in set(labels)]
        if gone:
            limits.append(
                both(
                    f"去掉这些样品以后，{names(gone)} 组一个样品都不剩，没有参加比较。",
                    f"Without them no sample of {names(gone, zh=False)} is left; it was not compared.",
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
    if totals.nunique() == 1 and len(totals) > 2:
        limits.append(
            both(
                "每个样品的总数都一样，这张表像是已经稀释或标准化过。如果是标准化后取整的，这里的结果不可信，"
                "请换成原始计数表。",
                "Every sample has the same total: the table looks rarefied or normalised already. If it was "
                "normalised and rounded, these results are not reliable; use the raw counts.",
            )
        )
    return limits


def about_tests(group, results, tested, labels, block, table):
    """Which comparisons were not possible, and which verdicts not to lean on."""
    limits, sizes = [], labels.value_counts()
    small = c.groups_below(labels, compare.MINIMUM)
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
                f"独立样品少于 {compare.MINIMUM} 个的组不能做检验，只列出数值：{some(listed)}。至少要补到 "
                f"{compare.MINIMUM} 个，最好 5 个以上。",
                f"Groups with fewer than {compare.MINIMUM} independent samples are listed but not tested: "
                f"{some(listed_en, zh=False)}. They need at least {compare.MINIMUM}, better 5 or more.",
            )
        )
    constant = [index for index in results if results[index].state == compare.CONSTANT]
    if constant:
        limits.append(
            both(
                f"{some([NAMES[i][0] for i in constant])}在组内完全没有变化，没法判断组间的差别是不是偶然，没有检验。",
                f"{some([NAMES[i][1] for i in constant], zh=False)}: no variation within groups to judge a "
                "difference by, not tested.",
            )
        )
    if not tested and not constant and len(sizes) - len(small) >= 2:
        limits.append(
            both(
                "扣除区组的影响后，剩下的样品不够估计误差，没有做检验。需要更多区组，或每个区组里有更多组的样品。",
                "Once blocks are accounted for, too few samples are left to estimate the error; nothing was tested. "
                "It takes more blocks, or blocks that hold samples of more groups.",
            )
        )
    limits += single_samples(results, tested, labels, block, table)
    for index in tested:
        zh, en, _ = NAMES[index]
        result = results[index]
        if result.adjusted < 0.05 <= result.permutation_p and result.smallest_permutation_p < 0.05:
            limits.append(
                both(
                    f"{zh}的差异没有得到置换检验的支持（{p(result.permutation_p)}）：它可能靠个别样品撑着，要小心。",
                    f"The permutation test does not support the difference in {en} ({p(result.permutation_p)}); "
                    "it may rest on single samples.",
                )
            )
        # The other way round is just as much a disagreement: saying nothing would hide it
        elif result.permutation_p < 0.05 <= result.adjusted:
            limits.append(
                both(
                    f"{zh}这里写的是“没有检出差异”，但同样的数据做置换检验得到 {p(result.permutation_p)}，"
                    "两个检验不一致。各组波动相差很大时置换检验偏松，所以这里以前者为准；"
                    "请看图里每个样品的点，别把“没有检出”当成“没有差别”。",
                    f"{en}: no difference was detected, yet a permutation test of the same data gives "
                    f"{p(result.permutation_p)}. The permutation test is liberal when the groups vary by "
                    "different amounts, so the first is reported; look at the samples in the figure.",
                )
            )
    uneven = {i: results[i].spread_ratio for i in tested if results[i].unequal_spread}
    if uneven:
        most = max(uneven.values())
        limits.append(
            both(
                f"{some([NAMES[i][0] for i in uneven])}在有的组里波动大得多（标准差最多相差 {most:.0f} 倍），"
                "平均值不能代表那样的组，请看图里每个样品的点。",
                f"{some([NAMES[i][1] for i in uneven], zh=False)}: some groups vary far more than others (standard "
                f"deviations differ up to {most:.0f}-fold); their means say little, look at the single points.",
            )
        )
    one, other = results.get(RICHNESS), results.get(SAME_COVERAGE)
    if one and other and one.state == other.state == compare.TESTED:
        if (one.adjusted < 0.05) != (other.adjusted < 0.05):
            limits.append(
                both(
                    f"丰富度的结论和标准化的办法有关：统一 reads 数时校正后 {p(one.adjusted)}，统一覆盖度时校正后 "
                    f"{p(other.adjusted)}。写论文时两个都要报。",
                    f"The verdict on richness depends on the standardisation: adjusted {p(one.adjusted)} at equal "
                    f"reads, {p(other.adjusted)} at equal coverage. Report both.",
                )
            )
    return limits


def single_samples(results, tested, labels, block, table):
    """Samples unlike the rest of their group, and what the tests would say without them."""
    odd = {}
    for index in tested:
        for name in compare.outliers(table[index], labels, block):
            odd.setdefault(name, []).append(index)
    if not odd:
        return []
    kept = [name for name in table.index if name not in odd]
    again = {
        index: compare.compare(
            table[index][kept], labels[kept], None if block is None else block[kept], permutations=0
        )
        for index in tested
    }
    adjust(again)
    listed = [f"{quoted(name)}（{some([NAMES[i][0] for i in indices])}）" for name, indices in odd.items()]
    listed_en = [
        f"{quoted(name, zh=False)} ({some([NAMES[i][1] for i in indices], zh=False)})"
        for name, indices in odd.items()
    ]
    fresh = {i: again[i].adjusted for i in tested if again[i].state == compare.TESTED}
    it = "它" if len(odd) == 1 else "它们"
    turned = [i for i in fresh if (fresh[i] < 0.05) != (results[i].adjusted < 0.05)]
    if len(fresh) < len(tested):
        zh, en = f"去掉{it}以后剩下的样品不够检验。", "Without them too few samples are left to test."
    elif turned:
        parts = [f"{NAMES[i][0]}校正后 {p(fresh[i])}（现在 {p(results[i].adjusted)}）" for i in turned]
        parts_en = [f"{NAMES[i][1]} adjusted {p(fresh[i])} (now {p(results[i].adjusted)})" for i in turned]
        zh = f"不算{it}，结论会变：{'，'.join(parts)}。"
        en = f"Without them conclusions change: {', '.join(parts_en)}."
    else:
        zh, en = f"不算{it}，结论不变。", "Without them the conclusions stay the same."
    return [
        both(
            f"{some(listed)}和同组其他样品差得很远。{zh}请先查取样、建库和标签有没有出错；没有正当理由不要删。",
            f"Samples far from the rest of their group: {some(listed_en, zh=False)}. {en} Check sampling, library and "
            "labels first; do not remove a sample without a reason.",
        )
    ]


def about_meaning(state, tested, labels):
    limits = []
    if RICHNESS not in state:
        chao, chao_en = (
            ("，Chao1 也只是总数的下限", " and Chao1 is a lower bound") if CHAO1 not in state else ("", "")
        )
        limits.append(
            both(
                f"丰富度只数得到测到的特征{chao}，不是土壤里真实的物种数。",
                f"Richness counts only what was seen{chao_en}; the true number of species in the soil is higher.",
            )
        )
    if tested:
        limits.append(
            both(
                "组间有差异不等于差异是分组因素造成的，除非处理是随机分配的。",
                "A difference between groups is not necessarily caused by what defines them, unless treatments "
                "were assigned at random.",
            )
        )
    hidden = figures.missing_letters([*labels.unique()])
    if hidden:
        limits.append(
            both(
                f"没有能显示这些组名的字体，图里会是方框：{names(hidden)}。重跑一次 bash setup.sh 会装上中文字体。",
                f"No installed font can draw these group names, the figures show boxes: {names(hidden, zh=False)}. "
                "Running bash setup.sh again installs one for Chinese.",
            )
        )
    return limits


if __name__ == "__main__":
    try:
        main()
    except c.TableError as error:
        raise SystemExit(f"alpha_diversity: {error}") from None
