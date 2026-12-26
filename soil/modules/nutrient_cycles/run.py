"""Genes of the carbon, nitrogen, phosphorus and sulfur cycles: step by step, compared between groups."""

import sys
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE)]
import community as c  # noqa: E402
import steps as s  # noqa: E402

QUESTION = {
    "zh": "碳、氮、磷、硫循环的各个步骤，基因有多少，各组一样吗？",
    "en": "How abundant are the genes of each nutrient cycling step, and do groups differ?",
}
CYCLES = {"C": "Carbon", "N": "Nitrogen", "P": "Phosphorus", "S": "Sulfur"}
UNITS = {
    "copies per genome": ("平均每个基因组几份", "Copies per genome"),
    "per million": ("每百万份有 KO 注释的基因里几份", "Per million annotated genes"),
    "as given": ("原表的单位", "As given"),
}
# Compounds of each panel, and per step: from, to, bend of the arrow, where the label goes (0 to 1), shift
NODES = {
    "N": {
        "N$_2$": (0.5, 0.95),
        "NH$_4^+$": (0.08, 0.5),
        "NH$_2$OH": (0.22, 0.06),
        "NO$_2^-$": (0.6, 0.06),
        "NO$_3^-$": (0.95, 0.06),
        "NO": (0.92, 0.5),
        "N$_2$O": (0.85, 0.8),
        "Urea": (0.06, 0.92),
    },
    "C": {
        "CO$_2$": (0.5, 0.95),
        "Biomass": (0.5, 0.42),
        "CH$_4$": (0.05, 0.5),
        "CH$_3$OH": (0.05, 0.05),
        "CO": (0.95, 0.95),
        "Polymers": (0.5, 0.04),
        "Sugars": (0.95, 0.42),
    },
    "P": {
        "Organic P": (0.1, 0.95),
        "Phytate": (0.5, 0.95),
        "Phosphonate": (0.92, 0.95),
        "PO$_4^{3-}$": (0.5, 0.5),
        "Mineral P": (0.05, 0.5),
        "Cell P": (0.5, 0.05),
        "Polyphosphate": (0.95, 0.05),
    },
    "S": {
        "SO$_4^{2-}$": (0.5, 0.95),
        "APS": (0.5, 0.65),
        "SO$_3^{2-}$": (0.5, 0.33),
        "S$^{2-}$": (0.5, 0.03),
        "S$^0$": (0.95, 0.03),
        "S$_2$O$_3^{2-}$": (0.95, 0.65),
        "Organic S": (0.04, 0.33),
    },
}
ARROWS = [
    ("N", "nitrogen_fixation", "N$_2$", "NH$_4^+$", 0.0),
    ("N", "urea_hydrolysis", "Urea", "NH$_4^+$", 0.0),
    ("N", "ammonia_or_methane_oxidation", "NH$_4^+$", "NH$_2$OH", 0.0),
    ("N", "hydroxylamine_oxidation", "NH$_2$OH", "NO$_2^-$", 0.0),
    ("N", "nitrate_reduction", "NO$_3^-$", "NO$_2^-$", 0.5),
    ("N", "assimilatory_nitrate_reduction", "NO$_3^-$", "NO$_2^-$", -0.45),
    ("N", "nitrite_reduction_to_NO", "NO$_2^-$", "NO", 0.0),
    ("N", "nitric_oxide_reduction", "NO", "N$_2$O", 0.0),
    ("N", "nitrous_oxide_reduction", "N$_2$O", "N$_2$", 0.0),
    ("N", "nitrite_ammonification", "NO$_2^-$", "NH$_4^+$", 0.3),
    ("N", "assimilatory_nitrite_reduction", "NO$_2^-$", "NH$_4^+$", -0.12),
    ("N", "anammox", "NO$_2^-$", "N$_2$", 0.0),
    ("C", "calvin_cycle", "CO$_2$", "Biomass", 0.75),
    ("C", "reductive_TCA", "CO$_2$", "Biomass", 0.25),
    ("C", "hydroxybutyrate_cycle", "CO$_2$", "Biomass", -0.25),
    ("C", "acetyl_CoA_pathway", "CO$_2$", "Biomass", -0.75),
    ("C", "methanogenesis", "CO$_2$", "CH$_4$", 0.4),
    ("C", "ammonia_or_methane_oxidation", "CH$_4$", "CH$_3$OH", 0.4),
    ("C", "soluble_methane_monooxygenase", "CH$_4$", "CH$_3$OH", -0.4),
    ("C", "methanol_oxidation", "CH$_3$OH", "Biomass", 0.0),
    ("C", "CO_oxidation", "CO", "CO$_2$", 0.0),
    ("C", "cellulose_degradation", "Polymers", "Sugars", 0.6),
    ("C", "xylan_degradation", "Polymers", "Sugars", 0.2),
    ("C", "chitin_degradation", "Polymers", "Sugars", -0.2),
    ("C", "starch_degradation", "Polymers", "Sugars", -0.6),
    ("P", "alkaline_phosphatase", "Organic P", "PO$_4^{3-}$", 0.3),
    ("P", "acid_phosphatase", "Organic P", "PO$_4^{3-}$", -0.2),
    ("P", "phytase", "Phytate", "PO$_4^{3-}$", 0.0),
    ("P", "CP_lyase", "Phosphonate", "PO$_4^{3-}$", 0.2),
    ("P", "phosphonatase", "Phosphonate", "PO$_4^{3-}$", -0.3),
    ("P", "mineral_P_solubilisation", "Mineral P", "PO$_4^{3-}$", 0.0),
    ("P", "high_affinity_P_uptake", "PO$_4^{3-}$", "Cell P", 0.4),
    ("P", "low_affinity_P_uptake", "PO$_4^{3-}$", "Cell P", -0.4),
    ("P", "polyphosphate_synthesis", "Cell P", "Polyphosphate", 0.35),
    ("P", "polyphosphate_degradation", "Polyphosphate", "Cell P", 0.35),
    ("S", "sulfate_activation", "SO$_4^{2-}$", "APS", 0.0),
    ("S", "assimilatory_sulfate_reduction", "APS", "SO$_3^{2-}$", 0.5),
    ("S", "dissimilatory_sulfate_reduction", "APS", "SO$_3^{2-}$", -0.5),
    ("S", "assimilatory_sulfite_reduction", "SO$_3^{2-}$", "S$^{2-}$", 0.5),
    ("S", "dissimilatory_sulfite_reduction", "SO$_3^{2-}$", "S$^{2-}$", -0.5),
    ("S", "sulfide_oxidation", "S$^{2-}$", "S$^0$", 0.0),
    ("S", "thiosulfate_oxidation", "S$_2$O$_3^{2-}$", "SO$_4^{2-}$", 0.2),
    ("S", "organic_S_mineralisation", "Organic S", "SO$_3^{2-}$", 0.0),
]


def text(zh, en):
    return {"zh": zh, "en": en}


def one_sample_carries(by_step, times=10.0):
    """(step, sample, how many times) where one sample stands so far above the rest that the mean is its own.

    Steps are ranked by their mean over samples, and a single wild value can put one at the top of its
    cycle; naming it is the difference between a finding and an artefact.
    """
    found = []
    for name, row in by_step.iterrows():
        values = row.dropna().astype(float)
        if len(values) < 4 or not values.max() > 0:
            continue
        top = values.idxmax()
        middle = values.drop(index=top).median()
        if middle > 0 and values[top] >= times * middle and values.mean() >= 3 * values.median():
            found.append((name, top, values[top] / middle))
    return found


def merge_repeats(values, labels, blocks):
    """Samples of one group in one block are repeats: their mean is one unit."""
    keys = np.array([f"{g}|{b}" for g, b in zip(labels, blocks)])
    order = list(dict.fromkeys(keys))
    if len(order) == len(keys):
        return values, labels.to_numpy(), blocks.to_numpy(), 0
    merged = values.T.groupby(keys).mean().T[order]
    first = [int(np.flatnonzero(keys == k)[0]) for k in order]
    repeats = sum((keys == k).sum() > 1 for k in order)
    return merged, labels.to_numpy()[first], blocks.to_numpy()[first], repeats


def compare(values, labels, blocks, names):
    """Every step between every two groups; a step seen in too few samples is listed but not tested."""
    rows = []
    for a, b in combinations(names, 2):
        both = (labels == a) | (labels == b)
        part, first = values.loc[:, both], labels[both] == a
        for step, row in part.iterrows():
            x, y = row[first].to_numpy(), row[~first].to_numpy()
            whole, seen = np.isfinite(row).all(), int((row > 0).sum())
            reason = "" if whole else "no whole enzyme"
            if whole and seen < max(3, len(row) / 2):
                reason = "seen in fewer than half of the samples"
            ratio, low, high, p = s.difference(row, first, blocks[both]) if not reason else [np.nan] * 4
            if not reason and not np.isfinite(p):
                reason = "too few samples or blocks"
            rows.append(
                {
                    "step": step,
                    "group_1": a,
                    "group_2": b,
                    "mean_1": x.mean(),
                    "mean_2": y.mean(),
                    "log2_ratio": ratio,
                    "low": low,
                    "high": high,
                    "cliffs_delta": s.cliffs_delta(y, x) if whole else np.nan,
                    "samples_detected": seen,
                    "p": p,
                    "not_tested": reason,
                }
            )
    frame = pd.DataFrame(rows)
    frame.insert(len(frame.columns) - 1, "q", c.adjust_pvalues(frame["p"]))
    return frame


def draw_cycles(steps, evidence, values, comparison, unit, stem):
    """The four cycles; with two groups colour is their ratio, otherwise the mean abundance."""
    two = comparison is not None and len(comparison.groupby(["group_1", "group_2"])) == 1
    means = values.mean(axis=1)
    if two:
        rows = comparison.set_index("step")
        level = rows["log2_ratio"]
        limit = max(1.0, float(np.ceil(level.abs().max()))) if level.notna().any() else 1.0
        scale = plt.Normalize(-min(limit, 4), min(limit, 4))
        colours = matplotlib.colors.LinearSegmentedColormap.from_list(
            "two", ["#0072B2", "#8FBBD9", "#BFBFBF", "#EBA678", "#D55E00"]
        )
    else:
        level = np.log10(means.where(means > 0))
        low, high = (level.min(), level.max()) if level.notna().any() else (0, 1)
        scale, colours = plt.Normalize(low, max(high, low + 0.1)), plt.get_cmap("viridis_r")
    top = means.max() if (means > 0).any() else 1
    figure, axes = plt.subplots(2, 2, figsize=(11, 9.4))
    figure.subplots_adjust(hspace=0.22, wspace=0.12, bottom=0.13)
    for axis, key in zip(axes.flat, NODES):
        axis.set(xlim=(-0.08, 1.08), ylim=(-0.08, 1.05))
        axis.axis("off")
        axis.set_title(CYCLES[key], fontsize=12, fontweight="bold", loc="left")
        for name, (x, y) in NODES[key].items():
            axis.text(
                x,
                y,
                name,
                ha="center",
                va="center",
                fontsize=10,
                zorder=4,
                bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": "0.4"},
            )
    for key, step, start, end, bend in ARROWS:
        axis = axes.flat[list(NODES).index(key)]
        (x0, y0), (x1, y1) = NODES[key][start], NODES[key][end]
        state = evidence.loc[step, "evidence"]
        value = level.get(step, np.nan)
        style = {"complete": "-", "incomplete": "--", "not detected": ":"}[state]
        colour = (
            colours(scale(np.clip(value, scale.vmin, scale.vmax)))
            if state == "complete" and np.isfinite(value)
            else "0.72"
        )
        width = 1.2 + 3.3 * np.sqrt(means[step] / top) if state == "complete" else 1.2
        axis.add_patch(
            FancyArrowPatch(
                (x0, y0),
                (x1, y1),
                connectionstyle=f"arc3,rad={bend}",
                arrowstyle="-|>",
                mutation_scale=13,
                shrinkA=14,
                shrinkB=14,
                lw=width,
                ls=style,
                color=colour,
                zorder=2,
            )
        )
        star = ""
        if two and np.isfinite(rows.loc[step, "q"]) and rows.loc[step, "q"] <= 0.05:
            star = " *"
        # Middle of the quadratic curve that arc3 draws
        x = (x0 + x1) / 2 + bend * (y1 - y0) / 2
        y = (y0 + y1) / 2 - bend * (x1 - x0) / 2
        axis.text(
            x,
            y,
            steps.loc[step, "genes"].replace(" / ", "/\n").replace(", ", ",\n") + star,
            fontsize=7.5,
            style="italic",
            ha="center",
            va="center",
            linespacing=0.95,
            color="black" if state == "complete" else "0.45",
            zorder=3,
            bbox={"boxstyle": "round,pad=0.12", "fc": "white", "ec": "none", "alpha": 0.85},
        )
    place = figure.add_axes([0.14, 0.075, 0.3, 0.014])
    bar = figure.colorbar(plt.cm.ScalarMappable(scale, colours), cax=place, orientation="horizontal")
    if two:
        a, b = comparison.iloc[0][["group_1", "group_2"]]
        bar.set_label(f"log2 ratio ({b} / {a}); * adjusted p ≤ 0.05", fontsize=9)
    else:
        bar.set_label(f"Mean of all samples, log10 ({UNITS[unit][1].lower()})", fontsize=9)
    lines = [
        Line2D([], [], color="0.4", lw=3, label="Whole enzyme found (width: abundance)"),
        Line2D([], [], color="0.72", lw=1.2, ls="--", label="Only some subunits found"),
        Line2D([], [], color="0.72", lw=1.2, ls=":", label="Not detected"),
    ]
    figure.legend(handles=lines, loc="lower left", bbox_to_anchor=(0.52, 0.03), frameon=False, fontsize=9)
    names = c.save_figure(figure, stem)
    plt.close(figure)
    return names[1]


def draw_heatmap(steps, values, labels, stem):
    """Every measured step in every sample, relative to the mean of the step."""
    shown = values[(values > 0).sum(axis=1) > 0]
    ratio = shown.div(shown.mean(axis=1), axis=0)
    order = np.argsort([list(dict.fromkeys(labels)).index(g) for g in labels], kind="stable")
    data = np.log2(ratio.where(ratio > 0)).iloc[:, order]
    figure, axis = plt.subplots(figsize=(3.6 + 0.24 * data.shape[1], 1 + 0.2 * len(data)))
    colours = plt.get_cmap("PuOr_r").copy()
    colours.set_bad("0.85")
    image = axis.imshow(np.ma.masked_invalid(data.to_numpy()), cmap=colours, vmin=-2, vmax=2, aspect="auto")
    axis.set_yticks(
        range(len(data)),
        [f"{steps.loc[k, 'name_en']}  [{steps.loc[k, 'cycle']}]" for k in data.index],
        fontsize=7,
    )
    axis.set_xticks(range(data.shape[1]), data.columns, rotation=90, fontsize=7)
    sorted_labels = np.asarray(labels)[order]
    for name in dict.fromkeys(sorted_labels):
        rows = np.flatnonzero(sorted_labels == name)
        if rows[0]:
            axis.axvline(rows[0] - 0.5, color="black", lw=1)
        axis.text(rows.mean(), -0.8, name, ha="center", va="bottom", fontsize=8)
    bar = figure.colorbar(image, ax=axis, shrink=0.4, pad=0.02, extend="both")
    bar.set_label("log2 (sample / mean of step); grey: not detected", fontsize=7)
    bar.ax.tick_params(labelsize=7)
    names = c.save_figure(figure, stem)
    plt.close(figure)
    return names[1]


def main():
    inputs, settings, out = c.start(__file__)
    table = c.read_abundance(inputs["ko"])
    groups = c.read_groups(inputs["groups"], table.columns)
    if not isinstance(settings["min_samples"], int) or settings["min_samples"] < 3:
        raise c.TableError("min_samples must be a whole number of at least 3")
    kos, total, without = s.by_ko(table)
    if (total == 0).any():
        raise c.TableError(f"samples without any KO: {', '.join(total.index[total == 0])}")
    steps = s.read_steps()
    values, unit = s.normalise(kos, total)
    method = text(
        "先把每个样品换算到可比的单位（能找到单拷贝核糖体蛋白基因时，换算成平均每个基因组几份），再按步骤合计：一种酶的几个亚基取平均，"
        "几种可以互相替代的酶相加。组间在 log2 值上比较：同一区组里有两组时先扣除区组平均值（相当于配对 t 检验），否则用 Welch t 检验；p 值做 Benjamini-Hochberg 校正。",
        "Abundances are scaled to copies per genome by single-copy ribosomal proteins when present; subunits are averaged and alternative enzymes added. "
        "Groups are compared on log2 values with block means removed (a paired t test), or by Welch's test without shared blocks, with Benjamini-Hochberg adjustment.",
    )

    def give_up(zh, en):
        c.write_summary(
            out / "summary.json",
            module="nutrient_cycles",
            question=QUESTION,
            method=method,
            findings=[],
            limits=[text(zh, en)],
            settings=settings,
            state=c.NOT_APPLICABLE,
        )

    if values is None:
        return give_up(
            f"表里只有 {len(kos)} 个 KO，又是没有标准化的计数，不知道每个样品一共测了多少，各样品之间没法比。"
            "请给完整的 KO 表（不要只挑循环相关的几行），或者先换算成 TPM 一类的数值。",
            f"Only {len(kos)} KOs, given as raw counts: without the whole table, samples cannot be compared.",
        )
    by_step, evidence, details = s.step_values(steps, values)
    if by_step.isna().all().all():
        return give_up(
            "表里没有找到碳氮磷硫循环的任何一种完整的酶。请检查第一列是不是 KEGG 的 K 编号，以及表是否完整。",
            "No whole enzyme of the cycles was found in the table.",
        )
    measured = steps.loc[by_step.index, ["step", "cycle", "name_zh", "genes"]]
    c.write_table(out / "steps.tsv", pd.concat([measured, by_step.round(9)], axis=1))
    c.write_table(out / "evidence.tsv", evidence.round(6))
    details[list(values.columns)] = details[list(values.columns)].round(9)
    c.write_table(out / "subunits.tsv", details)

    limits, findings = [], []
    column = settings["group"]
    labels = c.group_labels(groups, column) if column else pd.Series("all samples", index=table.columns)
    blocks = (
        c.group_labels(groups, settings["block"])
        if settings["block"]
        else pd.Series(table.columns, table.columns)
    )
    units, unit_labels, unit_blocks, repeats = merge_repeats(by_step, labels, blocks)
    if repeats:
        limits.append(
            text(
                f"有 {repeats} 组重复样品（同一区组同一组）先取了平均，按 {units.shape[1]} 个独立样品比较。",
                f"Repeats were averaged; {units.shape[1]} independent samples were compared.",
            )
        )
    sizes = pd.Series(unit_labels).value_counts()
    names = [g for g in dict.fromkeys(unit_labels) if sizes[g] >= settings["min_samples"]]
    small = [g for g in dict.fromkeys(unit_labels) if g not in names]
    comparison = None
    short = {k: v.split("（")[0] for k, v in steps["name_zh"].items()}
    if column and len(names) > 1:
        comparison = compare(units, unit_labels, unit_blocks, names)
        c.write_table(out / "comparison.tsv", comparison.round(9))
        tested = comparison["q"].notna()
        for (a, b), part in comparison.groupby(["group_1", "group_2"], sort=False):
            known = part[part["q"].notna()]
            if known.empty:
                limits.append(
                    text(
                        f"{a} 和 {b} 没有检验：独立样品或区组太少，再大的差别也达不到显著。",
                        f"{a} and {b} have too few samples or blocks to test.",
                    )
                )
                continue
            clear = known[known["q"] <= 0.05]
            up, down = clear[clear["log2_ratio"] > 0], clear[clear["log2_ratio"] < 0]

            def listed(rows):
                rows = rows.sort_values("q", kind="stable")
                items = [
                    f"{short[r['step']]}（{2 ** abs(r['log2_ratio']):.1f} 倍）" for _, r in rows.iterrows()
                ]
                return "、".join(items)

            if len(clear):
                zh = f"检验了 {len(known)} 个步骤，{a} 和 {b} 有 {len(clear)} 个的基因丰度差别显著。"
                zh += f"{b} 更多的：{listed(up)}。" if len(up) else ""
                zh += f"{a} 更多的：{listed(down)}。" if len(down) else ""
                en = f"{len(clear)} of {len(known)} steps differ: {len(up)} higher in {b}, {len(down)} higher in {a}."
            else:
                zh = f"检验了 {len(known)} 个步骤，{a} 和 {b} 之间没有检出显著差别；样品少时，这不能证明两组一样。"
                en = f"No significant difference in {len(known)} steps between {a} and {b}."
            findings.append(
                {
                    "text": text(zh, en),
                    "values": {
                        "group_1": a,
                        "group_2": b,
                        "tested": len(known),
                        "significant": len(clear),
                        "steps": [
                            {k: r[k] for k in ("step", "mean_1", "mean_2", "log2_ratio", "low", "high", "q")}
                            for _, r in clear.iterrows()
                        ],
                    },
                }
            )
        skipped = comparison[
            ~tested & (comparison["not_tested"] == "seen in fewer than half of the samples")
        ]["step"].unique()
        if len(skipped):
            limits.append(
                text(
                    f"出现的样品太少、没有检验的步骤：{'、'.join(short[k] for k in skipped)}。没有检验不等于没有差别。",
                    f"Steps seen in too few samples to test: {', '.join(skipped)}.",
                )
            )
    if small and column:
        limits.append(
            text(
                f"独立样品不到 {settings['min_samples']} 个、没有参加比较的组：{'、'.join(f'{g}（{sizes[g]} 个）' for g in small)}。",
                f"Groups with too few samples to compare: {', '.join(small)}.",
            )
        )
    means = by_step.mean(axis=1).dropna().sort_values(ascending=False, kind="stable")
    carried = one_sample_carries(by_step.loc[means.index])
    if carried:
        listed = "、".join(
            f"{short[k]}（{sample}，是其余样品中位数的 {times:,.0f} 倍）" for k, sample, times in carried
        )
        limits.append(
            text(
                f"这些步骤的丰度几乎全来自一个样品：{listed}。下面按所有样品的平均值排名，"
                "所以它们会排得很靠前；请先看 steps.tsv 里每个样品的数字，并查一查那个样品是不是建库或注释出了问题。",
                "The abundance of these steps comes almost entirely from one sample, which the mean used for "
                f"the ranking does not show: {listed}.",
            )
        )
    zh_unit, en_unit = UNITS[unit]
    for key, zh_name in (("N", "氮"), ("C", "碳"), ("P", "磷"), ("S", "硫")):
        own = [k for k in means.index if key in steps.loc[k, "cycle"].split(";") and means[k] > 0]
        whole = [k for k in evidence.index if key in evidence.loc[k, "cycle"].split(";")]
        if not own:
            findings.append(
                {
                    "text": text(
                        f"{zh_name}循环：{len(whole)} 个步骤都没有测到完整的酶。",
                        f"{CYCLES[key]}: no whole enzyme found.",
                    ),
                    "values": {"cycle": key, "found": 0},
                }
            )
            continue
        top = "、".join(f"{short[k]}（{means[k]:.3g}）" for k in own[:3])
        findings.append(
            {
                "text": text(
                    f"{zh_name}循环：{len(whole)} 个步骤里测到 {len(own)} 个，基因最多的是 {top}；单位是{zh_unit}，所有样品平均。",
                    f"{CYCLES[key]}: {len(own)} of {len(whole)} steps found; most abundant {', '.join(own[:3])} ({en_unit.lower()}).",
                ),
                "values": {
                    "cycle": key,
                    "steps": len(whole),
                    "found": len(own),
                    "top": {k: means[k] for k in own[:3]},
                },
            }
        )
    partial = evidence[evidence["evidence"] == "incomplete"]
    if len(partial):
        listed_partial = "、".join(
            f"{short[k]}（没测到 {r['missing_subunits']}）" for k, r in partial.iterrows()
        )
        findings.append(
            {
                "text": text(
                    f"只测到一部分亚基、没有算丰度的步骤：{listed_partial}。单个亚基常常来自相似的别的基因，不能说明有这一步。",
                    f"Steps with only some subunits, given no abundance: {', '.join(partial.index)}.",
                ),
                "values": {"incomplete": list(partial.index)},
            }
        )
    absent = evidence[evidence["evidence"] == "not detected"]
    if len(absent):
        limits.append(
            text(
                f"完全没测到的步骤：{'、'.join(short[k] for k in absent.index)}。可能是测序不够深，不能说土壤里没有。",
                f"Not detected: {', '.join(absent.index)}; deeper sequencing might find them.",
            )
        )
    uneven = evidence[evidence["largest_to_smallest_subunit"] > 5]
    if len(uneven):
        limits.append(
            text(
                f"同一种酶的亚基丰度相差 5 倍以上：{'、'.join(short[k] for k in uneven.index)}。多半是某个亚基混进了相似的基因，丰度看 subunits.tsv 里较低的那个更可靠。",
                f"Subunits differ more than five-fold for {', '.join(uneven.index)}; homologs are likely included.",
            )
        )
    limits[:0] = [
        text(
            "有基因不代表这一步正在发生。基因多少和实际速率常常对不上，要说过程强弱，需要测转录、酶活或速率。",
            "Genes show potential, not activity; rates need transcripts, enzyme assays or flux measurements.",
        ),
        text(
            "有几处靠 KO 编号分不开：氨氧化和甲烷氧化（amoABC/pmoABC）；硝酸盐还原和亚硝酸盐氧化（narGH/nxrAB）；"
            "硝酸盐还原这一步由反硝化和异化还原为铵共用；aprAB、dsrAB、sat、mcrABG 的反应可以倒过来进行。",
            "KO numbers cannot separate amo from pmo, or nar from nxr; nitrate reduction is shared by denitrification and DNRA; "
            "aprAB, dsrAB, sat and mcrABG also run in reverse.",
        ),
        text(
            "各步骤不要相加：同一个 KO 参与几步时，在每一步都全数计入。",
            "Steps must not be summed: a KO shared by several steps counts fully in each.",
        ),
    ]
    if unit == "copies per genome":
        limits.append(
            text(
                "“每个基因组几份”是用细菌和古菌的单拷贝基因换算的，真菌基因很多时会偏高；如果给的是没有按基因长度校正的计数，不同步骤之间不能比大小，但组间比较不受影响。",
                "Copies per genome refer to bacteria and archaea; without length correction, compare groups, not steps.",
            )
        )
    elif unit == "per million":
        limits.append(
            text(
                "表里找不到足够的单拷贝基因，只能换算成占全部 KO 的比例：别的基因变多，这里的比例就会跟着变小，不一定是这一步的基因真的少了。",
                "Too few single-copy genes: shares of all KOs are compositional.",
            )
        )
    else:
        limits.append(
            text(
                f"表里只有 {len(kos)} 个 KO，没法检查是否标准化过，直接用了原来的数值。如果各样品的测序量没有校正过，组间比较就不可信。",
                "The table is an excerpt and was used as given; if it was not normalised, comparisons are not valid.",
            )
        )
    if without:
        limits.append(
            text(
                f"有 {len(without)} 行没有 KEGG 编号，没有用到。",
                f"{len(without)} rows without a KEGG number were not used.",
            )
        )
    tables = [
        ("steps.tsv", "每一步在每个样品里的基因丰度", "Gene abundance of every step"),
        (
            "evidence.tsv",
            "每一步用了哪些 KO、缺哪些亚基、依据是什么",
            "KOs, missing subunits and basis of every step",
        ),
        ("subunits.tsv", "每个亚基在每个样品里的丰度", "Abundance of every subunit"),
    ]
    if comparison is not None:
        tables.insert(1, ("comparison.tsv", "组间比较", "Comparison of groups"))
    figures = [
        (
            draw_cycles(steps, evidence, units, comparison, unit, out / "cycles"),
            "循环示意图：箭头是步骤，斜体是基因；灰色虚线是亚基不全或没测到",
            "The four cycles; arrows are steps, dashed or dotted when incomplete or not detected",
        ),
        (
            draw_heatmap(steps, by_step, labels.to_numpy(), out / "heatmap"),
            "每个样品里各步骤相对平均值的高低",
            "Steps relative to their mean in every sample",
        ),
    ]
    c.write_summary(
        out / "summary.json",
        module="nutrient_cycles",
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
        raise SystemExit(f"nutrient_cycles: {error}") from None
