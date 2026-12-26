"""Antibiotic resistance genes: AMRFinderPlus or RGI, then drug classes and mechanisms compared between groups."""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE)]
import resistance as r  # noqa: E402

import community as c  # noqa: E402
from community import contrast, genes  # noqa: E402

QUESTION = {
    "zh": "抗生素抗性基因有多少，属于哪些药物类别和机制，各组一样吗？",
    "en": "How abundant are antibiotic resistance genes, by drug class and mechanism, and do groups differ?",
}
ALL, STRICT = "All resistance genes", "Without efflux and mutations"
CHINESE = {
    ALL: "全部抗性基因",
    STRICT: "去掉外排泵和点突变类之后",
    r.EFFLUX: "外排",
    r.INACTIVATION: "使药物失活",
    r.TARGET: "改变或保护药物靶点",
    r.UPTAKE: "减少药物进入",
    r.SEVERAL: "几种机制",
    r.UNCLEAR: "没有说明",
    "Beta-lactam": "β-内酰胺类",
    "Tetracycline": "四环素类",
    "Aminoglycoside": "氨基糖苷类",
    "MLS (macrolide, lincosamide, streptogramin)": "大环内酯-林可酰胺-链阳菌素类（MLS）",
    "Macrolide": "大环内酯类",
    "Lincosamide": "林可酰胺类",
    "Multidrug or efflux": "多药或外排",
    "Glycopeptide": "糖肽类",
    "Phenicol": "酰胺醇类",
    "Sulfonamide": "磺胺类",
    "Trimethoprim": "甲氧苄啶",
    "Diaminopyrimidine": "二氨基嘧啶类",
    "Quinolone": "喹诺酮类",
    "Fluoroquinolone": "氟喹诺酮类",
    "Rifamycin": "利福霉素类",
    "Fosfomycin": "磷霉素",
    "Colistin": "黏菌素",
    "Peptide": "肽类",
    "Bleomycin": "博来霉素",
}


def text(zh, en):
    return {"zh": zh, "en": en}


def draw_shares(table, labels, unit, stem):
    """Mean abundance of every mechanism in every group, stacked."""
    names = list(dict.fromkeys(labels))
    figure, axis = plt.subplots(figsize=(3.2 + 0.7 * len(names), 3))
    colours = dict(zip(r.MECHANISMS, ("#0072B2", "#009E73", "#D55E00", "#56B4E9", "#E69F00", "0.7")))
    below = np.zeros(len(names))
    for name in [m for m in r.MECHANISMS if m in table.index]:
        heights = np.array([table.loc[name, (labels == g).to_numpy()].mean() for g in names])
        axis.bar(range(len(names)), heights, bottom=below, width=0.6, color=colours[name], label=name)
        below += heights
    axis.set_xticks(range(len(names)), names, fontsize=8, rotation=30 if len(names) > 3 else 0)
    axis.set_ylabel(f"{unit}, mean", fontsize=8)
    axis.tick_params(axis="y", labelsize=7)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1))
    saved = c.save_figure(figure, stem)
    plt.close(figure)
    return saved[1]


def scale(abundance, groups, settings, ko):
    """(values, unit, limits) by the reads of every sample if given, otherwise as every gene table."""
    name = settings["total_reads"]
    if not name:
        return genes.normalise(abundance, ko)
    reads = c.numeric_variables(groups, [name])[name]
    if not (reads > 0).all():
        raise c.TableError(f"column {name} must hold the number of reads of every sample")
    if not genes.looks_like_counts(abundance) or (abundance.sum() > reads).any():
        raise c.TableError(
            f"with total_reads the gene table must hold read counts, and no sample may count more than its {name}"
        )
    limits = [
        text(
            "按每百万条 reads 换算：没有按基因长度校正，长基因的数会偏大；平均基因组越大的样品，同样的抗性水平算出来越低。",
            "Per million reads: not corrected for gene length, and lower where genomes are larger.",
        )
    ]
    return abundance / reads * 1e6, "per million reads", limits


def main():
    inputs, settings, out = c.start(__file__)
    abundance = c.read_abundance(inputs["gene_abundance"])
    groups = c.read_groups(inputs["groups"], abundance.columns)
    if inputs["resistance"]:
        annotation = inputs["resistance"]
    elif inputs["proteins"] and inputs["amr_database"]:
        annotation = r.annotate(
            inputs["proteins"], inputs["amr_database"], out / "annotation.tsv", settings["threads"]
        )
    else:
        raise c.TableError(
            "give either resistance (a table of AMRFinderPlus or RGI), or proteins together with amr_database"
        )
    found, tool, left = r.read_results(annotation)
    values, unit, more = scale(
        abundance, groups, settings, genes.read_ko(inputs["gene_ko"]) if inputs["gene_ko"] else None
    )
    zh_unit, en_unit = genes.UNITS[unit]
    method = text(
        f"用 {tool} 的注释找抗性基因，每个基因只归一个药物类别和一种机制（管几类药的单独算一类），把丰度换算成{zh_unit}再合计。"
        "组间在 log2 丰度上比较：有共同区组时配对，否则用 Welch t 检验，p 值做 Benjamini-Hochberg 校正。",
        f"Resistance genes were called by {tool}; each gene has one drug class and one mechanism, and abundances ({en_unit.lower()}) are added up. "
        "Groups are compared on log2 abundance, paired within blocks or by Welch's test, with Benjamini-Hochberg adjustment.",
    )
    if found.empty:
        c.write_summary(
            out / "summary.json",
            module="resistance_genes",
            question=QUESTION,
            method=method,
            findings=[],
            limits=[
                text(
                    "注释结果里没有抗生素抗性基因。可能是测序或组装不够深，也可能是土壤里的抗性基因和数据库里的差得太远；不能说土壤里没有。",
                    "The annotation holds no antibiotic resistance gene; this does not show that the soil has none.",
                )
            ],
            settings=settings,
            state=c.NOT_APPLICABLE,
        )
        return
    shared, limits = genes.match(list(found.index), abundance, "resistance table")
    found = found.loc[shared]
    table = found.rename_axis("gene").reset_index()
    c.write_table(out / "genes.tsv", table)
    classes, mechanisms = (r.tabulate(found, values, by) for by in ("drug_class", "mechanism"))
    doubtful = (found["efflux"] | found["mutation"]).to_numpy()
    own = values.loc[found.index]
    totals = pd.DataFrame({ALL: own.sum(), STRICT: own[~doubtful].sum()}).T
    c.write_table(
        out / "classes.tsv", pd.concat([totals, classes]).round(9).rename_axis("drug_class").reset_index()
    )
    c.write_table(out / "mechanisms.tsv", mechanisms.round(9).rename_axis("mechanism").reset_index())

    findings, comparisons = [], []
    levels = (
        ("total", totals if doubtful.any() and not doubtful.all() else totals.loc[[ALL]], "合计", "totals"),
        ("drug class", classes, "药物类别", "drug classes"),
        ("mechanism", mechanisms, "抗性机制", "mechanisms"),
    )
    for level, frame, what, what_en in levels:
        result, labels, said, notes = contrast.run(frame, groups, settings, CHINESE, what, what_en)
        limits += [n for n in notes if n not in limits]
        findings += said
        if result is not None:
            comparisons.append(result.assign(level=level))
    if comparisons:
        merged = pd.concat(comparisons)
        merged.insert(0, "level", merged.pop("level"))
        c.write_table(out / "comparison.tsv", merged.round(9))
    top = classes.mean(axis=1)[:5]
    findings.append(
        {
            "text": text(
                f"共有 {len(found)} 个抗性基因，合计{zh_unit.replace('几', f' {totals.loc[ALL].mean():.3g} ', 1)}（所有样品平均）。最多的药物类别是 "
                + "、".join(f"{CHINESE.get(k, k)}（{v:.3g}）" for k, v in top.items())
                + "。",
                f"{len(found)} resistance genes, {totals.loc[ALL].mean():.3g} {en_unit.lower()} on average; most abundant: {', '.join(top.index)}.",
            ),
            "values": {"genes": len(found), "total": totals.loc[ALL].mean(), "top": top.to_dict()},
        }
    )
    efflux, mutation = r.share(found, values, found["efflux"]), r.share(found, values, found["mutation"])
    distant = r.share(found, values, found["identity"] < 80)
    findings.append(
        {
            "text": text(
                f"最容易误判的两类：外排泵占抗性基因丰度的 {efflux:.0%}，靠点突变才有抗性的占 {mutation:.0%}。"
                "很多外排泵本来就是细菌的常规转运蛋白；点突变类的基因人人都有，只看有没有这个基因会误判。",
                f"Easily misjudged: efflux pumps make up {efflux:.0%} of the abundance and genes that need a mutation {mutation:.0%}.",
            ),
            "values": {"efflux": efflux, "mutation": mutation, "below_80_percent_identity": distant},
        }
    )
    limits[:0] = [
        text(
            "有抗性基因不代表细菌真的耐药，也不代表对人有风险：表达、完整性和宿主都不知道。土壤细菌天然就带有很多这类基因，要说耐药需要培养和药敏试验。",
            "A resistance gene does not prove resistance or risk; that needs cultures and susceptibility tests.",
        ),
        text(
            "这里只统计丰度，不判断基因在不在质粒上、能不能转移。",
            "Only abundance is counted; mobility was not examined.",
        ),
    ]
    if distant > 0.2:
        limits.append(
            text(
                f"有 {distant:.0%} 的丰度来自和参考序列一致度不到 80% 的基因。它们可能是功能不同的同源基因，解释要谨慎，可以在 genes.tsv 里按 identity 挑出来看。",
                f"{distant:.0%} of the abundance comes from genes less than 80% identical to their reference; some may do something else.",
            )
        )
    partial = int(found["partial"].sum())
    if partial:
        limits.append(
            text(
                f"有 {partial} 个基因不完整（多半是被 contig 末端切断），照样计入了。",
                f"{partial} genes are partial, mostly cut at contig ends, and were counted.",
            )
        )
    if tool == "AMRFinderPlus":
        limits.append(
            text(
                "AMRFinderPlus 不给机制，这里按参考蛋白的名称归类，认不出的归为“没有说明”；它的数据库以临床病原菌为主，土壤里特有的抗性基因会漏掉。点突变只有指定物种时才查，群落数据里查不了。",
                "AMRFinderPlus states no mechanism, so it was taken from the names of the reference proteins; its database centres on pathogens, and point mutations are not searched in communities.",
            )
        )
        if left["not resistance"]:
            limits.append(
                text(
                    f"注释表里另有 {left['not resistance']} 行是重金属、消毒剂等胁迫或毒力基因，不算抗生素抗性，没有计入。",
                    f"{left['not resistance']} rows of stress or virulence genes were left out.",
                )
            )
        if left["no protein"]:
            limits.append(
                text(
                    f"有 {left['no protein']} 行没有蛋白编号（只在核酸上找到），对不上基因丰度，没有计入。",
                    f"{left['no protein']} rows without a protein could not be matched to abundances.",
                )
            )
    elif left["loose"]:
        limits.append(
            text(
                f"RGI 标为 Loose 的 {left['loose']} 行没有计入：它们低于 CARD 的判定标准，多数不是抗性基因。",
                f"{left['loose']} Loose hits of RGI, below CARD's cutoffs, were left out.",
            )
        )
    limits += more
    shown = pd.concat([totals, classes[:10]])
    if not doubtful.any() or doubtful.all():
        shown = shown.drop(index=STRICT)
    titles = [
        "All resistance genes"
        if k == ALL
        else "Without efflux\nand mutations"
        if k == STRICT
        else k.split(" (")[0]
        for k in shown.index
    ]
    figures = [
        (
            contrast.draw_groups(shown, labels, titles, en_unit, out / "classes"),
            "抗性基因合计和各药物类别（最多 10 类）的丰度；每个点是一个样品，横线是组平均",
            "Totals and up to 10 drug classes; points are samples, lines are means",
        ),
        (
            draw_shares(mechanisms, labels, en_unit, out / "mechanisms"),
            "各组抗性机制的构成（组平均）",
            "Mechanisms in every group (means)",
        ),
    ]
    tables = [
        ("classes.tsv", "合计和每个药物类别在每个样品里的丰度", "Totals and drug classes in every sample"),
        ("mechanisms.tsv", "每种抗性机制在每个样品里的丰度", "Mechanisms in every sample"),
        (
            "genes.tsv",
            "每个抗性基因的名称、类别、机制、一致度和是否完整",
            "Name, class, mechanism, identity and completeness of every gene",
        ),
    ]
    if settings["group"]:
        skip = [settings["group"], settings["block"], settings["total_reads"]]
        limits += c.repeats_limit(groups, c.group_labels(groups, settings["group"]), skip, "差别")
    if comparisons:
        tables.insert(0, ("comparison.tsv", "组间比较", "Comparison of groups"))
    if not inputs["resistance"]:
        tables.append(("annotation.tsv", "AMRFinderPlus 的原始结果", "Table of AMRFinderPlus"))
    c.write_summary(
        out / "summary.json",
        module="resistance_genes",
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
        raise SystemExit(f"resistance_genes: {error}") from None
