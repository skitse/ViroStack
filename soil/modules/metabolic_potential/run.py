"""Which pathways of the soil element cycles each genome can run, and which ones only several genomes can."""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE)]
import metabolism as m  # noqa: E402

import community as c  # noqa: E402
from community import contrast  # noqa: E402

QUESTION = {
    "zh": "这些基因组各自能走通哪些土壤元素循环的通路，哪些通路要几个基因组合起来才走得通？",
    "en": "Which soil pathways can each genome run, and which ones only several genomes together can?",
}
METHOD = {
    "zh": "按通路定义表（默认是模块自带的 11 条土壤氮、硫、碳、磷通路，见 README）数每个基因组走通了几步："
    "一步只要有它的任一个 KO 号就算走通。缺步的通路不直接算“没有”：如果仅凭基因组缺失就足以解释所有缺的步"
    "（缺失比例的 missing 次方 ≥ 5%），记为 unknown（不知道），否则才记 absent。"
    "基因组丢的是一段段 contig，所以同一个操纵子里的几步会一起丢：通路表里 genes_together 写 yes 的通路"
    "（nif、ure、mcr、pmo、cbb）整条按“一段”算，只要缺失比例本身 ≥ 5% 就记 unknown。"
    "互补指没有任何一个基因组走通、但这些基因组合起来走通的通路。给了丰度和分组时，比较各组中带有完整通路的"
    "基因组占多少丰度（t 检验，有共同区组时配对，BH 校正）。",
    "en": "Steps are counted from a pathway table (eleven soil pathways by default). A pathway with missing steps is "
    "called unknown rather than absent when the genome's missing fraction alone could explain every missing step; "
    "the steps of an operon are lost together, so pathways marked genes_together count as one piece. "
    "Complementarity means no genome runs the pathway whole but the genomes together do.",
}
QUALITY_COLUMNS = {
    "genome": ("name", "bin id", "bin_id", "genome", "user_genome", "bin", "mag", "id"),
    "completeness": ("completeness", "completeness (%)", "comp"),
    "contamination": ("contamination", "contamination (%)", "contam"),
}
SHOW = {m.PRESENT: 1.0, m.UNKNOWN: 0.5, m.MISSING: 0.0}


def text(zh, en):
    return {"zh": zh, "en": en}


def read_quality(path, names):
    table = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    chosen = {}
    for wanted, allowed in QUALITY_COLUMNS.items():
        found = [x for x in table.columns if str(x).strip().lower() in allowed]
        if not found:
            raise c.TableError(f"{path}: needs a column for {wanted} (one of {', '.join(allowed)})")
        chosen[wanted] = found[0]
    quality = table[list(chosen.values())]
    quality.columns = list(chosen)
    quality = quality.set_index("genome")
    for column in ("completeness", "contamination"):
        quality[column] = pd.to_numeric(quality[column], errors="coerce")
        if quality[column].isna().any():
            raise c.TableError(f"{path}: {column} must be a number for every genome")
    absent = [x for x in names if x not in quality.index]
    if absent:
        raise c.TableError(f"{path}: no row for the genomes {', '.join(absent[:5])}")
    return quality


def draw_pathways(table, titles, stem):
    """Pathways by genome: whole, cannot tell, or not there."""
    wide = table.pivot(index="pathway", columns="genome", values="verdict").map(SHOW.get)
    figure, axis = plt.subplots(figsize=(1.1 + 0.42 * wide.shape[1], 0.9 + 0.3 * wide.shape[0]))
    colours = matplotlib.colors.ListedColormap(["0.88", c.COLOURS[1], c.COLOURS[0]])
    axis.imshow(wide.to_numpy(float), cmap=colours, vmin=0, vmax=1, aspect="auto")
    axis.set_xticks(range(wide.shape[1]), wide.columns, rotation=90, fontsize=7)
    axis.set_yticks(range(wide.shape[0]), [titles.get(x, x) for x in wide.index], fontsize=7)
    handles = [
        plt.Line2D([], [], marker="s", ls="", color=colour, label=label)
        for colour, label in ((c.COLOURS[0], "whole"), (c.COLOURS[1], "cannot tell"), ("0.88", "not there"))
    ]
    axis.legend(handles=handles, fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1))
    figure.tight_layout()
    saved = c.save_figure(figure, stem)
    plt.close(figure)
    return saved[1]


def main():
    inputs, settings, out = c.start(__file__)
    pathways = m.read_pathways(inputs["pathways"] or HERE / "pathways.tsv")
    ko = m.read_ko(inputs["ko"])
    quality = read_quality(inputs["quality"], list(ko.columns))
    kept = [
        x
        for x in ko.columns
        if quality.loc[x, "completeness"] >= settings["min_completeness"]
        and quality.loc[x, "contamination"] <= settings["max_contamination"]
    ]
    left = [x for x in ko.columns if x not in kept]
    limits, findings = [], []
    if not kept:
        c.write_summary(
            out / "summary.json",
            module="metabolic_potential",
            question=QUESTION,
            method=METHOD,
            findings=[],
            limits=[
                text(
                    f"没有一个基因组通过质量门槛（完整度 ≥ {settings['min_completeness']}%、"
                    f"污染度 ≤ {settings['max_contamination']}%）。不完整的基因组里缺一个基因说明不了什么，"
                    "所以这里不给结果。",
                    "No genome passed the quality thresholds, and a missing gene in an incomplete genome says little.",
                )
            ],
            settings=settings,
            state=c.NOT_APPLICABLE,
        )
        return
    ko = ko[kept]
    table = m.completeness(pathways, ko)
    # A user's own pathway table need not have the column; then every pathway is judged step by step
    nearness = pathways["genes_together"] if "genes_together" in pathways else pd.Series("no", pathways.index)
    clustered = dict(zip(pathways["pathway"], nearness.eq("yes")))
    table["verdict"] = m.verdict(table, quality["completeness"], clustered)
    c.write_table(out / "pathways.tsv", table.round(4))
    titles = dict(zip(pathways["pathway"], pathways.get("title_zh", pathways["pathway"])))
    # Figures keep English names: the shared plotting style has no font for Chinese
    english = dict(zip(pathways["pathway"], pathways.get("title_en", pathways["pathway"])))
    whole = table[table["verdict"] == m.PRESENT]
    counts = whole["pathway"].value_counts()
    unknown = m.unknown_share(table)
    best = "、".join(f"{titles.get(n, n)}（{v} 个基因组）" for n, v in counts[:4].items()) or "没有"
    findings.append(
        {
            "text": text(
                f"{len(kept)} 个基因组、{pathways['pathway'].nunique()} 条通路里，走通得最多的是 {best}。"
                f"另有 {unknown:.0%} 的“基因组 × 通路”组合缺的步数在基因组不完整能解释的范围内，只能记为不知道，"
                "不能说这些基因组没有这些功能。",
                f"Of {len(kept)} genomes and {pathways['pathway'].nunique()} pathways, the commonest whole pathways are "
                f"{', '.join(f'{n} ({v})' for n, v in counts[:4].items()) or 'none'}; {unknown:.0%} of the combinations "
                "are unknown rather than absent.",
            ),
            "values": {"whole_pathways": counts.to_dict(), "share_unknown": unknown},
        }
    )
    shared = m.together(pathways, ko, kept)
    c.write_table(out / "together.tsv", shared)
    if len(shared):
        listed = "、".join(
            f"{titles.get(r['pathway'], r['pathway'])}（最多的一个基因组只有 {r['most_steps_in_one_genome']}/{r['steps']} 步）"
            for _, r in shared.iterrows()
        )
        findings.append(
            {
                "text": text(
                    f"有 {len(shared)} 条通路没有任何一个基因组走得通，但这些基因组合起来走得通：{listed}。"
                    "这是基因在不同基因组里的分布，不是它们真的在土壤里接力：要证明接力，需要知道它们在同一个"
                    "微环境里、同时活跃，并且中间产物确实被交出去。",
                    f"{len(shared)} pathways are whole only across genomes: {', '.join(shared['pathway'])}. "
                    "That is how the genes are spread, not evidence that the organisms hand intermediates to each other.",
                ),
                "values": {"pathways": shared["pathway"].tolist()},
            }
        )
    labels, comparison, community = None, None, None
    if inputs["abundance"] is not None and inputs["groups"] is not None:
        abundance = c.read_abundance(inputs["abundance"])
        unknown_names = [x for x in abundance.index if x not in set(ko.columns) | set(left)]
        if unknown_names:
            raise c.TableError(
                f"{inputs['abundance']}: genomes that are not in the KO table: {', '.join(unknown_names[:5])}"
            )
        groups = c.read_groups(inputs["groups"], abundance.columns)
        community = m.weighted_share(table, abundance)
        c.write_table(out / "samples.tsv", community.round(6).reset_index())
        if settings["group"]:
            labels = c.group_labels(groups, settings["group"])
            blocks = (
                c.group_labels(groups, settings["block"])
                if settings["block"]
                else pd.Series(community.columns, index=community.columns)
            )
            skip = [settings["group"], settings["block"]]
            limits += c.repeats_limit(groups, labels, skip, "差别")
            units, of_unit, in_block, _ = contrast.merge_repeats(community, labels, blocks)
            sizes = pd.Series(of_unit).value_counts()
            large = [x for x in dict.fromkeys(of_unit) if sizes[x] >= settings["min_samples"]]
            if len(large) > 1:
                comparison = contrast.compare(units, of_unit, in_block, large, log=False)
                c.write_table(out / "comparison.tsv", comparison.round(9))
                clear = comparison[comparison["q"] <= 0.05]
                for _, row in clear.sort_values("q").head(3).iterrows():
                    name = titles.get(row["feature"], row["feature"])
                    findings.append(
                        {
                            "text": text(
                                f"带有完整{name}通路的基因组，在 {row['group_1']} 占 {row['mean_1']:.1%} 的丰度，"
                                f"在 {row['group_2']} 占 {row['mean_2']:.1%}（相差 {row['difference']:+.1%}，q={row['q']:.3g}）。",
                                f"Genomes with a whole {row['feature']} pathway hold {row['mean_1']:.1%} of the abundance in "
                                f"{row['group_1']} and {row['mean_2']:.1%} in {row['group_2']} (q={row['q']:.3g}).",
                            ),
                            "values": {
                                "pathway": row["feature"],
                                "mean_1": row["mean_1"],
                                "mean_2": row["mean_2"],
                                "difference": row["difference"],
                                "q": row["q"],
                            },
                        }
                    )
                if clear.empty:
                    findings.append(
                        {
                            "text": text(
                                "没有哪条通路在两组之间的丰度占比差别通过了校正。样品不多时，这不能说明两组一样。",
                                "No pathway differed between the groups after adjustment; with few samples that is not evidence of no difference.",
                            ),
                            "values": {"pathways_q_at_most_0.05": 0},
                        }
                    )
            else:
                limits.append(
                    text(
                        f"每组独立样品不足 {settings['min_samples']} 个，没有做组间比较。",
                        "Too few independent samples per group to compare them.",
                    )
                )
    limits[:0] = [
        text(
            "基因组里有基因只说明可能做得到，不说明在土壤里正在做：要知道是否在做，需要转录、蛋白或活性测定。",
            "A gene says the organism could do it, not that it is doing it in the soil.",
        ),
        text(
            "通路定义是本模块自己整理的（见 README 的出处），只有 11 条土壤常见通路，不是 KEGG 的模块定义，"
            "数出来的完整度不能和用 KEGG 模块的结果直接比。可以用 pathways 输入换成自己的定义。",
            "The pathway definitions are the module's own, not KEGG modules, so the counts are not comparable to KEGG-based ones.",
        ),
        text(
            "群落里的占比是相对丰度：一条通路的占比上升，可能是带这条通路的基因组多了，也可能是别的基因组少了。"
            "要分清，需要绝对定量（例如加内标或测细胞数）。",
            "These shares are relative: a pathway can rise because other genomes fell. Telling them apart needs absolute quantification.",
        ),
        text(
            "KO 号由注释软件给出，注释本身会漏会错；同一个 KO 号有时对应功能不同的酶（例如 K10944 同时是 amoA 和 pmoA，"
            "氨氧化和甲烷氧化分不开），光凭 KO 号不能确定底物。",
            "KO numbers come from annotation and some cover enzymes of different function (K10944 is both amoA and pmoA).",
        ),
    ]
    partly = sorted(
        titles.get(name, name) for name, kind in zip(pathways["pathway"], nearness) if kind == "partly"
    )
    if partly:
        limits.append(
            text(
                f"{'、'.join(dict.fromkeys(partly))} 的几步只有一部分在同一个操纵子里，这里仍按“各步分开”算 absent。"
                "在 3000 个基因、每次丢 20 个基因的模拟里，一条操纵子的三步在完整度 90% 时有 9% 的机会一起丢失，"
                "分散的三步只有 0.08%；所以这几条通路的 absent 比别的更容易是丢失造成的。",
                "Some steps of these pathways share an operon and some do not; they are still judged step by step, "
                "so an absent verdict on them is more likely to be a loss than on a scattered pathway.",
            )
        )
    if left:
        limits.append(
            text(
                f"没有用的基因组：{'、'.join(left)}（完整度或污染度不够）。",
                f"Genomes not used: {', '.join(left)}.",
            )
        )
    figures = [
        (
            draw_pathways(table, english, out / "pathways"),
            "每个基因组走通了哪些通路；中间色是“缺的步数可以由基因组不完整解释”，不代表没有",
            "Pathways by genome; the middle colour means the missing steps could be explained by incompleteness",
        )
    ]
    tables = [
        ("pathways.tsv", "每个基因组每条通路走通了几步", "Steps found per genome and pathway"),
        ("together.tsv", "只有合起来才走得通的通路", "Pathways that are whole only across genomes"),
    ]
    if community is not None:
        tables.append(
            (
                "samples.tsv",
                "每个样品里带完整通路的基因组占多少丰度",
                "Abundance held by genomes with whole pathways",
            )
        )
        shown = community.loc[[x for x in community.index if community.loc[x].max() > 0]]
        marks = labels if labels is not None else pd.Series("all samples", index=community.columns)
        figures.append(
            (
                contrast.draw_groups(
                    shown,
                    marks,
                    [titles.get(x, x) for x in shown.index],
                    "Share of abundance",
                    out / "samples",
                ),
                "每个样品里带完整通路的基因组占的丰度",
                "Share of the abundance held by genomes with each whole pathway",
            )
        )
    else:
        figures.append(
            (
                draw_pathways(table, english, out / "samples"),
                "没有丰度表时，这张图和上一张相同",
                "Without abundances this repeats the figure above",
            )
        )
    if comparison is not None:
        tables.append(("comparison.tsv", "组间比较", "Comparison of groups"))
    c.write_summary(
        out / "summary.json",
        module="metabolic_potential",
        question=QUESTION,
        method=METHOD,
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
        raise SystemExit(f"metabolic_potential: {error}") from None
