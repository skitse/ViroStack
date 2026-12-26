"""Biosynthetic gene clusters: found by GECCO or read from antiSMASH, counted with the assembly in mind."""

import sys
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE)]
import clusters as k  # noqa: E402

import community as c  # noqa: E402
from community import contrast, genes  # noqa: E402

QUESTION = {
    "zh": "微生物合成抗生素、铁载体等次级代谢产物的基因簇有哪些类型，各组一样多吗？",
    "en": "Which biosynthetic gene clusters do the communities hold, and do groups differ?",
}
CHINESE = {
    "NRP": "非核糖体肽",
    "Polyketide": "聚酮",
    "RiPP": "核糖体肽（RiPP）",
    "Terpene": "萜类",
    "Saccharide": "糖类",
    "Alkaloid": "生物碱",
    "Hybrid": "混合型",
    "Other": "其他或不明",
    "All": "全部基因簇",
}
OVERLAP = 0.3


def text(zh, en):
    return {"zh": zh, "en": en}


def draw_types(counts, cut, labels, stem):
    """Clusters per sample by type, and below how many of them are whole or run into the end of a contig."""
    samples = list(counts.columns)
    names = list(dict.fromkeys(labels))
    order = np.argsort([names.index(g) for g in labels], kind="stable")
    figure, axes = plt.subplots(
        2, 1, figsize=(3 + 0.3 * len(samples), 4.6), sharex=True, gridspec_kw={"height_ratios": [3, 2]}
    )
    place = np.arange(len(samples))
    shown = [t for t in counts.index if counts.loc[t].sum()]
    colours = dict(zip(k.TYPES, (*c.COLOURS[:6], "#7A5195", "0.7")))
    below = np.zeros(len(samples))
    for name in shown:
        heights = counts.loc[name].to_numpy()[order]
        axes[0].bar(place, heights, bottom=below, color=colours[name], width=0.8, label=name)
        below += heights
    axes[0].set_ylabel("Clusters found", fontsize=8)
    axes[0].legend(fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1))
    whole = (counts.sum() - cut).to_numpy()[order]
    axes[1].bar(place, whole, color="0.35", width=0.8, label="Whole")
    axes[1].bar(place, cut.to_numpy()[order], bottom=whole, color="0.8", width=0.8, label="Cut at contig end")
    axes[1].set_ylabel("Clusters found", fontsize=8)
    axes[1].legend(fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1))
    axes[1].set_xticks(place, [samples[i] for i in order], rotation=90, fontsize=7)
    arranged = np.asarray(labels)[order]
    for name in names:
        rows = np.flatnonzero(arranged == name)
        if rows[0]:
            for axis in axes:
                axis.axvline(rows[0] - 0.5, color="black", lw=0.8)
        axes[0].text(
            rows.mean(),
            1.02,
            name,
            ha="center",
            va="bottom",
            fontsize=8,
            transform=axes[0].get_xaxis_transform(),
        )
    for axis in axes:
        axis.tick_params(axis="y", labelsize=7)
        axis.spines[["top", "right"]].set_visible(False)
        axis.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    figure.tight_layout()
    saved = c.save_figure(figure, stem)
    plt.close(figure)
    return saved[1]


def main():
    inputs, settings, out = c.start(__file__)
    shortest = settings["min_contig"]
    if not isinstance(shortest, int) or shortest < 1000:
        raise c.TableError("min_contig must be a whole number of at least 1000")
    files = genes.fasta_files(inputs["contigs"])
    groups = c.read_groups(inputs["groups"], list(files))
    files = {s: files[s] for s in groups.index}
    lengths = k.contig_lengths(files)
    if inputs["gene_clusters"]:
        found, tool = k.read_results(inputs["gene_clusters"], lengths, settings["edge"])
    else:
        with tempfile.TemporaryDirectory() as work:
            k.find(files, work, settings["threads"])
            found, tool = k.read_results(work, lengths, settings["edge"])
    found["contig_length"] = [lengths[s][x] for s, x in zip(found["sample"], found["contig"])]
    short = int((found["contig_length"] < shortest).sum())
    found = found[found["contig_length"] >= shortest].reset_index(drop=True)
    method = text(
        f"用 {tool} 找次级代谢基因簇，只看 {shortest} bp 以上的 contig。组装得碎的样品，一个基因簇会断成几段、短的又认不出来，所以不直接比个数："
        "先用所有样品合起来算出每种长度的 contig 平均有几个基因簇，得到每个样品按自己的 contig 长度应有多少个，再比较实际个数和应有个数之比。"
        "组间在 log2 值上比较，有共同区组时配对，否则用 Welch t 检验，p 值做 Benjamini-Hochberg 校正。",
        f"Clusters were found by {tool} on contigs of at least {shortest} bp. Because fragmented assemblies cut clusters, counts are divided by the number "
        "expected from the lengths of the sample's contigs, with rates by length pooled over all samples. Groups are compared on log2 ratios, "
        "paired within blocks or by Welch's test, with Benjamini-Hochberg adjustment.",
    )

    def give_up(zh, en):
        c.write_summary(
            out / "summary.json",
            module="secondary_metabolites",
            question=QUESTION,
            method=method,
            findings=[],
            limits=[text(zh, en)],
            settings=settings,
            state=c.NOT_APPLICABLE,
        )

    rows = [(s, x, n) for s, own in lengths.items() for x, n in own.items() if n >= shortest]
    table = pd.DataFrame(rows, columns=["sample", "contig", "length"])
    empty = [s for s in lengths if s not in set(table["sample"])]
    if empty:
        return give_up(
            f"这些样品没有一条 {shortest} bp 以上的 contig：{'、'.join(empty)}。基因簇通常有几万 bp，这样的组装看不出来；请加深测序或改进组装，或者去掉这些样品。",
            f"No contig of {shortest} bp or more in {', '.join(empty)}; clusters cannot be seen in such assemblies.",
        )
    if found.empty:
        return give_up(
            f"{len(files)} 个样品里都没有找到基因簇。"
            + (f"有 {short} 个在短于 {shortest} bp 的 contig 上，没有采用。" if short else "")
            + "多半是 contig 太短或测序太浅，不能说明这些微生物没有次级代谢。",
            "No gene cluster was found; most likely the contigs are too short or too few.",
        )
    counts = found.groupby(["type", "sample"]).size().unstack(fill_value=0)
    counts = counts.reindex(
        index=[t for t in k.TYPES if t in counts.index], columns=list(files), fill_value=0
    )
    cut = found[found["on_edge"]].groupby("sample").size().reindex(list(files), fill_value=0)
    relative, wanted = {}, {}
    for name in ["All", *counts.index]:
        own = found if name == "All" else found[found["type"] == name]
        per_contig = own.groupby(["sample", "contig"]).size()
        table["clusters"] = (
            per_contig.reindex(pd.MultiIndex.from_frame(table[["sample", "contig"]])).fillna(0).to_numpy()
        )
        wanted[name] = k.expected(table, shortest).reindex(list(files))
        observed = table.groupby("sample")["clusters"].sum().reindex(list(files))
        # Expecting none means no sample has any in contigs of these lengths, this one included
        relative[name] = observed / wanted[name].where(wanted[name] > 0, 1)
    relative = pd.DataFrame(relative).T
    per_sample = pd.DataFrame(
        {
            "contigs": table.groupby("sample").size(),
            "assembled_mb": table.groupby("sample")["length"].sum() / 1e6,
            "n50": table.groupby("sample")["length"].apply(k.n50),
            "clusters": counts.sum(),
            "whole": counts.sum() - cut,
            "cut_at_contig_end": cut,
            "expected": wanted["All"],
            "observed_to_expected": relative.loc["All"],
        }
    ).loc[list(files)]
    order = ["sample", "contig", "contig_length", "start", "end", "type", "product", "on_edge"]
    c.write_table(out / "clusters.tsv", found[order])
    c.write_table(out / "samples.tsv", per_sample.round(6).rename_axis("sample").reset_index())
    both = pd.concat({"clusters": counts, "observed_to_expected": relative}, names=["value", "type"])
    c.write_table(out / "types.tsv", both.round(6).reset_index())

    limits, findings, comparison = [], [], None
    column = settings["group"]
    labels = c.group_labels(groups, column) if column else pd.Series("all samples", index=list(files))
    shared = k.overlap(table, labels, shortest) if column else 1.0
    if shared < OVERLAP:
        limits.append(
            text(
                f"没有比较各组：它们的组装质量差得太多，长度相近的 contig 只占 {shared:.0%}（至少要 {OVERLAP:.0%}），个数的差别分不清是来自微生物还是来自组装。"
                "请用同样的测序量和同样的方法重新组装。",
                f"Groups were not compared: only {shared:.0%} of the sequence lies in contigs of similar lengths.",
            )
        )
    else:
        comparison, _, findings, notes = contrast.run(
            relative,
            groups,
            settings,
            CHINESE,
            "基因簇类型（按 contig 长度校正，含全部合计）",
            "cluster types, adjusted for contig length",
        )
        limits += notes
    if comparison is not None:
        c.write_table(out / "comparison.tsv", comparison.round(9))
    total, on_edge = len(found), int(cut.sum())
    findings.append(
        {
            "text": text(
                f"{len(files)} 个样品共找到 {total} 个基因簇，其中 {on_edge} 个（{on_edge / total:.0%}）碰到 contig 末端，不完整，可能同一个被数了两次。"
                f"最多的类型是 "
                + "、".join(
                    f"{CHINESE[t]}（{n} 个）"
                    for t, n in counts.sum(axis=1).sort_values(ascending=False, kind="stable")[:3].items()
                )
                + "。",
                f"{total} clusters in {len(files)} samples; {on_edge} ({on_edge / total:.0%}) run into the end of a contig and are incomplete.",
            ),
            "values": {
                "clusters": total,
                "cut_at_contig_end": on_edge,
                "types": counts.sum(axis=1).to_dict(),
            },
        }
    )
    worst, best = per_sample["n50"].idxmin(), per_sample["n50"].idxmax()
    low, high = per_sample.loc[worst, "n50"], per_sample.loc[best, "n50"]
    # Saying that the assemblies differ when they do not, and naming one sample as both ends, reads as a finding
    findings.append(
        {
            "text": text(
                f"各样品组装质量不同：N50 从 {worst} 的 {low:,} bp 到 {best} 的 {high:,} bp"
                f"（只算 {shortest} bp 以上的 contig），所以 samples.tsv 里的个数不能直接拿来比。"
                if low < high
                else f"各样品的组装质量相当：N50 都是 {low:,} bp（只算 {shortest} bp 以上的 contig）。"
                "个数仍然和测序量有关，比较时请看按长度校正过的相对数量。",
                f"N50 ranges from {low:,} bp ({worst}) to {high:,} bp ({best}); raw counts must not be compared."
                if low < high
                else f"Every sample has an N50 of {low:,} bp; counts still depend on how much was sequenced.",
            ),
            "values": {"n50": per_sample["n50"].to_dict()},
        }
    )
    limits[:0] = [
        text(
            "基因簇是按序列特征预测的，不代表真的在合成，也不知道具体产物；要确认需要测转录或代谢物。",
            "Clusters are predicted from sequence; they need not be expressed, and their products are unknown.",
        ),
        text(
            "只看得到组装出来的部分：丰度低的微生物很少能组装出长 contig，它们的基因簇会漏掉。没找到不等于没有。",
            "Only assembled genomes are seen; clusters of rare microbes are missed.",
        ),
        text(
            "按 contig 长度校正后，真实的差别会被低估一些（模拟里 2 倍的差别算出来约 1.8 倍），因为应有个数是用所有样品合起来算的。",
            "The adjustment shrinks true differences somewhat (2-fold became about 1.8-fold in simulations).",
        ),
    ]
    if per_sample["expected"].min() < 5:
        limits.append(
            text(
                f"有的样品按长度应有的基因簇不到 5 个（最少 {per_sample['expected'].min():.1f} 个），偶然波动很大，没检出差别不说明问题。",
                "Some samples are expected to hold fewer than 5 clusters, so chance dominates.",
            )
        )
    if short:
        limits.append(
            text(
                f"有 {short} 个基因簇在短于 {shortest} bp 的 contig 上，没有计入。",
                f"{short} clusters on shorter contigs were left out.",
            )
        )
    if tool == "antiSMASH":
        limits.append(
            text(
                "antiSMASH 把基因簇两侧各延伸 1 万到 2 万 bp，延伸部分碰到末端也算不完整，所以不完整的比例比 GECCO 高，两种工具的结果不能互相比。",
                "antiSMASH adds 10 to 20 kb of neighbourhood, so it calls more clusters incomplete than GECCO.",
            )
        )
    else:
        limits.append(
            text(
                "GECCO 的模型主要用细菌的已知基因簇训练，真菌和古菌的、以及全新类型的容易漏掉或分错类。",
                "GECCO was trained mostly on known bacterial clusters; fungal and novel ones may be missed.",
            )
        )
    figures = [
        (
            draw_types(counts, cut, labels.to_numpy(), out / "clusters"),
            "每个样品找到的基因簇：上图按类型，下图按是否完整；组装质量不同，高低不能直接比",
            "Clusters found per sample, by type (top) and completeness (bottom); heights depend on the assembly",
        )
    ]
    often = relative[(relative > 0).sum(axis=1) >= max(1, len(files) / 2)]
    titles = ["All clusters" if t == "All" else t for t in often.index]
    figures.append(
        (
            contrast.draw_groups(
                relative, labels, titles, "Observed / expected clusters", out / "relative", columns=5
            ),
            "按 contig 长度校正后的相对数量：1 表示和所有样品的平均一样多；只画至少一半样品里有的类型",
            "Clusters relative to the number expected from contig lengths; 1 is the average of all samples; types seen in at least half of them",
        )
    )
    tables = [
        (
            "samples.tsv",
            "每个样品的组装质量、基因簇个数、不完整的个数和校正后的相对数量",
            "Assembly, clusters and adjusted numbers per sample",
        ),
        ("types.tsv", "每种类型在每个样品里的个数和相对数量", "Counts and relative numbers of every type"),
        (
            "clusters.tsv",
            "每个基因簇的位置、类型、是否碰到 contig 末端",
            "Position, type and completeness of every cluster",
        ),
    ]
    if settings["group"]:
        skip = [settings["group"], settings["block"]]
        limits += c.repeats_limit(groups, c.group_labels(groups, settings["group"]), skip, "差别")
    if comparison is not None:
        tables.insert(0, ("comparison.tsv", "组间比较", "Comparison of groups"))
    c.write_summary(
        out / "summary.json",
        module="secondary_metabolites",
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
        raise SystemExit(f"secondary_metabolites: {error}") from None
