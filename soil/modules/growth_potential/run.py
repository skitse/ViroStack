"""Growth potential of genomes from the codon usage of their ribosomal proteins."""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE)]
import codons as k  # noqa: E402

import community as c  # noqa: E402
from community import contrast, genes as g  # noqa: E402

QUESTION = {
    "zh": "这些基因组最快能长多快，各组的群落里快长的占多少？",
    "en": "How fast could these genomes grow at best, and do the communities of the groups differ?",
}
METHOD = {
    "zh": "按 gRodon 的做法算每个基因组的密码子使用统计量：核糖体蛋白基因相对全基因组的密码子偏好（MILC，记作 CUBHE）、这些基因之间的一致性，"
    "以及两者之差 dCUB=(CUB−CUBHE)/CUB。dCUB 越负，说明高表达基因越偏好某些密码子，最快生长速度越快。"
    "群落值是各基因组 dCUB 按丰度的加权平均；组间用 t 检验比较（有共同区组时配对），p 值做 Benjamini-Hochberg 校正。",
    "en": "Codon usage statistics follow gRodon: the bias of ribosomal genes against the whole genome (MILC, CUBHE), the consistency among them, and "
    "dCUB = (CUB-CUBHE)/CUB. The more negative dCUB, the faster a genome could grow. Community values are abundance-weighted means, compared with t tests.",
}
COLUMNS = {
    "genome": ("name", "bin id", "bin_id", "genome", "user_genome", "bin", "mag", "id"),
    "completeness": ("completeness", "completeness (%)", "comp"),
    "contamination": ("contamination", "contamination (%)", "contam"),
}
SUBSETS, SHARE = 5, 0.5


def text(zh, en):
    return {"zh": zh, "en": en}


def read_quality(path, names):
    table = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    table.columns = [str(x).strip() for x in table.columns]
    chosen = {}
    for wanted, allowed in COLUMNS.items():
        found = [x for x in table.columns if x.strip().lower() in allowed]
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
    if quality.index.duplicated().any():
        raise c.TableError(f"{path}: genome {quality.index[quality.index.duplicated()][0]} appears twice")
    absent = [x for x in names if x not in quality.index]
    if absent:
        raise c.TableError(f"{path}: no row for the genomes {', '.join(absent[:5])}")
    return quality.loc[list(names)]


def read_chosen(path):
    table = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    if table.shape[1] < 2:
        raise c.TableError(f"{path}: needs two columns, the genome and the gene")
    found = {}
    for genome, gene in table.iloc[:, :2].itertuples(index=False):
        found.setdefault(genome, []).append(gene)
    return found


def spread(genes, chosen, rng):
    """How much dCUB moves when half of the other genes are missing: the largest distance from the whole set."""
    others = [x for x in genes if x not in set(chosen)]
    if len(others) < 4:
        return np.nan
    whole = k.statistics(genes, chosen)["difference_in_cub"]
    values = []
    for _ in range(SUBSETS):
        kept = rng.choice(others, max(2, int(len(others) * SHARE)), replace=False)
        part = {x: genes[x] for x in [*chosen, *kept]}
        values.append(k.statistics(part, chosen)["difference_in_cub"])
    return float(np.max(np.abs(np.array(values) - whole)))


def draw_genomes(table, stem):
    """Every genome by its codon usage: the bias of the ribosomal genes against how consistent they are."""
    figure, axis = plt.subplots(figsize=(5, 3.6))
    kept = table[table["used"]]
    left = table[~table["used"]]
    axis.scatter(
        left["consistency"], left["difference_in_cub"], s=26, color="0.75", lw=0, label="Left out by quality"
    )
    axis.scatter(kept["consistency"], kept["difference_in_cub"], s=30, color=c.COLOURS[0], lw=0, label="Used")
    for number, (name, row) in enumerate(kept.sort_values("difference_in_cub")[:3].iterrows()):
        axis.annotate(
            name,
            (row["consistency"], row["difference_in_cub"]),
            fontsize=7,
            xytext=(5, 5 if number % 2 else -9),
            textcoords="offset points",
        )
    axis.set_xlabel("Consistency among ribosomal genes (MILC)", fontsize=8)
    axis.set_ylabel("dCUB   (lower: could grow faster)", fontsize=8)
    axis.tick_params(labelsize=7)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(fontsize=7, frameon=False)
    figure.tight_layout()
    saved = c.save_figure(figure, stem)
    plt.close(figure)
    return saved[1]


def main():
    inputs, settings, out = c.start(__file__)
    files = g.fasta_files(inputs["genes"])
    quality = read_quality(inputs["quality"], list(files))
    chosen_by_user = read_chosen(inputs["ribosomal"]) if inputs["ribosomal"] else None
    rng = np.random.default_rng(7)
    rows, limits = [], []
    for name, path in files.items():
        genes, described, left = k.read_genes(path)
        chosen = chosen_by_user.get(name, []) if chosen_by_user is not None else k.highly_expressed(described)
        chosen = [x for x in chosen if x in genes]
        row = {
            "genome": name,
            "completeness": quality.loc[name, "completeness"],
            "contamination": quality.loc[name, "contamination"],
            "genes_left_out": left,
        }
        enough = len(chosen) >= settings["min_ribosomal"] and len(genes) - len(chosen) >= 10
        row["used"] = bool(
            enough
            and quality.loc[name, "completeness"] >= settings["min_completeness"]
            and quality.loc[name, "contamination"] <= settings["max_contamination"]
        )
        row["why_not_used"] = (
            ""
            if row["used"]
            else "too few ribosomal proteins"
            if not enough
            else "completeness or contamination"
        )
        if enough:
            row.update(k.statistics(genes, chosen))
            row["dcub_moves_without_half_the_genes"] = spread(genes, chosen, rng)
        rows.append(row)
    table = pd.DataFrame(rows).set_index("genome")
    kept = table[table["used"]]

    def give_up(zh, en):
        c.write_summary(
            out / "summary.json",
            module="growth_potential",
            question=QUESTION,
            method=METHOD,
            findings=[],
            limits=[text(zh, en)],
            settings=settings,
            state=c.NOT_APPLICABLE,
        )

    c.write_table(out / "genomes.tsv", table.round(6).reset_index())
    if kept.empty:
        poor = int((table["why_not_used"] == "too few ribosomal proteins").sum())
        return give_up(
            f"没有一个基因组能用：{len(table) - poor} 个没有通过完整度或污染度的门槛，{poor} 个找到的核糖体蛋白基因不足 "
            f"{settings['min_ribosomal']} 个。密码子偏好要靠高表达基因，太少就算不出来。",
            f"No genome could be used: {len(table) - poor} failed the quality thresholds and {poor} had too few ribosomal proteins.",
        )
    findings, labels, comparison = [], None, None
    fastest = kept["difference_in_cub"].sort_values()
    findings.append(
        {
            "text": text(
                f"{len(table)} 个基因组里有 {len(kept)} 个算出了密码子偏好。dCUB 最低（最可能长得快）的是 "
                + "、".join(f"{n}（{v:.2f}）" for n, v in fastest[:3].items())
                + f"；最高的是 {fastest.index[-1]}（{fastest.iloc[-1]:.2f}）。dCUB 是相对指标，不是倍增时间。",
                f"{len(kept)} of {len(table)} genomes were used; dCUB ranges from {fastest.iloc[0]:.2f} ({fastest.index[0]}) "
                f"to {fastest.iloc[-1]:.2f} ({fastest.index[-1]}). dCUB is relative, not a doubling time.",
            ),
            "values": {"used": len(kept), "genomes": len(table), "dcub": fastest.to_dict()},
        }
    )
    moves = kept["dcub_moves_without_half_the_genes"].max()
    span = fastest.iloc[-1] - fastest.iloc[0]
    findings.append(
        {
            "text": text(
                f"去掉一半的其他基因重算，dCUB 最多变化 {moves:.3f}，基因组之间的差距是 {span:.2f}。"
                + (
                    "基因组不完整对结论影响不大。"
                    if moves < span / 4
                    else "这个变化和基因组之间的差距差不多大，排序不可靠。"
                ),
                f"Leaving out half of the other genes moves dCUB by at most {moves:.3f}, against a range of {span:.2f} between genomes.",
            ),
            "values": {"largest_move": moves, "range": span},
        }
    )
    if inputs["abundance"] is not None and inputs["groups"] is not None:
        abundance = c.read_abundance(inputs["abundance"])
        unknown = [x for x in abundance.index if x not in table.index]
        if unknown:
            raise c.TableError(
                f"{inputs['abundance']}: genomes that have no sequences: {', '.join(unknown[:5])}; "
                "both inputs must use the same genome names"
            )
        groups = c.read_groups(inputs["groups"], abundance.columns)
        usable = abundance.loc[[x for x in abundance.index if x in kept.index]]
        covered = usable.sum() / abundance.sum()
        weights = usable / usable.sum()
        community = pd.DataFrame(
            {
                "weighted_dcub": weights.mul(kept.loc[usable.index, "difference_in_cub"], axis=0).sum(),
                "weighted_cub_highly_expressed": weights.mul(
                    kept.loc[usable.index, "cub_highly_expressed"], axis=0
                ).sum(),
                "share_of_abundance_used": covered,
            }
        )
        c.write_table(out / "samples.tsv", community.round(6).rename_axis("sample").reset_index())
        values = community[["weighted_dcub", "weighted_cub_highly_expressed"]].T
        if settings["group"]:
            labels = c.group_labels(groups, settings["group"])
            blocks = (
                c.group_labels(groups, settings["block"])
                if settings["block"]
                else pd.Series(values.columns, index=values.columns)
            )
            skip = [settings["group"], settings["block"]]
            limits += c.repeats_limit(groups, labels, skip, "差别")
            units, of_unit, in_block, repeats = contrast.merge_repeats(values, labels, blocks)
            sizes = pd.Series(of_unit).value_counts()
            large = [x for x in dict.fromkeys(of_unit) if sizes[x] >= settings["min_samples"]]
            small = [x for x in dict.fromkeys(of_unit) if x not in large]
            if small:
                limits.append(
                    text(
                        f"独立样品不到 {settings['min_samples']} 个、没有参加比较的组：{'、'.join(small)}。",
                        f"Groups with too few samples to compare: {', '.join(small)}.",
                    )
                )
            if len(large) > 1:
                comparison = contrast.compare(units, of_unit, in_block, large, log=False)
                c.write_table(out / "comparison.tsv", comparison.round(9))
                for (a, b), part in comparison.groupby(["group_1", "group_2"], sort=False):
                    row = part[part["feature"] == "weighted_dcub"].iloc[0]
                    clear = row["q"] <= 0.05
                    findings.append(
                        {
                            "text": text(
                                f"群落加权 dCUB：{a} {row['mean_1']:.3f}，{b} {row['mean_2']:.3f}，相差 {row['difference']:+.3f}"
                                f"（95% 区间 {row['low']:.3f} 到 {row['high']:.3f}，q={row['q']:.3g}）。"
                                + (
                                    f"{b if row['difference'] < 0 else a} 这一侧快长的基因组更多。"
                                    if clear
                                    else "没有检出显著差别；样品少时，这不能证明两组一样。"
                                ),
                                f"Weighted dCUB: {a} {row['mean_1']:.3f}, {b} {row['mean_2']:.3f}, difference {row['difference']:+.3f} "
                                f"(95% CI {row['low']:.3f} to {row['high']:.3f}, q={row['q']:.3g}).",
                            ),
                            "values": {
                                "group_1": a,
                                "group_2": b,
                                "mean_1": row["mean_1"],
                                "mean_2": row["mean_2"],
                                "difference": row["difference"],
                                "low": row["low"],
                                "high": row["high"],
                                "q": row["q"],
                            },
                        }
                    )
        if covered.min() < 0.8:
            limits.append(
                text(
                    f"群落平均只覆盖了丰度的 {covered.min():.0%}–{covered.max():.0%}：其余基因组没通过质量门槛或核糖体蛋白太少，它们可能恰好是快长或慢长的那些。",
                    f"Community means cover only {covered.min():.0%} to {covered.max():.0%} of the abundance.",
                )
            )
        if labels is None:
            limits.append(
                text(
                    "没有指定分组列（group），只给出了每个样品的群落平均，没有做比较。",
                    "No group column was given, so samples were described but not compared.",
                )
            )
    else:
        limits.append(
            text(
                "没有给基因组丰度和分组表，只算了每个基因组的生长潜力，没有算群落平均，也没有比较各组。",
                "Without abundances and groups, only single genomes were described.",
            )
        )
    if len(kept) > 4:
        rho, p = stats.spearmanr(kept["completeness"], kept["difference_in_cub"])
        if p <= 0.05:
            limits.append(
                text(
                    f"用到的基因组里，完整度和 dCUB 相关（Spearman ρ={rho:.2f}，p={p:.3g}）。可能是不完整的基因组算出来偏高或偏低，"
                    "也可能是慢长的类群本来就更难组装完整，分不开。",
                    f"Completeness and dCUB are correlated among the genomes used (Spearman rho={rho:.2f}, p={p:.3g}).",
                )
            )
    limits[:0] = [
        text(
            "这是“最快能长多快”的潜力，不是土壤里“现在长多快”。土壤中的微生物大多处在饥饿或休眠状态，实际生长速率要测掺入率、同位素或细胞分裂。",
            "This is maximal potential growth, not the growth happening in the soil; actual rates need incorporation or isotope measurements.",
        ),
        text(
            "密码子偏好只在高表达基因明显偏好时才有信号；偏好弱时（dCUB 接近 0）分不出慢到什么程度，gRodon 的作者也指出 5 小时以上的倍增时间分辨不了。",
            "Codon bias saturates: beyond doubling times of about five hours the statistic cannot tell slow from slower.",
        ),
        text(
            "没有给出以小时为单位的倍增时间：那需要 gRodon 用培养数据拟合的模型，本模块不附带。要绝对值请自己运行 gRodon，并对照这里的统计量。",
            "No doubling time in hours is given: that needs gRodon's fitted model, which is not shipped here.",
        ),
    ]
    poor = table[~table["used"]]
    if len(poor):
        listed = "、".join(f"{n}（{r['why_not_used']}）" for n, r in poor.iterrows())
        limits.append(
            text(
                f"没有用的基因组：{listed}。门槛是完整度 ≥ {settings['min_completeness']}%、污染度 ≤ {settings['max_contamination']}%"
                f"（MIMAG 的中等质量标准，Bowers 等 2017），以及至少 {settings['min_ribosomal']} 个核糖体蛋白基因。",
                f"Genomes not used: {listed}.",
            )
        )
        limits.append(
            text(
                "不完整的基因组里没找到某个基因，不能当成它真的没有：少掉的那部分可能正好带着它。",
                "A gene missing from an incomplete genome need not be absent from the organism.",
            )
        )
    figures = [
        (
            draw_genomes(table, out / "genomes"),
            "每个基因组的密码子偏好；dCUB 越低越可能长得快，灰点是没通过质量门槛的",
            "Codon usage of every genome; lower dCUB means faster potential growth",
        )
    ]
    tables = [
        ("genomes.tsv", "每个基因组的统计量、质量和是否用到", "Statistics, quality and use of every genome")
    ]
    if (out / "samples.tsv").is_file():
        tables.append(("samples.tsv", "每个样品的群落加权值", "Community-weighted values of every sample"))
        shown = pd.DataFrame({"Community dCUB": community["weighted_dcub"]}).T
        marks = labels if labels is not None else pd.Series("all samples", index=community.index)
        figures.append(
            (
                contrast.draw_groups(shown, marks, ["Community dCUB"], "Weighted dCUB", out / "community"),
                "每个样品的群落加权 dCUB；越低说明快长的基因组越多",
                "Community-weighted dCUB of every sample; lower means more fast growers",
            )
        )
    else:
        figures.append(
            (
                draw_genomes(table, out / "community"),
                "没有丰度表时，这张图和上一张相同",
                "Without abundances this repeats the figure above",
            )
        )
    if comparison is not None:
        tables.append(("comparison.tsv", "组间比较", "Comparison of groups"))
    c.write_summary(
        out / "summary.json",
        module="growth_potential",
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
        raise SystemExit(f"growth_potential: {error}") from None
