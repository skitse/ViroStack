"""Relative abundance of the main taxa per sample and per group."""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import community as c  # noqa: E402

UNCLASSIFIED, OTHER = "Unclassified", "Other"
SPREAD = 30.0  # percentage points between the lowest and the highest sample of a group: worth saying


def compose(abundance, taxonomy, rank, top):
    """Taxa x samples in percent of ALL reads: unclassified and minor taxa stay in, so columns sum to 100."""
    if rank not in taxonomy.columns:
        raise c.TableError(f"taxonomy table has no rank {rank!r}; it has: {', '.join(taxonomy.columns)}")
    absent = abundance.index.difference(taxonomy.index)
    if len(absent):
        raise c.TableError(f"taxonomy table has no row for {len(absent)} features, first {absent[0]!r}")
    taxa = taxonomy.loc[abundance.index, rank]
    taxa = taxa.where(~taxa.isin(c.MISSING), UNCLASSIFIED)
    share = abundance.div(abundance.sum()) * 100
    share = share.groupby(taxa.to_numpy()).sum()
    named = share.drop(index=UNCLASSIFIED, errors="ignore")
    # Ties are settled by name, so that the same table always gives the same figure.
    order = named.assign(mean=named.mean(axis=1), taxon=named.index).sort_values(
        ["mean", "taxon"], ascending=[False, True]
    )
    keep = list(order.index[:top])
    result = share.loc[keep].copy()
    rest = [name for name in named.index if name not in keep]
    if rest:
        result.loc[OTHER] = share.loc[rest].sum()
    if UNCLASSIFIED in share.index:
        result.loc[UNCLASSIFIED] = share.loc[UNCLASSIFIED]
    result.index.name = rank
    return result


def draw(table, labels, stem):
    names = list(dict.fromkeys(labels))
    samples = [s for name in names for s in labels.index[labels == name]]
    colours = plt.get_cmap("tab20").colors
    figure, axis = plt.subplots(figsize=(max(5.0, 0.32 * len(samples) + 3), 4.2))
    base = 0
    for i, taxon in enumerate(table.index):
        colour = {OTHER: "#BDBDBD", UNCLASSIFIED: "#E6E6E6"}.get(taxon, colours[i % 20])
        height = table.loc[taxon, samples].to_numpy()
        axis.bar(range(len(samples)), height, bottom=base, width=0.92, color=colour, label=taxon)
        base = base + height
    start = 0
    for name in names:
        size = int((labels == name).sum())
        axis.text(start + size / 2 - 0.5, 102, name, ha="center", va="bottom")
        if start:
            axis.axvline(start - 0.5, color="white", linewidth=3)
        start += size
    axis.set(ylim=(0, 100), xlim=(-0.6, len(samples) - 0.4), ylabel="Relative abundance (%)")
    axis.set_xticks(range(len(samples)), samples, rotation=90, fontsize=8)
    axis.spines[["top", "right"]].set_visible(False)
    handles, taxa = axis.get_legend_handles_labels()
    axis.legend(
        handles[::-1], taxa[::-1], bbox_to_anchor=(1.01, 1), loc="upper left", frameon=False, fontsize=8
    )
    files = c.save_figure(figure, stem)
    plt.close(figure)
    return files


def main(argv=None):
    inputs, settings, out = c.start(__file__, argv)
    abundance = c.read_abundance(inputs["abundance"])
    labels = c.group_labels(c.read_groups(inputs["groups"], abundance.columns), settings["group"])
    table = compose(abundance, c.read_labels(inputs["taxonomy"]), settings["rank"], settings["top"])
    means = table.T.groupby(labels, sort=False).mean().T
    c.write_table(out / "composition.tsv", table, index=True)
    c.write_table(out / "group_means.tsv", means, index=True)
    figures = draw(table, labels, out / "composition")

    findings, uneven = [], []
    for name in means.columns:
        first = means[name].drop([OTHER, UNCLASSIFIED], errors="ignore").sort_values(ascending=False).head(3)
        here = table.loc[:, (labels == name).to_numpy()]
        spans = {taxon: (here.loc[taxon].min(), here.loc[taxon].max()) for taxon in first.index}
        zh = "、".join(
            f"{taxon}（平均 {value:.1f}%，各样品 {spans[taxon][0]:.1f}–{spans[taxon][1]:.1f}%）"
            for taxon, value in first.items()
        )
        en = ", ".join(
            f"{taxon} ({value:.1f}% on average, {spans[taxon][0]:.1f}-{spans[taxon][1]:.1f}% across samples)"
            for taxon, value in first.items()
        )
        findings.append(
            {
                "text": {
                    "zh": f"{name} 组平均占比最高的是 {zh}。",
                    "en": f"Highest mean share in {name}: {en}.",
                },
                "values": {
                    "group": name,
                    **first.to_dict(),
                    "lowest": {t: v[0] for t, v in spans.items()},
                    "highest": {t: v[1] for t, v in spans.items()},
                },
            }
        )
        uneven += [
            f"{name} 组的 {taxon}（{low:.1f}–{high:.1f}%）"
            for taxon, (low, high) in spans.items()
            if high - low >= SPREAD and here.shape[1] > 1
        ]
    limits = []
    if uneven:
        limits.append(
            {
                "zh": f"组内样品之间差得很大：{'、'.join(uneven[:4])}。平均值代表不了每个样品，"
                "看图上的每一根柱子更准；这样的平均值也容易被一两个样品带偏。",
                "en": "Samples within a group differ widely ("
                + "; ".join(uneven[:4])
                + "), so the mean does not stand for every sample.",
            }
        )
    limits += [
        {
            "zh": "这里只描述组成，没有做检验；组间差异是否可靠要看差异分析。",
            "en": "This describes composition only; whether groups differ is tested in the differential analysis.",
        }
    ]
    if UNCLASSIFIED in table.index and table.loc[UNCLASSIFIED].mean() > 30:
        share = table.loc[UNCLASSIFIED].mean()
        limits.append(
            {
                "zh": f"平均有 {share:.1f}% 的丰度在这个等级没有分类结果，占比只能说明已分类的部分。",
                "en": f"On average {share:.1f}% of abundance has no name at this rank.",
            }
        )
    c.write_summary(
        out / "summary.json",
        module="composition",
        question={
            "zh": "每个样品里主要是哪些类群，各组之间看起来有什么不同？",
            "en": "Which taxa make up each sample, and how do the groups look side by side?",
        },
        method={
            "zh": f"每个样品的丰度除以该样品总丰度，按 {settings['rank']} 汇总；未分类的保留在分母里。",
            "en": f"Abundance as a share of each sample's total, summed by {settings['rank']}; "
            "unclassified features stay in the denominator.",
        },
        findings=findings,
        limits=limits,
        tables=[
            {
                "file": "composition.tsv",
                "title": {"zh": "各样品的类群占比（%）", "en": "Share per sample (%)"},
            },
            {
                "file": "group_means.tsv",
                "title": {"zh": "各组平均占比（%）", "en": "Mean share per group (%)"},
            },
        ],
        figures=[{"file": figures[1], "title": {"zh": "群落组成", "en": "Community composition"}}],
        settings=settings,
    )


if __name__ == "__main__":
    try:
        main()
    except c.TableError as error:
        raise SystemExit(f"composition: {error}") from None
