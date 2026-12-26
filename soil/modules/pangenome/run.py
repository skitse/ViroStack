"""The pangenome of a set of related genomes, with the core genome corrected for incompleteness."""

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE)]
import pangenome as p  # noqa: E402

import community as c  # noqa: E402

QUESTION = {
    "zh": "这些基因组共有哪些基因，各自特有哪些，核心基因组有多大（扣掉基因组不完整的影响）？",
    "en": "Which genes do these genomes share, and how large is the core genome once incompleteness is allowed for?",
}
METHOD = {
    "zh": "用 panaroo（strict 模式）把各基因组的注释基因聚成基因家族，得到存在与否的矩阵。"
    "常规划分按基因在多少比例的基因组里出现：core ≥99%、soft core ≥95%、shell ≥15%、其余 cloud。"
    "因为不完整的基因组本来就会漏掉基因，另外算一个校正的核心基因组："
    "若某个基因真的人人都有，它在每个基因组里被看到的概率约等于该基因组的完整度（再乘上注释漏检），"
    "由此得到泊松二项分布，取 5% 下分位数作为“仍可能是核心基因”的最少基因组数。"
    "稀疏曲线用随机顺序加入基因组重复 20 次，开放度按 Heaps 定律拟合（Tettelin 等 2008）。",
    "en": "panaroo (strict) builds the gene presence matrix. Besides the usual bins, a corrected core genome is "
    "estimated: a truly core gene is seen in each genome with about the probability of that genome's completeness, "
    "so the 5% lower quantile of the resulting Poisson binomial gives the fewest genomes a core gene may appear in.",
}
QUALITY_COLUMNS = {
    "genome": ("name", "bin id", "bin_id", "genome", "user_genome", "bin", "mag", "id"),
    "completeness": ("completeness", "completeness (%)", "comp"),
    "contamination": ("contamination", "contamination (%)", "contam"),
}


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


def annotations(folder):
    folder = Path(folder)
    found = {x.name.split(".gff")[0]: x for x in sorted(folder.glob("*.gff*")) if ".gff" in x.name}
    if not found:
        raise c.TableError(f"{folder}: no .gff or .gff3 files")
    return found


def build(files, out, settings):
    """Runs panaroo and returns its gene presence table."""
    work = Path(tempfile.mkdtemp(prefix="panaroo-", dir=out))
    command = [
        "panaroo",
        "-i",
        *[str(x) for x in files],
        "-o",
        str(work),
        "--clean-mode",
        "strict",
        "-c",
        str(settings["identity"]),
        "-t",
        str(int(settings["threads"])),
    ]
    done = subprocess.run(command, capture_output=True, text=True)
    table = work / "gene_presence_absence.csv"
    if done.returncode or not table.is_file():
        tail = (done.stderr or done.stdout).strip().splitlines()[-5:]
        raise SystemExit("pangenome: panaroo failed:\n" + "\n".join(tail))
    presence = p.read_presence(table)
    shutil.rmtree(work, ignore_errors=True)
    return presence


def draw_pangenome(share, fewest, genomes, stem):
    """How many genes are in how many genomes, with both thresholds marked."""
    figure, axis = plt.subplots(figsize=(5, 3.4))
    counts = (share * genomes).round().astype(int)
    axis.hist(counts, bins=np.arange(0.5, genomes + 1.5), color=c.COLOURS[0])
    axis.axvline(genomes * 0.99, color="0.3", lw=1, ls="--")
    axis.annotate("core, 99%", (genomes * 0.99, 0), fontsize=7, rotation=90, va="bottom", ha="right")
    axis.axvline(fewest - 0.5, color=c.COLOURS[1], lw=1.2)
    axis.annotate(
        f"could still be core\nwith incompleteness ({fewest})",
        (fewest - 0.5, 0),
        fontsize=7,
        va="bottom",
        ha="right",
        color=c.COLOURS[1],
    )
    axis.set_xlabel("Genomes a gene is found in", fontsize=8)
    axis.set_ylabel("Genes", fontsize=8)
    axis.tick_params(labelsize=7)
    axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    saved = c.save_figure(figure, stem)
    plt.close(figure)
    return saved[1]


def draw_rarefaction(curve, stem):
    figure, axis = plt.subplots(figsize=(5, 3.4))
    for column, colour, label in (
        ("pangenome", c.COLOURS[0], "All genes"),
        ("core", c.COLOURS[1], "Shared by all"),
    ):
        axis.plot(curve["genomes"], curve[column], color=colour, marker="o", ms=3, label=label)
        axis.fill_between(
            curve["genomes"],
            curve[column] - curve[column + "_sd"],
            curve[column] + curve[column + "_sd"],
            color=colour,
            alpha=0.2,
            lw=0,
        )
    axis.set_xlabel("Genomes used", fontsize=8)
    axis.set_ylabel("Gene families", fontsize=8)
    axis.tick_params(labelsize=7)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(fontsize=7, frameon=False)
    figure.tight_layout()
    saved = c.save_figure(figure, stem)
    plt.close(figure)
    return saved[1]


def main():
    inputs, settings, out = c.start(__file__)
    files = annotations(inputs["annotations"])
    quality = read_quality(inputs["quality"], list(files))
    kept = {
        name: path
        for name, path in files.items()
        if quality.loc[name, "completeness"] >= settings["min_completeness"]
        and quality.loc[name, "contamination"] <= settings["max_contamination"]
    }
    left = [x for x in files if x not in kept]
    limits, findings = [], []
    if len(kept) < 3:
        c.write_summary(
            out / "summary.json",
            module="pangenome",
            question=QUESTION,
            method=METHOD,
            findings=[],
            limits=[
                text(
                    f"只有 {len(kept)} 个基因组通过了质量门槛（完整度 ≥ {settings['min_completeness']}%、"
                    f"污染度 ≤ {settings['max_contamination']}%），泛基因组至少要 3 个才有意义。"
                    "需要更多同一类群的基因组，或者放宽门槛（放宽后核心基因组会被污染和缺失同时影响）。",
                    f"Only {len(kept)} genomes passed the quality thresholds; a pangenome needs at least three.",
                )
            ],
            settings=settings,
            state=c.NOT_APPLICABLE,
        )
        return
    labels, names = None, None
    if inputs["groups"] is not None and settings["group"]:
        groups = pd.read_csv(inputs["groups"], sep="\t", dtype=str, keep_default_na=False)
        groups = groups.set_index(groups.columns[0])
        if settings["group"] not in groups.columns:
            raise c.TableError(f"{inputs['groups']}: no column {settings['group']}")
        labels = groups[settings["group"]].reindex(list(kept))
        if (labels == "").any() or labels.isna().any():
            missing = labels.index[labels.isna() | (labels == "")]
            raise c.TableError(f"{inputs['groups']}: no row for the genomes {', '.join(missing[:5])}")
        names = tuple(dict.fromkeys(labels))
        if len(names) != 2:
            raise c.TableError(
                f"{inputs['groups']}: {settings['group']} must have exactly two groups, not {len(names)}"
            )
    presence = build(list(kept.values()), out, settings)
    presence = presence[[x for x in kept if x in presence.columns]]
    genomes = presence.shape[1]
    share = presence.sum(axis=1) / genomes
    maybe_core, fewest = p.corrected(presence, quality["completeness"], settings["annotation_loss"])
    genes = pd.DataFrame(
        {
            "gene": presence.index,
            "genomes": presence.sum(axis=1).to_numpy(),
            "share_of_genomes": share.to_numpy().round(4),
            "class": p.classify(share).to_numpy(),
            "could_be_core": maybe_core.to_numpy(),
        }
    )
    c.write_table(out / "genes.tsv", genes)
    counts = genes["class"].value_counts()
    core, soft = int(counts.get("core", 0)), int(counts.get("soft_core", 0))
    findings.append(
        {
            "text": text(
                f"{genomes} 个基因组一共有 {len(genes)} 个基因家族：core（≥99% 的基因组里有）{core} 个，"
                f"soft core {soft} 个，shell {int(counts.get('shell', 0))} 个，cloud {int(counts.get('cloud', 0))} 个。"
                f"按完整度校正后，还有 {int(maybe_core.sum())} 个基因不能排除是核心基因"
                f"（似然比检验，5%；只按完整度看，最少要出现在 {fewest} 个基因组里）。两者之差 {int(maybe_core.sum()) - core} 个，"
                "多半是不完整的基因组漏掉了它们，而不是真的缺；但常见的非核心基因也会混在里面，所以这是上界。",
                f"{len(genes)} gene families in {genomes} genomes: {core} core, {soft} soft core, "
                f"{int(counts.get('shell', 0))} shell, {int(counts.get('cloud', 0))} cloud. "
                f"Allowing for incompleteness, {int(maybe_core.sum())} genes cannot be ruled out as core.",
            ),
            "values": {
                "gene_families": len(genes),
                "core": core,
                "soft_core": soft,
                "shell": int(counts.get("shell", 0)),
                "cloud": int(counts.get("cloud", 0)),
                "core_after_correction": int(maybe_core.sum()),
                "fewest_genomes_for_core": fewest,
            },
        }
    )
    curve = p.rarefaction(presence)
    c.write_table(out / "rarefaction.tsv", curve.round(3))
    alpha = p.openness(curve)
    if np.isfinite(alpha):
        # Without a fit there is no exponent, and "n^-nan" must not turn into "the pangenome looks closed"
        said = text(
            f"每加一个基因组，新基因的数量按 n^−{alpha:.2f} 下降。"
            + (
                "小于 1，说明再加基因组还会不断发现新基因（开放的泛基因组）。"
                if alpha < 1
                else "大于 1，说明基因库接近穷尽（封闭的泛基因组）。"
            )
            + f"目前 {genomes} 个基因组远不足以估计基因库的上限。",
            f"New genes per added genome fall as n^-{alpha:.2f}; "
            + (
                "below one, so the pangenome is open."
                if alpha < 1
                else "above one, so the pangenome looks closed."
            ),
        )
    else:
        said = text(
            f"{genomes} 个基因组太少，新基因随基因组数量下降的曲线拟合不出来，说不上这个泛基因组是开放还是封闭的。"
            "rarefaction.tsv 里有曲线本身。",
            f"With {genomes} genomes the curve of new genes could not be fitted, so neither open nor closed "
            "can be said; rarefaction.tsv holds the curve itself.",
        )
    findings.append({"text": said, "values": {"heaps_alpha": alpha, "genomes": genomes}})
    written = {name: p.genes_in_annotation(path) for name, path in kept.items()}
    dropped = sum(written.values()) - int(presence.to_numpy().sum())
    if dropped > 0:
        gone = dropped / max(sum(written.values()), 1)
        limits.append(
            text(
                f"panaroo 的 strict 模式去掉了 {dropped} 个注释基因（占 {gone:.1%}），它们没有进入任何基因家族。"
                "被去掉的多半是只在一个基因组里出现、又没有旁证的基因，所以 cloud 和“只属于某个基因组”的个数是低估的："
                "这里的 0 不等于真的没有独有基因。要看原始的注释基因，请用注释文件本身。",
                f"panaroo (strict) left out {dropped} annotated genes ({gone:.1%}); most of them occur in one genome "
                "only, so the cloud and the genome-specific counts are a lower bound, and zero does not mean none.",
            )
        )
    per_genome = pd.DataFrame(
        {
            "genome": presence.columns,
            "genes": presence.sum(axis=0).to_numpy(),
            "own_genes": (presence.loc[presence.sum(axis=1) == 1]).sum(axis=0).to_numpy(),
            "completeness": quality.loc[presence.columns, "completeness"].to_numpy(),
            "contamination": quality.loc[presence.columns, "contamination"].to_numpy(),
        }
    )
    c.write_table(out / "genomes.tsv", per_genome)
    if genomes > 4:
        rho, pvalue = stats.spearmanr(per_genome["completeness"], per_genome["own_genes"])
        if pvalue <= 0.05:
            limits.append(
                text(
                    f"“只有这个基因组才有的基因”数量和完整度相关（Spearman ρ={rho:.2f}，p={pvalue:.3g}）。"
                    "完整度不同的基因组之间比较特有基因数并不公平。",
                    f"The count of genes unique to a genome is correlated with its completeness (rho={rho:.2f}, p={pvalue:.3g}).",
                )
            )
    comparison = None
    if labels is not None:
        labels = labels.reindex(presence.columns)
        sizes = labels.value_counts()
        if sizes.min() < 3:
            limits.append(
                text(
                    f"{sizes.idxmin()} 只有 {sizes.min()} 个基因组，基因含量的比较几乎没有检验力。",
                    f"{sizes.idxmin()} holds only {sizes.min()} genomes, so the comparison has very little power.",
                )
            )
        comparison = p.enriched(presence, labels, names)
        c.write_table(out / "enriched.tsv", comparison.round(9))
        clear = comparison[comparison["q"] <= 0.05] if not comparison.empty else comparison
        first, second = names
        n1, n2 = int((labels == first).sum()), int((labels == second).sum())
        best = stats.fisher_exact([[n1, 0], [0, n2]]).pvalue
        if not comparison.empty and best * len(comparison) > 0.05:
            limits.append(
                text(
                    f"{n1} 比 {n2} 个基因组时，即使某个基因只在一组里出现，Fisher 检验的 p 最小也只有 {best:.3g}，"
                    f"校正 {len(comparison)} 个基因后不可能达到 q≤0.05。这里没有显著结果不代表两组基因含量相同，"
                    "只代表基因组数量不够；可看 enriched.tsv 里 q 最小的几个基因，但那是线索，不是结论。",
                    f"With {n1} against {n2} genomes the smallest possible p is {best:.3g}, which cannot reach q<=0.05 "
                    f"after adjusting {len(comparison)} genes: no significant result here means too few genomes, not no difference.",
                )
            )
        a = quality.loc[labels.index[labels == first], "completeness"]
        b = quality.loc[labels.index[labels == second], "completeness"]
        shift = stats.mannwhitneyu(a, b).pvalue if min(len(a), len(b)) >= 3 else np.nan
        findings.append(
            {
                "text": text(
                    f"{first} 和 {second} 之间，有 {len(clear)} 个基因家族的出现率差别通过了校正（q≤0.05，Fisher 精确检验）；"
                    f"未校正时 p≤0.05 的有 {int((comparison['p'] <= 0.05).sum()) if not comparison.empty else 0} 个。"
                    + (
                        f"但两组的完整度本身就不同（Mann-Whitney p={shift:.3g}），这些差别可能只是一组组装得更完整。"
                        if np.isfinite(shift) and shift <= 0.05
                        else "两组的完整度没有明显差别，这一点上不至于造成假象。"
                    ),
                    f"{len(clear)} gene families differ in how often the two groups carry them (q<=0.05, Fisher's exact test).",
                ),
                "values": {
                    "groups": list(names),
                    "genes_q_at_most_0.05": len(clear),
                    "completeness_differs_p": None if not np.isfinite(shift) else float(shift),
                },
            }
        )
    wrong = p.false_core_rate(
        p.detection_chance(presence, quality["completeness"], settings["annotation_loss"])
    )
    limits[:0] = [
        text(
            f"校正后的核心基因组是上界：按这些基因组的完整度模拟，真实只存在于一半基因组的基因，仍有 {wrong:.0%} "
            "会通过核心基因的检验。基因组越不完整，这个比例越高。",
            f"The corrected core genome is an upper bound: with these completeness values, {wrong:.0%} of genes that "
            "really are in half of the genomes still pass the core test.",
        ),
        text(
            "核心基因组的大小取决于基因组的完整度，不能和别的研究直接比：这里给出两个数，一个是直接数出来的，"
            "一个是按完整度校正后的上界。真实值在两者之间。",
            "The core genome is reported twice, as counted and as an upper estimate after correcting for completeness.",
        ),
        text(
            "基因家族由序列相似度聚类而成，同一个家族不等于同一个功能，不同家族也可能做同一件事。",
            "Gene families come from sequence clustering: one family is not one function.",
        ),
        text(
            "泛基因组假设这些基因组属于同一个类群。混进别的属、种，核心基因组会迅速缩小；本模块不检查亲缘关系。",
            "A pangenome assumes the genomes belong to one group; this module does not check that.",
        ),
    ]
    if left:
        limits.append(
            text(
                f"没有用的基因组：{'、'.join(left)}（完整度 < {settings['min_completeness']}% 或污染度 > {settings['max_contamination']}%）。"
                "污染的基因组会带进别的类群的基因，把 cloud 撑大。",
                f"Genomes not used: {', '.join(left)}.",
            )
        )
    figures = [
        (
            draw_pangenome(share, fewest, genomes, out / "pangenome"),
            "基因出现在多少个基因组里；右边是核心基因，左边那条线是按完整度校正后的门槛",
            "How many genomes each gene is found in, with both core thresholds",
        ),
        (
            draw_rarefaction(curve, out / "rarefaction"),
            "随基因组数增加，基因家族总数和共有基因数怎么变（阴影是 20 次随机顺序的标准差）",
            "Pangenome and shared genes as genomes are added",
        ),
    ]
    tables = [
        ("genes.tsv", "每个基因家族在多少基因组里、属于哪一类", "Every gene family and its class"),
        (
            "genomes.tsv",
            "每个基因组的基因数、特有基因数和质量",
            "Genes, unique genes and quality of every genome",
        ),
        ("rarefaction.tsv", "稀疏曲线", "Rarefaction curves"),
    ]
    if comparison is not None:
        tables.append(
            ("enriched.tsv", "两组之间出现率不同的基因", "Genes carried at different rates by the two groups")
        )
    c.write_summary(
        out / "summary.json",
        module="pangenome",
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
        raise SystemExit(f"pangenome: {error}") from None
