"""One non-redundant gene catalogue for all samples, and how many reads of each sample fall on every gene."""

import re
import shutil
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
import catalog as g  # noqa: E402
import community as c  # noqa: E402

QUESTION = {
    "zh": "这些土壤里一共有哪些基因，每个样品里各有多少？",
    "en": "Which genes do the samples hold, and how abundant is each of them?",
}
KO = re.compile(r"(?<![A-Za-z0-9])K\d{5}(?!\d)")
LOW = 0.3


def text(zh, en):
    return {"zh": zh, "en": en}


def scale(counts, lengths, totals):
    """(TPM, reads per kilobase of gene and million sequenced reads)."""
    rate = counts.div(lengths / 1000, axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        tpm = rate.div(rate.sum().where(rate.sum() > 0), axis=1) * 1e6
    return tpm, rate / (totals / 1e6)


def read_annotation(path, genes):
    """gene -> its KO numbers; genes may be listed several times, and rows without a KO are left out."""
    known, found, strange = set(genes), {}, 0
    with open(path, encoding="utf-8-sig") as handle:
        for line in handle:
            part = line.rstrip("\n").lstrip("*").strip("\t ").split("\t")
            ids = KO.findall(" ".join(part[1:]))
            if not ids:
                continue
            if part[0] not in known:
                strange += 1
                continue
            found.setdefault(part[0], set()).update(ids)
    if not found:
        raise c.TableError(
            f"{path}: no gene of this catalogue with a KEGG number; annotate catalog.faa of this module with the same input and settings"
        )
    return found, strange


def by_ko(annotation, tpm):
    pairs = [(k, gene) for gene, ids in annotation.items() for k in sorted(ids)]
    table = tpm.loc[[gene for _, gene in pairs]].groupby(np.array([k for k, _ in pairs])).sum()
    return table.rename_axis("ko")


def draw(samples, counts, stem):
    figure, axes = plt.subplots(1, 2, figsize=(7.6, 3.2 + 0.03 * len(samples)), gridspec_kw={"wspace": 0.35})
    y = np.arange(len(samples))
    counted = 100 * samples["reads_counted_share"].to_numpy()
    axes[0].barh(y, counted, color="#0072B2", label="On genes of the catalogue")
    axes[0].barh(y, 100 - counted, left=counted, color="0.85", label="Not counted")
    axes[0].set_yticks(y, samples["sample"], fontsize=8 if len(samples) < 30 else 5)
    axes[0].invert_yaxis()
    axes[0].set(xlim=(0, 100), xlabel="Reads (%)")
    axes[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1), frameon=False, fontsize=8, ncol=1)
    seen = counts.to_numpy() > 0
    rng = np.random.default_rng(1)
    growth = np.array(
        [np.logical_or.accumulate(seen[:, rng.permutation(seen.shape[1])], axis=1).sum(0) for _ in range(20)]
    )
    x = np.arange(1, seen.shape[1] + 1)
    axes[1].fill_between(x, growth.min(axis=0), growth.max(axis=0), color="#0072B2", alpha=0.2, lw=0)
    axes[1].plot(x, growth.mean(axis=0), "o-", color="#0072B2", ms=4)
    axes[1].set(xlabel="Samples", ylabel="Genes detected", ylim=(0, None))
    axes[1].xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
    c.save_figure(figure, stem)
    plt.close(figure)


def main():
    inputs, settings, out = c.start(__file__)
    for name, low, high in (
        ("min_contig", 100, 1e6),
        ("min_gene", 60, 1e5),
        ("identity", 0.5, 1),
        ("coverage", 0.5, 1),
        ("threads", 1, 512),
    ):
        if not isinstance(settings[name], (int, float)) or not low <= settings[name] <= high:
            raise c.TableError(f"{name} must be a number from {low} to {high:g}")
    contigs, reads = g.contig_files(inputs["contigs"]), g.read_files(inputs["reads"])
    for sample, files in reads.items():
        for path in files:
            if g.first_reads(path) and len(files) == 1:
                raise c.TableError(
                    f"{path}: both mates of a pair are in one file; split it into {sample}_1.fastq.gz and {sample}_2.fastq.gz"
                )
            if g.first_reads(path):
                raise c.TableError(
                    f"{path}: reads share one name (the text before the first space); names must be unique"
                )
    pooled = len(contigs) == 1 and set(contigs) != set(reads)
    if not pooled and not set(contigs) & set(reads):
        raise c.TableError(
            f"no sample has both contigs and reads; contigs are named {', '.join(list(contigs)[:3])}, reads {', '.join(list(reads)[:3])}"
        )
    method = text(
        f"用 Pyrodigal 的宏基因组模式在 contig（至少 {settings['min_contig']} bp）上找基因；MMseqs2 把相似度 {settings['identity']:.0%} 以上、"
        f"较短的那个有 {settings['coverage']:.0%} 以上对得上的基因合并成一个；minimap2 把每条 read 比对到合并后的基因，"
        f"read 至少一半落在基因上、相似度至少 {g.MIN_IDENTITY:.0%} 才计数，每条 read 只算给一个基因。",
        f"Genes were predicted by Pyrodigal in metagenome mode on contigs of {settings['min_contig']} bp or more, clustered by MMseqs2 at {settings['identity']:.0%} identity "
        f"over {settings['coverage']:.0%} of the shorter gene, and counted from minimap2 alignments that hold at least half of the read at {g.MIN_IDENTITY:.0%} identity.",
    )
    work = Path(tempfile.mkdtemp(prefix="work_", dir=out))
    try:
        origin, tallies = g.write_contigs(contigs, settings["min_contig"], work / "contigs.fna")
        rows = (
            g.predict(work / "contigs.fna", origin, settings["min_gene"], settings["threads"], work)
            if origin
            else []
        )
        if not rows:
            c.write_summary(
                out / "summary.json",
                module="gene_catalog",
                question=QUESTION,
                method=method,
                findings=[],
                limits=[
                    text(
                        f"在至少 {settings['min_contig']} bp 的 {len(origin)} 条 contig 上没有找到基因。组装可能失败了，或者测序太浅；请先检查组装结果。",
                        f"No genes on {len(origin)} contigs of at least {settings['min_contig']} bp; check the assembly.",
                    )
                ],
                settings=settings,
                state=c.NOT_APPLICABLE,
            )
            return
        genes = pd.DataFrame(rows).set_index("gene", drop=False)
        representative = pd.Series(
            g.cluster(work, settings["identity"], settings["coverage"], settings["threads"])
        )
        genes["represented_by"] = representative.loc[genes.index]
        chosen = set(genes["represented_by"])
        lengths = {}
        for kind in ("fna", "faa"):
            with open(out / f"catalog.{kind}", "w", encoding="ascii") as handle:
                for name, sequence in g.fasta(work / f"all.{kind}"):
                    if name in chosen:
                        handle.write(f">{name}\n{sequence}\n")
                        if kind == "fna":
                            lengths[name] = len(sequence)
        lengths = pd.Series(lengths, name="length")
        index = work / "catalog.mmi"
        g.run(["minimap2", "-x", "sr", "-d", index, out / "catalog.fna"], "indexing the catalogue (minimap2)")
        columns, stats = {}, []
        own = genes["sample"].value_counts()
        for sample, files in reads.items():
            found, total, counted, ambiguous = g.count_reads(index, files, settings["threads"])
            columns[sample] = found
            stats.append(
                {
                    "sample": sample,
                    **tallies.get(
                        sample, {"contigs": np.nan, "contig_bases": np.nan, "short_contigs": np.nan}
                    ),
                    "genes_predicted": own.get(sample, 0) if sample in contigs else np.nan,
                    "genes_detected": len(found),
                    "reads": total,
                    "reads_counted": counted,
                    "reads_counted_share": counted / total,
                    "ambiguous_share_of_counted": ambiguous / counted if counted else np.nan,
                }
            )
    finally:
        shutil.rmtree(work, ignore_errors=True)
    samples = pd.DataFrame(stats)
    counts = pd.DataFrame(columns).reindex(lengths.index).fillna(0).astype(int).rename_axis("gene")
    tpm, per_million = scale(counts, lengths, samples.set_index("sample")["reads"])
    size = genes.groupby("represented_by").agg(
        cluster_size=("gene", "size"), found_in_assemblies=("sample", "nunique")
    )
    described = genes.loc[lengths.index].drop(columns="represented_by").join(lengths).join(size)
    c.write_table(out / "genes.tsv", described)
    c.write_table(
        out / "members.tsv",
        genes[["gene", "represented_by", "sample", "contig", "start", "end", "strand", "partial"]],
    )
    c.write_table(out / "counts.tsv", counts, index=True)
    c.write_table(out / "tpm.tsv", tpm.round(6), index=True)
    c.write_table(out / "per_million_reads.tsv", per_million.round(6), index=True)
    c.write_table(out / "samples.tsv", samples)
    draw(samples, counts, out / "catalog")

    share = samples["reads_counted_share"]
    partial = described["partial"].mean()
    findings = [
        {
            "text": text(
                f"{len(contigs)} 份组装里一共找到 {len(genes)} 个基因，合并相同的以后是 {len(described)} 个；其中 {partial:.0%} 不完整（被 contig 的边缘截断）。",
                f"{len(genes)} genes in {len(contigs)} assemblies form a catalogue of {len(described)}; {partial:.0%} are cut by the end of a contig.",
            ),
            "values": {
                "assemblies": len(contigs),
                "genes": len(genes),
                "catalogue": len(described),
                "partial": partial,
            },
        },
        {
            "text": text(
                f"每个样品有 {share.min():.0%}–{share.max():.0%} 的 read 落在目录里的基因上（中位数 {share.median():.0%}），其余 read 的来源没有包括在这些丰度里。",
                f"{share.min():.0%} to {share.max():.0%} of the reads of a sample fall on the catalogue (median {share.median():.0%}).",
            ),
            "values": {"lowest": share.min(), "median": share.median(), "highest": share.max()},
        },
    ]
    tables = [
        ("genes.tsv", "目录里的每个基因：长度、来自哪条 contig、代表几个基因", "Genes of the catalogue"),
        ("samples.tsv", "每个样品的组装、基因数和比对比例", "Samples: assembly, genes and mapping"),
        ("counts.tsv", "每个基因的原始 read 数（做差异检验用这张）", "Raw read counts"),
        (
            "tpm.tsv",
            "按基因长度和落在目录上的总量标准化（TPM，每个样品合计一百万）",
            "Transcripts-per-million style abundance",
        ),
        (
            "per_million_reads.tsv",
            "按基因长度和全部测序量标准化（每千碱基、每百万条 read）",
            "Reads per kilobase and million sequenced reads",
        ),
        ("members.tsv", "每个预测出的基因归到目录里的哪一个", "Every predicted gene and its representative"),
    ]
    limits = []
    poor = samples[share < LOW]
    if len(poor):
        limits.append(
            text(
                f"{'、'.join(poor['sample'])} 只有不到 {LOW:.0%} 的 read 落在目录上，说明大部分群落没有组装出来（土壤里很常见）。这些样品的结果只代表组装得出来的、丰度较高的微生物。",
                f"Fewer than {LOW:.0%} of the reads of {', '.join(poor['sample'])} are counted: most of the community was not assembled.",
            )
        )
    if share.max() - share.min() > 0.2:
        limits.append(
            text(
                "各样品落在目录上的比例差别很大。TPM 会把每个样品都拉到一百万，看不出这种差别；比较样品时请同时看 per_million_reads.tsv。",
                "Samples differ much in the share of reads counted, which TPM hides; also look at per_million_reads.tsv.",
            )
        )
    alone = [s for s in reads if s not in contigs]
    if alone and not pooled:
        limits.append(
            text(
                f"{'、'.join(alone)} 有测序数据但没有组装结果，只能看到别的样品里也有的基因。",
                f"{', '.join(alone)} have reads but no contigs: genes only they hold are missing.",
            )
        )
    idle = [s for s in contigs if s not in reads]
    if idle and not pooled:
        limits.append(
            text(
                f"{'、'.join(idle)} 有组装结果但没有测序数据，基因进了目录，但没有丰度。",
                f"{', '.join(idle)} have contigs but no reads, so no abundance.",
            )
        )
    doubtful = samples["ambiguous_share_of_counted"].max()
    if doubtful > 0.1:
        limits.append(
            text(
                f"有的样品 {doubtful:.0%} 的计数 read 和几个基因一样像，只能任选一个；很相似的基因之间，丰度不要细分。",
                f"Up to {doubtful:.0%} of counted reads fit several genes equally well and went to one of them.",
            )
        )
    limits += [
        text(
            "测到的基因个数和测序深度有关，各样品之间不能直接比个数。计数为 0 是没有测到，不等于没有。",
            "The number of genes detected depends on depth; zero means not detected.",
        ),
        text(
            "基因是按细菌和古菌的规则预测的。真菌基因有内含子，会被切成几段或漏掉。",
            "Gene prediction follows bacterial and archaeal rules; fungal genes with introns are broken or missed.",
        ),
    ]
    if inputs["annotation"] is not None:
        annotation, strange = read_annotation(inputs["annotation"], lengths.index)
        ko = by_ko(annotation, tpm.fillna(0))
        c.write_table(out / "ko.tsv", ko.round(6), index=True)
        tables.append(
            ("ko.tsv", "KO 丰度表，可以直接交给碳氮磷硫循环模块（名字叫 ko）", "Abundance of KEGG orthologs")
        )
        findings.append(
            {
                "text": text(
                    f"目录里 {len(annotation) / len(described):.0%} 的基因有 KO 注释，合计 {len(ko)} 个 KO。",
                    f"{len(annotation) / len(described):.0%} of the catalogue has a KO, {len(ko)} KOs in all.",
                ),
                "values": {"annotated": len(annotation), "catalogue": len(described), "kos": len(ko)},
            }
        )
        if strange:
            limits.append(
                text(
                    f"注释表里有 {strange} 行的基因编号不在目录里，没有用到；请确认注释的是同一次运行的 catalog.faa。",
                    f"{strange} annotated genes are not in this catalogue.",
                )
            )
    c.write_summary(
        out / "summary.json",
        module="gene_catalog",
        question=QUESTION,
        method=method,
        findings=findings,
        limits=limits,
        tables=[{"file": f, "title": text(zh, en)} for f, zh, en in tables],
        figures=[
            {
                "file": "catalog.png",
                "title": text(
                    "左：各样品落在目录上的 read 比例；右：样品越多，测到的基因越多",
                    "Reads counted per sample, and genes detected as samples are added",
                ),
            }
        ],
        settings=settings,
    )


if __name__ == "__main__":
    try:
        main()
    except c.TableError as error:
        raise SystemExit(f"gene_catalog: {error}") from None
