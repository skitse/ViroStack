"""Carbohydrate-active enzymes: dbCAN annotation, then families and substrates compared between groups."""

import shutil
import sys
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE)]
import cazymes as z  # noqa: E402

import community as c  # noqa: E402
from community import contrast, genes  # noqa: E402

QUESTION = {
    "zh": "降解纤维素、半纤维素、几丁质、果胶和木质素的基因有多少，各组一样吗？",
    "en": "How abundant are genes for breaking down cellulose, hemicellulose, chitin, pectin and lignin, and do groups differ?",
}
METHOD = {
    "zh": "用 dbCAN 的三种方法（两套 HMM 和 DIAMOND）找碳水化合物活性酶，至少两种方法都找到的才算；同一个基因在每个家族只计一次。"
    "只作用于一类底物的家族按家族归类；能作用于几类底物的家族，只有 dbCAN-sub 的亚家族明确指向其中一类时才归类，否则单独列出。"
    "组间在 log2 丰度上比较：有共同区组时配对，否则用 Welch t 检验，p 值做 Benjamini-Hochberg 校正。",
    "en": "Enzymes are those found by at least two of dbCAN's three methods. Families with one substrate are assigned by family, others only when "
    "dbCAN-sub points to one of their substrates. Groups are compared on log2 abundance, paired within blocks or by Welch's test, with Benjamini-Hochberg adjustment.",
}
CHINESE = dict(zip(z.SUBSTRATES, ("纤维素", "半纤维素", "几丁质", "果胶", "木质素")))


def text(zh, en):
    return {"zh": zh, "en": en}


def main():
    inputs, settings, out = c.start(__file__)
    abundance = c.read_abundance(inputs["gene_abundance"])
    groups = c.read_groups(inputs["groups"], abundance.columns)
    if inputs["cazymes"]:
        overview = inputs["cazymes"]
    elif inputs["proteins"] and inputs["cazyme_database"]:
        with tempfile.TemporaryDirectory() as work:
            made = z.annotate(inputs["proteins"], inputs["cazyme_database"], work, settings["threads"])
            overview = shutil.copyfile(made, out / "overview.tsv")
    else:
        raise c.TableError(
            "give either cazymes (dbCAN's overview.tsv), or proteins together with cazyme_database"
        )
    calls = z.read_overview(overview)
    kept = calls[calls["families"].str.len() > 0]
    single = int((calls["tools"] == 1).sum())

    def give_up(zh, en):
        c.write_summary(
            out / "summary.json",
            module="cazymes",
            question=QUESTION,
            method=METHOD,
            findings=[],
            limits=[text(zh, en)],
            settings=settings,
            state=c.NOT_APPLICABLE,
        )

    if kept.empty:
        return give_up(
            f"没有一个基因被至少两种方法认定为碳水化合物活性酶（只有一种方法找到的有 {single} 个）。请检查三种方法是不是都运行了，蛋白序列是不是完整。",
            f"No gene was called by two methods ({single} by one); check that all three methods were run.",
        )
    shared, limits = genes.match(list(kept.index), abundance, "dbCAN table")
    values, unit, more = genes.normalise(
        abundance, genes.read_ko(inputs["gene_ko"]) if inputs["gene_ko"] else None
    )
    zh_unit, en_unit = genes.UNITS[unit]
    kept = kept.loc[shared]
    families, sure, possible, detail = z.tabulate(kept, values, z.read_substrates())
    detail["methods"] = detail["gene"].map(kept["tools"])
    c.write_table(out / "genes.tsv", detail)
    c.write_table(out / "families.tsv", families.round(9).rename_axis("family").reset_index())
    both = pd.concat({"assigned": sure, "assigned or possible": possible}, names=["counted", "substrate"])
    c.write_table(out / "substrates.tsv", both.round(9).reset_index())

    found = [p for p in z.SUBSTRATES if sure.loc[p].sum() > 0]
    comparisons, findings = [], []
    if found:
        result, labels, said, notes = contrast.run(
            sure.loc[found], groups, settings, CHINESE, "降解基因大类", "substrates"
        )
        findings += said
        limits += notes
        comparisons.append(("substrate", result))
    result, labels, said, notes = contrast.run(families, groups, settings, {}, "家族", "families")
    findings += said
    limits += [n for n in notes if n not in limits]
    comparisons.append(("family", result))
    comparisons = [(level, frame) for level, frame in comparisons if frame is not None]
    if comparisons:
        merged = pd.concat([frame.assign(level=level) for level, frame in comparisons])
        merged.insert(0, "level", merged.pop("level"))
        c.write_table(out / "comparison.tsv", merged.round(9))
    shares = []
    for p in z.SUBSTRATES:
        low, high = sure.loc[p].mean(), possible.loc[p].mean()
        if high > 0:
            shares.append((p, low, high))
    findings.append(
        {
            "text": text(
                "各类底物的降解基因（所有样品平均，"
                + zh_unit
                + "）："
                + "；".join(
                    f"{CHINESE[p]} {low:.3g}"
                    + (f"，算上归不准的最多 {high:.3g}" if high > low * 1.001 else "")
                    for p, low, high in shares
                )
                + "。",
                f"Mean abundance ({en_unit.lower()}), with the upper bound when ambiguous families count: "
                + "; ".join(f"{p} {low:.3g} to {high:.3g}" for p, low, high in shares)
                + ".",
            ),
            "values": {p: {"assigned": low, "with_ambiguous": high} for p, low, high in shares},
        }
    )
    top = families.mean(axis=1).sort_values(ascending=False, kind="stable")[:5]
    findings.append(
        {
            "text": text(
                f"共有 {len(kept)} 个碳水化合物活性酶基因、{len(families)} 个家族，最多的是 "
                + "、".join(f"{k}（{v:.3g}）" for k, v in top.items())
                + "。",
                f"{len(kept)} genes of {len(families)} families; most abundant: {', '.join(top.index)}.",
            ),
            "values": {"genes": len(kept), "families": len(families), "top": top.to_dict()},
        }
    )
    unclear = detail[detail["substrates"].str.contains(";")]
    if len(unclear):
        names = list(dict.fromkeys(z.main_family(f) for f in unclear["family"]))
        limits.append(
            text(
                f"有 {unclear['gene'].nunique()} 个基因所在的家族能作用于几类底物，归不准，没有算进任何一类：{'、'.join(names[:12])}。它们的可能去向在 genes.tsv 里。",
                f"{unclear['gene'].nunique()} genes of families with several substrates were not assigned: {', '.join(names[:12])}.",
            )
        )
    none = [p for p in z.SUBSTRATES if possible.loc[p].sum() == 0]
    if none:
        limits.append(
            text(
                f"没有测到降解{'、'.join(CHINESE[p] for p in none)}的基因。可能是测序或组装不够深，不能说土壤里没有。",
                f"No genes for {', '.join(none)}; deeper sequencing might find them.",
            )
        )
    if possible.loc["lignin"].sum() > 0:
        limits.append(
            text(
                "木质素这一类要特别小心：细菌的 AA1、AA2 多数是普通的多铜氧化酶和过氧化氢酶-过氧化物酶，不降解木质素；真正的木质素过氧化物酶主要来自担子菌。",
                "Bacterial AA1 and AA2 enzymes are mostly ordinary oxidases and catalase-peroxidases, not lignin degraders.",
            )
        )
    if single:
        limits.append(
            text(
                f"另有 {single} 个基因只被一种方法找到，按 dbCAN 的建议没有采用。",
                f"{single} genes found by one method only were left out, as dbCAN advises.",
            )
        )
    limits[:0] = [
        text(
            "有基因不代表正在降解：表达、分泌和底物供应都会影响实际速率。要说降解强弱，需要测酶活、转录或残体分解速率。",
            "Genes show potential, not decomposition; rates need enzyme assays, transcripts or litter loss.",
        ),
        text(
            "各类底物不要相加：一个基因可以有几个结构域，在每一类里各计一次。只起结合作用的 CBM 和合成多糖的 GT 不算降解。",
            "Substrates must not be summed; binding modules and glycosyltransferases do not count as degrading.",
        ),
    ]
    limits += more
    figures = []
    if found:
        file = contrast.draw_groups(
            sure.loc[found], labels, [p.capitalize() for p in found], en_unit, out / "substrates", columns=5
        )
        figures.append(
            (
                file,
                "按底物合计的降解基因丰度；每个点是一个样品，横线是组平均",
                "Genes by substrate; points are samples, lines are means",
            )
        )
    shown = families.loc[families.mean(axis=1).sort_values(ascending=False, kind="stable").index[:40]]
    file = contrast.draw_heatmap(shown, list(labels), list(shown.index), out / "families", "family")
    figures.append(
        (
            file,
            "丰度最高的家族（最多 40 个）在每个样品里的相对高低",
            "Up to 40 most abundant families, relative to their mean",
        )
    )
    tables = [
        (
            "substrates.tsv",
            "按底物合计的丰度：能归准的，以及算上归不准的上限",
            "Abundance by substrate: assigned, and the upper bound",
        ),
        ("families.tsv", "每个家族在每个样品里的丰度", "Abundance of every family"),
        (
            "genes.tsv",
            "每个基因的家族、可能的底物和依据",
            "Families, possible substrates and basis of every gene",
        ),
    ]
    if settings["group"]:
        skip = [settings["group"], settings["block"]]
        limits += c.repeats_limit(groups, c.group_labels(groups, settings["group"]), skip, "差别")
    if comparisons:
        tables.insert(1, ("comparison.tsv", "组间比较", "Comparison of groups"))
    if not inputs["cazymes"]:
        tables.append(("overview.tsv", "dbCAN 的原始结果", "Overview table of dbCAN"))
    c.write_summary(
        out / "summary.json",
        module="cazymes",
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
        raise SystemExit(f"cazymes: {error}") from None
