"""Features that differ between groups: two methods of different principle, and what both of them say."""

import subprocess
import sys
import tempfile
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
import community as c  # noqa: E402

QUESTION = {
    "zh": "哪些类群或功能在各组之间不一样多，差几倍？",
    "en": "Which taxa or functions differ in abundance between groups, and by how much?",
}
BOTH, ONE_LINDA, ONE_ALDEX, NEITHER = "both", "linda_only", "aldex2_only", "neither"
FILTERED = "not_tested"
UNITS = "independent units"


class Unsuited(Exception):
    """The data cannot answer the question: (zh, en)."""


def merge_repeats(counts, frame, block):
    """Samples of one group in one block are repeats, not replicates: add their counts to one unit.

    Numeric columns are averaged. Returns counts, frame and how many samples went into merged units.
    """
    if not block:
        return counts, frame, 0
    keys = list(zip(frame["group"], frame["block"]))
    if len(set(keys)) == len(keys):
        return counts, frame, 0
    members = {}
    for sample, key in zip(frame.index, keys):
        members.setdefault(key, []).append(sample)
    units = {f"{g}|{b}": samples for (g, b), samples in members.items()}
    merged = pd.DataFrame({unit: counts[samples].sum(axis=1) for unit, samples in units.items()})
    rows = {}
    for unit, samples in units.items():
        part = frame.loc[samples]
        row = {}
        for name in frame.columns:
            if part[name].dtype == float:
                row[name] = part[name].mean()
            elif part[name].nunique(dropna=False) > 1:
                raise c.TableError(f"covariate {name!r} differs between repeated samples of {unit}")
            else:
                row[name] = part[name].iloc[0]
        rows[unit] = row
    table = pd.DataFrame.from_dict(rows, orient="index")[list(frame.columns)]
    return merged, table, sum(len(s) for s in units.values() if len(s) > 1)


def design_frame(groups, settings):
    """group, block and covariates, one row per sample, before anything is left out."""
    frame = pd.DataFrame({"group": c.group_labels(groups, settings["group"])})
    if settings["block"]:
        frame["block"] = c.group_labels(groups, settings["block"])
    for name in settings["covariates"]:
        if name not in groups.columns:
            raise c.TableError(f"groups table has no column {name!r}; it has: {', '.join(groups.columns)}")
        if name in (settings["group"], settings["block"]):
            raise c.TableError(f"{name!r} is already the group or the block; take it out of covariates")
        text = groups[name].where(~groups[name].isin(c.MISSING))
        numbers = pd.to_numeric(text, errors="coerce")
        numeric = numbers.notna().sum() == text.notna().sum()
        frame[f"covariate {name}"] = numbers.astype(float) if numeric else text.astype(object)
    return frame


def informative(frame):
    """Units that take part in a comparison: with blocks across groups, those whose block has two groups."""
    if "block" not in frame:
        return frame
    spans = frame.groupby("block")["group"].transform("nunique") > 1
    return frame[spans]


def prepare(counts, frame, settings):
    """(counts, design, notes): units, enough of them, in a design where the group effect can be estimated."""
    notes = []
    covariates = [n for n in frame.columns if n.startswith("covariate ")]
    absent = list(frame.index[frame[covariates].isna().any(axis=1)]) if covariates else []
    if absent:
        notes.append(
            (
                f"样品 {'、'.join(absent)} 的协变量有缺失，没有参加检验。",
                f"Left out for a missing covariate: {', '.join(absent)}.",
            )
        )
        frame = frame.drop(index=absent)
        counts = counts[frame.index]
    counts, frame, repeats = merge_repeats(counts, frame, "block" in frame)
    if repeats:
        notes.append(
            (
                f"{repeats} 个样品是同一区组同一组的重复取样，已合并计数；检验的单位是 {len(frame)} 个独立样品。",
                f"{repeats} repeated samples were merged; {len(frame)} {UNITS} were tested.",
            )
        )
    if "block" in frame and not (frame.groupby("block")["group"].nunique() > 1).any():
        frame = frame.drop(columns="block")  # every block belongs to one group: the blocks are the units
    names = list(dict.fromkeys(frame["group"]))
    while True:
        used = informative(frame)
        sizes = {name: int((used["group"] == name).sum()) for name in names}
        small = [n for n in names if sizes[n] < settings["min_units"]]
        if not small:
            break
        names = [n for n in names if n not in small]
        listed = "、".join(f"{n}（{sizes[n]} 个）" for n in small)
        notes.append(
            (
                f"{listed}能用来比较的独立样品不到 {settings['min_units']} 个，没有参加检验。",
                f"Not tested, fewer than {settings['min_units']} {UNITS}: "
                + ", ".join(f"{n} ({sizes[n]})" for n in small)
                + ".",
            )
        )
        frame = frame[frame["group"].isin(names)]
    if len(names) < 2:
        raise Unsuited(
            [
                *notes,
                (
                    f"至少要两个组、每组 {settings['min_units']} 个以上独立样品才能检验。请增加独立的样地或小区，"
                    "同一块地多取几个样不算。",
                    f"Needs two groups with at least {settings['min_units']} {UNITS} each.",
                ),
            ]
        )
    frame = used
    model = pd.get_dummies(frame, drop_first=True, dtype=float)
    model.insert(0, "one", 1.0)
    rank = np.linalg.matrix_rank((model / model.abs().max().replace(0, 1)).to_numpy())
    if rank < model.shape[1]:
        raise Unsuited(
            [
                (
                    "分组和协变量或区组重合（知道一个就知道另一个），分不清差异来自哪一个。请去掉重合的协变量，"
                    "或补充能把两者分开的样品。",
                    "The groups coincide with a covariate or the blocks, so their effects cannot be told apart.",
                )
            ]
        )
    left = len(frame) - rank
    if left < 3:
        raise Unsuited(
            [
                (
                    f"{len(frame)} 个独立样品要估计 {rank} 个量，只剩 {left} 个自由度，至少要 3 个。请减少协变量或增加样品。",
                    f"{len(frame)} {UNITS} for {rank} coefficients leave {left} degrees of freedom; 3 are needed.",
                )
            ]
        )
    return counts[frame.index], frame, notes


def keep_features(counts, min_prevalence):
    """Detected in enough units, whatever their group: the rule must not look at the comparison."""
    needed = max(3, int(np.ceil(min_prevalence * counts.shape[1] - 1e-9)))
    return (counts > 0).sum(axis=1) >= needed, needed


def write_job(folder, counts, frame, pairs):
    """Files for fit.R; groups, blocks and covariates get plain names, so that no label can break a formula."""
    codes = {name: f"g{i}" for i, name in enumerate(dict.fromkeys(frame["group"]))}
    design = pd.DataFrame({"group": frame["group"].map(codes)})
    for i, name in enumerate(n for n in frame.columns if n != "group"):
        column = frame[name]
        if column.dtype != float:
            column = column.map({v: f"v{k}" for k, v in enumerate(dict.fromkeys(column))})
        design[f"x{i}"] = column
    plain = counts.astype(int)
    plain.index = [f"f{i}" for i in range(len(plain))]
    plain.columns = design.index = [f"s{i}" for i in range(plain.shape[1])]
    c.write_table(folder / "counts.tsv", plain, index=True)
    c.write_table(folder / "design.tsv", design, index=True)
    table = pd.DataFrame([(codes[a], codes[b]) for a, b in pairs], columns=["numerator", "denominator"])
    c.write_table(folder / "pairs.tsv", table)


def fit(folders, seed, mc_samples):
    command = ["Rscript", str(HERE / "fit.R"), str(seed), str(mc_samples), *map(str, folders)]
    done = subprocess.run(command, capture_output=True, text=True)
    if done.returncode:
        raise RuntimeError(f"R stopped:\n{done.stderr[-1500:]}")


def read_job(folder, counts, frame, alpha):
    """The fits with adjusted p values, and what the two methods say together."""
    result = pd.read_csv(folder / "result.tsv", sep="\t")
    names = list(dict.fromkeys(frame["group"]))
    result["feature"] = counts.index[result["feature"].str[1:].astype(int)]
    for column in ("numerator", "denominator"):
        result[column] = [names[int(v[1:])] for v in result[column]]
    # One family: every feature of every comparison.
    result["linda_q"] = c.adjust_pvalues(result["linda_p"])
    result["aldex2_q"] = c.adjust_pvalues(result["aldex2_p"])
    linda, aldex = result["linda_q"] <= alpha, result["aldex2_q"] <= alpha
    same = np.sign(result["linda_log2fc"]) == np.sign(result["aldex2_log2fc"])
    result["support"] = np.select(
        [linda & aldex & same, linda & ~aldex, aldex & ~linda], [BOTH, ONE_LINDA, ONE_ALDEX], NEITHER
    )
    return result


def names_of(features, taxonomy):
    """'OTU1 (Genus)': the lowest rank that has a name."""
    if taxonomy is None:
        return {f: f for f in features}
    known = taxonomy.reindex(features)
    known = known.where(~known.isin(c.MISSING))
    lowest = known.ffill(axis=1).iloc[:, -1]
    return {f: f if pd.isna(v) else f"{f} ({v})" for f, v in lowest.items()}


def draw(result, pairs, names, stem, alpha):
    """One row per comparison: every tested feature, and the fold changes both methods support."""
    figure, axes = plt.subplots(
        len(pairs), 2, figsize=(10.5, 4.3 * len(pairs)), squeeze=False, width_ratios=[1, 1.05]
    )
    looks = [
        (NEITHER, "#BDBDBD", "o", "Neither method"),
        (ONE_LINDA, "#E69F00", "^", "LinDA only"),
        (ONE_ALDEX, "#56B4E9", "s", "ALDEx2 only"),
        (BOTH, "#D55E00", "D", "Both methods"),
    ]
    for (left, right), (a, b) in zip(axes, pairs):
        part = result[(result["numerator"] == a) & (result["denominator"] == b)]
        for support, colour, mark, label in looks:
            some = part[part["support"] == support]
            height = -np.log10(some[["linda_q", "aldex2_q"]].max(axis=1))
            left.scatter(
                some["linda_log2fc"],
                height,
                c=colour,
                marker=mark,
                s=22,
                linewidths=0,
                label=f"{label} ({len(some)})",
            )
        left.axhline(-np.log10(alpha), color="black", linewidth=0.8, linestyle="--")
        left.axvline(0, color="black", linewidth=0.5)
        left.set(
            xlabel="log2 fold change (LinDA)",
            ylabel="$-$log10 adjusted p (larger of the two)",
            title=f"{a} vs {b}",
        )
        left.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncols=2)
        best = part[part["support"] == BOTH]
        best = best.reindex(best["linda_log2fc"].abs().sort_values(ascending=False, kind="stable").index)
        top = best.head(15).sort_values("linda_log2fc", kind="stable")
        if len(top):
            y = range(len(top))
            colours = np.where(top["linda_log2fc"] > 0, "#D55E00", "#0072B2")
            right.hlines(y, top["log2fc_low"], top["log2fc_high"], color=colours, linewidth=1.5)
            right.scatter(top["linda_log2fc"], y, color=colours, s=26, zorder=3)
            right.set_yticks(y, [names[f] for f in top["feature"]], fontsize=8)
            right.set_ylim(-0.7, len(top) - 0.3)
            right.axvline(0, color="black", linewidth=0.8)
            more = f", top 15 of {len(best)}" if len(best) > 15 else ""
            right.set(
                xlabel="log2 fold change, 95% CI",
                title=f"Both methods{more} (right: higher in {a})",
            )
        else:
            right.text(0.5, 0.5, "No feature is supported by both methods", ha="center", va="center")
            right.set_axis_off()
        for axis in (left, right):
            axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout(h_pad=2.5, w_pad=2)
    files = c.save_figure(figure, stem)
    plt.close(figure)
    return files


def blank_figure(stem):
    figure, axis = plt.subplots(figsize=(6, 2))
    axis.text(0.5, 0.5, "Not applicable to these data", ha="center", va="center")
    axis.set_axis_off()
    c.save_figure(figure, stem)
    plt.close(figure)


def times(log2fc):
    """A fold change people can read: '4.0 倍' or '1/4.0'."""
    return f"{2**log2fc:.1f} 倍" if log2fc >= 0 else f"1/{2**-log2fc:.1f}"


def finding(part, a, b, names, alpha):
    tested = part[part["support"] != FILTERED]
    best = tested[tested["support"] == BOTH]
    up, down = int((best["linda_log2fc"] > 0).sum()), int((best["linda_log2fc"] < 0).sum())
    single = int(tested["support"].isin([ONE_LINDA, ONE_ALDEX]).sum())
    values = {"numerator": a, "denominator": b, "tested": len(tested), "both": len(best), "higher": up}
    values |= {"lower": down, "one_method": single, "alpha": alpha}
    if len(best) == 0:
        zh = f"{a} 和 {b} 相比：检验了 {len(tested)} 个特征，没有一个得到两种方法共同支持。这说明没有找到，不说明两组相同。"
        en = f"{a} vs {b}: none of {len(tested)} features is supported by both methods; this is not evidence of equality."
    else:
        row = best.loc[best["linda_log2fc"].abs().idxmax()]
        size, low, high = row["linda_log2fc"], row["log2fc_low"], row["log2fc_high"]
        zh = (
            f"{a} 和 {b} 相比：检验了 {len(tested)} 个特征，两种方法都支持有差异的有 {len(best)} 个，其中 {up} 个在 {a} "
            f"更多，{down} 个更少。变化最大的是 {names[row['feature']]}，{a} 约为 {b} 的 {times(size)}"
            f"（95% 区间 {times(low)} 到 {times(high)}）。"
        )
        en = (
            f"{a} vs {b}: {len(best)} of {len(tested)} features are supported by both methods, {up} higher and "
            f"{down} lower in {a}. The largest change is {names[row['feature']]}, log2 fold change {size:.2f} "
            f"(95% CI {low:.2f} to {high:.2f})."
        )
        values |= {"feature": row["feature"], "log2fc": size, "low": low, "high": high}
    if single:
        zh += f"另有 {single} 个只有一种方法支持，证据不够，不作为结论。"
        en += f" Another {single} are supported by one method only and are not conclusions."
    return {"text": {"zh": zh, "en": en}, "values": values}


def describe(counts, frame):
    """Prevalence and mean share per group, of every feature, tested or not."""
    share = counts / counts.sum() * 100
    result = {}
    for name in dict.fromkeys(frame["group"]):
        units = frame.index[frame["group"] == name]
        result[name] = pd.DataFrame(
            {"prevalence": (counts[units] > 0).mean(axis=1), "mean_percent": share[units].mean(axis=1)}
        )
    return result


def analyse(counts, frame, settings, folder):
    """The whole table: one row per comparison and feature, filtered features included."""
    kept, needed = keep_features(counts, settings["min_prevalence"])
    if kept.sum() < 10:
        raise Unsuited(
            [
                (
                    f"只有 {int(kept.sum())} 个特征在至少 {needed} 个独立样品里测到，少于 10 个。这两种方法要靠多数特征没变来"
                    "找基准，特征太少时结果不可信。",
                    f"Only {int(kept.sum())} features are detected in {needed} {UNITS}; at least 10 are needed.",
                )
            ]
        )
    depth = counts[kept].sum()
    if (depth == 0).any():
        raise Unsuited(
            [
                (
                    f"样品 {'、'.join(depth.index[depth == 0])} 过滤后没有剩下任何计数，请检查这些样品。",
                    f"No counts are left after filtering in {', '.join(depth.index[depth == 0])}.",
                )
            ]
        )
    names = list(dict.fromkeys(frame["group"]))
    reference = settings["reference"]
    if reference and reference not in names:
        raise Unsuited(
            [
                (
                    f"对照组 {reference} 不在能检验的组里；有的是 {'、'.join(names)}。",
                    f"The reference group {reference} is not among the groups tested.",
                )
            ]
        )
    pairs = (
        [(n, reference) for n in names if n != reference]
        if reference
        else [(b, a) for a, b in combinations(names, 2)]
    )
    write_job(folder, counts[kept], frame, pairs)
    fit([folder], settings["seed"], settings["mc_samples"])
    result = read_job(folder, counts[kept], frame, settings["alpha"])
    about = describe(counts, frame)
    tables = []
    for a, b in pairs:
        part = result[(result["numerator"] == a) & (result["denominator"] == b)].set_index("feature")
        part = part.reindex(counts.index)
        part["numerator"], part["denominator"] = a, b
        part["support"] = part["support"].fillna(FILTERED)
        for side, name in (("numerator", a), ("denominator", b)):
            part[f"{side}_prevalence"] = about[name]["prevalence"]
            part[f"{side}_mean_percent"] = about[name]["mean_percent"]
        tables.append(part.reset_index(names="feature"))
    return pd.concat(tables, ignore_index=True), pairs, kept, needed


COLUMNS = ["feature", "name", "numerator", "denominator", "support", "log2fc", "log2fc_low", "log2fc_high"]
COLUMNS += ["linda_p", "linda_q", "aldex2_log2fc", "aldex2_p", "aldex2_q", "numerator_prevalence"]
COLUMNS += ["denominator_prevalence", "numerator_mean_percent", "denominator_mean_percent"]


def method_text(settings, needed, zeros, blocked):
    adjusted = [*settings["covariates"], *([settings["block"]] if blocked else [])]
    zh = (
        f"用 LinDA（对中心对数比做线性回归，并校正成分数据带来的整体偏移）和 ALDEx2（{settings['mc_samples']} 次 Dirichlet "
        f"抽样后对中心对数比做线性回归）分别检验原始计数，只检验在至少 {needed} 个独立样品里测到的特征；"
        # The English sentence named the zero handling and the Chinese one did not, though it decides results
        f"LinDA 里 0 的处理按测序量和设计有没有关系自动选，这次用的是"
        f"{'插补（imputation）' if zeros == 'imputation' else '加伪计数（pseudo-count）'}；"
        + (f"模型里同时校正 {'、'.join(adjusted)}；" if adjusted else "")
        + f"p 值对所有特征和所有比较一起用 Benjamini-Hochberg 法校正，两种方法校正后都不超过 {settings['alpha']} 且方向一致才算有差异。"
    )
    en = (
        f"Read counts were tested with LinDA (zeros: {zeros}) and with ALDEx2 ({settings['mc_samples']} Dirichlet "
        f"instances, linear model on centred log-ratios), for features detected in at least {needed} {UNITS}"
        + (f", adjusting for {', '.join(adjusted)}" if adjusted else "")
        + ". P values were adjusted over all features and comparisons (Benjamini-Hochberg); a feature is called "
        f"different when both methods give an adjusted p of at most {settings['alpha']} in the same direction."
    )
    return {"zh": zh, "en": en}


def main(argv=None):
    inputs, settings, out = c.start(__file__, argv)
    counts = c.read_abundance(inputs["abundance"])
    groups = c.read_groups(inputs["groups"], counts.columns)
    taxonomy = c.read_labels(inputs["taxonomy"]) if inputs["taxonomy"] else None
    frame = design_frame(groups, settings)
    notes = []
    try:
        if (counts.to_numpy() != np.floor(counts.to_numpy())).any():
            raise Unsuited(
                [
                    (
                        "丰度表里有小数，不是原始计数。这两种方法要用每个特征的 reads 条数来估计误差，请换成没有标准化过的计数表。",
                        "The table is not read counts, which both methods need.",
                    )
                ]
            )
        counts, frame, notes = prepare(counts, frame, settings)
        with tempfile.TemporaryDirectory() as folder:
            table, pairs, kept, needed = analyse(counts, frame, settings, Path(folder))
    except Unsuited as reason:
        for name in ("differential_abundance.tsv", "comparisons.tsv"):
            c.write_table(out / name, pd.DataFrame(columns=COLUMNS))
        blank_figure(out / "differential_abundance")
        c.write_summary(
            out / "summary.json",
            module="differential_abundance",
            question=QUESTION,
            method=method_text(settings, settings["min_units"], "-", False),
            findings=[],
            limits=[{"zh": zh, "en": en} for zh, en in reason.args[0]],
            settings=settings,
            state=c.NOT_APPLICABLE,
        )
        return
    names = names_of(table["feature"].unique(), taxonomy)
    zeros = table["zeros"].dropna().iloc[0]
    table = table.assign(name=table["feature"].map(names), log2fc=table["linda_log2fc"])
    c.write_table(out / "differential_abundance.tsv", table[COLUMNS])
    findings, rows = [], []
    for a, b in pairs:
        part = table[(table["numerator"] == a) & (table["denominator"] == b)]
        findings.append(finding(part, a, b, names, settings["alpha"]))
        rows.append(
            {
                "numerator": a,
                "denominator": b,
                "numerator_units": int((frame["group"] == a).sum()),
                "denominator_units": int((frame["group"] == b).sum()),
                **{k: int((part["support"] == k).sum()) for k in (BOTH, ONE_LINDA, ONE_ALDEX, NEITHER)},
                FILTERED: int((part["support"] == FILTERED).sum()),
            }
        )
    c.write_table(out / "comparisons.tsv", pd.DataFrame(rows))
    order = sorted(range(len(pairs)), key=lambda i: (-rows[i][BOTH], i))
    shown = [pairs[i] for i in sorted(order[:6])]
    files = draw(table, shown, names, out / "differential_abundance", settings["alpha"])
    share = 100 * counts[~kept].to_numpy().sum() / counts.to_numpy().sum()
    limits = [
        {
            "zh": "测序只能得到相对的多少：一个类群“变多”，也可能是别的类群变少了。这里假定多数特征没有变；要知道绝对数量得另做 qPCR 或加内标。",
            "en": "Sequencing gives relative amounts; the methods assume that most features do not change.",
        },
        {"zh": "组间差异不说明原因。", "en": "A difference between groups does not show its cause."},
        *({"zh": zh, "en": en} for zh, en in notes),
    ]
    if (~kept).any():
        limits.append(
            {
                "zh": f"有 {int((~kept).sum())} 个特征因为太少见（不到 {needed} 个独立样品测到）没有检验，占全部计数的 {share:.1f}%，"
                "在表里标为 not_tested。没有检验不等于没有差异。",
                "en": f"{int((~kept).sum())} features detected in fewer than {needed} {UNITS} ({share:.1f}% of counts) were not tested.",
            }
        )
    depth = counts.sum().groupby(frame["group"], sort=False).median()
    if depth.max() > 3 * depth.min():
        limits.append(
            {
                "zh": f"各组测序量相差 {depth.max() / depth.min():.1f} 倍（{depth.idxmax()} 最多，{depth.idxmin()} 最少），"
                "少见的特征在测得浅的组里更容易测不到，它们的差异要谨慎看。",
                "en": f"Median depth differs {depth.max() / depth.min():.1f}-fold between groups; treat rare features with care.",
            }
        )
    used = [settings["group"], settings["block"], *settings["covariates"]]
    for column, repeats in c.repeated_samples(
        groups, c.group_labels(groups, settings["group"]), used
    ).items():
        listed = "、".join(f"{value}（{len(members)} 个）" for value, members in repeats[:3])
        more = "，等等" if len(repeats) > 3 else ""
        limits.insert(
            0,
            {
                "zh": f"分组表的 {column} 列里，同一个取值有好几个样品：{listed}{more}。如果这是同一块地或同一份样品重复取的，"
                f"它们不是各自独立的样品，现在却被当成独立的来检验，很容易报出本来没有的差异；"
                f"请加 --set block={column} 重跑，让它们先合并成一个单位。如果它们确实是各自独立的样品，可以不管这条。",
                "en": f"Several samples share one value of {column!r} in one group: {listed}. If these are repeated samples of "
                f"one plot they are not independent, and testing them as such reports differences that are not there; "
                f"rerun with --set block={column}.",
            },
        )
    least = min(min(r["numerator_units"], r["denominator_units"]) for r in rows)
    if least < 8:
        limits.append(
            {
                "zh": f"最少的组只有 {least} 个独立样品，只能找到相差很大的特征，漏掉的会不少。",
                "en": f"The smallest group has {least} {UNITS}; only large differences can be found.",
            }
        )
    crowded = [r for r in rows if r[BOTH] > 0.3 * (r[BOTH] + r[ONE_LINDA] + r[ONE_ALDEX] + r[NEITHER])]
    if crowded:
        listed = "、".join(f"{r['numerator']} 和 {r['denominator']}" for r in crowded)
        limits.insert(
            0,
            {
                "zh": f"{listed} 之间超过 30% 的特征都有差异，“多数特征没有变”这个前提可能不成立，倍数甚至方向都可能不准。"
                "请配合总量测定（如 qPCR）再下结论。",
                "en": "More than 30% of features differ in a comparison, so the assumption that most do not change is in doubt.",
            },
        )
    if len(pairs) > len(shown):
        limits.append(
            {
                "zh": f"共 {len(pairs)} 个两两比较，图里只画了差异最多的 {len(shown)} 个，其余看表。",
                "en": f"The figure shows {len(shown)} of {len(pairs)} comparisons.",
            }
        )
    c.write_summary(
        out / "summary.json",
        module="differential_abundance",
        question=QUESTION,
        method=method_text(settings, needed, zeros, "block" in frame),
        findings=[findings[i] for i in order],
        limits=limits,
        tables=[
            {
                "file": "differential_abundance.tsv",
                "title": {
                    "zh": "每个特征的倍数、区间和两种方法的 p 值",
                    "en": "Fold changes, intervals and p values",
                },
            },
            {
                "file": "comparisons.tsv",
                "title": {
                    "zh": "每个比较里各种情况的特征数",
                    "en": "Number of features per comparison and outcome",
                },
            },
        ],
        figures=[
            {
                "file": files[1],
                "title": {
                    "zh": "左：每个特征的倍数和校正后 p 值；右：两种方法都支持的特征，横线是 95% 区间",
                    "en": "Left: all tested features. Right: features supported by both methods, with 95% intervals",
                },
            }
        ],
        settings=settings,
    )


if __name__ == "__main__":
    try:
        main()
    except (c.TableError, RuntimeError) as error:
        raise SystemExit(f"differential_abundance: {error}") from None
