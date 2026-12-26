"""Indicator taxa (group-equalised IndVal with a restricted permutation test) and core taxa."""

import sys
from itertools import combinations, permutations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import community as c  # noqa: E402

QUESTION = {
    "zh": "看到哪些类群就能猜出样品来自哪一组？哪些类群几乎每个样品都有？",
    "en": "Which taxa tell which group a sample comes from, and which are present almost everywhere?",
}
CORE_PREVALENCE = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
CORE_ABUNDANCE = (0.0, 0.01, 0.1, 1.0)
JOIN = " + "


def log_factorials(top):
    return np.concatenate([[0.0], np.cumsum(np.log(np.arange(1, top + 1)))])


def detection(counts, depth):
    """Chance that each feature is seen when every sample is cut to ``depth`` reads (hypergeometric).

    This is the average over all possible rarefied tables, so nothing random is left; at equal depths it is
    simply 1 where the feature was seen and 0 elsewhere.
    """
    x = counts.to_numpy().astype(int)
    total = x.sum(axis=0)
    table = log_factorials(int(total.max()))
    left = total - x - depth
    with np.errstate(invalid="ignore"):
        log_missed = table[total - x] + table[total - depth] - table[np.maximum(left, 0)] - table[total]
    missed = np.where(left >= 0, np.exp(log_missed), 0.0)
    return pd.DataFrame(np.where(x > 0, 1 - missed, 0.0), index=counts.index, columns=counts.columns)


def units_of(share, seen, labels, blocks):
    """Average the repeated samples of one group in one block: they are one independent unit."""
    if blocks is None:
        return share, seen, labels, None, 0
    keys = [f"{g}|{b}" for g, b in zip(labels, blocks)]
    order = list(dict.fromkeys(keys))
    if len(order) == len(keys):
        return share, seen, labels, blocks, 0
    first = [keys.index(k) for k in order]
    share, seen = (t.T.groupby(np.array(keys)).mean().T[order] for t in (share, seen))
    repeats = sum(keys.count(k) > 1 for k in keys)
    labels = pd.Series(labels.to_numpy()[first], index=order)
    return share, seen, labels, pd.Series(blocks.to_numpy()[first], index=order), repeats


def group_sets(count, combine):
    """Membership vectors of the single groups and, if asked, of combinations short of all groups."""
    largest = count - 1 if combine else 1
    sets = [s for size in range(1, largest + 1) for s in combinations(range(count), size)]
    return sets, np.array([[i in s for i in range(count)] for s in sets], dtype=float)


def indval(share, seen, codes, member):
    """Specificity A, fidelity B and sqrt(A B), features x group sets (Caceres & Legendre 2009, IndVal.g).

    A: of the summed group means, the part that lies inside the set; B: how often the feature is seen there.
    """
    indicator = np.eye(member.shape[1])[codes]
    sizes = indicator.sum(axis=0)
    means = share @ indicator / sizes
    total = means.sum(axis=1, keepdims=True)
    inside = np.divide(means @ member.T, total, out=np.zeros((len(means), len(member))), where=total > 0)
    faithful = (seen @ indicator) @ member.T / (member @ sizes)
    return inside, faithful, np.sqrt(inside * faithful)


def shuffles(codes, blocks, times, rng):
    """Permuted group codes; with blocks, labels move only within their block."""
    if blocks is None:
        for _ in range(times):
            yield rng.permutation(codes)
        return
    places = [np.flatnonzero(blocks == b) for b in dict.fromkeys(blocks)]
    for _ in range(times):
        moved = codes.copy()
        for place in places:
            moved[place] = codes[place][rng.permutation(len(place))]
        yield moved


def smallest_p(codes, blocks):
    """The lowest p value the permutations can give, however strong the pattern.

    Swapping the names of groups of the same size moves an indicator from one group to the other and leaves
    the best IndVal as it was, so such labelings always count as equally extreme.
    """
    places = [np.arange(len(codes))] if blocks is None else [np.flatnonzero(blocks == b) for b in set(blocks)]
    groups = int(codes.max()) + 1
    sizes = np.array([np.bincount(codes[place], minlength=groups) for place in places])
    table = log_factorials(len(codes))
    orders = float(sum(table[row.sum()] - table[row].sum() for row in sizes))
    alike = 1
    if groups <= 7:
        alike = sum((sizes[:, list(order)] == sizes).all() for order in permutations(range(groups)))
    return float(alike * np.exp(-orders))


def indicators(share, seen, labels, blocks, settings):
    """One row per feature: the set of groups it indicates best, and its p value over all sets."""
    names = list(dict.fromkeys(labels))
    codes = labels.map({n: i for i, n in enumerate(names)}).to_numpy()
    sets, member = group_sets(len(names), settings["combine_groups"])
    x, y = share.to_numpy(), seen.to_numpy()
    a, b, value = indval(x, y, codes, member)
    # Ties go to the smaller set, which comes first; rounding keeps noise in the last digit from deciding.
    best = np.round(value, 12).argmax(axis=1)
    rows = np.arange(len(x))
    observed = value[rows, best]
    rng = np.random.default_rng(settings["seed"])
    reached = np.ones(len(x))
    plain = None if blocks is None else blocks.to_numpy()
    for moved in shuffles(codes, plain, settings["permutations"], rng):
        reached += indval(x, y, moved, member)[2].max(axis=1) >= observed - 1e-10
    result = pd.DataFrame(
        {
            "feature": share.index,
            "indicates": [JOIN.join(names[i] for i in sets[k]) for k in best],
            "indval": observed,
            "specificity": a[rows, best],
            "fidelity": b[rows, best],
            "p": reached / (settings["permutations"] + 1),
        }
    )
    result["q"] = c.adjust_pvalues(result["p"])
    return result


def core_counts(share, seen, labels):
    """Number of core taxa and their share of abundance, for a grid of thresholds, overall and per group."""
    rows = []
    for name in [None, *dict.fromkeys(labels)]:
        units = labels.index if name is None else labels.index[labels == name]
        prevalence, mean = seen[units].mean(axis=1), share[units].mean(axis=1)
        for least in CORE_PREVALENCE:
            for amount in CORE_ABUNDANCE:
                core = is_core(prevalence, mean, least, amount)
                rows.append(
                    {
                        "group": "all samples" if name is None else name,
                        "min_prevalence": least,
                        "min_mean_percent": amount,
                        "core_taxa": int(core.sum()),
                        "share_of_abundance_percent": mean[core].sum(),
                    }
                )
    return pd.DataFrame(rows)


def is_core(prevalence, mean, least, amount):
    """Prevalence to the nearest percent: an expected 99.9% is 'in every sample'."""
    return (prevalence.round(2) >= least - 1e-9) & (mean >= amount) & (mean > 0)


def names_of(features, taxonomy):
    """'OTU1 (Genus)': the lowest rank that has a name."""
    if taxonomy is None:
        return {f: f for f in features}
    known = taxonomy.reindex(features)
    lowest = known.where(~known.isin(c.MISSING)).ffill(axis=1).iloc[:, -1]
    return {f: f if pd.isna(v) else f"{f} ({v})" for f, v in lowest.items()}


def draw_indicators(result, share, labels, names, stem, alpha, most=30):
    """Mean share per group of the strongest indicators, scaled per feature, with their IndVal."""
    top = result[result["q"] <= alpha].sort_values(["indval", "feature"], ascending=[False, True]).head(most)
    order = {n: i for i, n in enumerate(dict.fromkeys(result["indicates"]))}
    top = top.sort_values("indicates", key=lambda s: s.map(order), kind="stable")
    groups = list(dict.fromkeys(labels))
    if top.empty:
        figure, axis = plt.subplots(figsize=(6, 2))
        axis.text(0.5, 0.5, "No indicator taxon after correction", ha="center", va="center")
        axis.set_axis_off()
    else:
        means = share.loc[top["feature"]].T.groupby(labels.to_numpy(), sort=False).mean().T[groups]
        scaled = means.div(means.sum(axis=1), axis=0) * 100
        height = max(3.6, 0.24 * len(top) + 1.6)
        figure, (axis, bars) = plt.subplots(
            1, 2, figsize=(4.8 + 0.7 * len(groups), height), width_ratios=[len(groups) * 0.7, 2], sharey=True
        )
        image = axis.imshow(scaled, aspect="auto", cmap="cividis", vmin=0, vmax=100)
        axis.set_xticks(range(len(groups)), groups, rotation=45, ha="right", rotation_mode="anchor")
        axis.set_yticks(range(len(top)), [names[f] for f in top["feature"]], fontsize=8)
        colours = c.group_colours(labels)
        bars.barh(
            range(len(top)),
            top["indval"],
            color=[colours.get(n, "#7F7F7F") for n in top["indicates"]],
            height=0.7,
        )
        bars.set(xlim=(0, 1), xlabel="IndVal (0 to 1)")
        bars.tick_params(axis="y", left=False, labelleft=False)
        bars.spines[["top", "right"]].set_visible(False)
        used = list(dict.fromkeys(top["indicates"]))
        single = [n for n in groups if n in used]
        handles = [plt.Rectangle((0, 0), 1, 1, color=colours[n]) for n in single]
        if len(single) < len(used):
            handles.append(plt.Rectangle((0, 0), 1, 1, color="#7F7F7F"))
            single.append("several groups")
        bars.legend(
            handles, single, title="Indicates", frameon=False, bbox_to_anchor=(1.02, 1), loc="upper left"
        )
        scale = bars.inset_axes([1.1, 0, 0.07, min(0.5, 1.6 / height)])
        figure.colorbar(image, cax=scale, label="Share of the\ngroup means (%)")
    files = c.save_figure(figure, stem)
    plt.close(figure)
    return files


def draw_core(table, labels, stem, settings):
    names = ["all samples", *dict.fromkeys(labels)]
    colours = {"all samples": "#000000", **{k: v for k, v in c.group_colours(labels).items()}}
    figure, axes = plt.subplots(
        1, len(CORE_ABUNDANCE), figsize=(2.6 * len(CORE_ABUNDANCE) + 1.5, 3.2), sharey=True
    )
    marks = "osD^vP*X"
    for axis, amount in zip(axes, CORE_ABUNDANCE):
        part = table[table["min_mean_percent"] == amount]
        for i, name in enumerate(names):
            line = part[part["group"] == name]
            axis.plot(
                line["min_prevalence"] * 100,
                line["core_taxa"],
                marker=marks[i % len(marks)],
                markersize=4,
                color=colours[name],
                label=name,
            )
        axis.set_title("Any mean share" if amount == 0 else f"Mean share $\\geq$ {amount:g}%", fontsize=10)
        axis.axvline(settings["core_prevalence"] * 100, color="#9E9E9E", linewidth=0.8, linestyle="--")
        axis.set_xlabel("Prevalence at least (%)")
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Number of core taxa")
    axes[0].set_ylim(bottom=0)
    axes[-1].legend(frameon=False, bbox_to_anchor=(1.02, 1), loc="upper left")
    figure.tight_layout()
    files = c.save_figure(figure, stem)
    plt.close(figure)
    return files


def unsuited(labels, blocks, settings):
    """Why the indicator test cannot be done, as (zh, en), or None."""
    names = list(dict.fromkeys(labels))
    if len(names) < 2:
        return (
            "只有一个组，指示类群要有两个以上的组才能比。",
            "Only one group; indicators need at least two.",
        )
    small = c.groups_below(labels, 3)
    if small:
        return (
            f"{'、'.join(small)} 的独立样品不到 3 个，分不清偶然和规律。请每组至少准备 3 个、最好 5 个以上独立样品。",
            f"Fewer than 3 independent units in {', '.join(small)}.",
        )
    codes = pd.factorize(labels)[0]
    least = smallest_p(codes, None if blocks is None else blocks.to_numpy())
    if least > settings["alpha"]:
        return (
            f"样品太少，能做的不同置换不多，p 值最小也有 {least:.2f}，不可能达到 {settings['alpha']}。请增加独立样品。",
            f"With so few distinct permutations p cannot fall below {least:.2f}. Add independent samples.",
        )
    return None


def main(argv=None):
    inputs, settings, out = c.start(__file__, argv)
    abundance = c.read_abundance(inputs["abundance"])
    groups = c.read_groups(inputs["groups"], abundance.columns)
    labels = c.group_labels(groups, settings["group"])
    blocks = c.group_labels(groups, settings["block"]) if settings["block"] else None
    taxonomy = c.read_labels(inputs["taxonomy"]) if inputs["taxonomy"] else None
    names = names_of(abundance.index, taxonomy)

    limits = []
    share = abundance / abundance.sum() * 100
    totals = abundance.sum()
    counts = bool((abundance.to_numpy() == np.floor(abundance.to_numpy())).all())
    if counts:
        depth = int(totals.min())
        seen = detection(abundance, depth)
        if totals.max() > 10 * totals.min():
            limits.append(
                {
                    "zh": f"测序量相差 {totals.max() / totals.min():.0f} 倍，“有没有出现”统一按最浅的 {totals.idxmin()}（{depth} 条）来算，"
                    "很多少见类群因此看不到。如果这个样品是测序失败的，去掉它再做。",
                    "en": f"Presence is judged at the depth of the shallowest sample, {totals.idxmin()} ({depth} reads).",
                }
            )
    else:
        depth, seen = None, (abundance > 0).astype(float)
        limits.append(
            {
                "zh": "表里不是原始计数，没法把测序量拉平；测得深的样品会显得类群更多，“出现率”可能受此影响。",
                "en": "The table is not counts, so presence could not be brought to a common depth.",
            }
        )
    used = [settings["group"], settings["block"]]
    for column, found in c.repeated_samples(groups, labels, used).items():
        listed = "、".join(f"{value}（{len(members)} 个）" for value, members in found[:3])
        more = "，等等" if len(found) > 3 else ""
        limits.append(
            {
                "zh": f"分组表的 {column} 列里，同一个取值有好几个样品：{listed}{more}。如果这是同一块地或同一份样品重复取的，"
                f"它们不是各自独立的样品，现在却被当成独立的来检验，很容易报出本来没有的指示类群；"
                f"请加 --set block={column} 重跑，让它们先合并成一个单位。如果它们确实是各自独立的样品，可以不管这条。",
                "en": f"Several samples share one value of {column!r} in one group: {listed}. If these are repeated samples of "
                f"one plot they are not independent, and testing them as such reports indicators that are not there; "
                f"rerun with --set block={column}.",
            }
        )
    share, seen, labels, blocks, repeats = units_of(share, seen, labels, blocks)
    if repeats:
        limits.append(
            {
                "zh": f"{repeats} 个样品是同一区组同一组的重复取样，已先平均；独立样品是 {len(labels)} 个。",
                "en": f"{repeats} repeated samples were averaged; {len(labels)} independent units remain.",
            }
        )
    # Blocks that lie inside one group cannot be permuted within; after averaging they are the units.
    if blocks is not None and labels.groupby(blocks.to_numpy()).nunique().max() < 2:
        blocks = None

    prevalence, mean = seen.mean(axis=1), share.mean(axis=1)
    core = pd.DataFrame(
        {
            "feature": share.index,
            "name": [names[f] for f in share.index],
            "prevalence": prevalence,
            "mean_percent": mean,
        }
    )
    core["core"] = is_core(prevalence, mean, settings["core_prevalence"], settings["core_abundance"])
    for name in dict.fromkeys(labels):
        units = labels.index[labels == name]
        inside, amount = seen[units].mean(axis=1), share[units].mean(axis=1)
        core[f"prevalence_{name}"] = inside
        core[f"core_{name}"] = is_core(
            inside, amount, settings["core_prevalence"], settings["core_abundance"]
        )
    c.write_table(out / "core_taxa.tsv", core)
    grid = core_counts(share, seen, labels)
    c.write_table(out / "core_thresholds.tsv", grid)

    findings = []
    reason = unsuited(labels, blocks, settings)
    needed = max(3, int(np.ceil(settings["min_prevalence"] * len(labels) - 1e-9)))
    # Judged on the raw table: the rule must not look at the groups.
    raw = (share > 0).sum(axis=1)
    kept = raw >= needed
    table = pd.DataFrame({"feature": share.index, "name": [names[f] for f in share.index]})
    if reason is None and kept.any():
        result = indicators(share[kept], seen[kept], labels, blocks, settings)
        table = table.merge(result, on="feature", how="left")
        table["status"] = np.where(
            table["q"].isna(),
            "not_tested",
            np.where(table["q"] <= settings["alpha"], "indicator", "not_significant"),
        )
        found = table[table["status"] == "indicator"].sort_values(
            ["indval", "feature"], ascending=[False, True]
        )
        per = found["indicates"].value_counts()
        if len(found):
            best = found.iloc[0]
            each_zh = "、".join(f"{n} {per[n]} 个" for n in dict.fromkeys(result["indicates"]) if n in per)
            each_en = ", ".join(f"{n}: {per[n]}" for n in dict.fromkeys(result["indicates"]) if n in per)
            text = {
                "zh": f"检验了 {len(result)} 个类群，找到 {len(found)} 个指示类群（{each_zh}）。最强的是 {best['name']}，指示 "
                f"{best['indicates']}：它的丰度有 {best['specificity'] * 100:.0f}% 在这里，这里 {best['fidelity'] * 100:.0f}% 的样品能见到它"
                f"（IndVal = {best['indval']:.2f}）。",
                "en": f"{len(found)} of {len(result)} taxa are indicators ({each_en}). The strongest is {best['name']} for "
                f"{best['indicates']} (IndVal {best['indval']:.2f}, specificity {best['specificity']:.2f}, "
                f"fidelity {best['fidelity']:.2f}).",
            }
            values = {
                "tested": len(result),
                "indicators": len(found),
                **{f"n_{k}": int(v) for k, v in per.items()},
            }
            values |= {k: best[k] for k in ("feature", "indicates", "indval", "specificity", "fidelity", "q")}
        else:
            text = {
                "zh": f"检验了 {len(result)} 个类群，校正后没有找到指示类群。没有找到不等于各组没有特点，样品少时本来就难找到。",
                "en": f"None of {len(result)} taxa is an indicator after correction.",
            }
            values = {"tested": len(result), "indicators": 0}
        findings.append({"text": text, "values": values})
        files = draw_indicators(result, share, labels, names, out / "indicators", settings["alpha"])
        least = smallest_p(pd.factorize(labels)[0], None if blocks is None else blocks.to_numpy())
        together = int(np.ceil(least * len(result) / settings["alpha"] - 1e-9))
        if together > 1:
            limits.append(
                {
                    "zh": f"独立样品少，单个类群的 p 值最小只能到 {least:.3f}；同时检验 {len(result)} 个，至少要有 {together} 个类群"
                    "都达到这个最小值，校正后才会有显著的。所以没找到时，很可能是样品不够。",
                    "en": f"P cannot fall below {least:.3f} here, so {together} of {len(result)} taxa would have to reach it "
                    "before any is significant after correction.",
                }
            )
        if (~kept).any():
            limits.append(
                {
                    "zh": f"{int((~kept).sum())} 个类群在不到 {needed} 个独立样品里测到，没有检验，表里标为 not_tested。",
                    "en": f"{int((~kept).sum())} taxa seen in fewer than {needed} units were not tested.",
                }
            )
    else:
        table["status"] = "not_tested"
        files = draw_indicators(
            pd.DataFrame(columns=["feature", "indicates", "indval", "q"]),
            share,
            labels,
            names,
            out / "indicators",
            0,
        )
        zh, en = reason or (
            f"没有类群在 {needed} 个以上独立样品里测到。",
            f"No taxon is seen in {needed} units.",
        )
        limits.insert(0, {"zh": f"没有做指示类群：{zh}", "en": f"No indicator test: {en}"})
    c.write_table(out / "indicators.tsv", table)

    count = int(core["core"].sum())
    low, high = (
        grid[(grid["group"] == "all samples") & (grid["min_mean_percent"] == settings["core_abundance"])][
            "core_taxa"
        ].agg(f)
        if settings["core_abundance"] in CORE_ABUNDANCE
        else None
        for f in ("min", "max")
    )
    part = core.loc[core["core"], "mean_percent"].sum()
    zh = (
        f"核心类群（至少在 {settings['core_prevalence'] * 100:g}% 的样品里出现，平均相对丰度至少 {settings['core_abundance']:g}%）"
        f"有 {count} 个，占总丰度的 {part:.1f}%。"
    )
    en = (
        f"{count} core taxa (prevalence at least {settings['core_prevalence'] * 100:g}%, mean share at least "
        f"{settings['core_abundance']:g}%) hold {part:.1f}% of abundance."
    )
    values = {"core": count, "share_percent": part}
    if low is not None:
        zh += f"出现率的门槛从 50% 换到 100%，个数从 {high} 变到 {low}。"
        en += f" Moving the prevalence limit from 50% to 100% changes the number from {high} to {low}."
        values |= {"core_at_50": int(high), "core_at_100": int(low)}
    findings.append({"text": {"zh": zh, "en": en}, "values": values})
    core_files = draw_core(grid, labels, out / "core_thresholds", settings)
    limits += [
        {
            "zh": "指示类群和差异类群回答的不是同一个问题：指示类群要“集中在这一组，而且这一组的样品大多都有”；丰度差几倍但两组都常见的，"
            "是差异类群，不是指示类群。两边名单不同是正常的。",
            "en": "Indicators must be concentrated in a group and present in most of its samples; a taxon that merely differs "
            "in abundance is found by the differential analysis instead.",
        },
        {
            "zh": "核心类群的多少取决于门槛和测序深度，没有公认的标准；核心也不等于功能上重要。",
            "en": "The number of core taxa depends on the thresholds and depth; core does not mean functionally important.",
        },
    ]
    within = f"，置换只在 {settings['block']} 内进行" if blocks is not None else ""
    where = f", permuted within {settings['block']}" if blocks is not None else ""
    level = f"，出现与否按 {depth} 条 reads 的统一深度计算期望概率" if counts else ""
    at = f", presence expected at a common depth of {depth} reads" if counts else ""
    c.write_summary(
        out / "summary.json",
        module="indicator_taxa",
        question=QUESTION,
        method={
            "zh": f"用相对丰度计算各组等权的 IndVal（专一性和出现率乘积的平方根）{level}，以 {settings['permutations']} 次置换检验{within}，"
            "p 值用 Benjamini-Hochberg 法校正；核心类群按出现率和平均相对丰度确定，并比较了不同门槛。",
            "en": f"Group-equalised IndVal on relative abundance{at}, tested with {settings['permutations']} permutations{where} "
            "and Benjamini-Hochberg adjustment; core taxa by prevalence and mean relative abundance over a grid of thresholds.",
        },
        findings=findings,
        limits=limits,
        tables=[
            {
                "file": "indicators.tsv",
                "title": {"zh": "每个类群最能指示哪一组", "en": "Best group of every taxon"},
            },
            {
                "file": "core_taxa.tsv",
                "title": {"zh": "出现率、平均丰度和是否核心", "en": "Prevalence, mean share, core"},
            },
            {
                "file": "core_thresholds.tsv",
                "title": {"zh": "换门槛时核心类群的个数", "en": "Core size by threshold"},
            },
        ],
        figures=[
            {
                "file": files[1],
                "title": {
                    "zh": "指示类群：颜色深浅是各组平均丰度所占的份额，横条是指示值",
                    "en": "Indicator taxa: share of the group means and IndVal",
                },
            },
            {
                "file": core_files[1],
                "title": {
                    "zh": "核心类群个数随门槛的变化，虚线是所用的门槛",
                    "en": "Number of core taxa by threshold",
                },
            },
        ],
        settings=settings,
    )


if __name__ == "__main__":
    try:
        main()
    except c.TableError as error:
        raise SystemExit(f"indicator_taxa: {error}") from None
