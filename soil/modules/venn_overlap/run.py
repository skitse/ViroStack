"""Which features do the groups share, once every group has had the same chance to show them?"""

import math
import sys
from itertools import combinations
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.special import gammaln

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import community as c  # noqa: E402
from community import depth, design, figures, options  # noqa: E402
from community.level import level  # noqa: E402
from community.taxa import called  # noqa: E402
from community.text import both, names, p, quoted, some  # noqa: E402

figures.style()

MINIMUM = 3  # samples in a group; from fewer nobody can say what belongs to the group and what to a sample
MOST_GROUPS = 10
SHOWN = 20  # intersections in the UpSet figure
SURE, OFTEN = 0.95, 0.5  # a feature worth naming: almost certainly unique, and in half of the group's samples
KINDS = {  # part of a group's features: colour, name in the figure
    "unique": ("#D55E00", "in this group only"),
    "some": ("#9ECAE9", "shared with some groups"),
    "all": ("#0072B2", "in all groups"),
}


def main(argv=None):
    inputs, settings, out = c.start(__file__, argv)
    abundance = c.read_abundance(inputs["abundance"])
    groups = c.read_groups(inputs["groups"], abundance.columns)
    taxonomy = None if inputs["taxonomy"] is None else c.read_labels(inputs["taxonomy"])
    columns = {key: options.column(settings, key) for key in ("group", "block", "unit")}
    permutations, seed = options.whole(settings, "permutations", 99), options.whole(settings, "seed", 0)
    wanted = None if settings["depth"] is None else options.whole(settings, "depth")
    counts = depth.is_counts(abundance)
    data = design.independent_samples(abundance, groups, **columns, counts=counts)
    levelled = level(data.abundance, data.labels, wanted, counts)
    labels = data.labels[levelled.abundance.columns]
    small = c.groups_below(labels, MINIMUM)
    labels = labels[~labels.isin(small)]
    kinds = list(dict.fromkeys(labels))
    limits = [*data.notes, *levelled.notes, *too_small(small, data.labels, labels)]
    record = {
        "module": "venn_overlap",
        "question": both(
            "哪些特征是各组共有的，哪些只在一个组里有？特有的特征重要吗，还是碰巧没在别的组测到？",
            "Which features do the groups share and which occur in one only? Do the unique ones matter, or were "
            "they merely missed elsewhere?",
        ),
        "settings": settings,
    }
    if len(kinds) < 2:
        c.write_summary(
            out / "summary.json",
            state=c.NOT_APPLICABLE,
            method=both(
                "比较各组测到的特征；这份数据不够做。", "Comparing the features found in each group; not run."
            ),
            findings=[],
            limits=limits,
            **record,
        )
        return
    if len(kinds) > MOST_GROUPS:
        raise c.TableError(
            f"groups column {columns['group']!r} has {len(kinds)} groups; the overlap of more than {MOST_GROUPS} "
            "cannot be read from a figure. Merge groups, or use a column with fewer"
        )
    table = levelled.abundance[labels.index]
    table = table[(table > 0).any(axis=1)]
    block = None if data.block is None else data.block[labels.index]
    sizes = labels.value_counts()[kinds]
    take = int(sizes.min())

    unseen = missing_chance(table, levelled.reads)
    codes = np.array([kinds.index(name) for name in labels])
    absent = group_chance(unseen, codes, len(kinds), take)
    share = (table / levelled.abundance[table.columns].sum()).to_numpy()
    mean = np.column_stack([share[:, codes == g].mean(axis=1) for g in range(len(kinds))])
    regions = overlap(absent, mean, table.to_numpy() > 0, codes, kinds)
    parts = parts_of_groups(absent, mean, kinds)
    every = design.Relabelings(labels, block, permutations, seed)
    drawn = one_draw(table, levelled.reads, seed)
    chance, clear, standing = against_random_groups(drawn, every, take, kinds)
    features = by_feature(table, absent, mean, codes, kinds, taxonomy, clear)

    c.write_table(out / "regions.tsv", regions.drop(columns="members"))
    c.write_table(out / "groups.tsv", parts)
    c.write_table(out / "random_groups.tsv", chance)
    c.write_table(out / "features.tsv", features)
    if len(kinds) <= 3:
        draw_venn(regions, parts, kinds, labels, out / "overlap")
    else:
        draw_upset(regions, parts, kinds, labels, out / "overlap")
    draw_shares(parts, chance, kinds, out / "unique_features")

    limits += about_design(every, chance, sizes, take, regions, kinds, columns["block"], block)
    limits += about_meaning(levelled, kinds, taxonomy, table)
    c.write_summary(
        out / "summary.json",
        method=method(levelled, take, sizes, every, block),
        findings=[
            shared_by_all(regions, parts, kinds),
            unique_ones(parts, chance, kinds),
            more_than_random(chance, kinds, every),
            worth_naming(features, standing, every, kinds, taxonomy),
            *as_in_the_table(regions, kinds, sizes, levelled),
        ],
        limits=limits,
        tables=[
            {"file": "regions.tsv", "title": both("每个区域有多少特征", "Features in every region")},
            {
                "file": "groups.tsv",
                "title": both("每组特有和共有的特征", "Unique and shared features by group"),
            },
            {"file": "random_groups.tsv", "title": both("和随机分组比较", "Compared with random groups")},
            {
                "file": "features.tsv",
                "title": both("每个特征在哪些组里", "Groups in which each feature occurs"),
            },
        ],
        figures=[
            {"file": "overlap.png", "title": both("各组共有和特有的特征", "Shared and unique features")},
            {
                "file": "unique_features.png",
                "title": both(
                    "特有特征的数量、丰度和随机分组的对照", "Unique features: number, abundance, chance"
                ),
            },
        ],
        **record,
    )


# --- how likely each feature is to show ----------------------------------------------------------------------


def missing_chance(table, reads):
    """Features x samples: chance that none of ``reads`` reads drawn from the sample is of this feature."""
    x = table.to_numpy()
    if reads is None:
        return (x == 0).astype(float)
    total = x.sum(axis=0)
    room = total - x - reads
    log = (
        gammaln(total - x + 1)
        - gammaln(np.maximum(room, 0) + 1)
        - gammaln(total + 1)
        + gammaln(total - reads + 1)
    )
    return np.where(x == 0, 1.0, np.where(room >= 0, np.exp(log), 0.0))


def group_chance(unseen, codes, count, take):
    """Features x groups: chance that ``take`` samples drawn at random from the group all miss the feature."""
    out = np.empty((len(unseen), count))
    for g in range(count):
        own = unseen[:, codes == g].T
        if len(own) == take:
            out[:, g] = own.prod(axis=0)
            continue
        # Sum over all choices of k samples of the product of their chances, k = 0 ... take.
        sums = np.zeros((take + 1, len(unseen)))
        sums[0] = 1
        for one in own:
            sums[1:] += sums[:-1] * one
        out[:, g] = sums[take] / math.comb(len(own), take)
    return out


def only_in(absent):
    """Features x groups: chance to be found in this group and in no other."""
    count = absent.shape[1]
    return np.column_stack(
        [(1 - absent[:, g]) * np.delete(absent, g, axis=1).prod(axis=1) for g in range(count)]
    )


# --- tables --------------------------------------------------------------------------------------------------


def region_name(members, kinds):
    return " & ".join(kinds[g] for g in members)


def overlap(absent, mean, found, codes, kinds):
    """Expected number of features in every region, and its part of the reads of the groups in it."""
    count, rows = len(kinds), []
    seen = np.column_stack([found[:, codes == g].any(axis=1) for g in range(count)])
    for size in range(1, count + 1):
        for members in combinations(range(count), size):
            here = np.isin(np.arange(count), members)
            chance = np.where(here, 1 - absent, absent)
            row = {
                "members": members,
                "region": region_name(members, kinds),
                "groups_in": size,
                "features": chance.prod(axis=1).sum(),
                "features_without_levelling": int((seen == here).all(axis=1).sum()),
            }
            # Reads are there only if the feature is found, so for the group itself its share says it all.
            for g, name in enumerate(kinds):
                part = mean[:, g] @ np.delete(chance, g, axis=1).prod(axis=1) if here[g] else math.nan
                row[f"percent_of_reads {name}"] = 100 * part
            rows.append(row)
    table = pd.DataFrame(rows)
    table.insert(4, "percent_of_features", 100 * table["features"] / table["features"].sum())
    return table.sort_values(["features", "region"], ascending=[False, True], ignore_index=True)


def parts_of_groups(absent, mean, kinds):
    """Of every group: its features and its reads, unique, shared with some and shared with all."""
    rows, alone = [], only_in(absent)
    everywhere = (1 - absent).prod(axis=1).sum()
    for g, name in enumerate(kinds):
        others = np.delete(absent, g, axis=1)
        total, unique = (1 - absent[:, g]).sum(), alone[:, g].sum()
        reads = [100 * mean[:, g] @ others.prod(axis=1), 100 * mean[:, g] @ (1 - others).prod(axis=1)]
        rows.append(
            {
                "group": name,
                "features": total,
                "unique": unique,
                "some": total - unique - everywhere if len(kinds) > 2 else 0.0,
                "all": everywhere,
                "percent_of_reads_unique": reads[0],
                "percent_of_reads_some": 100 - sum(reads) if len(kinds) > 2 else 0.0,
                "percent_of_reads_all": reads[1],
            }
        )
    return pd.DataFrame(rows)


def one_draw(table, reads, seed):
    """Features x samples: found or not when every sample gives equally many reads, drawn once at random.

    Only then can samples of different depth change places. The exact chances above would not do: they are
    smooth for a deep sample and 0 or 1 for the shallowest, so groups of different depth would look special.
    """
    x = table.to_numpy()
    if reads is None:
        return x > 0
    rng = np.random.default_rng(seed)
    return np.column_stack([depth.subsample(one, reads, rng) for one in x.T]) > 0


def against_random_groups(found, every, take, kinds):
    """Unique features of the groups and of groups put together at random; which stand out, and how many."""
    count = len(kinds)
    sizes = np.bincount(every.codes[0], minlength=count)
    # By number of samples with a feature: the chance that ``take`` samples of the group all miss it.
    misses = [np.array([math.comb(n - k, take) / math.comb(n, take) for k in range(n + 1)]) for n in sizes]
    there = found.any(axis=1)
    x = found[there].astype(np.float32)
    unique, standing = np.empty((len(every.codes), count)), np.empty(len(every.codes))
    for i, codes in enumerate(every.codes):
        having = np.rint(x @ np.eye(count, dtype=np.float32)[codes]).astype(int)
        alone = only_in(np.column_stack([misses[g][having[:, g]] for g in range(count)]))
        clear = ((alone >= SURE) & (having >= OFTEN * sizes)).any(axis=1)
        unique[i], standing[i] = alone.sum(axis=0), clear.sum()
        if i == 0:
            stands_out = there.copy()
            stands_out[there] = clear
    unique = np.column_stack([unique, unique.sum(axis=1)])
    rows = []
    for g, name in enumerate([*kinds, "all groups together"]):
        random = unique[1:, g] if len(unique) > 1 else unique[:, g]
        low, high = np.quantile(random, [0.025, 0.975])
        rows.append(
            {
                "group": name,
                "unique_in_one_draw": unique[0, g],
                "random_mean": random.mean(),
                "random_2.5%": low,
                "random_97.5%": high,
                "p": every.p_value(unique[:, g]),
            }
        )
    table = pd.DataFrame(rows)
    table["p_adjusted"] = [*design.holm(table["p"][:-1]), table["p"].iloc[-1]]
    return table, stands_out, standing


def by_feature(table, absent, mean, codes, kinds, taxonomy, clear):
    """Every feature with the groups it most likely shows in at equal effort."""
    likely = absent < 0.5
    frame = pd.DataFrame({"feature": table.index})
    if taxonomy is not None:
        frame["name"] = [called(f, taxonomy) for f in table.index]
    found = table.to_numpy() > 0
    for g, name in enumerate(kinds):
        frame[f"samples_with_it {name}"] = found[:, codes == g].sum(axis=1)
    for g, name in enumerate(kinds):
        frame[f"mean_percent {name}"] = 100 * mean[:, g]
    frame["found_in"] = [region_name(np.flatnonzero(row), kinds) or "too rare" for row in likely]
    frame["groups_in"] = likely.sum(axis=1)
    frame["chance"] = np.maximum(absent, 1 - absent).prod(axis=1)
    frame["stands_out"] = np.where(clear, "yes", "no")
    frame["most"] = mean.max(axis=1)
    frame = frame.sort_values(
        ["groups_in", "found_in", "most", "feature"], ascending=[True, True, False, True]
    )
    return frame.drop(columns="most").reset_index(drop=True)


# --- figures -------------------------------------------------------------------------------------------------


def draw_venn(regions, parts, kinds, labels, stem):
    """Two or three circles of one size; the numbers say how much is in them."""
    if len(kinds) == 2:
        centres = [(-0.6, 0), (0.6, 0)]
        places = {(0,): (-1.1, 0), (1,): (1.1, 0), (0, 1): (0, 0)}
        titles = [(-0.95, 1.12, "bottom"), (0.95, 1.12, "bottom")]
    else:
        centres = [(-0.58, 0.34), (0.58, 0.34), (0, -0.66)]
        places = {(0,): (-1.02, 0.62), (1,): (1.02, 0.62), (2,): (0, -1.18), (0, 1): (0, 0.86)}
        places |= {(0, 2): (-0.68, -0.36), (1, 2): (0.68, -0.36), (0, 1, 2): (0, 0.02)}
        titles = [(-0.95, 1.42, "bottom"), (0.95, 1.42, "bottom"), (0, -1.76, "top")]
    figure, axis = plt.subplots(figsize=(5.2, 3.9 if len(kinds) == 2 else 5.0))
    colours = list(c.group_colours(labels).values())
    for centre, colour in zip(centres, colours):
        axis.add_patch(plt.Circle(centre, 1, facecolor=colour, alpha=0.28, linewidth=0))
        axis.add_patch(plt.Circle(centre, 1, fill=False, edgecolor=colour, linewidth=1.6))
    rows = regions.set_index("members")
    for members, (x, y) in places.items():
        row = rows.loc[[members]].iloc[0]
        text = f"{row['features']:,.0f}\n({row['percent_of_features']:.0f}%)"
        axis.text(x, y, text, ha="center", va="center", fontsize=10)
    for g, (x, y, side) in enumerate(titles):
        text = f"{kinds[g]}\n{parts['features'][g]:,.0f} features"
        axis.text(x, y, text, ha="center", va=side, fontsize=10, color=colours[g], fontweight="bold")
    axis.set_xlim(-2.3, 2.3)
    axis.set_ylim(*((-1.1, 1.75) if len(kinds) == 2 else (-2.35, 2.05)))
    axis.set_aspect("equal")
    axis.axis("off")
    c.save_figure(figure, stem)
    plt.close(figure)


def draw_upset(regions, parts, kinds, labels, stem):
    """Bars for the largest regions; the dots below say which groups they belong to."""
    shown = regions[regions["features"] >= 0.5].head(SHOWN)
    width, height = 0.36 * len(shown) + 0.6, 0.28 * len(kinds) + 0.2
    figure = plt.figure(figsize=(width + 3.4, height + 3.0), layout="constrained")
    grid = figure.add_gridspec(
        2, 2, width_ratios=(1.7, width), height_ratios=(2.4, height), wspace=0.02, hspace=0.02
    )
    bars = figure.add_subplot(grid[0, 1])
    dots = figure.add_subplot(grid[1, 1], sharex=bars)
    sets = figure.add_subplot(grid[1, 0], sharey=dots)
    count = len(kinds)
    colour = {1: KINDS["unique"][0], count: KINDS["all"][0]}
    for i, row in enumerate(shown.itertuples()):
        tone = colour.get(row.groups_in, "#777777")
        bars.bar(i, row.features, color=tone, width=0.7)
        bars.annotate(
            f"{row.features:,.0f}",
            (i, row.features),
            (0, 2),
            textcoords="offset points",
            ha="center",
            fontsize=7,
        )
        inside = row.members
        dots.scatter([i] * count, range(count), s=26, color="#E0E0E0", zorder=2)
        dots.scatter([i] * len(inside), inside, s=26, color=tone, zorder=3)
        dots.plot([i, i], [min(inside), max(inside)], color=tone, linewidth=1.4, zorder=3)
    bars.set_ylabel("Features")
    bars.set_ylim(0, shown["features"].max() * 1.1)
    bars.tick_params(bottom=False, labelbottom=False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=KINDS[k][0]) for k in ("unique", "all")]
    handles.insert(1, plt.Rectangle((0, 0), 1, 1, color="#777777"))
    bars.legend(handles, ["one group only", "some groups", "all groups"], loc="upper right")
    dots.set_ylim(count - 0.5, -0.5)
    dots.tick_params(left=False, labelleft=False, bottom=False, labelbottom=False)
    dots.spines[:].set_visible(False)
    colours = c.group_colours(labels)
    sets.barh(range(count), parts["features"], color=list(colours.values()), height=0.6)
    for g, value in enumerate(parts["features"]):
        sets.annotate(
            f"{value:,.0f}",
            (value, g),
            (-3, 0),
            textcoords="offset points",
            ha="right",
            va="center",
            fontsize=7,
        )
    sets.set_xlim(parts["features"].max() * 1.45, 0)
    sets.set_yticks(range(count), kinds)
    sets.tick_params(left=False)
    sets.spines["left"].set_visible(False)
    sets.set_xlabel("Features in group")
    c.save_figure(figure, stem)
    plt.close(figure)


def draw_shares(parts, chance, kinds, stem):
    """Left: how much of a group's features and of its reads is unique. Right: unique features against chance."""
    count = len(kinds)
    figure, (left, right) = plt.subplots(
        1, 2, figsize=(7.6, 0.55 * count + 1.7), width_ratios=(1.25, 1), layout="constrained"
    )
    for g, row in parts.iterrows():
        for shift, what, text in ((-0.19, "features", "features"), (0.19, "reads", "reads")):
            start = 0.0
            for kind, (colour, _) in KINDS.items():
                value = (
                    row[f"percent_of_reads_{kind}"] if what == "reads" else 100 * row[kind] / row["features"]
                )
                left.barh(g + shift, value, left=start, height=0.34, color=colour)
                start += value
            left.text(101.5, g + shift, text, va="center", fontsize=7)
    left.set_yticks(range(count), kinds)
    left.set(xlabel="Percent of the group's features or reads", xlim=(0, 100), ylim=(count - 0.4, -0.6))
    used = [kind for kind in KINDS if kind != "some" or count > 2]
    handles = [plt.Rectangle((0, 0), 1, 1, color=KINDS[kind][0]) for kind in used]
    figure.legend(
        handles, [KINDS[kind][1] for kind in used], loc="outside lower left", ncol=3, columnspacing=1.2
    )
    for g in range(count):
        row = chance.iloc[g]
        line = right.hlines(g, row["random_2.5%"], row["random_97.5%"], color="#999999", linewidth=5)
        dot = right.scatter(
            row["unique_in_one_draw"],
            g,
            color=KINDS["unique"][0],
            edgecolor=figures.EDGE,
            linewidth=0.4,
            zorder=3,
        )
    right.set_yticks(range(count), [""] * count)  # the rows are those of the left panel
    right.set(xlabel="Features in this group only", ylim=(count - 0.4, -0.6))
    right.set_xlim(
        0, 1.08 * max(chance[["unique_in_one_draw", "random_97.5%"]].iloc[:-1].to_numpy().max(), 1)
    )
    figure.legend([dot, line], ["observed", "random groups (95%)"], loc="outside lower right", ncol=2)
    c.save_figure(figure, stem)
    plt.close(figure)


# --- the report ----------------------------------------------------------------------------------------------


def percent(value):
    """Of a percentage: two digits that matter, however small it is."""
    if value >= 9.95 or value == 0:
        return f"{value:.0f}%"
    if value < 0.0005:
        return "< 0.001%"
    return f"{value:.{1 if value >= 0.095 else (2 if value >= 0.0095 else 3)}f}%"


def number(value):
    """Of an expected number of features: whole, unless so few that the decimals matter."""
    return f"{value:,.0f}" if value >= 9.95 or abs(value - round(value)) < 0.05 else f"{value:.1f}"


def between(values):
    low, high = percent(min(values)), percent(max(values))
    return (low, low) if low == high else (f"{low} 到 {high}", f"{low} to {high}")


def method(levelled, take, sizes, every, block):
    reads = levelled.reads
    even, even_en = f"每组 {take} 个样品", f"{take} samples of every group"
    if sizes.nunique() > 1:
        even, even_en = f"从每组随机取 {take} 个样品", f"{take} samples drawn at random from every group"
    once, once_en = "", ""
    if reads is not None:
        even, even_en = (
            f"{even}、每个样品随机抽 {reads:,} 条 reads ",
            f"{even_en} and {reads:,} reads from every sample",
        )
        if levelled.abundance.sum().nunique() > 1:
            once = "；这时每个样品只实际抽一次 reads，深度不同的样品才能互换，所以个数和期望值略有出入"
            once_en = (
                " Here every sample's reads were really drawn, once, or samples of different depth could not change "
                "places; the numbers therefore differ a little from the expected ones."
            )
    inside, inside_en = ("只在区组内", " within blocks") if block is not None else ("", "")
    ways = f"所有 {len(every.codes) - 1} 种" if every.exact else f"{len(every.codes) - 1} 次"
    ways_en = f"in all {len(every.codes) - 1} other ways" if every.exact else f"{len(every.codes) - 1} times"
    return both(
        f"按{even}来算，测得多的组不会占便宜。每个特征被测到的概率用公式精确算出，各区域的个数是期望值，不受随机抽样影响。"
        f"再{inside}把样品打乱重新分组（{ways}），看随机分组会有多少“特有”特征{once}。",
        f"The numbers are for {even_en}, so that no group gains from more sequencing or sampling. The chance to find "
        "each feature is computed exactly; the number in a region is the expected one and needs no random draws. "
        f"Samples were then put into random groups{inside_en} ({ways_en}) to see how many features are unique by "
        f"chance.{once_en}",
    )


def not_whole(values):
    """(zh, en) telling the reader why a count of features is not a whole number.

    Only when one is printed with a decimal: 58.99992 reads as 59, and a note on it would puzzle.
    """
    if all("." not in number(float(v)) for v in values):
        return "", ""
    return (
        "（统一深度后每个特征被测到的概率是算出来的，所以个数是期望值，不是整数）",
        " (levelled to one depth, so the counts are expected values and need not be whole)",
    )


def shared_by_all(regions, parts, kinds):
    row = regions[regions["groups_in"] == len(kinds)].iloc[0]
    reads, reads_en = between(parts["percent_of_reads_all"])
    note, note_en = not_whole([row["features"]])
    return {
        "text": both(
            f"{len(kinds)} 个组共有的特征有 {number(row['features'])} 个{note}，占测到特征的 {percent(row['percent_of_features'])}，"
            f"占各组 reads 的 {reads}。",
            f"{'Both' if len(kinds) == 2 else f'All {len(kinds)}'} groups share {number(row['features'])} features: "
            f"{percent(row['percent_of_features'])} of the features found, and {reads_en} of the reads of each "
            f"group.{note_en}",
        ),
        "values": {
            "shared": row["features"],
            "percent_of_features": row["percent_of_features"],
            "percent_of_reads": list(parts["percent_of_reads_all"]),
        },
    }


def unique_ones(parts, chance, kinds):
    listed = [f"{quoted(r.group)} {number(r.unique)} 个" for r in parts.itertuples()]
    listed_en = [f"{quoted(r.group, zh=False)} {number(r.unique)}" for r in parts.itertuples()]
    share = 100 * parts["unique"] / parts["features"]
    of_features, of_features_en = between(share)
    of_reads, of_reads_en = between(parts["percent_of_reads_unique"])
    few, few_en = "", ""
    if share.min() >= 10 and (share >= 3 * parts["percent_of_reads_unique"]).all():
        few, few_en = "：数量不少，丰度很低", ": many in number, little in abundance"
    note, note_en = not_whole(parts["unique"])
    return {
        "text": both(
            f"只在一个组里测到的特征：{some(listed, 10)}{note}。它们占各组特征的 {of_features}，占 reads 的 {of_reads}{few}。",
            f"Features found in one group only: {some(listed_en, 10, zh=False)}. They are {of_features_en} of the "
            f"group's features and {of_reads_en} of its reads{few_en}.{note_en}",
        ),
        "values": {
            "unique": dict(zip(parts["group"], parts["unique"])),
            "percent_of_features": list(share),
            "percent_of_reads": list(parts["percent_of_reads_unique"]),
        },
    }


def more_than_random(chance, kinds, every):
    total, own = chance.iloc[-1], chance.iloc[:-1]
    got, mean = number(total["unique_in_one_draw"]), number(total["random_mean"])
    values = {"unique": total["unique_in_one_draw"], "random_mean": total["random_mean"], "p": total["p"]}
    start = f"把样品随机分组，平均也有 {mean} 个“特有”特征，实际是 {got} 个"
    start_en = f"Groups put together at random have {mean} unique features on average, the real ones {got}"
    if every.smallest_p >= 0.05:
        return {
            "text": both(
                f"{start}；样品太少，分不清这是不是碰巧。",
                f"{start_en}; with so few samples chance cannot be ruled out.",
            ),
            "values": values,
        }
    if total["p"] >= 0.05:
        return {
            "text": both(
                f"{start}，没有可靠的差别（{p(total['p'])}）：这些“特有”多半是少见的特征碰巧只在一个组里测到，"
                "不能当作某个组的标志。",
                f"{start_en}: no reliable difference ({p(total['p'])}). Most of them are rare features that happened "
                "to be found in one group; they do not mark a group.",
            ),
            "values": values,
        }
    more = own[own["p_adjusted"] < 0.05]
    values["groups"] = list(more["group"])
    if len(more) == len(own):
        which, which_en = "每个组都是这样", "This holds for every group"
    elif len(more):
        listed = [
            f"{quoted(r.group)}（{number(r.unique_in_one_draw)} 个，随机约 {number(r.random_mean)} 个）"
            for r in more.itertuples()
        ]
        listed_en = [
            f"{quoted(r.group, zh=False)} ({number(r.unique_in_one_draw)}, about {number(r.random_mean)} at random)"
            for r in more.itertuples()
        ]
        which, which_en = f"明确多出来的是 {some(listed)}", f"Clearly more: {some(listed_en, zh=False)}"
    else:
        which, which_en = "单看哪一个组都不明确", "No single group is clear by itself"
    return {
        "text": both(
            f"{start}，比随机多（{p(total['p'])}）：各组确实有一些自己的特征。{which}。",
            f"{start_en}: more than chance gives ({p(total['p'])}), so the groups do have features of their own. "
            f"{which_en}.",
        ),
        "values": values,
    }


def worth_naming(features, standing, every, kinds, taxonomy):
    """Unique features that are more than a stray find, unless random groups have as many."""
    clear = features[features["stands_out"] == "yes"]
    random = standing[1:].mean() if len(standing) > 1 else standing[0]
    values = {"stand_out": len(clear), "random_mean": random, "p": every.p_value(standing)}
    what = "在本组至少一半的样品里出现、别的组取同样多样品几乎肯定测不到的特征"
    what_en = (
        "in at least half of their group's samples and almost certainly missing from as many of the others"
    )
    if clear.empty:
        return {
            "text": both(
                f"{what}一个也没有，特有的都是零星出现的。",
                f"No features are {what_en}: all are stray finds.",
            ),
            "values": values,
        }
    start = f"{what}有 {len(clear)} 个，随机分组平均也有 {number(random)} 个"
    start_en = f"{len(clear)} features are {what_en}; random groups have {number(random)} on average"
    if values["p"] >= 0.05:
        so, so_en = "，所以哪一个都不能当作某个组的标志", ", so none can be taken as the mark of a group"
        if every.smallest_p >= 0.05:
            so, so_en = "；样品太少，分不清是不是碰巧", "; with so few samples chance cannot be ruled out"
        return {"text": both(f"{start}{so}。", f"{start_en}{so_en}."), "values": values}

    listed, listed_en = [], []
    for name in kinds:
        own = clear[clear["found_in"] == name]
        values[f"stand_out {name}"] = len(own)
        if len(own):
            best = [
                f"{called(r['feature'], taxonomy)} {percent(r[f'mean_percent {name}'])}"
                for _, r in own.head(3).iterrows()
            ]
            listed.append(f"{quoted(name)} {len(own)} 个（最多的是 {'、'.join(best)}）")
            listed_en.append(f"{quoted(name, zh=False)} {len(own)} (most abundant: {', '.join(best)})")
    return {
        "text": both(
            f"{start}，比随机多（{p(values['p'])}），值得看：{'；'.join(listed)}。百分数是占本组 reads 的比例。",
            f"{start_en}, fewer than here ({p(values['p'])}). Worth a look: {'; '.join(listed_en)}. Percentages are "
            "of the group's reads.",
        ),
        "values": values,
    }


def as_in_the_table(regions, kinds, sizes, levelled):
    """What counting straight from the table would have said, when that differs."""
    alone = regions[regions["groups_in"] == 1].set_index("region").loc[kinds]
    raw, even = alone["features_without_levelling"], alone["features"]
    if ((raw - even).abs() <= np.maximum(0.2 * even, 5)).all():
        return []
    reasons, reasons_en = [], []
    if levelled.reads is not None and levelled.abundance.sum().nunique() > 1:
        reasons.append("测序深度")
        reasons_en.append("sequencing depth")
    if sizes.nunique() > 1:
        reasons.append("样品数")
        reasons_en.append("the number of samples")
    if not reasons:
        return []
    listed = [f"{quoted(g)} {raw[g]:,} 个（统一后 {number(even[g])} 个）" for g in kinds]
    listed_en = [f"{quoted(g, zh=False)} {raw[g]:,} (levelled {number(even[g])})" for g in kinds]
    return [
        {
            "text": both(
                f"直接数原表会得到不同的特有数目：{some(listed, 10)}，因为各组的{'和'.join(reasons)}不同。",
                f"Counting straight from the table gives other numbers of unique features: "
                f"{some(listed_en, 10, zh=False)}, because the groups differ in {' and '.join(reasons_en)}.",
            ),
            "values": {"straight_from_the_table": dict(raw), "levelled": dict(even)},
        }
    ]


def too_small(small, before, after):
    if not small and after.nunique() > 1:
        return []
    sizes = before.value_counts()
    listed = "、".join(f"{quoted(g)}（{sizes[g]} 个）" for g in small)
    listed_en = ", ".join(f"{quoted(g, zh=False)} ({sizes[g]})" for g in small)
    if after.nunique() > 1:
        return [
            both(
                f"独立样品不到 {MINIMUM} 个的组没有参加：{listed}。样品太少，分不清特有的特征属于这个组还是属于某一个样品。",
                f"Groups with fewer than {MINIMUM} independent samples were left out: {listed_en}. With so few nobody "
                "can say whether a unique feature belongs to the group or to one sample.",
            )
        ]
    if not small:
        return [
            both(
                f"只有 {quoted(before.iloc[0])} 一个组，没有可以比较的。",
                f"There is only one group, {quoted(before.iloc[0], zh=False)}: nothing to compare.",
            )
        ]
    return [
        both(
            f"至少有 {MINIMUM} 个独立样品的组不到两个，没法比较。样品不够的有：{listed}，每组补到 {MINIMUM} 个以上。",
            f"Fewer than two groups have {MINIMUM} independent samples, so nothing can be compared. Too small: "
            f"{listed_en}; bring each to {MINIMUM} or more.",
        )
    ]


def about_design(every, chance, sizes, take, regions, kinds, column, block):
    limits = []
    if every.smallest_p >= 0.05:
        lacking = every.missing()
        what = f"再加 {lacking} 个区组" if block is not None else f"每组再加 {lacking} 个独立样品"
        what_en = (
            f"{lacking} more blocks"
            if block is not None
            else f"{lacking} more independent samples in every group"
        )
        limits.append(
            both(
                f"这么多样品总共只有 {every.total} 种分组方法，和随机分组比较的 p 值最小也有 {every.smallest_p:.2f}；"
                f"{what}才够。",
                f"These samples can be put into groups in only {every.total} ways, so p against random groups is at least "
                f"{every.smallest_p:.2f}; it takes {what_en}.",
            )
        )
    if sizes.nunique() > 1:
        listed = "、".join(f"{quoted(g)} {n} 个" for g, n in sizes.items())
        listed_en = ", ".join(f"{quoted(g, zh=False)} {n}" for g, n in sizes.items())
        limits.append(
            both(
                f"各组的样品数不同（{listed}）。样品越多看到的特征越多，所以都按 {take} 个样品算。",
                f"The groups differ in size ({listed_en}). More samples show more features, so all numbers are for "
                f"{take} samples per group.",
            )
        )
    hidden = int((regions["features"] >= 0.5).sum()) - SHOWN
    if len(kinds) > 3 and hidden > 0:
        limits.append(
            both(
                f"图里只画了最大的 {SHOWN} 个区域，另外 {hidden} 个在 regions.tsv 里。",
                f"The figure shows the {SHOWN} largest regions; {hidden} more are in regions.tsv.",
            )
        )
    return limits


def about_meaning(levelled, kinds, taxonomy, table):
    limits = [
        both(
            "“特有”只表示在这些样品、这个测序深度下没有在别的组测到，不等于别的组没有；加测或多取样品，特有的会变少。",
            "Unique means not found in the other groups in these samples and at this depth, not absent there; deeper "
            "sequencing or more samples leave fewer of them.",
        ),
        both(
            "这里只看有没有，不看多少。共有的特征在各组的丰度可以差很多，要看差异分析。",
            "This looks at presence, not abundance. Shared features may differ greatly in abundance; see the "
            "differential abundance analysis.",
        ),
    ]
    if hidden := figures.missing_letters(kinds):
        limits.append(
            both(
                f"没有能显示这些组名的字体，图里会是方框：{names(hidden)}。重跑一次 bash setup.sh 会装上中文字体。",
                f"No installed font can draw these group names, the figures show boxes: {names(hidden, zh=False)}. "
                "Running bash setup.sh again installs one for Chinese.",
            )
        )
    return limits


if __name__ == "__main__":
    try:
        main()
    except c.TableError as error:
        raise SystemExit(f"venn_overlap: {error}") from None
