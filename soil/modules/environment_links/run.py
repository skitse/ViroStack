"""Community against soil properties, climate and distance."""

import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE)]
import community as c  # noqa: E402
import ordination as o  # noqa: E402

QUESTION = {
    "zh": "群落的差别和哪些土壤性质、气候或距离有关，各自能对上多少？",
    "en": "Which soil properties, climate variables or distances go with differences between communities?",
}
LEAST_UNITS = 8
CLIMATE = r"^(mat|map|temp|temperature|precip|precipitation|rain|rainfall|aridity|年均温|年均气温|气温|温度|年均降水|年降水量|降水|降水量|降雨量|干旱指数)$"
SET_NAMES = {"climate": "气候", "soil": "土壤", "space": "空间", "environment": "环境因子"}


def percent(value):
    return f"{100 * value:.1f}%"


def p_text(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


class Notes(list):
    def say(self, zh, en, first=False):
        self.insert(0, {"zh": zh, "en": en}) if first else self.append({"zh": zh, "en": en})


def average_blocks(share, table, blocks, groups):
    """One unit per block: used when every factor was measured once per block."""
    names = list(dict.fromkeys(blocks))
    share = pd.DataFrame({n: share.loc[:, (blocks == n).to_numpy()].mean(axis=1) for n in names})
    table = pd.DataFrame({n: table[(blocks == n).to_numpy()].mean() for n in names}).T
    if groups is not None:
        within = groups.groupby(blocks.to_numpy(), sort=False)
        groups = within.first().loc[names] if (within.nunique() == 1).all() else None
    return share, table, groups


def drop_collinear(table, limit):
    """Remove factors until every VIF is within the limit; the later column goes first when equal."""
    kept, rows = list(table.columns), []
    while True:
        vif = o.variance_inflation(table[kept])
        shown = np.minimum(vif, 1e9)
        if len(kept) < 2 or shown.max() <= limit:
            return kept, dict(zip(kept, vif)), rows
        worst = kept[max(i for i in range(len(kept)) if shown[i] >= shown.max() * (1 - 1e-6))]
        others = [n for n in kept if n != worst]
        related = table[others].corrwith(table[worst]).abs()
        partner = related.idxmax()
        rows.append(
            {
                "factor": worst,
                "vif": vif[kept.index(worst)],
                "partner": partner,
                "r": table[partner].corr(table[worst]),
            }
        )
        kept.remove(worst)


def plain_number(value):
    """Digits a reader can take in: no exponent, no trailing zeros."""
    return f"{value:,.4f}".rstrip("0").rstrip(".")


def far_from_the_rest(table, times=10.0):
    """(factor, sample, value, middle) for values more than ``times`` robust deviations from the median.

    Distance-based tests lose nearly all their power to one such value, while rank correlations do not feel
    it, so the two halves of this module can disagree; a mistyped value has to be named rather than used.
    """
    found = []
    for name in table.columns:
        values = table[name].dropna()
        if len(values) < 5:
            continue
        middle = values.median()
        spread = (values - middle).abs().median() * 1.4826
        if spread <= 0:
            quarters = values.quantile([0.25, 0.75]).to_numpy()
            spread = (quarters[1] - quarters[0]) / 1.349
        if spread <= 0:
            continue
        for sample, value in values[(values - middle).abs() > times * spread].items():
            found.append((name, sample, float(value), float(middle)))
    return found


def single_tests(g, table, orders_of, blocks, space_of):
    """Every factor alone, on the samples where it was measured; and again allowing for nearness."""
    rows = []
    for name in table.columns:
        known = table[name].notna().to_numpy()
        row = {"factor": name, "samples": int(known.sum()), "status": "tested"}
        x = table.loc[known, [name]].to_numpy()
        part = None if blocks is None else blocks[known]
        if known.sum() < LEAST_UNITS:
            rows.append({**row, "status": "too_few_samples"})
            continue
        given = None if part is None else o.basis(pd.get_dummies(part).to_numpy(float))
        if o.basis(x, given).shape[1] == 0:
            rows.append({**row, "status": "constant" if part is None else "constant_within_blocks"})
            continue
        inner = g(known)
        orders = orders_of(int(known.sum()), part)
        alone = o.fit(x, inner, orders, given)
        row |= {"r2": alone.r2, "adjusted_r2": alone.adjusted, "f": alone.f, "p": alone.p}
        if space := space_of(known):
            row["p_beyond_space"] = o.spatial_p(x, inner, space)
            row["adjusted_r2_beyond_space"] = alone.adjusted
            if space.terms.shape[1]:
                row["adjusted_r2_beyond_space"] = o.fit(x, inner, orders[:0], o.basis(space.terms)).adjusted
        rows.append(row)
    wanted = ["factor", "samples", "status", "r2", "adjusted_r2", "f", "p", "q"]
    result = pd.DataFrame(rows).reindex(columns=[*wanted, "adjusted_r2_beyond_space", "p_beyond_space"])
    result["q"] = c.adjust_pvalues(result["p"])
    result["q_beyond_space"] = c.adjust_pvalues(result["p_beyond_space"])
    return result


def sets_of(factors, given):
    """{set: factors}: as asked, or climate and soil by their names."""
    if given:
        unknown = [n for names in given.values() for n in names if n not in factors["all"]]
        if unknown:
            raise c.TableError(f"factor_sets names columns that are not in variables: {', '.join(unknown)}")
        result = {k: [n for n in v if n in factors["kept"]] for k, v in given.items()}
    else:
        climate = [n for n in factors["kept"] if re.match(CLIMATE, n.strip().casefold())]
        soil = [n for n in factors["kept"] if n not in climate]
        result = {"climate": climate, "soil": soil} if climate and soil else {"environment": factors["kept"]}
    return {k: v for k, v in result.items() if v}


def taxa_table(abundance, taxonomy, rank, top):
    """Centred log-ratios of the most abundant taxa; the rest and the unnamed stay in the centre."""
    if taxonomy is not None:
        if rank not in taxonomy.columns:
            raise c.TableError(f"taxonomy table has no rank {rank!r}; it has: {', '.join(taxonomy.columns)}")
        absent = abundance.index.difference(taxonomy.index)
        if len(absent):
            raise c.TableError(f"taxonomy table has no row for {len(absent)} features, first {absent[0]!r}")
        names = taxonomy.loc[abundance.index, rank]
        names = names.where(~names.isin(c.MISSING), "Unclassified")
        abundance = abundance.groupby(names.to_numpy()).sum()
    share = abundance / abundance.sum()
    # Half of the smallest value seen in the sample stands for 'not detected'.
    floor = share.where(share > 0).min() / 2
    logs = np.log(share.where(share > 0, floor, axis=1))
    logs = logs - logs.mean()
    seen = (share > 0).mean(axis=1) >= 0.3
    order = (
        share[seen & (share.index != "Unclassified")].mean(axis=1).sort_values(ascending=False, kind="stable")
    )
    return logs.loc[order.index[:top]].T


# --- figures -----------------------------------------------------------------------------------------------


def finish(figure, stem):
    files = c.save_figure(figure, stem)
    plt.close(figure)
    return files[1]


def draw_tests(tests, stem, alpha):
    part = tests[tests["status"] == "tested"].sort_values("adjusted_r2", kind="stable")
    spatial = part["p_beyond_space"].notna().any()
    figure, axis = plt.subplots(figsize=(5.6, 0.42 * len(part) + 1.5))
    y = np.arange(len(part))
    height = 0.36 if spatial else 0.62
    shift = height / 2 if spatial else 0
    axis.barh(y + shift, part["adjusted_r2"] * 100, height, color="#0072B2", label="Alone")
    if spatial:
        axis.barh(
            y - shift, part["adjusted_r2_beyond_space"] * 100, height, color="#E69F00", label="Beyond space"
        )
        axis.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1))
    for column, q, move in (
        ("adjusted_r2", "q", shift),
        ("adjusted_r2_beyond_space", "q_beyond_space", -shift),
    ):
        if column == "adjusted_r2" or spatial:
            for i, (value, level) in enumerate(zip(part[column], part[q])):
                if level <= alpha:
                    axis.text(max(value, 0) * 100, i + move, " *", va="center", ha="left")
    axis.axvline(0, color="black", linewidth=0.8)
    axis.set_yticks(y, part["factor"])
    axis.margins(x=0.08)
    axis.set_xlabel(f"Adjusted R² (%)   * adjusted p ≤ {alpha:g}")
    axis.spines[["top", "right"]].set_visible(False)
    return finish(figure, stem)


def draw_ordination(g, x, names, labels, stem):
    """Biplot: sites projected on the constrained axes, arrows for the factors' correlations with them."""
    q = o.basis(x)
    values, turn = np.linalg.eigh(q.T @ g @ q)
    order = np.argsort(-values)[:2]
    values, turn = values[order], turn[:, order]
    fitted = q @ turn
    # Site scores: the community itself projected on the constrained axes.
    sites = g @ fitted / np.sqrt(np.maximum(values, 1e-12))
    flip = np.where(fitted[np.abs(fitted).argmax(axis=0), range(fitted.shape[1])] < 0, -1, 1)
    fitted, sites = fitted * flip, sites * flip
    share = 100 * values / np.trace(g)
    if fitted.shape[1] < 2:
        return None
    figure, axis = plt.subplots(figsize=(5.4, 4.6))
    colours = c.group_colours(labels) if labels is not None else {None: "#0072B2"}
    marks = "osD^vP*X"
    for i, (name, colour) in enumerate(colours.items()):
        rows = slice(None) if name is None else (labels == name).to_numpy()
        axis.scatter(*sites[rows].T, s=34, color=colour, marker=marks[i % 8], label=name, alpha=0.85)
    arrows = np.array(
        [[np.corrcoef(x[:, j], fitted[:, k])[0, 1] for k in range(2)] for j in range(len(names))]
    )
    reach = 0.85 * np.abs(sites).max()
    for (a, b), name in zip(arrows * reach, names):
        axis.annotate("", (a, b), (0, 0), arrowprops={"arrowstyle": "->", "color": "black"})
        axis.text(
            a * 1.08,
            b * 1.08,
            name,
            ha="left" if a >= 0 else "right",
            va="bottom" if b >= 0 else "top",
            fontsize=9,
            bbox={"facecolor": "white", "alpha": 0.7, "edgecolor": "none", "pad": 0.8},
        )
    axis.axhline(0, color="#BDBDBD", linewidth=0.6, zorder=0)
    axis.axvline(0, color="#BDBDBD", linewidth=0.6, zorder=0)
    axis.margins(0.16)
    axis.set(xlabel=f"dbRDA1 ({share[0]:.1f}% of total variation)", ylabel=f"dbRDA2 ({share[1]:.1f}%)")
    if labels is not None:
        axis.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1))
    axis.spines[["top", "right"]].set_visible(False)
    return finish(figure, stem)


def draw_partition(table, stem):
    figure, axis = plt.subplots(figsize=(5.6, 0.45 * len(table) + 1.3))
    y = np.arange(len(table))[::-1]
    value = table["adjusted_r2"] * 100
    axis.barh(
        y,
        value,
        color=[
            "#BDBDBD" if v < 0 or n == "unexplained" else "#009E73" for n, v in zip(table["fraction"], value)
        ],
    )
    for i, v in zip(y, value):
        axis.text(max(v, 0) + 1, i, f"{v:.1f}", va="center", fontsize=9)
    axis.axvline(0, color="black", linewidth=0.8)
    axis.set_yticks(y, table["fraction"])
    axis.set_xlim(min(0, value.min() * 1.2), value.max() * 1.15 + 1)
    axis.set_xlabel("Adjusted R² (%)")
    axis.spines[["top", "right"]].set_visible(False)
    return finish(figure, stem)


def draw_taxa(table, stem, alpha):
    wide = table.pivot(index="taxon", columns="factor", values="spearman")
    level = table.pivot(index="taxon", columns="factor", values="q")
    order = list(dict.fromkeys(table["taxon"]))
    factors = list(dict.fromkeys(table["factor"]))
    wide, level = wide.loc[order, factors], level.loc[order, factors]
    figure, axis = plt.subplots(figsize=(0.62 * len(factors) + 3.4, 0.27 * len(order) + 1.4))
    image = axis.imshow(wide, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    for i in range(len(order)):
        for j in range(len(factors)):
            if np.isnan(wide.iloc[i, j]):
                axis.text(j, i, "–", ha="center", va="center", fontsize=8)
            elif level.iloc[i, j] <= alpha:
                dark = abs(wide.iloc[i, j]) > 0.6
                axis.text(j, i, "*", ha="center", va="center_baseline", color="white" if dark else "black")
    axis.set_xticks(range(len(factors)), factors, rotation=45, ha="right", rotation_mode="anchor")
    axis.set_yticks(range(len(order)), order, fontsize=8)
    figure.colorbar(image, ax=axis, label=f"Spearman correlation\n(* adjusted p ≤ {alpha:g})", pad=0.04)
    return finish(figure, stem)


def draw_decay(pairs, line, stem):
    figure, axis = plt.subplots(figsize=(4.8, 3.8))
    axis.scatter(pairs["kilometres"], pairs["similarity"], s=12, color="#0072B2", alpha=0.45, linewidths=0)
    axis.set_xscale("log")
    axis.xaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
    axis.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axis.xaxis.set_minor_formatter(NullFormatter())
    if line is not None:
        ends = np.array([pairs["kilometres"].min(), pairs["kilometres"].max()])
        axis.plot(ends, line[0] + line[1] * np.log10(ends), color="#D55E00")
    axis.set(xlabel="Distance (km)", ylabel="Community similarity (1 − Bray-Curtis)")
    axis.spines[["top", "right"]].set_visible(False)
    return finish(figure, stem)


# --- the analysis ------------------------------------------------------------------------------------------


def refuse(out, settings, notes):
    c.write_summary(
        out / "summary.json",
        module="environment_links",
        question=QUESTION,
        method={"zh": "没有进行检验。", "en": "No test was made."},
        findings=[],
        limits=notes,
        settings=settings,
        state=c.NOT_APPLICABLE,
    )


def coordinates(groups, settings, notes):
    if not settings["latitude"] or not settings["longitude"]:
        return None
    place = c.numeric_variables(groups, [settings["latitude"], settings["longitude"]])
    if place.isna().any().any():
        absent = "、".join(place.index[place.isna().any(axis=1)])
        notes.say(
            f"样品 {absent} 没有经纬度，没有做空间分析。", f"No spatial analysis: {absent} lack coordinates."
        )
        return None
    lat, lon = place.iloc[:, 0], place.iloc[:, 1]
    if lat.abs().max() > 90 or lon.abs().max() > 180:
        raise c.TableError("latitude must lie within -90..90 and longitude within -180..180 decimal degrees")
    if len(set(zip(lat, lon))) < 6:
        notes.say(
            f"只有 {len(set(zip(lat, lon)))} 个不同的地点，没有做空间分析（至少要 6 个）。",
            "Fewer than 6 distinct places, so no spatial analysis.",
        )
        return None
    return place


def main(argv=None):
    inputs, settings, out = c.start(__file__, argv)
    abundance = c.read_abundance(inputs["abundance"])
    groups = c.read_groups(inputs["groups"], abundance.columns)
    taxonomy = c.read_labels(inputs["taxonomy"]) if inputs["taxonomy"] else None
    alpha, notes, findings, tables, figures = settings["alpha"], Notes(), [], [], []
    if not settings["variables"]:
        notes.say(
            "分组表里没有环境因子（数字列）。请补上 pH、有机碳、含水量等列，每个样品一个数。",
            "No soil property was given; add numeric columns to the groups table.",
        )
        return refuse(out, settings, notes)
    place_names = [settings["latitude"], settings["longitude"]]
    wanted = [n for n in dict.fromkeys(settings["variables"]) if n not in place_names]
    table = c.numeric_variables(groups, wanted)
    place = coordinates(groups, settings, notes)
    labels = c.group_labels(groups, settings["group"]) if settings["group"] else None
    share = abundance / abundance.sum()

    blocks = c.group_labels(groups, settings["block"]) if settings["block"] else None
    if blocks is not None and blocks.nunique() == len(blocks):
        blocks = None
    if blocks is not None and (table.groupby(blocks.to_numpy()).nunique() <= 1).all().all():
        before = len(blocks)
        every = table if place is None else pd.concat([table, place], axis=1)
        share, every, labels = average_blocks(share, every, blocks, labels)
        table, place = every[wanted], None if place is None else every[place_names]
        blocks = None
        notes.say(
            f"环境因子每个 {settings['block']} 只有一个值，所以 {before} 个样品先按 {settings['block']} 平均，独立单位是 {len(table)} 个。",
            f"Factors have one value per {settings['block']}: {before} samples were averaged to {len(table)} units.",
        )
    n = len(table)
    if n < LEAST_UNITS:
        notes.say(
            f"只有 {n} 个独立样品，少于 {LEAST_UNITS} 个，和环境因子的关系没法可靠检验。请增加独立的采样点。",
            f"Only {n} independent samples; at least {LEAST_UNITS} are needed.",
            first=True,
        )
        return refuse(out, settings, notes)

    for name, sample, value, middle in far_from_the_rest(table):
        notes.say(
            f"{name} 在 {sample} 是 {plain_number(value)}，和其他样品差得很远（中位数 {plain_number(middle)}）。"
            "请先查是不是录入错误或单位不同：这样一个值会让 dbRDA 这类按距离做的检验几乎失去检出能力，"
            "而按秩算的相关不受影响，两处结论可能对不上。",
            f"{name} is {plain_number(value)} in {sample}, far from the median of {plain_number(middle)}; "
            "check it before reading the tests.",
        )

    rng_seed, times = settings["seed"], settings["permutations"]
    part_of = None if blocks is None else blocks.to_numpy()
    distance = o.bray_curtis(share)

    def g_of(rows):
        return o.gower(distance[np.ix_(rows, rows)])

    def orders_of(size, inner=None):
        return o.shuffle_rows(size, inner, times, np.random.default_rng(rng_seed))

    whole = g_of(np.ones(n, dtype=bool))
    orders = orders_of(n, part_of)

    # Space first: which spatial patterns the community has at all.
    space, space_names = None, []
    if place is not None and blocks is not None:
        notes.say(
            f"有 {settings['block']} 时只在 {settings['block']} 内比较，没有另外扣除地理位置的影响。",
            "With blocks, samples are compared within blocks; space was not allowed for separately.",
        )
    elif place is not None:
        terms, names = o.spatial_terms(place.iloc[:, 0].to_numpy(), place.iloc[:, 1].to_numpy())
        # No more eigenvectors than leave room for a global test.
        keep = min(terms.shape[1], n // 2)
        most = max(1, n // settings["samples_per_factor"])
        chosen, _, _ = o.forward(terms[:, :keep], whole, orders, alpha, None, most)
        space_names = [names[i] for i in chosen]
        space = terms[:, chosen]

    def space_of(rows):
        if space is None:
            return None
        patterns = o.spatial_patterns(*place[rows].to_numpy().T)
        signs = np.random.default_rng(rng_seed).choice([-1.0, 1.0], (min(times, 999), patterns.shape[1]))
        return o.Space(patterns, signs, space[rows])

    tests = single_tests(g_of, table, orders_of, part_of, space_of)
    c.write_table(out / "factor_tests.tsv", tests)
    tables.append(("factor_tests.tsv", "每个因子单独检验的结果", "Every factor alone"))
    tested = tests[tests["status"] == "tested"]
    for status, zh, en in (
        ("too_few_samples", f"有数据的样品不到 {LEAST_UNITS} 个", "measured in too few samples"),
        ("constant", "在所有样品里都一样", "the same in all samples"),
        ("constant_within_blocks", "在每个区组内都一样，区组内没法检验", "constant within every block"),
    ):
        names = tests.loc[tests["status"] == status, "factor"]
        if len(names):
            notes.say(f"{'、'.join(names)} 没有检验：{zh}。", f"Not tested, {en}: {', '.join(names)}.")
    if tested.empty:
        return refuse(out, settings, notes)
    figures.append(
        (
            draw_tests(tests, out / "factor_tests", alpha),
            "每个因子单独能对上多少群落差异（校正 R²）",
            "Factors alone",
        )
    )
    clear = tested[tested["q"] <= alpha].sort_values("adjusted_r2", ascending=False, kind="stable")
    best = tested.sort_values("adjusted_r2", ascending=False, kind="stable").iloc[0]
    if len(clear):
        listed = "、".join(f"{r.factor}（{percent(r.adjusted_r2)}）" for r in clear.itertuples())
        zh = f"单独看，{len(tested)} 个因子里有 {len(clear)} 个和群落差异显著相关（括号里是校正 R²）：{listed}。"
        en = (
            f"Alone, {len(clear)} of {len(tested)} factors are related to community differences: "
            + ", ".join(f"{r.factor} (adjusted R2 {percent(r.adjusted_r2)})" for r in clear.itertuples())
        )
        if space is not None:
            left = [r.factor for r in clear.itertuples() if r.q_beyond_space <= alpha]
            lost = [r.factor for r in clear.itertuples() if not r.q_beyond_space <= alpha]
            zh += f"扣除地理位置的影响后，{'、'.join(left) + ' 仍然显著' if left else '没有一个仍然显著'}。"
            en += f". Beyond space: {', '.join(left) if left else 'none'} remain significant"
            if lost:
                zh += f"{'、'.join(lost)} 的关系可能只是因为离得近的地方本来就相似。"
        en += "."
    else:
        zh = (
            f"{len(tested)} 个因子单独检验都没有达到显著（对上最多的是 {best['factor']}，校正 R² {percent(best['adjusted_r2'])}，"
            f"校正后 {p_text(best['q'])}）。没有找到关系，不等于没有关系。"
        )
        en = f"None of {len(tested)} factors is significant alone; this is not evidence of no relation."
    findings.append((zh, en, {r.factor: r.adjusted_r2 for r in tested.itertuples()}))

    # Several factors together.
    share_missing = table.isna().mean()
    usable = [n_ for n_ in tested["factor"] if share_missing[n_] <= settings["max_missing"]]
    sparse = [n_ for n_ in tested["factor"] if n_ not in usable]
    if sparse:
        notes.say(
            f"{'、'.join(sparse)} 缺失太多（超过 {settings['max_missing'] * 100:g}%），只做了单独检验，没有放进多因子分析。",
            f"Too many missing values for the joint model: {', '.join(sparse)}.",
        )
    full = table[usable].notna().all(axis=1).to_numpy()
    if not full.all() and usable:
        gone = "、".join(table.index[~full])
        notes.say(
            f"多因子分析去掉了有缺失值的样品：{gone}（没有用估计值填补）。",
            f"Samples left out of the joint model for missing values: {gone}.",
        )
    rows, selected, kept = [], [], []
    size = int(full.sum())
    inner_blocks = None if part_of is None else part_of[full]
    given = None if part_of is None else o.basis(pd.get_dummies(inner_blocks).to_numpy(float))
    data = table.loc[full, usable]
    if usable:
        kept, vif, dropped = drop_collinear(data, settings["max_vif"])
        for item in dropped:
            rows.append(
                {
                    "factor": item["factor"],
                    "vif": item["vif"],
                    "status": "collinear",
                    "most_related_to": item["partner"],
                    "pearson_r": item["r"],
                }
            )
            notes.say(
                f"{item['factor']} 没有放进多因子模型：它和其他因子重复（VIF = {min(item['vif'], 9999):.1f}，和 {item['partner']} 的相关系数 "
                f"{item['r']:.2f}）。这不说明它不重要，只是这组数据分不开它们。",
                f"{item['factor']} left out of the joint model as collinear (VIF {min(item['vif'], 9999):.1f}, r = {item['r']:.2f} "
                f"with {item['partner']}).",
            )
    room = size - (0 if given is None else given.shape[1])
    if len(kept) >= 2 and room < settings["samples_per_factor"] * len(kept):
        notes.say(
            f"没有做多因子分析：{len(kept)} 个因子需要至少 {settings['samples_per_factor'] * len(kept)} 个独立样品，现在能用的是 {room} 个。"
            "样品太少时，因子再没用也能“解释”很多。请在 soil.yaml 的 environment 里只留最想问的几个因子，或增加样品。",
            f"No joint model: {len(kept)} factors need {settings['samples_per_factor'] * len(kept)} samples, {room} are available.",
        )
        rows += [{"factor": n_, "vif": vif[n_], "status": "not_modelled"} for n_ in kept]
    elif len(kept) >= 2:
        g = g_of(full)
        x = data[kept].to_numpy()
        inner = orders_of(size, inner_blocks)
        near = space_of(full)
        chosen, _, joint = o.forward(x, g, inner, alpha, given, None, near)
        selected = [kept[i] for i in chosen]
        rows += [
            {"factor": n_, "vif": vif[n_], "status": "selected" if n_ in selected else "not_selected"}
            for n_ in kept
        ]
        if selected:
            final = o.fit(x[:, chosen], g, inner, given, near)
            zh = f"几个因子一起看，逐步选出 {'、'.join(selected)}，{'合起来' if len(selected) > 1 else ''}对上 {percent(final.adjusted)} 的群落差异（校正 R²，{p_text(final.p)}）。"
            en = f"Together, {', '.join(selected)} were selected; adjusted R2 {percent(final.adjusted)} ({p_text(final.p)})."
            findings.append((zh, en, {"adjusted_r2": final.adjusted, "p": final.p, "selected": selected}))
        else:
            zh = f"几个因子一起看（{'、'.join(kept)}），整体没有达到显著（{p_text(joint.p)}），所以没有再挑选因子。"
            en = f"All factors together are not significant ({p_text(joint.p)}), so none was selected."
            findings.append((zh, en, {"adjusted_r2": joint.adjusted, "p": joint.p}))
        shown = selected if len(selected) >= 2 else kept
        colours = None if labels is None else labels[full]
        if picture := draw_ordination(g, data[shown].to_numpy(), shown, colours, out / "ordination"):
            figures.append(
                (
                    picture,
                    "dbRDA 排序图：点是样品，箭头是因子增大的方向",
                    "dbRDA of the community on the factors",
                )
            )
    if rows:
        columns = ["factor", "status", "vif", "most_related_to", "pearson_r"]
        c.write_table(out / "model_factors.tsv", pd.DataFrame(rows).reindex(columns=columns))
        tables.append(
            ("model_factors.tsv", "多因子模型里每个因子的去留和原因", "Factors kept, dropped or selected")
        )

    # Variation partitioning, among sets of factors and space.
    if kept:
        sets = sets_of({"kept": kept, "all": wanted}, settings["factor_sets"])
        parts = {name: data[names].to_numpy() for name, names in sets.items()}
        if space_names:
            parts["space"] = space[full]
        used = sum(v.shape[1] for v in parts.values())
        if len(parts) > 3:
            raise c.TableError("factor_sets: at most three sets, space included")
        if blocks is not None:
            notes.say("有区组时没有做变差分解。", "No variation partitioning with blocks.")
        elif len(parts) >= 2 and size < 3 * used:
            notes.say(
                f"没有做变差分解：各组因子加起来有 {used} 个，至少需要 {3 * used} 个样品，现在是 {size} 个。",
                f"No variation partitioning: {used} terms need {3 * used} samples.",
            )
        elif len(parts) >= 2:
            split = partition_table(parts, sets, space_names, g_of(full), orders_of(size), space_of(full))
            c.write_table(out / "variation_partitioning.tsv", split)
            tables.append(
                ("variation_partitioning.tsv", "各组因子单独和共同对上的部分", "Fractions of variation")
            )
            figures.append(
                (
                    draw_partition(split, out / "variation_partitioning"),
                    "变差分解（校正 R²）",
                    "Variation partitioning",
                )
            )
            only = split[split["p"].notna()]
            zh = "变差分解：" + "，".join(
                f"只属于{SET_NAMES.get(r.fraction.removesuffix(' only'), r.fraction.removesuffix(' only'))}的占 {percent(r.adjusted_r2)}（{p_text(r.p)}）"
                for r in only.itertuples()
            )
            shared = split[split["fraction"].str.startswith("shared")]["adjusted_r2"].sum()
            rest = split.iloc[-1]["adjusted_r2"]
            zh += f"，几组共有、分不开的占 {percent(shared)}，没有对上的占 {percent(rest)}。"
            en = "Variation partitioning: " + ", ".join(
                f"{r.fraction} {percent(r.adjusted_r2)}" for r in only.itertuples()
            )
            en += f", shared {percent(shared)}, unexplained {percent(rest)}."
            findings.append((zh, en, dict(zip(split["fraction"], split["adjusted_r2"]))))
            if (split["adjusted_r2"] < 0).any():
                notes.say(
                    "变差分解里有负值，照实写出：负的单独部分等于没有贡献，负的共有部分说明两组因子互相遮掩。",
                    "Negative fractions are reported as they are; they mean no contribution, or suppression.",
                )
            detail = "；".join(f"{SET_NAMES.get(k, k)}：{'、'.join(v)}" for k, v in sets.items())
            notes.say(
                f"变差分解的分组是：{detail}"
                + (f"；空间：{'、'.join(space_names)}。" if space_names else "。"),
                "Sets: " + "; ".join(f"{k}: {', '.join(v)}" for k, v in sets.items()) + ".",
            )
        else:
            notes.say(
                "只有一组因子，没有做变差分解；提供经纬度，或气候和土壤两类因子，就可以做。",
                "Only one set of factors, so no variation partitioning.",
            )

    # Taxa: only where the whole table can be read back to samples or blocks.
    counted = abundance if len(share.columns) == len(abundance.columns) else share
    logs = taxa_table(counted, taxonomy, settings["rank"], settings["top"])
    if logs.shape[1] >= 2:
        taxa = taxa_correlations(logs, table[list(tested["factor"])], orders_of, part_of, space_of)
        c.write_table(out / "taxa_correlations.tsv", taxa)
        tables.append(
            (
                "taxa_correlations.tsv",
                "主要类群和各因子的秩相关",
                "Rank correlations of main taxa and factors",
            )
        )
        figures.append(
            (
                draw_taxa(taxa, out / "taxa_correlations", alpha),
                "主要类群和各因子的相关，* 为校正后显著",
                "Taxa and factors",
            )
        )
        sure = taxa[taxa["q"] <= alpha]
        if len(sure):
            top = sure.loc[sure["spearman"].abs().idxmax()]
            zh = (
                f"主要类群和因子的 {int(taxa['p'].notna().sum())} 个相关里，校正后有 {len(sure)} 个显著；最强的是 {top['taxon']} 和 "
                f"{top['factor']}（Spearman ρ = {top['spearman']:.2f}）。"
            )
            en = f"{len(sure)} of {int(taxa['p'].notna().sum())} taxon-factor correlations are significant; strongest: {top['taxon']} with {top['factor']} (rho {top['spearman']:.2f})."
            values = {
                "significant": len(sure),
                "taxon": top["taxon"],
                "factor": top["factor"],
                "rho": top["spearman"],
            }
            if "q_beyond_space" in taxa:
                stays = sure[sure["q_beyond_space"] <= alpha]
                values["significant_beyond_space"] = len(stays)
                if len(stays):
                    best = stays.loc[stays["spearman"].abs().idxmax()]
                    zh += (
                        f"扣除地理位置的影响后还剩 {len(stays)} 个，其中最强的是 {best['taxon']} 和 "
                        f"{best['factor']}（ρ = {best['spearman']:.2f}）。"
                    )
                    en += (
                        f" Allowing for nearness, {len(stays)} remain, the strongest being {best['taxon']} with "
                        f"{best['factor']} (rho {best['spearman']:.2f})."
                    )
                else:
                    zh += "但扣除地理位置的影响后一个都不剩：这些相关多半只是因为离得近的地方本来就相似。"
                    en += (
                        " None of them remains once nearness is allowed for: they are likely to come from "
                        "nearby places being alike."
                    )
        else:
            zh = f"主要类群和因子的 {int(taxa['p'].notna().sum())} 个相关，校正后没有一个显著。"
            en, values = "No taxon-factor correlation is significant after adjustment.", {"significant": 0}
        findings.append((zh, en, values))

    if place is not None:
        km = o.kilometres(place.iloc[:, 0].to_numpy(), place.iloc[:, 1].to_numpy())
        r, p = o.mantel(distance, km, orders)
        upper = np.triu_indices(n, 1)
        pairs = pd.DataFrame(
            {
                "sample_1": table.index[upper[0]],
                "sample_2": table.index[upper[1]],
                "kilometres": km[upper],
                "similarity": 1 - distance[upper],
            }
        )
        c.write_table(out / "distance_decay.tsv", pairs)
        tables.append(
            ("distance_decay.tsv", "每对样品的距离和相似度", "Distance and similarity of every pair")
        )
        apart = pairs[pairs["kilometres"] > 0]
        slope, start = np.polyfit(np.log10(apart["kilometres"]), apart["similarity"], 1)
        falls = p <= alpha and r > 0
        figures.append(
            (
                draw_decay(apart, (start, slope) if falls else None, out / "distance_decay"),
                "离得越远，群落越不像吗",
                "Distance decay",
            )
        )
        if falls:
            zh = f"离得越远群落越不同（Mantel ρ = {r:.2f}，{p_text(p)}）：距离每增加到 10 倍，相似度变化 {slope:+.3f}。"
            en = f"Communities differ more with distance (Mantel rho {r:.2f}, {p_text(p)}); similarity changes {slope:+.3f} per tenfold distance."
        else:
            zh = f"没有看到“离得越远群落越不同”（Mantel ρ = {r:.2f}，{p_text(p)}）。"
            en = f"No distance decay (Mantel rho {r:.2f}, {p_text(p)})."
        findings.append((zh, en, {"mantel_rho": r, "p": p, "slope_per_log10_km": slope}))

    notes.say(
        "这些都是相关：土壤性质可能影响群落，群落也可能改变土壤，还可能两者都受第三个没测的因素影响。文中的“对上”“解释”都只是统计上的说法。",
        "These are associations; they show neither direction nor cause.",
        first=True,
    )
    if place is None:
        notes.say(
            "没有用上经纬度，不能排除“离得近所以又像、土壤又一样”造成的假关系。",
            "Without coordinates, relations caused by nearness alone cannot be excluded.",
        )
    how = (
        f"置换只在 {settings['block']} 内进行，并扣除 {settings['block']} 的差别；"
        if blocks is not None
        else ""
    )
    beyond = (
        "；空间用经纬度和正相关的 Moran 特征向量（dbMEM）表示，“扣除地理位置”和其余检验的 p 值来自保持空间自相关的随机替代数据（Moran 谱随机化），并以前向选择出的空间变量为条件再检验一次，取较大的 p 值"
        if place is not None
        else ""
    )
    c.write_summary(
        out / "summary.json",
        module="environment_links",
        question=QUESTION,
        method={
            "zh": f"对相对丰度计算 Bray-Curtis 距离，用基于距离的冗余分析（dbRDA）检验环境因子，{times} 次置换，{how}R² 为校正值，"
            f"p 值用 Benjamini-Hochberg 法校正；多因子模型先按 VIF ≤ {settings['max_vif']} 去掉重复的因子，再用双重停止准则前向选择{beyond}。"
            "主要类群做中心对数比变换后与各因子计算 Spearman 相关。"
            "距离衰减用 Mantel 秩相关，p 是双侧的（vegan 的 mantel 给的是单侧，所以那边的 p 约为这里的一半）。",
            "en": f"Bray-Curtis distances of relative abundance were related to factors by distance-based redundancy analysis "
            f"({times} permutations"
            + (f" within {settings['block']}" if blocks is not None else "")
            + "), with adjusted R2 and "
            f"Benjamini-Hochberg adjustment; collinear factors were removed (VIF limit {settings['max_vif']}) before forward selection with "
            "two stopping rules"
            + (
                "; space was represented by coordinates and dbMEM eigenvectors, and tests allowing for space used Moran "
                "spectral randomisation with and without the selected spatial terms, taking the larger p"
                if place is not None
                else ""
            )
            + ". Main taxa were correlated with factors by Spearman rank correlation of centred log-ratios. Distance "
            "decay was tested by a rank Mantel test with a two-sided p (vegan's mantel reports a one-sided p, about "
            "half of this one).",
        },
        findings=[{"text": {"zh": zh, "en": en}, "values": values} for zh, en, values in findings],
        limits=notes,
        tables=[{"file": f, "title": {"zh": zh, "en": en}} for f, zh, en in tables],
        figures=[{"file": f, "title": {"zh": zh, "en": en}} for f, zh, en in figures],
        settings=settings,
    )


def partition_table(parts, sets, space_names, g, orders, space):
    """Fractions in the order: alone, shared, unexplained; what a set has alone is tested."""
    fractions = o.partition(parts, g)
    rows = []
    for names, value in sorted(fractions.items(), key=lambda item: len(item[0])):
        ordered = [n for n in parts if n in names]
        if len(ordered) == 1:
            rest = [parts[n] for n in parts if n != ordered[0]]
            near = None if ordered[0] == "space" else space
            p = o.fit(parts[ordered[0]], g, orders, o.basis(np.hstack(rest)), near).p
            rows.append({"fraction": f"{ordered[0]} only", "adjusted_r2": value, "p": p})
        else:
            rows.append({"fraction": f"shared: {' + '.join(ordered)}", "adjusted_r2": value, "p": np.nan})
    rows.append({"fraction": "unexplained", "adjusted_r2": 1 - sum(fractions.values()), "p": np.nan})
    table = pd.DataFrame(rows)
    members = {f"{k} only": ", ".join(v) for k, v in {**sets, "space": space_names}.items()}
    table["terms"] = table["fraction"].map(members)
    return table


def taxa_correlations(logs, table, orders_of, blocks, space_of):
    """Spearman of every taxon with every factor on the samples where the factor is known; one BH family."""
    pieces = []
    for name in table.columns:
        known = table[name].notna().to_numpy()
        inner = None if blocks is None else blocks[known]
        r, p = o.rank_correlations(
            logs[known].to_numpy(),
            table.loc[known, [name]].to_numpy(),
            orders_of(int(known.sum()), inner),
            inner,
        )
        piece = pd.DataFrame(
            {
                "taxon": logs.columns,
                "factor": name,
                "samples": int(known.sum()),
                "spearman": r[:, 0],
                "p": p[:, 0],
            }
        )
        # Nearness makes these correlations as well, so they get the same surrogate test as the factors
        if space := space_of(known):
            piece["p_beyond_space"] = o.spatial_correlation_p(
                logs[known].to_numpy(), table.loc[known, [name]].to_numpy(), space
            )
        pieces.append(piece)
    result = pd.concat(pieces, ignore_index=True)
    result["q"] = c.adjust_pvalues(result["p"])
    if "p_beyond_space" in result:
        result["q_beyond_space"] = c.adjust_pvalues(result["p_beyond_space"])
    return result


if __name__ == "__main__":
    try:
        main()
    except c.TableError as error:
        raise SystemExit(f"environment_links: {error}") from None
