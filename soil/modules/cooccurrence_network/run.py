"""Co-occurrence networks from compositional counts, with a permutation threshold and fair comparisons."""

import sys
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE)]
import community as c  # noqa: E402
import sparcc as s  # noqa: E402

QUESTION = {
    "zh": "哪些类群总是一起变多变少，这张关系网长什么样，各组一样吗？",
    "en": "Which taxa rise and fall together, and what does the network look like in each group?",
}
ALL = "all samples"
WHOLE = "全部样品"
SMALL = 20
MEASURES = ("edges", "positive_share", "clustering", "modularity")
MEASURE_NAMES = {
    "edges": "边数",
    "positive_share": "正相关的比例",
    "clustering": "聚类系数",
    "modularity": "模块性",
}
ROLES = {
    "network hub": "网络枢纽",
    "module hub": "模块枢纽",
    "connector": "连接者",
    "peripheral": "外围",
}


def shown(name):
    """The name a reader sees: the one network of an ungrouped run is not called "all samples" in Chinese."""
    return WHOLE if name == ALL else name


def merge_repeats(counts, labels, blocks):
    """Samples of one group in one block are repeats: add their counts to one unit."""
    keys = [f"{g}|{b}" for g, b in zip(labels, blocks)]
    order = list(dict.fromkeys(keys))
    if len(order) == len(keys):
        return counts, labels, 0
    merged = counts.T.groupby(np.array(keys)).sum().T[order]
    first = [keys.index(k) for k in order]
    return merged, pd.Series(labels.to_numpy()[first], index=order), sum(keys.count(k) > 1 for k in keys)


def choose_features(counts, min_prevalence, most):
    """Seen in enough samples, then the most abundant; ties by name."""
    seen = (counts > 0).mean(axis=1) >= min_prevalence - 1e-9
    share = (counts / counts.sum()).mean(axis=1)[seen]
    order = sorted(share.index, key=lambda f: (-share[f], str(f)))
    chosen = set(order[:most])
    return [f for f in counts.index if f in chosen], int(seen.sum())


def build(counts, settings, labels=None):
    """(pairs table, limit, expected false share) of one network; with labels, group means are removed."""
    rng = np.random.default_rng(settings["seed"])
    draws, lost = s.log_draws(counts.to_numpy(), settings["draws"], rng), 0
    if labels is not None:
        draws, lost = s.centre(draws, labels), len(set(labels)) - 1
    i, j = np.triu_indices(len(counts), 1)
    r = s.estimate(draws, lost)[i, j]
    null = s.null_sizes(draws, settings["permutations"], rng, labels, lost)
    limit, share, q = s.threshold(r, null, settings["false_edges"])
    names = counts.index
    table = pd.DataFrame({"feature_1": names[i], "feature_2": names[j], "correlation": r, "q": q})
    return table, limit, share


def modules_of(graph, seed, tries=10):
    """Louvain communities, largest first: the best of ``tries`` starts, since one start is a coin toss."""
    best, found = None, []
    for i in range(tries):
        parts = nx.community.louvain_communities(graph, weight=None, seed=seed + i)
        score = nx.community.modularity(graph, parts, weight=None)
        found.append(len(parts))
        if best is None or score > best[0]:
            best = (score, parts)
    parts = sorted((sorted(p, key=str) for p in best[1]), key=lambda p: (-len(p), str(p[0])))
    return parts, sorted(found)


def roles(graph, parts):
    """Within-module degree z and participation coefficient (Guimera & Amaral 2005 Nature 433:895)."""
    module = {n: k for k, part in enumerate(parts) for n in part}
    inside = {n: sum(module[m] == module[n] for m in graph[n]) for n in graph}
    rows = {}
    for n in graph:
        own = [inside[m] for m in parts[module[n]]]
        spread = np.std(own)
        z = (inside[n] - np.mean(own)) / spread if spread > 0 else 0.0
        degree = graph.degree(n)
        links = np.bincount([module[m] for m in graph[n]])
        p = 1 - ((links / degree) ** 2).sum()
        if len(graph) < SMALL:
            role = "network too small"  # among a handful of nodes every position is extreme
        elif z > 2.5:
            role = "network hub" if p > 0.62 else "module hub"
        else:
            role = "connector" if p > 0.62 else "peripheral"
        rows[n] = {"module": module[n] + 1, "zi": z, "pi": p, "role": role}
    return pd.DataFrame.from_dict(rows, orient="index")


def shape(graph, seed):
    """Topological measures; path length is that of the largest connected part."""
    n, m = graph.number_of_nodes(), graph.number_of_edges()
    if m == 0:
        return {"nodes": n, "edges": 0}
    largest = graph.subgraph(max(nx.connected_components(graph), key=len))
    parts, _ = modules_of(graph, seed)
    return {
        "nodes": n,
        "edges": m,
        "mean_degree": 2 * m / n,
        "density": nx.density(graph),
        "clustering": nx.average_clustering(graph),
        "path_length": nx.average_shortest_path_length(largest),
        "largest_part": len(largest),
        "modules": len(parts),
        "modularity": nx.community.modularity(graph, parts, weight=None),
    }


def against_random(graph, seed, times=100):
    """Every measure next to its mean and spread in random networks of as many nodes and edges."""
    own = shape(graph, seed)
    many = pd.DataFrame(
        [shape(nx.gnm_random_graph(own["nodes"], own["edges"], seed=seed + i), seed) for i in range(times)]
    )
    rows = [
        {"measure": k, "value": v, "random_mean": many[k].mean(), "random_sd": many[k].std()}
        for k, v in own.items()
    ]
    for row in rows:
        if row["measure"] in ("nodes", "edges", "mean_degree", "density"):
            row["random_mean"] = row["random_sd"] = np.nan  # equal by construction
    return rows


def graph_of(edges):
    graph = nx.Graph()
    for row in edges.itertuples():
        graph.add_edge(
            row.feature_1,
            row.feature_2,
            correlation=row.correlation,
            sign="positive" if row.correlation > 0 else "negative",
        )
    return graph


def quick(draws, limit, seed):
    """The compared measures of one subsample, with the shared limit."""
    r = s.estimate(draws)
    i, j = np.triu_indices(len(r), 1)
    good = np.abs(r[i, j]) >= limit
    graph = nx.Graph(list(zip(i[good].tolist(), j[good].tolist())))
    if not good.any():
        return [0.0, np.nan, np.nan, np.nan]
    parts = nx.community.louvain_communities(graph, weight=None, seed=seed)
    return [
        float(good.sum()),
        float((r[i, j][good] > 0).mean()),
        nx.average_clustering(graph),
        nx.community.modularity(graph, parts, weight=None),
    ]


def compare(counts, labels, names, settings, repeats=20):
    """Networks of the same features, the same number of samples and one limit; p from exchanged labels.

    Returns rows of the table, the features and the samples used.
    """
    own = [
        set(choose_features(counts.loc[:, (labels == n).to_numpy()], settings["min_prevalence"], 10**9)[0])
        for n in names
    ]
    shared = [f for f in counts.index if all(f in o for o in own)]
    picked, _ = choose_features(counts.loc[shared], 0, 100)
    size = min(int((labels == n).sum()) for n in names)
    if len(picked) < 10:
        return [], picked, size
    rng = np.random.default_rng(settings["seed"])
    used = labels.isin(names).to_numpy()
    who = labels[used].to_numpy()
    # The centre of the log-ratios of a sample should not depend on which features are compared.
    draws = s.log_draws(counts.loc[picked].to_numpy()[:, used], 3, rng)
    draws = s.centre(draws, who)
    rows_of = {n: np.flatnonzero(who == n) for n in names}

    def take(rows):
        return draws[:, rng.choice(rows, size, replace=False)]

    pool = [
        np.abs(s.estimate(s.shuffled(take(np.arange(len(who))), rng))[np.triu_indices(len(picked), 1)])
        for _ in range(30)
    ]
    limit = float(np.quantile(np.concatenate(pool), 0.999))
    seen = {
        n: np.array([quick(take(rows_of[n]), limit, settings["seed"]) for _ in range(repeats)]) for n in names
    }
    result = []
    for a, b in combinations(names, 2):
        both = np.concatenate([rows_of[a], rows_of[b]])
        differences = []
        for _ in range(settings["permutations"]):
            mixed = rng.permutation(both)
            first = quick(draws[:, mixed[:size]], limit, settings["seed"])
            second = quick(draws[:, mixed[size : 2 * size]], limit, settings["seed"])
            differences.append(np.subtract(first, second))
        differences = np.array(differences)
        for k, measure in enumerate(MEASURES):
            x, y = seen[a][:, k], seen[b][:, k]
            row = {"measure": measure, "group_1": a, "group_2": b}
            known = np.isfinite(x).any() and np.isfinite(y).any()
            for side, v in ((1, x), (2, y)):
                v = v[np.isfinite(v)]
                low, middle, high = np.quantile(v, [0.025, 0.5, 0.975]) if len(v) else [np.nan] * 3
                row |= {f"median_{side}": middle, f"low_{side}": low, f"high_{side}": high}
            null = differences[:, k][np.isfinite(differences[:, k])]
            if known and len(null) >= 20:
                gap = abs(np.nanmean(x) - np.nanmean(y))
                row["p"] = (1 + (np.abs(null) >= gap - 1e-12).sum()) / (len(null) + 1)
            else:
                row["p"] = np.nan
            result.append(row)
    for row, q in zip(result, c.adjust_pvalues([r["p"] for r in result])):
        row["q"] = q
    return result, picked, size


def names_of(features, taxonomy):
    """'OTU1 (Genus)': the lowest rank that has a name."""
    if taxonomy is None:
        return {f: f for f in features}
    known = taxonomy.reindex(features)
    lowest = known.where(~known.isin(c.MISSING)).ffill(axis=1).iloc[:, -1]
    return {f: f if pd.isna(v) else f"{f} ({v})" for f, v in lowest.items()}


# --- figures -----------------------------------------------------------------------------------------------


def layout(graph, seed):
    """Every connected part laid out by itself, then packed from the largest outwards without overlap."""
    place, taken = {}, []
    for part in sorted(nx.connected_components(graph), key=lambda p: (-len(p), str(min(p, key=str)))):
        part = sorted(part, key=str)
        radius = np.sqrt(len(part))
        inner = nx.Graph()
        inner.add_nodes_from(part)
        inner.add_edges_from((a, b) for a, b in graph.edges(part))
        own = nx.spring_layout(inner, k=2 / np.sqrt(len(part)), iterations=300, seed=seed, scale=radius)
        spot, step = np.zeros(2), 0
        while any(np.hypot(*(spot - xy)) < radius + r + 1 for xy, r in taken):
            step += 1
            spot = 0.12 * np.sqrt(step) * np.array([np.cos(2.4 * step), np.sin(2.4 * step)]) * 1.5
        taken.append((spot, radius))
        place |= {n: own[n] + spot for n in part}
    return place


def draw_networks(networks, names, stem, seed):
    columns = min(2, len(networks))
    lines = -(-len(networks) // columns)
    figure, axes = plt.subplots(lines, columns, figsize=(6 * columns, 5.6 * lines), squeeze=False)
    for axis in axes.flat:
        axis.set_axis_off()
    for axis, (name, net) in zip(axes.flat, networks.items()):
        graph, nodes = net["graph"], net["nodes"]
        axis.set_title(
            f"{name} ({net['samples']} samples, {len(graph)} nodes, {graph.number_of_edges()} edges)",
            fontsize=10,
        )
        if not len(graph):
            axis.text(0.5, 0.5, "No edge beyond chance", ha="center", va="center", transform=axis.transAxes)
            continue
        place = layout(graph, seed)
        for sign, colour, style in (("positive", "#8A8A8A", "-"), ("negative", "#D55E00", "--")):
            some = [(a, b) for a, b, kind in graph.edges(data="sign") if kind == sign]
            if some:
                nx.draw_networkx_edges(
                    graph, place, some, ax=axis, edge_color=colour, style=style, width=0.8, alpha=0.6
                )
        palette = [colour for colour in c.COLOURS if colour not in ("#D55E00", "#000000")]
        big = [k for k, size in nodes["module"].value_counts().sort_index().items() if size >= 3][
            : len(palette)
        ]
        for k in [*big, None]:
            part = [
                n for n in graph if (nodes.loc[n, "module"] == k if k else nodes.loc[n, "module"] not in big)
            ]
            if part:
                sizes = [28 + 22 * graph.degree(n) for n in part]
                xy = np.array([place[n] for n in part])
                axis.scatter(
                    *xy.T,
                    s=sizes,
                    color=palette[big.index(k)] if k else "#D9D9D9",
                    edgecolors="white",
                    linewidths=0.6,
                    zorder=2,
                    label=f"Module {k}" if k else "Small modules",
                )
        lead = sorted(graph, key=lambda n: (-graph.degree(n), str(n)))[:12]
        span = np.ptp(np.array(list(place.values())), axis=0).max() + 1
        labelled = []
        for n in lead:
            if any(
                abs(place[n][0] - x) < 0.2 * span and abs(place[n][1] - y) < 0.05 * span for x, y in labelled
            ):
                continue  # its label would cover another one
            labelled.append(place[n])
            axis.annotate(
                names[n],
                place[n],
                xytext=(0, 7),
                textcoords="offset points",
                ha="center",
                fontsize=7,
                zorder=3,
                bbox={"facecolor": "white", "alpha": 0.75, "edgecolor": "none", "pad": 0.6},
            )
        axis.plot([], [], color="#8A8A8A", label="Positive")
        axis.plot([], [], color="#D55E00", linestyle="--", label="Negative")
        legend = axis.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 0), ncols=4)
        for handle in legend.legend_handles:
            if hasattr(handle, "set_sizes"):
                handle.set_sizes([40])
        axis.margins(0.08)
    files = c.save_figure(figure, stem)
    plt.close(figure)
    return files[1]


def draw_roles(networks, names, stem):
    filled = {k: v for k, v in networks.items() if len(v["graph"]) >= SMALL}
    figure, axes = plt.subplots(
        1, len(filled), figsize=(4.3 * len(filled), 3.9), squeeze=False, sharex=True, sharey=True
    )
    for axis, (name, net) in zip(axes[0], filled.items()):
        nodes = net["nodes"]
        for role, colour, mark in (
            ("peripheral", "#9E9E9E", "o"),
            ("connector", "#0072B2", "s"),
            ("module hub", "#E69F00", "^"),
            ("network hub", "#D55E00", "D"),
        ):
            part = nodes[nodes["role"] == role]
            axis.scatter(
                part["pi"],
                part["zi"],
                s=20,
                color=colour,
                marker=mark,
                alpha=0.8,
                linewidths=0,
                label=f"{role.capitalize()} ({len(part)})",
            )
        axis.axhline(2.5, color="black", linewidth=0.7, linestyle="--")
        axis.axvline(0.62, color="black", linewidth=0.7, linestyle="--")
        axis.set(title=name, xlabel="Among-module connectivity Pi")
        axis.legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncols=2)
        axis.spines[["top", "right"]].set_visible(False)
    top = max(3.0, max(v["nodes"]["zi"].max() for v in filled.values()) + 0.3)
    axes[0][0].set(ylabel="Within-module connectivity Zi", xlim=(-0.03, 0.9), ylim=(None, top))
    figure.tight_layout()
    files = c.save_figure(figure, stem)
    plt.close(figure)
    return files[1]


# --- the analysis ------------------------------------------------------------------------------------------


def text(zh, en):
    return {"zh": zh, "en": en}


def same_numbers(counts):
    """Groups of samples whose numbers are the same throughout, in the order of the table."""
    seen = {}
    for name in counts.columns:
        seen.setdefault(tuple(counts[name].to_numpy()), []).append(name)
    return [group for group in seen.values() if len(group) > 1]


def main(argv=None):
    inputs, settings, out = c.start(__file__, argv)
    counts = c.read_abundance(inputs["abundance"])
    groups = c.read_groups(inputs["groups"], counts.columns)
    taxonomy = c.read_labels(inputs["taxonomy"]) if inputs["taxonomy"] else None
    names = names_of(counts.index, taxonomy)
    labels = (
        c.group_labels(groups, settings["group"]) if settings["group"] else pd.Series(ALL, index=groups.index)
    )
    limits, findings, least = [], [], settings["min_samples"]
    method = text(
        f"由原始计数经 Dirichlet 抽样（{settings['draws']} 次）估计各类群比例，用 SparCC 算法计算适合成分数据的相关，取中位数；"
        f"把每个类群在样品间各自打乱 {settings['permutations']} 次得到偶然相关的大小，阈值取使偶然边不超过 {settings['false_edges'] * 100:g}% 的最小相关系数。"
        "模块用 Louvain 算法划分，节点角色按 Zi = 2.5、Pi = 0.62 划分，拓扑参数和 100 个同样节点数、边数的随机网络比较。",
        f"Correlations suited to compositional data were estimated with the SparCC algorithm from {settings['draws']} Dirichlet draws of the "
        f"counts; the limit is the smallest correlation at which edges expected by chance ({settings['permutations']} permutations) are at "
        f"most {settings['false_edges'] * 100:g}% of edges. Modules were found with the Louvain algorithm, node roles use Zi = 2.5 and "
        "Pi = 0.62, and topology was compared with 100 random networks of equal size.",
    )

    def refuse(zh, en):
        c.write_summary(
            out / "summary.json",
            module="cooccurrence_network",
            question=QUESTION,
            method=method,
            findings=[],
            limits=[text(zh, en), *limits],
            settings=settings,
            state=c.NOT_APPLICABLE,
        )

    if (counts.to_numpy() != np.floor(counts.to_numpy())).any():
        return refuse(
            "丰度表里有小数，不是原始计数；这个方法要用 reads 条数估计误差，请换成没有标准化过的计数表。",
            "The table is not read counts, which this method needs.",
        )
    doubled = same_numbers(counts)
    if doubled:
        # The same sample entered twice is not a second sample: it invents an agreement in every pair
        keep = [name for group in doubled for name in group[1:]]
        counts, labels = counts.drop(columns=keep), labels.drop(index=keep)
        said = "；".join("、".join(group) + f"（留下 {group[0]}）" for group in doubled)
        said_en = "; ".join(", ".join(group) + f" (kept {group[0]})" for group in doubled)
        limits.append(
            text(
                f"这些样品的数字一模一样，是同一份数据重复录入，每组只算一个样品：{said}。"
                "重复的样品会在每一对类群上造出一致的变化，让网络看起来更密。",
                f"These samples hold the same numbers throughout and were counted once: {said_en}. A sample "
                "entered twice invents agreement in every pair of taxa.",
            )
        )
    if settings["block"]:
        counts, labels, repeats = merge_repeats(counts, labels, c.group_labels(groups, settings["block"]))
        if repeats:
            limits.append(
                text(
                    f"{repeats} 个样品是同一区组同一组的重复取样，已合并计数；独立样品是 {len(labels)} 个。",
                    f"{repeats} repeated samples were merged; {len(labels)} independent samples remain.",
                )
            )
    low = settings["draws"] < 30 or settings["permutations"] < 300
    limits.append(
        text(
            "边数、聚类系数、模块性都来自随机抽样，换一个随机种子就会变。例子的数据（48 个样品、60 个类群）"
            "在默认设置下换四个种子：边数 94–97，聚类系数 0.65–0.73，模块个数 3 或 4，另一张网的模块性 "
            "0.018–0.061。所以这些数字只说明大致的量级，不要当精确值；比较各组请看“同样样品数”的那张表，"
            "它用 20 次重复抽样和置换检验。"
            + (
                f"这次的 {settings['draws']} 次抽样、{settings['permutations']} 次置换还低于默认值"
                "（30 和 300），变动会更大。"
                if low
                else ""
            ),
            "The edge count, clustering and modularity come from random draws and move with the seed: on the "
            "example (48 samples, 60 features) four seeds at the defaults gave 94-97 edges, clustering "
            "0.65-0.73, three or four modules, and modularity 0.018-0.061 in the other network. Read them as "
            "orders of magnitude; compare groups with the equal-size table, which repeats the sampling 20 times."
            + (
                f" This run used {settings['draws']} draws and {settings['permutations']} permutations, below "
                "the defaults of 30 and 300, so the movement is larger."
                if low
                else ""
            ),
        )
    )
    sizes = {n: int((labels == n).sum()) for n in dict.fromkeys(labels)}
    enough = [n for n in sizes if sizes[n] >= least]
    small = [n for n in sizes if sizes[n] < least]
    listed = "、".join(f"{shown(n)}（{sizes[n]} 个）" for n in small)
    listed_en = ", ".join(f"{n} ({sizes[n]})" for n in small)
    centred = None
    if enough:
        jobs = {n: counts.loc[:, (labels == n).to_numpy()] for n in enough}
        if small:
            limits.append(
                text(
                    f"{listed} 不到 {least} 个独立样品，没有建网络。",
                    f"No network, fewer than {least} samples: {listed_en}.",
                )
            )
    elif len(labels) - len(sizes) + 1 >= least:
        jobs, centred = {ALL: counts}, labels.to_numpy()
        limits.append(
            text(
                f"每组都不到 {least} 个独立样品（{listed}），没法分组建网络；改用全部 {len(labels)} 个样品建一张，并先扣除各组平均值的差别。不能用它说各组的网络有什么不同。",
                f"Every group has fewer than {least} samples, so one network was built from all, after removing group means.",
            )
        )
    else:
        return refuse(
            f"独立样品太少（{listed}），一张网至少要 {least} 个。样品少时，两个毫无关系的类群也常常看起来高度相关；真有的关系也几乎找不到。",
            f"Too few independent samples ({listed_en}); a network needs at least {least}.",
        )

    networks, edges, nodes, topology = {}, [], [], []
    for name, part in jobs.items():
        chosen, seen = choose_features(part, settings["min_prevalence"], settings["max_features"])
        if len(chosen) < 10:
            limits.append(
                text(
                    f"{shown(name)}：只有 {len(chosen)} 个类群出现得够多，少于 10 个，没有建网络。",
                    f"{name}: only {len(chosen)} features are prevalent enough; 10 are needed.",
                )
            )
            continue
        table, limit, share = build(part.loc[chosen], settings, centred)
        unsure = table[table["correlation"].isna()]
        if len(unsure):
            counted = pd.concat([unsure["feature_1"], unsure["feature_2"]]).value_counts()
            some = "、".join(str(f) for f in counted.index[:5]) + ("…" if len(counted) > 5 else "")
            limits.append(
                text(
                    f"{shown(name)}：{len(unsure)} 对类群的相关系数解不出来（算出来超过 ±1，"
                    f"多半是其中一个在样品之间几乎不变），没有当作边；牵涉最多的是 {some}。",
                    f"{name}: {len(unsure)} pairs had no estimate (beyond +-1) and are not edges; {some}.",
                )
            )
        kept = table[table["q"] <= settings["false_edges"]]
        graph = graph_of(kept)
        net = {
            "graph": graph,
            "samples": part.shape[1],
            "features": len(chosen),
            "seen": seen,
            "limit": limit,
            "nodes": pd.DataFrame(),
        }
        if len(graph):
            info = roles(graph, modules_of(graph, settings["seed"])[0])
            info["degree"] = [graph.degree(n) for n in info.index]
            info["positive_links"] = [
                sum(d["sign"] == "positive" for d in graph[n].values()) for n in info.index
            ]
            info["betweenness"] = pd.Series(nx.betweenness_centrality(graph))
            info["mean_percent"] = (part / part.sum()).mean(axis=1)[info.index] * 100
            net["nodes"] = info
            nodes.append(info.rename_axis("feature").reset_index().assign(network=name))
            topology += [{"network": name, **row} for row in against_random(graph, settings["seed"])]
            topology.append(
                {"network": name, "measure": "positive_share", "value": (kept["correlation"] > 0).mean()}
            )
        topology.append(
            {
                "network": name,
                "measure": "correlation_limit",
                "value": limit if np.isfinite(limit) else np.nan,
            }
        )
        edges.append(kept.assign(network=name))
        networks[name] = net
    if not networks:
        return refuse("没有一组有足够多常见的类群可以建网络。", "No group has enough prevalent features.")

    first = ["network", "feature"]
    order = ["name", "module", "role", "degree", "positive_links", "betweenness", "zi", "pi", "mean_percent"]
    node_table = pd.concat(nodes, ignore_index=True) if nodes else pd.DataFrame(columns=[*first, *order[1:]])
    node_table["name"] = node_table["feature"].map(names)
    c.write_table(out / "nodes.tsv", node_table[[*first, *order]])
    edge_table = pd.concat(edges, ignore_index=True)
    edge_table = edge_table[["network", "feature_1", "feature_2", "correlation", "q"]]
    edge_table["sign"] = np.where(edge_table["correlation"] > 0, "positive", "negative")
    c.write_table(out / "edges.tsv", edge_table)
    c.write_table(
        out / "topology.tsv",
        pd.DataFrame(topology).reindex(columns=["network", "measure", "value", "random_mean", "random_sd"]),
    )
    export = nx.Graph()
    for name, net in networks.items():
        for n, row in net["nodes"].iterrows():
            export.add_node(
                f"{name}|{n}",
                label=str(names[n]),
                network=str(name),
                module=int(row["module"]),
                role=row["role"],
                degree=int(row["degree"]),
            )
        for a, b, d in net["graph"].edges(data=True):
            export.add_edge(
                f"{name}|{a}",
                f"{name}|{b}",
                correlation=float(d["correlation"]),
                weight=abs(float(d["correlation"])),
                sign=d["sign"],
            )
    nx.write_graphml(export, out / "network.graphml")

    for name, net in networks.items():
        graph = net["graph"]
        where = shown(name)
        if not len(graph):
            findings.append(
                {
                    "text": text(
                        f"{where}（{net['samples']} 个样品、{net['features']} 个类群）：没有找到超出偶然的共现关系。样品少时这很常见，不说明类群之间没有关系。",
                        f"{name}: no co-occurrence beyond chance among {net['features']} features.",
                    ),
                    "values": {
                        "network": name,
                        "samples": net["samples"],
                        "features": net["features"],
                        "edges": 0,
                    },
                }
            )
            continue
        values = {r["measure"]: r["value"] for r in topology if r["network"] == name}
        positive = 100 * values["positive_share"]
        findings.append(
            {
                "text": text(
                    f"{where}：{net['samples']} 个样品、{net['features']} 个类群里，{len(graph)} 个类群之间有 {graph.number_of_edges()} 条共现关系（相关系数绝对值至少 {net['limit']:.2f}），"
                    f"{positive:.0f}% 是正相关，分成 {values['modules']} 个模块。",
                    f"{name}: {graph.number_of_edges()} edges between {len(graph)} of {net['features']} features in {net['samples']} samples "
                    f"(|r| at least {net['limit']:.2f}), {positive:.0f}% positive, in {values['modules']} modules.",
                ),
                "values": {"network": name, "samples": net["samples"], "features": net["features"], **values},
            }
        )
        # Louvain starts at random: a module count that moves with the start is not a result
        _, counted = modules_of(graph, settings["seed"])
        if counted[0] != counted[-1]:
            limits.append(
                text(
                    f"{shown(name)}的模块个数不稳：换算法的随机起点会得到 {counted[0]} 到 {counted[-1]} 个"
                    f"（这里写的 {values['modules']} 个是模块性最高的那次）。模块的划分只能当作粗略的分组。",
                    f"{name}: the number of modules moves between {counted[0]} and {counted[-1]} with the "
                    f"starting point of the algorithm ({values['modules']} is the best of them); treat the "
                    "division into modules as rough.",
                )
            )
        hubs = net["nodes"][
            net["nodes"]["role"].isin(["network hub", "module hub", "connector"])
        ].sort_values("degree", ascending=False, kind="stable")
        if len(hubs):
            some = "、".join(f"{names[n]}（{ROLES[r['role']]}）" for n, r in hubs.head(5).iterrows())
            some_en = ", ".join(f"{names[n]} ({r['role']})" for n, r in hubs.head(5).iterrows())
            findings.append(
                {
                    "text": text(
                        f"{where}：按位置算有 {len(hubs)} 个枢纽或连接者，连线最多的是 {some}。它们只是在图上位置特殊。",
                        f"{name}: {len(hubs)} hubs or connectors, the best connected being {some_en}.",
                    ),
                    "values": {"network": name, "hubs": len(hubs)},
                }
            )
    tables = [
        ("edges.tsv", "每条边：两端的类群、相关系数", "Edges"),
        ("nodes.tsv", "每个节点：模块、角色、度、介数", "Nodes"),
        ("topology.tsv", "拓扑参数，和同样大小的随机网络比较", "Topology against random networks"),
    ]
    if len(networks) > 1:
        rows, shared, size = compare(counts, labels, list(networks), settings)
        if rows:
            c.write_table(out / "group_comparison.tsv", pd.DataFrame(rows))
            tables.append(
                (
                    "group_comparison.tsv",
                    "同样样品数、同样类群下各组网络的比较",
                    "Groups compared at equal size",
                )
            )
            clear = [r for r in rows if r["q"] <= 0.05]
            base = f"用同样的 {len(shared)} 个类群、每组同样 {size} 个样品重新建网比较："
            if clear:
                zh = (
                    base
                    + "；".join(
                        f"{MEASURE_NAMES[r['measure']]}，{r['group_1']} 是 {r['median_1']:.3g}，{r['group_2']} 是 {r['median_2']:.3g}（校正后 p = {r['q']:.3f}）"
                        for r in clear
                    )
                    + "。其余没有显著差别。"
                )
                en = (
                    f"At {len(shared)} shared features and {size} samples per group: "
                    + "; ".join(
                        f"{r['measure']} {r['median_1']:.3g} in {r['group_1']}, {r['median_2']:.3g} in {r['group_2']} (adjusted p {r['q']:.3f})"
                        for r in clear
                    )
                    + "."
                )
            else:
                zh = (
                    base
                    + "边数、正相关比例、聚类系数和模块性都没有显著差别。两张图看起来不一样，不能当作各组网络不同的证据。"
                )
                en = f"At {len(shared)} shared features and {size} samples per group, no measure differs significantly."
            findings.insert(
                0,
                {
                    "text": text(zh, en),
                    "values": {
                        "features": len(shared),
                        "samples": size,
                        "significant": len(clear),
                        "comparisons": [
                            {k: r[k] for k in ("measure", "group_1", "group_2", "median_1", "median_2", "q")}
                            for r in rows
                        ],
                    },
                },
            )
            limits.append(
                text(
                    "各组图里的边数不能直接比：样品多的组阈值低、边自然多。要比就看“同样样品数”的那张表。",
                    "Edge counts of the drawn networks cannot be compared directly; use the table at equal sample numbers.",
                )
            )
        else:
            limits.append(
                text(
                    f"各组共有的常见类群只有 {len(shared)} 个，太少，没有比较各组的网络。",
                    "Too few shared features to compare the networks.",
                )
            )
    limits[:0] = [
        text(
            "共现不等于相互作用：两个类群一起变多，更常见的原因是喜欢同样的土壤条件，不是互相帮助；负相关也不等于竞争。",
            "Co-occurrence is not interaction; shared habitat preference is the more common reason.",
        ),
        text(
            "枢纽节点只是图上连线多或位置居中，不等于关键物种；要证明关键作用需要培养或去除实验。",
            "Hubs are not keystone taxa; that needs experiments.",
        ),
        text(
            f"允许约 {settings['false_edges'] * 100:g}% 的边是偶然造成的，单独一条边不要当作证据。样品少时会漏掉大部分真的关系。",
            f"About {settings['false_edges'] * 100:g}% of edges are expected by chance; do not rely on a single edge.",
        ),
    ]
    smallest = min(net["samples"] for net in networks.values())
    if smallest < 25:
        limits.append(
            text(
                f"样品最少的网络只有 {smallest} 个样品；按模拟，每组不到 25 个时大约一半以上的强相关也会漏掉。",
                f"The smallest network has {smallest} samples; below 25, about half or more of even strong correlations are missed.",
            )
        )
    for name, net in networks.items():
        if net["seen"] > net["features"]:
            limits.append(
                text(
                    f"{shown(name)}：够常见的类群有 {net['seen']} 个，只用了丰度最高的 {net['features']} 个。",
                    f"{name}: the {net['features']} most abundant of {net['seen']} prevalent features were used.",
                )
            )
    figures = [
        (
            draw_networks(networks, names, out / "network", settings["seed"]),
            "共现网络：圆越大连线越多，颜色是模块",
            "Networks; size is degree, colour is module",
        )
    ]
    if any(len(n["graph"]) >= SMALL for n in networks.values()):
        figures.append(
            (
                draw_roles(networks, names, out / "roles"),
                "节点在模块内（Zi）和模块间（Pi）的连接",
                "Node roles",
            )
        )
    c.write_summary(
        out / "summary.json",
        module="cooccurrence_network",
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
        raise SystemExit(f"cooccurrence_network: {error}") from None
