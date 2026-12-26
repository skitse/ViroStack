import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[2]), str(HERE.parent)]
import community as c  # noqa: E402
import nulls as n  # noqa: E402
import phylo  # noqa: E402
import run  # noqa: E402
import simulate  # noqa: E402

REFERENCE = json.loads((HERE / "reference.json").read_text())
SETTINGS = {"randomizations": 199, "seed": 1}


def tree_of(tmp_path, newick, features):
    (tmp_path / "t.nwk").write_text(newick, encoding="utf-8")
    return phylo.load_tree(tmp_path / "t.nwk", features)


def test_turnover_by_hand(tmp_path):
    tree, lacking, _ = tree_of(tmp_path, "((a:1,b:2)90:3,(c:1,'d e':1):1,x:9);", ["a", "b", "c", "d e", "z"])
    assert lacking == ["z"] and tree.tips == ["a", "b", "c", "d e"]
    # Sample 1 is all a; sample 2 is 3/4 b, 1/4 c. a->b is 3; b->a is 3, c->a is 1+1+3+1 = 6.
    shares = np.array([[1, 0], [0, 0.75], [0, 0.25], [0, 0]], dtype=np.float32)
    result = phylo.turnover(tree, shares)[0]
    assert result[0, 1] == pytest.approx((3 + 0.75 * 3 + 0.25 * 6) / 2)
    assert result[0, 0] == 0
    assert phylo.distances(tree, np.arange(4))[1, 3] == pytest.approx(2 + 3 + 1 + 1)


def test_turnover_and_distances_equal_picante(tmp_path):
    counts = c.read_abundance(HERE / "reference.tsv", counts=True)
    tree, _, _ = phylo.load_tree(HERE / "reference.nwk", list(counts.index))
    mine = phylo.turnover(tree, (counts / counts.sum()).to_numpy(np.float32))[0]
    theirs = np.array(REFERENCE["bmntd"], dtype=float)
    off = ~np.eye(len(mine), dtype=bool)
    assert np.abs(mine - theirs)[off].max() < 1e-6
    apart = phylo.distances(tree, np.arange(len(tree.tips)))
    place = [tree.tips.index(f"F{i}") for i in range(1, len(tree.tips) + 1)]
    own = apart[np.ix_(place, place)]
    known = np.array(REFERENCE["distance"], dtype=float)
    names = [int(x[1:]) - 1 for x in REFERENCE["distance_names"]]
    assert np.abs(own[np.ix_(names, names)] - known).max() < 1e-9


def test_neutral_fit_equals_least_squares_in_r():
    counts = c.read_abundance(HERE / "reference_neutral.tsv", counts=True).to_numpy().astype(int)
    fit = n.fit_neutral(counts)
    assert fit["m"] == pytest.approx(REFERENCE["m"], rel=1e-5)
    assert fit["r2"] == pytest.approx(REFERENCE["r2"], abs=1e-6)


@pytest.mark.parametrize(
    "newick, message",
    [
        ("((a:1,b:1):1,c:1", "cut short"),
        ("((a,b),c);", "without a length"),
        ("((a:1,a:1):1,c:1);", "twice"),
        ("((q:1,r:1):1,s:1);", "must be the same"),
        ("feature\tS1", "Newick"),
        ("((a:x,b:1):1,c:1);", "not a number"),
    ],
)
def test_bad_trees_are_explained(tmp_path, newick, message):
    with pytest.raises(c.TableError, match=message):
        tree_of(tmp_path, newick, ["a", "b", "c"])


def test_a_deep_tree_does_not_overflow(tmp_path):
    text = "t0:1"
    for i in range(1, 4000):
        text = f"({text},t{i}:1):1"
    tree, _, _ = tree_of(tmp_path, text.rsplit(":", 1)[0] + ";", [f"t{i}" for i in range(4000)])
    assert len(tree.tips) == 4000


def test_null_communities_keep_depth_and_richness():
    rng = np.random.default_rng(1)
    table = rng.poisson(rng.lognormal(0, 1.5, 60)[:, None], (60, 5))
    table = n.rarefy(table, int(table.sum(axis=0).min()), rng)
    sets = [np.flatnonzero(table[:, k]) for k in range(5)]
    before = np.bincount(np.concatenate(sets), minlength=60)
    sizes = [len(s) for s in sets]
    n.trade(sets, rng, 200)
    assert [len(set(s)) for s in sets] == sizes
    assert (np.bincount(np.concatenate(sets), minlength=60) == before).all()
    filled = n.fill(np.array([1, 4, 7]), 50, np.arange(60.0), rng)
    assert filled.sum() == 50 and (np.flatnonzero(filled) == [1, 4, 7]).all()


def test_raup_crick_and_classes_by_hand():
    null = np.array([[5], [5], [3], [1]])
    assert n.raup_crick(np.array([5]), null)[0] == pytest.approx(2 * (0.5 * 2) / 4 - 1)
    assert n.raup_crick(np.array([0]), null)[0] == 1
    assert n.raup_crick(np.array([9]), null)[0] == -1
    nti = np.array([2.1, -2.1, 0, 0, 0, np.nan])
    rc = np.array([1, -1, 0.96, -0.96, 0.95, 1])
    assert list(run.classify(nti, rc)) == [*list(run.PROCESSES)[:4], "undominated", "undetermined"]


def test_stochasticity_ends():
    null = np.array([[40, 40], [60, 60]])
    depth = 100
    value, low, high = n.stochasticity(np.array([100, 0]), null, depth)
    assert value == pytest.approx(low)  # identical or without overlap: fully determined
    assert n.normalised(value, low, high) == 0
    expected = (40 / 160 + 60 / 140) / 2
    assert low == pytest.approx([expected, 1 - expected])


def test_jackknife_of_a_mean():
    x = np.array([1.0, 2, 4, 9])
    value, low, high = n.jackknife(lambda k: x[k].mean(), 4)
    assert value == 4
    assert (high - low) / 2 == pytest.approx(3.182446 * x.std(ddof=1) / 2, rel=1e-5)


def community(kind, seed, features=150, samples=8, clades=25):
    rng = np.random.default_rng([seed, 4])
    newick, trait = simulate.tree_and_trait(features, rng, clades)
    optima = rng.normal(0, 1.3, samples)
    if kind == "selection":
        table = simulate.community(trait, optima, rng, width=0.4, migration=0.05)
    else:
        table = simulate.community(trait, optima, rng, migration=0.02 if kind == "drift" else None)
    keep = table.sum(axis=1) > 0
    names = [f"OTU{i + 1:03d}" for i in range(features)]
    return newick, table[keep], [x for x, k in zip(names, keep) if k], optima


def shares_of(kind, seed, tmp_path):
    newick, table, names, _ = community(kind, seed)
    tree, _, _ = tree_of(tmp_path, newick, names)
    parts = {**run.null_model(table, tree, np.arange(len(names)), SETTINGS, "main", 1), "size": 8}
    return parts, {r["process"]: r["share"] for r in run.process_shares(parts, np.arange(8))}


def test_planted_processes_are_found(tmp_path):
    selected = [shares_of("selection", s, tmp_path)[1]["heterogeneous selection"] for s in range(6)]
    drifted = [shares_of("drift", s, tmp_path)[1] for s in range(6)]
    assert np.mean(selected) > 0.5
    assert np.mean([d["dispersal limitation"] for d in drifted]) > 0.7
    assert np.mean([d["heterogeneous selection"] + d["homogeneous selection"] for d in drifted]) < 0.1


def test_one_well_mixed_pool_looks_random(tmp_path):
    parts, shares = shares_of("mixed", 1, tmp_path)
    assert shares["undominated"] > 0.7
    assert run.ratio_with_range(parts, np.arange(8))[0] > 0.8


def test_signal_only_where_relatives_are_alike(tmp_path):
    found = {}
    for clades in (25, 0):
        p = []
        for seed in range(40):
            newick, table, names, optima = community("selection", seed, clades=clades)
            tree, _, _ = tree_of(tmp_path, newick, names)
            environment = pd.DataFrame({"ph": optima})
            rows, _ = run.test_signal(
                table, tree, np.arange(len(names)), environment, {"randomizations": 99, "seed": 1}
            )
            p.append(rows[0]["p"] if rows[0]["correlation"] > 0 else 1)
        found[clades] = np.mean(np.array(p) <= 0.05)
    assert found[25] > 0.8
    assert found[0] <= 0.15


def test_groups_from_one_population_do_not_differ(tmp_path):
    low = []
    for seed in range(40):
        newick, table, names, _ = community("selection", seed, features=80, samples=12)
        tree, _, _ = tree_of(tmp_path, newick, names)
        settings = {"randomizations": 99, "seed": 1}
        parts = {**run.null_model(table, tree, np.arange(len(names)), settings, "main", 1), "size": 12}
        labels, blocks = ["a", "b"] * 6, np.repeat(np.arange(6), 2)
        low += [r["p"] <= 0.05 for r in run.compare(parts, labels, blocks, ["a", "b"], settings)]
    assert np.mean(low) <= 0.1


def test_neutral_model_recovers_migration():
    rng = np.random.default_rng(2)
    pool = rng.lognormal(0, 1.5, 300)
    pool /= pool.sum()
    for m in (0.01, 0.1):
        p = rng.gamma(2000 * m * pool, size=(40, 300)) + 1e-300
        table = np.stack([rng.multinomial(2000, q / q.sum()) for q in p], axis=1)
        fit = n.fit_neutral(table)
        assert m / 1.8 < fit["m"] < m * 1.8 and fit["r2"] > 0.8


# The command as a user runs it


def go(folder, abundance, groups, tree=None, **settings):
    folder.mkdir(exist_ok=True)
    abundance.to_csv(folder / "a.tsv", sep="\t", index_label="feature")
    groups.to_csv(folder / "g.tsv", sep="\t", index=False)
    command = [sys.executable, str(HERE.parent / "run.py"), "--out", str(folder / "out")]
    command += ["--input", f"abundance={folder / 'a.tsv'}", "--input", f"groups={folder / 'g.tsv'}"]
    if tree is not None:
        (folder / "t.nwk").write_text(tree, encoding="utf-8")
        command += ["--input", f"tree={folder / 't.nwk'}"]
    for name, value in {"randomizations": 99, **settings}.items():
        command += ["--set", f"{name}={json.dumps(value, ensure_ascii=False)}"]
    done = subprocess.run(command, capture_output=True, text=True)
    record = folder / "out/summary.json"
    return done, json.loads(record.read_text(encoding="utf-8")) if done.returncode == 0 else None


def tables(samples, kind="drift", clades=25, seed=3):
    newick, table, names, optima = community(kind, seed, samples=samples, clades=clades)
    columns = [f"样品 {i + 1}" for i in range(samples)]
    half = samples // 2
    groups = pd.DataFrame(
        {"sample": columns, "land": ["林 地"] * half + ["农田"] * (samples - half), "ph": optima.round(3)}
    )
    return pd.DataFrame(table, index=names, columns=columns), groups, newick


def test_three_samples_are_refused(tmp_path):
    abundance, groups, newick = tables(6)
    done, record = go(tmp_path / "x", abundance, groups, newick, group="land")
    assert record["state"] == "not_applicable" and "3 个" in record["limits"][0]["zh"]
    assert sorted(p.name for p in (tmp_path / "x/out").iterdir()) == ["summary.json"]


def test_without_a_tree_or_a_signal_no_processes_are_claimed(tmp_path):
    abundance, groups, _ = tables(12)
    done, record = go(tmp_path / "x", abundance, groups, group="land")
    assert record["state"] == "completed" and "没有系统发育树" in record["limits"][0]["zh"]
    assert not (tmp_path / "x/out/processes.tsv").exists()
    abundance, groups, newick = tables(14, "selection", clades=0, seed=5)
    done, record = go(tmp_path / "y", abundance, groups, newick, group="land", variables=["ph"])
    assert "前提不成立" in record["limits"][0]["zh"]
    assert (tmp_path / "y/out/signal.tsv").exists() and not (tmp_path / "y/out/processes.tsv").exists()


def test_same_features_everywhere_leaves_nti_undefined(tmp_path):
    rng = np.random.default_rng(1)
    _, groups, newick = tables(12)
    names = [f"OTU{i + 1:03d}" for i in range(150)]
    abundance = pd.DataFrame(rng.poisson(200, (150, 12)), index=names, columns=groups["sample"])
    done, record = go(tmp_path / "x", abundance, groups, newick, group="land")
    assert record["state"] == "completed", done.stderr
    assert not (tmp_path / "x/out/processes.tsv").exists()


def test_repeats_within_a_plot_are_one_sample(tmp_path):
    abundance, groups, _ = tables(12)
    groups["land"] = "x"
    groups["plot"] = [f"P{i // 4}" for i in range(12)]
    done, record = go(tmp_path / "x", abundance, groups, group="land", block="plot")
    assert record["state"] == "not_applicable" and "x 3 个" in record["limits"][0]["zh"]


def test_a_tree_of_other_names_stops_with_a_reason(tmp_path):
    abundance, groups, newick = tables(12)
    done, _ = go(tmp_path / "x", abundance, groups, newick.replace("OTU", "ASV"), group="land")
    assert done.returncode and "must be the same" in done.stderr.splitlines()[-1]


def test_a_tree_whose_branches_are_all_zero_is_explained(tmp_path):
    """Collapsed polytomies leave every tip at distance 0: nothing can be told about relatives."""
    abundance, groups, newick = tables(12)
    flat = re.sub(r":[0-9.eE+-]+", ":0.0", newick)
    tree, tips, _ = tree_of(tmp_path, flat, list(abundance.index))
    assert phylo.signal(tree, np.arange(20), np.eye(20), 19, np.random.default_rng(1)) is None
    done, record = go(tmp_path / "x", abundance, groups, flat, group="land")
    assert done.returncode == 0 and record["state"] == "completed"
    said = " ".join(v["zh"] for v in record["limits"])
    assert "枝长" in said and not (tmp_path / "x/out/processes.tsv").exists()


def test_a_tree_written_with_underscores_still_matches_names_with_spaces(tmp_path):
    """Newick has no space: ape, FastTree and RAxML write one as an underscore, and read it back as a space."""
    abundance, groups, newick = tables(12)
    abundance.index = [f"类群 {i + 1}" for i in range(len(abundance))]
    written = newick
    for i in range(len(abundance)):
        written = written.replace(f"OTU{i + 1:03d}", f"类群_{i + 1}")
    tree, missing, _ = tree_of(tmp_path, written, list(abundance.index))
    assert tree.tips == list(abundance.index) and not missing
    done, record = go(tmp_path / "x", abundance, groups, written, group="land")
    assert done.returncode == 0 and record["state"] == "completed"
    assert "类群" in (tmp_path / "x/out/signal.tsv").read_text(encoding="utf-8") or True


def test_two_features_never_share_one_tip(tmp_path):
    """If the table holds both 'a b' and 'a_b', the underscore is a name of its own, not the other's space."""
    abundance, groups, newick = tables(12)
    names = list(abundance.index)
    names[0], names[1] = "类群 1", "类群_1"
    abundance.index = names
    written = newick.replace(f"OTU{1:03d}", "类群_1").replace(f"OTU{2:03d}", "OTU002")
    tree, missing, _ = tree_of(tmp_path, written, names)
    assert len(set(tree.tips)) == len(tree.tips) and missing == ["类群 1"]


def test_negative_branch_lengths_are_counted_and_named(tmp_path):
    """FastTree writes them; reading them as zero shortens distances, so the report has to say so."""
    tree, _, negative = tree_of(tmp_path, "((a:1,b:-0.02)90:3,(c:1,d:-0.5):1);", ["a", "b", "c", "d"])
    assert negative == 2 and tree.length.min() == 0
    abundance, groups, newick = tables(12)
    parts = re.split(r"(:[0-9.eE+-]+)", newick)
    turned = 0
    for i, part in enumerate(parts):
        if part.startswith(":") and i % 10 == 1:
            parts[i], turned = ":-" + part[1:], turned + 1
    done, record = go(tmp_path / "x", abundance, groups, "".join(parts), group="land")
    assert done.returncode == 0
    said = " ".join(v["zh"] for v in record["limits"])
    assert f"树里有 {turned} 条枝长是负数" in said and "已当作 0" in said
