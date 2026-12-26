import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
MODULE = HERE.parent
sys.path[:0] = [str(HERE.parents[2]), str(MODULE)]
import clusters as k  # noqa: E402

import community as c  # noqa: E402
from community import contrast, genes  # noqa: E402

HEAD = "sequence_id\tcluster_id\tstart\tend\taverage_p\tmax_p\ttype\n"


def run(out, *arguments, **inputs):
    command = [sys.executable, str(MODULE / "run.py"), "--out", str(out)]
    for name, path in inputs.items():
        command += ["--input", f"{name}={path}"]
    for item in arguments:
        command += ["--set", item]
    return subprocess.run(command, capture_output=True, text=True)


def made_up(folder, samples, clusters=True, length=30_000):
    """Contigs of a few samples and matching tables: one cluster on every second contig."""
    (folder / "contigs").mkdir()
    (folder / "found").mkdir()
    for i, sample in enumerate(samples):
        names = [f"c{j}" for j in range(12)]
        (folder / f"contigs/{sample}.fa").write_text(
            "".join(f">{n} x\n{'ACGT' * (length // 4)}\n" for n in names)
        )
        rows = "".join(f"{n}\t{n}_1\t{5000 + i}\t15000\t1\t1\tNRP\n" for n in names[:: 2 + i % 2] if clusters)
        (folder / f"found/{sample}.clusters.tsv").write_text(HEAD + rows)
    return dict(contigs=folder / "contigs", gene_clusters=folder / "found", groups=folder / "g.tsv")


def test_gecco_finds_the_clusters_that_were_built_in(tmp_path):
    files = {"S1": MODULE / "example/contigs/S1.fa.gz"}
    k.find(files, tmp_path, 2)
    lengths = k.contig_lengths(files)
    found, tool = k.read_results(tmp_path, lengths, 1000)
    assert tool == "GECCO" and {"NRP", "Polyketide", "Terpene"} <= set(found["type"])
    assert 5 <= len(found) <= 12 and (found["end"] <= found["contig"].map(lengths["S1"])).all()


def test_reads_antismash_as_it_writes(tmp_path):
    record = json.loads((HERE / "data/antismash8.json").read_text())
    lengths = {"S 5": {r["id"]: r["length"] for r in record["records"]}}
    (tmp_path / "S 5").mkdir()
    shutil.copy(HERE / "data/antismash8.json", tmp_path / "S 5/other name.json")
    found, tool = k.read_results(tmp_path, lengths, 1000)
    assert tool == "antiSMASH" and len(found) == 17 and found["on_edge"].all()
    kinds = found.set_index("contig")["type"]
    assert (kinds["S5_1"], kinds["S5_7"], kinds["S5_17"]) == ("Terpene", "Polyketide", "NRP")
    assert found.loc[found["contig"] == "S5_9", ["start", "end"]].values.tolist() == [[1771, 17763]]


def test_whole_or_cut(tmp_path):
    rows = "a\tx\t1001\t9000\t1\t1\tNRP\na\ty\t1000\t9000\t1\t1\tNRP;Polyketide\nb\tz\t5000\t9001\t1\t1\tUnknown\n"
    (tmp_path / "s.fa.clusters.tsv").write_text(HEAD + rows)
    found, _ = k.read_results(tmp_path, {"s": {"a": 10_000, "b": 10_000}}, 1000)
    assert found["on_edge"].tolist() == [False, True, True]
    assert found["type"].tolist() == ["NRP", "Hybrid", "Other"]


def test_mistakes_are_explained(tmp_path):
    lengths = {"s": {"a": 10_000}, "t": {"a": 10_000}}
    (tmp_path / "s.clusters.tsv").write_text(HEAD + "zz\tx\t1\t9\t1\t1\tNRP\n")
    with pytest.raises(c.TableError, match="no result .* for t; if a sample was searched"):
        k.read_results(tmp_path, lengths, 1000)
    (tmp_path / "t.clusters.tsv").write_text("")
    with pytest.raises(c.TableError, match="zz is not among"):
        k.read_results(tmp_path, lengths, 1000)
    (tmp_path / "t.clusters.tsv").unlink()
    (tmp_path / "t.json").write_text('{"records": []}')
    with pytest.raises(c.TableError, match="mixed"):
        k.read_results(tmp_path, lengths, 1000)


def test_expected_numbers_by_hand():
    table = pd.DataFrame(
        {"sample": list("aabb"), "length": [5000, 20_000, 5000, 5000], "clusters": [1, 3, 0, 2]}
    )
    # short contigs: 3 clusters in 15 kb; the long one: 3 in 20 kb
    assert k.expected(table, 5000).to_dict() == pytest.approx({"a": 1 + 3, "b": 2})
    assert k.length_bins([5000, 7071, 7072, 10_000], 5000).tolist() == [0, 0, 1, 2]
    assert k.overlap(table, {"a": "x", "b": "y"}, 5000) == pytest.approx(0.2)
    assert k.n50([10, 20, 30, 40]) == 30


def simulate(rng, medians, rates, megabases=15):
    """Contigs of ten samples cut from genomes with clusters of 10 to 60 kb; seen when 5 kb lie on the contig."""
    rows = []
    for i in range(10):
        median = medians[i // 5] * rng.lognormal(0, 0.15)
        lengths = np.clip(rng.lognormal(np.log(median), 0.8, int(megabases * 1e6 / median)), 1000, 5e5)
        number = rng.poisson((lengths + 6e4) * rates[i // 5] * rng.lognormal(0, 0.15))
        owner = np.repeat(np.arange(len(lengths)), number)
        start = rng.uniform(-6e4, lengths[owner])
        end = start + rng.uniform(1e4, 6e4, len(owner))
        seen = np.minimum(end, lengths[owner]) - np.maximum(start, 0) >= 5000
        rows.append(
            pd.DataFrame(
                {"sample": i, "length": lengths, "clusters": np.bincount(owner[seen], minlength=len(lengths))}
            )
        )
    table = pd.concat(rows, ignore_index=True)
    return table[table["length"] >= 5000].reset_index(drop=True)


def test_worse_assembly_is_not_taken_for_a_difference():
    rng, first = np.random.default_rng(8), np.arange(10) < 5
    raw, adjusted, planted = [], [], []
    for i in range(120):
        table = simulate(rng, (6e3, 15e3), (5e-6, 5e-6))
        sums = table.groupby("sample")[["clusters", "length"]].sum()
        raw.append(contrast.difference(sums["clusters"] / sums["length"], first, np.arange(10))[3])
        ratio = sums["clusters"] / k.expected(table, 5000)
        adjusted.append(contrast.difference(ratio, first, np.arange(10))[3])
        if i < 20:
            table = simulate(rng, (6e3, 15e3), (1e-5, 5e-6))
            ratio = table.groupby("sample")["clusters"].sum() / k.expected(table, 5000)
            planted.append(contrast.difference(ratio, first, np.arange(10)))
    assert np.mean(np.array(raw) < 0.05) > 0.8  # clusters per Mb would mislead
    assert np.mean(np.array(adjusted) < 0.05) <= 0.1
    assert np.mean([p < 0.05 for *_, p in planted]) > 0.9
    assert -1.1 < np.mean([r for r, *_ in planted]) < -0.6


def test_groups_assembled_too_differently_are_not_compared(tmp_path):
    inputs = made_up(tmp_path, ["a1", "a2", "a3", "b1", "b2", "b3"])
    for name in ("b1", "b2", "b3"):
        text = "".join(f">c{j}\n{'ACGT' * 25_000}\n" for j in range(12))
        (tmp_path / f"contigs/{name}.fa").write_text(text)
    (tmp_path / "g.tsv").write_text(
        "sample\tg\n" + "".join(f"{x}{i}\t{x}\n" for x in "ab" for i in (1, 2, 3))
    )
    done = run(tmp_path / "out", "group=g", **inputs)
    assert done.returncode == 0, done.stderr
    record = json.loads((tmp_path / "out/summary.json").read_text())
    assert not (tmp_path / "out/comparison.tsv").exists()
    assert any("没有比较各组" in x["zh"] for x in record["limits"])


def test_names_and_empty_results(tmp_path):
    names = ["林地 1", "林地 2", "b c", "d"]
    inputs = made_up(tmp_path, names)
    (tmp_path / "g.tsv").write_text(
        "sample\t类型\n" + "".join(f"{n}\t{n[0]}\n" for n in names), encoding="utf-8"
    )
    done = run(tmp_path / "1", "group=类型", **inputs)
    assert done.returncode == 0, done.stderr
    table = pd.read_csv(tmp_path / "1/samples.tsv", sep="\t", index_col=0)
    assert table["clusters"].tolist() == [6, 4, 6, 4] and table["whole"].tolist() == [6, 4, 6, 4]
    # nothing found, and contigs too short to tell
    (tmp_path / "x").mkdir()
    inputs = made_up(tmp_path / "x", ["a", "b"], clusters=False)
    (tmp_path / "x/g.tsv").write_text("sample\tg\na\t1\nb\t2\n")
    assert run(tmp_path / "2", **inputs).returncode == 0
    assert json.loads((tmp_path / "2/summary.json").read_text())["state"] == "not_applicable"
    assert run(tmp_path / "3", "min_contig=50000", **inputs).returncode == 0
    assert "没有一条" in json.loads((tmp_path / "3/summary.json").read_text())["limits"][0]["zh"]


def test_reads_fasta(tmp_path):
    (tmp_path / "a.fa").write_text(">x some words\nACG\nT\n>y\nAA\n")
    assert list(genes.read_fasta(tmp_path / "a.fa")) == [("x", "ACGT"), ("y", "AA")]
    (tmp_path / "b.fa").write_text("ACGT\n")
    with pytest.raises(c.TableError, match="not a FASTA"):
        list(genes.read_fasta(tmp_path / "b.fa"))


def test_equal_assemblies_are_not_reported_as_different(tmp_path):
    """Every sample has the same contigs: naming one sample as both the lowest and the highest N50 is no finding."""
    names = ["a1", "a2", "a3", "b1", "b2", "b3"]
    inputs = made_up(tmp_path, names)
    (tmp_path / "g.tsv").write_text("sample\tg\n" + "".join(f"{n}\t{n[0]}\n" for n in names))
    assert run(tmp_path / "out", "group=g", **inputs).returncode == 0
    record = json.loads((tmp_path / "out/summary.json").read_text())
    about = [f["text"]["zh"] for f in record["findings"] if "组装质量" in f["text"]["zh"]]
    assert about and "相当" in about[0] and "不同" not in about[0]
    counts = pd.read_csv(tmp_path / "out/samples.tsv", sep="\t")
    assert counts["n50"].nunique() == 1
