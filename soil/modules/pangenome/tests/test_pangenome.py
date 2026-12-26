import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

HERE = Path(__file__).resolve().parent
MODULE = HERE.parent
sys.path[:0] = [str(HERE.parents[2]), str(MODULE)]
import pangenome as p  # noqa: E402

import community as c  # noqa: E402

EXAMPLE = MODULE / "example"


def run(out, *arguments, **inputs):
    command = [sys.executable, str(MODULE / "run.py"), "--out", str(out)]
    for name, path in inputs.items():
        command += ["--input", f"{name}={path}"]
    for item in arguments:
        command += ["--set", item]
    return subprocess.run(command, capture_output=True, text=True)


def presence_of(matrix, genomes=None):
    frame = pd.DataFrame(matrix, dtype=bool)
    frame.columns = genomes if genomes is not None else [f"g{i}" for i in range(frame.shape[1])]
    frame.index = [f"gene{i}" for i in range(frame.shape[0])]
    return frame


def test_poisson_binomial_by_hand():
    assert p.poisson_binomial(np.array([0.5, 0.5])) == pytest.approx([0.25, 0.5, 0.25])
    assert p.poisson_binomial(np.array([0.2, 0.9])) == pytest.approx([0.08, 0.74, 0.18])
    many = p.poisson_binomial(np.full(12, 0.3))
    assert many.sum() == pytest.approx(1.0)
    assert many == pytest.approx(stats.binom.pmf(np.arange(13), 12, 0.3))
    assert p.fewest_for_core(np.ones(8)) == 8  # complete genomes: a core gene must be in every one
    assert p.fewest_for_core(np.full(10, 0.8)) == 6


def test_classify_at_the_edges():
    share = pd.Series([1.0, 0.99, 0.98, 0.95, 0.94, 0.15, 0.14, 0.0])
    assert list(p.classify(share)) == [
        "core",
        "core",
        "soft_core",
        "soft_core",
        "shell",
        "shell",
        "cloud",
        "cloud",
    ]


def test_correction_finds_core_genes_that_incompleteness_hid():
    rng = np.random.default_rng(3)
    completeness = pd.Series(np.linspace(60, 100, 12), index=[f"g{i}" for i in range(12)])
    detection = completeness.to_numpy() / 100
    seen = rng.random((100, 12)) < detection  # 100 truly core genes, some missed
    accessory = (rng.random((100, 12)) < 0.5) & (rng.random((100, 12)) < detection)  # really in about half
    presence = presence_of(np.vstack([seen, accessory]), list(completeness.index))
    keep, fewest = p.corrected(presence, completeness)
    counted = int((presence.sum(axis=1) == 12).sum())
    assert counted < 40  # counting alone loses most of the core genome
    assert 90 <= int(keep[:100].sum()) <= 100  # nearly every truly core gene is kept
    assert int(keep[100:].sum()) <= 35  # at this completeness a quarter of the accessory genes pass too
    assert p.false_core_rate(detection) == pytest.approx(keep[100:].mean(), abs=0.12)
    assert 6 <= fewest <= 11
    # More complete genomes, fewer accessory genes wrongly kept
    better = pd.Series(np.linspace(85, 100, 12), index=completeness.index)
    seen = rng.random((100, 12)) < (better.to_numpy() / 100)
    keep, _ = p.corrected(presence_of(np.vstack([seen, accessory]), list(better.index)), better)
    assert int(keep[:100].sum()) >= 95 and int(keep[100:].sum()) <= 12
    # With complete genomes the correction must change nothing
    whole = pd.Series(100.0, index=presence.columns)
    keep, fewest = p.corrected(presence_of(np.vstack([np.ones((5, 12)), accessory])), whole)
    assert fewest == 12 and list(keep[:5]) == [True] * 5 and keep[5:].sum() == 0


def test_rarefaction_and_openness():
    same = presence_of(np.ones((50, 6)))
    curve = p.rarefaction(same, repeats=3)
    assert list(curve["pangenome"]) == [50] * 6 and list(curve["core"]) == [50] * 6
    assert np.isnan(p.openness(curve))  # no new genes: Heaps' law says nothing
    rng = np.random.default_rng(1)
    # A closed pangenome: every gene is drawn from one small pool, so new genes soon stop appearing
    closed = presence_of(rng.random((400, 8)) < 0.25)
    curve = p.rarefaction(closed, repeats=10)
    assert curve["pangenome"].is_monotonic_increasing and curve["core"].is_monotonic_decreasing
    assert p.openness(curve) > 1
    # An open one: every genome brings 50 genes of its own, so the count of new genes never falls
    shared, own = np.ones((50, 8), bool), np.zeros((400, 8), bool)
    for genome in range(8):
        own[genome * 50 : (genome + 1) * 50, genome] = True
    assert p.openness(p.rarefaction(presence_of(np.vstack([shared, own])), repeats=5)) == pytest.approx(
        0, abs=0.05
    )


def test_enriched_matches_a_hand_computed_fisher_test():
    matrix = np.array([[1, 1, 0, 0], [1, 1, 1, 1], [0, 0, 0, 0], [1, 0, 1, 0]], bool)
    presence = presence_of(matrix, ["a1", "a2", "b1", "b2"])
    labels = pd.Series(["A", "A", "B", "B"], index=presence.columns)
    table = p.enriched(presence, labels, ("A", "B")).set_index("gene")
    assert set(table.index) == {"gene0", "gene3"}  # genes in none or all are left out
    assert table.loc["gene0", "p"] == pytest.approx(stats.fisher_exact([[2, 0], [0, 2]]).pvalue)
    assert table.loc["gene0", "in_A"] == 2 and table.loc["gene0", "of_B"] == 2
    assert (table["q"] >= table["p"]).all()


def test_reading_a_presence_table(tmp_path):
    (tmp_path / "a.csv").write_text(
        'Gene,Non-unique Gene name,Annotation,"森林 1",farm 2\nabc,,x,森林 1_00001,\nabc,,x,,farm 2_00007\nd,,y,,\n'
    )
    presence = p.read_presence(tmp_path / "a.csv")
    assert list(presence.columns) == ["森林 1", "farm 2"]
    assert list(presence.loc["abc"]) == [True, True]  # the two rows of one gene are joined
    assert list(presence.loc["d"]) == [False, False]
    (tmp_path / "b.csv").write_text("name,x\na,1\n")
    with pytest.raises(c.TableError, match="no Gene column"):
        p.read_presence(tmp_path / "b.csv")


def test_the_example_runs_and_finds_the_planted_genes(tmp_path):
    done = run(
        tmp_path / "1",
        "group=site",
        "threads=4",
        annotations=EXAMPLE / "annotations",
        quality=EXAMPLE / "quality.tsv",
        groups=EXAMPLE / "sites.tsv",
    )
    assert done.returncode == 0, done.stderr
    genes = pd.read_csv(tmp_path / "1/genes.tsv", sep="\t")
    genomes = pd.read_csv(tmp_path / "1/genomes.tsv", sep="\t")
    assert "MAG10" not in set(genomes["genome"])  # 45% complete, left out
    counted = int((genes["class"] == "core").sum())
    corrected = int(genes["could_be_core"].sum())
    assert counted < 120 < corrected * 1.5  # the true core is 120 genes; counting alone misses most of it
    assert corrected >= counted
    record = json.loads((tmp_path / "1/summary.json").read_text())
    assert record["state"] == "completed"
    # The 25 genes planted in the farmland genomes are the strongest signal, even though they cannot reach q<=0.05
    enriched = pd.read_csv(tmp_path / "1/enriched.tsv", sep="\t")
    assert (enriched["p"].min() <= 0.01) and int((enriched["p"] <= 0.01).sum()) >= 15
    assert any("不代表两组基因含量相同" in x["zh"] for x in record["limits"])


def test_too_few_genomes_is_said_plainly(tmp_path):
    done = run(
        tmp_path / "1",
        "min_completeness=99.5",
        annotations=EXAMPLE / "annotations",
        quality=EXAMPLE / "quality.tsv",
    )
    assert done.returncode == 0, done.stderr
    record = json.loads((tmp_path / "1/summary.json").read_text())
    assert record["state"] == "not_applicable" and record["findings"] == []
    assert "至少要 3 个" in record["limits"][0]["zh"]


def test_mistakes_a_user_can_mend(tmp_path):
    done = run(tmp_path / "1", annotations=tmp_path, quality=EXAMPLE / "quality.tsv")
    assert done.returncode and "no .gff or .gff3 files" in done.stderr
    (tmp_path / "q.tsv").write_text("Name\tCompleteness\tContamination\nMAG01\t90\t1\n")
    done = run(tmp_path / "2", annotations=EXAMPLE / "annotations", quality=tmp_path / "q.tsv")
    assert done.returncode and "no row for the genomes MAG02" in done.stderr
    (tmp_path / "s.tsv").write_text("genome\tsite\nMAG01\ta\n")
    done = run(
        tmp_path / "3",
        "group=site",
        annotations=EXAMPLE / "annotations",
        quality=EXAMPLE / "quality.tsv",
        groups=tmp_path / "s.tsv",
    )
    assert done.returncode and "no row for the genomes" in done.stderr
    sites = pd.read_csv(EXAMPLE / "sites.tsv", sep="\t")
    sites.loc[0, "site"] = "third"
    sites.to_csv(tmp_path / "s3.tsv", sep="\t", index=False)
    done = run(
        tmp_path / "4",
        "group=site",
        annotations=EXAMPLE / "annotations",
        quality=EXAMPLE / "quality.tsv",
        groups=tmp_path / "s3.tsv",
    )
    assert done.returncode and "exactly two groups" in done.stderr


def test_a_curve_that_cannot_be_fitted_is_not_called_a_closed_pangenome(tmp_path):
    """Three genomes give too few points for Heaps' law; nan must not read as "above one"."""
    files = sorted((EXAMPLE / "annotations").glob("*.gff"))[:3]
    (tmp_path / "a").mkdir()
    for path in files:
        shutil.copy(path, tmp_path / "a" / path.name)
    rows = "".join(f"{x.stem}\t100.0\t0.5\n" for x in files)
    (tmp_path / "q.tsv").write_text("Name\tCompleteness\tContamination\n" + rows)
    done = run(tmp_path / "1", annotations=tmp_path / "a", quality=tmp_path / "q.tsv")
    assert done.returncode == 0, done.stderr
    record = json.loads((tmp_path / "1/summary.json").read_text())
    said = " ".join(f["text"]["zh"] for f in record["findings"])
    assert "n^−nan" not in said and "基因库接近穷尽" not in said and "拟合不出来" in said
    assert any("panaroo" in x["zh"] for x in record["limits"])  # the genes it left out are counted


def test_counts_the_genes_panaroo_leaves_out(tmp_path):
    path = EXAMPLE / "annotations/MAG01.gff"
    written = p.genes_in_annotation(path)
    text = path.read_text()
    assert written == text.split("##FASTA")[0].count("\tCDS\t") and written > 100
