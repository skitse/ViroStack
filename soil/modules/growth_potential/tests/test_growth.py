import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
MODULE = HERE.parent
sys.path[:0] = [str(HERE.parents[2]), str(MODULE)]
import codons as k  # noqa: E402

import community as c  # noqa: E402

EXAMPLE = MODULE / "example"
GROUPS = MODULE.parents[1] / "example/groups.tsv"


def run(out, *arguments, **inputs):
    command = [sys.executable, str(MODULE / "run.py"), "--out", str(out)]
    for name, path in inputs.items():
        command += ["--input", f"{name}={path}"]
    for item in arguments:
        command += ["--set", item]
    return subprocess.run(command, capture_output=True, text=True)


def statistics_of(path):
    genes, described, _ = k.read_genes(path)
    return k.statistics(genes, k.highly_expressed(described))


def test_milc_by_hand():
    # Two codons for one amino acid, used 3:1 where 1:1 is expected
    gene, reference = np.zeros(64), np.zeros(64)
    first, second = k.CODONS.index("TTT"), k.CODONS.index("TTC")
    gene[first], gene[second] = 3, 1
    reference[first], reference[second] = 1, 1
    wanted = 2 * (3 * np.log(0.75 / 0.5) + 1 * np.log(0.25 / 0.5)) / 4 - (1 / 4 - 0.5)
    assert k.milc(gene, reference) == pytest.approx(wanted)
    # A gene that uses codons exactly as the reference has no bias beyond the correction
    assert k.milc(reference, reference) == pytest.approx(-(1 / 2 - 0.5))
    assert np.isnan(k.milc(np.zeros(64), reference))


def test_codon_pair_bias_by_hand():
    # TTT-TTT appears twice as often as the single codons imply
    sequence = "TTTTTTTTCTTC"  # F F F F: pairs TTT-TTT, TTT-TTC, TTC-TTC
    value = k.codon_pair_bias([sequence])
    pairs = {("TTT", "TTT"): 1, ("TTT", "TTC"): 1, ("TTC", "TTC"): 1}
    single, acids, amino_pairs = {"TTT": 2, "TTC": 2}, 4, 3
    total = sum(
        np.log(n / (amino_pairs * single[a] * single[b] / (acids * acids))) for (a, b), n in pairs.items()
    )
    assert value == pytest.approx(total / 2)
    assert np.isnan(k.codon_pair_bias(["TTT"]))


def test_statistics_equal_grodon():
    """gRodon 2.7.3 (R, coRdon 1.28.0) on the same genomes; see README.md."""
    reference = pd.read_csv(HERE / "data/grodon_2.7.3.tsv", sep="\t").set_index("genome")
    for name, row in reference.iterrows():
        found = statistics_of(EXAMPLE / f"genes/{name}.ffn")
        assert found["cub_highly_expressed"] == pytest.approx(row["CUBHE"], abs=1e-6)
        assert found["consistency"] == pytest.approx(row["ConsistencyHE"], abs=1e-6)
        assert found["cub"] == pytest.approx(row["CUB"], abs=1e-6)
        assert found["gc"] == pytest.approx(row["GC"], abs=1e-6)
        assert found["difference_in_cub"] == pytest.approx(row["dCUB"], abs=1e-6)
    # gRodon's doubling times rank the genomes the same way as dCUB does
    ours = pd.Series(
        {name: statistics_of(EXAMPLE / f"genes/{name}.ffn")["difference_in_cub"] for name in reference.index}
    )
    assert ours.rank().corr(reference["d"].rank()) > 0.9


def test_genes_that_cannot_be_used_are_left_out(tmp_path):
    good = "ATG" + "AAA" * 100
    (tmp_path / "a.ffn").write_text(
        f">g1 50S ribosomal protein L2\n{good}\n>g2 hypothetical protein\n{good[:-1]}\n"
        f">g3 x\nATGAAA\n>g4 y\n{good[:-3]}NNN\n>g5 ribosomal protein L2 methyltransferase\n{good}\n"
    )
    genes, described, left = k.read_genes(tmp_path / "a.ffn")
    assert list(genes) == ["g1", "g5"] and left == 3  # too short, not a multiple of three, ambiguous
    assert k.highly_expressed(described) == ["g1"]
    assert k.highly_expressed({"x": "30S ribosomal protein S3", "y": "rRNA methyltransferase"}) == ["x"]


def test_fast_genomes_are_found_and_the_quality_filter_works(tmp_path):
    done = run(
        tmp_path / "1",
        "group=land_use",
        "block=plot",
        genes=EXAMPLE / "genes",
        quality=EXAMPLE / "quality.tsv",
        abundance=EXAMPLE / "abundance.tsv",
        groups=GROUPS,
    )
    assert done.returncode == 0, done.stderr
    table = pd.read_csv(tmp_path / "1/genomes.tsv", sep="\t").set_index("genome")
    assert set(table.index[~table["used"]]) == {"MAG08", "MAG09"}
    fast = table.loc[["MAG01", "MAG02", "MAG03", "MAG04"], "difference_in_cub"]
    slow = table.loc[["MAG05", "MAG06", "MAG07", "MAG10"], "difference_in_cub"]
    assert fast.max() < slow.min() - 1
    comparison = pd.read_csv(tmp_path / "1/comparison.tsv", sep="\t").set_index("feature")
    assert comparison.loc["weighted_dcub", "q"] < 0.01
    assert comparison.loc["weighted_dcub", "difference"] < 0  # farmland holds more fast growers
    record = json.loads((tmp_path / "1/summary.json").read_text())
    assert record["state"] == "completed"
    assert any("不是土壤里" in x["zh"] for x in record["limits"])


def test_without_abundances_and_when_nothing_is_left(tmp_path):
    done = run(tmp_path / "1", genes=EXAMPLE / "genes", quality=EXAMPLE / "quality.tsv")
    assert done.returncode == 0, done.stderr
    record = json.loads((tmp_path / "1/summary.json").read_text())
    assert record["state"] == "completed" and not (tmp_path / "1/samples.tsv").exists()
    assert any("没有给基因组丰度" in x["zh"] for x in record["limits"])
    done = run(
        tmp_path / "2", "min_completeness=99.5", genes=EXAMPLE / "genes", quality=EXAMPLE / "quality.tsv"
    )
    assert done.returncode == 0, done.stderr
    assert json.loads((tmp_path / "2/summary.json").read_text())["state"] == "not_applicable"


def test_mistakes_a_user_can_mend(tmp_path):
    (tmp_path / "q.tsv").write_text("Name\tCompleteness\n MAG01\t90\n")
    done = run(tmp_path / "1", genes=EXAMPLE / "genes", quality=tmp_path / "q.tsv")
    assert done.returncode and "needs a column for contamination" in done.stderr
    (tmp_path / "q2.tsv").write_text("Name\tCompleteness\tContamination\nMAG01\t90\t1\n")
    done = run(tmp_path / "2", genes=EXAMPLE / "genes", quality=tmp_path / "q2.tsv")
    assert done.returncode and "no row for the genomes MAG02" in done.stderr
    quality = pd.read_csv(EXAMPLE / "quality.tsv", sep="\t")
    quality["Completeness"] = "x"
    quality.to_csv(tmp_path / "q3.tsv", sep="\t", index=False)
    done = run(tmp_path / "3", genes=EXAMPLE / "genes", quality=tmp_path / "q3.tsv")
    assert done.returncode and "completeness must be a number" in done.stderr
    abundance = pd.read_csv(EXAMPLE / "abundance.tsv", sep="\t").rename(columns={"genome": "genome"})
    abundance.loc[0, "genome"] = "other"
    abundance.to_csv(tmp_path / "a.tsv", sep="\t", index=False)
    done = run(
        tmp_path / "4",
        genes=EXAMPLE / "genes",
        quality=EXAMPLE / "quality.tsv",
        abundance=tmp_path / "a.tsv",
        groups=GROUPS,
    )
    assert done.returncode and "same genome names" in done.stderr


def test_a_user_can_name_the_highly_expressed_genes(tmp_path):
    rows = []
    for name in ("MAG01", "MAG05"):
        genes, described, _ = k.read_genes(EXAMPLE / f"genes/{name}.ffn")
        rows += [(name, gene) for gene in k.highly_expressed(described)]
    pd.DataFrame(rows, columns=["genome", "gene"]).to_csv(tmp_path / "r.tsv", sep="\t", index=False)
    done = run(
        tmp_path / "1", genes=EXAMPLE / "genes", quality=EXAMPLE / "quality.tsv", ribosomal=tmp_path / "r.tsv"
    )
    assert done.returncode == 0, done.stderr
    table = pd.read_csv(tmp_path / "1/genomes.tsv", sep="\t").set_index("genome")
    assert table.loc[["MAG01", "MAG05"], "used"].all()
    assert (table.loc[["MAG02", "MAG03"], "why_not_used"] == "too few ribosomal proteins").all()
    assert table.loc["MAG01", "difference_in_cub"] == pytest.approx(
        statistics_of(EXAMPLE / "genes/MAG01.ffn")["difference_in_cub"]
    )


def test_summary_states_what_cannot_be_told(tmp_path):
    assert c.NOT_APPLICABLE == "not_applicable"


def test_several_samples_of_one_plot_are_named_when_nobody_declared_them(tmp_path):
    """The example is paired (one sample of each plot per group); nested sampling has to be pointed out."""
    groups = pd.read_csv(GROUPS, sep="\t")
    groups["plot"] = [f"P{i // 3}" for i in range(len(groups))]  # three samples of one plot, inside one group
    groups.to_csv(tmp_path / "g.tsv", sep="\t", index=False)
    files = dict(
        genes=EXAMPLE / "genes", quality=EXAMPLE / "quality.tsv", abundance=EXAMPLE / "abundance.tsv"
    )
    done = run(tmp_path / "1", "group=land_use", groups=tmp_path / "g.tsv", **files)
    assert done.returncode == 0, done.stderr
    limits = " ".join(v["zh"] for v in json.loads((tmp_path / "1/summary.json").read_text())["limits"])
    assert "plot 列里" in limits and "--set block=plot" in limits
    # the example itself: every plot holds one sample of each group, which is a paired design, not repeats
    done = run(tmp_path / "2", "group=land_use", groups=GROUPS, **files)
    assert done.returncode == 0, done.stderr
    limits = " ".join(v["zh"] for v in json.loads((tmp_path / "2/summary.json").read_text())["limits"])
    assert "plot 列里" not in limits
