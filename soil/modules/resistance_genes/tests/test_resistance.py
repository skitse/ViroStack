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
import resistance as r  # noqa: E402

import community as c  # noqa: E402

EXAMPLE = MODULE / "example"
GROUPS = MODULE.parents[1] / "example/groups.tsv"
RGI = (
    "ORF_ID\tContig\tCut_Off\tBest_Hit_ARO\tBest_Identities\tModel_type\tDrug Class\tResistance Mechanism\t"
    "AMR Gene Family\tPercentage Length of Reference Sequence\n"
)
RGI_ROWS = [
    "g1 # 1 # 900\t\tStrict\tadeF\t45.1\tprotein homolog model\tfluoroquinolone antibiotic; tetracycline antibiotic\t"
    "antibiotic efflux\tRND efflux pump\t99.0",
    "g2\t\tPerfect\tTEM-1\t100.0\tprotein homolog model\tpenam; cephalosporin; monobactam\tantibiotic inactivation\t"
    "TEM beta-lactamase\t100.0",
    "g3\t\tStrict\tgyrA mutant\t95.0\tprotein variant model\tfluoroquinolone antibiotic\tantibiotic target alteration\t"
    "fluoroquinolone resistant gyrA\t60.0",
    "g4\t\tLoose\tvanS\t25.0\tprotein homolog model\tglycopeptide antibiotic\tantibiotic target alteration\tvanS\t50.0",
    "g5\t\tStrict\tmarA\t95.0\tprotein homolog model\tglycopeptide antibiotic\t"
    "antibiotic efflux; reduced permeability to antibiotic\tporin\t99.0",
]


def run(out, *arguments, **inputs):
    command = [sys.executable, str(MODULE / "run.py"), "--out", str(out)]
    for name, path in inputs.items():
        command += ["--input", f"{name}={path}"]
    for item in arguments:
        command += ["--set", item]
    return subprocess.run(command, capture_output=True, text=True)


@pytest.mark.parametrize(
    "words, expected",
    [
        ("BETA-LACTAM", "Beta-lactam"),
        ("penam; cephalosporin; carbapenem", "Beta-lactam"),
        ("LINCOSAMIDE/MACROLIDE/STREPTOGRAMIN", "MLS (macrolide, lincosamide, streptogramin)"),
        ("macrolide antibiotic", "Macrolide"),
        ("EFFLUX", "Multidrug or efflux"),
        ("tetracycline antibiotic; fluoroquinolone antibiotic", "Multidrug or efflux"),
        ("glycopeptide antibiotic", "Glycopeptide"),
        ("", "Not stated"),
    ],
)
def test_one_drug_class_per_gene(words, expected):
    assert r.drug_class(words) == expected


@pytest.mark.parametrize(
    "name, expected",
    [
        ("tetracycline efflux MFS transporter Tet(A)", r.EFFLUX),
        ("tetracycline resistance ribosomal protection protein Tet(M)", r.TARGET),
        ("ABC-F type ribosomal protection protein Msr(D)", r.TARGET),
        ("tetracycline-inactivating monooxygenase Tet(X)", r.INACTIVATION),
        ("class A extended-spectrum beta-lactamase CTX-M-15", r.INACTIVATION),
        ("aminoglycoside O-phosphotransferase APH(3')-Ia", r.INACTIVATION),
        ("23S rRNA (adenine(2058)-N(6))-methyltransferase Erm(B)", r.TARGET),
        ("sulfonamide-resistant dihydropteroate synthase Sul1", r.TARGET),
        ("trimethoprim-resistant dihydrofolate reductase DfrA1", r.TARGET),
        ("D-alanine--(R)-lactate ligase VanA", r.TARGET),
        ("phosphoethanolamine--lipid A transferase MCR-1.1", r.TARGET),
        ("type A-1 chloramphenicol O-acetyltransferase CatA1", r.INACTIVATION),
        ("fosfomycin resistance glutathione transferase FosA", r.INACTIVATION),
        ("VanS sensor histidine kinase", r.UNCLEAR),
    ],
)
def test_mechanism_from_the_name(name, expected):
    assert r.by_name(name) == expected


def test_reads_what_amrfinder_writes(tmp_path):
    path = r.annotate(EXAMPLE / "proteins.faa", EXAMPLE / "database", tmp_path / "a.tsv", 2)
    found, tool, left = r.read_results(path)
    assert tool == "AMRFinderPlus" and left == {"not resistance": 4, "no protein": 0}
    assert len(found) == 21 and found["efflux"].sum() == 8 and found["partial"].sum() == 1
    assert found.loc["g1", ["symbol", "drug_class", "mechanism", "identity"]].tolist() == [
        "blaDemo",
        "Beta-lactam",
        r.INACTIVATION,
        100,
    ]
    # version 3 named its columns differently
    table = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False).rename(
        columns={
            "Protein id": "Protein identifier",
            "Element symbol": "Gene symbol",
            "Element name": "Sequence name",
            "Type": "Element type",
            "Subtype": "Element subtype",
            "% Identity to reference": "% Identity to reference sequence",
        }
    )
    table.to_csv(tmp_path / "3.tsv", sep="\t", index=False)
    pd.testing.assert_frame_equal(r.read_results(tmp_path / "3.tsv")[0], found)


def test_reads_rgi(tmp_path):
    (tmp_path / "r.txt").write_text(RGI + "\n".join(RGI_ROWS) + "\n")
    found, tool, left = r.read_results(tmp_path / "r.txt")
    assert tool == "RGI" and left == {"loose": 1} and list(found.index) == ["g1", "g2", "g3", "g5"]
    assert found["drug_class"].tolist() == [
        "Multidrug or efflux",
        "Beta-lactam",
        "Fluoroquinolone",
        "Glycopeptide",
    ]
    assert found["mechanism"].tolist() == [r.EFFLUX, r.INACTIVATION, r.TARGET, r.SEVERAL]
    assert found["mutation"].tolist() == [False, False, True, False]
    assert found["efflux"].tolist() == [True, False, False, True]
    assert found["partial"].tolist() == [False, False, True, False]


def test_totals_by_hand(tmp_path):
    (tmp_path / "r.txt").write_text(RGI + "\n".join(RGI_ROWS[:3]) + "\n" + RGI_ROWS[1] + "\n")
    counts = pd.DataFrame({"s": [1, 2, 7, 90], "t": [0, 4, 0, 46]}, index=["g1", "g2", "g3", "other"])
    counts.to_csv(tmp_path / "counts.tsv", sep="\t", index_label="gene")
    (tmp_path / "g.tsv").write_text("sample\treads\ns\t1000\nt\t500\n")
    inputs = dict(
        gene_abundance=tmp_path / "counts.tsv", groups=tmp_path / "g.tsv", resistance=tmp_path / "r.txt"
    )
    done = run(tmp_path / "1", "total_reads=reads", **inputs)
    assert done.returncode == 0, done.stderr
    table = pd.read_csv(tmp_path / "1/classes.tsv", sep="\t", index_col=0)
    assert table["s"].to_dict() == {
        "All resistance genes": 10_000,
        "Without efflux and mutations": 2000,
        "Fluoroquinolone": 7000,
        "Beta-lactam": 2000,
        "Multidrug or efflux": 1000,
    }
    assert table.loc["Beta-lactam", "t"] == 8000
    record = json.loads((tmp_path / "1/summary.json").read_text())
    values = next(f["values"] for f in record["findings"] if "efflux" in f["values"])
    assert values["efflux"] == pytest.approx(1 / 18) and values["mutation"] == pytest.approx(7 / 18)
    # without the reads: shares of the table
    assert run(tmp_path / "2", **inputs).returncode == 0
    table = pd.read_csv(tmp_path / "2/classes.tsv", sep="\t", index_col=0)
    assert table.loc["Beta-lactam"].tolist() == [20_000, 80_000]
    # fewer reads than were counted
    (tmp_path / "g.tsv").write_text("sample\treads\ns\t50\nt\t500\n")
    done = run(tmp_path / "3", "total_reads=reads", **inputs)
    assert done.returncode and "read counts" in done.stderr


def test_example_finds_what_was_planted(tmp_path):
    annotation = r.annotate(EXAMPLE / "proteins.faa", EXAMPLE / "database", tmp_path / "a.tsv", 2)
    base = dict(gene_abundance=EXAMPLE / "tpm.tsv", groups=GROUPS, resistance=annotation)
    done = run(tmp_path / "1", "group=land_use", "block=plot", gene_ko=EXAMPLE / "gene_ko.tsv", **base)
    assert done.returncode == 0, done.stderr
    table = pd.read_csv(tmp_path / "1/comparison.tsv", sep="\t")
    table = table[table["level"] == "drug class"].set_index("feature")
    clear = table[table["q"] <= 0.05]["log2_ratio"]
    assert set(clear.index) == {"Tetracycline", "Aminoglycoside"}
    assert clear["Tetracycline"] == pytest.approx(np.log2(3), abs=0.25)
    assert clear["Aminoglycoside"] == pytest.approx(1, abs=0.25)


def test_nothing_found_and_mistakes(tmp_path):
    table = pd.read_csv(
        r.annotate(EXAMPLE / "proteins.faa", EXAMPLE / "database", tmp_path / "a.tsv", 2), sep="\t", dtype=str
    )
    table.iloc[:0].to_csv(tmp_path / "none.tsv", sep="\t", index=False)
    base = dict(gene_abundance=EXAMPLE / "tpm.tsv", groups=GROUPS)
    done = run(tmp_path / "1", resistance=tmp_path / "none.tsv", **base)
    assert done.returncode == 0, done.stderr
    assert json.loads((tmp_path / "1/summary.json").read_text())["state"] == "not_applicable"
    done = run(tmp_path / "2", resistance=EXAMPLE / "gene_ko.tsv", **base)
    assert done.returncode and "not a table of AMRFinderPlus" in done.stderr
    done = run(tmp_path / "3", **base)
    assert done.returncode and "give either resistance" in done.stderr
    (tmp_path / "db").mkdir()
    with pytest.raises(c.TableError, match="amrfinder_update"):
        r.annotate(EXAMPLE / "proteins.faa", tmp_path / "db", tmp_path / "x.tsv", 1)


def test_a_column_that_looks_like_repeated_sampling_is_named(tmp_path):
    """The groups table has a plot column; nobody wrote block=plot, and three samples of a plot are one unit."""
    (tmp_path / "r.txt").write_text(RGI + "\n".join(RGI_ROWS[:3]) + "\n")
    rng = np.random.default_rng(3)
    names = [f"s{i:02d}" for i in range(12)]
    counts = pd.DataFrame(rng.poisson(50, (4, 12)), index=["g1", "g2", "g3", "other"], columns=names)
    counts.to_csv(tmp_path / "counts.tsv", sep="\t", index_label="gene")
    groups = pd.DataFrame(
        {
            "sample": names,
            "land_use": ["forest"] * 6 + ["field"] * 6,
            "plot": [f"p{i // 3}" for i in range(12)],
        }
    )
    groups.to_csv(tmp_path / "g.tsv", sep="\t", index=False)
    inputs = dict(
        gene_abundance=tmp_path / "counts.tsv", groups=tmp_path / "g.tsv", resistance=tmp_path / "r.txt"
    )
    assert run(tmp_path / "1", "group=land_use", **inputs).returncode == 0
    limits = " ".join(v["zh"] for v in json.loads((tmp_path / "1/summary.json").read_text())["limits"])
    assert "plot 列里" in limits and "--set block=plot" in limits
    assert run(tmp_path / "2", "group=land_use", "block=plot", **inputs).returncode == 0
    limits = " ".join(v["zh"] for v in json.loads((tmp_path / "2/summary.json").read_text())["limits"])
    assert "plot 列里" not in limits
