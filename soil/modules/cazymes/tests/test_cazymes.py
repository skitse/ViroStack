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
import cazymes as z  # noqa: E402

import community as c  # noqa: E402

EXAMPLE = MODULE / "example"
HEAD = "Gene ID\tEC#\tdbCAN_hmm\tdbCAN_sub\tDIAMOND\t#ofTools\tRecommend Results\tSubstrate\n"


def run(out, *arguments, **inputs):
    command = [sys.executable, str(MODULE / "run.py"), "--out", str(out)]
    for name, path in inputs.items():
        command += ["--input", f"{name}={path}"]
    for item in arguments:
        command += ["--set", item]
    return subprocess.run(command, capture_output=True, text=True)


def test_calls_follow_dbcan(tmp_path):
    (tmp_path / "new.tsv").write_text(
        HEAD + "a\t-\tGH5_2(1-300)+CBM2(310-400)\tGH5_e1(1-300)\tGH5_2\t3\tGH5_2|CBM2\tcellulose\n"
        "b\t-\tGH10(1-9)\t-\t-\t1\t-\t-\n"
        "c\t-\tCBM35inCE17(1-90)\t-\tCE17\t2\tCBM35inCE17\t-\n"
    )
    calls = z.read_overview(tmp_path / "new.tsv")
    assert calls.loc["a", "families"] == ["GH5_2", "CBM2"]
    assert calls.loc["b", "families"] == []
    assert calls.loc["c", "families"] == ["CBM35"]
    # dbCAN 3 and 4: no recommendation, "N" or "-" for nothing found
    (tmp_path / "old.tsv").write_text(
        "Gene ID\tEC#\tHMMER\tdbCAN_sub\tDIAMOND\t#ofTools\n"
        "a\t3.2.1.4:9\tGH5_2(1-300)+GH5_2(320-600)\tGH5_e1\tGH5\t3\nb\t-\t-\tGH3_e4\tGH3\t2\nc\t-\tN\tN\tGH9+CBM4\t1\n"
    )
    assert z.read_overview(tmp_path / "old.tsv")["families"].tolist() == [["GH5_2"], ["GH3"], []]
    (tmp_path / "bad.tsv").write_text("gene\tKO\na\tK00001\n")
    with pytest.raises(c.TableError, match="overview"):
        z.read_overview(tmp_path / "bad.tsv")


def test_the_old_rule_gives_dbcans_own_recommendation(tmp_path):
    table = pd.read_csv(
        z.annotate(EXAMPLE / "proteins.faa", EXAMPLE / "database", tmp_path / "x", 2), sep="\t"
    )
    table.drop(columns=["Recommend Results", "Substrate"]).to_csv(tmp_path / "old.tsv", sep="\t", index=False)
    new, old = z.read_overview(tmp_path / "x/overview.tsv"), z.read_overview(tmp_path / "old.tsv")
    assert len(new) == 27
    assert (new["families"] == old["families"]).all()


@pytest.mark.parametrize(
    "family, words, expected",
    [
        ("GH6", "-", ("cellulose",)),
        ("GH6", "xylan", ("cellulose",)),  # one substrate: the family decides
        ("GH5", "-", ("cellulose", "hemicellulose", "chitin", "other")),
        ("GH5", "beta-mannan", ("hemicellulose",)),
        ("GH5", "beta-mannan;cellulose", ("cellulose", "hemicellulose", "chitin", "other")),
        ("GH5_2", "-", ("cellulose",)),
        ("GH5_99", "-", ("cellulose", "hemicellulose", "chitin", "other")),
        ("GH8", "starch", ("cellulose", "hemicellulose", "chitin")),  # contradicts the family: not used
        ("GH8", "pectin;xylan", ("hemicellulose",)),
        ("GH999", "chitin", ("chitin",)),
        ("GH999", "-", ()),
        ("CBM2", "cellulose", ()),
        ("GT2", "cellulose", ()),
    ],
)
def test_ambiguous_families_are_not_forced(family, words, expected):
    assert z.assign(family, z.polymers(words), z.read_substrates())[0] == expected


def test_substrate_table_is_consistent():
    known = z.read_substrates()
    assert all(set(v) <= {*z.SUBSTRATES, "other"} and len(set(v)) == len(v) for v in known.values())
    for family, options in known.items():
        if "_" in family:  # a subfamily is narrower than its family
            assert set(options) < set(known[z.main_family(family)])


def test_totals_by_hand():
    calls = pd.DataFrame(
        {
            "tools": 3,
            "families": [["GH5_2", "CBM2", "GH5_2"], ["GH5"], ["GH10", "GH6"], ["GT2"]],
            "substrate": ["-", "-", "-", "-"],
        },
        index=list("abcd"),
    )
    abundance = pd.DataFrame({"s": [1.0, 10, 100, 1000], "t": [0.0, 2, 4, 6]}, index=list("abcd"))
    families, sure, possible, detail = z.tabulate(calls, abundance, z.read_substrates())
    assert families["s"].to_dict() == {"CBM2": 1, "GH5": 11, "GH6": 100, "GH10": 100, "GT2": 1000}
    assert sure["s"].to_dict() == {
        "cellulose": 101,
        "hemicellulose": 100,
        "chitin": 0,
        "pectin": 0,
        "lignin": 0,
    }
    assert possible["s"].to_dict() == {
        "cellulose": 111,
        "hemicellulose": 110,
        "chitin": 10,
        "pectin": 0,
        "lignin": 0,
    }
    assert (sure["t"] <= possible["t"]).all() and len(detail) == 7


def test_example_finds_what_was_planted_with_existing_annotation(tmp_path):
    overview = z.annotate(EXAMPLE / "proteins.faa", EXAMPLE / "database", tmp_path / "x", 2)
    done = run(
        tmp_path / "out",
        "group=land_use",
        "block=plot",
        gene_abundance=EXAMPLE / "tpm.tsv",
        groups=MODULE.parents[1] / "example/groups.tsv",
        cazymes=overview,
        gene_ko=EXAMPLE / "gene_ko.tsv",
    )
    assert done.returncode == 0, done.stderr
    table = pd.read_csv(tmp_path / "out/comparison.tsv", sep="\t")
    clear = table[table["q"] <= 0.05].set_index("feature")["log2_ratio"]
    assert set(clear.index) == {"cellulose", "chitin", "GH5", "GH18"}
    assert clear["GH18"] == pytest.approx(np.log2(0.4), abs=0.25)
    assert clear["GH5"] == pytest.approx(np.log2(2.5), abs=0.25)
    assert not (tmp_path / "out/overview.tsv").exists()


def test_other_situations(tmp_path):
    abundance = pd.read_csv(EXAMPLE / "tpm.tsv", sep="\t", index_col=0).iloc[:, :3]
    abundance.columns = ["样品 1", "b c", "d"]
    abundance.to_csv(tmp_path / "a.tsv", sep="\t")
    (tmp_path / "g.tsv").write_text("sample\tland\n样品 1\t林地\nb c\t林地\nd\t农田\n", encoding="utf-8")
    base = dict(gene_abundance=tmp_path / "a.tsv", groups=tmp_path / "g.tsv")
    rows = "g1\t-\tGH6(1-9)\tGH6_e1(1-9)\t-\t2\tGH6_e1\t-\ngX\t-\tGH6(1-9)\tGH6_e1(1-9)\t-\t2\tGH6_e1\t-\n"
    (tmp_path / "o.tsv").write_text(HEAD + rows)
    done = run(tmp_path / "1", "group=land", cazymes=tmp_path / "o.tsv", **base)
    assert done.returncode == 0, done.stderr
    record = json.loads((tmp_path / "1/summary.json").read_text())
    assert record["state"] == "completed" and not (tmp_path / "1/comparison.tsv").exists()
    said = " ".join(x["zh"] for x in record["limits"])
    assert "没有参加比较" in said and "有 1 个不在基因丰度表里" in said and "占基因总量的比例" in said
    # nothing found by two methods
    (tmp_path / "none.tsv").write_text(HEAD + "g1\t-\tGH6(1-9)\t-\t-\t1\t-\t-\n")
    done = run(tmp_path / "2", cazymes=tmp_path / "none.tsv", **base)
    assert json.loads((tmp_path / "2/summary.json").read_text())["state"] == "not_applicable"
    # mistakes a user can mend
    (tmp_path / "names.tsv").write_text(HEAD + "zz\t-\tGH6(1-9)\tGH6_e1(1-9)\t-\t2\tGH6_e1\t-\n")
    done = run(tmp_path / "3", cazymes=tmp_path / "names.tsv", **base)
    assert done.returncode and "same gene names" in done.stderr
    done = run(tmp_path / "4", **base)
    assert done.returncode and "give either cazymes" in done.stderr
    shutil.copytree(EXAMPLE / "database", tmp_path / "db")
    (tmp_path / "db/CAZy.dmnd").unlink()
    done = run(tmp_path / "5", proteins=EXAMPLE / "proteins.faa", cazyme_database=tmp_path / "db", **base)
    assert done.returncode and "no CAZy.dmnd" in done.stderr
    (tmp_path / "db/CAZy.dmnd").write_text("broken")
    done = run(tmp_path / "6", proteins=EXAMPLE / "proteins.faa", cazyme_database=tmp_path / "db", **base)
    assert done.returncode and "dbCAN failed" in done.stderr
