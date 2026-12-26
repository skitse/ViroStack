import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
MODULE = HERE.parent
sys.path[:0] = [str(HERE.parents[2]), str(MODULE)]
import metabolism as m  # noqa: E402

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


def small(tmp_path):
    (tmp_path / "p.tsv").write_text(
        "pathway\ttitle_en\tstep\tko\nway\tWay\ta\tK00001\nway\tWay\tb\tK00002|K00003\nother\tOther\tc\tK00009\n"
    )
    return m.read_pathways(tmp_path / "p.tsv")


def test_pathway_table_is_checked(tmp_path):
    pathways = small(tmp_path)
    assert list(pathways["alternatives"]) == [("K00001",), ("K00002", "K00003"), ("K00009",)]
    (tmp_path / "bad.tsv").write_text("pathway\tstep\tko\nway\ta\tnifH\n")
    with pytest.raises(c.TableError, match="not a KO number"):
        m.read_pathways(tmp_path / "bad.tsv")
    (tmp_path / "bad2.tsv").write_text("pathway\tko\nway\tK00001\n")
    with pytest.raises(c.TableError, match="needs the columns step"):
        m.read_pathways(tmp_path / "bad2.tsv")
    (tmp_path / "bad3.tsv").write_text("pathway\tstep\tko\nway\ta\t\n")
    with pytest.raises(c.TableError, match="at least one KO number"):
        m.read_pathways(tmp_path / "bad3.tsv")


def test_ko_table_in_both_shapes(tmp_path):
    (tmp_path / "wide.tsv").write_text("ko\t森林 1\tfarm 2\nK00001\t2\t0\nK00002\t0\t1\n")
    wide = m.read_ko(tmp_path / "wide.tsv")
    assert list(wide.columns) == ["森林 1", "farm 2"] and wide.loc["K00001", "森林 1"] == 2
    (tmp_path / "pairs.tsv").write_text("genome\tko\n森林 1\tK00001\n森林 1\tK00001\nfarm 2\tK00002\n")
    pairs = m.read_ko(tmp_path / "pairs.tsv")
    assert pairs.loc["K00001", "森林 1"] == 2 and pairs.loc["K00002", "森林 1"] == 0
    (tmp_path / "bad.tsv").write_text("genome\tko\na\tnotako\n")
    with pytest.raises(c.TableError, match="not a KO number"):
        m.read_ko(tmp_path / "bad.tsv")
    (tmp_path / "bad2.tsv").write_text("ko\ta\tb\nK00001\tx\t1\n")
    with pytest.raises(c.TableError, match="must hold numbers"):
        m.read_ko(tmp_path / "bad2.tsv")


def test_a_step_is_filled_by_any_of_its_alternatives(tmp_path):
    pathways = small(tmp_path)
    assert list(m.steps_found(pathways, {"K00001", "K00003"})) == [True, True, False]
    assert list(m.steps_found(pathways, set())) == [False, False, False]
    ko = pd.DataFrame({"g1": [1, 0, 1], "g2": [0, 0, 0]}, index=["K00001", "K00002", "K00003"])
    table = m.completeness(pathways, ko).set_index(["genome", "pathway"])
    assert table.loc[("g1", "way"), "steps_found"] == 2 and table.loc[("g1", "way"), "share"] == 1.0
    assert table.loc[("g2", "way"), "missing_steps"] == "a, b"


def test_missing_steps_are_unknown_only_while_incompleteness_explains_them():
    assert m.could_be_whole(0, 50.0)
    assert m.could_be_whole(1, 80.0)  # 0.2 >= 0.05
    assert not m.could_be_whole(2, 80.0)  # 0.04 < 0.05
    assert not m.could_be_whole(1, 100.0)  # a whole genome that lacks the gene really lacks it
    assert m.could_be_whole(3, 60.0) and not m.could_be_whole(4, 60.0)
    table = pd.DataFrame(
        {
            "genome": ["g1", "g2", "g3"],
            "pathway": ["way"] * 3,
            "steps": [4, 4, 4],
            "steps_found": [4, 3, 1],
        }
    )
    quality = pd.Series({"g1": 100.0, "g2": 80.0, "g3": 80.0})
    assert list(m.verdict(table, quality)) == [m.PRESENT, m.UNKNOWN, m.MISSING]
    table["verdict"] = m.verdict(table, quality)
    assert m.unknown_share(table) == pytest.approx(1 / 3)


def test_pathways_that_only_several_genomes_hold_together(tmp_path):
    pathways = small(tmp_path)
    ko = pd.DataFrame(
        {"g1": [1, 0, 0, 1], "g2": [0, 1, 0, 0], "g3": [0, 0, 0, 0]},
        index=["K00001", "K00002", "K00003", "K00009"],
    )
    shared = m.together(pathways, ko, ["g1", "g2", "g3"])
    assert list(shared["pathway"]) == ["way"]  # other is whole in g1 alone, so it is not listed
    assert shared.loc[0, "most_steps_in_one_genome"] == 1 and shared.loc[0, "steps"] == 2
    assert m.together(pathways, ko[["g1"]], ["g1"]).empty  # one genome alone completes nothing more


def test_weighted_share_by_hand():
    table = pd.DataFrame(
        {
            "genome": ["g1", "g2", "g3"],
            "pathway": ["way"] * 3,
            "verdict": [m.PRESENT, m.MISSING, m.PRESENT],
        }
    )
    abundance = pd.DataFrame({"s1": [1.0, 3.0, 0.0], "s2": [1.0, 1.0, 2.0]}, index=["g1", "g2", "g3"])
    share = m.weighted_share(table, abundance)
    assert share.loc["way", "s1"] == pytest.approx(0.25)
    assert share.loc["way", "s2"] == pytest.approx(0.75)


def test_the_example_finds_the_split_pathway_and_says_what_it_cannot_tell(tmp_path):
    done = run(
        tmp_path / "1",
        "group=land_use",
        "block=plot",
        ko=EXAMPLE / "ko.tsv",
        quality=EXAMPLE / "quality.tsv",
        abundance=EXAMPLE / "abundance.tsv",
        groups=GROUPS,
    )
    assert done.returncode == 0, done.stderr
    shared = pd.read_csv(tmp_path / "1/together.tsv", sep="\t")
    assert "denitrification" in set(shared["pathway"])  # planted: four genomes hold two steps each
    table = pd.read_csv(tmp_path / "1/pathways.tsv", sep="\t").set_index(["genome", "pathway"])
    assert table.loc[("MAG05", "nitrogen_fixation"), "verdict"] == m.PRESENT
    assert table.loc[("MAG01", "denitrification"), "verdict"] != m.PRESENT
    # Methanogenesis was given to nobody, and the complete genomes must say so rather than shrug
    assert table.loc[("MAG01", "methanogenesis"), "verdict"] == m.MISSING
    record = json.loads((tmp_path / "1/summary.json").read_text())
    assert record["state"] == "completed"
    assert "不是它们真的在土壤里接力" in record["findings"][1]["text"]["zh"]
    assert any("不说明在土壤里正在做" in x["zh"] for x in record["limits"])


def test_a_user_can_bring_their_own_pathways(tmp_path):
    (tmp_path / "p.tsv").write_text("pathway\ttitle_en\tstep\tko\nurea\tUrea\tureC\tK01428\n")
    done = run(
        tmp_path / "1", ko=EXAMPLE / "ko.tsv", quality=EXAMPLE / "quality.tsv", pathways=tmp_path / "p.tsv"
    )
    assert done.returncode == 0, done.stderr
    table = pd.read_csv(tmp_path / "1/pathways.tsv", sep="\t")
    assert set(table["pathway"]) == {"urea"} and len(table) == 10


def test_nothing_usable_is_said_plainly(tmp_path):
    done = run(
        tmp_path / "1", "min_completeness=99.5", ko=EXAMPLE / "ko.tsv", quality=EXAMPLE / "quality.tsv"
    )
    assert done.returncode == 0, done.stderr
    record = json.loads((tmp_path / "1/summary.json").read_text())
    assert record["state"] == "not_applicable" and record["findings"] == []


def test_mistakes_a_user_can_mend(tmp_path):
    (tmp_path / "q.tsv").write_text("Name\tCompleteness\tContamination\nMAG01\t90\t1\n")
    done = run(tmp_path / "1", ko=EXAMPLE / "ko.tsv", quality=tmp_path / "q.tsv")
    assert done.returncode and "no row for the genomes MAG02" in done.stderr
    abundance = pd.read_csv(EXAMPLE / "abundance.tsv", sep="\t")
    abundance.loc[0, "genome"] = "somethingelse"
    abundance.to_csv(tmp_path / "a.tsv", sep="\t", index=False)
    done = run(
        tmp_path / "2",
        ko=EXAMPLE / "ko.tsv",
        quality=EXAMPLE / "quality.tsv",
        abundance=tmp_path / "a.tsv",
        groups=GROUPS,
    )
    assert done.returncode and "not in the KO table" in done.stderr


def test_steps_of_one_operon_are_lost_together():
    """A MAG loses pieces of contig: three steps of nif go with one piece, three scattered steps do not.

    Measured on 3000-gene genomes losing 20 genes at a time: at 90% completeness an operon's three steps are
    all lost 9% of the time, scattered ones 0.08%, so the operon stays unknown where the scattered call absent.
    """
    assert m.could_be_whole(3, 90.0, together=True)
    assert not m.could_be_whole(3, 90.0)
    assert not m.could_be_whole(3, 96.0, together=True)  # too whole to hide one piece either
    table = pd.DataFrame(
        {
            "genome": ["g1", "g1"],
            "pathway": ["nitrogen_fixation", "phosphate_scavenging"],
            "steps": [3, 2],
            "steps_found": [0, 0],
        }
    )
    clustered = {"nitrogen_fixation": True, "phosphate_scavenging": False}
    said = m.verdict(table, pd.Series({"g1": 90.0}), clustered).tolist()
    assert said == [m.UNKNOWN, m.MISSING]
    shipped = m.read_pathways(MODULE / "pathways.tsv")
    assert set(shipped["genes_together"]) <= {"yes", "partly", "no"}
    assert (shipped.loc[shipped["pathway"] == "nitrogen_fixation", "genes_together"] == "yes").all()


def test_a_pathway_half_in_an_operon_is_named(tmp_path):
    """ammonia_oxidation and sulfate_reduction are judged step by step; the report owns up to it."""
    done = run(
        tmp_path / "out",
        "min_completeness=50",
        ko=EXAMPLE / "ko.tsv",
        quality=EXAMPLE / "quality.tsv",
    )
    assert done.returncode == 0, done.stderr
    record = json.loads((tmp_path / "out/summary.json").read_text())
    said = " ".join(limit["zh"] for limit in record["limits"])
    assert "只有一部分在同一个操纵子里" in said and "9% 的机会一起丢失" in said
