"""Shares are of the whole sample: nothing unclassified or minor may vanish from the denominator."""

import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

SPEC = importlib.util.spec_from_file_location("composition_run", Path(__file__).parents[1] / "run.py")
composition = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(composition)

ABUNDANCE = pd.DataFrame({"S1": [50.0, 30, 10, 10], "S2": [0.0, 5, 5, 10]}, index=["a", "b", "c", "d"])
TAXONOMY = pd.DataFrame({"phylum": ["P1", "P2", "P3", "NA"]}, index=["d_", "b", "c", "d"])


def test_shares_by_hand():
    taxonomy = TAXONOMY.rename(index={"d_": "a"})
    table = composition.compose(ABUNDANCE, taxonomy, "phylum", top=1)
    # S1: P1 50, P2 30, P3 10, none 10 of 100. S2: 0, 25, 25, 50. Means: P1 25, P2 27.5, so P2 is first.
    assert list(table.index) == ["P2", "Other", "Unclassified"]
    assert list(table["S1"]) == [30, 60, 10] and list(table["S2"]) == [25, 25, 50]


def test_a_feature_without_a_taxonomy_row_is_an_error():
    with pytest.raises(composition.c.TableError, match="1 features, first 'a'"):
        composition.compose(ABUNDANCE, TAXONOMY, "phylum", top=2)


def test_a_mean_that_one_sample_pulls_is_not_reported_bare(tmp_path):
    """A group whose samples differ widely must say so, and every sentence must carry the range."""
    abundance = pd.DataFrame(
        {"S1": [100.0, 0.0], "S2": [50.0, 50.0], "S3": [45.0, 55.0], "S4": [48.0, 52.0]},
        index=["a", "b"],
    )
    taxonomy = pd.DataFrame({"phylum": ["P1", "P2"]}, index=["a", "b"])
    folder = tmp_path / "in"
    folder.mkdir()
    abundance.rename_axis("taxon").to_csv(folder / "abundance.tsv", sep="\t")
    pd.DataFrame({"sample": ["S1", "S2", "S3", "S4"], "g": ["x", "x", "y", "y"]}).to_csv(
        folder / "groups.tsv", sep="\t", index=False
    )
    taxonomy.rename_axis("taxon").to_csv(folder / "taxonomy.tsv", sep="\t")
    out = tmp_path / "out"
    composition.main(
        [
            "--out",
            str(out),
            "--input",
            f"abundance={folder / 'abundance.tsv'}",
            "--input",
            f"groups={folder / 'groups.tsv'}",
            "--input",
            f"taxonomy={folder / 'taxonomy.tsv'}",
            "--set",
            "group=g",
        ]
    )
    record = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    first = record["findings"][0]["text"]["zh"]
    assert "平均 75.0%" in first and "50.0–100.0%" in first  # x: P1 is 100% in S1 and 50% in S2
    assert any("差得很大" in x["zh"] for x in record["limits"])
    # The even group says nothing of the sort
    assert "46.5" in record["findings"][1]["text"]["zh"]
    assert sum("差得很大" in x["zh"] for x in record["limits"]) == 1
