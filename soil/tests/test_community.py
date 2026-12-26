"""The shared base of the community analyses: tables are refused with a reason, never repaired silently."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import community  # noqa: E402

ZH_EN = {"zh": "说明", "en": "text"}


def table(path, text):
    path.write_text(text)
    return path


def test_abundance_keeps_order_and_values(tmp_path):
    frame = community.read_abundance(
        table(tmp_path / "a.tsv", "id\tS2\tS1\nf1\t3\t0\nf2\t1\t2\n"), counts=True
    )
    assert list(frame.columns) == ["S2", "S1"] and list(frame.index) == ["f1", "f2"]
    assert frame.loc["f1", "S2"] == 3


@pytest.mark.parametrize(
    "text, message",
    [
        ("id\tS1\tS1\nf1\t1\t2\n", "used twice: S1"),
        ("id\tS1\tS2\nf1\t1\t\n", "f1 / S2 is ''"),
        ("id\tS1\tS2\nf1\t1\tNA\n", "f1 / S2 is 'NA'"),
        ("id\tS1\tS2\nf1\t1\t-2\n", "f1 / S2 is '-2'"),
        ("id\tS1\tS2\nf1\t1\tinf\n", "f1 / S2 is 'inf'"),
        ("id\tS1\tS2\nf1\t1\t2\nf1\t1\t2\n", "'f1' has more than one row"),
        ("id\tS1\tS2\nf1\t1\t0\n", "no abundance at all: S2"),
        ("id\tS1\n", "no rows"),
    ],
)
def test_unusable_abundance_is_refused_with_its_place(tmp_path, text, message):
    with pytest.raises(community.TableError, match="(?s)" + message):
        community.read_abundance(table(tmp_path / "a.tsv", text))


def test_counts_must_be_whole_numbers(tmp_path):
    path = table(tmp_path / "a.tsv", "id\tS1\nf1\t1.5\n")
    assert community.read_abundance(path).loc["f1", "S1"] == 1.5
    with pytest.raises(community.TableError, match="read counts"):
        community.read_abundance(path, counts=True)


def test_groups_follow_the_abundance_columns_not_their_own_order(tmp_path):
    path = table(tmp_path / "g.tsv", "sample\tsite\tph\nS1\ta\t6.5\nS2\tb\tNA\nS3\ta\t7\n")
    groups = community.read_groups(path, ["S2", "S1"])
    assert list(community.group_labels(groups, "site")) == ["b", "a"]
    ph = community.numeric_variables(groups, ["ph"])["ph"]
    assert np.isnan(ph["S2"]) and ph["S1"] == 6.5
    with pytest.raises(community.TableError, match="S9"):
        community.read_groups(path, ["S1", "S9"])
    with pytest.raises(community.TableError, match="'a' is not a number"):
        community.numeric_variables(groups.loc[["S1"]], ["site"])


def test_adjusted_p_values_match_a_hand_calculation():
    # sorted 0.01 0.02 0.03 0.5, n = 4: 0.04, 0.04, 0.04, 0.5; the test that was not run does not count
    result = community.adjust_pvalues([0.03, 0.01, float("nan"), 0.5, 0.02])
    assert np.allclose(result[[0, 1, 3, 4]], [0.04, 0.04, 0.5, 0.04]) and np.isnan(result[2])


def test_summary_records_numbers_and_refuses_what_is_not_there(tmp_path):
    (tmp_path / "t.tsv").write_text("x\n")
    base = {"module": "m", "question": ZH_EN, "method": ZH_EN}
    finding = {"text": ZH_EN, "values": {"r2": np.float64(0.5), "p": float("nan")}}
    community.write_summary(
        tmp_path / "summary.json", **base, findings=[finding], tables=[{"file": "t.tsv", "title": ZH_EN}]
    )
    record = json.loads((tmp_path / "summary.json").read_text())
    assert record["findings"][0]["values"] == {"r2": 0.5, "p": None}
    with pytest.raises(ValueError, match="not a file next to"):
        community.write_summary(
            tmp_path / "summary.json", **base, findings=[], figures=[{"file": "no.png", "title": ZH_EN}]
        )
    with pytest.raises(ValueError, match="says why"):
        community.write_summary(tmp_path / "summary.json", **base, findings=[], state="not_applicable")


def test_names_in_chinese_are_drawn_not_boxed(tmp_path):
    """A figure of a soil study carries Chinese names; drawn in a font without them, each is a box."""
    import warnings

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if community.chinese_font() is None:
        pytest.skip("no font for Chinese on this machine")
    figure, axis = plt.subplots()
    axis.set_xticks([0, 1], ["土壤 甲", "森 林"])  # made before the figure is saved
    axis.set_ylabel("每百万条 reads")
    axis.set_title("固氮（N2→NH4+）")
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        figure.tight_layout()  # the layout pass draws the labels, and drew them as boxes
        community.save_figure(figure, tmp_path / "x")
    plt.close(figure)


def test_a_column_of_repeated_sampling_is_found_and_a_paired_design_is_not():
    frame = pd.DataFrame(
        {
            "group": ["a"] * 6 + ["b"] * 6,
            "plot": [f"p{i // 3}" for i in range(12)],  # three samples of one plot, inside one group
            "pair": [f"q{i % 6}" for i in range(12)],  # the same six plots in both groups: a paired design
            "ph": [f"{5 + i / 10}" for i in range(12)],
        },
        index=[f"s{i}" for i in range(12)],
    )
    found = community.repeated_samples(frame, frame["group"], skip=["group"])
    assert list(found) == ["plot"] and found["plot"][0] == ("p0", ["s0", "s1", "s2"])
    limits = community.repeats_limit(frame, frame["group"], ["group"], "差别")
    assert len(limits) == 1 and "--set block=plot" in limits[0]["zh"]
