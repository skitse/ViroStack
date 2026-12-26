"""Names as users write them reach the figure."""

import sys
import warnings
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import community as c  # noqa: E402
from community import figures  # noqa: E402


def test_chinese_names_are_drawn(tmp_path):
    figures.style()
    assert figures.missing_letters(["林地", "农田（退化）", "forest site 2", "pH ≥ 7"]) == []
    labels = pd.Series(["林地"] * 5 + ["农田（退化）"] * 5)
    figure, axis = plt.subplots(figsize=(3, 3))
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # matplotlib warns of a glyph it has to leave out
        figures.by_group(
            axis, pd.Series(range(10), dtype=float), labels, c.group_colours(labels), {"林地": "a"}
        )
        assert c.save_figure(figure, tmp_path / "f") == ["f.pdf", "f.png"]
    plt.close(figure)


def test_letters_no_font_has_are_reported():
    assert figures.missing_letters(["a", "\U0001f331"]) == ["\U0001f331"]


def test_equal_values_do_not_hide_each_other():
    figure, axis = plt.subplots(figsize=(3, 3))
    labels = pd.Series(["a"] * 4)
    figures.by_group(axis, pd.Series([2.0] * 4), labels, {"a": "#0072B2"})
    places = axis.collections[-1].get_offsets()[:, 0]
    assert len(set(places.round(3).tolist())) == 4
    plt.close(figure)
