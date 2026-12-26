"""One look for the figures, and names in any script.

Call ``style()`` once after importing pyplot. Group and sample names come from the user and are often Chinese;
matplotlib's own font has no Chinese and would print empty boxes.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

# The first of these that is installed stands in for characters DejaVu Sans lacks.
CHINESE = (
    "Soil Sans SC",  # made by setup.sh, see font.py
    "Noto Sans CJK SC",
    "Source Han Sans SC",
    "Microsoft YaHei",
    "PingFang SC",
    "WenQuanYi Micro Hei",
    "WenQuanYi Zen Hei",
    "SimHei",
    "Heiti SC",
    "Arial Unicode MS",
    "Noto Sans CJK JP",
)


EDGE = "#333333"  # around every point, or the yellow ones vanish on white


@lru_cache(maxsize=1)
def _families() -> tuple[str, ...]:
    from matplotlib import font_manager

    for path in sorted((Path.home() / ".soil/fonts").glob("*.ttf")):
        font_manager.fontManager.addfont(path)
    installed = {font.name for font in font_manager.fontManager.ttflist}
    return ("DejaVu Sans", *[name for name in CHINESE if name in installed][:1])


def style() -> None:
    import matplotlib

    matplotlib.rcParams.update(
        {
            "font.family": list(_families()),
            "axes.unicode_minus": False,
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "legend.frameon": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def missing_letters(names: Iterable[str]) -> list[str]:
    """Names with characters no available font can draw: the report has to say that the figure lacks them."""
    from matplotlib import font_manager

    known: set[int] = set()
    for family in _families():
        known |= set(font_manager.get_font(font_manager.findfont(family)).get_charmap())
    return [
        name for name in dict.fromkeys(map(str, names)) if any(ord(letter) not in known for letter in name)
    ]


def by_group(axis, values: pd.Series, labels: pd.Series, colours: dict[str, str], letters=None) -> None:
    """Every sample as a point; a box behind them when each group has five or more, else a line at the mean.

    ``letters`` from a comparison go above the groups: groups that share a letter do not differ.
    """
    names = list(colours)
    groups = [values[labels == name].dropna().to_numpy() for name in names]
    boxes = min(len(x) for x in groups) >= 5
    known = values.dropna()
    low, high = (float(known.min()), float(known.max())) if len(known) else (0.0, 1.0)
    span = (high - low) or max(abs(high), 1.0) * 0.1
    for i, (name, points) in enumerate(zip(names, groups)):
        if not len(points):
            continue
        if boxes:
            axis.boxplot(
                points,
                positions=[i],
                widths=0.55,
                showfliers=False,
                medianprops={"color": "black", "linewidth": 1.2},
                boxprops={"color": "#666666"},
                whiskerprops={"color": "#666666"},
                capprops={"color": "#666666"},
            )
        else:
            axis.hlines(points.mean(), i - 0.27, i + 0.27, color="black", linewidth=1.4, zorder=2)
        place = i + (_spread_out(points, span) if len(points) > 1 else 0.0)
        axis.scatter(place, points, s=22, color=colours[name], edgecolor=EDGE, linewidth=0.4, zorder=3)
        if letters and name in letters:
            axis.text(i, points.max() + 0.06 * span, letters[name], ha="center", va="bottom", fontsize=9)
    axis.set_xlim(-0.6, len(names) - 0.4)
    axis.set_ylim(low - 0.08 * span, high + (0.2 if letters else 0.08) * span)
    label_groups(axis, names)


def _spread_out(points: np.ndarray, span: float) -> np.ndarray:
    """Sideways places, so that equal values do not hide each other; no random numbers."""
    place = np.zeros(len(points))
    order = np.argsort(points, kind="stable")
    for rank, i in enumerate(order):
        near = [place[j] for j in order[:rank] if points[i] - points[j] < 0.05 * span]
        for step in (0, 0.09, -0.09, 0.18, -0.18, 0.27, -0.27):
            if all(abs(step - other) > 0.05 for other in near):
                place[i] = step
                break
    return place


def label_groups(axis, names: list[str]) -> None:
    """Group names under the axis, slanted when they would run into each other."""
    longest = max((_width(name) for name in names), default=0)
    room = axis.get_window_extent().width / axis.figure.dpi / max(len(names), 1)
    if longest * 0.075 > room:
        axis.set_xticks(range(len(names)), names, rotation=35, ha="right", rotation_mode="anchor")
    else:
        axis.set_xticks(range(len(names)), names)


def _width(text: str) -> float:
    """Letters wide, a Chinese character counting as two."""
    return sum(2 if ord(letter) > 0x2E7F else 1 for letter in text)
