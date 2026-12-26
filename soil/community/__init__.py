"""Shared readers, checks and result record of every module (CLAUDE.md explains the contract).

Every community module reads the same two tables and writes the same record, so that one command can run
them all and one report can present them:

- abundance: tab-separated, first column the feature id, one column per sample, numbers >= 0;
- groups: tab-separated, a ``sample`` column and one column per grouping or environmental variable;
- summary.json: what was asked, how, what came out and what the data cannot support.

A problem in the tables stops the run with a sentence that names the row or column. Nothing is dropped,
filled or reordered without being reported.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
import yaml

COMPLETED = "completed"
NOT_APPLICABLE = "not_applicable"
MISSING = ("", "NA", "NaN", "nan", "N/A", "null", "None")
SUMMARY_VERSION = 1
# Colour-blind safe (Okabe-Ito); groups take colours in the order they first appear in the groups table.
COLOURS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#F0E442", "#000000")


class TableError(ValueError):
    """A table cannot be used as given; the message says where and why."""


def _read(path: Path | str) -> pd.DataFrame:
    path = Path(path)
    with path.open(encoding="utf-8-sig") as handle:
        header = handle.readline().rstrip("\r\n").split("\t")
    if len(header) < 2:
        raise TableError(f"{path}: needs at least two tab-separated columns")
    repeated = sorted({name for name in header if header.count(name) > 1})
    if repeated:
        raise TableError(f"{path}: column names used twice: {', '.join(repeated)}")
    if "" in header[1:]:
        raise TableError(f"{path}: a column has no name")
    frame = pd.read_csv(
        path, sep="\t", dtype=str, keep_default_na=False, encoding="utf-8-sig", index_col=False
    )
    if frame.empty:
        raise TableError(f"{path}: no rows below the header")
    return frame


def read_abundance(path: Path | str, counts: bool = False) -> pd.DataFrame:
    """Features x samples as floats. ``counts=True`` also requires whole numbers."""
    frame = _read(path)
    ids = frame.iloc[:, 0]
    if (ids == "").any():
        raise TableError(f"{path}: row {int((ids == '').to_numpy().argmax()) + 2} has no feature id")
    if ids.duplicated().any():
        raise TableError(f"{path}: feature {ids[ids.duplicated()].iloc[0]!r} has more than one row")
    text = frame.iloc[:, 1:]
    values = text.apply(pd.to_numeric, errors="coerce").astype(float)
    bad = ~np.isfinite(values.to_numpy()) | (values.to_numpy() < 0)
    if bad.any():
        row, column = np.argwhere(bad)[0]
        raise TableError(
            f"{path}: {ids.iloc[row]} / {text.columns[column]} is {text.iloc[row, column]!r}; abundance must be a "
            "number >= 0 (write 0 for not detected; remove a sample that was not measured)"
        )
    if counts and (values.to_numpy() != np.floor(values.to_numpy())).any():
        raise TableError(f"{path}: this analysis needs read counts (whole numbers), not normalised values")
    values.index = pd.Index(ids, name="feature")
    empty = [name for name in values.columns if values[name].sum() == 0]
    if empty:
        raise TableError(f"{path}: samples with no abundance at all: {', '.join(empty)}")
    return values


def read_labels(path: Path | str) -> pd.DataFrame:
    """A table of text by feature (taxonomy, function names); the first column is the feature id."""
    frame = _read(path)
    ids = frame.iloc[:, 0]
    if ids.duplicated().any():
        raise TableError(f"{path}: feature {ids[ids.duplicated()].iloc[0]!r} has more than one row")
    return frame.set_index(frame.columns[0])


def read_groups(path: Path | str, samples: Sequence[str]) -> pd.DataFrame:
    """The groups table in the order of ``samples``; every sample of the abundance table must be listed."""
    frame = _read(path)
    if "sample" not in frame.columns:
        raise TableError(f"{path}: needs a column named sample")
    if frame["sample"].duplicated().any():
        name = frame.loc[frame["sample"].duplicated(), "sample"].iloc[0]
        raise TableError(f"{path}: sample {name!r} has more than one row")
    frame = frame.set_index("sample")
    absent = [name for name in samples if name not in frame.index]
    if absent:
        raise TableError(f"{path}: no row for samples of the abundance table: {', '.join(absent)}")
    return frame.loc[list(samples)]


def group_labels(groups: pd.DataFrame, column: str) -> pd.Series:
    """One grouping column as labels; a missing label is an error."""
    if column not in groups.columns:
        raise TableError(f"groups table has no column {column!r}; it has: {', '.join(groups.columns)}")
    labels = groups[column]
    absent = list(labels.index[labels.isin(MISSING)])
    if absent:
        raise TableError(f"groups column {column!r} is empty for: {', '.join(absent)}")
    return labels


def repeated_samples(groups: pd.DataFrame, labels: pd.Series, skip: Iterable[str] = ()) -> dict:
    """Columns where one value covers several samples of one group: {column: [(value, [samples]), ...]}.

    Several samples from one plot, or several sequencing runs of one sample, are repeats of one unit. Tested
    as if they were independent samples, they make differences that are not there look certain. The columns
    already used (the group, the block, the covariates) are given in ``skip``.
    """
    found = {}
    for column in groups.columns:
        if column in skip:
            continue
        values = groups[column].astype(object).where(~groups[column].isin(MISSING))
        if values.isna().any() or values.nunique() < 2 or values.nunique() == len(values):
            continue
        repeats = []
        for (value, _), members in groups.groupby([values, labels], sort=False):
            if len(members) > 1:
                repeats.append((value, list(members.index)))
        if repeats:
            found[column] = sorted(repeats, key=lambda pair: (-len(pair[1]), str(pair[0])))
    return found


def repeats_limit(groups: pd.DataFrame, labels: pd.Series, skip: Iterable[str], what: str) -> list[dict]:
    """A limit for every column that looks like repeated sampling; ``what`` is what would be reported wrongly."""
    limits = []
    for column, found in repeated_samples(groups, labels, skip).items():
        listed = "、".join(f"{value}（{len(members)} 个）" for value, members in found[:3])
        more = "，等等" if len(found) > 3 else ""
        limits.append(
            {
                "zh": f"分组表的 {column} 列里，同一个取值有好几个样品：{listed}{more}。如果这是同一块地或同一份样品重复取的，"
                f"它们不是各自独立的样品，现在却被当成独立的来比较，很容易报出本来没有的{what}；"
                f"请加 --set block={column} 重跑，让它们先合并成一个单位。如果它们确实是各自独立的样品，可以不管这条。",
                "en": f"Several samples share one value of {column!r} in one group: {listed}. If these are repeated samples "
                f"of one plot they are not independent, and comparing them as such reports differences that are not "
                f"there; rerun with --set block={column}.",
            }
        )
    return limits


def numeric_variables(groups: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    """Environmental variables as floats; missing cells become NaN and stay the caller's decision."""
    result = {}
    for column in columns:
        if column not in groups.columns:
            raise TableError(f"groups table has no column {column!r}; it has: {', '.join(groups.columns)}")
        text = groups[column]
        number = pd.to_numeric(text.where(~text.isin(MISSING)), errors="coerce")
        wrong = number.isna() & ~text.isin(MISSING)
        if wrong.any():
            raise TableError(f"groups column {column!r}: {text[wrong].iloc[0]!r} is not a number")
        result[column] = number.astype(float)
    return pd.DataFrame(result, index=groups.index)


def groups_below(labels: pd.Series, minimum: int) -> list[str]:
    """Groups with fewer than ``minimum`` samples, in table order."""
    sizes = labels.value_counts()
    return [name for name in dict.fromkeys(labels) if sizes[name] < minimum]


def group_colours(labels: pd.Series) -> dict[str, str]:
    names = list(dict.fromkeys(labels))
    return {name: COLOURS[i % len(COLOURS)] for i, name in enumerate(names)}


def adjust_pvalues(values: Sequence[float]) -> np.ndarray:
    """Benjamini-Hochberg over the finite p values; a test that was not run (NaN) stays NaN."""
    p = np.asarray(values, dtype=float)
    out = np.full(p.shape, np.nan)
    known = np.flatnonzero(np.isfinite(p))
    if known.size:
        if (p[known] < 0).any() or (p[known] > 1).any():
            raise ValueError("p values must lie between 0 and 1")
        order = known[np.argsort(p[known], kind="stable")]
        scaled = p[order] * known.size / np.arange(1, known.size + 1)
        out[order] = np.minimum(np.minimum.accumulate(scaled[::-1])[::-1], 1.0)
    return out


def use_fonts() -> None:
    """Let matplotlib draw Chinese group and taxon names; Latin text keeps the default font."""
    font = Path.home() / ".soil/fonts/NotoSansCJKsc-Regular.ttf"
    try:
        import matplotlib
        from matplotlib import font_manager
    except ImportError:
        return
    if font.is_file():
        font_manager.fontManager.addfont(str(font))
        name = font_manager.FontProperties(fname=str(font)).get_name()
        matplotlib.rcParams["font.family"] = ["DejaVu Sans", name]


def write_table(path: Path | str, frame: pd.DataFrame, index: bool = False) -> None:
    """Tab-separated, NA for missing, full precision."""
    frame.to_csv(path, sep="\t", index=index, na_rep="NA", lineterminator="\n")


CHINESE_FONTS = (
    "Noto Sans CJK SC",
    "Noto Sans CJK JP",
    "Source Han Sans SC",
    "WenQuanYi Zen Hei",
    "WenQuanYi Micro Hei",
    "Microsoft YaHei",
    "PingFang SC",
    "Heiti SC",
    "SimHei",
)


def chinese_font() -> str | None:
    """The first installed font that can draw Chinese, or None.

    Sample names, groups and the names of the steps are often Chinese; the fonts matplotlib ships with hold
    no such letter, and a figure then shows a box for each one without saying so anywhere.
    """
    from matplotlib import font_manager

    installed = {font.name for font in font_manager.fontManager.ttflist}
    return next((name for name in CHINESE_FONTS if name in installed), None)


def add_chinese_font(figure: Any) -> None:
    """Let every label with Chinese in it fall back to a font that has those letters."""
    from matplotlib.text import Text

    name = chinese_font()
    if name is None:
        return
    for text in figure.findobj(Text):
        if any(ord(letter) > 0x2E80 for letter in text.get_text()):
            family = text.get_fontfamily()
            family = list(family) if isinstance(family, (list, tuple)) else [family]
            if name not in family:
                text.set_fontfamily([*family, name])


def save_figure(figure: Any, stem: Path | str) -> list[str]:
    """Save STEM.pdf (editable text) and STEM.png (300 dpi); returns the file names."""
    import matplotlib

    stem = Path(stem)
    add_chinese_font(figure)
    with matplotlib.rc_context({"pdf.fonttype": 42, "svg.fonttype": "none"}):
        add_chinese_font(figure)
        figure.savefig(f"{stem}.pdf", bbox_inches="tight", metadata={"CreationDate": None})
        figure.savefig(f"{stem}.png", bbox_inches="tight", dpi=300)
    return [f"{stem.name}.pdf", f"{stem.name}.png"]


def write_summary(
    path: Path | str,
    *,
    module: str,
    question: dict[str, str],
    method: dict[str, str],
    findings: Sequence[dict[str, Any]],
    limits: Sequence[dict[str, str]] = (),
    tables: Sequence[dict[str, Any]] = (),
    figures: Sequence[dict[str, Any]] = (),
    settings: dict[str, Any] | None = None,
    state: str = COMPLETED,
) -> None:
    """Write the record the community report reads.

    question, method and every ``text`` are {"zh": ..., "en": ...}. A finding is {"text": {...}, "values":
    {...}}: the values are the numbers the sentence states. A table or figure is {"file": NAME, "title":
    {...}}, the file lying next to the record. ``state`` is completed, or not_applicable when the data
    cannot support the analysis; then ``limits`` says why and there are no findings.
    """
    path = Path(path)
    if state not in (COMPLETED, NOT_APPLICABLE):
        raise ValueError(f"summary state must be {COMPLETED} or {NOT_APPLICABLE}, not {state!r}")
    if state == NOT_APPLICABLE and (findings or not limits):
        raise ValueError("a not_applicable summary has no findings and says why under limits")
    texts = [question, method, *(f["text"] for f in findings), *limits]
    texts += [item["title"] for item in (*tables, *figures)]
    for text in texts:
        if set(text) != {"zh", "en"} or not all(isinstance(v, str) and v.strip() for v in text.values()):
            raise ValueError(f"text needs zh and en: {text!r}")
    for item in (*tables, *figures):
        if Path(item["file"]).name != item["file"] or not (path.parent / item["file"]).is_file():
            raise ValueError(f"{item['file']}: not a file next to {path.name}")
    record = {
        "schema_version": SUMMARY_VERSION,
        "module": module,
        "state": state,
        "question": question,
        "method": method,
        "findings": list(findings),
        "limits": list(limits),
        "tables": list(tables),
        "figures": list(figures),
        "settings": settings or {},
    }
    path.write_text(
        json.dumps(_plain(record), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def start(module_file: Path | str, argv: Sequence[str] | None = None) -> tuple[dict, dict, Path]:
    """(inputs, settings, output directory) of ``run.py --input NAME=PATH --set NAME=VALUE --out DIR``.

    Names, defaults and which inputs are required come from the module.yaml next to ``module_file``; an
    unknown name is an error, so that a misspelt setting never runs with its default.
    """
    spec = yaml.safe_load(Path(module_file).with_name("module.yaml").read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=spec["title"]["en"])
    parser.add_argument("--input", action="append", default=[], metavar="NAME=PATH")
    parser.add_argument("--set", action="append", default=[], metavar="NAME=VALUE")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    declared, defaults = spec["inputs"], spec.get("settings") or {}
    inputs: dict[str, Path | None] = {name: None for name in declared}
    for item in args.input:
        name, given, value = item.partition("=")
        if not given or name not in declared:
            parser.error(f"--input {item}: this module reads {', '.join(declared)}")
        if not Path(value).exists():
            parser.error(f"--input {name}: {value} does not exist")
        inputs[name] = Path(value)
    absent = [name for name, item in declared.items() if item["required"] and inputs[name] is None]
    if absent:
        parser.error(f"needs --input {', '.join(absent)}")
    settings = {name: item["default"] for name, item in defaults.items()}
    for item in args.set:
        name, given, value = item.partition("=")
        if not given or name not in defaults:
            parser.error(f"--set {item}: this module has {', '.join(defaults)}")
        settings[name] = yaml.safe_load(value)
    args.out.mkdir(parents=True, exist_ok=True)
    use_fonts()
    return inputs, settings, args.out


def _plain(value: Any) -> Any:
    """JSON types; a number that is not finite becomes null, never a made-up value."""
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _use_chinese_font() -> None:
    """Make the font available to every figure, not only to the ones saved from here.

    A figure is laid out (tight_layout, draw) before it is saved, and the labels made then take the fonts
    from the settings of matplotlib; without this the layout pass draws Chinese as boxes and says so in a
    warning nobody reads.
    """
    try:
        import matplotlib
    except ImportError:  # a module that does not draw
        return
    name = chinese_font()
    if name is None:
        return
    # A generic name like sans-serif stands for one font, so the fallback has to be in the family itself
    family = matplotlib.rcParams["font.family"]
    family = list(family) if isinstance(family, (list, tuple)) else [family]
    if name not in family:
        matplotlib.rcParams["font.family"] = [*family, name]


_use_chinese_font()
