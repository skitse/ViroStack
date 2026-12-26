"""Find the user's tables in a folder and make clean copies the modules can read.

Only a change with one possible meaning is made (encoding, separators, blank rows, a table turned round), and
each one is listed in ``Intake.changes``. Whatever could mean two things goes to ``Intake.problems`` in
words the user can act on, and nothing is run until it is answered. The user's files are only ever read.
"""

from __future__ import annotations

import csv
import datetime
import difflib
import io
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import yaml

import community as c

RESULTS = "soil_results"
CONFIG = "soil.yaml"
TABLE_SUFFIXES = {".tsv", ".csv", ".txt", ".xlsx", ".xlsm"}
SAMPLE_NAMES = {"sample", "samples", "sampleid", "samplename", "样品", "样本", "样品名", "样本名", "样品名称"}
SAMPLE_NAMES |= {"样本名称", "样品编号", "样本编号", "样品号", "样本号", "sampleno", "样品id", "样本id"}
RANKS = {
    "domain": {"domain", "kingdom", "superkingdom", "域", "界", "d", "k"},
    "phylum": {"phylum", "门", "p"},
    "class": {"class", "纲", "c"},
    "order": {"order", "目", "o"},
    "family": {"family", "科", "f"},
    "genus": {"genus", "属", "g"},
    "species": {"species", "种", "s"},
}
LINEAGE = {"taxonomy", "taxon", "lineage", "consensuslineage", "分类", "物种分类", "分类信息", "物种注释"}
# Not measured. "ND" and "<0.1" are not here: they say something was measured, so the user has to decide.
NOT_MEASURED = {"-", "--", "/", "—", "——", ".", "无", "缺失", "未测", "#N/A", "#VALUE!", "#DIV/0!", "#REF!"}
NAME_HINTS = {
    "taxonomy": r"tax|分类表|分类信息|物种注释|物种分类",
    "environment": r"env|环境|理化|土壤性质|soil_?prop|chem",
    "groups": r"group|meta|分组|样品信息|样本信息|sample_?(info|data|sheet)|mapping|design",
    "abundance": r"abund|otu|asv|丰度|feature_?table|counts?$|物种表",
}
GROUP_HINT = (
    r"^(group|groups|grouping|treatment|treat|分组|组别|组|处理|处理组|land_?use|土地利用|利用方式|habitat)$"
)
BLOCK_HINT = (
    r"^(block|blocks|plot|plots|site|sites|batch|区组|样地|地块|小区|地点|样点|批次|采样点|farm|field)$"
)
NOT_A_FACTOR = r"^(id|no|number|编号|序号|rep|reps|replicate|重复|重复号|year|month|day|年|月|日|run|lane)$"
LATITUDE = r"^(lat|latitude|纬度|北纬)$"
LONGITUDE = r"^(lon|long|lng|longitude|经度|东经)$"
CONFIG_KEYS = {
    "group": {"group", "分组列", "分组"},
    "block": {"block", "区组列", "区组"},
    "environment": {"environment", "环境因子列", "环境因子"},
    "skip": {"skip", "跳过", "跳过的模块"},
    "files": {"files", "文件"},
    "settings": {"settings", "参数"},
    "drop_samples": {"drop_samples", "去掉的样品"},
}


class Unclear(Exception):
    """The table can be read in more than one way, or not at all; the message is for the user."""


@dataclass
class Intake:
    folder: Path
    config: dict = field(default_factory=dict)
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)  # the cleaned ones, to be written
    paths: dict[str, Path] = field(default_factory=dict)  # inputs handed on as they are
    found: dict[str, str] = field(default_factory=dict)  # role: file name the user knows
    roles: dict = field(default_factory=dict)  # group, block, variables, latitude, longitude
    problems: list[str] = field(default_factory=list)
    changes: list[str] = field(default_factory=list)
    guesses: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    unused: list[str] = field(default_factory=list)


def plain(text: str) -> str:
    """Full-width letters and case do not make a different name."""
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", str(text))).casefold()


def label(text: str) -> str:
    """A column name without the separators and signs programs put into it: '#Sample-ID' is 'sampleid'."""
    return re.sub(r"[#_\-.()（）]", "", plain(text))


def some(names, limit: int = 8) -> str:
    names = [str(n) for n in names]
    return "、".join(names[:limit]) + (f" 等 {len(names)} 个" if len(names) > limit else "")


def is_number(text: str) -> bool:
    return bool(re.fullmatch(r"[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?", text))


def number_text(text: str) -> str:
    """'１２' and '1,234' as plain digits; anything else unchanged."""
    text = unicodedata.normalize("NFKC", text) if not text.isascii() else text
    return text.replace(",", "") if re.fullmatch(r"[+-]?\d{1,3}(,\d{3})+(\.\d+)?", text) else text


# --- reading files -----------------------------------------------------------------------------------------


def decode(raw: bytes) -> tuple[str, str]:
    """(text, encoding name when it is worth telling the user)."""
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16"), "UTF-16"
    if raw.startswith(b"\xef\xbb\xbf"):
        return raw.decode("utf-8-sig"), "带 BOM 的 UTF-8"
    try:
        return raw.decode("utf-8"), ""
    except UnicodeDecodeError:
        pass
    try:
        return raw.decode("gb18030"), "GBK"
    except UnicodeDecodeError:
        raise Unclear("文字编码认不出来。请在 Excel 里另存为“CSV UTF-8（逗号分隔）”再试。") from None


def separator(text: str) -> str:
    """The separator that gives the most lines the same number (>1) of columns."""
    lines = [line for line in text.splitlines() if line.strip(" \t,;")][:50]
    scores = {}
    for mark in "\t,;":
        widths = Counter(len(row) for row in csv.reader(lines, delimiter=mark))
        width, times = max(widths.items(), key=lambda item: (item[0] > 1, item[1]))
        scores[mark] = times if width > 1 else 0
    best = max(scores, key=scores.get)
    if not scores[best]:
        raise Unclear("只看到一列。表格要用制表符或逗号分开各列；在 Excel 里另存为 CSV 即可。")
    return best


def excel_cell(value) -> str:
    if value is None:
        return ""
    if isinstance(value, (datetime.datetime, datetime.date, datetime.time)):
        return f"\0{value}"  # Excel turned something into a date; refused where the cell is needed
    if isinstance(value, bool):
        return str(value).upper()
    if isinstance(value, float):
        return str(int(value)) if value.is_integer() and abs(value) < 1e15 else repr(value)
    return str(value)


def raw_rows(path: Path, changes: list[str]) -> list[tuple[str, list[list[str]]]]:
    """[(name shown to the user, rows of text)]: one per file, or one per filled sheet of a workbook."""
    if path.suffix.lower() in (".xlsx", ".xlsm"):
        import openpyxl

        try:
            book = openpyxl.load_workbook(path, read_only=False, data_only=True)
        except Exception as error:  # openpyxl raises many kinds for a damaged or protected file
            raise Unclear(
                f"打不开这个 Excel 文件（{type(error).__name__}），可能加了密码或已损坏。"
            ) from None
        result = []
        for sheet in book.worksheets:
            rows = [[excel_cell(v) for v in row] for row in sheet.iter_rows(values_only=True)]
            if any(any(row) for row in rows):
                result.append((sheet.title, rows))
        if not result:
            raise Unclear("这个 Excel 文件是空的，或公式没有保存过计算结果。")
        several = len(result) > 1
        return [(f"{path.name} 的工作表“{title}”" if several else path.name, rows) for title, rows in result]
    text, encoding = decode(path.read_bytes())
    if not text.strip():
        raise Unclear("文件是空的。")
    mark = separator(text)
    if encoding:
        changes.append(f"{path.name}：编码是{encoding}，已按它读取。")
    if mark != "\t":
        changes.append(f"{path.name}：用{'逗号' if mark == ',' else '分号'}分隔，已换成制表符。")
    return [(path.name, list(csv.reader(io.StringIO(text), delimiter=mark)))]


def tidy(name: str, rows: list[list[str]], changes: list[str]) -> pd.DataFrame:
    """Rows as a table of text: spaces at the ends, blank rows and columns, titles and notes removed."""

    def strip(text: str) -> str:
        return re.sub(r"^[\s\u200b\ufeff]+|[\s\u200b\ufeff]+$", "", text)

    trimmed = [[strip(v) for v in row] for row in rows]
    padded = sum(a != b for old, new in zip(rows, trimmed) for a, b in zip(old, new) if b)
    if padded:
        changes.append(f"{name}：{padded} 个单元格前后有多余的空格，已去掉。")
    while trimmed and not any(trimmed[-1]):
        trimmed.pop()
    trimmed = [row for row in trimmed if not row or row[0] != "#q2:types"]  # QIIME 2's row of column types
    body = [row for row in trimmed if any(row)]
    if len(body) < len(trimmed):
        changes.append(f"{name}：删去 {len(trimmed) - len(body)} 个空行。")
    filled = [sum(v != "" for v in row) for row in body]
    usual = sorted(filled)[len(filled) // 2]
    first = 0
    while (
        usual > 1 and first < len(body) - 1 and (filled[first] == 1 or body[first][0].startswith("# Const"))
    ):
        first += 1
    if first:
        changes.append(f"{name}：前 {first} 行是标题或说明（“{body[0][0][:20]}”），没有当作数据。")
    last = len(body)
    while usual > 1 and last > first + 2 and filled[last - 1] == 1:
        if not re.match(r"注|备注|说明|note|\*", next(v for v in body[last - 1] if v), re.I):
            break
        last -= 1
    if last < len(body):
        changes.append(f"{name}：最后 {len(body) - last} 行是备注，没有当作数据。")
    body = body[first:last]
    if len(body) < 2:
        raise Unclear("只有表头，没有数据。")
    width = max(len(row) for row in body)
    while width and not any(len(row) >= width and row[width - 1] for row in body):
        width -= 1
    body = [(row + [""] * width)[:width] for row in body]
    header = body[0]
    # R's write.table leaves out the name of the first column, which shifts the header by one.
    if header[-1] == "" and all(header[:-1]) and any(row[-1] for row in body[1:]):
        header = ["", *header[:-1]]
        changes.append(f"{name}：表头比数据少一格（R 导出的表常这样），已把表头右移一格。")
    keep = [i for i in range(width) if any(row[i] for row in body)]
    blank = [i for i in keep if not header[i] and i]
    if blank:
        raise Unclear(f"第 {blank[0] + 1} 列有数据但没有列名，请补上列名。")
    if len(keep) < width:
        changes.append(f"{name}：删去 {width - len(keep)} 个空列。")
    header = [header[i] or "feature" for i in keep]
    twice = [n for n, times in Counter(header).items() if times > 1]
    if twice:
        raise Unclear(f"列名重复：{some(twice)}。每一列要有不同的名字。")
    frame = pd.DataFrame([[row[i] for i in keep] for row in body[1:]], columns=header, dtype=object)
    if len(frame.columns) < 2:
        raise Unclear("只看到一列数据。")
    dates = [v for v in [*header, *frame.iloc[:, 0]] if v.startswith("\0")]
    dates += [
        v for v in [*header[1:], *frame.iloc[:, 0]] if re.fullmatch(r"\d{1,2}-[A-Z][a-z]{2}|\d+月\d+日", v)
    ]
    if dates:
        raise Unclear(
            f"名字“{dates[0].lstrip(chr(0))}”像是被 Excel 自动改成了日期。请把这一列设成“文本”格式，重新填写原来的名字。"
        )
    return frame.map(lambda v: v.lstrip("\0"))


# --- names ---------------------------------------------------------------------------------------------------


def match_names(names, reference) -> tuple[dict[str, str], list[str]]:
    """({name: its spelling in reference}, names without a sure match).

    A looser comparison is used only when it is one to one: first case, width and spaces, then '-', '.', '_'
    and the X that R puts before a digit. 'S1' and 'S01' are never taken for the same sample.
    """
    names, reference = list(names), list(reference)
    found = {n: n for n in names if n in set(reference)}
    for loosen in (plain, lambda t: re.sub(r"^x(?=\d)", "", re.sub(r"[-_.\s]+", "_", t.strip().casefold()))):
        left = [n for n in names if n not in found]
        free = [r for r in reference if r not in found.values()]
        mine, theirs = Counter(map(loosen, left)), Counter(map(loosen, free))
        by_key = {loosen(r): r for r in free}
        for name in left:
            key = loosen(name)
            if mine[key] == 1 and theirs[key] == 1:
                found[name] = by_key[key]
    return found, [n for n in names if n not in found]


def rename_note(name: str, mapping: dict[str, str]) -> list[str]:
    changed = [f"{a}→{b}" for a, b in mapping.items() if a != b]
    return [f"{name}：样品名写法和分组表不同，已统一成分组表的写法：{some(changed)}。"] if changed else []


def close_names(missing, reference) -> str:
    """A hint of what a sample may be called in the other table."""
    pairs = []
    for name in missing:
        near = difflib.get_close_matches(name, reference, n=1, cutoff=0.6)
        if near:
            pairs.append(f"{name} 是不是 {near[0]}")
    return f"（{some(pairs, 3)}？）" if pairs else ""


def sample_column(frame: pd.DataFrame) -> str | None:
    return next((n for n in frame.columns if label(n) in {label(s) for s in SAMPLE_NAMES}), None)


def turned(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.set_index(frame.columns[0]).T.reset_index()
    result.columns = [frame.columns[0], *result.columns[1:]]
    return result


# --- which file is which -------------------------------------------------------------------------------------


def numeric_share(frame: pd.DataFrame) -> float:
    cells = [v for name in frame.columns[1:] for v in frame[name].head(200) if v]
    return sum(is_number(number_text(v)) for v in cells) / len(cells) if cells else 0.0


def role_by_content(frame: pd.DataFrame) -> str | None:
    if sample_column(frame) is not None and frame.shape[1] < 60:
        return "groups"
    names = {label(n) for n in frame.columns[1:]}
    ranks = sum(any(n in words for words in RANKS.values()) for n in names)
    text = " ".join(map(str, frame.iloc[:5, 1:].to_numpy().ravel()))
    if numeric_share(frame) < 0.5 and (ranks >= 2 or names & LINEAGE or re.search(r"\b[pd]__\w", text)):
        return "taxonomy"
    if numeric_share(frame) > 0.95 or names & LINEAGE:
        ids = frame.iloc[:, 0]
        return "ko" if ids.str.fullmatch(r"(ko:)?K\d{5}").mean() > 0.9 else "abundance"
    return None


def assign(tables: dict[str, pd.DataFrame], files: list[Path], declared: set[str], given: dict, out: Intake):
    """Which table is which: named in soil.yaml, then the file name, then what is in it."""
    chosen: dict[str, str] = {}
    taken = set()
    for role, name in given.items():
        match = [k for k in tables if k == name or k.startswith(f"{name} 的工作表")]
        if len(match) == 1:
            chosen[role] = match[0]
            taken.add(match[0])
        elif len(match) > 1:
            out.problems.append(
                f"soil.yaml 里 files 的 {role} 指向 {name}，但它有多个工作表：{some(match)}。"
            )
        elif (out.folder / name).exists():
            out.paths[role] = out.folder / name
            out.found[role] = name
        else:
            out.problems.append(f"soil.yaml 里 files 写的 {name} 不在目录里。")
    candidates: dict[str, list[str]] = {}
    for key, frame in tables.items():
        if key in taken:
            continue
        sheet = re.search(r"“(.+)”$", key)
        stem = (sheet.group(1) if sheet else Path(key).stem).casefold()
        role = stem if stem in declared or stem in NAME_HINTS else None
        role = role or next((r for r, words in NAME_HINTS.items() if re.search(words, stem)), None)
        role = role or role_by_content(frame)
        if role is None:
            out.unused.append(key)
        else:
            candidates.setdefault(role, []).append(key)
    for role, keys in candidates.items():
        if role in chosen:
            out.unused += keys
        elif len(keys) > 1:
            out.problems.append(
                f"有 {len(keys)} 张表都像“{ROLE_NAMES.get(role, role)}”：{some(keys)}。请只留一张，或在 soil.yaml 里写明："
                f"files: {{{role}: 文件名}}。"
            )
        else:
            chosen[role] = keys[0]
    for path in files:  # trees, sequences and folders go to the input of the same name
        role = path.stem.casefold() if path.is_file() else path.name.casefold()
        if path.is_file() and path.suffix.lower() in TABLE_SUFFIXES or path.name in given.values():
            continue
        if role in declared and role not in chosen and role not in out.paths:
            out.paths[role], out.found[role] = path, path.name
        else:
            out.unused.append(path.name)
    return chosen


ROLE_NAMES = {
    "abundance": "丰度表",
    "groups": "分组表",
    "taxonomy": "分类表",
    "environment": "环境因子表",
    "ko": "KO 丰度表",
}


# --- each table ------------------------------------------------------------------------------------------------


def clean_groups(name: str, frame: pd.DataFrame, known: list[str], out: Intake) -> pd.DataFrame:
    """One row per sample, in a column named sample; ``known`` are names seen in the abundance table."""
    column = sample_column(frame)
    if known and not match_names(frame[column or frame.columns[0]], known)[0]:
        if match_names(frame.columns[1:], known)[0]:
            frame = turned(frame)
            column = sample_column(frame)
            out.changes.append(f"{name}：每列是一个样品，已转成每行一个样品。")
    if column is None:
        column = frame.columns[0]
        out.guesses.append(f"{name}：没有叫 sample（样品）的列，把第一列“{column}”当作样品名。")
    if column != "sample":
        if "sample" in frame.columns:
            raise Unclear("有两列都像样品名，请只留一列叫 sample。")
        out.changes.append(f"{name}：样品名在“{column}”列，已改名为 sample。")
    frame = frame.rename(columns={column: "sample"})
    frame = frame[["sample", *[n for n in frame.columns if n != "sample"]]]
    if (frame["sample"] == "").any():
        raise Unclear(f"第 {int((frame['sample'] == '').argmax()) + 1} 个样品没有名字，请补上或删掉这一行。")
    twice = frame["sample"][frame["sample"].duplicated()]
    if len(twice):
        raise Unclear(f"样品 {some(dict.fromkeys(twice))} 出现了不止一行，每个样品只能有一行。")
    return frame


def split_lineage(texts: pd.Series) -> pd.DataFrame:
    """'d__Bacteria; p__Actinomycetota; c__' into one column per rank; an empty rank is NA."""
    letters = {letter: rank for rank, words in RANKS.items() for letter in words if len(letter) == 1}
    rows = []
    for text in texts:
        row = {}
        for i, part in enumerate(p.strip() for p in re.split(r"[;|]", text) if p.strip()):
            prefix = re.match(r"([a-zA-Z])_{1,2}(\d+__)?(.*)$", part)
            if prefix and prefix.group(1).lower() in letters:
                row[letters[prefix.group(1).lower()]] = prefix.group(3).strip()
            elif i < len(RANKS):
                row[list(RANKS)[i]] = part
        rows.append(row)
    result = pd.DataFrame(rows, index=texts.index, columns=list(RANKS)).fillna("")
    return result.loc[:, (result != "").any()]


def clean_taxonomy(name: str, frame: pd.DataFrame, out: Intake) -> pd.DataFrame:
    lineage = [n for n in frame.columns[1:] if label(n) in LINEAGE]
    ranks = {n: r for n in frame.columns[1:] for r, words in RANKS.items() if label(n) in words}
    if lineage and not ranks:
        parts = split_lineage(frame[lineage[0]])
        out.changes.append(f"{name}：“{lineage[0]}”一列已拆成 {some(parts.columns)} 各一列。")
        frame = pd.concat([frame.iloc[:, :1], parts], axis=1)
    else:
        if len(set(ranks.values())) < len(ranks):
            raise Unclear(f"有两列是同一个分类等级：{some(ranks)}。")
        renamed = {n: r for n, r in ranks.items() if n != r}
        if renamed:
            out.changes.append(
                f"{name}：分类等级列名已统一：{some(f'{a}→{b}' for a, b in renamed.items())}。"
            )
        frame = frame.rename(columns=renamed)
        cut = 0
        for column in renamed.values() if renamed else ranks.values():
            bare = frame[column].str.replace(r"^[a-zA-Z]__", "", regex=True)
            cut += int((bare != frame[column]).sum())
            frame[column] = bare
        if cut:
            out.changes.append(f"{name}：去掉了 {cut} 个分类名前面的等级前缀（如 p__）。")
    twice = frame.iloc[:, 0][frame.iloc[:, 0].duplicated()]
    if len(twice):
        raise Unclear(f"特征 {some(dict.fromkeys(twice), 3)} 有不止一行，每个特征只能有一行。")
    body = frame.iloc[:, 1:].replace("", "NA")
    return pd.concat([frame.iloc[:, :1], body], axis=1)


def clean_matrix(name: str, frame: pd.DataFrame, samples: list[str] | None, out: Intake) -> pd.DataFrame:
    """A features x samples table, the right way round, its samples spelled as in the groups table."""
    if samples:
        across = match_names(frame.columns[1:], samples)[0]
        down = match_names(frame.iloc[:, 0], samples)[0]
        # A few features that happen to be named like samples are not a table on its side: most rows must match
        sideways = len(down) >= max(3, (len(frame) + 1) // 2) and len(down) > len(across)
        if sideways:
            if frame.iloc[:, 0].duplicated().any():
                raise Unclear("第一列是样品名，但有重复的样品，不能转过来。")
            frame = turned(frame)
            out.changes.append(f"{name}：每行是一个样品，已转成每列一个样品。")
        elif down and across:
            raise Unclear("第一行和第一列都有样品名，分不清方向。每列应是一个样品，每行一个特征。")
        elif not across:
            raise Unclear(
                f"没有一个样品名和分组表对得上。这里是 {some(frame.columns[1:], 4)}；分组表是 {some(samples, 4)}。"
            )
    first = frame.columns[0]
    if (frame[first] == "").any():
        raise Unclear(f"第 {int((frame[first] == '').argmax()) + 1} 行数据没有特征名。")
    twice = frame[first][frame[first].duplicated()]
    if len(twice):
        raise Unclear(
            f"特征 {some(dict.fromkeys(twice), 3)} 有不止一行。请确认是要相加还是填错了，改成每个特征一行。"
        )
    body = frame.iloc[:, 1:].map(number_text)
    changed = int((body != frame.iloc[:, 1:]).to_numpy().sum())
    if changed:
        out.changes.append(f"{name}：{changed} 个数字带千位逗号或是全角字符，已换成普通数字。")
    # Totals are removed only when they are exactly that.
    numbers = body.apply(pd.to_numeric, errors="coerce")
    is_total = [i for i, v in frame[first].items() if label(v) in ("total", "sum", "合计", "总计", "总和")]
    for i in is_total:
        rest = numbers.drop(index=is_total).sum()
        if ((rest - numbers.loc[i]).abs() <= 1e-6 * rest.abs() + 1e-9).all():
            body, numbers, frame = body.drop(index=i), numbers.drop(index=i), frame.drop(index=i)
            out.changes.append(f"{name}：“合计”行正好是其他行之和，已去掉。")
    for column in [n for n in body.columns if label(n) in ("total", "sum", "合计", "总计", "总和")]:
        if samples and column in samples:
            continue
        rest = numbers.drop(columns=column).sum(axis=1)
        if ((rest - numbers[column]).abs() <= 1e-6 * rest.abs() + 1e-9).all():
            body, numbers = body.drop(columns=column), numbers.drop(columns=column)
            out.changes.append(f"{name}：“{column}”列正好是其他列之和，已去掉。")
    drop = set(match_names(out.config.get("drop_samples") or [], body.columns)[0].values())
    body, numbers = body.drop(columns=list(drop)), numbers.drop(columns=list(drop))
    if samples:
        mapping, missing = match_names(body.columns, samples)
        if missing:
            free = [s for s in samples if s not in mapping.values()]
            raise Unclear(
                f"这些列在分组表里找不到：{some(missing)}{close_names(missing, free)}。请统一名字，"
                "或在分组表里补上；不想分析的样品写进 soil.yaml 的 drop_samples。"
            )
        out.changes += rename_note(name, mapping)
        body, numbers = body.rename(columns=mapping), numbers.rename(columns=mapping)
    bad = numbers.isna() | (numbers < 0)
    if bad.to_numpy().any():
        row, column = [int(v[0]) for v in bad.to_numpy().nonzero()]
        value = body.iloc[row, column]
        shown = f"是“{value}”" if value else "是空的"
        raise Unclear(
            f"{frame[first].iloc[row]} 在样品 {body.columns[column]} 里{shown}，丰度必须是大于等于 0 的数"
            f"（共 {int(bad.to_numpy().sum())} 格）。没测到就填 0；没测这个样品就删掉整列。"
        )
    empty = [n for n in numbers.columns if numbers[n].sum() == 0]
    if empty:
        raise Unclear(
            f"样品 {some(empty)} 的丰度全是 0，请检查；确实没有数据就写进 soil.yaml 的 drop_samples。"
        )
    return pd.concat([frame[first], body], axis=1).reset_index(drop=True)


def split_labels(name: str, frame: pd.DataFrame, out: Intake) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Taxonomy columns that some programs append to the abundance table, taken off it."""
    extra = [
        n
        for n in frame.columns[1:]
        if (label(n) in LINEAGE or any(label(n) in words for words in RANKS.values()))
        and not any(is_number(v) for v in frame[n].head(50))
    ]
    if not extra:
        return frame, None
    out.changes.append(f"{name}：“{some(extra)}”是分类信息，已从丰度里分出来。")
    return frame.drop(columns=extra), frame[[frame.columns[0], *extra]]


def join_environment(name: str, groups: pd.DataFrame, table: pd.DataFrame, out: Intake) -> pd.DataFrame:
    """Add the columns of a separate table of soil properties to the groups table."""
    samples = list(groups["sample"])
    column = sample_column(table) or table.columns[0]
    if not match_names(table[column], samples)[0] and match_names(table.columns[1:], samples)[0]:
        table = turned(table)
        column = table.columns[0]
        out.changes.append(f"{name}：每列是一个样品，已转成每行一个样品。")
    mapping, _ = match_names(table[column], samples)
    if not mapping:
        raise Unclear(f"没有一个样品名和分组表对得上。这里是 {some(table[column], 4)}。")
    if table[column].duplicated().any():
        raise Unclear("有样品出现了不止一行，每个样品只能有一行。")
    out.changes += rename_note(name, mapping)
    table = table[table[column].isin(mapping)]
    table = table.set_index(table[column].map(mapping)).drop(columns=column)
    for factor in table.columns:
        values = groups["sample"].map(table[factor]).fillna("").replace("", "NA")
        if factor in groups.columns:
            if list(values) != list(groups[factor].replace("", "NA")):
                raise Unclear(f"“{factor}”在分组表里也有，但数值不同。请只留一处。")
            continue
        groups[factor] = values
    absent = [s for s in samples if s not in set(table.index)]
    if absent:
        out.notes.append(f"{name}里没有样品 {some(absent)}，它们的环境因子记为缺失。")
    out.changes.append(f"{name}：{some(table.columns)} 已并入分组表。")
    return groups


# --- the columns of the groups table ------------------------------------------------------------------------


def clean_factor(name: str, column: pd.Series, asked: bool) -> tuple[pd.Series, bool, str | None]:
    """(values, is it a numeric factor, what changed)."""
    values = column.map(number_text)
    known = values[~values.isin(c.MISSING)]
    numbers = known.map(is_number)
    if not len(known) or numbers.mean() < 0.5 and not asked:
        return column, False, None
    odd = known[~numbers]
    unclear = [v for v in dict.fromkeys(odd) if v not in NOT_MEASURED]
    if unclear:
        raise Unclear(
            f"环境因子“{name}”里有不是数字的“{unclear[0]}”。没测就留空；低于检出限请填您认可的数"
            "（常用检出限的一半）；不想用这一列，就在 soil.yaml 的 environment 里只写要用的列。"
        )
    values = values.where(~values.isin(NOT_MEASURED | set(c.MISSING)), "NA")
    note = f"“{name}”里的 {some(dict.fromkeys(odd))} 已记为缺失。" if len(odd) else None
    return values, True, note


def check_labels(kind: str, column: str, values: pd.Series, samples: pd.Series) -> None:
    absent = samples[values.isin(c.MISSING)]
    if len(absent):
        raise Unclear(
            f"{kind}“{column}”里，样品 {some(absent)} 是空的。请补上（合并过的单元格要拆开、每格都填）；"
            "不想分析的样品写进 soil.yaml 的 drop_samples。"
        )
    spellings: dict[str, list[str]] = {}
    for value in dict.fromkeys(values):
        spellings.setdefault(re.sub(r"[-_.]", "", plain(value)), []).append(value)
    alike = next((v for v in spellings.values() if len(v) > 1), None)
    if alike:
        raise Unclear(
            f"{kind}“{column}”里 {some(alike)} 只差大小写或符号，会被当成不同的组。请改成同一种写法。"
        )


def choose_columns(name: str, groups: pd.DataFrame, out: Intake) -> None:
    config, columns = out.config, [n for n in groups.columns if n != "sample"]
    for role in ("group", "block"):
        if config.get(role) and config[role] not in columns:
            raise Unclear(
                f"soil.yaml 里写的 {role} 列“{config[role]}”不在分组表里；有的列是 {some(columns)}。"
            )
    wanted = config.get("environment")
    if wanted is not None:
        absent = [n for n in wanted if n not in columns]
        if absent:
            raise Unclear(f"soil.yaml 里写的环境因子 {some(absent)} 不在分组表里；有的列是 {some(columns)}。")
    levels = {n: groups[n][~groups[n].isin(c.MISSING)].value_counts() for n in columns}
    hinted_block = [n for n in columns if re.match(BLOCK_HINT, label(n)) and len(levels[n]) > 1]

    group = config.get("group")
    if not group:

        def usable(n):
            return 1 < len(levels[n]) and levels[n].min() >= 2 and len(levels[n]) <= max(2, len(groups) / 2)

        def text(n):
            return not all(is_number(number_text(v)) for v in levels[n].index)

        named = [n for n in columns if re.match(GROUP_HINT, label(n)) and len(levels[n]) > 1]
        other = [n for n in columns if usable(n) and text(n) and n not in hinted_block]
        options = list(dict.fromkeys([*named, *other]))
        if not options:
            # One group is not a comparison, but it still names the samples: the description can be made
            alone = [n for n in columns if len(levels[n]) == 1 and text(n) and groups[n].notna().all()]
            named_alone = [n for n in alone if re.match(GROUP_HINT, label(n))]
            options = (named_alone or alone)[:1]
        if options:
            group = options[0]
            rest = (
                f"（另外 {some(options[1:])} 也可以，想换就在 soil.yaml 里写 group）" if options[1:] else ""
            )
            out.guesses.append(f"用“{group}”这一列分组：{some(levels[group].index)}{rest}。")
        else:
            out.notes.append(
                "没看出哪一列是分组。需要分组的分析做不了；有的话请在 soil.yaml 里写 group: 列名。"
            )
    if group:
        check_labels("分组列", group, groups[group], groups["sample"])
        few = [f"{k}（{v} 个）" for k, v in levels[group].items() if v < 3]
        if len(levels[group]) < 2:
            out.notes.append(f"“{group}”只有一个组，不能做组间比较。")
        if few:
            out.notes.append(
                f"这些组不到 3 个样品：{some(few)}。组间检验多半做不了；每组至少 3 个、最好 5 个以上独立样品。"
            )
    block = config.get("block")
    if not block and "block" not in config:
        options = [n for n in hinted_block if n != group and levels[n].max() > 1]
        if options:
            block = options[0]
            rest = f"（另外还有 {some(options[1:])}）" if options[1:] else ""
            out.guesses.append(
                f"把“{block}”当作区组{rest}：同一个{block}里的样品不算互相独立。不对就在 soil.yaml 里写 block: 列名，没有就写 block: 无。"
            )
    if block:
        check_labels("区组列", block, groups[block], groups["sample"])
        if group and all(groups.groupby(block)[group].nunique() == 1):
            out.notes.append(
                f"每个“{block}”只出现在一个“{group}”里，所以能比较的独立单位是“{block}”，不是样品，可用的重复比看上去少。"
            )

    variables, place, unused = [], {}, []
    for column in columns:
        if column in (group, block):
            continue
        for key, words in (("latitude", LATITUDE), ("longitude", LONGITUDE)):
            if re.match(words, label(column)):
                values, numeric, note = clean_factor(column, groups[column], True)
                groups[column], place[key] = values, column
        if column in place.values():
            continue
        if wanted is not None and column not in wanted:
            continue
        if wanted is None and re.match(NOT_A_FACTOR, label(column)):
            unused.append(column)
            continue
        values, numeric, note = clean_factor(column, groups[column], wanted is not None)
        if not numeric:
            unused.append(column)
            continue
        groups[column] = values
        if note:
            out.changes.append(f"{name}：{note}")
        if values[values != "NA"].nunique() < 2:
            out.notes.append(f"环境因子“{column}”在所有样品里都一样，没有用。")
            continue
        variables.append(column)
    if variables and wanted is None:
        out.guesses.append(f"把这些数字列当作环境因子：{some(variables, 20)}。")
    if unused:
        out.notes.append(f"分组表里没有用到的列：{some(unused)}。")
    out.roles = {"group": group, "block": block, "variables": variables, **place}


# --- everything ----------------------------------------------------------------------------------------------


def read_config(folder: Path) -> dict:
    path = folder / CONFIG
    if not path.is_file():
        return {}
    try:
        given = yaml.safe_load(decode(path.read_bytes())[0].replace("：", ": ")) or {}
    except yaml.YAMLError as error:
        line = getattr(getattr(error, "problem_mark", None), "line", None)
        raise Unclear(f"{CONFIG} 第 {line + 1 if line is not None else '?'} 行写法不对。") from None
    if not isinstance(given, dict):
        raise Unclear(f"{CONFIG} 每行应写成“名字: 内容”。")
    result = {}
    for key, value in given.items():
        name = next((k for k, words in CONFIG_KEYS.items() if key in words), None)
        if name is None:
            raise Unclear(f"{CONFIG} 里不认识“{key}”；可以写的有 {some(CONFIG_KEYS)}。")
        if name in ("group", "block"):
            value = None if value in (None, False, "无", "none") else str(value)
        elif name in ("environment", "skip", "drop_samples"):
            value = [str(v) for v in (value if isinstance(value, list) else [] if value is None else [value])]
        else:
            value = value or {}
            if not isinstance(value, dict):
                raise Unclear(f"{CONFIG} 的 {key} 下面要写成“名字: 内容”。")
            if name == "files":
                value = {k.casefold(): str(v) for k, v in value.items()}
        result[name] = value
    return result


def prepare(folder: Path, declared: set[str]) -> Intake:
    """Read everything in ``folder``; ``declared`` are the names of inputs that the modules know."""
    out = Intake(folder)
    try:
        out.config = read_config(folder)
    except Unclear as error:
        out.problems.append(str(error))
        return out
    tables: dict[str, pd.DataFrame] = {}
    entries = [p for p in sorted(folder.iterdir()) if p.name not in (RESULTS, CONFIG)]
    entries = [p for p in entries if not p.name.startswith((".", "~$"))]
    for path in entries:
        if path.is_dir() or path.suffix.lower() not in TABLE_SUFFIXES:
            if path.suffix.lower() == ".xls":
                out.problems.append(f"{path.name}：是旧版 Excel 格式，请另存为 .xlsx 或 CSV。")
            continue
        changes: list[str] = []
        try:
            for name, rows in raw_rows(path, changes):
                tables[name] = tidy(name, rows, changes)
        except Unclear as error:
            out.problems.append(f"{path.name}：{error}")
        out.changes += changes
    entries = [p for p in entries if p.suffix.lower() != ".xls"]
    chosen = assign(tables, entries, declared, out.config.get("files", {}), out)
    out.found |= chosen

    def attempt(role, work):
        try:
            return work()
        except Unclear as error:
            out.problems.append(f"{chosen.get(role, role)}：{error}")
            return None

    groups = None
    if "groups" in chosen:
        other = tables.get(chosen.get("abundance") or chosen.get("ko"))
        known = [] if other is None else [*other.columns[1:], *other.iloc[:, 0]]
        name = chosen["groups"]
        groups = attempt("groups", lambda: clean_groups(name, tables[name], known, out))
    samples = None if groups is None else list(groups["sample"])
    if groups is not None and "environment" in chosen:
        name = chosen["environment"]
        attempt("environment", lambda: join_environment(name, groups, tables[name], out))
    for role, name in chosen.items():
        if role in ("groups", "environment", "taxonomy") or "groups" in chosen and groups is None:
            continue
        frame = tables[name]
        if role == "abundance":
            frame, labels = split_labels(name, frame, out)
            if labels is not None and "taxonomy" not in chosen:
                cleaned = attempt("abundance", lambda: clean_taxonomy(name, labels, out))
                if cleaned is not None:
                    out.tables["taxonomy"] = cleaned
                    out.found["taxonomy"] = name
        if role == "abundance" or role == "ko" or is_matrix(frame, samples):
            cleaned = attempt(role, lambda: clean_matrix(name, frame, samples, out))
        else:
            cleaned = attempt(role, lambda: clean_long(name, frame, samples, out))
        if cleaned is not None:
            out.tables[role] = cleaned
    abundance = out.tables.get("abundance")
    if "taxonomy" in chosen:
        name = chosen["taxonomy"]
        cleaned = attempt("taxonomy", lambda: clean_taxonomy(name, tables[name], out))
        if cleaned is not None:
            out.tables["taxonomy"] = cleaned
    if abundance is not None and "taxonomy" in out.tables:
        attempt("taxonomy", lambda: compare_features(abundance, out.tables["taxonomy"]))
    if abundance is not None and "ko" in declared and "ko" not in out.tables:
        if abundance.iloc[:, 0].str.fullmatch(r"(ko:)?K\d{5}").mean() > 0.9:
            out.tables["ko"], out.found["ko"] = abundance, chosen["abundance"]
    if groups is not None:
        measured = [t for r, t in out.tables.items() if r != "taxonomy" and is_matrix(t, samples)]
        if measured:
            used = {n for t in measured for n in t.columns[1:]}
            extra = [s for s in samples if s not in used]
            dropped = set(match_names(out.config.get("drop_samples") or [], samples)[0].values())
            if set(extra) - dropped:
                out.notes.append(
                    f"分组表里的 {some(s for s in extra if s not in dropped)} 没有丰度数据，没有分析。"
                )
            groups = groups[groups["sample"].isin(used)].reset_index(drop=True)
        attempt("groups", lambda: choose_columns(chosen["groups"], groups, out))
        out.tables["groups"] = groups
    if out.unused:
        out.notes.append(f"没有用到的文件：{some(out.unused)}。")
    return out


def is_matrix(frame: pd.DataFrame, samples: list[str] | None) -> bool:
    """Features x samples (either way round), as opposed to a list of annotations."""
    if numeric_share(frame) < 0.95:
        return False
    if not samples:
        return True
    return bool(match_names(frame.columns[1:], samples)[0] or match_names(frame.iloc[:, 0], samples)[0])


def clean_long(name: str, frame: pd.DataFrame, samples: list[str] | None, out: Intake) -> pd.DataFrame:
    """A list with one row per gene, genome or hit: only sample names in a sample column are aligned."""
    column = sample_column(frame)
    if column is None or not samples:
        return frame
    mapping, missing = match_names(dict.fromkeys(frame[column]), samples)
    drop = set(out.config.get("drop_samples") or [])
    missing = [n for n in missing if n not in drop]
    if missing:
        raise Unclear(f"这些样品在分组表里找不到：{some(missing)}{close_names(missing, samples)}。")
    out.changes += rename_note(name, mapping)
    frame = frame[~frame[column].isin(drop)]
    return frame.assign(**{column: frame[column].map(mapping)}).rename(columns={column: "sample"})


def compare_features(abundance: pd.DataFrame, taxonomy: pd.DataFrame) -> None:
    known = set(taxonomy.iloc[:, 0])
    absent = [f for f in abundance.iloc[:, 0] if f not in known]
    if absent:
        raise Unclear(
            f"丰度表里有 {len(absent)} 个特征在这里找不到，例如 {some(absent, 3)}。两张表的特征名要一致；"
            "确实没有分类结果的，也要有一行，后面留空。"
        )


def write(out: Intake, folder: Path) -> dict[str, Path]:
    """Write the clean tables; returns every input by name."""
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("*.tsv"):
        old.unlink()
    paths = dict(out.paths)
    for role, frame in out.tables.items():
        paths[role] = folder / f"{role}.tsv"
        c.write_table(paths[role], frame)
    return paths
