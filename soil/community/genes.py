"""Tables of a gene catalogue: gene abundances, KO annotations, and gene copies per genome."""

from __future__ import annotations

import gzip
import re
from pathlib import Path

import numpy as np
import pandas as pd

import community as c

FASTA = re.compile(r"\.(fa|fna|ffn|faa|fasta)(\.gz)?$", re.IGNORECASE)
KO = re.compile(r"(?<![A-Za-z0-9])K\d{5}(?!\d)")
# Ribosomal proteins that nearly every bacterium and archaeon has once; all are among the 76 universal
# single-copy genes of Manor & Borenstein 2015 Genome Biol. 16:53.
SINGLE_COPY = (
    "K02950 K02992 K02967 K02982 K02986 K02988 K02994 K02996 K02946 K02948 K02952 K02956 K02961 K02965 K02863 "
    "K02886 K02906 K02926 K02931 K02933 K02864 K02867 K02871 K02874 K02876 K02878 K02881 K02890 K02892 K02895"
).split()
COPIES, AS_GIVEN = "copies per genome", "as given"


def read_ko(path: Path | str) -> dict[str, list[str]]:
    """gene -> KO numbers, from any table with the gene first and a K number somewhere after it."""
    found: dict[str, list[str]] = {}
    with open(path, encoding="utf-8-sig") as handle:
        for line in handle:
            # KofamScan puts a star before confident hits
            part = line.rstrip("\n").lstrip("*").strip("\t ").split("\t")
            for ko in KO.findall(" ".join(part[1:])):
                if ko not in found.setdefault(part[0], []):
                    found[part[0]].append(ko)
    if not found:
        raise c.TableError(f"{path}: no gene with a KEGG number (K and five digits)")
    return found


def per_genome(abundance: pd.DataFrame, ko: dict[str, list[str]] | None) -> tuple[pd.DataFrame, str, str]:
    """(values, unit, why not): abundances divided by the median of single-copy genes of each sample.

    Right only for abundances corrected for gene length. Needs 15 of the 30 markers, at least half of them in
    every sample; otherwise the table comes back unchanged with the reason.
    """
    if ko is None:
        return abundance, AS_GIVEN, "no KO annotation"
    rows = [(gene, k) for gene, ids in ko.items() if gene in abundance.index for k in ids if k in SINGLE_COPY]
    if not rows:
        return abundance, AS_GIVEN, "no single-copy genes"
    markers = abundance.loc[[gene for gene, _ in rows]].groupby(np.array([k for _, k in rows])).sum()
    if len(markers) < 15 or (markers > 0).mean().min() < 0.5 or (markers.median() <= 0).any():
        return abundance, AS_GIVEN, "too few single-copy genes"
    return abundance / markers.median(), COPIES, ""


def looks_like_counts(abundance: pd.DataFrame) -> bool:
    values = abundance.to_numpy()
    return bool((values == np.floor(values)).all() and values.max() > 1)


UNITS = {
    COPIES: ("平均每个基因组几份", "Copies per genome"),
    "per million": ("每百万份基因里几份", "Per million genes"),
    "per million reads": ("每百万条 reads 里几条", "Reads per million reads"),
}


def normalise(
    abundance: pd.DataFrame, ko: dict[str, list[str]] | None
) -> tuple[pd.DataFrame, str, list[dict]]:
    """(values, unit, limits): copies per genome when possible, else shares of the whole table, per million."""
    total = abundance.sum()
    if (total <= 0).any():
        raise c.TableError(f"samples without any gene: {', '.join(total.index[total <= 0])}")
    limits = []
    values, unit, why = per_genome(abundance, ko)
    if looks_like_counts(abundance):
        limits.append(
            {
                "zh": "基因丰度表里是整数计数，看不出按基因长度校正过：长基因的数会偏大，不同家族之间不能比大小；同一家族在各组之间可以比。能换成 TPM 更好。",
                "en": "Counts are not corrected for gene length: compare groups, not features with each other. TPM is better.",
            }
        )
    if unit == COPIES:
        limits.append(
            {
                "zh": "“每个基因组几份”是用 30 个核糖体蛋白单拷贝基因换算的，只代表细菌和古菌；真菌的基因会被算进分子，数值偏高。",
                "en": "Copies per genome are scaled by ribosomal single-copy genes of bacteria and archaea; fungal genes inflate them.",
            }
        )
        return values, unit, limits
    reason = {
        "no KO annotation": "没有给基因的 KO 注释",
        "no single-copy genes": "KO 注释里没有找到单拷贝基因",
        "too few single-copy genes": "单拷贝基因太少",
    }[why]
    limits.append(
        {
            "zh": f"{reason}，只能换算成占基因总量的比例：别的基因变多，这里就会跟着变小。请给完整的基因丰度表，只挑几行的话这个比例没有意义。",
            "en": f"Shares of all genes ({why}): compositional, and meaningless unless the whole gene table was given.",
        }
    )
    return abundance / total * 1e6, "per million", limits


def match(annotated, abundance: pd.DataFrame, what: str) -> tuple[list[str], list[dict]]:
    """(annotated genes that are in the abundance table, limits); an error when none is."""
    known = set(abundance.index)
    shared = [g for g in annotated if g in known]
    if not shared:
        raise c.TableError(
            f"{what}: none of its genes is in the gene abundance table (for example {next(iter(annotated), '-')}; "
            f"the table has {abundance.index[0]}); both must use the same gene names"
        )
    lost = len(annotated) - len(shared)
    if not lost:
        return shared, []
    return shared, [
        {
            "zh": f"注释到的 {len(annotated)} 个基因里，有 {lost} 个不在基因丰度表里，没有计入。",
            "en": f"{lost} of {len(annotated)} annotated genes are not in the abundance table and were left out.",
        }
    ]


def fasta_files(folder: Path | str) -> dict[str, Path]:
    """{sample or genome: FASTA file}, from the names of the files in a folder."""
    folder = Path(folder)
    files = [folder] if folder.is_file() else sorted(p for p in folder.iterdir() if FASTA.search(p.name))
    result = {}
    for path in files:
        name = FASTA.sub("", path.name)
        if name in result:
            raise c.TableError(f"{folder}: two files for {name}")
        result[name] = path
    if not result:
        raise c.TableError(
            f"{folder}: no FASTA files (names must end in .fa, .fna, .ffn, .faa or .fasta, optionally .gz)"
        )
    return result


def read_fasta(path: Path | str, whole_header: bool = False):
    """(name, sequence) one by one; the name is the first word of the header, or all of it."""
    name, parts = None, []
    try:
        with gzip.open(path, "rt") if str(path).endswith(".gz") else open(path, encoding="utf-8") as handle:
            for line in handle:
                if line.startswith(">"):
                    if name is not None:
                        yield name, "".join(parts)
                    words = line[1:].split()
                    if not words:
                        raise c.TableError(f"{path}: a sequence has no name")
                    name, parts = (line[1:].strip() if whole_header else words[0]), []
                elif name is not None:
                    parts.append(line.strip())
                elif line.strip():
                    raise c.TableError(f"{path}: not a FASTA file (it must start with >)")
    except (UnicodeDecodeError, gzip.BadGzipFile, EOFError):
        raise c.TableError(f"{path}: not a FASTA file, or damaged") from None
    if name is None:
        raise c.TableError(f"{path}: no sequences")
    yield name, "".join(parts)
