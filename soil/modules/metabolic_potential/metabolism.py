"""Pathway completeness from KO numbers, told apart from what an incomplete genome cannot say."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import community as c
from community.genes import KO

NEEDED = ("pathway", "step", "ko")
PRESENT, MISSING, UNKNOWN = "present", "absent", "unknown"


def read_pathways(path: Path | str) -> pd.DataFrame:
    """A table of pathway, step and the KO numbers that fill it; alternatives are separated by |."""
    table = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    table.columns = [str(x).strip().lower() for x in table.columns]
    absent = [x for x in NEEDED if x not in table.columns]
    if absent:
        raise c.TableError(f"{path}: needs the columns {', '.join(absent)}")
    table["alternatives"] = [tuple(x.strip() for x in str(k).split("|") if x.strip()) for k in table["ko"]]
    wrong = [x for row in table["alternatives"] for x in row if not KO.fullmatch(x)]
    if wrong:
        raise c.TableError(f"{path}: {wrong[0]} is not a KO number (they look like K01234)")
    if (table["alternatives"].map(len) == 0).any():
        raise c.TableError(f"{path}: every step needs at least one KO number")
    return table


def read_ko(path: Path | str) -> pd.DataFrame:
    """KO numbers per genome: either a wide table (KO rows, genome columns) or two columns, genome and KO."""
    table = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    if table.shape[1] < 2:
        raise c.TableError(f"{path}: needs at least two tab-separated columns")
    first = table.iloc[:, 0].astype(str)
    # The first column decides the shape: KO numbers mean a wide table, anything else means genome and KO pairs
    if not first.map(lambda x: bool(KO.fullmatch(x.strip()))).all():
        genomes, numbers = table.columns[0], table.columns[1]
        wrong = [x for x in table[numbers] if not KO.fullmatch(str(x).strip())]
        if wrong:
            raise c.TableError(f"{path}: {wrong[0]} in column {numbers} is not a KO number")
        pairs = pd.DataFrame({"genome": table[genomes].astype(str), "ko": table[numbers].astype(str)})
        wide = pd.crosstab(pairs["ko"], pairs["genome"])
        return wide.astype(float)
    wide = table.set_index(first.str.strip()).iloc[:, 1:]
    wide.index.name = "ko"
    for column in wide.columns:
        wide[column] = pd.to_numeric(wide[column], errors="coerce")
    if wide.isna().any().any():
        raise c.TableError(f"{path}: the table must hold numbers (how many copies, or 0 and 1)")
    return wide


def steps_found(pathways: pd.DataFrame, present: set[str]) -> pd.Series:
    """True for every step of which at least one of its KO numbers is there."""
    return pathways["alternatives"].map(lambda ks: any(k in present for k in ks))


def completeness(pathways: pd.DataFrame, ko: pd.DataFrame) -> pd.DataFrame:
    """For every genome and pathway: steps found, steps in all, and the share."""
    rows = []
    for genome in ko.columns:
        present = set(ko.index[ko[genome] > 0])
        found = steps_found(pathways, present)
        for name, part in pathways.groupby("pathway", sort=False):
            whole = len(part)
            seen = int(found[part.index].sum())
            rows.append(
                {
                    "genome": genome,
                    "pathway": name,
                    "steps": whole,
                    "steps_found": seen,
                    "share": seen / whole,
                    "missing_steps": ", ".join(part.loc[~found[part.index], "step"]),
                }
            )
    return pd.DataFrame(rows)


def could_be_whole(
    missing: int, completeness_percent: float, risk: float = 0.05, together: bool = False
) -> bool:
    """Whether every missing step could have been lost with the genome's missing part alone.

    What a MAG loses, it loses in pieces of contig, so steps that sit in one operon go together. Measured on
    3000-gene genomes with 20-gene losses: three steps of one operon are all lost 9% of the time at 90%
    completeness, where steps spread over the genome are lost together 0.08% of the time. With ``together``
    the whole pathway counts as one piece, which is what the measurement says for an operon.
    """
    if missing == 0:
        return True
    lost = max(0.0, 1 - completeness_percent / 100)
    return bool(lost >= risk) if together else bool(lost**missing >= risk)


def verdict(table: pd.DataFrame, quality: pd.Series, together: dict | None = None) -> pd.Series:
    """present, unknown or absent for every genome and pathway; unknown is not absent.

    ``together``: {pathway: whether its steps sit in one operon}, from the pathway table.
    """
    out = []
    for _, row in table.iterrows():
        missing = row["steps"] - row["steps_found"]
        if missing == 0:
            out.append(PRESENT)
        elif could_be_whole(
            missing,
            float(quality.get(row["genome"], 100.0)),
            together=bool((together or {}).get(row["pathway"], False)),
        ):
            out.append(UNKNOWN)
        else:
            out.append(MISSING)
    return pd.Series(out, index=table.index)


def together(pathways: pd.DataFrame, ko: pd.DataFrame, genomes: list[str]) -> pd.DataFrame:
    """Which pathways no single genome holds whole, but the genomes together do, and who holds which step."""
    present = set(ko.index[(ko[genomes] > 0).any(axis=1)])
    rows = []
    for name, part in pathways.groupby("pathway", sort=False):
        found = steps_found(part, present)
        if not found.all():
            continue
        alone = max(int(steps_found(part, set(ko.index[ko[genome] > 0])).sum()) for genome in genomes)
        if alone == len(part):
            continue
        holders = {}
        for step, keys in zip(part["step"], part["alternatives"]):
            holders[step] = [
                genome for genome in genomes if any(ko.loc[k, genome] > 0 for k in keys if k in ko.index)
            ]
        rows.append(
            {
                "pathway": name,
                "steps": len(part),
                "most_steps_in_one_genome": alone,
                "genomes_per_step": "; ".join(f"{s}: {len(g)}" for s, g in holders.items()),
            }
        )
    return pd.DataFrame(rows)


def weighted_share(table: pd.DataFrame, abundance: pd.DataFrame, which: str = PRESENT) -> pd.DataFrame:
    """Per sample, the share of the abundance held by genomes that have each pathway whole."""
    rows = {}
    usable = abundance.loc[[x for x in abundance.index if x in set(table["genome"])]]
    weights = usable / usable.sum()
    for name, part in table.groupby("pathway", sort=False):
        holders = [x for x in part.loc[part["verdict"] == which, "genome"] if x in weights.index]
        rows[name] = weights.loc[holders].sum() if holders else pd.Series(0.0, index=weights.columns)
    return pd.DataFrame(rows).T.rename_axis("pathway")


def unknown_share(table: pd.DataFrame) -> float:
    """How much of the table is 'cannot tell' rather than present or absent."""
    return float((table["verdict"] == UNKNOWN).mean()) if len(table) else np.nan
