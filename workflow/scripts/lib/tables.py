"""Strict TSV reading and atomic TSV writing."""

from __future__ import annotations

import csv
import os
import tempfile
from pathlib import Path
from typing import Iterable, Mapping, Sequence

MISSING = "NA"


def read_tsv(path: Path | str, required: Sequence[str] = ()) -> tuple[list[str], list[dict[str, str]]]:
    """Return the header and rows. Reject duplicate columns, ragged rows and missing required columns."""
    path = Path(path)
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle, delimiter="\t")
        header = next(reader, None)
        if header is None:
            raise ValueError(f"{path}: empty table without a header")
        if len(set(header)) != len(header):
            raise ValueError(f"{path}: duplicate column names")
        absent = [column for column in required if column not in header]
        if absent:
            raise ValueError(f"{path}: missing required columns {absent}")
        rows = []
        for number, values in enumerate(reader, start=2):
            if len(values) != len(header):
                raise ValueError(f"{path}:{number}: expected {len(header)} fields, found {len(values)}")
            rows.append(dict(zip(header, values)))  # noqa: B905
    return header, rows


def read_legacy_tsv(path: str | Path) -> tuple[Sequence[str], list[dict[str, str]]]:
    """Read a historical table, ignoring empty physical lines as DictReader does."""
    with Path(path).open(newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if not reader.fieldnames or len(reader.fieldnames) != len(set(reader.fieldnames)):
            raise ValueError(f"Invalid or duplicate header: {path}")
        rows = list(reader)
        if any(None in row or any(v is None for v in row.values()) for row in rows):
            raise ValueError(f"Malformed table: {path}")
        return reader.fieldnames, rows


def write_tsv(path: Path | str, rows: Iterable[Mapping[str, object]], fields: Sequence[str]) -> None:
    """Write rows atomically; ``None`` becomes ``NA`` so missing values are never blank or zero."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        # mkstemp creates the file 0600; give the table the mode an ordinary open() would, so the
        # project group can read results (route-2 pilot, 2026-11-24).
        os.chmod(temporary, 0o666 & ~_umask())
        with os.fdopen(descriptor, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(fields), delimiter="\t", lineterminator="\n")
            writer.writeheader()
            for row in rows:
                writer.writerow({key: MISSING if value is None else value for key, value in row.items()})
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def _umask() -> int:
    """The process umask (reading it means setting it, so it is put back at once)."""
    mask = os.umask(0o022)
    os.umask(mask)
    return mask
