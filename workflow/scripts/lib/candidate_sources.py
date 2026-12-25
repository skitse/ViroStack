"""Verify per-sample caller support before using it as evidence in candidate selection."""

from __future__ import annotations

import csv
import hashlib
import io
from pathlib import Path


def read_imported_support(path: str | Path, sequences: dict[str, str]) -> tuple[dict, dict]:
    """Return native-shaped rows and a receipt for exactly the bytes that were checked."""
    content = Path(path).read_bytes()
    reader = csv.DictReader(io.StringIO(content.decode("utf-8"), newline=""), delimiter="\t")
    fields = reader.fieldnames or []
    required = {"candidate_id", "source_tools", "sequence_sha256"}
    if not required.issubset(fields) or len(fields) != len(set(fields)):
        raise ValueError(
            f"{path}: imported provenance needs unique columns including {', '.join(sorted(required))}"
        )
    result = {}
    for row in reader:
        name = row.get("candidate_id")
        if name not in sequences or name in result or None in row or None in row.values():
            raise ValueError(f"{path}: unexpected or duplicate candidate {name!r} at line {reader.line_num}")
        sequence = sequences[name]
        if hashlib.sha256(sequence.upper().encode()).hexdigest() != row["sequence_sha256"].strip().lower():
            raise ValueError(f"{path}: sequence_sha256 differs or is missing for {name}")
        length = row.get("length", "").strip()
        if length and (not length.isdecimal() or int(length) != len(sequence)):
            raise ValueError(f"{path}: length differs for {name}")
        callers = [text.strip() for text in row["source_tools"].split(",")]
        if any(not caller for caller in callers) or len({caller.casefold() for caller in callers}) != len(
            callers
        ):
            raise ValueError(f"{path}: source_tools must name distinct, nonempty callers for {name}")
        row["source_tools"] = ",".join(callers)
        result[name] = row
    if result.keys() != sequences.keys():
        missing = sorted(sequences.keys() - result.keys())
        raise ValueError(f"{path}: missing imported provenance for {', '.join(missing[:5])}")
    receipt = {
        "path": str(path),
        "sha256": hashlib.sha256(content).hexdigest(),
        "verified_candidates": len(result),
    }
    return list(result.values()), receipt
