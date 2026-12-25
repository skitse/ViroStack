"""Shared formatting and saved-table reading for acceptance checks."""

from __future__ import annotations

import csv
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from control.stage_acceptance import file_entry

PASS, FAIL, SKIP = "PASS", "FAIL", "SKIP"
EXAMPLES = 5


def rows_of(path: str | Path) -> tuple[list[dict[str, str]], list[str]]:
    with Path(path).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        return list(reader), list(reader.fieldnames or [])


def number(text: str | None) -> float | None:
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def result(check: str, module: str, state: str, detail: str, examples: Iterable[str] = ()) -> dict[str, Any]:
    examples = list(examples)
    item = {"check": check, "module": module, "state": state, "detail": detail}
    if examples:
        item["examples"] = examples[:EXAMPLES]
        item["count"] = len(examples)
    return item


def module_table(
    run: Any, module: str, relative: str
) -> tuple[list[dict[str, str]] | None, list[str] | None, tuple[str, str] | None]:
    """(rows, fields, None) or (None, None, (state, why)) for a table of an enabled module."""
    if not run.enabled(module):
        return None, None, (SKIP, f"{module} is not enabled")
    path = run.results / module / relative
    if not path.is_file():
        return None, None, (FAIL, f"missing {path.relative_to(run.run)}")
    rows, fields = rows_of(path)
    return rows, fields, None


def checked_output(run: Any, path: Path, entry: dict | None = None) -> dict:
    """Verify a published file with its receipt, or an in-run file outside results/."""
    relative = path.relative_to(run.run)
    covered = relative.parts[0] == "results"
    if covered and entry is None:
        files = run.products.get("files") or {}
        entry = files.get(relative.as_posix(), files.get(str(relative)))
    if entry is not None and not isinstance(entry, dict):
        raise ValueError(f"{relative}: malformed file receipt")
    checked, problems = file_entry(run.run, relative.as_posix(), entry, covered)
    if problems:
        raise ValueError(problems[0])
    return checked
