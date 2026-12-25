"""Record completed outputs for explicit cross-run reuse, including failed runs."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING

from control.errors import IdentityError
from control.identity import file_hash, now
from lib.atomic_json import atomic_json

if TYPE_CHECKING:
    from control.config import Context

RECEIPT = "provenance/products.json"
TIMESTAMP = ".snakemake_timestamp"  # Snakemake's own file in a directory output, not a result


def record_products(ctx: Context, finished_outputs: Iterable[object]) -> None:
    root = ctx.run / "results"
    target = ctx.run / RECEIPT
    prior = json.loads(target.read_text()) if target.exists() else {}
    files = prior.get("files", {})
    directories = prior.get("directories", {})
    for raw in finished_outputs:
        path = Path(str(raw)).resolve()
        if root != path and root not in path.parents:
            continue
        candidates = path.rglob("*") if path.is_dir() else [path]
        members = []
        for item in candidates:
            if item.is_file() and item.name != TIMESTAMP:
                relative = str(item.relative_to(ctx.run))
                files[relative] = {"sha256": file_hash(item), "size": item.stat().st_size}
                members.append(relative)
        if path.is_dir():
            directories[str(path.relative_to(ctx.run))] = sorted(members)
    atomic_json(
        target,
        {
            "schema_version": 1,
            "recorded": now(),
            "files": files,
            "directories": directories,
            "scope": "completed Snakemake rule outputs; not biological acceptance",
        },
    )


def verify_import(path: str | Path) -> dict | None:
    """An unowned external input needs no fabricated history; owned outputs do."""
    path = Path(path).resolve()
    root = next((root for root in path.parents if (root / "provenance/run.json").is_file()), None)
    if root is None:
        return None
    if (root / ".writer").exists():
        raise IdentityError(f"Imported run has an active/unknown writer: {root}", code="IDN010")
    if not (root / RECEIPT).is_file():
        raise IdentityError(f"No completed-product record for imported result: {path}", code="IDN010")
    contents = json.loads((root / RECEIPT).read_text())
    if not path.exists():
        raise IdentityError(f"Imported result is incomplete or missing: {path}", code="IDN010")
    entries = [path]
    if path.is_dir():
        entries = [item for item in path.rglob("*") if item.is_file() and item.name != TIMESTAMP]
        declared = contents.get("directories", {}).get(str(path.relative_to(root)))
        if declared is None or sorted(str(item.relative_to(root)) for item in entries) != declared:
            raise IdentityError(
                f"Imported directory membership changed or was not declared: {path}", code="IDN010"
            )
    files = contents.get("files", {})
    for item in entries:
        if not item.is_file() or item.name == TIMESTAMP:
            continue
        expected = files.get(str(item.relative_to(root)))
        if not expected or file_hash(item) != expected.get("sha256"):
            raise IdentityError(f"Imported result is incomplete or changed: {item}", code="IDN010")
    return {
        "run": str(root),
        "path": str(path),
        "run_identity": json.loads((root / "provenance/run.json").read_text())["identity"],
    }


def receipt_issues(run: str | Path, required: Iterable[str]) -> list[tuple[str, str]]:
    """Read and verify a finished run's product receipt, plus the specified required result paths."""
    run = Path(run).resolve()
    receipt_path = run / RECEIPT
    if (run / ".writer").exists():
        return [(str(receipt_path), "a writer guard is present")]
    if not receipt_path.is_file():
        return [(str(receipt_path), "completed-product receipt is missing")]
    record = json.loads(receipt_path.read_text())
    if (
        not isinstance(record, dict)
        or record.get("schema_version") != 1
        or not isinstance(record.get("files"), dict)
        or not isinstance(record.get("directories"), dict)
    ):
        return [(str(receipt_path), "invalid completed-product receipt")]
    files, directories = record["files"], record["directories"]
    issues = [(name, "required product has no receipt") for name in sorted(set(required) - files.keys())]
    issues += [
        (name, issue) for name, expected in files.items() for issue in _file_issues(run, name, expected)
    ]
    issues += [
        (name, issue)
        for name, members in directories.items()
        for issue in _directory_issues(run, name, members, files)
    ]
    return issues


def _receipted_path(run: Path, relative: str) -> Path | None:
    """The path a receipt names, or None when it is not a regular path under ``results/``."""
    path = run / relative
    if not Path(relative).is_absolute() and (run / "results") in path.parents and path.resolve() == path:
        return path
    return None


def _file_issues(run: Path, relative: str, expected: object) -> Iterator[str]:
    path = _receipted_path(run, relative)
    if path is None:
        yield "receipt path is not a regular path under results/"
    elif not path.is_file():
        yield "receipted file is missing"
    elif (
        not isinstance(expected, dict)
        or path.stat().st_size != expected.get("size")
        or file_hash(path) != expected.get("sha256")
    ):
        yield "file size or SHA-256 differs from the completed-product receipt"


def _directory_issues(run: Path, relative: str, expected: object, files: dict) -> Iterator[str]:
    path = run / relative
    if path != run / "results" and _receipted_path(run, relative) is None:
        yield "receipted directory is outside results/"
        return
    if path.resolve() != path or not path.is_dir():
        yield "receipted directory is missing or uses a symlink"
        return
    actual = sorted(
        str(item.relative_to(run))
        for item in path.rglob("*")
        if (item.is_file() or item.is_symlink()) and item.name != TIMESTAMP
    )
    if actual != expected or not set(actual).issubset(files):
        yield "directory membership differs from the completed-product receipt"


def invalidate_products(ctx: Context, pending_outputs: Iterable[object]) -> None:
    """A scheduled writer invalidates older receipts before it can touch output."""
    target = ctx.run / RECEIPT
    if not target.exists():
        return
    record = json.loads(target.read_text())
    pending = [Path(str(raw)).resolve() for raw in pending_outputs]

    def overlaps(relative: str) -> bool:
        path = (ctx.run / relative).resolve()
        return any(path == item or path in item.parents or item in path.parents for item in pending)

    record["files"] = {key: value for key, value in record.get("files", {}).items() if not overlaps(key)}
    record["directories"] = {
        key: value for key, value in record.get("directories", {}).items() if not overlaps(key)
    }
    atomic_json(target, record)
