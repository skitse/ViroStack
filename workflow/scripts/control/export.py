"""Submission package of a finished run (``pipeline.py export --run RUN``).

Written from the run's own records, never from today's defaults:

* ``methods/``: the methods draft, ``software.tsv`` and ``references.bib`` of ``pipeline.py methods``;
* ``databases.tsv``: every database the run used, with its version and content identity (receipt);
* ``audit/``: the result audit of ``pipeline.py audit``;
* ``supplementary/``: copies of the main product tables that exist, with ``manifest.tsv`` (source path,
  size, SHA-256) so a reader can match each file to the run;
* ``data-availability.md``: a statement stub listing what must be deposited and what to fill in;
* ``export_manifest.tsv``: every other file of the package (path, size, SHA-256).

Deposit tables for sequence archives (MIUViG/MIxS fields) are not written: their current required
fields have to be confirmed and cited first (see docs/development/roadmap/work-plan.md, package D2).
The run directory is only read.

The folder holds exactly the files ``export_manifest.tsv`` lists (audit V52). ``--output`` must be
absent, empty, or hold an earlier ViroStack package unchanged: exactly the files its own
``export_manifest.tsv`` lists, with those checksums. That package is replaced (its listed files are
removed, never anything else); a folder with any other file, or with a listed file edited since (for
example a filled-in ``data-availability.md``), is refused (EXP001). The package is written into a
temporary folder beside ``--output`` first, so a refused or failed export leaves the folder as it was.

A product table is copied only when it matches the run's own completed-product receipt
(``provenance/products.json``, checked by ``control.products.verify_import``, as imports are): a table
changed after the run, one without a receipt, or a run whose writer is still active is refused (EXP002)
before anything is written.

A run made by ``extend --from-run`` has no results of its own for the modules it reused (they are off
in its configuration): their declared tables are the source run's (the run's reuse record), copied under
the same names, checked against the source run's receipt, and listed in ``manifest.tsv`` with their path
relative to this run (``../SOURCE/results/MODULE/...``). A reuse whose source run has no readable
records is refused (EXP002).
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import tempfile
from collections.abc import Iterable
from pathlib import Path

from lib.legacy_routing import route_for_method

from control.audit import write_audit
from control.config import ConfigError
from control.delivery_registry import REPO, delivery_name, delivery_source, supplementary_paths
from control.identity import IdentityError
from control.methods import load_run, verified_recorded_release, write_methods
from control.products import verify_import
from control.run_records import latest_effective_config

EXPORT_MANIFEST = "export_manifest.tsv"
EXPORT_FIELDS = ["file", "bytes", "sha256"]


SUPPLEMENTARY = supplementary_paths(REPO)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def reused_sources(run: Path) -> dict[str, Path]:
    """Module -> source run, for the modules this run reused through ``extend --from-run`` (its reuse
    record) and does not compute itself; EXP002 when that source run's records cannot be read."""
    effective = latest_effective_config(run)
    record = effective.get("reuse") if isinstance(effective, dict) else None
    if not isinstance(record, dict):
        return {}
    modules = effective.get("modules") or {}
    reused = {
        entry.get("module")
        for entry in record.get("entries") or ()
        if isinstance(entry, dict) and not (modules.get(entry.get("module")) or {}).get("enabled")
    }
    reused.discard(None)
    if not reused:
        return {}
    source = Path(str(record.get("source_run"))).resolve()
    if not (source / "provenance/products.json").is_file():
        raise ConfigError(
            f"{run}: reuses {', '.join(sorted(reused))} from run {source}, which has no readable "
            "completed-product record (provenance/products.json)",
            code="EXP002",
        )
    return {name: source for name in reused}


def table_owner(run: Path, relative: str, sources: dict[str, Path]) -> Path:
    """The run that holds the declared table ``relative`` (results/MODULE/...): a reused module's source."""
    return sources.get(relative.split("/")[1], run)


def write_databases(identity: dict, path: Path) -> Path:
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["database", "version", "content_identity"])
        for name, entry in sorted(identity.get("databases", {}).items()):
            writer.writerow([name, entry.get("version", ""), entry.get("content_identity", "")])
    return path


def verified_tables(run: Path, repo: Path | None = None) -> dict[str, str]:
    """Return present declared deliveries with the checksum of each exact receipted path."""
    try:
        selected = SUPPLEMENTARY if repo is None else supplementary_paths(repo)
    except ValueError as exc:
        raise ConfigError(f"Invalid supplementary deliveries: {exc}", code="EXP002") from exc
    run = Path(run).resolve()
    sources = reused_sources(run)
    present, problems = {}, []
    recorded = {}
    for relative in selected:
        owner = table_owner(run, relative, sources)
        if not (owner / relative).is_file():
            continue
        try:
            source = delivery_source(owner, relative)
            receipt = verify_import(source)
            if not receipt or Path(receipt["run"]) != owner or Path(receipt["path"]) != source:
                raise ValueError("No completed-product receipt matches the declared path")
            if owner not in recorded:
                recorded[owner] = json.loads((owner / "provenance/products.json").read_text())["files"]
            checksum = recorded[owner].get(relative, {}).get("sha256")
            if not isinstance(checksum, str):
                raise ValueError("Completed-product receipt is missing the declared file checksum")
        except (IdentityError, OSError, KeyError, ValueError) as exc:
            shown = relative if owner == run else os.path.relpath(owner / relative, run)
            problems.append(f"{shown} ({exc})")
        else:
            present[relative] = checksum
    if problems:
        more = f"; and {len(problems) - 5} more" if len(problems) > 5 else ""
        raise ConfigError(
            f"{run}: {len(problems)} product table(s) do not match the run's completed-product record "
            f"(provenance/products.json): " + "; ".join(problems[:5]) + more,
            code="EXP002",
        )
    return present


def package_files(folder: Path) -> list[str]:
    """Every file under ``folder`` (symlinks included), relative to it."""
    return sorted(
        str(path.relative_to(folder)) for path in folder.rglob("*") if path.is_symlink() or not path.is_dir()
    )


def earlier_package(out: Path) -> list[str]:
    """Files of an earlier, unchanged ViroStack package in ``out`` (to replace); EXP001 for anything else."""
    if not out.exists():
        return []
    if not out.is_dir():
        raise ConfigError(f"The export destination is not a folder: {out}", code="EXP001")
    present = package_files(out)
    if not present:
        return []
    listed = {}
    manifest = out / EXPORT_MANIFEST
    if manifest.is_file() and not manifest.is_symlink():
        with manifest.open(newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            if reader.fieldnames == EXPORT_FIELDS:
                listed = {row["file"]: row["sha256"] for row in reader}
    if not listed:
        shown = ", ".join(present[:5]) + (f" (and {len(present) - 5} more)" if len(present) > 5 else "")
        raise ConfigError(
            f"{out} is not empty and holds no ViroStack {EXPORT_MANIFEST}: {shown}", code="EXP001"
        )
    foreign = [
        name
        for name in present
        if name != EXPORT_MANIFEST and (name not in listed or (out / name).is_symlink())
    ]
    edited = [
        name
        for name in present
        if name in listed and name not in foreign and sha256(out / name) != listed[name]
    ]
    if foreign or edited:
        parts = [f"not in its {EXPORT_MANIFEST}: {', '.join(foreign[:5])}"] if foreign else []
        parts += [f"changed since it was exported: {', '.join(edited[:5])}"] if edited else []
        raise ConfigError(
            f"{out} holds an earlier package with other files; " + "; ".join(parts), code="EXP001"
        )
    return present


def remove_package(out: Path, names: list[str]) -> None:
    """Remove the earlier package's files, then the subfolders that are left empty."""
    for name in names:
        (out / name).unlink()
    for folder in sorted((path for path in out.rglob("*") if path.is_dir()), reverse=True):
        if not any(folder.iterdir()):
            folder.rmdir()


def write_export_manifest(folder: Path) -> Path:
    """``export_manifest.tsv``: every other file of the package with its size and SHA-256."""
    rows = [
        [name, (folder / name).stat().st_size, sha256(folder / name)]
        for name in package_files(folder)
        if name != EXPORT_MANIFEST
    ]
    manifest = folder / EXPORT_MANIFEST
    with manifest.open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(EXPORT_FIELDS)
        writer.writerows(rows)
    return manifest


def write_supplementary(
    run: Path, out: Path, tables: Iterable[str], *, expected_hashes: dict[str, str] | None = None
) -> list[Path]:
    """Copies of ``tables`` (verified_tables) with ``manifest.tsv`` (source path, size, SHA-256).

    The source column is the path relative to the run, also for a reused table of another run."""
    run = Path(run).resolve()
    sources = reused_sources(run)
    try:
        copies = [
            (
                relative,
                delivery_source(table_owner(run, relative, sources), relative),
                out / delivery_name(relative),
            )
            for relative in tables
        ]
        targets = [target for _, _, target in copies]
        if len(set(targets)) != len(targets):
            raise ValueError("Supplementary file names collide after flattening")
        if any(target.is_symlink() for target in (*targets, out / "manifest.tsv")):
            raise ValueError("Supplementary destination contains a symbolic link")
    except ValueError as exc:
        raise ConfigError(str(exc), code="EXP002") from exc
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for relative, source, target in copies:
        shutil.copyfile(source, target)
        checksum = sha256(target)
        if expected_hashes is not None and checksum != expected_hashes[relative]:
            raise ConfigError(
                f"{relative}: copied data differs from its completed-product receipt", code="EXP002"
            )
        shown = os.path.relpath(source, run) if not source.is_relative_to(run) else relative
        rows.append([target.name, shown, target.stat().st_size, checksum])
    manifest = out / "manifest.tsv"
    with manifest.open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["file", "source", "bytes", "sha256"])
        writer.writerows(rows)
    return [manifest, *(out / row[0] for row in rows)]


def write_data_availability(record: dict, path: Path) -> Path:
    identity = record.get("scientific_identity", {})
    samples = sorted(identity.get("samples", {}))
    lines = [
        "# Data availability (stub)",
        "",
        "Fill in the bracketed parts; nothing here has been deposited.",
        "",
        f"Raw sequencing reads of the {len(samples)} samples ({', '.join(samples) or 'none recorded'}) are "
        "available from [archive] under [accessions].",
        "The vOTU representative sequences "
        f"(`{route_for_method('catalog')['relative_file']}`) are available from "
        "[archive] under [accession].",
        "The workflow code is available at [repository URL], release [tag], archived at [DOI]; this run used "
        f"run identity `{record.get('identity', '?')[:12]}`.",
        "Database versions and receipts are listed in `databases.tsv`; software versions in "
        "`methods/software.tsv`.",
        "",
    ]
    path.write_text("\n".join(lines))
    return path


def write_export(run: Path, out: Path, repo: Path) -> list[Path]:
    run = Path(run).resolve()
    data = load_run(run)
    record = data["record"]
    frozen_release = verified_recorded_release(data)
    tables = verified_tables(run, frozen_release or repo)
    out = Path(out)
    replaced = earlier_package(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{out.name}.", dir=out.parent))
    try:
        write_methods(run, staging / "methods", repo, data=data, frozen_release=frozen_release)
        write_databases(record.get("scientific_identity", {}), staging / "databases.tsv")
        write_audit(run, staging / "audit", repo)
        write_supplementary(run, staging / "supplementary", tables, expected_hashes=tables)
        write_data_availability(record, staging / "data-availability.md")
        write_export_manifest(staging)
        if replaced:
            remove_package(out, replaced)
        written = []
        for name in package_files(staging):
            target = out / name
            target.parent.mkdir(parents=True, exist_ok=True)
            (staging / name).replace(target)
            written.append(target)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return written
