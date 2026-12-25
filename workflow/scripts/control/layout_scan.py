"""What an earlier run offers for one stage of its layout, checked before anything is imported.

Reads the completion marker (IMP001), the per-sample files (IMP002) and the run-level tables (IMP003) where
they are; writes nothing.
"""

from __future__ import annotations

import csv
import glob
import hashlib
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from control.config import ConfigError, imported_membership_error
from control.identity import file_hash
from control.import_products import CATALOG_ROLE, CLUSTER_ROLE, MEMBER_ROLE, ROLE_DECLARATIONS, RUN_ROLES
from control.layout_file import COLUMNS, Condition, Layout, SampleProduct, Stage
from lib.fasta import read_fasta

SAMPLE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")  # control.config: samples-table ids
SHOWN = 8


@dataclass
class Found:
    """What a checked run offers: samples in order and every file the import uses."""

    layout: Layout
    run: Path
    stage: Stage
    marker: dict[str, Any]
    samples: list[str]
    rows: dict[str, dict[str, str]]
    files: list[dict[str, Any]] = field(default_factory=list)
    products: dict[str, Any] | None = None
    fallback: dict[str, list[str]] = field(default_factory=dict)
    without_sequences: dict[str, list[str]] = field(default_factory=dict)


def _some(items: list[str]) -> str:
    more = f"\n  ... and {len(items) - SHOWN} more" if len(items) > SHOWN else ""
    return "\n  " + "\n  ".join(items[:SHOWN]) + more


def _usable(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def _problem(path: Path) -> str:
    return f"empty: {path}" if path.is_file() else f"missing: {path}"


def file_record(role: str, path: Path, sample: str | None = None, digest: bool = False, **extra: Any) -> dict:
    stat = path.stat()
    entry: dict[str, Any] = {"role": role}
    if sample:
        entry["sample"] = sample
    entry["path"] = str(path)
    if path.resolve() != path:
        entry["resolved"] = str(path.resolve())
    entry["bytes"] = stat.st_size
    entry["mtime"] = datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat()
    if digest:
        entry["sha256"] = file_hash(path)
    entry.update(extra)
    return entry


def _table(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        return list(reader.fieldnames or []), list(reader)


def stage_marker(layout: Layout, run: Path, stage: Stage) -> tuple[Path, dict[str, str]]:
    """The stage's completion marker, or that of a stage listed in also_finished_by (IMP001)."""
    names = [stage.name, *stage.also_finished_by]
    for name in names:
        marker = layout.stages[name].marker
        path = run / marker.path
        if not path.is_file():
            continue
        _, rows = _table(path)
        if marker.row:
            column, value = marker.row
            row = next((r for r in rows if r.get(column) == value), None)
            wanted = f"a row with {column} {value}"
        else:
            row = rows[0] if rows else None
            wanted = "a row"
        status = (row or {}).get(marker.status_column)
        if row is None or status != marker.pass_value:
            found = "no such row" if row is None else f"{marker.status_column} {status!r}"
            raise ConfigError(
                f"{path} does not record {wanted} with {marker.status_column} {marker.pass_value} "
                f"(found: {found})",
                code="IMP001",
            )
        return path, row
    wanted = " or ".join(str(run / layout.stages[name].marker.path) for name in names)
    finished = [
        other.name
        for other in layout.stages.values()
        if other.name not in names and (run / other.marker.path).is_file()
    ]
    hint = ""
    if finished:
        hint = f"; the marker of {', '.join(finished)} exists, so `--from-stage {finished[0]}` would work"
    raise ConfigError(f"{stage.title} of {layout.name} is not finished: no {wanted}{hint}", code="IMP001")


def sample_folders(layout: Layout, run: Path) -> list[str]:
    """Sample names (folder names) in sorted order; IMP001 without any, IMP003 for unusable names."""
    paths = sorted(
        Path(p) for p in glob.glob(f"{glob.escape(str(run))}/{layout.folders}") if Path(p).is_dir()
    )
    names = [path.name for path in paths]
    if not names:
        raise ConfigError(
            f"no sample folders match {layout.folders} in {run}: not a run of {layout.name}, or the "
            "layout's samples.folders is wrong",
            code="IMP001",
        )
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        raise ConfigError(f"two sample folders share a name: {', '.join(repeated)}", code="IMP003")
    unsafe = [n for n in names if not SAMPLE_ID.fullmatch(n)]
    unsafe += [n for n in names if layout.name_pattern and not layout.name_pattern.fullmatch(n)]
    if unsafe:
        raise ConfigError(
            "sample folders whose names ViroStack cannot use as sample ids: "
            + ", ".join(dict.fromkeys(unsafe)),
            code="IMP003",
        )
    return sorted(names)


def _condition(table: Path, when: Condition) -> tuple[bool, str]:
    """(whether the fallback may stand in, the recorded value or '' when none is recorded)."""
    value = ""
    if table.is_file():
        _, rows = _table(table)
        value = (rows[0].get(when.column) or "").strip() if rows else ""
    if not value:
        return when.missing_table == "allowed", ""
    return value in when.values, value


def _with_provenance(
    fasta: Path, table: Path, id_column: str, sample: str, missing: list[str], differing: list[str]
) -> int | None:
    """Number of sequences, or None. An empty FASTA is accepted when the provenance table lists none."""
    if not _usable(table) or not fasta.is_file():
        missing += [_problem(path) for path in (table, fasta) if not _usable(path)]
        return None
    columns, rows = _table(table)
    if id_column not in columns:
        differing.append(f"{table}: no {id_column} column")
        return None
    listed = [row[id_column] for row in rows]
    if any(not name or not name.strip() for name in listed):
        differing.append(f"sample {sample}: blank or missing {id_column} in {table}")
        return None
    if fasta.stat().st_size == 0 and listed:
        missing.append(f"empty: {fasta} (its provenance table lists {len(listed)} sequence ids)")
        return None
    duplicates = sorted(name for name, count in Counter(listed).items() if count > 1)
    if duplicates:
        differing.append(f"sample {sample}: duplicate IDs in {table}: {', '.join(duplicates[:3])}")
        return None
    try:
        seen = _verified_ids(fasta, table, {row[id_column]: row for row in rows})
    except ValueError as exc:
        differing.append(f"sample {sample}: {exc}")
        return None
    if seen != set(listed):
        odd = sorted(seen ^ set(listed))[:3]
        differing.append(
            f"sample {sample}: {fasta.name} has {len(seen)} sequences, {table.name} lists "
            f"{len(listed)} (differing: {', '.join(odd)})"
        )
        return None
    return len(seen)


def _verified_ids(fasta: Path, table: Path, by_id: dict[str, dict[str, str]]) -> set[str]:
    """The sequence ids of a FASTA file; ValueError for a repeated id, an empty or a changed sequence."""
    seen: set[str] = set()
    for name, sequence in read_fasta(fasta):
        if name in seen:
            raise ValueError(f"duplicate FASTA ID {name} in {fasta.name}")
        if not sequence:
            raise ValueError(f"empty sequence for {name} in {fasta.name}")
        seen.add(name)
        digest = (by_id.get(name, {}).get("sequence_sha256") or "").strip()
        if digest and hashlib.sha256(sequence.upper().encode()).hexdigest() != digest.lower():
            raise ValueError(f"sequence_sha256 disagrees for {name} between {fasta.name} and {table.name}")
    return seen


@dataclass
class Chosen:
    paths: dict[str, Path]
    records: list[dict[str, Any]]
    fallback: bool = False
    sequences: int | None = None


def _choose(run: Path, sample: str, product: SampleProduct, missing: list, differing: list) -> Chosen | None:
    """The files one sample product comes from, checked; None after recording what is wrong."""
    primary = _paths(run, sample, product.columns)
    if product.provenance:
        return _choose_with_provenance(run, sample, product, primary, missing, differing)
    chosen, source, extra = primary, "primary", []
    if product.fallback:
        table = run / product.fallback.when.table.format(sample=sample)
        if table.is_file():
            extra.append(file_record(f"{product.name}_condition", table, sample, digest=True))
    if not all(_usable(path) for path in primary.values()):
        alternative = _fallback_paths(run, sample, product, primary, missing)
        if alternative is None:
            return None
        chosen, source = alternative, "fallback"
    records = [file_record(column, path, sample, source=source) for column, path in chosen.items()]
    return Chosen(chosen, records + extra, fallback=source == "fallback")


def _paths(run: Path, sample: str, columns: dict[str, str]) -> dict[str, Path]:
    return {column: run / template.format(sample=sample) for column, template in columns.items()}


def _choose_with_provenance(
    run: Path,
    sample: str,
    product: SampleProduct,
    paths: dict[str, Path],
    missing: list[str],
    differing: list[str],
) -> Chosen | None:
    ((column, fasta),) = paths.items()
    table = run / product.provenance[0].format(sample=sample)
    count = _with_provenance(fasta, table, product.provenance[1], sample, missing, differing)
    if count is None:
        return None
    records = [
        file_record(column, fasta, sample, sequences=count),
        file_record(f"{column}_provenance", table, sample, digest=True),
    ]
    if product.caller_support:
        paths["viral_candidates_provenance"] = table
    return Chosen(paths, records, sequences=count)


def _fallback_paths(
    run: Path, sample: str, product: SampleProduct, primary: dict[str, Path], missing: list[str]
) -> dict[str, Path] | None:
    """The fallback files when they may stand in for unusable primary ones; None after saying why not."""
    unusable = [path for path in primary.values() if not _usable(path)]
    if product.fallback is None:
        missing += [_problem(path) for path in unusable]
        return None
    when = product.fallback.when
    table = run / when.table.format(sample=sample)
    allowed, value = _condition(table, when)
    if not allowed:
        why = f"{table.name} records {when.column} {value}" if value else f"{table} records no {when.column}"
        missing += [f"{_problem(path)} ({why}, so the fallback cannot stand in)" for path in unusable]
        return None
    alternative = _paths(run, sample, product.fallback.columns)
    if not all(_usable(path) for path in alternative.values()):
        missing += [_problem(path) for path in [*unusable, *alternative.values()] if not _usable(path)]
        return None
    return alternative


def scan(layout: Layout, from_run: Path, stage_name: str) -> Found:
    """Check the run for the stage; raises IMP001-IMP003 and reads nothing more than it needs."""
    run = Path(from_run).expanduser().resolve()
    if not run.is_dir():
        raise ConfigError(f"--from-run: {run} is not a directory", code="IMP001")
    stage = layout.stages[stage_name]
    marker, row = stage_marker(layout, run, stage)
    folders = sample_folders(layout, run)
    count_column = stage.marker.sample_count_column
    recorded = (row.get(count_column) or "").strip() if count_column else ""
    if recorded.isdigit() and int(recorded) != len(folders):
        raise ConfigError(
            f"{marker} records {recorded} samples, {run} has {len(folders)} sample folders "
            f"({layout.folders}): {', '.join(folders)}",
            code="IMP003",
        )
    found = Found(layout, run, stage, {"path": str(marker), **row}, list(folders), {})
    found.files.append(file_record("stage_marker", marker, digest=True))
    missing = [
        _problem(run / layout.run_products[role])
        for role in stage.run_products
        if not _usable(run / layout.run_products[role])
    ]
    differing: list[str] = []
    for sample in folders:
        _scan_sample(found, sample, missing, differing)
    if missing:
        raise ConfigError(
            f"{len(missing)} files of the run are missing or empty (run {run}):{_some(missing)}",
            code="IMP002",
        )
    if differing:
        raise ConfigError(f"sequences do not match their provenance tables:{_some(differing)}", code="IMP003")
    if stage.run_products:
        found.products = _run_tables(layout, run, stage, folders)
        if found.products["samples"]:
            found.samples = list(found.products["samples"])
        for role in stage.run_products:
            path = run / layout.run_products[role]
            digest = ROLE_DECLARATIONS[role].get("checksum", True)
            found.files.append(file_record(role, path, digest=digest))
    return found


def _scan_sample(found: Found, sample: str, missing: list[str], differing: list[str]) -> None:
    """Add one sample's table row and files to ``found`` when every product of the stage is there."""
    row_paths = {column: "" for column in COLUMNS}
    records: list[dict[str, Any]] = []
    complete = True
    for name in found.stage.sample_products:
        chosen = _choose(found.run, sample, found.layout.sample_products[name], missing, differing)
        if chosen is None:
            complete = False
            continue
        row_paths.update({column: str(path) for column, path in chosen.paths.items()})
        records += chosen.records
        if chosen.fallback:
            found.fallback[name] = [*found.fallback.get(name, []), sample]
        if chosen.sequences == 0:
            found.without_sequences[name] = [*found.without_sequences.get(name, []), sample]
    if complete:
        found.rows[sample] = row_paths
        found.files += records


def _run_tables(layout: Layout, run: Path, stage: Stage, folders: list[str]) -> dict[str, Any]:
    """The run-level tables, validated like `init --catalog` and against the sample folders."""
    from control import adopt_products

    paths = {role: run / layout.run_products[role] for role in stage.run_products}
    try:
        # The layout names its member manifest's id column: the membership rules are applied below.
        products = adopt_products.collect(
            SimpleNamespace(
                abundance_dir=None, members_id_column=None, **{role: paths.get(role) for role in RUN_ROLES}
            )
        )
    except ConfigError as exc:
        raise ConfigError(f"the run-level tables of {run} do not agree: {exc}", code="IMP003") from exc
    columns = products["samples"]
    if columns and set(columns) != set(folders):
        odd = sorted(set(columns) ^ set(folders))
        raise ConfigError(
            f"the abundance matrices have sample columns {', '.join(columns)}; {run} has sample folders "
            f"{', '.join(folders)} (differing: {', '.join(odd)})",
            code="IMP003",
        )
    if MEMBER_ROLE in paths:
        _check_members(layout, run, paths[MEMBER_ROLE], paths[CLUSTER_ROLE], folders)
    products["votu_ids"] = adopt_products.catalog_ids(Path(products[CATALOG_ROLE]))
    products["votus"] = len(products["votu_ids"])
    return products


def _check_members(layout: Layout, run: Path, table: Path, clusters: Path, folders: list[str]) -> None:
    """The members manifest names known samples and every cluster member once (IMP003)."""
    id_column, sample_column = layout.members
    members: set[str] = set()
    named: set[str] = set()
    with table.open(newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if not {id_column, sample_column} <= set(reader.fieldnames or []):
            raise ConfigError(f"{table}: needs {id_column} and {sample_column} columns", code="IMP003")
        for row in reader:
            members.add(row[id_column])
            named.add(row[sample_column])
    foreign = sorted(named - set(folders))
    if foreign:
        raise ConfigError(f"{table} names samples without a folder: {', '.join(foreign)}", code="IMP003")
    with clusters.open() as handle:
        listed = [
            m for line in handle if line.strip() for m in line.rstrip("\r\n").split("\t")[-1].split(",")
        ]
    unknown = sorted(set(listed) - members)
    if unknown:
        raise ConfigError(
            f"{clusters}: {len(unknown)} cluster members are not in {table.name}: {', '.join(unknown[:5])}",
            code="IMP003",
        )
    # The rest of the catalog's membership rules: no member twice, one manifest row each (audit V54).
    message = imported_membership_error(table, clusters, id_column)
    if message:
        raise ConfigError(f"the run-level tables of {run} do not agree: {message}", code="IMP003")
