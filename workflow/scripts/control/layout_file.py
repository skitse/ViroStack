"""The layout file of an import (docs/usage/import-layouts.md): read, checked (IMP005) and typed.

Nothing of the earlier run is read here; ``control.layout_scan`` does that with the ``Layout`` this returns.
"""

from __future__ import annotations

import re
import string
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, NoReturn

import yaml

from control.config import MODULES, ConfigError
from control.identity import file_hash
from control.import_products import CATALOG_ROLE, CLUSTER_ROLE, MATRIX_ROLES, MEMBER_ROLE, RUN_ROLES

SCHEMA_VERSION = 1
NAME = re.compile(r"[a-z0-9][a-z0-9-]*")
STAGE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")
COLUMNS = ("read1", "read2", "contigs", "viral_candidates")
FASTA_COLUMNS = ("contigs", "viral_candidates")


@dataclass(frozen=True)
class Condition:
    table: str
    column: str
    values: tuple[str, ...]
    missing_table: str  # "allowed" or "refused"


@dataclass(frozen=True)
class Fallback:
    columns: dict[str, str]
    when: Condition
    reason: str


@dataclass(frozen=True)
class SampleProduct:
    name: str
    columns: dict[str, str]
    fallback: Fallback | None = None
    provenance: tuple[str, str] | None = None  # (table template, id column)
    note: str = ""
    caller_support: bool = False


@dataclass(frozen=True)
class Marker:
    path: str
    row: tuple[str, str] | None
    status_column: str
    pass_value: str
    sample_count_column: str | None


@dataclass(frozen=True)
class Stage:
    name: str
    title: str
    marker: Marker
    also_finished_by: tuple[str, ...]
    sample_products: tuple[str, ...]
    run_products: tuple[str, ...]
    replaces: tuple[str, ...]

    def columns(self, layout: Layout) -> list[str]:
        return [c for name in self.sample_products for c in layout.sample_products[name].columns]


@dataclass(frozen=True)
class Layout:
    path: Path
    sha256: str
    name: str
    description: str
    folders: str
    name_pattern: re.Pattern | None
    sample_products: dict[str, SampleProduct]
    run_products: dict[str, str]
    members: tuple[str, str] | None  # (id column, sample column) of the members table
    stages: dict[str, Stage]

    @property
    def full_name(self) -> str:
        return f"from-{self.name}"


class _Reader:
    """Checks one layout file; every problem is IMP005 naming the file and the key."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def fail(self, where: str, detail: str) -> NoReturn:
        raise ConfigError(f"import layout {self.path}: {where}: {detail}", code="IMP005")

    def mapping(
        self, value: Any, where: str, required: Iterable[str] = (), optional: Iterable[str] = ()
    ) -> dict:
        if not isinstance(value, dict):
            self.fail(where, "must be a mapping")
        unknown = sorted(str(key) for key in set(value) - set(required) - set(optional))
        if unknown:
            allowed = ", ".join([*required, *optional])
            self.fail(where, f"unknown key {', '.join(unknown)} (allowed: {allowed})")
        absent = [key for key in required if key not in value]
        if absent:
            self.fail(where, f"needs {', '.join(absent)}")
        return value

    def text(self, value: Any, where: str) -> str:
        if not isinstance(value, str) or not value.strip():
            self.fail(where, "must be a non-empty text")
        return value

    def names(self, value: Any, where: str) -> tuple[str, ...]:
        if not isinstance(value, list) or not all(isinstance(item, str) and item for item in value):
            self.fail(where, "must be a list of names")
        if len(set(value)) != len(value):
            self.fail(where, "lists a name twice")
        return tuple(value)

    def known(
        self, value: Any, where: str, allowed: Iterable[str], what: str | None = None
    ) -> tuple[str, ...]:
        """A list of names that must all be in ``allowed`` (described by ``what``, else by the key)."""
        listed = self.names(value, where)
        unknown = [item for item in listed if item not in allowed]
        if unknown:
            kind = f"not {what}" if what else f"not in {where.rsplit('.', 1)[-1]}"
            self.fail(where, f"{kind}: {', '.join(unknown)}")
        return listed

    def template(self, value: Any, where: str, per_sample: bool) -> str:
        """A path relative to the run; per-sample templates name {sample}, run-level ones nothing."""
        text = self.text(value, where)
        try:
            fields = [
                (name, spec, conversion) for _, name, spec, conversion in string.Formatter().parse(text)
            ]
        except ValueError as exc:
            self.fail(where, f"bad template {text!r}: {exc}")
        used = [item for item in fields if item[0] is not None]
        if any(item != ("sample", "", None) for item in used):
            self.fail(where, f"bad template {text!r}: the only placeholder is {{sample}}")
        if per_sample and not used:
            self.fail(where, f"bad template {text!r}: a per-sample path must contain {{sample}}")
        if not per_sample and used:
            self.fail(where, f"bad template {text!r}: a run-level path cannot contain {{sample}}")
        pure = PurePosixPath(text)
        if pure.is_absolute() or ".." in pure.parts or "\\" in text or text.startswith("~"):
            self.fail(where, f"bad template {text!r}: give a path relative to the run directory, without ..")
        return text


def load_layout(path: Path) -> Layout:
    """Read and check a layout file (IMP005); nothing in the earlier run is read here."""
    path = Path(path).expanduser().resolve()
    reader = _Reader(path)
    top = reader.mapping(
        _yaml(path),
        "top level",
        ("schema_version", "name", "description", "samples", "stages"),
        ("sample_products", "run_products"),
    )
    if top["schema_version"] != SCHEMA_VERSION:
        reader.fail("schema_version", f"must be {SCHEMA_VERSION}, not {top['schema_version']!r}")
    name = reader.text(top["name"], "name")
    if not NAME.fullmatch(name):
        reader.fail("name", f"{name!r} must be lower-case letters, digits and hyphens (it names files)")
    folders, pattern = _sample_folders(reader, top["samples"])
    named = top.get("sample_products") or {}
    if not isinstance(named, dict):
        reader.fail("sample_products", "must map product names to their columns")
    products = {key: _sample_product(reader, key, value) for key, value in named.items()}
    run_products, members = _run_products(reader, top.get("run_products") or {})
    stages = _stages(reader, top["stages"], products, run_products)
    return Layout(
        path=path,
        sha256=file_hash(path),
        name=name,
        description=reader.text(top["description"], "description").strip(),
        folders=folders,
        name_pattern=pattern,
        sample_products=products,
        run_products=run_products,
        members=members,
        stages=stages,
    )


def _yaml(path: Path) -> Any:
    if not path.is_file():
        raise ConfigError(f"--import-layout: no layout file {path}", code="IMP005")
    try:
        return yaml.safe_load(path.read_text())
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        raise ConfigError(f"import layout {path}: not readable YAML: {exc}", code="IMP005") from exc


def _sample_folders(reader: _Reader, value: Any) -> tuple[str, re.Pattern | None]:
    samples = reader.mapping(value, "samples", ("folders",), ("name_pattern",))
    folders = reader.template(samples["folders"], "samples.folders", per_sample=False)
    if "name_pattern" not in samples:
        return folders, None
    try:
        return folders, re.compile(reader.text(samples["name_pattern"], "samples.name_pattern"))
    except re.error as exc:
        reader.fail("samples.name_pattern", f"not a regular expression: {exc}")


def _stages(reader: _Reader, value: Any, products: dict, run_products: dict) -> dict[str, Stage]:
    if not isinstance(value, dict) or not value:
        reader.fail("stages", "must map at least one stage name to its description")
    stages = {key: _stage(reader, key, item, products, run_products) for key, item in value.items()}
    for stage in stages.values():
        strange = [other for other in stage.also_finished_by if other not in stages or other == stage.name]
        if strange:
            reader.fail(f"stages.{stage.name}.also_finished_by", f"not another stage: {', '.join(strange)}")
    return stages


def _columns(reader: _Reader, value: Any, where: str) -> dict[str, str]:
    columns = reader.mapping(value, where, (), COLUMNS)
    if not columns:
        reader.fail(where, f"names at least one of {', '.join(COLUMNS)}")
    return {key: reader.template(text, f"{where}.{key}", per_sample=True) for key, text in columns.items()}


def _sample_product(reader: _Reader, name: str, value: Any) -> SampleProduct:
    where = f"sample_products.{name}"
    if not isinstance(name, str) or not STAGE_NAME.fullmatch(name):
        reader.fail(where, "a product name is letters, digits, _ and -")
    data = reader.mapping(value, where, ("columns",), ("fallback", "provenance", "note"))
    columns = _columns(reader, data["columns"], f"{where}.columns")
    fallback = _fallback(reader, data["fallback"], where, columns) if "fallback" in data else None
    provenance, caller_support = None, False
    if "provenance" in data:
        if len(columns) != 1 or next(iter(columns)) not in FASTA_COLUMNS or fallback:
            reader.fail(
                f"{where}.provenance",
                "goes with a product of one FASTA column (contigs or viral_candidates) and no fallback",
            )
        provenance, caller_support = _provenance(reader, data["provenance"], where, columns)
    note = reader.text(data["note"], f"{where}.note").strip() if "note" in data else ""
    return SampleProduct(name, columns, fallback, provenance, note, caller_support)


def _fallback(reader: _Reader, value: Any, where: str, columns: dict[str, str]) -> Fallback:
    spec = reader.mapping(value, f"{where}.fallback", ("columns", "when"), ("reason",))
    alternative = _columns(reader, spec["columns"], f"{where}.fallback.columns")
    if set(alternative) != set(columns):
        reader.fail(f"{where}.fallback.columns", f"must name the same columns: {', '.join(columns)}")
    condition = _fallback_condition(reader, spec["when"], f"{where}.fallback.when")
    reason = reader.text(spec["reason"], f"{where}.fallback.reason") if "reason" in spec else ""
    return Fallback(alternative, condition, reason.strip())


def _fallback_condition(reader: _Reader, value: Any, where: str) -> Condition:
    when = reader.mapping(value, where, ("table", "column", "values"), ("missing_table",))
    values = when["values"]
    if not isinstance(values, list) or not values or not all(isinstance(v, str) and v for v in values):
        reader.fail(f"{where}.values", "must be a non-empty list of texts")
    missing = when.get("missing_table", "refused")
    if missing not in ("allowed", "refused"):
        reader.fail(f"{where}.missing_table", f"allowed or refused, not {missing!r}")
    return Condition(
        reader.template(when["table"], f"{where}.table", per_sample=True),
        reader.text(when["column"], f"{where}.column"),
        tuple(values),
        missing,
    )


def _provenance(
    reader: _Reader, value: Any, where: str, columns: dict[str, str]
) -> tuple[tuple[str, str], bool]:
    """((table template, id column), whether the table also records caller support)."""
    spec = reader.mapping(value, f"{where}.provenance", ("table", "id_column"), ("caller_support",))
    caller_support = spec.get("caller_support", False)
    if type(caller_support) is not bool or (
        caller_support and ("viral_candidates" not in columns or spec["id_column"] != "candidate_id")
    ):
        reader.fail(
            f"{where}.provenance.caller_support",
            "must be a boolean; true requires viral_candidates with id_column candidate_id",
        )
    table = reader.template(spec["table"], f"{where}.provenance.table", per_sample=True)
    return (table, reader.text(spec["id_column"], f"{where}.provenance.id_column")), caller_support


def _run_products(reader: _Reader, value: Any) -> tuple[dict[str, str], tuple[str, str] | None]:
    data = reader.mapping(value, "run_products", (), RUN_ROLES)
    paths: dict[str, str] = {}
    members = None
    for role, spec in data.items():
        where = f"run_products.{role}"
        if role == MEMBER_ROLE:
            spec = reader.mapping(spec, where, ("path", "id_column", "sample_column"))
            members = (
                reader.text(spec["id_column"], f"{where}.id_column"),
                reader.text(spec["sample_column"], f"{where}.sample_column"),
            )
            spec = spec["path"]
        paths[role] = reader.template(spec, where, per_sample=False)
    return paths, members


def _stage(reader: _Reader, name: Any, value: Any, products: dict, run_products: dict) -> Stage:
    where = f"stages.{name}"
    if not isinstance(name, str) or not STAGE_NAME.fullmatch(name):
        reader.fail(where, "a stage name is letters, digits, _ and -")
    data = reader.mapping(
        value,
        where,
        ("marker", "replaces"),
        ("title", "also_finished_by", "sample_products", "run_products"),
    )
    marker = _marker(reader, data["marker"], f"{where}.marker")
    sample = reader.known(data.get("sample_products", []), f"{where}.sample_products", products)
    columns = [c for item in sample for c in products[item].columns]
    if len(set(columns)) != len(columns):
        reader.fail(f"{where}.sample_products", "two products fill the same samples.tsv column")
    roles = reader.known(data.get("run_products", []), f"{where}.run_products", run_products)
    _check_roles(reader, f"{where}.run_products", set(roles))
    if not sample and not roles:
        reader.fail(where, "imports nothing: list sample_products or run_products")
    replaces = reader.known(data["replaces"], f"{where}.replaces", MODULES, "ViroStack modules")
    title = reader.text(data["title"], f"{where}.title").strip() if "title" in data else name
    also = reader.names(data.get("also_finished_by", []), f"{where}.also_finished_by")
    return Stage(name, title, marker, also, sample, roles, replaces)


def _marker(reader: _Reader, value: Any, where: str) -> Marker:
    spec = reader.mapping(
        value, where, ("path", "status_column", "pass_value"), ("row", "sample_count_column")
    )
    row = None
    if "row" in spec:
        selected = reader.mapping(spec["row"], f"{where}.row", ("column", "value"))
        row = (
            reader.text(selected["column"], f"{where}.row.column"),
            reader.text(selected["value"], f"{where}.row.value"),
        )
    count = spec.get("sample_count_column")
    return Marker(
        reader.template(spec["path"], f"{where}.path", per_sample=False),
        row,
        reader.text(spec["status_column"], f"{where}.status_column"),
        reader.text(spec["pass_value"], f"{where}.pass_value"),
        reader.text(count, f"{where}.sample_count_column") if count is not None else None,
    )


def _check_roles(reader: _Reader, where: str, roles: set[str]) -> None:
    """The combinations `init --catalog` accepts (control.adopt_products.collect)."""
    if not roles:
        return
    if CATALOG_ROLE not in roles:
        reader.fail(where, "run products need the catalog: tables are checked against its sequence ids")
    matrices = roles & set(MATRIX_ROLES)
    if matrices and matrices != set(MATRIX_ROLES):
        reader.fail(where, f"the abundance matrices come all four or none ({', '.join(MATRIX_ROLES)})")
    if (MEMBER_ROLE in roles) != (CLUSTER_ROLE in roles):
        reader.fail(where, "members and clusters come together or not at all")
    if CLUSTER_ROLE in roles and not matrices:
        reader.fail(where, "members and clusters come with the four abundance matrices")
