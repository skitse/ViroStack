"""Module product declarations and validation of catalog-bound vOTU feature tables."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import re
from collections.abc import Collection
from pathlib import Path, PurePosixPath
from typing import NamedTuple
from lib.states import COMPLETED, EMPTY_CANDIDATES, FILTERED_ALL, NO_HITS, public_state
from lib.content_hash import file_sha256

from lib.legacy_routing import legacy_routes

FEATURE_TYPE = "votu_features@1"
NAME = re.compile(r"[a-z][a-z0-9_]*\Z")
INTEGER = re.compile(r"[+-]?[0-9]+\Z")
NUMBER = re.compile(r"[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?\Z")
UNAVAILABLE = {NO_HITS, FILTERED_ALL, EMPTY_CANDIDATES}
PRODUCT_TYPES = frozenset(
    {
        "sequence_identity@1",
        "votu_catalog@1",
        "abundance_set@1",
        FEATURE_TYPE,
        "gene_annotations@1",
        "proteins@1",
        "host_links@1",
        "sample_features@1",
        "mag_set@1",
        "mag_features@1",
        "status@1",
    }
)
LEGACY_INPUT_PRODUCTS = frozenset(legacy_routes(Path(__file__).resolve().parents[3])[0])
INPUT_PRODUCTS = PRODUCT_TYPES | LEGACY_INPUT_PRODUCTS
FIELD_TYPES = {"string", "integer", "number", "boolean"}
REQUIRED_METADATA = {"type", "unit"}
OPTIONAL_METADATA = {"description", "compatibility_name"}


def name_ok(name: object) -> bool:
    return isinstance(name, str) and bool(NAME.fullmatch(name)) and "__" not in name


def field_specs(fields: object) -> dict[str, dict]:
    if not isinstance(fields, dict) or not fields:
        raise ValueError("A feature product requires a nonempty fields map")
    compatibility_names = set()
    for column, definition in fields.items():
        if (
            not name_ok(column)
            or column == "votu"
            or column.endswith("_state")
            or not isinstance(definition, dict)
            or not REQUIRED_METADATA <= set(definition) <= REQUIRED_METADATA | OPTIONAL_METADATA
            or not isinstance(definition["type"], str)
            or definition["type"] not in FIELD_TYPES
            or not isinstance(definition["unit"], str)
            or not definition["unit"].strip()
        ):
            raise ValueError(f"Invalid feature field {column!r}; declare a type and a unit")
        for key in sorted(OPTIONAL_METADATA & definition.keys()):
            value = definition[key]
            if not isinstance(value, str) or not value.strip() or not value.isprintable():
                raise ValueError(f"Feature field {column!r}: {key} must be nonempty printable text")
        if "compatibility_name" in definition:
            alias = definition["compatibility_name"]
            if alias == "votu" or alias != alias.strip() or alias in compatibility_names:
                raise ValueError(
                    f"Feature field {column!r}: invalid or duplicate compatibility_name {alias!r}"
                )
            compatibility_names.add(alias)
    return fields


def retained_feature_fields(fixed: dict[str, dict], receipt: dict) -> dict[str, dict]:
    """Extend a declaration with exact new fields from its bound receipt."""
    extra = receipt.get("retained_feature_columns", {})
    if not isinstance(extra, dict) or set(extra) & set(fixed):
        raise ValueError("Retained feature fields must be distinct additions to the declaration")
    return field_specs({**fixed, **extra})


def stable_path(value: object, *, relative: bool = False) -> str:
    if not isinstance(value, str) or not value.strip() or any(c in value for c in "\\\x00\n\r"):
        raise ValueError("Feature product needs a nonempty file path")
    path = PurePosixPath(value)
    if relative and (path.is_absolute() or ".." in path.parts or path == PurePosixPath(".")):
        raise ValueError(f"Feature output must stay under its module result directory: {value}")
    return str(path)


def feature_spec(value: object, *, native: bool = False) -> dict:
    if not isinstance(value, dict) or set(value) != {"type", "table", "status", "fields"}:
        raise ValueError("Feature product requires type, table, status, and fields")
    if value["type"] != FEATURE_TYPE:
        raise ValueError(f"Unknown feature product type {value['type']!r}; expected {FEATURE_TYPE}")
    table, status = (stable_path(value[key], relative=native) for key in ("table", "status"))
    if table == status:
        raise ValueError("Feature table and status must be distinct files")
    return {"type": FEATURE_TYPE, "table": table, "status": status, "fields": field_specs(value["fields"])}


def product_spec(value: object) -> dict:
    """One ``provides`` entry, checked: type, files by role (or feature table) and routing options."""
    if not isinstance(value, dict) or not isinstance(kind := value.get("type"), str):
        raise ValueError("Product declaration needs a versioned type")
    if kind not in PRODUCT_TYPES:
        raise ValueError(f"Unknown product declaration type {kind!r}")
    options = {key: value[key] for key in ("preferred", "when") if key in value}
    if "preferred" in options and type(options["preferred"]) is not bool:
        raise ValueError("Product preferred must be boolean")
    if "when" in options:
        _check_condition(options["when"])
    value = {key: item for key, item in value.items() if key not in options}
    if kind == FEATURE_TYPE:
        return {**feature_spec(value, native=True), **options}
    files = value.get("files")
    if set(value) != {"type", "files"} or not isinstance(files, dict) or not files:
        raise ValueError(f"{kind} declaration requires a nonempty files map")
    if any(not name_ok(role) for role in files):
        raise ValueError(f"Invalid file role in {kind} declaration")
    files = {role: stable_path(path, relative=True) for role, path in files.items()}
    if len(set(files.values())) != len(files):
        raise ValueError(f"{kind} declaration must use distinct files for each role")
    return {"type": kind, "files": files, **options}


def _check_condition(clause: object) -> None:
    """``when``: a dotted setting path and the value it must equal or contain."""
    if not isinstance(clause, dict) or set(clause) not in ({"setting", "equals"}, {"setting", "contains"}):
        raise ValueError("Product condition needs setting and exactly one of equals or contains")
    setting = clause["setting"]
    if not isinstance(setting, str) or not all(name_ok(part) for part in setting.split(".")):
        raise ValueError("Product condition setting must be a dotted settings path")


def declared_products(module: dict, *, include_unrouted: bool = False) -> dict[str, dict]:
    """Check all declarations. Existing consumers receive only routable feature tables."""
    products = module.get("provides", {})
    if not isinstance(products, dict) or any(not name_ok(name) for name in products):
        raise ValueError("module.yaml provides must map single-underscore identifiers to products")
    checked = {name: product_spec(value) for name, value in products.items()}
    if include_unrouted:
        return checked
    return {
        name: {key: item for key, item in spec.items() if key not in {"when", "preferred"}}
        for name, spec in checked.items()
        if spec["type"] == FEATURE_TYPE
    }


def input_kind(kind: object) -> str:
    if not isinstance(kind, str) or kind not in INPUT_PRODUCTS:
        raise ValueError(f"Unknown required product type {kind!r}; expected one of {sorted(INPUT_PRODUCTS)}")
    return kind


def requirement_spec(value: object) -> tuple[str | dict, tuple[str, ...]]:
    if isinstance(value, str):
        kind = input_kind(value)
        return kind, ("type", kind)
    if isinstance(value, dict) and set(value) == {"optional"}:
        kind = input_kind(value["optional"])
        return {"optional": kind}, ("type", kind)
    if isinstance(value, dict) and set(value) == {"one_of"}:
        choices = value["one_of"]
        if not isinstance(choices, list) or len(choices) < 2:
            raise ValueError("module.yaml requires one_of needs at least two product types")
        kinds = [input_kind(kind) for kind in choices]
        if len(set(kinds)) != len(kinds):
            raise ValueError("module.yaml requires one_of cannot repeat a product type")
        return {"one_of": kinds}, ("one_of", *sorted(kinds))
    raise ValueError("module.yaml requires entries must be a product type, optional or one_of")


def declared_requirements(module: dict, *, include_unrouted: bool = False) -> list[str | dict]:
    """Check all requirements and keep legacy runtime binding separate from declarations."""
    requirements = module.get("requires", [])
    if not isinstance(requirements, list):
        raise ValueError("module.yaml requires must be a list")
    checked = []
    seen = set()
    for value in requirements:
        spec, identity = requirement_spec(value)
        if identity in seen:
            raise ValueError(f"module.yaml requires repeats {value!r}")
        seen.add(identity)
        if include_unrouted or (isinstance(spec, str) and spec in LEGACY_INPUT_PRODUCTS):
            checked.append(spec)
    return checked


def external_product(manifest_path: str | Path) -> tuple[str, dict]:
    manifest = Path(manifest_path)
    document = json.loads(manifest.read_text(encoding="utf-8"))
    if (
        not isinstance(document, dict)
        or set(document) != {"schema_version", "name", "product"}
        or (type(document["schema_version"]) is not int or document["schema_version"] != 1)
        or not name_ok(document["name"])
    ):
        raise ValueError(f"{manifest}: invalid versioned feature import")
    spec = feature_spec(document["product"])
    for key in ("table", "status"):
        spec[key] = str((manifest.parent / spec[key]).resolve())
    return "import." + document["name"], spec


def valid_cell(value: str, kind: str) -> bool:
    if value in {"", "NA"}:
        return True
    if any(char in value for char in "\t\n\r\x00"):
        return False
    if kind == "string":
        return True
    if kind == "integer":
        return bool(INTEGER.fullmatch(value))
    if kind == "boolean":
        return value in {"true", "false"}
    return bool(NUMBER.fullmatch(value)) and math.isfinite(float(value))


class FeatureSource(NamedTuple):
    """One feature table bound to the catalog by its receipt."""

    name: str
    spec: dict
    fields: dict[str, dict]  # declared and retained columns
    state: str
    data: bytes

    @property
    def columns(self) -> dict[str, str]:
        """Field -> its column in the joined table, ``MODULE__PRODUCT__FIELD``."""
        return {field: "__".join((*self.name.split("."), field)) for field in self.fields}


def load_features(
    specifications: dict,
    catalog: str | Path,
    ids: Collection[str],
    source_names: Collection[str] = (),
    *,
    results: Path | None = None,
) -> tuple[dict[str, dict[str, str]], list[dict], list[dict]]:
    """Validate and join feature sources without making unavailable rows numeric zeros."""
    if not isinstance(specifications, dict):
        raise ValueError("Feature sources must be keyed by qualified product name")
    records: dict[str, dict[str, str]] = {}
    columns: list[dict] = []
    sources: list[dict] = []
    if not specifications:
        return records, columns, sources
    catalog_digest = file_sha256(catalog)
    for name, value in specifications.items():
        pieces = name.split(".")
        if len(pieces) != 2 or any(not name_ok(part) for part in pieces) or name in source_names:
            raise ValueError(f"Invalid or conflicting feature source {name!r}")
        source = _read_source(name, feature_spec(value), catalog_digest, ids)
        for votu, cells in _feature_rows(source, ids).items():
            records.setdefault(votu, {}).update(cells)
        names = source.columns
        columns.extend(
            {"source": name, "column": names[field], **metadata} for field, metadata in source.fields.items()
        )
        sources.append(
            {
                "source": name,
                "state": source.state,
                "path": source.spec["table"],
                "origin": "this_run" if _made_here(source, results) else "imported",
            }
        )
    return records, columns, sources


def _read_source(name: str, spec: dict, catalog_digest: str, ids: Collection[str]) -> FeatureSource:
    """Read a feature table and check it against its receipt, the catalog and its state."""
    receipt = json.loads(Path(spec["status"]).read_text(encoding="utf-8"))
    data = Path(spec["table"]).read_bytes()
    if (
        not isinstance(receipt, dict)
        or type(receipt.get("output_schema_version")) is not int
        or receipt["output_schema_version"] != 1
        or receipt.get("catalog_sha256") != catalog_digest
        or receipt.get("table_sha256") != hashlib.sha256(data).hexdigest()
    ):
        raise ValueError(f"{name}: feature table or catalog does not match its status SHA-256")
    word = receipt.get("state")
    if not isinstance(word, str):
        raise ValueError(f"{name}: missing or invalid feature state")
    state = public_state(word)
    if state not in {COMPLETED, *UNAVAILABLE} or (state == EMPTY_CANDIDATES) != (not ids):
        raise ValueError(f"{name}: feature state {state} disagrees with the catalog")
    return FeatureSource(name, spec, retained_feature_fields(spec["fields"], receipt), state, data)


def _feature_rows(source: FeatureSource, ids: Collection[str]) -> dict[str, dict[str, str]]:
    """The table's checked cells by vOTU and joined column name."""
    path, fields, names = source.spec["table"], source.fields, source.columns
    text = io.StringIO(source.data.decode("utf-8-sig"), newline="")
    reader = csv.DictReader(text, delimiter="\t", strict=True)
    header = reader.fieldnames or []
    if len(header) != len(set(header)) or set(header) != {"votu", *fields}:
        raise ValueError(f"{path}: expected exactly votu and the declared feature columns")
    rows: dict[str, dict[str, str]] = {}
    for row in reader:
        if None in row or None in row.values() or row["votu"] not in ids or row["votu"] in rows:
            raise ValueError(f"{path}:{reader.line_num}: unknown, duplicate or malformed vOTU row")
        for field, spec in fields.items():
            if not valid_cell(row[field], spec["type"]):
                raise ValueError(f"{path}:{reader.line_num}: invalid {spec['type']} in {field}")
        rows[row["votu"]] = {names[field]: row[field] for field in fields}
    if bool(rows) != (source.state == COMPLETED):
        raise ValueError(f"{source.name}: feature state {source.state} disagrees with table rows")
    return rows


def _made_here(source: FeatureSource, results: Path | None) -> bool:
    """Both files are in the producing module's directory of this run's results."""
    owner = source.name.split(".")[0]
    if results is None or owner == "import":
        return False
    home = (results / owner).resolve()
    return all(Path(source.spec[key]).resolve().is_relative_to(home) for key in ("table", "status"))
