"""Read and validate versioned product files without changing their bytes."""

from __future__ import annotations

import csv
import json
import math
import re
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple, NoReturn

from lib.content_hash import file_sha256

if TYPE_CHECKING:
    # Label, file, problem or None, files of the product, its origin and its declared digests.
    Checked = tuple[str, Path, str | None, tuple[Path, ...], str | None, dict]

INTEGER = re.compile(r"[+-]?[0-9]+\Z")
# A decimal TSV number: ASCII digits only, no underscores, spaces or words such as nan and inf.
NUMBER = re.compile(r"[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?\Z")
FIELD_TYPES = ("string", "integer", "number", "boolean", "object", "string_list")
SCHEMA_NAME = re.compile(r"[a-z][a-z0-9_]*@[1-9][0-9]*\Z")


def read_json(path: str | Path) -> Any:
    def distinct(items: list[tuple[str, Any]]) -> dict:
        result = dict(items)
        if len(result) != len(items):
            raise ValueError(f"{path}: duplicate JSON key")
        return result

    return json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=distinct)


def schema_registry(directory: str | Path) -> dict[str, dict]:
    schemas = {}
    for path in sorted(Path(directory).glob("*.json")):
        schema = read_json(path)
        if not isinstance(schema, dict):
            raise ValueError(f"{path}: expected a schema object")
        kind = schema.get("kind")
        if not isinstance(kind, str) or not SCHEMA_NAME.fullmatch(kind):
            raise ValueError(f"{path}: invalid versioned product kind")
        if type(schema.get("schema_version")) is not int or schema["schema_version"] != 1:
            raise ValueError(f"{path}: unsupported schema format version")
        if kind in schemas:
            raise ValueError(f"{path}: duplicate schema for {kind}")
        schemas[kind] = schema
    if not schemas:
        raise ValueError(f"No product schemas found in {directory}")
    return schemas


def inside(root: Path, name: object) -> Path:
    if not isinstance(name, str) or not name:
        raise ValueError("Product path must be a nonempty string")
    relative = Path(name)
    path = (root / relative).resolve()
    if relative.is_absolute() or ".." in relative.parts or not path.is_relative_to(root.resolve()):
        raise ValueError(f"Product file leaves its directory: {name}")
    return path


def row_error(path: Path, label: str, detail: str) -> NoReturn:
    raise ValueError(f"{path}: {label}: {detail}")


def _typed(value: Any, spec: dict, *, text: bool) -> tuple[Any, bool]:
    """``value`` as the declared type (parsed when ``text``) and whether it is one."""
    kind = spec["type"]
    if kind == "string":
        return value, isinstance(value, str) and not any(letter in value for letter in "\t\n\r\x00")
    if kind == "integer":
        value = int(value) if text and INTEGER.fullmatch(value) else value
        return value, type(value) is int
    if kind == "number":
        value = float(value) if text and NUMBER.fullmatch(value) else value
        return value, type(value) in (int, float) and math.isfinite(value)
    if kind == "boolean":
        value = value == "true" if text and value in {"true", "false"} else value
        return value, type(value) is bool
    if kind == "object":
        return value, isinstance(value, dict)
    value = value.split(spec.get("delimiter", ";")) if text else value
    return value, isinstance(value, list) and all(isinstance(item, str) and item.strip() for item in value)


def cell(value: Any, spec: dict, path: Path, label: str, *, text: bool) -> Any:
    """One value checked against its field declaration; ``text`` marks a table cell to be parsed."""
    if value is None or (text and value in spec.get("null_values", ["", "NA"])):
        if not spec.get("nullable", False):
            row_error(path, label, "null value")
        return None
    kind = spec["type"]
    if kind not in FIELD_TYPES:
        row_error(path, label, f"unsupported field type {kind}")
    value, valid = _typed(value, spec, text=text)
    if not valid:
        row_error(path, label, f"invalid {kind} value {value!r}")
    _check_limits(value, spec, path, label)
    return value


def _check_limits(value: Any, spec: dict, path: Path, label: str) -> None:
    if "enum" in spec and value not in spec["enum"]:
        row_error(path, label, f"value {value!r} is outside the declared vocabulary")
    if "pattern" in spec and not re.fullmatch(spec["pattern"], value):
        row_error(path, label, "value does not match the declared pattern")
    if spec.get("integral") and value % 1:
        row_error(path, label, "value must be an integral number")
    if "minimum" in spec and value < spec["minimum"]:
        row_error(path, label, f"value is below {spec['minimum']}")
    if "maximum" in spec and value > spec["maximum"]:
        row_error(path, label, f"value is above {spec['maximum']}")


def read_fields(value: object, fields: list[dict], path: Path, *, allow_extra: bool = False) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"{path}: expected a JSON object")
    unknown = set(value) - {spec["name"] for spec in fields}
    if unknown and not allow_extra:
        raise ValueError(f"{path}: unexpected fields {sorted(unknown)}")
    checked = {}
    for spec in fields:
        key = spec["name"]
        if key not in value:
            if spec.get("required", True):
                row_error(path, key, "missing field")
            continue
        checked[key] = cell(value[key], spec, path, key, text=False)
    return checked


def key_set(rows: list[dict], fields: list[str], path: Path) -> set[tuple]:
    keys = set()
    for row in rows:
        key = tuple(row.get(name) for name in fields)
        if any(value is None for value in key):
            row_error(path, "primary key", f"null in {key!r}")
        if key in keys:
            row_error(path, "primary key", f"duplicate value {key!r}")
        keys.add(key)
    return keys


def read_table(
    path: Path, spec: dict, *, columns: list[dict] | None = None, axis: list[str] | None = None
) -> list[dict]:
    """Rows of a declared table, every value checked; ``axis`` is the expected matrix column order."""
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        header = reader.fieldnames or []
        if not header or len(header) != len(set(header)) or not all(header):
            raise ValueError(f"{path}: empty or duplicate table columns")
        if spec["format"] == "matrix":
            bound, primary = _matrix_columns(path, spec, header, axis)
        else:
            bound, primary = _table_columns(path, spec, header, columns)
        rows = []
        for line, row in enumerate(reader, start=2):
            if None in row or any(value is None for value in row.values()):
                row_error(path, f"row {line}", "row length differs from the header")
            rows.append(
                {
                    name: cell(value, bound[name], path, f"row {line} field {name}", text=True)
                    if name in bound
                    else value
                    for name, value in row.items()
                }
            )
        if primary:
            key_set(rows, primary, path)
        validate_row_relations(rows, spec, path)
        return rows


def _matrix_columns(
    path: Path, spec: dict, header: list[str], axis: list[str] | None
) -> tuple[dict[str, dict], list[str]]:
    """Field declaration by column and the primary key of a matrix: a row label and equal value columns."""
    row_id, labels = spec["row_id"], header[1:]
    if header[0] != row_id or not labels or (axis is not None and labels != axis):
        raise ValueError(f"{path}: matrix axis differs from the declaration")
    value_spec = {
        key: spec[key] for key in ("type", "nullable", "minimum", "maximum", "integral") if key in spec
    }
    return {row_id: {"type": "string"}, **{name: value_spec for name in labels}}, [row_id]


def _table_columns(
    path: Path, spec: dict, header: list[str], columns: list[dict] | None
) -> tuple[dict[str, dict], list[str]]:
    """Field declaration by column and the primary key of a table; ``columns`` are the producer's own."""
    declared = [*spec["columns"], *(columns or [])]
    bound = {field["name"]: field for field in declared}
    if len(bound) != len(declared):
        raise ValueError(f"{path}: duplicate declared table field")
    expected = [field["name"] for field in declared if field.get("required", True) or field["name"] in header]
    if [name for name in header if name in bound] != expected:
        raise ValueError(f"{path}: missing or out-of-order required table columns")
    undeclared = set(header) - set(bound)
    if undeclared and not spec.get("allow_extra_columns", False):
        raise ValueError(f"{path}: unexpected table columns {sorted(undeclared)}")
    primary = spec.get("primary_key", [])
    if (columns is not None or spec.get("producer_fields")) and undeclared:
        raise ValueError(f"{path}: every producer column must be declared")
    return bound, primary


def validate_row_relations(rows: list[dict], spec: dict, path: Path) -> None:
    for row in rows:
        for fields in spec.get("paired_fields", []):
            present = sum(row.get(field) is not None for field in fields)
            if present not in {0, len(fields)}:
                row_error(path, "related fields", f"{', '.join(fields)} must be present together")
        for first, second in spec.get("ordered_fields", []):
            if row.get(first) is not None and row.get(second) is not None and row[first] > row[second]:
                row_error(path, "related fields", f"{first} must be at or before {second}")


def read_bundle(path: Path, schema: dict) -> tuple[dict[str, list[dict]], tuple[Path, ...]]:
    """Tables by role and every file of a bundle: a JSON document naming member files and their digests."""
    fields, targets = _bundle_members(path, schema)
    axis = fields.get(schema.get("column_axis_field"))
    hashes = fields.get(schema.get("digest_field"))
    tables = {}
    expected_rows = None
    for name, spec in schema["members"].items():
        target = targets[name]
        if hashes is not None and file_sha256(target) != hashes[name]:
            raise ValueError(f"{path}: bundle file digest differs for {name}")
        if spec["format"] == "bytes":
            if not target.is_file() or file_sha256(target) != fields[spec["digest_field"]]:
                raise ValueError(f"{path}: bound file digest differs for {name}")
            continue
        tables[name] = read_table(target, spec, axis=axis)
        if schema.get("shared_row_axis"):
            rows = [item[spec["row_id"]] for item in tables[name]]
            if expected_rows is not None and rows != expected_rows:
                raise ValueError(f"{path}: inconsistent row axis for {name}")
            expected_rows = rows
    return tables, tuple(targets.values())


def _bundle_members(path: Path, schema: dict) -> tuple[dict, dict[str, Path]]:
    """The checked metadata of a bundle and the distinct file of each declared role."""
    bundle = read_json(path)
    if not isinstance(bundle, dict) or set(bundle) != {"metadata", "files"}:
        raise ValueError(f"{path}: bundle must contain metadata and files")
    fields = read_fields(bundle["metadata"], schema.get("fields", []), path)
    members, files = schema["members"], bundle["files"]
    if not isinstance(files, dict) or set(files) != set(members):
        raise ValueError(f"{path}: bundle files do not match its required roles")
    axis = fields.get(schema.get("column_axis_field"))
    if axis is not None and len(axis) != len(set(axis)):
        raise ValueError(f"{path}: sample axis has duplicate identifiers")
    hashes = fields.get(schema.get("digest_field"))
    if hashes is not None and set(hashes) != set(members):
        raise ValueError(f"{path}: digest roles do not match bundle files")
    targets = {name: inside(path.parent, files[name]) for name in members}
    if len(set(targets.values())) != len(targets):
        raise ValueError(f"{path}: bundle roles must use distinct files")
    return fields, targets


def read_product(
    path: Path, schema: dict, *, columns: list[dict] | None = None
) -> tuple[dict[str, list[dict]], tuple[Path, ...]]:
    fmt = schema["format"]
    if fmt == "tsv":
        return {"": read_table(path, schema, columns=columns)}, (path,)
    if fmt == "json":
        fields = read_fields(
            read_json(path), schema["fields"], path, allow_extra=schema.get("allow_extra_fields", False)
        )
        return {"": [fields]}, (path,)
    if fmt == "bundle":
        tables, files = read_bundle(path, schema)
        return tables, (path, *files)
    raise ValueError(f"{path}: unsupported product format {fmt}")


def foreign_keys(
    product: dict[str, list[dict]], schema: dict, references: dict[str, dict], path: Path
) -> None:
    definitions = schema["members"] if schema["format"] == "bundle" else {"": schema}
    for role, table in definitions.items():
        for binding in table.get("foreign_keys", []):
            rows = product[role]
            keys = {tuple(row.get(field) for field in binding["columns"]) for row in rows}
            keys = {key for key in keys if any(value is not None for value in key)}
            kind = binding["kind"]
            target = references.get(kind)
            if kind == schema["kind"] and target is None:
                target = product
            member = binding.get("member", "")
            if target is None and binding.get("optional", False):
                continue
            if target is None or member not in target:
                raise ValueError(f"{path}: missing bound product {kind} role {member!r}")
            expected = key_set(target[member], binding["references"], path)
            missing = keys - expected
            if missing:
                examples = sorted(repr(key) for key in missing)[:3]
                raise ValueError(f"{path}: missing foreign key(s) in {kind}: {', '.join(examples)}")


def validate_product(
    path: str | Path,
    schema: dict,
    *,
    columns: list[dict] | None = None,
    references: dict[str, dict] | None = None,
) -> dict[str, list[dict]]:
    """Validate types, required fields, unique keys and links to explicitly bound products."""
    path = Path(path)
    product, _ = read_product(path, schema, columns=columns)
    foreign_keys(product, schema, references or {}, path)
    return product


class Captured(NamedTuple):
    """One product of a run's typed manifest, read and checked on its own."""

    path: Path
    schema: dict
    rows: dict[str, list[dict]]
    files: tuple[Path, ...]
    origin: str


def validate_run_products(run: Path, schema_dir: str | Path) -> Iterator[Checked]:
    """Yield product IDs, paths and validation errors from a run's optional typed manifest."""
    manifest = run / "provenance/contracts.json"
    if not manifest.is_file():
        return
    schemas = schema_registry(schema_dir)
    payload = read_json(manifest)
    if (
        not isinstance(payload, dict)
        or type(payload.get("schema_version")) is not int
        or payload["schema_version"] != 1
        or not isinstance(payload.get("products"), dict)
    ):
        raise ValueError(f"{manifest}: invalid typed product manifest")
    products = payload["products"]
    captured: dict[str, Captured] = {}
    for key, definition in sorted(products.items()):
        path = manifest
        try:
            if not key or not isinstance(definition, dict):
                raise ValueError("Product entries must be named objects")
            path = inside(run, definition["path"])
            captured[key] = _capture(path, definition, schemas)
        except (OSError, TypeError, KeyError, ValueError, csv.Error) as exc:
            yield f"product {key}", path, str(exc), (), None, {}
    for key, product in captured.items():
        try:
            references = _bound_references(products[key].get("references", {}), captured)
            foreign_keys(product.rows, product.schema, references, product.path)
        except (KeyError, TypeError, ValueError) as exc:
            yield f"product {key}", product.path, str(exc), (), None, {}
        else:
            digests = products[key].get("digests", {})
            yield f"product {key}", product.path, None, product.files, product.origin, digests


def _capture(path: Path, definition: dict, schemas: dict[str, dict]) -> Captured:
    """Read one product of the manifest with the schema of its declared type."""
    kind = definition["type"]
    if kind not in schemas:
        raise ValueError(f"Unknown product type {kind!r}")
    fields = definition.get("fields")
    if fields is not None and not isinstance(fields, list):
        raise ValueError("Declared fields must be an ordered list")
    schema = schemas[kind]
    rows, files = read_product(path, schema, columns=fields)
    origin = definition.get("origin", "this_run")
    if origin not in {"this_run", "imported"}:
        raise ValueError("Invalid product origin")
    if schema["format"] == "json" and rows[""][0].get("origin", origin) != origin:
        raise ValueError("Product origin differs from its content")
    return Captured(path, schema, rows, files, origin)


def _bound_references(binding: object, captured: dict[str, Captured]) -> dict[str, dict]:
    """Rows of each product a foreign key points to, by product type."""
    if not isinstance(binding, dict):
        raise ValueError("Foreign bindings must map product kinds to product IDs")
    references = {}
    for target_kind, target_id in binding.items():
        if not isinstance(target_id, str) or target_id not in captured:
            raise ValueError(f"Cannot resolve foreign product {target_id!r}")
        if captured[target_id].schema["kind"] != target_kind:
            raise ValueError(f"Foreign product {target_id!r} has a different kind")
        references[target_kind] = captured[target_id].rows
    return references
