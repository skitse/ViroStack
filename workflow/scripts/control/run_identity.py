"""The scientific identity of a run: everything that can change its results, by content.

``scientific_identity`` reads the resolved configuration (``control.config.Context``) and returns the
mapping whose digest ``control.identity`` records for the run. File locations are not part of it.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from control.config import SAMPLE_COLUMNS
from control.errors import ConfigError
from control.identity import digest, file_hash, identify_path
from control.products import verify_import
from control.release import source_files
from control.resource_metadata import check_database_receipt
from control.statcache import cached_content_identity
from databases import receipt_check

if TYPE_CHECKING:
    from control.config import Context


def scientific_identity(ctx: Context) -> dict:
    code = {str(p.relative_to(ctx.repo)): file_hash(p) for p in source_files(ctx.repo, execution_only=True)}
    inputs, imports = _input_contents(ctx)
    databases = {
        req["name"]: _database(ctx, req["name"]) for req in ctx.requirements if req["kind"] == "database"
    }
    normalize = _by_content(ctx.project, inputs)
    named_inputs = ctx.config["inputs"]
    identity = {
        "code": digest(code),
        "assay": ctx.config["assay"],
        "project_id": ctx.config["project"]["id"],
        "modules": normalize({name: item for name, item in ctx.config["modules"].items() if item["enabled"]}),
        "samples": _samples(ctx, inputs, normalize),
        "input_roles": normalize(
            {key: value for key, value in named_inputs.items() if isinstance(value, dict) or value in inputs}
        ),
        "input_contents": sorted(inputs.values()),
        "source_assets": _source_assets(ctx),
        "databases": databases,
        "imports": sorted(imports, key=lambda item: (item["content_identity"], item["run_identity"])),
    }
    if "abundance_set" in named_inputs:
        # The named source of every consumer's abundance set; a name, not a file (no input role).
        identity["abundance_set"] = named_inputs["abundance_set"]
    bound = getattr(ctx, "bound_products", {})
    if bound:
        identity["product_sources"] = _product_sources(ctx, bound, normalize)
    return identity


def _input_contents(ctx: Context) -> tuple[dict[str, str], list[dict]]:
    """Content identity of every input file by path, and the runs that imported results come from."""
    inputs, imports = {}, []
    sample_table = Path(ctx.config["samples"]) if ctx.config.get("samples") is not None else None
    for path in sorted(ctx.input_paths):
        if path == sample_table:
            continue
        imported = verify_import(path)
        content = cached_content_identity(path, ctx.project)
        if imported:
            imports.append({"content_identity": content, "run_identity": imported["run_identity"]})
        inputs[str(path)] = content
    return inputs, imports


def _by_content(project: Path, inputs: dict[str, str]) -> Callable[[Any], Any]:
    """A function that replaces every input path in a nested value by its content identity."""

    def normalize(value: Any) -> Any:
        if isinstance(value, dict):
            return {k: normalize(v) for k, v in value.items()}
        if isinstance(value, list):
            return [normalize(v) for v in value]
        if isinstance(value, str):
            path = Path(value)
            if not path.is_absolute():
                path = project / path
            resolved = str(path.resolve())
            if resolved in inputs:
                return {"content_identity": inputs[resolved]}
        return value

    return normalize


def _samples(ctx: Context, inputs: dict[str, str], normalize: Callable[[Any], Any]) -> dict[str, dict]:
    """Which selected input belongs to each sample and role.

    The snapshot filename is left out: it changes with configuration edits that are not scientific."""
    return {
        name: {
            key: normalize(value)
            for key, value in sorted(row.items())
            if key != "sample"
            and (key not in SAMPLE_COLUMNS or (value and str(Path(value).resolve()) in inputs))
        }
        for name, row in sorted(ctx.sample_rows.items())
    }


def _source_assets(ctx: Context) -> list[str]:
    """Digest of each source directory a frozen configuration ships.

    The manifest is verified on entry; membership and content count, the absolute path does not."""
    source = getattr(ctx, "source", None)
    if not source or not (Path(source).parent / "configuration.json").is_file():
        return []
    record = json.loads((Path(source).parent / "configuration.json").read_text())
    return sorted(digest(files) for files in record.get("source_assets", {}).values())


def _product_sources(ctx: Context, bound: dict, normalize: Callable[[Any], Any]) -> dict[str, dict]:
    """Type, origin and files of each product a consumer of this run is bound to."""
    return {
        name: {
            "type": product.kind,
            "origin": product.origin,
            "files": normalize(product.files)
            if product.origin == "imported"
            else {role: Path(path).relative_to(ctx.run).as_posix() for role, path in product.files.items()},
        }
        for name, product in sorted(bound.items())
    }


def _database(ctx: Context, name: str) -> dict:
    """Version and content identity of one configured database, checked against its receipt."""
    entry = ctx.databases[name]
    path = Path(entry["path"])
    if not path.exists():
        raise ConfigError(f"Database missing: {name} at {path}", code="RES002")
    if not entry.get("version"):
        raise ConfigError(f"databases.{name}.version is required for execution", code="RES001")
    if path.is_file():
        identity = identify_path(path)
    else:
        identity = _read_receipt(name, path, entry)
        _verify_directory(ctx.repo, name, path, identity)
    return {"version": entry["version"], "content_identity": identity["content_identity"]}


def _read_receipt(name: str, path: Path, entry: dict) -> dict:
    """The receipt of a directory database; it must describe this path, version and every file."""
    manifest = entry.get("manifest")
    if not manifest:
        raise ConfigError(
            f"databases.{name}.manifest is required: validate/register the database first", code="RES003"
        )
    receipt = json.loads(Path(manifest).read_text())
    if receipt.get("path") != str(path.resolve()) or not receipt.get("content_identity"):
        raise ConfigError(f"Database receipt does not identify {name} at {path}", code="RES003")
    if str(receipt.get("version")) != str(entry["version"]):
        raise ConfigError(f"Database version differs from receipt: {name}", code="RES003")
    if not receipt.get("files", {}):
        raise ConfigError(f"Database receipt has no verified files: {name}", code="RES003")
    if (
        receipt.get("schema_version") != 2
        or receipt.get("resource") != name
        or receipt.get("identity_scope") != "complete_directory"
        or receipt.get("validation_level") != "content_verified"
    ):
        raise ConfigError(
            f"Database receipt is not a complete-directory schema 2 receipt: {name}; "
            "register again to a new receipt path",
            code="RES003",
        )
    return receipt


def _verify_directory(repo: Path, name: str, path: Path, receipt: dict) -> None:
    """The receipt agrees with itself, with its module's own check and with the files on disk."""
    files, directories = receipt["files"], receipt.get("directories")
    check_database_receipt(repo, name, path, files)
    whole = {"files": files, "directories": directories}
    if not isinstance(directories, list) or digest(whole) != receipt["content_identity"]:
        raise ConfigError(f"Database receipt aggregate identity mismatch: {name}", code="RES003")
    try:
        problems = receipt_check.verify_against_receipt(path, receipt)
    except OSError as exc:
        raise ConfigError(f"Database content cannot be verified: {exc}", code="RES004") from exc
    if problems:
        raise ConfigError(
            f"Database content changed ({name}): "
            + "; ".join(problems[:5])
            + ". Check it with `manage.py verify --receipt RECEIPT --full`; "
            "register again if the change is intended.",
            code="RES004",
        )
