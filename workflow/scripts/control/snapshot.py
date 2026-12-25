"""Freeze project configuration files separately from immutable execution sources."""

from __future__ import annotations
import csv
import io
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from control.identity import IdentityError, atomic_json, digest, file_hash
from control.modules import discover

if TYPE_CHECKING:
    from control.config import Context


REPO = Path(__file__).resolve().parents[3]


def _setting_name(value: Any) -> bool:
    return isinstance(value, str) and all(part.isidentifier() for part in value.split("."))


def _valid_script(entry: Any) -> bool:
    if (
        not isinstance(entry, dict)
        or not {"setting"} <= entry.keys() <= {"setting", "required", "when"}
        or not _setting_name(entry["setting"])
        or type(entry.get("required", False)) is not bool
    ):
        return False
    if "when" not in entry:
        return True
    condition = entry["when"]
    return (
        isinstance(condition, dict)
        and {"setting"} <= condition.keys() <= {"setting", "equals"}
        and _setting_name(condition["setting"])
    )


def snapshot_asset_specs(repo: str | Path) -> list[tuple[int, str, list[dict]]]:
    """Read the registered owner paths in their original snapshot order."""
    specs, orders = [], set()
    for module in discover(Path(repo)):
        if "snapshot_assets" not in module:
            continue
        spec = module["snapshot_assets"]
        if (
            not isinstance(spec, dict)
            or set(spec) != {"order", "scripts"}
            or type(spec["order"]) is not int
            or spec["order"] < 1
            or spec["order"] in orders
            or not isinstance(spec["scripts"], list)
            or not spec["scripts"]
            or not all(map(_valid_script, spec["scripts"]))
        ):
            raise IdentityError(f"{module['name']}: invalid snapshot asset declaration", code="SNP001")
        orders.add(spec["order"])
        specs.append((spec["order"], module["name"], spec["scripts"]))
    return sorted(specs)


def _setting(values: Any, name: str, *, required: bool = False) -> Any:
    for part in name.split("."):
        if not isinstance(values, dict):
            return None
        values = values[part] if required else values.get(part)
    return values


def asset_candidates(ctx: Context) -> list[Any]:
    """Collect eligible source paths, using installed metadata for older releases."""
    repo = Path(ctx.repo).resolve()
    specs = snapshot_asset_specs(repo)
    if not specs and repo != REPO:
        specs = snapshot_asset_specs(REPO)
    candidates = []
    for _, owner, scripts in specs:
        if not ctx.enabled(owner):
            continue
        settings = ctx.module(owner)
        for script in scripts:
            condition = script.get("when")
            if condition:
                observed = _setting(settings, condition["setting"])
                if "equals" in condition:
                    if observed != condition["equals"]:
                        continue
                elif not observed:
                    continue
            required = script.get("required", False)
            selected = _setting(settings, script["setting"], required=required)
            if required or selected:
                candidates.append(selected)
    return candidates


def source_assets(ctx: Context) -> dict[str, dict[str, str]]:
    """Bind the entire local source directory, including non-Python dependencies."""
    candidates = asset_candidates(ctx)
    directories = {}
    for value in candidates:
        if not value:
            raise IdentityError("Selected tool requires an external source script", code="SNP001")
        script = Path(value).expanduser()
        script = (script if script.is_absolute() else ctx.project / script).resolve()
        if not script.is_file():
            raise IdentityError(f"External source script missing: {script}", code="SNP001")
        root = script.parent
        if root in {Path("/"), ctx.project, ctx.run, ctx.repo}:
            raise IdentityError(
                f"Place external source scripts in a dedicated source directory: {root}",
                code="SNP002",
            )
        directories[str(root)] = asset_members(root)
    return directories


def asset_members(root: str | Path) -> dict[str, str]:
    root = Path(root)
    if not root.is_dir():
        raise IdentityError(f"External source directory missing: {root}", code="SNP001")
    files = {}
    for path in sorted(root.rglob("*")):
        # Interpreter caches and version-control metadata are not source code.
        if {"__pycache__", ".git"} & set(path.relative_to(root).parts) or path.suffix == ".pyc":
            continue
        if path.is_symlink():
            raise IdentityError(f"External source contains a symlink: {path}", code="SNP002")
        if path.is_file():
            files[str(path.relative_to(root))] = file_hash(path)
    if not files:
        raise IdentityError(f"External source directory is empty: {root}", code="SNP002")
    return files


def freeze_configuration(ctx: Context) -> Path:
    effective = json.loads(json.dumps(ctx.config))
    sample_stream = io.StringIO()
    fields = sorted({field for row in ctx.sample_rows.values() for field in row} | {"sample"})
    writer = csv.DictWriter(sample_stream, fieldnames=fields, delimiter="\t", lineterminator="\n")
    writer.writeheader()
    writer.writerows(ctx.sample_rows.values())
    text = sample_stream.getvalue()
    assets = source_assets(ctx)
    identity = digest({"config": {**effective, "samples": None}, "samples": text, "assets": assets})
    destination = ctx.project / ".workflow/configurations" / identity
    if destination.exists():
        verify_configuration(destination / "config.yaml")
        return destination / "config.yaml"
    # Configuration is a small immutable closure. No sequence/database files are copied.
    import tempfile
    import shutil

    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".preparing-", dir=destination.parent))
    try:
        (staging / "samples.tsv").write_text(text)
        (staging / "databases.yaml").write_text(yaml.safe_dump(effective["databases"], sort_keys=True))
        effective["samples"] = str(destination / "samples.tsv")
        effective["databases"] = "databases.yaml"
        (staging / "config.yaml").write_text(yaml.safe_dump(effective, sort_keys=False))
        files = {name: file_hash(staging / name) for name in ("config.yaml", "samples.tsv", "databases.yaml")}
        atomic_json(
            staging / "configuration.json",
            {
                "schema_version": 1,
                "identity": identity,
                "files": files,
                "source_assets": assets,
            },
        )
        try:
            staging.rename(destination)
        except OSError:
            if not destination.is_dir():
                raise
            verify_configuration(destination / "config.yaml")
            shutil.rmtree(staging)
        for path in destination.iterdir():
            path.chmod(0o444)
        return destination / "config.yaml"
    except BaseException:
        if staging.exists():
            shutil.rmtree(staging)
        raise


def verify_configuration(source: str | Path) -> dict:
    source = Path(source).resolve()
    try:
        record = json.loads((source.parent / "configuration.json").read_text())
    except (OSError, ValueError) as exc:
        raise IdentityError(
            "Execution requires a frozen configuration; use pipeline.py run",
            code="SNP003",
        ) from exc
    if (
        source.name != "config.yaml"
        or record.get("schema_version") != 1
        or record.get("identity") != source.parent.name
    ):
        raise IdentityError("Invalid configuration identity", code="SNP003")
    if set(record.get("files", {})) != {"config.yaml", "samples.tsv", "databases.yaml"}:
        raise IdentityError("Invalid configuration manifest", code="SNP003")
    for name, expected in record["files"].items():
        path = source.parent / name
        if path.is_symlink() or file_hash(path) != expected:
            raise IdentityError(f"Frozen configuration changed: {name}", code="SNP003")
    config = yaml.safe_load(source.read_text())
    if (
        config.get("samples") != str(source.parent / "samples.tsv")
        or config.get("databases") != "databases.yaml"
    ):
        raise IdentityError("Frozen configuration references changed", code="SNP003")
    config["samples"] = None
    config["databases"] = yaml.safe_load((source.parent / "databases.yaml").read_text())
    computed = digest(
        {
            "config": config,
            "samples": (source.parent / "samples.tsv").read_text(),
            "assets": record.get("source_assets", {}),
        }
    )
    if computed != record["identity"]:
        raise IdentityError("Frozen configuration identity mismatch", code="SNP003")
    for root, expected in record.get("source_assets", {}).items():
        if asset_members(root) != expected:
            raise IdentityError(f"External source assets changed: {root}", code="SNP004")
    return record
