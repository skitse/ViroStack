#!/usr/bin/env python3
"""Versioned reference preparation; never submits jobs or executes shell config."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path

SOURCE_CHECKOUT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from databases import config_entry, receipt_check, tool_setup  # noqa: E402
from databases.downloads import extract  # noqa: E402
from databases.downloads import fetch as _fetch  # noqa: E402
from databases.registry import ResourceError, load_registry, relative_path  # noqa: E402
from databases.resource_checks import validate_resource  # noqa: E402

# Module receipt checks (modules/*/database_receipts.py) import it from here.
from databases.resource_checks import validate_dvf_models  # noqa: E402, F401
from lib.content_hash import file_sha256 as digest  # noqa: E402

DEFAULT_REGISTRY = SOURCE_CHECKOUT / "resources" / "databases" / "registry.yaml"


def ensure_external_destination(path: Path) -> None:
    """Keep prepared resources and receipts outside this execution checkout."""
    destination = Path(path).resolve()
    checkout = SOURCE_CHECKOUT.resolve()
    if destination == checkout or checkout in destination.parents:
        raise ResourceError(
            "Database outputs and receipts must be outside the source checkout; choose an external resource root or receipt path"
        )


def validate_prepare_root(root: Path, name: str, version: str) -> None:
    root = Path(root)
    for component in (root, *root.parents):
        if component.is_symlink():
            raise ResourceError(f"Resource root path contains a symlink: {component}")
    root = root.resolve()
    stage_parent = root / ".staging"
    stage = stage_parent / f"{name}-{version}"
    logdir = root / ".logs"
    for destination in (
        root,
        root / name / version,
        stage,
        root / ".locks" / f"{name}-{version}.lock",
        logdir,
        logdir / f"{name}-{version}.log",
    ):
        ensure_external_destination(destination)
    if any(path.is_symlink() for path in (root / name, root / name / version, root / ".locks", logdir)):
        raise ResourceError("Resource destination must not be a symlink; preserve it for diagnosis")
    if stage_parent.is_symlink() or stage.is_symlink():
        raise ResourceError("Staging directory must not be a symlink; preserve it for diagnosis")
    if stage.exists():
        if not stage.is_dir():
            raise ResourceError("Existing staging path is not a directory")
        for item in stage.rglob("*"):
            if item.is_symlink():
                raise ResourceError(f"Staging contains a symlink; preserve it for diagnosis: {item}")


def validate_operation_root(operation_root: Path, resource_root: Path) -> None:
    operation_root = Path(operation_root)
    for component in (operation_root, *operation_root.parents):
        if component.is_symlink():
            raise ResourceError(f"Operation path contains a symlink: {component}")
    operation_root = operation_root.resolve()
    resource_root = Path(resource_root).resolve()
    ensure_external_destination(operation_root)
    if (
        operation_root == resource_root
        or operation_root in resource_root.parents
        or resource_root in operation_root.parents
    ):
        raise ResourceError("Operation root must be separate from the canonical resource root")


def validate_staging_destination(stage: Path, target: Path) -> None:
    stage = stage.resolve()
    destination = target.resolve()
    if destination != stage and stage not in destination.parents:
        raise ResourceError("Staging write resolves outside its validated directory")
    ensure_external_destination(destination)


BUILDER_ENVIRONMENTS = {
    "none": "core-python",
    "diamond_protein": "diamond",
    "blast_nucleotide": "blast",
    "hmmpress": "hmmer",
}


def builder_environment(spec: dict) -> str:
    builder = spec.get("builder", "none")
    if builder not in BUILDER_ENVIRONMENTS:
        raise ResourceError(f"Unsupported builder: {builder}")
    return BUILDER_ENVIRONMENTS[builder]


def resource_route(name: str, spec: dict) -> str:
    """automatic recipe, tool-setup (the tool prepares its own data) or manual."""
    if spec.get("access") == "automatic" and spec.get("source_url"):
        return "automatic"
    if name in tool_setup.TOOL_SETUPS:
        return "tool-setup"
    return "manual"


def plan(spec: dict, name: str, root: Path) -> dict:
    return {
        "resource": name,
        "version": spec["version"],
        "access": spec.get("access", "manual"),
        "source_url": spec.get("source_url"),
        "documentation": spec.get("homepage"),
        "license": spec.get("license"),
        "destination": str(root.resolve() / name / str(spec["version"])),
        "builder": spec.get("builder", "none"),
        "space_bytes": spec.get("space_bytes"),
        "route": resource_route(name, spec),
        "record_expectations": {
            key: spec[key] for key in ("min_records", "expected_records") if spec.get(key)
        },
        "validation_scope": "required files and declared format checks; not a scientific smoke test",
    }


def write_receipt(receipt: dict, output: Path) -> None:
    source = Path(receipt["path"]).resolve()
    target = output.resolve()
    ensure_external_destination(target)
    if target == source or (source.is_dir() and source in target.parents):
        raise ResourceError("Receipt must be outside the read-only imported resource")
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_name(output.name + "." + uuid.uuid4().hex + ".tmp")
    temp.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    try:
        os.link(temp, output)
    except FileExistsError as exc:
        raise ResourceError(
            "Receipt already exists; choose a new receipt path and preserve the old receipt"
        ) from exc
    finally:
        temp.unlink(missing_ok=True)


@contextlib.contextmanager
def resource_lock(root: Path, name: str, version: str) -> Iterator[None]:
    lock = root / ".locks" / f"{name}-{version}.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    try:
        lock.mkdir()
    except FileExistsError as exc:
        raise ResourceError(f"Resource is locked: {lock}; verify the owner before recovery") from exc
    (lock / "owner.json").write_text(
        json.dumps({"pid": os.getpid(), "host": socket.gethostname(), "started": time.time()})
    )
    try:
        yield
    finally:
        (lock / "owner.json").unlink()
        lock.rmdir()


def build_index(path: Path, spec: dict, threads: int, log: Path) -> None:
    builder = spec.get("builder", "none")
    if builder == "none":
        return
    source = path / relative_path(spec["build_input"])
    output = path / relative_path(spec["build_output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    commands = {
        "diamond_protein": [
            "diamond",
            "makedb",
            "--in",
            str(source),
            "--db",
            str(output),
            "--threads",
            str(threads),
        ],
        "blast_nucleotide": ["makeblastdb", "-in", str(source), "-dbtype", "nucl", "-out", str(output)],
        "hmmpress": ["hmmpress", str(source)],
    }
    if builder not in commands:
        raise ResourceError(f"Unsupported builder: {builder}; arbitrary shell recipes are not accepted")
    env = dict(
        os.environ,
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        GOMAXPROCS="1",
    )
    temp = path / ".tmp"
    temp.mkdir(exist_ok=True)
    env["TMPDIR"] = str(temp)
    with log.open("a") as handle:
        subprocess.run(commands[builder], check=True, stdout=handle, stderr=subprocess.STDOUT, env=env)


def verified_prepared_resource(final: Path, spec: dict, name: str) -> dict:
    """Check the canonical manifest and complete payload before reusing a version."""
    if final.is_symlink() or not final.is_dir():
        raise ResourceError("Existing resource version is not a regular directory; preserve it for diagnosis")
    manifest, data = final / "manifest.json", final / "data"
    if manifest.is_symlink() or data.is_symlink() or not manifest.is_file() or not data.is_dir():
        raise ResourceError("Existing resource version is incomplete or unknown; preserve it for diagnosis")
    try:
        saved = json.loads(manifest.read_text())
    except (OSError, ValueError) as exc:
        raise ResourceError("Existing resource manifest is invalid; preserve it for diagnosis") from exc
    current = validate_resource(data, spec, name)
    for key, expected in (
        ("schema_version", 2),
        ("resource", name),
        ("version", str(spec["version"])),
        ("path", str(data.resolve())),
        ("identity_scope", "complete_directory"),
        ("validation_level", "content_verified"),
        ("source_url", spec.get("source_url")),
    ):
        if saved.get(key) != expected:
            raise ResourceError(f"Existing resource manifest {key} differs; preserve and investigate")
    if (
        saved.get("content_identity") != current["content_identity"]
        or saved.get("files") != current["files"]
        or saved.get("directories") != current["directories"]
    ):
        raise ResourceError("Existing version has changed since preparation; preserve and investigate")
    archive = final / spec.get("archive_name", "source.tar.gz")
    if archive.is_symlink() or not archive.is_file() or digest(archive) != saved.get("archive_sha256"):
        raise ResourceError("Existing source archive changed or is missing; preserve and investigate")
    if spec.get("sha256") and (
        digest(archive) != spec["sha256"] or not saved.get("upstream_checksum_verified")
    ):
        raise ResourceError("Existing source archive no longer matches the declared checksum")
    return saved


def write_operation_receipt(output: Path, root: Path, name: str, version: str, prepared: dict) -> None:
    output = Path(output)
    validate_operation_root(output.parent, root)
    if output.is_symlink() or output.exists():
        raise ResourceError("Operation receipt already exists; use a fresh operation root")
    canonical = root / name / version / "manifest.json"
    pointer = {
        "schema_version": 1,
        "resource": name,
        "version": version,
        "canonical_manifest": str(canonical),
        "canonical_manifest_sha256": digest(canonical),
        "content_identity": prepared["content_identity"],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_name(output.name + "." + uuid.uuid4().hex + ".tmp")
    temp.write_text(json.dumps(pointer, indent=2, sort_keys=True) + "\n")
    try:
        os.link(temp, output)
    except FileExistsError as exc:
        raise ResourceError("Operation receipt already exists; use a fresh operation root") from exc
    finally:
        temp.unlink(missing_ok=True)


def prepare_resource(
    root: Path,
    spec: dict,
    name: str,
    *,
    threads: int = 1,
    fetch_only: bool = False,
    operation_receipt: Path | None = None,
) -> dict:
    """Download, unpack, index, check and publish one automatic resource, or reuse the finished one."""
    validate_prepare_root(root, name, str(spec["version"]))
    root = root.resolve()
    version = str(spec["version"])
    final = root / name / version
    with resource_lock(root, name, version):
        if final.exists() or final.is_symlink():
            receipt = verified_prepared_resource(final, spec, name)
        else:
            if spec.get("access") != "automatic" or not spec.get("source_url"):
                raise ResourceError(
                    f'{name}: manual/existing resource; follow {spec.get("homepage", "the resource instructions")}'
                )
            stage, archive = _prepare_stage(root, spec, name)
            _fetch(spec["source_url"], archive, spec.get("sha256"))
            if fetch_only:
                return {
                    "resource": name,
                    "version": version,
                    "archive": str(archive),
                    "sha256": digest(archive),
                    "validation_level": "downloaded",
                }
            receipt = _build(stage, archive, spec, name, threads)
            publish_stage(stage, final, receipt)
        if operation_receipt is not None:
            write_operation_receipt(operation_receipt, root, name, version, receipt)
        return receipt


def _prepare_stage(root: Path, spec: dict, name: str) -> tuple[Path, Path]:
    """Create or reopen the staging directory; return it with the path of its source archive."""
    version = str(spec["version"])
    stage = root / ".staging" / f"{name}-{version}"
    stage.mkdir(parents=True, exist_ok=True)
    validate_prepare_root(root, name, version)
    archive = stage / spec.get("archive_name", "source.tar.gz")
    relative_path(spec.get("archive_name", "source.tar.gz"))
    for target in (
        archive,
        archive.with_name(archive.name + ".download.json"),
        archive.with_suffix(archive.suffix + ".part"),
        archive.with_name(archive.name + ".part.json"),
        stage / "data",
        stage / "build.log",
        stage / "manifest.json",
    ):
        validate_staging_destination(stage, target)
    return stage, archive


def _build(stage: Path, archive: Path, spec: dict, name: str, threads: int) -> dict:
    """Unpack and index the archive in the staging directory; return the receipt of the result."""
    # Retain a failed unpack/build tree for diagnostics; never publish partial data.
    data = stage / "data"
    if data.exists():
        data.rename(stage / ("failed-data-" + uuid.uuid4().hex))
    extract(archive, data, spec.get("archive", "tar.gz"), int(spec.get("strip_components", 0)))
    build_index(data, spec, threads, stage / "build.log")
    receipt = validate_resource(data, spec, name)
    receipt.update(
        source_url=spec["source_url"],
        archive_sha256=digest(archive),
        upstream_checksum_verified=bool(spec.get("sha256")),
    )
    return receipt


def publish_stage(stage: Path, final: Path, receipt: dict) -> None:
    """Write the receipt as the manifest and move the staging directory to its versioned place."""
    receipt["path"] = str(final / "data")
    (stage / "manifest.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    if final.parent.is_symlink():
        raise ResourceError("Resource parent became a symlink before publication; preserve it")
    final.parent.mkdir(parents=True, exist_ok=True)
    if final.exists() or final.is_symlink() or final.parent.is_symlink():
        raise ResourceError("Resource destination appeared before atomic publication; preserve it")
    os.rename(stage, final)


def platform_supports_tools() -> bool:
    return platform.system() == "Linux" and platform.machine().lower() in {"x86_64", "amd64"}


def effective_spec(spec: dict, label: str | None) -> dict:
    """Pin a user-supplied registry version with --version without copying the registry."""
    if not label:
        return spec
    tool_setup.validate_label(label)
    if str(spec["version"]) not in ("user-supplied", label):
        raise ResourceError(
            f"--version only pins a user-supplied entry; this one is fixed at {spec['version']}"
        )
    return dict(spec, version=label)


def run_logged(command: list[str], log: Path, env: dict) -> None:
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a") as handle:
        handle.write("$ " + " ".join(command) + "\n")
        handle.flush()
        subprocess.run(command, check=True, stdout=handle, stderr=subprocess.STDOUT, env=env)


def run_tool_setup(
    root: Path,
    spec: dict,
    name: str,
    label: str | None,
    *,
    threads: int = 1,
    conda_exe: str | None = None,
    dry_run: bool = False,
    before: Callable[[Path], None] | None = None,
) -> dict:
    """Prepare a resource with the tool's own setup in a pinned environment under the reference root."""
    setup = tool_setup.tool_setup_for(name)
    if not setup.supported:
        raise ResourceError(setup.manual)
    spec_file = tool_setup.env_file(SOURCE_CHECKOUT, setup)
    label = label or tool_setup.default_label(spec_file, setup, time.strftime("%Y%m%d"))
    spec = effective_spec(spec, label)
    validate_prepare_root(root, name, label)
    root = Path(root).resolve()
    conda = tool_setup.find_conda(conda_exe)
    plan_data = tool_setup.build_plan(SOURCE_CHECKOUT, setup, root, label, threads, conda)
    ensure_external_destination(Path(plan_data["environment_prefix"]))
    final = root / name / label
    if final.exists() or final.is_symlink():
        raise ResourceError(
            f'{final} already exists; register {final / "data"} or choose a new --version. '
            'A ready resource is never upgraded or rebuilt in place'
        )
    if dry_run:
        warnings = [] if conda else ["No conda, mamba or micromamba found; commands show a bare conda"]
        return dict(plan_data, execution="dry_run", warnings=warnings)
    if before is not None:
        before(final)
    if conda is None:
        raise ResourceError(
            "No conda, mamba or micromamba found; install one (Conda >= 24.7.1) or pass --conda-exe"
        )
    if not platform_supports_tools():
        raise ResourceError(
            "Tool setup creates a Linux x86_64 environment; use --dry-run here and run it on Linux x86_64"
        )
    with resource_lock(root, name, label):
        stage = Path(plan_data["staging"])
        tidied = _execute_setup(setup, plan_data, stage)
        receipt = validate_resource(stage / "data", spec, name)
        receipt.update(
            source_url=None,
            archive_sha256=None,
            upstream_checksum_verified=False,
            preparation="tool_setup",
            setup_command=plan_data["setup_command"],
            setup_records=tidied,
            environment_spec=plan_data["environment_spec"],
            environment_spec_sha256=digest(spec_file),
        )
        publish_stage(stage, final, receipt)
    return dict(receipt, execution="completed")


def _execute_setup(setup: tool_setup.ToolSetup, plan_data: dict, stage: Path) -> list[str]:
    """Run the planned commands in a fresh staging directory and move the setup's own records out."""
    if stage.exists() or stage.is_symlink():
        raise ResourceError(
            f"Staging directory exists from an earlier attempt: {stage}; "
            "preserve it for diagnosis and choose a new --version"
        )
    stage.mkdir(parents=True)
    log = Path(plan_data["log"])
    scratch = stage / "tmp-setup"
    scratch.mkdir()
    env = dict(os.environ, TMPDIR=str(scratch))
    try:
        if plan_data["create_environment"]:
            run_logged(plan_data["create_environment"], log, env)
        run_logged(plan_data["setup_command"], log, env)
    except (subprocess.CalledProcessError, OSError) as exc:
        raise ResourceError(f"Tool setup failed ({exc}); staging {stage} and log {log} were kept") from exc
    shutil.rmtree(scratch)
    try:
        return tool_setup.tidy_output(setup, stage / "data", log.with_suffix(".records"))
    except (tool_setup.ToolSetupError, OSError) as exc:
        raise ResourceError(f"{exc}; staging {stage} and log {log} were kept") from exc


def config_values(path: Path, version: str, manifest: Path) -> dict:
    return {
        "path": str(Path(path).resolve()),
        "version": str(version),
        "manifest": str(Path(manifest).resolve()),
    }


def prepared_values(final: Path, version: str) -> dict:
    """The databases.yaml fields of a version prepared under a resource root."""
    return config_values(final / "data", version, final / "manifest.json")


def apply_config(args: argparse.Namespace, values: dict, *, check_only: bool = False) -> dict | None:
    """Write the entry of ``--resource`` to ``--write-config``; ``check_only`` finds a conflict first."""
    if not args.write_config:
        return None
    return config_entry.write_config_entry(
        args.write_config, args.resource, values, replace=args.replace, check_only=check_only
    )


def verify_receipt(receipt_path: Path | None, *, full: bool = False) -> dict:
    """Compare a registered resource with its receipt; fast by default, byte-level with full."""
    if receipt_path is None:
        raise ResourceError("verify requires --receipt")
    receipt = json.loads(Path(receipt_path).read_text())
    problems = receipt_check.verify_against_receipt(Path(receipt["path"]), receipt, full=full)
    if problems:
        raise ResourceError("resource differs from its receipt: " + "; ".join(problems[:10]))
    return {
        "status": "matches_receipt",
        "mode": "full_hash" if full else "size_mtime",
        "resource": receipt.get("resource"),
        "files": len(receipt.get("files") or {}),
        "records_observed": receipt.get("records_observed", {}),
    }


def reuse_registration(receipt_path: Path, source: Path, version: str, name: str) -> dict:
    """Retry from a full receipt for this resource, version and source without rewriting it."""
    receipt = json.loads(receipt_path.read_text())
    if (
        receipt.get("schema_version") != 2
        or receipt.get("validation_level") != "content_verified"
        or not receipt.get("content_identity")
        or not receipt.get("files")
        or (receipt.get("resource"), receipt.get("version"), receipt.get("path"))
        != (name, version, str(source.resolve()))
    ):
        raise ResourceError(f"Existing receipt does not match this registration: {receipt_path}")
    verify_receipt(receipt_path)
    return dict(receipt, execution="receipt_reused")


def argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=[
            "list",
            "plan",
            "fetch",
            "build",
            "tool-setup",
            "validate",
            "register",
            "check-output-root",
            "verify",
        ],
    )
    parser.add_argument(
        "--registry",
        type=Path,
        default=DEFAULT_REGISTRY,
        help="Resource registry (default: the one in this checkout)",
    )
    parser.add_argument("--resource")
    parser.add_argument("--root", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--receipt", type=Path)
    parser.add_argument(
        "--operation-receipt",
        type=Path,
        help="Unique Snakemake-owned receipt outside the canonical resource root",
    )
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument(
        "--expected-version", help="Require this exact registry version (used by the preparation DAG)"
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="verify: re-hash every byte instead of the fast size/mtime comparison",
    )
    parser.add_argument("--structure-only", action="store_true")
    parser.add_argument(
        "--reuse-receipt",
        action="store_true",
        help="register: reuse a matching full receipt after checking file membership, sizes and mtimes",
    )
    parser.add_argument(
        "--version",
        help="Version label that pins a user-supplied registry entry "
        "(register, validate, tool-setup; no registry copy needed)",
    )
    _add_write_options(parser)
    return parser


def _add_write_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--write-config",
        type=Path,
        metavar="DATABASES_YAML",
        help="After success, add/update this resource (path, version, manifest) in a project databases.yaml",
    )
    parser.add_argument(
        "--replace",
        action="store_true",
        help="Allow --write-config to repoint an entry that names another path (old file kept as .bak)",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="tool-setup: print the plan and commands, change nothing"
    )
    parser.add_argument(
        "--conda-exe", help="tool-setup: conda, mamba or micromamba executable (default: found on PATH)"
    )


def listing(registry: dict[str, dict]) -> dict[str, dict]:
    return {
        name: {"version": spec["version"], "access": spec.get("access", "manual")}
        for name, spec in registry.items()
    }


def run_action(args: argparse.Namespace) -> dict:
    """The JSON result of one command line; every refusal is a ``ResourceError`` or ``ValueError``."""
    if args.reuse_receipt and (args.action != "register" or args.structure_only):
        raise ResourceError("--reuse-receipt requires a full register")
    registry = load_registry(args.registry)
    if args.action == "list":
        return listing(registry)
    spec = _selected_entry(args, registry)
    if args.action == "verify":
        return verify_receipt(args.receipt, full=args.full)
    if args.action in {"validate", "register"}:
        return _check_existing(args, spec)
    if args.root is None or args.threads < 1:
        raise ResourceError("--root and positive --threads are required")
    if args.action == "tool-setup":
        return _set_up_with_tool(args, spec)
    if args.action == "check-output-root":
        validate_prepare_root(args.root, args.resource, str(spec["version"]))
        return {"status": "output_paths_checked"}
    return _prepare_from_recipe(args, spec)


def _selected_entry(args: argparse.Namespace, registry: dict[str, dict]) -> dict:
    """The registry entry of ``--resource``, pinned by ``--version``."""
    if not args.resource or args.resource not in registry:
        raise ResourceError("--resource must name an entry in the registry")
    spec = effective_spec(registry[args.resource], args.version)
    if args.write_config and args.action not in {"register", "build", "tool-setup"}:
        raise ResourceError("--write-config is only valid for register, build and tool-setup")
    if args.expected_version and str(spec["version"]) != args.expected_version:
        raise ResourceError("Requested version differs from the pinned registry version")
    return spec


def _check_existing(args: argparse.Namespace, spec: dict) -> dict:
    """validate and register: check data that is already there; register also keeps the receipt."""
    if args.source is None:
        raise ResourceError("--source is required")
    if args.action == "register" and args.receipt is None:
        raise ResourceError("register requires --receipt outside the resource")
    if args.action == "register" and spec["version"] == "user-supplied":
        raise ResourceError("Copy the registry and pin the actual resource version before registration")
    if args.write_config:
        if args.structure_only:
            raise ResourceError("--write-config needs a full register (not validate, not --structure-only)")
        apply_config(args, config_values(args.source, spec["version"], args.receipt), check_only=True)
    if args.reuse_receipt and args.receipt.is_file():
        result = reuse_registration(args.receipt, args.source, str(spec["version"]), args.resource)
    else:
        result = validate_resource(args.source, spec, args.resource, hash_files=not args.structure_only)
        if args.receipt:
            write_receipt(result, args.receipt)
    if args.write_config:
        result["config_update"] = apply_config(
            args, config_values(result["path"], spec["version"], args.receipt)
        )
    return result


def _set_up_with_tool(args: argparse.Namespace, spec: dict) -> dict:
    result = run_tool_setup(
        args.root,
        spec,
        args.resource,
        args.version,
        threads=args.threads,
        conda_exe=args.conda_exe,
        dry_run=args.dry_run,
        before=lambda final: apply_config(args, prepared_values(final, final.name), check_only=True),
    )
    if args.write_config and not args.dry_run:
        final = args.root.resolve() / args.resource / result["version"]
        result["config_update"] = apply_config(args, prepared_values(final, result["version"]))
    return result


def _prepare_from_recipe(args: argparse.Namespace, spec: dict) -> dict:
    """plan, fetch and build of a registry recipe."""
    if args.operation_receipt and args.action != "build":
        raise ResourceError("--operation-receipt is only valid for build")
    if args.action == "plan":
        return plan(spec, args.resource, args.root)
    values: dict = {}
    if args.write_config:
        final = args.root.resolve() / args.resource / str(spec["version"])
        values = prepared_values(final, spec["version"])
        apply_config(args, values, check_only=True)
    result = prepare_resource(
        args.root,
        spec,
        args.resource,
        threads=args.threads,
        fetch_only=args.action == "fetch",
        operation_receipt=args.operation_receipt,
    )
    if args.write_config:
        result["config_update"] = apply_config(args, values)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argument_parser()
    args = parser.parse_args(argv)
    try:
        print(json.dumps(run_action(args), indent=2, sort_keys=True))
        return 0
    except (ResourceError, OSError, ValueError, subprocess.CalledProcessError, urllib.error.URLError) as exc:
        parser.exit(2, f"Resource preparation failed: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
