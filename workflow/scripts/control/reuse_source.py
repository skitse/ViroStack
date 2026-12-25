"""The source run of an extension: its identity, state, receipts, and verification of its products."""

from __future__ import annotations

from collections.abc import Container
from dataclasses import dataclass
from pathlib import Path

from control.identity import IdentityError, digest, file_hash
from control.modules import describe
from control.products import verify_import
from control.reuse_table import FeaturePair, feature_consumers
from control.status import module_states
from control.run_records import (
    DEAD,
    code_digest,
    effective_config,
    inspect_guard,
    list_attempts,
    read_json,
    refusal,
)
from lib.feature_products import declared_products


@dataclass(frozen=True)
class Source:
    run: Path
    run_identity: str
    scientific: dict
    attempt: dict
    effective: dict
    receipts: dict
    release_dir: Path | None
    release_id: str | None
    states: dict
    samples: tuple[str, ...]

    def enabled_modules(self) -> list[str]:
        modules = self.effective.get("modules", {})
        return sorted(name for name, item in modules.items() if item.get("enabled"))


@dataclass(frozen=True)
class Verified:
    relative: str
    path: Path
    sha256: str
    size: int


def guard_message(guard: dict) -> str:
    if guard.get("liveness") == DEAD:
        return (
            "the source run holds a stale writer guard (its process is gone); `resume` that run "
            "(it records the interruption) before reusing anything from it"
        )
    return refusal(guard)


def release_of(attempt: dict) -> tuple[Path | None, str | None]:
    recorded = attempt.get("release")
    directory = Path(recorded) if recorded else None
    if directory is None or not directory.is_dir():
        return None, Path(recorded).name if recorded else None
    record = read_json(directory / "release.json") or {}
    return directory, record.get("release_id") or directory.name


def load_source(run: Path) -> Source:
    run = Path(run).resolve()
    record = read_json(run / "provenance/run.json")
    if not run.is_dir() or record is None:
        raise IdentityError(f"Not an owned run directory (no provenance/run.json): {run}", code="REU003")
    guard = inspect_guard(run)
    if guard["present"]:
        raise IdentityError(guard_message(guard), code="REU002")
    attempts = list_attempts(run, guard)
    if not attempts:
        raise IdentityError(f"Source run has no recorded attempt: {run}", code="REU003")
    latest = attempts[-1]
    effective = effective_config(run, latest)
    receipts = read_json(run / "provenance/products.json")
    if effective is None or receipts is None:
        raise IdentityError(
            f"Source run lacks its effective configuration or product receipt: {run}", code="REU003"
        )
    modules = sorted(name for name, item in effective.get("modules", {}).items() if item.get("enabled"))
    scientific = record.get("scientific_identity") or {}
    release_dir, release_id = release_of(latest)
    return Source(
        run,
        record.get("identity", ""),
        scientific,
        latest,
        effective,
        receipts,
        release_dir,
        release_id,
        module_states(run, modules, effective=effective, release=release_dir),
        tuple(sorted(scientific.get("samples", {}))),
    )


def completion_problem(source: Source, module: str, usable_empty: Container[str] = ()) -> str | None:
    """Why the module is not a completed product of the source run, or None."""
    if module not in source.enabled_modules():
        return f"{module} was not enabled in the source run"
    state = source.states.get(module, "unknown")
    if state == "completed":
        return None
    if source.attempt["state"] == "succeeded" and (state == "unknown" or state in usable_empty):
        return None
    return f"{module} is {state!r} in the source run (latest attempt {source.attempt['state']})"


def verify_product(source: Source, relative: str) -> tuple[Verified | None, str | None]:
    """Receipt check through the same function the new run applies when it hashes its inputs."""
    path = source.run / relative
    resolved = path.resolve()
    if not resolved.is_relative_to(source.run):
        return None, f"Reusable product resolves outside its source run: {path}"
    if resolved != path:
        return None, f"Reusable product no longer follows its recorded path: {path}"
    try:
        owner = verify_import(path)
    except IdentityError as exc:
        return None, str(exc)
    if not owner or (owner.get("run"), owner.get("path"), owner.get("run_identity")) != (
        str(source.run),
        str(path),
        source.run_identity,
    ):
        return None, f"No verified product with the recorded source owner: {path}"
    if read_json(source.run / "provenance/products.json") != source.receipts:
        return None, f"The source product receipt changed while extending {source.run}"
    files = source.receipts.get("files", {})
    if path.is_dir():
        members = source.receipts.get("directories", {}).get(relative, [])
        listing = {member: files[member]["sha256"] for member in members}
        size = sum(files[member]["size"] for member in members)
        return Verified(relative, path, digest(listing), size), None
    return Verified(relative, path, files[relative]["sha256"], files[relative]["size"]), None


def reused_feature_paths(
    record: dict | None,
    module: str,
    product: str,
    spec: dict,
    *,
    repo: Path | None = None,
    consumer: str | None = None,
) -> dict[str, str]:
    """Verify paired receipts and the requesting consumer's declared feature binding."""
    qualified = f"{module}.{product}"
    disabled = record.get("modules_disabled") if isinstance(record, dict) else None
    if not isinstance(disabled, list) or module not in disabled:
        raise ValueError(
            f"Enable {module} or import a feature product explicitly; {qualified} has no reuse record"
        )
    pair = FeaturePair(product, spec["table"], spec["status"])
    source = recorded_source(record, qualified)
    if module not in source.enabled_modules():
        raise ValueError(f"{qualified}: feature provider was not enabled in its source run")
    verify_feature_declaration(source, module, product, spec)
    consumers = feature_consumers() if repo is None else feature_consumers(repo)
    declared = [pair.target(module, consumer=target) for target in consumers]
    requested = pair.target(module, consumer=consumer) if consumer is not None else next(iter(declared), None)
    pair_binds = None
    paths = {}
    for key, relative in pair.paths(module).items():
        entries = [
            item
            for item in record["entries"]
            if item.get("module") == module and item.get("product") == f"{product}.{key}"
        ]
        if len(entries) != 1:
            raise ValueError(f"{qualified}: expected exactly one verified feature {key} reuse entry")
        entry = entries[0]
        binds = entry.get("binds")
        if (
            entry.get("relative_path") != relative
            or entry.get("path") != str(source.run / relative)
            or not isinstance(binds, list)
            or requested not in binds
            or binds != [target for target in declared if target in binds]
            or (pair_binds is not None and binds != pair_binds)
        ):
            raise ValueError(
                f"{qualified}: reused feature {key} path or binding differs from its declaration"
            )
        pair_binds = binds
        paths[key] = str(verified_entry(source, relative, entry, qualified, f"reused feature {key}"))
    return paths


def recorded_source(record: dict, qualified: str) -> Source:
    """The source run a reuse record names, with the identity and release it had when it was reused."""
    origin = record.get("source_run")
    if not isinstance(origin, str) or not Path(origin).is_absolute():
        raise ValueError(f"{qualified}: reuse source must name an absolute run path")
    try:
        source = load_source(Path(origin))
    except IdentityError as exc:
        raise ValueError(f"{qualified}: cannot verify reuse source: {exc}") from exc
    if digest(source.scientific) != source.run_identity or (source.run_identity, source.release_id) != (
        record.get("source_run_identity"),
        record.get("source_release"),
    ):
        raise ValueError(f"{qualified}: reused feature source identity or release changed")
    return source


def verified_entry(source: Source, relative: str, entry: dict, qualified: str, what: str) -> Path:
    """The file of one reuse entry, unchanged since it was recorded."""
    verified, error = verify_product(source, relative)
    if verified is None:
        raise ValueError(f"{qualified}: cannot verify {what}: {error}")
    if not verified.path.is_file():
        raise ValueError(f"{qualified}: {what} must be a file")
    if (entry.get("sha256"), entry.get("bytes")) != (verified.sha256, verified.size):
        raise ValueError(f"{qualified}: {what} hash or size differs from its record")
    return verified.path


def verify_feature_declaration(source: Source, module: str, product: str, spec: dict) -> None:
    """Do not reinterpret a recorded table after a package upgrade changes its feature fields."""
    qualified = f"{module}.{product}"
    if source.release_dir is None:
        raise ValueError(f"{qualified}: source release for its feature declaration is unavailable")
    release = source.release_dir.resolve()
    declaration = f"modules/{module}/module.yaml"
    path = release / declaration
    manifest = read_json(release / "release.json") or {}
    files = manifest.get("files", {})
    if (
        manifest.get("schema_version") != 1
        or not isinstance(files, dict)
        or digest(files) != source.release_id
        or code_digest(files) != source.scientific.get("code")
        or not path.is_file()
        or path.resolve() != path
        or file_hash(path) != files.get(declaration)
    ):
        raise ValueError(f"{qualified}: source release feature declaration cannot be verified")
    if declared_products(describe(path.parent)).get(product) != spec:
        raise ValueError(f"{qualified}: feature declaration changed since the reused run")
