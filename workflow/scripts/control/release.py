"""Freeze the actual execution sources into an independently verified release."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from pathlib import Path, PurePosixPath
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from control.errors import IdentityError
from control.identity import digest, file_hash
from lib.atomic_json import atomic_json

EXECUTION_ROOTS = ("workflow", "scripts", "config", "resources", "profiles", "modules", "schemas")
PUBLIC_ROOTS = EXECUTION_ROOTS + ("docs", "skills", "examples")
PUBLIC_FILES = (
    "README.md",
    "AGENTS.md",
    "CLAUDE.md",
    "CONTRIBUTING.md",
    "LICENSE",
    "CITATION.cff",
    "CHANGELOG.md",
    "THIRD_PARTY_NOTICES.md",
)

SYMLINK = "Source symlink is outside the release contract"
CACHES = {"__pycache__", ".snakemake", ".pytest_cache"}
# User run state and raw data are never source. Model implementations in
# directories called "models" are legitimate code.
USER_ARTIFACT_DIRS = {"runs", "results", "support", ".workflow"}
ROOT_ARTIFACT_DIRS = USER_ARTIFACT_DIRS | {"raw_data", "reads", "models", "work", "logs"}
READ_EXTENSIONS = (".fastq", ".fq", ".fasta", ".fa", ".fna", ".bam", ".cram", ".sam", ".pod5")
# Every release file carries this modification time (1980-01-01 UTC, the zip epoch). Snakemake reruns
# a job whose input is newer than its output, and a run that adopts a newer release reads files the
# release ships (vendored scripts, tables) as inputs: with build-time mtimes every product made from them
# looked outdated. Content, not time, identifies a release.
RELEASE_MTIME = 315532800


def set_release_times(root: str | Path) -> None:
    for path in Path(root).rglob("*"):
        if path.is_file() and not path.is_symlink():
            os.utime(path, (RELEASE_MTIME, RELEASE_MTIME))


def moved_files(old: dict[str, str], new: dict[str, str]) -> dict[str, str]:
    """New path -> old path of files that only moved between two manifests (path -> SHA-256).

    A file moved when its new path is not in ``old``, its old path is not in ``new`` and both have the
    same content; files of equal content are paired one to one in path order. Same content at another
    path is the same code only if nothing finds files relative to it: ``plan_fingerprint.py check``
    proves each move of workflow code (same jobs, same commands) before it lands.
    """
    gone: dict[str, list[str]] = {}
    for path, sha in sorted(old.items()):
        if path not in new:
            gone.setdefault(sha, []).append(path)
    return {path: gone[sha].pop(0) for path, sha in sorted(new.items()) if path not in old and gone.get(sha)}


def unsafe_source_path(path: Path, repo: Path) -> bool:
    relative = path.relative_to(repo)
    if any(part.lower() in USER_ARTIFACT_DIRS for part in relative.parts[:-1]):
        return True
    if path.is_dir():
        return path.name.lower() in USER_ARTIFACT_DIRS
    base = path.name.lower()
    for suffix in (".gz", ".bz2", ".xz", ".zst"):
        if base.endswith(suffix):
            base = base[: -len(suffix)]
            break
    return base.endswith(READ_EXTENSIONS)


def git_ignored(repo: Path) -> set[Path] | None:
    """Files git ignores in a checkout (for example a local .env); None when repo is not a git checkout."""
    if not (repo / ".git").exists():
        return None
    result = subprocess.run(
        ["git", "-C", str(repo), "ls-files", "-z", "--others", "--ignored", "--exclude-standard"],
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        return None
    return {(repo / name).resolve() for name in result.stdout.decode().split("\0") if name}


def source_files(repo: str | Path, execution_only: bool = False) -> list[Path]:
    """The files of a release: the execution roots, and the public documentation unless excluded."""
    repo = Path(repo).resolve()
    # Local secrets and caches are kept out by .gitignore, not by a filename blacklist.
    ignored = git_ignored(repo) or set()
    # Also reject obvious data at the repository root, even though root-level
    # user directories are never part of the release payload.
    for path in repo.iterdir():
        if path.name == ".DS_Store":
            continue
        if (path.is_dir() and path.name.lower() in ROOT_ARTIFACT_DIRS) or (
            path.is_file() and unsafe_source_path(path, repo)
        ):
            raise _user_data(path)
    files = []
    for root in EXECUTION_ROOTS if execution_only else PUBLIC_ROOTS:
        directory = repo / root
        if directory.is_symlink():
            raise IdentityError(f"{SYMLINK}: {directory}", code="REL001")
        if directory.exists():
            files += [path for path in _tree_files(directory, repo) if path.resolve() not in ignored]
    if not execution_only:
        files += _public_files(repo)
    return sorted(files)


def _user_data(path: Path) -> IdentityError:
    return IdentityError(f"User data or output cannot be packaged in a release: {path}", code="REL001")


def _tree_files(directory: Path, repo: Path) -> Iterator[Path]:
    """Regular files below one source root; a symlink or user data anywhere in it is an error."""
    for path in directory.rglob("*"):
        if not CACHES.isdisjoint(path.parts):
            continue
        if path.is_symlink():
            raise IdentityError(f"{SYMLINK}: {path}", code="REL001")
        if path.name == ".DS_Store":
            continue
        if unsafe_source_path(path, repo):
            raise _user_data(path)
        if path.is_file():
            yield path


def _public_files(repo: Path) -> Iterator[Path]:
    for name in PUBLIC_FILES:
        path = repo / name
        if path.is_symlink():
            raise IdentityError(f"{SYMLINK}: {path}", code="REL001")
        if path.is_file():
            if repo not in path.resolve().parents:
                raise IdentityError(f"Source is outside the release repository: {path}", code="REL001")
            yield path


def compatibility_script_sources(repo: Path, files: dict[str, str]) -> dict[str, str]:
    """Validate tracked script mirrors and return their authoritative copy sources."""
    copies: dict[str, str] = {}
    for relative in files:
        declaration = PurePosixPath(relative)
        if (
            len(declaration.parts) != 3
            or declaration.parts[0] != "modules"
            or declaration.name != "compatibility-scripts.json"
        ):
            continue
        if declaration.as_posix() != relative or ".." in declaration.parts:
            raise ValueError(f"Invalid script compatibility declaration path: {relative}")
        for legacy, source in _script_mapping(repo, relative).items():
            target = _script_path(legacy, ("workflow", "scripts"))
            local = _script_path(source, ("scripts",))
            if target is None or local is None:
                raise ValueError(f"Invalid script compatibility path in {relative}: {legacy!r}")
            owner = (declaration.parent / local).as_posix()
            if legacy in copies or legacy not in files or owner not in files:
                raise ValueError(f"Missing or repeated script compatibility path: {legacy} -> {owner}")
            if files[legacy] != files[owner]:
                raise ValueError(f"Script mirror bytes differ from their owner: {legacy} -> {owner}")
            copies[legacy] = owner
    return copies


def _script_mapping(repo: Path, relative: str) -> dict:
    """Read one declaration file: old script path -> path of the module's own script."""

    def unique_mapping(pairs: list[tuple[str, Any]]) -> dict:
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("duplicate compatibility path")
        return result

    try:
        mapping = json.loads((repo / relative).read_bytes(), object_pairs_hook=unique_mapping)
    except (OSError, ValueError) as exc:
        raise ValueError(f"Unreadable script compatibility declaration: {relative}: {exc}") from exc
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError(f"Expected a nonempty script compatibility mapping: {relative}")
    return mapping


def _script_path(value: object, prefix: tuple[str, ...]) -> PurePosixPath | None:
    """``value`` as a normalized Python file path below ``prefix``, or None when it is not one."""
    if not isinstance(value, str) or any(char in value for char in ("\\", "\x00", "\r", "\n")):
        return None
    path = PurePosixPath(value)
    if (
        path.as_posix() != value
        or ".." in path.parts
        or path.suffix != ".py"
        or path.parts[: len(prefix)] != prefix
        or len(path.parts) <= len(prefix)
    ):
        return None
    return path


def release_inventory(repo: Path) -> tuple[dict[str, str], dict[str, str]]:
    """Return the exact lock inventory and the validated copy source for each mirror."""
    repo = Path(repo).resolve()
    files = {path.relative_to(repo).as_posix(): file_hash(path) for path in source_files(repo)}
    try:
        mirrors = compatibility_script_sources(repo, files)
    except ValueError as exc:
        raise IdentityError(str(exc), code="REL003") from exc
    return files, mirrors


def create_release(repo: str | Path, destination: str | Path) -> Path:
    """Copy the sources of ``repo`` into ``destination/RELEASE_ID``, verified and read-only."""
    repo = Path(repo).resolve()
    destination = Path(destination).resolve()
    if destination == repo or repo in destination.parents:
        raise IdentityError("Release destination must be outside the source repository", code="REL002")
    for root in PUBLIC_ROOTS:
        if (repo / root).is_symlink():
            raise IdentityError(f"{SYMLINK}: {repo / root}", code="REL001")
    for required in ("workflow/Snakefile", "scripts/pipeline.py"):
        if not (repo / required).is_file():
            raise IdentityError(f"Required release source missing: {required}", code="REL003")
    files, mirrors = release_inventory(repo)
    if not files:
        raise IdentityError("No execution sources to freeze", code="REL003")
    release_id = digest(files)
    output = destination / release_id
    if output.exists():
        verify_release(output)
        return output
    destination.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".preparing-", dir=destination))
    try:
        _copy_sources(repo, staging, files, mirrors)
        atomic_json(staging / "release.json", {"schema_version": 1, "release_id": release_id, "files": files})
        verify_release(staging)
        _publish(staging, output)
        return output
    except BaseException:
        if staging.exists():
            shutil.rmtree(staging)
        raise


def _copy_sources(repo: Path, staging: Path, files: dict[str, str], mirrors: dict[str, str]) -> None:
    """Copy every file and check its hash; a script mirror is copied from its owner."""
    for relative, expected in files.items():
        target = staging / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if relative in mirrors and file_hash(repo / relative) != expected:
            raise IdentityError(f"Script mirror changed during freeze: {relative}", code="REL003")
        shutil.copyfile(repo / mirrors.get(relative, relative), target)
        if file_hash(target) != expected:
            raise IdentityError(f"Source changed during freeze: {relative}", code="REL003")


def _publish(staging: Path, output: Path) -> None:
    """Move the prepared tree into place, or keep the identical release another process just made."""
    try:
        staging.rename(output)
    except OSError:
        if not output.is_dir():
            raise
        verify_release(output)
        shutil.rmtree(staging)
    set_release_times(output)
    for path in output.rglob("*"):
        if path.is_file():
            path.chmod(0o444)


def verify_release(repo: str | Path) -> dict:
    repo = Path(repo).resolve()
    try:
        record = json.loads((repo / "release.json").read_text())
    except (OSError, ValueError) as exc:
        raise IdentityError(
            "Execution requires a frozen release; use pipeline.py release/run", code="REL004"
        ) from exc
    if record.get("schema_version") != 1 or digest(record.get("files", {})) != record.get("release_id"):
        raise IdentityError("Invalid release manifest", code="REL004")
    for relative, expected in record["files"].items():
        path = repo / relative
        if path.is_symlink() or not path.is_file() or repo not in path.resolve().parents:
            raise IdentityError(f"Unsafe or missing release source: {relative}", code="REL004")
        if file_hash(path) != expected:
            raise IdentityError(f"Release source modified: {relative}", code="REL004")
    try:
        compatibility_script_sources(repo, record["files"])
    except ValueError as exc:
        raise IdentityError(str(exc), code="REL004") from exc
    extra = {str(p.relative_to(repo)) for p in source_files(repo)} - set(record["files"])
    if extra:
        raise IdentityError(f"Unexpected execution files in release: {sorted(extra)}", code="REL004")
    return record
