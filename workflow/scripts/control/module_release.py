"""Freeze explicitly supplied local module source without changing the checkout."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import yaml

from control import lock
from control.identity import IdentityError, file_hash
from control.module_checks import check_module
from control.modules import NAME, all_rule_files, builtin_names, discover, rule_bodies
from control.release import create_release, source_files, verify_release
from control.stages import load_stages


# Never part of a module's source: version control, credentials, caches and run state.
NOT_SOURCE = (
    ".git",
    ".DS_Store",
    ".env",
    ".env.*",
    ".snakemake",
    ".venv",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
)


def release_with_modules(repo: Path, destination: Path, modules: list[Path]) -> Path:
    """Copy trusted local source into modules/ and use the ordinary release manifest."""
    repo, destination = Path(repo).resolve(), Path(destination).resolve()
    if destination.is_relative_to(repo):
        raise IdentityError("Release destination must be outside the source repository", code="REL002")
    base_paths, base_manifest = source_inventory(repo)
    with tempfile.TemporaryDirectory(prefix="virostack-module-release-") as temp:
        staged = Path(temp).resolve()
        copy_source(base_paths, base_manifest, staged)
        builtin = builtin_names(staged)
        added = {add_module(module, staged, destination, builtin) for module in modules}
        # Enforce the same separation from symlinks, data and run state before reading copied YAML.
        source_files(staged)
        verify_modules(staged, added, builtin)
        return create_release(staged, destination)


def source_inventory(repo: Path) -> tuple[dict[str, Path], dict[str, str]]:
    """(relative path -> file, relative path -> hash) of a checkout or a verified frozen release."""
    paths = {str(path.relative_to(repo)): path for path in source_files(repo)}
    if not (repo / "release.json").is_file():
        return paths, {name: file_hash(path) for name, path in paths.items()}
    manifest = verify_release(repo)["files"]
    if paths.keys() != manifest.keys():
        raise IdentityError("Frozen source inventory changed while copying", code="REL004")
    return paths, manifest


def copy_source(paths: dict[str, Path], manifest: dict[str, str], staged: Path) -> None:
    for relative, path in paths.items():
        target = staged / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        if file_hash(target) != manifest[relative]:
            raise IdentityError(f"Release source changed while copying: {relative}", code="REL003")


def add_module(module: Path, staged: Path, destination: Path, builtin: tuple[str, ...]) -> Path:
    """Copy one local module directory into the staged source; its place there."""
    module = module.expanduser()
    if module.is_symlink() or not module.is_dir():
        raise IdentityError(f"Expected a local module directory, not a link: {module}", code="CFG017")
    module = module.resolve()
    if destination.is_relative_to(module):
        raise IdentityError(f"Release destination must be outside module source {module}", code="REL002")
    if staged.is_relative_to(module):
        raise IdentityError(f"Expected a dedicated module source directory: {module}", code="CFG017")
    if not NAME.fullmatch(module.name) or module.name in builtin:
        raise IdentityError(f"Invalid or reserved module directory name: {module.name}", code="CFG017")
    target = staged / "modules" / module.name
    if target.exists():
        raise IdentityError(f"More than one module named {module.name}", code="CFG017")
    shutil.copytree(module, target, symlinks=True, ignore=shutil.ignore_patterns(*NOT_SOURCE))
    return target


def verify_modules(repo: Path, added: set[Path], builtin: tuple[str, ...]) -> None:
    from control.reuse_table import load_table

    try:
        modules = builtin + tuple(item["name"] for item in discover(repo, builtin))
        stages = [name for name, _ in load_stages(repo, modules)]
        issues = [
            f"modules/{directory.name}: {issue}"
            for directory in sorted(added)
            for issue in check_module(directory, repo, stages, builtin)
        ]
        by_rule: dict[str, set[Path]] = {}
        for rules in all_rule_files(repo):
            for name, _ in rule_bodies(rules.read_text()):
                by_rule.setdefault(name, set()).add(rules)
        reserved = {"all", *(f"stage_{stage}" for stage in stages)}
        for name, files in sorted(by_rule.items()):
            from_module = any(file.parent in added for file in files)
            if from_module and name in reserved:
                issues.append(f"Rule name {name} is reserved by the workflow")
            elif from_module and len(files) > 1:
                listed = ", ".join(str(path.relative_to(repo)) for path in sorted(files))
                issues.append(f"Rule {name} is defined in {listed}")
        if issues:
            raise ValueError("; ".join(issues))
        load_table(repo)
    except (ValueError, yaml.YAMLError) as exc:
        raise IdentityError(f"Local modules cannot be frozen: {exc}", code="CFG017") from exc


def project_release(repo: Path, project: Path) -> str:
    """Check the packaged release and an existing project lock before init writes files."""
    release_id = package_release_id(repo)
    path = project / lock.LOCK_NAME
    if path.is_file():
        record = lock.read_lock(path)
        if record["release_id"] != release_id:
            raise IdentityError(f"The project lock {path} names a different release", code="LCK006")
    return release_id


def package_release_id(repo: Path) -> str:
    """Verify an explicitly selected package before reading its configuration or rules."""
    try:
        return verify_release(repo)["release_id"]
    except (AttributeError, KeyError, TypeError) as exc:
        raise IdentityError(f"Invalid release manifest in package {repo}", code="REL004") from exc


def install_project_release(repo: Path, project: Path, release_id: str) -> str:
    """Keep a verified module package beside the project so checkout dispatch works."""
    frozen = create_release(repo, lock.releases_of(project))
    if frozen.name != release_id:
        raise IdentityError(f"Module package changed while copying: expected {release_id}", code="REL004")
    path = project / lock.LOCK_NAME
    if path.is_file():
        data = lock.read_lock(path)
        if data["release_id"] != release_id:
            raise IdentityError(f"The project lock {path} names a different release", code="LCK006")
    else:
        data = lock.new_lock(release_id, commit=None)
        path = lock.write_lock(project, data)
    return lock.describe(path, data) + "; keep a copy of this package with the project."
