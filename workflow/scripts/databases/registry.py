"""Preparation recipes: the registry a checkout ships, joined with those of its module directories."""

from __future__ import annotations

import re
from pathlib import Path, PurePosixPath

import yaml

from control.modules import SHIPPED_REGISTRY, module_files


PATH_KEYS = ("archive_name", "build_input", "build_output")


class ResourceError(ValueError):
    """A resource is absent, incomplete, incompatible, or unsafe to prepare."""


def load_registry(path: Path) -> dict:
    """Resources of a registry file. The registry a checkout ships also gets the recipes of its
    modules added as directories (``modules/<name>/databases.yaml``, same format); a resource name
    defined twice is an error. A project's own registry file is read as it is."""
    path = Path(path)
    resources = read_registry_file(path)
    ranked = {}
    for extra in module_registries(path):
        recipes = read_registry_file(extra)
        module = yaml.safe_load((extra.parent / "module.yaml").read_text())
        order = module.get("database_order", {})
        if not isinstance(order, dict) or not order.keys() <= recipes.keys():
            raise ResourceError(f"{extra}: database_order names unknown recipes")
        for name, spec in recipes.items():
            if name in resources:
                raise ResourceError(f"{extra}: resource {name} is already defined; resource names are unique")
            resources[name] = spec
            if name in order:
                rank = order[name]
                if type(rank) is not int or rank < 1 or rank in ranked:
                    raise ResourceError(f"{extra}: resource {name} needs a unique positive order")
                ranked[rank] = name
    first = [ranked[rank] for rank in sorted(ranked)]
    resources = {
        name: resources[name] for name in (*first, *(name for name in resources if name not in first))
    }
    return resources


def module_registries(path: Path) -> list[Path]:
    """Module recipe files joined to ``path`` when it is a checkout's shipped registry."""
    resolved = path.resolve()
    repo = resolved.parents[2] if len(resolved.parents) > 2 else resolved.parent
    if resolved != (repo / SHIPPED_REGISTRY).resolve() or not (repo / "workflow").is_dir():
        return []
    return module_files(repo, "databases.yaml")


def read_registry_file(path: Path) -> dict:
    data = yaml.safe_load(path.read_text())
    if not isinstance(data, dict) or data.get("schema_version") != 1:
        raise ResourceError(f"Resource registry requires schema_version: 1 ({path})")
    resources = data.get("resources")
    if not isinstance(resources, dict):
        raise ResourceError(f"Resource registry requires a resources mapping ({path})")
    for name, spec in resources.items():
        _check_entry(name, spec)
    return resources


def _check_entry(name: str, spec: object) -> None:
    if not re.fullmatch(r"[a-z][a-z0-9_-]*", name) or not isinstance(spec, dict):
        raise ResourceError(f"Invalid resource entry: {name}")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", str(spec.get("version", ""))):
        raise ResourceError(f"{name}: a fixed safe version label is required")
    expected = spec.get("expected")
    if not isinstance(expected, list) or not expected or not all(isinstance(item, str) for item in expected):
        raise ResourceError(f"{name}: explicit expected files are required")
    for value in (*expected, *(spec[key] for key in PATH_KEYS if key in spec)):
        relative_path(value)
    if spec.get("sha256") and not re.fullmatch(r"[0-9a-f]{64}", spec["sha256"]):
        raise ResourceError(f"{name}: sha256 must be 64 lowercase hexadecimal characters")


def relative_path(value: str) -> Path:
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ResourceError(f"Unsafe resource-relative path: {value}")
    return Path(*path.parts)
