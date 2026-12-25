"""Find Context extension methods in module directories, then import them on demand."""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import sys
from functools import cache
from pathlib import Path
from types import MethodType, ModuleType
from typing import Any, Protocol

from control.errors import ConfigError
from control.modules import configuration_records, discover, module_dirs

REPO = Path(__file__).resolve().parents[3]


class HookContext(Protocol):
    """What a hook lookup reads from ``control.config.Context``."""

    repo: Path
    _modules: dict[str, dict]


@cache
def hook_paths(repo: Path) -> dict[str, Path]:
    """Index public top-level hook functions without importing any module code."""
    paths: dict[str, Path] = {}
    for directory in module_dirs(repo):
        path = directory / "hooks.py"
        if not path.is_file():
            continue
        if not directory.resolve().is_relative_to(repo) or not path.resolve().is_relative_to(
            directory.resolve()
        ):
            raise ValueError(f"Module hooks must be inside their module: {path}")
        syntax = ast.parse(path.read_bytes(), filename=str(path))
        for node in syntax.body:
            if not isinstance(node, ast.FunctionDef) or node.name.startswith("_"):
                continue
            if node.name in paths:
                raise ValueError(
                    f"Context hook {node.name!r} is declared in both {paths[node.name]} and {path}"
                )
            paths[node.name] = path
    return paths


@cache
def load_hooks(path: Path) -> ModuleType:
    identity = hashlib.sha256(str(path).encode()).hexdigest()[:12]
    name = f"_virostack_hooks_{path.parent.name}_{identity}"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot load module hooks from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


@cache
def archived_context_methods(repo: Path) -> frozenset[str] | None:
    """Read the methods provided by an earlier Context without importing its code."""
    source = repo / "workflow/scripts/control/config.py"
    if not source.is_file():
        return None
    tree = ast.parse(source.read_bytes(), filename=str(source))
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "Context":
            return frozenset(item.name for item in node.body if isinstance(item, ast.FunctionDef))
    return None


def bind_hook(context: HookContext, name: str) -> MethodType:
    """Bind a method to the Context for the requested checkout or frozen release."""
    repo = object.__getattribute__(context, "repo")
    if repo != REPO:
        archived = archived_context_methods(repo)
        if archived is None or name in archived:
            source = compatibility_export_paths(REPO, "context").get(name)
            if source is not None:
                return MethodType(getattr(load_hooks(source), name), context)
    path = hook_paths(repo).get(name)
    if path is None:
        raise AttributeError(name)
    return MethodType(getattr(load_hooks(path), name), context)


@cache
def compatibility_export_paths(repo: Path, namespace: str) -> dict[str, Path]:
    """Index declared public aliases without loading their owner modules."""
    paths = {}
    for module in discover(repo):
        declarations = module.get("compatibility_exports", {})
        if not isinstance(declarations, dict):
            raise ValueError(f"{module['name']}: compatibility_exports must be a mapping")
        record = declarations.get(namespace)
        if record is None:
            continue
        if not isinstance(record, dict) or set(record) != {"source", "names"}:
            raise ValueError(f"{module['name']}: a compatibility export needs source and names")
        source, names = record["source"], record["names"]
        if not isinstance(source, str) or Path(source).name != source or Path(source).suffix != ".py":
            raise ValueError(f"{module['name']}: compatibility source must be a Python file in its owner")
        directory = module["dir"].resolve()
        path = (directory / source).resolve()
        if (
            not directory.is_relative_to(repo.resolve())
            or not path.is_file()
            or not path.is_relative_to(directory)
        ):
            raise ValueError(f"{module['name']}: missing or unsafe compatibility source {source}")
        if not isinstance(names, list) or not names:
            raise ValueError(f"{module['name']}: compatibility names must be a nonempty list")
        for name in names:
            if not isinstance(name, str) or not name.isidentifier() or name.startswith("_") or name in paths:
                raise ValueError(f"{module['name']}: invalid or duplicate compatibility name {name!r}")
            paths[name] = path
    return paths


def compatibility_export(repo: Path, namespace: str, name: str) -> Any:
    """Load a previously published symbol from its owner."""
    path = compatibility_export_paths(repo, namespace).get(name)
    if path is None:
        raise AttributeError(name)
    return getattr(load_hooks(path), name)


def run_configuration_hooks(
    context: HookContext, descriptions: list[dict], inherited: list[dict], phase: str
) -> None:
    """Run the selected owner callback at a known configuration phase."""
    roots = (context.repo, REPO)
    for name, owner in configuration_records(descriptions, inherited, "configuration_hooks").items():
        if name not in context._modules:
            continue
        callbacks = owner["configuration_hooks"]
        if not isinstance(callbacks, dict):
            raise ConfigError(f"{name}: configuration_hooks must be a mapping", code="CFG006")
        callback = callbacks.get(phase)
        if callback is None:
            continue
        path = (owner["dir"] / "hooks.py").resolve()
        if (
            not isinstance(callback, str)
            or not callback.isidentifier()
            or not path.is_file()
            or not path.is_relative_to(owner["dir"].resolve())
            or not any(owner["dir"].resolve().is_relative_to(root) for root in roots)
        ):
            raise ConfigError(f"{name}: invalid configuration callback for {phase}", code="CFG006")
        hook = getattr(load_hooks(path), callback, None)
        if not callable(hook):
            raise ConfigError(f"{name}: missing configuration callback {callback}", code="CFG006")
        hook(context)
