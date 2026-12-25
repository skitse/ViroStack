"""Load a compatibility Python API from its owner declaration."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType


def owner_declarations(
    repo: str | Path, name: str, manifest: str = "python-apis.json"
) -> tuple[tuple[Path, Path], ...]:
    root = Path(repo).resolve()
    targets = []
    for declaration in sorted((root / "modules").glob(f"*/{manifest}")):
        if not declaration.resolve().is_relative_to(
            declaration.parent
        ) or not declaration.parent.resolve().is_relative_to(root):
            raise ValueError(f"{declaration}: Python API declaration escapes the checkout")
        path = json.loads(declaration.read_text()).get(name)
        if not path:
            continue
        target = (declaration.parent / path).resolve()
        if not target.is_relative_to(declaration.parent.resolve()) or not target.is_file():
            raise ValueError(f"{declaration}: invalid Python API path for {name}")
        targets.append((declaration, target))
    return tuple(targets)


def owner_declaration(repo: str | Path, name: str) -> tuple[Path, Path]:
    targets = owner_declarations(repo, name)
    if len(targets) != 1:
        raise ImportError(f"Expected exactly one owner for {name}, found {len(targets)}")
    return targets[0]


def load_owner(repo: str | Path, name: str) -> ModuleType:
    _, path = owner_declaration(repo, name)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    previous = sys.modules.get(name)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        if previous is not None:
            sys.modules[name] = previous
        else:
            sys.modules.pop(name, None)
        raise
    return module
