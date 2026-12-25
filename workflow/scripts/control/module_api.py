"""Resolve an API provided by exactly one module in an installed checkout."""

from __future__ import annotations

from pathlib import Path
from types import ModuleType

from control.module_hooks import load_hooks
from control.modules import describe, module_dirs


def load_api(repo: str | Path, name: str) -> ModuleType:
    root = Path(repo).resolve()
    matches = []
    for directory in module_dirs(root):
        if not directory.resolve().is_relative_to(root):
            raise ValueError(f"{directory}: module escapes the checkout")
        declaration = describe(directory).get("controller_apis", {})
        if name not in declaration:
            continue
        entry = (directory / declaration[name]).resolve()
        if not entry.is_relative_to(directory.resolve()) or not entry.is_file():
            raise ValueError(f"{directory}: invalid API entry for {name!r}")
        matches.append(entry)
    if len(matches) != 1:
        raise ValueError(f"Expected one module to supply {name!r}, found {len(matches)}")
    return load_hooks(matches[0])
