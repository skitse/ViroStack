"""Load ordered data from module owners, with the installed records for older releases."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from control.modules import discover

REPO = Path(__file__).resolve().parents[3]


def _declared(descriptions: list[dict], field: str) -> dict[str, tuple[str, dict]] | None:
    records, positions = {}, set()
    configured = False
    for module in descriptions:
        if field not in module:
            continue
        configured = True
        entries = module[field]
        owner = module["name"]
        if not isinstance(entries, dict):
            raise ValueError(f"{owner}: {field} must be a mapping")
        for name, spec in entries.items():
            if not isinstance(name, str) or not name or not isinstance(spec, dict):
                raise ValueError(f"{owner}: {field} needs named records")
            order = spec.get("order")
            if name in records or type(order) is not int or order < 1 or order in positions:
                raise ValueError(f"{owner}: {field}.{name} needs a unique name and positive order")
            positions.add(order)
            records[name] = (owner, spec)
    return dict(sorted(records.items(), key=lambda item: item[1][1]["order"])) if configured else None


def ordered_owner_data(
    repo: str | Path, field: str, *, descriptions: list[dict] | None = None
) -> dict[str, tuple[str, dict]]:
    """Read one table and fall back only when the older checkout has no declarations."""
    root = Path(repo).resolve()
    registry = root / "workflow/scripts/control/owner_declarations.py"
    if root != REPO and registry.parent.is_dir() and not registry.is_file():
        return _declared(discover(REPO), field) or {}
    values = _declared(discover(root) if descriptions is None else descriptions, field)
    if values is None and root != REPO:
        values = _declared(discover(REPO), field)
    return {} if values is None else values


def ordered_owner_sources(
    repo: str | Path, field: str, relative: str
) -> Iterator[tuple[str, dict, Path, Path]]:
    """Resolve ordered declarations and the installed implementation of each."""
    root = Path(repo).resolve() / "modules"
    records = _declared(discover(root.parent), field) or {}
    for name, (owner, record) in records.items():
        directory = (root / owner).resolve()
        source = (directory / relative).resolve()
        if not directory.is_relative_to(root) or not source.is_relative_to(directory) or not source.is_file():
            raise ValueError(f"{owner}: missing or invalid implementation for {field}.{name}")
        yield name, record, directory / "module.yaml", source
