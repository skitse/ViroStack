"""Ordered delivery declarations from module-owned manifests."""

from __future__ import annotations

from collections.abc import Container
from pathlib import Path, PurePosixPath
from typing import Any

from control.modules import discover

REPO = Path(__file__).resolve().parents[3]


def _relative(value: Any) -> PurePosixPath:
    if not isinstance(value, str) or not value.strip() or not value.isprintable() or "\\" in value:
        raise ValueError(f"Unsafe delivery path: {value!r}")
    path = PurePosixPath(value)
    if path.is_absolute() or not path.parts or ".." in path.parts or path.as_posix() != value:
        raise ValueError(f"Unsafe delivery path: {value!r}")
    return path


def delivery_name(relative: str) -> str:
    path = _relative(relative)
    if len(path.parts) < 3 or path.parts[0] != "results":
        raise ValueError(f"Delivery source must be inside a module's results: {relative!r}")
    return "__".join(path.parts[1:])


def delivery_source(run: str | Path, relative: str) -> Path:
    delivery_name(relative)
    run = Path(run).resolve()
    path = run / relative
    if not path.resolve().is_relative_to(run / "results"):
        raise ValueError(f"Delivery source resolves outside the run's results: {relative!r}")
    return path


def declared_deliveries(repo: str | Path) -> tuple[str, ...] | None:
    """Return the ordered paths, or None if this checkout predates declarations."""
    modules = [module for module in discover(Path(repo)) if "deliver" in module]
    if not modules:
        return None
    ranked: dict[int, str] = {}
    unranked: list[str] = []
    destinations: set[str] = set()
    for module in modules:
        name, entries = module["name"], module["deliver"]
        if not isinstance(entries, list):
            raise ValueError(f"{name}: deliver must list relative files")
        for item in entries:
            raw, order = _entry(name, item, ranked)
            path = f"results/{name}/{_relative(raw)}"
            target = delivery_name(path)
            if target in destinations:
                raise ValueError(f"{name}: duplicate flattened delivery name {target!r}")
            destinations.add(target)
            if order is None:
                unranked.append(path)
            else:
                ranked[order] = path
    return (*[ranked[order] for order in sorted(ranked)], *unranked)


def _entry(name: str, item: Any, ranked: Container[int]) -> tuple[Any, int | None]:
    """(declared path, its position or None) of one ``deliver`` entry."""
    if isinstance(item, str):
        return item, None
    if not isinstance(item, dict) or set(item) != {"path", "order"}:
        raise ValueError(f"{name}: invalid deliver entry {item!r}")
    order = item["order"]
    if type(order) is not int or order < 1 or order in ranked:
        raise ValueError(f"{name}: expected a distinct positive delivery order, found {order!r}")
    return item["path"], order


def supplementary_paths(repo: str | Path, *, fallback: str | Path = REPO) -> tuple[str, ...]:
    """Use the selected checkout's registry, or the installed one for a legacy checkout."""
    paths = declared_deliveries(repo)
    if paths is None and Path(repo).resolve() != Path(fallback).resolve():
        paths = declared_deliveries(fallback)
    return () if paths is None else paths
