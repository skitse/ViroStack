"""Load ordered acceptance checks declared by installed module owners."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from control.module_hooks import load_hooks
from control.modules import module_dirs


class _Registry:
    """Checks by declared position, and the names the historical script exposed."""

    def __init__(self) -> None:
        self.ordered: dict[int, Callable] = {}
        self.exports: dict[str, Any] = {}
        self.native: dict[str, Callable] = {}

    def expose(self, name: str, value: Any) -> None:
        if (
            not isinstance(name, str)
            or not name.isidentifier()
            or name.startswith("_")
            or name in self.exports
        ):
            raise ValueError(f"Invalid or duplicate acceptance export {name!r}")
        self.exports[name] = value

    def register(self, entries: Iterable[tuple[int, Callable]]) -> None:
        for position, check in entries:
            if type(position) is not int or position < 0 or position in self.ordered:
                raise ValueError(f"Invalid or duplicate acceptance check position {position!r}")
            if not callable(check):
                raise ValueError(f"Acceptance check at position {position} is not callable")
            self.expose(check.__name__, check)
            self.ordered[position] = check

    def add_module(self, directory: Path, path: Path) -> None:
        """The checks, historical names and completion evidence of one module's acceptance.py."""
        owner = load_hooks(path)
        self.register(getattr(owner, "CHECKS", ()))
        for name, value in getattr(owner, "LEGACY_EXPORTS", {}).items():
            self.expose(name, value)
        for name, value in getattr(owner, "NATIVE_EVIDENCE", {}).items():
            # A module supplies completion evidence only for itself.
            if name != directory.name or not callable(value):
                raise ValueError(f"Invalid native completion evidence {name!r} in {path}")
            self.native[name] = value


def load_checks(
    repo: str | Path, core: Iterable[tuple[int, Callable]], *, required_positions: Iterable[int] = ()
) -> tuple[list[Callable], dict[str, Any]]:
    """Return checks in their declared order and the names exposed by the historical script."""
    root = Path(repo).resolve() / "modules"
    registry = _Registry()
    registry.register(core)
    for directory in module_dirs(repo):
        path = directory / "acceptance.py"
        if not path.is_file():
            continue
        home = directory.resolve()
        if not home.is_relative_to(root) or not path.resolve().is_relative_to(home):
            raise ValueError(f"Acceptance check file must be inside its module: {path}")
        registry.add_module(directory, path)
    ordered, exports = registry.ordered, registry.exports
    if missing := sorted(set(required_positions) - ordered.keys()):
        raise ValueError(f"Acceptance is missing required check positions {missing}")
    exports["NATIVE_EVIDENCE"] = registry.native
    return [ordered[position] for position in sorted(ordered)], exports
