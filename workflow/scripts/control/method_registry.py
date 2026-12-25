"""Gather published software labels and citation metadata from module owners."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from control.modules import describe, module_dirs


def manifest_paragraph(filename: str | Path) -> Callable[..., str | None]:
    """Use the same module-owned paragraph in installed and archived releases."""
    owner = describe(Path(filename).resolve().parent)
    text = None if owner.get("method_paragraph") is False else owner["methods"].strip()

    def paragraph(
        settings: dict, named: Callable[[str], str], run: Any, source_run: Path | None = None
    ) -> str | None:
        return text

    return paragraph


def load_method_registry(
    repo: str | Path,
) -> tuple[dict[str, tuple], dict[str, str], dict[str, str], dict[str, list[str]], str | None]:
    ordered, citations, prefixes, extras, protocol = {}, {}, {}, {}, None
    seen = set()
    for directory in module_dirs(repo):
        owner = describe(directory)
        for name, record in owner.get("method_tools", {}).items():
            position, display = record["order"], record["display"]
            if (
                name in seen
                or position in ordered
                or type(position) is not int
                or position < 1
                or not isinstance(display, list)
                or len(display) != 3
            ):
                raise ValueError(f"{directory.name}: invalid or repeated software declaration {name!r}")
            ordered[position] = (name, tuple(display))
            seen.add(name)
            if "version_prefix" in record:
                prefixes[name] = record["version_prefix"]
            if "extra_citations" in record:
                extras[name] = record["extra_citations"]
            if "protocol" in record:
                if protocol is not None:
                    raise ValueError("Software protocol description was declared twice")
                protocol = record["protocol"]
        for name, citation in owner.get("database_citations", {}).items():
            if name in citations:
                raise ValueError(f"Database citation repeated for {name}")
            citations[name] = citation
    tools = dict(ordered[rank] for rank in sorted(ordered))
    return tools, citations, prefixes, extras, protocol
