"""Run-level destinations and platform requirements declared by modules."""

from __future__ import annotations

from functools import cache
from pathlib import Path

from control.modules import describe, module_dirs

REPO = Path(__file__).resolve().parents[3]


@cache
def declared_layout(repo: Path) -> dict[str, dict]:
    records = {}
    roots = set()
    for directory in module_dirs(repo):
        declaration = describe(directory).get("run_layout")
        if declaration is None:
            continue
        root, page = declaration["root"], declaration["page"]
        if (
            root in roots
            or Path(root).name != root
            or root in {"", ".", ".."}
            or Path(page).name != page
            or page in {"", ".", ".."}
            or not isinstance(declaration["portable"], bool)
        ):
            raise ValueError(f"{directory.name}: invalid run layout")
        roots.add(root)
        records[directory.name] = declaration
    return records


def layout(repo: str | Path = REPO) -> dict[str, dict]:
    return declared_layout(Path(repo).resolve()) or declared_layout(REPO)


def output_owners(repo: str | Path = REPO) -> dict[str, str]:
    return {item["root"]: name for name, item in layout(repo).items()}


def landing_page(repo: str | Path = REPO) -> Path:
    records = layout(repo)
    if len(records) != 1:
        raise ValueError("The workflow needs one declared landing page")
    record = next(iter(records.values()))
    return Path(record["root"]) / record["page"]
