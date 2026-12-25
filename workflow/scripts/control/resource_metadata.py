"""Module-owned receipt checks and guidance attached to resource identifiers."""

from __future__ import annotations

from functools import cache
from pathlib import Path

from control.module_hooks import load_hooks
from control.modules import discover

REPO = Path(__file__).resolve().parents[3]


@cache
def _metadata(repo: Path) -> dict[str, tuple[str | None, tuple[Path, str] | None]]:
    result = {}
    for module in discover(repo):
        entries = module.get("database_metadata", {})
        if not isinstance(entries, dict):
            raise ValueError(f"{module['name']}: database_metadata must name resources")
        for resource, entry in entries.items():
            if (
                resource in result
                or not isinstance(entry, dict)
                or not entry.keys()
                <= {
                    "licence_note",
                    "receipt_validator",
                }
            ):
                raise ValueError(f"{module['name']}: invalid or duplicate database metadata for {resource!r}")
            note, validator = entry.get("licence_note"), entry.get("receipt_validator")
            if note is not None and (not isinstance(note, str) or not note.strip()):
                raise ValueError(f"{module['name']}: invalid licence note for {resource!r}")
            check = None
            if validator is not None:
                directory = module["dir"].resolve()
                script = directory / "database_receipts.py"
                if (
                    not isinstance(validator, str)
                    or not validator.isidentifier()
                    or not directory.is_relative_to(repo)
                    or not script.is_file()
                    or not script.resolve().is_relative_to(directory)
                ):
                    raise ValueError(f"{module['name']}: invalid receipt validator for {resource!r}")
                check = (script, validator)
            result[resource] = (note, check)
    return result or (_metadata(REPO) if repo != REPO else {})


def licence_notes(repo: str | Path = REPO) -> dict[str, str]:
    return {name: note for name, (note, _) in _metadata(Path(repo).resolve()).items() if note is not None}


def check_database_receipt(repo: str | Path, resource: str, path: Path, files: dict) -> None:
    """Run only the declared check for this resource, in addition to generic verification."""
    _, callback = _metadata(Path(repo).resolve()).get(resource, (None, None))
    if callback is not None:
        script, function = callback
        getattr(load_hooks(script), function)(path, files)
