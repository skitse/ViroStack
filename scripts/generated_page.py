"""Write a generated page, or say that the committed one is stale; shared by the scripts that generate docs.

``--check`` never writes: scripts/check.py runs every generator with it, and a check that repaired the
page would pass on a stale one.
"""

from __future__ import annotations

import sys
from pathlib import Path


def write_or_check(target: Path, text: str, command: str, argv: list[str]) -> int:
    """Exit code of a generator called with ``argv``: writes ``target``, or compares it with ``--check``."""
    if argv == ["--check"]:
        if not target.is_file() or target.read_text(encoding="utf-8") != text:
            print(f"{target} is stale; run: {command}", file=sys.stderr)
            return 1
        return 0
    if argv:
        print(f"usage: {command} [--check]", file=sys.stderr)
        return 2
    target.write_text(text, encoding="utf-8")
    print(target)
    return 0
