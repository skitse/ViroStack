#!/usr/bin/env python3
"""Regenerate docs/usage/errors.md from the control-plane error registry; --check only compares."""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "workflow/scripts"))
from control.errors import render_markdown  # noqa: E402
from generated_page import write_or_check  # noqa: E402

TARGET = REPO / "docs/usage/errors.md"


def main(argv: list[str] | None = None) -> int:
    words = sys.argv[1:] if argv is None else argv
    return write_or_check(TARGET, render_markdown(), "python scripts/generate_error_docs.py", words)


if __name__ == "__main__":
    raise SystemExit(main())
