"""Compatibility entry for the declared landing page renderer."""

from __future__ import annotations

import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from control.module_api import load_api  # noqa: E402

entry = load_api(Path(__file__).resolve().parents[3], "run_landing_renderer")
globals().update({name: value for name, value in vars(entry).items() if not name.startswith("_")})
if __name__ == "__main__":
    entry.main()
