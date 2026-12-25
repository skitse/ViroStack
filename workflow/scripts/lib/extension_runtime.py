"""Helpers shared by the existing extension operations."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from lib.producer_states import producer_record


def run(argv: Iterable[object], **kwargs: Any) -> subprocess.CompletedProcess:
    print("+", " ".join(map(str, argv)), flush=True)
    return subprocess.run(list(map(str, argv)), check=True, **kwargs)


def state(path: str | Path, status: str, **details: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(producer_record(status, **details), indent=2) + "\n")


def require(path: str | Path) -> Path:
    path = Path(path)
    if not path.is_file() or not path.stat().st_size:
        raise ValueError("Missing or empty tool output: " + str(path))
    return path
