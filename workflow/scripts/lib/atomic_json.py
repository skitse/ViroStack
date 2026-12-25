"""Write JSON artifacts with an atomic replacement in the destination directory."""

from __future__ import annotations

import json
from pathlib import Path
import uuid
from typing import Any


def atomic_json(path: str | Path, data: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)
