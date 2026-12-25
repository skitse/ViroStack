"""Publish saved report files after their writer has finished."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory


@contextmanager
def stage_report(out: Path, status_name: str) -> Iterator[Path]:
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".report-", dir=out) as directory:
        stage = Path(directory)
        yield stage
        receipt = stage / status_name
        if not receipt.is_file():
            raise ValueError(f"Report writer did not finish {status_name}")
        for path in sorted(stage.iterdir()):
            if path != receipt:
                path.replace(out / path.name)
        receipt.replace(out / receipt.name)
