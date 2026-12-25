"""Disk preflight before run/resume: refuse only when free space is obviously too small.

Required space is the larger of a floor and a multiple of the paired-read input size. Both can be
set per command line session with VIROME_MIN_FREE_GB and VIROME_DISK_FACTOR.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import TYPE_CHECKING

from control.config import ConfigError

if TYPE_CHECKING:
    from control.config import Context


GIB = 1024**3
DEFAULT_FLOOR_GIB = 2.0
DEFAULT_FACTOR = 2.0
FLOOR_ENV = "VIROME_MIN_FREE_GB"
FACTOR_ENV = "VIROME_DISK_FACTOR"


def number_from_env(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be a number, got {raw!r}", code="DSK001") from exc
    if value < 0:
        raise ConfigError(f"{name} must not be negative, got {raw!r}", code="DSK001")
    return value


def read_bytes(ctx: Context) -> int:
    """Total size of the paired read files the enabled modules consume."""
    total = 0
    for item in ctx.input_paths:
        path = Path(item)
        if path.is_file() and path.name.endswith((".fq", ".fastq", ".fq.gz", ".fastq.gz")):
            total += path.stat().st_size
    return total


def existing_ancestor(path: Path) -> Path:
    path = Path(path)
    while not path.exists() and path != path.parent:
        path = path.parent
    return path


def required_bytes(ctx: Context) -> int:
    floor = number_from_env(FLOOR_ENV, DEFAULT_FLOOR_GIB) * GIB
    factor = number_from_env(FACTOR_ENV, DEFAULT_FACTOR)
    return int(max(floor, factor * read_bytes(ctx)))


def disk_errors(ctx: Context) -> list[ConfigError]:
    """One problem per distinct filesystem holding the run directory or its work/tmp."""
    need = required_bytes(ctx)
    factor = number_from_env(FACTOR_ENV, DEFAULT_FACTOR)
    problems: list[ConfigError] = []
    seen: set[int] = set()
    for label, target in (("run directory", ctx.run), ("job TMPDIR", Path(ctx.work("tmp")))):
        anchor = existing_ancestor(target)
        device = anchor.stat().st_dev
        if device in seen:
            continue
        seen.add(device)
        free = shutil.disk_usage(anchor).free
        if free < need:
            message = (
                f"{label} {target} has {free / GIB:.1f} GiB free on {anchor}, "
                f"but about {need / GIB:.1f} GiB is needed (floor or {factor:g}x "
                f"the read input); a long job would fail late with 'No space left on device'"
            )
            problems.append(ConfigError(message, code="DSK001"))
    return problems
