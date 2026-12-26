"""Settings as the user typed them: the right kind of value, or a sentence that says what is wrong."""

from __future__ import annotations

import math
from typing import Any, Sequence

import community as c


def whole(settings: dict[str, Any], name: str, least: int = 1, most: int | None = None) -> int:
    """A whole number between ``least`` and ``most``."""
    value = settings[name]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value != int(value):
        raise c.TableError(f"setting {name} must be a whole number, not {value!r}")
    if value < least or (most is not None and value > most):
        limits = f"at least {least}" if most is None else f"between {least} and {most}"
        raise c.TableError(f"setting {name} must be {limits}, not {value!r}")
    return int(value)


def number(settings: dict[str, Any], name: str, least: float = -math.inf, most: float = math.inf) -> float:
    """A number between ``least`` and ``most``."""
    value = settings[name]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise c.TableError(f"setting {name} must be a number, not {value!r}")
    if not least <= value <= most:
        raise c.TableError(f"setting {name} must lie between {least} and {most}, not {value!r}")
    return float(value)


def choice(settings: dict[str, Any], name: str, allowed: Sequence[str]) -> str:
    """One of the ``allowed`` words."""
    value = settings[name]
    if value not in allowed:
        raise c.TableError(f"setting {name} must be one of {', '.join(allowed)}, not {value!r}")
    return value


def column(settings: dict[str, Any], name: str) -> str | None:
    """The name of a column, or None when it was not given."""
    value = settings[name]
    return None if value is None else str(value)
