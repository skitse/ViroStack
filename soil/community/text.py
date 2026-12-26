"""Numbers inside sentences."""

from __future__ import annotations

import math
from typing import Iterable, Sequence


def both(zh: str, en: str) -> dict[str, str]:
    return {"zh": zh, "en": en}


def p(value: float) -> str:
    """``p = 0.012`` or ``p < 0.001``."""
    if not math.isfinite(value):
        return "p = NA"
    if value < 0.001:
        return "p < 0.001"
    return f"p = {value:.3f}" if value < 0.1 else f"p = {value:.2f}"


def quoted(name: object, zh: bool = True) -> str:
    """A name with a space in it needs marks to be read as one name."""
    name = str(name)
    if not any(letter.isspace() for letter in name):
        return name
    return f"“{name}”" if zh else f'"{name}"'


def some(parts: Sequence[str], most: int = 8, zh: bool = True) -> str:
    """A list in a sentence; a long one is cut, with its full length."""
    listed = ("、" if zh else ", ").join(parts[:most])
    if len(parts) <= most:
        return listed
    return f"{listed} 等 {len(parts)} 个" if zh else f"{listed} and {len(parts) - most} more"


def names(given: Iterable[object], most: int = 8, zh: bool = True) -> str:
    """``some`` for names out of the user's tables."""
    return some([quoted(name, zh) for name in given], most, zh)
