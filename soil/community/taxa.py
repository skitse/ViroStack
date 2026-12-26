"""Names of features for sentences and figures."""

from __future__ import annotations

import pandas as pd

import community as c

LONG = 16  # an id of more letters (a hash, a sequence) is cut


def called(feature: str, taxonomy: pd.DataFrame | None = None) -> str:
    """``Bacillus (OTU012)``: the most precise name the taxonomy table has, and the id."""
    short = feature if len(feature) <= LONG else f"{feature[: LONG - 4]}…"
    if taxonomy is not None and feature in taxonomy.index:
        known = [name for name in taxonomy.loc[feature] if name not in c.MISSING]
        if known and known[-1] != feature:
            return f"{known[-1]} ({short})"
    return short
