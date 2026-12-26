"""From gene (KO) abundances to steps: reading KO tables, normalising them, and subunits, routes and evidence."""

import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import community as c

TABLE = Path(__file__).with_name("steps.tsv")
KO = re.compile(r"(?<![A-Za-z0-9])K\d{5}(?!\d)")
# Ribosomal proteins that nearly every bacterium and archaeon has once; all are among the 76 universal
# single-copy genes of Manor & Borenstein 2015 Genome Biol. 16:53.
SINGLE_COPY = (
    "K02950 K02992 K02967 K02982 K02986 K02988 K02994 K02996 K02946 K02948 K02952 K02956 K02961 K02965 K02863 "
    "K02886 K02906 K02926 K02931 K02933 K02864 K02867 K02871 K02874 K02876 K02878 K02881 K02890 K02892 K02895"
).split()
WHOLE_TABLE = 1000


def parse(definition):
    """Routes of a step; each is (needed subunits, extra subunits), a subunit being its equivalent KOs.

    ``|`` separates alternative enzymes, ``+`` subunits that belong together, ``-`` subunits that are only
    reported, ``/`` numbers that stand for the same subunit.
    """
    routes = []
    for route in definition.split("|"):
        parts = re.findall(r"([+-]?)([^+-]+)", route)
        needed = [tuple(p.split("/")) for sign, p in parts if sign != "-"]
        extra = [tuple(p.split("/")) for sign, p in parts if sign == "-"]
        routes.append((needed, extra))
    return routes


def read_steps():
    frame = pd.read_csv(TABLE, sep="\t", dtype=str, keep_default_na=False)
    return frame.set_index("step", drop=False)


def by_ko(table):
    """(KO x samples, total of every sample, rows without a KO number); a row naming several KOs counts for each."""
    found = [list(dict.fromkeys(KO.findall(str(name)))) for name in table.index]
    without = [name for name, ids in zip(table.index, found) if not ids]
    if len(without) == len(table):
        raise c.TableError(
            f"no KEGG number (K and five digits, such as K02588) in the first column; it starts with {table.index[0]!r}"
        )
    rows = [i for i, ids in enumerate(found) for _ in ids]
    names = [k for ids in found for k in ids]
    kos = table.iloc[rows].groupby(np.array(names)).sum()
    return kos, table[[bool(ids) for ids in found]].sum(), without


def normalise(kos, total):
    """(values, unit): gene copies per genome, or per million, or as given when the table is only an excerpt."""
    markers = kos.reindex([k for k in SINGLE_COPY if k in kos.index])
    if len(markers) >= 15 and (markers > 0).mean().min() >= 0.5 and (markers.median() > 0).all():
        # Missing markers count as zero reads, not as absent rows
        return kos / markers.median(), "copies per genome"
    if len(kos) >= WHOLE_TABLE:
        return kos / total * 1e6, "per million"
    whole = (kos.to_numpy() == np.floor(kos.to_numpy())).all()
    if whole:
        return None, "counts of an excerpt"
    return kos, "as given"


def step_values(steps, values):
    """(steps x samples, evidence per step, subunits x samples).

    A route counts the mean of its needed subunits, with zero for one not seen in that sample; alternative
    routes add up. Whether a route exists is decided on all samples together: a route with a needed subunit
    seen nowhere is left out, and a step without any whole route has no value.
    """
    empty = pd.Series(0.0, index=values.columns)
    result, evidence, details = {}, [], []
    for name, row in steps.iterrows():
        total, whole, lacking, seen_any, spread = empty.copy(), 0, [], False, []
        for number, (needed, extra) in enumerate(parse(row["definition"]), 1):
            levels = {}
            for unit, role in [(u, "needed") for u in needed] + [(u, "extra") for u in extra]:
                present = [k for k in unit if k in values.index]
                level = values.loc[present].sum() if present else empty
                details.append(
                    {"step": name, "route": number, "subunit": "/".join(unit), "role": role, **level}
                )
                if role == "needed":
                    levels[unit] = level
                seen_any |= bool((level > 0).any()) and role == "needed"
            missing = ["/".join(u) for u, level in levels.items() if not (level > 0).any()]
            if missing:
                if len(missing) < len(levels):
                    lacking += missing
                continue
            whole += 1
            total = total + sum(levels.values()) / len(levels)
            means = [level.mean() for level in levels.values()]
            spread.append(max(means) / min(means))
        state = "complete" if whole else "incomplete" if seen_any else "not detected"
        result[name] = total if whole else empty * np.nan
        evidence.append(
            {
                "step": name,
                "cycle": row["cycle"],
                "name_zh": row["name_zh"],
                "genes": row["genes"],
                "definition": row["definition"],
                "evidence": state,
                "missing_subunits": ", ".join(lacking),
                "samples_detected": int((total > 0).sum()) if whole else 0,
                "largest_to_smallest_subunit": max(spread) if spread else np.nan,
                "basis": row["basis"],
                "number_checked": row["number_checked"],
                "note_zh": row["note_zh"],
            }
        )
    return pd.DataFrame(result).T, pd.DataFrame(evidence).set_index("step", drop=False), pd.DataFrame(details)


def difference(values, first, blocks):
    """log2 ratio of the second group to the first: {log2_ratio, low, high, p, lowest_p}.

    On log2 values, so that a step twice as abundant counts the same at any level; zeros are raised by half of
    the smallest value seen. When blocks hold both groups the block means are removed (a paired t test when
    every block is complete), otherwise Welch's test allows the groups to vary differently.
    """
    values, first = np.asarray(values, float), np.asarray(first)
    offset = values[values > 0].min() / 2 if (values == 0).any() else 0.0
    y = np.log2(values + offset)
    blocks = pd.factorize(np.asarray(blocks))[0]
    mixed = np.array([len(set(first[blocks == b])) > 1 for b in blocks])
    if mixed.any():
        # A block with one group says nothing about the difference once its own mean is removed
        y, x, blocks = y[mixed], (~first[mixed]).astype(float), pd.factorize(blocks[mixed])[0]

        def within(v):
            return v - (np.bincount(blocks, v) / np.bincount(blocks))[blocks]

        x, y = within(x), within(y)
        estimate = (x @ y) / (x @ x)
        freedom = len(y) - blocks.max() - 2
        error = np.sqrt(((y - estimate * x) ** 2).sum() / freedom / (x @ x)) if freedom > 0 else np.nan
    else:
        a, b = y[first], y[~first]
        estimate = b.mean() - a.mean()
        parts = np.array([a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)])
        error = np.sqrt(parts.sum())
        with np.errstate(invalid="ignore", divide="ignore"):
            freedom = parts.sum() ** 2 / (parts[0] ** 2 / (len(a) - 1) + parts[1] ** 2 / (len(b) - 1))
    if not np.isfinite(error) or error < 1e-12:
        return estimate, np.nan, np.nan, np.nan
    reach = stats.t.ppf(0.975, freedom) * error
    return estimate, estimate - reach, estimate + reach, 2 * stats.t.sf(abs(estimate) / error, freedom)


def cliffs_delta(a, b):
    """Chance that a value of a exceeds one of b, minus the reverse: -1 to 1."""
    difference = np.sign(np.asarray(a)[:, None] - np.asarray(b)[None, :])
    return float(difference.mean())
