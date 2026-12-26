"""python simulate.py FOLDER writes the example: a KO table with known differences between two land uses."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import steps as s

# Gene copies per genome, forest and farmland; a step that is not listed is equal in both
COPIES = {
    "nitrogen_fixation": (0.03, 0.01),
    "ammonia_or_methane_oxidation": (0.01, 0.05),
    "hydroxylamine_oxidation": (0.004, 0.02),
    "nitrate_reduction": (0.15, 0.3),
    "nitrous_oxide_reduction": (0.03, 0.09),
    "cellulose_degradation": (0.5, 0.25),
    "alkaline_phosphatase": (0.9, 0.5),
    "high_affinity_P_uptake": (0.7, 0.35),
}
ABSENT = ("anammox", "methanogenesis", "reductive_TCA")


def copies(rng, samples, group):
    """Expected copies per genome of every KO, KO x samples."""
    rows = {k: np.ones(samples) for k in s.SINGLE_COPY}
    for name, row in s.read_steps().iterrows():
        level = COPIES.get(name, (0.1, 0.1))[group] if name not in ABSENT else 0
        step = level * rng.lognormal(0, 0.25, samples)
        routes = s.parse(row["definition"])
        for needed, extra in routes:
            for unit in [*needed, *extra]:
                rows[unit[0]] = rows.get(unit[0], 0) + step / len(routes) * rng.lognormal(0, 0.1, samples)
    rows["K20932"] = np.full(samples, 0.004)  # one stray subunit of anammox
    other = np.random.default_rng(9).lognormal(-2, 1.2, 1200)
    for i, level in enumerate(other):
        rows[f"K{70000 + i}"] = level * rng.lognormal(0, 0.3, samples)
    return pd.DataFrame(rows).T


def main(folder):
    rng = np.random.default_rng(4)
    table = pd.concat([copies(rng, 6, 0), copies(rng, 6, 1)], axis=1).fillna(0)
    table.columns = [f"S{i + 1:02d}" for i in range(12)]
    depth = rng.integers(200, 700, 12)
    counts = pd.DataFrame(rng.poisson(table * depth), index=table.index, columns=table.columns)
    counts[counts.sum(axis=1) > 0].to_csv(
        Path(folder) / "ko.tsv", sep="\t", index_label="ko", lineterminator="\n"
    )


if __name__ == "__main__":
    main(sys.argv[1])
