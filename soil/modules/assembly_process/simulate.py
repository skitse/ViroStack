"""Communities whose assembly is known: used by the example, the tests and the error rates in the README.

python simulate.py FOLDER writes the example.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd


def tree_and_trait(features, rng, clades=25, inner=0.15):
    """A random coalescent tree in Newick form and a trait shared within clades (standardised).

    Relatives are alike over short distances only, which is what 16S data usually show; ``clades`` = 0 gives a
    trait without any phylogenetic signal.
    """
    parts = [(f"OTU{i + 1:03d}", 0.0, [i]) for i in range(features)]
    trait, now = rng.normal(0, 1, features), 0.0
    while len(parts) > 1:
        if len(parts) == clades:
            for _, _, members in parts:
                trait[members] = rng.normal() + inner * trait[members]
        now += rng.exponential(1 / len(parts))
        a, b = sorted(rng.choice(len(parts), 2, replace=False))
        right, left = parts.pop(b), parts.pop(a)
        text = f"({left[0]}:{now - left[1]:.6f},{right[0]}:{now - right[1]:.6f})"
        parts.append((text, now, left[2] + right[2]))
    return parts[0][0] + ";", (trait - trait.mean()) / trait.std()


def community(trait, optima, rng, width=None, migration=None, depth=2000, spread=1.0):
    """Counts of len(optima) samples: a shared pool, filtered by fit to each optimum, then local drift.

    ``width`` is how tolerant features are (None: no selection); a small ``migration`` lets samples drift apart.
    """
    pool = np.random.default_rng(5).lognormal(0, spread, len(trait))
    columns = []
    for optimum in optima:
        p = pool if width is None else pool * np.exp(-((trait - optimum) ** 2) / (2 * width**2))
        p = p / p.sum()
        if migration is not None:
            p = rng.gamma(depth * migration * p + 1e-12)
            p = p / p.sum()
        columns.append(rng.multinomial(depth, p))
    return np.stack(columns, axis=1)


def main(folder):
    # Forest: no selection, little exchange between plots. Farmland: plots of very different pH select.
    rng = np.random.default_rng(11)
    size = 200
    tree, trait = tree_and_trait(size, rng)
    ph = {"forest": rng.normal(0, 0.15, 10), "farmland": rng.normal(0, 1.3, 10)}
    counts = np.hstack(
        [
            community(trait, ph["forest"], rng, migration=0.02),
            community(trait, ph["farmland"], rng, width=0.4, migration=0.05),
        ]
    )
    samples = [f"S{i + 1:02d}" for i in range(20)]
    table = pd.DataFrame(counts, columns=samples, index=[f"OTU{i + 1:03d}" for i in range(size)])
    table = table[table.sum(axis=1) > 0]
    folder = Path(folder)
    table.to_csv(folder / "abundance.tsv", sep="\t", index_label="feature", lineterminator="\n")
    (folder / "tree.nwk").write_text(tree + "\n", encoding="utf-8")
    groups = pd.DataFrame(
        {
            "sample": samples,
            "land_use": ["forest"] * 10 + ["farmland"] * 10,
            "plot": [f"P{i % 10 + 1}" for i in range(20)],
            "ph": np.round(5.5 + 0.6 * np.concatenate(list(ph.values())), 2),
        }
    )
    groups.to_csv(folder / "groups.tsv", sep="\t", index=False, lineterminator="\n")


if __name__ == "__main__":
    main(sys.argv[1])
