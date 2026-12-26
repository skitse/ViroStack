"""Makes the example: KO numbers of ten genomes, a quality table and abundances.

Four genomes can denitrify only part of the way, so the pathway is whole only when they are taken together;
two fix nitrogen; none makes methane. KO numbers are then dropped at random to the genome's completeness.

Usage: python simulate.py example ../../example/groups.tsv
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE)]
from metabolism import read_pathways  # noqa: E402

COMPLETENESS = [99.0, 97.0, 95.0, 92.0, 90.0, 88.0, 85.0, 80.0, 75.0, 55.0]
# Which genome holds which steps of denitrification: nobody holds all four
DENITRIFICATION = {
    "MAG01": ["K00370", "K00368"],
    "MAG02": ["K04561", "K00376"],
    "MAG03": ["K02567", "K15864"],
    "MAG04": ["K04561"],
}
FIXERS = ("MAG05", "MAG06")
BACKGROUND = 600  # other KO numbers each genome carries


def main(out, groups_file, genomes=10):
    out, rng = Path(out), np.random.default_rng(17)
    out.mkdir(parents=True, exist_ok=True)
    pathways = read_pathways(HERE / "pathways.tsv")
    every = sorted({k for row in pathways["alternatives"] for k in row})
    names = [f"MAG{i + 1:02d}" for i in range(genomes)]
    other = [f"K{i:05d}" for i in rng.choice(np.arange(1, 25000), BACKGROUND * 2, replace=False)]
    held = {}
    for number, name in enumerate(names):
        keys = set(rng.choice(other, BACKGROUND, replace=False))
        keys |= set(DENITRIFICATION.get(name, []))
        if name in FIXERS:
            keys |= {"K02588", "K02586", "K02591"}
        if number % 3 == 0:  # urea hydrolysis is common
            keys |= {"K01430", "K01429", "K01428"}
        if name in ("MAG07", "MAG08"):  # sulfate reducers, one of them missing a step by chance
            keys |= {"K00958", "K00394", "K00395", "K11180"} | ({"K11181"} if name == "MAG07" else set())
        keys |= {"K01113"} if number % 2 else {"K00937"}
        kept = {k for k in keys if rng.random() < COMPLETENESS[number] / 100}
        held[name] = kept
    table = pd.DataFrame(
        {
            name: [1 if k in held[name] else 0 for k in sorted(set().union(*held.values()) | set(every))]
            for name in names
        },
        index=sorted(set().union(*held.values()) | set(every)),
    )
    table = table.loc[table.sum(axis=1) > 0]
    table.rename_axis("ko").to_csv(out / "ko.tsv", sep="\t")
    quality = pd.DataFrame(
        {
            "Name": names,
            "Completeness": [round(x, 1) for x in COMPLETENESS[:genomes]],
            "Contamination": [round(rng.uniform(0, 3), 2) for _ in names],
        }
    )
    quality.to_csv(out / "quality.tsv", sep="\t", index=False)
    groups = pd.read_csv(groups_file, sep="\t")
    farmland = groups["land_use"].to_numpy() == "farmland"
    values = np.zeros((genomes, len(groups)))
    for i, name in enumerate(names):
        base = rng.lognormal(0, 0.3)
        more = 3.0 if name in DENITRIFICATION else 1.0  # denitrifiers are commoner in farmland
        values[i] = base * np.where(farmland, more, 1) * rng.lognormal(0, 0.2, len(groups))
    frame = pd.DataFrame(values / values.sum(axis=0) * 100, index=names, columns=groups["sample"])
    frame.round(4).rename_axis("genome").to_csv(out / "abundance.tsv", sep="\t")


if __name__ == "__main__":
    main(*sys.argv[1:])
