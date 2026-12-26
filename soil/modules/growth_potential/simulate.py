"""Makes the example: ten genomes whose ribosomal genes use codons more or less selectively, a quality table and
abundances. Every sequence is random; the genomes resemble no organism.

Usage: python simulate.py example ../../example/groups.tsv
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE)]
from codons import CODE, CODONS  # noqa: E402

# Genomes that use codons selectively in their ribosomal genes, and so look like fast growers
FAST = ("MAG01", "MAG02", "MAG03", "MAG04")
QUALITY = {  # completeness, contamination
    "MAG08": (42.0, 1.2),  # left out: too incomplete
    "MAG09": (88.0, 14.5),  # left out: too much contamination
}
NAMES = [
    "50S ribosomal protein L2",
    "50S ribosomal protein L3",
    "50S ribosomal protein L4",
    "50S ribosomal protein L14",
    "50S ribosomal protein L22",
    "30S ribosomal protein S3",
    "30S ribosomal protein S8",
    "30S ribosomal protein S10",
    "30S ribosomal protein S17",
    "30S ribosomal protein S19",
    "50S ribosomal protein L5",
    "30S ribosomal protein S7",
]
OTHER = ["hypothetical protein", "ABC transporter permease", "DNA polymerase III subunit beta"]


def usage(rng, strength):
    """Codon frequencies within every amino acid: one codon of each is favoured by ``strength``."""
    share = {}
    for acid in set(CODE.values()):
        family = [x for x in CODONS if CODE[x] == acid]
        weights = np.ones(len(family))
        weights[rng.integers(len(family))] += strength
        share[acid] = (family, weights / weights.sum())
    return share


def gene(rng, share, codons):
    acids = rng.choice([a for a in share if a != "*"], codons)
    return "ATG" + "".join(rng.choice(share[a][0], p=share[a][1]) for a in acids) + "TAA"


def main(out, groups_file, genomes=10, other_genes=180):
    out, rng = Path(out), np.random.default_rng(31)
    (out / "genes").mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(1, genomes + 1):
        name = f"MAG{i:02d}"
        background = usage(rng, 0.6)
        expressed = usage(rng, 25.0 if name in FAST else 2.0)
        for acid, (family, _) in expressed.items():  # the favoured codon is one the genome also likes
            mix = 0.85 if name in FAST else 0.4
            expressed[acid] = (family, expressed[acid][1] * mix + background[acid][1] * (1 - mix))
            expressed[acid] = (family, expressed[acid][1] / expressed[acid][1].sum())
        lines = []
        for number, title in enumerate(NAMES, 1):
            lines.append(f">{name}_r{number} {title}\n{gene(rng, expressed, rng.integers(120, 260))}\n")
        for number in range(other_genes):
            title = OTHER[number % len(OTHER)]
            lines.append(f">{name}_g{number} {title}\n{gene(rng, background, rng.integers(100, 400))}\n")
        (out / f"genes/{name}.ffn").write_text("".join(lines), encoding="ascii")
        completeness, contamination = QUALITY.get(name, (rng.uniform(72, 99), rng.uniform(0, 4)))
        rows.append((name, round(completeness, 2), round(contamination, 2)))
    quality = pd.DataFrame(rows, columns=["Name", "Completeness", "Contamination"])
    quality.to_csv(out / "quality.tsv", sep="\t", index=False)

    groups = pd.read_csv(groups_file, sep="\t")
    farmland = groups["land_use"].to_numpy() == "farmland"
    table = np.zeros((genomes, len(groups)))
    for i, (name, *_) in enumerate(rows):
        base = rng.lognormal(0, 0.3) * (3 if name in FAST else 1)
        table[i] = (
            base * np.where(farmland, 2.5 if name in FAST else 1, 1) * rng.lognormal(0, 0.2, len(groups))
        )
    frame = pd.DataFrame(
        table / table.sum(axis=0) * 100, index=[r[0] for r in rows], columns=groups["sample"]
    )
    frame.round(4).rename_axis("genome").to_csv(out / "abundance.tsv", sep="\t")


if __name__ == "__main__":
    main(*sys.argv[1:])
