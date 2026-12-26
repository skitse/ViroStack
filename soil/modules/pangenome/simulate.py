"""Makes the example: GFF3 files of related genomes, some of them incomplete, and a quality table.

Every genome holds the same core genes and a share of an accessory pool; genes are then dropped at random
to the genome's completeness, so the naive core genome is smaller than the true one. Sequences are random.

Usage: python simulate.py example
"""

import sys
from pathlib import Path

import numpy as np

CORE, ACCESSORY, GENOMES, FARMLAND = 120, 160, 10, 25
COMPLETENESS = [100.0, 99.1, 97.5, 95.0, 92.0, 88.0, 84.0, 78.0, 72.0, 45.0]
LETTERS = np.array(list("ACGT"))


STOPS = ("TAA", "TAG", "TGA")


def mutate(sequence, rng, rate):
    """Mutates the gene and mends any stop codon the mutations create, so the gene stays readable."""
    places = rng.random(len(sequence)) < rate
    out = np.array(list(sequence))
    out[places] = rng.choice(LETTERS, places.sum())
    codons = ["".join(out[i : i + 3]) for i in range(0, len(out) - 3, 3)]
    mended = [x[:2] + "C" if x in STOPS else x for x in codons]
    return "".join(mended) + "".join(out[len(out) - 3 :])


def gene(rng, codons):
    """A gene that can be read: a start codon, codons that are not stops, a stop codon."""
    inside = [a + b + d for a in LETTERS for b in LETTERS for d in LETTERS if a + b + d not in STOPS]
    return "ATG" + "".join(rng.choice(inside, codons)) + "TAA"


def main(out, genomes=GENOMES):
    out = Path(out)
    (out / "annotations").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(5)
    pool = {f"core_{i:03d}": gene(rng, rng.integers(90, 200)) for i in range(CORE)}
    extra = {f"acc_{i:03d}": gene(rng, rng.integers(90, 200)) for i in range(ACCESSORY)}
    # Each accessory gene sits in a random share of the genomes
    carries = {name: rng.random(genomes) < rng.uniform(0.1, 0.9) for name in extra}
    # Genomes from farmland all carry the same 25 genes, which no forest genome has
    site = np.array(["farmland" if x % 2 else "forest" for x in range(genomes)])
    for name in list(extra)[:FARMLAND]:
        carries[name] = site == "farmland"
    rows = ["Name\tCompleteness\tContamination"]
    (out / "sites.tsv").write_text(
        "genome\tsite\n" + "".join(f"MAG{i + 1:02d}\t{site[i]}\n" for i in range(genomes)), encoding="ascii"
    )
    for number in range(genomes):
        name = f"MAG{number + 1:02d}"
        completeness = COMPLETENESS[number % len(COMPLETENESS)]
        present = {**pool, **{g: s for g, s in extra.items() if carries[g][number]}}
        kept = {g: s for g, s in present.items() if rng.random() < completeness / 100}
        write_gff(out / f"annotations/{name}.gff", name, kept, rng)
        rows.append(f"{name}\t{completeness}\t{rng.uniform(0, 2):.2f}")
    (out / "quality.tsv").write_text("\n".join(rows) + "\n", encoding="ascii")


def write_gff(path, name, genes, rng, spacer=60):
    lines, sequence, features = ["##gff-version 3"], [], []
    at = 1
    for number, (label, body) in enumerate(sorted(genes.items()), 1):
        body = mutate(body, rng, 0.02)
        between = "".join(rng.choice(LETTERS, spacer))
        sequence.append(body + between)
        tag = f"{name}_{number:04d}"
        features.append(
            f"{name}_contig\tsimulated\tCDS\t{at}\t{at + len(body) - 1}\t.\t+\t0\t"
            f"ID={tag};locus_tag={tag};product=protein {label.split('_')[0]}"
        )
        at += len(body) + spacer
    whole = "".join(sequence)
    lines.append(f"##sequence-region {name}_contig 1 {len(whole)}")
    lines += features
    lines.append("##FASTA")
    lines.append(f">{name}_contig")
    lines += [whole[i : i + 60] for i in range(0, len(whole), 60)]
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


if __name__ == "__main__":
    main(*sys.argv[1:])
