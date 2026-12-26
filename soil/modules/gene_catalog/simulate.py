"""python simulate.py FOLDER writes the example: contigs and reads of small made-up genomes.

``genome`` puts genes at known places, so that the reads every gene should get are known too.
"""

import gzip
import sys
from pathlib import Path

import numpy as np

STOPS = {"TAA", "TAG", "TGA"}
# Codons of a typical soil bacterium of about 60% GC, by how often they are used (rounded)
CODONS = (
    "CTG:5 CTC:2 GCC:4 GCG:4 GCA:1 GGC:4 GGT:1 GAA:3 GAG:3 GAC:3 GAT:2 ATC:4 ATT:1 GTG:3 GTC:2 CGC:4 CGT:1 CGG:1 "
    "ACC:3 ACG:2 AAG:2 AAA:1 CCG:3 CCC:1 AGC:2 TCG:2 TCC:1 CAG:3 CAA:1 TTC:3 TTT:1 AAC:2 AAT:1 CAC:1 CAT:1 TAC:2 "
    "TAT:1 ATG:2 TGG:1 TGC:1"
)


def gene(rng, codons):
    names, weights = zip(*[(k, int(w)) for k, w in (x.split(":") for x in CODONS.split())])
    middle = rng.choice(names, codons - 2, p=np.array(weights) / sum(weights))
    return "ATG" + "".join(middle) + "TAA"


def genome(rng, genes=12, low=100, high=450):
    """(sequence, [(start, end)]) with a ribosome binding site before every gene; half lie on each strand."""
    text, places = "", []
    for _ in range(genes):
        spacer = "".join(rng.choice(list("ACGT"), rng.integers(60, 140)))
        body = "AGGAGG" + "".join(rng.choice(list("AT"), 7)) + gene(rng, int(rng.integers(low, high)))
        if rng.random() < 0.5:
            places.append((len(text) + len(spacer) + 13, len(text) + len(spacer) + len(body)))
        else:
            body = reverse(body)
            places.append((len(text) + len(spacer), len(text) + len(spacer) + len(body) - 13))
        text += spacer + body
    return text + "".join(rng.choice(list("ACGT"), 100)), places


def reverse(sequence):
    return sequence[::-1].translate(str.maketrans("ACGTN", "TGCAN"))


def mutate(rng, sequence, share):
    letters = np.array(list(sequence))
    where = np.flatnonzero(rng.random(len(letters)) < share)
    letters[where] = [rng.choice([x for x in "ACGT" if x != letters[i]]) for i in where]
    return "".join(letters)


def reads(rng, sequence, pairs, length=150, insert=350, errors=0.003):
    """[(start of mate 1, start of mate 2, mate 1, mate 2)], evenly over the sequence."""
    result = []
    for start in rng.integers(0, len(sequence) - insert + 1, pairs):
        piece = sequence[start : start + insert]
        far = int(start) + insert - length
        one, two = mutate(rng, piece[:length], errors), mutate(rng, reverse(piece[-length:]), errors)
        result.append((int(start), far, one, two) if rng.random() < 0.5 else (far, int(start), two, one))
    return result


def write_reads(folder, sample, pairs):
    name = sample.replace(" ", "_")
    for mate in (1, 2):
        lines = [
            f"@{name}.{i}/{mate}\n{p[mate + 1]}\n+\n{'I' * len(p[mate + 1])}\n" for i, p in enumerate(pairs)
        ]
        with open(Path(folder) / f"{sample}_{mate}.fastq.gz", "wb") as raw:
            with gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, filename="") as handle:
                handle.write("".join(lines).encode())


def main(folder):
    rng = np.random.default_rng(6)
    folder = Path(folder)
    for name in ("contigs", "reads"):
        (folder / name).mkdir(parents=True, exist_ok=True)
    genomes = [genome(rng, 10)[0] for _ in range(4)]
    hidden = "".join(rng.choice(list("ACGT"), 9000))  # present in the soil, never assembled
    levels = {"S01": (600, 300, 0, 60), "S02": (400, 500, 80, 0), "S03": (0, 300, 700, 100)}
    for sample, level in levels.items():
        pairs, contigs = [], []
        for k, (sequence, number) in enumerate(zip(genomes, level)):
            own = mutate(rng, sequence, 0.01)
            pairs += reads(rng, own, number)
            if number >= 100:
                contigs.append(f">k141_{k} flag=1\n{own}\n")
        pairs += reads(rng, hidden, 250)
        contigs.append(">k141_9 flag=0\n" + hidden[:300] + "\n")
        (folder / "contigs" / f"{sample}.fa").write_text("".join(contigs))
        write_reads(folder / "reads", sample, pairs)


if __name__ == "__main__":
    main(sys.argv[1])
