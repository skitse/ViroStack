"""Makes the example: contigs of eight samples whose genomes hold equally many gene clusters, but which are
assembled into shorter pieces in one group. Proteins are drawn from GECCO's own Pfam profiles, everything else is
random, so the contigs resemble no organism.

Usage: python simulate.py example
"""

import gzip
import sys
from pathlib import Path

import gecco.hmmer
import numpy as np
import pyhmmer

LETTERS = "ACDEFGHIKLMNPQRSTVWY"
CODONS = {
    "A": "GCC GCG GCA",
    "C": "TGC TGT",
    "D": "GAC GAT",
    "E": "GAG GAA",
    "F": "TTC TTT",
    "G": "GGC GGT GGG",
    "H": "CAC CAT",
    "I": "ATC ATT",
    "K": "AAG AAA",
    "L": "CTG CTC TTG",
    "M": "ATG",
    "N": "AAC AAT",
    "P": "CCG CCC CCA",
    "Q": "CAG CAA",
    "R": "CGC CGT CGG",
    "S": "TCG AGC TCC",
    "T": "ACC ACG ACA",
    "V": "GTG GTC GTT",
    "W": "TGG",
    "Y": "TAC TAT",
}
# Genes of three kinds of cluster, each gene a list of Pfam domains
CLUSTERS = {
    "PKS": [
        ["PF00109", "PF02801", "PF00698", "PF14765", "PF08659", "PF00550"],
        ["PF00109", "PF02801", "PF00698", "PF08659", "PF00550", "PF00975"],
        ["PF08541", "PF08545"],
        ["PF00067"],
        ["PF00109", "PF02801", "PF00698", "PF00550"],
        ["PF00975"],
    ],
    "NRPS": [
        ["PF00501", "PF13193", "PF00550", "PF00668"],
        ["PF00668", "PF00501", "PF13193", "PF00550"],
        ["PF03621"],
        ["PF00668", "PF00501", "PF13193", "PF00550", "PF00975"],
        ["PF08242"],
        ["PF00668", "PF00501", "PF00550", "PF00975"],
    ],
    "terpene": [["PF00494"], ["PF13249", "PF13243"], ["PF00494"], ["PF03936"], ["PF00067"], ["PF19086"]],
}
HOUSEKEEPING = ["PF00072", "PF00005", "PF00486", "PF00528", "PF00392", "PF00126", "PF03466", "PF00440"]


def profiles():
    found = {}
    with pyhmmer.plan7.HMMFile(Path(gecco.hmmer.__file__).with_name("Pfam.h3m")) as handle:
        for hmm in handle:
            accession = hmm.accession if isinstance(hmm.accession, str) else hmm.accession.decode()
            found[accession.split(".")[0]] = hmm.consensus.upper()
    return found


def main(out, samples=8, length=260_000):
    rng = np.random.default_rng(5)
    known = profiles()

    def filler(n):
        return "".join(rng.choice(list(LETTERS), n))

    def protein(domains):
        parts = [filler(20)]
        for d in domains:
            letters = np.array(list(known[d].replace("X", "A")))
            change = rng.random(len(letters)) < 0.15
            letters[change] = rng.choice(list(LETTERS), change.sum())
            parts += ["".join(letters), filler(15)]
        return "".join(parts)

    def gene(sequence):
        body = "".join(rng.choice(CODONS[x].split()) for x in sequence)
        space = "".join(rng.choice(list("ACGT"), rng.integers(40, 120)))
        return space + "AGGAGGTAACC" + "ATG" + body + "TGA"

    def background():
        usable = [d for d in HOUSEKEEPING if d in known]
        return protein([rng.choice(usable)]) if rng.random() < 0.5 else filler(rng.integers(150, 500))

    folder = Path(out) / "contigs"
    folder.mkdir(parents=True, exist_ok=True)
    for i in range(samples):
        parts, size = [], 0
        since = 0
        while size < length:
            since += 1
            if since > 18 and rng.random() < 0.12:
                kind = rng.choice(list(CLUSTERS))
                pieces = [gene(protein([d for d in g if d in known])) for g in CLUSTERS[kind]]
                since = 0
            else:
                pieces = [gene(background())]
            parts += pieces
            size += sum(map(len, pieces))
        genome = "".join(parts)
        median = 32_000 if i < samples // 2 else 14_000
        with gzip.GzipFile(folder / f"S{i + 1}.fa.gz", "wb", mtime=0) as handle:
            start = number = 0
            while start < len(genome):
                piece = int(np.clip(rng.lognormal(np.log(median), 0.6), 1500, 120_000))
                sequence = genome[start : start + piece]
                start, number = start + piece, number + 1
                handle.write(f">S{i + 1}_{number}\n{sequence}\n".encode())
    rows = [f"S{i + 1}\t{'forest' if i < samples // 2 else 'farmland'}\n" for i in range(samples)]
    (Path(out) / "groups.tsv").write_text("sample\tland_use\n" + "".join(rows), encoding="ascii")


if __name__ == "__main__":
    main(*sys.argv[1:])
