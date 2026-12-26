"""Codon usage statistics of a genome, as gRodon's growth model uses them.

The statistics follow Weissman et al. 2021 PNAS 118:e2016810118 and, for MILC, Supek & Vlahovicek 2005
BMC Bioinformatics 6:182; codon pair bias follows Coleman et al. 2008 Science 320:1784-1787. The code here is
written from those papers; the values of MILC were checked against coRdon 1.28.0 (see README.md).
"""

from __future__ import annotations

import re
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np

import community as c
from community.genes import read_fasta

BASES = "TCAG"
CODONS = [a + b + d for a, b, d in product(BASES, repeat=3)]
# Genetic code 11, bacteria and archaea
AMINO_ACIDS = "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"
CODE = dict(zip(CODONS, AMINO_ACIDS))
# Codons that also start a gene in bacteria and archaea; coRdon counts them with methionine, so MILC does too
INITIATION = ("ATA", "ATC", "ATT", "CTG", "GTG", "TTG")
MILC_CODE = {**CODE, **{x: "M" for x in INITIATION}}
MILC_FAMILIES = [
    np.array([i for i, x in enumerate(CODONS) if MILC_CODE[x] == a]) for a in sorted(set(MILC_CODE.values()))
]
RIBOSOMAL = re.compile(r"\b(30S|40S|50S|60S)\s+ribosomal\s+protein\b", re.IGNORECASE)
NOT_RIBOSOMAL = re.compile(
    r"methyl|hydroxy|pseudouridine|GTPase|assembly|maturation|chaperone", re.IGNORECASE
)
LONGEST_AMBIGUOUS = re.compile(r"[^ACGT]")
SHORTEST = 240  # bases; MILC behaves badly below about 80 codons
STATISTICS = ("cub_highly_expressed", "consistency", "codon_pair_bias", "gc", "difference_in_cub")


def counts(sequence: str) -> np.ndarray:
    """How often every codon appears, in the order of CODONS."""
    found = Counter(sequence[i : i + 3] for i in range(0, len(sequence) - 2, 3))
    return np.array([found[x] for x in CODONS], float)


def milc(gene: np.ndarray, reference: np.ndarray) -> float:
    """Codon usage bias of one gene against the codon usage of a reference set (MILC).

    Zero means the gene uses synonymous codons in the same proportions as the reference.
    """
    total, correction, length = 0.0, 0, gene.sum()
    if length == 0:
        return np.nan
    for family in MILC_FAMILIES:
        seen, expected = gene[family], reference[family]
        if seen.sum() == 0:
            continue
        correction += len(family) - 1
        if expected.sum() == 0:
            continue
        share, wanted = seen / seen.sum(), expected / expected.sum()
        used = seen > 0
        if (wanted[used] == 0).any():
            return np.inf
        total += 2 * (seen[used] * np.log(share[used] / wanted[used])).sum()
    return total / length - (correction / length - 0.5)


def codon_pair_bias(sequences: list[str]) -> float:
    """How much more or less often codon pairs occur than the single codons and amino acid pairs imply.

    Zero means every pair is as frequent as expected. Unlike gRodon, which translates every codon on its own and
    so counts all initiation codons as methionine, one genetic code is used throughout.
    """
    codons = [x for s in sequences for x in (s[i : i + 3] for i in range(0, len(s) - 2, 3)) if x in CODE]
    if len(codons) < 2:
        return np.nan
    acids = [CODE[x] for x in codons]
    pairs = Counter(zip(codons, codons[1:]))
    single, amino, amino_pairs = Counter(codons), Counter(acids), Counter(zip(acids, acids[1:]))
    total = 0.0
    for (first, second), seen in pairs.items():
        a, b = CODE[first], CODE[second]
        expected = amino_pairs[a, b] * single[first] * single[second] / (amino[a] * amino[b])
        total += np.log(seen / expected)
    return total / (len(pairs) - 1)


def usable(name: str, sequence: str) -> bool:
    return len(sequence) > SHORTEST and len(sequence) % 3 == 0 and not LONGEST_AMBIGUOUS.search(sequence)


def read_genes(path: Path | str) -> tuple[dict[str, str], dict[str, str], int]:
    """(genes that can be used, their descriptions, how many were left out)."""
    genes, described, left = {}, {}, 0
    for name, sequence, description in read_described(path):
        if name in genes:
            raise c.TableError(f"{path}: gene {name} appears twice")
        if usable(name, sequence):
            genes[name], described[name] = sequence, description
        else:
            left += 1
    return genes, described, left


def read_described(path):
    for name, sequence in read_fasta(path, whole_header=True):
        first, _, rest = name.partition(" ")
        yield first, sequence.upper(), rest


def highly_expressed(described: dict[str, str]) -> list[str]:
    """Ribosomal proteins, by the descriptions the annotation gives."""
    return [g for g, text in described.items() if RIBOSOMAL.search(text) and not NOT_RIBOSOMAL.search(text)]


def statistics(genes: dict[str, str], chosen: list[str]) -> dict[str, float]:
    """The codon statistics of one genome; ``chosen`` are its highly expressed genes."""
    names = list(genes)
    table = {g: counts(s) for g, s in genes.items()}
    genome = np.sum([table[g] for g in names], axis=0)
    marked = set(chosen)
    expressed = np.sum([table[g] for g in chosen], axis=0)
    against_genome = np.array([milc(table[g], genome) for g in names])
    against_own = np.array([milc(table[g], expressed) for g in chosen])
    is_chosen = np.array([g in marked for g in names])
    sequence = "".join(genes.values())
    letters = Counter(sequence)
    cub, cub_he = float(np.median(against_genome)), float(np.median(against_genome[is_chosen]))
    return {
        "genes": len(genes),
        "ribosomal_genes": len(chosen),
        "cub": cub,
        "cub_highly_expressed": cub_he,
        "consistency": float(np.mean(against_own)),
        "codon_pair_bias": codon_pair_bias(list(genes.values())),
        "gc": (letters["G"] + letters["C"]) / max(1, len(sequence)),
        "difference_in_cub": (cub - cub_he) / cub,
    }
