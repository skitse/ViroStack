"""Makes the example: proteins, gene abundances and a tiny database in AMRFinderPlus's layout.

Every sequence and every name ending in -Demo is made up, so the database must never be used for real data.
Usage: python simulate.py example ../../example/groups.tsv
"""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from community.genes import SINGLE_COPY  # noqa: E402

LETTERS = "ACDEFGHIKLMNPQRSTVWY"
# family: (name, class, subclass, scope: 2 core, 1 plus; type)
FAMILIES = {
    "blaDemo": ("class A beta-lactamase Demo", "BETA-LACTAM", "CEPHALOSPORIN", 2, "AMR"),
    "tetDemo": ("tetracycline efflux MFS transporter Demo", "TETRACYCLINE", "TETRACYCLINE", 2, "AMR"),
    "ermDemo": (
        "23S rRNA (adenine(2058)-N(6))-methyltransferase Demo",
        "LINCOSAMIDE/MACROLIDE/STREPTOGRAMIN",
        "LINCOSAMIDE/MACROLIDE/STREPTOGRAMIN",
        2,
        "AMR",
    ),
    "aacDemo": ("aminoglycoside N-acetyltransferase Demo", "AMINOGLYCOSIDE", "GENTAMICIN", 2, "AMR"),
    "mexDemo": ("multidrug efflux RND transporter permease subunit Demo", "EFFLUX", "EFFLUX", 1, "AMR"),
    "merDemo": ("mercury(II) reductase Demo", "MERCURY", "MERCURY", 1, "STRESS"),
}
# family: abundance in farmland relative to forest
PLANTED = {"tetDemo": 3.0, "aacDemo": 2.0}
HEAD = (
    "#node_id parent_node_id gene_symbol hmm_id hmm_tc1 hmm_tc2 blastrule_complete_ident blastrule_complete_wp_coverage "
    "blastrule_complete_br_coverage blastrule_partial_ident blastrule_partial_wp_coverage blastrule_partial_br_coverage "
    "reportable type subtype class subclass family_name"
).split()
EMPTY = {
    "AMRProt-mutation.tsv": "#taxgroup accession_version mutation_position mutation_symbol class subclass mutated_protein_name",
    "AMRProt-suppress.tsv": "#taxgroup accession_version",
    "AMRProt-susceptible.tsv": "#taxgroup gene_symbol accession_version resistance_cutoff class subclass resistance_protein_name",
    "taxgroup.tsv": "#taxgroup gpipe_taxgroup number_of_nucl_ref_genes",
}


def mutate(rng, sequence, part):
    letters = np.array(list(sequence))
    change = rng.random(len(letters)) < part
    change[0] = False
    letters[change] = rng.choice(list(LETTERS), change.sum())
    return "".join(letters)


def write_database(folder, reference):
    folder.mkdir(parents=True, exist_ok=True)
    kinds = {f[4] for f in FAMILIES.values()}
    nodes = [["ALL", "", "", "-", *[0] * 9, "", "", "", "", "ALL"]]
    nodes += [[k, "ALL", "", "-", *[0] * 9, k, k, "", "", k] for k in sorted(kinds)]
    fasta, models = [], []
    for i, (family, (name, drug, narrow, scope, kind)) in enumerate(FAMILIES.items(), 1):
        nodes.append(
            [
                family,
                kind,
                family,
                f"DEMO{i:05d}.1",
                150,
                150,
                *[0] * 6,
                scope,
                kind,
                kind,
                drug,
                narrow,
                name,
            ]
        )
        header = f"0|DEMO_{i:06d}.1|1|1|{family}|{family}|-|{scope}|{narrow}|{drug}|{name.replace(' ', '_')}"
        fasta.append(f">{header}\n{reference[family]}*\n")
        built = subprocess.run(
            ["hmmbuild", "--amino", "--informat", "afa", "-n", family, "/dev/stdout", "-"],
            input=f">a\n{reference[family]}\n",
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        model = built[built.index("HMMER3/f") : built.index("//\n") + 3]
        model = "".join(x + "\n" for x in model.splitlines() if not x.startswith("DATE"))
        model = model.replace(f"NAME  {family}\n", f"NAME  {family}\nACC   DEMO{i:05d}.1\n")
        cutoffs = "".join(f"{x}    90.00 90.00;\n" for x in ("GA", "TC", "NC"))
        models.append(model.replace("STATS LOCAL MSV", f"{cutoffs}STATS LOCAL MSV", 1))
    (folder / "fam.tsv").write_text("".join("\t".join(map(str, r)) + "\n" for r in [HEAD, *nodes]))
    (folder / "AMRProt.fa").write_text("".join(fasta))
    (folder / "AMRProt-susceptible.fa").write_text("")
    (folder / "AMR_CDS.fa").write_text(">demo\nATGAAATAA\n")
    (folder / "AMR.LIB").write_text("".join(models))
    (folder / "version.txt").write_text("2026-01-01.1\n")
    (folder / "database_format_version.txt").write_text("4.2.0\n")
    for name, columns in EMPTY.items():
        (folder / name).write_text(columns.replace(" ", "\t") + "\n")
    environment = {**os.environ, "CONDA_PREFIX": sys.prefix}
    subprocess.run(["amrfinder_index", str(folder), "-q"], check=True, env=environment)


def main(out, groups_file):
    out, rng = Path(out), np.random.default_rng(12)
    reference = {f: "M" + "".join(rng.choice(list(LETTERS), 130)) for f in FAMILIES}
    write_database(out / "database", reference)
    proteins, family_of, ko = {}, {}, []
    for family in FAMILIES:
        for changed in (0.0, 0.03, 0.12, 0.3):
            gene = f"g{len(proteins) + 1}"
            proteins[gene], family_of[gene] = mutate(rng, reference[family], changed), family
    gene = f"g{len(proteins) + 1}"
    proteins[gene], family_of[gene] = reference["blaDemo"][:85], "blaDemo"
    for i in range(150):
        gene = f"g{len(proteins) + 1}"
        proteins[gene] = "M" + "".join(rng.choice(list(LETTERS), 150))
        family_of[gene] = "marker" if i < 60 else "background"
        ko.append((gene, SINGLE_COPY[i % 30] if i < 60 else ("K02588" if i == 60 else "-")))
    with open(out / "proteins.faa", "w", encoding="ascii") as handle:
        handle.writelines(f">{gene}\n{s}\n" for gene, s in proteins.items())
    pd.DataFrame(ko, columns=["gene", "KO"]).to_csv(out / "gene_ko.tsv", sep="\t", index=False)
    groups = pd.read_csv(groups_file, sep="\t")
    farmland = groups["land_use"].to_numpy() == "farmland"
    table = np.zeros((len(proteins), len(groups)))
    for i, family in enumerate(family_of.values()):
        base = {"marker": 0.5, "background": 0.6}.get(family, 0.02) * rng.lognormal(0, 0.3)
        table[i] = base * np.where(farmland, PLANTED.get(family, 1), 1) * rng.lognormal(0, 0.15, len(groups))
    table = pd.DataFrame(table / table.sum(axis=0) * 1e6, index=list(proteins), columns=groups["sample"])
    table.round(2).rename_axis("gene").to_csv(out / "tpm.tsv", sep="\t")


if __name__ == "__main__":
    main(*sys.argv[1:])
