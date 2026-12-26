"""Makes the example: proteins, gene abundances and a tiny database in dbCAN's layout.

Every sequence is random; the families only borrow CAZy's names, so the database must not be used for real data.
Usage: python simulate.py example ../../example/groups.tsv
"""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyhmmer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from community.genes import SINGLE_COPY  # noqa: E402

LETTERS = "ACDEFGHIKLMNPQRSTVWY"
LENGTH = 190
# family: (name in dbCAN-sub, its EC number, substrate in dbCAN's mapping table)
FAMILIES = {
    "GH5_2": ("GH5_e10", "3.2.1.4", "cellulose"),
    "GH3": ("GH3_e4", "3.2.1.37", "xylan"),
    "GH8": ("GH8_e1", "-", "-"),
    "GH10": ("GH10_e2", "3.2.1.8", "xylan"),
    "GH18": ("GH18_e7", "3.2.1.14", "chitin"),
    "PL1": ("PL1_e3", "4.2.2.2", "pectin"),
    "CBM2": ("CBM2_e1", "-", "-"),
}
# family: abundance in farmland relative to forest
PLANTED = {"GH18": 0.4, "GH5_2": 2.5}


def mutate(rng, sequence, share):
    letters = np.array(list(sequence))
    change = rng.random(len(letters)) < share
    letters[change] = rng.choice(list(LETTERS), change.sum())
    return "".join(letters)


def write_profiles(path, profiles):
    alphabet = pyhmmer.easel.Alphabet.amino()
    builder, background = pyhmmer.plan7.Builder(alphabet), pyhmmer.plan7.Background(alphabet)
    with open(path, "wb") as handle:
        for name, members in profiles.items():
            rows = [
                pyhmmer.easel.TextSequence(name=f"m{i}".encode(), sequence=s) for i, s in enumerate(members)
            ]
            alignment = pyhmmer.easel.TextMSA(name=name.encode(), sequences=rows).digitize(alphabet)
            builder.build_msa(alignment, background)[0].write(handle, binary=True)


def main(out, groups_file):
    out, rng = Path(out), np.random.default_rng(20)
    database = out / "database"
    database.mkdir(parents=True, exist_ok=True)
    ancestor = {f: "".join(rng.choice(list(LETTERS), LENGTH)) for f in FAMILIES}
    members = {f: [mutate(rng, a, 0.12) for _ in range(6)] for f, a in ancestor.items()}
    write_profiles(database / "dbCAN.hmm", {f"{f}.hmm": m for f, m in members.items()})
    write_profiles(
        database / "dbCAN-sub.hmm",
        {
            f"{name}.hmm|{f}:6" + (f"|{ec}:6" if ec != "-" else ""): members[f]
            for f, (name, ec, _) in FAMILIES.items()
        },
    )
    mapping = ["Substrate_high_level\tSubstrate_curated\tFamily\tName\tEC_Number"]
    mapping += [f"{s}\t{s}\t{f.split('_')[0]}\t-\t{ec}" for f, (_, ec, s) in FAMILIES.items() if ec != "-"]
    (database / "fam-substrate-mapping.tsv").write_text("\n".join(mapping) + "\n", encoding="ascii")
    fasta = "".join(f">ref{f}_{i}|{f}\n{s}\n" for f, m in members.items() for i, s in enumerate(m))
    command = ["diamond", "makedb", "--quiet", "--in", "-", "--db", str(database / "CAZy.dmnd")]
    subprocess.run(command, input=fasta.encode(), check=True)

    proteins, family_of = {}, {}
    for f in FAMILIES:
        for _ in range(4 if f != "CBM2" else 1):
            gene = f"g{len(proteins) + 1}"
            proteins[gene], family_of[gene] = mutate(rng, ancestor[f], 0.06), f
    two = f"g{len(proteins) + 1}"
    linker = "".join(rng.choice(list("PTSG"), 20))
    proteins[two] = mutate(rng, ancestor["GH10"], 0.06) + linker + mutate(rng, ancestor["CBM2"], 0.06)
    family_of[two] = "GH10"
    half = (
        f"g{len(proteins) + 1}"  # too short for DIAMOND's strict limit, and changed: found by profiles only
    )
    proteins[half], family_of[half] = mutate(rng, ancestor["GH18"], 0.2)[:110], "GH18"
    ko = []
    for i in range(150):
        gene = f"g{len(proteins) + 1}"
        proteins[gene] = "".join(rng.choice(list(LETTERS), 150))
        family_of[gene] = "marker" if i < 60 else "background"
        ko.append((gene, SINGLE_COPY[i % 30] if i < 60 else ("K02588" if i == 60 else "-")))
    with open(out / "proteins.faa", "w", encoding="ascii") as handle:
        handle.writelines(f">{gene}\n{s}\n" for gene, s in proteins.items())
    pd.DataFrame(ko, columns=["gene", "KO"]).to_csv(out / "gene_ko.tsv", sep="\t", index=False)

    groups = pd.read_csv(groups_file, sep="\t")
    farmland = groups["land_use"].to_numpy() == "farmland"
    table = np.zeros((len(proteins), len(groups)))
    for i, (gene, family) in enumerate(family_of.items()):
        base = {"marker": 0.5, "background": 0.6}.get(family, 0.15) * rng.lognormal(0, 0.3)
        table[i] = base * np.where(farmland, PLANTED.get(family, 1), 1)
        table[i] *= rng.lognormal(0, 0.15, len(groups))
    table = pd.DataFrame(table / table.sum(axis=0) * 1e6, index=list(proteins), columns=groups["sample"])
    table.round(2).rename_axis("gene").to_csv(out / "tpm.tsv", sep="\t")


if __name__ == "__main__":
    main(*sys.argv[1:])
