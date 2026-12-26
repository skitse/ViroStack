"""Results of AMRFinderPlus or RGI as one table: gene, drug class, mechanism, and what is easily misjudged."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import community as c

EFFLUX, INACTIVATION, TARGET, UPTAKE = (
    "Efflux",
    "Inactivation",
    "Target change or protection",
    "Reduced uptake",
)
SEVERAL, UNCLEAR = "Several mechanisms", "Not stated"
MECHANISMS = (INACTIVATION, TARGET, EFFLUX, UPTAKE, SEVERAL, UNCLEAR)
# AMRFinderPlus gives no mechanism, but the names of its reference proteins follow the enzyme
BY_NAME = (
    (EFFLUX, r"efflux|transporter|\bpump\b|\bMFS\b|\bRND\b|exporter"),
    (
        TARGET,
        r"rRNA|ribosomal protection|ribosomal protein|dihydrofolate reductase|dihydropteroate synthase|"
        r"penicillin-binding|D-ala|D-lac|D-ser|phosphoethanolamine|pentapeptide|\bligase\b|cell wall|"
        r"methyltransferase|\bRNA polymerase|gyrase|topoisomerase|translation factor|target",
    ),
    (
        INACTIVATION,
        r"lactamase|acetyltransferase|phosphotransferase|nucleotidyltransferase|adenylyltransferase|\besterase|"
        r"hydrolase|monooxygenase|glycosyltransferase|glutathione transferase|thiol transferase|inactivat|"
        r"destructase|\blyase|bleomycin binding|nucleotidylyltransferase",
    ),
    (UPTAKE, r"\bporin\b|permeability"),
)
CARD = {
    "antibiotic efflux": EFFLUX,
    "antibiotic inactivation": INACTIVATION,
    "antibiotic target alteration": TARGET,
    "antibiotic target protection": TARGET,
    "antibiotic target replacement": TARGET,
    "reduced permeability to antibiotic": UPTAKE,
}
BETA_LACTAMS = {"penam", "penem", "cephalosporin", "cephamycin", "carbapenem", "monobactam", "beta-lactam"}
MLS = {"macrolide", "lincosamide", "streptogramin", "streptogramin a", "streptogramin b", "ketolide"}
FILES = ("AMRProt.fa", "AMRProt.fa.phr", "AMR.LIB", "AMR.LIB.h3m", "fam.tsv", "version.txt")
COLUMNS = ["gene", "symbol", "name", "drug_class", "mechanism", "efflux", "identity", "partial", "mutation"]


def annotate(proteins, database, out, threads):
    """Runs AMRFinderPlus on proteins; returns its table. (path)"""
    absent = [name for name in FILES if not (Path(database) / name).is_file()]
    if absent:
        raise c.TableError(
            f"{database}: no {', '.join(absent)}; download and index the database with: amrfinder_update -d FOLDER "
            "and give the folder named after its version"
        )
    command = ["amrfinder", "-p", proteins, "-d", database, "--plus", "--threads", threads, "-o", out]
    environment = {**os.environ, "CONDA_PREFIX": os.environ.get("CONDA_PREFIX", sys.prefix)}
    done = subprocess.run([str(x) for x in command], capture_output=True, text=True, env=environment)
    if done.returncode or not Path(out).is_file():
        raise c.TableError(f"AMRFinderPlus failed: {done.stderr.strip()[-600:]}")
    return Path(out)


def drug_class(words):
    """One class per gene. Several beta-lactams are one class, so are macrolides, lincosamides and streptogramins."""
    found = {w.strip().lower().replace(" antibiotic", "") for w in re.split(r"[;/]", words)} - {
        "",
        "na",
        "n/a",
    }
    if not found:
        return "Not stated"
    if found <= BETA_LACTAMS:
        return "Beta-lactam"
    if found <= MLS:
        return "MLS (macrolide, lincosamide, streptogramin)" if len(found) > 1 else found.pop().capitalize()
    if len(found) > 1 or found <= {"multidrug", "efflux"}:
        return "Multidrug or efflux"
    return found.pop().capitalize()


def by_name(name):
    return next((m for m, pattern in BY_NAME if re.search(pattern, name, re.IGNORECASE)), UNCLEAR)


def by_card(words):
    found = {CARD.get(w.strip().lower(), UNCLEAR) for w in words.split(";") if w.strip()}
    return found.pop() if len(found) == 1 else (SEVERAL if found else UNCLEAR)


def column(table, *names):
    """The first of several names a column has had in different versions."""
    for name in names:
        if name in table:
            return table[name]
    raise c.TableError(f"the annotation table has none of the columns {', '.join(names)}")


def read_results(path):
    """(one row per gene, tool, how many rows were left out and why)."""
    table = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False, encoding="utf-8-sig")
    table.columns = [str(x).strip() for x in table.columns]
    if "Cut_Off" in table and "Drug Class" in table:
        rows, left = read_rgi(table)
        tool = "RGI"
    elif "Class" in table and "Method" in table:
        rows, left = read_amrfinder(table)
        tool = "AMRFinderPlus"
    else:
        raise c.TableError(f"{path}: not a table of AMRFinderPlus or of RGI main")
    rows = pd.DataFrame(rows, columns=COLUMNS)
    # A fused gene has a row for each part
    joined = rows.groupby("gene", sort=False).agg(
        {
            "symbol": lambda x: "/".join(dict.fromkeys(x)),
            "name": lambda x: "; ".join(dict.fromkeys(x)),
            "drug_class": lambda x: x.iloc[0] if x.nunique() == 1 else "Multidrug or efflux",
            "mechanism": lambda x: x.iloc[0] if x.nunique() == 1 else SEVERAL,
            "efflux": "any",
            "identity": "min",
            "partial": "any",
            "mutation": "any",
        }
    )
    return joined, tool, left


def read_amrfinder(table):
    """Resistance genes only; stress and virulence genes, which --plus adds, are left out."""
    kind = column(table, "Type", "Element type")
    subtype = column(table, "Subtype", "Element subtype")
    genes = column(table, "Protein id", "Protein identifier")
    name = column(table, "Element name", "Sequence name")
    keep = (kind == "AMR") & ~genes.isin(["", "NA"])
    left = {"not resistance": int((kind != "AMR").sum()), "no protein": int(((kind == "AMR") & ~keep).sum())}
    identity = pd.to_numeric(
        column(table, "% Identity to reference", "% Identity to reference sequence"), errors="coerce"
    )
    rows = zip(
        genes,
        column(table, "Element symbol", "Gene symbol"),
        name,
        table["Class"].map(drug_class),
        name.map(by_name),
        name.map(by_name) == EFFLUX,
        identity,
        table["Method"].str.contains("PARTIAL|INTERNAL_STOP"),
        subtype.str.startswith("POINT"),
    )
    return [row for row, wanted in zip(rows, keep) if wanted], left


def read_rgi(table):
    """Perfect and Strict hits; Loose ones are far below the curated thresholds of CARD."""
    keep = table["Cut_Off"].isin(["Perfect", "Strict"])
    model = column(table, "Model_type")
    covered = pd.to_numeric(column(table, "Percentage Length of Reference Sequence"), errors="coerce")
    rows = zip(
        column(table, "ORF_ID").str.split().str[0],  # RGI keeps the whole FASTA header
        column(table, "Best_Hit_ARO"),
        column(table, "AMR Gene Family"),
        table["Drug Class"].map(drug_class),
        column(table, "Resistance Mechanism").map(by_card),
        column(table, "Resistance Mechanism").str.contains("efflux"),
        pd.to_numeric(column(table, "Best_Identities"), errors="coerce"),
        covered < 90,
        model.str.contains("variant|rRNA|overexpression|knockout", case=False),
    )
    left = {"loose": int((table["Cut_Off"] == "Loose").sum())}
    return [row for row, wanted in zip(rows, keep) if wanted], left


def tabulate(found, values, by):
    """Total abundance by a column of ``found``, most abundant first."""
    table = values.loc[found.index].groupby(found[by].to_numpy()).sum()
    return table.loc[table.mean(axis=1).sort_values(ascending=False, kind="stable").index]


def share(found, values, chosen):
    """Part of the total abundance in the chosen genes, over all samples."""
    total = values.loc[found.index].to_numpy().sum()
    return float(values.loc[found.index[np.asarray(chosen, bool)]].to_numpy().sum() / total) if total else 0.0
