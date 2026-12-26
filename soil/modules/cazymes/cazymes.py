"""From dbCAN's overview table to families and substrates."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pandas as pd

import community as c

HERE = Path(__file__).resolve().parent
FAMILY = re.compile(r"(?<![A-Za-z])(?:GH|GT|PL|CE|AA|CBM|cohesin|SLH|dockerin)\d*(?:_\d+)?")
SUBSTRATES = ("cellulose", "hemicellulose", "chitin", "pectin", "lignin")
# Words dbCAN-sub uses for substrates, by polymer; every other word is "other".
WORDS = {
    "cellulose": ("cellulose", "cellooligosaccharide", "cellobiose"),
    "hemicellulose": (
        "xylan arabinoxylan glucuronoxylan xyloglucan beta-mannan mannan glucomannan galactomannan "
        "mixed-linkage-glucan hemicellulose"
    ).split(),
    "chitin": ("chitin", "chitosan"),
    "pectin": ("pectin homogalacturonan polygalacturonan rhamnogalacturonan arabinan beta-galactan").split(),
    "lignin": ("lignin",),
}
DATABASE = ("CAZy.dmnd", "dbCAN.hmm", "dbCAN-sub.hmm")
ABSENT = ("", "-", "N", "NA", "nan")


def annotate(proteins, database, out, threads):
    """Runs dbCAN on proteins; returns its overview table."""
    absent = [name for name in DATABASE if not (Path(database) / name).is_file()]
    if absent:
        raise c.TableError(
            f"{database}: no {', '.join(absent)}; download with: run_dbcan database --db_dir FOLDER"
        )
    command = ["run_dbcan", "CAZyme_annotation", "--mode", "protein", "--methods", "diamond,hmm,dbCANsub"]
    command += ["--input_raw_data", proteins, "--db_dir", database, "--output_dir", out, "--threads", threads]
    done = subprocess.run([str(x) for x in command], capture_output=True, text=True)
    names = ("overview.tsv", "diamond.out", "dbCAN_hmm_results.tsv", "dbCANsub_hmm_results.tsv")
    # dbCAN logs some failures and still ends normally, so its files are checked as well
    missing = [name for name in names if not (Path(out) / name).is_file()]
    if done.returncode or missing or " ERROR " in f" {done.stderr} ":
        raise c.TableError(f"dbCAN failed: {(done.stderr or done.stdout).strip()[-600:]} {missing or ''}")
    return Path(out) / "overview.tsv"


def read_overview(path):
    """One row per gene: gene, tools (how many methods found it), families (merged), substrate (dbCAN-sub).

    dbCAN 5 gives "Recommend Results", used as it is. Tables of dbCAN 3 and 4 lack it, so the same rule is applied:
    at least two of the three methods, and then dbCAN's HMMs before dbCAN-sub before DIAMOND.
    """
    table = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False, encoding="utf-8-sig")
    table.columns = [str(x).strip() for x in table.columns]
    if "Gene ID" not in table or "#ofTools" not in table:
        raise c.TableError(f"{path}: not an overview table of dbCAN (needs the columns Gene ID and #ofTools)")
    if table["Gene ID"].duplicated().any():
        raise c.TableError(
            f"{path}: gene {table['Gene ID'][table['Gene ID'].duplicated()].iloc[0]} appears twice"
        )
    tools = pd.to_numeric(table["#ofTools"], errors="coerce")
    if tools.isna().any():
        raise c.TableError(f"{path}: #ofTools must be numbers")
    order = [x for x in ("dbCAN_hmm", "HMMER", "dbCAN_sub", "eCAMI", "Hotpep", "DIAMOND") if x in table]
    rows = []
    for (_, row), count in zip(table.iterrows(), tools):
        if "Recommend Results" in table:
            called = row["Recommend Results"]
        else:
            called = next((row[x] for x in order if row[x].strip() not in ABSENT), "") if count >= 2 else ""
        families = list(dict.fromkeys(FAMILY.findall(re.sub(r"\([^)]*\)", "", called))))
        rows.append((row["Gene ID"], int(count), families, row.get("Substrate", "-")))
    return pd.DataFrame(rows, columns=["gene", "tools", "families", "substrate"]).set_index("gene")


def read_substrates(path=HERE / "substrates.tsv"):
    table = pd.read_csv(path, sep="\t", dtype=str).set_index("family")
    return {family: tuple(row["substrates"].split(";")) for family, row in table.iterrows()}


def polymers(words):
    """dbCAN-sub's substrate words -> polymers, "other" for any word that belongs to none of the five."""
    found = []
    for word in re.split(r"[;,|+]", words):
        word = word.strip().lower()
        if word in {x.lower() for x in ABSENT}:
            continue
        found.append(next((p for p, known in WORDS.items() if word in known), "other"))
    return tuple(dict.fromkeys(found))


def main_family(name):
    return name.split("_")[0]


def assign(family, hint, known):
    """(substrates it may act on, how that is known) for one family of a gene; () for families that only bind or build.

    One substrate means assigned; several mean that the family alone cannot tell. ``hint`` are the polymers
    dbCAN-sub gives for the gene: they decide only when exactly one of them fits the family.
    """
    if main_family(family)[:2] not in ("GH", "PL", "CE", "AA"):
        return (), "not a degrading family"
    options = known.get(family) or known.get(main_family(family))
    if options and len(options) == 1:
        return options, "family"
    fitting = [p for p in hint if options is None or p in options]
    if len(fitting) == 1:
        return tuple(fitting), "dbCAN-sub"
    return (
        (options, "family") if options else (tuple(fitting), "dbCAN-sub" if fitting else "not in the table")
    )


def tabulate(genes, abundance, known):
    """(families x samples, substrates x samples, possible x samples, per family substrate, per gene rows).

    A gene counts once for each different family it carries, and once for a substrate however many of its domains
    act on it. ``possible`` adds the genes whose families fit the substrate among others: the upper bound.
    """
    by_family, sure, maybe, rows = {}, {p: [] for p in SUBSTRATES}, {p: [] for p in SUBSTRATES}, []
    for gene, row in genes.iterrows():
        hint = polymers(row["substrate"])
        calls = [(f, *assign(f, hint, known)) for f in row["families"]]
        for family in dict.fromkeys(main_family(f) for f in row["families"]):
            by_family.setdefault(family, []).append(gene)
        definite = {options[0] for _, options, _ in calls if len(options) == 1}
        possible = {p for _, options, _ in calls for p in options}
        for polymer in SUBSTRATES:
            if polymer in definite:
                sure[polymer].append(gene)
            if polymer in possible:
                maybe[polymer].append(gene)
        rows += [(gene, family, ";".join(options) or "-", basis) for family, options, basis in calls]

    def add(lists):
        return pd.DataFrame({k: abundance.loc[v].sum() for k, v in lists.items()}, index=abundance.columns).T

    number = {k: (re.match(r"\D+", k).group(), int(re.search(r"\d+|$", k).group() or 0)) for k in by_family}
    families = add({k: by_family[k] for k in sorted(by_family, key=number.get)})
    detail = pd.DataFrame(rows, columns=["gene", "family", "substrates", "basis"])
    return families, add(sure), add(maybe), detail
