"""Gene clusters of GECCO or antiSMASH, and how many a sample holds for the lengths of its contigs."""

from __future__ import annotations

import json
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import community as c
from community.genes import FASTA, read_fasta

TYPES = ("NRP", "Polyketide", "RiPP", "Terpene", "Saccharide", "Alkaloid", "Hybrid", "Other")
# antiSMASH's categories in GECCO's words
CATEGORIES = {
    "NRPS": "NRP",
    "PKS": "Polyketide",
    "RiPP": "RiPP",
    "terpene": "Terpene",
    "saccharide": "Saccharide",
}
COLUMNS = ["sample", "contig", "start", "end", "type", "product", "on_edge"]
RESULT = re.compile(r"(\.clusters\.tsv|\.json)$")


def find(files, out, threads):
    """Runs GECCO on every sample; returns the folder of its cluster tables."""

    def one(item):
        sample, path = item
        folder = Path(out) / f"run-{sample}"
        command = ["gecco", "-q", "run", "-g", str(path), "-o", str(folder), "--force-tsv", "-j", "1"]
        done = subprocess.run(command, capture_output=True, text=True)
        made = list(folder.glob("*.clusters.tsv"))
        if done.returncode or len(made) != 1:
            raise c.TableError(f"GECCO failed on {path}: {(done.stderr or done.stdout).strip()[-500:]}")
        made[0].replace(Path(out) / f"{sample}.clusters.tsv")

    with ThreadPoolExecutor(max(1, int(threads))) as pool:
        list(pool.map(one, files.items()))
    return Path(out)


def read_gecco(path, sample, lengths, edge):
    if path.stat().st_size == 0:
        return []
    table = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    if not {"sequence_id", "start", "end", "type"} <= set(table.columns):
        raise c.TableError(f"{path}: not a cluster table of GECCO")
    rows = []
    for contig, start, end, kind in table[["sequence_id", "start", "end", "type"]].itertuples(index=False):
        parts = [x for x in kind.split(";") if x and x != "Unknown"]
        name = "Hybrid" if len(parts) > 1 else (parts[0] if parts and parts[0] in TYPES else "Other")
        start, end, length = int(start), int(end), lengths.get(contig, 0)
        rows.append((sample, contig, start, end, name, kind, start <= edge or end > length - edge))
    return rows


def read_antismash(path, sample):
    """Regions of an antiSMASH result (JSON); it says itself which ones run into the end of a contig."""
    with open(path, encoding="utf-8") as handle:
        try:
            records = json.load(handle)["records"]
        except (ValueError, KeyError, TypeError):
            raise c.TableError(f"{path}: not a result file of antiSMASH") from None
    rows = []
    for record in records:
        kinds = [
            (*spans(f["location"]), f["qualifiers"].get("category", ["other"])[0])
            for f in record["features"]
            if f["type"] == "protocluster"
        ]
        for feature in record["features"]:
            if feature["type"] != "region":
                continue
            start, end = spans(feature["location"])
            inside = {CATEGORIES.get(k, "Other") for a, b, k in kinds if a >= start and b <= end}
            name = "Hybrid" if len(inside) > 1 else (inside.pop() if inside else "Other")
            products = ";".join(feature["qualifiers"]["product"])
            edge = feature["qualifiers"]["contig_edge"] == ["True"]
            rows.append((sample, record["id"], start + 1, end, name, products, edge))
    return rows


def spans(location):
    numbers = [int(x) for x in re.findall(r"\d+", location)]
    return min(numbers), max(numbers)


def read_results(folder, lengths, edge):
    """(clusters of all samples, name of the tool). ``lengths``: {sample: {contig: length}}."""
    folder = Path(folder)
    files = [folder] if folder.is_file() else [p for p in sorted(folder.rglob("*")) if RESULT.search(p.name)]
    found = {}
    for path in files:
        sample = FASTA.sub("", RESULT.sub("", path.name))
        if sample not in lengths and path.parent.name in lengths:
            sample = path.parent.name  # antiSMASH names its folder, not always its files
        if sample not in lengths:
            continue
        if sample in found:
            raise c.TableError(f"{folder}: two results for sample {sample}: {found[sample]} and {path}")
        found[sample] = path
    absent = [s for s in lengths if s not in found]
    if absent:
        raise c.TableError(
            f"{folder}: no result (SAMPLE.clusters.tsv of GECCO or SAMPLE.json of antiSMASH) for {', '.join(absent[:5])}; "
            "if a sample was searched and nothing was found, add an empty SAMPLE.clusters.tsv"
        )
    if len({p.suffix for p in found.values() if p.stat().st_size}) > 1:
        raise c.TableError(
            f"{folder}: results of GECCO and antiSMASH are mixed; their numbers cannot be compared"
        )
    tool = "antiSMASH" if any(p.suffix == ".json" for p in found.values()) else "GECCO"
    rows = []
    for sample, path in found.items():
        own = (
            read_antismash(path, sample)
            if path.suffix == ".json"
            else read_gecco(path, sample, lengths[sample], edge)
        )
        unknown = [r[1] for r in own if r[1] not in lengths[sample]]
        if unknown:
            raise c.TableError(f"{path}: contig {unknown[0]} is not among the contigs of {sample}")
        rows += own
    return pd.DataFrame(rows, columns=COLUMNS), tool


def contig_lengths(files):
    return {sample: {name: len(seq) for name, seq in read_fasta(path)} for sample, path in files.items()}


def n50(lengths):
    ordered = np.sort(np.asarray(lengths))[::-1]
    return int(ordered[np.searchsorted(ordered.cumsum(), ordered.sum() / 2)]) if len(ordered) else 0


def length_bins(lengths, shortest):
    """Class of every length: each class reaches 1.41 times further than the one before."""
    return np.floor(2 * np.log2(np.asarray(lengths, float) / shortest) + 1e-9).astype(int)


def expected(table, shortest):
    """Clusters each sample would have if contigs of the same length held equally many in all samples.

    ``table``: one row per contig with sample, length and clusters. Within each class of length the rate is that of
    all samples together, so a poorer assembly expects as many cut and doubly counted clusters as it should.
    """
    bins = length_bins(table["length"], shortest)
    totals = table.groupby(bins)[["clusters", "length"]].sum()
    rate = totals["clusters"] / totals["length"]
    return (table["length"] * rate.loc[bins].to_numpy()).groupby(table["sample"], sort=False).sum()


def overlap(table, labels, shortest):
    """Smallest share of assembled bases in contigs of the same lengths, over all pairs of groups (0 to 1)."""
    bins = length_bins(table["length"], shortest)
    bases = table["length"].groupby([table["sample"].map(labels), bins]).sum().unstack(fill_value=0)
    share = bases.div(bases.sum(axis=1), axis=0).to_numpy()
    pairs = [np.minimum(a, b).sum() for i, a in enumerate(share) for b in share[i + 1 :]]
    return min(pairs) if pairs else 1.0
