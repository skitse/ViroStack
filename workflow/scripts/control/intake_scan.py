"""From a sequencing delivery to a sample table, with every guess shown to a person first.

``scan`` looks at FASTQ files under delivery folders, reads only file names, the first read of
each file and the provider's checksum files, and writes a proposal: ``units.tsv`` (one row per
read pair: sample, unit, read1, read2, checksums) and ``report.md`` (what it assumed and every
ambiguity). It changes nothing in the delivery and never infers treatment, replicate or time
point from a name.

``build`` takes the confirmed ``units.tsv``. A sample with one unit points at the delivered
files. A sample with several units (lanes, top-up or rerun sequencing) gets merged files in
``PROJECT/inputs/SAMPLE/``, concatenated in the order of the table (concatenated gzip members
are valid gzip), with ``merge.json`` recording each source's path, size and MD5. Provider MD5s
are checked while copying; the sample table carries the MD5 of what the workflow will read, so
the run-time intake check verifies them again.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from control.config import ConfigError
from control.intake import parse_header

FASTQ = re.compile(r"\.(fastq|fq)(\.gz)?$", re.IGNORECASE)
CHECKSUM_FILES = re.compile(r"(^md5.*\.txt$|\.md5$|^checksums?\.txt$)", re.IGNORECASE)
SHEETS = re.compile(r"\.(xlsx|xls|csv|tsv)$", re.IGNORECASE)
SAMPLE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
READ_TOKEN = re.compile(r"^R?([12])$", re.IGNORECASE)
LANE_TOKEN = re.compile(r"^L\d{1,3}$", re.IGNORECASE)
NUMBER_TOKEN = re.compile(r"^S\d+$")
TRAILING = {"001", "raw", "clean", "trimmed", "filtered"}
UNIT_COLUMNS = ["sample", "unit", "read1", "read2", "read1_md5", "read2_md5", "notes"]
CHUNK = 4 * 1024 * 1024


@dataclass
class Found:
    path: Path
    sample: str
    read: str  # "1", "2" or ""
    lane: str
    first_read: str = ""
    md5: str = ""


@dataclass
class Proposal:
    units: list[dict] = field(default_factory=list)
    ambiguities: list[str] = field(default_factory=list)
    checksum_files: list[Path] = field(default_factory=list)
    sheets: list[Path] = field(default_factory=list)


def parse_name(name: str) -> tuple[str, str, str]:
    """(sample guess, read 1/2/'', lane token) from a FASTQ file name."""
    sample, read, lane, _ = parse_name_with_key(name)
    return sample, read, lane


def parse_name_with_key(name: str) -> tuple[str, str, str, str]:
    """Like parse_name, plus the name with the read marker blanked, which mates share."""
    stem = FASTQ.sub("", name)
    tokens = re.split(r"([._-])", stem)
    words = tokens[0::2]
    read = lane = ""
    read_index = None
    cut = len(words)
    for index in range(len(words) - 1, 0, -1):
        word = words[index]
        if word.lower() in TRAILING and index == cut - 1:
            cut = index
        elif READ_TOKEN.match(word) and not read:
            read, cut, read_index = READ_TOKEN.match(word).group(1), index, index
        elif LANE_TOKEN.match(word) and not lane:
            lane, cut = word.upper(), index
        elif NUMBER_TOKEN.match(word) and index == cut - 1:
            cut = index
        else:
            break
    sample = "".join(tokens[: max(1, 2 * cut - 1)])
    keyed = list(tokens)
    if read_index is not None:
        keyed[2 * read_index] = "#"
    return sample, read, lane, "".join(keyed)


def first_read_name(path: Path) -> str:
    opener = gzip.open if path.name.lower().endswith(".gz") else open
    try:
        with opener(path, "rb") as handle:
            return parse_header(handle.readline())[0]
    except (OSError, EOFError):
        return ""


def provider_checksums(files: list[Path]) -> dict[str, str]:
    """File name -> MD5 from provider checksum files (``md5  path`` or ``path  md5`` lines)."""
    found = {}
    for path in files:
        for line in path.read_text(errors="replace").splitlines():
            parts = line.replace("*", " ").split()
            if len(parts) < 2:
                continue
            digest = next((part for part in parts if re.fullmatch(r"[0-9a-fA-F]{32}", part)), None)
            names = [part for part in parts if part != digest]
            if digest and names:
                found[Path(names[-1]).name] = digest.lower()
    return found


def scan(directories: list[Path]) -> Proposal:
    proposal = Proposal()
    files = delivered_files(directories, proposal)
    found = describe_files(files, provider_checksums(proposal.checksum_files))
    note_repeated_names(files, proposal)
    units_per_sample: dict[str, list[dict]] = {}
    for (sample, lane, parent, _), mates in sorted(pair_mates(found, proposal).items()):
        unit = propose_unit(sample, lane or Path(parent).name, mates, proposal)
        if unit is not None:
            units_per_sample.setdefault(sample, []).append(unit)
    for sample, units in units_per_sample.items():
        if len(units) > 1:
            proposal.ambiguities.append(merge_question(sample, units))
        proposal.units.extend(units)
    if not proposal.checksum_files:
        proposal.ambiguities.append(
            "No provider checksum file found; transfers cannot be verified against the provider"
        )
    return proposal


def delivered_files(directories: list[Path], proposal: Proposal) -> list[Path]:
    """FASTQ files under the folders; checksum files and sheets go into the proposal."""
    files: list[Path] = []
    for directory in directories:
        for path in sorted(Path(directory).rglob("*")):
            if not path.is_file():
                continue
            if FASTQ.search(path.name):
                files.append(path.resolve())
            elif CHECKSUM_FILES.search(path.name):
                proposal.checksum_files.append(path.resolve())
            elif SHEETS.search(path.name):
                proposal.sheets.append(path.resolve())
    return files


def describe_files(files: list[Path], checksums: dict[str, str]) -> list[Found]:
    found = []
    for path in files:
        sample, read, lane = parse_name(path.name)
        found.append(Found(path, sample, read, lane, first_read_name(path), checksums.get(path.name, "")))
    return found


def note_repeated_names(files: list[Path], proposal: Proposal) -> None:
    by_name: dict[str, list[Path]] = {}
    for path in files:
        by_name.setdefault(path.name, []).append(path)
    for name, paths in by_name.items():
        if len(paths) > 1:
            proposal.ambiguities.append(
                f"Same file name in {len(paths)} places: {name} ({', '.join(map(str, paths))})"
            )


def pair_mates(found: list[Found], proposal: Proposal) -> dict[tuple, dict[str, Found]]:
    """(sample, lane, folder, name without its read marker) -> {"1": file, "2": file}."""
    pairs: dict[tuple, dict[str, Found]] = {}
    for item in found:
        if not item.read:
            proposal.ambiguities.append(f"No R1/R2 in the name, not paired: {item.path}")
            continue
        key = (item.sample, item.lane, str(item.path.parent), parse_name_with_key(item.path.name)[3])
        if item.read in pairs.get(key, {}):
            proposal.ambiguities.append(f"Two read-{item.read} files share one pairing name: {item.path}")
            continue
        pairs.setdefault(key, {})[item.read] = item
    return pairs


def propose_unit(sample: str, unit: str, mates: dict[str, Found], proposal: Proposal) -> dict | None:
    """The units.tsv row of one read pair; None when a mate is missing."""
    if set(mates) != {"1", "2"}:
        only = next(iter(mates.values()))
        proposal.ambiguities.append(f"Read {only.read} has no partner: {only.path}")
        return None
    one, two = mates["1"], mates["2"]
    notes = []
    if one.first_read and two.first_read and one.first_read != two.first_read:
        notes.append("first read names differ")
        proposal.ambiguities.append(
            f"{sample}: first read names differ between {one.path.name} and {two.path.name}"
        )
    if not one.md5 or not two.md5:
        notes.append("no provider md5")
    if not SAMPLE_ID.match(sample):
        notes.append("sample name needs renaming")
        proposal.ambiguities.append(
            f"Sample name {sample!r} has characters the workflow does not accept; rename it in units.tsv"
        )
    return {
        "sample": sample,
        "unit": unit,
        "read1": str(one.path),
        "read2": str(two.path),
        "read1_md5": one.md5,
        "read2_md5": two.md5,
        "notes": "; ".join(notes),
    }


def merge_question(sample: str, units: list[dict]) -> str:
    listed = ", ".join(f"{unit['unit']} ({Path(unit['read1']).parent.name})" for unit in units)
    return (
        f"{sample}: {len(units)} units ({listed}) will be merged into one sample; confirm they are "
        "the same biological sample and library, or give them different sample names"
    )


def write_proposal(proposal: Proposal, directories: list[Path], out: Path) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    units, report = out / "units.tsv", out / "report.md"
    for path in (units, report):
        if path.exists():
            raise ConfigError(f"Refusing to overwrite {path}; choose a new --batch name", code="INT005")
    with units.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=UNIT_COLUMNS, delimiter="\t")
        writer.writeheader()
        writer.writerows(proposal.units)
    samples = sorted({unit["sample"] for unit in proposal.units})
    lines = [
        "# Intake proposal",
        "",
        "Scanned: " + ", ".join(str(directory) for directory in directories),
        f"Read pairs: {len(proposal.units)}; proposed samples: {len(samples)}",
        "Checksum files: " + (", ".join(map(str, proposal.checksum_files)) or "none"),
        "Provider sheets (compare sample names by hand): " + (", ".join(map(str, proposal.sheets)) or "none"),
        "",
        "## Ambiguities to resolve before build",
        "",
        *(f"- {item}" for item in proposal.ambiguities),
        *(["- none"] if not proposal.ambiguities else []),
        "",
        "## How sample names were guessed",
        "",
        "From file names only: the R1/R2 marker, lane (L001), sample number (S12) and suffixes such as",
        "001, raw or clean were removed. Names say nothing about treatment, replicate or time point;",
        "those come from the user. Edit units.tsv, then run `pipeline.py intake build`.",
    ]
    report.write_text("\n".join(lines) + "\n")
    return [units, report]


def read_units(path: Path) -> dict[str, list[dict]]:
    with Path(path).open(newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        missing = {"sample", "unit", "read1", "read2"} - set(reader.fieldnames or [])
        if missing:
            raise ConfigError(f"{path} lacks columns: {', '.join(sorted(missing))}", code="INT005")
        grouped: dict[str, list[dict]] = {}
        for row in reader:
            sample = row["sample"].strip()
            if not SAMPLE_ID.match(sample):
                raise ConfigError(f"Unsafe or empty sample ID in {path}: {sample!r}", code="INT005")
            for key in ("read1", "read2"):
                if not Path(row[key]).is_file():
                    raise ConfigError(f"{sample}: {key} {row[key]} does not exist", code="INT005")
            grouped.setdefault(sample, []).append(row)
    if not grouped:
        raise ConfigError(f"{path} lists no read pairs", code="INT005")
    return grouped


def copy_with_md5(sources: list[tuple[Path, str]], target: Path) -> tuple[list[dict], str]:
    """Concatenate sources into target; returns each source's facts and the target MD5."""
    facts, total = [], hashlib.md5()
    part = target.with_name(target.name + ".part")
    with part.open("wb") as out:
        for source, expected in sources:
            digest, size = hashlib.md5(), 0
            with source.open("rb") as handle:
                while chunk := handle.read(CHUNK):
                    digest.update(chunk)
                    total.update(chunk)
                    out.write(chunk)
                    size += len(chunk)
            observed = digest.hexdigest()
            if expected and expected.lower() != observed:
                part.unlink()
                raise ConfigError(
                    f"MD5 of {source} is {observed}, the provider lists {expected}", code="INT004"
                )
            facts.append({"path": str(source), "size": size, "md5": observed})
    part.rename(target)
    return facts, total.hexdigest()


def build(units_file: Path, project: Path, samples_out: Path, replace: bool = False) -> list[str]:
    grouped = read_units(units_file)
    if samples_out.exists() and not replace:
        raise ConfigError(f"Refusing to overwrite {samples_out}; pass --replace to rewrite it", code="INT005")
    rows, lines = [], []
    for sample, units in grouped.items():
        if len(units) == 1:
            unit = units[0]
            rows.append(
                {
                    "sample": sample,
                    "read1": unit["read1"],
                    "read2": unit["read2"],
                    "read1_md5": unit.get("read1_md5", ""),
                    "read2_md5": unit.get("read2_md5", ""),
                }
            )
            lines.append(f"{sample}: 1 unit, delivered files used as they are")
            continue
        if not all(unit[key].lower().endswith(".gz") for unit in units for key in ("read1", "read2")):
            raise ConfigError(f"{sample}: merging needs every unit gzip-compressed", code="INT005")
        folder = project / "inputs" / sample
        folder.mkdir(parents=True, exist_ok=True)
        receipt, outputs = {"sample": sample, "units": [unit["unit"] for unit in units]}, {}
        for key in ("read1", "read2"):
            target = folder / f"{sample}_R{key[-1]}.fastq.gz"
            if target.exists():
                raise ConfigError(f"{target} exists; a merge is never redone over an old one", code="INT005")
            sources = [(Path(unit[key]), unit.get(f"{key}_md5", "")) for unit in units]
            facts, digest = copy_with_md5(sources, target)
            receipt[key] = {"sources": facts, "output": str(target), "md5": digest}
            outputs[key], outputs[f"{key}_md5"] = str(target), digest
        (folder / "merge.json").write_text(json.dumps(receipt, indent=2) + "\n")
        rows.append({"sample": sample, **outputs})
        lines.append(f"{sample}: {len(units)} units merged into {folder}")
    with samples_out.open("w", newline="") as handle:
        columns = ["sample", "read1", "read2", "contigs", "viral_candidates", "read1_md5", "read2_md5"]
        writer = csv.DictWriter(handle, fieldnames=columns, delimiter="\t", restval="")
        writer.writeheader()
        writer.writerows(rows)
    lines.append(
        f"Wrote {samples_out} ({len(rows)} samples). `check` verifies pairing and MD5s before a run."
    )
    return lines
