"""Content sanity checks for resource files and cheap, computed record counts.

Pitfalls these guard against (real incidents): an HTML error page saved as a
database file, a truncated .gz, an HMM file that was never pressed, and a
built library that silently holds a fraction of the upstream records.
Counts are always computed here, never typed by hand.
"""

from __future__ import annotations

import gzip
import re
import zlib
from pathlib import Path
from typing import BinaryIO, Callable, Iterator

SNIFF_BYTES = 4096
CHUNK_BYTES = 1 << 20
COUNT_LIMIT_BYTES = 1 << 30
GZIP_MAGIC = b"\x1f\x8b"
HMM_INDEX_SUFFIXES = (".h3f", ".h3i", ".h3m", ".h3p")
BLAST_SETS = ((".nsq", ".nin", ".nhr"), (".psq", ".pin", ".phr"))
FASTA_SUFFIXES = (".fa", ".fasta", ".fna", ".faa", ".ffn")
TABLE_SUFFIXES = (".tsv", ".csv")
COUNTED_KINDS = {"fasta", "hmm", "table"}


class ContentError(ValueError):
    """A resource file is not the data it claims to be."""


def looks_like_html(head: bytes) -> bool:
    text = head.lstrip().lower()
    return text.startswith(b"<!doctype") or text.startswith(b"<html")


def file_kind(name: str) -> tuple[str, bool]:
    """Return (format kind, is_gzip) from the file name."""
    lowered = name.lower()
    gz = lowered.endswith(".gz")
    if gz:
        lowered = lowered[:-3]
    if lowered.endswith(".hmm"):
        return "hmm", gz
    if lowered.endswith(FASTA_SUFFIXES):
        return "fasta", gz
    if lowered.endswith(TABLE_SUFFIXES):
        return "table", gz
    return "other", gz


def _is_record_line(line: bytes, kind: str) -> bool:
    if kind == "fasta":
        return line.startswith(b">")
    if kind == "hmm":
        return line.startswith(b"HMMER3/")
    return bool(line.strip())


def _count_stream(chunks: Iterator[bytes], kind: str) -> int:
    count = 0
    carry = b""
    for chunk in chunks:
        lines = (carry + chunk).split(b"\n")
        carry = lines.pop()
        count += sum(1 for line in lines if _is_record_line(line, kind))
    if carry and _is_record_line(carry, kind):
        count += 1
    return max(count - 1, 0) if kind == "table" else count


def _chunks(handle: BinaryIO) -> Iterator[bytes]:
    for chunk in iter(lambda: handle.read(CHUNK_BYTES), b""):
        yield chunk


def _read_gzip(item: Path, kind: str, rel: str, count: bool) -> tuple[bytes, int | None]:
    """Read to the end (the equivalent of gzip -t) and optionally count records."""
    with item.open("rb") as raw:
        if raw.read(2) != GZIP_MAGIC:
            raise ContentError(f"{rel}: named .gz but is not gzip data (a saved web page or a wrong file?)")
    head = b""
    records = None
    try:
        with gzip.open(item, "rb") as handle:
            first = handle.read(SNIFF_BYTES)
            head = first
            rest = _chunks(handle)
            if count:
                records = _count_stream(_prepend(first, rest), kind)
            else:
                for _ in rest:
                    pass
    except (EOFError, OSError, zlib.error) as exc:
        raise ContentError(f"{rel}: gzip stream is truncated or corrupt ({exc})") from exc
    return head, records


def _prepend(first: bytes, rest: Iterator[bytes]) -> Iterator[bytes]:
    yield first
    yield from rest


def check_file(item: Path, rel: str, *, deep: bool) -> int | None:
    """Validate one file; return its record count, or None when not counted.

    deep=False is the cheap structure pass (first bytes only); deep=True also
    streams .gz members to the end and counts records.
    """
    kind, gz = file_kind(item.name)
    with item.open("rb") as handle:
        head = handle.read(SNIFF_BYTES)
    if looks_like_html(head):
        raise ContentError(f"{rel}: contains an HTML page, not data (a failed download saved as the file?)")
    records = None
    if gz:
        if head[:2] != GZIP_MAGIC:
            raise ContentError(f"{rel}: named .gz but is not gzip data (a saved web page or a wrong file?)")
        if deep:
            inner, records = _read_gzip(item, kind, rel, kind in COUNTED_KINDS)
            if looks_like_html(inner):
                raise ContentError(f"{rel}: gzip holds an HTML page, not data")
        return records
    if kind == "hmm" and not head.startswith(b"HMMER3"):
        raise ContentError(f"{rel}: .hmm file does not start with the HMMER3 header")
    if deep and kind in COUNTED_KINDS and item.stat().st_size <= COUNT_LIMIT_BYTES:
        with item.open("rb") as handle:
            records = _count_stream(_chunks(handle), kind)
    return records


def nonempty(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def check_indexes(item: Path, rel: str, *, require_hmm_index: bool = False) -> None:
    """Pressed HMM and BLAST sidecar sets must be complete, never half present."""
    if item.name.lower().endswith(".hmm"):
        wanted = [item.name + suffix for suffix in HMM_INDEX_SUFFIXES]
        started = any((item.parent / name).exists() for name in wanted)
        missing = [name for name in wanted if not nonempty(item.parent / name)]
        if (started or require_hmm_index) and missing:
            raise ContentError(
                f'{rel}: HMM index incomplete; missing or empty {", ".join(missing)} ' '(run hmmpress)'
            )
        return
    for group in BLAST_SETS:
        alternatives = "|".join(re.escape(suffix) for suffix in group)
        found = re.fullmatch(r"(.+?)(\.\d{2,3})?(" + alternatives + ")", item.name)
        if not found:
            continue
        base = found.group(1) + (found.group(2) or "")
        missing = [base + suffix for suffix in group if not nonempty(item.parent / (base + suffix))]
        if missing:
            raise ContentError(f'{rel}: BLAST index incomplete; missing or empty {", ".join(missing)}')


def check_record_expectations(
    observed: dict, spec: dict, name: str, match: Callable[[str, str], bool]
) -> None:
    """Compare computed counts with registry min_records / expected_records."""
    for key, exact in (("min_records", False), ("expected_records", True)):
        for pattern, wanted in (spec.get(key) or {}).items():
            hits = {rel: count for rel, count in observed.items() if match(rel, pattern)}
            if not hits:
                raise ContentError(f"{name}: no counted file matches {key} pattern {pattern}")
            uncounted = [rel for rel, count in hits.items() if count is None]
            if uncounted:
                raise ContentError(f'{name}: cannot count records in {", ".join(uncounted)} for {key}')
            total = sum(hits.values())
            if (exact and total != wanted) or (not exact and total < wanted):
                relation = "differs from" if exact else "is below"
                raise ContentError(
                    f"{name}: {pattern} has {total} records, which {relation} the registry "
                    f"{key} {wanted}; an incomplete or filtered library?"
                )
