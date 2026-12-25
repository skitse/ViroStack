"""Intake check for paired FASTQ input: gzip integrity, equal record counts, read-name pairing, md5.

Each file is streamed once; its facts are cached under PROJECT/.workflow/intake by path, size,
mtime and inode (control.statcache), so a large file is not read again until it changes.

Read names are compared in three bounded samples: the first and the last ``SAMPLED_NAMES`` records
and up to ``SAMPLED_NAMES`` records spread over the whole file (every ``stride``-th record, the stride
depending only on the record count, so two files with equal counts sample the same records). Every
sampled record's mate marker (``/1`` or ``/2`` after the name, or the Casava ``1:N:``/``2:N:`` comment)
must agree with its file: read 1 carries mate 1 and read 2 mate 2. Files without markers are only
compared by name.
"""

from __future__ import annotations

import hashlib
import re
import zlib
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING

from control.config import ConfigError
from control.statcache import StatCache

if TYPE_CHECKING:
    from control.config import Context


INTAKE_DIR = ".workflow/intake"
SAMPLED_NAMES = 1000
CHUNK = 4 * 1024 * 1024
MD5_COLUMNS = {"read1": "read1_md5", "read2": "read2_md5"}
READ_NUMBER = re.compile(rb"^([12]):")
MATE_SUFFIX = re.compile(rb"/([12])$")
# Version of the cached facts; facts cached by an earlier version lack the mate sample and are rescanned.
FACTS_VERSION = 2


def parse_header(line: bytes) -> tuple[str, str]:
    """(pairing key, mate number or '') of a FASTQ header line.

    The mate is the ``/1`` or ``/2`` suffix of the name, else the read number of a Casava 1.8 comment
    (``1:N:0:...``); the key is the name without the suffix.
    """
    fields = line.strip().lstrip(b"@").split(None, 1)
    name = fields[0] if fields else b""
    suffix = MATE_SUFFIX.search(name)
    comment = READ_NUMBER.match(fields[1]) if len(fields) > 1 else None
    mate = suffix.group(1) if suffix else comment.group(1) if comment else b""
    return MATE_SUFFIX.sub(b"", name).decode("ascii", "replace"), mate.decode()


class StrideSample:
    """Header lines of records 0, s, 2s, ... of a stream; s doubles to keep at most ``limit`` records.

    Which records are kept depends only on the record count, not on how the stream is chunked.
    """

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.stride = 1
        self.kept: dict[int, bytes] = {}
        self.partial = b""
        self.line = 0  # line number of the first line in ``partial``

    def feed(self, data: bytes) -> int:
        """Keep the sampled header lines that ``data`` completes; returns the newlines in ``data``."""
        newlines = data.count(b"\n")
        if not newlines:
            self.partial += data
            return 0
        start, end = self.line, self.line + newlines  # complete lines start .. end - 1
        step = 4 * self.stride
        first = -(-start // step) * step
        if first < end:
            text = self.partial + data
            wanted = range(first, end, step)
            for number, line in zip(
                wanted, line_starts(text, newlines, [n - start for n in wanted]), strict=True
            ):
                record = number // 4
                if record % self.stride:
                    continue
                self.kept[record] = line
                if len(self.kept) > self.limit:
                    self.stride *= 2
                    self.kept = {key: value for key, value in self.kept.items() if key % self.stride == 0}
        self.partial = data[data.rfind(b"\n") + 1 :]
        self.line = end
        return newlines


def line_starts(text: bytes, newlines: int, numbers: list[int]) -> Iterator[bytes]:
    """The lines ``numbers`` (ascending, 0-based) of ``text``, which holds ``newlines`` newlines.

    Many lines are cut by one split; a few are found by jumping to their estimated offset, so a
    chunk that holds one sampled record is not split into all its lines.
    """
    if len(numbers) > 2000:
        parts = text.split(b"\n", numbers[-1] + 1)
        yield from (parts[number] for number in numbers)
        return
    width = len(text) / newlines
    position, seen = 0, 0  # ``seen`` newlines lie before ``position``
    for number in numbers:
        if number == 0:
            position, seen = 0, 0
        else:
            guess = max(position, int(number * width))
            seen += text.count(b"\n", position, guess)
            position = guess
            while seen < number:
                position = text.index(b"\n", position) + 1
                seen += 1
            while True:  # step back to just after the number-th newline
                newline = text.rindex(b"\n", 0, position)
                if seen == number:
                    position = newline + 1
                    break
                position, seen = newline, seen - 1
        yield text[position : text.index(b"\n", position)]


class Decoder:
    """Streams (possibly multi-member) gzip or plain bytes and reports the first defect."""

    def __init__(self, gzipped: bool) -> None:
        self.gzipped = gzipped
        self.current = zlib.decompressobj(31) if gzipped else None
        self.complete = True

    def feed(self, data: bytes) -> bytes:
        if not self.gzipped:
            return data
        out = []
        while data:
            out.append(self.current.decompress(data))
            self.complete = self.current.eof
            data = self.current.unused_data
            if self.current.eof and data:
                self.current = zlib.decompressobj(31)
        return b"".join(out)


def scan_fastq(sample: str, path: Path, want_md5: bool) -> dict:
    """Facts about one FASTQ file; raises ConfigError (INT001) for a corrupt or truncated file."""
    decoder = Decoder(str(path).endswith(".gz"))
    md5 = hashlib.md5() if want_md5 else None
    lines = 0
    last = b"\n"
    head = bytearray()
    tail = b""
    total = 0
    spread = StrideSample(SAMPLED_NAMES)
    try:
        with path.open("rb") as handle:
            for raw in iter(lambda: handle.read(CHUNK), b""):
                if md5 is not None:
                    md5.update(raw)
                data = decoder.feed(raw)
                if not data:
                    continue
                lines += spread.feed(data)
                last = data[-1:]
                total += len(data)
                if head.count(b"\n") < 4 * SAMPLED_NAMES:
                    head += data
                tail = (tail + data)[-CHUNK:]
    except (zlib.error, OSError, EOFError) as exc:
        raise ConfigError(
            f"sample {sample}: {path} is not a readable gzip file ({exc}); "
            f"decoded about {lines // 4} complete records before the failure",
            code="INT001",
        ) from exc
    if decoder.gzipped and not decoder.complete:
        raise ConfigError(
            f"sample {sample}: {path} is truncated (gzip stream ends early after about {lines // 4} records)",
            code="INT001",
        )
    lines += 0 if last == b"\n" else 1
    if total == 0 or lines % 4:
        raise ConfigError(
            f"sample {sample}: {path} is empty or ends in the middle of a record "
            f"({lines} lines; FASTQ needs a multiple of 4), after record {lines // 4}",
            code="INT001",
        )
    return summarize(sample, path, head, tail, total, lines, md5, spread.kept)


def summarize(
    sample: str,
    path: Path,
    head: bytearray,
    tail: bytes,
    total: int,
    lines: int,
    md5: hashlib._Hash,
    spread: dict[int, bytes] | None = None,
) -> dict:
    head_lines = bytes(head).split(b"\n")[: 4 * SAMPLED_NAMES]
    if not head_lines[0].startswith(b"@"):
        message = f"sample {sample}: {path} does not start with a FASTQ header (record 1)"
        raise ConfigError(message, code="INT001")
    head_parsed = [parse_header(line) for line in head_lines[0::4] if line]
    tail_lines = tail.split(b"\n")
    if tail_lines and tail_lines[-1] == b"":
        tail_lines.pop()
    if total > len(tail):
        tail_lines = tail_lines[1:]
    first_line = lines - len(tail_lines)
    numbered = enumerate(tail_lines, first_line)
    tail_parsed = [parse_header(line) for number, line in numbered if number % 4 == 0][-SAMPLED_NAMES:]
    spread_parsed = {record: parse_header(line) for record, line in sorted((spread or {}).items())}
    records = lines // 4
    # First sampled record (1-based) carrying each mate marker.
    mates: dict[str, int] = {}
    numbered_mates = [
        *((index, mate) for index, (_, mate) in enumerate(head_parsed, 1)),
        *((record + 1, mate) for record, (_, mate) in spread_parsed.items()),
        *((records - len(tail_parsed) + index, mate) for index, (_, mate) in enumerate(tail_parsed, 1)),
    ]
    for index, mate in sorted(numbered_mates):
        if mate and mate not in mates:
            mates[mate] = index
    return {
        "facts_version": FACTS_VERSION,
        "records": records,
        "head": [name for name, _ in head_parsed],
        "tail": [name for name, _ in tail_parsed],
        "spread": {str(record + 1): name for record, (name, _) in spread_parsed.items()},
        "mates": mates,
        "md5": md5.hexdigest() if md5 is not None else None,
    }


def file_facts(sample: str, path: Path, want_md5: bool, cache: StatCache) -> dict:
    stored = cache.get(path)
    if stored and stored.get("facts_version") == FACTS_VERSION and (not want_md5 or stored.get("md5")):
        return stored
    facts = scan_fastq(sample, path, want_md5)
    cache.put(path, facts)
    return facts


def pair_problems(sample: str, first: tuple[Path, dict], second: tuple[Path, dict]) -> list[ConfigError]:
    """The first way in which two read files are not a pair, as a list of at most one error."""
    (path1, facts1), (path2, facts2) = first, second
    if facts1["records"] != facts2["records"]:
        message = (
            f"sample {sample}: read1 has {facts1['records']} records but read2 has {facts2['records']} "
            f"({path1} vs {path2}); lost or truncated reads"
        )
        return [ConfigError(message, code="INT002")]
    marker = mate_marker_problem(sample, first, second)
    if marker is not None:
        return [marker]
    for record, name1, name2 in compared_names(facts1, facts2):
        if name1 != name2:
            return [mismatch(sample, path1, path2, record, name1, name2)]
    return []


def mate_marker_problem(
    sample: str, first: tuple[Path, dict], second: tuple[Path, dict]
) -> ConfigError | None:
    """Mate numbers in the read names that contradict the column the file is listed in."""
    (path1, facts1), (path2, facts2) = first, second
    mates1, mates2 = facts1["mates"], facts2["mates"]
    if "2" in mates1 and "1" not in mates1 and "1" in mates2 and "2" not in mates2:
        message = (
            f"sample {sample}: read1 carries mate 2 and read2 mate 1 in every sampled record; "
            f"the files look swapped ({path1}, {path2})"
        )
        return ConfigError(message, code="INT003")
    for key, path, mates, wrong in (("read1", path1, mates1, "2"), ("read2", path2, mates2, "1")):
        if wrong in mates:
            right = "1" if wrong == "2" else "2"
            message = (
                f"sample {sample}: {key} {path} carries a mate-{wrong} marker at record {mates[wrong]}, "
                f"but {key} must hold mate {right} (a swapped, repeated or interleaved file)"
            )
            return ConfigError(message, code="INT003")
    return None


def compared_names(facts1: dict, facts2: dict) -> Iterator[tuple[int, str, str]]:
    """(record number, read1 name, read2 name) of every record sampled in both files, in file order
    within the head, the spread and the tail."""
    for index, (name1, name2) in enumerate(zip(facts1["head"], facts2["head"], strict=False), start=1):
        yield index, name1, name2
    spread1, spread2 = facts1["spread"], facts2["spread"]
    for record in sorted(set(spread1) & set(spread2), key=int):
        yield int(record), spread1[record], spread2[record]
    count = min(len(facts1["tail"]), len(facts2["tail"]))
    if count:
        start = facts1["records"] - count + 1
        tails = zip(facts1["tail"][-count:], facts2["tail"][-count:], strict=True)
        for index, (name1, name2) in enumerate(tails, start=start):
            yield index, name1, name2


def mismatch(sample: str, path1: Path, path2: Path, index: int, name1: str, name2: str) -> ConfigError:
    message = (
        f"sample {sample}: read names differ at record {index}: {name1!r} in {path1} "
        f"but {name2!r} in {path2}"
    )
    return ConfigError(message, code="INT003")


def md5_problem(sample: str, path: Path, expected: str, observed: str) -> ConfigError:
    message = f"sample {sample}: md5 of {path} is {observed}, the samples table lists {expected}"
    return ConfigError(message, code="INT004")


def check_sample(sample: str, row: dict, cache: StatCache) -> list[ConfigError]:
    paths = {key: Path(row[key]) for key in ("read1", "read2")}
    expected = {key: row.get(column, "").strip().lower() for key, column in MD5_COLUMNS.items()}
    problems: list[ConfigError] = []
    facts = {}
    for key, path in paths.items():
        try:
            facts[key] = file_facts(sample, path, bool(expected[key]), cache)
        except ConfigError as exc:
            problems.append(exc)
            continue
        if expected[key] and facts[key]["md5"] != expected[key]:
            problems.append(md5_problem(sample, path, expected[key], facts[key]["md5"]))
    if len(facts) == 2:
        problems += pair_problems(sample, (paths["read1"], facts["read1"]), (paths["read2"], facts["read2"]))
    return problems


def intake_errors(ctx: Context) -> list[ConfigError]:
    """Problems in the paired reads the enabled modules consume; existing files only."""
    cache = StatCache(Path(ctx.project) / INTAKE_DIR)
    used = {Path(item) for item in ctx.input_paths}
    problems: list[ConfigError] = []
    for sample, row in ctx.sample_rows.items():
        paths = [Path(row[key]) for key in ("read1", "read2") if row.get(key)]
        if len(paths) == 2 and all(path in used and path.is_file() for path in paths):
            problems += check_sample(sample, row, cache)
    return problems
