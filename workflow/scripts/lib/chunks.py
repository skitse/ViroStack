"""Chunking: split one step's input into pieces that Snakemake runs as separate jobs, then merge in order.

A module chunks a step only when the step's result for one record does not depend on the other records
(per-sequence or per-genome tools), and it proves that with :func:`equal_when_split` in a test. The chunk
count is a module parameter under ``chunks:`` in its template (default 1, registered in
``config/operational_parameters.yaml``) read with ``CTX.chunk_count(module, step)``; with 1 the module
keeps its unsplit rule, so the plan is unchanged. See
``skills/virome-maintain/references/chunking.md``.

    python -m lib.chunks split-fasta --input IN.fa --outputs a.fa b.fa c.fa
    python -m lib.chunks merge-tables --inputs a.tsv b.tsv --output OUT.tsv --header-lines 1

Splitting keeps record order and makes contiguous pieces balanced by sequence length, so concatenating
the pieces gives the input back. A piece may be empty (0 bytes) when there are fewer records than
pieces; the chunked rule must accept that. Merging concatenates in the order given, keeps the first
table's header and requires every other table to have the same header (an empty table, 0 bytes, adds
nothing).
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from pathlib import Path


def read_fasta(text: str) -> list[tuple[str, str]]:
    """(header line, sequence lines) records of a FASTA text, in order."""
    records: list[tuple[str, str]] = []
    for line in text.splitlines(keepends=True):
        if line.startswith(">"):
            records.append((line, ""))
        elif records:
            records[-1] = (records[-1][0], records[-1][1] + line)
        elif line.strip():
            raise ValueError("FASTA text does not start with a '>' header")
    return records


def sequence_length(record: tuple[str, str]) -> int:
    return sum(len(line.strip()) for line in record[1].splitlines())


def split_records(records: list, pieces: int) -> list[list]:
    """Contiguous pieces in input order, each close to an equal share of the total sequence length; every
    piece gets at least one record while records last (pieces past the last record stay empty)."""
    if pieces < 1:
        raise ValueError("the number of pieces must be at least 1")
    out: list[list] = [[] for _ in range(pieces)]
    lengths = [max(sequence_length(record), 1) for record in records]
    total, done, index = sum(lengths), 0, 0
    for position, (record, length) in enumerate(zip(records, lengths)):  # noqa: B905
        left = len(records) - position  # records not yet placed, this one included
        while (
            index < pieces - 1
            and out[index]
            and (done >= total * (index + 1) / pieces or left <= pieces - 1 - index)
        ):
            index += 1
        out[index].append(record)
        done += length
    return out


def split_fasta(source: Path, outputs: list[Path]) -> list[int]:
    """Write ``source`` as len(outputs) contiguous pieces; returns the record count of each piece."""
    pieces = split_records(read_fasta(Path(source).read_text()), len(outputs))
    for path, piece in zip(outputs, pieces):  # noqa: B905
        Path(path).write_text("".join(header + body for header, body in piece))
    return [len(piece) for piece in pieces]


def merge_tables(inputs: list[Path], output: Path, header_lines: int = 1) -> int:
    """Concatenate tables in order with one header; returns the number of body lines written."""
    header: list[str] | None = None
    body: list[str] = []
    for path in inputs:
        lines = Path(path).read_text().splitlines(keepends=True)
        if not lines:
            continue
        head, rest = lines[:header_lines], lines[header_lines:]
        if header is None:
            header = head
        elif head != header:
            raise ValueError(f"{path}: header differs from the first table's")
        body += rest
    Path(output).write_text("".join((header or []) + body))
    return len(body)


def equal_when_split(
    run: Callable[[Path, Path], None], fasta: str, pieces: int, workdir: Path, header_lines: int = 1
) -> bool:
    """Whether ``run(input_fasta, output_table)`` gives the same table on the whole input as on its
    pieces merged in order: the test a module needs before it may chunk a step."""
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    whole_in, whole_out = workdir / "whole.fa", workdir / "whole.tsv"
    whole_in.write_text(fasta)
    run(whole_in, whole_out)
    piece_in = [workdir / f"piece{i}.fa" for i in range(pieces)]
    piece_out = [workdir / f"piece{i}.tsv" for i in range(pieces)]
    split_fasta(whole_in, piece_in)
    for source, target in zip(piece_in, piece_out):  # noqa: B905
        run(source, target)
    merged = workdir / "merged.tsv"
    merge_tables(piece_out, merged, header_lines)
    return merged.read_text() == whole_out.read_text()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    split = commands.add_parser("split-fasta")
    split.add_argument("--input", required=True, type=Path)
    split.add_argument("--outputs", required=True, nargs="+", type=Path)
    merge = commands.add_parser("merge-tables")
    merge.add_argument("--inputs", required=True, nargs="+", type=Path)
    merge.add_argument("--output", required=True, type=Path)
    merge.add_argument("--header-lines", type=int, default=1)
    args = parser.parse_args(argv)
    if args.command == "split-fasta":
        counts = split_fasta(args.input, args.outputs)
        print("records per piece: " + " ".join(map(str, counts)))
    else:
        print(f"merged {merge_tables(args.inputs, args.output, args.header_lines)} rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
