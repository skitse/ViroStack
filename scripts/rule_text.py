#!/usr/bin/env python3
"""Compare the text of the ranked workflow rule sources in inclusion order.

    python scripts/rule_text.py check --against REV
    python scripts/rule_text.py check --ignore-headers

The ranked inventory includes the built-in and shared rule sources, or the recorded
tuple in earlier releases. Unranked contributed modules follow at execution time.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
FileExists = Callable[[str], bool]
ReadFile = Callable[[str], str]
sys.path.insert(0, str(REPO / "workflow/scripts"))
from control.modules import declared_rule_entries, legacy_rule_entries, rule_declaration_paths  # noqa: E402


def entries(snakefile: str) -> tuple[str, ...]:
    """The rule inventory from a historical Snakefile."""
    return legacy_rule_entries(snakefile)


def ranked_entries(paths: list[str], read: ReadFile) -> tuple[str, ...]:
    names = legacy_rule_entries(read("workflow/Snakefile"), required=False) or declared_rule_entries(
        paths, read
    )
    if not names:
        raise ValueError("The workflow has no rule order declarations or historical rule inventory")
    return names


def commit_declarations(repo: Path, rev: str) -> list[str]:
    listing = subprocess.run(
        ["git", "-C", str(repo), "ls-tree", "-r", "--name-only", rev, "--", "modules", "workflow/rules"],
        capture_output=True,
        text=True,
        check=True,
    )
    return [
        path
        for path in listing.stdout.splitlines()
        if (
            path.startswith("modules/")
            and path.count("/") == 2
            and path.endswith(("/module.yaml", ".rules.yaml"))
        )
        or (path.startswith("workflow/rules/") and path.count("/") == 2 and path.endswith(".rules.yaml"))
    ]


def rule_text(names: tuple[str, ...], exists: FileExists, read: ReadFile) -> list:
    """(path, text) of each entry in order: ``workflow/rules/NAME.smk`` if it exists, else the module's."""
    found = []
    for name in names:
        if name.startswith("modules/") and Path(name).suffix == ".smk":
            if name.count("/") != 2 or ".." in Path(name).parts or not exists(name):
                raise ValueError(f"unsafe or missing module rule file {name!r}")
            found.append((name, read(name)))
            continue
        shared, own = f"workflow/rules/{name}.smk", f"modules/{name}/rules.smk"
        path = shared if exists(shared) else own
        if not exists(path):
            raise ValueError(f"rule file {name} is neither {shared} nor {own}")
        found.append((path, read(path)))
    return found


def tree(repo: Path) -> tuple[FileExists, ReadFile]:
    return (lambda path: (repo / path).is_file()), (lambda path: (repo / path).read_text())


def commit(repo: Path, rev: str) -> tuple[FileExists, ReadFile]:
    def exists(path: str) -> bool:
        command = ["git", "-C", str(repo), "cat-file", "-e", f"{rev}:{path}"]
        return subprocess.run(command, capture_output=True).returncode == 0

    def read(path: str) -> str:
        return subprocess.run(
            ["git", "-C", str(repo), "show", f"{rev}:{path}"], capture_output=True, text=True, check=True
        ).stdout

    return exists, read


def compare(old: list, new: list) -> list[str]:
    """Report lines: empty when the joined texts are byte-identical (moves are listed by ``moves``)."""
    before, after = "".join(text for _, text in old), "".join(text for _, text in new)
    if before == after:
        return []
    offset = next(
        (i for i, (a, b) in enumerate(zip(before, after, strict=False)) if a != b),
        min(len(before), len(after)),
    )
    line = before[:offset].count("\n") + 1
    place, position = "", 0
    for path, text in new:
        if position + len(text) > offset:
            place = path
            break
        position += len(text)
    return [f"rule text differs from line {line} of the joined text (in {place or 'the end'})"]


def split_header(text: str) -> tuple[str, str]:
    """(header, body) of a rule file: the header is the leading docstring, imports and blank lines."""
    lines = text.splitlines()
    index, in_docstring = 0, False
    while index < len(lines):
        line = lines[index]
        if in_docstring:
            in_docstring = '"""' not in line
        elif line.startswith('"""'):
            in_docstring = line.count('"""') == 1
        elif line.strip() and not line.startswith(("import ", "from ")):
            break
        index += 1
    return "\n".join(lines[:index]), "\n".join(lines[index:])


def without_headers(files: list) -> tuple[list, set[str]]:
    """The files with their headers removed and blank lines dropped (one pseudo-file), and the headers.

    A cut (work plan E3 batch 2) copies a shared file's header into the new file; what Snakemake defines is
    unchanged when the non-blank lines of the bodies, in order, are identical and every header is one that
    existed before.
    """
    headers, lines = set(), []
    for _, text in files:
        header, body = split_header(text)
        headers.add(header.strip())
        lines += [line for line in body.splitlines() if line.strip()]
    return [("(bodies)", "\n".join(lines) + "\n")], headers


def moves(old: list, new: list) -> list[str]:
    if len(old) != len(new):
        return []
    return [f"{a} -> {b}" for (a, _), (b, _) in zip(old, new, strict=True) if a != b]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("command", choices=["check"])
    parser.add_argument("--against", default="HEAD")
    parser.add_argument(
        "--ignore-headers",
        action="store_true",
        help="compare without file headers (docstring, imports) and blank lines; for cuts (E3 batch 2)",
    )
    args = parser.parse_args(argv)
    exists, read = commit(REPO, args.against)
    old = rule_text(ranked_entries(commit_declarations(REPO, args.against), read), exists, read)
    exists, read = tree(REPO)
    paths = [path.relative_to(REPO).as_posix() for path in rule_declaration_paths(REPO)]
    new = rule_text(ranked_entries(paths, read), exists, read)
    if args.ignore_headers:
        (old_bodies, old_headers), (new_bodies, new_headers) = without_headers(old), without_headers(new)
        problems = compare(old_bodies, new_bodies)
        problems += [
            f"new file header: {header.splitlines()[0]}" for header in sorted(new_headers - old_headers)
        ]
        for line in problems:
            print(line)
        if not problems:
            print(
                f"rule text identical to {args.against} apart from file headers ({len(old)} -> {len(new)} files)"
            )
        return 1 if problems else 0
    problems = compare(old, new)
    for line in problems:
        print(line)
    if not problems:
        moved = moves(old, new)
        print(
            f"rule text identical to {args.against} ({len(new)} files"
            + (f"; moved: {', '.join(moved)})" if moved else ")")
        )
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
