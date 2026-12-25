#!/usr/bin/env python3
"""Bind each verified row of the evidence table to what the module executes.

The "By module" table of docs/development/evidence.md has an ``Execution content`` column. For a
row at L3 or above it holds one of:

* ```SCENARIO` `DIGEST` `` followed by free text: the plan-fingerprint scenario that reproduces the
  verified configuration and the digest of that module's jobs in it (commands, environments, code
  and environment hashes of the module's own rules; ``plan_fingerprint.module_content``);
* ``Not bound: REASON`` when no plan scenario covers what the record verified;
* ``Not yet bound: REASON`` when a scenario could cover it but is still missing (for example, the
  configuration of the verified run has not been supplied).

The last two are exceptions, not passes: ``check`` lists each with its reason on every run.

Rows below L3 leave the cell empty. A digest that no longer matches fails the check: the row then
describes a run of other code. Verify again and record the new run, or keep the record and add
``verified at X; execution content changed since`` to the cell with the new digest (decision D9 in
docs/development/roadmap/work-plan.md).

    python scripts/evidence_digest.py check              # dry-runs the scenarios the table names
    python scripts/evidence_digest.py check --baseline   # uses tests/fingerprints instead (no Snakemake)
    python scripts/evidence_digest.py show               # the current cell of every bound row
    python scripts/evidence_digest.py compute SCENARIO:MODULE --listing out.json

``scripts/check.py`` runs ``check``. The digest is only as wide as the plan fingerprint: database
content, files read without being named and branches no scenario selects are not covered
(docs/development/roadmap/design-notes.md, sections 1 and 3).
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import plan_fingerprint as pf  # noqa: E402
from module_levels import cells, evidence_records  # noqa: E402

EVIDENCE = REPO / "docs/development/evidence.md"
COLUMN = "Execution content"
NAME = re.compile(r"`(\w+)`")
BOUND = re.compile(r"^`([\w.-]+/[\w.-]+)` `([0-9a-f]{%d})`(.*)$" % pf.DIGEST_LENGTH)
NOT_BOUND = "Not bound:"
NOT_YET_BOUND = "Not yet bound:"
VERIFIED_LEVEL = re.compile(r"^L[3-6]\b")
CHANGED = "execution content changed since"


def table_rows(text: str | None = None) -> dict[str, dict]:
    """Module -> {level, cell} from the evidence "By module" table."""
    if text is None:
        return {
            name: {"level": record["level"], "cell": record["execution_content"]}
            for name, record in evidence_records(repo=REPO).items()
        }
    section = text.split("## By module", 1)[1].split("\n## ", 1)[0]
    lines = [line for line in section.splitlines() if line.startswith("|")]
    header = cells(lines[0])
    if COLUMN not in header:
        raise ValueError(f"{EVIDENCE.name} By module table has no {COLUMN!r} column")
    index = header.index(COLUMN)
    rows = {}
    for line in lines[2:]:
        row = cells(line)
        match = NAME.fullmatch(row[0])
        if not match:
            continue
        if len(row) != len(header):
            raise ValueError(f"{EVIDENCE.name}: row {row[0]} has {len(row)} cells, the header {len(header)}")
        rows[match.group(1)] = {"level": row[1], "cell": row[index]}
    return rows


def parse_cell(module: str, level: str, cell: str) -> dict:
    """{kind: bound|not_bound|empty, ...}; raises for a cell that breaks the rules above."""
    verified = bool(VERIFIED_LEVEL.match(level))
    match = BOUND.match(cell)
    if match:
        scenario, digest, rest = match.groups()
        return {"kind": "bound", "scenario": scenario, "digest": digest, "text": rest.strip()}
    for prefix, kind in ((NOT_BOUND, "not_bound"), (NOT_YET_BOUND, "not_yet_bound")):
        if cell.startswith(prefix) and cell[len(prefix) :].strip():
            return {"kind": kind, "reason": cell[len(prefix) :].strip()}
    if not cell:
        if verified:
            raise ValueError(
                f"`{module}` is at {level} but its {COLUMN} cell is empty: add ``SCENARIO` `DIGEST`` "
                f"(python scripts/evidence_digest.py compute SCENARIO:{module}), `{NOT_BOUND} REASON` "
                f"or `{NOT_YET_BOUND} REASON`"
            )
        return {"kind": "empty"}
    raise ValueError(
        f"`{module}`: {COLUMN} cell {cell!r} is neither ``SCENARIO` `DIGEST` ...` "
        f"(a {pf.DIGEST_LENGTH}-character digest) nor `{NOT_BOUND}`/`{NOT_YET_BOUND} REASON`"
    )


def parsed_rows(text: str | None = None) -> dict[str, dict]:
    """Module -> parsed cell with the row's level, for every row of the table."""
    return {
        module: {**parse_cell(module, row["level"], row["cell"]), "level": row["level"]}
        for module, row in table_rows(text).items()
    }


def bound_rows(text: str | None = None) -> dict[str, dict]:
    """Module -> parsed cell, for every row whose cell names a scenario and digest."""
    return {module: row for module, row in parsed_rows(text).items() if row["kind"] == "bound"}


def exceptions(text: str | None = None) -> list[str]:
    """One line per verified row that is not bound, with its reason."""
    labels = {"not_bound": NOT_BOUND, "not_yet_bound": NOT_YET_BOUND}
    return [
        f"  exception: `{module}` ({row['level']}): {labels[row['kind']]} {row['reason']}"
        for module, row in sorted(parsed_rows(text).items())
        if row["kind"] in labels
    ]


def scenario_records(names: set[str], baseline: bool, workers: int = 4) -> dict[str, dict]:
    known = pf.scenarios()
    unknown = sorted(names - set(known))
    if unknown:
        raise ValueError(f"unknown scenario(s) in {EVIDENCE.name}: {', '.join(unknown)}")
    if baseline:
        return {name: json.loads(pf.file_for(name, pf.BASELINES).read_text()) for name in names}
    return pf.compute({name: known[name] for name in names}, workers)


def committed_baseline(name: str) -> dict | None:
    """The scenario's baseline record as committed at HEAD, if git can show it."""
    relative = pf.file_for(name, pf.BASELINES).relative_to(REPO)
    shown = subprocess.run(
        ["git", "-C", str(REPO), "show", f"HEAD:{relative}"], capture_output=True, text=True
    )
    return json.loads(shown.stdout) if shown.returncode == 0 else None


def explain(module: str, row: dict, current: dict) -> list[str]:
    """What changed, from whichever baseline record still has the recorded digest."""
    candidates = []
    path = pf.file_for(row["scenario"], pf.BASELINES)
    if path.is_file():
        candidates.append(json.loads(path.read_text()))
    committed = committed_baseline(row["scenario"])
    if committed:
        candidates.append(committed)
    for record in candidates:
        try:
            if pf.module_digest(record, module) == row["digest"]:
                old = pf.module_content(record, module)["listing"]
                return pf.describe_content_difference(old, current["listing"])
        except ValueError:
            continue
    return ["(no baseline record with the recorded digest; compare the module's files in git)"]


def kept_cell(row: dict, digest: str) -> str:
    """The cell that keeps the record and says the content changed after it (decision D9)."""
    text = row["text"]
    if not text:
        text = "verified at <commit or run of the record>"
    if CHANGED not in text:
        text = f"{text.rstrip('.; ')}; {CHANGED}"
    return f"`{row['scenario']}` `{digest}` {text}"


def mismatch_message(module: str, row: dict, digest: str, changes: list[str]) -> str:
    from control.modules import describe

    keep = kept_cell(row, digest)
    owner = REPO / "modules" / module / "module.yaml"
    location = str(EVIDENCE.relative_to(REPO))
    target = "Execution content cell"
    if owner.is_file() and "evidence" in describe(owner.parent):
        location = str(owner.relative_to(REPO))
        target = "evidence.execution_content"
    lines = [
        f"{location}: `{module}` ({row['level']}): execution content in "
        f"`{row['scenario']}` changed: the row records {row['digest']}, the code now gives {digest}.",
        *("    " + change for change in changes[:20]),
        *([f"    ... {len(changes) - 20} more"] if len(changes) > 20 else []),
        f"  The record describes a run of other code. Verify again and update {target} with",
        f"      `{row['scenario']}` `{digest}` <new record>,",
        f"  or keep the record and mark that it no longer matches in {target} with",
        f"      {keep}",
        "  (and lower the Level if the change can affect results).",
    ]
    return "\n".join(lines)


def check(baseline: bool, text: str | None = None, workers: int = 4) -> tuple[int, list[str]]:
    """(number of rows that differ, messages)."""
    rows = bound_rows(text)
    records = scenario_records({row["scenario"] for row in rows.values()}, baseline, workers)
    messages, differences = [], 0
    for module, row in sorted(rows.items()):
        content = pf.module_content(records[row["scenario"]], module)
        digest = pf.module_digest(records[row["scenario"]], module)
        if digest != row["digest"]:
            differences += 1
            messages.append(mismatch_message(module, row, digest, explain(module, row, content)))
    source = "baseline records" if baseline else "dry runs"
    listed = exceptions(text)
    messages.append(
        f"{len(rows) - differences} of {len(rows)} bound evidence rows match their execution content "
        f"({source}, Snakemake {pf.snakemake_version() if not baseline else 'of the baseline'}); "
        f"{len(listed)} verified rows are not bound and are not checked:"
    )
    messages.extend(listed)
    return differences, messages


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("command", choices=["check", "show", "compute"])
    parser.add_argument("pairs", nargs="*", help="compute: SCENARIO:MODULE pairs")
    parser.add_argument("--baseline", action="store_true", help="use tests/fingerprints, not dry runs")
    parser.add_argument("--listing", type=Path, help="compute: write the named contents as JSON")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    try:
        if args.command == "check":
            differences, messages = check(args.baseline, workers=args.workers)
            print("\n".join(messages))
            return 1 if differences else 0
        if args.command == "show":
            rows = bound_rows()
            records = scenario_records({r["scenario"] for r in rows.values()}, args.baseline, args.workers)
            for module, row in sorted(rows.items()):
                digest = pf.module_digest(records[row["scenario"]], module)
                state = "matches" if digest == row["digest"] else f"row has {row['digest']}"
                print(f"{module}\t`{row['scenario']}` `{digest}`\t{state}")
            return 0
        pairs = [pair.split(":", 1) for pair in args.pairs]
        if not pairs or any(len(pair) != 2 for pair in pairs):
            parser.error("compute needs SCENARIO:MODULE pairs")
        records = scenario_records({s for s, _ in pairs}, args.baseline, args.workers)
        listings = {}
        for scenario, module in pairs:
            content = pf.module_content(records[scenario], module)
            listings[f"{scenario}:{module}"] = {
                "digest": pf.module_digest(records[scenario], module),
                **content["listing"],
            }
            print(f"{scenario}:{module}\t{listings[f'{scenario}:{module}']['digest']}")
        if args.listing:
            pf.write_json(args.listing, listings)
        return 0
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
