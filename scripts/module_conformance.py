#!/usr/bin/env python3
"""Conformance check for modules added as directories (workflow/scripts/control/modules.py).

    python scripts/module_conformance.py                 # every directory under modules/
    python scripts/module_conformance.py DIR [DIR ...]   # given module directories (for example a draft)
    python scripts/module_conformance.py --impact NAME [NAME ...] [--json]   # what a change of NAME reaches

A module must ship module.yaml (name, stage, summary, methods, evidence level), config.yaml, rules.smk
with every rule under its `if CTX.enabled(...)` guard and a log, a benchmark and a pinned environment, every
output wrapped in `ensure()` and every output, log and benchmark path from CTX.result/CTX.work/CTX.log, and
skill.md. A built-in module that lives in a directory ships module.yaml (name, and stage as in
config/stages.yaml) and rules.smk under its guard; its template, methods and evidence stay in their
records.

Without DIR it also compares what the modules read from each other in the plan fingerprints
(scripts/module_reads.py) with their `requires` and `provides`: it fails for a read that is not declared,
a requirement that nothing reads, and an entry of tests/module-reads-open.json that no longer holds.

--impact checks nothing. It prints, from the same reads, which modules are downstream of the named ones,
which use their scripts or settings, and which are untouched.

Exit 1 when any module does not conform. scripts/check.py runs it.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "workflow/scripts"))
from control.module_checks import check_module  # noqa: E402
from control.modules import module_dirs  # noqa: E402


def check_reads() -> int:
    """Compare the declared inputs with the planned reads; the number of problems."""
    import module_reads as reads

    records = reads.baseline_records()
    if not records:
        print("module reads: not compared, this copy has no plan fingerprints")
        return 0
    graph = reads.derive(records)
    problems = reads.declaration_problems(graph, json.loads(reads.OPEN_READS.read_text()))
    for problem in problems:
        print("module reads: " + problem)
    for name in sorted(set(reads.MODULES) - graph.planned):
        print(f"module reads: {name} is in no plan fingerprint yet, so what it reads is not compared")
    if not problems:
        pairs = sum(len(others) for name, others in graph.reads.items() if name not in graph.collectors)
        waiting = reads.undeclared_reads(graph)
        print(
            f"module reads: {pairs} module-to-module reads, each declared or listed in "
            f"{reads.OPEN_READS.relative_to(REPO)} ({len(reads.flat(waiting['no_product_type']))} files "
            f"without a product type, {len(reads.flat(waiting['not_declared']))} declarations held back)"
        )
    return len(problems)


def show_impact(names: list[str], as_json: bool) -> int:
    import module_reads as reads

    if unknown := sorted(set(names) - set(reads.MODULES)):
        raise SystemExit(f"unknown module: {', '.join(unknown)}")
    graph = reads.derive(reads.baseline_records())
    if unplanned := sorted(set(names) - graph.planned):
        raise SystemExit(
            f"{', '.join(unplanned)}: in no plan fingerprint, so what a change reaches is unknown; "
            "run `python scripts/plan_fingerprint.py update --scenario alone/NAME` first"
        )
    found = reads.impact(graph, names)
    print(json.dumps(found, indent=2) if as_json else reads.impact_text(found))
    return 0


def main(argv: list[str]) -> int:
    from control.config import MODULES
    from control.stages import load_stages

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("directories", nargs="*", metavar="DIR", help="module directories (default: all)")
    parser.add_argument("--impact", nargs="+", metavar="NAME", help="what a change of these modules reaches")
    parser.add_argument("--json", action="store_true", help="with --impact: print JSON")
    args = parser.parse_args(argv)
    if args.impact:
        return show_impact(args.impact, args.json)
    if args.json:
        parser.error("--json needs --impact")

    stages = [name for name, _ in load_stages(REPO, MODULES)]
    directories = [Path(item).resolve() for item in args.directories] or module_dirs(REPO)
    failed = 0
    for directory in directories:
        problems = check_module(directory, REPO, stages)
        failed += bool(problems)
        print(f"{directory.name}: " + ("conforms" if not problems else "; ".join(problems)))
    if not directories:
        print("no modules under modules/")
    if not args.directories:
        failed += check_reads()
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
