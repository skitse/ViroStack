"""Read-only checks over a finished run's product tables (``pipeline.py audit --run RUN``).

Each check returns a finding: ``id``, ``state``, a one-line ``summary``, the ``evidence`` (numbers with
the files they come from), suggested ``wording`` for the authors, and the ``claims`` it rests on (ids in
``config/claims/*.yaml``). States:

* ``flag``: the products show something the text about these results must take into account;
* ``caveat``: a limit that always applies to this kind of result, with this run's numbers;
* ``ok``: the check ran and found nothing to report;
* ``not_assessed``: a product the check needs is missing; this is not a pass.

Nothing in the run directory is changed. Thresholds are listed below so that the wording can cite them.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from control.config import ConfigError
from control.module_hooks import load_hooks
from control.modules import claim_files, describe, module_dirs
from control.run_records import latest_effective_config

# Fewer samples than this cannot support statements about groups.
MIN_SAMPLES = 3

STATES = ("flag", "caveat", "ok", "not_assessed")


@dataclass
class Finding:
    id: str
    state: str
    summary: str
    evidence: dict = field(default_factory=dict)
    wording: str = ""
    claims: list[str] = field(default_factory=list)


def read_tsv(path: Path) -> list[dict[str, str]] | None:
    if not path.is_file():
        return None
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def relative(run: Path, path: Path) -> str:
    """A path inside the run relative to it; one outside it (a reused product of another run) as it is."""
    try:
        return str(path.relative_to(run))
    except ValueError:
        return str(path)


def replicate_count(run: Path, context: dict) -> Finding:
    samples = context.get("samples", [])
    claims = ["abundance.replication"]
    evidence = {"samples": len(samples), "minimum_for_group_statements": MIN_SAMPLES}
    if len(samples) >= MIN_SAMPLES:
        return Finding(
            "replicate_count",
            "caveat",
            f"{len(samples)} samples; whether they are independent biological replicates per group is not "
            "recorded in the run",
            evidence,
            "State how many independent biological replicates each compared group has.",
            claims,
        )
    return Finding(
        "replicate_count",
        "flag",
        f"only {len(samples)} sample(s); between-sample or between-group statements are descriptive",
        evidence,
        "Present differences between samples as descriptive; no group-level conclusion follows from "
        f"{len(samples)} sample(s).",
        claims,
    )


def audit_modules(repo: str | Path) -> list[tuple[int, Path, dict]]:
    records = []
    root = Path(repo).resolve()
    for directory in module_dirs(root):
        if not directory.resolve().is_relative_to(root):
            raise ValueError(f"{directory}: module directory escapes the checkout")
        note = describe(directory).get("audit")
        if note is None:
            continue
        if (
            not isinstance(note, dict)
            or set(note) != {"order", "check", "exports"}
            or type(note["order"]) is not int
            or note["order"] < 1
            or not isinstance(note["check"], str)
            or not note["check"].isidentifier()
            or not isinstance(note["exports"], list)
            or note["check"] not in note["exports"]
        ):
            raise ValueError(f"{directory.name}: invalid audit declaration")
        file = directory / "audit.py"
        if not file.is_file() or not file.resolve().is_relative_to(directory.resolve()):
            raise ValueError(f"{directory.name}: missing or unsafe audit module")
        records.append((note["order"], file, note))
    if len({row[0] for row in records}) != len(records):
        raise ValueError("Audit check order must be distinct")
    return sorted(records)


def audit_checks(repo: str | Path) -> tuple[Callable, ...]:
    records = audit_modules(repo) or audit_modules(Path(__file__).resolve().parents[3])
    return (*(getattr(load_hooks(file), note["check"]) for _, file, note in records), replicate_count)


def __getattr__(name: str) -> Any:
    if name == "CHECKS":
        return audit_checks(Path(__file__).resolve().parents[3])
    if not name.startswith("_"):
        for _, file, note in audit_modules(Path(__file__).resolve().parents[3]):
            if name in note["exports"]:
                return getattr(load_hooks(file), name)
    raise AttributeError(name)


def run_context(run: Path) -> dict:
    record_path = run / "provenance/run.json"
    if not record_path.is_file():
        raise ConfigError(f"{run} has no recorded run identity", code="RUN003")
    identity = json.loads(record_path.read_text()).get("scientific_identity", {})
    return {
        "assay": identity.get("assay"),
        "samples": sorted(identity.get("samples", {})),
        "effective": latest_effective_config(run),
    }


def claim_ids(repo: Path) -> set[str]:
    ids = set()
    for path in claim_files(repo):
        ids |= {item["id"] for item in yaml.safe_load(path.read_text())["claims"]}
    return ids


def audit(run: Path, repo: Path) -> list[Finding]:
    run = Path(run).resolve()
    context = run_context(run)
    findings = [check(run, context) for check in audit_checks(repo)]
    known = claim_ids(repo)
    for finding in findings:
        unknown = set(finding.claims) - known
        if unknown or finding.state not in STATES:
            raise ValueError(
                f"audit check {finding.id}: unknown claims {sorted(unknown)} or state {finding.state}"
            )
    return findings


def render(findings: list[Finding]) -> list[str]:
    lines = []
    for finding in findings:
        lines.append(f"AUDIT [{finding.id}] {finding.state}: {finding.summary}")
        if finding.wording:
            lines.append(f"  WORDING: {finding.wording}")
    return lines


def write_audit(run: Path, out: Path, repo: Path) -> list[Path]:
    findings = audit(run, repo)
    out.mkdir(parents=True, exist_ok=True)
    # The run's directory name and identity, not its absolute path: the audit goes into submission
    # packages, and a path would publish the machine's directory layout.
    record = Path(run) / "provenance/run.json"
    identity = json.loads(record.read_text()).get("identity", "") if record.is_file() else ""
    data = {
        "run": Path(run).resolve().name,
        "run_identity": identity,
        "findings": [asdict(item) for item in findings],
    }
    report, text = out / "audit.json", out / "audit.md"
    report.write_text(json.dumps(data, indent=2) + "\n")
    lines = [
        "# Result audit",
        "",
        f"Run `{data['run']}` (run identity `{identity[:12] or '?'}`). Read-only checks; see `config/claims/` "
        "for claim ids.",
        "",
    ]
    for finding in findings:
        lines += [f"## {finding.id}: {finding.state}", "", finding.summary, ""]
        if finding.wording:
            lines += [f"Suggested wording: {finding.wording}", ""]
        lines += [
            f"Claims: {', '.join(finding.claims)}",
            "",
            "```json",
            json.dumps(finding.evidence, indent=1),
            "```",
            "",
        ]
    text.write_text("\n".join(lines))
    return [report, text]
