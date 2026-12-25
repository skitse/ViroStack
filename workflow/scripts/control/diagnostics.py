"""One bounded, private support bundle per problem: ``pipeline.py diagnose``.

The bundle has a fixed layout (``BUNDLE_FILES``) and ``summary.md`` has fixed headings
(``HEADINGS``), so every request for help looks the same. It is built only from the status report,
bounded log tails, the release and identity records and the effective module settings. It never
reads reads or other research data, environment variables or credential files, and lines that
look like passwords, tokens or keys are redacted. Publishing it is a separate, reviewed step.
"""

from __future__ import annotations

import platform
import re
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

import yaml

from control.modules import module_template

from control.failures import redact, tail_lines
from control.identity import IdentityError, atomic_json, digest, now
from control.status import build_report
from control.run_records import effective_config, read_json

SCHEMA = "virostack.support/1"
SNAKEMAKE_TAIL = 100
SAFE_CASE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
BUNDLE_FILES = {
    "summary.md": "This summary; the only file to read first",
    "status.json": "The `status --json` report (schema virostack.status/1)",
    "snakemake-log-tail.txt": f"Last {SNAKEMAKE_TAIL} lines of the latest attempt's Snakemake log",
    "environment.json": "Release, run identity, Snakemake version and environment digests",
    "config-diff.json": "Module settings that differ from the release's defaults",
}
HEADINGS = (
    "## Run",
    "## Brief",
    "## Next step",
    "## Failed jobs",
    "## Progress",
    "## Release and environment",
    "## Configuration differences from defaults",
    "## Files",
    "## Not included",
    "## Repair notes",
)
NOT_INCLUDED = (
    "Reads and other research data, the samples table, input and database paths, environment "
    "variables, credential files and complete logs. Lines that look like passwords, tokens or keys "
    "are replaced by `<redacted>`. Review every file before sharing it outside the project."
)
REPAIR_NOTES = (
    "- Problem and expected behaviour:",
    "- Minimal reproduction:",
    "- Cause and affected interfaces:",
    "- Patch branch/commit and applicable workflow version:",
    "- Tests and observed result:",
    "- New run, or same-identity resume:",
    "- Upstream issue/PR:",
)


def project_of(run: Path, attempt: dict | None) -> Path | None:
    root = ((effective_config(run, attempt) or {}).get("project") or {}).get("root")
    return Path(root).resolve() if root else None


def case_directory(project: Path | None, run: Path, case: str | None, attempt: dict | None) -> Path:
    project = Path(project).resolve() if project else project_of(run, attempt)
    if project is None:
        raise IdentityError("The run records no project root; pass --project DIR", code="IDN011")
    case = case or "case-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    if not SAFE_CASE.fullmatch(case):
        raise IdentityError("Case ID must be a safe identifier", code="IDN011")
    if project not in run.parents:
        raise IdentityError("Run must belong to the explicitly selected project", code="IDN011")
    output = project / "support" / case
    if output.exists():
        raise IdentityError(f"Support case already exists: {output}; choose another --case", code="IDN011")
    return output


def flatten(value: object, prefix: str = "") -> dict[str, object]:
    """Nested settings as ``a.b`` -> value; an empty mapping below the top stays a value."""
    if not isinstance(value, dict) or (not value and prefix):
        return {prefix: value}
    flat: dict[str, object] = {}
    for key, item in value.items():
        flat.update(flatten(item, f"{prefix}.{key}" if prefix else str(key)))
    return flat


def config_differences(run: Path, attempt: dict | None, repo: Path) -> dict:
    """Enabled modules and every effective setting that differs from the release's template."""
    effective = effective_config(run, attempt) or {}
    release = Path((attempt or {}).get("release") or repo)
    templates = release / "config/modules"
    modules = effective.get("modules") or {}
    enabled = sorted(
        name for name, entry in modules.items() if isinstance(entry, dict) and entry.get("enabled")
    )
    changed, missing = [], []
    for name in enabled:
        template = module_template(release, name)
        if not template.is_file():
            missing.append(name)
            continue
        actual = flatten(modules[name].get("parameters") or {})
        expected = flatten(yaml.safe_load(template.read_text()) or {})
        for key in sorted(set(actual) | set(expected)):
            if actual.get(key) != expected.get(key):
                changed.append(
                    {"module": name, "setting": key, "default": expected.get(key), "run": actual.get(key)}
                )
    if any(module_template(release, name).is_relative_to(release / "modules") for name in enabled):
        templates = release / "modules"
    return {
        "defaults_from": str(templates),
        "recorded": bool(effective),
        "assay": effective.get("assay"),
        "enabled_modules": enabled,
        "changed_settings": changed,
        "templates_missing": missing,
        "databases": {
            name: entry.get("version") for name, entry in (effective.get("databases") or {}).items()
        },
    }


def snakemake_version(log: str | None) -> str | None:
    if not log or not Path(log).is_file():
        return None
    head = Path(log).read_text(encoding="utf-8", errors="replace")[:4096]
    found = re.search(r"Snakemake version: (\S+)", head)
    return found.group(1) if found else None


def environment_record(run: Path, report: dict) -> dict:
    release = report["identity"]["release"]
    manifest = read_json(Path(release["path"]) / "release.json") if release.get("path") else None
    record = read_json(run / "provenance/run.json") or {}
    environments = (record.get("scientific_identity") or {}).get("environments") or {}
    return {
        "schema": SCHEMA,
        "release": {**release, "release_id": (manifest or {}).get("release_id")},
        "run_identity": record.get("identity"),
        "snakemake_version": snakemake_version(report["progress"]["snakemake_log"]),
        "environments": {rule: digest(value) for rule, value in sorted(environments.items())},
        "diagnosed_on": {
            "python": platform.python_version(),
            "system": platform.system(),
            "machine": platform.machine(),
        },
    }


def snakemake_tail(report: dict) -> str:
    log = report["progress"]["snakemake_log"]
    if not log or not Path(log).is_file():
        return "(no Snakemake log was found for the latest attempt)\n"
    return "\n".join(tail_lines(Path(log), SNAKEMAKE_TAIL)) + "\n"


def failure_section(jobs: list[dict]) -> list[str]:
    if not jobs:
        return ["None in the latest attempt's Snakemake log."]
    lines = []
    for job in jobs:
        wildcards = ", ".join(f"{key}={value}" for key, value in job["wildcards"].items()) or "none"
        lines += [
            f"### {job['rule']} ({wildcards})",
            "",
            f"- Exit class: `{job['exit_class']}`; evidence: {job['exit_evidence'] or 'none'}",
            f"- Scheduler job: {job['scheduler_job_id'] or 'none'}; "
            f"state: {job['scheduler_state'] or 'unknown'}",
            f"- Hint: {job['hint']}",
        ]
        for path, tail in job["log_tails"].items():
            lines += ["", f"`{path}`" + ("" if tail is not None else " (not found)")]
            if tail:
                lines += ["", "```text", *tail, "```"]
        lines.append("")
    return lines


def summary_markdown(case: str, report: dict, environment: dict, differences: dict) -> str:
    progress = report["progress"]
    steps = "unknown" if progress["total"] is None else f"{progress['done']}/{progress['total']} steps"
    unfinished = [f"- {item['rule']}: {item['done']}/{item['total']}" for item in progress["by_rule"]]
    changed = [
        f"- {item['module']}.{item['setting']}: default `{item['default']}`, run `{item['run']}`"
        for item in differences["changed_settings"]
    ]
    release = environment["release"]
    sections = {
        "## Run": [
            f"- Run: `{report['run']}`",
            f"- Case: `{case}`, created {now()}",
            f"- Phase: `{report['phase']}`; attempts: {report['attempts']['count']}",
        ],
        "## Brief": ["```text", report["brief"], "```"],
        "## Next step": [f"- NEXT: `{report['next']['command']}`", f"- Why: {report['next']['why']}"],
        "## Failed jobs": failure_section(report["failed_jobs"]),
        "## Progress": [f"- Steps: {steps} (source: {progress['source']})", *unfinished],
        "## Release and environment": [
            f"- Release: `{release.get('path')}` ({release.get('state')}), id `{release.get('release_id')}`",
            f"- Run identity: `{environment['run_identity']}`",
            f"- Snakemake: {environment['snakemake_version'] or 'unknown'}",
            f"- Environments recorded: {len(environment['environments'])}",
        ],
        "## Configuration differences from defaults": [
            f"- Assay: {differences['assay']}; "
            f"enabled: {', '.join(differences['enabled_modules']) or 'none'}",
            *(changed or ["- No setting differs from the release's module templates."]),
            *[
                f"- Not compared (no template in the release): {name}"
                for name in differences["templates_missing"]
            ],
        ],
        "## Files": [f"- `{name}`: {meaning}" for name, meaning in BUNDLE_FILES.items()],
        "## Not included": [NOT_INCLUDED],
        "## Repair notes": ["Fill in by hand when the case is worked on.", "", *REPAIR_NOTES],
    }
    lines = [
        f"# ViroStack support case {case}",
        "",
        "Private project record. Do not upload this directory automatically.",
        "",
    ]
    for heading in HEADINGS:
        lines += [heading, "", *sections[heading], ""]
    return redact_text("\n".join(lines))


def redact_text(text: str) -> str:
    return "\n".join(redact(line) for line in text.splitlines()) + "\n"


def create_case(
    project: Path,
    run: Path,
    case: str | None = None,
    repo: Path | None = None,
    scheduler: Callable[[list[str]], dict[str, str]] | None = None,
) -> Path:
    """Write PROJECT/support/CASE with exactly the files in BUNDLE_FILES; returns the directory."""
    run = Path(run).resolve()
    report = build_report(run, scheduler=scheduler)
    latest = report["attempts"]["latest"]
    output = case_directory(project, run, case, latest)
    repo = Path(repo) if repo else Path(__file__).resolve().parents[3]
    environment = environment_record(run, report)
    differences = config_differences(run, latest, repo)
    output.mkdir(parents=True)
    atomic_json(output / "status.json", report)
    atomic_json(output / "environment.json", environment)
    atomic_json(output / "config-diff.json", differences)
    (output / "snakemake-log-tail.txt").write_text(snakemake_tail(report))
    (output / "summary.md").write_text(summary_markdown(output.name, report, environment, differences))
    return output
