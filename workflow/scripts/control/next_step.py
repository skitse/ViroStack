"""The next safe step of a run, and the optional steps beside it, decided from its status report.

``DECISIONS`` is the whole decision table; docs/usage/recovery.md documents the same rows.
"""

from __future__ import annotations

import shlex
from collections.abc import Callable
from pathlib import Path

from control.identity import IdentityError
from control.run_layout import landing_page
from control.run_records import (
    ALIVE,
    DEAD,
    OTHER_HOST,
    SCHEDULER_ACTIVE,
    code_digest,
    read_json,
)
from control.status_schema import QUIET_NEXT_RULES, SUGGESTION_LIMIT


def situation_of(guard: dict, attempts: list[dict]) -> str:
    """The decision row's starting point, from guard and attempt records only."""
    if guard["present"]:
        if guard["liveness"] == OTHER_HOST and guard.get("scheduler_state") in SCHEDULER_ACTIVE:
            return "running"
        if guard["liveness"] == OTHER_HOST and guard.get("scheduler_state"):
            return "stale_guard"
        return {
            ALIVE: "running",
            DEAD: "stale_guard",
            OTHER_HOST: "guard_other_host",
        }.get(guard["liveness"], "guard_unreadable")
    if not attempts:
        return "not_started"
    latest = attempts[-1]
    if latest["interrupted"]:
        return "interrupted"
    if latest["state"] == "succeeded" and latest.get("until"):
        return "stage_complete"
    return {"succeeded": "succeeded", "failed": "failed"}.get(latest["state"], "unknown")


def phase_of(situation: str, guard: dict) -> str:
    """The public phase (status_schema.PHASES) of a situation."""
    if situation == "guard_other_host":
        return "interrupted" if guard.get("scheduler_state") else "unknown"
    return {"stale_guard": "interrupted", "guard_unreadable": "unknown"}.get(situation, situation)


NEW_RUN = "  # set a new run.directory first"
TOOL = "python scripts/pipeline.py"
DECISIONS = {
    "not_started": ("{tool} run --config {config}", "no attempt recorded yet"),
    "running": (
        "wait",
        "attempt {attempt} holds the guard (pid {pid}); re-run `{tool} status --run {run}` "
        "later; do not start another run",
    ),
    "failing": (
        "inspect_failures",
        "attempt {attempt} (pid {pid}) is still running but {failed} job(s) already failed "
        "(keep-going lets unrelated jobs continue); read the failed jobs above and decide "
        "whether to let it finish or stop it yourself and `resume` after the fix",
    ),
    "interrupted": (
        "{tool} resume --config {config}{execution}",
        "the latest attempt stopped without finishing (controller killed or its session lost); "
        "resume continues the same run",
    ),
    "stale_guard": (
        "{tool} resume --config {config}{execution}",
        "the guard holder is gone (dead pid on this host, or its Slurm job has ended); resume records "
        "the interruption and continues",
    ),
    "guard_other_host": (
        "verify_on_other_host",
        "guard recorded on {host}; confirm process/Slurm job {slurm} is gone there, "
        "then run `{tool} resume --config {config}{execution}` on that host",
    ),
    "guard_unreadable": (
        "inspect_manually",
        "guard owner record unreadable; see docs/usage/recovery.md",
    ),
    "release_not_verified": (
        "{tool} run --config {config}" + NEW_RUN,
        "the recorded release no longer verifies; do not resume this run",
    ),
    "modules_added": (
        "{tool} add --config {config}{execution}",
        "only newly enabled modules differ ({added}); add runs them in this finished run as a new attempt",
    ),
    "config_changed": (
        "{tool} run --config {config}" + NEW_RUN,
        "configuration differs from the run: {changes}",
    ),
    "failed": (
        "{tool} resume --config {config}{execution}",
        "same identity assumed; if configuration, code or inputs changed since, pass --config to "
        "status to check, or use a new run directory",
    ),
    "stage_complete": (
        "{tool} resume --config {config}{execution}{stage_flag}",
        "the latest attempt stopped on purpose at {until} and everything up to there succeeded; "
        "check those results, then continue the same run",
    ),
    "succeeded": (
        f"results are under {{run}}/results; report at {{run}}/{landing_page()}",
        "latest attempt succeeded; module states are recorded, not scientific acceptance",
    ),
    "unknown": (
        "inspect_manually",
        "attempt records are incomplete; read provenance/attempts",
    ),
}


def effective_rule(report: dict, situation: str) -> str:
    if situation not in {"failed", "interrupted", "succeeded", "stage_complete"}:
        return situation
    if report["identity"]["release"]["state"] in {"missing", "not_verified"}:
        return "release_not_verified"
    drift = report["config_drift"]
    if situation == "succeeded" and drift.get("changed") and drift.get("added_modules"):
        return "modules_added"
    return "config_changed" if drift.get("changed") else situation


def stage_context(report: dict) -> dict:
    """Where a stage stop ended and the --stage flag that continues it (none for the last stage)."""
    from control.config import MODULES
    from control.stages import load_stages, next_stage, until_arguments

    latest = report["attempts"]["latest"] or {}
    until = latest.get("until") or []
    stages = load_stages(Path(__file__).resolve().parents[3], MODULES)
    enabled = list(report["modules"]) or None
    following = next_stage(stages, until, enabled)
    flag = f" --stage {following}" if following and until_arguments(stages, following, enabled) else ""
    return {"until": ", ".join(until) or "-", "stage_flag": flag}


def execution_flags(execution: dict | None) -> str:
    """The options a resume or add needs to run where the latest attempt ran (none without a record)."""
    if execution is None:
        return ""
    flags = [f"--profile {shlex.quote(execution['profile'])}"] if execution["profile"] else []
    flags += [f"--cores {execution['cores']}"] if execution["cores"] is not None else []
    flags += [f"--conda-prefix {shlex.quote(execution['conda_prefix'])}"] if execution["conda_prefix"] else []
    return "".join(f" {flag}" for flag in flags)


def execution_note(execution: dict | None) -> str:
    """What the user must add to a resume or add command by hand; empty when the record is complete."""
    if execution is None:
        return (
            "; the latest attempt did not record how it was started (an earlier release, or Snakemake "
            "started without pipeline.py): pass the --profile (or --cores) the run was started with "
            "again, otherwise it continues on this machine with one core"
        )
    if execution["profile"] and not Path(execution["profile"]).exists():
        return (
            f"; the profile the latest attempt used, {execution['profile']}, no longer exists: pass the "
            "profile this run should use instead"
        )
    return ""


def decide_next(report: dict, situation: str, config: str) -> dict:
    """Explicit decision table; the same rows are documented in docs/usage/recovery.md.

    A resume or add carries the latest attempt's ``--profile``, ``--cores`` and ``--conda-prefix``:
    without them ``pipeline.py`` runs with one local core, on whatever host the user is on."""
    owner = report["guard"].get("owner") or {}
    phase = effective_rule(report, situation)
    execution = (report["attempts"]["latest"] or {}).get("execution")
    context = {
        "tool": TOOL,
        "config": shlex.quote(config),
        "run": report["run"],
        "attempt": owner.get("attempt"),
        "pid": owner.get("pid"),
        "host": owner.get("hostname"),
        "slurm": owner.get("slurm_job_id"),
        "changes": ", ".join(report["config_drift"].get("differences", [])),
        "added": ", ".join(report["config_drift"].get("added_modules", [])),
        "failed": len(report["failed_jobs"]),
        "execution": execution_flags(execution),
        **stage_context(report),
    }
    command, why = DECISIONS[phase]
    command = command.format(**context)
    return {
        "rule": phase,
        "command": command,
        "read_only": not computes(command),
        "why": why.format(**context) + (execution_note(execution) if phase in CONTINUING_RULES else ""),
    }


COMPUTING = ("run", "resume", "add", "extend", "prepare", "recover", "lock", "upgrade")


def computes(command: str) -> bool:
    """True for a NEXT command that starts computation or changes the run or project."""
    words = command[len(TOOL) :].split() if command.startswith(TOOL) else []
    return bool(words) and words[0] in COMPUTING


RESUME_RULES = {"failed", "interrupted", "stale_guard", "stage_complete"}
CONTINUING_RULES = RESUME_RULES | {"modules_added"}  # NEXT continues this run: resume or add


def checkout_changed(run: Path, release: str | None, repo: Path) -> bool:
    """True only when this checkout's code differs from the run's and the frozen release matches the run.

    Anything that cannot be read (an older run without a recorded code identity, an unreadable release
    manifest, a checkout ``source_files`` refuses) gives False: no claim without evidence.
    """
    from control.identity import file_hash
    from control.release import source_files

    recorded = ((read_json(Path(run) / "provenance/run.json") or {}).get("scientific_identity") or {}).get(
        "code"
    )
    manifest = read_json(Path(release) / "release.json") if release else None
    if not recorded or not manifest or not isinstance(manifest.get("files"), dict):
        return False
    if code_digest(manifest["files"]) != recorded:
        return False
    try:
        files = {str(p.relative_to(repo)): file_hash(p) for p in source_files(repo, execution_only=True)}
    except (IdentityError, OSError, ValueError):
        return False
    return code_digest(files) != recorded


def methods_command(run: str) -> str:
    """`methods` defaults to PROJECT/methods/RUN_NAME only for a run under PROJECT/runs/; else --output."""
    output = "" if Path(run).parent.name == "runs" else " --output DIR"
    return f"{TOOL} methods --run {shlex.quote(str(run))}{output}"


def suggest(report: dict, situation: str, config: str, changed_checkout: Callable[[], bool]) -> list[dict]:
    """At most two optional steps beside ``next``; none when ``next`` says wait, stop or ask.

    Rules only name ``pipeline.py`` commands that exist. ``changed_checkout`` is called only when its
    answer matters, because it hashes the checkout's execution files.
    """
    rule = report["next"]["rule"]
    if rule in QUIET_NEXT_RULES:  # `next` says wait, stop or ask the user
        return []
    found = []
    if rule == "succeeded":
        found.append(
            {
                "rule": "methods_draft",
                "command": methods_command(report["run"]),
                "read_only": False,
                "why": "the run finished; methods writes a methods draft, software table and citations "
                "from its records into a methods directory (an earlier draft there is overwritten)",
            }
        )
    newly = report["config_drift"].get("newly_enabled") or []
    others = ", ".join(report["config_drift"].get("differences", []))
    if rule == "config_changed" and situation == "succeeded" and newly:
        found.append(
            {
                "rule": "extend_reuse",
                "command": f"{TOOL} extend --from-run {shlex.quote(report['run'])} --config "
                f"{shlex.quote(config)} --output NEW.yaml --run NEW_RUN --dry-run",
                "read_only": True,
                "why": f"the configuration enables {', '.join(newly)} beyond this finished run and changes "
                f"more ({others}), so NEXT starts a new run; "
                "extend starts that new run reusing this run's verified products where they still apply. "
                "--dry-run writes nothing and lists what would be reused; NEW.yaml (outside the "
                "repository and both runs) and NEW_RUN are for the user to choose",
            }
        )
    release = report["identity"]["release"]
    command = report["next"]["command"]
    if (
        rule in RESUME_RULES
        and command.startswith(f"{TOOL} resume ")
        and release["state"] == "verified"
        and changed_checkout()
    ):
        frozen = "python " + shlex.quote(str(Path(release["path"]) / "scripts/pipeline.py"))
        found.append(
            {
                "rule": "resume_frozen_release",
                "command": frozen + command[len(TOOL) :],
                "read_only": False,
                "why": "this checkout's workflow code differs from the code the run started with, so NEXT "
                "from this checkout would refuse with IDN002; the same resume started from the run's "
                "frozen release keeps the original code and continues the same run",
            }
        )
    return found[:SUGGESTION_LIMIT]
