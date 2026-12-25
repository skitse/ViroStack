"""Read-only run status: identity, attempts, writer guard, failures and the next safe step.

``recover_stale_guard`` is the only function here that writes; ``resume`` calls it, and only a guard whose
recorded host is this host and whose pid is dead is cleared (the interruption is recorded first).
"""

from __future__ import annotations

import getpass
import json
import uuid
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

from control.failures import (
    config_snapshot,
    failed_jobs,
    find_snakemake_log,
    query_sacct,
    snakemake_logs_since,
)
from control.identity import IdentityError, atomic_json, finish_attempt, now
from control.monitor import brief_line
from control.next_step import TOOL, checkout_changed, decide_next, phase_of, situation_of, suggest
from control.progress import read_log, timing
from control.run_records import (
    DEAD,
    OTHER_HOST,
    SCHEDULER_ACTIVE,
    code_digest,
    controller_job_state,
    effective_config,
    host_name,
    inspect_guard,
    is_status_name,
    latest_effective_config,
    list_attempts,
    read_json,
    recorded_samples,
    recorded_state,
    refusal,
    selected_modules,
    status_files,
    summarize_states,
)
from control.status_schema import ACTIVE_PHASES, SCHEMA
from control.status_text import render_suggestion, render_text

# Names module scripts and tests import from here; they live in the files imported above.
__all__ = [
    "TOOL",
    "build_report",
    "checkout_changed",
    "code_digest",
    "decide_next",
    "effective_config",
    "host_name",
    "inspect_guard",
    "is_status_name",
    "latest_effective_config",
    "latest_failed_jobs",
    "list_attempts",
    "module_states",
    "orphaned_jobs",
    "read_json",
    "recorded_samples",
    "recorded_state",
    "recover_stale_guard",
    "refusal",
    "render_suggestion",
    "render_text",
    "selected_modules",
    "suggest",
]

REPO = Path(__file__).resolve().parents[3]
SCHEMA_VERSION = 1  # of guard-release records; the report itself carries SCHEMA
COMPARED = ("assay", "modules", "inputs")
Scheduler = Callable[[list[str]], dict[str, str]]  # Slurm job ids -> states


def latest_failed_jobs(run: Path) -> list[dict]:
    """Failed jobs of the latest attempt; shared with ``diagnose``."""
    attempts = list_attempts(run, inspect_guard(run))
    return failed_jobs(Path(run), attempts[-1] if attempts else None)


def declared_status_files(run: Path, module: str, release: Path, parameters: dict) -> list[Path]:
    """Resolve a module's published status products from its frozen manifest."""
    from control.modules import describe
    from control.product_bindings import condition_matches
    from lib.feature_products import declared_products, name_ok

    if not name_ok(module):
        return []
    directory = release / "modules" / module
    manifest = directory / "module.yaml"
    if not manifest.resolve().is_relative_to(release.resolve()) or not manifest.is_file():
        return []
    base = (run / "results" / module).resolve()
    if not base.is_relative_to(run.resolve()):
        return []
    try:
        products = declared_products(describe(directory), include_unrouted=True)
        files = set()
        for spec in products.values():
            if spec["type"] != "status@1":
                continue
            if "when" in spec and not condition_matches(spec["when"], lambda _: parameters, module):
                continue
            for relative in spec["files"].values():
                path = (base / relative).resolve()
                if path.is_relative_to(base) and path.is_file():
                    files.add(path)
        return sorted(files)
    except (KeyError, OSError, TypeError, ValueError):
        # Older or unreadable declarations cannot establish an observed state.
        return []


def feature_receipts(run: Path, module: str, release: Path) -> set[Path]:
    """The receipts of a module's declared feature tables. They describe a published table, not a
    sample or job, so they are not counted among the module's states."""
    from control.modules import describe
    from lib.feature_products import FEATURE_TYPE, declared_products, name_ok

    if not name_ok(module):
        return set()
    directory = release / "modules" / module
    manifest = directory / "module.yaml"
    if not manifest.resolve().is_relative_to(release.resolve()) or not manifest.is_file():
        return set()
    base = (run / "results" / module).resolve()
    try:
        products = declared_products(describe(directory), include_unrouted=True)
        return {
            (base / spec["status"]).resolve() for spec in products.values() if spec["type"] == FEATURE_TYPE
        }
    except (KeyError, OSError, TypeError, ValueError):
        return set()


def module_states(
    run: Path, modules: list[str], *, effective: dict | None = None, release: Path | None = None
) -> dict[str, str]:
    configured_modules = (effective or {}).get("modules", {})
    states = {}
    for name in modules:
        files = status_files(run, name)
        if release is not None and len(files) > 1:
            receipts = feature_receipts(run, name, release)
            # Keep the receipts when they are all there is: they still say what the module published.
            files = [path for path in files if path.resolve() not in receipts] or files
        if not files and release is not None:
            module_config = configured_modules.get(name)
            parameters = module_config.get("parameters") if isinstance(module_config, dict) else None
            files = declared_status_files(run, name, release, parameters)
        states[name] = summarize_states(files)
    return states


def check_release(attempt: dict | None) -> dict:
    from control.release import verify_release

    path = attempt.get("release") if attempt else None
    if not path:
        return {"path": None, "state": "unknown"}
    if not Path(path).is_dir():
        return {"path": path, "state": "missing"}
    try:
        verify_release(path)
    except (IdentityError, OSError, ValueError) as exc:
        return {"path": path, "state": "not_verified", "detail": str(exc)}
    return {"path": path, "state": "verified"}


def check_snapshot(path: str | None) -> dict:
    from control.snapshot import verify_configuration

    if not path:
        return {"path": None, "state": "unknown"}
    try:
        verify_configuration(path)
    except (IdentityError, OSError, ValueError) as exc:
        return {"path": path, "state": "not_verified", "detail": str(exc)}
    return {"path": path, "state": "verified"}


def config_drift(run: Path, attempt: dict | None, config: Path | None, repo: Path) -> dict:
    """Compare an editable configuration with the effective configuration the latest attempt recorded."""
    if config is None or attempt is None:
        return {"checked": False}
    from control.config import ConfigError, load_context

    effective = effective_config(run, attempt)
    if effective is None:
        return {"checked": False, "reason": "no recorded effective configuration"}
    try:
        ctx = load_context(config, repo)
    except (ConfigError, OSError, ValueError) as exc:
        return {"checked": False, "reason": str(exc)}
    current = json.loads(json.dumps(ctx.config))
    changed = [key for key in COMPARED if current.get(key) != effective.get(key)]
    if recorded_samples(effective) != ctx.sample_rows:
        changed.append("samples")
    from control.append import compare_effective

    added, reasons = compare_effective(effective, ctx)
    return {
        "checked": True,
        "changed": bool(changed),
        "differences": changed,
        "added_modules": [] if reasons else added,
        "newly_enabled": added,
    }


def reuse_summary(run: Path, attempt: dict | None) -> dict | None:
    """The recorded cross-run reuse of an extended run, as the run's own configuration states it."""
    effective = effective_config(run, attempt) or {}
    record = effective.get("reuse")
    if not isinstance(record, dict):
        return None
    entries = [
        {
            "module": item.get("module"),
            "path": item.get("path"),
            "sha256": item.get("sha256"),
            "binds": item.get("binds"),
        }
        for item in record.get("entries", [])
    ]
    return {
        "source_run": record.get("source_run"),
        "source_run_identity": record.get("source_run_identity"),
        "source_attempt": record.get("source_attempt"),
        "source_release": record.get("source_release"),
        "entries": entries,
    }


def build_report(
    run: Path,
    config: Path | None = None,
    repo: Path | None = None,
    host: str | None = None,
    scheduler: Scheduler | None = None,
) -> dict:
    """The ``virostack.status/1`` report (docs/usage/status-schema.md); reads, never writes.

    ``scheduler`` maps Slurm job ids to states; the default asks ``sacct`` (read-only) when installed.
    """
    run = Path(run).resolve()
    if not run.is_dir():
        raise IdentityError(f"Not a run directory: {run}", code="IDN001")
    repo = repo or REPO
    report, situation = observed(run, host, scheduler or query_sacct)
    report["config_drift"] = config_drift(run, report["attempts"]["latest"], config, repo)
    report.update(recorded_beside(run, report["attempts"]["latest"]))
    label = str(config) if config else "CONFIG"
    report["next"] = decide_next(report, situation, label)
    report["brief"] = brief_line(report)
    release = report["identity"]["release"]["path"]
    report["suggestions"] = suggest(report, situation, label, lambda: checkout_changed(run, release, repo))
    return report


def observed(run: Path, host: str | None, scheduler: Scheduler) -> tuple[dict, str]:
    """(report without the parts that need a decision, situation): guard, attempts, jobs and modules."""
    guard = inspect_guard(run, host)
    if guard.get("liveness") == OTHER_HOST:
        guard["scheduler_state"] = controller_job_state(guard, scheduler)
    attempts = list_attempts(run, guard)
    latest = attempts[-1] if attempts else None
    log = find_snakemake_log(run, latest["started"]) if latest else None
    progress, running, submitted = read_log(log)
    situation = situation_of(guard, attempts)
    failed = failed_jobs(run, latest, submitted, scheduler)
    if situation == "running" and failed:
        situation = "failing"
    phase = phase_of(situation, guard)
    release = check_release(latest)
    # The key order is the order `status --json` prints.
    report = {
        "schema": SCHEMA,
        "generated": now(),
        "run": str(run),
        "phase": phase,
        "brief": "",
        "next": {},
        "suggestions": [],
        "progress": progress,
        "running_jobs": running,
        "failed_jobs": failed,
        "timing": timing(latest, progress, phase in ACTIVE_PHASES),
        "guard": guard,
        "attempts": {"count": len(attempts), "latest": latest, "all": attempts},
        "modules": module_states(
            run,
            selected_modules(run, latest),
            effective=effective_config(run, latest),
            release=Path(release["path"]) if release["state"] == "verified" else None,
        ),
        "identity": recorded_identity(run, release, log),
    }
    return report, situation


def recorded_identity(run: Path, release: dict, log: Path | None) -> dict:
    record = read_json(run / "provenance/run.json") or {}
    return {
        "project": (record.get("scientific_identity") or {}).get("project_id"),
        "created": record.get("created"),
        "release": release,
        "config_snapshot": check_snapshot(config_snapshot(log)),
    }


def recorded_beside(run: Path, latest: dict | None) -> dict:
    """Records other commands left in the run: reuse, a detached controller, accepted stages."""
    return {
        "reuse": reuse_summary(run, latest),
        "controller": controller_summary(run),
        "accepted_stages": accepted_stage_records(run),
    }


def controller_summary(run: Path) -> dict | None:
    """The last detached start (pid, host, log), when ``run --detach`` was used."""
    from control.detach import read_controller

    return read_controller(run)


def accepted_stage_records(run: Path) -> list[dict]:
    """Stage acceptance records under ``RUN/stages`` (``scripts/acceptance.py --stage``)."""
    from control.stage_acceptance import accepted_stages

    return accepted_stages(run)


def recover_stale_guard(
    run: Path,
    host: str | None = None,
    scheduler: Scheduler | None = None,
) -> Path | None:
    """Record and clear a stale guard; None when no guard is held.

    Stale means: recorded on this host with a dead pid, or recorded on another host (a controller
    submitted with sbatch) whose Slurm job the scheduler reports as ended. A live pid, an active
    or unknown Slurm job, or an unreadable owner is refused: the old writer may still be there.
    """
    run = Path(run).resolve()
    guard = inspect_guard(run, host)
    if not guard["present"]:
        return None
    criterion = "recorded host equals this host and recorded pid is not alive"
    if guard["liveness"] == OTHER_HOST:
        state = controller_job_state(guard, scheduler or query_sacct)
        if not state or state in SCHEDULER_ACTIVE:
            raise IdentityError(refusal(guard), code="IDN005")
        criterion = f"controller Slurm job {guard['owner']['slurm_job_id']} on another host is {state}"
    elif guard["liveness"] != DEAD:
        raise IdentityError(refusal(guard), code="IDN005")
    owner = guard["owner"]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    event = run / "provenance/guard-releases" / f"{stamp}-{uuid.uuid4().hex[:8]}.json"
    atomic_json(
        event,
        {
            "schema_version": SCHEMA_VERSION,
            "released": now(),
            "released_by": getpass.getuser(),
            "released_on": guard["checked_on"],
            "owner": owner,
            "criterion": criterion,
        },
    )
    close_attempt(run, owner, event)
    return event


def orphaned_jobs(run: Path, scheduler: Scheduler | None = None) -> tuple[list[str], list[str]]:
    """(active, unverified) Slurm ids submitted by an interrupted latest attempt.

    A controller killed at its wall-time limit leaves its submitted jobs running; resubmitting them
    would let two jobs write the same outputs. Only an interrupted attempt is checked, with the
    ids of every Snakemake log it wrote. Ids the scheduler gives no state for are unverified.
    """
    run = Path(run).resolve()
    attempts = list_attempts(run, inspect_guard(run))
    if not attempts or not attempts[-1]["interrupted"]:
        return [], []
    ids = sorted(
        {
            str(job["scheduler_job_id"])
            for log in snakemake_logs_since(run, attempts[-1]["started"])
            for job in read_log(log)[2].values()
            if job.get("scheduler_job_id")
        }
    )
    if not ids:
        return [], []
    states = (scheduler or query_sacct)(ids)
    active = sorted(job for job in ids if states.get(job) in SCHEDULER_ACTIVE)
    unverified = sorted(job for job in ids if job not in states)
    return active, unverified


def close_attempt(run: Path, owner: dict, event: Path) -> None:
    attempt = owner.get("attempt")
    path = run / "provenance/attempts" / str(attempt) / "record.json"
    record = read_json(path)
    if record is not None and record.get("state") == "running":
        finish_attempt(run, attempt, "failed")
        atomic_json(path, {**read_json(path), "interrupted": True, "guard_release": event.name})
        return
    (run / ".writer/owner.json").unlink()
    (run / ".writer").rmdir()
