"""The status report (``control.status.build_report``) as text for a terminal."""

from __future__ import annotations

from control.monitor import format_duration
from control.status_schema import ACTIVE_PHASES


def render_text(report: dict) -> str:
    """Human-readable report: ``NEXT:``, then zero to two ``SUGGEST:`` lines, end it."""
    identity = report["identity"]
    attempts = report["attempts"]
    lines = [
        f"Run: {report['run']}",
        f"Phase: {report['phase']}",
        *render_progress(report),
        f"Project: {identity['project']}  created: {identity['created']}",
        f"Release: {identity['release']['state']}  {identity['release']['path']}",
        "Config snapshot: {state}  {path}".format(**identity["config_snapshot"]),
        f"Attempts: {attempts['count']}",
    ]
    lines += [
        f"  {item['attempt']}  {item['state']}  {item['started']} -> {item['ended']}"
        + (f"  appended: {', '.join(item['appended_modules'])}" if item.get("appended_modules") else "")
        for item in attempts["all"]
    ]
    lines += render_guard(report["guard"])
    lines += render_failures(report["failed_jobs"])
    lines += ["Modules:"] + [f"  {name}: {state}" for name, state in report["modules"].items()]
    lines += render_accepted(report.get("accepted_stages") or [])
    lines += render_reuse(report.get("reuse"))
    lines += render_controller(report.get("controller"))
    lines += [f"Config check: {report['config_drift']}"]
    ask = "" if report["next"]["read_only"] else "  # not read-only, ask the user first"
    lines += [
        f"Why: {report['next']['why']}",
        f"NEXT: {report['next']['command']}{ask}",
    ]
    lines += [render_suggestion(item) for item in report["suggestions"]]
    return "\n".join(lines)


def render_suggestion(item: dict) -> str:
    """One ``SUGGEST:`` line; the comment keeps the command copyable."""
    kind = "read-only" if item["read_only"] else "not read-only, ask the user first"
    return f"SUGGEST: {item['command']}  # {kind}; {item['why']}"


def render_progress(report: dict) -> list[str]:
    progress = report["progress"]
    if progress["total"] is None:
        lines = ["Progress: unknown (no Snakemake progress for the latest attempt yet)"]
    else:
        lines = [f"Progress: {progress['done']}/{progress['total']} steps ({progress['percent']}%)"]
        lines += [
            f"  {item['rule']}: {item['done']}/{item['total']}"
            for item in progress["by_rule"]
            if item["done"] < item["total"]
        ]
    times = report["timing"]
    eta = times["eta_seconds"]
    lines.append(
        f"Elapsed: {format_duration(times['elapsed_seconds'])}"
        + (f"  ETA: ~{format_duration(eta)} (linear estimate)" if eta is not None else "")
    )
    running = report["running_jobs"]
    active = report["phase"] in ACTIVE_PHASES
    if active or running["count"]:
        lines.append(f"{'Running jobs' if active else 'Jobs in flight when it stopped'}: {running['count']}")
        for job in running["jobs"][:10]:
            wildcards = ",".join(f"{key}={value}" for key, value in job["wildcards"].items())
            scheduler = f"  slurm {job['scheduler_job_id']}" if job["scheduler_job_id"] else ""
            lines.append(f"  {job['rule']} {wildcards}  since {job['since']}{scheduler}")
    return lines


def render_controller(controller: dict | None) -> list[str]:
    if not controller:
        return []
    return [
        f"Detached controller: pid {controller.get('pid')} on {controller.get('host')}, "
        f"log {controller.get('log')}"
    ]


def render_accepted(records: list[dict]) -> list[str]:
    if not records:
        return []
    return ["Accepted stages:"] + [
        f"  {item['stage']}: {item['accepted_at'] or '?'} by {item['accepted_by'] or '?'}  {item['record']}"
        for item in records
    ]


def render_reuse(reuse: dict | None) -> list[str]:
    if not reuse:
        return []
    identity = str(reuse["source_run_identity"])[:12]
    lines = [
        f"Reused inputs from run {reuse['source_run']} (identity {identity}, "
        f"attempt {reuse['source_attempt']}, release {reuse['source_release']}):"
    ]
    for item in reuse["entries"]:
        lines.append(f"  {item['module']}: {item['path']}  sha256 {str(item['sha256'])[:12]}")
    return lines


def render_guard(guard: dict) -> list[str]:
    if not guard["present"]:
        return ["Writer guard: none"]
    owner = guard.get("owner") or {}
    lines = [
        f"Writer guard: held, liveness={guard['liveness']}",
        f"  attempt={owner.get('attempt')} host={owner.get('hostname')} pid={owner.get('pid')} "
        f"slurm_job={owner.get('slurm_job_id')} since={owner.get('started')}",
    ]
    if "scheduler_state" in guard:
        lines.append(f"  controller job state: {guard['scheduler_state'] or 'unknown (no sacct answer)'}")
    return lines


def render_failures(jobs: list[dict]) -> list[str]:
    if not jobs:
        return ["Failed jobs: none found in the latest attempt's Snakemake log"]
    lines = [f"Failed jobs: {len(jobs)}"]
    for job in jobs:
        scheduler = f" slurm={job['scheduler_job_id']}" if job["scheduler_job_id"] else ""
        lines.append(f"  rule {job['rule']} jobid={job['jobid']} wildcards={job['wildcards']}{scheduler}")
        lines.append(f"    exit class: {job['exit_class']}  evidence: {job['exit_evidence']}")
        for relative, tail in job["log_tails"].items():
            lines.append(f"    log {relative}" + ("" if tail is not None else "  (file not found)"))
            lines += [f"      | {line}" for line in tail or []]
        lines.append(f"    HINT: {job['hint']}")
    return lines
