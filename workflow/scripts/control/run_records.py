"""What a run's own records say: writer guard, attempts, module states, recorded configuration.

The lowest layer of status reporting. Everything here reads and nothing writes, and it imports no other
part of the report, so any control module may use it (``status``, ``append``, ``detach``, stage acceptance,
reuse) without importing the whole report.
"""

from __future__ import annotations

import csv
import json
import os
import socket
from collections.abc import Callable
from pathlib import Path

from control.identity import readable_execution
from lib.producer_states import producer_state
from lib.states import public_state

ALIVE = "alive"
DEAD = "dead"
OTHER_HOST = "unknown_other_host"
UNREADABLE = "unreadable"
# Slurm states of a controller job that is still alive (as in profiles/slurm-generic/status-sacct.sh).
SCHEDULER_ACTIVE = {
    "PENDING",
    "RUNNING",
    "COMPLETING",
    "CONFIGURING",
    "SUSPENDED",
    "RESIZING",
    "REQUEUED",
    "SIGNALING",
    "STAGE_OUT",
}


def host_name() -> str:
    return socket.gethostname()


def read_json(path: Path) -> dict | None:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def inspect_guard(run: Path, host: str | None = None) -> dict:
    """Describe ``run/.writer`` without touching it. Liveness is only checkable on the recorded host."""
    guard = Path(run) / ".writer"
    if not guard.exists():
        return {"present": False}
    owner = read_json(guard / "owner.json")
    if owner is None or type(owner.get("pid")) is not int or owner["pid"] < 1 or not owner.get("hostname"):
        return {"present": True, "owner": None, "liveness": UNREADABLE}
    here = host or host_name()
    if owner["hostname"] != here:
        liveness = OTHER_HOST
    else:
        liveness = ALIVE if pid_alive(owner["pid"]) else DEAD
    return {"present": True, "owner": owner, "liveness": liveness, "checked_on": here}


def list_attempts(run: Path, guard: dict) -> list[dict]:
    """All attempts, oldest first; a 'running' record whose guard is gone is 'interrupted'."""
    held = (guard.get("owner") or {}).get("attempt")
    attempts = []
    for path in (Path(run) / "provenance/attempts").glob("*/record.json"):
        record = read_json(path)
        if record is None:
            continue
        state = record.get("state", "unknown")
        if state == "running" and held != record.get("attempt"):
            state = "interrupted"
        appended = read_json(path.parent / "append.json")
        attempts.append(
            {
                "attempt": record.get("attempt"),
                "state": state,
                "started": record.get("started"),
                "ended": record.get("ended"),
                "release": record.get("release"),
                "interrupted": bool(record.get("interrupted")) or state == "interrupted",
                "appended_modules": appended.get("modules", []) if appended else [],
                "until": list(record.get("until") or []),
                "execution": readable_execution(record.get("execution")),
            }
        )
    return sorted(attempts, key=lambda item: str(item["started"]))


def recorded_state(record: dict | None) -> str:
    """Read a public state or translate the original word from older producer records."""
    if not isinstance(record, dict):
        raise ValueError("status record is not a JSON object")
    word = record.get("state")
    if isinstance(word, str) and word:
        return public_state(word)
    word = record.get("status")
    if isinstance(word, str) and word:
        return producer_state(word)
    raise ValueError("status record has neither a state nor a status")


def summarize_states(records: list[Path]) -> str:
    seen: dict[str, int] = {}
    for path in records:
        try:
            state = recorded_state(read_json(path))
        except ValueError:
            state = UNREADABLE
        seen[state] = seen.get(state, 0) + 1
    if not seen:
        return "unknown"
    if len(seen) == 1:
        return next(iter(seen))
    return "mixed: " + ", ".join(f"{name}={count}" for name, count in sorted(seen.items()))


def is_status_name(name: str) -> bool:
    """``status.json`` and the per-sample or per-step ``*.status.json`` / ``*_status.json`` records
    (the same names the HTML report lists, control/report.py ``is_status_file``)."""
    return name == "status.json" or name.endswith((".status.json", "_status.json"))


def status_files(run: Path, module: str) -> list[Path]:
    """A module's status records: its own ``results/MODULE/status.json``, else every per-sample or
    per-step status record below ``results/MODULE/`` at any depth."""
    base = Path(run) / "results" / module
    top = base / "status.json"
    if top.is_file():
        return [top]
    return sorted(path for path in base.rglob("*.json") if path.is_file() and is_status_name(path.name))


def effective_config(run: Path, attempt: dict | None) -> dict | None:
    if attempt is None:
        return None
    directory = Path(run) / "provenance/attempts" / str(attempt["attempt"])
    return read_json(directory / "effective-config.json")


def latest_effective_config(run: Path) -> dict | None:
    """The effective configuration the run's latest attempt recorded; None when there is none."""
    attempts = list_attempts(run, inspect_guard(run))
    return effective_config(run, attempts[-1] if attempts else None)


def selected_modules(run: Path, attempt: dict | None) -> list[str]:
    effective = effective_config(run, attempt)
    if effective and isinstance(effective.get("modules"), dict):
        return sorted(n for n, m in effective["modules"].items() if isinstance(m, dict) and m.get("enabled"))
    record = read_json(Path(run) / "provenance/run.json") or {}
    return sorted((record.get("scientific_identity") or {}).get("modules", {}))


def recorded_samples(effective: dict) -> dict:
    path = effective.get("samples")
    if not path or not Path(path).is_file():
        return {}
    with Path(path).open(newline="") as handle:
        return {row["sample"]: row for row in csv.DictReader(handle, delimiter="\t")}


def controller_job_state(guard: dict, scheduler: Callable[[list[str]], dict[str, str]]) -> str | None:
    """Slurm state of a controller recorded on another host, when the scheduler can be asked."""
    owner = guard.get("owner") or {}
    job = str(owner.get("slurm_job_id") or "")
    if guard.get("liveness") != OTHER_HOST or not job:
        return None
    return scheduler([job]).get(job)


def code_digest(files: dict[str, str]) -> str:
    """The ``code`` part of the scientific identity from relative path -> file hash."""
    from control.identity import digest
    from control.release import EXECUTION_ROOTS

    return digest({path: sha for path, sha in files.items() if path.split("/", 1)[0] in EXECUTION_ROOTS})


def refusal(guard: dict) -> str:
    if guard["liveness"] == ALIVE:
        return f"Refusing: writer pid {guard['owner']['pid']} is alive on this host; wait for it"
    if guard["liveness"] == OTHER_HOST:
        host = guard["owner"]["hostname"]
        return (
            f"Refusing: guard was recorded on {host}, not {guard['checked_on']}; verify the process or "
            f"Slurm job there and run resume on that host"
        )
    return "Refusing: guard owner record is unreadable; follow docs/usage/recovery.md manually"
