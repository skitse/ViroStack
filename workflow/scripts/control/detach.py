"""Start the Snakemake controller detached from the terminal so a dropped SSH session cannot kill it.

The controller is the process that holds the run's writer guard, so a detached start changes
nothing about guard semantics: the guard is still taken by Snakemake's ``onstart`` hook and
``status`` still reports it. Everything checked before launching (configuration, release, profile)
runs in the foreground, so its errors appear on the terminal.

The log lives under ``RUN/.snakemake/controller/`` because ``RUN/logs`` is created and archived by
the attempt itself: a file there before the attempt starts would make the run look unowned.
"""

from __future__ import annotations

import getpass
import json
import socket
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from control.config import ConfigError
from control.run_records import inspect_guard

CONTROLLER_DIR = ".snakemake/controller"
LOG_NAME = "controller.log"
RECORD_NAME = "controller.json"
SETTLE_SECONDS = 2.0
TAIL_LINES = 15


def controller_files(run: Path) -> tuple[Path, Path]:
    directory = Path(run) / CONTROLLER_DIR
    return directory / LOG_NAME, directory / RECORD_NAME


def read_controller(run: Path) -> dict | None:
    """The last detached start recorded for a run, or None."""
    _, record = controller_files(run)
    try:
        data = json.loads(record.read_text())
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def log_tail(path: Path) -> str:
    try:
        lines = path.read_text(errors="replace").splitlines()[-TAIL_LINES:]
    except OSError:
        return "(no log written)"
    return "\n".join(lines)


def refuse_if_controlled(run: Path) -> None:
    guard = inspect_guard(run)
    if guard["present"]:
        owner = guard.get("owner") or {}
        raise ConfigError(
            f"A writer guard is already held on {run} (pid {owner.get('pid')}, host "
            f"{owner.get('hostname')}, liveness {guard['liveness']}); not starting a second controller",
            code="RUN005",
        )


def start_detached(
    command: list[str],
    run: Path,
    config: Path,
    *,
    settle: float = SETTLE_SECONDS,
    popen: Callable[..., subprocess.Popen] = subprocess.Popen,
    sleep: Callable[[float], None] = time.sleep,
    env: dict[str, str] | None = None,
) -> dict:
    """Launch ``command`` in its own session with output appended to the controller log.

    ``env`` is the controller's environment (None: this process's), as for a foreground start.
    """
    run = Path(run)
    refuse_if_controlled(run)
    log, record = controller_files(run)
    log.parent.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc).isoformat()
    with log.open("ab") as handle:
        handle.write(f"\n=== detached controller start {started} ===\n".encode())
        handle.flush()
        process = popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            close_fds=True,
            env=env,
        )
    sleep(settle)
    exited = process.poll()
    if exited not in (None, 0):
        raise ConfigError(
            f"Detached controller exited with status {exited} right after starting; last log lines "
            f"of {log}:\n{log_tail(log)}",
            code="RUN006",
        )
    data = {
        "pid": process.pid,
        "host": socket.gethostname(),
        "user": getpass.getuser(),
        "started": started,
        "log": str(log),
        "config": str(config),
        "run": str(run),
        "finished_quickly": exited == 0,
    }
    record.write_text(json.dumps(data, indent=2) + "\n")
    return data


def follow_instructions(data: dict) -> list[str]:
    """What to print after a detached start; the controller keeps running without this terminal."""
    run = data["run"]
    return [
        f"Controller started detached: pid {data['pid']} on {data['host']}.",
        f"Controller log (Snakemake's own output): {data['log']}",
        f"Follow:  python scripts/pipeline.py status --run {run} --watch",
        f"Update:  python scripts/pipeline.py status --run {run} --brief",
        "Closing this terminal or losing the SSH connection does not stop the controller.",
        "If it is killed anyway, `status` reports the interruption and `resume` continues.",
    ]
