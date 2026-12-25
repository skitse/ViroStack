"""Append newly enabled modules to a finished run as a new attempt in the same run directory.

Allowed only when the release, samples, inputs, databases and the effective settings of every
module the run already has are unchanged and the latest attempt succeeded with no writer left.
``pipeline.py add`` checks this and writes ``provenance/append-request.json``; the attempt start
(``begin_attempt``) re-checks the full scientific identity and consumes the request. Existing
products are hashed against their receipts before the attempt and checked again after it.
Anything else is a new run (``extend --from-run``).
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from control.identity import APPEND_RECORD, APPEND_REQUEST, IdentityError, atomic_json, file_hash, now
from control.run_records import (
    effective_config,
    inspect_guard,
    list_attempts,
    read_json,
    recorded_samples,
    refusal,
)

if TYPE_CHECKING:
    from control.config import Context


REQUEST = APPEND_REQUEST
RECORD = APPEND_RECORD
PROTECTED = "protected-products.json"
GLOBAL_KEYS = ("assay", "project", "run", "reuse")
EXTEND = "python scripts/pipeline.py extend --from-run RUN --config CONFIG --output NEW.yaml --run NEW_RUN"


def compare_effective(recorded: dict, ctx: Context) -> tuple[list[str], list[str]]:
    """(newly enabled modules, reasons the change is not purely additive) against a recorded run."""
    current = json.loads(json.dumps(ctx.config))
    reasons = [f"{key} differs" for key in GLOBAL_KEYS if recorded.get(key) != current.get(key)]
    if recorded_samples(recorded) != ctx.sample_rows:
        reasons.append("the samples table differs")
    for key in ("inputs", "databases"):
        old, new = recorded.get(key) or {}, current.get(key) or {}
        reasons += [
            f"{key}.{name} changed or was removed" for name in sorted(old) if new.get(name) != old[name]
        ]
    old_modules = recorded.get("modules") or {}
    before = {name for name, item in old_modules.items() if item.get("enabled")}
    after = {name for name, item in current["modules"].items() if item["enabled"]}
    for name in sorted(before):
        if name not in after:
            reasons.append(f"{name} is no longer enabled")
        elif old_modules[name].get("parameters") != current["modules"][name].get("parameters"):
            reasons.append(f"{name}: effective settings differ (a changed template default counts)")
    return sorted(after - before), reasons


def refuse_changed_resume(run: Path, ctx: Context) -> None:
    """``run``/``resume`` on an existing run: the effective configuration must equal the recorded one."""
    attempts = list_attempts(run, inspect_guard(run))
    recorded = effective_config(run, attempts[-1]) if attempts else None
    if recorded is None:
        return
    added, reasons = compare_effective(recorded, ctx)
    if reasons:
        raise IdentityError(
            "The effective configuration differs from the one this run recorded: " + "; ".join(reasons),
            code="IDN002",
        )
    if added:
        next_step = (
            "Append them to this finished run with `python scripts/pipeline.py add --config CONFIG`."
            if attempts[-1]["state"] == "succeeded"
            else "Resume with the run's original modules first, then `python scripts/pipeline.py add "
            f"--config CONFIG`; or start a new run with `{EXTEND}`."
        )
        raise IdentityError(
            "Newly enabled modules are not part of this run: " + ", ".join(added),
            code="IDN002",
            next_step=next_step,
        )


def check_state(run: Path) -> dict:
    """The run's record and latest attempt, when the run is finished and nobody writes it."""
    record = read_json(run / "provenance/run.json")
    if record is None:
        raise IdentityError(
            f"No owned run to append to: {run}",
            code="APP001",
            next_step="Use `python scripts/pipeline.py run --config CONFIG` for a new run.",
        )
    guard = inspect_guard(run)
    if guard["present"]:
        raise IdentityError(refusal(guard), code="APP001")
    attempts = list_attempts(run, guard)
    if not attempts or attempts[-1]["state"] != "succeeded":
        state = attempts[-1]["state"] if attempts else "missing"
        raise IdentityError(
            f"The latest attempt of {run} is {state}, not succeeded; only a finished run takes "
            "appended modules",
            code="APP001",
        )
    if attempts[-1].get("until"):
        raise IdentityError(
            f"The latest attempt of {run} stopped at a stage ({', '.join(attempts[-1]['until'])}); "
            "the run is not finished",
            code="APP001",
            next_step="Finish the run first: `python scripts/pipeline.py resume --config CONFIG`, then add.",
        )
    return {"record": record, "latest": attempts[-1]}


def request_append(ctx: Context, release: Path) -> list[str]:
    """Check an append and write its request; returns the newly enabled modules."""
    run = Path(ctx.run)
    state = check_state(run)
    latest = state["latest"]
    if Path(str(latest.get("release"))).name != Path(release).name:
        raise IdentityError(
            f"The release differs from the run's ({Path(str(latest.get('release'))).name}); "
            "code changes need a new run",
            code="APP003",
        )
    recorded = effective_config(run, latest)
    if recorded is None:
        raise IdentityError("The latest attempt has no recorded effective configuration", code="APP001")
    added, reasons = compare_effective(recorded, ctx)
    if reasons:
        raise IdentityError("Not a pure addition of modules: " + "; ".join(reasons), code="APP002")
    if not added:
        raise IdentityError("CONFIG enables no module the run does not already have", code="APP005")
    request = {
        "schema_version": 1,
        "base_identity": state["record"]["identity"],
        "base_attempt": latest["attempt"],
        "modules": added,
        "created": now(),
    }
    atomic_json(run / REQUEST, request)
    return added


def _subset(old: dict | list, new: Any) -> bool:
    if isinstance(old, dict):
        return isinstance(new, dict) and all(key in new and new[key] == value for key, value in old.items())
    return isinstance(new, list) and all(item in new for item in old)


def additive_identity(old: dict, new: dict) -> tuple[list[str], list[str]]:
    """(added modules, reasons) comparing two scientific identities of the same run."""
    reasons = [
        f"{key} differs" for key in ("code", "assay", "project_id", "samples") if old.get(key) != new.get(key)
    ]
    for key in ("input_roles", "input_contents", "source_assets", "databases", "imports", "environments"):
        if key in old and not _subset(old[key], new.get(key, {} if isinstance(old[key], dict) else [])):
            reasons.append(f"{key}: a recorded entry changed or is missing")
    old_modules, new_modules = old.get("modules", {}), new.get("modules", {})
    reasons += [
        f"{name}: settings differ or it is no longer enabled"
        for name in sorted(old_modules)
        if new_modules.get(name) != old_modules[name]
    ]
    return sorted(set(new_modules) - set(old_modules)), reasons


def accept_append(run: Path, record: dict, identity: dict) -> dict | None:
    """The append this changed identity is authorised as, or None when no request exists."""
    request = read_json(Path(run) / REQUEST)
    if request is None:
        return None
    if request.get("base_identity") != record.get("identity"):
        raise IdentityError(
            "The append request is stale: the run changed since it was written", code="APP002"
        )
    added, reasons = additive_identity(record.get("scientific_identity") or {}, identity)
    if reasons or added != request.get("modules"):
        reasons = reasons or [f"modules added {added}, requested {request.get('modules')}"]
        raise IdentityError("Not a pure addition of modules: " + "; ".join(reasons), code="APP002")
    return {**request, "previous_identity": record["identity"]}


def receipts(run: Path) -> dict:
    return (read_json(Path(run) / "provenance/products.json") or {}).get("files", {})


def protect_products(run: Path, attempt: str, pending_outputs: Iterable[Any]) -> dict:
    """Before an append attempt: no scheduled job may write a recorded product, and all match receipts."""
    run = Path(run)
    files = receipts(run)
    pending = [Path(str(item)).resolve() for item in pending_outputs]
    for relative in files:
        path = (run / relative).resolve()
        if any(path == item or item in path.parents or path in item.parents for item in pending):
            raise IdentityError(f"Appending would rewrite an existing product: {relative}", code="APP004")
    snapshot = {}
    for relative, expected in sorted(files.items()):
        path = run / relative
        if not path.is_file() or file_hash(path) != expected.get("sha256"):
            raise IdentityError(f"An existing product does not match its receipt: {relative}", code="APP004")
        info = path.stat()
        snapshot[relative] = {
            "sha256": expected["sha256"],
            "size": info.st_size,
            "mtime_ns": info.st_mtime_ns,
        }
    atomic_json(run / "provenance/attempts" / attempt / PROTECTED, {"schema_version": 1, "files": snapshot})
    return snapshot


def verify_protected(run: Path, attempt: str) -> None:
    """After an append attempt: every protected product is byte-identical (re-hashed if its stat moved)."""
    run = Path(run)
    record = read_json(run / "provenance/attempts" / attempt / PROTECTED)
    if record is None:
        return
    changed = []
    for relative, expected in record["files"].items():
        path = run / relative
        if not path.is_file():
            changed.append(relative)
            continue
        info = path.stat()
        if (info.st_size, info.st_mtime_ns) != (expected["size"], expected["mtime_ns"]):
            if file_hash(path) != expected["sha256"]:
                changed.append(relative)
    if changed:
        raise IdentityError(
            "Existing products changed during the append attempt: " + ", ".join(changed[:5]),
            code="APP004",
        )


def is_append(run: Path, attempt: str) -> bool:
    return (Path(run) / "provenance/attempts" / attempt / RECORD).is_file()


def append_requested(run: Path) -> bool:
    return (Path(run) / REQUEST).is_file()
