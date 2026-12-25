"""Stage acceptance: a record, written outside the DAG, that a stage of a run was checked and accepted.

Two records, neither of them an input of any rule (a conformance test checks the real DAGs):

* ``RUN/provenance/attempts/ID/stage-targets.json``, written by the Snakefile when an attempt starts:
  every stage in order with its enabled modules, and the delivery targets of each module (the files
  ``stage_NAME`` waits for), relative to RUN. It is what a stage must deliver, as the code of that
  attempt declared it.
* ``RUN/stages/NAME.accepted.json``, written by ``scripts/acceptance.py --run RUN --stage NAME``: who
  accepted NAME and when, the run identity, release and configuration hash, the state of every
  module of NAME and the earlier stages, and every checked file with its size. It is never
  overwritten and never read by the workflow, so writing it reruns nothing.

A module counts as finished when each of its status.json files (``RUN/results/MODULE/status.json``
or one level below, as ``status`` reads them, with its ``state`` or ``status`` key:
``control.status.recorded_state``) holds an accepted state and every declared target
exists; a target under ``results/`` must also be a completed product in
``provenance/products.json`` with the same size and SHA-256. A module without status.json is reported as such
(its state is not assumed, and the record carries a warning, plus one per empty delivered file). The check refuses while a controller holds the run or after an
interruption, and for a run whose attempts did not record their stage targets.
"""

from __future__ import annotations

import getpass
import os
import uuid
from pathlib import Path

from control.identity import IdentityError, atomic_json, file_hash, now
from control.stages import Stages, module_of_target
from control.run_records import (
    host_name,
    inspect_guard,
    list_attempts,
    read_json,
    recorded_state,
    status_files,
    summarize_states,
)
from lib.states import COMPLETED, EMPTY_CANDIDATES, FILTERED_ALL, NO_HITS, NOT_APPLICABLE

TARGETS_FILE = "stage-targets.json"
TARGETS_SCHEMA = "virostack.stage-targets/1"
RECORD_DIR = "stages"
RECORD_SUFFIX = ".accepted.json"
RECORD_SCHEMA = "virostack.stage-acceptance/1"
# status.json states that mean "finished": completed, or a valid empty result (lib/states.py).
ACCEPTED_STATES = frozenset({COMPLETED, EMPTY_CANDIDATES, FILTERED_ALL, NO_HITS, NOT_APPLICABLE})
NO_STATUS = "no status.json"
ACCEPTED_KEYS = ("stage", "accepted_at", "accepted_by")
SCOPE = (
    "Workflow completeness of these stages: module states and delivered files, checked against the "
    "run's own records. Not scientific acceptance of the results."
)


def record_targets(run: Path, attempt: str, stages: Stages, targets: list[str], enabled: list[str]) -> Path:
    """Write the attempt's stage targets (the Snakefile calls this right after the attempt begins)."""
    run = Path(run)
    own: dict[str, list[str]] = {name: [] for name in enabled}
    for target in targets:
        own.setdefault(module_of_target(target, run), []).append(str(Path(target).relative_to(run)))
    path = run / "provenance/attempts" / attempt / TARGETS_FILE
    atomic_json(
        path,
        {
            "schema": TARGETS_SCHEMA,
            "attempt": attempt,
            "stages": [
                {"name": name, "modules": [module for module in members if module in own]}
                for name, members in stages
            ],
            "targets": {module: sorted(set(paths)) for module, paths in sorted(own.items())},
        },
    )
    return path


def record_path(run: Path, stage: str) -> Path:
    return Path(run) / RECORD_DIR / f"{stage}{RECORD_SUFFIX}"


def accepted_stages(run: Path) -> list[dict]:
    """The stage records of a run, oldest first, for ``status``; an unreadable record keeps its name."""
    found = []
    for path in sorted((Path(run) / RECORD_DIR).glob(f"*{RECORD_SUFFIX}")):
        record = read_json(path) or {}
        text = {key: record.get(key) if isinstance(record.get(key), str) else None for key in ACCEPTED_KEYS}
        found.append(
            {
                "stage": text["stage"] or path.name[: -len(RECORD_SUFFIX)],
                "accepted_at": text["accepted_at"],
                "accepted_by": text["accepted_by"],
                "record": str(path),
            }
        )
    return sorted(found, key=lambda item: (item["accepted_at"] or "", item["stage"]))


def refuse_while_active(run: Path) -> dict:
    """The latest attempt when no controller holds the run and it was not interrupted (else STG001)."""
    guard = inspect_guard(run)
    if guard["present"]:
        raise IdentityError(
            f"A controller holds the run (writer guard, liveness {guard['liveness']}); a stage is accepted "
            "only when nothing runs",
            code="STG001",
        )
    attempts = list_attempts(run, guard)
    if not attempts:
        raise IdentityError("No attempt is recorded for this run; nothing has run yet", code="STG002")
    latest = attempts[-1]
    if latest["interrupted"] or latest["state"] not in {"succeeded", "failed"}:
        raise IdentityError(
            f"The latest attempt {latest['attempt']} is {latest['state']} and did not finish; jobs it "
            "submitted may still be running",
            code="STG001",
        )
    return latest


def status_problems(path: Path) -> list[str]:
    try:
        state = recorded_state(read_json(path))
    except ValueError:
        return [f"{path.name} has no readable state"]
    return [] if state in ACCEPTED_STATES else [f"state is {state}"]


def check_file(run: Path, relative: str, receipt: dict) -> tuple[list[dict], list[str]]:
    """(checked files, problems) for one declared target; directories are checked member by member."""
    path = run / relative
    if not path.is_relative_to(run) or path.resolve() != path:
        return [], [f"{relative} is a linked or out-of-run stage target"]
    if not path.exists():
        return [], [f"{relative} is missing"]
    covered = relative.split("/", 1)[0] == "results"
    files = receipt.get("files") or {}
    if path.is_dir():
        members = sorted(
            str(item.relative_to(run))
            for item in path.rglob("*")
            if (item.is_file() or item.is_symlink()) and item.name != ".snakemake_timestamp"
        )
        recorded = (receipt.get("directories") or {}).get(relative)
        problems = []
        if covered and recorded is None:
            problems.append(f"{relative}/ is not recorded as a completed product")
        elif covered and sorted(recorded) != members:
            problems.append(f"{relative}/ holds other files than the products receipt records")
        checked = []
        for member in members:
            item, more = file_entry(run, member, files.get(member), covered)
            checked.append(item)
            problems += more if recorded is not None else []  # one problem for an unrecorded directory
        return checked, problems
    item, problems = file_entry(run, relative, files.get(relative), covered)
    return [item], problems


def file_entry(run: Path, relative: str, entry: dict | None, covered: bool) -> tuple[dict, list[str]]:
    path = run / relative
    if not path.is_file() or path.resolve() != path:
        return {"path": relative, "receipt": "invalid file"}, [f"{relative} is not a regular in-run file"]
    size = path.stat().st_size
    item = {"path": relative, "bytes": size, "receipt_sha256": (entry or {}).get("sha256")}
    if not covered:
        item["receipt"] = "not covered (outside results/)"
        return item, []
    if entry is None:
        item["receipt"] = "missing"
        return item, [f"{relative} is not recorded as a completed product"]
    if entry.get("size") != size:
        item["receipt"] = "size differs"
        return item, [f"{relative} has {size} bytes, the products receipt recorded {entry.get('size')}"]
    if not entry.get("sha256") or file_hash(path) != entry["sha256"]:
        item["receipt"] = "sha256 differs"
        return item, [f"{relative} SHA-256 differs from the completed-product receipt"]
    item["receipt"] = "matches"
    return item, []


def check_stage(run: Path, stage: str) -> dict:
    """Read-only evaluation of ``stage`` and every earlier stage; ``problems`` empty means complete.

    Raises IDN001 (not a run), STG001 (running or interrupted), STG002 (no attempt, unknown stage, or
    no enabled module up to the stage) or STG004 (no stage targets recorded).
    """
    run = Path(run).resolve()
    if not (run / "provenance/run.json").is_file():
        raise IdentityError(f"Not a run directory: {run}", code="IDN001")
    latest = refuse_while_active(run)
    covered, targets = stages_up_to(run, stage, latest)
    receipt = read_json(run / "provenance/products.json") or {}
    modules, files, problems, warnings = {}, [], [], []
    for item in covered:
        for module in item["modules"]:
            declared = targets.get(module) or []
            entry, found = check_module_outputs(run, module, declared, receipt)
            modules[module] = {"stage": item["name"], **entry}
            files += found
            problems += [f"{module}: {note}" for note in entry["problems"]]
            if entry["status"] == NO_STATUS:
                warnings += no_status_warnings(module, found)
    return {
        "run": str(run),
        "stage": stage,
        "stages": [item["name"] for item in covered],
        "attempt": latest,
        "modules": modules,
        "files": files,
        "problems": problems,
        "warnings": warnings,
    }


def stages_up_to(run: Path, stage: str, latest: dict) -> tuple[list[dict], dict[str, list[str]]]:
    """(``stage`` and the stages before it, module -> declared targets) as the latest attempt recorded."""
    targets = read_json(run / "provenance/attempts" / str(latest["attempt"]) / TARGETS_FILE)
    if not targets or targets.get("schema") != TARGETS_SCHEMA:
        raise IdentityError(
            f"Attempt {latest['attempt']} did not record its stage targets (started by a release before "
            "stage acceptance), so the declared outputs of its modules are unknown",
            code="STG004",
        )
    names = [item["name"] for item in targets["stages"]]
    if stage not in names:
        raise IdentityError(
            f"Stage {stage!r} is not a stage of this run; its stages in order: {', '.join(names)}",
            code="STG002",
        )
    covered = targets["stages"][: names.index(stage) + 1]
    if not any(item["modules"] for item in covered):
        raise IdentityError(
            f"Stage {stage} and the stages before it have no enabled module in this run; there is nothing "
            "to check, so nothing is accepted (accept a later stage)",
            code="STG002",
        )
    return covered, targets["targets"]


def check_module_outputs(
    run: Path, module: str, declared: list[str], receipt: dict
) -> tuple[dict, list[dict]]:
    """(the module's part of the record, its checked files): declared targets, then status records."""
    found, notes = [], []

    def check(relative: str) -> None:
        checked, more = check_file(run, relative, receipt)
        found.extend({**entry, "module": module} for entry in checked)
        notes.extend(more)

    if not declared:
        notes.append("no declared outputs recorded")
    for relative in declared:
        check(relative)
    verified = {entry["path"] for entry in found}
    records = status_files(run, module)
    regular = []
    for path in records:
        relative = str(path.relative_to(run))
        if path.resolve() != path:
            notes.append(f"{relative}: status is a linked file")
            continue
        regular.append(path)
        if relative not in verified and relative in (receipt.get("files") or {}):
            check(relative)
        notes += [f"{relative}: {text}" for text in status_problems(path)]
    entry = {
        "status": summarize_states(regular) if regular else NO_STATUS,
        "status_files": [str(path.relative_to(run)) for path in records],
        "declared_outputs": len(declared),
        "problems": notes,
    }
    return entry, found


def no_status_warnings(module: str, found: list[dict]) -> list[str]:
    """Nothing but the files tells whether this module worked: say so, and name empty files."""
    return [f"{module}: no status.json, only its delivered files were checked"] + [
        f"{module}: {entry['path']} is empty and the module records no state"
        for entry in found
        if entry.get("bytes") == 0
    ]


def release_id(path: str | None) -> str | None:
    record = read_json(Path(path) / "release.json") if path else None
    return (record or {}).get("release_id") or (Path(path).name if path else None)


def build_record(run: Path, evaluation: dict, note: str | None) -> dict:
    latest = evaluation["attempt"]
    effective = run / "provenance/attempts" / str(latest["attempt"]) / "effective-config.json"
    identity = (read_json(run / "provenance/run.json") or {}).get("identity")
    return {
        "schema": RECORD_SCHEMA,
        "stage": evaluation["stage"],
        "stages": evaluation["stages"],
        "accepted_at": now(),
        "accepted_by": getpass.getuser(),
        "accepted_on": host_name(),
        "note": note,
        "run": str(run),
        "run_identity": identity,
        "attempt": {key: latest.get(key) for key in ("attempt", "state", "started", "ended", "until")},
        "release": {"path": latest.get("release"), "id": release_id(latest.get("release"))},
        "config_sha256": file_hash(effective) if effective.is_file() else None,
        "modules": {
            name: {key: value for key, value in item.items() if key != "problems"}
            for name, item in evaluation["modules"].items()
        },
        "files": evaluation["files"],
        "warnings": evaluation["warnings"],
        "scope": SCOPE,
    }


def accept_stage(run: Path, stage: str, note: str | None = None, write: bool = True) -> tuple[Path, dict]:
    """Check ``stage`` and write its record (with ``write=False`` only check it).

    STG003 when it was accepted before (only when writing); STG002 when it is not complete, with the
    problems in the error's ``problems``. Returns the record path and the record.
    """
    run = Path(run).resolve()
    target = record_path(run, stage)
    if write and target.exists():
        raise IdentityError(f"Stage {stage} was already accepted: {target}", code="STG003")
    evaluation = check_stage(run, stage)
    if evaluation["problems"]:
        error = IdentityError(
            f"Stage {stage} is not complete: {len(evaluation['problems'])} problem(s)", code="STG002"
        )
        error.problems = evaluation["problems"]
        raise error
    record = build_record(run, evaluation, note)
    if not write:
        return target, record
    # A controller that started while the files were checked changes what was checked.
    if refuse_while_active(run)["attempt"] != evaluation["attempt"]["attempt"]:
        raise IdentityError("A new attempt started while the stage was checked", code="STG001")
    temporary = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
    atomic_json(temporary, record)
    try:
        os.link(temporary, target)  # fails instead of replacing an existing record
    except FileExistsError as exc:
        raise IdentityError(f"Stage {stage} was already accepted: {target}", code="STG003") from exc
    finally:
        temporary.unlink()
    return target, record
