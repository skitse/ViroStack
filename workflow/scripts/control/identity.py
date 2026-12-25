"""Run identity and attempt journals, not a replacement for Snakemake locks."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import socket
import uuid
from collections.abc import Callable, Iterable, Mapping
from datetime import datetime, timezone
from email.parser import BytesParser
from pathlib import Path
from typing import TYPE_CHECKING

from control.errors import IdentityError
from control.run_layout import output_owners
from lib.atomic_json import atomic_json
from lib.content_hash import file_sha256 as file_hash

if TYPE_CHECKING:
    AcceptChange = Callable[[Path, dict, dict], dict | None]


def digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def identify_path(path: str | Path) -> dict:
    """Content identity; paths are descriptive and not part of the content hash."""
    path = Path(path)
    if path.is_file():
        return {
            "path": str(path.resolve()),
            "content_identity": file_hash(path),
            "bytes": path.stat().st_size,
        }
    if path.is_dir():
        files = {}
        for item in sorted(path.rglob("*")):
            if item.is_symlink():
                raise IdentityError(
                    f"Directory input contains symlink; supply explicit stable files: {item}", code="RES006"
                )
            if item.is_file():
                files[str(item.relative_to(path))] = file_hash(item)
        if not files:
            raise IdentityError(f"Input directory is empty: {path}", code="RES006")
        return {"path": str(path.resolve()), "content_identity": digest(files), "files": files}
    raise IdentityError(f"Input is missing or not a regular file/directory: {path}", code="RES006")


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def check_submission_receipts(run: str | Path) -> None:
    """An interrupted or uncertain submission must be investigated before retry."""
    directory = Path(run) / "provenance/submissions"
    if not directory.exists():
        return
    if not directory.is_dir():
        raise IdentityError(
            "Submission evidence is not a directory; preserve it and inspect before retry", code="IDN006"
        )
    for submission in sorted(directory.iterdir()):
        if not submission.is_dir():
            raise IdentityError(
                f"Unexpected submission evidence: {submission}; preserve and inspect before retry",
                code="IDN006",
            )
        _check_submission(submission / "receipt.json")


def _check_submission(receipt: Path) -> None:
    advice = (
        f"{receipt}; check Slurm and preserve evidence before following the maintenance recovery procedure"
    )
    try:
        data = json.loads(receipt.read_text())
    except (OSError, ValueError) as exc:
        raise IdentityError(f"Submission receipt cannot be verified: {advice}", code="IDN006") from exc
    if (
        not isinstance(data, dict)
        or data.get("schema_version") != 1
        or data.get("state") not in {"submitted", "error"}
    ):
        raise IdentityError(f"Unresolved submission receipt: {advice}", code="IDN006")
    if data["state"] == "submitted" and not str(data.get("job_id", "")).isdigit():
        raise IdentityError(f"Submission receipt has no valid job ID: {advice}", code="IDN006")


APPEND_REQUEST = "provenance/append-request.json"
APPEND_RECORD = "append.json"
ADOPT_REQUEST = "provenance/adopt-request.json"
ADOPT_RECORD = "adoption.json"
# pipeline.py run/resume/add hands the controller the options that decide where its jobs run; the
# attempt record keeps them so `status` can print a resume or add that continues the same way.
EXECUTION_VARIABLE = "VIROSTACK_EXECUTION"
EXECUTION_KEYS = ("profile", "cores", "conda_prefix")


def execution_record(
    profile: str | Path | None = None, cores: int | None = None, conda_prefix: str | Path | None = None
) -> dict:
    """The resolved ``--profile`` path, an explicit ``--cores`` and an explicit ``--conda-prefix``, each
    None when not given (then ``pipeline.py`` uses one local core and the project's environments)."""
    return {
        "profile": str(Path(profile).resolve()) if profile else None,
        "cores": cores,
        "conda_prefix": str(Path(conda_prefix).resolve()) if conda_prefix else None,
    }


def readable_execution(value: object) -> dict | None:
    """``value`` as an execution record, or None when it is not one (absent, older release, edited)."""
    if not isinstance(value, dict) or any(key not in value for key in EXECUTION_KEYS):
        return None
    paths_ok = all(value[key] is None or isinstance(value[key], str) for key in ("profile", "conda_prefix"))
    cores = value["cores"]
    if not paths_ok or not (cores is None or (type(cores) is int and cores > 0)):
        return None
    return {key: value[key] for key in EXECUTION_KEYS}


def execution_environment(record: dict, environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """The controller's environment: this process's, plus the execution record."""
    return {**(os.environ if environ is None else environ), EXECUTION_VARIABLE: json.dumps(record)}


def execution_from_environment() -> dict | None:
    """The execution record ``pipeline.py`` handed this controller; None for Snakemake started otherwise."""
    try:
        return readable_execution(json.loads(os.environ.get(EXECUTION_VARIABLE) or "null"))
    except ValueError:
        return None


def begin_attempt(
    run: str | Path,
    scientific_identity: dict,
    effective_config: dict,
    release: str | Path,
    accept_change: AcceptChange | None = None,
    until: Iterable[str] = (),
) -> str:
    """Start an attempt; ``accept_change`` may authorise a changed identity as an append.

    ``until`` lists Snakemake ``--until`` targets: such an attempt delivers only part of the run.
    The record also keeps ``execution``, the options ``pipeline.py`` started the controller with
    (``EXECUTION_VARIABLE``; null when it did not). Records written before that field exist still load.

    A failure after the writer guard exists leaves the guard and its owner file: no blind recovery.
    """
    run = Path(run)
    check_submission_receipts(run)
    expected = digest(scientific_identity)
    old, change = _recorded_run(run, expected, scientific_identity, accept_change)
    run.mkdir(parents=True, exist_ok=True)
    owner = _claim_run(run)
    attempt = owner["attempt"]
    _archive_previous_logs(run)
    record_path = run / "provenance/run.json"
    if not record_path.exists():
        record = {
            "schema_version": 1,
            "output_schema_version": 1,
            "identity": expected,
            "scientific_identity": scientific_identity,
            "created": now(),
        }
        atomic_json(record_path, record)
    if change is not None:
        _record_change(run, old, expected, scientific_identity, attempt, change)
    directory = run / "provenance/attempts" / attempt
    atomic_json(
        directory / "record.json",
        {
            **owner,
            "state": "running",
            "release": str(release),
            "until": list(until),
            "execution": execution_from_environment(),
        },
    )
    atomic_json(directory / "effective-config.json", effective_config)
    for name in ("results", "work", "logs", *output_owners(Path(release))):
        (run / name).mkdir(exist_ok=True)
    return attempt


def _recorded_run(
    run: Path, expected: str, scientific_identity: dict, accept_change: AcceptChange | None
) -> tuple[dict | None, dict | None]:
    """The run's record (None for a new run) and the accepted change of its identity, if it changed."""
    record_path = run / "provenance/run.json"
    if not record_path.exists():
        if run.exists() and any(path.name != ".snakemake" for path in run.iterdir()):
            raise IdentityError(
                f"Run directory contains unowned files; choose a new run: {run}", code="IDN003"
            )
        return None, None
    old = json.loads(record_path.read_text())
    if old.get("identity") == expected:
        return old, None
    change = accept_change(run, old, scientific_identity) if accept_change is not None else None
    if change is None:
        # Raised inside Snakemake's onstart, where pipeline.py cannot print the NEXT line.
        raise IdentityError(
            "[IDN002] Scientific identity changed since this run began (code, module defaults, "
            "configuration, inputs or databases). Do not start a new attempt with this code. "
            "To continue with the code the run started with, start "
            "`python RELEASE/scripts/pipeline.py resume --config CONFIG` from the run's frozen "
            "release (`identity.release.path` in `pipeline.py status --run RUN --json`); "
            "otherwise use a new run or `extend --from-run`. "
            "Full NEXT step: docs/usage/errors.md#idn002",
            code="IDN002",
        )
    return old, change


def _claim_run(run: Path) -> dict:
    """Take the writer guard for a new attempt and return the owner record written into it."""
    guard = run / ".writer"
    try:
        guard.mkdir()
    except FileExistsError as exc:
        raise IdentityError(
            f"Run writer guard exists: {guard}; verify the prior process/job, do not auto-unlock",
            code="IDN004",
        ) from exc
    owner = {
        "attempt": uuid.uuid4().hex,
        "pid": os.getpid(),
        "hostname": socket.gethostname(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "started": now(),
    }
    atomic_json(guard / "owner.json", owner)
    return owner


def _archive_previous_logs(run: Path) -> None:
    """Move the logs of the latest attempt into its record, so the new attempt starts with none."""
    previous = run / "provenance/latest-attempt.json"
    if not previous.is_file() or not (run / "logs").exists():
        return
    target = run / "provenance/attempts" / json.loads(previous.read_text())["attempt"] / "logs"
    if target.exists():
        raise IdentityError(
            "Previous attempt log archive already exists; inspect before retry", code="IDN007"
        )
    shutil.move(str(run / "logs"), str(target))


def _record_change(
    run: Path, old: dict, expected: str, scientific_identity: dict, attempt: str, change: dict
) -> None:
    """Move the run to the identity of an accepted append or adopted release.

    The previous identity stays in ``identity_history``; the request file that asked for it is removed.
    """
    if change.get("kind") == "adoption":
        record, request = ADOPT_RECORD, ADOPT_REQUEST
        detail = {"adopted_release": change["to_release"], "changed_files": change["changed_files"]}
    else:
        record, request = APPEND_RECORD, APPEND_REQUEST
        detail = {"appended_modules": change["modules"]}
    replaced = {
        "identity": old["identity"],
        "scientific_identity": old["scientific_identity"],
        "replaced": now(),
        "by_attempt": attempt,
        **detail,
    }
    atomic_json(run / "provenance/attempts" / attempt / record, change)
    atomic_json(
        run / "provenance/run.json",
        {
            **old,
            "identity": expected,
            "scientific_identity": scientific_identity,
            "identity_history": old.get("identity_history", []) + [replaced],
        },
    )
    (run / request).unlink()


def finish_attempt(run: str | Path, attempt: str, state: str) -> None:
    if state not in {"succeeded", "failed"}:
        raise IdentityError("Invalid terminal state", code="IDN007")
    run = Path(run)
    directory = run / "provenance/attempts" / attempt
    record = json.loads((directory / "record.json").read_text())
    guard = run / ".writer"
    owner = json.loads((guard / "owner.json").read_text())
    if owner.get("attempt") != attempt:
        raise IdentityError("Writer ownership changed; keep guard", code="IDN007")
    atomic_json(directory / "record.json", {**record, "state": state, "ended": now()})
    atomic_json(run / "provenance/latest-attempt.json", {"attempt": attempt, "state": state})
    (guard / "owner.json").unlink()
    guard.rmdir()


def reconcile_environments(current: dict, prior: dict | None, append: bool = False) -> dict:
    """A retry can schedule fewer jobs, but every scheduled environment must match.

    An append attempt may add environments for rules the run did not have before.
    """
    if prior is None:
        return current
    added = {}
    for name, packages in current.items():
        if append and name not in prior:
            added[name] = packages
        elif prior.get(name) != packages:
            raise IdentityError(
                "Installed Conda environment changed or was not in the original run: " + name, code="IDN008"
            )
    return {**prior, **added}


def identify_environment(address: str | Path) -> dict:
    """Record Conda metadata and installed Python distribution metadata, without executing it."""
    address = Path(address).resolve()
    packages = []
    for meta in sorted((address / "conda-meta").glob("*.json")):
        item = json.loads(meta.read_text())
        packages.append({key: item.get(key) for key in ("name", "version", "build", "sha256", "md5")})
    if not packages:
        raise IdentityError("Cannot verify installed Conda packages: " + str(address), code="IDN009")
    distributions = []
    sites = sorted({*address.glob("lib/python*/site-packages"), *address.glob("lib64/python*/site-packages")})
    for site in sites:
        if not site.is_dir():
            continue
        for pth in sorted(site.glob("*.pth")):
            _check_path_file(pth, address)
        distributions += [_distribution(info, address) for info in sorted(site.glob("*.dist-info"))]
    return {"conda": packages, "python_distributions": distributions}


def _check_path_file(pth: Path, address: Path) -> None:
    """A ``.pth`` file may add only directories of its own environment."""
    for line in pth.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith(("#", "import ", "import\t")):
            continue
        referenced = (pth.parent / line).resolve()
        if referenced != address and address not in referenced.parents:
            raise IdentityError(
                "External Python path in site-packages is unsupported: " + str(pth), code="IDN009"
            )


def _distribution(info: Path, address: Path) -> dict:
    """Name, version and file hashes of one installed ``.dist-info`` directory."""
    metadata = info / "METADATA"
    if not metadata.is_file():
        raise IdentityError("Python distribution is missing METADATA: " + str(info), code="IDN009")
    parsed = BytesParser().parsebytes(metadata.read_bytes(), headersonly=True)
    name, version = parsed.get("Name"), parsed.get("Version")
    if not name or not version:
        raise IdentityError("Python distribution has invalid name/version: " + str(info), code="IDN009")
    direct, record = info / "direct_url.json", info / "RECORD"
    if direct.exists():
        try:
            source = json.loads(direct.read_text())
            if not isinstance(source, dict) or not isinstance(source.get("dir_info", {}), dict):
                raise ValueError("invalid direct_url metadata")
        except (OSError, ValueError) as exc:
            raise IdentityError("Invalid Python direct_url metadata: " + str(info), code="IDN009") from exc
    return {
        "location": str(info.relative_to(address)),
        "name": name,
        "version": version,
        "metadata_sha256": file_hash(metadata),
        "record_sha256": file_hash(record) if record.is_file() else None,
        "direct_url_sha256": file_hash(direct) if direct.is_file() else None,
    }
