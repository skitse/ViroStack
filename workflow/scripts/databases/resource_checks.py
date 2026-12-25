"""Read-only checks of a prepared resource; the result is the content of its receipt."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sqlite3
import stat
import time
from pathlib import Path, PurePosixPath
from typing import NoReturn

from databases import content_checks, receipt_check
from databases.registry import ResourceError, relative_path
from lib.content_hash import file_sha256


def resource_payload(path: Path, *, hash_files: bool = True) -> dict:
    """Record every directory member; reject links and special files explicitly."""
    path = Path(path)
    files, directories = {}, []
    if path.is_file():
        files[path.name] = {"size": path.stat().st_size}
        if hash_files:
            files[path.name]["sha256"] = file_sha256(path)
    elif path.is_dir():

        def fail_walk(error: OSError) -> NoReturn:
            raise ResourceError(f"Cannot enumerate resource directory: {error}") from error

        for root, names, filenames in os.walk(path, followlinks=False, onerror=fail_walk):
            for name in sorted(names + filenames):
                item = Path(root) / name
                mode = item.lstat().st_mode
                relative = item.relative_to(path).as_posix()
                if stat.S_ISDIR(mode):
                    directories.append(relative)
                elif stat.S_ISREG(mode):
                    files[relative] = {"size": item.stat().st_size}
                    if hash_files:
                        files[relative]["sha256"] = file_sha256(item)
                else:
                    raise ResourceError(f"Resource contains a symlink or special file: {item}")
    else:
        raise ResourceError(f"Resource is not a regular file or directory: {path}")
    return {"files": files, "directories": sorted(directories)}


def validate_dvf_models(path: str | Path) -> set[str]:
    """Validate direct-child model selection and numerical calibration pairs."""
    path = Path(path)
    if not path.is_dir():
        raise ResourceError("DVF models must be a directory")
    required = set()
    for size in ("0.15", "0.3", "0.5", "1"):
        prefix = f"model_siamese_varlen_{size}k"
        children = [p for p in path.iterdir() if p.is_file() and prefix in p.name]
        checkpoints = [p for p in children if p.name.endswith(".pth")]
        preds = [p for p in children if "Y_pred" in p.name]
        labels = [p for p in children if "Y_true" in p.name]
        if any(len(group) != 1 for group in (checkpoints, preds, labels)):
            raise ResourceError(f"DVF {size}k requires exactly one model and matching Y_pred/Y_true files")
        model, pred, label = checkpoints[0], preds[0], labels[0]
        if (
            not re.search(r"_fl\d+", model.name)
            or not re.search(r"_fn\d+", model.name)
            or not re.search(r"_dn\d+", model.name)
        ):
            raise ResourceError(f"DVF {size}k model name lacks architecture parameters")
        if (
            not pred.name.startswith(model.name + "_")
            or not label.name.startswith(model.name + "_")
            or pred.name.replace("Y_pred", "Y_true") != label.name
        ):
            raise ResourceError(f"DVF {size}k calibration files do not match the model and each other")
        try:
            scores = [float(x) for x in pred.read_text().split()]
            truth = [float(x) for x in label.read_text().split()]
        except (OSError, ValueError, UnicodeError) as exc:
            raise ResourceError(f"DVF {size}k calibration contains invalid numbers") from exc
        if not scores or len(scores) != len(truth) or any(not math.isfinite(v) for v in scores + truth):
            raise ResourceError(f"DVF {size}k calibration arrays are empty, nonfinite or different lengths")
        if 1 in truth and truth.index(1) == 0:
            raise ResourceError(f"DVF {size}k calibration yields an empty null distribution")
        required.update(p.name for p in (model, pred, label))
    return required


# DRAM writes null for a search channel it did not set up. KEGG needs a licence and UniRef is skipped
# with `--skip_uniref`; DRAM then annotates without them. Every other channel must be set up.
DRAM_OPTIONAL_CHANNELS = ("kegg", "uniref")


def _dram_check(path: Path) -> dict:
    """Check a DRAM CONFIG; return which search channels it sets up and its KO source."""
    config = json.loads((path / "CONFIG").read_text())
    if not config.get("dram_version"):
        raise ResourceError("DRAM CONFIG has no dram_version; do not rewrite the shared CONFIG")
    databases = config.get("search_databases") or {}
    if not databases:
        raise ResourceError("DRAM CONFIG has no search database channels")
    absent = sorted(key for key in DRAM_OPTIONAL_CHANNELS if databases.get(key) is None)
    ko_source = _dram_channels(path, databases)
    _dram_descriptions(path / "description_db.sqlite", absent)
    return {
        "dram_version": str(config["dram_version"]),
        "channels_set_up": sorted(key for key, value in databases.items() if value is not None),
        "channels_absent": absent,
        "ko_source": ko_source,
    }


def _dram_channels(path: Path, databases: dict) -> str:
    """Every required channel is set up and names an existing file; return the KO source."""
    missing = sorted(
        key for key, value in databases.items() if value is None and key not in DRAM_OPTIONAL_CHANNELS
    )
    if missing:
        raise ResourceError(f"DRAM CONFIG has null search database channels: {', '.join(missing)}")
    if databases.get("kegg") is not None:
        ko_source = "kegg"
    elif databases.get("kofam_hmm") is not None and databases.get("kofam_ko_list") is not None:
        ko_source = "kofam"
    else:
        raise ResourceError("DRAM CONFIG has no KO source: set up kegg, or both kofam_hmm and kofam_ko_list")
    # DRAM stores a mapping with loc fields in recent versions.
    for key, value in databases.items():
        location = value.get("loc") if isinstance(value, dict) else value
        # An absolute location replaces ``path`` when joined.
        if isinstance(location, str) and location and not (path / location).exists():
            raise ResourceError(f"DRAM channel {key} points to a missing file")
    return ko_source


def _dram_descriptions(sqlite_path: Path, absent: list[str]) -> None:
    """Every description table has rows, except those of the channels that are not set up."""
    # DRAM keeps a <channel>_description table for every channel; an absent channel's table is empty.
    may_be_empty = {f"{key}_description" for key in absent}
    try:
        with sqlite3.connect(sqlite_path.resolve().as_uri() + "?mode=ro", uri=True) as db:
            tables = [row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")]
            if not tables:
                raise ResourceError("DRAM description database has no tables")
            for table in tables:
                if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", table):
                    raise ResourceError("Unexpected DRAM description table name")
                empty = db.execute(f'SELECT 1 FROM "{table}" LIMIT 1').fetchone() is None
                if empty and table not in may_be_empty:
                    raise ResourceError(f"DRAM description table {table} is empty")
    except sqlite3.Error as exc:
        raise ResourceError(f"Invalid DRAM description database: {exc}") from exc


def _matches(rel: str, pattern: str) -> bool:
    return PurePosixPath(rel).match(pattern)


def _content_checks(path: Path, spec: dict, name: str, required: list[str], *, deep: bool) -> dict:
    """Reject HTML/truncated/unpressed files; return computed record counts per file."""
    observed: dict = {}
    pressed = str(spec.get("build_output", "")) if spec.get("builder") == "hmmpress" else ""
    try:
        for rel in required:
            item = path if path.is_file() else path / rel
            count = content_checks.check_file(item, rel, deep=deep)
            content_checks.check_indexes(item, rel, require_hmm_index=bool(pressed) and rel.endswith(pressed))
            if count is not None:
                observed[rel] = count
        if deep:
            content_checks.check_record_expectations(observed, spec, name, _matches)
    except content_checks.ContentError as exc:
        raise ResourceError(f"{name}: {exc}") from exc
    return observed


def validate_resource(path: Path, spec: dict, name: str, *, hash_files: bool = True) -> dict:
    """Read only; returns a receipt, never mutates the resource directory."""
    path = path.resolve()
    if not path.exists():
        raise ResourceError(f"{name}: resource path is missing: {path}")
    required_files = _required_files(path, spec["expected"], name)
    payload_data = resource_payload(path, hash_files=hash_files)
    if name == "dvf_models":
        required = validate_dvf_models(path)
        if not required <= required_files:
            raise ResourceError("DVF registry must include every model and calibration file in its receipt")
    dram = _dram_check(path) if spec.get("validator") == "dram" else None
    if spec.get("validator") == "fasta":
        _check_fasta(path, required_files, name)
    observed = _content_checks(path, spec, name, sorted(required_files), deep=hash_files)
    payload = json.dumps(payload_data, sort_keys=True, separators=(",", ":")).encode()
    extra = (
        {"records_observed": observed, "stat_snapshot": receipt_check.stat_snapshot(path)}
        if hash_files
        else {}
    )
    if dram is not None:
        # Which DRAM search channels exist, for the methods text (e.g. annotated without KEGG and UniRef).
        extra["dram_config"] = dram
    return {
        "schema_version": 2,
        **extra,
        "resource": name,
        "version": str(spec["version"]),
        "path": str(path),
        **payload_data,
        "content_identity": hashlib.sha256(payload).hexdigest() if hash_files else None,
        "validation_level": "content_verified" if hash_files else "structure_checked",
        "identity_scope": "single_file" if path.is_file() else "complete_directory",
        "scientific_smoke": "not_run",
        "upstream_checksum_verified": False,
        "checked_at_unix": time.time(),
    }


def _required_files(path: Path, patterns: list[str], name: str) -> set[str]:
    """Relative names of the nonempty files the expected patterns match; each pattern needs one."""
    found = set()
    for pattern in patterns:
        relative_path(pattern)
        if path.is_file():
            matches = [path] if pattern in (".", "*") or path.match(pattern) else []
        else:
            matches = sorted(path.glob(pattern))
        valid = [item for item in matches if content_checks.nonempty(item)]
        if not valid:
            raise ResourceError(f"{name}: missing or empty required file pattern {pattern}")
        found.update(item.name if path.is_file() else str(item.relative_to(path)) for item in valid)
    return found


def _check_fasta(path: Path, required_files: set[str], name: str) -> None:
    for rel in required_files:
        with (path if path.is_file() else path / rel).open("rb") as handle:
            if handle.read(1) != b">":
                raise ResourceError(f"{name}: {rel} is not an uncompressed FASTA")
