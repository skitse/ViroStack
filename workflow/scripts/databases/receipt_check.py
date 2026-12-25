"""Fast and full re-checks of a registered resource against its receipt.

Registration hashes every byte once and records a size/mtime snapshot beside
the content identity. A run start compares membership, sizes and mtimes
(no byte reading) and re-hashes only files whose mtime moved. The explicit
full check re-hashes everything; it is the only way to catch a same-size,
same-mtime content change.
"""

from __future__ import annotations

import os
import stat
from pathlib import Path

from lib.content_hash import file_sha256 as sha256_file


def _walk(path: Path) -> tuple[dict, list[str]]:
    """Return {relative file: (size, mtime_ns)} and directories; no byte reads."""
    files: dict = {}
    directories: list[str] = []
    for root, names, filenames in os.walk(path, followlinks=False):
        for name in names + filenames:
            item = Path(root) / name
            info = item.lstat()
            relative = item.relative_to(path).as_posix()
            if stat.S_ISDIR(info.st_mode):
                directories.append(relative)
            elif stat.S_ISREG(info.st_mode):
                files[relative] = (info.st_size, info.st_mtime_ns)
            else:
                raise ValueError(f"Resource contains a symlink or special file: {item}")
    return files, sorted(directories)


def stat_snapshot(path: Path) -> dict:
    """Receipt-side snapshot: {relative file: [size, mtime_ns]}."""
    path = Path(path)
    if path.is_file():
        info = path.stat()
        return {path.name: [info.st_size, info.st_mtime_ns]}
    files, _ = _walk(path)
    return {relative: [size, mtime] for relative, (size, mtime) in sorted(files.items())}


def verify_against_receipt(path: Path, receipt: dict, *, full: bool = False) -> list[str]:
    """Return a list of problems (empty means the resource matches its receipt).

    Default: membership + size + mtime; files with a moved mtime are re-hashed.
    full=True re-hashes every file. A receipt with no snapshot (older receipt)
    is verified fully.
    """
    path = Path(path)
    recorded = receipt.get("files") or {}
    snapshot = receipt.get("stat_snapshot")
    try:
        files, directories = _walk(path) if path.is_dir() else ({}, [])
    except (OSError, ValueError) as exc:
        return [f"cannot enumerate resource: {exc}"]
    if path.is_file():
        info = path.stat()
        files = {path.name: (info.st_size, info.st_mtime_ns)}
    problems = []
    missing = sorted(set(recorded) - set(files))
    extra = sorted(set(files) - set(recorded))
    problems.extend(f"file missing: {rel}" for rel in missing)
    problems.extend(f"file added since registration: {rel}" for rel in extra)
    if path.is_dir() and directories != list(receipt.get("directories") or []):
        problems.append("directory membership differs from the receipt")
    deep = full or not isinstance(snapshot, dict)
    for rel in sorted(set(recorded) & set(files)):
        size, mtime = files[rel]
        if size != recorded[rel].get("size"):
            problems.append(f'size changed: {rel} ({recorded[rel].get("size")} -> {size} bytes)')
            continue
        moved = deep or list(snapshot.get(rel) or []) != [size, mtime]
        if not moved:
            continue
        target = path if path.is_file() else path / rel
        if sha256_file(target) != recorded[rel].get("sha256"):
            problems.append(f"content changed: {rel}")
    return problems
