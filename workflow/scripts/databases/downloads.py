"""Fetch a source archive over HTTPS, resuming a partial download, and unpack it."""

from __future__ import annotations

import json
import os
import shutil
import tarfile
import urllib.parse
import urllib.request
import zipfile
from http.client import HTTPResponse
from pathlib import Path, PurePosixPath

from databases.registry import ResourceError, relative_path
from lib.content_hash import file_sha256


def fetch(url: str, archive: Path, sha256: str | None) -> None:
    """Download ``url`` to ``archive`` with a receipt beside it; a partial download is resumed."""
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme != "https" or parsed.username or parsed.password:
        raise ResourceError("Download sources must be HTTPS URLs without embedded credentials")
    receipt_path = archive.with_name(archive.name + ".download.json")
    if archive.exists():
        _check_saved_archive(url, archive, sha256, receipt_path)
        return
    part = archive.with_suffix(archive.suffix + ".part")
    partial_receipt = part.with_name(part.name + ".json")
    request, offset = _resume_request(url, part, partial_receipt, sha256)
    with urllib.request.urlopen(request, timeout=60) as response:
        _receive(response, url, part, partial_receipt, offset)
    if not part.stat().st_size:
        raise ResourceError("Downloaded archive is empty")
    if sha256 and file_sha256(part) != sha256:
        raise ResourceError("Downloaded archive checksum mismatch; .part retained")
    os.replace(part, archive)
    record = {"url": url, "sha256": file_sha256(archive), "upstream_checksum_verified": bool(sha256)}
    receipt_path.write_text(json.dumps(record, indent=2) + "\n")
    partial_receipt.unlink(missing_ok=True)


def _check_saved_archive(url: str, archive: Path, sha256: str | None, receipt_path: Path) -> None:
    if not receipt_path.is_file():
        raise ResourceError("Existing archive has no download receipt; preserve it for diagnosis")
    saved = json.loads(receipt_path.read_text())
    actual = file_sha256(archive)
    if saved.get("url") != url or actual != saved.get("sha256") or (sha256 and actual != sha256):
        raise ResourceError("Existing archive source/checksum mismatch; preserve it for diagnosis")


def _resume_request(
    url: str, part: Path, partial_receipt: Path, sha256: str | None
) -> tuple[urllib.request.Request, int]:
    """The request and the byte it starts at: 0 unless the partial file is of the same source."""
    offset = part.stat().st_size if part.exists() else 0
    previous = json.loads(partial_receipt.read_text()) if partial_receipt.is_file() else {}
    if previous.get("url") != url or (not sha256 and not previous.get("validator")):
        offset = 0
    headers = {"Range": f"bytes={offset}-"} if offset else {}
    if offset and previous.get("validator"):
        headers["If-Range"] = previous["validator"]
    return urllib.request.Request(url, headers=headers), offset


def _receive(response: HTTPResponse, url: str, part: Path, partial_receipt: Path, offset: int) -> None:
    """Write the response to the partial file, appending when the server honoured the range."""
    if urllib.parse.urlsplit(response.geturl()).scheme != "https":
        raise ResourceError("Download redirected away from HTTPS")
    append = offset > 0 and response.status == 206
    if append and not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
        raise ResourceError("Server returned an inconsistent resume range")
    validator = response.headers.get("ETag") or response.headers.get("Last-Modified")
    partial_receipt.write_text(json.dumps({"url": url, "validator": validator}))
    with part.open("ab" if append else "wb") as handle:
        shutil.copyfileobj(response, handle, length=1024 * 1024)
    expected = response.headers.get("Content-Length")
    received = part.stat().st_size - (offset if append else 0)
    if expected is not None and received != int(expected):
        raise ResourceError("Incomplete HTTP response; partial download retained")


def extract(archive: Path, destination: Path, archive_type: str, strip: int = 0) -> None:
    """Unpack regular files and directories only, below ``destination``, without ``strip`` leading parts."""
    destination.mkdir(parents=True, exist_ok=True)
    if archive_type == "none":
        shutil.copyfile(archive, destination / archive.name)
    elif archive_type == "tar.gz":
        _extract_tar(archive, destination, strip)
    elif archive_type == "zip":
        _extract_zip(archive, destination, strip)
    else:
        raise ResourceError(f"Unsupported archive type: {archive_type}")


def _extract_tar(archive: Path, destination: Path, strip: int) -> None:
    with tarfile.open(archive, "r:*") as tar:
        for member in tar:
            if member.name in (".", "./") and member.isdir():
                continue
            target = _member_target(member.name, destination, strip)
            if target is None:
                continue
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                target.parent.mkdir(parents=True, exist_ok=True)
                stream = tar.extractfile(member)
                if stream is None:
                    raise ResourceError("Archive file has no content stream")
                with stream, target.open("wb") as handle:
                    shutil.copyfileobj(stream, handle)
            else:
                raise ResourceError("Archive links and special files are not accepted")


def _extract_zip(archive: Path, destination: Path, strip: int) -> None:
    with zipfile.ZipFile(archive) as zip_file:
        for item in zip_file.infolist():
            target = _member_target(item.filename, destination, strip)
            if (item.external_attr >> 16) & 0o170000 == 0o120000:
                raise ResourceError("Archive symlinks are not accepted")
            if target is None:
                continue
            if item.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with zip_file.open(item) as source, target.open("wb") as handle:
                    shutil.copyfileobj(source, handle)


def _member_target(name: str, destination: Path, strip: int) -> Path | None:
    """Where an archive member goes; None when ``strip`` removes its whole path."""
    relative_path(name)
    parts = PurePosixPath(name).parts[strip:]
    return destination.joinpath(*parts) if parts else None
