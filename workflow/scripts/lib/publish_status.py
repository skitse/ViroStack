"""Publish a canonical status companion from a recorded product state."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.states import public_state, write_status  # noqa: E402


def publish_status(source: str | Path, target: str | Path, *, origin: str) -> None:
    """Preserve producer evidence while binding the companion to the original bytes."""
    source, target = Path(source), Path(target)
    if origin not in {"this_run", "imported"}:
        raise ValueError("Product origin must be this_run or imported")
    if source.resolve() == target.resolve():
        raise ValueError("Status companion must be separate from its producer record")
    raw = source.read_bytes()
    record = json.loads(raw)
    if not isinstance(record, dict) or not isinstance(state := record.get("state"), str):
        raise ValueError(f"{source}: missing or invalid producer state")
    canonical = public_state(state)
    evidence = {
        key: value
        for key, value in record.items()
        if key not in {"state", "origin", "output_schema_version", "source_state", "source_sha256"}
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".status-product-", dir=target.parent) as temporary:
        staged = Path(temporary) / "status.json"
        write_status(
            staged,
            canonical,
            origin=origin,
            source_state=state,
            source_sha256=hashlib.sha256(raw).hexdigest(),
            **evidence,
        )
        staged.replace(target)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--origin", choices=("this_run", "imported"), required=True)
    args = parser.parse_args(argv)
    publish_status(args.source, args.output, origin=args.origin)


if __name__ == "__main__":
    main()
