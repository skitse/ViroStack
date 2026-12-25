"""Publish per-sample categorical counts with their original label order."""

from __future__ import annotations

import json
import tempfile
from collections.abc import Collection, Iterable
from pathlib import Path

from lib.content_hash import file_sha256
from lib.contracts import schema_registry, validate_product
from lib.states import COMPLETED, write_status
from lib.tables import write_tsv

FEATURES = [
    {
        "name": "counts",
        "type": "string",
        "unit": "json",
        "description": "Ordered JSON array of label and count pairs.",
        "nullable": False,
    },
    {"name": "state", "type": "string", "unit": "state", "nullable": False},
]


def publish_counts(
    samples: Collection[str],
    rows: Iterable[dict],
    outdir: Path,
    *,
    label: str,
    count: str,
    inputs: Iterable[Path],
) -> None:
    grouped = {sample: [] for sample in samples}
    if len(grouped) != len(samples):
        raise ValueError("Sample IDs must be distinct")
    for row in rows:
        grouped[row["sample"]].append(row)
    features = []
    for sample, source in grouped.items():
        states = {row["state"] for row in source}
        if len(states) != 1:
            raise ValueError(f"{sample}: category counts must share one state")
        features.append(
            {
                "sample_id": sample,
                "counts": json.dumps([[row[label], row[count]] for row in source], separators=(",", ":")),
                "state": states.pop(),
            }
        )

    table, status = (outdir / name for name in ("sample_features.tsv", "sample_features.status.json"))
    protected = {path.resolve() for path in inputs}
    if any(path.is_dir() or path.resolve() in protected for path in (table, status)):
        raise ValueError("Sample feature outputs must be separate from inputs")
    schema = schema_registry(Path(__file__).resolve().parents[3] / "schemas")["sample_features@1"]
    outdir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".sample-counts-", dir=outdir) as temp:
        staged_table, staged_status = (Path(temp) / path.name for path in (table, status))
        write_tsv(staged_table, features, ["sample_id", *(field["name"] for field in FEATURES)])
        validate_product(staged_table, schema, columns=FEATURES)
        write_status(
            staged_status,
            COMPLETED,
            origin="this_run",
            sample_ids=samples,
            columns=FEATURES,
            table_sha256=file_sha256(staged_table),
        )
        staged_table.replace(table)
        staged_status.replace(status)
