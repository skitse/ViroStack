"""Project saved representative-table cells, retaining their lexical values and order."""

from __future__ import annotations

from collections.abc import Collection
from pathlib import Path

from lib.content_hash import file_sha256
from lib.feature_products import field_specs, retained_feature_fields
from lib.tables import read_tsv


def retain_projection(
    source: str | Path,
    fixed_fields: dict[str, dict],
    *,
    id_column: str,
    prefix: str = "",
    reserved: Collection[str] = (),
) -> tuple[dict[str, dict], dict[str, dict[str, str]], dict]:
    """Return typed fields, raw records and the order evidence for a saved projection."""
    source = Path(source)
    digest = file_sha256(source)
    header, rows = read_tsv(source, (id_column,))
    if file_sha256(source) != digest:
        raise ValueError(f"{source}: retained input changed while it was read")
    fixed_fields = field_specs(fixed_fields)
    aliases = {
        field["compatibility_name"]: name
        for name, field in fixed_fields.items()
        if "compatibility_name" in field
    }
    dynamic, selected, bindings = {}, {}, []
    for number, original in enumerate(header):
        if original == id_column:
            continue
        alias = original if original.startswith(prefix) else prefix + original
        field = None
        if alias not in reserved:
            field = aliases.get(alias)
            if field is None:
                field = f"retained_{number}"
                suffix = 1
                while field in fixed_fields or field in dynamic:
                    field = f"retained_{number}_{suffix}"
                    suffix += 1
                dynamic[field] = {"type": "string", "unit": "source_value", "compatibility_name": alias}
                aliases[alias] = field
            # Assignment leaves the first alias position unchanged, retaining the last
            # cell when two original names mapped to one historical column.
            selected[field] = original
        bindings.append({"source_column": original, "field": field, "compatibility_name": alias})

    records, observed = {}, {}
    for row in rows:
        identifier = row[id_column]
        if not identifier or identifier in records:
            raise ValueError(f"{source}: empty or duplicate representative ID {identifier!r}")
        records[identifier] = {field: row[original] for field, original in selected.items()}
        observed[identifier] = list(selected)
    evidence = {
        "retained_feature_columns": dynamic,
        "retained_source_columns": header,
        "retained_column_bindings": bindings,
        "retained_source_sha256": digest,
        "observed_fields": observed,
    }
    return retained_feature_fields(fixed_fields, evidence), records, evidence
