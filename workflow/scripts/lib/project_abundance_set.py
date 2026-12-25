"""Project one bound abundance set as a long table."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "workflow/scripts"))
from lib.abundance_table import (  # noqa: E402
    ABUNDANCE_FIELDS,
    retained_abundance_rows,
    write_abundance_table,
    write_long_abundance,
)
from lib.catalog_input import verified_catalog  # noqa: E402
from lib.fasta import read_fasta  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", required=True)
    parser.add_argument("--catalog-manifest")
    parser.add_argument("--binding", required=True, type=json.loads)
    parser.add_argument("--metadata")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    catalog = verified_catalog(args.catalog, manifest=args.catalog_manifest)
    ids = []
    for identifier, sequence in read_fasta(catalog):
        if not sequence:
            raise ValueError(f"{catalog}: empty sequence for representative {identifier!r}")
        ids.append(identifier)
    files = args.binding["files"]
    if not files:
        write_long_abundance(args.output, ABUNDANCE_FIELDS, (), protected=(catalog, args.metadata))
        return
    if "manifest" not in files:
        bundle, fields, rows = retained_abundance_rows(
            args.binding, ids, Path(args.output).parent, args.metadata
        )
        protected = [
            catalog,
            args.metadata,
            *bundle.paths.values(),
            args.binding.get("status"),
            *args.binding.get("markers", {}).values(),
        ]
        write_long_abundance(args.output, fields, rows, protected=protected)
        return
    write_abundance_table(
        files["manifest"],
        ids,
        args.output,
        metadata=args.metadata,
        origin=args.binding["origin"],
        bound_files=files,
    )


if __name__ == "__main__":
    main()
