"""Project one already selected abundance set to the legacy long table."""

from __future__ import annotations

import csv
import hashlib
import io
import sys
import tempfile
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "workflow/scripts"))

from lib.abundance_bundle import (  # noqa: E402
    check_external_abundance_origins,
    legacy_policy_label,
    read_abundance_bundle,
    read_direct_abundance_bundle,
)
from lib.content_hash import file_sha256  # noqa: E402
from lib.contracts import inside, read_json, schema_registry, validate_product  # noqa: E402
from lib.tables import read_legacy_tsv, read_tsv  # noqa: E402

ABUNDANCE_FIELDS = ("sample_id", "sample", "votu", "count", "tpm", "rpkm", "mean_depth")
METRICS = {"count": "counts", "tpm": "tpm", "rpkm": "rpkm", "mean_depth": "mean_depth"}


@dataclass(frozen=True)
class AbundanceSources:
    origin: str
    policy: str
    paths: dict[str, Path]
    sample_ids: tuple[str, ...]
    file_sha256: dict[str, str]
    manifest_sha256: str

    @property
    def legacy_policy(self) -> str:
        # The compatibility status historically called an imported matrix set explicit.
        return "explicit" if self.origin == "imported" else legacy_policy_label(self.policy)


def _checked_sources(
    manifest: Path, expected: set[str], origin: str, bound_files: dict[str, str] | None
) -> AbundanceSources:
    if origin not in {"imported", "this_run"}:
        raise ValueError("Abundance origin must be imported or this_run")
    digest = file_sha256(manifest)
    schema = schema_registry(REPO / "schemas")["abundance_set@1"]
    references = {"votu_catalog@1": {"representatives": [{"votu": votu} for votu in expected]}}
    checked = validate_product(manifest, schema, references=references)
    if {row["vOTU"] for row in checked["counts"]} != expected:
        raise ValueError("Abundance matrix/catalog ID mismatch")
    document = read_json(manifest)
    if file_sha256(manifest) != digest:
        raise ValueError("Abundance manifest changed while it was being checked")
    paths = {role: inside(manifest.parent, path) for role, path in document["files"].items()}
    declared = {"manifest": manifest, **paths}
    for role, path in (bound_files or {}).items():
        if role not in declared or Path(path).resolve() != declared[role]:
            raise ValueError(f"Abundance role {role!r} disagrees with the selected manifest (CFG022)")
    if origin == "this_run":
        if len({path.parent for path in paths.values()}) != 1:
            raise ValueError("Abundance matrices are not one set: expected one policy folder (CFG022)")
    else:
        check_external_abundance_origins(paths)
    metadata = document["metadata"]
    return AbundanceSources(
        origin,
        metadata["policy"],
        paths,
        tuple(metadata["sample_ids"]),
        dict(metadata["file_sha256"]),
        digest,
    )


def _raw_matrix(path: Path, digest: str) -> dict[str, dict[str, str]]:
    """Reuse the validated matrix's exact text tokens rather than formatting its parsed floats."""
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"{path}: abundance matrix changed after validation")
    with io.StringIO(data.decode("utf-8"), newline="") as handle:
        return {row["vOTU"]: row for row in csv.DictReader(handle, delimiter="\t")}


def _sample_metadata(
    path: str | Path | None,
    sample_ids: Iterable[str],
    reader: Callable[[str | Path], tuple[Sequence[str], list[dict]]] = read_tsv,
) -> tuple[Sequence[str], dict[str, dict]]:
    if path is None:
        return (), {}
    fields, rows = reader(path)
    by_sample = {}
    for row in rows:
        sample = row.get("sample") or row.get("sample_id")
        if not sample or sample in by_sample:
            raise ValueError("Missing or duplicate sample metadata ID")
        by_sample[sample] = row
    if not set(sample_ids) <= by_sample.keys():
        raise ValueError("Abundance sample missing from metadata")
    return fields, by_sample


def _abundance_rows(
    expected: set[str], samples: Sequence[str], matrices: dict, metadata: dict[str, dict]
) -> Iterator[dict]:
    for votu in sorted(expected):
        for sample in samples:
            row = dict(metadata.get(sample, {}))
            row.update(sample_id=sample, sample=sample, votu=votu)
            row.update({column: matrices[role][votu][sample] for column, role in METRICS.items()})
            yield row


def abundance_rows(
    manifest: str | Path,
    catalog_ids: Iterable[str],
    *,
    metadata: str | Path | None = None,
    origin: str,
    bound_files: dict[str, str] | None = None,
) -> tuple[AbundanceSources, tuple[str, ...], Iterator[dict]]:
    """Read one complete set and retain the exact published cells and axis order."""
    manifest = Path(manifest).resolve()
    ids = tuple(catalog_ids)
    expected = set(ids)
    if len(ids) != len(expected) or any(not isinstance(votu, str) or not votu for votu in ids):
        raise ValueError("Catalog identifiers must be distinct nonempty strings")
    sources = _checked_sources(manifest, expected, origin, bound_files)
    fields, samples = _sample_metadata(metadata, sources.sample_ids)
    columns = ABUNDANCE_FIELDS
    if expected and sources.sample_ids:
        columns = tuple(dict.fromkeys((*columns, *fields)))
    matrices = {role: _raw_matrix(path, sources.file_sha256[role]) for role, path in sources.paths.items()}
    if file_sha256(manifest) != sources.manifest_sha256:
        raise ValueError("Abundance manifest changed while reading its matrices")
    return sources, columns, _abundance_rows(expected, sources.sample_ids, matrices, samples)


def retained_abundance_rows(
    binding: dict,
    catalog_ids: Iterable[str],
    outdir: str | Path,
    metadata: str | Path | None = None,
    *,
    direct: bool = False,
) -> tuple[Any, tuple[str, ...], Iterator[dict]]:
    """Apply the historical policy and matrix checks to a retained four-file selection."""
    expected = set(catalog_ids)
    if direct:
        bundle = read_direct_abundance_bundle(binding["files"], expected, outdir)
    else:
        bundle = read_abundance_bundle(
            binding["files"],
            expected,
            outdir,
            status_path=binding.get("status"),
            external_status_paths=binding.get("markers"),
        )
    fields, samples = _sample_metadata(metadata, bundle.sample_ids, reader=read_legacy_tsv)
    columns = tuple(dict.fromkeys((*ABUNDANCE_FIELDS, *fields))) if expected else ABUNDANCE_FIELDS
    rows = _abundance_rows(expected, bundle.sample_ids, bundle.matrices, samples)
    return bundle, columns, rows


def write_long_abundance(
    path: str | Path,
    fields: Sequence[str],
    rows: Iterable[dict],
    *,
    protected: Iterable[str | Path | None] = (),
    check_current: Callable[[], None] | None = None,
) -> None:
    """Publish the historical TSV representation atomically."""
    output = Path(path)
    if output.resolve() in {Path(item).resolve() for item in protected if item} or output.is_dir():
        raise ValueError("Abundance table output must be a file separate from its inputs")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".long-abundance-", dir=output.parent) as temp:
        staged = Path(temp) / "abundance.tsv"
        with staged.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
            writer.writeheader()
            writer.writerows(rows)
        if check_current is not None:
            check_current()
        staged.replace(output)


def write_abundance_table(
    manifest: str | Path,
    catalog_ids: Iterable[str],
    output: str | Path,
    *,
    metadata: str | Path | None = None,
    origin: str,
    bound_files: dict[str, str] | None = None,
) -> AbundanceSources:
    """Validate a typed set, emit byte-compatible TSV, and return its exact source evidence."""
    manifest = Path(manifest).resolve()
    output = Path(output)
    sources, columns, rows = abundance_rows(
        manifest, catalog_ids, metadata=metadata, origin=origin, bound_files=bound_files
    )

    def check_manifest() -> None:
        if file_sha256(manifest) != sources.manifest_sha256:
            raise ValueError("Abundance manifest changed while writing its long table")

    inputs = {manifest, *sources.paths.values(), metadata}
    write_long_abundance(output, columns, rows, protected=inputs, check_current=check_manifest)
    return sources


def verify_abundance_table(path: str | Path, fields: Sequence[str], rows: Iterable[dict]) -> None:
    """Confirm the shared view has exactly the bytes the input binding implies."""
    checksum = hashlib.sha256()

    class DigestStream:
        def write(self, data: str) -> None:
            checksum.update(data.encode("utf-8"))

    writer = csv.DictWriter(DigestStream(), fieldnames=fields, delimiter="\t")
    writer.writeheader()
    writer.writerows(rows)
    if file_sha256(path) != checksum.hexdigest():
        raise ValueError(f"{path}: projected abundance differs from the selected matrices")
