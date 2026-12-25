"""Tests for passive, versioned table and bundle contracts."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from test_verify_contracts import finished_run, verify
from control.products import record_products
from lib.contracts import cell, schema_registry, validate_product
from lib.states import PUBLIC

SCHEMAS = schema_registry(Path(__file__).resolve().parents[1] / "schemas")
SHA = "a" * 64
SEQUENCE_HEADER = "sequence_id\tparent_id\tregion_start\tregion_end\tsequence_sha256\n"
MATRICES = ("counts", "tpm", "rpkm", "mean_depth")


@pytest.mark.parametrize(
    ("kind", "value", "expected"),
    [("number", "90", 90.0), ("number", "1e-5", 1e-5), ("number", ".5", 0.5), ("integer", "90", 90)],
)
def test_contract_cells_read_plain_decimal_text(kind, value, expected):
    assert cell(value, {"type": kind}, "t.tsv", "col", text=True) == expected


@pytest.mark.parametrize("kind", ["number", "integer"])
@pytest.mark.parametrize("value", ["1_000", " 90 ", "90 ", " 90", "nan", "inf", "1e999", "1,5", "0x10"])
def test_contract_cells_reject_underscores_spaces_and_non_finite_words(kind, value):
    with pytest.raises(ValueError, match="invalid"):
        cell(value, {"type": kind}, "t.tsv", "col", text=True)


def text(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def record(path, value):
    return text(path, json.dumps(value))


def contract(path, kind, **kwargs):
    return validate_product(path, SCHEMAS[kind], **kwargs)


def catalog_fixture(tmp_path):
    sequences = text(tmp_path / "sequences.tsv", SEQUENCE_HEADER + f"x\t\t\t\t{SHA}\ny\t\t\t\t{SHA}\n")
    sequence_rows = contract(sequences, "sequence_identity@1")
    text(tmp_path / "representatives.tsv", "votu\tsequence_id\nv1\tx\nv2\ty\n")
    text(tmp_path / "members.tsv", "votu\tsequence_id\tsample_id\nv1\tx\tS1\nv2\ty\t\n")
    text(tmp_path / "clusters.tsv", "votu\tmember_count\nv1\t1\nv2\t1\n")
    sequence_file = text(tmp_path / "catalog.fna", ">v1\nACGT\n>v2\nAAAA\n")
    roles = {key: f"{key}.tsv" for key in ("representatives", "members", "clusters")}
    roles["sequence_file"] = sequence_file.name
    bundle = record(
        tmp_path / "catalog.json",
        {
            "metadata": {"catalog_sha256": hashlib.sha256(sequence_file.read_bytes()).hexdigest()},
            "files": roles,
        },
    )
    return contract(bundle, "votu_catalog@1", references={"sequence_identity@1": sequence_rows})


def test_unsupported_field_type_is_reported_with_its_place():
    with pytest.raises(ValueError, match=r"table.tsv: row 2: unsupported field type \['string'\]"):
        cell("x", {"name": "field", "type": ["string"]}, Path("table.tsv"), "row 2", text=True)


def test_discover_all_product_kinds_and_use_public_states():
    names = {
        "sequence_identity",
        "votu_catalog",
        "abundance_set",
        "votu_features",
        "gene_annotations",
        "proteins",
        "host_links",
        "sample_features",
        "mag_set",
        "mag_features",
        "status",
    }
    assert set(SCHEMAS) == {name + "@1" for name in names}
    status = {field["name"]: field for field in SCHEMAS["status@1"]["fields"]}
    assert set(status["state"]["enum"]) == PUBLIC


@pytest.mark.parametrize(
    ("second", "message"),
    [
        (f"x\t\t\t\t{SHA}", "duplicate value"),
        (f"r\tx\t0\t5\t{SHA}", "below"),
        (f"r\tx\t5\t1\t{SHA}", "must be at or before"),
        (f"r\tx\t5\t\t{SHA}", "must be present together"),
        (f"r\tmissing\t1\t8\t{SHA}", "missing foreign key"),
        ("r\t\t\t\tnot-a-checksum", "declared pattern"),
    ],
)
def test_sequence_identity_rejects_bad_keys_coordinates_or_digest(tmp_path, second, message):
    path = text(tmp_path / "sequences.tsv", SEQUENCE_HEADER + f"x\t\t\t\t{SHA}\n{second}\n")
    with pytest.raises(ValueError, match=message):
        contract(path, "sequence_identity@1")


def test_dynamic_columns_require_declared_types_and_the_bound_catalog(tmp_path):
    catalog = catalog_fixture(tmp_path)
    path = text(tmp_path / "features.tsv", "votu\tcount\nv1\t1\n")
    columns = [{"name": "count", "type": "integer", "unit": "count", "nullable": False}]
    with pytest.raises(ValueError, match="missing bound product"):
        contract(path, "votu_features@1", columns=columns)
    rows = contract(path, "votu_features@1", columns=columns, references={"votu_catalog@1": catalog})
    assert rows == {"": [{"votu": "v1", "count": 1}]}
    path.write_text("votu\tcount\nv1\t1.5\n")
    with pytest.raises(ValueError, match="invalid integer"):
        contract(path, "votu_features@1", columns=columns, references={"votu_catalog@1": catalog})


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("hash", "digest differs"),
        ("axis", "matrix axis"),
        ("row_order", "row axis"),
        ("negative", "below"),
        ("alias", "distinct files"),
        ("foreign", "missing foreign key"),
    ],
)
def test_abundance_bundle_rejects_corrupted_roles(tmp_path, change, message):
    catalog = catalog_fixture(tmp_path)
    root = tmp_path / "bundle"
    files, hashes = {}, {}
    for role in MATRICES:
        body = "vOTU\tS1\tS2\nv1\t0\t1\nv2\t1\t0\n"
        if role == "tpm":
            body = {
                "axis": body.replace("S1\tS2", "S2\tS1"),
                "row_order": "vOTU\tS1\tS2\nv2\t1\t0\nv1\t0\t1\n",
                "negative": body.replace("v1\t0", "v1\t-1"),
            }.get(change, body)
        if change == "foreign":
            body = body.replace("v2", "absent")
        path = text(root / f"{role}.tsv", body)
        files[role] = path.name
        hashes[role] = hashlib.sha256(path.read_bytes()).hexdigest()
    if change == "hash":
        hashes["tpm"] = SHA
    if change == "alias":
        files["tpm"] = files["counts"]
    bundle = record(
        root / "manifest.json",
        {
            "metadata": {"policy": "explicit", "sample_ids": ["S1", "S2"], "file_sha256": hashes},
            "files": files,
        },
    )
    with pytest.raises(ValueError, match=message):
        contract(bundle, "abundance_set@1", references={"votu_catalog@1": catalog})


def test_run_cli_checks_typed_products_in_addition_to_legacy_results(tmp_path):
    run = finished_run(tmp_path).run
    path = run / "results/typed/status.json"
    record(path, {"output_schema_version": 1, "state": "completed", "origin": "this_run"})
    record(
        run / "provenance/contracts.json",
        {
            "schema_version": 1,
            "products": {
                "typed_status": {"type": "status@1", "path": "results/typed/status.json"},
            },
        },
    )
    output = verify.build_report(run)
    assert output["summary"]["fail"] == 0 and output["checks"][-1]["contract"] == "typed_products"
    assert output["checks"][-1]["result"] == "pass"
    record(path, {"output_schema_version": 1, "state": "completed", "origin": "guessed"})
    output = verify.build_report(run)
    assert output["checks"][-1]["result"] == "fail"
    assert "outside the declared vocabulary" in output["checks"][-1]["failures"][0]["reason"]


def test_header_only_features_still_require_a_bound_catalog(tmp_path):
    path = text(tmp_path / "features.tsv", "votu\n")
    with pytest.raises(ValueError, match="missing bound product"):
        contract(path, "votu_features@1")
    catalog = catalog_fixture(tmp_path)
    assert contract(path, "votu_features@1", references={"votu_catalog@1": catalog}) == {"": []}
    text(path, "votu\tundeclared\nv1\t1\n")
    with pytest.raises(ValueError, match="every producer column must be declared"):
        contract(path, "votu_features@1", references={"votu_catalog@1": catalog})


def test_catalog_binds_its_sequence_file_digest(tmp_path):
    catalog_fixture(tmp_path)
    path = tmp_path / "catalog.json"
    altered = json.loads(path.read_text())
    altered["metadata"]["catalog_sha256"] = SHA
    record(path, altered)
    with pytest.raises(ValueError, match="bound file digest differs"):
        contract(path, "votu_catalog@1")


def test_typed_receipts_require_completed_products_or_import_digests(tmp_path):
    run = finished_run(tmp_path).run
    files = sorted(path for path in (run / "results").rglob("*") if path.is_file())
    record_products(SimpleNamespace(run=run), files)
    relative = "results/typed/status.json"
    path = record(run / relative, {"output_schema_version": 1, "state": "completed", "origin": "this_run"})
    entry = {"type": "status@1", "path": relative}
    manifest = run / "provenance/contracts.json"
    record(manifest, {"schema_version": 1, "products": {"typed_status": entry}})
    first = verify.build_report(run, require_product_receipts=True)
    file_check = next(item for item in first["checks"] if item["check"] == "product_receipts")
    assert file_check["result"] == "fail"
    assert any(relative in failure["file"] for failure in file_check["failures"])
    record_products(SimpleNamespace(run=run), [path])
    assert verify.build_report(run, require_product_receipts=True)["summary"]["fail"] == 0
    relative = "imports/status.json"
    path = record(run / relative, {"output_schema_version": 1, "state": "completed", "origin": "imported"})
    entry["origin"] = "imported"
    entry["path"] = relative
    record(manifest, {"schema_version": 1, "products": {"typed_status": entry}})
    assert verify.build_report(run, require_product_receipts=True)["checks"][-1]["result"] == "fail"
    entry["digests"] = {relative: hashlib.sha256(path.read_bytes()).hexdigest()}
    record(manifest, {"schema_version": 1, "products": {"typed_status": entry}})
    assert verify.build_report(run, require_product_receipts=True)["summary"]["fail"] == 0


def test_count_matrix_accepts_native_integral_decimal_not_fraction(tmp_path):
    from lib.contracts import read_table

    spec = SCHEMAS["abundance_set@1"]["members"]["counts"]
    path = text(tmp_path / "counts.tsv", "vOTU\tS1\nv1\t3.000000\n")
    assert read_table(path, spec)[0]["S1"] == 3
    text(path, "vOTU\tS1\nv1\t3.500000\n")
    with pytest.raises(ValueError, match="integral"):
        read_table(path, spec)
