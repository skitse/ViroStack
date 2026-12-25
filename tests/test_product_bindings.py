"""Typed input selection and fallback rules independent of any workflow tool."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "workflow/scripts"))
from control.product_bindings import (  # noqa: E402
    Product,
    explicit_products,
    produced_products,
    select_product,
    validate_requirements,
)


def test_explicit_input_wins_and_roles_are_not_mixed(tmp_path):
    native, imported = "producer.measurements", "import.prior"
    stored, records = explicit_products(
        {
            "prior": {"type": "abundance_set@1", "files": {"manifest": "historic/set.json"}},
            "catalog": {"type": "votu_catalog@1", "files": {"manifest": "historic/catalog.json"}},
        },
        lambda value: str(tmp_path / value),
    )
    assert stored["prior"]["files"]["manifest"] == str(tmp_path / "historic/set.json")
    producer = Product(native, "abundance_set@1", "this_run", {"manifest": "new/set.json"})
    catalog = Product("producer.catalog", "votu_catalog@1", "this_run", {"manifest": "new/catalog.json"})
    assert select_product([catalog, *records], "votu_catalog@1").name == "import.catalog"
    # An imported abundance set does not silently replace a producer's: one source per run (CFG023).
    with pytest.raises(ValueError, match="More than one abundance set source") as caught:
        select_product([producer, *records], "abundance_set@1")
    assert caught.value.code == "CFG023"
    assert select_product([producer, *records], "abundance_set@1", name=imported).name == imported
    assert select_product([producer, *records], "abundance_set@1", name=native) == producer


def test_eligible_declared_providers_and_optional_dependencies(tmp_path):
    declarations = [
        {
            "name": "producer",
            "provides": {"availability": {"type": "status@1", "files": {"status": "state.json"}}},
        },
        {
            "name": "consumer",
            "requires": [
                {"optional": "sample_features@1"},
                {"one_of": ["status@1", "mag_set@1"]},
            ],
        },
    ]
    eligible = produced_products(
        declarations, lambda name: name == "producer", lambda name, file: str(tmp_path / name / file)
    )
    assert eligible == [
        Product(
            "producer.availability", "status@1", "this_run", {"status": str(tmp_path / "producer/state.json")}
        )
    ]
    validate_requirements(declarations, lambda _: True, eligible)
    with pytest.raises(ValueError, match="consumer needs one of"):
        validate_requirements(declarations, lambda _: True, [])


def test_ambiguous_providers_do_not_pick_arbitrarily():
    records = [
        Product(f"import.{name}", "status@1", "imported", {"status": f"{name}.json"})
        for name in ("one", "two")
    ]
    with pytest.raises(ValueError, match="More than one provider"):
        select_product(records, "status@1")
    assert select_product(records, "status@1", name="import.two") == records[1]


def test_multiple_roles_cannot_share_one_file():
    with pytest.raises(ValueError, match="distinct files"):
        explicit_products(
            {
                "duplicate": {"type": "abundance_set@1", "files": {"counts": "x", "tpm": "./x"}},
            },
            lambda path: str(Path(path)),
        )


def test_context_commits_typed_import_role_and_bytes(tmp_path):
    import json

    from control.config import load_context
    from control.run_identity import scientific_identity

    payload = {
        "schema_version": 1,
        "project": {"id": "fixture", "root": str(tmp_path)},
        "assay": "metagenome",
        "run": {"directory": "runs/test"},
        "inputs": {
            "products": {"prior": {"type": "status@1", "files": {"status": "first.json"}}},
        },
    }
    paths = [tmp_path / name for name in ("first.json", "same.json")]
    for path in paths:
        path.write_text('{"output_schema_version":1,"state":"completed","origin":"imported"}\n')
    config = tmp_path / "config.yaml"
    config.write_text(json.dumps(payload))
    ctx = load_context(config, ROOT)
    assert ctx.products("status@1") == (ctx.product("status@1"),)
    assert ctx.product("status@1").origin == "imported"
    assert paths[0] in ctx.input_paths
    first = scientific_identity(ctx)
    assert first["product_sources"]["import.prior"]["origin"] == "imported"
    assert first["product_sources"]["import.prior"]["files"]["status"] == {
        "content_identity": first["input_contents"][0]
    }
    assert first["input_roles"]["products"]["prior"]["files"]["status"] == {
        "content_identity": first["input_contents"][0]
    }
    payload["inputs"]["products"]["prior"]["files"]["status"] = "same.json"
    config.write_text(json.dumps(payload))
    assert scientific_identity(load_context(config, ROOT))["input_roles"] == first["input_roles"]
    paths[1].write_text('{"output_schema_version":1,"state":"no_hits","origin":"imported"}\n')
    assert scientific_identity(load_context(config, ROOT))["input_roles"] != first["input_roles"]


def test_incomplete_sets_get_kind_specific_errors():
    from control.product_bindings import BindingError

    for kind, file_role, code in (
        ("abundance_set@1", "tpm", "CFG022"),
        ("votu_catalog@1", "members", "CFG021"),
    ):
        with pytest.raises(BindingError) as failure:
            explicit_products({"partial": {"type": kind, "files": {file_role: "one.tsv"}}}, str)
        assert failure.value.code == code


def test_historical_module_order_survives_missing_manifests(tmp_path):
    from control.modules import builtin_names

    config = tmp_path / "config"
    config.mkdir()
    (config / "stages.yaml").write_text("stages:\n  later: [second]\n  earlier: [first]\n")
    (config / "config.yaml").write_text("modules:\n  first: {}\n  second: {}\n")
    assert builtin_names(tmp_path) == ("first", "second")


def test_explicit_manifest_order_preserves_presentation(tmp_path):
    from control.modules import builtin_names

    config = tmp_path / "config"
    config.mkdir()
    (config / "stages.yaml").write_text("stages:\n  stage: [second, first]\n")
    for rank, name in enumerate(("first", "second"), 1):
        folder = tmp_path / "modules" / name
        folder.mkdir(parents=True)
        (folder / "module.yaml").write_text(f"name: {name}\norder: {rank}\n")
    assert builtin_names(tmp_path) == ("first", "second")


def test_strategy_availability_and_preference_are_declared():
    definition = {"type": "abundance_set@1", "files": {"manifest": "axis.json"}}
    declarations = [
        {
            "name": "producer",
            "provides": {
                "default": {**definition, "preferred": True},
                "off": {**definition, "when": {"setting": "flags.off", "equals": True}},
                "available": {**definition, "when": {"setting": "enabled_strategies", "contains": "other"}},
            },
        }
    ]
    items = produced_products(
        declarations,
        lambda _: True,
        lambda name, path: f"{name}/{path}",
        settings=lambda _: {"flags": {"off": False}, "enabled_strategies": ["other"]},
    )
    assert [item.name for item in items] == ["producer.default", "producer.available"]
    assert select_product(items, "abundance_set@1").name == "producer.default"
    assert select_product(items, "abundance_set@1", name="producer.available").name == "producer.available"


def test_native_table_may_declare_a_companion_status():
    descriptors = [
        {
            "name": "producer",
            "provides": {
                "links": {"type": "host_links@1", "files": {"table": "links.tsv", "status": "state.json"}},
            },
        },
    ]
    rows = produced_products(descriptors, lambda _: True, lambda name, file: f"{name}/{file}")
    assert rows[0].files == {"table": "producer/links.tsv", "status": "producer/state.json"}
