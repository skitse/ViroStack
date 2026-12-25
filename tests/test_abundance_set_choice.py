"""One run reads one abundance set: an import never silently replaces this run's own (audit V48, V30).

viral_diversity, functional_summary and amg_evidence bind the source CTX.abundance_source() resolves:
``inputs.abundance_set`` when set, else the only available one; an import beside viral_abundance
without that choice stops planning (CFG023).
"""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "workflow/scripts"))

from control.config import ConfigError, load_context  # noqa: E402
from control.run_identity import scientific_identity  # noqa: E402
from control.methods import paragraph  # noqa: E402
from control.product_bindings import Product, select_product  # noqa: E402

KIND = "abundance_set@1"
ROLES = ("counts", "tpm", "rpkm", "mean_depth")
NATIVE = "runs/a/results/viral_abundance"


def project(tmp_path, *, choice=None, policy=None, native=True, imported=("saved",), consumers=True):
    """viral_abundance (primary and strict) with typed imports; the consumers read abundance."""
    (tmp_path / "samples.tsv").write_text("sample\tread1\tread2\tcontigs\nS1\tr1.fq\tr2.fq\t\n")
    for name in ("r1.fq", "r2.fq"):
        (tmp_path / name).write_text("@r\nACGT\n+\nIIII\n")
    (tmp_path / "catalog.fna").write_text(">v1\nACGT\n")
    products = {}
    for name in imported:
        folder = tmp_path / name
        folder.mkdir(exist_ok=True)
        members = {}
        for role in ROLES:
            members[role] = folder / f"{role}.tsv"
            members[role].write_text("vOTU\tS1\nv1\t1\n")
        (folder / "set.json").write_text(
            json.dumps(
                {
                    "metadata": {
                        "policy": "strict",
                        "sample_ids": ["S1"],
                        "file_sha256": {
                            role: hashlib.sha256(path.read_bytes()).hexdigest()
                            for role, path in members.items()
                        },
                    },
                    "files": {role: path.name for role, path in members.items()},
                }
            )
        )
        products[name] = {"type": KIND, "files": {"manifest": f"{name}/set.json"}}
    inputs = {"viral_catalog": "catalog.fna"}
    if products:
        inputs["products"] = products
    if choice is not None:
        inputs["abundance_set"] = choice
    modules = {
        "viral_abundance": {"enabled": native, "parameters": {"coverm_policies": ["primary", "strict"]}},
        "viral_diversity": {"enabled": True, "parameters": {"policy": policy} if policy else {}},
    }
    if consumers:
        modules["amg_evidence"] = {"enabled": True}
        modules["functional_summary"] = {"enabled": True, "parameters": {"mge": {"enabled": True}}}
    config = {
        "schema_version": 1,
        "project": {"id": "fixture", "root": str(tmp_path)},
        "assay": "metagenome",
        "samples": "samples.tsv",
        "run": {"directory": "runs/a"},
        "inputs": inputs,
        "modules": modules,
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


def bindings(ctx):
    """(TPM, recorded policy) of each consumer, through the hooks its rules call."""
    settings = ctx.module("viral_diversity")
    policy = ctx.diversity_settings(settings)[0]
    diversity = ctx.diversity_abundance(settings, policy)
    return {
        "viral_diversity": (diversity[0], diversity[1]),
        "functional_summary": (ctx.functional_abundance_inputs()["tpm"], None),
        "amg_evidence": ctx.amg_abundance(),
    }


def relative(path, root):
    return Path(path).relative_to(root).as_posix()


def test_import_beside_viral_abundance_without_a_choice_stops_every_consumer(tmp_path):
    # The reviewed scenario: viral_diversity.policy strict and an imported set, nothing chosen.
    ctx = load_context(project(tmp_path, policy="strict"), ROOT)
    for consumer in (
        lambda: ctx.diversity_abundance(ctx.module("viral_diversity"), "strict"),
        ctx.functional_abundance_inputs,
        ctx.amg_abundance,
    ):
        with pytest.raises(ConfigError, match="inputs.abundance_set") as caught:
            consumer()
        assert caught.value.code == "CFG023"
    assert ctx.bound_products == {}


def test_check_names_the_error_code_and_how_to_choose(tmp_path):
    config = project(tmp_path, policy="strict", consumers=False)
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts/pipeline.py"), "check", "--config", str(config)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2, result.stdout + result.stderr
    assert "ERROR [CFG023]" in result.stderr
    assert "import.saved, viral_abundance" in result.stderr
    assert "NEXT:" in result.stderr and "`inputs.abundance_set`" in result.stderr


def test_choosing_the_import_binds_every_consumer_to_it(tmp_path):
    ctx = load_context(project(tmp_path, choice="import.saved"), ROOT)
    assert ctx.abundance_source()[0] == "import.saved"
    found = bindings(ctx)
    assert {relative(tpm, tmp_path) for tpm, _ in found.values()} == {"saved/tpm.tsv"}
    assert found["viral_diversity"][1] == found["amg_evidence"][1] == "explicit"
    assert set(ctx.bound_products) == {"import.saved"}
    assert ctx.config["inputs"]["abundance_set"] == "import.saved"
    assert scientific_identity(ctx)["abundance_set"] == "import.saved"


def test_choosing_viral_abundance_keeps_every_consumer_on_this_run(tmp_path):
    ctx = load_context(project(tmp_path, choice="viral_abundance", policy="strict"), ROOT)
    found = bindings(ctx)
    # viral_diversity.policy still picks its policy within this run's sets, as without an import.
    assert relative(found["viral_diversity"][0], tmp_path) == f"{NATIVE}/coverm_strict/votu_tpm.tsv"
    assert found["viral_diversity"][1] == "strict"
    for consumer in ("functional_summary", "amg_evidence"):
        assert relative(found[consumer][0], tmp_path) == f"{NATIVE}/coverm_primary/votu_tpm.tsv"
    assert found["amg_evidence"][1] == "primary"
    assert all(not name.startswith("import.") for name in ctx.bound_products)


@pytest.mark.parametrize(
    "choice,policy,message",
    [
        ("import.saved", "strict", "viral_diversity.policy strict selects a viral_abundance policy"),
        ("import.saved", "viral_abundance.strict", "not an abundance set of the source"),
        ("viral_abundance", "import.saved", "not an abundance set of the source"),
    ],
)
def test_a_module_naming_a_set_of_another_source_is_refused(tmp_path, choice, policy, message):
    ctx = load_context(project(tmp_path, choice=choice, policy=policy), ROOT)
    with pytest.raises(ConfigError, match=message) as caught:
        ctx.diversity_abundance(
            ctx.module("viral_diversity"), ctx.diversity_settings(ctx.module("viral_diversity"))[0]
        )
    assert caught.value.code == "CFG023"


@pytest.mark.parametrize(
    "choice,native,message",
    [
        ("import.absent", True, "supplies no abundance set"),
        ("viral_abundance", False, "supplies no abundance set"),
        ("viral_abundance.strict", True, "must name an imported abundance set"),
        ("other.saved", True, "must name an imported abundance set"),
    ],
)
def test_an_unusable_choice_is_refused_when_the_configuration_loads(tmp_path, choice, native, message):
    with pytest.raises(ConfigError, match=message) as caught:
        load_context(project(tmp_path, choice=choice, native=native), ROOT)
    assert caught.value.code == "CFG023"


def test_a_single_import_is_read_by_every_consumer(tmp_path):
    ctx = load_context(project(tmp_path, native=False), ROOT)
    found = bindings(ctx)
    assert {relative(tpm, tmp_path) for tpm, _ in found.values()} == {"saved/tpm.tsv"}
    assert found["amg_evidence"][1] == "explicit" and "inputs" in ctx.config
    assert "abundance_set" not in ctx.config["inputs"]


def test_two_imports_need_a_choice_and_then_bind_one(tmp_path):
    ambiguous = load_context(project(tmp_path, native=False, imported=("first", "second")), ROOT)
    with pytest.raises(ConfigError, match=r"\(import.first, import.second\)"):
        ambiguous.functional_abundance_inputs()
    chosen = load_context(
        project(tmp_path, native=False, imported=("first", "second"), choice="import.second"), ROOT
    )
    assert {relative(tpm, tmp_path) for tpm, _ in bindings(chosen).values()} == {"second/tpm.tsv"}


def test_this_run_alone_is_unchanged(tmp_path):
    ctx = load_context(project(tmp_path, imported=(), policy="strict"), ROOT)
    found = bindings(ctx)
    assert relative(found["viral_diversity"][0], tmp_path) == f"{NATIVE}/coverm_strict/votu_tpm.tsv"
    assert relative(found["amg_evidence"][0], tmp_path) == f"{NATIVE}/coverm_primary/votu_tpm.tsv"
    assert "abundance_set" not in ctx.config["inputs"]


def test_resolution_and_selection_without_a_context():
    from control.product_bindings import resolve_abundance_source

    native = [
        Product("viral_abundance.default", KIND, "this_run", {"manifest": "d.json"}, preferred=True),
        Product("viral_abundance.strict", KIND, "this_run", {"manifest": "s.json"}),
    ]
    saved = Product("import.saved", KIND, "imported", {"manifest": "saved.json"})
    assert resolve_abundance_source(native) == ("viral_abundance", tuple(native))
    assert resolve_abundance_source([saved]) == ("import.saved", (saved,))
    assert resolve_abundance_source([]) == (None, ())
    assert resolve_abundance_source([*native, saved], "import.saved") == ("import.saved", (saved,))
    with pytest.raises(ValueError, match="More than one abundance set source") as caught:
        select_product([*native, saved], KIND)
    assert caught.value.code == "CFG023"
    assert select_product(native, KIND).name == "viral_abundance.default"
    assert (
        select_product([*native, saved], KIND, name="viral_abundance.strict").name == "viral_abundance.strict"
    )


def test_methods_name_the_set_every_consumer_read():
    settings = {
        name: yaml.safe_load((ROOT / f"modules/{name}/config.yaml").read_text())
        for name in ("amg_evidence", "viral_diversity", "functional_summary")
    }
    settings["functional_summary"]["mge"]["enabled"] = True
    saved = {"saved": {"type": KIND, "files": {"manifest": "set.json"}}}
    native = {"viral_abundance": {"enabled": True, "parameters": {"default_policy": "primary"}}}
    chosen = {"inputs": {"products": saved, "abundance_set": "import.saved"}, "modules": native}
    own = {"inputs": {"products": saved, "abundance_set": "viral_abundance"}, "modules": native}
    for name, values in settings.items():
        assert "imported abundance set (import.saved)" in paragraph(name, values, {}, chosen)
        assert "imported abundance set" not in paragraph(name, values, {}, own)
        assert "viral_abundance (primary policy)" in paragraph(name, values, {}, own)


def test_the_published_schema_accepts_exactly_the_choices_the_controller_reads():
    import jsonschema

    schema = yaml.safe_load((ROOT / "workflow/schemas/config.schema.yaml").read_text())
    base = {
        "schema_version": 1,
        "project": {"id": "fixture", "root": "."},
        "assay": "metagenome",
        "run": {"directory": "runs/a"},
    }
    for choice in ("import.saved", "viral_abundance"):
        jsonschema.validate({**base, "inputs": {"abundance_set": choice}}, schema)
    for choice in ("viral_abundance.strict", "other.saved", "import.bad__name", 3):
        with pytest.raises(jsonschema.ValidationError):
            jsonschema.validate({**base, "inputs": {"abundance_set": choice}}, schema)
