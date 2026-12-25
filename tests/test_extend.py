"""`pipeline.py extend --from-run`: explicit, verified reuse of a finished run's products."""

import importlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "workflow/scripts"))
from control.config import ConfigError, load_context
from control.identity import (
    IdentityError,
    begin_attempt,
    file_hash,
    finish_attempt,
    identify_path,
)
from control.run_identity import scientific_identity
from control.modules import environment_path
from control.products import record_products, verify_import
from control.release import create_release
from control.reuse_extend import extend_run
from control.reuse_table import load_table
from control.status import build_report, host_name, render_text
from lib.states import write_status

# A catalog as viral_catalog writes it: the summary reads members by joint_id and sample_id, and since
# 2026-11-20 `check` and the dry run refuse a members table without those columns (CFG021).
CATALOG_FILES = {
    "representatives.fna": ">v1\nACGTACGT\n",
    "members.tsv": "joint_id\tsample_id\nv1\tS1\n",
    "clusters.tsv": "v1\tv1\n",
}


@pytest.fixture(scope="module")
def release(tmp_path_factory):
    return create_release(ROOT, tmp_path_factory.mktemp("releases"))


class World:
    """A project with a completed source run (viral_catalog) built with the real identity functions."""

    def __init__(self, tmp_path, release, state="succeeded", catalog_state="completed"):
        self.root = tmp_path
        self.release = release
        self.project = tmp_path / "project"
        self.project.mkdir()
        for name in ("S1", "S2"):
            (self.project / f"{name}.candidates.fna").write_text(f">{name}\nACGTACGTAC\n")
        (self.project / "samples.tsv").write_text(
            "sample\tviral_candidates\nS1\tS1.candidates.fna\nS2\tS2.candidates.fna\n"
        )
        (self.project / "db").mkdir()
        (self.project / "databases.yaml").write_text(
            yaml.safe_dump({"imgvr": {"path": "db", "version": "fixture"}})
        )
        self.old_config = self.write_config("old.yaml", "runs/old", {"viral_catalog": {"enabled": True}})
        self.run = self.project / "runs/old"
        self.build_source(state, catalog_state)

    def write_config(self, name, run, modules, inputs=None):
        config = {
            "schema_version": 1,
            "project": {"id": "fixture", "root": ".."},
            "assay": "metagenome",
            "samples": "samples.tsv",
            "run": {"directory": run},
            "databases": "../databases.yaml",
            "inputs": inputs or {},
            "modules": modules,
        }
        path = self.project / "configs" / name
        path.parent.mkdir(exist_ok=True)
        path.write_text(yaml.safe_dump(config))
        return path

    def identity(self, ctx):
        samples = {}
        for name, row in ctx.sample_rows.items():
            content = identify_path(row["viral_candidates"])["content_identity"]
            samples[name] = {"viral_candidates": {"content_identity": content}}
        return {
            "code": "fixture",
            "assay": "metagenome",
            "project_id": "fixture",
            "modules": {"viral_catalog": ctx.config["modules"]["viral_catalog"]},
            "samples": samples,
            "input_roles": {},
            "input_contents": [],
            "source_assets": [],
            "databases": {},
            "imports": [],
        }

    def build_source(self, state, catalog_state):
        ctx = load_context(self.old_config, ROOT)
        attempt = begin_attempt(self.run, self.identity(ctx), ctx.config, self.release)
        outputs = []
        for name, text in CATALOG_FILES.items():
            path = self.run / "results/viral_catalog" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
            outputs.append(path)
        status = self.run / "results/viral_catalog/status.json"
        write_status(status, catalog_state)
        record_products(ctx, outputs + [status])
        finish_attempt(self.run, attempt, state)

    def product(self, name="representatives.fna"):
        return self.run / "results/viral_catalog" / name

    def new_config(self, modules=None, inputs=None, name="new.yaml"):
        chosen = {
            "viral_catalog": {"enabled": True},
            "viral_annotation": {"enabled": True, "parameters": {"tools": {"imgvr": True}}},
        }
        return self.write_config(name, "runs/new", modules or chosen, inputs)

    def extend(self, requested=None, dry_run=False, config=None, output=None, run="runs/new", detail=False):
        output = output or self.project / "out/extended.yaml"
        config = config or self.new_config()
        return extend_run(ROOT, self.run, config, output, Path(run), requested, dry_run, detail)


@pytest.fixture
def world(tmp_path, release):
    return World(tmp_path, release)


def refusal(world_, code, requested=None, **kwargs):
    with pytest.raises((IdentityError, ConfigError)) as caught:
        world_.extend(requested, **kwargs)
    assert caught.value.code == code, str(caught.value)
    return str(caught.value)


def test_extend_binds_reused_catalog_and_disables_producer(world):
    lines = world.extend()
    out = world.project / "out/extended.yaml"
    ctx = load_context(out, ROOT)
    assert ctx.config["inputs"]["viral_catalog"] == str(world.product())
    assert not ctx.enabled("viral_catalog")
    assert ctx.enabled("viral_annotation")
    assert ctx.run == world.project / "runs/new"
    record = json.loads((world.project / "out/extended.reuse.json").read_text())
    entry = next(item for item in record["entries"] if item["product"] == "representatives")
    assert entry["sha256"] == identify_path(world.product())["content_identity"]
    assert record["source_run"] == str(world.run)
    assert record["source_release"] == json.loads((world.release / "release.json").read_text())["release_id"]
    assert ctx.config["reuse"]["source_run_identity"] == record["source_run_identity"]
    assert any("NEXT: python scripts/pipeline.py check --config" in line for line in lines)
    assert any("viral_catalog: results/viral_catalog/representatives.fna" in line for line in lines)


def test_inputs_and_originals_are_not_touched(world):
    config = world.new_config()
    before = config.read_text()
    world.extend(config=config)
    assert config.read_text() == before
    assert not (world.project / "runs/new").exists()
    assert (world.run / ".writer").exists() is False


def test_receipted_product_cannot_be_replaced_with_a_foreign_path(world):
    outside = world.project / "foreign.fna"
    outside.write_text(">v1\nTTTTTTTT\n")
    world.product().unlink()
    world.product().symlink_to(outside)
    message = refusal(world, "REU004", requested=["viral_catalog"])
    assert "outside its source run" in message
    assert not (world.project / "out/extended.yaml").exists()


def test_no_result_summary_means_only_the_catalog_is_bound(world):
    world.extend()
    record = json.loads((world.project / "out/extended.reuse.json").read_text())
    assert [item["product"] for item in record["entries"]] == ["representatives"]
    reasons = " ".join(item["reason"] for item in record["not_reused"])
    assert "no enabled consumer" in reasons


def test_result_summary_gets_membership_tables(world):
    modules = {"viral_catalog": {"enabled": True}, "result_summary": {"enabled": True}}
    world.extend(config=world.new_config(modules))
    ctx = load_context(world.project / "out/extended.yaml", ROOT)
    imports = ctx.module("result_summary")["imports"]
    assert imports["members"] == str(world.product("members.tsv"))
    assert imports["clusters"] == str(world.product("clusters.tsv"))


def test_dry_run_writes_nothing(world):
    lines = world.extend(dry_run=True)
    assert "Dry run: nothing was written." in lines
    assert not (world.project / "out").exists()


def test_dry_run_leads_with_what_is_kept_and_what_is_new(world):
    modules = {
        "viral_catalog": {"enabled": True},
        "viral_annotation": {"enabled": True, "parameters": {"tools": {"imgvr": True}}},
        "sample_summary": {"enabled": True},
    }
    config = world.new_config(modules)
    lines = world.extend(dry_run=True, config=config)
    assert len(lines) < 25
    kept, new = lines.index("Kept, not computed again (1):"), lines.index("New, not in the source run (2):")
    assert kept < new
    assert lines[kept + 1].split(None, 1) == [
        "viral_catalog",
        "same settings, inputs, databases and code as in the source run",
    ]
    assert {line.strip() for line in lines[new + 1 : new + 3]} == {"viral_annotation", "sample_summary"}
    assert (
        "  sample_summary uses viral_catalog only while it is switched on and will report it as not run."
        in lines
    )
    assert not any("sha256" in line for line in lines)
    assert "Files and every reason: add --detail." in lines
    detailed = world.extend(dry_run=True, config=config, detail=True)
    assert detailed[: len(lines) - 2] == lines[:-2]
    assert any("viral_catalog: results/viral_catalog/representatives.fna" in line for line in detailed)
    assert detailed[-1] == lines[-1] == "Dry run: nothing was written."


def test_new_run_identity_depends_on_product_and_source_run(world):
    world.extend()
    ctx = load_context(world.project / "out/extended.yaml", ROOT)
    ctx.catalog()
    identity = scientific_identity(ctx)
    expected = [
        {
            "content_identity": identify_path(world.product())["content_identity"],
            "run_identity": json.loads((world.run / "provenance/run.json").read_text())["identity"],
        }
    ]
    assert identity["imports"] == expected
    world.product().chmod(0o644)
    world.product().write_text(">v1\nTTTT\n")
    with pytest.raises(IdentityError) as caught:
        verify_import(world.product())
    assert caught.value.code == "IDN010"


def test_snakemake_dry_run_has_no_catalog_rules(world):
    snakemake = shutil.which("snakemake")
    if not snakemake:
        pytest.skip("Snakemake is not installed")
    world.extend()
    out = world.project / "out/extended.yaml"
    result = subprocess.run(
        [
            snakemake,
            "-s",
            str(ROOT / "workflow/Snakefile"),
            "--configfile",
            str(out),
            "--directory",
            str(world.project / "runs/new"),
            "--runtime-source-cache-path",
            str(world.root / "cache"),
            "--cores",
            "1",
            "--rerun-triggers",
            "mtime",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "wildcards: tool=imgvr" in result.stdout
    for forbidden in ("build_viral_catalog", "collect_viral_catalog", "split_viral_catalog"):
        assert forbidden not in result.stdout


def test_status_of_the_new_run_names_its_source(world):
    world.extend()
    ctx = load_context(world.project / "out/extended.yaml", ROOT)
    attempt = begin_attempt(ctx.run, {"method": "fixture"}, ctx.config, world.release)
    finish_attempt(ctx.run, attempt, "failed")
    report = build_report(ctx.run)
    assert report["reuse"]["source_run"] == str(world.run)
    assert report["reuse"]["entries"][0]["module"] == "viral_catalog"
    assert f"Reused inputs from run {world.run}" in render_text(report)


def test_live_writer_guard_is_refused(world):
    guard = world.run / ".writer"
    guard.mkdir()
    (guard / "owner.json").write_text(
        json.dumps({"attempt": "x", "pid": os.getpid(), "hostname": host_name(), "started": "now"})
    )
    refusal(world, "REU002")


def test_hash_mismatch_is_refused_when_requested_and_never_auto_reused(world):
    world.product().chmod(0o644)
    world.product().write_text(">v1\nCHANGED\n")
    assert "changed" in refusal(world, "REU004", ["viral_catalog"])
    refusal(world, "REU009")


def test_failed_module_is_refused(tmp_path, release):
    failed = World(tmp_path, release, state="failed", catalog_state="failed")
    refusal(failed, "REU003", ["viral_catalog"])


def test_source_without_receipt_is_refused(world):
    (world.run / "provenance/products.json").unlink()
    refusal(world, "REU003")


def test_unowned_directory_is_not_a_source(world, tmp_path):
    with pytest.raises(IdentityError) as caught:
        extend_run(ROOT, tmp_path, world.new_config(), world.project / "o.yaml", Path("runs/new"), None)
    assert caught.value.code == "REU003"


def test_existing_outputs_are_never_overwritten(world):
    world.extend()
    out = world.project / "out/extended.yaml"
    before = out.read_text()
    refusal(world, "REU006")
    assert out.read_text() == before
    other = world.project / "out/second.yaml"
    other.with_suffix(".reuse.json").write_text("{}")
    refusal(world, "REU006", output=other)


def test_outputs_and_new_run_stay_outside_the_source_run(world):
    refusal(world, "REU005", output=world.run / "extended.yaml")
    refusal(world, "REU005", run=str(world.run / "nested"))
    refusal(world, "REU005", run=str(world.run))


def test_unknown_and_unreusable_modules(world):
    assert "reusable modules" in refusal(world, "REU001", ["not_a_module"])
    refusal(world, "REU001", ["qc"])


def test_changed_parameter_is_not_reused(world):
    modules = {"viral_catalog": {"enabled": True, "parameters": {"ani_percent": 90}}}
    message = refusal(world, "REU007", ["viral_catalog"], config=world.new_config(modules))
    assert "parameters differ" in message
    refusal(world, "REU009", config=world.new_config(modules))


def test_changed_sample_input_is_not_reused(world):
    (world.project / "S1.candidates.fna").write_text(">S1\nTTTTTTTTTT\n")
    assert "content of viral_candidates differs" in refusal(world, "REU007", ["viral_catalog"])


def altered(tmp_path, release, files=None, edit=None):
    """A copy of the source release: ``edit(copy)`` changes its files, ``files`` sets manifest entries
    (``None`` removes one); edited files get their new hash in the manifest."""
    copy = tmp_path / "other-release"
    shutil.copytree(release, copy)
    for path in [copy, *copy.rglob("*")]:  # a frozen release is read-only; this copy is edited
        path.chmod(path.stat().st_mode | 0o200)
    before = {path: file_hash(path) for path in copy.rglob("*") if path.is_file()}
    if edit:
        edit(copy)
    record = json.loads((copy / "release.json").read_text())
    for path in copy.rglob("*"):
        relative = str(path.relative_to(copy))
        if path.is_file() and relative in record["files"] and before.get(path) != file_hash(path):
            record["files"][relative] = file_hash(path)
    for relative in list(record["files"]):
        if not (copy / relative).is_file() and relative not in (files or {}):
            del record["files"][relative]
    for relative, sha in (files or {}).items():
        if sha is None:
            record["files"].pop(relative, None)
        else:
            record["files"][relative] = sha
    (copy / "release.json").write_text(json.dumps(record))
    (tmp_path / "w").mkdir()
    return World(tmp_path / "w", copy)


CATALOG_RULES = "workflow/rules/catalog.smk"
BUILD = "modules/viral_catalog/scripts/build_catalog.py"


def rules_of(root):
    """The file holding viral_catalog's rules in ``root`` (before or after it moved)."""
    for relative in ("modules/viral_catalog/rules.smk", CATALOG_RULES):
        if (root / relative).is_file():
            return root / relative
    raise AssertionError("viral_catalog has no rule file")


def replace_in(path, old, new):
    text = path.read_text()
    assert old in text, (path, old)
    path.write_text(text.replace(old, new, 1))


def test_changed_rule_block_is_not_reused(tmp_path, release):
    guard = 'if CTX.enabled("viral_catalog"):\n'
    changed = altered(
        tmp_path, release, edit=lambda copy: replace_in(rules_of(copy), guard, guard + "    # edited\n")
    )
    assert "rules of viral_catalog differ" in refusal(changed, "REU007", ["viral_catalog"])


def test_a_change_to_another_modules_block_in_the_same_file_is_reused(tmp_path, release):
    # Rule files are compared block by block per module: a catalog_quality block in the file that holds
    # viral_catalog's rules in the source release is not viral_catalog's code.
    def edit(copy):
        path = rules_of(copy)
        path.write_text(
            path.read_text() + '\n\nif CTX.enabled("catalog_quality"):\n    EDITED_ELSEWHERE = True\n'
        )

    lines = altered(tmp_path, release, edit=edit).extend(["viral_catalog"])
    assert any("viral_catalog: results/viral_catalog/representatives.fna" in line for line in lines)


def test_changed_shared_rule_code_next_to_the_rules_is_not_reused(tmp_path, release):
    changed = altered(
        tmp_path,
        release,
        edit=lambda copy: replace_in(rules_of(copy), "import json\n", "import json\nimport zlib\n"),
    )
    assert "shared rule code next to the rules of viral_catalog differs" in refusal(
        changed, "REU007", ["viral_catalog"]
    )


def test_rules_that_moved_into_another_file_are_reused(tmp_path, release):
    # The source release had viral_catalog's block in a file it shared with other rules (as before a cut).
    def edit(copy):
        source = rules_of(copy)
        common = copy / "workflow/rules/common.smk"
        common.write_text(common.read_text() + "\n\n" + source.read_text())
        source.unlink()

    lines = altered(tmp_path, release, edit=edit).extend(["viral_catalog"])
    assert any("viral_catalog: results/viral_catalog/representatives.fna" in line for line in lines)


def test_code_that_only_moved_is_reused(tmp_path, release):
    # The source release had build_catalog.py elsewhere (a path gone here): same content, so unchanged.
    sha = file_hash(ROOT / BUILD)
    old_build = "workflow/scripts/catalogs/old_build.py"
    moved = altered(tmp_path, release, files={BUILD: None, old_build: sha})
    lines = moved.extend(["viral_catalog"])
    assert f"{old_build} -> {BUILD}" in "\n".join(lines)


def test_code_copied_to_a_path_that_still_exists_is_not_a_move(tmp_path, release):
    # split_fasta_balanced.py exists here, so build_catalog.py's content recorded under it is a change.
    sha = file_hash(ROOT / BUILD)
    other = "modules/viral_catalog/scripts/split_fasta_balanced.py"
    changed = altered(tmp_path, release, files={BUILD: None, other: sha})
    assert BUILD in refusal(changed, "REU007", ["viral_catalog"])


def test_changed_environment_pin_is_not_reused(tmp_path, release):
    # The pin file, not only the environment YAML, decides which packages a rule runs with.
    pin = "workflow/envs/catalog.linux-64.pin.txt"
    assert pin in json.loads((release / "release.json").read_text())["files"]
    changed = altered(tmp_path, release, files={pin: "0" * 64})
    assert pin in refusal(changed, "REU007", ["viral_catalog"])


def test_removed_environment_pin_is_not_reused(tmp_path, release):
    pin = "workflow/envs/catalog.osx-arm64.pin.txt"  # a pin the new release lacks
    changed = altered(tmp_path, release, files={pin: "0" * 64})
    assert "catalog.osx-arm64.pin.txt" in refusal(changed, "REU007", ["viral_catalog"])


def test_changed_imported_helper_is_not_reused(tmp_path, release):
    # build_catalog.py imports catalogs/common.py: a change there changes the catalog too.
    helper = "workflow/scripts/catalogs/common.py"
    assert helper in json.loads((release / "release.json").read_text())["files"]
    changed = altered(tmp_path, release, files={helper: "0" * 64})
    assert helper in refusal(changed, "REU007", ["viral_catalog"])


def test_tool_environments_and_databases_of_viral_detection_are_compared():
    equiv = importlib.import_module("control.reuse_equiv")
    files, databases, _ = equiv.code_files(ROOT, ["viral_detection"])
    for env in ("dvf", "vibrant", "virsorter2"):
        environment = environment_path(ROOT, env).relative_to(ROOT)
        assert environment.as_posix() in files
        assert environment.with_name(f"{env}.linux-64.pin.txt").as_posix() in files
    assert {"dvf_models", "vibrant", "vibrant_models", "virsorter2"} <= databases
    source = SimpleNamespace(
        scientific={"databases": {"dvf_models": {"version": "a", "content_identity": "x"}}}
    )
    ctx = SimpleNamespace(databases={"dvf_models": {"path": "/nonexistent", "version": "b"}})
    assert equiv.database_reasons(source, ctx, databases) == [
        "database dvf_models: version differs from the source run"
    ]


def test_unresolved_database_names_compare_every_recorded_database():
    equiv = importlib.import_module("control.reuse_equiv")
    _, databases, _ = equiv.code_files(ROOT, ["functional_annotation"])
    assert equiv.ANY_DATABASE in databases
    recorded = {"custom_panel": {"version": "1", "content_identity": "x"}}
    source = SimpleNamespace(scientific={"databases": recorded})
    ctx = SimpleNamespace(databases={})
    assert equiv.database_reasons(source, ctx, databases) == [
        "database custom_panel is not configured in the new run"
    ]


def test_missing_source_release_is_not_reused(tmp_path, release):
    gone = tmp_path / "gone"
    gone.mkdir()
    (tmp_path / "w").mkdir()
    missing = World(tmp_path / "w", gone)
    shutil.rmtree(gone)
    assert "release is not available" in refusal(missing, "REU007", ["viral_catalog"])


def test_consumer_naming_another_file_is_a_conflict(world):
    other = world.project / "other.fna"
    other.write_text(">x\nAC\n")
    config = world.new_config(inputs={"viral_catalog": "other.fna"})
    message = refusal(world, "REU008", ["viral_catalog"], config=config)
    assert "inputs.viral_catalog" in message


def test_cli_prints_summary_and_coded_error(world, capsys):
    spec = importlib.util.spec_from_file_location("pipeline_extend", ROOT / "scripts/pipeline.py")
    pipeline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pipeline)
    command = [
        "extend",
        "--from-run",
        str(world.run),
        "--config",
        str(world.new_config()),
        "--output",
        str(world.project / "out/cli.yaml"),
        "--run",
        "runs/new",
    ]
    assert pipeline.main(command + ["--dry-run"]) == 0
    assert "Dry run" in capsys.readouterr().out
    assert pipeline.main(command) == 0
    assert "NEXT: python scripts/pipeline.py check" in capsys.readouterr().out
    assert pipeline.main(command) == 2
    lines = capsys.readouterr().err.splitlines()
    assert lines[0].startswith("ERROR [REU006]")
    assert lines[2] == "DOCS: docs/usage/errors.md#reu006"


def test_binding_table_matches_the_code_base():
    table = load_table(ROOT)
    entries = importlib.import_module("control.reuse_equiv").module_entries(str(ROOT))
    for name, entry in table.items():
        rules = " ".join((ROOT / path).read_text() for path in entries[name].rules)
        # a file inside a directory output (iPHoP's native tables) is named by the module's script
        rules += " ".join(
            (ROOT / path if path.startswith("modules/") else ROOT / "workflow/scripts" / path).read_text()
            for path in entries[name].scripts
        )
        import inspect

        config = importlib.import_module("control.config")
        rules += Path(inspect.getsourcefile(config.abundance_file)).read_text()
        for product in entry.products:
            assert Path(product.path).name.replace("{sample}", "") in rules or product.id in rules
            for bind in product.binds:
                if bind.kind != "module_param":
                    continue
                template = yaml.safe_load((ROOT / "modules" / bind.module / "config.yaml").read_text())
                node = template
                for part in bind.path:
                    assert part in node, f"{bind.module} has no parameter {bind.path}"
                    node = node[part]


def test_extended_config_satisfies_the_published_schema(world):
    import jsonschema
    import yaml

    world.extend()
    config = yaml.safe_load((world.project / "out/extended.yaml").read_text())
    schema = yaml.safe_load((ROOT / "workflow/schemas/config.schema.yaml").read_text())
    jsonschema.validate(config, schema)
