"""A frozen contributed module declares reusable outputs through normal extend and plan."""

import csv
import json
import os
import shutil
import subprocess
import sys

import pytest
import yaml

from planned_shell import execute
from test_local_module_release import ROOT, assert_ok, cli, external_module, freeze

PRODUCER = "reuse_example"
CONSUMER = "consume_example"


def module(root, name, defaults, source, declaration=None):
    path = root / name
    path.mkdir(parents=True)
    manifest = {
        "name": name,
        "stage": "quantify",
        "summary": "Read a synthetic input table.",
        "methods": "A synthetic test input was copied.",
        "evidence": {"level": "L2"},
    }
    if declaration:
        manifest.update(reuse=declaration, requires=["sample_assembly"])
    (path / "module.yaml").write_text(yaml.safe_dump(manifest))
    (path / "config.yaml").write_text(yaml.safe_dump(defaults))
    (path / "skill.md").write_text("A local reuse contract fixture.\n")
    (path / "rules.smk").write_text(
        f"""if CTX.enabled("{name}"):
    CTX.targets.append(CTX.result("{name}", "table.tsv"))

    rule {name}:
        input:
            {source},
        output:
            ensure(CTX.result("{name}", "table.tsv"), non_empty=True),
        log:
            CTX.log("{name}", "fixture.log"),
        benchmark:
            CTX.log("{name}", "fixture.benchmark.tsv"),
        conda:
            CTX.env("core-python")
        shell:
            "cp {{input:q}} {{output:q}} > {{log:q}} 2>&1"
"""
    )
    return path


def modules(tmp_path, output="results/reuse_example/table.tsv"):
    declaration = {
        "products": [
            {
                "id": "table",
                "path": output,
                "binds": [{"kind": "module_param", "module": CONSUMER, "path": ["source"]}],
            }
        ]
    }
    producer = module(tmp_path, PRODUCER, {}, 'CTX.input_product("sample_assembly", "S1")', declaration)
    consumer = module(
        tmp_path,
        CONSUMER,
        {"source": None},
        f'CTX.data_path(CTX.module("{CONSUMER}")["source"])',
    )
    return producer, consumer


def test_dynamic_contributed_input_requires_every_possible_type(tmp_path):
    producer, consumer = modules(tmp_path)
    rules = producer / "rules.smk"
    rules.write_text(
        rules.read_text().replace(
            'CTX.input_product("sample_assembly", "S1")', 'CTX.input_product(kind, "S1")'
        )
    )
    output = tmp_path / "release"
    result = cli(ROOT, "release", "--output", output, "--module-dir", producer, "--module-dir", consumer)
    assert result.returncode == 2 and "dynamic reusable typed inputs" in result.stderr
    assert not output.exists()


def finish_fixture(release, config, use_features=False):
    command = """
import shutil
import subprocess
import sys
from pathlib import Path

release, config = map(Path, sys.argv[1:3])
features = sys.argv[3] == 'True'
sys.path.insert(0, str(release / 'workflow/scripts'))
from control.config import load_context
from control.identity import begin_attempt, finish_attempt
from control.run_identity import scientific_identity
from control.products import record_products

ctx = load_context(config, release)
source = ctx.input_product('viral_catalog') if features else ctx.input_product('sample_assembly', 'S1')
attempt = begin_attempt(ctx.run, scientific_identity(ctx), ctx.config, release)
if features:
    table = Path(ctx.result('catalog_stats', 'composition.tsv'))
    status = Path(ctx.result('catalog_stats', 'status.json'))
    subprocess.run([sys.executable, release / 'modules/catalog_stats/scripts/compute.py',
                    '--catalog', source, '--table', table, '--status', status], check=True)
    record_products(ctx, [table, status])
else:
    product = Path(ctx.result('reuse_example', 'table.tsv'))
    product.parent.mkdir(parents=True)
    shutil.copyfile(source, product)
    record_products(ctx, [product])
finish_attempt(ctx.run, attempt, 'succeeded')
"""
    subprocess.run(
        [sys.executable, "-c", command, str(release), str(config), str(use_features)],
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        check=True,
    )


@pytest.mark.skipif(not shutil.which("snakemake"), reason="Snakemake controller unavailable")
def test_checkout_reuses_a_frozen_contributed_module_and_plans_its_consumer(tmp_path):
    release = freeze(tmp_path / "release", *modules(tmp_path / "modules"))
    project = tmp_path / "project"
    assert_ok(cli(release, "init", "--project", project))
    (project / "samples.tsv").write_text("sample\tcontigs\nS1\tassembly.fna\n")
    (project / "assembly.fna").write_text(">a\nACGT\n")
    original = project / "configs/default/config.yaml"
    data = yaml.safe_load(original.read_text())
    data["modules"][PRODUCER]["enabled"] = True
    original.write_text(yaml.safe_dump(data))
    finish_fixture(release, original)

    data["modules"][CONSUMER]["enabled"] = True
    new = original.with_name("new.yaml")
    new.write_text(yaml.safe_dump(data))
    out = original.with_name("extended.yaml")
    src = project / data["run"]["directory"]
    artifact = src / "results" / PRODUCER / "table.tsv"
    command = ("extend", "--from-run", src, "--config", new, "--output", out, "--run", "runs/extension")

    dry = cli(ROOT, *command, "--reuse", PRODUCER, "--dry-run")
    assert_ok(dry)
    assert not out.exists()
    assert_ok(cli(ROOT, *command, "--reuse", PRODUCER))
    written = yaml.safe_load(out.read_text())
    assert written["modules"][PRODUCER]["enabled"] is False
    assert written["modules"][CONSUMER]["parameters"]["source"] == str(artifact)
    record = json.loads(out.with_suffix(".reuse.json").read_text())
    assert record["source_release"] == release.name
    assert record["entries"][0]["module"] == PRODUCER
    plan = cli(ROOT, "plan", "--config", out)
    assert_ok(plan)
    assert f"rule {CONSUMER}:" in plan.stdout and f"rule {PRODUCER}:" not in plan.stdout
    assert str(artifact) in plan.stdout


def test_contributed_manifest_cannot_relabel_another_producers_outputs(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "workflow/scripts"))
    from control.config import ConfigError
    from control.reuse_table import load_table

    config = tmp_path / "config"
    config.mkdir()
    (config / "reuse.yaml").write_text("schema_version: 1\nmodules: {}\n")
    modules(tmp_path / "modules", "results/viral_catalog/representatives.fna")
    with pytest.raises(ConfigError, match="can only reuse its own products") as caught:
        load_table(tmp_path)
    assert caught.value.code == "REU010"


def test_incompatible_products_do_not_overwrite_each_others_bindings(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "workflow/scripts"))
    from control.reuse import Assignment, Decision, reject_conflicting_bindings
    from control.reuse_table import Bind

    target = Bind("module_param", module=CONSUMER, path=("source",))
    decisions = {
        PRODUCER: Decision(PRODUCER, assignments=[Assignment(target, str(tmp_path / "one"), None, "table")]),
        "second_provider": Decision(
            "second_provider", assignments=[Assignment(target, str(tmp_path / "two"), None, "table")]
        ),
    }
    reject_conflicting_bindings(decisions)
    assert all(not item.accepted and item.reasons[0][0] == "REU008" for item in decisions.values())


@pytest.mark.skipif(not shutil.which("snakemake"), reason="Snakemake controller unavailable")
def test_extend_reuses_a_real_contributed_feature_pair_without_changing_its_columns(tmp_path):
    release = freeze(tmp_path / "release", external_module(tmp_path / "local", "catalog_stats"))
    project = tmp_path / "study"
    assert_ok(cli(release, "init", "--project", project))
    (project / "catalog.fna").write_text(">v1\nACGC\n")
    config = project / "configs/default/config.yaml"
    data = yaml.safe_load(config.read_text())
    data["inputs"] = {"viral_catalog": "catalog.fna"}
    data["modules"]["catalog_stats"]["enabled"] = True
    data["modules"]["result_summary"] = {
        "enabled": True,
        "parameters": {"feature_products": ["catalog_stats.composition"]},
    }
    config.write_text(yaml.safe_dump(data))
    finish_fixture(release, config, use_features=True)
    out = config.with_name("extended.yaml")
    run = project / data["run"]["directory"]
    command = ("extend", "--from-run", run, "--config", config, "--output", out, "--run", "runs/new")
    assert_ok(cli(ROOT, *command, "--reuse", "catalog_stats"))
    proposed = yaml.safe_load(out.read_text())
    assert proposed["modules"]["catalog_stats"]["enabled"] is False
    assert proposed["modules"]["result_summary"]["parameters"]["feature_products"] == [
        "catalog_stats.composition"
    ]
    sidecar = out.with_suffix(".reuse.json")
    recorded = json.loads(sidecar.read_text())
    assert {entry["product"] for entry in recorded["entries"]} == {"composition.table", "composition.status"}
    plan = cli(ROOT, "plan", "--config", out)
    assert_ok(plan)
    assert "rule catalog_stats:" not in plan.stdout and "rule publish_typed_summary:" in plan.stdout
    assert str(run / "results/catalog_stats/composition.tsv") in plan.stdout
    execute(plan.stdout, "publish_abundance_projection", project)
    execute(plan.stdout, "publish_typed_summary", project)
    summary = project / "runs/new/results/result_summary"
    with (summary / "annotation.tsv").open(newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    assert rows[0]["catalog_stats__composition__gc_fraction"] == "0.75"
    with (summary / "sources.tsv").open(newline="") as handle:
        records = {row["source"]: row for row in csv.DictReader(handle, delimiter="\t")}
    assert records["catalog_stats.composition"]["origin"] == "imported"

    valid = sidecar.read_text()
    recorded["entries"] = [item for item in recorded["entries"] if item["product"] != "composition.status"]
    sidecar.write_text(json.dumps(recorded))
    refused = cli(ROOT, "plan", "--config", out)
    assert refused.returncode != 0 and "exactly one verified feature status reuse entry" in refused.stderr

    sidecar.write_text(valid)
    declaration = release / "modules/catalog_stats/module.yaml"
    declaration.chmod(0o644)
    declaration.write_text(declaration.read_text().replace("unit: fraction", "unit: percent"))
    refused = cli(ROOT, "plan", "--config", out)
    assert (
        refused.returncode != 0 and "source release feature declaration cannot be verified" in refused.stderr
    )
