"""A saved toy table enters the generic result summary from a trusted local module."""

import csv
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

FIXTURE_ROOT = Path(__file__).resolve().parents[1]
REPO = Path(os.environ.get("VIROSTACK_FIXTURE_CHECKOUT", FIXTURE_ROOT)).resolve()
NAME = "fixture_observations"
METHOD = "The saved fixture observations were copied without recalculating their values."
OWNED_METHOD = "The installed fixture used its own methods hook."


def run(*command):
    result = subprocess.run(
        [str(item) for item in command],
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return result


def cli(repo, *args):
    return run(sys.executable, repo / "scripts/pipeline.py", *args)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_commands(plan, release):
    """Select the known pure-table jobs from the ordinary planning CLI."""
    known = {
        release / f"modules/{NAME}/scripts/publish.py": "producer",
        release / "workflow/scripts/lib/project_abundance_set.py": "abundance",
        release / "modules/result_summary/scripts/publish_summary.py": "consumer",
        release / "modules/result_summary/scripts/publish_summary_reports.py": "reports",
    }
    commands = {}
    for line in plan.splitlines():
        if not line.startswith("Shell command: python "):
            continue
        words = shlex.split(line.removeprefix("Shell command: "))
        if key := known.get(Path(words[1])):
            assert key not in commands
            commands[key] = words[1 : words.index(">")]
    return commands


def cells(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return {row["votu"]: row for row in csv.DictReader(stream, delimiter="\t")}


def record_fixture_attempt(release, config, commands):
    # The saved positive outputs come from the previewed pure-table jobs.
    # Snakemake scientific execution is reserved for the supported Linux runtime.
    replay = """
import json
import subprocess
import sys
from pathlib import Path

release, config = map(Path, sys.argv[1:3])
sys.path.insert(0, str(release / 'workflow/scripts'))
from control.config import load_context
from control.identity import begin_attempt, finish_attempt
from control.run_identity import scientific_identity
from control.products import record_products

ctx = load_context(config, release)
attempt = begin_attempt(ctx.run, scientific_identity(ctx), ctx.config, release)
commands = json.loads(sys.argv[3])
for job in ('producer', 'abundance', 'consumer', 'reports'):
    if job in commands:
        subprocess.run([sys.executable, '-B', *commands[job]], check=True)
outputs = [path for path in (ctx.run / 'results').rglob('*') if path.is_file()]
record_products(ctx, outputs)
finish_attempt(ctx.run, attempt, 'succeeded')
"""
    run(sys.executable, "-B", "-c", replay, release, config, json.dumps(commands))


@pytest.mark.skipif(shutil.which("snakemake") is None, reason="Snakemake controller unavailable")
def test_package_discovers_external_product_and_reports_its_values(tmp_path):
    external = tmp_path / "trusted-sources" / NAME
    shutil.copytree(
        FIXTURE_ROOT / "examples/modules" / NAME,
        external,
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    (external / "methods.py").write_text(
        f"def paragraph(settings, named, run, source_run=None):\n    return {OWNED_METHOD!r}\n",
        encoding="utf-8",
    )
    release = Path(
        cli(REPO, "release", "--output", tmp_path / "releases", "--module-dir", external).stdout.strip()
    )
    manifest = json.loads((release / "release.json").read_text(encoding="utf-8"))
    assert not (REPO / "modules" / NAME).exists()
    assert manifest["files"][f"modules/{NAME}/module.yaml"] == sha(external / "module.yaml")
    for relative in (
        "workflow/Snakefile",
        "workflow/scripts/control/config.py",
        "modules/result_summary/rules.smk",
        "modules/result_summary/annotation_view.smk",
    ):
        assert manifest["files"][relative] == sha(REPO / relative)

    project = tmp_path / "project"
    cli(release, "init", "--project", project)
    (project / "catalog.fna").write_text(">z\nACGT\n>a\nAAAA\n>m\nACAC\n", encoding="utf-8")
    observed = project / "saved.tsv"
    rows = b"record\tmeasurement\tlabel\nz\t1.20e-3\tretained\na\t0\tNA\n"
    observed.write_bytes(rows)
    config = project / "project.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "project": {"id": "fixture", "root": str(project)},
                "assay": "metagenome",
                "run": {"directory": "run"},
                "inputs": {"viral_catalog": "catalog.fna"},
                "modules": {
                    NAME: {
                        "enabled": True,
                        "parameters": {"observations": "saved.tsv"},
                    },
                    "result_summary": {"enabled": True},
                },
            }
        ),
        encoding="utf-8",
    )
    result = cli(REPO, "plan", "--config", config)
    assert release.name in result.stderr
    assert f"rule {NAME}:" in result.stdout
    assert "features.columns.tsv" in result.stdout
    # Init copies the package into the project. The plan must use that installed copy.
    installed = project / ".workflow/releases" / release.name
    commands = source_commands(result.stdout, installed)
    assert set(commands) == {"producer", "abundance", "consumer", "reports"}, result.stdout
    record_fixture_attempt(installed, config, commands)

    run_dir = project / "run"
    produced = run_dir / "results" / NAME
    receipt = json.loads((produced / "status.json").read_text(encoding="utf-8"))
    assert receipt["catalog_sha256"] == sha(project / "catalog.fna")
    assert receipt["table_sha256"] == sha(produced / "observations.tsv")
    assert observed.read_bytes() == rows
    prefix = f"{NAME}.observations"
    summary = run_dir / "results/result_summary"
    result_cells = cells(summary / "features.tsv")
    assert result_cells["z"][f"{prefix}.score"] == "1.20e-3"
    assert result_cells["a"][f"{prefix}.score"] == "0"
    assert result_cells["a"][f"{prefix}.note"] == "NA"
    assert result_cells["m"][f"{prefix}.score"] == ""
    assert f"{prefix}.score\tnumber\tarbitrary units\t{NAME}\t" in (
        summary / "features.columns.tsv"
    ).read_text(encoding="utf-8")

    methods = project / "methods"
    cli(installed, "methods", "--run", run_dir, "--output", methods)
    assert OWNED_METHOD in (methods / "methods.md").read_text(encoding="utf-8")

    archived_methods = project / "archived-methods"
    cli(REPO, "methods", "--run", run_dir, "--output", archived_methods)
    archived = (archived_methods / "methods.md").read_text(encoding="utf-8")
    assert METHOD in archived and OWNED_METHOD not in archived

    exported = project / "exported"
    cli(installed, "export", "--run", run_dir, "--output", exported)
    supplementary = exported / "supplementary"
    delivery = supplementary / f"{NAME}__observations.tsv"
    original = produced / "observations.tsv"
    assert delivery.read_bytes() == original.read_bytes()
    with (supplementary / "manifest.tsv").open(encoding="utf-8", newline="") as manifest:
        entries = [row for row in csv.DictReader(manifest, delimiter="\t") if row["file"] == delivery.name]
    assert entries == [
        {
            "file": delivery.name,
            "source": f"results/{NAME}/observations.tsv",
            "bytes": str(original.stat().st_size),
            "sha256": sha(original),
        }
    ]

    archived_export = project / "archived-export"
    cli(REPO, "export", "--run", run_dir, "--output", archived_export)
    assert (archived_export / "supplementary" / delivery.name).read_bytes() == original.read_bytes()
    assert (archived_export / "supplementary/manifest.tsv").read_bytes() == (
        supplementary / "manifest.tsv"
    ).read_bytes()

    requested = yaml.safe_load(config.read_text(encoding="utf-8"))
    requested["run"]["directory"] = "extend-target"
    requested["modules"]["result_summary"].setdefault("parameters", {})["feature_products"] = [prefix]
    target = project / "extend-target.yaml"
    target.write_text(yaml.safe_dump(requested), encoding="utf-8")
    extended = project / "extended.yaml"
    cli(
        installed,
        "extend",
        "--from-run",
        run_dir,
        "--config",
        target,
        "--output",
        extended,
        "--run",
        "extended",
        "--reuse",
        NAME,
    )
    proposed = yaml.safe_load(extended.read_text(encoding="utf-8"))
    assert proposed["modules"][NAME]["enabled"] is False
    assert proposed["modules"]["result_summary"]["parameters"]["feature_products"] == [prefix]
    saved_reuse = json.loads(extended.with_suffix(".reuse.json").read_text(encoding="utf-8"))
    reused_paths = {"observations.table": original, "observations.status": produced / "status.json"}
    entries = [item for item in saved_reuse["entries"] if item["module"] == NAME]
    assert len(entries) == len(reused_paths)
    assert {item["product"]: (item["path"], item["sha256"]) for item in entries} == {
        product: (str(path), sha(path)) for product, path in reused_paths.items()
    }
    extended_plan = cli(REPO, "plan", "--config", extended).stdout
    assert prefix in extended_plan and all(str(path) in extended_plan for path in reused_paths.values())
    assert f"rule {NAME}:" not in extended_plan

    disabled = yaml.safe_load(config.read_text(encoding="utf-8"))
    disabled["run"]["directory"] = "disabled"
    disabled["modules"][NAME]["enabled"] = False
    config.write_text(yaml.safe_dump(disabled), encoding="utf-8")
    plan = cli(REPO, "plan", "--config", config).stdout
    assert f"rule {NAME}:" not in plan and prefix not in plan

    declaration = yaml.safe_load((external / "module.yaml").read_text(encoding="utf-8"))
    expected = declaration["provides"]["observations"]
    disabled["run"]["directory"] = "replay"
    disabled["inputs"]["products"] = {
        "saved": {
            **expected,
            "table": str(produced / expected["table"]),
            "status": str(produced / expected["status"]),
        }
    }
    config.write_text(yaml.safe_dump(disabled), encoding="utf-8")
    plan = cli(REPO, "plan", "--config", config).stdout
    commands = source_commands(plan, installed)
    assert set(commands) == {"abundance", "consumer", "reports"}, plan
    assert "import.saved" in plan and f"rule {NAME}:" not in plan
    record_fixture_attempt(installed, config, commands)
    replayed = cells(project / "replay/results/result_summary/features.tsv")
    assert replayed.keys() == result_cells.keys()
    for ident, row in replayed.items():
        for field in ("score", "note"):
            assert row[f"import.saved.{field}"] == result_cells[ident][f"{prefix}.{field}"]
