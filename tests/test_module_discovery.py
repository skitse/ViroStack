"""A module is added by creating a directory only (work plan E1): discovery, defaults, rules, conformance."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "workflow/scripts"))
from control.config import DISCOVERED, MODULES  # noqa: E402
from control.modules import builtin_names, module_dirs  # noqa: E402

EXAMPLE = ROOT / "examples/modules/contig_stats"
COPIED = ("workflow", "config", "scripts", "resources", "profiles", "schemas")


def checkout_with_example(tmp_path):
    copy = tmp_path / "checkout"
    shutil.copytree(ROOT / "tests/fixtures", copy / "tests/fixtures")
    for name in COPIED:
        shutil.copytree(ROOT / name, copy / name, ignore=shutil.ignore_patterns("__pycache__", ".snakemake"))
    if (ROOT / "modules").is_dir():  # built-in modules that live in directories
        shutil.copytree(ROOT / "modules", copy / "modules", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(EXAMPLE, copy / "modules/contig_stats")
    return copy


def python(copy, code):
    result = subprocess.run([sys.executable, "-c", code], cwd=copy, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    return result.stdout.strip()


def test_checkout_distinguishes_staged_and_directory_discovered_modules():
    staged = builtin_names(ROOT)
    discovered = tuple(item["name"] for item in DISCOVERED)
    assert MODULES == staged + discovered
    assert not set(staged) & set(discovered)
    assert set(discovered) == {directory.name for directory in module_dirs(ROOT)} - set(staged)


def test_a_copied_directory_becomes_a_module(tmp_path):
    copy = checkout_with_example(tmp_path)
    out = python(
        copy,
        "import sys; sys.path.insert(0, 'workflow/scripts')\n"
        "from pathlib import Path\n"
        "from control.config import DISCOVERED, MODULES, load_module_defaults\n"
        "from control.stages import load_stages\n"
        "print('contig_stats' in MODULES and any(item['name'] == 'contig_stats' for item in DISCOVERED), "
        "load_module_defaults(Path('.'))['contig_stats'])\n"
        "print([name for name, members in load_stages(Path('.'), MODULES) if 'contig_stats' in members])",
    )
    assert out.splitlines() == ["True {'min_length_bp': 1000}", "['quantify']"]
    conform = subprocess.run(
        [sys.executable, "scripts/module_conformance.py"], cwd=copy, capture_output=True, text=True
    )
    assert conform.returncode == 0 and "contig_stats: conforms" in conform.stdout
    rules = copy / "modules/contig_stats/rules.smk"
    rules.write_text(rules.read_text().replace("        benchmark:\n", "        # benchmark removed\n", 1))
    broken = subprocess.run(
        [sys.executable, "scripts/module_conformance.py"], cwd=copy, capture_output=True, text=True
    )
    assert broken.returncode == 1 and "no benchmark:" in broken.stdout


@pytest.mark.skipif(shutil.which("snakemake") is None, reason="Snakemake controller unavailable")
def test_the_discovered_module_plans_its_rule(tmp_path):
    copy = checkout_with_example(tmp_path)
    out = python(
        copy,
        "import importlib.util, subprocess, sys\n"
        "spec = importlib.util.spec_from_file_location('pf', 'scripts/plan_fingerprint.py')\n"
        "pf = importlib.util.module_from_spec(spec); spec.loader.exec_module(pf)\n"
        "from pathlib import Path\n"
        f"project = Path({str(tmp_path / 'project')!r})\n"
        "config = pf.make_project(project, {'contig_stats': {'enabled': True}})\n"
        "print(pf.dry_run(config, project).stdout)",
    )
    assert "rule contig_stats:" in out and "results/contig_stats/S2/lengths.tsv" in out


def conformance(copy):
    return subprocess.run(
        [sys.executable, "scripts/module_conformance.py"], cwd=copy, capture_output=True, text=True
    )


def test_an_output_without_ensure_does_not_conform(tmp_path):
    copy = checkout_with_example(tmp_path)
    rules = copy / "modules/contig_stats/rules.smk"
    text = rules.read_text()
    rules.write_text(text.replace("table=ensure(", "table=(", 1).replace(", non_empty=True)", ")", 1))
    broken = conformance(copy)
    assert broken.returncode == 1 and "output not wrapped in ensure()" in broken.stdout


def test_a_hard_coded_path_does_not_conform(tmp_path):
    copy = checkout_with_example(tmp_path)
    rules = copy / "modules/contig_stats/rules.smk"
    text = rules.read_text()
    old = 'CTX.log("contig_stats", "{sample}.log")'
    assert old in text
    rules.write_text(text.replace(old, '"logs/contig_stats/{sample}.log"', 1))
    broken = conformance(copy)
    assert broken.returncode == 1 and "log path not from CTX.result/CTX.work/CTX.log" in broken.stdout


def test_directive_entries_reads_inline_and_block_values():
    from control.module_checks import directive_entries

    body = (
        "        input:\n            contigs=x,\n"
        "        output:\n            a=ensure(CTX.result('m', 'a'),\n                non_empty=True),\n"
        "            b=directory(CTX.work('m', 'b')),\n"
        "        log: CTX.log('m', 'x.log')\n"
    )
    assert directive_entries(body, "output") == [
        "a=ensure(CTX.result('m', 'a'), non_empty=True),",
        "b=directory(CTX.work('m', 'b')),",
    ]
    assert directive_entries(body, "log") == ["CTX.log('m', 'x.log')"]
    assert directive_entries(body, "benchmark") == []


def with_own_environment(copy, name="contig-stats"):
    """Give the example module its own environment (YAML and pin) instead of the shared core-python."""
    envs = copy / "modules/contig_stats/envs"
    envs.mkdir()
    shared = copy / "workflow/envs"
    (envs / f"{name}.yaml").write_text((shared / "core-python.yaml").read_text())
    for pin in shared.glob("core-python.*.pin.txt"):
        (envs / pin.name.replace("core-python", name)).write_text(pin.read_text())
    rules = copy / "modules/contig_stats/rules.smk"
    rules.write_text(rules.read_text().replace('CTX.env("core-python")', f'CTX.env("{name}")'))
    return envs


def test_a_module_environment_is_found_locked_and_compared(tmp_path):
    copy = checkout_with_example(tmp_path)
    with_own_environment(copy)
    assert conformance(copy).returncode == 0
    out = python(
        copy,
        "import json, sys; sys.path.insert(0, 'workflow/scripts')\n"
        "from pathlib import Path\n"
        "from control.envlock import rule_environments\n"
        "from control.modules import environment_path\n"
        "from control.reuse_equiv import code_files\n"
        "repo = Path('.').resolve()\n"
        "print(environment_path(repo, 'contig-stats').relative_to(repo))\n"
        "print(any(p.parent.name == 'envs' and p.parent.parent.name == 'contig_stats' "
        "for p in rule_environments(repo)))\n"
        "files = code_files(repo, ['contig_stats'])[0]\n"
        "print(json.dumps(sorted(f for f in files if f.startswith('modules/'))))",
    )
    lines = out.splitlines()
    assert lines[0] == "modules/contig_stats/envs/contig-stats.yaml" and lines[1] == "True"
    files = json.loads(lines[2])
    assert "modules/contig_stats/scripts/lengths.py" in files and "modules/contig_stats/rules.smk" in files
    assert "modules/contig_stats/envs/contig-stats.yaml" in files
    assert any(item.endswith("contig-stats.linux-64.pin.txt") for item in files)


@pytest.mark.skipif(shutil.which("snakemake") is None, reason="Snakemake controller unavailable")
def test_a_module_environment_is_planned_and_fingerprinted(tmp_path):
    copy = checkout_with_example(tmp_path)
    with_own_environment(copy)
    out = python(
        copy,
        "import importlib.util, json\n"
        "spec = importlib.util.spec_from_file_location('pf', 'scripts/plan_fingerprint.py')\n"
        "pf = importlib.util.module_from_spec(spec); spec.loader.exec_module(pf)\n"
        "record = pf.fingerprint('contig_stats', {'contig_stats': {'enabled': True}})\n"
        "print(json.dumps([record['status'], record.get('requested_environments'), "
        "sorted(record.get('environments', {}))]))",
    )
    status, requested, environments = json.loads(out)
    assert status == "ok" and "contig-stats" in requested
    assert "modules/contig_stats/envs/contig-stats.yaml" in environments
    assert "modules/contig_stats/envs/contig-stats.linux-64.pin.txt" in environments


def test_an_environment_name_defined_twice_does_not_conform(tmp_path):
    copy = checkout_with_example(tmp_path)
    with_own_environment(copy, name="core-python")
    broken = conformance(copy)
    assert broken.returncode == 1 and "environment core-python is defined twice" in broken.stdout


def test_a_module_may_not_use_a_reserved_environment_name(tmp_path):
    copy = checkout_with_example(tmp_path)
    with_own_environment(copy, name="smoke")
    broken = conformance(copy)
    assert broken.returncode == 1 and "smoke is a reserved name" in broken.stdout


def test_environment_files_are_recognised_in_both_places():
    from control.modules import is_environment_file

    assert is_environment_file("workflow/envs/catalog.yaml")
    assert is_environment_file("modules/contig_stats/envs/contig-stats.linux-64.pin.txt")
    assert not is_environment_file("modules/contig_stats/scripts/lengths.py")
    assert not is_environment_file("workflow/envs/sub/x.yaml")


def in_copy(copy, code):
    return python(
        copy, "import json, sys; sys.path.insert(0, 'workflow/scripts')\nfrom pathlib import Path\n" + code
    )


def test_module_claims_join_the_shared_ones(tmp_path):
    copy = checkout_with_example(tmp_path)
    out = in_copy(
        copy,
        "from control.claims import check_text, load_claims\n"
        "from control.audit import claim_ids\n"
        "claims = load_claims(Path('.'))\n"
        "found = check_text('The N50 shows complete viral genomes.', claims)\n"
        "print(json.dumps([sorted(claims), sorted(claim_ids(Path('.'))), [f.claim for f in found]]))",
    )
    claims, ids, found = json.loads(out)
    assert "contig_stats.lengths" in claims and "catalog.candidates" in claims
    assert "contig_stats.lengths" in ids and found == ["contig_stats.lengths"]


def test_a_module_claim_id_must_start_with_the_module_name(tmp_path):
    copy = checkout_with_example(tmp_path)
    claims = copy / "modules/contig_stats/claims.yaml"
    claims.write_text(claims.read_text().replace("id: contig_stats.lengths", "id: catalog.candidates"))
    broken = conformance(copy)
    assert broken.returncode == 1 and "must start with contig_stats." in broken.stdout
    with pytest.raises(AssertionError, match="defined twice"):
        in_copy(copy, "from control.claims import load_claims\nload_claims(Path('.'))")


def test_module_tests_are_collected_by_pytest(tmp_path):
    copy = checkout_with_example(tmp_path)
    shutil.copy(ROOT / "pyproject.toml", copy / "pyproject.toml")
    (copy / "tests").mkdir(exist_ok=True)
    (copy / "tests/test_core_stub.py").write_text("def test_stub():\n    pass\n")
    collected = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider"],
        cwd=copy,
        capture_output=True,
        text=True,
    )
    assert "modules/contig_stats/tests/test_contig_stats_lengths.py" in collected.stdout
    assert "tests/test_core_stub.py" in collected.stdout


def test_a_module_test_with_a_generic_name_does_not_conform(tmp_path):
    copy = checkout_with_example(tmp_path)
    tests = copy / "modules/contig_stats/tests"
    (tests / "test_contig_stats_lengths.py").rename(tests / "test_lengths.py")
    broken = conformance(copy)
    assert broken.returncode == 1 and "tests/test_lengths.py: test files are named" in broken.stdout


RECIPE = """schema_version: 1
resources:
  {name}:
    version: v1
    access: manual
    summary: Example reference for a module added as a directory
    expected:
    - reference.fa
    builder: none
"""


def test_module_database_recipe_joins_the_shipped_registry_only(tmp_path):
    copy = checkout_with_example(tmp_path)
    (copy / "modules/contig_stats/databases.yaml").write_text(RECIPE.format(name="contig_stats_reference"))
    assert conformance(copy).returncode == 0
    out = in_copy(
        copy,
        "import shutil\n"
        "from databases.manage import load_registry\n"
        "shipped = load_registry(Path('resources/databases/registry.yaml'))\n"
        "project = Path('project-registry.yaml')\n"
        "shutil.copy('resources/databases/registry.yaml', project)\n"
        "print(json.dumps(['contig_stats_reference' in shipped, 'checkv' in shipped, "
        "'contig_stats_reference' in load_registry(project)]))",
    )
    assert json.loads(out) == [True, True, False]


def test_a_module_recipe_may_not_redefine_a_resource(tmp_path):
    copy = checkout_with_example(tmp_path)
    (copy / "modules/contig_stats/databases.yaml").write_text(RECIPE.format(name="checkv"))
    broken = conformance(copy)
    assert broken.returncode == 1 and "resource checkv is already defined" in broken.stdout


def test_module_smoke_commands_are_read_for_its_own_environments(tmp_path):
    copy = checkout_with_example(tmp_path)
    with_own_environment(copy)
    smoke = copy / "modules/contig_stats/smoke.yaml"
    smoke.write_text("contig-stats:\n  - python --version\n")
    assert conformance(copy).returncode == 0
    out = in_copy(
        copy, "from control.smoke import load_spec\nprint(json.dumps(load_spec(Path('.'))['contig-stats']))"
    )
    assert json.loads(out) == ["python --version"]
    smoke.write_text("core-python:\n  - python --version\n")
    broken = conformance(copy)
    assert broken.returncode == 1 and "core-python is not an environment in envs/" in broken.stdout


def test_a_builder_environment_in_a_module_directory_is_found(tmp_path):
    copy = checkout_with_example(tmp_path)
    envs = copy / "modules/contig_stats/envs"
    envs.mkdir()
    for path in (copy / "workflow/envs").glob("virsorter2.*"):
        path.rename(envs / path.name)
    out = in_copy(
        copy,
        "from databases.tool_setup import TOOL_SETUPS, env_file\n"
        "print(env_file(Path('.').resolve(), TOOL_SETUPS['virsorter2']).relative_to(Path('.').resolve()))",
    )
    assert out == "modules/contig_stats/envs/virsorter2.yaml"


def test_directive_entries_join_an_entry_whose_closing_bracket_is_at_the_entry_indent():
    from control.module_checks import directive_entries

    body = "    output:\n        ensure(\n            scatter.x(CTX.work('m', '{scatteritem}'))\n        ),\n    log:\n"
    assert directive_entries(body, "output") == ["ensure( scatter.x(CTX.work('m', '{scatteritem}')) ),"]
