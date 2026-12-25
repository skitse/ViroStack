"""A built-in module may live in a directory (work plan M3): same order, same stage, same jobs."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "workflow/scripts"))
from control.config import ConfigError, rule_files  # noqa: E402
from control import module_checks, modules  # noqa: E402

COPIED = ("workflow", "config", "scripts", "resources", "profiles", "modules", "schemas")
MOVED = "gene_sharing"


def checkout(tmp_path, move=True):
    """A copy of this checkout with gene_sharing's rules in modules/gene_sharing/ (``move``) or in
    workflow/rules/gene_sharing.smk, whichever place this checkout has them in."""
    copy = tmp_path / ("moved" if move else "original")
    shutil.copytree(ROOT / "tests/fixtures", copy / "tests/fixtures")
    for name in COPIED:
        if (ROOT / name).is_dir():
            ignore = shutil.ignore_patterns("__pycache__", ".snakemake")
            shutil.copytree(ROOT / name, copy / name, ignore=ignore)
    directory, shared = copy / "modules" / MOVED, copy / f"workflow/rules/{MOVED}.smk"
    if move and shared.is_file():
        directory.mkdir(parents=True, exist_ok=True)
        shared.rename(directory / "rules.smk")
    elif not move and (directory / "rules.smk").is_file():
        (directory / "rules.smk").rename(shared)
    return copy


def python(copy, code):
    result = subprocess.run([sys.executable, "-c", code], cwd=copy, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    return result.stdout.strip()


def conformance(copy):
    return subprocess.run(
        [sys.executable, "scripts/module_conformance.py"], cwd=copy, capture_output=True, text=True
    )


def test_a_builtin_module_may_live_in_a_directory(tmp_path):
    copy = checkout(tmp_path)
    out = python(
        copy,
        "import sys; sys.path.insert(0, 'workflow/scripts')\n"
        "from pathlib import Path\n"
        "from control.config import DISCOVERED, MODULES, load_module_defaults\n"
        "from control.modules import builtin_names\n"
        "from control.stages import load_stages\n"
        "print(MODULES == builtin_names(Path('.')) + tuple(item['name'] for item in DISCOVERED))\n"
        "print([name for name, members in load_stages(Path('.'), MODULES) if 'gene_sharing' in members])\n"
        "print(sorted(load_module_defaults(Path('.'))) == sorted(MODULES))",
    )
    assert out.splitlines() == ["True", "['annotate']", "True"]
    result = conformance(copy)
    assert result.returncode == 0 and "gene_sharing: conforms" in result.stdout


def test_its_rules_are_included_where_its_rule_file_was(tmp_path):
    copy = tmp_path / "tree"
    entries = ("common", "genes", MOVED, "report")
    (copy / "config").mkdir(parents=True)
    (copy / "config/stages.yaml").write_text(f"stages:\n  annotate: [{MOVED}]\n")
    (copy / "workflow/rules").mkdir(parents=True)
    for name in ("common", "genes", "report"):
        (copy / f"workflow/rules/{name}.smk").touch()
    (copy / "modules" / MOVED).mkdir(parents=True)
    (copy / "modules" / MOVED / "module.yaml").write_text(f"name: {MOVED}\n")
    (copy / "modules" / MOVED / "rules.smk").touch()
    builtin = modules.builtin_names(copy)
    paths = [str(path.relative_to(copy)) for path in modules.rule_paths(copy, entries, builtin)]
    assert paths == [
        "workflow/rules/common.smk",
        "workflow/rules/genes.smk",
        "modules/gene_sharing/rules.smk",
        "workflow/rules/report.smk",
    ]
    (copy / f"workflow/rules/{MOVED}.smk").touch()
    with pytest.raises(ValueError, match="has rules in both"):
        modules.rule_paths(copy, entries, builtin)
    (copy / f"workflow/rules/{MOVED}.smk").unlink()
    with pytest.raises(ValueError, match="not an entry of the Snakefile"):
        modules.rule_paths(copy, ("common", "genes", "report"), builtin)
    with pytest.raises(ValueError, match="neither"):
        modules.rule_paths(copy, (*entries, "missing"), builtin)
    with pytest.raises(ConfigError, match="neither") as raised:
        rule_files(copy, (*entries, "missing"))
    assert raised.value.code == "CFG017"


def test_its_other_records_stay_in_one_place(tmp_path):
    copy = checkout(tmp_path)
    directory = copy / "modules" / MOVED
    stages = ["reads", "viruses", "quantify", "annotate", "mags"]
    builtin = modules.builtin_names(copy)
    assert module_checks.check_module(directory, copy, stages, builtin) == []
    (copy / "config/stages.yaml").write_text(f"stages:\n  annotate: [{MOVED}]\n")
    manifest = directory / "module.yaml"
    metadata = yaml.safe_load(manifest.read_text())
    metadata.update(stage="mags", methods="x", evidence={"level": "L4"})
    manifest.write_text(yaml.safe_dump(metadata))
    old = copy / "config/modules" / f"{MOVED}.yaml"
    old.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(directory / "config.yaml", old)
    problems = "\n".join(module_checks.check_module(directory, copy, stages, builtin))
    assert "stage must be annotate" in problems
    assert "evidence requires level, record and next_gate" in problems
    assert "methods of a built-in module is recorded in" in problems
    assert "config/modules/gene_sharing.yaml" in problems


def test_the_module_map_attributes_its_rules_and_lists_its_tests(tmp_path):
    copy = checkout(tmp_path)
    tests = copy / "modules" / MOVED / "tests"
    tests.mkdir()
    (tests / "test_gene_sharing_layout.py").write_text("RULE = 'gene_sharing_summary'\n")
    text = python(
        copy, "import sys; sys.path.insert(0, 'scripts'); import module_map; print(module_map.render())"
    )
    section = text.split("### `gene_sharing`", 1)[1].split("\n### ", 1)[0]
    assert "`modules/gene_sharing/rules.smk`:" in section and "workflow/rules/gene_sharing.smk" not in section
    assert "`modules/gene_sharing/tests/test_gene_sharing_layout.py`" in section


@pytest.mark.skipif(shutil.which("snakemake") is None, reason="Snakemake controller unavailable")
def test_the_moved_module_plans_the_same_jobs(tmp_path):
    code = (
        "import importlib.util, json, sys\n"
        "spec = importlib.util.spec_from_file_location('pf', 'scripts/plan_fingerprint.py')\n"
        "pf = importlib.util.module_from_spec(spec); spec.loader.exec_module(pf)\n"
        "record = pf.fingerprint('alone/gene_sharing', pf.scenarios()['alone/gene_sharing'])\n"
        "print(json.dumps({'ok': record['status'], 'digest': pf.module_digest(record, 'gene_sharing'),"
        " 'content': pf.by_content(record)}, sort_keys=True))"
    )
    original = python(checkout(tmp_path, move=False), code)
    moved = python(checkout(tmp_path), code)
    assert '"ok": "ok"' in moved and moved == original
