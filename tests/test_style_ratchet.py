"""Style ratchet: files listed here stay clean. Add a file once it is cleaned; never remove one."""

import ast
import io
import re
import sys
import tokenize
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "workflow/scripts"))
from control.modules import all_rule_files  # noqa: E402

CLEAN = [
    "workflow/scripts/lib/__init__.py",
    "workflow/scripts/abundance/breadth_filtered.py",
    "tests/test_abundance_breadth.py",
    "workflow/scripts/lib/fasta.py",
    "workflow/scripts/lib/states.py",
    "workflow/scripts/lib/tables.py",
    "workflow/scripts/lib/chunks.py",
    "tests/test_chunks.py",
    "workflow/scripts/annotation/dramv_flags.py",
    "workflow/scripts/sample_summary/build.py",
    "modules/sample_summary/scripts/build.py",
    "workflow/scripts/diversity/compute.py",
    "modules/viral_diversity/scripts/compute.py",
    "workflow/scripts/diversity/incidence.py",
    "modules/viral_diversity/scripts/incidence.py",
    "workflow/scripts/host/crispropendb.py",
    "modules/sample_summary/rules.smk",
    "modules/viral_diversity/rules.smk",
    "modules/crispr_host_prediction/rules.smk",
    "workflow/scripts/control/status.py",
    "workflow/scripts/control/run_records.py",
    "workflow/scripts/control/next_step.py",
    "workflow/scripts/control/status_text.py",
    "scripts/generated_page.py",
    "tests/test_generated_page.py",
    "workflow/scripts/control/failures.py",
    "workflow/scripts/control/recipes.py",
    "workflow/scripts/control/errors.py",
    "scripts/generate_error_docs.py",
    "tests/test_error_contract.py",
    "tests/test_recipes.py",
    "scripts/module_map.py",
    "tests/test_module_map.py",
    "workflow/scripts/control/dbguide.py",
    "workflow/scripts/databases/config_entry.py",
    "workflow/scripts/databases/tool_setup.py",
    "tests/test_database_lastmile.py",
    "workflow/scripts/control/reuse.py",
    "workflow/scripts/control/reuse_equiv.py",
    "workflow/scripts/control/reuse_extend.py",
    "workflow/scripts/control/reuse_routing.py",
    "workflow/scripts/control/reuse_source.py",
    "workflow/scripts/control/reuse_table.py",
    "workflow/scripts/control/reuse_write.py",
    "tests/test_extend.py",
    "tests/test_skills.py",
    "workflow/scripts/control/statcache.py",
    "workflow/scripts/control/intake.py",
    "workflow/scripts/control/preflight.py",
    "tests/test_intake_preflight.py",
    "workflow/scripts/databases/content_checks.py",
    "workflow/scripts/databases/receipt_check.py",
    "tests/test_database_content.py",
    "workflow/scripts/control/smoke.py",
    "workflow/scripts/control/detach.py",
    "workflow/scripts/control/keepgoing.py",
    "workflow/scripts/control/rehearse.py",
    "tests/test_rule_structure.py",
    "tests/test_env_smoke.py",
    "tests/test_detach_and_keep_going.py",
    "docs/assets/src/figlib.py",
    "docs/assets/src/make_figures.py",
    "docs/assets/src/detail_figures.py",
    "workflow/scripts/control/append.py",
    "tests/test_append.py",
    "workflow/scripts/euk_rrna/silva.py",
    "workflow/scripts/euk_rrna/barrnap_check.py",
    "modules/euk_rrna/rules.smk",
    "tests/test_euk_rrna_silva.py",
    "modules/contamination_flags/rules.smk",
    "workflow/scripts/contamination/flags.py",
    "workflow/scripts/evidence/amg_context.py",
    "tests/test_contamination_flags.py",
    "workflow/scripts/control/progress.py",
    "workflow/scripts/control/monitor.py",
    "workflow/scripts/control/status_schema.py",
    "workflow/scripts/control/diagnostics.py",
    "scripts/generate_status_schema.py",
    "tests/test_status_monitoring.py",
    "workflow/scripts/control/layout_import.py",
    "workflow/scripts/control/layout_file.py",
    "workflow/scripts/control/layout_scan.py",
    "workflow/scripts/control/inspection.py",
    "tests/test_layout_import.py",
    "workflow/scripts/abundance/compare_policies.py",
    "modules/viral_abundance/scripts/compare_policies.py",
    "workflow/scripts/control/export.py",
    "tests/test_mapping_policy_undefined.py",
    "scripts/verify_contracts.py",
    "tests/test_verify_contracts.py",
]
MAX_LINE = 110


def statement_semicolons(source: str) -> set[int]:
    """Line numbers where a `;` separates Python statements (the dense style being retired)."""
    tokens = tokenize.generate_tokens(io.StringIO(source).readline)
    return {token.start[0] for token in tokens if token.type == tokenize.OP and token.string == ";"}


@pytest.mark.parametrize("relative", CLEAN)
def test_clean_file_keeps_style(relative):
    path = ROOT / relative
    source = path.read_text()
    semicolons = statement_semicolons(source) if path.suffix == ".py" else set()
    problems = []
    for number, line in enumerate(source.splitlines(), start=1):
        if len(line) > MAX_LINE:
            problems.append(f"{number}: longer than {MAX_LINE}")
        if number in semicolons:
            problems.append(f"{number}: several statements on one line")
        if ".get(" in line and "settings" in line or ".setdefault(" in line:
            problems.append(f"{number}: in-code default; defaults live in modules/NAME/config.yaml")
        local_entry = relative.startswith("modules/") and (
            'Path(__file__).resolve().parents[3] / "workflow/scripts"' in line
            or "str(Path(__file__).resolve().parent)" in line
        )
        if "sys.path.insert" in line and "parents[1]" not in line and not local_entry:
            problems.append(f"{number}: imports must come from workflow/scripts, not sibling feature folders")
    assert problems == []


# Module defaults live in modules/NAME/config.yaml (real pitfall P12: a code fallback silently took effect).
SETTINGS_RECEIVER = re.compile(
    r"(CTX\.module\(|settings|SETTINGS|PARAMETERS|_options\b|PROFILE_TOOLS|ANNOTATION_TOOLS|^self\.mag\b)"
)
SMK_DEFAULT_READ = re.compile(
    r"(CTX\.module\([^)]*\)|\w*(?:settings|SETTINGS|PARAMETERS|_options|PROFILE_TOOLS|ANNOTATION_TOOLS))"
    r"(?:\[[^\]]*\])*\.(?:get|setdefault)\(\s*['\"]\w+['\"]\s*,"
)
SKIPPED_DIRS = {"vendor", "control"}  # control/ parses raw user input, not template-backed settings


def default_scan_files():
    scripts = (
        path
        for path in (ROOT / "workflow/scripts").rglob("*.py")
        if not SKIPPED_DIRS & set(path.relative_to(ROOT / "workflow/scripts").parts)
    )
    return sorted([*scripts, *all_rule_files(ROOT)])


def python_default_reads(source: str) -> list[int]:
    lines = []
    for node in ast.walk(ast.parse(source)):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in ("get", "setdefault")
            and len(node.args) >= 2
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
            and SETTINGS_RECEIVER.search(ast.unparse(node.func.value))
        ):
            lines.append(node.lineno)
    return lines


def test_module_settings_are_read_without_code_defaults():
    problems = []
    for path in default_scan_files():
        source = path.read_text()
        if path.suffix == ".py":
            found = python_default_reads(source)
        else:
            found = [
                number
                for number, line in enumerate(source.splitlines(), start=1)
                if SMK_DEFAULT_READ.search(line)
            ]
        problems += [f"{path.relative_to(ROOT)}:{number}" for number in found]
    assert problems == [], "module settings read with an in-code default (use settings[key]): " + ", ".join(
        problems
    )


def test_default_scan_detects_known_patterns():
    assert python_default_reads('settings.get("k", 1)\nsettings["a"].get("k", 2)\nrow.get("k", "")') == [1, 2]
    assert SMK_DEFAULT_READ.search("x = CTX.module('qc').get('k', 3)")
    assert SMK_DEFAULT_READ.search("PARAMETERS.setdefault('k', 3)")
    assert not SMK_DEFAULT_READ.search("x = CTX.module('qc').get('genomes')")


def test_ci_runs_the_local_check_script():
    """CI and developers run one command, so a local pass cannot differ from CI in what is checked."""
    workflow = (ROOT / ".github/workflows/ci.yml").read_text()
    assert "python scripts/check.py" in workflow
    assert "pytest" not in workflow.replace("requirements-dev.txt", "")
