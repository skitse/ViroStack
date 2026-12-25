"""Every control-plane error carries a registered code; the docs and the CLI output follow the registry."""

import ast
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "workflow/scripts"))
from control import errors
from control.config import ConfigError
from control.identity import IdentityError
from lib.contracts import schema_registry

CONTROL = ROOT / "workflow/scripts/control"
NAMES = (
    "config",
    "identity",
    "run_identity",
    "run_records",
    "next_step",
    "profile",
    "release",
    "snapshot",
    "products",
    "diagnostics",
    "recipes",
    "status",
    "reuse",
    "reuse_source",
    "reuse_equiv",
    "reuse_table",
    "reuse_write",
    "reuse_extend",
    "reuse_routing",
    "intake",
    "preflight",
    "statcache",
    "smoke",
    "detach",
    "failures",
    "progress",
    "monitor",
    "status_schema",
    "rehearse",
    "append",
    "native",
    "stages",
    "stage_acceptance",
    "skills_install",
    "envlock",
    "intake_scan",
    "methods",
    "lock",
    "adopt",
    "sensitivity",
    "export",
    "layout_import",
    "layout_file",
    "layout_scan",
    "inspection",
)
SCOPE = [CONTROL / f"{name}.py" for name in NAMES]
SCOPE.extend(sorted((ROOT / "modules").glob("*/hooks.py")))
from control.modules import describe, module_dirs

for directory in module_dirs(ROOT):
    for file in describe(directory).get("controller_apis", {}).values():
        SCOPE.append(directory / file)
for path in tuple(SCOPE):
    if not path.is_file():
        continue
    source = path.read_text()
    if "from runpy import run_path" in source:
        for candidate in re.findall(r'"(modules/[^"\n]+\.py)"', source):
            SCOPE.append(ROOT / candidate)


SCOPE.append(ROOT / "scripts/pipeline.py")
ERROR_CLASSES = {"ConfigError", "IdentityError"}


def error_calls():
    """(file, line, code or None) for every ConfigError/IdentityError construction in scope."""
    found = []
    for path in SCOPE:
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Call) and getattr(node.func, "id", None) in ERROR_CLASSES:
                keyword = next((item.value for item in node.keywords if item.arg == "code"), None)
                code = None
                if isinstance(keyword, ast.Constant):
                    code = keyword.value
                elif (
                    isinstance(keyword, ast.Call)
                    and getattr(keyword.func, "id", None) == "getattr"
                    and len(keyword.args) == 3
                    and isinstance(keyword.args[1], ast.Constant)
                    and keyword.args[1].value == "code"
                    and isinstance(keyword.args[2], ast.Constant)
                ):
                    code = keyword.args[2].value
                found.append((path.name, node.lineno, code))
    found.extend(
        (kind, "binding_error_code", schema["binding_error_code"])
        for kind, schema in schema_registry(ROOT / "schemas").items()
        if "binding_error_code" in schema
    )
    return found


def test_every_error_names_a_registered_code():
    problems = [f"{name}:{line}" for name, line, code in error_calls() if code not in errors.REGISTRY]
    assert problems == []


def test_every_registered_code_is_used():
    used = {code for _, _, code in error_calls()}
    assert set(errors.REGISTRY) - used == set()


def test_registry_is_well_formed():
    assert len(errors.REGISTRY) > 20
    for code, info in errors.REGISTRY.items():
        assert len(code) == 6 and code[:3].isalpha() and code[3:].isdigit()
        assert info.title and info.next_step


def test_checked_in_docs_equal_generated():
    assert (ROOT / "docs/usage/errors.md").read_text() == errors.render_markdown()


def test_error_classes_stay_value_errors_and_carry_code():
    for cls in (ConfigError, IdentityError):
        exc = cls("boom", code="CFG001", next_step="do x")
        assert isinstance(exc, ValueError) and str(exc) == "boom"
        assert (exc.code, exc.next_step) == ("CFG001", "do x")
        assert cls("plain").code is None


def load_pipeline():
    spec = importlib.util.spec_from_file_location("pipeline_errors", ROOT / "scripts/pipeline.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_pipeline_prints_error_next_and_docs_for_unsupported_schema(tmp_path, capsys):
    pipeline = load_pipeline()
    config = tmp_path / "config.yaml"
    config.write_text("schema_version: 2\n")
    assert pipeline.main(["check", "--config", str(config)]) == 2
    lines = capsys.readouterr().err.splitlines()
    assert lines[0].startswith("ERROR [CFG007]: schema_version must be 1")
    assert lines[1].startswith("NEXT: ") and "schema_version: 1" in lines[1]
    assert lines[2] == "DOCS: docs/usage/errors.md#cfg007"


def test_removed_migrate_command_explains_itself(capsys):
    assert load_pipeline().main(["migrate", "--config", "x"]) == 2
    assert "migrate was removed" in capsys.readouterr().err


def test_pipeline_prints_three_lines_for_missing_resources(tmp_path, monkeypatch, capsys):
    pipeline = load_pipeline()
    config = tmp_path / "config.yaml"
    config.write_text("{}")
    monkeypatch.setattr(
        pipeline,
        "inspect_configuration",
        lambda source, args: (object(), {"missing_paths": ["/absent/checkv"]}),
    )
    assert pipeline.main(["run", "--config", str(config)]) == 2
    err = capsys.readouterr().err.splitlines()
    assert err[0].startswith("ERROR [RES005]:") and "/absent/checkv" in "\n".join(err)
    next_line = next(line for line in err if line.startswith("NEXT: "))
    assert f"check --config {config.resolve()}" in next_line
    assert err[-1] == "DOCS: docs/usage/errors.md#res005"


def test_uncoded_error_still_gets_next_and_docs():
    lines = errors.render_error(ValueError("odd"))
    assert lines[0] == "ERROR: odd"
    assert lines[1].startswith("NEXT: ask the user") and lines[2].startswith("DOCS:")


def test_run_placeholder_is_filled_in_next_step(tmp_path):
    lines = errors.render_error(IdentityError("held", code="IDN004"), run=tmp_path)
    assert f"status --run {tmp_path}" in lines[1]


@pytest.mark.parametrize("path", [CONTROL / "errors.py", ROOT / "scripts/generate_error_docs.py"])
def test_new_files_have_no_long_lines(path):
    assert [n for n, line in enumerate(path.read_text().splitlines(), 1) if len(line) > 110] == []
