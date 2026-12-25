"""Guard the central workflow against new dependencies on individual modules or tools."""

import ast
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VOCABULARY = "tests/core-name-vocabulary.json"
ALLOWLIST = "tests/core-name-allowlist.json"
CORE = ("workflow/scripts/control", "workflow/scripts/lib", "scripts")
CORE_FILES = ("workflow/Snakefile", "workflow/rules/common.smk")
CODE_SUFFIXES = {".py", ".smk", ".sh", ".yaml", ".yml", ".json"}
# Only scenario definitions are test fixtures, although the runner is in scripts/.
PLAN_FIXTURE = "scripts/plan_fingerprint.py"
SCENARIO_DECLARATIONS = {
    "ALONE_PARAMETERS",
    "alone_scenarios",
    "combination_scenarios",
    "verified_scenarios",
    "recipe_scenarios",
    "scenarios",
}


def source_files(root):
    for name in CORE_FILES:
        path = root / name
        if path.is_file():
            yield path
    for directory in CORE:
        for path in sorted((root / directory).rglob("*")):
            if not path.is_file() or path.suffix not in CODE_SUFFIXES or "__pycache__" in path.parts:
                continue
            yield path


def core_text(source, relative):
    if relative != PLAN_FIXTURE:
        return source
    lines = source.splitlines(keepends=True)
    for node in ast.parse(source).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            names = {node.name}
        elif isinstance(node, ast.Assign):
            names = {target.id for target in node.targets if isinstance(target, ast.Name)}
        else:
            continue
        if names & SCENARIO_DECLARATIONS:
            lines[node.lineno - 1 : node.end_lineno] = ["\n"] * (node.end_lineno - node.lineno + 1)
    return "".join(lines)


# A generic display report is used by many controllers. Treat it as the module
# name when the code addresses a literal name, directory, or Snakemake rule.
REPORT_REFERENCE = re.compile(
    r"""(?P<quote>["'])report(?P=quote)|(?:/|["'])report/|^\s*(?:rule|checkpoint)\s+report\s*:""",
    re.IGNORECASE | re.MULTILINE,
)


def scan(root, vocabulary):
    names = set(vocabulary)
    names.update(path.parent.name for path in (root / "modules").glob("*/module.yaml"))
    report_module = "report" in names
    names.discard("report")
    ordered = sorted(names, key=lambda name: (-len(name), name))
    pattern = re.compile(
        r"(?<![a-z0-9])(?:" + "|".join(re.escape(name) for name in ordered) + r")(?![a-z0-9])",
        re.IGNORECASE | re.ASCII,
    )
    matches = {}
    for path in source_files(root):
        relative = path.relative_to(root).as_posix()
        source = core_text(path.read_text(encoding="utf-8"), relative)
        hits = Counter(hit.group().lower() for hit in pattern.finditer(source)) if ordered else Counter()
        if report_module and (references := len(REPORT_REFERENCE.findall(source))):
            hits["report"] = references
        if hits:
            matches[relative] = dict(sorted(hits.items()))
    return dict(sorted(matches.items()))


def load(path):
    return json.loads(path.read_text())


def test_core_code_has_no_new_module_or_tool_references():
    current = scan(ROOT, load(ROOT / VOCABULARY))
    allowed = load(ROOT / ALLOWLIST)
    exceeded = {
        path: {name: number for name, number in names.items() if number > allowed.get(path, {}).get(name, 0)}
        for path, names in current.items()
    }
    exceeded = {path: names for path, names in exceeded.items() if names}
    assert not exceeded, "New domain names in core:\n" + json.dumps(exceeded, indent=2, sort_keys=True)


def test_core_name_scan_tracks_literals_and_compound_identifiers(tmp_path):
    core = tmp_path / "workflow/scripts/control"
    core.mkdir(parents=True)
    (core / "example.py").write_text('scheme = "GENOMAD"; check_genomad_manifest = "genomadlike"\n')
    assert scan(tmp_path, ["genomad"]) == {"workflow/scripts/control/example.py": {"genomad": 2}}


def test_core_name_scan_exempts_only_plan_scenario_declarations(tmp_path):
    location = tmp_path / PLAN_FIXTURE
    location.parent.mkdir()
    location.write_text('def scenarios():\n    return {"genomad": {}}\nname = "genomad"\n')
    assert scan(tmp_path, ["genomad"]) == {PLAN_FIXTURE: {"genomad": 1}}


def test_core_scan_counts_literal_module_addresses_without_ordinary_reports(tmp_path):
    path = tmp_path / "workflow/scripts/control/example.py"
    path.parent.mkdir(parents=True)
    path.write_text(
        "def report(payload):\n"
        '    return f"Status report: {payload}"\n'
        'enabled = Context.enabled("report")\n'
        'target = "results/report/index.html"\n'
    )
    assert scan(tmp_path, ["report"]) == {"workflow/scripts/control/example.py": {"report": 2}}


if __name__ == "__main__":
    source, vocabulary = map(Path, sys.argv[1:])
    print(json.dumps(scan(source, load(vocabulary)), indent=2, sort_keys=True))
