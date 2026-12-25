"""Conformance checks of a module directory (its layout: the docstring of ``control.modules``).

``check_module`` returns the problems that keep a directory from conforming;
``scripts/module_conformance.py`` runs it over the checkout and ``control.module_release`` before a release.
"""

from __future__ import annotations

import re
from pathlib import Path

import yaml

from control.modules import (
    SHIPPED_REGISTRY,
    builtin_names,
    describe,
    environment_index,
    environment_path,
    legacy_module_template,
    module_template,
    rule_bodies,
)
from databases.registry import ResourceError, load_registry
from lib.feature_products import declared_products, declared_requirements

REQUIRED_FILES = ("module.yaml", "config.yaml", "rules.smk", "skill.md")
ENV = re.compile(r"""CTX\.env\(\s*['"]([^'"]+)['"]\s*\)""")
PATH_HELPERS = ("CTX.result(", "CTX.work(", "CTX.log(")
# Records of a built-in module that stay in one shared file, not in its module.yaml.
SHARED_RECORDS = {"methods": "workflow/scripts/control/methods.py"}


def check_module(
    directory: Path, repo: Path, stages: list[str], builtin: tuple[str, ...] | None = None
) -> list[str]:
    """Problems that keep a module directory from conforming; empty when it conforms."""
    directory, repo = Path(directory), Path(repo)
    if builtin is None:
        builtin = builtin_names(repo)
    if directory.name in builtin:
        return check_builtin_module(directory, repo)
    problems = [f"missing {name}" for name in REQUIRED_FILES if not (directory / name).is_file()]
    if problems:
        return problems
    problems = _manifest_problems(directory, stages)
    environments, unreadable = _environments(repo)
    problems += unreadable
    parameters = yaml.safe_load((directory / "config.yaml").read_text()) or {}
    if isinstance(parameters, dict):
        problems += chunk_problems(parameters)
    else:
        problems.append("config.yaml: must be a mapping of parameters")
    text = (directory / "rules.smk").read_text()
    problems += _guard_problems(directory.name, text)
    bodies = rule_bodies(text)
    if not bodies:
        problems.append("rules.smk: no rule")
    for rule, body in bodies:
        problems += [f"rule {rule}: {problem}" for problem in _rule_problems(body, repo, environments)]
    if not (directory / "skill.md").read_text().strip():
        problems.append("skill.md is empty")
    return problems + optional_file_problems(directory, repo)


def check_builtin_module(directory: Path, repo: Path) -> list[str]:
    """Problems of a built-in module's directory: it holds the rules, the rest stays in its records.

    Its rules are the existing ones, moved unchanged; they are not held to the added modules' rule
    checks here (a move does not edit them), their own tests and the evidence table cover them.
    """
    name = directory.name
    missing = [f"missing {item}" for item in ("module.yaml", "rules.smk") if not (directory / item).is_file()]
    if missing:
        return missing
    problems = _builtin_manifest_problems(describe(directory), name, Path(repo) / "config/stages.yaml")
    if (directory / "config.yaml").is_file() and legacy_module_template(repo, name).is_file():
        problems.append(f"config.yaml: defaults are also declared in config/modules/{name}.yaml")
    elif not module_template(repo, name).is_file():
        problems.append(f"config.yaml: missing parameter template for {name}")
    problems += _guard_problems(name, (directory / "rules.smk").read_text())
    return problems + _environments(repo)[1] + optional_file_problems(directory, repo)


def _manifest_problems(directory: Path, stages: list[str]) -> list[str]:
    """Problems of an added module's module.yaml."""
    module = describe(directory)
    problems = []
    if module.get("name") != directory.name:
        problems.append("module.yaml: name differs from the directory name")
    if module.get("stage") not in stages:
        problems.append(f"module.yaml: stage must be one of {stages}")
    for key in ("summary", "methods"):
        if not str(module.get(key) or "").strip():
            problems.append(f"module.yaml: {key} is empty")
    evidence = module.get("evidence") or {}
    if not isinstance(evidence, dict) or not str(evidence.get("level") or "").strip():
        problems.append("module.yaml: evidence.level is missing (the evidence record)")
    for contract in (declared_requirements, declared_products):
        try:
            contract(module)
        except ValueError as exc:
            problems.append(str(exc))
    return problems


def _builtin_manifest_problems(module: dict, name: str, stages: Path) -> list[str]:
    """Problems of a built-in module's module.yaml, against the shared record of the stages."""
    problems = []
    if module.get("name") != name:
        problems.append("module.yaml: name differs from the directory name")
    if stages.is_file():
        listed = yaml.safe_load(stages.read_text())["stages"]
        stage = next((stage for stage, members in listed.items() if name in members), None)
        if module.get("stage") not in (None, stage):
            problems.append(f"module.yaml: stage must be {stage}, as in config/stages.yaml")
    problems += [
        f"module.yaml: {key} of a built-in module is recorded in {record}, not here"
        for key, record in SHARED_RECORDS.items()
        if key in module
    ]
    if "evidence" in module:
        try:
            evidence_fields(module)
        except ValueError as exc:
            problems.append(str(exc))
    return problems


def evidence_fields(module: dict) -> dict[str, str]:
    """Read the passive verification fields of a staged module declaration."""
    evidence = module.get("evidence")
    required = {"level", "record", "next_gate"}
    if not isinstance(evidence, dict) or not required <= evidence.keys() <= required | {"execution_content"}:
        raise ValueError("module.yaml: evidence requires level, record and next_gate")
    values = {**evidence, "execution_content": evidence.get("execution_content", "")}
    if any(not isinstance(value, str) or any(c in value for c in "|\r\n") for value in values.values()):
        raise ValueError("module.yaml: evidence fields must be single-line strings without table delimiters")
    if not values["level"].strip():
        raise ValueError("module.yaml: evidence.level is empty")
    return values


def _environments(repo: Path) -> tuple[dict[str, Path], list[str]]:
    """The repository's environments by name, or none and the problem that makes them unreadable."""
    try:
        return environment_index(repo), []
    except ValueError as exc:
        return {}, [str(exc)]


def chunk_problems(parameters: dict) -> list[str]:
    """A template's ``chunks:`` mapping holds step -> 1: chunking is off by default (lib/chunks.py)."""
    chunks = parameters.get("chunks")
    if chunks is None:
        return []
    if not isinstance(chunks, dict) or not chunks:
        return ["config.yaml: chunks must map step names to chunk counts"]
    return [
        f"config.yaml: chunks.{step} must default to 1 (a project raises it), not {count!r}"
        for step, count in chunks.items()
        if count != 1 or isinstance(count, bool)
    ]


def _guard_problems(name: str, rules: str) -> list[str]:
    if re.search(rf"""^if CTX\.enabled\(\s*['"]{name}['"]\s*\)\s*:""", rules, re.M):
        return []
    return [f'rules.smk: rules must sit under `if CTX.enabled("{name}"):`']


def _rule_problems(body: str, repo: Path, environments: dict[str, Path]) -> list[str]:
    """Problems of one rule: its directives, output wrappers, path helpers and environments."""
    problems = [
        f"no {directive}:"
        for directive in ("log", "benchmark", "conda")
        if not re.search(rf"^\s*{directive}:", body, re.M)
    ]
    problems += [
        f"output not wrapped in ensure(): {entry}"
        for entry in directive_entries(body, "output")
        if "ensure(" not in entry and "directory(" not in entry
    ]
    problems += [
        f"{directive} path not from CTX.result/CTX.work/CTX.log: {entry}"
        for directive in ("output", "log", "benchmark")
        for entry in directive_entries(body, directive)
        if not any(helper in entry for helper in PATH_HELPERS)
    ]
    for env in ENV.findall(body):
        yaml_file = environment_path(repo, env, environments)
        if not yaml_file.is_file():
            problems.append(f"environment {env} does not exist")
        elif not list(yaml_file.parent.glob(f"{env}.*.pin.txt")):
            problems.append(f"environment {env} has no pin file")
    return problems


def directive_entries(body: str, directive: str) -> list[str]:
    """Entries of one directive in a rule body: its inline value, or one per line at the entries' indent."""
    lines = body.splitlines()
    for index, line in enumerate(lines):
        match = re.match(rf"^(\s*){directive}:\s*(.*)$", line)
        if not match:
            continue
        indent, inline = len(match.group(1)), match.group(2).strip()
        if inline:
            return [inline]
        block = []
        for following in lines[index + 1 :]:
            if following.strip() and len(following) - len(following.lstrip()) <= indent:
                break
            if following.strip():
                block.append(following)
        return _joined_entries(block)
    return []


def _joined_entries(block: list[str]) -> list[str]:
    """Join the lines of each multi-line entry; a closing bracket at the entry indent ends the previous one."""
    entries: list[str] = []
    entry_indent = min((len(item) - len(item.lstrip()) for item in block), default=0)
    for item in block:
        text = item.lstrip()
        if len(item) - len(text) == entry_indent and not text.startswith((")", "]", "}")):
            entries.append(item.strip())
        else:
            entries[-1] += " " + item.strip()
    return entries


def optional_file_problems(directory: Path, repo: Path) -> list[str]:
    """Problems of the optional files: claims.yaml, databases.yaml, smoke.yaml, tests/."""
    name, problems = directory.name, []
    if (directory / "claims.yaml").is_file():
        problems += _claims_problems(directory / "claims.yaml", name)
    if (directory / "smoke.yaml").is_file():
        problems += _smoke_problems(directory / "smoke.yaml")
    if (directory / "tests").is_dir():
        problems += _test_name_problems(directory / "tests", name)
    if (directory / "databases.yaml").is_file():
        problems += _registry_problems(repo)
    return problems


def _claims_problems(path: Path, name: str) -> list[str]:
    data = yaml.safe_load(path.read_text()) or {}
    items = data.get("claims") if isinstance(data, dict) else None
    if not isinstance(items, list) or not items:
        return ["claims.yaml: needs a nonempty claims list"]
    problems = []
    for item in items:
        if not isinstance(item, dict) or not all(
            str(item.get(key) or "").strip() for key in ("id", "may", "may_not")
        ):
            problems.append("claims.yaml: every claim needs id, may and may_not")
        elif not str(item["id"]).startswith(f"{name}."):
            problems.append(f"claims.yaml: claim id {item['id']} must start with {name}.")
    return problems


def _smoke_problems(path: Path) -> list[str]:
    data = yaml.safe_load(path.read_text()) or {}
    if not isinstance(data, dict) or not all(
        isinstance(commands, list) and commands and all(isinstance(c, str) for c in commands)
        for commands in data.values()
    ):
        return ["smoke.yaml: must map environment names to nonempty command lists"]
    own = {file.stem for file in (path.parent / "envs").glob("*.yaml")}
    return [f"smoke.yaml: {env} is not an environment in envs/" for env in sorted(set(data) - own)]


def _test_name_problems(tests: Path, name: str) -> list[str]:
    return [
        f"tests/{path.name}: test files are named test_{name}*.py (pytest needs unique names)"
        for path in sorted(tests.glob("test_*.py"))
        if not path.name.startswith(f"test_{name}")
    ]


def _registry_problems(repo: Path) -> list[str]:
    try:
        load_registry(Path(repo) / SHIPPED_REGISTRY)
    except (ResourceError, ValueError) as exc:
        return [f"databases.yaml: {exc}"]
    return []
