"""Modules added as directories (``modules/<name>/``), discovered without editing core code.

A discovered module is one directory:

    modules/<name>/
      module.yaml   name, stage (one of config/stages.yaml), summary, methods (one sentence for the
                    methods draft), evidence: {level, record, next_gate}
      config.yaml   parameter template (the module's defaults; a project overrides keys of it); a step
                    that may run in chunks has ``chunks: {STEP: 1}`` here (``lib/chunks.py``)
      envs/         optional: the module's own Conda environments (``NAME.yaml`` with its
                    ``NAME.PLATFORM.pin.txt``), used as ``CTX.env("NAME")`` like the shared ones in
                    ``workflow/envs``; an environment name is unique across the repository
      rules.smk     rules inside `if CTX.enabled("<name>"):`, included like the built-in rule files,
                    so they use CTX; scripts may live in the module directory. Every rule has a log,
                    a benchmark and a pinned environment; every output is wrapped in ``ensure()``
                    (``directory()`` outputs are exempt), so Snakemake itself refuses an empty or wrong
                    product; output, log and benchmark paths come from ``CTX.result``, ``CTX.work`` and
                    ``CTX.log``, the same single place the built-in rules use (Snakemake ``pathvars``
                    would be a second one)
      skill.md      what an assistant needs to know to use the module

and, optionally:

      claims.yaml     what the module's products may and may not be taken to mean (format of
                      ``config/claims/*.yaml``; claim ids start with ``<name>.``), read by ``claims``
                      and ``audit`` with the shared ones
      databases.yaml  preparation recipes (format of ``resources/databases/registry.yaml``, with the
                      existing builders), joined to the shipped registry; a resource name is unique
      smoke.yaml      smoke-test commands for the module's own environments (format of
                      ``workflow/envs/smoke.yaml``)
      tests/          pytest files named ``test_<name>*.py``, collected by ``pytest`` with ``tests/``

A built-in module (a name discovered in the staged module manifests) may live in a directory as well: its
rules move from ``workflow/rules`` to ``modules/<name>/rules.smk`` (included at the place of its entry
in the Snakefile's rule-file list, so definition order is unchanged) and it may carry the optional files
above. Its other records stay where projects and tools read them: the parameter template in
``modules/<name>/config.yaml`` (``init`` copies it, ``config/config.yaml`` names it), the stage in
``config/stages.yaml``, the methods sentence in ``control/methods.py`` and the evidence level in
``docs/development/evidence.md``. So its directory has ``module.yaml`` (``name``, optionally ``stage``
equal to the one in ``config/stages.yaml``) and ``rules.smk``, and no ``config.yaml``.

The core reads the list from here: ``control.config.MODULES`` is the built-in modules followed by the
discovered ones, defaults come from ``config.yaml``, the stage from ``module.yaml``, the Snakefile includes
``rules.smk``, frozen releases contain ``modules/``. ``control.module_checks`` holds the conformance check
(``scripts/module_conformance.py``, run by ``scripts/check.py``). This module imports only the standard
library and PyYAML, because ``control.config`` uses it at import time.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Callable, Iterable
from functools import cache
from pathlib import Path
from typing import Any

import yaml

NAME = re.compile(r"[a-z][a-z0-9_]*\Z")
RULE = re.compile(r"^(\s*)(?:rule|checkpoint)\s+(\w+)\s*:", re.M)
SHARED_ENVS = "workflow/envs"
SHIPPED_REGISTRY = "resources/databases/registry.yaml"
# Files in workflow/envs that are not rule environments; a module may not use these names.
RESERVED_ENVS = ("controller", "smoke")
ENVIRONMENT_FILE = re.compile(r"(?:workflow/envs|modules/[^/]+/envs)/[^/]+\Z")


def module_dirs(repo: Path) -> list[Path]:
    root = Path(repo) / "modules"
    if not root.is_dir():
        return []
    return sorted(path for path in root.iterdir() if path.is_dir() and (path / "module.yaml").is_file())


def describe(directory: Path) -> dict:
    path = directory / "module.yaml"
    try:
        data = yaml.safe_load(path.read_text())
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        raise ValueError(f"Cannot read module manifest {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a mapping")
    return {**data, "dir": directory}


def builtin_names(repo: Path) -> tuple[str, ...]:
    """Find staged module declarations in their recorded presentation order."""
    repo = Path(repo)
    path = repo / "config/stages.yaml"
    example = repo / "config/config.yaml"
    historical = ()
    if example.is_file():
        template = yaml.safe_load(example.read_text())
        historical = tuple(template.get("modules", {}))
    if not path.is_file():
        return historical
    stages = yaml.safe_load(path.read_text())["stages"]
    names = [name for members in stages.values() for name in members]
    if len(set(names)) != len(names):
        raise ValueError(f"{path}: a module belongs to more than one stage")
    manifests = {module["name"]: module for module in discover(repo)}
    positions = {name: manifests.get(name, {}).get("order") for name in names}
    declared = [value for value in positions.values() if value is not None]
    if not declared and set(names) == set(historical):
        return historical
    missing = sorted(set(names) - manifests.keys())
    if missing:
        raise ValueError(f"{path}: missing module declarations for {missing}")
    if any(type(value) is not int or value < 1 for value in declared):
        raise ValueError("Module order must use positive integers")
    if len(declared) != len(set(declared)):
        raise ValueError("Module order values must be unique")
    return tuple(sorted(names, key=lambda name: (positions[name] is None, positions[name] or 0)))


def discover(repo: Path, builtin: tuple[str, ...] = ()) -> list[dict]:
    """Added modules (not in ``builtin``) in name order; a malformed directory raises with its path."""
    found = []
    for directory in module_dirs(repo):
        module = describe(directory)
        name = module.get("name")
        if name != directory.name or not NAME.match(str(name)):
            raise ValueError(f"{directory}/module.yaml: name must equal the directory name and be snake_case")
        if name not in builtin:
            found.append(module)
    return found


@cache
def archived_configuration_set(repo: Path, symbol: str) -> frozenset[str] | None:
    """Read a published literal configuration set from an earlier checkout."""
    source = repo / "workflow/scripts/control/config.py"
    if not source.is_file():
        return None
    for node in ast.parse(source.read_bytes(), filename=str(source)).body:
        if isinstance(node, ast.Assign) and isinstance(node.value, (ast.Set, ast.List, ast.Tuple)):
            if not any(isinstance(target, ast.Name) and target.id == symbol for target in node.targets):
                continue
            values = ast.literal_eval(node.value)
            if all(isinstance(name, str) and NAME.fullmatch(name) for name in values):
                return frozenset(values)
            raise ValueError(f"{source}: invalid archived configuration set {symbol}")
    return None


def archived_sample_requirements(repo: Path) -> frozenset[str] | None:
    return archived_configuration_set(repo, "SAMPLE_MODULES")


def sample_requirements(repo: Path, descriptions: list[dict], *, fallback: Iterable[str] = ()) -> set[str]:
    """Read sample requirements from the selected source layout."""
    archived = archived_sample_requirements(Path(repo))
    if archived is not None:
        return set(archived)
    declared = {
        module["name"]: module["sample_required"] for module in descriptions if "sample_required" in module
    }
    for name, required in declared.items():
        if type(required) is not bool:
            raise ValueError(f"{name}: sample_required must be true or false")
    return {name for name, required in declared.items() if required} if declared else set(fallback)


def configuration_records(descriptions: list[dict], inherited: list[dict], field: str) -> dict[str, dict]:
    """Index an owner's declared config field, using an installed record for earlier manifests."""
    return {module["name"]: module for module in [*inherited, *descriptions] if field in module}


def configured_input_names(
    repo: Path, descriptions: list[dict], shared: Iterable[str], *, fallback: Iterable[str] = ()
) -> set[str]:
    """Input keys declared by the selected layout, with archived literals intact."""
    archived = archived_configuration_set(Path(repo), "INPUTS")
    if archived is not None:
        return set(archived)
    owners = configuration_records(descriptions, [], "config_inputs")
    if not owners and fallback:
        return set(fallback)
    result = set(shared)
    for module in owners.values():
        fields = module["config_inputs"]
        if not isinstance(fields, list) or not all(
            isinstance(key, str) and NAME.fullmatch(key) for key in fields
        ):
            raise ValueError(f"{module['name']}: config_inputs must list input names")
        if "products" in fields:
            raise ValueError(
                f"{module['name']}: config_inputs cannot declare the reserved typed products key"
            )
        result.update(fields)
    return result


def legacy_module_template(repo: Path, name: str) -> Path:
    return Path(repo) / "config/modules" / f"{name}.yaml"


def module_template(repo: Path, name: str) -> Path:
    """Select an owner-local defaults file, accepting the archived layout."""
    repo = Path(repo)
    local = repo / "modules" / name / "config.yaml"
    legacy = legacy_module_template(repo, name)
    return legacy if not local.is_file() and legacy.is_file() else local


def module_templates(repo: Path) -> dict[str, Path]:
    """The selected template path of each built-in and discovered module."""
    builtin = builtin_names(repo)
    names = (*builtin, *(entry["name"] for entry in discover(repo, builtin)))
    return {name: module_template(repo, name) for name in names}


def owned_rule_declarations(repo: Path) -> list[Path]:
    """Ranked shared rule fragments placed next to their owners."""
    return sorted((Path(repo) / "modules").glob("*/*.rules.yaml"))


def all_rule_files(repo: Path) -> list[Path]:
    """Every rule file of the checkout: ``workflow/rules/*.smk``, then each module directory's
    ``rules.smk`` (built-in or added); for checks that read rule text wherever it lives."""
    repo = Path(repo)
    local = {file for directory in module_dirs(repo) for file in directory.glob("*.smk")}
    local.update((repo / "modules").glob("*/rules.smk"))
    for declaration in owned_rule_declarations(repo):
        rule = declaration.with_name(declaration.name.removesuffix(".rules.yaml") + ".smk")
        if rule.is_file():
            local.add(rule)
    return sorted((repo / "workflow/rules").glob("*.smk")) + sorted(local)


def builtin_dirs(repo: Path, builtin: tuple[str, ...]) -> dict[str, Path]:
    """Built-in module name -> its directory, for the built-in modules that live in ``modules/``."""
    return {directory.name: directory for directory in module_dirs(repo) if directory.name in builtin}


def rule_paths(repo: Path, entries: tuple[str, ...], builtin: tuple[str, ...]) -> list[Path]:
    """The Snakefile's rule files in order: ``workflow/rules/ENTRY.smk``, or ``modules/ENTRY/rules.smk``
    of the built-in module ENTRY that lives in a directory. Every such directory must be an entry, and an
    entry may not exist in both places, so each rule is defined once and in the same order as before."""
    repo, directories = Path(repo), builtin_dirs(repo, builtin)
    paths, problems = [], []
    for entry in entries:
        relative = Path(entry)
        if len(relative.parts) > 1:
            file = repo / relative
            if (
                len(relative.parts) != 3
                or relative.parts[0] != "modules"
                or ".." in relative.parts
                or relative.suffix != ".smk"
                or not file.is_file()
                or not file.resolve().is_relative_to((repo / "modules" / relative.parts[1]).resolve())
            ):
                problems.append(f"unsafe or missing module rule file {entry!r}")
            else:
                paths.append(file)
            continue
        shared, directory = repo / "workflow/rules" / f"{entry}.smk", directories.get(entry)
        own = directory / "rules.smk" if directory is not None else None
        if own is not None and own.is_file() and shared.is_file():
            problems.append(f"{entry} has rules in both {shared} and {own}")
        elif own is not None and own.is_file():
            paths.append(own)
        elif shared.is_file():
            paths.append(shared)
        else:
            problems.append(f"rule file {entry} is neither {shared} nor a built-in module directory")
    problems += [
        f"{directory}: built-in module {name} is not an entry of the Snakefile's rule-file list"
        for name, directory in directories.items()
        if name not in entries
    ]
    if problems:
        raise ValueError("; ".join(problems))
    return paths


def rule_declaration_paths(repo: Path) -> list[Path]:
    """Module manifests and per-file declarations for shared workflow rules."""
    repo = Path(repo)
    return [
        *(directory / "module.yaml" for directory in module_dirs(repo)),
        *owned_rule_declarations(repo),
        *sorted((repo / "workflow/rules").glob("*.rules.yaml")),
    ]


def declared_rule_entries(paths: Iterable[str | Path], read: Callable[[Any], str]) -> tuple[str, ...]:
    """Order ranked rule source names independently of the filesystem enumeration."""
    ranks, owners = {}, set()
    for path in paths:
        descriptor = yaml.safe_load(read(path))
        if not isinstance(descriptor, dict):
            raise ValueError(f"{path}: expected a rule declaration mapping")
        path = Path(path)
        if path.name == "module.yaml":
            if "rule_order" not in descriptor:
                continue
            owner = path.parent.name
        else:
            owner = path.name.removesuffix(".rules.yaml")
            if path.parent.parent.name == "modules":
                owner = (Path("modules") / path.parent.name / f"{owner}.smk").as_posix()
            if set(descriptor) != {"rule_order"}:
                raise ValueError(f"{path}: expected one rule_order field")
        rank = descriptor["rule_order"]
        if type(rank) is not int or rank < 1 or rank in ranks:
            raise ValueError(f"{path}: rule_order must be a unique positive integer, found {rank!r}")
        if owner in owners:
            raise ValueError(f"{path}: duplicate rule order declaration for {owner}")
        ranks[rank] = owner
        owners.add(owner)
    return tuple(ranks[rank] for rank in sorted(ranks))


def legacy_rule_entries(snakefile: str, *, required: bool = True) -> tuple[str, ...]:
    """Read the exact old inventory when opening a release that predates declarations."""
    found = re.search(r"^RULE_FILES = \((.*?)^\)", snakefile, re.M | re.S)
    if not found:
        if required:
            raise ValueError("The workflow has no rule order declarations or historical rule inventory")
        return ()
    return tuple(ast.literal_eval("(" + found.group(1) + ")"))


def ordered_rule_paths(repo: Path) -> list[Path]:
    """The actual inclusion sequence, including the unranked module tail."""
    repo = Path(repo)
    builtin = builtin_names(repo)
    snakefile = (repo / "workflow/Snakefile").read_text(encoding="utf-8")
    legacy = legacy_rule_entries(snakefile, required=False)
    entries = legacy or declared_rule_entries(rule_declaration_paths(repo), lambda path: path.read_text())
    if not entries:
        raise ValueError("The workflow has no rule order declarations or historical rule inventory")
    extra = discover(repo, builtin)
    ranked_extra = () if legacy else tuple(module["name"] for module in extra if "rule_order" in module)
    return [
        *rule_paths(repo, entries, (*builtin, *ranked_extra)),
        *(module["dir"] / "rules.smk" for module in extra if module["name"] not in ranked_extra),
    ]


def module_files(repo: Path, relative: str) -> list[Path]:
    """``modules/<name>/<relative>`` of every discovered module that has it, in name order."""
    return [directory / relative for directory in module_dirs(repo) if (directory / relative).is_file()]


def claim_files(repo: Path) -> list[Path]:
    """Claim files: ``config/claims/*.yaml``, then each discovered module's ``claims.yaml``."""
    return sorted((Path(repo) / "config/claims").glob("*.yaml")) + module_files(repo, "claims.yaml")


def environment_dirs(repo: Path) -> list[Path]:
    """Where environments live: ``workflow/envs`` and every discovered module's ``envs/``."""
    repo = Path(repo)
    found = [repo / SHARED_ENVS]
    found += [directory / "envs" for directory in module_dirs(repo) if (directory / "envs").is_dir()]
    return found


def environment_index(repo: Path) -> dict[str, Path]:
    """Environment name -> its YAML file, across the repository; a name defined twice raises."""
    index: dict[str, Path] = {}
    for directory in environment_dirs(repo):
        for path in sorted(directory.glob("*.yaml")):
            if path.stem in RESERVED_ENVS and directory != Path(repo) / SHARED_ENVS:
                raise ValueError(f"{path}: {path.stem} is a reserved name in {SHARED_ENVS}")
            if path.stem in index:
                raise ValueError(
                    f"environment {path.stem} is defined twice: {index[path.stem]} and {path}; "
                    "environment names are unique across the repository"
                )
            index[path.stem] = path
    return index


def environment_path(repo: Path, name: str, index: dict[str, Path] | None = None) -> Path:
    """YAML file of environment ``name``; an unknown name gives its place in ``workflow/envs``."""
    index = environment_index(repo) if index is None else index
    return index.get(name, Path(repo) / SHARED_ENVS / f"{name}.yaml")


def is_environment_file(relative: str) -> bool:
    """A repository-relative path of an environment YAML or pin file (shared or a module's)."""
    return bool(ENVIRONMENT_FILE.match(relative))


def rule_bodies(text: str) -> list[tuple[str, str]]:
    """(rule name, body text) for every rule in a rules file."""
    matches = list(RULE.finditer(text))
    bodies = []
    for match in matches:
        indent = len(match.group(1))
        lines = []
        for line in text[match.end() :].splitlines()[1:]:
            if line.strip() and len(line) - len(line.lstrip()) <= indent:
                break
            lines.append(line)
        bodies.append((match.group(2), "\n".join(lines)))
    return bodies
