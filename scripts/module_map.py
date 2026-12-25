#!/usr/bin/env python3
"""Generate docs/development/module-map.md: module name -> every file that implements it.

Everything is derived from the repository text, nothing is hand-listed:

* A *chunk* is one top-level (indent 0) statement of a ``.smk`` file with its indented body.
  A chunk whose ``if`` header names exactly one ``CTX.enabled('<module>')`` is owned by that
  module; every ``rule`` inside it belongs to the module. Other chunks holding rules are
  "shared rules"; the guard modules named in their header (directly, through a tuple or
  variable assigned in the same file) are cross-referenced.
* Inside a chunk, literal arguments of ``CTX.script`` / ``CTX.env`` / ``CTX.db`` /
  ``CTX.require_db`` / ``CTX.result`` are collected. Module-level ``NAME = ...CTX.script('x')``
  assignments of the same file count when the chunk mentions ``NAME``.
* Scripts additionally pull in local helpers found by parsing their ``import`` statements
  (``ast``), searched in the script's directory, directories it adds to ``sys.path`` and
  ``workflow/scripts``. Helpers are transitive. Each module also owns the Python files beside
  its manifest and under its ``scripts/`` directory. Other module files named by literal
  repository paths are listed where referenced.
* A non-literal argument is resolved only in three forms, each listed under "Resolved from
  literals": a subscript of a literal dict assigned in the same chunk (``CTX.env(_envs[wc.tool])``
  -> every value, including declared additions to the owning rule map); a ``CTX.db`` argument
  built from a loop over the module's tool selection
  (``for tool in _call_tools``) -> its string literals and the template's ``tools`` keys that are
  registry resources; an f-string ``CTX.script`` with a literal directory -> every script there.
* Tests are matched by grep: the quoted module name, its config template, or a script path
  (``dir/file.py``, a quoted ``'dir'/'file.py'`` pair, or a repository-unique file stem).

Anything that cannot be resolved from literals is listed under "Not statically resolved"
instead of being guessed.
"""

from __future__ import annotations

import ast
import re
import sys
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "workflow/scripts"))
from control.config import MODULES  # noqa: E402
from control.modules import all_rule_files, discover, environment_path, module_template  # noqa: E402

TARGET = REPO / "docs/development/module-map.md"
SCRIPTS = REPO / "workflow/scripts"
MODULE_DIRS = REPO / "modules"
LITERAL = r"""(['"])([^'"{}\n]+)\1"""
ENABLED = re.compile(r"""enabled\(\s*['"](\w+)['"]\s*\)""")
KNOWN_CTX = {"enabled", "module", "script", "env", "db", "require_db", "result", "work", "log", "data_path"}
SECTION = re.compile(r"^(\s*)(input|output|params|log|conda|shell|run|resources|threads|benchmark):")


@dataclass
class Chunk:
    file: str
    header: str
    lines: list[str]

    @property
    def text(self) -> str:
        return "\n".join(self.lines)


@dataclass
class Entry:
    """Everything found for one module, or for one shared chunk."""

    rules: dict[str, list[str]] = field(default_factory=dict)
    scripts: set[str] = field(default_factory=set)
    local: set[str] = field(default_factory=set)  # repository-relative files of module directories
    owned: set[str] = field(default_factory=set)  # inventory; not necessarily executed by the rules
    envs: set[str] = field(default_factory=set)
    dbs: set[str] = field(default_factory=set)
    results: set[str] = field(default_factory=set)
    foreign: set[str] = field(default_factory=set)
    helpers: set[str] = field(default_factory=set)
    ctx_helpers: set[str] = field(default_factory=set)
    unresolved: set[str] = field(default_factory=set)
    resolved: set[str] = field(default_factory=set)
    shared_gated: list[str] = field(default_factory=list)


def rule_files() -> list[Path]:
    paths = all_rule_files(REPO)
    extra = [REPO / "workflow/Snakefile", REPO / "workflow/DatabaseSnakefile"]
    return paths + [p for p in extra if p.is_file()]


def split_chunks(path: Path, root: Path = REPO) -> tuple[list[Chunk], dict[str, str]]:
    """Return top-level chunks and ``NAME = ...`` assignment texts of one rule file under ``root``."""
    chunks: list[Chunk] = []
    current: Chunk | None = None
    relative = str(path.relative_to(root))
    for line in path.read_text().splitlines():
        top = bool(line.strip()) and not line[0].isspace() and not line.startswith(("#", ")", "]", "}"))
        continuation = top and re.match(r"(elif|else)\b", line) is not None
        if top and not continuation:
            current = Chunk(relative, line, [line])
            chunks.append(current)
        elif current is not None:
            current.lines.append(line)
    assigned = {}
    for chunk in chunks:
        match = re.match(r"([A-Za-z_]\w*)\s*=", chunk.header)
        if match:
            assigned[match.group(1)] = chunk.text
    return chunks, assigned


def header_guards(chunk: Chunk, assigned: dict[str, str]) -> tuple[str | None, list[str]]:
    """Owner module (single positive literal guard) and every module the guard mentions."""
    if not re.match(r"if\b", chunk.header):
        return None, []
    named = ENABLED.findall(chunk.header)
    negated = "not CTX.enabled" in chunk.header or " or " in chunk.header or "any(" in chunk.header
    mentioned = list(named)
    for word in set(re.findall(r"[A-Za-z_]\w*", chunk.header)):
        if word in assigned and not assigned[word].startswith(chunk.header):
            body = assigned[word]
            mentioned += ENABLED.findall(body)
            mentioned += [m for m in re.findall(r"""['"](\w+)['"]""", body) if m in MODULES]
    mentioned = sorted(set(mentioned) & set(MODULES))
    if len(set(named)) == 1 and not negated:
        return named[0], mentioned
    return None, mentioned


def chunk_code(chunk: Chunk) -> str:
    """A chunk's text without its trailing blank and comment-only lines (they separate blocks)."""
    lines = list(chunk.lines)
    while lines and (not lines[-1].strip() or lines[-1].lstrip().startswith("#")):
        lines.pop()
    return "\n".join(lines)


def rule_code(root: Path, module: str) -> tuple[list[str], set[str], set[str]]:
    """The rule code of ``module`` in the checkout or frozen release ``root``, for the reuse check.

    Returns the texts of the chunks the module owns (single positive guard), in file order; the texts of
    the other unowned chunks (docstring, imports, shared code) of the files that hold them; and the texts
    of every unowned chunk of ``root``. Chunks owned by other modules are left out, so a module's code is
    its own blocks and the shared code next to them, wherever the files are. A shared block whose guard
    names the module (such as the MAG setup, guarded by ``any(...)`` over a tuple that lists it) counts as
    the module's shared code in any file, together with the assignments its guard reads.
    """
    own: list[str] = []
    beside: set[str] = set()
    everywhere: set[str] = set()
    for path in all_rule_files(root):
        chunks, assigned = split_chunks(path, root)
        guarded = [(chunk, *header_guards(chunk, assigned)) for chunk in chunks]
        unowned = {chunk_code(chunk) for chunk, owner, _ in guarded if owner is None}
        everywhere |= unowned
        mine = [chunk_code(chunk) for chunk, owner, _ in guarded if owner == module]
        if mine:
            own += mine
            beside |= unowned
        for chunk, owner, mentioned in guarded:
            if owner is None and module in mentioned:
                beside.add(chunk_code(chunk))
                for word in set(re.findall(r"[A-Za-z_]\w*", chunk.header)) & set(assigned):
                    beside |= {chunk_code(c) for c in chunks if c.text == assigned[word]}
    return own, beside, everywhere


def rules_in(chunk: Chunk) -> list[tuple[str, list[str]]]:
    """``(rule name, body lines)`` for every rule/checkpoint, at any indentation."""
    found = []
    lines = chunk.lines
    for index, line in enumerate(lines):
        match = re.match(r"(\s*)(?:rule|checkpoint)\s+(\w+)\s*:", line)
        if not match:
            continue
        indent = len(match.group(1))
        body = []
        for follow in lines[index + 1 :]:
            if follow.strip() and len(follow) - len(follow.lstrip()) <= indent:
                break
            body.append(follow)
        found.append((match.group(2), body))
    return found


@cache
def declared_rule_mappings(repo: Path, owner: str | None) -> dict[str, dict[str, str]]:
    """Read literal additions published by module owners for a shared rule."""
    additions: dict[str, dict[str, str]] = {}
    if owner is None:
        return additions
    for module in discover(repo):
        for name, values in module.get("rule_mappings", {}).get(owner, {}).items():
            if not isinstance(values, dict) or not all(
                isinstance(key, str) and isinstance(value, str) for key, value in values.items()
            ):
                raise ValueError(f"{module['name']}: {name} must map wildcard strings to resource names")
            current = additions.get(name, {})
            if any(key in current and current[key] != value for key, value in values.items()):
                raise ValueError(f"{module['name']}: conflicting additions to {owner}.{name}")
            additions[name] = current | values
    return additions


def literal_mappings(text: str, owner: str | None = None) -> dict[str, dict[str, str]]:
    """Literal dict assignments in a chunk, with declared additions for the same owner."""
    found: dict[str, dict[str, str]] = {}
    for match in re.finditer(r"^\s*([A-Za-z_]\w*)\s*=\s*\{", text, flags=re.M):
        start = match.end() - 1
        depth = 0
        for index in range(start, len(text)):
            depth += {"{": 1, "}": -1}.get(text[index], 0)
            if depth == 0:
                break
        try:
            value = ast.literal_eval(text[start : index + 1])
        except (ValueError, SyntaxError):
            continue
        if isinstance(value, dict) and all(
            isinstance(k, str) and isinstance(v, str) for k, v in value.items()
        ):
            found[match.group(1)] = value
    for name, additions in declared_rule_mappings(REPO, owner).items():
        if name in found:
            if any(key in found[name] and found[name][key] != value for key, value in additions.items()):
                raise ValueError(f"Conflicting resource names in {owner}.{name}")
            found[name].update(additions)
    return found


SUBSCRIPT = re.compile(r"\s*([A-Za-z_]\w*)\[\s*([^\]]+?)\s*\]\s*")
NOT_NAMES = {"if", "else", "and", "or", "not", "in", "is", "None", "True", "False"}


def registry_names() -> set[str]:
    from databases.manage import load_registry  # with the recipes of module directories

    return set(load_registry(REPO / "resources/databases/registry.yaml"))


def template_tools(owner: str | None) -> set[str]:
    if owner is None:
        return set()
    import yaml

    template = yaml.safe_load((REPO / config_templates()[owner]).read_text()) or {}
    return set(template.get("tools") or {}) if isinstance(template.get("tools"), dict) else set()


def resolve_call(kind: str, call: str, text: str, owner: str | None) -> set[str] | None:
    """Candidate values of one non-literal CTX call, or None when it cannot be read from literals."""
    subscript = SUBSCRIPT.fullmatch(call)
    if kind in {"env", "db"} and subscript:
        mapping = literal_mappings(text, owner).get(subscript.group(1))
        if mapping is not None:
            return set(mapping.values())
    if kind == "db":
        names = set(re.findall(r"[A-Za-z_]\w*", re.sub(LITERAL, "", call))) - NOT_NAMES
        tool_loop = all(re.search(rf"\bfor\s+{name}\s+in\s+\w*tools\b", text) for name in names)
        if names and tool_loop and '["tools"]' in text:
            literals = {value for _, value in re.findall(LITERAL, call)}
            candidates = (literals | template_tools(owner)) & registry_names()
            return candidates or None
    if kind == "script":
        prefix = re.fullmatch(r"""\s*f(['"])([\w/]+)/\{.*\1\s*""", call)
        if prefix and (SCRIPTS / prefix.group(2)).is_dir():
            directory = SCRIPTS / prefix.group(2)
            return {str(path.relative_to(SCRIPTS)) for path in directory.glob("*.py")} or None
    return None


def collect_computed_refs(text: str, owner: str | None, entry: Entry) -> None:
    """Non-literal ``CTX.script/env/db`` arguments: resolved to candidates, or listed as unresolved."""
    targets = {"script": entry.scripts, "env": entry.envs, "db": entry.dbs}
    for kind, target in targets.items():
        method = "(?:db|require_db)" if kind == "db" else kind
        for call in re.findall(r"CTX\." + method + r"\(\s*((?:[^()]|\([^()]*\))*)\)", text):
            if re.fullmatch(r"\s*" + LITERAL + r"\s*", call):
                continue
            candidates = resolve_call(kind, call, text, owner)
            if candidates is None:
                entry.unresolved.add(f"CTX.{kind}({call.strip()})")
            else:
                target.update(candidates)
                entry.resolved.add(f"CTX.{kind}({call.strip()}) -> {', '.join(sorted(candidates))}")


def collect_results(text: str, owner: str | None, entry: Entry) -> None:
    """``CTX.result('module', 'first/part', ...)``: the module's own results, or another module's."""
    for module, rest in re.findall(r"""CTX\.result\(\s*['"](\w+)['"]\s*((?:,[^)]*)?)\)""", text):
        first = re.match(r"""\s*,\s*['"]([^'"]*)['"]""", rest)
        if not first:
            entry.unresolved.add(f"CTX.result('{module}', <non-literal first path part>, ...)")
        elif module == owner:
            entry.results.add(first.group(1))
        else:
            entry.foreign.add(f"{module}/{first.group(1)}")


def collect_path_refs(text: str, entry: Entry) -> None:
    """Python files a chunk names by repository path, or imports from a ``workflow/scripts`` directory."""
    for path in re.findall(r"(?<![\w/])(modules/\w+/[\w./-]+?\.py)\b", text):
        if (REPO / path).is_file():
            entry.local.add(path)
    imported = re.findall(r"^\s*(?:from|import)\s+(\w+)", text, flags=re.M)
    for directory in re.findall(r"workflow/scripts/([\w/]+)(?![\w/.])", text):
        entry.scripts.update(
            f"{directory}/{name}.py" for name in imported if (SCRIPTS / directory / f"{name}.py").is_file()
        )


def collect_refs(text: str, owner: str | None, entry: Entry) -> None:
    entry.scripts.update(name for _, name in re.findall(r"CTX\.script\(\s*" + LITERAL + r"\s*\)", text))
    entry.envs.update(name for _, name in re.findall(r"CTX\.env\(\s*" + LITERAL + r"\s*\)", text))
    entry.dbs.update(
        name for _, name in re.findall(r"CTX\.(?:db|require_db)\(\s*" + LITERAL + r"\s*\)", text)
    )
    collect_computed_refs(text, owner, entry)
    collect_results(text, owner, entry)
    entry.ctx_helpers.update(set(re.findall(r"CTX\.(\w+)\(", text)) - KNOWN_CTX)
    collect_path_refs(text, entry)


def conda_section(body: list[str]) -> str:
    """Text of a rule's ``conda:`` directive (the lines indented under it)."""
    for index, line in enumerate(body):
        match = re.match(r"(\s*)conda:\s*(.*)$", line)
        if not match:
            continue
        indent = len(match.group(1))
        lines = [match.group(2)]
        for follow in body[index + 1 :]:
            if follow.strip() and len(follow) - len(follow.lstrip()) <= indent:
                break
            lines.append(follow)
        return "\n".join(lines)
    return ""


def directive_environments(directive: str, mappings: dict[str, dict[str, str]]) -> dict:
    """One ``conda:`` directive as ``rule_environments`` describes it."""
    entry: dict = {
        "names": sorted(name for _, name in re.findall(r"CTX\.env\(\s*" + LITERAL + r"\s*\)", directive)),
        "mappings": [],
    }
    unresolved: list[str] = []
    for call in re.findall(r"CTX\.env\(\s*([^)]*)\)", directive):
        if re.fullmatch(r"\s*" + LITERAL + r"\s*", call):
            continue
        subscript = SUBSCRIPT.fullmatch(call)
        if subscript and subscript.group(1) in mappings:
            key = re.fullmatch(r"(?:wc|wildcards)\.(\w+)", subscript.group(2))
            entry["mappings"].append(
                {"values": mappings[subscript.group(1)], "wildcard": key.group(1) if key else None}
            )
        else:
            unresolved.append(call.strip())
    if not entry["names"] and not entry["mappings"] and not unresolved:
        unresolved.append(directive.strip())
    if unresolved:
        entry["unresolved"] = unresolved
    return entry


def rule_environments() -> dict[str, dict]:
    """Rule -> environments of its ``conda:`` directive, for rules of the analysis workflow.

    ``names`` are literal ``CTX.env('x')`` arguments; ``mappings`` are ``CTX.env(D[key])`` with a
    literal dict ``D``: ``wildcard`` names the job wildcard used as key (None: any value applies).
    ``unresolved`` lists anything else, so a caller can refuse to guess.
    """
    found: dict[str, dict] = {}
    for path in rule_files():
        if path.name == "DatabaseSnakefile":
            continue
        chunks, assigned = split_chunks(path)
        for chunk in chunks:
            owner, _ = header_guards(chunk, assigned)
            mappings = literal_mappings(chunk.text, owner)
            for rule, body in rules_in(chunk):
                directive = conda_section(body)
                if not directive.strip():
                    continue
                entry = directive_environments(directive, mappings)
                if rule in found and found[rule] != entry:
                    raise ValueError(f"rule {rule} is defined twice with different environments")
                found[rule] = entry
    return found


def file_scripts(assigned: dict[str, str], text: str) -> set[str]:
    """Scripts bound to module-level names (``EXT_SCRIPT = CTX.script(...)``) used in ``text``."""
    found: set[str] = set()
    for name, body in assigned.items():
        if re.search(r"\b" + re.escape(name) + r"\b", text) and "CTX.script(" in body:
            found.update(n for _, n in re.findall(r"CTX\.script\(\s*" + LITERAL + r"\s*\)", body))
    return found


def add_chunk(entry: Entry, chunk: Chunk, assigned: dict[str, str], owner: str | None) -> None:
    names = [name for name, _ in rules_in(chunk)]
    if not names:
        return
    entry.rules[chunk.file] = [*entry.rules.get(chunk.file, []), *names]
    collect_refs(chunk.text, owner, entry)
    entry.scripts |= file_scripts(assigned, chunk.text)


def is_local_code(path: Path) -> bool:
    """A repository Python file whose imports are followed: under workflow/scripts or modules/."""
    return SCRIPTS in path.parents or MODULE_DIRS in path.parents


def import_roots(path: Path, source: str, tree: ast.Module) -> list[Path]:
    """Directories a script's imports are looked up in, besides those Python itself searches."""
    roots = [path.parent, SCRIPTS]
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign) or not any(
            isinstance(target, ast.Name) and target.id == "_SOURCE_CONTEXT" for target in node.targets
        ):
            continue
        if isinstance(node.value, ast.BinOp) and isinstance(node.value.right, ast.Constant):
            name = node.value.right.value
            if isinstance(name, str) and name.startswith("workflow/scripts/"):
                context = (REPO / name).resolve()
                if context.is_relative_to(SCRIPTS):
                    roots.append(context.parent)
    return roots + [path.parent.parent / d for d in re.findall(r"parents\[1\]\s*/\s*['\"](\w+)['\"]", source)]


def imported_names(tree: ast.Module) -> list[str]:
    """Dotted names of every absolute import, with each ``from`` item also as MODULE.ITEM."""
    names: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.append(node.module)
            names += [f"{node.module}.{alias.name}" for alias in node.names]
    return names


def literal_calls(tree: ast.Module, function: str) -> Iterator[list[str | None]]:
    """Arguments after the first of each call ``function(root, ...)``; None for a non-literal one."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == function:
            yield [
                argument.value
                if isinstance(argument, ast.Constant) and isinstance(argument.value, str)
                else None
                for argument in node.args[1:]
            ]


def named_module_files(path: Path, tree: ast.Module) -> set[Path]:
    """Files under ``modules/`` a script names by literal path.

    Owner-local readers can be loaded by path from an installed workflow. Their source still belongs to
    the execution inventory, just like an import.
    """
    found = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Constant) or not isinstance(node.value, str):
            continue
        if node.value.startswith("modules/") and node.value.endswith(".py"):
            candidate = (REPO / node.value).resolve()
            if candidate.is_relative_to(MODULE_DIRS) and candidate.is_file() and candidate != path:
                found.add(candidate)
    return found


def declared_python_targets(path: Path, tree: ast.Module, names: list[str]) -> set[Path]:
    """Implementations reached through ``lib.declared_python`` (python-apis.json of a module)."""
    found: set[Path] = set()
    if "lib.declared_python.load_owner" in names and path.is_relative_to(SCRIPTS):
        from lib.declared_python import owner_declaration

        name = ".".join(path.relative_to(SCRIPTS).with_suffix("").parts)
        found.update(owner_declaration(REPO, name))
    if "lib.declared_python.owner_declarations" in names:
        from lib.declared_python import owner_declarations

        for values in literal_calls(tree, "owner_declarations"):
            if 1 <= len(values) <= 2 and None not in values:
                for declaration, entry in owner_declarations(REPO, *values):
                    found.update((declaration, entry))
    return found


def owner_data_targets(tree: ast.Module, names: list[str]) -> set[Path]:
    """Manifests and implementations read through ``control.owner_declarations``."""
    found: set[Path] = set()
    if "control.owner_declarations.ordered_owner_data" in names:
        from control.owner_declarations import ordered_owner_data

        for values in literal_calls(tree, "ordered_owner_data"):
            if values and values[0] is not None:
                for owner, _ in ordered_owner_data(REPO, values[0]).values():
                    found.add(MODULE_DIRS / owner / "module.yaml")
    if "control.owner_declarations.ordered_owner_sources" in names:
        from control.owner_declarations import ordered_owner_sources

        for values in literal_calls(tree, "ordered_owner_sources"):
            if len(values) == 2 and None not in values:
                for _, _, manifest, entry in ordered_owner_sources(REPO, *values):
                    found.update((manifest, entry))
    return found


def controller_api_targets(tree: ast.Module) -> set[Path]:
    """Implementations and manifests of the controller APIs a script loads by name (``load_api``)."""
    api_names = {values[0] for values in literal_calls(tree, "load_api") if values and values[0] is not None}
    if not api_names:
        return set()
    from control.modules import describe, module_dirs

    found: set[Path] = set()
    for directory in module_dirs(REPO):
        for name, relative in describe(directory).get("controller_apis", {}).items():
            if name not in api_names:
                continue
            candidate = (directory / relative).resolve()
            if candidate.is_relative_to(directory.resolve()) and candidate.is_file():
                found.update((candidate, directory / "module.yaml"))
    return found


def import_targets(path: Path) -> set[Path]:
    """Local files (``workflow/scripts``, ``modules/``) imported by one script.

    Best effort; see the module docstring.
    """
    source = path.read_text()
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return set()
    names = imported_names(tree)
    found = named_module_files(path, tree)
    found |= declared_python_targets(path, tree, names)
    found |= owner_data_targets(tree, names)
    found |= controller_api_targets(tree)
    roots = import_roots(path, source, tree)
    for name in names:
        parts = name.split(".")
        for root in roots:
            for candidate in (root.joinpath(*parts).with_suffix(".py"), root.joinpath(*parts, "__init__.py")):
                if candidate.is_file() and is_local_code(candidate) and candidate != path:
                    found.add(candidate)
    return found


def import_closure(files: set[Path]) -> set[Path]:
    """``files`` and every local file they import, transitively."""
    seen = set(files)
    frontier = list(files)
    while frontier:
        for target in import_targets(frontier.pop()):
            if target not in seen:
                seen.add(target)
                frontier.append(target)
    return seen


def repo_helper_closure(paths: set[str]) -> set[str]:
    """Local helpers imported, transitively, by repository-relative Python files.

    Works wherever the scripts live (``workflow/scripts`` or a module directory), so a script that moves
    keeps its helpers. Returns repository-relative paths, without the given ones.
    """
    seen = import_closure({REPO / p for p in paths if (REPO / p).is_file()})
    return {str(p.relative_to(REPO)) for p in seen} - set(paths)


def helper_closure(scripts: set[str]) -> set[str]:
    seen = import_closure({SCRIPTS / s for s in scripts if (SCRIPTS / s).is_file()})
    return {str(p.relative_to(SCRIPTS)) for p in seen if p.is_relative_to(SCRIPTS)} - scripts


def test_hits(
    tests: dict[str, str], module: str | None, files: set[str], config_path: str | None, rules: set[str]
) -> tuple[list[str], list[str]]:
    """Return (tests tied to scripts/template/rules, tests that only quote the module name)."""
    stems: dict[str, int] = {}
    for path in SCRIPTS.rglob("*.py"):
        stems[path.stem] = stems.get(path.stem, 0) + 1
    strong: list[str] = []
    weak: list[str] = []
    for name, text in tests.items():
        named = bool(module) and (re.search(rf"""['"]{re.escape(module)}['"]""", text) is not None)
        found = bool(config_path and config_path in text)
        found = found or any(re.search(rf"\b{re.escape(rule)}\b", text) for rule in rules - {"all"})
        for rel in files:
            directory, _, base = rel.rpartition("/")
            stem = Path(base).stem
            quoted = rf"""['"]{re.escape(directory)}['"]\s*/\s*['"]{re.escape(base)}['"]"""
            pair = quoted if directory else None
            unique = not rel.startswith("modules/") and stems.get(stem, 0) == 1 and stem != "__init__"
            words = rf"(?:import|from)\s+(?:\w+\.)*{re.escape(stem)}\b|\b{re.escape(stem)}\.py\b"
            found = found or rel in text or bool(pair and re.search(pair, text))
            found = found or bool(unique and re.search(words, text))
        if found:
            strong.append(name)
        elif named:
            weak.append(name)
    return sorted(strong), sorted(weak)


def config_templates() -> dict[str, str]:
    return {name: module_template(REPO, name).relative_to(REPO).as_posix() for name in MODULES}


def analyse() -> tuple[dict[str, Entry], list[tuple[Chunk, Entry, list[str]]], dict[str, Entry]]:
    """Per-module entries, shared chunks (chunk, entry, guard modules) and files per module."""
    modules = {name: Entry() for name in MODULES}
    for name, entry in modules.items():
        directory = MODULE_DIRS / name
        sources = [*directory.glob("*.py"), *(directory / "scripts").rglob("*.py")]
        entry.owned.update(path.relative_to(REPO).as_posix() for path in sources if path.is_file())
    shared: list[tuple[Chunk, Entry, list[str]]] = []
    for path in rule_files():
        chunks, assigned = split_chunks(path)
        for chunk in chunks:
            owner, mentioned = header_guards(chunk, assigned)
            if owner in modules:
                add_chunk(modules[owner], chunk, assigned, owner)
            elif rules_in(chunk):
                entry = Entry()
                add_chunk(entry, chunk, assigned, None)
                shared.append((chunk, entry, mentioned))
                for name in mentioned:
                    names = ", ".join(n for n, _ in rules_in(chunk))
                    modules[name].shared_gated.append(f"{chunk.file}: {names}")
    return modules, shared, modules


def code(items: Iterable[str]) -> str:
    return ", ".join(f"`{item}`" for item in sorted(items)) or "none"


def environment_file(name: str) -> str:
    """Repository path of an environment's YAML (``workflow/envs`` or a module's ``envs/``)."""
    return str(environment_path(REPO, name).relative_to(REPO))


def rule_text(rules: dict[str, list[str]]) -> str:
    return "; ".join(f"`{file}`: {code(names)}" for file, names in sorted(rules.items())) or "none found"


def render_entry(
    entry: Entry, tests: tuple[list[str], list[str]], helpers_label: str = "helpers"
) -> list[str]:
    lines = [f"- rules: {rule_text(entry.rules)}"]
    if entry.scripts:
        lines.append(f"- workflow scripts: {code('workflow/scripts/' + s for s in entry.scripts)}")
    if entry.helpers:
        lines.append(f"- {helpers_label} (imported): {code('workflow/scripts/' + s for s in entry.helpers)}")
    module_files = entry.local | entry.owned
    if module_files:
        lines.append(
            f"- module files (with their imports): {code(module_files | repo_helper_closure(module_files))}"
        )
    lines.append(f"- environments: {code(environment_file(e) for e in entry.envs)}")
    lines.append(f"- databases: {code(entry.dbs)}")
    lines.append(f"- results: {code('results/' + r for r in entry.results)}")
    if entry.foreign:
        lines.append(f"- reads results of other modules: {code(entry.foreign)}")
    if entry.ctx_helpers:
        lines.append(
            f"- inputs via `CTX` helpers (defined in `workflow/scripts/control/config.py`): "
            f"{code(entry.ctx_helpers)}"
        )
    lines.append(f"- tests (grep: scripts, rules or template): {code(tests[0])}")
    if tests[1]:
        lines.append(f"- tests quoting only the module name: {code(tests[1])}")
    return lines


HEADER = """<!-- GENERATED by scripts/module_map.py from workflow/rules, scripts, envs and tests.
     Do not edit. Regenerate: python scripts/module_map.py ; CI test: tests/test_module_map.py -->
# Module map

Find the module, then read only the files listed for it. For what has been verified per module see
the [evidence table](evidence.md); for module purpose see the [module guide](../modules/README.md).

**How it is derived.** Rules belong to the module named by their top-level
`if CTX.enabled('<module>'):` guard. Scripts, environments, databases and result directories are the
literal arguments of `CTX.script`, `CTX.env`, `CTX.db`/`CTX.require_db` and `CTX.result` inside
that guard (plus module-level script variables of the same file). The map also lists Python files
beside the module manifest or under its `scripts/` directory. "Imported" files are local helpers
found from the scripts' `import` statements. "tests (grep)" lists test files that mention one
of the module's rules, scripts or config template; a second line lists tests that only quote the
module name (short names may over-match). Tests that build paths dynamically are missed.
Rules outside any single-module guard are in "Shared rules". Whatever cannot be read from
literals is listed under "Not statically resolved"; three non-literal forms are resolved to
candidates and listed under "Resolved from literals" (see `scripts/module_map.py`).
"""


def module_section(name: str, entry: Entry, template: str, tests: dict[str, str]) -> list[str]:
    files = entry.scripts | entry.helpers | entry.local | entry.owned
    hits = test_hits(tests, name, files, template, {n for ns in entry.rules.values() for n in ns})
    lines = [f"### `{name}`", "", f"- config template: `{template}`"]
    lines += render_entry(entry, hits)
    if entry.shared_gated:
        lines.append("- also gates shared rules: " + "; ".join(f"`{item}`" for item in entry.shared_gated))
    if entry.resolved:
        lines.append("- resolved from literals: " + code(entry.resolved))
    if entry.unresolved:
        lines.append("- not statically resolved: " + code(entry.unresolved))
    if not entry.rules:
        lines.append("- note: no rules are defined under a guard for this module (static parse)")
    return lines + [""]


def shared_section(chunk: Chunk, entry: Entry, mentioned: list[str], tests: dict[str, str]) -> list[str]:
    guard = " ".join(chunk.header.rstrip(":").split()) if chunk.header.startswith("if") else "(unconditional)"
    names = ", ".join(n for n, _ in rules_in(chunk))
    lines = [f"### {chunk.file}: {names}", "", f"- guard: `{guard}`"]
    if mentioned:
        lines.append(f"- modules named by the guard: {code(mentioned)}")
    lines += render_entry(
        entry,
        test_hits(
            tests, None, entry.scripts | entry.helpers, None, {n for ns in entry.rules.values() for n in ns}
        ),
    )
    if entry.resolved:
        lines.append("- resolved from literals: " + code(entry.resolved))
    if entry.unresolved:
        lines.append("- not statically resolved: " + code(entry.unresolved))
    return lines + [""]


def render() -> str:
    tests = {
        str(p.relative_to(REPO)): p.read_text()
        for p in [*sorted((REPO / "tests").glob("*.py")), *sorted((REPO / "modules").glob("*/tests/*.py"))]
        if p.name != "test_style_ratchet.py"
    }
    modules, shared, _ = analyse()
    templates = config_templates()
    for entry in [*modules.values(), *(item[1] for item in shared)]:
        entry.helpers = helper_closure(entry.scripts)
    lines = [HEADER, "## Modules", ""]
    for name in MODULES:
        lines += module_section(name, modules[name], templates[name], tests)
    lines += ["## Shared rules (not owned by a single module guard)", ""]
    for chunk, entry, mentioned in shared:
        lines += shared_section(chunk, entry, mentioned, tests)
    return "\n".join(lines).rstrip() + "\n"


def main(argv: list[str]) -> int:
    # Imported here: control/reuse_equiv.py loads this file by path, without scripts/ on sys.path.
    from generated_page import write_or_check

    return write_or_check(TARGET, render(), "python scripts/module_map.py", argv[1:])


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
