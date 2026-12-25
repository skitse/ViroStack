"""The code of the shared input routing a module's rules call, for the reuse check (audit V47).

A rule reaches its inputs through ``CTX`` methods and named functions in the rule files.
Those helpers may be shared or owned by other modules. ``extend`` compares the source release with this
checkout: every ``Context`` method and rule-file function the module's rule code calls, with the
methods and functions those call, by syntax tree. Comments, docstrings, type annotations and layout do
not count, and a function is found by name wherever it is defined, so moving it to another file is not a
change.

Not followed: attributes ``Context.__init__`` sets (what the configuration resolves to is compared by
the input checks of ``reuse_equiv``), code imported from outside ``workflow/scripts/control``, and
classes.
"""

from __future__ import annotations

import ast
import copy
import functools
import itertools
import re
import symtable
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from control.module_hooks import compatibility_export_paths, hook_paths
from control.modules import all_rule_files
from lib.legacy_routing import legacy_routes

CONTROL = "workflow/scripts/control"
CTX_CALL = re.compile(r"\bCTX\.([A-Za-z_]\w*)\s*\(")
NAME_CALL = re.compile(r"(?<![\w.])([A-Za-z_]\w*)\s*\(")
TOP_LEVEL = re.compile(r"[^\s#)\]}]")
DEFINITION = re.compile(r"def\s+([A-Za-z_]\w*)\s*\(")
UNREADABLE = "<not found>"
Reference = tuple[str, str, str | None]  # (method, module or rule; name; file that refers to it)
Binding = tuple[str, str]  # (defining file, symbol)
Variants = dict[Binding | None, tuple[str, set[str]]]  # definition -> (normalized code, calling files)


@dataclass
class Code:
    """The routing code of one tree (a checkout or a frozen release)."""

    methods: dict[str, ast.AST] = field(default_factory=dict)  # Context and module hooks, by name
    context_file: str | None = None
    hook_files: dict[str, str] = field(default_factory=dict)
    # Source file -> its top-level functions and assignments; and its ``from control.X import`` names
    definitions: dict[str, dict[str, ast.AST]] = field(default_factory=dict)
    imports: dict[str, dict[str, tuple[str, str]]] = field(default_factory=dict)
    rule_functions: dict[str, list[ast.AST | str]] = field(default_factory=dict)  # rule files, by name
    input_routes: tuple[tuple[str, str, str], ...] | None = None
    read_routes: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] | None = None
    problem: str | None = None


def compared_part(node: ast.AST | str) -> ast.AST | str:
    """A syntax tree without docstrings and type annotations of its parameters and result (a rule-file
    function that does not parse: its text). What only an annotation names is not followed either."""
    if isinstance(node, str):
        return node
    node = copy.deepcopy(node)
    for item in ast.walk(node):
        body = getattr(item, "body", None)
        if isinstance(item, ast.arg):
            item.annotation = None
        if isinstance(item, ast.FunctionDef | ast.AsyncFunctionDef):
            item.returns = None
        if (
            isinstance(item, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef)
            and body
            and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)
        ):
            item.body = body[1:] or [ast.Pass()]
    return node


def top_level(tree: ast.Module) -> dict[str, ast.AST]:
    found: dict[str, ast.AST] = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            found[node.name] = node
        elif isinstance(node, ast.Assign | ast.AnnAssign):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if isinstance(target, ast.Name):
                    found[target.id] = node
    return found


def control_imports(tree: ast.Module) -> dict[str, tuple[str, str]]:
    """``from control.X import a as b`` -> {b: ("X.py", a)}."""
    found = {}
    for node in tree.body:
        if (
            isinstance(node, ast.ImportFrom)
            and node.level == 0
            and (node.module or "").startswith("control.")
        ):
            target = node.module.split(".", 1)[1].replace(".", "/") + ".py"
            for alias in node.names:
                found[alias.asname or alias.name] = (target, alias.name)
    return found


def rule_functions(root: Path) -> dict[str, list[ast.AST | str]]:
    """Top-level functions of the rule files (Snakemake reads them into one namespace), by name."""
    found: dict[str, list[ast.AST | str]] = {}
    for path in all_rule_files(root):
        lines = path.read_text().splitlines()
        starts = [index for index, line in enumerate(lines) if line and TOP_LEVEL.match(line)]
        for begin, end in itertools.pairwise([*starts, len(lines)]):
            match = DEFINITION.match(lines[begin])
            if not match:
                continue
            text = "\n".join(lines[begin:end]).rstrip()
            try:
                node: ast.AST | str = ast.parse(text).body[0]
            except SyntaxError:
                node = text
            found[match.group(1)] = [*found.get(match.group(1), []), node]
    return found


def read_hooks(code: Code, root: Path) -> None:
    """Read the hooks a Context can bind, without executing Python from either release."""
    if "__getattr__" not in code.methods or code.imports[code.context_file].get("bind_hook") != (
        "module_hooks.py",
        "bind_hook",
    ):
        return  # Releases before hook dispatch may contain unrelated module files of this name.
    try:
        owners = hook_paths(root)
        sources = {path: path.relative_to(root).as_posix() for path in owners.values()}
        for path, scope in sources.items():
            tree = ast.parse(path.read_bytes(), filename=str(path))
            code.definitions[scope] = top_level(tree)
            code.imports[scope] = control_imports(tree)
        for name, path in owners.items():
            if name not in code.methods:  # Context methods take precedence over __getattr__.
                scope = sources[path]
                code.methods[name] = code.definitions[scope][name]
                code.hook_files[name] = scope
    except (OSError, SyntaxError, ValueError, KeyError) as exc:
        code.problem = f"module hooks cannot be read: {exc}"


def read_exports(code: Code, root: Path) -> None:
    """Resolve declared compatibility aliases without importing a release's code."""
    try:
        for scope in tuple(code.definitions):
            imports = code.imports[scope]
            if "__getattr__" not in code.definitions[scope] or imports.get("compatibility_export") != (
                "module_hooks.py",
                "compatibility_export",
            ):
                continue
            for name, path in compatibility_export_paths(root, scope.removesuffix(".py")).items():
                owner = path.relative_to(root).as_posix()
                if owner not in code.definitions:
                    tree = ast.parse(path.read_bytes(), filename=str(path))
                    code.definitions[owner] = top_level(tree)
                    code.imports[owner] = control_imports(tree)
                if name not in imports:
                    imports[name] = (owner, name)
    except (OSError, SyntaxError, ValueError) as exc:
        code.problem = f"module compatibility exports cannot be read: {exc}"


def read_input_routes(code: Code, root: Path) -> None:
    """Capture route data when the selected dispatcher delegates through declarations."""

    def uses(method: str, attribute: str) -> bool:
        dispatcher = code.methods.get(method)
        return dispatcher is not None and any(
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == "self"
            and node.attr == attribute
            for node in ast.walk(dispatcher)
        )

    products_declared = uses("input_product", "_legacy_products")
    reads_declared = uses("reads", "_read_routes")
    if not products_declared and not reads_declared:
        return
    try:
        routes, reads = legacy_routes(root)
        if products_declared:
            code.input_routes = tuple(
                (kind, entry["scope"], entry["method"]) for kind, entry in routes.items()
            )
        if reads_declared:
            code.read_routes = tuple(
                (owner, tuple(entry["files"]), tuple(entry["skip_before"])) for owner, entry in reads
            )
    except (OSError, ValueError, TypeError, KeyError) as exc:
        code.problem = f"declared input routes cannot be read: {exc}"


@functools.lru_cache(maxsize=8)
def read_code(root: str) -> Code:
    code = Code(rule_functions=rule_functions(Path(root)))
    contexts = read_control_files(code, Path(root))
    if len(contexts) != 1:
        code.problem = f"{len(contexts)} classes named Context in {CONTROL}"
        return code
    code.context_file, context = contexts[0]
    code.methods.update(class_members(context))
    source = Path(root).resolve()
    for read in (read_hooks, read_exports, read_input_routes):
        read(code, source)
        if code.problem is not None:
            break
    return code


def read_control_files(code: Code, root: Path) -> list[tuple[str, ast.ClassDef]]:
    """Fill ``code`` with every control file's names; returns (file, class) of each ``Context``."""
    contexts = []
    for path in sorted((root / CONTROL).glob("*.py")):
        try:
            tree = ast.parse(path.read_text())
        except (OSError, SyntaxError, ValueError):
            continue
        code.definitions[path.name] = top_level(tree)
        code.imports[path.name] = control_imports(tree)
        contexts += [
            (path.name, node)
            for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name == "Context"
        ]
    return contexts


def class_members(node: ast.ClassDef) -> dict[str, ast.AST]:
    """Methods of a class and its aliases such as ``require_db = db``, by name."""
    found: dict[str, ast.AST] = {}
    for item in node.body:
        if isinstance(item, ast.FunctionDef | ast.AsyncFunctionDef):
            found[item.name] = item
        elif isinstance(item, ast.Assign):
            found.update({target.id: item for target in item.targets if isinstance(target, ast.Name)})
    return found


def locate(
    code: Code, file: str | None, name: str, seen: frozenset = frozenset()
) -> tuple[str, str, ast.AST] | None:
    """Find a module-level name as ``file`` sees it and return its defining file, symbol and node.

    Follow imports from other control files. Return None for builtins, other imports and local names."""
    if file is None:
        return None
    if name in code.definitions.get(file, {}):
        return file, name, code.definitions[file][name]
    target = code.imports.get(file, {}).get(name)
    if target is None or target in seen or target[0] not in code.definitions:
        return None
    return locate(code, target[0], target[1], seen | {target})


def scope_label(code: Code, scope: str) -> str:
    owners = sorted(f"Context.{name}" for name, file in code.hook_files.items() if file == scope)
    return ", ".join(owners) if owners else scope


def closure(code: Code, methods: set[str], functions: set[str]) -> dict[str, str]:
    """Label -> normalized code of the named Context methods and rule-file functions and all they call.

    Unique symbols keep their names when they move. A shadowed module-level name gets a
    label for each owner, so independent helpers with the same name are all compared."""
    definitions = reached(code, methods, functions)
    symbol_scopes: dict[str, set[str]] = defaultdict(set)
    for variants in definitions.values():
        for scope, symbol in filter(None, variants):
            symbol_scopes[symbol].add(scope)
    found = {}
    for label, variants in definitions.items():
        ambiguous = len(variants) > 1
        for binding, (body, callers) in variants.items():
            if binding is not None:
                scope, symbol = binding
                if ambiguous or len(symbol_scopes[symbol]) > 1:
                    # Identical helper bodies can still read different file-local definitions.
                    body = f"{scope_label(code, scope)}::{symbol}\n{body}"
            if ambiguous:
                found.update({f"{label} ({scope_label(code, caller)})": body for caller in callers})
            else:
                found[label] = body
    return found


def reached(code: Code, methods: set[str], functions: set[str]) -> dict[str, Variants]:
    """Label -> every definition of that name the call graph reaches, with the files that call it."""
    definitions: dict[str, Variants] = defaultdict(dict)
    pending: list[Reference] = [("method", name, None) for name in methods]
    pending += [("rule", name, None) for name in functions]
    while pending:
        kind, name, file = pending.pop()
        label = {"method": f"Context.{name}", "module": name, "rule": f"{name} (rule files)"}[kind]
        scope, binding, nodes = definition_of(code, kind, name, file)
        variants = definitions[label]
        if binding in variants:
            if file is not None:
                variants[binding][1].add(file)
            continue
        nodes = [compared_part(node) for node in nodes]
        texts = [node if isinstance(node, str) else ast.dump(node) for node in nodes]
        body = "\n".join(texts) if nodes else UNREADABLE
        if kind == "method" and name == "input_product" and code.input_routes is not None:
            body += f"\nDeclared input routes: {code.input_routes!r}"
            pending.extend(("method", helper, None) for _, _, helper in code.input_routes)
        if kind == "method" and name == "reads" and code.read_routes is not None:
            body += f"\nDeclared read routes: {code.read_routes!r}"
        variants[binding] = (body, {file} if file is not None else set())
        for node in nodes:
            pending += references(code, kind, node, scope)
    return definitions


def definition_of(
    code: Code, kind: str, name: str, file: str | None
) -> tuple[str | None, Binding | None, list[ast.AST | str]]:
    """(file whose names the definition sees, its (file, symbol) if module-level, its syntax trees)."""
    if kind == "module":
        scope, symbol, node = locate(code, file, name)
        return scope, (scope, symbol), [node]
    if kind == "method":
        nodes = [code.methods[name]] if name in code.methods else []
        return code.hook_files.get(name, code.context_file), None, nodes
    return code.context_file, None, code.rule_functions.get(name, [])


def referenced_globals(node: ast.AST) -> set[str] | None:
    """Names actually resolved in a module's scope, including nested function bodies."""
    try:
        scopes = [symtable.symtable(ast.unparse(node), "<routing>", "exec")]
    except SyntaxError:
        return None  # Keep all names if a parsed fragment cannot compile independently.
    names = set()
    while scopes:
        scope = scopes.pop()
        names.update(
            symbol.get_name()
            for symbol in scope.get_symbols()
            if symbol.is_global() and symbol.is_referenced()
        )
        scopes.extend(scope.get_children())
    return names


def references(code: Code, kind: str, node: ast.AST | str, scope: str | None) -> list[tuple]:
    """What one method or function refers to: Context methods (``self.x``, ``CTX.x``), module-level
    code of the control files (by name, in ``scope``), other rule-file functions (by name)."""
    if isinstance(node, str):  # a rule-file function that does not parse: compared as text only
        return [("method", name, None) for name in CTX_CALL.findall(node)]
    found = []
    owner = "CTX" if kind == "rule" else "self"
    globals_used = referenced_globals(node) if kind != "rule" else None
    for item in ast.walk(node):
        if isinstance(item, ast.Attribute) and isinstance(item.value, ast.Name) and item.value.id == owner:
            if item.attr in code.methods:
                found.append(("method", item.attr, None))
        elif isinstance(item, ast.Name) and kind == "rule":
            if item.id in code.rule_functions:
                found.append(("rule", item.id, None))
        elif isinstance(item, ast.Name):
            if kind == "method" and isinstance(node, ast.Assign) and item.id in code.methods:
                found.append(("method", item.id, None))  # an alias such as ``require_db = db``
            elif (globals_used is None or item.id in globals_used) and locate(
                code, scope, item.id
            ) is not None:
                found.append(("module", item.id, scope))
    return found


def calls(text: str, code: Code) -> tuple[set[str], set[str]]:
    """Context methods (``CTX.name(``) and rule-file functions (``name(``) called in rule code."""
    return set(CTX_CALL.findall(text)), set(NAME_CALL.findall(text)) & set(code.rule_functions)


def routing_differences(old_root: Path, new_root: Path, rule_text: str) -> list[str]:
    """Labels of the routing code ``rule_text`` calls that differ between the source release (``old_root``)
    and this checkout, or why the routing of either cannot be read (which refuses reuse)."""
    new, old = read_code(str(Path(new_root))), read_code(str(Path(old_root)))
    if new.problem:
        return [f"input routing of this checkout cannot be read ({new.problem})"]
    methods, functions = calls(rule_text, new)
    after = closure(new, methods, functions)
    if old.problem:
        return [f"input routing of the source run's release cannot be read ({old.problem})"]
    before = closure(old, methods, functions)
    return sorted(label for label in set(after) | set(before) if after.get(label) != before.get(label))
