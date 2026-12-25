"""Which module reads which other module, derived from the planned jobs.

The plan fingerprints (``tests/fingerprints``, kept current by ``scripts/plan_fingerprint.py check``)
record the inputs, outputs and command of every job of every scenario. A module *reads* another one when
one of its jobs has an input that a job of the other module writes. A job belongs to the module whose
guard holds its rule, or else to the module whose result or work directory it writes. A job of neither
kind (gene prediction shared by several modules, for example) passes its own reads on to its readers.

``scripts/module_conformance.py`` compares this graph with the ``requires`` and ``provides`` of each
``module.yaml`` and prints the effect of changing a module. What the graph covers is what the scenarios
plan: the ``wiring/`` scenarios turn the modules on together so that they read each other.
"""

from __future__ import annotations

import ast
import json
import re
import sys
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "workflow/scripts"))

import module_map  # noqa: E402
import plan_fingerprint as pf  # noqa: E402
from control.config import MODULES  # noqa: E402
from control.modules import describe  # noqa: E402
from control.product_bindings import files_of  # noqa: E402
from control.reuse_table import PRODUCT_DEPENDENCIES  # noqa: E402
from lib.feature_products import declared_products, declared_requirements  # noqa: E402
from lib.legacy_routing import legacy_routes  # noqa: E402

RUN = "<PROJECT>/runs/a/"
RUN_PATH = re.compile(re.escape(RUN) + r"(?:results|work)/[^\s'\",:;)}\]]+")
SAMPLE = re.compile(r"(?<=/)(?:%s)(?=[/.])" % "|".join(pf.SAMPLES))
RESULT = re.compile(r"\.result\(\s*['\"](\w+)['\"]")
SETTINGS = re.compile(r"\.module\(\s*['\"](\w+)['\"]")
# Any use of the target list except adding to it.
TARGET_LIST = re.compile(r"CTX\.targets\b(?!\.append|\.extend|\s*\+=)")
# Reads that no declaration covers yet; the conformance check fails when the list and the plan differ.
OPEN_READS = REPO / "tests/module-reads-open.json"


def nested() -> defaultdict:
    return defaultdict(lambda: defaultdict(set))


@dataclass
class Graph:
    reads: dict = field(default_factory=nested)  # module -> module it reads -> files (run-relative)
    code: dict = field(default_factory=nested)  # module -> module whose directory it runs files from -> files
    settings: dict = field(default_factory=nested)  # module -> module whose parameters it uses -> where
    collectors: set = field(default_factory=set)  # modules that read every delivered file of a run
    unlisted: set = field(default_factory=set)  # (rule, its module, path): named in a command, not an input
    planned: set = field(default_factory=set)  # modules with a job in some scenario


def baseline_records() -> list[dict]:
    return [json.loads(path.read_text()) for path in sorted(pf.BASELINES.glob("*__*.json"))]


def rule_owners() -> dict[str, str]:
    return {rule: module for module, rules in pf.module_rules().items() for rule in rules}


def job_module(job: dict, owners: dict[str, str]) -> str | None:
    if job["rule"] in owners:
        return owners[job["rule"]]
    folders = {path[len(RUN) :].split("/")[1] for path in job.get("output", []) if RUN_PATH.fullmatch(path)}
    found = folders & set(MODULES)
    return found.pop() if len(found) == 1 else None


class Plan:
    """The jobs of one scenario with their module, and the module that wrote each file."""

    def __init__(self, record: dict, owners: dict[str, str]) -> None:
        self.code = record["code"]
        self.jobs = [job for job in record["jobs"] if job["rule"] != "all"]
        self.modules = [job_module(job, owners) for job in self.jobs]
        self.writer = {path: i for i, job in enumerate(self.jobs) for path in job.get("output", [])}

    def written_by(self, path: str) -> int | None:
        """The job that writes ``path`` or a directory above it."""
        while path.startswith(RUN):
            if path in self.writer:
                return self.writer[path]
            path = path.rpartition("/")[0]
        return None

    def reads(self, index: int, seen: frozenset = frozenset()) -> set[tuple[str, str]]:
        """(module, file) of every input of a job, through the jobs that belong to no module."""
        found = set()
        for path in self.jobs[index].get("input", []):
            writer = self.written_by(path)
            if writer is None or writer in seen:
                continue
            if self.modules[writer] is None:
                found |= self.reads(writer, seen | {index})
            else:
                found.add((self.modules[writer], path))
        return found

    def shared_rules(self, index: int) -> set[str]:
        """Rules without a module whose files a job reads."""
        writers = {self.written_by(path) for path in self.jobs[index].get("input", [])} - {None}
        return {self.jobs[i]["rule"] for i in writers if self.modules[i] is None}


def used_files(job: dict, code: dict, closures: dict) -> set[str]:
    """Repository files a job runs: those it names and the local helpers its scripts import."""
    texts = (job.get("command", ""), *job.get("input", []))
    named = frozenset(path for text in texts for path in pf.REPO_PATH.findall(text) if path in code)
    if named not in closures:
        closures[named] = named | module_map.repo_helper_closure(pf.local_scripts(set(named)))
    return closures[named]


def shared_settings() -> dict[str, set[str]]:
    """Shared rule -> the modules whose parameters it writes into its output: the ones its guard names,
    when its block reads module parameters."""
    found = {}
    for chunk, _, guarding in module_map.analyse()[1]:
        if "CTX.module(" in "\n".join(chunk.lines[1:]):
            found.update({rule: set(guarding) for rule, _ in module_map.rules_in(chunk)})
    return found


def read_rule_files(graph: Graph) -> None:
    """What the plan does not show: parameters of another module that a module's rule files and hooks
    read by name, and the module that takes the run's list of delivered files as its input."""
    for name in MODULES:
        directory = REPO / "modules" / name
        for path in sorted([*directory.glob("*.smk"), *directory.glob("*.py")]):
            text = path.read_text()
            if TARGET_LIST.search(text):
                graph.collectors.add(name)
            for other in set(SETTINGS.findall(text)) & set(MODULES) - {name}:
                graph.settings[name][other].add(path.relative_to(REPO).as_posix())


def add_job_reads(graph: Graph, plan: Plan, index: int, module: str) -> None:
    """Results of other modules one job reads, and those its command names without declaring them."""
    job = plan.jobs[index]
    reads = plan.reads(index)
    for other, path in reads:
        if other != module:
            graph.reads[module][other].add(SAMPLE.sub("{sample}", path[len(RUN) :]))
    known = {other for other, _ in reads} | {module, None}
    for path in RUN_PATH.findall(job.get("command", "")):
        writer = plan.written_by(path)
        if writer is not None and plan.modules[writer] not in known:
            graph.unlisted.add((job["rule"], module, path[len(RUN) :]))


def derive(records: list[dict]) -> Graph:
    graph, owners, closures, shared = Graph(), rule_owners(), {}, shared_settings()
    for record in records:
        if record["status"] != "ok":
            continue
        plan = Plan(record, owners)
        for index, (job, module) in enumerate(zip(plan.jobs, plan.modules, strict=True)):
            if module is None:
                continue
            graph.planned.add(module)
            add_job_reads(graph, plan, index, module)
            for path in used_files(job, plan.code, closures):
                parts = path.split("/")
                if parts[0] == "modules" and parts[1] != module:
                    graph.code[module][parts[1]].add(path)
            for rule in plan.shared_rules(index):
                for other in shared.get(rule, set()) - {module}:
                    graph.settings[module][other].add(f"rule {rule}")
    read_rule_files(graph)
    return graph


# ---------------------------------------------------------------- declarations


def requirement_kinds(module: dict) -> list[tuple[str, ...]]:
    """Each ``requires`` entry as the product types that satisfy it."""
    entries = declared_requirements(module, include_unrouted=True)
    return [
        (item,) if isinstance(item, str) else tuple(item.get("one_of") or [item["optional"]])
        for item in entries
    ]


def kinds_of_file(producer: str, path: str) -> set[str]:
    """Product types and input routes under which ``producer`` declares the run file ``path``."""
    declaration = describe(REPO / "modules" / producer)
    kinds = {
        spec["type"]
        for spec in declared_products(declaration, include_unrouted=True).values()
        if path in {f"results/{producer}/{file}" for file in files_of(spec).values()}
    }
    for kind, route in legacy_routes(REPO)[0].items():
        if PRODUCT_DEPENDENCIES[kind][1] != producer:
            continue
        if path == route["relative_file"] if "relative_file" in route else "{sample}" in path:
            kinds.add(kind)
    return kinds


def fewest_kinds(files: dict[str, set[str]]) -> set[str]:
    """Types that declare every one of ``files`` (file -> types that would): those without an alternative,
    then the input route when it is all a module reads, else the first type by name."""
    chosen = {kind for kinds in files.values() if len(kinds) == 1 for kind in kinds}
    for kinds in files.values():
        if not chosen & kinds:
            chosen.add(min(kinds, key=lambda kind: ("@" in kind, kind)))
    return chosen


def input_routes() -> dict[str, set[str]]:
    """``CTX`` function of a module's ``hooks.py`` -> the modules whose result paths it can return."""
    routes = {}
    for path in sorted((REPO / "modules").glob("*/hooks.py")):
        for function in ast.parse(path.read_text()).body:
            if isinstance(function, ast.FunctionDef):
                named = set(RESULT.findall(ast.unparse(function)))
                if named:
                    routes[function.name] = named
    return routes


def unplanned_reads(graph: Graph) -> list[tuple[str, str]]:
    """(module, other) where the rules can read the other module but no scenario plans it."""
    routes, found = input_routes(), []
    for module, entry in module_map.analyse()[0].items():
        named = {path.split("/")[0] for path in entry.foreign}
        named |= {other for helper in entry.ctx_helpers for other in routes.get(helper, ())}
        found += [(module, other) for other in sorted(named - {module} - set(graph.reads.get(module, {})))]
    return found


def undeclared_reads(graph: Graph) -> dict[str, dict]:
    """Reads that no ``requires`` entry of the reading module covers, in the form of ``OPEN_READS``.

    ``no_product_type``: module -> module it reads -> files that module declares under no product type.
    ``not_declared``: module -> the types its ``requires`` would have to name.
    """
    untyped, missing = {}, {}
    for module in sorted(set(graph.reads) - graph.collectors):
        declared = {
            kind for kinds in requirement_kinds(describe(REPO / "modules" / module)) for kind in kinds
        }
        typed = {}
        for other, paths in sorted(graph.reads[module].items()):
            kinds = {path: kinds_of_file(other, path) for path in sorted(paths)}
            if bare := [path for path in kinds if not kinds[path]]:
                untyped.setdefault(module, {})[other] = bare
            typed.update({path: found for path, found in kinds.items() if found and not declared & found})
        if typed:
            missing[module] = sorted(fewest_kinds(typed))
    return {"no_product_type": untyped, "not_declared": missing}


def flat(entries: dict) -> set[tuple[str, ...]]:
    """(module, type) or (module, module it reads, file) of one section of the open reads."""
    found = set()
    for module, items in entries.items():
        if isinstance(items, dict):
            found |= {(module, other, path) for other, paths in items.items() for path in paths}
        else:
            found |= {(module, kind) for kind in items}
    return found


def unread_requirements(graph: Graph) -> list[tuple[str, tuple[str, ...]]]:
    """(module, types) of every ``requires`` entry that no planned job of the module reads."""
    found = []
    for module in MODULES:
        read = {
            kind
            for other, paths in graph.reads.get(module, {}).items()
            for path in paths
            for kind in kinds_of_file(other, path)
        }
        kinds = requirement_kinds(describe(REPO / "modules" / module))
        found += [(module, choices) for choices in kinds if not read & set(choices)]
    return found


def declaration_problems(graph: Graph, recorded: dict) -> list[str]:
    """Where the declarations and the planned reads disagree, apart from the recorded open reads."""
    open_reads = undeclared_reads(graph)
    name = OPEN_READS.relative_to(REPO)
    problems = []
    now, before = flat(open_reads["not_declared"]), flat(recorded["not_declared"])
    problems += [
        f"{module}: reads {kind} and does not declare it; add `- {{optional: {kind}}}` to requires in "
        f"modules/{module}/module.yaml"
        for module, kind in sorted(now - before)
    ]
    problems += [
        f"{module}: {kind} is declared or no longer read; remove it from not_declared in {name}"
        for module, kind in sorted(before - now)
    ]
    now, before = flat(open_reads["no_product_type"]), flat(recorded["no_product_type"])
    problems += [
        f"{module}: reads {path}, which {other} declares under no product type; read a declared product, "
        f"add the file to provides of {other}, or list it under no_product_type in {name}"
        for module, other, path in sorted(now - before)
    ]
    problems += [
        f"{module}: {path} of {other} has a product type now or is no longer read; remove it from "
        f"no_product_type in {name}"
        for module, other, path in sorted(before - now)
    ]
    problems += [
        f"{module}: requires {' or '.join(choices)}, which no planned job of the module reads"
        for module, choices in unread_requirements(graph)
        if module in graph.planned
    ]
    problems += [
        f"{module}: its rules can read {other}, but no plan scenario does; add that configuration to "
        "tests/fixtures/wiring-scenarios.yaml"
        for module, other in unplanned_reads(graph)
        if module in graph.planned
    ]
    problems += [
        f"{module}: rule {rule} names {path} of another module in its command but not in its input"
        for rule, module, path in sorted(graph.unlisted)
    ]
    return problems


# ---------------------------------------------------------------- effect of a change


def readers(graph: Graph, start: set[str]) -> dict[str, list[str]]:
    """Module -> the chain of reads that leads from it back to a module of ``start``."""
    chains: dict[str, list[str]] = {}
    front = sorted(start)
    while front:
        following = []
        for module in sorted(set(graph.reads) - set(start) - set(chains)):
            source = next((other for other in front if other in graph.reads[module]), None)
            if source is not None:
                chains[module] = [source, *chains.get(source, [])]
                following.append(module)
        front = following
    return chains


def impact(graph: Graph, changed: list[str]) -> dict:
    """What a change of the modules ``changed`` reaches, and what it does not."""
    start = set(changed)
    downstream = readers(graph, start)

    def users(relation: dict) -> dict[str, list[str]]:
        return {
            module: sorted({item for other in start & set(others) for item in others[other]})
            for module, others in sorted(relation.items())
            if module not in start and start & set(others)
        }

    def with_readers(modules: set[str]) -> set[str]:
        return modules | set(readers(graph, start | modules))

    code, settings = users(graph.code), users(graph.settings)
    replaced = with_readers(set(downstream) | set(settings))
    edited = with_readers(replaced | set(code))
    return {
        "changed": sorted(start),
        "downstream": [
            {"module": name, "direct": len(chain) == 1, "through": chain[:-1]}
            for name, chain in sorted(downstream.items(), key=lambda item: (len(item[1]), item[0]))
        ],
        "uses_its_settings": settings,
        "runs_its_files": code,
        "affected_by_replacing": sorted(replaced),
        "affected_by_editing": sorted(edited),
        "untouched": sorted(set(MODULES) - start - edited),
    }


def impact_text(found: dict) -> str:
    def names(items: Iterable[str]) -> str:
        return ", ".join(items) or "none"

    direct = [item["module"] for item in found["downstream"] if item["direct"]]
    through = defaultdict(list)
    for item in found["downstream"]:
        if not item["direct"]:
            through[item["through"][0]].append(item["module"])
    replaced, edited = found["affected_by_replacing"], found["affected_by_editing"]
    lines = [f"Changing {names(found['changed'])}", f"Downstream, reads its results: {names(direct)}"]
    lines += [f"Downstream through {name}: {names(modules)}" for name, modules in sorted(through.items())]
    if settings := found["uses_its_settings"]:
        lines.append(f"Uses its settings: {names(settings)}")
    lines.append(f"Affected when you replace it: {len(replaced)} modules")
    if found["runs_its_files"]:
        lines.append(
            f"Affected when you edit its files: {len(edited)} modules, because these run files of its "
            f"directory: {names(found['runs_its_files'])}"
        )
    lines += [
        f"Untouched ({len(found['untouched'])}): {names(found['untouched'])}",
        "From the plan fingerprints; a read that only an unplanned configuration makes is not seen.",
    ]
    return "\n".join(lines)
