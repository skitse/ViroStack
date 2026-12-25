"""Validated product reuse bindings from owned and historical declarations."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Collection, Iterable, Iterator
from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path
import re
from typing import Any

from control.config import INPUTS, SAMPLE_COLUMNS, SHARED_INPUTS, ConfigError, keys, read_yaml
from control.modules import builtin_names, configured_input_names, discover
from control.owner_declarations import REPO, ordered_owner_data
from lib.feature_products import declared_products, declared_requirements

TABLE_RELATIVE = "config/reuse.yaml"
Defaults = Callable[[str], dict]  # module name -> its configuration template
BIND_KINDS = {"sample_column", "input", "module_param"}
TYPED_INPUT_CALL = re.compile(r"\bCTX\.input_product\s*\(")
TYPED_INPUT_LITERAL = re.compile(r"""\bCTX\.input_product\s*\(\s*['"]([a-z_]+)['"]\s*(?=[,)])""")


def product_dependencies(
    repo: Path = REPO, *, descriptions: Iterable[dict] | None = None
) -> dict[str, tuple[str, str]]:
    """Return the input helper and provider for each reuse input type."""
    dependencies = {}
    for kind, (owner, spec) in ordered_owner_data(repo, "reuse_inputs", descriptions=descriptions).items():
        helper = spec.get("helper")
        if not isinstance(helper, str) or not helper.isidentifier():
            raise ValueError(f"{owner}: reuse_inputs.{kind} needs a helper name")
        dependencies[kind] = (helper, owner)
    return dependencies


PRODUCT_DEPENDENCIES = product_dependencies()


@cache
def feature_consumers(repo: Path = REPO) -> tuple[tuple[str, str], ...]:
    """Return the owner and parameter of each historical feature selector."""
    return tuple(
        (owner, parameter)
        for parameter, (owner, _) in ordered_owner_data(repo, "reuse_feature_consumers").items()
    )


@dataclass(frozen=True)
class Bind:
    kind: str
    column: str | None = None
    key: str | None = None
    module: str | None = None
    path: tuple[str, ...] = ()
    when_path: tuple[str, ...] = ()
    when_equals: object = None
    # A condition on the source run's own settings of the reused module (for example the
    # policy its consumers read), checked against its effective configuration.
    source_path: tuple[str, ...] = ()
    source_equals: object = None

    def target(self) -> str:
        if self.kind == "sample_column":
            return f"samples.tsv column {self.column}"
        if self.kind == "input":
            return f"inputs.{self.key}"
        return f"modules.{self.module}." + ".".join(self.path)


@dataclass(frozen=True)
class Product:
    id: str
    path: str
    per_sample: bool
    group: str | None
    when_tool: str | None
    binds: tuple[Bind, ...]


@dataclass(frozen=True)
class FeaturePair:
    name: str
    table: str
    status: str

    def paths(self, module: str) -> dict[str, str]:
        return {key: f"results/{module}/{getattr(self, key)}" for key in ("table", "status")}

    def target(self, module: str, *, consumer: tuple[str, str] | None = None) -> str:
        if consumer is None:
            consumer = next(iter(feature_consumers()), None)
        if consumer is None:
            raise ValueError("No feature reuse consumer is declared")
        owner, parameter = consumer
        return f"modules.{owner}.{parameter}.{module}.{self.name}"


@dataclass(frozen=True)
class ModuleEntry:
    name: str
    upstream: tuple[str, ...]
    omitted_consumers: tuple[str, ...]
    products: tuple[Product, ...]
    requires: tuple[str, ...] = ()
    features: tuple[FeaturePair, ...] = ()


def malformed(message: str, origin: str = TABLE_RELATIVE) -> ConfigError:
    return ConfigError(f"{origin}: {message}", code="REU010")


def check_keys(value: Any, allowed: Collection[str], label: str, origin: str) -> None:
    try:
        keys(value, allowed, label)
    except ConfigError as exc:
        raise malformed(str(exc), origin) from exc


def strings(raw: Any, label: str, origin: str) -> tuple[str, ...]:
    if not isinstance(raw, list) or any(not isinstance(item, str) or not item.strip() for item in raw):
        raise malformed(f"{label} must be a list of nonempty strings", origin)
    return tuple(raw)


def parameter(defaults: Defaults, module: str, path: Iterable[str], origin: str) -> Any:
    value = defaults(module)
    for item in path:
        if not isinstance(value, dict) or item not in value:
            raise malformed(f"unknown module parameter {module}.{'.'.join(path)}", origin)
        value = value[item]
    return value


def condition(
    raw: Any, label: str, defaults: Defaults, module: str, origin: str
) -> tuple[tuple[str, ...], Any]:
    if raw is None:
        return (), None
    check_keys(raw, {"path", "equals"}, f"reuse bind {label}", origin)
    path = strings(raw.get("path"), f"{label}.path", origin)
    if not path or "equals" not in raw:
        raise malformed(f"{label} needs a path and equals", origin)
    parameter(defaults, module, path, origin)
    return path, raw["equals"]


def parse_bind(
    raw: Any,
    module: str,
    names: Collection[str],
    defaults: Defaults,
    per_sample: bool,
    origin: str,
    *,
    input_names: Collection[str] = INPUTS,
) -> Bind:
    allowed = {"kind", "column", "key", "module", "path", "when", "when_source"}
    check_keys(raw, allowed, "reuse bind", origin)
    kind = raw.get("kind")
    if not isinstance(kind, str) or kind not in BIND_KINDS:
        raise malformed(f"unknown bind kind {kind!r}", origin)
    if per_sample != (kind == "sample_column"):
        raise malformed("per-sample products must bind to a sample column and global products cannot", origin)
    common = {"kind", "when_source"}
    fields = {"input": {"key"}, "sample_column": {"column"}, "module_param": {"module", "path", "when"}}
    check_keys(raw, common | fields[kind], kind, origin)
    target, column, key = raw.get("module"), raw.get("column"), raw.get("key")
    path, when_path, when_equals = (), (), None
    if kind == "input" and (not isinstance(key, str) or key not in input_names):
        raise malformed(f"unknown inputs key {key!r}", origin)
    if kind == "sample_column" and (not isinstance(column, str) or column not in SAMPLE_COLUMNS - {"sample"}):
        raise malformed(f"unknown or non-product sample column {column!r}", origin)
    if kind == "module_param":
        if not isinstance(target, str) or target not in names or target == module:
            raise malformed(f"expected a known consumer module other than {module!r}", origin)
        path = strings(raw.get("path"), "module_param.path", origin)
        if not path:
            raise malformed("module_param binds need a parameter path", origin)
        default = parameter(defaults, target, path, origin)
        if default is not None and not isinstance(default, str):
            raise malformed(f"{target}.{'.'.join(path)} is not a file path parameter", origin)
        when_path, when_equals = condition(raw.get("when"), "when", defaults, target, origin)
    source_path, source_equals = condition(raw.get("when_source"), "when_source", defaults, module, origin)
    return Bind(
        kind=kind,
        column=column,
        key=key,
        module=target,
        path=path,
        when_path=when_path,
        when_equals=when_equals,
        source_path=source_path,
        source_equals=source_equals,
    )


def parse_product(
    raw: Any,
    module: str,
    names: Collection[str],
    defaults: Defaults,
    origin: str,
    *,
    input_names: Collection[str] = INPUTS,
) -> Product:
    check_keys(raw, {"id", "path", "per_sample", "group", "when_tool", "binds"}, "reuse product", origin)
    product_id, path = raw.get("id"), raw.get("path")
    if any(not isinstance(value, str) or not value.strip() for value in (product_id, path)):
        raise malformed("every product needs a nonempty id and path", origin)
    parts = Path(path).parts
    if Path(path).is_absolute() or ".." in parts or any(c in path for c in "\\\x00\r\n"):
        raise malformed(f"product path must be relative to the source run: {path}", origin)
    if len(parts) < 3 or parts[:2] != ("results", module):
        raise malformed(f"{module} can only reuse its own products under results/{module}/", origin)
    per_sample = raw.get("per_sample", False)
    literal = path.replace("{sample}", "")
    if type(per_sample) is not bool or per_sample != ("{sample}" in path) or "{" in literal or "}" in literal:
        raise malformed(f"per_sample must match the only allowed placeholder {{sample}}: {path}", origin)
    group, when_tool = raw.get("group"), raw.get("when_tool")
    if any(
        value is not None and (not isinstance(value, str) or not value.strip())
        for value in (group, when_tool)
    ):
        raise malformed("group and when_tool need nonempty names", origin)
    if when_tool:
        parameter(defaults, module, ("tools", when_tool), origin)
    raw_binds = raw.get("binds")
    if not isinstance(raw_binds, list) or not raw_binds:
        raise malformed("every product needs at least one bind", origin)
    binds = tuple(
        parse_bind(item, module, names, defaults, per_sample, origin, input_names=input_names)
        for item in raw_binds
    )
    return Product(product_id, Path(path).as_posix(), per_sample, group, when_tool, binds)


def parse_entry(
    name: str,
    item: Any,
    names: set[str],
    defaults: Defaults,
    origin: str,
    requires: tuple[str, ...] = (),
    features: tuple[FeaturePair, ...] = (),
    *,
    input_names: Collection[str] = INPUTS,
) -> ModuleEntry:
    check_keys(item, {"upstream", "omitted_consumers", "products"}, f"reuse {name}", origin)
    raw_products = item.get("products", [])
    if not isinstance(raw_products, list) or not (raw_products or features):
        raise malformed(f"{name} lists no products", origin)
    products = tuple(
        parse_product(entry, name, names, defaults, origin, input_names=input_names) for entry in raw_products
    )
    ids = [p.id for p in products] + [f"{pair.name}.{key}" for pair in features for key in pair.paths(name)]
    if len(set(ids)) != len(ids):
        raise malformed(f"{name}: duplicate or reserved product ID", origin)
    upstream = strings(item.get("upstream", []), "upstream", origin)
    if invalid := set(upstream) - (names - {name}):
        raise malformed(f"{name}: invalid upstream module(s) {sorted(invalid)}", origin)
    omitted = strings(item.get("omitted_consumers", []), "omitted_consumers", origin)
    return ModuleEntry(name, tuple(dict.fromkeys(upstream)), omitted, products, requires, features)


def legacy_entries(repo: Path) -> dict:
    """Read the registry used by releases that predate per-module declarations."""
    path = repo / TABLE_RELATIVE
    if not path.exists() and not path.is_symlink():
        return {}
    raw = read_yaml(path)
    keys(raw, {"schema_version", "modules"}, "reuse table")
    if (
        type(raw.get("schema_version")) is not int
        or raw["schema_version"] != 1
        or not isinstance(raw.get("modules"), dict)
    ):
        raise malformed("schema_version must be 1 and modules a mapping")
    return raw["modules"]


def ordered_declarations(modules: dict[str, dict]) -> Iterator[dict]:
    """Retain explicit reuse presentation order ahead of ordinary discovered declarations."""
    order = {}
    for name, module in modules.items():
        if "reuse_order" not in module:
            continue
        origin = str(module["dir"] / "module.yaml")
        position = module["reuse_order"]
        if "reuse" not in module or type(position) is not int or position < 1:
            raise malformed("reuse_order needs a reuse declaration and a positive integer", origin)
        if position in order.values():
            raise malformed(f"duplicate reuse_order {position}", origin)
        order[name] = position
    names = sorted(modules, key=lambda name: (name not in order, order.get(name, 0), name))
    return (modules[name] for name in names)


def module_entry(
    module: dict,
    builtin: Collection[str],
    names: set[str],
    defaults: Defaults,
    table: dict[str, ModuleEntry],
    *,
    input_names: Collection[str] = INPUTS,
    dependencies: dict[str, tuple[str, str]] = PRODUCT_DEPENDENCIES,
) -> ModuleEntry | None:
    name = module["name"]
    if "reuse" not in module and (name in builtin or not module.get("provides")):
        return None
    origin = str(module["dir"] / "module.yaml")
    try:
        # Native typed sidecars are distinct from the existing, explicitly reusable files.
        # Continue to auto-bind declared feature pairs for contributed modules only.
        features = (
            ()
            if name in builtin
            else tuple(
                FeaturePair(key, spec["table"], spec["status"])
                for key, spec in declared_products(module).items()
            )
        )
        if "reuse" not in module and not features:
            return None
        requires = () if name in builtin else tuple(declared_requirements(module))
    except ValueError as exc:
        raise malformed(str(exc), origin) from exc
    if name in table:
        raise malformed(f"{name} already declares reuse in {TABLE_RELATIVE}", origin)
    if name not in builtin:
        rules = (module["dir"] / "rules.smk").read_text()
        literal = TYPED_INPUT_LITERAL.findall(rules)
        if set(literal) - set(requires):
            raise malformed(f"{name}: reusable typed inputs must be listed in requires", origin)
        if len(TYPED_INPUT_CALL.findall(rules)) > len(literal) and set(requires) != set(dependencies):
            raise malformed(
                f"{name}: dynamic reusable typed inputs must declare every supported input type in requires",
                origin,
            )
    entry = parse_entry(
        name, module.get("reuse", {}), names, defaults, origin, requires, features, input_names=input_names
    )
    upstream = list(entry.upstream)
    for kind in requires:
        producer = dependencies.get(kind, (None, None))[1]
        if producer not in table:
            raise malformed(f"{name}: no reuse declaration for the {kind} provider", origin)
        upstream.extend((producer, *table[producer].upstream))
    return replace(entry, upstream=tuple(dict.fromkeys(upstream)))


def required_kinds(module: dict) -> list[str]:
    """Every product type a module names in ``requires``, optional and alternative ones included."""
    kinds = []
    for spec in declared_requirements(module, include_unrouted=True):
        if isinstance(spec, dict):
            kinds += spec.get("one_of") or [spec["optional"]]
        else:
            kinds.append(spec)
    return kinds


def with_typed_upstream(
    table: dict[str, ModuleEntry],
    modules: dict[str, dict],
    builtin: Collection[str],
    dependencies: dict[str, tuple[str, str]],
) -> dict[str, ModuleEntry]:
    """Add the providers of the typed inputs of each contributed module to its upstream.

    Which provider a run reads depends on its configuration, so every module that can provide a
    required type counts: a change in one of them may only recompute more, never keep a stale table.
    """
    providers: dict[str, list[str]] = defaultdict(list)
    for name, module in modules.items():
        for spec in declared_products(module, include_unrouted=True).values():
            providers[spec["type"]].append(name)
    direct, routed = {}, {}
    for name, entry in table.items():
        if name in builtin or name not in modules:
            continue
        kinds = required_kinds(modules[name])
        routed[name] = tuple(dict.fromkeys((*entry.requires, *(k for k in kinds if k in dependencies))))
        named = [dependencies[kind][1] for kind in kinds if kind in dependencies]
        named += [other for kind in kinds for other in providers.get(kind, [])]
        direct[name] = [other for other in dict.fromkeys(named) if other != name]
    result = dict(table)
    for name, named in direct.items():
        upstream, waiting = dict.fromkeys(table[name].upstream), list(named)
        while waiting:
            other = waiting.pop(0)
            if other == name or other in upstream:
                continue
            upstream[other] = None
            waiting += direct.get(other, [])
            waiting += table[other].upstream if other in table else ()
        result[name] = replace(table[name], upstream=tuple(upstream), requires=routed[name])
    return result


def load_table(repo: Path) -> dict[str, ModuleEntry]:
    repo = Path(repo)
    raw = legacy_entries(repo)
    builtin = builtin_names(repo)
    modules = {item["name"]: item for item in discover(repo)}
    names = set(builtin) | set(modules)
    try:
        input_names = configured_input_names(repo, list(modules.values()), SHARED_INPUTS, fallback=INPUTS)
        dependencies = product_dependencies(repo, descriptions=modules.values())
    except ValueError as exc:
        raise malformed(str(exc), str(repo)) from exc
    templates = {}

    def defaults(name: str) -> dict:
        if name not in templates:
            directory = modules[name]["dir"] if name in modules else repo / "modules" / name
            path = directory / "config.yaml"
            if name in builtin and not path.is_file():
                path = repo / "config/modules" / f"{name}.yaml"
            templates[name] = read_yaml(path)
        return templates[name]

    table = {}
    for name, item in raw.items():
        if name not in names:
            raise malformed(f"unknown module {name}")
        table[name] = parse_entry(name, item, names, defaults, TABLE_RELATIVE, input_names=input_names)
    for module in ordered_declarations(modules):
        entry = module_entry(
            module, builtin, names, defaults, table, input_names=input_names, dependencies=dependencies
        )
        if entry is not None:
            table[entry.name] = entry
    try:
        return with_typed_upstream(table, modules, builtin, dependencies)
    except ValueError as exc:
        raise malformed(str(exc), str(repo)) from exc
