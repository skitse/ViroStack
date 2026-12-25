"""Versioned project configuration shared by native Snakemake and the CLI.

Loading has no filesystem mutations and never searches for an implicit project.
Data paths resolve against project.root; config references against their owner.
"""

from __future__ import annotations

import copy
import csv
import importlib.util
import json
import re
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, NoReturn

import yaml

from control.errors import ConfigError
from control.module_hooks import (
    bind_hook,
    compatibility_export,
    compatibility_export_paths,
    run_configuration_hooks,
)
from control.modules import discover as _discover
from control.modules import ordered_rule_paths
from control.run_layout import layout
from control.product_bindings import (
    ABUNDANCE_KIND,
    Product,
    explicit_products,
    produced_products,
    resolve_abundance_source,
    select_product,
    validate_requirements,
)
from control.modules import (
    archived_configuration_set,
    builtin_names,
    configuration_records,
    configured_input_names,
    environment_index,
    environment_path,
    legacy_module_template,
    module_template,
    module_templates,
    rule_paths,
    sample_requirements,
)
from lib.abundance_bundle import ABUNDANCE_METRICS
from lib.atomic_json import atomic_json
from lib.feature_products import PRODUCT_TYPES, declared_requirements, name_ok
from lib.legacy_routing import legacy_routes

REPO = Path(__file__).resolve().parents[3]
BUILTIN_ORDER = builtin_names(REPO)
# Modules added as directories under modules/ (control/modules.py), after the built-in ones.
DISCOVERED = _discover(REPO, BUILTIN_ORDER)
MODULES = BUILTIN_ORDER + tuple(module["name"] for module in DISCOVERED)
SHARED_INPUTS = frozenset({"proteins", "gff"})
INPUTS = configured_input_names(REPO, _discover(REPO), SHARED_INPUTS)
SAMPLE_MODULES = sample_requirements(REPO, _discover(REPO))
SAMPLE_COLUMNS = {"sample", "read1", "read2", "contigs", "viral_candidates", "viral_candidates_provenance"}
SUMMARY_MATRICES = ABUNDANCE_METRICS
# A configuration written before defaults_contract was retired may still name it; it is ignored
# because each run records its materialised effective configuration (module defaults merged).
RETIRED_FIELDS = {"defaults_contract"}


def __getattr__(name: str) -> Any:
    """Resolve a previously public configuration symbol from its declared owner."""
    if name == "__all__":
        current = {symbol for symbol in globals() if not symbol.startswith("_")}
        return sorted(current | compatibility_export_paths(REPO, "config").keys())
    if name.startswith("_"):
        raise AttributeError(name)
    return compatibility_export(REPO, "config", name)


def rule_files(repo: str | Path, entries: Iterable[str] | None = None) -> list[Path]:
    """Resolve declared rules, with the historical low-level route for older callers."""
    try:
        root = Path(repo)
        if entries is None:
            return ordered_rule_paths(root)
        return rule_paths(root, tuple(entries), builtin_names(root))
    except (OSError, ValueError, yaml.YAMLError) as exc:
        raise ConfigError(str(exc), code="CFG017") from exc


def read_yaml(path: str | Path) -> dict:
    path = Path(path)
    try:
        value = yaml.safe_load(path.read_text())
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f"Cannot read configuration {path}: {exc}", code="CFG001") from exc
    if not isinstance(value, dict):
        raise ConfigError(f"Expected a YAML mapping in {path}", code="CFG001")
    return value


def load_module_defaults(repo: Path) -> dict[str, dict]:
    """The module templates of this checkout: the only source of default values."""
    defaults = {}
    for name, template in module_templates(repo).items():
        if not template.is_file():
            raise ConfigError(f"Missing module defaults template: {template}", code="CFG002")
        defaults[name] = read_yaml(template)
    return defaults


# Accepted from 9.23.1 (the version of the recorded real-tool runs); workflow/envs/controller.yaml installs
# 9.27.1 and CI also runs the newest 9.x release.
MIN_SNAKEMAKE = (9, 23, 1)


def check_controller_version(installed: str | None = None) -> None:
    """Accept a final Snakemake 9 release from 9.23.1 on; Snakemake 10 may change the APIs used here."""
    from importlib.metadata import version

    installed = installed if installed is not None else version("snakemake")
    parts = installed.split(".")
    numeric = len(parts) == 3 and all(part.isdigit() for part in parts)
    release = tuple(int(part) for part in parts) if numeric else None
    if release is None or release[0] != 9 or release < MIN_SNAKEMAKE:
        raise ConfigError(
            f"Snakemake 9 from 9.23.1 on is required (a final release); detected {installed}", code="CFG003"
        )


def require_explicit_config(effective: dict, source: str | Path) -> None:
    """Reject command-line overrides: only the named configuration is authoritative."""
    declared = read_yaml(source)

    def same(left: Any, right: Any) -> bool:
        if type(left) is not type(right):
            return False
        if isinstance(left, dict):
            return left.keys() == right.keys() and all(same(left[key], right[key]) for key in left)
        if isinstance(left, list):
            return len(left) == len(right) and all(same(a, b) for a, b in zip(left, right, strict=True))
        return left == right

    if not same(effective, declared):
        raise ConfigError(
            "Snakemake config overrides are not supported; edit the explicit config file and create a new snapshot",
            code="CFG004",
        )


def keys(value: object, allowed: Iterable[str], label: str) -> None:
    if not isinstance(value, dict):
        raise ConfigError(f"{label} must be a mapping", code="CFG005")
    unexpected = set(value) - set(allowed)
    if unexpected:
        raise ConfigError(f"Unknown {label} field(s): {', '.join(sorted(unexpected))}", code="CFG005")


def resolve(value: object, base: str | Path) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError("A nonempty path string is required", code="CFG006")
    path = Path(value).expanduser()
    return (path if path.is_absolute() else Path(base) / path).resolve()


def _setting_path_ok(path: object) -> bool:
    """A setting name, or a dotted path to a nested one (``extensions.name``)."""
    return isinstance(path, str) and all(name_ok(part) for part in path.split("."))


def nested_setting(settings: object, path: str) -> tuple[bool, Any]:
    """Return (True, value) for a dotted setting path present in ``settings``, else (False, None)."""
    value = settings
    for part in path.split("."):
        if not isinstance(value, dict) or part not in value:
            return False, None
        value = value[part]
    return True, value


def moved_parameters(declaration: dict) -> dict[str, dict]:
    """Read compatibility metadata for settings that moved or were removed."""
    moves = declaration.get("moved_parameters", {})
    if not isinstance(moves, dict):
        raise ConfigError("module.yaml moved_parameters must be a mapping", code="CFG006")
    for old, entry in moves.items():
        if (
            not _setting_path_ok(old)
            or not isinstance(entry, dict)
            or not {"to", "after"} <= entry.keys() <= {"to", "after", "template_before", "template_after"}
        ):
            raise ConfigError(f"Invalid moved parameter declaration for {old!r}", code="CFG006")
        target = entry["to"]
        if target is not None and (
            not isinstance(target, str)
            or len(target.split(".")) != 2
            or any(not name_ok(part) for part in target.split("."))
        ):
            raise ConfigError(f"Invalid target for moved parameter {old!r}", code="CFG006")
        anchors = entry["after"]
        if (
            not isinstance(anchors, list)
            or not anchors
            or any(not _setting_path_ok(anchor) for anchor in anchors)
        ):
            raise ConfigError(f"Invalid display position for moved parameter {old!r}", code="CFG006")
        for key in ("template_before", "template_after"):
            names = entry.get(key, [])
            if not isinstance(names, list) or any(not _setting_path_ok(item) for item in names):
                raise ConfigError(
                    f"Invalid template display position for moved parameter {old!r}", code="CFG006"
                )
    return moves


def reject_moved_parameters(module: str, overrides: object, declaration: dict, source: Path) -> None:
    """A retired editable key requires an explicit move, which keeps snapshots unambiguous."""
    if not isinstance(overrides, dict):
        return
    for old, entry in moved_parameters(declaration).items():
        if nested_setting(overrides, old)[0]:
            if entry["to"] is None:
                raise ConfigError(
                    f"modules.{module}.parameters.{old} has been removed",
                    code="CFG006",
                    next_step=(
                        f"Remove `{old}` from the {module} options in `{source}` and rerun "
                        "`python scripts/pipeline.py check --config CONFIG`."
                    ),
                )
            owner, parameter = entry["to"].split(".")
            destination = f"modules.{owner}.parameters.{parameter}"
            raise ConfigError(
                f"modules.{module}.parameters.{old} has moved to {destination}",
                code="CFG006",
                next_step=(
                    f"Remove `{old}` from the {module} options in `{source}`. "
                    f"Set `{destination}` in CONFIG and rerun `python scripts/pipeline.py check --config CONFIG`."
                ),
            )


def merge_settings(defaults: dict, override: object, label: str) -> dict:
    """Merge explicitly supplied settings, rejecting misspelled template fields."""
    if not isinstance(override, dict):
        raise ConfigError(f"{label} must be a mapping", code="CFG005")
    result = copy.deepcopy(defaults)
    for name, value in override.items():
        if name not in defaults:
            raise ConfigError(f"Unknown {label}.{name}; see the module configuration template", code="CFG005")
        original = defaults[name]
        if isinstance(original, dict):
            # Mapping keys come from the declared template, including an empty template.
            result[name] = merge_settings(original, value, f"{label}.{name}")
        else:
            if original is not None:
                valid = (
                    type(value) is int
                    if type(original) is int
                    else type(value) in (int, float)
                    if type(original) is float
                    else isinstance(value, type(original))
                )
                if isinstance(original, bool):
                    valid = isinstance(value, bool)
                if not valid:
                    raise ConfigError(f"{label}.{name} has an invalid type", code="CFG006")
            result[name] = copy.deepcopy(value)
    return result


IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
CONFIG_KEYS = {
    "schema_version",
    "project",
    "assay",
    "samples",
    "run",
    "modules",
    "inputs",
    "databases",
    "reuse",
}
REUSE_KEYS = {
    "schema_version",
    "source_run",
    "source_run_identity",
    "source_attempt",
    "source_release",
    "entries",
    "not_reused",
    "modules_disabled",
}
REUSE_ENTRY_KEYS = {"module", "product", "relative_path", "path", "sha256", "bytes", "binds"}


def load_reuse_record(value: Any, base: Path, sources: list[Path]) -> dict:
    """The reuse record of an extended run: a path to its JSON file or the same mapping inline."""
    if isinstance(value, str):
        file = resolve(value, base)
        sources.append(file)
        try:
            value = json.loads(file.read_text())
        except (OSError, ValueError) as exc:
            raise ConfigError(f"Cannot read reuse record {file}: {exc}", code="REU010") from exc
    value = (
        {key: item for key, item in value.items() if key != "created"} if isinstance(value, dict) else value
    )
    keys(value, REUSE_KEYS, "reuse")
    if value.get("schema_version") != 1 or not isinstance(value.get("entries"), list):
        raise ConfigError("reuse record needs schema_version 1 and an entries list", code="REU010")
    for entry in value["entries"]:
        keys(entry, REUSE_ENTRY_KEYS, "reuse entry")
        if not entry.get("sha256") or not entry.get("path"):
            raise ConfigError("every reuse entry needs a path and sha256", code="REU010")
    return value


def _abundance_choice_ok(choice: object) -> bool:
    """``MODULE`` or ``import.NAME``."""
    if not isinstance(choice, str):
        return False
    parts = choice.split(".")
    named = all(name_ok(part) for part in parts)
    return named and (len(parts) == 1 or (len(parts) == 2 and parts[0] == "import"))


class Context:
    def __init__(self, raw: dict, source: str | Path, repo: str | Path) -> None:
        """Read one configuration in a fixed order: each step uses what the earlier ones resolved."""
        self.repo = Path(repo).resolve()
        self._legacy_products, self._read_routes = legacy_routes(self.repo)
        self.source = Path(source).resolve()
        self.config_sources = [self.source]
        self._check_version(raw)
        module_defaults = load_module_defaults(self.repo)
        project_id = self._read_locations(raw)
        self.targets = []
        self.requirements = []
        self.input_paths = set()
        self.sample_rows = {}
        self._modules = {}
        descriptions = _discover(self.repo)
        inherited = _discover(REPO) if self.repo != REPO else []
        guarded = [] if archived_configuration_set(self.repo, "INPUTS") is not None else descriptions
        typed_imports, imported = self._read_inputs(raw.get("inputs") or {}, descriptions)
        samples_path = self._read_samples(raw.get("samples"))
        declarations = {module["name"]: module for module in descriptions}
        self._read_modules(raw.get("modules") or {}, module_defaults, declarations)
        self._read_products(descriptions, declarations, imported)
        run_configuration_hooks(self, guarded, inherited, "validate")
        self._require_samples(descriptions)
        run_configuration_hooks(self, guarded, inherited, "notice")
        self._check_assay(raw["assay"], configuration_records(guarded, inherited, "assay_requirement"))
        self._read_databases(raw.get("databases"))
        self.reuse = None
        if raw.get("reuse"):
            self.reuse = load_reuse_record(raw["reuse"], self.source.parent, self.config_sources)
        self.config = self._effective(project_id, raw["assay"], samples_path, typed_imports)
        self._resolve_needed_inputs()
        run_configuration_hooks(self, guarded, inherited, "initialize")

    def _check_version(self, raw: dict) -> None:
        """Known top-level fields and schema version; a retired field becomes a notice."""
        keys(raw, CONFIG_KEYS | RETIRED_FIELDS, "config")
        if type(raw.get("schema_version")) is not int or raw["schema_version"] != 1:
            raise ConfigError(
                "schema_version must be 1; this release reads only version-1 configurations", code="CFG007"
            )
        self.notices = [
            f"NOTICE: {name} in {self.source} is no longer used and was ignored; "
            "the run records its effective configuration instead. You may delete the line."
            for name in sorted(RETIRED_FIELDS & set(raw))
        ]

    def _read_locations(self, raw: dict) -> str:
        """Set the project root and the run directory; return the project identifier."""
        keys(raw.get("project"), {"id", "root"}, "project")
        self.project = resolve(raw["project"].get("root"), self.source.parent)
        project_id = raw["project"].get("id")
        if not isinstance(project_id, str) or not IDENTIFIER.fullmatch(project_id):
            raise ConfigError("project.id must be a safe nonempty identifier", code="CFG006")
        if raw.get("assay") not in {"metagenome", "virome"}:
            raise ConfigError("assay must be metagenome or virome", code="CFG006")
        keys(raw.get("run"), {"directory"}, "run")
        self.run = resolve(raw["run"].get("directory"), self.project)
        if self.run == self.project or self.run == self.repo or self.repo in self.run.parents:
            raise ConfigError(
                "run.directory must be separate from the project root and source repository", code="CFG010"
            )
        if self.run in self.source.parents:
            raise ConfigError("Editable config must be outside the run directory", code="CFG010")
        return project_id

    def _read_inputs(self, supplied: dict, descriptions: list[dict]) -> tuple[dict, list]:
        """Set the named inputs and the chosen abundance set; return the typed imports as (declared, bound)."""
        try:
            allowed = configured_input_names(self.repo, descriptions, SHARED_INPUTS, fallback=INPUTS)
        except ValueError as exc:
            raise ConfigError(str(exc), code="CFG006") from exc
        keys(supplied, allowed | {"products", "abundance_set"}, "inputs")
        self._inputs = {
            key: self._external(supplied[key]) for key in supplied if key in allowed and supplied[key]
        }
        try:
            typed_imports, imported = explicit_products(supplied.get("products", {}), self._external)
        except ConfigError:
            raise
        except ValueError as exc:
            raise ConfigError(str(exc), code=getattr(exc, "code", "CFG006")) from exc
        self.input_paths.update(Path(file) for product in imported for file in product.files.values())
        # Which abundance set every consumer reads (audit V48, V30): resolved once, by abundance_source().
        self._abundance_choice = supplied.get("abundance_set")
        if self._abundance_choice is not None and not _abundance_choice_ok(self._abundance_choice):
            raise ConfigError(
                "inputs.abundance_set must name an imported abundance set (import.NAME) or a module "
                "that produces abundance_set@1 in this run",
                code="CFG023",
            )
        self._abundance_source = None
        return typed_imports, imported

    def _read_samples(self, declared: str | None) -> Path | None:
        """Read the samples table into ``sample_rows`` and ``samples``; return its path."""
        path = None
        if declared is not None:
            path = resolve(declared, self.project)
            self.input_paths.add(path)
            try:
                with path.open(newline="") as handle:
                    reader = csv.DictReader(handle, delimiter="\t")
                    if not reader.fieldnames or "sample" not in reader.fieldnames:
                        raise ConfigError("samples table requires a sample column", code="CFG011")
                    if len(reader.fieldnames) != len(set(reader.fieldnames)):
                        raise ConfigError("samples table has duplicate column names", code="CFG011")
                    for row in reader:
                        self._add_sample(row)
            except OSError as exc:
                raise ConfigError(f"Cannot read samples table {path}: {exc}", code="CFG011") from exc
        self.samples = list(self.sample_rows)
        return path

    def _add_sample(self, row: dict) -> None:
        if None in row:
            raise ConfigError("samples table row has extra fields", code="CFG011")
        name = row.get("sample", "").strip()
        if not name or not IDENTIFIER.fullmatch(name):
            raise ConfigError(f"Unsafe or empty sample ID: {name!r}", code="CFG011")
        if name in self.sample_rows:
            raise ConfigError(f"Duplicate sample ID: {name}", code="CFG011")
        normalized = {key: (value or "").strip() for key, value in row.items()}
        for key in SAMPLE_COLUMNS - {"sample"}:
            if normalized.get(key):
                normalized[key] = self._external(normalized[key])
        self.sample_rows[name] = normalized

    def _read_modules(self, choices: dict, module_defaults: dict, declarations: dict[str, dict]) -> None:
        """Merge each module's settings into its defaults; every module of the checkout gets an entry."""
        keys(choices, module_defaults, "modules")
        for name, defaults in module_defaults.items():
            entry = choices.get(name, {"enabled": False})
            keys(entry, {"enabled", "config", "parameters"}, f"modules.{name}")
            if type(entry.get("enabled", False)) is not bool:
                raise ConfigError(f"modules.{name}.enabled must be true or false", code="CFG006")
            if "config" in entry and "parameters" in entry:
                raise ConfigError(f"modules.{name}: choose config or parameters, not both", code="CFG006")
            settings, source = self._module_settings(name, entry)
            reject_moved_parameters(name, settings, declarations.get(name, {}), source)
            self._modules[name] = {
                "enabled": entry.get("enabled", False),
                "parameters": merge_settings(defaults, settings, f"modules.{name}"),
            }

    def _module_settings(self, name: str, entry: dict) -> tuple[dict, Path]:
        """A module's own settings and the file that states them."""
        if not entry.get("config"):
            return entry.get("parameters", {}), self.source
        source = resolve(entry["config"], self.source.parent)
        if source == legacy_module_template(self.repo, name) and not source.is_file():
            source = module_template(self.repo, name)
        self.config_sources.append(source)
        return read_yaml(source), source

    def _read_products(self, descriptions: list[dict], declarations: dict[str, dict], imported: list) -> None:
        """Collect what the enabled modules and the imports provide and check what the modules require."""
        builtins = frozenset(builtin_names(self.repo))
        self._contributed = {name: module for name, module in declarations.items() if name not in builtins}
        try:
            self._products = [
                *imported,
                *produced_products(descriptions, self.enabled, self.result, settings=self.module),
            ]
            validate_requirements(descriptions, self.enabled, self._products)
            if self._abundance_choice is not None:
                self.abundance_source()
            self.bound_products = {}
            self._product_needs = {
                name: declared_requirements(module)
                for name, module in self._contributed.items()
                if name in self._modules and self.enabled(name)
            }
        except ValueError as exc:
            raise ConfigError(str(exc), code=getattr(exc, "code", "CFG006")) from exc

    def _require_samples(self, descriptions: list[dict]) -> None:
        """Without a samples table, no enabled module may need a sample."""
        if self.samples:
            return
        try:
            required = sample_requirements(self.repo, descriptions, fallback=SAMPLE_MODULES)
        except ValueError as exc:
            raise ConfigError(str(exc), code="CFG006") from exc
        needing = {name for name in self._modules if name in required and self.enabled(name)}
        needing |= {
            name
            for name, needs in self._product_needs.items()
            if any(self._legacy_products.get(kind, {}).get("scope") == "sample" for kind in needs)
        }
        if needing:
            raise ConfigError(
                "These enabled modules require at least one sample: " + ", ".join(sorted(needing)),
                code="CFG012",
            )

    def _check_assay(self, assay: str, records: dict[str, dict]) -> None:
        for name, module in records.items():
            if name not in self._modules or not self.enabled(name):
                continue
            requirement = module["assay_requirement"]
            if (
                not isinstance(requirement, dict)
                or set(requirement) != {"assay", "message"}
                or not all(isinstance(value, str) and value for value in requirement.values())
            ):
                raise ConfigError(f"{name}: invalid assay_requirement", code="CFG006")
            if assay != requirement["assay"]:
                raise ConfigError(requirement["message"], code="CFG013")

    def _read_databases(self, declared: str | None) -> None:
        self.databases = {}
        # Names a selected tool asked for without a configured path, in the order asked (db()).
        self.missing_databases = []
        if not declared:
            return
        file = resolve(declared, self.source.parent)
        self.config_sources.append(file)
        for name, entry in read_yaml(file).items():
            keys(entry, {"path", "version", "manifest"}, f"databases.{name}")
            if not entry.get("path"):
                continue
            self.databases[name] = {**entry, "path": self._external(entry["path"])}
            if entry.get("manifest"):
                self.databases[name]["manifest"] = self._external(entry["manifest"])

    def _effective(self, project_id: str, assay: str, samples: Path | None, typed_imports: dict) -> dict:
        """The resolved configuration a run records."""
        inputs = {**self._inputs, "products": typed_imports} if typed_imports else self._inputs
        if self._abundance_choice is not None:
            inputs = {**inputs, "abundance_set": self._abundance_choice}
        config = {
            "schema_version": 1,
            "project": {"id": project_id, "root": str(self.project)},
            "assay": assay,
            "samples": str(samples) if samples is not None else None,
            "run": {"directory": str(self.run)},
            "inputs": inputs,
            "databases": self.databases,
            "modules": self._modules,
        }
        if self.reuse is not None:
            config["reuse"] = self.reuse
        return config

    def _resolve_needed_inputs(self) -> None:
        """Resolve every routed product an enabled module needs, which records its files as inputs."""
        requirements = {kind for needs in self._product_needs.values() for kind in needs}
        for kind, spec in self._legacy_products.items():
            if kind not in requirements:
                continue
            for sample in self.samples if spec["scope"] == "sample" else (None,):
                self.input_product(kind, sample)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        return bind_hook(self, name)

    def abundance_source(self) -> tuple[str | None, tuple[Product, ...]]:
        """(source, abundance sets) every consumer of this run reads: the one place that decides.

        The source is ``inputs.abundance_set`` when set, else the only available one (an import or a
        module declaring abundance_set@1); with more than one and no choice, CFG023. Consumers see
        only its sets."""
        if self._abundance_source is None:
            try:
                self._abundance_source = resolve_abundance_source(self._products, self._abundance_choice)
            except ValueError as exc:
                raise ConfigError(str(exc), code=getattr(exc, "code", "CFG006")) from exc
        return self._abundance_source

    def products(self, kind: str) -> tuple[Product, ...]:
        """List enabled providers and explicit imports of one declared data type.

        For abundance sets, only those of the run's one source (abundance_source)."""
        if kind not in PRODUCT_TYPES:
            raise ConfigError(f"Unknown product type {kind!r}", code="CFG006")
        if kind == ABUNDANCE_KIND:
            return self.abundance_source()[1]
        return tuple(product for product in self._products if product.kind == kind)

    def product(self, kind: str, *, name: str | None = None) -> Product:
        """Bind one data product; explicit imports take priority over producers.

        An abundance set comes from the run's one source; a name outside it is CFG023."""
        candidates = self._products
        if kind == ABUNDANCE_KIND:
            source, candidates = self.abundance_source()
            if name is not None and name not in {item.name for item in candidates}:
                if not any(item.kind == kind and item.name == name for item in self._products):
                    raise ConfigError(f"No provider for {kind} named {name!r}", code="CFG006")
                raise ConfigError(
                    f"{name} is not an abundance set of the source this run reads ({source}); one run "
                    "reads one abundance set",
                    code="CFG023",
                )
        try:
            selected = select_product(candidates, kind, name=name)
        except ValueError as exc:
            raise ConfigError(str(exc), code=getattr(exc, "code", "CFG006")) from exc
        self.bound_products[selected.name] = selected
        return selected

    def _external(self, value: object) -> str:
        path = resolve(value, self.project)
        if path == self.run or self.run in path.parents:
            raise ConfigError(f"External input cannot be inside this run: {path}", code="CFG010")
        return str(path)

    def enabled(self, name: str) -> bool:
        if name not in self._modules:
            raise ConfigError(f"Unknown module {name}", code="CFG014")
        return self._modules[name]["enabled"]

    def module(self, name: str) -> dict:
        return copy.deepcopy(self._modules[name]["parameters"])

    def chunk_count(self, module: str, step: str) -> int:
        """How many chunks ``step`` of ``module`` is split into: ``chunks.STEP`` of its template (default 1,
        operational). 1 means the module's unsplit rule; see ``workflow/scripts/lib/chunks.py``."""
        chunks = self._modules[module]["parameters"].get("chunks")
        if not isinstance(chunks, dict) or step not in chunks:
            raise ConfigError(
                f"modules.{module}.parameters.chunks.{step} is not in the module template", code="CFG005"
            )
        count = chunks[step]
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ConfigError(
                f"modules.{module}.parameters.chunks.{step} must be a positive integer", code="CFG006"
            )
        return count

    def result(self, module: str, *parts: str) -> str:
        return str(self.run.joinpath("results", module, *parts))

    def work(self, module: str, *parts: str) -> str:
        return str(self.run.joinpath("work", module, *parts))

    def log(self, module: str, *parts: str) -> str:
        return str(self.run.joinpath("logs", module, *parts))

    def script(self, relative: str) -> str:
        return str(self.repo / "workflow/scripts" / relative)

    def _require(self, kind: str, name: str, path: str | Path) -> str:
        item = {"kind": kind, "name": name, "path": str(path)}
        if item not in self.requirements:
            self.requirements.append(item)
        return str(path)

    def env(self, name: str) -> str:
        # workflow/envs or a module directory's envs/ (control.modules); read once per context.
        if getattr(self, "_environments", None) is None:
            try:
                self._environments = environment_index(self.repo)
            except ValueError as exc:
                raise ConfigError(str(exc), code="ENV004") from exc
        return self._require("environment", name, environment_path(self.repo, name, self._environments))

    def data_path(self, value: object) -> str:
        path = self._external(value)
        self.input_paths.add(Path(path))
        return path

    def db(self, name: str) -> str:
        # A missing database is collected rather than raised, so the Snakefile can name every one the
        # selected modules need in a single RES001 (missing_database_error) once all modules are read.
        if name not in self.databases:
            if name not in self.missing_databases:
                self.missing_databases.append(name)
            return f"<databases.{name}.path is not set>"
        return self._require("database", name, self.databases[name]["path"])

    def missing_database_error(self) -> ConfigError | None:
        """RES001 naming every database a selected tool asked for, or None."""
        if not self.missing_databases:
            return None
        return ConfigError(
            "\n".join(
                f"databases.{name}.path is required by a selected tool" for name in self.missing_databases
            ),
            code="RES001",
        )

    require_db = db

    def reads(self, sample: str, before: str | None = None) -> tuple[str, ...]:
        for module, spec in self._read_routes:
            if module in self._modules and self.enabled(module) and before not in spec["skip_before"]:
                return tuple(self.result(module, sample, file) for file in spec["files"])
        row = self.sample_rows[sample]
        if not row.get("read1") or not row.get("read2"):
            raise ConfigError(
                f"sample {sample}: paired read1/read2 are required for the selected module", code="CFG015"
            )
        return tuple(self.data_path(row[key]) for key in ("read1", "read2"))

    def input_product(self, kind: str, sample: str | None = None) -> Any:
        """Resolve a declared product through the existing native or explicit import routes."""
        route = self._legacy_products.get(kind)
        if route:
            if route["scope"] == "run" and sample is None:
                return getattr(self, route["method"])()
            if route["scope"] == "sample" and sample in self.sample_rows:
                return getattr(self, route["method"])(sample)
        raise ConfigError(f"Unknown requested product or missing sample for {kind!r}", code="CFG015")

    def needs_native_runtime(self) -> bool:
        layouts = layout(self.repo)
        return any(
            self.enabled(name) and not (name in layouts and layouts[name]["portable"])
            for name in self._modules
        )

    def proteins(self) -> str:
        path = self._inputs.get("proteins")
        return self.data_path(path) if path else self.work("genes", "proteins.faa")


def load_context(source: str | Path, repo: str | Path) -> Context:
    return Context(read_yaml(source), source, repo)


def imported_membership_error(
    members: str | Path, clusters: str | Path, id_column: str = "joint_id"
) -> str | None:
    """What breaks the vOTU membership rules in imported clusters and their member manifest, or None.

    The rules are workflow/scripts/catalogs/membership.py of this release (audit V54), the ones the
    summary applies when it reads the tables; callers raise with their own code.
    """
    path = Path(__file__).resolve().parents[1] / "catalogs/membership.py"
    spec = importlib.util.spec_from_file_location("virostack_membership", path)
    rules = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rules)
    try:
        rules.check(rules.read_clusters(clusters), rules.read_manifest(members, id_column), clusters, members)
    except ValueError as exc:
        return str(exc).removeprefix(f"[{rules.CODE}] ")
    return None


class OtherWildcard(Exception):
    """An input function needs a wildcard other than `sample`; inspection cannot resolve it."""


class SampleWildcards:
    """Wildcards for inspection: `sample` (when the rule has one) and nothing else."""

    def __init__(self, sample: str | None = None) -> None:
        self._sample = sample

    def __getattr__(self, name: str) -> str:
        if name == "sample" and self._sample is not None:
            return self._sample
        raise OtherWildcard(name)

    def __getitem__(self, name: str) -> str:
        return self.__getattr__(name)


def input_functions(rule: Any) -> list[Callable]:
    """The callables among a rule's inputs, including ones wrapped by ancient(), directory() etc."""
    found = []
    for item in rule.input:
        function = item if callable(item) else getattr(getattr(item, "_file", None), "callable", None)
        if function is not None:
            found.append(function)
    return found


def stop_reading_modules(problem: ConfigError, inspect_file: str | None = None) -> NoReturn:
    """Raise a module file's ConfigError, handing its code to check/plan's inspection file.

    Without the inspection record, check reports any Snakemake failure as RUN001.
    """
    if inspect_file:
        atomic_json(inspect_file, {"error": {"code": problem.code, "message": str(problem)}})
    raise problem


def module_file_error(exc: Exception, rule_path: str | Path, repo: Path) -> ConfigError | None:
    """The ConfigError for an exception raised while a module file is read, or None to re-raise it.

    A module's own parameter check (``raise ValueError`` in its rules.smk) becomes CFG006 naming the file.
    """
    if isinstance(exc, ConfigError):
        return exc
    if isinstance(exc, ValueError):
        return ConfigError(f"{exc} ({Path(rule_path).relative_to(repo)})", code="CFG006")
    return None


def database_inputs(ctx: Context, rules: Iterable[Any]) -> None:
    """Fixed rule inputs inside a configured database directory.

    No rule makes them, so they must exist before the run; recording them in ctx.input_paths lets
    check and plan list them as RES005 instead of Snakemake failing on a missing input. Input
    functions and wildcard paths are left to the jobs.
    """
    roots = [Path(entry["path"]) for entry in ctx.databases.values()]
    for rule in rules:
        for item in rule.input:
            if callable(item) or getattr(getattr(item, "_file", None), "callable", None) is not None:
                continue
            path = Path(str(item))
            if "{" in str(item) or any(path == root for root in roots):
                continue
            if any(path.is_relative_to(root) for root in roots):
                ctx.input_paths.add(path)


def resolve_input_functions(ctx: Context, rules: Iterable[Any]) -> None:
    """Call every rule's input functions once per sample, as a job would.

    Snakemake evaluates input functions only when it builds jobs, so `--list-rules` alone never
    registers the reads, contigs or candidates they ask for. Calling them here records those paths
    in ctx.input_paths (and raises the same ConfigError a job would), for every rule of every
    enabled module, without a hand-kept list of modules. A function that needs another wildcard
    (tool, policy, ...) is skipped: sample inputs are only reached through `wc.sample`. Any other
    exception propagates, as it would when Snakemake builds that job.
    """
    for rule in rules:
        functions = input_functions(rule)
        samples = ctx.samples if "sample" in rule.wildcard_names else [None]
        for sample in samples if functions else []:
            for function in functions:
                try:
                    function(SampleWildcards(sample))
                except OtherWildcard:
                    continue
