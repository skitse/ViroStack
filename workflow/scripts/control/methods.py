"""Methods draft, software list and citations, written from a run's own records.

``pipeline.py methods --run RUN`` reads ``provenance/run.json`` (installed packages of every
environment, database versions) and the latest attempt's ``effective-config.json`` (enabled
modules with their merged settings). It writes ``methods.md`` (one paragraph per enabled
module that computes something, stating what it did and with which settings; the offline report
has none), then software, databases and all settings), ``software.tsv`` and ``references.bib``
(the subset of ``docs/references/references.bib`` the run used). Versions and settings come
from the run, never from today's defaults. The text is a draft for the authors to edit.

A run made by ``extend --from-run`` that reused a module has the module off in its
own configuration; its draft still gets that module's paragraph when the owner's ``methods.py`` offers
``reused(effective, run)`` and ``reused_paragraph(record)``: written from the source run's records
(settings of the attempt the reuse record names, tool versions) and naming that run by its directory
name and identity. Its software comes from the source run, its settings table is the source run's.
"""

from __future__ import annotations

import csv
import json
import re
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from control.config import (
    ConfigError,
    moved_parameters,
    nested_setting,
)
from control.modules import builtin_names, describe
from control.method_registry import load_method_registry
from control.module_api import load_api
from control.module_hooks import compatibility_export, compatibility_export_paths
from control.owner_declarations import ordered_owner_data
from control.modules import module_dirs

_REPO = Path(__file__).resolve().parents[3]
TOOLS, DATABASE_CITATIONS, VERSION_PREFIX, EXTRA_CITATIONS, _ = load_method_registry(_REPO)
_METHOD_OWNERS = [describe(directory) for directory in module_dirs(_REPO)]
_READ_SOURCES = tuple(
    (owner, record["text"])
    for owner, record in ordered_owner_data(
        _REPO, "method_read_sources", descriptions=_METHOD_OWNERS
    ).values()
)

# tool key -> (display name, package names to look up, citation key or None)


class RunContext:
    """What the rest of the run supplies to a module: enabled modules and declared inputs.

    Built from the attempt's effective configuration. Without one (a paragraph rendered on its own),
    no other module is enabled and no input file is declared.
    """

    def __init__(self, config: dict | None = None) -> None:
        self.has_config = config is not None
        config = config or {}
        self.modules = config.get("modules") or {}
        self.inputs = config.get("inputs") or {}
        # The reuse record of a run made by ``extend --from-run`` (control/reuse.py), or None.
        self.reuse = config.get("reuse") if isinstance(config.get("reuse"), dict) else None

    def enabled(self, module: str) -> bool:
        return bool((self.modules.get(module) or {}).get("enabled"))

    def parameters(self, module: str) -> dict | None:
        return (self.modules.get(module) or {}).get("parameters")

    def predicts_proteins(self) -> bool:
        """Whether the run used protein prediction instead of a supplied protein file."""
        return not self.inputs.get("proteins")

    def reads(self) -> str:
        """The reads CTX.reads() hands to read-based modules."""
        for owner, label in _READ_SOURCES:
            if self.enabled(owner):
                return label
        return "the supplied reads"


def _owned_method(module: str, hook: str) -> Callable | None:
    """Resolve a formatter from its owner directory in this release."""
    owners = Path(__file__).resolve().parents[3] / "modules"
    path = (owners / module / "methods.py").resolve()
    if not path.is_relative_to(owners) or not path.is_file():
        return None
    from control.module_hooks import load_hooks

    return getattr(load_hooks(path), hook, None)


def module_tools(
    module: str, p: dict, config: dict | None = None, *, include_hooks: bool = True
) -> list[str]:
    """The recorded software choices of a module's own formatter."""
    selection = _owned_method(module, "tools") if include_hooks else None
    return selection(p, RunContext(config)) if selection is not None else []


def load_run(run: Path) -> dict:
    record_path = run / "provenance/run.json"
    latest_path = run / "provenance/latest-attempt.json"
    if not record_path.is_file() or not latest_path.is_file():
        raise ConfigError(f"{run} has no recorded run identity or attempt", code="RUN003")
    record = json.loads(record_path.read_text())
    attempt = json.loads(latest_path.read_text())
    directory = run / "provenance/attempts" / attempt["attempt"]
    effective = json.loads((directory / "effective-config.json").read_text())
    attempt_record = json.loads((directory / "record.json").read_text())
    return {
        "record": record,
        "attempt": attempt,
        "attempt_record": attempt_record,
        "effective": effective,
        "snakemake": snakemake_version(run, attempt_record.get("started")),
    }


def snakemake_version(run: Path, started: str | None) -> str | None:
    """The Snakemake version the attempt ran with, from the header of its own log."""
    from control.failures import find_snakemake_log

    log = find_snakemake_log(run, started)
    found = re.search(r"Snakemake version: (\S+)", log.read_text(errors="replace")[:4096]) if log else None
    return found.group(1) if found else None


def installed_versions(environments: dict) -> dict[str, set[str]]:
    versions: dict[str, set[str]] = {}
    for packages in environments.values():
        listed = (
            packages
            if isinstance(packages, list)
            else packages.get("conda", []) + packages.get("python_distributions", [])
        )
        for package in listed:
            versions.setdefault(str(package.get("name", "")).lower(), set()).add(str(package.get("version")))
    return versions


def module_versions(
    module: str, environments: dict, versions: dict[str, set[str]], repo: Path
) -> dict[str, set[str]]:
    """Versions for one module's paragraph.

    A package installed in the module's own environments (the ``CTX.env`` names of its rules) takes the
    versions found there, so a tool installed in several environments shows the one this module ran; any
    other package keeps the run-wide versions (tools of shared steps such as gene prediction, or a
    module whose environments cannot be read)."""
    from control.reuse_equiv import module_entries

    entry = module_entries(str(Path(repo).resolve())).get(module)
    if entry is None:
        return versions
    own = installed_versions({name: environments[name] for name in entry.envs if name in environments})
    for tool, environment in TOOL_ENVIRONMENT.get(module, {}).items():
        if environment in environments:
            exact = installed_versions({environment: environments[environment]})
            own.update(
                {
                    package.lower(): exact[package.lower()]
                    for package in TOOLS[tool][1]
                    if package.lower() in exact
                }
            )
    return {**versions, **own}


# A tool whose package is also a dependency in another environment of the same module, mapped to the
# environment its rule runs in; each module declares this as `tool_environments:` in its module.yaml.
TOOL_ENVIRONMENT = {
    owner["name"]: dict(owner["tool_environments"])
    for owner in _METHOD_OWNERS
    if owner.get("tool_environments")
}


def version_of(tool: str, versions: dict[str, set[str]]) -> str:
    for name in TOOLS[tool][1]:
        found = versions.get(name.lower())
        if found:
            return VERSION_PREFIX.get(tool, "") + ", ".join(sorted(found))
    return "version not recorded"


def named(tool: str, versions: dict[str, set[str]]) -> str:
    display, _, _ = TOOLS[tool]
    version = version_of(tool, versions)
    return display if version == "version not recorded" else f"{display} {version}"


def percent(fraction: float) -> str:
    return f"{fraction * 100:g}%"


def listing(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


# The rules refuse to enable these modules with nothing selected; the sentence only covers a bare template.
_abundance_inputs = load_api(_REPO, "abundance_method_inputs")
run_default_policy = _abundance_inputs.run_default_policy
tpm_source = _abundance_inputs.tpm_source
imported_abundance_set = _abundance_inputs.imported_abundance_set
proteins_of_catalog = load_api(_REPO, "protein_method_inputs").proteins_of_catalog


def __getattr__(name: str) -> Any:
    if name == "__all__":
        public = {key for key in globals() if not key.startswith("_")}
        return sorted(public | compatibility_export_paths(_REPO, "methods").keys())
    if name.startswith("_"):
        raise AttributeError(name)
    if name in compatibility_export_paths(_REPO, "methods"):
        return compatibility_export(_REPO, "methods", name)
    for directory in module_dirs(_REPO):
        if directory.name == name and describe(directory).get("legacy_method_api"):

            def legacy(p: dict, n: Callable[[str], str], run: RunContext) -> str | None:
                return _owned_method(name, "paragraph")(p, n, run)

            legacy.__name__ = name
            return legacy
    raise AttributeError(name)


NOTHING_SELECTED = "No step of this module was selected."


# Paragraphs of the modules beyond the core chain. Each reads the module's settings `p` (template keys
# with p[key]), names tools through `n` so recorded versions appear, and asks `run` what other modules
# supplied. The wording stays within the claims (config/claims/, docs/usage/results.md): host
# predictions are computational associations, AMG and other annotations are genes carried, not expressed.


# The offline HTML preview renders products that exist; it computes nothing, so it has no methods paragraph.
NO_PARAGRAPH = {owner["name"] for owner in _METHOD_OWNERS if owner.get("method_paragraph") is False}


def paragraph(
    module: str,
    p: dict,
    v: dict[str, set[str]],
    config: dict | None = None,
    run: Path | None = None,
    *,
    declaration: str | None = None,
    include_hooks: bool = True,
) -> str | None:
    """One methods paragraph stating behaviour and settings; None for a module with no scientific step.

    ``config`` is the attempt's effective configuration, for what other modules supplied (read source,
    gene prediction, thresholds a module takes from another one). ``run`` is the run directory, for
    what the run's own records say it did (the abundance record set); without it a paragraph describes
    this release.
    """

    def n(tool: str) -> str:
        return named(tool, v)

    writer = _owned_method(module, "paragraph") if include_hooks else None
    if writer is not None:
        return writer(p, n, RunContext(config), run)
    if declaration is not None:
        return declaration
    if module in NO_PARAGRAPH:
        return None
    from control.config import DISCOVERED

    for discovered in DISCOVERED:
        if discovered["name"] == module:
            return str(discovered["methods"]).strip()
    tools = module_tools(module, p, include_hooks=include_hooks)
    if not tools:
        return f"The {module} module summarised results of other modules (ViroStack scripts)."
    return f"The {module} module used " + ", ".join(n(tool) for tool in tools) + "."


# Sentences a paragraph takes from the run's own results, appended by write_methods.


def flatten(value: Any, prefix: str = "") -> Iterator[tuple[str, Any]]:
    if isinstance(value, dict):
        for key, inner in value.items():
            yield from flatten(inner, f"{prefix}{key}.")
    else:
        yield prefix.rstrip("."), value


def recorded_setting_rows(repo: Path, name: str, modules: dict[str, dict]) -> Iterator[tuple[str, Any]]:
    """Keep the historical display position for recorded parameters that moved."""
    parameters = modules[name]["parameters"]
    directory = repo / "modules" / name
    declaration = describe(directory) if (directory / "module.yaml").is_file() else {}
    display_defaults = declaration.get("moved_parameter_display_defaults", {})
    rows = list(flatten(parameters))
    names = [name for name, _ in rows]
    canonical = names == sorted(names)
    for old, entry in moved_parameters(declaration).items():
        if nested_setting(parameters, old)[0]:
            continue
        if entry["to"] is None:
            if old not in display_defaults:
                continue
            value = display_defaults[old]
        else:
            owner, key = entry["to"].split(".")
            target = modules.get(owner, {}).get("parameters", {})
            if key in target:
                value = target[key]
            elif owner not in modules and old in display_defaults:
                value = display_defaults[old]
            else:
                continue
        position = next(
            (index + 1 for index in range(len(rows) - 1, -1, -1) if rows[index][0] in entry["after"]),
            len(rows),
        )
        if not canonical and "template_before" in entry:
            first = next(
                (index for index, row in enumerate(rows) if row[0] in entry["template_before"]),
                position,
            )
            position = first
        if not canonical and "template_after" in entry:
            last = max(
                (index + 1 for index, row in enumerate(rows) if row[0] in entry["template_after"]),
                default=position,
            )
            position = last
        rows.insert(position, (old, value))
    yield from rows


def bibliography(bib: Path) -> dict[str, str]:
    text = bib.read_text()
    entries = re.split(r"\n(?=@)", text)
    return {
        match.group(1): entry.strip()
        for entry in entries
        if (match := re.match(r"@\w+\{([^,]+),", entry.strip()))
    }


def bib_entries(keys: set[str], bib: Path) -> str:
    return "\n\n".join(entry for key, entry in bibliography(bib).items() if key in keys) + "\n"


def verified_recorded_release(data: dict, *, required: bool = False) -> Path | None:
    """Find the frozen source for a run's declarative metadata and verify its identity."""
    from control.release import verify_release
    from control.run_records import code_digest

    recorded = data["attempt_record"].get("release")
    if not recorded or not Path(recorded).is_absolute():
        if not required:
            return None
        raise ConfigError(
            "Contributed module methods require the run's recorded frozen release", code="RUN003"
        )
    release = Path(recorded)
    if not required and not release.is_dir():
        return None
    manifest = verify_release(release)
    code = (data["record"].get("scientific_identity") or {}).get("code")
    if code and code_digest(manifest["files"]) != code:
        raise ConfigError("Frozen module declarations differ from the run's recorded code", code="RUN003")
    return release


def recorded_method_declarations(
    data: dict, enabled: list[str], *, release: Path | None = None
) -> tuple[dict[str, str], dict[str, str], set[str]]:
    """Read frozen external declarations and mark hooks installed in this interpreter's release."""
    if not enabled:
        return {}, {}, set()
    from control.modules import discover

    release = release or verified_recorded_release(data, required=True)
    declarations = {item["name"]: item for item in discover(release, builtin_names(release))}
    statements, references = {}, {}
    shared = bibliography(release / "docs/references/references.bib")
    for name in enabled:
        declaration = declarations.get(name, {})
        method = declaration.get("methods")
        if not isinstance(method, str) or not method.strip():
            raise ConfigError(f"{name} has no methods in the recorded frozen release", code="RUN003")
        statements[name] = method.strip()
        keys = declaration.get("citations", [])
        if not isinstance(keys, list) or any(not isinstance(key, str) or not key.strip() for key in keys):
            raise ConfigError(f"{name} module.yaml citations must list bibliography keys", code="RUN003")
        own_file = declaration["dir"] / "references.bib"
        own = bibliography(own_file) if own_file.is_file() else {}
        for key in keys:
            entry = own.get(key) or shared.get(key)
            if entry is None or any(
                key in source and source[key] != entry for source in (references, shared)
            ):
                raise ConfigError(f"{name} cites missing or conflicting reference {key!r}", code="RUN003")
            references[key] = entry
    installed = Path(__file__).resolve().parents[3]
    # A run can reference another release for declarations. Only code installed
    # with this invocation is eligible to run as a hook.
    trusted = set(enabled) if release.resolve() == installed else set()
    return statements, references, trusted


def reused_modules(config: dict, run: Path, builtin: Iterable[str], modules: dict) -> dict[str, dict]:
    """Built-in modules that are off in the run but whose products it reused (``extend --from-run``).

    Each owner says so through its ``reused(effective, run)`` methods hook: a record with ``name``,
    ``identity``, ``attempt`` and ``error`` of the source run, and, when its records could be read,
    ``parameters``, ``effective`` and ``versions``."""
    found = {}
    for name in builtin:
        if (modules.get(name) or {}).get("enabled"):
            continue
        hook = _owned_method(name, "reused")
        record = hook(config, run) if hook is not None else None
        if record is not None:
            found[name] = record
    return found


@dataclass
class _Draft:
    """One run's records as the draft reads them."""

    run: Path
    repo: Path
    data: dict
    environments: dict
    versions: dict[str, set[str]]  # package -> versions, of this run and of runs it reused
    databases: dict
    enabled: list[str]
    reused: dict[str, dict]
    statements: dict[str, str]  # methods text of contributed modules
    references: dict[str, str]  # bibliography entries of contributed modules
    installed_extensions: set[str]
    hook_owners: set[str]

    @property
    def config(self) -> dict:
        return self.data["effective"]

    def parameters(self, name: str) -> dict:
        return self.config["modules"][name]["parameters"]


def write_methods(
    run: Path, out: Path, repo: Path, *, data: dict | None = None, frozen_release: Path | None = None
) -> list[Path]:
    draft = _read_draft(run, repo, load_run(run) if data is None else data, frozen_release)
    used = _used_tools(draft)
    rows, software_lines = _software(draft, used)
    lines = [*_opening(draft), *_steps(draft), *software_lines, *_databases(draft), *_settings(draft)]
    selected = _bibliography(draft, used)

    out.mkdir(parents=True, exist_ok=True)
    methods, software, bib = out / "methods.md", out / "software.tsv", out / "references.bib"
    methods.write_text("\n".join(lines))
    with software.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["tool", "packages", "version", "citation"], delimiter="\t"
        )
        writer.writeheader()
        writer.writerows(rows)
    bib.write_text("\n\n".join(selected.values()) + "\n")
    return [methods, software, bib]


def _read_draft(run: Path, repo: Path, data: dict, frozen_release: Path | None) -> _Draft:
    identity = data["record"].get("scientific_identity", {})
    environments = identity.get("environments", {})
    versions = installed_versions(environments)
    if data["snakemake"]:
        versions["snakemake"] = {data["snakemake"]}
    modules = data["effective"]["modules"]
    builtin = builtin_names(repo)
    contributed = sorted(
        name for name, entry in modules.items() if name not in builtin and entry.get("enabled")
    )
    statements, references, installed_extensions = recorded_method_declarations(
        data, contributed, release=frozen_release
    )
    reused = reused_modules(data["effective"], run, builtin, modules)
    own = [name for name in builtin if modules.get(name, {}).get("enabled") or name in reused]
    return _Draft(
        run=run,
        repo=repo,
        data=data,
        environments=environments,
        versions=versions,
        databases=identity.get("databases", {}),
        enabled=own + contributed,
        reused=reused,
        statements=statements,
        references=references,
        installed_extensions=installed_extensions,
        hook_owners=set(builtin) | installed_extensions,
    )


def _used_tools(draft: _Draft) -> list[str]:
    """Tool keys in first-use order; adds the versions a reused run recorded to ``draft.versions``."""
    used = ["snakemake"]
    for name in draft.enabled:
        if name not in draft.reused:
            hooks = name in draft.hook_owners
            used += module_tools(name, draft.parameters(name), draft.config, include_hooks=hooks)
    for name, reuse in draft.reused.items():
        if reuse["error"] is not None:
            continue
        # The source run's tools, with the versions it recorded (also when this run used another one).
        reused_tools = module_tools(name, reuse["parameters"], reuse["effective"])
        used += reused_tools
        for package in (package.lower() for tool in reused_tools for package in TOOLS[tool][1]):
            if found := reuse["versions"].get(package):
                draft.versions.setdefault(package, set()).update(found)
    return list(dict.fromkeys(used))


def _opening(draft: _Draft) -> list[str]:
    identity = draft.data["record"].get("identity", "?")[:12]
    attempt = draft.data["attempt"]["attempt"][:12]
    return [
        "# Methods draft",
        "",
        # The run's directory name, not its absolute path: the draft goes into submission packages.
        f"Generated by `pipeline.py methods` from run `{Path(draft.run).resolve().name}` (run identity "
        f"`{identity}`, attempt `{attempt}`). Versions and settings are those this run recorded. "
        "Edit freely; check every sentence against your study before publication.",
        "",
        "## Workflow",
        "",
        "Analyses were run with ViroStack, a modular Snakemake workflow "
        f"({named('snakemake', draft.versions)}), with one Conda environment per tool.",
        "",
    ]


def _steps(draft: _Draft) -> list[str]:
    lines = ["## Steps", ""]
    for name in draft.enabled:
        hooks = name in draft.hook_owners
        if name in draft.reused:
            text = _owned_method(name, "reused_paragraph")(draft.reused[name])
        else:
            text = paragraph(
                name,
                draft.parameters(name),
                module_versions(name, draft.environments, draft.versions, draft.repo),
                draft.config,
                draft.run,
                declaration=draft.statements.get(name),
                include_hooks=hooks,
            )
        if text is not None:
            result_sentence = _owned_method(name, "result_sentence") if hooks else None
            if result_sentence is not None:
                text += result_sentence(draft.run)
            lines += [f"**{name}.** " + text, ""]
    return lines


def _software(draft: _Draft, used: list[str]) -> tuple[list[dict[str, str]], list[str]]:
    """(rows of software.tsv, the same table for the draft)."""
    rows = []
    lines = ["## Software", "", "| Tool | Version | Citation key |", "|---|---|---|"]
    for tool in used:
        display, packages, key = TOOLS[tool]
        if key and tool in EXTRA_CITATIONS:
            key = "; ".join([key, *EXTRA_CITATIONS[tool]])
        version = version_of(tool, draft.versions)
        rows.append(
            {"tool": display, "packages": ",".join(packages), "version": version, "citation": key or ""}
        )
        lines.append(f"| {display} | {version} | {key or 'see the tool documentation'} |")
    return rows, lines


def _databases(draft: _Draft) -> list[str]:
    lines = ["", "## Databases", "", "| Database | Version |", "|---|---|"]
    return lines + [
        f"| {name} | {entry.get('version', '?')} |" for name, entry in sorted(draft.databases.items())
    ]


def _settings(draft: _Draft) -> list[str]:
    lines = ["", "## Settings of the enabled modules", ""]
    for name in draft.enabled:
        heading = f"### {name}"
        if name in draft.reused:
            source = draft.reused[name]
            if source["error"] is not None:
                continue
            settings = flatten(source["parameters"])
            heading += f" (recorded by run `{source['name']}`, reused)"
        else:
            settings = recorded_setting_rows(draft.repo, name, draft.config["modules"])
        lines += [heading, "", "| Setting | Value |", "|---|---|"]
        lines += [f"| `{key}` | `{json.dumps(value)}` |" for key, value in settings if key]
        lines.append("")
    return lines


def _bibliography(draft: _Draft, used: list[str]) -> dict[str, str]:
    """Citation key -> entry for every tool, database and module reference of the run."""
    keys = {TOOLS[tool][2] for tool in used if TOOLS[tool][2]}
    keys |= {key for tool in used for key in EXTRA_CITATIONS.get(tool, [])}
    keys |= {DATABASE_CITATIONS[name] for name in draft.databases if name in DATABASE_CITATIONS}
    shared = bibliography(draft.repo / "docs/references/references.bib")
    known = shared.keys() | draft.references.keys()
    for name in draft.enabled:
        extra = _owned_method(name, "references") if name in draft.hook_owners else None
        if extra is None:
            continue
        requested = set(extra(draft.parameters(name), RunContext(draft.config)))
        if name in draft.installed_extensions and (missing := requested - known):
            raise ConfigError(
                f"{name} requests undeclared references: {', '.join(sorted(missing))}", code="RUN003"
            )
        keys.update(requested)
    selected = {key: entry for key, entry in shared.items() if key in keys}
    selected.update(draft.references)
    return selected
