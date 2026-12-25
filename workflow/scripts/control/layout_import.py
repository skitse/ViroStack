"""Continue a run of an earlier workflow: `init --import-layout LAYOUT --from-run DIR --from-stage NAME`.

The layout file (docs/usage/import-layouts.md) says, as data, where the earlier workflow wrote what
ViroStack can take over: one folder per sample; per-sample path templates for reads, contigs and viral
candidates (with an optional provenance table, and fallbacks chosen by a value in a per-sample table);
run-level products (vOTU catalog, clusters, members, abundance matrices, bound as `init --catalog`
binds them, control.adopt_products); and per stage the completion marker and the ViroStack modules
whose work the stage already did.

Everything is checked before anything is written (IMP001-IMP006). Files of the earlier run are read
where they are, never copied or changed; a pilot writes subsets of the tables as new files under the
project. The databases file lists what the generated configuration needs, found by loading it the way
`check` does (control.inspection). The import is recorded in inputs/imported-from-NAME.json (path,
size, mtime; SHA-256 of the small tables, of the layout file and of a recipe file).

``control.layout_file`` reads the layout, ``control.layout_scan`` checks the earlier run against it, and this
file checks the options and writes the project.
"""

from __future__ import annotations

import csv
import json
import shlex
import tempfile
import textwrap
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from control.config import ConfigError
from control.import_products import (
    CANDIDATE_READERS,
    CATALOG_ROLE,
    CLUSTER_ROLE,
    LAYOUT_BINDINGS,
    MATRIX_ROLES,
    MEMBER_ROLE,
    NO_MAGS_MODULES,
    RECIPE_BINDINGS,
    RUN_ROLES,
    TPM_ROLE,
    by_kind_role,
    product_key,
)
from control.layout_file import COLUMNS, Layout, load_layout
from control.layout_scan import Found, file_record, scan

__all__ = ["DEFAULT_RECIPE", "check_options", "requested", "scan", "write_project"]

DEFAULT_RECIPE = "reads-to-virome-ecology"
CANDIDATE_COLUMN = LAYOUT_BINDINGS["candidate_column"]
RECORD_FORMAT = "virostack-layout-import/1"


def requested(args: Any) -> bool:
    """Whether any import option was given."""
    names = ("import_layout", "from_run", "from_stage", "pilot_samples", "pilot_votus", "no_mags")
    return any(getattr(args, name, None) not in (None, False) for name in names)


def check_options(args: Any, project: Path) -> Layout:
    """Refuse option combinations that cannot describe one import (IMP004); returns the layout."""
    from control.adopt_products import FLAGS

    if not getattr(args, "import_layout", None):
        raise ConfigError(
            "--from-run, --from-stage, --pilot-samples, --pilot-votus and --no-mags need --import-layout",
            code="IMP004",
        )
    if not args.from_run or not args.from_stage:
        raise ConfigError("--import-layout needs --from-run DIR and --from-stage NAME", code="IMP004")
    catalog_flags = ["--" + name.replace("_", "-") for name in FLAGS if getattr(args, name, None)]
    if catalog_flags:
        raise ConfigError(
            f"--import-layout finds the catalog and matrices itself; leave out {', '.join(catalog_flags)}",
            code="IMP004",
        )
    for flag, value in (("--pilot-samples", args.pilot_samples), ("--pilot-votus", args.pilot_votus)):
        if value is not None and value < 1:
            raise ConfigError(f"{flag} must be a positive number, not {value}", code="IMP004")
    run = Path(args.from_run).expanduser().resolve()
    if project == run or run in project.parents:
        raise ConfigError(
            f"--project {project} is inside the run {run}; nothing may be written there", code="IMP004"
        )
    layout = load_layout(args.import_layout)
    if args.from_stage not in layout.stages:
        raise ConfigError(
            f"--from-stage {args.from_stage}: the layout {layout.name} has the stages "
            f"{', '.join(layout.stages)}",
            code="IMP004",
        )
    if args.pilot_votus and CATALOG_ROLE not in layout.stages[args.from_stage].run_products:
        raise ConfigError(
            f"--pilot-votus needs a stage that imports the vOTU catalog; {args.from_stage} has no vOTUs",
            code="IMP004",
        )
    return layout


def _pilot_tables(found: Found, keep_samples: list[str], votus: int | None, out: Path) -> dict[str, Any]:
    """Write the pilot subset of the run-level tables to `out`; returns products naming the subsets."""
    products = found.products
    catalog = Path(products[CATALOG_ROLE])
    order = products["votu_ids"]
    wanted = set(order[:votus] if votus else order)
    out.mkdir(parents=True)
    with catalog.open() as source, (out / catalog.name).open("w") as target:
        keep = False
        for line in source:
            if line.startswith(">"):
                keep = (line[1:].split() or [""])[0] in wanted
            if keep:
                target.write(line)
    imports: dict[str, Any] = {}
    if CLUSTER_ROLE in products["imports"]:
        clusters = Path(products["imports"][CLUSTER_ROLE])
        with clusters.open() as source, (out / clusters.name).open("w") as target:
            target.writelines(line for line in source if line.strip() and line.split("\t", 1)[0] in wanted)
        imports = {MEMBER_ROLE: products["imports"][MEMBER_ROLE], CLUSTER_ROLE: out / clusters.name}
    for role in MATRIX_ROLES if TPM_ROLE in products["imports"] else ():
        path = Path(products["imports"][role])
        with path.open(newline="") as handle:
            rows = list(csv.reader(handle, delimiter="\t"))
        columns = [0] + [rows[0].index(sample) for sample in keep_samples]
        with (out / path.name).open("w", newline="") as handle:
            writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
            for index, row in enumerate(rows):
                if index == 0 or (row and row[0] in wanted):
                    writer.writerow([row[c] for c in columns])
        imports[role] = out / path.name
    samples = keep_samples if products["samples"] else []
    return {CATALOG_ROLE: out / catalog.name, "imports": imports, "samples": samples, "votus": len(wanted)}


def configure(recipe: dict[str, Any], found: Found, products: dict | None, no_mags: bool) -> dict:
    """The recipe with the run's products bound and the modules the stage replaces switched off."""
    from control import adopt_products

    layout, stage = found.layout, found.stage
    done = f"Off: {stage.title} of {layout.name} did this; imported, not rerun (top of this file)."
    if products:
        input_name = RECIPE_BINDINGS["catalog_input"]
        inputs = [entry for entry in recipe.get("inputs") or [] if entry["name"] != input_name]
        comment = (
            f"The vOTU representatives from {stage.title} of {layout.name}, read in place (top of this file)."
        )
        recipe = dict(recipe, inputs=[{"name": input_name, "comment": comment}, *inputs])
        recipe = adopt_products.apply(recipe, products)
    modules = []
    for entry in recipe["modules"]:
        entry = dict(entry)
        if entry["name"] in stage.replaces:
            # Settings of a step the earlier run did would describe work that did not happen here.
            entry = {"name": entry["name"], "enabled": False, "comment": done}
        elif no_mags and entry["name"] in NO_MAGS_MODULES:
            entry.update(enabled=False, comment="Off: --no-mags.")
        modules.append(entry)
    return dict(recipe, modules=modules)


def check_recipe(configured: dict[str, Any], found: Found) -> None:
    """Imported candidates need a module that reads them (IMP004)."""
    enabled = {entry["name"] for entry in configured["modules"] if entry["enabled"]}
    if CANDIDATE_COLUMN in found.stage.columns(found.layout) and not enabled & CANDIDATE_READERS.keys():
        names = " and ".join(CANDIDATE_READERS)
        verb = "is" if len(CANDIDATE_READERS) == 1 else "are"
        note = f" ({names} {verb} off)" if names else ""
        raise ConfigError(
            f"recipe {configured['name']!r} uses no viral candidates{note}, "
            f"but stage {found.stage.name} imports them; import a later stage or choose a recipe that "
            "builds the vOTU catalog",
            code="IMP004",
        )


def _sample_table(found: Found, samples: list[str]) -> str:
    from control.recipes import SAMPLE_HEADER

    columns = SAMPLE_HEADER[1:]
    if any(found.rows.get(sample, {}).get("viral_candidates_provenance") for sample in samples):
        columns = [*columns, "viral_candidates_provenance"]
    rows = ["\t".join(["sample", *columns])]
    rows += ["\t".join([s] + [found.rows.get(s, {}).get(column, "") for column in columns]) for s in samples]
    return "\n".join(rows) + "\n"


def needed_databases(repo: Path, configured: dict[str, Any], found: Found, project_id: str) -> list[str]:
    """The databases the generated configuration asks for, found as `check` finds them (RES001).

    The configuration is written with the full sample table and an empty databases file to a
    temporary directory and loaded by Snakemake (control.inspection); any other problem is IMP006.
    """
    from control.inspection import required_databases
    from control.recipes import render_config

    with tempfile.TemporaryDirectory(prefix="virostack-import-") as tmp:
        root = Path(tmp)
        (root / "samples.tsv").write_text(_sample_table(found, found.samples))
        config = root / "configs" / "inspect" / "config.yaml"
        config.parent.mkdir(parents=True)
        (config.parent / "databases.yaml").write_text("{}\n")
        config.write_text(render_config(configured, project_id, run_directory="runs/inspect"))
        names, problem = required_databases(repo, config)
    if problem:
        raise ConfigError(
            f"the configuration this import would write does not load ({problem['code']}): "
            f"{problem['message']}",
            code="IMP006",
        )
    return names


def database_entries(repo: Path, recipe: dict[str, Any], names: list[str]) -> list[dict[str, str]]:
    """Entries for databases.yaml: the recipe's note for each id it describes, the registry's otherwise."""
    from databases.manage import load_registry

    notes = {item["id"]: item for item in recipe["resources"]}
    listed = [notes[item["id"]] for item in recipe["resources"] if item["id"] in names]
    others = [name for name in names if name not in notes]
    registry = load_registry(Path(repo) / "resources/databases/registry.yaml") if others else {}
    for name in others:
        summary = (registry.get(name) or {}).get("summary", "Not in the database registry")
        listed.append(
            {"id": name, "tool": "a selected tool", "how": f"{summary}. `check` prints how to get it."}
        )
    return listed


def _preamble(
    found: Found, recipe: dict, samples: list[str], products: dict | None, record: str, project: Path
) -> list[str]:
    """The comment block that opens the config: what came from where in the earlier run."""
    layout, stage = found.layout, found.stage
    marker = _shown(found.marker["path"], found.run, project)
    lines = [
        f"Continues the run {found.run} from stage {stage.name} ({stage.title}) of {layout.name}",
        *textwrap.wrap(f"(`pipeline.py init --import-layout`). {layout.description}", width=100),
        f"Import layout: {layout.path} (SHA-256 {layout.sha256}).",
        f"Read in place, never copied or changed; sizes, times, checksums: {record}.",
        f"Stage marker: {marker} ({stage.marker.status_column} {stage.marker.pass_value}). In that run:",
    ]
    lines += _sample_sources(found, samples)
    if products:
        lines += _table_sources(found, recipe, products, project)
    off = [e["name"] for e in recipe["modules"] if not e["enabled"] and e["name"] in stage.replaces]
    if off:
        lines.append(f"Off because {stage.title} of {layout.name} did them: {', '.join(off)}.")
    enabled = {e["name"] for e in recipe["modules"] if e["enabled"]}
    if (
        CANDIDATE_READERS
        and CANDIDATE_COLUMN in stage.columns(layout)
        and CANDIDATE_READERS.keys() <= enabled
    ):
        readers = " and ".join(f"{description} ({owner})" for owner, description in CANDIDATE_READERS.items())
        lines.append(f"ViroStack runs {readers} on the candidates.")
    return [f"# {line}".rstrip() for line in lines]


def _shown(path: str | Path, run: Path, project: Path) -> str:
    """A path relative to the earlier run or to the project when it lies in one of them."""
    path = Path(path)
    if run in path.parents:
        return str(path.relative_to(run))
    if project in path.parents:
        return f"{path.relative_to(project)} (pilot subset, in the project)"
    return str(path)


def _item(target: str, source: str) -> str:
    return f"  {target:<30}{source}"


def _sample_sources(found: Found, samples: list[str]) -> list[str]:
    """Where each imported column of samples.tsv comes from, and which samples use a fallback."""
    lines = []
    for name in found.stage.sample_products:
        product = found.layout.sample_products[name]
        for column, template in product.columns.items():
            note = f" ({product.note})" if product.note else ""
            lines.append(_item(f"samples.tsv {column}", f"{template}{note}"))
        fallback = [s for s in samples if s in found.fallback.get(name, [])]
        if fallback:
            reason = f" ({product.fallback.reason})" if product.fallback.reason else ""
            templates = ", ".join(product.fallback.columns.values())
            lines.append(_item("", f"{len(fallback)} use {templates}{reason}"))
        none = [s for s in samples if s in found.without_sequences.get(name, [])]
        if none:
            lines.append(_item("", f"no sequences (empty FASTA, provenance lists none): {', '.join(none)}"))
    return lines


def _table_sources(found: Found, recipe: dict, products: dict, project: Path) -> list[str]:
    """Where the imported catalog and run-level tables are bound in the configuration."""

    def shown(path: str | Path) -> str:
        return _shown(path, found.run, project)

    imports = products["imports"]
    lines = [
        _item(
            f"inputs.{RECIPE_BINDINGS['catalog_input']}",
            f"{shown(products[CATALOG_ROLE])} ({products['votus']} vOTUs)",
        )
    ]
    if TPM_ROLE not in imports:
        return lines
    consumers = {entry["name"] for entry in recipe["modules"]}
    targets = RECIPE_BINDINGS["targets"]
    selected = {name: targets[name] for name in sorted(consumers & targets.keys())}
    merge_targets = [
        f"{name}.{spec['merge_imports']}" for name, spec in selected.items() if "merge_imports" in spec
    ]
    tables = [shown(imports[role]) for role in RUN_ROLES if role in imports]
    for label in merge_targets:
        lines.append(_item(label, ", ".join(tables[:2]) + ","))
        lines += [_item("", ", ".join(tables[i : i + 2]) + ",") for i in range(2, len(tables), 2)]
        lines[-1] = lines[-1].rstrip(",")
    if not merge_targets:
        lines.append(_item("not bound", LAYOUT_BINDINGS["unbound_import_note"]))
    sources = by_kind_role(imports)
    for name, spec in selected.items():
        if binding := spec.get("bind"):
            lines.append(_item(f"{name} {binding['parameter']}", shown(sources[product_key(binding)])))
    return lines


@dataclass(frozen=True)
class _Places:
    """The files one import writes; a pilot has its own, except the databases file both share."""

    name: str
    config: Path
    databases: Path
    inputs: Path
    samples: Path
    record: Path


def _places(project: Path, layout: Layout, pilot: bool) -> _Places:
    """Refuses (PRJ001) when a file or pilot folder it would write already exists."""
    name = f"{layout.full_name}-pilot" if pilot else layout.full_name
    inputs = project / "inputs" / f"{layout.name}-pilot" if pilot else project / "inputs"
    places = _Places(
        name=name,
        config=project / "configs" / name / "config.yaml",
        databases=project / "configs" / layout.full_name / "databases.yaml",
        inputs=inputs,
        samples=inputs / "samples.tsv" if pilot else project / "samples.tsv",
        record=inputs / f"imported-from-{layout.name}.json",
    )
    required = [places.config, places.samples, places.record] + ([inputs] if pilot else [])
    existing = [str(path) for path in required if path.exists()]
    if existing:
        raise ConfigError("Refusing to overwrite: " + ", ".join(existing), code="PRJ001")
    return places


def write_project(
    repo: Path,
    project: Path,
    found: Found,
    recipe_value: str,
    project_id: str,
    *,
    pilot_samples: int | None = None,
    pilot_votus: int | None = None,
    no_mags: bool = False,
    command: list[str] | None = None,
) -> dict[str, Any]:
    """Write the samples table, configuration, databases file, next steps and the import record.

    Refuses (PRJ001) before writing anything when one of its files exists. A pilot writes its own
    samples table and subsets under inputs/NAME-pilot/ and its own configuration and run directory;
    pilot and full import share configs/from-NAME/databases.yaml (written by whichever comes first).
    """
    from control.recipes import load_recipe

    recipe = load_recipe(repo, recipe_value)
    pilot = bool(pilot_samples or pilot_votus)
    places = _places(project, found.layout, pilot)
    full = configure(recipe, found, found.products, no_mags)
    check_recipe(full, found)
    resources = database_entries(repo, recipe, _database_names(repo, places, full, found, project_id))

    samples = found.samples[:pilot_samples] if pilot_samples else list(found.samples)
    products = found.products
    if products and pilot:
        products = _pilot_tables(found, samples, pilot_votus, places.inputs)
    configured = dict(configure(recipe, found, products, no_mags), resources=resources)
    preamble = _preamble(
        found, configured, samples, products, places.record.relative_to(project).as_posix(), project
    )
    if pilot:
        extent = f"the first {len(samples)} samples"
        if pilot_votus:
            extent += f" and the first {products['votus']} vOTUs"
        folder = places.inputs.relative_to(project)
        preamble.append(f"# PILOT: {extent}; subsets and samples table in {folder}/.")
    written, steps = _write_files(repo, project, places, found, configured, project_id, samples, preamble)
    record = _import_record(repo, project, places, found, configured, samples, command)
    if pilot:
        record["pilot"] = _pilot_record(products, places.inputs, pilot_samples, pilot_votus)
    places.record.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n")
    written.append(places.record)
    return {
        "config": places.config,
        "record": places.record,
        "written": written,
        "samples": len(samples),
        "votus": products["votus"] if products else None,
        "next_steps": steps,
    }


def _database_names(
    repo: Path, places: _Places, configured: dict[str, Any], found: Found, project_id: str
) -> list[str]:
    """The ids in a databases file that is already there, else those the configuration needs."""
    if not places.databases.exists():
        return needed_databases(repo, configured, found, project_id)
    entries = yaml.safe_load(places.databases.read_text()) or {}
    return list(entries) if isinstance(entries, dict) else []


def _write_files(
    repo: Path,
    project: Path,
    places: _Places,
    found: Found,
    configured: dict[str, Any],
    project_id: str,
    samples: list[str],
    preamble: list[str],
) -> tuple[list[Path], Path | None]:
    """(files written, the next-steps file when it is new)."""
    from control.recipes import render_config, render_databases, render_next_steps

    text = render_config(
        configured,
        project_id,
        samples=places.samples.relative_to(project).as_posix(),
        run_directory=f"runs/{places.name}-001",
        databases=f"../{found.layout.full_name}/databases.yaml",
        preamble=preamble,
    )
    places.inputs.mkdir(parents=True, exist_ok=True)
    places.samples.write_text(_sample_table(found, samples))
    written = [places.samples]
    if not places.databases.exists():
        places.databases.parent.mkdir(parents=True, exist_ok=True)
        places.databases.write_text(render_databases(configured))
        written.append(places.databases)
    places.config.parent.mkdir(parents=True, exist_ok=True)
    places.config.write_text(text)
    written.append(places.config)
    steps = project / "NEXT-STEPS.md"
    if steps.exists():
        return written, None
    columns = ", ".join(c for c in COLUMNS if c in found.stage.columns(found.layout))
    first = (
        f"Review `{places.samples}`: it was filled from the run {found.run}"
        + (f" ({columns})" if columns else "")
        + f". Do not edit files of that run; the import is recorded in `{places.record}`."
    )
    steps.write_text(
        render_next_steps(configured, project, places.config, places.databases, first, repo=repo)
    )
    return [*written, steps], steps


def _import_record(
    repo: Path,
    project: Path,
    places: _Places,
    found: Found,
    configured: dict[str, Any],
    samples: list[str],
    command: list[str] | None,
) -> dict[str, Any]:
    """inputs/imported-from-NAME.json: what was imported, from which run, by which code."""
    layout, stage = found.layout, found.stage
    return {
        "format": RECORD_FORMAT,
        "written_at": datetime.now(timezone.utc).isoformat(),
        "command": shlex.join(command or []),
        "virostack": _virostack(repo),
        "layout": {
            "name": layout.name,
            "path": str(layout.path),
            "sha256": layout.sha256,
            "description": layout.description,
        },
        "source": {
            "run": str(found.run),
            "stage": stage.name,
            "title": stage.title,
            "marker": found.marker,
        },
        "recipe": configured["name"],
        "recipe_file": configured.get("origin"),
        "configuration": places.config.relative_to(project).as_posix(),
        "samples": samples,
        "modules_replaced": [e["name"] for e in configured["modules"] if e["name"] in stage.replaces],
        "modules_enabled": [e["name"] for e in configured["modules"] if e["enabled"]],
        "databases": [item["id"] for item in configured["resources"]],
        "files": [entry for entry in found.files if entry.get("sample") in (None, *samples)],
        "pilot": None,
    }


def _pilot_record(
    products: dict | None, inputs: Path, pilot_samples: int | None, pilot_votus: int | None
) -> dict[str, Any]:
    subsets = [products[CATALOG_ROLE], *products["imports"].values()] if products else []
    return {
        "samples": pilot_samples,
        "votus": pilot_votus,
        "written": [
            file_record("pilot_subset", Path(path), digest=True)
            for path in subsets
            if inputs in Path(path).parents
        ],
    }


def _virostack(repo: Path) -> dict[str, Any]:
    """Which code wrote the import: the git commit (and whether it was clean) or the frozen release."""
    from control import lock

    release = (Path(repo) / "release.json").is_file()
    problem = None if release else lock.checkout_problem(Path(repo))
    return {
        "checkout": str(repo),
        "commit": None if release else (lock.head_commit(Path(repo)) or None),
        "uncommitted_changes": problem,
        "release": Path(repo).name if release else None,
    }
