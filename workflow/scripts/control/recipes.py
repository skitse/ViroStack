"""Recipes: data-only starting points that generate a plain project configuration.

A recipe lives in config/recipes/NAME.yaml, or anywhere as a .yaml file given by path
(`init --recipe PATH`). It selects modules and sets the few values it needs; the generated config
is an ordinary editable file and the workflow never reads the recipe again. A recipe given by path
is validated like a built-in one, and the generated config records its path and SHA-256.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, NoReturn

import yaml

from control.config import MODULES, ConfigError
from control.identity import file_hash
from control.owner_declarations import REPO, ordered_owner_data

NAME_PATTERN = re.compile(r"[a-z0-9][a-z0-9-]*")
SUFFIXES = (".yaml", ".yml")
# Top-level fields of a recipe file; `origin` and `input_values` are added by the code, never read.
REQUIRED_FIELDS = ("name", "summary", "assay", "sample_hint", "modules", "resources")
OPTIONAL_FIELDS = ("sample_columns", "inputs")
MODULE_FIELDS = {"name", "enabled", "comment", "parameters"}
RESOURCE_FIELDS = ("id", "tool", "how")
INPUT_FIELDS = {"name", "comment"}


def sample_header(repo: Path = REPO) -> list[str]:
    return ["sample", "read1", "read2", *ordered_owner_data(repo, "recipe_sample_columns")]


SAMPLE_HEADER = sample_header()


def recipe_dir(repo: Path) -> Path:
    return Path(repo) / "config" / "recipes"


def available_recipes(repo: Path) -> list[str]:
    return sorted(path.stem for path in recipe_dir(repo).glob("*.yaml"))


def is_recipe_path(value: str) -> bool:
    """`--recipe` names a file (it ends in .yaml/.yml or contains a directory part), not a recipe name."""
    return str(value).endswith(SUFFIXES) or "/" in str(value)


def load_recipe(repo: Path, value: str) -> dict[str, Any]:
    """The recipe data for a name in config/recipes or a path to a recipe file; raises a coded error.

    A recipe file given by path gets `origin` (its absolute path and SHA-256); its `name` names the
    generated configs/NAME/ directory and need not equal the file name.
    """
    value = str(value)
    if is_recipe_path(value):
        path = Path(value).expanduser().resolve()
        if not path.is_file():
            raise ConfigError(f"--recipe: no recipe file {path}", code="PRJ006")
        if path.suffix not in SUFFIXES:
            raise ConfigError(f"--recipe: a recipe file ends in .yaml, not {path.name}", code="PRJ006")
        data = validate_recipe(_read(path), path, repo=repo)
        return dict(data, origin={"path": str(path), "sha256": file_hash(path)})
    names = available_recipes(repo)
    if not NAME_PATTERN.fullmatch(value) or value not in names:
        listing = ", ".join(names) or "none"
        raise ConfigError(
            f"Unknown recipe {value!r}. Available recipes: {listing}; "
            "or give the path to a recipe .yaml file",
            code="PRJ003",
        )
    path = recipe_dir(repo) / f"{value}.yaml"
    data = validate_recipe(_read(path), path, repo=repo)
    if data["name"] != value:
        raise ConfigError(
            f"Recipe file {path.name} is malformed: its name is {data['name']!r}", code="PRJ004"
        )
    return data


def _read(path: Path) -> Any:
    try:
        return yaml.safe_load(path.read_text())
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        raise ConfigError(f"Recipe file {path} is malformed: {exc}", code="PRJ004") from exc


def _items(data: Any, field: str, allowed: set[str], required: tuple[str, ...], path: Path) -> list[dict]:
    if not isinstance(data, list) or (field == "modules" and not data):
        raise ConfigError(f"Recipe file {path} is malformed: `{field}` must be a list", code="PRJ004")
    for index, item in enumerate(data):
        where = f"{field}[{index}]"
        if not isinstance(item, dict):
            raise ConfigError(f"Recipe file {path} is malformed: {where} must be a mapping", code="PRJ004")
        unknown = sorted(set(item) - allowed)
        absent = [key for key in required if key not in item]
        if unknown or absent:
            detail = ", ".join([*(f"unknown field {k!r}" for k in unknown), *(f"no {k!r}" for k in absent)])
            raise ConfigError(f"Recipe file {path} is malformed: {where}: {detail}", code="PRJ004")
    return data


def validate_recipe(data: Any, path: Path, *, repo: Path = REPO) -> dict[str, Any]:
    """The structure every recipe has (the fields render_config and render_next_steps read)."""

    def fail(detail: str) -> NoReturn:
        raise ConfigError(f"Recipe file {path} is malformed: {detail}", code="PRJ004")

    if not isinstance(data, dict):
        fail("it is not a mapping")
    unknown = sorted(set(data) - set(REQUIRED_FIELDS) - set(OPTIONAL_FIELDS))
    absent = [key for key in REQUIRED_FIELDS if key not in data]
    if unknown or absent:
        fail(", ".join([*(f"unknown field {k!r}" for k in unknown), *(f"no {k!r} field" for k in absent)]))
    if problem := _text_problem(data):
        fail(problem)
    modules = _items(data["modules"], "modules", MODULE_FIELDS, ("name", "enabled"), path)
    if problem := _module_problem(modules):
        fail(problem)
    for item in _items(data["resources"], "resources", set(RESOURCE_FIELDS), RESOURCE_FIELDS, path):
        if not all(isinstance(item[key], str) and item[key] for key in RESOURCE_FIELDS):
            fail("each resource needs id, tool and how as texts")
    _items(data.get("inputs") or [], "inputs", INPUT_FIELDS, ("name",), path)
    columns = data.get("sample_columns")
    header = sample_header(repo) if columns is not None else []
    if columns is not None and (not isinstance(columns, list) or not set(columns) <= set(header)):
        fail(f"sample_columns must be a list of {', '.join(header)}")
    return data


def _text_problem(data: dict[str, Any]) -> str | None:
    """The first thing wrong with a recipe's name, texts and assay."""
    if not isinstance(data["name"], str) or not NAME_PATTERN.fullmatch(data["name"]):
        return f"name {data['name']!r} must be lower-case letters, digits and hyphens"
    for key in ("summary", "sample_hint"):
        if not isinstance(data[key], str) or not data[key].strip():
            return f"`{key}` must be a non-empty text"
    if data["assay"] not in ("metagenome", "virome"):
        return f"assay must be metagenome or virome, not {data['assay']!r}"
    return None


def _module_problem(modules: list[dict]) -> str | None:
    """The first thing wrong with a recipe's module list."""
    names = [entry["name"] for entry in modules]
    strange = sorted({str(name) for name in names if name not in MODULES})
    if strange:
        return f"unknown modules {', '.join(strange)}"
    if len(set(names)) != len(names):
        return "a module is listed twice"
    for entry in modules:
        if not isinstance(entry["enabled"], bool):
            return f"modules {entry['name']}: enabled must be true or false"
        if "parameters" in entry and not isinstance(entry["parameters"], dict):
            return f"modules {entry['name']}: parameters must be a mapping"
    return None


def _comment_lines(text: str, indent: str) -> list[str]:
    return [f"{indent}# {line}".rstrip() for line in text.strip().splitlines()]


def _module_lines(entry: dict[str, Any]) -> list[str]:
    lines = _comment_lines(entry.get("comment", ""), "  ")
    lines.append(f"  {entry['name']}:")
    lines.append(f"    enabled: {'true' if entry['enabled'] else 'false'}")
    parameters = entry.get("parameters")
    if parameters:
        body = yaml.safe_dump({"parameters": parameters}, sort_keys=False).splitlines()
        lines.extend(f"    {line}" for line in body)
    return lines


def _input_lines(recipe: dict[str, Any]) -> list[str]:
    """Global inputs the recipe starts from: written empty, each with its comment, for the user to fill."""
    inputs = recipe.get("inputs") or []
    if not inputs:
        return ["inputs: {}"]
    lines = ["inputs:"]
    for entry in inputs:
        lines.extend(_comment_lines(entry.get("comment", ""), "  "))
        value = (recipe.get("input_values") or {}).get(entry["name"], "")
        text = json.dumps(value, ensure_ascii=False) if value else "''"
        lines.append(f"  {entry['name']}: {text}")
    return lines


def _input_step(recipe: dict[str, Any], config: Path) -> str:
    names = [entry["name"] for entry in recipe.get("inputs") or []]
    if not names:
        return ""
    fields = ", ".join(f"`inputs.{name}`" for name in names)
    return f"\n   Then set {fields} in `{config}` (the comment above each says what it is)."


REGISTER_LINE = "   - any other, from existing data: `python workflow/scripts/databases/manage.py register"


def _database_shortcuts(recipe: dict[str, Any], dbfile: Path, *, repo: Path = REPO) -> str:
    """Present owner shortcuts for resources this recipe lists, in declared order."""
    ids = {item["id"] for item in recipe["resources"]}
    lines = []
    for name, (owner, spec) in ordered_owner_data(repo, "recipe_resource_shortcuts").items():
        if name not in ids:
            continue
        text = spec.get("text")
        if not isinstance(text, str) or not text:
            raise ValueError(f"{owner}: recipe_resource_shortcuts.{name} requires text")
        lines.append(text.replace("{dbfile}", str(dbfile)))
    return "".join(lines)


def render_config(
    recipe: dict[str, Any],
    project_id: str,
    *,
    samples: str = "samples.tsv",
    run_directory: str = "runs/run-001",
    databases: str = "databases.yaml",
    preamble: list[str] | None = None,
) -> str:
    """The editable config; `preamble` comment lines (an import's origin) come first."""
    header = [*(preamble or [])]
    origin = recipe.get("origin")
    if origin:
        header += [
            f"# Generated by `pipeline.py init --recipe PATH` from the recipe file {origin['path']}",
            f"# (recipe {recipe['name']}, SHA-256 {origin['sha256']}). This is an ordinary editable config.",
        ]
    else:
        header.append(
            f"# Generated by `pipeline.py init --recipe {recipe['name']}`. "
            "This is an ordinary editable config."
        )
    header += [
        f"# {recipe['summary']}",
        "schema_version: 1",
        "project:",
        f"  id: {project_id}",
        "  root: ../..",
        f"assay: {recipe['assay']}",
        f"samples: {samples}",
        "run:",
        f"  directory: {run_directory}",
        f"databases: {databases}",
    ]
    header.extend(_input_lines(recipe))
    header.append("modules:")
    for entry in recipe["modules"]:
        header.extend(_module_lines(entry))
    return "\n".join(header) + "\n"


def render_databases(recipe: dict[str, Any]) -> str:
    lines = [
        "# Resources this recipe needs. Fill path (and version) for each; leave nothing half-filled.",
        "# Acquisition routes: docs/usage/resource-acquisition.md; registration: docs/usage/databases.md.",
        "# `manifest` is the receipt written by `manage.py register`; required for directories.",
    ]
    for resource in recipe["resources"]:
        lines.append("")
        lines.append(f"# Needed by {resource['tool']}. {resource['how']}")
        lines.append(f"{resource['id']}:")
        lines.append("  path: ''")
        lines.append("  version: ''")
        lines.append("  manifest: ''")
    if not recipe["resources"]:
        # Comments alone parse as null, which `check` refuses (CFG001); a recipe without resources
        # needs an empty mapping.
        lines.extend(["", "# This recipe needs no resource.", "{}"])
    return "\n".join(lines) + "\n"


def render_next_steps(
    recipe: dict[str, Any],
    project: Path,
    config: Path | None = None,
    databases: Path | None = None,
    first_step: str | None = None,
    *,
    repo: Path = REPO,
) -> str:
    """NEXT-STEPS.md; an import passes its own config, databases file and first step."""
    config = config or project / "configs" / recipe["name"] / "config.yaml"
    dbfile = databases or config.parent / "databases.yaml"
    ids = " ".join(item["id"] for item in recipe["resources"])
    first = first_step or (
        f"Fill `{project}/samples.tsv`. {recipe['sample_hint']}{_input_step(recipe, config)}"
    )
    return f"""# Next steps for {project.name} ({recipe['name']})

{recipe['summary']}

Run the commands from the workflow checkout. Nothing has been launched.
Real execution needs Linux x86_64; steps 1-4 also work elsewhere.

1. {first}
2. Set up the databases (resources: {ids}). Do not hand-edit `{dbfile}`:
   step 3 prints, for each missing database, what it is, how to get it and the exact commands.
   In short (REF_ROOT = a directory outside this checkout; downloads need the user's approval):
{_database_shortcuts(recipe, dbfile, repo=repo)}{REGISTER_LINE}
     --resource ID --source EXISTING_DIR --receipt RECEIPT.json --write-config {dbfile}`
     (add `--version LABEL` when the registry says user-supplied)
   Every command above writes the entry's path, version and receipt into databases.yaml itself.
   Details: docs/usage/databases.md and docs/usage/resource-acquisition.md.
3. Check the configuration and databases; rerun after each database step:
   `python scripts/pipeline.py check --config {config}`
4. Preview the computation:
   `python scripts/pipeline.py plan --config {config}`
5. Create the Conda environments:
   `python scripts/pipeline.py prepare --config {config} --execute`
6. Run locally:
   `python scripts/pipeline.py run --config {config} --cores 8`

Slurm instead of step 6: copy a profile into the project, set your account/partition in the copy,
then plan and run with it.

    cp -r profiles/slurm {project}/profiles/slurm
    python scripts/pipeline.py plan --config {config} --profile {project}/profiles/slurm
    python scripts/pipeline.py run --config {config} --profile {project}/profiles/slurm

If a run fails, ask your assistant to run `python scripts/pipeline.py status --run RUN --json` first.
Where the products land: docs/usage/outputs.md.
"""


def write_recipe_project(
    repo: Path, project: Path, value: str, project_id: str, products: dict[str, Any] | None = None
) -> Path:
    """Write the skeleton for a recipe (name or path); refuses to overwrite anything. Returns the config path.

    `products` (from control.adopt_products.collect) fills in an existing catalog and matrices.
    """
    recipe = load_recipe(repo, value)
    name = recipe["name"]
    header = sample_header(repo)
    sample_rows = ""
    if products:
        from control import adopt_products

        recipe = adopt_products.apply(recipe, products)
        blanks = "\t" * (len(header) - 1)
        sample_rows = "".join(f"{sample}{blanks}\n" for sample in products["samples"])
    config_dir = project / "configs" / name
    targets = {
        config_dir / "config.yaml": render_config(recipe, project_id),
        config_dir / "databases.yaml": render_databases(recipe),
        project / "NEXT-STEPS.md": render_next_steps(recipe, project, repo=repo),
        project / "samples.tsv": "\t".join(header) + "\n" + sample_rows,
    }
    existing = [str(path) for path in targets if path.exists()]
    if existing:
        raise ConfigError("Refusing to overwrite: " + ", ".join(existing), code="PRJ001")
    config_dir.mkdir(parents=True, exist_ok=True)
    for path, text in targets.items():
        path.write_text(text)
    return config_dir / "config.yaml"
