"""Existing products handed to `init`: a vOTU catalog and, optionally, its abundance matrices.

Everything is validated before the project is written, so a mismatch leaves no half-made project.
"""

from __future__ import annotations

import gzip
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any, NoReturn

from control.config import ConfigError, imported_membership_error
from control.import_products import (
    CATALOG_ROLE,
    CLUSTER_ROLE,
    MATRIX_FILENAMES,
    MATRIX_ROLES,
    MEMBER_ROLE,
    RECIPE_BINDINGS,
    by_kind_role,
    product_key,
)

CODE = "CFG006"
MATRICES = MATRIX_ROLES
ABUNDANCE_DIR_FILES = MATRIX_FILENAMES
FLAGS = (CATALOG_ROLE, "abundance_dir", *MATRICES, MEMBER_ROLE, CLUSTER_ROLE)


def _flag(name: str) -> str:
    return "--" + name.replace("_", "-")


def _fail(message: str) -> NoReturn:
    raise ConfigError(message, code=CODE)


def _existing(path: Any, flag: str) -> Path:
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        _fail(f"{flag}: file not found: {resolved}")
    return resolved


def _some(ids: Iterable[str]) -> str:
    listed = sorted(ids)
    more = f" (and {len(listed) - 5} more)" if len(listed) > 5 else ""
    return ", ".join(listed[:5]) + more


def _repeated(ids: list[str]) -> set[str]:
    return {name for name, count in Counter(ids).items() if count > 1}


def catalog_ids(path: Path) -> list[str]:
    opener = gzip.open if path.suffix == ".gz" else open
    ids = []
    with opener(path, "rt") as handle:
        for line in handle:
            if line.startswith(">"):
                words = line[1:].split()
                ids.append(words[0] if words else "")
    if not ids or "" in ids:
        _fail(f"--catalog: {path} has no sequences or a sequence without an id")
    if _repeated(ids):
        _fail(f"--catalog: {path} repeats sequence ids: {_some(_repeated(ids))}")
    return ids


def _compare_ids(path: Path, found: list[str], expected: set[str], what: str) -> None:
    if _repeated(found):
        _fail(f"{path}: {what} repeated: {_some(_repeated(found))}")
    foreign = set(found) - expected
    if foreign:
        _fail(f"{path}: {len(foreign)} {what} not in the catalog: {_some(foreign)}")
    missing = expected - set(found)
    if missing:
        _fail(f"{path}: {len(missing)} catalog sequence ids have no row: {_some(missing)}")


def _read_matrix(path: Path) -> tuple[list[str], list[str]]:
    with open(path) as handle:
        header = handle.readline().rstrip("\r\n").split("\t")
        rows = [line.rstrip("\r\n").split("\t", 1)[0] for line in handle if line.strip()]
    if header[0] != "vOTU":
        _fail(f"{path}: first column must be named `vOTU`, found {header[0]!r}")
    samples = header[1:]
    if not samples or len(set(samples)) != len(samples) or "" in samples:
        _fail(f"{path}: needs one uniquely named column per sample after `vOTU`")
    return samples, rows


def check_recipe(recipe: dict[str, Any]) -> None:
    declared = [entry["name"] for entry in recipe.get("inputs") or []]
    if RECIPE_BINDINGS["catalog_input"] not in declared:
        _fail(RECIPE_BINDINGS["catalog_error"].format(recipe=recipe["name"]))


def collect(args: Any) -> dict[str, Any] | None:
    """Validate the product flags of `init`; None when none was given."""
    given = {name: getattr(args, name, None) for name in FLAGS}
    if not any(given.values()):
        return None
    if not given[CATALOG_ROLE]:
        used = ", ".join(_flag(name) for name, value in given.items() if value)
        _fail(f"{used} needs --catalog: the matrices are checked against the catalog's sequence ids")
    catalog = _existing(given[CATALOG_ROLE], "--catalog")
    expected = set(catalog_ids(catalog))
    matrices = _given_matrices(given)
    imports, samples = _checked_matrices(matrices, expected)
    if bool(given[MEMBER_ROLE]) != bool(given[CLUSTER_ROLE]):
        _fail("--members and --clusters are given together or not at all")
    if given[CLUSTER_ROLE]:
        if not matrices:
            _fail("--members/--clusters are imported together with the four abundance matrices")
        # An import layout names its manifest's id column and checks it itself (control.layout_scan), so
        # it passes None.
        id_column = getattr(args, "members_id_column", "joint_id")
        imports |= _checked_members(given, expected, id_column)
    return {CATALOG_ROLE: catalog, "imports": imports, "samples": samples}


def _given_matrices(given: dict[str, Any]) -> dict[str, Any]:
    """Role -> file of the four matrices, from their own flags or from --abundance-dir; empty for none."""
    matrices = {name: given[name] for name in MATRICES if given[name]}
    if given["abundance_dir"]:
        if matrices:
            _fail("Use either --abundance-dir or the four matrix flags, not both")
        directory = Path(given["abundance_dir"]).expanduser().resolve()
        matrices = {name: directory / filename for name, filename in ABUNDANCE_DIR_FILES.items()}
        absent = [str(path) for path in matrices.values() if not path.is_file()]
        if absent:
            _fail("--abundance-dir: missing " + ", ".join(absent))
    if matrices and len(matrices) != len(MATRICES):
        absent = ", ".join(_flag(name) for name in MATRICES if name not in matrices)
        _fail(f"Abundance matrices are imported all four or none; missing {absent}")
    return matrices


def _checked_matrices(matrices: dict[str, Any], expected: set[str]) -> tuple[dict[str, Path], list[str]]:
    """(role -> file, sample columns); every matrix has the catalog's ids and the same columns."""
    imports: dict[str, Path] = {}
    first: tuple[Path, list[str]] | None = None
    for name in MATRICES if matrices else ():
        path = _existing(matrices[name], _flag(name))
        samples, rows = _read_matrix(path)
        _compare_ids(path, rows, expected, "vOTU ids")
        if first is None:
            first = (path, samples)
        elif samples != first[1]:
            odd = set(samples) ^ set(first[1])
            detail = f"differing: {_some(odd)}" if odd else "same names, different order"
            _fail(f"{path}: sample columns differ from {first[0]} ({detail})")
        imports[name] = path
    return imports, first[1] if first else []


def _checked_members(given: dict[str, Any], expected: set[str], id_column: str | None) -> dict[str, Path]:
    members = _existing(given[MEMBER_ROLE], "--members")
    clusters = _existing(given[CLUSTER_ROLE], "--clusters")
    with open(clusters) as handle:
        representatives = [line.rstrip("\r\n").split("\t")[0] for line in handle if line.strip()]
    _compare_ids(clusters, representatives, expected, "cluster representatives")
    # The catalog's own membership rules, the ones the summary applies (audit V54).
    message = imported_membership_error(members, clusters, id_column) if id_column else None
    if message:
        raise ConfigError(message, code="CFG021")
    return {MEMBER_ROLE: members, CLUSTER_ROLE: clusters}


def apply(recipe: dict[str, Any], products: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of the recipe data with the catalog and imports written in."""
    check_recipe(recipe)
    recipe = dict(recipe, input_values={RECIPE_BINDINGS["catalog_input"]: str(products[CATALOG_ROLE])})
    imports = {name: str(path) for name, path in products["imports"].items()}
    if not imports:
        return recipe
    typed = by_kind_role(imports)
    modules = []
    for entry in recipe["modules"]:
        entry = dict(entry)
        parameters = dict(entry.get("parameters") or {})
        target = RECIPE_BINDINGS["targets"].get(entry["name"], {})
        if comment := target.get("disable_comment"):
            entry.update(enabled=False, comment=comment)
        if binding := target.get("bind"):
            parameters[binding["parameter"]] = typed[product_key(binding)]
        if parameter := target.get("merge_imports"):
            # Existing imports stay unless init explicitly provided the same key (audit V36).
            parameters[parameter] = {**(parameters.get(parameter) or {}), **imports}
        if parameters:
            entry["parameters"] = parameters
        modules.append(entry)
    return dict(recipe, modules=modules)
