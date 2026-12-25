"""Translate legacy import keys into versioned data kinds and named file roles."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from control.modules import discover


_REPO = Path(__file__).resolve().parents[3]
_REGISTRY_PATH = _REPO / "config" / "import-products.yaml"
_REGISTRY = yaml.safe_load(_REGISTRY_PATH.read_text(encoding="utf-8"))
_MODULES = discover(_REPO)
_RECIPE_TARGET_FIELD = "legacy_import_target"
_CANDIDATE_READER_FIELD = "legacy_import_candidate_reader"


def product_key(binding: dict[str, str]) -> tuple[str, str]:
    return binding["kind"], binding["role"]


ROLE_DECLARATIONS = _REGISTRY["run_roles"]
RUN_ROLES = tuple(ROLE_DECLARATIONS)
KEY_BY_ALIAS = {alias: product_key(binding) for alias, binding in ROLE_DECLARATIONS.items()}
ALIAS_BY_KEY = {key: alias for alias, key in KEY_BY_ALIAS.items()}
MATRIX_ROLES = tuple(alias for alias, (kind, _) in KEY_BY_ALIAS.items() if kind == "abundance_set@1")
MATRIX_FILENAMES = {alias: ROLE_DECLARATIONS[alias]["filename"] for alias in MATRIX_ROLES}
CATALOG_ROLE = ALIAS_BY_KEY["votu_catalog@1", "representative_sequences"]
MEMBER_ROLE = ALIAS_BY_KEY["votu_catalog@1", "members"]
CLUSTER_ROLE = ALIAS_BY_KEY["votu_catalog@1", "clusters"]
TPM_ROLE = ALIAS_BY_KEY["abundance_set@1", "tpm"]
RECIPE_BINDINGS = {
    **_REGISTRY["recipe"],
    "targets": {
        module["name"]: module[_RECIPE_TARGET_FIELD] for module in _MODULES if _RECIPE_TARGET_FIELD in module
    },
}
LAYOUT_BINDINGS = _REGISTRY["layout"]
CANDIDATE_READERS = {
    module["name"]: module[_CANDIDATE_READER_FIELD]
    for module in sorted(
        (module for module in _MODULES if _CANDIDATE_READER_FIELD in module),
        key=lambda module: module.get("order", float("inf")),
    )
}
NO_MAGS_MODULES = {
    module["name"]
    for module in _MODULES
    if module.get("stage") == LAYOUT_BINDINGS["no_mags_stage"]
    or module["name"].startswith(LAYOUT_BINDINGS["no_mags_prefix"])
}


def by_kind_role(values: dict[str, Any]) -> dict[tuple[str, str], Any]:
    """Index known legacy aliases by (versioned kind, role), without changing file values."""
    return {KEY_BY_ALIAS[alias]: value for alias, value in values.items() if alias in KEY_BY_ALIAS}
