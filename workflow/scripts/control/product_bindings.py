"""Resolve versioned products from declarations and explicit project imports."""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from control.errors import REGISTRY
from control.modules import describe
from lib.contracts import inside, read_json, schema_registry

from lib.feature_products import (
    FEATURE_TYPE,
    PRODUCT_TYPES,
    declared_products,
    declared_requirements,
    feature_spec,
    name_ok,
    stable_path,
)

ABUNDANCE_KIND = "abundance_set@1"
ABUNDANCE_CHOICE_CODE = "CFG023"


@dataclass(frozen=True)
class Product:
    name: str
    kind: str
    origin: str
    files: dict[str, str]
    fields: dict | None = None
    preferred: bool = False


class ProductContext(Protocol):
    """What binding a product uses of ``control.config.Context``."""

    repo: Path

    def products(self, kind: str) -> tuple[Product, ...]: ...

    def product(self, kind: str, *, name: str | None = None) -> Product: ...

    def module(self, name: str) -> dict: ...

    def data_path(self, value: object) -> str: ...


def files_of(spec: dict) -> dict[str, str]:
    if spec["type"] == FEATURE_TYPE:
        return {role: spec[role] for role in ("table", "status")}
    return spec["files"]


class BindingError(ValueError):
    def __init__(self, message: str, code: str) -> None:
        super().__init__(message)
        self.code = code


def check_roles(kind: str, files: dict[str, str], schemas: dict[str, dict] | None) -> None:
    """A bundle is bound as one manifest or one complete set of member roles."""
    if kind == FEATURE_TYPE:
        return
    if schemas is None:
        schemas = schema_registry(Path(__file__).resolve().parents[3] / "schemas")
    schema = schemas[kind]
    roles = set(files)
    if schema["format"] == "bundle":
        members = set(schema["members"])
        if roles == {"manifest"} or members <= roles <= members | {"manifest"}:
            return
        code = schema.get("binding_error_code", "CFG006")
        if code not in REGISTRY:
            raise ValueError(f"Unknown product binding error code {code!r}")
        raise BindingError(
            f"{kind} needs a manifest or all roles together: {', '.join(sorted(members))}", code
        )
    if schema["format"] == "tsv" and roles == {"table", "status"}:
        return
    if kind != FEATURE_TYPE and len(files) != 1:
        raise ValueError(f"{kind} needs one file")


def explicit_products(
    raw: object, external: Callable[[str], str], *, schemas: dict[str, dict] | None = None
) -> tuple[dict, list[Product]]:
    """Validate a config block and bind every path as an ordinary external input."""
    if not isinstance(raw, dict) or any(not name_ok(name) for name in raw):
        raise ValueError("inputs.products must map product identifiers to explicit imports")
    canonical, products = {}, []
    for name, value in raw.items():
        if not isinstance(value, dict) or not isinstance(kind := value.get("type"), str):
            raise ValueError(f"Imported product {name!r} needs a type")
        if kind not in PRODUCT_TYPES:
            raise ValueError(f"Unknown product type {kind!r}")
        if kind == FEATURE_TYPE:
            spec = feature_spec(value)
        else:
            files = value.get("files")
            if set(value) != {"type", "files"} or not isinstance(files, dict) or not files:
                raise ValueError(f"Imported product {name!r} needs a nonempty files map")
            if any(not name_ok(role) for role in files):
                raise ValueError(f"Invalid file role in imported product {name!r}")
            spec = {"type": kind, "files": {role: stable_path(path) for role, path in files.items()}}
        bound = {role: external(path) for role, path in files_of(spec).items()}
        if len(set(bound.values())) != len(bound):
            raise ValueError(f"Product {name!r} must bind distinct files to its roles")
        check_roles(kind, bound, schemas)
        canonical[name] = (
            {"type": kind, **bound, "fields": spec["fields"]}
            if kind == FEATURE_TYPE
            else {"type": kind, "files": bound}
        )
        products.append(Product(f"import.{name}", kind, "imported", bound, spec.get("fields")))
    return canonical, products


def condition_matches(condition: dict, settings: Callable[[str], dict] | None, module: str) -> bool:
    if settings is None:
        raise ValueError(f"Product conditions need effective settings for {module}")
    value = settings(module)
    for key in condition["setting"].split("."):
        if not isinstance(value, dict) or key not in value:
            raise ValueError(f"{module}: unknown product setting {condition['setting']!r}")
        value = value[key]
    if "equals" in condition:
        return type(value) is type(condition["equals"]) and value == condition["equals"]
    if not isinstance(value, list):
        raise ValueError(f"{module}: product setting {condition['setting']!r} must be a list")
    return condition["contains"] in value


def produced_products(
    descriptions: list[dict],
    enabled: Callable[[str], bool],
    output: Callable[..., str],
    *,
    schemas: dict[str, dict] | None = None,
    settings: Callable[[str], dict] | None = None,
) -> list[Product]:
    products = []
    for description in descriptions:
        module = description["name"]
        if not enabled(module):
            continue
        for name, spec in declared_products(description, include_unrouted=True).items():
            if "when" in spec and not condition_matches(spec["when"], settings, module):
                continue
            files = {role: output(module, path) for role, path in files_of(spec).items()}
            check_roles(spec["type"], files, schemas)
            products.append(
                Product(
                    f"{module}.{name}",
                    spec["type"],
                    "this_run",
                    files,
                    spec.get("fields"),
                    spec.get("preferred", False),
                )
            )
    return products


def abundance_sources(products: Iterable[Product]) -> dict[str, tuple[Product, ...]]:
    """Abundance sets grouped by where they come from: each import, and each producing module."""
    sources = {}
    for item in products:
        if item.kind == ABUNDANCE_KIND:
            source = item.name if item.origin == "imported" else item.name.partition(".")[0]
            sources.setdefault(source, []).append(item)
    return {source: tuple(items) for source, items in sources.items()}


def resolve_abundance_source(
    products: Iterable[Product], choice: str | None = None
) -> tuple[str | None, tuple[Product, ...]]:
    """(source, its abundance sets): the one source every consumer of a run reads (audit V48, V30).

    ``choice`` is ``inputs.abundance_set``: an imported set (``import.NAME``) or an enabled module
    whose declarations provide abundance_set@1. Without one, a single available source is used; two or
    more (an import beside a producing module, or two imports) would let consumers read different
    sets: CFG023.
    """
    sources = abundance_sources(products)
    if choice is not None:
        if choice not in sources:
            available = ", ".join(sorted(sources)) or "none"
            raise BindingError(
                f"inputs.abundance_set names {choice!r}, which supplies no abundance set in this run "
                f"(available: {available})",
                ABUNDANCE_CHOICE_CODE,
            )
        return choice, sources[choice]
    if not sources:
        return None, ()
    if len(sources) > 1:
        raise BindingError(
            "More than one abundance set source is available ("
            + ", ".join(sorted(sources))
            + "); every module of a run must read the same one. Name it with inputs.abundance_set",
            ABUNDANCE_CHOICE_CODE,
        )
    ((source, items),) = sources.items()
    return source, items


def select_product(products: Iterable[Product], kind: str, *, name: str | None = None) -> Product:
    if kind not in PRODUCT_TYPES:
        raise ValueError(f"Unknown product type {kind!r}")
    selected = [item for item in products if item.kind == kind and (name is None or item.name == name)]
    if kind == ABUNDANCE_KIND and name is None:
        # An import does not silently replace this run's own sets: one source, or CFG023.
        selected = list(resolve_abundance_source(selected)[1])
    imported = [item for item in selected if item.origin == "imported"]
    preferred = [item for item in selected if item.preferred]
    selected = imported or preferred or selected
    if not selected:
        suffix = f" named {name!r}" if name else ""
        raise ValueError(f"No provider for {kind}{suffix}")
    if len(selected) != 1:
        matches = ", ".join(sorted(item.name for item in selected))
        raise ValueError(f"More than one provider for {kind}: {matches}. Select a product by name")
    return selected[0]


def validate_requirements(
    descriptions: list[dict], enabled: Callable[[str], bool], products: list[Product]
) -> None:
    """Check presence only; consumers bind a particular product before reading it."""
    for descriptor in descriptions:
        module = descriptor["name"]
        if not enabled(module):
            continue
        kinds = {item.kind for item in products if not item.name.startswith(module + ".")}
        for requirement in declared_requirements(descriptor, include_unrouted=True):
            if isinstance(requirement, str) and requirement in PRODUCT_TYPES:
                if requirement not in kinds:
                    raise ValueError(
                        f"{module} needs {requirement}; import it or enable an eligible provider"
                    )
            if isinstance(requirement, dict) and "one_of" in requirement:
                choices = requirement["one_of"]
                if all(kind in PRODUCT_TYPES for kind in choices) and not kinds.intersection(choices):
                    raise ValueError(f"{module} needs one of {', '.join(choices)}")


def bundle_member_paths(product: Product, schema: dict, external: Callable[[str], str]) -> dict[str, str]:
    """Resolve known members before a manifest can enter the workflow dependency graph."""
    files = dict(product.files)
    if schema["format"] != "bundle" or "manifest" not in files:
        raise ValueError(f"{product.kind} needs a bundle manifest")
    roles = set(schema["members"])
    if roles <= files.keys():
        return files
    if set(files) != {"manifest"} or product.origin != "imported":
        raise ValueError(f"Produced {product.kind} must declare every member file")
    path = Path(files["manifest"])
    member_paths = read_json(path)["files"]
    if not isinstance(member_paths, dict) or set(member_paths) != roles:
        raise ValueError(f"{path}: manifest files differ from the required member roles")
    for role in schema["members"]:
        files[role] = external(str(inside(path.parent, member_paths[role])))
    return files


def select_bundle_for_member(
    context: ProductContext,
    kind: str,
    role: str,
    previous_path: str | Path | None = None,
    *,
    name: str | None = None,
) -> tuple[Product, dict[str, str]]:
    """Bind a whole product and keep a historical member selection when applicable."""
    schema = schema_registry(context.repo / "schemas")[kind]
    if schema["format"] != "bundle" or role not in schema["members"]:
        raise ValueError(f"{kind} does not declare a bundle member {role!r}")
    candidates = context.products(kind)
    if (
        name is None
        and previous_path is not None
        and not any(item.origin == "imported" for item in candidates)
    ):
        previous = Path(previous_path).resolve()
        matched = [
            item for item in candidates if role in item.files and Path(item.files[role]).resolve() == previous
        ]
        if not matched:
            raise ValueError(f"No provider for {kind} with {role} at {previous_path}")
        name = select_product(matched, kind).name
    product = context.product(kind, name=name)
    return product, bundle_member_paths(product, schema, context.data_path)


def retained_bundle_member(
    context: ProductContext, kind: str, role: str, candidates: Collection[Product]
) -> str | None:
    """Resolve a historical member path using the selected producer's declarations."""
    if any(item.origin == "imported" for item in candidates):
        return None
    owners = dict.fromkeys(item.name.partition(".")[0] for item in candidates)
    selected = []
    for owner in owners:
        manifest = describe(context.repo / "modules" / owner)
        binding = manifest.get("legacy_bundle_selections", {}).get(kind)
        if binding is None:
            continue
        value = context.module(owner)[binding["setting"]]
        name = f"{owner}.{binding['products'][value]}"
        product = next((item for item in candidates if item.name == name), None)
        if product is None or role not in product.files:
            raise ValueError(f"{name} does not supply the retained {kind} member {role}")
        selected.append(product)
    if not selected:
        return None
    return select_product(selected, kind).files[role]
