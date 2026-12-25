"""Read the owner declarations for the historical input protocol."""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]


@cache
def declared_routes(repo: str | Path) -> tuple[dict[str, dict], tuple[tuple[str, dict], ...]]:
    repo = Path(repo).resolve()
    products, reads = {}, {}
    product_ranks = set()
    for path in sorted((repo / "modules").glob("*/legacy-routing.json")):
        if not path.resolve().is_relative_to(repo):
            raise ValueError(f"Input routing declaration escapes checkout: {path}")
        data = json.loads(path.read_text())
        if set(data) - {"product", "reads"} or not data:
            raise ValueError(f"Invalid input routing declaration: {path}")
        if "product" in data:
            spec = data["product"]
            name, order = spec["name"], spec["order"]
            if (
                name in products
                or order in product_ranks
                or spec["scope"] not in {"run", "sample"}
                or not spec["method"].isidentifier()
            ):
                raise ValueError(f"Invalid or repeated product route: {path}")
            products[name] = spec
            product_ranks.add(order)
        if "reads" in data:
            spec = data["reads"]
            order = spec["order"]
            if (
                order in reads
                or len(spec["files"]) != 2
                or any(Path(file).name != file for file in spec["files"])
            ):
                raise ValueError(f"Invalid or repeated read route: {path}")
            reads[order] = (path.parent.name, spec)
    return (
        dict(sorted(products.items(), key=lambda item: item[1]["order"])),
        tuple(reads[order] for order in sorted(reads)),
    )


def legacy_routes(repo: str | Path) -> tuple[dict[str, dict], tuple[tuple[str, dict], ...]]:
    products, reads = declared_routes(Path(repo).resolve())
    installed_products, installed_reads = declared_routes(REPO)
    return products or installed_products, reads or installed_reads


def route_for_method(method: str, repo: str | Path = REPO) -> dict:
    return next(spec for spec in legacy_routes(repo)[0].values() if spec["method"] == method)
