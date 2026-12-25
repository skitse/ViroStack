"""Rule scripts import ``workflow/scripts/lib`` in their own environments, down to Python 3.8 (VirSorter2).

A static check, so no such interpreter is needed: it finds syntax newer than 3.8 and the newer
features that only fail when they run.
"""

import ast
from pathlib import Path

import pytest

LIB = Path(__file__).resolve().parents[1] / "workflow/scripts/lib"
# ``zip(..., strict=True)`` is therefore not used there; ruff's B905 is silenced line by line.
BUILTIN_TYPES = {"dict", "frozenset", "list", "set", "tuple", "type"}


def evaluated(tree):
    """Every node Python evaluates: not annotations, which the ``annotations`` future leaves as text."""
    pending = [tree]
    while pending:
        node = pending.pop()
        if isinstance(node, ast.If) and getattr(node.test, "id", None) == "TYPE_CHECKING":
            continue
        yield node
        for name, value in ast.iter_fields(node):
            if name not in {"annotation", "returns"}:
                pending += [
                    item
                    for item in (value if isinstance(value, list) else [value])
                    if isinstance(item, ast.AST)
                ]


def newer_features(source):
    tree = ast.parse(source, feature_version=(3, 8))
    found = []
    annotated = any(
        getattr(node, "returns", None) is not None or getattr(node, "annotation", None) is not None
        for node in ast.walk(tree)
    )
    if annotated and "from __future__ import annotations" not in source:
        found.append("annotations without `from __future__ import annotations`")
    for node in evaluated(tree):
        if (
            isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Name)
            and node.value.id in BUILTIN_TYPES
        ):
            found.append(f"line {node.lineno}: {node.value.id}[...] at run time needs Python 3.9")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "zip":
            if any(keyword.arg == "strict" for keyword in node.keywords):
                found.append(f"line {node.lineno}: zip(strict=) needs Python 3.10")
        if (
            isinstance(node, ast.BinOp)
            and isinstance(node.op, ast.BitOr)
            and isinstance(node.right, ast.Constant)
        ):
            found.append(f"line {node.lineno}: `X | None` at run time needs Python 3.10")
    return found


@pytest.mark.parametrize("path", sorted(LIB.glob("*.py")), ids=lambda path: path.name)
def test_shared_library_runs_on_the_oldest_rule_python(path):
    assert newer_features(path.read_text()) == []


@pytest.mark.parametrize(
    "source",
    [
        "rows = list(zip(a, b, strict=True))",
        "Row = dict[str, int]",
        "Row = int | None",
        "def f(a: int): pass",
    ],
)
def test_the_check_finds_newer_features(source):
    assert newer_features(source)
