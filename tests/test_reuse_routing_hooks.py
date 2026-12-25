"""Compare old Context methods with their module-owned versions without importing hooks."""

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "workflow/scripts"))
from control.modules import all_rule_files  # noqa: E402
from control.reuse_routing import routing_differences  # noqa: E402

CALL = "x = CTX.report_path()"


def config(root, text):
    path = root / "workflow/scripts/control/config.py"
    path.parent.mkdir(parents=True)
    path.write_text(text)


def repositories(tmp_path, *, body="return artifact()", old_body="return artifact()", new_value="old.tsv"):
    old = tmp_path / "old"
    config(
        old,
        'def artifact():\n    return "old.tsv"\n\n'
        "class Context:\n"
        "    def report_path(self):\n"
        '        """Previously inside the class."""\n'
        f"        {old_body}\n",
    )
    new = tmp_path / "new"
    config(
        new,
        "from control.module_hooks import bind_hook\n\n"
        f"def artifact():\n    return {new_value!r}\n\n"
        "class Context:\n"
        "    def __getattr__(self, name):\n"
        "        return bind_hook(self, name)\n",
    )
    module = new / "modules/report"
    module.mkdir(parents=True)
    (module / "module.yaml").write_text("name: report\n")
    (module / "hooks.py").write_text(
        "from control.config import artifact\n"
        'raise AssertionError("A reuse check must never execute hook code")\n\n'
        "def report_path(self):\n"
        '    """Owned by the report module."""\n'
        f"    {body}\n"
    )
    return old, new


def test_extracted_hook_preserves_routing_identity(tmp_path):
    assert routing_differences(*repositories(tmp_path), CALL) == []


def test_changed_hook_body_refuses_reuse(tmp_path):
    old, new = repositories(tmp_path, body='return "new.tsv"')
    assert "Context.report_path" in routing_differences(old, new, CALL)


def test_type_annotations_are_not_a_change_but_defaults_are(tmp_path):
    plain, typed, other = tmp_path / "plain", tmp_path / "typed", tmp_path / "other"
    method = "class Context:\n    def report_path({}:\n        return kind\n"
    config(plain, method.format('self, kind="a")'))
    config(typed, method.format('self, kind: str = "a") -> str'))
    config(other, method.format('self, kind: str = "b") -> str'))
    assert routing_differences(plain, typed, CALL) == []
    assert routing_differences(plain, other, CALL) == ["Context.report_path"]


def test_a_name_only_an_annotation_uses_is_not_followed(tmp_path):
    plain, typed = tmp_path / "plain", tmp_path / "typed"
    method = "class Context:\n    def report_path({}:\n        return kind\n"
    config(plain, method.format("self, kind)"))
    config(typed, "Kind = str\n\n" + method.format("self, kind: Kind) -> Kind"))
    assert routing_differences(plain, typed, CALL) == []


def test_a_rule_file_with_only_comments_adds_nothing(tmp_path):
    old, new = repositories(tmp_path)
    notes = new / "workflow/rules/notes.smk"
    notes.parent.mkdir(parents=True)
    notes.write_text("# the rules live in modules/\n")
    assert notes in all_rule_files(new)
    assert routing_differences(old, new, CALL) == []


def test_extracted_hook_follows_its_imported_control_function(tmp_path):
    old, new = repositories(tmp_path, new_value="new.tsv")
    assert routing_differences(old, new, CALL) == ["artifact"]


def test_extraction_does_not_follow_an_unrelated_shadowed_name(tmp_path):
    body = 'return next(artifact for artifact in ("local.tsv",))'
    old, new = repositories(tmp_path, body=body, old_body=body, new_value="other.tsv")
    assert routing_differences(old, new, CALL) == []


def two_hook_scopes(root, first, second):
    config(
        root,
        "from control.module_hooks import bind_hook\n\n"
        "class Context:\n"
        "    def __getattr__(self, name):\n"
        "        return bind_hook(self, name)\n",
    )
    for name, value in (("first", first), ("second", second)):
        module = root / "modules" / name
        module.mkdir(parents=True)
        (module / "module.yaml").write_text(f"name: {name}\n")
        (module / "hooks.py").write_text(f"path = {value!r}\n\ndef {name}(self):\n    return path\n")


def test_same_named_locals_are_compared_in_both_hook_scopes(tmp_path):
    old, same, changed = [tmp_path / label for label in ("old", "same", "changed")]
    two_hook_scopes(old, "first.tsv", "second.tsv")
    two_hook_scopes(same, "first.tsv", "second.tsv")
    two_hook_scopes(changed, "first.tsv", "new.tsv")
    calls = "x = CTX.first()\ny = CTX.second()"
    assert routing_differences(old, same, calls) == []
    assert routing_differences(old, changed, calls) == ["path (Context.second)"]


def imported_aliases(root, right="right.tsv", targets=("LEFT", "RIGHT")):
    two_hook_scopes(root, "left.tsv", right)
    (root / "workflow/scripts/control/paths.py").write_text(f'LEFT = "left.tsv"\nRIGHT = {right!r}\n')
    for name, target in zip(("first", "second"), targets):
        (root / "modules" / name / "hooks.py").write_text(
            f"from control.paths import {target} as path\n\ndef {name}(self):\n    return path\n"
        )


def test_imported_aliases_in_one_file_keep_their_requesting_scope(tmp_path):
    old, same, changed, swapped = [tmp_path / label for label in ("old", "same", "changed", "swapped")]
    imported_aliases(old)
    imported_aliases(same)
    imported_aliases(changed, right="new.tsv")
    imported_aliases(swapped, targets=("RIGHT", "LEFT"))
    calls = "x = CTX.first()\ny = CTX.second()"
    assert routing_differences(old, same, calls) == []
    assert routing_differences(old, changed, calls) == ["path (Context.second)"]
    assert routing_differences(old, swapped, calls) == ["path (Context.first)", "path (Context.second)"]


def imported_helpers(root, *, distinct_aliases, swap=False):
    two_hook_scopes(root, "first.tsv", "second.tsv")
    for module in ("left", "right"):
        (root / f"workflow/scripts/control/{module}.py").write_text(
            f'path = "{module}.tsv"\n\ndef helper():\n    return path\n'
        )
    targets = ("right", "left") if swap else ("left", "right")
    for name, target in zip(("first", "second"), targets):
        alias = f"{name}_helper" if distinct_aliases else "helper"
        (root / "modules" / name / "hooks.py").write_text(
            f"from control.{target} import helper as {alias}\n\ndef {name}(self):\n    return {alias}()\n"
        )


@pytest.mark.parametrize("distinct_aliases", [False, True])
def test_swapping_identical_helper_bodies_with_different_dependencies_refuses_reuse(
    tmp_path, distinct_aliases
):
    old, same, swapped = [tmp_path / label for label in ("old", "same", "swapped")]
    imported_helpers(old, distinct_aliases=distinct_aliases)
    imported_helpers(same, distinct_aliases=distinct_aliases)
    imported_helpers(swapped, distinct_aliases=distinct_aliases, swap=True)
    calls = "x = CTX.first()\ny = CTX.second()"
    assert routing_differences(old, same, calls) == []
    expected = (
        ["first_helper", "second_helper"]
        if distinct_aliases
        else ["helper (Context.first)", "helper (Context.second)"]
    )
    assert routing_differences(old, swapped, calls) == expected
