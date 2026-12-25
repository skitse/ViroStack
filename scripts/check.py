"""Run every check CI runs, in the same order; CI calls this script, so a local pass means a CI pass.

    python scripts/check.py            # everything
    python scripts/check.py --quick    # static steps, then only the tests related to what changed
    python scripts/check.py --quick --base REF   # ... changed since REF (default: merge-base, origin/main)
    python scripts/check.py --jobs N   # everything, tests in N processes or "auto" (needs pytest-xdist)

--quick is for the edit-test loop and never replaces the full run before a commit. It selects a changed
test file itself, the tests the module map ties to a changed file's module, and every test file that
mentions the changed file's stem. A change to shared code, or a file nothing maps, runs everything.

Each step prints its command; the first failure stops the run with that step's exit code.
ruff and snakefmt must be installed (versions in .github/workflows/ci.yml).
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import re
import subprocess
import sys
import tempfile
from collections import namedtuple
from collections.abc import Iterable
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PY = sys.executable

QUICK = [
    ["ruff", "format", "--check", "--exclude", "workflow/scripts/vendor", "--exclude", ".claude", "."],
    ["snakefmt", "--check", "workflow/", *(["modules/"] if (REPO / "modules").is_dir() else [])],
    [PY, "scripts/module_map.py", "--check"],
    [PY, "scripts/module_conformance.py"],
    [PY, "scripts/module_levels.py", "--check"],
    [PY, "scripts/generate_error_docs.py", "--check"],
    [PY, "scripts/generate_status_schema.py", "--check"],
    [PY, "scripts/generate_data_dictionary.py", "--check"],
    [PY, ".test/check_documentation.py"],
]


# The execution plan of every scenario must match tests/fingerprints (about 20 seconds). A difference
# means the commands, scripts or environments the workflow would run changed: update the baseline in
# the same change and say why (docs/development/roadmap/design-notes.md#1-plan-fingerprint).
FINGERPRINT = [PY, "scripts/plan_fingerprint.py", "check"]

# Evidence rows at L3 or above must still describe what their module executes: the digest of the
# module's jobs in the row's scenario is recomputed by a dry run (docs/development/evidence.md,
# "Execution content"). Runs before FINGERPRINT so a changed verified module is reported by row.
EVIDENCE_DIGEST = [PY, "scripts/evidence_digest.py", "check"]


def demo_steps(directory: Path) -> list[list[str]]:
    config = str(directory / "configs/default/config.yaml")
    return [
        [PY, "examples/create_demo.py", "--project", str(directory)],
        [PY, ".test/check_demo.py", str(directory)],
        [PY, "scripts/pipeline.py", "check", "--config", config],
        [PY, "scripts/pipeline.py", "plan", "--config", config],
    ]


# Code every scenario depends on: a change here is never narrowed to a few test files.
SHARED_FILES = {"workflow/Snakefile", "Snakefile", "workflow/rules/common.smk", "scripts/pipeline.py"}
SHARED_PREFIXES = ("workflow/scripts/control/",)
DEFAULT_BASE = "origin/main"


# Unit: one module, or one shared rule chunk, of the module map: its files and the tests tied to it.
Unit = namedtuple("Unit", "name files tests")
# Selection: test files to run (sorted), why the full run is needed instead (or None), and
# (changed file, how it was related) pairs. namedtuple, not dataclass: other tests load this file
# without registering it in sys.modules, which dataclasses need.
Selection = namedtuple("Selection", "tests fallback reasons", defaults=((),))


def is_test_file(path: str) -> bool:
    parts = path.split("/")
    in_tests = parts[0] == "tests" and len(parts) == 2
    in_module = len(parts) == 4 and parts[0] == "modules" and parts[2] == "tests"
    return (in_tests or in_module) and parts[-1].startswith("test_") and path.endswith(".py")


def shared_reason(path: str) -> str | None:
    if path in SHARED_FILES or path.startswith(SHARED_PREFIXES):
        return f"{path} is shared code"
    parts = path.split("/")
    if parts[0] == "config" and len(parts) == 2 and path.endswith((".yaml", ".yml")):
        return f"{path} is shared configuration"
    if parts[0] == "tests" and parts[-1] == "conftest.py":
        return f"{path} configures every test"
    return None


def mentions(stem: str, text: str) -> bool:
    return re.search(rf"(?<![A-Za-z0-9_]){re.escape(stem)}(?![A-Za-z0-9_])", text) is not None


def select_tests(changed: list[str], units: list[Unit], tests: dict[str, str]) -> Selection:
    """Changed files -> test files to run, or the reason everything must run. Pure: no git, no disk.

    ``tests`` maps every existing test file to its text. A changed test file runs itself (a deleted one
    has nothing to run). Shared code falls back. Any other file selects the tests of the module-map
    units that list it plus every test file that mentions its stem; a file with neither falls back,
    except documentation (``*.md``), which the static steps check.
    """
    selected: set[str] = set()
    reasons: list[tuple[str, str]] = []
    for path in sorted(set(changed)):
        if is_test_file(path):
            if path in tests:
                selected.add(path)
            reasons.append((path, "test file" if path in tests else "deleted test file"))
            continue
        reason = shared_reason(path)
        if reason:
            return Selection((), reason)
        owners = [u for u in units if path in u.files or path.startswith(f"modules/{u.name}/")]
        stem = Path(path).stem
        by_stem = {name for name, text in tests.items() if stem and mentions(stem, text)}
        if owners:
            for unit in owners:
                selected |= unit.tests
            reasons.append((path, "module map: " + ", ".join(unit.name for unit in owners)))
        elif path.endswith(".md"):
            reasons.append((path, "documentation"))
        elif by_stem:
            reasons.append((path, f"not in the module map; mentioned by {len(by_stem)} test file(s)"))
        else:
            return Selection((), f"{path} is in no module of the module map and no test mentions it")
        selected |= by_stem
    return Selection(tuple(sorted(selected & set(tests))), None, tuple(reasons))


def test_sources() -> dict[str, str]:
    paths = [*(REPO / "tests").glob("test_*.py"), *(REPO / "modules").glob("*/tests/test_*.py")]
    return {str(p.relative_to(REPO)): p.read_text() for p in sorted(paths)}


def map_units(tests: dict[str, str]) -> list[Unit]:
    """Units from scripts/module_map.py, the generator of docs/development/module-map.md."""
    sys.path.insert(0, str(REPO / "scripts"))
    import module_map

    modules, shared, _ = module_map.analyse()
    templates = module_map.config_templates()
    named = [(name, entry, templates[name]) for name, entry in modules.items()]
    named += [(f"{chunk.file} (shared rules)", entry, None) for chunk, entry, _ in shared]
    units = []
    for name, entry, template in named:
        entry.helpers = module_map.helper_closure(entry.scripts)
        scripts = entry.scripts | entry.helpers
        module_files = entry.local | entry.owned
        rules = {rule for names in entry.rules.values() for rule in names}
        strong, weak = module_map.test_hits(
            tests, name if template else None, scripts | module_files, template, rules
        )
        files = {f"workflow/scripts/{script}" for script in scripts} | module_files | set(entry.rules)
        files |= {module_map.environment_file(env) for env in entry.envs}
        files |= module_map.repo_helper_closure(module_files)
        if template:
            files.add(template)
        units.append(Unit(name, frozenset(files), frozenset([*strong, *weak])))
    return units


def git_lines(*args: str) -> list[str] | None:
    done = subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True)
    return None if done.returncode else [line for line in done.stdout.splitlines() if line]


def changed_files(base: str | None) -> tuple[list[str] | None, str]:
    """(files changed since the base plus uncommitted and untracked ones, what they were compared with)."""
    if base is None:
        merge = git_lines("merge-base", "HEAD", DEFAULT_BASE)
        if not merge:
            return None, f"there is no merge-base with {DEFAULT_BASE}"
        base = merge[0]
    committed = git_lines("diff", "--name-only", base, "--")
    untracked = git_lines("ls-files", "--others", "--exclude-standard")
    if committed is None or untracked is None:
        return None, f"git cannot compare the checkout with {base}"
    return sorted({*committed, *untracked}), base


def usable_jobs(jobs: str | None) -> str | None:
    if jobs and importlib.util.find_spec("xdist") is None:
        print(f"--jobs {jobs}: pytest-xdist is not installed here; running the tests serially.", flush=True)
        return None
    return jobs


def pytest_step(files: Iterable[str] = (), jobs: str | None = None) -> list[str]:
    return [PY, "-m", "pytest", "-q", *(["-n", jobs] if jobs else []), *files]


def quick_selection(base: str | None) -> tuple[Selection, int]:
    tests = test_sources()
    changed, compared = changed_files(base)
    if changed is None:
        return Selection((), compared), len(tests)
    print(f"quick: {len(changed)} file(s) changed since {compared}", flush=True)
    selection = select_tests(changed, map_units(tests), tests)
    for path, why in selection.reasons:
        print(f"quick:   {path}: {why}", flush=True)
    return selection, len(tests)


def run(step: list[str]) -> int:
    print("$ " + " ".join(step), flush=True)
    return subprocess.call(step, cwd=REPO, env=dict(os.environ))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--quick", action="store_true", help="static steps, then only the tests related to changed files"
    )
    parser.add_argument(
        "--base", metavar="REF", help="with --quick: compare with REF (default: merge-base with origin/main)"
    )
    parser.add_argument("--jobs", metavar="N", help="run the tests in N processes, or 'auto' (pytest-xdist)")
    args = parser.parse_args(argv)
    if args.base and not args.quick:
        parser.error("--base only applies to --quick")
    if args.jobs and args.jobs != "auto" and not (args.jobs.isdigit() and int(args.jobs) > 0):
        parser.error("--jobs takes a positive number or 'auto'")
    jobs = usable_jobs(args.jobs)
    quick_note = None
    with tempfile.TemporaryDirectory(prefix="virostack-check-") as tmp:
        full = [
            *QUICK,
            pytest_step(jobs=jobs),
            EVIDENCE_DIGEST,
            FINGERPRINT,
            *demo_steps(Path(tmp) / "demo"),
        ]
        steps = full
        if args.quick:
            selection, total = quick_selection(args.base)
            if selection.fallback:
                print(f"quick: running the FULL check instead: {selection.fallback}", flush=True)
            else:
                for name in selection.tests:
                    print(f"quick: selected {name}", flush=True)
                quick_note = (
                    f"quick: {len(selection.tests)} of {total} test files; "
                    "run scripts/check.py without --quick before committing"
                )
                print(quick_note, flush=True)
                steps = [*QUICK, *([pytest_step(selection.tests, jobs)] if selection.tests else [])]
        for step in steps:
            code = run(step)
            if code:
                print(f"FAILED ({code}): {' '.join(step)}", file=sys.stderr)
                return code
    if quick_note:
        print(f"Quick checks passed. {quick_note}")
        return 0
    print("All checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
