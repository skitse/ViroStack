#!/usr/bin/env python3
"""Replay a private frozen comparison manifest against a committed checkout."""

from __future__ import annotations

import argparse
import csv
import fnmatch
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tarfile
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
Difference = tuple[str, str, str | None, str | None]  # product, state, baseline digest, current digest


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def document(path: Path, value: object) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, sort_keys=True, indent=2)
        handle.write("\n")


def resolve_revision(revision: str) -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "--verify", "--end-of-options", revision + "^{commit}"],
        cwd=ROOT,
        text=True,
    ).strip()


def checkout_revision(revision: str, checkout: Path) -> str:
    commit = resolve_revision(revision)
    payload = subprocess.check_output(["git", "archive", commit], cwd=ROOT)
    checkout.mkdir()
    with tarfile.open(fileobj=io.BytesIO(payload)) as archive:
        for member in archive:
            path = (checkout / member.name).resolve()
            if not path.is_relative_to(checkout) or not (member.isfile() or member.isdir()):
                raise ValueError(f"Unexpected source archive entry: {member.name}")
            archive.extract(member, checkout)
    return commit


def case_specs(path: Path) -> tuple[list[dict], list[Path]]:
    spec = json.loads(path.read_text(encoding="utf-8"))
    if spec.get("schema_version") != 1:
        raise ValueError(f"Unsupported comparison manifest version: {path}")
    cases = spec["cases"]
    case_names = [case["name"] for case in cases]
    if not cases or len(case_names) != len(set(case_names)):
        raise ValueError("Manifest must contain distinct comparison cases")
    for case in cases:
        name = case["name"]
        if not name or name in {".", ".."} or name != Path(name).name:
            raise ValueError(f"Invalid case name: {name!r}")
        if not case["argv"] or not case["products"]:
            raise ValueError(f"Case must declare a command and products: {name}")
        for pattern in case["products"]:
            if not pattern or Path(pattern).is_absolute() or ".." in Path(pattern).parts:
                raise ValueError(f"Invalid product pattern: {pattern!r}")
    return cases, [Path(item) for item in spec["runner_files"]]


def collect(root: Path, cases: list[dict], *, strict: bool) -> dict[str, str]:
    hashes = {}
    for case in cases:
        path = root / case["name"]
        for pattern in case["products"]:
            matches = sorted(item for item in path.glob(pattern) if item.is_file())
            if strict and not matches:
                raise ValueError(f"No comparison products for {case['name']}: {pattern}")
            for item in matches:
                if item.is_symlink() or not item.resolve().is_relative_to(path.resolve()):
                    raise ValueError(f"Comparison product must be a regular file inside its case: {item}")
                hashes[item.relative_to(root).as_posix()] = digest(item)
    return hashes


def run_case(
    case: dict, baseline: Path, checkout: Path, output: Path, *, controller: Path | None = None
) -> tuple[str, int]:
    name = case["name"]
    substitutions = {
        "baseline": str(baseline),
        "checkout": str(checkout),
        "output": str(output / name),
    }
    stdout = output / f"{name}.stdout.log"
    stderr = output / f"{name}.stderr.log"
    with stdout.open("xb") as out, stderr.open("xb") as err:
        try:
            argv = [part.format_map(substitutions) for part in case["argv"]]
            if controller is not None and Path(argv[0]).name in {"python", "python3"}:
                argv[0] = str(controller)
            completed = subprocess.run(
                argv,
                cwd=checkout,
                stdout=out,
                stderr=err,
                check=False,
                env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"),
                timeout=900,
            )
        except subprocess.TimeoutExpired:
            err.write(b"Replay case timed out. Defer to the long validation stage.\n")
            return name, 124
        except (OSError, ValueError, KeyError) as exc:
            err.write(f"Could not launch replay case: {exc}\n".encode())
            return name, 1
    return name, completed.returncode


def approved_changes(path: Path | None, expected: dict[str, str]) -> dict[str, dict]:
    """Read exact, reasoned corrections to existing baseline products."""
    if path is None:
        return {}
    records = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(records, dict):
        raise ValueError("Approved changes must map exact baseline product paths to change records")
    for product, record in records.items():
        if product not in expected:
            raise ValueError(f"Approved change names an unknown baseline product: {product}")
        if not isinstance(record, dict) or set(record) != {"baseline_sha256", "current_sha256", "reason"}:
            raise ValueError(f"{product}: approved change needs baseline_sha256, current_sha256 and reason")
        old, new = record["baseline_sha256"], record["current_sha256"]
        if old != expected[product]:
            raise ValueError(f"{product}: approved change refers to a different baseline digest")
        if not isinstance(new, str) or not re.fullmatch(r"[a-f0-9]{64}", new) or new == old:
            raise ValueError(f"{product}: approved change needs a distinct candidate digest")
        if not isinstance(record["reason"], str) or not record["reason"].strip():
            raise ValueError(f"{product}: approved change needs a reason")
    return records


def differences(
    expected: dict[str, str],
    actual: dict[str, str],
    allow_new: list[str],
    approved: dict[str, dict] | None = None,
) -> list[Difference]:
    approved = approved or {}
    states = []
    for path in sorted(expected.keys() | actual.keys()):
        old, new = expected.get(path), actual.get(path)
        if path in approved and new is not None:
            record = approved[path]
            matches = old == record["baseline_sha256"] and new == record["current_sha256"]
            state = "declared-change" if matches else "declared-change-mismatch"
        elif old == new:
            state = "equal"
        elif old is None:
            accepted = any(fnmatch.fnmatchcase(path, pattern) for pattern in allow_new)
            state = "declared-new" if accepted else "unexpected-new"
        else:
            state = "missing" if new is None else "changed"
        states.append((path, state, old, new))
    return states


def write_differences(path: Path, rows: list[Difference], failed: list[tuple[str, int]]) -> None:
    with path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(("product", "state", "baseline_sha256", "current_sha256"))
        writer.writerows(rows)
        writer.writerows((case, f"execution-failed:{status}", "", "") for case, status in failed)


def resolve_adapter(entry: object, root: Path) -> Path:
    """The Python file one adapter entry names, when it lies under ``root`` and matches its digest."""
    if not isinstance(entry, dict) or set(entry) != {"file", "sha256"}:
        raise ValueError("Each replay adapter needs a Python file and SHA-256")
    relative = Path(entry["file"])
    path = (root / relative).resolve()
    if (
        relative.is_absolute()
        or ".." in relative.parts
        or not path.is_relative_to(root)
        or path.suffix != ".py"
        or not path.is_file()
        or digest(path) != entry["sha256"]
    ):
        raise ValueError(f"Replay adapter differs from its declared file and digest: {relative}")
    return path


def replay_adapters(
    manifest: Path | None, frozen_runners: Iterable[str], known_cases: set[str], selected_cases: set[str]
) -> tuple[dict[str, dict[str, str]], Path | None, str | None]:
    """(driver substitutions by case, preparation script, manifest digest) of an adapter manifest."""
    if manifest is None:
        return {}, None, None
    root = manifest.resolve().parent
    data = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or set(data) - {"cases", "prepare"}:
        raise ValueError("Expected a replay adapter manifest")
    groups = data.get("cases", {})
    if not isinstance(groups, dict) or set(groups) - set(known_cases):
        raise ValueError("Replay adapter case is unknown")
    substitutions = {}
    for name, mapping in groups.items():
        if name not in selected_cases:
            continue
        if not isinstance(mapping, dict) or set(mapping) - set(frozen_runners):
            raise ValueError(f"{name}: adapter does not replace a frozen replay driver")
        substitutions[name] = {key: str(resolve_adapter(value, root)) for key, value in mapping.items()}
    prepare = resolve_adapter(data["prepare"], root) if "prepare" in data else None
    return substitutions, prepare, digest(manifest)


class UsageError(Exception):
    """A request this script refuses; main reports it the way argparse reports a wrong flag."""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline",
        type=Path,
        required=True,
        help="Directory with private replay.json",
    )
    parser.add_argument("--revision", default="HEAD", help="Commit to record or replay")
    parser.add_argument("--output", type=Path, help="New directory outside the checkout")
    parser.add_argument(
        "--record",
        action="store_true",
        help="Index existing baseline products, without replaying",
    )
    parser.add_argument(
        "--allow-new",
        action="append",
        default=[],
        help="Allow a new product matching this glob",
    )
    parser.add_argument(
        "--approved-changes",
        type=Path,
        help="JSON mapping of exact product paths to prior digest, corrected digest and reason",
    )
    parser.add_argument(
        "--case",
        action="append",
        default=[],
        help="Compare only a named case; repeat to select a subset when another case is deferred",
    )
    parser.add_argument("--controller", type=Path, help="Use this interpreter for replayed Python lanes")
    parser.add_argument(
        "--replay-adapters", type=Path, help="Hash-bound adapters for a changed candidate layout"
    )
    return parser


def controller_of(args: argparse.Namespace) -> Path | None:
    controller = args.controller.absolute() if args.controller else None
    if controller is not None and not (controller.is_file() and os.access(controller, os.X_OK)):
        raise UsageError("--controller must name an executable Python interpreter")
    return controller


def record_baseline(
    args: argparse.Namespace, baseline: Path, cases: list[dict], runner_hashes: dict[str, str]
) -> None:
    """`--record`: write hashes.json for the products the baseline already holds."""
    replay_options = (
        args.output,
        args.allow_new,
        args.approved_changes,
        args.case,
        args.controller,
        args.replay_adapters,
    )
    if any(replay_options):
        raise UsageError("--record cannot be combined with replay options")
    document(
        baseline / "hashes.json",
        {
            "revision": resolve_revision(args.revision),
            "manifest_sha256": digest(baseline / "replay.json"),
            "runner_sha256": runner_hashes,
            "files": collect(baseline, cases, strict=True),
        },
    )


def verified_index(baseline: Path, cases: list[dict], runner_hashes: dict[str, str]) -> dict:
    """The recorded hashes.json, refused when anything it describes has changed since."""
    expected = json.loads((baseline / "hashes.json").read_text(encoding="utf-8"))
    if expected["manifest_sha256"] != digest(baseline / "replay.json"):
        raise UsageError("Replay manifest changed since the baseline was indexed")
    if expected["runner_sha256"] != runner_hashes:
        raise UsageError("Replay drivers changed since the baseline was indexed")
    if expected["files"] != collect(baseline, cases, strict=True):
        raise UsageError("Baseline products changed since they were indexed")
    return expected


def select_cases(cases: list[dict], names: list[str]) -> tuple[list[dict], list[str]]:
    """(cases to replay, names left out); no name selects every case."""
    known = {case["name"] for case in cases}
    selected = set(names) if names else known
    if selected - known:
        raise UsageError(f"Unknown comparison cases: {sorted(selected - known)}")
    return [case for case in cases if case["name"] in selected], sorted(known - selected)


def substitute_drivers(cases: list[dict], adapters: dict[str, dict[str, str]]) -> None:
    """Put each case's adapters in place of the frozen drivers its command names."""
    for case in cases:
        mapping = adapters.get(case["name"], {})
        if mapping.keys() - set(case["argv"]):
            raise ValueError(f"{case['name']}: adapter does not replace a driver in this case")
        case["argv"] = [mapping.get(word, word) for word in case["argv"]]


def replay_directory(output: Path, baseline: Path) -> Path:
    output = output.resolve()
    if output.is_relative_to(ROOT) or output.is_relative_to(baseline):
        raise UsageError("Write replay outputs outside the checkout and baseline")
    output.mkdir(parents=True)
    return output


def run_cases(
    cases: list[dict], baseline: Path, checkout: Path, output: Path, controller: Path | None
) -> list[tuple[str, int]]:
    """Replay every case, a few at a time; (case, exit status) of those that failed."""
    with ThreadPoolExecutor(max_workers=min(4, len(cases))) as pool:
        outcomes = pool.map(
            lambda entry: run_case(entry, baseline, checkout, output, controller=controller), cases
        )
        return [(case, status) for case, status in outcomes if status]


def replay(
    args: argparse.Namespace,
    baseline: Path,
    cases: list[dict],
    runner_hashes: dict[str, str],
    controller: Path | None,
) -> int:
    """Run the selected cases on a clean checkout of the revision and compare their products."""
    if args.output is None:
        raise UsageError("replay requires --output")
    expected = verified_index(baseline, cases, runner_hashes)
    known_cases = {case["name"] for case in cases}
    cases, omitted = select_cases(cases, args.case)
    try:
        adapters, prepare, adapter_hash = replay_adapters(
            args.replay_adapters, runner_hashes, known_cases, known_cases - set(omitted)
        )
        approved = approved_changes(args.approved_changes, expected["files"])
        substitute_drivers(cases, adapters)
    except (KeyError, OSError, TypeError, ValueError) as exc:
        raise UsageError(str(exc)) from exc
    expected_files = {
        path: checksum for path, checksum in expected["files"].items() if path.split("/", 1)[0] not in omitted
    }
    approved = {path: change for path, change in approved.items() if path in expected_files}
    output = replay_directory(args.output, baseline)
    checkout = output / "checkout"
    commit = checkout_revision(args.revision, checkout)
    if prepare is not None:
        subprocess.run(
            [str(controller or sys.executable), "-B", str(prepare), "--checkout", str(checkout)], check=True
        )
    document(
        output / "revision.json",
        {
            "revision": commit,
            "baseline": expected["revision"],
            "omitted_cases": omitted,
            "controller": str(controller) if controller else None,
            **({"adapter_manifest_sha256": adapter_hash} if adapter_hash else {}),
            **({"approved_changes": approved} if approved else {}),
        },
    )
    failed = run_cases(cases, baseline, checkout, output, controller)
    rows = differences(expected_files, collect(output, cases, strict=False), args.allow_new, approved)
    write_differences(output / "differences.tsv", rows, failed)
    accepted = sum(state in {"equal", "declared-new", "declared-change"} for _, state, _, _ in rows)
    print(f"{accepted}/{len(rows)} products accepted, {len(failed)} cases failed")
    if omitted:
        print(f"Omitted cases: {', '.join(omitted)}")
    return int(bool(failed) or accepted != len(rows))


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        controller = controller_of(args)
        baseline = args.baseline.resolve()
        if baseline.is_relative_to(ROOT):
            raise UsageError("Keep private baseline data outside the checkout")
        cases, runners = case_specs(baseline / "replay.json")
        runner_hashes = {str(path): digest(path) for path in runners}
        if args.record:
            record_baseline(args, baseline, cases, runner_hashes)
            return 0
        return replay(args, baseline, cases, runner_hashes, controller)
    except UsageError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
