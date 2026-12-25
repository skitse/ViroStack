"""Write the extended configuration, its sample-table copy and the reuse record; render the summary."""

from __future__ import annotations

import copy
import csv
import io
import json
import tempfile
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from control.config import Context, MODULES, REPO, read_yaml, resolve
from control.identity import now
from control.module_hooks import compatibility_export, run_configuration_hooks
from control.modules import discover
from control.reuse import Assignment, Decision
from control.reuse_source import Source


REASON_WIDTH = 110
KEPT = "same settings, inputs, databases and code as in the source run"


@dataclass(frozen=True)
class Outputs:
    config: Path
    record: Path
    samples: Path


def output_paths(output: Path) -> Outputs:
    return Outputs(output, output.with_suffix(".reuse.json"), output.with_suffix(".samples.tsv"))


def set_path(tree: dict, path: tuple[str, ...], value: object) -> None:
    for part in path[:-1]:
        tree[part] = tree[part] if part in tree else {}
        tree = tree[part]
    tree[path[-1]] = value


def accepted(decisions: dict[str, Decision]) -> list[Decision]:
    return [item for item in decisions.values() if item.accepted]


def apply_assignments(proposed: dict, rows: dict, assignments: list[Assignment]) -> bool:
    """Write bound paths into the proposed configuration; True when the sample table changed."""
    changed = False
    for item in assignments:
        bind = item.bind
        if bind.kind == "sample_column":
            rows[item.sample][bind.column] = item.value
            changed = True
        elif bind.kind == "input":
            proposed["inputs"][bind.key] = item.value
        else:
            parameters = proposed["modules"][bind.module]["parameters"]
            set_path(parameters, bind.path, item.value)
    return changed


def render_samples(source_table: Path, rows: dict) -> str:
    with source_table.open(newline="") as handle:
        header = list(csv.DictReader(handle, delimiter="\t").fieldnames)
    fields = header + sorted({key for row in rows.values() for key in row} - set(header))
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t", lineterminator="\n")
    writer.writeheader()
    writer.writerows({key: row.get(key, "") for key in fields} for row in rows.values())
    return stream.getvalue()


def reuse_record(source: Source, decisions: list[Decision], skipped: list[dict]) -> dict:
    entries = []
    for decision in decisions:
        for item in decision.reused:
            entries.append(
                {
                    "module": item.module,
                    "product": item.product,
                    "relative_path": item.verified.relative,
                    "path": str(item.verified.path),
                    "sha256": item.verified.sha256,
                    "bytes": item.verified.size,
                    "binds": list(item.targets),
                }
            )
    return {
        "schema_version": 1,
        "created": now(),
        "source_run": str(source.run),
        "source_run_identity": source.run_identity,
        "source_attempt": source.attempt["attempt"],
        "source_release": source.release_id,
        "entries": entries,
        "not_reused": skipped,
        "modules_disabled": sorted(item.module for item in decisions),
    }


def skipped_list(all_decisions: dict[str, Decision]) -> list[dict]:
    skipped = []
    for name, decision in all_decisions.items():
        for code, text in decision.reasons:
            skipped.append({"module": name, "code": code, "reason": text})
        if decision.accepted:
            skipped += [{"module": name, "code": None, "reason": note} for note in decision.notes]
    return skipped


def proposed_config(ctx: Context, new_run: Path, databases: Path | None) -> dict:
    proposed = {
        "schema_version": 1,
        "project": copy.deepcopy(ctx.config["project"]),
        "assay": ctx.config["assay"],
        "samples": ctx.config["samples"],
        "run": {"directory": str(new_run)},
        "inputs": copy.deepcopy(ctx.config["inputs"]),
        "modules": {name: copy.deepcopy(ctx.config["modules"][name]) for name in MODULES},
    }
    if databases is not None:
        proposed["databases"] = str(databases)
    return proposed


def build(
    ctx: Context,
    source: Source,
    config_in: Path,
    new_run: Path,
    all_decisions: dict[str, Decision],
    outputs: Outputs,
) -> tuple[dict, str | None, dict]:
    """The proposed config (record inline), the new sample-table text or None, the record."""
    chosen = accepted(all_decisions)
    raw = read_yaml(config_in)
    databases = resolve(raw["databases"], config_in.parent) if raw.get("databases") else None
    proposed = proposed_config(ctx, new_run, databases)
    rows = copy.deepcopy(ctx.sample_rows)
    assignments = [item for decision in chosen for item in decision.assignments]
    for decision in chosen:
        proposed["modules"][decision.module]["enabled"] = False
    table_changed = apply_assignments(proposed, rows, assignments)
    record = reuse_record(source, chosen, skipped_list(all_decisions))
    text = render_samples(Path(ctx.config["samples"]), rows) if table_changed else None
    return proposed, text, record


def validate(proposed: dict, samples_text: str | None, record: dict, output: Path, repo: Path) -> Context:
    """Load the proposal exactly as a later `check` would; nothing is written."""
    with tempfile.TemporaryDirectory(prefix="virome-extend-") as tmp:
        trial = {**proposed, "reuse": record}
        if samples_text is not None:
            table = Path(tmp) / "samples.tsv"
            table.write_text(samples_text)
            trial["samples"] = str(table)
        candidate = Context(trial, output, repo)
        inherited = discover(REPO) if candidate.repo != REPO else []
        run_configuration_hooks(candidate, discover(candidate.repo), inherited, "reuse")
    return candidate


def __getattr__(name: str) -> Any:
    if name.startswith("_"):
        raise AttributeError(name)
    return compatibility_export(REPO, "reuse_write", name)


def write_all(
    proposed: dict, samples_text: str | None, record: dict, outputs: Outputs, source: Source
) -> None:
    created: list[Path] = []
    try:
        if samples_text is not None:
            create_text(outputs.samples, samples_text, created)
            proposed["samples"] = str(outputs.samples)
        create_text(outputs.record, json.dumps(record, indent=2, sort_keys=True) + "\n", created)
        proposed["reuse"] = str(outputs.record)
        header = (
            f"# Extension of {source.run}\n# Reused products are bound from that run; see "
            f"{outputs.record.name}. Review, then: check, plan, run.\n"
        )
        create_text(outputs.config, header + yaml.safe_dump(proposed, sort_keys=False), created)
    except BaseException:
        for path in created:
            path.unlink(missing_ok=True)
        raise


def create_text(path: Path, text: str, created: list[Path]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as handle:
        created.append(path)
        handle.write(text)


def render_summary(
    source: Source,
    new_run: Path,
    all_decisions: dict[str, Decision],
    outputs: Outputs,
    dry_run: bool,
    table: dict,
) -> list[str]:
    lines = [
        f"Source run: {source.run}",
        f"  identity {source.run_identity[:12]}  attempt {source.attempt['attempt'][:12]} "
        f"{source.attempt['state']}  release {str(source.release_id)[:12]}",
        f"New run:    {new_run}",
    ]
    chosen = accepted(all_decisions)
    lines.append("Reused (these modules are disabled in the new run):" if chosen else "Reused: nothing")
    for decision in chosen:
        for item in decision.reused:
            lines.append(
                f"  {item.module}: {item.verified.relative} -> {', '.join(item.targets)}"
                f"  sha256 {item.verified.sha256[:12]}"
            )
    moves = sorted({move for decision in chosen for move in decision.moved})
    if moves:
        lines.append("Code moved since the source release, same content (compared as unchanged):")
        lines += [f"  {before} -> {after}" for before, after in moves]
    lines += caution_lines(chosen, table, all_decisions)
    lines.append("Not reused:")
    rest = [(name, d) for name, d in all_decisions.items() if not d.accepted]
    lines += [f"  {name}: {text}" for name, d in rest for _, text in d.reasons]
    notes = [f"  {d.module}: {note}" for d in chosen for note in d.notes]
    lines += notes or ([] if rest else ["  (nothing else)"])
    return lines + next_lines(outputs, dry_run, bool(chosen))


def render_preview(
    ctx: Context, source: Source, new_run: Path, all_decisions: dict[str, Decision], table: dict
) -> list[str]:
    """One screen for a dry run: every enabled module kept or computed, why, and what follows."""
    kept = [name for name, decision in all_decisions.items() if decision.accepted]
    ran = set(source.enabled_modules())
    computed = [name for name in MODULES if ctx.enabled(name) and name not in kept]
    again = [name for name in computed if name in ran]
    new = [name for name in computed if name not in ran]
    lines = [f"Preview: {new_run}", f"built on {source.run}", ""]
    lines += section("Kept, not computed again", [(name, KEPT) for name in kept])
    lines += section("Computed again", [(name, plain_reason(name, all_decisions, table)) for name in again])
    lines += section("New, not in the source run", [(name, "") for name in new])
    lines += [
        "What follows:",
        "  The new run reads the files of the kept modules from the source run: keep it.",
    ]
    for name in again:
        after = [other for other in again if other in table and name in table[other].upstream]
        if after:
            lines.append(f"  {name} is computed again, and so are the modules after it: {', '.join(after)}.")
    for name in kept:
        lines += [
            f"  {reader} uses {name} only while it is switched on and will report it as not run."
            for reader in table[name].omitted_consumers
            if ctx.enabled(reader.partition(".")[0])
        ]
    return lines


def section(title: str, rows: list[tuple[str, str]]) -> list[str]:
    if not rows:
        return []
    width = max(len(name) for name, _ in rows)
    return [f"{title} ({len(rows)}):", *(f"  {name:<{width}}  {text}".rstrip() for name, text in rows), ""]


def plain_reason(name: str, all_decisions: dict[str, Decision], table: dict) -> str:
    """The first reason a module is computed again, on one line."""
    if name not in table:
        return "its results cannot be taken over from another run"
    if name not in all_decisions:
        return "not named in --reuse"
    reasons = [text for _, text in all_decisions[name].reasons]
    more = f" (and {len(reasons) - 1} more)" if len(reasons) > 1 else ""
    first = reasons[0].removeprefix(f"{name}: ")
    return textwrap.shorten(first, REASON_WIDTH, placeholder=" ...") + more


def caution_lines(chosen: list[Decision], table: dict, all_decisions: dict) -> list[str]:
    names = [item for decision in chosen for item in table[decision.module].omitted_consumers]
    if not names:
        return []
    return [
        "Note: these consumers read a reused module only while it is enabled and will see it as "
        "not run if they are enabled: " + ", ".join(sorted(set(names)))
    ]


def next_lines(outputs: Outputs, dry_run: bool, any_reused: bool) -> list[str]:
    if dry_run:
        return ["Dry run: nothing was written."]
    if not any_reused:
        return []
    config = outputs.config
    return [
        f"Wrote {config}",
        f"Wrote {outputs.record}",
        f"NEXT: python scripts/pipeline.py check --config {config}  "
        f"# then plan, then run (same --config)",
    ]
