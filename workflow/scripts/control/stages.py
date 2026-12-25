"""Optional stages: named stops that split one run into several submissions.

A stage is data only (``config/stages.yaml``): an ordered group of modules. The Snakefile defines
one target rule per stage whose inputs are the delivery targets of that stage and every earlier
one; ``pipeline.py run --stage NAME`` passes ``--until stage_NAME``. Snakemake resolves all
dependencies itself, and the run identity is the same with or without stages.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import yaml

from control.run_layout import output_owners

RULE_PREFIX = "stage_"
Stages = list[tuple[str, list[str]]]  # (stage, its modules) in order


def load_stages(repo: Path, modules: tuple[str, ...]) -> Stages:
    """Ordered (stage, modules); every module appears in exactly one stage."""
    from control.modules import discover

    if (repo / "config/stages.yaml").is_file():
        data = yaml.safe_load((repo / "config/stages.yaml").read_text())
        stages = [(name, list(members)) for name, members in data["stages"].items()]
        # Modules added as directories name their stage in module.yaml; a built-in module that lives in
        # a directory is already listed in config/stages.yaml.
        for module in discover(repo, tuple(member for _, members in stages for member in members)):
            if module["name"] in modules:
                for name, members in stages:
                    if name == module.get("stage"):
                        members.append(module["name"])
    else:
        stages = stages_from_manifests(repo, modules)
    listed = [module for _, members in stages for module in members]
    duplicated = sorted({module for module in listed if listed.count(module) > 1})
    unknown = sorted(set(listed) - set(modules))
    missing = sorted(set(modules) - set(listed))
    if duplicated or unknown or missing:
        raise ValueError(
            f"Stage declarations must list every module once (duplicated {duplicated}, "
            f"unknown {unknown}, missing {missing})"
        )
    return stages


def stages_from_manifests(repo: Path, modules: Iterable[str]) -> Stages:
    from control.modules import describe

    ranks, staged, extensions = {}, {}, []
    for name in modules:
        declaration = describe(repo / "modules" / name)
        stage = declaration.get("stage")
        rank = declaration.get("stage_order")
        position = declaration.get("stage_member_order")
        if rank is None and position is None:
            extensions.append((stage, name))
            continue
        if (
            not isinstance(stage, str)
            or not stage
            or type(rank) is not int
            or rank < 1
            or type(position) is not int
            or position < 1
            or (stage in ranks and ranks[stage] != rank)
            or (rank in ranks.values() and ranks.get(stage) != rank)
        ):
            raise ValueError(f"{name}: invalid or conflicting stage ranks")
        ranks[stage] = rank
        members = staged.setdefault(stage, {})
        if position in members:
            raise ValueError(f"{name}: duplicate position in stage {stage}")
        members[position] = name
    ordered = {
        stage: [name for _, name in sorted(staged[stage].items())] for stage in sorted(staged, key=ranks.get)
    }
    for stage, name in extensions:
        if stage not in ordered:
            raise ValueError(f"{name}: unknown stage {stage!r}")
        ordered[stage].append(name)
    return list(ordered.items())


def module_of_target(target: str, run: Path) -> str:
    """Find the module that delivers a run-relative target."""
    parts = Path(target).relative_to(run).parts
    if parts[0] == "results" and len(parts) > 1:
        return parts[1]
    owners = output_owners()
    if parts[0] in owners:
        return owners[parts[0]]
    roots = " and ".join(f"{root}/" for root in owners)
    raise ValueError(f"Target outside results/ and {roots} cannot be assigned to a stage: {target}")


def stage_targets(stages: Stages, targets: list[str], run: Path) -> dict[str, list[str]]:
    """Cumulative targets per stage: a stage's own targets plus those of every earlier stage."""
    stage_of = {module: name for name, members in stages for module in members}
    own: dict[str, list[str]] = {name: [] for name, _ in stages}
    for target in targets:
        own[stage_of[module_of_target(target, run)]].append(target)
    cumulative, so_far = {}, []
    for name, _ in stages:
        so_far = so_far + own[name]
        cumulative[name] = list(so_far)
    return cumulative


def active_stages(stages: Stages, enabled: Iterable[str] | None = None) -> list[str]:
    """Stage names in order, keeping only stages with an enabled module when ``enabled`` is given."""
    if enabled is None:
        return [name for name, _ in stages]
    return [name for name, members in stages if set(members) & set(enabled)]


def until_arguments(stages: Stages, stage: str | None, enabled: Iterable[str] | None = None) -> list[str]:
    """Snakemake arguments for a stage.

    None when no later stage has an enabled module: then the stage is the whole run, and the
    attempt is recorded as complete instead of as a stop that nothing could follow.
    """
    names = [name for name, _ in stages]
    if stage is None:
        return []
    if stage not in names:
        raise ValueError(f"Unknown stage {stage!r}; stages in order: {', '.join(names)}")
    later = names[names.index(stage) + 1 :]
    if not set(later) & set(active_stages(stages, enabled)):
        return []
    return ["--until", RULE_PREFIX + stage]


def next_stage(stages: Stages, until: list[str], enabled: Iterable[str] | None = None) -> str | None:
    """Next stage with an enabled module after the one an attempt stopped at (recorded --until)."""
    names = [name for name, _ in stages]
    reached = [names.index(rule[len(RULE_PREFIX) :]) for rule in until if rule.startswith(RULE_PREFIX)]
    if not reached or len(reached) != len(until):
        return None
    active = active_stages(stages, enabled)
    following = [name for name in names[max(reached) + 1 :] if name in active]
    return following[0] if following else None
