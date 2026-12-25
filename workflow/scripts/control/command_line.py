"""The words `scripts/pipeline.py` accepts: one function per command, no command's behaviour.

Each ``add_*`` function declares the options of one command (or of a few that belong together), so
adding an option means reading that function only. `scripts/pipeline.py` maps the parsed command to
the function that carries it out.
"""

from __future__ import annotations

import argparse
import os
from collections.abc import Sequence
from pathlib import Path
from typing import NoReturn

from control import lock as project_lock
from control import skills_install
from control.monitor import MIN_INTERVAL
from control.rehearse import DEFAULT_PAIRS

Subcommands = argparse._SubParsersAction  # argparse has no public name for what add_subparsers returns
Stages = Sequence[tuple[str, object]]

# Commands that start from one editable configuration, in the order `--help` lists them.
CONFIGURED_COMMANDS = ("check", "plan", "snapshot", "prepare", "run", "resume", "add")


def interval_seconds(value: str) -> int:
    seconds = int(value)
    if seconds < MIN_INTERVAL:
        raise argparse.ArgumentTypeError(f"--interval must be at least {MIN_INTERVAL} seconds")
    return seconds


class Parser(argparse.ArgumentParser):
    """After a hand-over to a locked release, an unknown flag may be newer than that release."""

    def error(self, message: str) -> NoReturn:
        locked = os.environ.get(project_lock.GUARD)
        if locked:
            message += (
                f" (this project is locked to release {locked[:12]} in its virostack.lock; flags added "
                "after that release need `python scripts/pipeline.py upgrade --config CONFIG` first)"
            )
        super().error(message)


def add_init(sub: Subcommands) -> None:
    """`init`: options of a new project, from scratch, a recipe or an earlier workflow's run."""
    init = sub.add_parser("init", help="Create an editable project configuration without overwriting files")
    init.add_argument("--project", required=True, type=Path)
    init.add_argument("--id")
    init.add_argument("--assay", choices=["metagenome", "virome"], default="metagenome")
    init.add_argument(
        "--recipe",
        help="Start from a recipe: a name in config/recipes (for example reads-to-votu-abundance) "
        "or the path to a recipe .yaml file",
    )
    init.add_argument("--catalog", type=Path, help="Existing vOTU representatives FASTA (catalog recipes)")
    init.add_argument("--abundance-dir", type=Path, help="Directory with the four votu_*.tsv matrices")
    for flag in ("--counts", "--tpm", "--rpkm", "--mean-depth"):
        init.add_argument(flag, type=Path, help="Existing abundance matrix (all four or none)")
    init.add_argument(
        "--members",
        type=Path,
        help="Existing member manifest, members.tsv form (joint_id, sample_id; with --clusters)",
    )
    init.add_argument(
        "--clusters",
        type=Path,
        help="Existing clusters table: representative<TAB>members; each member once, with a manifest row (CFG021)",
    )
    init.add_argument(
        "--import-layout",
        type=Path,
        metavar="LAYOUT",
        help="Continue a run of an earlier workflow described by this layout file "
        "(docs/usage/import-layouts.md); its files are read in place",
    )
    init.add_argument("--from-run", type=Path, metavar="DIR", help="With --import-layout: the earlier run")
    init.add_argument(
        "--from-stage", metavar="NAME", help="With --import-layout: the layout's stage to continue from"
    )
    init.add_argument("--pilot-samples", type=int, help="With --import-layout: pilot on the first K samples")
    init.add_argument(
        "--pilot-votus", type=int, help="With --import-layout: pilot on the first N vOTUs of the catalog"
    )
    init.add_argument(
        "--no-mags", action="store_true", help="With --import-layout: leave the MAG modules off"
    )


def add_adopt(sub: Subcommands) -> None:
    """`adopt`: options for bringing an existing folder under the project layout."""
    adopt_cmd = sub.add_parser(
        "adopt", help="Bring an existing analysis folder under the project layout; moves and deletes nothing"
    )
    adopt_cmd.add_argument("--project", required=True, type=Path)
    adopt_cmd.add_argument("--id")
    adopt_cmd.add_argument("--assay", choices=["metagenome", "virome"], default="metagenome")
    adopt_cmd.add_argument("--recipe", help="Configuration from this recipe when the folder has none")


def add_release(sub: Subcommands) -> None:
    """`release`: where to freeze the code and which local modules go in."""
    release = sub.add_parser("release", help="Freeze execution sources outside the source tree")
    release.add_argument("--output", type=Path, required=True)
    release.add_argument(
        "--module-dir",
        type=Path,
        action="append",
        default=[],
        metavar="PATH",
        help="Include a trusted local module directory in the frozen release; repeat as needed",
    )


def add_extend(sub: Subcommands) -> None:
    """`extend`: the finished run, the new run and what to reuse."""
    extension = sub.add_parser("extend", help="New run that reuses verified products of a finished run")
    extension.add_argument("--from-run", required=True, type=Path, help="Finished source run directory")
    extension.add_argument("--config", type=Path, required=True, help="New editable configuration (input)")
    extension.add_argument("--output", type=Path, required=True, help="Extended configuration to write")
    extension.add_argument(
        "--run", type=Path, required=True, help="New run directory (relative to project.root)"
    )
    extension.add_argument(
        "--reuse", nargs="+", metavar="MODULE", help="Reuse only these modules; refuse if any cannot be"
    )
    extension.add_argument(
        "--dry-run", action="store_true", help="Report what would be reused; write nothing"
    )
    extension.add_argument(
        "--detail", action="store_true", help="With --dry-run: also every reused file and every reason"
    )


def add_stage_option(cmd: argparse.ArgumentParser, stages: Stages) -> None:
    cmd.add_argument(
        "--stage",
        choices=[stage for stage, _ in stages],
        help="Stop once this stage and every earlier one are done (config/stages.yaml); "
        "continue later with resume --stage NEXT, or resume without --stage for the rest",
    )


def add_controller_options(cmd: argparse.ArgumentParser) -> None:
    cmd.add_argument(
        "--detach",
        action="store_true",
        help="Start the controller in its own session so a closed terminal or dropped SSH connection does not stop it",
    )
    cmd.add_argument(
        "--keep-going",
        action="store_true",
        help="Let unrelated jobs continue after a failure (status then reports 'failing')",
    )


def add_resume_options(cmd: argparse.ArgumentParser) -> None:
    cmd.add_argument(
        "--unlock",
        action="store_true",
        help="Remove a leftover Snakemake lock first; refused while a controller or its Slurm jobs are alive",
    )
    cmd.add_argument(
        "--adopt-release",
        action="store_true",
        help="Continue this unfinished run with the code resume uses now; refused unless the changed "
        "files belong only to modules without products and no environment changed",
    )


def add_rehearsal_options(cmd: argparse.ArgumentParser) -> None:
    cmd.add_argument(
        "--rehearse",
        action="store_true",
        help="Run the whole selected DAG on a read subsample in a separate rehearsal run; the real run is not touched",
    )
    cmd.add_argument(
        "--rehearse-pairs",
        type=int,
        default=DEFAULT_PAIRS,
        help="Read pairs per sample kept for --rehearse",
    )


def add_configured_commands(sub: Subcommands, stages: Stages) -> None:
    """Every command that reads one editable configuration and shares the same controller options."""
    helps = {"add": "Append newly enabled modules to a finished run (same run directory, new attempt)"}
    for name in CONFIGURED_COMMANDS:
        cmd = sub.add_parser(name, help=helps.get(name))
        cmd.add_argument("--config", type=Path, required=True)
        cmd.add_argument(
            "--cores", type=int, help="Overrides the profile's cores; default 1 without a profile"
        )
        cmd.add_argument("--profile", type=Path)
        cmd.add_argument("--conda-prefix", type=Path)
        if name == "prepare":
            cmd.add_argument(
                "--execute",
                action="store_true",
                help="Create selected Conda environments, then smoke-test each once",
            )
        if name in ("plan", "run", "resume"):
            add_stage_option(cmd, stages)
        if name in ("run", "resume", "add"):
            add_controller_options(cmd)
        if name in ("run", "resume"):
            cmd.add_argument(
                "--skip-orphan-check",
                action="store_true",
                help="Only after confirming with squeue that no job of the interrupted attempt runs, when sacct cannot be asked",
            )
        if name == "resume":
            add_resume_options(cmd)
        if name == "run":
            add_rehearsal_options(cmd)


def add_diagnose(sub: Subcommands) -> None:
    """`diagnose`: the run a support bundle is written for."""
    diagnose = sub.add_parser(
        "diagnose",
        help="Write one private support bundle (PROJECT/support/CASE) without reads, env vars or full logs",
    )
    diagnose.add_argument("--run", required=True, type=Path)
    diagnose.add_argument(
        "--project", type=Path, help="Project directory; default: the project root the run recorded"
    )
    diagnose.add_argument("--case", help="Case name; default: case-<UTC time>")


def add_status(sub: Subcommands) -> None:
    """`status`: the run and the shape of its report."""
    status = sub.add_parser("status", help="Read-only report of a run's state and the next safe command")
    status.add_argument("--run", required=True, type=Path)
    status.add_argument("--config", type=Path, help="Editable configuration, to detect changes since the run")
    shape = status.add_mutually_exclusive_group()
    shape.add_argument("--json", action="store_true", help="Report as JSON (docs/usage/status-schema.md)")
    shape.add_argument("--brief", action="store_true", help="One line for a progress update; ends with NEXT")
    shape.add_argument("--watch", action="store_true", help="Refresh the brief line until the run stops")
    status.add_argument(
        "--interval",
        type=interval_seconds,
        default=60,
        help="Seconds between --watch refreshes (default 60, at least 5)",
    )


def add_lock_and_upgrade(sub: Subcommands) -> None:
    """`lock` and `upgrade`: the release a project is pinned to."""
    pin = sub.add_parser("lock", help="Pin a project to one frozen release (PROJECT/virostack.lock)")
    pin_source = pin.add_mutually_exclusive_group(required=True)
    pin_source.add_argument(
        "--config", type=Path, help="Freeze this clean checkout and lock the configuration's project to it"
    )
    pin_source.add_argument("--from-run", type=Path, help="Lock the project to the release this run used")
    pin.add_argument(
        "--project", type=Path, help="With --from-run: project directory (default: from the run's release)"
    )
    pin.add_argument(
        "--commit",
        help="With --from-run: git commit the run's release was frozen from (checked by rebuilding)",
    )
    move = sub.add_parser("upgrade", help="Preview a locked project's release upgrade")
    move.add_argument("--config", type=Path, required=True)
    move.add_argument(
        "--module-release", type=Path, metavar="RELEASE", help="Select a verified local module package"
    )
    move.add_argument(
        "--accept", action="store_true", help="Rewrite the lock to the selected release and record it"
    )


def add_intake(sub: Subcommands) -> None:
    """`intake scan` and `intake build`: from a sequencing delivery to a sample table."""
    intake = sub.add_parser("intake", help="Propose a sample table from a sequencing delivery, then build it")
    intake_actions = intake.add_subparsers(dest="action", required=True)
    scan_cmd = intake_actions.add_parser(
        "scan", help="Read-only: propose units.tsv and report.md for delivery folders"
    )
    scan_cmd.add_argument("directories", nargs="+", type=Path)
    scan_cmd.add_argument("--project", type=Path, required=True)
    scan_cmd.add_argument("--batch", help="Name of this delivery (default: the first folder's name)")
    build_cmd = intake_actions.add_parser(
        "build", help="Write samples.tsv from a confirmed units.tsv, merging multi-unit samples"
    )
    build_cmd.add_argument("--project", type=Path, required=True)
    build_cmd.add_argument("--units", type=Path, required=True)
    build_cmd.add_argument("--samples", type=Path, help="Sample table to write (default PROJECT/samples.tsv)")
    build_cmd.add_argument("--replace", action="store_true", help="Rewrite an existing sample table")


def add_run_reports(sub: Subcommands) -> None:
    """`methods`, `audit`, `export` and `crate`: documents written from a finished run's records."""
    methods_cmd = sub.add_parser(
        "methods", help="Methods draft, software list and citations from a run's records"
    )
    methods_cmd.add_argument("--run", type=Path, required=True)
    methods_cmd.add_argument(
        "--output", type=Path, help="Directory to write (default PROJECT/methods/RUN_NAME next to runs/)"
    )
    audit_cmd = sub.add_parser(
        "audit", help="Read-only checks over a finished run's product tables, with suggested wording"
    )
    audit_cmd.add_argument("--run", type=Path, required=True)
    audit_cmd.add_argument(
        "--output", type=Path, help="Directory to write (default PROJECT/audit/RUN_NAME next to runs/)"
    )
    export_cmd = sub.add_parser(
        "export", help="Submission package: methods, databases, audit, product tables, data availability"
    )
    export_cmd.add_argument("--run", type=Path, required=True)
    export_cmd.add_argument(
        "--output", type=Path, help="Directory to write (default PROJECT/export/RUN_NAME next to runs/)"
    )
    crate_cmd = sub.add_parser("crate", help="RO-Crate metadata of a finished run, from its records")
    crate_cmd.add_argument("--run", type=Path, required=True)
    crate_cmd.add_argument(
        "--output", type=Path, help="Directory to write (default PROJECT/crate/RUN_NAME next to runs/)"
    )
    crate_cmd.add_argument(
        "--license", help="Licence of the run's results, a URL or a name (default: a 'not stated' note)"
    )


def add_claims(sub: Subcommands) -> None:
    """`claims`: the draft whose wording is checked."""
    claims_cmd = sub.add_parser(
        "claims", help="Flag wording in a draft that is stronger than the claims allow"
    )
    claims_cmd.add_argument("--text", type=Path, required=True)


def add_run_comparisons(sub: Subcommands) -> None:
    """`sensitivity` and `compare`: one setting varied, and two runs side by side."""
    sensitivity_cmd = sub.add_parser(
        "sensitivity",
        help="Write a configuration variant with one module setting changed (new run directory)",
    )
    sensitivity_cmd.add_argument("--config", type=Path, required=True)
    sensitivity_cmd.add_argument("--set", dest="setting", required=True, help="MODULE.KEY=VALUE (YAML value)")
    sensitivity_cmd.add_argument("--run", dest="run_dir", required=True, help="run.directory of the variant")
    sensitivity_cmd.add_argument(
        "--label", default="variant", help="Suffix of the new file (CONFIG.LABEL.yaml)"
    )
    compare_cmd = sub.add_parser("compare", help="Compare the headline results of two finished runs")
    compare_cmd.add_argument("--run", dest="runs", type=Path, action="append", required=True)
    compare_cmd.add_argument("--output", type=Path, required=True)
    compare_cmd.add_argument(
        "--samples", choices=("all", "shared"), default="all", help="Sample scope for statistics"
    )


def add_machine(sub: Subcommands) -> None:
    """`doctor` and `envs`: this machine's readiness and the environment pin files."""
    check_machine = sub.add_parser(
        "doctor", help="Read-only readiness check of this machine (and a project's site card)"
    )
    check_machine.add_argument("--project", type=Path, help="Project directory whose site.yaml to check")
    envs = sub.add_parser("envs", help="Lock rule environments into pin files, or show which are locked")
    envs.add_argument("action", choices=["lock", "status"])
    envs.add_argument("--conda-prefix", type=Path, help="Where Snakemake built the environments (lock)")
    envs.add_argument(
        "--platform", default="linux-64", help="Conda platform of the pin files (default linux-64)"
    )
    envs.add_argument("--only", action="append", help="Lock only this environment (repeatable)")


def add_skills(sub: Subcommands) -> None:
    """`skills`: which assistants' directories get the skills."""
    skills = sub.add_parser(
        "skills", help="Install the assistant skills of this checkout, or show whether they are installed"
    )
    skills.add_argument("action", choices=["install", "status"])
    skills.add_argument(
        "--for",
        dest="assistants",
        choices=[*skills_install.TARGETS, "all"],
        action="append",
        help="Assistant skill directory: claude (~/.claude/skills), agents (~/.agents/skills, current Codex "
        "and others), codex-legacy (~/.codex/skills), all; default claude and agents",
    )
    skills.add_argument(
        "--dir",
        type=Path,
        help="Write into this skills directory instead (for example a project's .claude/skills)",
    )


def build_parser(description: str | None, stages: Stages) -> Parser:
    """The complete parser; commands are added in the order `--help` lists them."""
    parser = Parser(description=description)
    sub = parser.add_subparsers(dest="command", required=True)
    add_init(sub)
    add_adopt(sub)
    add_release(sub)
    add_extend(sub)
    add_configured_commands(sub, stages)
    add_diagnose(sub)
    add_status(sub)
    add_lock_and_upgrade(sub)
    add_intake(sub)
    add_run_reports(sub)
    add_claims(sub)
    add_run_comparisons(sub)
    add_machine(sub)
    add_skills(sub)
    return parser
